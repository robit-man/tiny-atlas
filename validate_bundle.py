#!/usr/bin/env python3
"""
Validate a baked latent bundle (directory of per-tile .npz or a packed sqlite)
by sampling random points and comparing predicted elevation to a local OpenTopoData endpoint.

This is the "did we really replace the data?" sanity check for Phase 2.

Example:
  python3 validate_bundle.py \
    --decoder-onnx terrain_decoder.onnx \
    --bundle bundle_latents \
    --opentopo-url http://127.0.0.1:5000/v1/mapzen \
    --num-points 20000

Notes:
- OpenTopoData's /v1/<dataset> endpoint expects: ?locations=lat,lon|lat,lon|...
- If onnxruntime-gpu is installed, you can try: --ort-provider cuda
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import requests

# onnxruntime is optional until you actually decode
import onnxruntime as ort

# We reuse the HGT naming + lat/lon->pixel mapping from phase1 utilities.
from hgt_utils import hgt_name_for_latlon, latlon_to_hgt_pixel, bilinear_sample


def _now_ms() -> float:
    return time.perf_counter() * 1000.0


def query_opentopo_batch(url: str, latlons: List[Tuple[float, float]], timeout_s: float = 5.0) -> List[Optional[float]]:
    """
    Batch query OpenTopoData in /v1/<dataset> form:
      GET <url>?locations=lat,lon|lat,lon|...

    Returns elevations (meters) or None per input if missing.
    """
    if not latlons:
        return []
    loc = "|".join([f"{lat:.6f},{lon:.6f}" for lat, lon in latlons])
    r = requests.get(url, params={"locations": loc}, timeout=timeout_s)
    r.raise_for_status()
    j = r.json()

    out: List[Optional[float]] = [None] * len(latlons)

    if isinstance(j, dict) and isinstance(j.get("results"), list):
        results = j["results"]
        # OpenTopoData typically returns results in the same order as requested.
        for i in range(min(len(results), len(latlons))):
            elev = results[i].get("elevation", None)
            out[i] = None if elev is None else float(elev)
        return out

    # Fallback for odd proxies
    if isinstance(j, dict) and "elevation" in j and len(latlons) == 1:
        return [float(j["elevation"])]

    raise ValueError(f"Unknown OpenTopo JSON: {j}")


def _tile_latlon_bounds_from_name(name: str) -> Tuple[float, float]:
    """
    Given HGT tile like 'N50W123.hgt' (or without .hgt), return (lat0, lon0),
    the SW corner integer degrees.
    """
    base = name
    if base.endswith(".npz"):
        base = base[:-4]
    if base.endswith(".hgt"):
        base = base[:-4]
    if len(base) < 7:
        raise ValueError(f"Bad tile name: {name}")
    # Example base: N50W123 or S23E136
    ns = base[0]
    ew = base[3]
    lat_deg = int(base[1:3])
    lon_deg = int(base[4:7])
    lat0 = lat_deg if ns == "N" else -lat_deg
    lon0 = lon_deg if ew == "E" else -lon_deg
    return float(lat0), float(lon0)


@dataclass
class TileNPZ:
    path: Path
    tile_name: str   # e.g. N50W123.hgt
    lat0: float
    lon0: float
    n: int
    ps: int
    stride: int
    nx: int
    ny: int
    elev_scale_m: float
    mean_scale_m: float
    z_q: np.ndarray          # (K, latent_dim) int8
    z_scale: np.ndarray      # (latent_dim,) float32
    mean_q: np.ndarray       # (K,) int16

    @property
    def latent_dim(self) -> int:
        return int(self.z_q.shape[1])

    def decode_latent_and_mean(self, k: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        k: (B,) indices into patch list
        returns:
          z: (B, latent_dim) float32
          mean_m: (B,) float32
        """
        z = self.z_q[k].astype(np.float32) * self.z_scale[None, :]
        mean_m = self.mean_q[k].astype(np.float32) * float(self.mean_scale_m)
        return z, mean_m


def load_tile_npz(npz_path: Path, tile_name: Optional[str] = None) -> TileNPZ:
    d = np.load(npz_path, allow_pickle=False)
    # Required
    z_q = d["z_q"]
    z_scale = d["z_scale"]
    mean_q = d["mean_q"]
    n = int(d["n"])
    ps = int(d["ps"])
    stride = int(d["stride"])
    nx = int(d["nx"])
    ny = int(d["ny"])
    elev_scale_m = float(d["elev_scale_m"])
    mean_scale_m = float(d["mean_scale_m"])

    # Determine tile name and bounds
    if tile_name is None:
        # Try stored metadata
        if "tile" in d:
            t = d["tile"]
            if isinstance(t, np.ndarray):
                t = t.item()
            tile_name = str(t)
        else:
            # infer from filename
            tile_name = npz_path.stem + ".hgt"

    lat0, lon0 = _tile_latlon_bounds_from_name(tile_name)

    return TileNPZ(
        path=npz_path,
        tile_name=tile_name,
        lat0=lat0,
        lon0=lon0,
        n=n, ps=ps, stride=stride, nx=nx, ny=ny,
        elev_scale_m=elev_scale_m, mean_scale_m=mean_scale_m,
        z_q=z_q, z_scale=z_scale, mean_q=mean_q
    )


def find_tiles_in_bundle_dir(bundle_dir: Path) -> List[Path]:
    """
    Detect per-tile .npz files. Supports either:
      bundle_dir/tiles_hgt/*.npz
      bundle_dir/**/*.npz  (fallback)
    """
    if (bundle_dir / "tiles_hgt").is_dir():
        return sorted((bundle_dir / "tiles_hgt").glob("*.npz"))
    # fallback: any .npz under bundle_dir excluding meta.json / cache dirs
    return sorted([p for p in bundle_dir.rglob("*.npz") if p.is_file()])


def choose_provider(name: str) -> List[str]:
    """
    Pick a provider list for onnxruntime session.
    """
    avail = ort.get_available_providers()
    name = name.lower()
    if name in ("cuda", "cudaprovider", "gpu"):
        if "CUDAExecutionProvider" in avail:
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    if name in ("tensorrt", "trt"):
        if "TensorrtExecutionProvider" in avail:
            return ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]
    if name in ("cpu",):
        return ["CPUExecutionProvider"]
    # auto
    # Prefer CUDA if present, else CPU
    if "CUDAExecutionProvider" in avail:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def batch_bilinear_sample(patches: np.ndarray, sx: np.ndarray, sy: np.ndarray) -> np.ndarray:
    """
    patches: (B, ps, ps)
    sx, sy: (B,) float pixel coords in [0, ps-1]
    returns: (B,) sampled values
    """
    B, H, W = patches.shape
    x = np.clip(sx, 0.0, W - 1.0)
    y = np.clip(sy, 0.0, H - 1.0)

    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    x1 = np.minimum(x0 + 1, W - 1)
    y1 = np.minimum(y0 + 1, H - 1)

    fx = (x - x0).astype(np.float32)
    fy = (y - y0).astype(np.float32)

    v00 = patches[np.arange(B), y0, x0]
    v10 = patches[np.arange(B), y0, x1]
    v01 = patches[np.arange(B), y1, x0]
    v11 = patches[np.arange(B), y1, x1]

    v0 = v00 * (1 - fx) + v10 * fx
    v1 = v01 * (1 - fx) + v11 * fx
    return v0 * (1 - fy) + v1 * fy


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--decoder-onnx", required=True, help="Exported decoder ONNX (latent -> normalized patch).")
    ap.add_argument("--bundle", required=True, help="Bundle directory (bundle_latents) or packed sqlite (future).")
    ap.add_argument("--bundle-dir", default=None, help="Alias for --bundle (directory form).")
    ap.add_argument("--opentopo-url", default="http://127.0.0.1:5000/v1/mapzen", help="Local OpenTopoData endpoint.")
    ap.add_argument("--num-points", "--num", type=int, default=20000, help="How many random samples to evaluate.")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--batch-size", type=int, default=256, help="Decode batch size for ONNX.")
    ap.add_argument("--opentopo-batch", type=int, default=64, help="How many points per OpenTopo request.")
    ap.add_argument("--timeout-s", type=float, default=5.0)
    ap.add_argument("--max-tiles", type=int, default=0, help="If >0, limit tiles sampled (debug).")
    ap.add_argument("--ort-provider", default="auto", help="auto|cpu|cuda|tensorrt")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    bundle_path = Path(args.bundle_dir or args.bundle)
    if not bundle_path.exists():
        raise SystemExit(f"Bundle path not found: {bundle_path}")

    if bundle_path.is_file() and bundle_path.suffix.lower() == ".sqlite":
        raise SystemExit("This validator currently supports directory bundles; sqlite support can be added next.")
    if not bundle_path.is_dir():
        raise SystemExit("Expected --bundle to be a directory (bundle_latents).")

    tile_npzs = find_tiles_in_bundle_dir(bundle_path)
    if not tile_npzs:
        raise SystemExit(f"No .npz tiles found under {bundle_path}")

    if args.max_tiles and args.max_tiles > 0:
        tile_npzs = tile_npzs[: args.max_tiles]

    # Pre-load tile headers (small) and keep arrays memory-mapped by np.load;
    # we also keep a cache of opened tiles to avoid reopening files.
    tiles: List[TileNPZ] = [load_tile_npz(p, tile_name=p.stem + ".hgt") for p in tile_npzs]

    # Create ONNX session
    providers = choose_provider(args.ort_provider)
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1  # keep CPU predictable; GPU dominates anyway
    sess = ort.InferenceSession(str(args.decoder_onnx), sess_options=so, providers=providers)
    in_name = sess.get_inputs()[0].name

    if not args.quiet:
        print(json.dumps({
            "decoder_onnx": str(args.decoder_onnx),
            "bundle_dir": str(bundle_path),
            "tiles": len(tiles),
            "ort_providers": sess.get_providers(),
            "num_points": args.num_points,
            "batch_size": args.batch_size
        }, indent=2))

    # Sample random lat/lon points by sampling a tile then a uniform point inside it.
    # Avoid exact borders to prevent edge ambiguity; keep a small epsilon.
    eps = 1e-6
    samples: List[Tuple[int, float, float]] = []
    for _ in range(args.num_points):
        ti = random.randrange(len(tiles))
        t = tiles[ti]
        lat = random.uniform(t.lat0 + eps, t.lat0 + 1.0 - eps)
        lon = random.uniform(t.lon0 + eps, t.lon0 + 1.0 - eps)
        samples.append((ti, lat, lon))

    # OpenTopo ground truth (batched)
    gt: List[Optional[float]] = []
    t0 = _now_ms()
    for i in range(0, len(samples), args.opentopo_batch):
        batch = samples[i:i+args.opentopo_batch]
        latlons = [(lat, lon) for _, lat, lon in batch]
        try:
            gt.extend(query_opentopo_batch(args.opentopo_url, latlons, timeout_s=args.timeout_s))
        except Exception as e:
            # If the endpoint fails, mark these as None and keep going
            if not args.quiet:
                print(f"[warn] OpenTopo batch failed at {i}: {e}")
            gt.extend([None] * len(batch))
    opentopo_ms = _now_ms() - t0

    # Decode predictions in ONNX batches.
    errs: List[float] = []
    abs_errs: List[float] = []
    sq_err_sum = 0.0
    mae_sum = 0.0
    ok = 0
    fail = 0

    decode_ms_total = 0.0

    # We batch by grouping sample indices, but tiles differ. For simplicity we process in order:
    # - gather z/mean/sx/sy for the batch (may come from different tiles)
    # - run ONNX decoder for z batch
    # - sample and add mean/elev scale per sample
    i = 0
    while i < len(samples):
        j = min(i + args.batch_size, len(samples))
        batch = samples[i:j]
        B = len(batch)

        z_batch = None
        mean_batch = np.empty((B,), dtype=np.float32)
        elev_scale_batch = np.empty((B,), dtype=np.float32)
        sx_batch = np.empty((B,), dtype=np.float32)
        sy_batch = np.empty((B,), dtype=np.float32)
        gt_batch = gt[i:j]

        # Build batch latent vectors
        z_list = []
        for bi, (ti, lat, lon) in enumerate(batch):
            t = tiles[ti]
            # hgt_name_for_latlon returns (name, lat0, lon0) but we already know tile bounds;
            # still use the pixel mapping helper.
            px, py = latlon_to_hgt_pixel(lat, lon, t.lat0, t.lon0, t.n)

            # choose patch anchor on stride grid
            x0 = int(math.floor(px / t.stride) * t.stride)
            y0 = int(math.floor(py / t.stride) * t.stride)
            x0 = max(0, min(t.n - t.ps, x0))
            y0 = max(0, min(t.n - t.ps, y0))

            ix = int(x0 // t.stride)
            iy = int(y0 // t.stride)
            ix = max(0, min(t.nx - 1, ix))
            iy = max(0, min(t.ny - 1, iy))
            k = iy * t.nx + ix

            # Dequantize latent + mean
            z = t.z_q[k].astype(np.float32) * t.z_scale
            mean_m = float(t.mean_q[k]) * float(t.mean_scale_m)

            z_list.append(z)
            mean_batch[bi] = mean_m
            elev_scale_batch[bi] = float(t.elev_scale_m)
            sx_batch[bi] = float(px - x0)
            sy_batch[bi] = float(py - y0)

        z_batch = np.stack(z_list, axis=0).astype(np.float32)

        tdec0 = _now_ms()
        y = sess.run(None, {in_name: z_batch})[0]  # (B,1,ps,ps)
        decode_ms_total += (_now_ms() - tdec0)

        y = np.asarray(y, dtype=np.float32)
        # Accept a few common decoder export shapes:
        #  - (B, 1, ps, ps)  (preferred)
        #  - (B, ps, ps)
        #  - (B, ps*ps)
        if y.ndim == 4:
            if y.shape[1] == 1:
                patches = y[:, 0, :, :]
            else:
                raise RuntimeError(f"Unexpected decoder output shape: {y.shape}")
        elif y.ndim == 3:
            patches = y
        elif y.ndim == 2:
            # Flattened patches
            ps = int(math.sqrt(y.shape[1]))
            if ps * ps != y.shape[1]:
                raise RuntimeError(f"Unexpected decoder output shape: {y.shape}")
            patches = y.reshape((y.shape[0], ps, ps))
        else:
            raise RuntimeError(f"Unexpected decoder output shape: {y.shape}")
        pred_norm = batch_bilinear_sample(patches, sx_batch, sy_batch)  # (B,)
        pred_m = pred_norm * elev_scale_batch + mean_batch  # (B,)

        # Accumulate errors
        for bi in range(B):
            g = gt_batch[bi]
            if g is None:
                fail += 1
                continue
            e = float(pred_m[bi] - g)
            errs.append(e)
            ae = abs(e)
            abs_errs.append(ae)
            mae_sum += ae
            sq_err_sum += e * e
            ok += 1

        i = j

        if not args.quiet and ok > 0 and (ok % 5000) == 0:
            print(f"[progress] ok={ok} fail={fail} mae={mae_sum/ok:.3f} rmse={(sq_err_sum/ok)**0.5:.3f}")

    if ok == 0:
        raise SystemExit("No successful OpenTopo comparisons (all failed?). Check --opentopo-url.")

    mae = mae_sum / ok
    rmse = math.sqrt(sq_err_sum / ok)
    abs_arr = np.array(abs_errs, dtype=np.float32)
    p50 = float(np.percentile(abs_arr, 50))
    p90 = float(np.percentile(abs_arr, 90))
    p99 = float(np.percentile(abs_arr, 99))
    maxae = float(abs_arr.max())

    out = {
        "type": "validate_bundle",
        "ok": ok,
        "fail": fail,
        "num_points": args.num_points,
        "mae_m": mae,
        "rmse_m": rmse,
        "abs_p50_m": p50,
        "abs_p90_m": p90,
        "abs_p99_m": p99,
        "abs_max_m": maxae,
        "opentopo_time_ms": opentopo_ms,
        "decode_time_ms": decode_ms_total,
        "ort_providers": sess.get_providers(),
        "decoder_onnx": str(args.decoder_onnx),
        "bundle_dir": str(bundle_path),
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
