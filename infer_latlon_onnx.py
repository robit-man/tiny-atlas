#!/usr/bin/env python3
"""
Lat/lon -> elevation using a full autoencoder ONNX (no latent bundle).

Requires:
  - terrain_autoencoder.onnx exported with: export_onnx.py --full
  - HGT tiles at --tiles-root
"""
import argparse
import json
import math
import os
import sys
from collections import OrderedDict
from typing import Dict, Optional, Tuple

import numpy as np
import onnx
import onnxruntime as ort

from hgt_utils import hgt_name_for_latlon, decode_hgt, latlon_to_hgt_pixel, bilinear_sample


class TileCache:
    def __init__(self, maxsize: int):
        self.maxsize = max(1, int(maxsize))
        self._data: "OrderedDict[str, np.ndarray]" = OrderedDict()

    def get(self, path: str) -> np.ndarray:
        if path in self._data:
            self._data.move_to_end(path)
            return self._data[path]

        grid = decode_hgt(path)
        if np.isnan(grid).any():
            m = np.nanmean(grid)
            grid = np.where(np.isnan(grid), m, grid)

        self._data[path] = grid
        if len(self._data) > self.maxsize:
            self._data.popitem(last=False)
        return grid


def build_tile_index(tiles_root: str) -> Dict[str, str]:
    index: Dict[str, str] = {}
    for fn in os.listdir(tiles_root):
        low = fn.lower()
        if not (low.endswith(".hgt") or low.endswith(".hgt.gz") or low.endswith(".hgt.zip")):
            continue
        base = fn
        if low.endswith(".gz") or low.endswith(".zip"):
            base = os.path.splitext(fn)[0]
        if not base.lower().endswith(".hgt"):
            continue
        index[base] = os.path.join(tiles_root, fn)
    return index


def resolve_tile_path(tile_name: str, tiles_root: str, index: Dict[str, str]) -> Optional[str]:
    if tile_name in index:
        return index[tile_name]
    for suf in ("", ".gz", ".zip"):
        p = os.path.join(tiles_root, tile_name + suf)
        if os.path.isfile(p):
            return p
    return None


def load_onnx_meta(onnx_path: str) -> Dict[str, str]:
    model = onnx.load(onnx_path)
    return {p.key: p.value for p in model.metadata_props}


def parse_latlon_line(line: str) -> Optional[Tuple[float, float]]:
    s = line.strip()
    if not s:
        return None
    if s.lower() in {"q", "quit", "exit"}:
        raise EOFError()
    if "," in s:
        parts = [p.strip() for p in s.split(",") if p.strip()]
    else:
        parts = s.split()
    if len(parts) < 2:
        raise ValueError(f"Could not parse lat/lon from: {line!r}")
    return float(parts[0]), float(parts[1])


def infer_point(
    sess: ort.InferenceSession,
    patch_size: int,
    elev_scale_m: float,
    tile_cache: TileCache,
    tiles_root: str,
    tile_index: Dict[str, str],
    lat: float,
    lon: float,
) -> Dict[str, float]:
    tile_name, lat0, lon0 = hgt_name_for_latlon(lat, lon)
    path = resolve_tile_path(tile_name, tiles_root, tile_index)
    if path is None:
        raise FileNotFoundError(f"Tile not found for {tile_name} in {tiles_root}")

    grid = tile_cache.get(path)
    n = int(grid.shape[0])
    px, py = latlon_to_hgt_pixel(lat, lon, lat0, lon0, n)

    ps = int(patch_size)
    half = ps // 2
    x0 = int(max(0, min(n - ps, math.floor(px) - half)))
    y0 = int(max(0, min(n - ps, math.floor(py) - half)))
    crop = grid[y0:y0 + ps, x0:x0 + ps].astype(np.float32, copy=False)

    mean_m = float(np.mean(crop))
    x_norm = (crop - mean_m) / elev_scale_m
    x_norm = np.clip(x_norm, -4.0, 4.0)
    x = x_norm[None, None, :, :].astype(np.float32)

    inp_name = sess.get_inputs()[0].name
    y_hat = sess.run(None, {inp_name: x})[0]
    y_hat = np.asarray(y_hat)
    if y_hat.ndim == 4:
        y_hat = y_hat[0, 0]
    elif y_hat.ndim == 3:
        y_hat = y_hat[0]

    sx = float(px - x0)
    sy = float(py - y0)
    pred_norm = float(bilinear_sample(y_hat, sx, sy))
    pred_m = float(pred_norm * elev_scale_m + mean_m)

    return {
        "lat": float(lat),
        "lon": float(lon),
        "tile": tile_name,
        "pred_m": pred_m,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True, help="Full autoencoder ONNX (export_onnx.py --full)")
    ap.add_argument("--tiles-root", required=True)
    ap.add_argument("--provider", default="CPUExecutionProvider")
    ap.add_argument("--tile-cache", type=int, default=4)
    ap.add_argument("--patch-size", type=int, default=None, help="Override patch size if ONNX metadata is missing")
    ap.add_argument("--elev-scale-m", type=float, default=None, help="Override elev_scale_m if ONNX metadata is missing")
    ap.add_argument("--lat", type=float, required=False)
    ap.add_argument("--lon", type=float, required=False)
    args = ap.parse_args()

    meta = load_onnx_meta(args.onnx)
    model_type = meta.get("model_type", "").lower().strip()
    if model_type and model_type != "autoencoder":
        raise SystemExit("This ONNX is a decoder-only model. Re-export with --full for lat/lon queries.")

    patch_size = args.patch_size
    if patch_size is None and "patch_size" in meta:
        patch_size = int(meta["patch_size"])
    if patch_size is None:
        raise SystemExit("Missing patch_size. Re-export with --full or pass --patch-size.")

    elev_scale_m = args.elev_scale_m
    if elev_scale_m is None and "elev_scale_m" in meta:
        elev_scale_m = float(meta["elev_scale_m"])
    if elev_scale_m is None:
        raise SystemExit("Missing elev_scale_m. Re-export with --full or pass --elev-scale-m.")

    tiles_root = os.path.abspath(args.tiles_root)
    tile_index = build_tile_index(tiles_root)
    tile_cache = TileCache(args.tile_cache)

    try:
        sess = ort.InferenceSession(args.onnx, providers=[args.provider])
    except Exception:
        sess = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])

    if args.lat is not None and args.lon is not None:
        out = infer_point(
            sess, patch_size, elev_scale_m, tile_cache, tiles_root, tile_index,
            args.lat, args.lon
        )
        print(json.dumps(out))
        return

    for line in sys.stdin:
        try:
            parsed = parse_latlon_line(line)
            if parsed is None:
                continue
            lat, lon = parsed
            out = infer_point(
                sess, patch_size, elev_scale_m, tile_cache, tiles_root, tile_index,
                lat, lon
            )
            print(json.dumps(out))
            sys.stdout.flush()
        except EOFError:
            break
        except Exception as e:
            print(json.dumps({"error": str(e)}))
            sys.stdout.flush()


if __name__ == "__main__":
    main()
