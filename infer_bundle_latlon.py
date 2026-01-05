#!/usr/bin/env python3
"""Offline lat/lon inference from a baked latent atlas bundle (directory OR sqlite).

Supports:
- Directory bundle from bake_latent_atlas.py (meta.json + tiles_hgt/ or tiles_zxy/)
- SQLite bundle from pack_latent_sqlite.py (meta table + tiles table)

This script uses:
  decoder_onnx (export_onnx.py) + tile latent atlas (npz blobs)
to reconstruct a patch and sample the queried lat/lon.

CLI compatibility:
  - --bundle (preferred) or --bundle-dir (legacy)
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sqlite3
from typing import Any, Dict, Optional, Tuple

import numpy as np
import onnxruntime as ort
import requests

from hgt_utils import hgt_name_for_latlon, latlon_to_hgt_pixel, bilinear_sample
from bundle_utils import (
    latlon_to_tile_xy,
    latlon_to_pixel,
    terr_bilinear_sample,
    choose_anchor_for_point,
    dequantize_int8_per_channel,
    dequantize_mean_int16,
    decode_patch,
)


def query_opentopo(url: str, lat: float, lon: float, timeout_s: float = 4.0) -> float:
    """Query OpenTopoData /v1/<dataset> endpoint (canonical 'locations=lat,lon')."""
    r = requests.get(url, params={"locations": f"{lat:.6f},{lon:.6f}"}, timeout=timeout_s)
    r.raise_for_status()
    j = r.json()
    if isinstance(j, dict):
        results = j.get("results")
        if isinstance(results, list) and results:
            elev = results[0].get("elevation", None)
            if elev is not None:
                return float(elev)
        if "elevation" in j:
            return float(j["elevation"])
        if "elev" in j:
            return float(j["elev"])
    raise ValueError(f"Unknown OpenTopo JSON: {j}")


def _is_sqlite_file(p: str) -> bool:
    if not os.path.isfile(p):
        return False
    ext = os.path.splitext(p)[1].lower()
    if ext in (".sqlite", ".db", ".sqlite3"):
        return True
    # Heuristic check
    try:
        con = sqlite3.connect(p)
        cur = con.cursor()
        cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='tiles'")
        ok = cur.fetchone() is not None
        con.close()
        return ok
    except Exception:
        return False


def load_meta(bundle_path: str) -> Dict[str, Any]:
    if os.path.isdir(bundle_path):
        p = os.path.join(bundle_path, "meta.json")
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)

    if _is_sqlite_file(bundle_path):
        con = sqlite3.connect(bundle_path)
        try:
            cur = con.cursor()
            cur.execute("SELECT value FROM meta WHERE key=?", ("meta.json",))
            row = cur.fetchone()
            if row and row[0]:
                return json.loads(row[0])
        finally:
            con.close()

        # fallback: sidecar meta.json next to the sqlite
        sidecar = os.path.join(os.path.dirname(bundle_path), "meta.json")
        if os.path.isfile(sidecar):
            with open(sidecar, "r", encoding="utf-8") as f:
                return json.load(f)

    raise FileNotFoundError(f"Could not load meta.json from bundle path: {bundle_path}")


def load_tile_npz(bundle_path: str, mode: str, tile_id: str) -> np.lib.npyio.NpzFile:
    if os.path.isdir(bundle_path):
        if mode == "hgt":
            p = os.path.join(bundle_path, "tiles_hgt", tile_id + ".npz")
        else:
            p = os.path.join(bundle_path, "tiles_zxy", tile_id + ".npz")
        return np.load(p, allow_pickle=False)

    if not _is_sqlite_file(bundle_path):
        raise FileNotFoundError(f"Bundle path is not a directory or sqlite: {bundle_path}")

    con = sqlite3.connect(bundle_path)
    try:
        cur = con.cursor()
        cur.execute("SELECT blob FROM tiles WHERE tile_id=?", (tile_id,))
        row = cur.fetchone()
        if row is None:
            # legacy packers might have included .npz in tile_id
            cur.execute("SELECT blob FROM tiles WHERE tile_id=?", (tile_id + ".npz",))
            row = cur.fetchone()
        if row is None:
            raise KeyError(f"Tile not found in sqlite: {tile_id}")
        bio = io.BytesIO(row[0])
        return np.load(bio, allow_pickle=False)
    finally:
        con.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--decoder-onnx", required=True)
    ap.add_argument("--bundle", required=False, help="Bundle path (directory OR sqlite)")
    ap.add_argument("--bundle-dir", required=False, help="Alias for --bundle (legacy)")
    ap.add_argument("--lat", type=float, required=True)
    ap.add_argument("--lon", type=float, required=True)
    ap.add_argument("--residual-onnx", default=None, help="Optional residual corrector ONNX (export_residual_onnx.py)")
    ap.add_argument("--opentopo-url", default=None)
    ap.add_argument("--provider", default="CPUExecutionProvider", help="ORT provider (default CPUExecutionProvider)")
    args = ap.parse_args()

    bundle_path = args.bundle or args.bundle_dir
    if not bundle_path:
        raise SystemExit("Missing --bundle (or --bundle-dir alias).")

    meta = load_meta(bundle_path)
    mode = str(meta["mode"]).lower()

    tile_size = int(meta.get("tile_size", 3601)) if mode == "hgt" else int(meta["tile_size"])
    n = int(meta.get("hgt_grid_n", 3601)) if mode == "hgt" else tile_size
    ps = int(meta["patch_size"])
    stride = int(meta["stride"])
    latent_dim = int(meta["latent_dim"])
    elev_scale_m = float(meta["elev_scale_m"])
    mean_scale_m = float(meta["mean_scale_m"])

    # Determine tile + pixel coordinates in that tile
    if mode == "hgt":
        tile_id, lat0, lon0 = hgt_name_for_latlon(args.lat, args.lon)
        px, py = latlon_to_hgt_pixel(args.lat, args.lon, lat0, lon0, n)
        sx_sampler = bilinear_sample
    else:
        z = int(meta["zoom"])
        tile_size = int(meta["tile_size"])
        x, y = latlon_to_tile_xy(args.lat, args.lon, z)
        gx, gy = latlon_to_pixel(args.lat, args.lon, z, tile_size=tile_size)
        px = gx - x * tile_size
        py = gy - y * tile_size
        tile_id = f"{z}/{x}/{y}"
        sx_sampler = terr_bilinear_sample

    npz = load_tile_npz(bundle_path, mode, tile_id)
    z_q = npz["z_q"]
    z_scale = npz["z_scale"]
    mean_q = npz["mean_q"]

    # atlas grid dims
    nx = int(npz["nx"])
    ny = int(npz["ny"])

    ix, iy, x0, y0 = choose_anchor_for_point(px, py, n=n, ps=ps, stride=stride)
    atlas_idx = int(iy) * nx + int(ix)

    z = dequantize_int8_per_channel(z_q[atlas_idx:atlas_idx+1, :], z_scale)  # [1,D]
    mean_m = float(dequantize_mean_int16(mean_q[atlas_idx:atlas_idx+1], mean_scale_m)[0])

    # ORT sessions (fallback to CPU if provider missing)
    try:
        sess = ort.InferenceSession(args.decoder_onnx, providers=[args.provider])
    except Exception:
        sess = ort.InferenceSession(args.decoder_onnx, providers=["CPUExecutionProvider"])

    res_sess = None
    if args.residual_onnx:
        try:
            res_sess = ort.InferenceSession(args.residual_onnx, providers=[args.provider])
        except Exception:
            res_sess = ort.InferenceSession(args.residual_onnx, providers=["CPUExecutionProvider"])

    y_hat = decode_patch(sess, z)  # [ps, ps], normalized
    if res_sess is not None:
        # residual ONNX expects [1,1,ps,ps]
        inp_name = res_sess.get_inputs()[0].name
        y_in = y_hat[None, None, :, :].astype(np.float32)
        residual = res_sess.run(None, {inp_name: y_in})[0]
        residual = np.asarray(residual)
        if residual.ndim == 4:
            residual = residual[0, 0]
        elif residual.ndim == 3:
            residual = residual[0]
        y_hat = y_hat + residual

    sx = float(px - x0)
    sy = float(py - y0)
    pred_norm = sx_sampler(y_hat, sx, sy)
    pred_m = float(pred_norm * elev_scale_m + mean_m)

    gt = None
    gt_err = None
    if args.opentopo_url:
        try:
            gt = query_opentopo(args.opentopo_url, args.lat, args.lon)
        except Exception as e:
            gt_err = str(e)

    out = {
        "lat": args.lat, "lon": args.lon,
        "mode": mode,
        "tile": tile_id,
        "pred_m": pred_m,
        "opentopo_m": gt,
        "pred_minus_opentopo_m": (pred_m - gt) if gt is not None else None,
        "opentopo_error": gt_err,
        "atlas_ix": int(ix), "atlas_iy": int(iy),
        "patch_size": ps,
        "stride": stride,
        "tile_n": int(n),
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
