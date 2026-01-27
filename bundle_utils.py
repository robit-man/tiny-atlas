#!/usr/bin/env python3
"""
bundle_utils.py

Shared helpers for latent-atlas bundling and inference.

This file is used by:
- bake_latent_atlas.py
- infer_bundle_latlon.py
- quantize_latent_atlas.py
- (optionally) other packaging scripts

Tile .npz format (per tile):
  z_q            int8   [ny, nx, D]    quantized latents
  z_scale        float32[D]           per-channel scale (symmetric)
  mean_q         int16  [ny, nx]      quantized per-patch mean (meters / mean_scale_m)
  mean_scale_m   float32 scalar       mean quantization step in meters
  n, ps, stride, nx, ny int scalars   atlas geometry

For convenience, bake_latent_atlas also writes some identifiers like tile_key/lat0/lon0 or z/x/y.
"""

from __future__ import annotations

import io
import math
import os
import sqlite3
from typing import Dict, Tuple, Union

import numpy as np


# -------------------------
# Atlas geometry
# -------------------------

def atlas_grid_counts(n: int, ps: int, stride: int) -> Tuple[int, int]:
    """
    Return (nx, ny) patch anchor counts such that:
      - anchors start at 0
      - step = stride
      - last anchor hits exactly (n - ps), even if (n-ps) % stride != 0
    """
    if n <= ps:
        return (1, 1)
    nx = int(math.floor((n - ps) / stride)) + 1
    ny = int(math.floor((n - ps) / stride)) + 1
    if (nx - 1) * stride != (n - ps):
        nx += 1
    if (ny - 1) * stride != (n - ps):
        ny += 1
    return (nx, ny)


def anchor_xy(ix: int, iy: int, n: int, ps: int, stride: int) -> Tuple[int, int]:
    """
    Internal: anchor in pixel coordinates for index (ix, iy) for an n×n tile.
    """
    nx, ny = atlas_grid_counts(n, ps, stride)
    if ix < 0 or iy < 0 or ix >= nx or iy >= ny:
        raise IndexError(f"anchor index out of range ix={ix} iy={iy} nx={nx} ny={ny}")
    x = ix * stride
    y = iy * stride
    # ensure last hits edge exactly
    if ix == nx - 1:
        x = n - ps
    if iy == ny - 1:
        y = n - ps
    return int(x), int(y)


def atlas_anchor_xy(ix: int, iy: int, ps: int, stride: int, n: int) -> Tuple[int, int]:
    """
    Public API (matches script calls): (ix, iy, ps, stride, n) -> (x0, y0)
    """
    return anchor_xy(ix, iy, n, ps, stride)


def choose_anchor_for_point(px: float, py: float, n: int, ps: int, stride: int) -> Tuple[int, int, int, int]:
    """
    Choose nearest atlas anchor cell (ix, iy) for a point (px,py) in tile pixel space,
    and return (ix, iy, x0, y0) top-left of the patch.
    """
    nx, ny = atlas_grid_counts(n, ps, stride)
    # approximate index by dividing by stride
    ix = int(round(px / stride))
    iy = int(round(py / stride))
    ix = max(0, min(nx - 1, ix))
    iy = max(0, min(ny - 1, iy))
    x0, y0 = anchor_xy(ix, iy, n, ps, stride)
    return ix, iy, x0, y0


# -------------------------
# Quantization / dequantization
# -------------------------

def quantize_int8_per_channel(z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Symmetric int8 per-channel quantization over (H,W) dims.

    z: float32 [ny, nx, D]
    returns:
      q: int8   [ny, nx, D]
      scale: float32 [D] where z ≈ q * scale
    """
    if z.ndim != 3:
        raise ValueError(f"Expected z[ny,nx,D], got {z.shape}")
    z = z.astype(np.float32, copy=False)
    max_abs = np.max(np.abs(z), axis=(0, 1))  # [D]
    scale = max_abs / 127.0
    scale = np.where(scale < 1e-8, 1.0, scale).astype(np.float32)
    q = np.round(z / scale.reshape(1, 1, -1))
    q = np.clip(q, -127, 127).astype(np.int8)
    return q, scale


def dequantize_int8_per_channel(q: np.ndarray, scale: np.ndarray) -> np.ndarray:
    q = q.astype(np.float32, copy=False)
    scale = scale.astype(np.float32, copy=False)
    return q * scale.reshape(1, 1, -1)


def quantize_mean_int16(means: np.ndarray, scale_m: float = 0.5) -> Tuple[np.ndarray, float]:
    """
    Quantize per-patch mean elevations to int16 with a fixed meter step.
    """
    means = means.astype(np.float32, copy=False)
    q = np.round(means / float(scale_m))
    q = np.clip(q, -32768, 32767).astype(np.int16)
    return q, float(scale_m)


def dequantize_mean_int16(q: np.ndarray, scale_m: float) -> np.ndarray:
    q = q.astype(np.float32, copy=False)
    return q * float(scale_m)

def decode_patch(sess, z: np.ndarray) -> np.ndarray:
    """
    Run decoder ONNX session on latent vectors.
    Returns [ps, ps] float32 (normalized).
    """
    inp_name = sess.get_inputs()[0].name
    out = sess.run(None, {inp_name: z.astype(np.float32, copy=False)})[0]
    out = np.asarray(out)
    if out.ndim == 4:
        return out[0, 0]
    if out.ndim == 3:
        return out[0]
    return out


# -------------------------
# Terrarium helpers (for infer_bundle_latlon)
# -------------------------

def latlon_to_tile_xy(lat_deg: float, lon_deg: float, z: int) -> Tuple[int, int]:
    lat_rad = math.radians(max(min(lat_deg, 85.05112878), -85.05112878))
    n = 2 ** z
    xtile = int((lon_deg + 180.0) / 360.0 * n)
    ytile = int((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n)
    xtile = max(0, min(n - 1, xtile))
    ytile = max(0, min(n - 1, ytile))
    return xtile, ytile


def latlon_to_pixel(lat_deg: float, lon_deg: float, z: int, tile_size: int = 256) -> Tuple[float, float]:
    """
    Global pixel coordinate in the zoom plane (not local-to-tile).
    """
    lat_rad = math.radians(max(min(lat_deg, 85.05112878), -85.05112878))
    n = 2 ** z
    x = (lon_deg + 180.0) / 360.0 * n * tile_size
    y = (1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n * tile_size
    return x, y


def terr_bilinear_sample(tile: np.ndarray, fx: float, fy: float) -> float:
    H, W = tile.shape
    fx = max(0.0, min(W - 1.001, fx))
    fy = max(0.0, min(H - 1.001, fy))
    x0 = int(math.floor(fx)); y0 = int(math.floor(fy))
    x1 = min(W - 1, x0 + 1); y1 = min(H - 1, y0 + 1)
    dx = fx - x0; dy = fy - y0
    v00 = tile[y0, x0]; v10 = tile[y0, x1]
    v01 = tile[y1, x0]; v11 = tile[y1, x1]
    v0 = v00 * (1 - dx) + v10 * dx
    v1 = v01 * (1 - dx) + v11 * dx
    return float(v0 * (1 - dy) + v1 * dy)

# -------------------------
# Bundle readers
# -------------------------

def read_tile_npz(path: str) -> Dict[str, np.ndarray]:
    """
    Load a tile .npz from disk into a plain dict (so file handles don't leak).
    """
    with np.load(path, allow_pickle=False) as zf:
        return {k: zf[k] for k in zf.files}


def read_bundle_tile(bundle: str, tile_key: str) -> Dict[str, np.ndarray]:
    """
    Read a tile payload from either:
      - a bundle directory (contains tiles_hgt/ or tiles_zxy/)
      - a sqlite bundle created by pack_latent_sqlite.py (table: tiles(key,payload))
    """
    if os.path.isdir(bundle):
        for sub in ("tiles_hgt", "tiles_zxy"):
            p = os.path.join(bundle, sub, f"{tile_key}.npz")
            if os.path.isfile(p):
                return read_tile_npz(p)
        raise FileNotFoundError(f"Tile {tile_key} not found under {bundle}/tiles_hgt or tiles_zxy")

    # sqlite
    if not os.path.isfile(bundle):
        raise FileNotFoundError(bundle)

    conn = sqlite3.connect(bundle)
    try:
        row = conn.execute("SELECT payload FROM tiles WHERE key=?", (tile_key,)).fetchone()
        if not row:
            raise KeyError(f"Tile {tile_key} not found in sqlite bundle {bundle}")
        payload = row[0]
        with np.load(io.BytesIO(payload), allow_pickle=False) as zf:
            return {k: zf[k] for k in zf.files}
    finally:
        conn.close()
