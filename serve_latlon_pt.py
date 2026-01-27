#!/usr/bin/env python3
"""
Fast, repeatable lat/lon -> elevation inference using a PyTorch checkpoint.

Usage (one-off):
  python3 serve_latlon_pt.py --checkpoint best.pt --tiles-root /path/to/tiles --lat 37.7749 --lon -122.4194

Usage (stream):
  python3 serve_latlon_pt.py --checkpoint best.pt --tiles-root /path/to/tiles
  # then type lines like: 37.7749 -122.4194
"""
import argparse
import json
import math
import os
import sys
from collections import OrderedDict
from typing import Dict, Optional, Tuple

import numpy as np
import torch

from models import TerrainAutoencoder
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


def load_model(checkpoint: str, device: str) -> Tuple[TerrainAutoencoder, int, float]:
    ckpt = torch.load(checkpoint, map_location=device)
    cfg = ckpt["cfg"]
    patch_size = int(cfg["data"]["patch_size"])
    elev_scale_m = float(cfg["data"]["elev_scale_m"])
    model_cfg = cfg["model"]

    model = TerrainAutoencoder(
        patch_size=patch_size,
        latent_dim=int(model_cfg["latent_dim"]),
        d_model=int(model_cfg["d_model"]),
        nhead=int(model_cfg["nhead"]),
        ff_dim=int(model_cfg["ff_dim"]),
        num_encoder_layers=int(model_cfg["num_encoder_layers"]),
        num_decoder_layers=int(model_cfg["num_decoder_layers"]),
        num_latent_tokens=int(model_cfg["num_latent_tokens"]),
    ).to(device)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    return model, patch_size, elev_scale_m


def predict_latlon(
    model: TerrainAutoencoder,
    patch_size: int,
    elev_scale_m: float,
    tile_cache: TileCache,
    tiles_root: str,
    tile_index: Dict[str, str],
    lat: float,
    lon: float,
    device: str,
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
    x = torch.from_numpy(x_norm).unsqueeze(0).unsqueeze(0).to(device)

    with torch.inference_mode():
        y_hat, _ = model(x)

    y_hat = y_hat.squeeze(0).squeeze(0).detach().cpu().numpy()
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--tiles-root", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--tile-cache", type=int, default=4, help="Number of decoded HGT tiles to keep in memory")
    ap.add_argument("--lat", type=float, required=False)
    ap.add_argument("--lon", type=float, required=False)
    args = ap.parse_args()

    tiles_root = os.path.abspath(args.tiles_root)
    tile_index = build_tile_index(tiles_root)
    tile_cache = TileCache(args.tile_cache)

    model, patch_size, elev_scale_m = load_model(args.checkpoint, args.device)

    if args.lat is not None and args.lon is not None:
        out = predict_latlon(
            model, patch_size, elev_scale_m, tile_cache, tiles_root, tile_index,
            args.lat, args.lon, args.device
        )
        print(json.dumps(out))
        return

    # Stream mode: read lat/lon pairs from stdin.
    for line in sys.stdin:
        try:
            parsed = parse_latlon_line(line)
            if parsed is None:
                continue
            lat, lon = parsed
            out = predict_latlon(
                model, patch_size, elev_scale_m, tile_cache, tiles_root, tile_index,
                lat, lon, args.device
            )
            print(json.dumps(out))
            sys.stdout.flush()
        except EOFError:
            break
        except Exception as e:
            err = {"error": str(e)}
            print(json.dumps(err))
            sys.stdout.flush()


if __name__ == "__main__":
    main()
