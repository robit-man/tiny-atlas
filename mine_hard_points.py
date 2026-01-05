#!/usr/bin/env python3
"""Mine hard points (worst errors) vs OpenTopo.

Why:
  Once you're 'basically there', the best gains come from:
    - hard example mining
    - steep-terrain / ridge-line oversampling
    - training a tiny residual corrector

This script samples random points inside your *HGT tiles*, predicts via the model,
queries OpenTopo, and writes the top-K worst points to JSONL.

It reuses the same crop->mean-normalize->predict->bilinear-sample logic used in train_ddp/eval_latlon.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
from dataclasses import dataclass
from typing import List, Dict, Any, Tuple

import numpy as np
import torch
from tqdm import tqdm

from models import TerrainAutoencoder
from dataset_hgt import scan_hgt_tiles
from hgt_utils import decode_hgt, bilinear_sample, hgt_pixel_to_latlon
import requests


def query_opentopo(url: str, lat: float, lon: float, timeout_s: float = 3.0) -> float:
    r = requests.get(url, params={"locations": f"{lat:.6f},{lon:.6f}"}, timeout=timeout_s)
    r.raise_for_status()
    j = r.json()
    results = j.get("results") or []
    if results and "elevation" in results[0]:
        return float(results[0]["elevation"])
    raise ValueError(f"Unexpected OpenTopoData JSON: {j}")


def load_model(ckpt_path: str, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    cfg = ckpt["cfg"]
    ps = int(cfg["data"]["patch_size"])
    elev_scale_m = float(cfg["data"]["elev_scale_m"])
    mc = cfg["model"]
    model = TerrainAutoencoder(
        patch_size=ps,
        latent_dim=int(mc["latent_dim"]),
        d_model=int(mc["d_model"]),
        nhead=int(mc["nhead"]),
        ff_dim=int(mc["ff_dim"]),
        num_encoder_layers=int(mc["num_encoder_layers"]),
        num_decoder_layers=int(mc["num_decoder_layers"]),
        num_latent_tokens=int(mc["num_latent_tokens"]),
    )
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval().to(device)
    return model, cfg, ps, elev_scale_m


@torch.no_grad()
def predict_point(model, grid_m: np.ndarray, px: float, py: float, ps: int, elev_scale_m: float, device: torch.device) -> float:
    n = grid_m.shape[0]
    half = ps // 2
    x0 = int(max(0, min(n - ps, math.floor(px) - half)))
    y0 = int(max(0, min(n - ps, math.floor(py) - half)))
    crop = grid_m[y0:y0+ps, x0:x0+ps].astype(np.float32)
    mean_m = float(np.mean(crop))
    x_norm = (crop - mean_m) / elev_scale_m
    x_norm = np.clip(x_norm, -4.0, 4.0)
    x_t = torch.from_numpy(x_norm).unsqueeze(0).unsqueeze(0).to(device, non_blocking=True)
    y_hat, _ = model(x_t)
    y_hat = y_hat.squeeze(0).squeeze(0).detach().cpu().numpy()
    sx = float(px - x0); sy = float(py - y0)
    pred_norm = bilinear_sample(y_hat, sx, sy)
    return float(pred_norm * elev_scale_m + mean_m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--tiles-root", required=True)
    ap.add_argument("--opentopo-url", default="http://127.0.0.1:9011/v1/mapzen")
    ap.add_argument("--samples", type=int, default=5000)
    ap.add_argument("--topk", type=int, default=200)
    ap.add_argument("--max-tiles", type=int, default=0)
    ap.add_argument("--device", default=("cuda" if torch.cuda.is_available() else "cpu"))
    ap.add_argument("--out", default="hard_points.jsonl")
    args = ap.parse_args()

    device = torch.device(args.device)
    model, cfg, ps, elev_scale_m = load_model(args.checkpoint, device)
    tiles = scan_hgt_tiles(args.tiles_root, max_tiles=int(args.max_tiles), shuffle=True)

    worst: List[Tuple[float, Dict[str, Any]]] = []

    for _ in tqdm(range(int(args.samples)), desc="mine", unit="pt"):
        t = random.choice(tiles)
        try:
            grid = decode_hgt(t.path)
            if np.isnan(grid).any():
                m = np.nanmean(grid)
                grid = np.where(np.isnan(grid), m, grid)
        except Exception:
            continue

        n = grid.shape[0]
        px = random.uniform(0.0, n - 1.001)
        py = random.uniform(0.0, n - 1.001)
        lat, lon = hgt_pixel_to_latlon(px, py, t.lat0, t.lon0, n)

        try:
            gt = query_opentopo(args.opentopo_url, lat, lon)
        except Exception:
            continue

        pred = predict_point(model, grid, px, py, ps, elev_scale_m, device)
        err = float(pred - gt)
        rec = {
            "lat": float(lat), "lon": float(lon),
            "tile": os.path.basename(t.path),
            "lat0": int(t.lat0), "lon0": int(t.lon0),
            "px": float(px), "py": float(py),
            "pred_m": float(pred), "gt_m": float(gt), "err_m": err,
        }

        worst.append((abs(err), rec))
        worst.sort(key=lambda x: x[0], reverse=True)
        if len(worst) > int(args.topk):
            worst = worst[: int(args.topk)]

    with open(args.out, "w", encoding="utf-8") as f:
        for _, rec in worst:
            f.write(json.dumps(rec) + "\n")

    print(f"[ok] wrote top-{len(worst)} hard points to {args.out}")


if __name__ == "__main__":
    main()
