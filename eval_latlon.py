#!/usr/bin/env python3
import argparse, math, json, os
import numpy as np
import torch
import requests

from models import TerrainAutoencoder
from hgt_utils import hgt_name_for_latlon, decode_hgt, latlon_to_hgt_pixel, bilinear_sample


def query_opentopo(url: str, lat: float, lon: float, timeout_s: float = 3.0) -> float:
    """
    Query OpenTopoData in /v1/<dataset> form:
      GET <url>?locations=lat,lon
    Example:
      http://127.0.0.1:5000/v1/mapzen?locations=37.774900,-122.419400
    """
    r = requests.get(
        url,
        params={"locations": f"{lat:.6f},{lon:.6f}"},
        timeout=timeout_s,
    )
    r.raise_for_status()
    j = r.json()

    # OpenTopoData canonical response shape:
    # {"results":[{"dataset":"mapzen","elevation":17.0,"location":{"lat":...,"lng":...}}],"status":"OK"}
    if isinstance(j, dict):
        results = j.get("results")
        if isinstance(results, list) and results:
            elev = results[0].get("elevation", None)
            if elev is not None:
                return float(elev)

        # fallback: some proxies might return {"elevation": ...} directly
        if "elevation" in j:
            return float(j["elevation"])
        if "elev" in j:
            return float(j["elev"])

    raise ValueError(f"Unknown OpenTopo JSON: {j}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--tiles-root", required=False)
    ap.add_argument("--mapzen-root", required=False, help="Alias for --tiles-root (legacy)")
    ap.add_argument("--lat", type=float, required=True)
    ap.add_argument("--lon", type=float, required=True)
    ap.add_argument("--opentopo-url", default="http://127.0.0.1:5000/v1/mapzen")
    ap.add_argument("--opentopo-timeout-s", type=float, default=3.0)
    args = ap.parse_args()

    tiles_root = args.tiles_root or args.mapzen_root
    if not tiles_root:
        raise SystemExit("Missing --tiles-root (or --mapzen-root alias).")

    ckpt = torch.load(args.checkpoint, map_location="cpu")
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
    )
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()

    gt = None
    gt_err = None
    try:
        gt = query_opentopo(args.opentopo_url, args.lat, args.lon, timeout_s=args.opentopo_timeout_s)
    except Exception as e:
        gt_err = str(e)

    name, lat0, lon0 = hgt_name_for_latlon(args.lat, args.lon)

    # support .hgt / .hgt.gz / .hgt.zip
    cand = [
        os.path.join(tiles_root, name),
        os.path.join(tiles_root, name + ".gz"),
        os.path.join(tiles_root, name + ".zip"),
    ]
    path = next((p for p in cand if os.path.isfile(p)), None)
    if path is None:
        raise FileNotFoundError(f"Tile not found for {name} in {tiles_root}")

    grid = decode_hgt(path)
    if np.isnan(grid).any():
        m = np.nanmean(grid)
        grid = np.where(np.isnan(grid), m, grid)

    n = int(grid.shape[0])
    px, py = latlon_to_hgt_pixel(args.lat, args.lon, lat0, lon0, n)

    ps = int(patch_size)
    half = ps // 2
    x0 = int(max(0, min(n - ps, math.floor(px) - half)))
    y0 = int(max(0, min(n - ps, math.floor(py) - half)))
    crop = grid[y0:y0 + ps, x0:x0 + ps].astype(np.float32)

    mean_m = float(np.mean(crop))
    x_norm = (crop - mean_m) / elev_scale_m
    x_norm = np.clip(x_norm, -4.0, 4.0)
    x = torch.from_numpy(x_norm).unsqueeze(0).unsqueeze(0)

    with torch.no_grad():
        y_hat, _ = model(x)

    y_hat = y_hat.squeeze(0).squeeze(0).cpu().numpy()

    sx = float(px - x0)
    sy = float(py - y0)

    # Model prediction at query point
    pred_norm = float(bilinear_sample(y_hat, sx, sy))
    pred_m = float(pred_norm * elev_scale_m + mean_m)

    # "Ground truth" from the *source HGT tile* at the query point
    # (This disambiguates: model-vs-tile error vs tile-vs-OpenTopo mismatch.)
    hgt_m = float(bilinear_sample(crop, sx, sy))

    out = {
        "lat": float(args.lat),
        "lon": float(args.lon),
        "tile": name,
        "tile_path": path,
        "hgt_grid_n": n,

        # pixel bookkeeping (useful for debugging systematic offsets)
        "px_py": [float(px), float(py)],
        "crop_xy0": [int(x0), int(y0)],
        "crop_sx_sy": [float(sx), float(sy)],

        # values (meters)
        "pred_m": float(pred_m),
        "hgt_m": float(hgt_m),
        "opentopo_m": (float(gt) if gt is not None else None),

        # deltas (meters)
        "pred_minus_hgt_m": float(pred_m - hgt_m),
        "hgt_minus_opentopo_m": (float(hgt_m - gt) if gt is not None else None),
        "pred_minus_opentopo_m": (float(pred_m - gt) if gt is not None else None),

        # context
        "crop_mean_m": float(mean_m),
        "elev_scale_m": float(elev_scale_m),
        "opentopo_error": gt_err,
    }

    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

