#!/usr/bin/env python3
"""Train a small residual corrector on top of a frozen autoencoder.

This is optional, but it's the cleanest 'steep terrain polish' step:
  - freeze your AE checkpoint
  - train ResidualConvNet to predict (x_norm - y_hat_norm)
  - optionally focus on steep patches (high gradient magnitude)

Output:
  out_dir/residual.pt  (state_dict)
  out_dir/residual_cfg.json
"""
from __future__ import annotations

import argparse
import json
import os
import math

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset_hgt import HGTCropDataset
from models import TerrainAutoencoder
from residual_models import ResidualConvNet


def grad_mag(x: torch.Tensor) -> torch.Tensor:
    # x: [B,1,H,W]
    dx = x[..., :, 1:] - x[..., :, :-1]
    dy = x[..., 1:, :] - x[..., :-1, :]
    # pad to [B,1,H,W]
    dx = torch.nn.functional.pad(dx, (0, 1, 0, 0))
    dy = torch.nn.functional.pad(dy, (0, 0, 0, 1))
    return torch.sqrt(dx * dx + dy * dy + 1e-8)


def load_ae(ckpt_path: str, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    cfg = ckpt["cfg"]
    ps = int(cfg["data"]["patch_size"])
    mc = cfg["model"]
    ae = TerrainAutoencoder(
        patch_size=ps,
        latent_dim=int(mc["latent_dim"]),
        d_model=int(mc["d_model"]),
        nhead=int(mc["nhead"]),
        ff_dim=int(mc["ff_dim"]),
        num_encoder_layers=int(mc["num_encoder_layers"]),
        num_decoder_layers=int(mc["num_decoder_layers"]),
        num_latent_tokens=int(mc["num_latent_tokens"]),
    )
    ae.load_state_dict(ckpt["model"], strict=True)
    ae.eval().to(device)
    for p in ae.parameters():
        p.requires_grad_(False)
    return ae, cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--tiles-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default=("cuda" if torch.cuda.is_available() else "cpu"))
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--steep-only", action="store_true", help="oversample steep patches")
    ap.add_argument("--steep-thresh", type=float, default=0.02, help="threshold on normalized grad magnitude")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(args.device)

    ae, cfg = load_ae(args.checkpoint, device)
    ps = int(cfg["data"]["patch_size"])
    elev_scale_m = float(cfg["data"]["elev_scale_m"])

    ds = HGTCropDataset(
        tiles_root=args.tiles_root,
        patch_size=ps,
        elev_scale_m=elev_scale_m,
        max_tiles=int(cfg["data"].get("max_tiles", 0)),
        shuffle_tiles=True,
        cache_tiles=int(cfg["data"].get("cache_tiles", 32)),
        crops_per_tile=8,
    )
    loader = DataLoader(ds, batch_size=int(args.batch), shuffle=True, num_workers=int(args.num_workers), pin_memory=True, drop_last=True)

    res = ResidualConvNet(channels=32).to(device)
    opt = torch.optim.AdamW(res.parameters(), lr=float(args.lr), weight_decay=1e-4)
    loss_fn = nn.L1Loss()

    step = 0
    for ep in range(int(args.epochs)):
        for batch in loader:
            x = batch["input"].to(device, non_blocking=True)  # [B,1,ps,ps] normalized input
            with torch.no_grad():
                y_hat, _ = ae(x)  # normalized output

            # target residual in normalized space
            target = (x - y_hat).detach()

            if args.steep_only:
                gm = grad_mag(x)
                mask = (gm.mean(dim=(1,2,3)) > float(args.steep_thresh))
                if mask.sum().item() < 1:
                    continue
                x = x[mask]
                y_hat = y_hat[mask]
                target = target[mask]

            pred_res = res(y_hat)
            loss = loss_fn(pred_res, target)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(res.parameters(), 1.0)
            opt.step()

            if step % 50 == 0:
                print(json.dumps({"epoch": ep, "step": step, "loss_l1": float(loss.item()), "batch": int(x.shape[0])}))
            step += 1

    out_pt = os.path.join(args.out_dir, "residual.pt")
    torch.save({"state_dict": res.state_dict(), "cfg": {"channels": 32}}, out_pt)

    out_cfg = os.path.join(args.out_dir, "residual_cfg.json")
    json.dump(
        {
            "checkpoint": os.path.abspath(args.checkpoint),
            "patch_size": ps,
            "elev_scale_m": elev_scale_m,
            "residual_channels": 32,
            "note": "ResidualConvNet expects normalized patches (same as AE output). Add residual to AE output.",
        },
        open(out_cfg, "w", encoding="utf-8"),
        indent=2,
    )

    print(f"[ok] wrote {out_pt} and {out_cfg}")


if __name__ == "__main__":
    main()
