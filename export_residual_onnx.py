#!/usr/bin/env python3
"""Export ResidualConvNet to ONNX.

Usage:
  python export_residual_onnx.py --residual-pt out/residual.pt --out bundle/residual.onnx --patch-size 128
"""
from __future__ import annotations

import argparse
import os
import torch

from residual_models import ResidualConvNet


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--residual-pt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--patch-size", type=int, required=True)
    ap.add_argument("--opset", type=int, default=17)
    args = ap.parse_args()

    ck = torch.load(args.residual_pt, map_location="cpu")
    cfg = ck.get("cfg", {}) or {}
    channels = int(cfg.get("channels", 32))

    model = ResidualConvNet(channels=channels)
    model.load_state_dict(ck["state_dict"], strict=True)
    model.eval()

    dummy = torch.zeros((1,1,int(args.patch_size),int(args.patch_size)), dtype=torch.float32)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.onnx.export(
        model,
        dummy,
        args.out,
        input_names=["y_hat_norm"],
        output_names=["residual_norm"],
        dynamic_axes=None,
        opset_version=int(args.opset),
    )
    print(f"[ok] wrote {args.out}")


if __name__ == "__main__":
    main()
