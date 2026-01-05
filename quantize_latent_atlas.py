#!/usr/bin/env python3
"""Quantize an existing (float) latent atlas directory into int8/int16.

Use this if you first baked float z arrays (or you want to re-quantize with a different policy).

Input tile npz must contain:
  - z: float32 [P,D]
  - mean_m: float32 [P]
  - n, ps, stride, nx, ny

Output tile npz matches the 'bundle_utils' spec.
"""
from __future__ import annotations

import argparse
import os
import numpy as np
from tqdm import tqdm

from bundle_utils import quantize_int8_per_channel, quantize_mean_int16


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--mean-scale-m", type=float, default=0.5)
    ap.add_argument("--glob", default="**/*.npz")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # collect npz files
    import glob
    paths = glob.glob(os.path.join(args.in_dir, args.glob), recursive=True)
    paths = [p for p in paths if os.path.isfile(p)]
    if not paths:
        raise SystemExit(f"No .npz found under {args.in_dir} (glob={args.glob})")

    for p in tqdm(paths, desc="quantize", unit="file"):
        rel = os.path.relpath(p, args.in_dir)
        outp = os.path.join(args.out_dir, rel)
        os.makedirs(os.path.dirname(outp), exist_ok=True)

        z = None
        mean_m = None
        with np.load(p) as zf:
            if "z" in zf:
                z = zf["z"].astype(np.float32)
            elif "z_f32" in zf:
                z = zf["z_f32"].astype(np.float32)
            else:
                # already quantized?
                if "z_q" in zf and "z_scale" in zf:
                    # passthrough
                    np.savez_compressed(outp, **{k: zf[k] for k in zf.files})
                    continue
                raise SystemExit(f"{p}: missing z or z_f32")

            if "mean_m" in zf:
                mean_m = zf["mean_m"].astype(np.float32)
            else:
                raise SystemExit(f"{p}: missing mean_m")

            n = int(zf["n"])
            ps = int(zf["ps"])
            stride = int(zf["stride"])
            nx = int(zf["nx"])
            ny = int(zf["ny"])

        z_q, z_scale = quantize_int8_per_channel(z)
        mean_q, ms = quantize_mean_int16(mean_m, mean_scale_m=float(args.mean_scale_m))

        np.savez_compressed(
            outp,
            z_q=z_q.astype(np.int8),
            z_scale=z_scale.astype(np.float32),
            mean_q=mean_q.astype(np.int16),
            mean_scale_m=np.array(float(ms), dtype=np.float32),
            n=np.array(n, dtype=np.int32),
            ps=np.array(ps, dtype=np.int32),
            stride=np.array(stride, dtype=np.int32),
            nx=np.array(nx, dtype=np.int32),
            ny=np.array(ny, dtype=np.int32),
        )

    print(f"[ok] wrote quantized atlas to: {args.out_dir}")


if __name__ == "__main__":
    main()
