#!/usr/bin/env python3
"""
bake_latent_atlas.py

Phase-2 sharding step: convert raw elevation tiles into a per-tile, quantized latent atlas.

This version supports **multi-GPU sharding** via torchrun (DDP-style inference):
  torchrun --standalone --nproc_per_node=3 bake_latent_atlas.py ...

Key points:
- Each rank processes a disjoint subset of tiles (static sharding: tiles[rank::world_size])
- Output format stays compatible with infer_bundle_latlon.py / pack_latent_sqlite.py:
    z_q (int8)           [ny, nx, D]
    z_scale (float32)    [D]  (per-channel scale)
    mean_q (int16)       [ny, nx]
    mean_scale_m (float32 scalar)
    n, ps, stride, nx, ny (int scalars)

Notes:
- Adds optional --mode {hgt,terrarium,auto} for README compatibility; it’s inferred if omitted.
- For A100s, you can usually push --batch-size way higher than 16 (try 256 or 512) to reduce overhead.
"""
import argparse
import json
import math
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
from tqdm import tqdm

from models import TerrainAutoencoder
from hgt_utils import decode_hgt, parse_hgt_name
try:
    from mapzen_terrarium import terrarium_decode as decode_terrarium
except Exception:
    decode_terrarium = None  # Terrarium support unavailable

from bundle_utils import (
    atlas_grid_counts,
    atlas_anchor_xy,
    quantize_int8_per_channel,
    quantize_mean_int16,
)

# -------------------------
# Distributed helpers
# -------------------------

def _dist_init() -> Tuple[bool, int, int, int]:
    """
    Initialize torch.distributed (env://) if launched with torchrun.
    Returns: (is_dist, rank, world_size, local_rank)
    """
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size <= 1:
        return (False, 0, 1, 0)

    # Only init once
    if not dist.is_available():
        raise RuntimeError("torch.distributed not available, but WORLD_SIZE > 1.")
    if not dist.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend, init_method="env://")

    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    return (True, rank, world_size, local_rank)


def _dist_barrier():
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def _dist_destroy():
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def _now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# -------------------------
# Tile listing / keys
# -------------------------

_HGT_EXT_RE = re.compile(r"\.hgt(\.gz|\.zip)?$", re.IGNORECASE)

def list_hgt_tiles(root: str) -> List[str]:
    rootp = Path(root)
    if not rootp.exists():
        raise FileNotFoundError(root)
    out = []
    # include .hgt, .hgt.gz, .hgt.zip
    for p in rootp.rglob("*"):
        if not p.is_file():
            continue
        if _HGT_EXT_RE.search(p.name):
            out.append(str(p))
    out.sort()
    return out


def list_terrarium_tiles(root: str, zoom: int, tile_size: int = 256) -> List[Tuple[int, int, int, str]]:
    """
    Expected path pattern: <root>/<z>/<x>/<y>.png
    Returns list of (z, x, y, path) for given zoom.
    """
    rootp = Path(root)
    zdir = rootp / str(zoom)
    if not zdir.exists():
        raise FileNotFoundError(f"Zoom dir not found: {zdir}")
    tiles = []
    for xdir in sorted([p for p in zdir.iterdir() if p.is_dir()], key=lambda p: int(p.name) if p.name.isdigit() else p.name):
        if not xdir.name.isdigit():
            continue
        x = int(xdir.name)
        for p in xdir.glob("*.png"):
            yname = p.stem
            if not yname.isdigit():
                continue
            y = int(yname)
            tiles.append((zoom, x, y, str(p)))
    tiles.sort(key=lambda t: (t[0], t[1], t[2]))
    return tiles


def tile_key_from_hgt_path(tile_path: str) -> str:
    """
    Canonical key: N50W123 (no extension). Supports .hgt, .hgt.gz, .hgt.zip.
    """
    base = os.path.basename(tile_path)
    # strip compression suffix
    if base.lower().endswith(".gz") or base.lower().endswith(".zip"):
        base = base.rsplit(".", 1)[0]
    # ensure endswith .hgt
    if not base.lower().endswith(".hgt"):
        raise ValueError(f"Not an HGT-like filename: {tile_path}")
    # parse_hgt_name expects full name like N50W123.hgt
    lat0, lon0 = parse_hgt_name(base)
    # return without extension
    return base[:-4], lat0, lon0


def tile_key_from_zxy(z: int, x: int, y: int) -> str:
    return f"z{z}_x{x}_y{y}"


# -------------------------
# Encoding
# -------------------------

@torch.inference_mode()
def _encode_tile_grid_rowwise(
    model: TerrainAutoencoder,
    tile: np.ndarray,
    *,
    ps: int,
    stride: int,
    elev_scale_m: float,
    device: torch.device,
    batch_size: int,
) -> Tuple[np.ndarray, np.ndarray, int, int, int]:
    """
    Encode a full tile into latent grid + mean grid using a memory-safe row-wise unfolding.
    Returns:
      z: float32 [ny, nx, D]
      means: float32 [ny, nx]
      n, nx, ny
    """
    if tile.ndim != 2 or tile.shape[0] != tile.shape[1]:
        raise ValueError(f"Expected square 2D tile, got {tile.shape}")

    n = int(tile.shape[0])
    nx, ny = atlas_grid_counts(n, ps, stride)

    # Move tile once; keep in float32 for stable means.
    tile_t = torch.from_numpy(tile).unsqueeze(0).unsqueeze(0).to(device=device, dtype=torch.float32)

    # Determine latent dim once
    latent_dim = getattr(model, "latent_dim", None)
    if latent_dim is None:
        # fallback: read from encoder output
        dummy = torch.zeros((1, 1, ps, ps), device=device, dtype=torch.float32)
        z0 = model.encoder(dummy)
        latent_dim = int(z0.shape[-1])

    z_out = np.zeros((ny, nx, latent_dim), dtype=np.float32)
    mean_out = np.zeros((ny, nx), dtype=np.float32)

    use_amp = (device.type == "cuda")
    autocast = torch.cuda.amp.autocast if use_amp else torch.cpu.amp.autocast

    # For x-direction, base unfold count:
    if n <= ps:
        nx_base = 1
    else:
        nx_base = int(math.floor((n - ps) / stride)) + 1
    need_extra_col = (nx > nx_base)

    for iy in range(ny):
        _, y0 = atlas_anchor_xy(0, iy, ps, stride, n)

        # (1,1,ps,n)
        row = tile_t[:, :, y0:y0 + ps, :]

        if n <= ps:
            patches = row[:, :, :, :ps].contiguous()  # (1,1,ps,ps)
            patches = patches.unsqueeze(1)  # (1,1,1,ps,ps) -> we'll reshape below
            patches = patches.reshape(1, 1, ps, ps)
        else:
            # base patches: (1,1,ps,nx_base,ps)
            p = row.unfold(3, ps, stride)
            # -> (1,nx_base,1,ps,ps)
            p = p.permute(0, 3, 1, 2, 4).contiguous()
            patches = p.view(nx_base, 1, ps, ps)

            if need_extra_col:
                # append exact edge patch at x0 = n-ps
                last = row[:, :, :, n - ps:n].contiguous().view(1, 1, ps, ps)
                patches = torch.cat([patches, last], dim=0)

        if patches.shape[0] != nx:
            # Safety: should match atlas_grid_counts
            raise RuntimeError(f"Patch count mismatch: got {patches.shape[0]} expected {nx} (n={n}, ps={ps}, stride={stride})")

        # per-patch mean center
        means = patches.view(nx, -1).mean(dim=1)  # float32
        mean_out[iy, :] = means.detach().cpu().numpy()

        x = (patches - means.view(nx, 1, 1, 1)) / float(elev_scale_m)
        x = x.clamp(-4.0, 4.0)

        # encode in batches
        for i0 in range(0, nx, batch_size):
            i1 = min(nx, i0 + batch_size)
            xb = x[i0:i1].to(device=device, non_blocking=True)
            with autocast(dtype=torch.float16, enabled=use_amp):
                zb = model.encoder(xb)  # (B, D)
            z_out[iy, i0:i1, :] = zb.float().detach().cpu().numpy()

    return z_out, mean_out, n, nx, ny


def _save_npz(out_path: str, payload: dict, compress: bool = True):
    tmp = out_path + ".tmp"
    if compress:
        np.savez_compressed(tmp, **payload)
    else:
        np.savez(tmp, **payload)
    os.replace(tmp, out_path)


# -------------------------
# Baking routines
# -------------------------

def bake_hgt(
    args,
    model: TerrainAutoencoder,
    device: torch.device,
    *,
    is_dist: bool,
    rank: int,
    world_size: int,
):
    tiles = list_hgt_tiles(args.tiles_root)
    if args.max_tiles and args.max_tiles > 0:
        tiles = tiles[:args.max_tiles]

    # shard
    if is_dist and world_size > 1:
        tiles = tiles[rank::world_size]

    out_dir = Path(args.out_dir)
    tiles_dir = out_dir / "tiles_hgt"
    tiles_dir.mkdir(parents=True, exist_ok=True)

    # progress only on rank0 by default
    pbar = tqdm(tiles, desc=f"[rank{rank}] bake_hgt", disable=(not args.progress_all_ranks and rank != 0))

    processed = 0
    skipped = 0
    failed = 0

    for tile_path in pbar:
        try:
            key, lat0, lon0 = tile_key_from_hgt_path(tile_path)
            out_path = tiles_dir / f"{key}.npz"

            if args.skip_existing and out_path.exists():
                skipped += 1
                continue

            grid = decode_hgt(tile_path)
            if np.isnan(grid).any():
                m = float(np.nanmean(grid))
                grid = np.where(np.isnan(grid), m, grid)

            z, means, n, nx, ny = _encode_tile_grid_rowwise(
                model, grid.astype(np.float32),
                ps=args.patch_size, stride=args.stride, elev_scale_m=args.elev_scale_m,
                device=device, batch_size=args.batch_size,
            )

            z_q, z_scale = quantize_int8_per_channel(z)
            mean_q, mean_scale_m = quantize_mean_int16(means, scale_m=args.mean_scale_m)

            payload = dict(
                z_q=z_q.astype(np.int8),
                z_scale=z_scale.astype(np.float32),
                mean_q=mean_q.astype(np.int16),
                mean_scale_m=np.float32(mean_scale_m),
                n=np.int32(n),
                ps=np.int32(args.patch_size),
                stride=np.int32(args.stride),
                nx=np.int32(nx),
                ny=np.int32(ny),
                tile_key=key,
                lat0=np.int32(lat0),
                lon0=np.int32(lon0),
            )
            _save_npz(str(out_path), payload, compress=(not args.no_compress))
            processed += 1
        except Exception as e:
            failed += 1
            if args.log_errors:
                err_path = out_dir / f"errors_rank{rank}.log"
                with open(err_path, "a", encoding="utf-8") as f:
                    f.write(f"[{_now_utc_iso()}] {tile_path}: {repr(e)}\n")
            # keep going

    # gather counts
    if is_dist and world_size > 1:
        t = torch.tensor([processed, skipped, failed], device=device if device.type == "cuda" else "cpu", dtype=torch.int64)
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
        processed_all, skipped_all, failed_all = map(int, t.tolist())
    else:
        processed_all, skipped_all, failed_all = processed, skipped, failed

    # meta only by rank0
    if rank == 0:
        meta = dict(
            created_at_utc=_now_utc_iso(),
            mode="hgt",
            tiles_root=os.path.abspath(args.tiles_root),
            out_dir=os.path.abspath(args.out_dir),
            patch_size=int(args.patch_size),
            stride=int(args.stride),
            elev_scale_m=float(args.elev_scale_m),
            mean_scale_m=float(args.mean_scale_m),
            batch_size=int(args.batch_size),
            world_size=int(world_size),
            processed=int(processed_all),
            skipped=int(skipped_all),
            failed=int(failed_all),
        )
        with open(out_dir / "meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)


def bake_terrarium(
    args,
    model: TerrainAutoencoder,
    device: torch.device,
    *,
    is_dist: bool,
    rank: int,
    world_size: int,
):
    if decode_terrarium is None:
        raise ImportError(
            "Terrarium support requested, but mapzen_terrarium.terrarium_decode() could not be imported. "
            "(Your mapzen_terrarium.py likely defines terrarium_decode, not decode_terrarium.)"
        )

    tiles = list_terrarium_tiles(args.tiles_root, zoom=args.zoom, tile_size=args.tile_size)
    if args.max_tiles and args.max_tiles > 0:
        tiles = tiles[:args.max_tiles]

    if is_dist and world_size > 1:
        tiles = tiles[rank::world_size]

    out_dir = Path(args.out_dir)
    tiles_dir = out_dir / "tiles_zxy"
    tiles_dir.mkdir(parents=True, exist_ok=True)

    pbar = tqdm(tiles, desc=f"[rank{rank}] bake_terrarium z{args.zoom}", disable=(not args.progress_all_ranks and rank != 0))

    processed = 0
    skipped = 0
    failed = 0

    for (z, x, y, tile_path) in pbar:
        try:
            key = tile_key_from_zxy(z, x, y)
            out_path = tiles_dir / f"{key}.npz"

            if args.skip_existing and out_path.exists():
                skipped += 1
                continue

            grid = decode_terrarium(tile_path).astype(np.float32)  # meters
            if np.isnan(grid).any():
                m = float(np.nanmean(grid))
                grid = np.where(np.isnan(grid), m, grid)

            zf, means, n, nx, ny = _encode_tile_grid_rowwise(
                model, grid,
                ps=args.patch_size, stride=args.stride, elev_scale_m=args.elev_scale_m,
                device=device, batch_size=args.batch_size,
            )

            z_q, z_scale = quantize_int8_per_channel(zf)
            mean_q, mean_scale_m = quantize_mean_int16(means, scale_m=args.mean_scale_m)

            payload = dict(
                z_q=z_q.astype(np.int8),
                z_scale=z_scale.astype(np.float32),
                mean_q=mean_q.astype(np.int16),
                mean_scale_m=np.float32(mean_scale_m),
                n=np.int32(n),
                ps=np.int32(args.patch_size),
                stride=np.int32(args.stride),
                nx=np.int32(nx),
                ny=np.int32(ny),
                tile_key=key,
                z=np.int32(z),
                x=np.int32(x),
                y=np.int32(y),
            )
            _save_npz(str(out_path), payload, compress=(not args.no_compress))
            processed += 1
        except Exception as e:
            failed += 1
            if args.log_errors:
                err_path = out_dir / f"errors_rank{rank}.log"
                with open(err_path, "a", encoding="utf-8") as f:
                    f.write(f"[{_now_utc_iso()}] {tile_path}: {repr(e)}\n")

    if is_dist and world_size > 1:
        t = torch.tensor([processed, skipped, failed], device=device if device.type == "cuda" else "cpu", dtype=torch.int64)
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
        processed_all, skipped_all, failed_all = map(int, t.tolist())
    else:
        processed_all, skipped_all, failed_all = processed, skipped, failed

    if rank == 0:
        meta = dict(
            created_at_utc=_now_utc_iso(),
            mode="terrarium",
            tiles_root=os.path.abspath(args.tiles_root),
            out_dir=os.path.abspath(args.out_dir),
            zoom=int(args.zoom),
            tile_size=int(args.tile_size),
            patch_size=int(args.patch_size),
            stride=int(args.stride),
            elev_scale_m=float(args.elev_scale_m),
            mean_scale_m=float(args.mean_scale_m),
            batch_size=int(args.batch_size),
            world_size=int(world_size),
            processed=int(processed_all),
            skipped=int(skipped_all),
            failed=int(failed_all),
        )
        with open(out_dir / "meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)


# -------------------------
# Main
# -------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="cuda", help="cpu | cuda | cuda:N (in DDP, LOCAL_RANK is used)")
    ap.add_argument("--stride", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--mean-scale-m", type=float, default=0.5, help="Quantization step for per-patch mean (meters)")
    ap.add_argument("--max-tiles", type=int, default=0, help="0 = all tiles")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--no-compress", action="store_true", help="Write uncompressed .npz (faster, larger)")
    ap.add_argument("--log-errors", action="store_true", help="Write errors_rankK.log for tile decode/encode failures")
    ap.add_argument("--progress-all-ranks", action="store_true", help="Show tqdm for each rank (noisy)")

    # README compatibility: optional mode flag
    ap.add_argument("--mode", choices=["auto", "hgt", "terrarium"], default="auto",
                    help="Optional: force dataset type. If auto, inferred from args (hgt if tiles-root points to .hgt files, terrarium if --zoom is set).")

    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument("--tiles-root", required=False)
    grp.add_argument("--mapzen-root", required=False, help="Alias for --tiles-root (legacy)")

    ap.add_argument("--zoom", type=int, default=None, help="Terrarium: zoom level (requires z/x/y.png tree)")
    ap.add_argument("--tile-size", type=int, default=256, help="Terrarium: tile size (usually 256)")

    args = ap.parse_args()
    args.tiles_root = args.tiles_root or args.mapzen_root
    if not args.tiles_root:
        raise SystemExit("Missing --tiles-root (or --mapzen-root alias).")

    # init distributed if torchrun
    is_dist, rank, world_size, local_rank = _dist_init()

    # device selection
    if args.device.startswith("cuda") and torch.cuda.is_available():
        # In DDP, always bind to LOCAL_RANK unless user explicitly pins cuda:N
        if is_dist:
            device = torch.device(f"cuda:{local_rank}")
        else:
            device = torch.device(args.device if ":" in args.device else "cuda:0")
    else:
        device = torch.device("cpu")

    # Speed knobs (safe for inference)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass

    # load checkpoint + model
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    cfg = ckpt["cfg"]
    args.patch_size = int(cfg["data"]["patch_size"])
    args.elev_scale_m = float(cfg["data"]["elev_scale_m"])
    model_cfg = cfg["model"]

    model = TerrainAutoencoder(
        patch_size=args.patch_size,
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
    model.to(device)

    # Infer mode
    mode = args.mode
    if mode == "auto":
        if args.zoom is not None:
            mode = "terrarium"
        else:
            mode = "hgt"

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Bake
    t0 = time.time()
    if mode == "hgt":
        bake_hgt(args, model, device, is_dist=is_dist, rank=rank, world_size=world_size)
    else:
        if args.zoom is None:
            raise SystemExit("Terrarium mode requires --zoom.")
        bake_terrarium(args, model, device, is_dist=is_dist, rank=rank, world_size=world_size)

    _dist_barrier()
    if rank == 0:
        dt = time.time() - t0
        print(f"[done] mode={mode} world_size={world_size} elapsed_s={dt:.1f}")

    _dist_destroy()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        # Make CTRL-C nicer under torchrun
        try:
            _dist_destroy()
        except Exception:
            pass
        raise
