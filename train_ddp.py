#!/usr/bin/env python3
import argparse, os, time, json, random, math
import yaml
import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

import requests

from dataset_hgt import HGTCropDataset
from models import TerrainAutoencoder
from hgt_utils import decode_hgt, bilinear_sample, hgt_pixel_to_latlon

def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def setup_ddp():
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    return rank, world, local_rank

def is_main(rank: int) -> bool:
    return rank == 0

def grad_loss(x, y):
    dx = x[:,:,:,1:] - x[:,:,:,:-1]
    dy = x[:,:,1:,:] - x[:,:,:-1,:]
    dxh = y[:,:,:,1:] - y[:,:,:,:-1]
    dyh = y[:,:,1:,:] - y[:,:,:-1,:]
    return (dxh - dx).abs().mean() + (dyh - dy).abs().mean()

def query_opentopo(url: str, lat: float, lon: float, timeout_s: float = 3.0) -> float:
    # OpenTopoData: /v1/<dataset>?locations=lat,lng
    r = requests.get(url, params={"locations": f"{lat:.6f},{lon:.6f}"}, timeout=timeout_s)
    r.raise_for_status()
    j = r.json()
    results = j.get("results") or []
    if results and "elevation" in results[0]:
        return float(results[0]["elevation"])
    raise ValueError(f"Unexpected OpenTopoData JSON: {j}")

@torch.no_grad()
def eval_points_vs_opentopo(model: TerrainAutoencoder,
                            tiles_for_sampling,
                            patch_size: int,
                            elev_scale_m: float,
                            num_points: int,
                            device,
                            opentopo_url: str,
                            timeout_s: float):
    """
    Sample random points inside random HGT tiles, convert to lat/lon via tile metadata,
    compare model prediction vs OpenTopo.
    """
    if num_points <= 0:
        return {"n": 0, "fail": 0}

    abs_err = []
    sq_err = []
    n_fail = 0

    for _ in range(num_points):
        t = random.choice(tiles_for_sampling)
        try:
            grid = decode_hgt(t.path)
            if np.isnan(grid).any():
                m = np.nanmean(grid)
                grid = np.where(np.isnan(grid), m, grid)
        except Exception:
            n_fail += 1
            continue

        n = grid.shape[0]
        # random pixel in the tile
        px = random.uniform(0.0, n - 1.001)
        py = random.uniform(0.0, n - 1.001)
        lat, lon = hgt_pixel_to_latlon(px, py, t.lat0, t.lon0, n)

        try:
            gt_m = query_opentopo(opentopo_url, lat, lon, timeout_s=timeout_s)
        except Exception:
            n_fail += 1
            continue

        # crop patch around (px,py)
        ps = patch_size
        half = ps // 2
        x0 = int(max(0, min(n - ps, math.floor(px) - half)))
        y0 = int(max(0, min(n - ps, math.floor(py) - half)))
        crop = grid[y0:y0+ps, x0:x0+ps].astype(np.float32)

        mean_m = float(np.mean(crop))
        x_norm = (crop - mean_m) / elev_scale_m
        x_norm = np.clip(x_norm, -4.0, 4.0)
        x_t = torch.from_numpy(x_norm).unsqueeze(0).unsqueeze(0).to(device, non_blocking=True)

        y_hat, _ = model(x_t)
        y_hat = y_hat.squeeze(0).squeeze(0).detach().cpu().numpy()
        sx = float(px - x0); sy = float(py - y0)
        pred_norm = bilinear_sample(y_hat, sx, sy)
        pred_m = pred_norm * elev_scale_m + mean_m

        err = pred_m - gt_m
        abs_err.append(abs(err))
        sq_err.append(err * err)

    n_ok = len(abs_err)
    if n_ok == 0:
        return {"n": 0, "fail": n_fail}
    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(sq_err)))
    return {"n": n_ok, "fail": n_fail, "mae_m": mae, "rmse_m": rmse}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--tiles-root", required=False, help="Folder containing flat *.hgt tiles")
    ap.add_argument("--mapzen-root", required=False, help="Alias for --tiles-root (legacy)")
    ap.add_argument("--opentopo-url", default=None)
    args = ap.parse_args()

    tiles_root = args.tiles_root or args.mapzen_root
    if not tiles_root:
        raise SystemExit("Missing --tiles-root (or --mapzen-root alias). This HGT kit expects a flat folder of *.hgt files.")

    cfg = yaml.safe_load(open(args.config, "r"))

    rank, world, local_rank = setup_ddp()
    set_seed(int(cfg.get("seed", 1337)) + rank)
    device = torch.device("cuda", local_rank)

    data_cfg = cfg["data"]; train_cfg = cfg["train"]; model_cfg = cfg["model"]; run_cfg = cfg["run"]
    eval_cfg = cfg.get("eval", {}) or {}

    patch_size = int(data_cfg["patch_size"])
    elev_scale_m = float(data_cfg["elev_scale_m"])

    ds = HGTCropDataset(
        tiles_root=tiles_root,
        patch_size=patch_size,
        elev_scale_m=elev_scale_m,
        max_tiles=int(data_cfg.get("max_tiles", 0)),
        shuffle_tiles=bool(data_cfg.get("shuffle_tiles", True)),
        cache_tiles=int(data_cfg.get("cache_tiles", 32)),
        crops_per_tile=8,
    )

    sampler = DistributedSampler(ds, num_replicas=world, rank=rank, shuffle=True, drop_last=True)
    global_bs = int(train_cfg["global_batch_size"])
    per_gpu_bs = max(1, global_bs // world)

    loader = DataLoader(
        ds,
        batch_size=per_gpu_bs,
        sampler=sampler,
        num_workers=int(train_cfg["num_workers"]),
        pin_memory=True,
        prefetch_factor=int(train_cfg.get("prefetch_factor", 2)),
        persistent_workers=bool(train_cfg.get("persistent_workers", True)),
        drop_last=True,
    )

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

    model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank], output_device=local_rank)
    opt = torch.optim.AdamW(model.parameters(), lr=float(train_cfg["lr"]), weight_decay=float(train_cfg["weight_decay"]))
    scaler = torch.cuda.amp.GradScaler(enabled=bool(train_cfg.get("amp", True)))

    os.makedirs(run_cfg["out_dir"], exist_ok=True)
    os.makedirs(run_cfg["ckpt_dir"], exist_ok=True)
    run_id = time.strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(run_cfg["out_dir"], run_id)
    metrics_path = os.path.join(run_dir, "metrics.jsonl")

    if is_main(rank):
        os.makedirs(run_dir, exist_ok=True)
        with open(metrics_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"type": "run_info", "run_id": run_id, "world_size": world, "tiles_root": os.path.abspath(tiles_root)}) + "\n")

    best = 1e9
    w_recon = float(train_cfg.get("w_recon", 1.0))
    w_grad = float(train_cfg.get("w_grad", 0.2))
    grad_clip = float(train_cfg.get("grad_clip_norm", 1.0))
    epochs = int(train_cfg["epochs"])

    eval_enabled = bool(eval_cfg.get("enabled", True))
    eval_every_steps = int(eval_cfg.get("every_steps", 0) or 0)
    eval_num_step = int(eval_cfg.get("num_points_step", 0) or 0)
    eval_num_epoch = int(eval_cfg.get("num_points_epoch", 0) or 0)
    opentopo_url = args.opentopo_url or str(eval_cfg.get("opentopo_url", "http://localhost:9011/elevation"))
    timeout_s = float(eval_cfg.get("timeout_s", 3.0))

    # Use the scanned tile list for eval sampling (rank0 only)
    tiles_for_sampling = getattr(ds, "tiles", None)

    for epoch in range(1, epochs + 1):
        sampler.set_epoch(epoch)
        model.train()
        t0 = time.time()
        running = 0.0
        n = 0

        for step, batch in enumerate(loader, start=1):
            x = batch["input"].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(enabled=bool(train_cfg.get("amp", True))):
                y, _ = model(x)
                l_recon = (y - x).abs().mean()
                l_grad = grad_loss(x, y)
                loss = w_recon * l_recon + w_grad * l_grad

            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(opt)
            scaler.update()

            running += float(loss.detach().item())
            n += 1

            if is_main(rank) and (step % 25 == 0):
                dt = time.time() - t0
                sps = (step * per_gpu_bs * world) / max(1e-6, dt)
                msg = {
                    "type": "train",
                    "epoch": epoch,
                    "step": step,
                    "loss": running / max(1, n),
                    "l_recon": float(l_recon.detach().item()),
                    "l_grad": float(l_grad.detach().item()),
                    "throughput_sps": sps,
                }
                print(json.dumps(msg))
                with open(metrics_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(msg) + "\n")

            if is_main(rank) and eval_enabled and eval_every_steps > 0 and eval_num_step > 0 and (step % eval_every_steps == 0):
                model.eval()
                try:
                    metrics = eval_points_vs_opentopo(
                        model.module,
                        tiles_for_sampling,
                        patch_size,
                        elev_scale_m,
                        eval_num_step,
                        device,
                        opentopo_url,
                        timeout_s,
                    )
                    msg = {"type": "eval_step", "epoch": epoch, "step": step, **metrics}
                    print(json.dumps(msg))
                    with open(metrics_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps(msg) + "\n")
                finally:
                    model.train()

        # reduce mean loss across ranks
        loss_tensor = torch.tensor([running / max(1, n)], device=device)
        dist.all_reduce(loss_tensor, op=dist.ReduceOp.SUM)
        mean_loss = float(loss_tensor.item() / world)

        epoch_eval = None
        if is_main(rank) and eval_enabled and eval_num_epoch > 0:
            model.eval()
            epoch_eval = eval_points_vs_opentopo(
                model.module,
                tiles_for_sampling,
                patch_size,
                elev_scale_m,
                eval_num_epoch,
                device,
                opentopo_url,
                timeout_s,
            )
            msg = {"type": "eval_epoch", "epoch": epoch, "step": None, **epoch_eval}
            print(json.dumps(msg))
            with open(metrics_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(msg) + "\n")
            model.train()

        if is_main(rank):
            if epoch_eval and epoch_eval.get("n", 0) > 0 and "mae_m" in epoch_eval:
                score = float(epoch_eval["mae_m"])
                score_name = "eval_mae_m"
            else:
                score = mean_loss
                score_name = "train_loss"

            msg = {"type": "epoch_end", "epoch": epoch, "mean_loss": mean_loss, "score": score, "score_name": score_name}
            print(json.dumps(msg))
            with open(metrics_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(msg) + "\n")

            if score < best:
                best = score
                out = os.path.join(run_cfg["ckpt_dir"], run_cfg["best_name"])
                torch.save(
                    {
                        "cfg": cfg,
                        "model": model.module.state_dict(),
                        "epoch": epoch,
                        "best_score": best,
                        "score_name": score_name,
                    },
                    out,
                )
                msg = {"type": "ckpt", "saved": out, "best_score": best, "score_name": score_name}
                print(json.dumps(msg))
                with open(metrics_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(msg) + "\n")

    dist.barrier()
    if is_main(rank):
        print("Done.")

if __name__ == "__main__":
    main()
