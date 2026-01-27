#!/usr/bin/env python3
import argparse
import json
import os
import random
import time
import sys

import yaml
import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
if os.path.dirname(__file__) not in sys.path:
    sys.path.insert(0, os.path.dirname(__file__))

from dataset_moe import LatLonMoEDataset
from models_moe import HierMoE
from regions import ensure_region_index


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id: int):
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def setup_ddp():
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    return rank, world, local_rank


def is_main(rank: int) -> bool:
    return rank == 0


def get_loss_fn(cfg: dict):
    name = str(cfg.get("loss", "l1")).lower().strip()
    if name == "huber":
        beta = float(cfg.get("huber_beta", 1.0))
        return torch.nn.SmoothL1Loss(beta=beta)
    if name == "mse":
        return torch.nn.MSELoss()
    return torch.nn.L1Loss()


def set_trainable(model: HierMoE, train_levels):
    train_levels = set(train_levels or [])
    for name, p in model.named_parameters():
        p.requires_grad = False

    if "base" in train_levels:
        for p in model.base.parameters():
            p.requires_grad = True

    for lvl in model.levels:
        key = f"adm{lvl}"
        if key in train_levels:
            for p in model.level_modules[key].parameters():
                p.requires_grad = True


@torch.no_grad()
def eval_random_points(model: HierMoE, dataset: LatLonMoEDataset, num_points: int, device, elev_scale_m: float):
    if num_points <= 0:
        return {"n": 0}
    model.eval()
    abs_err = []
    sq_err = []

    for _ in range(num_points):
        sample = dataset[random.randrange(len(dataset))]
        x = sample["latlon"].unsqueeze(0).to(device)
        r = sample["region_ids"].unsqueeze(0).to(device)
        y = sample["elev_norm"].to(device).squeeze(-1)
        pred = model(x, r).squeeze(-1)
        err = (pred - y).detach().cpu().numpy()
        abs_err.append(abs(err))
        sq_err.append(err * err)

    abs_err = np.array(abs_err).reshape(-1)
    sq_err = np.array(sq_err).reshape(-1)
    mae = float(np.mean(abs_err) * elev_scale_m)
    rmse = float(np.sqrt(np.mean(sq_err)) * elev_scale_m)
    return {"n": int(num_points), "mae_m": mae, "rmse_m": rmse}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--tiles-root", required=False, help="Folder containing flat *.hgt tiles")
    ap.add_argument("--mapzen-root", required=False, help="Alias for --tiles-root (legacy)")
    args = ap.parse_args()

    tiles_root = args.tiles_root or args.mapzen_root
    if not tiles_root:
        raise SystemExit("Missing --tiles-root (or --mapzen-root alias). This HGT kit expects a flat folder of *.hgt files.")

    cfg = yaml.safe_load(open(args.config, "r"))
    data_cfg = cfg["data"]
    train_cfg = cfg["train"]
    model_cfg = cfg["model"]
    run_cfg = cfg["run"]
    eval_cfg = cfg.get("eval", {}) or {}

    rank, world, local_rank = setup_ddp()
    set_seed(int(cfg.get("seed", 1337)) + rank)
    device = torch.device("cuda", local_rank)

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass

    try:
        dev_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    except Exception:
        dev_name = "unknown"
    print(json.dumps({
        "type": "init",
        "rank": rank,
        "world": world,
        "local_rank": local_rank,
        "pid": os.getpid(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "device": str(device),
        "device_name": dev_name,
        "tile_root": os.path.abspath(tiles_root),
    }), flush=True)

    geojson_root = data_cfg.get("geojson_root", "elevation_model/geojson")
    regions_index_path = data_cfg.get("regions_index", "elevation_model/regions_index.json")
    region_index = ensure_region_index(geojson_root, regions_index_path)
    num_regions = {k: len(v) for k, v in region_index.items()}

    elev_scale_m = float(data_cfg.get("elev_scale_m", 2000.0))

    dataset = LatLonMoEDataset(
        tiles_root=tiles_root,
        geojson_root=geojson_root,
        regions_index_path=regions_index_path,
        elev_scale_m=elev_scale_m,
        samples_per_tile=int(data_cfg.get("samples_per_tile", 1024)),
        max_tiles=int(data_cfg.get("max_tiles", 0)),
        shuffle_tiles=bool(data_cfg.get("shuffle_tiles", True)),
        cache_tiles=int(data_cfg.get("cache_tiles", 8)),
        tile_weight_cos_lat=bool(data_cfg.get("tile_weight_cos_lat", True)),
        bin_deg=float(data_cfg.get("bin_deg", 2.0)),
    )

    sampler = DistributedSampler(dataset, num_replicas=world, rank=rank, shuffle=True, drop_last=True)
    global_bs = int(train_cfg["global_batch_size"])
    per_gpu_bs = max(1, global_bs // world)

    loader = DataLoader(
        dataset,
        batch_size=per_gpu_bs,
        sampler=sampler,
        num_workers=int(train_cfg.get("num_workers", 8)),
        pin_memory=True,
        prefetch_factor=int(train_cfg.get("prefetch_factor", 2)),
        persistent_workers=bool(train_cfg.get("persistent_workers", True)),
        drop_last=True,
        worker_init_fn=seed_worker,
    )

    model = HierMoE(
        num_frequencies=int(model_cfg.get("num_frequencies", 10)),
        include_input=bool(model_cfg.get("include_input", True)),
        input_in_degrees=bool(model_cfg.get("input_in_degrees", True)),
        base_hidden=int(model_cfg.get("base_hidden", 512)),
        base_layers=int(model_cfg.get("base_layers", 6)),
        level_hidden=int(model_cfg.get("level_hidden", 128)),
        level_layers=int(model_cfg.get("level_layers", 3)),
        embed_dim=int(model_cfg.get("embed_dim", 16)),
        activation=str(model_cfg.get("activation", "gelu")),
        dropout=float(model_cfg.get("dropout", 0.0)),
        levels=tuple(model_cfg.get("levels", [0, 1, 2, 3])),
        num_regions=num_regions,
        output_scale_m=float(model_cfg.get("output_scale_m", 1.0)),
    ).to(device)

    model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank], output_device=local_rank)
    loss_fn = get_loss_fn(train_cfg)

    os.makedirs(run_cfg["out_dir"], exist_ok=True)
    os.makedirs(run_cfg["ckpt_dir"], exist_ok=True)
    run_id = time.strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(run_cfg["out_dir"], run_id)
    metrics_path = os.path.join(run_dir, "metrics.jsonl")

    if is_main(rank):
        os.makedirs(run_dir, exist_ok=True)
        with open(metrics_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"type": "run_info", "run_id": run_id, "world_size": world, "tiles_root": os.path.abspath(tiles_root)}) + "\n")

    best = 1e18
    grad_clip = float(train_cfg.get("grad_clip_norm", 1.0))
    log_every = int(train_cfg.get("log_every_steps", 50))
    steps_per_epoch = int(train_cfg.get("steps_per_epoch", 0) or 0)

    eval_enabled = bool(eval_cfg.get("enabled", True))
    eval_num_epoch = int(eval_cfg.get("num_points_epoch", 0) or 0)
    eval_num_step = int(eval_cfg.get("num_points_step", 0) or 0)
    eval_every_steps = int(eval_cfg.get("every_steps", 0) or 0)

    stages = train_cfg.get("stages", [])
    if not stages:
        stages = [{"name": "all", "epochs": int(train_cfg.get("epochs", 1)), "train_levels": ["base", "adm0", "adm1", "adm2", "adm3"]}]

    for stage in stages:
        stage_name = stage.get("name", "stage")
        stage_epochs = int(stage.get("epochs", 1))
        train_levels = stage.get("train_levels", [])
        set_trainable(model.module, train_levels)
        opt = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=float(stage.get("lr", train_cfg.get("lr", 1e-3))),
            weight_decay=float(stage.get("weight_decay", train_cfg.get("weight_decay", 0.0))),
        )
        scaler = torch.cuda.amp.GradScaler(enabled=bool(train_cfg.get("amp", True)))

        for epoch in range(1, stage_epochs + 1):
            sampler.set_epoch(epoch)
            model.train()
            t0 = time.time()
            running = 0.0
            n = 0

            for step, batch in enumerate(loader, start=1):
                latlon = batch["latlon"].to(device, non_blocking=True)
                elev = batch["elev_norm"].to(device, non_blocking=True).squeeze(-1)
                region_ids = batch["region_ids"].to(device, non_blocking=True)

                opt.zero_grad(set_to_none=True)
                with torch.cuda.amp.autocast(enabled=bool(train_cfg.get("amp", True))):
                    pred = model(latlon, region_ids).squeeze(-1)
                    loss = loss_fn(pred, elev)

                scaler.scale(loss).backward()
                if grad_clip > 0:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(opt)
                scaler.update()

                running += float(loss.detach().item())
                n += 1

                if is_main(rank) and (step % log_every == 0):
                    dt = time.time() - t0
                    sps = (step * per_gpu_bs * world) / max(1e-6, dt)
                    msg = {
                        "type": "train",
                        "stage": stage_name,
                        "epoch": epoch,
                        "step": step,
                        "loss": running / max(1, n),
                        "throughput_sps": sps,
                    }
                    print(json.dumps(msg))
                    with open(metrics_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps(msg) + "\n")

                if is_main(rank) and eval_enabled and eval_every_steps > 0 and eval_num_step > 0 and (step % eval_every_steps == 0):
                    model.eval()
                    try:
                        metrics = eval_random_points(model.module, dataset, eval_num_step, device, elev_scale_m)
                        msg = {"type": "eval_step", "stage": stage_name, "epoch": epoch, "step": step, **metrics}
                        print(json.dumps(msg))
                        with open(metrics_path, "a", encoding="utf-8") as f:
                            f.write(json.dumps(msg) + "\n")
                    finally:
                        model.train()

                if steps_per_epoch and step >= steps_per_epoch:
                    break

            loss_tensor = torch.tensor([running / max(1, n)], device=device)
            dist.all_reduce(loss_tensor, op=dist.ReduceOp.SUM)
            mean_loss = float(loss_tensor.item() / world)

            epoch_eval = None
            if is_main(rank) and eval_enabled and eval_num_epoch > 0:
                model.eval()
                epoch_eval = eval_random_points(model.module, dataset, eval_num_epoch, device, elev_scale_m)
                msg = {"type": "eval_epoch", "stage": stage_name, "epoch": epoch, "step": None, **epoch_eval}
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

                msg = {"type": "epoch_end", "stage": stage_name, "epoch": epoch, "mean_loss": mean_loss, "score": score, "score_name": score_name}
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
                            "regions_index": region_index,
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
