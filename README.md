# Terrain Neural Codec — Training Bootstrap Kit (HGT / SRTM tiles)

## Assumptions / Pre-reqs

This kit trains a **terrain autoencoder** on **HGT** elevation tiles (SRTM-style `.hgt` files in a flat folder),
exports a browser-friendly decoder, and includes **automatic evaluation during training** against your OpenTopo proxy
(`localhost:9011`).

---

## Your dataset layout (what this kit expects)

```
/path/to/tiles/
  N37W123.hgt
  N37W124.hgt
  ...
```

Filenames should look like: `N37W123.hgt` (SW corner degrees).  
We also accept `.hgt.gz` and `.hgt.zip` (zip containing a `.hgt`).

---

## Quickstart

### 1) Create venv + install deps (except torch)
```bash
cd terrain_bootstrap_kit_hgt
python3 bootstrap.py --venv .venv
source .venv/bin/activate
```

### 2) Install CUDA torch for A100
Example:
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124
```

### 3) Train on 3 GPUs (DDP) with auto-eval
```bash
export TILES_ROOT=/path/to/tiles
torchrun --standalone --nproc_per_node=3 train_ddp.py \
  --config config.yaml \
  --tiles-root "$TILES_ROOT"
```

Console prints JSON lines and writes to:
- `runs/<run_id>/metrics.jsonl`

Record types:
- `type="train"` — step-level training metrics
- `type="eval_step"` — small OpenTopo eval every N steps (configurable)
- `type="eval_epoch"` — larger OpenTopo eval at end of each epoch
- `type="ckpt"` — checkpoint saves

Checkpoints:
- `checkpoints/best.pt` (best by eval MAE if available, else by train loss)

### 4) One-off eval at a given point (lat/lon)
```bash
python3 eval_latlon.py \
  --checkpoint checkpoints/best.pt \
  --tiles-root "$TILES_ROOT" \
  --lat 37.7749 --lon -122.4194
```

### 5) Export ONNX decoder (browser)
```bash
python3 export_onnx.py --checkpoint checkpoints/best.pt --out terrain_decoder.onnx
```

---

## Notes

- Auto-eval samples random **pixels inside random HGT tiles**, converts them to lat/lon, queries OpenTopo,
  then compares against the model’s prediction.
- If OpenTopo is down/unreachable, eval metrics will show `n=0` and training continues.
- HGT decode and disk IO can bottleneck—place tiles on fast NVMe and tune `num_workers`.