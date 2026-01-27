# Elevation Model (Lat/Lon → Elevation)

This folder contains two pipelines:

1) **Lat/Lon MLP** — simple global model (fast, compact, lower accuracy).  
2) **Hierarchical MoE (ADM0–ADM3)** — region‑aware mixture of experts using GeoJSON.

Trade‑offs:
- **Pros:** ONNX inference needs only `(lat, lon)` input.
- **Cons:** Accuracy is lower than tile/latent‑based models (no local context).

---

## 1) Setup

From repo root:

```bash
python3 bootstrap.py --venv .venv
source .venv/bin/activate
```

Install torch (CUDA example for A100):
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124
```

---

## 2) Train (Simple MLP)

```bash
export TILES_ROOT=/path/to/tiles
torchrun --standalone --nproc_per_node=8 elevation_model/train_ddp.py \
  --config elevation_model/config.yaml \
  --tiles-root "$TILES_ROOT"
```

Outputs:
- `elevation_model/runs/<run_id>/metrics.jsonl`
- `elevation_model/checkpoints/best_latlon.pt`

---

## 3) Export ONNX (Simple MLP)

```bash
python3 elevation_model/export_onnx.py \
  --checkpoint elevation_model/checkpoints/best_latlon.pt \
  --out elevation_model/elevation_latlon.onnx
```

---

## 4) ONNX Inference (Simple MLP, no tiles required)

```bash
python3 elevation_model/infer_onnx.py \
  --onnx elevation_model/elevation_latlon.onnx \
  --lat 37.7749 --lon -122.4194
```

Stream mode:
```bash
python3 elevation_model/infer_onnx.py --onnx elevation_model/elevation_latlon.onnx
# then type: 37.7749 -122.4194
```

---

## Notes

- This model is trained from HGT tiles but does **not** require tiles at inference time.
- Global training can be slow; start with fewer tiles or smaller `samples_per_tile` if needed.

---

## Hierarchical MoE (ADM0–ADM3)

This model uses GeoJSON regions under `elevation_model/geojson/*` and trains in a **regional cascade**:
base → ADM0 → ADM1 → ADM2 → ADM3.  
It aims for higher precision while keeping model size compact via shared MLPs + per‑region embeddings.

Region index is auto‑built on first run and cached at:
`elevation_model/regions_index.json`

### Train (A100 / multi‑GPU)
```bash
export TILES_ROOT=/path/to/tiles
torchrun --standalone --nproc_per_node=8 elevation_model/train_moe_ddp.py \
  --config elevation_model/config_moe.yaml \
  --tiles-root "$TILES_ROOT"
```

### Train (A100×3, 80GB tuned config)
```bash
export TILES_ROOT=/path/to/tiles
torchrun --standalone --nproc_per_node=3 elevation_model/train_moe_ddp.py \
  --config elevation_model/config_moe_a100.yaml \
  --tiles-root "$TILES_ROOT"
```

Outputs:
- `elevation_model/runs_moe/<run_id>/metrics.jsonl`
- `elevation_model/checkpoints_moe/best_moe.pt`

### Export ONNX
```bash
python3 elevation_model/export_moe_onnx.py \
  --checkpoint elevation_model/checkpoints_moe/best_moe.pt \
  --out elevation_model/elevation_moe.onnx
```

### ONNX Inference (no tiles required)
```bash
python3 elevation_model/infer_moe_onnx.py \
  --onnx elevation_model/elevation_moe.onnx \
  --lat 37.7749 --lon -122.4194
```
