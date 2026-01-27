# Elevation Model (Lat/Lon → Elevation)

This folder contains a **global lat/lon → elevation** model.  
It is a separate pipeline from the patch autoencoder and does **not** require tiles at inference time.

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

## 2) Train (A100 / multi‑GPU)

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

## 3) Export ONNX

```bash
python3 elevation_model/export_onnx.py \
  --checkpoint elevation_model/checkpoints/best_latlon.pt \
  --out elevation_model/elevation_latlon.onnx
```

---

## 4) ONNX Inference (no tiles required)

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
