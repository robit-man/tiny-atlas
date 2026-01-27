#!/usr/bin/env python3
import argparse
import os
import sys
import torch
import onnx

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
if os.path.dirname(__file__) not in sys.path:
    sys.path.insert(0, os.path.dirname(__file__))

from models_moe import HierMoE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", default="elevation_model/elevation_moe.onnx")
    ap.add_argument("--opset", type=int, default=17)
    args = ap.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    cfg = ckpt["cfg"]
    model_cfg = cfg["model"]
    data_cfg = cfg["data"]

    region_index = ckpt.get("regions_index", None)
    if region_index is None:
        raise SystemExit("Checkpoint missing regions_index; re-train with train_moe_ddp.py")
    num_regions = {k: len(v) for k, v in region_index.items()}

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
    )
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()

    dummy_latlon = torch.randn(1, 2, dtype=torch.float32)
    dummy_regions = torch.zeros(1, len(model.levels), dtype=torch.long)
    torch.onnx.export(
        model,
        (dummy_latlon, dummy_regions),
        args.out,
        input_names=["latlon", "region_ids"],
        output_names=["elev_norm"],
        dynamic_axes={"latlon": {0: "batch"}, "region_ids": {0: "batch"}, "elev_norm": {0: "batch"}},
        opset_version=args.opset,
    )

    model_onnx = onnx.load(args.out)
    props = {p.key: p.value for p in model_onnx.metadata_props}
    props.update({
        "model_type": "latlon_hier_moe",
        "levels": ",".join([str(l) for l in model.levels]),
        "input_in_degrees": str(bool(model_cfg.get("input_in_degrees", True))),
        "elev_scale_m": str(float(data_cfg.get("elev_scale_m", 2000.0))),
    })
    model_onnx.metadata_props.clear()
    for k, v in props.items():
        p = model_onnx.metadata_props.add()
        p.key = str(k)
        p.value = str(v)
    onnx.save(model_onnx, args.out)

    print(f"Exported ONNX -> {args.out}")


if __name__ == "__main__":
    main()
