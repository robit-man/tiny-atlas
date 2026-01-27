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

from models import LatLonMLP


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", default="elevation_latlon.onnx")
    ap.add_argument("--opset", type=int, default=17)
    args = ap.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    cfg = ckpt["cfg"]
    model_cfg = cfg["model"]

    model = LatLonMLP(
        input_in_degrees=bool(model_cfg.get("input_in_degrees", True)),
        num_frequencies=int(model_cfg.get("num_frequencies", 10)),
        include_input=bool(model_cfg.get("include_input", True)),
        hidden_dim=int(model_cfg.get("hidden_dim", 256)),
        num_layers=int(model_cfg.get("num_layers", 6)),
        activation=str(model_cfg.get("activation", "gelu")),
        dropout=float(model_cfg.get("dropout", 0.0)),
        output_scale_m=float(model_cfg.get("output_scale_m", 1.0)),
    )
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()

    dummy = torch.randn(1, 2, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        args.out,
        input_names=["latlon"],
        output_names=["elev_m"],
        dynamic_axes={"latlon": {0: "batch"}, "elev_m": {0: "batch"}},
        opset_version=args.opset,
    )

    model_onnx = onnx.load(args.out)
    props = {p.key: p.value for p in model_onnx.metadata_props}
    props.update({
        "model_type": "latlon_elevation",
        "input_in_degrees": str(bool(model_cfg.get("input_in_degrees", True))),
        "num_frequencies": str(int(model_cfg.get("num_frequencies", 10))),
        "include_input": str(bool(model_cfg.get("include_input", True))),
        "output_scale_m": str(float(model_cfg.get("output_scale_m", 1.0))),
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
