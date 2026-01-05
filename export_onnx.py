#!/usr/bin/env python3
import argparse
import torch
from models import TerrainAutoencoder

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", default="terrain_decoder.onnx")
    ap.add_argument("--opset", type=int, default=17)
    args = ap.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    cfg = ckpt["cfg"]
    model_cfg = cfg["model"]
    patch_size = int(cfg["data"]["patch_size"])

    ae = TerrainAutoencoder(
        patch_size=patch_size,
        latent_dim=int(model_cfg["latent_dim"]),
        d_model=int(model_cfg["d_model"]),
        nhead=int(model_cfg["nhead"]),
        ff_dim=int(model_cfg["ff_dim"]),
        num_encoder_layers=int(model_cfg["num_encoder_layers"]),
        num_decoder_layers=int(model_cfg["num_decoder_layers"]),
        num_latent_tokens=int(model_cfg["num_latent_tokens"]),
    )
    ae.load_state_dict(ckpt["model"], strict=True)
    decoder = ae.decoder.eval()

    dummy = torch.randn(1, int(model_cfg["latent_dim"]), dtype=torch.float32)
    torch.onnx.export(
        decoder, dummy, args.out,
        input_names=["latent"], output_names=["height_norm"],
        dynamic_axes={"latent": {0: "batch"}, "height_norm": {0: "batch"}},
        opset_version=args.opset,
    )
    print(f"Exported decoder ONNX -> {args.out}")

if __name__ == "__main__":
    main()
