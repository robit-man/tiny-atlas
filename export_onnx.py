#!/usr/bin/env python3
import argparse
import os
import subprocess
import sys


def _in_venv() -> bool:
    return hasattr(sys, "base_prefix") and sys.prefix != sys.base_prefix


def ensure_venv(venv_path: str, bootstrap: bool) -> None:
    venv_path = os.path.abspath(venv_path)
    if _in_venv():
        return

    if not os.path.isdir(venv_path):
        if not bootstrap:
            raise SystemExit(f"Venv not found at {venv_path}. Run bootstrap.py or omit --no-bootstrap.")
        boot = os.path.join(os.path.dirname(__file__), "bootstrap.py")
        subprocess.check_call([sys.executable, boot, "--venv", venv_path])

    vpy = os.path.join(venv_path, "bin", "python")
    if not os.path.isfile(vpy):
        raise SystemExit(f"Venv python not found at {vpy}")
    os.execv(vpy, [vpy] + sys.argv)


def _pip_path(venv_path: str) -> str:
    return os.path.join(os.path.abspath(venv_path), "bin", "pip")


def _ensure_pkg(venv_path: str, import_name: str, pip_name: str) -> None:
    try:
        __import__(import_name)
        return
    except Exception:
        pass

    pip = _pip_path(venv_path)
    if not os.path.isfile(pip):
        raise SystemExit(f"pip not found in venv at {pip}")

    cmd = [pip, "install", pip_name]
    if pip_name == "torch":
        index_url = os.environ.get("TORCH_INDEX_URL", "").strip()
        if index_url:
            cmd += ["--index-url", index_url]
    subprocess.check_call(cmd)


def ensure_torch(venv_path: str) -> None:
    _ensure_pkg(venv_path, "torch", "torch")


def ensure_onnx(venv_path: str) -> None:
    _ensure_pkg(venv_path, "onnx", "onnx")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--venv", default=".venv", help="Auto-bootstrap venv path")
    ap.add_argument("--no-bootstrap", action="store_true", help="Skip venv bootstrap")
    ap.add_argument("--full", action="store_true", help="Export full autoencoder (patch -> patch)")
    args = ap.parse_args()

    ensure_venv(args.venv, bootstrap=(not args.no_bootstrap))

    ensure_torch(args.venv)
    ensure_onnx(args.venv)

    import torch
    import onnx

    from models import TerrainAutoencoder

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    cfg = ckpt["cfg"]
    model_cfg = cfg["model"]
    patch_size = int(cfg["data"]["patch_size"])
    elev_scale_m = float(cfg["data"]["elev_scale_m"])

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

    if args.out is None:
        args.out = "terrain_autoencoder.onnx" if args.full else "terrain_decoder.onnx"

    if args.full:
        class AutoencoderOnly(torch.nn.Module):
            def __init__(self, model):
                super().__init__()
                self.model = model

            def forward(self, x):
                y, _ = self.model(x)
                return y

        model = AutoencoderOnly(ae).eval()
        dummy = torch.randn(1, 1, patch_size, patch_size, dtype=torch.float32)
        torch.onnx.export(
            model, dummy, args.out,
            input_names=["patch_norm"], output_names=["height_norm"],
            dynamic_axes={"patch_norm": {0: "batch"}, "height_norm": {0: "batch"}},
            opset_version=args.opset,
        )
        model_type = "autoencoder"
    else:
        decoder = ae.decoder.eval()
        dummy = torch.randn(1, int(model_cfg["latent_dim"]), dtype=torch.float32)
        torch.onnx.export(
            decoder, dummy, args.out,
            input_names=["latent"], output_names=["height_norm"],
            dynamic_axes={"latent": {0: "batch"}, "height_norm": {0: "batch"}},
            opset_version=args.opset,
        )
        model_type = "decoder"

    model = onnx.load(args.out)
    props = {p.key: p.value for p in model.metadata_props}
    props.update({
        "model_type": model_type,
        "patch_size": str(patch_size),
        "elev_scale_m": str(elev_scale_m),
    })
    model.metadata_props.clear()
    for k, v in props.items():
        p = model.metadata_props.add()
        p.key = str(k)
        p.value = str(v)
    onnx.save(model, args.out)

    print(f"Exported {model_type} ONNX -> {args.out}")

if __name__ == "__main__":
    main()
