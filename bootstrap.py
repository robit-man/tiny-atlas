#!/usr/bin/env python3
import argparse, os, subprocess, venv

REQUIREMENTS = [
  "numpy",
  "pillow",
  "pyyaml",
  "requests",
  "tqdm",
  "onnx",
  "onnxruntime",
]

def run(cmd):
  print("+", " ".join(cmd))
  subprocess.check_call(cmd)

def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--venv", default=".venv", help="Path to venv directory")
  args = ap.parse_args()

  if not os.path.isdir(args.venv):
    print(f"Creating venv at {args.venv}")
    venv.EnvBuilder(with_pip=True).create(args.venv)

  pip = os.path.join(args.venv, "bin", "pip")

  run([pip, "install", "--upgrade", "pip", "setuptools", "wheel"])
  run([pip, "install"] + REQUIREMENTS)

  print("\nDone.")
  print("Activate with:")
  print(f"  source {args.venv}/bin/activate")
  print("\nInstall torch separately, e.g.:")
  print("  pip install torch --index-url https://download.pytorch.org/whl/cu124")

if __name__ == "__main__":
  main()
