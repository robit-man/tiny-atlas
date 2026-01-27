#!/usr/bin/env python3
import argparse
import json
import os
import sys
from typing import Optional, Tuple

import numpy as np
import onnx
import onnxruntime as ort

from geo import GeoHierarchy
from regions import ensure_region_index, make_id_to_idx


def load_meta(onnx_path: str) -> dict:
    m = onnx.load(onnx_path)
    return {p.key: p.value for p in m.metadata_props}


def parse_latlon_line(line: str) -> Optional[Tuple[float, float]]:
    s = line.strip()
    if not s:
        return None
    if s.lower() in {"q", "quit", "exit"}:
        raise EOFError()
    if "," in s:
        parts = [p.strip() for p in s.split(",") if p.strip()]
    else:
        parts = s.split()
    if len(parts) < 2:
        raise ValueError(f"Could not parse lat/lon from: {line!r}")
    return float(parts[0]), float(parts[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--geojson-root", default="elevation_model/geojson")
    ap.add_argument("--regions-index", default="elevation_model/regions_index.json")
    ap.add_argument("--provider", default="CPUExecutionProvider")
    ap.add_argument("--lat", type=float, required=False)
    ap.add_argument("--lon", type=float, required=False)
    args = ap.parse_args()

    meta = load_meta(args.onnx)
    model_type = meta.get("model_type", "").strip().lower()
    if model_type and model_type != "latlon_hier_moe":
        raise SystemExit(f"Unexpected model_type={model_type!r}.")

    elev_scale_m = float(meta.get("elev_scale_m", "2000.0"))
    levels = [int(x) for x in meta.get("levels", "0,1,2,3").split(",") if x.strip()]

    region_index = ensure_region_index(args.geojson_root, args.regions_index)
    id_to_idx = make_id_to_idx(region_index)
    geo = GeoHierarchy(args.geojson_root)

    try:
        sess = ort.InferenceSession(args.onnx, providers=[args.provider])
    except Exception:
        sess = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
    inp_latlon = sess.get_inputs()[0].name
    inp_regions = sess.get_inputs()[1].name

    def region_ids(lat: float, lon: float) -> np.ndarray:
        adm0, adm1, adm2, adm3 = geo.lookup(lat, lon)
        ids = []
        for lvl, rid in zip([0, 1, 2, 3], [adm0, adm1, adm2, adm3]):
            if lvl not in levels:
                continue
            idx = 0
            if rid is not None:
                idx = int(id_to_idx.get(f"adm{lvl}", {}).get(rid, 0))
            ids.append(idx)
        return np.array([ids], dtype=np.int64)

    def run_one(lat: float, lon: float) -> dict:
        x = np.array([[lat, lon]], dtype=np.float32)
        r = region_ids(lat, lon)
        y = sess.run(None, {inp_latlon: x, inp_regions: r})[0]
        y = float(np.asarray(y).reshape(-1)[0]) * elev_scale_m
        return {"lat": float(lat), "lon": float(lon), "pred_m": y}

    if args.lat is not None and args.lon is not None:
        print(json.dumps(run_one(args.lat, args.lon)))
        return

    for line in sys.stdin:
        try:
            parsed = parse_latlon_line(line)
            if parsed is None:
                continue
            lat, lon = parsed
            print(json.dumps(run_one(lat, lon)))
            sys.stdout.flush()
        except EOFError:
            break
        except Exception as e:
            print(json.dumps({"error": str(e)}))
            sys.stdout.flush()


if __name__ == "__main__":
    main()
