import json
import os
from typing import Dict, List

from geo import load_geojson, feature_id


def _collect_ids(features, level: int) -> List[str]:
    ids = []
    for f in features:
        fid = feature_id(f, level)
        if fid and fid not in ids:
            ids.append(fid)
    return ids


def build_region_index(geojson_root: str) -> Dict[str, List[str]]:
    geojson_root = os.path.abspath(geojson_root)
    out = {}

    world_path = os.path.join(geojson_root, "world.geojson")
    if not os.path.isfile(world_path):
        raise FileNotFoundError(f"Missing world.geojson at {world_path}")
    world_features = load_geojson(world_path)
    adm0_ids = _collect_ids(world_features, level=0)
    out["adm0"] = ["<UNK>"] + adm0_ids

    for level, folder in [(1, "ADM1"), (2, "ADM2"), (3, "ADM3")]:
        ids = []
        dir_path = os.path.join(geojson_root, folder)
        if not os.path.isdir(dir_path):
            out[f"adm{level}"] = ["<UNK>"]
            continue
        for fn in os.listdir(dir_path):
            if not fn.endswith(".geojson"):
                continue
            feats = load_geojson(os.path.join(dir_path, fn))
            for f in feats:
                fid = feature_id(f, level)
                if fid and fid not in ids:
                    ids.append(fid)
        out[f"adm{level}"] = ["<UNK>"] + ids

    return out


def save_region_index(index: Dict[str, List[str]], out_path: str) -> None:
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(index, f)


def load_region_index(path: str) -> Dict[str, List[str]]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def ensure_region_index(geojson_root: str, out_path: str) -> Dict[str, List[str]]:
    if os.path.isfile(out_path):
        return load_region_index(out_path)
    idx = build_region_index(geojson_root)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    save_region_index(idx, out_path)
    return idx


def make_id_to_idx(index: Dict[str, List[str]]) -> Dict[str, Dict[str, int]]:
    out: Dict[str, Dict[str, int]] = {}
    for k, ids in index.items():
        out[k] = {rid: i for i, rid in enumerate(ids)}
    return out
