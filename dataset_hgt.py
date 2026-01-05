import os, random
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional
import numpy as np
import torch
from torch.utils.data import Dataset

from hgt_utils import list_hgt_tiles, parse_hgt_name, decode_hgt

@dataclass(frozen=True)
class HGTTile:
    path: str
    lat0: int
    lon0: int

def scan_hgt_tiles(tiles_root: str, max_tiles: int = 0, shuffle: bool = True) -> List[HGTTile]:
    paths = list_hgt_tiles(tiles_root)
    tiles: List[HGTTile] = []
    for p in paths:
        info = parse_hgt_name(p.replace(".gz","").replace(".zip",""))
        if info is None:
            continue
        lat0, lon0 = info
        tiles.append(HGTTile(path=p, lat0=lat0, lon0=lon0))
        if max_tiles and len(tiles) >= max_tiles:
            break
    if shuffle:
        random.shuffle(tiles)
    return tiles

class LRUCache:
    def __init__(self, capacity: int):
        self.capacity = max(1, int(capacity))
        self.data: Dict[str, np.ndarray] = {}
        self.order: List[str] = []

    def get(self, k: str):
        if k in self.data:
            try: self.order.remove(k)
            except ValueError: pass
            self.order.append(k)
            return self.data[k]
        return None

    def put(self, k: str, v: np.ndarray):
        if k in self.data:
            self.data[k] = v
            try: self.order.remove(k)
            except ValueError: pass
            self.order.append(k)
            return
        if len(self.order) >= self.capacity:
            ev = self.order.pop(0)
            self.data.pop(ev, None)
        self.data[k] = v
        self.order.append(k)

class HGTCropDataset(Dataset):
    """
    Flat-folder HGT dataset:
      - scans tiles_root for *.hgt (and .hgt.gz/.hgt.zip)
      - decodes big-endian int16 to meters
      - returns random crops from within a single tile
      - per-crop mean normalize, then scale by elev_scale_m
    """
    def __init__(self, tiles_root: str, patch_size: int = 128,
                 elev_scale_m: float = 2000.0, max_tiles: int = 0,
                 shuffle_tiles: bool = True, cache_tiles: int = 32,
                 crops_per_tile: int = 8):
        self.tiles_root = os.path.abspath(tiles_root)
        self.patch_size = int(patch_size)
        self.elev_scale_m = float(elev_scale_m)
        self.tiles = scan_hgt_tiles(self.tiles_root, max_tiles=max_tiles, shuffle=shuffle_tiles)
        if not self.tiles:
            raise FileNotFoundError(
                f"No HGT tiles found under {self.tiles_root}. Expected filenames like N37W123.hgt in a flat folder."
            )
        self.cache = LRUCache(cache_tiles)
        self.crops_per_tile = max(1, int(crops_per_tile))

    def __len__(self):
        return len(self.tiles) * self.crops_per_tile

    def _load(self, t: HGTTile) -> np.ndarray:
        v = self.cache.get(t.path)
        if v is not None:
            return v
        grid = decode_hgt(t.path)
        # Fill NaNs (voids) with local mean (cheap fallback)
        if np.isnan(grid).any():
            m = np.nanmean(grid)
            grid = np.where(np.isnan(grid), m, grid)
        self.cache.put(t.path, grid)
        return grid

    def __getitem__(self, idx):
        t = self.tiles[idx % len(self.tiles)]
        grid = self._load(t)
        n = grid.shape[0]
        ps = self.patch_size
        if n <= ps:
            # if patch is bigger than tile, center-crop pad (rare if ps small)
            ps = min(ps, n)
        y0 = random.randint(0, n - ps)
        x0 = random.randint(0, n - ps)
        crop_m = grid[y0:y0+ps, x0:x0+ps].astype(np.float32)

        mean_m = float(np.mean(crop_m))
        x_norm = (crop_m - mean_m) / self.elev_scale_m
        x_norm = np.clip(x_norm, -4.0, 4.0)
        x = torch.from_numpy(x_norm).unsqueeze(0)

        return {"input": x, "mean_m": mean_m, "meta": {"lat0": t.lat0, "lon0": t.lon0, "x0": x0, "y0": y0, "path": t.path}}
