import os, random
from dataclasses import dataclass
from typing import List, Tuple, Dict
import numpy as np
import torch
from torch.utils.data import Dataset

from mapzen_terrarium import terrarium_decode, terrarium_path

@dataclass(frozen=True)
class TileKey:
    z: int
    x: int
    y: int

def scan_tiles(mapzen_root: str, z: int, max_tiles: int = 0) -> List[TileKey]:
    root = os.path.join(mapzen_root, "terrarium", str(z))
    if not os.path.isdir(root):
        raise FileNotFoundError(f"Missing terrarium zoom dir: {root}")
    tiles: List[TileKey] = []
    for xs in sorted([d for d in os.listdir(root) if d.isdigit()]):
        xdir = os.path.join(root, xs)
        if not os.path.isdir(xdir):
            continue
        x = int(xs)
        for fn in os.listdir(xdir):
            if not fn.endswith(".png"):
                continue
            y = int(fn[:-4])
            tiles.append(TileKey(z=z, x=x, y=y))
            if max_tiles and len(tiles) >= max_tiles:
                return tiles
    return tiles

class LRUDecodeCache:
    def __init__(self, capacity: int):
        self.capacity = max(1, int(capacity))
        self.data: Dict[Tuple[int,int,int], np.ndarray] = {}
        self.order: List[Tuple[int,int,int]] = []

    def get(self, key):
        if key in self.data:
            try: self.order.remove(key)
            except ValueError: pass
            self.order.append(key)
            return self.data[key]
        return None

    def put(self, key, value):
        if key in self.data:
            self.data[key] = value
            try: self.order.remove(key)
            except ValueError: pass
            self.order.append(key)
            return
        if len(self.order) >= self.capacity:
            ev = self.order.pop(0)
            self.data.pop(ev, None)
        self.data[key] = value
        self.order.append(key)

class MapzenTerrariumCropDataset(Dataset):
    """
    Streaming dataset:
      - reads terrarium tiles from disk
      - returns random crops of size patch_size x patch_size
      - normalizes each crop with per-crop mean and global elev_scale_m
    """
    def __init__(self, mapzen_root: str, zoom: int, patch_size: int = 128, tile_size: int = 256,
                 elev_scale_m: float = 2000.0, max_tiles: int = 0, shuffle_tiles: bool = True,
                 cache_tiles: int = 256, crops_per_tile: int = 16):
        self.mapzen_root = mapzen_root
        self.zoom = zoom
        self.patch_size = patch_size
        self.tile_size = tile_size
        self.elev_scale_m = float(elev_scale_m)
        self.tiles = scan_tiles(mapzen_root, zoom, max_tiles=max_tiles)
        if shuffle_tiles:
            random.shuffle(self.tiles)
        self.cache = LRUDecodeCache(cache_tiles)
        self.crops_per_tile = max(1, int(crops_per_tile))

    def __len__(self):
        return len(self.tiles) * self.crops_per_tile

    def _load_tile(self, t: TileKey) -> np.ndarray:
        key = (t.z, t.x, t.y)
        v = self.cache.get(key)
        if v is not None:
            return v
        path = terrarium_path(self.mapzen_root, t.z, t.x, t.y)
        tile = terrarium_decode(path)
        self.cache.put(key, tile)
        return tile

    def __getitem__(self, idx):
        t = self.tiles[idx % len(self.tiles)]
        tile = self._load_tile(t)
        H = W = self.tile_size
        ps = self.patch_size
        y0 = random.randint(0, H - ps)
        x0 = random.randint(0, W - ps)
        crop_m = tile[y0:y0+ps, x0:x0+ps].astype(np.float32)

        mean_m = float(np.mean(crop_m))
        x_norm = (crop_m - mean_m) / self.elev_scale_m
        x_norm = np.clip(x_norm, -4.0, 4.0)
        x = torch.from_numpy(x_norm).unsqueeze(0)  # (1,ps,ps)

        return {"input": x, "mean_m": mean_m, "meta": {"z": t.z, "x": t.x, "y": t.y, "x0": x0, "y0": y0}}
