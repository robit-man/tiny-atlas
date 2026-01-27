import os
import random
import math
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from hgt_utils import list_hgt_tiles, parse_hgt_name, decode_hgt, hgt_pixel_to_latlon, bilinear_sample


@dataclass(frozen=True)
class HGTTile:
    path: str
    lat0: int
    lon0: int


def scan_hgt_tiles(tiles_root: str, max_tiles: int = 0, shuffle: bool = True) -> List[HGTTile]:
    paths = list_hgt_tiles(tiles_root)
    tiles: List[HGTTile] = []
    for p in paths:
        info = parse_hgt_name(p.replace(".gz", "").replace(".zip", ""))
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

    def get(self, k: str) -> Optional[np.ndarray]:
        if k in self.data:
            try:
                self.order.remove(k)
            except ValueError:
                pass
            self.order.append(k)
            return self.data[k]
        return None

    def put(self, k: str, v: np.ndarray) -> None:
        if k in self.data:
            self.data[k] = v
            try:
                self.order.remove(k)
            except ValueError:
                pass
            self.order.append(k)
            return
        if len(self.order) >= self.capacity:
            ev = self.order.pop(0)
            self.data.pop(ev, None)
        self.data[k] = v
        self.order.append(k)


class LatLonElevationDataset(Dataset):
    """
    Samples (lat, lon) -> elevation from HGT tiles.
    Each __getitem__ is random; __len__ controls samples per epoch.
    """
    def __init__(
        self,
        tiles_root: str,
        samples_per_tile: int = 1024,
        max_tiles: int = 0,
        shuffle_tiles: bool = True,
        cache_tiles: int = 8,
        tile_weight_cos_lat: bool = True,
    ):
        self.tiles_root = os.path.abspath(tiles_root)
        self.tiles = scan_hgt_tiles(self.tiles_root, max_tiles=max_tiles, shuffle=shuffle_tiles)
        if not self.tiles:
            raise FileNotFoundError(
                f"No HGT tiles found under {self.tiles_root}. Expected filenames like N37W123.hgt in a flat folder."
            )
        self.cache = LRUCache(cache_tiles)
        self.samples_per_tile = max(1, int(samples_per_tile))

        self._weights = None
        self._total_weight = 0.0
        if tile_weight_cos_lat:
            weights = []
            for t in self.tiles:
                lat_c = t.lat0 + 0.5
                w = max(1e-6, math.cos(math.radians(lat_c)))
                weights.append(w)
            self._weights = weights
            self._total_weight = float(sum(weights))

    def __len__(self) -> int:
        return len(self.tiles) * self.samples_per_tile

    def _choose_tile(self) -> HGTTile:
        if not self._weights:
            return random.choice(self.tiles)
        r = random.random() * self._total_weight
        s = 0.0
        for t, w in zip(self.tiles, self._weights):
            s += w
            if s >= r:
                return t
        return self.tiles[-1]

    def _load(self, t: HGTTile) -> np.ndarray:
        v = self.cache.get(t.path)
        if v is not None:
            return v
        grid = decode_hgt(t.path)
        if np.isnan(grid).any():
            m = np.nanmean(grid)
            grid = np.where(np.isnan(grid), m, grid)
        self.cache.put(t.path, grid)
        return grid

    def sample_point(self) -> Tuple[float, float, float, HGTTile]:
        t = self._choose_tile()
        grid = self._load(t)
        n = grid.shape[0]
        px = random.random() * (n - 1.001)
        py = random.random() * (n - 1.001)
        lat, lon = hgt_pixel_to_latlon(px, py, t.lat0, t.lon0, n)
        elev = float(bilinear_sample(grid, px, py))
        return lat, lon, elev, t

    def __getitem__(self, idx):
        lat, lon, elev, _ = self.sample_point()
        x = torch.tensor([lat, lon], dtype=torch.float32)
        y = torch.tensor([elev], dtype=torch.float32)
        return {"latlon": x, "elev_m": y}
