import os
import random
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from dataset import LatLonElevationDataset
from geo import GeoHierarchy
from regions import ensure_region_index, make_id_to_idx


class LatLonMoEDataset(Dataset):
    def __init__(
        self,
        tiles_root: str,
        geojson_root: str,
        regions_index_path: str,
        elev_scale_m: float = 2000.0,
        samples_per_tile: int = 1024,
        max_tiles: int = 0,
        shuffle_tiles: bool = True,
        cache_tiles: int = 8,
        tile_weight_cos_lat: bool = True,
        bin_deg: float = 2.0,
    ):
        self.tiles_root = os.path.abspath(tiles_root)
        self.geojson_root = os.path.abspath(geojson_root)
        self.regions_index_path = os.path.abspath(regions_index_path)
        self.elev_scale_m = float(elev_scale_m)

        self.base = LatLonElevationDataset(
            tiles_root=self.tiles_root,
            samples_per_tile=samples_per_tile,
            max_tiles=max_tiles,
            shuffle_tiles=shuffle_tiles,
            cache_tiles=cache_tiles,
            tile_weight_cos_lat=tile_weight_cos_lat,
        )

        index = ensure_region_index(self.geojson_root, self.regions_index_path)
        self.id_to_idx = make_id_to_idx(index)
        self.geo = GeoHierarchy(self.geojson_root, bin_deg=bin_deg)

    def __len__(self) -> int:
        return len(self.base)

    def _map_id(self, level: int, region_id: Optional[str]) -> int:
        key = f"adm{level}"
        if region_id is None:
            return 0
        return int(self.id_to_idx.get(key, {}).get(region_id, 0))

    def __getitem__(self, idx):
        sample = self.base[idx]
        latlon = sample["latlon"]
        elev_m = float(sample["elev_m"].item())

        lat = float(latlon[0].item())
        lon = float(latlon[1].item())
        adm0, adm1, adm2, adm3 = self.geo.lookup(lat, lon)

        ids = torch.tensor(
            [
                self._map_id(0, adm0),
                self._map_id(1, adm1),
                self._map_id(2, adm2),
                self._map_id(3, adm3),
            ],
            dtype=torch.long,
        )
        elev_norm = torch.tensor([elev_m / self.elev_scale_m], dtype=torch.float32)
        return {"latlon": latlon, "elev_norm": elev_norm, "region_ids": ids}
