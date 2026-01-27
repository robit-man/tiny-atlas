import json
import math
import os
from typing import Any, Dict, Iterable, List, Optional, Tuple


def _norm_lon(lon: float) -> float:
    if lon > 180.0:
        lon -= 360.0
    if lon < -180.0:
        lon += 360.0
    return lon


def load_geojson(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        j = json.load(f)
    return j.get("features", [])


def feature_id(feature: Dict[str, Any], level: int) -> str:
    props = feature.get("properties", {}) or {}
    if level == 0:
        for k in ("adm0_a3", "sov_a3", "adm0_a3_us", "gu_a3", "su_a3", "adm0_a3_un", "name"):
            v = props.get(k)
            if v:
                return str(v)
    else:
        for k in ("shapeID", "shapeISO", "shapeName", "name"):
            v = props.get(k)
            if v:
                return str(v)
    return "UNKNOWN"


def feature_name(feature: Dict[str, Any]) -> str:
    props = feature.get("properties", {}) or {}
    for k in ("shapeName", "name", "name_long"):
        v = props.get(k)
        if v:
            return str(v)
    return "UNKNOWN"


def _iter_rings(geom: Dict[str, Any]) -> Iterable[List[List[float]]]:
    gtype = geom.get("type")
    coords = geom.get("coordinates", [])
    if gtype == "Polygon":
        for ring in coords:
            yield ring
    elif gtype == "MultiPolygon":
        for poly in coords:
            for ring in poly:
                yield ring


def _iter_polygons(geom: Dict[str, Any]) -> Iterable[List[List[List[float]]]]:
    gtype = geom.get("type")
    coords = geom.get("coordinates", [])
    if gtype == "Polygon":
        yield coords
    elif gtype == "MultiPolygon":
        for poly in coords:
            yield poly


def bbox_for_geom(geom: Dict[str, Any]) -> Tuple[float, float, float, float]:
    minx, miny, maxx, maxy = 1e9, 1e9, -1e9, -1e9
    for ring in _iter_rings(geom):
        for lon, lat in ring:
            lon = _norm_lon(float(lon))
            lat = float(lat)
            minx = min(minx, lon)
            maxx = max(maxx, lon)
            miny = min(miny, lat)
            maxy = max(maxy, lat)
    if minx > maxx or miny > maxy:
        return (-180.0, -90.0, 180.0, 90.0)
    return (minx, miny, maxx, maxy)


def _point_in_ring(lon: float, lat: float, ring: List[List[float]]) -> bool:
    inside = False
    n = len(ring)
    if n < 3:
        return False
    x = lon
    y = lat
    for i in range(n):
        j = (i + 1) % n
        x1, y1 = ring[i]
        x2, y2 = ring[j]
        x1 = _norm_lon(float(x1)); x2 = _norm_lon(float(x2))
        y1 = float(y1); y2 = float(y2)
        if ((y1 > y) != (y2 > y)):
            x_int = (x2 - x1) * (y - y1) / (y2 - y1 + 1e-12) + x1
            if x < x_int:
                inside = not inside
    return inside


def _point_in_polygon(lon: float, lat: float, rings: List[List[List[float]]]) -> bool:
    if not rings:
        return False
    if not _point_in_ring(lon, lat, rings[0]):
        return False
    for hole in rings[1:]:
        if _point_in_ring(lon, lat, hole):
            return False
    return True


def point_in_feature(lon: float, lat: float, feature: Dict[str, Any]) -> bool:
    geom = feature.get("geometry", {}) or {}
    for poly in _iter_polygons(geom):
        if _point_in_polygon(lon, lat, poly):
            return True
    return False


class FeatureIndex:
    def __init__(self, features: List[Dict[str, Any]], level: int, bin_deg: float = 2.0):
        self.features = features
        self.level = int(level)
        self.bin_deg = float(bin_deg)
        self.bboxes: List[Tuple[float, float, float, float]] = []
        self.ids: List[str] = []
        self.names: List[str] = []
        self._bins: Dict[Tuple[int, int], List[int]] = {}

        for i, f in enumerate(features):
            geom = f.get("geometry", {}) or {}
            bbox = bbox_for_geom(geom)
            self.bboxes.append(bbox)
            self.ids.append(feature_id(f, self.level))
            self.names.append(feature_name(f))
            self._index_bbox(i, bbox)

    def _index_bbox(self, idx: int, bbox: Tuple[float, float, float, float]) -> None:
        minx, miny, maxx, maxy = bbox
        bin_deg = self.bin_deg
        bx0 = int(math.floor((minx + 180.0) / bin_deg))
        bx1 = int(math.floor((maxx + 180.0) / bin_deg))
        by0 = int(math.floor((miny + 90.0) / bin_deg))
        by1 = int(math.floor((maxy + 90.0) / bin_deg))
        for bx in range(bx0, bx1 + 1):
            for by in range(by0, by1 + 1):
                self._bins.setdefault((bx, by), []).append(idx)

    def _candidates(self, lon: float, lat: float) -> Iterable[int]:
        bx = int(math.floor((lon + 180.0) / self.bin_deg))
        by = int(math.floor((lat + 90.0) / self.bin_deg))
        return self._bins.get((bx, by), [])

    def find(self, lon: float, lat: float) -> Optional[str]:
        lon = _norm_lon(float(lon))
        lat = float(lat)
        for idx in self._candidates(lon, lat):
            minx, miny, maxx, maxy = self.bboxes[idx]
            if lon < minx or lon > maxx or lat < miny or lat > maxy:
                continue
            if point_in_feature(lon, lat, self.features[idx]):
                return self.ids[idx]
        return None


class GeoHierarchy:
    def __init__(self, geojson_root: str, bin_deg: float = 2.0):
        self.geojson_root = os.path.abspath(geojson_root)
        self.bin_deg = float(bin_deg)

        world_path = os.path.join(self.geojson_root, "world.geojson")
        if not os.path.isfile(world_path):
            raise FileNotFoundError(f"Missing world.geojson at {world_path}")
        self.world_features = load_geojson(world_path)
        self.world_index = FeatureIndex(self.world_features, level=0, bin_deg=self.bin_deg)

        self._adm_cache: Dict[Tuple[int, str], FeatureIndex] = {}

    def _level_path(self, level: int, adm0_id: str) -> Optional[str]:
        if level == 1:
            folder = "ADM1"
        elif level == 2:
            folder = "ADM2"
        elif level == 3:
            folder = "ADM3"
        else:
            return None
        p = os.path.join(self.geojson_root, folder, f"{adm0_id}.geojson")
        return p if os.path.isfile(p) else None

    def _index_for(self, level: int, adm0_id: str) -> Optional[FeatureIndex]:
        key = (level, adm0_id)
        if key in self._adm_cache:
            return self._adm_cache[key]
        path = self._level_path(level, adm0_id)
        if not path:
            self._adm_cache[key] = None
            return None
        feats = load_geojson(path)
        idx = FeatureIndex(feats, level=level, bin_deg=self.bin_deg)
        self._adm_cache[key] = idx
        return idx

    def lookup(self, lat: float, lon: float) -> Tuple[Optional[str], Optional[str], Optional[str], Optional[str]]:
        lon = _norm_lon(float(lon))
        lat = float(lat)
        adm0_id = self.world_index.find(lon, lat)
        if not adm0_id:
            return None, None, None, None

        adm1_id = None
        adm2_id = None
        adm3_id = None
        idx1 = self._index_for(1, adm0_id)
        if idx1:
            adm1_id = idx1.find(lon, lat)
        idx2 = self._index_for(2, adm0_id)
        if idx2:
            adm2_id = idx2.find(lon, lat)
        idx3 = self._index_for(3, adm0_id)
        if idx3:
            adm3_id = idx3.find(lon, lat)

        return adm0_id, adm1_id, adm2_id, adm3_id
