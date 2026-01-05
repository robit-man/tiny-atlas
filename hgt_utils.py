import os, re, math, zipfile, gzip
from functools import lru_cache
from typing import Tuple, Optional, List, Dict
import numpy as np

HGT_NAME_RE = re.compile(r"^([NS])(\d{2})([EW])(\d{3})\.hgt$", re.IGNORECASE)

def parse_hgt_name(filename: str) -> Optional[Tuple[int,int]]:
    """Return (lat0, lon0) SW corner degrees for HGT filename like N37W123.hgt."""
    m = HGT_NAME_RE.match(os.path.basename(filename))
    if not m:
        return None
    ns, lat_s, ew, lon_s = m.groups()
    lat0 = int(lat_s)
    lon0 = int(lon_s)
    if ns.upper() == "S":
        lat0 = -lat0
    if ew.upper() == "W":
        lon0 = -lon0
    return (lat0, lon0)

def hgt_name_for_latlon(lat: float, lon: float) -> Tuple[str,int,int]:
    """Return (name, lat0, lon0) for the tile containing lat/lon."""
    lat0 = math.floor(lat)
    lon0 = math.floor(lon)
    ns = "N" if lat0 >= 0 else "S"
    ew = "E" if lon0 >= 0 else "W"
    name = f"{ns}{abs(lat0):02d}{ew}{abs(lon0):03d}.hgt"
    return name, int(lat0), int(lon0)

@lru_cache(maxsize=16)
def _tile_size_from_bytes(nbytes: int) -> int:
    # each sample is int16
    n = int(round(math.sqrt(nbytes / 2)))
    if n * n * 2 != nbytes:
        raise ValueError(f"Unexpected HGT byte size {nbytes} (not a square int16 grid)")
    return n

def _read_bytes(path: str) -> bytes:
    # Support raw .hgt, .hgt.gz, and .hgt.zip (containing .hgt)
    if path.lower().endswith(".gz"):
        with gzip.open(path, "rb") as f:
            return f.read()
    if path.lower().endswith(".zip"):
        with zipfile.ZipFile(path, "r") as z:
            # pick first .hgt entry
            names = [n for n in z.namelist() if n.lower().endswith(".hgt")]
            if not names:
                raise FileNotFoundError(f"No .hgt entry inside zip: {path}")
            with z.open(names[0], "r") as f:
                return f.read()
    with open(path, "rb") as f:
        return f.read()

def decode_hgt(path: str) -> np.ndarray:
    """
    Decode HGT into elevations in meters.
    HGT is big-endian signed int16, grid is either 1201x1201 (SRTM3) or 3601x3601 (SRTM1) typically.
    The first row is the northernmost row.
    Void values are typically -32768.
    Returns float32 array (N,N).
    """
    b = _read_bytes(path)
    n = _tile_size_from_bytes(len(b))
    arr = np.frombuffer(b, dtype='>i2').reshape(n, n).astype(np.float32)
    arr[arr <= -32768.0] = np.nan  # voids
    return arr

def list_hgt_tiles(tiles_root: str) -> List[str]:
    """List HGT-like files in a flat folder."""
    tiles_root = os.path.abspath(tiles_root)
    out = []
    for fn in os.listdir(tiles_root):
        low = fn.lower()
        if low.endswith(".hgt") or low.endswith(".hgt.gz") or low.endswith(".hgt.zip"):
            out.append(os.path.join(tiles_root, fn))
    return sorted(out)

def bilinear_sample(grid: np.ndarray, fx: float, fy: float) -> float:
    H, W = grid.shape
    fx = max(0.0, min(W - 1.001, fx))
    fy = max(0.0, min(H - 1.001, fy))
    x0 = int(math.floor(fx)); y0 = int(math.floor(fy))
    x1 = min(W-1, x0+1); y1 = min(H-1, y0+1)
    dx = fx - x0; dy = fy - y0

    def v(y, x):
        val = grid[y, x]
        if np.isnan(val):
            # nearest-neighbor fallback for voids
            return float(grid[y0, x0]) if not np.isnan(grid[y0, x0]) else 0.0
        return float(val)

    v00 = v(y0, x0); v10 = v(y0, x1)
    v01 = v(y1, x0); v11 = v(y1, x1)
    v0 = v00*(1-dx) + v10*dx
    v1 = v01*(1-dx) + v11*dx
    return float(v0*(1-dy) + v1*dy)

def latlon_to_hgt_pixel(lat: float, lon: float, lat0: int, lon0: int, n: int) -> Tuple[float,float]:
    """
    Convert lat/lon to fractional pixel coords in the HGT grid.
    Tile covers:
      lat in [lat0, lat0+1], lon in [lon0, lon0+1]
    Grid origin (0,0) is NW corner (lat0+1, lon0).
    """
    u = (lon - lon0)  # 0..1
    v = (lat - lat0)  # 0..1
    u = min(max(u, 0.0), 1.0)
    v = min(max(v, 0.0), 1.0)
    x = u * (n - 1)
    y = (1.0 - v) * (n - 1)
    return x, y

def hgt_pixel_to_latlon(x: float, y: float, lat0: int, lon0: int, n: int) -> Tuple[float,float]:
    u = x / (n - 1)
    v = 1.0 - (y / (n - 1))
    lat = lat0 + v
    lon = lon0 + u
    return lat, lon
