import math, os
from typing import Tuple, Optional
import numpy as np
from PIL import Image

def terrarium_decode(png_path: str) -> np.ndarray:
    """
    Decode Terrarium PNG into elevations in meters:
      elev_m = (R*256 + G + B/256) - 32768
    Returns float32 array (H,W).
    """
    im = Image.open(png_path).convert("RGB")
    arr = np.array(im, dtype=np.uint8)
    r = arr[...,0].astype(np.float32)
    g = arr[...,1].astype(np.float32)
    b = arr[...,2].astype(np.float32)
    elev = (r * 256.0 + g + b / 256.0) - 32768.0
    return elev.astype(np.float32)

def latlon_to_tile_xy(lat_deg: float, lon_deg: float, z: int) -> Tuple[int, int]:
    lat_rad = math.radians(max(min(lat_deg, 85.05112878), -85.05112878))
    n = 2 ** z
    xtile = int((lon_deg + 180.0) / 360.0 * n)
    ytile = int((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n)
    xtile = max(0, min(n-1, xtile))
    ytile = max(0, min(n-1, ytile))
    return xtile, ytile

def latlon_to_pixel(lat_deg: float, lon_deg: float, z: int, tile_size: int = 256) -> Tuple[float, float]:
    """
    Global pixel coordinate in the zoom plane (not local-to-tile).
    """
    lat_rad = math.radians(max(min(lat_deg, 85.05112878), -85.05112878))
    n = 2 ** z
    x = (lon_deg + 180.0) / 360.0 * n * tile_size
    y = (1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n * tile_size
    return x, y

def pixel_to_latlon(global_px: float, global_py: float, z: int, tile_size: int = 256) -> Tuple[float, float]:
    """
    Inverse of latlon_to_pixel: convert global pixel coords at zoom z into (lat,lon) degrees.
    global_px/global_py are in [0, n*tile_size).
    """
    n = 2 ** z
    lon = (global_px / (n * tile_size)) * 360.0 - 180.0
    y = 1.0 - 2.0 * (global_py / (n * tile_size))
    lat_rad = math.atan(math.sinh(math.pi * y))
    lat = math.degrees(lat_rad)
    return lat, lon

def terrarium_path(mapzen_root: str, z: int, x: int, y: int) -> str:
    return os.path.join(mapzen_root, "terrarium", str(z), str(x), f"{y}.png")

def bilinear_sample(tile: np.ndarray, fx: float, fy: float) -> float:
    H, W = tile.shape
    fx = max(0.0, min(W - 1.001, fx))
    fy = max(0.0, min(H - 1.001, fy))
    x0 = int(math.floor(fx)); y0 = int(math.floor(fy))
    x1 = min(W-1, x0+1); y1 = min(H-1, y0+1)
    dx = fx - x0; dy = fy - y0
    v00 = tile[y0, x0]; v10 = tile[y0, x1]
    v01 = tile[y1, x0]; v11 = tile[y1, x1]
    v0 = v00*(1-dx) + v10*dx
    v1 = v01*(1-dx) + v11*dx
    return float(v0*(1-dy) + v1*dy)

def elevation_at_latlon(mapzen_root: str, lat: float, lon: float, z: int, tile_size: int = 256) -> Optional[float]:
    x, y = latlon_to_tile_xy(lat, lon, z)
    path = terrarium_path(mapzen_root, z, x, y)
    if not os.path.isfile(path):
        return None
    tile = terrarium_decode(path)
    gx, gy = latlon_to_pixel(lat, lon, z, tile_size=tile_size)
    lx = gx - x*tile_size
    ly = gy - y*tile_size
    return bilinear_sample(tile, lx, ly)
