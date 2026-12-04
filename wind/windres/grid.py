"""ERA5 0.25 degree regular grid helpers and geometry utilities (WGS84, EPSG:4326)."""
from __future__ import annotations

import numpy as np

ERA5_RES_DEG = 0.25
EARTH_R_KM = 6371.0088


def era5_index(lat, lon):
    """Nearest ERA5 0.25 deg grid indices (ilat from -90, ilon from -180, wrapped to 0..1439)."""
    lat = np.asarray(lat, float)
    lon = ((np.asarray(lon, float) + 180.0) % 360.0) - 180.0
    ilat = np.rint((lat + 90.0) / ERA5_RES_DEG).astype(int)
    ilon = np.rint((lon + 180.0) / ERA5_RES_DEG).astype(int) % 1440
    return ilat, ilon


def cell_padded_bbox(w, s, e, n, pad=ERA5_RES_DEG):
    """Bbox grown by `pad` and snapped outward to 0.25 deg, so every ERA5 cell touching (w, s, e, n) is complete."""
    return tuple(round(float(x), 4) for x in (np.floor((w - pad) * 4) / 4, np.floor((s - pad) * 4) / 4,
                                                np.ceil((e + pad) * 4) / 4, np.ceil((n + pad) * 4) / 4))


def era5_point_id(ilat, ilon) -> str:
    return f"e5_{int(ilat):03d}_{int(ilon):04d}"


def era5_point_from_id(pid: str):
    _, a, b = pid.split("_")
    ilat, ilon = int(a), int(b)
    return ilat, ilon, ilat * ERA5_RES_DEG - 90.0, ilon * ERA5_RES_DEG - 180.0


def era5_cell_bounds(lat_c, lon_c):
    h = ERA5_RES_DEG / 2
    return (lon_c - h, lat_c - h, lon_c + h, lat_c + h)  # W, S, E, N


def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = p2 - p1
    dl = np.radians(np.asarray(lon2) - np.asarray(lon1))
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * EARTH_R_KM * np.arcsin(np.sqrt(a))


def pixel_area_km2(lat, res_deg):
    """Approximate area of a res_deg x res_deg geographic pixel at latitude lat."""
    k = np.pi / 180.0 * EARTH_R_KM
    return (k * res_deg) ** 2 * np.cos(np.radians(lat))


def points_in_polygon(lon, lat, poly):
    """Even-odd ray casting. poly: sequence of (lon, lat) vertices (closed or open)."""
    lon = np.asarray(lon, float)
    lat = np.asarray(lat, float)
    poly = np.asarray(poly, float)
    inside = np.zeros(lon.shape, dtype=bool)
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        cond = ((yi > lat) != (yj > lat)) & (lon < (xj - xi) * (lat - yi) / (yj - yi + 1e-300) + xi)
        inside ^= cond
        j = i
    return inside
