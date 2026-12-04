"""One seamless GWA overlay for a whole region (one country or a continent).

Per-country overlay images leave thin gaps along borders (both images are transparent there).
Here every GWA layer is resampled (nearest neighbour, decimated read) onto ONE regional grid; each
mosaic pixel takes the value of the country file that has data at its centre. The population/land
filter is applied on the same grid, so the overlay matches the screening: water and pixels inside
sparsely inhabited ERA5 cells are transparent. Results are cached per process.
"""
from __future__ import annotations

import numpy as np

from .grid import era5_index
from .screening import CRIT_LAYERS, normalise_criteria
from .sources import gwa
from .storage import Store

_CACHE: dict = {}


def _grid(store: Store, countries, height, max_px):
    files = gwa.available_files(store)
    files = files[files["iso3"].isin([c.upper() for c in countries]) & (files["height_m"] == height)]
    if not len(files):
        return None, files
    W, S, E, N = files["west"].min(), files["south"].min(), files["east"].max(), files["north"].max()
    res = max(E - W, N - S) / max_px
    nx, ny = int(np.ceil((E - W) / res)), int(np.ceil((N - S) / res))
    return (W, N, res, nx, ny), files


def mosaic_layer(store: Store, countries, layer: str, height: int, max_px=4000):
    """(array, lon, lat, bounds) of one GWA layer for all countries on a single regional grid."""
    key = (str(store.root), tuple(sorted(countries)), layer, int(height), int(max_px))
    if key in _CACHE:
        return _CACHE[key]
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.windows import from_bounds

    grid, files = _grid(store, countries, height, max_px)
    if grid is None:
        return None
    W, N, res, nx, ny = grid
    lf = files[files["layer"] == layer]
    if not len(lf):
        return None
    out = np.full((ny, nx), np.nan, dtype="float32")
    for f in lf.itertuples():
        c0, c1 = int(np.floor((f.west - W) / res)), int(np.ceil((f.east - W) / res))
        r0, r1 = int(np.floor((N - f.north) / res)), int(np.ceil((N - f.south) / res))
        c0, r0, c1, r1 = max(c0, 0), max(r0, 0), min(c1, nx), min(r1, ny)
        if c1 <= c0 or r1 <= r0:
            continue
        with rasterio.open(store.root / f.path) as d:
            win = from_bounds(W + c0 * res, N - r1 * res, W + c1 * res, N - r0 * res, transform=d.transform)
            a = d.read(1, window=win, out_shape=(r1 - r0, c1 - c0), resampling=Resampling.nearest,
                       boundless=True, fill_value=np.nan).astype("float32")
            nd = d.nodata
        if nd is not None and np.isfinite(nd):
            a[a == nd] = np.nan
        sub = out[r0:r1, c0:c1]
        put = np.isnan(sub) & np.isfinite(a)
        sub[put] = a[put]
    lon = W + res * (np.arange(nx) + 0.5)
    lat = N - res * (np.arange(ny) + 0.5)
    b = (W, N - ny * res, W + nx * res, N)
    _CACHE[key] = (out, lon, lat, b)
    return _CACHE[key]


def _masks(store: Store, countries, height, max_px, pgrid, min_density, density=None):
    """(land, inhabited) boolean masks on the mosaic grid (None where not applicable).
    `density` (Series: ERA5 cell key -> people/km2, e.g. from the screening) replaces the population grid
    for regions too large for one grid; their GWA files are already clipped to land (gwa_global)."""
    key = (str(store.root), tuple(sorted(countries)), "masks", int(height), int(max_px), min_density, id(pgrid),
           None if density is None else (len(density), float(density.sum())))
    if key in _CACHE:
        return _CACHE[key]
    _, lon, lat, _ = mosaic_layer(store, countries, "wind-speed", height, max_px)
    land = pgrid.land_mask(lat, lon) if pgrid is not None else None
    inhabited = None
    if min_density is not None and (density is not None or pgrid is not None):
        if density is None:
            if not hasattr(pgrid, "_density"):
                pgrid._density = pgrid.cell_table().set_index("key")["pop_density_per_km2"]
            density = pgrid._density
        ilat = era5_index(lat, np.zeros_like(lat))[0].astype(np.int64)
        ilon = era5_index(np.zeros_like(lon), lon)[1].astype(np.int64)
        keys = ilat[:, None] * 1440 + ilon[None, :]
        dens = density.reindex(keys.ravel()).to_numpy().reshape(keys.shape)
        inhabited = np.nan_to_num(dens, nan=0.0) >= min_density
    _CACHE[key] = (land, inhabited)
    return _CACHE[key]


def mosaic_rgba(store: Store, countries, crit: dict, mode="mask", max_px=4000, pgrid=None, min_density=None,
                land_only=False, vmin=3.0, vmax=12.0, density=None):
    """RGBA overlay (pass/fail mask or speed colour map) and its bounds (W, S, E, N)."""
    crit = normalise_criteria(crit)
    h = crit["height"]
    base = mosaic_layer(store, countries, "wind-speed", h, max_px)
    if base is None:
        return None, None
    ws, lon, lat, b = base
    valid = np.isfinite(ws)
    conds = []
    for key, val in crit.items():
        if key in ("logic", "height", "min_share", "scale_to"):
            continue
        bound, short = key.split("_", 1)
        layer = CRIT_LAYERS[short]
        arr = ws if layer == "wind-speed" else (mosaic_layer(store, countries, layer, h, max_px) or (None,))[0]
        if arr is None:
            continue  # layer not ingested: criterion ignored (screening reports it as missing)
        conds.append(arr >= val if bound == "min" else arr <= val)
    if not conds:
        passed = valid.copy()
    elif crit["logic"] == "or":
        passed = np.logical_or.reduce(conds) & valid
    else:
        passed = np.logical_and.reduce(conds) & valid
    if pgrid is not None or density is not None:
        land, inhabited = _masks(store, countries, h, max_px, pgrid, min_density, density)
        if land_only and land is not None:
            valid = valid & land
        if inhabited is not None:
            valid = valid & inhabited
    passed = passed & valid
    rgba = np.zeros(ws.shape + (4,), dtype=np.uint8)
    if mode == "speed":
        t = np.nan_to_num(np.clip((ws - vmin) / (vmax - vmin), 0, 1))
        stops = np.array([[247, 251, 255], [158, 202, 225], [66, 146, 198], [8, 81, 156], [8, 48, 107]], float)
        x = t * (len(stops) - 1)
        i0 = np.clip(np.floor(x).astype(int), 0, len(stops) - 2)
        fr = (x - i0)[..., None]
        rgba[..., :3] = (stops[i0] * (1 - fr) + stops[i0 + 1] * fr).astype(np.uint8)
        rgba[..., 3] = np.where(valid, 200, 0)
    else:
        rgba[passed] = (13, 148, 136, 200)  # pass: teal
        rgba[valid & ~passed] = (100, 116, 139, 70)  # fail: translucent slate
    return rgba, b
