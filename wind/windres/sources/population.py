"""Population and land grids (JRC GHSL) used to exclude water and sparsely inhabited ERA5 cells.

Datasets (both CC BY 4.0, European Commission JRC, https://human-settlement.emergency.copernicus.eu):
  GHS-POP  R2023A, epoch 2025, 30 arc-second grid in EPSG:4326. Residents per pixel. Value 0 both over
           water and over empty land, so it cannot tell sea from desert on its own.
  GHS-LAND R2022A, epoch 2018, 1 km grid in Mollweide (ESRI:54009). Land area [m2] per pixel:
           nodata = open sea, 0 = inland water, 1e6 = all land.

GHS-LAND is reprojected once onto the GHS-POP grid for the screened region (area-weighted average,
sea counted as 0 land) and cached as a GeoTIFF next to the population file. From the two grids:
  * land mask for GWA pixels: the GWA pixel's 30" population-grid pixel has land fraction >= 0.5
  * per ERA5 cell: population, land area [km2], population density = population / land area
Resolution caveat: the land mask is ~1 km, so a coastal fringe of up to ~1 km is approximate.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import Resampling, reproject, transform_bounds
from rasterio.windows import Window, from_bounds

from ..grid import ERA5_RES_DEG, pixel_area_km2

POP_URL = ("https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/GHS_POP_GLOBE_R2023A/"
           "GHS_POP_E2025_GLOBE_R2023A_4326_30ss/V1-0/GHS_POP_E2025_GLOBE_R2023A_4326_30ss_V1_0.zip")
LAND_URL = ("https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/GHS_LAND_GLOBE_R2022A/"
            "GHS_LAND_E2018_GLOBE_R2022A_54009_1000/V1-0/GHS_LAND_E2018_GLOBE_R2022A_54009_1000_V1_0.zip")
LAND_THRESHOLD = 0.5  # land fraction above which a GWA pixel counts as land


def register(store):
    store.register_dataset(
        dataset_id="GHS_POP_E2025_R2023A_30ss", name="GHS-POP residential population grid", version="R2023A, epoch 2025",
        provider="European Commission, Joint Research Centre (JRC)", access_url=POP_URL, licence="CC BY 4.0",
        attribution="GHS-POP R2023A, GHS population grid, epoch 2025, 30 arcsec. (c) European Union, 1995-2026, "
                    "European Commission JRC, CC BY 4.0. " + POP_URL,
        is_synthetic=False, notes="Used only to exclude sparsely inhabited ERA5 cells from screening. Epoch 2025 is a projection.")
    store.register_dataset(
        dataset_id="GHS_LAND_E2018_R2022A_1km", name="GHS-LAND land fraction grid", version="R2022A, epoch 2018",
        provider="European Commission, Joint Research Centre (JRC)", access_url=LAND_URL, licence="CC BY 4.0",
        attribution="GHS-LAND R2022A, land fraction grid, epoch 2018, 1 km. (c) European Union, 1995-2026, "
                    "European Commission JRC, CC BY 4.0. " + LAND_URL,
        is_synthetic=False, notes="Used only as a land/water mask for screening.")


def resolve(root: Path, path: str | None) -> Path | None:
    if not path:
        return None
    p = Path(path)
    return p if p.is_absolute() else Path(root) / p


class PopulationGrid:
    """Population and land fraction on the GHS-POP 30" grid, for one bbox (W, S, E, N)."""

    def __init__(self, pop_path: Path, land_path: Path, bbox):
        self.pop_path, self.land_path = Path(pop_path), Path(land_path)
        if not self.pop_path.exists():
            raise FileNotFoundError(f"population raster not found: {self.pop_path} (see docs/USER_GUIDE.md, population filter)")
        if not self.land_path.exists():
            raise FileNotFoundError(f"land raster not found: {self.land_path} (see docs/USER_GUIDE.md, population filter)")
        with rasterio.open(self.pop_path) as d:
            win = from_bounds(*bbox, transform=d.transform).round_offsets(op="floor").round_lengths(op="ceil")
            win = win.intersection(Window(0, 0, d.width, d.height))
            self.window = win
            self.transform = d.window_transform(win)
            self.crs = d.crs
            self.pop = d.read(1, window=win).astype("float64")
        self.pop[~np.isfinite(self.pop) | (self.pop < 0)] = 0.0
        self.shape = self.pop.shape
        self.res = self.transform.a
        self.land = self._land_fraction()

    def _cache_path(self) -> Path:
        c, r, w, h = (int(x) for x in (self.window.col_off, self.window.row_off, self.window.width, self.window.height))
        return self.pop_path.parent / f"land_fraction_on_pop_grid_c{c}_r{r}_{w}x{h}.tif"

    def _land_fraction(self) -> np.ndarray:
        cache = self._cache_path()
        if cache.exists():
            with rasterio.open(cache) as d:
                return d.read(1)
        h, w = self.shape
        dst = np.zeros((h, w), dtype="float32")
        with rasterio.open(self.land_path) as src:
            b = self.bounds
            sb = transform_bounds("EPSG:4326", src.crs, *b, densify_pts=51)
            swin = from_bounds(*sb, transform=src.transform).round_offsets(op="floor").round_lengths(op="ceil")
            swin = swin.intersection(Window(0, 0, src.width, src.height))
            a = src.read(1, window=swin).astype("float32")
            nd = src.nodata
            if nd is not None:
                a[a == np.float32(nd)] = 0.0  # open sea = no land (count it, do not skip it)
            a = np.clip(a / 1.0e6, 0.0, 1.0)  # m2 of land per 1 km2 pixel -> fraction
            reproject(source=a, destination=dst, src_transform=src.window_transform(swin), src_crs=src.crs,
                      dst_transform=self.transform, dst_crs=self.crs, resampling=Resampling.average)
        tmp = cache.with_suffix(".part")
        with rasterio.open(tmp, "w", driver="GTiff", width=w, height=h, count=1, dtype="float32", crs=self.crs,
                           transform=self.transform, compress="deflate") as d:
            d.write(dst, 1)
        tmp.replace(cache)
        return dst

    @property
    def bounds(self):
        h, w = self.shape
        t = self.transform
        return (t.c, t.f + h * t.e, t.c + w * t.a, t.f)

    def rows_cols(self, lat, lon):
        """Population-grid row/col index for 1-D latitude and longitude vectors (-1 = outside)."""
        t = self.transform
        r = np.floor((t.f - np.asarray(lat, float)) / -t.e).astype(np.int64)
        c = np.floor((np.asarray(lon, float) - t.c) / t.a).astype(np.int64)
        r[(r < 0) | (r >= self.shape[0])] = -1
        c[(c < 0) | (c >= self.shape[1])] = -1
        return r, c

    def land_mask(self, lat, lon) -> np.ndarray:
        """2-D land mask for a regular GWA grid given its 1-D lat (rows) and lon (cols) centre vectors."""
        r, c = self.rows_cols(lat, lon)
        out = np.zeros((len(r), len(c)), dtype=bool)
        rv, cv = r >= 0, c >= 0
        if rv.any() and cv.any():
            out[np.ix_(rv, cv)] = self.land[np.ix_(r[rv], c[cv])] >= LAND_THRESHOLD
        return out

    def cell_table(self) -> pd.DataFrame:
        """Population, land area and density per ERA5 cell (key = ilat * 1440 + ilon)."""
        h, w = self.shape
        t = self.transform
        lat = t.f + (np.arange(h) + 0.5) * t.e
        lon = t.c + (np.arange(w) + 0.5) * t.a
        ilat = np.rint((lat + 90.0) / ERA5_RES_DEG).astype(np.int64)
        ilon = np.rint(((lon + 180.0) % 360.0) / ERA5_RES_DEG).astype(np.int64) % 1440
        area = pixel_area_km2(lat, self.res)  # km2 per pixel, per row
        pop_sum, land_sum = {}, {}
        step = 600
        for r0 in range(0, h, step):
            sl = slice(r0, min(h, r0 + step))
            key = (ilat[sl, None] * 1440 + ilon[None, :]).ravel()
            uk, inv = np.unique(key, return_inverse=True)
            ps = np.bincount(inv, weights=self.pop[sl].ravel(), minlength=len(uk))
            ls = np.bincount(inv, weights=(self.land[sl] * area[sl, None]).ravel(), minlength=len(uk))
            for k, p, l in zip(uk.tolist(), ps.tolist(), ls.tolist()):
                pop_sum[k] = pop_sum.get(k, 0.0) + p
                land_sum[k] = land_sum.get(k, 0.0) + l
        df = pd.DataFrame({"key": list(pop_sum), "population": list(pop_sum.values()), "land_area_km2": list(land_sum.values())})
        df["pop_density_per_km2"] = np.where(df["land_area_km2"] > 0, df["population"] / df["land_area_km2"].where(df["land_area_km2"] > 0), 0.0)
        return df
