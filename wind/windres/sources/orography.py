"""ERA5 model orography: the mean ground elevation of every ERA5 0.25 degree grid cell.

Source: ERA5 hourly data on single levels, variable 'geopotential' (surface geopotential, invariant
in time), Copernicus Climate Change Service (CDS), CC BY 4.0. Elevation [m] = geopotential / g0.

This is the terrain height the ERA5 model itself uses for the cell, so it is consistent with the ERA5
surface pressure and with the air density derived from it. It is an average over the ~28 km cell:
mountain tops and valleys inside a cell can be hundreds of metres higher or lower. Over sea it is ~0.

One global field (721 x 1440 values, about 2 MB) is downloaded once with the CDS API and kept as
raw/era5/era5_orography_0p25.nc in the database folder. Needs the same CDS key as the ERA5 download.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from ..grid import era5_index

G0 = 9.80665  # m/s2, standard gravity used by ECMWF to convert geopotential to height
CDS_DATASET = "reanalysis-era5-single-levels"
CDS_URL = "https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels"
FILE = "raw/era5/era5_orography_0p25.nc"
DATASET_ID = "ERA5_orography"


def register(store):
    store.register_dataset(
        dataset_id=DATASET_ID, name="ERA5 model orography (surface geopotential / g0)", version="ERA5 (C3S), 0.25 deg",
        provider="Copernicus Climate Change Service (C3S) / ECMWF", access_url=CDS_URL, licence="CC-BY-4.0",
        attribution="Hersbach et al. (2023): ERA5 hourly data on single levels from 1940 to present. C3S CDS. DOI: 10.24381/cds.adbb2d47",
        is_synthetic=False, notes="Mean terrain height of the 0.25 degree cell as used by the ERA5 model; not a local elevation.")


def file_path(store) -> Path:
    return Path(store.root) / FILE


def download(store, force: bool = False) -> Path:
    """Fetch the global ERA5 surface geopotential once (CDS API). Returns the local file."""
    target = file_path(store)
    if target.exists() and not force:
        return target
    import cdsapi  # optional dependency

    from .era5 import cds_api_key

    key = cds_api_key()
    if not key:
        raise RuntimeError("No CDS API key found. Set CDSAPI_KEY or create ~/.cdsapirc (see docs/USER_GUIDE.md).")
    client = cdsapi.Client(url=os.environ.get("CDSAPI_URL", "https://cds.climate.copernicus.eu/api"), key=key,
                           quiet=True, progress=False)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".part")
    # The field does not change in time; any single hour gives the same values.
    client.retrieve(CDS_DATASET, {"product_type": ["reanalysis"], "variable": ["geopotential"], "year": ["2024"],
                                  "month": ["01"], "day": ["01"], "time": ["00:00"], "data_format": "netcdf",
                                  "download_format": "unarchived"}, str(tmp))
    tmp.replace(target)
    register(store)
    return target


def load(store) -> np.ndarray | None:
    """Elevation [m] on the ERA5 grid as array [ilat, ilon] with the indices of grid.era5_index
    (ilat from -90, ilon from -180), or None when the file has not been downloaded."""
    path = file_path(store)
    if not path.exists():
        return None
    import xarray as xr

    with xr.open_dataset(path) as ds:
        da = ds["z"].squeeze(drop=True).load()
    lat, lon = da["latitude"].values, da["longitude"].values
    ilat, ilon = era5_index(lat, lon)
    grid = np.full((721, 1440), np.nan)
    grid[np.ix_(ilat, ilon)] = da.values / G0
    return grid


def elevation_m(store, lat, lon) -> np.ndarray:
    """Cell-mean ground elevation [m] at the ERA5 grid points nearest to lat/lon (NaN without the file)."""
    grid = load(store)
    lat = np.asarray(lat, float)
    if grid is None:
        return np.full(lat.shape, np.nan)
    ilat, ilon = era5_index(lat, lon)
    return grid[ilat, ilon]
