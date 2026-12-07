# ERA5 hourly data (ARCO download, synthetic for tests) and ERA5 orography.
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import lfilter

from .config import era5_index, era5_point_from_id
from .stats import G0

ARCO_GEO_URL = "https://arco.datastores.ecmwf.int/cadl-arco-geo-002/arco/reanalysis_era5_single_levels/sfc/geoChunked.zarr"
ERA5_ATTRIBUTION = ("Hersbach et al. (2023): ERA5 hourly data on single levels from 1940 to present. C3S CDS. "
                    "DOI: 10.24381/cds.adbb2d47")
CDS_DATASET = "reanalysis-era5-single-levels"
CDS_URL = "https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels"
OROGRAPHY_FILE = "raw/era5/era5_orography_0p25.nc"
OROGRAPHY_DATASET_ID = "ERA5_orography"

# our column -> variable names in the store
VAR_CANDIDATES = {
    "u10": ["u10", "10m_u_component_of_wind"],
    "v10": ["v10", "10m_v_component_of_wind"],
    "u100": ["u100", "100m_u_component_of_wind"],
    "v100": ["v100", "100m_v_component_of_wind"],
    "t2m": ["t2m", "2m_temperature"],
    "d2m": ["d2m", "2m_dewpoint_temperature"],
    "sp": ["sp", "surface_pressure"],
    "blh": ["blh", "boundary_layer_height"],
}


def cds_api_key() -> str | None:
    # CDS key from CDSAPI_KEY, .env, UNTRACKED/.env or ~/.cdsapirc.
    k = os.environ.get("CDSAPI_KEY")
    env = next((f for f in (Path(".env"), Path("UNTRACKED/.env")) if f.exists()), None)
    if not k and env:
        for line in env.read_text().splitlines():
            if line.strip().startswith("CDSAPI_KEY="):
                k = line.split("=", 1)[1].strip().strip('"')
    if k:
        return k.strip()
    rc = Path.home() / ".cdsapirc"
    if rc.exists():
        for line in rc.read_text().splitlines():
            if line.strip().startswith("key:"):
                return line.split(":", 1)[1].strip()
    return None


def dataset_meta(backend: str) -> dict:
    if backend == "synthetic":
        return dict(dataset_id="SYNTHETIC_ERA5_STANDIN", name="Synthetic ERA5-like series (NOT ERA5)", version="synthetic-1",
                    provider="windres test generator", access_url="", licence="n/a", attribution="n/a", is_synthetic=True,
                    notes="AR(1) + seasonal + diurnal model scaled to GWA mean. For software testing only.")
    return dict(dataset_id=f"ERA5_{backend}", name="ERA5 hourly data on single levels", version="ERA5 (C3S), 0.25 deg",
                provider="Copernicus Climate Change Service (C3S) / ECMWF", access_url=ARCO_GEO_URL, licence="CC-BY-4.0",
                attribution=ERA5_ATTRIBUTION, is_synthetic=False, notes="Latest days may be ERA5T (preliminary).")


def _pick(ds, names):
    for n in names:
        if n in ds.variables:
            return n
    return None


class ArcoBackend:
    name = "arco"

    def __init__(self, api_key: str | None = None, url: str = ARCO_GEO_URL, variables=None):
        import xarray as xr

        key = api_key or cds_api_key()
        if not key:
            raise RuntimeError("No CDS API key found. Set CDSAPI_KEY or create ~/.cdsapirc (see .env.example).")
        self.ds = xr.open_zarr(url, consolidated=True, chunks=None,
                               storage_options={"headers": {"Authorization": f"Bearer {key}"}})
        self.tname = "valid_time" if "valid_time" in self.ds.dims else "time"
        self.vars = {}
        for col, cands in VAR_CANDIDATES.items():
            if variables is not None and col not in variables:
                continue
            n = _pick(self.ds, cands)
            if n:
                self.vars[col] = n
        missing = {"u10", "v10", "u100", "v100"} - set(self.vars)
        if missing:
            raise RuntimeError(f"ARCO store lacks wind variables {missing}; found {list(self.ds.data_vars)[:30]}")
        lon = self.ds["longitude"].values
        self.lon_0_360 = bool(lon.max() > 180)

    def fetch(self, point_ids, start, end) -> dict[str, pd.DataFrame]:
        # Fetch several points; neighbours are loaded as one box.
        pts = [era5_point_from_id(p) for p in point_ids]
        lats = np.array([p[2] for p in pts])
        lons = np.array([p[3] for p in pts])
        if self.lon_0_360:
            lons = lons % 360
        tsel = {self.tname: slice(pd.Timestamp(start), pd.Timestamp(end) + pd.Timedelta(hours=23))}
        lat_lo, lat_hi = lats.min() - 1e-6, lats.max() + 1e-6
        lon_lo, lon_hi = lons.min() - 1e-6, lons.max() + 1e-6
        latc = self.ds["latitude"].values
        lat_slice = slice(lat_hi, lat_lo) if latc[0] > latc[-1] else slice(lat_lo, lat_hi)
        box = self.ds[list(self.vars.values())].sel(latitude=lat_slice, longitude=slice(lon_lo, lon_hi), **tsel).load()
        out = {}
        times = pd.to_datetime(box[self.tname].values)
        for pid, la, lo in zip(point_ids, lats, lons):
            sub = box.sel(latitude=la, longitude=lo, method="nearest")
            df = pd.DataFrame({"time": times})
            for col, n in self.vars.items():
                df[col] = sub[n].values.astype("float32")
            out[pid] = df
        return out


class SyntheticBackend:
    # Deterministic ERA5-like series for the offline tests. NOT ERA5.

    name = "synthetic"

    def __init__(self, target_mean_100m: dict[str, float] | None = None, seed: int = 0):
        self.target = target_mean_100m or {}
        self.seed = seed

    def fetch(self, point_ids, start, end) -> dict[str, pd.DataFrame]:
        out = {}
        t = pd.date_range(pd.Timestamp(start), pd.Timestamp(end) + pd.Timedelta(hours=23), freq="1h")
        n = len(t)
        doy = t.day_of_year.to_numpy()
        hod = t.hour.to_numpy()
        for pid in point_ids:
            ilat, ilon, lat, lon = era5_point_from_id(pid)
            rng = np.random.default_rng([ilat, ilon, int(t[0].year), int(t[0].day_of_year), self.seed])
            target = self.target.get(pid, 8.0)
            # AR(1) components -> Weibull-like speed
            phi = np.exp(-1 / 30.0)
            e = rng.standard_normal((2, n)) * np.sqrt(1 - phi**2)
            x = lfilter([1.0], [1.0, -phi], e, axis=1)
            season = 1 + 0.25 * np.cos(2 * np.pi * (doy - 15) / 365.25) * np.sign(lat)
            mean_dir = rng.uniform(0, 2 * np.pi)
            u_mean, v_mean = 0.5 * np.cos(mean_dir), 0.5 * np.sin(mean_dir)
            u100 = (u_mean + x[0]) * season
            v100 = (v_mean + x[1]) * season
            sp = np.hypot(u100, v100)
            scale = target / max(np.mean(sp), 1e-6) * (1 + 0.04 * rng.standard_normal())  # interannual variability
            u100, v100 = u100 * scale, v100 * scale
            # 10 m: diurnal shear cycle
            alpha = 0.14 + 0.10 * np.cos(2 * np.pi * (hod - 3) / 24) + 0.03 * rng.standard_normal(n)
            f = 10.0 ** (-alpha)
            df = pd.DataFrame({
                "time": t, "u100": u100, "v100": v100, "u10": u100 * f, "v10": v100 * f,
                "t2m": 283 + 8 * np.cos(2 * np.pi * (doy - 200) / 365.25) + 3 * np.cos(2 * np.pi * (hod - 15) / 24),
                "d2m": 278 + 6 * np.cos(2 * np.pi * (doy - 200) / 365.25),
                "sp": 101000 + 500 * np.sin(2 * np.pi * doy / 9),
                "blh": 600 + 500 * np.cos(2 * np.pi * (hod - 14) / 24) + 100 * rng.standard_normal(n),
            })
            out[pid] = df
        return out


def with_retries(fn, max_retries=4, base_delay=2.0):
    last = None
    for i in range(max_retries):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - network stacks raise many types
            last = exc
            time.sleep(base_delay * 2**i)
    raise last


def register_orography(store):
    store.register_dataset(
        dataset_id=OROGRAPHY_DATASET_ID, name="ERA5 model orography (surface geopotential / g0)", version="ERA5 (C3S), 0.25 deg",
        provider="Copernicus Climate Change Service (C3S) / ECMWF", access_url=CDS_URL, licence="CC-BY-4.0",
        attribution=ERA5_ATTRIBUTION,
        is_synthetic=False, notes="Mean terrain height of the 0.25 degree cell as used by the ERA5 model; not a local elevation.")


def orography_path(store) -> Path:
    return Path(store.root) / OROGRAPHY_FILE


def download_orography(store, force: bool = False) -> Path:
    # Download the ERA5 surface geopotential once (CDS API).
    target = orography_path(store)
    if target.exists() and not force:
        return target
    import cdsapi

    key = cds_api_key()
    if not key:
        raise RuntimeError("No CDS API key found. Set CDSAPI_KEY or create ~/.cdsapirc (see .env.example).")
    client = cdsapi.Client(url=os.environ.get("CDSAPI_URL", "https://cds.climate.copernicus.eu/api"), key=key,
                           quiet=True, progress=False)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".part")
    # time-invariant field
    client.retrieve(CDS_DATASET, {"product_type": ["reanalysis"], "variable": ["geopotential"], "year": ["2024"],
                                  "month": ["01"], "day": ["01"], "time": ["00:00"], "data_format": "netcdf",
                                  "download_format": "unarchived"}, str(tmp))
    tmp.replace(target)
    register_orography(store)
    return target


def load_orography(store) -> np.ndarray | None:
    # Elevation [m] as an [ilat, ilon] array, or None.
    path = orography_path(store)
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
    # Cell-mean ground elevation [m] at the nearest ERA5 points.
    grid = load_orography(store)
    lat = np.asarray(lat, float)
    if grid is None:
        return np.full(lat.shape, np.nan)
    ilat, ilon = era5_index(lat, lon)
    return grid[ilat, ilon]
