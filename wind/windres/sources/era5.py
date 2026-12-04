"""ERA5 hourly single-level connectors.

Backends
--------
arco (default)    Copernicus/ECMWF ARCO Zarr, GEO-CHUNKED store optimised for long point series:
                  https://arco.datastores.ecmwf.int/cadl-arco-geo-002/arco/reanalysis_era5_single_levels/sfc/geoChunked.zarr
                  Auth: header "Authorization: Bearer <CDS API key>" (free CDS account; licence accepted
                  on the CDS website). Data are streamed chunk-by-chunk into memory; only the extracted
                  point series are written locally (Parquet). No GRIB/NetCDF files are saved.
cds_timeseries    CDS API dataset 'reanalysis-era5-single-levels-timeseries' (nearest grid point).
                  Each request returns a small NetCDF that is parsed and deleted immediately.
synthetic         Offline stand-in with ERA5-like structure for tests and demos. Its dataset is
                  registered with is_synthetic = TRUE and must never be used as resource evidence.

Variables retrieved: 10 m and 100 m u/v [m/s], t2m and d2m [K], sp [Pa], blh [m].
ERA5 has no hourly single-level wind above 100 m; see physics.py for height conversion.
"""
from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.signal import lfilter
import pandas as pd

from ..grid import era5_point_from_id

ARCO_GEO_URL = "https://arco.datastores.ecmwf.int/cadl-arco-geo-002/arco/reanalysis_era5_single_levels/sfc/geoChunked.zarr"

# candidate variable names (short name first; CDS long name second) -> our column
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
CDS_VARS = ["10m_u_component_of_wind", "10m_v_component_of_wind", "100m_u_component_of_wind",
            "100m_v_component_of_wind", "2m_temperature", "2m_dewpoint_temperature", "surface_pressure",
            "boundary_layer_height"]


def cds_api_key() -> str | None:
    """Key lookup order: env CDSAPI_KEY, ./.env or ./UNTRACKED/.env (CDSAPI_KEY=...), ~/.cdsapirc ('key: ...'). Never logged."""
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
    url = ARCO_GEO_URL if backend == "arco" else "https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels-timeseries"
    return dict(dataset_id=f"ERA5_{backend}", name="ERA5 hourly data on single levels", version="ERA5 (C3S), 0.25 deg",
                provider="Copernicus Climate Change Service (C3S) / ECMWF", access_url=url, licence="CC-BY-4.0",
                attribution="Hersbach et al. (2023): ERA5 hourly data on single levels from 1940 to present. C3S CDS. DOI: 10.24381/cds.adbb2d47",
                is_synthetic=False, notes="Latest days may be ERA5T (preliminary).")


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
            raise RuntimeError("No CDS API key found. Set CDSAPI_KEY or create ~/.cdsapirc (see docs/USER_GUIDE.md).")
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

    def chunk_info(self) -> dict:
        v = self.ds[self.vars["u100"]]
        return {"dims": v.dims, "chunks": v.encoding.get("chunks"), "dtype": str(v.dtype)}

    def fetch(self, point_ids, start, end) -> dict[str, pd.DataFrame]:
        """Fetch several points. Neighbouring points are loaded as one box so shared chunks
        are transferred once."""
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


class CdsTimeseriesBackend:
    name = "cds_timeseries"

    def __init__(self):
        import cdsapi  # optional dependency

        self.client = cdsapi.Client(quiet=True, progress=False)

    def fetch(self, point_ids, start, end) -> dict[str, pd.DataFrame]:
        import xarray as xr

        out = {}
        for pid in point_ids:
            _, _, lat, lon = era5_point_from_id(pid)
            req = {"variable": CDS_VARS, "location": {"longitude": float(lon), "latitude": float(lat)},
                   "date": [f"{pd.Timestamp(start).date()}/{pd.Timestamp(end).date()}"], "data_format": "netcdf"}
            with tempfile.TemporaryDirectory() as td:
                target = Path(td) / "ts.nc"
                self.client.retrieve("reanalysis-era5-single-levels-timeseries", req, str(target))
                ds = xr.open_dataset(target).load()
            tname = "valid_time" if "valid_time" in ds.dims else "time"
            df = pd.DataFrame({"time": pd.to_datetime(ds[tname].values)})
            for col, cands in VAR_CANDIDATES.items():
                n = _pick(ds, cands)
                df[col] = np.asarray(ds[n].values).ravel().astype("float32") if n else np.nan
            out[pid] = df
        return out


class SyntheticBackend:
    """Deterministic ERA5-like series for tests/demos. NOT ERA5."""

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
            # AR(1) gaussian components -> Rayleigh/Weibull-like speed with ~2-day memory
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
            # 10 m: diurnal shear cycle (stable nights -> higher alpha)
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


def make_backend(name: str, **kw):
    if name == "arco":
        return ArcoBackend(**kw)
    if name == "cds_timeseries":
        return CdsTimeseriesBackend()
    if name == "synthetic":
        return SyntheticBackend(**kw)
    raise ValueError(f"unknown ERA5 backend {name!r}")


def with_retries(fn, max_retries=4, base_delay=2.0):
    last = None
    for i in range(max_retries):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - network stacks raise many types
            last = exc
            time.sleep(base_delay * 2**i)
    raise last
