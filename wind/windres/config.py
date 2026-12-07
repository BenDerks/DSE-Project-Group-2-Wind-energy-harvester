"""Configuration (TOML), version constants and ERA5 0.25 degree grid helpers (WGS84, EPSG:4326).

Analysis settings that change results are hashed into analysis_id, so results of different methods are never mixed.
"""
from __future__ import annotations

import hashlib
import json
import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

__version__ = "0.1.0"
METHOD_VERSION = "m1"  # bump when any derived-statistic calculation changes
SCHEMA_VERSION = 2

ERA5_RES_DEG = 0.25
EARTH_R_KM = 6371.0088
LAPSE_RATE = 0.0065  # K/m, ICAO standard tropospheric lapse rate (assumption)
RHO_STD = 1.225  # kg/m^3, ISA sea-level density (fallback assumption)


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


@dataclass
class ShearConfig:
    method: str = "power_law_hourly"  # power_law_hourly | power_law_median | power_law_fixed
    alpha_fixed: float = 1.0 / 7.0  # ASSUMED value, only used by power_law_fixed / as last-resort fallback
    v_min_m_s: float = 1.0  # alpha undefined if V10 or V100 below this
    alpha_valid_min: float = -0.2  # hourly alpha outside this range is treated as invalid ...
    alpha_valid_max: float = 0.8  # ... and replaced by the point-median alpha (flagged, not clipped)


@dataclass
class DensityConfig:
    method: str = "era5_moist_hydrostatic"  # era5_moist_hydrostatic | era5_dry_hydrostatic | constant
    rho_constant: float = RHO_STD
    lapse_rate_k_per_m: float = LAPSE_RATE


@dataclass
class RegionConfig:
    name: str = "demo"
    countries: list[str] = field(default_factory=list)  # area codes; [] = every area with a GWA file in the database
    bbox: list[float] | None = None  # optional [W, S, E, N] clip, degrees
    boundaries: str | None = None  # Natural Earth admin-0 countries zip/shp, relative to db_path or absolute
    continents: list[str] = field(default_factory=list)  # Natural Earth CONTINENT values to include
    subregions: list[str] = field(default_factory=list)  # Natural Earth SUBREGION values to include as well
    include_overseas_parts: bool = True  # parts of European countries south of 35 N and (west of 25 W or south of 20 N)


@dataclass
class GwaConfig:
    global_raster_dir: str | None = None  # folder with the DTU global GWA GeoTIFF, relative to db_path or absolute


@dataclass
class ScreeningConfig:
    gwa_height_m: int = 100
    min_mean_speed_m_s: float | None = 7.0
    max_mean_speed_m_s: float | None = None
    min_power_density_w_m2: float | None = None
    logic: str = "and"
    min_windy_share: float | None = None  # 0-1: cells where a smaller share of the land passes are excluded
    # Screen at another height: GWA speeds at gwa_height_m are scaled per ERA5 cell by the latest analysis' ratio
    # mean speed(target) / mean speed(gwa_height_m); power law 1/7 where there is no ERA5 data.
    gwa_scale_to_height_m: float | None = None
    land_only: bool = False  # drop GWA pixels that are not land (GHS-LAND)
    min_population_density_per_km2: float | None = None  # exclude ERA5 cells below this density (GHS-POP)
    population_raster: str | None = None  # GHS-POP GeoTIFF, relative to db_path or absolute
    land_raster: str | None = None  # GHS-LAND GeoTIFF, relative to db_path or absolute


@dataclass
class Era5Config:
    backend: str = "arco"  # arco | synthetic (offline tests)
    start: str = "2015-01-01"
    end: str = "2024-12-31"
    concurrency: int = 1  # ERA5 blocks fetched in parallel (threads); 4-8 saturates a ~150 Mbit/s link
    max_retries: int = 4
    # u/v at 10 and 100 m are required; t2m + sp give air density, d2m adds humidity, blh feeds a diagnostic column
    variables: list[str] = field(default_factory=lambda: ["u10", "v10", "u100", "v100", "t2m", "d2m", "sp", "blh"])
    max_points_without_confirm: int = 200


@dataclass
class AnalysisConfig:
    label: str = "default"
    heights_m: list[float] = field(default_factory=lambda: [10, 50, 100, 150, 200, 300, 400, 500])
    start: str | None = None  # defaults to era5.start / era5.end
    end: str | None = None
    calm_threshold_m_s: float = 0.0
    low_wind_threshold_m_s: float = 4.0
    high_wind_threshold_m_s: float = 25.0
    rolling_window_days: float = 182.0
    # deployment window: no longer computed; both fields are kept because they are part of analysis_id
    deployment_start_mmdd: str | None = None
    deployment_months: int = 6
    shear: ShearConfig = field(default_factory=ShearConfig)
    density: DensityConfig = field(default_factory=DensityConfig)

    def settings_dict(self) -> dict:
        d = asdict(self)
        d.pop("label")
        d.pop("heights_m")  # heights are a row key, not a method setting
        d["method_version"] = METHOD_VERSION
        return d

    def analysis_id(self) -> str:
        blob = json.dumps(self.settings_dict(), sort_keys=True, default=str)
        return "an_" + hashlib.sha256(blob.encode()).hexdigest()[:10]


@dataclass
class ComputeConfig:
    workers: int = 1  # analysis worker processes; 0 = all CPU cores. Not a method setting (no effect on analysis_id).


@dataclass
class ResultsConfig:
    min_mean_speed_m_s: float | None = None  # sites: drop cells whose ERA5 mean speed at the technology height is lower


@dataclass
class AppConfig:
    db_path: str = "UNTRACKED/data/winddb"
    region: RegionConfig = field(default_factory=RegionConfig)
    gwa: GwaConfig = field(default_factory=GwaConfig)
    screening: ScreeningConfig = field(default_factory=ScreeningConfig)
    era5: Era5Config = field(default_factory=Era5Config)
    analysis: AnalysisConfig = field(default_factory=AnalysisConfig)
    compute: ComputeConfig = field(default_factory=ComputeConfig)
    results: ResultsConfig = field(default_factory=ResultsConfig)


def _build(cls, data: dict):
    obj = cls()
    for k, v in (data or {}).items():
        if not hasattr(obj, k):
            raise KeyError(f"unknown config key {cls.__name__}.{k}")
        cur = getattr(obj, k)
        if hasattr(cur, "__dataclass_fields__") and isinstance(v, dict):
            v = _build(type(cur), v)
        setattr(obj, k, v)
    return obj


def load_config(path: str | Path) -> AppConfig:
    """Read a TOML config. A relative db_path is taken from the folder above config/ (else the file's folder)."""
    with open(path, "rb") as f:
        data = tomllib.load(f)
    cfg = _build(AppConfig, data)
    base = Path(path).resolve().parent.parent if Path(path).parent.name == "config" else Path(path).resolve().parent
    if not Path(cfg.db_path).is_absolute():
        cfg.db_path = str(base / cfg.db_path)
    return cfg
