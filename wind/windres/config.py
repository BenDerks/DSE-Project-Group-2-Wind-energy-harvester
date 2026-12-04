"""Configuration (TOML) and analysis-settings hashing.

Analysis settings that change results are hashed into `analysis_id`, so results computed with
different methods can never be silently mixed.
"""
from __future__ import annotations

import hashlib
import json
import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .physics import DensityConfig, ShearConfig
from .version import METHOD_VERSION

GWA_HEIGHTS = (10, 50, 100, 150, 200)
GWA_LAYERS = ("wind-speed", "power-density", "combined-Weibull-A", "combined-Weibull-k")


@dataclass
class RegionConfig:
    name: str = "demo"
    countries: list[str] = field(default_factory=lambda: ["NLD"])  # ISO3 codes for GWA country files; [] = all GWA files in the database
    bbox: list[float] | None = None  # optional [W, S, E, N] clip, degrees
    # Multi-continent regions (GWA global rasters cut per area, see sources/gwa_global.py):
    boundaries: str | None = None  # Natural Earth admin-0 countries zip/shp, relative to db_path or absolute
    continents: list[str] = field(default_factory=list)  # Natural Earth CONTINENT values to include
    subregions: list[str] = field(default_factory=list)  # Natural Earth SUBREGION values to include as well
    include_overseas_parts: bool = True  # parts of European countries south of 35 N and (west of 25 W or south of 20 N)


@dataclass
class GwaConfig:
    heights: list[int] = field(default_factory=lambda: list(GWA_HEIGHTS))
    layers: list[str] = field(default_factory=lambda: list(GWA_LAYERS))
    request_delay_s: float = 2.0  # politeness delay between API requests
    max_files_without_confirm: int = 40  # guard against bulk downloads (GWA terms)
    global_raster_dir: str | None = None  # optional: local/remote global GWA GeoTIFFs (DTU data.dtu.dk)


@dataclass
class ScreeningConfig:
    gwa_height_m: int = 100
    min_mean_speed_m_s: float | None = 7.0
    max_mean_speed_m_s: float | None = None
    min_power_density_w_m2: float | None = None
    logic: str = "and"
    min_windy_share: float | None = None  # 0-1: cells where a smaller share of the land passes are excluded
    # Screen at another height without downloading it: GWA speeds at gwa_height_m are scaled per ERA5 cell by the
    # latest analysis' ratio mean speed(target) / mean speed(gwa_height_m); power law 1/7 where no ERA5 data.
    gwa_scale_to_height_m: float | None = None
    # Population / land filter (JRC GHS-POP grid; see sources/population.py). Off by default.
    land_only: bool = False  # drop GWA pixels where the population grid has no data (water)
    min_population_density_per_km2: float | None = None  # drop ERA5 cells below this density
    population_raster: str | None = None  # GHS-POP GeoTIFF, relative to db_path or absolute
    land_raster: str | None = None  # GHS-LAND GeoTIFF, relative to db_path or absolute


@dataclass
class Era5Config:
    backend: str = "arco"  # arco | cds_timeseries | synthetic
    start: str = "2015-01-01"
    end: str = "2024-12-31"
    concurrency: int = 1  # ERA5 blocks fetched in parallel (threads); 4-8 saturates a ~150 Mbit/s link
    max_retries: int = 4
    # Variables to fetch and use. Wind (u/v at 10 and 100 m) is required; t2m+sp give air density,
    # d2m adds humidity to the density, blh only feeds a diagnostic column.
    variables: list[str] = field(default_factory=lambda: ["u10", "v10", "u100", "v100", "t2m", "d2m", "sp", "blh"])
    max_points_without_confirm: int = 200


@dataclass
class AnalysisConfig:
    label: str = "default"
    heights_m: list[float] = field(default_factory=lambda: [10, 50, 100, 150, 200, 300, 400, 500])
    start: str | None = None  # defaults to era5.start / era5.end
    end: str | None = None
    calm_threshold_m_s: float = 0.0
    low_wind_threshold_m_s: float = 4.0  # default stored threshold; any other is computed on demand
    high_wind_threshold_m_s: float = 25.0
    rolling_window_days: float = 182.0
    deployment_start_mmdd: str | None = None  # e.g. "11-01" -> Nov-Apr if deployment_months = 6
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
    # filter applied after the analysis (results package): drop cells whose ERA5 mean speed is below this
    min_mean_speed_m_s: float | None = None
    mean_speed_height_m: float = 100.0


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


def load_config(path: str | Path | None) -> AppConfig:
    if path is None:
        return AppConfig()
    with open(path, "rb") as f:
        data = tomllib.load(f)
    cfg = _build(AppConfig, data)
    base = Path(path).resolve().parent.parent if Path(path).parent.name == "config" else Path(path).resolve().parent
    if not Path(cfg.db_path).is_absolute():
        cfg.db_path = str(base / cfg.db_path)
    return cfg
