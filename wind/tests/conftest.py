"""Shared fixtures. Everything here is synthetic and offline; no network access is used."""
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from windres.config import AppConfig
from windres.sources import gwa
from windres.storage import Store

BBOX = (4.0, 52.0, 5.0, 52.5)  # W, S, E, N
RES = 0.0025


def write_fake_gwa(store: Store, iso3="TST"):
    """Fake GWA country files: speed increases westward (4.0E -> 9 m/s, 5.0E -> 5 m/s)."""
    w, s, e, n = BBOX
    nx, ny = int(round((e - w) / RES)), int(round((n - s) / RES))
    lon = w + RES * (np.arange(nx) + 0.5)
    ws = np.tile(9.0 - 4.0 * (lon - w) / (e - w), (ny, 1)).astype("float32")
    ws[:5, :5] = np.nan  # nodata corner
    k = np.full_like(ws, 2.0)
    A = ws / 0.8862  # Gamma(1 + 1/2) for k = 2
    pdens = 0.5 * 1.225 * A**3 * 1.3293  # Gamma(1 + 3/2)
    layers = {"wind-speed": ws, "power-density": pdens, "combined-Weibull-A": A, "combined-Weibull-k": k}
    tr = from_origin(w, n, RES, RES)
    for layer, arr in layers.items():
        p = gwa.file_path(store, iso3, layer, 100)
        p.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(p, "w", driver="GTiff", width=nx, height=ny, count=1, dtype="float32",
                           crs="EPSG:4326", transform=tr, nodata=np.nan) as d:
            d.write(arr, 1)
        gwa._record(store, iso3, layer, 100, p, "test://fake", "test://fake/v4")
    return iso3


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "db")
    yield s
    s.close()


@pytest.fixture
def cfg(tmp_path):
    c = AppConfig(db_path=str(tmp_path / "db"))
    c.region.countries = ["TST"]
    c.era5.backend = "synthetic"
    c.era5.start, c.era5.end = "2022-01-01", "2023-12-31"
    c.analysis.heights_m = [10, 50, 100, 200, 500]
    c.analysis.deployment_start_mmdd = "11-01"
    return c
