"""Shared fixtures. Everything here is synthetic and offline; no network access is used."""
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import transform as warp_transform
from rasterio.warp import transform_bounds

from windres import gwa
from windres.config import AppConfig
from windres.storage import Store

BBOX = (4.0, 52.0, 5.0, 52.5)  # W, S, E, N
RES = 0.0025
SEA_NORTH_OF = 52.3  # fake coastline
EMPTY_WEST_OF = 4.5  # nobody lives west of this longitude


def register_fake(store: Store, iso3, layer, p):
    """Register a fake GWA file in gwa_files (as extract-gwa does for a real one)."""
    with rasterio.open(p) as d:
        b, res = d.bounds, d.res[0]
    store.upsert_df("gwa_files", gwa._row(iso3, layer, 100, str(p.relative_to(store.root)), "test://fake", "test://fake",
                                          "ok", "", gwa_version="GWA 4", res_deg=res, west=b.left, south=b.bottom,
                                          east=b.right, north=b.top))


def write_fake_gwa(store: Store, iso3="TST"):
    """Fake GWA files: speed increases westward (4.0E -> 9 m/s, 5.0E -> 5 m/s)."""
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
        register_fake(store, iso3, layer, p)
    return iso3


def write_fake_population(root):
    """Fake GHS-POP (30", EPSG:4326) and GHS-LAND (1 km Mollweide, nodata = sea) around the test BBOX."""
    res = 1 / 120
    w, s, e, n = 3.5, 51.5, 5.5, 53.0
    nx, ny = int(round((e - w) / res)), int(round((n - s) / res))
    lon = w + res * (np.arange(nx) + 0.5)
    lat = n - res * (np.arange(ny) + 0.5)
    pop = np.where(lon[None, :] >= EMPTY_WEST_OF, 50.0, 0.0) * np.ones((ny, 1))
    pop[lat > SEA_NORTH_OF, :] = 0.0
    with rasterio.open(root / "pop.tif", "w", driver="GTiff", width=nx, height=ny, count=1, dtype="float64",
                       crs="EPSG:4326", transform=from_origin(w, n, res, res)) as d:
        d.write(pop, 1)
    crs = "ESRI:54009"
    mw, ms, me, mn = transform_bounds("EPSG:4326", crs, w, s, e, n, densify_pts=21)
    mres = 1000.0
    mx, my = int(np.ceil((me - mw) / mres)), int(np.ceil((mn - ms) / mres))
    xs = mw + mres * (np.arange(mx) + 0.5)
    ys = mn - mres * (np.arange(my) + 0.5)
    X, Y = np.meshgrid(xs, ys)
    lo, la = warp_transform(crs, "EPSG:4326", X.ravel(), Y.ravel())
    la = np.asarray(la).reshape(X.shape)
    land = np.where(la > SEA_NORTH_OF, np.uint32(4294967295), np.uint32(1_000_000)).astype("uint32")
    with rasterio.open(root / "land.tif", "w", driver="GTiff", width=mx, height=my, count=1, dtype="uint32",
                       crs=crs, transform=from_origin(mw, mn, mres, mres), nodata=4294967295) as d:
        d.write(land, 1)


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
    return c
