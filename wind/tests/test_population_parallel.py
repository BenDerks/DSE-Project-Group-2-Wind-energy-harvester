"""Population/land filter, per-country stitching and parallel analysis (synthetic, offline)."""
import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import transform as warp_transform
from rasterio.warp import transform_bounds

from conftest import BBOX, RES, write_fake_gwa
from windres import analysis, screening
from windres.sources import gwa
from windres.storage import Store

POP = {"land_only": True, "min_density": 5.0, "pop_raster": "pop.tif", "land_raster": "land.tif"}
SEA_NORTH_OF = 52.3  # fake coastline
EMPTY_WEST_OF = 4.5  # nobody lives west of this longitude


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


def test_population_and_land_filter(store):
    write_fake_gwa(store)
    write_fake_population(store.root)
    cells, reps, info = screening.screen(store, ["TST"], {"height": 100, "min_ws": 5.0}, persist=True, pop=POP)
    assert info["n_excluded_cells"] > 0 and info["n_candidate_cells"] > 0
    # water: no cell is built only from sea pixels, and no pixel north of the coast is used
    assert (cells["south"] < SEA_NORTH_OF).all()
    assert (cells["centroid_lat"].dropna() < SEA_NORTH_OF).all()
    # sparsely inhabited cells are kept on the map but excluded; populated cells are not
    west = cells[cells["east"] <= EMPTY_WEST_OF]
    east = cells[cells["west"] >= EMPTY_WEST_OF]
    assert (west["excluded"] == screening.EXCLUDED_SPARSE).all() and len(west)
    assert east["excluded"].isna().all() and len(east)
    assert (east["pop_density_per_km2"] > POP["min_density"]).all()
    # only candidates (passing and not excluded) become ERA5 points
    pts = set(store.q("SELECT point_id FROM era5_points")["point_id"])
    cand = set(cells.loc[(cells["n_pass"] > 0) & cells["excluded"].isna(), "cell_id"])
    assert pts == cand
    stored = store.q("SELECT cell_id, excluded, pop_density_per_km2 FROM screening_cells")
    assert set(stored.loc[stored["excluded"].notna(), "cell_id"]) == set(cells.loc[cells["excluded"].notna(), "cell_id"])
    # the filter is part of the screening identity
    _, _, info2 = screening.screen(store, ["TST"], {"height": 100, "min_ws": 5.0})
    assert info2["screening_id"] != info["screening_id"]


def _split_country(store, iso3, west_of=None, east_of=None):
    """Copy the fake TST layers into a new 'country' that keeps only pixels west/east of a longitude."""
    for layer in ("wind-speed", "power-density"):
        src = gwa.file_path(store, "TST", layer, 100)
        dst = gwa.file_path(store, iso3, layer, 100)
        dst.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(src) as d:
            a, prof = d.read(1), d.profile
            lon = d.transform.c + RES * (np.arange(d.width) + 0.5)
        keep = np.ones(a.shape[1], bool)
        if west_of is not None:
            keep &= lon < west_of
        if east_of is not None:
            keep &= lon >= east_of
        a[:, ~keep] = np.nan
        with rasterio.open(dst, "w", **prof) as d:
            d.write(a, 1)
        gwa._record(store, iso3, layer, 100, dst, "test://fake", "test://fake/v4")


def test_countries_stitched_like_one_region(store):
    write_fake_gwa(store)
    border = 4.4513  # deliberately not on an ERA5 cell boundary
    _split_country(store, "AAA", west_of=border)
    _split_country(store, "BBB", east_of=border)
    crit = {"height": 100, "min_ws": 7.0}
    whole, rw, _ = screening.screen(store, ["TST"], crit)
    split, rs, _ = screening.screen(store, ["AAA", "BBB"], crit)
    cols = ["cell_id", "n_gwa_pixels", "n_pass", "pass_area_km2", "gwa_ws_mean_all", "gwa_ws_max", "gwa_ws_mean_pass",
            "gwa_pd_mean_pass", "centroid_lat", "centroid_lon"]
    a = whole[cols].sort_values("cell_id").reset_index(drop=True)
    b = split[cols].sort_values("cell_id").reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b, check_dtype=False, rtol=1e-9)
    border_cells = split[split["countries"] == "AAA,BBB"]
    assert len(border_cells) > 0
    pd.testing.assert_frame_equal(rw.sort_values("cell_id")[["cell_id", "lat", "lon", "ws"]].reset_index(drop=True),
                                  rs.sort_values("cell_id")[["cell_id", "lat", "lon", "ws"]].reset_index(drop=True),
                                  check_dtype=False)


def test_parallel_analysis_matches_serial(cfg):
    store = Store(cfg.db_path)
    write_fake_gwa(store)
    screening.screen(store, ["TST"], {"height": 100, "min_ws": 7.0}, persist=True)
    pts = store.q("SELECT point_id FROM era5_points ORDER BY point_id")["point_id"].tolist()[:6]
    analysis.ingest_era5(store, cfg, pts)
    q = "SELECT * EXCLUDE (computed_utc) FROM era5_stats WHERE analysis_id=? ORDER BY point_id, height_m, period"
    qm = "SELECT * FROM era5_monthly WHERE analysis_id=? ORDER BY point_id, height_m, year, month"
    aid = analysis.run_analysis(store, cfg, workers=1)
    serial, serial_m = store.q(q, [aid]), store.q(qm, [aid])
    aid2 = analysis.run_analysis(store, cfg, workers=2)
    assert aid2 == aid
    pd.testing.assert_frame_equal(serial, store.q(q, [aid]))
    pd.testing.assert_frame_equal(serial_m, store.q(qm, [aid]))
    assert len(serial) == len(pts) * len(cfg.analysis.heights_m) * 6
    store.close()


@pytest.mark.parametrize("workers,expected", [(1, 1), (3, 3), (0, None)])
def test_worker_count(cfg, workers, expected):
    cfg.compute.workers = workers
    n = analysis.n_workers(cfg)
    assert n == expected if expected else n >= 1
