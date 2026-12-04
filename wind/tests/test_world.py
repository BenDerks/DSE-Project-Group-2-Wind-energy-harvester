"""Multi-continent support: global GWA cut per area, banded screening, parallel/partial ERA5 ingest,
ERA5 import between databases, dry density and map blocks (synthetic, offline)."""
import copy

import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin

from conftest import BBOX, RES, write_fake_gwa
from test_population_parallel import SEA_NORTH_OF, write_fake_population
from windres import analysis, physics, screening
from windres.sources import gwa, gwa_global
from windres.storage import Store, read_raw_dir


def test_banded_screening_equals_single_band(store, monkeypatch):
    write_fake_gwa(store)
    crit = {"height": 100, "min_ws": 7.0}
    whole, rw, _ = screening.screen(store, ["TST"], crit)
    monkeypatch.setattr(screening, "BAND_ROWS", 37)  # band edges cut through ERA5 cells
    banded, rb, _ = screening.screen(store, ["TST"], crit)
    cols = ["cell_id", "n_gwa_pixels", "n_pass", "pass_area_km2", "gwa_ws_mean_all", "gwa_ws_max", "gwa_ws_mean_pass",
            "gwa_pd_mean_pass", "centroid_lat", "centroid_lon", "rep_location_id"]
    pd.testing.assert_frame_equal(whole[cols].sort_values("cell_id").reset_index(drop=True),
                                  banded[cols].sort_values("cell_id").reset_index(drop=True), check_dtype=False, rtol=1e-9)


def _write_areas(path):
    """Natural-Earth-like shapefile: AAA (Africa) west of 4.5E, EEE (Europe) east of it."""
    import shapefile

    w, s, e, n = BBOX
    with shapefile.Writer(str(path), shapeType=shapefile.POLYGON) as wr:
        for f in ("ADM0_A3", "NAME", "CONTINENT", "SUBREGION"):
            wr.field(f, "C", size=40)
        wr.poly([[(w - 1, s - 1), (w - 1, n + 1), (4.5, n + 1), (4.5, s - 1), (w - 1, s - 1)]])
        wr.record("AAA", "Testland", "Africa", "Western Africa")
        wr.poly([[(4.5, s - 1), (4.5, n + 1), (e + 1, n + 1), (e + 1, s - 1), (4.5, s - 1)]])
        wr.record("EEE", "Europia", "Europe", "Western Europe")


def test_select_areas_and_cut(tmp_path):
    _write_areas(tmp_path / "areas")
    areas = gwa_global.select_areas(tmp_path / "areas.shp", ["Africa"])
    assert [a["code"] for a in areas] == ["AAA"]  # Europe excluded, no overseas part (north of 35 N)
    # fake global layer = the fake GWA country file, over a larger extent
    w, s, e, n = BBOX
    nx, ny = int(round((e - w + 1) / RES)), int(round((n - s + 1) / RES))
    lon = (w - 0.5) + RES * (np.arange(nx) + 0.5)
    ws = np.tile(9.0 - 4.0 * (lon - w) / (e - w), (ny, 1)).astype("float32")
    src = tmp_path / "global.tif"
    with rasterio.open(src, "w", driver="GTiff", width=nx, height=ny, count=1, dtype="float32", crs="EPSG:4326",
                       transform=from_origin(w - 0.5, n + 0.5, RES, RES), nodata=np.nan) as d:
        d.write(ws, 1)
    write_fake_population(tmp_path)
    out = tmp_path / "AAA.tif"
    r = gwa_global._extract_area(("AAA", areas[0]["polygons"], str(src), str(out), str(tmp_path / "pop.tif"),
                                  str(tmp_path / "land.tif")))
    assert r["n_pixels"] > 0
    with rasterio.open(out) as d, rasterio.open(src) as g:
        a = d.read(1)
        lo = d.transform.c + RES * (np.arange(d.width) + 0.5)
        la = d.transform.f - RES * (np.arange(d.height) + 0.5)
        win = rasterio.windows.from_bounds(*d.bounds, transform=g.transform).round_offsets().round_lengths()
        b = g.read(1, window=win)
        assert d.overviews(1) or min(a.shape) < 64
    ok = np.isfinite(a)
    assert np.array_equal(a[ok], b[ok])  # values are the global layer's, unchanged
    assert not ok[:, lo >= 4.5].any()  # outside the area polygon
    assert not ok[la > SEA_NORTH_OF + 0.01, :].any()  # sea (GHS-LAND) removed
    assert ok[(la > s) & (la < SEA_NORTH_OF - 0.05), :][:, (lo > 4.1) & (lo < 4.4)].all()


def test_dry_density_ignores_dewpoint():
    t = pd.date_range("2024-01-01", periods=48, freq="1h")
    raw = pd.DataFrame({"time": t, "u10": 4.0, "v10": 0.0, "u100": 6.0, "v100": 0.0, "t2m": 300.0, "d2m": 295.0, "sp": 100000.0})
    sh = physics.ShearConfig()
    moist = physics.convert_to_height(raw, 100, sh, physics.DensityConfig(method="era5_moist_hydrostatic"))
    dry = physics.convert_to_height(raw, 100, sh, physics.DensityConfig(method="era5_dry_hydrostatic"))
    dry_nod = physics.convert_to_height(raw.drop(columns="d2m"), 100, sh, physics.DensityConfig(method="era5_moist_hydrostatic"))
    assert dry.info["density_method"] == "era5_dry_hydrostatic"
    np.testing.assert_allclose(dry.rho, dry_nod.rho)
    assert (moist.rho < dry.rho).all()  # humid air is lighter
    assert np.allclose(dry.rho, 100000.0 / (physics.R_D * 300.0) * physics.density_ratio_with_height(300.0, 100.0))


def test_parallel_ingest_variables_and_import(cfg, tmp_path):
    store = Store(cfg.db_path)
    write_fake_gwa(store)
    screening.screen(store, ["TST"], {"height": 100, "min_ws": 7.0}, persist=True)
    pts = store.q("SELECT point_id FROM era5_points ORDER BY point_id")["point_id"].tolist()[:8]
    analysis.ingest_era5(store, cfg, pts)  # serial, all variables
    cfg2 = copy.deepcopy(cfg)
    cfg2.db_path = str(tmp_path / "db2")
    cfg2.era5.concurrency = 4
    cfg2.era5.variables = ["u10", "v10", "u100", "v100", "t2m", "sp"]
    s2 = Store(cfg2.db_path)
    write_fake_gwa(s2)
    screening.screen(s2, ["TST"], {"height": 100, "min_ws": 7.0}, persist=True)
    r = analysis.ingest_era5(s2, cfg2, pts)
    assert r["status"] == "done" and r["done_steps"] == r["steps"]
    for p in pts:
        a, b = read_raw_dir(store.root, p), read_raw_dir(s2.root, p)
        pd.testing.assert_frame_equal(a[["time", "u10", "v10", "u100", "v100", "t2m", "sp"]],
                                      b[["time", "u10", "v10", "u100", "v100", "t2m", "sp"]])
        assert b["d2m"].isna().all() and b["blh"].isna().all() and a["d2m"].notna().all()
    # analysis with the 6-variable config gives the same result for data stored with 8 variables
    cfg2.analysis.density.method = "era5_dry_hydrostatic"
    cfg_b = copy.deepcopy(cfg2)
    cfg_b.db_path = cfg.db_path
    aid_a = analysis.run_analysis(store, cfg_b, point_ids=pts[:3], workers=1)
    aid_b = analysis.run_analysis(s2, cfg2, point_ids=pts[:3], workers=1)
    q = "SELECT * EXCLUDE (computed_utc, dataset_id) FROM era5_stats WHERE analysis_id=? ORDER BY point_id, height_m, period"
    pd.testing.assert_frame_equal(store.q(q, [aid_a]), s2.q(q, [aid_b]))
    # import: a third database reuses the first one's files
    s2.close()
    store.close()
    s3 = Store(tmp_path / "db3")
    s3.upsert_df("era5_points", pd.DataFrame({"point_id": pts, "lat": 0.0, "lon": 0.0, "grid": "x", "created_utc": pd.Timestamp.now()}))
    res = analysis.import_point_years(s3, cfg.db_path, pts, cfg.era5.start, cfg.era5.end)
    assert res["point_years_imported"] == len(pts) * 2
    assert analysis.plan_era5(s3, pts, cfg.era5.start, cfg.era5.end) == []
    pd.testing.assert_frame_equal(read_raw_dir(s3.root, pts[0]), read_raw_dir(cfg.db_path, pts[0]))
    assert analysis.import_point_years(s3, cfg.db_path, pts, cfg.era5.start, cfg.era5.end)["point_years_imported"] == 0
    s3.close()


def test_aggregate_blocks():
    from windres.web.server import aggregate_blocks

    # four cells of one 0.5 deg block (ilat 568/569, ilon 736/737) + one cell of the next block
    df = pd.DataFrame({"lat": [52.0, 52.25, 52.0, 52.25, 52.5], "lon": [4.0, 4.0, 4.25, 4.25, 4.0],
                       "status": ["pass", "fail_era5", "excluded", "pass", "fails_gwa"],
                       "mean_speed_m_s": [7.0, 5.0, np.nan, 8.0, np.nan],
                       "population": [100.0, 50, 1, 100, 0], "land_area_km2": [500.0, 500, 500, 500, 500]})
    b = aggregate_blocks(df, 0.5).sort_values("lat").reset_index(drop=True)
    assert len(b) == 2
    first = b.iloc[0]
    assert first["status"] == "pass" and first["n_cells"] == 4 and first["n_pass"] == 2 and first["n_excluded"] == 1
    assert first["pass_share"] == pytest.approx(2 / 3)
    assert first["best_mean_speed_m_s"] == 8.0 and first["avg_mean_speed_m_s"] == pytest.approx(20 / 3)
    assert first["pop_density_per_km2"] == pytest.approx(251 / 2000)
    assert (first["lat"], first["lon"]) == (52.125, 4.125)  # block centre = centre of its 2x2 cells
    assert b.iloc[1]["status"] == "fails_gwa"
