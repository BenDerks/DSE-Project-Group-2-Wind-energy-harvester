"""GWA cut per area, screening, population/land filter and scaled screening (synthetic, offline)."""
import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin

from conftest import BBOX, EMPTY_WEST_OF, RES, SEA_NORTH_OF, register_fake, write_fake_gwa, write_fake_population
from windres import analysis, gwa, screening
from windres.storage import Store

POP = {"land_only": True, "min_density": 5.0, "pop_raster": "pop.tif", "land_raster": "land.tif"}


def test_screening_cells_and_dedupe(store):
    write_fake_gwa(store)
    cells, reps, info = screening.screen(store, ["TST"], {"height": 100, "min_ws": 7.0}, persist=True)
    w, s, e, n = BBOX
    # ws >= 7 for lon <= 4.5E -> candidate cells only in the western half
    cand = cells[cells.n_pass > 0]
    assert len(cand) > 0 and (cand.lon <= 4.5 + 0.125).all()
    assert (cells[cells.lon > 4.75].n_pass == 0).all()
    # each candidate cell -> exactly one ERA5 point; many GWA pixels share it
    assert store.q("SELECT COUNT(*) n FROM era5_points")["n"][0] == len(cand)
    assert reps["cell_id"].is_unique
    assert (cand.n_pass > 1).all()
    # nodata pixels are not counted as failing pixels
    assert cells.n_gwa_pixels.sum() == int(((e - w) / 0.0025) * ((n - s) / 0.0025)) - 25


def test_screening_and_or_logic(store):
    write_fake_gwa(store)
    a = screening.screen(store, ["TST"], {"height": 100, "min_ws": 7.0, "max_ws": 6.0, "logic": "and"})[2]
    o = screening.screen(store, ["TST"], {"height": 100, "min_ws": 7.0, "max_ws": 6.0, "logic": "or"})[2]
    assert a["n_candidate_cells"] == 0 and o["n_candidate_cells"] > 0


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
    """Copy the fake TST layers into a new area that keeps only pixels west/east of a longitude."""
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
        register_fake(store, iso3, layer, dst)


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
    areas = gwa.select_areas(tmp_path / "areas.shp", ["Africa"])
    assert [a["code"] for a in areas] == ["AAA"]  # Europe excluded, no overseas part (north of 35 N)
    # fake global layer = the fake GWA file, over a larger extent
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
    r = gwa._extract_area(("AAA", areas[0]["polygons"], str(src), str(out), str(tmp_path / "pop.tif"),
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


def test_min_share_excludes_small_windy_cells(store):
    write_fake_gwa(store)
    base, _, _ = screening.screen(store, ["TST"], {"height": 100, "min_ws": 7.0})
    f = base["pass_fraction"]
    thr = float(f[f > 0].median())
    cut, _, info = screening.screen(store, ["TST"], {"height": 100, "min_ws": 7.0, "min_share": thr})
    small = cut["excluded"] == "small_windy_area"
    assert small.any() and (cut.loc[small, "pass_fraction"] < thr).all()
    kept = (cut["n_pass"] > 0) & cut["excluded"].isna()
    assert (cut.loc[kept, "pass_fraction"] >= thr).all() and info["n_candidate_cells"] == int(kept.sum())
    # without the key the screening id is the same as before the option existed
    a = screening.screening_id("r", ["TST"], screening.normalise_criteria({"min_ws": 7}), None)
    b = screening.screening_id("r", ["TST"], screening.normalise_criteria({"min_ws": 7, "min_share": None}), None)
    assert a == b


def test_scaled_screening(cfg):
    store = Store(cfg.db_path)
    write_fake_gwa(store)
    crit = {"height": 100, "min_ws": 7.0}
    base, _, _ = screening.screen(store, ["TST"], crit, persist=True)
    pts = store.q("SELECT point_id FROM era5_points ORDER BY point_id")["point_id"].tolist()[:6]
    cfg.analysis.heights_m = [40, 100, 200, 300, 400]
    analysis.ingest_era5(store, cfg, pts)
    aid = analysis.run_analysis(store, cfg, point_ids=pts, workers=1)
    grid = screening.scale_grid(store, aid, 100, 40)
    st = store.q("SELECT point_id, height_m, mean_speed_m_s FROM era5_stats WHERE analysis_id=? AND period='full'", [aid])
    v = st.pivot(index="point_id", columns="height_m", values="mean_speed_m_s")
    i, j = (int(x) for x in pts[0].split("_")[1:])
    assert grid[i, j] == pytest.approx(v.loc[pts[0], 40.0] / v.loc[pts[0], 100.0], rel=1e-6)
    assert grid[0, 0] == pytest.approx((40 / 100) ** (1 / 7), rel=1e-6)  # no ERA5 data: power law
    # a uniform factor equals screening the unscaled layer with threshold / factor
    flat = np.full_like(grid, 0.9)
    scaled, _, _ = screening.screen(store, ["TST"], {**crit, "scale_to": 40}, ws_scale=flat)
    ref, _, _ = screening.screen(store, ["TST"], {"height": 100, "min_ws": 7.0 / 0.9})
    a = scaled.set_index("cell_id")["n_pass"].sort_index()
    b = ref.set_index("cell_id")["n_pass"].sort_index()
    assert (a - b).abs().max() <= 2  # float rounding at the threshold only
    # without scale_to in the criteria the grid is ignored
    assert screening.screen(store, ["TST"], crit, ws_scale=flat)[0]["n_pass"].sum() == base["n_pass"].sum()
    store.close()
