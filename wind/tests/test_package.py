"""Results package: cut-in statistics, basemap encoding and an end-to-end build (synthetic, offline)."""
import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from conftest import write_fake_gwa
from windres import analysis, package, screening
from windres.config import AnalysisConfig
from windres.physics import DensityConfig
from windres.storage import Store


def _raw(speeds_100):
    t = pd.date_range("2024-01-01", periods=len(speeds_100), freq="1h")
    v = np.asarray(speeds_100, float)
    return pd.DataFrame({"time": t, "u10": 0.8 * v, "v10": 0.0, "u100": v, "v100": 0.0, "t2m": 288.0, "sp": 101325.0})


def test_cutin_point_spells():
    # 5 h at 7, 10 h at 3, 1 h at exactly 6 (counts as reached), 3 h at 2, 25 h at 8, 4 h at 1 (runs into the end)
    v = [7] * 5 + [3] * 10 + [6.0] + [2] * 3 + [8] * 25 + [1] * 4
    a = AnalysisConfig(density=DensityConfig(method="era5_dry_hydrostatic"))
    r = package.cutin_point(_raw(v), [100, 200], a, "2024-01-01", "2024-01-02", 6.0)
    assert r["h100_valid_hours"] == 48 and r["h100_hours_ge_cutin"] == 31
    assert r["h100_share_ge_cutin_pct"] == pytest.approx(100 * 31 / 48)
    assert (r["h100_longest_below_h"], r["h100_second_longest_below_h"], r["h100_third_longest_below_h"]) == (10, 4, 3)
    assert r["h100_longest_below_start"] == "2024-01-01 05:00" and r["h100_longest_below_end"] == "2024-01-01 14:00"
    assert r["h100_longest_below_censored"] is False
    assert r["h100_n_spells_below"] == 3 and r["h100_n_spells_below_ge_24h"] == 0
    assert r["h100_mean_spell_below_h"] == pytest.approx(17 / 3)
    assert "h200_share_ge_cutin_pct" in r


def test_cutin_point_gap_splits_spell_and_censoring():
    v = [3.0] * 30 + [9.0] * 18
    v[10] = np.nan  # a missing hour splits the calm spell: 10 h (touches record start) + 19 h (touches the gap)
    a = AnalysisConfig(density=DensityConfig(method="era5_dry_hydrostatic"))
    r = package.cutin_point(_raw(v), [100], a, "2024-01-01", "2024-01-02", 6.0)
    assert r["h100_valid_hours"] == 47
    assert (r["h100_longest_below_h"], r["h100_second_longest_below_h"]) == (19, 10)
    assert r["h100_longest_below_censored"] is True  # starts right after the gap


def test_simplify_and_land_encoding():
    ring = np.array([[0, 0], *[[x / 10, 0] for x in range(1, 10)], [1, 0], [1, 1], [0, 1], [0, 0]], float)
    s = package._simplify(ring, 0.01)
    assert len(s) == 5 and s[0].tolist() == [0, 0] and s[-1].tolist() == [0, 0]
    enc = package.land_js([[np.round(s * 100).astype(int)]])
    e = enc["countries"][0][0]
    xy = np.cumsum(np.array(e).reshape(-1, 2), axis=0)
    assert np.array_equal(xy, np.round(s * 100).astype(int))


def test_build_package(cfg, tmp_path):
    store = Store(cfg.db_path)
    write_fake_gwa(store)
    screening.screen(store, ["TST"], {"height": 100, "min_ws": 7.0}, persist=True)
    pts = store.q("SELECT point_id FROM era5_points ORDER BY point_id")["point_id"].tolist()[:6]
    cfg.analysis.heights_m = [40, 100, 200, 300, 400]
    analysis.ingest_era5(store, cfg, pts)
    analysis.run_analysis(store, cfg, point_ids=pts, workers=1)
    out = tmp_path / "pkg"
    r = package.build(store, cfg, out, cutin=6.0, images=False)
    assert r["n_analysed"] == len(pts)
    res = pd.read_csv(next((out / "data").glob("wind_results_*.csv")))
    assert len(res) == len(pts)
    for c in ("h40_mean_speed_m_s", "h40_share_ge_cutin_pct", "h100_share_ge_cutin_pct", "h200_longest_below_h",
              "h400_mean_speed_m_s", "lat", "lon", "gwa_windy_land_share_pct"):
        assert res[c].notna().all(), c
    cells = pd.read_csv(next((out / "data").glob("screened_cells_*.csv")))
    assert (cells["status"] == "analysed").sum() == len(pts)
    js = (out / "map" / "data" / "cells.js").read_text(encoding="utf-8")
    d = json.loads(js[js.index("=") + 1:].rstrip().rstrip(";"))
    assert len(d["c"]) == len(pts) and len(d["ilat"]) == len(cells)
    assert d["st"][:len(pts)] == [0] * len(pts) and set(d["ci"]) == {"40", "100", "200"}
    assert (out / "map" / "index.html").exists() and (out / "map" / "lib" / "leaflet.js").exists()
    assert "6 m/s" in (out / "README.md").read_text(encoding="utf-8")
    with zipfile.ZipFile(r["zip"]) as z:
        assert f"{out.name}/map/index.html" in z.namelist()
    # one small map image
    cells_df, results = package.results_tables(store, r_aid(store), r_sid(store), package.cutin_table(store, cfg, r_aid(store)))
    meta = dict(year=2024, region="Test", gwa_threshold=7.0, min_pop_density=1.0, credits="test")
    img = package.render_map(cells_df, results, [], "longest", 100, package.metric_defs(6.0)["longest"], meta,
                             tmp_path / "m.png", px_per_deg=2, ss=1)
    assert img.size[0] > 720 and (tmp_path / "m.png").exists()
    store.close()


def r_aid(store):
    return package.latest_ids(store)[1]


def r_sid(store):
    return package.latest_ids(store)[0]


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


def test_scaled_screening_and_speed_filter(cfg, tmp_path):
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
    # results filter: cells below the ERA5 mean speed get their own status and leave the results table
    sid, _ = package.latest_ids(store)
    cut = package.cutin_table(store, cfg, aid, point_ids=pts, workers=1)
    thr = float(v[40.0].median())
    cells, res = package.results_tables(store, aid, sid, cut, min_speed=thr, speed_height=40)
    low = set(cells.loc[cells["status"] == "low_mean_speed", "cell_id"])
    assert low and low == set(v.index[v[40.0] < thr]) and not (set(res["point_id"]) & low)
    store.close()
