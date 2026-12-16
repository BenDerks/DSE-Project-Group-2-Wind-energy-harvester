# Subsystem tests: screening -> ERA5 ingest -> storage -> analysis -> result tables on the fake region (offline).
import copy
import json

import numpy as np
import pandas as pd
import pytest

from conftest import write_fake_gwa
from windres import analysis, results, screening, stats
from windres.storage import RAW_COLUMNS, Store, read_raw_dir

PERIODS = {"full", "DJF", "MAM", "JJA", "SON"}



@pytest.fixture
def pipeline(cfg):
    store = Store(cfg.db_path)
    write_fake_gwa(store)
    cells, reps, info = screening.screen(store, ["TST"], {"height": 100, "min_ws": 7.0}, persist=True)
    pts = store.q("SELECT point_id FROM era5_points")["point_id"].tolist()
    analysis.ingest_era5(store, cfg, pts)
    aid = analysis.run_analysis(store, cfg)
    yield store, cfg, cells, reps, info, aid
    store.close()



def test_resume_skips_completed_point_years(pipeline):
    store, cfg, *_ = pipeline
    r = analysis.ingest_era5(store, cfg, store.q("SELECT point_id FROM era5_points")["point_id"].tolist())
    assert r["steps"] == 0
    pid = store.q("SELECT point_id FROM era5_points LIMIT 1").iloc[0, 0]
    store.execute("DELETE FROM era5_point_years WHERE point_id=? AND year=2023", [pid])
    assert analysis.plan_era5(store, [pid], cfg.era5.start, cfg.era5.end) == [(pid, 2023)]
    r = analysis.ingest_era5(store, cfg, [pid])
    assert r["steps"] == 1 and analysis.plan_era5(store, [pid], cfg.era5.start, cfg.era5.end) == []



def test_raw_storage_is_untransformed(pipeline):
    store, cfg, *_ = pipeline
    pid = store.q("SELECT point_id FROM era5_points LIMIT 1").iloc[0, 0]
    raw = read_raw_dir(store.root, pid)
    assert list(raw.columns) == RAW_COLUMNS
    assert len(raw) == 2 * 8760 + 0  # 2022 + 2023, no leap day
    v = stats.convert_to_height(raw, 100, cfg.analysis.shear, cfg.analysis.density).speed
    assert np.allclose(v, np.hypot(raw["u100"], raw["v100"]), rtol=1e-6)



def test_stats_rows_complete_and_traceable(pipeline):
    store, cfg, cells, reps, info, aid = pipeline
    n_pts = len(store.q("SELECT point_id FROM era5_points"))
    st = store.q("SELECT * FROM era5_stats WHERE analysis_id=?", [aid])
    assert set(st.period) == PERIODS
    assert len(st) == n_pts * len(cfg.analysis.heights_m) * len(PERIODS)
    assert (st.dataset_id == "SYNTHETIC_ERA5_STANDIN").all()
    full100 = st[(st.period == "full") & (st.height_m == 100)]
    assert (full100.coverage == 1.0).all()
    assert (st[st.height_m > 100].extrapolated).all() and not st[st.height_m <= 100].extrapolated.any()
    s = json.loads(full100.iloc[0].stats_json)
    assert s["mean_pd_w_m2"] > s["cube_of_mean_pd_w_m2"]  # Jensen: mean(V^3) > mean(V)^3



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
    assert len(serial) == len(pts) * len(cfg.analysis.heights_m) * len(PERIODS)
    store.close()



def test_parallel_ingest_variables(cfg, tmp_path):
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
    # 6-variable config gives the same statistics
    cfg2.analysis.density.method = "era5_dry_hydrostatic"
    cfg_b = copy.deepcopy(cfg2)
    cfg_b.db_path = cfg.db_path
    aid_a = analysis.run_analysis(store, cfg_b, point_ids=pts[:3], workers=1)
    aid_b = analysis.run_analysis(s2, cfg2, point_ids=pts[:3], workers=1)
    q = "SELECT * EXCLUDE (computed_utc, dataset_id) FROM era5_stats WHERE analysis_id=? ORDER BY point_id, height_m, period"
    pd.testing.assert_frame_equal(store.q(q, [aid_a]), s2.q(q, [aid_b]))
    s2.close()
    store.close()



def test_results_tables(cfg):
    store = Store(cfg.db_path)
    write_fake_gwa(store)
    sid = screening.screen(store, ["TST"], {"height": 100, "min_ws": 7.0}, persist=True)[2]["screening_id"]
    pts = store.q("SELECT point_id FROM era5_points ORDER BY point_id")["point_id"].tolist()[:6]
    cfg.analysis.heights_m = [40, 100, 200, 300, 400]
    analysis.ingest_era5(store, cfg, pts)
    aid = analysis.run_analysis(store, cfg, point_ids=pts, workers=1)
    cells, res = results.results_tables(store, aid, sid, results.cutin_table(store, cfg, aid))
    assert len(res) == len(pts) and (cells["status"] == "analysed").sum() == len(pts)
    for c in ("h40_mean_speed_m_s", "h40_share_ge_cutin_pct", "h100_share_ge_cutin_pct", "h200_longest_below_h",
              "h400_mean_speed_m_s", "lat", "lon", "gwa_windy_land_share_pct"):
        assert res[c].notna().all(), c
    store.close()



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
    # uniform factor = threshold / factor
    flat = np.full_like(grid, 0.9)
    scaled, _, _ = screening.screen(store, ["TST"], {**crit, "scale_to": 40}, ws_scale=flat)
    ref, _, _ = screening.screen(store, ["TST"], {"height": 100, "min_ws": 7.0 / 0.9})
    a = scaled.set_index("cell_id")["n_pass"].sort_index()
    b = ref.set_index("cell_id")["n_pass"].sort_index()
    assert (a - b).abs().max() <= 2  # float rounding at the threshold only
    # grid ignored without scale_to
    assert screening.screen(store, ["TST"], crit, ws_scale=flat)[0]["n_pass"].sum() == base["n_pass"].sum()
    store.close()
