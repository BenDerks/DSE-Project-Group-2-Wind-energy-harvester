"""ERA5 ingest (synthetic stand-in), storage, analysis and result tables on a fake GWA region (offline)."""
import copy
import json

import numpy as np
import pandas as pd
import pytest

from conftest import write_fake_gwa
from windres import analysis, results, screening, stats
from windres.config import AnalysisConfig, DensityConfig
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


def test_era5_guard(cfg):
    store = Store(cfg.db_path)
    cfg.era5.max_points_without_confirm = 1
    with pytest.raises(PermissionError):
        analysis.ingest_era5(store, cfg, ["e5_569_0736", "e5_569_0737"])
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


def test_utc_normalisation(store):
    t = pd.date_range("2022-01-01 01:00", periods=3, freq="1h", tz="Europe/Amsterdam")
    df = pd.DataFrame({"time": t, **{c: 1.0 for c in RAW_COLUMNS[1:]}})
    store.write_point_year("e5_569_0736", 2022, df, "X", "test", 3)
    assert read_raw_dir(store.root, "e5_569_0736")["time"].iloc[0] == pd.Timestamp("2022-01-01 00:00")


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


def test_analysis_id_changes_with_settings(cfg):
    a1 = cfg.analysis.analysis_id()
    cfg.analysis.low_wind_threshold_m_s = 3.0
    assert cfg.analysis.analysis_id() != a1
    cfg.analysis.low_wind_threshold_m_s = 4.0
    cfg.analysis.heights_m = [100]  # heights are row keys, not method settings
    assert cfg.analysis.analysis_id() == a1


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


@pytest.mark.parametrize("workers,expected", [(1, 1), (3, 3), (0, None)])
def test_worker_count(cfg, workers, expected):
    cfg.compute.workers = workers
    n = analysis.n_workers(cfg)
    assert n == expected if expected else n >= 1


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
    # analysis with the 6-variable config gives the same result for data stored with 8 variables
    cfg2.analysis.density.method = "era5_dry_hydrostatic"
    cfg_b = copy.deepcopy(cfg2)
    cfg_b.db_path = cfg.db_path
    aid_a = analysis.run_analysis(store, cfg_b, point_ids=pts[:3], workers=1)
    aid_b = analysis.run_analysis(s2, cfg2, point_ids=pts[:3], workers=1)
    q = "SELECT * EXCLUDE (computed_utc, dataset_id) FROM era5_stats WHERE analysis_id=? ORDER BY point_id, height_m, period"
    pd.testing.assert_frame_equal(store.q(q, [aid_a]), s2.q(q, [aid_b]))
    s2.close()
    store.close()


def _raw(speeds_100):
    t = pd.date_range("2024-01-01", periods=len(speeds_100), freq="1h")
    v = np.asarray(speeds_100, float)
    return pd.DataFrame({"time": t, "u10": 0.8 * v, "v10": 0.0, "u100": v, "v100": 0.0, "t2m": 288.0, "sp": 101325.0})


def test_cutin_point_spells():
    # 5 h at 7, 10 h at 3, 1 h at exactly 6 (counts as reached), 3 h at 2, 25 h at 8, 4 h at 1 (runs into the end)
    v = [7] * 5 + [3] * 10 + [6.0] + [2] * 3 + [8] * 25 + [1] * 4
    a = AnalysisConfig(density=DensityConfig(method="era5_dry_hydrostatic"))
    r = results.cutin_point(_raw(v), [100, 200], a, "2024-01-01", "2024-01-02", 6.0)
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
    r = results.cutin_point(_raw(v), [100], a, "2024-01-01", "2024-01-02", 6.0)
    assert r["h100_valid_hours"] == 47
    assert (r["h100_longest_below_h"], r["h100_second_longest_below_h"]) == (19, 10)
    assert r["h100_longest_below_censored"] is True  # starts right after the gap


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
