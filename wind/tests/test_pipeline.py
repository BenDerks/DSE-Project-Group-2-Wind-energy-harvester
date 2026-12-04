"""End-to-end on a fake GWA region + synthetic ERA5 stand-in: screening -> ERA5 -> analysis -> filter."""
import json

import numpy as np
import pandas as pd
import pytest

from conftest import BBOX, write_fake_gwa
from windres import analysis, screening
from windres.api import WindResourceDatabase
from windres.events import low_wind_events
from windres.sources import gwa
from windres.storage import RAW_COLUMNS, Store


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


def test_gwa_bulk_guard_before_network(store):
    with pytest.raises(PermissionError):
        gwa.ingest(store, ["AAA", "BBB", "CCC"], ["wind-speed", "power-density"], [10, 50, 100, 150, 200], max_without_confirm=10)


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
    raw = store.read_raw(pid)
    assert list(raw.columns) == RAW_COLUMNS
    assert len(raw) == 2 * 8760 + 0  # 2022 + 2023, no leap day
    db = WindResourceDatabase.from_store(store)
    ts = db.get_wind_timeseries(pid, 100)
    assert np.allclose(ts["speed_m_s"], np.hypot(raw["u100"], raw["v100"]), rtol=1e-6)


def test_utc_normalisation(store):
    t = pd.date_range("2022-01-01 01:00", periods=3, freq="1h", tz="Europe/Amsterdam")
    df = pd.DataFrame({"time": t, **{c: 1.0 for c in RAW_COLUMNS[1:]}})
    store.write_point_year("e5_569_0736", 2022, df, "X", "test", 3)
    assert store.read_raw("e5_569_0736")["time"].iloc[0] == pd.Timestamp("2022-01-01 00:00")


def test_stats_rows_complete_and_traceable(pipeline):
    store, cfg, cells, reps, info, aid = pipeline
    n_pts = len(store.q("SELECT point_id FROM era5_points"))
    st = store.q("SELECT * FROM era5_stats WHERE analysis_id=?", [aid])
    periods = {"full", "DJF", "MAM", "JJA", "SON", "deploy_worst"}
    assert set(st.period) == periods
    assert len(st) == n_pts * len(cfg.analysis.heights_m) * len(periods)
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


def test_filter_matches_manual(pipeline):
    store, cfg, *_, aid = pipeline
    db = WindResourceDatabase.from_store(store)
    allp = db.stats_table(aid, 200)
    thr_speed = float(allp.mean_speed_m_s.median())
    got = db.filter_locations(aid, 200, min_mean_speed_m_s=thr_speed, max_low_wind_event_hours=1e9, min_data_coverage=0.99)
    exp = allp[(allp.mean_speed_m_s >= thr_speed) & (allp.coverage >= 0.99)]
    assert set(got.point_id) == set(exp.point_id)
    with pytest.raises(TypeError):
        db.filter_locations(aid, 200, min_speed=3)


def test_on_demand_threshold_matches_direct(pipeline):
    store, cfg, *_, aid = pipeline
    db = WindResourceDatabase.from_store(store)
    res = db.filter_locations(aid, 200, low_wind_threshold_m_s=3.0, return_all=True)
    pid = res.iloc[0].point_id
    ts = db.get_wind_timeseries(pid, 200, aid)
    ev = low_wind_events(pd.to_datetime(ts.time).to_numpy(), ts.speed_m_s.to_numpy(), 3.0)
    assert res.iloc[0].max_low_event_h == ev.duration_h.max()
    assert res.iloc[0].frac_below_threshold == pytest.approx(np.mean(ts.speed_m_s < 3.0))
    # cached
    assert len(store.q("SELECT * FROM lowwind_cache WHERE threshold=3.0")) == len(res)


def test_polygon_filter(pipeline):
    store, cfg, *_, aid = pipeline
    db = WindResourceDatabase.from_store(store)
    poly = [[4.0, 52.0], [4.26, 52.0], [4.26, 52.5], [4.0, 52.5]]
    r = db.filter_locations(aid, 100, polygon=poly)
    assert len(r) > 0 and (r.era5_lon <= 4.26).all()


def test_power_curve_is_generator_only(pipeline):
    store, cfg, *_, aid = pipeline
    db = WindResourceDatabase.from_store(store)
    pid = store.q("SELECT point_id FROM era5_points LIMIT 1").iloc[0, 0]
    pc = pd.DataFrame({"speed_m_s": [0, 3, 12, 25, 25.01], "power_kw": [0, 0, 20, 20, 0]})
    m = db.power_curve_metrics(pid, 100, pc, aid, target_kw=20)
    assert 0 < m["capacity_factor"] < 1 and "generator-only" in m["note"]


def test_web_api_smoke(pipeline):
    from fastapi.testclient import TestClient

    from windres.web.server import create_app

    store, cfg, *_ = pipeline
    store.close()  # server opens its own connection
    c = TestClient(create_app(cfg))
    m = c.get("/api/meta").json()
    assert m["synthetic"] is True and m["analyses"]
    gj = c.get("/api/cells", params={"height": 200, "filters": json.dumps({"min_data_coverage": 0.99})}).json()
    sts = {f["properties"]["status"] for f in gj["features"]}
    assert sts <= {"pass", "fail_era5", "fails_gwa", "insufficient"} and "pass" in sts
    pid = next(f["properties"]["point_id"] for f in gj["features"] if f["properties"]["status"] == "pass")
    d = c.get(f"/api/location/{pid}", params={"height": 500}).json()
    assert any("EXTRAPOLATION" in w for w in d["warnings"]) and any("SYNTHETIC" in w for w in d["warnings"])
    assert c.get("/api/gwa/overlay.png", params={"iso3": "TST", "height": 100, "min_ws": 7}).status_code == 200
    assert c.get("/api/export.csv", params={"height": 100}).text.startswith("point_id")
