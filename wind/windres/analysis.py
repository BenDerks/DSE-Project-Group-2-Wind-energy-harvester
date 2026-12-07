"""ERA5 ingestion and per-point statistics.

Ingestion skips (point, year) pairs already stored as ok/partial, so re-running continues an interrupted run.
Statistics are computed from the hourly series converted to each height (not by scaling means). Every row is keyed by
(analysis_id, point_id, height_m, period) with period 'full' or a season (DJF, MAM, JJA, SON); analysis_id hashes all
method settings (config.AnalysisConfig.settings_dict), so results of different methods are never mixed.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import asdict

import numpy as np
import pandas as pd

from . import era5
from .config import AnalysisConfig, AppConfig, __version__, era5_point_from_id
from .stats import (convert_to_height, fit_weibull_mle, low_wind_events, power_density, rolling_worst,
                    summarise_events, weibull_diagnostics)
from .storage import Store, read_raw_dir, to_json, utcnow

SEASONS = {"DJF": (12, 1, 2), "MAM": (3, 4, 5), "JJA": (6, 7, 8), "SON": (9, 10, 11)}
NAN = float("nan")


def years_in_range(start, end):
    return list(range(pd.Timestamp(start).year, pd.Timestamp(end).year + 1))


def expected_hours(year, start, end):
    a = max(pd.Timestamp(start), pd.Timestamp(f"{year}-01-01"))
    b = min(pd.Timestamp(end) + pd.Timedelta(hours=23), pd.Timestamp(f"{year}-12-31 23:00"))
    return max(0, int((b - a) / pd.Timedelta(hours=1)) + 1)


def plan_era5(store: Store, point_ids, start, end):
    """(point_id, year) pairs still to fetch."""
    done = store.q("SELECT point_id, year FROM era5_point_years WHERE status IN ('ok','partial')")
    done_set = set(zip(done["point_id"], done["year"]))
    return [(p, y) for p in point_ids for y in years_in_range(start, end) if (p, y) not in done_set]


def group_points(point_ids, block_deg=2.0):
    groups = {}
    for p in point_ids:
        _, _, lat, lon = era5_point_from_id(p)
        key = (math.floor(lat / block_deg), math.floor(lon / block_deg))
        groups.setdefault(key, []).append(p)
    return list(groups.values())


def ingest_era5(store: Store, cfg: AppConfig, point_ids, progress=None, confirm=False):
    e = cfg.era5
    todo = plan_era5(store, point_ids, e.start, e.end)
    pts_todo = sorted({p for p, _ in todo})
    if len(pts_todo) > e.max_points_without_confirm and not confirm:
        raise PermissionError(f"{len(pts_todo)} ERA5 points to fetch (> {e.max_points_without_confirm}); "
                              "confirm required (--confirm)")
    meta = era5.dataset_meta(e.backend)
    store.register_dataset(**meta)
    if e.backend == "synthetic":
        backend = era5.SyntheticBackend(target_mean_100m=_gwa_targets(store, pts_todo))
    elif e.backend == "arco":
        backend = era5.ArcoBackend(variables=list(e.variables))
    else:
        raise ValueError(f"unknown ERA5 backend {e.backend!r}")
    keep = ["time", *[v for v in era5.VAR_CANDIDATES if v in set(e.variables)]]
    jobs = []  # (year, start, end, points) per 2-degree block; a block covers whole ARCO chunks
    todo_by_year = {}
    for p, y in todo:
        todo_by_year.setdefault(y, []).append(p)
    for y, pts in sorted(todo_by_year.items()):
        ys = max(pd.Timestamp(e.start), pd.Timestamp(f"{y}-01-01"))
        ye = min(pd.Timestamp(e.end), pd.Timestamp(f"{y}-12-31"))
        jobs.extend((y, ys, ye, grp) for grp in group_points(pts))
    steps = len(jobs)

    def fetch(job):
        y, ys, ye, grp = job
        return era5.with_retries(lambda: backend.fetch(grp, ys, ye), max_retries=e.max_retries)

    def store_result(job, res, exc):
        # called in this thread only: DuckDB and the Parquet tree have a single writer
        y, _, _, grp = job
        if exc is None:
            try:
                for pid in grp:
                    df = res[pid]
                    df = df[[c for c in keep if c in df.columns]]
                    store.write_point_year(pid, y, df, meta["dataset_id"], backend.name, expected_hours(y, e.start, e.end))
                return
            except Exception as exc2:  # noqa: BLE001
                exc = exc2
        for pid in grp:
            store.mark_point_year(pid, y, "failed", f"{type(exc).__name__}: {exc}", backend.name, meta["dataset_id"])

    n_par = max(1, int(e.concurrency or 1))
    k = 0
    if n_par == 1:
        for job in jobs:
            try:
                res, exc = fetch(job), None
            except Exception as ex:  # noqa: BLE001
                res, exc = None, ex
            store_result(job, res, exc)
            k += 1
            if progress:
                progress(k / max(steps, 1), f"ERA5 {job[0]}: {k}/{steps} blocks")
        return {"status": "done", "done_steps": k, "steps": steps}

    from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

    with ThreadPoolExecutor(max_workers=n_par) as ex:
        it = iter(jobs)
        pending = {}
        while True:
            while len(pending) < 2 * n_par:
                job = next(it, None)
                if job is None:
                    break
                pending[ex.submit(fetch, job)] = job
            if not pending:
                break
            fin, _ = wait(pending, return_when=FIRST_COMPLETED)
            for f in fin:
                job = pending.pop(f)
                try:
                    res, err = f.result(), None
                except Exception as exc:  # noqa: BLE001
                    res, err = None, exc
                store_result(job, res, err)
                k += 1
            if progress:
                progress(k / max(steps, 1), f"ERA5 {jobs[min(k, steps) - 1][0]}: {k}/{steps} blocks ({n_par} parallel)")
    return {"status": "done", "done_steps": k, "steps": steps}


def _gwa_targets(store, pts):
    """Synthetic backend only: target 100 m mean = 0.9 x the GWA 100 m mean of the cell (8 m/s without GWA value)."""
    df = store.q("""SELECT l.point_id, AVG(v.value) AS ws FROM location_era5_link l JOIN gwa_point_values v USING(location_id)
                    WHERE v.layer='wind-speed' AND v.height_m=100 GROUP BY l.point_id""")
    d = dict(zip(df["point_id"], df["ws"]))
    return {p: float(d.get(p, 8.0)) * 0.9 for p in pts}


def period_mask(times: pd.DatetimeIndex, period: str) -> np.ndarray:
    if period == "full":
        return np.ones(len(times), bool)
    if period in SEASONS:
        return np.isin(times.month, SEASONS[period])
    raise ValueError(period)


def basic_stats(times, v, rho, n_expected, a: AnalysisConfig) -> dict:
    """Mean speed and power density, percentiles, Weibull fit and low-wind events of one hourly series."""
    thr = a.low_wind_threshold_m_s
    v = np.asarray(v, float)
    fin = np.isfinite(v)
    vv = v[fin]
    pdi = power_density(rho, v)
    out = {"n_valid": int(fin.sum()), "n_expected": int(n_expected),
           "coverage": float(fin.sum() / n_expected) if n_expected else NAN}
    if vv.size == 0:
        return out
    out.update(
        mean_speed_m_s=float(vv.mean()),
        mean_pd_w_m2=float(np.nanmean(pdi[fin])),
        cube_of_mean_pd_w_m2=float(0.5 * np.nanmean(np.asarray(rho, float)[fin]) * vv.mean() ** 3),  # for comparison only
        mean_rho_kg_m3=float(np.nanmean(np.asarray(rho, float)[fin])),
        std_speed_m_s=float(vv.std()),
        max_hourly_speed_m_s=float(vv.max()),
        frac_above_high_threshold=float(np.mean(vv >= a.high_wind_threshold_m_s)),
        high_threshold_m_s=a.high_wind_threshold_m_s,
        **{f"p{q:02d}_speed": float(np.percentile(vv, q)) for q in (1, 5, 10, 25, 50, 75, 90, 95, 99)},
    )
    fit = fit_weibull_mle(vv, a.calm_threshold_m_s)
    out.update(fit)
    out.update(weibull_diagnostics(vv, fit["weibull_A"], fit["weibull_k"], a.calm_threshold_m_s))
    ev = low_wind_events(times, v, thr)
    out.update(summarise_events(ev, v, thr))
    return out


def analyse_point(raw: pd.DataFrame, heights, a: AnalysisConfig, start, end):
    """(stats_rows, monthly_rows) of one point; pure function (no I/O). Missing hours become NaN rows."""
    raw = raw.copy()
    raw["time"] = pd.to_datetime(raw["time"])
    full_index = pd.date_range(pd.Timestamp(start), pd.Timestamp(end) + pd.Timedelta(hours=23), freq="1h")
    raw = raw.set_index("time").reindex(full_index).rename_axis("time").reset_index()
    times = pd.DatetimeIndex(raw["time"])
    stats_rows, monthly_rows = [], []
    for h in heights:
        hr = convert_to_height(raw, h, a.shear, a.density)
        v, rho = hr.speed, hr.rho
        common = dict(hr.info)
        for per in ["full", *SEASONS]:
            m = period_mask(times, per)
            st = basic_stats(times[m], v[m], rho[m], int(m.sum()), a) if per == "full" else _season_stats(times, v, rho, m, a)
            st.update(common)
            if per == "full":
                pdi = power_density(rho, v)
                st.update(rolling_worst(times, v, pdi, a.low_wind_threshold_m_s, a.rolling_window_days))
                ann = pd.Series(v, index=times).groupby(times.year).agg(["mean", "count"])
                ann = ann[ann["count"] >= 0.9 * 8760]
                st["n_complete_years"] = int(len(ann))
                st["interannual_cv_speed"] = float(ann["mean"].std(ddof=1) / ann["mean"].mean()) if len(ann) >= 2 else NAN
            stats_rows.append((h, per, st))
        mdf = pd.DataFrame({"v": v, "p": power_density(rho, v)}, index=times)
        g = mdf.groupby([times.year, times.month])
        agg = g.agg(mean_speed_m_s=("v", "mean"), mean_pd_w_m2=("p", "mean"), n=("v", "count"), N=("v", "size"))
        for (yy, mm), r in agg.iterrows():
            monthly_rows.append(dict(height_m=float(h), year=int(yy), month=int(mm), mean_speed_m_s=float(r.mean_speed_m_s),
                                     mean_pd_w_m2=float(r.mean_pd_w_m2), coverage=float(r.n / r.N)))
    return stats_rows, monthly_rows


def _season_stats(times, v, rho, m, a):
    """Season statistics: hours outside the season are set to NaN (not removed), so season edges censor events."""
    vm = np.where(m, v, np.nan)
    return basic_stats(times, vm, rho, int(m.sum()), a)


def _analyse_task(args):
    """Worker entry point (top level so it can be pickled): read one point's files and analyse it."""
    root, pid, heights, a_eff, start, end, variables = args
    raw = read_raw_dir(root, pid, start, end)
    if len(raw) == 0:
        return pid, None, None
    if variables is not None:
        raw = raw[[c for c in raw.columns if c == "time" or c in variables]]
    rows, monthly = analyse_point(raw, heights, a_eff, start, end)
    return pid, rows, monthly


def _records(aid, pid, ds_ids, rows):
    now = utcnow()
    return [dict(analysis_id=aid, point_id=pid, height_m=float(h), period=per, dataset_id=ds_ids,
                 stats_json=to_json(st), mean_speed_m_s=st.get("mean_speed_m_s", NAN), mean_pd_w_m2=st.get("mean_pd_w_m2", NAN),
                 weibull_A=st.get("weibull_A", NAN), weibull_k=st.get("weibull_k", NAN), coverage=st.get("coverage", NAN),
                 n_valid=st.get("n_valid", 0), frac_below_threshold=st.get("frac_below_threshold", NAN),
                 max_low_event_h=st.get("max_low_event_h", NAN), p10_speed=st.get("p10_speed", NAN),
                 p50_speed=st.get("p50_speed", NAN), extrapolated=bool(st.get("extrapolated", False)),
                 height_method=st.get("height_method", ""), computed_utc=now)
            for h, per, st in rows]


def n_workers(cfg: AppConfig) -> int:
    w = int(getattr(getattr(cfg, "compute", None), "workers", 1) or 0)
    return max(1, min(61, os.cpu_count() or 1)) if w <= 0 else min(w, 61)  # 61 = Windows process-pool limit


def effective_analysis(cfg: AppConfig):
    """(analysis settings with the period filled in from [era5] when [analysis] has none, start, end)."""
    a = cfg.analysis
    start, end = a.start or cfg.era5.start, a.end or cfg.era5.end
    return AnalysisConfig(**{**asdict(a), "start": start, "end": end, "shear": a.shear, "density": a.density}), start, end


def run_analysis(store: Store, cfg: AppConfig, point_ids=None, progress=None, workers: int | None = None):
    """Analyse every ingested point (or point_ids). With more than one worker, points are analysed in separate
    processes (they read Parquet files only) and this process does all DuckDB writes."""
    a = cfg.analysis
    a_eff, start, end = effective_analysis(cfg)
    aid = a_eff.analysis_id()
    store.upsert_df("analyses", pd.DataFrame([dict(analysis_id=aid, label=a.label,
                    settings_json=json.dumps(a_eff.settings_dict(), default=str), software_version=__version__,
                    created_utc=utcnow())]))
    if point_ids is None:
        point_ids = store.q("SELECT DISTINCT point_id FROM era5_point_years WHERE status IN ('ok','partial')")["point_id"].tolist()
    dsq = store.q("SELECT DISTINCT point_id, dataset_id FROM era5_point_years WHERE status IN ('ok','partial')")
    ds_map = {p: ",".join(sorted(g["dataset_id"])) for p, g in dsq.groupby("point_id")}
    workers = n_workers(cfg) if workers is None else max(1, int(workers))
    buf_stats, buf_monthly, buf_pids = [], [], []

    def flush():
        if buf_stats:
            store.upsert_df("era5_stats", pd.DataFrame(buf_stats))
        if buf_monthly:
            store.upsert_df("era5_monthly", pd.concat(buf_monthly, ignore_index=True))
        buf_stats.clear()
        buf_monthly.clear()
        buf_pids.clear()

    def collect(pid, rows, monthly):
        if rows is None:
            return
        buf_stats.extend(_records(aid, pid, ds_map.get(pid, ""), rows))
        if monthly:
            mdf = pd.DataFrame(monthly)
            mdf.insert(0, "point_id", pid)
            mdf.insert(0, "analysis_id", aid)
            buf_monthly.append(mdf)
        buf_pids.append(pid)
        if len(buf_pids) >= 200:
            flush()

    variables = tuple(cfg.era5.variables) if cfg.era5.variables else None
    tasks = ((str(store.root), pid, list(a.heights_m), a_eff, start, end, variables) for pid in point_ids)
    n, done = len(point_ids), 0
    if workers <= 1 or n <= 1:
        for t in tasks:
            collect(*_analyse_task(t))
            done += 1
            if progress:
                progress(done / max(n, 1), f"analysed {done}/{n} points")
    else:
        from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

        with ProcessPoolExecutor(max_workers=workers) as ex:
            pending = set()
            it = iter(tasks)
            exhausted = False
            while True:
                while not exhausted and len(pending) < 4 * workers:
                    t = next(it, None)
                    if t is None:
                        exhausted = True
                        break
                    pending.add(ex.submit(_analyse_task, t))
                if not pending:
                    break
                fin, pending = wait(pending, return_when=FIRST_COMPLETED)
                for f in fin:
                    collect(*f.result())
                    done += 1
                if progress:
                    progress(done / max(n, 1), f"analysed {done}/{n} points ({workers} processes)")
    flush()
    return aid
