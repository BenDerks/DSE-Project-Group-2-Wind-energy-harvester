"""Stage 2/3: ERA5 ingestion orchestration and derived statistics.

Every derived row is keyed by (analysis_id, point_id, height_m, period). `analysis_id` hashes all
method settings (config.AnalysisConfig.settings_dict) so incompatible results are never mixed.
Statistics are computed from the TRANSFORMED hourly series at each height (not by scaling means).
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from . import events, physics, weibull
from .config import AnalysisConfig, AppConfig
from .grid import era5_point_from_id
from .sources import era5 as era5src
from .storage import Store, read_raw_dir, to_json, utcnow

SEASONS = {"DJF": (12, 1, 2), "MAM": (3, 4, 5), "JJA": (6, 7, 8), "SON": (9, 10, 11)}
NAN = float("nan")


# ---------------------------------------------------------------- ingestion
def years_in_range(start, end):
    return list(range(pd.Timestamp(start).year, pd.Timestamp(end).year + 1))


def expected_hours(year, start, end):
    a = max(pd.Timestamp(start), pd.Timestamp(f"{year}-01-01"))
    b = min(pd.Timestamp(end) + pd.Timedelta(hours=23), pd.Timestamp(f"{year}-12-31 23:00"))
    return max(0, int((b - a) / pd.Timedelta(hours=1)) + 1)


def plan_era5(store: Store, point_ids, start, end):
    """Return list of (point_id, year) still to fetch (resume support)."""
    done = store.q("SELECT point_id, year FROM era5_point_years WHERE status IN ('ok','partial')")
    done_set = set(zip(done["point_id"], done["year"]))
    return [(p, y) for p in point_ids for y in years_in_range(start, end) if (p, y) not in done_set]


def estimate_era5(n_points: int, start, end, n_vars: int = 8) -> dict:
    hours = int((pd.Timestamp(end) - pd.Timestamp(start)) / pd.Timedelta(hours=1)) + 24
    raw_bytes = n_points * hours * n_vars * 4
    return {
        "n_points": n_points, "hours_per_point": hours, "n_variables": n_vars,
        "uncompressed_mb": raw_bytes / 1e6,
        # zstd float32: smooth real fields compress well, noise-like fields hardly at all, plus per-file overhead.
        # Range is an ESTIMATE; the demo (synthetic, 5 y x 262 points) measured ~1.12x uncompressed.
        "local_disk_mb_estimate_range": [raw_bytes * 0.5 / 1e6, raw_bytes * 1.2 / 1e6],
        "transfer_note": "ARCO geo-chunked: transfer >= uncompressed size; neighbouring points share chunks so "
                         "per-point cost falls for clustered candidates. Not measured until run.",
    }


def group_points(point_ids, block_deg=2.0):
    groups = {}
    for p in point_ids:
        _, _, lat, lon = era5_point_from_id(p)
        key = (math.floor(lat / block_deg), math.floor(lon / block_deg))
        groups.setdefault(key, []).append(p)
    return list(groups.values())


def ingest_era5(store: Store, cfg: AppConfig, point_ids, backend=None, progress=None, cancel=None, confirm=False):
    e = cfg.era5
    todo = plan_era5(store, point_ids, e.start, e.end)
    pts_todo = sorted({p for p, _ in todo})
    if len(pts_todo) > e.max_points_without_confirm and not confirm:
        raise PermissionError(f"{len(pts_todo)} ERA5 points to fetch (> {e.max_points_without_confirm}); confirm required. "
                              f"Estimate: {estimate_era5(len(pts_todo), e.start, e.end)}")
    meta = era5src.dataset_meta(e.backend)
    store.register_dataset(**meta)
    if backend is None:
        if e.backend == "synthetic":
            tgt = _gwa_targets(store, pts_todo)
            backend = era5src.SyntheticBackend(target_mean_100m=tgt)
        elif e.backend == "arco":
            backend = era5src.make_backend(e.backend, variables=list(e.variables))
        else:
            backend = era5src.make_backend(e.backend)
    keep = ["time", *[v for v in era5src.VAR_CANDIDATES if v in set(e.variables)]]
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
        return era5src.with_retries(lambda: backend.fetch(grp, ys, ye), max_retries=e.max_retries)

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
            if cancel and cancel():
                return {"status": "cancelled", "done_steps": k, "steps": steps}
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
        cancelled = False
        while True:
            while not cancelled and len(pending) < 2 * n_par:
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
            if cancel and cancel() and not cancelled:
                cancelled = True
                for f in pending:
                    f.cancel()
    return {"status": "cancelled" if cancelled else "done", "done_steps": k, "steps": steps}


def import_point_years(store: Store, src_root, point_ids, start, end) -> dict:
    """Reuse ERA5 point-years already stored in another windres database (e.g. a regional run).
    Parquet files are hard-linked (no extra disk; copied if linking is impossible) and their catalogue
    rows and dataset records are copied. The source database must not be open in another process."""
    import shutil

    import duckdb

    src_root = Path(src_root)
    con = duckdb.connect(str(src_root / "catalog.duckdb"), read_only=True)
    try:
        rows = con.execute("SELECT * FROM era5_point_years WHERE status IN ('ok','partial')").df()
        ds = con.execute("SELECT * FROM datasets").df()
    finally:
        con.close()
    years = set(years_in_range(start, end))
    want = set(point_ids)
    rows = rows[rows["point_id"].isin(want) & rows["year"].isin(years)]
    done = store.q("SELECT point_id, year FROM era5_point_years WHERE status IN ('ok','partial')")
    rows = rows[~pd.MultiIndex.from_frame(rows[["point_id", "year"]]).isin(pd.MultiIndex.from_frame(done[["point_id", "year"]]))]
    linked = copied = 0
    for r in rows.itertuples():
        src, dst = src_root / r.path, store.root / r.path
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            dst.unlink()
        try:
            os.link(src, dst)
            linked += 1
        except OSError:
            shutil.copy2(src, dst)
            copied += 1
    if len(rows):
        store.upsert_df("datasets", ds[ds["dataset_id"].isin(rows["dataset_id"].unique())])
        store.upsert_df("era5_point_years", rows.assign(message="imported from " + str(src_root)))
    return {"point_years_imported": int(len(rows)), "hard_linked": linked, "copied": copied}


def _gwa_targets(store, pts):
    """Synthetic backend only: scale synthetic means to the GWA 100 m mean of the cell (demo realism)."""
    df = store.q("""SELECT l.point_id, AVG(v.value) AS ws FROM location_era5_link l JOIN gwa_point_values v USING(location_id)
                    WHERE v.layer='wind-speed' AND v.height_m=100 GROUP BY l.point_id""")
    d = dict(zip(df["point_id"], df["ws"]))
    return {p: float(d.get(p, 8.0)) * 0.9 for p in pts}


# ---------------------------------------------------------------- statistics
def period_mask(times: pd.DatetimeIndex, period: str) -> np.ndarray:
    if period == "full":
        return np.ones(len(times), bool)
    if period in SEASONS:
        return np.isin(times.month, SEASONS[period])
    if period.startswith("M") and period[1:].isdigit():
        return times.month == int(period[1:])
    raise ValueError(period)


def basic_stats(times, v, rho, n_expected, a: AnalysisConfig, threshold=None) -> dict:
    thr = a.low_wind_threshold_m_s if threshold is None else threshold
    v = np.asarray(v, float)
    fin = np.isfinite(v)
    vv = v[fin]
    pdi = physics.power_density(rho, v)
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
    fit = weibull.fit_weibull_mle(vv, a.calm_threshold_m_s)
    out.update(fit)
    out.update(weibull.weibull_diagnostics(vv, fit["weibull_A"], fit["weibull_k"], a.calm_threshold_m_s))
    ev = events.low_wind_events(times, v, thr)
    out.update(events.summarise_events(ev, v, thr))
    return out


def deployment_occurrences(times: pd.DatetimeIndex, start_mmdd: str, months: int):
    mm, dd = (int(x) for x in start_mmdd.split("-"))
    occ = []
    for y in range(times.min().year - 1, times.max().year + 1):
        s = pd.Timestamp(year=y, month=mm, day=dd)
        e = s + pd.DateOffset(months=months) - pd.Timedelta(hours=1)
        if s >= times.min() and e <= times.max():
            occ.append((s, e))
    return occ


def analyse_point(raw: pd.DataFrame, heights, a: AnalysisConfig, start, end):
    """Return (stats_rows, monthly_rows) for one point. Pure function (no I/O) -> testable."""
    raw = raw.copy()
    raw["time"] = pd.to_datetime(raw["time"])
    full_index = pd.date_range(pd.Timestamp(start), pd.Timestamp(end) + pd.Timedelta(hours=23), freq="1h")
    raw = raw.set_index("time").reindex(full_index).rename_axis("time").reset_index()  # gaps become NaN rows
    times = pd.DatetimeIndex(raw["time"])
    stats_rows, monthly_rows = [], []
    for h in heights:
        hr = physics.convert_to_height(raw, h, a.shear, a.density)
        v, rho = hr.speed, hr.rho
        common = {k: hr.info.get(k) for k in hr.info}
        periods = ["full", *SEASONS]
        for per in periods:
            m = period_mask(times, per)
            st = basic_stats(times[m], v[m], rho[m], int(m.sum()), a) if per == "full" else _season_stats(times, v, rho, m, a)
            st.update(common)
            if per == "full":
                pdi = physics.power_density(rho, v)
                st.update(events.rolling_worst(times, v, pdi, a.low_wind_threshold_m_s, a.rolling_window_days))
                ann = pd.Series(v, index=times).groupby(times.year).agg(["mean", "count"])
                ann = ann[ann["count"] >= 0.9 * 8760]
                st["n_complete_years"] = int(len(ann))
                st["interannual_cv_speed"] = float(ann["mean"].std(ddof=1) / ann["mean"].mean()) if len(ann) >= 2 else NAN
            stats_rows.append((h, per, st))
        if a.deployment_start_mmdd:
            occ = deployment_occurrences(times, a.deployment_start_mmdd, a.deployment_months)
            occ_stats = []
            for s, e in occ:
                m = (times >= s) & (times <= e)
                st = basic_stats(times[m], v[m], rho[m], int(m.sum()), a)
                st["occurrence_start"] = str(s.date())
                occ_stats.append(st)
            if occ_stats:
                valid = [o for o in occ_stats if o.get("coverage", 0) >= 0.9 and "mean_pd_w_m2" in o]
                pool = valid or occ_stats
                worst = min(pool, key=lambda o: o.get("mean_pd_w_m2", np.inf))
                worst = dict(worst)
                worst.update(common)
                worst["n_occurrences"] = len(occ_stats)
                worst["selection"] = "occurrence with lowest mean power density (coverage >= 0.9)"
                worst["max_low_event_h_all_occurrences"] = max(o.get("max_low_event_h", 0) for o in occ_stats)
                worst["occurrences"] = [{k: o.get(k) for k in ("occurrence_start", "mean_speed_m_s", "mean_pd_w_m2", "max_low_event_h", "coverage")} for o in occ_stats]
                stats_rows.append((h, "deploy_worst", worst))
        mdf = pd.DataFrame({"v": v, "p": physics.power_density(rho, v)}, index=times)
        g = mdf.groupby([times.year, times.month])
        agg = g.agg(mean_speed_m_s=("v", "mean"), mean_pd_w_m2=("p", "mean"), n=("v", "count"), N=("v", "size"))
        for (yy, mm), r in agg.iterrows():
            monthly_rows.append(dict(height_m=float(h), year=int(yy), month=int(mm), mean_speed_m_s=float(r.mean_speed_m_s),
                                     mean_pd_w_m2=float(r.mean_pd_w_m2), coverage=float(r.n / r.N)))
    return stats_rows, monthly_rows


def _season_stats(times, v, rho, m, a):
    # Events are evaluated within the season mask; season boundaries act as gaps (censored), because
    # masked-out hours are set to NaN rather than removed.
    vm = np.where(m, v, np.nan)
    st = basic_stats(times, vm, rho, int(m.sum()), a)
    return st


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


def run_analysis(store: Store, cfg: AppConfig, point_ids=None, progress=None, cancel=None, workers: int | None = None):
    """Analyse every ingested point. With more than one worker, points are analysed in separate
    processes (pure computation, they read Parquet files only) and this process does all DuckDB writes."""
    a = cfg.analysis
    start = a.start or cfg.era5.start
    end = a.end or cfg.era5.end
    a_eff = AnalysisConfig(**{**asdict(a), "start": start, "end": end,
                              "shear": a.shear, "density": a.density})
    aid = a_eff.analysis_id()
    store.upsert_df("analyses", pd.DataFrame([dict(analysis_id=aid, label=a.label,
                    settings_json=json.dumps(a_eff.settings_dict(), default=str), software_version=_sw(), created_utc=utcnow())]))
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
        if buf_pids:
            ph = ",".join("?" * len(buf_pids))
            store.execute(f"DELETE FROM lowwind_cache WHERE analysis_id=? AND point_id IN ({ph})", [aid, *buf_pids])
        buf_stats.clear(); buf_monthly.clear(); buf_pids.clear()  # noqa: E702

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
            if cancel and cancel():
                break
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
                while not exhausted and len(pending) < 4 * workers and not (cancel and cancel()):
                    t = next(it, None)
                    if t is None:
                        exhausted = True
                        break
                    pending.add(ex.submit(_analyse_task, t))
                if not pending:
                    break
                fin, pending = wait(pending, return_when=FIRST_COMPLETED)
                for f in fin:
                    if f.cancelled():
                        continue
                    collect(*f.result())
                    done += 1
                if progress:
                    progress(done / max(n, 1), f"analysed {done}/{n} points ({workers} processes)")
                if cancel and cancel():
                    for f in pending:
                        f.cancel()
                    exhausted = True
    flush()
    return aid


def analysis_config_from_store(store: Store, analysis_id: str) -> AnalysisConfig:
    r = store.q("SELECT settings_json, label FROM analyses WHERE analysis_id=?", [analysis_id])
    if not len(r):
        raise KeyError(f"unknown analysis_id {analysis_id}")
    s = json.loads(r.iloc[0, 0])
    s.pop("method_version", None)
    shear = physics.ShearConfig(**s.pop("shear"))
    dens = physics.DensityConfig(**s.pop("density"))
    return AnalysisConfig(label=r.iloc[0, 1], shear=shear, density=dens, **s)


def lowwind_on_demand(store: Store, analysis_id: str, point_id: str, height_m: float, period: str, threshold: float) -> dict:
    """Low-wind metrics for an arbitrary threshold; cached by (analysis, point, height, period, threshold)."""
    thr = round(float(threshold), 3)
    c = store.q("SELECT stats_json FROM lowwind_cache WHERE analysis_id=? AND point_id=? AND height_m=? AND period=? AND threshold=?",
                [analysis_id, point_id, float(height_m), period, thr])
    if len(c):
        return json.loads(c.iloc[0, 0])
    a = analysis_config_from_store(store, analysis_id)
    raw = store.read_raw(point_id, a.start, a.end)
    if not len(raw):
        return {}
    full_index = pd.date_range(pd.Timestamp(a.start), pd.Timestamp(a.end) + pd.Timedelta(hours=23), freq="1h")
    raw = raw.set_index("time").reindex(full_index).rename_axis("time").reset_index()
    times = pd.DatetimeIndex(raw["time"])
    hr = physics.convert_to_height(raw, height_m, a.shear, a.density)
    v = hr.speed
    if period == "deploy_worst":
        # on-demand metrics use ALL deployment-window occurrences (the stored row is the worst one by PD)
        m = np.zeros(len(times), bool)
        for s, e in deployment_occurrences(times, a.deployment_start_mmdd, a.deployment_months) if a.deployment_start_mmdd else []:
            m |= (times >= s) & (times <= e)
        v = np.where(m, v, np.nan)
    elif period != "full":
        v = np.where(period_mask(times, period), v, np.nan)
    ev = events.low_wind_events(times, v, thr)
    st = events.summarise_events(ev, v, thr)
    store.upsert_df("lowwind_cache", pd.DataFrame([dict(analysis_id=analysis_id, point_id=point_id, height_m=float(height_m),
                    period=period, threshold=thr, stats_json=to_json(st))]))
    return st


def _sw():
    from .version import __version__

    return __version__
