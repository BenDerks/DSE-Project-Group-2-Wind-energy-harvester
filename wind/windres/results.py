"""Result tables: one row per analysed cell (wind statistics + cut-in statistics), and the sites per technology.

Cut-in statistics are computed from the stored hourly series with the same height conversion and event definition
as the analysis (stats.low_wind_events): a spell is a run of consecutive hours with V < cut-in (V == cut-in counts as
reached); missing hours split spells; spells touching the start or end of the record are censored.

Sites per technology (`windres sites`): the screening of the config ([screening] speed threshold, windy land share,
land and population filter) and the ERA5 mean-speed filter ([results]) are run once per technology at its own height
(turbine: hub height; kite: mean flying height). The output has the result columns for every cell that passes for at
least one technology, plus turbine_site / kite_site, the windy land share per technology and, when the hub height is
not an analysed height, the ERA5 statistics at that height. Nothing is written to the database. Cells that pass a
screening but have no ERA5 series are counted, not included.
--all-cells: no per-technology screening; every cell of the widest stored screening that has ERA5 statistics.
--cell-set: no filter; every land cell of that screening, with or without ERA5 data (GWA values at the GWA height).
"""
from __future__ import annotations

import re
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from . import screening
from .analysis import SEASONS, _analyse_task, effective_analysis, n_workers
from .config import AnalysisConfig
from .era5 import elevation_m
from .gwa import region_countries
from .stats import convert_to_height, low_wind_events
from .storage import Store, read_raw_dir

CUTIN_HEIGHTS = (40, 100, 200)
TABLE_HEIGHTS = (40, 100, 200, 300, 400)
CHUNK = 200  # points per worker task (few, larger tasks keep the workers busy)
STAT_COLUMNS = (("mean_speed_m_s", "mean_speed_m_s"), ("mean_pd_w_m2", "mean_power_density_w_m2"),
                ("mean_rho_kg_m3", "mean_air_density_kg_m3"), ("weibull_A", "weibull_A_m_s"), ("weibull_k", "weibull_k"))


def cutin_point(raw: pd.DataFrame, heights, a: AnalysisConfig, start, end, threshold: float) -> dict:
    """Cut-in statistics of one point (pure function)."""
    raw = raw.copy()
    raw["time"] = pd.to_datetime(raw["time"])
    idx = pd.date_range(pd.Timestamp(start), pd.Timestamp(end) + pd.Timedelta(hours=23), freq="1h")
    raw = raw.set_index("time").reindex(idx).rename_axis("time").reset_index()  # missing hours -> NaN rows
    times = pd.DatetimeIndex(raw["time"])
    out = {}
    for h in heights:
        v = np.asarray(convert_to_height(raw, h, a.shear, a.density).speed, float)
        fin = np.isfinite(v)
        n = int(fin.sum())
        ev = low_wind_events(times, v, threshold)
        d = ev["duration_h"].to_numpy() if len(ev) else np.zeros(0)
        order = np.argsort(-d, kind="stable")
        p = f"h{h}_"
        out[p + "valid_hours"] = n
        out[p + "hours_ge_cutin"] = int((v[fin] >= threshold).sum())
        out[p + "share_ge_cutin_pct"] = 100.0 * out[p + "hours_ge_cutin"] / n if n else np.nan
        for k, name in enumerate(("longest", "second_longest", "third_longest")):
            out[p + f"{name}_below_h"] = float(d[order[k]]) if len(d) > k else 0.0
        if len(d):
            top = ev.iloc[order[0]]
            out[p + "longest_below_start"] = pd.Timestamp(top["start"]).strftime("%Y-%m-%d %H:00")
            out[p + "longest_below_end"] = pd.Timestamp(top["end"]).strftime("%Y-%m-%d %H:00")
            out[p + "longest_below_censored"] = bool(top["censored_start"] or top["censored_end"])
        else:
            out[p + "longest_below_start"] = out[p + "longest_below_end"] = None
            out[p + "longest_below_censored"] = False
        out[p + "n_spells_below"] = int(len(d))
        out[p + "n_spells_below_ge_24h"] = int((d >= 24).sum())
        out[p + "n_spells_below_ge_72h"] = int((d >= 72).sum())
        out[p + "mean_spell_below_h"] = float(d.mean()) if len(d) else 0.0
    return out


def _cutin_task(args):
    root, pids, heights, a, start, end, variables, threshold = args
    rows = []
    for pid in pids:
        raw = read_raw_dir(root, pid, start, end)
        if len(raw) == 0:
            continue
        if variables:
            raw = raw[[c for c in raw.columns if c == "time" or c in variables]]
        rows.append({"point_id": pid, **cutin_point(raw, heights, a, start, end, threshold)})
    return rows


def cutin_table(store: Store, cfg, analysis_id: str, threshold: float = 6.0, heights=CUTIN_HEIGHTS, point_ids=None,
                workers: int | None = None, progress=None) -> pd.DataFrame:
    """Cut-in statistics for every analysed point, cached as Parquet under exports/_cache (only without point_ids)."""
    cache = store.root / "exports" / "_cache" / f"cutin_{analysis_id}_{threshold:g}_{'-'.join(map(str, heights))}.parquet"
    full_run = point_ids is None
    if full_run and cache.exists():
        return pd.read_parquet(cache)
    a, start, end = effective_analysis(cfg)
    if full_run:
        point_ids = store.q("SELECT DISTINCT point_id FROM era5_stats WHERE analysis_id=? ORDER BY point_id",
                            [analysis_id])["point_id"].tolist()
    variables = tuple(cfg.era5.variables) if cfg.era5.variables else None
    chunks = [point_ids[i:i + CHUNK] for i in range(0, len(point_ids), CHUNK)]
    tasks = [(str(store.root), c, tuple(heights), a, start, end, variables, float(threshold)) for c in chunks]
    workers = n_workers(cfg) if workers is None else max(1, int(workers))
    rows, done = [], 0
    if workers <= 1 or len(tasks) <= 1:
        results = map(_cutin_task, tasks)
        ex = None
    else:
        ex = ProcessPoolExecutor(max_workers=workers)
        results = ex.map(_cutin_task, tasks)
    try:
        for r in results:
            rows.extend(r)
            done += 1
            if progress:
                progress(done / len(tasks), f"cut-in statistics: {min(done * CHUNK, len(point_ids))}/{len(point_ids)} points")
    finally:
        if ex is not None:
            ex.shutdown()
    df = pd.DataFrame(rows)
    if full_run and len(df):
        cache.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cache, index=False)
    return df


def country_names(store: Store) -> dict:
    """Area code -> name, from the GWA file register ('... Natural Earth BRA (Brazil) ...')."""
    out = {}
    for code, url in store.q("SELECT DISTINCT iso3, resolved_url FROM gwa_files").itertuples(index=False):
        m = re.search(r"Natural Earth (\S+) \((.*?)\) and", str(url or ""))
        out[code] = m.group(2) if m else code
    return out


def results_tables(store: Store, analysis_id: str, screening_id: str, cutin: pd.DataFrame):
    """(cells, results): every screened cell with its status, and one wide row per analysed point."""
    cells = store.q("SELECT * FROM screening_cells WHERE screening_id=?", [screening_id])
    names = country_names(store)
    cells["country"] = cells["countries"].fillna("").map(lambda s: "; ".join(names.get(c, c) for c in s.split(",") if c))
    st = store.q("""SELECT point_id, height_m, period, mean_speed_m_s, mean_pd_w_m2, weibull_A, weibull_k, coverage,
                           p10_speed, p50_speed,
                           CAST(json_extract(stats_json, '$.mean_rho_kg_m3') AS DOUBLE) AS mean_rho
                    FROM era5_stats WHERE analysis_id=?""", [analysis_id])
    have = set(st["point_id"])
    ex = cells["excluded"]
    cells["status"] = np.select(
        [(ex == "sparsely_inhabited").to_numpy(), (cells["n_pass"] == 0).to_numpy(), ex.notna().to_numpy(),
         cells["cell_id"].isin(have).to_numpy()],
        ["sparsely_inhabited", "below_gwa_threshold", "small_windy_area", "analysed"], default="not_analysed")
    cells["windy_land_share_pct"] = 100.0 * cells["n_pass"] / cells["n_gwa_pixels"].where(cells["n_gwa_pixels"] > 0)
    full = st[st["period"] == "full"]
    res = pd.DataFrame({"point_id": sorted(cells.loc[cells["status"] == "analysed", "cell_id"])})
    for h in TABLE_HEIGHTS:
        f = full[full["height_m"] == h].set_index("point_id")
        for col, name in (("mean_speed_m_s", "mean_speed_m_s"), ("mean_pd_w_m2", "mean_power_density_w_m2"),
                          ("mean_rho", "mean_air_density_kg_m3"),
                          ("weibull_A", "weibull_A_m_s"), ("weibull_k", "weibull_k"), ("p10_speed", "p10_speed_m_s"),
                          ("p50_speed", "p50_speed_m_s")):
            res[f"h{h}_{name}"] = res["point_id"].map(f[col])
    res["data_coverage"] = res["point_id"].map(full[full["height_m"] == 100].set_index("point_id")["coverage"])
    for h in CUTIN_HEIGHTS:
        for s in SEASONS:
            f = st[(st["period"] == s) & (st["height_m"] == h)].set_index("point_id")
            res[f"h{h}_mean_speed_{s}_m_s"] = res["point_id"].map(f["mean_speed_m_s"])
    res = res.merge(cutin, on="point_id", how="left")
    meta = cells.set_index("cell_id")
    front = pd.DataFrame({"point_id": res["point_id"], "lat": res["point_id"].map(meta["lat"]),
                          "lon": res["point_id"].map(meta["lon"]), "country": res["point_id"].map(meta["country"]),
                          "gwa_mean_speed_windy_part_m_s": res["point_id"].map(meta["gwa_ws_mean_pass"]),
                          "gwa_area_ge_threshold_km2": res["point_id"].map(meta["pass_area_km2"]),
                          "gwa_windy_land_share_pct": res["point_id"].map(meta["windy_land_share_pct"]),
                          "population_per_km2": res["point_id"].map(meta["pop_density_per_km2"])})
    # mean ground elevation of the cell (ERA5 model orography); empty until ingest-elevation has run
    front["elevation_m"] = np.round(elevation_m(store, front["lat"].to_numpy(float), front["lon"].to_numpy(float)), 1)
    results = pd.concat([front, res.drop(columns="point_id")], axis=1)
    return cells, results


def mean_speed_at(means: pd.DataFrame, z: float) -> pd.Series:
    """ERA5 mean speed of every point at height z from the analysed heights (columns of `means`).
    Up to 100 m: linear in ln(z) through 40 and 100 m, which is exact for the mean because every hour is
    log-interpolated between 10 and 100 m. Above 100 m: linear in z between the analysed heights."""
    if z <= 100:
        return means[40.0] + (means[100.0] - means[40.0]) * np.log(z / 40.0) / np.log(100.0 / 40.0)
    hs = sorted(h for h in means.columns if h >= 100)
    lo = max(h for h in hs if h <= z)
    hi = min(h for h in hs if h >= z)
    return means[lo] if hi == lo else means[lo] + (means[hi] - means[lo]) * (z - lo) / (hi - lo)


def scale_grid(means: pd.DataFrame, z: float, gwa_height: float, alpha_fallback: float = 1 / 7) -> np.ndarray:
    """Per ERA5 cell factor V(z) / V(gwa_height), as screening.scale_grid (same fallback and limits)."""
    grid = np.full((721, 1440), (z / gwa_height) ** alpha_fallback, dtype="float32")
    r = (mean_speed_at(means, z) / means[float(gwa_height)]).dropna()
    ij = r.index.str.extract(r"e5_(\d+)_(\d+)").astype(int)
    grid[ij[0].to_numpy(), ij[1].to_numpy()] = np.clip(r.to_numpy(float), 0.5, 1.5)
    return grid


def write_sites(store: Store, cfg, out, turbine_height, kite_height, all_cells, cell_set, progress) -> dict:
    """Write the sites table (see the module docstring) to the CSV `out`; returns a summary."""
    a_eff, start, end = effective_analysis(cfg)
    aid = a_eff.analysis_id()
    means = store.q("SELECT point_id, height_m, mean_speed_m_s FROM era5_stats WHERE analysis_id=? AND period='full'",
                    [aid]).pivot(index="point_id", columns="height_m", values="mean_speed_m_s")
    if not len(means):
        raise SystemExit(f"no statistics for analysis {aid}; run analyse with this config first")

    if all_cells or cell_set:  # the widest stored screening only, no height-specific wind test
        sid = store.q("SELECT screening_id FROM screening_runs ORDER BY n_candidate_cells DESC LIMIT 1").iloc[0, 0]
        cells, res = results_tables(store, aid, sid, cutin_table(store, cfg, aid, progress=progress))
        if cell_set:  # every land cell of the region; GWA values are at the GWA height, unscaled
            cells["has_weather_data"] = cells["cell_id"].isin(res["point_id"])
            res = cells[["cell_id", "lat", "lon", "country", "land_area_km2", "population", "pop_density_per_km2",
                         "n_gwa_pixels", "gwa_ws_mean_all", "gwa_ws_max", "windy_land_share_pct", "has_weather_data"]] \
                .rename(columns={"pop_density_per_km2": "population_per_km2", "gwa_ws_mean_all": "gwa_mean_speed_m_s",
                                 "gwa_ws_max": "gwa_max_speed_m_s"})
        res.to_csv(out, index=False, float_format="%.4g")
        return {"analysis_id": aid, "screening_id": sid, "rows_written": int(len(res)), "out": out}

    # one screening per technology, at its own height
    heights = {"turbine": turbine_height, "kite": kite_height}
    countries = region_countries(store, cfg)
    min_speed = cfg.results.min_mean_speed_m_s or 0.0
    site, share, summary = {}, {}, {}
    for tech, z in heights.items():
        crit = {**screening.cfg_criteria(cfg), "scale_to": z}
        cells, _, _ = screening.screen(store, countries, crit, cfg.region.bbox, cfg.region.name, persist=False,
                                       pop=screening.cfg_population(cfg),
                                       progress=lambda f, m: progress(f, f"{tech} {z:g} m: {m}"),
                                       ws_scale=scale_grid(means, z, cfg.screening.gwa_height_m))
        cells = cells.set_index("cell_id")
        passed = cells.index[(cells["n_pass"] > 0) & cells["excluded"].isna()]
        speed = mean_speed_at(means, z).reindex(passed)
        site[tech] = set(speed.index[speed >= min_speed])
        share[tech] = 100.0 * cells["pass_fraction"]
        summary[tech] = dict(height_m=z, cells_passing_gwa_screening=int(len(passed)),
                             of_which_without_era5_series=int(speed.isna().sum()),
                             of_which_era5_mean_below_minimum=int((speed < min_speed).sum()), sites=len(site[tech]))

    # result columns for every analysed cell of the widest stored screening
    sid = store.q("SELECT screening_id FROM screening_runs ORDER BY n_candidate_cells DESC LIMIT 1").iloc[0, 0]
    _, res = results_tables(store, aid, sid, cutin_table(store, cfg, aid, progress=progress))
    for tech in heights:
        res[f"{tech}_site"] = res["point_id"].isin(site[tech])
        res[f"{tech}_windy_land_share_pct"] = res["point_id"].map(share[tech])
    res = res[res["turbine_site"] | res["kite_site"]].reset_index(drop=True)

    # ERA5 statistics at the turbine hub height from the hourly series; skipped when that height is in the table
    zt = turbine_height
    pids = [] if f"h{zt:g}_weibull_k" in res else res.loc[res["turbine_site"], "point_id"].tolist()
    variables = tuple(cfg.era5.variables) if cfg.era5.variables else None
    tasks = [(str(store.root), pid, [zt], a_eff, start, end, variables) for pid in pids]
    stats = {}
    with ProcessPoolExecutor(max_workers=n_workers(cfg)) as ex:
        for i, (pid, rows, _) in enumerate(ex.map(_analyse_task, tasks, chunksize=16), start=1):
            stats[pid] = next(st for _, per, st in (rows or []) if per == "full")
            if i % 200 == 0:
                progress(i / len(tasks), f"statistics at {zt:g} m")
    for key, name in STAT_COLUMNS if stats else ():
        res[f"h{zt:g}_{name}"] = res["point_id"].map({p: s.get(key) for p, s in stats.items()})

    res.to_csv(out, index=False, float_format="%.4g")
    both = site["turbine"] & site["kite"]
    summary.update(analysis_id=aid, both=len(both), turbine_only=len(site["turbine"] - both),
                   kite_only=len(site["kite"] - both), rows_written=int(len(res)), out=out)
    return summary
