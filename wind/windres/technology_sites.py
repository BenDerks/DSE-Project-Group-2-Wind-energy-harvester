"""Sites per technology: the screening of the config, applied at each technology's own operating height.

    python -m windres.technology_sites --config config/world_2024.toml --out sites.csv
                                       [--turbine-height 40] [--kite-height 225]

The GWA screening ([screening]: speed threshold, windy land share, land and population filter) and the
ERA5 mean-speed filter ([results]) are run once per technology, with the wind at that technology's height
(turbine: hub height; kite: mean flying height). The output has the usual result columns for every cell
that passes for at least one technology, plus turbine_site / kite_site, the windy land share per
technology and, when the turbine hub height is not an analysed height, the ERA5 statistics at that height.

Nothing is written to the database: the screenings are not persisted and the hub-height statistics go
to the CSV only. Cells that pass a screening but have no ERA5 series are counted, not included.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict

import numpy as np
import pandas as pd

from . import analysis, package, screening
from .config import AnalysisConfig, load_config
from .jobs import _cfg_criteria, _cfg_population
from .sources import gwa
from .storage import Store

STAT_COLUMNS = (("mean_speed_m_s", "mean_speed_m_s"), ("mean_pd_w_m2", "mean_power_density_w_m2"),
                ("mean_rho_kg_m3", "mean_air_density_kg_m3"), ("weibull_A", "weibull_A_m_s"), ("weibull_k", "weibull_k"))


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


def main(argv=None):
    ap = argparse.ArgumentParser(prog="windres.technology_sites")
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--turbine-height", type=float, default=40.0)
    ap.add_argument("--kite-height", type=float, default=225.0)
    ap.add_argument("--all-cells", action="store_true",
                    help="no wind screening per technology: write every inhabited cell that has ERA5 statistics")
    ap.add_argument("--cell-set", action="store_true",
                    help="no filter at all: write every land cell of the region, with or without ERA5 data")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    store = Store(cfg.db_path, read_only=True)
    say = lambda f, m: print(f"\r[{f * 100:5.1f}%] {m:<60}", end="", file=sys.stderr, flush=True)  # noqa: E731

    # the analysis of the config's period (as analysis.run_analysis builds its id)
    start, end = cfg.analysis.start or cfg.era5.start, cfg.analysis.end or cfg.era5.end
    a_eff = AnalysisConfig(**{**asdict(cfg.analysis), "start": start, "end": end,
                              "shear": cfg.analysis.shear, "density": cfg.analysis.density})
    aid = a_eff.analysis_id()
    means = store.q("SELECT point_id, height_m, mean_speed_m_s FROM era5_stats WHERE analysis_id=? AND period='full'",
                    [aid]).pivot(index="point_id", columns="height_m", values="mean_speed_m_s")
    if not len(means):
        raise SystemExit(f"no statistics for analysis {aid}; run analyse with this config first")

    if a.all_cells or a.cell_set:  # the widest stored screening only, no height-specific wind test
        sid = store.q("SELECT screening_id FROM screening_runs ORDER BY n_candidate_cells DESC LIMIT 1").iloc[0, 0]
        cells, res = package.results_tables(store, aid, sid, package.cutin_table(store, cfg, aid, progress=say))
        if a.cell_set:  # every land cell of the region; atlas values are at the atlas height, unscaled
            cells["has_weather_data"] = cells["cell_id"].isin(res["point_id"])
            res = cells[["cell_id", "lat", "lon", "country", "land_area_km2", "population", "pop_density_per_km2",
                         "n_gwa_pixels", "gwa_ws_mean_all", "gwa_ws_max", "windy_land_share_pct", "has_weather_data"]] \
                .rename(columns={"pop_density_per_km2": "population_per_km2", "gwa_ws_mean_all": "gwa_mean_speed_m_s",
                                 "gwa_ws_max": "gwa_max_speed_m_s"})
        res.to_csv(a.out, index=False, float_format="%.4g")
        print("\n" + json.dumps({"analysis_id": aid, "screening_id": sid, "rows_written": int(len(res)), "out": a.out}, indent=2))
        store.close()
        return

    # one screening per technology, at its own height
    heights = {"turbine": a.turbine_height, "kite": a.kite_height}
    countries = gwa.region_countries(store, cfg)
    min_speed = cfg.results.min_mean_speed_m_s or 0.0
    site, share, summary = {}, {}, {}
    for tech, z in heights.items():
        crit = {**_cfg_criteria(cfg), "scale_to": z}
        cells, _, _ = screening.screen(store, countries, crit, cfg.region.bbox, cfg.region.name, persist=False,
                                       pop=_cfg_population(cfg), progress=lambda f, m: say(f, f"{tech} {z:g} m: {m}"),
                                       ws_scale=scale_grid(means, z, cfg.screening.gwa_height_m))
        cells = cells.set_index("cell_id")
        passed = cells.index[(cells["n_pass"] > 0) & cells["excluded"].isna()]
        speed = mean_speed_at(means, z).reindex(passed)
        site[tech] = set(speed.index[speed >= min_speed])
        share[tech] = 100.0 * cells["pass_fraction"]
        summary[tech] = dict(height_m=z, cells_passing_gwa_screening=int(len(passed)),
                             of_which_without_era5_series=int(speed.isna().sum()),
                             of_which_era5_mean_below_minimum=int((speed < min_speed).sum()), sites=len(site[tech]))

    # usual result columns, for every analysed cell of the widest stored screening
    sid = store.q("SELECT screening_id FROM screening_runs ORDER BY n_candidate_cells DESC LIMIT 1").iloc[0, 0]
    _, res = package.results_tables(store, aid, sid, package.cutin_table(store, cfg, aid, progress=say))
    for tech in heights:
        res[f"{tech}_site"] = res["point_id"].isin(site[tech])
        res[f"{tech}_windy_land_share_pct"] = res["point_id"].map(share[tech])
    res = res[res["turbine_site"] | res["kite_site"]].reset_index(drop=True)

    # ERA5 statistics at the turbine hub height, from the hourly series; skipped when that height is already in the table
    zt = a.turbine_height
    pids = [] if f"h{zt:g}_weibull_k" in res else res.loc[res["turbine_site"], "point_id"].tolist()
    variables = tuple(cfg.era5.variables) if cfg.era5.variables else None
    tasks = [(str(store.root), pid, [zt], a_eff, start, end, variables) for pid in pids]
    stats = {}
    with ProcessPoolExecutor(max_workers=analysis.n_workers(cfg)) as ex:
        for i, (pid, rows, _) in enumerate(ex.map(analysis._analyse_task, tasks, chunksize=16), start=1):
            stats[pid] = next(st for _, per, st in (rows or []) if per == "full")
            if i % 200 == 0:
                say(i / len(tasks), f"statistics at {zt:g} m")
    for key, name in STAT_COLUMNS if stats else ():
        res[f"h{zt:g}_{name}"] = res["point_id"].map({p: s.get(key) for p, s in stats.items()})

    res.to_csv(a.out, index=False, float_format="%.4g")
    both = site["turbine"] & site["kite"]
    summary.update(analysis_id=aid, both=len(both), turbine_only=len(site["turbine"] - both),
                   kite_only=len(site["kite"] - both), rows_written=int(len(res)), out=a.out)
    print("\n" + json.dumps(summary, indent=2))
    store.close()


if __name__ == "__main__":
    main()
