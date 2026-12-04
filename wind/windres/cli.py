"""Command line interface:  python -m windres.cli <command> --config config/xxx.toml

Commands
  init         create/migrate the database
  status       summary of stored data, analyses, failed items, integrity
  estimate     storage/transfer ESTIMATE for the configured ERA5 job (no download)
  ingest-gwa   download GWA country GeoTIFFs for the region (bulk-guarded)
  extract-gwa  cut the DTU global GWA layer into per-area files (multi-continent regions)
  screen       GWA screening -> candidate ERA5 cells (persisted)
  ingest-era5  fetch ERA5 for candidate points (resumable, parallel: [era5] concurrency)
               --candidates-only: only the candidate cells of the latest screening (also for analyse)
  ingest-elevation  download the ERA5 model orography once (mean ground elevation per cell, ~3 MB)
  import-era5  reuse ERA5 point-years from another database: --from data/africa (hard links)
  analyse      compute statistics for all ingested points
  filter       filter analysed points and print/export a table
  serve        start the local map application
"""
from __future__ import annotations

import argparse
import json
import sys

from . import analysis, screening
from .api import WindResourceDatabase
from .config import load_config
from .jobs import _cfg_criteria, _cfg_population, _cfg_ws_scale, run_job
from .sources import gwa
from .storage import Store


def _progress(f, msg):
    print(f"\r[{f * 100:5.1f}%] {msg:<70}", end="", file=sys.stderr, flush=True)


def _candidate_points(store):
    """ERA5 points of the candidate cells of the latest screening (cells that pass and are not excluded)."""
    sid = store.q("SELECT screening_id FROM screening_runs ORDER BY created_utc DESC LIMIT 1")
    if not len(sid):
        raise SystemExit("--candidates-only needs a screening; run screen first")
    return store.q("""SELECT c.cell_id FROM screening_cells c JOIN era5_points p ON p.point_id = c.cell_id
                      WHERE c.screening_id=? AND c.n_pass > 0 AND c.excluded IS NULL ORDER BY c.cell_id""",
                   [sid.iloc[0, 0]])["cell_id"].tolist()


def main(argv=None):
    ap = argparse.ArgumentParser(prog="windres")
    ap.add_argument("command")
    ap.add_argument("--config", default=None)
    ap.add_argument("--confirm", action="store_true", help="allow jobs larger than the configured guard")
    ap.add_argument("--analysis-id", default=None)
    ap.add_argument("--height", type=float, default=100)
    ap.add_argument("--period", default="full")
    ap.add_argument("--filters", default="{}", help='JSON, e.g. {"min_mean_speed_m_s": 6}')
    ap.add_argument("--low-threshold", type=float, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--workers", type=int, default=4, help="extract-gwa: parallel processes")
    ap.add_argument("--from", dest="src", default=None, help="import-era5: source database folder")
    ap.add_argument("--cutin", type=float, default=6.0, help="package: turbine cut-in speed for the spell statistics [m/s]")
    ap.add_argument("--no-images", action="store_true", help="package: skip the map images")
    ap.add_argument("--candidates-only", action="store_true",
                    help="ingest-era5 / analyse: only the candidate cells of the latest screening")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)

    if a.command == "serve":
        from .web.server import serve

        return serve(cfg, a.host, a.port)

    store = Store(cfg.db_path)
    if a.command == "init":
        print(f"database ready at {cfg.db_path}")
    elif a.command == "status":
        db = WindResourceDatabase.from_store(store)
        print(json.dumps(db.status(), indent=2, default=str))
    elif a.command == "estimate":
        n = len(store.q("SELECT point_id FROM era5_points"))
        todo = analysis.plan_era5(store, store.q("SELECT point_id FROM era5_points")["point_id"].tolist(), cfg.era5.start, cfg.era5.end)
        est = analysis.estimate_era5(len({p for p, _ in todo}), cfg.era5.start, cfg.era5.end)
        print(json.dumps({"candidate_points": n, "point_years_to_fetch": len(todo), **est}, indent=2))
    elif a.command == "ingest-gwa":
        print(run_job(store, cfg, "ingest_gwa", {"confirm": a.confirm}, _progress))
    elif a.command == "extract-gwa":
        from .sources import gwa_global

        df = gwa_global.extract(store, cfg, height=cfg.screening.gwa_height_m, workers=a.workers, progress=_progress)
        print()
        if len(df):
            print(df.groupby("continent")["n_pixels"].agg(["count", "sum"]).to_string())
            print("areas without land pixels:", ", ".join(df.loc[df["n_pixels"] == 0, "code"]) or "none")
        print("areas with GWA files:", len(gwa.region_countries(store, cfg)))
    elif a.command == "screen":
        _, _, info = screening.screen(store, gwa.region_countries(store, cfg), _cfg_criteria(cfg), cfg.region.bbox, cfg.region.name,
                                      persist=True, pop=_cfg_population(cfg), progress=_progress, ws_scale=_cfg_ws_scale(store, cfg))
        print()
        print(json.dumps({k: info.get(k) for k in ("screening_id", "n_cells", "n_candidate_cells", "n_excluded_cells",
                                                   "pass_area_km2", "missing")}, indent=2))
    elif a.command == "ingest-era5":
        pts = _candidate_points(store) if a.candidates_only else None
        print("\n", run_job(store, cfg, "ingest_era5", {"confirm": a.confirm, "point_ids": pts}, _progress))
    elif a.command == "ingest-elevation":
        from .sources import orography

        print("ERA5 orography stored at", orography.download(store, force=a.confirm))
    elif a.command == "import-era5":
        if not a.src:
            ap.error("import-era5 needs --from <database folder>")
        pts = store.q("SELECT point_id FROM era5_points")["point_id"].tolist()
        print(json.dumps(analysis.import_point_years(store, a.src, pts, cfg.era5.start, cfg.era5.end), indent=2))
    elif a.command == "package":
        from . import package

        print("\n" + json.dumps(package.build(store, cfg, a.out, cutin=a.cutin, progress=_progress, images=not a.no_images), indent=2))
    elif a.command == "analyse":
        pts = _candidate_points(store) if a.candidates_only else None
        print("\nanalysis_id:", run_job(store, cfg, "analyse", {"point_ids": pts}, _progress)["analysis_id"])
    elif a.command == "filter":
        db = WindResourceDatabase.from_store(store)
        aid = a.analysis_id or store.q("SELECT analysis_id FROM analyses ORDER BY created_utc DESC LIMIT 1").iloc[0, 0]
        df = db.filter_locations(aid, a.height, a.period, low_wind_threshold_m_s=a.low_threshold, **json.loads(a.filters))
        cols = ["point_id", "location_id", "era5_lat", "era5_lon", "mean_speed_m_s", "mean_pd_w_m2", "weibull_A", "weibull_k",
                "coverage", "frac_below_threshold", "max_low_event_h", "height_method"]
        print(df[[c for c in cols if c in df]].to_string(index=False))
        if a.out:
            print("written", db.export(df, a.out))
    else:
        ap.error(f"unknown command {a.command}")
    store.close()


if __name__ == "__main__":
    main()
