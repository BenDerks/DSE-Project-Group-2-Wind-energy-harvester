"""Command line interface: python -m windres.cli <command> --config config/world_2024.toml

commands:
  extract-gwa       cut the DTU global GWA layer into one file per area of the region (--workers N processes)
  screen            GWA screening -> candidate ERA5 cells (stored)
  ingest-era5       hourly ERA5 for the candidate cells (resumable; --confirm above the point guard)
  ingest-elevation  ERA5 model orography, downloaded once (--confirm downloads it again)
  analyse           statistics of every ingested cell
  sites             result table per technology (--out, --turbine-height, --kite-height, --all-cells, --cell-set)
"""
from __future__ import annotations

import argparse
import json
import sys

from . import analysis, era5, gwa, results, screening
from .config import load_config
from .storage import Store

COMMANDS = ("extract-gwa", "screen", "ingest-era5", "ingest-elevation", "analyse", "sites")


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


def parser():
    ap = argparse.ArgumentParser(prog="windres", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=COMMANDS)
    ap.add_argument("--config", required=True)
    ap.add_argument("--confirm", action="store_true", help="ingest-era5: allow more points than the guard; "
                                                           "ingest-elevation: download again")
    ap.add_argument("--workers", type=int, default=4, help="extract-gwa: parallel processes")
    ap.add_argument("--candidates-only", action="store_true",
                    help="ingest-era5 / analyse: only the candidate cells of the latest screening")
    ap.add_argument("--out", help="sites: output CSV")
    ap.add_argument("--turbine-height", type=float, default=40.0, help="sites: turbine hub height [m]")
    ap.add_argument("--kite-height", type=float, default=225.0, help="sites: kite mean flying height [m]")
    ap.add_argument("--all-cells", action="store_true",
                    help="sites: no wind screening per technology: write every inhabited cell that has ERA5 statistics")
    ap.add_argument("--cell-set", action="store_true",
                    help="sites: no filter at all: write every land cell of the region, with or without ERA5 data")
    return ap


def main(argv=None):
    ap = parser()
    a = ap.parse_args(argv)
    if a.command == "sites" and not a.out:
        ap.error("sites needs --out")
    cfg = load_config(a.config)
    store = Store(cfg.db_path, read_only=a.command == "sites")
    if a.command == "extract-gwa":
        df = gwa.extract(store, cfg, height=cfg.screening.gwa_height_m, workers=a.workers, progress=_progress)
        print()
        if len(df):
            print(df.groupby("continent")["n_pixels"].agg(["count", "sum"]).to_string())
            print("areas without land pixels:", ", ".join(df.loc[df["n_pixels"] == 0, "code"]) or "none")
        print("areas with GWA files:", len(gwa.region_countries(store, cfg)))
    elif a.command == "screen":
        _, _, info = screening.screen(store, gwa.region_countries(store, cfg), screening.cfg_criteria(cfg), cfg.region.bbox,
                                      cfg.region.name, persist=True, pop=screening.cfg_population(cfg), progress=_progress,
                                      ws_scale=screening.cfg_ws_scale(store, cfg))
        print()
        print(json.dumps({k: info.get(k) for k in ("screening_id", "n_cells", "n_candidate_cells", "n_excluded_cells",
                                                   "pass_area_km2", "missing")}, indent=2))
    elif a.command == "ingest-era5":
        pts = _candidate_points(store) if a.candidates_only else None
        pts = pts or store.q("SELECT point_id FROM era5_points")["point_id"].tolist()
        print("\n", analysis.ingest_era5(store, cfg, pts, progress=_progress, confirm=a.confirm))
    elif a.command == "ingest-elevation":
        print("ERA5 orography stored at", era5.download_orography(store, force=a.confirm))
    elif a.command == "analyse":
        pts = _candidate_points(store) if a.candidates_only else None
        print("\nanalysis_id:", analysis.run_analysis(store, cfg, pts, _progress))
    elif a.command == "sites":
        summary = results.write_sites(store, cfg, a.out, a.turbine_height, a.kite_height, a.all_cells, a.cell_set, _progress)
        print("\n" + json.dumps(summary, indent=2))
    store.close()


if __name__ == "__main__":
    main()
