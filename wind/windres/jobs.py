"""Background jobs (GWA ingest, screening, ERA5 ingest, analysis) so the UI never blocks.

Jobs run in a worker thread; progress/status are persisted in the `jobs` table. Resume is natural:
ingestion skips (point, year) pairs already marked ok/partial, so re-submitting a job continues it.
"""
from __future__ import annotations

import json
import threading
import traceback
import uuid

import pandas as pd

from . import analysis, screening
from .config import AppConfig
from .sources import gwa
from .storage import Store, utcnow


class JobRunner:
    def __init__(self, store: Store, cfg: AppConfig):
        self.store, self.cfg = store, cfg
        self._cancel: dict[str, threading.Event] = {}
        self._lock = threading.Lock()
        # jobs left 'running' by a previous process are marked interrupted (resubmit to resume)
        store.execute("UPDATE jobs SET status='interrupted', message='process stopped; resubmit to resume' WHERE status IN ('running','queued')")

    def _update(self, jid, **kw):
        sets = ", ".join(f"{k}=?" for k in kw)
        self.store.execute(f"UPDATE jobs SET {sets} WHERE job_id=?", [*kw.values(), jid])

    def submit(self, kind: str, params: dict) -> str:
        with self._lock:
            if len(self.store.q("SELECT 1 FROM jobs WHERE status IN ('queued','running')")):
                raise RuntimeError("another job is running; wait or cancel it (single worker keeps DuckDB writes simple)")
            jid = "job_" + uuid.uuid4().hex[:8]
            self.store.upsert_df("jobs", pd.DataFrame([dict(job_id=jid, kind=kind, params_json=json.dumps(params), status="queued",
                                                            progress=0.0, message="", created_utc=utcnow(), finished_utc=None)]))
            ev = threading.Event()
            self._cancel[jid] = ev
            threading.Thread(target=self._run, args=(jid, kind, params, ev), daemon=True).start()
            return jid

    def cancel(self, jid):
        if jid in self._cancel:
            self._cancel[jid].set()

    def list(self, n=20):
        return self.store.q("SELECT * FROM jobs ORDER BY created_utc DESC LIMIT ?", [n])

    def _run(self, jid, kind, params, ev):
        self._update(jid, status="running")
        prog = lambda f, msg: self._update(jid, progress=float(f), message=str(msg)[:500])  # noqa: E731
        cancel = ev.is_set
        try:
            result = run_job(self.store, self.cfg, kind, params, prog, cancel)
            status = "cancelled" if ev.is_set() else "done"
            kw = {"progress": 1.0} if status == "done" else {}
            self._update(jid, status=status, **kw,
                         message=json.dumps(result, default=str)[:500], finished_utc=utcnow())
        except Exception as exc:  # noqa: BLE001
            self._update(jid, status="failed", message=f"{type(exc).__name__}: {exc}"[:500], finished_utc=utcnow())
            traceback.print_exc()


def run_job(store: Store, cfg: AppConfig, kind: str, params: dict, progress=None, cancel=None):
    confirm = bool(params.get("confirm", False))
    if kind == "ingest_gwa":
        files = gwa.ingest(store, params.get("countries", cfg.region.countries), params.get("layers", cfg.gwa.layers),
                           params.get("heights", cfg.gwa.heights), cfg.gwa.request_delay_s, cfg.gwa.max_files_without_confirm,
                           confirm, progress, cancel)
        return {"files": len(files)}
    if kind == "screen":
        crit = params.get("criteria") or _cfg_criteria(cfg)
        _, _, info = screening.screen(store, params.get("countries") or gwa.region_countries(store, cfg), crit,
                                      bbox=params.get("bbox", cfg.region.bbox), region=cfg.region.name, persist=True,
                                      pop=_cfg_population(cfg), progress=progress, ws_scale=_cfg_ws_scale(store, cfg))
        return {k: info.get(k) for k in ("screening_id", "n_cells", "n_candidate_cells", "n_excluded_cells", "missing")}
    if kind == "ingest_era5":
        pts = params.get("point_ids") or store.q("SELECT point_id FROM era5_points")["point_id"].tolist()
        return analysis.ingest_era5(store, cfg, pts, progress=progress, cancel=cancel, confirm=confirm)
    if kind == "analyse":
        return {"analysis_id": analysis.run_analysis(store, cfg, params.get("point_ids"), progress, cancel)}
    if kind == "pipeline":  # ERA5 ingest then analysis for candidate points
        r1 = run_job(store, cfg, "ingest_era5", params, lambda f, m: progress and progress(0.8 * f, m), cancel)
        if cancel and cancel():
            return r1
        r2 = run_job(store, cfg, "analyse", params, lambda f, m: progress and progress(0.8 + 0.2 * f, m), cancel)
        return {**r1, **r2}
    raise ValueError(f"unknown job kind {kind}")


def _cfg_criteria(cfg: AppConfig) -> dict:
    s = cfg.screening
    return {"height": s.gwa_height_m, "min_ws": s.min_mean_speed_m_s, "max_ws": s.max_mean_speed_m_s,
            "min_pd": s.min_power_density_w_m2, "logic": s.logic, "min_share": s.min_windy_share,
            "scale_to": s.gwa_scale_to_height_m}


def _cfg_ws_scale(store, cfg: AppConfig):
    """Grid for screening.gwa_scale_to_height_m (None when off). Needs an analysis with both heights."""
    s = cfg.screening
    if not s.gwa_scale_to_height_m or float(s.gwa_scale_to_height_m) == float(s.gwa_height_m):
        return None
    aid = store.q("SELECT analysis_id FROM analyses ORDER BY created_utc DESC LIMIT 1")
    if not len(aid):
        raise RuntimeError("gwa_scale_to_height_m needs an analysis with that height and the GWA height; run analyse first")
    return screening.scale_grid(store, aid.iloc[0, 0], s.gwa_height_m, s.gwa_scale_to_height_m)


def _cfg_population(cfg: AppConfig) -> dict | None:
    """Population/land filter settings from the config (None when off)."""
    s = cfg.screening
    return screening.normalise_population({"land_only": s.land_only, "min_density": s.min_population_density_per_km2,
                                           "pop_raster": s.population_raster, "land_raster": s.land_raster})
