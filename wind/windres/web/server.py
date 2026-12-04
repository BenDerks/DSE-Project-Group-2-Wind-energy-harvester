"""Local web application (FastAPI). Run:  python -m windres.cli serve --config config/demo_nld_synthetic.toml

Rendering strategy: GWA pixels are served as a downsampled PNG raster overlay (never as markers);
ERA5 cells are served as GeoJSON polygons limited to the current viewport (bbox) and capped in number.
All heavy work (ingest, screening, analysis) runs in a background job thread.
"""
from __future__ import annotations

import io
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import Body, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .. import analysis, screening, weibull
from ..api import FILTER_FIELDS, WindResourceDatabase
from ..config import AppConfig
from ..jobs import JobRunner, _cfg_criteria, _cfg_population
from ..sources import gwa
from ..storage import Store

STATIC = Path(__file__).parent / "static"
MAX_CELLS = 150000  # a continent has ~40k land cells; features are drawn on a canvas

STATUS_LABELS = {
    "pass": "Analysed - passes ERA5 filters",
    "fail_era5": "Analysed - fails ERA5 filters",
    "insufficient": "Analysed - insufficient data coverage",
    "not_analysed": "ERA5 ingested - not analysed with this analysis",
    "era5_failed": "ERA5 retrieval failed",
    "candidate": "GWA candidate - ERA5 not ingested",
    "fails_gwa": "Fails GWA screening",
    "excluded": "Excluded - sparsely inhabited (population filter)",
    "outside_geo": "Outside selected geography",
}


def _clean(o):
    if isinstance(o, float) and not math.isfinite(o):
        return None
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating,)):
        return _clean(float(o))
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, pd.Timestamp):
        return o.isoformat()
    return o


ERA5_HALF = 0.125
CELL_COLS = ["point_id", "status", "mean_speed_m_s", "mean_pd_w_m2", "weibull_A", "weibull_k", "coverage",
             "frac_below_threshold", "max_low_event_h", "n_pass", "pass_fraction", "gwa_ws_mean_pass", "location_id",
             "height_method", "extrapolated", "pop_density_per_km2", "excluded"]
STATUS_PRIORITY = ["pass", "fail_era5", "insufficient", "not_analysed", "era5_failed", "candidate", "excluded", "fails_gwa",
                   "outside_geo"]
BLOCK_COLS = ["point_id", "status", "n_cells", "pass_share", "best_mean_speed_m_s", "avg_mean_speed_m_s", "best_mean_pd_w_m2",
              "gwa_ws_max_pass", "pop_density_per_km2"] + [f"n_{s}" for s in STATUS_PRIORITY]


def _jcol(s: pd.Series) -> list:
    """Column as a JSON-ready list: NaN/NA -> None, floats rounded to 4 decimals, numpy scalars -> Python."""
    if pd.api.types.is_bool_dtype(s):
        return s.astype(bool).tolist()
    if pd.api.types.is_numeric_dtype(s):
        a = s.to_numpy(dtype=float)
        ok = np.isfinite(a)
        if pd.api.types.is_integer_dtype(s):
            return [int(x) if k else None for x, k in zip(a.tolist(), ok.tolist())]
        a = np.round(a, 4)
        return [x if k else None for x, k in zip(a.tolist(), ok.tolist())]
    return [None if (x is None or (isinstance(x, float) and x != x)) else (bool(x) if isinstance(x, np.bool_) else x)
            for x in s.astype(object).tolist()]


def aggregate_blocks(df: pd.DataFrame, size: float) -> pd.DataFrame:
    """Group 0.25 deg cells into size x size blocks (aligned to the ERA5 grid). Status = most favourable status in
    the block (STATUS_PRIORITY); pass_share = passing / analysed cells; speeds are the best and the average cell."""
    k = max(1, int(round(size / 0.25)))
    if not len(df):
        return pd.DataFrame(columns=["lat", "lon", *BLOCK_COLS])
    ilat = np.rint((df["lat"].to_numpy(float) + 90) / 0.25).astype(np.int64)
    ilon = np.rint((df["lon"].to_numpy(float) + 180) / 0.25).astype(np.int64) % 1440
    d = pd.DataFrame({"bl": ilat // k, "bo": ilon // k, "status": df["status"].to_numpy()})
    for c in ("mean_speed_m_s", "mean_pd_w_m2", "gwa_ws_mean_pass", "population", "land_area_km2"):
        d[c] = pd.to_numeric(df[c], errors="coerce").to_numpy(float) if c in df.columns else np.nan
    g = d.groupby(["bl", "bo"], sort=False)
    out = g.agg(n_cells=("status", "size"), best_mean_speed_m_s=("mean_speed_m_s", "max"),
                avg_mean_speed_m_s=("mean_speed_m_s", "mean"), best_mean_pd_w_m2=("mean_pd_w_m2", "max"),
                gwa_ws_max_pass=("gwa_ws_mean_pass", "max"), population=("population", "sum"), land=("land_area_km2", "sum"))
    cnt = d.groupby(["bl", "bo", "status"], sort=False).size().unstack(fill_value=0)
    for s in STATUS_PRIORITY:
        out[f"n_{s}"] = cnt[s].reindex(out.index).fillna(0).astype(int) if s in cnt.columns else 0
    out["status"] = np.select([out[f"n_{s}"].to_numpy() > 0 for s in STATUS_PRIORITY], STATUS_PRIORITY, default="candidate")
    analysed = out["n_pass"] + out["n_fail_era5"] + out["n_insufficient"] + out["n_outside_geo"]
    out["pass_share"] = (out["n_pass"] / analysed).where(analysed > 0)
    out["pop_density_per_km2"] = (out["population"] / out["land"]).where(out["land"] > 0)
    out = out.reset_index()
    out["lat"] = (out["bl"] * k + (k - 1) / 2) * 0.25 - 90
    out["lon"] = (out["bo"] * k + (k - 1) / 2) * 0.25 - 180
    out["point_id"] = [f"block{size:g}_{a}_{b}" for a, b in zip(out["bl"], out["bo"])]
    return out


def create_app(cfg: AppConfig) -> FastAPI:
    store = Store(cfg.db_path)
    db = WindResourceDatabase.from_store(store)
    runner = JobRunner(store, cfg)
    app = FastAPI(title="windres")
    pop = _cfg_population(cfg)

    def land_grid():
        """Land mask for overlays (population filter with land_only), built once and cached."""
        if not (pop and pop["land_only"]):
            return None
        if not cfg.region.countries:
            return None  # large regions: GWA files are cut from the global layer already clipped to land
        return screening.population_grid(store, cfg.region.countries, pop, cfg.region.bbox)

    def latest_screening():
        r = store.q("SELECT screening_id, criteria_json FROM screening_runs ORDER BY created_utc DESC LIMIT 1")
        return (r.iloc[0, 0], json.loads(r.iloc[0, 1])) if len(r) else (None, None)

    def latest_analysis():
        r = store.q("SELECT analysis_id FROM analyses ORDER BY created_utc DESC LIMIT 1")
        return r.iloc[0, 0] if len(r) else None

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/meta")
    def meta():
        files = gwa.available_files(store)
        cov = []
        for iso3, g in files.groupby("iso3") if len(files) else []:
            r = g.iloc[0]
            cov.append(dict(iso3=iso3, west=r.west, south=r.south, east=r.east, north=r.north,
                            layers=sorted(g["layer"].unique()), heights=sorted(int(h) for h in g["height_m"].unique())))
        an = store.q("SELECT analysis_id, label, settings_json, created_utc FROM analyses ORDER BY created_utc DESC")
        heights = store.q("SELECT DISTINCT analysis_id, height_m FROM era5_stats ORDER BY height_m")
        periods = store.q("SELECT DISTINCT analysis_id, period FROM era5_stats")
        ds = store.q("""SELECT d.dataset_id, d.name, d.is_synthetic, d.licence, d.attribution, COUNT(*) AS n_point_years
                        FROM era5_point_years y JOIN datasets d USING(dataset_id) WHERE y.status IN ('ok','partial')
                        GROUP BY ALL""")
        sid, sc = latest_screening()
        return JSONResponse(_clean(dict(
            gwa_coverage=cov,
            analyses=[dict(analysis_id=r.analysis_id, label=r.label, settings=json.loads(r.settings_json),
                           heights=heights[heights.analysis_id == r.analysis_id]["height_m"].tolist(),
                           periods=sorted(periods[periods.analysis_id == r.analysis_id]["period"].tolist()))
                      for r in an.itertuples()],
            era5_datasets=ds.to_dict("records"),
            synthetic=bool(len(ds) and ds["is_synthetic"].any()),
            screening_id=sid, screening=sc, default_screening=_cfg_criteria(cfg),
            filter_fields=FILTER_FIELDS, status_labels=STATUS_LABELS,
            era5_period=[cfg.era5.start, cfg.era5.end],
            population_filter=pop,
        )))

    @app.get("/api/gwa/overlay.png")
    def overlay(iso3: str, height: int = 100, mode: str = "mask", min_ws: float | None = None, max_ws: float | None = None,
                min_pd: float | None = None, max_pd: float | None = None, min_A: float | None = None, max_A: float | None = None,
                min_k: float | None = None, max_k: float | None = None, logic: str = "and"):
        from PIL import Image

        crit = dict(height=height, min_ws=min_ws, max_ws=max_ws, min_pd=min_pd, max_pd=max_pd, min_A=min_A, max_A=max_A,
                    min_k=min_k, max_k=max_k, logic=logic)
        rgba, b = screening.overlay_rgba(store, iso3.upper(), crit, mode=mode, land_grid=land_grid())
        if rgba is None:
            raise HTTPException(404, f"GWA wind-speed {height} m not ingested for {iso3}")
        buf = io.BytesIO()
        Image.fromarray(rgba, "RGBA").save(buf, "PNG")
        return Response(buf.getvalue(), media_type="image/png",
                        headers={"X-Bounds": json.dumps([float(x) for x in b]), "Cache-Control": "max-age=60"})

    @app.get("/api/gwa/mosaic.png")
    def mosaic_png(height: int = 100, mode: str = "mask", min_ws: float | None = None, max_ws: float | None = None,
                   min_pd: float | None = None, max_pd: float | None = None, min_A: float | None = None,
                   max_A: float | None = None, min_k: float | None = None, max_k: float | None = None, logic: str = "and",
                   max_px: int = 4000):
        """One seamless overlay for all ingested countries, with the population/land filter applied."""
        from PIL import Image

        from .. import mosaic

        crit = dict(height=height, min_ws=min_ws, max_ws=max_ws, min_pd=min_pd, max_pd=max_pd, min_A=min_A, max_A=max_A,
                    min_k=min_k, max_k=max_k, logic=logic)
        files = gwa.available_files(store)
        countries = list(files["iso3"].unique())
        pg, dens = None, None
        if pop:
            # one population grid for the whole region only if it is small (30" pixels); else use the screening
            n_px = (files["east"].max() - files["west"].min()) * (files["north"].max() - files["south"].min()) * 120 ** 2 if len(files) else 0
            if n_px <= 1.5e8:
                pg = screening.population_grid(store, countries, pop, cfg.region.bbox)
            else:
                sid, _ = latest_screening()
                if sid:
                    sc = store.q("SELECT lat, lon, pop_density_per_km2 FROM screening_cells WHERE screening_id=?", [sid])
                    keys = (np.rint((sc["lat"] + 90) / 0.25).astype(np.int64) * 1440 + np.rint((sc["lon"] + 180) / 0.25).astype(np.int64) % 1440)
                    dens = pd.Series(sc["pop_density_per_km2"].to_numpy(), index=keys)
        rgba, b = mosaic.mosaic_rgba(store, countries, crit, mode=mode, max_px=min(max(max_px, 500), 8000), pgrid=pg,
                                     min_density=pop["min_density"] if pop else None, land_only=bool(pop and pop["land_only"]),
                                     density=dens)
        if rgba is None:
            raise HTTPException(404, f"GWA wind-speed {height} m not ingested")
        buf = io.BytesIO()
        Image.fromarray(rgba, "RGBA").save(buf, "PNG", compress_level=3)
        return Response(buf.getvalue(), media_type="image/png",
                        headers={"X-Bounds": json.dumps([float(x) for x in b]), "Cache-Control": "max-age=60"})

    @app.post("/api/screen")
    def screen_preview(body: dict = Body(...)):
        """Fast synchronous preview of GWA screening (no persistence) for the current criteria."""
        countries = body.get("countries") or [c for c in gwa.available_files(store)["iso3"].unique()]
        _, _, info = screening.screen(store, countries, body.get("criteria", {}), bbox=body.get("bbox"), pop=pop)
        return JSONResponse(_clean({k: info.get(k) for k in ("n_cells", "n_candidate_cells", "n_excluded_cells", "pass_area_km2",
                                                             "missing", "criteria", "population_filter")}))

    def evaluate(analysis_id, height, period, filters, low_threshold, logic, polygon, bbox=None):
        sid, _ = latest_screening()
        cells = store.q("SELECT * FROM screening_cells WHERE screening_id=?", [sid]) if sid else pd.DataFrame()
        py = store.q("SELECT point_id, MIN(status) AS min_status, MAX(status) AS max_status, COUNT(*) n FROM era5_point_years GROUP BY point_id")
        stats = pd.DataFrame()
        if analysis_id:
            stats = db.filter_locations(analysis_id, height, period, logic=logic, low_wind_threshold_m_s=low_threshold,
                                        polygon=polygon, return_all=True, **filters)
        base = cells.rename(columns={"cell_id": "point_id"}) if len(cells) else pd.DataFrame(columns=["point_id", "lat", "lon", "n_pass"])
        extra = stats[~stats["point_id"].isin(base["point_id"])] if len(stats) else pd.DataFrame()
        if len(extra):
            base = pd.concat([base, extra[["point_id", "era5_lat", "era5_lon"]].rename(columns={"era5_lat": "lat", "era5_lon": "lon"})], ignore_index=True)
        df = base.merge(py, on="point_id", how="left")
        if len(stats):
            keep = [c for c in stats.columns if c not in ("lat", "lon", "n_pass") and (c not in df.columns or c == "point_id")]
            df = df.merge(stats[keep], on="point_id", how="left")
        min_cov = filters.get("min_data_coverage")
        n = len(df)
        false = np.zeros(n, bool)
        col = lambda c: df[c] if c in df.columns else pd.Series([None] * n, index=df.index, dtype=object)  # noqa: E731
        ana = col("passes").notna().to_numpy() if "passes" in df.columns else false
        passes = col("passes").fillna(False).astype(bool).to_numpy() if "passes" in df.columns else false
        outside = (~col("in_geography").fillna(True).astype(bool)).to_numpy() if polygon is not None else false
        cov = pd.to_numeric(col("coverage"), errors="coerce").to_numpy(float)
        insuff = ~(cov >= min_cov) if min_cov is not None else false
        has_st = col("max_status").notna().to_numpy()
        failed = ((col("max_status") == "failed") & (col("min_status") == "failed")).to_numpy()
        excl = col("excluded").notna().to_numpy()
        npass0 = (pd.to_numeric(col("n_pass"), errors="coerce").fillna(1) == 0).to_numpy()
        df["status"] = np.select(
            [ana & outside, ana & insuff, ana & passes, ana, has_st & failed, has_st, excl, npass0],
            ["outside_geo", "insufficient", "pass", "fail_era5", "era5_failed", "not_analysed", "excluded", "fails_gwa"],
            default="candidate")
        if bbox:
            w, s_, e, n = bbox
            df = df[(df.lon >= w - 0.25) & (df.lon <= e + 0.25) & (df.lat >= s_ - 0.25) & (df.lat <= n + 0.25)]
        return df

    eval_cache: dict = {}

    def data_version(aid):
        sid, _ = latest_screening()
        n_st = store.q("SELECT COUNT(*) FROM era5_stats WHERE analysis_id=?", [aid]).iloc[0, 0] if aid else 0
        py = store.q("SELECT COUNT(*), MAX(retrieved_utc) FROM era5_point_years").iloc[0].tolist()
        return (sid, int(n_st), str(py))

    def evaluate_cached(*args):
        """evaluate() for the whole region, cached until the filters or the data change (pan/zoom reuse it)."""
        key = (json.dumps(args, default=str), data_version(args[0]))
        df = eval_cache.get(key)
        if df is None:
            df = evaluate(*args)
            eval_cache.clear()
            eval_cache[key] = df
        return df

    def parse_common(analysis_id, height, period, filters, low_threshold, logic, polygon):
        f = json.loads(filters or "{}")
        f = {k: float(v) for k, v in f.items() if v not in (None, "") and k in FILTER_FIELDS}
        poly = json.loads(polygon) if polygon else None
        return analysis_id or latest_analysis(), height, period, f, low_threshold, logic, poly

    @app.get("/api/cells")
    def cells(analysis_id: str | None = None, height: float = 100, period: str = "full", filters: str = "{}",
              low_threshold: float | None = None, logic: str = "and", polygon: str | None = None, bbox: str | None = None,
              agg: float | None = None, format: str = "geojson"):
        """Cell statuses. bbox=[W,S,E,N] limits the cells sent; agg=0.5 (or 1.0) sends blocks of 2x2 (4x4) ERA5 cells
        instead (for zoomed-out views); format=columns sends compact column arrays instead of GeoJSON.
        `counts` always covers the whole region at cell level."""
        args = parse_common(analysis_id, height, period, filters, low_threshold, logic, polygon)
        full = evaluate_cached(*args)
        counts = {k: int(v) for k, v in full["status"].value_counts().items()}
        df = full
        if bbox:
            w, s_, e, n = json.loads(bbox)
            df = df[(df.lon >= w - 0.25) & (df.lon <= e + 0.25) & (df.lat >= s_ - 0.25) & (df.lat <= n + 0.25)]
        if agg and agg > ERA5_HALF * 2:
            df, half = aggregate_blocks(df, agg), agg / 2
            cols = [c for c in BLOCK_COLS if c in df.columns]
        else:
            agg, half = None, ERA5_HALF
            cols = [c for c in CELL_COLS if c in df.columns]
        truncated = len(df) > MAX_CELLS
        df = df.head(MAX_CELLS)
        head = {"counts": counts, "truncated": truncated, "analysis_id": args[0], "agg": agg, "half": half, "n": int(len(df))}
        if format == "columns":
            body = {**head, "lat": _jcol(df["lat"]), "lon": _jcol(df["lon"]), "props": {c: _jcol(df[c]) for c in cols}}
            return Response(json.dumps(body, allow_nan=False, separators=(",", ":")), media_type="application/json")
        props = {c: _jcol(df[c]) for c in cols}
        feats = [{"type": "Feature",
                  "geometry": {"type": "Polygon", "coordinates": [[[lo - half, la - half], [lo + half, la - half], [lo + half, la + half],
                                                                    [lo - half, la + half], [lo - half, la - half]]]},
                  "properties": {c: props[c][i] for c in cols}}
                 for i, (la, lo) in enumerate(zip(df["lat"].tolist(), df["lon"].tolist()))]
        return Response(json.dumps({"type": "FeatureCollection", "features": feats, **head}, allow_nan=False),
                        media_type="application/json")

    @app.get("/api/table")
    def table(analysis_id: str | None = None, height: float = 100, period: str = "full", filters: str = "{}",
              low_threshold: float | None = None, logic: str = "and", polygon: str | None = None, only_pass: bool = True):
        args = parse_common(analysis_id, height, period, filters, low_threshold, logic, polygon)
        df = evaluate_cached(*args)
        if only_pass:
            df = df[df.status == "pass"]
        cols = ["point_id", "location_id", "lat", "lon", "status", "mean_speed_m_s", "mean_pd_w_m2", "weibull_A", "weibull_k",
                "coverage", "frac_below_threshold", "max_low_event_h", "p10_speed", "worst_window_mean_speed_m_s",
                "interannual_cv_speed", "height_method", "dataset_id"]
        out = df[[c for c in cols if c in df.columns]].sort_values("mean_pd_w_m2", ascending=False, na_position="last") if len(df) else df
        return JSONResponse(_clean({"rows": out.head(500).to_dict("records"), "n": int(len(out))}))

    @app.get("/api/export.csv")
    def export(analysis_id: str | None = None, height: float = 100, period: str = "full", filters: str = "{}",
               low_threshold: float | None = None, logic: str = "and", polygon: str | None = None, only_pass: bool = True):
        args = parse_common(analysis_id, height, period, filters, low_threshold, logic, polygon)
        df = evaluate(*args)
        if only_pass:
            df = df[df.status == "pass"]
        meta_cols = dict(analysis_id=args[0], height_m=height, period=period, filters=json.dumps(args[3]),
                         low_threshold_m_s=low_threshold, logic=logic)
        for k, v in meta_cols.items():
            df[k] = v
        first = [c for c in ("point_id", "location_id", "lat", "lon", "status") if c in df.columns]
        df = df[first + [c for c in df.columns if c not in first]]
        buf = io.StringIO()
        df.to_csv(buf, index=False)
        return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv",
                                 headers={"Content-Disposition": "attachment; filename=windres_export.csv"})

    @app.get("/api/location/{point_id}")
    def location(point_id: str, analysis_id: str | None = None, height: float = 100, period: str = "full",
                 low_threshold: float | None = None):
        aid = analysis_id or latest_analysis()
        out: dict = {"point_id": point_id, "analysis_id": aid, "height_m": height, "period": period, "warnings": []}
        cell = store.q("SELECT * FROM screening_cells WHERE cell_id=? ORDER BY screening_id LIMIT 1", [point_id])
        out["screening_cell"] = cell.iloc[0].to_dict() if len(cell) else None
        links = store.q("""SELECT l.*, x.lat, x.lon, x.iso3 FROM location_era5_link l JOIN locations x USING(location_id)
                           WHERE point_id=?""", [point_id])
        out["linked_locations"] = links.to_dict("records")
        if len(links):
            gv = store.q("SELECT layer, height_m, value, gwa_version FROM gwa_point_values WHERE location_id=? ORDER BY layer, height_m",
                         [links.iloc[0]["location_id"]])
            out["gwa_values"] = gv.to_dict("records")
        out["era5_years"] = store.q("SELECT year, status, n_samples, n_expected, dataset_id, backend, message FROM era5_point_years WHERE point_id=? ORDER BY year", [point_id]).to_dict("records")
        if not aid:
            return JSONResponse(_clean(out))
        srow = store.q("SELECT * FROM era5_stats WHERE analysis_id=? AND point_id=? AND height_m=? AND period=?", [aid, point_id, float(height), period])
        if not len(srow):
            out["warnings"].append("No ERA5 statistics for this point/height/period under the selected analysis.")
            return JSONResponse(_clean(out))
        st = json.loads(srow.iloc[0]["stats_json"])
        a = analysis.analysis_config_from_store(store, aid)
        thr = low_threshold if low_threshold is not None else a.low_wind_threshold_m_s
        if abs(thr - a.low_wind_threshold_m_s) > 1e-9:
            st.update(analysis.lowwind_on_demand(store, aid, point_id, height, period, thr))
        out["stats"] = st
        out["dataset_id"] = srow.iloc[0]["dataset_id"]
        ds = store.q("SELECT * FROM datasets WHERE dataset_id IN (SELECT UNNEST(string_split(?, ',')))", [out["dataset_id"]])
        out["datasets"] = ds.to_dict("records")
        if len(ds) and ds["is_synthetic"].any():
            out["warnings"].append("SYNTHETIC stand-in data: not ERA5. For software testing only.")
        if st.get("extrapolated"):
            out["warnings"].append(f"{height:.0f} m is above ERA5's highest wind level (100 m): values are power-law EXTRAPOLATIONS "
                                   f"({st.get('height_method')}). Uncertainty grows with height; see METHODS.md.")
        if (st.get("frac_hours_alpha_fallback") or 0) > 0.1:
            out["warnings"].append(f"{st['frac_hours_alpha_fallback']:.0%} of hours used the fallback shear exponent.")
        if (st.get("frac_hours_height_above_blh") or 0) > 0.2:
            out["warnings"].append(f"Height above ERA5 boundary-layer height in {st['frac_hours_height_above_blh']:.0%} of hours: "
                                   "surface-layer profile assumptions are weak there.")
        if (st.get("coverage") or 0) < 0.99:
            out["warnings"].append(f"Data coverage {st.get('coverage', 0):.1%} (< 99%).")
        if st.get("cube_ratio_fit_emp") and abs(st["cube_ratio_fit_emp"] - 1) > 0.1:
            out["warnings"].append("Weibull fit misrepresents mean V^3 by more than 10%: use the empirical power density.")
        # chart data
        ts = db.get_wind_timeseries(point_id, height, aid)
        v = ts["speed_m_s"].to_numpy()
        fin = np.isfinite(v)
        edges = np.arange(0, max(26.0, float(np.nanmax(v)) + 1 if fin.any() else 26), 1.0)
        hist, _ = np.histogram(v[fin], bins=edges, density=True)
        centres = 0.5 * (edges[1:] + edges[:-1])
        out["histogram"] = {"centres": centres.tolist(), "density": hist.tolist(),
                            "weibull_pdf": weibull.weibull_pdf(centres, st.get("weibull_A", np.nan), st.get("weibull_k", np.nan)).tolist()}
        daily = ts.set_index(pd.to_datetime(ts["time"]))["speed_m_s"].resample("1D").mean()
        out["daily"] = {"t": [d.strftime("%Y-%m-%d") for d in daily.index], "v": daily.round(2).tolist()}
        out["monthly"] = db.monthly(aid, point_id, height).groupby("month")[["mean_speed_m_s", "mean_pd_w_m2"]].mean().reset_index().to_dict("records")
        ev = db.low_wind_events(point_id, height, thr, aid)
        out["top_events"] = ev.sort_values("duration_h", ascending=False).head(10).astype({"start": str, "end": str}).to_dict("records") if len(ev) else []
        out["low_threshold_m_s"] = thr
        return JSONResponse(_clean(out))

    @app.get("/api/jobs")
    def jobs():
        return JSONResponse(_clean(runner.list().astype({"created_utc": str, "finished_utc": str}).to_dict("records")))

    @app.post("/api/jobs")
    def submit(body: dict = Body(...)):
        kind = body.get("kind")
        params = body.get("params", {})
        if kind == "screen" and "criteria" in params:
            params["criteria"] = {k: v for k, v in params["criteria"].items() if v not in (None, "")}
        if kind in ("ingest_era5", "pipeline") and not params.get("confirm"):
            pts = params.get("point_ids") or store.q("SELECT point_id FROM era5_points")["point_id"].tolist()
            todo = analysis.plan_era5(store, pts, cfg.era5.start, cfg.era5.end)
            n = len({p for p, _ in todo})
            if n > cfg.era5.max_points_without_confirm:
                return JSONResponse({"needs_confirmation": True, "estimate": analysis.estimate_era5(n, cfg.era5.start, cfg.era5.end)}, status_code=409)
        try:
            return {"job_id": runner.submit(kind, params)}
        except RuntimeError as exc:
            raise HTTPException(409, str(exc))

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel(job_id: str):
        runner.cancel(job_id)
        return {"ok": True}

    @app.get("/api/estimate")
    def estimate():
        pts = store.q("SELECT point_id FROM era5_points")["point_id"].tolist()
        todo = analysis.plan_era5(store, pts, cfg.era5.start, cfg.era5.end)
        return analysis.estimate_era5(len({p for p, _ in todo}), cfg.era5.start, cfg.era5.end) | {"point_years_to_fetch": len(todo), "backend": cfg.era5.backend}

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    app.state.store = store
    return app


def serve(cfg: AppConfig, host="127.0.0.1", port=8765):
    import uvicorn

    print(f"windres map on http://{host}:{port}  (database: {cfg.db_path})")
    uvicorn.run(create_app(cfg), host=host, port=port, log_level="warning")
