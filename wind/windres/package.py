"""Shareable results package: an offline map website, CSV tables, map images and a README in one folder (+ zip).

    windres package --config config/world_2024.toml [--out DIR] [--cutin 6]

Recipients need only a web browser: the map runs from index.html on their own disk (no server,
no internet; the optional street-map background needs internet).

The cut-in statistics (time at or above the cut-in speed, spells below it) are computed here from the
stored hourly series with the same height conversion and event definition as the analysis
(events.low_wind_events: a spell is a run of consecutive hours with V < cut-in; V == cut-in counts as
reached; missing hours split spells; spells touching the start or end of the record are censored).
"""
from __future__ import annotations

import json
import os
import re
import shutil
import zipfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from . import events, physics
from .analysis import SEASONS, AnalysisConfig, n_workers
from .sources import orography
from .storage import Store, read_raw_dir

SHARE_DIR = Path(__file__).parent / "web" / "share"
CUTIN_HEIGHTS = (40, 100, 200)
TABLE_HEIGHTS = (40, 100, 200, 300, 400)
CHUNK = 200  # points per worker task (few, larger tasks keep the workers busy)


# ----------------------------------------------------------------------------------------------- cut-in statistics
def cutin_point(raw: pd.DataFrame, heights, a: AnalysisConfig, start, end, threshold: float) -> dict:
    """Cut-in statistics of one point (pure function, testable)."""
    raw = raw.copy()
    raw["time"] = pd.to_datetime(raw["time"])
    idx = pd.date_range(pd.Timestamp(start), pd.Timestamp(end) + pd.Timedelta(hours=23), freq="1h")
    raw = raw.set_index("time").reindex(idx).rename_axis("time").reset_index()  # missing hours -> NaN rows
    times = pd.DatetimeIndex(raw["time"])
    out = {}
    for h in heights:
        v = np.asarray(physics.convert_to_height(raw, h, a.shear, a.density).speed, float)
        fin = np.isfinite(v)
        n = int(fin.sum())
        ev = events.low_wind_events(times, v, threshold)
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


def _analysis_config(cfg):
    a = cfg.analysis
    start, end = a.start or cfg.era5.start, a.end or cfg.era5.end
    return AnalysisConfig(**{**asdict(a), "start": start, "end": end, "shear": a.shear, "density": a.density}), start, end


def cutin_table(store: Store, cfg, analysis_id: str, threshold: float = 6.0, heights=CUTIN_HEIGHTS, point_ids=None,
                workers: int | None = None, progress=None) -> pd.DataFrame:
    """Cut-in statistics for every analysed point, cached as Parquet under exports/_cache."""
    cache = store.root / "exports" / "_cache" / f"cutin_{analysis_id}_{threshold:g}_{'-'.join(map(str, heights))}.parquet"
    full_run = point_ids is None
    if full_run and cache.exists():
        return pd.read_parquet(cache)
    a, start, end = _analysis_config(cfg)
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


# ----------------------------------------------------------------------------------------------- tables
def latest_ids(store: Store):
    sid = store.q("SELECT screening_id FROM screening_runs ORDER BY created_utc DESC LIMIT 1")
    aid = store.q("SELECT analysis_id FROM analyses ORDER BY created_utc DESC LIMIT 1")
    return (sid.iloc[0, 0] if len(sid) else None), (aid.iloc[0, 0] if len(aid) else None)


def country_names(store: Store) -> dict:
    """Area code -> name, from the GWA file register ('... Natural Earth BRA (Brazil) ...')."""
    out = {}
    for code, url in store.q("SELECT DISTINCT iso3, resolved_url FROM gwa_files").itertuples(index=False):
        m = re.search(r"Natural Earth (\S+) \((.*?)\) and", str(url or ""))
        out[code] = m.group(2) if m else code
    return out


def results_tables(store: Store, analysis_id: str, screening_id: str, cutin: pd.DataFrame, min_speed: float | None = None,
                   speed_height: float = 100.0):
    """(cells, results): every screened cell with its status, and one wide row per analysed point.
    min_speed: cells whose ERA5 yearly mean speed at speed_height is below it get status 'low_mean_speed'."""
    cells = store.q("SELECT * FROM screening_cells WHERE screening_id=?", [screening_id])
    names = country_names(store)
    cells["country"] = cells["countries"].fillna("").map(lambda s: "; ".join(names.get(c, c) for c in s.split(",") if c))
    st = store.q("""SELECT point_id, height_m, period, mean_speed_m_s, mean_pd_w_m2, weibull_A, weibull_k, coverage,
                           p10_speed, p50_speed,
                           CAST(json_extract(stats_json, '$.mean_rho_kg_m3') AS DOUBLE) AS mean_rho
                    FROM era5_stats WHERE analysis_id=?""", [analysis_id])
    have = set(st["point_id"])
    ex = cells["excluded"]
    fl = st[(st["period"] == "full") & (st["height_m"] == float(speed_height))].set_index("point_id")["mean_speed_m_s"]
    cells["era5_mean_speed_filter_m_s"] = cells["cell_id"].map(fl)
    low = (cells["era5_mean_speed_filter_m_s"] < min_speed).to_numpy() if min_speed else np.zeros(len(cells), bool)
    cells["status"] = np.select(
        [(ex == "sparsely_inhabited").to_numpy(), (cells["n_pass"] == 0).to_numpy(), ex.notna().to_numpy(),
         cells["cell_id"].isin(have).to_numpy() & low, cells["cell_id"].isin(have).to_numpy()],
        ["sparsely_inhabited", "below_gwa_threshold", "small_windy_area", "low_mean_speed", "analysed"], default="not_analysed")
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
    # mean ground elevation of the cell (ERA5 model orography); empty until `windres ingest-elevation` has run
    front["elevation_m"] = np.round(orography.elevation_m(store, front["lat"].to_numpy(float), front["lon"].to_numpy(float)), 1)
    results = pd.concat([front, res.drop(columns="point_id")], axis=1)
    return cells, results


# ----------------------------------------------------------------------------------------------- map definitions
# Shared by the website (written into cells.js) and the map images, so both use the same classes and colours.
RAMPS = {
    "blue": ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"],
    "orange": ["#fde4d6", "#f9c3a3", "#f29f72", "#eb7a47", "#d95926", "#b2431a", "#862f10"],
}


def metric_defs(cutin: float) -> dict:
    c = f"{cutin:g} m/s"
    return {
        "ws": dict(label="Mean wind speed", unit="m/s", heights=list(TABLE_HEIGHTS), bins=[3, 4, 5, 6, 7, 8], ramp="blue",
                   note="Mean of the hourly wind speed over the period."),
        "pd": dict(label="Mean wind power density", unit="W/m²", heights=list(TABLE_HEIGHTS),
                   bins=[50, 100, 150, 200, 300, 400], ramp="blue",
                   note="Mean of 0.5 x air density x speed cubed over the period, with hourly air density."),
        "share": dict(label=f"Time at or above {c}", unit="% of hours", heights=list(CUTIN_HEIGHTS),
                      bins=[5, 15, 25, 35, 45, 55], ramp="blue",
                      note=f"Share of the period's hours with wind speed at or above {c} (turbine cut-in)."),
        "longest": dict(label=f"Longest spell below {c}", unit="days", heights=list(CUTIN_HEIGHTS),
                        bins=[3, 7, 14, 30, 60, 120], ramp="orange",
                        note=f"Longest run of consecutive hours with wind speed below {c} in the period."),
    }


def metric_values(results: pd.DataFrame, metric: str, h: int) -> np.ndarray:
    col = {"ws": f"h{h}_mean_speed_m_s", "pd": f"h{h}_mean_power_density_w_m2", "share": f"h{h}_share_ge_cutin_pct",
           "longest": f"h{h}_longest_below_h"}[metric]
    v = results[col].to_numpy(float)
    return v / 24.0 if metric == "longest" else v


def bin_labels(bins) -> list[str]:
    f = lambda x: f"{x:g}"  # noqa: E731
    return [f"< {f(bins[0])}", *[f"{f(a)}–{f(b)}" for a, b in zip(bins[:-1], bins[1:])], f"≥ {f(bins[-1])}"]


# ----------------------------------------------------------------------------------------------- basemap
def _simplify(pts: np.ndarray, tol: float) -> np.ndarray:
    """Douglas-Peucker on one ring (iterative)."""
    n = len(pts)
    if n < 5:
        return pts
    keep = np.zeros(n, bool)
    keep[0] = keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        s, e = stack.pop()
        if e <= s + 1:
            continue
        a, b = pts[s], pts[e]
        seg = pts[s + 1:e]
        ab = b - a
        L = float(np.hypot(*ab))
        if L > 0:
            d = np.abs(ab[0] * (seg[:, 1] - a[1]) - ab[1] * (seg[:, 0] - a[0])) / L
        else:
            d = np.hypot(seg[:, 0] - a[0], seg[:, 1] - a[1])
        i = int(np.argmax(d))
        if d[i] > tol:
            keep[s + 1 + i] = True
            stack += [(s, s + 1 + i), (s + 1 + i, e)]
    return pts[keep]


def land_rings(boundaries_path, tol: float = 0.02, q: int = 100) -> list[list[np.ndarray]]:
    """Every country of the Natural Earth file as a list of simplified rings (integers, 1/q degree)."""
    import shapefile  # pyshp

    out = []
    with shapefile.Reader(str(boundaries_path)) as r:
        for shp in r.iterShapes():
            geo = shp.__geo_interface__
            polys = [geo["coordinates"]] if geo["type"] == "Polygon" else list(geo["coordinates"])
            rings = []
            for p in polys:
                for ring in p:
                    a = np.round(_simplify(np.asarray(ring, float), tol) * q).astype(np.int64)
                    a = a[np.r_[True, np.any(np.diff(a, axis=0) != 0, axis=1)]]
                    if len(a) >= 4:
                        rings.append(a)
            if rings:
                out.append(rings)
    return out


def land_js(rings_by_country) -> dict:
    """Rings delta-encoded as [x0, y0, dx1, dy1, ...] in 1/100 degree, grouped per country."""
    return {"scale": 100, "countries": [[[int(a[0, 0]), int(a[0, 1]), *np.diff(a, axis=0).ravel().tolist()] for a in rings]
                                        for rings in rings_by_country]}


# ----------------------------------------------------------------------------------------------- website data
def _ints(x, scale=1.0):
    a = np.asarray(pd.to_numeric(pd.Series(x), errors="coerce"), float) * scale
    return [None if not np.isfinite(v) else int(round(v)) for v in a]


def site_data(cells: pd.DataFrame, results: pd.DataFrame, meta: dict) -> dict:
    """Column arrays for the website. Analysed cells come first; their value arrays use the same order."""
    res = results.set_index("point_id")
    order = pd.concat([cells[cells["status"] == "analysed"].sort_values("cell_id"),
                       cells[cells["status"] != "analysed"].sort_values("cell_id")])
    r = res.loc[order[order["status"] == "analysed"]["cell_id"].tolist()]
    names = sorted(set(r["country"].fillna("")))
    cidx = {n: i for i, n in enumerate(names)}
    code = {"analysed": 0, "below_gwa_threshold": 1, "sparsely_inhabited": 2, "not_analysed": 3, "small_windy_area": 4,
            "low_mean_speed": 5}
    d = dict(meta=meta, countries=names,
             ilat=_ints(order["lat"], 4), ilon=_ints(order["lon"], 4), st=[code[s] for s in order["status"]],
             wf=_ints(order["windy_land_share_pct"]),
             sv=_ints(order["era5_mean_speed_filter_m_s"].where(order["status"] == "low_mean_speed"), 100),
             c=[cidx[n] for n in r["country"].fillna("")],
             cov=_ints(r["data_coverage"], 1000), gwa=_ints(r["gwa_mean_speed_windy_part_m_s"], 100),
             area=_ints(r["gwa_area_ge_threshold_km2"]), pop=_ints(r["population_per_km2"], 10),
             ws={}, pd={}, wa={}, wk={}, ci={}, season={})
    for h in TABLE_HEIGHTS:
        d["ws"][h] = _ints(r[f"h{h}_mean_speed_m_s"], 100)
        d["pd"][h] = _ints(r[f"h{h}_mean_power_density_w_m2"])
        d["wa"][h] = _ints(r[f"h{h}_weibull_A_m_s"], 100)
        d["wk"][h] = _ints(r[f"h{h}_weibull_k"], 100)
    t0 = pd.Timestamp(meta["period_start"])
    for h in CUTIN_HEIGHTS:
        p = f"h{h}_"
        start = pd.to_datetime(r[p + "longest_below_start"], errors="coerce")
        d["ci"][h] = dict(valid=_ints(r[p + "valid_hours"]), ge=_ints(r[p + "hours_ge_cutin"]),
                          l1=_ints(r[p + "longest_below_h"]), l2=_ints(r[p + "second_longest_below_h"]),
                          l3=_ints(r[p + "third_longest_below_h"]),
                          ls=_ints((start - t0) / pd.Timedelta(hours=1)),
                          lc=[int(bool(x)) for x in r[p + "longest_below_censored"].fillna(False)],
                          n=_ints(r[p + "n_spells_below"]), n24=_ints(r[p + "n_spells_below_ge_24h"]),
                          n72=_ints(r[p + "n_spells_below_ge_72h"]), mean=_ints(r[p + "mean_spell_below_h"], 10))
        d["season"][h] = {s: _ints(r[f"h{h}_mean_speed_{s}_m_s"], 100) for s in SEASONS}
    return d


def _write_js(path: Path, var: str, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"window.{var}=")
        json.dump(obj, f, separators=(",", ":"), allow_nan=False, ensure_ascii=False)
        f.write(";\n")


# ----------------------------------------------------------------------------------------------- map images
def _font(size, bold=False):
    from PIL import ImageFont

    names = ["segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"] if bold else ["segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"]
    dirs = [Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts", Path("/usr/share/fonts/truetype/dejavu"), Path("/Library/Fonts")]
    for name in names:
        for d in dirs:
            if (d / name).exists():
                return ImageFont.truetype(str(d / name), size)
    return ImageFont.load_default(size=size)


def below_text(meta) -> str:
    t = f"{meta['gwa_threshold']:g} m/s at {meta.get('gwa_level', 100):g} m in the wind atlas"
    if meta.get("min_share"):
        return f"Not analysed: less than {100 * meta['min_share']:g} % of the land reaches {t}"
    return f"Not analysed: no spot reaches {t}"


def _hex(c):
    return tuple(int(c[i:i + 2], 16) for i in (1, 3, 5))


IMG = dict(sea="#eef1f3", land="#dedbd3", below="#bdb9ae", sparse="#ebe8e1", hatch="#c4c0b5", border="#6e6c66",
           page="#fcfcfb", ink="#0b0b0b", ink2="#52514e", muted="#78766f")
LAT_MAX, LAT_MIN = 57.0, -57.0


def render_map(cells, results, land, metric, h, md, meta, path, px_per_deg=20, ss=2):
    """World map image (PNG) of one metric at one height: land, screened cells by status, analysed cells by class."""
    from PIL import Image, ImageChops, ImageDraw

    S = px_per_deg * ss
    W, H = int(360 * S), int((LAT_MAX - LAT_MIN) * S)
    img = Image.new("RGB", (W, H), _hex(IMG["sea"]))
    dr = ImageDraw.Draw(img)

    def box(la, lo, half=0.125):
        x0, y0 = (lo - half + 180.0) * S, (LAT_MAX - la - half) * S
        return [x0, y0, max(x0, (lo + half + 180.0) * S - 1), max(y0, (LAT_MAX - la + half) * S - 1)]

    polys = [[((x / 100 + 180.0) * S, (LAT_MAX - y / 100) * S) for x, y in ring] for rings in land for ring in rings]
    for p in polys:
        dr.polygon(p, fill=_hex(IMG["land"]))
    sparse = cells[cells["status"] == "sparsely_inhabited"]
    below = cells[cells["status"].isin(["below_gwa_threshold", "small_windy_area", "not_analysed"])]
    for la, lo in zip(below["lat"].to_numpy(), below["lon"].to_numpy()):
        dr.rectangle(box(la, lo), fill=_hex(IMG["below"]))
    mask = Image.new("L", (W, H), 0)
    mdraw = ImageDraw.Draw(mask)
    for la, lo in zip(sparse["lat"].to_numpy(), sparse["lon"].to_numpy()):
        dr.rectangle(box(la, lo), fill=_hex(IMG["sparse"]))
        mdraw.rectangle(box(la, lo), fill=255)
    lows = cells[cells["status"] == "low_mean_speed"]
    for la, lo in zip(lows["lat"].to_numpy(), lows["lon"].to_numpy()):
        x0, y0, x1, y1 = box(la, lo)
        dr.rectangle([x0, y0, x1, y1], fill=_hex(IMG["sparse"]))
        step = max(2, int(S * 0.0625))
        for yy in range(int(y0) + step // 2, int(y1), step):
            for xx in range(int(x0) + step // 2, int(x1), step):
                dr.rectangle([xx, yy, xx + max(1, ss), yy + max(1, ss)], fill=_hex(IMG["border"]))
    hatch = Image.new("L", (W, H), 0)
    hd = ImageDraw.Draw(hatch)
    for k in range(-H, W, 7 * ss):
        hd.line([(k, H), (k + H, 0)], fill=255, width=ss)
    img.paste(Image.new("RGB", (W, H), _hex(IMG["hatch"])), (0, 0), ImageChops.multiply(hatch, mask))
    ramp = [_hex(x) for x in RAMPS[md["ramp"]]]
    vals = metric_values(results, metric, h)
    cls = np.digitize(vals, md["bins"])
    for la, lo, k, v in zip(results["lat"].to_numpy(), results["lon"].to_numpy(), cls, vals):
        if np.isfinite(v):
            dr.rectangle(box(la, lo), fill=ramp[int(k)])
    for p in polys:
        dr.line(p + [p[0]], fill=_hex(IMG["border"]), width=1)
    img = img.reduce(ss)

    mw, mh = img.size
    pad, top, bottom = 60, 200, 250
    page = Image.new("RGB", (mw + 2 * pad, mh + top + bottom), _hex(IMG["page"]))
    page.paste(img, (pad, top))
    d = ImageDraw.Draw(page)
    d.text((pad, 40), f"{md['label']} at {h} m above ground, {meta['year']}", font=_font(66, True), fill=_hex(IMG["ink"]))
    sub = (f"{meta['region']}. ERA5 hourly reanalysis, 0.25° cells (about 28 km). "
           + ("Heights above 100 m are extrapolated from 10 m and 100 m (hourly power law). " if h > 100 else "")
           + ("40 m is interpolated between ERA5's 10 m and 100 m winds (logarithmic profile). " if h < 100 else "") + md["note"])
    d.text((pad, 128), sub, font=_font(34), fill=_hex(IMG["ink2"]))
    f, fb = _font(32), _font(32, True)
    y = top + mh + 36
    d.text((pad, y), md["unit"], font=fb, fill=_hex(IMG["ink"]))
    x = pad + int(d.textlength(md["unit"], font=fb)) + 40
    for col, lab in zip(RAMPS[md["ramp"]], bin_labels(md["bins"])):
        d.rectangle([x, y + 2, x + 56, y + 38], fill=_hex(col))
        d.text((x + 68, y), lab, font=f, fill=_hex(IMG["ink2"]))
        x += 68 + int(d.textlength(lab, font=f)) + 48
    y += 66
    x = pad
    items = [("below", below_text(meta)), ("sparse", f"Not analysed: fewer than {meta['min_pop_density']:g} person per km²")]
    if meta.get("min_era5_speed"):
        items.append(("dots", f"Removed: ERA5 mean speed at {meta['era5_filter_height']:g} m below {meta['min_era5_speed']:g} m/s"))
    for kind, text in items:
        sw = Image.new("RGB", (57, 37), _hex(IMG["sparse" if kind == "dots" else kind]))
        if kind == "dots":
            sd = ImageDraw.Draw(sw)
            for yy in range(4, 37, 8):
                for xx in range(4, 57, 8):
                    sd.rectangle([xx, yy, xx + 2, yy + 2], fill=_hex(IMG["border"]))
        if kind == "sparse":
            sd = ImageDraw.Draw(sw)
            for k in range(-37, 57, 7):
                sd.line([(k, 37), (k + 37, 0)], fill=_hex(IMG["hatch"]), width=2)
        page.paste(sw, (x, y + 2))
        d.text((x + 68, y), text, font=f, fill=_hex(IMG["ink2"]))
        x += 68 + int(d.textlength(text, font=f)) + 60
    d.text((pad, y + 78), meta["credits"], font=_font(26), fill=_hex(IMG["muted"]))
    page.save(path, optimize=True)
    return page


# ----------------------------------------------------------------------------------------------- package
MAPS = [("ws", 40), ("ws", 100), ("ws", 200), ("ws", 300), ("ws", 400), ("pd", 100), ("share", 40), ("share", 100),
        ("share", 200), ("longest", 40), ("longest", 100), ("longest", 200)]


def build(store: Store, cfg, out_dir=None, cutin: float = 6.0, progress=None, images: bool = True, zip_it: bool = True) -> dict:
    """Write the results package (website, tables, map images, README) and zip it."""
    say = progress or (lambda f, m: None)
    sid, aid = latest_ids(store)
    if not sid or not aid:
        raise RuntimeError("run screening and analysis first")
    label = cfg.analysis.label or "results"
    out = Path(out_dir) if out_dir else store.root / "exports" / f"windres_{label}"
    if out.exists():
        try:
            shutil.rmtree(out)
        except PermissionError as e:
            raise RuntimeError(f"{out} cannot be replaced because a file in it is open in another program "
                               f"({Path(getattr(e, 'filename', '') or '').name}). Close it, or choose another folder with --out.") from e
    (out / "data").mkdir(parents=True)
    say(0.02, "cut-in statistics")
    ci = cutin_table(store, cfg, aid, cutin, progress=lambda f, m: say(0.02 + 0.3 * f, m))
    say(0.33, "tables")
    rcfg = getattr(cfg, "results", None)
    min_speed = getattr(rcfg, "min_mean_speed_m_s", None)
    speed_h = float(getattr(rcfg, "mean_speed_height_m", 100.0) or 100.0)
    cells, results = results_tables(store, aid, sid, ci, min_speed, speed_h)
    crit = json.loads(store.q("SELECT criteria_json FROM screening_runs WHERE screening_id=?", [sid]).iloc[0, 0] or "{}")
    a, start, end = _analysis_config(cfg)
    y0, y1 = pd.Timestamp(start).year, pd.Timestamp(end).year
    year = y0 if y0 == y1 else f"{y0}–{y1}"          # in titles and texts
    year_file = y0 if y0 == y1 else f"{y0}-{y1}"     # in file names (plain hyphen)
    region = cfg_region_text(cfg)
    credits = ("Data: ERA5 (Copernicus Climate Change Service, ECMWF) · Global Wind Atlas 4 (DTU, CC BY 4.0) · "
               "GHS-POP and GHS-LAND (European Commission JRC, CC BY 4.0) · Natural Earth boundaries (public domain).")
    meta = dict(year=year, year_file=year_file, n_years=y1 - y0 + 1, region=region, period_start=str(pd.Timestamp(start)), period_end=str(pd.Timestamp(end)),
                cutin=float(cutin), heights=list(TABLE_HEIGHTS), cutin_heights=list(CUTIN_HEIGHTS),
                gwa_threshold=float(crit.get("crit", {}).get("min_ws") or cfg.screening.min_mean_speed_m_s or 0),
                min_share=float(crit.get("crit", {}).get("min_share") or 0),
                gwa_level=float(crit.get("crit", {}).get("scale_to") or crit.get("crit", {}).get("height") or 100),
                gwa_file_height=float(crit.get("crit", {}).get("height") or 100),
                min_era5_speed=float(min_speed or 0), era5_filter_height=speed_h,
                n_low_speed=int((cells["status"] == "low_mean_speed").sum()),
                min_pop_density=float((crit.get("population") or {}).get("min_density")
                                      or cfg.screening.min_population_density_per_km2 or 0),
                n_cells=int(len(cells)), n_analysed=int((cells["status"] == "analysed").sum()),
                analysis_id=aid, screening_id=sid, shear=a.shear.method, density=a.density.method,
                metrics=metric_defs(cutin), ramps=RAMPS, credits=credits,
                generated=pd.Timestamp.now().strftime("%Y-%m-%d"))
    # tables
    results.to_csv(out / "data" / f"wind_results_{year_file}.csv", index=False, float_format="%.4g")
    cols = ["cell_id", "lat", "lon", "west", "south", "east", "north", "country", "status", "n_gwa_pixels", "n_pass",
            "pass_area_km2", "windy_land_share_pct", "gwa_ws_mean_all", "gwa_ws_mean_pass", "gwa_ws_max", "population",
            "land_area_km2", "era5_mean_speed_filter_m_s",
            "pop_density_per_km2"]
    cells[cols].rename(columns={"n_pass": "n_gwa_pixels_ge_threshold", "pass_area_km2": "gwa_area_ge_threshold_km2",
                                "gwa_ws_mean_all": "gwa_mean_speed_m_s", "gwa_ws_mean_pass": "gwa_mean_speed_windy_part_m_s",
                                "gwa_ws_max": "gwa_max_speed_m_s", "pop_density_per_km2": "population_per_km2"}) \
        .to_csv(out / "data" / f"screened_cells_{year_file}.csv", index=False, float_format="%.4g")
    data_dictionary(cutin, meta).to_csv(out / "data" / "data_dictionary.csv", index=False)
    # website
    say(0.4, "website")
    shutil.copytree(SHARE_DIR, out / "map", ignore=shutil.ignore_patterns("README*"))
    boundaries = Path(cfg.region.boundaries) if cfg.region.boundaries else None
    if boundaries is not None and not boundaries.is_absolute():
        boundaries = store.root / boundaries
    land = land_rings(boundaries) if boundaries is not None and boundaries.exists() else []
    _write_js(out / "map" / "data" / "land.js", "WR_LAND", land_js(land))
    _write_js(out / "map" / "data" / "cells.js", "WR_CELLS", site_data(cells, results, meta))
    (out / "Open the map.html").write_text(
        '<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="0; url=map/index.html">'
        '<title>Wind map</title><a href="map/index.html">Open the map</a>\n', encoding="utf-8")
    # images
    files = []
    if images:
        (out / "images").mkdir()
        pages = []
        for k, (m, h) in enumerate(MAPS):
            say(0.45 + 0.45 * k / len(MAPS), f"map image {m} {h} m")
            p = out / "images" / f"{k + 1:02d}_{m}_{h}m.png"
            pages.append(render_map(cells, results, land, m, h, meta["metrics"][m], meta, p))
            files.append(p.name)
        pdf = [pg.convert("RGB").resize((pg.width // 2, pg.height // 2)) for pg in pages]
        pdf[0].save(out / "images" / f"wind_maps_{year_file}.pdf", save_all=True, append_images=pdf[1:], resolution=150, quality=92)
    say(0.92, "README")
    (out / "README.md").write_text(readme(meta, cells, results, files), encoding="utf-8")
    zip_path = None
    if zip_it:
        zip_path = out.with_suffix(".zip")
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            for f in sorted(out.rglob("*")):
                if f.is_file():
                    z.write(f, Path(out.name) / f.relative_to(out))
    say(1.0, "done")
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    return dict(folder=str(out), zip=str(zip_path) if zip_path else None, folder_mb=round(size / 1e6, 1),
                zip_mb=round(zip_path.stat().st_size / 1e6, 1) if zip_path else None, n_analysed=meta["n_analysed"],
                n_cells=meta["n_cells"], images=files)


def cfg_region_text(cfg) -> str:
    r = cfg.region
    order = ["Africa", "Asia", "South America", "Central America", "Caribbean", "Oceania", "Seven seas (open ocean)"]
    nice = {"Seven seas (open ocean)": "ocean islands", "Central America": "Central America with Mexico",
            "Caribbean": "the Caribbean"}
    parts = list(r.continents or []) + list(r.subregions or [])
    parts = sorted(parts, key=lambda p: order.index(p) if p in order else len(order))
    parts = [nice.get(p, p) for p in parts]
    if not parts:
        return ", ".join(r.countries or [])
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


DICT_ROWS = [
    ("point_id", "", "ERA5 grid cell id (e5_<lat index>_<lon index>)"),
    ("lat, lon", "degrees", "Centre of the 0.25 degree ERA5 grid cell (WGS84)"),
    ("country", "", "Country or territory the cell lies in (Natural Earth); several if the cell spans a border"),
    ("gwa_mean_speed_windy_part_m_s", "m/s", "Global Wind Atlas mean speed at the screening height over the part of the cell at or above the screening threshold (250 m pixels)"),
    ("gwa_mean_speed_m_s, gwa_max_speed_m_s", "m/s", "Global Wind Atlas mean and maximum speed at the screening height over the cell's land (screened_cells file)"),
    ("gwa_area_ge_threshold_km2", "km2", "Land area of the cell where the Global Wind Atlas speed at the screening height is at or above the screening threshold"),
    ("gwa_windy_land_share_pct", "%", "Share of the cell's land where the Global Wind Atlas speed at the screening height is at or above the screening threshold"),
    ("era5_mean_speed_filter_m_s", "m/s", "ERA5 mean speed over the period used by the results filter (screened_cells file)"),
    ("population_per_km2", "people/km2", "Population density of the cell's land (GHS-POP 2025)"),
    ("h{H}_mean_speed_m_s", "m/s", "Mean of the hourly wind speed at height H over the period"),
    ("elevation_m", "m", "Mean ground elevation of the cell above sea level: ERA5 model orography (average over the 0.25 degree cell, not a local elevation)"),
    ("h{H}_mean_power_density_w_m2", "W/m2", "Mean wind power density 0.5*rho*V^3 at height H (hourly air density)"),
    ("h{H}_mean_air_density_kg_m3", "kg/m3", "Mean of the hourly air density at height H above the ground (ERA5 surface pressure and 2 m temperature, standard lapse rate)"),
    ("h{H}_weibull_A_m_s, h{H}_weibull_k", "m/s, -", "Weibull scale and shape fitted to the hourly speeds (maximum likelihood)"),
    ("h{H}_p10_speed_m_s, h{H}_p50_speed_m_s", "m/s", "10th percentile and median of the hourly speed"),
    ("data_coverage", "0-1", "Share of the period's hours with valid data at 100 m"),
    ("h{H}_mean_speed_{DJF|MAM|JJA|SON}_m_s", "m/s", "Seasonal mean speed (Dec-Feb, Mar-May, Jun-Aug, Sep-Nov)"),
    ("h{H}_valid_hours", "h", "Hours with valid data at height H"),
    ("h{H}_hours_ge_cutin", "h", "Hours with speed at or above the cut-in speed at height H"),
    ("h{H}_share_ge_cutin_pct", "%", "hours_ge_cutin / valid_hours x 100: how often the cut-in speed is reached"),
    ("h{H}_longest_below_h", "h", "Longest spell of consecutive hours below the cut-in speed"),
    ("h{H}_second_longest_below_h, h{H}_third_longest_below_h", "h", "Second and third longest spells below the cut-in speed"),
    ("h{H}_longest_below_start, h{H}_longest_below_end", "UTC", "First and last hour of the longest spell"),
    ("h{H}_longest_below_censored", "true/false", "The longest spell touches the start or end of the record (or a data gap), so it may really be longer"),
    ("h{H}_n_spells_below", "count", "Number of spells below the cut-in speed"),
    ("h{H}_n_spells_below_ge_24h, h{H}_n_spells_below_ge_72h", "count", "Spells below the cut-in speed lasting at least 24 h / 72 h"),
    ("h{H}_mean_spell_below_h", "h", "Mean length of the spells below the cut-in speed"),
]


def data_dictionary(cutin: float, meta: dict | None = None) -> pd.DataFrame:
    df = pd.DataFrame(DICT_ROWS, columns=["column", "unit", "description"])
    if meta:
        lvl = f"{meta['gwa_level']:g} m" + (f" (estimated from the {meta['gwa_file_height']:g} m atlas)" if meta["gwa_level"] != meta["gwa_file_height"] else "")
        df["description"] = df["description"].str.replace("the screening height", lvl, regex=False)
        if meta.get("min_era5_speed"):
            df["description"] = df["description"].str.replace("used by the results filter",
                                                              f"at {meta['era5_filter_height']:g} m, used by the results filter", regex=False)
    df["description"] = df["description"].str.replace("the cut-in speed", f"the cut-in speed ({cutin:g} m/s)", regex=False)
    df["notes"] = np.where(df["column"].str.contains("{H}", regex=False),
                           np.where(df["column"].str.contains("cutin|below|DJF", regex=True), "H = 40, 100, 200",
                                    "H = 40, 100, 200, 300, 400"), "")
    return df


def readme(meta: dict, cells: pd.DataFrame, results: pd.DataFrame, images: list[str]) -> str:
    c = meta["cutin"]
    yr = meta["year"]
    yf = meta.get("year_file", yr)
    one_year = (f"- {meta.get('n_years')} years ({yr}) are shown. A longer period can still differ by a few percent."
                if meta.get("n_years", 1) > 1 else f"- One year ({yr}) is shown. Wind varies from year to year by several percent.")
    n_below = int((cells["status"] == "below_gwa_threshold").sum())
    n_small = int((cells["status"] == "small_windy_area").sum())
    lvl = f"{meta['gwa_level']:g} m"
    share_line = (f"3. Cells where less than {100 * meta['min_share']:g} % of the land reaches {meta['gwa_threshold']:g} m/s "
                  f"at {lvl} in the\n   Global Wind Atlas were not analysed ({n_small:,} cells, also grey).\n"
                  if meta.get("min_share") else "")
    nxt = 4 if share_line else 3
    low_line = (f"{nxt}. Cells whose ERA5 mean speed at {meta['era5_filter_height']:g} m in {yr} is below "
                f"{meta['min_era5_speed']:g} m/s were removed after the analysis\n   ({meta['n_low_speed']:,} cells, dotted on the map).\n"
                if meta.get("min_era5_speed") else "")
    est = ""
    a_col, b_col = f"h{meta['gwa_level']:g}_mean_speed_m_s", f"h{meta['gwa_file_height']:g}_mean_speed_m_s"
    ratio_txt = "per cell"
    if a_col in results and b_col in results and len(results):
        q = np.nanpercentile(results[a_col] / results[b_col], [5, 95])
        ratio_txt = f"{q[0]:.2f} to {q[1]:.2f} for 90 % of the cells"
    if meta["gwa_level"] != meta["gwa_file_height"]:
        est = (f"\nThe wind atlas was downloaded at {meta['gwa_file_height']:g} m only. Its {lvl} values are estimated: each "
               f"250 m pixel's {meta['gwa_file_height']:g} m speed is multiplied by its cell's ratio of ERA5 mean speed at "
               f"{lvl} to {meta['gwa_file_height']:g} m at the time of the screening\n(in these results: {ratio_txt}). Cells without ERA5 data use the "
               f"1/7 power law ({(meta['gwa_level'] / meta['gwa_file_height']) ** (1 / 7):.2f}).\n")
    n_sparse = int((cells["status"] == "sparsely_inhabited").sum())
    ws = {h: results[f"h{h}_mean_speed_m_s"].mean() for h in TABLE_HEIGHTS}
    sh = {h: results[f"h{h}_share_ge_cutin_pct"].median() for h in CUTIN_HEIGHTS}
    lo = {h: results[f"h{h}_longest_below_h"].median() / 24 for h in CUTIN_HEIGHTS}
    img_lines = "\n".join(f"  - images/{n}" for n in images)
    return f"""# Wind resource {yr}: {meta['region']}

Hourly wind conditions for {meta['n_analysed']:,} locations (0.25 degree grid cells, about 28 x 28 km) in {yr},
at 40, 100, 200, 300 and 400 m above ground, including how often a turbine cut-in speed of {c:g} m/s is reached
and how long the calm spells below it last.

## How to open it

1. Unzip the whole folder (the map does not work from inside the zip).
2. Double-click **Open the map.html** (or map/index.html). It opens in your web browser.
   No installation and no internet connection are needed. Tick "Street map" in the map
   to show a street map underneath; that background needs internet.
3. The tables in data/ open in Excel or any spreadsheet program.

## What is in the folder

- **Open the map.html**: interactive map. Choose what to show (mean wind speed, power density,
  time at or above {c:g} m/s, longest spell below {c:g} m/s) and the height. Zoomed out, the map shows
  0.5 degree blocks (the average of their cells); zoom in for single cells. Click a cell for all its numbers.
- **data/wind_results_{yf}.csv**: one row per analysed location ({meta['n_analysed']:,} rows), all numbers.
- **data/screened_cells_{yf}.csv**: all {meta['n_cells']:,} screened cells with their status and screening values.
- **data/data_dictionary.csv**: what every column means, with units.
- **images/**: map images (PNG, 7,300 px wide) for slides and reports, and all of them in one PDF:
{img_lines}

## What the numbers mean

- **Mean wind speed / power density**: mean of the hourly values at that height over {yr}.
- **Time at or above {c:g} m/s**: share of the hours of {yr} in which the wind speed at that height is at least
  {c:g} m/s (the cut-in speed, where a turbine starts producing). Given for 40 m, 100 m and 200 m.
- **Longest spell below {c:g} m/s**: the longest run of consecutive hours with wind speed below {c:g} m/s.
  The 2nd and 3rd longest spells and the number of spells lasting at least 24 h and 72 h are also given.
  A spell that runs into the start or end of {yr} is cut there and marked as censored (it may really be longer).
  Given for 40 m, 100 m and 200 m.

Across the analysed locations: mean wind speed {ws[40]:.1f} m/s at 40 m, {ws[100]:.1f} m/s at 100 m,
{ws[200]:.1f} m/s at 200 m, {ws[300]:.1f} m/s at 300 m and {ws[400]:.1f} m/s at 400 m. The median location reaches
{c:g} m/s in {sh[40]:.0f} % of the hours at 40 m, {sh[100]:.0f} % at 100 m and {sh[200]:.0f} % at 200 m; its longest
spell below {c:g} m/s lasts {lo[40]:.0f} days at 40 m, {lo[100]:.0f} days at 100 m and {lo[200]:.0f} days at 200 m.

## Which locations are included

The region was screened with the Global Wind Atlas (250 m resolution) and population data:

1. Cells with fewer than {meta['min_pop_density']:g} person per km² were not analysed ({n_sparse:,} cells, hatched).
2. Cells where no land reaches {meta['gwa_threshold']:g} m/s at {lvl} in the Global Wind Atlas were not analysed
   ({n_below:,} cells, grey on the map).
{share_line}{low_line}{nxt + (1 if low_line else 0)}. The remaining {meta['n_analysed']:,} cells are in the results (hourly ERA5 data for {yr}).
{est}

The map colours and the table give ERA5's average over the whole 28 km cell. It is usually lower than the wind
atlas value of the windy part: it includes the less windy parts of the cell, and ERA5 smooths out hills and
ridges. The columns gwa_mean_speed_windy_part_m_s and gwa_windy_land_share_pct give the wind atlas speed of
the windy part and how much of the cell's land it covers.

## Method in short

- **Wind data**: ERA5 reanalysis (ECMWF), hourly, 0.25 degree grid, wind at 10 m and 100 m, temperature and
  pressure at the surface.
- **Heights**: 100 m is ERA5's own level. 40 m is interpolated every hour between ERA5's 10 m and 100 m winds
  (logarithmic profile). 200, 300 and 400 m are extrapolated with a power law whose exponent is
  computed every hour from the 10 m and 100 m winds (hours with an implausible exponent, outside -0.2 to 0.8, use
  the location's median exponent instead). Treat these heights as estimates; no measurement above 100 m is used.
- **Air density**: from surface pressure and temperature, reduced with height (dry air).
- **Spells**: hours with missing data split spells. A speed exactly equal to {c:g} m/s counts as reached.

## Limitations

- A 0.25 degree cell is about 28 km wide. ERA5 smooths hills, ridges and coasts, so it usually
  **underestimates** the best sites inside a cell. The Global Wind Atlas column shows the local potential at
  250 m resolution; use both together.
{one_year}
- Values above 100 m are extrapolations, not measurements.
- This is a resource screening, not a yield assessment: turbine power curves, losses, wakes, grid access, land
  use and protected areas are not considered.

## Sources and licences

When you share or publish these results, credit the sources:

- ERA5: Hersbach et al. (2023), ERA5 hourly data on single levels, Copernicus Climate Change Service (C3S)
  Climate Data Store. "Contains modified Copernicus Climate Change Service information {yr}. Neither the European
  Commission nor ECMWF is responsible for any use that may be made of the Copernicus information or data it contains."
  Accessed through the Google ERA5 analysis-ready cloud copy.
- Global Wind Atlas 4.0, DTU Wind and Energy Systems and the World Bank Group, CC BY 4.0.
- GHS-POP R2023A (2025) and GHS-LAND, European Commission Joint Research Centre, CC BY 4.0.
- Natural Earth 1:10m admin-0 boundaries, public domain. Boundaries are for orientation only.
- Map software: Leaflet 1.9.4 (BSD-2-Clause, licence in map/lib). Optional street map: © OpenStreetMap contributors.

Generated {meta['generated']} with windres (analysis {meta['analysis_id']}, screening {meta['screening_id']}).
"""
