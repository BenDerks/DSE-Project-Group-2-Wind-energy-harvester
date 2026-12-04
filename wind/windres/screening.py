"""Stage 1: GWA pixel screening and aggregation into ERA5-cell candidate areas.

Entities (see docs/DATA_DICTIONARY.md):
  GWA source pixel        0.0025 deg pixel of a GWA layer
  screening cell          the 0.25 deg ERA5 grid cell (centred on an ERA5 grid point) containing pixels
  candidate area          the passing GWA pixels inside one screening cell
  representative coord.   passing pixel with the highest GWA mean speed in that cell (location_id gwa_*)
  ERA5 source grid point  centre of the cell; ONE chronology shared by every location in the cell

Countries are processed one at a time: each country's pixels are reduced to per-cell sums, counts and
maxima, and the partial results are then stitched into one cell table (cells on a border combine the
pixels of every country they touch). Memory therefore scales with the largest country, not the region.

Optional population filter (sources/population.py): GWA pixels over water are dropped (land_only),
and cells whose population density is below a threshold are kept on the map but marked
excluded = 'sparsely_inhabited' and are not ERA5 candidates.

Optional windy-area filter (criteria key min_share, config screening.min_windy_share): cells where less than
this share of the GWA land pixels passes the criteria are marked excluded = 'small_windy_area'.
"""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache

import numpy as np
import pandas as pd

from .grid import ERA5_RES_DEG, cell_padded_bbox, era5_index, era5_point_id, haversine_km, pixel_area_km2
from .sources import gwa
from .sources import population as popsrc
from .storage import Store, utcnow

CRIT_LAYERS = {
    "ws": "wind-speed",
    "pd": "power-density",
    "A": "combined-Weibull-A",
    "k": "combined-Weibull-k",
}
RES_DEG = 0.0025
EXCLUDED_SPARSE = "sparsely_inhabited"
EXCLUDED_SMALL = "small_windy_area"
CELL_KEYS = ("logic", "height", "min_share", "scale_to")  # criteria that are not pixel-layer thresholds


def normalise_criteria(c: dict) -> dict:
    keep = {}
    for key in ("min_ws", "max_ws", "min_pd", "max_pd", "min_A", "max_A", "min_k", "max_k"):
        v = c.get(key)
        if v not in (None, ""):
            keep[key] = float(v)
    keep["logic"] = (c.get("logic") or "and").lower()
    keep["height"] = int(c.get("height", 100))
    if c.get("min_share") not in (None, "", 0):  # only when used, so earlier screening ids are unchanged
        keep["min_share"] = float(c["min_share"])
    if c.get("scale_to") not in (None, "", 0):  # GWA speeds scaled to this height (see scale_grid)
        keep["scale_to"] = float(c["scale_to"])
    return keep


def normalise_population(p: dict | None) -> dict | None:
    """Population/land filter settings, or None when the filter is off."""
    if not p:
        return None
    land_only = bool(p.get("land_only"))
    md = p.get("min_density")
    md = None if md in (None, "") else float(md)
    if not land_only and md is None:
        return None
    return {"land_only": land_only, "min_density": md, "pop_raster": str(p.get("pop_raster") or ""),
            "land_raster": str(p.get("land_raster") or "")}


@lru_cache(maxsize=8)  # small: a continent has >100 country layers of up to ~60 M pixels each
def _read_layer(path: str, bbox: tuple | None):
    r = gwa.GwaRaster(path, bbox=bbox)
    arr = r.read()
    lon, lat = r.lonlat()
    b = r.bounds
    r.close()
    return arr, lon, lat, b


def layer_array(store: Store, iso3: str, layer: str, height: int, bbox=None):
    p = gwa.file_path(store, iso3, layer, height)
    if not p.exists():
        return None
    return _read_layer(str(p), tuple(bbox) if bbox else None)


def pixel_mask(store: Store, iso3: str, crit: dict, bbox=None):
    """Return (pass_mask, valid_mask, ws, lon, lat, bounds, missing_layers) for one country file."""
    h = crit["height"]
    base = layer_array(store, iso3, "wind-speed", h, bbox)
    if base is None:
        return None
    ws, lon, lat, b = base
    valid = np.isfinite(ws)
    conds = []
    missing = []
    for key, val in crit.items():
        if key in CELL_KEYS:
            continue
        bound, short = key.split("_", 1)
        layer = CRIT_LAYERS[short]
        arr = ws if layer == "wind-speed" else (layer_array(store, iso3, layer, h, bbox) or (None,))[0]
        if arr is None:
            missing.append(f"{layer}@{h}m")
            continue
        conds.append(arr >= val if bound == "min" else arr <= val)
    if not conds:
        passed = valid.copy()
    elif crit["logic"] == "or":
        passed = np.logical_or.reduce(conds) & valid
    else:
        passed = np.logical_and.reduce(conds) & valid
    return passed, valid, ws, lon, lat, b, missing


def screening_id(region: str, countries, crit: dict, bbox, pop: dict | None = None) -> str:
    d = {"r": region, "c": sorted(countries), "crit": crit, "bbox": bbox}
    if pop:  # only when used, so ids of screenings without the filter are unchanged
        d["pop"] = {k: pop[k] for k in ("land_only", "min_density")}
    blob = json.dumps(d, sort_keys=True)
    return "sc_" + hashlib.sha256(blob.encode()).hexdigest()[:10]


# ------------------------------------------------------------------ population grid
@lru_cache(maxsize=2)
def _population_grid(pop_path: str, land_path: str, bbox: tuple):
    return popsrc.PopulationGrid(pop_path, land_path, bbox)


def population_grid(store: Store, countries, pop: dict, bbox=None):
    """PopulationGrid covering all GWA files of `countries` (whole ERA5 cells), clipped to bbox."""
    files = gwa.available_files(store)
    files = files[files["iso3"].isin([c.upper() for c in countries])]
    if not len(files):
        return None
    w, s, e, n = files["west"].min(), files["south"].min(), files["east"].max(), files["north"].max()
    if bbox:
        w, s, e, n = max(w, bbox[0]), max(s, bbox[1]), min(e, bbox[2]), min(n, bbox[3])
    gb = cell_padded_bbox(w, s, e, n)  # every cell touching the GWA area is complete
    pop_path = popsrc.resolve(store.root, pop["pop_raster"])
    land_path = popsrc.resolve(store.root, pop["land_raster"])
    if pop_path is None or land_path is None:
        raise ValueError("population filter needs screening.population_raster and screening.land_raster in the config")
    return _population_grid(str(pop_path), str(land_path), gb)


# ------------------------------------------------------------------ screening
BAND_ROWS = 2000  # GWA rows per band (5 deg): bounds memory for very large countries


def _band_partial(ws, passed, valid, pdv, lon, lat):
    """Per-cell partial aggregates for one block of pixels (or None if it has no valid pixel)."""
    rows, cols = np.nonzero(valid)  # row-major, same pixel order as ravel()
    if not len(rows):
        return None
    ilat = era5_index(lat, np.zeros_like(lat))[0]
    ilon = era5_index(np.zeros_like(lon), lon)[1]
    latv, lonv = lat[rows], lon[cols]
    px = pd.DataFrame({
        "key": ilat[rows].astype(np.int64) * 1440 + ilon[cols].astype(np.int64),
        "ws": ws[rows, cols].astype("float64"),
        "pass": passed[rows, cols],
        "lat": latv, "lon": lonv,
        "area": pixel_area_km2(latv, RES_DEG),
        "pd": pdv[rows, cols].astype("float64") if pdv is not None else np.nan,
    })
    del rows, cols, latv, lonv
    g = px.groupby("key")
    out = pd.DataFrame({"n_gwa_pixels": g.size(), "sum_ws_all": g["ws"].sum(), "gwa_ws_max": g["ws"].max()})
    pp = px[px["pass"]]
    if len(pp):
        gp = pp.groupby("key")
        out["n_pass"] = gp.size()
        out["pass_area_km2"] = gp["area"].sum()
        out["sum_ws_pass"] = gp["ws"].sum()
        out["sum_pd_pass"] = gp["pd"].sum()
        out["n_pd_pass"] = gp["pd"].count()
        out["sum_lat_pass"] = gp["lat"].sum()
        out["sum_lon_pass"] = gp["lon"].sum()
        rep = pp.loc[gp["ws"].idxmax().values, ["key", "lat", "lon", "ws"]].set_index("key")
        out["rep_lat"], out["rep_lon"], out["rep_ws"] = rep["lat"], rep["lon"], rep["ws"]
    return out.reset_index()


def _read_win(d, win):
    a = d.read(1, window=win, boundless=True, fill_value=np.nan).astype("float32")
    nd = d.nodata
    if nd is not None and np.isfinite(nd):
        a[a == nd] = np.nan
    return a


def scale_grid(store: Store, analysis_id: str, from_h: float, to_h: float, alpha_fallback: float = 1 / 7) -> np.ndarray:
    """Per ERA5 cell factor V(to_h) / V(from_h) from an analysis' yearly mean speeds, as a (721, 1440) grid indexed
    like era5_index. Cells without both heights get the power-law factor (to_h / from_h) ** alpha_fallback."""
    grid = np.full((721, 1440), (to_h / from_h) ** alpha_fallback, dtype="float32")
    st = store.q("""SELECT a.point_id, a.mean_speed_m_s / b.mean_speed_m_s AS r FROM era5_stats a JOIN era5_stats b
                    ON a.point_id = b.point_id AND a.analysis_id = b.analysis_id AND a.period = b.period
                    WHERE a.analysis_id = ? AND a.period = 'full' AND a.height_m = ? AND b.height_m = ?
                      AND b.mean_speed_m_s > 0""", [analysis_id, float(to_h), float(from_h)])
    if len(st):
        ij = st["point_id"].str.extract(r"e5_(\d+)_(\d+)").astype(int)
        r = st["r"].to_numpy(float)
        ok = np.isfinite(r)
        grid[ij[0].to_numpy()[ok], ij[1].to_numpy()[ok]] = np.clip(r[ok], 0.5, 1.5)
    return grid


def _country_cells(store: Store, iso3: str, crit: dict, bbox, pgrid, ws_scale=None):
    """Per-cell partial aggregates for one country (sums/counts/max, so countries can be combined).
    The country is read in bands of BAND_ROWS rows; a cell cut by a band edge gets two partial rows,
    which _stitch adds up exactly like a cell shared by two countries."""
    import rasterio

    h = crit["height"]
    p_ws = gwa.file_path(store, iso3, "wind-speed", h)
    if not p_ws.exists():
        return None, None, []
    paths, missing = {"wind-speed": p_ws}, []
    for key in crit:
        if key in CELL_KEYS:
            continue
        layer = CRIT_LAYERS[key.split("_", 1)[1]]
        p = gwa.file_path(store, iso3, layer, h)
        if p.exists():
            paths[layer] = p
        elif f"{layer}@{h}m" not in missing:
            missing.append(f"{layer}@{h}m")
    p_pd = gwa.file_path(store, iso3, "power-density", h)
    if p_pd.exists():
        paths["power-density"] = p_pd
    base = gwa.GwaRaster(p_ws, bbox=bbox)
    b = base.bounds
    lon, lat = base.lonlat()
    win = base.window
    base.close()
    parts = []
    opened = {lay: rasterio.open(p) for lay, p in paths.items()}
    try:
        for r0 in range(0, int(win.height), BAND_ROWS):
            nr = min(BAND_ROWS, int(win.height) - r0)
            bw = rasterio.windows.Window(win.col_off, win.row_off + r0, win.width, nr)
            arrs = {lay: _read_win(d, bw) for lay, d in opened.items()}
            if ws_scale is not None:  # GWA speed at another height, per ERA5 cell (power density scales with V^3)
                f = ws_scale[np.ix_(era5_index(lat[r0:r0 + nr], np.zeros(nr))[0], era5_index(np.zeros_like(lon), lon)[1])]
                arrs["wind-speed"] = arrs["wind-speed"] * f
                if "power-density" in arrs:
                    arrs["power-density"] = arrs["power-density"] * f ** 3
            ws = arrs["wind-speed"]
            valid = np.isfinite(ws)
            if not valid.any():
                continue
            latb = lat[r0:r0 + nr]
            conds = []
            for key, val in crit.items():
                if key in CELL_KEYS:
                    continue
                bound, short = key.split("_", 1)
                arr = arrs.get(CRIT_LAYERS[short])
                if arr is not None:
                    conds.append(arr >= val if bound == "min" else arr <= val)
            if not conds:
                passed = valid.copy()
            elif crit["logic"] == "or":
                passed = np.logical_or.reduce(conds) & valid
            else:
                passed = np.logical_and.reduce(conds) & valid
            if pgrid is not None:
                land = pgrid.land_mask(latb, lon)
                valid &= land
                passed &= land
            part = _band_partial(ws, passed, valid, arrs.get("power-density"), lon, latb)
            if part is not None:
                parts.append(part)
    finally:
        for d in opened.values():
            d.close()
    if not parts:
        return None, b, missing
    out = pd.concat(parts, ignore_index=True)
    out["iso3"] = iso3
    return out, b, missing


_SUM_COLS = ["n_gwa_pixels", "sum_ws_all", "n_pass", "pass_area_km2", "sum_ws_pass", "sum_pd_pass", "n_pd_pass",
             "sum_lat_pass", "sum_lon_pass"]


def _stitch(parts: list[pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    allc = pd.concat(parts, ignore_index=True)  # in country order
    for c in _SUM_COLS + ["rep_lat", "rep_lon", "rep_ws"]:
        if c not in allc:
            allc[c] = np.nan
    for c in _SUM_COLS:
        allc[c] = allc[c].fillna(0)
    g = allc.groupby("key")
    cells = g[_SUM_COLS].sum()
    cells["gwa_ws_max"] = g["gwa_ws_max"].max()
    cells["countries"] = g["iso3"].agg(lambda s: ",".join(sorted(set(s))))
    # representative pixel: highest passing GWA speed; ties go to the first country in the list
    rp = allc[allc["n_pass"] > 0].sort_values("rep_ws", ascending=False, kind="stable").groupby("key").first()
    reps = rp[["rep_lat", "rep_lon", "rep_ws", "iso3"]].rename(columns={"rep_lat": "lat", "rep_lon": "lon", "rep_ws": "ws"})
    return cells, reps.reset_index()


def screen(store: Store, countries, crit: dict, bbox=None, region="region", persist=False, pop: dict | None = None,
           progress=None, ws_scale=None):
    """Aggregate passing pixels into 0.25 deg ERA5 cells. Returns (cells_df, reps_df, info)."""
    crit = normalise_criteria(crit)
    pop = normalise_population(pop)
    if not crit.get("scale_to"):
        ws_scale = None  # the grid only applies to criteria that say so (and are hashed into the screening id)
    parts, pop_tables, missing_all, cov = [], [], set(), []
    for i, iso3 in enumerate(countries):
        # one population grid per country (whole ERA5 cells around its GWA file): memory ~ largest country
        pgrid = population_grid(store, [iso3], pop, bbox) if pop else None
        land_grid = pgrid if (pop and pop["land_only"]) else None
        part, b, missing = _country_cells(store, iso3, crit, bbox, land_grid, ws_scale)
        if b is None and part is None and not missing:
            missing_all.add(f"{iso3}: wind-speed@{crit['height']}m not ingested")
            continue
        missing_all.update(f"{iso3}: {m}" for m in missing)
        if b is not None:
            cov.append((iso3, b))
        if part is not None:
            parts.append(part)
            if pgrid is not None:  # cells touched by this country's pixels are complete in its grid
                pt = pgrid.cell_table()
                pop_tables.append(pt[pt["key"].isin(part["key"].unique())])
        if progress:
            progress((i + 1) / len(countries), f"screened {iso3}")
    if not parts:
        return pd.DataFrame(), pd.DataFrame(), {"missing": sorted(missing_all), "criteria": crit}
    cells, reps = _stitch(parts)
    n = cells["n_gwa_pixels"]
    npass = cells["n_pass"]
    cells["gwa_ws_mean_all"] = cells["sum_ws_all"] / n
    cells["n_pass"] = npass.astype(int)
    cells["gwa_ws_mean_pass"] = (cells["sum_ws_pass"] / npass).where(npass > 0)
    cells["gwa_pd_mean_pass"] = (cells["sum_pd_pass"] / cells["n_pd_pass"]).where(cells["n_pd_pass"] > 0)
    cells["centroid_lat"] = (cells["sum_lat_pass"] / npass).where(npass > 0)
    cells["centroid_lon"] = (cells["sum_lon_pass"] / npass).where(npass > 0)
    cells["pass_area_km2"] = cells["pass_area_km2"].astype(float)
    cells["pass_fraction"] = cells["n_pass"] / cells["n_gwa_pixels"]
    cells["n_gwa_pixels"] = cells["n_gwa_pixels"].astype(int)
    cells = cells.drop(columns=[c for c in _SUM_COLS if c.startswith("sum_") or c == "n_pd_pass"]).reset_index()
    cells["ilat"] = cells["key"] // 1440
    cells["ilon"] = cells["key"] % 1440
    cells["lat"] = cells["ilat"] * ERA5_RES_DEG - 90.0
    cells["lon"] = cells["ilon"] * ERA5_RES_DEG - 180.0
    cells["cell_id"] = [era5_point_id(a, b) for a, b in zip(cells["ilat"], cells["ilon"])]
    h = ERA5_RES_DEG / 2
    cells["west"], cells["east"] = cells["lon"] - h, cells["lon"] + h
    cells["south"], cells["north"] = cells["lat"] - h, cells["lat"] + h
    # population filter (cell level)
    cells["population"] = np.nan
    cells["land_area_km2"] = np.nan
    cells["pop_density_per_km2"] = np.nan
    cells["excluded"] = None
    if pop_tables:
        pt = pd.concat(pop_tables, ignore_index=True).drop_duplicates("key").set_index("key")
        cells["population"] = cells["key"].map(pt["population"])
        cells["land_area_km2"] = cells["key"].map(pt["land_area_km2"])
        cells["pop_density_per_km2"] = cells["key"].map(pt["pop_density_per_km2"])
        if pop["min_density"] is not None:
            low = ~(cells["pop_density_per_km2"].fillna(0) >= pop["min_density"])
            cells.loc[low, "excluded"] = EXCLUDED_SPARSE
    if crit.get("min_share"):  # too little of the cell's land passes: not an ERA5 candidate
        small = (cells["n_pass"] > 0) & (cells["pass_fraction"] < crit["min_share"]) & cells["excluded"].isna()
        cells.loc[small, "excluded"] = EXCLUDED_SMALL
    cand = (cells["n_pass"] > 0) & cells["excluded"].isna()
    # representative pixel per candidate cell = max GWA speed among passing pixels
    reps = reps[reps["key"].isin(cells.loc[cand, "key"])]
    if len(reps):
        reps = reps.copy()
        reps["location_id"] = [f"gwa_{int(round((la + 90) / RES_DEG)):05d}_{int(round((lo + 180) / RES_DEG)):06d}"
                               for la, lo in zip(reps["lat"], reps["lon"])]
        reps = reps[["key", "lat", "lon", "ws", "iso3", "location_id"]].merge(
            cells[["key", "cell_id", "lat", "lon"]].rename(columns={"lat": "e5_lat", "lon": "e5_lon"}), on="key")
        reps["distance_km"] = haversine_km(reps["lat"], reps["lon"], reps["e5_lat"], reps["e5_lon"])
        cells = cells.merge(reps[["key", "location_id"]].rename(columns={"location_id": "rep_location_id"}), on="key", how="left")
    else:
        reps = pd.DataFrame(columns=["key", "lat", "lon", "ws", "iso3", "location_id", "cell_id", "e5_lat", "e5_lon", "distance_km"])
        cells["rep_location_id"] = None
    sid = screening_id(region, countries, crit, bbox, pop)
    info = {"screening_id": sid, "criteria": crit, "population_filter": pop, "missing": sorted(missing_all), "coverage": cov,
            "n_cells": int(len(cells)), "n_candidate_cells": int(cand.sum()),
            "n_excluded_cells": int(cells["excluded"].notna().sum()),
            "pass_area_km2": float(cells.loc[cand, "pass_area_km2"].sum())}
    if persist:
        if pop:
            popsrc.register(store)
        persist_screening(store, sid, region, crit, cells, reps, countries, bbox, pop)
    return cells, reps, info


def persist_screening(store: Store, sid, region, crit, cells, reps, countries, bbox, pop=None):
    now = utcnow()
    cand = (cells["n_pass"] > 0) & cells["excluded"].isna()
    store.execute("DELETE FROM screening_cells WHERE screening_id=?", [sid])
    store.upsert_df("screening_runs", pd.DataFrame([dict(screening_id=sid, region=region,
                    criteria_json=json.dumps({"crit": crit, "countries": list(countries), "bbox": bbox, "population": pop}),
                    gwa_height_m=crit["height"], created_utc=now, n_cells=len(cells),
                    n_candidate_cells=int(cand.sum()))]))
    cols = ["cell_id", "lat", "lon", "west", "south", "east", "north", "countries", "n_gwa_pixels", "n_pass",
            "pass_fraction", "pass_area_km2", "gwa_ws_mean_all", "gwa_ws_mean_pass", "gwa_ws_max",
            "gwa_pd_mean_pass", "centroid_lat", "centroid_lon", "rep_location_id",
            "population", "land_area_km2", "pop_density_per_km2", "excluded"]
    c = cells[cols].copy()
    c.insert(0, "screening_id", sid)
    store.upsert_df("screening_cells", c)
    if len(reps) == 0:
        return
    locs = pd.DataFrame({"location_id": reps["location_id"], "kind": "gwa_representative_pixel", "lat": reps["lat"],
                         "lon": reps["lon"], "crs": "EPSG:4326", "source_grid": "GWA 0.0025deg", "source_res_deg": RES_DEG,
                         "iso3": reps["iso3"], "created_utc": now})
    store.upsert_df("locations", locs)
    pts = cells[cand][["cell_id", "lat", "lon"]].rename(columns={"cell_id": "point_id"})
    pts["grid"] = "ERA5 0.25deg regular lat-lon"
    pts["created_utc"] = now
    existing = set(store.q("SELECT point_id FROM era5_points")["point_id"])
    store.upsert_df("era5_points", pts[~pts["point_id"].isin(existing)])
    store.upsert_df("location_era5_link", pd.DataFrame({"location_id": reps["location_id"], "point_id": reps["cell_id"],
                    "method": "nearest_era5_grid_point", "distance_km": reps["distance_km"]}))
    # GWA values at representative coordinates, all ingested layers/heights
    rows = []
    files = gwa.available_files(store)
    for f in files.itertuples():
        sub = reps[reps["iso3"] == f.iso3]
        if not len(sub):
            continue
        r = gwa.GwaRaster(store.root / f.path)
        vals = r.sample(sub["lon"].to_numpy(), sub["lat"].to_numpy())
        r.close()
        rows.append(pd.DataFrame({"location_id": sub["location_id"].to_numpy(), "layer": f.layer, "height_m": f.height_m,
                                  "value": vals, "gwa_version": f.gwa_version}))
    if rows:
        store.upsert_df("gwa_point_values", pd.concat(rows, ignore_index=True))


def overlay_rgba(store: Store, iso3: str, crit: dict, bbox=None, mode="mask", max_px=1600, vmin=3.0, vmax=12.0,
                 land_grid=None):
    """RGBA image of pass mask (mode='mask') or GWA speed colour map (mode='speed').
    With a land grid (population filter with land_only), water pixels are left transparent."""
    crit = normalise_criteria(crit)
    res = pixel_mask(store, iso3, crit, bbox)
    if res is None:
        return None, None
    passed, valid, ws, lon, lat, b, _ = res
    step = max(1, int(np.ceil(max(passed.shape) / max_px)))
    passed, valid, ws = passed[::step, ::step], valid[::step, ::step], ws[::step, ::step]
    if land_grid is not None:
        land = land_grid.land_mask(lat[::step], lon[::step])
        passed, valid = passed & land, valid & land
    rgba = np.zeros(passed.shape + (4,), dtype=np.uint8)
    if mode == "speed":
        t = np.clip((ws - vmin) / (vmax - vmin), 0, 1)
        t = np.nan_to_num(t)
        stops = np.array([[247, 251, 255], [158, 202, 225], [66, 146, 198], [8, 81, 156], [8, 48, 107]], float)
        x = t * (len(stops) - 1)
        i0 = np.clip(np.floor(x).astype(int), 0, len(stops) - 2)
        fr = (x - i0)[..., None]
        col = stops[i0] * (1 - fr) + stops[i0 + 1] * fr
        rgba[..., :3] = col.astype(np.uint8)
        rgba[..., 3] = np.where(valid, 200, 0)
    else:
        rgba[passed] = (13, 148, 136, 200)  # pass: teal
        rgba[valid & ~passed] = (100, 116, 139, 70)  # fail: translucent slate
    return rgba, b
