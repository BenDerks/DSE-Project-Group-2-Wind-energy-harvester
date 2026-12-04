"""Global Wind Atlas (GWA) connector.

Verified access route (2026-11-25):
    https://globalwindatlas.info/api/gis/country/<ISO3>/<layer>/<height>
    -> HTTP 302 to https://gwa.cdn.nazkamapps.com/country_tifs_v4/<ISO3>_<layer>_<h>m.tif  (GWA 4)
Layers used: wind-speed [m/s], power-density [W/m2], combined-Weibull-A [m/s], combined-Weibull-k [-]
Heights: 10, 50, 100, 150, 200 m. Grid: 0.0025 deg (~250 m), EPSG:4326, NaN outside the country.
Some layers (observed: Weibull A/k) carry no CRS tag; EPSG:4326 is then ASSUMED because their
transform is identical to the wind-speed layer. This is recorded as crs_used='EPSG:4326 (assumed)'.

Terms: the GWA page states the API "is not to be used for bulk downloads of all countries or
datasets". This connector therefore works per country, adds a delay between requests and refuses
large batches unless explicitly confirmed. For global work use the official DTU global rasters
(data.dtu.dk, "Global Wind Atlas 4") via `global_raster_dir` instead.

GWA layers are LOCAL wind climates from the WAsP microscale model for 2008-2017 (GWA3/4 docs);
the combined Weibull parameters are all-sector combined distributions (DTU caution: may be poor where
wind comes from several directions with differently shaped distributions).
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import rasterio
import requests
from rasterio.windows import from_bounds

from ..storage import Store, sha256_file, utcnow

API = "https://globalwindatlas.info/api/gis/country/{iso3}/{layer}/{height}"
DATASET_ID = "GWA4_country"


def register(store: Store, version: str = "GWA 4"):
    store.register_dataset(
        dataset_id=DATASET_ID, name="Global Wind Atlas country GIS files", version=version,
        provider="DTU Wind and Energy Systems / World Bank Group (ESMAP)",
        access_url="https://globalwindatlas.info/en/download/gis-files", licence="CC BY 4.0",
        attribution="Global Wind Atlas 4.0, a free, web-based application developed, owned and operated by DTU. https://globalwindatlas.info",
        is_synthetic=False, notes="Mean of 2008-2017 (per GWA documentation); 250 m; local (terrain-adjusted) wind climate.",
    )


def file_path(store: Store, iso3: str, layer: str, height: int) -> Path:
    return store.root / "raw" / "gwa" / iso3 / f"{layer}_{height}m.tif"


def fetch_country_layer(store: Store, iso3: str, layer: str, height: int, session=None, max_retries=4) -> Path:
    iso3 = iso3.upper()
    p = file_path(store, iso3, layer, height)
    existing = store.q("SELECT status FROM gwa_files WHERE iso3=? AND layer=? AND height_m=?", [iso3, layer, height])
    if p.exists() and len(existing) and existing.iloc[0, 0] == "ok":
        return p  # cached
    p.parent.mkdir(parents=True, exist_ok=True)
    url = API.format(iso3=iso3, layer=layer, height=height)
    s = session or requests.Session()
    last = None
    for attempt in range(max_retries):
        try:
            r = s.get(url, timeout=120, allow_redirects=True, headers={"User-Agent": "windres/0.1 (TU Delft DSE research)"})
            if r.status_code == 200 and r.content[:2] in (b"II", b"MM"):
                tmp = p.with_suffix(".part")
                tmp.write_bytes(r.content)
                tmp.replace(p)
                _record(store, iso3, layer, height, p, url, r.url)
                return p
            last = f"HTTP {r.status_code}: {r.text[:120]!r}"
            if r.status_code in (403, 404):
                break  # not available, no point retrying
        except requests.RequestException as exc:
            last = str(exc)
        time.sleep(2 ** attempt)
    store.upsert_df("gwa_files", _row(iso3, layer, height, "", url, "", "failed", last or "unknown"))
    raise RuntimeError(f"GWA download failed for {iso3}/{layer}/{height}: {last}")


def _row(iso3, layer, height, path, url, resolved, status, msg, **extra):
    import pandas as pd

    base = dict(iso3=iso3, layer=layer, height_m=height, path=path, source_url=url, resolved_url=resolved,
                gwa_version=extra.get("gwa_version", ""), sha256=extra.get("sha256", ""),
                crs_declared=extra.get("crs_declared", ""), crs_used=extra.get("crs_used", ""),
                res_deg=extra.get("res_deg", np.nan), west=extra.get("west", np.nan), south=extra.get("south", np.nan),
                east=extra.get("east", np.nan), north=extra.get("north", np.nan), retrieved_utc=utcnow(),
                status=status, message=msg)
    return pd.DataFrame([base])


def _record(store, iso3, layer, height, p: Path, url, resolved):
    with rasterio.open(p) as d:
        crs = d.crs.to_string() if d.crs else ""
        b = d.bounds
        res = d.res[0]
    version = "GWA 4" if "v4" in resolved else ("GWA 3" if "v3" in resolved else "unknown")
    store.upsert_df("gwa_files", _row(iso3, layer, height, str(p.relative_to(store.root)), url, resolved, "ok", "",
                                      gwa_version=version, sha256=sha256_file(p), crs_declared=crs,
                                      crs_used=crs or "EPSG:4326 (assumed)", res_deg=res, west=b.left, south=b.bottom,
                                      east=b.right, north=b.top))


def plan_downloads(store: Store, countries, layers, heights):
    todo = []
    for iso3 in countries:
        for layer in layers:
            for h in heights:
                p = file_path(store, iso3.upper(), layer, h)
                if not p.exists():
                    todo.append((iso3.upper(), layer, h))
    return todo


def ingest(store: Store, countries, layers, heights, delay_s=2.0, max_without_confirm=40, confirm=False, progress=None, cancel=None):
    register(store)
    todo = plan_downloads(store, countries, layers, heights)
    if len(todo) > max_without_confirm and not confirm:
        raise PermissionError(
            f"{len(todo)} GWA files requested (> {max_without_confirm}). GWA terms prohibit bulk API downloads; "
            "re-run with confirm=True only for a genuine regional need, or use the DTU global rasters.")
    s = requests.Session()
    done = []
    for i, (iso3, layer, h) in enumerate(todo):
        if cancel and cancel():
            break
        try:
            done.append(fetch_country_layer(store, iso3, layer, h, session=s))
        except RuntimeError as exc:
            if progress:
                progress(i / max(len(todo), 1), str(exc))
        if progress:
            progress((i + 1) / max(len(todo), 1), f"GWA {iso3} {layer} {h} m")
        time.sleep(delay_s)
    return done


# ---------------- reading ----------------

class GwaRaster:
    """Read access to one cached GWA layer (country file), optionally clipped to a bbox."""

    def __init__(self, path: Path, bbox=None):
        self.path = Path(path)
        self.ds = rasterio.open(self.path)
        if bbox is not None:
            w, s, e, n = bbox
            win = from_bounds(w, s, e, n, transform=self.ds.transform).round_offsets().round_lengths()
            win = win.intersection(rasterio.windows.Window(0, 0, self.ds.width, self.ds.height))
        else:
            win = rasterio.windows.Window(0, 0, self.ds.width, self.ds.height)
        self.window = win
        self.transform = self.ds.window_transform(win)
        self.shape = (int(win.height), int(win.width))

    def read(self, out_shape=None) -> np.ndarray:
        a = self.ds.read(1, window=self.window, out_shape=out_shape, masked=False).astype("float32")
        nd = self.ds.nodata
        if nd is not None and np.isfinite(nd):
            a[a == nd] = np.nan
        return a

    def lonlat(self):
        rows, cols = self.shape
        t = self.transform
        lon = t.c + (np.arange(cols) + 0.5) * t.a
        lat = t.f + (np.arange(rows) + 0.5) * t.e
        return lon, lat

    @property
    def bounds(self):
        rows, cols = self.shape
        t = self.transform
        return (t.c, t.f + rows * t.e, t.c + cols * t.a, t.f)  # W, S, E, N

    def sample(self, lon, lat) -> np.ndarray:
        vals = np.array([v[0] for v in self.ds.sample(list(zip(np.atleast_1d(lon), np.atleast_1d(lat))))], dtype=float)
        nd = self.ds.nodata
        if nd is not None and np.isfinite(nd):
            vals[vals == nd] = np.nan
        return vals

    def close(self):
        self.ds.close()


def available_files(store: Store):
    return store.q("SELECT * FROM gwa_files WHERE status='ok' ORDER BY iso3, layer, height_m")


def region_countries(store: Store, cfg) -> list[str]:
    """Configured country codes, or (empty list) every area with a wind-speed file in this database."""
    if cfg.region.countries:
        return [c.upper() for c in cfg.region.countries]
    f = available_files(store)
    return sorted(f.loc[f["layer"] == "wind-speed", "iso3"].unique().tolist())
