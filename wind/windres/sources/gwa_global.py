"""GWA 4 global rasters (DTU Data) cut into one file per country/territory.

The GWA country API must not be used for bulk downloads of all countries (GWA terms, see gwa.py).
For multi-continent regions the official global GeoTIFFs from DTU Data are used instead:

    https://data.dtu.dk/articles/dataset/Global_Wind_Atlas_4/28955267   (CC BY 4.0)
    e.g. wind_speed_cog_100m.tif  (cloud-optimised GeoTIFF, 0.0025 deg, 14.1 GB)

The global layer is cut into one GeoTIFF per area (country or territory from Natural Earth admin-0
1:10m, public domain), with every pixel outside the area's polygons or not on land (GHS-LAND land
fraction < 0.5, the same rule as screening.land_only) set to NaN. The files are registered in
`gwa_files` like country API files, so screening, the map and the Python API work unchanged.

Region selection (config [region]): Natural Earth CONTINENT and SUBREGION attributes, plus the parts
of European countries that lie outside Europe (exterior-ring centroid south of 35 N and either west of
25 W or south of 20 N: e.g. French Guiana, Guadeloupe, Reunion, Caribbean Netherlands; not the Canary
Islands, Madeira, the Azores or any part of Russia). Areas crossing the antimeridian are
split into two files (code and code_W).
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from ..grid import cell_padded_bbox
from ..storage import Store, sha256_file
from . import gwa

DTU_ARTICLE = "https://data.dtu.dk/articles/dataset/Global_Wind_Atlas_4/28955267"
DTU_FILES = {  # (layer, height) -> (file name, download URL, md5 published by DTU Data)
    ("wind-speed", 100): ("wind_speed_cog_100m.tif", "https://ndownloader.figshare.com/files/54328562",
                          "1f4fd8a452ff543fd7fc8e68dc3eccc9"),
    ("power-density", 100): ("power_density_cog_100m.tif", "https://ndownloader.figshare.com/files/54313655", None),
}
NE_URL = "https://naciscdn.org/naturalearth/10m/cultural/ne_10m_admin_0_countries.zip"
DATASET_ID = "GWA4_global_dtu"


def register(store: Store):
    store.register_dataset(
        dataset_id=DATASET_ID, name="Global Wind Atlas 4 global GeoTIFFs (DTU Data), cut per area", version="GWA 4",
        provider="DTU Wind and Energy Systems", access_url=DTU_ARTICLE, licence="CC BY 4.0",
        attribution="Global Wind Atlas 4.0 (DTU), global GIS layers via DTU Data, CC BY 4.0. Area boundaries: "
                    "Made with Natural Earth (public domain), admin-0 countries 1:10m.",
        is_synthetic=False, notes="Mean of 2008-2017 (per GWA documentation); 250 m; clipped to land (GHS-LAND >= 0.5).")


# ------------------------------------------------------------------ areas
def _ring_centroid(ring):
    a = np.asarray(ring, float)
    return float(a[:, 0].mean()), float(a[:, 1].mean())


def select_areas(boundaries_path, continents, subregions=(), overseas_parts=True) -> list[dict]:
    """Areas to include: [{code, name, continent, subregion, polygons}] (polygons = GeoJSON MultiPolygon coords)."""
    import shapefile  # pyshp (pure Python)

    cont = set(continents or [])
    subr = set(subregions or [])
    out = []
    with shapefile.Reader(str(boundaries_path)) as r:
        for sr in r.iterShapeRecords():
            rec = sr.record.as_dict()
            geo = sr.shape.__geo_interface__
            polys = [geo["coordinates"]] if geo["type"] == "Polygon" else list(geo["coordinates"])
            code, c, s = rec["ADM0_A3"], rec["CONTINENT"], rec["SUBREGION"]
            if c in cont or s in subr:
                keep, tag = polys, ""
            elif overseas_parts and c == "Europe":
                keep = [p for p in polys if (lambda x, y: y < 35 and (x < -25 or y < 20))(*_ring_centroid(p[0]))]
                tag = "_X"
            else:
                continue
            if not keep:
                continue
            xs = [pt[0] for p in keep for pt in p[0]]
            groups = {"": keep}
            if max(xs) - min(xs) > 180:  # crosses the antimeridian: split east/west
                groups = {"": [p for p in keep if _ring_centroid(p[0])[0] >= 0],
                          "_W": [p for p in keep if _ring_centroid(p[0])[0] < 0]}
            for suffix, ps in groups.items():
                if ps:
                    out.append(dict(code=f"{code}{tag}{suffix}", name=rec["NAME"] + (" (overseas)" if tag else ""),
                                    continent=c, subregion=s, polygons=[[[tuple(pt) for pt in ring] for ring in p] for p in ps]))
    return out


# ------------------------------------------------------------------ extraction
def _extract_area(args) -> dict:
    """Worker: cut one area out of the global raster, clip to its polygons and to land, write a GeoTIFF."""
    code, polys, src_path, out_path, pop_path, land_path = args
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.features import rasterize
    from rasterio.windows import Window, from_bounds

    from .population import PopulationGrid

    xs = [pt[0] for p in polys for ring in p for pt in ring]
    ys = [pt[1] for p in polys for ring in p for pt in ring]
    with rasterio.open(src_path) as src:
        win = from_bounds(min(xs), min(ys), max(xs), max(ys), transform=src.transform)
        win = win.round_offsets(op="floor").round_lengths(op="ceil")
        win = Window(win.col_off - 1, win.row_off - 1, win.width + 2, win.height + 2)
        win = win.intersection(Window(0, 0, src.width, src.height))
        a = src.read(1, window=win).astype("float32")
        tr = src.window_transform(win)
        nd = src.nodata
        crs = src.crs
    if nd is not None and np.isfinite(nd):
        a[a == np.float32(nd)] = np.nan
    a[a < 0] = np.nan
    inside = rasterize([({"type": "MultiPolygon", "coordinates": polys}, 1)], out_shape=a.shape, transform=tr,
                       fill=0, dtype="uint8", all_touched=False).view(bool)
    h, w = a.shape
    b = (tr.c, tr.f + h * tr.e, tr.c + w * tr.a, tr.f)
    lon = tr.c + (np.arange(w) + 0.5) * tr.a
    lat = tr.f + (np.arange(h) + 0.5) * tr.e
    pg = PopulationGrid(pop_path, land_path, cell_padded_bbox(*b))
    keep = inside & pg.land_mask(lat, lon) & np.isfinite(a)
    del inside
    n = int(keep.sum())
    if n == 0:
        return dict(code=code, n_pixels=0)
    a[~keep] = np.nan
    del keep
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".part.tif")
    prof = dict(driver="GTiff", width=w, height=h, count=1, dtype="float32", crs=crs, transform=tr, nodata=float("nan"),
                compress="deflate", predictor=3, zlevel=6, tiled=True, blockxsize=512, blockysize=512, BIGTIFF="IF_SAFER",
                num_threads="4")
    with rasterio.open(tmp, "w", **prof) as d:
        d.write(a, 1)
    with rasterio.open(tmp, "r+") as d:  # overviews make decimated map reads fast
        f = [x for x in (4, 16, 64) if min(h, w) // x >= 8]
        if f:
            d.build_overviews(f, Resampling.nearest)
            d.update_tags(ns="rio_overview", resampling="nearest")
    os.replace(tmp, out_path)
    return dict(code=code, n_pixels=n, west=b[0], south=b[1], east=b[2], north=b[3], res=tr.a)


def extract(store: Store, cfg, layer="wind-speed", height=100, workers=4, progress=None) -> pd.DataFrame:
    """Cut the global layer into per-area files for the configured region and register them."""
    from concurrent.futures import ProcessPoolExecutor, as_completed

    from .population import resolve

    reg, sc = cfg.region, cfg.screening
    src = resolve(store.root, cfg.gwa.global_raster_dir) / DTU_FILES[(layer, height)][0]
    if not src.exists():
        raise FileNotFoundError(f"{src} not found; download it from {DTU_ARTICLE} (see docs/USER_GUIDE.md §3b)")
    bnd = resolve(store.root, reg.boundaries)
    if bnd is None or not bnd.exists():
        raise FileNotFoundError(f"Natural Earth boundaries not found ({reg.boundaries}); download {NE_URL}")
    pop_path, land_path = resolve(store.root, sc.population_raster), resolve(store.root, sc.land_raster)
    if pop_path is None or land_path is None:
        raise ValueError("extraction clips to land: set screening.population_raster and screening.land_raster")
    register(store)
    areas = select_areas(bnd, reg.continents, reg.subregions, reg.include_overseas_parts)
    done = set(gwa.available_files(store).query("layer == @layer and height_m == @height")["iso3"])
    todo = [a for a in areas if a["code"] not in done]

    def size(a):
        xs = [pt[0] for p in a["polygons"] for pt in p[0]]
        ys = [pt[1] for p in a["polygons"] for pt in p[0]]
        return (max(xs) - min(xs)) * (max(ys) - min(ys))

    todo.sort(key=size, reverse=True)  # largest first, so the pool finishes evenly
    rows = []
    with ProcessPoolExecutor(max_workers=max(1, workers)) as ex:
        futs = {ex.submit(_extract_area, (a["code"], a["polygons"], str(src), str(gwa.file_path(store, a["code"], layer, height)),
                                          str(pop_path), str(land_path))): a for a in todo}
        for i, f in enumerate(as_completed(futs)):
            a = futs[f]
            r = f.result()
            r.update(name=a["name"], continent=a["continent"], subregion=a["subregion"])
            rows.append(r)
            if r["n_pixels"] > 0:
                p = gwa.file_path(store, a["code"], layer, height)
                store.upsert_df("gwa_files", gwa._row(
                    a["code"], layer, height, str(p.relative_to(store.root)), DTU_FILES[(layer, height)][1],
                    f"{src.name} clipped to Natural Earth {a['code']} ({a['name']}) and GHS-LAND land", "ok", "",
                    gwa_version="GWA 4", sha256=sha256_file(p), crs_declared="EPSG:4326", crs_used="EPSG:4326",
                    res_deg=r["res"], west=r["west"], south=r["south"], east=r["east"], north=r["north"]))
            if progress:
                progress((i + 1) / max(len(todo), 1), f"GWA cut {a['code']} ({r['n_pixels']:,} land px)")
    return pd.DataFrame(rows)
