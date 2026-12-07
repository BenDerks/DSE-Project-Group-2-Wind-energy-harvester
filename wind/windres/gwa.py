"""Global Wind Atlas (GWA 4) layer cut per area, the GWA file register, and the GHSL population/land grids.

GWA 4 global GeoTIFF from DTU Data (CC BY 4.0, DTU_ARTICLE): wind_speed_cog_100m.tif, 0.0025 deg (~250 m), EPSG:4326,
mean wind speed [m/s] of 2008-2017, a local (terrain-adjusted) wind climate from the WAsP microscale model.
`extract` cuts it into one GeoTIFF per area (country or territory of Natural Earth admin-0 1:10m, public domain); pixels
outside the area's polygons or not on land are NaN. The files are registered in gwa_files and read by screening.py.
Areas (config [region]): Natural Earth CONTINENT and SUBREGION values, plus parts of European countries outside Europe
(exterior-ring centroid south of 35 N and west of 25 W or south of 20 N: e.g. French Guiana, Reunion; not the Canary
Islands, Madeira, the Azores or Russia). Areas crossing the antimeridian are split into code and code_W.

Population and land (JRC GHSL, CC BY 4.0):
  GHS-POP  R2023A, epoch 2025, 30 arc-second grid, EPSG:4326: residents per pixel (0 over water and empty land alike).
  GHS-LAND R2022A, epoch 2018, 1 km Mollweide (ESRI:54009): land area [m2] per pixel; nodata = open sea, 0 = inland water.
GHS-LAND is reprojected once onto the GHS-POP grid (area-weighted average, sea counted as 0 land) and cached as a
GeoTIFF next to the population file. A GWA pixel is land when its 30" pixel has land fraction >= 0.5 (~1 km, so a coastal
fringe of up to ~1 km is approximate). Per ERA5 cell: population, land area [km2], density = population / land area.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from rasterio.warp import Resampling, reproject, transform_bounds
from rasterio.windows import Window, from_bounds

from .config import ERA5_RES_DEG, cell_padded_bbox, pixel_area_km2
from .storage import Store, sha256_file, utcnow

DTU_ARTICLE = "https://data.dtu.dk/articles/dataset/Global_Wind_Atlas_4/28955267"
DTU_FILES = {  # (layer, height) -> (file name, download URL, md5 published by DTU Data)
    ("wind-speed", 100): ("wind_speed_cog_100m.tif", "https://ndownloader.figshare.com/files/54328562",
                          "1f4fd8a452ff543fd7fc8e68dc3eccc9"),
}
NE_URL = "https://naciscdn.org/naturalearth/10m/cultural/ne_10m_admin_0_countries.zip"
GWA_DATASET_ID = "GWA4_global_dtu"
POP_URL = ("https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/GHS_POP_GLOBE_R2023A/"
           "GHS_POP_E2025_GLOBE_R2023A_4326_30ss/V1-0/GHS_POP_E2025_GLOBE_R2023A_4326_30ss_V1_0.zip")
LAND_URL = ("https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/GHS_LAND_GLOBE_R2022A/"
            "GHS_LAND_E2018_GLOBE_R2022A_54009_1000/V1-0/GHS_LAND_E2018_GLOBE_R2022A_54009_1000_V1_0.zip")
LAND_THRESHOLD = 0.5  # land fraction above which a GWA pixel counts as land


def register_gwa(store: Store):
    store.register_dataset(
        dataset_id=GWA_DATASET_ID, name="Global Wind Atlas 4 global GeoTIFFs (DTU Data), cut per area", version="GWA 4",
        provider="DTU Wind and Energy Systems", access_url=DTU_ARTICLE, licence="CC BY 4.0",
        attribution="Global Wind Atlas 4.0 (DTU), global GIS layers via DTU Data, CC BY 4.0. Area boundaries: "
                    "Made with Natural Earth (public domain), admin-0 countries 1:10m.",
        is_synthetic=False, notes="Mean of 2008-2017 (per GWA documentation); 250 m; clipped to land (GHS-LAND >= 0.5).")


def register_population(store):
    store.register_dataset(
        dataset_id="GHS_POP_E2025_R2023A_30ss", name="GHS-POP residential population grid", version="R2023A, epoch 2025",
        provider="European Commission, Joint Research Centre (JRC)", access_url=POP_URL, licence="CC BY 4.0",
        attribution="GHS-POP R2023A, GHS population grid, epoch 2025, 30 arcsec. (c) European Union, 1995-2026, "
                    "European Commission JRC, CC BY 4.0. " + POP_URL,
        is_synthetic=False, notes="Used only to exclude sparsely inhabited ERA5 cells from screening. Epoch 2025 is a projection.")
    store.register_dataset(
        dataset_id="GHS_LAND_E2018_R2022A_1km", name="GHS-LAND land fraction grid", version="R2022A, epoch 2018",
        provider="European Commission, Joint Research Centre (JRC)", access_url=LAND_URL, licence="CC BY 4.0",
        attribution="GHS-LAND R2022A, land fraction grid, epoch 2018, 1 km. (c) European Union, 1995-2026, "
                    "European Commission JRC, CC BY 4.0. " + LAND_URL,
        is_synthetic=False, notes="Used only as a land/water mask for screening.")


def resolve(root: Path, path: str | None) -> Path | None:
    if not path:
        return None
    p = Path(path)
    return p if p.is_absolute() else Path(root) / p


def file_path(store: Store, iso3: str, layer: str, height: int) -> Path:
    return store.root / "raw" / "gwa" / iso3 / f"{layer}_{height}m.tif"


def _row(iso3, layer, height, path, url, resolved, status, msg, **extra):
    """One gwa_files row."""
    base = dict(iso3=iso3, layer=layer, height_m=height, path=path, source_url=url, resolved_url=resolved,
                gwa_version=extra.get("gwa_version", ""), sha256=extra.get("sha256", ""),
                crs_declared=extra.get("crs_declared", ""), crs_used=extra.get("crs_used", ""),
                res_deg=extra.get("res_deg", np.nan), west=extra.get("west", np.nan), south=extra.get("south", np.nan),
                east=extra.get("east", np.nan), north=extra.get("north", np.nan), retrieved_utc=utcnow(),
                status=status, message=msg)
    return pd.DataFrame([base])


def available_files(store: Store):
    return store.q("SELECT * FROM gwa_files WHERE status='ok' ORDER BY iso3, layer, height_m")


def region_countries(store: Store, cfg) -> list[str]:
    """Configured area codes, or (empty list) every area with a wind-speed file in this database."""
    if cfg.region.countries:
        return [c.upper() for c in cfg.region.countries]
    f = available_files(store)
    return sorted(f.loc[f["layer"] == "wind-speed", "iso3"].unique().tolist())


class GwaRaster:
    """Read access to one GWA layer file, optionally clipped to a bbox (W, S, E, N)."""

    def __init__(self, path: Path, bbox=None):
        self.path = Path(path)
        self.ds = rasterio.open(self.path)
        if bbox is not None:
            w, s, e, n = bbox
            win = from_bounds(w, s, e, n, transform=self.ds.transform).round_offsets().round_lengths()
            win = win.intersection(Window(0, 0, self.ds.width, self.ds.height))
        else:
            win = Window(0, 0, self.ds.width, self.ds.height)
        self.window = win
        self.transform = self.ds.window_transform(win)
        self.shape = (int(win.height), int(win.width))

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


class PopulationGrid:
    """Population and land fraction on the GHS-POP 30" grid, for one bbox (W, S, E, N)."""

    def __init__(self, pop_path: Path, land_path: Path, bbox):
        self.pop_path, self.land_path = Path(pop_path), Path(land_path)
        if not self.pop_path.exists():
            raise FileNotFoundError(f"population raster not found: {self.pop_path}")
        if not self.land_path.exists():
            raise FileNotFoundError(f"land raster not found: {self.land_path}")
        with rasterio.open(self.pop_path) as d:
            win = from_bounds(*bbox, transform=d.transform).round_offsets(op="floor").round_lengths(op="ceil")
            win = win.intersection(Window(0, 0, d.width, d.height))
            self.window = win
            self.transform = d.window_transform(win)
            self.crs = d.crs
            self.pop = d.read(1, window=win).astype("float64")
        self.pop[~np.isfinite(self.pop) | (self.pop < 0)] = 0.0
        self.shape = self.pop.shape
        self.res = self.transform.a
        self.land = self._land_fraction()

    def _cache_path(self) -> Path:
        c, r, w, h = (int(x) for x in (self.window.col_off, self.window.row_off, self.window.width, self.window.height))
        return self.pop_path.parent / f"land_fraction_on_pop_grid_c{c}_r{r}_{w}x{h}.tif"

    def _land_fraction(self) -> np.ndarray:
        cache = self._cache_path()
        if cache.exists():
            with rasterio.open(cache) as d:
                return d.read(1)
        h, w = self.shape
        dst = np.zeros((h, w), dtype="float32")
        with rasterio.open(self.land_path) as src:
            b = self.bounds
            sb = transform_bounds("EPSG:4326", src.crs, *b, densify_pts=51)
            swin = from_bounds(*sb, transform=src.transform).round_offsets(op="floor").round_lengths(op="ceil")
            swin = swin.intersection(Window(0, 0, src.width, src.height))
            a = src.read(1, window=swin).astype("float32")
            nd = src.nodata
            if nd is not None:
                a[a == np.float32(nd)] = 0.0  # open sea = no land (count it, do not skip it)
            a = np.clip(a / 1.0e6, 0.0, 1.0)  # m2 of land per 1 km2 pixel -> fraction
            reproject(source=a, destination=dst, src_transform=src.window_transform(swin), src_crs=src.crs,
                      dst_transform=self.transform, dst_crs=self.crs, resampling=Resampling.average)
        tmp = cache.with_suffix(".part")
        with rasterio.open(tmp, "w", driver="GTiff", width=w, height=h, count=1, dtype="float32", crs=self.crs,
                           transform=self.transform, compress="deflate") as d:
            d.write(dst, 1)
        tmp.replace(cache)
        return dst

    @property
    def bounds(self):
        h, w = self.shape
        t = self.transform
        return (t.c, t.f + h * t.e, t.c + w * t.a, t.f)

    def rows_cols(self, lat, lon):
        """Population-grid row/col index for 1-D latitude and longitude vectors (-1 = outside)."""
        t = self.transform
        r = np.floor((t.f - np.asarray(lat, float)) / -t.e).astype(np.int64)
        c = np.floor((np.asarray(lon, float) - t.c) / t.a).astype(np.int64)
        r[(r < 0) | (r >= self.shape[0])] = -1
        c[(c < 0) | (c >= self.shape[1])] = -1
        return r, c

    def land_mask(self, lat, lon) -> np.ndarray:
        """2-D land mask for a regular GWA grid given its 1-D lat (rows) and lon (cols) centre vectors."""
        r, c = self.rows_cols(lat, lon)
        out = np.zeros((len(r), len(c)), dtype=bool)
        rv, cv = r >= 0, c >= 0
        if rv.any() and cv.any():
            out[np.ix_(rv, cv)] = self.land[np.ix_(r[rv], c[cv])] >= LAND_THRESHOLD
        return out

    def cell_table(self) -> pd.DataFrame:
        """Population, land area and density per ERA5 cell (key = ilat * 1440 + ilon)."""
        h, w = self.shape
        t = self.transform
        lat = t.f + (np.arange(h) + 0.5) * t.e
        lon = t.c + (np.arange(w) + 0.5) * t.a
        ilat = np.rint((lat + 90.0) / ERA5_RES_DEG).astype(np.int64)
        ilon = np.rint(((lon + 180.0) % 360.0) / ERA5_RES_DEG).astype(np.int64) % 1440
        area = pixel_area_km2(lat, self.res)  # km2 per pixel, per row
        pop_sum, land_sum = {}, {}
        step = 600
        for r0 in range(0, h, step):
            sl = slice(r0, min(h, r0 + step))
            key = (ilat[sl, None] * 1440 + ilon[None, :]).ravel()
            uk, inv = np.unique(key, return_inverse=True)
            ps = np.bincount(inv, weights=self.pop[sl].ravel(), minlength=len(uk))
            ls = np.bincount(inv, weights=(self.land[sl] * area[sl, None]).ravel(), minlength=len(uk))
            for k, p, l in zip(uk.tolist(), ps.tolist(), ls.tolist()):
                pop_sum[k] = pop_sum.get(k, 0.0) + p
                land_sum[k] = land_sum.get(k, 0.0) + l
        df = pd.DataFrame({"key": list(pop_sum), "population": list(pop_sum.values()), "land_area_km2": list(land_sum.values())})
        df["pop_density_per_km2"] = np.where(df["land_area_km2"] > 0, df["population"] / df["land_area_km2"].where(df["land_area_km2"] > 0), 0.0)
        return df


def _ring_centroid(ring):
    a = np.asarray(ring, float)
    return float(a[:, 0].mean()), float(a[:, 1].mean())


def select_areas(boundaries_path, continents, subregions=(), overseas_parts=True) -> list[dict]:
    """Areas to include: [{code, name, continent, subregion, polygons}] (polygons = GeoJSON MultiPolygon coords)."""
    import shapefile  # pyshp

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


def _extract_area(args) -> dict:
    """Worker: cut one area out of the global raster, clip to its polygons and to land, write a GeoTIFF."""
    code, polys, src_path, out_path, pop_path, land_path = args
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
    with rasterio.open(tmp, "r+") as d:  # overviews make decimated reads fast
        f = [x for x in (4, 16, 64) if min(h, w) // x >= 8]
        if f:
            d.build_overviews(f, Resampling.nearest)
            d.update_tags(ns="rio_overview", resampling="nearest")
    os.replace(tmp, out_path)
    return dict(code=code, n_pixels=n, west=b[0], south=b[1], east=b[2], north=b[3], res=tr.a)


def extract(store: Store, cfg, layer="wind-speed", height=100, workers=4, progress=None) -> pd.DataFrame:
    """Cut the global layer into per-area files for the configured region and register them (areas already done are skipped)."""
    from concurrent.futures import ProcessPoolExecutor, as_completed

    reg, sc = cfg.region, cfg.screening
    src = resolve(store.root, cfg.gwa.global_raster_dir) / DTU_FILES[(layer, height)][0]
    if not src.exists():
        raise FileNotFoundError(f"{src} not found; download it from {DTU_ARTICLE}")
    bnd = resolve(store.root, reg.boundaries)
    if bnd is None or not bnd.exists():
        raise FileNotFoundError(f"Natural Earth boundaries not found ({reg.boundaries}); download {NE_URL}")
    pop_path, land_path = resolve(store.root, sc.population_raster), resolve(store.root, sc.land_raster)
    if pop_path is None or land_path is None:
        raise ValueError("extraction clips to land: set screening.population_raster and screening.land_raster")
    register_gwa(store)
    areas = select_areas(bnd, reg.continents, reg.subregions, reg.include_overseas_parts)
    done = set(available_files(store).query("layer == @layer and height_m == @height")["iso3"])
    todo = [a for a in areas if a["code"] not in done]

    def size(a):
        xs = [pt[0] for p in a["polygons"] for pt in p[0]]
        ys = [pt[1] for p in a["polygons"] for pt in p[0]]
        return (max(xs) - min(xs)) * (max(ys) - min(ys))

    todo.sort(key=size, reverse=True)  # largest first, so the pool finishes evenly
    rows = []
    with ProcessPoolExecutor(max_workers=max(1, workers)) as ex:
        futs = {ex.submit(_extract_area, (a["code"], a["polygons"], str(src), str(file_path(store, a["code"], layer, height)),
                                          str(pop_path), str(land_path))): a for a in todo}
        for i, f in enumerate(as_completed(futs)):
            a = futs[f]
            r = f.result()
            r.update(name=a["name"], continent=a["continent"], subregion=a["subregion"])
            rows.append(r)
            if r["n_pixels"] > 0:
                p = file_path(store, a["code"], layer, height)
                store.upsert_df("gwa_files", _row(
                    a["code"], layer, height, str(p.relative_to(store.root)), DTU_FILES[(layer, height)][1],
                    f"{src.name} clipped to Natural Earth {a['code']} ({a['name']}) and GHS-LAND land", "ok", "",
                    gwa_version="GWA 4", sha256=sha256_file(p), crs_declared="EPSG:4326", crs_used="EPSG:4326",
                    res_deg=r["res"], west=r["west"], south=r["south"], east=r["east"], north=r["north"]))
            if progress:
                progress((i + 1) / max(len(todo), 1), f"GWA cut {a['code']} ({r['n_pixels']:,} land px)")
    return pd.DataFrame(rows)
