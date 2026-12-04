# Architecture

## Data flow

```
GWA country GeoTIFFs (API, cached) ──► pixel screening (mean speed / PD / A / k, AND|OR)
                                         │  passing pixels grouped by ERA5 0.25° cell
                                         ▼
                           candidate ERA5 grid points (deduplicated by construction)
                                         │  backend: ARCO Zarr | CDS time-series | synthetic
                                         ▼
          raw ERA5 hourly series, one Parquet file per point-year  (never transformed)
                                         │  analysis settings → analysis_id (hash)
                                         ▼
     derived statistics per (analysis_id, point, height, period) + monthly table  (DuckDB)
                    │                                          │
             Python API (WindResourceDatabase)          FastAPI server → Leaflet map
```

## Key decisions

| Decision | Reason |
|---|---|
| Screen GWA first, then fetch ERA5 only for candidate cells | GWA is 250 m and cheap; ERA5 hourly is the expensive part |
| Aggregate GWA pixels into ERA5 0.25° cells | about 10,000 GWA pixels share one ERA5 chronology; storing one series per cell avoids duplicates |
| Representative pixel = passing pixel with highest GWA mean speed | gives a concrete coordinate; ERA5 is still the cell-centre series (shown with distance) |
| Raw ERA5 kept separate from derived values | height and density methods can change without downloading again |
| DuckDB catalogue + Parquet series | free, one file each, no server; DuckDB also queries Parquet directly |
| Stored statistics at one default low-wind threshold; others computed on demand and cached | no full result table for every possible threshold |
| `analysis_id` = hash of method settings + method version | results from different methods cannot mix |
| GWA as PNG raster overlay, ERA5 cells as GeoJSON (viewport query, capped) | no millions of markers |
| Single background worker thread for jobs | UI stays responsive; keeps DuckDB writes in one process |

## Repository layout

```
windres/
  config.py          TOML config dataclasses, analysis_id hashing
  physics.py         speed, density, shear, height conversion (10-500 m)
  weibull.py         MLE fit + diagnostics
  events.py          low-wind events (gaps, censoring), rolling worst window
  grid.py            ERA5 grid indexing/IDs, distances, polygon test
  storage.py         DuckDB schema/migrations, Parquet I/O, integrity check
  screening.py       GWA pixel screening, per-country aggregation + stitching, population filter
  mosaic.py          one seamless regional GWA overlay (no seams at country borders)
  analysis.py        ERA5 ingestion orchestration, statistics (process pool), on-demand low-wind metrics
  api.py             WindResourceDatabase (public Python API)
  jobs.py            background job runner (progress, cancel, resume)
  cli.py             command line
  sources/gwa.py     GWA API client + raster reader
  sources/gwa_global.py  DTU global GWA layer cut per Natural Earth area (multi-continent regions)
  sources/era5.py    ERA5 backends: ARCO Zarr, CDS time-series, synthetic
  sources/population.py  GHS-POP / GHS-LAND grids: land mask, population per ERA5 cell
  web/server.py      FastAPI endpoints
  web/static/        index.html, app.js, app.css
  package.py         results package: cut-in statistics, CSV tables, offline map site, map images, zip
  web/share/         offline map website template (index.html, app.js, style.css, lib/leaflet 1.9.4)
tests/               pytest (offline, synthetic)
config/              demo_nld_synthetic.toml, example_arco.toml, somalia_2024.toml, africa_2024.toml, world_2024.toml
docs/                this documentation
data/                databases (git-ignored)
```

## Database layout

```
<db_path>/catalog.duckdb                       catalogue, screening, statistics, jobs
<db_path>/raw/gwa/<ISO3>/<layer>_<h>m.tif      GWA cache (with sha256, URL, version in gwa_files)
<db_path>/timeseries/era5/<point_id>/<year>.parquet
<db_path>/exports/                             CSV exports; windres_<label>/ + .zip results package
<db_path>/exports/_cache/                      cached cut-in statistics (Parquet)
```
