# User guide

All commands are run from the repository root. `--config` points to a TOML file. Copy one of the
examples in `config/` and edit it.

## 1. Installation

Requirements: Python ≥ 3.11 (tested on 3.14.8, Linux). About 0.5 GB of disk for the demo. Real ERA5
needs about 3 MB (uncompressed) per point per decade of hourly data (see `windres estimate`).

```bash
python -m venv UNTRACKED/.venv
source UNTRACKED/.venv/bin/activate            # Windows PowerShell: UNTRACKED/.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
python -m pytest -q                  # expect: all tests pass, no network used
```

On Windows, if `rasterio` fails to install with pip, use conda instead: `conda env create -f environment.yml`.

The map loads Leaflet, Leaflet.draw and Chart.js from public CDNs (unpkg, jsDelivr) and the basemap
from OpenStreetMap, so the browser needs internet access. The data itself is served locally.

## 2. Authentication (real ERA5 only)

GWA needs no account. ERA5 needs a free ECMWF/Copernicus account:

1. Register at the [Climate Data Store](https://cds.climate.copernicus.eu) and accept the ERA5 licence
   on the dataset page (Download tab → "Terms of use").
2. Copy your personal access token from your CDS profile page.
3. Provide it in **one** of these ways (never in config files or code):
   - environment variable: `export CDSAPI_KEY=...` (PowerShell: `$env:CDSAPI_KEY="..."`)
   - a `.env` file in the repository root (copy `.env.example`; `.env` is git-ignored)
   - `~/.cdsapirc` with the lines `url: https://cds.climate.copernicus.eu/api` and `key: ...`

The ARCO backend sends the key as an `Authorization: Bearer` header to the ECMWF ARCO store. Without
a key it returns HTTP 401 (verified). **Real ERA5 retrieval has not yet been run by the developer**,
so the first real run is also the first integration test. Start with 1-2 points and one year.

## 3. First ingestion

```bash
python -m windres.cli init        --config config/my.toml
python -m windres.cli ingest-gwa  --config config/my.toml    # GWA country GeoTIFFs, cached in <db>/raw/gwa
python -m windres.cli screen      --config config/my.toml    # candidate ERA5 cells
python -m windres.cli estimate    --config config/my.toml    # storage / transfer ESTIMATE, nothing downloaded
python -m windres.cli ingest-era5 --config config/my.toml    # resumable, one Parquet file per point-year
python -m windres.cli analyse     --config config/my.toml
python -m windres.cli status      --config config/my.toml
```

Guards: more than `gwa.max_files_without_confirm` GWA files or `era5.max_points_without_confirm`
ERA5 points stops with an estimate. Re-run with `--confirm` only when the size is acceptable. GWA's
terms say the API "is not to be used for bulk downloads of all countries or datasets"; for large
areas use the DTU global rasters (`docs/SCALING.md`).

For a first real ERA5 test, set a small `region.bbox` and a short period, for example one year.

## 3a. Large regions: population filter and parallel analysis

For a continent, use only the GWA layers screening needs, exclude water and empty land, and analyse
on all cores. `config/africa_2024.toml` is a complete example (55 countries, 2 layers at 100 m).

1. Download the two JRC grids once (no account; ~660 MB zipped) and unzip the `.tif` files:
   ```powershell
   $B = "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL"
   mkdir data/africa/raw/population, data/africa/raw/land
   curl.exe -o data/africa/raw/population/pop.zip "$B/GHS_POP_GLOBE_R2023A/GHS_POP_E2025_GLOBE_R2023A_4326_30ss/V1-0/GHS_POP_E2025_GLOBE_R2023A_4326_30ss_V1_0.zip"
   curl.exe -o data/africa/raw/land/land.zip "$B/GHS_LAND_GLOBE_R2022A/GHS_LAND_E2018_GLOBE_R2022A_54009_1000/V1-0/GHS_LAND_E2018_GLOBE_R2022A_54009_1000_V1_0.zip"
   Expand-Archive data/africa/raw/population/pop.zip data/africa/raw/population
   Expand-Archive data/africa/raw/land/land.zip data/africa/raw/land
   ```
2. In the config:
   ```toml
   [screening]
   land_only = true                        # drop GWA pixels over water
   min_population_density_per_km2 = 1.0    # drop ERA5 cells with fewer people per km2 of land
   population_raster = "raw/population/GHS_POP_E2025_GLOBE_R2023A_4326_30ss_V1_0.tif"
   land_raster = "raw/land/GHS_LAND_E2018_GLOBE_R2022A_54009_1000_V1_0.tif"

   [compute]
   workers = 0                             # analysis processes; 0 = all CPU cores
   ```
3. Run the usual steps; `ingest-gwa` and `ingest-era5` need `--confirm` above the guards.

Excluded cells stay on the map in grey ("Excluded - fewer than N people/km²") and never get ERA5.
Measured for Africa (55 countries, 2024, this laptop): GWA download 110 files / 3.6 GB in ~25 min;
screening ~2 min (41,826 land cells: 13,162 candidates, 18,867 excluded); ERA5 (ARCO) 85 min / 5.3 GB;
analysis on 12 processes 10.6 min. The whole `data/africa` folder is 11 GB (raw GWA + GHSL 4.7 GB).
The map server locks the database: stop it before running CLI jobs on the same `db_path`.

### Windy-area share

`[screening] min_windy_share = 0.25` keeps only cells where at least 25 % of the land reaches the GWA criteria
(e.g. 6 m/s at 100 m); the others are marked `excluded = 'small_windy_area'`. It is part of the screening ID.
ERA5 data already fetched for the dropped cells stays in the database (re-screening never deletes it).

### Screening at another height without downloading it

`[screening] gwa_scale_to_height_m = 40` screens with GWA speeds at 40 m estimated from the downloaded 100 m
layer: every pixel is multiplied by its ERA5 cell's ratio of yearly mean speed at 40 m and 100 m from the latest
analysis (so that analysis must contain both heights); cells without ERA5 data use the 1/7 power law. The
threshold, the windy-area share and the GWA columns then refer to 40 m. World 2024: ratios 0.83-0.93 (median 0.85).

### Results filter on the ERA5 mean speed

```
[results]
min_mean_speed_m_s = 4.0
mean_speed_height_m = 40
```

`windres package` drops analysed cells whose ERA5 yearly mean speed at that height is below the limit
(status `low_mean_speed`, dotted on the map, kept in `screened_cells_<year>.csv`). In the live map the same
cut is the "min mean speed" filter.

## 3b. Several continents: GWA global layer, parallel ERA5, fewer variables

The GWA country API must not be used for bulk downloads of all countries (GWA terms). For several
continents, download the official global layer once and cut it into per-area files.
`config/world_2024.toml` is a complete example (all continents except Europe and North America;
Mexico, Central America and the Caribbean included).

1. Global GWA layer (DTU Data, CC BY 4.0, 14.1 GB, MD5 `1f4fd8a452ff543fd7fc8e68dc3eccc9`) and Natural
   Earth country boundaries (public domain, 5 MB), plus the two JRC grids from §3a:
   ```powershell
   mkdir data/world_2024/raw/gwa_global, data/world_2024/raw/boundaries
   curl.exe -L -C - -o data/world_2024/raw/gwa_global/wind_speed_cog_100m.tif "https://ndownloader.figshare.com/files/54328562"
   curl.exe -L -o data/world_2024/raw/boundaries/ne_10m_admin_0_countries.zip "https://naciscdn.org/naturalearth/10m/cultural/ne_10m_admin_0_countries.zip"
   uv pip install --python UNTRACKED/.venv/Scripts/python.exe pyshp    # pure-Python shapefile reader
   ```
2. Region and data settings:
   ```toml
   [region]
   countries = []                          # [] = every area cut by extract-gwa
   boundaries = "raw/boundaries/ne_10m_admin_0_countries.zip"
   continents = ["Africa", "Asia", "South America", "Oceania", "Seven seas (open ocean)"]
   subregions = ["Central America", "Caribbean"]   # Natural Earth SUBREGION; includes Mexico
   include_overseas_parts = true           # e.g. French Guiana, Reunion; never any part of Russia

   [gwa]
   global_raster_dir = "raw/gwa_global"

   [era5]
   concurrency = 6                         # parallel ARCO downloads (4-8 fill a ~150 Mbit/s link)
   variables = ["u10", "v10", "u100", "v100", "t2m", "sp"]   # 25% less transfer than all 8

   [analysis]
   heights_m = [100, 200, 300, 400]

   [analysis.density]
   method = "era5_dry_hydrostatic"         # needed when d2m is not downloaded
   ```
3. Run:
   ```powershell
   windres extract-gwa --config config/world_2024.toml --workers 4   # cut per area, clip to land
   windres screen      --config config/world_2024.toml
   windres import-era5 --config config/world_2024.toml --from data/africa   # optional: reuse earlier ERA5 (hard links)
   windres ingest-era5 --config config/world_2024.toml --confirm
   windres analyse     --config config/world_2024.toml
   ```
   `import-era5` needs the source database closed (no map server on it).

Heights never need a new ERA5 download: ERA5 provides 10 m and 100 m, and every other height is
computed in `analyse`. Statistics for all `heights_m` are stored, so switching height in the map or the
API is instant. A new height list only needs `analyse` again (minutes).

## 4. Choosing dates and heights

- `[era5] start / end`: the ERA5 period to store (UTC, inclusive dates).
- `[analysis] start / end`: optional sub-period for statistics (defaults to the ERA5 period).
- `[analysis] heights_m`: any heights in 10-500 m AGL. 10 m and 100 m are ERA5 levels; 10-100 m is
  log-interpolated; above 100 m is power-law extrapolated (flagged).
- `[gwa] heights`: GWA country files exist only for 10, 50, 100, 150 and 200 m (300 m returned HTTP 403 when tested).
- `deployment_start_mmdd` + `deployment_months`: a recurring deployment window (for example
  `"11-01"`, 6 months = Nov-Apr). The worst occurrence across years is stored as period `deploy_worst`.

Changing any method setting (thresholds, shear method, density method, dates) gives a **new
`analysis_id`**. Old results stay and are never mixed with new ones.

## 5. Updating the database

- More years: extend `era5.end` and run `ingest-era5`; only missing point-years are fetched.
- New region: add countries or change the bbox, then run `ingest-gwa`, `screen`, `ingest-era5`, `analyse`.
- New method: change `[analysis]` and run `analyse`; raw ERA5 is not downloaded again.
- Integrity check: `status` lists missing files and orphan records.

## 6. Using the map

`python -m windres.cli serve --config config/my.toml` → open http://127.0.0.1:8765

1. **GWA screening**: choose height and thresholds, then **Preview** (live overlay and counts).
   **Save as candidates** persists the screening and defines the ERA5 points.
2. **ERA5 analysis**: choose analysis, height and period. **Fetch ERA5 + analyse candidates** runs
   as a background job (progress and Cancel in the Jobs panel; the UI stays usable).
3. **ERA5 filters**: mean speed, mean power density, Weibull A/k ranges, low-wind threshold, longest
   low-wind event, fraction below threshold, worst 182-day mean, minimum coverage, AND/OR. A
   low-wind threshold other than the stored one is computed on demand and cached.
   **Draw area** limits results to a polygon.

Cell colours: passes ERA5 filters, fails ERA5 filters, insufficient coverage, ERA5 ingested but not
analysed, ERA5 failed, GWA candidate without ERA5, fails GWA screening, excluded by the population
filter (grey). The GWA overlay is one seamless image for all countries; water and excluded cells
are transparent in it. **No fill means "not
processed"**, never "unsuitable"; the dashed rectangle shows the GWA data extent.

## 7. Inspecting a location

Click a cell. The panel keeps **GWA** (long-term means at the representative pixel) separate from
**ERA5** (statistics of the ERA5 series at the chosen height). It shows warnings (synthetic data,
extrapolation, shear fallback, height above boundary layer, coverage below 99 %, poor Weibull fit),
the speed histogram with the Weibull fit, daily means, the monthly climatology and the longest
low-wind events (* = censored by a gap or record boundary).

## 8. Retrieving data in Python

```python
from windres import WindResourceDatabase
db = WindResourceDatabase("data/demo_nld")
print(db.analyses()[["analysis_id", "label"]])
aid = db.analyses().analysis_id.iloc[-1]

locs = db.filter_locations(analysis_id=aid, height_m=200, min_mean_speed_m_s=6.0,
                           low_wind_threshold_m_s=3.0, max_low_wind_event_hours=48,
                           min_data_coverage=0.99)
pid = locs.point_id.iloc[0]
ts = db.get_wind_timeseries(pid, height_m=200, analysis_id=aid, start="2021-01-01", end="2021-12-31")
print(ts.attrs["height_info"]["height_method"], ts.attrs["dataset_ids"])
raw = db.get_raw_timeseries(pid)                 # untransformed ERA5 columns
ev = db.low_wind_events(pid, 200, 3.0, aid)       # every event, with censoring flags
db.export(locs, "data/demo_nld/exports/candidates.csv")
```

`filter_locations` accepts the criteria listed in `windres.api.FILTER_FIELDS`, plus `period`,
`logic="and"|"or"`, `bbox`, `polygon`, `countries`, `return_all`. Unknown names raise an error, so a
typo cannot silently disable a filter. `power_curve_metrics(...)` gives generator-only yield and
capacity factor for a power curve you supply. It is not system reliability.

The Parquet files can also be queried directly:
```python
import duckdb
duckdb.sql("SELECT * FROM 'data/demo_nld/timeseries/era5/e5_577_0737/*.parquet' LIMIT 5")
```

## 9. Exporting

- Map: **Export CSV** downloads the current filter result with the analysis ID, height, period,
  filters and thresholds in every row.
- CLI: `python -m windres.cli filter --config ... --height 200 --filters '{"min_mean_speed_m_s": 6}' --low-threshold 3 --out out.csv` (`.csv`, `.parquet` or `.xlsx`).

### Results package to send to other people

```
python -m windres.cli package --config config/world_2024.toml            # cut-in 6 m/s by default
python -m windres.cli package --config config/world_2024.toml --cutin 4 --out D:/share/wind_2024
```

Writes `<db_path>/exports/windres_<label>/` and a zip next to it (world 2024: 66 MB folder, 34 MB zip, about
1 minute; the cut-in statistics take another 2 minutes the first time and are then cached in `exports/_cache`).
Stop `serve` first: the command needs the database.

| In the package | Content |
|---|---|
| `Open the map.html`, `map/` | offline map website (Leaflet included, no server, no internet). Mean speed and power density at 40–400 m, time at or above the cut-in speed and the longest spell below it at 40, 100 and 200 m. 0.5° blocks when zoomed out, 0.25° cells when zoomed in, a details panel per cell, `index.html#lat,lon` links. Optional street-map background (CARTO/OpenStreetMap, needs internet). |
| `data/wind_results_<year>.csv` | one row per analysed cell: speeds, power density, Weibull, percentiles at 40–400 m; seasonal means; cut-in statistics at 40, 100 and 200 m |
| `data/screened_cells_<year>.csv` | every screened cell with its status (analysed, below the GWA threshold, too little windy land, sparsely inhabited) |
| `data/data_dictionary.csv` | columns and units |
| `images/` | 12 world map PNGs (7,300 px wide) and one PDF |
| `README.md` | how to open it, method, limitations, sources and required credits |

Cut-in statistics: share of hours with V ≥ cut-in; spells = runs of consecutive hours with V < cut-in
(longest three, count ≥ 24 h and ≥ 72 h, mean); missing hours split spells; spells touching the start or end
of the record are flagged as censored. Same height conversion as the analysis.

## 10. Resuming interrupted jobs

Every ERA5 point-year is written atomically and recorded in `era5_point_years`. If a job stops
(crash, Ctrl-C, closed laptop), run the same command again or press the button again: completed
point-years are skipped, failed ones are retried. Jobs left `running` by a previous server process
are shown as `interrupted`.

## AI attribution reminder

This code was developed with AI assistance. For deliverables, cite "Communication with Perplexity,
dd. 25 November 2026", keep screenshots of the exchange in the logbook, and verify the methods
before you use the results.
