# Scaling from the demo to large regions

Do the steps in order and check each one before moving to the next.

## 1. Prove correctness on one small real case

- Choose a bbox of 1-4 ERA5 cells and one year; backend `arco` (or `cds_timeseries`).
- Compare one point's 100 m speed against an independent ERA5 extract (for example a CDS
  web-form download for the same grid point) and against `ingest` statistics.
- Record the measured transfer time and the size of `timeseries/` per point-year. This replaces the
  estimate in `windres estimate`.

## 2. Regional (one or a few countries)

- GWA country API, a few countries at a time (bulk guard active). `request_delay_s` ≥ 2 s.
- ERA5: candidate points are grouped in 2° blocks, so neighbouring points share Zarr chunks. Run
  long jobs from the CLI in a terminal (they resume after interruption).
- Disk: about `points × years × 8760 × 8 × 4 B` uncompressed. For example, 1,000 points × 10 years ≈ 2.8 GB.

## 3. Continental / global

- **GWA**: do not loop the country API over all countries (forbidden by the GWA terms). Download the
  needed global layers once from [DTU Data](https://data.dtu.dk/articles/dataset/Global_Wind_Atlas_4/28955267)
  (about 363 GB for everything; only one or two layers/heights are needed for screening) and set
  `gwa.global_raster_dir`. Screen in tiles (for example 10° × 10°) with windowed reads. Store the
  pass masks as Cloud-Optimised GeoTIFF tiles and serve them as map tiles (overview levels) instead
  of one PNG. **Done for several continents** (`extract-gwa`, `config/world_2024.toml`): the 14 GB global
  wind-speed layer at 100 m (downloaded in 15 min) is cut per Natural Earth area and clipped to land
  (197 areas, 3.7 GB, 5.3 min). *A tile server for a global GWA overlay is not implemented.*
  **Continent via the country API (done for Africa):** only the layers screening needs (wind speed and
  power density at 100 m: 55 countries × 2 = 110 files, 3.6 GB) with the 2 s request delay. Screening
  runs country by country and stitches the per-cell results (memory = largest country), and the map
  draws one seamless overlay (`/api/gwa/mosaic.png`).
- **Population filter**: `screening.land_only` + `min_population_density_per_km2` (JRC GHS-POP/GHS-LAND)
  removes water and empty land before ERA5. For Africa at 1 person/km²: 41,826 land cells → 18,867
  excluded (1.5 M of 1.53 bn people) → 13,162 ERA5 candidates at ≥ 6 m/s GWA.
- **ERA5 transfer (measured, Africa 2024)**: 13,162 point-years from ARCO in 85 min (~155 points/min),
  0.41 MB Parquet per point-year (5.3 GB). Analysis: 10.6 min on 12 processes (0.048 s/point).
- **Measured, Africa + Asia + Latin America + Oceania 2024** (`world_2024.toml`, 16 logical cores, Wi-Fi):
  screening 138,189 cells → 49,870 candidates (63,172 sparsely inhabited) in 8.5 min; 13,136 Africa
  point-years imported by hard link in 27 s (`import-era5`); 36,734 new points as 1,712 blocks of 2° × 2°,
  6 in parallel, 6 variables: 2 h 24 min (~12 MB/s, 0 failures); 17 GB Parquet in total. Analysis
  (4 heights × 5 periods, 16 processes): ~25 min on mains power (it took 80 min here because the laptop
  ran on battery for 50 min at reduced clock: keep large runs plugged in). Cut-in statistics for the
  results package: 104 s. Whole database folder 36 GB (raw 18 GB incl. the 14 GB global layer).
- **Number of ERA5 points**: land within ±60° latitude has roughly 200,000 ERA5 cells. A strict GWA
  screen cuts this a lot, but a global hourly 10-year store is still ~0.5-1 TB. Options: tighten
  screening; store fewer years; store the deployment-season months only; or keep only statistics
  for points that fail early ERA5 filters.
- **Processing**: analysis is per point and runs in a process pool (`[compute] workers`, 0 = all
  cores; workers read Parquet and return rows, the parent is the only DuckDB writer and writes in
  batches of 200 points). Measured on real ERA5, 1 year, 8 heights × 6 periods: 0.41 s/point serial,
  0.11 s/point with 12 processes (96-point test; identical results).
- **Map**: zoomed out (≤ 5) the server sends 0.5° blocks, zoomed in only the cells in view
  (`/api/cells?agg=0.5` / `?bbox=`, column format). The offline map in the results package holds all
  138,189 cells in an 11 MB script and draws them on canvas tiles in the browser.
- **Above 100 m**: a profile cross-check with ERA5 pressure levels (6-hourly) or model levels is a
  natural next step before trusting 300-500 m values anywhere.

## 4. Database maintenance

- DuckDB file and Parquet tree can be copied or backed up as one folder.
- Schema migrations run on open (`storage.MIGRATIONS`); `schema_version` is stored in `meta`.
- New method → new `analysis_id`. Delete old analyses with
  `DELETE FROM era5_stats WHERE analysis_id = '...'` (also `era5_monthly`, `lowwind_cache`, `analyses`).
