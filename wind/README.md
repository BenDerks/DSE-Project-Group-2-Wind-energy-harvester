# windres - local wind-resource database and screening map

Two-stage wind-resource screening for the DSE wind harvester:

1. **GWA screening** - Global Wind Atlas (GWA 4) 250 m long-term mean layers (mean speed, power
   density, combined Weibull A/k at 10/50/100/150/200 m) are thresholded pixel by pixel. Passing
   pixels are grouped into the ERA5 0.25° grid cells that contain them.
2. **ERA5 chronology** - one hourly ERA5 series per candidate ERA5 grid point (u/v at 10 m and
   100 m, 2 m temperature and dew point, surface pressure, boundary-layer height) is stored once and
   reused. Statistics at 10-500 m are derived from that series and saved under a versioned `analysis_id`.

A local web map (FastAPI + Leaflet) shows the GWA overlay, cell statuses and ERA5 filter results.
A Python API (`WindResourceDatabase`) gives the same data to later analyses.

**Important limits**
- Resource statistics (including the longest low-wind event) are not delivered-power reliability or
  storage sizing. Those need a time-domain dispatch model with the load, storage and losses.
- ERA5 has no wind above 100 m in the single-level product. Values above 100 m are power-law
  extrapolations, flagged everywhere (see `docs/METHODS.md`).
- The demo database uses **synthetic** ERA5 stand-in data. It is labelled as synthetic in the
  database, the API and the map, and must not be used for design.

## Status (what has been executed)

| Item | Status |
|---|---|
| GWA 4 country-file download (NLD, 3 heights × 4 layers) | executed against the live GWA API |
| GWA screening → 263 ERA5 cells, 262 candidates (≥ 7 m/s @ 100 m) | executed |
| ERA5 ingestion, synthetic backend, 262 points × 2020-2024 | executed |
| Analysis (8 heights × 6 periods × 262 points) | executed |
| `pytest` suite (54 tests + 1 skipped, synthetic/offline) | executed, passing |
| Web map, detail panel, table, export (headless browser) | executed |
| Real ERA5 via ECMWF ARCO Zarr: Somalia 2024 (`config/somalia_2024.toml`, 601 points) | executed |
| **Africa 2024** (`config/africa_2024.toml`): GWA 110 files (55 countries × 2 layers @ 100 m), 3.6 GB, ~25 min | executed |
| Africa screening with population/land filter (≥ 1 person/km², ≥ 6 m/s GWA): 41,826 land cells → 13,162 candidates, 18,867 excluded, ~2 min | executed |
| Africa real ERA5 (ARCO), 13,162 points × 2024: 85 min, 5.3 GB Parquet, 0 failures | executed |
| Africa analysis (8 heights × 5 periods), 12 processes: 10.6 min; catalog 0.85 GB; whole folder 11 GB | executed |
| **Africa, Asia, Latin America, Oceania 2024** (`config/world_2024.toml`): GWA 4 global layer 14 GB, cut into 197 areas (5 min) | executed |
| Screening (≥ 6 m/s GWA, ≥ 1 person/km²): 138,189 cells → 49,870 candidates, 63,172 excluded, 8.5 min | executed |
| ERA5 (ARCO, 6 variables, 6 downloads in parallel): 13,136 points reused from Africa + 36,734 new, 2 h 24 min, 0 failures | executed |
| Analysis at 100/200/300/400 m × 5 periods, 16 processes: 80 min (50 min of it on battery); folder 36 GB | executed |
| 40 m added (log-interpolated 10-100 m) to the same analysis: 49,870 points in 7 min | executed |
| Re-screening with ≥ 25 % of a cell's land at ≥ 6 m/s GWA (`min_windy_share`): 23,285 cells kept, 6 min | executed |
| Screening at 40 m without a new download (GWA 100 m × each cell's ERA5 40/100 m ratio, `gwa_scale_to_height_m`): 10,576 cells kept, 6 min | executed |
| Results filter ERA5 mean speed at 40 m ≥ 4 m/s (`[results]`): 8,486 cells in the package | executed |
| Results package (`windres package`): offline map website, CSV, 12 map images + PDF, cut-in 6 m/s statistics at 40/100/200 m; 28 MB zip | executed |
| Cell elevation (`windres ingest-elevation`: ERA5 model orography, one 3 MB CDS download) and mean air density at 40-400 m added to `wind_results_2024.csv` | executed |
| Europe, North America, global | **not executed**; see `docs/SCALING.md` |

Known source gap: ARCO `u100` is missing from 2024-10-22 to year end for one 4 × 4-cell chunk in
eastern Madagascar (21.5°S, 48.0-48.25°E; 2 candidate points, coverage 0.81). Those points show as
"insufficient data coverage". ERA5 100 m mean is a median 0.87 × the GWA cell mean (r = 0.81); Somalia
points are bit-identical to the single-country run.

Data, the virtual environment and the CDS key (`.env`) are in `UNTRACKED/` (not for GitHub). The earlier
runs (demo, Somalia, Africa, test_5y), their configs, old exports and the unused
`sources/solar.py` are in `UNTRACKED/OLD/`; only `UNTRACKED/data/world_2024` and `UNTRACKED/data/delft_2024` are in use.

## Quick start

```bash
python -m venv UNTRACKED/.venv && source UNTRACKED/.venv/bin/activate          # Windows: UNTRACKED/.venv\Scripts\activate
pip install -r requirements.txt && pip install -e .
python -m pytest -q                                          # offline tests
python -m windres.cli ingest-gwa  --config config/demo_nld_synthetic.toml   # ~70 MB, 12 files
python -m windres.cli screen      --config config/demo_nld_synthetic.toml
python -m windres.cli ingest-era5 --config config/demo_nld_synthetic.toml   # synthetic stand-in
python -m windres.cli analyse     --config config/demo_nld_synthetic.toml   # ~6 min on 2 cores
python -m windres.cli serve       --config config/demo_nld_synthetic.toml   # http://127.0.0.1:8765
```

Then read **[docs/USER_GUIDE.md](docs/USER_GUIDE.md)**.

## Documents

| File | Content |
|---|---|
| [docs/USER_GUIDE.md](docs/USER_GUIDE.md) | installation, authentication, first ingestion, map, Python use, export, resume |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | design, data flow, repository layout |
| [docs/SOURCES.md](docs/SOURCES.md) | verified data sources, access methods, licences |
| [docs/DATA_DICTIONARY.md](docs/DATA_DICTIONARY.md) | tables, columns, units, identifiers |
| [docs/METHODS.md](docs/METHODS.md) | equations, height conversion, statistics, limitations |
| [docs/SCALING.md](docs/SCALING.md) | moving from the demo to large regions or global coverage |

## Attribution

GWA: "Global Wind Atlas 4.0, a free, web-based application developed, owned and operated by DTU",
CC BY 4.0. ERA5: Hersbach et al. (2023), ERA5 hourly data on single levels from 1940 to present,
Copernicus Climate Change Service (C3S) Climate Data Store, DOI 10.24381/cds.adbb2d47, licence CC BY 4.0.
Basemap © OpenStreetMap contributors.
