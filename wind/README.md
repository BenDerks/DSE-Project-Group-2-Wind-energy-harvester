# windres - wind-resource database

Finds windy, inhabited places and stores hourly ERA5 wind for them.

1. **Screen**: Global Wind Atlas (250 m) cells with at least 6 m/s and 1 person/km².
2. **Download**: hourly ERA5 wind (10 and 100 m), temperature and pressure for each cell.
3. **Analyse**: Weibull fits, air density and low-wind events at 40-400 m (above 100 m extrapolated).

Current study (`config/world_2024.toml`): 49,870 cells (Africa, Asia, Latin America, Oceania), ERA5 2024.

## Install

```
pip install -r requirements.txt
pip install -e .
```

Data and the CDS key are not in git. Put the data in `UNTRACKED/data/` and the key in
`UNTRACKED/.env` (see `.env.example`).

## Run

```
python -m windres.cli <command> --config config/world_2024.toml
```

| Command            | Does                                                      |
| ------------------ | --------------------------------------------------------- |
| `extract-gwa`      | Cut the global Global Wind Atlas layer per country        |
| `screen`           | Global Wind Atlas screening -> candidate ERA5 cells       |
| `ingest-era5`      | Download ERA5 (resumable)                                 |
| `ingest-elevation` | Ground elevation per cell (ERA5 orography)                |
| `analyse`          | Statistics per cell                                       |
| `sites`            | Result table per technology (the kite and turbine input)  |

`sites` options: `--out FILE` (required), `--turbine-height 40`, `--kite-height 225`, `--all-cells`
(every inhabited cell with ERA5 statistics), `--cell-set` (every land cell). The project tables:

```
python -m windres.cli sites --config config/world_2024.toml --out wind_results_2024_all_cells.csv --all-cells
python -m windres.cli sites --config config/world_2024.toml --out cell_set_all_land_cells.csv --cell-set
```

Code: `config` (settings, ERA5 grid), `storage` (DuckDB + Parquet), `era5` (download, orography),
`gwa` (GWA layer, population/land grids), `screening`, `stats` (height conversion, density, Weibull,
low-wind events), `analysis` (ingest and per-cell statistics), `results` (tables), `cli`.

Tests (offline, synthetic data): `python -m pytest -q`; `tests/module` checks one module at a time, `tests/subsystem`
the chain screening -> ERA5 ingest -> analysis -> result tables.

`coverage_maps/` has the cells where the turbine and the kite deliver 30 kW.

## Data sources

- Global Wind Atlas 4, global layer `wind_speed_cog_100m.tif` (DTU Data), CC BY 4.0.
- ERA5 hourly data on single levels, Hersbach et al. (2023), C3S CDS, DOI 10.24381/cds.adbb2d47, CC BY 4.0.
- GHS-POP R2023A and GHS-LAND R2022A, © European Union, European Commission JRC, CC BY 4.0.
- Natural Earth admin-0 countries 1:10m, public domain.
