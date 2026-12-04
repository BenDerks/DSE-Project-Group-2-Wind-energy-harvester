# windres - wind-resource database

Finds windy, inhabited places and stores hourly ERA5 wind for them, for the DSE wind harvester.

1. **Screen**: Global Wind Atlas (250 m) cells with at least 6 m/s and 1 person/km².
2. **Download**: hourly ERA5 wind (10 and 100 m), temperature and pressure for each cell.
3. **Analyse**: Weibull fits, air density and low-wind events at 40-400 m (above 100 m extrapolated).

Current data: 49,870 cells (Africa, Asia, Latin America, Oceania), 2021-2025.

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

| Command | Does |
|---|---|
| `screen` | Global Wind Atlas screening |
| `ingest-era5` | Download ERA5 (resumable) |
| `analyse` | Statistics per cell |
| `package` | Result CSV, maps and offline website |
| `serve` | Local map at http://127.0.0.1:8765 |
| `status` | What is stored |

Sites per technology (the input for the kite and turbine):
`python -m windres.technology_sites --config config/world_2024.toml --out sites.csv --all-cells`

Tests: `python -m pytest -q` (offline, ~7 min).

More detail in `docs/` (methods, sources, data dictionary).
