# Data dictionary

Units are SI. Times are UTC, stored as naive timestamps for the start of each hourly sample (ERA5
convention). Heights are metres above ground level (AGL).

## Identifiers

| ID | Format | Meaning |
|---|---|---|
| `point_id` | `e5_{ilat:03d}_{ilon:04d}` | ERA5 0.25° grid point; `lat = ilat·0.25 − 90`, `lon = ilon·0.25 − 180`. One raw series per point. |
| `cell_id` | same as `point_id` | the 0.25° screening cell centred on that ERA5 point |
| `location_id` | `gwa_{lat_idx:05d}_{lon_idx:06d}` | GWA representative pixel (index on a global 0.0025° grid) |
| `screening_id` | `sc_` + hash | region + countries + GWA criteria + bbox |
| `analysis_id` | `an_` + hash | all method settings + `METHOD_VERSION` |
| `dataset_id` | e.g. `GWA4_country`, `ERA5_arco`, `SYNTHETIC_ERA5_STANDIN` | provenance |

## Tables (catalog.duckdb)

| Table | Key | Content |
|---|---|---|
| `meta` | key | schema/software version, creation time |
| `datasets` | dataset_id | name, version, provider, URL, licence, attribution, `is_synthetic` |
| `gwa_files` | iso3, layer, height_m | cached file path, source/resolved URL, GWA version, sha256, CRS (declared/used), bounds, status |
| `screening_runs` | screening_id | criteria JSON, counts |
| `screening_cells` | screening_id, cell_id | `n_gwa_pixels` (valid pixels), `n_pass`, `pass_fraction`, `pass_area_km2`, `gwa_ws_mean_all`, `gwa_ws_mean_pass`, `gwa_ws_max` [m/s], `gwa_pd_mean_pass` [W/m²], passing-pixel centroid, `rep_location_id`; population filter (schema 2, NULL when off): `population` [residents], `land_area_km2`, `pop_density_per_km2` [people/km² of land], `excluded` (`sparsely_inhabited` or NULL). A cell is an ERA5 candidate when `n_pass > 0` and `excluded` is NULL. |
| `locations` | location_id | representative pixel lat/lon, grid, ISO3 |
| `gwa_point_values` | location_id, layer, height_m | GWA value at the pixel (ws m/s, pd W/m², A m/s, k −) |
| `location_era5_link` | location_id, point_id | method `nearest_era5_grid_point`, `distance_km` |
| `era5_points` | point_id | lat, lon |
| `era5_point_years` | point_id, year | status `ok` (≥ 99 % hours) / `partial` / `insufficient` / `failed`, `n_samples`, `n_expected`, dataset, backend, path, message |
| `analyses` | analysis_id | label, settings JSON, software version |
| `era5_stats` | analysis_id, point_id, height_m, period | indexed columns below + full `stats_json` |
| `era5_monthly` | analysis_id, point_id, height_m, year, month | mean speed, mean PD, coverage |
| `lowwind_cache` | analysis_id, point_id, height_m, period, threshold | on-demand low-wind metrics |
| `jobs` | job_id | kind, params, status, progress, message |

`period` ∈ `full`, `DJF`, `MAM`, `JJA`, `SON`, `deploy_worst`.

## Raw ERA5 Parquet columns

`time`, `u10`, `v10`, `u100`, `v100` [m/s], `t2m`, `d2m` [K], `sp` [Pa], `blh` [m]; float32, zstd.

## Statistics (`era5_stats` columns and `stats_json` keys)

| Key | Unit | Definition |
|---|---|---|
| `mean_speed_m_s` | m/s | mean of valid hourly V(z) |
| `mean_pd_w_m2` | W/m² | mean of ½ ρ(t) V(t)³ |
| `cube_of_mean_pd_w_m2` | W/m² | ½ ρ̄ V̄³, shown only to contrast with the correct value |
| `mean_rho_kg_m3` | kg/m³ | mean air density at z |
| `weibull_A`, `weibull_k` | m/s, − | MLE on V > calm threshold (`weibull_method = mle_loc0`), `fit_ok`, `n_fit`, `calm_fraction` |
| `ks_stat`, `weibull_plot_r2`, `mean_ratio_fit_emp`, `cube_ratio_fit_emp` | − | fit diagnostics (fit/empirical moment ratios) |
| `p01_speed` … `p99_speed` | m/s | percentiles 1, 5, 10, 25, 50, 75, 90, 95, 99 |
| `max_hourly_speed_m_s` | m/s | maximum hourly-mean speed (not a gust or design extreme) |
| `frac_above_high_threshold` | − | fraction of hours with V ≥ `high_threshold_m_s` |
| `low_threshold_m_s`, `frac_below_threshold` | m/s, − | fraction of valid hours with V < threshold |
| `n_low_events`, `max_low_event_h`, `max_low_event_uncensored_h`, `max_low_event_is_censored`, `mean_low_event_h`, `p95_low_event_h`, `n_low_events_ge_24h`, `n_low_events_ge_72h` | h | low-wind event statistics |
| `worst_window_mean_speed_m_s`, `worst_window_mean_speed_start`, `worst_window_mean_pd_w_m2`, `worst_window_frac_below`, `rolling_window_days`, `n_rolling_windows` | | worst rolling 182-day window (full period only) |
| `interannual_cv_speed`, `n_complete_years` | − | CV of annual means (years ≥ 90 % complete) |
| `coverage`, `n_valid`, `n_expected` | −, h | data completeness for the period |
| `height_method` | | `direct`, `log_interp`, `power_law_hourly`, `power_law_median`, `power_law_fixed` |
| `extrapolated` | bool | height > 100 m |
| `alpha_median`, `alpha_p10`, `alpha_p90`, `frac_alpha_undefined`, `frac_alpha_out_of_range`, `frac_hours_alpha_fallback`, `alpha_source`, `alpha_fallback_value` | − | shear exponent diagnostics |
| `frac_hours_height_above_blh` | − | fraction of hours with z above ERA5 boundary-layer height |
| `density_method` | | `era5_moist_hydrostatic` or `constant_assumed` |
| `occurrence_start`, `n_occurrences`, `occurrences`, `max_low_event_h_all_occurrences` | | `deploy_worst` only |
