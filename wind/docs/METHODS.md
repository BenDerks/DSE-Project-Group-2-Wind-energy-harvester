# Methods and limitations

## Screening (GWA)

Each GWA pixel passes if all (AND) or any (OR) of the chosen criteria hold at the chosen GWA height:
mean speed, power density, combined Weibull A and k (min/max). NaN pixels are "no data" and are
not counted as failing. Passing pixels are grouped into the ERA5 0.25° cell whose centre is nearest.
Cell statistics are computed on GWA pixels only. GWA values are never mixed into ERA5 statistics.

The GWA combined Weibull A/k is an all-sector fit published by GWA. windres does not average
directional-sector Weibull parameters.

Countries are screened one at a time. Each country is reduced to per-cell sums, counts and maxima,
and these partial results are combined (stitched), so a cell on a border uses the pixels of every
country it touches. The result is identical to screening the whole region at once; memory depends
on the largest country only.

## Population and land filter (optional)

Enabled with `screening.land_only` and/or `screening.min_population_density_per_km2`.
Uses JRC GHS-POP (residents, epoch 2025, 30″ grid) and GHS-LAND (land area per 1 km pixel, epoch
2018, Mollweide). GHS-LAND is reprojected once (area-weighted average, open sea counted as 0 land)
onto the GHS-POP grid and cached in `raw/population/`.

- **Water (`land_only`)**: a GWA pixel is used only if the land fraction of its 30″ pixel is ≥ 0.5.
  Cells with no land pixels disappear. Resolution ≈ 1 km, so the coastline is approximate to ~1 km.
- **Sparsely inhabited (`min_population_density_per_km2`)**: density of an ERA5 cell =
  GHS-POP residents in the cell ÷ GHS-LAND land area of the cell [people/km²]. Cells below the
  threshold keep their GWA statistics but get `excluded = 'sparsely_inhabited'`; they are never
  ERA5 candidates and the map shows them grey (and the GWA overlay transparent there).
- Limits: GHS-POP epoch 2025 is a projection from census data; nomadic and seasonal populations
  are poorly represented. A cell-level density hides small settlements in otherwise empty cells.

## ERA5 to height z

Wind speed: V = √(u² + v²) at 10 m and 100 m.

| z | Method |
|---|---|
| 10 m, 100 m | ERA5 directly |
| 10 < z < 100 m | log-height interpolation, V(z) = V10 + (V100 − V10)·ln(z/10)/ln(10) |
| 100 < z ≤ 500 m | power law from 100 m: V(z) = V100·(z/100)^α |

α per hour = ln(V100/V10)/ln(10), defined only when both speeds ≥ 1 m/s (`v_min_m_s`) and within
[−0.2, 0.8]. Otherwise the point's median α is used, and the fraction of such hours is stored
(`frac_hours_alpha_fallback`). Options: `power_law_median` (one α per point), `power_law_fixed`
(assumed α = 1/7, flagged as assumed).

**Extrapolation uncertainty.** A 10-100 m shear exponent applied up to 500 m assumes a monotonic
power-law profile through, and often above, the surface layer. It cannot show low-level jets,
stable-night decoupling, or the top of the boundary layer. The error grows with height and is
largest in stable conditions. ERA5 model levels or pressure levels would be needed to check it. The
share of hours with z above ERA5's boundary-layer height (`frac_hours_height_above_blh`) is stored
as a warning indicator. It is not a correction. Treat values above 100 m as indicative. Before
using them for design, compare them with measurements (lidar, sodar or masts) or a model-level
product.

## Air density

ρ_s = (p − e)/(R_d T) + e/(R_v T) at the surface, with e from the 2 m dew point (Bolton 1980).
At height: ρ(z) = ρ_s·(1 − Γ(z − 2)/T)^(g/(R_d Γ) − 1) with Γ = 0.0065 K/m (a standard-atmosphere
lapse-rate assumption). If thermodynamic fields are missing, ρ = 1.225 kg/m³ is used and flagged.
`era5_dry_hydrostatic` uses the same equations with e = 0 (no dew point downloaded). Humid air is lighter;
the dry value is higher by about 0.378·e/p, at most ~1.5 % in hot humid climates (e ≈ 4 kPa).

## Statistics

- Mean power density = mean(½ ρ V³) over hours, never ½ ρ V̄³ (Jensen's inequality; a test checks this).
- Weibull: two-parameter MLE (location 0) on V > calm threshold (default 0 m/s); the calm fraction is
  reported separately. Diagnostics: KS statistic, Weibull-plot R², and fit/empirical mean and mean-V³
  ratios. If the cube ratio differs from 1 by more than 10 %, use the empirical power density.
- Low-wind event: a maximal run of consecutive valid hours with V < threshold (strict). Missing values
  and timestamp gaps > 1.5 steps end a run. A run that touches a gap or the record boundary is
  flagged as censored (its true length may be longer).
- Seasons: hours outside the season are masked, so events are censored at season boundaries.
- Rolling worst window: 182-day windows of daily sums with ≥ 90 % valid hours.
- Deployment window: every yearly occurrence fully inside the record. `deploy_worst` is the occurrence
  with the lowest mean power density (≥ 90 % coverage). All occurrences are listed.
- ERA5 is not bias-corrected. Comparing the ERA5 mean with the GWA mean for the same cell is a
  plausibility check, not a correction.

## What these numbers are not

- **Not reliability.** The fraction of hours above a wind threshold is a resource statistic. Meeting
  "20 kW, 99 % of the time" depends on the generator power curve, cut-in/cut-out, availability,
  storage capacity and efficiency, auxiliary loads and dispatch rules. This needs a chronological
  dispatch simulation driven by `get_wind_timeseries`.
- **Longest low-wind event ≠ storage autonomy.** Storage must also cover the recovery after an event
  and events that follow each other closely, and depends on the load and the charging power.
- **Not extremes.** ERA5 hourly means smooth out gusts. `max_hourly_speed_m_s` is not an
  IEC 61400 design wind speed. Extreme-wind analysis needs dedicated methods and data.
- **Grid scale.** One ERA5 series represents a ~25-30 km cell. Local terrain effects at a site are in
  GWA's means, not in the ERA5 chronology.
- **Synthetic data.** The demo database's ERA5 values are artificial.

## Verification performed

`tests/` (37 tests, all passing on Python 3.14.8): speed from components, PD vs cube of mean,
density limits, direct/log/power-law height conversion, α fallback flagging, height bounds, raw data
not modified, Weibull MLE recovery (n = 50,000), calms, missing values, low-wind events with gaps,
missing timestamps and censoring, strict threshold, rolling worst window, GWA screening and AND/OR
logic, ERA5 cell deduplication, bulk guards, resume, UTC normalisation, raw-vs-derived separation,
analysis_id hashing, filter results vs a manual pandas filter, on-demand threshold vs direct
computation, polygon filter, power-curve metrics, web API smoke test.

Not performed: validation against measurements; comparison of real ERA5 extracts with an independent
tool; real ERA5 retrieval.
