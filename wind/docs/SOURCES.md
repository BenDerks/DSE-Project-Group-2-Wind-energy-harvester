# Data sources and access methods

Checked on 25 November 2026. "Tested" means a request was made from the development sandbox.

## Global Wind Atlas (GWA 4)

| Item | Finding |
|---|---|
| Access | GIS API documented on the [GWA GIS files page](https://globalwindatlas.info/en/download/gis-files): the download URL pattern can be used as an API. |
| Terms | Same page: "This API service is not to be used for bulk downloads of all countries or datasets." → windres refuses large GWA jobs unless `--confirm` is given. |
| URL (tested) | `https://globalwindatlas.info/api/gis/country/NLD/wind-speed/100` → HTTP 302 → `https://gwa.cdn.nazkamapps.com/country_tifs_v4/NLD_wind-speed_100m.tif` (GeoTIFF, about 6 MB) |
| Layers used | `wind-speed`, `power-density`, `combined-Weibull-A`, `combined-Weibull-k` |
| Heights | 10, 50, 100, 150, 200 m. Height 300 returned HTTP 403. |
| Grid | EPSG:4326, 0.0025° pixels, NaN nodata. The Weibull A/k files had no CRS tag; EPSG:4326 is assumed and recorded in `gwa_files.crs_used`. |
| Content | Long-term mean wind climate (GWA documents 2008-2017 for GWA 3/4 inputs), 250 m. Combined Weibull parameters are an all-sector fit; see the [GWA 4 dataset description](https://data.dtu.dk/articles/dataset/Global_Wind_Atlas_4/28955267) and the [GWA key features](https://globalwindatlas.info/about/KeyFeatures). |
| Global rasters | DTU Data hosts the global GWA 4 GeoTIFFs ([data.dtu.dk](https://data.dtu.dk/articles/dataset/Global_Wind_Atlas_4/28955267), about 363 GB in total) → use these for large areas instead of the country API. |
| Licence | CC BY 4.0 (attribution in README). |
| Global layer used | `wind_speed_cog_100m.tif` (cloud-optimised GeoTIFF, 144,000 x 57,600 px, 0.0025 deg, 80 N-64 S, float32, NaN nodata, ZSTD, overviews), [direct link](https://ndownloader.figshare.com/files/54328562), 14,074,635,333 bytes, MD5 `1f4fd8a452ff543fd7fc8e68dc3eccc9` (verified after download, 2026-11-26). Same pixel grid as the country API files; a Kenya cut was bit-identical to the API file. |

## Country and territory boundaries (Natural Earth)

| | |
|---|---|
| Dataset | Natural Earth admin-0 countries 1:10m (v5.x), [download](https://naciscdn.org/naturalearth/10m/cultural/ne_10m_admin_0_countries.zip) (zip, 4.9 MB) |
| Use | Selecting areas by `CONTINENT`/`SUBREGION` and clipping the global GWA layer per area (`sources/gwa_global.py`). Read with `pyshp`. |
| Licence | Public domain ("Made with Natural Earth"). Boundaries are de facto lines; disputed areas follow Natural Earth's choices. |

## ERA5 hourly single levels

| Item | Finding |
|---|---|
| Dataset | ERA5 hourly data on single levels from 1940 to present (C3S CDS), DOI 10.24381/cds.adbb2d47, 0.25°, hourly. |
| Variables used | 10 m and 100 m u/v wind, 2 m temperature, 2 m dew point, surface pressure, boundary-layer height. |
| Backend `arco` (default) | ECMWF Analysis-Ready Cloud-Optimised Zarr, geo-chunked: `https://arco.datastores.ecmwf.int/cadl-arco-geo-002/arco/reanalysis_era5_single_levels/sfc/geoChunked.zarr` — documented in the [ARCO single-levels user guide](https://confluence.ecmwf.int/spaces/CKB/pages/505390919/ERA5+hourly+Analysis+Ready+Cloud+Optimised+ARCO+data+on+single+levels+from+1940+to+present+Product+User+Guide+PUG), which says access uses the CDS API key. Tested without a key: HTTP 401. **Not tested with a key.** |
| Backend `cds_timeseries` | CDS dataset [reanalysis-era5-single-levels-timeseries](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels-timeseries?tab=overview) (served from the same geo-chunked ARCO store; a "Location" is rounded to the nearest 0.25° grid point and an "Area" is limited to 5° × 5°, per the ARCO user guide) via `cdsapi`. The request fields `variable` and `data_format` match the dataset page; the `location` and `date` field layout is **unverified**. Check it against the dataset's "Show API request" before use. |
| Remote access is a download | Zarr reads move whole chunks over the network into memory; nothing is "zero download". `estimate` gives a size estimate before a job. |
| Not used | [Google ARCO-ERA5](https://github.com/google-research/arco-era5): public, but chunked one hour × global grid, so a long point series would move far more data than it keeps. [Earth Data Hub ERA5](https://earthdatahub.destine.eu/collections/era5/datasets/era5-single-levels-atmosphere): an alternative (API key, 1080 × 60 × 60 chunks); backend not written. |
| Above 100 m | The ERA5 [pressure-level ARCO data](https://confluence.ecmwf.int/spaces/CKB/pages/639215289) are 6-hourly only, so they are too coarse for hourly 500 m series; possible future profile cross-check. |
| Licence | CC BY 4.0; cite Hersbach et al. (2023) and C3S. |

## Population and land (JRC GHSL, optional filter)

| | |
|---|---|
| Population | GHS-POP R2023A, epoch 2025, 30 arcsec, EPSG:4326, residents per pixel (0 over water and empty land). [Download](https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/GHS_POP_GLOBE_R2023A/GHS_POP_E2025_GLOBE_R2023A_4326_30ss/V1-0/) (zip, 484 MB, global). |
| Land | GHS-LAND R2022A, epoch 2018, 1 km, Mollweide (ESRI:54009), land area [m²] per pixel; nodata = open sea, 0 = inland water. [Download](https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/GHS_LAND_GLOBE_R2022A/GHS_LAND_E2018_GLOBE_R2022A_54009_1000/V1-0/) (zip, 176 MB, global). |
| Access | Plain HTTPS download, no account. Unzip the `.tif` into `<db>/raw/population/` and `<db>/raw/land/` (see USER_GUIDE §3a). |
| Licence | © European Union, 1995-2026, CC BY 4.0 (copyright.txt next to each file). Credit the European Commission, JRC, GHSL. |

## Synthetic stand-in

`SYNTHETIC_ERA5_STANDIN` (backend `synthetic`): deterministic AR(1) wind components scaled to the
cell's GWA 100 m mean, with seasonal and diurnal cycles. Used for tests and the demo only.
`datasets.is_synthetic = TRUE`; the map shows a banner and the location panel shows a warning.
