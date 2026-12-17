"""
download_medoids.py — Download hourly 2024 ERA5 single-level data for the 6 cluster medoids
in monthly chunks (avoids CDS 'cost limits exceeded' errors and makes downloads resumable).

Reads:
    cluster_medoids_2024.csv (in the same directory as this script)

Writes:
    medoids_hourly_raw/cluster_<k>_<point_id>/2024_<MM>.nc   (monthly NetCDF chunks from CDS)
    medoids_hourly_2024.csv                                  (combined ~52,704-row time series)

Variables downloaded from ERA5 hourly single levels (reanalysis-era5-single-levels):
    - 10m_u_component_of_wind (u10) [m/s]
    - 10m_v_component_of_wind (v10) [m/s]
    - 100m_u_component_of_wind (u100) [m/s]
    - 100m_v_component_of_wind (v100) [m/s]
    - 2m_temperature (t2m) [K]
    - 2m_dewpoint_temperature (d2m) [K]
    - surface_pressure (sp) [Pa]
    - boundary_layer_height (blh) [m]
    - surface_solar_radiation_downwards (ssrd) [J/m^2 per hour -> W/m^2]
    - total_sky_direct_solar_radiation_at_surface (fdir) [J/m^2 per hour -> W/m^2]
"""

import calendar
import glob
import os
import zipfile

import cdsapi
import numpy as np
import pandas as pd
import xarray as xr

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MEDOIDS_CSV = os.path.join(SCRIPT_DIR, "cluster_medoids_2024.csv")
RAW_DIR = os.path.join(SCRIPT_DIR, "medoids_hourly_raw")
OUT_COMBINED_CSV = os.path.join(SCRIPT_DIR, "medoids_hourly_2024.csv")

YEAR = "2024"
CDS_DATASET = "reanalysis-era5-single-levels"
HALF_BOX_DEG = 0.125  # small bounding box around each site to snap to nearest 0.25 deg cell

ERA5_VARIABLES = [
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "100m_u_component_of_wind",
    "100m_v_component_of_wind",
    "2m_temperature",
    "2m_dewpoint_temperature",
    "surface_pressure",
    "boundary_layer_height",
    "surface_solar_radiation_downwards",
    "total_sky_direct_solar_radiation_at_surface",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def build_cds_client() -> cdsapi.Client:
    """Create a CDS API client matching cluster_global_sites.py conventions."""
    client_kwargs = {"url": "https://cds.climate.copernicus.eu/api"}
    if os.getenv("CDSAPI_KEY"):
        client_kwargs["key"] = os.environ["CDSAPI_KEY"]
    return cdsapi.Client(**client_kwargs)


def download_medoid_month_nc(
    client: cdsapi.Client,
    cluster: int,
    point_id: str,
    lat: float,
    lon: float,
    month: int,
    target_path: str,
) -> None:
    """Download one month of hourly ERA5 single-level data for one medoid."""
    if os.path.exists(target_path):
        print(f"    [SKIP] Exists: {os.path.basename(target_path)}")
        return

    # Exact number of days in the month (handles 2024 leap year Feb = 29)
    n_days = calendar.monthrange(int(YEAR), month)[1]
    area = [
        round(min(90.0, lat + HALF_BOX_DEG), 3),
        round(max(-180.0, lon - HALF_BOX_DEG), 3),
        round(max(-90.0, lat - HALF_BOX_DEG), 3),
        round(min(180.0, lon + HALF_BOX_DEG), 3),
    ]

    print(
        f"    Downloading cluster {cluster} ({point_id}) {YEAR}-{month:02d} ({n_days}d)..."
    )
    client.retrieve(
        CDS_DATASET,
        {
            "product_type": ["reanalysis"],
            "variable": ERA5_VARIABLES,
            "year": [YEAR],
            "month": [f"{month:02d}"],
            "day": [f"{d:02d}" for d in range(1, n_days + 1)],
            "time": [f"{h:02d}:00" for h in range(24)],
            "area": area,
            "data_format": "netcdf",
            "download_format": "unarchived",
        },
        target_path,
    )


def get_netcdf_files(archive_path: str, extract_dir: str) -> list[str]:
    """Unpack CDS ZIP responses if needed and return the list of .nc files."""
    if zipfile.is_zipfile(archive_path):
        os.makedirs(extract_dir, exist_ok=True)
        with zipfile.ZipFile(archive_path, "r") as zf:
            zf.extractall(extract_dir)
        return sorted(glob.glob(os.path.join(extract_dir, "*.nc")))
    return [archive_path]


def load_medoid_dataframe(
    archive_path: str,
    cluster: int,
    point_id: str,
    country: str,
    lat: float,
    lon: float,
) -> pd.DataFrame:
    """Open downloaded NetCDF file(s), select nearest cell, and convert units."""
    extract_dir = os.path.splitext(archive_path)[0] + "_extracted"
    nc_files = get_netcdf_files(archive_path, extract_dir)

    datasets = []
    for path in nc_files:
        ds = xr.open_dataset(path, engine="netcdf4")
        if "latitude" in ds.coords:
            ds = ds.rename({"latitude": "lat", "longitude": "lon"})
        if "valid_time" in ds.dims or "valid_time" in ds.coords:
            ds = ds.rename({"valid_time": "time"})
        ds_pt = ds.sel(lat=lat, lon=lon, method="nearest").load()
        ds.close()
        datasets.append(ds_pt)

    merged = xr.merge(datasets, compat="override")
    times = pd.to_datetime(merged["time"].values, utc=True)

    df = pd.DataFrame(
        {
            "time": times,
            "cluster": cluster,
            "point_id": point_id,
            "country": country,
            "lat": float(lat),
            "lon": float(lon),
        }
    )

    for var in ("u10", "v10", "u100", "v100", "t2m", "d2m", "sp", "blh"):
        if var in merged.data_vars:
            df[var] = merged[var].values.astype("float32")

    if {"u10", "v10"}.issubset(df.columns):
        df["wind_speed_10m_m_s"] = np.hypot(df["u10"], df["v10"]).astype("float32")
    if {"u100", "v100"}.issubset(df.columns):
        df["wind_speed_100m_m_s"] = np.hypot(df["u100"], df["v100"]).astype("float32")

    # Convert hourly accumulated solar radiation [J/m^2 per hour] -> [W/m^2]
    if "ssrd" in merged.data_vars:
        df["ghi_w_m2"] = (merged["ssrd"].values / 3600.0).clip(min=0.0).astype("float32")
    if "fdir" in merged.data_vars:
        df["direct_horiz_w_m2"] = (
            (merged["fdir"].values / 3600.0).clip(min=0.0).astype("float32")
        )
    if {"ghi_w_m2", "direct_horiz_w_m2"}.issubset(df.columns):
        df["dhi_w_m2"] = (df["ghi_w_m2"] - df["direct_horiz_w_m2"]).clip(lower=0.0).astype(
            "float32"
        )

    return df


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------
def main() -> None:
    if not os.path.exists(MEDOIDS_CSV):
        raise FileNotFoundError(
            f"Medoids file not found: {MEDOIDS_CSV}. Run cluster_global_sites.py first."
        )

    os.makedirs(RAW_DIR, exist_ok=True)
    medoids_df = pd.read_csv(MEDOIDS_CSV).sort_values("cluster").reset_index(drop=True)
    client = build_cds_client()

    print(
        f"Downloading hourly {YEAR} ERA5 data (monthly chunks) for {len(medoids_df)} sites..."
    )
    all_frames = []

    for _, row in medoids_df.iterrows():
        cluster = int(row["cluster"])
        point_id = str(row["point_id"])
        country = str(row.get("country", ""))
        lat = float(row["lat"])
        lon = float(row["lon"])

        site_dir = os.path.join(RAW_DIR, f"cluster_{cluster}_{point_id}")
        os.makedirs(site_dir, exist_ok=True)

        month_frames = []
        for month in range(1, 13):
            nc_path = os.path.join(site_dir, f"{YEAR}_{month:02d}.nc")
            download_medoid_month_nc(client, cluster, point_id, lat, lon, month, nc_path)
            df_m = load_medoid_dataframe(nc_path, cluster, point_id, country, lat, lon)
            month_frames.append(df_m)

        df_site = (
            pd.concat(month_frames, ignore_index=True)
            .drop_duplicates(subset=["time"])
            .sort_values("time")
            .reset_index(drop=True)
        )
        all_frames.append(df_site)
        print(f"  -> Loaded {len(df_site):,} hourly rows for cluster {cluster} ({point_id})")

    combined = pd.concat(all_frames, ignore_index=True)
    combined.to_csv(OUT_COMBINED_CSV, index=False)

    print(f"Saved {len(combined):,} total rows ({len(medoids_df)} sites x ~8,784h)")
    print(f"  -> {OUT_COMBINED_CSV}")


if __name__ == "__main__":
    main()