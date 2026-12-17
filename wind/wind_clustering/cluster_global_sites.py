import glob
import os
import zipfile

import cdsapi
import numpy as np
import pandas as pd
import xarray as xr
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))

WIND_CSV = os.path.join(REPO_ROOT, "wind_results_2024.csv")
MONTHLY_NC = os.path.join(SCRIPT_DIR, "era5_monthly_2024.nc")
EXTRACT_DIR = os.path.join(SCRIPT_DIR, "era5_monthly_extracted")

OUT_CLUSTERED_CSV = os.path.join(SCRIPT_DIR, "global_clustered_2024.csv")
OUT_MEDOIDS_CSV = os.path.join(SCRIPT_DIR, "cluster_medoids_2024.csv")

ERA5_AREA = [55.5, -180.0, -55.5, 179.75]  # North, West, South, East
K_CLUSTERS = 6

CLUSTER_FEATURES = [
    "h200_mean_speed_m_s",
    "h200_longest_below_h",
    "mean_ghi_w_m2",
    "solar_seasonality",
]


# ---------------------------------------------------------------------------
# Pipeline Steps
# ---------------------------------------------------------------------------
def download_era5_monthly(target_path: str) -> None:
    """Download 2024 ERA5 monthly mean GHI (ssrd) if not present."""
    if os.path.exists(target_path):
        print(f"[1/4] Using existing ERA5 file: {target_path}")
        return

    print(f"[1/4] Downloading ERA5 monthly means to {target_path}...")
    client_kwargs = {"url": "https://cds.climate.copernicus.eu/api"}
    if os.getenv("CDSAPI_KEY"):
        client_kwargs["key"] = os.environ["CDSAPI_KEY"]

    client = cdsapi.Client(**client_kwargs)  # falls back to ~/.cdsapirc if env var unset
    client.retrieve(
        "reanalysis-era5-single-levels-monthly-means",
        {
            "product_type": ["monthly_averaged_reanalysis"],
            "variable": [
                "surface_solar_radiation_downwards",  # ssrd [J/m^2 per day]
            ],
            "year": ["2024"],
            "month": [f"{m:02d}" for m in range(1, 13)],
            "time": ["00:00"],
            "area": ERA5_AREA,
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
        files = sorted(glob.glob(os.path.join(extract_dir, "*.nc")))
        print(f"[2/4] Extracted {len(files)} NetCDF file(s) from archive.")
        return files

    print(f"[2/4] Reading single NetCDF file: {archive_path}")
    return [archive_path]


def attach_solar(wind_df: pd.DataFrame, nc_files: list[str]) -> pd.DataFrame:
    """Match ERA5 monthly ssrd (converted to W/m^2) to the wind grid points."""
    lats = xr.DataArray(wind_df["lat"].round(2).values, dims="points")
    lons = xr.DataArray(wind_df["lon"].round(2).values, dims="points")

    ghi_monthly = None

    for path in nc_files:
        with xr.open_dataset(path, engine="netcdf4") as ds:
            ds = ds.rename({"latitude": "lat", "longitude": "lon"})
            if "ssrd" in ds.data_vars:
                ghi_monthly = (ds["ssrd"] / 86400.0).sel(
                    lat=lats, lon=lons, method="nearest"
                ).values
                break

    if ghi_monthly is None:
        raise ValueError(f"Missing 'ssrd' in NetCDF files: {nc_files}")

    df = wind_df.copy()
    df["mean_ghi_w_m2"] = np.nanmean(ghi_monthly, axis=0)
    df["solar_seasonality"] = np.nanstd(ghi_monthly, axis=0) / (df["mean_ghi_w_m2"] + 1e-6)
    return df


def cluster_and_extract_medoids(
    df: pd.DataFrame, features: list[str], k: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Standardize features, run k-means on all rows, and return medoids."""
    X_scaled = StandardScaler().fit_transform(df[features])
    kmeans = KMeans(n_clusters=k, random_state=40, n_init=50)

    clustered = df.copy()
    clustered["cluster"] = kmeans.fit_predict(X_scaled)

    medoid_rows = []
    for c in range(k):
        idx = clustered.index[clustered["cluster"] == c]
        dists = np.linalg.norm(X_scaled[idx] - kmeans.cluster_centers_[c], axis=1)
        row = clustered.loc[idx[np.argmin(dists)]].copy()
        row["cluster_size"] = len(idx)
        row["cluster_share_pct"] = round(len(idx) / len(clustered) * 100, 1)
        medoid_rows.append(row)

    medoids = pd.DataFrame(medoid_rows).sort_values("cluster").reset_index(drop=True)
    return clustered, medoids


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------
def main() -> None:
    download_era5_monthly(MONTHLY_NC)
    nc_files = get_netcdf_files(MONTHLY_NC, EXTRACT_DIR)

    print(f"[3/4] Matching solar data to {WIND_CSV}...")
    wind_df = pd.read_csv(WIND_CSV)
    full_df = attach_solar(wind_df, nc_files)

    print(f"[4/4] Clustering {len(full_df):,} grid cells into K={K_CLUSTERS} clusters...")
    clustered_df, medoids_df = cluster_and_extract_medoids(
        full_df, CLUSTER_FEATURES, K_CLUSTERS
    )

    clustered_df.to_csv(OUT_CLUSTERED_CSV, index=False)
    medoids_df.to_csv(OUT_MEDOIDS_CSV, index=False)

    print(f"\nSaved {len(clustered_df):,} clustered rows -> {OUT_CLUSTERED_CSV}")
    print(f"Saved {len(medoids_df)} medoid sites        -> {OUT_MEDOIDS_CSV}\n")

    display_cols = [
        "cluster", "point_id", "country", "lat", "lon",
        "cluster_size", "cluster_share_pct", *CLUSTER_FEATURES,
    ]
    print(medoids_df[display_cols].to_string(index=False))


if __name__ == "__main__":
    main()