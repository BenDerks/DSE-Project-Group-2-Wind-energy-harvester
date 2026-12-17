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
    "mean_ghi_w_m2",
    "lon"
]
FEATURE_WEIGHTS = np.array([1.0, 1.0, 0.5])


# Direction of "worse" matching CLUSTER_FEATURES order:
#   h200_mean_speed_m_s  -> lower is worse  (-1.0)
#   mean_ghi_w_m2        -> lower is worse  (-1.0)
#   lon                  -> higher is worse (+1.0)
WORSE_SIGNS = np.array([-1.0, -0.5, 0.0])
COVERAGE_PCT = 80  # 50 ≈ median/typical, 90 ≈ conservative (covers ~90% of cluster)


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
    df: pd.DataFrame,
    features: list[str],
    k: int,
    coverage_pct: float = COVERAGE_PCT,
    worse_signs: np.ndarray = WORSE_SIGNS,
    weights: np.ndarray = FEATURE_WEIGHTS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Standardize features, run k-means, and pick the P{coverage_pct} worst site per cluster."""
    clustered = df.dropna(subset=features).reset_index(drop=True).copy()
    dropped = len(df) - len(clustered)
    if dropped:
        print(f"  Dropped {dropped:,} row(s) with NaN in clustering features.")

    X_scaled = StandardScaler().fit_transform(clustered[features])
    X_weighted = X_scaled * weights
    kmeans = KMeans(n_clusters=k, random_state=40, n_init=50)
    clustered["cluster"] = kmeans.fit_predict(X_weighted)
    # Higher severity = harder site to design for (lower wind/GHI, longer lull, higher seasonality)
    severity = X_scaled @ worse_signs
    clustered["severity_score"] = severity

    medoid_rows = []
    for c in range(k):
        pos = np.where((clustered["cluster"] == c).to_numpy())[0]
        c_sev = severity[pos]

        # Pick the site closest to the target percentile (e.g., P90 hardest)
        target_sev = np.percentile(c_sev, coverage_pct)
        chosen_pos = pos[np.argmin(np.abs(c_sev - target_sev))]

        row = clustered.iloc[chosen_pos].copy()
        row["cluster_size"] = len(pos)
        row["cluster_share_pct"] = round(len(pos) / len(clustered) * 100, 1)
        row["coverage_pct"] = coverage_pct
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

    print(
        f"[4/4] Clustering {len(full_df):,} grid cells into K={K_CLUSTERS} clusters "
        f"(selecting P{COVERAGE_PCT} conservative sites)..."
    )
    clustered_df, medoids_df = cluster_and_extract_medoids(
        full_df, CLUSTER_FEATURES, K_CLUSTERS
    )

    clustered_df.to_csv(OUT_CLUSTERED_CSV, index=False)
    medoids_df.to_csv(OUT_MEDOIDS_CSV, index=False)

    print(f"Saved {len(clustered_df):,} clustered rows -> {OUT_CLUSTERED_CSV}")
    print(f"Saved {len(medoids_df)} P{COVERAGE_PCT} representative sites -> {OUT_MEDOIDS_CSV}")

    display_cols = [
        "cluster", "point_id", "country", "lat", "lon",
        "cluster_size", "cluster_share_pct", "coverage_pct", "severity_score",
        *CLUSTER_FEATURES,
    ]
    print(medoids_df[display_cols].to_string(index=False))


if __name__ == "__main__":
    main()