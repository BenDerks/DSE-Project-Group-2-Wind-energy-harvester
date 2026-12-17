import matplotlib.pyplot as plt
import pandas as pd

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
CLUSTERED_CSV = "global_clustered_2024.csv"
MEDOIDS_CSV = "cluster_medoids_2024.csv"
OUT_PNG = "global_clusters_map_2024.png"

MAP_EXTENT = [-175, 178, -58, 63]  # [lon_min, lon_max, lat_min, lat_max]
CENTRAL_LON = 10

PALETTE = {
    0: "#2B6CB0",  # Steel Blue   (C0: China)
    1: "#E07A22",  # Warm Amber   (C1: Sudan)
    2: "#2F9E66",  # Emerald      (C2: Argentina; Paraguay)
    3: "#C93B4B",  # Crimson      (C3: China)
    4: "#7C5CBF",  # Slate Violet (C4: Tanzania)
    5: "#8D5B4C",  # Terracotta   (C5: Brazil)
}

# Custom (dlon, dlat) offsets so nearby labels do not overlap
LABEL_OFFSETS = {
    0: (-10, -9),
    1: (6, 4),
    2: (8, -6),
    3: (6, 6),
    4: (7, -4),
    5: (7, 2),
}


# ---------------------------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------------------------
def create_map_axes():
    """Create a Robinson-projected Cartopy map, or fall back to plain Matplotlib."""
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]

    try:
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature

        proj = ccrs.Robinson(central_longitude=CENTRAL_LON)
        data_crs = ccrs.PlateCarree()

        fig, ax = plt.subplots(figsize=(15.5, 8.2), subplot_kw={"projection": proj})
        fig.patch.set_facecolor("#FFFFFF")

        ax.add_feature(cfeature.OCEAN, facecolor="#EBF2F7", zorder=0)
        ax.add_feature(cfeature.LAND, facecolor="#F5F5F2", edgecolor="none", zorder=1)
        ax.add_feature(cfeature.COASTLINE, linewidth=0.5, edgecolor="#6E7781", zorder=3)
        ax.add_feature(cfeature.BORDERS, linewidth=0.35, edgecolor="#B0B8C1", zorder=3)
        ax.gridlines(
            crs=data_crs,
            draw_labels=False,
            linewidth=0.45,
            color="#CBD5E1",
            alpha=0.7,
            linestyle="--",
            zorder=1,
        )
        ax.set_extent(MAP_EXTENT, crs=data_crs)
        ax.spines["geo"].set_edgecolor("#94A3B8")
        ax.spines["geo"].set_linewidth(0.8)
        return fig, ax, {"transform": data_crs}

    except ImportError:
        fig, ax = plt.subplots(figsize=(15.5, 8.2))
        ax.set_facecolor("#EBF2F7")
        ax.set_xlim(MAP_EXTENT[0], MAP_EXTENT[1])
        ax.set_ylim(MAP_EXTENT[2], MAP_EXTENT[3])
        ax.grid(True, linestyle="--", linewidth=0.45, color="#CBD5E1", alpha=0.8)
        for spine in ax.spines.values():
            spine.set_edgecolor("#94A3B8")
        return fig, ax, {}


def plot_clusters(ax, clustered_df: pd.DataFrame, medoids_df: pd.DataFrame, proj_kw: dict) -> None:
    """Plot all clustered grid cells."""
    for _, row in medoids_df.iterrows():
        c = int(row["cluster"])
        sub = clustered_df[clustered_df["cluster"] == c]
        color = PALETTE.get(c, "#333333")
        label = (
            f"C{c}: {row['country']} ({row['cluster_share_pct']:.1f}%)  ·  "
            f"{row['h200_mean_speed_m_s']:.1f} m/s  |  "
            f"{int(row['h200_longest_below_h'])} h lull  |  "
            f"{row['mean_ghi_w_m2']:.0f} W/m²"
        )
        ax.scatter(
            sub["lon"],
            sub["lat"],
            s=4.5,
            alpha=0.82,
            color=color,
            label=label,
            linewidths=0,
            rasterized=True,
            zorder=2,
            **proj_kw,
        )


def plot_medoids(ax, medoids_df: pd.DataFrame, proj_kw: dict) -> None:
    """Overlay medoid stars with white halos and rounded pill labels."""
    for _, row in medoids_df.iterrows():
        c = int(row["cluster"])
        color = PALETTE.get(c, "#333333")
        dlon, dlat = LABEL_OFFSETS.get(c, (5, 3))

        ax.scatter(
            row["lon"], row["lat"],
            marker="*", s=420, color="white", edgecolors="none",
            zorder=5, **proj_kw,
        )
        ax.scatter(
            row["lon"], row["lat"],
            marker="*", s=260, color=color, edgecolors="#1E293B", linewidths=0.9,
            zorder=6, **proj_kw,
        )
        ax.text(
            row["lon"] + dlon,
            row["lat"] + dlat,
            f"C{c}: {row['country']}",
            fontsize=8.2,
            fontweight="bold",
            color="#0F172A",
            ha="left" if dlon >= 0 else "right",
            va="center",
            zorder=7,
            bbox=dict(
                boxstyle="round,pad=0.28,rounding_size=0.35",
                facecolor="white",
                edgecolor=color,
                linewidth=1.1,
                alpha=0.92,
            ),
            **proj_kw,
        )


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------
def main() -> None:
    clustered_df = pd.read_csv(CLUSTERED_CSV)
    medoids_df = pd.read_csv(MEDOIDS_CSV).sort_values("cluster")

    fig, ax, proj_kw = create_map_axes()
    plot_clusters(ax, clustered_df, medoids_df, proj_kw)
    plot_medoids(ax, medoids_df, proj_kw)

    fig.suptitle(
        "Global Wind–Solar Resource Clusters & Representative Medoid Sites",
        fontsize=15.5,
        fontweight="bold",
        color="#0F172A",
        y=0.96,
    )
    ax.set_title(
    f"K = {len(medoids_df)} k-means clustering across {len(clustered_df):,} ERA5 grid cells (2024)  ·  "
    "Features: h200 wind speed, longest lull, mean GHI, solar seasonality",
    fontsize=9.5,
    color="#475569",
    pad=12,
)

    legend = ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.04),
        ncol=2,
        fontsize=8.6,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        borderpad=0.9,
        columnspacing=2.2,
        handletextpad=0.7,
        markerscale=3.2,
    )
    for text in legend.get_texts():
        text.set_color("#1E293B")

    plt.tight_layout(rect=[0, 0.02, 1, 0.93])
    plt.savefig(OUT_PNG, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"Saved -> {OUT_PNG}")
    plt.show()


if __name__ == "__main__":
    main()