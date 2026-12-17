import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
CLUSTERED_CSV = "global_clustered_2024.csv"
MEDOIDS_CSV = "cluster_medoids_2024.csv"
OUT_PNG = "cluster_feature_space_2024.png"

FEATURES = [
    "h200_mean_speed_m_s",
    "h200_longest_below_h",
    "mean_ghi_w_m2",
    "solar_seasonality",
]

SHORT_LABELS = {
    "h200_mean_speed_m_s": "Wind Speed (m/s)",
    "h200_longest_below_h": "Longest Lull (h)",
    "mean_ghi_w_m2": "Mean GHI (W/m²)",
    "solar_seasonality": "Solar Seasonality",
}

# Remove "max_month_temp_c" here as well
PCA_LABEL_OFFSETS = {
    "mean_ghi_w_m2": (0.0, 0.42),
}


PALETTE = {
    0: "#2B6CB0",  # Steel Blue   (C0: China)
    1: "#E07A22",  # Warm Amber   (C1: Sudan)
    2: "#2F9E66",  # Emerald      (C2: Argentina; Paraguay)
    3: "#C93B4B",  # Crimson      (C3: China)
    4: "#7C5CBF",  # Slate Violet (C4: Tanzania)
    5: "#8D5B4C",  # Terracotta   (C5: Brazil)
}

PCA_ARROW_SCALE = 3.2

# Minor label tweaks (dx, dy) so overlapping PCA arrows stay readable
PCA_LABEL_OFFSETS = {
    "mean_ghi_w_m2": (0.0, 0.42),
    "max_month_temp_c": (0.0, -0.45),
}


# ---------------------------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------------------------
def style_ax(ax, title: str, xlabel: str, ylabel: str) -> None:
    """Apply consistent background, grid, and typography styling to an axis."""
    ax.set_facecolor("#F8FAFC")
    ax.set_title(title, fontsize=11.5, fontweight="bold", color="#0F172A", pad=10)
    ax.set_xlabel(xlabel, fontsize=9.5, color="#334155")
    ax.set_ylabel(ylabel, fontsize=9.5, color="#334155")
    ax.grid(True, linestyle="--", linewidth=0.5, color="#CBD5E1", alpha=0.8, zorder=0)
    ax.tick_params(colors="#475569", labelsize=8.5)
    for spine in ax.spines.values():
        spine.set_edgecolor("#CBD5E1")


def plot_medoid_stars(ax, x_vals, y_vals, clusters) -> None:
    """Draw medoid stars with white halos for contrast."""
    for x, y, c in zip(x_vals, y_vals, clusters):
        color = PALETTE.get(c, "#333333")
        ax.scatter(x, y, marker="*", s=340, color="white", edgecolors="none", zorder=5)
        ax.scatter(
            x, y, marker="*", s=200, color=color,
            edgecolors="#1E293B", linewidths=0.85, zorder=6,
        )


def plot_scatter_panel(
    ax,
    clustered_df: pd.DataFrame,
    medoids_df: pd.DataFrame,
    x_col: str,
    y_col: str,
    title: str,
    xlabel: str,
    ylabel: str,
    add_labels: bool = False,
) -> None:
    """Plot a 2D resource scatter panel with medoid overlays."""
    for _, row in medoids_df.iterrows():
        c = int(row["cluster"])
        sub = clustered_df[clustered_df["cluster"] == c]
        label = (
            f"C{c}: {row['country']} ({row['cluster_share_pct']:.1f}%)"
            if add_labels else None
        )
        ax.scatter(
            sub[x_col], sub[y_col],
            s=5, alpha=0.35, color=PALETTE.get(c, "#333333"),
            linewidths=0, rasterized=True, zorder=2, label=label,
        )
    plot_medoid_stars(
        ax, medoids_df[x_col], medoids_df[y_col], medoids_df["cluster"].astype(int)
    )
    style_ax(ax, title, xlabel, ylabel)


def plot_pca_biplot(
    ax,
    clustered_df: pd.DataFrame,
    medoids_df: pd.DataFrame,
    X_pca: np.ndarray,
    M_pca: np.ndarray,
    pca: PCA,
) -> None:
    """Plot the 2D PCA projection of the standardized feature space with loading arrows."""
    clusters = clustered_df["cluster"].values
    for _, row in medoids_df.iterrows():
        c = int(row["cluster"])
        mask = clusters == c
        ax.scatter(
            X_pca[mask, 0], X_pca[mask, 1],
            s=5, alpha=0.35, color=PALETTE.get(c, "#333333"),
            linewidths=0, rasterized=True, zorder=2,
        )
    plot_medoid_stars(ax, M_pca[:, 0], M_pca[:, 1], medoids_df["cluster"].astype(int))

    for i, feat in enumerate(FEATURES):
        dx = pca.components_[0, i] * PCA_ARROW_SCALE
        dy = pca.components_[1, i] * PCA_ARROW_SCALE
        ox, oy = PCA_LABEL_OFFSETS.get(feat, (0.0, 0.0))

        ax.arrow(
            0, 0, dx, dy,
            color="#0F172A", width=0.04, head_width=0.2, head_length=0.22,
            length_includes_head=True, alpha=0.85, zorder=7,
        )
        ax.text(
            dx * 1.15 + ox, dy * 1.15 + oy, SHORT_LABELS[feat],
            fontsize=8, fontweight="bold", color="#0F172A",
            ha="center", va="center", zorder=8,
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#94A3B8", alpha=0.9),
        )

    var1, var2 = pca.explained_variance_ratio_ * 100
    style_ax(
        ax,
        f"3. {len(FEATURES)}D Feature Space Projected via PCA (Biplot)",
        f"PC1 ({var1:.1f}% variance)",
        f"PC2 ({var2:.1f}% variance)",
    )


def plot_cluster_signatures(
    ax,
    clustered_df: pd.DataFrame,
    medoids_df: pd.DataFrame,
    X_scaled: np.ndarray,
) -> None:
    """Plot each cluster's mean standardized z-score across all features."""
    x_pos = np.arange(len(FEATURES))
    clusters = clustered_df["cluster"].values

    for _, row in medoids_df.iterrows():
        c = int(row["cluster"])
        mean_z = X_scaled[clusters == c].mean(axis=0)
        ax.plot(
            x_pos, mean_z,
            marker="o", markersize=6.5, linewidth=2.2,
            color=PALETTE.get(c, "#333333"), zorder=3,
        )

    ax.axhline(0, color="#64748B", linewidth=1.0, linestyle="--", zorder=1)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(
        [SHORT_LABELS[f] for f in FEATURES], rotation=18, ha="right", fontsize=8.5
    )
    style_ax(
        ax,
        "4. Mean Cluster Signature (Standardized z-score)",
        "",
        "Std. Deviations from Global Mean (z)",
    )


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------
def main() -> None:
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]

    clustered_df = pd.read_csv(CLUSTERED_CSV)
    medoids_df = pd.read_csv(MEDOIDS_CSV).sort_values("cluster")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(clustered_df[FEATURES])
    M_scaled = scaler.transform(medoids_df[FEATURES])

    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)
    M_pca = pca.transform(M_scaled)

    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    fig.patch.set_facecolor("#FFFFFF")

    plot_scatter_panel(
        axes[0, 0], clustered_df, medoids_df,
        "h200_mean_speed_m_s", "mean_ghi_w_m2",
        "1. Wind vs. Solar Resource Plane",
        "Mean Wind Speed at 200 m (m/s)", "Mean GHI (W/m²)",
        add_labels=True,
    )
    plot_scatter_panel(
        axes[0, 1], clustered_df, medoids_df,
        "h200_mean_speed_m_s", "h200_longest_below_h",
        "2. Wind Speed vs. Worst Calm Spell",
        "Mean Wind Speed at 200 m (m/s)", "Longest Lull Below Cut-In (h)",
    )
    plot_pca_biplot(axes[1, 0], clustered_df, medoids_df, X_pca, M_pca, pca)
    plot_cluster_signatures(axes[1, 1], clustered_df, medoids_df, X_scaled)

    fig.suptitle(
        f"How the {len(medoids_df)} Wind–Solar Clusters Separate in Feature Space",
        fontsize=15.5, fontweight="bold", color="#0F172A", y=0.97,
    )
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="lower center", bbox_to_anchor=(0.5, 0.01),
        ncol=3, fontsize=9, frameon=True,
        facecolor="#F8FAFC", edgecolor="#CBD5E1", markerscale=3.2,
    )

    plt.tight_layout(rect=[0, 0.06, 1, 0.94])
    plt.savefig(OUT_PNG, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"Saved -> {OUT_PNG}")
    plt.show()


if __name__ == "__main__":
    main()