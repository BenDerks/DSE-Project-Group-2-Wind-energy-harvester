import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CLUSTERED_CSV = os.path.join(SCRIPT_DIR, "global_clustered_2024.csv")
OUT_PLOT = os.path.join(SCRIPT_DIR, "elbow_k_selection.png")

FEATURES = [
    "h200_mean_speed_m_s",
    "mean_ghi_w_m2",
    "lon"
]
K_VALUES = list(range(2, 13))
HIGHLIGHT_K = 6


def main() -> None:
    df = pd.read_csv(CLUSTERED_CSV).dropna(subset=FEATURES).reset_index(drop=True)
    X_scaled = StandardScaler().fit_transform(df[FEATURES])

    inertias = []
    silhouettes = []

    for k in K_VALUES:
        km = KMeans(n_clusters=k, random_state=40, n_init=50)
        labels = km.fit_predict(X_scaled)
        inertias.append(km.inertia_)

        # Silhouette on a subsample speeds up larger datasets while staying accurate
        sample_n = min(10_000, len(X_scaled))
        sil = silhouette_score(
            X_scaled, labels, sample_size=sample_n, random_state=40
        )
        silhouettes.append(sil)
        print(f"K={k:2d} | Inertia={km.inertia_:12,.1f} | Silhouette={sil:.4f}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5), dpi=150)

    # Left: Elbow curve (Inertia / WCSS)
    ax1.plot(K_VALUES, inertias, marker="o", linewidth=2, color="#2b5c8f")
    if HIGHLIGHT_K in K_VALUES:
        idx = K_VALUES.index(HIGHLIGHT_K)
        ax1.scatter(
            [HIGHLIGHT_K],
            [inertias[idx]],
            color="#d95f02",
            s=90,
            zorder=5,
            label=f"Selected K={HIGHLIGHT_K}",
        )
        ax1.legend()
    ax1.set_title("Elbow Method (Within-Cluster Inertia)")
    ax1.set_xlabel("Number of clusters (K)")
    ax1.set_ylabel("Inertia (WCSS)")
    ax1.set_xticks(K_VALUES)
    ax1.grid(True, linestyle="--", alpha=0.4)

    # Right: Silhouette score
    ax2.plot(K_VALUES, silhouettes, marker="s", linewidth=2, color="#1b7837")
    if HIGHLIGHT_K in K_VALUES:
        idx = K_VALUES.index(HIGHLIGHT_K)
        ax2.axvline(HIGHLIGHT_K, color="#d95f02", linestyle=":", linewidth=1.5)
    ax2.set_title("Silhouette Score (Subsampled n=10,000)")
    ax2.set_xlabel("Number of clusters (K)")
    ax2.set_ylabel("Silhouette Score")
    ax2.set_xticks(K_VALUES)
    ax2.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(OUT_PLOT, bbox_inches="tight")
    print(f"\nSaved elbow plot -> {OUT_PLOT}")


if __name__ == "__main__":
    main()