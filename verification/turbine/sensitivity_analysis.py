"""
sensitivity_analysis.py - +/-10% Sensitivity Analysis
=========================================================================

Run from repository root:
    python -m turbine.scripts.sensitivity_analysis
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from turbine.model import run_model

OUT_DIR = ROOT / "turbine" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

BASE_DESIGN = {
    "architecture": "HAWT",
    "rotor_diameter": 21.0,
    "hub_height": 40,
    "tip_speed_ratio": 7,
    "blade_count": 3,
}
BASE_KWARGS = dict(cp=0.4, cut_in=3.0, cut_out=25.0, n_pallets=3, solar_cf=0.15)


def main():
    df = pd.read_csv(ROOT / "wind_results_2024_all_cells.csv")
    base = run_model(df, BASE_DESIGN, **BASE_KWARGS)

    # +/- 10% One-at-a-Time perturbations (integer step for discrete solar pallets)
    perturbations = [
        ("Rotor Diameter D (21 m)",      dict(rotor_diameter=18.9), {}, dict(rotor_diameter=23.1), {}),
        ("Power Coefficient Cp (0.4)",   {}, dict(cp=0.36),          {}, dict(cp=0.44)),
        ("Solar Pallets n (3 pallets)",  {}, dict(n_pallets=2),        {}, dict(n_pallets=4)),
        ("Solar Capacity Factor (0.15)", {}, dict(solar_cf=0.135),     {}, dict(solar_cf=0.165)),
        ("Cut-in Speed v_in (3.0 m/s)",  {}, dict(cut_in=2.7),         {}, dict(cut_in=3.3)),
        ("Cut-out Speed v_out (25 m/s)", {}, dict(cut_out=22.5),       {}, dict(cut_out=27.5)),
    ]

    rows = []
    for label, d_low, kw_low, d_high, kw_high in perturbations:
        r_low = run_model(df, {**BASE_DESIGN, **d_low}, **{**BASE_KWARGS, **kw_low})
        r_high = run_model(df, {**BASE_DESIGN, **d_high}, **{**BASE_KWARGS, **kw_high})
        rows.append({
            "Parameter": label,
            "dP_low_pct": (r_low["mean_power_solar"] - base["mean_power_solar"]) / base["mean_power_solar"] * 100,
            "dP_high_pct": (r_high["mean_power_solar"] - base["mean_power_solar"]) / base["mean_power_solar"] * 100,
            "dV_low_pct": (r_low["total_volume"] - base["total_volume"]) / base["total_volume"] * 100,
            "dV_high_pct": (r_high["total_volume"] - base["total_volume"]) / base["total_volume"] * 100,
        })

    sens = pd.DataFrame(rows)
    sens["swing"] = np.abs(sens["dP_high_pct"] - sens["dP_low_pct"])
    sens = sens.sort_values("swing", ascending=True)

    # Print percentage changes for each parameter
    print(f"\nBaseline Power: {base['mean_power_solar']:.2f} kW | Baseline Volume: {base['total_volume']:.2f} m³")
    print("-" * 76)
    print(f"{'Parameter':<30} {'Power (-10%)':>12} {'Power (+10%)':>12} {'Vol (-10%)':>10} {'Vol (+10%)':>10}")
    print("-" * 76)
    for _, row in sens.iloc[::-1].iterrows():
        print(
            f"{row['Parameter']:<30} "
            f"{row['dP_low_pct']:>+11.2f}% "
            f"{row['dP_high_pct']:>+11.2f}% "
            f"{row['dV_low_pct']:>+9.2f}% "
            f"{row['dV_high_pct']:>+9.2f}%"
        )
    print("-" * 76)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    y = np.arange(len(sens))

    ax1.barh(y, sens["dP_low_pct"], color="#d95f02", alpha=0.85, height=0.55, label="-10% (or -1 pallet)")
    ax1.barh(y, sens["dP_high_pct"], color="#1b9e77", alpha=0.85, height=0.55, label="+10% (or +1 pallet)")
    ax1.axvline(0, color="black", lw=1)
    target_pct = (30.0 - base["mean_power_solar"]) / base["mean_power_solar"] * 100
    ax1.axvline(target_pct, color="crimson", ls="--", lw=1.2, label=f"30 kW Target ({target_pct:.1f}%)")
    ax1.set_yticks(y)
    ax1.set_yticklabels(sens["Parameter"])
    ax1.set_xlabel("Change in Mean Hybrid Power (%)")
    ax1.set_title(f"Mean Power Sensitivity (±10% OAT)\nBaseline = {base['mean_power_solar']:.2f} kW")
    ax1.grid(axis="x", alpha=0.3)
    ax1.legend(loc="lower right", fontsize=8.5)

    ax2.barh(y, sens["dV_low_pct"], color="#d95f02", alpha=0.85, height=0.55, label="-10% (or -1 pallet)")
    ax2.barh(y, sens["dV_high_pct"], color="#1b9e77", alpha=0.85, height=0.55, label="+10% (or +1 pallet)")
    ax2.axvline(0, color="black", lw=1)
    limit_pct = (base["container_limit"] - base["total_volume"]) / base["total_volume"] * 100
    ax2.axvline(limit_pct, color="crimson", ls="--", lw=1.2, label=f"Container Limit (+{limit_pct:.1f}%)")
    ax2.set_xlabel("Change in Packed Volume (%)")
    ax2.set_title(f"Packed Volume Sensitivity (±10% OAT)\nBaseline = {base['total_volume']:.2f} m³")
    ax2.grid(axis="x", alpha=0.3)
    ax2.legend(loc="lower right", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(OUT_DIR / "sensitivity_tornado.png", dpi=200)
    plt.close(fig)
    print("Saved sensitivity_tornado.png to:", OUT_DIR)


if __name__ == "__main__":
    main()