"""HAWT power analysis: prints results and saves figures to turbine/figures/.
 
Run from the repo root:
    python -m turbine.scripts.Power_output_using_density          (save figures only)
    python -m turbine.scripts.Power_output_using_density --show   (also open the windows)
"""
import sys
from pathlib import Path
 
import matplotlib
if "--show" not in sys.argv:
    matplotlib.use("Agg")                  # no windows, so the script never blocks
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
 
from turbine.analysis.generate_designs import generate_designs
from turbine.design_options.turbine_options import HAWT_SPACE
from turbine.model import run_model
 
ROOT = Path(__file__).resolve().parents[2]
CSV = ROOT / "wind_results_2024_all_cells.csv"
FIG_DIR = Path(__file__).resolve().parents[1] / "figures"
 
# ---- inputs -----------------------------------------------------------------------------
CP = 0.4
TARGET_POWER = 30          # kW
CUT_IN, CUT_OUT = 3, 25    # m/s
REFERENCE_SPEED = 6        # m/s
N_PALLETS = 3              # used for BOTH solar power and solar volume
# -----------------------------------------------------------------------------------------
 
 
def histogram(values, title, filename, target, xlim=(0, 120)):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(values, bins=120, edgecolor="black")
    ax.axvline(target, color="red", linestyle="--", linewidth=2, label=f"{target} kW target")
    ax.set_xlabel("Power (kW)")
    ax.set_ylabel("Frequency")
    ax.set_xlim(*xlim)
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / filename, dpi=300)
    return fig
 
 
def exceedance(power, power_solar, target, title, filename):
    """Share of locations that reach at least a given power."""
    fig, ax = plt.subplots(figsize=(8, 5))
    for values, label in ((power, "Wind only"), (power_solar, "Wind + solar")):
        x = np.sort(values)
        ax.plot(x, 100 * (1 - np.arange(len(x)) / len(x)), label=label)
    ax.axvline(target, color="red", linestyle="--", label=f"{target} kW target")
    ax.set_xlabel("Power (kW)")
    ax.set_ylabel("Locations reaching at least this power (%)")
    ax.set_xlim(0, 120)
    ax.set_ylim(0, 100)
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / filename, dpi=300)
    return fig
 
 
def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(CSV)
    design = generate_designs("HAWT", HAWT_SPACE)[0]
    height, diameter = design["hub_height"], design["rotor_diameter"]
 
    r = run_model(df, design, cp=CP, cut_in=CUT_IN, cut_out=CUT_OUT,
                  target_power=TARGET_POWER, ref_speed=REFERENCE_SPEED, n_pallets=N_PALLETS)
 
    tag = f"{diameter}m rotor and {height}m hub height"
    print(f"Solar volume: {r['solar_volume']} m^3")
    print(f"Solar power: {r['solar_power']} kW")
    if not r["solar_fraction_ok"]:
        print("Solar fraction is too high")
        print(f"Solar fraction is {r['solar_fraction']}")
    print(f"Average power output for {tag} at {REFERENCE_SPEED}m/s: {r['mean_power']:.2f} kW")
    print(f"Average power output for {tag} at {REFERENCE_SPEED}m/s with solar: {r['mean_power_solar']:.2f} kW")
    print(f"Variability of power over time for {tag} {r['variability']:.2f}")
    print(f"Variability of power over time with solar for {tag} {r['variability_solar']:.2f}")
    print(f"Number of locations: {r['n_locations']}")
    print(f"Percentage achieving {TARGET_POWER} kW: {r['pct_target']:.2f}%")
    print(f"Percentage achieving {TARGET_POWER} with solar: {r['pct_target_solar']:.2f}%")
    print("Volume good" if r["volume_ok"] else "Too big")
    print(f"Volume turbine and battery: {r['turbine_volume']} m^3")
    print(f"Volume turbine, battery and solar: {r['total_volume']} m^3 "
          f"(limit {r['container_limit']:.2f} m^3)")
    print(f"Max wind speed at {height}m: {df[f'h{height}_mean_speed_m_s'].max()} m/s")
    print(f"Time out of operation for {tag}: {r['downtime_hours']:.0f} hours per year")
 
    subtitle = f"{diameter} m rotor diameter at {height} m hub height"
    histogram(r["power"], f"Power output distribution (wind only), {subtitle}",
              "power_distribution_wind.png", TARGET_POWER)
    histogram(r["power_solar"], f"Power output distribution (wind + solar), {subtitle}",
              "power_distribution_wind_solar.png", TARGET_POWER)
    exceedance(r["power"], r["power_solar"], TARGET_POWER,
               f"Locations reaching a given power, {subtitle}", "power_exceedance.png")
    print(f"Figures saved in {FIG_DIR}")
 
    if "--show" in sys.argv:
        plt.show()
 
 
if __name__ == "__main__":
    main()
 