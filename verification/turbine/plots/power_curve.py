import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from turbine.wind_energy import BETZ, power_density_bins
from verification.turbine.subsystem.references import ENDURANCE_E3120, RHO_STD

OUT = Path(__file__).resolve().parent


def main():
    ref = ENDURANCE_E3120
    D = ref["diameter"]
    area = np.pi * D**2 / 4.0
    v = np.linspace(0.0, 25.0, 501)

    # 1. Betz theoretical limit [kW]
    p_betz_kw = 0.5 * RHO_STD * area * (v**3) * BETZ / 1e3

    # 2. Idealised 3-region HAWT reference (cubic below v_rated, 50 kW plateau above)
    cp_aero = 0.45
    p_ideal_3reg = np.where(
        (v >= ref["cut_in"]) & (v <= ref["cut_out"]),
        np.minimum(0.5 * RHO_STD * area * (v**3) * cp_aero / 1e3, ref["rated_power_kw"]),
        0.0,
    )

    # 3. Commercial reference: Endurance E-3120 (50 kW, D = 19.2 m)
    p_commercial = np.interp(v, ref["curve_v"], ref["curve_P_kw"])

    # 4. Current turbine model (uncapped v^3, Cp = 0.45, cut-in = 3.0 m/s, cut-out = 25.0 m/s)
    p_model = power_density_bins(v, RHO_STD, cp=cp_aero, cut_in=3.0, cut_out=25.0) * area / 1e3

    fig, ax = plt.subplots(figsize=(8.2, 4.3))
    y_max = 65.0

    # Shaded unreachable regions (matching Figure G.6)
    ax.fill_between(v, np.minimum(p_betz_kw, y_max), y_max, color="#f4a582", alpha=0.18)
    ax.fill_between(v, p_ideal_3reg, np.minimum(p_betz_kw, y_max), color="#fddbc7", alpha=0.35)

    ax.plot(v, p_ideal_3reg, color="#e66101", ls="--", lw=1.8,
            label="three-region reference (idealised, rated-capped)")
    ax.plot(v, p_commercial, color="#2166ac", ls="-", lw=1.8,
            label="Endurance E-3120 datasheet (35 kW commercial)")
    ax.plot(v, p_model, color="#1b9e77", ls="-", lw=1.8,
            label="turbine model (uncapped $v^3$, $C_p = 0.45$)")
    ax.plot(v, p_betz_kw, color="#d6604d", ls="--", lw=1.5,
            label="Betz limit (shaded: not reachable)")

    ax.set_xlim(0, 25.5)
    ax.set_ylim(0, y_max)
    ax.set_xlabel("wind speed [m/s]", color="#444444")
    ax.set_ylabel("power [kW]", color="#444444")
    ax.grid(True, alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92,
              edgecolor="none", fontsize=8.8)

    plt.tight_layout()
    plt.savefig(OUT / "turbine_power_validation.png", dpi=220)
    plt.close(fig)
    print("Saved:", OUT / "turbine_power_validation.png")


if __name__ == "__main__":
    main()