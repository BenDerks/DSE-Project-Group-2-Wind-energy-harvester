import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import gamma
from scipy.stats import weibull_min

from turbine.wind_energy import BETZ, bin_probability, power_density_bins
from verification.turbine.subsystem.references import ENDURANCE_E3120

OUT = Path(__file__).resolve().parent
A, k, rho, cp = 8.0, 2.0, 1.225, 0.4

# 1. Discrete bins vs analytical Weibull PDF
v = np.arange(0.5, 35, 1.0)
p = bin_probability(v, np.array([[A]]), np.array([[k]]))[0]
plt.figure("Weibull check")
plt.bar(v, p, width=1, alpha=0.5, label="Code (1 m/s bins)")
x = np.linspace(0, 35, 500)
plt.plot(x, weibull_min.pdf(x, k, scale=A), "r", label="SciPy Weibull PDF")
plt.xlabel("Wind speed (m/s)"); plt.ylabel("Probability"); plt.legend()
plt.tight_layout(); plt.savefig(OUT / "weibull_check.png", dpi=200)

# 2. Convergence: numerical mean power density vs closed form as bin width shrinks
widths = np.array([4, 2, 1, 0.5, 0.25, 0.1])
exact = 0.5 * rho * cp * A**3 * gamma(1 + 3 / k)
err = []
for w in widths:
    vv = np.arange(w / 2, 80, w)
    pp = bin_probability(vv, np.array([[A]]), np.array([[k]]), width=w)[0]
    err.append(abs((pp * power_density_bins(vv, rho, cp, 0, np.inf)).sum() - exact) / exact)
plt.figure("Convergence")
plt.loglog(widths, err, "o-")
plt.xlabel("Bin width (m/s)"); plt.ylabel("Relative error")
plt.gca().invert_xaxis(); plt.tight_layout(); plt.savefig(OUT / "convergence.png", dpi=200)

# 3. Parity plot: numeric vs analytical across (A, k)
num, ana = [], []
vv = np.arange(0.05, 80, 0.1)
for A_ in np.linspace(4, 12, 9):
    for k_ in (1.5, 2.0, 2.5, 3.0):
        pp = bin_probability(vv, np.array([[A_]]), np.array([[k_]]), width=0.1)[0]
        num.append((pp * power_density_bins(vv, rho, cp, 0, np.inf)).sum())
        ana.append(0.5 * rho * cp * A_**3 * gamma(1 + 3 / k_))
plt.figure("Parity")
plt.plot(ana, num, "o", label="Model")
m = max(ana)
plt.plot([0, m], [0, m], "k--", label="1:1 Exact")
plt.xlabel("Analytical (W/m²)"); plt.ylabel("Numerical (W/m²)"); plt.legend()
plt.tight_layout(); plt.savefig(OUT / "parity.png", dpi=200)

# 4. Power density curve vs Betz limit & Endurance E-3120 datasheet
vv = np.linspace(0, 28, 281)
ref = ENDURANCE_E3120
ref_area = np.pi * ref["diameter"]**2 / 4.0
plt.figure("Power curve")
plt.plot(vv, power_density_bins(vv, rho, cp, 3, 25), label="Model (Cp = 0.45)")
plt.plot(vv, 0.5 * rho * vv**3 * BETZ, "k--", alpha=0.6, label="Betz limit (16/27)")
plt.plot(ref["curve_v"], ref["curve_P_kw"] * 1e3 / ref_area, "s-", ms=4, label=ref["name"])
plt.axvline(3, ls=":", color="gray"); plt.axvline(25, ls=":", color="gray")
plt.ylim(0, 1400)
plt.xlabel("Wind speed (m/s)"); plt.ylabel("Power density (W/m²)"); plt.legend()
plt.tight_layout(); plt.savefig(OUT / "power_curve.png", dpi=200)
print("Saved 4 verification plots to:", OUT)