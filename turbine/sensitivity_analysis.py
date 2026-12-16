# ==========================================
# WIND ENERGY - PRELIMINARY DESIGN
# ==========================================

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from design_options.turbine_options import HAWT_SPACE
from analysis.generate_designs import generate_designs

ROOT = Path(__file__).resolve().parents[1]           # repo root, where the wind data file is
df = pd.read_csv(ROOT / "wind_results_2024.csv")
df = df[df["turbine_site"]]                          # only the cells the wind module marks as turbine sites

Designs = generate_designs("HAWT", HAWT_SPACE)
Design = Designs[0]
Height = Design["hub_height"]
Diameter = Design["rotor_diameter"]
Sweep_area = Diameter ** 2 * np.pi / 4
wind_speed_40 = df[f"h40_mean_speed_m_s"]

cut_in = 3
cut_out = 25
Cp_values = [0.3, 0.35, 0.4, 0.45, 0.5, 0.593]

v = np.arange(0.5, 35, 1)
A = df[f"h40_weibull_A_m_s"].to_numpy()[:, None] 
k = df[f"h40_weibull_k"].to_numpy()[:, None]
probability = np.exp(-((v - 0.5) / A) ** k) - np.exp(-((v + 0.5) / A) ** k)
power_bins = 0.5 * df[f"h40_mean_air_density_kg_m3"].to_numpy()[:, None] * v ** 3  * (v > cut_in) * (v < cut_out)
power_m2 = np.sum(probability * power_bins, axis=1)

Reference_speed = 6
reference = ((wind_speed_40 >= Reference_speed) & (wind_speed_40 < Reference_speed + 0.5)).to_numpy()

Designs = generate_designs("HAWT", HAWT_SPACE)
Design = Designs[0]
Height_ref = 40
Height = Design["hub_height"]
Diameter = Design["rotor_diameter"]
Sweep_area = Design["rotor_diameter"] ** 2 * np.pi / 4

power = power_m2 * Sweep_area / 1000


#Stability -
mean_power = np.mean(power[reference])


mean_power = {}


for Cp in Cp_values:
    power = Cp * power_m2 * Sweep_area /1000
    mean_power[Cp] = np.mean(power)
    print(f"The mean power {mean_power[Cp]:.2f} at Cp = {Cp}")

plt.figure(figsize=(7, 4))
plt.plot(list(mean_power.keys()), list(mean_power.values()), marker="o")
plt.plot(Cp_values[-1], mean_power[Cp_values[-1]], marker="o", color="red", linestyle="none",
         label=f"Cp = {Cp_values[-1]} (Betz limit, theoretical max)")
plt.xlabel("Cp")
plt.ylabel("Average power output [kW]")
plt.legend()
plt.grid(True)
plt.show()


Diameters = [18, 19, 20, 21, 22]

for D in Diameters:
    Sweep_area = D ** 2 * np.pi / 4
    power = 0.45 * power_m2 * Sweep_area / 1000
    mean_power[D] = np.mean(power)
    print(f"The mean power {mean_power[D]:.2f} at diameter {D}")

plt.figure(figsize=(7, 4))
plt.plot(Diameters, [mean_power[D] for D in Diameters], marker="o", linewidth=2)
plt.xlabel("Rotor diameter (m)")
plt.ylabel("Average power output [kW]")
plt.title("Average power vs rotor diameter (Cp = 0.45)")
plt.xticks(Diameters)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()