import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from turbine.design_options.turbine_options import HAWT_SPACE
from turbine.analysis.generate_designs import generate_designs
from turbine.analysis.solar import solar_sizing
from turbine.analysis.packed_volume import Calculate_packed_volume


df = pd.read_csv("wind_results_2024_all_cells.csv")

Designs = generate_designs("HAWT", HAWT_SPACE)
Design = Designs[0]
Height = Design["hub_height"]
wind_speed_hub = df[f"h{Height}_mean_speed_m_s"]
cp = 0.4
target_power = 30
cut_in = 3
cut_out = 25

#Calculate solar
Solar_fraction = 0.292
V_pallet = 2.51
n_panels_per_pallet = 36
CF = 0.15
P_solar = 0.44 #kW
n_pallets = 3 #change this
Solar_volume = V_pallet * n_pallets
Solar_power = n_pallets * n_panels_per_pallet * 0.44 * CF 
print(f"Solar volume: {Solar_volume} m^3")
print(f"Solar power: {Solar_power} kW")

#Check if not too much solar
solar_fraction = 0.33
if Solar_power / (target_power) > solar_fraction:
    print("Solar fraction is too high")
    print(f"Solar fraction is {Solar_power / (target_power)}")


v = np.arange(0.5, 35, 1)
A = df[f"h{Height}_weibull_A_m_s"].to_numpy()[:, None]
k = df[f"h{Height}_weibull_k"].to_numpy()[:, None]
probability = np.exp(-((v - 0.5) / A) ** k) - np.exp(-((v + 0.5) / A) ** k)
power_bins = 0.5 * df[f"h{Height}_mean_air_density_kg_m3"].to_numpy()[:, None] * v ** 3 * cp * (v > cut_in) * (v < cut_out)
power_m2 = np.sum(probability * power_bins, axis=1)


Reference_speed = 6
reference = ((wind_speed_hub >= Reference_speed) & (wind_speed_hub < Reference_speed + 0.5)).to_numpy()

Designs = generate_designs("HAWT", HAWT_SPACE)
Design = Designs[0]
Height_ref = 40
Height = Design["hub_height"]
Diameter = Design["rotor_diameter"]
Sweep_area = Design["rotor_diameter"] ** 2 * np.pi / 4

power = power_m2 * Sweep_area / 1000
power_solar = power + Solar_power 

#Stability
mean_power = np.mean(power[reference])
mean_power_solar = np.mean(power_solar[reference])

print(f"Average power output for {Diameter}m rotor and {Height}m hub height at {Reference_speed}m/s: {mean_power:.2f} kW")
print(f"Average power output for {Diameter}m rotor and {Height}m hub height at {Reference_speed}m/s with solar: {mean_power_solar:.2f} kW")

variability = np.sqrt(np.sum(probability * (power_bins - power_m2[:, None]) ** 2, axis=1)) / power_m2
variability_solar = variability * power / power_solar
print(f"Variability of power over time for {Diameter}m rotor and {Height}m hub height {np.median(variability):.2f}")
print(f"Variability of power over time with solar for {Diameter}m rotor and {Height}m hub height {np.median(variability_solar):.2f}")

#Locations achieving target power 
number_of_locations = len(power)
print(f"Number of locations: {number_of_locations}")
locations_above_target = np.sum(power >= target_power)
percentage = (locations_above_target / number_of_locations) * 100
locations_above_target_solar = np.sum(power_solar >= target_power)
percentage_with_solar = (locations_above_target_solar / number_of_locations) * 100
print(f"Percentage achieving 30 kW: {percentage:.2f}%")
print(f"Percentage achieving {target_power} with solar: {percentage_with_solar:.2f}%")


#Plotting
plt.figure("Wind only", figsize=(8, 5))
plt.hist(power, bins=120, edgecolor="black")
plt.axvline(
    30,
    color="red",
    linestyle="--",
    linewidth=2,
    label="30 kW target"
)
plt.xlabel("Power (kW)")
plt.ylabel("Frequency")
plt.xlim(0, 120)
plt.legend()
plt.title(f"Power output distribution for 21m rotor diameter at m hub height")
plt.show()

plt.figure("Wind only", figsize=(8, 5))
plt.hist(power_solar, bins=120, edgecolor="black")
plt.axvline(
    30,
    color="red",
    linestyle="--",
    linewidth=2,
    label="30 kW target"
)
plt.xlabel("Power (kW)")
plt.ylabel("Frequency")
plt.xlim(0, 100)
plt.legend()
plt.title(f"Power output distribution for 21m rotor diameter at m hub height")
plt.show()


#Volume 
Battery_volume = 14.1 #m3
Turbine_volume = Calculate_packed_volume(Design)["harvester_volume"] + Battery_volume
Solar_volume =  n_pallets * V_pallet
Total_volume = Calculate_packed_volume(Design)["harvester_volume"] + Solar_volume + Battery_volume

margin = 0.15
container_volume = 67.7 * (1 - margin)
if Total_volume >= container_volume or Turbine_volume >= container_volume:
    print("Too big")
else:
    print("Volume good")

print(f"Volume turbine and battery: {Turbine_volume} m^3")
print(f"Volume turbine, battery and solar: {Total_volume} m^3")

#Time out of operation
max_wind = np.max(wind_speed_hub)
print(f"Max wind speed at {Height}m: {max_wind} m/s")

downtime = 8760 * np.sum(probability * ((v < cut_in) | (v > cut_out)), axis=1)
print(f"Time out of operation for {Diameter}m rotor and {Height}m hub height: {np.mean(downtime):.0f} hours per year")

