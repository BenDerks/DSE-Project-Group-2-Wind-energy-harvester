"""run_model: the logic of Power_output_using_density.py without printing or plotting."""
import numpy as np
 
from turbine.wind_energy import bin_probability, power_density_bins, downtime_hours
 
V_BINS = np.arange(0.5, 35, 1.0)
 
 
def run_model(df, design, cp=0.45, cut_in=3.0, cut_out=25.0, target_power=30.0,
              ref_speed=6.0, ref_band=0.5,
              n_pallets=3, panels_per_pallet=36, panel_kw=0.44, solar_cf=0.15,
              pallet_volume=2.51, solar_fraction_limit=0.33,
              battery_volume=16.6, container_volume=67.7, margin=0.15,
              harvester_volume=None, v=V_BINS):
    height = design["hub_height"]
    diameter = design["rotor_diameter"]
    area = np.pi * diameter ** 2 / 4
 
    speed = df[f"h{height}_mean_speed_m_s"]
    A = df[f"h{height}_weibull_A_m_s"].to_numpy()[:, None]
    k = df[f"h{height}_weibull_k"].to_numpy()[:, None]
    rho = df[f"h{height}_mean_air_density_kg_m3"].to_numpy()[:, None]
 
    prob = bin_probability(v, A, k)
    p_bins = power_density_bins(v, rho, cp, cut_in, cut_out)
    power_m2 = np.sum(prob * p_bins, axis=1)
    power = power_m2 * area / 1000                                    # kW per location
 
    solar_power = n_pallets * panels_per_pallet * panel_kw * solar_cf  # kW
    power_solar = power + solar_power
 
    ref = ((speed >= ref_speed) & (speed < ref_speed + ref_band)).to_numpy()
    if not ref.any():
        raise ValueError("no locations in the reference wind-speed band")
 
    variability = np.sqrt(np.sum(prob * (p_bins - power_m2[:, None]) ** 2, axis=1)) / power_m2
    variability_solar = variability * power / power_solar
 
    # one single source of truth for the solar pallet count (power AND volume)
    solar_volume = n_pallets * pallet_volume
    if harvester_volume is None:
        from turbine.analysis.packed_volume import Calculate_packed_volume
        harvester_volume = Calculate_packed_volume(design)["harvester_volume"]
    turbine_volume = harvester_volume + battery_volume
    total_volume = turbine_volume + solar_volume
    limit = container_volume * (1 - margin)
 
    return dict(
        mean_power=float(np.mean(power[ref])),
        mean_power_solar=float(np.mean(power_solar[ref])),
        variability=float(np.median(variability)),
        variability_solar=float(np.median(variability_solar)),
        n_locations=len(power),
        pct_target=float(np.sum(power >= target_power) / len(power) * 100),
        pct_target_solar=float(np.sum(power_solar >= target_power) / len(power) * 100),
        solar_power=solar_power, solar_fraction=solar_power / target_power,
        solar_fraction_ok=solar_power / target_power <= solar_fraction_limit,
        solar_volume=solar_volume, turbine_volume=turbine_volume,
        total_volume=total_volume, container_limit=limit,
        volume_ok=bool(total_volume < limit and turbine_volume < limit),
        downtime_hours=float(np.mean(downtime_hours(prob, v, cut_in, cut_out))),
        power=power, power_solar=power_solar,
    )
 