"""Midterm literature & commercial reference benchmarks."""
import numpy as np
from turbine.wind_energy import BETZ, power_density_bins

RHO_STD = 1.225  # [kg/m^3] ISO 2533 sea-level air density

# Source: Endurance Wind Power E-3120 (35 kW, D = 19.2 m) IEC 61400-12-1 Datasheet
ENDURANCE_E3120 = dict(
    name="Endurance E-3120 (50 kW, D=19.2m)",
    diameter=19.2,
    cut_in=3.5,
    rated_speed=10,
    cut_out=25.0,
    rated_power_kw=50.0,
    curve_v=np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 25], dtype=float),
    curve_P_kw=np.array([0.0, 0.0, 0.0, 0.0, 2.1, 8.0, 15.2, 24.8, 35.8, 43.7, 50.5, 54.5, 57.2, 59.2, 59.2, 58.2, 56.8, 54.5, 51.0, 50.0], dtype=float),
)


def model_power_kw(v, diameter, cp=0.9, cut_in=3.0, cut_out=25.0, rho=RHO_STD):
    area = np.pi * diameter**2 / 4.0
    return power_density_bins(v, rho, cp, cut_in, cut_out) * area / 1e3