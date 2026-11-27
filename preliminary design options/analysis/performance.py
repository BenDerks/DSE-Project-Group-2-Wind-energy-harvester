import numpy as np

from models.turbine import turbine_power
from inputs.system_parameters import Eta_turbine, Cp_HAWT


def calculate_design_power(design, rho, wind_speed):
    result = design.copy()
    result.update(calculate_turbine_power(design, rho, wind_speed))
    return result


def calculate_turbine_power(design, rho, wind_speed, Cp=None):
    rotor_area = np.pi * design["rotor_diameter"] ** 2 / 4
    if Cp is None:
        Cp = Cp_HAWT
    power = turbine_power(rho, wind_speed, rotor_area, Cp, Eta_turbine)

    return {"power_W": power, "power_kW": power / 1000}