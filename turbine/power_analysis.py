import numpy as np


def wind_power_density(rho, wind_speed, cp):
    """
    Calculate the power extracted from the wind per unit rotor area.

    Parameters
    ----------
    rho : float
        Air density [kg/m^3]
    wind_speed : float or array
        Wind speed [m/s]
    cp : float
        Power coefficient [-]

    Returns
    -------
    float or array
        Power density [W/m^2]
    """
    return 0.5 * rho * wind_speed**3 * cp