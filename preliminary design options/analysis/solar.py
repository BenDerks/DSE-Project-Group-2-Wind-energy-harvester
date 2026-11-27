import math


Solar_capacity_factor = 0.15
Panel_peak_power = 400
Panel_area = 1.72 * 1
Panel_thickness = 0.03
Tennis_court_area = 260


def solar_sizing(P_load, Solar_fraction):

    P_solar_average = Solar_fraction * P_load
    P_solar_peak = P_solar_average / Solar_capacity_factor
    Panel_volume = Panel_area * Panel_thickness
    Panels = math.ceil(P_solar_peak / Panel_peak_power)
    
    
    return {
        "solar_average_W": P_solar_average,
        "solar_peak_W": Panels * Panel_peak_power,
        "panels": Panels,
        "solar_volume": Panel_volume * Panels,
        "solar_area" : Panels * Panel_area,
        "fits_in_tennis_court" : (Panels * Panel_area) / Tennis_court_area
    }
