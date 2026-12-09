import math


Solar_capacity_factor = 0.15
Panel_peak_power = 400
Panel_area = 1.72 * 1
Panel_thickness = 0.03
pallet_volume = 2.51


def solar_sizing(P_load, Solar_fraction):

    P_solar_average = Solar_fraction * P_load
    P_solar_peak = P_solar_average / Solar_capacity_factor
    Panels = math.ceil(P_solar_peak / Panel_peak_power)
    Panels_volume = Panel_area * Panel_thickness * Panels
    Panels_area = Panels * Panel_area
    pallets = Panels_volume / pallet_volume
    
    
    return {
        "solar_average_W": P_solar_average,
        "solar_peak_W": Panels * Panel_peak_power,
        "panels": Panels,
        "solar_volume": Panels_volume,
        "solar_area" : Panels_area,
        "pallets" : pallets
    }
