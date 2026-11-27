import numpy as np


def Calculate_geometry(Design):

    Result = Design.copy()

    Rotor_diameter = Design["rotor_diameter"]
    Hub_height = Design["hub_height"]
    Rotor_radius = Rotor_diameter / 2
    Rotor_area = np.pi * Rotor_radius**2
    Blade_length = Rotor_radius

    Ground_clearance = Hub_height - Rotor_radius
    Rotor_top_height = Hub_height + Rotor_radius

    Result.update({
        "Rotor_radius": Rotor_radius,
        "Rotor_area": Rotor_area,
        "Blade_length": Blade_length,
        "Ground_clearance": Ground_clearance,
        "Rotor_top_height": Rotor_top_height
    })

    return Result