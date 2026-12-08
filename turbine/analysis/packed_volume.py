import numpy as np
from turbine.analysis.transport import Fits_through_door


Electrical_volume = 1.0
Drivetrain_factor = 0.0012

Tower_d0 = 0.10                    # m
Tower_d_slope = 0.01

Hawt_chord_ratio = 0.10
Hawt_thickness_ratio = 0.50

Wing_thickness_ratio = 0.15
Tail_fuselage_factor = 1.25


Ground_station_volume = 8.0        # m^3

Max_sections = 50


def Sections_needed(Length, Width, Height):

    for Sections in range(1, Max_sections + 1):

        if Fits_through_door((Length / Sections, Width, Height)):
            return Sections

    return None


def Tower_volume(Height):

    Diameter = Tower_d0 + Tower_d_slope * Height

    return Height * Diameter**2, Sections_needed(Height, Diameter, Diameter)


def Calculate_packed_volume(Design):

    Breakdown = {}
    Sections = {}

    Radius = Design["rotor_diameter"] / 2
    Chord = Hawt_chord_ratio * Radius
    Thickness = Hawt_thickness_ratio * Chord
    Swept_area = np.pi * Radius**2
    Breakdown["blades"] = Design["blade_count"] * Radius * Chord * Thickness
    Sections["blade"] = Sections_needed(Radius, Chord, Thickness)
    Breakdown["tower"], Sections["tower"] = Tower_volume(Design["hub_height"])
    Breakdown["drivetrain"] = Drivetrain_factor * Swept_area**1.5

    return {
        "harvester_volume": sum(Breakdown.values()),
        "volume_breakdown": Breakdown,
        "sections": Sections,
        "sections_fit_door": None not in Sections.values(),
    }
