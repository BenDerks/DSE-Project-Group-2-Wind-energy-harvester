"""
kite/wind - wind input for the kite: wind classes and wind distributions at flying height
=========================================================================================

Turns the shared wind data (wind_results_2024.csv, from the wind resource assessment) into
what the kite model needs: wind-speed bins and probabilities per wind class at the kite's
altitude.

    settings.py       data file, data heights (40-400 m), class height and edges, bins
    classes.py        load_data(), mean_speed_at(), assign_classes(), class_summary()
    distributions.py  weibull_bin_probabilities(), class_distributions(), class_elevations(),
                      wind_bins(), distributions_to_table()

Typical use:
    df = assign_classes(load_data())
    dist = class_distributions(df)
    vs, pj = wind_bins(dist, class_id=4, z=225)     # bins at the kite's mean altitude
"""

from .settings import (DATA_FILE, OUTPUT_DIR, HEIGHTS, CLASS_HEIGHT, CLASS_EDGES, CLASS_NAMES,
                       BIN_WIDTH, BIN_CENTRES, CELL_AREA_EQUATOR_KM2, ELEVATION_COLUMN)
from .classes import load_data, mean_speed_at, assign_classes, class_summary
from .distributions import (weibull_bin_probabilities, class_distributions, class_elevations,
                            wind_bins, distributions_to_table)
