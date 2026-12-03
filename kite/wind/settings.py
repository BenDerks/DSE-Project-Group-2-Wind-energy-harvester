"""
settings.py - Wind analysis settings: data file, heights, wind classes, wind-speed bins
=======================================================================================
"""

from pathlib import Path
import numpy as np


# =====================================================================================
# SETTINGS - change these, not the code below
# =====================================================================================
REPO = Path(__file__).resolve().parents[2]          # repository root
DATA_FILE = REPO / 'wind_results_2024.csv'          # shared wind data (wind resource assessment)
OUTPUT_DIR = REPO / 'kite' / 'outputs'

# Heights with Weibull parameters in the data [m above ground level]
HEIGHTS = [40, 100, 200, 300, 400]

# Wind classes by annual MEAN wind speed at CLASS_HEIGHT; edges in m/s. Like IEC classes at a
# turbine's hub height, the class height is the kite's operating height: 225 m, the mean
# reel-out altitude of the 150-300 m window. 225 m is not a data height; the mean speed there
# is interpolated linearly between 200 and 300 m (mean_speed_at), as wind_bins() does for the
# kite. The first class has no lower, the last no upper limit. 30,773 points (every row of
# the data is flagged kite_site), 4.0-14.1 m/s at 225 m, median 6.4 m/s. 7.5 m/s is an edge
# (lower bound of IEC wind class III, the market-analysis threshold). Kite runs skip empty
# classes.
CLASS_HEIGHT = 225
CLASS_EDGES = [0.0, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0, np.inf]


def _class_names(edges):
    """Readable class names from the edges, e.g. 'C3: 5.5-6.0 m/s'."""
    names = []
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:]), start=1):
        if lo == 0:
            names.append(f'C{i}: < {hi} m/s')
        elif np.isinf(hi):
            names.append(f'C{i}: >= {lo} m/s')
        else:
            names.append(f'C{i}: {lo}-{hi} m/s')
    return names


CLASS_NAMES = _class_names(CLASS_EDGES)

# Wind-speed bins for the kite model: centres 0.5, 1.5, ... 34.5 m/s, width 1 m/s
# (probability above 35 m/s is negligible).
BIN_WIDTH = 1.0
BIN_CENTRES = np.arange(0.5, 35.0, BIN_WIDTH)

# ERA5 cell area at the equator, 0.25 deg grid [km2]; scales with cos(latitude).
# Check: equals the largest GWA area in the data.
CELL_AREA_EQUATOR_KM2 = 772.8

# Column with the ground elevation above sea level [m], for the air density at the kite's
# altitude (z_site in the kite model's geometry()). Missing column: sea level is assumed, with a warning.
# Rename here if the data uses another name.
ELEVATION_COLUMN = 'elevation_m'
