"""
settings.py - Design study settings: baseline design, study ranges, colours
===========================================================================
"""

import os
from pathlib import Path


# =====================================================================================
# SETTINGS - change these to run other studies
# =====================================================================================
KITE = Path(__file__).resolve().parents[1]          # kite module folder (kite/)

# Figures and tables of the studies, and the result cache. Best design = smallest kite area.
RESULT_DIR = KITE / 'outputs' / 'results'
CACHE_FILE = KITE / 'outputs' / 'kite_cache.pkl'

# Baseline design; each study changes one thing [m, m, N, W]
BASE = dict(zmin=150.0, zmax=300.0, Fmax=50e3, P_target=30e3)

# Highest maximum tether force a design may use [N]: caps the designs the best-design summary
# (figures_summary.py) can pick. The F_max study (FMAX_VALUES) goes beyond it, to show what a
# higher limit would give.
FMAX_LIMIT = 50e3

# Largest kite area the sizing loop may use [m2]. A search bound for now; should become S_max
# from the volume budget. Classes that need more are shown as 'not feasible'.
S_MAX = 300.0

# Air density at the site's ground elevation (True) or at sea level (False)
USE_SITE_ELEVATION = True

# Mean ground elevation per class [m]; filled by main() from the data, read by make_case()
SITE_ELEVATION = {}

# ---- Study 2: flying heights ---------------------------------------------------------
# Every combination of z_min and stroke (z_max - z_min), up to z_max = 300 m.
# Why at most 300 m: at the fixed 25 deg elevation the tether is z / sin(25 deg) = 2.4 z long,
# so 300 m needs a 710 m tether. That is within the 600-800 m tether of the SkySails PN-14,
# which specifies its performance at a flight altitude of 200 m (data sheet Venyo PN-14,
# 2025); Kitepower's 350 m tether (kitepower website, Falcon) reaches about 150 m at 25 deg.
# All heights stay inside the measured wind data (up to 400 m), so nothing is extrapolated.
HEIGHT_ZMIN = [50, 75, 100, 125, 150]              # [m]
HEIGHT_STROKES = [50, 100, 150]                    # [m] z_max - z_min
HEIGHT_ZMAX_LIMIT = 300                            # [m]
HEIGHT_CLASSES = list(range(1, 11))                # every wind class (C1-C10)

# ---- Study 3: kite lift-to-drag ratio (C_L,o fixed at 0.9, C_D,k,o = C_L,o / (L/D)) ----
# Value -> source. 4.5 is the baseline in model.P.
LD_VALUES = {
    3.6: 'TU Delft V3 kite, traction average (van der Vlugt et al. 2019)',
    4.0: 'TU Delft V3 kite, reel-out average in flight (Oehler & Schmehl 2019)',
    4.5: 'TU Delft V3 kite parameters (Schelbergen et al. 2020, Table 4) - baseline',
    5.0: 'TU Delft V3 kite, measured peak (Oehler & Schmehl 2019)',
    6.0: 'small ram-air kites, 3-6 m2 (de Wachter 2008; Dadd et al. 2010; via Oehler & Schmehl '
         '2019); consistent with the SkySails PN-14 data sheet',
}
LD_CLASSES = list(range(1, 11))

# ---- Study 4: maximum tether force -----------------------------------------------------
# A design choice. For reference: Kitepower Falcon kite 3.5 t = 34 kN (Kitepower website).
# The tether diameter follows from F_max and the allowable stress (Joshi et al. 2024).
# 30-60 kN in steps of 5 kN; values above FMAX_LIMIT appear in the figure only.
FMAX_VALUES = [30e3, 35e3, 40e3, 45e3, 50e3, 55e3, 60e3]   # [N]
FMAX_CLASSES = list(range(1, 11))

# ---- Extra: sensitivity of the kite area to the model parameters (one class) ------------
SENS_CLASS = 7

# Sensitivity study: (parameter, low, high, label); baseline values in model.P
SENSITIVITY = [
    ('w',      1.15, 2.0,  'Kite mass per area w [kg/m2] (V3 kite / Cayon 2026)'),
    ('CLo',    0.8,  1.0,  'Lift coefficient reel-out C_L,o'),
    ('CDko',   0.18, 0.25, 'Kite drag C_D,k,o (L/D 5.0 / 3.6)'),
    ('vmin',   1.0,  3.0,  'Minimum reeling speed v_min [m/s]'),
    ('vmax',   8.0,  12.0, 'Maximum reeling speed v_max [m/s]'),
    ('beta_o', 20.0, 30.0, 'Reel-out elevation beta_o [deg]'),
    ('sigma',  5.6e8, 8.4e8, 'Tether allowable stress sigma_t [MPa]'),
]
# Divisor for values shown in the sensitivity chart (sigma in MPa, not Pa)
DISPLAY_SCALE = {'sigma': 1e6}

# ---- Output consistency of the selected design (consistency.py) -----------------------
# The design the team selected (2 Dec 2026): class C4, 150-300 m, F_max 50 kN (159 m2 kite).
SELECTED = dict(cls=4, zmin=150.0, zmax=300.0, Fmax=50e3)
POWER_BIN = 20e3                        # [W] width of the output bins
POWER_MAX = 200e3                       # [W] last bin edge; higher output goes in the top bin

WORKERS = max(1, (os.cpu_count() or 2) - 1)

# Colours: one accent for the kite, greys for context
C_KITE = '#2b6cb0'
C_TETHER = '#90a4b8'
C_GREY = '#9a9a9a'
C_LINES = ['#2b6cb0', '#d97706', '#2f855a', '#9b2c2c', '#6b46c1']
