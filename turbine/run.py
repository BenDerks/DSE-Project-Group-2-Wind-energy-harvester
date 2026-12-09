"""
run.py - Turbine (HAWT) module
==============================

Runs on its own (or F5 in Spyder):
    python turbine/run.py                  power output, solar, volume and downtime (power_output.py)
    python turbine/run.py sensitivity      mean power vs Cp and rotor diameter (sensitivity_analysis.py)

The design (rotor diameter, hub height, ...) is set in turbine/design_options/turbine_options.py.
Wind data: wind_results_2024.csv in the repo root, turbine_site cells only.
Not yet written to values.json.
"""

import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))          # the scripts import analysis, design_options directly

if __name__ == '__main__':
    script = 'sensitivity_analysis.py' if sys.argv[1:2] == ['sensitivity'] else 'power_output.py'
    runpy.run_path(str(HERE / script), run_name='__main__')
