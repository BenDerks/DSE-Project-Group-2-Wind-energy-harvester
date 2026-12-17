"""
run.py - Turbine (HAWT) module
==============================

Runs on its own (or F5 in Spyder):
    python turbine/run.py                  power output, solar, volume and downtime (power_output.py)
    python turbine/run.py sensitivity      mean power vs Cp and rotor diameter (sensitivity_analysis.py)
    python turbine/run.py consistency      output stability figure, as for the kite (consistency.py)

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
    scripts = {'sensitivity': 'sensitivity_analysis.py', 'consistency': 'consistency.py'}
    script = scripts.get(sys.argv[1] if len(sys.argv) > 1 else None, 'power_output.py')
    runpy.run_path(str(HERE / script), run_name='__main__')
