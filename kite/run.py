"""
run.py - Kite module: selected design -> values.json, and the design studies
============================================================================

Runs on its own (or F5 in Spyder):
    python kite/run.py                          size the selected design, write values.json
    python kite/run.py studies                  all design-study figures
    python kite/run.py studies best_designs     only these figures (options: kite/studies/__init__.py)

The selected design is SELECTED in kite/studies/settings.py. Figures and tables go to
kite/outputs/results/.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # repo root: kite package, values.py

from kite.design import write_values                              # noqa: E402
from kite.studies import main as studies                          # noqa: E402

if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'studies':
        sys.argv.pop(1)
        studies()
    else:
        r = write_values()
        print(f"Selected design: S = {r['S']:.1f} m2, mean power {r['P_mean'] / 1e3:.1f} kW "
              f"-> values.json (kite)")
