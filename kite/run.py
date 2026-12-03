"""
run.py - Kite module: design studies and figures
================================================

Runs on its own:  python kite/run.py  (or F5 in Spyder). Options and figures are listed in
kite/studies/__init__.py, e.g.  python kite/run.py best_designs --fresh
Figures and tables go to kite/outputs/results/.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # repo root: kite package, values.py

from kite.studies import main                                     # noqa: E402

if __name__ == '__main__':
    main()
