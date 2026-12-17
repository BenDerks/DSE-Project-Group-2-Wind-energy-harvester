"""
cli.py - The figure list and main() of  python kite/run.py studies
==================================================================
"""

import argparse
import time

import matplotlib.pyplot as plt

from .. import wind as da
from .settings import RESULT_DIR, SITE_ELEVATION, WORKERS
from .cases import cases_fmax, cases_height, cases_ld, cases_per_class
from .runner import run_cases
from .figures_per_class import fig_power_curves, fig_wind_classes
from .figures_studies import fig_size_vs_fmax, fig_size_vs_height, fig_size_vs_ld
from .figures_summary import cases_best, fig_best_designs
from .consistency import cases_selected, fig_output_consistency
from .cost import fig_cost_vs_fmax, fig_lifecost_vs_fmax, fig_lifecost_vs_height


FIGURES = {
    'size_vs_height': (cases_height, fig_size_vs_height),
    'lifecost_vs_height': (cases_height, fig_lifecost_vs_height),
    'size_vs_ld': (cases_ld, fig_size_vs_ld),
    'size_vs_fmax': (cases_fmax, fig_size_vs_fmax),
    'cost_vs_fmax': (cases_fmax, fig_cost_vs_fmax),
    'lifecost_vs_fmax': (cases_fmax, fig_lifecost_vs_fmax),
    'power_curves': (cases_per_class, fig_power_curves),
    'wind_classes': (lambda: [], fig_wind_classes),
    'best_designs': (cases_best, fig_best_designs),
    'output_consistency': (cases_selected, fig_output_consistency),
}


def save(fig, path, tries=5):
    """Save a figure; retry briefly when another program holds the file (OSError on Windows)."""
    for i in range(tries):
        try:
            fig.savefig(path, dpi=150)
            return
        except OSError:
            if i == tries - 1:
                raise
            time.sleep(1.0)


# =====================================================================================
# MAIN
# =====================================================================================
def main():
    parser = argparse.ArgumentParser(description='Kite design studies and figures')
    parser.add_argument('figures', nargs='*',
                        help=f'figures to make (default all): {", ".join(FIGURES)}')
    parser.add_argument('--workers', type=int, default=WORKERS, help='parallel processes')
    parser.add_argument('--fresh', action='store_true', help='ignore the cache and recompute')
    args = parser.parse_args()
    names = args.figures or list(FIGURES)

    # Wind classes from the data (kite/wind)
    df = da.assign_classes(da.load_data())
    dist = da.class_distributions(df)
    SITE_ELEVATION.update(da.class_elevations(df))

    # Cases for the chosen figures; shared cases are run once
    cases = []
    for name in names:
        for c in FIGURES[name][0]():
            if c not in cases:
                cases.append(c)
    res = run_cases(cases, dist, workers=args.workers, fresh=args.fresh)

    out = RESULT_DIR
    out.mkdir(parents=True, exist_ok=True)
    for name in names:
        fig = FIGURES[name][1](res, df)
        save(fig, out / f'{name}.png')
        plt.close(fig)
        print(f'saved {out / name}.png')
