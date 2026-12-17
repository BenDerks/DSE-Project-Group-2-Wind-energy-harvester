"""
kite/studies - Kite design studies: wind classes -> kite sizing -> figures
==========================================================================

WHAT IT DOES
    Links the wind classes (kite/wind) to the kite model (kite/model): for every case (wind
    class + design inputs + parameter changes) it sizes the kite for the target mean power and
    plots how the kite changes.

FIGURES (kite/outputs/results/)
    1 size_vs_height       kite area against z_min and stroke, every class (mean altitude <= 400 m)
    1b lifecost_vs_height  lifetime kite + tether cost incl. replacements for the same windows (cost.py)
    2 size_vs_ld           kite area against the kite lift-to-drag ratio, one line per class
    3 size_vs_fmax         kite area against the maximum tether force, one line per class
    3b cost_vs_fmax        LCoE against the maximum tether force (cost.py), + cost_vs_fmax.csv
    3c lifecost_vs_fmax    lifetime kite + tether cost incl. replacements against F_max (cost.py)
    4 power_curves         power curve of the kite designed for each class
    5 wind_classes         number of data points (areas) per mean wind speed, per class
    6 best_designs         FINAL SUMMARY: smallest design per class, figure + best_designs.csv
    7 output_consistency   SELECTED design (settings.py) only: share of the year per 20 kW output
                           bin with the mean and the 1- and 2-sigma levels (class wind
                           distribution, as the sizing); consistency_*.csv tables

HOW TO RUN
    python kite/run.py studies                        all figures
    python kite/run.py studies size_vs_ld size_vs_fmax    only these figures
    python kite/run.py studies --workers 4            number of parallel processes
    python kite/run.py studies --fresh                ignore cached results and recompute

    Results are cached in kite/outputs/kite_cache.pkl, keyed by the case and by the contents
    of the model and wind code (kite/model/, kite/wind/) and the wind data file. A changed
    study setting recomputes only the changed cases; changed model code recomputes everything.

RUN TIME
    One case (a full sizing) takes a few seconds on one core with numba (1-3 min without);
    cases run in parallel. All figures need about 260 cases. Cached cases are not recomputed; a
    model or data change resets the cache.

SITE ELEVATION
    Each case uses the mean ground elevation of its wind class (wind.class_elevations) for the
    air density. USE_SITE_ELEVATION = False (settings.py) uses sea level everywhere; so does
    data without an elevation column.

CODE
    settings.py           baseline design, study ranges, colours: edit these for other studies
    cases.py              make_case(), the cases each figure needs, result cache
    runner.py             run_case(), run_cases() (parallel)
    style.py              shared axis style and labels
    figures_per_class.py  figures 4, 6
    figures_studies.py    figures 1, 2, 3, 5
    selection.py          the designs that compete for the best design
    figures_summary.py    figure 7
    consistency.py        figure 8
    cli.py                FIGURES and main()
"""

import matplotlib
matplotlib.use('Agg')                       # files only, no window

from .settings import (KITE, RESULT_DIR, CACHE_FILE, BASE, FMAX_LIMIT, S_MAX,  # noqa: E402
                       USE_SITE_ELEVATION, SITE_ELEVATION, HEIGHT_ZMIN, HEIGHT_STROKES,
                       HEIGHT_ZMAX_LIMIT, HEIGHT_ZBAR_LIMIT, HEIGHT_CLASSES, LD_VALUES, LD_CLASSES, FMAX_VALUES,
                       FMAX_CLASSES, SELECTED, WORKERS,
                       C_KITE, C_TETHER, C_GREY, C_LINES)
from .cases import (make_case, _key, load_cache, save_cache, N_CLASSES,  # noqa: E402
                    cases_per_class, height_windows, design_windows, cases_height, ld_case, cases_ld, cases_fmax)
from .runner import run_case, run_cases                                              # noqa: E402
from .figures_per_class import fig_power_curves, fig_wind_classes                    # noqa: E402
from .figures_studies import (fig_size_vs_height, fig_size_vs_ld, fig_size_vs_fmax)  # noqa: E402
from .selection import candidate_cases                                               # noqa: E402
from .figures_summary import cases_best, best_designs, fig_best_designs              # noqa: E402
from .cost import COST, case_cost, cost_table, fig_cost_vs_fmax, fig_lifecost_vs_fmax, fig_lifecost_vs_height                    # noqa: E402
from .consistency import (cases_selected, power_from_curve, fine_wind_distribution,  # noqa: E402
                          consistency_metrics, fig_output_consistency)
from .cli import FIGURES, main                                                       # noqa: E402
