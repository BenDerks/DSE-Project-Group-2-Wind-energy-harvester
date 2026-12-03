"""
selection.py - Which designs compete for the best design per wind class
=======================================================================

Candidates: the one-at-a-time studies (baseline, F_max study, every height window) for every
class, F_max at most FMAX_LIMIT. Best design = smallest kite area (figures_summary.py).
"""

from .settings import FMAX_LIMIT
from .cases import N_CLASSES, cases_fmax, cases_per_class, height_windows, make_case


def candidate_cases():
    """The design cases that compete for the best design of each class."""
    heights = [make_case(c, zmin=a, zmax=b) for c in range(1, N_CLASSES + 1)
               for a, b in height_windows()]
    cases = []
    for c in cases_per_class() + cases_fmax() + heights:
        if c not in cases and c['Fmax'] <= FMAX_LIMIT:
            cases.append(c)
    return cases
