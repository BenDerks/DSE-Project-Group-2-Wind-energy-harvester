"""
Module test of the numerical settings (calculation verification): the answer must not depend on
the step sizes chosen for speed.

M4 FAST vs ACCURATE settings, 1 m/s vs 0.5 m/s wind bins (both slow)
"""

import numpy as np
import pytest

from kite import model as km
from kite.model.numerics import ACCURATE, NUM
from kite.studies.consistency import fine_wind_distribution

P = km.P


@pytest.mark.slow
def test_fast_vs_accurate_settings(wind_data, geo):
    """
    Mean power of the selected kite with the FAST settings (used in the studies) against the
    ACCURATE ones: FAST is documented as about 1% low, so allow 2%.
    """
    from verification.kite.conftest import FMAX, S_SELECTED
    _, dist = wind_data
    from kite import wind
    vs, pj = wind.wind_bins(dist, 4, geo['zbar'])
    fast, _ = km.mean_power(S_SELECTED, geo, FMAX, vs, pj, P)
    saved = dict(NUM)
    try:
        NUM.update(ACCURATE)
        accurate, _ = km.mean_power(S_SELECTED, geo, FMAX, vs, pj, P)
    finally:
        NUM.clear()
        NUM.update(saved)
    assert fast == pytest.approx(accurate, rel=0.02)
    assert fast <= accurate * 1.001          # FAST searches a coarser grid: never higher


@pytest.mark.slow
def test_wind_bin_width(wind_data, geo):
    """Halving the wind bins (1 -> 0.5 m/s) changes the mean power by less than 1.5%."""
    from verification.kite.conftest import FMAX, S_SELECTED
    df, dist = wind_data
    from kite import wind
    vs, pj = wind.wind_bins(dist, 4, geo['zbar'])
    coarse, _ = km.mean_power(S_SELECTED, geo, FMAX, vs, pj, P)
    vf, pf = fine_wind_distribution(df, 4, geo['zbar'], step=0.5)
    fine, _ = km.mean_power(S_SELECTED, geo, FMAX, vf, pf, P)
    assert coarse == pytest.approx(fine, rel=0.015)
