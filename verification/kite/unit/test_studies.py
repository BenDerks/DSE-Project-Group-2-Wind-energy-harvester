"""
Unit tests of the calculation functions in kite/studies (the rest of studies is figures).

U13 power_from_curve, consistency_metrics
"""

import numpy as np
import pytest

from kite.studies.consistency import consistency_metrics, power_from_curve

# Hand-made design result: power curve on 1 m/s bins, cut-in 4.5 m/s, cut-out 20 m/s
RESULT = dict(v=[3.0, 4.0, 5.0, 6.0, 7.0, 20.0, 21.0], Pc=[0.0, 0.0, 10e3, 20e3, 30e3, 30e3, 0.0],
              v_in=4.5, v_out=20.0)


def test_power_from_curve_zero_outside_operation():
    v = np.array([4.0, 4.49, 20.01, 25.0])
    assert np.all(power_from_curve(RESULT, v) == 0.0)


def test_power_from_curve_on_bins_and_between():
    """At a bin centre the curve value; between bins linear; from 0 at cut-in to the first bin."""
    P = power_from_curve(RESULT, np.array([5.0, 5.5, 4.75]))
    assert P == pytest.approx([10e3, 15e3, 5e3])


def test_consistency_metrics_hand_case():
    """Output 0, 15 and 45 kW with probabilities 0.2, 0.5 and 0.3."""
    P = np.array([0.0, 15e3, 45e3])
    p = np.array([0.2, 0.5, 0.3])
    out = consistency_metrics(P, p)
    s, bins = out['summary'], out['bins']
    mean = 0.5 * 15 + 0.3 * 45
    assert s['mean_kW'] == pytest.approx(mean)
    assert s['sigma_kW'] == pytest.approx(np.sqrt(0.2 * mean**2 + 0.5 * (15 - mean)**2 + 0.3 * (45 - mean)**2))
    assert s['not_flying_pct'] == pytest.approx(20.0)
    assert bins['share_pct'].sum() == pytest.approx(100.0)
    assert bins.loc[bins['output'] == '0-20 kW', 'share_pct'].item() == pytest.approx(50.0)
    assert bins.loc[bins['output'] == '40-60 kW', 'share_pct'].item() == pytest.approx(30.0)
