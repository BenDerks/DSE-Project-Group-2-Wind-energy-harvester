"""
S3 / S4 Kite model against products (references.py holds every input and its source):

    S3 Kitepower Falcon 100 kW   brochure power curve (electrical). No wind height is given; the
                                 wind is read at 10 m (assumed) and scaled to the flight height.
                                 The kite is an LEI kite like the TU Delft V3: model aerodynamics.
    S4 SkySails PN-14            power curve measured by Windtest (IEC 61400-12-1, electrical, wind
                                 at 200 m). The ram-air kite's reel-out L/D (5.5) is CALIBRATED on
                                 this curve, so S4 checks the calibration, not an independent result.

Acceptance: within 25% (company data; kite L/D and flight paths are not published). S4 also allows
5 kW absolute below 12 m/s (read-off accuracy about 2 kW, powers of 5-15 kW). Known gap (xfail):
the Falcon mean power at Rayleigh 9 m/s (-27%): the model levels off at about 78 kW, the brochure
at 100-120 kW, because the model's reel-in is far costlier than the brochure's (73-81 kW for 27 s
against 20 kW for 20 s); the brochure curve also exceeds its own 100 kW nominal cycle.
Dec 2026: S4 -19% to +6% (the three lowest points +2 to +3 kW); S3 Rayleigh 5/7/9 m/s +17/-12/-27%.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from verification.kite.subsystem.references import (ETA, FALCON, V_GRID, falcon_curve, falcon_model,
                                                    rayleigh, skysails_model)

pytestmark = pytest.mark.slow
TOL = 0.25
DATA = Path(__file__).resolve().parent / 'data'


# ---- S3 Kitepower Falcon -----------------------------------------------------------------
@pytest.fixture(scope='module')
def falcon():
    """Model curves for the two readings of the brochure's wind height (references.py)."""
    return dict(flight=falcon_model(V_GRID), ground=falcon_model(V_GRID, FALCON['z_ref']))


def test_falcon_light_wind_inside_wind_height_band(falcon):
    c = (V_GRID >= 5.0) & (V_GRID <= 7.5)
    published = falcon_curve(V_GRID[c])
    assert np.all(published >= falcon['flight'][c]) and np.all(published <= falcon['ground'][c])


GAP_HIGH = ('known gap: the model levels off at about 78 kW, the brochure at 100-120 kW. Reel-out '
            'matches (130 kW for 84 s against 80 s); the model reel-in draws 73-81 kW for 27 s, the '
            'brochure 20 kW for 20 s')


@pytest.mark.parametrize('mean', [5.0, 7.0,
                                  pytest.param(9.0, marks=pytest.mark.xfail(reason=GAP_HIGH, strict=False))])
def test_falcon_mean_power(falcon, mean):
    vv = np.arange(0.25, 30, 0.5)
    published = np.sum(rayleigh(mean, vv) * falcon_curve(vv))
    model = np.sum(rayleigh(mean, V_GRID) * falcon['ground'])
    assert model == pytest.approx(published, rel=TOL)


# ---- S4 SkySails PN-14 -------------------------------------------------------------------
@pytest.fixture(scope='module')
def skysails():
    w = pd.read_csv(DATA / 'skysails_pn14_windtest.csv')
    w = w[w['kind'] == 'measured']
    return w['v_ref_m_s'].to_numpy(), w['P_cycle_kW'].to_numpy() * 1e3, \
        skysails_model(w['v_ref_m_s'].to_numpy(), eta=ETA)


def test_skysails_measured_below_force_limit(skysails):
    v, measured, model = skysails
    c = v < 12.0
    assert np.allclose(model[c], measured[c], rtol=TOL, atol=5e3)


def test_skysails_measured_at_force_limit(skysails):
    v, measured, model = skysails
    c = v >= 12.0
    assert np.allclose(model[c], measured[c], rtol=TOL)
