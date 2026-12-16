"""
Module tests of kite/model as a whole: power curve, sizing and energy bookkeeping.

M2 shape of the power curve (no dips: slow)   M3 sizing (slow)   M5 energy balance of a cycle
"""

import numpy as np
import pytest

from kite import model as km
from kite import wind

P = km.P
V = np.arange(1.0, 27.0, 1.0)


@pytest.fixture(scope='module')
def curve(geo):
    """Power curve of the selected kite (158.5 m2, 150-300 m, 50 kN) on 1 m/s steps."""
    from verification.kite.conftest import FMAX, S_SELECTED
    return [km.operating_point(v, S_SELECTED, geo, FMAX, P) for v in V]


# ---- M2 power curve --------------------------------------------------------------------------
def test_power_curve_one_operating_range(curve):
    """Below cut-in nothing, then power without gaps, then cut-out: one contiguous range."""
    flies = np.array([isinstance(c, dict) for c in curve])
    first, last = np.argmax(flies), len(flies) - 1 - np.argmax(flies[::-1])
    assert flies[first:last + 1].all()
    assert all(c is None for c in curve[:first])
    assert all(c == 'cutout' for c in curve[last + 1:])
    assert V[last] == P['v_cutout']


def test_power_rises_until_force_limit(curve):
    """Below the force limit more wind always gives more cycle power."""
    from verification.kite.conftest import FMAX
    ops = [(v, c) for v, c in zip(V, curve) if isinstance(c, dict)]
    for (v1, c1), (v2, c2) in zip(ops, ops[1:]):
        if c2['Fo'] < 0.99 * FMAX:
            assert c2['Pc'] > c1['Pc'], f'{v1} -> {v2} m/s'


def test_force_limit_reached_and_held(curve):
    """In strong wind the reel-out force sits at F_max (depowered), never above it."""
    from verification.kite.conftest import FMAX
    Fo = np.array([c['Fo'] for c in curve if isinstance(c, dict)])
    assert Fo.max() <= FMAX * (1 + 1e-6)
    assert Fo[-5:] == pytest.approx(FMAX, rel=1e-3)


@pytest.mark.slow
@pytest.mark.parametrize('kite', ['selected', 'S1 25 m2'])
def test_no_dip_above_force_limit(kite):
    """
    Above the force limit the power curve may fall towards cut-out, but never dips: no point
    more than 2% below both neighbours (0.5 m/s steps). A dip means the elevation search
    missed the best elevation (it did until Dec 2026: 25 m2 kite, 7.0 kW at 16.5 m/s between
    8.6 and 7.3 kW).
    """
    from math import radians, sin
    if kite == 'selected':
        from verification.kite.conftest import FMAX, S_SELECTED
        p, S, F = P, S_SELECTED, FMAX
        g = km.geometry(150.0, 300.0, F, p)
    else:
        p, S, F = dict(P, P_gen_max=20e3, w=22.8 / 19.75), 19.75, 5000.0
        g = km.geometry(200 * sin(radians(25)), 385 * sin(radians(25)), F, p)
    v = np.arange(10.0, P['v_cutout'] + 0.01, 0.5)
    Pc = np.array([c['Pc'] if isinstance(c, dict) else 0.0
                   for c in (km.operating_point(x, S, g, F, p) for x in v)])
    dips = [v[i] for i in range(1, len(v) - 1)
            if Pc[i] < 0.98 * min(Pc[i - 1], Pc[i + 1])]
    assert not dips, f'dips at {dips} m/s'


# ---- M5 energy balance -----------------------------------------------------------------------
@pytest.mark.parametrize('v', [7.0, 12.0, 18.0])
def test_cycle_energy_balance(geo, v):
    """
    Cycle power x cycle time = reel-out energy + transition energy - reel-in energy, with the
    reel-out energy P_o x (stroke - tether paid out in the transition) / v_o.
    """
    from verification.kite.conftest import FMAX, S_SELECTED
    c = km.operating_point(v, S_SELECTED, geo, FMAX, P)
    E_o = c['Po'] * max(geo['dl'] - c['dlx'], 0.0) / c['vo']
    assert c['Pc'] * (c['to'] + c['ti'] + c['tx']) == pytest.approx(E_o + c['Ex'] - c['Ei'], rel=1e-9)
    assert c['Po'] == pytest.approx(c['Fo'] * c['vo'], rel=1e-9)


# ---- M3 sizing -------------------------------------------------------------------------------
@pytest.mark.slow
def test_sized_kite_meets_target(sized):
    """The sized kite delivers the target mean power (to within the area tolerance S_tol)."""
    assert sized['P_mean'] == pytest.approx(sized['case']['P_target'], rel=0.01)
    pj, Pc = sized['pj'], sized['P_curve']
    assert sized['P_mean'] == pytest.approx(float(np.dot(pj, Pc)), rel=1e-9)


def _size(cls, Fmax, wind_data):
    df, dist = wind_data
    geo = km.geometry(150.0, 300.0, Fmax, P)
    vs, pj = wind.wind_bins(dist, cls, geo['zbar'])
    return km.size_kite(150.0, 300.0, Fmax, 30e3, vs, pj, S_hi=300.0)['S']


@pytest.mark.slow
def test_windier_class_needs_smaller_kite(wind_data):
    S = [_size(c, 50e3, wind_data) for c in (3, 4, 5)]
    assert S[0] > S[1] > S[2]


@pytest.mark.slow
def test_higher_force_limit_no_bigger_kite(wind_data):
    assert _size(4, 60e3, wind_data) <= _size(4, 40e3, wind_data) + 0.5   # S_tol = 0.5 m2
