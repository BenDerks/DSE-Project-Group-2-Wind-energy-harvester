"""
S1 Kite model against an independent reference code: the massless three-regime model of
Luchsinger (2013), port of R. Schmehl's awe_on_mars code (three_regime.py), 25 m2 TU Delft kite.

The force laws of both models agree exactly (unit tests U8). The cycle power differs on purpose:
the reference has no transition, no acceleration time, reels in at its steady reel-in elevation
(no climb) and may exceed v_max above the force limit. So the reference is an idealised upper
bound, and the test checks that the kite model stays below it but in the same range, and below
Loyd's ideal crosswind power.
"""

from math import cos, radians, sin

import numpy as np
import pytest

from kite import model as km
from verification.kite.subsystem import three_regime as tr
from verification.kite.subsystem.references import V_GRID, model_curve

pytestmark = pytest.mark.slow

S, FMAX, R_MIN, R_MAX, P_GEN = 19.75, 5000.0, 200.0, 385.0, 20e3
M_KITE = 22.8       # [kg] Schelbergen et al. 2020, Table 4


@pytest.fixture(scope='module')
def curves():
    p = dict(km.P, P_gen_max=P_GEN)
    beta = p['beta_o']
    zmin, zmax = R_MIN * sin(radians(beta)), R_MAX * sin(radians(beta))
    geo = km.geometry(zmin, zmax, FMAX, p)
    ref = tr.power_curve(V_GRID, geo['rho'], S, p['CLo'], p['CDko'], p['CLi'], p['CDki'],
                         p['CDc'], geo['dt'], R_MIN, R_MAX, beta, FMAX, P_GEN, p['vmax'], p['vmax'])
    p_matched = dict(p, phi_o=0.0, chi_o=90.0, amax=1e9, rho_t=1e-9, transition_energy=False)
    matched = model_curve(V_GRID, S, 1e-6, zmin, zmax, FMAX, p_matched)
    full = model_curve(V_GRID, S, M_KITE, zmin, zmax, FMAX, p)
    E2 = (p['CLo'] / p['CDko'])**2
    loyd = 4 / 27 * 0.5 * geo['rho'] * V_GRID**3 * S * p['CLo'] * np.sqrt(1 + 1 / E2) \
        * (1 + E2) * cos(radians(beta))**3
    return dict(ref=ref['P_c'], matched=matched, full=full, loyd=loyd)


@pytest.mark.parametrize('version', ['matched', 'full'])
def test_below_idealised_reference(curves, version):
    """Model cycle power at most the reference's (reference has fewer losses), where it flies."""
    P, ref = curves[version], curves['ref']
    fly = (P > 0) & (ref > 0)
    assert np.all(P[fly] <= ref[fly] * 1.02)


@pytest.mark.parametrize('version', ['matched', 'full'])
def test_same_range_as_reference(curves, version):
    """Between 6 and 20 m/s within 50% of the reference (Dec 2026: 28-43% below it)."""
    P, ref = curves[version], curves['ref']
    sel = (V_GRID >= 6) & (V_GRID <= 20)
    assert np.all(P[sel] >= 0.5 * ref[sel])


def test_below_loyd_limit(curves):
    """Never above Loyd's (1980) ideal crosswind power of the same kite (Dec 2026: at most 0.47)."""
    assert np.max(curves['full'] / curves['loyd']) < 1.0
