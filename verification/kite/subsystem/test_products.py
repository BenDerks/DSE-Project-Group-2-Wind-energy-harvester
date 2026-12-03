"""
S3 / S4 Kite model against products, with the inputs of their data sheets (references.py):

    S3 Kitepower Falcon 100 kW   published power curve (electrical), mean power for Rayleigh wind
    S4 SkySails PN-14            annual energy at 9 m/s mean (Rayleigh, wind at 200 m) and the
                                 cycle power at rated wind (13 m/s)

Acceptance: within 25% (validation: data sheets leave out kite L/D, reel-out heights and for the
Falcon the reference height of the wind). Both are known gaps (Dec 2026): the model is about
58% below the Falcon curve and 33% below the PN-14 annual energy. They are marked xfail (expected
to fail) with the reason, so they show up in every run without failing it. The products'
kites are likely better than the model's TU Delft V3 kite (L/D 4.5): the old verification found
that the PN-14 energy is matched at a kite L/D of about 6.
"""

from math import radians, sin

import numpy as np
import pytest

from kite import model as km
from verification.kite.subsystem.references import (ETA, FALCON, SKYSAILS, V_GRID, falcon_curve,
                                                    model_curve, rayleigh)

pytestmark = pytest.mark.slow
TOL = 0.25


# ---- S3 Kitepower Falcon -----------------------------------------------------------------
@pytest.fixture(scope='module')
def falcon():
    beta = km.P['beta_o']
    zmin, zmax = FALCON['r_min'] * sin(radians(beta)), FALCON['r_max'] * sin(radians(beta))
    A = FALCON['curve_area_flat']                                         # 100 m2 flat
    S = A * FALCON['area_proj_V9'][0] / FALCON['area_flat_V9'][0]
    m = FALCON['mass_60'] / 60.0 * A                                      # ASSUMED: mass ~ area
    p = dict(km.P, P_gen_max=FALCON['P_reel_out_el'] / ETA)
    return model_curve(V_GRID, S, m, zmin, zmax, FALCON['F_max'], p, eta=ETA)


@pytest.mark.xfail(reason='known gap: model ~58% below the Falcon curve (wind height and kite '
                          'L/D of the brochure unknown)', strict=False)
@pytest.mark.parametrize('mean', [5.0, 7.0, 9.0])
def test_falcon_mean_power(falcon, mean):
    vv = np.arange(0.25, 30, 0.5)
    published = np.sum(rayleigh(mean, vv) * falcon_curve(vv))
    model = np.sum(rayleigh(mean, V_GRID) * falcon)
    assert model == pytest.approx(published, rel=TOL)


# ---- S4 SkySails PN-14 -------------------------------------------------------------------
@pytest.fixture(scope='module')
def skysails():
    sk = SKYSAILS
    beta = km.P['beta_o']
    zmax = sk['r_max'] * sin(radians(beta))
    zmin = 2 * sk['z_flight'] - zmax                              # average height 200 m
    d = sk['d_tether']
    Fmax = km.P['sigma'] * np.pi / 4 * d**2                       # ASSUMED: tether sized as in the model
    p = dict(km.P, rho_t=sk['tether_mass_per_m'] / (np.pi / 4 * d**2), P_gen_max=sk['P_gen'])
    return model_curve(V_GRID, sk['area_flat'] * sk['proj_over_flat'], sk['mass'], zmin, zmax,
                       Fmax, p, geo_update=dict(rho=sk['rho']))


@pytest.mark.xfail(reason='known gap: model ~33% below the data-sheet energy (kite L/D ~6 needed)',
                   strict=False)
def test_skysails_annual_energy(skysails):
    aep = np.sum(rayleigh(9.0, V_GRID) * skysails) * 8760          # [Wh]
    assert aep == pytest.approx(SKYSAILS['AEP_9'] / 3600, rel=TOL)


@pytest.mark.xfail(reason='known gap: model ~110 kW at 13 m/s, data sheet "up to" 200 kW',
                   strict=False)
def test_skysails_rated_power(skysails):
    i = int(np.argmin(abs(V_GRID - SKYSAILS['v_rated'])))
    assert skysails[i] == pytest.approx(SKYSAILS['P_rated_cycle'], rel=TOL)
