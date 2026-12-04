"""
S5 Kite model against AWESPA (awegroup, TU Delft): power curve of the TU Delft V3.25 kite from
AWESPA's inertia-free quasi-steady model (InertiaFree-QSM), the example result shipped with
AWESPA (config/example/inertiafree_qsm_power_curves.yml, commit ca80525, MIT licence),
https://github.com/awegroup/AWESPA. Extracted to data/awespa_v3_25_qsm.csv: 8 wind-profile
clusters x 23 wind speeds (at 200 m), cycle power, reel-out force and phase times.

Same system in both models (AWESPA config tudelft_V3_25.yml + inertiafree-qsm_settings.yml):
19.75 m2, 19 kg (wing 10.6 + control unit 8.4), C_L/C_D 0.63/0.14 reel-out and 0.4/0.12
reel-in, tether 6 mm, 724 kg/m3, C_D 1.1, F_max 8.2 kN, reeling speed up to 10 m/s, generator
40 kW, minimum tether force 750 N, reel-out azimuth 11.5 deg and course 93 deg.

Differences: AWESPA optimises the tether lengths and elevation per wind speed (its optimum:
about 160-475 m at ~30 deg) and follows the wind profile; the kite model flies a fixed stroke
(here 160-475 m at 30 deg) with one wind speed at its mean altitude. Profile 4 is used: the most
uniform profile (0.95-1.01 of the 200 m wind between 100 and 300 m).

Acceptance: below rated wind (7-12 m/s) cycle power within 10% and reel-out force within 10%
(verification: same model family). Above rated (14-25 m/s) within 25%, and the model not higher
than AWESPA (it does not optimise the stroke). Dec 2026: -5 to +3% below rated, -11 to -20%
above (before the reel-in force grid was widened: -60% at 23-25 m/s).
"""

from math import pi, radians, sin
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from kite import model as km

pytestmark = pytest.mark.slow

DATA = Path(__file__).resolve().parent / 'data' / 'awespa_v3_25_qsm.csv'
S, M, FMAX, D_TETHER = 19.75, 19.0, 8200.0, 0.006
R_MIN, R_MAX, BETA = 160.0, 475.0, 30.0


@pytest.fixture(scope='module')
def comparison():
    ref = pd.read_csv(DATA)
    ref = ref[(ref['profile'] == 4) & (ref['successful'] == 1)].reset_index(drop=True)
    p = dict(km.P, CLo=0.63, CDko=0.14, CLi=0.4, CDki=0.12, CDc=1.1, rho_t=724.0, beta_o=BETA,
             phi_o=11.5, chi_o=93.0, Fi_min=750.0, vmax=10.0, P_gen_max=40e3, w=M / S)
    geo = km.geometry(R_MIN * sin(radians(BETA)), R_MAX * sin(radians(BETA)), FMAX, p)
    geo.update(dt=D_TETHER, mt=pi / 4 * D_TETHER**2 * 724.0 * geo['rbar'])
    # Wind at the model's mean altitude from the profile shape (given at 150, 200 and 240 m)
    shape = np.interp(geo['zbar'], [150, 200, 240], [ref['shape_150'][0], 1.0, ref['shape_240'][0]])
    ops = [km.operating_point(v * shape, S, geo, FMAX, p) for v in ref['v_200m']]
    ref['P_model'] = [op['Pc'] if isinstance(op, dict) else 0.0 for op in ops]
    ref['F_model'] = [op['Fo'] if isinstance(op, dict) else 0.0 for op in ops]
    return ref


def test_power_below_rated(comparison):
    c = comparison[comparison['v_200m'].between(7, 12)]
    assert np.allclose(c['P_model'], c['P_cycle_W'], rtol=0.10)


def test_reel_out_force_below_rated(comparison):
    c = comparison[comparison['v_200m'].between(7, 12)]
    assert np.allclose(c['F_model'], c['F_out_N'], rtol=0.10)


def test_power_above_rated(comparison):
    c = comparison[comparison['v_200m'].between(14, 25)]
    assert np.allclose(c['P_model'], c['P_cycle_W'], rtol=0.25)
    assert np.all(c['P_model'] <= c['P_cycle_W'] * 1.02)
