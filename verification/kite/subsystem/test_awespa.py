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
about 160-475 m at ~30 deg; reel-in energy / force suggests the stroke grows from ~200 m in light
wind to ~360 m in strong wind) and follows the wind profile; the kite model flies a fixed stroke
(here 160-475 m at 30 deg) with one wind speed at its mean altitude. Profile 4 is used: the most
uniform profile (0.95-1.01 of the 200 m wind between 100 and 300 m).

Acceptance, over the whole range where both models fly (7-25 m/s; tolerance per regime):
  - cut-in: the first wind speed with power within 1 m/s of AWESPA's (5 and 6 m/s are compared
    only this way: there the power is below 1 kW, so a % deviation says nothing)
  - cycle power, below rated (7-13 m/s): within 10% (same model family, same regime)
  - cycle power, above rated (14-25 m/s): within 25% and not above AWESPA (+2%): the kite model
    does not optimise its stroke and elevation per wind speed, so it can only be lower
  - reel-out force, 7-25 m/s: within 15% (AWESPA re-optimises its stroke and elevation where the
    force limit is approached, a kink at 11-12 m/s that the fixed-stroke model does not have)
  - reel-in force, 7-25 m/s: within 20% (both optimise it; the optimum is flat, so a looser band)
Reel-in time and power are not tested. Both models reel in at a constant, optimised tether force
while the kite climbs (van der Vlugt et al. 2019), but they book the phases differently: in the
kite model the reel-in starts with the climb out of the wind window (winch at its minimum speed,
about half of the reel-in time), while AWESPA's cycle holds ~16 s outside reel-out and reel-in
that probably contains it. So the model's reel-in is 1.4-1.8x longer, but its whole cycle only
~7% longer (20 m/s: 142 vs 133 s). Shown in plots.py (5_awespa.png).
Dec 2026: power +3 to -7% below rated, -10 to -17% above; reel-out force -2 to +10.5% (11 m/s);
reel-in force -3 to +16%; cut-in 6 vs 5 m/s.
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
    ref['Fi_model'] = [op['Fi_mean'] if isinstance(op, dict) else 0.0 for op in ops]
    return ref


def test_cut_in(comparison):
    first = lambda col: comparison.loc[comparison[col] > 0, 'v_200m'].min()  # noqa: E731
    assert abs(first('P_model') - first('P_cycle_W')) <= 1.0


def test_power_below_rated(comparison):
    c = comparison[comparison['v_200m'].between(7, 13)]
    assert np.allclose(c['P_model'], c['P_cycle_W'], rtol=0.10)


def test_reel_out_force(comparison):
    c = comparison[comparison['v_200m'].between(7, 25)]
    assert np.allclose(c['F_model'], c['F_out_N'], rtol=0.15)


def test_reel_in_force(comparison):
    c = comparison[comparison['v_200m'].between(7, 25)]
    assert np.allclose(c['Fi_model'], c['F_in_N'], rtol=0.20)


def test_power_above_rated(comparison):
    c = comparison[comparison['v_200m'].between(14, 25)]
    assert np.allclose(c['P_model'], c['P_cycle_W'], rtol=0.25)
    assert np.all(c['P_model'] <= c['P_cycle_W'] * 1.02)
