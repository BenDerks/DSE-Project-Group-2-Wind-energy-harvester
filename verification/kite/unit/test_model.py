"""
Unit tests of kite/model: one function at a time, against hand calculations and limit cases.

U6 geometry   U7 coeffs, tether_drag   U8 state   U9 solve
U10 cycle_force, loading_factor   U11 mean_power   U12 operating_point
"""

from math import cos, exp, pi, radians, sin, sqrt

import numpy as np
import pytest

from kite import model as km

P = km.P


# ---- U6 geometry (equations M1-M6) -----------------------------------------------------------
def test_geometry_hand_calculation():
    """150-300 m at 25 deg, 50 kN, site at 500 m above sea level."""
    g = km.geometry(150.0, 300.0, 50e3, P, z_site=500.0)
    b = radians(P['beta_o'])
    rmin, rmax = 150 / sin(b), 300 / sin(b)                   # M1: straight tether
    dt = sqrt(4 * 50e3 / (pi * P['sigma']))                   # M5: d = sqrt(4 F / (pi sigma))
    assert g['rmin'] == pytest.approx(rmin) and g['rmax'] == pytest.approx(rmax)
    assert g['dl'] == pytest.approx(rmax - rmin)
    assert g['zbar'] == pytest.approx(225.0)                  # M2: mean of 150 and 300 m
    assert g['rho'] == pytest.approx(P['rho0'] * exp(-(500 + 225) / P['H']))   # M3
    assert g['dt'] == pytest.approx(dt) and g['dt'] == pytest.approx(9.54e-3, abs=1e-5)
    assert g['mt'] == pytest.approx(pi / 4 * dt**2 * P['rho_t'] * 0.5 * (rmin + rmax))  # M6
    assert g['mt_tot'] == pytest.approx(pi / 4 * dt**2 * P['rho_t'] * rmax)


# ---- U7 coeffs, tether_drag (M9) -------------------------------------------------------------
def test_tether_drag_hand_calculation():
    """A quarter of the tether's drag area d r C_D,c acts at the kite, per m2 of kite."""
    from kite.model.geometry import tether_drag
    assert tether_drag(0.01, 500.0, 1.1, 100.0) == pytest.approx(0.25 * 0.01 * 500 * 1.1 / 100)


def test_coeffs_without_tether_is_kite_only():
    """No tether: reel-out L/D is the kite's own C_L/C_D = 4.5, reel-in C_L/C_D = 2."""
    (CLo, CDo), (CLi, CDi) = km.coeffs(100.0, 0.0, 500.0, P)
    assert CLo / CDo == pytest.approx(4.5) and CLi / CDi == pytest.approx(2.0)


def test_coeffs_tether_adds_drag_to_both_phases():
    (CLo, CDo), (CLi, CDi) = km.coeffs(100.0, 0.01, 500.0, P)
    extra = 0.25 * 0.01 * 500 * P['CDc'] / 100
    assert CDo == pytest.approx(P['CDko'] + extra) and CDi == pytest.approx(P['CDki'] + extra)


# ---- U8 state (force balance) ----------------------------------------------------------------
@pytest.mark.parametrize('v', [6.0, 10.0, 15.0])
@pytest.mark.parametrize('f', [0.05, 0.2, 0.4, 0.6])
def test_state_massless_reel_out_force(v, f):
    """
    Without mass, azimuth 0 and course 90 deg the reel-out force is the classic crosswind law
    F = q S C_R (1 + E^2) (cos(beta) - f)^2 (Luchsinger 2013; van der Vlugt 2019, Eq. 26).
    """
    S, rho, beta = 19.75, 1.2, P['beta_o']
    s = km.state(v, f, S, 0.0, 0.0, P['CLo'], P['CDko'], radians(90 - beta), 0.0, radians(90),
                 rho, P)
    E2 = (P['CLo'] / P['CDko'])**2
    F = 0.5 * rho * v**2 * S * P['CLo'] * sqrt(1 + 1 / E2) * (1 + E2) * (cos(radians(beta)) - f)**2
    assert s['Ftg'] == pytest.approx(F, rel=1e-5)


@pytest.mark.parametrize('v', [6.0, 10.0, 15.0])
@pytest.mark.parametrize('f', [-0.8, -0.5, -0.2])
def test_state_massless_reel_in_force(v, f):
    """
    Massless reel-in flying straight towards the ground station at its steady elevation:
    F = q S C_R (sqrt(1 + E^2 (1 - f^2)) - f)^2 / (1 + E^2) (Luchsinger 2013).
    """
    S, rho = 19.75, 1.2
    E2 = (P['CLi'] / P['CDki'])**2
    beta = np.arccos((np.sqrt(1 + E2 * (1 - f**2)) + f * E2) / (1 + E2))
    s = km.state(v, f, S, 0.0, 0.0, P['CLi'], P['CDki'], np.pi / 2 - beta, 0.0, np.pi, rho, P)
    CR = np.hypot(P['CLi'], P['CDki'])
    F = 0.5 * rho * v**2 * S * CR * (np.sqrt(1 + E2 * (1 - f**2)) - f)**2 / (1 + E2)
    assert s['Ftg'] == pytest.approx(F, rel=1e-5)


def test_state_too_little_wind_no_flight():
    """A 200 kg kite cannot fly in 1 m/s wind: no steady state (None)."""
    s = km.state(1.0, 0.1, 150.0, 200.0, 30.0, P['CLo'], P['CDko'], radians(65), radians(13),
                 radians(100), 1.2, P)
    assert s is None


def test_state_weight_lowers_reel_out_force():
    """Gravity pulls against the tether when flying sideways: a heavier kite pulls less."""
    args = (10.0, 0.3, 50.0)
    rest = (P['CLo'], P['CDko'], radians(65), radians(13), radians(100), 1.2, P)
    light = km.state(*args, 0.0, 0.0, *rest)
    heavy = km.state(*args, 100.0, 0.0, *rest)
    assert heavy['Ftg'] < light['Ftg']


# ---- U9 solve ------------------------------------------------------------------------------
def test_solve_square_root_of_two():
    assert km.solve(lambda x: x**2 - 2, 0.0, 2.0, xtol=1e-12) == pytest.approx(sqrt(2), abs=1e-10)


def test_solve_root_at_bracket_end():
    assert km.solve(lambda x: x - 1.0, 1.0, 3.0, xtol=1e-9) == 1.0


def test_solve_no_sign_change_raises():
    with pytest.raises(ValueError):
        km.solve(lambda x: x**2 + 1, -1.0, 1.0, xtol=1e-9)


# ---- U10 cycle_force, loading_factor -------------------------------------------------------
def test_cycle_force_time_weighted():
    c = dict(Fo=1000.0, to=100.0, Fi_mean=300.0, ti=50.0, Fx_mean=500.0, tx=10.0)
    assert km.cycle_force(c) == pytest.approx((1000 * 100 + 300 * 50 + 500 * 10) / 160)


def test_loading_factor_hand_case():
    """LF = sum p F_mean / F_max; bins where the kite does not fly count as 0."""
    curve = [None, dict(F_mean=20e3), dict(F_mean=40e3), 'cutout']
    pj = [0.1, 0.5, 0.3, 0.1]
    assert km.loading_factor(curve, pj, 50e3) == pytest.approx((0.5 * 20e3 + 0.3 * 40e3) / 50e3)


# ---- U11 mean_power --------------------------------------------------------------------------
def test_mean_power_is_probability_weighted_curve(geo):
    """P_mean = sum p_j P_c(v_j) of its own power curve; a skipped bin counts as 0."""
    vs = np.array([3.0, 8.0, 12.0])
    pj = np.array([1e-6, 0.6, 0.4])
    P_mean, curve = km.mean_power(150.0, geo, 50e3, vs, pj, P, p_skip=1e-4)
    assert curve[0] == 'skipped'
    Pc = [c['Pc'] if isinstance(c, dict) else 0.0 for c in curve]
    assert P_mean == pytest.approx(float(np.dot(pj, Pc)))


# ---- U12 operating_point ---------------------------------------------------------------------
@pytest.mark.parametrize('v', [6.0, 9.0, 12.0, 16.0, 20.0, 24.0])
def test_operating_point_within_limits(geo, v):
    """Force within F_max, reeling speed within 1-10 m/s, reel-in force at least Fi_min."""
    op = km.operating_point(v, 150.0, geo, 50e3, P)
    assert isinstance(op, dict)
    assert op['Fo'] <= 50e3 * (1 + 1e-6)
    assert P['vmin'] - 1e-9 <= op['vo'] <= P['vmax'] + 1e-9
    assert op['Fi'] >= P['Fi_min']
    assert op['Pc'] > 0


def test_operating_point_cut_out(geo):
    assert km.operating_point(P['v_cutout'] + 1.0, 150.0, geo, 50e3, P) == 'cutout'


def test_operating_point_below_cut_in(geo):
    assert km.operating_point(2.0, 150.0, geo, 50e3, P) is None


def test_operating_point_takes_best_elevation():
    """
    Above the force limit the elevation with the most cycle power is chosen, also when the
    power against elevation dips first. 25 m2 kite, 5 kN, 20 kW generator, 16.5 m/s: 7.0 kW at
    25 deg, 5.4 kW at 31 deg, 8.6 kW at 52 deg (the search used to stop at 25 deg).
    """
    p = dict(P, P_gen_max=20e3, w=22.8 / 19.75)
    g = km.geometry(200 * sin(radians(25)), 385 * sin(radians(25)), 5000.0, p)
    chosen = km.operating_point(16.5, 19.75, g, 5000.0, p)
    each = [km.operating_point(16.5, 19.75, g, 5000.0, dict(p, beta_o=float(b), optimise_elevation=False))
            for b in np.arange(P['beta_o'], P['beta_max'] + 0.01, 3.0)]
    best = max(c['Pc'] for c in each if isinstance(c, dict))
    assert chosen['Pc'] == pytest.approx(best, rel=1e-9)
    assert chosen['beta'] > P['beta_o']


def test_reel_in_force_grid_wide_enough():
    """
    The best reel-in force must lie inside the trial grid, not at its top: TU Delft V3.25 kite
    (AWESPA set-up, F_max 8.2 kN) at 25 m/s needs about 0.45 F_max. With the old grid (top
    0.3 F_max) the reel-in slowed to the minimum reeling speed and the power fell to a third.
    """
    from math import pi
    from kite.model.numerics import NUM
    p = dict(P, CLo=0.63, CDko=0.14, CLi=0.4, CDki=0.12, rho_t=724.0, beta_o=30.0, phi_o=11.5,
             chi_o=93.0, Fi_min=750.0, vmax=10.0, P_gen_max=40e3, w=19.0 / 19.75)
    g = km.geometry(160 * sin(radians(30)), 475 * sin(radians(30)), 8200.0, p)
    g.update(dt=0.006, mt=pi / 4 * 0.006**2 * 724 * g['rbar'])
    op = km.operating_point(24.75, 19.75, g, 8200.0, p)
    assert op['Fi'] < max(NUM['fi_ratios']) * 8200.0
    assert op['ti'] < 0.5 * g['dl'] / P['vmin']          # reels in well above the minimum speed


def test_reel_in_force_refined_between_trial_forces():
    """
    The reel-in force is refined between the trial forces (NUM['fi_refine']): never less cycle
    power than the grid alone, and a force between the grid values when that is better
    (TU Delft V3.25 kite, AWESPA set-up, 14.85 m/s: the grid alone gives 0.3 F_max).
    """
    from math import pi
    from kite.model.numerics import NUM
    p = dict(P, CLo=0.63, CDko=0.14, CLi=0.4, CDki=0.12, rho_t=724.0, beta_o=30.0, phi_o=11.5,
             chi_o=93.0, Fi_min=750.0, vmax=10.0, P_gen_max=40e3, w=19.0 / 19.75)
    g = km.geometry(160 * sin(radians(30)), 475 * sin(radians(30)), 8200.0, p)
    g.update(dt=0.006, mt=pi / 4 * 0.006**2 * 724 * g['rbar'])
    refined = km.operating_point(14.85, 19.75, g, 8200.0, p)
    saved = NUM['fi_refine']
    try:
        NUM['fi_refine'] = 0
        grid = km.operating_point(14.85, 19.75, g, 8200.0, p)
    finally:
        NUM['fi_refine'] = saved
    trial = {max(r * 8200.0, p['Fi_min']) for r in NUM['fi_ratios']}
    assert refined['Pc'] >= grid['Pc']
    assert grid['Fi'] in trial
    assert min(abs(refined['Fi'] - f) for f in trial) > 1.0
