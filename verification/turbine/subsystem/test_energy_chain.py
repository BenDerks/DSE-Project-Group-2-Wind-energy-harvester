"""Weibull -> power -> energy chain checked against closed-form results."""
import numpy as np
import pytest
from scipy.special import gamma
 
from turbine.wind_energy import bin_probability, power_density_bins, downtime_hours
 
RHO, CP = 1.225, 0.45
FINE_V = np.arange(0.05, 80, 0.1)
 
 
def fine_p(A, k):
    return bin_probability(FINE_V, np.array([[A]]), np.array([[k]]), width=0.1)[0]
 
 
@pytest.mark.parametrize("A,k", [(6, 1.8), (8, 2.0), (10, 2.5), (12, 3.0)])
def test_mean_power_density_matches_closed_form(A, k):
    pw = power_density_bins(FINE_V, RHO, CP, 0, np.inf)
    exact = 0.5 * RHO * CP * A ** 3 * gamma(1 + 3 / k)
    assert np.sum(fine_p(A, k) * pw) == pytest.approx(exact, rel=1e-3)
 
 
@pytest.mark.parametrize("A,k", [(6, 1.8), (8, 2.0), (10, 2.5)])
def test_mean_and_cubed_speed_match_gamma_formulas(A, k):
    p = fine_p(A, k)
    assert np.sum(p * FINE_V) == pytest.approx(A * gamma(1 + 1 / k), rel=1e-3)
    assert np.sum(p * FINE_V ** 3) == pytest.approx(A ** 3 * gamma(1 + 3 / k), rel=1e-3)
 
 
def test_rayleigh_special_case_k2():
    A = 8.0
    assert np.sum(fine_p(A, 2.0) * FINE_V) == pytest.approx(A * np.sqrt(np.pi) / 2, rel=1e-3)
 
 
def test_uptime_plus_downtime_is_one_year():
    v = np.arange(0.5, 80, 1.0)
    p = bin_probability(v, np.array([[8.0]]), np.array([[2.0]]))
    up = 8760 * np.sum(p * ((v > 3.5) & (v < 24.5)), axis=1)
    down = downtime_hours(p, v, 3.5, 24.5)
    assert (up + down)[0] == pytest.approx(8760, rel=1e-3)
 
 
def test_downtime_decreases_when_cut_out_rises():
    v = np.arange(0.5, 80, 1.0)
    p = bin_probability(v, np.array([[10.0]]), np.array([[2.0]]))
    d = [downtime_hours(p, v, 3, co)[0] for co in (10, 15, 20, 25)]
    assert all(a > b for a, b in zip(d, d[1:]))
 