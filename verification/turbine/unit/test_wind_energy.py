import numpy as np
import pytest
from scipy.stats import weibull_min
 
from turbine.wind_energy import BETZ, bin_probability, power_density_bins, downtime_hours
 
V = np.arange(0.5, 35, 1.0)
 
 
@pytest.mark.parametrize("A,k", [(6, 1.5), (8, 2.0), (10, 2.5)])
def test_bin_probability_matches_scipy(A, k):
    edges = np.arange(0, 36, 1.0)
    ref = np.diff(weibull_min.cdf(edges, k, scale=A))
    p = bin_probability(V, np.array([[A]]), np.array([[k]]))
    np.testing.assert_allclose(p[0], ref[:len(V)], rtol=1e-9, atol=1e-12)
 
 
@pytest.mark.parametrize("A,k", [(0, 2.0), (-1, 2.0), (8, 0), (8, -2.0)])
def test_invalid_weibull_parameters_raise(A, k):
    with pytest.raises(ValueError):
        bin_probability(V, np.array([[A]]), np.array([[k]]))
 
 
def test_negative_speed_raises():
    with pytest.raises(ValueError):
        bin_probability(np.array([-1.0]), 8.0, 2.0)
 
 
def test_power_zero_outside_operating_range():
    p = power_density_bins(V, 1.225, 0.4, 3, 25)
    assert np.all(p[(V <= 3) | (V >= 25)] == 0)
    assert np.all(p[(V > 3) & (V < 25)] > 0)
 
 
@pytest.mark.parametrize("cp", [-0.1, 0.6, 1.0])
def test_invalid_cp_raises(cp):
    with pytest.raises(ValueError):
        power_density_bins(V, 1.225, cp, 3, 25)
 
 
def test_cp_equal_to_betz_allowed():
    assert np.all(power_density_bins(V, 1.225, BETZ, 3, 25) >= 0)
 
 
def test_cut_in_not_below_cut_out_raises():
    with pytest.raises(ValueError):
        power_density_bins(V, 1.225, 0.4, 25, 3)
 
 
def test_nonpositive_density_raises():
    with pytest.raises(ValueError):
        power_density_bins(V, 0.0, 0.4, 3, 25)
 
 
def test_cube_law_linear_cp_linear_density():
    v = np.array([6.5, 13.5])                        # inside operating range
    base = power_density_bins(v, 1.225, 0.3, 3, 25)
    assert base[1] / base[0] == pytest.approx((13.5 / 6.5) ** 3)
    np.testing.assert_allclose(power_density_bins(v, 1.225, 0.45, 3, 25), 1.5 * base)
    np.testing.assert_allclose(power_density_bins(v, 2.45, 0.3, 3, 25), 2 * base)
 
 
def test_bin_exactly_at_cut_in_is_downtime_not_power():
    v = np.array([3.5, 4.5])                          # cut_in = 3.5 falls on a bin centre
    p = np.array([[0.5, 0.5]])
    assert power_density_bins(v, 1.225, 0.4, 3.5, 25)[0] == 0
    assert downtime_hours(p, v, 3.5, 25)[0] == pytest.approx(0.5 * 8760)
