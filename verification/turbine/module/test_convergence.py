import numpy as np
import pytest
from scipy.special import gamma
 
from turbine.wind_energy import bin_probability, power_density_bins
 
A, K, RHO, CP = 8.0, 2.0, 1.225, 0.4
EXACT = 0.5 * RHO * CP * A ** 3 * gamma(1 + 3 / K)
 
 
def rel_error(width):
    v = np.arange(width / 2, 80, width)
    p = bin_probability(v, np.array([[A]]), np.array([[K]]), width=width)[0]
    return abs(np.sum(p * power_density_bins(v, RHO, CP, 0, np.inf)) - EXACT) / EXACT
 
 
def test_error_decreases_with_bin_width():
    errors = [rel_error(w) for w in (4, 2, 1, 0.5, 0.25, 0.1)]
    assert all(a > b for a, b in zip(errors, errors[1:]))
 
 
def test_one_ms_bins_are_fine_enough():
    assert rel_error(1.0) < 0.02          # bin width used in the model
    assert rel_error(0.1) < 1e-3
 