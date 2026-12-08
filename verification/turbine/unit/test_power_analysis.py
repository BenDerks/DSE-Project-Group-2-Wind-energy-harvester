
import pytest
import numpy as np
from scipy.special import gamma
from turbine.scripts.power_analysis import wind_power_density
from turbine.wind_energy import bin_probability, power_density_bins, downtime_hours


def test_wind_power_density():
    result = wind_power_density(
        rho=1.225,
        wind_speed=10,
        cp=0.45
    )

    assert result == pytest.approx(275.625)


def test_double_wind_speed():
    original = wind_power_density(1.225, 10, 0.4)
    doubled = wind_power_density(1.225, 20, 0.4)

    assert doubled == pytest.approx(8 * original)


def test_double_air_density():
    original = wind_power_density(1.225, 10, 0.4)
    doubled = wind_power_density(2.45, 10, 0.4)

    assert doubled == pytest.approx(2 * original)


def test_zero_wind_speed():
    result = wind_power_density(1.225, 0, 0.4)

    assert result == pytest.approx(0)


def test_array_wind_speeds():
    speeds = np.array([5, 10, 15])

    result = wind_power_density(1.225, speeds, 0.4)

    expected = 0.5 * 1.225 * speeds**3 * 0.4

    np.testing.assert_allclose(result, expected)

@pytest.mark.parametrize("A,k", [(8, 2.0), (10, 2.5)])
def test_mean_power_density_matches_closed_form(A, k):
    v = np.arange(0.05, 80, 0.1)                    # fine bins
    p = bin_probability(v, np.array([[A]]), np.array([[k]]), width=0.1)
    pw = power_density_bins(v, 1.225, 0.4, 0, np.inf)
    expected = 0.5 * 1.225 * 0.4 * A**3 * gamma(1 + 3 / k)
    assert np.sum(p * pw) == pytest.approx(expected, rel=1e-2)

def test_operating_and_downtime_are_complementary():
    v = np.arange(0.5, 60, 1.0)
    A, k = np.array([[8.0]]), np.array([[2.0]])
    p = bin_probability(v, A, k)
    down = downtime_hours(p, v, 3.5, 24.5) / 8760        # edge case on purpose
    up = np.sum(p * ((v > 3.5) & (v < 24.5)), axis=1)
    assert up + down == pytest.approx(np.sum(p, axis=1))

def test_zero_below_cut_in_and_above_cut_out():
    v = np.array([1.5, 2.5, 25.5, 30.5])
    assert np.all(power_density_bins(v, 1.225, 0.4, 3, 25) == 0)

def test_cp_cannot_exceed_betz():                    # add a check in the code too
    with pytest.raises(ValueError):
        power_density_bins(np.array([8.0]), 1.225, 0.7, 3, 25)