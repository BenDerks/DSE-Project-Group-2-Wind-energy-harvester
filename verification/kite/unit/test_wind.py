"""
Unit tests of kite/wind: one function at a time, against hand calculations and limit cases.

U1 weibull_bin_probabilities   U2 mean_speed_at   U3 assign_classes
U4 wind_bins                   U5 class_elevations
"""

import numpy as np
import pandas as pd
import pytest

from kite import wind


# ---- U1 weibull_bin_probabilities ----------------------------------------------------------
def test_weibull_bins_sum_to_one():
    """Bins 0-35 m/s hold all probability of a Weibull with A = 7 m/s (tail e^-25)."""
    p = wind.weibull_bin_probabilities([7.0], [2.0])
    assert p.sum() == pytest.approx(1.0, abs=1e-9)


def test_weibull_first_bin_hand_calculation():
    """First bin 0-1 m/s: F(1) = 1 - exp(-(1/7)^2) = 0.0202."""
    p = wind.weibull_bin_probabilities([7.0], [2.0])
    assert p[0, 0] == pytest.approx(1 - np.exp(-(1 / 7) ** 2), rel=1e-12)


def test_weibull_k1_is_exponential():
    """k = 1 is the exponential distribution: P(2 <= v < 3) = e^(-2/5) - e^(-3/5) for A = 5."""
    p = wind.weibull_bin_probabilities([5.0], [1.0])
    assert p[0, 2] == pytest.approx(np.exp(-2 / 5) - np.exp(-3 / 5), rel=1e-12)


def test_weibull_many_points_at_once():
    """One row per point: the same result as one point at a time."""
    A, k = [5.0, 8.0, 11.0], [1.8, 2.2, 2.6]
    many = wind.weibull_bin_probabilities(A, k)
    assert many.shape == (3, len(wind.BIN_CENTRES))
    for i in range(3):
        assert np.allclose(many[i], wind.weibull_bin_probabilities([A[i]], [k[i]])[0])


# ---- U2 mean_speed_at ------------------------------------------------------------------------
@pytest.fixture(scope='module')
def points():
    return wind.load_data().head(50)


def test_mean_speed_at_data_height(points):
    """At a data height the data column itself comes back."""
    assert np.allclose(wind.mean_speed_at(points, 100), points['h100_mean_speed_m_s'])


def test_mean_speed_linear_between_heights(points):
    """150 m lies halfway between 100 and 200 m: the mean of the two columns."""
    hand = 0.5 * (points['h100_mean_speed_m_s'] + points['h200_mean_speed_m_s'])
    assert np.allclose(wind.mean_speed_at(points, 150), hand)


@pytest.mark.parametrize('z', [30.0, 450.0])
def test_mean_speed_outside_data_raises(points, z):
    """Outside 40-400 m there is no data: error, no extrapolation."""
    with pytest.raises(ValueError):
        wind.mean_speed_at(points, z)


# ---- U3 assign_classes -----------------------------------------------------------------------
def _uniform_points(speeds):
    """Hand-made points with the same mean speed at every data height."""
    return pd.DataFrame({f'h{h}_mean_speed_m_s': speeds for h in wind.HEIGHTS})


def test_class_edges_hand_cases():
    """Class i holds edges[i] <= v < edges[i+1]; an edge value goes to the upper class."""
    df = wind.assign_classes(_uniform_points([4.9, 5.0, 6.49, 6.5, 9.0, 13.0]))
    assert df['wind_class'].tolist() == [1, 2, 4, 5, 10, 10]


def test_every_point_one_class(wind_data):
    """Every point of the data set gets exactly one class (no gaps between the edges)."""
    df, _ = wind_data
    assert df['wind_class'].notna().all()
    assert df['wind_class'].between(1, len(wind.CLASS_NAMES)).all()


# ---- U4 wind_bins ----------------------------------------------------------------------------
def test_wind_bins_sum_to_one(wind_data):
    _, dist = wind_data
    _, pj = wind.wind_bins(dist, 4, 225.0)
    assert pj.sum() == pytest.approx(1.0, abs=1e-12)


def test_wind_bins_at_data_height_is_table_row(wind_data):
    """At 200 m (a data height) the bins are that row of the class table."""
    _, dist = wind_data
    _, pj = wind.wind_bins(dist, 4, 200.0)
    row = dist[4][wind.HEIGHTS.index(200)]
    assert np.allclose(pj, row / row.sum())


def test_wind_bins_linear_in_height(wind_data):
    """250 m: halfway between the 200 m and 300 m rows."""
    _, dist = wind_data
    _, pj = wind.wind_bins(dist, 4, 250.0)
    t = dist[4]
    hand = 0.5 * (t[wind.HEIGHTS.index(200)] + t[wind.HEIGHTS.index(300)])
    assert np.allclose(pj, hand / hand.sum())


def test_wind_bins_outside_data_raises(wind_data):
    _, dist = wind_data
    with pytest.raises(ValueError):
        wind.wind_bins(dist, 4, 450.0)


# ---- U5 class_elevations ---------------------------------------------------------------------
def test_class_elevation_mean_hand_case():
    """Unweighted mean per class; NaN elevations are left out."""
    df = pd.DataFrame(dict(wind_class=[1, 1, 1, 2], elevation_m=[100.0, 300.0, np.nan, 50.0],
                           population=[1.0, 1.0, 1.0, 1.0]))
    assert wind.class_elevations(df) == {1: pytest.approx(200.0), 2: pytest.approx(50.0)}


def test_class_elevation_population_weighted():
    df = pd.DataFrame(dict(wind_class=[1, 1], elevation_m=[100.0, 400.0], population=[3.0, 1.0]))
    assert wind.class_elevations(df, weight='population')[1] == pytest.approx(175.0)


def test_class_elevation_missing_column_is_sea_level():
    df = pd.DataFrame(dict(wind_class=[1, 2]))
    assert wind.class_elevations(df) == {1: 0.0, 2: 0.0}
