
import numpy as np
import pytest
from scipy.special import gamma
from scipy.stats import weibull_min
from turbine.scripts.power_analysis import calculate_weibull_probability


# 1. Probabilities must never be negative
def test_probability_is_nonnegative():
    v = np.arange(0.5, 35, 1)
    A = np.array([[8.0]])
    k = np.array([[2.0]])

    probability = calculate_weibull_probability(v, A, k)

    assert np.all(probability >= 0)


# 2. Probability distribution should sum approximately to one
def test_probability_sum_is_close_to_one():
    v = np.arange(0.5, 35, 1)
    A = np.array([[8.0]])
    k = np.array([[2.0]])

    probability = calculate_weibull_probability(v, A, k)

    assert np.sum(probability) == pytest.approx(1.0, abs=0.001)


# 3. Multiple locations should produce the correct array shape
def test_probability_has_correct_shape():
    v = np.arange(0.5, 35, 1)
    A = np.array([[8.0], [10.0]])
    k = np.array([[2.0], [2.5]])

    probability = calculate_weibull_probability(v, A, k)

    assert probability.shape == (2, len(v))


# 4. Every probability should be at most one
def test_probability_does_not_exceed_one():
    v = np.arange(0.5, 35, 1)
    A = np.array([[8.0]])
    k = np.array([[2.0]])

    probability = calculate_weibull_probability(v, A, k)

    assert np.all(probability <= 1)


# 5. Changing the scale parameter should change the distribution
def test_different_scale_parameters_give_different_distributions():
    v = np.arange(0.5, 35, 1)
    k = np.array([[2.0]])

    probability_1 = calculate_weibull_probability(
        v, np.array([[8.0]]), k
    )
    probability_2 = calculate_weibull_probability(
        v, np.array([[12.0]]), k
    )

    assert not np.allclose(probability_1, probability_2)


# 6. Changing the shape parameter should change the distribution
def test_different_shape_parameters_give_different_distributions():
    v = np.arange(0.5, 35, 1)
    A = np.array([[8.0]])

    probability_1 = calculate_weibull_probability(
        v, A, np.array([[2.0]])
    )
    probability_2 = calculate_weibull_probability(
        v, A, np.array([[3.0]])
    )

    assert not np.allclose(probability_1, probability_2)


# 7. Probability should be highest around the distribution's peak
def test_probability_has_a_peak():
    v = np.arange(0.5, 35, 1)
    A = np.array([[8.0]])
    k = np.array([[2.0]])

    probability = calculate_weibull_probability(v, A, k)

    peak_index = np.argmax(probability)

    assert probability[0, peak_index] == np.max(probability)
    assert 0 < peak_index < len(v) - 1



@pytest.mark.parametrize("A,k", [(6, 1.5), (8, 2.0), (10, 2.5)])
def test_matches_scipy_cdf_difference(A, k):
    edges = np.arange(0, 36, 1.0)
    v = 0.5 * (edges[:-1] + edges[1:])
    ref = np.diff(weibull_min.cdf(edges, k, scale=A))
    p = calculate_weibull_probability(v, np.array([[A]]), np.array([[k]]))
    np.testing.assert_allclose(p[0], ref, rtol=1e-2, atol=1e-5)

@pytest.mark.parametrize("A,k", [(8, 2.0), (10, 2.5)])
def test_mean_speed(A, k):
    v = np.arange(0.5, 60, 1.0)
    p = calculate_weibull_probability(v, np.array([[A]]), np.array([[k]]))[0]
    assert np.sum(p * v) == pytest.approx(A * gamma(1 + 1 / k), rel=1e-2)
