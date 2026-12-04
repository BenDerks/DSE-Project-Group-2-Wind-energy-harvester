import numpy as np
import pandas as pd
import pytest

from windres import events, weibull


def test_weibull_mle_recovers_parameters():
    rng = np.random.default_rng(1)
    v = 8.0 * rng.weibull(2.2, 50_000)
    fit = weibull.fit_weibull_mle(v)
    assert fit["fit_ok"]
    assert fit["weibull_A"] == pytest.approx(8.0, rel=0.01)
    assert fit["weibull_k"] == pytest.approx(2.2, rel=0.02)


def test_calms_excluded_and_reported():
    rng = np.random.default_rng(2)
    v = np.concatenate([7.0 * rng.weibull(2.0, 9_000), np.zeros(1_000)])
    fit = weibull.fit_weibull_mle(v, calm_threshold=0.0)
    assert fit["calm_fraction"] == pytest.approx(0.1)
    assert fit["weibull_k"] == pytest.approx(2.0, rel=0.05)


def test_missing_values_ignored():
    rng = np.random.default_rng(3)
    v = 7.0 * rng.weibull(2.0, 5_000)
    v[::10] = np.nan
    assert weibull.fit_weibull_mle(v)["fit_ok"]


def test_insufficient_samples():
    fit = weibull.fit_weibull_mle(np.array([1.0, 2.0, 3.0]))
    assert not fit["fit_ok"] and np.isnan(fit["weibull_A"])


def test_weibull_moments():
    assert weibull.weibull_mean(1.0, 1.0) == pytest.approx(1.0)  # exponential
    assert weibull.weibull_mean_cube(1.0, 1.0) == pytest.approx(6.0)  # Gamma(4)


def hourly(n, start="2020-01-01"):
    return pd.date_range(start, periods=n, freq="1h").to_numpy()


def test_low_wind_events_basic_and_censoring():
    v = np.array([5, 2, 2, 5, 2, 2, 2, 5, 5, 2], float)
    ev = events.low_wind_events(hourly(10), v, 3.0)
    assert ev["duration_h"].tolist() == [2.0, 3.0, 1.0]
    assert ev["censored_end"].tolist() == [False, False, True]
    assert ev.iloc[-1]["cause_end"] == "record_end"


def test_threshold_is_strict():
    ev = events.low_wind_events(hourly(4), np.array([3.0, 3.0, 2.9, 3.0]), 3.0)
    assert ev["duration_h"].tolist() == [1.0]


def test_missing_value_splits_event_and_censors():
    v = np.array([5, 2, 2, np.nan, 2, 2, 5], float)
    ev = events.low_wind_events(hourly(7), v, 3.0)
    assert ev["duration_h"].tolist() == [2.0, 2.0]
    assert ev.iloc[0]["censored_end"] and ev.iloc[0]["cause_end"] == "gap"
    assert ev.iloc[1]["censored_start"] and ev.iloc[1]["cause_start"] == "gap"


def test_missing_timestamps_split_event():
    t = np.concatenate([hourly(3), hourly(3, "2020-01-02")])
    ev = events.low_wind_events(t, np.full(6, 1.0), 3.0)
    assert ev["duration_h"].tolist() == [3.0, 3.0]


def test_summary_distinguishes_censored_maximum():
    v = np.array([2, 2, 2, 2, 5, 2, 5], float)  # longest event touches the record start
    s = events.summarise_events(events.low_wind_events(hourly(7), v, 3.0), v, 3.0)
    assert s["max_low_event_h"] == 4.0 and s["max_low_event_is_censored"]
    assert s["max_low_event_uncensored_h"] == 1.0
    assert s["frac_below_threshold"] == pytest.approx(5 / 7)


def test_rolling_worst_finds_calm_window():
    n = 24 * 400
    t = pd.date_range("2020-01-01", periods=n, freq="1h")
    v = np.full(n, 8.0)
    calm = (t >= "2020-06-01") & (t < "2020-11-30")
    v[calm] = 3.0
    r = events.rolling_worst(t, v, 0.5 * v**3, 4.0, 182)
    assert r["worst_window_mean_speed_m_s"] == pytest.approx(3.0, abs=0.05)
    assert r["worst_window_frac_below"] == pytest.approx(1.0, abs=0.01)
