"""Height conversion, air density, Weibull fit and low-wind events (windres.stats)."""
import numpy as np
import pandas as pd
import pytest

from windres import stats
from windres.config import DensityConfig, ShearConfig
from windres.stats import convert_to_height


def raw_frame(v10, v100, n=None, **extra):
    v10, v100 = np.atleast_1d(np.asarray(v10, float)), np.atleast_1d(np.asarray(v100, float))
    df = pd.DataFrame({"time": pd.date_range("2020-01-01", periods=len(v10), freq="1h"),
                       "u10": v10, "v10": np.zeros_like(v10), "u100": np.zeros_like(v100), "v100": v100})
    for k, v in extra.items():
        df[k] = v
    return df


def test_wind_speed_from_components():
    assert stats.wind_speed(3.0, -4.0) == pytest.approx(5.0)


def test_mean_power_density_is_not_cube_of_mean():
    v = np.array([0.0, 10.0])
    rho = np.ones(2)
    mean_pd = stats.power_density(rho, v).mean()
    assert mean_pd == pytest.approx(250.0)  # mean(0.5*rho*V^3)
    assert 0.5 * v.mean() ** 3 == pytest.approx(62.5)  # the WRONG quantity differs by 4x


def test_standard_density_dry_air():
    rho = stats.air_density_surface(101325.0, 288.15)
    assert float(rho) == pytest.approx(1.225, rel=2e-3)


def test_moist_air_lighter_than_dry():
    dry = stats.air_density_surface(101325.0, 300.0)
    moist = stats.air_density_surface(101325.0, 300.0, 298.0)
    assert float(moist) < float(dry)


def test_density_decreases_with_height():
    r = stats.density_ratio_with_height(288.15, 500.0)
    assert 0.94 < float(r) < 0.96  # ~ -5 % over 500 m in a standard atmosphere


def test_direct_levels_are_exact():
    df = raw_frame([4.0, 6.0], [7.0, 9.0])
    s, d = ShearConfig(), DensityConfig(method="constant")
    assert np.allclose(convert_to_height(df, 10, s, d).speed, [4.0, 6.0])
    r100 = convert_to_height(df, 100, s, d)
    assert np.allclose(r100.speed, [7.0, 9.0])
    assert r100.info["height_method"] == "direct" and not r100.info["extrapolated"]


def test_log_interpolation_between_levels():
    df = raw_frame([5.0], [8.0])
    r = convert_to_height(df, 50, ShearConfig(), DensityConfig(method="constant"))
    assert 5.0 < r.speed[0] < 8.0
    expected = 5.0 + (8.0 - 5.0) * np.log(50 / 10) / np.log(10)
    assert r.speed[0] == pytest.approx(expected)
    assert r.info["height_method"] == "log_interp"


def test_power_law_extrapolation_hourly_alpha():
    v100 = 5.0 * 10**0.2  # alpha = 0.2 exactly
    df = raw_frame([5.0] * 3, [v100] * 3)
    r = convert_to_height(df, 200, ShearConfig(method="power_law_hourly"), DensityConfig(method="constant"))
    assert np.allclose(r.speed, v100 * 2**0.2)
    assert r.info["extrapolated"] and r.info["alpha_median"] == pytest.approx(0.2)


def test_alpha_fallback_is_flagged_not_clipped():
    # first hour: V10 below v_min -> alpha undefined -> uses point median from other hours
    v10 = np.array([0.5, 5.0, 5.0, 5.0])
    v100 = np.array([3.0, 5.0 * 10**0.2, 5.0 * 10**0.2, 5.0 * 10**0.2])
    r = convert_to_height(raw_frame(v10, v100), 400, ShearConfig(), DensityConfig(method="constant"))
    assert r.info["frac_hours_alpha_fallback"] == pytest.approx(0.25)
    assert r.speed[0] == pytest.approx(3.0 * 4**0.2)


def test_height_limits():
    df = raw_frame([5.0], [7.0])
    for h in (5, 501):
        with pytest.raises(ValueError):
            convert_to_height(df, h, ShearConfig(), DensityConfig())


def test_constant_density_flagged_when_thermo_missing():
    r = convert_to_height(raw_frame([5.0], [7.0]), 100, ShearConfig(), DensityConfig())
    assert r.info["density_method"] == "constant_assumed"


def test_raw_frame_not_modified():
    df = raw_frame([5.0, 6.0], [7.0, 8.0])
    before = df.copy()
    convert_to_height(df, 300, ShearConfig(), DensityConfig())
    pd.testing.assert_frame_equal(df, before)


def test_dry_density_ignores_dewpoint():
    t = pd.date_range("2024-01-01", periods=48, freq="1h")
    raw = pd.DataFrame({"time": t, "u10": 4.0, "v10": 0.0, "u100": 6.0, "v100": 0.0, "t2m": 300.0, "d2m": 295.0, "sp": 100000.0})
    sh = ShearConfig()
    moist = convert_to_height(raw, 100, sh, DensityConfig(method="era5_moist_hydrostatic"))
    dry = convert_to_height(raw, 100, sh, DensityConfig(method="era5_dry_hydrostatic"))
    dry_nod = convert_to_height(raw.drop(columns="d2m"), 100, sh, DensityConfig(method="era5_moist_hydrostatic"))
    assert dry.info["density_method"] == "era5_dry_hydrostatic"
    np.testing.assert_allclose(dry.rho, dry_nod.rho)
    assert (moist.rho < dry.rho).all()  # humid air is lighter
    assert np.allclose(dry.rho, 100000.0 / (stats.R_D * 300.0) * stats.density_ratio_with_height(300.0, 100.0))


def test_weibull_mle_recovers_parameters():
    rng = np.random.default_rng(1)
    v = 8.0 * rng.weibull(2.2, 50_000)
    fit = stats.fit_weibull_mle(v)
    assert fit["fit_ok"]
    assert fit["weibull_A"] == pytest.approx(8.0, rel=0.01)
    assert fit["weibull_k"] == pytest.approx(2.2, rel=0.02)


def test_calms_excluded_and_reported():
    rng = np.random.default_rng(2)
    v = np.concatenate([7.0 * rng.weibull(2.0, 9_000), np.zeros(1_000)])
    fit = stats.fit_weibull_mle(v, calm_threshold=0.0)
    assert fit["calm_fraction"] == pytest.approx(0.1)
    assert fit["weibull_k"] == pytest.approx(2.0, rel=0.05)


def test_missing_values_ignored():
    rng = np.random.default_rng(3)
    v = 7.0 * rng.weibull(2.0, 5_000)
    v[::10] = np.nan
    assert stats.fit_weibull_mle(v)["fit_ok"]


def test_insufficient_samples():
    fit = stats.fit_weibull_mle(np.array([1.0, 2.0, 3.0]))
    assert not fit["fit_ok"] and np.isnan(fit["weibull_A"])


def test_weibull_moments():
    assert stats.weibull_mean(1.0, 1.0) == pytest.approx(1.0)  # exponential
    assert stats.weibull_mean_cube(1.0, 1.0) == pytest.approx(6.0)  # Gamma(4)


def hourly(n, start="2020-01-01"):
    return pd.date_range(start, periods=n, freq="1h").to_numpy()


def test_low_wind_events_basic_and_censoring():
    v = np.array([5, 2, 2, 5, 2, 2, 2, 5, 5, 2], float)
    ev = stats.low_wind_events(hourly(10), v, 3.0)
    assert ev["duration_h"].tolist() == [2.0, 3.0, 1.0]
    assert ev["censored_end"].tolist() == [False, False, True]
    assert ev.iloc[-1]["cause_end"] == "record_end"


def test_threshold_is_strict():
    ev = stats.low_wind_events(hourly(4), np.array([3.0, 3.0, 2.9, 3.0]), 3.0)
    assert ev["duration_h"].tolist() == [1.0]


def test_missing_value_splits_event_and_censors():
    v = np.array([5, 2, 2, np.nan, 2, 2, 5], float)
    ev = stats.low_wind_events(hourly(7), v, 3.0)
    assert ev["duration_h"].tolist() == [2.0, 2.0]
    assert ev.iloc[0]["censored_end"] and ev.iloc[0]["cause_end"] == "gap"
    assert ev.iloc[1]["censored_start"] and ev.iloc[1]["cause_start"] == "gap"


def test_missing_timestamps_split_event():
    t = np.concatenate([hourly(3), hourly(3, "2020-01-02")])
    ev = stats.low_wind_events(t, np.full(6, 1.0), 3.0)
    assert ev["duration_h"].tolist() == [3.0, 3.0]


def test_summary_distinguishes_censored_maximum():
    v = np.array([2, 2, 2, 2, 5, 2, 5], float)  # longest event touches the record start
    s = stats.summarise_events(stats.low_wind_events(hourly(7), v, 3.0), v, 3.0)
    assert s["max_low_event_h"] == 4.0 and s["max_low_event_is_censored"]
    assert s["max_low_event_uncensored_h"] == 1.0
    assert s["frac_below_threshold"] == pytest.approx(5 / 7)


def test_rolling_worst_finds_calm_window():
    n = 24 * 400
    t = pd.date_range("2020-01-01", periods=n, freq="1h")
    v = np.full(n, 8.0)
    calm = (t >= "2020-06-01") & (t < "2020-11-30")
    v[calm] = 3.0
    r = stats.rolling_worst(t, v, 0.5 * v**3, 4.0, 182)
    assert r["worst_window_mean_speed_m_s"] == pytest.approx(3.0, abs=0.05)
    assert r["worst_window_frac_below"] == pytest.approx(1.0, abs=0.01)
