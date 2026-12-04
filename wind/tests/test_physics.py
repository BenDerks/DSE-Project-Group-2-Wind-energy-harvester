import numpy as np
import pandas as pd
import pytest

from windres import physics
from windres.physics import DensityConfig, ShearConfig, convert_to_height


def raw_frame(v10, v100, n=None, **extra):
    v10, v100 = np.atleast_1d(np.asarray(v10, float)), np.atleast_1d(np.asarray(v100, float))
    df = pd.DataFrame({"time": pd.date_range("2020-01-01", periods=len(v10), freq="1h"),
                       "u10": v10, "v10": np.zeros_like(v10), "u100": np.zeros_like(v100), "v100": v100})
    for k, v in extra.items():
        df[k] = v
    return df


def test_wind_speed_from_components():
    assert physics.wind_speed(3.0, -4.0) == pytest.approx(5.0)


def test_mean_power_density_is_not_cube_of_mean():
    v = np.array([0.0, 10.0])
    rho = np.ones(2)
    mean_pd = physics.power_density(rho, v).mean()
    assert mean_pd == pytest.approx(250.0)  # mean(0.5*rho*V^3)
    assert 0.5 * v.mean() ** 3 == pytest.approx(62.5)  # the WRONG quantity differs by 4x


def test_standard_density_dry_air():
    rho = physics.air_density_surface(101325.0, 288.15)
    assert float(rho) == pytest.approx(1.225, rel=2e-3)


def test_moist_air_lighter_than_dry():
    dry = physics.air_density_surface(101325.0, 300.0)
    moist = physics.air_density_surface(101325.0, 300.0, 298.0)
    assert float(moist) < float(dry)


def test_density_decreases_with_height():
    r = physics.density_ratio_with_height(288.15, 500.0)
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
