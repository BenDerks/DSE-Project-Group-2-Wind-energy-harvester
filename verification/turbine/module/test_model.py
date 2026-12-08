import numpy as np
import pandas as pd
import pytest
 
from turbine.model import run_model
 
H = 40
 
 
def synthetic_df(n=200, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        f"h{H}_mean_speed_m_s": rng.uniform(4, 8, n),
        f"h{H}_weibull_A_m_s": rng.uniform(5, 12, n),
        f"h{H}_weibull_k": rng.uniform(1.5, 3, n),
        f"h{H}_mean_air_density_kg_m3": rng.uniform(1.1, 1.25, n),
    })
 
 
def design(d=21.0):
    return {"hub_height": H, "rotor_diameter": d}
 
 
def run(d=21.0, **kw):
    return run_model(synthetic_df(), design(d), harvester_volume=20.0, **kw)
 
 
def test_power_scales_with_rotor_area():
    assert run(42.0)["mean_power"] / run(21.0)["mean_power"] == pytest.approx(4.0)
 
 
def test_power_linear_in_cp():
    assert run(cp=0.48)["mean_power"] / run(cp=0.24)["mean_power"] == pytest.approx(2.0)
 
 
def test_solar_adds_exactly_solar_power():
    r = run()
    assert r["mean_power_solar"] == pytest.approx(r["mean_power"] + r["solar_power"])
    assert np.allclose(r["power_solar"] - r["power"], r["solar_power"])
 
 
def test_percentages_in_range_and_solar_never_worse():
    r = run()
    assert 0 <= r["pct_target"] <= r["pct_target_solar"] <= 100
 
 
def test_extreme_rotors_give_0_and_100_percent():
    assert run(1.0, n_pallets=0)["pct_target"] == 0
    assert run(500.0)["pct_target"] == 100
 
 
def test_variability_with_and_without_solar():
    assert run(n_pallets=0)["variability_solar"] == pytest.approx(run(n_pallets=0)["variability"])
    r = run()
    assert r["variability_solar"] < r["variability"]
 
 
def test_downtime_within_one_year():
    assert 0 <= run()["downtime_hours"] <= 8760
 
 
def test_empty_reference_band_raises():
    with pytest.raises(ValueError):
        run(ref_speed=50.0)
 
 
def test_target_comparison_uses_greater_or_equal():
    r = run()
    target = float(np.sort(r["power"])[10])           # a value that occurs exactly once
    r2 = run(target_power=target)
    assert r2["pct_target"] == pytest.approx(np.sum(r["power"] >= target) / 200 * 100)
 