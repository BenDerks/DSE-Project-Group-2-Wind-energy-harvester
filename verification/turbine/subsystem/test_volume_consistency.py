"""The solar pallet count must drive power AND volume (original script used 4 vs 2)."""
import numpy as np
import pandas as pd
import pytest
 
from turbine.model import run_model
 
H = 40
 
 
def run(d=21.0, **kw):
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        f"h{H}_mean_speed_m_s": rng.uniform(4, 8, 200),
        f"h{H}_weibull_A_m_s": rng.uniform(5, 12, 200),
        f"h{H}_weibull_k": rng.uniform(1.5, 3, 200),
        f"h{H}_mean_air_density_kg_m3": rng.uniform(1.1, 1.25, 200),
    })
    kw.setdefault("harvester_volume", 20.0)
    return run_model(df, {"hub_height": H, "rotor_diameter": d}, **kw)
 
 
def test_solar_volume_follows_pallet_count():
    assert run(n_pallets=4)["solar_volume"] == pytest.approx(4 * 2.51)
    assert run(n_pallets=2)["solar_volume"] == pytest.approx(2 * 2.51)
 
 
def test_solar_power_and_volume_change_together():
    a, b = run(n_pallets=2), run(n_pallets=4)
    assert b["solar_power"] / a["solar_power"] == pytest.approx(2.0)
    assert b["solar_volume"] / a["solar_volume"] == pytest.approx(2.0)
 
 
def test_solar_power_value_and_fraction():
    r = run(n_pallets=4)
    assert r["solar_power"] == pytest.approx(4 * 36 * 0.44 * 0.15)       # 9.504 kW
    assert r["solar_fraction"] == pytest.approx(9.504 / 30)
    assert r["solar_fraction_ok"]                                         # 0.317 <= 0.33
    assert not run(n_pallets=5)["solar_fraction_ok"]                      # 0.396 > 0.33
 
 
def test_container_limit_includes_margin():
    assert run()["container_limit"] == pytest.approx(67.7 * 0.85)
 
 
def test_volume_check_boundaries():
    limit = 67.7 * 0.85
    fits = run(n_pallets=0, harvester_volume=limit - 16.6 - 0.01)
    full = run(n_pallets=0, harvester_volume=limit - 16.6)
    assert fits["volume_ok"] and not full["volume_ok"]
 
 
def test_total_volume_is_sum_of_parts_and_not_below_turbine_volume():
    r = run()
    assert r["total_volume"] == pytest.approx(r["turbine_volume"] + r["solar_volume"])
    assert r["total_volume"] >= r["turbine_volume"]
 