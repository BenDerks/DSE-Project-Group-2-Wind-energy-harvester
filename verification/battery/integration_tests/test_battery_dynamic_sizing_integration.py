
"""Integration tests for dynamic battery expansion and system properties."""

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[3]
EES_MODEL_PATH = PROJECT_ROOT / "EES-model"
if str(EES_MODEL_PATH) not in sys.path:
    sys.path.insert(0, str(EES_MODEL_PATH))

from analysis.battery_sizing import check_dynamic_sizing


@pytest.fixture
def battery_config():
    return {
        "module_capacity": 100.0,
        "min_soc": 0.15,
        "max_soc": 0.95,
        "discharge_efficiency": 0.938,
        "specific_energy": 0.1,
        "volumetric_energy_density": 100.0,
        "specific_heat_capacity": 900.0,
    }


def test_soh_reduction_triggers_module_expansion_and_updates_system_properties(
    battery_config,
):
    Results = check_dynamic_sizing(
        Current_module_count=2,
        Load_power=10.0,
        Autonomy_requirement=10.0,
        Battery_config=battery_config,
        SOH=0.60,
        Trigger_autonomy_fraction=1.0,
    )

    assert Results["Expansion_required"] is True
    assert Results["Additional_modules"] == 1
    assert Results["New_module_count"] == 3
    assert Results["New_installed_capacity"] == pytest.approx(300.0)
    assert Results["New_autonomy"] >= 10.0
    assert Results["Total_battery_mass"] == pytest.approx(3000.0)
    assert Results["Total_battery_volume"] == pytest.approx(3.0)
    assert Results["Total_thermal_capacity"] == pytest.approx(2_700_000.0)


def test_no_expansion_when_available_autonomy_exceeds_requirement(
    battery_config,
):
    Results = check_dynamic_sizing(
        Current_module_count=2,
        Load_power=10.0,
        Autonomy_requirement=10.0,
        Battery_config=battery_config,
        SOH=1.0,
        Trigger_autonomy_fraction=1.0,
    )

    assert Results["Expansion_required"] is False
    assert Results["Additional_modules"] == 0
    assert Results["New_module_count"] == 2
    assert Results["New_installed_capacity"] == pytest.approx(200.0)
    assert Results["New_autonomy"] > 10.0
