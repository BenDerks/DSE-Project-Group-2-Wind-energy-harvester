"""Unit tests for the battery discharging behaviour.

Place this file in:
    verification/battery/unit_tests/test_battery_discharging.py

Run from the project root:
    python -m pytest verification/battery/unit_tests/test_battery_discharging.py -v

The tests exercise the existing update_battery() function. They do not modify
battery/models/battery.py.
"""

import sys
from pathlib import Path

import pytest

# Find the project root by locating the battery directory above this file.
# This avoids relying on a fixed number of parent directories.
PROJECT_ROOT = next(
    (parent for parent in Path(__file__).resolve().parents
     if (parent / "battery" / "main.py").is_file()),
    None,
)
if PROJECT_ROOT is None:
    raise RuntimeError("Could not find the project root containing battery/")

EES_MODEL_PATH = PROJECT_ROOT / "battery"

if str(EES_MODEL_PATH) not in sys.path:
    sys.path.insert(0, str(EES_MODEL_PATH))

from models.battery import update_battery


@pytest.fixture
def battery_config():
    """Controlled reference configuration; power in kW, energy in kWh."""
    return {
        "capacity": 1000.0,
        "max_charge_power": 200.0,
        "max_discharge_power": 30.0,
        "min_soc": 0.15,
        "max_soc": 0.95,
        "charge_efficiency": 0.938,
        "discharge_efficiency": 0.938,
    }


def test_normal_battery_discharging(battery_config):
    """Verify discharge at the requested load when no limit is active."""
    result = update_battery(
        Excess_power=0.0,
        Unmet_load=20.0,
        Battery_energy=500.0,
        Battery_throughput=0.0,
        Time_step_hours=1.0,
        Battery_config=battery_config,
    )

    expected_energy = 500.0 - (20.0 / 0.938)

    assert result["Battery_discharge_power"] == pytest.approx(20.0)
    assert result["Battery_charge_power"] == pytest.approx(0.0)
    assert result["Battery_energy"] == pytest.approx(expected_energy)
    assert result["Battery_SOC"] == pytest.approx(expected_energy / 1000.0)
    assert result["Battery_throughput"] == pytest.approx(20.0)


def test_maximum_discharge_power_limit(battery_config):
    """Verify discharge is capped at the configured 30 kW limit."""
    result = update_battery(
        Excess_power=0.0,
        Unmet_load=50.0,
        Battery_energy=500.0,
        Battery_throughput=0.0,
        Time_step_hours=1.0,
        Battery_config=battery_config,
    )

    expected_energy = 500.0 - (30.0 / 0.938)

    assert result["Battery_discharge_power"] == pytest.approx(30.0)
    assert result["Battery_energy"] == pytest.approx(expected_energy)
    assert result["Battery_SOC"] == pytest.approx(expected_energy / 1000.0)
    assert result["Battery_throughput"] == pytest.approx(30.0)


def test_minimum_soc_limits_discharge(battery_config):
    """Verify discharge is reduced so stored energy cannot fall below 15% SOC."""
    result = update_battery(
        Excess_power=0.0,
        Unmet_load=100.0,
        Battery_energy=160.0,
        Battery_throughput=0.0,
        Time_step_hours=1.0,
        Battery_config=battery_config,
    )

    # Only 10 kWh may be removed from storage. With 93.8% efficiency,
    # this corresponds to 9.38 kW delivered over one hour.
    expected_discharge_power = 10.0 * 0.938

    assert result["Battery_discharge_power"] == pytest.approx(
        expected_discharge_power
    )
    assert result["Battery_energy"] == pytest.approx(150.0)
    assert result["Battery_SOC"] == pytest.approx(0.15)
    assert result["Battery_throughput"] == pytest.approx(
        expected_discharge_power
    )


def test_no_discharge_at_minimum_soc(battery_config):
    """Verify the battery cannot discharge when it is already at minimum SOC."""
    result = update_battery(
        Excess_power=0.0,
        Unmet_load=20.0,
        Battery_energy=150.0,
        Battery_throughput=0.0,
        Time_step_hours=1.0,
        Battery_config=battery_config,
    )

    assert result["Battery_discharge_power"] == pytest.approx(0.0)
    assert result["Battery_energy"] == pytest.approx(150.0)
    assert result["Battery_SOC"] == pytest.approx(0.15)
    assert result["Battery_throughput"] == pytest.approx(0.0)


def test_zero_unmet_load_causes_no_discharging(battery_config):
    """Verify no discharge occurs when there is no unmet load."""
    result = update_battery(
        Excess_power=0.0,
        Unmet_load=0.0,
        Battery_energy=500.0,
        Battery_throughput=0.0,
        Time_step_hours=1.0,
        Battery_config=battery_config,
    )

    assert result["Battery_discharge_power"] == pytest.approx(0.0)
    assert result["Battery_charge_power"] == pytest.approx(0.0)
    assert result["Battery_energy"] == pytest.approx(500.0)
    assert result["Battery_SOC"] == pytest.approx(0.5)
    assert result["Battery_throughput"] == pytest.approx(0.0)


def test_discharge_over_multiple_hours(battery_config):
    """Verify the energy calculation scales correctly with the time step."""
    result = update_battery(
        Excess_power=0.0,
        Unmet_load=10.0,
        Battery_energy=500.0,
        Battery_throughput=5.0,
        Time_step_hours=2.0,
        Battery_config=battery_config,
    )

    expected_energy = 500.0 - (10.0 / 0.938) * 2.0

    assert result["Battery_discharge_power"] == pytest.approx(10.0)
    assert result["Battery_energy"] == pytest.approx(expected_energy)
    assert result["Battery_throughput"] == pytest.approx(25.0)


def test_battery_energy_above_maximum_soc_is_clamped_before_discharging(
    battery_config,
):
    """Verify starting energy is first clamped to the maximum allowed SOC."""
    result = update_battery(
        Excess_power=0.0,
        Unmet_load=10.0,
        Battery_energy=990.0,
        Battery_throughput=0.0,
        Time_step_hours=1.0,
        Battery_config=battery_config,
    )

    expected_energy = 950.0 - (10.0 / 0.938)

    assert result["Battery_discharge_power"] == pytest.approx(10.0)
    assert result["Battery_energy"] == pytest.approx(expected_energy)
    assert result["Battery_SOC"] == pytest.approx(expected_energy / 1000.0)


def test_negative_unmet_load_is_rejected(battery_config):
    """Verify negative unmet load is rejected as invalid input."""
    with pytest.raises(ValueError, match="Unmet_load cannot be negative"):
        update_battery(
            Excess_power=0.0,
            Unmet_load=-1.0,
            Battery_energy=500.0,
            Battery_throughput=0.0,
            Time_step_hours=1.0,
            Battery_config=battery_config,
        )
