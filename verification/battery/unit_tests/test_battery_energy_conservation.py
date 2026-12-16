"""Unit tests for battery energy conservation.

Place this file in:
    verification/battery/unit_tests/test_battery_energy_conservation.py

Run from the project root:
    python -m pytest verification/battery/unit_tests/test_battery_energy_conservation.py -v

These tests verify the existing update_battery() implementation. They do not
modify battery/models/battery.py.
"""

import sys
from pathlib import Path

import pytest

# Locate the project root by finding the battery directory above this file.
PROJECT_ROOT = next(
    (
        parent
        for parent in Path(__file__).resolve().parents
        if (parent / "battery" / "main.py").is_file()
    ),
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
    """Reference battery configuration; power in kW and energy in kWh."""
    return {
        "capacity": 1000.0,
        "max_charge_power": 200.0,
        "max_discharge_power": 30.0,
        "min_soc": 0.15,
        "max_soc": 0.95,
        "charge_efficiency": 0.938,
        "discharge_efficiency": 0.938,
    }


def test_charging_stored_energy_matches_input_and_efficiency(battery_config):
    """Stored energy increase must equal charging input times efficiency."""
    initial_energy = 500.0
    charge_power = 100.0
    time_step = 1.0

    result = update_battery(
        Excess_power=charge_power,
        Unmet_load=0.0,
        Battery_energy=initial_energy,
        Battery_throughput=0.0,
        Time_step_hours=time_step,
        Battery_config=battery_config,
    )

    stored_energy_increase = result["Battery_energy"] - initial_energy
    expected_stored_energy_increase = (
        charge_power * time_step * battery_config["charge_efficiency"]
    )

    assert stored_energy_increase == pytest.approx(
        expected_stored_energy_increase
    )


def test_charging_energy_balance_includes_efficiency_losses(battery_config):
    """Charging input energy equals stored energy plus charging losses."""
    initial_energy = 500.0
    charge_power = 120.0
    time_step = 2.0

    result = update_battery(
        Excess_power=charge_power,
        Unmet_load=0.0,
        Battery_energy=initial_energy,
        Battery_throughput=0.0,
        Time_step_hours=time_step,
        Battery_config=battery_config,
    )

    input_energy = result["Battery_charge_power"] * time_step
    stored_energy_increase = result["Battery_energy"] - initial_energy
    charging_losses = input_energy - stored_energy_increase

    assert input_energy == pytest.approx(
        stored_energy_increase + charging_losses
    )
    assert charging_losses == pytest.approx(
        input_energy * (1.0 - battery_config["charge_efficiency"])
    )
    assert charging_losses > 0.0


def test_discharging_stored_energy_matches_delivered_energy_and_efficiency(
    battery_config,
):
    """Stored energy decrease must equal delivered energy divided by efficiency."""
    initial_energy = 500.0
    discharge_power = 20.0
    time_step = 1.0

    result = update_battery(
        Excess_power=0.0,
        Unmet_load=discharge_power,
        Battery_energy=initial_energy,
        Battery_throughput=0.0,
        Time_step_hours=time_step,
        Battery_config=battery_config,
    )

    stored_energy_decrease = initial_energy - result["Battery_energy"]
    expected_stored_energy_decrease = (
        discharge_power * time_step / battery_config["discharge_efficiency"]
    )

    assert stored_energy_decrease == pytest.approx(
        expected_stored_energy_decrease
    )


def test_discharging_energy_balance_includes_efficiency_losses(battery_config):
    """Stored energy decrease equals delivered energy plus discharge losses."""
    initial_energy = 500.0
    unmet_load = 25.0
    time_step = 2.0

    result = update_battery(
        Excess_power=0.0,
        Unmet_load=unmet_load,
        Battery_energy=initial_energy,
        Battery_throughput=0.0,
        Time_step_hours=time_step,
        Battery_config=battery_config,
    )

    delivered_energy = result["Battery_discharge_power"] * time_step
    stored_energy_decrease = initial_energy - result["Battery_energy"]
    discharge_losses = stored_energy_decrease - delivered_energy

    assert stored_energy_decrease == pytest.approx(
        delivered_energy + discharge_losses
    )
    assert discharge_losses == pytest.approx(
        delivered_energy
        * (1.0 / battery_config["discharge_efficiency"] - 1.0)
    )
    assert discharge_losses > 0.0


def test_no_energy_change_when_battery_is_idle(battery_config):
    """With no excess power or unmet load, stored energy must remain constant."""
    initial_energy = 500.0

    result = update_battery(
        Excess_power=0.0,
        Unmet_load=0.0,
        Battery_energy=initial_energy,
        Battery_throughput=0.0,
        Time_step_hours=3.0,
        Battery_config=battery_config,
    )

    assert result["Battery_energy"] == pytest.approx(initial_energy)
    assert result["Battery_charge_power"] == pytest.approx(0.0)
    assert result["Battery_discharge_power"] == pytest.approx(0.0)
    assert result["Battery_throughput"] == pytest.approx(0.0)


def test_no_energy_added_when_battery_is_at_maximum_soc(battery_config):
    """The SOC upper limit must prevent additional stored energy."""
    maximum_energy = (
        battery_config["capacity"] * battery_config["max_soc"]
    )

    result = update_battery(
        Excess_power=100.0,
        Unmet_load=0.0,
        Battery_energy=maximum_energy,
        Battery_throughput=0.0,
        Time_step_hours=1.0,
        Battery_config=battery_config,
    )

    assert result["Battery_energy"] == pytest.approx(maximum_energy)
    assert result["Battery_charge_power"] == pytest.approx(0.0)
    assert result["Battery_SOC"] == pytest.approx(battery_config["max_soc"])


def test_no_energy_removed_when_battery_is_at_minimum_soc(battery_config):
    """The SOC lower limit must prevent further energy removal."""
    minimum_energy = (
        battery_config["capacity"] * battery_config["min_soc"]
    )

    result = update_battery(
        Excess_power=0.0,
        Unmet_load=20.0,
        Battery_energy=minimum_energy,
        Battery_throughput=0.0,
        Time_step_hours=1.0,
        Battery_config=battery_config,
    )

    assert result["Battery_energy"] == pytest.approx(minimum_energy)
    assert result["Battery_discharge_power"] == pytest.approx(0.0)
    assert result["Battery_SOC"] == pytest.approx(battery_config["min_soc"])


def test_energy_and_soc_are_consistent_when_effective_capacity_is_used(
    battery_config,
):
    """SOC must be calculated using Effective_capacity when it is supplied."""
    effective_capacity = 800.0
    initial_energy = 400.0
    charge_power = 100.0
    time_step = 1.0

    result = update_battery(
        Excess_power=charge_power,
        Unmet_load=0.0,
        Battery_energy=initial_energy,
        Battery_throughput=0.0,
        Time_step_hours=time_step,
        Battery_config=battery_config,
        Effective_capacity=effective_capacity,
    )

    expected_energy = (
        initial_energy
        + charge_power * battery_config["charge_efficiency"] * time_step
    )

    assert result["Battery_energy"] == pytest.approx(expected_energy)
    assert result["Battery_SOC"] == pytest.approx(
        expected_energy / effective_capacity
    )


