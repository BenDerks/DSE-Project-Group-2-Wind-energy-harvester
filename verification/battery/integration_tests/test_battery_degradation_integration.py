
"""Integration tests for battery operation and degradation."""

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[3]
EES_MODEL_PATH = PROJECT_ROOT / "EES-model"
if str(EES_MODEL_PATH) not in sys.path:
    sys.path.insert(0, str(EES_MODEL_PATH))

from models.battery import calculate_battery_degradation
from simulation.power_balance import calculate_power_balance


@pytest.fixture
def battery_config():
    return {
        "capacity": 1000.0,
        "max_charge_power": 200.0,
        "max_discharge_power": 30.0,
        "min_soc": 0.15,
        "max_soc": 0.95,
        "charge_efficiency": 0.938,
        "discharge_efficiency": 0.938,
        "cycle_degradation_per_efc": 0.001,
        "calendar_degradation_per_day": 0.0001,
        "reference_temperature": 25.0,
        "calendar_activation_energy": 47500.0,
        "cycle_activation_energy": 34000.0,
        "soc_ageing_coefficient": 2.0,
    }


def test_battery_operation_updates_degradation_and_effective_capacity(
    battery_config,
):
    Initial_energy = 700.0
    Time_step_hours = 1.0

    Operation = calculate_power_balance(
        Generation_power=0.0,
        Load_power=20.0,
        Battery_energy=Initial_energy,
        Battery_throughput=0.0,
        Time_step_hours=Time_step_hours,
        Battery_config=battery_config,
    )

    Throughput_increment = (
        Operation["Battery_charge_power"]
        + Operation["Battery_discharge_power"]
    ) * Time_step_hours

    Degradation = calculate_battery_degradation(
        Battery_throughput=0.0,
        Simulation_time_days=0.0,
        Battery_config=battery_config,
        Battery_SOC=Operation["Battery_SOC"],
        Battery_temperature=25.0,
        Time_step_hours=Time_step_hours,
        Throughput_increment=Throughput_increment,
    )

    assert Operation["Battery_discharge_power"] == pytest.approx(20.0)
    assert Operation["Battery_energy"] < Initial_energy
    assert Throughput_increment == pytest.approx(20.0)
    assert Degradation["Equivalent_full_cycles"] == pytest.approx(0.01)
    assert 0.0 < Degradation["Battery_SOH"] < 1.0
    assert Degradation["Effective_capacity"] < battery_config["capacity"]


def test_degraded_capacity_is_used_in_the_next_power_balance(
    battery_config,
):
    First_operation = calculate_power_balance(
        Generation_power=0.0,
        Load_power=20.0,
        Battery_energy=700.0,
        Battery_throughput=0.0,
        Time_step_hours=1.0,
        Battery_config=battery_config,
    )

    Degradation = calculate_battery_degradation(
        Battery_throughput=0.0,
        Simulation_time_days=1.0,
        Battery_config=battery_config,
        Battery_SOC=First_operation["Battery_SOC"],
        Battery_temperature=25.0,
        Time_step_hours=24.0,
        Throughput_increment=20.0,
    )

    Degraded_config = battery_config.copy()
    Degraded_config["capacity"] = Degradation["Effective_capacity"]

    Second_operation = calculate_power_balance(
        Generation_power=0.0,
        Load_power=20.0,
        Battery_energy=First_operation["Battery_energy"],
        Battery_throughput=First_operation["Battery_throughput"],
        Time_step_hours=1.0,
        Battery_config=Degraded_config,
    )

    assert Degraded_config["capacity"] == pytest.approx(
        Degradation["Effective_capacity"]
    )
    assert Second_operation["Battery_discharge_power"] == pytest.approx(20.0)
    assert Second_operation["Battery_energy"] < First_operation["Battery_energy"]
