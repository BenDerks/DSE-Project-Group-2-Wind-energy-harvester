
"""Integration tests connecting battery dispatch, thermal behaviour and ageing."""

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[3]
EES_MODEL_PATH = PROJECT_ROOT / "EES-model"
if str(EES_MODEL_PATH) not in sys.path:
    sys.path.insert(0, str(EES_MODEL_PATH))

from analysis.battery_sizing import calculate_system_properties
from models.battery import calculate_battery_degradation
from models.thermal import (
    calculate_battery_current,
    calculate_heat_generation,
    calculate_heat_loss,
    update_battery_temperature,
)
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
        "specific_energy": 0.08,
        "volumetric_energy_density": 56.0,
        "specific_heat_capacity": 900.0,
    }


def test_discharge_heat_and_temperature_are_passed_into_ageing(
    battery_config,
):
    Time_step_hours = 1.0
    Time_step_seconds = Time_step_hours * 3600.0
    DC_bus_voltage = 400.0
    Internal_resistance = 0.0045
    Ambient_temperature = 25.0
    Initial_temperature = 25.0
    Thermal_conductance = 100.0

    Dispatch = calculate_power_balance(
        Generation_power=0.0,
        Load_power=20.0,
        Battery_energy=700.0,
        Battery_throughput=0.0,
        Time_step_hours=Time_step_hours,
        Battery_config=battery_config,
    )

    Battery_power = (
        Dispatch["Battery_charge_power"]
        + Dispatch["Battery_discharge_power"]
    )

    Battery_current = calculate_battery_current(
        Battery_power,
        DC_bus_voltage,
    )

    Heat_generation = calculate_heat_generation(
        Battery_current,
        Internal_resistance,
    )

    Heat_loss = calculate_heat_loss(
        Initial_temperature,
        Ambient_temperature,
        Thermal_conductance,
    )

    System_properties = calculate_system_properties(
        battery_config["capacity"],
        battery_config,
    )

    Updated_temperature = update_battery_temperature(
        Initial_temperature,
        Heat_generation,
        Heat_loss,
        System_properties["Total_thermal_capacity"],
        Time_step_seconds,
    )

    Average_temperature = (
        Initial_temperature + Updated_temperature
    ) / 2.0

    Throughput_increment = Battery_power * Time_step_hours

    Degradation = calculate_battery_degradation(
        Battery_throughput=0.0,
        Simulation_time_days=1.0,
        Battery_config=battery_config,
        Battery_SOC=Dispatch["Battery_SOC"],
        Battery_temperature=Average_temperature,
        Time_step_hours=Time_step_hours,
        Throughput_increment=Throughput_increment,
    )

    assert Dispatch["Battery_discharge_power"] == pytest.approx(20.0)
    assert Battery_current == pytest.approx(50.0)
    assert Heat_generation > 0.0
    assert Updated_temperature > Initial_temperature
    assert Average_temperature > Initial_temperature
    assert Degradation["Calendar_temperature_multiplier"] > 1.0
    assert Degradation["Battery_SOH"] < 1.0


def test_cooling_removes_heat_and_reduces_battery_temperature():
    Initial_temperature = 35.0
    Ambient_temperature = 25.0
    Heat_generation = 100.0
    Thermal_conductance = 50.0
    Thermal_capacity = 100000.0
    Time_step_seconds = 60.0

    Heat_loss = calculate_heat_loss(
        Initial_temperature,
        Ambient_temperature,
        Thermal_conductance,
    )

    Updated_temperature = update_battery_temperature(
        Initial_temperature,
        Heat_generation,
        Heat_loss,
        Thermal_capacity,
        Time_step_seconds,
    )

    assert Heat_loss == pytest.approx(500.0)
    assert Updated_temperature < Initial_temperature
    assert Updated_temperature > Ambient_temperature
