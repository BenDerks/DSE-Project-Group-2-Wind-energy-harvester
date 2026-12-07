
import sys
from pathlib import Path

import pytest

Project_Root = Path(__file__).resolve().parents[3]
Project_Model_Path = Project_Root / "EES-model"

if str(Project_Model_Path) not in sys.path:
    sys.path.insert(0, str(Project_Model_Path))

from simulation.power_balance import calculate_power_balance
from models.thermal import (
    calculate_battery_current,
    calculate_heat_generation,
    calculate_heat_loss,
    update_battery_temperature
)
from models.battery import calculate_battery_degradation


@pytest.fixture
def Battery_config():
    return {
        "capacity": 100.0,
        "min_soc": 0.15,
        "max_soc": 0.95,
        "charge_efficiency": 0.90,
        "discharge_efficiency": 0.90,
        "max_charge_power": 20.0,
        "max_discharge_power": 15.0,

        "cycle_degradation_per_efc": 0.0001,
        "calendar_degradation_per_day": 0.00002,
        "reference_temperature": 25.0,
        "calendar_activation_energy": 47500.0,
        "cycle_activation_energy": 34000.0,
        "soc_ageing_coefficient": 2.8575
    }


def test_complete_battery_operating_cycle(Battery_config):

    Initial_energy = 50.0
    Initial_throughput = 0.0
    Time_step_hours = 0.25

    # Step 1: Excess generation charges the battery
    Charge_result = calculate_power_balance(
        Generation_power=30.0,
        Load_power=20.0,
        Battery_energy=Initial_energy,
        Battery_throughput=Initial_throughput,
        Time_step_hours=Time_step_hours,
        Battery_config=Battery_config
    )

    assert Charge_result["Battery_charge_power"] == pytest.approx(10.0)
    assert Charge_result["Unmet_load"] == pytest.approx(0.0)

    # Step 2: Insufficient generation causes battery discharge
    Discharge_result = calculate_power_balance(
        Generation_power=10.0,
        Load_power=20.0,
        Battery_energy=Charge_result["Battery_energy"],
        Battery_throughput=Charge_result["Battery_throughput"],
        Time_step_hours=Time_step_hours,
        Battery_config=Battery_config
    )

    assert Discharge_result["Battery_discharge_power"] == pytest.approx(10.0)
    assert Discharge_result["Unmet_load"] == pytest.approx(0.0)

    # Check energy conservation
    Expected_energy = (
        Initial_energy
        + Charge_result["Battery_charge_power"]
        * Battery_config["charge_efficiency"]
        * Time_step_hours
        - Discharge_result["Battery_discharge_power"]
        / Battery_config["discharge_efficiency"]
        * Time_step_hours
    )

    assert Discharge_result["Battery_energy"] == pytest.approx(
        Expected_energy
    )

    # Check SOC limits
    assert Battery_config["min_soc"] <= Discharge_result["Battery_SOC"]
    assert Discharge_result["Battery_SOC"] <= Battery_config["max_soc"]

    # Check throughput accumulation
    assert Discharge_result["Battery_throughput"] == pytest.approx(5.0)


def test_battery_operation_is_connected_to_thermal_model(Battery_config):

    Battery_power = 10.0
    DC_bus_voltage = 400.0
    Internal_resistance = 0.01

    Battery_current = calculate_battery_current(
        Battery_power,
        DC_bus_voltage
    )

    Heat_generation = calculate_heat_generation(
        Battery_current,
        Internal_resistance
    )

    Heat_loss = calculate_heat_loss(
        Battery_temperature=25.0,
        Ambient_temperature=25.0,
        Thermal_conductance=10.0
    )

    New_temperature = update_battery_temperature(
        Battery_temperature=25.0,
        Heat_generation=Heat_generation,
        Heat_loss=Heat_loss,
        Total_thermal_capacity=100000.0,
        Time_step=900.0
    )

    assert Battery_current == pytest.approx(25.0)
    assert Heat_generation == pytest.approx(6.25)
    assert New_temperature > 25.0


def test_battery_throughput_is_connected_to_degradation(Battery_config):

    Battery_throughput = 5.0
    Battery_SOC = 0.50
    Battery_temperature = 25.0

    Degradation_result = calculate_battery_degradation(
        Battery_throughput=Battery_throughput,
        Simulation_time_days=0.25 / 24,
        Battery_config=Battery_config,
        Battery_SOC=Battery_SOC,
        Battery_temperature=Battery_temperature,
        Time_step_hours=0.25,
        Throughput_increment=Battery_throughput
    )

    assert Degradation_result["Equivalent_full_cycles"] > 0.0
    assert Degradation_result["Cycle_degradation"] > 0.0
    assert Degradation_result["Total_degradation"] > 0.0
    assert Degradation_result["Battery_SOH"] < 1.0
    assert Degradation_result["Effective_capacity"] < Battery_config["capacity"]


def test_higher_temperature_increases_calendar_degradation(Battery_config):

    Common_inputs = {
        "Battery_throughput": 0.0,
        "Simulation_time_days": 1 / 24,
        "Battery_config": Battery_config,
        "Battery_SOC": 0.50,
        "Time_step_hours": 1 / 24,
        "Throughput_increment": 0.0
    }

    Normal_temperature = calculate_battery_degradation(
        **Common_inputs,
        Battery_temperature=25.0
    )

    Higher_temperature = calculate_battery_degradation(
        **Common_inputs,
        Battery_temperature=35.0
    )

    assert (
        Higher_temperature["Calendar_degradation"]
        > Normal_temperature["Calendar_degradation"]
    )
