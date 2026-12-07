"""
Battery degradation verification tests.

Location:
    verification/battery/unit_tests/test_battery_degradation.py

Run from the project root:
    python -m pytest verification/battery/unit_tests/test_battery_degradation.py -v

These tests verify the existing degradation calculations in
EES-model/models/battery.py. They do not modify the model.
"""

import sys
from pathlib import Path

import pytest

# Add EES-model to the Python import path.
PROJECT_ROOT = Path(__file__).resolve().parents[3]
EES_MODEL_PATH = PROJECT_ROOT / "EES-model"
if str(EES_MODEL_PATH) not in sys.path:
    sys.path.insert(0, str(EES_MODEL_PATH))

from models.battery import (
    calculate_temperature_multiplier,
    calculate_soc_multiplier,
    calculate_battery_degradation,
)


@pytest.fixture
def battery_config():
    return {
        "capacity": 1000.0,
        "cycle_degradation_per_efc": 0.001,
        "calendar_degradation_per_day": 0.0001,
        "reference_temperature": 25.0,
        "calendar_activation_energy": 47500.0,
        "cycle_activation_energy": 34000.0,
        "soc_ageing_coefficient": 2.0,
    }


def test_temperature_multiplier_at_reference_temperature():
    """At reference temperature, the multiplier must equal one."""
    result = calculate_temperature_multiplier(
        Battery_temperature=25.0,
        Reference_temperature=25.0,
        Activation_energy=47500.0,
    )
    assert result == pytest.approx(1.0)


def test_temperature_increase_increases_ageing_multiplier():
    """Higher temperature must increase the Arrhenius multiplier."""
    result = calculate_temperature_multiplier(
        Battery_temperature=35.0,
        Reference_temperature=25.0,
        Activation_energy=47500.0,
    )
    assert result > 1.0


def test_soc_multiplier_at_reference_soc():
    """At the reference SOC of 0.5, the SOC multiplier must equal one."""
    result = calculate_soc_multiplier(
        Battery_SOC=0.5,
        SOC_ageing_coefficient=2.0,
    )
    assert result == pytest.approx(1.0)


def test_soc_multiplier_increases_with_soc():
    """A higher SOC must produce a higher multiplier for a positive coefficient."""
    Low_SOC_multiplier = calculate_soc_multiplier(0.3, 2.0)
    High_SOC_multiplier = calculate_soc_multiplier(0.8, 2.0)
    assert High_SOC_multiplier > Low_SOC_multiplier
    assert Low_SOC_multiplier < 1.0
    assert High_SOC_multiplier > 1.0


def test_calendar_degradation_for_one_day_at_reference_conditions(battery_config):
    """One day at reference temperature and SOC 0.5 adds the configured daily ageing."""
    result = calculate_battery_degradation(
        Battery_throughput=0.0,
        Simulation_time_days=1.0,
        Battery_config=battery_config,
        Battery_SOC=0.5,
        Battery_temperature=25.0,
        Time_step_hours=24.0,
    )
    assert result["Calendar_degradation_increment"] == pytest.approx(0.0001)
    assert result["Calendar_degradation"] == pytest.approx(0.0001)


def test_equivalent_full_cycles_from_temperature_weighted_throughput(battery_config):
    """EFC must equal throughput divided by twice the nominal capacity."""
    result = calculate_battery_degradation(
        Battery_throughput=0.0,
        Simulation_time_days=0.0,
        Battery_config=battery_config,
        Battery_SOC=0.5,
        Battery_temperature=25.0,
        Throughput_increment=200.0,
    )
    assert result["Temperature_weighted_throughput"] == pytest.approx(200.0)
    assert result["Equivalent_full_cycles"] == pytest.approx(0.1)


def test_cycle_degradation_from_equivalent_full_cycles(battery_config):
    """Cycle degradation must equal EFC multiplied by degradation per EFC."""
    result = calculate_battery_degradation(
        Battery_throughput=0.0,
        Simulation_time_days=0.0,
        Battery_config=battery_config,
        Battery_SOC=0.5,
        Battery_temperature=25.0,
        Throughput_increment=200.0,
    )
    assert result["Cycle_degradation"] == pytest.approx(0.0001)


def test_total_degradation_is_calendar_plus_cycle_degradation(battery_config):
    """Total degradation must add calendar and cycle degradation exactly once each."""
    result = calculate_battery_degradation(
        Battery_throughput=0.0,
        Simulation_time_days=1.0,
        Battery_config=battery_config,
        Battery_SOC=0.5,
        Battery_temperature=25.0,
        Time_step_hours=24.0,
        Throughput_increment=200.0,
    )
    Expected_total_degradation = 0.0001 + 0.0001
    assert result["Total_degradation"] == pytest.approx(Expected_total_degradation)
    assert result["Battery_SOH"] == pytest.approx(1.0 - Expected_total_degradation)
    assert result["Effective_capacity"] == pytest.approx(
        1000.0 * (1.0 - Expected_total_degradation)
    )

import pytest

from models.battery import (
    calculate_temperature_multiplier,
    calculate_soc_multiplier,
    calculate_battery_degradation,
)


@pytest.fixture
def Battery_config():
    return {
        "capacity": 1000.0,
        "cycle_degradation_per_efc": 0.0001,
        "calendar_degradation_per_day": 0.0002,
        "reference_temperature": 25.0,
        "calendar_activation_energy": 47500.0,
        "cycle_activation_energy": 34000.0,
        "soc_ageing_coefficient": 2.0,
    }


def test_temperature_multiplier_at_reference_temperature():
    Result = calculate_temperature_multiplier(25.0, 25.0, 47500.0)
    assert Result == pytest.approx(1.0)


def test_temperature_multiplier_increases_with_temperature():
    At_reference = calculate_temperature_multiplier(25.0, 25.0, 47500.0)
    At_higher_temperature = calculate_temperature_multiplier(
        35.0, 25.0, 47500.0
    )
    assert At_higher_temperature > At_reference


def test_temperature_multiplier_decreases_with_lower_temperature():
    At_reference = calculate_temperature_multiplier(25.0, 25.0, 47500.0)
    At_lower_temperature = calculate_temperature_multiplier(
        15.0, 25.0, 47500.0
    )
    assert At_lower_temperature < At_reference


def test_temperature_multiplier_rejects_absolute_zero():
    with pytest.raises(ValueError):
        calculate_temperature_multiplier(-273.15, 25.0, 47500.0)


def test_soc_multiplier_at_reference_soc():
    Result = calculate_soc_multiplier(0.5, 2.0)
    assert Result == pytest.approx(1.0)


def test_soc_multiplier_increases_at_higher_soc():
    Low_SOC = calculate_soc_multiplier(0.3, 2.0)
    High_SOC = calculate_soc_multiplier(0.8, 2.0)
    assert High_SOC > Low_SOC


def test_soc_multiplier_decreases_at_lower_soc():
    Reference = calculate_soc_multiplier(0.5, 2.0)
    Lower_SOC = calculate_soc_multiplier(0.2, 2.0)
    assert Lower_SOC < Reference


def test_default_degradation_conditions(Battery_config):
    Result = calculate_battery_degradation(
        Battery_throughput=0.0,
        Simulation_time_days=1.0,
        Battery_config=Battery_config,
    )

    assert Result["Calendar_degradation"] == pytest.approx(0.0)
    assert Result["Cycle_degradation"] == pytest.approx(0.0)
    assert Result["Total_degradation"] == pytest.approx(0.0)
    assert Result["Battery_SOH"] == pytest.approx(1.0)
    assert Result["Effective_capacity"] == pytest.approx(1000.0)


def test_calendar_degradation_accumulates(Battery_config):
    Result = calculate_battery_degradation(
        Battery_throughput=0.0,
        Simulation_time_days=1.0,
        Battery_config=Battery_config,
        Time_step_hours=24.0,
    )

    assert Result["Calendar_degradation"] > 0.0
    assert Result["Calendar_degradation_increment"] == pytest.approx(
        Result["Calendar_degradation"]
    )


def test_calendar_degradation_uses_time_step(Battery_config):
    One_hour = calculate_battery_degradation(
        0.0, 1.0, Battery_config,
        Time_step_hours=1.0,
    )
    Two_hours = calculate_battery_degradation(
        0.0, 1.0, Battery_config,
        Time_step_hours=2.0,
    )

    assert Two_hours["Calendar_degradation_increment"] == pytest.approx(
        2.0 * One_hour["Calendar_degradation_increment"]
    )


def test_calendar_degradation_accumulated_value(Battery_config):
    Result = calculate_battery_degradation(
        0.0,
        1.0,
        Battery_config,
        Time_step_hours=24.0,
        Calendar_degradation_accumulated=0.01,
    )

    assert Result["Calendar_degradation_accumulated"] > 0.01
    assert Result["Calendar_degradation"] == pytest.approx(
        Result["Calendar_degradation_accumulated"]
    )


def test_higher_temperature_increases_calendar_degradation(Battery_config):
    Reference = calculate_battery_degradation(
        0.0, 1.0, Battery_config,
        Battery_temperature=25.0,
        Time_step_hours=24.0,
    )
    Higher_temperature = calculate_battery_degradation(
        0.0, 1.0, Battery_config,
        Battery_temperature=35.0,
        Time_step_hours=24.0,
    )

    assert (
        Higher_temperature["Calendar_degradation_increment"]
        > Reference["Calendar_degradation_increment"]
    )


def test_higher_soc_increases_calendar_degradation(Battery_config):
    Low_SOC = calculate_battery_degradation(
        0.0, 1.0, Battery_config,
        Battery_SOC=0.3,
        Time_step_hours=24.0,
    )
    High_SOC = calculate_battery_degradation(
        0.0, 1.0, Battery_config,
        Battery_SOC=0.8,
        Time_step_hours=24.0,
    )

    assert (
        High_SOC["Calendar_degradation_increment"]
        > Low_SOC["Calendar_degradation_increment"]
    )


def test_throughput_increases_weighted_throughput(Battery_config):
    Result = calculate_battery_degradation(
        100.0,
        1.0,
        Battery_config,
        Throughput_increment=100.0,
    )

    assert Result["Temperature_weighted_throughput"] == pytest.approx(100.0)


def test_throughput_increases_equivalent_full_cycles(Battery_config):
    Result = calculate_battery_degradation(
        100.0,
        1.0,
        Battery_config,
        Throughput_increment=100.0,
    )

    assert Result["Equivalent_full_cycles"] == pytest.approx(0.05)


def test_cycle_degradation_calculation(Battery_config):
    Result = calculate_battery_degradation(
        1000.0,
        1.0,
        Battery_config,
        Throughput_increment=2000.0,
    )

    assert Result["Equivalent_full_cycles"] == pytest.approx(1.0)
    assert Result["Cycle_degradation"] == pytest.approx(0.0001)


def test_higher_temperature_increases_cycle_degradation(Battery_config):
    Reference = calculate_battery_degradation(
        0.0, 1.0, Battery_config,
        Battery_temperature=25.0,
        Throughput_increment=1000.0,
    )
    Higher_temperature = calculate_battery_degradation(
        0.0, 1.0, Battery_config,
        Battery_temperature=35.0,
        Throughput_increment=1000.0,
    )

    assert Higher_temperature["Cycle_degradation"] > Reference["Cycle_degradation"]


def test_total_degradation_is_sum_of_calendar_and_cycle(Battery_config):
    Result = calculate_battery_degradation(
        0.0,
        1.0,
        Battery_config,
        Time_step_hours=24.0,
        Throughput_increment=2000.0,
    )

    Expected = (
        Result["Calendar_degradation"]
        + Result["Cycle_degradation"]
    )
    assert Result["Total_degradation"] == pytest.approx(Expected)


def test_soh_is_one_minus_total_degradation(Battery_config):
    Result = calculate_battery_degradation(
        0.0,
        1.0,
        Battery_config,
        Time_step_hours=24.0,
        Throughput_increment=2000.0,
    )

    assert Result["Battery_SOH"] == pytest.approx(
        1.0 - Result["Total_degradation"]
    )


def test_effective_capacity_decreases_with_degradation(Battery_config):
    Result = calculate_battery_degradation(
        0.0,
        1.0,
        Battery_config,
        Time_step_hours=24.0,
        Throughput_increment=2000.0,
    )

    assert Result["Effective_capacity"] < Battery_config["capacity"]


def test_effective_capacity_matches_soh(Battery_config):
    Result = calculate_battery_degradation(
        0.0,
        1.0,
        Battery_config,
        Time_step_hours=24.0,
        Throughput_increment=2000.0,
    )

    assert Result["Effective_capacity"] == pytest.approx(
        Battery_config["capacity"] * Result["Battery_SOH"]
    )


def test_total_degradation_is_capped_at_one(Battery_config):
    Battery_config["calendar_degradation_per_day"] = 10.0

    Result = calculate_battery_degradation(
        0.0,
        1.0,
        Battery_config,
        Time_step_hours=24.0,
    )

    assert Result["Total_degradation"] == pytest.approx(1.0)
    assert Result["Battery_SOH"] == pytest.approx(0.0)
    assert Result["Effective_capacity"] == pytest.approx(0.0)


def test_temperature_multipliers_are_returned(Battery_config):
    Result = calculate_battery_degradation(
        0.0, 1.0, Battery_config,
        Time_step_hours=1.0,
        Throughput_increment=100.0,
    )

    assert Result["Calendar_temperature_multiplier"] > 0.0
    assert Result["Cycle_temperature_multiplier"] > 0.0


def test_soc_multiplier_is_returned(Battery_config):
    Result = calculate_battery_degradation(
        0.0, 1.0, Battery_config,
        Battery_SOC=0.7,
        Time_step_hours=1.0,
    )

    assert Result["SOC_multiplier"] > 0.0
