import sys
from pathlib import Path
import pytest
import pandas as pd

Project_Root = Path(__file__).resolve().parents[3]
Project_Model_Path = Project_Root / "EES-model"

if str(Project_Model_Path) not in sys.path:
    sys.path.insert(0, str(Project_Model_Path))

from analysis.battery_sizing import calculate_time_series_sizing


@pytest.fixture
def Battery_config():
    return {
        "capacity": 100.0,
        "module_capacity": 100.0,
        "min_soc": 0.10,
        "max_soc": 0.90,
        "charge_efficiency": 0.90,
        "discharge_efficiency": 0.90,
        "max_charge_power": 100.0,
        "max_discharge_power": 100.0,
        "specific_energy": 0.10,
        "volumetric_energy_density": 100.0,
        "specific_heat_capacity": 900.0,
    }


def Make_data_factory(Generation, Load):
    Data = pd.DataFrame({
        "Generation_power_kW": Generation,
        "Load_power_kW": Load,
    })

    def Factory():
        return iter([Data.copy()])

    return Factory


def Run_sizing(Battery_config, Factory, **kwargs):
    Arguments = {
        "Data_iterator_factory": Factory,
        "Battery_config": Battery_config,
        "Initial_module_count": 1,
        "Initial_SOC": 0.50,
        "Time_step_hours": 1.0,
        "Maximum_single_outage_hours_limit": 0.5,
        "Maximum_cumulative_outage_hours": 0.5,
    }

    Arguments.update(kwargs)

    return calculate_time_series_sizing(**Arguments)


def test_initial_design_passes_when_generation_covers_load(Battery_config):
    Result = Run_sizing(
        Battery_config,
        Make_data_factory(
            [20.0, 20.0, 20.0],
            [20.0, 20.0, 20.0],
        ),
    )

    assert Result["Passed"] is True
    assert Result["Module_count"] == 1
    assert Result["Cumulative_outage_hours"] == pytest.approx(0.0)


def test_sizing_increases_modules_to_meet_outage_limits(Battery_config):
    Result = Run_sizing(
        Battery_config,
        Make_data_factory(
            [0.0, 0.0, 0.0],
            [20.0, 20.0, 20.0],
        ),
    )

    assert Result["Passed"] is True
    assert Result["Module_count"] == 2
    assert Result["Additional_modules_required"] == 1


def test_selected_design_meets_single_and_cumulative_outage_limits(Battery_config):
    Result = Run_sizing(
        Battery_config,
        Make_data_factory(
            [0.0, 0.0, 0.0],
            [20.0, 20.0, 20.0],
        ),
    )

    assert Result["Maximum_single_outage_hours"] <= 0.5 + 1e-9
    assert Result["Cumulative_outage_hours"] <= 0.5 + 1e-9
    assert Result["Single_outage_passed"] is True
    assert Result["Cumulative_outage_passed"] is True


def test_selected_design_meets_final_soc_requirement(Battery_config):
    Result = Run_sizing(
        Battery_config,
        Make_data_factory(
            [0.0, 0.0],
            [20.0, 20.0],
        ),
        Minimum_final_SOC=0.10,
        Maximum_single_outage_hours_limit=0.0,
        Maximum_cumulative_outage_hours=0.0,
    )

    assert Result["Final_SOC"] >= 0.10 - 1e-9
    assert Result["Final_SOC_passed"] is True


def test_minimum_final_soc_can_be_set_above_minimum_operating_soc(Battery_config):
    Result = Run_sizing(
        Battery_config,
        Make_data_factory(
            [20.0, 20.0],
            [20.0, 20.0],
        ),
        Minimum_final_SOC=0.20,
    )

    assert Result["Minimum_final_SOC"] == pytest.approx(0.20)
    assert Result["Final_SOC"] >= 0.20 - 1e-9


def test_data_can_be_processed_in_multiple_chunks(Battery_config):
    Data_1 = pd.DataFrame({
        "Generation_power_kW": [20.0],
        "Load_power_kW": [20.0],
    })

    Data_2 = pd.DataFrame({
        "Generation_power_kW": [20.0, 20.0],
        "Load_power_kW": [20.0, 20.0],
    })

    def Factory():
        return iter([Data_1.copy(), Data_2.copy()])

    Result = Run_sizing(Battery_config, Factory)

    assert Result["Number_of_steps"] == 3
    assert Result["Passed"] is True


def test_sizing_returns_system_properties(Battery_config):
    Result = Run_sizing(
        Battery_config,
        Make_data_factory([20.0], [20.0]),
    )

    assert Result["Total_battery_mass"] > 0.0
    assert Result["Total_battery_volume"] > 0.0
    assert Result["Total_thermal_capacity"] > 0.0


@pytest.mark.parametrize("Time_step_hours", [0.0, -1.0])
def test_invalid_time_step_is_rejected(Battery_config, Time_step_hours):
    with pytest.raises(ValueError):
        Run_sizing(
            Battery_config,
            Make_data_factory([20.0], [20.0]),
            Time_step_hours=Time_step_hours,
        )


def test_initial_module_count_must_be_positive(Battery_config):
    with pytest.raises(ValueError):
        Run_sizing(
            Battery_config,
            Make_data_factory([20.0], [20.0]),
            Initial_module_count=0,
        )


def test_no_solution_with_fixed_insufficient_discharge_power(Battery_config):
    Battery_config["max_discharge_power"] = 5.0

    with pytest.raises(RuntimeError):
        Run_sizing(
            Battery_config,
            Make_data_factory([0.0], [20.0]),
            Maximum_single_outage_hours_limit=0.0,
            Maximum_cumulative_outage_hours=0.0,
            Maximum_search_iterations=4,
        )
