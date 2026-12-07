
import pandas as pd
import pytest

import main as Main


# ==========================================================
# Fixtures
# ==========================================================

@pytest.fixture
def Thermal_config():
    return {
        "thermal": {
            "cooling_medium": "air",
            "heat_transfer_coefficient_air": 30.0,
            "heat_transfer_coefficient_water": 500.0
        }
    }


@pytest.fixture
def Battery_config():
    return {
        "effective_heat_transfer_area_air": 2.88,
        "effective_heat_transfer_area_water": 0.96
    }


@pytest.fixture
def Performance_metrics():
    return {
        "Total_generated_energy_kWh": 1000.0,
        "Total_load_energy_kWh": 500.0,
        "Total_delivered_energy_kWh": 490.0,
        "Total_unmet_energy_kWh": 10.0,
        "Total_excess_energy_kWh": 200.0,
        "Total_battery_charge_energy_kWh": 100.0,
        "Total_battery_discharge_energy_kWh": 80.0,
        "Maximum_unmet_power_kW": 5.0,
        "Total_modules_added": 2,
        "Number_of_sizing_events": 1,
        "Energy_limited_outage_hours": 1.0,
        "Power_limited_outage_hours": 0.5,
        "Generation_limited_outage_hours": 0.25,
        "Multiple_limit_outage_hours": 0.0
    }


# ==========================================================
# calculate_thermal_configuration()
# ==========================================================

def test_calculate_thermal_configuration_air(
    Thermal_config,
    Battery_config
):
    Result = Main.calculate_thermal_configuration(
        Thermal_config,
        Battery_config,
        Number_of_modules=10
    )

    assert Result["Cooling_medium"] == "air"
    assert Result["Heat_transfer_coefficient"] == 30.0
    assert Result["Effective_heat_transfer_area_per_module"] == 2.88
    assert Result["Thermal_conductance_per_module"] == pytest.approx(86.4)
    assert Result["Thermal_conductance"] == pytest.approx(864.0)


def test_calculate_thermal_configuration_water(
    Thermal_config,
    Battery_config
):
    Thermal_config["thermal"]["cooling_medium"] = "water"

    Result = Main.calculate_thermal_configuration(
        Thermal_config,
        Battery_config,
        Number_of_modules=10
    )

    assert Result["Cooling_medium"] == "water"
    assert Result["Heat_transfer_coefficient"] == 500.0
    assert Result["Effective_heat_transfer_area_per_module"] == 0.96
    assert Result["Thermal_conductance_per_module"] == 480.0
    assert Result["Thermal_conductance"] == 4800.0


def test_calculate_thermal_configuration_case_insensitive(
    Thermal_config,
    Battery_config
):
    Thermal_config["thermal"]["cooling_medium"] = "AIR"

    Result = Main.calculate_thermal_configuration(
        Thermal_config,
        Battery_config,
        Number_of_modules=2
    )

    assert Result["Cooling_medium"] == "air"
    assert Result["Thermal_conductance"] == pytest.approx(172.8)


def test_calculate_thermal_configuration_unsupported_medium(
    Thermal_config,
    Battery_config
):
    Thermal_config["thermal"]["cooling_medium"] = "oil"

    with pytest.raises(ValueError, match="Unsupported cooling medium"):
        Main.calculate_thermal_configuration(
            Thermal_config,
            Battery_config,
            Number_of_modules=10
        )


def test_calculate_thermal_configuration_scales_with_modules(
    Thermal_config,
    Battery_config
):
    Result_1 = Main.calculate_thermal_configuration(
        Thermal_config,
        Battery_config,
        Number_of_modules=1
    )

    Result_5 = Main.calculate_thermal_configuration(
        Thermal_config,
        Battery_config,
        Number_of_modules=5
    )

    assert Result_5["Thermal_conductance"] == pytest.approx(
        5 * Result_1["Thermal_conductance"]
    )


# ==========================================================
# print_performance_metrics()
# ==========================================================

def test_print_performance_metrics(
    Performance_metrics,
    capsys
):
    Main.print_performance_metrics(Performance_metrics)

    Output = capsys.readouterr().out

    assert "Full Simulation Performance Metrics" in Output
    assert "Total generated energy: 1000.00 kWh" in Output
    assert "Total load energy: 500.00 kWh" in Output
    assert "Total delivered energy: 490.00 kWh" in Output
    assert "Total unmet energy: 10.000000 kWh" in Output
    assert "Total modules added: 2" in Output
    assert "Number of sizing events: 1" in Output


# ==========================================================
# main()
# ==========================================================

def test_main_runs_each_selected_technology(
    monkeypatch,
    Performance_metrics
):
    Technologies = ["LFP", "NFPP"]

    Config = {
        "simulation": {
            "duration_days": 90
        },
        "battery": {
            "technologies": Technologies
        },
        "battery_configurations": {
            "LFP": {"capacity": 1000.0},
            "NFPP": {"capacity": 1200.0}
        }
    }

    Results = pd.DataFrame({
        "Battery_SOC": [0.60, 0.70],
        "Battery_energy": [600.0, 700.0],
        "Total_degradation": [0.001, 0.002],
        "Battery_SOH": [0.999, 0.998],
        "Effective_capacity": [999.0, 1197.6],
        "Number_of_modules": [10, 12],
        "Installed_capacity": [1000.0, 1200.0],
        "Available_autonomy": [50.0, 60.0],
        "Equivalent_full_cycles": [1.0, 2.0],
        "Battery_temperature": [25.0, 26.0]
    })

    Power_balance_results = {
        "Maximum_error": 0.0,
        "Mean_absolute_error": 0.0,
        "Number_of_steps": 2,
        "Number_of_violations": 0,
        "Validation_passed": True
    }

    Calls = {
        "load_time_series": [],
        "run_simulation": [],
        "generate_plots": [],
        "validate_power_balance": []
    }

    def Mock_load_config():
        return Config

    def Mock_load_time_series(Config):
        Calls["load_time_series"].append(Config)
        return iter(["test_data"])

    def Mock_run_simulation(
        Config,
        Data_iterator,
        Battery_config,
        Technology
    ):
        Calls["run_simulation"].append(Technology)
        return Results, f"{Technology}.csv", Performance_metrics.copy()

    def Mock_generate_plots(
        Results,
        Technology,
        Plot_directory,
        Battery_config=None
    ):
        Calls["generate_plots"].append(Technology)

    def Mock_validate_power_balance(Output_file):
        Calls["validate_power_balance"].append(Output_file)
        return Power_balance_results

    monkeypatch.setattr(Main, "load_config", Mock_load_config)
    monkeypatch.setattr(Main, "load_time_series", Mock_load_time_series)
    monkeypatch.setattr(Main, "run_simulation", Mock_run_simulation)
    monkeypatch.setattr(Main, "generate_plots", Mock_generate_plots)
    monkeypatch.setattr(
        Main,
        "validate_power_balance",
        Mock_validate_power_balance
    )

    # Prevent the test from writing an actual CSV file.
    monkeypatch.setattr(
        pd.DataFrame,
        "to_csv",
        lambda self, *args, **kwargs: None
    )

    Main.main()

    assert Calls["load_time_series"] == [Config, Config]
    assert Calls["run_simulation"] == Technologies
    assert Calls["generate_plots"] == Technologies
    assert Calls["validate_power_balance"] == [
        "LFP.csv",
        "NFPP.csv"
    ]


def test_main_with_no_selected_technologies(
    monkeypatch
):
    Config = {
        "simulation": {
            "duration_days": 90
        },
        "battery": {
            "technologies": []
        },
        "battery_configurations": {}
    }

    monkeypatch.setattr(
        Main,
        "load_config",
        lambda: Config
    )

    Saved_files = []

    monkeypatch.setattr(
        pd.DataFrame,
        "to_csv",
        lambda self, path, **kwargs: Saved_files.append(path)
    )

    Main.main()

    assert len(Saved_files) == 1
    assert str(Saved_files[0]).endswith("battery_comparison.csv")
