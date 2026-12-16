
import pandas as pd
import pytest

import main as Main


# ==========================================================
# Fixtures
# ==========================================================

@pytest.fixture
def Simulation_config():
    return {
        "simulation": {
            "time_step": 10
        },
        "load": {
            "power": 5.0
        },
        "requirements": {
            "autonomy_hours": 50.0,
            "trigger_autonomy_fraction": 1.0,
            "maximum_single_outage_hours": 24.0,
            "maximum_cumulative_outage_hours": 44.0
        },
        "thermal": {
            "cooling_medium": "air",
            "heat_transfer_coefficient_air": 30.0,
            "heat_transfer_coefficient_water": 500.0,
            "ambient_temperature": 25.0
        },
        "battery": {
            "dc_bus_voltage": 400.0,
            "initial_temperature": 25.0
        }
    }


@pytest.fixture
def Battery_config():
    return {
        "initial_soc": 0.60,
        "min_soc": 0.15,
        "max_soc": 0.95,
        "discharge_efficiency": 0.94,
        "initial_internal_resistance": 0.001,
        "module_capacity": 100.0,
        "effective_heat_transfer_area_air": 2.88,
        "effective_heat_transfer_area_water": 0.96,
        "capacity": 1000.0
    }


@pytest.fixture
def Simulation_data():
    return pd.DataFrame({
        "Time_seconds": [0, 10],
        "Generation_power_kW": [10.0, 10.0],
        "Load_power_kW": [5.0, 5.0]
    })


# ==========================================================
# Mock functions
# ==========================================================

def Mock_degradation(*args, **kwargs):
    return {
        "Effective_capacity": 1000.0,
        "Battery_SOH": 0.999,
        "Total_degradation": 0.001,
        "Cycle_degradation": 0.0005,
        "Calendar_degradation": 0.0005,
        "Calendar_degradation_increment": 0.00001,
        "Calendar_degradation_accumulated": 0.0005,
        "Calendar_temperature_multiplier": 1.0,
        "Cycle_temperature_multiplier": 1.0,
        "SOC_multiplier": 1.0,
        "Temperature_weighted_throughput": 0.0,
        "Equivalent_full_cycles": 0.01
    }


def Mock_power_balance(
    Generation,
    Load,
    Battery_energy,
    Battery_throughput,
    Time_step_hours,
    Battery_config
):
    return {
        "Battery_energy": Battery_energy,
        "Battery_throughput": Battery_throughput,
        "Battery_charge_power": 1.0,
        "Battery_discharge_power": 0.0,
        "Battery_SOC": 0.60,
        "Delivered_power": Load,
        "Unmet_load": 0.0,
        "Excess_power": Generation - Load - 1.0,
        "Outage_cause": None,
        "Energy_limited": False,
        "Power_limited": False
    }


def Mock_dynamic_sizing(**kwargs):
    return {
        "Additional_modules": 0,
        "New_module_count": 10,
        "New_installed_capacity": 1000.0,
        "Total_battery_mass": 6000.0,
        "Total_battery_volume": 10.0,
        "Total_thermal_capacity": 4800000.0,
        "New_autonomy": 50.0,
        "Current_autonomy": 50.0
    }


# ==========================================================
# Prepare simulation mocks
# ==========================================================

def Prepare_simulation_mocks(
    monkeypatch,
    Simulation_config,
    Battery_config
):
    monkeypatch.setattr(
        Main,
        "calculate_initial_sizing",
        lambda **kwargs: {
            "Required_capacity": 1000.0,
            "Number_of_modules": 10,
            "Total_battery_mass": 6000.0,
            "Total_battery_volume": 10.0,
            "Total_thermal_capacity": 4800000.0
        }
    )

    monkeypatch.setattr(
        Main,
        "calculate_time_series_sizing",
        lambda **kwargs: {
            "Module_count": 10,
            "Installed_capacity": 1000.0,
            "Total_battery_mass": 6000.0,
            "Total_battery_volume": 10.0,
            "Total_thermal_capacity": 4800000.0,
            "Additional_modules_required": 0,
            "Final_SOC": 0.60,
            "Cumulative_outage_hours": 0.0,
            "Maximum_single_outage_hours": 0.0,
            "Total_unmet_energy_kWh": 0.0,
            "Tested_module_counts": [10]
        }
    )

    monkeypatch.setattr(
        Main,
        "calculate_available_autonomy",
        lambda *args: 50.0
    )

    monkeypatch.setattr(
        Main,
        "calculate_battery_degradation",
        Mock_degradation
    )

    monkeypatch.setattr(
        Main,
        "calculate_power_balance",
        Mock_power_balance
    )

    monkeypatch.setattr(
        Main,
        "calculate_battery_current",
        lambda Power, Voltage: Power * 1000 / Voltage
    )

    monkeypatch.setattr(
        Main,
        "calculate_heat_generation",
        lambda Current, Resistance: Current ** 2 * Resistance
    )

    monkeypatch.setattr(
        Main,
        "calculate_heat_loss",
        lambda Temperature, Ambient, Conductance: 0.0
    )

    monkeypatch.setattr(
        Main,
        "update_battery_temperature",
        lambda Temperature, Heat, Loss, Capacity, Time_step: Temperature
    )

    monkeypatch.setattr(
        Main,
        "check_dynamic_sizing",
        Mock_dynamic_sizing
    )


# ==========================================================
# 1. Basic simulation execution
# ==========================================================

def test_run_simulation_processes_all_timesteps(
    monkeypatch,
    tmp_path,
    Simulation_config,
    Battery_config,
    Simulation_data
):
    Prepare_simulation_mocks(
        monkeypatch,
        Simulation_config,
        Battery_config
    )

    monkeypatch.chdir(tmp_path)

    Results, Output_file, Metrics = Main.run_simulation(
        Simulation_config,
        [Simulation_data],
        Battery_config,
        "LFP"
    )

    # Check number of processed timesteps
    assert len(Results) == 2

    # Check input generation and load
    assert Results["Generation"].tolist() == [10.0, 10.0]
    assert Results["Load"].tolist() == [5.0, 5.0]

    # Check delivered and unmet power
    assert Results["Delivered"].tolist() == [5.0, 5.0]
    assert Results["Unmet_load"].tolist() == [0.0, 0.0]

    # Check energy calculations
    # Two timesteps of 10 seconds each
    assert Metrics["Total_generated_energy_kWh"] == pytest.approx(
        2 * 10.0 * 10 / 3600
    )

    assert Metrics["Total_load_energy_kWh"] == pytest.approx(
        2 * 5.0 * 10 / 3600
    )

    assert Metrics["Total_delivered_energy_kWh"] == pytest.approx(
        2 * 5.0 * 10 / 3600
    )

    assert Metrics["Total_unmet_energy_kWh"] == 0.0

    # Check output files
    assert Output_file.exists()

    assert (
        tmp_path / "outputs" / "battery_expansion_events_LFP.csv"
    ).exists()


# ==========================================================
# 2. Battery and thermal results
# ==========================================================

def test_run_simulation_records_battery_and_thermal_results(
    monkeypatch,
    tmp_path,
    Simulation_config,
    Battery_config,
    Simulation_data
):
    Prepare_simulation_mocks(
        monkeypatch,
        Simulation_config,
        Battery_config
    )

    monkeypatch.chdir(tmp_path)

    Results, Output_file, Metrics = Main.run_simulation(
        Simulation_config,
        [Simulation_data],
        Battery_config,
        "LFP"
    )

    # Check battery result columns
    assert "Battery_SOC" in Results.columns
    assert "Battery_energy" in Results.columns
    assert "Battery_temperature" in Results.columns
    assert "Battery_current" in Results.columns

    # Check thermal result columns
    assert "Heat_generation" in Results.columns
    assert "Heat_loss" in Results.columns

    # Check degradation result columns
    assert "Total_degradation" in Results.columns
    assert "Battery_SOH" in Results.columns
    assert "Effective_capacity" in Results.columns

    # Check valid result ranges
    assert Results["Battery_SOC"].between(0.0, 1.0).all()
    assert Results["Battery_temperature"].notna().all()
    assert Results["Battery_SOH"].between(0.0, 1.0).all()

    # Check degradation
    assert Results["Total_degradation"].iloc[-1] == pytest.approx(0.001)

    # Check dynamic sizing metrics
    assert Metrics["Number_of_sizing_events"] == 0
    assert Metrics["Total_modules_added"] == 0


# ==========================================================
# 3. Dynamic battery sizing
# ==========================================================

def test_run_simulation_performs_dynamic_battery_expansion(
    monkeypatch,
    tmp_path,
    Simulation_config,
    Battery_config,
    Simulation_data
):
    Prepare_simulation_mocks(
        monkeypatch,
        Simulation_config,
        Battery_config
    )

    monkeypatch.chdir(tmp_path)

    Sizing_calls = []

    def Mock_expansion_sizing(**kwargs):
        Sizing_calls.append(kwargs)

        # Trigger expansion during the first timestep
        if len(Sizing_calls) == 1:
            return {
                "Additional_modules": 2,
                "New_module_count": 12,
                "New_installed_capacity": 1200.0,
                "Total_battery_mass": 7200.0,
                "Total_battery_volume": 12.0,
                "Total_thermal_capacity": 5760000.0,
                "New_autonomy": 60.0,
                "Current_autonomy": 50.0
            }

        return {
            "Additional_modules": 0,
            "New_module_count": 12,
            "New_installed_capacity": 1200.0,
            "Total_battery_mass": 7200.0,
            "Total_battery_volume": 12.0,
            "Total_thermal_capacity": 5760000.0,
            "New_autonomy": 60.0,
            "Current_autonomy": 60.0
        }

    monkeypatch.setattr(
        Main,
        "check_dynamic_sizing",
        Mock_expansion_sizing
    )

    Results, Output_file, Metrics = Main.run_simulation(
        Simulation_config,
        [Simulation_data],
        Battery_config,
        "LFP"
    )

    # Check that expansion was triggered
    assert Metrics["Number_of_sizing_events"] == 1
    assert Metrics["Total_modules_added"] == 2

    # Check updated module count and installed capacity
    assert Results["Number_of_modules"].tolist() == [12, 12]

    assert Results["Installed_capacity"].tolist() == [
        1200.0,
        1200.0
    ]

    # Check expansion event registration
    assert Results["Battery_expansion_event"].tolist() == [1, 0]

    # Check updated battery energy after expansion
    Expected_added_energy = (
        2 * 100.0 * 0.999 * 0.60
    )

    assert Results["Battery_energy"].iloc[0] == pytest.approx(
        600.0 + Expected_added_energy
    )

    # Check expansion history file
    Expansion_file = (
        tmp_path / "outputs" / "battery_expansion_events_LFP.csv"
    )

    assert Expansion_file.exists()

    Expansion_results = pd.read_csv(Expansion_file)

    assert len(Expansion_results) == 1
    assert Expansion_results["Modules_added"].iloc[0] == 2
    assert Expansion_results["Previous_module_count"].iloc[0] == 10
    assert Expansion_results["New_module_count"].iloc[0] == 12


# ==========================================================
# 4. Outage handling
# ==========================================================

def test_run_simulation_tracks_outages_and_limits(
    monkeypatch,
    tmp_path,
    Simulation_config,
    Battery_config
):
    Prepare_simulation_mocks(
        monkeypatch,
        Simulation_config,
        Battery_config
    )

    monkeypatch.chdir(tmp_path)

    # Set deliberately small limits to trigger exceedance
    Simulation_config["requirements"]["maximum_single_outage_hours"] = 0.002
    Simulation_config["requirements"]["maximum_cumulative_outage_hours"] = 0.004

    Outage_data = pd.DataFrame({
        "Time_seconds": [0, 10, 20],
        "Generation_power_kW": [0.0, 0.0, 10.0],
        "Load_power_kW": [5.0, 5.0, 5.0]
    })

    Power_balance_calls = []

    def Mock_outage_power_balance(
        Generation,
        Load,
        Battery_energy,
        Battery_throughput,
        Time_step_hours,
        Effective_battery_config
    ):
        Power_balance_calls.append(Generation)

        # First two timesteps have unmet load.
        if len(Power_balance_calls) == 1:
            Unmet_load = 2.0
        elif len(Power_balance_calls) == 2:
            Unmet_load = 1.0
        else:
            Unmet_load = 0.0

        Result = Mock_power_balance(
            Generation,
            Load,
            Battery_energy,
            Battery_throughput,
            Time_step_hours,
            Effective_battery_config
        )

        Result.update({
            "Delivered_power": Load - Unmet_load,
            "Unmet_load": Unmet_load,
            "Excess_power": 0.0,
            "Outage_cause": (
                "ENERGY_LIMITED" if Unmet_load > 0 else None
            ),
            "Energy_limited": Unmet_load > 0,
            "Power_limited": False
        })

        return Result

    monkeypatch.setattr(
        Main,
        "calculate_power_balance",
        Mock_outage_power_balance
    )

    Results, Output_file, Metrics = Main.run_simulation(
        Simulation_config,
        [Outage_data],
        Battery_config,
        "LFP"
    )

    Time_step_hours = 10 / 3600

    # Check unmet load
    assert Results["Unmet_load"].tolist() == [2.0, 1.0, 0.0]

    # Check continuous outage duration
    assert Results["Current_outage_hours"].iloc[0] == pytest.approx(
        Time_step_hours
    )

    assert Results["Current_outage_hours"].iloc[1] == pytest.approx(
        2 * Time_step_hours
    )

    # Current outage resets when there is no unmet load
    assert Results["Current_outage_hours"].iloc[2] == 0.0

    # Cumulative outage does not reset
    assert Results["Cumulative_outage_hours"].tolist() == pytest.approx([
        Time_step_hours,
        2 * Time_step_hours,
        2 * Time_step_hours
    ])

    # Check maximum continuous outage
    assert Results["Maximum_single_outage_hours"].iloc[-1] == pytest.approx(
        2 * Time_step_hours
    )

    # Check outage limit flags
    assert Results["Single_outage_limit_exceeded"].tolist() == [1, 1, 0]

    assert Results["Cumulative_outage_limit_exceeded"].tolist() == [0, 1, 1]

    # Check outage performance metrics
    assert Metrics["Total_unmet_energy_kWh"] == pytest.approx(
        3 * Time_step_hours
    )

    assert Metrics["Maximum_unmet_power_kW"] == 2.0

    assert Metrics["Energy_limited_outage_hours"] == pytest.approx(
        2 * Time_step_hours
    )


# ==========================================================
# 5. Battery limits and effective capacity
# ==========================================================

def test_run_simulation_uses_degraded_battery_capacity(
    monkeypatch,
    tmp_path,
    Simulation_config,
    Battery_config,
    Simulation_data
):
    Prepare_simulation_mocks(
        monkeypatch,
        Simulation_config,
        Battery_config
    )

    monkeypatch.chdir(tmp_path)

    Captured_capacities = []
    Captured_SOC_limits = []

    def Mock_degraded_capacity(*args, **kwargs):
        Result = Mock_degradation()

        Result.update({
            "Effective_capacity": 900.0,
            "Battery_SOH": 0.90,
            "Total_degradation": 0.10
        })

        return Result

    def Mock_capacity_power_balance(
        Generation,
        Load,
        Battery_energy,
        Battery_throughput,
        Time_step_hours,
        Effective_battery_config
    ):
        Captured_capacities.append(
            Effective_battery_config["capacity"]
        )

        Captured_SOC_limits.append((
            Effective_battery_config["min_soc"],
            Effective_battery_config["max_soc"]
        ))

        return Mock_power_balance(
            Generation,
            Load,
            Battery_energy,
            Battery_throughput,
            Time_step_hours,
            Effective_battery_config
        )

    monkeypatch.setattr(
        Main,
        "calculate_battery_degradation",
        Mock_degraded_capacity
    )

    monkeypatch.setattr(
        Main,
        "calculate_power_balance",
        Mock_capacity_power_balance
    )

    Results, Output_file, Metrics = Main.run_simulation(
        Simulation_config,
        [Simulation_data],
        Battery_config,
        "LFP"
    )

    # Check degraded capacity passed to power balance
    assert Captured_capacities == [900.0, 900.0]

    # Check SOC limits are passed unchanged
    assert Captured_SOC_limits == [
        (0.15, 0.95),
        (0.15, 0.95)
    ]

    # Check effective capacity in simulation results
    assert Results["Effective_capacity"].tolist() == [
        900.0,
        900.0
    ]

    # Check SOH and degradation
    assert Results["Battery_SOH"].tolist() == [
        0.90,
        0.90
    ]

    assert Results["Total_degradation"].tolist() == [
        0.10,
        0.10
    ]

    # The original configuration must remain unchanged
    assert Battery_config["capacity"] == 1000.0
