
import sys
import math
from pathlib import Path

import pytest
import pandas as pd
import numpy as np

Project_Root = Path(__file__).resolve().parents[3]
Project_Model_Path = Project_Root / "EES-model"

if str(Project_Model_Path) not in sys.path:
    sys.path.insert(0, str(Project_Model_Path))

import main as simulation_main


@pytest.fixture
def Simulation_results(tmp_path, monkeypatch):

    # --------------------------------------------------
    # Battery configuration
    # --------------------------------------------------

    Battery_config = {
        "capacity": 10.0,
        "max_charge_power": 5.0,
        "max_discharge_power": 5.0,
        "initial_soc": 0.50,

        "min_soc": 0.15,
        "max_soc": 0.95,

        "charge_efficiency": 0.90,
        "discharge_efficiency": 0.90,

        "initial_internal_resistance": 0.01,

        "module_capacity": 10.0,
        "specific_energy": 0.10,
        "volumetric_energy_density": 0.10,
        "specific_heat_capacity": 900.0,

        "effective_heat_transfer_area_air": 1.0,
        "effective_heat_transfer_area_water": 1.0,

        "cycle_degradation_per_efc": 1e-4,
        "calendar_degradation_per_day": 2e-5,

        "reference_temperature": 25.0,
        "calendar_activation_energy": 47500.0,
        "cycle_activation_energy": 34000.0,

        "soc_ageing_coefficient": 1.0
    }

    # --------------------------------------------------
    # Simulation configuration
    # --------------------------------------------------

    Config = {
        "simulation": {
            "duration_days": 1,
            "time_step": 60
        },

        "thermal": {
            "cooling_medium": "air",
            "ambient_temperature": 25.0,
            "heat_transfer_coefficient_air": 10.0,
            "heat_transfer_coefficient_water": 500.0
        },

        "battery": {
            "capacity": 10.0,
            "max_charge_power": 5.0,
            "max_discharge_power": 5.0,
            "initial_soc": 0.50,
            "initial_temperature": 25.0,
            "dc_bus_voltage": 400.0
        },

        "load": {
            "power": 2.0
        },

        "requirements": {
            "autonomy_hours": 1.0,
            "maximum_single_outage_hours": 24.0,
            "maximum_cumulative_outage_hours": 44.0
        },

        "input": {
            "generation_mode": "legacy",
            "time_series_file": "dummy.csv"
        }
    }

    # --------------------------------------------------
    # Small test dataset
    # --------------------------------------------------

    Data = pd.DataFrame({
        "Time_seconds": [0, 60, 120, 180],
        "Generation_power_kW": [4.0, 0.0, 4.0, 0.0],
        "Load_power_kW": [2.0, 2.0, 2.0, 2.0]
    })

    # The sizing pre-pass requires a fresh data iterator.
    # Replace the input loader with our controlled test dataset.
    monkeypatch.setattr(
        simulation_main,
        "load_time_series",
        lambda Config: iter([Data.copy()])
    )

    # Keep generated output files inside pytest's temporary folder.
    monkeypatch.chdir(tmp_path)

    # --------------------------------------------------
    # Run the actual simulation
    # --------------------------------------------------

    Results, Output_file, Performance_metrics = (
        simulation_main.run_simulation(
            Config,
            iter([Data.copy()]),
            Battery_config,
            "TEST"
        )
    )

    return Results, Performance_metrics, Battery_config


# ======================================================
# TEST 1: Simulation execution
# ======================================================

def test_full_simulation_runs_successfully(Simulation_results):

    Results, Performance_metrics, Battery_config = Simulation_results

    assert len(Results) == 4

    assert "Battery_SOC" in Results.columns
    assert "Battery_energy" in Results.columns
    assert "Battery_temperature" in Results.columns
    assert "Battery_SOH" in Results.columns
    assert "Total_degradation" in Results.columns
    assert "Effective_capacity" in Results.columns


# ======================================================
# TEST 2: SOC remains within operating limits
# ======================================================

def test_soc_remains_within_operating_limits(Simulation_results):

    Results, Performance_metrics, Battery_config = Simulation_results

    assert (
        Results["Battery_SOC"] >= Battery_config["min_soc"]
    ).all()

    assert (
        Results["Battery_SOC"] <= Battery_config["max_soc"]
    ).all()


# ======================================================
# TEST 3: Degradation and SOH consistency
# ======================================================

def test_degradation_and_soh_are_consistent(Simulation_results):

    Results, Performance_metrics, Battery_config = Simulation_results

    assert (
        Results["Total_degradation"].diff().dropna() >= -1e-12
    ).all()

    assert (
        Results["Battery_SOH"].diff().dropna() <= 1e-12
    ).all()

    assert (Results["Battery_SOH"] <= 1.0).all()

    assert (Results["Battery_SOH"] > 0.0).all()

    Expected_effective_capacity = (
        Results["Installed_capacity"] *
        Results["Battery_SOH"]
    )

    assert np.allclose(
        Results["Effective_capacity"],
        Expected_effective_capacity
    )


# ======================================================
# TEST 4: Thermal model remains physically valid
# ======================================================

def test_thermal_outputs_remain_valid(Simulation_results):

    Results, Performance_metrics, Battery_config = Simulation_results

    assert np.isfinite(
        Results["Battery_temperature"]
    ).all()

    assert (
        Results["Battery_temperature"] > -273.15
    ).all()

    assert (
        Results["Heat_generation"] >= 0.0
    ).all()

    assert (
        Results["Battery_current"] >= 0.0
    ).all()


# ======================================================
# TEST 5: Electrical power balance
# ======================================================

def test_power_balance_is_preserved(Simulation_results):

    Results, Performance_metrics, Battery_config = Simulation_results

    # Delivered power plus unmet load must equal the load.
    assert np.allclose(
        Results["Delivered"] + Results["Unmet_load"],
        Results["Load"],
        atol=1e-9
    )

    # Generation must be accounted for by direct load,
    # battery charging and remaining excess generation.
    Direct_generation = np.minimum(
        Results["Generation"],
        Results["Load"]
    )

    assert np.allclose(
        Results["Generation"],
        Direct_generation
        + Results["Battery_charge_power"]
        + Results["Excess"],
        atol=1e-9
    )


# ======================================================
# TEST 6: Simulation outputs contain no invalid values
# ======================================================

def test_simulation_has_no_nan_or_infinite_values(Simulation_results):

    Results, Performance_metrics, Battery_config = Simulation_results

    Numeric_results = Results.select_dtypes(include="number")

    assert np.isfinite(Numeric_results.to_numpy()).all()

    for Value in Performance_metrics.values():
        assert math.isfinite(Value)
