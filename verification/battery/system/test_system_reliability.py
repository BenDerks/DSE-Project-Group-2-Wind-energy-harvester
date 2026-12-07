"""System-level verification of system reliability and outage tracking."""

import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[3]
EES_MODEL_PATH = PROJECT_ROOT / "EES-model"
if str(EES_MODEL_PATH) not in sys.path:
    sys.path.insert(0, str(EES_MODEL_PATH))

import main
from inputs.config_loader import load_config


def test_system_maintains_load_during_short_generation_period(
    monkeypatch,
    tmp_path
):
    Config = load_config()
    Config["simulation"]["duration_days"] = 1
    Config["simulation"]["time_step"] = 3600
    Config["load"]["power"] = 20.0
    Config["requirements"]["autonomy_hours"] = 5.0
    Config["requirements"]["maximum_single_outage_hours"] = 24.0
    Config["requirements"]["maximum_cumulative_outage_hours"] = 44.0

    Battery_config = Config["battery_configurations"]["NFPP"].copy()

    Generation_values = [0.0] * 5 + [25.0] * 19

    Data = pd.DataFrame({
        "Time_seconds": [
            Index * 3600 for Index in range(len(Generation_values))
        ],
        "Generation_power_kW": Generation_values,
        "Load_power_kW": [20.0] * len(Generation_values),
    })

    monkeypatch.setattr(
        main,
        "load_time_series",
        lambda _Config: iter([Data.copy()])
    )

    monkeypatch.chdir(tmp_path)

    Results, _Output_file, Performance_metrics = main.run_simulation(
        Config,
        iter([Data.copy()]),
        Battery_config,
        "NFPP"
    )

    assert Performance_metrics["Total_unmet_energy_kWh"] == pytest.approx(0.0)
    assert Performance_metrics["Maximum_unmet_power_kW"] == pytest.approx(0.0)

    assert Performance_metrics["Energy_limited_outage_hours"] == pytest.approx(0.0)
    assert Performance_metrics["Power_limited_outage_hours"] == pytest.approx(0.0)
    assert Performance_metrics["Generation_limited_outage_hours"] == pytest.approx(0.0)
    assert Performance_metrics["Multiple_limit_outage_hours"] == pytest.approx(0.0)

    assert Performance_metrics["Total_delivered_energy_kWh"] == pytest.approx(480.0)
    assert (Results["Unmet_load"] <= 1e-9).all()


def test_reliability_accounting_tracks_actual_outages(
    monkeypatch,
    tmp_path
):
    Config = load_config()
    Config["simulation"]["duration_days"] = 1
    Config["simulation"]["time_step"] = 3600
    Config["load"]["power"] = 20.0
    Config["requirements"]["autonomy_hours"] = 5.0
    Config["requirements"]["maximum_single_outage_hours"] = 24.0
    Config["requirements"]["maximum_cumulative_outage_hours"] = 44.0

    Battery_config = Config["battery_configurations"]["NFPP"].copy()

    # The sizing pre-pass receives a feasible generation profile.
    Sizing_data = pd.DataFrame({
        "Time_seconds": [Index * 3600 for Index in range(8)],
        "Generation_power_kW": [25.0] * 8,
        "Load_power_kW": [20.0] * 8,
    })

    # The actual simulation experiences a prolonged generation shortfall.
    Actual_data = pd.DataFrame({
        "Time_seconds": [Index * 3600 for Index in range(8)],
        "Generation_power_kW": [0.0] * 8,
        "Load_power_kW": [20.0] * 8,
    })

    monkeypatch.setattr(
        main,
        "load_time_series",
        lambda _Config: iter([Sizing_data.copy()])
    )

    monkeypatch.chdir(tmp_path)

    _Results, _Output_file, Performance_metrics = main.run_simulation(
        Config,
        iter([Actual_data.copy()]),
        Battery_config,
        "NFPP"
    )

    Expected_unmet_hours = (
        Performance_metrics["Energy_limited_outage_hours"]
        + Performance_metrics["Power_limited_outage_hours"]
        + Performance_metrics["Generation_limited_outage_hours"]
        + Performance_metrics["Multiple_limit_outage_hours"]
    )

    assert Expected_unmet_hours > 0.0
    assert Performance_metrics["Total_unmet_energy_kWh"] > 0.0
    assert Performance_metrics["Maximum_unmet_power_kW"] > 0.0