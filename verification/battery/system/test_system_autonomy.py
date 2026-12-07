"""System-level verification of battery autonomy during a grid-free period."""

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


def test_system_supplies_load_for_required_autonomy_period(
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

    Autonomy_hours = 5

    Data = pd.DataFrame({
        "Time_seconds": [
            Index * 3600 for Index in range(Autonomy_hours)
        ],
        "Generation_power_kW": [0.0] * Autonomy_hours,
        "Load_power_kW": [20.0] * Autonomy_hours,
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

    assert len(Results) == Autonomy_hours

    assert Performance_metrics["Total_delivered_energy_kWh"] == pytest.approx(
        20.0 * Autonomy_hours
    )

    assert Performance_metrics["Total_battery_discharge_energy_kWh"] == pytest.approx(
        20.0 * Autonomy_hours
    )

    assert Performance_metrics["Total_unmet_energy_kWh"] == pytest.approx(0.0)

    assert Results["Battery_SOC"].min() >= (
        Battery_config["min_soc"] - 1e-9
    )

    assert Results["Available_autonomy"].min() >= (
        Config["requirements"]["autonomy_hours"]
    )