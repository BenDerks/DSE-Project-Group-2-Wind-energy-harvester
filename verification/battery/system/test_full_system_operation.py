"""System-level verification of the complete EES simulation workflow."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[3]
EES_MODEL_PATH = PROJECT_ROOT / "EES-model"
if str(EES_MODEL_PATH) not in sys.path:
    sys.path.insert(0, str(EES_MODEL_PATH))

import main
from inputs.config_loader import load_config


def _run_synthetic_system(
    monkeypatch,
    tmp_path,
    Generation_values,
    Load_power=20.0,
    Autonomy_hours=5.0,
    Initial_SOC=0.80
):
    Config = load_config()
    Config["simulation"]["duration_days"] = 1
    Config["simulation"]["time_step"] = 3600
    Config["load"]["power"] = Load_power
    Config["requirements"]["autonomy_hours"] = Autonomy_hours
    Config["requirements"]["maximum_single_outage_hours"] = 24.0
    Config["requirements"]["maximum_cumulative_outage_hours"] = 44.0

    Battery_config = Config["battery_configurations"]["NFPP"].copy()
    Battery_config["initial_soc"] = Initial_SOC

    Data = pd.DataFrame({
        "Time_seconds": [
            Index * 3600 for Index in range(len(Generation_values))
        ],
        "Generation_power_kW": Generation_values,
        "Load_power_kW": [Load_power] * len(Generation_values),
    })

    monkeypatch.setattr(
        main,
        "load_time_series",
        lambda _Config: iter([Data.copy()])
    )

    monkeypatch.chdir(tmp_path)

    return main.run_simulation(
        Config,
        iter([Data.copy()]),
        Battery_config,
        "NFPP"
    )


def test_full_system_operation_with_variable_generation(
    monkeypatch,
    tmp_path
):
    Generation_values = [25.0, 0.0, 30.0, 10.0] * 6

    Results, Output_file, Performance_metrics = _run_synthetic_system(
        monkeypatch,
        tmp_path,
        Generation_values
    )

    Required_columns = {
        "Generation",
        "Load",
        "Delivered",
        "Unmet_load",
        "Battery_charge_power",
        "Battery_discharge_power",
        "Battery_SOC",
        "Battery_temperature",
        "Battery_SOH",
    }

    assert len(Results) == len(Generation_values)
    assert Required_columns.issubset(Results.columns)
    assert Output_file.is_file()

    assert np.isfinite(
        Results.select_dtypes(include="number").to_numpy()
    ).all()

    assert Results["Battery_SOC"].between(
        0.15 - 1e-9,
        0.95 + 1e-9
    ).all()

    assert np.allclose(
        Results["Delivered"] + Results["Unmet_load"],
        Results["Load"],
        atol=1e-8
    )

    assert Performance_metrics["Total_load_energy_kWh"] == 480.0

    assert (
        Performance_metrics["Total_delivered_energy_kWh"]
        + Performance_metrics["Total_unmet_energy_kWh"]
    ) == pytest.approx(480.0)