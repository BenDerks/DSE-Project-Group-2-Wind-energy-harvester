"""System-level verification of electrical energy balance."""

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]
EES_MODEL_PATH = PROJECT_ROOT / "EES-model"
if str(EES_MODEL_PATH) not in sys.path:
    sys.path.insert(0, str(EES_MODEL_PATH))

import main
from analysis.power_balance_validation import validate_power_balance
from inputs.config_loader import load_config


def test_full_system_power_balance_closes(monkeypatch, tmp_path):
    Config = load_config()
    Config["simulation"]["duration_days"] = 1
    Config["simulation"]["time_step"] = 3600
    Config["load"]["power"] = 20.0
    Config["requirements"]["autonomy_hours"] = 5.0
    Config["requirements"]["maximum_single_outage_hours"] = 24.0
    Config["requirements"]["maximum_cumulative_outage_hours"] = 44.0

    Battery_config = Config["battery_configurations"]["NFPP"].copy()

    Generation_values = [25.0, 0.0, 30.0, 10.0] * 6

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

    _Results, Output_file, _Performance_metrics = main.run_simulation(
        Config,
        iter([Data.copy()]),
        Battery_config,
        "NFPP"
    )

    Validation = validate_power_balance(Output_file)

    assert Validation["Number_of_steps"] == len(Generation_values)
    assert Validation["Number_of_violations"] == 0
    assert Validation["Maximum_error"] <= 1e-8
    assert bool(Validation["Validation_passed"]) is True