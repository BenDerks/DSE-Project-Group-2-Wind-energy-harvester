
import sys
from pathlib import Path

import pytest
import pandas as pd

Project_Root = Path(__file__).resolve().parents[3]
Project_Model_Path = Project_Root / "EES-model"

if str(Project_Model_Path) not in sys.path:
    sys.path.insert(0, str(Project_Model_Path))

import inputs.time_series_input as time_series_input


@pytest.fixture
def Input_environment(tmp_path, monkeypatch):

    # Redirect the input loader's project root to a temporary directory.
    monkeypatch.setattr(
        time_series_input,
        "Path",
        lambda _: tmp_path / "module" / "dummy.py"
    )

    return tmp_path


def create_config(File_name="generation.csv"):

    return {
        "simulation": {
            "duration_days": 1,
            "time_step": 43200
        },
        "load": {
            "power": 5.0
        },
        "input": {
            "generation_mode": "legacy",
            "time_series_file": File_name
        }
    }


# ======================================================
# TEST 1: Correct conversion from W to kW
# ======================================================

def test_generation_is_converted_from_watts_to_kw(Input_environment):

    Data = pd.DataFrame({
        "time_s": [0, 100, 43200, 43300],
        "power_cycle_mean_W": [1000, 3000, 5000, 7000]
    })

    Data.to_csv(
        Input_environment / "generation.csv",
        index=False
    )

    Config = create_config()

    Results = list(time_series_input.load_time_series(Config))

    assert len(Results) == 1

    assert Results[0]["Generation_power_kW"].tolist() == pytest.approx(
        [2.0, 6.0]
    )


# ======================================================
# TEST 2: Correct load assignment
# ======================================================

def test_load_power_is_assigned_correctly(Input_environment):

    Data = pd.DataFrame({
        "time_s": [0, 43200],
        "power_cycle_mean_W": [1000, 2000]
    })

    Data.to_csv(
        Input_environment / "generation.csv",
        index=False
    )

    Results = list(
        time_series_input.load_time_series(create_config())
    )

    assert Results[0]["Load_power_kW"].tolist() == pytest.approx(
        [5.0, 5.0]
    )


# ======================================================
# TEST 3: Missing generation values are rejected
# ======================================================

def test_missing_generation_values_are_rejected(Input_environment):

    Data = pd.DataFrame({
        "time_s": [0, 100, 43200],
        "power_cycle_mean_W": [1000, None, 3000]
    })

    Data.to_csv(
        Input_environment / "generation.csv",
        index=False
    )

    with pytest.raises(ValueError, match="Missing power values"):
        list(
            time_series_input.load_time_series(create_config())
        )


# ======================================================
# TEST 4: Incomplete time-series coverage is rejected
# ======================================================

def test_incomplete_time_series_is_rejected(Input_environment):

    Data = pd.DataFrame({
        "time_s": [0],
        "power_cycle_mean_W": [1000]
    })

    Data.to_csv(
        Input_environment / "generation.csv",
        index=False
    )

    with pytest.raises(ValueError, match="complete simulation period"):
        list(
            time_series_input.load_time_series(create_config())
        )


# ======================================================
# TEST 5: Invalid time step is rejected
# ======================================================

@pytest.mark.parametrize("Time_step", [0, -1, 1.5])
def test_invalid_time_step_is_rejected(Input_environment, Time_step):

    Config = create_config()

    Config["simulation"]["time_step"] = Time_step

    with pytest.raises(ValueError, match="positive integer"):
        list(
            time_series_input.load_time_series(Config)
        )


# ======================================================
# TEST 6: Unsupported generation mode is rejected
# ======================================================

def test_unknown_generation_mode_is_rejected(Input_environment):

    Config = create_config()

    Config["input"]["generation_mode"] = "unknown"

    with pytest.raises(ValueError, match="Unknown generation mode"):
        list(
            time_series_input.load_time_series(Config)
        )
