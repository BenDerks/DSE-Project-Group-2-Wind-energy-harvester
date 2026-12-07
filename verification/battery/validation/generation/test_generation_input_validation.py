"""
Generation input-processing tests for the EES model.

These tests exercise inputs.time_series_input.load_time_series using small,
synthetic CSV files with known values. They check the processing of generation
profiles; they do NOT validate the physical accuracy of the upstream wind or
solar generation model.

Run from the EES-model project root:
    python -m pytest validation/generation/test_generation_input_validation.py -v
"""

import pandas as pd
import pytest

import inputs.time_series_input as time_series_input


@pytest.fixture
def project_root(tmp_path, monkeypatch):
    """Create an isolated miniature project and point the loader to it."""
    Root = tmp_path / "EES-model"
    Inputs_dir = Root / "inputs"
    Data_dir = Inputs_dir / "data"
    Data_dir.mkdir(parents=True)

    # load_time_series derives the project root from this module's __file__.
    Fake_module_file = Inputs_dir / "time_series_input.py"
    monkeypatch.setattr(time_series_input, "__file__", str(Fake_module_file))

    return Root


def make_config(
    Generation_mode,
    Time_step=2,
    Duration_seconds=86400,
    Load_power=20.0,
    **Input_files,
):
    """Build the minimum configuration required by load_time_series."""
    Input = {"generation_mode": Generation_mode}
    Input.update(Input_files)

    return {
        "input": Input,
        "simulation": {
            # Keep whole-day durations as integers, matching the TOML configuration.
            "duration_days": Duration_seconds // 86400,
            "time_step": Time_step,
        },
        "load": {"power": Load_power},
    }


def write_csv(project_root, File_name, Data):
    """Write a synthetic generation dataset to inputs/data."""
    File_path = project_root / "inputs" / "data" / File_name
    pd.DataFrame(Data).to_csv(File_path, index=False)
    return File_path


def collect_output(Config):
    """Collect all yielded simulation chunks into one DataFrame."""
    return pd.concat(
        list(time_series_input.load_time_series(Config)),
        ignore_index=True,
    )


def test_wind_generation_is_converted_and_averaged_per_time_bin(project_root):
    write_csv(
        project_root,
        "wind.csv",
        {
            "time_s": [0, 1, 43200, 43201],
            "power_W": [1000, 3000, 5000, 7000],
        },
    )

    Config = make_config(
        "wind",
        Time_step=43200,
        wind_time_series_file="inputs/data/wind.csv",
    )

    Result = collect_output(Config)

    assert Result["Time_seconds"].tolist() == [0, 43200]
    assert Result["Wind_power_kW"].tolist() == pytest.approx([2.0, 6.0])
    assert Result["Generation_power_kW"].tolist() == pytest.approx([2.0, 6.0])
    assert Result["Load_power_kW"].tolist() == [20.0, 20.0]


def test_wind_and_solar_generation_are_added_and_kept_separate(project_root):
    write_csv(
        project_root,
        "wind.csv",
        {
            "time_s": [0, 1, 43200, 43201],
            "power_W": [1000, 3000, 5000, 7000],
        },
    )
    write_csv(
        project_root,
        "solar.csv",
        {
            "time_s": [0, 1, 43200, 43201],
            "power_W": [500, 1500, 2500, 3500],
        },
    )

    Config = make_config(
        "wind_solar",
        Time_step=43200,
        wind_time_series_file="inputs/data/wind.csv",
        solar_time_series_file="inputs/data/solar.csv",
    )

    Result = collect_output(Config)

    assert Result["Wind_power_kW"].tolist() == pytest.approx([2.0, 6.0])
    assert Result["Solar_power_kW"].tolist() == pytest.approx([1.0, 3.0])
    assert Result["Wind_Solar_power_kW"].tolist() == pytest.approx([3.0, 9.0])
    assert Result["Generation_power_kW"].tolist() == pytest.approx([3.0, 9.0])


def test_solar_mode_loads_solar_profile(project_root):
    write_csv(
        project_root,
        "solar.csv",
        {
            "time_s": [0, 1, 43200, 43201],
            "power_W": [2000, 4000, 6000, 8000],
        },
    )

    Config = make_config(
        "solar",
        Time_step=43200,
        solar_time_series_file="inputs/data/solar.csv",
    )

    Result = collect_output(Config)

    assert Result["Solar_power_kW"].tolist() == pytest.approx([3.0, 7.0])
    assert Result["Generation_power_kW"].tolist() == pytest.approx([3.0, 7.0])


def test_legacy_mode_uses_legacy_power_column(project_root):
    write_csv(
        project_root,
        "legacy.csv",
        {
            "time_s": [0, 1, 43200, 43201],
            "power_cycle_mean_W": [10000, 20000, 30000, 40000],
        },
    )

    Config = make_config(
        "legacy",
        Time_step=43200,
        time_series_file="inputs/data/legacy.csv",
    )

    Result = collect_output(Config)

    assert Result["Generation_power_kW"].tolist() == pytest.approx([15.0, 35.0])
    assert "Wind_power_kW" not in Result.columns
    assert "Solar_power_kW" not in Result.columns


def test_missing_generation_file_raises_file_not_found_error(project_root):
    Config = make_config(
        "wind",
        Time_step=43200,
        wind_time_series_file="inputs/data/does_not_exist.csv",
    )

    with pytest.raises(FileNotFoundError, match="wind dataset not found"):
        collect_output(Config)


@pytest.mark.parametrize(
    ("Column", "Values", "Expected_message"),
    [
        ("time_s", [0, None, 43200, 43201], "Missing time values"),
        ("power_W", [1000, None, 5000, 7000], "Missing power values"),
    ],
)
def test_missing_time_or_power_values_are_rejected(
    project_root, Column, Values, Expected_message
):
    Data = {
        "time_s": [0, 1, 43200, 43201],
        "power_W": [1000, 3000, 5000, 7000],
    }
    Data[Column] = Values
    write_csv(project_root, "wind.csv", Data)

    Config = make_config(
        "wind",
        Time_step=43200,
        wind_time_series_file="inputs/data/wind.csv",
    )

    with pytest.raises(ValueError, match=Expected_message):
        collect_output(Config)


def test_incomplete_generation_coverage_is_rejected(project_root):
    # No measurement falls into time bin 1 (the interval from 2 to <4 s).
    write_csv(
        project_root,
        "wind.csv",
        {
            "time_s": [0, 1],
            "power_W": [1000, 3000],
        },
    )

    Config = make_config(
        "wind",
        Time_step=86400,
        Duration_seconds=172800,
        wind_time_series_file="inputs/data/wind.csv",
    )

    with pytest.raises(ValueError, match="does not cover the complete simulation period"):
        collect_output(Config)


def test_unknown_generation_mode_is_rejected():
    Config = make_config("unsupported")

    with pytest.raises(ValueError, match="Unknown generation mode"):
        collect_output(Config)


def test_non_positive_time_step_is_rejected():
    Config = make_config(
        "wind",
        Time_step=0,
        wind_time_series_file="inputs/data/wind.csv",
    )

    with pytest.raises(ValueError, match="positive integer"):
        collect_output(Config)


def test_non_integer_time_step_is_rejected():
    Config = make_config(
        "wind",
        Time_step=2.5,
        wind_time_series_file="inputs/data/wind.csv",
    )

    with pytest.raises(ValueError, match="positive integer"):
        collect_output(Config)


def test_simulation_duration_must_be_divisible_by_time_step():
    Config = make_config(
        "wind",
        Time_step=30000,
        Duration_seconds=86400,
        wind_time_series_file="inputs/data/wind.csv",
    )

    with pytest.raises(ValueError, match="divisible by time_step"):
        collect_output(Config)
