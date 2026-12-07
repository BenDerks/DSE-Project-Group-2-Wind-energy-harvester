
import pytest
import pandas as pd

from analysis.power_balance_validation import validate_power_balance


@pytest.fixture
def Valid_power_balance_data():
    """Create data with a perfectly conserved power balance."""
    return pd.DataFrame({
        "Generation": [20.0, 30.0, 10.0, 15.0],
        "Battery_discharge_power": [0.0, 0.0, 10.0, 5.0],
        "Delivered": [20.0, 20.0, 20.0, 20.0],
        "Battery_charge_power": [0.0, 10.0, 0.0, 0.0],
        "Excess": [0.0, 0.0, 0.0, 0.0],
    })


def test_perfect_power_balance_passes(
    tmp_path, Valid_power_balance_data
):
    """A perfectly conserved power balance should pass."""
    Output_file = tmp_path / "power_balance.csv"
    Valid_power_balance_data.to_csv(Output_file, index=False)

    Result = validate_power_balance(Output_file)

    assert Result["Validation_passed"] is True
    assert Result["Maximum_error"] == pytest.approx(0.0)
    assert Result["Mean_absolute_error"] == pytest.approx(0.0)
    assert Result["Number_of_steps"] == 4
    assert Result["Number_of_violations"] == 0


def test_small_error_within_tolerance_passes(
    tmp_path, Valid_power_balance_data
):
    """An error smaller than the tolerance should pass."""
    Valid_power_balance_data.loc[0, "Generation"] += 1e-9

    Output_file = tmp_path / "power_balance.csv"
    Valid_power_balance_data.to_csv(Output_file, index=False)

    Result = validate_power_balance(
        Output_file,
        Tolerance=1e-8
    )

    assert Result["Validation_passed"] is True
    assert Result["Number_of_violations"] == 0


def test_error_above_tolerance_fails(
    tmp_path, Valid_power_balance_data
):
    """An error exceeding the tolerance should fail."""
    Valid_power_balance_data.loc[0, "Generation"] += 1e-5

    Output_file = tmp_path / "power_balance.csv"
    Valid_power_balance_data.to_csv(Output_file, index=False)

    Result = validate_power_balance(
        Output_file,
        Tolerance=1e-8
    )

    assert Result["Validation_passed"] is False
    assert Result["Number_of_violations"] == 1


def test_error_exactly_at_tolerance_passes(
    tmp_path, Valid_power_balance_data
):
    """An error equal to the tolerance should not count as a violation."""
    Valid_power_balance_data.loc[0, "Generation"] += 1e-6

    Output_file = tmp_path / "power_balance.csv"
    Valid_power_balance_data.to_csv(Output_file, index=False)

    Result = validate_power_balance(
        Output_file,
        Tolerance=1e-6
    )

    assert Result["Validation_passed"] is True
    assert Result["Number_of_violations"] == 0


def test_maximum_error_is_calculated_correctly(
    tmp_path, Valid_power_balance_data
):
    """The maximum absolute balance error should be reported."""
    Valid_power_balance_data.loc[0, "Generation"] += 0.01
    Valid_power_balance_data.loc[1, "Generation"] += 0.03
    Valid_power_balance_data.loc[2, "Generation"] -= 0.02

    Output_file = tmp_path / "power_balance.csv"
    Valid_power_balance_data.to_csv(Output_file, index=False)

    Result = validate_power_balance(
        Output_file,
        Tolerance=1.0
    )

    assert Result["Maximum_error"] == pytest.approx(0.03)


def test_mean_absolute_error_is_calculated_correctly(
    tmp_path, Valid_power_balance_data
):
    """The mean absolute error should include every timestep."""
    Valid_power_balance_data.loc[0, "Generation"] += 0.01
    Valid_power_balance_data.loc[1, "Generation"] += 0.03
    Valid_power_balance_data.loc[2, "Generation"] -= 0.02

    Output_file = tmp_path / "power_balance.csv"
    Valid_power_balance_data.to_csv(Output_file, index=False)

    Result = validate_power_balance(
        Output_file,
        Tolerance=1.0
    )

    Expected_mean = (0.01 + 0.03 + 0.02 + 0.0) / 4

    assert Result["Mean_absolute_error"] == pytest.approx(
        Expected_mean
    )


def test_number_of_violations_is_counted_correctly(
    tmp_path, Valid_power_balance_data
):
    """Every timestep exceeding the tolerance should be counted."""
    Valid_power_balance_data.loc[0, "Generation"] += 0.01
    Valid_power_balance_data.loc[1, "Generation"] += 0.02
    Valid_power_balance_data.loc[2, "Generation"] += 0.03

    Output_file = tmp_path / "power_balance.csv"
    Valid_power_balance_data.to_csv(Output_file, index=False)

    Result = validate_power_balance(
        Output_file,
        Tolerance=1e-4
    )

    assert Result["Number_of_violations"] == 3
    assert Result["Validation_passed"] is False


def test_multiple_csv_chunks_are_processed_correctly(
    tmp_path, Valid_power_balance_data
):
    """All rows should be processed when chunking is enabled."""
    Data = pd.concat(
        [Valid_power_balance_data] * 3,
        ignore_index=True
    )

    Output_file = tmp_path / "power_balance.csv"
    Data.to_csv(Output_file, index=False)

    Result = validate_power_balance(
        Output_file,
        Chunk_size=2
    )

    assert Result["Number_of_steps"] == 12
    assert Result["Number_of_violations"] == 0
    assert Result["Validation_passed"] is True


def test_missing_columns_are_rejected(
    tmp_path, Valid_power_balance_data
):
    """The validation should reject incomplete CSV files."""
    Data = Valid_power_balance_data.drop(
        columns=["Excess"]
    )

    Output_file = tmp_path / "power_balance.csv"
    Data.to_csv(Output_file, index=False)

    with pytest.raises(ValueError):
        validate_power_balance(Output_file)


def test_nan_values_are_rejected(
    tmp_path, Valid_power_balance_data
):
    """NaN values must not result in a false validation pass."""
    Valid_power_balance_data.loc[0, "Generation"] = float("nan")

    Output_file = tmp_path / "power_balance.csv"
    Valid_power_balance_data.to_csv(Output_file, index=False)

    with pytest.raises(ValueError):
        validate_power_balance(Output_file)


def test_infinite_values_are_rejected(
    tmp_path, Valid_power_balance_data
):
    """Infinite values must not be accepted as valid power data."""
    Valid_power_balance_data.loc[0, "Generation"] = float("inf")

    Output_file = tmp_path / "power_balance.csv"
    Valid_power_balance_data.to_csv(Output_file, index=False)

    with pytest.raises(ValueError):
        validate_power_balance(Output_file)


def test_empty_csv_is_rejected(tmp_path):
    """An empty dataset should not automatically pass validation."""
    Output_file = tmp_path / "power_balance.csv"

    pd.DataFrame(columns=[
        "Generation",
        "Battery_discharge_power",
        "Delivered",
        "Battery_charge_power",
        "Excess",
    ]).to_csv(Output_file, index=False)

    with pytest.raises(ValueError):
        validate_power_balance(Output_file)
