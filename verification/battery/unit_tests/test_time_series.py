
import pytest

from simulation.time_series import calculate_simulation_steps


@pytest.mark.parametrize(
    "Duration_days, Time_step, Expected_steps",
    [
        (1, 1, 86400),
        (1, 10, 8640),
        (1, 60, 1440),
        (7, 10, 60480),
        (30, 60, 43200),
        (90, 10, 777600),
        (180, 1, 15552000),
    ],
)
def test_calculate_simulation_steps(
    Duration_days, Time_step, Expected_steps
):
    """Simulation steps should be calculated correctly."""

    Config = {
        "simulation": {
            "duration_days": Duration_days,
            "time_step": Time_step,
        }
    }

    Result = calculate_simulation_steps(Config)

    assert Result == Expected_steps


def test_result_is_integer():
    """The number of simulation steps should be an integer."""

    Config = {
        "simulation": {
            "duration_days": 90,
            "time_step": 10,
        }
    }

    Result = calculate_simulation_steps(Config)

    assert isinstance(Result, int)


def test_missing_simulation_section_raises_error():
    """A missing simulation section should raise a KeyError."""

    Config = {}

    with pytest.raises(KeyError):
        calculate_simulation_steps(Config)


def test_missing_duration_days_raises_error():
    """A missing duration_days parameter should raise a KeyError."""

    Config = {
        "simulation": {
            "time_step": 10,
        }
    }

    with pytest.raises(KeyError):
        calculate_simulation_steps(Config)


def test_missing_time_step_raises_error():
    """A missing time_step parameter should raise a KeyError."""

    Config = {
        "simulation": {
            "duration_days": 90,
        }
    }

    with pytest.raises(KeyError):
        calculate_simulation_steps(Config)


def test_zero_time_step_raises_error():
    """A zero time step should raise a ZeroDivisionError."""

    Config = {
        "simulation": {
            "duration_days": 90,
            "time_step": 0,
        }
    }

    with pytest.raises(ZeroDivisionError):
        calculate_simulation_steps(Config)
