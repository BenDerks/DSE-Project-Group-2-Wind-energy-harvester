
import pytest
import pandas as pd

from analysis.performance_metrics import calculate_performance_metrics


@pytest.fixture
def Simulation_results():
    """Create representative simulation results."""
    return pd.DataFrame({
        "Generation": [20.0, 30.0, 10.0],
        "Load": [20.0, 20.0, 20.0],
        "Delivered": [20.0, 20.0, 15.0],
        "Unmet_load": [0.0, 0.0, 5.0],
        "Excess": [0.0, 10.0, 0.0],
    })


def test_total_energy_calculations(Simulation_results):
    """Energy totals should be calculated correctly."""
    Result = calculate_performance_metrics(
        Simulation_results,
        Time_step=60
    )

    assert Result["Total_generation"] == pytest.approx(1.0)
    assert Result["Total_load"] == pytest.approx(1.0)
    assert Result["Total_delivered"] == pytest.approx(55.0 / 60.0)
    assert Result["Total_unmet_energy"] == pytest.approx(5.0 / 60.0)
    assert Result["Total_excess_energy"] == pytest.approx(10.0 / 60.0)


def test_reliability_metrics(Simulation_results):
    """Unmet time and system availability should be calculated correctly."""
    Result = calculate_performance_metrics(
        Simulation_results,
        Time_step=60
    )

    assert Result["Unmet_time_steps"] == 1
    assert Result["Fraction_unmet_time"] == pytest.approx(1.0 / 3.0)
    assert Result["System_availability"] == pytest.approx(2.0 / 3.0)


def test_no_unmet_load():
    """A simulation without unmet load should have full availability."""
    Results = pd.DataFrame({
        "Generation": [20.0, 25.0],
        "Load": [20.0, 20.0],
        "Delivered": [20.0, 20.0],
        "Unmet_load": [0.0, 0.0],
        "Excess": [0.0, 5.0],
    })

    Result = calculate_performance_metrics(Results, Time_step=3600)

    assert Result["Total_unmet_energy"] == pytest.approx(0.0)
    assert Result["Unmet_time_steps"] == 0
    assert Result["Fraction_unmet_time"] == pytest.approx(0.0)
    assert Result["System_availability"] == pytest.approx(1.0)


def test_all_time_steps_have_unmet_load():
    """Availability should be zero when every timestep has unmet load."""
    Results = pd.DataFrame({
        "Generation": [5.0, 10.0],
        "Load": [20.0, 20.0],
        "Delivered": [5.0, 10.0],
        "Unmet_load": [15.0, 10.0],
        "Excess": [0.0, 0.0],
    })

    Result = calculate_performance_metrics(Results, Time_step=3600)

    assert Result["Unmet_time_steps"] == 2
    assert Result["Fraction_unmet_time"] == pytest.approx(1.0)
    assert Result["System_availability"] == pytest.approx(0.0)


def test_time_step_conversion_to_hours():
    """Energy calculations should convert seconds to hours correctly."""
    Results = pd.DataFrame({
        "Generation": [3600.0],
        "Load": [1800.0],
        "Delivered": [1800.0],
        "Unmet_load": [0.0],
        "Excess": [1800.0],
    })

    Result = calculate_performance_metrics(Results, Time_step=1)

    assert Result["Total_generation"] == pytest.approx(1.0)
    assert Result["Total_load"] == pytest.approx(0.5)
    assert Result["Total_delivered"] == pytest.approx(0.5)
    assert Result["Total_excess_energy"] == pytest.approx(0.5)


def test_positive_unmet_load_counts_as_outage():
    """Any positive unmet load should count as an unmet timestep."""
    Results = pd.DataFrame({
        "Generation": [20.0, 20.0, 20.0],
        "Load": [20.0, 20.0, 20.0],
        "Delivered": [20.0, 19.999, 20.0],
        "Unmet_load": [0.0, 0.001, 0.0],
        "Excess": [0.0, 0.0, 0.0],
    })

    Result = calculate_performance_metrics(Results, Time_step=60)

    assert Result["Unmet_time_steps"] == 1
    assert Result["Fraction_unmet_time"] == pytest.approx(1.0 / 3.0)


def test_missing_column_is_rejected(Simulation_results):
    """Missing required input columns should raise a KeyError."""
    Results = Simulation_results.drop(columns=["Generation"])

    with pytest.raises(KeyError):
        calculate_performance_metrics(Results, Time_step=60)
