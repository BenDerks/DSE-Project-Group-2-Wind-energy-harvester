
import pytest
import matplotlib
matplotlib.use("Agg")  # Use a non-interactive backend for testing
import pandas as pd
import matplotlib.pyplot as plt

from analysis import plot_results


# ============================================================
# FIXTURES
# ============================================================

@pytest.fixture
def Simulation_results():
    """Create representative simulation results for plotting."""

    return pd.DataFrame({
        "Time": [0, 3600, 7200, 10800],
        "Generation": [20.0, 30.0, 10.0, 25.0],
        "Load": [20.0, 20.0, 20.0, 20.0],
        "Delivered": [20.0, 20.0, 15.0, 20.0],
        "Unmet_load": [0.0, 0.0, 5.0, 0.0],
        "Excess": [0.0, 10.0, 0.0, 5.0],
        "Battery_charge_power": [0.0, 10.0, 0.0, 5.0],
        "Battery_discharge_power": [0.0, 0.0, 5.0, 0.0],
        "Battery_energy": [500.0, 510.0, 505.0, 510.0],
        "Battery_SOC": [0.50, 0.70, 0.40, 0.60],
        "Battery_throughput": [0.0, 10.0, 15.0, 20.0],
        "Equivalent_full_cycles": [0.0, 0.01, 0.02, 0.03],
        "Cycle_degradation": [0.0, 0.0001, 0.0002, 0.0003],
        "Calendar_degradation": [0.0, 0.0001, 0.0002, 0.0003],
        "Total_degradation": [0.0, 0.0002, 0.0004, 0.0006],
        "Battery_SOH": [1.0, 0.9998, 0.9996, 0.9994],
        "Effective_capacity": [1000.0, 999.8, 999.6, 999.4],
    })


@pytest.fixture
def Battery_config():
    return {
        "max_charge_power": 200.0,
        "max_discharge_power": 30.0,
        "reference_temperature": 25.0,
        "calendar_activation_energy": 47500.0,
        "cycle_activation_energy": 34000.0,
        "dod_ageing_coefficient": 4.0253,
    }


# ============================================================
# SOC TURNING POINTS
# ============================================================

def test_extract_turning_points():
    """SOC reversals should be identified correctly."""

    SOC = [0.2, 0.5, 0.3, 0.6]

    Result = plot_results._extract_turning_points(SOC)

    Expected = [0.2, 0.5, 0.3, 0.6]

    assert Result.tolist() == pytest.approx(Expected)


def test_extract_turning_points_with_monotonic_soc():
    """A monotonic SOC profile should retain its endpoints."""

    SOC = [0.2, 0.3, 0.4, 0.5]

    Result = plot_results._extract_turning_points(SOC)

    assert Result.tolist() == pytest.approx([0.2, 0.5])


def test_extract_turning_points_with_flat_soc():
    """Flat sections should be handled without errors."""

    SOC = [0.2, 0.2, 0.5]

    Result = plot_results._extract_turning_points(SOC)

    assert Result.tolist() == pytest.approx([0.2, 0.2, 0.5])


def test_extract_turning_points_removes_missing_values():
    """Missing SOC values should be removed."""

    SOC = [0.2, None, 0.5, 0.3, 0.6]

    Result = plot_results._extract_turning_points(SOC)

    assert Result.isna().sum() == 0
    assert Result.iloc[0] == pytest.approx(0.2)
    assert Result.iloc[-1] == pytest.approx(0.6)


def test_extract_turning_points_with_short_input():
    """Short input should be returned without unnecessary processing."""

    SOC = [0.2, 0.5]

    Result = plot_results._extract_turning_points(SOC)

    assert Result.tolist() == pytest.approx([0.2, 0.5])


def test_extract_turning_points_with_empty_input():
    """Empty input should return an empty series."""

    Result = plot_results._extract_turning_points([])

    assert Result.empty


# ============================================================
# EXCURSION DEPTHS
# ============================================================

def test_calculate_excursion_depths():
    """Excursion depths should equal differences between turning points."""

    SOC = [0.2, 0.5, 0.3, 0.6]

    Result = plot_results._calculate_excursion_depths(SOC)

    Expected = [0.3, 0.2, 0.3]

    assert Result.tolist() == pytest.approx(Expected)


def test_calculate_excursion_depths_monotonic_soc():
    """A monotonic SOC profile should produce one excursion."""

    SOC = [0.2, 0.3, 0.4, 0.5]

    Result = plot_results._calculate_excursion_depths(SOC)

    assert Result.tolist() == pytest.approx([0.3])


def test_calculate_excursion_depths_short_input():
    """Insufficient turning points should return an empty series."""

    SOC = [0.5]

    Result = plot_results._calculate_excursion_depths(SOC)

    assert Result.empty


# ============================================================
# ARRHENIUS MULTIPLIER
# ============================================================

def test_arrhenius_multiplier_at_reference_temperature():
    """The multiplier should equal one at reference temperature."""

    Result = plot_results._arrhenius_multiplier(
        Temperature_C=25.0,
        Reference_temperature_C=25.0,
        Activation_energy=47500.0,
    )

    assert Result == pytest.approx(1.0)


def test_arrhenius_multiplier_above_reference_temperature():
    """Higher temperatures should increase the multiplier."""

    Result = plot_results._arrhenius_multiplier(
        Temperature_C=35.0,
        Reference_temperature_C=25.0,
        Activation_energy=47500.0,
    )

    assert Result > 1.0


def test_arrhenius_multiplier_below_reference_temperature():
    """Lower temperatures should decrease the multiplier."""

    Result = plot_results._arrhenius_multiplier(
        Temperature_C=15.0,
        Reference_temperature_C=25.0,
        Activation_energy=47500.0,
    )

    assert 0.0 < Result < 1.0


def test_arrhenius_multiplier_zero_activation_energy():
    """Zero activation energy should produce a multiplier of one."""

    Result = plot_results._arrhenius_multiplier(
        Temperature_C=35.0,
        Reference_temperature_C=25.0,
        Activation_energy=0.0,
    )

    assert Result == pytest.approx(1.0)


@pytest.mark.parametrize(
    "Temperature_C, Reference_temperature_C",
    [
        (-273.15, 25.0),
        (25.0, -273.15),
        (-300.0, 25.0),
    ],
)
def test_arrhenius_multiplier_rejects_absolute_zero_or_lower(
    Temperature_C, Reference_temperature_C
):
    """Temperatures at or below absolute zero should raise an error."""

    with pytest.raises(ValueError):
        plot_results._arrhenius_multiplier(
            Temperature_C,
            Reference_temperature_C,
            47500.0,
        )


# ============================================================
# PLOT SAVING
# ============================================================

def test_save_plot_creates_png_file(tmp_path):
    """A plot should be saved as a PNG file."""

    Figure, Axes = plt.subplots()
    Axes.plot([0, 1], [0, 1])

    plot_results._save_plot(
        Figure,
        "test_plot.png",
        tmp_path,
    )

    Output_file = tmp_path / "test_plot.png"

    assert Output_file.exists()
    assert Output_file.stat().st_size > 0
    assert not plt.fignum_exists(Figure.number)


# ============================================================
# GENERATE PLOTS
# ============================================================

def test_generate_plots_rejects_empty_results():
    """Empty results should raise a ValueError."""

    with pytest.raises(ValueError, match="Results dataframe is empty"):
        plot_results.generate_plots(pd.DataFrame())


def test_generate_plots_rejects_none_results():
    """None should raise a ValueError."""

    with pytest.raises(ValueError, match="Results dataframe is empty"):
        plot_results.generate_plots(None)


def test_generate_plots_rejects_missing_columns(Simulation_results):
    """Missing required columns should raise a ValueError."""

    Results = Simulation_results.drop(columns=["Battery_SOC"])

    with pytest.raises(ValueError, match="Missing columns required"):
        plot_results.generate_plots(Results)


def test_generate_plots_creates_expected_plots(
    Simulation_results, tmp_path, monkeypatch
):
    """The standard diagnostic plots should be generated."""

    Saved_plots = []

    def Mock_save_plot(Figure, Plot_name, Plot_directory):
        Saved_plots.append(Plot_name)
        plt.close(Figure)

    monkeypatch.setattr(
        plot_results,
        "_save_plot",
        Mock_save_plot,
    )

    plot_results.generate_plots(
        Simulation_results,
        Plot_directory=tmp_path,
    )

    assert "01_power_balance.png" in Saved_plots
    assert "02_soc.png" in Saved_plots
    assert "04_energy_capacity.png" in Saved_plots
    assert "07_charge_discharge_power.png" in Saved_plots
    assert "17_soc_excursions.png" in Saved_plots

    assert len(Saved_plots) == 15


def test_generate_plots_uses_technology_prefix(
    Simulation_results, tmp_path, monkeypatch
):
    """Technology names should be included in plot filenames."""

    Saved_plots = []

    def Mock_save_plot(Figure, Plot_name, Plot_directory):
        Saved_plots.append(Plot_name)
        plt.close(Figure)

    monkeypatch.setattr(
        plot_results,
        "_save_plot",
        Mock_save_plot,
    )

    plot_results.generate_plots(
        Simulation_results,
        Technology="LFP",
        Plot_directory=tmp_path,
    )

    assert "LFP_01_power_balance.png" in Saved_plots
    assert "LFP_02_soc.png" in Saved_plots


def test_generate_plots_creates_output_directory(
    Simulation_results, tmp_path, monkeypatch
):
    """The output directory should be created if it does not exist."""

    Output_directory = tmp_path / "plots" / "LFP"

    def Mock_save_plot(Figure, Plot_name, Plot_directory):
        plt.close(Figure)

    monkeypatch.setattr(
        plot_results,
        "_save_plot",
        Mock_save_plot,
    )

    plot_results.generate_plots(
        Simulation_results,
        Plot_directory=Output_directory,
    )

    assert Output_directory.exists()


def test_generate_plots_with_battery_configuration(
    Simulation_results, Battery_config, tmp_path, monkeypatch
):
    """Battery configuration should enable additional diagnostic plots."""

    Saved_plots = []

    def Mock_save_plot(Figure, Plot_name, Plot_directory):
        Saved_plots.append(Plot_name)
        plt.close(Figure)

    monkeypatch.setattr(
        plot_results,
        "_save_plot",
        Mock_save_plot,
    )

    plot_results.generate_plots(
        Simulation_results,
        Battery_config=Battery_config,
        Plot_directory=tmp_path,
    )

    assert "11_power_limit_utilisation.png" in Saved_plots
    assert "15_calendar_temperature_sensitivity.png" in Saved_plots
    assert "16_cycle_temperature_sensitivity.png" in Saved_plots
    assert "21_exploratory_dod_multiplier.png" in Saved_plots
