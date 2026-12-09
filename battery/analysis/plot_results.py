from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd


def _save_plot(Figure, Plot_name, Plot_directory):
    import os
    import tempfile

    Plot_directory = Path(Plot_directory)
    Plot_directory.mkdir(parents=True, exist_ok=True)

    Output_path = Plot_directory / Plot_name

    try:
        Figure.tight_layout()

        Figure.savefig(
            str(Output_path),
            dpi=300,
            bbox_inches="tight",
            format="png",
        )

    except OSError as Error:

        print(f"Direct save failed for {Output_path}")
        print(f"Error: {Error}")
        print("Attempting temporary-file save...")

        try:
            with tempfile.NamedTemporaryFile(
                suffix=".png",
                dir=Plot_directory,
                delete=False,
            ) as Temporary_file:

                Temporary_path = Path(Temporary_file.name)

            Figure.savefig(
                str(Temporary_path),
                dpi=300,
                bbox_inches="tight",
                format="png",
            )

            os.replace(Temporary_path, Output_path)

        except Exception as Second_error:

            print(f"Temporary save also failed: {Second_error}")
            raise

    finally:
        plt.close(Figure)
    
def _extract_turning_points(SOC):
    """
    Extract SOC turning points using a simple reversal-based approach.

    This is NOT a full ASTM rainflow implementation.
    It is intended for exploratory DoD diagnostics only.
    """
    SOC = pd.Series(SOC).dropna().reset_index(drop=True)

    if len(SOC) < 3:
        return SOC

    Differences = SOC.diff().dropna()
    Signs = Differences.apply(lambda Value: 1 if Value > 0 else (-1 if Value < 0 else 0))

    Turning_indices = [0]

    for Index in range(1, len(Signs)):
        if Signs.iloc[Index] != Signs.iloc[Index - 1]:
            Turning_indices.append(Index)

    Turning_indices.append(len(SOC) - 1)

    Turning_indices = sorted(set(Turning_indices))
    return SOC.iloc[Turning_indices].reset_index(drop=True)


def _calculate_excursion_depths(SOC):
    """
    Calculate consecutive SOC excursions from extracted turning points.

    These excursions are useful for preliminary DoD visualisation.
    They are not rainflow-counted cycle depths.
    """
    Turning_points = _extract_turning_points(SOC)

    if len(Turning_points) < 2:
        return pd.Series(dtype=float)

    Depths = Turning_points.diff().abs().dropna()
    return Depths.reset_index(drop=True)


def _arrhenius_multiplier(Temperature_C, Reference_temperature_C, Activation_energy):
    """
    Calculate the Arrhenius temperature multiplier.

    Temperatures are supplied in Celsius and converted internally to Kelvin.
    """
    import numpy as np

    Gas_constant = 8.314

    Temperature_K = Temperature_C + 273.15
    Reference_temperature_K = Reference_temperature_C + 273.15

    if Temperature_K <= 0 or Reference_temperature_K <= 0:
        raise ValueError("Temperature must be above absolute zero.")

    return np.exp(
        Activation_energy / Gas_constant
        * (1.0 / Reference_temperature_K - 1.0 / Temperature_K)
    )


def generate_plots(
    Results,
    Technology=None,
    Plot_directory=None,
    Battery_config=None,
):
    """Generate battery performance and diagnostic plots for one technology."""
    if Results is None or Results.empty:
        raise ValueError("Results dataframe is empty; cannot generate plots.")

    Required_columns = [
        "Time", "Generation", "Load", "Delivered", "Unmet_load", "Excess",
        "Battery_charge_power", "Battery_discharge_power", "Battery_energy",
        "Battery_SOC", "Battery_throughput", "Equivalent_full_cycles",
        "Cycle_degradation", "Calendar_degradation", "Total_degradation",
        "Battery_SOH", "Effective_capacity"
    ]
    Missing_columns = [Column for Column in Required_columns if Column not in Results.columns]
    if Missing_columns:
        raise ValueError(f"Missing columns required for plotting: {Missing_columns}")

    if Plot_directory is None:
        Plot_directory = Path("outputs") / "plots"
    else:
        Plot_directory = Path(Plot_directory)    
    Plot_directory.mkdir(parents=True, exist_ok=True)

    Time_hours = Results["Time"] / 3600.0
    Plot_prefix = f"{Technology}_" if Technology else ""

    # 1. Power balance
    Figure, Axes = plt.subplots(figsize=(14, 6))
    Axes.plot(Time_hours, Results["Generation"], label="Generation", linewidth=1)
    Axes.plot(Time_hours, Results["Load"], label="Load", linewidth=1)
    Axes.plot(Time_hours, Results["Delivered"], label="Delivered", linewidth=1)
    Axes.plot(Time_hours, Results["Battery_charge_power"], label="Battery charge", linewidth=1)
    Axes.plot(Time_hours, Results["Battery_discharge_power"], label="Battery discharge", linewidth=1)
    Axes.set(title="Power balance", xlabel="Time (hours)", ylabel="Power (kW)")
    Axes.grid(True, alpha=0.3); Axes.legend()
    _save_plot(Figure, Plot_prefix + "01_power_balance.png", Plot_directory)

    # 2. State of charge
    Figure, Axes = plt.subplots(figsize=(14, 5))
    Axes.plot(Time_hours, Results["Battery_SOC"] * 100, label="SOC", linewidth=1)
    Axes.set(title="Battery state of charge", xlabel="Time (hours)", ylabel="SOC (%)")
    Axes.grid(True, alpha=0.3); Axes.legend()
    _save_plot(Figure, Plot_prefix + "02_soc.png", Plot_directory)

    # 3. Unmet power and cumulative unmet energy (sampled approximation)
    Sample_interval_hours = (Results["Time"].diff().dropna().median() / 3600.0)
    if pd.isna(Sample_interval_hours) or Sample_interval_hours <= 0:
        Sample_interval_hours = 1.0 / 60.0
    Cumulative_unmet_energy = (Results["Unmet_load"] * Sample_interval_hours).cumsum()
    Figure, Axes = plt.subplots(figsize=(14, 6))
    Axes.plot(Time_hours, Results["Unmet_load"], label="Unmet power", linewidth=1)
    Axes.set(xlabel="Time (hours)", ylabel="Unmet power (kW)", title="Unmet load")
    Axes.grid(True, alpha=0.3)
    Axes_right = Axes.twinx()
    Axes_right.plot(Time_hours, Cumulative_unmet_energy, label="Cumulative unmet energy", linewidth=1)
    Axes_right.set_ylabel("Cumulative unmet energy (kWh)")
    Lines = Axes.get_lines() + Axes_right.get_lines()
    Axes.legend(Lines, [Line.get_label() for Line in Lines], loc="upper left")
    _save_plot(Figure, Plot_prefix + "03_unmet_load.png", Plot_directory)

    # 4. Stored energy and effective capacity
    Figure, Axes = plt.subplots(figsize=(14, 6))
    Axes.plot(Time_hours, Results["Battery_energy"], label="Stored energy", linewidth=1)
    Axes.plot(Time_hours, Results["Effective_capacity"], label="Effective capacity", linewidth=1)
    Axes.set(title="Battery energy and effective capacity", xlabel="Time (hours)", ylabel="Energy (kWh)")
    Axes.grid(True, alpha=0.3); Axes.legend()
    _save_plot(Figure, Plot_prefix + "04_energy_capacity.png", Plot_directory)

    # 5. State of health
    Figure, Axes = plt.subplots(figsize=(14, 5))
    Axes.plot(Time_hours, Results["Battery_SOH"] * 100, linewidth=1)
    Axes.set(title="Battery state of health", xlabel="Time (hours)", ylabel="SOH (%)")
    Axes.grid(True, alpha=0.3)
    _save_plot(Figure, Plot_prefix + "05_soh.png", Plot_directory)

    # 6. Calendar and cycle degradation
    Figure, Axes = plt.subplots(figsize=(14, 6))
    Axes.plot(Time_hours, Results["Calendar_degradation"] * 100, label="Calendar degradation", linewidth=1)
    Axes.plot(Time_hours, Results["Cycle_degradation"] * 100, label="Cycle degradation", linewidth=1)
    Axes.plot(Time_hours, Results["Total_degradation"] * 100, label="Total degradation", linewidth=1)
    Axes.set(title="Battery degradation components", xlabel="Time (hours)", ylabel="Degradation (%)")
    Axes.grid(True, alpha=0.3); Axes.legend()
    _save_plot(Figure, Plot_prefix + "06_degradation_components.png", Plot_directory)

    # 7. Charge and discharge power
    Figure, Axes = plt.subplots(figsize=(14, 6))
    Axes.plot(Time_hours, Results["Battery_charge_power"], label="Charge power", linewidth=1)
    Axes.plot(Time_hours, Results["Battery_discharge_power"], label="Discharge power", linewidth=1)
    Axes.set(title="Battery charge and discharge power", xlabel="Time (hours)", ylabel="Power (kW)")
    Axes.grid(True, alpha=0.3); Axes.legend()
    _save_plot(Figure, Plot_prefix + "07_charge_discharge_power.png", Plot_directory)

    # 8. Excess power and cumulative excess energy
    Cumulative_excess_energy = (Results["Excess"] * Sample_interval_hours).cumsum()
    Figure, Axes = plt.subplots(figsize=(14, 6))
    Axes.plot(Time_hours, Results["Excess"], label="Excess power", linewidth=1)
    Axes.set(xlabel="Time (hours)", ylabel="Excess power (kW)", title="Excess generation")
    Axes.grid(True, alpha=0.3)
    Axes_right = Axes.twinx()
    Axes_right.plot(Time_hours, Cumulative_excess_energy, label="Cumulative excess energy", linewidth=1)
    Axes_right.set_ylabel("Cumulative excess energy (kWh)")
    Lines = Axes.get_lines() + Axes_right.get_lines()
    Axes.legend(Lines, [Line.get_label() for Line in Lines], loc="upper left")
    _save_plot(Figure, Plot_prefix + "08_excess_generation.png", Plot_directory)

    # 9. Equivalent full cycles
    Figure, Axes = plt.subplots(figsize=(14, 5))
    Axes.plot(Time_hours, Results["Equivalent_full_cycles"], linewidth=1)
    Axes.set(title="Equivalent full cycles", xlabel="Time (hours)", ylabel="Cumulative EFC")
    Axes.grid(True, alpha=0.3)
    _save_plot(Figure, Plot_prefix + "09_efc.png", Plot_directory)

    # 10. Stage 2 ageing multipliers when present; otherwise useful operational overview
    Figure, Axes = plt.subplots(figsize=(14, 6))
    Stage2_columns = [
        "Calendar_temperature_multiplier", "Cycle_temperature_multiplier", "SOC_multiplier"
    ]
    Available_stage2 = [Column for Column in Stage2_columns if Column in Results.columns]
    if Available_stage2:
        for Column in Available_stage2:
            Axes.plot(Time_hours, Results[Column], label=Column.replace("_", " "), linewidth=1)
        Axes.set(title="Stage 2 ageing multipliers", xlabel="Time (hours)", ylabel="Multiplier")
        Axes.legend()
    else:
        Axes.plot(Time_hours, Results["Battery_throughput"], label="Energy throughput", linewidth=1)
        Axes.set(title="Battery energy throughput", xlabel="Time (hours)", ylabel="Throughput (kWh)")
        Axes.legend()
    Axes.grid(True, alpha=0.3)
    _save_plot(Figure, Plot_prefix + "10_ageing_multipliers_or_throughput.png", Plot_directory)
    
    # ============================================================
    # 11. Battery power-limit utilisation
    # ============================================================
    
    if Battery_config is not None:
        Max_charge_power = Battery_config.get("max_charge_power")
        Max_discharge_power = Battery_config.get("max_discharge_power")
    else:
        Max_charge_power = None
        Max_discharge_power = None
    
    if Max_charge_power and Max_discharge_power:
    
        Charge_utilisation = (
            Results["Battery_charge_power"] / Max_charge_power * 100
        )
    
        Discharge_utilisation = (
            Results["Battery_discharge_power"] / Max_discharge_power * 100
        )
    
        Figure, Axes = plt.subplots(figsize=(14, 6))
    
        Axes.plot(
            Time_hours,
            Charge_utilisation,
            label="Charge limit utilisation",
            linewidth=1,
        )
    
        Axes.plot(
            Time_hours,
            Discharge_utilisation,
            label="Discharge limit utilisation",
            linewidth=1,
        )
    
        Axes.axhline(100, linestyle="--", label="Power limit")
        Axes.set(
            title="Battery power-limit utilisation",
            xlabel="Time (hours)",
            ylabel="Power-limit utilisation (%)",
        )
    
        Axes.grid(True, alpha=0.3)
        Axes.legend()
    
        _save_plot(
            Figure,
            Plot_prefix + "11_power_limit_utilisation.png",
            Plot_directory,
        )
    
    else:
        print(
            "Plot 11 skipped: maximum charge/discharge "
            "power limits not provided."
        )
    
    
    # ============================================================
    # TEMPERATURE DIAGNOSTICS
    # ============================================================
    
    Temperature_column = "Battery_temperature"
    Reference_temperature_column = "Reference_temperature"
    
    Temperature_available = Temperature_column in Results.columns
    
    # ------------------------------------------------------------
    # 12. Battery temperature vs reference temperature
    # ------------------------------------------------------------
    
    if Temperature_available:
    
        Figure, Axes = plt.subplots(figsize=(14, 6))
    
        Axes.plot(
            Time_hours,
            Results[Temperature_column],
            label="Battery temperature",
            linewidth=1,
        )
    
        if Reference_temperature_column in Results.columns:
    
            Axes.plot(
                Time_hours,
                Results[Reference_temperature_column],
                label="Reference temperature",
                linestyle="--",
                linewidth=1,
            )
    
        elif Battery_config is not None and "reference_temperature" in Battery_config:
    
            Axes.axhline(
                Battery_config["reference_temperature"],
                linestyle="--",
                label="Reference temperature",
            )
    
        Axes.set(
            title="Battery temperature vs reference temperature",
            xlabel="Time (hours)",
            ylabel="Temperature (°C)",
        )
    
        Axes.grid(True, alpha=0.3)
        Axes.legend()
    
        _save_plot(
            Figure,
            Plot_prefix + "12_temperature_vs_reference.png",
            Plot_directory,
        )
    
    else:
        print("Plot 12 skipped: battery temperature data unavailable.")
    
    
    # ------------------------------------------------------------
    # 13. Calendar temperature multiplier
    # ------------------------------------------------------------
    
    if "Calendar_temperature_multiplier" in Results.columns:
    
        Figure, Axes = plt.subplots(figsize=(14, 5))
    
        Axes.plot(
            Time_hours,
            Results["Calendar_temperature_multiplier"],
            linewidth=1,
        )
    
        Axes.axhline(1.0, linestyle="--", label="Reference multiplier = 1")
    
        Axes.set(
            title="Calendar ageing temperature multiplier",
            xlabel="Time (hours)",
            ylabel="Temperature multiplier",
        )
    
        Axes.grid(True, alpha=0.3)
        Axes.legend()
    
        _save_plot(
            Figure,
            Plot_prefix + "13_calendar_temperature_multiplier.png",
            Plot_directory,
        )
    
    else:
        print("Plot 13 skipped: calendar temperature multiplier unavailable.")
    
    
    # ------------------------------------------------------------
    # 14. Cycle temperature multiplier
    # ------------------------------------------------------------
    
    if "Cycle_temperature_multiplier" in Results.columns:
    
        Figure, Axes = plt.subplots(figsize=(14, 5))
    
        Axes.plot(
            Time_hours,
            Results["Cycle_temperature_multiplier"],
            linewidth=1,
        )
    
        Axes.axhline(1.0, linestyle="--", label="Reference multiplier = 1")
    
        Axes.set(
            title="Cycle ageing temperature multiplier",
            xlabel="Time (hours)",
            ylabel="Temperature multiplier",
        )
    
        Axes.grid(True, alpha=0.3)
        Axes.legend()
    
        _save_plot(
            Figure,
            Plot_prefix + "14_cycle_temperature_multiplier.png",
            Plot_directory,
        )
    
    else:
        print("Plot 14 skipped: cycle temperature multiplier unavailable.")
    
    
    # ------------------------------------------------------------
    # 15. Temperature sensitivity of calendar ageing
    # ------------------------------------------------------------
    
    if (
        Battery_config is not None
        and "calendar_activation_energy" in Battery_config
        and "reference_temperature" in Battery_config
    ):
    
        Reference_temperature = Battery_config["reference_temperature"]
        Calendar_activation_energy = Battery_config["calendar_activation_energy"]
    
        Temperature_range = pd.Series(range(0, 61))
    
        Calendar_multipliers = Temperature_range.apply(
            lambda Temperature: _arrhenius_multiplier(
                Temperature,
                Reference_temperature,
                Calendar_activation_energy,
            )
        )
    
        Figure, Axes = plt.subplots(figsize=(10, 6))
    
        Axes.plot(
            Temperature_range,
            Calendar_multipliers,
            linewidth=2,
        )
    
        Axes.axvline(
            Reference_temperature,
            linestyle="--",
            label="Reference temperature",
        )
    
        Axes.axhline(
            1.0,
            linestyle="--",
            label="Multiplier = 1",
        )
    
        Axes.set(
            title="Calendar ageing temperature sensitivity",
            xlabel="Battery temperature (°C)",
            ylabel="Calendar ageing multiplier",
        )
    
        Axes.grid(True, alpha=0.3)
        Axes.legend()
    
        _save_plot(
            Figure,
            Plot_prefix + "15_calendar_temperature_sensitivity.png",
            Plot_directory,
        )
    
    else:
        print("Plot 15 skipped: calendar temperature parameters unavailable.")
    
    
    # ------------------------------------------------------------
    # 16. Temperature sensitivity of cycle ageing
    # ------------------------------------------------------------
    
    if (
        Battery_config is not None
        and "cycle_activation_energy" in Battery_config
        and "reference_temperature" in Battery_config
    ):
    
        Reference_temperature = Battery_config["reference_temperature"]
        Cycle_activation_energy = Battery_config["cycle_activation_energy"]
    
        Temperature_range = pd.Series(range(0, 61))
    
        Cycle_multipliers = Temperature_range.apply(
            lambda Temperature: _arrhenius_multiplier(
                Temperature,
                Reference_temperature,
                Cycle_activation_energy,
            )
        )
    
        Figure, Axes = plt.subplots(figsize=(10, 6))
    
        Axes.plot(
            Temperature_range,
            Cycle_multipliers,
            linewidth=2,
        )
    
        Axes.axvline(
            Reference_temperature,
            linestyle="--",
            label="Reference temperature",
        )
    
        Axes.axhline(
            1.0,
            linestyle="--",
            label="Multiplier = 1",
        )
    
        Axes.set(
            title="Cycle ageing temperature sensitivity",
            xlabel="Battery temperature (°C)",
            ylabel="Cycle ageing multiplier",
        )
    
        Axes.grid(True, alpha=0.3)
        Axes.legend()
    
        _save_plot(
            Figure,
            Plot_prefix + "16_cycle_temperature_sensitivity.png",
            Plot_directory,
        )
    
    else:
        print("Plot 16 skipped: cycle temperature parameters unavailable.")
    
    
    # ============================================================
    # DoD DIAGNOSTICS
    # ============================================================
    
    SOC_data = Results["Battery_SOC"].dropna().reset_index(drop=True)
    
    Turning_points = _extract_turning_points(SOC_data)
    Excursion_depths = _calculate_excursion_depths(SOC_data)
    
    # ------------------------------------------------------------
    # 17. SOC turning points and excursion depths
    # ------------------------------------------------------------
    
    Figure, Axes = plt.subplots(figsize=(14, 6))
    
    Axes.plot(
        Time_hours,
        Results["Battery_SOC"] * 100,
        label="SOC",
        linewidth=1,
    )
    
    Axes.set(
        title="SOC profile for DoD excursion identification",
        xlabel="Time (hours)",
        ylabel="SOC (%)",
    )
    
    Axes.grid(True, alpha=0.3)
    Axes.legend()
    
    _save_plot(
        Figure,
        Plot_prefix + "17_soc_excursions.png",
        Plot_directory,
    )
    
    
    # ------------------------------------------------------------
    # 18. Excursion depth distribution
    # ------------------------------------------------------------
    
    if not Excursion_depths.empty:
    
        Figure, Axes = plt.subplots(figsize=(10, 6))
    
        Axes.hist(
            Excursion_depths * 100,
            bins=20,
        )
    
        Axes.set(
            title="SOC excursion depth distribution",
            xlabel="Excursion depth (%)",
            ylabel="Frequency",
        )
    
        Axes.grid(True, alpha=0.3)
    
        _save_plot(
            Figure,
            Plot_prefix + "18_excursion_depth_distribution.png",
            Plot_directory,
        )
    
    else:
        print("Plot 18 skipped: insufficient SOC excursion data.")
    
    
    # ------------------------------------------------------------
    # 19. Excursion depth over time
    # ------------------------------------------------------------
    
    if len(Turning_points) >= 2:
    
        Turning_point_indices = _extract_turning_points(
            SOC_data
        ).index
    
        # The extracted points are plotted against their original
        # sample positions using the reversal detection below.
        SOC_values = SOC_data.values
    
        Differences = pd.Series(SOC_values).diff().dropna()
        Signs = Differences.apply(
            lambda Value: 1 if Value > 0 else (-1 if Value < 0 else 0)
        )
    
        Original_indices = [0]
    
        for Index in range(1, len(Signs)):
            if Signs.iloc[Index] != Signs.iloc[Index - 1]:
                Original_indices.append(Index)
    
        Original_indices.append(len(SOC_values) - 1)
        Original_indices = sorted(set(Original_indices))
    
        Excursion_time = Results["Time"].iloc[
            Original_indices
        ] / 3600.0
    
        Excursion_SOC = SOC_values[Original_indices] * 100
    
        Figure, Axes = plt.subplots(figsize=(14, 6))
    
        Axes.plot(
            Excursion_time,
            Excursion_SOC,
            marker="o",
            linewidth=1,
        )
    
        Axes.set(
            title="SOC turning points over time",
            xlabel="Time (hours)",
            ylabel="SOC (%)",
        )
    
        Axes.grid(True, alpha=0.3)
    
        _save_plot(
            Figure,
            Plot_prefix + "19_soc_turning_points.png",
            Plot_directory,
        )
    
    else:
        print("Plot 19 skipped: insufficient SOC turning points.")
    
    
    # ------------------------------------------------------------
    # 20. Excursion depth vs cumulative excursion count
    # ------------------------------------------------------------
    
    if not Excursion_depths.empty:
    
        Figure, Axes = plt.subplots(figsize=(10, 6))
    
        Axes.scatter(
            range(1, len(Excursion_depths) + 1),
            Excursion_depths * 100,
        )
    
        Axes.set(
            title="SOC excursion depth vs excursion number",
            xlabel="Excursion number",
            ylabel="Excursion depth (%)",
        )
    
        Axes.grid(True, alpha=0.3)
    
        _save_plot(
            Figure,
            Plot_prefix + "20_excursion_depth_vs_count.png",
            Plot_directory,
        )
    
    else:
        print("Plot 20 skipped: insufficient SOC excursion data.")
    
    
    # ------------------------------------------------------------
    # 21. Exploratory DoD ageing multiplier
    # ------------------------------------------------------------
    
    if (
        Battery_config is not None
        and "dod_ageing_coefficient" in Battery_config
        and not Excursion_depths.empty
    ):
    
        DoD_coefficient = Battery_config["dod_ageing_coefficient"]
    
        # Exploratory visualisation only.
        # This is NOT currently part of the degradation model.
        DoD_multipliers = 1 + DoD_coefficient * Excursion_depths
    
        Figure, Axes = plt.subplots(figsize=(10, 6))
    
        Axes.plot(
            range(1, len(DoD_multipliers) + 1),
            DoD_multipliers,
            marker="o",
            linewidth=1,
        )
    
        Axes.set(
            title="Exploratory DoD ageing multiplier",
            xlabel="Excursion number",
            ylabel="Exploratory multiplier",
        )
    
        Axes.grid(True, alpha=0.3)
    
        _save_plot(
            Figure,
            Plot_prefix + "21_exploratory_dod_multiplier.png",
            Plot_directory,
        )
    
        print(
            "Plot 21 is exploratory only. "
            "DoD ageing is not integrated into the active model."
        )
    
    else:
        print(
            "Plot 21 skipped: DoD coefficient or "
            "excursion data unavailable."
        )
    


    # ------------------------------------------------------------
    # 22. Outage duration over the deployment
    # ------------------------------------------------------------
    if "Cumulative_outage_hours" in Results.columns:
        Figure, Axes = plt.subplots(figsize=(14, 5))
        Axes.plot(Time_hours, Results["Cumulative_outage_hours"], label="Cumulative outage")
        if "Current_outage_hours" in Results.columns:
            Axes.plot(Time_hours, Results["Current_outage_hours"], label="Current continuous outage")
        Axes.set(title="Outage duration over deployment", xlabel="Time (hours)", ylabel="Outage duration (hours)")
        Axes.grid(True, alpha=0.3)
        Axes.legend()
        _save_plot(Figure, Plot_prefix + "22_outage_duration.png", Plot_directory)

    # ------------------------------------------------------------
    # 23. Outage cause classification
    # ------------------------------------------------------------
    if "Outage_cause" in Results.columns:
        Cause_order = ["ENERGY_LIMITED", "POWER_LIMITED", "GENERATION_LIMITED", "MULTIPLE_LIMITS"]
        Cause_hours = {
            Cause: ((Results["Outage_cause"] == Cause).sum() * Sample_interval_hours)
            for Cause in Cause_order
        }
        Figure, Axes = plt.subplots(figsize=(10, 5))
        Axes.bar(list(Cause_hours.keys()), list(Cause_hours.values()))
        Axes.set(title="Outage duration by identified cause", xlabel="Outage cause", ylabel="Duration (hours)")
        Axes.tick_params(axis="x", rotation=20)
        Axes.grid(True, axis="y", alpha=0.3)
        _save_plot(Figure, Plot_prefix + "23_outage_causes.png", Plot_directory)

    # ------------------------------------------------------------
    # 24. SOC during unmet-load periods
    # ------------------------------------------------------------
    if "Unmet_load" in Results.columns:
        Outage_mask = Results["Unmet_load"] > 1e-9
        Figure, Axes = plt.subplots(figsize=(14, 5))
        Axes.plot(Time_hours, Results["Battery_SOC"] * 100, label="SOC", linewidth=1)
        if Outage_mask.any():
            Axes.scatter(Time_hours[Outage_mask], Results.loc[Outage_mask, "Battery_SOC"] * 100,
                         label="SOC during outage", s=8)
        Axes.set(title="Battery SOC and outage periods", xlabel="Time (hours)", ylabel="SOC (%)")
        Axes.grid(True, alpha=0.3)
        Axes.legend()
        _save_plot(Figure, Plot_prefix + "24_soc_during_outages.png", Plot_directory)

    # ------------------------------------------------------------
    # 25. Battery expansion events and recommended modules
    # ------------------------------------------------------------
    if "Number_of_modules" in Results.columns:
        Figure, Axes = plt.subplots(figsize=(14, 5))
        Axes.step(Time_hours, Results["Number_of_modules"], where="post", label="Installed modules")
        if "Recommended_additional_modules" in Results.columns:
            Axes.plot(Time_hours, Results["Recommended_additional_modules"],
                      label="Additional modules recommended", linestyle="--")
        if "Battery_expansion_event" in Results.columns:
            Event_mask = Results["Battery_expansion_event"] == 1
            if Event_mask.any():
                Axes.scatter(Time_hours[Event_mask], Results.loc[Event_mask, "Number_of_modules"],
                             label="Actual expansion event", marker="o")
        Axes.set(title="Installed battery modules and sizing recommendations", xlabel="Time (hours)", ylabel="Number of modules")
        Axes.grid(True, alpha=0.3)
        Axes.legend()
        _save_plot(Figure, Plot_prefix + "25_battery_expansion.png", Plot_directory)

    # ------------------------------------------------------------
    # 26. Solar generation power
    # ------------------------------------------------------------
    if "Solar_power_kW" in Results.columns:
        Figure, Axes = plt.subplots(figsize=(14, 5))
        Axes.plot(
            Time_hours,
            Results["Solar_power_kW"],
            label="Solar power",
            linewidth=1,
        )
        Axes.set(
            title="Solar Power",
            xlabel="Time (hours)",
            ylabel="Power (kW)",
        )
        Axes.grid(True, alpha=0.3)
        Axes.legend()
        _save_plot(
            Figure,
            Plot_prefix + "26_solar_power.png",
            Plot_directory,
        )

    # ------------------------------------------------------------
    # 27. Wind generation power
    # ------------------------------------------------------------
    if "Wind_power_kW" in Results.columns:
        Figure, Axes = plt.subplots(figsize=(14, 5))
        Axes.plot(
            Time_hours,
            Results["Wind_power_kW"],
            label="Wind power",
            linewidth=1,
        )
        Axes.set(
            title="Wind Power",
            xlabel="Time (hours)",
            ylabel="Power (kW)",
        )
        Axes.grid(True, alpha=0.3)
        Axes.legend()
        _save_plot(
            Figure,
            Plot_prefix + "27_wind_power.png",
            Plot_directory,
        )

    # ------------------------------------------------------------
    # 28. Combined wind and solar generation power
    # ------------------------------------------------------------
    if "Wind_Solar_power_kW" in Results.columns:
        Figure, Axes = plt.subplots(figsize=(14, 5))
        Axes.plot(
            Time_hours,
            Results["Wind_Solar_power_kW"],
            label="Wind + solar power",
            linewidth=1,
        )
        Axes.set(
            title="Wind_Solar Power",
            xlabel="Time (hours)",
            ylabel="Power (kW)",
        )
        Axes.grid(True, alpha=0.3)
        Axes.legend()
        _save_plot(
            Figure,
            Plot_prefix + "28_wind_solar_power.png",
            Plot_directory,
        )

    print(f"Generated diagnostic plots in: {Plot_directory}")