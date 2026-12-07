"""Cross-check generation, load and battery behaviour in an EES simulation CSV.

This is an independent post-processing assessment of the saved simulation output.
It does NOT rerun the battery model. It checks the saved results against the
power-balance and battery-state equations used by the EES model.

Example from the DSE project root:
    python .\\verification\\battery\\validation\\generation\\assess_generation_battery_interaction.py \\
        --input .\\EES-model\\outputs\\simulation_results_NFPP.csv \\
        --time-step 30 --charge-efficiency 0.938 --discharge-efficiency 0.938 \\
        --initial-soc 0.80 --min-soc 0.15 --max-soc 0.95

Example from the EES-model directory:
    python ..\\verification\\battery\\validation\\generation\\assess_generation_battery_interaction.py \\
        --input outputs\\simulation_results_NFPP.csv \\
        --time-step 30 --charge-efficiency 0.938 --discharge-efficiency 0.938 \\
        --initial-soc 0.80 --min-soc 0.15 --max-soc 0.95
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = [
    "Time", "Generation", "Load", "Delivered", "Unmet_load", "Excess",
    "Battery_charge_power", "Battery_discharge_power", "Battery_energy",
    "Battery_SOC", "Installed_capacity", "Effective_capacity", "Battery_SOH",
]
OPTIONAL_COLUMNS = ["Wind_power_kW", "Solar_power_kW"]


def assess_interaction(
    File_path: Path,
    Time_step: float,
    Charge_efficiency: float,
    Discharge_efficiency: float,
    Initial_SOC: float,
    Minimum_SOC: float,
    Maximum_SOC: float,
    Tolerance: float = 1e-6,
) -> dict:
    if not File_path.is_file():
        raise FileNotFoundError(f"Simulation output not found: {File_path}")
    if Time_step <= 0:
        raise ValueError("Time_step must be greater than zero.")
    for Name, Value in (("Charge_efficiency", Charge_efficiency), ("Discharge_efficiency", Discharge_efficiency)):
        if not 0 < Value <= 1:
            raise ValueError(f"{Name} must be in the interval (0, 1].")
    if not 0 <= Minimum_SOC < Maximum_SOC <= 1:
        raise ValueError("SOC limits must satisfy 0 <= Minimum_SOC < Maximum_SOC <= 1.")
    if not 0 <= Initial_SOC <= 1:
        raise ValueError("Initial_SOC must be between 0 and 1.")

    Header = pd.read_csv(File_path, nrows=0).columns.tolist()
    Missing_columns = [Column for Column in REQUIRED_COLUMNS if Column not in Header]
    if Missing_columns:
        raise ValueError("Missing required columns: " + ", ".join(Missing_columns))
    Has_wind_solar = all(Column in Header for Column in OPTIONAL_COLUMNS)
    Use_columns = REQUIRED_COLUMNS + (OPTIONAL_COLUMNS if Has_wind_solar else [])

    Rows = 0
    Missing_values = 0
    Time_interval_errors = 0
    Previous_time = None
    Previous_energy = None
    Initial_energy = None

    Maximum_power_balance_error = 0.0
    Maximum_load_balance_error = 0.0
    Maximum_generation_split_error = 0.0
    Maximum_soc_error = 0.0
    Maximum_soh_error = 0.0
    Maximum_energy_transition_error = 0.0

    Negative_values = 0
    SOC_out_of_bounds = 0
    Simultaneous_charge_discharge = 0
    Unmet_steps = 0
    Total_generation_kWh = 0.0
    Total_load_kWh = 0.0
    Total_unmet_kWh = 0.0
    Total_battery_charge_kWh = 0.0
    Total_battery_discharge_kWh = 0.0
    Total_delivered_kWh = 0.0
    Maximum_unmet_power = 0.0
    Maximum_charge_power = 0.0
    Maximum_discharge_power = 0.0
    Maximum_soc = -np.inf
    Minimum_soc = np.inf
    Minimum_effective_capacity = np.inf
    Maximum_effective_capacity = -np.inf

    Dt_hours = Time_step / 3600.0

    for Chunk in pd.read_csv(File_path, usecols=Use_columns, chunksize=250_000):
        Rows += len(Chunk)
        Missing_values += int(Chunk[Use_columns].isna().sum().sum())
        Chunk = Chunk.dropna(subset=REQUIRED_COLUMNS).copy()
        if Chunk.empty:
            continue

        # Time-step continuity, including continuity between CSV chunks.
        Time_values = Chunk["Time"].to_numpy(dtype=float)
        if Previous_time is not None and abs((Time_values[0] - Previous_time) - Time_step) > Tolerance:
            Time_interval_errors += 1
        if len(Time_values) > 1:
            Time_interval_errors += int(np.count_nonzero(np.abs(np.diff(Time_values) - Time_step) > Tolerance))
        Previous_time = float(Time_values[-1])

        # Independent system-level power-balance checks.
        Power_balance = (
            Chunk["Generation"] + Chunk["Battery_discharge_power"]
            - Chunk["Delivered"] - Chunk["Battery_charge_power"] - Chunk["Excess"]
        )
        Load_balance = Chunk["Load"] - Chunk["Delivered"] - Chunk["Unmet_load"]
        Maximum_power_balance_error = max(Maximum_power_balance_error, float(Power_balance.abs().max()))
        Maximum_load_balance_error = max(Maximum_load_balance_error, float(Load_balance.abs().max()))

        if Has_wind_solar:
            Split_error = Chunk["Generation"] - Chunk["Wind_power_kW"] - Chunk["Solar_power_kW"]
            Maximum_generation_split_error = max(Maximum_generation_split_error, float(Split_error.abs().max()))

        # Battery state consistency: SOC = stored energy / effective capacity;
        # SOH = effective capacity / installed capacity.
        Soc_error = Chunk["Battery_SOC"] - Chunk["Battery_energy"] / Chunk["Effective_capacity"]
        Soh_error = Chunk["Battery_SOH"] - Chunk["Effective_capacity"] / Chunk["Installed_capacity"]
        Maximum_soc_error = max(Maximum_soc_error, float(Soc_error.abs().max()))
        Maximum_soh_error = max(Maximum_soh_error, float(Soh_error.abs().max()))

        # Check the step-to-step energy update. The first output row is the
        # state AFTER the first time step, so reconstruct the pre-step energy
        # from installed capacity and the configured initial SOC.
        Energy_values = Chunk["Battery_energy"].to_numpy(dtype=float)
        Charge_values = Chunk["Battery_charge_power"].to_numpy(dtype=float)
        Discharge_values = Chunk["Battery_discharge_power"].to_numpy(dtype=float)
        Installed_values = Chunk["Installed_capacity"].to_numpy(dtype=float)
        if Previous_energy is None:
            Initial_energy = Installed_values[0] * Initial_SOC
            Expected_first = Initial_energy + (
                Charge_values[0] * Charge_efficiency
                - Discharge_values[0] / Discharge_efficiency
            ) * Dt_hours
            Maximum_energy_transition_error = max(
                Maximum_energy_transition_error, abs(Energy_values[0] - Expected_first)
            )
            Start_index = 1
        else:
            Start_index = 0

        if len(Energy_values) > Start_index:
            if Start_index == 1:
                Previous_values = Energy_values[:-1]
                Current_indices = np.arange(1, len(Energy_values))
            else:
                Previous_values = np.concatenate(([Previous_energy], Energy_values[:-1]))
                Current_indices = np.arange(0, len(Energy_values))
            Expected_energy = Previous_values + (
                Charge_values[Current_indices] * Charge_efficiency
                - Discharge_values[Current_indices] / Discharge_efficiency
            ) * Dt_hours
            Transition_error = np.abs(Energy_values[Current_indices] - Expected_energy)
            if len(Transition_error):
                Maximum_energy_transition_error = max(
                    Maximum_energy_transition_error, float(Transition_error.max())
                )
        Previous_energy = float(Energy_values[-1])

        # Operating-limit and aggregate metrics.
        Negative_values += int((Chunk[["Generation", "Load", "Delivered", "Unmet_load", "Excess", "Battery_charge_power", "Battery_discharge_power", "Battery_energy"]] < -Tolerance).sum().sum())
        SOC_out_of_bounds += int(((Chunk["Battery_SOC"] < Minimum_SOC - Tolerance) | (Chunk["Battery_SOC"] > Maximum_SOC + Tolerance)).sum())
        Simultaneous_charge_discharge += int(((Chunk["Battery_charge_power"] > Tolerance) & (Chunk["Battery_discharge_power"] > Tolerance)).sum())
        Unmet_steps += int((Chunk["Unmet_load"] > Tolerance).sum())

        Total_generation_kWh += float(Chunk["Generation"].sum()) * Dt_hours
        Total_load_kWh += float(Chunk["Load"].sum()) * Dt_hours
        Total_unmet_kWh += float(Chunk["Unmet_load"].sum()) * Dt_hours
        Total_battery_charge_kWh += float(Chunk["Battery_charge_power"].sum()) * Dt_hours
        Total_battery_discharge_kWh += float(Chunk["Battery_discharge_power"].sum()) * Dt_hours
        Total_delivered_kWh += float(Chunk["Delivered"].sum()) * Dt_hours
        Maximum_unmet_power = max(Maximum_unmet_power, float(Chunk["Unmet_load"].max()))
        Maximum_charge_power = max(Maximum_charge_power, float(Chunk["Battery_charge_power"].max()))
        Maximum_discharge_power = max(Maximum_discharge_power, float(Chunk["Battery_discharge_power"].max()))
        Maximum_soc = max(Maximum_soc, float(Chunk["Battery_SOC"].max()))
        Minimum_soc = min(Minimum_soc, float(Chunk["Battery_SOC"].min()))
        Minimum_effective_capacity = min(Minimum_effective_capacity, float(Chunk["Effective_capacity"].min()))
        Maximum_effective_capacity = max(Maximum_effective_capacity, float(Chunk["Effective_capacity"].max()))

    Valid_rows = Rows - Missing_values
    Duration_hours = Valid_rows * Dt_hours
    Checks = {
        "power_balance": Maximum_power_balance_error <= Tolerance,
        "load_balance": Maximum_load_balance_error <= Tolerance,
        "generation_split": (not Has_wind_solar) or Maximum_generation_split_error <= Tolerance,
        "soc_energy_consistency": Maximum_soc_error <= Tolerance,
        "soh_capacity_consistency": Maximum_soh_error <= Tolerance,
        "battery_energy_transition": Maximum_energy_transition_error <= max(Tolerance, 1e-4),
        "time_intervals": Time_interval_errors == 0,
        "no_negative_values": Negative_values == 0,
        "soc_within_limits": SOC_out_of_bounds == 0,
        "no_simultaneous_charge_discharge": Simultaneous_charge_discharge == 0,
    }

    return {
        "file": str(File_path), "rows": Rows, "valid_rows": Valid_rows,
        "duration_days": Duration_hours / 24, "time_interval_errors": Time_interval_errors,
        "missing_values": Missing_values, "has_wind_solar": Has_wind_solar,
        "max_power_balance_error_kW": Maximum_power_balance_error,
        "max_load_balance_error_kW": Maximum_load_balance_error,
        "max_generation_split_error_kW": Maximum_generation_split_error,
        "max_soc_energy_error": Maximum_soc_error,
        "max_soh_capacity_error": Maximum_soh_error,
        "max_battery_energy_transition_error_kWh": Maximum_energy_transition_error,
        "negative_values": Negative_values, "soc_out_of_bounds_steps": SOC_out_of_bounds,
        "simultaneous_charge_discharge_steps": Simultaneous_charge_discharge,
        "unmet_load_steps": Unmet_steps, "unmet_load_hours": Unmet_steps * Time_step / 3600,
        "total_generation_kWh": Total_generation_kWh, "total_load_kWh": Total_load_kWh,
        "total_delivered_kWh": Total_delivered_kWh, "total_unmet_kWh": Total_unmet_kWh,
        "total_battery_charge_kWh": Total_battery_charge_kWh,
        "total_battery_discharge_kWh": Total_battery_discharge_kWh,
        "maximum_unmet_power_kW": Maximum_unmet_power,
        "maximum_charge_power_kW": Maximum_charge_power,
        "maximum_discharge_power_kW": Maximum_discharge_power,
        "minimum_soc": Minimum_soc, "maximum_soc": Maximum_soc,
        "minimum_effective_capacity_kWh": Minimum_effective_capacity,
        "maximum_effective_capacity_kWh": Maximum_effective_capacity,
        "checks": Checks, "all_checks_passed": all(Checks.values()),
        "tolerance": Tolerance,
    }


def main() -> None:
    Parser = argparse.ArgumentParser(description="Assess generation and battery interaction in a saved EES simulation.")
    Parser.add_argument("--input", required=True, type=Path, help="Simulation results CSV")
    Parser.add_argument("--time-step", required=True, type=float, help="Simulation time step in seconds")
    Parser.add_argument("--charge-efficiency", type=float, default=0.938, help="Battery charge efficiency (NFPP default: 0.938)")
    Parser.add_argument("--discharge-efficiency", type=float, default=0.938, help="Battery discharge efficiency (NFPP default: 0.938)")
    Parser.add_argument("--initial-soc", type=float, default=0.80, help="Initial battery SOC (default: 0.80)")
    Parser.add_argument("--min-soc", type=float, default=0.15, help="Minimum permitted SOC (NFPP default: 0.15)")
    Parser.add_argument("--max-soc", type=float, default=0.95, help="Maximum permitted SOC (NFPP default: 0.95)")
    Parser.add_argument("--tolerance", type=float, default=1e-6, help="Numerical tolerance")
    Args = Parser.parse_args()

    R = assess_interaction(
        Args.input, Args.time_step, Args.charge_efficiency, Args.discharge_efficiency,
        Args.initial_soc, Args.min_soc, Args.max_soc, Args.tolerance,
    )

    print("\nGENERATION-BATTERY INTERACTION ASSESSMENT")
    print("=" * 72)
    print(f"File: {R['file']}\nRows: {R['rows']:,}\nDuration: {R['duration_days']:.2f} days")
    print("\nINDEPENDENT CONSISTENCY CHECKS")
    print(f"Maximum power-balance error: {R['max_power_balance_error_kW']:.9g} kW")
    print(f"Maximum load-balance error: {R['max_load_balance_error_kW']:.9g} kW")
    if R["has_wind_solar"]:
        print(f"Maximum Generation - (Wind + Solar): {R['max_generation_split_error_kW']:.9g} kW")
    print(f"Maximum SOC-energy consistency error: {R['max_soc_energy_error']:.9g}")
    print(f"Maximum SOH-capacity consistency error: {R['max_soh_capacity_error']:.9g}")
    print(f"Maximum battery energy-transition error: {R['max_battery_energy_transition_error_kWh']:.9g} kWh")
    print(f"Energy-transition tolerance: {max(R['tolerance'], 1e-4):.9g} kWh")
    print(f"Missing values: {R['missing_values']}")
    print(f"Incorrect time intervals: {R['time_interval_errors']}")
    print(f"Negative values: {R['negative_values']}")
    print(f"SOC outside configured limits: {R['soc_out_of_bounds_steps']} steps")
    print(f"Simultaneous charging and discharging: {R['simultaneous_charge_discharge_steps']} steps")

    print("\nBATTERY / SYSTEM PERFORMANCE")
    print(f"Total generation: {R['total_generation_kWh']:.2f} kWh")
    print(f"Total load: {R['total_load_kWh']:.2f} kWh")
    print(f"Total delivered energy: {R['total_delivered_kWh']:.2f} kWh")
    print(f"Total unmet energy: {R['total_unmet_kWh']:.6f} kWh")
    print(f"Unmet-load time: {R['unmet_load_hours']:.2f} h")
    print(f"Maximum unmet power: {R['maximum_unmet_power_kW']:.3f} kW")
    print(f"Battery charging energy: {R['total_battery_charge_kWh']:.2f} kWh")
    print(f"Battery discharging energy: {R['total_battery_discharge_kWh']:.2f} kWh")
    print(f"SOC range: {R['minimum_soc']:.4f} - {R['maximum_soc']:.4f}")
    print(f"Effective capacity range: {R['minimum_effective_capacity_kWh']:.2f} - {R['maximum_effective_capacity_kWh']:.2f} kWh")

    print("\nCHECK RESULTS")
    for Name, Passed in R["checks"].items():
        print(f"{'PASS' if Passed else 'FAIL'}  {Name}")
    print(f"\nOverall: {'ALL CHECKS PASSED' if R['all_checks_passed'] else 'ONE OR MORE CHECKS FAILED'}")
    print("\nNOTE: These are consistency checks against the model equations and saved outputs,")
    print("not independent proof that the physical battery or generation model is accurate.")
    print("The battery energy-transition check is especially sensitive to capacity clipping,")
    print("battery expansion, and degradation-related energy adjustments.")


if __name__ == "__main__":
    main()
