"""Independent equation replay for the EES battery degradation model.

This script checks the degradation equations against the saved simulation
output. It does not validate whether the empirical parameter values are
physically representative of a real NFPP battery.
"""

from __future__ import annotations

import argparse
import math
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

GAS_CONSTANT = 8.314462618  # J/(mol K)


def temperature_multiplier(
    Temperature_C: np.ndarray,
    Reference_temperature_C: float,
    Activation_energy_J_mol: float,
) -> np.ndarray:
    Temperature_K = Temperature_C + 273.15
    Reference_temperature_K = Reference_temperature_C + 273.15

    if np.any(Temperature_K <= 0) or Reference_temperature_K <= 0:
        raise ValueError("Temperature must be above absolute zero.")

    return np.exp(
        (Activation_energy_J_mol / GAS_CONSTANT)
        * (1.0 / Reference_temperature_K - 1.0 / Temperature_K)
    )


def max_abs_error(Actual: np.ndarray, Expected: np.ndarray) -> float:
    return float(np.max(np.abs(Actual - Expected)))


def main() -> int:
    Parser = argparse.ArgumentParser(
        description="Independently replay and validate battery degradation equations."
    )
    Parser.add_argument("--input", required=True, help="Simulation results CSV")
    Parser.add_argument("--config", required=True, help="EES user_config.toml")
    Parser.add_argument(
        "--technology", default=None,
        help="Battery technology (defaults to the single selected technology in TOML).",
    )
    Args = Parser.parse_args()

    Input_path = Path(Args.input)
    Config_path = Path(Args.config)

    if not Input_path.is_file():
        Parser.error(f"Input CSV not found: {Input_path}")
    if not Config_path.is_file():
        Parser.error(f"Config file not found: {Config_path}")

    with Config_path.open("rb") as Config_file:
        Config = tomllib.load(Config_file)

    Battery_section = Config["battery"]
    Technologies = Battery_section.get("technologies", [])
    Technology = Args.technology or (Technologies[0] if len(Technologies) == 1 else None)
    if Technology is None or Technology not in Battery_section:
        Parser.error(
            "Could not determine technology. Use --technology NFPP (or the selected technology)."
        )

    Profile = Battery_section[Technology]
    Time_step_seconds = float(Config["simulation"]["time_step"])
    Time_step_days = Time_step_seconds / 86400.0

    Required_columns = [
        "Time", "Battery_SOC", "Average_battery_temperature",
        "Battery_ageing_throughput", "Installed_capacity",
        "Equivalent_full_cycles", "Cycle_degradation",
        "Calendar_degradation", "Calendar_degradation_increment",
        "Calendar_temperature_multiplier", "Cycle_temperature_multiplier",
        "SOC_multiplier", "Temperature_weighted_throughput",
        "Calendar_degradation_accumulated", "Total_degradation",
        "Battery_SOH", "Effective_capacity",
    ]

    Data = pd.read_csv(Input_path)
    Missing_columns = [Column for Column in Required_columns if Column not in Data.columns]
    if Missing_columns:
        Parser.error(f"Missing required CSV columns: {', '.join(Missing_columns)}")
    if Data.empty:
        Parser.error("Simulation results CSV is empty.")

    Numeric = Data[Required_columns].to_numpy(dtype=float)
    if not np.isfinite(Numeric).all():
        Parser.error("Missing or non-finite values found in degradation input columns.")

    Time = Data["Time"].to_numpy(dtype=float)
    if len(Time) > 1:
        Time_interval_error = max_abs_error(np.diff(Time), np.full(len(Time) - 1, Time_step_seconds))
    else:
        Time_interval_error = 0.0

    SOC = Data["Battery_SOC"].to_numpy(dtype=float)
    Temperature_C = Data["Average_battery_temperature"].to_numpy(dtype=float)
    Ageing_throughput = Data["Battery_ageing_throughput"].to_numpy(dtype=float)
    Installed_capacity = Data["Installed_capacity"].to_numpy(dtype=float)

    if np.any(Installed_capacity <= 0):
        Parser.error("Installed capacity must be positive for degradation replay.")

    Cycle_rate = float(Profile["cycle_degradation_per_efc"])
    Calendar_rate = float(Profile["calendar_degradation_per_day"])
    Reference_temperature = float(Profile["reference_temperature"])
    Calendar_activation_energy = float(Profile["calendar_activation_energy"])
    Cycle_activation_energy = float(Profile["cycle_activation_energy"])
    SOC_coefficient = float(Profile.get("soc_ageing_coefficient", 0.0))
    DoD_coefficient = float(Profile.get("dod_ageing_coefficient", 0.0))
    C_rate_coefficient = float(Profile.get("c_rate_ageing_coefficient", 0.0))

    # Independent calculation of the Arrhenius temperature factors.
    Expected_Calendar_temperature_multiplier = temperature_multiplier(
        Temperature_C, Reference_temperature, Calendar_activation_energy
    )
    Expected_Cycle_temperature_multiplier = temperature_multiplier(
        Temperature_C, Reference_temperature, Cycle_activation_energy
    )

    # Independent calculation of the SOC factor used by the current model.
    Expected_SOC_multiplier = np.exp(SOC_coefficient * (SOC - 0.5))

    # Calendar ageing: rate × temperature factor × SOC factor × elapsed days.
    Expected_Calendar_increment = (
        Calendar_rate
        * Expected_Calendar_temperature_multiplier
        * Expected_SOC_multiplier
        * Time_step_days
    )
    Expected_Calendar_accumulated = np.cumsum(Expected_Calendar_increment)

    # Throughput increment is reconstructed from the cumulative ageing throughput.
    Throughput_increment = np.diff(Ageing_throughput, prepend=0.0)
    Expected_Temperature_weighted_throughput = np.cumsum(
        Throughput_increment * Expected_Cycle_temperature_multiplier
    )

    # EFC uses the full installed capacity and counts charge + discharge throughput.
    Expected_EFC = Expected_Temperature_weighted_throughput / (2.0 * Installed_capacity)
    Expected_Cycle_degradation = Expected_EFC * Cycle_rate
    Expected_Total_degradation = np.minimum(
        Expected_Cycle_degradation + Expected_Calendar_accumulated, 1.0
    )
    Expected_SOH = 1.0 - Expected_Total_degradation
    Expected_Effective_capacity = Installed_capacity * Expected_SOH

    Checks = [
        ("time_step_seconds", Time_interval_error, 1e-9),
        ("calendar_temperature_multiplier", max_abs_error(Data["Calendar_temperature_multiplier"].to_numpy(), Expected_Calendar_temperature_multiplier), 1e-8),
        ("cycle_temperature_multiplier", max_abs_error(Data["Cycle_temperature_multiplier"].to_numpy(), Expected_Cycle_temperature_multiplier), 1e-8),
        ("SOC_multiplier", max_abs_error(Data["SOC_multiplier"].to_numpy(), Expected_SOC_multiplier), 1e-8),
        ("calendar_degradation_increment", max_abs_error(Data["Calendar_degradation_increment"].to_numpy(), Expected_Calendar_increment), 1e-12),
        ("calendar_degradation_accumulated", max_abs_error(Data["Calendar_degradation_accumulated"].to_numpy(), Expected_Calendar_accumulated), 1e-9),
        ("calendar_degradation", max_abs_error(Data["Calendar_degradation"].to_numpy(), Expected_Calendar_accumulated), 1e-9),
        ("temperature_weighted_throughput", max_abs_error(Data["Temperature_weighted_throughput"].to_numpy(), Expected_Temperature_weighted_throughput), 1e-6),
        ("equivalent_full_cycles", max_abs_error(Data["Equivalent_full_cycles"].to_numpy(), Expected_EFC), 1e-9),
        ("cycle_degradation", max_abs_error(Data["Cycle_degradation"].to_numpy(), Expected_Cycle_degradation), 1e-10),
        ("total_degradation", max_abs_error(Data["Total_degradation"].to_numpy(), Expected_Total_degradation), 1e-9),
        ("battery_SOH", max_abs_error(Data["Battery_SOH"].to_numpy(), Expected_SOH), 1e-9),
        ("effective_capacity", max_abs_error(Data["Effective_capacity"].to_numpy(), Expected_Effective_capacity), 1e-6),
    ]

    print("INDEPENDENT BATTERY DEGRADATION EQUATION VALIDATION")
    print("=" * 72)
    print(f"Technology: {Technology}")
    print(f"Rows checked: {len(Data):,}")
    print(f"Time step: {Time_step_seconds:g} s")
    print(f"Installed capacity range: {Installed_capacity.min():.2f}–{Installed_capacity.max():.2f} kWh")
    print(f"Cycle degradation per EFC: {Cycle_rate:.8g}")
    print(f"Calendar degradation per day: {Calendar_rate:.8g}")
    print(f"SOC ageing coefficient: {SOC_coefficient:g}")
    print(f"DoD ageing coefficient in config: {DoD_coefficient:g}")
    print(f"C-rate ageing coefficient in config: {C_rate_coefficient:g}")
    print()
    print("MAXIMUM ABSOLUTE DEVIATION FROM INDEPENDENT EQUATIONS")
    All_passed = True
    for Name, Error, Tolerance in Checks:
        Passed = Error <= Tolerance
        All_passed = All_passed and Passed
        print(
            f"{'PASS' if Passed else 'FAIL':4} {Name}: "
            f"{Error:.6g} (tolerance {Tolerance:.6g})"
        )

    # Monotonicity checks are model-behaviour checks, not empirical validation.
    Cycle_non_decreasing = bool(np.all(np.diff(Data["Cycle_degradation"].to_numpy()) >= -1e-12))
    Calendar_non_decreasing = bool(np.all(np.diff(Data["Calendar_degradation"].to_numpy()) >= -1e-12))
    SOH_non_increasing = bool(np.all(np.diff(Data["Battery_SOH"].to_numpy()) <= 1e-12))
    print()
    print("DEGRADATION BEHAVIOUR CHECKS")
    for Name, Passed in [
        ("cycle_degradation_non_decreasing", Cycle_non_decreasing),
        ("calendar_degradation_non_decreasing", Calendar_non_decreasing),
        ("SOH_non_increasing", SOH_non_increasing),
    ]:
        All_passed = All_passed and Passed
        print(f"{'PASS' if Passed else 'FAIL':4} {Name}")

    print()
    print("FINAL DEGRADATION RESULTS")
    print(f"Equivalent full cycles: {Expected_EFC[-1]:.6f}")
    print(f"Cycle degradation: {Expected_Cycle_degradation[-1]:.6%}")
    print(f"Calendar degradation: {Expected_Calendar_accumulated[-1]:.6%}")
    print(f"Total degradation: {Expected_Total_degradation[-1]:.6%}")
    print(f"Final SOH: {Expected_SOH[-1]:.6%}")
    print(f"Final effective capacity: {Expected_Effective_capacity[-1]:.3f} kWh")

    print()
    print("MODEL SCOPE NOTES")
    print("- SOC multiplier is applied to calendar degradation in the current equations.")
    print("- DoD and C-rate coefficients are loaded from config but are not used in the current degradation equations.")
    print("- Cycle degradation uses temperature-weighted charge + discharge throughput and EFC.")
    print("- Physical validity of empirical coefficients is outside this equation-replay test.")

    print()
    print(f"Overall: {'ALL CHECKS PASSED' if All_passed else 'ONE OR MORE CHECKS FAILED'}")
    return 0 if All_passed else 1


if __name__ == "__main__":
    sys.exit(main())
