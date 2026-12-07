"""Independent equation-level check of the EES lumped thermal model.

Recalculates current, Joule heat, heat loss, thermal conductance and the
explicit temperature update from the saved simulation time series. This checks
implementation consistency, not the empirical accuracy of thermal parameters.
"""

import argparse
import math
import tomllib
from pathlib import Path

import pandas as pd


def main():
    Parser = argparse.ArgumentParser(description=__doc__)
    Parser.add_argument("--input", required=True, help="Saved simulation results CSV")
    Parser.add_argument("--config", default="EES-model/user_config.toml")
    Parser.add_argument("--chunk-size", type=int, default=100_000)
    Args = Parser.parse_args()

    Csv_path = Path(Args.input)
    Config_path = Path(Args.config)
    if not Csv_path.is_file():
        raise FileNotFoundError(Csv_path)
    if not Config_path.is_file():
        raise FileNotFoundError(Config_path)

    with Config_path.open("rb") as File:
        Config = tomllib.load(File)

    Technology = Config["battery"]["technologies"][0]
    Battery = Config["battery"][Technology]
    General_battery = Config["battery"]
    Thermal = Config["thermal"]
    Dt_seconds = float(Config["simulation"]["time_step"])
    Ambient = float(Thermal["ambient_temperature"])
    Initial_temperature = float(General_battery["initial_temperature"])
    Voltage = float(General_battery["dc_bus_voltage"])
    Resistance = float(Battery["initial_internal_resistance"])
    Cp = float(Battery["specific_heat_capacity"])
    Specific_energy = float(Battery["specific_energy"])
    Cooling = Thermal["cooling_medium"].lower()

    if Cooling == "air":
        H = float(Thermal["heat_transfer_coefficient_air"])
        Area = float(Battery["effective_heat_transfer_area_air"])
    elif Cooling == "water":
        H = float(Thermal["heat_transfer_coefficient_water"])
        Area = float(Battery["effective_heat_transfer_area_water"])
    else:
        raise ValueError(f"Unsupported cooling medium: {Cooling}")

    Required_columns = [
        "Time", "Battery_charge_power", "Battery_discharge_power",
        "Battery_current", "Heat_generation", "Heat_loss",
        "Thermal_conductance", "Battery_temperature",
        "Installed_capacity", "Number_of_modules",
    ]

    Previous_temperature = Initial_temperature
    Previous_time = None
    Max_errors = {key: 0.0 for key in ["current_A", "heat_W", "conductance_W_per_K", "heat_loss_W", "temperature_C"]}
    Max_temperature = -math.inf
    Min_temperature = math.inf
    Rows = 0
    Max_heat = 0.0
    Max_current = 0.0
    Max_thermal_capacity = 0.0
    Max_conductance = 0.0

    for Chunk in pd.read_csv(Csv_path, usecols=Required_columns, chunksize=Args.chunk_size):
        for Row in Chunk.itertuples(index=False):
            Time = float(Row.Time)
            Charge_power = float(Row.Battery_charge_power)
            Discharge_power = float(Row.Battery_discharge_power)
            Battery_power = Charge_power + Discharge_power
            Modules = int(Row.Number_of_modules)
            Installed_capacity = float(Row.Installed_capacity)
            Recorded_current = float(Row.Battery_current)
            Recorded_heat = float(Row.Heat_generation)
            Recorded_loss = float(Row.Heat_loss)
            Recorded_conductance = float(Row.Thermal_conductance)
            Recorded_temperature = float(Row.Battery_temperature)

            Expected_current = Battery_power * 1000.0 / Voltage
            Expected_heat = Expected_current ** 2 * Resistance
            Expected_conductance = H * Area * Modules
            Thermal_capacity = (Installed_capacity / Specific_energy) * Cp
            Expected_loss = Expected_conductance * (Previous_temperature - Ambient)
            Expected_temperature = Previous_temperature + (
                (Expected_heat - Expected_loss) * Dt_seconds / Thermal_capacity
            )

            Max_errors["current_A"] = max(Max_errors["current_A"], abs(Recorded_current - Expected_current))
            Max_errors["heat_W"] = max(Max_errors["heat_W"], abs(Recorded_heat - Expected_heat))
            Max_errors["conductance_W_per_K"] = max(Max_errors["conductance_W_per_K"], abs(Recorded_conductance - Expected_conductance))
            Max_errors["heat_loss_W"] = max(Max_errors["heat_loss_W"], abs(Recorded_loss - Expected_loss))
            Max_errors["temperature_C"] = max(Max_errors["temperature_C"], abs(Recorded_temperature - Expected_temperature))

            if Previous_time is not None and not math.isclose(Time - Previous_time, Dt_seconds, abs_tol=1e-9):
                raise ValueError(f"Incorrect time interval at t={Time}: {Time - Previous_time} s")
            Previous_time = Time
            Previous_temperature = Recorded_temperature
            Max_temperature = max(Max_temperature, Recorded_temperature)
            Min_temperature = min(Min_temperature, Recorded_temperature)
            Max_heat = max(Max_heat, Recorded_heat)
            Max_current = max(Max_current, Recorded_current)
            Max_thermal_capacity = max(Max_thermal_capacity, Thermal_capacity)
            Max_conductance = max(Max_conductance, Expected_conductance)
            Rows += 1

    Tolerances = {
        "current_A": 1e-6,
        "heat_W": 1e-6,
        "conductance_W_per_K": 1e-6,
        "heat_loss_W": 1e-6,
        "temperature_C": 1e-8,
    }

    print("INDEPENDENT THERMAL MODEL VALIDATION")
    print("=" * 72)
    print(f"Technology: {Technology}")
    print(f"Rows checked: {Rows:,}")
    print(f"Cooling medium: {Cooling}")
    print(f"DC bus voltage: {Voltage:.3f} V")
    print(f"Initial internal resistance: {Resistance:.6f} ohm")
    print(f"Heat transfer coefficient: {H:.3f} W/(m2 K)")
    print(f"Effective heat transfer area per module: {Area:.3f} m2")
    print(f"Specific heat capacity: {Cp:.3f} J/(kg K)")
    print(f"Battery temperature range: {Min_temperature:.4f} to {Max_temperature:.4f} °C")
    print(f"Maximum battery current: {Max_current:.4f} A")
    print(f"Maximum Joule heat generation: {Max_heat:.4f} W")
    print(f"Maximum thermal conductance: {Max_conductance:.4f} W/K")
    print(f"Maximum total thermal capacity: {Max_thermal_capacity:.2f} J/K")
    print()
    print("MAXIMUM ABSOLUTE DEVIATION FROM INDEPENDENT EQUATIONS")
    All_passed = True
    for Key, Error in Max_errors.items():
        Passed = Error <= Tolerances[Key]
        All_passed = All_passed and Passed
        print(f"{'PASS' if Passed else 'FAIL'}  {Key}: {Error:.12g} (tolerance {Tolerances[Key]:.1g})")
    print()
    print(f"Overall: {'ALL CHECKS PASSED' if All_passed else 'VALIDATION CHECKS FAILED'}")
    if not All_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
