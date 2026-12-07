"""Descriptive assessment of generation profiles in an EES simulation output CSV.

This script checks data quality and internal consistency. It does NOT establish
that the underlying physical wind/solar generation model is valid.

Example (run from the EES-model directory):
    python ..\\verification\\battery\\validation\\generation\\analyse_generation_profile.py \\
        --input outputs\\simulation_results_NFPP.csv --time-step 30
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


POWER_COLUMNS = [
    "Generation",
    "Wind_power_kW",
    "Solar_power_kW",
    "Wind_Solar_power_kW",
]


def analyse_profile(File_path: Path, Time_step: float, Chunk_size: int = 500_000) -> dict:
    if Time_step <= 0:
        raise ValueError("Time_step must be greater than zero.")
    if not File_path.is_file():
        raise FileNotFoundError(f"Generation output file not found: {File_path}")

    Required_columns = ["Time", *POWER_COLUMNS]
    Stats = {
        Column: {
            "count": 0,
            "sum": 0.0,
            "min": float("inf"),
            "max": float("-inf"),
            "zero_count": 0,
            "negative_count": 0,
            "missing_count": 0,
        }
        for Column in POWER_COLUMNS
    }

    Row_count = 0
    Time_missing_count = 0
    Time_step_error_count = 0
    Previous_time = None
    Maximum_source_sum_error = 0.0

    for Chunk in pd.read_csv(File_path, usecols=Required_columns, chunksize=Chunk_size):
        Row_count += len(Chunk)
        Time_missing_count += int(Chunk["Time"].isna().sum())

        Time_values = Chunk["Time"].dropna()
        if Previous_time is not None and not Time_values.empty:
            First_interval = float(Time_values.iloc[0]) - Previous_time
            if abs(First_interval - Time_step) > 1e-6:
                Time_step_error_count += 1

        if len(Time_values) > 1:
            Intervals = Time_values.diff().dropna()
            Time_step_error_count += int(((Intervals - Time_step).abs() > 1e-6).sum())
        if not Time_values.empty:
            Previous_time = float(Time_values.iloc[-1])

        for Column in POWER_COLUMNS:
            Values = Chunk[Column]
            Stats[Column]["missing_count"] += int(Values.isna().sum())
            Valid_values = Values.dropna()
            if not Valid_values.empty:
                Stats[Column]["count"] += len(Valid_values)
                Stats[Column]["sum"] += float(Valid_values.sum())
                Stats[Column]["min"] = min(Stats[Column]["min"], float(Valid_values.min()))
                Stats[Column]["max"] = max(Stats[Column]["max"], float(Valid_values.max()))
                Stats[Column]["zero_count"] += int((Valid_values == 0).sum())
                Stats[Column]["negative_count"] += int((Valid_values < 0).sum())

        Source_sum = Chunk["Wind_power_kW"] + Chunk["Solar_power_kW"]
        Difference = (Chunk["Generation"] - Source_sum).abs().dropna()
        if not Difference.empty:
            Maximum_source_sum_error = max(Maximum_source_sum_error, float(Difference.max()))

    Results = {
        "file": str(File_path),
        "rows": Row_count,
        "time_step_s": Time_step,
        "duration_days": Row_count * Time_step / 86400,
        "time_missing_count": Time_missing_count,
        "time_step_error_count": Time_step_error_count,
        "maximum_generation_vs_wind_plus_solar_error_kW": Maximum_source_sum_error,
        "profiles": {},
    }

    for Column, Values in Stats.items():
        Count = Values["count"]
        Results["profiles"][Column] = {
            "mean_kW": Values["sum"] / Count if Count else None,
            "minimum_kW": Values["min"] if Count else None,
            "maximum_kW": Values["max"] if Count else None,
            "energy_kWh": Values["sum"] * Time_step / 3600,
            "zero_percent": 100 * Values["zero_count"] / Count if Count else None,
            "negative_count": Values["negative_count"],
            "missing_count": Values["missing_count"],
        }

    return Results


def main() -> None:
    Parser = argparse.ArgumentParser(description="Assess generation profiles in an EES output CSV.")
    Parser.add_argument("--input", required=True, type=Path, help="Path to simulation_results_*.csv")
    Parser.add_argument("--time-step", required=True, type=float, help="Simulation time step in seconds")
    Args = Parser.parse_args()

    Results = analyse_profile(Args.input, Args.time_step)

    print("\nGENERATION PROFILE ASSESSMENT")
    print("=" * 72)
    print(f"File: {Results['file']}")
    print(f"Rows: {Results['rows']:,}")
    print(f"Time step: {Results['time_step_s']:g} s")
    print(f"Duration: {Results['duration_days']:.2f} days")
    print(f"Missing timestamps: {Results['time_missing_count']}")
    print(f"Incorrect time intervals: {Results['time_step_error_count']}")
    print(
        "Maximum |Generation - (Wind + Solar)|: "
        f"{Results['maximum_generation_vs_wind_plus_solar_error_kW']:.9f} kW"
    )
    print("\nPROFILE METRICS")
    for Column, Metrics in Results["profiles"].items():
        print(f"\n{Column}")
        print(f"  Mean power: {Metrics['mean_kW']:.3f} kW")
        print(f"  Minimum power: {Metrics['minimum_kW']:.3f} kW")
        print(f"  Maximum power: {Metrics['maximum_kW']:.3f} kW")
        print(f"  Energy: {Metrics['energy_kWh']:.2f} kWh")
        print(f"  Zero-production time: {Metrics['zero_percent']:.2f}%")
        print(f"  Negative values: {Metrics['negative_count']}")
        print(f"  Missing values: {Metrics['missing_count']}")

    print("\nNOTE: These are data-quality and profile-descriptive checks, not proof of physical model validity.")


if __name__ == "__main__":
    main()
