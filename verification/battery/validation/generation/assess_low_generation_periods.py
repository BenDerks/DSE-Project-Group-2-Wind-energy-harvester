"""Assess periods when generation is below the electrical load.

This is a profile/reliability assessment of an existing simulation output. It
estimates the energy that would need to be supplied by storage while
instantaneous generation is below the specified load. It does not simulate
battery SOC, charging limits, or power losses.

Example (run from the EES-model directory):
    python ..\\verification\\battery\\validation\\generation\\assess_low_generation_periods.py \\
        --input outputs\\simulation_results_NFPP.csv --time-step 30 --load-power 20
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def assess_low_generation_periods(
    File_path: Path,
    Time_step: float,
    Load_power: float,
    Chunk_size: int = 500_000,
) -> dict:
    if Time_step <= 0:
        raise ValueError("Time_step must be greater than zero.")
    if Load_power < 0:
        raise ValueError("Load_power cannot be negative.")
    if not File_path.is_file():
        raise FileNotFoundError(f"Generation output file not found: {File_path}")

    Required_columns = ["Time", "Generation"]
    Row_count = 0
    Missing_count = 0
    Negative_count = 0
    Previous_time = None
    Incorrect_interval_count = 0

    Below_load_steps = 0
    Event_count = 0
    Current_event_steps = 0
    Current_event_deficit_kWh = 0.0
    Longest_event_steps = 0
    Maximum_event_deficit_kWh = 0.0
    Total_deficit_kWh = 0.0

    Daily_energy_kWh = []
    Current_day_energy_kWh = 0.0
    Current_day_steps = 0
    Steps_per_day = round(86400 / Time_step)
    if abs(Steps_per_day * Time_step - 86400) > 1e-6:
        raise ValueError("Time_step must divide evenly into 24 hours for daily statistics.")

    for Chunk in pd.read_csv(File_path, usecols=Required_columns, chunksize=Chunk_size):
        Row_count += len(Chunk)
        Missing_count += int(Chunk["Time"].isna().sum() + Chunk["Generation"].isna().sum())

        for Time_value, Generation_value in Chunk[["Time", "Generation"]].itertuples(index=False, name=None):
            if pd.isna(Time_value) or pd.isna(Generation_value):
                continue

            Time_value = float(Time_value)
            Generation_value = float(Generation_value)

            if Previous_time is not None and abs((Time_value - Previous_time) - Time_step) > 1e-6:
                Incorrect_interval_count += 1
            Previous_time = Time_value

            if Generation_value < 0:
                Negative_count += 1

            Current_day_energy_kWh += Generation_value * Time_step / 3600
            Current_day_steps += 1

            if Generation_value < Load_power:
                Below_load_steps += 1
                Current_event_steps += 1
                Step_deficit_kWh = (Load_power - Generation_value) * Time_step / 3600
                Current_event_deficit_kWh += Step_deficit_kWh
                Total_deficit_kWh += Step_deficit_kWh
            else:
                if Current_event_steps > 0:
                    Event_count += 1
                    Longest_event_steps = max(Longest_event_steps, Current_event_steps)
                    Maximum_event_deficit_kWh = max(
                        Maximum_event_deficit_kWh, Current_event_deficit_kWh
                    )
                    Current_event_steps = 0
                    Current_event_deficit_kWh = 0.0

            if Current_day_steps == Steps_per_day:
                Daily_energy_kWh.append(Current_day_energy_kWh)
                Current_day_energy_kWh = 0.0
                Current_day_steps = 0

    if Current_event_steps > 0:
        Event_count += 1
        Longest_event_steps = max(Longest_event_steps, Current_event_steps)
        Maximum_event_deficit_kWh = max(
            Maximum_event_deficit_kWh, Current_event_deficit_kWh
        )

    if Current_day_steps > 0:
        Daily_energy_kWh.append(Current_day_energy_kWh)

    Valid_steps = Row_count - Missing_count
    Total_hours = Valid_steps * Time_step / 3600
    Below_load_hours = Below_load_steps * Time_step / 3600

    Daily_series = pd.Series(Daily_energy_kWh, dtype="float64")
    Daily_metrics = {
        "days": int(Daily_series.count()),
        "minimum_kWh": float(Daily_series.min()) if not Daily_series.empty else None,
        "mean_kWh": float(Daily_series.mean()) if not Daily_series.empty else None,
        "median_kWh": float(Daily_series.median()) if not Daily_series.empty else None,
        "maximum_kWh": float(Daily_series.max()) if not Daily_series.empty else None,
        "p10_kWh": float(Daily_series.quantile(0.10)) if not Daily_series.empty else None,
        "p90_kWh": float(Daily_series.quantile(0.90)) if not Daily_series.empty else None,
    }

    return {
        "file": str(File_path),
        "rows": Row_count,
        "time_step_s": Time_step,
        "load_power_kW": Load_power,
        "duration_days": Total_hours / 24,
        "missing_values": Missing_count,
        "incorrect_time_intervals": Incorrect_interval_count,
        "negative_generation_values": Negative_count,
        "below_load_hours": Below_load_hours,
        "below_load_percent": 100 * Below_load_hours / Total_hours if Total_hours else 0.0,
        "low_generation_events": Event_count,
        "longest_event_hours": Longest_event_steps * Time_step / 3600,
        "total_energy_deficit_kWh": Total_deficit_kWh,
        "maximum_event_energy_deficit_kWh": Maximum_event_deficit_kWh,
        "daily_generation": Daily_metrics,
    }


def main() -> None:
    Parser = argparse.ArgumentParser(
        description="Assess low-generation periods relative to the electrical load."
    )
    Parser.add_argument("--input", required=True, type=Path, help="Simulation output CSV")
    Parser.add_argument("--time-step", required=True, type=float, help="Time step in seconds")
    Parser.add_argument("--load-power", required=True, type=float, help="Electrical load in kW")
    Args = Parser.parse_args()

    Results = assess_low_generation_periods(Args.input, Args.time_step, Args.load_power)

    print("\nLOW GENERATION PERIOD ASSESSMENT")
    print("=" * 72)
    print(f"File: {Results['file']}")
    print(f"Rows: {Results['rows']:,}")
    print(f"Duration: {Results['duration_days']:.2f} days")
    print(f"Time step: {Results['time_step_s']:g} s")
    print(f"Load power: {Results['load_power_kW']:.2f} kW")
    print(f"Missing values: {Results['missing_values']}")
    print(f"Incorrect time intervals: {Results['incorrect_time_intervals']}")
    print(f"Negative generation values: {Results['negative_generation_values']}")

    print("\nLOW-GENERATION PERIODS")
    print(f"Total time below load: {Results['below_load_hours']:.2f} h")
    print(f"Percentage of time below load: {Results['below_load_percent']:.2f}%")
    print(f"Number of low-generation events: {Results['low_generation_events']}")
    print(f"Longest continuous event: {Results['longest_event_hours']:.2f} h")
    print(f"Total energy deficit: {Results['total_energy_deficit_kWh']:.2f} kWh")
    print(
        "Maximum energy deficit during one continuous event: "
        f"{Results['maximum_event_energy_deficit_kWh']:.2f} kWh"
    )

    print("\nDAILY GENERATION ENERGY")
    Daily = Results["daily_generation"]
    print(f"Number of daily periods: {Daily['days']}")
    print(f"Minimum: {Daily['minimum_kWh']:.2f} kWh/day")
    print(f"10th percentile: {Daily['p10_kWh']:.2f} kWh/day")
    print(f"Median: {Daily['median_kWh']:.2f} kWh/day")
    print(f"Mean: {Daily['mean_kWh']:.2f} kWh/day")
    print(f"90th percentile: {Daily['p90_kWh']:.2f} kWh/day")
    print(f"Maximum: {Daily['maximum_kWh']:.2f} kWh/day")

    print(
        "\nNOTE: Energy deficit is the theoretical energy needed to cover the load "
        "while generation is below load. This is not a battery simulation and "
        "does not include efficiency, SOC limits, or charging constraints."
    )


if __name__ == "__main__":
    main()
