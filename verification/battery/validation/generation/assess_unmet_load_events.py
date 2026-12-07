"""Assess consecutive unmet-load events in a saved EES simulation CSV.

An unmet-load event is a sequence of consecutive simulation time steps for
which Unmet_load is greater than the selected tolerance. Events are continued
across CSV chunk boundaries.

Example from the DSE project root:
    python .\\verification\\battery\\validation\\generation\\assess_unmet_load_events.py \\
        --input .\\EES-model\\outputs\\simulation_results_NFPP.csv \\
        --time-step 30 --max-event-hours 24 --max-total-hours 44

Example from the EES-model directory:
    python ..\\verification\\battery\\validation\\generation\\assess_unmet_load_events.py \\
        --input outputs\\simulation_results_NFPP.csv \\
        --time-step 30 --max-event-hours 24 --max-total-hours 44

This is a post-processing assessment of the saved simulation output. It does
not rerun or independently validate the physical generation or battery model.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def assess_unmet_load_events(
    File_path: Path,
    Time_step: float,
    Maximum_event_hours: float = 24.0,
    Maximum_total_hours: float = 44.0,
    Tolerance: float = 1e-6,
    Chunk_size: int = 250_000,
) -> dict:
    """Calculate unmet-load event durations and energy from a results CSV."""
    if not File_path.is_file():
        raise FileNotFoundError(f"Simulation output not found: {File_path}")
    if Time_step <= 0:
        raise ValueError("Time_step must be greater than zero.")
    if Maximum_event_hours <= 0 or Maximum_total_hours <= 0:
        raise ValueError("Event and total-hour limits must be greater than zero.")
    if Tolerance < 0:
        raise ValueError("Tolerance cannot be negative.")
    if Chunk_size <= 0:
        raise ValueError("Chunk_size must be greater than zero.")

    Required_columns = ["Time", "Unmet_load"]
    Header = pd.read_csv(File_path, nrows=0).columns.tolist()
    Missing_columns = [Column for Column in Required_columns if Column not in Header]
    if Missing_columns:
        raise ValueError("Missing required columns: " + ", ".join(Missing_columns))

    Dt_hours = Time_step / 3600.0
    Rows = 0
    Missing_values = 0
    Negative_unmet_values = 0
    Incorrect_time_intervals = 0
    Previous_time = None

    Total_unmet_steps = 0
    Total_unmet_hours = 0.0
    Total_unmet_energy_kWh = 0.0
    Event_count = 0
    Event_durations_hours: list[float] = []
    Event_energies_kWh: list[float] = []
    Current_event_steps = 0
    Current_event_energy_kWh = 0.0
    Maximum_unmet_power_kW = 0.0

    for Chunk in pd.read_csv(
        File_path,
        usecols=Required_columns,
        chunksize=Chunk_size,
    ):
        Rows += len(Chunk)
        Missing_values += int(Chunk[Required_columns].isna().sum().sum())

        # Missing values cannot be silently dropped: doing so could join two
        # separate events or conceal a gap in the simulation timeline.
        if Chunk[Required_columns].isna().any().any():
            raise ValueError("Missing Time or Unmet_load values in simulation output.")

        Time_values = Chunk["Time"].to_numpy(dtype=float)
        Unmet_values = Chunk["Unmet_load"].to_numpy(dtype=float)

        if not np.isfinite(Time_values).all() or not np.isfinite(Unmet_values).all():
            raise ValueError("Non-finite Time or Unmet_load values in simulation output.")

        if Previous_time is not None:
            if abs((Time_values[0] - Previous_time) - Time_step) > max(1e-9, Time_step * 1e-9):
                Incorrect_time_intervals += 1
        if len(Time_values) > 1:
            Incorrect_time_intervals += int(
                np.count_nonzero(
                    np.abs(np.diff(Time_values) - Time_step) > max(1e-9, Time_step * 1e-9)
                )
            )
        Previous_time = float(Time_values[-1])

        Negative_unmet_values += int(np.count_nonzero(Unmet_values < -Tolerance))
        if Negative_unmet_values:
            raise ValueError("Negative Unmet_load values found in simulation output.")

        Event_mask = Unmet_values > Tolerance
        Total_unmet_steps += int(np.count_nonzero(Event_mask))
        Total_unmet_hours += float(np.count_nonzero(Event_mask)) * Dt_hours
        Total_unmet_energy_kWh += float(np.maximum(Unmet_values, 0.0).sum()) * Dt_hours
        if Event_mask.any():
            Maximum_unmet_power_kW = max(
                Maximum_unmet_power_kW,
                float(Unmet_values[Event_mask].max()),
            )

        # Iterate through this chunk's event mask so an event can continue
        # correctly across chunk boundaries.
        for Is_unmet, Unmet_power in zip(Event_mask, Unmet_values):
            if Is_unmet:
                Current_event_steps += 1
                Current_event_energy_kWh += max(float(Unmet_power), 0.0) * Dt_hours
            elif Current_event_steps > 0:
                Event_count += 1
                Event_durations_hours.append(Current_event_steps * Dt_hours)
                Event_energies_kWh.append(Current_event_energy_kWh)
                Current_event_steps = 0
                Current_event_energy_kWh = 0.0

    # Close an event that reaches the final row of the file.
    if Current_event_steps > 0:
        Event_count += 1
        Event_durations_hours.append(Current_event_steps * Dt_hours)
        Event_energies_kWh.append(Current_event_energy_kWh)

    if Rows == 0:
        raise ValueError("Simulation output contains no data rows.")

    Longest_event_hours = max(Event_durations_hours, default=0.0)
    Average_event_hours = (
        float(np.mean(Event_durations_hours)) if Event_durations_hours else 0.0
    )
    Maximum_event_energy_kWh = max(Event_energies_kWh, default=0.0)
    Total_duration_hours = Rows * Dt_hours
    Total_unmet_percentage = (
        100.0 * Total_unmet_hours / Total_duration_hours
        if Total_duration_hours > 0 else 0.0
    )

    Checks = {
        "time_intervals": Incorrect_time_intervals == 0,
        "total_unmet_time": Total_unmet_hours <= Maximum_total_hours + 1e-9,
        "longest_unmet_event": Longest_event_hours <= Maximum_event_hours + 1e-9,
    }

    return {
        "file": str(File_path),
        "rows": Rows,
        "duration_days": Total_duration_hours / 24.0,
        "missing_values": Missing_values,
        "incorrect_time_intervals": Incorrect_time_intervals,
        "negative_unmet_values": Negative_unmet_values,
        "total_unmet_steps": Total_unmet_steps,
        "total_unmet_hours": Total_unmet_hours,
        "total_unmet_percentage": Total_unmet_percentage,
        "event_count": Event_count,
        "average_event_hours": Average_event_hours,
        "longest_event_hours": Longest_event_hours,
        "maximum_event_energy_kWh": Maximum_event_energy_kWh,
        "total_unmet_energy_kWh": Total_unmet_energy_kWh,
        "maximum_unmet_power_kW": Maximum_unmet_power_kW,
        "maximum_event_hours_limit": Maximum_event_hours,
        "maximum_total_hours_limit": Maximum_total_hours,
        "checks": Checks,
        "all_checks_passed": all(Checks.values()),
    }


def main() -> None:
    Parser = argparse.ArgumentParser(
        description="Assess unmet-load events against duration and total-outage limits."
    )
    Parser.add_argument("--input", required=True, type=Path, help="Simulation results CSV")
    Parser.add_argument("--time-step", required=True, type=float, help="Time step in seconds")
    Parser.add_argument("--max-event-hours", type=float, default=24.0, help="Maximum allowed consecutive unmet-load event in hours")
    Parser.add_argument("--max-total-hours", type=float, default=44.0, help="Maximum allowed total unmet-load time in hours")
    Parser.add_argument("--tolerance", type=float, default=1e-6, help="Unmet-load threshold in kW")
    Parser.add_argument("--chunk-size", type=int, default=250_000, help="CSV rows processed per chunk")
    Args = Parser.parse_args()

    R = assess_unmet_load_events(
        File_path=Args.input,
        Time_step=Args.time_step,
        Maximum_event_hours=Args.max_event_hours,
        Maximum_total_hours=Args.max_total_hours,
        Tolerance=Args.tolerance,
        Chunk_size=Args.chunk_size,
    )

    print("\nUNMET-LOAD EVENT ASSESSMENT")
    print("=" * 72)
    print(f"File: {R['file']}")
    print(f"Rows: {R['rows']:,}")
    print(f"Duration: {R['duration_days']:.2f} days")
    print(f"Missing values: {R['missing_values']}")
    print(f"Incorrect time intervals: {R['incorrect_time_intervals']}")
    print(f"Negative unmet-load values: {R['negative_unmet_values']}")

    print("\nUNMET-LOAD EVENTS")
    print(f"Total unmet-load time: {R['total_unmet_hours']:.2f} h")
    print(f"Percentage of simulation time: {R['total_unmet_percentage']:.2f}%")
    print(f"Number of separate events: {R['event_count']}")
    print(f"Average event duration: {R['average_event_hours']:.2f} h")
    print(f"Longest continuous event: {R['longest_event_hours']:.2f} h")
    print(f"Maximum unmet energy in one event: {R['maximum_event_energy_kWh']:.2f} kWh")
    print(f"Total unmet energy: {R['total_unmet_energy_kWh']:.2f} kWh")
    print(f"Maximum unmet power: {R['maximum_unmet_power_kW']:.3f} kW")

    print("\nREQUIREMENT CHECKS")
    print(f"Maximum event duration: {R['maximum_event_hours_limit']:.2f} h")
    print(f"Maximum total unmet-load time: {R['maximum_total_hours_limit']:.2f} h")
    for Name, Passed in R["checks"].items():
        print(f"{'PASS' if Passed else 'FAIL'}  {Name}")
    print(f"\nOverall: {'ALL CHECKS PASSED' if R['all_checks_passed'] else 'ONE OR MORE CHECKS FAILED'}")
    print("\nNOTE: Events are based on consecutive saved time steps with Unmet_load above tolerance.")
    print("This assesses the simulated output against the stated limits; it does not independently validate physical model accuracy.")


if __name__ == "__main__":
    main()
