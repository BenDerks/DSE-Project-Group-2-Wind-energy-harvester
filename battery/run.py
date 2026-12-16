"""
run.py - Battery (EES) module: simulate the selected battery technologies -> values.json
=========================================================================================

Runs on its own (or F5 in Spyder):
    python battery/run.py         simulate every technology in user_config.toml, then write
                                  the first one to the 'battery' section of values.json

Settings (technologies, load, autonomy, input files) are in battery/user_config.toml.
Input time series go in battery/inputs/data/ (not in git). Results, plots and
battery_comparison.csv go to battery/outputs/.
"""

import os
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))   # repo root, for values.py
sys.path.insert(0, str(HERE))          # battery code imports inputs, models, ... directly

from values import put                                         # noqa: E402
import main as ees                                             # noqa: E402
from inputs.config_loader import load_config                   # noqa: E402
from analysis.battery_sizing import calculate_system_properties  # noqa: E402


def write_values():
    """Write the first technology in user_config.toml to the 'battery' section of values.json."""
    Config = load_config()
    Technologies = Config["battery"]["technologies"]
    Technology = Technologies[0]
    Comparison = pd.read_csv(HERE / "outputs" / "battery_comparison.csv")
    Row = Comparison.set_index("Technology").loc[Technology]
    Capacity = float(Row["Final_installed_capacity_kWh"])
    System = calculate_system_properties(Capacity, Config["battery_configurations"][Technology])
    put('battery',
        technology=(Technology, '-'),
        capacity=(round(Capacity, 1), 'kWh'),
        modules=(int(Row["Final_number_of_modules"]), '-'),
        mass=(round(System["Total_battery_mass"], 1), 'kg'),
        volume=(round(System["Total_battery_volume"], 3), 'm^3'))
    if len(Technologies) > 1:
        print(f"Note: only {Technology} written to values.json (first of {Technologies})")
    return Technology, Capacity, System


if __name__ == '__main__':
    os.chdir(HERE)                     # main.py writes outputs/ relative to the working directory
    ees.main()
    Technology, Capacity, System = write_values()
    print(f"\n{Technology}: {Capacity:.1f} kWh, {System['Total_battery_mass']:.0f} kg, "
          f"{System['Total_battery_volume']:.2f} m3 -> values.json (battery)")
