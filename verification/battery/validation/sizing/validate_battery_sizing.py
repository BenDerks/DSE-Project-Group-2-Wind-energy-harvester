"""Independent reference check for NFPP battery sizing.

Uses the saved simulation CSV's Generation and Load columns as the fixed input
profile, then independently re-simulates candidate module counts using the
same stated sizing requirements. It does not import the EES model functions.
"""

import argparse
import math
import tomllib
from pathlib import Path

import pandas as pd


def load_config(path: Path):
    with path.open("rb") as file:
        return tomllib.load(file)


def simulate_candidate(csv_path, Config, Battery, Module_count, Chunk_size):
    Capacity = Module_count * Battery["module_capacity"]
    Energy = Capacity * Config["battery"]["initial_soc"]
    Min_energy = Capacity * Battery["min_soc"]
    Max_energy = Capacity * Battery["max_soc"]
    Dt_hours = Config["simulation"]["time_step"] / 3600.0

    Cumulative_outage_hours = 0.0
    Current_outage_hours = 0.0
    Longest_outage_hours = 0.0
    Total_unmet_energy = 0.0

    for Chunk in pd.read_csv(
        csv_path, usecols=["Generation", "Load"], chunksize=Chunk_size
    ):
        for Generation, Load in Chunk.itertuples(index=False, name=None):
            Excess = max(float(Generation) - float(Load), 0.0)
            Unmet_before_battery = max(float(Load) - float(Generation), 0.0)
            Energy = min(Energy, Max_energy)
            Charge_power = 0.0
            Discharge_power = 0.0

            if Excess > 0.0:
                Available_capacity = max(0.0, Max_energy - Energy)
                Max_charge_from_capacity = Available_capacity / (
                    Battery["charge_efficiency"] * Dt_hours
                )
                Charge_power = min(
                    Excess,
                    Config["battery"]["max_charge_power"],
                    Max_charge_from_capacity,
                )
                Energy += Charge_power * Battery["charge_efficiency"] * Dt_hours

            elif Unmet_before_battery > 0.0:
                Available_energy = max(0.0, Energy - Min_energy)
                Max_discharge_from_energy = (
                    Available_energy * Battery["discharge_efficiency"] / Dt_hours
                )
                Discharge_power = min(
                    Unmet_before_battery,
                    Config["battery"]["max_discharge_power"],
                    Max_discharge_from_energy,
                )
                Energy -= Discharge_power / Battery["discharge_efficiency"] * Dt_hours

            Unmet = max(0.0, Unmet_before_battery - Discharge_power)
            Total_unmet_energy += Unmet * Dt_hours

            if Unmet > 1e-9:
                Current_outage_hours += Dt_hours
                Cumulative_outage_hours += Dt_hours
                Longest_outage_hours = max(Longest_outage_hours, Current_outage_hours)
            else:
                Current_outage_hours = 0.0

    Final_SOC = Energy / Capacity
    Max_single = Config["requirements"].get("maximum_single_outage_hours", 24.0)
    Max_total = Config["requirements"].get("maximum_cumulative_outage_hours", 44.0)
    Min_final_SOC = Battery["min_soc"]
    Passed = (
        Longest_outage_hours <= Max_single + 1e-9
        and Cumulative_outage_hours <= Max_total + 1e-9
        and Final_SOC >= Min_final_SOC - 1e-9
    )
    return {
        "modules": Module_count,
        "capacity_kWh": Capacity,
        "final_SOC": Final_SOC,
        "total_outage_h": Cumulative_outage_hours,
        "longest_outage_h": Longest_outage_hours,
        "unmet_energy_kWh": Total_unmet_energy,
        "passed": Passed,
    }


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

    Config = load_config(Config_path)
    Technology = Config["battery"]["technologies"][0]
    Battery = Config["battery"][Technology]
    Load_power = Config["load"]["power"]
    Autonomy = Config["requirements"]["autonomy_hours"]
    Usable_fraction = (Battery["max_soc"] - Battery["min_soc"]) * Battery["discharge_efficiency"]
    Required_capacity = Load_power * Autonomy / Usable_fraction
    Initial_modules = math.ceil(Required_capacity / Battery["module_capacity"])

    Selected = None
    Tested = []
    for Module_count in range(Initial_modules, Initial_modules + 100):
        Result = simulate_candidate(Csv_path, Config, Battery, Module_count, Args.chunk_size)
        Tested.append(Result)
        if Result["passed"]:
            Selected = Result
            break
    if Selected is None:
        raise RuntimeError("No passing module count found in the 100-count search range.")

    Installed_capacity = Selected["capacity_kWh"]
    Mass = Installed_capacity / Battery["specific_energy"]
    Volume = Installed_capacity / Battery["volumetric_energy_density"]
    Thermal_capacity = Mass * Battery["specific_heat_capacity"]
    Available_autonomy = (
        Installed_capacity * (Battery["max_soc"] - Battery["min_soc"])
        * Battery["discharge_efficiency"] / Load_power
    )

    print("INDEPENDENT BATTERY SIZING VALIDATION")
    print("=" * 72)
    print(f"Technology: {Technology}")
    print(f"Load: {Load_power:.3f} kW")
    print(f"Autonomy requirement: {Autonomy:.3f} h")
    print(f"SOC window: {Battery['min_soc']:.3f}–{Battery['max_soc']:.3f}")
    print(f"Discharge efficiency: {Battery['discharge_efficiency']:.4f}")
    print(f"Required nominal capacity (hand calculation): {Required_capacity:.3f} kWh")
    print(f"Initial module count: {Initial_modules}")
    print()
    print("TIME-SERIES SIZING REFERENCE CHECK")
    print(f"Outage limits from TOML: {Config['requirements'].get('maximum_single_outage_hours', 24.0):.2f} h single; "
          f"{Config['requirements'].get('maximum_cumulative_outage_hours', 44.0):.2f} h cumulative")
    print(f"Minimum passing module count: {Selected['modules']}")
    print(f"Installed capacity: {Installed_capacity:.2f} kWh")
    print(f"Final SOC in independent replay: {Selected['final_SOC']:.4%}")
    print(f"Total unmet-load time: {Selected['total_outage_h']:.3f} h")
    print(f"Longest outage: {Selected['longest_outage_h']:.3f} h")
    print(f"Total unmet energy: {Selected['unmet_energy_kWh']:.3f} kWh")
    print()
    print("SYSTEM PROPERTIES FROM CONFIGURED SYSTEM-LEVEL VALUES")
    print(f"Battery mass: {Mass:.2f} kg")
    print(f"Battery volume: {Volume:.3f} m3")
    print(f"Total thermal capacity: {Thermal_capacity:.2f} J/K")
    print(f"Available autonomy at initial SOH: {Available_autonomy:.3f} h")
    print()
    print("CANDIDATE CHECKS")
    for Result in Tested[-3:]:
        print(
            f"{Result['modules']:>3} modules | {Result['capacity_kWh']:>7.1f} kWh | "
            f"outage {Result['total_outage_h']:>7.3f} h | "
            f"longest {Result['longest_outage_h']:>6.3f} h | "
            f"final SOC {Result['final_SOC']:>7.3%} | "
            f"{'PASS' if Result['passed'] else 'FAIL'}"
        )

    # The simulation output should start with the independently selected fleet size.
    First_row = pd.read_csv(Csv_path, usecols=["Number_of_modules", "Installed_capacity"], nrows=1).iloc[0]
    Output_modules = int(First_row["Number_of_modules"])
    Output_capacity = float(First_row["Installed_capacity"])
    Match = Output_modules == Selected["modules"] and math.isclose(
        Output_capacity, Installed_capacity, rel_tol=0.0, abs_tol=1e-6
    )
    print()
    print(f"Saved simulation starts with {Output_modules} modules / {Output_capacity:.2f} kWh")
    print(f"Independent sizing matches saved simulation: {'PASS' if Match else 'FAIL'}")
    if not Match:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
