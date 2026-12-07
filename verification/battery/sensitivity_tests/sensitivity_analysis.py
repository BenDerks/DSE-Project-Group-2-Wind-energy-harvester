
import copy
import io
import os
import sys
import tempfile

from contextlib import redirect_stdout
from pathlib import Path

# ------------------------------------------------------------
# PROJECT PATH
# ------------------------------------------------------------

Script_path = Path(__file__).resolve()

Project_root = Script_path.parents[3]

# EES-model is located inside the GitHub repository
if not (Project_root / "main.py").exists():

    Project_root = Project_root / "EES-model"

if not (Project_root / "main.py").exists():
    raise FileNotFoundError(
        "Could not locate EES-model/main.py"
    )

if str(Project_root) not in sys.path:
    sys.path.insert(0, str(Project_root))

# Run from the EES-model directory
os.chdir(Project_root)
# ------------------------------------------------------------
# PROJECT IMPORTS
# ------------------------------------------------------------

from inputs.config_loader import (
    load_config,
    validate_config,
    prepare_battery_configurations
)

from inputs.time_series_input import load_time_series

from analysis.battery_sizing import calculate_system_properties

from main import run_simulation


# ------------------------------------------------------------
# SENSITIVITY SETTINGS
# ------------------------------------------------------------

Technology = "NFPP"

Sensitivity_parameters = {

    "Load power": {
        "path": ("load", "power"),
        "values": [15.0, 25.0, 30.0],
        "unit": "kW"
    },

    "Initial SOC": {
        "path": ("battery", "initial_soc"),
        "values": [0.65, 0.725, 0.875, 0.95],
        "unit": "%"
    },

    "Maximum discharge power": {
        "path": ("battery", "max_discharge_power"),
        "values": [15.0, 20.0, 25.0, 40.0],
        "unit": "kW"
    },

    "Maximum charge power": {
        "path": ("battery", "max_charge_power"),
        "values": [50.0, 100.0, 150.0, 250.0],
        "unit": "kW"
    }
}


# Preliminary screening thresholds.
# These are analysis thresholds, not formal system requirements.

Capacity_change_threshold = 0.10
Outage_change_threshold_hours = 1.0
Unmet_energy_change_threshold = 0.10


# ------------------------------------------------------------
# CONFIGURATION
# ------------------------------------------------------------

def modify_config(Config, Parameter_path, Value):

    Modified_config = copy.deepcopy(Config)

    Section = Modified_config

    for Key in Parameter_path[:-1]:
        Section = Section[Key]

    Section[Parameter_path[-1]] = Value

    validate_config(Modified_config)

    prepare_battery_configurations(Modified_config)

    return Modified_config


# ------------------------------------------------------------
# RUN ONE SIMULATION
# ------------------------------------------------------------

def run_sensitivity_case(Config):

    Battery_config = Config["battery_configurations"][Technology]

    # Every simulation gets a temporary output directory.
    # This prevents overwriting existing project results.

    Original_directory = Path.cwd()

    with tempfile.TemporaryDirectory(
        prefix="battery_sensitivity_"
    ) as Temporary_directory:

        try:

            os.chdir(Temporary_directory)

            # Suppress the extensive normal simulation output.
            with redirect_stdout(io.StringIO()):

                Data_iterator = load_time_series(Config)

                Results, Output_file, Performance_metrics = (
                    run_simulation(
                        Config,
                        Data_iterator,
                        Battery_config,
                        Technology
                    )
                )

        finally:

            os.chdir(Original_directory)

    # --------------------------------------------------------
    # Extract relevant results
    # --------------------------------------------------------

    Final_capacity = Results["Installed_capacity"].iloc[-1]

    System_properties = calculate_system_properties(
        Final_capacity,
        Battery_config
    )

    Summary = {

        "Installed_capacity": Final_capacity,

        "Number_of_modules": (
            Results["Number_of_modules"].iloc[-1]
        ),

        "Battery_mass": (
            System_properties["Total_battery_mass"]
        ),

        "Battery_volume": (
            System_properties["Total_battery_volume"]
        ),

        "Cumulative_outage": (
            Results["Cumulative_outage_hours"].iloc[-1]
        ),

        "Maximum_single_outage": (
            Results["Maximum_single_outage_hours"].iloc[-1]
        ),

        "Unmet_energy": (
            Performance_metrics["Total_unmet_energy_kWh"]
        ),

        "Final_SOH": (
            Results["Battery_SOH"].iloc[-1]
        ),

        "Total_degradation": (
            Results["Total_degradation"].iloc[-1]
        ),

        "Maximum_temperature": (
            Results["Battery_temperature"].max()
        ),

        "Total_modules_added": (
            Performance_metrics["Total_modules_added"]
        )
    }

    return Summary


# ------------------------------------------------------------
# BASELINE AND REQUIREMENT CHECK
# ------------------------------------------------------------

def run_baseline(Config):

    print("\nRunning baseline simulation...")

    Baseline_config = copy.deepcopy(Config)

    return run_sensitivity_case(Baseline_config)


def check_requirements(Summary, Config):

    Cumulative_limit = (
        Config["requirements"]["maximum_cumulative_outage_hours"]
    )

    Single_limit = (
        Config["requirements"]["maximum_single_outage_hours"]
    )

    Cumulative_exceeded = (
        Summary["Cumulative_outage"] > Cumulative_limit
    )

    Single_exceeded = (
        Summary["Maximum_single_outage"] > Single_limit
    )

    return Cumulative_exceeded or Single_exceeded


# ------------------------------------------------------------
# COMPARISON
# ------------------------------------------------------------

def compare_results(Baseline, Scenario, Config):

    Capacity_change = (
        Scenario["Installed_capacity"] -
        Baseline["Installed_capacity"]
    ) / Baseline["Installed_capacity"]

    Mass_change = (
        Scenario["Battery_mass"] -
        Baseline["Battery_mass"]
    ) / Baseline["Battery_mass"]

    Outage_change = (
        Scenario["Cumulative_outage"] -
        Baseline["Cumulative_outage"]
    )

    Unmet_energy_change = (
        Scenario["Unmet_energy"] -
        Baseline["Unmet_energy"]
    )

    # Check formal outage requirements first.

    if check_requirements(Scenario, Config):

        Status = "CRITICAL"

    else:

        Significant_change = (

            abs(Capacity_change) >= Capacity_change_threshold

            or abs(Mass_change) >= Capacity_change_threshold

            or abs(Outage_change) >= Outage_change_threshold_hours

            or Unmet_energy_change >= max(
                1.0,
                Baseline["Unmet_energy"] *
                Unmet_energy_change_threshold
            )
        )

        if Significant_change:
            Status = "SIGNIFICANT"

        else:
            Status = "MINOR"

    return {
        "Status": Status,
        "Capacity_change": Capacity_change * 100,
        "Mass_change": Mass_change * 100,
        "Outage_change": Outage_change,
        "Unmet_energy_change": Unmet_energy_change,
        "SOH_change": (
            Scenario["Final_SOH"] -
            Baseline["Final_SOH"]
        ) * 100
    }


# ------------------------------------------------------------
# PRINT RESULTS
# ------------------------------------------------------------

def print_baseline(Summary):

    print("\n" + "=" * 55)
    print("BASELINE RESULTS")
    print("=" * 55)

    print(
        f"Installed capacity: "
        f"{Summary['Installed_capacity']:.2f} kWh"
    )

    print(
        f"Number of modules: "
        f"{Summary['Number_of_modules']}"
    )

    print(
        f"Battery mass: "
        f"{Summary['Battery_mass']:.2f} kg"
    )

    print(
        f"Cumulative outage: "
        f"{Summary['Cumulative_outage']:.2f} hours"
    )

    print(
        f"Maximum single outage: "
        f"{Summary['Maximum_single_outage']:.2f} hours"
    )

    print(
        f"Total unmet energy: "
        f"{Summary['Unmet_energy']:.2f} kWh"
    )

    print(
        f"Final SOH: "
        f"{Summary['Final_SOH']:.2%}"
    )

    print(
        f"Maximum battery temperature: "
        f"{Summary['Maximum_temperature']:.2f} °C"
    )


def print_scenario(
    Parameter,
    Value,
    Unit,
    Comparison
):

    print("\n" + "-" * 55)

    if Unit == "%":
        Value_text = f"{Value:.1%}"
    else:
        Value_text = f"{Value:.1f} {Unit}"

    print(f"{Parameter}: {Value_text}")
    print(f"Conclusion: {Comparison['Status']}")

    print(
        f"Installed capacity change: "
        f"{Comparison['Capacity_change']:+.2f}%"
    )

    print(
        f"Battery mass change: "
        f"{Comparison['Mass_change']:+.2f}%"
    )

    print(
        f"Cumulative outage change: "
        f"{Comparison['Outage_change']:+.2f} hours"
    )

    print(
        f"Unmet energy change: "
        f"{Comparison['Unmet_energy_change']:+.2f} kWh"
    )

    print(
        f"SOH change: "
        f"{Comparison['SOH_change']:+.3f} percentage points"
    )


# ------------------------------------------------------------
# MAIN SENSITIVITY ANALYSIS
# ------------------------------------------------------------

def main():

    print("\n" + "=" * 55)
    print("BATTERY SENSITIVITY ANALYSIS")
    print(f"Technology: {Technology}")
    print("=" * 55)

    # Load original configuration.

    Base_config = load_config()

    # Run baseline only once.

    Baseline = run_baseline(Base_config)

    print_baseline(Baseline)

    All_results = {}

    # --------------------------------------------------------
    # Run each parameter variation
    # --------------------------------------------------------

    for Parameter, Settings in Sensitivity_parameters.items():

        print("\n\n" + "=" * 55)
        print(f"SENSITIVITY: {Parameter.upper()}")
        print("=" * 55)

        Parameter_path = Settings["path"]
        Values = Settings["values"]
        Unit = Settings["unit"]

        Parameter_results = []

        for Value in Values:

            Modified_config = modify_config(
                Base_config,
                Parameter_path,
                Value
            )

            print(f"\nRunning {Parameter}: {Value}")

            try:
                Scenario = run_sensitivity_case(
                    Modified_config
                )

            except RuntimeError as Error:

                # Only classify the known sizing-search failure as an
                # infeasible scenario. Unexpected runtime errors are raised.
                if "No passing battery size was found" not in str(Error):
                    raise

                Failure_reason = str(Error)

                print("\\n" + "-" * 55)
                print(f"{Parameter}: {Value} {Unit}")
                print("Conclusion: FAIL - NO FEASIBLE BATTERY SIZE")
                print(f"Reason: {Failure_reason}")

                Parameter_results.append({
                    "Value": Value,
                    "Scenario": None,
                    "Comparison": {
                        "Status": "FAIL",
                        "Failure_reason": Failure_reason
                    }
                })

                # Continue with the next sensitivity value.
                continue

            Comparison = compare_results(
                Baseline,
                Scenario,
                Base_config
            )

            print_scenario(
                Parameter,
                Value,
                Unit,
                Comparison
            )

            Parameter_results.append({
                "Value": Value,
                "Scenario": Scenario,
                "Comparison": Comparison
            })

        All_results[Parameter] = Parameter_results

    # --------------------------------------------------------
    # Overall conclusion
    # --------------------------------------------------------

    print("\n\n" + "=" * 55)
    print("OVERALL SENSITIVITY CONCLUSION")
    print("=" * 55)

    for Parameter, Results in All_results.items():

        Statuses = [
            Result["Comparison"]["Status"]
            for Result in Results
        ]

        Failed_values = [
            Result["Value"]
            for Result in Results
            if Result["Comparison"]["Status"] == "FAIL"
        ]

        if "CRITICAL" in Statuses and Failed_values:

            Conclusion = "CRITICAL AND INFEASIBLE SCENARIO(S) OBSERVED"

        elif Failed_values:

            Conclusion = "INFEASIBLE SCENARIO(S) OBSERVED"

        elif "CRITICAL" in Statuses:

            Conclusion = "CRITICAL EFFECT OBSERVED"

        elif "SIGNIFICANT" in Statuses:

            Conclusion = "SIGNIFICANT EFFECT OBSERVED"

        else:

            Conclusion = "NO SIGNIFICANT EFFECT OBSERVED"

        print(f"{Parameter}: {Conclusion}")

        if Failed_values:
            print(f"  Failed test values: {Failed_values}")

    print("\nSensitivity analysis completed.")


if __name__ == "__main__":
    main()
