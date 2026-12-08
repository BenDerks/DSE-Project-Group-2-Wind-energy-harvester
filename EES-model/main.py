import math
import pandas as pd
from pathlib import Path

from inputs.config_loader import load_config
from inputs.time_series_input import load_time_series

from simulation.power_balance import calculate_power_balance

from models.battery import calculate_battery_degradation
from models.thermal import (
    calculate_battery_current,
    calculate_heat_generation,
    calculate_heat_loss,
    update_battery_temperature
)

from analysis.battery_sizing import (
    calculate_initial_sizing,
    calculate_available_autonomy,
    check_dynamic_sizing,
    calculate_time_series_sizing
)
from analysis.plot_results import generate_plots
from analysis.power_balance_validation import validate_power_balance


def calculate_thermal_configuration(Config, Battery_config, Number_of_modules):
    """Select cooling assumptions and calculate system-level conductance."""

    Thermal_config = Config["thermal"]
    Cooling_medium = Thermal_config["cooling_medium"].lower()

    if Cooling_medium == "air":
        Heat_transfer_coefficient = (
            Thermal_config["heat_transfer_coefficient_air"]
        )
        Effective_heat_transfer_area = (
            Battery_config["effective_heat_transfer_area_air"]
        )

    elif Cooling_medium == "water":
        Heat_transfer_coefficient = (
            Thermal_config["heat_transfer_coefficient_water"]
        )
        Effective_heat_transfer_area = (
            Battery_config["effective_heat_transfer_area_water"]
        )

    else:
        raise ValueError(
            f"Unsupported cooling medium: {Cooling_medium}. "
            "Choose 'air' or 'water'."
        )

    Thermal_conductance_per_module = (
        Heat_transfer_coefficient *
        Effective_heat_transfer_area
    )

    Thermal_conductance = (
        Thermal_conductance_per_module * Number_of_modules
    )

    return {
        "Cooling_medium": Cooling_medium,
        "Heat_transfer_coefficient": Heat_transfer_coefficient,
        "Effective_heat_transfer_area_per_module": (
            Effective_heat_transfer_area
        ),
        "Thermal_conductance_per_module": (
            Thermal_conductance_per_module
        ),
        "Thermal_conductance": Thermal_conductance
    }


def run_simulation(Config, Data_iterator, Battery_config, Technology):

    Simulation = Config["simulation"]
    Thermal_config = Config["thermal"]
    General_battery_config = Config["battery"]

    # --------------------------------------------------
    # Initial battery sizing
    # --------------------------------------------------

    Load_power = Config["load"]["power"]
    Autonomy_requirement = Config["requirements"]["autonomy_hours"]
    Trigger_autonomy_fraction = Config["requirements"].get(
        "trigger_autonomy_fraction", 1.0
    )

    Initial_SOH = 1.0

    Sizing_results = calculate_initial_sizing(
        Load_power=Load_power,
        Autonomy_requirement=Autonomy_requirement,
        Battery_config=Battery_config,
        SOH=Initial_SOH
    )

    # Refine the autonomy-based size using the complete generation/load time series.
    # A fresh iterator is created for every sizing trial. The Data_iterator passed
    # to the actual simulation remains untouched.
    Time_series_sizing_results = calculate_time_series_sizing(
        Data_iterator_factory=lambda: load_time_series(Config),
        Battery_config=Battery_config,
        Initial_module_count=Sizing_results["Number_of_modules"],
        Initial_SOC=Battery_config["initial_soc"],
        Time_step_hours=Simulation["time_step"] / 3600,
        Maximum_single_outage_hours_limit=Config["requirements"].get(
            "maximum_single_outage_hours", 24.0
        ),
        Maximum_cumulative_outage_hours=Config["requirements"].get(
            "maximum_cumulative_outage_hours", 43.68
        ),
        Minimum_final_SOC=Battery_config["min_soc"]
    )
4
    Required_capacity = Sizing_results["Required_capacity"]
    Number_of_modules = Time_series_sizing_results["Module_count"]
    Module_capacity = Battery_config["module_capacity"]
    Installed_capacity = Time_series_sizing_results["Installed_capacity"]

    Available_autonomy = calculate_available_autonomy(
        Installed_capacity,
        Load_power,
        Battery_config,
        Initial_SOH
    )

    # Update the original sizing result with the time-series-selected system size.
    Sizing_results.update({
        "Number_of_modules": Number_of_modules,
        "Installed_capacity": Installed_capacity,
        "Available_autonomy": Available_autonomy,
        "Total_battery_mass": Time_series_sizing_results["Total_battery_mass"],
        "Total_battery_volume": Time_series_sizing_results["Total_battery_volume"],
        "Total_thermal_capacity": Time_series_sizing_results["Total_thermal_capacity"]
    })

    # Keep a local copy; the configuration for another simulation must not
    # inherit capacity changes from this technology's dynamic sizing.
    Battery_config = Battery_config.copy()
    Battery_config["capacity"] = Installed_capacity

    # System properties are calculated by battery_sizing.py.
    Total_battery_mass = Sizing_results["Total_battery_mass"]
    Total_battery_volume = Sizing_results["Total_battery_volume"]
    Total_thermal_capacity = Sizing_results["Total_thermal_capacity"]

    print("\nInitial Battery Sizing")
    print("----------------------------------------")
    print(f"Required nominal capacity: {Required_capacity:.2f} kWh")
    print(f"Number of modules: {Number_of_modules}")
    print(f"Installed capacity: {Installed_capacity:.2f} kWh")
    print(f"Available autonomy: {Available_autonomy:.2f} hours")
    print(f"Total battery mass: {Total_battery_mass:.2f} kg")
    print(f"Total battery volume: {Total_battery_volume:.2f} m3")
    print(f"Total thermal capacity: {Total_thermal_capacity:.2f} J/K")

    print("\nTime-series battery sizing")
    print("--------------------------")
    print(
        f"Modules required by time series: "
        f"{Time_series_sizing_results['Module_count']}"
    )
    print(
        f"Additional modules beyond autonomy sizing: "
        f"{Time_series_sizing_results['Additional_modules_required']}"
    )
    print(
        f"Predicted final SOC: "
        f"{Time_series_sizing_results['Final_SOC']:.2%}"
    )
    print(
        f"Cumulative outage during sizing: "
        f"{Time_series_sizing_results['Cumulative_outage_hours']:.2f} h"
    )
    print(
        f"Maximum single outage during sizing: "
        f"{Time_series_sizing_results['Maximum_single_outage_hours']:.2f} h"
    )
    print(
        f"Unmet energy during sizing: "
        f"{Time_series_sizing_results['Total_unmet_energy_kWh']:.2f} kWh"
    )
    print(
        f"Candidate module counts tested: "
        f"{Time_series_sizing_results['Tested_module_counts']}"
    )

    # Electrical and thermal inputs from TOML.
    DC_bus_voltage = General_battery_config["dc_bus_voltage"]
    Ambient_temperature = Thermal_config["ambient_temperature"]
    Battery_temperature = General_battery_config["initial_temperature"]
    Internal_resistance = Battery_config["initial_internal_resistance"]

    Thermal_results = calculate_thermal_configuration(
        Config,
        Battery_config,
        Number_of_modules
    )

    Thermal_conductance = Thermal_results["Thermal_conductance"]

    print(f"\n{Technology} battery sizing")
    print("--------------------------")
    print(f"Number of modules: {Number_of_modules}")
    print(f"Installed capacity: {Installed_capacity:.2f} kWh")
    print(f"Total battery mass: {Total_battery_mass:.2f} kg")
    print(f"Total thermal capacity: {Total_thermal_capacity:.2f} J/K")
    print(f"Cooling medium: {Thermal_results['Cooling_medium']}")
    print(f"Thermal conductance: {Thermal_conductance:.2f} W/K")
    print(f"Dynamic sizing trigger: {Trigger_autonomy_fraction:.0%} of required autonomy")

    Battery_energy = (
        Installed_capacity * Battery_config["initial_soc"]
    )

    Battery_throughput = 0.0
    # Ageing throughput is kept separate from physical throughput. When new
    # modules are added, it is scaled so the new modules inherit the current
    # fleet SOH in this single-SOH model.
    Battery_ageing_throughput = 0.0

    Time_step_seconds = Simulation["time_step"]
    Time_step_hours = Time_step_seconds / 3600

    # Stage 2 degradation accumulators
    Calendar_degradation_accumulated = 0.0
    Temperature_weighted_throughput = 0.0

    Performance_metrics = {
        "Total_generated_energy_kWh": 0.0,
        "Total_load_energy_kWh": 0.0,
        "Total_delivered_energy_kWh": 0.0,
        "Total_unmet_energy_kWh": 0.0,
        "Total_excess_energy_kWh": 0.0,
        "Total_battery_charge_energy_kWh": 0.0,
        "Total_battery_discharge_energy_kWh": 0.0,
        "Maximum_unmet_power_kW": 0.0,
        "Total_modules_added": 0,
        "Number_of_sizing_events": 0,
        "Energy_limited_outage_hours": 0.0,
        "Power_limited_outage_hours": 0.0,
        "Generation_limited_outage_hours": 0.0,
        "Multiple_limit_outage_hours": 0.0
    }

    Output_directory = Path("outputs")
    Output_directory.mkdir(exist_ok=True)

    Output_file = (
        Output_directory / f"simulation_results_{Technology}.csv"
    )

    Sampled_results = []

    # Deployment-wide outage tracking (must persist across every timestep/chunk).
    Cumulative_outage_hours = 0.0
    Current_outage_hours = 0.0
    Maximum_outage_hours = 0.0
    Cumulative_outage_limit = Config["requirements"].get(
        "maximum_cumulative_outage_hours", 44.0
    )
    Single_outage_limit = Config["requirements"].get(
        "maximum_single_outage_hours", 24.0
    )
    Battery_expansion_events = []

    First_chunk = True
    Time_step_index = 0

    for Data_chunk in Data_iterator:

        Chunk_results = []

        for Row in Data_chunk.itertuples(index=False):

            Generation = Row.Generation_power_kW
            Load_power = Row.Load_power_kW

            Simulation_time_days = (
                Time_step_index * Time_step_seconds / 86400
            )

            # Calculate degradation before the current timestep.
            Previous_degradation = calculate_battery_degradation(
                Battery_ageing_throughput,
                Simulation_time_days,
                Battery_config,
                Battery_SOC=None,
                Battery_temperature=Battery_temperature,
                Time_step_hours=0.0,
                Throughput_increment=0.0,
                Calendar_degradation_accumulated=(
                    Calendar_degradation_accumulated
                ),
                Temperature_weighted_throughput=(
                    Temperature_weighted_throughput
                )
            )

            Effective_capacity = max(
                0.0,
                Previous_degradation["Effective_capacity"]
            )

            # Create a timestep-specific battery configuration.
            Effective_battery_config = Battery_config.copy()
            Effective_battery_config["capacity"] = Effective_capacity

            # Calculate power balance using degraded capacity.
            Result = calculate_power_balance(
                Generation,
                Load_power,
                Battery_energy,
                Battery_throughput,
                Time_step_hours,
                Effective_battery_config
            )

            Battery_energy = Result["Battery_energy"]
            Battery_throughput = Result["Battery_throughput"]

            # Calculate battery current from terminal charge/discharge power.
            # Charge and discharge are mutually exclusive in update_battery.
            Battery_power = (
                Result["Battery_charge_power"] +
                Result["Battery_discharge_power"]
            )

            Battery_current = calculate_battery_current(
                Battery_power,
                DC_bus_voltage
            )

            # Calculate irreversible Joule heat.
            Heat_generation = calculate_heat_generation(
                Battery_current,
                Internal_resistance
            )

            # Calculate heat transfer to/from the ambient environment.
            Heat_loss = calculate_heat_loss(
                Battery_temperature,
                Ambient_temperature,
                Thermal_conductance
            )

            # Update temperature using sizing-derived thermal capacity.
            Updated_battery_temperature = update_battery_temperature(
                Battery_temperature,
                Heat_generation,
                Heat_loss,
                Total_thermal_capacity,
                Time_step_seconds
            )

            # Use mean temperature over the timestep for degradation.
            Average_battery_temperature = (
                Battery_temperature + Updated_battery_temperature
            ) / 2

            # Performance metrics.
            Performance_metrics["Total_generated_energy_kWh"] += (
                Generation * Time_step_hours
            )

            Performance_metrics["Total_load_energy_kWh"] += (
                Load_power * Time_step_hours
            )

            Performance_metrics["Total_delivered_energy_kWh"] += (
                Result["Delivered_power"] * Time_step_hours
            )

            Performance_metrics["Total_unmet_energy_kWh"] += (
                Result["Unmet_load"] * Time_step_hours
            )

            Performance_metrics["Total_excess_energy_kWh"] += (
                Result["Excess_power"] * Time_step_hours
            )

            Performance_metrics["Total_battery_charge_energy_kWh"] += (
                Result["Battery_charge_power"] * Time_step_hours
            )

            Performance_metrics["Total_battery_discharge_energy_kWh"] += (
                Result["Battery_discharge_power"] * Time_step_hours
            )

            Performance_metrics["Maximum_unmet_power_kW"] = max(
                Performance_metrics["Maximum_unmet_power_kW"],
                Result["Unmet_load"]
            )

            # Track continuous and cumulative outages over the full deployment.
            if Result["Unmet_load"] > 1e-9:
                Current_outage_hours += Time_step_hours
                Cumulative_outage_hours += Time_step_hours
                Maximum_outage_hours = max(
                    Maximum_outage_hours, Current_outage_hours
                )
                Cause_metric = {
                    "ENERGY_LIMITED": "Energy_limited_outage_hours",
                    "POWER_LIMITED": "Power_limited_outage_hours",
                    "GENERATION_LIMITED": "Generation_limited_outage_hours",
                    "MULTIPLE_LIMITS": "Multiple_limit_outage_hours"
                }.get(Result["Outage_cause"])
                if Cause_metric is not None:
                    Performance_metrics[Cause_metric] += Time_step_hours
            else:
                Current_outage_hours = 0.0

            Single_outage_limit_exceeded = (
                Current_outage_hours > Single_outage_limit
            )
            Cumulative_outage_limit_exceeded = (
                Cumulative_outage_hours > Cumulative_outage_limit
            )

            # Calculate throughput increment during current timestep.
            Throughput_increment = (
                Result["Battery_charge_power"] +
                Result["Battery_discharge_power"]
            ) * Time_step_hours

            # Update degradation using the average battery temperature.
            Degradation = calculate_battery_degradation(
                Battery_ageing_throughput,
                Simulation_time_days,
                Battery_config,
                Battery_SOC=Result["Battery_SOC"],
                Battery_temperature=Average_battery_temperature,
                Time_step_hours=Time_step_hours,
                Throughput_increment=Throughput_increment,
                Calendar_degradation_accumulated=(
                    Calendar_degradation_accumulated
                ),
                Temperature_weighted_throughput=(
                    Temperature_weighted_throughput
                )
            )

            # Update degradation accumulators.
            Calendar_degradation_accumulated = (
                Degradation["Calendar_degradation_accumulated"]
            )

            Temperature_weighted_throughput = (
                Degradation["Temperature_weighted_throughput"]
            )

            # Update cumulative ageing throughput after this timestep.
            Battery_ageing_throughput += Throughput_increment

            # --------------------------------------------------
            # Dynamic sizing and outage-driven sizing recommendation
            # --------------------------------------------------
            Current_SOH = Degradation["Battery_SOH"]

            Dynamic_sizing_results = check_dynamic_sizing(
                Current_module_count=Number_of_modules,
                Load_power=Load_power,
                Autonomy_requirement=Autonomy_requirement,
                Battery_config=Battery_config,
                SOH=Current_SOH,
                Trigger_autonomy_fraction=Trigger_autonomy_fraction
            )

            Additional_modules = Dynamic_sizing_results["Additional_modules"]
            Expansion_reason_for_timestep = ""
            Battery_expansion_event = 0

            # Outage limits trigger a recommendation, not an instantaneous
            # capacity increase. This avoids creating energy by assuming that
            # newly installed modules arrive fully charged during an outage.
            Required_capacity_for_autonomy = (
                Load_power * Autonomy_requirement
                / (
                    (Battery_config["max_soc"] - Battery_config["min_soc"])
                    * Current_SOH
                    * Battery_config["discharge_efficiency"]
                )
            )
            Recommended_module_count = math.ceil(
                Required_capacity_for_autonomy / Module_capacity
            )
            Recommended_additional_modules = max(
                0, Recommended_module_count - Number_of_modules
            )

            if Additional_modules > 0:
                Previous_installed_capacity = Installed_capacity
                Previous_module_count = Number_of_modules
                Previous_SOC = Result["Battery_SOC"]

                Number_of_modules = Dynamic_sizing_results["New_module_count"]
                Installed_capacity = Dynamic_sizing_results["New_installed_capacity"]

                # Explicit modelling assumption: new modules join at the
                # existing fleet SOC and SOH; this is a sizing abstraction.
                Additional_effective_capacity = (
                    Additional_modules * Module_capacity * Current_SOH
                )
                Battery_energy += Additional_effective_capacity * Previous_SOC

                Battery_ageing_throughput *= (
                    Installed_capacity / Previous_installed_capacity
                )
                Battery_config["capacity"] = Installed_capacity

                Total_battery_mass = Dynamic_sizing_results["Total_battery_mass"]
                Total_battery_volume = Dynamic_sizing_results["Total_battery_volume"]
                Total_thermal_capacity = Dynamic_sizing_results["Total_thermal_capacity"]
                Available_autonomy = Dynamic_sizing_results["New_autonomy"]

                Thermal_results = calculate_thermal_configuration(
                    Config, Battery_config, Number_of_modules
                )
                Thermal_conductance = Thermal_results["Thermal_conductance"]

                Performance_metrics["Total_modules_added"] += Additional_modules
                Performance_metrics["Number_of_sizing_events"] += 1
                Battery_expansion_event = 1
                Expansion_reason_for_timestep = "SOH/autonomy sizing trigger"

                Battery_expansion_events.append({
                    "Time_seconds": Row.Time_seconds,
                    "Time_days": Simulation_time_days,
                    "Reason": Expansion_reason_for_timestep,
                    "Previous_module_count": Previous_module_count,
                    "New_module_count": Number_of_modules,
                    "Modules_added": Additional_modules,
                    "Previous_installed_capacity_kWh": Previous_installed_capacity,
                    "New_installed_capacity_kWh": Installed_capacity,
                    "SOH_at_expansion": Current_SOH,
                    "SOC_at_expansion": Previous_SOC,
                    "Cumulative_outage_hours": Cumulative_outage_hours,
                    "Current_outage_hours": Current_outage_hours
                })

                print(
                    f"\nDynamic battery expansion at day {Simulation_time_days:.2f}: "
                    f"{Previous_module_count} -> {Number_of_modules} modules; "
                    f"installed capacity = {Installed_capacity:.2f} kWh"
                )
            else:
                Available_autonomy = Dynamic_sizing_results["Current_autonomy"]

            if Single_outage_limit_exceeded or Cumulative_outage_limit_exceeded:
                Expansion_reason_for_timestep = (
                    "Outage limit exceeded; additional modules recommended, "
                    "not automatically installed"
                )

            # Effective capacity after any expansion in this timestep.
            Effective_capacity = Installed_capacity * Current_SOH

            # Store the updated temperature for the next timestep.
            Battery_temperature = Updated_battery_temperature

            # Result row.
            Result_row = {
                "Time": Row.Time_seconds,
                "Generation": Generation,
                **{
                    Column: getattr(Row, Column)
                    for Column in (
                        "Wind_power_kW",
                        "Solar_power_kW",
                        "Wind_Solar_power_kW"
                    )
                    if hasattr(Row, Column)
                },
                "Load": Load_power,
                "Delivered": Result["Delivered_power"],
                "Unmet_load": Result["Unmet_load"],
                "Excess": Result["Excess_power"],
                "Battery_charge_power": (
                    Result["Battery_charge_power"]
                ),
                "Battery_discharge_power": (
                    Result["Battery_discharge_power"]
                ),
                "Battery_energy": Battery_energy,
                "Battery_SOC": Result["Battery_SOC"],
                "Battery_throughput": Battery_throughput,
                "Battery_ageing_throughput": Battery_ageing_throughput,
                "Number_of_modules": Number_of_modules,
                "Installed_capacity": Installed_capacity,
                "Available_autonomy": Available_autonomy,
                "Cumulative_outage_hours": Cumulative_outage_hours,
                "Current_outage_hours": Current_outage_hours,
                "Maximum_single_outage_hours": Maximum_outage_hours,
                "Outage_cause": Result["Outage_cause"],
                "Energy_limited": int(Result["Energy_limited"]),
                "Power_limited": int(Result["Power_limited"]),
                "Single_outage_limit_exceeded": int(Single_outage_limit_exceeded),
                "Cumulative_outage_limit_exceeded": int(Cumulative_outage_limit_exceeded),
                "Recommended_additional_modules": Recommended_additional_modules,
                "Battery_expansion_event": Battery_expansion_event,
                "Expansion_reason": Expansion_reason_for_timestep,

                # Thermal model outputs.
                "Battery_current": Battery_current,
                "Heat_generation": Heat_generation,
                "Heat_loss": Heat_loss,
                "Thermal_conductance": Thermal_conductance,
                "Battery_temperature": Battery_temperature,
                "Average_battery_temperature": (
                    Average_battery_temperature
                ),

                # Stage 2 degradation.
                "Equivalent_full_cycles": (
                    Degradation["Equivalent_full_cycles"]
                ),
                "Cycle_degradation": (
                    Degradation["Cycle_degradation"]
                ),
                "Calendar_degradation": (
                    Degradation["Calendar_degradation"]
                ),
                "Calendar_degradation_increment": (
                    Degradation["Calendar_degradation_increment"]
                ),
                "Calendar_temperature_multiplier": (
                    Degradation["Calendar_temperature_multiplier"]
                ),
                "Cycle_temperature_multiplier": (
                    Degradation["Cycle_temperature_multiplier"]
                ),
                "SOC_multiplier": Degradation["SOC_multiplier"],
                "Temperature_weighted_throughput": (
                    Temperature_weighted_throughput
                ),
                "Calendar_degradation_accumulated": (
                    Calendar_degradation_accumulated
                ),
                "Total_degradation": Degradation["Total_degradation"],
                "Battery_SOH": Degradation["Battery_SOH"],
                "Effective_capacity": Effective_capacity
            }

            Chunk_results.append(Result_row)

            # Keep all simulation timesteps for plotting.
            Sampled_results.append(Result_row)

            Time_step_index += 1

        Results_chunk = pd.DataFrame(Chunk_results)

        Results_chunk.to_csv(
            Output_file,
            mode="w" if First_chunk else "a",
            header=First_chunk,
            index=False
        )

        First_chunk = False

        print(
            f"{Technology}: Processed {Time_step_index:,} time steps"
        )

    Sampled_results = pd.DataFrame(Sampled_results)

    # Save actual expansion history separately.
    Expansion_events_file = Output_directory / f"battery_expansion_events_{Technology}.csv"
    pd.DataFrame(Battery_expansion_events).to_csv(Expansion_events_file, index=False)

    print("\nOutage summary")
    print("--------------------------")
    print(f"Cumulative outage: {Cumulative_outage_hours:.2f} h")
    print(f"Maximum single outage: {Maximum_outage_hours:.2f} h")
    print(f"Cumulative outage limit exceeded: {Cumulative_outage_hours > Cumulative_outage_limit}")
    print(f"Single outage limit exceeded: {Maximum_outage_hours > Single_outage_limit}")

    # --------------------------------------------------
    # Final degradation breakdown
    # --------------------------------------------------

    Final_results = Sampled_results.iloc[-1]

    Cycle_degradation = Final_results["Cycle_degradation"]
    Calendar_degradation = Final_results["Calendar_degradation"]
    Total_degradation = Final_results["Total_degradation"]

    Cycle_temperature_multiplier = (
        Final_results["Cycle_temperature_multiplier"]
    )

    Calendar_temperature_multiplier = (
        Final_results["Calendar_temperature_multiplier"]
    )

    print("\nBattery Degradation Breakdown")
    print("----------------------------------------")

    print(
        f"Cycle degradation: "
        f"{Cycle_degradation:.4%}"
    )

    print(
        f"Calendar degradation: "
        f"{Calendar_degradation:.4%}"
    )

    print(
        f"Total degradation: "
        f"{Total_degradation:.4%}"
    )

    print("\nTemperature Effects")
    print("----------------------------------------")

    print(
        f"Cycle temperature multiplier: "
        f"{Cycle_temperature_multiplier:.4f}"
    )

    print(
        f"Calendar temperature multiplier: "
        f"{Calendar_temperature_multiplier:.4f}"
    )
    return Sampled_results, Output_file, Performance_metrics


def print_performance_metrics(Performance_metrics):

    print("\nFull Simulation Performance Metrics")
    print("--------------------------")

    print(
        f"Total generated energy: "
        f"{Performance_metrics['Total_generated_energy_kWh']:.2f} kWh"
    )

    print(
        f"Total load energy: "
        f"{Performance_metrics['Total_load_energy_kWh']:.2f} kWh"
    )

    print(
        f"Total delivered energy: "
        f"{Performance_metrics['Total_delivered_energy_kWh']:.2f} kWh"
    )

    print(
        f"Total unmet energy: "
        f"{Performance_metrics['Total_unmet_energy_kWh']:.6f} kWh"
    )

    print(
        f"Total excess energy: "
        f"{Performance_metrics['Total_excess_energy_kWh']:.2f} kWh"
    )

    print(
        f"Total battery charging energy: "
        f"{Performance_metrics['Total_battery_charge_energy_kWh']:.2f} kWh"
    )

    print(
        f"Total battery discharging energy: "
        f"{Performance_metrics['Total_battery_discharge_energy_kWh']:.2f} kWh"
    )

    print(
        f"Maximum unmet power: "
        f"{Performance_metrics['Maximum_unmet_power_kW']:.2f} kW"
    )

    print(f"Total modules added: {Performance_metrics['Total_modules_added']}")
    print(f"Number of sizing events: {Performance_metrics['Number_of_sizing_events']}")
    print(f"Energy-limited outage: {Performance_metrics['Energy_limited_outage_hours']:.2f} h")
    print(f"Power-limited outage: {Performance_metrics['Power_limited_outage_hours']:.2f} h")
    print(f"Generation-limited outage: {Performance_metrics['Generation_limited_outage_hours']:.2f} h")
    print(f"Multiple-limit outage: {Performance_metrics['Multiple_limit_outage_hours']:.2f} h")


def main():

    Config = load_config()

    Simulation = Config["simulation"]
    Battery_configurations = Config["battery_configurations"]

    Technologies = Config["battery"]["technologies"]

    Comparison_results = []

    print("\nElectrical System Comparison")
    print("--------------------------")

    print(f"Simulation duration: {Simulation['duration_days']} days")
    print(f"Selected technologies: {Technologies}")

    for Technology in Technologies:

        print("\n" + "=" * 50)
        print(f"SIMULATION: {Technology}")
        print("=" * 50)

        Battery_config = Battery_configurations[Technology]

        # Load a fresh time-series iterator for each simulation.
        Data_iterator = load_time_series(Config)

        Results, Output_file, Performance_metrics = run_simulation(
            Config,
            Data_iterator,
            Battery_config,
            Technology
        )

        # Generate plots.
        print(f"\nGenerating plots for {Technology}")
        print("--------------------------")

        Plot_directory = Path("outputs") / "plots" / Technology

        generate_plots(
            Results,
            Technology,
            Plot_directory,
            Battery_config=Battery_config
        )

        print(f"Plots saved to: {Plot_directory}")

        # Sampled results.
        print("\nSampled simulation results")
        print("--------------------------")

        print(Results.head())

        print(f"\nFull results saved to: {Output_file}")

        print("\nFinal sampled battery SOC:")
        print(f"{Results['Battery_SOC'].iloc[-1]:.2%}")

        print("\nFinal sampled battery energy:")
        print(f"{Results['Battery_energy'].iloc[-1]:.2f} kWh")

        print("\nFinal sampled degradation:")
        print(f"{Results['Total_degradation'].iloc[-1]:.4%}")

        print("\nFinal sampled battery SOH:")
        print(f"{Results['Battery_SOH'].iloc[-1]:.4%}")

        print("\nFinal sampled effective capacity:")
        print(f"{Results['Effective_capacity'].iloc[-1]:.2f} kWh")

        print_performance_metrics(Performance_metrics)

        # Power balance validation.
        print("\nPower Balance Validation")
        print("--------------------------")

        Power_balance_results = validate_power_balance(Output_file)

        print(
            f"Maximum power balance error: "
            f"{Power_balance_results['Maximum_error']:.12f} kW"
        )

        print(
            f"Mean absolute error: "
            f"{Power_balance_results['Mean_absolute_error']:.12f} kW"
        )

        print(
            f"Number of timesteps: "
            f"{Power_balance_results['Number_of_steps']:,}"
        )

        print(
            f"Number of violations: "
            f"{Power_balance_results['Number_of_violations']:,}"
        )

        print(
            f"Power balance validation passed: "
            f"{Power_balance_results['Validation_passed']}"
        )

        # Comparison summary entry.
        Comparison_entry = {
            "Technology": Technology,
            **Performance_metrics,
            "Final_sampled_SOC": Results["Battery_SOC"].iloc[-1],
            "Final_sampled_battery_energy_kWh": (
                Results["Battery_energy"].iloc[-1]
            ),
            "Final_sampled_degradation": (
                Results["Total_degradation"].iloc[-1]
            ),
            "Final_sampled_SOH": Results["Battery_SOH"].iloc[-1],
            "Final_sampled_effective_capacity_kWh": (
                Results["Effective_capacity"].iloc[-1]
            ),
            "Final_number_of_modules": Results["Number_of_modules"].iloc[-1],
            "Final_installed_capacity_kWh": Results["Installed_capacity"].iloc[-1],
            "Final_available_autonomy_hours": Results["Available_autonomy"].iloc[-1],
            "Total_modules_added": Performance_metrics["Total_modules_added"],
            "Number_of_sizing_events": Performance_metrics["Number_of_sizing_events"],
            "Final_sampled_EFC": (
                Results["Equivalent_full_cycles"].iloc[-1]
            ),
            "Final_battery_temperature_C": (
                Results["Battery_temperature"].iloc[-1]
            ),
            "Maximum_battery_temperature_C": (
                Results["Battery_temperature"].max()
            ),
            "Maximum_power_balance_error_kW": (
                Power_balance_results["Maximum_error"]
            ),
            "Mean_absolute_power_balance_error_kW": (
                Power_balance_results["Mean_absolute_error"]
            ),
            "Power_balance_violations": (
                Power_balance_results["Number_of_violations"]
            ),
            "Power_balance_validation_passed": (
                Power_balance_results["Validation_passed"]
            )
        }

        Comparison_results.append(Comparison_entry)

    # Final comparison.
    Comparison_dataframe = pd.DataFrame(Comparison_results)

    Comparison_file = Path("outputs") / "battery_comparison.csv"

    Comparison_dataframe.to_csv(
        Comparison_file,
        index=False
    )

    print("\n" + "=" * 50)
    print("BATTERY COMPARISON SUMMARY")
    print("=" * 50)

    print(Comparison_dataframe.to_string(index=False))

    print(f"\nComparison saved to: {Comparison_file}")

    print("\nLoaded Configuration")
    print("--------------------------")
    print(Config)


if __name__ == "__main__":
    main()