import math


def validate_sizing_inputs(Load_power, Autonomy_requirement, Min_SOC, Max_SOC, SOH):
    if Load_power <= 0:
        raise ValueError("Load_power must be positive.")
    if Autonomy_requirement <= 0:
        raise ValueError("Autonomy_requirement must be positive.")
    if not 0 <= Min_SOC < Max_SOC <= 1:
        raise ValueError("Invalid SOC operating range.")
    if not 0 < SOH <= 1:
        raise ValueError("SOH must be between 0 and 1.")


def calculate_required_capacity(Load_power, Autonomy_requirement, Battery_config, SOH=1.0):
    """Required nominal capacity [kWh], including discharge efficiency."""
    Min_SOC = Battery_config["min_soc"]
    Max_SOC = Battery_config["max_soc"]
    validate_sizing_inputs(Load_power, Autonomy_requirement, Min_SOC, Max_SOC, SOH)
    Discharge_efficiency = Battery_config["discharge_efficiency"]
    if not 0 < Discharge_efficiency <= 1:
        raise ValueError("discharge_efficiency must be in (0, 1].")
    Required_energy = Load_power * Autonomy_requirement
    Usable_capacity_fraction = (
        (Max_SOC - Min_SOC) * SOH * Discharge_efficiency
    )
    return Required_energy / Usable_capacity_fraction


def calculate_module_count(Required_capacity, Battery_config):
    """Minimum whole number of modules required."""
    Module_capacity = Battery_config["module_capacity"]
    if Required_capacity <= 0:
        raise ValueError("Required_capacity must be positive.")
    if Module_capacity <= 0:
        raise ValueError("Module_capacity must be positive.")
    return math.ceil(Required_capacity / Module_capacity)


def calculate_system_properties(Installed_capacity, Battery_config):
    """Calculate mass, volume and total thermal capacity from system-level values."""
    Specific_energy = Battery_config["specific_energy"]
    Volumetric_energy_density = Battery_config["volumetric_energy_density"]
    Specific_heat_capacity = Battery_config["specific_heat_capacity"]
    if Installed_capacity <= 0:
        raise ValueError("Installed_capacity must be positive.")
    if Specific_energy <= 0 or Volumetric_energy_density <= 0 or Specific_heat_capacity <= 0:
        raise ValueError("Battery system properties must be positive.")
    Total_battery_mass = Installed_capacity / Specific_energy
    Total_battery_volume = Installed_capacity / Volumetric_energy_density
    Total_thermal_capacity = Total_battery_mass * Specific_heat_capacity
    return {
        "Installed_capacity": Installed_capacity,
        "Specific_energy": Specific_energy,
        "Volumetric_energy_density": Volumetric_energy_density,
        "Total_battery_mass": Total_battery_mass,
        "Total_battery_volume": Total_battery_volume,
        "Specific_heat_capacity": Specific_heat_capacity,
        "Total_thermal_capacity": Total_thermal_capacity
    }


def calculate_available_autonomy(Installed_capacity, Load_power, Battery_config, SOH):
    """Available autonomy [h], assuming operation from Max_SOC down to Min_SOC."""
    Min_SOC = Battery_config["min_soc"]
    Max_SOC = Battery_config["max_soc"]
    validate_sizing_inputs(Load_power, 1.0, Min_SOC, Max_SOC, SOH)
    if Installed_capacity <= 0:
        raise ValueError("Installed_capacity must be positive.")
    Discharge_efficiency = Battery_config["discharge_efficiency"]
    if not 0 < Discharge_efficiency <= 1:
        raise ValueError("discharge_efficiency must be in (0, 1].")
    Available_energy = (
        Installed_capacity * (Max_SOC - Min_SOC) * SOH
        * Discharge_efficiency
    )
    return Available_energy / Load_power


def calculate_initial_sizing(Load_power, Autonomy_requirement, Battery_config, SOH=1.0):
    Required_capacity = calculate_required_capacity(
        Load_power, Autonomy_requirement, Battery_config, SOH
    )
    Number_of_modules = calculate_module_count(Required_capacity, Battery_config)
    Module_capacity = Battery_config["module_capacity"]
    Installed_capacity = Number_of_modules * Module_capacity
    System_properties = calculate_system_properties(Installed_capacity, Battery_config)
    Available_autonomy = calculate_available_autonomy(
        Installed_capacity, Load_power, Battery_config, SOH
    )
    return {
        "Required_capacity": Required_capacity,
        "Number_of_modules": Number_of_modules,
        "Installed_capacity": Installed_capacity,
        "Available_autonomy": Available_autonomy,
        **System_properties
    }


def check_dynamic_sizing(
    Current_module_count,
    Load_power,
    Autonomy_requirement,
    Battery_config,
    SOH,
    Trigger_autonomy_fraction=1.0
):
    """Add modules when current autonomy drops below the selected trigger fraction."""
    if Current_module_count < 1:
        raise ValueError("Current_module_count must be at least 1.")
    if not 0 < Trigger_autonomy_fraction <= 1:
        raise ValueError("Trigger_autonomy_fraction must be between 0 and 1.")

    Module_capacity = Battery_config["module_capacity"]
    if Module_capacity <= 0:
        raise ValueError("Module_capacity must be positive.")

    Installed_capacity = Current_module_count * Module_capacity
    Current_autonomy = calculate_available_autonomy(
        Installed_capacity, Load_power, Battery_config, SOH
    )
    Required_capacity = calculate_required_capacity(
        Load_power, Autonomy_requirement, Battery_config, SOH
    )
    Required_module_count = calculate_module_count(Required_capacity, Battery_config)
    Expansion_threshold = Autonomy_requirement * Trigger_autonomy_fraction
    Expansion_required = Current_autonomy < Expansion_threshold

    Additional_modules = (
        max(0, Required_module_count - Current_module_count)
        if Expansion_required else 0
    )
    New_module_count = Current_module_count + Additional_modules
    New_installed_capacity = New_module_count * Module_capacity
    New_autonomy = calculate_available_autonomy(
        New_installed_capacity, Load_power, Battery_config, SOH
    )
    System_properties = calculate_system_properties(
        New_installed_capacity, Battery_config
    )
    return {
        "Current_module_count": Current_module_count,
        "Required_module_count": Required_module_count,
        "Additional_modules": Additional_modules,
        "New_module_count": New_module_count,
        "Required_capacity": Required_capacity,
        "Current_installed_capacity": Installed_capacity,
        "New_installed_capacity": New_installed_capacity,
        "Current_autonomy": Current_autonomy,
        "New_autonomy": New_autonomy,
        "Expansion_threshold": Expansion_threshold,
        "Expansion_required": Expansion_required,
        **System_properties
    }


def calculate_time_series_sizing(
    Data_iterator_factory,
    Battery_config,
    Initial_module_count,
    Initial_SOC,
    Time_step_hours,
    Maximum_single_outage_hours_limit,
    Maximum_cumulative_outage_hours,
    Minimum_final_SOC=None,
    Tolerance=1e-9,
    Maximum_search_iterations=30
):
    """Find the smallest module count meeting time-series outage constraints.

    A candidate passes when:
      - maximum continuous outage <= Maximum_single_outage_hours_limit;
      - cumulative outage <= Maximum_cumulative_outage_hours; and
      - final SOC >= Minimum_final_SOC.

    Outage time is counted whenever unmet load is greater than Tolerance.
    Data_iterator_factory must return a fresh iterator of data chunks each
    time it is called. Each row must contain Generation_power_kW and
    Load_power_kW. The same power-balance model as the main simulation is used.

    Battery degradation and thermal feedback are not included in this sizing
    pre-pass; they remain active in the actual simulation.
    """
    from simulation.power_balance import calculate_power_balance

    if Initial_module_count < 1:
        raise ValueError("Initial_module_count must be at least 1.")
    if Time_step_hours <= 0:
        raise ValueError("Time_step_hours must be positive.")
    if Maximum_single_outage_hours_limit < 0 or Maximum_cumulative_outage_hours < 0:
        raise ValueError("Outage limits must be non-negative.")

    Module_capacity = Battery_config["module_capacity"]
    Min_SOC = Battery_config["min_soc"]
    Max_SOC = Battery_config["max_soc"]
    if Module_capacity <= 0:
        raise ValueError("module_capacity must be positive.")
    if not Min_SOC <= Initial_SOC <= Max_SOC:
        raise ValueError("initial_soc must be between min_soc and max_soc.")
    if Minimum_final_SOC is None:
        Minimum_final_SOC = Min_SOC
    if not Min_SOC <= Minimum_final_SOC <= Max_SOC:
        raise ValueError("Minimum_final_SOC must be within the operating SOC range.")

    def simulate_candidate(Module_count):
        Installed_capacity = Module_count * Module_capacity
        Candidate_config = Battery_config.copy()
        Candidate_config["capacity"] = Installed_capacity

        Battery_energy = Installed_capacity * Initial_SOC
        Battery_throughput = 0.0
        Cumulative_outage_hours = 0.0
        Current_outage_hours = 0.0
        Maximum_single_outage_hours = 0.0
        Total_unmet_energy = 0.0
        Maximum_unmet_power = 0.0
        Number_of_steps = 0

        for Data_chunk in Data_iterator_factory():
            for Row in Data_chunk.itertuples(index=False):
                Result = calculate_power_balance(
                    Generation_power=float(Row.Generation_power_kW),
                    Load_power=float(Row.Load_power_kW),
                    Battery_energy=Battery_energy,
                    Battery_throughput=Battery_throughput,
                    Time_step_hours=Time_step_hours,
                    Battery_config=Candidate_config
                )
                Battery_energy = Result["Battery_energy"]
                Battery_throughput = Result["Battery_throughput"]
                Unmet_load = Result["Unmet_load"]
                Total_unmet_energy += Unmet_load * Time_step_hours
                Maximum_unmet_power = max(Maximum_unmet_power, Unmet_load)
                Number_of_steps += 1

                if Unmet_load > Tolerance:
                    Current_outage_hours += Time_step_hours
                    Cumulative_outage_hours += Time_step_hours
                    Maximum_single_outage_hours = max(
                        Maximum_single_outage_hours, Current_outage_hours
                    )
                else:
                    Current_outage_hours = 0.0

        Final_SOC = Battery_energy / Installed_capacity
        Single_outage_passed = (
            Maximum_single_outage_hours
            <= Maximum_single_outage_hours_limit + Tolerance
        )
        Cumulative_outage_passed = (
            Cumulative_outage_hours
            <= Maximum_cumulative_outage_hours + Tolerance
        )
        Final_SOC_passed = Final_SOC >= Minimum_final_SOC - Tolerance
        Passed = (
            Single_outage_passed
            and Cumulative_outage_passed
            and Final_SOC_passed
        )

        return {
            "Passed": Passed,
            "Module_count": Module_count,
            "Installed_capacity": Installed_capacity,
            "Final_SOC": Final_SOC,
            "Total_unmet_energy_kWh": Total_unmet_energy,
            "Cumulative_outage_hours": Cumulative_outage_hours,
            "Maximum_single_outage_hours": Maximum_single_outage_hours,
            "Maximum_unmet_power_kW": Maximum_unmet_power,
            "Single_outage_passed": Single_outage_passed,
            "Cumulative_outage_passed": Cumulative_outage_passed,
            "Final_SOC_passed": Final_SOC_passed,
            "Number_of_steps": Number_of_steps
        }

    # The initial autonomy-based design is the lower search bound.
    Initial_test = simulate_candidate(Initial_module_count)
    Tested_module_counts = 1
    if Initial_test["Passed"]:
        Selected_result = Initial_test
    else:
        Low = Initial_module_count
        High = Initial_module_count
        Upper_test = Initial_test

        # Increase capacity progressively until a passing candidate is found.
        # This avoids starting with an unnecessarily large full-load-energy bound.
        for _ in range(Maximum_search_iterations):
            High *= 2
            Upper_test = simulate_candidate(High)
            Tested_module_counts += 1
            if Upper_test["Passed"]:
                break
        else:
            raise RuntimeError(
                "No passing battery size was found within the sizing search limit. "
                "Check generation availability, charge/discharge power limits, "
                "outage thresholds and final-SOC requirement."
            )

        # Binary search between the largest known failing and smallest known
        # passing candidate to find the minimum whole-module count.
        while Low + 1 < High:
            Middle = (Low + High) // 2
            Middle_test = simulate_candidate(Middle)
            Tested_module_counts += 1
            if Middle_test["Passed"]:
                High = Middle
                Upper_test = Middle_test
            else:
                Low = Middle

        Selected_result = simulate_candidate(High)
        Tested_module_counts += 1

    Selected_module_count = Selected_result["Module_count"]
    Selected_capacity = Selected_result["Installed_capacity"]
    System_properties = calculate_system_properties(
        Selected_capacity, Battery_config
    )

    return {
        **Selected_result,
        "Initial_module_count": Initial_module_count,
        "Additional_modules_required": Selected_module_count - Initial_module_count,
        "Minimum_final_SOC": Minimum_final_SOC,
        "Maximum_single_outage_hours_limit": Maximum_single_outage_hours_limit,
        "Maximum_cumulative_outage_hours_limit": Maximum_cumulative_outage_hours,
        "Tested_module_counts": Tested_module_counts,
        **System_properties
    }
