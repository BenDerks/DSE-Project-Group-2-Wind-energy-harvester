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
    # Battery_energy is internal stored energy; terminal load energy is
    # internal energy multiplied by discharge efficiency.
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
