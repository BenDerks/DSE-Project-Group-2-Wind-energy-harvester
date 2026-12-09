from models.battery import update_battery


def calculate_power_balance(
    Generation_power,
    Load_power,
    Battery_energy,
    Battery_throughput,
    Time_step_hours,
    Battery_config
):
    """Calculate bus power balance and diagnose battery discharge limits."""
    if Generation_power < 0 or Load_power < 0:
        raise ValueError("Generation_power and Load_power must be non-negative.")
    if Time_step_hours <= 0:
        raise ValueError("Time_step_hours must be positive.")

    Delivered_power = min(Generation_power, Load_power)
    Unmet_load_before_battery = max(Load_power - Generation_power, 0.0)
    Excess_power = max(Generation_power - Load_power, 0.0)

    Battery_capacity = Battery_config["capacity"]
    Minimum_energy = Battery_capacity * Battery_config["min_soc"]
    Maximum_energy = Battery_capacity * Battery_config["max_soc"]
    Battery_energy_for_limits = min(Battery_energy, Maximum_energy)
    Available_internal_energy = max(
        0.0, Battery_energy_for_limits - Minimum_energy
    )
    Discharge_efficiency = Battery_config["discharge_efficiency"]
    Maximum_discharge_power_from_energy = (
        Available_internal_energy * Discharge_efficiency / Time_step_hours
    )
    Maximum_discharge_power_from_power_limit = Battery_config["max_discharge_power"]
    Maximum_possible_discharge_power = min(
        Maximum_discharge_power_from_energy,
        Maximum_discharge_power_from_power_limit
    )

    Battery_results = update_battery(
        Excess_power,
        Unmet_load_before_battery,
        Battery_energy,
        Battery_throughput,
        Time_step_hours,
        Battery_config
    )

    Battery_charge_power = Battery_results["Battery_charge_power"]
    Battery_discharge_power = Battery_results["Battery_discharge_power"]
    Battery_energy = Battery_results["Battery_energy"]
    Battery_SOC = Battery_results["Battery_SOC"]

    Delivered_power += Battery_discharge_power
    Unmet_load = max(0.0, Unmet_load_before_battery - Battery_discharge_power)
    Excess_power = max(0.0, Excess_power - Battery_charge_power)

    Tolerance = 1e-9
    Energy_limited = (
        Unmet_load > Tolerance
        and Maximum_discharge_power_from_energy
        <= Maximum_discharge_power_from_power_limit + Tolerance
        and Maximum_discharge_power_from_energy
        < Unmet_load_before_battery + Tolerance
    )
    Power_limited = (
        Unmet_load > Tolerance
        and Maximum_discharge_power_from_power_limit
        < Maximum_discharge_power_from_energy + Tolerance
        and Maximum_discharge_power_from_power_limit
        < Unmet_load_before_battery + Tolerance
    )

    if Unmet_load <= Tolerance:
        Outage_cause = "NONE"
    elif Energy_limited and Power_limited:
        Outage_cause = "MULTIPLE_LIMITS"
    elif Energy_limited:
        Outage_cause = "ENERGY_LIMITED"
    elif Power_limited:
        Outage_cause = "POWER_LIMITED"
    else:
        Outage_cause = "GENERATION_LIMITED"

    return {
        "Delivered_power": Delivered_power,
        "Unmet_load": Unmet_load,
        "Excess_power": Excess_power,
        "Battery_charge_power": Battery_charge_power,
        "Battery_discharge_power": Battery_discharge_power,
        "Battery_energy": Battery_energy,
        "Battery_SOC": Battery_SOC,
        "Battery_throughput": Battery_results["Battery_throughput"],
        "Unmet_load_before_battery": Unmet_load_before_battery,
        "Maximum_discharge_power_from_energy": Maximum_discharge_power_from_energy,
        "Maximum_discharge_power_from_power_limit": Maximum_discharge_power_from_power_limit,
        "Energy_limited": Energy_limited,
        "Power_limited": Power_limited,
        "Outage_cause": Outage_cause
    }
