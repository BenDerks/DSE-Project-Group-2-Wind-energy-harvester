import math

def update_battery(
    Excess_power,
    Unmet_load,
    Battery_energy,
    Battery_throughput,
    Time_step_hours,
    Battery_config,
    Effective_capacity=None
):
    Battery_capacity = (
        Effective_capacity
        if Effective_capacity is not None
        else Battery_config["capacity"]
    )

    Battery_max_charge_power = Battery_config["max_charge_power"]
    Battery_max_discharge_power = Battery_config["max_discharge_power"]
    Battery_min_SOC = Battery_config["min_soc"]
    Battery_max_SOC = Battery_config["max_soc"]
    Battery_charge_efficiency = Battery_config["charge_efficiency"]
    Battery_discharge_efficiency = Battery_config["discharge_efficiency"]

    if Time_step_hours <= 0:
        raise ValueError("Time_step_hours must be positive.")

    if Battery_capacity <= 0:
        raise ValueError("Battery_capacity must be positive.")

    if Excess_power < 0:
        raise ValueError("Excess_power cannot be negative.")

    if Unmet_load < 0:
        raise ValueError("Unmet_load cannot be negative.")

    Battery_energy_min = Battery_capacity * Battery_min_SOC
    Battery_energy_max = Battery_capacity * Battery_max_SOC

    # Ensure stored energy remains within the current capacity limits
    Battery_energy = min(Battery_energy, Battery_energy_max)
    

    Battery_charge_power = 0.0
    Battery_discharge_power = 0.0

    # Charging
    if Excess_power > 0:

        Available_capacity = max(
            0.0,
            Battery_energy_max - Battery_energy
        )

        Maximum_charge_power_from_capacity = (
            Available_capacity /
            (Battery_charge_efficiency * Time_step_hours)
        )

        Battery_charge_power = min(
            Excess_power,
            Battery_max_charge_power,
            Maximum_charge_power_from_capacity
        )

        Battery_energy += (
            Battery_charge_power *
            Battery_charge_efficiency *
            Time_step_hours
        )

    # Discharging
    elif Unmet_load > 0:

        Available_energy = max(
            0.0,
            Battery_energy - Battery_energy_min
        )

        Maximum_discharge_power_from_energy = (
            Available_energy *
            Battery_discharge_efficiency /
            Time_step_hours
        )

        Battery_discharge_power = min(
            Unmet_load,
            Battery_max_discharge_power,
            Maximum_discharge_power_from_energy
        )

        Battery_energy -= (
            Battery_discharge_power /
            Battery_discharge_efficiency *
            Time_step_hours
        )

    Battery_SOC = Battery_energy / Battery_capacity

    Battery_throughput += (
        Battery_charge_power +
        Battery_discharge_power
    ) * Time_step_hours

    return {
        "Battery_charge_power": Battery_charge_power,
        "Battery_discharge_power": Battery_discharge_power,
        "Battery_energy": Battery_energy,
        "Battery_SOC": Battery_SOC,
        "Battery_throughput": Battery_throughput
    }

def calculate_temperature_multiplier(
    Battery_temperature,
    Reference_temperature,
    Activation_energy
):

    Gas_constant = 8.314462618  # J/(mol*K)

    Temperature_kelvin = Battery_temperature + 273.15
    Reference_temperature_kelvin = Reference_temperature + 273.15

    if Temperature_kelvin <= 0 or Reference_temperature_kelvin <= 0:
        raise ValueError("Temperature must be above absolute zero.")

    Temperature_multiplier = math.exp(
        (Activation_energy / Gas_constant) *
        (
            (1 / Reference_temperature_kelvin) -
            (1 / Temperature_kelvin)
        )
    )

    return Temperature_multiplier


def calculate_soc_multiplier(
    Battery_SOC,
    SOC_ageing_coefficient,
    Reference_SOC=0.5
):

    SOC_multiplier = math.exp(
        SOC_ageing_coefficient *
        (Battery_SOC - Reference_SOC)
    )

    return SOC_multiplier


def calculate_battery_degradation(
    Battery_throughput,
    Simulation_time_days,
    Battery_config,
    Battery_SOC=None,
    Battery_temperature=None,
    Time_step_hours=None,
    Throughput_increment=None,
    Calendar_degradation_accumulated=0.0,
    Temperature_weighted_throughput=0.0
):

    Battery_capacity = Battery_config["capacity"]

    Cycle_degradation_per_efc = (
        Battery_config["cycle_degradation_per_efc"]
    )

    Calendar_degradation_per_day = (
        Battery_config["calendar_degradation_per_day"]
    )

    Reference_temperature = Battery_config["reference_temperature"]

    Calendar_activation_energy = (
        Battery_config["calendar_activation_energy"]
    )

    Cycle_activation_energy = (
        Battery_config["cycle_activation_energy"]
    )

    SOC_ageing_coefficient = (
        Battery_config["soc_ageing_coefficient"]
    )

    # Default conditions
    if Battery_temperature is None:
        Battery_temperature = Reference_temperature

    if Battery_SOC is None:
        Battery_SOC = 0.5

    # Temperature dependence
    Calendar_temperature_multiplier = (
        calculate_temperature_multiplier(
            Battery_temperature,
            Reference_temperature,
            Calendar_activation_energy
        )
    )

    Cycle_temperature_multiplier = (
        calculate_temperature_multiplier(
            Battery_temperature,
            Reference_temperature,
            Cycle_activation_energy
        )
    )

    # SOC dependence
    SOC_multiplier = calculate_soc_multiplier(
        Battery_SOC,
        SOC_ageing_coefficient
    )

    # Calendar degradation accumulation
    Calendar_degradation_increment = 0.0

    if Time_step_hours is not None:

        Time_step_days = Time_step_hours / 24

        Calendar_degradation_increment = (
            Calendar_degradation_per_day *
            Calendar_temperature_multiplier *
            SOC_multiplier *
            Time_step_days
        )

        Calendar_degradation_accumulated += (
            Calendar_degradation_increment
        )

    Calendar_degradation = Calendar_degradation_accumulated

    # Temperature-weighted throughput accumulation
    if Throughput_increment is not None:

        Temperature_weighted_throughput += (
            Throughput_increment *
            Cycle_temperature_multiplier
        )

    # Equivalent full cycles
    Equivalent_full_cycles = (
        Temperature_weighted_throughput /
        (2 * Battery_capacity)
    )

    # Cycle degradation
    Cycle_degradation = (
        Equivalent_full_cycles *
        Cycle_degradation_per_efc
    )

    # Total degradation
    Total_degradation = (
        Cycle_degradation +
        Calendar_degradation
    )

    Total_degradation = min(
        Total_degradation,
        1.0
    )

    # Battery state of health
    Battery_SOH = 1.0 - Total_degradation

    Effective_capacity = (
        Battery_capacity * Battery_SOH
    )

    return {
        "Equivalent_full_cycles": Equivalent_full_cycles,
        "Cycle_degradation": Cycle_degradation,
        "Calendar_degradation": Calendar_degradation,
        "Calendar_degradation_increment": (
            Calendar_degradation_increment
        ),
        "Calendar_degradation_accumulated": (
            Calendar_degradation_accumulated
        ),
        "Temperature_weighted_throughput": (
            Temperature_weighted_throughput
        ),
        "Calendar_temperature_multiplier": (
            Calendar_temperature_multiplier
        ),
        "Cycle_temperature_multiplier": (
            Cycle_temperature_multiplier
        ),
        "SOC_multiplier": SOC_multiplier,
        "Total_degradation": Total_degradation,
        "Battery_SOH": Battery_SOH,
        "Effective_capacity": Effective_capacity
    }