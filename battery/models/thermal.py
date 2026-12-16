def calculate_battery_current(Battery_power, DC_bus_voltage):
    """Calculate battery terminal current. Power in kW, voltage in V."""

    if Battery_power < 0:
        raise ValueError("Battery_power cannot be negative.")

    if DC_bus_voltage <= 0:
        raise ValueError("DC_bus_voltage must be positive.")

    return Battery_power * 1000 / DC_bus_voltage


def calculate_heat_generation(Battery_current, Internal_resistance):
    """Calculate irreversible Joule heat generation in W."""

    if Battery_current < 0:
        raise ValueError("Battery_current cannot be negative.")

    if Internal_resistance < 0:
        raise ValueError("Internal_resistance cannot be negative.")

    return Battery_current ** 2 * Internal_resistance


def calculate_heat_loss(
    Battery_temperature,
    Ambient_temperature,
    Thermal_conductance
):
    """Calculate heat transfer in W."""

    if Thermal_conductance < 0:
        raise ValueError("Thermal_conductance cannot be negative.")

    return Thermal_conductance * (
        Battery_temperature - Ambient_temperature
    )


def update_battery_temperature(
    Battery_temperature,
    Heat_generation,
    Heat_loss,
    Total_thermal_capacity,
    Time_step
):
    """Update lumped battery temperature."""

    if Total_thermal_capacity <= 0:
        raise ValueError("Total_thermal_capacity must be positive.")

    if Time_step <= 0:
        raise ValueError("Time_step must be positive.")

    if Heat_generation < 0:
        raise ValueError("Heat_generation cannot be negative.")

    Net_heat = Heat_generation - Heat_loss

    Temperature_change = (
        Net_heat * Time_step / Total_thermal_capacity
    )

    return Battery_temperature + Temperature_change