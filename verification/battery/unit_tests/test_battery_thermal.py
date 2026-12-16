
"""Unit tests for the battery thermal model."""

import pytest

from models.thermal import (
    calculate_battery_current,
    calculate_heat_generation,
    calculate_heat_loss,
    update_battery_temperature,
)


# ---------------------------------------------------------------------------
# Battery current
# ---------------------------------------------------------------------------

def test_calculate_battery_current_nominal():
    assert calculate_battery_current(20.0, 400.0) == pytest.approx(50.0)


def test_calculate_battery_current_zero_power():
    assert calculate_battery_current(0.0, 400.0) == pytest.approx(0.0)


@pytest.mark.parametrize("voltage", [0.0, -48.0])
def test_calculate_battery_current_rejects_non_positive_voltage(voltage):
    with pytest.raises(ValueError, match="DC_bus_voltage must be positive"):
        calculate_battery_current(20.0, voltage)


def test_calculate_battery_current_rejects_negative_power():
    with pytest.raises(ValueError, match="Battery_power cannot be negative"):
        calculate_battery_current(-1.0, 400.0)


# ---------------------------------------------------------------------------
# Heat generation
# ---------------------------------------------------------------------------

def test_calculate_heat_generation_nominal():
    assert calculate_heat_generation(100.0, 0.0045) == pytest.approx(45.0)


@pytest.mark.parametrize(
    "current,resistance",
    [(0.0, 0.0045), (100.0, 0.0)],
)
def test_calculate_heat_generation_zero_input(current, resistance):
    assert calculate_heat_generation(current, resistance) == pytest.approx(0.0)


def test_calculate_heat_generation_rejects_negative_current():
    with pytest.raises(ValueError, match="Battery_current cannot be negative"):
        calculate_heat_generation(-1.0, 0.0045)


def test_calculate_heat_generation_rejects_negative_resistance():
    with pytest.raises(ValueError, match="Internal_resistance cannot be negative"):
        calculate_heat_generation(100.0, -0.0045)


# ---------------------------------------------------------------------------
# Heat loss
# ---------------------------------------------------------------------------

def test_calculate_heat_loss_when_battery_is_hotter_than_ambient():
    assert calculate_heat_loss(35.0, 25.0, 10.0) == pytest.approx(100.0)


def test_calculate_heat_loss_when_battery_is_cooler_than_ambient():
    assert calculate_heat_loss(15.0, 25.0, 10.0) == pytest.approx(-100.0)


def test_calculate_heat_loss_at_ambient_temperature():
    assert calculate_heat_loss(25.0, 25.0, 10.0) == pytest.approx(0.0)


def test_calculate_heat_loss_rejects_negative_conductance():
    with pytest.raises(ValueError, match="Thermal_conductance cannot be negative"):
        calculate_heat_loss(35.0, 25.0, -10.0)


# ---------------------------------------------------------------------------
# Battery temperature update
# ---------------------------------------------------------------------------

def test_update_battery_temperature_with_net_heating():
    # Net heat = 100 W; over 60 s and 12,000 J/K: +0.5 K.
    result = update_battery_temperature(25.0, 150.0, 50.0, 12000.0, 60.0)
    assert result == pytest.approx(25.5)


def test_update_battery_temperature_with_net_cooling():
    # Net heat = -100 W; over 60 s and 12,000 J/K: -0.5 K.
    result = update_battery_temperature(25.0, 50.0, 150.0, 12000.0, 60.0)
    assert result == pytest.approx(24.5)


def test_update_battery_temperature_with_zero_net_heat():
    result = update_battery_temperature(25.0, 100.0, 100.0, 12000.0, 60.0)
    assert result == pytest.approx(25.0)


@pytest.mark.parametrize("capacity", [0.0, -1.0])
def test_update_battery_temperature_rejects_non_positive_thermal_capacity(capacity):
    with pytest.raises(ValueError, match="Total_thermal_capacity must be positive"):
        update_battery_temperature(25.0, 100.0, 50.0, capacity, 60.0)


@pytest.mark.parametrize("time_step", [0.0, -1.0])
def test_update_battery_temperature_rejects_non_positive_time_step(time_step):
    with pytest.raises(ValueError, match="Time_step must be positive"):
        update_battery_temperature(25.0, 100.0, 50.0, 12000.0, time_step)


def test_update_battery_temperature_rejects_negative_heat_generation():
    with pytest.raises(ValueError, match="Heat_generation cannot be negative"):
        update_battery_temperature(25.0, -1.0, 0.0, 12000.0, 60.0)


# ---------------------------------------------------------------------------
# Additional thermal verification tests
# ---------------------------------------------------------------------------

def test_calculate_heat_loss_with_zero_conductance():
    """No heat transfer should occur when thermal conductance is zero."""
    result = calculate_heat_loss(
        Battery_temperature=50.0,
        Ambient_temperature=25.0,
        Thermal_conductance=0.0
    )

    assert result == pytest.approx(0.0)


def test_update_battery_temperature_with_negative_heat_loss():
    """
    A negative heat loss means the battery is colder than its environment.
    The battery should therefore gain heat and increase in temperature.
    """
    result = update_battery_temperature(
        Battery_temperature=15.0,
        Heat_generation=10.0,
        Heat_loss=-20.0,
        Total_thermal_capacity=6000.0,
        Time_step=60.0
    )

    assert result == pytest.approx(15.3)


def test_update_battery_temperature_conserves_thermal_energy():
    """
    The change in stored thermal energy must equal net heat input
    multiplied by the simulation time step.
    """
    Battery_temperature = 24.0
    Heat_generation = 123.4
    Heat_loss = 45.6
    Total_thermal_capacity = 8600.0
    Time_step = 37.5

    Updated_temperature = update_battery_temperature(
        Battery_temperature,
        Heat_generation,
        Heat_loss,
        Total_thermal_capacity,
        Time_step
    )

    Stored_energy_change = (
        Total_thermal_capacity
        * (Updated_temperature - Battery_temperature)
    )

    Expected_energy_change = (
        (Heat_generation - Heat_loss) * Time_step
    )

    assert Stored_energy_change == pytest.approx(
        Expected_energy_change
    )
