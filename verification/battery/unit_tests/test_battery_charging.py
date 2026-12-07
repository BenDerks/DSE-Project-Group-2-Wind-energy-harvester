import sys
from pathlib import Path

import pytest

# Project root
PROJECT_ROOT = Path(__file__).resolve().parents[3]

# EES-model directory
EES_MODEL_PATH = PROJECT_ROOT / "EES-model"

if str(EES_MODEL_PATH) not in sys.path:
    sys.path.insert(0, str(EES_MODEL_PATH))

from models.battery import update_battery


@pytest.fixture
def battery_config():
    """Reference NFPP-like configuration for controlled verification cases."""
    return {
        "capacity": 1000.0,                 # kWh
        "max_charge_power": 200.0,           # kW
        "max_discharge_power": 30.0,         # kW
        "min_soc": 0.15,                     # -
        "max_soc": 0.95,                     # -
        "charge_efficiency": 0.938,          # -
        "discharge_efficiency": 0.938,       # -
    }


def test_normal_battery_charging(battery_config):
    """
    Verify normal charging when neither the power limit nor capacity limit
    is active.

    Reference:
        P_charge = 100 kW
        E_added = 100 * 0.938 * 1 = 93.8 kWh
        E_final = 500 + 93.8 = 593.8 kWh
    """
    result = update_battery(
        Excess_power=100.0,
        Unmet_load=0.0,
        Battery_energy=500.0,
        Battery_throughput=0.0,
        Time_step_hours=1.0,
        Battery_config=battery_config,
    )

    assert result["Battery_charge_power"] == pytest.approx(100.0)
    assert result["Battery_discharge_power"] == pytest.approx(0.0)
    assert result["Battery_energy"] == pytest.approx(593.8)
    assert result["Battery_SOC"] == pytest.approx(0.5938)
    assert result["Battery_throughput"] == pytest.approx(100.0)


def test_maximum_charge_power_limit(battery_config):
    """
    Verify that charging power is limited to the configured maximum.

    Reference:
        Requested excess power = 250 kW
        Maximum charge power = 200 kW
        E_final = 500 + 200 * 0.938 * 1 = 687.6 kWh
    """
    result = update_battery(
        Excess_power=250.0,
        Unmet_load=0.0,
        Battery_energy=500.0,
        Battery_throughput=0.0,
        Time_step_hours=1.0,
        Battery_config=battery_config,
    )

    assert result["Battery_charge_power"] == pytest.approx(200.0)
    assert result["Battery_energy"] == pytest.approx(687.6)
    assert result["Battery_SOC"] == pytest.approx(0.6876)


def test_maximum_soc_capacity_limit(battery_config):
    """
    Verify that charging stops at maximum SOC.

    Reference:
        Maximum stored energy = 1000 * 0.95 = 950 kWh
        Available storage = 950 - 940 = 10 kWh
        Maximum charge power imposed by capacity:
            P = 10 / (0.938 * 1) = 10.66098... kW
        Final stored energy = 950 kWh
    """
    result = update_battery(
        Excess_power=100.0,
        Unmet_load=0.0,
        Battery_energy=940.0,
        Battery_throughput=0.0,
        Time_step_hours=1.0,
        Battery_config=battery_config,
    )

    expected_charge_power = 10.0 / 0.938

    assert result["Battery_charge_power"] == pytest.approx(
        expected_charge_power
    )
    assert result["Battery_energy"] == pytest.approx(950.0)
    assert result["Battery_SOC"] == pytest.approx(0.95)


def test_zero_excess_power_causes_no_charging(battery_config):
    """Verify that the battery does not charge when there is no excess power."""
    result = update_battery(
        Excess_power=0.0,
        Unmet_load=0.0,
        Battery_energy=500.0,
        Battery_throughput=0.0,
        Time_step_hours=1.0,
        Battery_config=battery_config,
    )

    assert result["Battery_charge_power"] == pytest.approx(0.0)
    assert result["Battery_discharge_power"] == pytest.approx(0.0)
    assert result["Battery_energy"] == pytest.approx(500.0)
    assert result["Battery_SOC"] == pytest.approx(0.5)
    assert result["Battery_throughput"] == pytest.approx(0.0)


@pytest.mark.parametrize("time_step_hours", [0.0, -1.0])
def test_non_positive_time_step_is_rejected(battery_config, time_step_hours):
    """Verify input validation for a zero or negative timestep."""
    with pytest.raises(ValueError, match="Time_step_hours must be positive"):
        update_battery(
            Excess_power=100.0,
            Unmet_load=0.0,
            Battery_energy=500.0,
            Battery_throughput=0.0,
            Time_step_hours=time_step_hours,
            Battery_config=battery_config,
        )
