
import pytest

from simulation.power_balance import calculate_power_balance


@pytest.fixture
def Battery_config():
    return {
        "capacity": 100.0,
        "min_soc": 0.10,
        "max_soc": 0.90,
        "charge_efficiency": 0.90,
        "discharge_efficiency": 0.90,
        "max_charge_power": 20.0,
        "max_discharge_power": 20.0,
    }


def run_balance(
    Battery_config,
    Generation_power,
    Load_power,
    Battery_energy=50.0,
    Battery_throughput=0.0,
    Time_step_hours=1.0,
):
    return calculate_power_balance(
        Generation_power=Generation_power,
        Load_power=Load_power,
        Battery_energy=Battery_energy,
        Battery_throughput=Battery_throughput,
        Time_step_hours=Time_step_hours,
        Battery_config=Battery_config,
    )


def test_generation_exactly_matches_load(Battery_config):
    Result = run_balance(Battery_config, 20.0, 20.0)

    assert Result["Delivered_power"] == pytest.approx(20.0)
    assert Result["Unmet_load"] == pytest.approx(0.0)
    assert Result["Excess_power"] == pytest.approx(0.0)
    assert Result["Outage_cause"] == "NONE"



def test_generation_exceeds_load(Battery_config):
    Result = run_balance(Battery_config, 30.0, 20.0)

    assert Result["Delivered_power"] == pytest.approx(20.0)
    assert Result["Battery_charge_power"] > 0.0
    assert Result["Battery_discharge_power"] == pytest.approx(0.0)
    assert Result["Excess_power"] == pytest.approx(0.0)


def test_excess_power_when_battery_is_full(Battery_config):
    Result = run_balance(
        Battery_config,
        Generation_power=30.0,
        Load_power=20.0,
        Battery_energy=90.0,
    )

    assert Result["Battery_charge_power"] == pytest.approx(0.0)
    assert Result["Excess_power"] == pytest.approx(10.0)


def test_generation_below_load_with_battery_support(Battery_config):
    Result = run_balance(
        Battery_config,
        Generation_power=10.0,
        Load_power=20.0,
        Battery_energy=50.0,
    )

    assert Result["Battery_discharge_power"] > 0.0
    assert Result["Delivered_power"] == pytest.approx(20.0)
    assert Result["Unmet_load"] == pytest.approx(0.0)
    assert Result["Outage_cause"] == "NONE"


def test_battery_cannot_charge_and_discharge_simultaneously(Battery_config):
    Result = run_balance(Battery_config, 30.0, 20.0)

    assert not (
        Result["Battery_charge_power"] > 0.0
        and Result["Battery_discharge_power"] > 0.0
    )


def test_battery_charge_power_limit(Battery_config):
    Battery_config["max_charge_power"] = 5.0

    Result = run_balance(
        Battery_config,
        Generation_power=50.0,
        Load_power=10.0,
        Battery_energy=50.0,
    )

    assert Result["Battery_charge_power"] == pytest.approx(5.0)


def test_battery_discharge_power_limit(Battery_config):
    Battery_config["max_discharge_power"] = 5.0

    Result = run_balance(
        Battery_config,
        Generation_power=0.0,
        Load_power=20.0,
        Battery_energy=80.0,
    )

    assert Result["Battery_discharge_power"] == pytest.approx(5.0)
    assert Result["Unmet_load"] == pytest.approx(15.0)
    assert Result["Power_limited"] is True
    assert Result["Outage_cause"] == "POWER_LIMITED"


def test_battery_stops_charging_at_max_soc(Battery_config):
    Result = run_balance(
        Battery_config,
        Generation_power=50.0,
        Load_power=10.0,
        Battery_energy=89.0,
    )

    assert Result["Battery_energy"] <= 90.0
    assert Result["Battery_SOC"] <= 0.90


def test_battery_stops_discharging_at_min_soc(Battery_config):
    Result = run_balance(
        Battery_config,
        Generation_power=0.0,
        Load_power=20.0,
        Battery_energy=20.0,
    )

    assert Result["Battery_energy"] >= 10.0
    assert Result["Battery_SOC"] >= 0.10


def test_battery_energy_limited_outage(Battery_config):
    Result = run_balance(
        Battery_config,
        Generation_power=0.0,
        Load_power=50.0,
        Battery_energy=20.0,
    )

    assert Result["Unmet_load"] > 0.0
    assert Result["Energy_limited"] is True
    assert Result["Outage_cause"] == "ENERGY_LIMITED"


def test_generation_limited_outage(Battery_config):
    Result = run_balance(
        Battery_config,
        Generation_power=0.0,
        Load_power=50.0,
        Battery_energy=10.0,
    )

    assert Result["Unmet_load"] > 0.0
    assert Result["Outage_cause"] == "ENERGY_LIMITED"


def test_unmet_load_is_zero_when_battery_covers_deficit(Battery_config):
    Result = run_balance(
        Battery_config,
        Generation_power=10.0,
        Load_power=20.0,
        Battery_energy=50.0,
    )

    assert Result["Unmet_load"] == pytest.approx(0.0)


def test_unmet_load_is_never_negative(Battery_config):
    Result = run_balance(
        Battery_config,
        Generation_power=10.0,
        Load_power=20.0,
        Battery_energy=50.0,
    )

    assert Result["Unmet_load"] >= 0.0


def test_excess_power_is_never_negative(Battery_config):
    Result = run_balance(
        Battery_config,
        Generation_power=30.0,
        Load_power=20.0,
    )

    assert Result["Excess_power"] >= 0.0


def test_battery_throughput_increases_during_charging(Battery_config):
    Result = run_balance(
        Battery_config,
        Generation_power=30.0,
        Load_power=20.0,
        Battery_throughput=10.0,
    )

    assert Result["Battery_throughput"] > 10.0


def test_battery_throughput_increases_during_discharging(Battery_config):
    Result = run_balance(
        Battery_config,
        Generation_power=10.0,
        Load_power=20.0,
        Battery_throughput=10.0,
    )

    assert Result["Battery_throughput"] > 10.0


def test_power_balance_is_conserved_during_charging(Battery_config):
    Generation_power = 30.0
    Load_power = 20.0

    Result = run_balance(
        Battery_config, Generation_power, Load_power
    )

    Input_power = (
        Generation_power + Result["Battery_discharge_power"]
    )
    Output_power = (
        Result["Delivered_power"]
        + Result["Battery_charge_power"]
        + Result["Excess_power"]
    )

    assert Input_power == pytest.approx(Output_power)


def test_power_balance_is_conserved_during_discharging(Battery_config):
    Generation_power = 10.0
    Load_power = 20.0

    Result = run_balance(
        Battery_config, Generation_power, Load_power
    )

    Input_power = (
        Generation_power + Result["Battery_discharge_power"]
    )
    Output_power = (
        Result["Delivered_power"]
        + Result["Battery_charge_power"]
        + Result["Excess_power"]
    )

    assert Input_power == pytest.approx(Output_power)


def test_power_balance_is_conserved_during_outage(Battery_config):
    Generation_power = 0.0
    Load_power = 50.0

    Result = run_balance(
        Battery_config,
        Generation_power,
        Load_power,
        Battery_energy=10.0,
    )

    Input_power = (
        Generation_power + Result["Battery_discharge_power"]
    )
    Output_power = (
        Result["Delivered_power"]
        + Result["Battery_charge_power"]
        + Result["Excess_power"]
    )

    assert Input_power == pytest.approx(Output_power)
    assert (
        Result["Delivered_power"] + Result["Unmet_load"]
        == pytest.approx(Load_power)
    )


@pytest.mark.parametrize(
    "Generation_power, Load_power",
    [(-1.0, 10.0), (10.0, -1.0)],
)
def test_negative_generation_or_load_is_rejected(
    Battery_config, Generation_power, Load_power
):
    with pytest.raises(ValueError):
        run_balance(
            Battery_config, Generation_power, Load_power
        )


def test_zero_time_step_is_rejected(Battery_config):
    with pytest.raises(ValueError):
        run_balance(
            Battery_config,
            Generation_power=10.0,
            Load_power=20.0,
            Time_step_hours=0.0,
        )
