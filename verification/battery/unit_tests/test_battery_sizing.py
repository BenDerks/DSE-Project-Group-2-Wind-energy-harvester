
import pytest

from analysis.battery_sizing import (
    validate_sizing_inputs,
    calculate_required_capacity,
    calculate_module_count,
    calculate_system_properties,
    calculate_available_autonomy,
    calculate_initial_sizing,
    check_dynamic_sizing,
)


@pytest.fixture
def Battery_config():
    return {
        "capacity": 1000.0,
        "min_soc": 0.15,
        "max_soc": 0.95,
        "discharge_efficiency": 0.90,
        "module_capacity": 100.0,
        "specific_energy": 0.10,
        "volumetric_energy_density": 100.0,
        "specific_heat_capacity": 900.0,
    }


def test_valid_sizing_inputs():
    validate_sizing_inputs(20.0, 50.0, 0.15, 0.95, 1.0)


@pytest.mark.parametrize(
    "Load_power, Autonomy",
    [(0.0, 50.0), (-1.0, 50.0), (20.0, 0.0), (20.0, -1.0)],
)
def test_invalid_load_or_autonomy(Load_power, Autonomy):
    with pytest.raises(ValueError):
        validate_sizing_inputs(Load_power, Autonomy, 0.15, 0.95, 1.0)


@pytest.mark.parametrize(
    "Min_SOC, Max_SOC",
    [(0.5, 0.5), (0.6, 0.5), (-0.1, 0.9), (0.1, 1.1)],
)
def test_invalid_soc_range(Min_SOC, Max_SOC):
    with pytest.raises(ValueError):
        validate_sizing_inputs(20.0, 50.0, Min_SOC, Max_SOC, 1.0)


@pytest.mark.parametrize("SOH", [0.0, -0.1, 1.1])
def test_invalid_soh(SOH):
    with pytest.raises(ValueError):
        validate_sizing_inputs(20.0, 50.0, 0.15, 0.95, SOH)


def test_required_capacity_calculation(Battery_config):
    Result = calculate_required_capacity(
        20.0, 50.0, Battery_config
    )

    Expected = (20.0 * 50.0) / (0.80 * 1.0 * 0.90)
    assert Result == pytest.approx(Expected)


def test_required_capacity_increases_with_lower_soh(Battery_config):
    Full_SOH = calculate_required_capacity(
        20.0, 50.0, Battery_config, SOH=1.0
    )
    Reduced_SOH = calculate_required_capacity(
        20.0, 50.0, Battery_config, SOH=0.8
    )

    assert Reduced_SOH > Full_SOH


def test_required_capacity_increases_with_lower_efficiency(Battery_config):
    Original = calculate_required_capacity(
        20.0, 50.0, Battery_config
    )

    Battery_config["discharge_efficiency"] = 0.80
    Lower_efficiency = calculate_required_capacity(
        20.0, 50.0, Battery_config
    )

    assert Lower_efficiency > Original


def test_invalid_discharge_efficiency(Battery_config):
    Battery_config["discharge_efficiency"] = 0.0

    with pytest.raises(ValueError):
        calculate_required_capacity(20.0, 50.0, Battery_config)


def test_module_count_rounds_up(Battery_config):
    assert calculate_module_count(250.0, Battery_config) == 3


def test_module_count_exact_multiple(Battery_config):
    assert calculate_module_count(300.0, Battery_config) == 3


@pytest.mark.parametrize("Required_capacity", [0.0, -10.0])
def test_invalid_required_capacity_for_module_count(
    Required_capacity, Battery_config
):
    with pytest.raises(ValueError):
        calculate_module_count(Required_capacity, Battery_config)


def test_system_properties_calculation(Battery_config):
    Result = calculate_system_properties(1000.0, Battery_config)

    assert Result["Total_battery_mass"] == pytest.approx(10000.0)
    assert Result["Total_battery_volume"] == pytest.approx(10.0)
    assert Result["Total_thermal_capacity"] == pytest.approx(9000000.0)


def test_system_properties_return_installed_capacity(Battery_config):
    Result = calculate_system_properties(500.0, Battery_config)

    assert Result["Installed_capacity"] == pytest.approx(500.0)


def test_invalid_installed_capacity(Battery_config):
    with pytest.raises(ValueError):
        calculate_system_properties(0.0, Battery_config)


def test_invalid_system_properties(Battery_config):
    Battery_config["specific_energy"] = 0.0

    with pytest.raises(ValueError):
        calculate_system_properties(1000.0, Battery_config)


def test_available_autonomy_calculation(Battery_config):
    Result = calculate_available_autonomy(
        1000.0, 20.0, Battery_config, SOH=1.0
    )

    Expected = (1000.0 * 0.80 * 1.0 * 0.90) / 20.0
    assert Result == pytest.approx(Expected)


def test_available_autonomy_decreases_with_soh(Battery_config):
    Full_SOH = calculate_available_autonomy(
        1000.0, 20.0, Battery_config, SOH=1.0
    )
    Reduced_SOH = calculate_available_autonomy(
        1000.0, 20.0, Battery_config, SOH=0.8
    )

    assert Reduced_SOH < Full_SOH


def test_available_autonomy_increases_with_installed_capacity(Battery_config):
    Small = calculate_available_autonomy(
        500.0, 20.0, Battery_config, SOH=1.0
    )
    Large = calculate_available_autonomy(
        1000.0, 20.0, Battery_config, SOH=1.0
    )

    assert Large > Small


def test_initial_sizing_returns_required_fields(Battery_config):
    Result = calculate_initial_sizing(
        20.0, 50.0, Battery_config
    )

    Required_fields = [
        "Required_capacity",
        "Number_of_modules",
        "Installed_capacity",
        "Available_autonomy",
        "Total_battery_mass",
        "Total_battery_volume",
        "Total_thermal_capacity",
    ]

    for Field in Required_fields:
        assert Field in Result


def test_initial_sizing_installs_enough_modules(Battery_config):
    Result = calculate_initial_sizing(
        20.0, 50.0, Battery_config
    )

    assert Result["Installed_capacity"] >= Result["Required_capacity"]


def test_initial_sizing_uses_whole_modules(Battery_config):
    Result = calculate_initial_sizing(
        20.0, 50.0, Battery_config
    )

    assert Result["Installed_capacity"] == pytest.approx(
        Result["Number_of_modules"] * Battery_config["module_capacity"]
    )


def test_initial_sizing_meets_autonomy_requirement(Battery_config):
    Result = calculate_initial_sizing(
        20.0, 50.0, Battery_config
    )

    assert Result["Available_autonomy"] >= 50.0


def test_dynamic_sizing_adds_modules_when_needed(Battery_config):
    Result = check_dynamic_sizing(
        Current_module_count=5,
        Load_power=20.0,
        Autonomy_requirement=50.0,
        Battery_config=Battery_config,
        SOH=0.8,
    )

    assert Result["Expansion_required"] is True
    assert Result["Additional_modules"] > 0
    assert Result["New_module_count"] > Result["Current_module_count"]


def test_dynamic_sizing_does_not_remove_modules(Battery_config):
    Result = check_dynamic_sizing(
        Current_module_count=20,
        Load_power=20.0,
        Autonomy_requirement=50.0,
        Battery_config=Battery_config,
        SOH=1.0,
    )

    assert Result["New_module_count"] >= Result["Current_module_count"]
    assert Result["Additional_modules"] >= 0


def test_dynamic_sizing_respects_trigger_fraction(Battery_config):
    Result = check_dynamic_sizing(
        Current_module_count=20,
        Load_power=20.0,
        Autonomy_requirement=50.0,
        Battery_config=Battery_config,
        SOH=1.0,
        Trigger_autonomy_fraction=0.5,
    )

    assert Result["Expansion_threshold"] == pytest.approx(25.0)


def test_dynamic_sizing_returns_system_properties(Battery_config):
    Result = check_dynamic_sizing(
        Current_module_count=20,
        Load_power=20.0,
        Autonomy_requirement=50.0,
        Battery_config=Battery_config,
        SOH=1.0,
    )

    assert Result["Total_battery_mass"] > 0.0
    assert Result["Total_battery_volume"] > 0.0
    assert Result["Total_thermal_capacity"] > 0.0


def test_dynamic_sizing_rejects_zero_modules(Battery_config):
    with pytest.raises(ValueError):
        check_dynamic_sizing(
            0, 20.0, 50.0, Battery_config, SOH=1.0
        )


def test_dynamic_sizing_rejects_invalid_trigger(Battery_config):
    with pytest.raises(ValueError):
        check_dynamic_sizing(
            10, 20.0, 50.0, Battery_config,
            SOH=1.0,
            Trigger_autonomy_fraction=0.0,
        )
