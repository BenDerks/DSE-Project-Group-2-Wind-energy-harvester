
import copy
import pytest

from inputs import config_loader


@pytest.fixture
def Valid_config():
    """Create a valid configuration for testing."""

    return {
        "simulation": {
            "duration_days": 90,
            "time_step": 10,
        },

        "load": {
            "power": 20.0,
        },

        "battery": {
            "capacity": 1000.0,
            "max_charge_power": 200.0,
            "max_discharge_power": 30.0,
            "initial_soc": 0.60,
            "initial_temperature": 25.0,
            "dc_bus_voltage": 400.0,
            "mode": "single",
            "technologies": ["LFP"],

            "LFP": {
                "min_soc": 0.10,
                "max_soc": 0.95,
                "charge_efficiency": 0.922,
                "discharge_efficiency": 0.922,
                "initial_internal_resistance": 0.001,
                "module_capacity": 100.0,
                "specific_energy": 0.166,
                "volumetric_energy_density": 150.0,
                "specific_heat_capacity": 800.0,
                "effective_heat_transfer_area_air": 2.88,
                "effective_heat_transfer_area_water": 0.96,
                "cycle_degradation_per_efc": 3.175e-5,
                "calendar_degradation_per_day": 2.2e-5,
                "reference_temperature": 25.0,
                "calendar_activation_energy": 47500.0,
                "cycle_activation_energy": 34000.0,
                "soc_ageing_coefficient": 2.8575,
                "dod_ageing_coefficient": 4.0253,
                "c_rate_ageing_coefficient": 0.063,
            },
        },

        "thermal": {
            "ambient_temperature": 25.0,
            "cooling_medium": "air",
            "heat_transfer_coefficient_air": 30.0,
            "heat_transfer_coefficient_water": 500.0,
        },

        "input": {
            "generation_mode": "legacy",
            "time_series_file": "sample.csv",
        },
    }


# ============================================================
# VALIDATE CONFIGURATION
# ============================================================

def test_valid_configuration_is_accepted(Valid_config):
    """A valid configuration should pass validation."""

    Result = config_loader.validate_config(Valid_config)

    assert Result is None


@pytest.mark.parametrize(
    "Parameter, Value",
    [
        ("duration_days", 0),
        ("duration_days", -1),
        ("time_step", 0),
        ("time_step", -1),
    ],
)
def test_invalid_simulation_settings_are_rejected(
    Valid_config, Parameter, Value
):
    Valid_config["simulation"][Parameter] = Value

    with pytest.raises(ValueError):
        config_loader.validate_config(Valid_config)


@pytest.mark.parametrize(
    "Parameter, Value",
    [
        ("power", 0),
        ("power", -1),
    ],
)
def test_invalid_load_power_is_rejected(
    Valid_config, Parameter, Value
):
    Valid_config["load"][Parameter] = Value

    with pytest.raises(ValueError):
        config_loader.validate_config(Valid_config)


@pytest.mark.parametrize(
    "Parameter, Value",
    [
        ("capacity", 0),
        ("max_charge_power", 0),
        ("max_discharge_power", 0),
        ("dc_bus_voltage", 0),
    ],
)
def test_invalid_general_battery_parameters_are_rejected(
    Valid_config, Parameter, Value
):
    Valid_config["battery"][Parameter] = Value

    with pytest.raises(ValueError):
        config_loader.validate_config(Valid_config)


@pytest.mark.parametrize(
    "Parameter, Value",
    [
        ("initial_soc", -0.01),
        ("initial_soc", 1.01),
    ],
)
def test_initial_soc_outside_physical_limits_is_rejected(
    Valid_config, Parameter, Value
):
    Valid_config["battery"][Parameter] = Value

    with pytest.raises(ValueError):
        config_loader.validate_config(Valid_config)


@pytest.mark.parametrize(
    "Parameter, Value",
    [
        ("initial_temperature", -273.15),
        ("initial_temperature", -300.0),
    ],
)
def test_invalid_initial_battery_temperature_is_rejected(
    Valid_config, Parameter, Value
):
    Valid_config["battery"][Parameter] = Value

    with pytest.raises(ValueError):
        config_loader.validate_config(Valid_config)


def test_missing_general_battery_parameter_is_rejected(Valid_config):
    del Valid_config["battery"]["capacity"]

    with pytest.raises(ValueError, match="Missing battery configuration parameter"):
        config_loader.validate_config(Valid_config)


# ============================================================
# THERMAL CONFIGURATION
# ============================================================

def test_invalid_ambient_temperature_is_rejected(Valid_config):
    Valid_config["thermal"]["ambient_temperature"] = -273.15

    with pytest.raises(ValueError):
        config_loader.validate_config(Valid_config)


@pytest.mark.parametrize(
    "Cooling_medium",
    ["oil", "nitrogen", "invalid"],
)
def test_unsupported_cooling_medium_is_rejected(
    Valid_config, Cooling_medium
):
    Valid_config["thermal"]["cooling_medium"] = Cooling_medium

    with pytest.raises(ValueError):
        config_loader.validate_config(Valid_config)


@pytest.mark.parametrize(
    "Parameter",
    [
        "heat_transfer_coefficient_air",
        "heat_transfer_coefficient_water",
    ],
)
def test_negative_heat_transfer_coefficient_is_rejected(
    Valid_config, Parameter
):
    Valid_config["thermal"][Parameter] = -1.0

    with pytest.raises(ValueError):
        config_loader.validate_config(Valid_config)


def test_zero_heat_transfer_coefficient_is_accepted(Valid_config):
    Valid_config["thermal"]["heat_transfer_coefficient_air"] = 0.0

    assert config_loader.validate_config(Valid_config) is None


# ============================================================
# BATTERY SELECTION
# ============================================================

def test_invalid_battery_mode_is_rejected(Valid_config):
    Valid_config["battery"]["mode"] = "invalid"

    with pytest.raises(ValueError):
        config_loader.validate_config(Valid_config)


def test_empty_technology_selection_is_rejected(Valid_config):
    Valid_config["battery"]["technologies"] = []

    with pytest.raises(ValueError):
        config_loader.validate_config(Valid_config)


def test_single_mode_requires_exactly_one_technology(Valid_config):
    Valid_config["battery"]["technologies"] = ["LFP", "NFPP"]

    with pytest.raises(ValueError):
        config_loader.validate_config(Valid_config)


def test_comparison_mode_accepts_multiple_technologies(Valid_config):
    Valid_config["battery"]["mode"] = "comparison"
    Valid_config["battery"]["technologies"] = ["LFP", "NFPP"]

    Valid_config["battery"]["NFPP"] = copy.deepcopy(
        Valid_config["battery"]["LFP"]
    )

    assert config_loader.validate_config(Valid_config) is None


def test_unknown_battery_technology_is_rejected(Valid_config):
    Valid_config["battery"]["technologies"] = ["UNKNOWN"]

    with pytest.raises(ValueError):
        config_loader.validate_config(Valid_config)


def test_missing_battery_profile_is_rejected(Valid_config):
    del Valid_config["battery"]["LFP"]

    with pytest.raises(ValueError):
        config_loader.validate_config(Valid_config)


# ============================================================
# BATTERY PROFILE VALIDATION
# ============================================================

def test_missing_battery_profile_parameter_is_rejected(Valid_config):
    del Valid_config["battery"]["LFP"]["specific_energy"]

    with pytest.raises(ValueError, match="Missing specific_energy"):
        config_loader.validate_config(Valid_config)


@pytest.mark.parametrize(
    "Parameter, Value",
    [
        ("min_soc", -0.1),
        ("min_soc", 1.1),
        ("max_soc", -0.1),
        ("max_soc", 1.1),
    ],
)
def test_soc_limits_outside_physical_range_are_rejected(
    Valid_config, Parameter, Value
):
    Valid_config["battery"]["LFP"][Parameter] = Value

    with pytest.raises(ValueError):
        config_loader.validate_config(Valid_config)


def test_minimum_soc_must_be_lower_than_maximum_soc(Valid_config):
    Valid_config["battery"]["LFP"]["min_soc"] = 0.95
    Valid_config["battery"]["LFP"]["max_soc"] = 0.95

    with pytest.raises(ValueError):
        config_loader.validate_config(Valid_config)


def test_initial_soc_must_be_within_battery_soc_limits(Valid_config):
    Valid_config["battery"]["initial_soc"] = 0.05

    with pytest.raises(ValueError):
        config_loader.validate_config(Valid_config)


@pytest.mark.parametrize(
    "Parameter, Value",
    [
        ("charge_efficiency", 0),
        ("charge_efficiency", 1.01),
        ("discharge_efficiency", 0),
        ("discharge_efficiency", 1.01),
    ],
)
def test_invalid_battery_efficiency_is_rejected(
    Valid_config, Parameter, Value
):
    Valid_config["battery"]["LFP"][Parameter] = Value

    with pytest.raises(ValueError):
        config_loader.validate_config(Valid_config)


@pytest.mark.parametrize(
    "Parameter",
    [
        "initial_internal_resistance",
        "module_capacity",
        "specific_energy",
        "volumetric_energy_density",
        "specific_heat_capacity",
        "effective_heat_transfer_area_air",
        "effective_heat_transfer_area_water",
    ],
)
def test_nonpositive_battery_properties_are_rejected(
    Valid_config, Parameter
):
    Valid_config["battery"]["LFP"][Parameter] = 0.0

    with pytest.raises(ValueError):
        config_loader.validate_config(Valid_config)


@pytest.mark.parametrize(
    "Parameter",
    [
        "cycle_degradation_per_efc",
        "calendar_degradation_per_day",
    ],
)
def test_negative_degradation_parameters_are_rejected(
    Valid_config, Parameter
):
    Valid_config["battery"]["LFP"][Parameter] = -1e-5

    with pytest.raises(ValueError):
        config_loader.validate_config(Valid_config)


def test_invalid_reference_temperature_is_rejected(Valid_config):
    Valid_config["battery"]["LFP"]["reference_temperature"] = -273.15

    with pytest.raises(ValueError):
        config_loader.validate_config(Valid_config)


@pytest.mark.parametrize(
    "Parameter",
    [
        "calendar_activation_energy",
        "cycle_activation_energy",
    ],
)
def test_negative_activation_energy_is_rejected(
    Valid_config, Parameter
):
    Valid_config["battery"]["LFP"][Parameter] = -1.0

    with pytest.raises(ValueError):
        config_loader.validate_config(Valid_config)


@pytest.mark.parametrize(
    "Parameter",
    [
        "soc_ageing_coefficient",
        "dod_ageing_coefficient",
        "c_rate_ageing_coefficient",
    ],
)
def test_negative_optional_ageing_coefficient_is_rejected(
    Valid_config, Parameter
):
    Valid_config["battery"]["LFP"][Parameter] = -1.0

    with pytest.raises(ValueError):
        config_loader.validate_config(Valid_config)


def test_zero_ageing_coefficients_are_accepted(Valid_config):
    for Parameter in [
        "soc_ageing_coefficient",
        "dod_ageing_coefficient",
        "c_rate_ageing_coefficient",
    ]:
        Valid_config["battery"]["LFP"][Parameter] = 0.0

    assert config_loader.validate_config(Valid_config) is None


def test_missing_optional_ageing_coefficients_are_allowed(Valid_config):
    for Parameter in [
        "soc_ageing_coefficient",
        "dod_ageing_coefficient",
        "c_rate_ageing_coefficient",
    ]:
        del Valid_config["battery"]["LFP"][Parameter]

    assert config_loader.validate_config(Valid_config) is None


# ============================================================
# INPUT CONFIGURATION
# ============================================================

def test_missing_input_section_is_rejected(Valid_config):
    del Valid_config["input"]

    with pytest.raises(ValueError, match="Missing \\[input\\]"):
        config_loader.validate_config(Valid_config)


@pytest.mark.parametrize(
    "Generation_mode",
    ["legacy", "wind", "solar", "wind_solar"],
)
def test_supported_generation_modes_are_accepted(
    Valid_config, Generation_mode
):
    Valid_config["input"]["generation_mode"] = Generation_mode

    if Generation_mode == "wind":
        Valid_config["input"]["wind_time_series_file"] = "wind.csv"

    elif Generation_mode == "solar":
        Valid_config["input"]["solar_time_series_file"] = "solar.csv"

    elif Generation_mode == "wind_solar":
        Valid_config["input"]["wind_time_series_file"] = "wind.csv"
        Valid_config["input"]["solar_time_series_file"] = "solar.csv"

    assert config_loader.validate_config(Valid_config) is None


def test_unknown_generation_mode_is_rejected(Valid_config):
    Valid_config["input"]["generation_mode"] = "invalid"

    with pytest.raises(ValueError):
        config_loader.validate_config(Valid_config)


@pytest.mark.parametrize(
    "Generation_mode, Required_parameter",
    [
        ("legacy", "time_series_file"),
        ("wind", "wind_time_series_file"),
        ("solar", "solar_time_series_file"),
        ("wind_solar", "wind_time_series_file"),
        ("wind_solar", "solar_time_series_file"),
    ],
)
def test_missing_generation_file_is_rejected(
    Valid_config, Generation_mode, Required_parameter
):
    Valid_config["input"]["generation_mode"] = Generation_mode
    Valid_config["input"].pop(Required_parameter, None)

    with pytest.raises(ValueError):
        config_loader.validate_config(Valid_config)


# ============================================================
# PREPARE BATTERY CONFIGURATIONS
# ============================================================

def test_shared_battery_parameters_are_copied(Valid_config):
    Result = config_loader.prepare_battery_configurations(
        copy.deepcopy(Valid_config)
    )

    Battery = Result["battery_configurations"]["LFP"]

    assert Battery["capacity"] == pytest.approx(1000.0)
    assert Battery["max_charge_power"] == pytest.approx(200.0)
    assert Battery["max_discharge_power"] == pytest.approx(30.0)
    assert Battery["initial_soc"] == pytest.approx(0.60)


def test_technology_specific_parameters_are_copied(Valid_config):
    Result = config_loader.prepare_battery_configurations(
        copy.deepcopy(Valid_config)
    )

    Battery = Result["battery_configurations"]["LFP"]

    assert Battery["min_soc"] == pytest.approx(0.10)
    assert Battery["max_soc"] == pytest.approx(0.95)
    assert Battery["charge_efficiency"] == pytest.approx(0.922)
    assert Battery["discharge_efficiency"] == pytest.approx(0.922)
    assert Battery["specific_energy"] == pytest.approx(0.166)


def test_missing_ageing_coefficients_default_to_zero(Valid_config):
    del Valid_config["battery"]["LFP"]["soc_ageing_coefficient"]
    del Valid_config["battery"]["LFP"]["dod_ageing_coefficient"]
    del Valid_config["battery"]["LFP"]["c_rate_ageing_coefficient"]

    Result = config_loader.prepare_battery_configurations(
        Valid_config
    )

    Battery = Result["battery_configurations"]["LFP"]

    assert Battery["soc_ageing_coefficient"] == 0.0
    assert Battery["dod_ageing_coefficient"] == 0.0
    assert Battery["c_rate_ageing_coefficient"] == 0.0


def test_multiple_battery_configurations_are_prepared(Valid_config):
    Valid_config["battery"]["mode"] = "comparison"
    Valid_config["battery"]["technologies"] = ["LFP", "NFPP"]

    Valid_config["battery"]["NFPP"] = copy.deepcopy(
        Valid_config["battery"]["LFP"]
    )

    Result = config_loader.prepare_battery_configurations(
        Valid_config
    )

    assert "LFP" in Result["battery_configurations"]
    assert "NFPP" in Result["battery_configurations"]


# ============================================================
# LOAD CONFIGURATION
# ============================================================

def test_load_config_reads_and_prepares_toml_file(
    tmp_path, monkeypatch
):
    """The loader should read, validate and prepare the TOML configuration."""

    Inputs_directory = tmp_path / "inputs"
    Inputs_directory.mkdir()

    Config_file = tmp_path / "user_config.toml"

    Config_file.write_text(
        """
[simulation]
duration_days = 90
time_step = 10

[load]
power = 20.0

[battery]
capacity = 1000.0
max_charge_power = 200.0
max_discharge_power = 30.0
initial_soc = 0.60
initial_temperature = 25.0
dc_bus_voltage = 400.0
mode = "single"
technologies = ["LFP"]

[battery.LFP]
min_soc = 0.10
max_soc = 0.95
charge_efficiency = 0.922
discharge_efficiency = 0.922
initial_internal_resistance = 0.001
module_capacity = 100.0
specific_energy = 0.166
volumetric_energy_density = 150.0
specific_heat_capacity = 800.0
effective_heat_transfer_area_air = 2.88
effective_heat_transfer_area_water = 0.96
cycle_degradation_per_efc = 0.00003175
calendar_degradation_per_day = 0.000022
reference_temperature = 25.0
calendar_activation_energy = 47500.0
cycle_activation_energy = 34000.0

[thermal]
ambient_temperature = 25.0
cooling_medium = "air"
heat_transfer_coefficient_air = 30.0
heat_transfer_coefficient_water = 500.0

[input]
generation_mode = "legacy"
time_series_file = "sample.csv"
""",
        encoding="utf-8"
    )

    monkeypatch.setattr(
        config_loader,
        "__file__",
        str(Inputs_directory / "config_loader.py")
    )

    Result = config_loader.load_config()

    assert Result["simulation"]["duration_days"] == 90
    assert "battery_configurations" in Result
    assert "LFP" in Result["battery_configurations"]
