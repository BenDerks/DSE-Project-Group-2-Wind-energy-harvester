import tomllib
from pathlib import Path


def load_config():

    Config_path = Path(__file__).parent.parent / "user_config.toml"

    with open(Config_path, "rb") as Config_file:
        Config = tomllib.load(Config_file)

    validate_config(Config)

    Config = prepare_battery_configurations(Config)

    return Config


def validate_config(Config):

    # Simulation settings.
    Simulation = Config["simulation"]

    if Simulation["duration_days"] <= 0:
        raise ValueError("Simulation duration must be greater than 0.")

    if Simulation["time_step"] <= 0:
        raise ValueError("Time step must be greater than 0.")

    # Load settings.
    if Config["load"]["power"] <= 0:
        raise ValueError("Load power must be greater than 0.")

    # General battery settings.
    Battery = Config["battery"]

    Required_battery_parameters = [
        "capacity",
        "max_charge_power",
        "max_discharge_power",
        "initial_soc",
        "initial_temperature",
        "dc_bus_voltage"
    ]

    for Parameter in Required_battery_parameters:
        if Parameter not in Battery:
            raise ValueError(
                f"Missing battery configuration parameter: {Parameter}"
            )

    if Battery["capacity"] <= 0:
        raise ValueError("Battery capacity must be greater than 0.")

    if Battery["max_charge_power"] <= 0:
        raise ValueError("Maximum charge power must be greater than 0.")

    if Battery["max_discharge_power"] <= 0:
        raise ValueError("Maximum discharge power must be greater than 0.")

    if Battery["dc_bus_voltage"] <= 0:
        raise ValueError("DC bus voltage must be greater than 0.")

    if Battery["initial_temperature"] <= -273.15:
        raise ValueError(
            "Initial battery temperature must be above absolute zero."
        )

    if not 0 <= Battery["initial_soc"] <= 1:
        raise ValueError("Initial SOC must be between 0 and 1.")

    # Thermal settings.
    Thermal = Config["thermal"]

    if Thermal["ambient_temperature"] <= -273.15:
        raise ValueError(
            "Ambient temperature must be above absolute zero."
        )

    Cooling_medium = Thermal["cooling_medium"].lower()

    if Cooling_medium not in ["air", "water"]:
        raise ValueError(
            "Cooling medium must be either 'air' or 'water'."
        )

    for Parameter in [
        "heat_transfer_coefficient_air",
        "heat_transfer_coefficient_water"
    ]:
        if Thermal[Parameter] < 0:
            raise ValueError(f"{Parameter} must not be negative.")

    # Battery selection settings.
    Battery_mode = Battery["mode"]

    if Battery_mode not in ["single", "comparison"]:
        raise ValueError(
            "Battery mode must be 'single' or 'comparison'."
        )

    Technologies = Battery["technologies"]

    if not Technologies:
        raise ValueError("At least one battery technology must be selected.")

    if Battery_mode == "single" and len(Technologies) != 1:
        raise ValueError(
            "Single mode requires exactly one battery technology."
        )

    Allowed_technologies = ["LFP", "NFPP", "PBA"]

    for Technology in Technologies:

        if Technology not in Allowed_technologies:
            raise ValueError(f"Unknown battery technology: {Technology}")

        if Technology not in Battery:
            raise ValueError(
                f"Missing battery profile for {Technology}."
            )

        Battery_profile = Battery[Technology]

        # Required technology-specific parameters.
        Required_profile_parameters = [
            "min_soc",
            "max_soc",
            "charge_efficiency",
            "discharge_efficiency",
            "initial_internal_resistance",
            "module_capacity",
            "specific_energy",
            "volumetric_energy_density",
            "specific_heat_capacity",
            "effective_heat_transfer_area_air",
            "effective_heat_transfer_area_water",
            "cycle_degradation_per_efc",
            "calendar_degradation_per_day",
            "reference_temperature",
            "calendar_activation_energy",
            "cycle_activation_energy"
        ]

        for Parameter in Required_profile_parameters:
            if Parameter not in Battery_profile:
                raise ValueError(
                    f"Missing {Parameter} in battery profile {Technology}."
                )

        # SOC validation.
        if not 0 <= Battery_profile["min_soc"] <= 1:
            raise ValueError(
                f"Minimum SOC for {Technology} must be between 0 and 1."
            )

        if not 0 <= Battery_profile["max_soc"] <= 1:
            raise ValueError(
                f"Maximum SOC for {Technology} must be between 0 and 1."
            )

        if not Battery_profile["min_soc"] < Battery_profile["max_soc"]:
            raise ValueError(
                f"Minimum SOC must be lower than maximum SOC for {Technology}."
            )

        if not (
            Battery_profile["min_soc"]
            <= Battery["initial_soc"]
            <= Battery_profile["max_soc"]
        ):
            raise ValueError(
                f"Initial SOC must be between minimum and maximum SOC for {Technology}."
            )

        # Efficiency validation.
        if not 0 < Battery_profile["charge_efficiency"] <= 1:
            raise ValueError(
                f"Charge efficiency for {Technology} must be between 0 and 1."
            )

        if not 0 < Battery_profile["discharge_efficiency"] <= 1:
            raise ValueError(
                f"Discharge efficiency for {Technology} must be between 0 and 1."
            )

        # Positive sizing and electrical properties.
        Positive_parameters = [
            "initial_internal_resistance",
            "module_capacity",
            "specific_energy",
            "volumetric_energy_density",
            "specific_heat_capacity",
            "effective_heat_transfer_area_air",
            "effective_heat_transfer_area_water"
        ]

        for Parameter in Positive_parameters:
            if Battery_profile[Parameter] <= 0:
                raise ValueError(
                    f"{Parameter} for {Technology} must be positive."
                )

        # Degradation validation.
        if Battery_profile["cycle_degradation_per_efc"] < 0:
            raise ValueError(
                f"Cycle degradation for {Technology} must not be negative."
            )

        if Battery_profile["calendar_degradation_per_day"] < 0:
            raise ValueError(
                f"Calendar degradation for {Technology} must not be negative."
            )

        if Battery_profile["reference_temperature"] <= -273.15:
            raise ValueError(
                f"Reference temperature for {Technology} must be above absolute zero."
            )

        if (
            Battery_profile["calendar_activation_energy"] < 0 or
            Battery_profile["cycle_activation_energy"] < 0
        ):
            raise ValueError(
                f"Activation energies for {Technology} must not be negative."
            )

        # Optional ageing coefficients. Missing values are neutral (zero).
        for Parameter in [
            "soc_ageing_coefficient",
            "dod_ageing_coefficient",
            "c_rate_ageing_coefficient"
        ]:
            if Parameter in Battery_profile and Battery_profile[Parameter] < 0:
                raise ValueError(
                    f"{Parameter} for {Technology} must not be negative."
                )

    
    # Input settings.
    Input = Config.get("input")

    if Input is None:
        raise ValueError("Missing [input] configuration section.")

    Generation_mode = Input.get(
        "generation_mode",
        "legacy"
    ).lower()

    Allowed_generation_modes = [
        "legacy",
        "wind",
        "solar",
        "wind_solar"
    ]

    if Generation_mode not in Allowed_generation_modes:
        raise ValueError(
            f"Unknown generation mode: {Generation_mode}. "
            f"Choose from {Allowed_generation_modes}."
        )

    Required_input_files = {
        "legacy": ["time_series_file"],
        "wind": ["wind_time_series_file"],
        "solar": ["solar_time_series_file"],
        "wind_solar": [
            "wind_time_series_file",
            "solar_time_series_file"
        ]
    }

    for Parameter in Required_input_files[Generation_mode]:

        if not Input.get(Parameter):
            raise ValueError(
                f"Missing input configuration parameter: {Parameter}"
            )


def prepare_battery_configurations(Config):

    Battery = Config["battery"]

    Battery_configurations = {}

    Shared_parameters = {
        "capacity": Battery["capacity"],
        "max_charge_power": Battery["max_charge_power"],
        "max_discharge_power": Battery["max_discharge_power"],
        "initial_soc": Battery["initial_soc"]
    }

    for Technology in Battery["technologies"]:

        Battery_profile = Battery[Technology]

        Battery_configurations[Technology] = {
            **Shared_parameters,

            # Operating limits.
            "min_soc": Battery_profile["min_soc"],
            "max_soc": Battery_profile["max_soc"],

            # Electrical properties.
            "charge_efficiency": Battery_profile["charge_efficiency"],
            "discharge_efficiency": Battery_profile["discharge_efficiency"],
            "initial_internal_resistance": (
                Battery_profile["initial_internal_resistance"]
            ),

            # Battery sizing and thermal properties.
            "module_capacity": Battery_profile["module_capacity"],
            "specific_energy": Battery_profile["specific_energy"],
            "volumetric_energy_density": (
                Battery_profile["volumetric_energy_density"]
            ),
            "specific_heat_capacity": (
                Battery_profile["specific_heat_capacity"]
            ),
            "effective_heat_transfer_area_air": (
                Battery_profile["effective_heat_transfer_area_air"]
            ),
            "effective_heat_transfer_area_water": (
                Battery_profile["effective_heat_transfer_area_water"]
            ),

            # Degradation properties.
            "cycle_degradation_per_efc": (
                Battery_profile["cycle_degradation_per_efc"]
            ),
            "calendar_degradation_per_day": (
                Battery_profile["calendar_degradation_per_day"]
            ),
            "reference_temperature": Battery_profile["reference_temperature"],
            "calendar_activation_energy": (
                Battery_profile["calendar_activation_energy"]
            ),
            "cycle_activation_energy": (
                Battery_profile["cycle_activation_energy"]
            ),

            # Missing empirical ageing coefficients are neutral by default.
            "soc_ageing_coefficient": Battery_profile.get(
                "soc_ageing_coefficient", 0.0
            ),
            "dod_ageing_coefficient": Battery_profile.get(
                "dod_ageing_coefficient", 0.0
            ),
            "c_rate_ageing_coefficient": Battery_profile.get(
                "c_rate_ageing_coefficient", 0.0
            )
        }

    Config["battery_configurations"] = Battery_configurations

    return Config