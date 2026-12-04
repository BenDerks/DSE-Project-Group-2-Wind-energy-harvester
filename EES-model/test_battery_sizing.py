
# from inputs.config_loader import load_config

# from analysis.battery_sizing import (
#     calculate_initial_sizing,
#     check_dynamic_sizing
# )


# # ============================================================
# # LOAD CONFIGURATION
# # ============================================================

# Config = load_config()

# Battery_config = Config["battery_configurations"]["NFPP"]

# Load_power = Config["load"]["power"]
# Autonomy_requirement = 50.0


# # ============================================================
# # INITIAL BATTERY SIZING
# # ============================================================

# Initial_sizing = calculate_initial_sizing(
#     Load_power,
#     Autonomy_requirement,
#     Battery_config,
#     SOH=1.0
# )

# print("\nINITIAL BATTERY SIZING")
# print("=" * 50)

# print(f"Battery technology: LFP")
# print(f"Load power: {Load_power:.2f} kW")
# print(f"Autonomy requirement: {Autonomy_requirement:.2f} hours")
# print(
#     f"Battery volume: "
#     f"{Initial_sizing['Total_battery_volume']:.2f} m3"
# )
# print("-" * 50)

# print(
#     f"Required nominal capacity: "
#     f"{Initial_sizing['Required_capacity']:.2f} kWh"
# )

# print(
#     f"Installed nominal capacity: "
#     f"{Initial_sizing['Installed_capacity']:.2f} kWh"
# )

# print(
#     f"Number of modules: "
#     f"{Initial_sizing['Number_of_modules']}"
# )

# print(
#     f"Available autonomy: "
#     f"{Initial_sizing['Available_autonomy']:.2f} hours"
# )

# print(
#     f"Specific energy: "
#     f"{Initial_sizing['Specific_energy']:.3f} kWh/kg"
# )

# print(
#     f"Battery mass: "
#     f"{Initial_sizing['Total_battery_mass']:.2f} kg"
# )

# print(
#     f"Thermal capacity: "
#     f"{Initial_sizing['Total_thermal_capacity']:.2f} J/K"
# )


# # ============================================================
# # DYNAMIC BATTERY SIZING
# # ============================================================

# Test_SOH = 0.80

# Dynamic_sizing = check_dynamic_sizing(
#     Current_module_count=Initial_sizing["Number_of_modules"],
#     Load_power=Load_power,
#     Autonomy_requirement=Autonomy_requirement,
#     Battery_config=Battery_config,
#     SOH=Test_SOH
# )

# print("\nDYNAMIC BATTERY SIZING")
# print("=" * 50)

# print(f"Battery technology: LFP")
# print(f"Battery SOH: {Test_SOH:.1%}")
# print(f"Autonomy requirement: {Autonomy_requirement:.2f} hours")
# print(
#     f"New total battery volume: "
#     f"{Dynamic_sizing['Total_battery_volume']:.2f} m3"
# )
# print("-" * 50)

# print(
#     f"Current module count: "
#     f"{Dynamic_sizing['Current_module_count']}"
# )

# print(
#     f"Required module count: "
#     f"{Dynamic_sizing['Required_module_count']}"
# )

# print(
#     f"Additional modules: "
#     f"{Dynamic_sizing['Additional_modules']}"
# )

# print(
#     f"New module count: "
#     f"{Dynamic_sizing['New_module_count']}"
# )

# print("-" * 50)

# print(
#     f"Required nominal capacity: "
#     f"{Dynamic_sizing['Required_capacity']:.2f} kWh"
# )

# print(
#     f"Current installed capacity: "
#     f"{Dynamic_sizing['Current_installed_capacity']:.2f} kWh"
# )

# print(
#     f"New installed capacity: "
#     f"{Dynamic_sizing['New_installed_capacity']:.2f} kWh"
# )

# print("-" * 50)

# print(
#     f"Current autonomy: "
#     f"{Dynamic_sizing['Current_autonomy']:.2f} hours"
# )

# print(
#     f"New autonomy: "
#     f"{Dynamic_sizing['New_autonomy']:.2f} hours"
# )

# print(
#     f"Expansion threshold: "
#     f"{Dynamic_sizing['Expansion_threshold']:.2f} hours"
# )

# print(
#     f"Expansion required: "
#     f"{Dynamic_sizing['Expansion_required']}"
# )

# print("-" * 50)

# print(
#     f"Specific energy: "
#     f"{Dynamic_sizing['Specific_energy']:.3f} kWh/kg"
# )

# print(
#     f"New total battery mass: "
#     f"{Dynamic_sizing['Total_battery_mass']:.2f} kg"
# )

# print(
#     f"New thermal capacity: "
#     f"{Dynamic_sizing['Total_thermal_capacity']:.2f} J/K"
# )

# print("\n" + "=" * 50)
# print("BATTERY SIZING TEST COMPLETED")
# print("=" * 50)

