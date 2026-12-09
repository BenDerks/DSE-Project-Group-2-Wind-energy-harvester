def calculate_simulation_steps(Config):

    Simulation = Config["simulation"]

    Simulation_duration_seconds = (
        Simulation["duration_days"] * 24 * 3600
    )

    Simulation_steps = int(
        Simulation_duration_seconds / Simulation["time_step"]
    )

    return Simulation_steps