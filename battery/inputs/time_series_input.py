import pandas as pd
from pathlib import Path


def load_time_series(Config):

    Input = Config["input"]
    Simulation = Config["simulation"]
    Load = Config["load"]

    Project_root = Path(__file__).resolve().parent.parent

    Simulation_duration_seconds = (
        Simulation["duration_days"] * 24 * 3600
    )

    Time_step = Simulation["time_step"]

    if not isinstance(Time_step, int) or Time_step <= 0:
        raise ValueError(
            "Simulation time_step must be a positive integer."
        )

    if Simulation_duration_seconds % Time_step != 0:
        raise ValueError(
            "Simulation duration must be divisible by time_step."
        )

    Chunk_size = 500_000
    Output_chunk_size = 500_000

    Generation_mode = Input.get(
        "generation_mode",
        "legacy"
    ).lower()

    # Select the input datasets and their power columns.
    if Generation_mode == "legacy":
        Sources = [
            (Input["time_series_file"], "power_cycle_mean_W", "legacy")
        ]
    elif Generation_mode == "wind":
        Sources = [
            (Input["wind_time_series_file"], "power_W", "wind")
        ]
    elif Generation_mode == "solar":
        Sources = [
            (Input["solar_time_series_file"], "power_W", "solar")
        ]
    elif Generation_mode == "wind_solar":
        Sources = [
            (Input["wind_time_series_file"], "power_W", "wind"),
            (Input["solar_time_series_file"], "power_W", "solar")
        ]
    else:
        raise ValueError(
            f"Unknown generation mode: {Generation_mode}. "
            "Choose 'legacy', 'wind', 'solar', or 'wind_solar'."
        )

    Expected_number_of_bins = (
        Simulation_duration_seconds // Time_step
    )

    def load_source(File_name, Power_column, Source_name):

        File_path = Project_root / File_name

        if not File_path.is_file():
            raise FileNotFoundError(
                f"{Source_name} dataset not found: {File_path}"
            )

        Pending_data = pd.DataFrame()
        Aggregated_chunks = []

        def aggregate_data(Data):
            return (
                Data.groupby("Time_bin", sort=True)["Generation_power_kW"]
                .mean()
                .reset_index()
            )
        
        # Read the original time-series data in chunks.
        for Chunk in pd.read_csv(
            File_path,
            chunksize=Chunk_size,
            usecols=["time_s", Power_column]
        ):
            if Chunk["time_s"].isna().any():
                raise ValueError(
                    f"Missing time values in {Source_name} dataset."
                )
            Chunk = Chunk[
                Chunk["time_s"] < Simulation_duration_seconds
            ]

            if Chunk.empty:
                break

            Chunk = Chunk.copy()

           

            if Chunk[Power_column].isna().any():
                raise ValueError(
                    f"Missing power values in {Source_name} dataset."
                )

            # Convert generation power from W to kW.
            Chunk["Generation_power_kW"] = Chunk[Power_column] / 1000

            # Assign measurements to simulation intervals.
            Chunk["Time_bin"] = (
                Chunk["time_s"] // Time_step
            ).astype("int64")

            Chunk = Chunk[["Time_bin", "Generation_power_kW"]]

            # Carry an incomplete interval into the next CSV chunk.
            Combined_data = pd.concat(
                [Pending_data, Chunk],
                ignore_index=True
            )

            Last_time_bin = Combined_data["Time_bin"].max()
            Ready_data = Combined_data[
                Combined_data["Time_bin"] < Last_time_bin
            ]
            Pending_data = Combined_data[
                Combined_data["Time_bin"] == Last_time_bin
            ].copy()

            if not Ready_data.empty:
                Aggregated_chunks.append(aggregate_data(Ready_data))

        # Process the final remaining interval.
        if not Pending_data.empty:
            Aggregated_chunks.append(aggregate_data(Pending_data))

        if not Aggregated_chunks:
            raise ValueError(
                f"No usable data found in {Source_name} dataset."
            )

        Aggregated_data = pd.concat(
            Aggregated_chunks,
            ignore_index=True
        )

        Actual_bins = Aggregated_data["Time_bin"].to_numpy()
        Expected_bins = pd.RangeIndex(Expected_number_of_bins).to_numpy()

        if len(Actual_bins) != Expected_number_of_bins:
            Missing_bins = sorted(
                set(Expected_bins) - set(Actual_bins)
            )
            raise ValueError(
                f"{Source_name} dataset does not cover the complete "
                f"simulation period. Expected {Expected_number_of_bins} "
                f"time intervals, but found {len(Actual_bins)}. "
                f"First missing intervals: {Missing_bins[:10]}"
            )

        if not (Actual_bins == Expected_bins).all():
            raise ValueError(
                f"Unexpected or incorrectly ordered time intervals "
                f"in {Source_name} dataset."
            )

        return Aggregated_data["Generation_power_kW"].reset_index(drop=True)

    # Load and aggregate each selected generation source separately.
    Generation_sources = {}

    for File_name, Power_column, Source_name in Sources:
        Generation_sources[Source_name] = load_source(
            File_name,
            Power_column,
            Source_name
        )

    # Calculate total generation while retaining individual sources.
    Total_generation = None
    for Source_generation in Generation_sources.values():
        if Total_generation is None:
            Total_generation = Source_generation.copy()
        else:
            Total_generation = Total_generation + Source_generation

    # Yield the simulation data in manageable chunks.
    for Start_index in range(
        0,
        Expected_number_of_bins,
        Output_chunk_size
    ):
        End_index = min(
            Start_index + Output_chunk_size,
            Expected_number_of_bins
        )

        Aggregated_data = pd.DataFrame({
            "Time_seconds": (
                pd.RangeIndex(Start_index, End_index) * Time_step
            ),
            "Generation_power_kW": (
                Total_generation.iloc[Start_index:End_index].to_numpy()
            ),
            "Load_power_kW": Load["power"]
        })

        if "wind" in Generation_sources:
            Aggregated_data["Wind_power_kW"] = (
                Generation_sources["wind"].iloc[Start_index:End_index].to_numpy()
            )

        if "solar" in Generation_sources:
            Aggregated_data["Solar_power_kW"] = (
                Generation_sources["solar"].iloc[Start_index:End_index].to_numpy()
            )

        if Generation_mode == "wind_solar":
            Aggregated_data["Wind_Solar_power_kW"] = (
                Aggregated_data["Wind_power_kW"]
                + Aggregated_data["Solar_power_kW"]
            )

        yield Aggregated_data
