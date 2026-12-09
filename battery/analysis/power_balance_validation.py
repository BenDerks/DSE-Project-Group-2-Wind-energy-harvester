import pandas as pd


def validate_power_balance(
    Output_file,
    Chunk_size=500_000,
    Tolerance=1e-8
):

    Maximum_error = 0.0
    Mean_absolute_error_sum = 0.0
    Number_of_steps = 0
    Number_of_violations = 0

    for Data_chunk in pd.read_csv(
        Output_file,
        chunksize=Chunk_size
    ):

        Balance_error = (
            Data_chunk["Generation"]
            + Data_chunk["Battery_discharge_power"]
            - Data_chunk["Delivered"]
            - Data_chunk["Battery_charge_power"]
            - Data_chunk["Excess"]
        )

        Absolute_error = Balance_error.abs()

        Maximum_error = max(
            Maximum_error,
            Absolute_error.max()
        )

        Mean_absolute_error_sum += Absolute_error.sum()

        Number_of_steps += len(Data_chunk)

        Number_of_violations += (
            Absolute_error > Tolerance
        ).sum()

    Mean_absolute_error = (
        Mean_absolute_error_sum / Number_of_steps
        if Number_of_steps > 0
        else 0.0
    )

    Validation_passed = (
        Number_of_violations == 0
    )

    return {
        "Maximum_error": Maximum_error,
        "Mean_absolute_error": Mean_absolute_error,
        "Number_of_steps": Number_of_steps,
        "Number_of_violations": Number_of_violations,
        "Validation_passed": Validation_passed
    }