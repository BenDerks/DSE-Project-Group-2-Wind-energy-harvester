def calculate_performance_metrics(Results, Time_step):

    Time_step_hours = Time_step / 3600

    # Energy calculations
    Total_generation = Results["Generation"].sum() * Time_step_hours
    Total_load = Results["Load"].sum() * Time_step_hours
    Total_delivered = Results["Delivered"].sum() * Time_step_hours
    Total_unmet_energy = Results["Unmet_load"].sum() * Time_step_hours
    Total_excess_energy = Results["Excess"].sum() * Time_step_hours

    # Reliability
    Unmet_time_steps = (Results["Unmet_load"] > 0).sum()
    Total_time_steps = len(Results)

    Fraction_unmet_time = Unmet_time_steps / Total_time_steps

    System_availability = 1 - Fraction_unmet_time

    return {
        "Total_generation": Total_generation,
        "Total_load": Total_load,
        "Total_delivered": Total_delivered,
        "Total_unmet_energy": Total_unmet_energy,
        "Total_excess_energy": Total_excess_energy,
        "Unmet_time_steps": Unmet_time_steps,
        "Fraction_unmet_time": Fraction_unmet_time,
        "System_availability": System_availability
    }

def validate_power_balance(Results):

    Balance_error = []

    for _, Row in Results.iterrows():

        if Row["Generation"] >= Row["Load"]:

            Balance = (
                Row["Generation"]
                - Row["Delivered"]
                - Row["Battery_charge_power"]
                - Row["Excess"]
            )

        else:

            Balance = (
                Row["Generation"]
                + Row["Battery_discharge_power"]
                - Row["Delivered"]
            )

        Balance_error.append(Balance)

    Maximum_balance_error = max(abs(Error) for Error in Balance_error)

    return Maximum_balance_error