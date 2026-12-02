def check_hawt_feasibility(Design):
    Reasons = []

    if Design["Ground_clearance"] < 5:
        Reasons.append("GEO-HAWT-01: Insufficient ground clearance")

    return Reasons


def check_feasibility(Design):
    Reasons = check_hawt_feasibility(Design)
    Status = "FAIL" if Reasons else "PASS"
    return Status, Reasons