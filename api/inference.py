"""Prediction post-processing, kept web-free so I can unit-test it directly."""


def risk_tier(prob: float) -> str:
    # Three bands so the workflow can escalate its response by urgency.
    if prob >= 0.65:
        return "high"
    if prob >= 0.30:
        return "medium"
    return "low"


def top_factors(customer: dict, drivers: list) -> list:
    # Surface the customer's values on the model's strongest drivers so the
    # downstream agent has concrete facts to reason about.
    return [{"feature": d, "value": customer[d]} for d in drivers if d in customer]
