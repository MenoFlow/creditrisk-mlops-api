"""Règles métier de décision (seuils appliqués avant arrondi)."""
THRESHOLD_HIGH = 0.65
THRESHOLD_MEDIUM = 0.35
PROFIT_RATE = 0.05


def decide(p: float, amount: float) -> dict:
    if not 0.0 <= p <= 1.0:
        raise ValueError("probabilité hors de [0, 1]")
    if p >= THRESHOLD_HIGH:
        risk, decision = "HIGH", "REJECTED"
    elif p >= THRESHOLD_MEDIUM:
        risk, decision = "MEDIUM", "REJECTED"
    else:
        risk, decision = "LOW", "APPROVED"
    profit = (1 - p) * amount * PROFIT_RATE
    loss = p * amount
    return {
        "default_probability": round(p, 4),
        "decision": decision,
        "risk_level": risk,
        "expected_profit": round(profit, 2),
        "expected_loss": round(loss, 2),
        "expected_value": round(profit - loss, 2),
    }
