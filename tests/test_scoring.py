
"""Tests unitaires indépendants des règles de scoring crédit."""

import pytest

from app.services.scoring import decide


# --------------------------------------------------
# 1. Vérification des seuils de décision
# --------------------------------------------------

@pytest.mark.parametrize(
    "probability, expected_risk, expected_decision",
    [
        (0.0, "LOW", "APPROVED"),
        (0.20, "LOW", "APPROVED"),
        (0.3499, "LOW", "APPROVED"),
        (0.35, "MEDIUM", "REJECTED"),
        (0.50, "MEDIUM", "REJECTED"),
        (0.6499, "MEDIUM", "REJECTED"),
        (0.65, "HIGH", "REJECTED"),
        (0.80, "HIGH", "REJECTED"),
        (1.0, "HIGH", "REJECTED"),
    ],
)
def test_scoring_thresholds(probability, expected_risk, expected_decision):
    result = decide(probability, 10000)

    assert result["risk_level"] == expected_risk
    assert result["decision"] == expected_decision


# --------------------------------------------------
# 2. Vérification de la décision avant arrondi
# --------------------------------------------------

@pytest.mark.parametrize(
    "probability, expected_probability, expected_risk, expected_decision",
    [
        (0.34996, 0.35, "LOW", "APPROVED"),
        (0.64996, 0.65, "MEDIUM", "REJECTED"),
    ],
)
def test_decision_uses_probability_before_rounding(
    probability,
    expected_probability,
    expected_risk,
    expected_decision,
):
    result = decide(probability, 10000)

    assert result["default_probability"] == expected_probability
    assert result["risk_level"] == expected_risk
    assert result["decision"] == expected_decision


# --------------------------------------------------
# 3. Vérification des probabilités invalides
# --------------------------------------------------

@pytest.mark.parametrize(
    "probability",
    [
        -0.01,
        -1.0,
        1.01,
        1.5,
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_invalid_probabilities_raise_value_error(probability):
    with pytest.raises(ValueError):
        decide(probability, 10000)


# --------------------------------------------------
# 4. Vérification des cas limites p = 0 et p = 1
# --------------------------------------------------

@pytest.mark.parametrize(
    "probability, expected_profit, expected_loss, expected_value",
    [
        (0.0, 500.0, 0.0, 500.0),
        (1.0, 0.0, 10000.0, -10000.0),
    ],
)
def test_probability_boundary_values(
    probability,
    expected_profit,
    expected_loss,
    expected_value,
):
    result = decide(probability, 10000)

    assert result["expected_profit"] == expected_profit
    assert result["expected_loss"] == expected_loss
    assert result["expected_value"] == expected_value


# --------------------------------------------------
# 5. Vérification des formules financières
# --------------------------------------------------

def test_expected_financial_values():
    result = decide(0.2, 10000)

    assert result["expected_profit"] == 400.0
    assert result["expected_loss"] == 2000.0
    assert result["expected_value"] == -1600.0


# --------------------------------------------------
# 6. Vérification de l'arrondi à deux décimales
# --------------------------------------------------

def test_financial_values_are_rounded_to_two_decimals():
    result = decide(0.3333, 1234.56)

    assert result["expected_profit"] == round(
        (1 - 0.3333) * 1234.56 * 0.05, 2
    )
    assert result["expected_loss"] == round(
        0.3333 * 1234.56, 2
    )
    assert result["expected_value"] == round(
        ((1 - 0.3333) * 1234.56 * 0.05)
        - (0.3333 * 1234.56),
        2,
    )


# --------------------------------------------------
# 7. Vérification de la présence des champs
# --------------------------------------------------

def test_scoring_result_contains_all_required_fields():
    result = decide(0.2, 10000)

    expected_fields = {
        "default_probability",
        "decision",
        "risk_level",
        "expected_profit",
        "expected_loss",
        "expected_value",
    }

    assert expected_fields.issubset(result.keys())
