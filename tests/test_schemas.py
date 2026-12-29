import pytest
from pydantic import ValidationError
from app.schemas import CreditRequest


def test_minimal_payload():
    """Vérifier qu'un payload minimal accepte les valeurs par défaut."""
    payload = {
        "CHK_ACCT": 1,
        "DURATION": 12,
        "HISTORY": 2,
        "AMOUNT": 1000.0,
        "SAV_ACCT": 0,
        "EMPLOYMENT": 0,
        "INSTALL_RATE": 1,
        "PRESENT_RESIDENT": 1,
        "AGE": 25,
        "NUM_CREDITS": 1,
        "JOB": 0,
        "NUM_DEPENDENTS": 1,
    }
    obj = CreditRequest(**payload)
    assert obj.NEW_CAR == 0
    assert obj.RADIO_TV == 0


def test_alias_population():
    """Vérifier que les alias fonctionnent avec populate_by_name."""
    # Test avec les noms Python
    payload_python = {"RADIO_TV": 1, "CO_APPLICANT": 1}
    # On complète avec les champs requis
    base = {
        "CHK_ACCT": 1, "DURATION": 12, "HISTORY": 2, "AMOUNT": 1000.0,
        "SAV_ACCT": 0, "EMPLOYMENT": 0, "INSTALL_RATE": 1,
        "PRESENT_RESIDENT": 1, "AGE": 25, "NUM_CREDITS": 1, "JOB": 0, "NUM_DEPENDENTS": 1
    }
    obj = CreditRequest(**{**base, **payload_python})
    assert obj.RADIO_TV == 1
    assert obj.CO_APPLICANT == 1

    # Test avec les noms d'alias
    payload_alias = {"RADIO/TV": 1, "CO-APPLICANT": 1}
    obj_alias = CreditRequest(**{**base, **payload_alias})
    assert obj_alias.RADIO_TV == 1
    assert obj_alias.CO_APPLICANT == 1

@pytest.mark.parametrize("field,value", [
    ("AGE", 18), ("AGE", 100),
    ("DURATION", 1), ("DURATION", 72),
    ("AMOUNT", 0.0),
    ("CHK_ACCT", 0), ("CHK_ACCT", 3),
    ("HISTORY", 0), ("HISTORY", 4),
    ("SAV_ACCT", 0), ("SAV_ACCT", 4),
    ("EMPLOYMENT", 0), ("EMPLOYMENT", 4),
    ("INSTALL_RATE", 1), ("INSTALL_RATE", 4),
    ("PRESENT_RESIDENT", 1), ("PRESENT_RESIDENT", 4),
    ("NUM_CREDITS", 1), ("NUM_CREDITS", 4),
    ("JOB", 0), ("JOB", 3),
    ("NUM_DEPENDENTS", 1), ("NUM_DEPENDENTS", 2),
    ("NEW_CAR", 0), ("NEW_CAR", 1)
])


def test_valid_boundaries(field, value):
    """Tester les bornes valides."""
    base = {
        "CHK_ACCT": 1, "DURATION": 12, "HISTORY": 2, "AMOUNT": 1000.0,
        "SAV_ACCT": 0, "EMPLOYMENT": 0, "INSTALL_RATE": 1,
        "PRESENT_RESIDENT": 1, "AGE": 25, "NUM_CREDITS": 1, "JOB": 0, "NUM_DEPENDENTS": 1
    }
    base[field] = value
    assert CreditRequest(**base)

@pytest.mark.parametrize("field,value", [
    ("AGE", 17), ("AGE", 101),
    ("DURATION", 0), ("DURATION", 73),
    ("AMOUNT", -1.0),
    ("CHK_ACCT", 4),
    ("INSTALL_RATE", 0),
    ("NUM_DEPENDENTS", 3),
    ("NEW_CAR", 2),
    ("RADIO_TV", -1)
])


def test_invalid_boundaries(field, value):
    """Tester les bornes invalides."""
    base = {
        "CHK_ACCT": 1, "DURATION": 12, "HISTORY": 2, "AMOUNT": 1000.0,
        "SAV_ACCT": 0, "EMPLOYMENT": 0, "INSTALL_RATE": 1,
        "PRESENT_RESIDENT": 1, "AGE": 25, "NUM_CREDITS": 1, "JOB": 0, "NUM_DEPENDENTS": 1
    }
    base[field] = value
    with pytest.raises(ValidationError):
        CreditRequest(**base)


def test_missing_required_fields():
    """Vérifier que l'absence de champs requis lève une erreur."""
    base = {
        "CHK_ACCT": 1, "DURATION": 12, "HISTORY": 2, "AMOUNT": 1000.0,
        "SAV_ACCT": 0, "EMPLOYMENT": 0, "INSTALL_RATE": 1,
        "PRESENT_RESIDENT": 1, "AGE": 25, "NUM_CREDITS": 1, "JOB": 0, "NUM_DEPENDENTS": 1
    }
    del base["AGE"]
    with pytest.raises(ValidationError):
        CreditRequest(**base)


def test_model_dump_alias():
    """Vérifier model_dump avec by_alias=True."""
    payload = {
        "CHK_ACCT": 1, "DURATION": 12, "HISTORY": 2, "AMOUNT": 1000.0,
        "SAV_ACCT": 0, "EMPLOYMENT": 0, "INSTALL_RATE": 1,
        "PRESENT_RESIDENT": 1, "AGE": 25, "NUM_CREDITS": 1, "JOB": 0, "NUM_DEPENDENTS": 1,
        "RADIO_TV": 1, "CO_APPLICANT": 1
    }
    obj = CreditRequest(**payload)
    dump = obj.model_dump(by_alias=True)
    assert "RADIO/TV" in dump
    assert "CO-APPLICANT" in dump
    assert dump["RADIO/TV"] == 1
    assert dump["CO-APPLICANT"] == 1
