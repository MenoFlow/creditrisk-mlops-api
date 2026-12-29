"""
tests/test_api.py
------------------
Tests d'intégration sur les endpoints FastAPI via httpx.AsyncClient.
"""
import pytest
from httpx import AsyncClient, ASGITransport
from app.main import app


# Payload de test valide (German Credit Dataset features)
VALID_PAYLOAD = {
    "CHK_ACCT": 1,
    "DURATION": 12,
    "HISTORY": 2,
    "NEW_CAR": 1,
    "USED_CAR": 0,
    "FURNITURE": 0,
    "RADIO/TV": 0,
    "EDUCATION": 0,
    "RETRAINING": 0,
    "AMOUNT": 3000.0,
    "SAV_ACCT": 2,
    "EMPLOYMENT": 3,
    "INSTALL_RATE": 2,
    "MALE_DIV": 0,
    "MALE_SINGLE": 1,
    "MALE_MAR_or_WID": 0,
    "CO-APPLICANT": 0,
    "GUARANTOR": 0,
    "PRESENT_RESIDENT": 2,
    "REAL_ESTATE": 0,
    "PROP_UNKN_NONE": 0,
    "AGE": 35,
    "OTHER_INSTALL": 0,
    "RENT": 0,
    "OWN_RES": 1,
    "NUM_CREDITS": 1,
    "JOB": 2,
    "NUM_DEPENDENTS": 1,
    "TELEPHONE": 0,
    "FOREIGN": 0,
}


@pytest.mark.anyio
async def test_health_endpoint():
    """GET /health doit retourner 200 avec un statut valide."""
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert "version" in data
    assert "model_loaded" in data


@pytest.mark.anyio
async def test_predict_endpoint_valid_payload():
    """POST /predict avec un payload valide doit retourner une décision."""
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post("/predict", json=VALID_PAYLOAD)

    # Si le modèle n'est pas chargé => 503 (acceptable en CI)
    assert response.status_code in (200, 503)

    if response.status_code == 200:
        data = response.json()
        assert "default_probability" in data
        assert "decision" in data
        assert "risk_level" in data
        assert data["decision"] in ("APPROVED", "REJECTED")
        assert data["risk_level"] in ("LOW", "MEDIUM", "HIGH")
        assert 0.0 <= data["default_probability"] <= 1.0


@pytest.mark.anyio
async def test_predict_endpoint_invalid_age():
    """POST /predict avec un âge hors plage doit retourner 422 Unprocessable Entity."""
    invalid_payload = {**VALID_PAYLOAD, "AGE": 15}  # Âge < 18
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post("/predict", json=invalid_payload)
    assert response.status_code == 422


@pytest.mark.anyio
async def test_predict_endpoint_missing_field():
    """POST /predict avec un champ obligatoire manquant doit retourner 422."""
    incomplete_payload = VALID_PAYLOAD.copy()
    del incomplete_payload["AMOUNT"]
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post("/predict", json=incomplete_payload)
    assert response.status_code == 422


@pytest.mark.anyio
async def test_metrics_endpoint_when_no_model():
    """GET /metrics sans fichier de métriques doit retourner 404."""
    import os
    metrics_path = "reports/metrics.json"
    # On ne teste que si le fichier n'existe pas
    if not os.path.exists(metrics_path):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            response = await client.get("/metrics")
        assert response.status_code == 404


@pytest.mark.anyio
async def test_drift_report_endpoint_when_no_report():
    """GET /drift-report sans rapport généré doit retourner 404."""
    import os
    report_path = "reports/data_drift_report.html"
    if not os.path.exists(report_path):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            response = await client.get("/drift-report")
        assert response.status_code == 404


@pytest.mark.anyio
async def test_health_endpoint_details():
    """Vérifier le contenu précis de la réponse santé."""
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get("/health")
    data = response.json()
    # On accepte soit OK soit degraded, car le modèle n'est peut-être pas chargé en local
    assert data["status"] in ["OK", "degraded"]
    assert "version" in data


@pytest.mark.anyio
async def test_predict_invalid_data_types():
    """Tester l'envoi de types invalides (ex: texte à la place d'un nombre)."""
    invalid_payload = {**VALID_PAYLOAD, "AGE": "vingt-cinq"}
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/predict", json=invalid_payload)
    assert response.status_code == 422
