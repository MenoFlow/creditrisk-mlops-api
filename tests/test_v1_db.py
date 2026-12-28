"""Tests des règles métier, du PSI et des routes /api/v1 avec SQLAlchemy.

Par défaut sur SQLite en mémoire ; définir TEST_DATABASE_URL pour cibler un vrai MySQL 8.
"""
import os

import numpy as np
import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.db.base import Base
from app.db.models import DatasetVersion, ModelVersion
from app.db.session import get_db
from app.routers.v1.api import router
from app.services import model_store
from app.services.drift import compute_drift, psi
from app.services.scoring import decide

PAYLOAD = {
    "CHK_ACCT": 1, "DURATION": 12, "HISTORY": 2, "NEW_CAR": 1, "AMOUNT": 3000.0, "SAV_ACCT": 2,
    "EMPLOYMENT": 3, "INSTALL_RATE": 2, "MALE_SINGLE": 1, "PRESENT_RESIDENT": 2, "AGE": 35,
    "NUM_CREDITS": 1, "JOB": 2, "NUM_DEPENDENTS": 1, "RADIO/TV": 0, "CO-APPLICANT": 0,
}


# ── Règles métier ───────────────────────────────────────────────────────────
def test_low_risk_below_035_is_approved():
    r = decide(0.3499, 1000)
    assert (r["risk_level"], r["decision"]) == ("LOW", "APPROVED")


def test_035_is_medium_rejected():
    assert (decide(0.35, 1000)["risk_level"], decide(0.35, 1000)["decision"]) == ("MEDIUM", "REJECTED")


def test_065_is_high_rejected():
    assert decide(0.65, 1000)["risk_level"] == "HIGH"


def test_threshold_applied_before_rounding():
    # 0.34996 s'arrondit à 0.35 mais reste LOW
    assert decide(0.34996, 1000)["risk_level"] == "LOW"


def test_profit_and_loss_formula():
    r = decide(0.2, 10000)
    assert r["expected_profit"] == 400.0  # (1-0.2)*10000*0.05
    assert r["expected_loss"] == 2000.0  # 0.2*10000
    assert r["expected_value"] == -1600.0


def test_probability_out_of_range_rejected():
    with pytest.raises(ValueError):
        decide(1.2, 100)


# ── PSI ─────────────────────────────────────────────────────────────────────
def test_psi_identical_is_zero():
    s = pd.Series(np.arange(1000))
    assert psi(s, s) == pytest.approx(0.0, abs=1e-9)


def test_psi_shift_detected():
    rng = np.random.default_rng(0)
    ref, prod = pd.Series(rng.normal(0, 1, 2000)), pd.Series(rng.normal(1.5, 1, 2000))
    assert psi(ref, prod) > 0.25


def test_psi_is_not_ratio_of_drifted_columns():
    rng = np.random.default_rng(1)
    ref = pd.DataFrame({"a": rng.normal(0, 1, 1000), "b": rng.normal(0, 1, 1000)})
    prod = pd.DataFrame({"a": rng.normal(3, 1, 1000), "b": rng.normal(0, 1, 1000)})
    res = compute_drift(ref, prod, 0.25, 0.2)
    assert res["drifted"] == ["a"]
    assert res["psi_score"] != 0.5


# ── API v1 + base ───────────────────────────────────────────────────────────
class FakeStore:
    ready, name, started_at = True, "FakeXGB", 0.0

    def predict_proba(self, f):
        return 0.2

    def shap_values(self, f):
        return None


@pytest.fixture
def client(tmp_path, monkeypatch):
    url = os.environ.get("TEST_DATABASE_URL", "sqlite://")
    kw = {"poolclass": StaticPool, "connect_args": {"check_same_thread": False}} if url == "sqlite://" else {}
    engine = create_engine(url, **kw)
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine, expire_on_commit=False)

    rng = np.random.default_rng(2)
    ref, prod = tmp_path / "ref.csv", tmp_path / "prod.csv"
    pd.DataFrame({"AGE": rng.integers(20, 70, 300), "AMOUNT": rng.normal(3000, 500, 300)}).to_csv(ref, index=False)
    pd.DataFrame({"AGE": rng.integers(20, 70, 300), "AMOUNT": rng.normal(9000, 500, 300)}).to_csv(prod, index=False)
    with Session() as s:
        s.add_all([
            DatasetVersion(code="baseline", label="Réf", path=str(ref), role="reference", row_count=300),
            DatasetVersion(code="production", label="Prod", path=str(prod), role="production", row_count=300),
            ModelVersion(name="m1", algorithm="XGBoost", artifact_path="x", status="Production"),
            ModelVersion(name="m2", algorithm="XGBoost", artifact_path="y", status="Staging"),
        ])
        s.commit()

    def _db():
        db = Session()
        try:
            yield db
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    monkeypatch.setattr("app.routers.v1.api.store", FakeStore())
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_db] = _db
    yield TestClient(app)
    Base.metadata.drop_all(engine)


def test_predict_is_persisted_and_counted(client):
    r = client.post("/api/v1/predict", json=PAYLOAD)
    assert r.status_code == 200
    body = r.json()
    assert body["id"] and body["decision"] == "APPROVED" and body["expected_profit"] == 120.0
    assert client.get("/api/v1/health").json()["total_predictions"] == 1


def test_predict_idempotency(client):
    h = {"Idempotency-Key": "abc"}
    a = client.post("/api/v1/predict", json=PAYLOAD, headers=h).json()
    b = client.post("/api/v1/predict", json=PAYLOAD, headers=h).json()
    assert a["id"] == b["id"]
    assert client.get("/api/v1/health").json()["total_predictions"] == 1


def test_predict_invalid_is_422(client):
    assert client.post("/api/v1/predict", json={**PAYLOAD, "AGE": 10}).status_code == 422


def test_predict_without_model_is_503(client, monkeypatch):
    class NotReady(FakeStore):
        ready = False

    monkeypatch.setattr("app.routers.v1.api.store", NotReady())
    assert client.post("/api/v1/predict", json=PAYLOAD).status_code == 503


def test_promote_requires_actor_and_keeps_single_production(client):
    assert client.post("/api/v1/models/2/promote").status_code == 401
    assert client.post("/api/v1/models/2/promote", headers={"X-Actor": "ops"}).status_code == 200
    statuses = {m["version"]: m["status"] for m in client.get("/api/v1/models").json()}
    assert statuses == {"m1": "Archivé", "m2": "Production"}
    assert client.post("/api/v1/models/2/promote", headers={"X-Actor": "ops"}).status_code == 409


def test_dataset_pagination_and_filter(client):
    r = client.get("/api/v1/datasets/1/rows", params={"page": 2, "page_size": 50}).json()
    assert r["total"] == 300 and len(r["rows"]) == 50
    f = client.get("/api/v1/datasets/1/rows", params={"min_age": 60}).json()
    assert all(row["AGE"] >= 60 for row in f["rows"])


def test_dataset_export_csv(client):
    r = client.get("/api/v1/datasets/1/export")
    assert r.headers["content-type"].startswith("text/csv") and r.text.startswith("AGE,AMOUNT")


def test_drift_run_persists_real_psi(client):
    r = client.post("/api/v1/drift-runs", params={"reference_id": 1, "production_id": 2})
    assert r.status_code == 201
    body = r.json()
    assert "AMOUNT" in body["drifted_features"] and "AGE" not in body["drifted_features"]
    assert client.get(f"/api/v1/drift-runs/{body['id']}").json()["psi_score"] == body["psi_score"]
