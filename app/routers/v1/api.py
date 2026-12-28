"""Routes versionnées /api/v1 adossées à MySQL via SQLAlchemy."""
import csv
import io
import time
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pandas as pd
import yaml
from fastapi import APIRouter, Depends, Header, HTTPException, Query
from fastapi.responses import StreamingResponse
from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db.models import AuditEvent, DatasetVersion, DriftFeatureMetric, DriftRun, ModelVersion, Prediction
from app.db.session import get_db
from app.schemas import CreditRequest
from app.services.drift import compute_drift
from app.services.model_store import store
from app.services.scoring import decide

router = APIRouter(prefix="/api/v1")


# ── Santé / tableau de bord ─────────────────────────────────────────────────
@router.get("/health", tags=["System"])
def health(db: Session = Depends(get_db)):
    total = db.scalar(select(func.count(Prediction.id))) or 0
    avg_latency = db.scalar(select(func.avg(Prediction.latency_ms)))
    prod = db.scalar(select(ModelVersion).where(ModelVersion.status == "Production"))
    up = int(time.time() - store.started_at)
    return {
        "status": "healthy" if store.ready else "degraded",
        "model_loaded": store.ready,
        "version": get_settings().app_version,
        "model": prod.name if prod else store.name,
        "latency_ms": round(float(avg_latency), 1) if avg_latency is not None else None,
        "roc_auc": prod.roc_auc if prod else None,
        "total_predictions": total,
        "uptime": f"{up // 86400}j {(up % 86400) // 3600:02d}h",
    }


@router.get("/predictions/volume", tags=["Prediction"])
def predictions_volume(days: int = Query(14, ge=1, le=90), db: Session = Depends(get_db)):
    since = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=days)
    day = func.date(Prediction.created_at)
    rows = db.execute(
        select(day, Prediction.decision, func.count()).where(Prediction.created_at >= since).group_by(day, Prediction.decision)
    ).all()
    out: dict[str, dict] = {}
    for d, decision, n in rows:
        key = str(d)
        out.setdefault(key, {"date": key, "approved": 0, "rejected": 0})
        out[key]["approved" if decision == "APPROVED" else "rejected"] += n
    return sorted(out.values(), key=lambda r: r["date"])


# ── Prédiction persistée ────────────────────────────────────────────────────
@router.post("/predict", tags=["Prediction"])
def predict(
    request: CreditRequest,
    db: Session = Depends(get_db),
    idempotency_key: str | None = Header(None, alias="Idempotency-Key", max_length=64),
):
    if idempotency_key:
        existing = db.scalar(select(Prediction).where(Prediction.idempotency_key == idempotency_key))
        if existing:
            return _prediction_out(existing)
    if not store.ready:
        raise HTTPException(503, "Le modèle n'est pas chargé. Lancez d'abord l'entraînement : python src/train.py")
    features = request.model_dump(by_alias=True)
    start = time.perf_counter()
    result = decide(store.predict_proba(features), float(request.AMOUNT))
    shap = store.shap_values(features)
    latency = (time.perf_counter() - start) * 1000
    prod = db.scalar(select(ModelVersion).where(ModelVersion.status == "Production"))
    row = Prediction(
        idempotency_key=idempotency_key,
        model_version_id=prod.id if prod else None,
        model_name=prod.name if prod else (store.name or "inconnu"),
        features=features,
        amount=Decimal(str(request.AMOUNT)),
        default_probability=result["default_probability"],
        decision=result["decision"],
        risk_level=result["risk_level"],
        expected_profit=Decimal(str(result["expected_profit"])),
        expected_loss=Decimal(str(result["expected_loss"])),
        shap_values=shap,
        latency_ms=round(latency, 2),
    )
    db.add(row)
    db.flush()
    return _prediction_out(row)


def _prediction_out(p: Prediction) -> dict:
    profit, loss = float(p.expected_profit), float(p.expected_loss)
    return {
        "id": p.id,
        "default_probability": p.default_probability,
        "decision": p.decision,
        "risk_level": p.risk_level,
        "expected_profit": profit,
        "expected_loss": loss,
        "expected_value": round(profit - loss, 2),
        "shap_values": p.shap_values,
        "model": p.model_name,
        "latency_ms": p.latency_ms,
    }


# ── Registre de modèles ─────────────────────────────────────────────────────
@router.get("/models", tags=["Model"])
def list_models(db: Session = Depends(get_db)):
    rows = db.scalars(select(ModelVersion).order_by(ModelVersion.created_at.desc())).all()
    return [
        {
            "id": m.id, "version": m.name, "algo": m.algorithm, "rocAuc": m.roc_auc, "f1": m.f1,
            "cost": float(m.business_cost) if m.business_cost is not None else None,
            "date": m.created_at.date().isoformat(), "status": m.status,
        }
        for m in rows
    ]


@router.get("/models/{model_id}/roc", tags=["Model"])
def model_roc(model_id: int, db: Session = Depends(get_db)):
    m = db.get(ModelVersion, model_id)
    if not m:
        raise HTTPException(404, "Modèle introuvable")
    if not m.roc_points:
        raise HTTPException(404, "Courbe ROC non disponible pour ce modèle")
    return m.roc_points


@router.post("/models/{model_id}/promote", tags=["Model"])
def promote(model_id: int, db: Session = Depends(get_db), x_actor: str | None = Header(None, alias="X-Actor")):
    if not x_actor:
        raise HTTPException(401, "Acteur non identifié")
    m = db.get(ModelVersion, model_id, with_for_update=True)
    if not m:
        raise HTTPException(404, "Modèle introuvable")
    if m.status == "Production":
        raise HTTPException(409, "Ce modèle est déjà en production")
    db.execute(update(ModelVersion).where(ModelVersion.status == "Production").values(status="Archivé"))
    m.status = "Production"
    db.add(AuditEvent(actor=x_actor, action="promote_model", target=m.name, details={"model_id": m.id}))
    return {"id": m.id, "version": m.name, "status": m.status}


# ── Datasets (allowlist côté serveur) ───────────────────────────────────────
def _dataset(db: Session, dataset_id: int) -> tuple[DatasetVersion, pd.DataFrame]:
    d = db.get(DatasetVersion, dataset_id)
    if not d:
        raise HTTPException(404, "Dataset introuvable")
    try:
        return d, pd.read_csv(d.path)
    except FileNotFoundError:
        raise HTTPException(404, "Fichier du dataset absent sur le serveur")


@router.get("/datasets", tags=["Datasets"])
def list_datasets(db: Session = Depends(get_db)):
    rows = db.scalars(select(DatasetVersion).order_by(DatasetVersion.id)).all()
    return [{"id": d.id, "code": d.code, "label": d.label, "role": d.role, "row_count": d.row_count} for d in rows]


@router.get("/datasets/{dataset_id}/rows", tags=["Datasets"])
def dataset_rows(
    dataset_id: int,
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=200),
    min_age: int | None = Query(None, ge=18),
    max_age: int | None = Query(None, le=100),
    db: Session = Depends(get_db),
):
    _, df = _dataset(db, dataset_id)
    df = df.reset_index(names="row_id")
    if min_age is not None and "AGE" in df:
        df = df[df["AGE"] >= min_age]
    if max_age is not None and "AGE" in df:
        df = df[df["AGE"] <= max_age]
    total = len(df)
    chunk = df.iloc[(page - 1) * page_size : page * page_size]
    return {"total": total, "page": page, "page_size": page_size, "rows": chunk.to_dict(orient="records")}


@router.get("/datasets/{dataset_id}/export", tags=["Datasets"])
def dataset_export(dataset_id: int, db: Session = Depends(get_db)):
    d, df = _dataset(db, dataset_id)
    buf = io.StringIO()
    df.to_csv(buf, index=False, quoting=csv.QUOTE_MINIMAL)
    return StreamingResponse(
        iter([buf.getvalue()]), media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{d.code}.csv"'},
    )


# ── Dérive (PSI réel) ───────────────────────────────────────────────────────
@router.post("/drift-runs", tags=["Monitoring"], status_code=201)
def create_drift_run(reference_id: int, production_id: int, db: Session = Depends(get_db)):
    _, ref = _dataset(db, reference_id)
    _, prod = _dataset(db, production_id)
    with open(get_settings().params_path, encoding="utf-8") as f:
        mon = yaml.safe_load(f)["monitoring"]
    res = compute_drift(ref, prod, float(mon["drift_threshold_psi"]), float(mon["drift_feature_ratio"]))
    run = DriftRun(
        reference_id=reference_id, production_id=production_id, psi_score=round(res["psi_score"], 4),
        drift_detected=res["drift_detected"], drifted_count=len(res["drifted"]), total_features=res["total"],
        features=[DriftFeatureMetric(feature=k, psi=round(v, 4), drifted=k in res["drifted"]) for k, v in res["per_feature"].items()],
    )
    db.add(run)
    db.flush()
    return _drift_out(run)


@router.get("/drift-runs/{run_id}", tags=["Monitoring"])
def get_drift_run(run_id: int, db: Session = Depends(get_db)):
    run = db.get(DriftRun, run_id)
    if not run:
        raise HTTPException(404, "Analyse introuvable")
    return _drift_out(run)


def _drift_out(run: DriftRun) -> dict:
    return {
        "id": run.id,
        "drift_detected": run.drift_detected,
        "psi_score": run.psi_score,
        "drifted_features": [f.feature for f in run.features if f.drifted],
        "total_features": run.total_features,
        "feature_psi": sorted(({"feature": f.feature, "psi": f.psi} for f in run.features), key=lambda x: -x["psi"]),
        "generated_at": run.created_at.isoformat() + "Z",
    }
