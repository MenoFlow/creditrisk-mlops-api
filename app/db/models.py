"""Modèles ORM SQLAlchemy 2 (MySQL 8, utf8mb4, InnoDB, dates en UTC)."""
from datetime import datetime, timezone
from decimal import Decimal

from sqlalchemy import (
    JSON, Boolean, CheckConstraint, DateTime, Float, ForeignKey, Integer, Numeric, String, UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base

MYSQL_ARGS = {"mysql_engine": "InnoDB", "mysql_charset": "utf8mb4"}


def utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


class ModelVersion(Base):
    __tablename__ = "model_versions"
    __table_args__ = (UniqueConstraint("name", name="uq_model_versions_name"), MYSQL_ARGS)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(120))
    algorithm: Mapped[str] = mapped_column(String(60))
    roc_auc: Mapped[float | None] = mapped_column(Float)
    f1: Mapped[float | None] = mapped_column(Float)
    business_cost: Mapped[Decimal | None] = mapped_column(Numeric(14, 2))
    artifact_path: Mapped[str] = mapped_column(String(255))
    status: Mapped[str] = mapped_column(String(20), default="Staging")  # Production | Staging | Archivé
    roc_points: Mapped[list | None] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class Prediction(Base):
    __tablename__ = "predictions"
    __table_args__ = (
        UniqueConstraint("idempotency_key", name="uq_predictions_idem"),
        CheckConstraint("default_probability >= 0 AND default_probability <= 1", name="ck_pred_proba"),
        MYSQL_ARGS,
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    idempotency_key: Mapped[str | None] = mapped_column(String(64))
    model_version_id: Mapped[int | None] = mapped_column(ForeignKey("model_versions.id"))
    model_name: Mapped[str] = mapped_column(String(120))
    contract_version: Mapped[str] = mapped_column(String(20), default="v1")
    features: Mapped[dict] = mapped_column(JSON)
    amount: Mapped[Decimal] = mapped_column(Numeric(14, 2))
    default_probability: Mapped[float] = mapped_column(Float)
    decision: Mapped[str] = mapped_column(String(10))
    risk_level: Mapped[str] = mapped_column(String(10))
    expected_profit: Mapped[Decimal] = mapped_column(Numeric(14, 2))
    expected_loss: Mapped[Decimal] = mapped_column(Numeric(14, 2))
    shap_values: Mapped[dict | None] = mapped_column(JSON)
    latency_ms: Mapped[float] = mapped_column(Float)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, index=True)


class DatasetVersion(Base):
    __tablename__ = "dataset_versions"
    __table_args__ = (UniqueConstraint("code", name="uq_dataset_code"), MYSQL_ARGS)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    code: Mapped[str] = mapped_column(String(60))  # identifiant allowlisté (ex : baseline)
    label: Mapped[str] = mapped_column(String(120))
    path: Mapped[str] = mapped_column(String(255))  # résolu côté serveur uniquement
    role: Mapped[str] = mapped_column(String(20))  # reference | production
    row_count: Mapped[int | None] = mapped_column(Integer)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class DriftRun(Base):
    __tablename__ = "drift_runs"
    __table_args__ = (MYSQL_ARGS,)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    reference_id: Mapped[int] = mapped_column(ForeignKey("dataset_versions.id"))
    production_id: Mapped[int] = mapped_column(ForeignKey("dataset_versions.id"))
    status: Mapped[str] = mapped_column(String(20), default="DONE")
    psi_score: Mapped[float | None] = mapped_column(Float)  # PSI moyen réel
    drift_detected: Mapped[bool] = mapped_column(Boolean, default=False)
    drifted_count: Mapped[int] = mapped_column(Integer, default=0)
    total_features: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)

    features: Mapped[list["DriftFeatureMetric"]] = relationship(back_populates="run", cascade="all, delete-orphan")


class DriftFeatureMetric(Base):
    __tablename__ = "drift_feature_metrics"
    __table_args__ = (MYSQL_ARGS,)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("drift_runs.id", ondelete="CASCADE"), index=True)
    feature: Mapped[str] = mapped_column(String(60))
    psi: Mapped[float] = mapped_column(Float)
    drifted: Mapped[bool] = mapped_column(Boolean)

    run: Mapped[DriftRun] = relationship(back_populates="features")


class AuditEvent(Base):
    __tablename__ = "audit_events"
    __table_args__ = (MYSQL_ARGS,)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    actor: Mapped[str] = mapped_column(String(120))
    action: Mapped[str] = mapped_column(String(60))
    target: Mapped[str] = mapped_column(String(120))
    details: Mapped[dict | None] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
