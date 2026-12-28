"""Schéma initial MLOps + datasets allowlistés

Revision ID: 0001_initial
Revises:
"""
import sqlalchemy as sa
from alembic import op

revision = "0001_initial"
down_revision = None
branch_labels = None
depends_on = None

T = {"mysql_engine": "InnoDB", "mysql_charset": "utf8mb4"}


def upgrade() -> None:
    op.create_table(
        "model_versions",
        sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
        sa.Column("name", sa.String(120), nullable=False),
        sa.Column("algorithm", sa.String(60), nullable=False),
        sa.Column("roc_auc", sa.Float),
        sa.Column("f1", sa.Float),
        sa.Column("business_cost", sa.Numeric(14, 2)),
        sa.Column("artifact_path", sa.String(255), nullable=False),
        sa.Column("status", sa.String(20), nullable=False),
        sa.Column("roc_points", sa.JSON),
        sa.Column("created_at", sa.DateTime, nullable=False),
        sa.UniqueConstraint("name", name="uq_model_versions_name"),
        **T,
    )
    op.create_table(
        "predictions",
        sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
        sa.Column("idempotency_key", sa.String(64)),
        sa.Column("model_version_id", sa.Integer, sa.ForeignKey("model_versions.id")),
        sa.Column("model_name", sa.String(120), nullable=False),
        sa.Column("contract_version", sa.String(20), nullable=False),
        sa.Column("features", sa.JSON, nullable=False),
        sa.Column("amount", sa.Numeric(14, 2), nullable=False),
        sa.Column("default_probability", sa.Float, nullable=False),
        sa.Column("decision", sa.String(10), nullable=False),
        sa.Column("risk_level", sa.String(10), nullable=False),
        sa.Column("expected_profit", sa.Numeric(14, 2), nullable=False),
        sa.Column("expected_loss", sa.Numeric(14, 2), nullable=False),
        sa.Column("shap_values", sa.JSON),
        sa.Column("latency_ms", sa.Float, nullable=False),
        sa.Column("created_at", sa.DateTime, nullable=False),
        sa.UniqueConstraint("idempotency_key", name="uq_predictions_idem"),
        sa.CheckConstraint("default_probability >= 0 AND default_probability <= 1", name="ck_pred_proba"),
        **T,
    )
    op.create_index("ix_predictions_created_at", "predictions", ["created_at"])
    ds = op.create_table(
        "dataset_versions",
        sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
        sa.Column("code", sa.String(60), nullable=False),
        sa.Column("label", sa.String(120), nullable=False),
        sa.Column("path", sa.String(255), nullable=False),
        sa.Column("role", sa.String(20), nullable=False),
        sa.Column("row_count", sa.Integer),
        sa.Column("created_at", sa.DateTime, nullable=False, server_default=sa.func.now()),
        sa.UniqueConstraint("code", name="uq_dataset_code"),
        **T,
    )
    op.create_table(
        "drift_runs",
        sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
        sa.Column("reference_id", sa.Integer, sa.ForeignKey("dataset_versions.id"), nullable=False),
        sa.Column("production_id", sa.Integer, sa.ForeignKey("dataset_versions.id"), nullable=False),
        sa.Column("status", sa.String(20), nullable=False),
        sa.Column("psi_score", sa.Float),
        sa.Column("drift_detected", sa.Boolean, nullable=False),
        sa.Column("drifted_count", sa.Integer, nullable=False),
        sa.Column("total_features", sa.Integer, nullable=False),
        sa.Column("created_at", sa.DateTime, nullable=False),
        **T,
    )
    op.create_table(
        "drift_feature_metrics",
        sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
        sa.Column("run_id", sa.Integer, sa.ForeignKey("drift_runs.id", ondelete="CASCADE"), nullable=False),
        sa.Column("feature", sa.String(60), nullable=False),
        sa.Column("psi", sa.Float, nullable=False),
        sa.Column("drifted", sa.Boolean, nullable=False),
        **T,
    )
    op.create_index("ix_drift_feature_metrics_run_id", "drift_feature_metrics", ["run_id"])
    op.create_table(
        "audit_events",
        sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
        sa.Column("actor", sa.String(120), nullable=False),
        sa.Column("action", sa.String(60), nullable=False),
        sa.Column("target", sa.String(120), nullable=False),
        sa.Column("details", sa.JSON),
        sa.Column("created_at", sa.DateTime, nullable=False),
        **T,
    )
    op.bulk_insert(
        ds,
        [
            {"code": "baseline", "label": "Référence (entraînement)", "path": "data/raw/credit_train.csv", "role": "reference"},
            {"code": "production", "label": "Production (dérive simulée)", "path": "data/raw/credit_drifted.csv", "role": "production"},
        ],
    )


def downgrade() -> None:
    for t in ["audit_events", "drift_feature_metrics", "drift_runs", "dataset_versions", "predictions", "model_versions"]:
        op.drop_table(t)
