"""
src/train.py
-------------
PHASE 2 : Entraînement du modèle de Credit Risk Scoring avec MLflow Tracking.
- Chargement des données préparées
- Séparation Train/Test (stratifiée)
- Entraînement XGBoost avec Cost-Sensitive Learning
- Logging complet dans MLflow (paramètres, métriques, artefacts)
- Export du modèle (model.pkl) et du scaler (scaler.pkl)
"""
import os
import json
import yaml
import logging
import joblib
import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score, f1_score, precision_score, recall_score,
    average_precision_score, classification_report
)
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

# ── Configuration du logger ─────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def load_params(path: str = "params.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def compute_cost_score(y_true: np.ndarray, y_pred: np.ndarray, params: dict) -> float:
    """
    Calcul du Custom Cost Score en fonction de la matrice de coûts métier.
    - Faux Positif (client solvable refusé) => manque à gagner (C_FP)
    - Faux Négatif (client défaillant accepté) => perte du capital (C_FN)
    """
    c_fp = params["cost"]["false_positive_cost"]
    c_fn = params["cost"]["false_negative_cost"]
    fp = np.sum((y_pred == 0) & (y_true == 1))
    fn = np.sum((y_pred == 1) & (y_true == 0))
    total_cost = (fp * c_fp) + (fn * c_fn)
    return float(total_cost)


def get_model(params: dict):
    """Retourne le modèle choisi selon params.yaml."""
    model_name = params["train"].get("model", "xgboost")
    n_est = params["train"]["n_estimators"]
    max_d = params["train"]["max_depth"]
    lr = params["train"]["learning_rate"]
    spw = params["train"]["scale_pos_weight"]

    if model_name == "xgboost":
        return XGBClassifier(
            n_estimators=n_est,
            max_depth=max_d,
            learning_rate=lr,
            scale_pos_weight=spw,
            eval_metric="logloss",
            use_label_encoder=False,
            random_state=42,
            n_jobs=-1,
        ), model_name
    elif model_name == "random_forest":
        return RandomForestClassifier(
            n_estimators=n_est,
            max_depth=max_d,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ), model_name
    else:
        return LogisticRegression(
            class_weight="balanced",
            max_iter=500,
            random_state=42,
        ), model_name


def main():
    params = load_params()
    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    # ── 1. Chargement des données préparées ───────────────────────────────
    data_path = params["prepare"]["processed_path"]
    logger.info(f"Chargement des données depuis : {data_path}")
    df = pd.read_csv(data_path)

    TARGET = "RESPONSE"
    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    # ── 2. Séparation Train / Test (stratifiée) ──────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=params["prepare"]["test_size"],
        random_state=params["prepare"]["random_state"],
        stratify=y,
    )
    logger.info(f"Train : {X_train.shape}, Test : {X_test.shape}")

    # ── 3. Normalisation ─────────────────────────────────────────────────
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)
    joblib.dump(scaler, "models/scaler.pkl")
    logger.info("Scaler sauvegardé dans models/scaler.pkl")

    # ── 4. Configuration MLflow ──────────────────────────────────────────
    mlflow.set_tracking_uri(params["mlflow"]["tracking_uri"])
    mlflow.set_experiment(params["mlflow"]["experiment_name"])

    model, model_name = get_model(params)
    logger.info(f"Modèle sélectionné : {model_name}")

    with mlflow.start_run(run_name=f"{model_name}-run") as run:
        # ── Log des paramètres ──────────────────────────────────────────
        mlflow.log_params({
            "model": model_name,
            "n_estimators": params["train"]["n_estimators"],
            "max_depth": params["train"]["max_depth"],
            "learning_rate": params["train"]["learning_rate"],
            "scale_pos_weight": params["train"]["scale_pos_weight"],
            "test_size": params["prepare"]["test_size"],
        })

        # ── Entraînement ─────────────────────────────────────────────────
        logger.info("Entraînement du modèle...")
        model.fit(X_train_sc, y_train)

        # ── Prédictions ──────────────────────────────────────────────────
        y_pred = model.predict(X_test_sc)
        y_proba = model.predict_proba(X_test_sc)[:, 1]

        # ── Métriques ────────────────────────────────────────────────────
        roc_auc = roc_auc_score(y_test, y_proba)
        pr_auc = average_precision_score(y_test, y_proba)
        f1 = f1_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        cost_score = compute_cost_score(y_test.values, y_pred, params)

        logger.info(f"ROC-AUC   : {roc_auc:.4f}")
        logger.info(f"PR-AUC    : {pr_auc:.4f}")
        logger.info(f"F1-Score  : {f1:.4f}")
        logger.info(f"Precision : {precision:.4f}")
        logger.info(f"Recall    : {recall:.4f}")
        logger.info(f"Cost Score: {cost_score:.2f} (inférieur = mieux)")

        # ── Log des métriques MLflow ──────────────────────────────────────
        mlflow.log_metrics({
            "roc_auc": roc_auc,
            "pr_auc": pr_auc,
            "f1_score": f1,
            "precision": precision,
            "recall": recall,
            "cost_score": cost_score,
        })

        # ── Sauvegarde JSON des métriques (pour DVC metrics) ──────────────
        metrics = {
            "roc_auc": roc_auc,
            "pr_auc": pr_auc,
            "f1_score": f1,
            "precision": precision,
            "recall": recall,
            "cost_score": cost_score,
        }
        with open("reports/metrics.json", "w") as f:
            json.dump(metrics, f, indent=2)

        # ── Cross-Validation ──────────────────────────────────────────────
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_scores = cross_val_score(model, X_train_sc, y_train, cv=cv, scoring="roc_auc")
        mlflow.log_metric("cv_roc_auc_mean", cv_scores.mean())
        mlflow.log_metric("cv_roc_auc_std", cv_scores.std())
        logger.info(f"CV ROC-AUC : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

        # ── Sauvegarde du modèle ──────────────────────────────────────────
        joblib.dump(model, "models/model.pkl")
        mlflow.log_artifact("models/model.pkl")
        mlflow.log_artifact("models/scaler.pkl")
        mlflow.log_artifact("reports/metrics.json")

        logger.info(f"✅ Run MLflow ID : {run.info.run_id}")
        logger.info("✅ Entraînement terminé. Modèle sauvegardé dans models/model.pkl")

        # ── Rapport texte ─────────────────────────────────────────────────
        report = classification_report(y_test, y_pred, target_names=["Défaut", "Solvable"])
        logger.info(f"\n{report}")


if __name__ == "__main__":
    main()
