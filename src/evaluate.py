"""
src/evaluate.py
----------------
PHASE 2 (suite) : Évaluation approfondie du modèle et génération des rapports visuels.
- Matrice de confusion
- Courbe ROC
- SHAP Values (explicabilité du modèle)
"""
import os
import logging
import yaml
import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Backend sans interface graphique (adapté Docker/CI)
import matplotlib.pyplot as plt  # noqa: E402
import shap  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    confusion_matrix,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def load_params(path: str = "params.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def main():
    params = load_params()
    os.makedirs("reports", exist_ok=True)

    # ── Chargement des données et artefacts ───────────────────────────────
    df = pd.read_csv(params["prepare"]["processed_path"])
    TARGET = "RESPONSE"
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    feature_names = X.columns.tolist()

    _, X_test, _, y_test = train_test_split(
        X, y,
        test_size=params["prepare"]["test_size"],
        random_state=params["prepare"]["random_state"],
        stratify=y,
    )

    model = joblib.load("models/model.pkl")
    scaler = joblib.load("models/scaler.pkl")
    X_test_sc = scaler.transform(X_test)

    y_pred = model.predict(X_test_sc)
    y_proba = model.predict_proba(X_test_sc)[:, 1]

    # ── 1. Matrice de Confusion ───────────────────────────────────────────
    logger.info("Génération de la matrice de confusion...")
    fig, ax = plt.subplots(figsize=(6, 5))
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Défaut (0)", "Solvable (1)"])
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title("Matrice de Confusion — Credit Risk Model", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig("reports/confusion_matrix.png", dpi=150)
    plt.close()
    logger.info("✅ reports/confusion_matrix.png sauvegardé.")

    # ── 2. Courbe ROC ─────────────────────────────────────────────────────
    logger.info("Génération de la courbe ROC...")
    fig, ax = plt.subplots(figsize=(7, 5))
    RocCurveDisplay.from_predictions(y_test, y_proba, ax=ax, name="XGBoost")
    ax.plot([0, 1], [0, 1], "k--", label="Aléatoire (AUC=0.50)")
    ax.set_title("Courbe ROC — Credit Risk Scoring", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig("reports/roc_curve.png", dpi=150)
    plt.close()
    logger.info("✅ reports/roc_curve.png sauvegardé.")

    # ── 3. SHAP Values (Explicabilité M2) ────────────────────────────────
    logger.info("Calcul des SHAP values (explainabilité du modèle)...")
    try:
        X_test_df = pd.DataFrame(X_test_sc, columns=feature_names)

        # TreeExplainer est léger et adapté à XGBoost/RandomForest
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_test_df)

        # Si multi-classe, on prend la classe 1 (Solvable)
        if isinstance(shap_values, list):
            shap_vals = shap_values[1]
        else:
            shap_vals = shap_values

        fig, ax = plt.subplots(figsize=(10, 6))
        shap.summary_plot(
            shap_vals,
            X_test_df,
            plot_type="bar",
            show=False,
            max_display=15,
        )
        plt.title("SHAP Feature Importance — Credit Risk Model", fontsize=13, fontweight="bold")
        plt.tight_layout()
        plt.savefig("reports/shap_summary.png", dpi=150, bbox_inches="tight")
        plt.close()
        logger.info("✅ reports/shap_summary.png sauvegardé.")
    except Exception as e:
        logger.warning(f"SHAP non disponible pour ce type de modèle : {e}")
        # Fallback : feature importance native
        if hasattr(model, "feature_importances_"):
            importances = pd.Series(model.feature_importances_, index=feature_names)
            importances.sort_values(ascending=True).tail(15).plot(
                kind="barh", figsize=(10, 6), title="Feature Importances (Fallback)"
            )
            plt.tight_layout()
            plt.savefig("reports/shap_summary.png", dpi=150)
            plt.close()

    logger.info("✅ Tous les rapports d'évaluation ont été générés dans reports/")


if __name__ == "__main__":
    main()
