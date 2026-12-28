"""
src/drift_monitor.py
---------------------
PHASE 4 : Monitoring de la dérive des données avec Evidently AI.
- Comparaison Baseline vs Données de production simulées (crise économique)
- Tests statistiques : PSI, Kolmogorov-Smirnov
- Génération du rapport HTML interactif
- Export des métriques JSON pour l'API FastAPI
"""
import os
import json
import logging
import yaml
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def load_params(path: str = "params.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def run_drift_analysis(
    reference_path: str,
    production_path: str,
    report_dir: str,
    drift_threshold_psi: float = 0.25,
    drift_feature_ratio: float = 0.20,
) -> dict:
    """
    Lance l'analyse de dérive entre les données de référence et les données de production.

    Returns:
        Dictionnaire contenant les résultats du monitoring.
    """
    # Imports lourds uniquement pendant une analyse.
    from evidently import ColumnMapping
    from evidently.report import Report
    from evidently.metric_preset import DataDriftPreset, DataQualityPreset
    from evidently.metrics import DatasetDriftMetric

    logger.info(f"Chargement des données de référence : {reference_path}")
    reference_df = pd.read_csv(reference_path)

    logger.info(f"Chargement des données de production : {production_path}")
    production_df = pd.read_csv(production_path)

    # Uniformisation des colonnes (intersection)
    common_cols = list(set(reference_df.columns) & set(production_df.columns))
    reference_df = reference_df[common_cols]
    production_df = production_df[common_cols]

    TARGET = "RESPONSE" if "RESPONSE" in common_cols else None
    numerical_features = reference_df.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = reference_df.select_dtypes(include=["object"]).columns.tolist()

    if TARGET in numerical_features:
        numerical_features.remove(TARGET)
    if TARGET in categorical_features:
        categorical_features.remove(TARGET)

    column_mapping = ColumnMapping(
        target=TARGET,
        numerical_features=numerical_features,
        categorical_features=categorical_features,
    )

    # ── Rapport Evidently AI ─────────────────────────────────────────────
    logger.info("Génération du rapport de drift Evidently AI...")
    report = Report(metrics=[
        DataDriftPreset(),
        DataQualityPreset(),
        DatasetDriftMetric(),
    ])

    report.run(
        reference_data=reference_df,
        current_data=production_df,
        column_mapping=column_mapping,
    )

    os.makedirs(report_dir, exist_ok=True)
    html_path = os.path.join(report_dir, "data_drift_report.html")
    report.save_html(html_path)
    logger.info(f"✅ Rapport HTML sauvegardé dans : {html_path}")

    # ── Extraction des métriques JSON ────────────────────────────────────
    report_dict = report.as_dict()
    dataset_drift_metric = report_dict["metrics"][2]["result"]

    drift_detected = dataset_drift_metric.get("dataset_drift", False)
    share_drifted = dataset_drift_metric.get("share_of_drifted_columns", 0.0)
    n_drifted = dataset_drift_metric.get("number_of_drifted_columns", 0)
    total_cols = dataset_drift_metric.get("number_of_columns", len(numerical_features))

    # ── Synthèse des métriques ───────────────────────────────────────────
    drift_metrics = {
        "drift_detected": drift_detected,
        "share_of_drifted_columns": round(share_drifted, 4),
        "number_of_drifted_columns": n_drifted,
        "total_columns_analyzed": total_cols,
        "drift_alert": drift_detected or (share_drifted >= drift_feature_ratio),
        "status": "DRIFT_DETECTED" if (drift_detected or share_drifted >= drift_feature_ratio) else "OK",
        "reference_data": reference_path,
        "production_data": production_path,
    }

    json_path = os.path.join(report_dir, "drift_metrics.json")
    with open(json_path, "w") as f:
        json.dump(drift_metrics, f, indent=2)
    logger.info(f"✅ Métriques JSON sauvegardées dans : {json_path}")

    # ── Résumé console ────────────────────────────────────────────────────
    status_icon = "🔴 ALERTE" if drift_metrics["drift_alert"] else "🟢 NORMAL"
    logger.info(f"Status Drift : {status_icon}")
    logger.info(f"  - Colonnes en drift : {n_drifted}/{total_cols} ({share_drifted:.1%})")
    logger.info(f"  - Drift global détecté : {drift_detected}")

    if drift_metrics["drift_alert"]:
        logger.warning("⚠️  ALERTE : Le seuil de dérive a été dépassé. Un ré-entraînement est recommandé.")

    return drift_metrics


def main():
    params = load_params()
    mon = params["monitoring"]

    drift_metrics = run_drift_analysis(
        reference_path=mon["reference_data"],
        production_path=mon["production_data"],
        report_dir=mon["report_path"],
        drift_threshold_psi=mon["drift_threshold_psi"],
        drift_feature_ratio=mon["drift_feature_ratio"],
    )

    logger.info(f"\nRésultat final : {json.dumps(drift_metrics, indent=2)}")


if __name__ == "__main__":
    main()
