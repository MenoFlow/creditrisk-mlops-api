"""
src/predict.py
---------------
Logique d'inférence isolée et réutilisable par l'API FastAPI.
- Chargement des artefacts modèle + scaler
- Preprocessing de la requête entrante
- Calcul du score de risque et de la décision
"""
import logging
import joblib
import numpy as np
import pandas as pd
from typing import Dict, Any

logger = logging.getLogger(__name__)

# ── Mapping des features dans l'ordre attendu par le modèle ──────────────────
# Ces noms correspondent aux colonnes de data/processed/credit_processed.csv
# après encodage de data_prep.py (les colonnes catégorielles encodées ont le même nom)
FEATURE_COLUMNS = [
    "CHK_ACCT", "DURATION", "HISTORY", "NEW_CAR", "USED_CAR",
    "FURNITURE", "RADIO/TV", "EDUCATION", "RETRAINING",
    "AMOUNT", "SAV_ACCT", "EMPLOYMENT", "INSTALL_RATE",
    "MALE_DIV", "MALE_SINGLE", "MALE_MAR_or_WID",
    "CO-APPLICANT", "GUARANTOR", "PRESENT_RESIDENT",
    "REAL_ESTATE", "PROP_UNKN_NONE", "AGE",
    "OTHER_INSTALL", "RENT", "OWN_RES",
    "NUM_CREDITS", "JOB", "NUM_DEPENDENTS",
    "TELEPHONE", "FOREIGN",
]

# Seuils de risque
THRESHOLD_HIGH = 0.65
THRESHOLD_MEDIUM = 0.35


class CreditRiskPredictor:
    """Encapsule le modèle et le scaler pour l'inférence."""

    def __init__(
        self,
        model_path: str = "models/model.pkl",
        scaler_path: str = "models/scaler.pkl",
    ):
        self.model = joblib.load(model_path)
        self.scaler = joblib.load(scaler_path)
        logger.info(f"Modèle chargé depuis : {model_path}")

    def predict(self, features: Dict[str, Any]) -> Dict[str, Any]:
        """
        Réalise une prédiction de risque de crédit.

        Args:
            features: Dictionnaire des caractéristiques de l'emprunteur.

        Returns:
            Dictionnaire contenant :
                - default_probability (float)
                - decision (str): "APPROVED" | "REJECTED"
                - risk_level (str): "LOW" | "MEDIUM" | "HIGH"
                - shap_top_factors (list): Top 5 facteurs explicatifs (si disponible)
        """
        # Construction du vecteur de features
        feature_values = []
        for col in FEATURE_COLUMNS:
            val = features.get(col, 0)
            feature_values.append(float(val))

        X = np.array(feature_values).reshape(1, -1)
        X_sc = self.scaler.transform(X)

        # Prédiction de probabilité
        default_proba = float(self.model.predict_proba(X_sc)[0][0])  # Proba de défaut (classe 0)

        # Décision et niveau de risque
        if default_proba >= THRESHOLD_HIGH:
            risk_level = "HIGH"
            decision = "REJECTED"
        elif default_proba >= THRESHOLD_MEDIUM:
            risk_level = "MEDIUM"
            decision = "REJECTED"
        else:
            risk_level = "LOW"
            decision = "APPROVED"

        # Calcul du coût estimé (indicatif)
        estimated_profit = (1 - default_proba) * features.get("AMOUNT", 0) * 0.05
        estimated_loss = default_proba * features.get("AMOUNT", 0)

        return {
            "default_probability": round(default_proba, 4),
            "decision": decision,
            "risk_level": risk_level,
            "estimated_profit_if_approved": round(estimated_profit, 2),
            "estimated_loss_if_approved": round(estimated_loss, 2),
        }
