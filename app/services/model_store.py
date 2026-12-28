"""Chargement unique des artefacts modèle et inférence brute."""
import logging
import time

import numpy as np

from src.predict import FEATURE_COLUMNS

logger = logging.getLogger(__name__)


class ModelStore:
    def __init__(self) -> None:
        self.model = None
        self.scaler = None
        self.name: str | None = None
        self.started_at = time.time()

    @property
    def ready(self) -> bool:
        return self.model is not None and self.scaler is not None

    def load(self, model_path: str, scaler_path: str) -> None:
        import joblib

        try:
            self.model = joblib.load(model_path)
            self.scaler = joblib.load(scaler_path)
            # Le modèle entraîné peut porter n_jobs=-1 : limiter l'inférence
            # explicitement pour la petite instance Render.
            if "n_jobs" in self.model.get_params():
                self.model.set_params(n_jobs=1)
            self.name = type(self.model).__name__
            logger.info("Modèle chargé : %s", self.name)
        except FileNotFoundError:
            logger.warning("Artefacts introuvables (%s). Lancer : python src/train.py", model_path)

    def predict_proba(self, features: dict) -> float:
        """Probabilité de défaut (classe 0 = défaut, cf. src/predict.py)."""
        if not self.ready:
            raise RuntimeError("modèle non chargé")
        x = np.array([[float(features.get(c, 0)) for c in FEATURE_COLUMNS]])
        return float(self.model.predict_proba(self.scaler.transform(x))[0][0])

    def shap_values(self, features: dict) -> dict[str, float] | None:
        try:
            import shap

            x = np.array([[float(features.get(c, 0)) for c in FEATURE_COLUMNS]])
            values = shap.TreeExplainer(self.model).shap_values(self.scaler.transform(x))
            row = np.asarray(values[0] if isinstance(values, list) else values)[0]
            pairs = sorted(zip(FEATURE_COLUMNS, row), key=lambda kv: abs(kv[1]), reverse=True)[:8]
            return {k: round(float(v), 4) for k, v in pairs}
        except Exception:  # SHAP indisponible pour ce modèle : valeur nulle, jamais inventée
            return None


store = ModelStore()
