"""
app/main.py
------------
PHASE 3 : API REST FastAPI pour le Credit Risk Scoring.
Endpoints :
  GET  /health           → Statut de l'API et du modèle
  POST /predict          → Prédiction du risque de crédit
  POST /evaluate-drift   → Déclenchement de l'analyse Evidently AI
  GET  /drift-report     → Redirection vers le rapport HTML Evidently
  GET  /metrics          → Métriques de performance du modèle actuel
"""
import os
import json
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.schemas import CreditRequest, CreditResponse, DriftResponse, HealthResponse
from src.predict import CreditRiskPredictor, FEATURE_COLUMNS
from app.core.config import get_settings
from app.routers.v1.api import router as v1_router
from app.services.model_store import store

# ── Configuration du logger ─────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# ── État global de l'application ─────────────────────────────────────────────
predictor: CreditRiskPredictor | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Chargement du modèle au démarrage de l'API."""
    global predictor
    settings = get_settings()
    store.load(settings.model_path, settings.scaler_path)
    if store.ready:
        # Les anciens endpoints partagent les artefacts de /api/v1.
        predictor = CreditRiskPredictor.__new__(CreditRiskPredictor)
        predictor.model, predictor.scaler = store.model, store.scaler
    yield
    # Cleanup (si nécessaire)
    predictor = None


# ── Initialisation de l'app FastAPI ──────────────────────────────────────────
app = FastAPI(
    title="🏦 Credit Risk Scoring API",
    description=(
        "API MLOps pour l'évaluation du risque d'emprunt pour un crédit bancaire. "
        "Basée sur un modèle XGBoost entraîné sur le German Credit Dataset. "
        "Intègre le monitoring de Data Drift via Evidently AI."
    ),
    version="1.1.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# ── CORS (frontend React) : origines explicites issues de CORS_ORIGINS ───────
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_settings().cors_origin_list,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────────────────────────────────────────
# ENDPOINT 1 : Health Check
# ─────────────────────────────────────────────────────────────────────────────
@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check():
    """Vérifie le statut de l'API et indique si le modèle est prêt à l'emploi."""
    model_loaded = predictor is not None
    model_type = None
    if model_loaded:
        model_type = type(predictor.model).__name__
    return {
        "status": "healthy" if model_loaded else "degraded",
        "version": "1.0.0",
        "model_loaded": model_loaded,
        "model_type": model_type,
    }


# ─────────────────────────────────────────────────────────────────────────────
# ENDPOINT 2 : Prédiction du Risque de Crédit
# ─────────────────────────────────────────────────────────────────────────────
@app.post("/predict", response_model=CreditResponse, tags=["Prediction"])
def predict(request: CreditRequest):
    """
    Calcule la probabilité de défaut de paiement d'un emprunteur et retourne
    une décision d'octroi de crédit (APPROVED / REJECTED) avec le niveau de risque.
    """
    if predictor is None:
        raise HTTPException(
            status_code=503,
            detail="Le modèle n'est pas chargé. Veuillez d'abord lancer l'entraînement : python src/train.py"
        )

    # Conversion de la requête Pydantic en dictionnaire compatible avec le modèle
    features = request.model_dump(by_alias=True)
    # Renommage des alias pour correspondre aux colonnes du modèle
    if "RADIO/TV" in features:
        features["RADIO/TV"] = features.pop("RADIO/TV")
    if "CO-APPLICANT" in features:
        features["CO-APPLICANT"] = features.pop("CO-APPLICANT")

    logger.info(f"Requête de prédiction reçue pour un emprunteur âgé de {request.AGE} ans.")
    result = predictor.predict(features)
    logger.info(f"Décision : {result['decision']} | Risque : {result['risk_level']} | P(défaut)={result['default_probability']:.2%}")
    return result


# ─────────────────────────────────────────────────────────────────────────────
# ENDPOINT 3 : Déclenchement de l'Analyse de Drift
# ─────────────────────────────────────────────────────────────────────────────
@app.post("/evaluate-drift", response_model=DriftResponse, tags=["Monitoring"])
def evaluate_drift():
    """
    Déclenche l'analyse de dérive des données (Data Drift) avec Evidently AI.
    Compare les données de référence (baseline) avec les données de production simulées.
    Génère un rapport HTML interactif dans le dossier reports/.
    """
    import yaml
    from src.drift_monitor import run_drift_analysis
    with open("params.yaml", "r") as f:
        params = yaml.safe_load(f)

    mon = params["monitoring"]

    if not os.path.exists(mon["reference_data"]):
        raise HTTPException(status_code=404, detail=f"Données de référence introuvables : {mon['reference_data']}")
    if not os.path.exists(mon["production_data"]):
        raise HTTPException(status_code=404, detail=f"Données de production introuvables : {mon['production_data']}")

    logger.info("Déclenchement de l'analyse de drift Evidently AI...")
    drift_metrics = run_drift_analysis(
        reference_path=mon["reference_data"],
        production_path=mon["production_data"],
        report_dir=mon["report_path"],
        drift_threshold_psi=mon["drift_threshold_psi"],
        drift_feature_ratio=mon["drift_feature_ratio"],
    )
    return drift_metrics


# ─────────────────────────────────────────────────────────────────────────────
# ENDPOINT 4 : Rapport HTML Evidently AI
# ─────────────────────────────────────────────────────────────────────────────
@app.get("/drift-report", tags=["Monitoring"])
def get_drift_report():
    """Retourne le rapport HTML Evidently AI généré lors de la dernière analyse de drift."""
    report_path = "reports/data_drift_report.html"
    if not os.path.exists(report_path):
        raise HTTPException(
            status_code=404,
            detail="Rapport de drift introuvable. Lancez d'abord : POST /evaluate-drift"
        )
    with open(report_path, "r", encoding="utf-8") as f:
        html_content = f.read()
    return HTMLResponse(content=html_content)


# ─────────────────────────────────────────────────────────────────────────────
# ENDPOINT 5 : Métriques du Modèle en Production
# ─────────────────────────────────────────────────────────────────────────────
@app.get("/metrics", tags=["Model"])
def get_model_metrics():
    """Retourne les métriques de performance du modèle entraîné (depuis reports/metrics.json)."""
    metrics_path = "reports/metrics.json"
    if not os.path.exists(metrics_path):
        raise HTTPException(
            status_code=404,
            detail="Métriques introuvables. Lancez d'abord : python src/train.py"
        )
    with open(metrics_path, "r") as f:
        metrics = json.load(f)
    return JSONResponse(content=metrics)


# ─────────────────────────────────────────────────────────────────────────────
# ENDPOINT 6 : Métriques de Drift JSON
# ─────────────────────────────────────────────────────────────────────────────
@app.get("/drift-metrics", tags=["Monitoring"])
def get_drift_metrics():
    """Retourne les métriques de drift au format JSON (depuis reports/drift_metrics.json)."""
    drift_path = "reports/drift_metrics.json"
    if not os.path.exists(drift_path):
        raise HTTPException(
            status_code=404,
            detail="Métriques de drift introuvables. Lancez d'abord : POST /evaluate-drift"
        )
    with open(drift_path, "r") as f:
        drift_data = json.load(f)
    return JSONResponse(content=drift_data)


# ── Routes versionnées adossées à MySQL (SQLAlchemy) ────────────────────────
app.include_router(v1_router)
