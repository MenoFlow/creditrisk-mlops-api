"""
app/schemas.py
---------------
Schémas Pydantic de validation des requêtes et réponses de l'API FastAPI.
"""
from pydantic import BaseModel, Field
from typing import Optional, Dict, Any


class CreditRequest(BaseModel):
    """
    Données d'entrée pour la prédiction du risque de crédit.
    Basées sur les colonnes du German Credit Dataset (encodées numériquement).
    """
    # Solde du compte courant (0=<0DM, 1=0-200DM, 2=>200DM, 3=pas de compte)
    CHK_ACCT: int = Field(..., ge=0, le=3, description="Solde compte courant (0-3)")
    DURATION: int = Field(..., ge=1, le=72, description="Durée du crédit (mois)")
    HISTORY: int = Field(..., ge=0, le=4, description="Historique de crédit (0-4)")
    NEW_CAR: int = Field(0, ge=0, le=1, description="Objet du crédit : Nouvelle voiture")
    USED_CAR: int = Field(0, ge=0, le=1, description="Objet du crédit : Voiture occasion")
    FURNITURE: int = Field(0, ge=0, le=1, description="Objet du crédit : Mobilier")
    RADIO_TV: int = Field(0, ge=0, le=1, alias="RADIO/TV", description="Objet du crédit : Radio/TV")
    EDUCATION: int = Field(0, ge=0, le=1, description="Objet du crédit : Éducation")
    RETRAINING: int = Field(0, ge=0, le=1, description="Objet du crédit : Reconversion")
    AMOUNT: float = Field(..., ge=0, description="Montant du crédit (DM)")
    SAV_ACCT: int = Field(..., ge=0, le=4, description="Épargne disponible (0-4)")
    EMPLOYMENT: int = Field(..., ge=0, le=4, description="Durée d'emploi (0-4)")
    INSTALL_RATE: int = Field(..., ge=1, le=4, description="Taux d'annuités (1-4)")
    MALE_DIV: int = Field(0, ge=0, le=1, description="Homme divorcé")
    MALE_SINGLE: int = Field(0, ge=0, le=1, description="Homme célibataire")
    MALE_MAR_or_WID: int = Field(0, ge=0, le=1, description="Homme marié/veuf")
    CO_APPLICANT: int = Field(0, ge=0, le=1, alias="CO-APPLICANT", description="Co-demandeur")
    GUARANTOR: int = Field(0, ge=0, le=1, description="Garant")
    PRESENT_RESIDENT: int = Field(..., ge=1, le=4, description="Durée de résidence (1-4)")
    REAL_ESTATE: int = Field(0, ge=0, le=1, description="Propriété immobilière")
    PROP_UNKN_NONE: int = Field(0, ge=0, le=1, description="Aucune propriété connue")
    AGE: int = Field(..., ge=18, le=100, description="Âge de l'emprunteur")
    OTHER_INSTALL: int = Field(0, ge=0, le=1, description="Autres crédits en cours")
    RENT: int = Field(0, ge=0, le=1, description="Locataire")
    OWN_RES: int = Field(0, ge=0, le=1, description="Propriétaire de sa résidence")
    NUM_CREDITS: int = Field(..., ge=1, le=4, description="Nombre de crédits en cours (1-4)")
    JOB: int = Field(..., ge=0, le=3, description="Classification de l'emploi (0-3)")
    NUM_DEPENDENTS: int = Field(..., ge=1, le=2, description="Nombre de personnes à charge (1-2)")
    TELEPHONE: int = Field(0, ge=0, le=1, description="Téléphone enregistré")
    FOREIGN: int = Field(0, ge=0, le=1, description="Travailleur étranger")

    model_config = {
        "populate_by_name": True,
        "json_schema_extra": {
            "example": {
                "CHK_ACCT": 1,
                "DURATION": 12,
                "HISTORY": 2,
                "NEW_CAR": 1,
                "USED_CAR": 0,
                "FURNITURE": 0,
                "RADIO/TV": 0,
                "EDUCATION": 0,
                "RETRAINING": 0,
                "AMOUNT": 3000.0,
                "SAV_ACCT": 2,
                "EMPLOYMENT": 3,
                "INSTALL_RATE": 2,
                "MALE_DIV": 0,
                "MALE_SINGLE": 1,
                "MALE_MAR_or_WID": 0,
                "CO-APPLICANT": 0,
                "GUARANTOR": 0,
                "PRESENT_RESIDENT": 2,
                "REAL_ESTATE": 0,
                "PROP_UNKN_NONE": 0,
                "AGE": 35,
                "OTHER_INSTALL": 0,
                "RENT": 0,
                "OWN_RES": 1,
                "NUM_CREDITS": 1,
                "JOB": 2,
                "NUM_DEPENDENTS": 1,
                "TELEPHONE": 0,
                "FOREIGN": 0,
            }
        },
    }


class CreditResponse(BaseModel):
    """Réponse de l'évaluation du risque de crédit."""
    default_probability: float = Field(..., description="Probabilité de défaut de paiement (0.0 à 1.0)")
    decision: str = Field(..., description="Décision : APPROVED ou REJECTED")
    risk_level: str = Field(..., description="Niveau de risque : LOW, MEDIUM ou HIGH")
    estimated_profit_if_approved: float = Field(..., description="Profit estimé si crédit accordé")
    estimated_loss_if_approved: float = Field(..., description="Perte estimée si défaut")


class DriftResponse(BaseModel):
    """Résultat de l'analyse de dérive des données."""
    drift_detected: bool
    share_of_drifted_columns: float
    number_of_drifted_columns: int
    total_columns_analyzed: int
    drift_alert: bool
    status: str  # "OK" | "DRIFT_DETECTED"
    reference_data: str
    production_data: str


class HealthResponse(BaseModel):
    """Statut de santé de l'API."""
    status: str
    version: str
    model_loaded: bool
    model_type: Optional[str] = None
