"""
src/data_prep.py
-----------------
PHASE 1 : Préparation et Feature Engineering des données de crédit.
- Chargement du German Credit Dataset
- Encodage des variables catégorielles (LabelEncoder / OrdinalEncoder)
- Traitement des valeurs manquantes
- Sauvegarde dans data/processed/credit_processed.csv
"""
import os
import yaml
import logging
import pandas as pd
from sklearn.preprocessing import LabelEncoder

# ── Configuration du logger ─────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def load_params(path: str = "params.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


# ── Conversion du format "South German Credit" (libellés texte) vers le
#    format à 30 variables attendu par l'API (FEATURE_COLUMNS de src/predict.py)
_CHK = {"... < 100 DM": 0, "0 <= ... < 200 DM": 1, "... >= 200 DM / salary for at least 1 year": 2, "no checking account": 3}
_HIST = {"no credits taken/all credits paid back duly": 0, "all credits at this bank paid back duly": 1,
         "existing credits paid back duly till now": 2, "delay in paying off in the past": 3,
         "critical account/other credits existing": 4}
_SAV = {"... < 100 DM": 0, "100 <= ... < 500 DM": 1, "500 <= ... < 1000 DM": 2, "... >= 1000 DM": 3, "unknown/no savings account": 4}
_EMP = {"unemployed": 0, "... < 1 year": 1, "1 <= ... < 4 years": 2, "4 <= ... < 7 years": 3, "... >= 7 years": 4}
_JOB = {"unemployed/unskilled - non-resident": 0, "unskilled - resident": 1, "skilled employee/official": 2,
        "management/self-employed/highly qualified employee/officer": 3}


def convert_south_german(df: pd.DataFrame) -> pd.DataFrame:
    def code(col, mapping):
        unknown = set(df[col].unique()) - set(mapping)
        if unknown:
            raise ValueError(f"Catégories inconnues dans '{col}' : {unknown}")
        return df[col].map(mapping).astype(int)

    pur, pss, deb, prop, hous = df["purpose"], df["personal_status_sex"], df["other_debtors"], df["property"], df["housing"]
    out = pd.DataFrame({
        "CHK_ACCT": code("status", _CHK),
        "DURATION": df["duration"],
        "HISTORY": code("credit_history", _HIST),
        "NEW_CAR": (pur == "car (new)").astype(int),
        "USED_CAR": (pur == "car (used)").astype(int),
        "FURNITURE": (pur == "furniture/equipment").astype(int),
        "RADIO/TV": (pur == "radio/television").astype(int),
        "EDUCATION": (pur == "education").astype(int),
        "RETRAINING": (pur == "retraining").astype(int),
        "AMOUNT": df["amount"],
        "SAV_ACCT": code("savings", _SAV),
        "EMPLOYMENT": code("employment_duration", _EMP),
        "INSTALL_RATE": df["installment_rate"],
        "MALE_DIV": (pss == "male : divorced/separated").astype(int),
        "MALE_SINGLE": (pss == "male : single").astype(int),
        "MALE_MAR_or_WID": (pss == "male : married/widowed").astype(int),
        "CO-APPLICANT": (deb == "co-applicant").astype(int),
        "GUARANTOR": (deb == "guarantor").astype(int),
        "PRESENT_RESIDENT": df["present_residence"],
        "REAL_ESTATE": (prop == "real estate").astype(int),
        "PROP_UNKN_NONE": (prop == "unknown/no property").astype(int),
        "AGE": df["age"],
        "OTHER_INSTALL": (df["other_installment_plans"] != "none").astype(int),
        "RENT": (hous == "rent").astype(int),
        "OWN_RES": (hous == "own").astype(int),
        "NUM_CREDITS": df["number_credits"],
        "JOB": code("job", _JOB),
        "NUM_DEPENDENTS": df["people_liable"],
        "TELEPHONE": (df["telephone"] == "yes").astype(int),
        "FOREIGN": (df["foreign_worker"] == "yes").astype(int),
        # credit_risk : 1 = bon payeur, 0 = mauvais (même convention que RESPONSE)
        "RESPONSE": df["credit_risk"].astype(int),
    })
    return out


def prepare_data(params: dict) -> pd.DataFrame:
    """Charge et prépare le dataset de crédit."""
    data_path = params["prepare"]["data_path"]
    logger.info(f"Chargement des données depuis : {data_path}")
    df = pd.read_csv(data_path)
    logger.info(f"Forme initiale : {df.shape}")

    # ── 1. Renommage de la cible ─────────────────────────────────────────────
    # Dans le German Credit Dataset, la cible est 'RESPONSE' (1=Good, 0=Bad)
    if "RESPONSE" not in df.columns and "credit_risk" in df.columns:
        logger.info("Format texte détecté : conversion vers les 30 variables de l'API.")
        df = convert_south_german(df)
    if "RESPONSE" not in df.columns:
        raise ValueError("La colonne cible 'RESPONSE' est introuvable dans le dataset.")

    # ── 2. Traitement des valeurs manquantes ─────────────────────────────────
    num_cols = df.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = df.select_dtypes(include=["object"]).columns.tolist()

    missing_before = df.isnull().sum().sum()
    if missing_before > 0:
        logger.info(f"Valeurs manquantes détectées : {missing_before}")
        for col in num_cols:
            df[col].fillna(df[col].median(), inplace=True)
        for col in cat_cols:
            df[col].fillna(df[col].mode()[0], inplace=True)
        logger.info("Valeurs manquantes imputées.")

    # ── 3. Encodage des variables catégorielles ──────────────────────────────
    label_encoders = {}
    for col in cat_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le
    logger.info(f"Variables catégorielles encodées : {cat_cols}")

    # ── 4. Statistiques finales ──────────────────────────────────────────────
    class_dist = df["RESPONSE"].value_counts(normalize=True)
    logger.info(f"Distribution de la cible :\n{class_dist.to_string()}")
    logger.info(f"Forme finale du dataset préparé : {df.shape}")

    return df


def main():
    params = load_params()
    df = prepare_data(params)

    os.makedirs("data/processed", exist_ok=True)
    out_path = params["prepare"]["processed_path"]
    df.to_csv(out_path, index=False)
    logger.info(f"✅ Données préparées sauvegardées dans : {out_path}")


if __name__ == "__main__":
    main()
