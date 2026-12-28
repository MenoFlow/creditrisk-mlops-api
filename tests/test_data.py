"""
tests/test_data.py
-------------------
Tests unitaires : Qualité et intégrité des données.
"""
import os
import pytest
import pandas as pd
from src.data_prep import convert_south_german


TRAIN_DATA_PATH = "data/raw/credit_train.csv"
DRIFTED_DATA_PATH = "data/raw/credit_drifted.csv"


@pytest.fixture
def df_train():
    df = pd.read_csv(TRAIN_DATA_PATH)
    return convert_south_german(df) if "credit_risk" in df.columns else df


@pytest.fixture
def df_drifted():
    return pd.read_csv(DRIFTED_DATA_PATH)


def test_train_file_exists():
    """Le fichier de données d'entraînement doit exister."""
    assert os.path.exists(TRAIN_DATA_PATH), f"Fichier manquant : {TRAIN_DATA_PATH}"


def test_drifted_file_exists():
    """Le fichier de données de dérive doit exister."""
    assert os.path.exists(DRIFTED_DATA_PATH), f"Fichier manquant : {DRIFTED_DATA_PATH}"


def test_train_shape(df_train):
    """Le dataset doit avoir un minimum de 500 lignes et 10 colonnes."""
    rows, cols = df_train.shape
    assert rows >= 500, f"Trop peu de lignes : {rows}"
    assert cols >= 10, f"Trop peu de colonnes : {cols}"


def test_target_column_exists(df_train):
    """La colonne cible 'RESPONSE' doit être présente."""
    assert "RESPONSE" in df_train.columns, "Colonne 'RESPONSE' manquante !"


def test_target_binary(df_train):
    """La cible doit être binaire : uniquement les valeurs 0 et 1."""
    unique_vals = set(df_train["RESPONSE"].unique())
    assert unique_vals.issubset({0, 1}), f"Valeurs inattendues dans RESPONSE : {unique_vals}"


def test_no_fully_null_columns(df_train):
    """Aucune colonne ne doit être entièrement nulle."""
    full_null_cols = [col for col in df_train.columns if df_train[col].isnull().all()]
    assert len(full_null_cols) == 0, f"Colonnes entièrement nulles : {full_null_cols}"


def test_amount_positive(df_train):
    """Les montants de crédit doivent être positifs."""
    if "Amount" in df_train.columns:
        assert (df_train["Amount"] > 0).all(), "Des montants de crédit négatifs ou nuls détectés !"


def test_age_reasonable(df_train):
    """Les âges doivent être entre 18 et 100 ans."""
    if "Age" in df_train.columns:
        assert df_train["Age"].between(18, 100).all(), "Des âges hors limites détectés !"


def test_drifted_differs_from_baseline(df_train, df_drifted):
    """Les données de drift doivent être différentes des données de référence."""
    if "Duration" in df_train.columns and "Duration" in df_drifted.columns:
        mean_train = df_train["Duration"].mean()
        mean_drifted = df_drifted["Duration"].mean()
        assert abs(mean_drifted - mean_train) > 1.0, (
            "Les données drifted semblent identiques aux données de référence !"
        )
