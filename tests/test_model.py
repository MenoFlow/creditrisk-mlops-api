"""
tests/test_model.py
--------------------
Tests unitaires : Vérification des sorties du modèle.
"""
import pytest
import numpy as np
import joblib
import os


MODEL_PATH = "models/model.pkl"
SCALER_PATH = "models/scaler.pkl"

# Vecteur de test (30 features correspondant aux colonnes du modèle)
DUMMY_FEATURES = [1, 12, 2, 1, 0, 0, 0, 0, 0, 3000, 2, 3, 2, 0, 1, 0, 0, 0, 2, 0, 0, 35, 0, 0, 1, 1, 2, 1, 0, 0]


@pytest.fixture(scope="module")
def model():
    if not os.path.exists(MODEL_PATH):
        pytest.skip("Modèle non entraîné. Lancer d'abord python src/train.py")
    return joblib.load(MODEL_PATH)


@pytest.fixture(scope="module")
def scaler():
    if not os.path.exists(SCALER_PATH):
        pytest.skip("Scaler non trouvé. Lancer d'abord python src/train.py")
    return joblib.load(SCALER_PATH)


def test_model_file_exists():
    """Le fichier model.pkl doit exister après l'entraînement."""
    assert os.path.exists(MODEL_PATH), f"Modèle manquant : {MODEL_PATH}"


def test_scaler_file_exists():
    """Le fichier scaler.pkl doit exister après l'entraînement."""
    assert os.path.exists(SCALER_PATH), f"Scaler manquant : {SCALER_PATH}"


def test_model_predict_proba_shape(model, scaler):
    """La sortie de predict_proba doit avoir la forme (1, 2)."""
    X = np.array(DUMMY_FEATURES).reshape(1, -1)
    X_sc = scaler.transform(X)
    proba = model.predict_proba(X_sc)
    assert proba.shape == (1, 2), f"Forme inattendue : {proba.shape}"


def test_model_probabilities_sum_to_one(model, scaler):
    """Les probabilités de chaque classe doivent sommer à 1."""
    X = np.array(DUMMY_FEATURES).reshape(1, -1)
    X_sc = scaler.transform(X)
    proba = model.predict_proba(X_sc)
    total = proba[0].sum()
    assert abs(total - 1.0) < 1e-6, f"Somme des probabilités incorrecte : {total}"


def test_model_probability_in_range(model, scaler):
    """La probabilité de défaut doit être entre 0 et 1."""
    X = np.array(DUMMY_FEATURES).reshape(1, -1)
    X_sc = scaler.transform(X)
    proba = model.predict_proba(X_sc)[0][0]
    assert 0.0 <= proba <= 1.0, f"Probabilité hors intervalle [0,1] : {proba}"


def test_model_predict_binary(model, scaler):
    """La prédiction binaire doit être 0 ou 1."""
    X = np.array(DUMMY_FEATURES).reshape(1, -1)
    X_sc = scaler.transform(X)
    pred = model.predict(X_sc)[0]
    assert pred in (0, 1), f"Prédiction inattendue : {pred}"


def test_model_has_feature_importances(model):
    """Le modèle doit exposer les importances de features."""
    assert hasattr(model, "feature_importances_"), "Le modèle ne supporte pas feature_importances_"
    fi = model.feature_importances_
    assert len(fi) > 0, "feature_importances_ est vide"
    assert all(v >= 0 for v in fi), "Des importances négatives détectées"
