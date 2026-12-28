# 📘 Plan Détaillé de A à Z : Projet MLOps - Credit Risk Scoring & Macroeconomic Drift Monitoring (Niveau Master 2)

Ce document définit l'architecture complète, la méthodologie étape par étape et l'organisation du projet pour construire un pipeline **MLOps complet** conforme au schéma d'architecture du projet (`pipeline.jpeg`).

---

## 🏗️ 1. Présentation & Objectifs du Projet

### 🎯 Problématique Métier (Fintech / Banque)
Dans le secteur bancaire, l'octroi de crédit repose sur des modèles d'apprentissage automatique pour estimer la probabilité de défaut de paiement d'un emprunteur. Cependant, lors de changements macro-économiques (inflation, hausse des taux, crise), le comportement des emprunteurs varie : c'est le **Data Drift** (dérive des données). 
Un modèle non surveillé continue de prédire avec des données obsolètes, entraînant des pertes financières massives.

### 🔬 Niveau Master 2 & Alignement avec `pipeline.jpeg`
Le projet couvre l'ensemble du cycle de vie MLOps :
1. **DVC** : Versionnement des données bancaires et des datasets d'entraînement/drift.
2. **Scikit-Learn / XGBoost & MLflow** : Entraînement sensible au coût (Cost-Sensitive Learning), explicabilité (SHAP) et suivi des expériences dans MLflow.
3. **FastAPI** : Microservice REST exposant les prédictions en temps réel avec validation Pydantic.
4. **Evidently AI** : Détection automatique de la dérive des données (PSI, Kolmogorov-Smirnov) et rapport de dégradation du modèle.
5. **GitHub Actions & Docker** : CI/CD automatisée, tests unitaires avec `pytest`, et containerisation légère.
6. **Monitoring Loop** : Boucle de ré-entraînement déclenchée en cas d'alerte de drift.

---

## 📂 2. Arborescence Cible du Projet

```text
credit-risk-mlops/
├── .github/
│   └── workflows/
│       └── ci_cd.yml            # Pipeline CI/CD GitHub Actions
├── data/
│   ├── raw/                     # Données brutes (suivies par DVC)
│   │   ├── credit_train.csv
│   │   └── credit_drifted.csv   # Dataset simulant une crise économique
│   └── processed/               # Données nettoyées et préparées
├── models/                      # Artefacts exportés (model.pkl, scaler.pkl)
├── reports/                     # Rapports d'Evidently AI (HTML / JSON)
├── src/
│   ├── __init__.py
│   ├── data_prep.py             # Feature engineering et prétraitement
│   ├── train.py                 # Entraînement + Log MLflow
│   ├── evaluate.py              # Calcul des métriques & SHAP values
│   ├── drift_monitor.py         # Calcul du Data Drift avec Evidently AI
│   └── predict.py               # Logique d'inférence
├── app/
│   ├── __init__.py
│   ├── main.py                  # API FastAPI
│   └── schemas.py               # Schémas de validation Pydantic
├── tests/
│   ├── test_data.py             # Tests sur la qualité des données
│   ├── test_model.py            # Tests unitaires sur le modèle
│   └── test_api.py              # Tests d'intégration sur l'API FastAPI
├── .dvcignore
├── .gitignore
├── Dockerfile                   # Build de l'image Docker de l'API
├── docker-compose.yml           # Déploiement local (API + MLflow + Evidently)
├── dvc.yaml                     # Pipeline de données DVC
├── params.yaml                  # Hyperparamètres et configurations centralisés
├── requirements.txt             # Dépendances Python optimisées
└── README.md                    # Documentation du projet
```

---

## 📋 3. Plan d'Exécution Étape par Étape (De A à Z)

---

### ⚙️ PHASE 0 : Configuration de l'Environnement de Développement
**Objectif** : Mettre en place un environnement léger et propre.

1. **Création de l'environnement virtuel Python** :
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```
2. **Fichier `requirements.txt` (Optimisé pour 8 Go RAM)** :
   ```text
   pandas>=2.0.0
   numpy>=1.24.0
   scikit-learn>=1.3.0
   xgboost>=1.7.0
   dvc>=3.0.0
   mlflow>=2.5.0
   fastapi>=0.100.0
   uvicorn>=0.22.0
   pydantic>=2.0
   evidently>=0.4.0
   shap>=0.42.0
   pytest>=7.4.0
   httpx>=0.24.0
   ```
3. **Initialisation Git & DVC** :
   ```bash
   git init
   dvc init
   ```

---

### 📊 PHASE 1 : Préparation des Données & Versionnement avec DVC
**Objectif** : Structurer le dataset et mettre en place le versionnement DVC (`1. Entrainement` sur le schéma).

1. **Choix du Dataset** :
   - Dataset : *German Credit Data* ou *Give Me Some Credit* (données tabulaires ~10 Mo).
   - Variables clés : Revenu, Ratio d'endettement, Âge, Nombre de crédits en cours, Historique d'impayés, Statut d'emploi.
2. **Création de deux scénarios de données** :
   - **Baseline Data (`credit_train.csv`)** : Données de période économique stable.
   - **Drifted Data (`credit_drifted.csv`)** : Données modifiées artificiellement pour simuler une crise (ex: baisse moyenne des revenus de 20%, hausse du taux de chômage, augmentation des retards de paiement).
3. **Fichier de configuration `params.yaml`** :
   ```yaml
   prepare:
     test_size: 0.2
     random_state: 42
   train:
     n_estimators: 100
     max_depth: 5
     learning_rate: 0.05
     scale_pos_weight: 3.5 # Inbalance Ratio
   ```
4. **Versionnement DVC** :
   ```bash
   dvc add data/raw/credit_train.csv data/raw/credit_drifted.csv
   git add data/raw/.gitignore data/raw/*.dvc
   git commit -m "feat: versioning datasets with DVC"
   ```

---

### 🧪 PHASE 2 : Entraînement, Explicabilité & MLflow Tracking
**Objectif** : Entraîner un modèle performant, sensible au coût et traçable dans MLflow.

1. **Spécificité M2 : Cost-Sensitive Learning** :
   - En crédit, refuser un client solvable (Faux Positif) coûte un manque à gagner $C_{FP}$.
   - Prêter à un client insolvable (Faux Négatif) coûte le capital perdu $C_{FN}$ ($C_{FN} \approx 5 \times C_{FP}$).
   - Métriques d'évaluation : **ROC-AUC**, **PR-AUC**, **Custom Cost Score**, **F1-Score**.
2. **Script `src/train.py` avec MLflow** :
   - Connexion à un serveur MLflow local (`sqlite:///mlflow.db`).
   - Logging automatique des paramètres de `params.yaml`.
   - Logging des métriques et sauvegarde de l'artefact `model.pkl`.
3. **Explicabilité (SHAP Values)** :
   - Génération des valeurs SHAP pour expliquer la décision d'octroi de crédit (crucial pour les exigences réglementaires bancaires GDPR / AI Act).
4. **Commande d'exécution** :
   ```bash
   mlflow ui # accessible sur http://localhost:5000
   python src/train.py
   ```

---

### 🚀 PHASE 3 : Déploiement de l'API REST avec FastAPI
**Objectif** : Exposer le modèle via des endpoints sécurisés et performants (`2. Code` & `FastAPI`).

1. **Validation Pydantic (`app/schemas.py`)** :
   ```python
   from pydantic import BaseModel, Field

   class CreditRequest(BaseModel):
       age: int = Field(..., ge=18, le=100)
       revolving_utilization: float = Field(..., ge=0.0)
       debt_ratio: float = Field(..., ge=0.0)
       monthly_income: float = Field(..., ge=0)
       number_of_open_credit_lines: int = Field(..., ge=0)
       number_real_estate_loans: int = Field(..., ge=0)
       number_of_dependents: int = Field(..., ge=0)

   class CreditResponse(BaseModel):
       default_probability: float
       decision: str # "APPROVED" or "REJECTED"
       risk_level: str # "LOW", "MEDIUM", "HIGH"
   ```
2. **Endpoints FastAPI (`app/main.py`)** :
   - `GET /health` : Vérification du statut de l'API.
   - `POST /predict` : Calcul du score de risque et décision.
   - `POST /evaluate-drift` : Déclenchement à la demande de l'analyse Evidently AI.

---

### 🔍 PHASE 4 : Monitoring de la Dérive avec Evidently AI
**Objectif** : Détecter le Data Drift et le Model Drift (`6. Monitor` & `Evidently AI`).

1. **Script `src/drift_monitor.py`** :
   - Comparaison du dataset de référence (`credit_train.csv`) avec les données de production récentes ou simulées (`credit_drifted.csv`).
   - Calcul des tests statistiques : **Population Stability Index (PSI)**, **Kolmogorov-Smirnov test**.
2. **Génération de Rapports** :
   - Rapport visuel interactif : `reports/data_drift_report.html`.
   - Métriques structurées : `reports/drift_metrics.json`.
3. **Seuil d'alerte** :
   - Si le drift dépasse $20\%$ des variables ou si le PSI $> 0.25$, le système génère un statut `DRIFT_DETECTED` nécessitant un ré-entraînement.

---

### 🐳 PHASE 5 : Docker, CI/CD & Tests Unitaires
**Objectif** : Automatiser la qualité du code et la conteneurisation (`3. CI/CD` & `4. Build`).

1. **Tests avec Pytest (`tests/`)** :
   - `test_data.py` : Vérifie qu'il n'y a pas de valeurs manquantes critiques ou de types invalides.
   - `test_model.py` : Vérifie que le modèle renvoie bien des probabilités entre 0 et 1.
   - `test_api.py` : Teste les endpoints FastAPI avec `httpx.AsyncClient`.
2. **Dockerfile Optimisé (Multi-stage build / Python-slim)** :
   ```dockerfile
   FROM python:3.10-slim

   WORKDIR /app

   RUN apt-get update && apt-get install -y --no-install-recommends \
       build-essential \
       && rm -rf /var/lib/apt/lists/*

   COPY requirements.txt .
   RUN pip install --no-cache-dir -r requirements.txt

   COPY app/ ./app/
   COPY models/ ./models/
   COPY src/ ./src/

   EXPOSE 8000

   CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
   ```
3. **Pipeline GitHub Actions (`.github/workflows/ci_cd.yml`)** :
   - Déclenchement sur chaque `push` ou `pull_request`.
   - Étapes : Linter (`flake8`), Tests (`pytest`), Build image Docker.

---

### 🔄 PHASE 6 : Déploiement Local & Boucle de Feedback
**Objectif** : Mettre en œuvre le cycle complet (`5. Deploy` & Boucle de rétroaction).

1. **Orchestration avec Docker Compose (`docker-compose.yml`)** :
   - Service 1 : API FastAPI (`port 8000`).
   - Service 2 : MLflow UI (`port 5000`).
2. **Simulation d'un cycle complet en démonstration** :
   - **Étape A** : Lancement du modèle en production (`train.py` -> `model.pkl` -> `FastAPI`).
   - **Étape B** : Envoi de requêtes normales -> Prédictions valides.
   - **Étape C** : Injection de données "crise" -> Déclenchement d'Evidently AI.
   - **Étape D** : Détection du Drift -> Alerte + Lancement du script de ré-entraînement (`retrain.py`).

---

## 🎯 Livrables pour la Soutenance Master 2

1. **Code Source & DVC** : Répertoire Git propre avec pipelines DVC fonctionnels.
2. **Interface MLflow** : Capture d'écran ou démo live du suivi des expériences.
3. **Documentation OpenAPI / Swagger** : Interface FastAPI interactive (`http://localhost:8000/docs`).
4. **Rapport HTML Evidently AI** : Démonstration visuelle du Data Drift lors de la soutenance.
5. **Démonstration Docker** : Lancement du projet en une seule commande (`docker-compose up`).

