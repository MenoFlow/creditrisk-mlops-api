# 🏦 Credit Risk Scoring & Macroeconomic Drift Monitoring

---

> **Projet MLOps — Master 2 Intelligence Artificielle**  
> Pipeline complet : DVC · Scikit-Learn · XGBoost · MLflow · FastAPI · Evidently AI · Docker · GitHub Actions

> **Contributeur :** Zomahefa Ranaivo (`QA & Documentation Engineer`) — Amélioration de la robustesse des schémas Pydantic, documentation OpenAPI/Swagger, et enrichissement des tests unitaires d'intégration.

---

## 📊 Endpoints de l'API

| Méthode | Endpoint          | Description                             |
| ------- | ----------------- | --------------------------------------- |
| `GET`   | `/health`         | Statut de l'API et du modèle            |
| `POST`  | `/predict`        | Prédiction du risque de crédit          |
| `POST`  | `/evaluate-drift` | Déclenchement de l'analyse Evidently AI |
| `GET`   | `/drift-report`   | Rapport HTML interactif de drift        |
| `GET`   | `/metrics`        | Métriques de performance du modèle      |
| `GET`   | `/drift-metrics`  | Résultats JSON du dernier drift         |

---

## 🏗️ Architecture du Pipeline

```
Données CSV → DVC → data_prep.py → train.py → MLflow
                                      ↓
                                  model.pkl → FastAPI (predict)
                                      ↓
              credit_drifted.csv → drift_monitor.py → Evidently AI Report
                                      ↓
                              GitHub Actions CI/CD → Docker → Déploiement
```

---

## 📂 Arborescence du Projet

```
credit-risk-mlops/
├── .github/workflows/ci_cd.yml   # CI/CD GitHub Actions
├── data/raw/                      # Données (versionnées par DVC)
├── models/                        # Artefacts modèle (model.pkl, scaler.pkl)
├── reports/                       # Rapports (confusion_matrix, roc, shap, drift)
├── src/
│   ├── data_prep.py               # Feature Engineering
│   ├── train.py                   # Entraînement + MLflow
│   ├── evaluate.py                # Métriques + SHAP
│   ├── drift_monitor.py           # Evidently AI
│   └── predict.py                 # Logique d'inférence
├── app/
│   ├── main.py                    # API FastAPI
│   └── schemas.py                 # Schémas Pydantic
├── tests/                         # Tests unitaires pytest
├── Dockerfile                     # Containerisation
├── docker-compose.yml             # Orchestration
├── dvc.yaml                       # Pipeline DVC
└── params.yaml                    # Configuration centralisée
```

---
