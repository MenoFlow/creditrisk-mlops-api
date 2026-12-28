# 🏦 Credit Risk Scoring & Macroeconomic Drift Monitoring

## Déploiement Render gratuit : procédure recommandée

Le Dockerfile entraîne le modèle et prépare les rapports **pendant la construction**.
Le serveur final utilise `requirements-prod.txt`, sans DVC, MLflow, SHAP ni outils
de tests. Le modèle et le scaler sont chargés une seule fois et partagés entre les
endpoints. Evidently reste disponible mais n'est importé que lors d'une analyse.
Les explications SHAP sont nulles dans cette image légère, jamais simulées.

### Envoyer le dossier à GitHub

Créer un dépôt dédié dont la racine est **le contenu de `fullstack/backend/`**.
Ne pas envoyer `.env`, les bases `*.db`, les dossiers d'environnement Python ni
les données privées. Les deux CSV académiques restaurés sont nécessaires à la
construction. Ils sont ignorés par les anciennes règles DVC : dans le dépôt dédié,
les ajouter explicitement avec `git add -f data/raw/credit_train.csv data/raw/credit_drifted.csv`.
Ne publier ces données que si leurs conditions d'utilisation le permettent.

### Configurer Render

1. Créer un **New → Blueprint**, connecter le dépôt et sélectionner `render.yaml`.
2. Vérifier que le service est sur **Free**, pas un forfait payant.
3. Le fichier configure SQLite et les chemins des artefacts. Render fournit `PORT` ;
   le serveur écoute ce port sur `0.0.0.0` (8000 par défaut en local).
4. Ajouter l'adresse réelle du site React à `CORS_ORIGINS`, séparée par une virgule
   de `http://localhost:3000`. Aucun mot de passe n'est nécessaire avec SQLite.
5. Déployer et vérifier `/api/v1/health` : `model_loaded` doit être `true`.
6. Ouvrir `/docs`, tester `POST /api/v1/predict` avec un exemple valide puis vérifier
   que `total_predictions` augmente dans `/api/v1/health`.

Si le dépôt contient tout le projet au lieu du backend seul : configurer le dossier
racine du service sur `fullstack/backend`, puis utiliser son Dockerfile et son
`render.yaml`. Ne pas essayer de lancer Docker Compose sur Render.

### Vérifications locales

Depuis le dossier backend, avec Docker installé :

```bash
docker build -t creditrisk-render .
docker run --rm --memory=512m -p 7860:7860 \
  -e PORT=7860 -e DATABASE_URL=sqlite:////app/creditrisk.db creditrisk-render
# Dans un autre terminal :
curl http://localhost:7860/api/v1/health
# Ouvrir http://localhost:7860/docs
```

Pour les tests avec Python 3.11, utiliser les mêmes dépendances que l'image et préparer
les artefacts avant les tests :

```bash
pip install -r requirements-prod.txt mlflow-skinny==2.17.2 pytest httpx
python src/data_prep.py
python src/train.py
python src/drift_monitor.py
python -m pytest tests
```

### Limites de la démonstration

- Free : 512 Mo de mémoire, mise en veille après 15 minutes sans visite ; ouvrir
  `/api/v1/health` avant la présentation et attendre le réveil.
- SQLite utilise un disque temporaire : les données peuvent disparaître lors des
  redémarrages, redéploiements ou mises en veille. Les migrations recréent les tables.
- Les artefacts intégrés à l'image sont conservés ; pas de réentraînement au réveil.
- Préférer `GET /drift-report` et `GET /drift-metrics` aux analyses Evidently répétées.
  Une analyse à la demande peut dépasser 512 Mo ; les mesures locales ne constituent
  pas une garantie de fonctionnement sous toute charge.
- Démonstration académique uniquement : pas de véritables dossiers clients dans
  ce service public. Les contrôles d'accès doivent être renforcés avant un usage réel.
- Le frontend n'est pas déployé par ce fichier. Pour le brancher, utiliser l'adresse
  Render comme `VITE_MLOPS_API_URL` dans la copie frontend, puis reconstruire celle-ci.

Documentation : https://render.com/docs/blueprint-spec et https://render.com/docs/free.

> **Projet MLOps — Master 2 Intelligence Artificielle**  
> Pipeline complet : DVC · Scikit-Learn · XGBoost · MLflow · FastAPI · Evidently AI · Docker · GitHub Actions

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

## 🚀 Démarrage Rapide

### 1. Installation de l'environnement

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Téléchargement des données

```bash
python src/download_data.py
```

### 3. Pipeline DVC complet (Préparer → Entraîner → Évaluer → Monitorer)

```bash
dvc repro
```

**Ou manuellement étape par étape :**

```bash
python src/data_prep.py       # Préparation des données
python src/train.py           # Entraînement + MLflow
python src/evaluate.py        # Rapports visuels + SHAP
python src/drift_monitor.py   # Analyse Data Drift
```

### 4. Lancement de l'API FastAPI

```bash
uvicorn app.main:app --reload --port 8000
```

Accédez à la documentation interactive : **http://localhost:8000/docs**

### 5. Interface MLflow

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Accédez à : **http://localhost:5000**

### 6. Déploiement Docker Compose

```bash
docker-compose up --build
```

---

## 📊 Endpoints de l'API

| Méthode | Endpoint | Description |
|---------|----------|-------------|
| `GET`   | `/health` | Statut de l'API et du modèle |
| `POST`  | `/predict` | Prédiction du risque de crédit |
| `POST`  | `/evaluate-drift` | Déclenchement de l'analyse Evidently AI |
| `GET`   | `/drift-report` | Rapport HTML interactif de drift |
| `GET`   | `/metrics` | Métriques de performance du modèle |
| `GET`   | `/drift-metrics` | Résultats JSON du dernier drift |

---

## 🧪 Tests

```bash
pytest tests/ -v --tb=short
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

## 🎓 Niveau Master 2

Ce projet couvre les compétences MLOps avancées :

- **Cost-Sensitive Learning** : Intégration des coûts métier bancaires dans l'optimisation du modèle
- **Explicabilité (SHAP)** : Conformité GDPR/AI Act pour les décisions de crédit
- **Data Drift** : Détection statistique (PSI, KS-test) de la dérive macro-économique
- **MLflow** : Traçabilité complète des expériences et versionnement des modèles
- **DVC** : Reproductibilité et versionnement des données et pipelines
- **Docker + CI/CD** : Déploiement industriel automatisé


python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
dvc repro   # Lance tout le pipeline automatiquement
