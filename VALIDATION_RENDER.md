# Vérifications de la préparation Render

Vérification locale du 28 décembre 2026, avec Python 3.11 et les versions
de `requirements-prod.txt`. Aucun fichier du preview n'a été modifié.

## Résultats vérifiés

- Les deux CSV sont identiques aux fichiers correspondants de `IA.zip`.
- `pip check` : aucune incompatibilité de dépendances.
- `render.yaml` est valide selon `https://render.com/schema/render.yaml.json`.
- Préparation des données, entraînement avec MLflow Skinny et génération du
  rapport Evidently : réussite dans une copie temporaire du backend.
- `python -m pytest tests -q` : **43 tests réussis**.
- Migrations Alembic sur SQLite exécutées deux fois sans duplication.
- Lancement avec `docker-entrypoint.sh`, SQLite et `PORT=7860` : réussite.
- Vérifiés par requêtes HTTP : `/docs`, santé avec modèle chargé, prédiction
  réelle sur `/api/v1/predict` et `/predict`, idempotence, compteur des prédictions,
  CORS pour `http://localhost:3000`, rejet 422 d'un âge invalide, métriques et
  rapports HTML/JSON disponibles.
- Après ces requêtes : environ **215 Mio de mémoire résidente**, avec un maximum
  mesuré de **225 Mio** pour ce processus (220244 / 230236 ko).

Cette mesure ne couvre ni une forte charge, ni une analyse Evidently à la demande.
Elle ne garantit pas à elle seule le respect permanent de la limite de 512 Mo.

## Non vérifié ici

- Docker est absent de cet environnement : `docker build` et le lancement sous
  la limite stricte `--memory=512m` n'ont pas été exécutés. Les commandes à lancer
  sont dans le README.
- Aucun compte Render n'a été connecté, aucun code n'a été envoyé à GitHub ou
  Render et aucun lien public de déploiement n'a été créé.
- Le frontend n'a pas été déployé ni relié à une API Render publique.

Les fichiers modèle et rapports générés pour les tests restent hors du projet.
Le Dockerfile les recrée à la construction avec les mêmes dépendances que l'API.