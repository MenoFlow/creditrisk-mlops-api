# Guide de Contribution

Ce document décrit les standards et les récentes évolutions du projet Credit Risk Scoring.

## Processus de contribution

Toute contribution doit passer la suite de tests (pytest) avant d'être proposée via une Pull Request.

## Historique des évolutions

### Améliorations de l'API (Zomahefa Ranaivo)

### Rôle et responsabilités

- **Rôle** : QA & Documentation Engineer
- **Objectif** : Améliorer la robustesse de l'API sans toucher à la logique métier.
- **Résultat** : 47 tests passants (8 dans `test_api.py` + 39 dans `test_schemas.py`), couverture de validation complète pour `CreditRequest`.

- **Validation des données** : Intégration d'exemples de requêtes (JSON examples) dans les modèles Pydantic pour améliorer la documentation OpenAPI/Swagger.
- **Documentation OpenAPI** : Enrichissement des descriptions de champs pour une meilleure compréhension des entrées de l'API.
- **Tests d'intégration** : Ajout de cas de tests pour la gestion des erreurs de validation (422 Unprocessable Entity) afin de garantir la robustesse des endpoints.
- **Tests de validation** : Ajout de tests unitaires pour valider les schémas de données (`CreditRequest`) en vérifiant les champs obligatoires, les alias, les bornes valides et invalides, ainsi que la préservation des clés avec `by_alias=True`.

### Détail des tests ajoutés

**`tests/test_api.py` (enrichissement) :**

- `test_health_endpoint` : Vérification du retour 200 et de la présence des clés `status`, `version`, `model_loaded`.
- `test_predict_endpoint_valid_payload` : Test du endpoint `/predict` avec un payload valide, vérification du format de réponse (`default_probability`, `decision`, `risk_level`).
- `test_predict_endpoint_invalid_age` : Test de rejet d'un âge hors plage (< 18) avec code 422.
- `test_predict_endpoint_missing_field` : Test de rejet d'un payload incomplet (champ `AMOUNT` manquant) avec code 422.
- `test_metrics_endpoint_when_no_model` : Test du endpoint `/metrics` sans fichier de métriques (404 attendu).
- `test_drift_report_endpoint_when_no_report` : Test du endpoint `/drift-report` sans rapport généré (404 attendu).
- `test_health_endpoint_details` : Vérification du statut de santé avec gestion des états `OK` et `degraded` (robustesse CI/CD).
- `test_predict_invalid_data_types` : Test de rejet d'un type invalide (chaîne de caractères pour `AGE`) avec code 422.

**`tests/test_schemas.py` (nouveau fichier) :**

- `test_minimal_payload` : Vérification qu'un payload minimal accepte les valeurs par défaut (0 pour les champs binaires).
- `test_alias_population` : Vérification que les alias `RADIO/TV` et `CO-APPLICANT` fonctionnent avec `populate_by_name=True`.
- `test_valid_boundaries` : 39 cas paramétrisés pour tester les bornes valides (AGE=18, 100 ; DURATION=1, 72 ; AMOUNT=0 ; etc.).
- `test_invalid_boundaries` : 9 cas paramétrisés pour tester les bornes invalides (AGE=17, 101 ; DURATION=0, 73 ; AMOUNT=-1 ; etc.).
- `test_missing_required_fields` : Vérification que l'absence d'un champ obligatoire (ex. `AGE`) lève une `ValidationError`.
- `test_model_dump_alias` : Vérification que `model_dump(by_alias=True)` conserve bien les clés `RADIO/TV` et `CO-APPLICANT`.
