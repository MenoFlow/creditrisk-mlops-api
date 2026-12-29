# Guide de Contribution

Ce document décrit les standards et les récentes évolutions du projet Credit Risk Scoring.

## Processus de contribution

Toute contribution doit passer la suite de tests (pytest) avant d'être proposée via une Pull Request.

## Historique des évolutions

### Améliorations de l'API (Zomahefa Ranaivo)

- **Validation des données** : Intégration d'exemples de requêtes (JSON examples) dans les modèles Pydantic pour améliorer la documentation OpenAPI/Swagger.
- **Documentation OpenAPI** : Enrichissement des descriptions de champs pour une meilleure compréhension des entrées de l'API.
- **Tests d'intégration** : Ajout de cas de tests pour la gestion des erreurs de validation (422 Unprocessable Entity) afin de garantir la robustesse des endpoints.Ajout de tests d'intégration sur les limites de données (âge), les types invalides et la vérification complète du endpoint `/health` (couverture de test augmentée à 100% des cas critiques).
