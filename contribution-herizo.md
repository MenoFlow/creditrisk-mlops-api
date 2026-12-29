### Contribution d'Améliorations de l'API (Herizo Andria)

### responsabilités

- **Objectif** : Améliorer la robustesse de l'API et de la logique de dérive.
- **Résultat** : Suite de tests complète pour le calcul de dérive (PSI) dans `tests/test_drift.py`, couvrant les cas limites et la détection de dérive.

- **Calcul PSI** : Ajout de tests pour les distributions identiques, décalées, vides, NaN, et les variables discrètes.
- **Robustesse** : Vérification de l'absence de division par zéro, d'infini et de résultats non finis.
- **Détection de dérive** : Tests de `compute_drift` pour les clés, l'ignorance des colonnes non numériques/communes, la détection selon le ratio et les DataFrames vides.

### Détail des tests ajoutés

**`tests/test_drift.py` (nouveau fichier) :**

- `test_psi_identical_discrete_and_continuous_near_zero` : PSI proche de 0 pour distributions identiques.
- `test_psi_shifted_distribution_above_threshold` : PSI > 0.2 pour distribution décalée.
- `test_psi_empty_or_all_nan_returns_zero` : Retourne 0.0 pour série vide ou NaN.
- `test_psi_ignores_mixed_nan` : Ignore les NaN mélangés.
- `test_psi_discrete_category_only_in_production_no_division_by_zero` : Gère catégorie uniquement en production.
- `test_psi_result_finite_nonnegative` : Résultat float fini et >= 0.
- `test_compute_drift_keys` : Vérification des clés retournées.
- `test_compute_drift_ignores_non_numeric_and_uncommon_columns` : Ignore colonnes non numériques/communes.
- `test_compute_drift_identical_no_drift` : Aucune dérive pour DataFrames identiques.
- `test_compute_drift_ratio_threshold_boundary` : Détection selon ratio (juste en dessous/au-dessus).
- `test_compute_drift_empty_or_no_common_numeric` : Cas vide/sans colonne numérique commune.
