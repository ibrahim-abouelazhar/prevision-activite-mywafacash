"""Modèle LightGBM (gradient boosting) sur les features tabulaires.

Rôle (cahier des charges, section 5) : entraînement LightGBM avec objectif
de comptage (modelisation.objectif = "poisson" dans la config),
hyperparamètres optimisés via Optuna (graine fixée par optuna_seed), en
stratégie multi-produits.
"""

# À porter depuis l'ancien projet / à réécrire pour le multi-produits —
# voir conversation dédiée à l'étape correspondante du plan de travail.
