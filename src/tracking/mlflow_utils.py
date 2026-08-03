"""Utilitaires de tracking MLflow (expériences, runs, artefacts).

Rôle (cahier des charges, section 5) : centraliser l'initialisation de
MLflow (tracking_uri et experiment_name lus depuis config/config.yaml),
l'enregistrement des paramètres, métriques et artefacts de chaque run, avec
une convention de nommage par produit et par modèle.
"""

# À porter depuis l'ancien projet / à réécrire pour le multi-produits —
# voir conversation dédiée à l'étape correspondante du plan de travail.
