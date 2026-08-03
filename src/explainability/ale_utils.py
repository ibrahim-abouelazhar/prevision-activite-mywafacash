"""Graphiques ALE (Accumulated Local Effects) pour l'effet marginal des features.

Rôle (cahier des charges, section 5) : tracés ALE (via PyALE) en complément
de SHAP, robustes aux features corrélées (lags/rolling notamment), pour
interpréter l'effet des variables sur les prévisions par produit.
"""

# À porter depuis l'ancien projet / à réécrire pour le multi-produits —
# voir conversation dédiée à l'étape correspondante du plan de travail.
