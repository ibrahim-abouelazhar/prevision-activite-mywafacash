"""Features de retard (lags) et de moyennes glissantes (rolling) par produit.

Rôle (cahier des charges, section 5) : construire les lags et fenêtres
glissantes sur la série de comptages, PAR PRODUIT (aucune fuite entre
produits), avec les listes de lags et de fenêtres lues depuis
config/config.yaml (features.lags_slots, features.rolling_windows), fixées
à l'issue de l'EDA (étape 4.5).
"""

# À porter depuis l'ancien projet / à réécrire pour le multi-produits —
# voir conversation dédiée à l'étape correspondante du plan de travail.
