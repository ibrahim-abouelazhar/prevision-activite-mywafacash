"""Préparation des données pour la modélisation : split temporel train/test.

Rôle (cahier des charges, section 5) : découpage strictement temporel
(train avant / test après la date modelisation.split_train_test_date de la
config, fixée à l'issue de l'EDA), séparation X/y, et garanties contre toute
fuite temporelle, appliqué de façon homogène à tous les produits.
"""

# À porter depuis l'ancien projet / à réécrire pour le multi-produits —
# voir conversation dédiée à l'étape correspondante du plan de travail.
