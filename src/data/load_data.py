"""Chargement des données agrégées (data/processed/) pour l'EDA et la modélisation.

Rôle (cahier des charges, section 5) : fournir les fonctions de lecture des
jeux de données intermédiaires produits par l'agrégation (parquet/CSV par
produit et créneau de 15 min), avec typage correct des dates et contrôles de
cohérence de base. Ne lit jamais le fichier brut de 801 Mo directement.
"""

# À porter depuis l'ancien projet / à réécrire pour le multi-produits —
# voir conversation dédiée à l'étape correspondante du plan de travail.
