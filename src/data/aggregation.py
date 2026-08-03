"""Agrégation du fichier brut MyWafacash.csv en séries par produit × créneau 15 min.

Rôle (cahier des charges, section 5 — étape 3 du plan de travail) : lire le
fichier source de 801 Mo par blocs (chunksize, jamais en mémoire entière),
compter les transactions (1 ligne = 1 transaction, jambes émission/réception
comptées comme deux produits distincts, sans déduplication), filtrer les
produits sous le seuil de 300 lignes (29 produits retenus sur 46), et
produire la grille complète produit × créneau de 15 min (96 slots/jour,
zéros explicites) dans data/processed/.
"""

# À porter depuis l'ancien projet / à réécrire pour le multi-produits —
# voir conversation dédiée à l'étape correspondante du plan de travail
# (étape 3, prochaine conversation).
