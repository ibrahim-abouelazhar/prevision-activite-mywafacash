"""Mise en forme des séries en séquences (fenêtres glissantes) pour les RNN.

Rôle (cahier des charges, section 5) : transformation des séries par produit
en tenseurs (fenêtre d'entrée, horizon de sortie) avec normalisation ajustée
sur le train uniquement, pour alimenter rnn_model.py.
"""

# À porter depuis l'ancien projet / à réécrire pour le multi-produits —
# voir conversation dédiée à l'étape correspondante du plan de travail.
