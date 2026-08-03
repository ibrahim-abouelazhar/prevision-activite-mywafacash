"""Modèles récurrents (RNN/LSTM/GRU) pour la prévision séquentielle.

Rôle (cahier des charges, section 5) : architectures récurrentes entraînées
sur les séquences produites par sequence_preparation.py. L'entraînement
s'exécute sur Kaggle GPU (torch n'est volontairement pas dans
requirements.txt) ; ce module contient la définition des architectures et
les utilitaires d'inférence.
"""

# À porter depuis l'ancien projet / à réécrire pour le multi-produits —
# voir conversation dédiée à l'étape correspondante du plan de travail.
