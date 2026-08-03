"""API FastAPI de service des prévisions (squelette — étape 11 du plan).

Rôle (cahier des charges, section 5) : exposer les prévisions par produit et
créneau de 15 min via des endpoints REST (ex. /predict, /health), en
chargeant les modèles entraînés depuis models_saved/ (monté en volume dans
le conteneur Docker, jamais copié dans l'image).
"""

# À porter depuis l'ancien projet / à réécrire pour le multi-produits —
# voir conversation dédiée à l'étape 11 du plan de travail.
# Exemple de structure prévue :
# from fastapi import FastAPI
# app = FastAPI(title="MyWafacash — API de prévision d'activité")
