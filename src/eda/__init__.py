"""Outils d'exploration des donnees (etape 4 du plan de travail).

Ce paquet regroupe les fonctions REUTILISABLES entre les sessions d'EDA
(4a : cible et sparsite ; 4b : decomposition et autocorrelation ; 4c :
calendrier, anomalies et metriques). Les notebooks importent depuis ici et ne
dupliquent aucun calcul.

Aucun module de ce paquet ne lit `data/raw/` : le point d'entree unique est
`data/processed/panel_15min.parquet`.
"""
