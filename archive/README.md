# Archive — première version du projet (valeur méthodologique uniquement)

Ces fichiers proviennent de l'ancien projet (`Monitoring_Activity`), construit
d'abord sur **données simulées**, puis sur un **extrait partiel** des données
réelles. Ils sont conservés ici pour leur valeur méthodologique : **aucun
chiffre, résultat ou référentiel issu de ces fichiers ne doit être réutilisé**
dans la version actuelle (multi-produits, données réelles complètes).

| Fichier | Rôle dans la v1 | Pourquoi archivé |
|---|---|---|
| `generate_simulated_data.py` | Générateur de logs de transactions simulés | Le projet repart sur les données réelles de production |
| `aggregate_raw_logs.py` | Agrégation 15 min spécifique au format de l'extrait CTM partiel | Format et périmètre obsolètes — remplacé par `src/data/aggregation.py` (multi-produits, lecture par blocs) |
| `01_eda_simules.ipynb` | EDA sur les données simulées | Données non réelles |
| `02_eda_emission_cash_express.ipynb` | EDA sur l'extrait partiel (mono-produit Émission Cash Express) | Extrait non représentatif — l'EDA sera refaite sur les 29 produits |
