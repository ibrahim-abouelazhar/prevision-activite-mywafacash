# MyWafacash — Prévision d'activité transactionnelle

Projet PFA (Wafacash Maroc) : prévision du **nombre de transactions par
créneau de 15 minutes**, en **multi-produits** — 29 produits retenus sur les
46 libellés de service présents dans les données (seuil de 300 lignes sur la
période, fixé avec l'encadrant).

> **Version sur données réelles.** C'est le nouveau départ du projet sur les
> données de production. Le premier prototype (données simulées, puis extrait
> partiel) est conservé dans `archive/` pour sa valeur méthodologique
> uniquement — **aucun chiffre de la v1 n'est à réutiliser**.

## Données sources

- Fichier : `data/raw/MyWafacash.csv` (**jamais versionné**, cf. `.gitignore`)
- 8 884 029 transactions unitaires, **801 Mo**, du 2025-01-01 au 2026-07-27
  (573 jours), 46 libellés de service distincts
- Schéma : `MN_ref_op ; MN_date_op ; MN_id_carte ; Libelle_service_B3G ;
  MN_montant_source_M` (séparateur `;`, UTF-8 avec BOM)
- Règle de comptage (fixée avec l'encadrant) : **1 ligne = 1 transaction**,
  jambes émission/réception d'un même transfert traitées comme deux produits
  distincts, sans déduplication

⚠️ **Contrainte mémoire** : le fichier est trop volumineux pour tenir en
mémoire. Toute lecture se fait **obligatoirement par blocs**
(`chunksize`, paramétré dans `config/config.yaml`). Ne jamais faire de
`pd.read_csv` intégral dessus.

## Arborescence

```
mywafacash_prevision_activite/
├── config/config.yaml        # configuration centrale (toutes les décisions paramétrables)
├── data/
│   ├── raw/                  # MyWafacash.csv (non versionné)
│   ├── processed/            # jeux agrégés produit × créneau 15 min
│   └── calendar/             # référentiels fériés civils/religieux 2025–2026
├── notebooks/                # un notebook par étape du plan (à venir)
├── src/
│   ├── config_loader.py      # chargement/validation de config.yaml
│   ├── data/                 # agrégation par blocs, chargement des données traitées
│   ├── calendar/             # calendrier marocain (fériés, Ramadan)
│   ├── features/             # features temporelles, lags/rolling, assemblage
│   ├── models/               # baseline, Prophet, LightGBM, XGBoost, RNN, Chronos
│   ├── evaluation/           # métriques : MASE (principale), MAE, SMAPE, biais
│   ├── tracking/             # utilitaires MLflow
│   ├── explainability/       # SHAP, ALE
│   └── api/                  # API FastAPI (étape 11)
├── dashboard/                # dashboard Streamlit (étape 11)
├── tests/                    # pytest — fixtures synthétiques UNIQUEMENT
├── models_saved/             # modèles entraînés (non versionnés)
├── reports/figures/          # figures pour le rapport
├── docs/                     # cahier des charges, plan de travail
└── archive/                  # v1 (simulé + extrait partiel) — méthodologie seulement
```

## Installation

```bash
python -m venv venv
venv\Scripts\activate        # Windows (source venv/bin/activate sous Linux/Mac)
pip install -r requirements.txt
```

`torch` et `chronos-forecasting` ne sont pas dans `requirements.txt` : les
entraînements deep learning / Chronos s'exécutent sur **Kaggle GPU**.

## Tests

```bash
pytest tests/
```

Les tests reposent exclusivement sur les fixtures synthétiques de
`tests/conftest.py` — jamais sur le fichier de 801 Mo.
