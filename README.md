# MyWafacash — Prévision d'activité transactionnelle

Projet PFA (Wafacash Maroc) : prévision du **nombre de transactions à l'horizon
t+1**, en **multi-produits** — les **46 libellés de service** présents dans les
données, aucune exclusion.

> 📌 **Le journal des décisions est la source de vérité du projet.** Toute
> décision de périmètre, d'architecture, de traitement ou d'évaluation y est
> consignée, avec son motif, sa preuve et ce qu'elle remplace. Les décisions ne
> sont pas répétées ailleurs — ce README décrit, il ne décide pas.
> **Document de travail interne, non inclus dans la livraison.**

> **Version sur données réelles.** C'est le nouveau départ du projet sur les
> données de production. Le premier prototype (données simulées, puis extrait
> partiel) est conservé hors livraison pour sa valeur méthodologique
> uniquement — **aucun chiffre de la v1 n'est à réutiliser**.

## Architecture — trois mailles, une seule par produit

La maille temporelle est le paramètre central du projet. À 15 minutes, 25 produits
sur 46 ne portent pas assez d'information pour qu'un modèle fasse mieux que
prédire zéro. Plutôt que de réduire le périmètre, on adapte la résolution à la
densité de chaque série.

| Famille | Produits | Maille | Traitement |
|---|---:|---|---|
| Dense | 13 | `15min` | Modèle global, prédiction directe à t+1 |
| Intermédiaire | 5 | `heure` | Modèle global, prédiction directe |
| Creux | 28 | `jour` | Modèle global, une valeur par jour |
| Batch | 1 | `jour` | Volume modélisé, placement déterministe sur le créneau du lot |

**La restitution est égale à la maille de modélisation** (décision D-003).
Il n'y a pas de couche de désagrégation : une prévision journalière est affichée
au jour. Seule exception, le produit batch `Virement reçu`, placé sur le créneau 17
(04h00) par règle déterministe — ce placement est **exact et connu**, non inféré
d'un profil, ce n'est donc pas une désagrégation.

Le panel à 15 minutes est la source de vérité ; les deux autres mailles en
dérivent par simple somme, avec propagation stricte des valeurs inconnues. Le code
est unique et paramétré par la maille.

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
│   └── api/                  # API Flask de restitution, READ-ONLY
├── dashboard/                # dashboard Flask (relais HTTP vers l'API)
├── tests/                    # pytest — fixtures synthétiques UNIQUEMENT
├── models_saved/             # modèles entraînés (non versionnés)
├── reports/figures/          # figures pour le rapport
└── database/sql/             # DDL des tables de monitoring
```

> Le journal des décisions, les notes de cadrage et l'archive de la v1 sont des
> **documents de travail internes** : ils ne font pas partie du livrable.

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
