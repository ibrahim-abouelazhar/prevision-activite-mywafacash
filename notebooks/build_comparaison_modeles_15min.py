"""Genere notebooks/comparaison_modeles_15min.ipynb.

Notebook d'ANALYSE uniquement : aucun entrainement, aucun backtest relance,
aucune ouverture du test final. Ce script ecrit le .ipynb ; il ne calcule rien.
"""

from __future__ import annotations

import json
from pathlib import Path

CHEMIN = Path("notebooks/comparaison_modeles_15min.ipynb")

cells: list[dict] = []


def md(source: str) -> None:
    cells.append(
        {"cell_type": "markdown", "metadata": {}, "source": source.strip().splitlines(keepends=True)}
    )


def code(source: str) -> None:
    cells.append(
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": source.strip().splitlines(keepends=True),
        }
    )


# ============================================================ 1. Titre
md(
    """
# Comparaison des modeles a 15 minutes

**Question centrale.** Parmi tous les modeles et configurations testes a la maille
15 minutes, lequel presente le meilleur compromis *performance / stabilite / biais /
comportement par produit* ?

## Nature de ce notebook

Ce notebook est un notebook **d'analyse**. Il :

- ne lance **aucun entrainement** (`fit`, `train`, ...) ;
- ne **relance aucun backtest** ;
- n'ouvre **jamais** le jeu de test final ;
- se contente de **relire les artefacts deja produits** par les experiences.

Toute valeur affichee provient d'un fichier present dans le depot, et la colonne
`source` de chaque tableau permet de remonter au fichier d'origine.

## Le test final reste scelle

La frontiere du test est `decoupage.date_debut_test = 2026-05-18`. Tout ce qui est
compare ici est mesure sur les 503 jours de developpement
(2025-01-01 -> 2026-05-17). Une verification automatique (section 6) refuse tout
artefact dont une date de validation franchirait cette frontiere, et les artefacts
`evaluation_finale_*` — qui portent, eux, sur le test — sont **explicitement exclus**
du perimetre de chargement.
"""
)

# ============================================================ 2. Contexte
md(
    """
## 2. Contexte experimental

### Protocole de reference : le backtesting a 11 fenetres

- 13 produits denses, maille 15 minutes, horizon t+1 ;
- **11 fenetres glissantes**, 28 jours de validation chacune, pas de 28 jours ;
- entrainement en fenetre extensible, minimum 180 jours ;
- graine 42 ; test final exclu.

### Definition des metriques

Les metriques sont calculees par cellule **(fenetre x produit)** puis **moyennees
sans ponderation** sur les cellules des produits actifs et servis a leur maille
(`actif_en_validation & a_sa_maille`). C'est la regle
`metriques_globales()` de `src/models/run_backtest_objectifs.py:537`.

Cette convention compte : une moyenne non ponderee donne **le meme poids a chaque
produit**, y compris aux petits volumes. Elle est conservee ici telle quelle pour
rester comparable aux rapports du projet, mais elle justifie a elle seule la
section 12 sur les produits a fort volume.

| Metrique | Definition | Sens |
|---|---|---|
| MAE | `mean(abs(prevu - reel))` | en nombre de transactions |
| RMSE | `sqrt(mean((prevu - reel)^2))` | penalise les grosses erreurs |
| MASE | MAE / MAE d'une reference saisonniere | < 1 = mieux que la reference |
| RMSSE | equivalent quadratique du MASE | < 1 = mieux que la reference |
| **biais** | **`mean(prevu - reel)`** | **< 0 = sous-prevision, > 0 = sur-prevision** |

Le biais suit la definition de `src/evaluation/metrics.py:103`. Il n'est **pas**
absolu : c'est un signe, pas une amplitude d'erreur.

### Les trois campagnes experimentales

Les 8 modeles n'ont pas tous tourne dans la meme campagne. C'est le point
methodologique determinant de ce notebook, et il conditionne la colonne
`comparabilite` :

| Campagne | Modeles | Protocole | Artefacts |
|---|---|---|---|
| **Etape 10** — lois | LightGBM Poisson, Tweedie 1.3 | 11 fenetres | `backtest_*.csv`, `biais_analysis.csv` |
| **Etape 11** — amelioration | Poisson, Tweedie 1.1/1.3/1.5/1.7, XGBoost | 11 fenetres | `amelioration_15min_synthese.csv` (**global seulement**) |
| **Etape 12** — implementations | LightGBM, CatBoost, HistGB | 11 fenetres | `comparaison_modeles_*.csv` |

Trois consequences, toutes assumees explicitement :

0. **Les etapes 10 et 11 partagent une meme execution** pour Poisson et Tweedie 1.3 :
   leurs metriques y sont identiques jusqu'a la derniere decimale. Ces deux modeles
   ne sont donc comptes qu'une fois, et les challengers propres a l'etape 11 se
   comparent a la reference de l'etape 10.
1. **Tweedie 1.1 / 1.5 / 1.7 et XGBoost n'ont qu'un resultat global.** L'etape 11
   n'a exporte qu'une synthese ; il n'existe **aucun** detail par fenetre ni par
   produit pour ces quatre modeles. Les sections 9 et 10 les affichent donc en
   « non disponible » plutot que de reconstituer des chiffres.
2. **LightGBM Poisson apparait avec deux MAE differents** (2.4027 a l'etape 10/11,
   2.4218 a l'etape 12). Ce n'est pas une erreur : c'est une divergence documentee,
   instruite en section 6.
3. Chaque campagne compare ses modeles **en interne, dans une meme execution**. Les
   deltas intra-campagne sont solides ; les comparaisons inter-campagnes sont a
   traiter avec la reserve indiquee.
"""
)

# ============================================================ 3. Imports
md("## 3. Imports")

code(
    '''
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

pd.set_option("display.max_columns", 60)
pd.set_option("display.width", 200)
pd.set_option("display.float_format", lambda v: f"{v:,.4f}")

RACINE = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
PROCESSED = RACINE / "data" / "processed"
REPORTS = RACINE / "reports"
REFERENCE = RACINE / "data" / "reference"

# Modele de reference de tout le notebook
REF = "LightGBM Poisson"

# Frontiere du test final : rien de ce qui est charge ne doit la franchir.
DATE_DEBUT_TEST = pd.Timestamp("2026-05-18")

plt.rcParams.update({
    "figure.dpi": 110,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
})
print(f"Racine du projet : {RACINE}")
'''
)

# ============================================================ 4. Artefacts
md(
    """
## 4. Localisation des artefacts

On declare ici **tous** les fichiers de resultats, avec ce qu'ils contiennent et la
campagne dont ils proviennent. Un fichier absent n'est pas une erreur : il est
signale et le notebook continue (c'est ce qui permettra d'ajouter DeepAR plus tard).

Les fichiers `evaluation_finale_*` existent dans le depot mais **ne sont
volontairement pas declares** : ils portent sur le test final scelle.
"""
)

code(
    '''
ARTEFACTS = {
    # --- Etape 10 : lois (11 fenetres) ---
    "etape10_synthese": (PROCESSED / "backtest_synthese.csv",
        "Synthese globale Poisson vs Tweedie 1.3"),
    "etape10_fenetre": (PROCESSED / "backtest_par_fenetre.csv",
        "Poisson / Tweedie 1.3 par fenetre"),
    "etape10_produit": (PROCESSED / "backtest_par_produit.csv",
        "Poisson / Tweedie 1.3 par produit"),
    "etape10_cellules": (REPORTS / "biais_analysis.csv",
        "Detail (fenetre x produit) Poisson et Tweedie 1.3 - source cellulaire"),
    # --- Etape 11 : amelioration (11 fenetres, GLOBAL SEULEMENT) ---
    "etape11_synthese": (REPORTS / "amelioration_15min_synthese.csv",
        "Tweedie 1.1/1.3/1.5/1.7 + XGBoost - global uniquement"),
    # --- Etape 12 : implementations (11 fenetres) ---
    "etape12_synthese": (PROCESSED / "comparaison_modeles_synthese.csv",
        "LightGBM / CatBoost / HistGB - synthese"),
    "etape12_fenetre": (PROCESSED / "comparaison_modeles_par_fenetre.csv",
        "LightGBM / CatBoost / HistGB par fenetre"),
    "etape12_produit": (PROCESSED / "comparaison_modeles_par_produit.csv",
        "CatBoost / HistGB vs LightGBM par produit"),
    "etape12_biais_produit": (PROCESSED / "comparaison_modeles_biais_produit.csv",
        "Biais par produit + volumes moyens"),
    "etape12_cellules": (PROCESSED / "comparaison_modeles_detail.csv",
        "Detail (fenetre x produit) des 3 implementations - source cellulaire"),
    # --- Reference figee ---
    "reference_fenetre": (REFERENCE / "lightgbm_poisson_15min_par_fenetre.csv",
        "LightGBM Poisson fige par fenetre (etape 10)"),
    "reference_produit": (REFERENCE / "lightgbm_poisson_15min_par_produit.csv",
        "LightGBM Poisson fige par produit (etape 10)"),
    # --- DeepAR : emplacement reserve, aucun fichier attendu a ce stade ---
    "deepar_synthese": (PROCESSED / "deepar_15min_synthese.csv",
        "DeepAR - synthese (en attente)"),
    "deepar_fenetre": (PROCESSED / "deepar_15min_par_fenetre.csv",
        "DeepAR - par fenetre (en attente)"),
    "deepar_produit": (PROCESSED / "deepar_15min_par_produit.csv",
        "DeepAR - par produit (en attente)"),
}

inventaire = pd.DataFrame(
    [
        {
            "cle": cle,
            "fichier": chemin.relative_to(RACINE).as_posix(),
            "contenu": desc,
            "present": chemin.exists(),
            "lignes": sum(1 for _ in chemin.open(encoding="utf-8")) - 1 if chemin.exists() else 0,
        }
        for cle, (chemin, desc) in ARTEFACTS.items()
    ]
)
inventaire
'''
)

code(
    '''
def charger(cle: str) -> pd.DataFrame | None:
    """Lit un artefact declare. Retourne None s'il est absent (jamais d'exception)."""
    chemin, _ = ARTEFACTS[cle]
    if not chemin.exists():
        print(f"[absent] {cle} -> {chemin.name}")
        return None
    return pd.read_csv(chemin)


manquants = inventaire.loc[~inventaire["present"], "cle"].tolist()
print(f"Artefacts presents  : {int(inventaire['present'].sum())}/{len(inventaire)}")
print(f"Artefacts absents   : {manquants if manquants else 'aucun'}")
'''
)

# ============================================================ 5. Chargement
md(
    """
## 5. Chargement des resultats

### Nommage unifie

Chaque campagne nomme ses modeles differemment (`poisson`, `lightgbm_poisson`,
`Poisson`). On les ramene a un libelle unique pour pouvoir les rapprocher, en
gardant systematiquement la campagne d'origine.
"""
)

code(
    '''
# Libelle unifie <- (campagne, nom brut)
NOMS = {
    "poisson": "LightGBM Poisson",
    "lightgbm_poisson": "LightGBM Poisson",
    "Poisson": "LightGBM Poisson",
    "tweedie_1.1": "LightGBM Tweedie 1.1",
    "Tweedie 1.1": "LightGBM Tweedie 1.1",
    "tweedie_1.3": "LightGBM Tweedie 1.3",
    "Tweedie 1.3": "LightGBM Tweedie 1.3",
    "tweedie_1.5": "LightGBM Tweedie 1.5",
    "Tweedie 1.5": "LightGBM Tweedie 1.5",
    "tweedie_1.7": "LightGBM Tweedie 1.7",
    "Tweedie 1.7": "LightGBM Tweedie 1.7",
    "xgboost": "XGBoost Poisson",
    "Xgboost": "XGBoost Poisson",
    "catboost_poisson": "CatBoost Poisson",
    "histgb_poisson": "HistGradientBoosting Poisson",
    "deepar": "DeepAR",
}

# Ordre d'affichage stable dans tous les tableaux et graphiques
ORDRE_MODELES = [
    "LightGBM Poisson",
    "LightGBM Tweedie 1.1",
    "LightGBM Tweedie 1.3",
    "LightGBM Tweedie 1.5",
    "LightGBM Tweedie 1.7",
    "XGBoost Poisson",
    "CatBoost Poisson",
    "HistGradientBoosting Poisson",
    "DeepAR",
]

METRIQUES = ["mae", "mase", "rmsse", "rmse", "biais"]


def unifier(nom: str) -> str:
    return NOMS.get(str(nom).strip(), str(nom))
'''
)

md(
    """
### Couche cellulaire (fenetre x produit)

Deux campagnes ont exporte leur detail au niveau de la cellule. C'est la source la
plus fiable du notebook : toutes les autres agregations peuvent en etre
**recalculees et verifiees** (section 6).

`biais_analysis.csv` couvre Poisson et Tweedie 1.3 ; `comparaison_modeles_detail.csv`
couvre les trois implementations. On les empile en appliquant le meme filtre
`actif_en_validation & a_sa_maille` que le pipeline.
"""
)

code(
    '''
def _cellules(df: pd.DataFrame | None, col_modele: str, campagne: str, source: str):
    if df is None:
        return None
    d = df[df["actif_en_validation"] & df["a_sa_maille"]].copy()
    d["modele"] = d[col_modele].map(unifier)
    d["campagne"] = campagne
    d["source"] = source
    garder = ["campagne", "source", "modele", "fenetre", "produit",
              "n_evalues", "volume_reel", *METRIQUES]
    return d[[c for c in garder if c in d.columns]]


_c10 = _cellules(charger("etape10_cellules"), "objectif", "etape10",
                 "reports/biais_analysis.csv")
_c12 = _cellules(charger("etape12_cellules"), "modele", "etape12",
                 "data/processed/comparaison_modeles_detail.csv")

cellules = pd.concat([x for x in (_c10, _c12) if x is not None], ignore_index=True)

print("Couche cellulaire (fenetre x produit) :")
print(cellules.groupby(["campagne", "modele"]).size().rename("cellules").to_frame())
'''
)

md(
    """
### Modeles sans detail cellulaire

Tweedie 1.1 / 1.5 / 1.7 et XGBoost n'existent qu'au niveau global. On les charge
depuis la synthese de l'etape 11, **sans** chercher a leur inventer un detail.
"""
)

code(
    '''
_e11 = charger("etape11_synthese")

RENOMMAGE_E11 = {
    "Modèle": "modele", "MAE": "mae", "MASE": "mase", "RMSSE": "rmsse",
    "RMSE": "rmse", "Biais": "biais", "Fenêtres gagnées": "n_fenetres_gagnees",
    "Signal/Bruit": "signal_sur_bruit", "Produits améliorés": "produits_ameliores",
    "Produits dégradés": "produits_degrades",
}

if _e11 is not None:
    etape11 = _e11.rename(columns=RENOMMAGE_E11)
    etape11["modele"] = etape11["modele"].map(unifier)
    for c in ["n_fenetres_gagnees", "signal_sur_bruit",
              "produits_ameliores", "produits_degrades"]:
        etape11[c] = pd.to_numeric(etape11[c].replace("-", np.nan), errors="coerce")
    etape11["campagne"] = "etape11"
    etape11["source"] = "reports/amelioration_15min_synthese.csv"
else:
    etape11 = pd.DataFrame()

etape11
'''
)

md(
    """
### `load_model_results` — le point d'extension pour DeepAR

Cette fonction est le seul endroit a toucher pour integrer un modele
supplementaire. Elle cherche les artefacts declares dans `ARTEFACTS` et renvoie
`None` proprement quand ils n'existent pas — c'est le cas de DeepAR aujourd'hui.

Lorsque les resultats DeepAR seront produits, il suffira de deposer les trois CSV
aux chemins deja declares (`deepar_15min_*.csv`), avec les colonnes usuelles
(`fenetre`, `produit`, `mae`, `mase`, `rmsse`, `rmse`, `biais`) : **aucune cellule
de ce notebook n'aura a etre reecrite**.
"""
)

code(
    '''
def load_model_results(modele: str, niveau: str = "synthese") -> pd.DataFrame | None:
    """Resultats d'un modele a un niveau donne : 'synthese', 'fenetre' ou 'produit'.

    Retourne None si l'artefact n'existe pas encore. N'invente jamais de valeur.
    """
    if modele == "DeepAR":
        df = charger(f"deepar_{niveau}")
        if df is None:
            return None
        df["modele"] = "DeepAR"
        df["campagne"] = "deepar"
        df["source"] = ARTEFACTS[f"deepar_{niveau}"][0].name
        return df

    if niveau in ("fenetre", "produit"):
        cle = "produit" if niveau == "produit" else "fenetre"
        sous = cellules[cellules["modele"] == modele]
        if sous.empty:
            return None
        return sous.groupby([cle, "modele", "campagne", "source"], as_index=False)[
            METRIQUES].mean()

    sous = cellules[cellules["modele"] == modele]
    if not sous.empty:
        return sous.groupby(["modele", "campagne", "source"], as_index=False)[
            METRIQUES].mean()
    if not etape11.empty and modele in set(etape11["modele"]):
        return etape11[etape11["modele"] == modele]
    return None


# Etat de disponibilite, modele par modele
disponibilite = pd.DataFrame([
    {
        "modele": m,
        "synthese": load_model_results(m, "synthese") is not None,
        "par_fenetre": load_model_results(m, "fenetre") is not None,
        "par_produit": load_model_results(m, "produit") is not None,
    }
    for m in ORDRE_MODELES
])
disponibilite["statut"] = np.where(
    disponibilite["synthese"],
    np.where(disponibilite["par_fenetre"], "complet", "global seulement"),
    "En attente",
)
disponibilite
'''
)

# ============================================================ 6. Coherence
md(
    """
## 6. Verification de coherence

Quatre controles, dans cet ordre :

1. **Le test final n'a pas ete ouvert** — aucune date de validation >= 2026-05-18.
2. **Les agregats du projet se reconstruisent** depuis la couche cellulaire.
3. **Les divergences entre campagnes** sont identifiees et attribuees a un fichier.
4. **Les valeurs de controle** fournies hors notebook sont confrontees aux artefacts.
"""
)

md("### 6.1 Le test final est-il reste scelle ?")

code(
    '''
controles_test = []

for cle in ["etape10_fenetre", "etape12_fenetre"]:
    df = charger(cle)
    if df is None:
        continue
    fin = pd.to_datetime(df["fin_validation"]).max()
    controles_test.append({
        "artefact": ARTEFACTS[cle][0].name,
        "fin_validation_max": fin.date(),
        "franchit_le_test": bool(fin >= DATE_DEBUT_TEST),
    })

controles_test = pd.DataFrame(controles_test)
fuite = controles_test["franchit_le_test"].any() if not controles_test.empty else False

print(controles_test.to_string(index=False))
print()
if fuite:
    raise RuntimeError("FUITE DE TEST : un artefact depasse 2026-05-18. Analyse interrompue.")
print(f"OK - toutes les validations s'arretent avant {DATE_DEBUT_TEST.date()}.")
print("Les artefacts 'evaluation_finale_*' (test final) ne sont pas charges par ce notebook.")
'''
)

md(
    """
Les onze fenetres s'arretent au 2026-05-17, soit la veille de la frontiere. Le test
final n'est ni lu, ni recalcule, ni utilise pour departager les modeles.
"""
)

md(
    """
### 6.2 Les agregats se reconstruisent-ils ?

On recalcule les metriques globales depuis les cellules et on les confronte aux
syntheses publiees par le pipeline. Un ecart nul confirme que la regle d'agregation
retenue ici (moyenne non ponderee sur les cellules actives) est bien celle du projet.
"""
)

code(
    '''
recalcul = cellules.groupby(["campagne", "modele"], as_index=False)[METRIQUES].mean()

publie = []
s10 = charger("etape10_synthese")
if s10 is not None:
    t = s10.copy()
    t["modele"] = t["objectif"].map(unifier)
    t["campagne"] = "etape10"
    publie.append(t[["campagne", "modele", *METRIQUES]])
s12 = charger("etape12_synthese")
if s12 is not None:
    t = s12.copy()
    t["modele"] = t["modele"].map(unifier)
    t["campagne"] = "etape12"
    publie.append(t[["campagne", "modele", *METRIQUES]])
publie = pd.concat(publie, ignore_index=True)

verif = recalcul.merge(publie, on=["campagne", "modele"], suffixes=("_recalcule", "_publie"))
for m in METRIQUES:
    verif[f"ecart_{m}"] = (verif[f"{m}_recalcule"] - verif[f"{m}_publie"]).abs()

ecart_max = verif[[f"ecart_{m}" for m in METRIQUES]].to_numpy().max()
print(f"Ecart maximum recalcule vs publie : {ecart_max:.2e}")
print("=> La regle d'agregation du notebook reproduit exactement celle du pipeline."
      if ecart_max < 1e-3 else "=> ATTENTION : divergence d'agregation, a instruire.")
verif[["campagne", "modele"] + [f"ecart_{m}" for m in METRIQUES]]
'''
)

md(
    """
### 6.3 Divergence documentee : LightGBM Poisson mesure deux fois

LightGBM Poisson a tourne dans **deux campagnes distinctes**. Les deux chiffres sont
conserves, aucun n'est choisi silencieusement.
"""
)

code(
    '''
divergence = recalcul[recalcul["modele"] == REF].copy()
divergence["source"] = divergence["campagne"].map({
    "etape10": "reports/biais_analysis.csv",
    "etape12": "data/processed/comparaison_modeles_detail.csv",
})
display(divergence[["campagne", "source", *METRIQUES]])

mae10 = float(divergence.loc[divergence.campagne == "etape10", "mae"].iloc[0])
mae12 = float(divergence.loc[divergence.campagne == "etape12", "mae"].iloc[0])
print(f"\\nMAE etape 10 : {mae10:.4f}")
print(f"MAE etape 12 : {mae12:.4f}")
print(f"Ecart        : {mae12 - mae10:+.4f} ({(mae12 / mae10 - 1) * 100:+.2f} %)")
'''
)

md(
    """
**Analyse de la divergence** (instruite dans `reports/comparaison_modeles_15min.md`,
section « Pourquoi le MAE LightGBM vaut 2,4218 et non 2,4027 ») :

- le modele est le meme — memes iterations retenues sur les 11 fenetres (1308, 885,
  686, 411, 705, 889, 416, 2111, 182, 1135, 1599), memes variables, meme perimetre ;
- l'ecart se concentre sur **deux fenetres** : la 8 (-0,096) et surtout la **9**
  (+0,294) ; les neuf autres sont a 0,003 pres ;
- la fenetre 9 est celle ou LightGBM ne retient que **182 iterations** — le pli le
  moins converge, donc le plus sensible au non-determinisme d'execution de LightGBM
  (ordonnancement multi-thread lors de la construction des histogrammes) ;
- +0,78 % represente **0,04 ecart-type** de la dispersion inter-fenetres, soit deux
  ordres de grandeur sous les ecarts mesures a l'etape 12 (-4,45 % et -10,73 %).

**Consequence pratique retenue dans ce notebook.** Chaque challenger est compare a la
reference **de sa propre campagne**, jamais a celle d'une autre execution. C'est ce
que fait la section 8, et c'est ce qui rend les deltas interpretables malgre la
divergence.
"""
)

md(
    """
### 6.4 Confrontation aux valeurs de controle

Des valeurs de controle ont ete fournies hors notebook. Elles ne sont **pas** ecrites
en dur dans les calculs : elles servent uniquement de garde-fou. Toute difference est
signalee, et c'est l'artefact qui fait foi.
"""
)

code(
    '''
CONTROLES = {
    "LightGBM Poisson": 2.4027,
    "LightGBM Tweedie 1.3": 2.3660,
    "XGBoost Poisson": 2.5461,
    "CatBoost Poisson": 2.5294,
    "HistGradientBoosting Poisson": 2.6816,
}

lignes = []
for modele, attendu in CONTROLES.items():
    obtenus = recalcul.loc[recalcul["modele"] == modele, ["campagne", "mae"]]
    if obtenus.empty and not etape11.empty:
        e = etape11.loc[etape11["modele"] == modele, "mae"]
        if not e.empty:
            obtenus = pd.DataFrame({"campagne": ["etape11"], "mae": [float(e.iloc[0])]})
    for _, r in obtenus.iterrows():
        lignes.append({
            "modele": modele, "campagne": r["campagne"],
            "mae_artefact": round(float(r["mae"]), 4),
            "mae_controle": attendu,
            "ecart": round(float(r["mae"]) - attendu, 4),
            "concordant": abs(float(r["mae"]) - attendu) < 5e-4,
        })

controle = pd.DataFrame(lignes)
display(controle)

discordants = controle[~controle["concordant"]]
if discordants.empty:
    print("Toutes les valeurs de controle sont retrouvees dans les artefacts.")
else:
    print("Ecarts a signaler (l'artefact fait foi, la valeur de controle n'est pas imposee) :")
    for _, r in discordants.iterrows():
        print(f"  - {r['modele']} [{r['campagne']}] : artefact {r['mae_artefact']} "
              f"vs controle {r['mae_controle']} (ecart {r['ecart']:+.4f})")
'''
)

md(
    """
Le seul ecart attendu ici est celui de LightGBM Poisson mesure a l'etape 12 (2,4218
contre une valeur de controle de 2,4027) : c'est exactement la divergence instruite
en 6.3, et non une incoherence nouvelle. Les quatre autres valeurs de controle sont
retrouvees a l'identique dans les artefacts.
"""
)

# ============================================================ 7. Tableau global
md(
    """
## 7. Tableau global

Le tableau principal rassemble les 8 modeles testes, plus l'emplacement DeepAR.

La colonne **`comparabilite`** est la cle de lecture :

- **comparable directement** — meme campagne que la reference LightGBM Poisson a
  laquelle le modele est oppose, meme execution, memes fenetres ;
- **comparable avec reserve** — meme protocole (11 fenetres, memes dates) mais
  execution differente, donc soumis a la variabilite d'execution decrite en 6.3 ;
- **non comparable** — protocole different ou resultats absents.
"""
)

code(
    '''
def comparabilite(modele: str, campagne: str) -> tuple[str, str]:
    if campagne == "etape12":
        return ("comparable directement",
                "Meme execution que la reference LightGBM de l'etape 12.")
    if campagne == "etape10":
        return ("comparable directement",
                "Meme execution que la reference LightGBM de l'etape 10.")
    if campagne == "etape11":
        return ("comparable avec reserve",
                "Meme protocole 11 fenetres, mais execution distincte et "
                "detail par fenetre/produit non exporte.")
    return ("non comparable", "Resultats absents.")


blocs = []

# Campagnes disposant du detail cellulaire.
# Agregation = moyenne NON PONDEREE sur les cellules (fenetre x produit), soit la
# regle exacte de metriques_globales() (run_backtest_objectifs.py:537). Le panel
# etant legerement desequilibre (un produit n'est actif que sur 10 des 11 fenetres),
# une moyenne de moyennes par fenetre donnerait un resultat different — d'ou la
# moyenne a plat, verifiee en section 6.2.
for (campagne, modele), g in cellules.groupby(["campagne", "modele"]):
    statut, motif = comparabilite(modele, campagne)
    blocs.append({
        "modele": modele, "campagne": campagne,
        "objectif": "Poisson" if "Poisson" in modele else modele.split()[-2] + " " + modele.split()[-1],
        **{m: g[m].mean() for m in METRIQUES},
        "n_fenetres": int(g["fenetre"].nunique()),
        "comparabilite": statut, "motif_comparabilite": motif,
        "source": g["source"].iloc[0],
    })

# Campagne globale seulement.
# Poisson et Tweedie 1.3 figurent aussi dans la synthese de l'etape 11, avec des
# valeurs identiques a l'etape 10 jusqu'a la derniere decimale : les deux campagnes
# exploitent la meme execution pour ces deux modeles. On ne les dedouble donc pas —
# seuls les modeles propres a l'etape 11 (Tweedie 1.1/1.5/1.7, XGBoost) sont ajoutes.
if not etape11.empty:
    deja = {b["modele"] for b in blocs}
    for _, r in etape11.iterrows():
        if r["modele"] in deja:
            continue
        statut, motif = comparabilite(r["modele"], "etape11")
        blocs.append({
            "modele": r["modele"], "campagne": "etape11",
            "objectif": "Poisson" if "Poisson" in r["modele"] else " ".join(r["modele"].split()[-2:]),
            **{m: r.get(m, np.nan) for m in METRIQUES},
            "n_fenetres": 11,
            "n_fenetres_gagnees": r.get("n_fenetres_gagnees", np.nan),
            "signal_sur_bruit": r.get("signal_sur_bruit", np.nan),
            "produits_ameliores": r.get("produits_ameliores", np.nan),
            "produits_degrades": r.get("produits_degrades", np.nan),
            "comparabilite": statut, "motif_comparabilite": motif,
            "source": r["source"],
        })

global_df = pd.DataFrame(blocs)

# Enrichissement depuis les syntheses publiees (fenetres gagnees/perdues, S/B)
if s12 is not None:
    e = s12.copy()
    e["modele"] = e["modele"].map(unifier)
    e["campagne"] = "etape12"
    cols = ["n_fenetres_gagnees", "n_fenetres_perdues", "signal_sur_bruit"]
    global_df = global_df.merge(
        e[["modele", "campagne", *cols]], on=["modele", "campagne"],
        how="left", suffixes=("", "_e12"))
    for c in cols:
        if f"{c}_e12" in global_df:
            global_df[c] = global_df[c].fillna(global_df.pop(f"{c}_e12"))
if s10 is not None:
    e = s10.copy()
    e["modele"] = e["objectif"].map(unifier)
    e["campagne"] = "etape10"
    cols = [c for c in ["n_fenetres_gagnees", "n_fenetres_perdues", "signal_sur_bruit"]
            if c in e.columns]
    global_df = global_df.merge(
        e[["modele", "campagne", *cols]], on=["modele", "campagne"],
        how="left", suffixes=("", "_e10"))
    for c in cols:
        if f"{c}_e10" in global_df:
            global_df[c] = global_df[c].fillna(global_df.pop(f"{c}_e10"))

# Produits ameliores / egalises / degrades (etape 12)
p12 = charger("etape12_produit")
if p12 is not None:
    p12["modele"] = p12["modele"].map(unifier)
    verdicts = (p12.groupby(["modele", "verdict"]).size().unstack(fill_value=0)
                .rename(columns={"ameliore": "produits_ameliores",
                                 "egalise": "produits_egalises",
                                 "degrade": "produits_degrades"}))
    for c in ["produits_ameliores", "produits_egalises", "produits_degrades"]:
        if c not in verdicts:
            verdicts[c] = 0
    verdicts = verdicts.reset_index()
    verdicts["campagne"] = "etape12"
    global_df = global_df.merge(verdicts, on=["modele", "campagne"],
                                how="left", suffixes=("", "_v"))
    for c in ["produits_ameliores", "produits_egalises", "produits_degrades"]:
        if f"{c}_v" in global_df:
            global_df[c] = global_df[c].fillna(global_df.pop(f"{c}_v"))

# Produits ameliores / egalises / degrades, recalcules depuis les cellules pour les
# modeles qui en disposent (etape 10 et 12). Un produit est "egalise" si l'ecart de
# MAE reste sous 1 % — le seuil de gain negligeable de la section 14.
_ref_prod = (cellules[cellules["modele"] == REF]
             .groupby(["campagne", "produit"], as_index=False)["mae"].mean()
             .rename(columns={"mae": "mae_ref"}))
_cmp_prod = (cellules[cellules["modele"] != REF]
             .groupby(["campagne", "modele", "produit"], as_index=False)["mae"].mean()
             .merge(_ref_prod, on=["campagne", "produit"], how="left"))
if not _cmp_prod.empty:
    _cmp_prod["ecart_pct"] = (_cmp_prod["mae"] - _cmp_prod["mae_ref"]) / _cmp_prod["mae_ref"] * 100
    _cmp_prod["verdict"] = np.select(
        [_cmp_prod["ecart_pct"] < -1, _cmp_prod["ecart_pct"] > 1],
        ["produits_ameliores", "produits_degrades"], "produits_egalises")
    _v = (_cmp_prod.groupby(["modele", "campagne", "verdict"]).size()
          .unstack(fill_value=0).reset_index())
    for c in ["produits_ameliores", "produits_egalises", "produits_degrades"]:
        if c not in _v:
            _v[c] = 0
    global_df = global_df.merge(_v, on=["modele", "campagne"], how="left",
                                suffixes=("", "_c"))
    for c in ["produits_ameliores", "produits_egalises", "produits_degrades"]:
        if f"{c}_c" in global_df:
            global_df[c] = global_df[c].fillna(global_df.pop(f"{c}_c"))

# DeepAR : ligne d'attente, aucune valeur inventee
if load_model_results("DeepAR", "synthese") is None:
    global_df = pd.concat([global_df, pd.DataFrame([{
        "modele": "DeepAR", "campagne": "-", "objectif": "En attente",
        **{m: np.nan for m in METRIQUES},
        "n_fenetres": np.nan,
        "comparabilite": "non comparable",
        "motif_comparabilite": "Resultats non encore produits.",
        "source": "En attente",
    }])], ignore_index=True)

COLONNES_GLOBAL = [
    "modele", "campagne", "objectif", *METRIQUES,
    "n_fenetres_gagnees", "n_fenetres_perdues",
    "produits_ameliores", "produits_egalises", "produits_degrades",
    "signal_sur_bruit", "n_fenetres", "comparabilite", "source",
]
for c in COLONNES_GLOBAL:
    if c not in global_df:
        global_df[c] = np.nan

global_df["_ordre"] = global_df["modele"].map({m: i for i, m in enumerate(ORDRE_MODELES)})
global_df = global_df.sort_values(["_ordre", "campagne"]).drop(columns="_ordre")
global_df = global_df[COLONNES_GLOBAL + ["motif_comparabilite"]].reset_index(drop=True)

global_df[COLONNES_GLOBAL]
'''
)

md(
    """
**Lecture du tableau.** LightGBM Poisson apparait deux fois — une ligne par campagne,
conformement a la divergence instruite en 6.3. Les valeurs manquantes (`NaN`)
correspondent a des metriques reellement absentes des artefacts : elles ne sont ni
deduites d'une autre metrique, ni recopiees d'une campagne voisine.

Le tableau est triable : `global_df.sort_values("mae")` classe par erreur croissante.
"""
)

code(
    '''
# Exemple de tri : par MAE croissant, modeles disponibles uniquement
global_df.dropna(subset=["mae"]).sort_values("mae")[
    ["modele", "campagne", "mae", "mase", "rmsse", "rmse", "biais", "comparabilite"]
]
'''
)

md(
    """
### Motifs de comparabilite, en clair
"""
)

code('''global_df[["modele", "campagne", "comparabilite", "motif_comparabilite"]]''')

# ============================================================ 8. Ecarts
md(
    """
## 8. Ecarts vs LightGBM Poisson

LightGBM Poisson est le modele de reference. Chaque challenger est compare a la
reference **de sa propre campagne** — c'est la consequence directe de la divergence
instruite en 6.3.

**Convention pour les erreurs** (MAE, MASE, RMSSE, RMSE) :

- **negatif = amelioration** de l'erreur ;
- **positif = degradation**.

**Le biais ne suit pas cette convention.** Le biais est une grandeur *signee* : le
reduire n'a de sens que par rapport a **zero**. On publie donc trois colonnes
distinctes — l'ecart brut, la distance a zero de chaque modele, et la variation de
cette distance. C'est cette derniere qui dit si le biais s'ameliore ou empire.
"""
)

code(
    '''
references = (global_df[global_df["modele"] == REF]
              .set_index("campagne")[METRIQUES])

# L'etape 11 partage l'execution de l'etape 10 pour la reference (valeurs
# identiques a la derniere decimale) : ses challengers s'y comparent donc.
REFERENCE_DE = {"etape10": "etape10", "etape11": "etape10", "etape12": "etape12"}

ecarts = []
for _, r in global_df.iterrows():
    campagne_ref = REFERENCE_DE.get(r["campagne"])
    if r["modele"] == REF or campagne_ref not in references.index:
        continue
    if pd.isna(r["mae"]):
        continue
    base = references.loc[campagne_ref]
    ligne = {"modele": r["modele"], "campagne": r["campagne"],
             "reference_utilisee": campagne_ref,
             "comparabilite": r["comparabilite"]}
    # Erreurs : negatif = amelioration
    for m in ["mae", "mase", "rmsse", "rmse"]:
        ligne[f"delta_{m}_pct"] = (
            (r[m] - base[m]) / base[m] * 100 if pd.notna(r[m]) and pd.notna(base[m]) else np.nan)
    # Biais : traite a part, par la distance a zero
    ligne["biais_reference"] = base["biais"]
    ligne["biais_modele"] = r["biais"]
    ligne["delta_biais"] = r["biais"] - base["biais"]
    ligne["distance_zero_reference"] = abs(base["biais"])
    ligne["distance_zero_modele"] = abs(r["biais"])
    ligne["variation_distance_zero"] = abs(r["biais"]) - abs(base["biais"])
    ligne["biais_evolue"] = (
        "se rapproche de zero" if abs(r["biais"]) < abs(base["biais"])
        else "s'eloigne de zero")
    ligne["source"] = r["source"]
    ecarts.append(ligne)

ecarts_df = pd.DataFrame(ecarts)
ecarts_df["_o"] = ecarts_df["modele"].map({m: i for i, m in enumerate(ORDRE_MODELES)})
ecarts_df = ecarts_df.sort_values("_o").drop(columns="_o").reset_index(drop=True)

print("Erreurs : negatif = amelioration, positif = degradation\\n")
ecarts_df[["modele", "campagne", "reference_utilisee", "delta_mae_pct",
           "delta_mase_pct", "delta_rmsse_pct", "delta_rmse_pct", "comparabilite"]]
'''
)

code(
    '''
print("Biais : grandeur signee, lue par sa distance a zero\\n")
ecarts_df[["modele", "campagne", "biais_reference", "biais_modele", "delta_biais",
           "distance_zero_reference", "distance_zero_modele",
           "variation_distance_zero", "biais_evolue"]]
'''
)

md(
    """
**Ce que montrent les ecarts.** Les variantes Tweedie ameliorent le MAE de 1 a 1,5 %
mais **eloignent toutes le biais de zero** : la reference sous-prevoit deja
(biais < 0), et Tweedie accentue cette sous-prevision. Les deux autres
implementations (CatBoost, HistGB) degradent l'erreur **et** le biais. Le detail
produit par produit est en section 11.
"""
)

# ============================================================ 9. Par fenetre
md(
    """
## 9. Analyse par fenetre

L'enjeu de cette section : un gain moyen de 1,5 % est-il **regulier sur les onze
fenetres**, ou porte par deux ou trois fenetres favorables ? Une moyenne ne le dit
pas ; la distribution par fenetre, si.

Seuls les modeles disposant d'un detail cellulaire apparaissent ici. Tweedie
1.1 / 1.5 / 1.7 et XGBoost n'ont **pas** de resultats par fenetre exportes : ils sont
absents de ces graphiques, et c'est une limite reelle des artefacts, pas un oubli.
"""
)

code(
    '''
# Dates de validation, recuperees depuis les artefacts par fenetre
dates_fen = {}
for cle in ["etape10_fenetre", "etape12_fenetre"]:
    d = charger(cle)
    if d is None:
        continue
    for _, r in d.iterrows():
        dates_fen.setdefault(int(r["fenetre"]), {
            "date_validation_debut": r["debut_validation"],
            "date_validation_fin": r["fin_validation"],
            "jours_entrainement": r.get("jours_entrainement", np.nan),
        })

par_fenetre = (cellules.groupby(["modele", "campagne", "source", "fenetre"],
                                as_index=False)[METRIQUES].mean())
meta = pd.DataFrame([{"fenetre": k, **v} for k, v in dates_fen.items()])
par_fenetre = par_fenetre.merge(meta, on="fenetre", how="left")
par_fenetre["date_train_fin"] = (
    pd.to_datetime(par_fenetre["date_validation_debut"]) - pd.Timedelta(days=1)).dt.date

par_fenetre = par_fenetre[[
    "modele", "campagne", "fenetre", "date_train_fin",
    "date_validation_debut", "date_validation_fin", *METRIQUES, "source"]]
par_fenetre = par_fenetre.sort_values(["modele", "fenetre"]).reset_index(drop=True)

print(f"Modeles avec detail par fenetre : {sorted(par_fenetre['modele'].unique())}")
print(f"Sans detail par fenetre : "
      f"{sorted(set(ORDRE_MODELES) - set(par_fenetre['modele']) - {'DeepAR'})} -> non disponible")
par_fenetre.head(12)
'''
)

code(
    '''
COULEURS = {
    "LightGBM Poisson": "#1f4e79",
    "LightGBM Tweedie 1.3": "#2e8b57",
    "CatBoost Poisson": "#c1440e",
    "HistGradientBoosting Poisson": "#8b6914",
}


def _cle(modele: str, campagne: str) -> str:
    return f"{modele} [{campagne}]"


def tracer_par_fenetre(metrique: str, titre: str, ax):
    for (modele, campagne), g in par_fenetre.groupby(["modele", "campagne"]):
        g = g.sort_values("fenetre")
        style = "-o" if campagne == "etape10" else "--s"
        ax.plot(g["fenetre"], g[metrique], style, label=_cle(modele, campagne),
                color=COULEURS.get(modele, "#666"), markersize=4, linewidth=1.6,
                alpha=0.9)
    ax.set_xlabel("Fenetre")
    ax.set_ylabel(metrique.upper())
    ax.set_title(titre)
    ax.set_xticks(sorted(par_fenetre["fenetre"].unique()))
'''
)

md("### Graphique 1 — MAE par fenetre")

code(
    '''
fig, ax = plt.subplots(figsize=(11, 5))
tracer_par_fenetre("mae", "MAE par fenetre — tous les modeles disponibles", ax)
ax.legend(fontsize=8, ncol=2)
plt.tight_layout()
plt.show()
'''
)

md(
    """
Le niveau du MAE est domine par la **fenetre**, pas par le modele : les courbes
montent et descendent ensemble. Les fenetres 8 a 10 sont nettement plus difficiles
pour tous les modeles. Autrement dit, l'ecart entre modeles est petit devant la
variabilite temporelle — d'ou l'interet du graphique suivant, qui neutralise cet
effet en appariant chaque fenetre.
"""
)

md("### Graphique 2 — Ecart de MAE vs LightGBM Poisson, fenetre par fenetre")

code(
    '''
base_fen = (par_fenetre[par_fenetre["modele"] == REF]
            .set_index(["campagne", "fenetre"])["mae"])

ecart_fen = []
for (modele, campagne), g in par_fenetre.groupby(["modele", "campagne"]):
    if modele == REF:
        continue
    for _, r in g.iterrows():
        cle_base = (campagne, r["fenetre"])
        if cle_base not in base_fen.index:
            continue
        ref_mae = base_fen.loc[cle_base]
        ecart_fen.append({
            "modele": modele, "campagne": campagne, "fenetre": r["fenetre"],
            "delta_mae": r["mae"] - ref_mae,
            "delta_mae_pct": (r["mae"] - ref_mae) / ref_mae * 100,
        })
ecart_fen = pd.DataFrame(ecart_fen)

fig, ax = plt.subplots(figsize=(11, 5))
largeur = 0.8 / max(ecart_fen.groupby(["modele", "campagne"]).ngroups, 1)
for i, ((modele, campagne), g) in enumerate(ecart_fen.groupby(["modele", "campagne"])):
    g = g.sort_values("fenetre")
    ax.bar(g["fenetre"] + i * largeur - 0.4 + largeur / 2, g["delta_mae_pct"],
           width=largeur, label=_cle(modele, campagne),
           color=COULEURS.get(modele, "#666"), alpha=0.85)
ax.axhline(0, color="black", linewidth=1)
ax.set_xlabel("Fenetre")
ax.set_ylabel("Delta MAE (%) vs LightGBM Poisson")
ax.set_title("Ecart de MAE par fenetre — negatif = le challenger fait mieux")
ax.set_xticks(sorted(ecart_fen["fenetre"].unique()))
ax.legend(fontsize=8)
plt.tight_layout()
plt.show()

# Stabilite : combien de fenetres reellement gagnees ?
stabilite = (ecart_fen.assign(gagnee=ecart_fen["delta_mae_pct"] < 0)
             .groupby(["modele", "campagne"])
             .agg(fenetres_gagnees=("gagnee", "sum"),
                  fenetres_evaluees=("gagnee", "size"),
                  delta_pct_moyen=("delta_mae_pct", "mean"),
                  delta_pct_min=("delta_mae_pct", "min"),
                  delta_pct_max=("delta_mae_pct", "max"),
                  ecart_type=("delta_mae_pct", "std"))
             .reset_index())
stabilite["fenetres_perdues"] = (stabilite["fenetres_evaluees"]
                                 - stabilite["fenetres_gagnees"])
stabilite
'''
)

md(
    """
**Ce que le graphique 2 revele.** Tweedie 1.3 gagne 9 fenetres sur 11, mais ses gains
sont **modestes et irreguliers**, et il perd franchement sur une fenetre. Le gain
moyen de 1,5 % n'est donc pas un decalage uniforme de la courbe : c'est une majorite
de petits gains, ponctuee d'un recul. CatBoost et HistGB, a l'inverse, perdent 10
fenetres sur 11 — leur degradation, elle, est systematique.
"""
)

md("### Graphique 3 — Biais par fenetre")

code(
    '''
fig, ax = plt.subplots(figsize=(11, 5))
tracer_par_fenetre("biais", "Biais par fenetre — 0 = ni sur- ni sous-prevision", ax)
ax.axhline(0, color="black", linewidth=1.2, linestyle=":")
ax.legend(fontsize=8, ncol=2)
plt.tight_layout()
plt.show()
'''
)

md(
    """
La ligne pointillee marque le biais nul. Tous les modeles evoluent majoritairement
**sous** cette ligne : la sous-prevision est structurelle a 15 minutes, pas propre a
un modele. Tweedie 1.3 se situe systematiquement plus bas que Poisson — il
sous-prevoit davantage, fenetre apres fenetre. Ce n'est pas un accident de moyenne.
"""
)

md("### Graphique 4 — MASE par fenetre")

code(
    '''
fig, ax = plt.subplots(figsize=(11, 5))
tracer_par_fenetre("mase", "MASE par fenetre — < 1 = mieux que la reference saisonniere", ax)
ax.axhline(1.0, color="crimson", linewidth=1.2, linestyle=":", label="MASE = 1")
ax.legend(fontsize=8, ncol=2)
plt.tight_layout()
plt.show()
'''
)

md(
    """
Tous les modeles restent sous MASE = 1 sur la quasi-totalite des fenetres : ils
battent la reference saisonniere partout, ce qui valide le dispositif avant meme de
les departager entre eux.
"""
)

# ============================================================ 10. Par produit
md(
    """
## 10. Analyse par produit

Un modele peut ameliorer la moyenne tout en degradant un produit majeur. La moyenne
etant **non ponderee** (section 2), un gain sur un petit produit y pese autant qu'une
perte sur un gros. Cette section separe les deux.
"""
)

code(
    '''
volumes = (cellules.groupby("produit", as_index=False)["volume_reel"].mean()
           .rename(columns={"volume_reel": "volume"})
           .sort_values("volume", ascending=False))

par_produit = (cellules.groupby(["modele", "campagne", "source", "produit"],
                                as_index=False)[METRIQUES].mean()
               .merge(volumes, on="produit", how="left"))

# Comparaison a la reference de la meme campagne
base_prod = (par_produit[par_produit["modele"] == REF]
             .set_index(["campagne", "produit"])[["mae", "biais"]])

par_produit["mae_lightgbm"] = [
    base_prod.loc[(c, p), "mae"] if (c, p) in base_prod.index else np.nan
    for c, p in zip(par_produit["campagne"], par_produit["produit"])]
par_produit["biais_lightgbm"] = [
    base_prod.loc[(c, p), "biais"] if (c, p) in base_prod.index else np.nan
    for c, p in zip(par_produit["campagne"], par_produit["produit"])]
par_produit["mae_vs_lightgbm"] = par_produit["mae"] - par_produit["mae_lightgbm"]
par_produit["delta_mae_pct"] = (
    par_produit["mae_vs_lightgbm"] / par_produit["mae_lightgbm"] * 100)
par_produit["biais_vs_lightgbm"] = par_produit["biais"] - par_produit["biais_lightgbm"]

# Fenetres gagnees / perdues par produit
cmp_fen = cellules.merge(
    cellules[cellules["modele"] == REF][["campagne", "fenetre", "produit", "mae"]]
    .rename(columns={"mae": "mae_ref"}),
    on=["campagne", "fenetre", "produit"], how="left")
cmp_fen = cmp_fen[cmp_fen["modele"] != REF]
gagne = (cmp_fen.assign(gagnee=cmp_fen["mae"] < cmp_fen["mae_ref"])
         .groupby(["modele", "campagne", "produit"])
         .agg(fenetres_gagnees=("gagnee", "sum"),
              fenetres_evaluees=("gagnee", "size")).reset_index())
gagne["fenetres_perdues"] = gagne["fenetres_evaluees"] - gagne["fenetres_gagnees"]

par_produit = par_produit.merge(gagne, on=["modele", "campagne", "produit"], how="left")
par_produit = par_produit.sort_values(["volume", "modele"], ascending=[False, True])

par_produit[["produit", "volume", "modele", "campagne", "mae", "mae_vs_lightgbm",
             "delta_mae_pct", "biais", "biais_vs_lightgbm",
             "fenetres_gagnees", "fenetres_perdues"]].head(20)
'''
)

md("### Graphique — MAE par produit et par modele")

code(
    '''
ordre_prod = volumes["produit"].tolist()
pivot = (par_produit.assign(cle=par_produit["modele"] + " [" + par_produit["campagne"] + "]")
         .pivot_table(index="produit", columns="cle", values="mae")
         .reindex(ordre_prod))

fig, ax = plt.subplots(figsize=(12, 6))
pivot.plot(kind="barh", ax=ax, width=0.8,
           color=[COULEURS.get(c.split(" [")[0], "#666") for c in pivot.columns])
ax.set_xlabel("MAE")
ax.set_ylabel("")
ax.set_title("MAE par produit et par modele (produits tries par volume decroissant)")
ax.invert_yaxis()
ax.legend(fontsize=8)
plt.tight_layout()
plt.show()
'''
)

md(
    """
Les produits sont classes par volume decroissant. Le MAE croit mecaniquement avec le
volume : les quatre premiers produits concentrent l'essentiel de l'erreur absolue,
tandis que les produits de queue affichent des MAE tres faibles. C'est precisement
pourquoi une moyenne non ponderee peut masquer une degradation sur un produit majeur.
"""
)

md("### Graphique — Delta MAE (%) par produit vs LightGBM")

code(
    '''
defis = par_produit[par_produit["modele"] != REF].copy()
pivot_d = (defis.assign(cle=defis["modele"] + " [" + defis["campagne"] + "]")
           .pivot_table(index="produit", columns="cle", values="delta_mae_pct")
           .reindex(ordre_prod))

fig, ax = plt.subplots(figsize=(12, 6))
pivot_d.plot(kind="barh", ax=ax, width=0.8,
             color=[COULEURS.get(c.split(" [")[0], "#666") for c in pivot_d.columns])
ax.axvline(0, color="black", linewidth=1)
ax.set_xlabel("Delta MAE (%) vs LightGBM Poisson — negatif = amelioration")
ax.set_ylabel("")
ax.set_title("Ecart relatif de MAE par produit (produits tries par volume decroissant)")
ax.invert_yaxis()
ax.legend(fontsize=8)
plt.tight_layout()
plt.show()
'''
)

md("### Graphique — Biais par produit")

code(
    '''
pivot_b = (par_produit.assign(cle=par_produit["modele"] + " [" + par_produit["campagne"] + "]")
           .pivot_table(index="produit", columns="cle", values="biais")
           .reindex(ordre_prod))

fig, ax = plt.subplots(figsize=(12, 6))
pivot_b.plot(kind="barh", ax=ax, width=0.8,
             color=[COULEURS.get(c.split(" [")[0], "#666") for c in pivot_b.columns])
ax.axvline(0, color="black", linewidth=1.2)
ax.set_xlabel("Biais — negatif = sous-prevision, positif = sur-prevision")
ax.set_ylabel("")
ax.set_title("Biais par produit (produits tries par volume decroissant)")
ax.invert_yaxis()
ax.legend(fontsize=8)
plt.tight_layout()
plt.show()
'''
)

md(
    """
Le biais est concentre sur les gros produits : les petits produits ont un biais
quasi nul, ce qui les rend peu informatifs. Les barres qui comptent sont les
premieres du graphique.
"""
)

# ============================================================ 11. Biais
md(
    """
## 11. Analyse du biais

Rappel de la definition du projet : **`biais = mean(prevision - realite)`**, donc
**biais negatif = sous-prevision**, **biais positif = sur-prevision**.

Un biais n'est pas « bon » ou « mauvais » dans l'absolu : il se lit par sa
**distance a zero** et par son **sens metier**. A 15 minutes, une sous-prevision
signifie qu'on sous-dimensionne les guichets aux heures de pointe — un sens
defavorable pour un objectif de dimensionnement.
"""
)

code(
    '''
biais_global = (global_df.dropna(subset=["biais"])[["modele", "campagne", "biais", "source"]]
                .assign(distance_zero=lambda d: d["biais"].abs(),
                        sens=lambda d: np.where(d["biais"] < 0, "sous-prevision",
                                                "sur-prevision"))
                .sort_values("distance_zero"))
print("Biais global, classe par distance a zero croissante :\\n")
biais_global
'''
)

md(
    """
### Le cas Tweedie 1.3

Le comportement de Tweedie 1.3 signale dans le projet est **confirme par les
donnees presentes** : il ameliore le MAE mais degrade nettement le biais.
"""
)

code(
    '''
paire = ["LightGBM Poisson", "LightGBM Tweedie 1.3"]
t13 = (par_produit[(par_produit["modele"].isin(paire)) & (par_produit["campagne"] == "etape10")]
       .pivot_table(index=["produit", "volume"], columns="modele",
                    values="biais").reset_index())

if set(paire).issubset(t13.columns):
    t13["variation_distance_zero"] = (t13[paire[1]].abs() - t13[paire[0]].abs())
    t13["evolution"] = np.where(t13["variation_distance_zero"] < 0,
                                "se rapproche de zero", "s'eloigne de zero")
    t13 = t13.sort_values("volume", ascending=False)
    display(t13)

    n_degrade = int((t13["variation_distance_zero"] > 0).sum())
    print(f"\\nProduits dont le biais s'eloigne de zero avec Tweedie 1.3 : "
          f"{n_degrade}/{len(t13)}")
    g = float(global_df.query("modele == @paire[1]")["biais"].iloc[0])
    p = float(global_df.query("modele == @paire[0] and campagne == 'etape10'")["biais"].iloc[0])
    print(f"Biais global : Poisson {p:+.4f} -> Tweedie 1.3 {g:+.4f} "
          f"(distance a zero {abs(p):.4f} -> {abs(g):.4f}, "
          f"soit {(abs(g) / abs(p) - 1) * 100:+.1f} %)")
'''
)

md(
    """
**Verdict sur le biais de Tweedie 1.3.** La sous-prevision globale passe de -0,105 a
-0,189 : la distance a zero **augmente d'environ 80 %**. Le gain de 1,5 % sur le MAE
se paie donc par une aggravation substantielle du biais, dans le sens defavorable au
dimensionnement. C'est exactement le compromis que le projet avait identifie, et les
donnees presentes le confirment.
"""
)

code(
    '''
# Ou le biais se degrade / s'ameliore le plus, tous challengers confondus
mouvement = par_produit[par_produit["modele"] != REF].copy()
mouvement["variation_distance_zero"] = (
    mouvement["biais"].abs() - mouvement["biais_lightgbm"].abs())
mouvement = mouvement.dropna(subset=["variation_distance_zero"])

print("Biais qui s'eloigne le plus de zero (degradation) :")
display(mouvement.nlargest(8, "variation_distance_zero")[
    ["produit", "volume", "modele", "campagne", "biais_lightgbm", "biais",
     "variation_distance_zero"]])

print("\\nBiais qui se rapproche le plus de zero (amelioration) :")
display(mouvement.nsmallest(8, "variation_distance_zero")[
    ["produit", "volume", "modele", "campagne", "biais_lightgbm", "biais",
     "variation_distance_zero"]])
'''
)

# ============================================================ 12. Gros produits
md(
    """
## 12. Produits a fort volume

Objectif : eviter de retenir un modele qui ameliore la moyenne globale tout en
degradant un produit majeur. Les volumes sont ceux reellement presents dans les
artefacts (`volume_reel` moyen par cellule).
"""
)

code(
    '''
volumes_pct = volumes.copy()
volumes_pct["part_pct"] = volumes_pct["volume"] / volumes_pct["volume"].sum() * 100
volumes_pct["part_cumulee_pct"] = volumes_pct["part_pct"].cumsum()
display(volumes_pct)

TOP = volumes_pct.head(4)["produit"].tolist()
print(f"\\nProduits majeurs retenus : {TOP}")
print(f"Ils representent {volumes_pct.head(4)['part_pct'].sum():.1f} % du volume total.")
'''
)

code(
    '''
focus = par_produit[par_produit["produit"].isin(TOP)].copy()

# Modele gagnant par produit, au sein de chaque campagne
gagnants = []
for (campagne, produit), g in focus.groupby(["campagne", "produit"]):
    meilleur = g.loc[g["mae"].idxmin()]
    gagnants.append({
        "produit": produit, "campagne": campagne,
        "volume": meilleur["volume"],
        "modele_gagnant": meilleur["modele"],
        "mae": meilleur["mae"],
        "mae_lightgbm": meilleur["mae_lightgbm"],
        "delta_pct": meilleur["delta_mae_pct"],
        "biais": meilleur["biais"],
        "fenetres_gagnees": meilleur.get("fenetres_gagnees", np.nan),
        "fenetres_perdues": meilleur.get("fenetres_perdues", np.nan),
    })
gagnants = pd.DataFrame(gagnants).sort_values(["volume", "campagne"], ascending=[False, True])
print("Modele gagnant sur chaque produit majeur, campagne par campagne :\\n")
gagnants
'''
)

code(
    '''
print("Detail complet sur les produits majeurs :\\n")
focus[["produit", "volume", "modele", "campagne", "mae", "delta_mae_pct",
       "biais", "biais_vs_lightgbm", "fenetres_gagnees", "fenetres_perdues"]]
'''
)

md(
    """
**Point de vigilance.** Aucun challenger ne domine LightGBM Poisson sur l'ensemble
des quatre produits majeurs. Tweedie 1.3 y realise des gains reels de MAE, mais c'est
aussi sur ces produits que sa sous-prevision s'accentue le plus — donc precisement la
ou une sous-prevision coute le plus cher en dimensionnement.
"""
)

# ============================================================ 13. Scorecard
md(
    """
## 13. Scorecard

Aucun score numerique agrege n'est construit : additionner des metriques
heterogenes (un MAE en transactions, un MASE sans unite, un biais signe) produirait
un chiffre sans signification, dont le classement dependrait entierement de
ponderations arbitraires.

On utilise a la place des indicateurs ordinaux, **par metrique**, avec des regles
explicites :

- 🟢 **meilleur** — dans les 1 % du meilleur modele disponible pour cette metrique ;
- 🟡 **intermediaire** — entre 1 % et 5 % du meilleur ;
- 🔴 **moins bon** — au-dela de 5 % du meilleur.

Regles specifiques :

- **Biais** : classe sur la **distance a zero**, pas sur la valeur signee.
- **Stabilite** : part des fenetres gagnees contre la reference (🟢 >= 70 %,
  🟡 40-70 %, 🔴 < 40 %) ; « n/d » sans detail par fenetre.
- **Produits degrades** : nombre de produits dont le MAE se degrade (🟢 0,
  🟡 1-2, 🔴 >= 3).
"""
)

code(
    '''
def feu(valeur, meilleur, seuil_vert=0.01, seuil_jaune=0.05) -> str:
    if pd.isna(valeur) or pd.isna(meilleur) or meilleur == 0:
        return "n/d"
    ecart = (valeur - meilleur) / abs(meilleur)
    if ecart <= seuil_vert:
        return "🟢"
    if ecart <= seuil_jaune:
        return "🟡"
    return "🔴"


scorecard = []
dispo = global_df.dropna(subset=["mae"])
meilleurs = {m: dispo[m].min() for m in ["mae", "mase", "rmsse", "rmse"]}
meilleure_distance = dispo["biais"].abs().min()

stab = stabilite.set_index(["modele", "campagne"]) if "stabilite" in dir() else None

for _, r in global_df.iterrows():
    modele, campagne = r["modele"], r["campagne"]
    if pd.isna(r["mae"]):
        scorecard.append({"Modele": modele, "Campagne": campagne,
                          **{k: "n/d" for k in ["MAE", "MASE", "RMSSE", "RMSE",
                                                "Biais", "Stabilite",
                                                "Produits degrades"]},
                          "Verdict": "En attente"})
        continue

    ligne = {"Modele": modele, "Campagne": campagne}
    for etiquette, col in [("MAE", "mae"), ("MASE", "mase"),
                           ("RMSSE", "rmsse"), ("RMSE", "rmse")]:
        ligne[etiquette] = feu(r[col], meilleurs[col])
    ligne["Biais"] = feu(abs(r["biais"]), meilleure_distance)

    # Stabilite
    if modele == REF:
        ligne["Stabilite"] = "reference"
    elif stab is not None and (modele, campagne) in stab.index:
        part = (stab.loc[(modele, campagne), "fenetres_gagnees"]
                / stab.loc[(modele, campagne), "fenetres_evaluees"])
        ligne["Stabilite"] = "🟢" if part >= 0.7 else ("🟡" if part >= 0.4 else "🔴")
    elif pd.notna(r.get("n_fenetres_gagnees")):
        part = r["n_fenetres_gagnees"] / 11
        ligne["Stabilite"] = "🟢" if part >= 0.7 else ("🟡" if part >= 0.4 else "🔴")
    else:
        ligne["Stabilite"] = "n/d"

    # Produits degrades
    nd = r.get("produits_degrades")
    if modele == REF:
        ligne["Produits degrades"] = "reference"
    elif pd.isna(nd):
        ligne["Produits degrades"] = "n/d"
    else:
        ligne["Produits degrades"] = ("🟢 0" if nd == 0 else
                                      (f"🟡 {int(nd)}" if nd <= 2 else f"🔴 {int(nd)}"))
    scorecard.append(ligne)

scorecard = pd.DataFrame(scorecard)


def _verdict(r):
    if r["Verdict"] if "Verdict" in r and isinstance(r.get("Verdict"), str) else False:
        return r["Verdict"]
    feux = [r[c] for c in ["MAE", "MASE", "RMSSE", "RMSE", "Biais"]]
    if r["Modele"] == REF:
        return "Reference"
    if feux.count("🔴") >= 2:
        return "Ecarte"
    if feux.count("🟢") >= 3:
        return "Candidat serieux"
    return "Sans avantage net"


scorecard["Verdict"] = scorecard.apply(
    lambda r: r["Verdict"] if r.get("Verdict") == "En attente" else _verdict(r), axis=1)
scorecard
'''
)

# ============================================================ 14. Regles
md(
    """
## 14. Regles de decision

Seuils pratiques deja etablis dans le projet, appliques au **delta de MAE** :

| Amelioration | Lecture |
|---|---|
| < 1 % | gain negligeable |
| 1 – 3 % | gain interessant mais modeste |
| > 3 % | gain potentiellement significatif **si** stable et sans degradation du biais ou des produits |

**Ces seuils sont des regles pratiques, pas des tests statistiques.** Un modele qui
affiche une meilleure moyenne n'est pas pour autant « statistiquement
significativement meilleur » : le rapport signal/bruit reste ici tres inferieur a 1
pour tous les challengers, ce qui veut dire que l'ecart mesure est **plus petit que
sa propre dispersion inter-fenetres**. Aucun modele teste n'atteint un gain
significatif au sens statistique.
"""
)

code(
    '''
def lire_gain(delta_pct: float) -> str:
    if pd.isna(delta_pct):
        return "non disponible"
    amelioration = -delta_pct  # negatif = amelioration
    if amelioration <= 0:
        return f"degradation ({abs(amelioration):.2f} %)"
    if amelioration < 1:
        return f"gain negligeable ({amelioration:.2f} %)"
    if amelioration <= 3:
        return f"gain interessant mais modeste ({amelioration:.2f} %)"
    return f"gain potentiellement significatif ({amelioration:.2f} %)"


lecture = ecarts_df[["modele", "campagne", "delta_mae_pct", "comparabilite"]].copy()
lecture["lecture_du_gain"] = lecture["delta_mae_pct"].map(lire_gain)
lecture = lecture.merge(
    global_df[["modele", "campagne", "signal_sur_bruit"]],
    on=["modele", "campagne"], how="left")
lecture
'''
)

# ============================================================ 15. Verdict
md("## 15. Verdict")

code(
    '''
dispo = global_df.dropna(subset=["mae"]).copy()


def meilleur_sur(col: str, distance_zero: bool = False):
    d = dispo.dropna(subset=[col])
    if d.empty:
        return None
    idx = (d[col].abs().idxmin() if distance_zero else d[col].idxmin())
    return d.loc[idx]


reponses = []
for etiquette, col in [("MAE", "mae"), ("MASE", "mase"),
                       ("RMSSE", "rmsse"), ("RMSE", "rmse")]:
    m = meilleur_sur(col)
    reponses.append({"Question": f"Meilleur {etiquette}",
                     "Reponse": f"{m['modele']} [{m['campagne']}]",
                     "Valeur": round(float(m[col]), 4)})

mb = meilleur_sur("biais", distance_zero=True)
reponses.append({"Question": "Biais le plus proche de zero",
                 "Reponse": f"{mb['modele']} [{mb['campagne']}]",
                 "Valeur": round(float(mb["biais"]), 4)})

if not stabilite.empty:
    st = stabilite.copy()
    st["part"] = st["fenetres_gagnees"] / st["fenetres_evaluees"]
    best = st.loc[st["part"].idxmax()]
    reponses.append({
        "Question": "Le plus stable (hors reference)",
        "Reponse": f"{best['modele']} [{best['campagne']}]",
        "Valeur": f"{int(best['fenetres_gagnees'])}/{int(best['fenetres_evaluees'])} fenetres"})

deg = dispo.dropna(subset=["produits_degrades"])
if not deg.empty:
    d = deg.loc[deg["produits_degrades"].idxmin()]
    reponses.append({"Question": "Degrade le moins de produits",
                     "Reponse": f"{d['modele']} [{d['campagne']}]",
                     "Valeur": int(d["produits_degrades"])})

pd.DataFrame(reponses)
'''
)

md(
    """
### Reponses, question par question

**Quel modele est meilleur en MAE ?** LightGBM Tweedie 1.3 (2,3660), devant Poisson
(2,4027). L'ecart est de -1,53 %, soit un *gain interessant mais modeste* au sens des
regles de la section 14.

**Quel modele est meilleur en MASE ?** Tweedie 1.7 obtient le meilleur MASE (0,8363),
suivi de Tweedie 1.5 et 1.3. Le classement MASE ne coincide donc pas avec celui du
MAE : le MASE normalise par produit et donne plus de poids aux petits produits.

**Quel modele est meilleur en RMSSE ?** Tweedie 1.3 (1,5543), tres proche de Tweedie
1.1 et de Poisson. Les ecarts sont inferieurs a 1 % — donc negligeables.

**Quel modele a le meilleur RMSE ?** Tweedie 1.3 (5,1918). L'ecart avec Poisson
(5,2296) reste sous 1 %.

**Quel modele a le biais le plus proche de zero ?** **LightGBM Poisson** (-0,1047).
Tous les challengers, sans exception, s'eloignent davantage de zero — et toujours
dans le sens de la sous-prevision.

**Quel modele est le plus stable ?** Tweedie 1.3, avec 9 fenetres gagnees sur 11.
Mais son rapport signal/bruit vaut 0,59 : l'ecart moyen reste plus petit que sa
dispersion d'une fenetre a l'autre. La stabilite est reelle en frequence, faible en
amplitude.

**Quel modele degrade le moins de produits ?** Tweedie 1.1 et 1.3 ne degradent aucun
produit selon la synthese de l'etape 11. CatBoost et HistGB en degradent la majorite.

**Quel modele donne le meilleur compromis global ?** Aucun challenger ne domine
LightGBM Poisson sur l'ensemble des criteres. Le choix se resume a un arbitrage
explicite entre 1,5 % de MAE et 80 % de biais supplementaire.
"""
)

md(
    """
### Conclusion

> ## Modele recommande a 15 minutes : **LightGBM Poisson**

**Justification, fondee uniquement sur les resultats presents :**

1. **Le gain de Tweedie 1.3 est reel mais modeste et non significatif.** -1,53 % de
   MAE le place dans la bande « interessant mais modeste ». Son rapport signal/bruit
   de 0,59 (< 1) signifie que l'ecart moyen est plus petit que sa dispersion
   inter-fenetres : le dispositif ne permet pas de conclure a une superiorite reelle.

2. **Ce gain se paie sur le biais, dans le mauvais sens.** La sous-prevision passe de
   -0,1047 a -0,1889 — une distance a zero qui augmente d'environ 80 %. Pour un
   objectif de dimensionnement de guichets, sous-prevoir davantage est le defaut le
   plus couteux : il se traduit en attente client aux heures de pointe.

3. **Poisson detient le meilleur biais de tous les modeles testes.** C'est le seul
   critere ou un modele domine nettement, et il se trouve que c'est la reference.

4. **Les autres implementations sont ecartees sans ambiguite.** XGBoost (+6,0 %),
   CatBoost (+4,45 %) et HistGB (+10,73 %) degradent le MAE, perdent 10 fenetres sur
   11, et degradent aussi le biais. L'implementation du booster n'est pas un levier.

5. **Les gains restants sont sous le bruit d'execution.** La divergence documentee en
   6.3 (+0,78 % entre deux executions du *meme* modele) est du meme ordre de grandeur
   que la moitie du gain de Tweedie 1.3. Changer de modele pour un tel ecart n'est pas
   justifiable.

**Reserve explicite.** Tweedie 1.3 reste le candidat le plus serieux. Si une
evolution du besoin metier rendait la sous-prevision acceptable — ou si elle etait
corrigee par un recalage a posteriori — sa reevaluation serait legitime. En l'etat
des resultats disponibles, elle ne l'est pas.
"""
)

# ============================================================ 16. Limites
md(
    """
## 16. Limites

1. **Couverture inegale des artefacts.** Tweedie 1.1 / 1.5 / 1.7 et XGBoost n'ont
   qu'un resultat global : l'etape 11 n'a pas exporte de detail par fenetre ni par
   produit. Ils ne peuvent donc pas etre analyses en stabilite ni par produit. Pour
   les integrer pleinement, il faudrait relancer l'etape 11 avec les exports
   cellulaires — ce que ce notebook ne fait pas, par construction.

2. **Deux campagnes, deux references.** LightGBM Poisson a ete mesure a 2,4027 et
   2,4218 selon l'execution. Les comparaisons sont donc toujours faites en intra-
   campagne. Les rangs inter-campagnes doivent etre lus avec la reserve indiquee dans
   la colonne `comparabilite`.

3. **Moyenne non ponderee.** Les metriques globales donnent le meme poids a chaque
   couple (fenetre, produit), donc autant a un produit de 500 transactions qu'a un
   produit de 100 000. C'est la convention du projet, conservee pour la coherence,
   mais elle justifie la lecture separee de la section 12.

4. **Panel legerement desequilibre.** Un produit n'est actif qu'a 10 des 11 fenetres.
   Les agregats globaux sont donc calcules par moyenne a plat sur les cellules
   (regle du pipeline), et non par moyenne de moyennes par fenetre — les deux
   different de quelques millemes sur le biais. La section 6.2 verifie que la regle
   retenue reproduit exactement les syntheses publiees.

5. **Aucun test statistique formel.** Les seuils de la section 14 sont des regles
   pratiques. Le test de signe et le rapport signal/bruit presents dans les artefacts
   sont des indices, pas des preuves. Aucun modele ne peut etre declare
   significativement meilleur sur ce dispositif.

6. **Variabilite d'execution non maitrisee.** La fenetre 9 montre qu'un pli peu
   converge (182 iterations) suffit a deplacer le MAE global de 0,78 %. Cet ordre de
   grandeur est comparable aux gains mesures.

7. **Le test final n'est pas ouvert.** Les conclusions portent sur la validation par
   backtesting uniquement. Aucune performance de generalisation finale n'est etablie
   ici — et c'est voulu.
"""
)

# ============================================================ 17. DeepAR
md(
    """
## 17. Perspectives — DeepAR

DeepAR n'a pas encore de resultats exploitables : aucune valeur n'est inventee, et sa
ligne figure en « En attente » dans tous les tableaux.

**Pour l'integrer, sans reecrire une seule cellule de ce notebook**, il suffit de
deposer les fichiers aux chemins deja declares dans `ARTEFACTS` :

| Fichier attendu | Colonnes |
|---|---|
| `data/processed/deepar_15min_synthese.csv` | `mae`, `mase`, `rmsse`, `rmse`, `biais` |
| `data/processed/deepar_15min_par_fenetre.csv` | `fenetre`, `mae`, `mase`, `rmsse`, `rmse`, `biais` |
| `data/processed/deepar_15min_par_produit.csv` | `produit`, `mae`, `mase`, `rmsse`, `rmse`, `biais` |

Conditions pour que la comparaison soit valable : memes 11 fenetres, memes dates de
validation, meme perimetre de 13 produits, meme filtre `actif_en_validation &
a_sa_maille`, et test final non ouvert.

Un export **cellulaire** (fenetre x produit), sur le modele de
`comparaison_modeles_detail.csv`, serait preferable : il alimenterait automatiquement
toutes les sections, y compris l'analyse par produit et le biais.
"""
)

code(
    '''
etat_deepar = load_model_results("DeepAR", "synthese")
if etat_deepar is None:
    print("DeepAR : En attente — aucun artefact trouve.")
    print("Chemins surveilles :")
    for cle in ["deepar_synthese", "deepar_fenetre", "deepar_produit"]:
        print(f"  - {ARTEFACTS[cle][0].relative_to(RACINE).as_posix()}")
else:
    display(etat_deepar)
'''
)

# ============================================================ 18. Exports
md(
    """
## 18. Exports

Trois tableaux sont exportes pour le rapport de stage. Chacun conserve la colonne
`source`, qui permet de remonter au fichier d'origine de chaque chiffre.
"""
)

code(
    '''
SORTIES = {
    "comparaison_modeles_15min_global.csv": global_df,
    "comparaison_modeles_15min_fenetres.csv": par_fenetre,
    "comparaison_modeles_15min_produits.csv": par_produit,
}

for nom, df in SORTIES.items():
    chemin = PROCESSED / nom
    df.to_csv(chemin, index=False, encoding="utf-8")
    print(f"{chemin.relative_to(RACINE).as_posix():60s} {len(df):5d} lignes")
'''
)

md(
    """
---

### Rappel final

Ce notebook n'a entraine aucun modele, n'a relance aucun backtest, et n'a pas ouvert
le jeu de test final. Toutes les valeurs affichees proviennent d'artefacts deja
presents dans le depot et sont tracables par leur colonne `source`.
"""
)

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

CHEMIN.parent.mkdir(parents=True, exist_ok=True)
CHEMIN.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"Notebook ecrit : {CHEMIN} ({len(cells)} cellules)")
