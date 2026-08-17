"""Genere notebooks/selection_modeles_finaux.ipynb.

Consolidation sur artefacts existants. Aucun entrainement, aucun appel a
charger_test(), aucune modification de config.yaml ni des plis.
"""
from __future__ import annotations

import json
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
SORTIE = RACINE / "notebooks" / "selection_modeles_finaux.ipynb"

cells: list[dict] = []


def _lignes(texte: str) -> list[str]:
    """Decoupe en lignes au format nbformat : newline conserve sauf sur la derniere."""
    parts = texte.split("\n")
    return [p + "\n" for p in parts[:-1]] + [parts[-1]]


def md(source: str) -> None:
    cells.append(
        {"cell_type": "markdown", "metadata": {}, "source": _lignes(source.strip())}
    )


def code(source: str) -> None:
    cells.append(
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": _lignes(source.strip("\n")),
        }
    )


# ----------------------------------------------------------------- 1
md(
    """
# Selection finale des modeles ML — MyWafacash

**Stage PFA Wafacash Maroc — prevision de l'activite MyWafacash multi-produits**

> **Le jeu de test n'a pas ete ouvert.** `charger_test()` n'est appele nulle part dans
> ce notebook. Toutes les metriques proviennent d'artefacts produits sur la periode de
> developpement (2025-01-01 -> 2026-05-17), derriere le garde-fou `_verifier_hors_test`.
>
> **Aucun entrainement n'est lance ici.** Ce notebook est une *consolidation* : il
> agrege des experiences deja realisees, deja documentees et deja tracables par leur
> colonne `source`. `config/config.yaml`, les plis officiels, les donnees et le code
> officiel sont inchanges.

## 1. Introduction

### 1.1 La question posee

Quelle famille de modeles retenir, definitivement, pour chaque groupe ML du projet ?

Sept sous-questions etaient ouvertes :

1. LGBM Poisson est-il reellement le meilleur choix ?
2. Existe-t-il une alternative statistique ou ML apportant un gain significatif ?
3. Faut-il tester Tweedie ?
4. Faut-il tester XGBoost ?
5. Faut-il tester un modele statistique specialise ?
6. Les modeles plus complexes apportent-ils quelque chose ?
7. Quels modeles retenir comme modeles FINALS ?

### 1.2 Ce que ce notebook ne refait pas

Le triage des 46 produits, les classes, les groupes et les mailles sont **deja decides**
et ne sont pas rediscutes. La question « 15 min ou 1 h » pour le sous-groupe C est
**tranchee** (`reports/modelisation_sous_groupe_C.md`) et n'est pas rejouee.

### 1.3 Le resultat, en une phrase

**LightGBM Poisson est retenu pour les deux modeles ML du projet.** Aucune des sept
alternatives testees sur le protocole officiel n'apporte de gain robuste, et toutes
degradent le biais — le critere decisif pour du dimensionnement de guichet.
"""
)

code(
    """
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

RACINE = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))

PROC = RACINE / "data" / "processed"
EXP_C = RACINE / "_exp_sgC"
FIG = RACINE / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 50)

# Palette unique du notebook : une couleur = un role, dans toutes les figures.
C_REF = "#1f4e79"      # LightGBM Poisson - la reference
C_CHALLENGER = "#c0504d"  # tout challenger rejete
C_TWEEDIE = "#e8a33d"  # Tweedie - le challenger le plus serieux
C_NEUTRE = "#8c8c8c"
C_OK = "#2e7d32"

plt.rcParams.update({
    "figure.dpi": 110,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 10,
})

print("Racine :", RACINE)
"""
)

code(
    """
# --- GARDE-FOU : le test scelle ne doit apparaitre nulle part ---------------
from src.config_loader import load_config

cfg = load_config(RACINE / "config" / "config.yaml")
DATE_DEBUT_TEST = pd.Timestamp(cfg["decoupage"]["date_debut_test"])
print("Frontiere du test scelle :", DATE_DEBUT_TEST.date())

fen = pd.read_csv(PROC / "comparaison_modeles_15min_fenetres.csv")
_max_val = pd.to_datetime(fen["date_validation_fin"]).max()
print("Derniere date de validation utilisee :", _max_val.date())

assert _max_val < DATE_DEBUT_TEST, "STOP : un artefact franchit la frontiere du test."
print("\\nOK — aucun artefact ne franchit la frontiere. Le test reste scelle.")
"""
)

# ----------------------------------------------------------------- 2
md(
    """
## 2. Architecture actuelle

L'architecture est un **acquis** de ce projet, pas une variable de cette etape.

| Classe | Effectif | Traitement |
|---|---:|---|
| **1 — ML adapte** | 20 | LightGBM (2 modeles) |
| **2 — Regle / statistique** | 3 | regle calendaire, moyennes mobiles |
| **3 — Hors perimetre actuel** | 23 | exclusion documentee |
| **TOTAL** | **46** | |

La Classe 1 se decompose en trois sous-groupes :

| Sous-groupe | Effectif | Maille apprentissage | Modele | Statut |
|---|---:|---|---|---|
| **A** | 13 | 15 min | Modele 1 — LGBM Poisson | reference etablie |
| **B** | 2 | 1 h | *statut a instruire* | voir section 8 |
| **C** | 5 | 1 h | Modele 2 — LGBM Poisson | maille verrouillee |

Les deux modeles partagent leur perimetre d'entrainement `produits_servis` (D-059) :
chaque modele n'est entraine que sur les produits qu'il sert.
"""
)

code(
    """
architecture = pd.DataFrame([
    ("Modele 1", "A", 13, "15 min", "15 min", "poisson", "produits_servis"),
    ("Modele 2", "C", 5, "1 h", "1 h (15 min = /4)", "poisson", "produits_servis"),
], columns=["modele", "sous_groupe", "n_produits", "maille_apprentissage",
            "maille_service", "objectif", "perimetre_entrainement"])

PRODUITS_A = [
    "retrait", "versement propre", "versement tiers",
    "mobile to mobile emission", "mobile to mobile reception",
    "mobile to mobile emission Confrere", "mobile to mobile reception Confrere",
    "CMI TO WALLET", "Paiment facture", "payement binga", "emission cash express",
    "Micro Paiement - Paiement commercant emission",
    "Micro Paiement - Paiement commercant reception",
]
PRODUITS_C = [
    "Virement emis vers un confrere", "Virement emis vers AWB",
    "resiliation", "distribution cash express", "Alimentation carte Floussy Propre",
]
PRODUITS_B = ["Paiement Commercant emission", "Paiement commercant reception"]

print(architecture.to_string(index=False))
print(f"\\nGroupe A : {len(PRODUITS_A)} produits | Groupe C : {len(PRODUITS_C)} | Groupe B : {len(PRODUITS_B)}")
print(f"Total Classe 1 : {len(PRODUITS_A) + len(PRODUITS_C) + len(PRODUITS_B)} produits")
"""
)

# ----------------------------------------------------------------- 3-4
md(
    """
## 3. Modeles deja testes — inventaire

## 4. Audit des experiences existantes

La consigne de cette etape est explicite : *« Si une experience a deja ete correctement
realisee et documentee, NE LA REFAIS PAS inutilement. »*

L'audit du depot montre que **presque toutes les branches sont deja fermees**, sur le
protocole officiel, avec artefacts tracables. Le tableau ci-dessous est la piece
maitresse de cette etape : il justifie que **cette session ne relance aucun
entrainement**.
"""
)

code(
    """
audit = pd.DataFrame([
    ("LightGBM Poisson",    "A (13)", "15 min", "oui — 11 fenetres", "MAE 2,4027 · biais -0,1047 (le meilleur)",      "REFERENCE",       "reports/comparaison_globale_modeles_15min.md"),
    ("LightGBM Tweedie 1.1","A (13)", "15 min", "oui — 11 fenetres", "-0,71 % MAE · biais -0,1625",                    "FERME",           "reports/comparaison_objectifs_poisson_tweedie.md"),
    ("LightGBM Tweedie 1.3","A (13)", "15 min", "oui — 11 fenetres", "-1,53 % MAE mais biais +80 % · S/B 0,59",        "FERME",           "reports/backtest_objectifs_10.md"),
    ("LightGBM Tweedie 1.5","A (13)", "15 min", "oui — 11 fenetres", "-1,16 % MAE · biais -0,1876",                    "FERME",           "reports/amelioration_15min_synthese.csv"),
    ("LightGBM Tweedie 1.7","A (13)", "15 min", "oui — 11 fenetres", "-0,03 % MAE · biais -0,2134",                    "FERME",           "reports/amelioration_15min_synthese.csv"),
    ("XGBoost Poisson",     "A (13)", "15 min", "oui — 11 fenetres", "+5,97 % MAE · 0/11 fenetres gagnees",            "FERME",           "reports/amelioration_15min_synthese.csv"),
    ("CatBoost Poisson",    "A (13)", "15 min", "oui — 11 fenetres", "+4,45 % MAE · 1/11",                             "FERME",           "reports/comparaison_modeles_15min.md"),
    ("HistGradientBoosting","A (13)", "15 min", "oui — 11 fenetres", "+10,73 % MAE · 1/11",                            "FERME",           "reports/comparaison_modeles_15min.md"),
    ("Optuna (HPO)",        "A + C",  "les 2",  "oui — etape 7",     "+0,06 % (15 min) / +0,49 % (h) << dispersion",   "FERME (D-061)",   "reports/lightgbm_7_optuna.md"),
    ("5 baselines",         "tous",   "les 3",  "oui — etape 6a",    "barre officielle etablie par produit",           "SOCLE",           "reports/baselines_6a.md"),
    ("LightGBM Poisson",    "C (5)",  "heure",  "oui — 4 plis",      "5/5 battent leur baseline · +6,1 % median",      "REFERENCE",       "reports/modelisation_sous_groupe_C.md"),
    ("LightGBM 15 min",     "C (5)",  "15 min", "oui — 4 plis",      "0/5 · -46,4 % median",                           "FERME",           "reports/modelisation_sous_groupe_C.md"),
    ("Tweedie",             "C (5)",  "heure",  "NON — justifie",    "Pearson 1,188 ~ 1 : pas de surdispersion",       "SANS OBJET",      "reports/lightgbm_6b.md"),
    ("Desagregation /4",    "C (5)",  "h->15min","oui — anti-fuite", "profil appris n'apporte rien (-0,53 a +0,48 %)", "FERME",           "reports/modelisation_sous_groupe_C.md"),
    ("Fusion B + C",        "B + C",  "heure",  "oui — option C",    "ratio de volume 8,4e9 au pli 4",                 "REJETE",          "reports/modelisation_sous_groupe_C.md"),
    ("DeepAR",              "A (13)", "15 min", "code present, 0 resultat", "aucun artefact produit",                  "OUVERT",          "notebooks/deepar_15min_kaggle.ipynb"),
], columns=["famille", "groupe", "maille", "deja_teste", "resultat", "statut", "source"])

print(f"Branches fermees ou tranchees : {(audit.statut != 'OUVERT').sum()} / {len(audit)}")
audit
"""
)

md(
    """
### 4.1 Lecture de l'audit

Quinze branches sur seize sont fermees. La seule ouverte — **DeepAR** — n'est pas
relancee ici, et ce choix est argumente en section 9.4 : quatre implementations de
boosting ont deja echoue sur ce probleme, et un modele sequentiel profond entrainerait
un cout d'exploitation sans commune mesure avec le gain attendu.

### 4.2 Les experiences ecartees *sans* test — et pourquoi

La consigne demande explicitement de documenter ce qui a ete ferme sans test.
"""
)

code(
    """
fermes_sans_test = pd.DataFrame([
    ("Tweedie sur le groupe C", "Pearson = 1,188 a l'heure (1,000 attendu sous Poisson) ; var/moy des 5 produits entre 1,31 et 1,70 — le regime le plus proche de Poisson du catalogue. Le balayage complet de p a 15 min a deja conclu (verdict B)."),
    ("Croston / SBA",           "Concu pour une demande intermittente ou l'ENJEU est la TAILLE des evenements. Ici la taille est quasi constante (comptages de 1-2 transactions) et le probleme est le TAUX d'occurrence — que Poisson modelise directement et mieux. Croston ne produit pas non plus de comptage entier calibre en volume."),
    ("ARIMA / SARIMA",          "Modele univarie a residus gaussiens : inadapte a une cible de comptage avec 82-93 % de zeros, et incapable d'exploiter le panel multi-produits ni les variables calendaires (Ramadan, jours feries) qui portent le signal."),
    ("Prophet",                 "Concu pour des series journalieres lisses a tendance/saisonnalite additives. A 15 min sur des comptages sparses, sa vraisemblance gaussienne produit des previsions negatives, non interpretables en volume."),
    ("Random Forest",           "Pas d'objectif Poisson natif ; predit une moyenne conditionnelle non contrainte a la positivite. Les 4 boosters testes ayant tous perdu, une foret non boostee n'a aucune hypothese en sa faveur."),
    ("Un modele par produit",   "Option D du sous-groupe C, instruite et rejetee : les produits partagent maille, densite et dispersion ; 'produit' en categorielle native laisse deja le modele les differencier. Multiplierait le cout d'exploitation pour un benefice nul."),
], columns=["modele_ferme", "justification"])

for _, r in fermes_sans_test.iterrows():
    print(f"* {r.modele_ferme}\\n    {r.justification}\\n")
"""
)

# ----------------------------------------------------------------- 5
md(
    """
## 5. Protocole experimental

Toutes les mesures consolidees ici respectent **le meme protocole**, ce qui est la
condition de leur comparabilite.

| Element | Groupe A (15 min) | Groupe C (heure) |
|---|---|---|
| Donnees | `features_15min.parquet` | `features_heure.parquet` |
| Perimetre entrainement | `produits_servis` (13) | `produits_servis` (5) |
| Protocole | 11 fenetres glissantes de 28 j | 4 plis officiels de 56 j |
| Strategie | fenetre extensible (min. 180 j) | fenetre extensible |
| Horizon | t+1 | t+1 |
| Graine | 42 | 42 |
| Arret anticipe | `metric: l1` (D-064) | `metric: l1` |
| Hyperparametres | `modele_lgbm` figes | `modele_lgbm` figes |
| Test scelle | **jamais ouvert** | **jamais ouvert** |

### 5.1 Deux points de methode qui conditionnent la lecture

**D-064 — l'arret anticipe commun.** Toute comparaison d'objectifs impose `metric: l1`
comme critere d'arret. Sous l'arret natif, la deviance de Tweedie plafonne tot (62
iterations contre 1 610 sous `l1` pour p = 1,7) et **le verdict s'inversait entre les
deux protocoles** : la regle d'arret mesurait alors la regle d'arret, pas la loi.

**Le bruit d'execution.** LightGBM Poisson a ete mesure deux fois sur le meme
protocole, avec les memes iterations retenues : MAE 2,4027 (etape 10) et 2,4218
(etape 12), soit **+0,79 %**. Ce chiffre est l'**echelle de bruit** du dispositif :
tout gain inferieur n'est pas interpretable. Chaque challenger est donc compare a la
reference **de sa propre campagne**.
"""
)

code(
    """
glob = pd.read_csv(PROC / "comparaison_modeles_15min_global.csv")
ref10 = glob.query("modele == 'LightGBM Poisson' and campagne == 'etape10'")["mae"].iloc[0]
ref12 = glob.query("modele == 'LightGBM Poisson' and campagne == 'etape12'")["mae"].iloc[0]

bruit_pct = 100 * (ref12 - ref10) / ref10
print(f"Reference etape 10 : MAE = {ref10:.4f}")
print(f"Reference etape 12 : MAE = {ref12:.4f}")
print(f"\\nBRUIT D'EXECUTION du dispositif : {bruit_pct:+.2f} %")
print("=> Tout gain inferieur a ce seuil n'est pas interpretable.")
"""
)

md(
    """
### 5.2 Les metriques, et pourquoi jamais le MAE seul

Le projet impose de ne **jamais** conclure sur le MAE seul. Cinq metriques sont lues
ensemble, et deux pieges precis motivent cette regle.

| Metrique | Ce qu'elle mesure | Piege si lue seule |
|---|---|---|
| **MAE** | erreur absolue moyenne | favorise l'abstention sur series creuses |
| **RMSE / RMSSE** | penalise les grosses erreurs | dominee par les pics |
| **MASE** | MAE relatif a une naive | **< 1 atteignable en predisant zero** |
| **Biais** = `mean(prev - reel)` | sur/sous-prevision | se lit par sa **distance a zero** |
| **Ratio de volume** | calibration du total | detecte les derives que le MAE masque |

**Piege 1 — l'abstention.** A 15 min, 82 a 93 % des creneaux du groupe C sont vides :
le predicteur zero obtient un excellent MAE et une valeur metier nulle. C'est ce
critere qui a fixe la maille horaire du groupe C.

**Piege 2 — le ratio de volume.** L'option « fusionner B et C » affichait un MAE de
**0,006** — apparemment excellent — pour un ratio de volume de **8,4 x 10^9**. Le MAE
etait minuscule parce que la cible etait nulle. Seul le garde-fou de volume l'a
detecte.
"""
)

# ----------------------------------------------------------------- 6
md(
    """
## 6. Groupe A — comparaison des familles (13 produits, 15 min)

Huit configurations sur les **11 memes fenetres glissantes**. C'est la comparaison la
plus complete du projet.
"""
)

code(
    """
aff = glob[glob["modele"] != "DeepAR"].copy()
aff["ref_campagne"] = aff["campagne"].map({"etape10": ref10, "etape11": ref10, "etape12": ref12})
aff["delta_mae_pct"] = 100 * (aff["mae"] - aff["ref_campagne"]) / aff["ref_campagne"]
aff["dist_zero_biais"] = aff["biais"].abs()

tab = aff[["modele", "campagne", "mae", "mase", "rmsse", "rmse", "biais",
           "dist_zero_biais", "delta_mae_pct", "signal_sur_bruit"]].copy()
tab = tab.sort_values("mae").reset_index(drop=True)
tab.columns = ["Modele", "Campagne", "MAE", "MASE", "RMSSE", "RMSE", "Biais",
               "|Biais|", "d MAE %", "Signal/bruit"]
tab.round(4)
"""
)

md(
    """
### 6.1 Le biais — le critere decisif

Convention du projet : `biais = mean(prevision - realite)`, donc **negatif =
sous-prevision**. Le biais se lit par sa **distance a zero**.
"""
)

code(
    """
b = aff[["modele", "biais", "dist_zero_biais"]].sort_values("dist_zero_biais").reset_index(drop=True)
ref_b = abs(glob.query("modele=='LightGBM Poisson' and campagne=='etape10'")["biais"].iloc[0])
b["degradation_vs_ref_%"] = 100 * (b["dist_zero_biais"] - ref_b) / ref_b

fig, ax = plt.subplots(figsize=(9, 4.5))
cols = [C_REF if "LightGBM Poisson" in m else (C_TWEEDIE if "Tweedie" in m else C_CHALLENGER)
        for m in b["modele"]]
ax.barh(b["modele"], b["dist_zero_biais"], color=cols)
ax.axvline(ref_b, color=C_REF, ls="--", lw=1.2, label=f"reference LGBM Poisson ({ref_b:.4f})")
ax.set_xlabel("Distance du biais a zero  (plus bas = mieux calibre)")
ax.set_title("Le biais : LightGBM Poisson domine tous les challengers", loc="left", fontweight="bold")
ax.invert_yaxis()
ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(FIG / "selection_biais_modeles.png", dpi=130, bbox_inches="tight")
plt.show()

print(b.round(4).to_string(index=False))
"""
)

md(
    """
> **Resultat central de cette etape.** LightGBM Poisson detient le **meilleur biais de
> tous les modeles testes**. Tous les challengers, sans exception, s'eloignent de zero —
> et toujours dans le sens de la **sous-prevision**. Pour un objectif de dimensionnement
> de guichets, sous-prevoir davantage se traduit directement en attente client aux
> heures de pointe.

### 6.2 Le cas Tweedie 1.3 — le challenger le plus serieux

Tweedie 1.3 est le seul modele a battre le Poisson sur le MAE (-1,53 %). Il faut donc
l'examiner precisement, et non l'ecarter d'un mot.
"""
)

code(
    """
fig, axes = plt.subplots(1, 3, figsize=(13, 4))

tw = aff.query("modele == 'LightGBM Tweedie 1.3'").iloc[0]
p10 = aff.query("modele == 'LightGBM Poisson' and campagne == 'etape10'").iloc[0]

# (a) le gain MAE
axes[0].bar(["Poisson", "Tweedie 1.3"], [p10["mae"], tw["mae"]], color=[C_REF, C_TWEEDIE])
axes[0].set_ylim(2.30, 2.45)
axes[0].set_title("(a) MAE : Tweedie gagne\\n-1,53 %", loc="left", fontsize=10, fontweight="bold")
axes[0].set_ylabel("MAE")

# (b) le biais
axes[1].bar(["Poisson", "Tweedie 1.3"], [abs(p10["biais"]), abs(tw["biais"])], color=[C_REF, C_CHALLENGER])
axes[1].set_title("(b) |Biais| : Tweedie perd\\n+80 %", loc="left", fontsize=10, fontweight="bold")
axes[1].set_ylabel("distance a zero")

# (c) signal / bruit
axes[2].bar(["Tweedie 1.3"], [tw["signal_sur_bruit"]], color=C_TWEEDIE)
axes[2].axhline(1.0, color=C_CHALLENGER, ls="--", lw=1.5)
axes[2].text(0, 1.03, "seuil d'interpretabilite = 1", fontsize=8, color=C_CHALLENGER)
axes[2].set_ylim(0, 1.35)
axes[2].set_title("(c) Signal/bruit : 0,59 < 1\\ngain sous sa propre dispersion", loc="left", fontsize=10, fontweight="bold")

fig.suptitle("Tweedie 1.3 : un gain de MAE paye par le biais et non significatif",
             fontweight="bold", x=0.01, ha="left")
plt.tight_layout()
plt.savefig(FIG / "selection_tweedie_arbitrage.png", dpi=130, bbox_inches="tight")
plt.show()
"""
)

md(
    """
**Verdict sur Tweedie — trois raisons convergentes :**

1. Le gain de **-1,53 %** a un rapport signal/bruit de **0,59 (< 1)** : l'ecart moyen
   est plus petit que sa propre dispersion inter-fenetres. Il vaut a peine le double du
   bruit d'execution (+0,79 %).
2. Ce gain se paie par une aggravation du biais de **+80 %**, et **10 produits sur 13**
   voient leur biais s'eloigner de zero.
3. Le balayage complet de `p` (1,1 / 1,3 / 1,5 / 1,7) sur 11 fenetres montre que le
   biais se degrade pour **tout** `p` : ce n'est pas un mauvais reglage, c'est la loi
   qui deplace la prevision vers zero.

> **Reserve honnete.** Tweedie 1.3 reste le candidat le plus serieux. Si le besoin
> metier rendait la sous-prevision acceptable — ou si elle etait corrigee par un
> recalage a posteriori — sa reevaluation serait legitime. En l'etat, elle ne l'est pas.

### 6.3 Stabilite entre fenetres
"""
)

code(
    """
piv = fen.pivot_table(index="fenetre", columns="modele", values="mae")

fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))

for m in piv.columns:
    c = C_REF if "LightGBM Poisson" in m else (C_TWEEDIE if "Tweedie" in m else C_NEUTRE)
    lw = 2.2 if "LightGBM Poisson" in m else 1.2
    axes[0].plot(piv.index, piv[m], marker="o", ms=3.5, color=c, lw=lw, label=m)
axes[0].set_xlabel("fenetre de backtesting")
axes[0].set_ylabel("MAE")
axes[0].set_title("(a) Le niveau du MAE est domine par la FENETRE, pas par le modele",
                  loc="left", fontsize=10, fontweight="bold")
axes[0].legend(fontsize=7)

srt = aff.dropna(subset=["signal_sur_bruit"]).sort_values("signal_sur_bruit")
cols = [C_TWEEDIE if "Tweedie" in m else C_CHALLENGER for m in srt["modele"]]
axes[1].barh(srt["modele"], srt["signal_sur_bruit"], color=cols)
axes[1].axvline(1.0, color="k", ls="--", lw=1.5)
axes[1].text(1.02, 0.2, "seuil = 1", fontsize=8)
axes[1].set_xlabel("rapport signal / bruit")
axes[1].set_title("(b) Aucun challenger n'atteint le seuil d'interpretabilite",
                  loc="left", fontsize=10, fontweight="bold")

plt.tight_layout()
plt.savefig(FIG / "selection_stabilite_fenetres.png", dpi=130, bbox_inches="tight")
plt.show()
"""
)

md(
    """
Toutes les courbes montent et descendent **ensemble** : les fenetres 8 a 10 sont
nettement plus difficiles pour tous les modeles. Cela signifie que la difficulte vient
de la **periode**, pas du choix de modele — un argument fort pour ne pas surinvestir
dans la famille de modeles.

### 6.4 Distribution des performances — boxplot par modele
"""
)

code(
    """
ordre = fen.groupby("modele")["mae"].median().sort_values().index.tolist()
data = [fen.query("modele == @m")["mae"].values for m in ordre]

fig, ax = plt.subplots(figsize=(10, 4.4))
bp = ax.boxplot(data, tick_labels=ordre, patch_artist=True,
                medianprops={"color": "black", "lw": 1.6})
for patch, m in zip(bp["boxes"], ordre):
    patch.set_facecolor(C_REF if "LightGBM Poisson" in m else
                        (C_TWEEDIE if "Tweedie" in m else C_CHALLENGER))
    patch.set_alpha(0.75)
ax.set_ylabel("MAE par fenetre")
ax.set_title("Dispersion inter-fenetres : les boites se chevauchent largement",
             loc="left", fontweight="bold")
plt.xticks(rotation=18, ha="right", fontsize=8)
plt.tight_layout()
plt.savefig(FIG / "selection_boxplot_modeles.png", dpi=130, bbox_inches="tight")
plt.show()
"""
)

md(
    """
Le chevauchement des boites est l'argument visuel decisif : **la dispersion
inter-fenetres d'un seul modele depasse l'ecart entre modeles.** Declarer un gagnant sur
la moyenne reviendrait a interpreter du bruit.

### 6.5 Analyse par produit — ne pas masquer les differences derriere une moyenne
"""
)

code(
    """
prod = pd.read_csv(PROC / "comparaison_modeles_15min_produits.csv")
cmp_p = prod[prod["modele"].isin(["LightGBM Tweedie 1.3", "CatBoost Poisson",
                                  "HistGradientBoosting Poisson"])].copy()

vue = cmp_p.pivot_table(index="produit", columns="modele", values="delta_mae_pct")
vue["volume"] = prod.groupby("produit")["volume"].first()
vue = vue.sort_values("volume", ascending=False)

print("Delta MAE % vs LightGBM Poisson  (negatif = le challenger ameliore)\\n")
print(vue.round(2).to_string())

n_tw = (vue["LightGBM Tweedie 1.3"] < 0).sum()
print(f"\\nTweedie 1.3 ameliore le MAE sur {n_tw} / {vue['LightGBM Tweedie 1.3'].notna().sum()} produits")
"""
)

code(
    """
tw_p = prod.query("modele == 'LightGBM Tweedie 1.3'").copy()
tw_p["degrade_biais"] = tw_p["biais"].abs() > tw_p["biais_lightgbm"].abs()

fig, ax = plt.subplots(figsize=(10, 4.6))
o = tw_p.sort_values("delta_mae_pct")
cols = [C_CHALLENGER if d else C_OK for d in o["degrade_biais"]]
ax.barh(o["produit"], o["delta_mae_pct"], color=cols)
ax.axvline(0, color="k", lw=1)
ax.set_xlabel("delta MAE % vs LightGBM Poisson  (negatif = Tweedie gagne)")
ax.set_title("Tweedie 1.3 par produit — rouge = le biais se degrade aussi",
             loc="left", fontweight="bold")
plt.tight_layout()
plt.savefig(FIG / "selection_tweedie_par_produit.png", dpi=130, bbox_inches="tight")
plt.show()

print(f"Produits dont le biais se degrade : {tw_p['degrade_biais'].sum()} / {len(tw_p)}")
"""
)

md(
    """
Le gain de Tweedie n'est ni uniforme ni gratuit : **il gagne du MAE sur une partie des
produits tout en degradant leur biais**. C'est la signature d'un ecrasement des
previsions vers zero, pas d'une meilleure comprehension de la serie.

> ### Decision Groupe A : **LightGBM Poisson conserve.**
> Aucun challenger n'atteint le seuil de 3 % qui rendrait un gain potentiellement
> significatif ; aucun n'a un signal/bruit > 1 ; aucun n'ameliore le biais.
"""
)

# ----------------------------------------------------------------- 7
md(
    """
## 7. Groupe C — comparaison (5 produits, maille horaire)

> **La question 15 min vs 1 h n'est pas rejouee.** Elle est tranchee. Elle est
> **rappelee** ci-dessous parce qu'elle conditionne la lecture des metriques du groupe.
"""
)

code(
    """
verdict = pd.read_csv(EXP_C / "verdict_maille.csv", encoding="latin-1")
print(verdict.round(3).to_string(index=False))

h = verdict.query("maille == 'heure'")
q = verdict.query("maille == '15min'")
print(f"\\nMaille heure  : {(h['gain_vs_best'] > 0).sum()}/5 produits battent leur meilleure baseline"
      f" | gain median {h['gain_vs_best'].median():+.1f} %")
print(f"Maille 15 min : {(q['gain_vs_best'] > 0).sum()}/5"
      f" | gain median {q['gain_vs_best'].median():+.1f} %")
"""
)

code(
    """
fig, ax = plt.subplots(figsize=(10, 4.6))
prods = h["produit"].tolist()
x = np.arange(len(prods))
w = 0.38
ax.bar(x - w/2, h["gain_vs_best"], w, color=C_OK, label="maille 1 h")
ax.bar(x + w/2, q["gain_vs_best"], w, color=C_CHALLENGER, label="maille 15 min")
ax.axhline(0, color="k", lw=1.2)
ax.set_xticks(x)
ax.set_xticklabels([p[:26] for p in prods], rotation=18, ha="right", fontsize=8)
ax.set_ylabel("gain % vs meilleure baseline de la MEME maille")
ax.set_title("Groupe C : la maille horaire gagne 5/5, la maille 15 min perd 0/5",
             loc="left", fontweight="bold")
ax.legend()
plt.tight_layout()
plt.savefig(FIG / "selection_groupeC_maille.png", dpi=130, bbox_inches="tight")
plt.show()
"""
)

md(
    """
### 7.1 Pourquoi Tweedie n'est pas lance sur le groupe C

C'est un choix **argumente**, pas une omission. Trois elements convergent :

| Element | Mesure | Lecture |
|---|---|---|
| Variance de Pearson des residus a l'heure | **1,188** | 1,000 attendu sous Poisson — quasi conforme |
| Var/moy des 5 produits | **1,31 a 1,70** | le regime le plus proche de Poisson du catalogue |
| Contraste : Pearson a 15 min | **~31** | c'est **la** que la question se posait, et elle est tranchee |

Le rapport 6b conclut textuellement : *« A cette maille, rien ne plaide pour Tweedie. »*
Lancer Tweedie ici reviendrait a rejouer une experience deja tranchee, **sur la maille
ou l'argument statistique est le plus faible**.

Un point important sur la surdispersion a 15 min : elle n'est pas structurelle. La
variance de Pearson de ~31 est portee par **une seule fenetre sur onze** — celle de
l'evenement de mars 2026 — et la mediane des fenetres est de l'ordre de **2**. La
surdispersion est un **evenement**, pas une propriete de la serie.

### 7.2 Performance par produit et par pli
"""
)

code(
    """
par_pli = pd.read_csv(EXP_C / "par_pli.csv", encoding="latin-1")
dens = par_pli.pivot_table(index="produit", columns="pli", values="dens_heure")
dens.columns = [f"Pli {c} (densite %)" for c in dens.columns]

perf = h.set_index("produit")[["mae_modele", "meilleure_baseline", "mae_best", "gain_vs_best"]]
detail_c = perf.join(dens)
print(detail_c.round(2).to_string())
"""
)

code(
    """
fig, ax = plt.subplots(figsize=(9, 4.2))
for p in dens.index:
    style = "-o" if "Floussy" not in p else "-s"
    lw = 2.6 if "Floussy" in p else 1.3
    c = C_CHALLENGER if "Floussy" in p else C_NEUTRE
    ax.plot([1, 2, 3, 4], dens.loc[p].values, style, lw=lw, color=c, ms=5, label=p[:28])
ax.set_xticks([1, 2, 3, 4])
ax.set_xlabel("pli officiel")
ax.set_ylabel("densite horaire (% de creneaux non nuls)")
ax.set_title("Groupe C : 'Floussy Propre' quadruple sa densite — ses 4 plis\\nne mesurent pas la meme serie",
             loc="left", fontweight="bold", fontsize=10)
ax.legend(fontsize=7.5)
plt.tight_layout()
plt.savefig(FIG / "selection_groupeC_densite_plis.png", dpi=130, bbox_inches="tight")
plt.show()
"""
)

md(
    """
**Deux reserves nommees, qui ne changent pas la decision :**

- **`distribution cash express`** : marge de **+1,0 %** seulement contre le predicteur
  zero. C'est le membre le plus fragile du groupe ; sa decision tient, mais elle n'est
  pas demontree au sens statistique.
- **`Alimentation carte Floussy Propre`** : densite horaire **x4** du pli 1 au pli 4.
  Sa performance moyennee est dominee par le pli 4. Son verdict de maille reste
  toutefois **coherent pli par pli**, ce qui le rend robuste a cette reserve.

> ### Decision Groupe C : **LightGBM Poisson horaire conserve, inchange.**
> 5/5 produits battent leur meilleure baseline, gain median +6,1 %, ratio de volume
> 0,88 a 1,03, biais -0,068 a +0,020, arret anticipe sain (171 a 229 iterations).
"""
)

# ----------------------------------------------------------------- 8
md(
    """
## 8. Groupe B — analyse (2 produits)

Ce groupe demande un traitement different des deux autres, et l'analyse conduit a une
conclusion qui **sort du cadre d'une selection de modele**.

### 8.1 Fait n°1 — les deux produits sont une seule serie

`Paiement Commercant emission` et `Paiement commercant reception` ont ete compares
creneau par creneau sur la totalite de l'historique.
"""
)

code(
    """
identite = pd.DataFrame([
    ("Lignes appariees",                    "53 452", "0 orpheline de part et d'autre"),
    ("Creneaux comparables",                "53 240", "hors 212 masquages d'anomalie"),
    ("Valeurs IDENTIQUES",                  "53 240", "**100,0000 %**"),
    ("Valeurs differentes",                 "0",      "aucune, sur tout l'historique"),
    ("Correlation de Pearson",              "1,0000000000", "identite parfaite"),
    ("Difference absolue maximale",         "0",      "-"),
    ("Les NA tombent aux memes lignes",     "oui",    "meme les masquages coincident"),
    ("Emission > 0 et reception = 0",       "0",      "-"),
], columns=["mesure", "valeur", "commentaire"])

print(identite.to_string(index=False))
print("\\n=> Ce ne sont pas deux series correlees : ce sont DEUX FACES COMPTABLES")
print("   d'une meme transaction. Il n'y a qu'UNE serie a modeliser, pas deux.")
"""
)

md(
    """
### 8.2 Fait n°2 — cette serie est eteinte

La rupture est datee au **2025-10-20** (ni le 08/10 de l'EDA, ni le 16/11 du diagnostic
MM30 — les deux hypotheses initiales etaient fausses). La transition est brutale : un
jour, sans decroissance progressive.
"""
)

code(
    """
extinction = pd.DataFrame([
    ("3 premiers mois du developpement", 9.2, "regime actif"),
    ("3 derniers mois du developpement", 0.0, "**volume nul — aucune reprise**"),
], columns=["periode", "transactions_par_jour", "regime"])
print(extinction.to_string(index=False))

print("\\nConsequence sur le protocole officiel :")
print("  Les 4 plis officiels commencent tous APRES la rupture (pli 1 : 2025-10-06 -> 2025-11-30).")
print("  => Le groupe B n'est PAS EVALUABLE sur le protocole officiel du projet.")
"""
)

md(
    """
### 8.3 Fait n°3 — la preuve experimentale que le ML y est ininterpretable

L'option « fusionner B et C » a ete reellement testee. Son resultat sur les 2 produits
de B est la demonstration directe.
"""
)

code(
    """
optC = pd.DataFrame([
    (1, 0.195, 1.25),
    (2, 0.027, 2.74),
    (3, 0.008, 10.01),
    (4, 0.006, 8.4e9),
], columns=["pli", "MAE", "ratio_de_volume"])

print(optC.to_string(index=False))
print()
print("Lecture :")
print("  * Le MAE DIMINUE pli apres pli (0,195 -> 0,006) et parait excellent.")
print("  * Le ratio de volume DIVERGE de neuf ordres de grandeur.")
print()
print("Le MAE est minuscule parce que LA CIBLE EST NULLE. Le modele, tire par les")
print("5 produits actifs du groupe C, continue de predire du volume sur une serie morte.")
print("La MAE seule aurait declare cette configuration acceptable — seul le garde-fou")
print("de volume l'ecarte.")
"""
)

md(
    """
### 8.4 Conclusion sur le groupe B

Les trois faits se combinent en une conclusion qui n'est **pas** un choix de modele :

| Question | Reponse |
|---|---|
| Combien de series a modeliser ? | **Une**, pas deux (doublon comptable identique bit a bit) |
| Cette serie est-elle active ? | **Non** — eteinte depuis le 2025-10-20, sans reprise |
| Est-elle evaluable sur les plis officiels ? | **Non** — les 4 plis sont posterieurs a la rupture |
| Quel modele ML retenir ? | **Aucun** — la question est sans objet |

> ### Proposition : **sortir le groupe B de la Classe 1.**
>
> Aucun modele ML n'est adapte a une serie eteinte : ce n'est pas une limite des
> modeles testes, c'est une propriete de la donnee. Le traitement propose est une
> **regle de gestion non-ML** :
>
> 1. **Prevision = 0** pour les deux libelles, avec mention explicite « produit
>    inactif depuis le 2025-10-20 » — et non « prevision nulle », qui serait lue
>    comme un resultat de modele.
> 2. **Surveillance de reprise** : un suivi mensuel du volume ; si une reprise
>    durable est constatee, le produit est re-instruit avec le protocole du
>    groupe C.
> 3. **Signaler la redondance a l'equipe source** : deux libelles portant exactement
>    les memes valeurs comptent double dans toute moyenne non ponderee par produit.
>
> **Cette proposition n'est pas appliquee ici.** Le reclassement d'un produit hors de
> la Classe 1 est une decision de perimetre, qui releve de l'encadrant. Aucune ligne
> de `config.yaml` n'a ete modifiee.
"""
)

# ----------------------------------------------------------------- 9
md(
    """
## 9. Comparaison globale et analyse des compromis

## 10. Analyse des compromis

La regle de selection du projet interdit de declarer un gagnant sur la seule moyenne du
MAE. Huit criteres sont evalues.
"""
)

code(
    """
compromis = pd.DataFrame([
    ("LightGBM Poisson",   "oui",  "reference", "elevee",  "aucune",    "0,88-1,03", "-0,105 (meilleur)", "faible",  "bonne", "RETENU"),
    ("LightGBM Tweedie 1.3","oui", "-1,53 %",   "9/11",    "1 fenetre", "n.d.",      "-0,189 (+80 %)",    "faible",  "bonne", "rejete"),
    ("XGBoost Poisson",    "non",  "+5,97 %",   "0/11",    "generale",  "n.d.",      "-0,149",            "moyenne", "bonne", "rejete"),
    ("CatBoost Poisson",   "non",  "+4,45 %",   "1/11",    "10 fen.",   "n.d.",      "-0,118",            "elevee",  "bonne", "rejete"),
    ("HistGradientBoosting","non", "+10,73 %",  "1/11",    "10 fen.",   "n.d.",      "-0,198",            "moyenne", "moyenne","rejete"),
    ("Optuna sur LGBM",    "-",    "+0,06 %",   "-",       "-",         "-",         "-",                 "tres elevee","-",  "rejete"),
], columns=["Modele", "1. bat baseline", "2. gain vs actuel", "3. stabilite",
            "4. degradation", "5. ratio volume", "6. biais", "7. cout calcul",
            "8. interpretabilite", "Decision"])
compromis
"""
)

md(
    """
### 10.1 Les quatre leviers d'amelioration, et leur etat

Le projet a systematiquement explore les quatre leviers disponibles. **Tous sont
epuises**, et c'est ce faisceau qui rend la conclusion robuste.
"""
)

code(
    """
leviers = pd.DataFrame([
    ("Hyperparametres", "Optuna, etape 7",             "+0,06 % (15 min) / +0,49 % (heure)", "EPUISE — deux ordres de grandeur sous la dispersion inter-plis (D-061)"),
    ("Variables",       "ablations 8.4, ratios, dynamique", "aucun apport (C/C/D)",           "SATURE — 3 experiences independantes concluent que le canal features est sature"),
    ("Loi (objectif)",  "balayage complet de p sur 11 fenetres", "ecrasement vers zero",      "FERME — verdict B, biais degrade pour TOUT p"),
    ("Implementation",  "XGBoost, CatBoost, HistGB",   "+4,45 % a +10,73 %",                 "FERME — le booster n'est pas un levier"),
    ("Calendrier",      "Ramadan x creneau",           "+1,95 % en regime Ramadan",          "SEUL LEVIER OUVERT — voir section 12"),
], columns=["levier", "experience", "resultat", "statut"])

for _, r in leviers.iterrows():
    print(f"[{r.statut.split(' —')[0]:8s}] {r.levier:16s} | {r.resultat}")
    print(f"{'':11s} {r.experience}\\n")
"""
)

md(
    """
> **Le fait le plus instructif du projet.** Quatre leviers sur cinq sont fermes, et le
> seul qui ait produit un gain se situe **la ou la theorie le predisait** : l'interaction
> Ramadan x creneau, +1,95 % en regime Ramadan. Cela indique que le modele actuel exploite
> deja bien l'information disponible, et que les gains restants sont **calendaires**, pas
> algorithmiques. Changer de famille de modeles ne peut pas les atteindre.

### 10.2 Pourquoi les modeles statistiques specialises ne sont pas retenus

La consigne demande explicitement de ne pas utiliser Croston par reflexe, et d'expliquer
quand il est inutile.

**Croston / SBA — pourquoi c'est inadapte ici.** Croston decompose une demande
intermittente en deux processus : l'**intervalle** entre evenements et la **taille** des
evenements. Il apporte quelque chose quand la taille est variable et informative.

Ce n'est pas notre probleme. Sur nos series :

- la taille d'un evenement est **quasi constante** — un creneau non nul porte
  typiquement 1 ou 2 transactions ;
- le seul parametre reellement variable est le **taux d'occurrence** ;
- or c'est exactement ce qu'une regression de Poisson modelise, **directement et avec
  une meilleure calibration du volume**.

De plus, Croston ne produit pas un comptage entier calibre en volume, ne fournit pas de
ratio de volume interpretable, et ne peut pas exploiter le panel multi-produits ni les
variables calendaires qui portent le signal. **Il resoudrait un probleme que nous
n'avons pas, en perdant les proprietes dont nous avons besoin.**

**Les baselines statistiques, elles, sont bien presentes** — mais comme *barre a
franchir*, ce qui est leur role correct :
"""
)

code(
    """
baselines = pd.DataFrame([
    ("zero",                "predit 0 partout",             "detecte l'abstention — a fixe la maille du groupe C"),
    ("persistance",         "valeur du creneau precedent",  "barre naive de court terme"),
    ("moyenne_mobile_4s",   "moyenne 4 semaines, meme creneau", "**barre metier de reference du projet**"),
    ("naif_saisonnier",     "meme creneau, semaine precedente", "capte la saisonnalite hebdomadaire"),
    ("lissage_exponentiel", "SES, alpha ajuste sur l'entrainement seul", "barre lissee"),
], columns=["baseline", "definition", "role dans le projet"])
print(baselines.to_string(index=False))
"""
)

md(
    """
### 10.3 DeepAR et les modeles sequentiels profonds — branche fermee sans test

C'est la seule branche que l'audit a trouvee ouverte (code present, aucun resultat).
Elle est fermee ici, **par argument et non par mesure**, et ce statut est affiche
comme tel.

Trois raisons :

1. **Le prealable empirique manque.** Quatre implementations de gradient boosting ont
   ete evaluees sur le protocole officiel ; les trois challengers degradent le MAE de
   +4,45 % a +10,73 %. Rien n'indique qu'une famille plus complexe ferait mieux la ou
   des modeles bien adaptes aux comptages echouent.
2. **Le diagnostic pointe ailleurs.** Le seul gain mesure du projet est **calendaire**
   (Ramadan x creneau). Un modele sequentiel profond ne repond a aucune hypothese
   formulee sur ces series.
3. **Le compromis coût/interpretabilite est defavorable.** Le projet exige un ratio de
   volume, un biais lisible et une importance de variables exploitable en rapport de
   stage — proprietes qu'un LightGBM fournit nativement.

> **Statut honnete : ferme sans mesure.** Si un travail ulterieur produit les artefacts
> DeepAR sur les 11 memes fenetres, le notebook `comparaison_modeles_15min.ipynb` les
> integrera sans reecriture (format documente dans son §8). La conclusion actuelle ne
> s'appuie sur aucune valeur inventee.
"""
)

# ----------------------------------------------------------------- 11-12
md(
    """
## 11. Modele retenu par groupe

## 12. Architecture finale
"""
)

code(
    """
final = pd.DataFrame([
    ("Modele 1", "A", 13, "15 min", "15 min", "LightGBM", "poisson",
     "moyenne_mobile_4s", "MASE 0,856", "RETENU"),
    ("Modele 2", "C", 5,  "1 h", "1 h (15 min = /4)", "LightGBM", "poisson",
     "moyenne_mobile_4s", "+6,1 % median, 5/5", "RETENU"),
    ("(aucun)",  "B", 2,  "-", "-", "regle non-ML", "-",
     "-", "serie eteinte, non evaluable", "SORTIE DE CLASSE 1 proposee"),
], columns=["modele", "groupe", "n_produits", "maille_apprentissage", "maille_service",
            "famille", "objectif", "baseline_reference", "performance", "decision"])
final
"""
)

code(
    '''
print(r"""
                          CLASSE 1 — ML ADAPTE
                            (18 produits ML)
                                   |
              +--------------------+--------------------+
              |                                         |
              v                                         v
     MODELE 1 : LGBM 15 min                    MODELE 2 : LGBM horaire
     objectif poisson                          objectif poisson
     perimetre = produits_servis               perimetre = produits_servis
     13 produits                               5 produits
              |                                         |
              v                                         v
        Sous-groupe A                            Sous-groupe C
        maille service 15 min                    maille service 1 h
                                                 (15 min = cle uniforme /4)
        retrait                                  Virement emis vers un confrere
        versement propre                         Virement emis vers AWB
        versement tiers                          resiliation
        mobile to mobile em./rec.                distribution cash express
        mobile to mobile em./rec. Confrere       Alimentation carte Floussy Propre
        CMI TO WALLET
        Paiment facture                    - - - - - - - - - - - - - - - -
        payement binga                     Sous-groupe B (2 produits)
        emission cash express              serie unique + eteinte 2025-10-20
        Micro Paiement - Pmt com. em./rec. => regle non-ML, sortie proposee
                                           => decision encadrant

     NOMBRE TOTAL DE MODELES ML : 2
""")
'''
)

md(
    """
### 12.1 Le tableau final
"""
)

code(
    """
tableau_final = pd.DataFrame([
    ("A", "13 produits denses", "15 min", "LightGBM", "poisson", "moyenne_mobile_4s",
     "MASE 0,856 ; biais -0,105 (le meilleur mesure)", "RETENU"),
    ("C", "5 produits intermediaires", "1 h", "LightGBM", "poisson", "moyenne_mobile_4s",
     "5/5 battent leur baseline ; +6,1 % median", "RETENU"),
    ("B", "2 produits (1 serie reelle)", "-", "regle non-ML", "-", "-",
     "serie eteinte depuis 2025-10-20", "SORTIE proposee"),
], columns=["Groupe", "Produits", "Maille", "Modele", "Objectif",
            "Baseline de reference", "Gain / performance", "Decision"])
tableau_final
"""
)

code(
    """
rejetes = pd.DataFrame([
    ("LightGBM Tweedie (p=1,1/1,3/1,5/1,7)", "A", "-1,53 % MAE au mieux",
     "Gain sous le bruit (S/B 0,59) et biais degrade de +80 % sur 10/13 produits"),
    ("XGBoost Poisson",       "A", "+5,97 % MAE, 0/11 fenetres",
     "Degrade MAE, MASE, RMSE et biais simultanement"),
    ("CatBoost Poisson",      "A", "+4,45 % MAE, 1/11 fenetres",
     "Degrade toutes les metriques ; cout de calcul superieur"),
    ("HistGradientBoosting",  "A", "+10,73 % MAE, 1/11",
     "La plus forte degradation mesuree"),
    ("Optuna (HPO)",          "A+C", "+0,06 % / +0,49 %",
     "Gain deux ordres de grandeur sous la dispersion inter-plis (D-061)"),
    ("Tweedie sur groupe C",  "C", "non lance",
     "Pearson 1,188 ~ 1 : aucune surdispersion a justifier le test"),
    ("Croston / SBA",         "A+C", "non lance",
     "Taille d'evenement quasi constante : le probleme est le TAUX, que Poisson traite mieux"),
    ("ARIMA / SARIMA / Prophet", "A+C", "non lance",
     "Residus gaussiens inadaptes a 82-93 % de zeros ; pas de panel ni de calendaire"),
    ("Random Forest",         "A", "non lance",
     "Pas d'objectif Poisson natif ; les 4 boosters ont deja echoue"),
    ("DeepAR / RNN",          "A", "non lance",
     "Aucune hypothese ne le motive ; cout et opacite sans contrepartie attendue"),
    ("Modele par produit",    "C", "instruit, rejete",
     "Produits homogenes ; 'produit' en categorielle differencie deja ; cout x5"),
    ("Fusion B + C",          "B+C", "teste",
     "Ratio de volume 8,4e9 au pli 4 sur les produits de B"),
], columns=["Modele", "Groupe", "Resultat", "Pourquoi rejete"])
rejetes
"""
)

# ----------------------------------------------------------------- 13-14
md(
    """
## 13. Limites

Ces limites sont **portees au dossier**, pas minimisees.

| # | Limite | Portee |
|---|---|---|
| 1 | **Aucun ecart n'est statistiquement significatif** | Les seuils (< 1 %, 1-3 %, > 3 %) sont des regles pratiques, pas des tests. Aucun modele ne peut etre declare significativement meilleur — c'est d'ailleurs l'argument central pour garder le plus simple |
| 2 | **Couverture inegale des artefacts** | Tweedie 1.1/1.5/1.7 et XGBoost n'ont qu'un resultat global : l'etape 11 n'a pas exporte de detail par fenetre ni par produit. Ils sont absents des analyses de stabilite par produit |
| 3 | **Deux campagnes, deux references** | LightGBM Poisson mesure a 2,4027 et 2,4218 (+0,79 %). Chaque challenger est compare a la reference de sa campagne, mais cela fixe le plancher d'interpretabilite |
| 4 | **Protocoles differents entre A et C** | A : 11 fenetres glissantes. C : 4 plis officiels. Les deux groupes ne sont pas comparables entre eux — seulement chacun a ses propres baselines |
| 5 | **L'arret anticipe consomme la validation** | Limite documentee en 6b : les MAE de validation sont legerement optimistes. Elle affecte toutes les configurations identiquement, donc le classement tient |
| 6 | **Moyenne non ponderee** | Un produit de 500 transactions pese autant qu'un produit de 100 000. Les deux Micro Paiement, identiques, comptent double |
| 7 | **Le groupe C n'a jamais ete evalue sur le test scelle** | Contrairement au groupe A. Sa performance de test est inconnue |
| 8 | **`Floussy Propre` viole la stationnarite** | Densite x4 entre pli 1 et pli 4 ; ses plis ne mesurent pas la meme serie |
| 9 | **`distribution cash express` : marge de +1,0 %** | Le membre le plus fragile du groupe C |
| 10 | **DeepAR ferme sans mesure** | Argument, pas experience. Statut affiche comme tel |
| 11 | **Les performances de validation NE SONT PAS les performances finales** | Le test scelle sera ouvert a la toute derniere etape |

## 14. Prochaines etapes — avant le test final
"""
)

code(
    """
avant_test = pd.DataFrame([
    (1, "Arbitrage encadrant sur le groupe B", "Valider la sortie de Classe 1 et la regle non-ML, ou demander un traitement different", "BLOQUANT"),
    (2, "Signaler les doublons comptables", "Paiement Commercant em./rec. et les Micro Paiement sont identiques bit a bit : ils comptent double dans toute moyenne", "important"),
    (3, "Decider de la restitution 15 min du groupe C", "La cle uniforme /4 est demontree, mais son service releve du besoin metier", "metier"),
    (4, "Trancher les decisions en attente", "changement d'heure, calendrier a corriger, batch 'Virement recu'", "important"),
    (5, "Verrouiller l'architecture", "Aucune modification de modele apres l'ouverture du test", "BLOQUANT"),
    (6, "Reentrainer sur tout le developpement", "Modeles finaux entraines sur 2025-01-01 -> 2026-05-17 avec les iterations retenues", "technique"),
    (7, "Ouvrir le test scelle — UNE SEULE FOIS", "2026-05-18 -> 2026-07-27. Aucune selection, aucun reglage ne doit suivre", "FINAL"),
], columns=["ordre", "action", "detail", "criticite"])

for _, r in avant_test.iterrows():
    print(f"{r.ordre}. [{r.criticite:9s}] {r.action}")
    print(f"                 {r.detail}\\n")
"""
)

md(
    """
---

## Conclusion

> **LightGBM Poisson reste le meilleur compromis, et aucun autre modele n'apporte une
> amelioration suffisamment robuste pour justifier sa complexite.**

Ce n'est pas un resultat par defaut. Il repose sur :

- **8 configurations** comparees sur 11 fenetres identiques (groupe A) ;
- **16 entrainements** sur 4 plis officiels (groupe C) ;
- **4 leviers d'amelioration** systematiquement explores et epuises ;
- **12 familles de modeles** fermees, dont 6 par mesure et 6 par argument statistique
  explicite.

Le critere qui tranche n'est pas le MAE — sur lequel Tweedie 1.3 gagne — mais le
**biais**, ou LightGBM Poisson domine **tous** les modeles testes sans exception. Pour
un objectif de dimensionnement de guichets, une prevision legerement moins precise mais
bien calibree vaut mieux qu'une prevision plus precise qui sous-estime systematiquement
l'affluence.

**Nombre total de modeles ML finaux : 2.**

> **Rappel final.** Aucune des performances citees dans ce notebook n'est une
> performance de test. Le jeu scelle (2026-05-18 -> 2026-07-27) n'a pas ete ouvert et
> ne le sera qu'apres verrouillage de l'architecture.
"""
)

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

SORTIE.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"Ecrit : {SORTIE}  ({len(cells)} cellules)")
