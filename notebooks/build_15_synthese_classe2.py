"""Construit notebooks/15_synthese_classe2.ipynb.

Notebook de PRESENTATION de la Classe 2, destine a l'encadrant et au memoire :
il retrace le diagnostic, la strategie et la validation des trois produits, puis
formalise le gel avant l'ouverture du test.

Aucun modele ML, aucun Optuna, aucun balayage de fenetres, aucun acces au test.
"""

from __future__ import annotations

import nbformat as nbf

PREAMBULE = """
import os
import sys
from pathlib import Path

RACINE = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))
os.chdir(RACINE)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config_loader import load_config
from src.models import data_preparation as prep
from src.models import validate_subgroup_B as B
from src.models import validate_retour_cash_express as R

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 60)
plt.rcParams.update({
    "figure.figsize": (11, 4.5), "figure.dpi": 110, "axes.grid": True,
    "grid.alpha": 0.3, "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 10,
})

# Palette stable dans tout le notebook : une couleur par produit.
COULEURS = {
    "Virement re\\u00e7u": "#2a6f97",
    "Annulation cash express": "#e07a5f",
    "Retour Cash Express": "#3d8168",
}

config = load_config()
developpement = prep.decouper_developpement(config, prep.charger_variables(config, "jour"))
plis = prep.generer_plis(config, developpement)
feries = B.charger_feries_chomes(config)

DEBUT_TEST = pd.Timestamp(config["decoupage"]["date_debut_test"])
FIN_TEST = pd.Timestamp("2026-07-27")

# Les trois produits, leur strategie gelee et la fonction qui la calcule.
CLASSE_2 = {
    "Virement re\\u00e7u": ("r\\u00e8gle paie mensuelle", "regle_paie",
                       lambda s: B.regle_paie_mensuelle(s, feries)),
    "Annulation cash express": ("MM7", "mm7", B.regle_moyenne_mobile),
    "Retour Cash Express": ("MM56", "mm56", R.MM56_CONVENTION_GELEE),
}

series = {p: B.serie_journaliere(developpement, p) for p in CLASSE_2}

print(f"P\\u00e9riode de d\\u00e9veloppement : {developpement['date'].min().date()} \\u2192 {developpement['date'].max().date()}")
print(f"Test final : {DEBUT_TEST.date()} \\u2192 {FIN_TEST.date()}  \\U0001f512 SCELL\\u00c9 (non ouvert)")
print(f"Plis officiels : {len(plis)}, dur\\u00e9e {config['decoupage']['validation']['duree_pli_jours']} j, "
      f"strat\\u00e9gie {config['decoupage']['validation']['strategie']}")
"""

BACKTEST = """
def backtest_produit(produit):
    \"\"\"Backtest complet d'un produit : strategie + 5 baselines officielles.\"\"\"
    _, nom, fonction = CLASSE_2[produit]
    serie = series[produit]
    resultats = B.backtester_produit(serie, config, plis, fonction(serie), nom)
    return nom, resultats, B.comparer_a_la_reference(resultats, nom)

RESULTATS = {}
for produit in CLASSE_2:
    nom, resultats, gains = backtest_produit(produit)
    RESULTATS[produit] = {"nom": nom, "resultats": resultats, "gains": gains}
    moyennes = resultats.groupby("methode")[["mae", "rmse", "mase", "biais"]].mean()
    print(f"{produit:26s} | MAE {moyennes.loc[nom, 'mae']:10.4f} "
          f"| MASE {moyennes.loc[nom, 'mase']:.4f} "
          f"| gain {gains['gain'].mean():+7.2%} "
          f"| plis {int(gains['gagne'].sum())}/4")
"""

CELLULES: list[tuple[str, str]] = [
    ("md", """# Classe 2 — Analyse, sélection des stratégies et validation

### Prévision de l'activité des produits à faible densité / séries intermittentes

---

**Objectif.** Présenter l'ensemble du travail mené sur les trois produits pour
lesquels le projet a retenu une **règle métier ou une statistique simple** plutôt
qu'un modèle d'apprentissage, puis **geler** ces décisions avant l'unique
ouverture du test final.

**Périmètre.** Trois produits, maille **jour** :

| Produit | Stratégie retenue | Verdict |
|---|---|---|
| Virement reçu | Règle paie mensuelle | 🟢 **A** — validée |
| Annulation Cash Express | MM7 | 🟡 **B** — prometteuse, non concluante |
| Retour Cash Express | MM56 | 🟢 **A** — validée |

**Date.** 2026-08-16 — étape de synthèse et de gel.

**Statut du test final.** `2026-05-18 → 2026-07-27` — 🔒 **SCELLÉ**. Aucune
donnée postérieure au 2026-05-17 n'est lue dans ce notebook, et la vérification
en est faite en §11.

> **Nature de cette étape.** Les études individuelles sont terminées. Ce notebook
> ne relance aucune recherche : ni Optuna, ni modèle ML, ni nouvelles variables,
> ni balayage de fenêtres. Toute amélioration identifiée est documentée comme
> *piste future* et **n'est pas implémentée**."""),

    ("code", PREAMBULE.strip()),

    ("md", """---

## 1. Positionnement de la Classe 2

### 1.1 Pourquoi ces produits sortent du pipeline ML principal

Le pipeline ML du projet (LightGBM Poisson) est conçu pour des séries **denses**,
où chaque période porte un volume et où le modèle peut apprendre un profil
intra-journalier, un effet calendaire et une dynamique récente. Les trois produits
de la Classe 2 violent cette hypothèse, chacun à sa manière :

- ils sont **à faible densité** ou **intermittents** — la cible est nulle une
  grande partie du temps ;
- leur **signal prédictif est faible ou nul** au-delà du niveau courant ;
- une perte de comptage y pousse le modèle vers la **prédiction de zéro**, qui
  obtient de bonnes métriques d'erreur tout en ne prévoyant **aucun volume** ;
- une règle simple y est **plus interprétable** et **au moins aussi bonne**.

Le point décisif est le troisième. Sur ces séries, le MAE **récompense
l'abstention** : prévoir zéro partout est souvent gagnant en MAE. C'est pourquoi
l'évaluation de la Classe 2 s'appuie systématiquement sur des garde-fous de
calibration (ratio de volume, biais) en plus des métriques d'erreur.

### 1.2 Caractéristiques communes et différences"""),

    ("code", """caracterisation = pd.DataFrame([
    {"Produit": "Virement re\\u00e7u", "Nature de la s\\u00e9rie": "\\u00e9v\\u00e9nementielle",
     "Difficult\\u00e9 principale": "concentration sur les journ\\u00e9es de paie",
     "Ce qu'il faut estimer": "une DATE (calendaire)"},
    {"Produit": "Annulation Cash Express", "Nature de la s\\u00e9rie": "niveau local variable",
     "Difficult\\u00e9 principale": "d\\u00e9rive rapide du niveau",
     "Ce qu'il faut estimer": "un niveau R\\u00c9ACTIF"},
    {"Produit": "Retour Cash Express", "Nature de la s\\u00e9rie": "niveau faible, croissance lente",
     "Difficult\\u00e9 principale": "forte intermittence",
     "Ce qu'il faut estimer": "un niveau STABLE"},
])
caracterisation"""),

    ("code", """audit = pd.DataFrame({
    produit: B.decrire_serie(serie) for produit, serie in series.items()
}).T
audit[["debut", "fin", "n_observes", "n_jours_actifs", "part_zeros_pct",
       "moyenne", "mediane", "maximum", "volume_total"]]"""),

    ("md", """**Lecture.** Les trois séries sont à des **échelles totalement différentes** :
le volume total va de 290 (Retour CE) à 1 921 364 (Virement reçu), soit un facteur
6 600. C'est la raison pour laquelle les MAE absolues ne seront **jamais**
comparées entre produits (§7).

La part de zéros distingue nettement les trois régimes : 32,7 % pour Virement reçu
(ce sont les week-ends, structurellement nuls), 18,4 % pour Annulation CE (bruit
de comptage de faible intensité), **59,0 %** pour Retour CE (véritable
intermittence)."""),

    ("md", """---

## 2. Méthodologie générale

Le protocole est **identique pour les trois produits** — c'est la condition pour
que les verdicts soient comparables entre eux.

### 2.1 Séparation développement / test

```
  2025-01-15                                    2026-05-17 │ 2026-05-18      2026-07-27
      ├──────────── DÉVELOPPEMENT (488 jours) ───────────────┤ ├─── TEST (71 j) ───┤
      │        diagnostic, calibrage, backtesting            │ │   🔒 SCELLÉ       │
```

La séparation est **temporelle**, jamais aléatoire : un tirage aléatoire
placerait du futur dans l'entraînement et invaliderait toute l'évaluation.

### 2.2 Les 4 plis officiels, à fenêtre extensible"""),

    ("code", """description_plis = pd.DataFrame([{
    "pli": pli.numero,
    "train": f"{pli.debut_entrainement.date()} \\u2192 {pli.fin_entrainement.date()}",
    "jours train": (pli.fin_entrainement - pli.debut_entrainement).days + 1,
    "validation": f"{pli.debut_validation.date()} \\u2192 {pli.fin_validation.date()}",
    "jours validation": (pli.fin_validation - pli.debut_validation).days + 1,
} for pli in plis])
description_plis"""),

    ("code", """fig, ax = plt.subplots(figsize=(11, 3.2))
for pli in plis:
    y = -pli.numero
    ax.barh(y, (pli.fin_entrainement - pli.debut_entrainement).days + 1,
            left=pli.debut_entrainement, height=0.55,
            color="#4a6fa5", edgecolor="white", label="Entra\\u00eenement" if pli.numero == 1 else None)
    ax.barh(y, (pli.fin_validation - pli.debut_validation).days + 1,
            left=pli.debut_validation, height=0.55,
            color="#e9c46a", edgecolor="white", label="Validation" if pli.numero == 1 else None)

ax.barh(-5, (FIN_TEST - DEBUT_TEST).days + 1, left=DEBUT_TEST, height=0.55,
        color="#c1121f", alpha=0.85, edgecolor="white", label="Test \\U0001f512 SCELL\\u00c9")
ax.axvline(DEBUT_TEST, color="#c1121f", ls="--", lw=1.5)
ax.text(DEBUT_TEST, -5.75, "  gel au 2026-05-18", color="#c1121f", fontsize=9, va="top")

ax.set_yticks([-1, -2, -3, -4, -5])
ax.set_yticklabels(["pli 1", "pli 2", "pli 3", "pli 4", "TEST"])
ax.set_title("Protocole de validation temporelle \\u2014 fen\\u00eatre extensible")
ax.legend(loc="lower left", frameon=False, ncol=3)
plt.tight_layout(); plt.show()"""),

    ("md", """**Fenêtre extensible.** Les quatre entraînements partent tous de la même date et
s'allongent ; seule la fenêtre de validation se déplace. Chaque pli ajoute donc de
l'historique au précédent, ce qui reproduit la situation réelle d'exploitation.

**Conséquence importante**, utilisée en §11 : la validation du pli *k* appartient
au **train** du pli *k+1*. Un contrôle anti-fuite qui l'ignorerait signalerait une
fuite inexistante.

### 2.3 Métriques et baselines

| Métrique | Rôle |
|---|---|
| **MAE** | Erreur principale, comparaison à la baseline métier |
| RMSE | Sensibilité aux grosses erreurs |
| MASE | Erreur rapportée au naïf saisonnier **du train** |
| Biais signé | Détecte une sur/sous-estimation systématique |
| Ratio de volume | **Garde-fou** : une méthode qui ne prévoit aucun volume est démasquée |

Les **5 baselines officielles** du projet sont utilisées, aucune ajoutée :
`zéro`, `persistance`, `naïf saisonnier`, `moyenne mobile 4 semaines`,
`lissage exponentiel`.

La **moyenne mobile 4 semaines** est la baseline **de décision** : c'est l'outil
de pilotage réellement affiché aujourd'hui chez Wafacash. Une stratégie qui ne la
bat pas n'a aucune justification opérationnelle."""),

    ("md", """---

## 3. Le « train » de la Classe 2 — ce qui remplace l'apprentissage

Cette section répond à une question de lecture fréquente : **où est
l'entraînement, s'il n'y a pas de modèle ?**

Il n'y a pas d'apprentissage au sens ML — pas de descente de gradient, pas de
poids ajustés, pas d'hyperparamètres. Mais il y a bien un **calibrage sur le
passé**, et il obéit exactement aux mêmes règles de séparation temporelle.

```
        ┌──────────────────── TRAIN (passé connu) ────────────────────┐
        │  Virement reçu  → médiane des 3 derniers événements de paie │
        │  Annulation CE  → moyenne des 7 derniers jours              │
        │  Retour CE      → moyenne des 56 derniers jours             │
        └──────────────────────────┬──────────────────────────────────┘
                                   ↓
                          ORIGINE DE PRÉVISION  (fin du train)
                                   ↓
                    prévision de la fenêtre de VALIDATION
                                   ↓
              métriques (MAE, RMSE, MASE, biais, ratio de volume)
                                   ↓
                    origine suivante → le train s'allonge
                                   ↓
                        ... 4 fois (4 plis officiels)
                                   ↓
        ═══════════ TEST FINAL, ouvert une seule fois, jamais ici ═══════════
```

**Ce qui joue le rôle du train :** la fenêtre d'historique sur laquelle la
statistique est calculée — 7 jours, 56 jours, ou les 3 derniers événements de paie.

**Comment la calibration est reconstruite à chaque origine :** la fenêtre est
recalculée à partir des seules données antérieures à l'origine. Une fenêtre
calculée une fois pour toutes sur l'ensemble de la série serait une fuite.

**Pourquoi aucune donnée future n'est utilisée :** les trois règles s'écrivent en
passé strict (`shift(1)` avant toute agrégation), et cette propriété est
**testée empiriquement** par injection de futur, pas seulement affirmée (§11)."""),

    ("code", BACKTEST.strip()),

    ("md", """---

## 4. Virement reçu — la règle paie mensuelle

### 4.1 Diagnostic de la série"""),

    ("code", """produit = "Virement re\\u00e7u"
serie_vr = series[produit]
pd.Series(B.decrire_serie(serie_vr)).to_frame("valeur")"""),

    ("md", """### 4.2 Concentration des volumes

Le fait structurant du produit : quelques journées portent l'essentiel du volume."""),

    ("code", """SEUIL_BATCH = 50_000  # sans ambigu\\u00eft\\u00e9 : q99 = 98 323, le reste plafonne \\u00e0 ~20 000
connue_vr = serie_vr.dropna()
evenements = connue_vr[connue_vr > SEUIL_BATCH]
print(f"Journ\\u00e9es \\u00e0 plus de {SEUIL_BATCH:,} transactions : {len(evenements)}")
print(f"Volume port\\u00e9 par ces journ\\u00e9es : {evenements.sum():,.0f} sur {connue_vr.sum():,.0f} "
      f"soit {100 * evenements.sum() / connue_vr.sum():.1f} %")
print(f"Elles repr\\u00e9sentent {100 * len(evenements) / len(connue_vr):.1f} % des jours.")"""),

    ("code", """fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4), gridspec_kw={"width_ratios": [2.2, 1]})

ax1.plot(connue_vr.index, connue_vr.values, lw=0.8, color=COULEURS[produit])
ax1.scatter(evenements.index, evenements.values, color="#c1121f", s=45, zorder=5,
            label=f"{len(evenements)} journ\\u00e9es de paie (> {SEUIL_BATCH:,})")
ax1.set_title("Virement re\\u00e7u \\u2014 volume journalier")
ax1.set_ylabel("transactions"); ax1.legend(frameon=False)

part = [evenements.sum(), connue_vr.sum() - evenements.sum()]
ax2.pie(part, labels=[f"{len(evenements)} jours\\nde paie", "les 470\\nautres jours"],
        autopct="%1.0f%%", colors=["#c1121f", "#dfe7ec"], startangle=90,
        wedgeprops={"edgecolor": "white"})
ax2.set_title("R\\u00e9partition du volume total")
plt.tight_layout(); plt.show()"""),

    ("md", """**Prévoir ce produit, c'est prévoir *quand* tombent 17 journées.** Une méthode de
niveau (moyenne mobile, lissage) dilue nécessairement cette masse sur plusieurs
jours et se trompe donc deux fois : elle rate l'événement et gonfle les jours
ordinaires.

### 4.3 Analyse calendaire"""),

    ("code", """profil = pd.DataFrame({
    "moyenne": connue_vr.groupby(connue_vr.index.dayofweek).mean(),
    "m\\u00e9diane": connue_vr.groupby(connue_vr.index.dayofweek).median(),
    "n jours actifs": connue_vr.groupby(connue_vr.index.dayofweek).apply(lambda s: int((s > 0).sum())),
    "n jours": connue_vr.groupby(connue_vr.index.dayofweek).size(),
})
profil.index = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]
profil.round(1)"""),

    ("md", """**Le week-end est structurellement nul** (140 jours sur 140). Les 32,7 % de zéros
*sont* le week-end : il ne s'agit pas d'intermittence mais d'une fermeture. En
semaine, le produit est actif tous les jours.

### 4.4 Hypothèse de paie et 4.5 pourquoi une règle plutôt qu'un modèle

Les 17 événements se concentrent en **fin de mois**, ce qui oriente vers une
origine métier : le versement des salaires. Si cette hypothèse est vraie, la date
est **annonçable à l'avance** à partir du seul calendrier — et c'est ce qui rend
une règle supérieure à un modèle : elle peut **s'engager** sur un jour unique là
où un modèle à perte Poisson répartit la masse par prudence."""),

    ("code", """jour_du_mois = pd.DataFrame({
    "valeur": connue_vr, "jour_du_mois": connue_vr.index.day,
})
profil_mois = jour_du_mois.groupby("jour_du_mois")["valeur"].mean()

fig, ax = plt.subplots(figsize=(11, 3.6))
couleurs_barres = ["#c1121f" if j >= 26 or j <= 3 else "#9db4c0" for j in profil_mois.index]
ax.bar(profil_mois.index, profil_mois.values, color=couleurs_barres)
ax.set_title("Virement re\\u00e7u \\u2014 volume moyen par jour du mois (fin/d\\u00e9but de mois en rouge)")
ax.set_xlabel("jour du mois"); ax.set_ylabel("volume moyen")
plt.tight_layout(); plt.show()"""),

    ("md", """### 4.6 Définition exacte de la règle

$$\\hat{y}(t) = \\begin{cases}
\\mathrm{med}\\{v_1, v_2, v_3\\} & \\text{si } t \\text{ est un jour de paie} \\\\
\\frac{1}{7}\\sum_{i=1}^{7} y^{\\ast}(t-i) & \\text{sinon}
\\end{cases}$$

où $v_1, v_2, v_3$ sont les volumes des **3 derniers jours de paie antérieurs à
$t$**, et $y^{\\ast}$ est la série **privée de ses jours de paie**.

Deux choix méritent d'être justifiés :

- **médiane et non moyenne** : un événement aberrant déplacerait la moyenne de
  tous les mois suivants ;
- **exclusion des jours de paie du niveau courant** : sans elle, un batch de
  95 000 resterait sept jours dans la fenêtre et gonflerait tous les jours ouvrés
  suivants.

**Détection du jour de paie**, dérivée du seul calendrier :

1. repérer le **dernier jour ouvré du mois** (ni week-end, ni férié chômé) ;
2. si ce jour est un **vendredi**, l'événement bascule au **lundi ouvré suivant**.

### 4.7 Gestion des vendredis — une règle probabiliste, pas déterministe

C'est le point où la documentation historique a dû être corrigée."""),

    ("code", """est_paie = B.jours_de_paie(serie_vr.index, feries)
dates_reelles = set(evenements.index)
dates_regle = set(est_paie[est_paie].index)

vrais_positifs = dates_regle & dates_reelles
print(f"\\u00c9v\\u00e9nements r\\u00e9els        : {len(dates_reelles)}")
print(f"Dates d\\u00e9sign\\u00e9es        : {len(dates_regle)}")
print(f"Vrais positifs        : {len(vrais_positifs)}")
print(f"Faux positifs         : {len(dates_regle - dates_reelles)}")
print(f"Faux n\\u00e9gatifs         : {len(dates_reelles - dates_regle)}")
print()
print(f"\\u2192 D\\u00e9tection : {len(vrais_positifs)}/{len(dates_reelles)} \\u2014 et non 16/16 "
      "comme l'annon\\u00e7ait un rapport ant\\u00e9rieur.")"""),

    ("md", """**Correction documentaire.** Le rapport `test_batch_produits.md` annonçait
« 16 mois sur 16 » : cette lecture confondait *l'existence* d'un événement par
mois de paie (vraie) avec *la prédictibilité de sa date* (moins bonne).

De même, le report du vendredi est vérifié **6 fois sur 9**, et non 5/5 — la
documentation antérieure ne comptait que les reports observés, sans compter les
vendredis payés le jour même. C'est un **biais de sélection**.

Les 3 exceptions (janvier, février, août 2025) sont toutes **antérieures aux plis
de validation**. Les 6 derniers vendredis consécutifs ont tous été reportés.

> **La règle reste très largement le bon pari** : appliquer le report divise la
> MAE par 6,7 (976 contre 6 527). Mais elle est **probabiliste, pas
> déterministe**, et c'est ainsi qu'elle doit être présentée.

### 4.8–4.10 Backtesting, baselines et résultats par pli"""),

    ("code", """res_vr = RESULTATS[produit]
print("Moyenne des 4 plis, toutes m\\u00e9thodes :")
display(res_vr["resultats"].groupby("methode")[["mae", "rmse", "mase", "biais"]]
        .mean().sort_values("mae").round(3))
print("\\nR\\u00e9sultats par pli, contre la baseline m\\u00e9tier :")
display(res_vr["gains"].round(4))"""),

    ("md", """La meilleure baseline est le **prédicteur zéro** (MAE 3 932) — signe que la série
est si concentrée que ne rien prévoir bat toutes les méthodes de niveau. La règle
le bat de **75,2 %**, sur 4 plis sur 4.

### 4.11 Robustesse

Gains de +73,4 % à +92,0 %, écart-type 8,4 pp, **aucun pli perdu**. Le ratio de
volume sur les jours de paie est de **0,978** : la règle restitue 97,8 % du volume
des méga-batchs, là où les modèles à perte Poisson n'en restituaient que 13 à 29 %.

### 4.12 Limites

1. Les plis de validation ne contiennent **aucune exception** au report du
   vendredi : le gain de 84,9 % est mesuré dans des conditions favorables.
2. Seulement **7 jours de paie** dans la validation réunie (224 jours).
3. Une exception non anticipée coûterait ~3 400 de MAE, ramenant la règle au
   niveau du prédicteur zéro sans passer dessous.
4. Le seuil de 50 000 est une convention, non ambiguë sur cette série.

### 4.13 Verdict : 🟢 A — STRATÉGIE VALIDÉE

Contrat temporel respecté, définition sans ambiguïté algorithmique, supériorité
robuste (4/4 plis, marge d'un ordre de grandeur), aucune information indisponible
pour *appliquer* la règle. Réserve documentée sur la convention du vendredi."""),

    ("md", """---

## 5. Annulation Cash Express — MM7

### 5.1 Diagnostic et 5.2 dynamique temporelle"""),

    ("code", """produit = "Annulation cash express"
serie_ace = series[produit]
connue_ace = serie_ace.dropna()
display(pd.Series(B.decrire_serie(serie_ace)).to_frame("valeur"))

trimestres = connue_ace.groupby(connue_ace.index.to_period("Q")).mean()
print("\\nMoyenne par trimestre :")
print(trimestres.round(2).to_string())"""),

    ("code", """fig, ax = plt.subplots(figsize=(11, 3.8))
ax.plot(connue_ace.index, connue_ace.values, lw=0.7, color="#c9c9c9", label="observ\\u00e9")
ax.plot(connue_ace.index, connue_ace.rolling(7, min_periods=7).mean(),
        lw=2, color=COULEURS[produit], label="niveau local (MM7)")
ax.set_title("Annulation Cash Express \\u2014 un niveau local qui d\\u00e9rive vite")
ax.set_ylabel("transactions"); ax.legend(frameon=False)
plt.tight_layout(); plt.show()

print(f"Rapport entre le trimestre le plus haut et le plus bas : "
      f"x{trimestres.max() / trimestres.min():.1f}")"""),

    ("md", """**Le niveau varie d'un facteur 3,9 en un trimestre.** C'est le fait qui commande
le choix d'une fenêtre **courte** : une fenêtre longue mettrait des mois à
rattraper une telle dérive.

### 5.3 ACF et saisonnalité"""),

    ("code", """acf_ace = R.acf_journaliere(serie_ace, [1, 2, 3, 4, 5, 6, 7, 14, 21, 28])

fig, ax = plt.subplots(figsize=(11, 3.4))
couleurs_acf = ["#c1121f" if lag in (7, 14, 21, 28) else COULEURS[produit]
                for lag in acf_ace["lag"]]
ax.bar(acf_ace["lag"].astype(str), acf_ace["acf"], color=couleurs_acf)
ax.axhline(0, color="black", lw=0.8)
ax.set_title("Annulation CE \\u2014 ACF journali\\u00e8re (lags hebdomadaires en rouge)")
ax.set_xlabel("lag (jours)"); ax.set_ylabel("autocorr\\u00e9lation")
plt.tight_layout(); plt.show()
acf_ace.round(4)"""),

    ("md", """**Le lag 7 ne se détache pas de ses voisins.** Il n'y a pas de pic hebdomadaire :
la décroissance lente et régulière est la signature d'un **niveau local dérivant
lentement**, sans cycle. Le profil hebdomadaire est d'ailleurs plat (2,56 à 3,60
selon le jour, aucun jour nul).

### 5.4 Pourquoi une moyenne mobile courte, et 5.5 définition de MM7

Il n'y a **rien d'autre qu'un niveau** à estimer, et ce niveau bouge vite. Une
moyenne mobile courte est l'estimateur naturel de ce régime. La fenêtre de 7 jours
a de plus l'avantage d'être un **cycle calendaire entier**, donc insensible au jour
de semaine — ce qui est exactement souhaitable sur un profil plat.

$$\\hat{y}(t) = \\frac{1}{7}\\sum_{i=1}^{7} y(t-i)$$

Implémentation : `serie.shift(1).rolling(7, min_periods=7).mean()`. Le `shift(1)`
**précède** le `rolling` : la fenêtre s'arrête à $t-1$.

### 5.6–5.8 Backtesting, baselines et résultats par pli"""),

    ("code", """res_ace = RESULTATS[produit]
print("Moyenne des 4 plis, toutes m\\u00e9thodes :")
display(res_ace["resultats"].groupby("methode")[["mae", "rmse", "mase", "biais"]]
        .mean().sort_values("mae").round(4))
print("\\nR\\u00e9sultats par pli, contre la baseline m\\u00e9tier :")
display(res_ace["gains"].round(4))"""),

    ("md", """### 5.9 Stabilité — pourquoi la moyenne ne suffit pas

C'est le cœur du verdict B, et il mérite d'être rendu **visible**."""),

    ("code", """gains_ace = res_ace["gains"]
fig, ax = plt.subplots(figsize=(11, 3.8))
couleurs_plis = ["#3d8168" if g > 0 else "#c1121f" for g in gains_ace["gain"]]
ax.bar(gains_ace["pli"].astype(str), 100 * gains_ace["gain"], color=couleurs_plis)
ax.axhline(0, color="black", lw=1)
moyenne = 100 * gains_ace["gain"].mean()
ax.axhline(moyenne, color="#2a6f97", ls="--", lw=2, label=f"gain moyen {moyenne:+.1f} %")
ax.set_title("Annulation CE \\u2014 le gain moyen masque un signe qui change de pli en pli")
ax.set_xlabel("pli"); ax.set_ylabel("gain vs moyenne mobile 4s (%)")
ax.legend(frameon=False)
plt.tight_layout(); plt.show()

print(f"gain moyen  : {gains_ace['gain'].mean():+.2%}")
print(f"\\u00e9cart-type  : {gains_ace['gain'].std():.2%}")
print(f"plis gagn\\u00e9s : {int(gains_ace['gagne'].sum())}/4")
print(f"\\n\\u2192 La dispersion vaut {gains_ace['gain'].std() / abs(gains_ace['gain'].mean()):.1f} "
      "fois le gain : le signe du r\\u00e9sultat change d'un pli \\u00e0 l'autre.")"""),

    ("md", """### 5.10 Pourquoi le verdict est B — et pourquoi ce n'est pas un échec

> **+5,9 % en moyenne n'est pas une preuve de supériorité.**

Trois constats l'établissent :

1. **2 plis gagnés sur 4** — le signe du résultat n'est pas stable ;
2. **l'écart-type du gain (10,2 pp) dépasse le gain lui-même (5,9 %)** ;
3. contre la meilleure baseline (lissage exponentiel), MM7 est à **−1,1 %**.

**Ce qui n'est pas démontré, c'est la *supériorité* de MM7 — pas son
*adéquation*.** Les trois méthodes de niveau (MM7, lissage exponentiel, moyenne
mobile 4 semaines) se tiennent à moins de 6 % les unes des autres, soit **moins de
0,2 transaction par jour** sur une série dont la moyenne est 3,2/jour.

MM7 est donc **utilisable et gelable** : bien définie, sans fuite, sans dépendance
externe, cohérente avec la structure de la série, et aucune méthode disponible ne
fait significativement mieux. Un verdict B est une **conclusion méthodologique
honnête**, pas un échec à corriger : il dit exactement ce que les données
permettent d'affirmer, et rien de plus.

### 5.11 Limites

1. Les plis 1 et 2 sont dominés par le **changement de régime du T4 2025** (×3,9),
   où aucune méthode de niveau ne peut réussir. Seuls 2 plis sur 4 sont vraiment
   discriminants.
2. Le MASE dépasse 1 sur 2 plis — la moyenne mobile 4 semaines subit le même sort.
3. Sous-estimation structurelle des pics (biais −4,82), inhérente à la classe de
   méthode et partagée par toutes les baselines de niveau.

### 5.12 Stratégie gelée : 🟡 MM7, verdict B

**Piste future documentée, non implémentée** : le lissage exponentiel obtient un
MAE moyen légèrement inférieur (2,528 vs 2,563) et gagne 3 plis sur 4 contre MM7.
L'écart (0,035 transaction/jour) est sans portée opérationnelle et **ne justifie
pas de modifier la décision du projet**."""),

    ("md", """---

## 6. Retour Cash Express — MM56

### 6.1 Diagnostic et 6.2 intermittence"""),

    ("code", """produit = "Retour Cash Express"
serie_rce = series[produit]
connue_rce = serie_rce.dropna()
display(pd.Series(B.decrire_serie(serie_rce)).to_frame("valeur"))

ecarts = pd.Series(sorted(connue_rce[connue_rce > 0].index)).diff().dropna().dt.days
print(f"\\n\\u00c9cart entre jours actifs : moyenne {ecarts.mean():.2f} j, "
      f"m\\u00e9diane {ecarts.median():.0f} j, maximum {ecarts.max():.0f} j")
print(f"Part de jours \\u00e0 z\\u00e9ro : {100 * (connue_rce == 0).mean():.1f} %")
print(f"Maximum absolu de la s\\u00e9rie : {connue_rce.max():.0f} transactions")"""),

    ("md", """290 transactions en 476 jours, soit une transaction tous les 1,6 jour. La médiane
est nulle, le maximum absolu est 5 : **il n'y a pratiquement pas d'amplitude à
prévoir**, seulement un taux.

### 6.3 Tendance lente"""),

    ("code", """fig, ax = plt.subplots(figsize=(11, 3.8))
ax.bar(connue_rce.index, connue_rce.values, width=1.0, color="#cfd8d3", label="observ\\u00e9")
ax.plot(connue_rce.index, connue_rce.rolling(56, min_periods=56).mean(),
        lw=2.5, color=COULEURS[produit], label="niveau (MM56)")
ax.axvline(pd.Timestamp("2025-09-01"), color="#c1121f", ls="--", lw=1.2)
ax.text(pd.Timestamp("2025-09-03"), 4.6, "changement de r\\u00e9gime\\n(progressif)",
        fontsize=8.5, color="#c1121f")
ax.set_title("Retour Cash Express \\u2014 une croissance lente et persistante")
ax.set_ylabel("transactions"); ax.legend(frameon=False)
plt.tight_layout(); plt.show()"""),

    ("md", """### 6.4 Analyse de Poisson

Le résultat structurant du produit."""),

    ("code", """regime_1 = connue_rce.loc[:"2025-08-31"]
regime_2 = connue_rce.loc["2025-09-01":]
pd.DataFrame({
    "r\\u00e9gime 1 (\\u2192 2025-08-31)": {
        "n jours": len(regime_1), "moyenne/jour": regime_1.mean(),
        "variance": regime_1.var(), "variance/moyenne": regime_1.var() / regime_1.mean(),
        "part jours actifs": (regime_1 > 0).mean(),
    },
    "r\\u00e9gime 2 (2025-09-01 \\u2192)": {
        "n jours": len(regime_2), "moyenne/jour": regime_2.mean(),
        "variance": regime_2.var(), "variance/moyenne": regime_2.var() / regime_2.mean(),
        "part jours actifs": (regime_2 > 0).mean(),
    },
}).round(4)"""),

    ("md", """**Un rapport variance/moyenne de 1,02 et 1,24 est la signature d'un processus de
Poisson à taux lentement variable.** Une telle série n'a, par construction,
**aucune structure à apprendre au-delà de son taux** : toute la variabilité
résiduelle est du bruit de tirage irréductible.

### 6.5 ACF brute et détendue — et 6.6 absence de saisonnalité"""),

    ("code", """lags = [1, 2, 3, 7, 14, 28, 56]
comparaison_acf = R.acf_journaliere(serie_rce, lags).merge(
    R.acf_detendue(serie_rce, lags), on="lag", suffixes=("_brute", "_detendue"))

fig, ax = plt.subplots(figsize=(11, 3.8))
x = np.arange(len(lags)); largeur = 0.38
ax.bar(x - largeur / 2, comparaison_acf["acf_brute"], largeur,
       label="ACF brute", color="#9db4c0")
ax.bar(x + largeur / 2, comparaison_acf["acf_detendue"], largeur,
       label="ACF apr\\u00e8s retrait du niveau local", color=COULEURS[produit])
ax.axhline(0, color="black", lw=0.8)
ax.set_xticks(x); ax.set_xticklabels(lags)
ax.set_xlabel("lag (jours)"); ax.set_ylabel("autocorr\\u00e9lation")
ax.set_title("Retour CE \\u2014 toute l'autocorr\\u00e9lation est un artefact de la tendance")
ax.legend(frameon=False)
plt.tight_layout(); plt.show()
comparaison_acf.round(4)"""),

    ("md", """**C'est le résultat central du diagnostic.** Une fois le **niveau local** retiré :

- le lag 1 tombe de +0,080 à **+0,011** — aucune mémoire ;
- le lag 7 passe de +0,019 à **−0,075** — **aucune saisonnalité hebdomadaire** ;
- le lag 28 tombe de +0,111 à **−0,004** — le cycle mensuel apparent était
  **entièrement** un effet de tendance.

Il ne reste **rien** à exploiter au-delà du niveau.

### 6.7 Pourquoi une fenêtre longue

Trois raisons convergentes, toutes issues du diagnostic ci-dessus :

1. **Aucun cycle à suivre** — une fenêtre courte ne capterait rien de plus, elle
   suivrait seulement le bruit ;
2. **Intensité très faible** (0,61/jour) — sur 56 jours on cumule ~34
   transactions, sur 7 jours ~4. L'erreur d'estimation du taux varie en
   $1/\\sqrt{n}$ : une fenêtre courte estimerait le niveau avec une variance
   prohibitive ;
3. **Dérive lente** — le niveau met ~8 mois à doubler, une fenêtre de 56 jours la
   suit sans retard significatif.

C'est exactement le compromis **inverse** de celui d'Annulation CE (§5).

### 6.8 Définition de MM56 et 6.9 comparaison des deux conventions"""),

    ("code", """cst = R.previsions_constantes_par_pli(serie_rce, plis)
gli = R.mm56_glissante(serie_rce)

comparaison_conventions = []
for pli in plis:
    reel = serie_rce.loc[pli.debut_validation:pli.fin_validation]
    ligne = {"pli": pli.numero}
    for nom, prevu in [("constante", cst), ("glissante", gli)]:
        paires = pd.concat([reel, prevu.loc[reel.index]], axis=1).dropna()
        ligne[f"MAE {nom}"] = float((paires.iloc[:, 1] - paires.iloc[:, 0]).abs().mean())
    comparaison_conventions.append(ligne)
pd.DataFrame(comparaison_conventions).round(4)"""),

    ("md", """Les deux conventions sont **strictement causales** et gagnent toutes deux **4 plis
sur 4**. Le choix entre elles ne change pas le verdict — c'est une décision
d'**écriture**, tranchée en §8.

### 6.10–6.12 Backtesting, résultats par pli et baselines"""),

    ("code", """res_rce = RESULTATS[produit]
print("Moyenne des 4 plis, toutes m\\u00e9thodes (convention gel\\u00e9e : glissante) :")
display(res_rce["resultats"].groupby("methode")[["mae", "rmse", "mase", "biais"]]
        .mean().sort_values("mae").round(4))
print("\\nR\\u00e9sultats par pli, contre la baseline m\\u00e9tier :")
display(res_rce["gains"].round(4))"""),

    ("md", """### 6.13 Analyse des erreurs — que resterait-il à gagner ?

Comparaison avec un **oracle** qui connaîtrait le vrai taux moyen de chaque
fenêtre de validation. C'est un prédicteur **inatteignable** (il faudrait voir la
validation) : il ne sert qu'à mesurer la marge maximale théoriquement disponible."""),

    ("code", """rng = np.random.default_rng(20260815)
lignes_oracle = []
for pli in plis:
    validation = serie_rce.loc[pli.debut_validation:pli.fin_validation].dropna()
    lam = validation.mean()
    prevu = gli.loc[validation.index]
    paires = pd.concat([validation, prevu], axis=1).dropna()
    simule = np.abs(rng.poisson(lam, size=(4000, len(validation))) - lam).mean(axis=1)
    lignes_oracle.append({
        "pli": pli.numero,
        "MAE MM56": float((paires.iloc[:, 1] - paires.iloc[:, 0]).abs().mean()),
        "MAE oracle": float(np.abs(validation - lam).mean()),
        "plancher Poisson": float(simule.mean()),
        "IC90 bas": float(np.quantile(simule, 0.05)),
        "IC90 haut": float(np.quantile(simule, 0.95)),
    })
pd.DataFrame(lignes_oracle).round(4)"""),

    ("md", """**MM56 est au niveau de l'oracle sur les quatre plis.** Connaître à l'avance le
vrai taux de la période **n'améliorerait pas la prévision**. L'écart restant entre
MM56 et le plancher de Poisson est du **bruit de tirage irréductible**, pas de
l'ignorance — aucun modèle ne peut le combler.

*(Cette analyse est une observation, non un critère de décision : le verdict
repose sur la comparaison aux baselines officielles.)*

### 6.14 Robustesse et 6.15 limites"""),

    ("code", """seuil_pic = float(serie_rce.loc[plis[0].debut_entrainement:plis[0].fin_entrainement]
                  .dropna().quantile(0.95))
debut, fin = plis[0].debut_validation, plis[-1].fin_validation
print(f"Seuil de pic (q95 du train du pli 1) : {seuil_pic}")
R.segmenter_erreurs(serie_rce.loc[debut:fin], gli.loc[debut:fin], seuil_pic).round(4)"""),

    ("md", """La sous-estimation des pics est **structurelle** : un estimateur de niveau ne peut
pas anticiper un dépassement. Elle est compensée par la sur-estimation des jours à
zéro, ce qui laisse le biais global modéré.

**Limites :**

1. Effectif très faible : 47 à 54 transactions par fenêtre de validation.
2. **Biais structurel des plis** : la validation est 1,6 à 2,3 fois plus haute que
   le train (croissance + fenêtre extensible). C'est pourquoi le MASE reste ≥ 1
   sur la plupart des plis — toutes méthodes confondues.
3. Le pli 1 est un exercice d'**extrapolation** (×2,27), pas de prévision.
4. **Le nombre 56 n'est pas un optimum démontré** : le balayage publié montre un
   plateau plat (amplitude 1,4–4,4 % de 14 à 168 jours). MM56 est **robuste**, pas
   **optimale** — et aucun balayage n'a été relancé ici.

### 6.16 Verdict : 🟢 A — STRATÉGIE VALIDÉE

4 plis gagnés sur 4, écart-type du gain nettement inférieur au gain, signe
constant, meilleure méthode sur les métriques principales, aucune fuite, aucune
dépendance externe."""),

    ("md", """---

## 7. Comparaison finale des trois produits"""),

    ("code", """tableau_final = []
POURQUOI = {
    "Virement re\\u00e7u": "\\u00e9v\\u00e9nement calendaire",
    "Annulation cash express": "niveau r\\u00e9actif",
    "Retour Cash Express": "inertie longue",
}
VERDICTS = {"Virement re\\u00e7u": "\\U0001f7e2 A", "Annulation cash express": "\\U0001f7e1 B",
            "Retour Cash Express": "\\U0001f7e2 A"}

for produit, (strategie, nom, _) in CLASSE_2.items():
    bloc = RESULTATS[produit]
    moyennes = bloc["resultats"].groupby("methode")[["mae", "mase"]].mean().loc[nom]
    gains = bloc["gains"]
    tableau_final.append({
        "Produit": produit,
        "Strat\\u00e9gie": strategie,
        "Pourquoi ?": POURQUOI[produit],
        "MAE": round(moyennes["mae"], 4),
        "MASE": round(moyennes["mase"], 4),
        "Gain vs MM4s": f"{gains['gain'].mean():+.1%}",
        "\\u03c3 du gain": f"{gains['gain'].std():.1%}",
        "Plis gagn\\u00e9s": f"{int(gains['gagne'].sum())}/4",
        "Verdict": VERDICTS[produit],
    })
pd.DataFrame(tableau_final)"""),

    ("md", """> ### ⚠️ Les MAE ne sont **pas** comparables entre produits
>
> Les trois séries sont à des échelles séparées par un facteur **6 600** (volume
> total de 290 à 1 921 364). Une MAE de 976 pour Virement reçu est **excellente**,
> une MAE de 0,85 pour Retour CE l'est aussi : ces deux nombres ne se comparent
> pas.
>
> La comparaison porte exclusivement sur :
> **l'amélioration relative**, la **stabilité** (σ du gain, plis gagnés),
> l'**adéquation à la dynamique**, la **robustesse** et l'**absence de fuite**."""),

    ("md", """## 8. Graphiques de synthèse"""),

    ("code", """noms_courts = {"Virement re\\u00e7u": "Virement re\\u00e7u",
               "Annulation cash express": "Annulation CE",
               "Retour Cash Express": "Retour CE"}
produits = list(CLASSE_2)
gains_moyens = [RESULTATS[p]["gains"]["gain"].mean() for p in produits]
ecarts = [RESULTATS[p]["gains"]["gain"].std() for p in produits]
plis_gagnes = [int(RESULTATS[p]["gains"]["gagne"].sum()) for p in produits]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.2))

barres = ax1.bar([noms_courts[p] for p in produits], [100 * g for g in gains_moyens],
                 yerr=[100 * e for e in ecarts], capsize=6,
                 color=[COULEURS[p] for p in produits], edgecolor="white")
ax1.axhline(0, color="black", lw=1)
ax1.set_ylabel("gain MAE vs baseline m\\u00e9tier (%)")
ax1.set_title("Gain contre la moyenne mobile 4 semaines\\n(barres d'erreur = \\u00e9cart-type inter-plis)")
for barre, gain in zip(barres, gains_moyens):
    ax1.text(barre.get_x() + barre.get_width() / 2, 100 * gain + 3,
             f"{gain:+.1%}", ha="center", fontweight="bold")

couleurs_plis = ["#3d8168" if n == 4 else "#e9c46a" for n in plis_gagnes]
ax2.bar([noms_courts[p] for p in produits], plis_gagnes, color=couleurs_plis,
        edgecolor="white")
ax2.axhline(4, color="#3d8168", ls="--", lw=1.5, label="4/4 \\u2014 signe stable")
ax2.set_ylim(0, 4.6); ax2.set_yticks([0, 1, 2, 3, 4])
ax2.set_ylabel("plis gagn\\u00e9s sur 4")
ax2.set_title("Stabilit\\u00e9 : sur combien de plis la strat\\u00e9gie gagne-t-elle ?")
ax2.legend(frameon=False, loc="lower right")
for i, n in enumerate(plis_gagnes):
    ax2.text(i, n + 0.12, f"{n}/4", ha="center", fontweight="bold")

plt.tight_layout(); plt.show()"""),

    ("md", """**Lecture conjointe des deux graphiques.** C'est leur combinaison qui fonde les
verdicts, pas le gain seul :

- **Virement reçu** — gain massif *et* 4/4 : verdict A sans discussion.
- **Retour CE** — gain modéré *mais* 4/4 avec un écart-type faible : verdict A.
- **Annulation CE** — gain faible *et* 2/4 avec une barre d'erreur qui **traverse
  zéro** : verdict B. La barre d'erreur qui franchit l'axe est la traduction
  visuelle exacte de « la supériorité n'est pas démontrée »."""),

    ("md", """---

## 9. Pourquoi trois stratégies différentes ?

Cette question est centrale pour le mémoire : elle pourrait donner l'impression
d'une incohérence méthodologique. Elle traduit en réalité l'inverse — **une
adaptation de la méthode à la structure observée**.

| Produit | Problème réel | Ce qu'il faut estimer | Stratégie | Constante de temps |
|---|---|---|---|---|
| **Virement reçu** | événementiel / calendaire | une **date** | règle paie | mensuelle |
| **Annulation CE** | niveau local rapidement variable | un **niveau réactif** | MM7 | ~1 semaine |
| **Retour CE** | niveau faible évoluant lentement | un **niveau stable** | MM56 | ~2 mois |

**Virement reçu** n'a pas de niveau à estimer : il a une **date** à désigner.
87 % du volume tient en 17 journées. Une moyenne mobile y diluerait un batch de
95 000 sur plusieurs jours.

**Annulation CE et Retour CE** estiment tous deux un niveau, mais avec des
**constantes de temps opposées** : le premier voit son intensité varier d'un
facteur 3,9 en un trimestre (fenêtre courte obligatoire) ; le second met huit mois
à doubler, avec une intensité de 0,61/jour qui exige de moyenner longtemps pour
que le bruit de Poisson ne domine pas.

Un choix uniforme serait **mal fondé** : MM7 sur Retour CE estimerait le taux sur
~4 transactions ; MM56 sur Annulation CE retarderait de deux mois.

> **Il n'existe pas de raison méthodologique d'imposer une stratégie unique aux
> trois produits. La stratégie est choisie en fonction de la structure temporelle
> observée, et validée par backtesting selon un protocole identique pour les
> trois.**

Ce qui est **commun** aux trois — et c'est cela qui fait la cohérence — est le
protocole : mêmes plis, mêmes métriques, mêmes baselines, mêmes contrôles
anti-fuite, même baseline de décision."""),

    ("md", """---

## 10. Pourquoi pas un modèle ML sur ces produits ?

Le raisonnement, produit par produit :

| Produit | Raison de ne pas modéliser |
|---|---|
| **Virement reçu** | Un modèle à perte Poisson **dilue** la masse du batch : il ne restituait que **13 à 29 %** du volume des jours de paie, contre **97,8 %** pour la règle. La règle *s'engage* sur une date, le modèle non. |
| **Annulation CE** | Aucune structure exploitable au-delà du niveau : ACF sans pic, profil hebdomadaire plat, intensité de 3,2/jour. Il n'y a rien qu'un modèle pourrait apprendre. |
| **Retour CE** | Série de Poisson à taux lentement variable : par construction, **aucune structure au-delà du taux**. MM56 est déjà **au niveau de l'oracle**. |

Le risque commun est le **prédicteur dégénéré** : sur Retour CE à la maille 15 min,
le prédicteur **zéro** obtient un MASE de 0,842 — il « bat le naïf saisonnier »
selon la métrique principale du projet tout en ne prévoyant **strictement rien**.
Une évaluation naïve aurait produit des chiffres flatteurs et vides de sens.

**Précision sur la comparabilité.** Les chiffres de restitution de volume
(13–29 % contre 97,8 %) proviennent de `reports/test_batch_produits.md` et
concernent Virement reçu. Pour Annulation CE et Retour CE, **aucun modèle ML n'a
été entraîné** — les études ont conclu, *avant* tout entraînement, que le
diagnostic ne le justifiait pas. Il n'existe donc **pas de comparaison chiffrée
directe modèle vs règle** sur ces deux produits, et aucune n'est inventée ici : le
raisonnement est diagnostique, pas expérimental."""),

    ("md", """---

## 11. État du test final et contrôles d'étanchéité

# 🔒 TEST FINAL — 2026-05-18 → 2026-07-27 — **SCELLÉ**

Vérifications exécutées, et non affirmées."""),

    ("code", """import ast
import inspect

controles = []

# 1. Aucune donn\\u00e9e lue au-del\\u00e0 de la borne.
date_max = max(serie.index.max() for serie in series.values())
controles.append({
    "contr\\u00f4le": "Date maximale lue dans tout le notebook",
    "attendu": "< 2026-05-18", "obtenu": str(date_max.date()),
    "\\u00e9tat": "\\u2705" if date_max < DEBUT_TEST else "\\u274c",
})

# 2. Aucun module de strat\\u00e9gie ne peut appeler charger_test (arbre syntaxique).
for module in (B, R):
    arbre = ast.parse(inspect.getsource(module))
    appels = {n.func.id if isinstance(n.func, ast.Name) else getattr(n.func, "attr", "")
              for n in ast.walk(arbre) if isinstance(n, ast.Call)}
    controles.append({
        "contr\\u00f4le": f"{module.__name__.split('.')[-1]} n'appelle jamais charger_test()",
        "attendu": "absent", "obtenu": "absent" if "charger_test" not in appels else "PR\\u00c9SENT",
        "\\u00e9tat": "\\u2705" if "charger_test" not in appels else "\\u274c",
    })

# 3. Aucun pli ne recouvre le test.
fin_max_plis = max(pli.fin_validation for pli in plis)
controles.append({
    "contr\\u00f4le": "Fin du dernier pli de validation",
    "attendu": "< 2026-05-18", "obtenu": str(fin_max_plis.date()),
    "\\u00e9tat": "\\u2705" if fin_max_plis < DEBUT_TEST else "\\u274c",
})

# 4. Aucune m\\u00e9trique de test calcul\\u00e9e.
dates_evaluees = set()
for pli in plis:
    dates_evaluees.update(pd.date_range(pli.debut_validation, pli.fin_validation))
controles.append({
    "contr\\u00f4le": "Dates \\u00e9valu\\u00e9es post\\u00e9rieures \\u00e0 la borne",
    "attendu": "0", "obtenu": str(sum(1 for d in dates_evaluees if d >= DEBUT_TEST)),
    "\\u00e9tat": "\\u2705" if not any(d >= DEBUT_TEST for d in dates_evaluees) else "\\u274c",
})

pd.DataFrame(controles)"""),

    ("md", """### Contrôle de causalité par injection de futur

Les trois règles sont soumises à deux contrôles complémentaires — ils n'attrapent
pas les mêmes erreurs :

- **perturbation** : multiplier par 1 000 la valeur d'une date $t$ et vérifier
  qu'aucune prévision de date $\\leq t$ ne bouge → attrape une fenêtre centrée ou
  un `shift` oublié ;
- **troncature** : recalculer la règle sur la série coupée à $t$ → attrape une
  statistique ajustée sur la série entière, qu'une perturbation ponctuelle
  laisserait passer."""),

    ("code", """controles_fuite = []
for produit, (strategie, _, fonction) in CLASSE_2.items():
    rapport = B.verifier_contrat_temporel(series[produit], fonction)
    controles_fuite.append({
        "Produit": produit, "Strat\\u00e9gie": strategie,
        "Essais": rapport["n_essais"],
        "Violations perturbation": rapport["violations_perturbation"],
        "Violations troncature": rapport["violations_troncature"],
        "\\u00c9tat": "\\u2705" if rapport["violations_perturbation"] == 0
                 and rapport["violations_troncature"] == 0 else "\\u274c",
    })
pd.DataFrame(controles_fuite)"""),

    ("md", """> **Note méthodologique — un faux positif à connaître.** Sur des plis à fenêtre
> extensible, perturber la validation du pli 3 puis recalculer *toutes* les
> prévisions fait bouger celles du **pli 4**. Ce n'est **pas** une fuite : la
> validation du pli 3 appartient au **train** du pli 4, qui doit légitimement y
> réagir. Le contrôle correct se mène **pli par pli**
> (`verifier_insensibilite_au_futur`), et il est exact à zéro."""),

    ("code", """R.verifier_insensibilite_au_futur(series["Retour Cash Express"], plis).round(6)"""),

    ("md", """---

## 12. Limites et incertitudes de la Classe 2

Elles sont énoncées sans atténuation : une synthèse qui les masquerait ne serait
pas défendable.

### Limites communes aux trois produits

1. **Seulement 4 plis.** Aucune p-value n'est rapportée : avec 4 points, un test
   de significativité n'apporterait qu'une fausse précision.
2. **Fenêtres de validation courtes** (56 jours) et volumes faibles pour deux des
   trois produits.
3. **Biais structurel du découpage** : la fenêtre extensible combinée à une série
   croissante rend les validations systématiquement plus hautes que les trains.
4. **Aucune stratégie ne peut anticiper un pic** : ce sont toutes des estimateurs
   de niveau ou d'événement, jamais d'amplitude exceptionnelle.

### Par produit

| Produit | Limite statistique | Limite métier | Évolution future |
|---|---|---|---|
| **Virement reçu** | 7 jours de paie seulement dans la validation ; les 3 exceptions au report sont hors plis | **Dépendance à la convention métier du vendredi** — 6 reports sur 9 | Un changement de convention de l'émetteur invaliderait la règle |
| **Annulation CE** | Verdict **B** : σ du gain > gain, 2/4 plis ; plis 1-2 dominés par un changement de régime | Aucune dépendance externe | Le lissage exponentiel pourrait être réexaminé (piste future) |
| **Retour CE** | **Le nombre 56 n'est pas un optimum démontré** (plateau plat 14→168 j) ; effectif très faible | Nature du produit et cause de la croissance **non documentées** | MM56 mettrait ~2 mois à absorber un changement de régime |

### Information métier manquante

- **Virement reçu** : la convention exacte de l'émetteur lorsque le dernier jour
  ouvré tombe un vendredi. *Question à poser à l'encadrant.* Elle ne bloque pas le
  gel — la règle s'applique sans elle — mais elle transformerait une régularité
  empirique (6/9) en règle certaine.
- **Retour CE** : la nature métier du produit et la cause de la croissance depuis
  septembre 2025 restent inconnues. Aucune interprétation n'est inventée. Cela
  n'empêche pas la validation (la stratégie ne repose sur aucune hypothèse métier)
  mais empêcherait d'anticiper un changement de régime.

### Pistes futures — documentées, **non implémentées**

1. Lissage exponentiel sur Annulation CE (+1,4 % vs MM7, sans portée
   opérationnelle).
2. Pondérer le report du vendredi au lieu de s'y engager — au prix de la propriété
   d'engagement qui fait la valeur de la règle.
3. Tenir compte de la tendance dans le volume engagé de Virement reçu."""),

    ("md", """---

## 13. Décisions finales gelées

| Produit | Décision finale | Statut |
|---|---|---|
| **Virement reçu** | Règle paie mensuelle | 🟢 **A** — validée |
| **Annulation Cash Express** | MM7 | 🟡 **B** — prometteuse, non concluante |
| **Retour Cash Express** | MM56, **convention glissante** | 🟢 **A** — validée |

### Convention MM56 retenue : la **glissante**

$$\\hat{y}(t) = \\frac{1}{56}\\sum_{i=1}^{56} y(t-i)
\\qquad \\texttt{serie.shift(1).rolling(56, min\\_periods=56).mean()}$$

Quatre critères examinés, **tous convergents** :

1. **Convention générale du projet** — toutes les moyennes mobiles du code
   (`baseline.py`, `lag_rolling_features.py`, `eda/autocorrelation.py`) sont des
   fenêtres glissantes en passé strict, `shift` puis `rolling`.
2. **Cohérence interne à la Classe 2** — elle est **bit à bit identique** à la MM7
   d'Annulation CE : une seule notion de « moyenne mobile » dans toute la classe,
   à la fenêtre près.
3. **Compatibilité opérationnelle** — le test final dure **71 jours**, plus long
   que les plis de 56 jours. Une constante figée à l'origine devrait tenir 1,27
   fois plus longtemps que la durée sur laquelle elle a été validée ; la glissante
   se met à jour et reste définie sur tout l'horizon.
4. **Résultats historiques** — la convention constante reste disponible et
   continue de reproduire exactement les MAE publiées du rapport TESTER
   (0,8890 / 0,8151 / 0,7455 / 0,8444), vérifié par test automatique.

**Coût assumé de cette décision** : le gain contre la baseline métier passe de
**+11,41 %** (constante) à **+8,98 %** (glissante). Les deux gagnent **4/4** et le
verdict **A** est inchangé. La cohérence méthodologique et l'applicabilité au test
priment sur 2,4 points de gain mesurés sur 4 plis.

> **Ces décisions sont gelées pour l'évaluation finale.**
> **Aucune nouvelle optimisation ne sera effectuée avant l'ouverture du test.**"""),

    ("code", """print("=" * 70)
print("  CLASSE 2 \\u2014 D\\u00c9CISIONS GEL\\u00c9ES".center(70))
print("=" * 70)
for produit, (strategie, nom, _) in CLASSE_2.items():
    gains = RESULTATS[produit]["gains"]
    print(f"\\n  {produit}")
    print(f"    strat\\u00e9gie : {strategie}")
    print(f"    verdict   : {VERDICTS[produit]}")
    print(f"    gain      : {gains['gain'].mean():+.2%}  "
          f"({int(gains['gagne'].sum())}/4 plis, \\u03c3 = {gains['gain'].std():.2%})")

print("\\n" + "=" * 70)
print(f"  Convention MM56 gel\\u00e9e : {R.MM56_CONVENTION_GELEE.__name__}")
print(f"  Test final : {DEBUT_TEST.date()} \\u2192 {FIN_TEST.date()}  \\U0001f512 SCELL\\u00c9 \\u2014 NON OUVERT")
print("=" * 70)"""),
]


def construire() -> nbf.NotebookNode:
    notebook = nbf.v4.new_notebook()
    notebook.cells = [
        nbf.v4.new_markdown_cell(source) if genre == "md"
        else nbf.v4.new_code_cell(source)
        for genre, source in CELLULES
    ]
    notebook.metadata = {
        "kernelspec": {
            "display_name": "Python 3", "language": "python", "name": "python3",
        },
        "language_info": {"name": "python"},
    }
    return notebook


if __name__ == "__main__":
    chemin = "notebooks/15_synthese_classe2.ipynb"
    nbf.write(construire(), chemin)
    print(f"Notebook ecrit : {chemin} ({len(CELLULES)} cellules)")
