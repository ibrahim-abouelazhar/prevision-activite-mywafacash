"""Construit notebooks/16_evaluation_finale_classe2.ipynb.

Notebook FINAL de la Classe 2 : evaluation des trois strategies gelees sur le
test scelle 2026-05-18 -> 2026-07-27, ouvert une seule fois apres le GO de
l'audit de gel.

Complete notebooks/15_synthese_classe2.ipynb (developpement / diagnostic /
choix). Ici : aucune optimisation, aucun recalibrage, aucun modele.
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

from src.models import audit_final_classe2 as audit
from src.models import evaluate_final_classe2 as E
from src.models import validate_subgroup_B as B

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 60)
plt.rcParams.update({
    "figure.figsize": (11, 4.5), "figure.dpi": 110, "axes.grid": True,
    "grid.alpha": 0.3, "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 10,
})

COULEURS = {
    "Virement re\\u00e7u": "#2a6f97",
    "Annulation cash express": "#e07a5f",
    "Retour Cash Express": "#3d8168",
}

DEBUT_TEST = E.DEBUT_TEST
FIN_TEST = E.FIN_TEST
print(f"\\U0001f512 TEST FINAL : {DEBUT_TEST.date()} \\u2192 {FIN_TEST.date()}")
"""

AUDIT = """
rapport, condensats_avant = audit.executer_audit()
tableau_audit = rapport.tableau()

print(f"Contr\\u00f4les : {len(rapport.constats)} | anomalies bloquantes : {len(rapport.bloquantes)}")
print(f"VERDICT : {rapport.verdict}")

# Les contr\\u00f4les d'ANT\\u00c9RIORIT\\u00c9 (« aucun r\\u00e9sultat de test pr\\u00e9existant ») basculent
# naturellement une fois l'\\u00e9valuation r\\u00e9alis\\u00e9e. Ils ne sont pas falsifi\\u00e9s :
# l'audit expose son \\u00e9tat temporel explicitement.
print(f"Test d\\u00e9j\\u00e0 ouvert : {rapport.test_deja_ouvert}"
      + ("  (r\\u00e9ex\\u00e9cution apr\\u00e8s \\u00e9valuation \\u2014 attendu)" if rapport.test_deja_ouvert
         else "  (avant ouverture)"))

assert rapport.verdict == "GO", "NO-GO : le test ne doit pas \\u00eatre ouvert."
tableau_audit.groupby(tableau_audit["check"].str.split("-").str[0])["etat"].value_counts().unstack(fill_value=0)
"""

OUVERTURE = """
# --- OUVERTURE UNIQUE DU TEST SCELLE ---
# charger_test() exige une confirmation explicite et un motif journalis\\u00e9.
evaluation = E.executer_evaluation()

test = evaluation["test"]
print(f"Motif journalis\\u00e9 : {E.MOTIF_OUVERTURE!r}")
print(f"Lignes de test : {len(test)}")
print(f"P\\u00e9riode lue  : {test['date'].min().date()} \\u2192 {test['date'].max().date()}")
print(f"Jours          : {test['date'].nunique()}")

assert test["date"].min() == DEBUT_TEST and test["date"].max() == FIN_TEST
"""

SYNTHESE = """
tableau = E.synthese(evaluation)
tableau.style.format({
    "mae_dev": "{:.4f}", "mae_test": "{:.4f}", "rmse_test": "{:.4f}",
    "mase_dev": "{:.4f}", "mase_test": "{:.4f}", "rmsse_test": "{:.4f}",
    "biais_test": "{:+.4f}", "gain_dev": "{:+.2%}", "gain_test": "{:+.2%}",
})
"""


def bloc_produit(cle: str) -> str:
    return f"""
produit = {cle!r}
bloc = evaluation["par_produit"][produit]
strategie = bloc["strategie"]
serie = evaluation["series"][produit]
detail = bloc["detail"]

print(f"{{produit}} \\u2014 {{strategie.libelle}} (verdict d\\u00e9veloppement : {{strategie.verdict_developpement}})")
bloc["resultats"][["methode", "mae", "rmse", "mase", "rmsse", "biais"]].set_index("methode").round(4)
"""


def bloc_graphique(cle: str) -> str:
    return f"""
produit = {cle!r}
bloc = evaluation["par_produit"][produit]
detail = bloc["detail"]
couleur = COULEURS[produit]

fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True,
                         gridspec_kw={{"height_ratios": [2, 1]}})

axes[0].plot(detail["date"], detail["reel"], "o-", ms=3, lw=1.2,
             color=couleur, label="r\\u00e9el")
axes[0].plot(detail["date"], detail["prevu"], "-", lw=1.6,
             color="#c1121f", label=bloc["strategie"].libelle)
axes[0].plot(detail["date"], detail["baseline_mm4s"], "--", lw=1.0,
             color="#6c757d", alpha=0.8, label="baseline MM4s")
axes[0].set_title(f"{{produit}} \\u2014 test {{DEBUT_TEST.date()}} \\u2192 {{FIN_TEST.date()}}")
axes[0].legend(fontsize=9)

axes[1].bar(detail["date"], detail["erreur"], color=couleur, alpha=0.75, width=0.9)
axes[1].axhline(0, color="black", lw=0.8)
axes[1].set_ylabel("erreur (pr\\u00e9vu \\u2212 r\\u00e9el)")

plt.tight_layout()
plt.show()

bloc["hebdomadaire"].round(4)
"""

CELLULES: list[tuple[str, str]] = [
    ("md", """# Classe 2 — Évaluation finale sur le test scellé

### Notebook **final** de la Classe 2

---

**Objectif.** Mesurer honnêtement la capacité des trois stratégies **gelées** à
généraliser sur une période **jamais vue**.

Ce notebook complète `15_synthese_classe2.ipynb` :

| Notebook | Rôle |
|---|---|
| **15** | développement — diagnostic, choix des stratégies, gel |
| **16** *(celui-ci)* | **évaluation finale** sur données jamais vues |

---

# 🔒 TEST FINAL

## `2026-05-18 → 2026-07-27`

---

**Conditions de l'évaluation.**

- Le test était **scellé** jusqu'à l'audit de gel — date maximale lue en
  développement : **2026-05-17**.
- Les trois stratégies ont été **gelées avant** toute lecture du test
  (`reports/harmonisation_classe2.md`, `reports/audit_final_classe2.md`).
- **Aucune optimisation après le gel** : ni Optuna, ni modèle ML, ni nouvelle
  variable, ni balayage de fenêtre, ni changement de pli ou de protocole.
- Le test est ouvert **une seule fois**, avec un motif journalisé, et n'est
  utilisé pour rien d'autre que cette évaluation.

> ### Règle de scientificité
>
> Le test final est une **évaluation**, pas une nouvelle phase de recherche.
> Les résultats sont publiés tels qu'ils sortent — bons ou mauvais. Aucune
> stratégie n'est corrigée après observation, et un problème découvert au test
> est **documenté comme tel**, non réparé puis réévalué.

**Date d'exécution.** 2026-08-16."""),

    ("md", """## 2. Rappel des décisions gelées

| Produit | Stratégie | Verdict **développement** |
|---|---|---|
| Virement reçu | règle paie mensuelle | 🟢 **A** — validée |
| Annulation Cash Express | MM7 | 🟡 **B** — prometteuse, non concluante |
| Retour Cash Express | MM56 **glissante** | 🟢 **A** — validée |

### Définitions exactes — non modifiées

| Produit | Formule gelée |
|---|---|
| Virement reçu | médiane des 3 derniers événements de paie ; sinon moyenne 7 j **hors paie** |
| Annulation CE | `serie.shift(1).rolling(7, min_periods=7).mean()` |
| Retour CE | `serie.shift(1).rolling(56, min_periods=56).mean()` |

La convention MM56 gelée est la **glissante**, exposée par l'alias
`R.MM56_CONVENTION_GELEE`.

> ⚠️ **Le gain de développement de référence de Retour CE est +8,98 %** — celui
> de la convention gelée. Le **+11,41 %** appartient à la convention *constante*,
> **écartée** ; il n'est pas le résultat de la stratégie finale."""),

    ("code", PREAMBULE),

    ("md", """## 3. Protocole d'évaluation

**Étape A — audit de gel.** Avant toute lecture du test, 47 contrôles vérifient
les stratégies, les définitions, la causalité, le protocole, l'étanchéité du
test et l'intégrité des fichiers. Verdict requis : **GO**.

**Étape B — ouverture unique.** `charger_test()` exige une confirmation
explicite et un motif journalisé en `WARNING`, pour qu'un relecteur puisse
compter les ouvertures a posteriori.

**Étape C — prédictions.** Les règles gelées sont **importées**, jamais
redéfinies. Elles sont appliquées à la série continue développement + test, puis
**seules les dates du test sont notées**.

> **Pourquoi l'historique de développement est utilisé.** MM56 a besoin de
> 56 jours d'historique pour prédire le 2026-05-18. Cet historique est du
> développement, **déjà vu** : l'utiliser n'est pas une fuite, c'est la
> condition normale d'une prévision en production. La causalité (`shift(1)`
> avant `rolling`) garantit que la prévision de la date `t` ne dépend que de
> `y(< t)`.

**Étape D — métriques.** Exactement celles du développement : MAE, RMSE, MASE,
RMSSE, biais signé, et gain contre la **moyenne mobile 4 semaines** (barre
métier). Dénominateur du MASE : naïf saisonnier période 7, calculé sur le
**développement** — jamais sur la fenêtre évaluée.

**Alpha du lissage exponentiel** ajusté sur le développement seul : l'ajuster sur
le test avantagerait une baseline d'une information qu'elle n'aurait pas en
production.

**Aucun recalibrage.** Aucune valeur n'est ajustée après observation du test."""),

    ("md", "### 3.1 Audit de gel — GO / NO-GO"),
    ("code", AUDIT),

    ("md", """### 3.2 Ouverture unique du test scellé

⬇️ La cellule suivante **ouvre le test**. Elle ne doit être exécutée qu'une fois,
et seulement après un verdict **GO**."""),
    ("code", OUVERTURE),

    ("md", """## 4. Virement reçu — règle paie mensuelle

Verdict développement : 🟢 **A** — +84,94 %, 4/4 plis.

Le produit est **événementiel** : en développement, 87 % du volume tenait en
17 journées. Prévoir ce produit, c'est prévoir **quand** elles tombent."""),
    ("code", bloc_produit("Virement reçu")),
    ("code", bloc_graphique("Virement reçu")),

    ("md", """### 4.1 Jours de paie du test — le point le plus exposé

La convention du vendredi n'était vérifiée que **6 fois sur 9** en développement,
et **aucune de ses exceptions ne tombait dans un pli de validation**. Le test est
donc sa première mise à l'épreuve réelle.

Le tableau ci-dessous confronte, pour chaque jour de paie *prédit* :

- le dernier jour ouvré brut du mois ;
- si un report a été appliqué ;
- le volume **réellement observé** ce jour-là."""),

    ("code", """
paie = evaluation["par_produit"]["Virement re\\u00e7u"]["paie"]
paie.style.format({"reel": "{:,.0f}", "prevu": "{:,.0f}",
                   "erreur_absolue": "{:,.0f}", "reel_au_dernier_ouvre": "{:,.0f}"})
"""),

    ("code", """
serie_vr = evaluation["series"]["Virement re\\u00e7u"]
pics = pd.DataFrame([
    E.pic_observe_du_mois(serie_vr, m)
    for m in pd.period_range("2026-05", "2026-07", freq="M")
], index=pd.period_range("2026-05", "2026-07", freq="M"))
print("Pic de volume observ\\u00e9 dans chaque mois du test :")
pics
"""),

    ("md", """### 4.2 Constat — un décalage d'événement découvert au test

Trois faits, **constatés** et non corrigés :

| Mois du test | Jour de paie **prédit** | Pic **observé** | Écart |
|---|---|---|---|
| mai 2026 | *(le 2026-04-30 est hors test)* | **2026-05-20** (100 972) | l'événement de mai tombe **le 20**, en milieu de mois |
| juin 2026 | **2026-06-01** puis **2026-06-30** | 2026-06-30 (80 343) | le 1ᵉʳ juin ne porte que 1 535 |
| juillet 2026 | *(aucun — le 2026-07-31 est hors test)* | **2026-07-02** (22 187) | volume résiduel du 30 juin |

**Deux mécanismes distincts se combinent :**

1. **Un double comptage en juin.** La règle prédit un jour de paie le
   **2026-06-01** (report du 2026-05-29, un vendredi) **et** le 2026-06-30. Or
   l'événement de fin mai a eu lieu le **2026-05-20**, pas le 1ᵉʳ juin : la règle
   engage 98 692 transactions sur une journée qui n'en porte que 1 535. C'est la
   **plus grosse erreur unique du test** (97 157).

2. **L'événement de mai s'est déplacé au 20.** Aucune règle calendaire gelée ne
   pouvait l'anticiper : ce n'est pas un dernier jour ouvré, ni un lundi de
   report. La règle prédit 305 là où 100 972 sont observés.

> ### ⚠️ Problème découvert au test — **non corrigé**
>
> La convention du vendredi, probabiliste en développement (6/9), **échoue sur
> le seul cas que le test contenait**. Conformément au protocole, ce constat est
> **documenté** ; la règle n'est **pas** modifiée, et aucune réévaluation n'est
> conduite. Toute correction relèverait d'une étape ultérieure, avec un nouveau
> jeu de test."""),

    ("md", """### 4.3 Développement → test

| Élément | Développement | Test |
|---|---:|---:|
| MAE | 976,0 | **5 398,3** |
| MASE | 0,135 | **0,735** |
| Gain vs MM4s | **+84,94 %** | **+15,97 %** |
| Plis / jours gagnés | 4/4 plis | 29/71 jours |
| Biais | ≈ 0 | **+1 668** (sur-prévision) |

La dégradation est **massive et attendue dans son mécanisme** : le gain de
développement était mesuré sur des plis où la règle **détectait correctement les
dates** (les 3 exceptions au report étaient toutes antérieures au 2025-10-06,
donc hors plis). Le test contenait précisément le cas défavorable.

**La règle reste néanmoins la meilleure des six méthodes en MAE et MASE**
(0,735 contre 0,804 pour le lissage exponentiel et 0,874 pour la baseline
métier) : même en se trompant de date, engager le volume sur un jour unique coûte
moins qu'étaler une masse que personne ne place au bon endroit."""),

    ("md", """## 5. Annulation Cash Express — MM7

> ### 🟡 Le verdict de développement était **B**.
>
> Le test **ne sert pas à réécrire ce verdict historique**. Le développement et
> le test sont deux étapes distinctes : un bon résultat au test ne transforme pas
> rétroactivement un B en A. Il dit seulement que la stratégie *adéquate* s'est
> comportée correctement sur 71 jours supplémentaires."""),
    ("code", bloc_produit("Annulation cash express")),
    ("code", bloc_graphique("Annulation cash express")),

    ("md", """### 5.1 Stabilité, régime, adéquation

| Élément | Développement | Test |
|---|---:|---:|
| MAE | 2,563 | **1,475** |
| MASE | 0,943 | **0,520** |
| Gain vs MM4s | +5,86 % | **+16,40 %** |
| Plis / jours gagnés | **2/4 plis** | 42/71 jours |
| Biais | — | **−0,034** (quasi nul) |

**Changement de régime — dans le sens favorable.** Le développement était dominé
par la dérive du T4 2025 (×3,9 en un trimestre), où aucune méthode de niveau ne
pouvait réussir : c'est ce qui expliquait les 2/4 plis. Le test montre une série
**stabilisée** autour de 2,4/jour, sans dérive comparable — le régime dans lequel
une moyenne mobile est *censée* fonctionner.

**Le gain triple (+5,9 % → +16,4 %)**, le biais est quasi nul, et 42 jours sur 71
sont gagnés. **La stratégie reste adéquate.**

> **Ce que le test ne dit pas.** MM7 reste **battue par le lissage exponentiel**
> sur le test (MAE 1,381 contre 1,475, MASE 0,487 contre 0,520) — exactement la
> même hiérarchie qu'en développement (−1,1 %). Le test **confirme** donc les
> deux moitiés du verdict B : MM7 est adéquate, et sa *supériorité* n'est
> toujours pas démontrée.
>
> Conformément au gel, **aucune autre fenêtre ni autre méthode n'est essayée**
> après cette observation."""),

    ("md", """## 6. Retour Cash Express — MM56 glissante

Verdict développement : 🟢 **A** — **+8,98 %** (convention gelée), 4/4 plis.

Diagnostic : processus de **Poisson à taux lentement croissant**. L'ACF détendue
s'effondre à zéro à tous les lags — il ne reste **qu'un niveau** à estimer."""),
    ("code", bloc_produit("Retour Cash Express")),
    ("code", bloc_graphique("Retour Cash Express")),

    ("md", """### 6.1 Développement → test

| Élément | Développement (convention gelée) | Test |
|---|---:|---:|
| MAE | 0,8463 | **0,6265** |
| MASE | 1,1845 | **0,7420** |
| Gain vs MM4s | **+8,98 %** | **+3,82 %** |
| Plis / jours gagnés | 4/4 plis | 35/71 jours |
| Biais | — | **+0,067** (légère sur-prévision) |

**Le niveau absolu des erreurs s'améliore** (MAE 0,85 → 0,63 ; MASE 1,18 → 0,74),
mais **le gain relatif se réduit** (+8,98 % → +3,82 %). Ce n'est pas une
contradiction : sur le test, **toutes** les méthodes de niveau se resserrent —
la baseline MM4s passe elle aussi de ~0,93 à 0,651. Quand la série se calme,
l'écart entre deux estimateurs de niveau se réduit mécaniquement.

**Cohérence avec le diagnostic.** MM56 était déjà *au niveau de l'oracle* en
développement : l'écart restant est du bruit de tirage de Poisson,
irréductible. Le test le confirme — 35 jours gagnés sur 71 est très proche du
partage à parité qu'on attend de deux estimateurs quasi équivalents sur du bruit
pur. La stratégie ne « bat » pas la baseline jour après jour ; elle est
**légèrement mieux centrée en moyenne**.

**Le biais léger (+0,067/jour)** est cohérent avec l'inertie assumée d'une
fenêtre de 56 jours sur une série dont le niveau a cessé de croître : la moyenne
longue reste un peu au-dessus du niveau courant. C'est le **coût connu et
accepté** de la robustesse, documenté avant l'ouverture du test."""),

    ("md", "## 7. Comparaison finale des trois produits"),
    ("code", SYNTHESE),

    ("code", """
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
x = np.arange(len(tableau))
largeur = 0.38
couleurs = [COULEURS[p] for p in tableau["produit"]]

axes[0].bar(x - largeur/2, 100*tableau["gain_dev"], largeur,
            color=couleurs, alpha=0.55, label="d\\u00e9veloppement")
axes[0].bar(x + largeur/2, 100*tableau["gain_test"], largeur,
            color=couleurs, label="test")
axes[0].axhline(0, color="black", lw=0.8)
axes[0].set_xticks(x)
axes[0].set_xticklabels(["Virement\\nre\\u00e7u", "Annulation\\nCE", "Retour\\nCE"])
axes[0].set_ylabel("gain vs MM4s (%)")
axes[0].set_title("Gain relatif \\u2014 d\\u00e9veloppement vs test")
axes[0].legend(fontsize=9)

axes[1].bar(x - largeur/2, tableau["mase_dev"], largeur,
            color=couleurs, alpha=0.55, label="d\\u00e9veloppement")
axes[1].bar(x + largeur/2, tableau["mase_test"], largeur,
            color=couleurs, label="test")
axes[1].axhline(1.0, color="#c1121f", ls="--", lw=1.0)
axes[1].text(2.4, 1.02, "MASE = 1", color="#c1121f", fontsize=8)
axes[1].set_xticks(x)
axes[1].set_xticklabels(["Virement\\nre\\u00e7u", "Annulation\\nCE", "Retour\\nCE"])
axes[1].set_ylabel("MASE")
axes[1].set_title("MASE \\u2014 comparable entre produits")
axes[1].legend(fontsize=9)

plt.tight_layout()
plt.show()
"""),

    ("md", """> ### ⚠️ Les MAE absolues ne sont **pas** comparables entre produits
>
> Les volumes du test vont de **45** (Retour CE) à **234 221** (Virement reçu) —
> un facteur **5 200**. Une MAE de 5 398 et une MAE de 0,63 ne se comparent pas.
>
> Les grandeurs comparables sont le **MASE** (normalisé par le naïf saisonnier du
> produit), le **gain relatif** et la **proportion de jours gagnés**.

**Lecture du MASE au test.** Les trois stratégies sont **sous 1**, donc meilleures
que le naïf saisonnier : 0,735 / 0,520 / 0,742. C'est vrai y compris pour
Virement reçu malgré son décalage d'événement."""),

    ("md", "## 8. Développement vs test"),

    ("code", """
comparaison = tableau[[
    "produit", "strategie", "verdict_developpement",
    "mae_dev", "mae_test", "mase_dev", "mase_test",
    "gain_dev", "gain_test", "plis_gagnes_dev", "jours_gagnes_test",
]].copy()
comparaison["mase_ecart"] = comparaison["mase_test"] - comparaison["mase_dev"]
comparaison["gain_ecart_pp"] = 100*(comparaison["gain_test"] - comparaison["gain_dev"])
comparaison.style.format({
    "mae_dev": "{:.4f}", "mae_test": "{:.4f}",
    "mase_dev": "{:.4f}", "mase_test": "{:.4f}", "mase_ecart": "{:+.4f}",
    "gain_dev": "{:+.2%}", "gain_test": "{:+.2%}", "gain_ecart_pp": "{:+.1f} pp",
})
"""),

    ("md", """### 8.1 Lecture des écarts

**Ne pas comparer uniquement les pourcentages.** Les trois produits illustrent
trois relations différentes entre gain et niveau d'erreur :

| Produit | Gain | Niveau d'erreur | Lecture |
|---|---|---|---|
| Virement reçu | **s'effondre** (+84,9 % → +16,0 %) | **se dégrade** (MASE 0,135 → 0,735) | dégradation **réelle** — la règle a manqué ses dates |
| Annulation CE | **triple** (+5,9 % → +16,4 %) | **s'améliore** (MASE 0,943 → 0,520) | amélioration **réelle** — régime stabilisé |
| Retour CE | **se réduit** (+9,0 % → +3,8 %) | **s'améliore** (MASE 1,185 → 0,742) | **ni l'un ni l'autre** — la série entière s'est calmée, l'écart entre estimateurs de niveau se resserre mécaniquement |

Le cas de **Retour CE** montre pourquoi le gain relatif seul induit en erreur :
un gain qui baisse pendant que l'erreur absolue baisse aussi ne signale pas une
dégradation de la stratégie, mais un **changement de difficulté du problème**.

**Le biais** est la grandeur la plus révélatrice ici : quasi nul pour Annulation
CE (−0,034) et Retour CE (+0,067), mais **+1 668/jour pour Virement reçu** — la
signature directe du volume engagé sur une journée qui ne l'a pas reçu."""),

    ("md", "## 9. Analyse des erreurs"),

    ("code", """
fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
for ax, (produit, bloc) in zip(axes, evaluation["par_produit"].items()):
    hebdo = bloc["hebdomadaire"]
    ax.bar(hebdo["semaine"], 100*hebdo["gain"], width=5,
           color=[COULEURS[produit] if g > 0 else "#c1121f" for g in hebdo["gain"]])
    ax.axhline(0, color="black", lw=0.8)
    ax.set_title(f"{produit} \\u2014 gain hebdomadaire vs baseline m\\u00e9tier (%)", fontsize=10)
    ax.set_ylabel("gain (%)")
plt.tight_layout()
plt.show()
"""),

    ("md", """### 9.1 Périodes difficiles

**Virement reçu.** Deux semaines dominent toute l'erreur :

- **semaine du 2026-05-18** — gain **−20,2 %** : l'événement du 20 mai
  (100 972) n'est pas anticipé (sous-prévision massive) ;
- **semaine du 2026-06-01** — gain **−267,7 %** : le volume engagé sur le
  1ᵉʳ juin (98 692) ne se matérialise pas (sur-prévision massive).

**Les neuf autres semaines sont largement gagnées** (jusqu'à +89,8 %) : hors
événement, l'estimation du niveau courant hors jours de paie fonctionne bien.
**Toute la performance du produit se joue sur 2 à 3 journées.**

**Annulation CE.** Gain positif sur **8 semaines sur 11**. Les pertes sont
faibles et sans structure apparente ; la dernière « semaine » ne compte qu'un
seul jour (2026-07-27) et n'est pas interprétable.

**Retour CE.** Gains et pertes **alternent sans structure** — 6 semaines
positives, 5 négatives, amplitudes faibles. C'est exactement le profil attendu
d'un bruit de Poisson autour d'un niveau correctement estimé : il n'y a rien à
expliquer au-delà du tirage aléatoire.

### 9.2 Sur- et sous-prévisions

| Produit | Biais test | Nature |
|---|---:|---|
| Virement reçu | **+1 668** | sur-prévision concentrée sur **une seule journée** (2026-06-01) |
| Annulation CE | −0,034 | **centré** — aucun biais systématique |
| Retour CE | +0,067 | légère sur-prévision, cohérente avec l'inertie assumée de MM56 |

> **Cette analyse sert à expliquer les résultats, pas à les optimiser.** Aucune
> correction n'est dérivée de ces constats."""),

    ("md", """## 10. Limites

### Limites du dispositif de test

1. **Horizon court** — 71 jours, soit **2 à 3 événements de paie seulement** pour
   Virement reçu. Sur un produit événementiel, cela signifie que **le résultat
   entier tient sur 2 ou 3 journées**. L'intervalle de confiance implicite est
   très large.
2. **Une seule période** — mai à juillet 2026. Aucune saisonnalité annuelle n'est
   testée ; le Ramadan n'y figure pas.
3. **Volumes faibles** — 169 transactions au total pour Annulation CE, **45** pour
   Retour CE sur 71 jours. Une poignée de tirages de Poisson déplace les
   métriques.
4. **Aucun test de significativité** n'est praticable et aucun n'est rapporté :
   avec ces effectifs, il ne produirait qu'une fausse précision.

### Limites par produit

| Produit | Limite principale |
|---|---|
| Virement reçu | La règle **a manqué ses dates** sur le seul cas testé. Le test contenait un événement déplacé au 20 mai qu'aucune règle calendaire ne pouvait anticiper, et un report du vendredi qui n'a pas eu lieu. |
| Annulation CE | Le régime du test est **plus facile** que celui du développement (série stabilisée). Le bon résultat ne prouve pas la robustesse à un nouveau changement de régime. |
| Retour CE | 45 transactions sur 71 jours — le bruit de Poisson domine. Le nombre **56 reste non optimal** (plateau plat), et sa non-optimalité n'est pas davantage tranchée par le test. |

### Limites métier — inchangées depuis le gel

- **Virement reçu** : la convention exacte de l'émetteur quand le dernier jour
  ouvré tombe un vendredi reste **non documentée**. Le test suggère fortement
  qu'elle n'est pas celle qui avait été inférée — **question à l'encadrant**.
- **Retour Cash Express** : nature métier du produit et cause de sa croissance
  **toujours inconnues**. Aucune interprétation n'est inventée."""),

    ("md", """## 11. Verdict final Classe 2

Le verdict final distingue **trois choses différentes** — les confondre serait
précisément l'erreur que le protocole cherche à éviter.

| Produit | Stratégie | **Développement** | **Test** | **Décision opérationnelle** |
|---|---|---|---|---|
| **Virement reçu** | règle paie | 🟢 **A** *(+84,94 %, 4/4)* | 🟠 **Dégradé** *(+15,97 %, MASE 0,735)* | **Conserver, sous réserve** — reste la meilleure des six méthodes, mais la convention de date doit être **confirmée par l'émetteur** avant tout déploiement |
| **Annulation CE** | MM7 | 🟡 **B** *(+5,86 %, 2/4)* | 🟢 **Confirmé** *(+16,40 %, MASE 0,520)* | **Conserver** — adéquate, biais nul ; le verdict de développement **reste B** |
| **Retour CE** | MM56 glissante | 🟢 **A** *(+8,98 %, 4/4)* | 🟢 **Confirmé** *(+3,82 %, MASE 0,742)* | **Conserver** — erreur absolue améliorée, gain réduit par le resserrement général |

### Contradictions — assumées, non masquées

**1. Virement reçu : A en développement, dégradé au test.**
La contradiction est **réelle** et n'est pas atténuée. Elle a une explication
identifiée : le gain de développement était mesuré sur des plis où toutes les
exceptions à la règle de date étaient absentes (antérieures au 2025-10-06). Le
verdict A décrivait donc la performance de la règle **quand elle trouve la bonne
date** — pas sa probabilité de la trouver. Le test a fourni le cas défavorable
que le développement ne contenait pas.

**2. Annulation CE : B en développement, bon résultat au test.**
Le verdict de développement **reste B**. Le test ne le réécrit pas. Et il ne
suffirait de toute façon pas à le faire passer en A : MM7 reste **battue par le
lissage exponentiel** sur le test, exactement comme en développement. Le test
confirme donc *les deux moitiés* du verdict B — adéquate, non démontrée
supérieure.

**3. Retour CE : gain divisé par 2, erreur absolue améliorée.**
Ce n'est pas une contradiction mais une leçon de lecture : le gain relatif mesure
un **écart entre méthodes**, pas une qualité de prévision.

---

### Ce qui n'a **pas** été fait après l'ouverture du test

| Action | État |
|---|---|
| Stratégie modifiée | ❌ **NON** |
| Réentraînement | ❌ **NON** |
| Autre fenêtre testée | ❌ **NON** |
| Autre baseline ajoutée | ❌ **NON** |
| Feature créée | ❌ **NON** |
| Optuna lancé | ❌ **NON** |
| Recalibrage sur le test | ❌ **NON** |
| Test rouvert | ❌ **NON** — ouverture unique |

Le problème découvert sur la convention de date de Virement reçu est
**documenté comme problème découvert au test**. Il n'a **pas** été corrigé, et
aucune réévaluation n'a été conduite.

> ### Portée des conclusions
>
> Ces résultats mesurent le comportement de trois stratégies gelées sur **une
> période de 71 jours**. Ils ne prouvent aucune généralisation universelle : sur
> des séries de 45 à 169 transactions, et sur 2 à 3 événements de paie, la
> variance d'échantillonnage reste la limite dominante de l'interprétation."""),

    ("md", """## 12. Traçabilité

Condensats SHA-256 recalculés **après** l'évaluation et comparés à ceux relevés
**avant** l'ouverture du test. Toute divergence sur un fichier de stratégie
signifierait qu'une règle a été touchée pendant l'évaluation."""),

    ("code", """
condensats_apres = audit.condensats_suivis()
integrite = pd.DataFrame([
    {
        "fichier": nom,
        "sha_avant": condensats_avant[nom][:16],
        "sha_apres": condensats_apres[nom][:16],
        "identique": condensats_avant[nom] == condensats_apres[nom],
    }
    for nom in condensats_avant
])
print(f"Fichiers intacts : {int(integrite['identique'].sum())} / {len(integrite)}")
assert integrite["identique"].all(), "Un artefact a chang\\u00e9 pendant l'\\u00e9valuation !"
integrite
"""),

    ("code", """
chemins = E.sauvegarder(evaluation)
for nom, chemin in chemins.items():
    print(f"{nom:12s} -> {chemin.relative_to(RACINE)}")

print()
print(f"Lignes \\u00e9valu\\u00e9es : {sum(len(b['detail']) for b in evaluation['par_produit'].values())}")
print(f"P\\u00e9riode        : {DEBUT_TEST.date()} \\u2192 {FIN_TEST.date()} (71 jours \\u00d7 3 produits)")
"""),

    ("md", """---

# CLASSE 2 — ÉVALUATION FINALE TERMINÉE

**Test** : ouvert **une seule fois**, période `2026-05-18 → 2026-07-27`, 71 jours.

**Trois stratégies gelées, évaluées telles quelles :**

| Produit | Stratégie | MASE test | Gain test | Statut |
|---|---|---:|---:|---|
| Virement reçu | règle paie | 0,735 | +15,97 % | 🟠 dégradé vs développement |
| Annulation CE | MM7 | 0,520 | +16,40 % | 🟢 confirmé (verdict dev. reste B) |
| Retour CE | MM56 glissante | 0,742 | +3,82 % | 🟢 confirmé |

**Aucune stratégie modifiée, aucun réentraînement, aucune optimisation après
ouverture du test.**

Rapport complet : `reports/evaluation_finale_classe2.md`."""),
]


def construire() -> nbf.NotebookNode:
    notebook = nbf.v4.new_notebook()
    notebook.cells = [
        nbf.v4.new_markdown_cell(contenu) if genre == "md"
        else nbf.v4.new_code_cell(contenu.strip())
        for genre, contenu in CELLULES
    ]
    notebook.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    }
    return notebook


if __name__ == "__main__":
    from pathlib import Path

    chemin = Path(__file__).resolve().parent / "16_evaluation_finale_classe2.ipynb"
    nbf.write(construire(), chemin)
    print(f"Ecrit : {chemin}")
