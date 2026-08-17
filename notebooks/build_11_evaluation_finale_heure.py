"""Génère notebooks/11_evaluation_finale_heure.ipynb — évaluation finale du modèle C.

Notebook de **présentation en lecture seule**, sur le modèle de `build_10.py` :
il relit les artefacts publiés par `src.models.evaluate_final_heure` et les met
en forme. Il **n'ouvre pas le test** et **ne recalcule aucune métrique** —
`charger_test()` n'y est appelé nulle part.

C'est délibéré. Le test scellé s'ouvre une fois, dans un module unique et
journalisé ; un notebook qui le rouvrirait pour « rafraîchir » ses chiffres
multiplierait les ouvertures et ruinerait la garantie que le protocole cherche à
donner. Les tableaux affichés ici sont donc exactement ceux du rapport.
"""
import json
from pathlib import Path

cells = []


def md(source):
    cells.append({
        "cell_type": "markdown", "metadata": {},
        "source": source.strip("\n").splitlines(keepends=True),
    })


def code(source):
    cells.append({
        "cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
        "source": source.strip("\n").splitlines(keepends=True),
    })


# ---------------------------------------------------------------- 1. Présentation
md(r"""
# Évaluation finale — modèle C (maille heure)

**Stage PFA Wafacash Maroc — prévision de l'activité MyWafacash multi-produits**

> ## ⚠️ CE NOTEBOOK N'OUVRE PAS LE TEST
>
> `charger_test()` n'est appelé nulle part ici. Le test scellé a été ouvert
> **une seule fois**, par `src.models.evaluate_final_heure`, avec confirmation
> explicite et motif journalisé. Ce notebook **relit** les artefacts publiés et
> les met en forme : il ne recalcule rien, et rien de ce qu'il affiche ne peut
> dépendre d'une seconde ouverture.

## Ce qui a été mesuré

Le modèle **C** — LightGBM global multi-produits sous perte de Poisson, à la
maille **heure**, servant les **5 produits** dont c'est la maille de service —
a été évalué sur la période scellée **2026-05-18 → 2026-07-27** (71 jours).

Le modèle était **gelé** : 300 arbres, 43 variables, `seed = 42`, entraîné
jusqu'au 2026-05-17. Son empreinte SHA-256 a été vérifiée **avant** l'ouverture
du test et **après** l'évaluation — identique.

## Ce que cette étape n'est pas

C'est une **mesure**, pas une sélection. Aucun chiffre de ce notebook ne doit
servir à choisir un modèle, une variable ou un hyperparamètre : ce serait
retransformer le test en jeu de validation, et le chiffre publié redeviendrait
optimiste **sans qu'aucune métrique ne le signale**.
""")

code(r"""
from pathlib import Path
import json

import pandas as pd

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 50)

RACINE = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
PROCESSED = RACINE / "data" / "processed"
FIGURES = RACINE / "reports" / "figures"

def lire(nom):
    return pd.read_csv(PROCESSED / f"evaluation_finale_heure_{nom}.csv")
""")

# ---------------------------------------------------------------- 2. Gel
md(r"""
## 1. Le modèle évalué, et la preuve de son gel

Le SHA-256 est publié dans les métadonnées **au moment du gel**, donc avant toute
ouverture du test. Il est recalculé ici sur le fichier livré : s'ils diffèrent,
l'artefact n'est pas celui qui a été évalué.

Une réécriture, même fonctionnellement identique, changerait l'en-tête interne de
LightGBM et donc l'empreinte. C'est une preuve matérielle, pas une promesse.
""")

code(r"""
import hashlib

chemin_modele = RACINE / "models" / "final_heure.txt"
metadonnees = json.loads(
    (RACINE / "models" / "final_heure_metadonnees.json").read_text(encoding="utf-8")
)

condensat = hashlib.sha256(chemin_modele.read_bytes()).hexdigest()
publie = metadonnees["artefact"]["sha256"]

print("SHA-256 recalculé :", condensat)
print("SHA-256 publié    :", publie)
print("IDENTIQUES        :", condensat == publie)
print()
print("Arbres    :", metadonnees["arbres_construits"])
print("Variables :", metadonnees["n_features"])
print("Objective :", metadonnees["objective"])
print("Graine    :", metadonnees["reproductibilite"]["seed"])
print("Entraîné  :", metadonnees["periode_entrainement"]["debut"],
      "→", metadonnees["periode_entrainement"]["fin"])
print("Test ouvert à l'entraînement :", metadonnees["test_scelle"]["test_ouvert"])
""")

# ---------------------------------------------------------------- 3. Global
md(r"""
## 2. Métriques globales

Convention d'agrégation **officielle** : `mae_projet`, moyenne **non pondérée**
sur les produits actifs (D-026). Chaque produit compte pour un.

C'est la seule agrégation qui rende ce chiffre comparable à celui du backtesting,
et c'est celle qui a servi à toutes les décisions du projet. La version pondérée
par le volume existe et figure dans le rapport, mais elle **ne se substitue pas**
au critère.
""")

code(r"""
lire("global").round(4)
""")

md(r"""
### Comparaison aux baselines du projet

Les baselines sont celles **déjà définies** (`config.baselines.liste`), évaluées
sur exactement le même test, les mêmes lignes et les mêmes dénominateurs. Aucune
n'a été créée ni recalibrée sur le test.

`gain_*_pct` positif = le modèle C **réduit** l'erreur.
""")

code(r"""
lire("baselines").round(4)
""")

# ---------------------------------------------------------------- 4. Par produit
md(r"""
## 3. Résultats par produit

**Aucun produit n'est masqué**, quel que soit son résultat. Un modèle peut
améliorer la moyenne en dégradant la majorité des produits : la règle de décision
du projet impose de le voir.

Le verdict `performant` / `faible` est une convention de **lecture** (MASE < 1,
soit mieux que le naïf saisonnier) : elle n'écarte aucun produit et ne
sélectionne rien.
""")

code(r"""
lire("par_produit").round(4)
""")

# ---------------------------------------------------------------- 5. Stabilité
md(r"""
## 4. Stabilité dans le temps

La question : la performance globale est-elle portée par quelques journées
favorables, ou tient-elle sur toute la durée du test ?

Le dénominateur du MASE reste celui du développement, **identique pour toutes les
semaines** : le faire varier rendrait les MASE hebdomadaires incomparables entre
eux.
""")

code(r"""
lire("temporel").round(4)
""")

md(r"""
## 5. Comparaison au backtesting

C'est la question de la **généralisation**. Les deux chiffres partagent la
convention d'agrégation et la règle du dénominateur, mais ne sont pas identiques
par construction : le backtesting moyenne 4 plis de 56 jours *à l'intérieur* du
développement, le test est une période unique de 71 jours qui *suit*
l'entraînement.

Un écart n'est donc pas mécaniquement un défaut de généralisation — il peut
refléter la difficulté propre de la période de test.
""")

code(r"""
lire("backtest").round(4)
""")

# ---------------------------------------------------------------- 6. Figures
md(r"""
## 6. Figures

Produites par le module d'évaluation, elles sont affichées ici telles quelles.
""")

code(r"""
from IPython.display import Image, display

for nom in [
    "mae_par_produit",
    "gain_baseline",
    "reel_vs_prevu",
    "distribution_erreurs",
    "biais_par_produit",
    "erreur_par_heure",
]:
    chemin = FIGURES / f"evaluation_finale_heure_{nom}.png"
    if chemin.exists():
        print(nom)
        display(Image(filename=str(chemin)))
""")

# ---------------------------------------------------------------- 7. Conclusion
md(r"""
## 7. Lecture

Le rapport complet — méthodologie, analyse des erreurs, biais temporel, périodes
particulières, généralisation, limites et conclusion — est dans
[`reports/evaluation_finale_heure.md`](../reports/evaluation_finale_heure.md).

### La règle qui s'applique à partir d'ici

**Le test est consommé.** Le résultat obtenu est le résultat officiel du modèle C.
Il est désormais interdit de réentraîner, de changer les variables ou les
hyperparamètres, de refaire le test, d'écarter les observations difficiles ou
d'ajuster la baseline en fonction de ce qui précède.

Toute amélioration éventuelle devra faire l'objet d'une **nouvelle version** du
modèle et d'un **nouveau protocole de validation**, avec un jeu de test qui n'a
pas été ouvert.
""")

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3", "language": "python", "name": "python3",
        },
        "language_info": {"name": "python", "version": "3.12"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

chemin = Path(__file__).parent / "11_evaluation_finale_heure.ipynb"
chemin.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"Notebook ecrit : {chemin} ({len(cells)} cellules)")
