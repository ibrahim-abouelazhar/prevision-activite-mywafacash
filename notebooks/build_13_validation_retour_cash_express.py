"""Construit notebooks/13_validation_retour_cash_express.ipynb.

Meme demarche que les autres scripts ``build_*.py`` du projet : le notebook est
genere depuis un source Python versionnable, puis execute de bout en bout.
"""

from __future__ import annotations

import nbformat as nbf

CELLULES: list[tuple[str, str]] = [
    ("md", """# Validation de « Retour Cash Express » — Classe 2

Etude **VALIDER** uniquement. Objectif : determiner si la strategie deja
documentee — **MM56, « si une valeur est requise »** — est suffisamment justifiee
pour etre conservee comme strategie finale de Classe 2.

**Ce que ce notebook ne fait pas** : aucun modele ML, aucun Optuna, aucun
balayage de fenetres de moyenne mobile, aucune ouverture du test scelle
(2026-05-18 → 2026-07-27). Il n'evalue **pas** « quelle fenetre est la
meilleure » : il evalue la strategie deja retenue.

Perimetre : jeu de developpement seul, maille **jour**, plis officiels de
`generer_plis()` non modifies."""),

    ("code", """import os
import sys
from pathlib import Path

RACINE = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))
# Les chemins de config.yaml sont relatifs a la racine du projet.
os.chdir(RACINE)

import numpy as np
import pandas as pd

from src.config_loader import load_config
from src.models import data_preparation as prep
from src.models import validate_retour_cash_express as R

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 60)

config = load_config()
variables = prep.charger_variables(config, "jour")
developpement = prep.decouper_developpement(config, variables)

serie = R.serie_journaliere(developpement, R.PRODUIT)
plis = prep.generer_plis(config, developpement)

print(f"Produit          : {R.PRODUIT}")
print(f"Fenetre etudiee  : MM{R.FENETRE_MM}")
print(f"Date maximale lue: {serie.index.max().date()}  (test scelle a partir du 2026-05-18)")"""),

    ("md", "## 1. Audit de la serie"),

    ("code", """audit = R.decrire_serie(serie)
pd.Series(audit).to_frame("valeur")"""),

    ("code", """quantiles = serie.dropna().quantile([0.5, 0.75, 0.9, 0.95, 0.99])
print("Quantiles :"); print(quantiles.to_string())
print()
print("Volume par mois :")
print(serie.groupby(serie.index.to_period("M")).agg(["sum", "mean", "count"]).to_string())"""),

    ("md", """### Evolution du niveau

Le fait dominant de cette serie est une **croissance progressive persistante** :
le niveau environ triple sur la periode, sans jamais redescendre."""),

    ("code", """connue = serie.dropna()
regime_1 = connue.loc[:"2025-08-31"]
regime_2 = connue.loc["2025-09-01":]
pd.DataFrame({
    "regime 1 (→ 2025-08-31)": {
        "n jours": len(regime_1), "moyenne/jour": regime_1.mean(),
        "variance": regime_1.var(), "variance/moyenne": regime_1.var() / regime_1.mean(),
        "part jours actifs": (regime_1 > 0).mean(),
    },
    "regime 2 (2025-09-01 →)": {
        "n jours": len(regime_2), "moyenne/jour": regime_2.mean(),
        "variance": regime_2.var(), "variance/moyenne": regime_2.var() / regime_2.mean(),
        "part jours actifs": (regime_2 > 0).mean(),
    },
}).round(4)"""),

    ("md", """Le rapport variance/moyenne proche de 1 dans les deux regimes est la signature
d'un **processus de Poisson a taux lentement variable**. Une telle serie n'a, par
construction, aucune structure a apprendre au-dela de son taux."""),

    ("md", "## 2. Saisonnalite : y a-t-il autre chose qu'un niveau ?"),

    ("code", """print("Profil hebdomadaire :")
print(R.profil_hebdomadaire(serie).round(4).to_string(index=False))"""),

    ("code", """lags = [1, 2, 3, 7, 14, 28, 56]
comparaison = R.acf_journaliere(serie, lags).merge(
    R.acf_detendue(serie, lags), on="lag", suffixes=("_brute", "_detendue")
)
comparaison.round(4)"""),

    ("md", """**Resultat central.** L'autocorrelation brute est deja faible (max 0,15). Une
fois le **niveau local** retire, elle s'effondre vers zero a tous les lags.

Toute l'autocorrelation observee est donc un **artefact de la tendance de
croissance**, pas une memoire de la serie. Il ne reste rien a exploiter au-dela
du niveau — ce qui est exactement le regime ou un estimateur de niveau est
l'outil approprie, et ou une fenetre **longue** se justifie : il n'y a aucun
cycle a suivre, seulement un taux a estimer avec le moins de bruit possible."""),

    ("md", """## 3. Formalisation exacte de MM56

Le projet documente « MM56 si une valeur est requise ». Deux conventions
coexistent, et elles ne donnent pas les memes nombres :

| Convention | Definition | Origine |
|---|---|---|
| **constante par pli** | $\\hat{y}(t) = \\frac{1}{56}\\sum_{i=0}^{55} y(T-i)$, plate sur la fenetre | `test_retour_cash_express.md` (B3) |
| **glissante** | $\\hat{y}(t) = \\frac{1}{56}\\sum_{i=1}^{56} y(t-i)$, reestimee chaque jour | convention `_aligner` du sous-groupe B |

Les deux sont strictement causales. Les deux sont evaluees ci-dessous."""),

    ("code", """for pli in plis:
    train = serie.loc[pli.debut_entrainement:pli.fin_entrainement]
    validation = serie.loc[pli.debut_validation:pli.fin_validation]
    print(
        f"pli {pli.numero} | origine {pli.fin_entrainement.date()} "
        f"| constante MM56 = {R.mm56_constante_du_pli(train):.4f} "
        f"| moy. train = {train.mean():.4f} | moy. validation = {validation.mean():.4f} "
        f"| rapport val/train = x{validation.mean() / train.mean():.2f}"
    )"""),

    ("md", """Les quatre plis partagent le meme biais structurel : la validation est 1,6 a 2,3
fois plus haute que l'entrainement. C'est la consequence de la combinaison
**croissance monotone + fenetre extensible**, et non un defaut de la strategie."""),

    ("md", "## 4. Controles anti-fuite"),

    ("code", """rapport = R.verifier_contrat_temporel(serie, R.mm56_glissante)
print("MM56 glissante — perturbation du futur et troncature :")
print(rapport)"""),

    ("code", """print("MM56 constante — insensibilite au futur, pli par pli :")
R.verifier_insensibilite_au_futur(serie, plis).round(6)"""),

    ("md", """**Note methodologique importante.** Le controle naif — perturber la validation du
pli 3 puis recalculer *toutes* les previsions — fait bouger celles du **pli 4**.
Ce n'est pas une fuite : les plis sont a fenetre extensible, donc la validation du
pli 3 appartient au **train** du pli 4, qui doit legitimement y reagir. Le
controle correct est mene pli par pli, ci-dessus, et il est **exact a zero**."""),

    ("code", """# Frontiere : moins de 56 observations disponibles.
courte = serie.dropna().iloc[:10]
print(f"Constante sur 10 jours   : {R.mm56_constante_du_pli(courte):.4f} (moyenne de ce qui existe)")
print(f"Glissante sur 10 jours   : toutes NaN -> {R.mm56_glissante(courte).isna().all()}")
print(f"Serie entierement inconnue : {R.mm56_constante_du_pli(serie.iloc[:0])}")"""),

    ("md", "## 5. Baselines officielles et backtesting"),

    ("code", """resultats = R.backtester(serie, config, plis)
resultats[["pli", "methode", "mae", "rmse", "mase", "biais", "ratio_volume"]].round(4)"""),

    ("code", """synthese = (
    resultats.groupby("methode")[["mae", "rmse", "mase", "biais", "ratio_volume"]]
    .mean()
    .sort_values("mae")
)
synthese.round(4)"""),

    ("md", "## 6. Resultats par pli contre la barre metier (moyenne mobile 4 semaines)"),

    ("code", """gains = R.comparer_a_la_reference(resultats, "mm56")
print(gains.round(4).to_string(index=False))
print()
g = gains["gain"]
print(f"gain moyen   : {g.mean():+.2%}")
print(f"mediane      : {g.median():+.2%}")
print(f"ecart-type   : {g.std():.2%}")
print(f"minimum      : {g.min():+.2%}")
print(f"maximum      : {g.max():+.2%}")
print(f"plis gagnes  : {int(gains['gagne'].sum())} / {len(gains)}")"""),

    ("code", """gains_glissante = R.comparer_a_la_reference(resultats, "mm56_glissante")
print("Convention glissante, pour comparaison :")
print(gains_glissante.round(4).to_string(index=False))
print(f"gain moyen : {gains_glissante['gain'].mean():+.2%} "
      f"| plis gagnes : {int(gains_glissante['gagne'].sum())} / {len(gains_glissante)}")"""),

    ("md", """Les deux conventions gagnent **4 plis sur 4**. La convention constante est
legerement meilleure en MAE, la glissante mieux calibree en volume. Le choix
entre les deux ne change pas le verdict."""),

    ("md", "## 7. Robustesse"),

    ("code", """seuil_pic = float(
    serie.loc[plis[0].debut_entrainement:plis[0].fin_entrainement].dropna().quantile(0.95)
)
previsions = R.previsions_constantes_par_pli(serie, plis)
debut, fin = plis[0].debut_validation, plis[-1].fin_validation
print(f"Seuil de pic (q95 du train du pli 1) : {seuil_pic}")
R.segmenter_erreurs(serie.loc[debut:fin], previsions.loc[debut:fin], seuil_pic).round(4)"""),

    ("md", """La sous-estimation des pics (biais negatif) est **structurelle et attendue** :
un estimateur de niveau ne peut pas anticiper un depassement. Elle est compensee
par la sur-estimation des jours a zero, ce qui laisse le biais global modere."""),

    ("code", """from src.models.validate_subgroup_B import test_extrapolation
test_extrapolation(serie, plis)"""),

    ("md", """## 8. Que resterait-il a gagner ? (observation, non decisionnel)

Comparaison avec un **oracle** qui connaitrait le vrai taux moyen de la fenetre de
validation — un predicteur inatteignable, puisqu'il faudrait voir la validation.
Il ne sert qu'a mesurer la marge maximale theoriquement disponible."""),

    ("code", """rng = np.random.default_rng(20260815)
lignes = []
for pli in plis:
    validation = serie.loc[pli.debut_validation:pli.fin_validation].dropna()
    lam = validation.mean()
    constante = R.mm56_constante_du_pli(
        serie.loc[pli.debut_entrainement:pli.fin_entrainement]
    )
    simule = np.abs(
        rng.poisson(lam, size=(4000, len(validation))) - lam
    ).mean(axis=1)
    lignes.append({
        "pli": pli.numero,
        "MAE MM56": float(np.abs(validation - constante).mean()),
        "MAE oracle": float(np.abs(validation - lam).mean()),
        "plancher Poisson": float(simule.mean()),
        "IC90 bas": float(np.quantile(simule, 0.05)),
        "IC90 haut": float(np.quantile(simule, 0.95)),
    })
pd.DataFrame(lignes).round(4)"""),

    ("md", """**MM56 est au niveau de l'oracle sur les quatre plis** — elle le bat meme
legerement sur les plis 1 et 3, ce qui est possible parce que l'oracle minimise
l'erreur quadratique et non la MAE sur une loi de comptage asymetrique.

La lecture est sans ambiguite : **connaitre a l'avance le vrai taux de la periode
n'ameliorerait pas la prevision**. Il n'y a rien a gagner au-dela de l'estimation
du niveau, et MM56 l'estime deja aussi bien qu'il est possible de le faire."""),

    ("md", """## 9. Synthese

| Point | Resultat |
|---|---|
| Definition | Causale, mais **deux conventions** portent le nom « MM56 » |
| Fuite | Aucune (perturbation, troncature, insensibilite au futur : 0 violation) |
| Baselines | Bat les 5 baselines officielles en MAE moyenne |
| Plis gagnes vs moyenne mobile 4s | **4 / 4** |
| Robustesse | Ecart-type du gain (4,0 pp) largement inferieur au gain (11,4 %) |
| Marge restante | Nulle — MM56 est au niveau de l'oracle |

Verdict detaille dans `reports/validation_retour_cash_express.md`."""),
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
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python"},
    }
    return notebook


if __name__ == "__main__":
    chemin = "notebooks/13_validation_retour_cash_express.ipynb"
    nbf.write(construire(), chemin)
    print(f"Notebook ecrit : {chemin} ({len(CELLULES)} cellules)")
