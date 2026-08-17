"""Choix du nombre d'iterations du modele final 15 min (etape 10, prealable).

    python -m src.models.analyse_iterations

LA QUESTION
-----------
Le modele final s'entraine sur **tout** le developpement (2025-01-01 ->
2026-05-17), donc **sans fenetre de validation**. L'arret anticipe n'a plus rien
sur quoi s'arreter : ``num_iterations`` doit etre FIXE a l'avance.

Les 11 fenetres du backtesting donnent des ``best_iteration`` allant de **411 a
1 828** — un facteur 4,4. Prendre leur moyenne (887) serait un choix par defaut,
pas un choix raisonne : rien ne dit que la moyenne des optima soit un bon
compromis, et une moyenne est tiree par ses valeurs extremes.

CE QUE CE MODULE MESURE, ET POURQUOI IL NE RELANCE RIEN
--------------------------------------------------------
La vraie question n'est pas « ou est l'optimum de chaque fenetre ? » mais
**« que coute-t-il de se tromper d'iteration ? »**. Si la courbe de validation
est plate autour de son minimum, une valeur unique convient a toutes les
fenetres ; si elle est pointue, aucune ne convient.

Les artefacts du backtesting n'ont conserve que le MAE final de chaque fenetre :
la courbe iteration par iteration etait enregistree dans une variable locale de
``lgbm.entrainer`` puis perdue. Ce module **reexecute les 11 ajustements Poisson
deja evalues** — meme configuration, meme graine, memes fenetres, meme
perimetre — et lit la prevision a chaque nombre d'iterations candidat.

Ce n'est **pas une nouvelle experience** : aucune variante, aucun objectif
nouveau, aucun hyperparametre modifie, aucune recherche. C'est la relecture
d'un dispositif deja evalue, a la seule fin d'observer ce que les artefacts
n'avaient pas conserve.

DEUX MAE, A NE PAS CONFONDRE
----------------------------
* ``mae_lgbm`` — la metrique ``l1`` que LightGBM calcule lui-meme, sur les
  lignes brutes de validation. C'est elle qui pilote l'arret anticipe.
* ``mae_projet`` — la moyenne **non ponderee par produit** de
  ``metrics.evaluer_par_produit``, restreinte aux produits servis et actifs.
  **C'est la metrique de decision du projet** (D-026), celle de tous les
  rapports.

Les deux different : un produit dense pese 46 fois plus dans la premiere que
dans la seconde. Le choix se fait sur ``mae_projet`` ; ``mae_lgbm`` est publiee
pour montrer l'ecart entre la regle d'arret et le critere de decision.

LE TEST N'EST PAS OUVERT
------------------------
Ce module ne charge que le developpement et ne connait pas
``charger_test``. Le choix de ``num_iterations`` est un reglage : le faire sur
le test le rendrait inutilisable comme evaluation independante.
"""

from __future__ import annotations

import argparse
import copy
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.config_loader import fixer_graines, load_config, maille_du_produit
from src.evaluation import metrics
from src.models import baseline as bl
from src.models import data_preparation as prep
from src.models import lightgbm_model as lgbm
from src.models import run_backtest_objectifs as rbo
from src.models import run_baselines as rb

logger = logging.getLogger(__name__)

CHEMIN_RAPPORT = Path("reports/iterations_finales_10.md")
CHEMIN_COURBES = Path("data/processed/iterations_courbes.csv")
CHEMIN_CANDIDATS = Path("data/processed/iterations_candidats.csv")
CHEMIN_PAR_FENETRE = Path("data/processed/iterations_par_fenetre.csv")

MAILLE = "15min"

# Grille de valeurs candidates. Volontairement large et reguliere : elle doit
# encadrer l'ensemble des `best_iteration` observes (411 -> 1 828) pour que la
# forme de la courbe soit lisible de part et d'autre de chaque optimum.
CANDIDATS = (
    200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100, 1200,
    1300, 1400, 1500, 1600, 1800, 2000, 2500, 3000,
)

# Tolerance de la « zone plate » : un nombre d'iterations est repute equivalent
# a l'optimum d'une fenetre si son MAE ne le depasse pas de plus de 0,5 %. En
# deca de ce seuil l'ecart est sans commune mesure avec la dispersion
# inter-fenetres (17,6 % du MAE, mesuree a l'etape 8.4).
TOLERANCE_PCT = 0.5


def _config_finale(config: dict) -> dict:
    """Configuration du protocole evalue : Poisson, arret `l1` (D-064).

    Strictement celle de la variante de reference du backtesting. Elle est lue
    depuis ``run_backtest_objectifs`` plutot que reecrite ici : deux definitions
    du meme protocole finiraient par diverger.
    """
    variante = rbo.variantes_objectif()[rbo.REFERENCE]
    return rbo.config_objectif(config, variante)


def _mae_projet(
    validation: pd.DataFrame,
    entrainement: pd.DataFrame,
    prevu: np.ndarray,
    config: dict,
) -> float:
    """MAE **par produit**, non pondere, sur les produits servis actifs.

    C'est la metrique de decision du projet (D-026), et non la moyenne sur les
    lignes brutes : un produit dense ne doit pas peser 46 fois plus qu'un
    produit creux dans le verdict.
    """
    predite = validation.assign(pred_modele=prevu)
    tableau = metrics.evaluer_par_produit(
        predite, entrainement, "pred_modele", config, MAILLE,
    )
    tableau["a_sa_maille"] = [
        maille_du_produit(config, p) == MAILLE for p in tableau["produit"]
    ]
    actifs = tableau[tableau["actif_en_validation"] & tableau["a_sa_maille"]]
    return float(actifs["mae"].mean()) if len(actifs) else float("nan")


def courbe_d_une_fenetre(
    config: dict,
    travail: pd.DataFrame,
    fenetre: rbo.Fenetre,
    candidats: tuple[int, ...] = CANDIDATS,
) -> tuple[pd.DataFrame, dict]:
    """Reajuste une fenetre et evalue le modele a chaque nombre d'iterations.

    Deux ajustements par fenetre, et non dix-neuf : le boosting etant
    deterministe a graine fixee, ``predict(num_iteration=n)`` donne exactement
    le modele qu'on aurait obtenu en s'arretant a *n* (verifie : predictions
    identiques au bit pres). Reentrainer a chaque candidat serait redondant.

    Le second ajustement, **sans arret anticipe**, est necessaire parce que
    ``early_stopping`` tronque le booster : sans lui, aucune fenetre ne pourrait
    etre evaluee au-dela de son propre optimum, et le cout du DEPASSEMENT — le
    risque principal d'une valeur fixe — resterait invisible.
    """
    variante = _config_finale(config)
    index_train, index_valid = rbo.indices_de_la_fenetre(travail, fenetre)
    entrainement = travail.loc[index_train]
    validation = travail.loc[index_valid]

    # Les garde-fous du backtesting, reappliques : ce module doit etre aussi sur
    # que celui dont il relit les resultats.
    rbo._verifier_hors_test(config, entrainement, f"fenetre {fenetre.numero}, entrainement")
    rbo._verifier_hors_test(config, validation, f"fenetre {fenetre.numero}, validation")
    rbo._verifier_anteriorite(entrainement, validation, fenetre)

    # 1. L'ajustement du backtesting, AVEC arret anticipe : il donne le
    #    `best_iteration` de reference, celui qu'a retenu l'experience evaluee.
    _, rapport = lgbm.entrainer(
        entrainement, validation, variante, MAILLE, filtrer_validation=True,
    )
    best = int(rapport["iterations_retenues"])

    # 2. Le meme ajustement SANS arret anticipe, pousse au plafond.
    #
    #    Indispensable : `early_stopping` TRONQUE le booster a son
    #    `best_iteration`, si bien que le premier modele ne peut rien dire de ce
    #    qui se passe AU-DELA de son optimum. Or c'est precisement le risque
    #    d'une valeur fixe — depasser l'optimum d'une fenetre courte. Sans ce
    #    second ajustement, l'analyse ne verrait qu'un cote de chaque courbe et
    #    conclurait a tort que « plus haut est toujours sans risque ».
    #
    #    Le boosting etant deterministe a graine fixee, les `best` premiers
    #    arbres sont RIGOUREUSEMENT les memes que ceux du modele 1 : c'est le
    #    meme ajustement, simplement poursuivi plus loin.
    sans_arret = copy.deepcopy(variante)
    sans_arret["modele_lgbm"]["early_stopping_rounds"] = 0
    modele, _ = lgbm.entrainer(
        entrainement, validation, sans_arret, MAILLE, filtrer_validation=True,
    )
    total = int(modele.num_trees())

    colonnes = lgbm.colonnes_explicatives(validation, variante)
    matrice = lgbm._matrice(validation, colonnes)

    # `best_iteration` est ajoute a la grille : c'est le point de reference de
    # la fenetre, il doit figurer dans la courbe meme s'il n'est pas rond.
    points = sorted({c for c in candidats if c <= total} | {best})

    lignes = []
    for n in points:
        prevu = modele.predict(matrice, num_iteration=n)
        lignes.append({
            "fenetre": fenetre.numero,
            "iterations": n,
            "est_best_iteration": n == best,
            "mae_projet": round(_mae_projet(validation, entrainement, prevu, variante), 6),
            "mae_lgbm": round(float(
                np.abs(
                    validation["nb_transactions"].astype("Float64")
                    .to_numpy(dtype="float64", na_value=np.nan) - prevu
                )[validation["nb_transactions"].notna().to_numpy()].mean()
            ), 6),
        })

    courbe = pd.DataFrame(lignes)
    resume = {
        "fenetre": fenetre.numero,
        "debut_validation": fenetre.debut_validation.date().isoformat(),
        "fin_validation": fenetre.fin_validation.date().isoformat(),
        "jours_entrainement": fenetre.jours_entrainement,
        "best_iteration": best,
        "arbres_construits": total,
        "mae_projet_au_best": float(
            courbe.loc[courbe["est_best_iteration"], "mae_projet"].iloc[0]
        ),
    }

    # L'optimum de la courbe `mae_projet` n'est PAS force le `best_iteration` de
    # LightGBM : l'arret est juge sur `l1` (lignes brutes), le projet decide sur
    # la moyenne par produit. L'ecart entre les deux est une information.
    meilleur = courbe.loc[courbe["mae_projet"].idxmin()]
    resume["iterations_optimales_projet"] = int(meilleur["iterations"])
    resume["mae_projet_optimal"] = float(meilleur["mae_projet"])
    logger.info(
        "Fenetre %2d : best_iteration=%4d | optimum projet=%4d | MAE %.4f -> %.4f",
        fenetre.numero, best, resume["iterations_optimales_projet"],
        resume["mae_projet_au_best"], resume["mae_projet_optimal"],
    )
    return courbe, resume


def regret_par_candidat(
    courbes: pd.DataFrame, tolerance_pct: float = TOLERANCE_PCT,
) -> pd.DataFrame:
    """Cout d'une valeur unique de ``num_iterations`` pour toutes les fenetres.

    Pour chaque candidat *n* et chaque fenetre, le **regret** est l'ecart
    relatif entre le MAE obtenu a *n* et le meilleur MAE atteignable sur cette
    fenetre. Le regret est nul sur la fenetre dont *n* est l'optimum, et croit
    a mesure qu'on s'en eloigne.

    Deux resumes sont produits :

    * ``regret_moyen`` — le cout attendu, mais une moyenne se laisse tirer par
      une fenetre atypique ;
    * ``regret_max`` — le cout dans le **pire** cas. C'est le critere minimax :
      choisir *n* qui minimise le pire regret, c'est se premunir contre la
      fenetre la plus defavorable plutot que d'optimiser un cas moyen qui ne se
      produira peut-etre jamais. Pour un modele qui tournera en production sur
      des periodes inconnues, c'est le critere pertinent.
    """
    optima = courbes.groupby("fenetre", observed=True)["mae_projet"].min()

    table = courbes.copy()
    table["mae_optimal_fenetre"] = table["fenetre"].map(optima)
    table["regret_pct"] = (
        100 * (table["mae_projet"] - table["mae_optimal_fenetre"])
        / table["mae_optimal_fenetre"]
    )

    # Seuls les candidats evalues sur TOUTES les fenetres sont comparables : un
    # candidat absent d'une fenetre aurait un regret moyen calcule sur moins de
    # points, donc flatteur. Avec l'ajustement sans arret anticipe, toutes les
    # fenetres atteignent `num_boost_round` et aucun candidat n'est ecarte ; le
    # filtre reste en place comme garde-fou, et ce qu'il retire est journalise.
    n_fenetres = courbes["fenetre"].nunique()
    complets = table.groupby("iterations", observed=True)["fenetre"].nunique()
    retenus = complets[complets == n_fenetres].index
    ecartes = sorted(set(complets.index) - set(retenus))
    if ecartes:
        logger.warning(
            "Candidats ecartes du bilan (evalues sur moins de %d fenetres) : %s",
            n_fenetres, ecartes,
        )

    bilan = (
        table[table["iterations"].isin(retenus)]
        .groupby("iterations", observed=True)
        .agg(
            regret_moyen_pct=("regret_pct", "mean"),
            regret_median_pct=("regret_pct", "median"),
            regret_max_pct=("regret_pct", "max"),
            mae_projet_moyen=("mae_projet", "mean"),
        )
        .reset_index()
    )
    bilan["fenetres_dans_la_tolerance"] = [
        int((table[(table["iterations"] == n)]["regret_pct"] <= tolerance_pct).sum())
        for n in bilan["iterations"]
    ]
    bilan["n_fenetres"] = n_fenetres
    return bilan.round(4)


def zone_plate(courbes: pd.DataFrame, tolerance_pct: float = TOLERANCE_PCT) -> pd.DataFrame:
    """Plage d'iterations equivalente a l'optimum, fenetre par fenetre.

    Si ces plages ont une intersection commune, une valeur unique convient a
    toutes les fenetres et le choix est facile. Sinon, il faut arbitrer — et
    savoir lesquelles on sacrifie.
    """
    lignes = []
    for numero, bloc in courbes.groupby("fenetre", observed=True):
        optimum = bloc["mae_projet"].min()
        seuil = optimum * (1 + tolerance_pct / 100)
        dans = bloc[bloc["mae_projet"] <= seuil]["iterations"]
        lignes.append({
            "fenetre": int(numero),
            "mae_optimal": round(float(optimum), 4),
            "seuil_tolerance": round(float(seuil), 4),
            "iterations_min_acceptable": int(dans.min()),
            "iterations_max_acceptable": int(dans.max()),
            "largeur_zone_plate": int(dans.max() - dans.min()),
        })
    return pd.DataFrame(lignes)


def intersection_des_zones(zones: pd.DataFrame) -> dict:
    """Plage d'iterations acceptable pour TOUTES les fenetres, si elle existe."""
    borne_basse = int(zones["iterations_min_acceptable"].max())
    borne_haute = int(zones["iterations_max_acceptable"].min())
    return {
        "intersection_existe": borne_basse <= borne_haute,
        "borne_basse": borne_basse,
        "borne_haute": borne_haute,
        "fenetres_contraignantes_basse": zones.loc[
            zones["iterations_min_acceptable"] == borne_basse, "fenetre"
        ].tolist(),
        "fenetres_contraignantes_haute": zones.loc[
            zones["iterations_max_acceptable"] == borne_haute, "fenetre"
        ].tolist(),
    }


def _analyser(config: dict, candidats: tuple[int, ...]) -> dict:
    """Reexecute les 11 fenetres et construit toutes les lectures."""
    logger.info("=" * 70)
    logger.info("CHOIX DE num_iterations — modele final %s", MAILLE)
    logger.info("=" * 70)

    df = prep.charger_variables(config, MAILLE)
    developpement = prep.decouper_developpement(config, df)
    rbo._verifier_hors_test(config, developpement, "jeu de developpement")

    fenetres = rbo.generer_fenetres(config, developpement)
    travail = lgbm.preparer_categorielles(
        bl.calculer_baselines(developpement, config, MAILLE), config
    )
    rbo._verifier_hors_test(config, travail, "jeu de travail")

    courbes, resumes = [], []
    for fenetre in fenetres:
        courbe, resume = courbe_d_une_fenetre(config, travail, fenetre, candidats)
        courbes.append(courbe)
        resumes.append(resume)

    toutes = pd.concat(courbes, ignore_index=True)
    par_fenetre = pd.DataFrame(resumes)
    zones = zone_plate(toutes)
    return {
        "courbes": toutes,
        "par_fenetre": par_fenetre.merge(zones, on="fenetre", how="left"),
        "candidats": regret_par_candidat(toutes),
        "zones": zones,
        "intersection": intersection_des_zones(zones),
    }


def ecrire_rapport(bloc: dict) -> None:
    """Redige reports/iterations_finales_10.md."""
    morceaux: list[str] = []
    ajouter = morceaux.append

    par_fenetre = bloc["par_fenetre"]
    candidats = bloc["candidats"]
    inter = bloc["intersection"]

    meilleur_max = candidats.loc[candidats["regret_max_pct"].idxmin()]
    meilleur_moyen = candidats.loc[candidats["regret_moyen_pct"].idxmin()]

    ajouter(f"""# Étape 10 — Choix de `num_iterations` pour le modèle final 15 min

**Stage PFA Wafacash Maroc — prévision de l'activité MyWafacash multi-produits**

Le modèle final s'entraîne sur **tout** le développement (2025-01-01 →
2026-05-17), donc **sans fenêtre de validation**. L'arrêt anticipé n'a plus rien
sur quoi s'arrêter : `num_iterations` doit être fixé à l'avance.

Les 11 fenêtres du backtesting donnent des `best_iteration` allant de
**{int(par_fenetre['best_iteration'].min())} à {int(par_fenetre['best_iteration'].max())}**
— un facteur {par_fenetre['best_iteration'].max() / par_fenetre['best_iteration'].min():.1f}.
Leur moyenne ({par_fenetre['best_iteration'].mean():.0f}) serait un choix par
défaut, pas un choix raisonné.

> **Le jeu de test n'a pas été ouvert.** Tout est mesuré sur le développement.
> Choisir `num_iterations` sur le test le rendrait inutilisable comme évaluation
> indépendante.

## Ce qui a été exécuté — et pourquoi ce n'est pas une nouvelle expérience

Les artefacts du backtesting n'avaient conservé que le MAE final de chaque
fenêtre ; la courbe itération par itération était perdue. Les **11 mêmes
ajustements Poisson** ont donc été réexécutés — même configuration, même graine,
mêmes fenêtres, même périmètre, `metric: l1` (D-064) — pour lire la prévision à
chaque nombre d'itérations candidat.

Aucune variante, aucun hyperparamètre modifié, aucune recherche, aucun Optuna.
Un seul ajustement par fenêtre : `predict(num_iteration=n)` tronque l'ensemble
d'arbres déjà construit, ce qui donne exactement le modèle qu'on aurait obtenu
en s'arrêtant à *n*.

### Deux MAE, à ne pas confondre

- **`mae_projet`** — moyenne **non pondérée par produit** (D-026), restreinte aux
  produits servis et actifs. **C'est la métrique de décision**, celle de tous les
  rapports, et c'est sur elle que le choix se fait.
- **`mae_lgbm`** — la métrique `l1` que LightGBM calcule sur les lignes brutes.
  C'est elle qui pilote l'arrêt anticipé, mais un produit dense y pèse 46 fois
  plus qu'un produit creux.

Les deux sont publiées : l'écart entre elles explique pourquoi le
`best_iteration` de LightGBM n'est pas toujours l'optimum du projet.

---

## a) Par fenêtre — optimum et zone plate

`iterations_optimales_projet` est l'optimum de `mae_projet` ; il diffère du
`best_iteration` de LightGBM, qui optimise `l1`.

La **zone plate** est la plage d'itérations dont le MAE ne dépasse pas l'optimum
de la fenêtre de plus de {TOLERANCE_PCT} %. Ce seuil est délibérément lâche au
regard de la dispersion inter-fenêtres (17,6 % du MAE, étape 8.4) : en deçà,
l'écart n'a aucune portée pratique.
""")
    ajouter(rb._markdown(par_fenetre))

    ajouter(f"""
### Intersection des zones plates

- Borne basse la plus contraignante : **{inter['borne_basse']}** (fenêtre(s) {inter['fenetres_contraignantes_basse']})
- Borne haute la plus contraignante : **{inter['borne_haute']}** (fenêtre(s) {inter['fenetres_contraignantes_haute']})
- Une valeur unique convient-elle à **toutes** les fenêtres ? **{'OUI' if inter['intersection_existe'] else 'NON'}**
""")

    ajouter(f"""
## b) Regret par valeur candidate

Pour chaque candidat *n*, le **regret** d'une fenêtre est l'écart relatif entre
son MAE à *n* et le meilleur MAE qu'elle pouvait atteindre. Deux lectures :

- `regret_moyen_pct` — le coût attendu ; une moyenne se laisse tirer par une
  fenêtre atypique.
- `regret_max_pct` — le coût dans le **pire** cas. Minimiser ce maximum
  (critère minimax) prémunit contre la fenêtre la plus défavorable, plutôt que
  d'optimiser un cas moyen qui ne se produira peut-être jamais. Pour un modèle
  destiné à des périodes inconnues, c'est le critère pertinent.

`fenetres_dans_la_tolerance` compte les fenêtres pour lesquelles *n* est à moins
de {TOLERANCE_PCT} % de leur optimum.
""")
    ajouter(rb._markdown(candidats))

    ajouter(f"""
### Lecture

| Critère | Valeur retenue | Regret moyen | Regret max |
|---|---|---|---|
| Minimise le regret **maximal** (minimax) | **{int(meilleur_max['iterations'])}** | {meilleur_max['regret_moyen_pct']:.3f} % | {meilleur_max['regret_max_pct']:.3f} % |
| Minimise le regret **moyen** | {int(meilleur_moyen['iterations'])} | {meilleur_moyen['regret_moyen_pct']:.3f} % | {meilleur_moyen['regret_max_pct']:.3f} % |
| Moyenne des `best_iteration` | {par_fenetre['best_iteration'].mean():.0f} | *(voir tableau)* | |
| Médiane des `best_iteration` | {par_fenetre['best_iteration'].median():.0f} | *(voir tableau)* | |

---

## Reproductibilité

```bash
python -m src.models.analyse_iterations
```

Graine `42`. Exports : `data/processed/iterations_*.csv`.

**Aucune décision n'est appliquée.** `config.yaml` n'est pas modifié, le modèle
final n'est pas entraîné, le test n'est pas ouvert.
""")

    CHEMIN_RAPPORT.parent.mkdir(parents=True, exist_ok=True)
    CHEMIN_RAPPORT.write_text("\n".join(morceaux), encoding="utf-8")
    logger.info("Rapport ecrit : %s", CHEMIN_RAPPORT)


def main(candidats: tuple[int, ...] = CANDIDATS) -> dict:
    """Point d'entree CLI."""
    config = load_config()
    fixer_graines(config)

    bloc = _analyser(config, candidats)

    CHEMIN_COURBES.parent.mkdir(parents=True, exist_ok=True)
    bloc["courbes"].to_csv(CHEMIN_COURBES, index=False)
    bloc["candidats"].to_csv(CHEMIN_CANDIDATS, index=False)
    bloc["par_fenetre"].to_csv(CHEMIN_PAR_FENETRE, index=False)
    logger.info("Artefacts ecrits dans data/processed/iterations_*.csv")

    ecrire_rapport(bloc)

    logger.info("Par fenetre :\n%s", bloc["par_fenetre"].to_string(index=False))
    logger.info("Candidats :\n%s", bloc["candidats"].to_string(index=False))
    logger.info("Intersection des zones plates : %s", bloc["intersection"])
    return bloc


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-8s %(name)s — %(message)s",
    )
    parser = argparse.ArgumentParser(
        description="Choix de num_iterations pour le modele final 15 min.",
    )
    parser.add_argument(
        "--candidat", type=int, action="append", default=None,
        help="Valeur candidate (repetable ; defaut : grille 200 -> 3000).",
    )
    args = parser.parse_args()
    main(tuple(args.candidat) if args.candidat else CANDIDATS)
