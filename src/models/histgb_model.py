"""Challenger HistGradientBoosting a 15 minutes — comparaison de modeles (etape 12).

    Utilise par src/models/run_comparaison_modeles.py

CE MODULE NE DECIDE RIEN. Il fournit un second challenger a dispositif egal
contre le LightGBM Poisson de reference : memes 47 variables, memes fenetres,
meme perimetre, meme graine.

POURQUOI L'OBJECTIF ``poisson``
-------------------------------
``HistGradientBoostingRegressor`` expose ``loss="poisson"`` : deviance de
Poisson, lien logarithmique, prediction sur l'echelle naturelle — la meme perte
que la reference. C'est ce qui rend l'ecart mesure attribuable a
l'implementation et non a la loi.

LE PIEGE DE L'ARRET ANTICIPE — ET POURQUOI IL EST DESACTIVE ICI
----------------------------------------------------------------
C'est la difference la plus importante de ce module, et elle est structurelle.

L'arret anticipe natif de scikit-learn (``early_stopping=True``) decoupe lui-meme
une fraction ``validation_fraction`` du jeu d'entrainement, **par tirage
aleatoire**. Sur des donnees temporelles, ce tirage prend des lignes
**disseminees dans tout l'historique**, y compris les plus recentes, et juge la
convergence sur des creneaux entoures de leurs voisins immediats. Ce n'est pas
la question posee : le protocole du projet evalue une prevision a t+1 sur une
fenetre **posterieure** a tout l'entrainement.

Utiliser cet arret aurait fabrique une comparaison artificielle — le modele se
serait arrete sur un critere plus facile que celui de ses deux concurrents.

Deux voies etaient possibles :

1. **Passer la fenetre de validation reelle** — impossible : l'API de
   ``HistGradientBoostingRegressor`` n'accepte aucun ``eval_set`` externe,
   contrairement a LightGBM et CatBoost.
2. **Fixer ``max_iter`` a l'avance, sans arret anticipe** — la voie retenue.

Le nombre d'iterations est donc **fixe**, et il est fixe a la **moyenne des
iterations que LightGBM retient sur les 11 fenetres**, arrondie. Ce choix a
trois proprietes qui le rendent defendable :

* il ne consomme **aucune** information de validation propre a HistGB ;
* il ne regarde **jamais** le test — il est calcule sur les seules fenetres de
  developpement, dans la meme execution ;
* il place les deux modeles a budget d'arbres comparable, ce qui est le sens de
  la contrainte « rester comparable en complexite ».

**Ce que cela avantage et desavantage, honnetement.** LightGBM et CatBoost
choisissent leur nombre d'iterations *par fenetre*, en consommant leur
validation ; HistGB recoit un budget unique, ni choisi ni optimise pour lui.
C'est un leger desavantage pour HistGB sur les fenetres ou l'optimum s'ecarte de
la moyenne — les ``best_iteration`` de LightGBM s'etalent de 411 a 1828 selon
l'etape 10. En sens inverse, les deux autres tirent un avantage optimiste de
cette consommation de la validation. Aucun arbitrage n'annule les deux effets ;
celui-ci est ecrit dans le rapport plutot que passe sous silence.

VALEURS MANQUANTES ET CATEGORIELLES
------------------------------------
``HistGradientBoostingRegressor`` gere nativement les ``NaN`` : ils sont
conserves, jamais remplis par zero (D-007).

Les deux categorielles ``produit`` et ``regime_tarifaire`` sont declarees via
``categorical_features``, qui partitionne les modalites directement — le meme
mecanisme que LightGBM, et **sans** encodage par la cible. Sur ce point HistGB
est methodologiquement plus proche de la reference que CatBoost.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.models import lightgbm_model as lgbm

logger = logging.getLogger(__name__)

# Hyperparametres du challenger, transposes des valeurs figees de LightGBM quand
# la correspondance a un sens. Aucune recherche n'est lancee.
#
#   learning_rate 0.05     identique a LightGBM.
#   max_leaf_nodes 63      identique aux `num_leaves: 63` de LightGBM ; les deux
#                          bibliotheques construisent des arbres asymetriques
#                          par croissance en meilleur-noeud, la correspondance
#                          est donc directe (contrairement a CatBoost).
#   min_samples_leaf 200   identique a `min_data_in_leaf: 200`.
#   l2_regularization 1.0  identique a `lambda_l2: 1.0`.
#   max_bins 255           defaut, identique au defaut de LightGBM.
#   max_depth None         non contraint, comme LightGBM : c'est `max_leaf_nodes`
#                          qui limite la taille de l'arbre.
#
# `feature_fraction: 0.8` et `bagging_fraction: 0.8` n'ont PAS d'equivalent :
# HistGB n'expose ni echantillonnage de colonnes par arbre comparable
# (`max_features` agit differemment) ni sous-echantillonnage de lignes. Les
# defauts sont conserves et l'ecart est documente au rapport plutot que force.
PARAMETRES_HISTGB = {
    "loss": "poisson",
    "learning_rate": 0.05,
    "max_leaf_nodes": 63,
    "min_samples_leaf": 200,
    "l2_regularization": 1.0,
    "max_bins": 255,
    "max_depth": None,
    # Voir la docstring du module : l'arret natif decouperait une validation
    # ALEATOIRE dans l'historique, ce qui n'est pas le protocole du projet.
    "early_stopping": False,
}


def parametres_histgb(
    config: dict, max_iter: int, hyperparametres: dict | None = None,
) -> dict:
    """Hyperparametres transmis a HistGradientBoostingRegressor.

    Parameters
    ----------
    max_iter : int
        Nombre d'iterations, **fixe a l'avance**. Il n'est jamais choisi sur le
        test : l'appelant le calcule sur les fenetres de developpement.
    """
    bloc = dict(PARAMETRES_HISTGB)
    bloc["random_state"] = int(config["modele_lgbm"]["seed"])
    bloc["max_iter"] = int(max_iter)
    if hyperparametres:
        bloc.update(hyperparametres)
    return bloc


def _matrice(df: pd.DataFrame, colonnes: list[str], categorielles: list[str]) -> pd.DataFrame:
    """Matrice des variables au format attendu par scikit-learn.

    Part de :func:`lgbm._matrice` — **la meme fonction que la reference**, donc
    les memes colonnes dans le meme ordre.

    Les categorielles sont laissees en ``dtype`` ``category`` : c'est ce que
    ``categorical_features="from_dtype"`` attend, et l'ensemble des modalites a
    ete fige une seule fois sur le developpement entier par
    :func:`lgbm.preparer_categorielles`. Les retyper ici, tranche par tranche,
    produirait des codes differents entre entrainement et validation.
    """
    matrice = lgbm._matrice(df, colonnes)
    manquantes = [c for c in categorielles if not isinstance(
        matrice[c].dtype, pd.CategoricalDtype)]
    if manquantes:
        raise TypeError(
            f"Colonnes categorielles non typees `category` : {manquantes}. "
            "Appeler lgbm.preparer_categorielles sur le jeu ENTIER avant tout "
            "decoupage, sinon les codes divergent entre entrainement et validation."
        )
    return matrice


def entrainer(
    entrainement: pd.DataFrame,
    validation: pd.DataFrame,
    config: dict,
    maille: str,
    max_iter: int,
    colonne_cible: str = "nb_transactions",
    filtrer_validation: bool = True,
) -> tuple:
    """Entraine HistGB sur une fenetre, a nombre d'iterations FIXE.

    ``validation`` n'est **pas** utilisee pour l'apprentissage : elle n'est
    presente que pour que la signature reste homogene avec les deux autres
    modules et pour journaliser sa taille. C'est la consequence directe de
    l'absence d'``eval_set`` dans l'API de scikit-learn.
    """
    from sklearn.ensemble import HistGradientBoostingRegressor

    colonnes = lgbm.colonnes_explicatives(entrainement, config)
    categorielles = lgbm.colonnes_categorielles(entrainement, config)
    parametres = parametres_histgb(config, max_iter)

    train = lgbm.filtrer_perimetre_entrainement(entrainement, config, maille)
    train = train[train[colonne_cible].notna()]

    valid = (
        lgbm.filtrer_perimetre_entrainement(validation, config, maille)
        if filtrer_validation else validation
    )
    valid = valid[valid[colonne_cible].notna()]

    modele = HistGradientBoostingRegressor(
        categorical_features=categorielles, **parametres,
    )
    modele.fit(
        _matrice(train, colonnes, categorielles),
        train[colonne_cible].astype("float64"),
    )

    rapport = {
        "maille": maille,
        "lignes_entrainement": len(train),
        "lignes_validation": len(valid),
        "produits_entrainement": int(train["produit"].nunique()),
        "n_variables": len(colonnes),
        "iterations_retenues": int(modele.n_iter_),
        "iterations_maximum": int(max_iter),
        "validation_filtree": filtrer_validation,
        # Aucun arret anticipe : le budget est fixe, il est toujours consomme.
        "arret_anticipe": False,
    }
    logger.info(
        "HistGB %s entraine : %d lignes, %d variables, %d iterations (budget fixe)",
        maille, rapport["lignes_entrainement"], rapport["n_variables"],
        rapport["iterations_retenues"],
    )
    return modele, rapport


def predire(modele, df: pd.DataFrame, config: dict) -> np.ndarray:
    """Prevision de HistGB sur un jeu.

    Calculee sur **toutes** les lignes, y compris a cible inconnue — c'est le
    module de metriques qui les exclut, exactement comme pour la reference.
    """
    colonnes = lgbm.colonnes_explicatives(df, config)
    categorielles = lgbm.colonnes_categorielles(df, config)
    return np.asarray(
        modele.predict(_matrice(df, colonnes, categorielles)), dtype="float64",
    )
