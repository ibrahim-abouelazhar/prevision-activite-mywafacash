"""Challenger CatBoost a 15 minutes — comparaison de modeles (etape 12).

    Utilise par src/models/run_comparaison_modeles.py

CE MODULE NE DECIDE RIEN. Il fournit un challenger a dispositif egal contre le
LightGBM Poisson de reference : memes 47 variables, memes fenetres, meme
perimetre, meme graine. Le module de reference ``lightgbm_model`` n'est ni
modifie ni reentraine autrement qu'a sa configuration figee.

POURQUOI L'OBJECTIF ``Poisson``
-------------------------------
La cible est un **comptage** de transactions par creneau de 15 minutes, a forte
masse en zero. CatBoost expose une perte ``Poisson`` de meme forme que celle de
LightGBM : deviance de Poisson, lien logarithmique, prediction sur l'echelle
naturelle. C'est le seul choix qui rende l'ecart mesure attribuable a
l'**implementation** plutot qu'a la loi — prendre ``RMSE`` ferait varier la loi
et l'implementation ensemble, et le chiffre ne voudrait plus rien dire.

Tweedie est disponible chez CatBoost, mais il n'est **pas** utilise ici : la
reference du projet est Poisson (Tweedie 1.3 a ete evalue a l'etape 10 et non
retenu pour cause de biais negatif accru). Comparer un CatBoost Tweedie a un
LightGBM Poisson melangerait les deux effets.

LA DIFFERENCE METHODOLOGIQUE, ECRITE ET NON CACHEE
---------------------------------------------------
``produit`` et ``regime_tarifaire`` sont des categorielles **natives** dans le
pipeline. Les deux bibliotheques les exploitent, mais **pas par le meme
mecanisme** :

+--------------+-------------------------------------------------------------+
| LightGBM     | Partitionnement direct des modalites : a chaque noeud, il    |
|              | trie les categories par gradient et cherche la meilleure     |
|              | bipartition de l'ensemble des modalites.                     |
+--------------+-------------------------------------------------------------+
| CatBoost     | **Statistiques de cible ordonnees** (*ordered target         |
|              | statistics*) : chaque modalite est remplacee par une         |
|              | moyenne de cible calculee sur une permutation aleatoire, en  |
|              | n'utilisant que les lignes **precedentes** de la permutation.|
+--------------+-------------------------------------------------------------+

Ce n'est pas un detail cosmetique. L'encodage de CatBoost **utilise la cible**,
la ou celui de LightGBM ne l'utilise pas. Le schema ordonne est precisement
concu pour eviter la fuite que produirait un encodage cible naif, et il ne
regarde jamais la validation — mais il reste une difference de nature entre les
deux modeles, et non un simple ecart d'hyperparametres.

**Consequence pour la lecture du verdict** : si CatBoost gagne, une partie du
gain peut venir de cet encodage et non de la qualite intrinseque du booster. Le
rapport le signale explicitement. Aucune des 47 variables n'est ajoutee,
retiree ni transformee pour autant — la liste et son ordre sont ceux de
``lgbm.colonnes_explicatives``.

VALEURS MANQUANTES
------------------
Les 47 variables comportent des ``NA`` de **variable** (montee en charge des
decalages, variables calendaires a fenetre restreinte). Ils sont **conserves**,
jamais remplis par zero (D-007) : CatBoost les traite nativement sur les
colonnes numeriques via ``nan_mode="Min"``.

Les deux categorielles sont verifiees **sans aucun NA** avant l'entrainement :
CatBoost refuse un ``NaN`` dans une colonne declaree categorielle, et une
conversion silencieuse en chaine ``"nan"`` creerait une modalite fantome.

ARRET ANTICIPE
--------------
Meme dispositif que LightGBM : arret sur la fenetre de validation **de la
fenetre en cours**, meme plafond d'iterations, meme patience, et la metrique
d'arret est imposee au MAE **sur l'echelle des comptages** — l'equivalent du
``metric: l1`` de la decision D-064. Sans cela, chaque bibliotheque s'arreterait
sur sa propre metrique par defaut et la comparaison mesurerait la regle d'arret
autant que le modele.

Le nombre d'iterations retenu est enregistre pour chaque fenetre.

LE PIEGE DU ``eval_metric="MAE"`` SOUS PERTE POISSON — DEFAUT CORRIGE
----------------------------------------------------------------------
**Ne pas remplacer :class:`MaeComptages` par le ``"MAE"`` natif de CatBoost.**

Sous ``loss_function="Poisson"``, CatBoost travaille en interne sur le
**predicteur lineaire** log(mu), et sa metrique ``MAE`` integree est evaluee sur
cette echelle brute — elle mesure ``|log(mu) - y|``, et non ``|mu - y|``.

Ce n'est pas une subtilite theorique : mesure sur la fenetre 1, la quantite
``|log(mu) - y|`` **augmente** de 7,24 a 7,82 pendant que la deviance de Poisson,
elle, s'ameliore continument de 0,67 a -21,47 et que le vrai MAE des comptages
descend a **1,85**. L'arret anticipe se declenchait donc a la **46e iteration**
sur un signal denue de sens, la ou LightGBM en retient plusieurs centaines.

Le modele publie aurait ete un CatBoost tronque a 46 arbres, predisant une
quasi-constante, et il aurait perdu la comparaison **par un defaut de dispositif
et non par ses qualites propres**. Rien ne l'aurait signale : aucune erreur
n'est levee, et la courbe d'arret paraissait parfaitement normale.

:class:`MaeComptages` retablit la mesure sur l'echelle des comptages, en
exponentiant le predicteur avant de calculer l'ecart absolu. C'est le meme
chiffre que celui de ``metrics.mae``, donc la meme regle d'arret que LightGBM.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.models import lightgbm_model as lgbm

logger = logging.getLogger(__name__)

# Hyperparametres du challenger. Volontairement CONSERVATEURS et transposes des
# valeurs figees de LightGBM quand la correspondance a un sens, pour que la
# comparaison ne se reduise pas a « un modele regle contre un modele non regle ».
#
# Aucune recherche hyperparametrique n'est lancee : ce n'est pas l'objet de
# l'experience, et l'etape 7 a deja montre que le reglage fin n'apporte que
# +0,06 % sur ce jeu (D-061).
#
#   learning_rate 0.05      identique a LightGBM.
#   depth 6                 CatBoost construit des arbres SYMETRIQUES (oblivious) :
#                           2^6 = 64 feuilles, l'equivalent le plus proche des
#                           `num_leaves: 63` de LightGBM. La symetrie reste une
#                           difference structurelle, elle est notee au rapport.
#   min_data_in_leaf 200    identique a LightGBM — le parametre le plus critique
#                           sur ces donnees, avec cette masse de zeros.
#   rsm 0.8                 equivalent de `feature_fraction: 0.8`.
#   l2_leaf_reg 1.0         equivalent de `lambda_l2: 1.0`.
#
# `bagging_fraction: 0.8` n'a PAS d'equivalent transpose : sous la perte Poisson,
# CatBoost impose le bootstrap bayesien et refuse `subsample`. Le defaut est
# conserve, et l'ecart est documente dans le rapport plutot que force.
PARAMETRES_CATBOOST = {
    "loss_function": "Poisson",
    # PAS le "MAE" natif : sous perte Poisson il est evalue sur log(mu) et non
    # sur mu. Voir la docstring du module — il tronquait le modele a 46 arbres.
    "eval_metric": None,  # remplace par MaeComptages() dans parametres_catboost
    "learning_rate": 0.05,
    "depth": 6,
    "min_data_in_leaf": 200,
    "rsm": 0.8,
    "l2_leaf_reg": 1.0,
    "nan_mode": "Min",
    "allow_writing_files": False,
    "verbose": False,
}


class MaeComptages:
    """MAE evalue sur l'echelle des COMPTAGES, et non sur log(mu).

    Metrique d'arret anticipe de CatBoost sous perte Poisson. CatBoost passe a
    ``evaluate`` le **predicteur lineaire** log(mu) ; il faut donc l'exponentier
    avant de comparer a la cible, sans quoi la quantite mesuree est
    ``|log(mu) - y|`` — voir la docstring du module et le defaut qu'elle decrit.

    Le contrat attendu par CatBoost pour une metrique personnalisee est fige :
    ``is_max_optimal``, ``evaluate`` renvoyant ``(somme_ponderee, somme_poids)``,
    et ``get_final_error`` faisant la division. Les respecter a la lettre evite
    une moyenne calculee deux fois.

    .. warning::

       **Aucun ``dtype`` en chaine dans ce corps.** CatBoost fait compiler cette
       methode par ``numba``, dont la surcharge de ``np.asarray`` n'accepte pas
       un ``dtype`` litteral : ``np.asarray(x, dtype="float64")`` echoue a la
       compilation sur ``AttributeError: 'UnicodeType' object has no attribute
       'dtype'``, et l'entrainement s'interrompt au premier appel de la
       metrique. Utiliser ``np.float64`` (le type, pas son nom) ou laisser
       numpy inferer.
    """

    def is_max_optimal(self) -> bool:
        """Le MAE se MINIMISE : l'arret anticipe doit chercher le plus petit."""
        return False

    def evaluate(self, approxes, target, weight):
        """Somme ponderee des ecarts absolus sur l'echelle des comptages.

        ``approxes`` est une liste a une seule dimension pour une regression.
        """
        approx = np.asarray(approxes[0], dtype=np.float64)
        cible = np.asarray(target, dtype=np.float64)
        # exp() du predicteur lineaire : c'est le lien de la perte de Poisson,
        # et ce que `predict` renvoie par defaut.
        ecarts = np.abs(np.exp(approx) - cible)
        if weight is None:
            return float(ecarts.sum()), float(len(ecarts))
        poids = np.asarray(weight, dtype=np.float64)
        return float((ecarts * poids).sum()), float(poids.sum())

    def get_final_error(self, error, weight) -> float:
        return float(error / weight) if weight else 0.0


def parametres_catboost(config: dict, hyperparametres: dict | None = None) -> dict:
    """Hyperparametres transmis a CatBoost.

    La graine et les bornes d'iteration sont lues dans ``modele_lgbm`` pour
    qu'elles restent **identiques** a celles de la reference : ce sont des
    parametres de dispositif, pas des reglages propres au challenger.
    """
    bloc = dict(PARAMETRES_CATBOOST)
    bloc["random_seed"] = int(config["modele_lgbm"]["seed"])
    bloc["iterations"] = int(config["modele_lgbm"]["num_boost_round"])
    # Instanciee ici et non dans la constante : un objet mutable partage entre
    # tous les entrainements serait un piege inutile.
    bloc["eval_metric"] = MaeComptages()
    if hyperparametres:
        bloc.update(hyperparametres)
    return bloc


def _verifier_categorielles_sans_na(df: pd.DataFrame, categorielles: list[str]) -> None:
    """CatBoost refuse un ``NaN`` dans une colonne categorielle.

    Le controle est explicite plutot que laisse a la bibliotheque : convertir en
    chaine creerait une modalite ``"nan"`` qui serait apprise comme une categorie
    a part entiere, silencieusement.
    """
    fautives = {c: int(df[c].isna().sum()) for c in categorielles if df[c].isna().any()}
    if fautives:
        raise ValueError(
            f"Valeurs manquantes dans des colonnes categorielles : {fautives}. "
            "CatBoost les refuse, et les convertir en chaine fabriquerait une "
            "modalite fantome."
        )


def _matrice(df: pd.DataFrame, colonnes: list[str], categorielles: list[str]) -> pd.DataFrame:
    """Matrice des variables au format attendu par CatBoost.

    Part de :func:`lgbm._matrice` — **la meme fonction que la reference**, donc
    les memes colonnes dans le meme ordre et la meme conversion des nullables.
    Seules les categorielles sont ensuite retypees en chaine : CatBoost attend
    des modalites en ``str`` ou en entier, pas un ``dtype`` ``category`` de
    pandas.
    """
    matrice = lgbm._matrice(df, colonnes)
    _verifier_categorielles_sans_na(matrice, categorielles)
    for colonne in categorielles:
        matrice[colonne] = matrice[colonne].astype(str)
    return matrice


def entrainer(
    entrainement: pd.DataFrame,
    validation: pd.DataFrame,
    config: dict,
    maille: str,
    colonne_cible: str = "nb_transactions",
    filtrer_validation: bool = True,
) -> tuple:
    """Entraine CatBoost sur une fenetre, avec arret anticipe sur sa validation.

    La preparation des donnees — perimetre, exclusion des cibles inconnues,
    filtrage de la validation — reutilise **exactement** les fonctions de
    ``lightgbm_model``. Dupliquer cette logique serait le moyen le plus sur de
    faire diverger les deux dispositifs sans que rien ne le signale.
    """
    from catboost import CatBoostRegressor, Pool

    colonnes = lgbm.colonnes_explicatives(entrainement, config)
    categorielles = lgbm.colonnes_categorielles(entrainement, config)
    parametres = parametres_catboost(config)

    train = lgbm.filtrer_perimetre_entrainement(entrainement, config, maille)
    train = train[train[colonne_cible].notna()]

    valid = (
        lgbm.filtrer_perimetre_entrainement(validation, config, maille)
        if filtrer_validation else validation
    )
    valid = valid[valid[colonne_cible].notna()]

    jeu_train = Pool(
        _matrice(train, colonnes, categorielles),
        label=train[colonne_cible].astype("float64"),
        cat_features=categorielles,
    )
    jeu_valid = Pool(
        _matrice(valid, colonnes, categorielles),
        label=valid[colonne_cible].astype("float64"),
        cat_features=categorielles,
    )

    modele = CatBoostRegressor(**parametres)
    modele.fit(
        jeu_train,
        eval_set=jeu_valid,
        early_stopping_rounds=int(config["modele_lgbm"]["early_stopping_rounds"]),
        use_best_model=True,
        verbose=False,
    )

    plafond = int(config["modele_lgbm"]["num_boost_round"])
    # `best_iteration_` est un index a partir de 0 ; le nombre d'arbres retenus
    # vaut donc index + 1. La confusion des deux fausserait la comparaison des
    # nombres d'iterations entre bibliotheques.
    retenues = (
        int(modele.best_iteration_) + 1
        if modele.best_iteration_ is not None else int(modele.tree_count_)
    )
    rapport = {
        "maille": maille,
        "lignes_entrainement": len(train),
        "lignes_validation": len(valid),
        "produits_entrainement": int(train["produit"].nunique()),
        "n_variables": len(colonnes),
        "iterations_retenues": retenues,
        "iterations_maximum": plafond,
        "validation_filtree": filtrer_validation,
        "arret_anticipe": bool(retenues < plafond),
    }
    logger.info(
        "CatBoost %s entraine : %d lignes, %d variables, %d iterations retenues",
        maille, rapport["lignes_entrainement"], rapport["n_variables"], retenues,
    )
    return modele, rapport


def predire(modele, df: pd.DataFrame, config: dict) -> np.ndarray:
    """Prevision de CatBoost sur un jeu, au meilleur nombre d'iterations.

    ``use_best_model=True`` a deja tronque le modele : ``predict`` utilise donc
    l'arbre optimal sans qu'il faille le repreciser.

    La prevision est calculee sur **toutes** les lignes, y compris a cible
    inconnue — c'est le module de metriques qui les exclut, exactement comme pour
    la reference.
    """
    colonnes = lgbm.colonnes_explicatives(df, config)
    categorielles = lgbm.colonnes_categorielles(df, config)
    return np.asarray(
        modele.predict(_matrice(df, colonnes, categorielles)), dtype="float64",
    )
