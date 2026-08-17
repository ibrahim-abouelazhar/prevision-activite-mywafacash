"""Modèle XGBoost (gradient boosting) sur les features tabulaires.

Rôle (cahier des charges, section 5) : pendant XGBoost du modèle LightGBM
(objectif de comptage Poisson, tuning Optuna, graines fixées), pour
comparaison des deux implémentations de gradient boosting sur les mêmes
features et le même split temporel.
"""

from __future__ import annotations

import logging
import numpy as np
import pandas as pd
import xgboost as xgb

from src.models import lightgbm_model as lgbm

logger = logging.getLogger(__name__)

# Paramètres qui ne sont pas passés directement à xgb.train() dans 'params'
_CLES_HORS_XGB = (
    "num_boost_round",
    "early_stopping_rounds",
    "perimetre_entrainement",
    "colonnes_exclues",
    "colonnes_categorielles",
    "produits_batch",
    "iterations_minimum_convergence",
    "prefixes_exclus",
    "objective", # Sera géré manuellement pour la traduction
    "metric",    # Idem
    "learning_rate",
    "num_leaves",
    "min_data_in_leaf",
    "feature_fraction",
    "bagging_fraction",
    "bagging_freq",
    "lambda_l2",
    "seed",
    "verbosity"
)

def parametres_xgb(
    config: dict, maille: str = None, hyperparametres: dict | None = None,
) -> dict:
    """Hyperparamètres traduits de LightGBM vers XGBoost pour comparaison.
    
    Cette fonction prend les hyperparamètres LightGBM figés et tente de
    les mapper de la manière la plus équitable possible vers XGBoost pour
    fournir une "baseline" XGBoost solide, sans lancer de grosse optimisation.
    """
    bloc = dict(config["modele_lgbm"])
    if hyperparametres:
        bloc.update(hyperparametres)
        
    xgb_params = {
        "objective": "count:poisson",
        "eval_metric": "mae",
        "learning_rate": bloc.get("learning_rate", 0.05),
        "max_depth": int(np.log2(bloc.get("num_leaves", 63))), # Approximation num_leaves -> max_depth
        "min_child_weight": bloc.get("min_data_in_leaf", 200),
        "colsample_bytree": bloc.get("feature_fraction", 0.8),
        "subsample": bloc.get("bagging_fraction", 0.8),
        "reg_lambda": bloc.get("lambda_l2", 1.0),
        "seed": bloc.get("seed", 42),
        "verbosity": 0,
        "tree_method": "hist", # Utiliser l'histogramme pour la performance
        "enable_categorical": True # Active le support catégoriel expérimental
    }
    
    return xgb_params

def entrainer(
    entrainement: pd.DataFrame,
    validation: pd.DataFrame,
    config: dict,
    maille: str,
    colonne_cible: str = "nb_transactions",
    filtrer_validation: bool = True,
) -> tuple:
    """Entraîne un modèle XGBoost sur un pli, avec arrêt anticipé sur sa validation.
    
    Copie quasi-identique de la logique de lgbm.entrainer pour garantir
    les mêmes périmètres et exclusions.
    """
    colonnes = lgbm.colonnes_explicatives(entrainement, config)
    categorielles = lgbm.colonnes_categorielles(entrainement, config)
    parametres = parametres_xgb(config, maille)

    train = lgbm.filtrer_perimetre_entrainement(entrainement, config, maille)
    train = train[train[colonne_cible].notna()]

    valid = (
        lgbm.filtrer_perimetre_entrainement(validation, config, maille)
        if filtrer_validation else validation
    )
    valid = valid[valid[colonne_cible].notna()]

    # S'assurer que les catégorielles sont de type 'category'
    train = lgbm.preparer_categorielles(train, config)
    valid = lgbm.preparer_categorielles(valid, config)

    jeu_train = xgb.DMatrix(
        lgbm._matrice(train, colonnes),
        label=train[colonne_cible].astype("float64"),
        enable_categorical=True
    )
    jeu_valid = xgb.DMatrix(
        lgbm._matrice(valid, colonnes),
        label=valid[colonne_cible].astype("float64"),
        enable_categorical=True
    )

    evals_result: dict = {}
    
    num_boost_round = int(config["modele_lgbm"]["num_boost_round"])
    early_stopping_rounds = int(config["modele_lgbm"]["early_stopping_rounds"])

    modele = xgb.train(
        parametres,
        jeu_train,
        num_boost_round=num_boost_round,
        evals=[(jeu_train, "train"), (jeu_valid, "validation")],
        early_stopping_rounds=early_stopping_rounds,
        evals_result=evals_result,
        verbose_eval=False,
    )

    iterations_retenues = modele.best_iteration + 1 if hasattr(modele, 'best_iteration') else num_boost_round
    
    rapport = {
        "maille": maille,
        "lignes_entrainement": len(train),
        "lignes_validation": len(valid),
        "produits_entrainement": int(train["produit"].nunique()),
        "n_variables": len(colonnes),
        "iterations_retenues": iterations_retenues,
        "iterations_maximum": num_boost_round,
        "validation_filtree": filtrer_validation,
        "arret_anticipe": bool(
            hasattr(modele, 'best_iteration') 
            and modele.best_iteration < (num_boost_round - 1)
        ),
    }
    logger.info(
        "Modele XGBoost %s entraine : %d lignes, %d variables, %d iterations retenues",
        maille, rapport["lignes_entrainement"], rapport["n_variables"],
        rapport["iterations_retenues"],
    )
    return modele, rapport

def predire(modele, df: pd.DataFrame, config: dict) -> np.ndarray:
    """Prevision du modèle XGBoost."""
    colonnes = lgbm.colonnes_explicatives(df, config)
    df_cat = lgbm.preparer_categorielles(df, config)
    dmat = xgb.DMatrix(lgbm._matrice(df_cat, colonnes), enable_categorical=True)
    
    iteration_range = (0, modele.best_iteration + 1) if hasattr(modele, 'best_iteration') else (0, 0)
    return modele.predict(dmat, iteration_range=iteration_range)
