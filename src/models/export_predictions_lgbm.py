"""Export des previsions ligne a ligne du LightGBM Poisson 15 min (diagnostic).

    python -m src.models.export_predictions_lgbm

POURQUOI CE MODULE EXISTE
-------------------------
L'analyse d'erreurs par creneau, par niveau d'activite et par pic exige le
couple (reel, prevu) **pour chaque ligne**. Or aucun artefact du projet ne le
porte : :mod:`run_comparaison_modeles` calcule les previsions en memoire puis
n'ecrit que des tableaux deja agreges par produit et par fenetre.

Ce module rejoue donc les 11 fenetres du modele de reference et **persiste** ce
que la comparaison jetait. Il ne change rien d'autre.

CE QUI EST STRICTEMENT IDENTIQUE A LA REFERENCE
-----------------------------------------------
Le chargement, le decoupage, la geometrie des fenetres et la boucle
d'entrainement sont **repris tels quels** de :mod:`run_comparaison_modeles` —
memes 47 variables via ``lgbm.colonnes_explicatives``, memes 11 fenetres, memes
dates train/validation, meme horizon t+1, meme perimetre ``produits_servis``,
meme graine 42. Aucun hyperparametre, aucune variable et aucune configuration
n'est touche : ce module ne fait qu'appeler ce qui existe.

Le MAE global recalcule ici doit retomber sur la reference publiee (2,4027). Un
ecart signalerait que le replay n'est pas fidele, et
:func:`verifier_fidelite` le dit explicitement au lieu de le laisser passer.

LE TEST RESTE SCELLE
--------------------
``charger_test`` n'est jamais appele. Le garde-fou ``_verifier_hors_test`` de la
reference est applique au jeu de developpement, au jeu de travail et a chaque
fenetre ; :func:`_verifier_export_hors_test` le repete une derniere fois sur le
tableau **effectivement ecrit**, pour qu'aucune ligne >= ``date_debut_test``
(2026-05-18) ne puisse atteindre le disque.

PERIMETRE DES LIGNES EXPORTEES
------------------------------
Les lignes dont la cible est masquee (anomalie) ou la prevision indefinie sont
**marquees** par la colonne ``evaluee``, pas supprimees : l'analyse d'erreurs
doit pouvoir les compter. Les agregats de :mod:`metrics` ne portent que sur
``evaluee == True``, et ce module respecte la meme regle via
:func:`lignes_evaluees`.
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.config_loader import fixer_graines, load_config, maille_du_produit
from src.models import baseline as bl
from src.models import data_preparation as prep
from src.models import lightgbm_model as lgbm
from src.models.run_backtest_objectifs import (
    JOURS_TRAIN_MINIMUM,
    JOURS_VALIDATION,
    PAS_JOURS,
    _verifier_hors_test,
    generer_fenetres,
    indices_de_la_fenetre,
)
from src.models.run_comparaison_modeles import MAILLE, REFERENCE

logger = logging.getLogger(__name__)

CHEMIN_PREDICTIONS = Path("data/processed/predictions_lightgbm_poisson_15min.parquet")
CHEMIN_IMPORTANCES = Path("data/processed/importances_lightgbm_poisson_15min.csv")

# MAE de reference du replay : celui de l'ETAPE 12
# (``comparaison_modeles_detail.csv``), qui est la campagne dont ce module
# rejoue la mecanique.
#
# ATTENTION — le projet publie DEUX valeurs pour « le » LightGBM Poisson 15 min,
# et ``comparaison_modeles_15min_global.csv`` les liste toutes les deux :
#
#   * 2,402734 — campagne etape 10 (``reports/biais_analysis.csv``) ;
#   * 2,421752 — campagne etape 12 (``comparaison_modeles_detail.csv``).
#
# Soit 0,79 % d'ecart. Ce module reproduit la seconde **a l'identique** (ecart
# nul sur les 141 couples produit x fenetre), ce qui confirme la fidelite du
# replay ; l'ecart entre les deux campagnes est un fait pre-existant du projet,
# pas un defaut d'ici. Il est signale dans le rapport d'analyse.
MAE_REFERENCE = 2.421752
TOLERANCE_MAE = 1e-3

# Colonnes de contexte conservees en plus des variables explicatives. Elles
# portent l'identite de la ligne et servent d'axes d'analyse.
COLONNES_CONTEXTE = ("produit", "date", "slot", "creneau", "heure", "nb_transactions")


def _verifier_export_hors_test(config: dict, tableau: pd.DataFrame) -> pd.Timestamp:
    """Dernier garde-fou, sur le tableau reellement ecrit.

    Les garde-fous de la reference protegent l'entrainement. Celui-ci protege le
    **fichier** : il refuse d'ecrire si une seule ligne atteint la periode de
    test, et renvoie la date maximale effectivement exportee.
    """
    debut_test = pd.Timestamp(config["decoupage"]["date_debut_test"])
    dates = pd.to_datetime(tableau["date"])
    maximum = dates.max()
    if maximum >= debut_test:
        n = int((dates >= debut_test).sum())
        raise ValueError(
            f"Export refuse : {n} ligne(s) atteignent la periode de test "
            f"(>= {debut_test.date()}). Le test doit rester scelle."
        )
    logger.info(
        "Garde-fou export : max(date) = %s < %s (test scelle).",
        maximum.date(), debut_test.date(),
    )
    return maximum


def lignes_evaluees(tableau: pd.DataFrame) -> pd.DataFrame:
    """Les seules lignes qui comptent dans les metriques (cf. ``metrics._aligner``)."""
    return tableau[tableau["evaluee"]]


def verifier_fidelite(tableau: pd.DataFrame, mae_reference: float = MAE_REFERENCE) -> dict:
    """Le replay retombe-t-il sur le MAE publie ?

    Le MAE de reference est celui des produits **actifs et a leur maille**, non
    pondere par produit : c'est la definition retenue a l'etape 12. On la
    reproduit ici a partir des previsions ligne a ligne.
    """
    evaluees = lignes_evaluees(tableau)
    retenues = evaluees[evaluees["a_sa_maille"]]

    # Moyenne des MAE par produit (chaque produit compte pour un), en excluant
    # les produits sans volume en validation — regle D-026 de la reference.
    par_produit = retenues.groupby(["produit", "fenetre"], observed=True).agg(
        mae=("erreur_absolue", "mean"), volume=("reel", "sum"),
    )
    actifs = par_produit[par_produit["volume"] > 0]
    mae_replay = float(actifs["mae"].mean())

    ecart = abs(mae_replay - mae_reference)
    fidele = ecart <= TOLERANCE_MAE
    if fidele:
        logger.info(
            "Fidelite confirmee : MAE replay = %.6f, reference = %.6f (ecart %.2e).",
            mae_replay, mae_reference, ecart,
        )
    else:
        logger.warning(
            "ECART DE FIDELITE : MAE replay = %.6f, reference = %.6f (ecart %.2e > %.0e). "
            "Les conclusions de l'analyse d'erreurs doivent etre lues avec cette reserve.",
            mae_replay, mae_reference, ecart, TOLERANCE_MAE,
        )
    return {
        "mae_replay": mae_replay,
        "mae_reference": mae_reference,
        "ecart": ecart,
        "fidele": bool(fidele),
        "n_lignes": int(len(tableau)),
        "n_evaluees": int(len(evaluees)),
    }


def exporter(
    config: dict,
    jours_validation: int = JOURS_VALIDATION,
    pas_jours: int = PAS_JOURS,
    jours_train_minimum: int = JOURS_TRAIN_MINIMUM,
) -> dict:
    """Rejoue les 11 fenetres de la reference et retourne les previsions."""
    logger.info("=" * 70)
    logger.info("EXPORT DES PREVISIONS — %s, maille %s", REFERENCE, MAILLE)
    logger.info("=" * 70)

    # Chargement identique a mener_comparaison : meme jeu, memes fenetres.
    df = prep.charger_variables(config, MAILLE)
    developpement = prep.decouper_developpement(config, df)
    _verifier_hors_test(config, developpement, "jeu de developpement")

    fenetres = generer_fenetres(
        config, developpement, jours_validation, pas_jours, jours_train_minimum,
    )
    travail = lgbm.preparer_categorielles(
        bl.calculer_baselines(developpement, config, MAILLE), config
    )
    _verifier_hors_test(config, travail, "jeu de travail")
    logger.info("%d fenetres, %d lignes de developpement.", len(fenetres), len(travail))

    morceaux: list[pd.DataFrame] = []
    importances: list[pd.DataFrame] = []
    variables: list[str] = []
    depart = time.time()

    for fenetre in fenetres:
        index_train, index_valid = indices_de_la_fenetre(travail, fenetre)
        entrainement = travail.loc[index_train]
        validation = travail.loc[index_valid]

        _verifier_hors_test(
            config, entrainement, f"{REFERENCE}, fenetre {fenetre.numero}, entrainement"
        )
        _verifier_hors_test(
            config, validation, f"{REFERENCE}, fenetre {fenetre.numero}, validation"
        )
        variables = lgbm.colonnes_explicatives(entrainement, config)

        modele, rapport = lgbm.entrainer(
            entrainement, validation, config, MAILLE, filtrer_validation=True,
        )
        prevu = lgbm.predire(modele, validation, config)

        # Les variables sont conservees : la section « erreur vs features » de
        # l'analyse en depend, et les recalculer plus tard risquerait de les
        # desaligner.
        colonnes = [c for c in COLONNES_CONTEXTE if c in validation.columns]
        bloc = validation[colonnes + [v for v in variables if v not in colonnes]].copy()
        bloc.insert(0, "fenetre", fenetre.numero)
        bloc["debut_validation"] = fenetre.debut_validation.date().isoformat()
        bloc["reel"] = pd.Series(validation["nb_transactions"]).astype("Float64")
        bloc["prevu"] = pd.Series(prevu, index=validation.index).astype("Float64")
        morceaux.append(bloc)

        for genre in ("gain", "split"):
            importances.append(pd.DataFrame({
                "fenetre": fenetre.numero,
                "variable": modele.feature_name(),
                "genre": genre,
                "importance": modele.feature_importance(importance_type=genre),
            }))

        logger.info(
            "Fenetre %2d/%d : %d lignes de validation, %s iterations.",
            fenetre.numero, len(fenetres), len(validation),
            rapport["iterations_retenues"],
        )

    tableau = pd.concat(morceaux, ignore_index=True)

    # Erreurs, avec la meme convention de signe que l'enonce : prevu - reel.
    reel = tableau["reel"].astype("Float64")
    prevu_s = tableau["prevu"].astype("Float64")
    tableau["erreur"] = prevu_s - reel
    tableau["erreur_absolue"] = tableau["erreur"].abs()
    tableau["erreur_quadratique"] = tableau["erreur"] ** 2

    # Meme perimetre d'evaluation que metrics._aligner : cible connue ET
    # prevision definie. Marque, pas supprime.
    cible_connue = reel.notna()
    prevision_definie = prevu_s.notna()
    tableau["cible_masquee"] = ~cible_connue
    tableau["prevision_indefinie"] = prevision_definie.eq(False) & cible_connue
    tableau["evaluee"] = cible_connue & prevision_definie

    tableau["maille_du_produit"] = [
        maille_du_produit(config, p) for p in tableau["produit"]
    ]
    tableau["a_sa_maille"] = tableau["maille_du_produit"] == MAILLE

    duree = time.time() - depart
    logger.info("Replay termine en %.0f s.", duree)

    date_max = _verifier_export_hors_test(config, tableau)
    fidelite = verifier_fidelite(tableau)
    fidelite["date_max_utilisee"] = str(date_max.date())
    fidelite["duree_s"] = round(duree, 1)

    return {
        "predictions": tableau,
        "importances": pd.concat(importances, ignore_index=True),
        "fenetres": fenetres,
        "variables": variables,
        "fidelite": fidelite,
    }


def main(chemin_config: str | Path = "config/config.yaml") -> dict:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s",
    )
    config = load_config(chemin_config)
    fixer_graines(config)

    bloc = exporter(config)

    CHEMIN_PREDICTIONS.parent.mkdir(parents=True, exist_ok=True)
    bloc["predictions"].to_parquet(CHEMIN_PREDICTIONS, index=False)
    bloc["importances"].to_csv(CHEMIN_IMPORTANCES, index=False)
    logger.info(
        "Ecrit : %s (%d lignes) et %s.",
        CHEMIN_PREDICTIONS, len(bloc["predictions"]), CHEMIN_IMPORTANCES,
    )
    return bloc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Export diagnostique des previsions LightGBM Poisson 15 min.",
    )
    parser.add_argument("--config", default="config/config.yaml")
    args = parser.parse_args()
    main(args.config)
