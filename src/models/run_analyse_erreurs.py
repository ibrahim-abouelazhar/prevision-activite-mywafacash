"""Orchestrateur de l'analyse d'erreurs LightGBM Poisson 15 min.

    python -m src.models.run_analyse_erreurs

Enchaine : chargement des previsions exportees -> tous les decoupages de
:mod:`analyse_erreurs_lgbm` -> ecriture des CSV livrables -> figures. Le
rapport markdown est redige a partir des tableaux ainsi produits.

Phase 100 % diagnostique : aucun entrainement, aucune modification de
configuration ou de variables, test scelle.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

from src.config_loader import load_config
from src.models import analyse_erreurs_lgbm as ana
from src.models import rapport_erreurs_lgbm as rap

logger = logging.getLogger(__name__)

CHEMIN_SYNTHESE_JSON = Path("data/processed/analyse_erreurs_lgbm_synthese.json")


def mener_analyse(config: dict) -> dict:
    brut = ana.charger(config)
    df = ana.preparer(brut)
    df, bornes = ana.classer_niveaux(df)

    seuil = float(df["erreur_absolue"].quantile(ana.QUANTILE_GROSSE_ERREUR))
    logger.info(
        "Seuil de grosse erreur (q%.0f) : %.2f transactions.",
        100 * ana.QUANTILE_GROSSE_ERREUR, seuil,
    )

    comparaison_pics, contexte_pics = ana.analyse_pics(df)

    bloc = {
        "df": df,
        "seuil_grosse_erreur": seuil,
        "bornes_niveaux": bornes,
        "global": ana.metriques_globales(df, brut),
        "par_produit": ana.par_produit(df, seuil),
        "par_fenetre": ana.par_fenetre(df, seuil),
        "par_creneau": ana.par_creneau(df, seuil),
        "par_heure": ana.par_heure(df, seuil),
        "par_jour": ana.par_jour(df, seuil),
        "par_niveau": ana.par_niveau(df, seuil),
        "produit_x_creneau": ana.produit_x_creneau(df, seuil),
        "top_erreurs": ana.top_erreurs(df, 50),
        "sens": ana.analyse_sens(df),
        "pics": comparaison_pics,
        "contexte_pics": contexte_pics,
        "variables": ana.erreur_selon_variables(df),
        "importances": ana.importances(),
        "moities": ana.comparer_moities(df),
    }
    return bloc


def ecrire_csv(bloc: dict) -> None:
    ana.DOSSIER_SORTIE.mkdir(parents=True, exist_ok=True)

    # Le detail complet, une ligne par prevision, avec ses axes d'analyse.
    colonnes = [
        "fenetre", "date", "produit", "creneau", "creneau_libelle", "heure_du_jour",
        "jour_nom", "niveau", "reel", "prevu", "erreur", "erreur_absolue",
        "erreur_quadratique", "sens", "est_ferie", "est_ramadan",
    ]
    colonnes += [c for c in ana.LAGS_DIAGNOSTIC if c in bloc["df"].columns]
    presentes = [c for c in colonnes if c in bloc["df"].columns]
    bloc["df"][presentes].to_csv(ana.CHEMIN_DETAIL, index=False)

    bloc["par_produit"].to_csv(ana.CHEMIN_PAR_PRODUIT, index=False)
    bloc["par_creneau"].to_csv(ana.CHEMIN_PAR_CRENEAU, index=False)
    bloc["par_fenetre"].to_csv(ana.CHEMIN_PAR_FENETRE, index=False)
    bloc["top_erreurs"].to_csv(ana.CHEMIN_TOP_ERREURS, index=False)

    for nom, cle in (
        ("erreurs_par_jour", "par_jour"),
        ("erreurs_par_heure", "par_heure"),
        ("erreurs_par_niveau", "par_niveau"),
        ("erreurs_produit_x_heure", "produit_x_creneau"),
        ("erreurs_pics", "pics"),
        ("erreurs_contexte_pics", "contexte_pics"),
        ("erreurs_selon_variables", "variables"),
        ("erreurs_importances", "importances"),
    ):
        table = bloc[cle]
        if isinstance(table, pd.DataFrame) and not table.empty:
            table.to_csv(ana.DOSSIER_SORTIE / f"{nom}.csv", index=False)

    synthese = {
        "global": bloc["global"],
        "seuil_grosse_erreur": bloc["seuil_grosse_erreur"],
        "bornes_niveaux": bloc["bornes_niveaux"],
    }
    CHEMIN_SYNTHESE_JSON.write_text(
        json.dumps(synthese, indent=2, ensure_ascii=False), encoding="utf-8",
    )
    logger.info("CSV livrables ecrits dans %s", ana.DOSSIER_SORTIE)


def main(chemin_config: str | Path = "config/config.yaml") -> dict:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s",
    )
    config = load_config(chemin_config)
    bloc = mener_analyse(config)
    ecrire_csv(bloc)
    bloc["figures"] = rap.tracer(bloc, ana.DOSSIER_FIGURES)
    return bloc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyse d'erreurs LightGBM 15 min.")
    parser.add_argument("--config", default="config/config.yaml")
    args = parser.parse_args()
    main(args.config)
