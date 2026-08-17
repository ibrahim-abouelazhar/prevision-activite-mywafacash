"""Analyse du biais : Poisson vs Tweedie 1.3 par produit et par fenetre."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import numpy as np

from src.config_loader import fixer_graines, load_config
from src.models import data_preparation as prep
from src.models import lightgbm_model as lgbm
from src.models import baseline as bl
from src.models.run_backtest_amelioration_15min import (
    generer_fenetres,
    indices_de_la_fenetre,
    config_variante,
    _verifier_hors_test,
    _verifier_anteriorite,
    _actifs,
    MAILLE
)
from src.evaluation import metrics

logger = logging.getLogger(__name__)

CHEMIN_RAPPORT = Path("reports/biais_analysis.csv")

def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    
    config = load_config("config/config.yaml")
    fixer_graines(config)
    
    df = prep.charger_variables(config, MAILLE)
    developpement = prep.decouper_developpement(config, df)
    df = lgbm.preparer_categorielles(bl.calculer_baselines(developpement, config, MAILLE), config)
    fenetres = generer_fenetres(config, df)
    
    modeles = ["poisson", "tweedie_1.3"]
    resultats = []
    
    for nom in modeles:
        logger.info(f"Evaluation {nom}...")
        variante = config_variante(config, nom)
        
        for fenetre in fenetres:
            index_train, index_valid = indices_de_la_fenetre(df, fenetre)
            entrainement = df.loc[index_train]
            validation = df.loc[index_valid]

            _verifier_hors_test(config, entrainement, f"train f{fenetre.numero}")
            _verifier_hors_test(config, validation, f"valid f{fenetre.numero}")
            _verifier_anteriorite(entrainement, validation, fenetre)
            
            modele, _ = lgbm.entrainer(entrainement, validation, variante, MAILLE, filtrer_validation=True)
            prevu = lgbm.predire(modele, validation, variante)

            validation_predite = validation.assign(pred_modele=prevu)
            tableau = metrics.evaluer_par_produit(validation_predite, entrainement, "pred_modele", variante, MAILLE)
            
            tableau.insert(0, "objectif", nom)
            tableau.insert(0, "fenetre", fenetre.numero)
            resultats.append(tableau)
            
    df_res = pd.concat(resultats, ignore_index=True)
    from src.config_loader import maille_du_produit
    df_res["maille_du_produit"] = [maille_du_produit(config, p) for p in df_res["produit"]]
    df_res["a_sa_maille"] = df_res["maille_du_produit"] == MAILLE
    df_res = _actifs(df_res)
    
    CHEMIN_RAPPORT.parent.mkdir(parents=True, exist_ok=True)
    df_res.to_csv(CHEMIN_RAPPORT, index=False)
    logger.info(f"Analyse sauvegardee dans {CHEMIN_RAPPORT}")

if __name__ == "__main__":
    main()
