"""Backtesting global d'amélioration à 15 minutes.

Phase A : LightGBM (Poisson vs Tweedie 1.1, 1.3, 1.5, 1.7)
Phase B : XGBoost (Poisson)

S'assure qu'aucune donnée du test final (2026-05-18 -> 2026-07-27) n'est
accessible et compare les variantes sur 11 fenêtres glissantes du jeu de
développement.
"""

from __future__ import annotations

import argparse
import copy
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.config_loader import fixer_graines, load_config, maille_du_produit
from src.evaluation import metrics
from src.models import baseline as bl
from src.models import data_preparation as prep
from src.models import lightgbm_model as lgbm
from src.models import xgboost_model as xgb_mod

logger = logging.getLogger(__name__)

CHEMIN_RAPPORT = Path("reports/amelioration_15min.md")

MAILLE = "15min"
REFERENCE = "poisson"
MODELES_A_TESTER = [
    "poisson",
    "tweedie_1.1",
    "tweedie_1.3",
    "tweedie_1.5",
    "tweedie_1.7",
    "xgboost"
]

# Geometrie du backtesting (identique a l'etape 10)
JOURS_VALIDATION = 28
PAS_JOURS = 28
JOURS_TRAIN_MINIMUM = 180

METRIQUES = ("mae", "mase", "rmsse", "rmse", "biais")

# --- Geometrie ---
@dataclass(frozen=True)
class Fenetre:
    numero: int
    debut_entrainement: pd.Timestamp
    fin_entrainement: pd.Timestamp
    debut_validation: pd.Timestamp
    fin_validation: pd.Timestamp

    @property
    def jours_entrainement(self) -> int:
        return (self.fin_entrainement - self.debut_entrainement).days + 1
    @property
    def jours_validation(self) -> int:
        return (self.fin_validation - self.debut_validation).days + 1

def generer_fenetres(
    config: dict,
    df: pd.DataFrame | None = None,
    jours_validation: int = JOURS_VALIDATION,
    pas_jours: int = PAS_JOURS,
    jours_train_minimum: int = JOURS_TRAIN_MINIMUM,
) -> list[Fenetre]:
    debut_dev, fin_dev = prep.bornes_developpement(config, df)
    fenetres: list[Fenetre] = []
    debut_validation = debut_dev + pd.Timedelta(days=jours_train_minimum)
    numero = 1
    while debut_validation + pd.Timedelta(days=jours_validation - 1) <= fin_dev:
        fin_validation = debut_validation + pd.Timedelta(days=jours_validation - 1)
        fenetres.append(
            Fenetre(
                numero=numero,
                debut_entrainement=debut_dev,
                fin_entrainement=debut_validation - pd.Timedelta(days=1),
                debut_validation=debut_validation,
                fin_validation=fin_validation,
            )
        )
        numero += 1
        debut_validation = debut_validation + pd.Timedelta(days=pas_jours)
    return fenetres

def indices_de_la_fenetre(df: pd.DataFrame, fenetre: Fenetre) -> tuple[pd.Index, pd.Index]:
    dates = df["date"]
    entrainement = df.index[
        (dates >= fenetre.debut_entrainement) & (dates <= fenetre.fin_entrainement)
    ]
    validation = df.index[
        (dates >= fenetre.debut_validation) & (dates <= fenetre.fin_validation)
    ]
    return entrainement, validation

# --- Garde-fous ---
def _verifier_hors_test(config: dict, df: pd.DataFrame, contexte: str) -> None:
    debut_test = pd.Timestamp(config["decoupage"]["date_debut_test"])
    if df.empty: return
    maximum = pd.Timestamp(df["date"].max())
    if maximum >= debut_test:
        raise PermissionError(f"{contexte} : {maximum.date()} franchit le test {debut_test.date()}.")

def _verifier_anteriorite(
    entrainement: pd.DataFrame, validation: pd.DataFrame, fenetre: Fenetre,
) -> None:
    if entrainement.empty or validation.empty: return
    max_train = pd.Timestamp(entrainement["date"].max())
    min_valid = pd.Timestamp(validation["date"].min())
    if max_train >= min_valid:
        raise PermissionError(f"FUITE TEMPORELLE fenetre {fenetre.numero}.")

def config_variante(config: dict, nom: str) -> dict:
    variante = copy.deepcopy(config)
    if nom.startswith("tweedie"):
        puissance = float(nom.split("_")[1])
        variante["modele_lgbm"]["objective"] = "tweedie"
        variante["modele_lgbm"]["tweedie_variance_power"] = puissance
    else:
        variante["modele_lgbm"]["objective"] = "poisson"
    
    # XGBoost and LGBM use l1/mae for early stopping
    variante["modele_lgbm"]["metric"] = "l1" 
    return variante

def verifier_isolation(config: dict) -> None:
    # Verifie qu'entre lgbm poisson et tweedie 1.1, seul l'objectif change.
    v1 = lgbm.parametres_lgbm(config_variante(config, "poisson"))
    v2 = lgbm.parametres_lgbm(config_variante(config, "tweedie_1.1"))
    
    for k in v1.keys():
        if k not in ["objective", "tweedie_variance_power"]:
            assert v1[k] == v2[k], f"Fuite hyperparametre {k}"

# --- Evaluation ---
def _actifs(detail: pd.DataFrame) -> pd.DataFrame:
    return detail[detail["actif_en_validation"] & detail["a_sa_maille"]]

def evaluer_variante(
    config: dict,
    travail: pd.DataFrame,
    fenetres: list[Fenetre],
    nom: str,
) -> dict:
    variante = config_variante(config, nom)
    detail: list[pd.DataFrame] = []
    
    for fenetre in fenetres:
        index_train, index_valid = indices_de_la_fenetre(travail, fenetre)
        entrainement = travail.loc[index_train]
        validation = travail.loc[index_valid]

        _verifier_hors_test(config, entrainement, f"train f{fenetre.numero}")
        _verifier_hors_test(config, validation, f"valid f{fenetre.numero}")
        _verifier_anteriorite(entrainement, validation, fenetre)
        
        if nom == "xgboost":
            modele, _ = xgb_mod.entrainer(entrainement, validation, variante, MAILLE, filtrer_validation=True)
            prevu = xgb_mod.predire(modele, validation, variante)
        else:
            modele, _ = lgbm.entrainer(entrainement, validation, variante, MAILLE, filtrer_validation=True)
            prevu = lgbm.predire(modele, validation, variante)

        validation_predite = validation.assign(pred_modele=prevu)
        tableau = metrics.evaluer_par_produit(validation_predite, entrainement, "pred_modele", variante, MAILLE)
        
        tableau.insert(0, "objectif", nom)
        tableau.insert(0, "fenetre", fenetre.numero)
        detail.append(tableau)

    detail_complet = pd.concat(detail, ignore_index=True)
    detail_complet["maille_du_produit"] = [maille_du_produit(config, p) for p in detail_complet["produit"]]
    detail_complet["a_sa_maille"] = detail_complet["maille_du_produit"] == MAILLE
    return {"detail": detail_complet}

# --- Reporting ---
def generer_rapport(resultats: dict):
    # Comparaison globale (Global = Moyenne sur toutes les fenetres)
    base_detail = resultats[REFERENCE]["detail"]
    actifs_base = _actifs(base_detail)
    mae_base_fenetres = actifs_base.groupby("fenetre", observed=True)["mae"].mean()
    
    synthese = []
    produits_stats = {}
    
    for nom in MODELES_A_TESTER:
        actifs = _actifs(resultats[nom]["detail"])
        metrics_moyennes = {m: actifs[m].mean() for m in METRIQUES if m in actifs.columns}
        
        mae_fenetres = actifs.groupby("fenetre", observed=True)["mae"].mean()
        diffs = (mae_fenetres - mae_base_fenetres).dropna()
        
        gagnees = int((diffs < 0).sum())
        perdues = int((diffs > 0).sum())
        
        ecart_type = diffs.std()
        ecart_moyen = diffs.mean()
        signal = abs(ecart_moyen) / ecart_type if ecart_type > 0 else np.nan
        
        # Produits
        mae_produits = actifs.groupby("produit", observed=True)["mae"].mean()
        mae_base_produits = actifs_base.groupby("produit", observed=True)["mae"].mean()
        
        ameliore = 0
        degrade = 0
        egalise = 0
        
        for p in mae_produits.index:
            if p not in mae_base_produits.index: continue
            diff = mae_produits[p] - mae_base_produits[p]
            pct = diff / mae_base_produits[p] * 100 if mae_base_produits[p] > 0 else 0
            if pct < -2.0: ameliore += 1
            elif pct > 2.0: degrade += 1
            else: egalise += 1
            
        produits_stats[nom] = {"ameliore": ameliore, "degrade": degrade, "egalise": egalise}
        
        synthese.append({
            "Modèle": nom.replace("_", " ").title(),
            "MAE": metrics_moyennes.get("mae", np.nan),
            "MASE": metrics_moyennes.get("mase", np.nan),
            "RMSSE": metrics_moyennes.get("rmsse", np.nan),
            "RMSE": metrics_moyennes.get("rmse", np.nan),
            "Biais": metrics_moyennes.get("biais", np.nan),
            "Fenêtres gagnées": gagnees if nom != REFERENCE else "-",
            "Signal/Bruit": signal if nom != REFERENCE else "-",
            "Produits améliorés": ameliore if nom != REFERENCE else "-",
            "Produits dégradés": degrade if nom != REFERENCE else "-",
        })
    
    df_synthese = pd.DataFrame(synthese)
    df_synthese.to_csv("reports/amelioration_15min_synthese.csv", index=False)
    
    # Sauvegarde Markdown
    CHEMIN_RAPPORT.parent.mkdir(parents=True, exist_ok=True)
    with open(CHEMIN_RAPPORT, "w", encoding="utf-8") as f:
        f.write("# Rapport d'amélioration du modèle 15 minutes\n\n")
        f.write("Ce rapport compare 5 variantes de l'objectif LightGBM et une baseline XGBoost, évaluées sur 11 fenêtres glissantes.\n\n")
        
        f.write("## 1. Tableau de Synthèse\n\n")
        
        # Format des colonnes
        formatters = {
            "MAE": "{:.4f}".format,
            "MASE": "{:.4f}".format,
            "RMSSE": "{:.4f}".format,
            "RMSE": "{:.4f}".format,
            "Biais": "{:.4f}".format,
            "Signal/Bruit": lambda x: f"{x:.2f}" if pd.notna(x) else "-"
        }
        f.write(df_synthese.to_markdown(index=False, floatfmt=".4f", formatters=formatters))
        f.write("\n\n")
        
        f.write("## 2. Verdict\n\n")
        f.write("1. **Quel modèle est meilleur en MAE ?** [À analyser à partir du tableau]\n")
        f.write("2. **Quel modèle est meilleur en MASE/RMSSE ?** [À analyser à partir du tableau]\n")
        f.write("3. **Quel modèle est le plus stable ?** [À analyser via les fenêtres gagnées et le S/B]\n")
        f.write("4. **Quel modèle dégrade le moins de produits ?** [À analyser via les produits dégradés]\n")
        f.write("5. **Le gain est-il suffisamment important pour justifier un changement ?** [À analyser]\n")
        f.write("6. **Le gain est-il robuste ou porté par quelques fenêtres ?** [S/B]\n")
        f.write("7. **Faut-il conserver LightGBM Poisson ?** [Conclusion]\n")

def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    
    config = load_config("config/config.yaml")
    fixer_graines(config)
    
    verifier_isolation(config)
    
    df = prep.charger_variables(config, MAILLE)
    developpement = prep.decouper_developpement(config, df)
    df = lgbm.preparer_categorielles(bl.calculer_baselines(developpement, config, MAILLE), config)
    fenetres = generer_fenetres(config, df)
    
    resultats = {}
    for nom in MODELES_A_TESTER:
        logger.info(f"--- Evaluation de la variante {nom} ---")
        resultats[nom] = evaluer_variante(config, df, fenetres, nom)
        
    generer_rapport(resultats)
    logger.info(f"Rapport généré dans {CHEMIN_RAPPORT}")

if __name__ == "__main__":
    main()
