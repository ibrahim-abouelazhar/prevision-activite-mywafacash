"""EXPERIMENTAL — Phases 10 et 14 : reference 15 min, et strategie CNSS.

1. Comparaison des mailles pour Virement recu : le LGBM 15 min officiel doit
   placer le batch sur UN creneau de 15 minutes ; on agrege ses predictions au
   jour pour les rendre comparables a la maille jour.
2. CNSS : regle calendaire mensuelle, evaluee avec la prudence qu'impose un
   effectif de 12 evenements.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent))
from src.config_loader import load_config
from src.models.data_preparation import (
    charger_variables, decouper_developpement, generer_plis, indices_du_pli,
)
from _exp_batch_phase2 import (
    ajouter_marqueurs_ouvres, metriques, norm, COLONNES_LGBM, COLONNES_OUVRE,
)
from _exp_batch_phase5 import strat_paie_engagee, SEUIL_MEGA

import lightgbm as lgb

SORTIE = Path("_exp_batch")


# --------------------------------------------------------------------------
# Phase 10 — le 15 min, agrege au jour pour comparaison equitable
# --------------------------------------------------------------------------
def phase10(config):
    q = charger_variables(config, "15min")
    q = decouper_developpement(config, q)
    reel = {norm(p): p for p in q["produit"].unique()}[norm("Virement recu")]
    d = q[q["produit"] == reel].sort_values(["date", "slot"]).reset_index(drop=True)
    plis = generer_plis(config, q)
    cols = [c for c in COLONNES_LGBM if c in d.columns] + ["slot"]

    lignes, creneaux = [], []
    for pli in plis:
        idx_tr, idx_va = indices_du_pli(d, pli)
        tr, va = d.loc[idx_tr], d.loc[idx_va].copy()
        params = dict(objective="poisson", learning_rate=0.05, num_leaves=63,
                      min_data_in_leaf=200, feature_fraction=0.8, bagging_fraction=0.8,
                      bagging_freq=1, lambda_l2=1.0, seed=42, verbosity=-1)
        m = lgb.train(params, lgb.Dataset(tr[cols], tr["nb_transactions"]),
                      num_boost_round=600)
        va["pred"] = np.clip(m.predict(va[cols]), 0, None)

        # metriques a la maille 15 min
        r15 = metriques(va["nb_transactions"].values, va["pred"].values)
        r15.update({"maille": "15min", "strategie": "lgbm_15min_global", "pli": pli.numero})
        lignes.append(r15)

        # agregation au jour : c'est la comparaison equitable avec la maille jour
        parjour = va.groupby("date").agg(
            nb_transactions=("nb_transactions", "sum"), pred=("pred", "sum")).reset_index()
        rj = metriques(parjour["nb_transactions"].values, parjour["pred"].values)
        rj.update({"maille": "15min_agrege_jour", "strategie": "lgbm_15min_global",
                   "pli": pli.numero})
        lignes.append(rj)

        # capacite a placer le creneau du batch, les jours de paie
        jours_paie = parjour.loc[parjour["nb_transactions"] > SEUIL_MEGA, "date"]
        for jour_p in jours_paie:
            sous = va[va["date"] == jour_p]
            slot_reel = int(sous.loc[sous["nb_transactions"].idxmax(), "slot"])
            slot_pred = int(sous.loc[sous["pred"].idxmax(), "slot"])
            creneaux.append({
                "pli": pli.numero, "date": jour_p.date(),
                "slot_reel": slot_reel, "slot_predit": slot_pred,
                "volume_reel_pic": float(sous["nb_transactions"].max()),
                "volume_predit_pic": float(sous["pred"].max()),
                "volume_jour_reel": float(sous["nb_transactions"].sum()),
                "volume_jour_predit": float(sous["pred"].sum()),
            })

    df = pd.DataFrame(lignes)
    df.to_csv(SORTIE / "phase10_15min.csv", index=False)
    pd.set_option("display.width", 240)
    print("=== PHASE 10 — LGBM 15 min (Virement recu) ===")
    print(df.groupby("maille").agg(
        mae=("mae", "mean"), rmse=("rmse", "mean"), biais=("biais", "mean"),
        volume_reel=("volume_reel", "sum"), volume_predit=("volume_predit", "sum"),
    ).assign(ratio=lambda x: (x.volume_predit / x.volume_reel).round(3)).round(1).to_string())

    dc = pd.DataFrame(creneaux)
    dc.to_csv(SORTIE / "phase10_creneaux.csv", index=False)
    print("\nPlacement du creneau du batch les jours de paie :")
    print(dc.round(0).to_string(index=False))
    if len(dc):
        print(f"\nCreneau exact trouve : {(dc.slot_reel == dc.slot_predit).sum()} / {len(dc)}")
        print(f"Pic predit / pic reel : {dc.volume_predit_pic.sum() / dc.volume_reel_pic.sum():.3f}")
    return df


# --------------------------------------------------------------------------
# Phase 14 — CNSS
# --------------------------------------------------------------------------
def strat_cnss_calendaire(tr: pd.DataFrame, va: pd.DataFrame) -> np.ndarray:
    """Regle apprise : l'evenement mensuel tombe autour du 17-21, en jour ouvre.

    On apprend la fenetre de jours du mois observee et le volume recent, puis on
    place le volume sur le jour ouvre le plus frequent de cette fenetre.
    """
    gros = tr[tr["nb_transactions"] > 20]
    pred = np.zeros(len(va), dtype=float)
    if len(gros) < 3:
        return pred
    jours = gros["jour_du_mois"]
    jour_median = int(np.median(jours))
    # volume : tendance croissante nette -> moyenne des 3 derniers
    volume = float(gros.sort_values("date")["nb_transactions"].tail(3).mean())

    v = va.reset_index(drop=True)
    # pour chaque mois de validation, on vise le jour median, repousse au jour
    # ouvre suivant s'il tombe un week-end (aucun evenement n'est observe le we)
    for periode, sous in v.groupby(v["date"].dt.to_period("M")):
        cible = sous[sous["jour_du_mois"] >= jour_median]
        cible = cible[cible["est_ouvre"] == 1]
        if cible.empty:
            continue
        pred[cible.index[0]] = volume
    return pred


def phase14(config, jour):
    reel = {norm(p): p for p in jour["produit"].unique()}[norm("Prelevement CNSS")]
    serie = ajouter_marqueurs_ouvres(
        jour[jour["produit"] == reel].sort_values("date").reset_index(drop=True))
    plis = generer_plis(config, jour)

    from _exp_batch_phase2 import STRATEGIES
    strategies = dict(STRATEGIES)
    strategies["cnss_calendaire"] = strat_cnss_calendaire

    lignes = []
    print("\n\n=== PHASE 14 — Prelevement CNSS ===")
    for pli in plis:
        idx_tr, idx_va = indices_du_pli(serie, pli)
        tr, va = serie.loc[idx_tr], serie.loc[idx_va]
        n_ev_tr = int((tr["nb_transactions"] > 20).sum())
        n_ev_va = int((va["nb_transactions"] > 20).sum())
        print(f"\nPli {pli.numero} : {n_ev_tr} evenements en entrainement, "
              f"{n_ev_va} en validation")
        for nom, fn in strategies.items():
            pred = np.asarray(fn(tr, va), dtype=float)
            r = metriques(va["nb_transactions"].values, pred, seuil_actif=20)
            r.update({"strategie": nom, "pli": pli.numero,
                      "n_ev_train": n_ev_tr, "n_ev_valid": n_ev_va})
            lignes.append(r)
        # detail de la regle calendaire
        pred = strat_cnss_calendaire(tr, va)
        for d_, y_, p_ in zip(va["date"], va["nb_transactions"], pred):
            if y_ > 20 or p_ > 0:
                print(f"    {d_.date()} : reel={y_:>5.0f}  predit={p_:>7.1f}")

    df = pd.DataFrame(lignes)
    df.to_csv(SORTIE / "phase14_cnss.csv", index=False)
    agg = df.groupby("strategie").agg(
        mae=("mae", "mean"), rmse=("rmse", "mean"), biais=("biais", "mean"),
        mae_actifs=("mae_actifs", "mean"), precision=("precision_detection", "mean"),
        rappel=("rappel_detection", "mean"),
        volume_reel=("volume_reel", "sum"), volume_predit=("volume_predit", "sum"),
    ).reset_index()
    agg["ratio_volume"] = (agg["volume_predit"] / agg["volume_reel"]).round(3)
    print("\n=== CNSS — comparaison (12 evenements au total : prudence) ===")
    print(agg.sort_values("mae").round(2).to_string(index=False))
    print("\nMAE par pli :")
    print(df.pivot_table(index="strategie", columns="pli", values="mae").round(2).to_string())
    return agg


def main():
    config = load_config()
    phase10(config)
    jour = charger_variables(config, "jour")
    jour = decouper_developpement(config, jour)
    phase14(config, jour)


if __name__ == "__main__":
    main()
