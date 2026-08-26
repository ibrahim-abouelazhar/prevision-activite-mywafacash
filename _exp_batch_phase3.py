"""EXPERIMENTAL — Phases 13, 9, 18 : impact absolu sur les jours de mega-batch,
estimation du volume de l'evenement, et impact du retrait des batchs sur le
reste du panel.
"""
from __future__ import annotations

import sys
import unicodedata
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
    STRATEGIES, ajouter_marqueurs_ouvres, metriques, norm, COLONNES_LGBM,
)

import lightgbm as lgb

SORTIE = Path("_exp_batch")
SEUIL_MEGA = 10000  # seuil de mega-batch etabli en phase 1 (20 journees, 85 % du volume)


def phase13(config, jour):
    """Erreur absolue sur les seules journees de mega-batch de Virement recu."""
    reel = {norm(p): p for p in jour["produit"].unique()}[norm("Virement recu")]
    serie = ajouter_marqueurs_ouvres(
        jour[jour["produit"] == reel].sort_values("date").reset_index(drop=True))
    plis = generer_plis(config, jour)
    lignes = []
    for pli in plis:
        idx_tr, idx_va = indices_du_pli(serie, pli)
        tr, va = serie.loc[idx_tr], serie.loc[idx_va]
        mega = va["nb_transactions"] > SEUIL_MEGA
        for nom, fn in STRATEGIES.items():
            pred = np.asarray(fn(tr, va), dtype=float)
            for masque, etiquette in [(mega, "mega_batch"), (~mega, "hors_mega")]:
                if not masque.any():
                    continue
                y, p = va.loc[masque, "nb_transactions"].values, pred[masque.values]
                lignes.append({
                    "strategie": nom, "pli": pli.numero, "segment": etiquette,
                    "n_jours": int(masque.sum()),
                    "volume_reel": float(y.sum()), "volume_predit": float(p.sum()),
                    "mae": float(np.abs(p - y).mean()),
                    "biais_total": float((p - y).sum()),
                    "ratio": float(p.sum() / y.sum()) if y.sum() else np.nan,
                })
    df = pd.DataFrame(lignes)
    df.to_csv(SORTIE / "phase13_mega_batch.csv", index=False)
    agg = df.groupby(["strategie", "segment"]).agg(
        n_jours=("n_jours", "sum"), volume_reel=("volume_reel", "sum"),
        volume_predit=("volume_predit", "sum"), mae=("mae", "mean"),
        biais_total=("biais_total", "sum")).reset_index()
    agg["ratio"] = (agg["volume_predit"] / agg["volume_reel"]).round(3)
    pd.set_option("display.width", 220)
    for seg in ["mega_batch", "hors_mega"]:
        print(f"\n=== PHASE 13 — Virement recu / segment {seg} ===")
        print(agg[agg["segment"] == seg].sort_values("mae")
              [["strategie", "n_jours", "volume_reel", "volume_predit", "ratio",
                "mae", "biais_total"]].round(1).to_string(index=False))
    return agg


def phase9(config, jour):
    """Prevision du VOLUME de l'evenement mensuel, sachant le jour connu.

    On isole la serie des 20 mega-batchs et on compare des estimateurs simples,
    en n'utilisant que les evenements strictement anterieurs.
    """
    reel = {norm(p): p for p in jour["produit"].unique()}[norm("Virement recu")]
    serie = jour[jour["produit"] == reel].sort_values("date")
    ev = serie[serie["nb_transactions"] > SEUIL_MEGA][["date", "nb_transactions"]]
    ev = ev.reset_index(drop=True)
    y = ev["nb_transactions"].values.astype(float)
    print(f"\n=== PHASE 9 — volume des {len(y)} evenements mega-batch ===")
    print(ev.assign(date=ev["date"].dt.date).to_string(index=False))

    resultats = []
    for nom, fn in {
        "dernier_evenement": lambda h: h[-1],
        "moyenne_3_derniers": lambda h: h[-3:].mean(),
        "mediane_3_derniers": lambda h: np.median(h[-3:]),
        "moyenne_toute_histoire": lambda h: h.mean(),
        "moyenne_ponderee_recente": lambda h: np.average(
            h[-6:], weights=np.arange(1, len(h[-6:]) + 1)),
    }.items():
        erreurs = []
        for i in range(3, len(y)):  # on demarre avec 3 evenements d'historique
            erreurs.append(fn(y[:i]) - y[i])
        e = np.array(erreurs)
        resultats.append({
            "estimateur": nom, "n_evaluations": len(e),
            "mae": float(np.abs(e).mean()),
            "erreur_relative_pct": float(100 * np.abs(e).sum() / y[3:].sum()),
            "biais": float(e.mean()),
        })
    df = pd.DataFrame(resultats).sort_values("mae")
    df.to_csv(SORTIE / "phase9_volume_evenement.csv", index=False)
    print("\nEstimateurs du volume de l'evenement (hors-echantillon, glissant) :")
    print(df.round(1).to_string(index=False))

    # dispersion des mega-batchs "purs" (>50000), qui sont l'evenement de paie
    purs = y[y > 50000]
    print(f"\nMega-batchs > 50 000 : n={len(purs)}, moyenne={purs.mean():.0f}, "
          f"ecart-type={purs.std():.0f}, cv={purs.std()/purs.mean():.3f}, "
          f"min={purs.min():.0f}, max={purs.max():.0f}")
    return df


def phase18(config, jour):
    """Impact du retrait des deux produits batch sur le reste du panel."""
    cibles = [{norm(p): p for p in jour["produit"].unique()}[norm(c)]
              for c in ["Virement recu", "Prelevement CNSS"]]
    plis = generer_plis(config, jour)
    cols = [c for c in COLONNES_LGBM if c in jour.columns]
    params = dict(objective="poisson", learning_rate=0.05, num_leaves=63,
                  min_data_in_leaf=200, feature_fraction=0.8, bagging_fraction=0.8,
                  bagging_freq=1, lambda_l2=1.0, seed=42, verbosity=-1)

    lignes = []
    for variante, jeu in [("avec_batch", jour),
                          ("sans_batch", jour[~jour["produit"].isin(cibles)])]:
        for pli in plis:
            idx_tr, idx_va = indices_du_pli(jeu, pli)
            tr, va = jeu.loc[idx_tr].copy(), jeu.loc[idx_va].copy()
            tr["produit_code"] = tr["produit"].astype("category").cat.codes
            codes = dict(zip(tr["produit"], tr["produit_code"]))
            va["produit_code"] = va["produit"].map(codes).fillna(-1).astype(int)
            c = cols + ["produit_code"]
            m = lgb.train(params, lgb.Dataset(tr[c], tr["nb_transactions"]),
                          num_boost_round=600)
            va["pred"] = np.clip(m.predict(va[c]), 0, None)
            # on evalue TOUJOURS sur le meme perimetre : les produits hors batch
            autres = va[~va["produit"].isin(cibles)]
            r = metriques(autres["nb_transactions"].values, autres["pred"].values)
            r.update({"variante": variante, "pli": pli.numero, "portee": "autres_produits"})
            lignes.append(r)
            for prod, sous in autres.groupby("produit"):
                rp = metriques(sous["nb_transactions"].values, sous["pred"].values)
                rp.update({"variante": variante, "pli": pli.numero, "portee": prod})
                lignes.append(rp)

    df = pd.DataFrame(lignes)
    df.to_csv(SORTIE / "phase18_impact_panel.csv", index=False)
    glob = df[df["portee"] == "autres_produits"].groupby("variante").agg(
        mae=("mae", "mean"), rmse=("rmse", "mean"), biais=("biais", "mean"),
        volume_reel=("volume_reel", "sum"), volume_predit=("volume_predit", "sum"),
    ).reset_index()
    glob["ratio_volume"] = (glob["volume_predit"] / glob["volume_reel"]).round(4)
    print("\n=== PHASE 18 — modele global evalue sur les 44 autres produits ===")
    print(glob.round(3).to_string(index=False))

    par_prod = df[df["portee"] != "autres_produits"].groupby(["portee", "variante"])["mae"].mean().unstack()
    par_prod["delta_mae"] = par_prod["sans_batch"] - par_prod["avec_batch"]
    par_prod["delta_pct"] = (100 * par_prod["delta_mae"] / par_prod["avec_batch"]).round(1)
    par_prod = par_prod.sort_values("delta_mae")
    print("\nVariation de MAE par produit (negatif = retrait des batchs benefique) :")
    print(par_prod.round(3).to_string())
    print(f"\nProduits ameliores : {(par_prod['delta_mae'] < 0).sum()} / {len(par_prod)}")
    return glob


def main():
    config = load_config()
    jour = charger_variables(config, "jour")
    jour = decouper_developpement(config, jour)
    phase13(config, jour)
    phase9(config, jour)
    phase18(config, jour)


if __name__ == "__main__":
    main()
