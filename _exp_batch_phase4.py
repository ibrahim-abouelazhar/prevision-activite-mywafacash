"""EXPERIMENTAL — strategie deterministe "un evenement par cycle mensuel".

Le constat des phases 9 et 13 : le VOLUME de l'evenement est stable (cv 0,11),
mais toutes les strategies testees diluent la masse sur plusieurs jours candidats
et sous-previennent de 60 a 90 % les journees de mega-batch.

On teste donc une strategie qui S'ENGAGE sur un jour unique par cycle mensuel.
Le jour est choisi par une regle APPRISE sur l'entrainement (position modale de
l'evenement dans la fenetre de bascule), pas par une connaissance metier injectee.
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
    STRATEGIES, ajouter_marqueurs_ouvres, metriques, norm,
)

SORTIE = Path("_exp_batch")
SEUIL_MEGA = 10000


def cycle_de_bascule(d: pd.DataFrame) -> pd.Series:
    """Rattache chaque jour au cycle mensuel dont il peut porter l'evenement.

    Le dernier jour ouvre du mois M et les premiers jours ouvres du mois M+1
    appartiennent au meme cycle : c'est la meme paie, decalee ou non.
    """
    fin_mois = d["date"] + pd.offsets.MonthEnd(0)
    debut = d["rang_ouvre_mois"] <= 3
    return fin_mois.where(~debut, (d["date"] - pd.offsets.MonthBegin(1)) + pd.offsets.MonthEnd(0))


def code_position(d: pd.DataFrame) -> pd.Series:
    """Position d'un jour dans son cycle de bascule.

    ``fin_k`` = k-ieme jour ouvre avant la fin du mois, ``debut_k`` = k-ieme jour
    ouvre du mois. Les jours non ouvres (rang NaN) recoivent une position vide,
    qui ne correspondra jamais a une position d'evenement.
    """
    fin, debut = d["rang_ouvre_fin"], d["rang_ouvre_mois"]
    return pd.Series(
        np.where(
            fin.isna(), "",
            np.where(fin <= 2,
                     "fin_" + fin.fillna(-1).astype(int).astype(str),
                     "debut_" + debut.fillna(-1).astype(int).astype(str)),
        ),
        index=d.index,
    )


def apprendre_regle(tr: pd.DataFrame) -> dict:
    """Apprend, sur l'entrainement seul : ou tombe l'evenement, et combien il pese."""
    t = tr.copy()
    t["cycle"] = cycle_de_bascule(t)
    gros = t[t["nb_transactions"] > SEUIL_MEGA]
    if gros.empty:
        return {"position": None, "volume": 0.0, "fond": float(t["nb_transactions"].median())}

    positions = code_position(gros)
    modale = positions.value_counts()
    # volume : mediane des 3 derniers evenements (meilleur estimateur, phase 9)
    volumes = gros.sort_values("date")["nb_transactions"].tail(3)
    fond = float(t.loc[t["nb_transactions"] <= SEUIL_MEGA, "nb_transactions"].median())
    return {
        "position": modale.index[0],
        "distribution_positions": modale.to_dict(),
        "volume": float(np.median(volumes)),
        "fond": fond,
        "n_evenements": int(len(gros)),
    }


def appliquer_regle(regle: dict, va: pd.DataFrame, mode: str = "engage") -> np.ndarray:
    """Applique la regle apprise a la fenetre de validation.

    mode "engage"   : tout le volume sur la position modale.
    mode "reparti"  : volume reparti sur les positions vues, au prorata.
    """
    v = va.copy()
    v["cycle"] = cycle_de_bascule(v)
    pred = np.full(len(v), regle["fond"], dtype=float)
    if regle["position"] is None:
        return pred

    pos = code_position(v)
    if mode == "engage":
        pred = np.where(pos == regle["position"], regle["volume"], pred)
    else:
        dist = regle["distribution_positions"]
        total = sum(dist.values())
        for p, n in dist.items():
            pred = np.where(pos == p, regle["volume"] * n / total, pred)
    return pred


def strat_engage(tr, va):
    return appliquer_regle(apprendre_regle(tr), va, "engage")


def strat_reparti(tr, va):
    return appliquer_regle(apprendre_regle(tr), va, "reparti")


def main():
    config = load_config()
    jour = charger_variables(config, "jour")
    jour = decouper_developpement(config, jour)
    reel = {norm(p): p for p in jour["produit"].unique()}[norm("Virement recu")]
    serie = ajouter_marqueurs_ouvres(
        jour[jour["produit"] == reel].sort_values("date").reset_index(drop=True))
    plis = generer_plis(config, jour)

    strategies = dict(STRATEGIES)
    strategies["evenement_engage"] = strat_engage
    strategies["evenement_reparti"] = strat_reparti

    lignes, detail = [], []
    for pli in plis:
        idx_tr, idx_va = indices_du_pli(serie, pli)
        tr, va = serie.loc[idx_tr], serie.loc[idx_va]
        regle = apprendre_regle(tr)
        print(f"\nPli {pli.numero} — regle apprise : position={regle['position']!r}, "
              f"volume={regle['volume']:.0f}, fond={regle['fond']:.0f}, "
              f"n_evenements={regle['n_evenements']}")
        print(f"  distribution des positions : {regle.get('distribution_positions')}")

        mega = va["nb_transactions"] > SEUIL_MEGA
        for nom, fn in strategies.items():
            pred = np.asarray(fn(tr, va), dtype=float)
            r = metriques(va["nb_transactions"].values, pred)
            r.update({"strategie": nom, "pli": pli.numero})
            lignes.append(r)
            for masque, etiquette in [(mega, "mega_batch"), (~mega, "hors_mega")]:
                if not masque.any():
                    continue
                y, p = va.loc[masque, "nb_transactions"].values, pred[masque.values]
                detail.append({
                    "strategie": nom, "pli": pli.numero, "segment": etiquette,
                    "n_jours": int(masque.sum()), "volume_reel": float(y.sum()),
                    "volume_predit": float(p.sum()), "mae": float(np.abs(p - y).mean()),
                    "biais_total": float((p - y).sum()),
                })

    df, dd = pd.DataFrame(lignes), pd.DataFrame(detail)
    df.to_csv(SORTIE / "phase16_strategies_finales.csv", index=False)
    dd.to_csv(SORTIE / "phase16_segments.csv", index=False)

    pd.set_option("display.width", 240)
    agg = df.groupby("strategie").agg(
        mae=("mae", "mean"), rmse=("rmse", "mean"), biais=("biais", "mean"),
        mae_actifs=("mae_actifs", "mean"),
        volume_reel=("volume_reel", "sum"), volume_predit=("volume_predit", "sum"),
    ).reset_index()
    agg["ratio_volume"] = (agg["volume_predit"] / agg["volume_reel"]).round(3)
    print("\n=== Virement recu — toutes strategies, global ===")
    print(agg.sort_values("mae").round(1).to_string(index=False))

    aggs = dd.groupby(["strategie", "segment"]).agg(
        n_jours=("n_jours", "sum"), volume_reel=("volume_reel", "sum"),
        volume_predit=("volume_predit", "sum"), mae=("mae", "mean"),
        biais_total=("biais_total", "sum")).reset_index()
    aggs["ratio"] = (aggs["volume_predit"] / aggs["volume_reel"]).round(3)
    for seg in ["mega_batch", "hors_mega"]:
        print(f"\n=== segment {seg} ===")
        print(aggs[aggs["segment"] == seg].sort_values("mae")
              [["strategie", "n_jours", "volume_reel", "volume_predit", "ratio",
                "mae", "biais_total"]].round(1).to_string(index=False))

    print("\n=== detail par pli — evenement_engage vs meilleurs concurrents ===")
    piv = df[df["strategie"].isin(
        ["evenement_engage", "evenement_reparti", "two_stage", "lgbm_jour_ouvre", "zero"])]
    print(piv.pivot_table(index="strategie", columns="pli", values="mae").round(1).to_string())


if __name__ == "__main__":
    main()
