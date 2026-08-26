"""EXPERIMENTAL — strategie finale "paie mensuelle" et evaluation complete.

Mecanisme etabli par l'analyse (phases 1-13) :
  * exactement UN mega-batch par mois de paie, 16 mois sur 16 ;
  * il tombe le dernier jour ouvre du mois, SAUF quand celui-ci est un vendredi,
    auquel cas il bascule au lundi suivant (5 reports sur 5 a delai 1) ;
  * son volume est tres stable (cv 0,11) ; la mediane des 3 derniers le predit
    a 20 % pres (phase 9).

La regle de report est APPRISE sur l'entrainement de chaque pli (taux de report
par jour de semaine du dernier ouvre), jamais codee en dur.

On evalue aussi la variante 15 min, qui doit en plus placer le creneau.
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
from _exp_batch_phase4 import strat_engage, strat_reparti

SORTIE = Path("_exp_batch")
SEUIL_MEGA = 50000  # seuil du batch de paie (les 17 evenements de cv 0,11)


def mois_de_paie(dates: pd.Series) -> pd.Series:
    """Mois auquel se rattache un batch : on recule d'une semaine.

    Un batch du 2 avril paie le mois de mars ; un batch du 30 avril paie avril.
    Le recul de 7 jours separe proprement les deux cas, le report observe
    n'excedant jamais 4 jours ouvres.
    """
    return (dates - pd.offsets.Day(7)).dt.to_period("M")


def apprendre_paie(tr: pd.DataFrame) -> dict:
    """Apprend le volume de l'evenement et le taux de report par jour de semaine."""
    gros = tr[tr["nb_transactions"] > SEUIL_MEGA].copy()
    fond = float(tr.loc[tr["nb_transactions"] <= SEUIL_MEGA, "nb_transactions"].median())
    if gros.empty:
        return {"volume": 0.0, "fond": fond, "report": {}, "n": 0}

    gros["mois_paie"] = mois_de_paie(gros["date"])
    gros["delai"] = np.where(gros["rang_ouvre_fin"] == 0, 0, gros["rang_ouvre_mois"])

    # jour de semaine du dernier jour ouvre de chaque mois de paie
    fin = tr[tr["rang_ouvre_fin"] == 0][["date", "jour_semaine"]].copy()
    fin["mois_paie"] = fin["date"].dt.to_period("M")
    m = gros.merge(fin[["mois_paie", "jour_semaine"]], on="mois_paie",
                   suffixes=("", "_fin"), how="left")
    # taux de report (delai > 0) selon le jour de semaine du dernier ouvre
    report = (m.assign(reporte=(m["delai"] > 0).astype(int))
                .groupby("jour_semaine_fin")["reporte"].mean().to_dict())
    volumes = gros.sort_values("date")["nb_transactions"].tail(3)
    return {
        "volume": float(np.median(volumes)),
        "fond": fond,
        "report": report,
        "n": int(len(gros)),
    }


def _predire_paie(tr: pd.DataFrame, va: pd.DataFrame, engage: bool) -> np.ndarray:
    """Place le volume de paie sur le jour ouvre attendu de chaque mois.

    ``engage`` : le report est traite comme DETERMINISTE — tout le volume va sur
    le seul jour le plus probable. Sinon il est reparti au prorata du taux appris.
    """
    regle = apprendre_paie(tr)
    pred = np.full(len(va), regle["fond"], dtype=float)
    if regle["n"] == 0:
        return pred

    v = va.reset_index(drop=True)
    for i in np.flatnonzero((v["rang_ouvre_fin"] == 0).values):
        p_report = regle["report"].get(v.loc[i, "jour_semaine"], 0.0)
        part = 0.0 if (engage and p_report > 0.5) else (1.0 if engage else 1 - p_report)
        pred[i] = regle["volume"] * part

    for i in np.flatnonzero((v["rang_ouvre_mois"] == 1).values):
        precedent = v[(v["rang_ouvre_fin"] == 0) & (v["date"] < v.loc[i, "date"])]
        if precedent.empty:
            continue
        p_report = regle["report"].get(precedent.iloc[-1]["jour_semaine"], 0.0)
        part = (1.0 if p_report > 0.5 else 0.0) if engage else p_report
        if part > 0:
            pred[i] = regle["volume"] * part
    return pred


def strat_paie(tr, va):
    return _predire_paie(tr, va, engage=False)


def strat_paie_engagee(tr, va):
    return _predire_paie(tr, va, engage=True)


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
    strategies["paie_mensuelle"] = strat_paie
    strategies["paie_engagee"] = strat_paie_engagee

    lignes, detail = [], []
    for pli in plis:
        idx_tr, idx_va = indices_du_pli(serie, pli)
        tr, va = serie.loc[idx_tr], serie.loc[idx_va]
        regle = apprendre_paie(tr)
        print(f"\nPli {pli.numero} — volume={regle['volume']:.0f}, fond={regle['fond']:.0f}, "
              f"n_evenements={regle['n']}")
        print("  taux de report par jour de semaine du dernier ouvre : "
              + ", ".join(f"{k}:{v:.2f}" for k, v in sorted(regle["report"].items())))

        mega = va["nb_transactions"] > SEUIL_MEGA
        for nom, fn in strategies.items():
            pred = np.asarray(fn(tr, va), dtype=float)
            r = metriques(va["nb_transactions"].values, pred)
            r.update({"strategie": nom, "pli": pli.numero})
            lignes.append(r)
            for masque, etiquette in [(mega, "paie"), (~mega, "hors_paie")]:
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
    df.to_csv(SORTIE / "phase17_final_global.csv", index=False)
    dd.to_csv(SORTIE / "phase17_final_segments.csv", index=False)

    pd.set_option("display.width", 240)
    agg = df.groupby("strategie").agg(
        mae=("mae", "mean"), rmse=("rmse", "mean"), biais=("biais", "mean"),
        volume_reel=("volume_reel", "sum"), volume_predit=("volume_predit", "sum"),
    ).reset_index()
    agg["ratio_volume"] = (agg["volume_predit"] / agg["volume_reel"]).round(3)
    print("\n=== Virement recu — global (moyenne 4 plis) ===")
    print(agg.sort_values("mae").round(1).to_string(index=False))

    aggs = dd.groupby(["strategie", "segment"]).agg(
        n_jours=("n_jours", "sum"), volume_reel=("volume_reel", "sum"),
        volume_predit=("volume_predit", "sum"), mae=("mae", "mean"),
        biais_total=("biais_total", "sum")).reset_index()
    aggs["ratio"] = (aggs["volume_predit"] / aggs["volume_reel"]).round(3)
    for seg in ["paie", "hors_paie"]:
        print(f"\n=== segment {seg} ===")
        print(aggs[aggs["segment"] == seg].sort_values("mae")
              [["strategie", "n_jours", "volume_reel", "volume_predit", "ratio",
                "mae", "biais_total"]].round(1).to_string(index=False))

    print("\n=== MAE par pli ===")
    print(df.pivot_table(index="strategie", columns="pli", values="mae").round(1).to_string())

    # detection du jour de paie : la regle place-t-elle le batch au bon endroit ?
    print("\n=== detection du jour de paie (strategie paie_mensuelle) ===")
    for pli in plis:
        idx_tr, idx_va = indices_du_pli(serie, pli)
        tr, va = serie.loc[idx_tr], serie.loc[idx_va]
        pred = strat_paie_engagee(tr, va)
        reel_j = va["nb_transactions"].values > SEUIL_MEGA
        pred_j = pred > SEUIL_MEGA / 2
        vp = int((reel_j & pred_j).sum()); fp = int((~reel_j & pred_j).sum())
        fn_ = int((reel_j & ~pred_j).sum())
        print(f"  pli {pli.numero} : {int(reel_j.sum())} paie(s) reelle(s) | "
              f"VP={vp} FP={fp} FN={fn_}")
        for d, y, p in zip(va["date"], va["nb_transactions"], pred):
            if y > SEUIL_MEGA or p > SEUIL_MEGA / 2:
                print(f"      {d.date()} : reel={y:>7.0f}  predit={p:>8.0f}")


if __name__ == "__main__":
    main()
