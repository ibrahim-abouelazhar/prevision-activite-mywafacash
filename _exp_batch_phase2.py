"""EXPERIMENTAL — Phases 4 a 12 : baselines, LGBM jour, modele dedie,
two-stage, regle calendaire, comparaison 15 min, evaluation par pli.

Aucun fichier officiel modifie. Test scelle : decouper_developpement() seul,
charger_test() jamais appele. Les plis sont ceux du protocole officiel via
generer_plis() / indices_du_pli().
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

import lightgbm as lgb

SORTIE = Path("_exp_batch")
SORTIE.mkdir(exist_ok=True)
CIBLES = {"Virement recu": None, "Prelevement CNSS": None}


def norm(s: str) -> str:
    d = unicodedata.normalize("NFKD", s)
    return "".join(c for c in d if not unicodedata.combining(c)).lower().strip()


# --------------------------------------------------------------------------
# Marqueurs calendaires derives (jours OUVRES) — construits sans information
# future : ils ne dependent que du calendrier civil, connu a l'avance.
# --------------------------------------------------------------------------
def ajouter_marqueurs_ouvres(d: pd.DataFrame) -> pd.DataFrame:
    """Ajoute rang du jour ouvre dans le mois, et distance aux bornes ouvrees."""
    d = d.sort_values("date").copy()
    cal = pd.DataFrame({"date": pd.date_range(d["date"].min(), d["date"].max(), freq="D")})
    cal["ouvre"] = cal["date"].dt.dayofweek < 5
    cal["periode"] = cal["date"].dt.to_period("M")
    ouvres = cal[cal["ouvre"]].copy()
    ouvres["rang_ouvre_mois"] = ouvres.groupby("periode").cumcount() + 1
    ouvres["n_ouvres_mois"] = ouvres.groupby("periode")["rang_ouvre_mois"].transform("max")
    ouvres["rang_ouvre_fin"] = ouvres["n_ouvres_mois"] - ouvres["rang_ouvre_mois"]
    # index ouvre global, pour raisonner "dernier ouvre du mois" et "premier du suivant"
    ouvres = ouvres.reset_index(drop=True)
    ouvres["idx_ouvre"] = np.arange(len(ouvres))
    cal = cal.merge(
        ouvres[["date", "rang_ouvre_mois", "rang_ouvre_fin", "n_ouvres_mois", "idx_ouvre"]],
        on="date", how="left",
    )
    cal["est_ouvre"] = cal["ouvre"].astype(int)
    cal["est_dernier_ouvre_mois"] = (cal["rang_ouvre_fin"] == 0).fillna(False).astype(int)
    cal["est_premier_ouvre_mois"] = (cal["rang_ouvre_mois"] == 1).fillna(False).astype(int)
    cal["est_2e_ouvre_mois"] = (cal["rang_ouvre_mois"] == 2).fillna(False).astype(int)
    cal["est_avant_dernier_ouvre"] = (cal["rang_ouvre_fin"] == 1).fillna(False).astype(int)
    # fenetre de bascule mensuelle : dernier ouvre OU l'un des 2 premiers ouvres
    cal["fenetre_bascule"] = (
        (cal["est_dernier_ouvre_mois"] == 1)
        | (cal["est_premier_ouvre_mois"] == 1)
        | (cal["est_2e_ouvre_mois"] == 1)
    ).astype(int)
    colonnes = [
        "date", "est_ouvre", "rang_ouvre_mois", "rang_ouvre_fin", "n_ouvres_mois",
        "est_dernier_ouvre_mois", "est_premier_ouvre_mois", "est_2e_ouvre_mois",
        "est_avant_dernier_ouvre", "fenetre_bascule", "idx_ouvre",
    ]
    return d.merge(cal[colonnes], on="date", how="left")


# --------------------------------------------------------------------------
# Metriques
# --------------------------------------------------------------------------
def metriques(y: np.ndarray, p: np.ndarray, seuil_actif: float = 0.0) -> dict:
    """Metriques globales + detection + volume, separees actifs / inactifs."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    err = p - y
    actif_reel = y > seuil_actif
    # un jour est "predit actif" si la prevision depasse un demi-evenement typique
    seuil_pred = max(seuil_actif, 0.5)
    actif_pred = p > seuil_pred

    vp = int((actif_reel & actif_pred).sum())
    fp = int((~actif_reel & actif_pred).sum())
    fn = int((actif_reel & ~actif_pred).sum())
    vn = int((~actif_reel & ~actif_pred).sum())
    precision = vp / (vp + fp) if (vp + fp) else np.nan
    rappel = vp / (vp + fn) if (vp + fn) else np.nan
    f1 = (2 * precision * rappel / (precision + rappel)
          if precision and rappel and not np.isnan(precision) and not np.isnan(rappel)
          and (precision + rappel) > 0 else np.nan)

    vol_reel, vol_pred = y.sum(), p.sum()
    res = {
        "mae": float(np.abs(err).mean()),
        "rmse": float(np.sqrt((err ** 2).mean())),
        "biais": float(err.mean()),
        "biais_relatif_pct": float(100 * err.sum() / vol_reel) if vol_reel else np.nan,
        "volume_reel": float(vol_reel),
        "volume_predit": float(vol_pred),
        "ratio_volume": float(vol_pred / vol_reel) if vol_reel else np.nan,
        "n_jours": int(len(y)),
        "n_actifs": int(actif_reel.sum()),
        "precision_detection": precision,
        "rappel_detection": rappel,
        "f1_detection": f1,
        "vp": vp, "fp": fp, "fn": fn, "vn": vn,
    }
    if actif_reel.any():
        ya, pa = y[actif_reel], p[actif_reel]
        res.update({
            "mae_actifs": float(np.abs(pa - ya).mean()),
            "biais_actifs": float((pa - ya).mean()),
            "erreur_relative_actifs_pct": float(100 * np.abs(pa - ya).sum() / ya.sum()),
            "ratio_volume_actifs": float(pa.sum() / ya.sum()),
        })
    else:
        res.update({"mae_actifs": np.nan, "biais_actifs": np.nan,
                    "erreur_relative_actifs_pct": np.nan, "ratio_volume_actifs": np.nan})
    inactif = ~actif_reel
    res["mae_inactifs"] = float(np.abs(p[inactif]).mean()) if inactif.any() else np.nan
    res["faux_volume_inactifs"] = float(p[inactif].sum()) if inactif.any() else 0.0
    return res


# --------------------------------------------------------------------------
# Strategies. Chacune recoit (train, valid) et retourne les predictions valid.
# train contient la verite ; valid ne sert JAMAIS de source d'apprentissage.
# --------------------------------------------------------------------------
def strat_zero(tr, va):
    return np.zeros(len(va))


def strat_persistance(tr, va):
    """lag_1 : deja calcule sans fuite dans les features officielles."""
    return va["lag_1"].fillna(0).values


def strat_naif_hebdo(tr, va):
    return va["lag_7"].fillna(0).values


def strat_moyenne_mobile(tr, va):
    return va["moy_7"].fillna(0).values


def strat_meme_jour_mois_precedent(tr, va):
    """Volume du meme jour du mois au mois precedent, pris dans l'historique."""
    hist = pd.concat([tr, va])[["date", "nb_transactions"]].copy()
    # decalage d'un mois calendaire, puis jointure : la valeur vient toujours
    # d'une date anterieure a celle predite.
    src = tr[["date", "nb_transactions"]].copy()
    src["date_cible"] = src["date"] + pd.offsets.DateOffset(months=1)
    m = va[["date"]].merge(
        src[["date_cible", "nb_transactions"]].rename(columns={"date_cible": "date"}),
        on="date", how="left",
    )
    return m["nb_transactions"].fillna(0).values


def strat_moyenne_derniers_batchs(tr, va, seuil_ratio=0.1):
    """Moyenne des derniers gros evenements, appliquee aux jours de bascule."""
    y = tr["nb_transactions"]
    if y.max() <= 0:
        return np.zeros(len(va))
    seuil = seuil_ratio * y.max()
    gros = tr[y > seuil]
    niveau = gros["nb_transactions"].tail(3).mean() if len(gros) else 0.0
    base = tr.loc[y <= seuil, "nb_transactions"].mean() if (y <= seuil).any() else 0.0
    # jour "batch" = dernier ouvre du mois ; sinon niveau de fond
    return np.where(va["est_dernier_ouvre_mois"] == 1, niveau, base)


def _regle_calendaire_generique(tr, va, marqueurs, n_derniers=3):
    """Regle apprise : niveau moyen par marqueur calendaire, estime sur train.

    Ne comporte aucune connaissance metier injectee : les niveaux et le choix
    des groupes viennent de l'entrainement seul.
    """
    t = tr.copy()
    t["groupe"] = 0
    v = va.copy()
    v["groupe"] = 0
    for i, m in enumerate(marqueurs, start=1):
        t.loc[t[m] == 1, "groupe"] = i
        v.loc[v[m] == 1, "groupe"] = i
    niveaux = {}
    for g, sous in t.groupby("groupe"):
        vals = sous["nb_transactions"]
        niveaux[g] = float(vals.tail(n_derniers * 4).mean()) if g > 0 else float(vals.mean())
    defaut = float(t["nb_transactions"].mean())
    return v["groupe"].map(niveaux).fillna(defaut).values


def strat_regle_calendaire(tr, va):
    """Regle a trois niveaux : dernier ouvre / debut de mois ouvre / reste."""
    return _regle_calendaire_generique(
        tr, va, ["est_premier_ouvre_mois", "est_2e_ouvre_mois", "est_dernier_ouvre_mois"]
    )


def strat_regle_bascule(tr, va):
    """Regle qui traite la bascule mensuelle comme UN evenement reparti.

    Le batch tombe soit au dernier ouvre du mois, soit au(x) premier(s) ouvre(s)
    du mois suivant. On estime, sur l'entrainement, la part historique de chaque
    position dans la fenetre de bascule et le volume total de l'evenement.
    """
    t = tr.copy()
    if t["nb_transactions"].max() <= 0:
        return np.zeros(len(va))
    # cycle de bascule : on rattache chaque jour de fenetre au mois de son dernier ouvre
    def cycle(d):
        c = d["date"] + pd.offsets.MonthEnd(0)
        # les premiers ouvres du mois appartiennent au cycle du mois precedent
        est_debut = (d["est_premier_ouvre_mois"] == 1) | (d["est_2e_ouvre_mois"] == 1)
        c = c.where(~est_debut, d["date"] - pd.offsets.MonthEnd(1))
        return c

    t = t[t["fenetre_bascule"] == 1].copy()
    if t.empty:
        return np.zeros(len(va))
    t["cycle"] = cycle(t)
    t["position"] = np.select(
        [t["est_dernier_ouvre_mois"] == 1, t["est_premier_ouvre_mois"] == 1],
        ["dernier", "premier"], default="deuxieme",
    )
    par_cycle = t.groupby("cycle")["nb_transactions"].sum()
    derniers = par_cycle.tail(3)
    volume_evenement = float(derniers.mean()) if len(derniers) else 0.0
    parts = t.groupby("position")["nb_transactions"].sum()
    parts = parts / parts.sum() if parts.sum() > 0 else parts
    fond = float(tr.loc[tr["fenetre_bascule"] == 0, "nb_transactions"].mean())

    v = va.copy()
    position = np.select(
        [v["est_dernier_ouvre_mois"] == 1, v["est_premier_ouvre_mois"] == 1,
         v["est_2e_ouvre_mois"] == 1],
        ["dernier", "premier", "deuxieme"], default="",
    )
    pred = np.full(len(v), fond, dtype=float)
    for pos in ["dernier", "premier", "deuxieme"]:
        pred = np.where(position == pos, volume_evenement * parts.get(pos, 0.0), pred)
    return pred


COLONNES_LGBM = [
    "jour_semaine", "jour_semaine_sin", "jour_semaine_cos", "est_weekend", "est_dimanche",
    "jour_du_mois", "jours_depuis_debut_mois", "jours_avant_fin_mois", "mois",
    "est_ramadan", "est_aid_fitr", "est_aid_adha", "ferie_effet_fort", "ferie_effet_modere",
    "est_ferie", "est_veille_ferie", "est_lendemain_ferie", "est_veille_pont",
    "lag_1", "lag_7", "lag_14", "moy_7", "ect_7", "moy_14", "ect_14",
]
COLONNES_OUVRE = [
    "est_ouvre", "rang_ouvre_mois", "rang_ouvre_fin", "n_ouvres_mois",
    "est_dernier_ouvre_mois", "est_premier_ouvre_mois", "est_2e_ouvre_mois",
    "est_avant_dernier_ouvre", "fenetre_bascule",
]


def _lgbm(tr, va, colonnes, objectif="poisson", n_leaves=15, min_leaf=20, rounds=400):
    X, y = tr[colonnes], tr["nb_transactions"]
    params = dict(objective=objectif, learning_rate=0.05, num_leaves=n_leaves,
                  min_data_in_leaf=min_leaf, feature_fraction=0.9, bagging_fraction=0.9,
                  bagging_freq=1, lambda_l2=1.0, seed=42, verbosity=-1)
    ds = lgb.Dataset(X, y)
    m = lgb.train(params, ds, num_boost_round=rounds)
    return np.clip(m.predict(va[colonnes]), 0, None)


def strat_lgbm_jour_dedie(tr, va):
    """LGBM entraine sur le seul produit, features officielles."""
    return _lgbm(tr, va, [c for c in COLONNES_LGBM if c in tr.columns])


def strat_lgbm_jour_ouvre(tr, va):
    """Meme modele, enrichi des marqueurs de jours ouvres."""
    cols = [c for c in COLONNES_LGBM + COLONNES_OUVRE if c in tr.columns]
    return _lgbm(tr, va, cols)


def strat_two_stage(tr, va):
    """Etape 1 : P(actif). Etape 2 : volume conditionnel. Produit des deux."""
    cols = [c for c in COLONNES_LGBM + COLONNES_OUVRE if c in tr.columns]
    y_bin = (tr["nb_transactions"] > 0).astype(int)
    if y_bin.nunique() < 2:
        return np.full(len(va), tr["nb_transactions"].mean())
    params_c = dict(objective="binary", learning_rate=0.05, num_leaves=15,
                    min_data_in_leaf=20, feature_fraction=0.9, seed=42, verbosity=-1)
    mc = lgb.train(params_c, lgb.Dataset(tr[cols], y_bin), num_boost_round=300)
    proba = mc.predict(va[cols])

    actifs = tr[tr["nb_transactions"] > 0]
    if len(actifs) < 10:
        volume = np.full(len(va), actifs["nb_transactions"].mean() if len(actifs) else 0.0)
    else:
        params_r = dict(objective="poisson", learning_rate=0.05, num_leaves=15,
                        min_data_in_leaf=5, feature_fraction=0.9, seed=42, verbosity=-1)
        mr = lgb.train(params_r, lgb.Dataset(actifs[cols], actifs["nb_transactions"]),
                       num_boost_round=300)
        volume = np.clip(mr.predict(va[cols]), 0, None)
    return proba * volume


STRATEGIES = {
    "zero": strat_zero,
    "persistance": strat_persistance,
    "naif_hebdo": strat_naif_hebdo,
    "moyenne_mobile_7": strat_moyenne_mobile,
    "meme_jour_mois_precedent": strat_meme_jour_mois_precedent,
    "moyenne_derniers_batchs": strat_moyenne_derniers_batchs,
    "regle_calendaire": strat_regle_calendaire,
    "regle_bascule": strat_regle_bascule,
    "lgbm_jour_dedie": strat_lgbm_jour_dedie,
    "lgbm_jour_ouvre": strat_lgbm_jour_ouvre,
    "two_stage": strat_two_stage,
}


def strat_lgbm_global_jour(jour_all, plis, produit_reel):
    """LGBM jour entraine sur TOUS les produits (cadre global), evalue sur un seul."""
    cols = [c for c in COLONNES_LGBM if c in jour_all.columns]
    resultats = []
    for pli in plis:
        idx_tr, idx_va = indices_du_pli(jour_all, pli)
        tr, va = jour_all.loc[idx_tr], jour_all.loc[idx_va]
        tr_e = tr.copy()
        tr_e["produit_code"] = tr_e["produit"].astype("category").cat.codes
        codes = dict(zip(tr_e["produit"], tr_e["produit_code"]))
        va_e = va.copy()
        va_e["produit_code"] = va_e["produit"].map(codes).fillna(-1).astype(int)
        c = cols + ["produit_code"]
        params = dict(objective="poisson", learning_rate=0.05, num_leaves=63,
                      min_data_in_leaf=200, feature_fraction=0.8, bagging_fraction=0.8,
                      bagging_freq=1, lambda_l2=1.0, seed=42, verbosity=-1)
        m = lgb.train(params, lgb.Dataset(tr_e[c], tr_e["nb_transactions"]),
                      num_boost_round=600)
        va_e["pred"] = np.clip(m.predict(va_e[c]), 0, None)
        sous = va_e[va_e["produit"] == produit_reel]
        r = metriques(sous["nb_transactions"].values, sous["pred"].values)
        r.update({"strategie": "lgbm_global_jour", "pli": pli.numero})
        resultats.append(r)
    return resultats


def main() -> None:
    config = load_config()
    jour = charger_variables(config, "jour")
    jour = decouper_developpement(config, jour)
    dispo = {norm(p): p for p in jour["produit"].unique()}
    for cible in list(CIBLES):
        CIBLES[cible] = dispo[norm(cible)]

    plis = generer_plis(config, jour)
    print("Plis :")
    for p in plis:
        print(f"  pli {p.numero} : train {p.debut_entrainement.date()} -> "
              f"{p.fin_entrainement.date()} | valid {p.debut_validation.date()} -> "
              f"{p.fin_validation.date()}")

    lignes = []
    for cible, reel in CIBLES.items():
        serie = jour[jour["produit"] == reel].sort_values("date").reset_index(drop=True)
        serie = ajouter_marqueurs_ouvres(serie)
        for pli in plis:
            idx_tr, idx_va = indices_du_pli(serie, pli)
            tr, va = serie.loc[idx_tr], serie.loc[idx_va]
            if va.empty:
                continue
            for nom, fn in STRATEGIES.items():
                try:
                    pred = np.asarray(fn(tr, va), dtype=float)
                except Exception as exc:  # une strategie qui echoue ne bloque pas le reste
                    print(f"[!] {cible}/{nom}/pli{pli.numero} : {exc}")
                    continue
                r = metriques(va["nb_transactions"].values, pred)
                r.update({"produit": cible, "strategie": nom, "pli": pli.numero})
                lignes.append(r)

        for r in strat_lgbm_global_jour(jour, plis, reel):
            r["produit"] = cible
            lignes.append(r)

    df = pd.DataFrame(lignes)
    df.to_csv(SORTIE / "phase4_12_par_pli.csv", index=False)

    # agregation : moyenne sur les plis, et recalcul des ratios sur volumes cumules
    agg = df.groupby(["produit", "strategie"]).agg(
        mae=("mae", "mean"), rmse=("rmse", "mean"), biais=("biais", "mean"),
        mae_actifs=("mae_actifs", "mean"), biais_actifs=("biais_actifs", "mean"),
        precision=("precision_detection", "mean"), rappel=("rappel_detection", "mean"),
        f1=("f1_detection", "mean"),
        volume_reel=("volume_reel", "sum"), volume_predit=("volume_predit", "sum"),
        n_actifs=("n_actifs", "sum"), mae_inactifs=("mae_inactifs", "mean"),
    ).reset_index()
    agg["ratio_volume"] = (agg["volume_predit"] / agg["volume_reel"]).round(3)
    agg["biais_relatif_pct"] = (100 * (agg["volume_predit"] - agg["volume_reel"])
                                / agg["volume_reel"]).round(1)
    agg.to_csv(SORTIE / "phase15_comparaison.csv", index=False)

    pd.set_option("display.width", 250)
    for cible in CIBLES:
        sous = agg[agg["produit"] == cible].sort_values("mae")
        print(f"\n=== COMPARAISON — {cible} (moyenne sur 4 plis) ===")
        print(sous[["strategie", "mae", "rmse", "biais", "mae_actifs", "biais_actifs",
                    "precision", "rappel", "f1", "ratio_volume", "biais_relatif_pct",
                    "n_actifs"]].round(3).to_string(index=False))

    print("\n=== DETAIL PAR PLI (MAE / biais / rappel) ===")
    for cible in CIBLES:
        print(f"\n--- {cible} ---")
        piv = df[df["produit"] == cible].pivot_table(
            index="strategie", columns="pli",
            values=["mae", "n_actifs"], aggfunc="mean")
        print(piv.round(1).to_string())


if __name__ == "__main__":
    main()
