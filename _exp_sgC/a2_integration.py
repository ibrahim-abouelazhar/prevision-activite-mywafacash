# -*- coding: utf-8 -*-
"""Etapes 3-5 : integration et NON-REGRESSION.
Plis officiels, hyperparametres figes de config.yaml, graine 42.
charger_test() n'est JAMAIS appele."""
import sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
sys.path.insert(0, ".")
from src.config_loader import load_config, maille_du_produit
from src.models.data_preparation import (decouper_developpement, generer_plis,
                                          indices_du_pli, charger_variables)
from src.models import lightgbm_model as L
from src.evaluation import metrics as M

cfg = load_config()
SGC = ["Virement émis vers un confrère", "Virement émis vers AWB",
       "distribution cash express", "resiliation", "Alimentation carte Floussy Propre"]
Y = "nb_transactions"

def servis(cfg, noms, maille):
    return [p for p in noms if maille_du_produit(cfg, p) == maille]

def run(maille, produits_train, produits_eval, etiquette):
    """Entraine 4 plis sur produits_train ; evalue par produit sur produits_eval."""
    df = charger_variables(cfg, maille)
    df = decouper_developpement(cfg, df)
    df["produit"] = df["produit"].astype(str)
    df = L.preparer_categorielles(df, cfg)
    plis = generer_plis(cfg, df)
    out = []
    for pl in plis:
        itr, iva = indices_du_pli(df, pl)
        tr, va = df.loc[itr], df.loc[iva]
        assert tr["date"].max() < va["date"].min(), "fuite temporelle"
        tr = tr[tr["produit"].astype(str).isin(produits_train)]
        va_es = va[va["produit"].astype(str).isin(produits_train)]   # arret anticipe = meme perimetre
        mod, nit = L.entrainer(tr, va_es, cfg, maille, filtrer_validation=False)[:2]
        ve = va[va["produit"].astype(str).isin(produits_eval)].copy()
        ve["prevu"] = L.predire(mod, ve, cfg)
        ve["produit"] = ve["produit"].astype(str)
        for p, g in ve.groupby("produit", observed=True):
            m = g[Y].notna()
            r, q = g.loc[m, Y].astype(float).values, g.loc[m, "prevu"].values
            out.append(dict(variante=etiquette, maille=maille, pli=pl.numero, produit=p,
                n=len(r), iterations=nit, volume_reel=r.sum(), volume_prevu=q.sum(),
                mae=M.mae(r,q), rmse=M.rmse(r,q), biais=M.biais(r,q),
                deviance=M.deviance_poisson(r,q),
                ratio_volume=q.sum()/max(r.sum(),1e-9)))
        print(f"  [{etiquette}] pli {pl.numero}: {tr['produit'].astype(str).nunique()} prod / {len(tr)} lignes / {nit} iter", flush=True)
    return pd.DataFrame(out)

dfh = charger_variables(cfg, "heure"); noms_h = sorted(dfh["produit"].astype(str).unique())
df15 = charger_variables(cfg, "15min"); noms_15 = sorted(df15["produit"].astype(str).unique())
SERVIS_H  = servis(cfg, noms_h, "heure")     # = les 5 du sous-groupe C
SERVIS_15 = servis(cfg, noms_15, "15min")    # = les 13 denses
print("servis heure :", SERVIS_H)
print("servis 15min :", len(SERVIS_15), "produits")
assert set(SERVIS_H) == set(SGC), "le perimetre horaire n'est pas le sous-groupe C"

res = []
# --- V1 reference : LGBM horaire, produits_servis (config actuelle)
res.append(run("heure", SERVIS_H, SERVIS_H, "V1_heure_5C"))
# --- V2 : les 5 rejoignent le perimetre d'entrainement 15 min (OPTION A)
res.append(run("15min", SERVIS_15 + SGC, SERVIS_15 + SGC, "V2_15min_13+5C"))
# --- V3 temoin non-regression : 15 min tel qu'il est aujourd'hui (13 seuls)
res.append(run("15min", SERVIS_15, SERVIS_15, "V3_15min_13_ref"))
# --- V4 : sous-groupe C + sous-groupe B ensemble a l'heure (OPTION C)
SGB = [p for p in noms_h if p in ("Paiement Commerçant emission","Paiement commerçant réception")]
res.append(run("heure", SERVIS_H + SGB, SERVIS_H + SGB, "V4_heure_5C+2B"))

R = pd.concat(res, ignore_index=True)
R.to_csv("_exp_sgC/integration_detail.csv", index=False)
print("\n=== MAE MOYEN (4 plis) PAR PRODUIT ET VARIANTE ===")
piv = R.groupby(["produit","variante"])["mae"].mean().unstack()
print(piv.round(4).to_string())
print("\n=== RATIO DE VOLUME MOYEN ===")
print(R.groupby(["produit","variante"])["ratio_volume"].mean().unstack().round(3).to_string())
print("\n=== BIAIS MOYEN ===")
print(R.groupby(["produit","variante"])["biais"].mean().unstack().round(4).to_string())
