# -*- coding: utf-8 -*-
"""Restitution 1h -> 15 min pour le sous-groupe C.
Question : la cle uniforme (1/4) est-elle defendable, et que coute la
desagregation par rapport a une prevision 15 min directe ?
Le profil de repartition est appris sur l'ENTRAINEMENT du pli SEUL (anti-fuite)."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, ".")
from src.config_loader import load_config
from src.models.data_preparation import decouper_developpement, generer_plis

cfg = load_config()
SGC = ["Virement émis vers un confrère", "Virement émis vers AWB",
       "distribution cash express", "resiliation", "Alimentation carte Floussy Propre"]
Y="nb_transactions"
panel = pd.read_parquet(cfg["chemins"]["panel_parquet"])
panel["produit"]=panel["produit"].astype(str)
dev = decouper_developpement(cfg, panel)
dev = dev[dev["produit"].isin(SGC)].copy()
dev["h"]=(dev["slot"]-1)//4; dev["pos"]=(dev["slot"]-1)%4
plis = generer_plis(cfg, dev)

rows=[]
for pl in plis:
    tr = dev[(dev["date"]>=pl.debut_entrainement)&(dev["date"]<=pl.fin_entrainement)]
    va = dev[(dev["date"]>=pl.debut_validation)&(dev["date"]<=pl.fin_validation)]
    assert tr["date"].max() < va["date"].min()
    for p in SGC:
        t, v = tr[tr["produit"]==p], va[va["produit"]==p].copy()
        # cle apprise sur le TRAIN : part du volume par (heure, position) ; repli uniforme
        cle = (t.groupby(["h","pos"], observed=True)[Y].sum()
                .unstack("pos").reindex(columns=[0,1,2,3]).fillna(0))
        s = cle.sum(axis=1)
        cle = cle.div(s.where(s>0), axis=0).fillna(0.25)
        cle = cle.reindex(range(24)).fillna(0.25)
        # verite horaire (oracle horaire : isole le cout de la SEULE desagregation)
        vh = v.groupby(["date","h"], observed=True)[Y].sum(min_count=1).rename("vol_h")
        v = v.merge(vh, left_on=["date","h"], right_index=True, how="left")
        v["p_unif"]    = v["vol_h"]/4.0
        v["p_profil"]  = v["vol_h"]*[cle.loc[h,po] for h,po in zip(v["h"],v["pos"])]
        m = v[Y].notna() & v["vol_h"].notna()
        r = v.loc[m,Y].astype(float).values
        rows.append(dict(pli=pl.numero, produit=p, n=int(m.sum()), volume=r.sum(),
            mae_unif=np.abs(r-v.loc[m,"p_unif"]).mean(),
            mae_profil=np.abs(r-v.loc[m,"p_profil"]).mean(),
            mae_zero=np.abs(r).mean()))
D=pd.DataFrame(rows)
D["gain_profil_vs_unif_pct"]=100*(D["mae_unif"]-D["mae_profil"])/D["mae_unif"]
print("=== COUT DE LA DESAGREGATION 1h -> 15 min (oracle horaire) ===")
agg=D.groupby("produit").agg(mae_unif=("mae_unif","mean"), mae_profil=("mae_profil","mean"),
    mae_zero=("mae_zero","mean"), gain_pct=("gain_profil_vs_unif_pct","mean"))
print(agg.round(4).to_string())
print("\npar pli (gain % du profil appris sur le train vs cle uniforme) :")
print(D.pivot(index="produit",columns="pli",values="gain_profil_vs_unif_pct").round(2).to_string())
D.to_csv("_exp_sgC/restitution.csv", index=False)
