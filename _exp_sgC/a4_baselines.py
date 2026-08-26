# -*- coding: utf-8 -*-
"""Barre metier pour les 5 produits, a la maille heure ET a la maille 15 min.
Baselines officielles, plis officiels. Aucun entrainement ML ici."""
import sys, numpy as np, pandas as pd
sys.path.insert(0,".")
from src.config_loader import load_config
from src.models.data_preparation import (decouper_developpement,
    generer_plis, indices_du_pli, charger_variables)
from src.models import baseline as B
from src.evaluation import metrics as M
cfg=load_config()
SGC=["Virement émis vers un confrère","Virement émis vers AWB","distribution cash express",
     "resiliation","Alimentation carte Floussy Propre"]
Y="nb_transactions"
out=[]
for maille in ("heure","15min"):
    df=charger_variables(cfg,maille); df=decouper_developpement(cfg,df)
    df["produit"]=df["produit"].astype(str)
    df=df[df["produit"].isin(SGC)].copy()
    plis=generer_plis(cfg,df)
    for pl in plis:
        itr,iva=indices_du_pli(df,pl)
        tr,va=df.loc[itr],df.loc[iva]
        alphas=dict(zip(B.ajuster_lissage_par_produit(tr,cfg)["produit"],B.ajuster_lissage_par_produit(tr,cfg)["alpha"]))
        bl=B.calculer_baselines(df,cfg,maille,alphas_par_produit=alphas)
        v=bl.loc[iva]
        cols=B.colonnes_de_prevision(cfg)
        for p,g in v.groupby("produit",observed=True):
            m=g[Y].notna()
            r=g.loc[m,Y].astype(float).values
            for nom,col in cols.items():
                if col not in g.columns: continue
                q=g.loc[m,col].astype(float).values
                ok=~np.isnan(q)
                out.append(dict(maille=maille,pli=pl.numero,produit=p,baseline=nom,
                    mae=M.mae(r[ok],q[ok]),ratio_volume=q[ok].sum()/max(r[ok].sum(),1e-9)))
D=pd.DataFrame(out)
D.to_csv("_exp_sgC/baselines_sgC.csv",index=False)
print("=== MAE MOYEN DES BASELINES (4 plis) ===")
for maille in ("heure","15min"):
    print(f"\n--- maille {maille} ---")
    print(D[D.maille==maille].groupby(["produit","baseline"])["mae"].mean().unstack().round(4).to_string())
