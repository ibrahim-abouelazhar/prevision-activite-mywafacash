# -*- coding: utf-8 -*-
"""OPTION A REELLE : les 5 du sous-groupe C DANS le perimetre d'entrainement 15 min.
Contourne produits_servis en passant par 'tous_produits' + filtrage explicite,
sans modifier config.yaml (copie locale de la config en memoire)."""
import sys, copy, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
sys.path.insert(0,".")
from src.config_loader import load_config, maille_du_produit
from src.models.data_preparation import (decouper_developpement, generer_plis,
    indices_du_pli, charger_variables)
from src.models import lightgbm_model as L
from src.evaluation import metrics as M

cfg0=load_config()
cfg=copy.deepcopy(cfg0)
cfg["modele_lgbm"]["perimetre_entrainement"]["15min"]="tous_produits"  # copie memoire SEULEMENT
SGC=["Virement émis vers un confrère","Virement émis vers AWB","distribution cash express",
     "resiliation","Alimentation carte Floussy Propre"]
Y="nb_transactions"
df=charger_variables(cfg,"15min"); df=decouper_developpement(cfg,df)
df["produit"]=df["produit"].astype(str)
noms=sorted(df["produit"].unique())
D13=[p for p in noms if maille_du_produit(cfg0,p)=="15min"]
print("13 denses :",len(D13))
df=L.preparer_categorielles(df,cfg)
plis=generer_plis(cfg,df)

def run(train_prods, etiq):
    out=[]
    for pl in plis:
        itr,iva=indices_du_pli(df,pl); tr,va=df.loc[itr],df.loc[iva]
        assert tr["date"].max()<va["date"].min()
        tr=tr[tr["produit"].astype(str).isin(train_prods)]
        ves=va[va["produit"].astype(str).isin(train_prods)]
        mod,nit=L.entrainer(tr,ves,cfg,"15min",filtrer_validation=False)[:2]
        ev=va[va["produit"].astype(str).isin(D13+SGC)].copy()
        ev["prevu"]=L.predire(mod,ev,cfg); ev["produit"]=ev["produit"].astype(str)
        for p,g in ev.groupby("produit",observed=True):
            m=g[Y].notna(); r=g.loc[m,Y].astype(float).values; q=g.loc[m,"prevu"].values
            out.append(dict(variante=etiq,pli=pl.numero,produit=p,mae=M.mae(r,q),
                biais=M.biais(r,q),ratio_volume=q.sum()/max(r.sum(),1e-9),
                iterations=nit["iterations_retenues"],n_prod_train=nit["produits_entrainement"]))
        print(f"  [{etiq}] pli{pl.numero} train={nit['produits_entrainement']}prod iter={nit['iterations_retenues']}",flush=True)
    return pd.DataFrame(out)

A=run(D13+SGC,"A_train_18")
B=run(D13,"ref_train_13")
R=pd.concat([A,B]); R.to_csv("_exp_sgC/optionA_detail.csv",index=False)
piv=R.groupby(["produit","variante"])["mae"].mean().unstack()
piv["delta_pct"]=100*(piv["A_train_18"]-piv["ref_train_13"])/piv["ref_train_13"]
print("\n=== OPTION A : MAE 15 min, train 18 vs train 13 ===")
print(piv.round(4).to_string())
print("\n--- NON-REGRESSION sur les 13 denses ---")
d=piv.loc[D13]
print(f"delta median  : {d['delta_pct'].median():+.3f} %")
print(f"delta moyen   : {d['delta_pct'].mean():+.3f} %")
print(f"delta max     : {d['delta_pct'].max():+.3f} %  ({d['delta_pct'].idxmax()})")
print(f"produits degrades > 1% : {(d['delta_pct']>1).sum()} / 13")
print("\n--- effet sur les 5 du sous-groupe C ---")
print(piv.loc[SGC].round(4).to_string())
rv=R.groupby(["produit","variante"])["ratio_volume"].mean().unstack()
print("\n--- ratio de volume ---"); print(rv.loc[SGC+D13].round(3).to_string())
