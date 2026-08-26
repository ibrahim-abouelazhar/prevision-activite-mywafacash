# -*- coding: utf-8 -*-
"""C3b - courbe complete d'iterations, maille heure, sous-groupe C.
Meme protocole que l'etape 10 du modele A : l'arret anticipe est NEUTRALISE sur
une COPIE MEMOIRE de la config (config.yaml n'est pas touche) pour construire
2000 arbres par pli, puis predict(num_iteration=n) tronque l'ensemble - ce qui
donne exactement le modele qu'on aurait obtenu en s'arretant a n.
Plis officiels, hyperparametres figes, graine 42. charger_test() jamais appele."""
import sys, warnings, copy; warnings.filterwarnings("ignore"); sys.path.insert(0,".")
import numpy as np, pandas as pd
from src.config_loader import load_config, maille_du_produit
from src.models.data_preparation import (decouper_developpement, generer_plis,
                                          indices_du_pli, charger_variables)
from src.models import lightgbm_model as L
from src.evaluation import metrics as M

cfg=load_config(); Y="nb_transactions"; MAILLE="heure"; PLAFOND=2000
SGC=["Virement émis vers un confrère","Virement émis vers AWB",
     "distribution cash express","resiliation","Alimentation carte Floussy Propre"]
cfg_c=copy.deepcopy(cfg)                       # COPIE MEMOIRE
cfg_c["modele_lgbm"]["num_boost_round"]=PLAFOND
cfg_c["modele_lgbm"]["early_stopping_rounds"]=0   # neutralise

df=charger_variables(cfg,MAILLE); df=decouper_developpement(cfg,df)
df["produit"]=df["produit"].astype(str)
assert df["date"].max()<pd.Timestamp(cfg["decoupage"]["date_debut_test"])
assert set(p for p in df["produit"].unique() if maille_du_produit(cfg,p)==MAILLE)==set(SGC)
df=L.preparer_categorielles(df,cfg)

CAND=[50,75,100,125,150,175,200,225,250,300,350,400,500,600,800,1000,1500,2000]
courbe=[]; detail=[]
for pl in generer_plis(cfg,df):
    itr,iva=indices_du_pli(df,pl); tr,va=df.loc[itr],df.loc[iva]
    assert tr["date"].max()<va["date"].min()
    tr=tr[tr["produit"].isin(SGC)]; va=va[va["produit"].isin(SGC)].copy()
    COLS=L.colonnes_explicatives(tr,cfg_c)
    mod,_=L.entrainer(tr,va,cfg_c,MAILLE,filtrer_validation=False)[:2]
    built=mod.num_trees(); X=L._matrice(va,COLS)
    print(f"  pli {pl.numero}: {built} arbres construits (plafond {PLAFOND})",flush=True)
    for n in CAND:
        if n>built: continue
        q=mod.predict(X,num_iteration=n); va["_p"]=q
        maes=[];bi=[];dv=[];rv=[]
        for p,g in va.groupby("produit",observed=True):
            m=g[Y].notna(); r=g.loc[m,Y].astype(float).values; s=g.loc[m,"_p"].values
            maes.append(M.mae(r,s)); bi.append(M.biais(r,s))
            dv.append(M.deviance_poisson(r,s)); rv.append(s.sum()/max(r.sum(),1e-9))
            detail.append(dict(pli=pl.numero,iterations=n,produit=p,mae=M.mae(r,s),
                biais=M.biais(r,s),deviance_poisson=M.deviance_poisson(r,s),
                ratio_volume=s.sum()/max(r.sum(),1e-9)))
        courbe.append(dict(pli=pl.numero,iterations=n,mae_projet=float(np.mean(maes)),
            biais_moyen=float(np.mean(bi)),deviance_moyenne=float(np.mean(dv)),
            ratio_volume_moyen=float(np.mean(rv))))
crb=pd.DataFrame(courbe); pd.DataFrame(detail).to_csv("_prep_C/c3_detail_par_produit.csv",index=False,encoding="utf-8")
crb.to_csv("_prep_C/c3_courbe_iterations.csv",index=False,encoding="utf-8")
piv=crb.pivot(index="iterations",columns="pli",values="mae_projet")
assert piv.notna().all().all(), "courbe incomplete"
opt=piv.min(axis=0); reg=(piv-opt)/opt*100
synth=pd.DataFrame({"regret_moyen_pct":reg.mean(axis=1),"regret_median_pct":reg.median(axis=1),
    "regret_max_pct":reg.max(axis=1),"mae_projet_moyen":piv.mean(axis=1),
    "biais_moyen":crb.pivot(index="iterations",columns="pli",values="biais_moyen").mean(axis=1),
    "deviance_moyenne":crb.pivot(index="iterations",columns="pli",values="deviance_moyenne").mean(axis=1),
    "ratio_volume_moyen":crb.pivot(index="iterations",columns="pli",values="ratio_volume_moyen").mean(axis=1)}).reset_index()
synth.to_csv("_prep_C/c3_regret.csv",index=False,encoding="utf-8")
print("\n--- courbe mae_projet par pli ---"); print(piv.to_string())
print("\n--- regret ---"); print(synth.round(4).to_string(index=False))
print("\noptimum par pli :",{int(c):int(piv[c].idxmin()) for c in piv.columns})
print("regret MOYEN minimal   ->",int(synth.loc[synth['regret_moyen_pct'].idxmin(),'iterations']))
print("regret MAXIMAL minimal ->",int(synth.loc[synth['regret_max_pct'].idxmin(),'iterations']))
