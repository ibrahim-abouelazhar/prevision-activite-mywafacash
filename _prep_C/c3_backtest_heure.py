# -*- coding: utf-8 -*-
"""C3 - backtesting horaire preparatoire du sous-groupe C.
Plis OFFICIELS, hyperparametres FIGES de config.yaml, graine 42, metric l1 (D-064).
charger_test() n'est JAMAIS appele. Aucun modele final n'est produit.
Regle de choix de num_iterations PRE-ENREGISTREE (cf. reports) : regret moyen minimal
sur mae_projet, protocole identique a l'etape 10 du modele A."""
import sys, warnings, json; warnings.filterwarnings("ignore"); sys.path.insert(0,".")
import numpy as np, pandas as pd
from src.config_loader import load_config, maille_du_produit
from src.models.data_preparation import (decouper_developpement, generer_plis,
                                          indices_du_pli, charger_variables)
from src.models import lightgbm_model as L
from src.evaluation import metrics as M

cfg=load_config(); Y="nb_transactions"; MAILLE="heure"
SGC=["Virement émis vers un confrère","Virement émis vers AWB",
     "distribution cash express","resiliation","Alimentation carte Floussy Propre"]

df=charger_variables(cfg,MAILLE)
df=decouper_developpement(cfg,df)
df["produit"]=df["produit"].astype(str)
assert df["date"].max()<pd.Timestamp(cfg["decoupage"]["date_debut_test"]), "fuite test"
servis=[p for p in sorted(df["produit"].unique()) if maille_du_produit(cfg,p)==MAILLE]
assert set(servis)==set(SGC), f"perimetre horaire != sous-groupe C : {servis}"
df=L.preparer_categorielles(df,cfg)
print("perimetre servis heure :",len(servis),"produits |",df.shape)

CANDIDATS=[100,150,200,250,300,350,400,450,500,600,700,800,1000,1200,1500,2000]
lignes=[]; courbe=[]
for pl in generer_plis(cfg,df):
    itr,iva=indices_du_pli(df,pl)
    tr,va=df.loc[itr],df.loc[iva]
    assert tr["date"].max()<va["date"].min(), "fuite temporelle"
    tr=tr[tr["produit"].isin(SGC)]; va=va[va["produit"].isin(SGC)].copy()
    COLS=L.colonnes_explicatives(tr,cfg)
    mod,rap=L.entrainer(tr,va,cfg,MAILLE,filtrer_validation=False)[:2]
    nit=rap.get("iterations") if isinstance(rap,dict) else rap
    built=mod.num_trees()
    # courbe : troncature de l'ensemble d'arbres = modele arrete a n
    for n in CANDIDATS:
        if n>built: continue
        va["prevu"]=mod.predict(L._matrice(va,COLS),num_iteration=n)
        maes=[]
        for p,g in va.groupby("produit",observed=True):
            m=g[Y].notna()
            maes.append(M.mae(g.loc[m,Y].astype(float).values,g.loc[m,"prevu"].values))
        courbe.append(dict(pli=pl.numero,iterations=n,mae_projet=float(np.mean(maes))))
    # metriques au best_iteration
    va["prevu"]=mod.predict(L._matrice(va,COLS),num_iteration=mod.best_iteration)
    for p,g in va.groupby("produit",observed=True):
        m=g[Y].notna(); r=g.loc[m,Y].astype(float).values; q=g.loc[m,"prevu"].values
        lignes.append(dict(pli=pl.numero,produit=p,n=len(r),best_iteration=nit,
            arbres=built,volume_reel=r.sum(),volume_prevu=q.sum(),
            ratio_volume=q.sum()/max(r.sum(),1e-9),mae=M.mae(r,q),rmse=M.rmse(r,q),
            biais=M.biais(r,q),deviance_poisson=M.deviance_poisson(r,q)))
    print(f"  pli {pl.numero}: best_iteration={nit} arbres={built} n_tr={len(tr)} n_va={len(va)}",flush=True)

par_pli=pd.DataFrame(lignes); crb=pd.DataFrame(courbe)
par_pli.to_csv("_prep_C/c3_par_pli_produit.csv",index=False,encoding="utf-8")
crb.to_csv("_prep_C/c3_courbe_iterations.csv",index=False,encoding="utf-8")

# regret : ecart relatif au meilleur MAE atteignable de CHAQUE pli
piv=crb.pivot(index="iterations",columns="pli",values="mae_projet")
opt=piv.min(axis=0)
regret=(piv-opt)/opt*100
synth=pd.DataFrame({"regret_moyen_pct":regret.mean(axis=1),
                    "regret_median_pct":regret.median(axis=1),
                    "regret_max_pct":regret.max(axis=1),
                    "mae_projet_moyen":piv.mean(axis=1)}).reset_index()
synth.to_csv("_prep_C/c3_regret.csv",index=False,encoding="utf-8")
print("\n--- regret par nombre d'iterations ---")
print(synth.to_string(index=False))
print("\nregret MOYEN minimal  :",int(synth.loc[synth['regret_moyen_pct'].idxmin(),'iterations']))
print("regret MAXIMAL minimal:",int(synth.loc[synth['regret_max_pct'].idxmin(),'iterations']))
print("\nbest_iteration par pli:",par_pli.groupby('pli')['best_iteration'].first().to_dict())
print("\n--- synthese par pli ---")
print(par_pli.groupby('pli')[['mae','biais','deviance_poisson','ratio_volume']].mean().to_string())
