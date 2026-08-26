# -*- coding: utf-8 -*-
"""Etape 1 : compatibilite structurelle des 5 produits du sous-groupe C.
Developpement seul. Aucun entrainement. charger_test() non appele."""
import sys, json
import numpy as np, pandas as pd
sys.path.insert(0, ".")
from src.config_loader import load_config
from src.models.data_preparation import decouper_developpement, generer_plis, charger_variables

cfg = load_config()
SGC = ["Virement émis vers un confrère", "Virement émis vers AWB",
       "distribution cash express", "resiliation", "Alimentation carte Floussy Propre"]
DENSES = ["CMI TO WALLET","Micro Paiement - Paiement commerçant Emission",
 "Micro Paiement - Paiement commerçant Réception","Paiment facture","emission cash express",
 "mobile to mobile Réception Confrère","mobile to mobile emission","mobile to mobile emission Confrère",
 "mobile to mobile réception","payement binga","retrait","versement propre","versement tiers"]
SGB = ["Paiement Commerçant emission", "Paiement commerçant réception"]

panel = pd.read_parquet(cfg["chemins"]["panel_parquet"])
panel["produit"] = panel["produit"].astype(str)
dev = decouper_developpement(cfg, panel)
print("dev:", dev["date"].min().date(), "->", dev["date"].max().date(), len(dev), "lignes")
assert dev["date"].max() < pd.Timestamp(cfg["decoupage"]["date_debut_test"])

y = "nb_transactions"
dev = dev[dev["produit"].isin(SGC+DENSES+SGB)].copy()
dev["h"] = (dev["slot"]-1)//4          # 0..23
dev["pos_h"] = (dev["slot"]-1)%4       # position dans l'heure
dev["jsem"] = dev["date"].dt.dayofweek

def grp(p):
    return "C" if p in SGC else ("A_15min" if p in DENSES else "B_horaire")
dev["groupe"] = dev["produit"].map(grp)

# ---- (1) densites aux trois mailles + volumes
rows=[]
for p, g in dev.groupby("produit", observed=True):
    n15 = g[y].notna().sum()
    d15 = (g[y]>0).sum()/max(n15,1)
    hh = g.groupby(["date","h"], observed=True)[y].sum(min_count=1)
    jj = g.groupby("date", observed=True)[y].sum(min_count=1)
    rows.append(dict(produit=p, groupe=grp(p), volume=int(g[y].sum()),
        vol_jour=g[y].sum()/jj.notna().sum(),
        dens_15min=100*d15, dens_heure=100*(hh>0).mean(), dens_jour=100*(jj>0).mean(),
        max_15min=int(g[y].max()), max_heure=int(hh.max()), var_moy=g[y].var()/max(g[y].mean(),1e-9)))
T = pd.DataFrame(rows).sort_values(["groupe","volume"], ascending=[True,False])
print("\n=== (1) DENSITES ET VOLUMES ===")
print(T.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
T.to_csv("_exp_sgC/densites.csv", index=False)

# ---- (2) uniformite intra-horaire (le test decisif pour la restitution 15 min)
print("\n=== (2) STRUCTURE INTRA-HORAIRE (part du volume par position dans l'heure) ===")
from scipy import stats
rows=[]
for p, g in dev.groupby("produit", observed=True):
    # heures ouvrees 08h-19h uniquement : la nuit est vide et diluerait
    go = g[(g["h"]>=8)&(g["h"]<=19)]
    obs = go.groupby("pos_h", observed=True)[y].sum().reindex([0,1,2,3]).fillna(0).values
    tot = obs.sum()
    if tot < 50: continue
    chi2, pv = stats.chisquare(obs)
    parts = 100*obs/tot
    rows.append(dict(produit=p, groupe=grp(p), volume_ouvre=int(tot),
        pct_00=parts[0], pct_15=parts[1], pct_30=parts[2], pct_45=parts[3],
        ecart_max_pct=float(np.abs(parts-25).max()), chi2=chi2, p_value=pv))
U = pd.DataFrame(rows).sort_values(["groupe","volume_ouvre"], ascending=[True,False])
print(U.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
U.to_csv("_exp_sgC/intra_horaire.csv", index=False)

# ---- (3) profils horaires normalises + correlations inter-produits
prof = (dev.groupby(["produit","h"], observed=True)[y].sum()
          .unstack("h").fillna(0))
profn = prof.div(prof.sum(axis=1), axis=0)
C = profn.T.corr(method="pearson")
print("\n=== (3) CORRELATION DES PROFILS HORAIRES NORMALISES ===")
print("--- entre les 5 produits du sous-groupe C ---")
print(C.loc[SGC, SGC].round(3).to_string())
print("\n--- sous-groupe C vs mediane des 13 denses / des 2 du sous-groupe B ---")
med_A = profn.loc[[p for p in DENSES if p in profn.index]].median()
med_A = med_A/med_A.sum()
med_B = profn.loc[[p for p in SGB if p in profn.index]].median()
med_B = med_B/med_B.sum()
for p in SGC:
    v = profn.loc[p]
    print(f"  {p:38s} corr_vs_denses={np.corrcoef(v,med_A)[0,1]:+.3f}  corr_vs_sgB={np.corrcoef(v,med_B)[0,1]:+.3f}")
profn.to_csv("_exp_sgC/profils_horaires.csv")
C.to_csv("_exp_sgC/corr_profils.csv")

# ---- (4) profil hebdomadaire
ph = dev.groupby(["produit","jsem"], observed=True)[y].sum().unstack("jsem").fillna(0)
phn = 100*ph.div(ph.sum(axis=1), axis=0)
print("\n=== (4) PROFIL HEBDOMADAIRE (% du volume, 0=lundi .. 6=dimanche) ===")
print(phn.loc[SGC].round(2).to_string())
print("--- mediane des 13 denses ---")
print(phn.loc[[p for p in DENSES if p in phn.index]].median().round(2).to_string())
phn.to_csv("_exp_sgC/profils_hebdo.csv")

# ---- (5) volume par pli : evaluabilite
plis = generer_plis(cfg, dev)
print("\n=== (5) VOLUME ET DENSITE HORAIRE PAR PLI ===")
rows=[]
for pl in plis:
    m = (dev["date"]>=pl.debut_validation)&(dev["date"]<=pl.fin_validation)
    for p in SGC:
        g = dev[m & (dev["produit"]==p)]
        hh = g.groupby(["date","h"], observed=True)[y].sum(min_count=1)
        rows.append(dict(pli=pl.numero, produit=p, volume=int(g[y].sum()),
            vol_jour=g[y].sum()/56, dens_heure=100*(hh>0).mean()))
P = pd.DataFrame(rows)
print(P.pivot(index="produit", columns="pli", values="volume").to_string())
print("\ndensite horaire (%) par pli:")
print(P.pivot(index="produit", columns="pli", values="dens_heure").round(2).to_string())
P.to_csv("_exp_sgC/par_pli.csv", index=False)
print("\nOK")
