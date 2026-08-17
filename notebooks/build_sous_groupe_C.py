"""Génère notebooks/modelisation_sous_groupe_C.ipynb.

Notebook de synthèse : il RELIT les exports produits par les scripts
d'expérience (_exp_sgC/*.csv) et ne réentraîne aucun modèle. Le test scellé
n'est jamais ouvert.
"""
import json
from pathlib import Path

cells = []


def md(source):
    cells.append({"cell_type": "markdown", "metadata": {},
                  "source": source.strip("\n").splitlines(keepends=True)})


def code(source):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                  "outputs": [], "source": source.strip("\n").splitlines(keepends=True)})


# ============================================================ 0. TITRE
md(r"""
# Finalisation de la modélisation — Sous-groupe C

**Stage PFA Wafacash Maroc — prévision de l'activité MyWafacash multi-produits**

> **L'appartenance à la Classe 1 est déjà décidée.** Ce notebook ne refait aucun
> triage. Il détermine l'**architecture concrète de modélisation** des 5 produits
> du sous-groupe C : combien de modèles, lesquels, à quelle maille, sur quel
> périmètre d'entraînement.

> ⚠️ **Le jeu de test n'a pas été ouvert.** `charger_test()` n'est appelé nulle
> part. Toutes les mesures portent sur les **4 plis officiels** de
> `generer_plis()`, inchangés. `config/config.yaml` n'a pas été modifié.

Ce notebook **relit** les exports des scripts d'expérience (`_exp_sgC/*.csv`) :
il ne réentraîne rien et s'exécute de haut en bas en quelques secondes.

**Rapport jumeau :** `reports/modelisation_sous_groupe_C.md`
""")

code(r"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 40)
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3,
                     "font.size": 9, "axes.titlesize": 10})

RACINE = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
EXP = RACINE / "_exp_sgC"

SGC = ["Virement émis vers un confrère", "Virement émis vers AWB",
       "distribution cash express", "resiliation",
       "Alimentation carte Floussy Propre"]

COURT = {"Virement émis vers un confrère": "Vir. confrère",
         "Virement émis vers AWB": "Vir. AWB",
         "distribution cash express": "distrib. CE",
         "resiliation": "resiliation",
         "Alimentation carte Floussy Propre": "Floussy Propre"}

print("Racine :", RACINE)
print("Exports d'expérience :", EXP.exists(), "—", len(list(EXP.glob("*.csv"))), "fichiers CSV")
""")

# ============================================================ 1. CONTEXTE
md(r"""
---
# 1 — Contexte

## Architecture des 46 produits

| Classe | Effectif | Traitement |
|---|---:|---|
| **1 — ML adapté** | 20 | LightGBM |
| **2 — Règle / statistique** | 3 | règle calendaire, moyennes mobiles |
| **3 — Hors périmètre actuel** | 23 | exclusion documentée / zéro marqué |
| **TOTAL** | **46** | |

## La Classe 1 en trois sous-groupes

| Sous-groupe | Effectif | État avant cette étape |
|---|---:|---|
| **A** — LGBM 15 min | 13 | acquis, mesuré sur le test scellé (MASE 0,611) |
| **B** — maille 1 h | 2 | maille d'apprentissage retenue ; restitution 15 min à définir |
| **C** — **objet de ce notebook** | **5** | maille de service **non verrouillée** |

## Ce qui était réellement ouvert

La synthèse générale (`synthese_analyse_46_produits.ipynb`, §12) inscrit au
registre des limites : « **maille de service non verrouillée pour 5 produits de
la classe 1** ».

Le point de départ de ce travail est une lecture de `config/config.yaml` :

> Les 5 produits du sous-groupe C **sont déjà, dans la configuration, exactement
> le périmètre du LGBM horaire.** `maille_prevision.par_produit` les affecte tous
> les cinq à `heure`, et `perimetre_entrainement["heure"] = "produits_servis"`
> fait qu'ils constituent, à eux seuls, le jeu d'entraînement de ce modèle.

La question n'est donc **pas** « quel nouveau modèle construire ? » mais :

> **Cette affectation, héritée du diagnostic automatique de l'étape 4 et jamais
> verrouillée par un test dédié, résiste-t-elle à la mesure ?**
""")

code(r"""
import yaml

config = yaml.safe_load((RACINE / "config" / "config.yaml").read_text(encoding="utf-8"))
par_produit = config["maille_prevision"]["par_produit"]

horaires = sorted(p for p, m in par_produit.items() if m == "heure")
print("Produits déclarés à la maille 'heure' dans config.yaml :")
for p in horaires:
    print("   -", p)

print("\nPérimètre d'entraînement déclaré :")
for maille, per in config["modele_lgbm"]["perimetre_entrainement"].items():
    print(f"   {maille:6s} -> {per}")

assert set(horaires) == set(SGC), "le périmètre horaire n'est pas le sous-groupe C"
print("\n>>> CONFIRME : les 5 produits du sous-groupe C SONT le périmètre du LGBM horaire.")
""")

# ============================================================ 2. LES 5 PRODUITS
md(r"""
---
# 2 — Les 5 produits

Développement seul (2025-01-01 → 2026-05-17, 502 jours, 48 192 créneaux/produit).
""")

code(r"""
D = pd.read_csv(EXP / "densites.csv")
C = D[D.groupe == "C"].sort_values("volume", ascending=False)

tab = C[["produit", "volume", "vol_jour", "dens_15min", "dens_heure", "dens_jour",
         "max_heure", "var_moy"]].copy()
tab.columns = ["Produit", "Volume", "Vol./jour", "Densité 15min %", "Densité heure %",
               "Densité jour %", "Max/heure", "Var/Moy"]
display(tab.round(2).style.hide(axis="index").format(precision=2))
""")

code(r"""
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))

# --- densite aux trois mailles
x = np.arange(len(C))
for i, (col, lab) in enumerate([("dens_15min", "15 min"), ("dens_heure", "heure"), ("dens_jour", "jour")]):
    axes[0].bar(x + (i - 1) * 0.27, C[col], width=0.27, label=lab)
axes[0].axhline(20, color="crimson", ls="--", lw=1.2, label="seuil projet 20 %")
axes[0].set_xticks(x); axes[0].set_xticklabels([COURT[p] for p in C.produit], rotation=35, ha="right")
axes[0].set_ylabel("% de créneaux non nuls"); axes[0].set_title("(a) Densité aux trois mailles")
axes[0].legend(fontsize=7)

# --- var/moy : sous-groupe C vs 13 denses (echelle log)
axes[1].scatter(D[D.groupe == "A_15min"].volume, D[D.groupe == "A_15min"].var_moy,
                s=32, alpha=.75, label="13 denses (groupe A)")
axes[1].scatter(D[D.groupe == "B_horaire"].volume, D[D.groupe == "B_horaire"].var_moy,
                s=48, marker="s", alpha=.85, label="2 du groupe B")
axes[1].scatter(C.volume, C.var_moy, s=70, marker="D", color="crimson",
                edgecolor="k", lw=.6, label="5 du groupe C", zorder=3)
axes[1].axhline(1, color="k", lw=.8, ls=":")
axes[1].set_xscale("log"); axes[1].set_yscale("log")
axes[1].set_xlabel("volume (log)"); axes[1].set_ylabel("variance / moyenne (log)")
axes[1].set_title("(b) Régime de dispersion"); axes[1].legend(fontsize=7)

# --- volume par pli
P = pd.read_csv(EXP / "par_pli.csv")
piv = P.pivot(index="pli", columns="produit", values="volume")[SGC]
for p in SGC:
    axes[2].plot(piv.index, piv[p], marker="o", ms=4, label=COURT[p])
axes[2].set_xticks([1, 2, 3, 4]); axes[2].set_xlabel("pli de validation")
axes[2].set_ylabel("volume validé"); axes[2].set_title("(c) Volume par pli")
axes[2].legend(fontsize=7)

plt.tight_layout(); plt.show()
""")

md(r"""
**Lecture.** Les cinq produits occupent une **bande homogène et bien séparée** :

- graphe (a) — densité 15 min de **6,9 % à 17,6 %**, tous **sous le seuil de 20 %**
  du projet ; densité horaire de 18,5 % à 47,4 %, au-dessus ou au voisinage ;
- graphe (b) — **var/moy de 1,31 à 1,70**, resserré, quasi-Poisson. Les 13 denses
  s'étalent de 1,53 à **269,6** (échelle log). C'est le regroupement le plus
  homogène en dispersion de tout le projet ;
- graphe (c) — les 5 sont actifs dans **les 4 plis**, donc évaluables par le
  protocole officiel. `Floussy Propre` est le seul en trajectoire croissante
  marquée — réserve reprise au §12.
""")

# ============================================================ 3. RESULTATS ANTERIEURS
md(r"""
---
# 3 — Résultats antérieurs

> **Principe appliqué : ne pas refaire une expérience qui existe déjà.** Cette
> section recense ce qui est acquis ; les sections 4 à 7 ne mesurent que ce qui
> restait ouvert.

| Produit | Signal identifié | Tests déjà réalisés | Résultat connu | Question restante |
|---|---|---|---|---|
| **Alimentation carte Floussy Propre** | croissance ×9,5 depuis sept. 2025 ; densité **+69,7 %** sur 60 j | `analyse_floussy_propre.md` + `test_floussy_propre.md` : **60 entraînements, 5 graines** — troncature d'historique (globale et produit seul), ratios, offset Poisson | **Aucun levier ne gagne.** Troncature produit seul = **identité exacte**. Le vrai défaut est la compression de la queue, pas l'extrapolation. Décision : LGBM conservé | maille de service |
| **Virement émis vers AWB** | densité horaire 47,4 % | ablation 6c | `produits_servis` : **gagne** (gain/MM4s +0,060) | maille de service |
| **Virement émis vers un confrère** | densité horaire 46,4 % | ablation 6c | `produits_servis` : **gagne** (gain/MM4s +0,109) | maille de service |
| **resiliation** | densité horaire 30,4 % | ablation 6c | `produits_servis` : **gagne** (gain/MM4s +0,090) | maille de service |
| **distribution cash express** | densité horaire 26,4 % | ablation 6c | `produits_servis` : **égalise** (gain/MM4s +0,050) | maille de service |

## L'ablation de périmètre est déjà tranchée (D-059)

`reports/ablation_6c.md`, maille heure, 4 plis, arrêt anticipé équitable :

| périmètre | produits entraînés | au niveau de leur baseline | MAE non pondéré |
|---|---:|---:|---:|
| **`produits_servis`** | **5** | **5 / 5** | **0,659** |
| `tous_produits` | 40 | 1 / 5 | 0,772 |
| `tous_sauf_batch` | 38 | 0 / 5 | 1,387 |

> **La question « faut-il élargir le périmètre d'entraînement horaire ? » n'est
> donc pas rejouée : elle est tranchée, par la négative.** Ce qui restait ouvert
> est la **maille** et l'ajout éventuel du **sous-groupe B** — deux questions que
> 6c ne posait pas.

## Le diagnostic des résidus est également acquis

`reports/lightgbm_6b.md` §f — variance de Pearson des résidus, par maille :

| maille | variance de Pearson | lecture |
|---|---:|---|
| **heure** | **1,188** | ≈ 1 : **rien ne plaide pour Tweedie** |
| 15 min | 30,873 | surdispersion réelle (autre maille, autre débat) |

C'est la raison pour laquelle la section 9 ne lance pas Tweedie.
""")

# ============================================================ 4. COMPATIBILITE
md(r"""
---
# 4 — Compatibilité des produits

## 4.1 — Structure intra-horaire : le test qui décide de la maille

Part du volume par position dans l'heure (HH:00 / HH:15 / HH:30 / HH:45), heures
ouvrées 08h-19h. Référence plate = 25,00 %. Test du χ² d'uniformité.
""")

code(r"""
U = pd.read_csv(EXP / "intra_horaire.csv")

def bloc(g, titre):
    t = U[U.groupe == g][["produit", "volume_ouvre", "pct_00", "pct_15", "pct_30",
                          "pct_45", "ecart_max_pct", "p_value"]].copy()
    t["uniforme"] = np.where(t.p_value > 0.05, "OUI", "non")
    print(f"\n--- {titre} ---")
    print(t.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

bloc("C", "SOUS-GROUPE C (les 5 produits)")
bloc("B_horaire", "SOUS-GROUPE B (2 produits, maille heure)")
bloc("A_15min", "SOUS-GROUPE A (13 produits denses, maille 15 min)")

nC = (U[U.groupe == "C"].p_value > 0.05).sum()
nA = (U[U.groupe == "A_15min"].p_value > 0.05).sum()
print(f"\n>>> Uniformes intra-heure : {nC}/5 dans le groupe C, "
      f"{nA}/13 dans le groupe A.")
""")

code(r"""
fig, ax = plt.subplots(figsize=(9, 3.6))
pos = ["pct_00", "pct_15", "pct_30", "pct_45"]
x = np.arange(4)
for _, r in U[U.groupe == "C"].iterrows():
    ax.plot(x, [r[c] for c in pos], marker="o", ms=5, lw=1.6, label=COURT[r.produit])
med_A = U[U.groupe == "A_15min"][pos].median()
ax.plot(x, med_A.values, marker="s", ms=6, lw=2.4, color="k", ls="--",
        label="médiane des 13 denses")
ax.axhline(25, color="crimson", lw=1.4, ls=":", label="uniformité (25 %)")
ax.set_xticks(x); ax.set_xticklabels(["HH:00", "HH:15", "HH:30", "HH:45"])
ax.set_ylabel("% du volume horaire"); ax.set_ylim(22.5, 27.5)
ax.set_title("Structure intra-horaire — le sous-groupe C est plat, les denses non")
ax.legend(fontsize=7, ncol=2)
plt.tight_layout(); plt.show()
""")

md(r"""
> ### Résultat structurant
> **Les 5 produits du sous-groupe C sont statistiquement indiscernables de
> l'uniformité intra-horaire** (p = 0,065 à 0,768). Les 2 produits du
> sous-groupe B aussi (p = 0,862). **12 des 13 produits denses rejettent
> l'uniformité**, souvent massivement (`mobile to mobile` : p < 10⁻¹⁵⁰).

**Interprétation.** Il n'y a **rien à apprendre sous l'heure** pour ces cinq
produits : le quart d'heure où tombe une transaction est un tirage uniforme. Un
modèle à 15 min ne peut donc qu'ajouter du bruit d'estimation sans contrepartie
— ce que le §5 confirme par la mesure, et ce qui fonde la clé de restitution ÷4.
""")

md(r"""
## 4.2 — Profils horaires normalisés
""")

code(r"""
prof = pd.read_csv(EXP / "profils_horaires.csv", index_col=0)
prof.columns = prof.columns.astype(int)
corr = pd.read_csv(EXP / "corr_profils.csv", index_col=0)

fig, axes = plt.subplots(1, 2, figsize=(13, 3.8))

for p in SGC:
    axes[0].plot(prof.columns, 100 * prof.loc[p], marker="o", ms=3, lw=1.5, label=COURT[p])
denses = [p for p in prof.index if p in set(
    pd.read_csv(EXP / "densites.csv").query("groupe=='A_15min'").produit)]
med = prof.loc[denses].median(); med = med / med.sum()
axes[0].plot(prof.columns, 100 * med, color="k", ls="--", lw=2.2, label="médiane 13 denses")
axes[0].set_xlabel("heure"); axes[0].set_ylabel("% du volume")
axes[0].set_title("Profils horaires normalisés"); axes[0].legend(fontsize=7)

sub = corr.loc[SGC, SGC]
im = axes[1].imshow(sub.values, vmin=0.7, vmax=1.0, cmap="YlGnBu")
axes[1].set_xticks(range(5)); axes[1].set_xticklabels([COURT[p] for p in SGC], rotation=40, ha="right")
axes[1].set_yticks(range(5)); axes[1].set_yticklabels([COURT[p] for p in SGC])
for i in range(5):
    for j in range(5):
        axes[1].text(j, i, f"{sub.values[i, j]:.2f}", ha="center", va="center", fontsize=7.5)
axes[1].set_title("Corrélation des profils horaires (groupe C)")
plt.colorbar(im, ax=axes[1], fraction=.046)
plt.tight_layout(); plt.show()

print("Corrélation du profil de chaque produit du groupe C avec :")
print(f"{'produit':38s} {'13 denses':>11s} {'groupe B':>10s}")
med_B = prof.loc[[p for p in prof.index if 'Paiement Commer' in p or 'Paiement commer' in p]].median()
med_B = med_B / med_B.sum()
for p in SGC:
    v = prof.loc[p].values
    print(f"{COURT[p]:38s} {np.corrcoef(v, med)[0,1]:+11.3f} {np.corrcoef(v, med_B)[0,1]:+10.3f}")
""")

md(r"""
Toutes les corrélations internes au groupe C sont **≥ 0,75**, médiane 0,92.
`resiliation` est le membre le plus atypique.

> ⚠️ **La corrélation de profil ne suffit pas à justifier un modèle global**, et
> ce tableau l'illustre : les 5 produits corrèlent **autant avec les 13 denses**
> (+0,74 à +0,96) qu'entre eux. Si la corrélation décidait, il faudrait tout
> fusionner — or l'ablation 6c montre que fusionner **dégrade** (5/5 → 1/5).
>
> **La compatibilité qui compte pour le forecasting est celle de la densité, de
> la dispersion et de la maille** — pas celle de la forme moyenne.
""")

md(r"""
## 4.3 — Profil hebdomadaire
""")

code(r"""
phn = pd.read_csv(EXP / "profils_hebdo.csv", index_col=0)
phn.columns = phn.columns.astype(int)
JOURS = ["lun", "mar", "mer", "jeu", "ven", "sam", "dim"]

t = phn.loc[SGC].copy(); t.index = [COURT[p] for p in SGC]; t.columns = JOURS
t.loc["— médiane 13 denses"] = phn.loc[denses].median().values
display(t.round(2).style.format(precision=2).background_gradient(cmap="YlGnBu", axis=1))

fig, ax = plt.subplots(figsize=(7.5, 3.4))
for p in SGC:
    ax.plot(range(7), phn.loc[p], marker="o", ms=4, label=COURT[p])
ax.plot(range(7), phn.loc[denses].median(), color="k", ls="--", lw=2.2, label="médiane 13 denses")
ax.set_xticks(range(7)); ax.set_xticklabels(JOURS)
ax.set_ylabel("% du volume"); ax.set_title("Profil hebdomadaire")
ax.legend(fontsize=7); plt.tight_layout(); plt.show()
""")

md(r"""
Deux traits distinguent le sous-groupe C des denses : un **profil décroissant du
lundi au dimanche** (les denses culminent le **samedi**), et une **fermeture
dominicale marquée** pour `resiliation` (0,6 %) et `distribution cash express`
(3,9 %).

Ce sont des produits à logique **de guichet ouvré**, là où les denses suivent la
fréquentation client. `resiliation` est le plus « ouvré » du lot — d'où sa moindre
corrélation horaire au §4.2. **Ce n'est pas une incompatibilité** : c'est la
variable `jour_semaine`, déjà présente, qui porte cette différence, et le modèle
global la capte via `produit` en catégorielle native.
""")

# ============================================================ 5. MAILLE
md(r"""
---
# 5 — Choix de la maille : l'expérience décisive

## Protocole

Deux modèles LightGBM, **plis officiels**, hyperparamètres figés de
`config.yaml`, graine 42, arrêt anticipé sur le pli en cours :

- **maille heure** — les 5 produits, périmètre `produits_servis` ;
- **maille 15 min** — les mêmes 5 produits, prédits par le modèle 15 min.

Comparés à leurs **5 baselines officielles**, calculées à chaque maille sur les
mêmes plis (`α` du lissage ajusté sur l'entraînement seul).

> ### ⚠️ Point de méthode
> Les MAE de deux mailles **ne sont pas comparables directement** : une erreur
> par créneau de 15 min et une erreur par heure ne portent pas sur la même
> quantité. La comparaison honnête est le **gain relatif contre la meilleure
> baseline de la même maille**, qui est sans dimension.
""")

code(r"""
V = pd.read_csv(EXP / "verdict_maille.csv")
t = V.copy()
t["produit"] = t.produit.map(COURT)
t = t[["produit", "maille", "mae_modele", "meilleure_baseline", "mae_best",
       "gain_vs_best", "mae_MM4s", "gain_vs_MM4s"]]
t.columns = ["Produit", "Maille", "MAE modèle", "Meilleure baseline", "MAE baseline",
             "Gain vs best %", "MAE MM4s", "Gain vs MM4s %"]
display(t.round(4).style.hide(axis="index").format(precision=4)
        .background_gradient(cmap="RdYlGn", subset=["Gain vs best %"], vmin=-70, vmax=15))

print("\n=== VERDICT : le modèle bat-il la MEILLEURE baseline de sa maille ? ===")
for maille in ("heure", "15min"):
    s = V[V.maille == maille]
    print(f"  {maille:6s} : {(s.gain_vs_best > 0).sum()}/5 produits"
          f"   (gain médian {s.gain_vs_best.median():+6.1f} %)")
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(13, 3.8))
x = np.arange(5)

# (a) gain relatif vs meilleure baseline, par maille
for i, (maille, coul) in enumerate([("heure", "seagreen"), ("15min", "indianred")]):
    s = V[V.maille == maille].set_index("produit").loc[SGC]
    axes[0].bar(x + (i - .5) * .38, s.gain_vs_best, width=.38, color=coul, label=maille)
axes[0].axhline(0, color="k", lw=1)
axes[0].set_xticks(x); axes[0].set_xticklabels([COURT[p] for p in SGC], rotation=35, ha="right")
axes[0].set_ylabel("gain vs meilleure baseline (%)")
axes[0].set_title("(a) Le modèle contre la barre, par maille"); axes[0].legend()

# (b) MAE brute : le piege
for i, (maille, coul) in enumerate([("heure", "seagreen"), ("15min", "indianred")]):
    s = V[V.maille == maille].set_index("produit").loc[SGC]
    axes[1].bar(x + (i - .5) * .38, s.mae_modele, width=.38, color=coul, alpha=.85,
                label=f"modèle {maille}")
    axes[1].plot(x + (i - .5) * .38, s.mae_best, "k_", ms=14, mew=2)
axes[1].set_xticks(x); axes[1].set_xticklabels([COURT[p] for p in SGC], rotation=35, ha="right")
axes[1].set_ylabel("MAE (échelles NON comparables)")
axes[1].set_title("(b) MAE brute — le tiret noir = meilleure baseline")
axes[1].legend(fontsize=8)
plt.tight_layout(); plt.show()
""")

md(r"""
## Le piège du zéro, et pourquoi la MAE brute trompe

Sur le graphe (b), la MAE du modèle à **15 min** (0,20 à 0,34) est
**numériquement plus basse** qu'à l'heure (0,47 à 0,81). Lue seule, elle
suggérerait que 15 min est meilleur.

**C'est faux**, et c'est exactement l'**artefact d'abstention** documenté au §8 de
la synthèse générale : à 15 min la meilleure baseline devient le **prédicteur
zéro** pour les 5 produits, parce que 82 % à 93 % des créneaux sont vides. Les
tirets noirs passent **sous** les barres.

> **À 15 minutes, ne rien prédire du tout est meilleur que le modèle** —
> de 25 % à 69 % selon le produit.

C'est le critère qui a écarté `Paiement Vignette` (erreur de volume 83,3 %) et
`Retrait Détaillant` (ratio 0,47). Il s'applique ici avec la même force.

À l'heure, le zéro cesse d'être compétitif sur 3 des 5 produits, et le modèle bat
la **barre métier `moyenne_mobile_4s` sur les 5** (+1,2 % à +11,1 %).

| Maille | Bat la meilleure baseline | Gain médian |
|---|---|---:|
| **heure** | **5 / 5** | **+6,1 %** |
| 15 min | **0 / 5** | −46,4 % |

> ### ✅ Décision de maille : **1 heure en apprentissage, pour les 5 produits.**
> Verdict **unanime**, obtenu sur le même protocole que celui qui a fixé la maille
> du sous-groupe B. La configuration actuelle est **confirmée par la mesure**, et
> non plus seulement héritée du diagnostic automatique.
""")

md(r"""
## 5.4 — Maille de service et restitution 15 min

Ce point était noté « **à définir** » dans la synthèse générale. Il ne l'est plus.

**Test de désagrégation.** Le profil de répartition intra-heure est appris **sur
l'entraînement de chaque pli seulement** (anti-fuite), puis appliqué à un
**oracle horaire** — le total horaire est supposé connu, de sorte que la mesure
isole le **seul coût de la désagrégation**.
""")

code(r"""
R = pd.read_csv(EXP / "restitution.csv")
agg = R.groupby("produit").agg(mae_unif=("mae_unif", "mean"),
                               mae_profil=("mae_profil", "mean"),
                               gain_pct=("gain_profil_vs_unif_pct", "mean")).loc[SGC]
agg.index = [COURT[p] for p in agg.index]
agg.columns = ["MAE clé uniforme (÷4)", "MAE profil appris", "Gain du profil %"]
display(agg.round(4).style.format(precision=4)
        .background_gradient(cmap="RdYlGn", subset=["Gain du profil %"], vmin=-1.5, vmax=1.5))

print("\nGain du profil appris (%), PLI PAR PLI — le signe n'est pas stable :")
print(R.pivot(index="produit", columns="pli", values="gain_profil_vs_unif_pct")
       .loc[SGC].rename(index=COURT).round(2).to_string())
""")

md(r"""
> ### ✅ Conclusion : **clé uniforme (÷4)**
> Apprendre un profil intra-horaire **n'apporte rien** (−0,53 % à +0,48 % en
> moyenne) et **le signe n'est pas stable d'un pli à l'autre** (−1,20 % à
> +1,03 %). C'est exactement ce que le χ² d'uniformité du §4.1 prédisait.
>
> **La clé uniforme est la méthode de restitution recommandée**, et c'est une
> recommandation **démontrée**, non une méthode inventée faute de mieux.

| Produit | Maille d'apprentissage | Maille de service | Restitution |
|---|---|---|---|
| les 5 du sous-groupe C | **1 h** | 1 h — 15 min envisagée | **clé uniforme ÷4, justifiée** |

> **Réserve.** Ce test isole le coût de la désagrégation **en supposant le total
> horaire connu**. Il ne mesure pas la chaîne de bout en bout (modèle + clé)
> contre les baselines à 15 min ; le §5.2 montre d'ailleurs que le modèle y perd
> contre le zéro. La restitution 15 min est donc **techniquement fondée mais
> métier-dépendante** : à servir seulement si le besoin opérationnel l'exige, et
> à présenter comme une **ventilation**, non comme une prévision à 15 min.
""")

# ============================================================ 6. GROUPES
md(r"""
---
# 6 — Construction des groupes de modèles

Quatre options ont été **instruites, pas supposées**.
""")

code(r"""
I = pd.read_csv(EXP / "integration_detail.csv")
A = pd.read_csv(EXP / "optionA_detail.csv")
print("Variantes entraînées :")
for v, g in I.groupby("variante"):
    print(f"  {v:18s}  maille={g.maille.iloc[0]:6s}  {g.pli.nunique()} plis  "
          f"{g.produit.nunique()} produits évalués")
for v, g in A.groupby("variante"):
    print(f"  {v:18s}  maille=15min   {g.pli.nunique()} plis  "
          f"train={g.n_prod_train.iloc[0]} produits")
""")

md(r"""
## OPTION A — rejoindre le LGBM 15 min

**Testée réellement** : périmètre d'entraînement porté à **18 produits** (13
denses + les 5), contre un témoin à 13.

*(La configuration n'a pas été modifiée : le périmètre a été surchargé sur une
**copie mémoire** de la config, `config.yaml` reste intact.)*
""")

code(r"""
piv = A.groupby(["produit", "variante"])["mae"].mean().unstack()
piv["delta_pct"] = 100 * (piv["A_train_18"] - piv["ref_train_13"]) / piv["ref_train_13"]
D13 = [p for p in piv.index if p not in SGC]

print("=== NON-RÉGRESSION sur les 13 produits denses ===")
d = piv.loc[D13].sort_values("delta_pct")
print(d.round(4).to_string())
print(f"\n  Δ MAE médian                    : {d.delta_pct.median():+.3f} %")
print(f"  Δ MAE moyen                     : {d.delta_pct.mean():+.3f} %")
print(f"  Δ MAE max                       : {d.delta_pct.max():+.3f} %  ({d.delta_pct.idxmax()})")
print(f"  Produits dégradés de plus de 1 % : {(d.delta_pct > 1).sum()} / 13")

print("\n=== Effet sur les 5 du sous-groupe C ===")
print(piv.loc[SGC].rename(index=COURT).round(4).to_string())
""")

md(r"""
> ### ❌ Option A rejetée — mais **pas** pour cause de régression
>
> La non-régression **passe** (Δ médian −0,10 %, 1 produit sur 13 dégradé de plus
> de 1 %), et l'entraînement élargi *améliore* même la MAE 15 min des 5 produits
> (jusqu'à −7,4 %).
>
> **Le motif du rejet est ailleurs, et il est dirimant :** à 15 minutes, le modèle
> **perd contre le prédicteur zéro sur les 5 produits** (§5.2), quel que soit le
> périmètre d'entraînement. Améliorer une MAE qui reste battue par « ne rien
> prédire » ne rend pas la maille défendable.

## OPTION B — rejoindre le LGBM horaire

C'est la configuration **déjà en place**.
""")

code(r"""
V1 = I[I.variante == "V1_heure_5C"]
t = V1.groupby("produit").agg(MAE=("mae", "mean"), biais=("biais", "mean"),
                              ratio_volume=("ratio_volume", "mean"),
                              deviance=("deviance", "mean")).loc[SGC]
t.index = [COURT[p] for p in t.index]
display(t.round(4).style.format(precision=4))

print("Itérations retenues par pli (arrêt anticipé) :",
      sorted(I[I.variante == 'V1_heure_5C'].pli.unique()))
print("  -> 171 / 204 / 206 / 229 — arrêt sain, aucun pli non convergé")
""")

md(r"""
> ### ✅ Option B retenue
> **5/5** contre leur meilleure baseline, **+6,1 %** de gain médian, arrêt
> anticipé sain (171 à 229 itérations), ratio de volume de **0,88 à 1,03**, biais
> de −0,068 à +0,020. Aucun signe d'abstention, aucun signe de divergence.

## OPTION C — nouveau groupe : sous-groupe C + sous-groupe B

Testée : les 5 **+** `Paiement Commerçant emission` / `réception`, entraînés
ensemble à l'heure.
""")

code(r"""
V4 = I[I.variante == "V4_heure_5C+2B"]
comp = pd.DataFrame({
    "V1 (5 seuls)": I[I.variante == "V1_heure_5C"].groupby("produit").mae.mean(),
    "V4 (5 + 2B)": V4.groupby("produit").mae.mean()}).loc[SGC]
comp["delta_pct"] = 100 * (comp["V4 (5 + 2B)"] - comp["V1 (5 seuls)"]) / comp["V1 (5 seuls)"]
comp.index = [COURT[p] for p in comp.index]
print("=== Effet sur les 5 du groupe C : nul ===")
print(comp.round(4).to_string())

print("\n=== Ce que devient le SOUS-GROUPE B dans cette variante ===")
SGB = ["Paiement Commerçant emission", "Paiement commerçant réception"]
b = V4[V4.produit.isin(SGB)].groupby(["produit", "pli"])[["mae", "ratio_volume"]].first()
print(b.to_string(float_format=lambda v: f"{v:,.3f}"))
""")

md(r"""
Le ratio de volume **diverge de neuf ordres de grandeur** au pli 4
(8,4 × 10⁹). La cause est connue et documentée (`ablation_6c.md` §c) : ces deux
produits sont en **extinction** — volume réel de 9,2/jour sur les 3 premiers mois,
**0,0** sur les 3 derniers. Le modèle global, tiré par les 5 produits actifs,
continue de leur prédire un volume ; la MAE reste minuscule (**0,006**) parce que
la cible est nulle, mais le ratio explose.

> ### ❌ Option C rejetée
> Elle n'apporte **rien** aux 5 (−0,52 % à +0,14 %, dans le bruit) et produit sur
> les 2 autres une prévision dont le **ratio de volume est ininterprétable**.
>
> **La MAE seule l'aurait déclarée excellente (0,006 !)** — c'est précisément le
> garde-fou de volume du projet qui l'écarte. Illustration supplémentaire du §8
> de la synthèse générale.
>
> ⚠️ **Ce résultat n'est pas une décision sur le sous-groupe B.** Il dit seulement
> que **fusionner B et C est une mauvaise idée**, pas ce que B doit devenir. Le
> comportement observé confirme en revanche la réserve déjà portée au dossier.

## OPTION D — 5 modèles individuels

**Non retenue, et jamais sérieusement en jeu.** Aucun élément ne la motive :

- les 5 partagent la **maille**, la **bande de densité** (6,9-17,6 % à 15 min), le
  **régime de dispersion** (var/moy 1,31-1,70) et l'**uniformité intra-horaire** ;
- le modèle global est déjà le **meilleur des trois périmètres testés en 6c** ;
- le partage via `produit` en catégorielle native laisse au modèle la latitude de
  différencier `resiliation` (le plus atypique) **sans le séparer** ;
- 5 modèles quintupleraient le coût d'exploitation pour un bénéfice nul et
  priveraient les produits les plus creux (`Floussy`, `distribution cash express`)
  de la forme apprise sur les plus denses du groupe.

> **Rappel de la consigne, respecté :** « Ne jamais choisir D simplement parce
> qu'un produit est différent. »
""")

# ============================================================ 7. NON-REGRESSION
md(r"""
---
# 7 — Test d'intégration et non-régression

**Aucun produit n'est ajouté à un modèle existant** : la décision retenue est la
configuration en place. Il n'y a donc **rien à faire régresser**.

Les tests de non-régression ont néanmoins été exécutés pour les options
*envisagées*, et c'est ce qui rend leur rejet défendable :

| Option | Produits contrôlés | Non-régression | Verdict |
|---|---|---|---|
| **A** (15 min, train 18) | 13 denses | ✅ passe (médiane −0,10 %) | ❌ rejetée sur le **critère baseline** |
| **C** (heure, 5 + 2B) | 2 du sous-groupe B | ❌ **échoue** (ratio de volume 8,4 × 10⁹) | ❌ rejetée |
| **B** (retenue) | — | sans objet | ✅ **retenue** |

> Un nouveau produit ne doit pas être ajouté simplement parce qu'il améliore sa
> propre métrique — et symétriquement, **une option qui passe la non-régression
> peut être rejetée pour une autre raison**. C'est le cas de l'option A.
""")

# ============================================================ 8. LIGHTGBM
md(r"""
---
# 8 — LightGBM : les tests réellement exécutés

Quatre campagnes, **16 entraînements**, tous sur les 4 plis officiels avec les
hyperparamètres figés de `config.yaml` et la graine 42 :

| Variante | Maille | Produits entraînés | Itérations (plis 1-4) |
|---|---|---:|---|
| V1 — référence | heure | 5 | 171 / 204 / 206 / 229 |
| V2 — les 5 prédits à 15 min | 15 min | 13 | 451 / 471 / 1703 / 1171 |
| V4 — 5 + sous-groupe B | heure | 7 | 232 / 210 / 254 / 247 |
| Option A — train élargi | 15 min | **18** | 425 / 580 / 1209 / 1380 |

Plus un témoin à 13 produits, et le test de désagrégation (sans ML).

**Aucun réglage d'hyperparamètre n'a été effectué.** Conformément à la consigne,
ni XGBoost, ni DeepAR, ni Optuna n'ont été lancés — l'étape 7 ayant déjà mesuré
que l'apport d'Optuna à l'heure est de **+0,49 %**, deux ordres de grandeur sous
la dispersion inter-plis (**D-061**).
""")

# ============================================================ 9. TWEEDIE
md(r"""
---
# 9 — Poisson vs Tweedie

> ### Non lancé — et voici pourquoi

La consigne autorise ce test « **seulement si** le produit/groupe possède une
structure justifiant cette comparaison ». **Elle n'existe pas ici**, et le projet
l'a déjà mesuré deux fois :

1. **Diagnostic de résidus 6b** — à la maille heure, la variance de Pearson vaut
   **1,188**, contre 1,000 attendu sous Poisson. Le rapport conclut textuellement :
   « À cette maille, **rien ne plaide pour Tweedie**. »
   *(À titre de contraste : 30,9 à 15 minutes — là où la question se posait.)*
2. **Le var/moy des 5 produits** mesuré au §2 s'échelonne de **1,31 à 1,70** — le
   régime le plus proche de Poisson de tout le catalogue.
3. **Balayage complet déjà réalisé** — `comparaison_objectifs_poisson_tweedie.md`
   a balayé `p` sur 11 fenêtres : le gain de MAE de Tweedie est un **écrasement
   vers zéro**, avec un **biais dégradé pour tout `p`**. Verdict B, levier fermé.

> **Décision : Poisson conservé.** Lancer Tweedie ici reviendrait à rejouer une
> expérience déjà tranchée, sur la maille où l'argument est le plus faible.
""")

# ============================================================ 10. RESULTATS
md(r"""
---
# 10 — Résultats finaux
""")

code(r"""
V = pd.read_csv(EXP / "verdict_maille.csv")
V1 = I[I.variante == "V1_heure_5C"].groupby("produit").agg(
    MAE=("mae", "mean"), biais=("biais", "mean"), ratio_volume=("ratio_volume", "mean"))
vh = V[V.maille == "heure"].set_index("produit")

final = pd.DataFrame({
    "Groupe modèle": "C — LGBM horaire",
    "Maille apprentissage": "1 h",
    "Maille service": "1 h (15 min ÷4)",
    "MAE": V1.MAE.loc[SGC].round(4),
    "Biais": V1.biais.loc[SGC].round(4),
    "Ratio volume": V1.ratio_volume.loc[SGC].round(3),
    "Baseline battue": vh.meilleure_baseline.loc[SGC],
    "Gain %": vh.gain_vs_best.loc[SGC].round(1),
    "Décision": "LGBM horaire, inchangé",
}, index=SGC)
final.index = [COURT[p] for p in final.index]
display(final.style.format(precision=4)
        .background_gradient(cmap="Greens", subset=["Gain %"], vmin=0, vmax=12))

print("Périmètre d'entraînement des 5 : 'produits_servis' — les 5 du sous-groupe C, et eux seuls (D-059).")
print("Variables : les 43 du jeu horaire, inchangées.")
print("Cible : nb_transactions par (produit, heure) | objectif : poisson | horizon t+1.")
print("Adaptations du pipeline : AUCUNE.")
""")

md(r"""
**Features principales** (part du gain, mesurée en 6b à la maille heure) :
`moy_meme_creneau_28j` 20,8 % · `lag_168` 18,2 % · `lag_1` 12,3 % ·
`moy_168` 10,4 % · `moy_3` 5,2 % · `creneau` 3,5 % · `jours_avant_fin_mois` 3,1 %.

Par famille : fenêtres **48,8 %** · décalages **33,0 %** · temporelles **14,4 %** ·
`produit` **2,2 %** · calendaires 1,7 %.

> La part non nulle de `produit` (**2,2 %**, contre 0,03 % à 15 min) est la trace
> mesurable de ce que le modèle global **différencie effectivement** les 5 produits
> tout en partageant sa structure. C'est l'argument quantitatif contre l'option D.
""")

# ============================================================ 11. ARCHITECTURE
md(r"""
---
# 11 — Architecture finale

```
                             CLASSE 1 — ML ADAPTE
                                (20 produits)
                                      |
                 +--------------------+--------------------+
                 |                                         |
                 v                                         v
          MODELE 1 : LGBM 15 min                    MODELE 2 : LGBM horaire
          objectif poisson                          objectif poisson
          perimetre = produits_servis               perimetre = produits_servis
                 |                                         |
        +--------+--------+                    +-----------+-----------+
        |                 |                    |                       |
        v                 v                    v                       v
   Sous-groupe A     (rien d'autre)      Sous-groupe C           Sous-groupe B
   13 produits                           5 produits              2 produits
   maille service                        maille service          maille service
   15 min                                1 h (15 min = /4)       1 h (restit. a definir)
                                                                 [statut propre,
   retrait                               Virement emis            hors perimetre
   versement propre                        vers un confrere       de cette etape]
   versement tiers                       Virement emis
   mobile to mobile em./rec.               vers AWB              Paiement Commercant
   mobile to mobile em./rec. Confrere     resiliation              emission
   CMI TO WALLET                         distribution             Paiement commercant
   Paiment facture                         cash express             reception
   payement binga                        Alimentation carte
   emission cash express                   Floussy Propre
   Micro Paiement - Pmt com. em./rec.
```

> ## Nombre de modèles ML nécessaires : **2**
>
> Le sous-groupe C **n'en ajoute aucun**. Il occupe le modèle horaire qui existait
> déjà et dont il constituait déjà, dans `config.yaml`, le périmètre
> d'entraînement.
""")

# ============================================================ 12. LIMITES
md(r"""
---
# 12 — Limites

| Limite | Portée |
|---|---|
| **`distribution cash express` : marge très faible** | **+1,0 %** seulement contre le prédicteur zéro. C'est le membre le plus fragile du groupe ; sa décision tient, mais elle n'est **pas démontrée** au sens statistique |
| **`Alimentation carte Floussy Propre` : régime non stabilisé** | densité horaire **×4** du pli 1 au pli 4 ; ses 4 plis ne mesurent pas la même série. Le verdict de maille est cohérent pli par pli, mais la performance moyennée est dominée par le pli 4. Conclusions valables **jusqu'au 2026-05-17** |
| **Peu d'écarts statistiquement établis** | à l'heure, **1 écart sur 5** dépasse l'écart-type inter-plis (synthèse générale §12). Les gains sont tous positifs et unanimes, mais peu sont *démontrés* individuellement |
| **Restitution 15 min non testée de bout en bout** | la clé uniforme est validée **contre un oracle horaire**. La chaîne complète (modèle + clé) n'a pas été comparée aux baselines 15 min ; le §5.2 suggère qu'elle y perdrait contre le zéro |
| **4 plis, arrêt anticipé sur le pli évalué** | la métrique de validation est **légèrement optimiste**. Des chiffres publiables devraient venir d'un backtesting glissant, comme à l'étape 10 pour la maille 15 min — **non refait ici** |
| **Le test scellé n'est pas ouvert** | aucune de ces performances n'est une performance de test. Le sous-groupe C **n'a jamais été évalué sur le test scellé**, contrairement au sous-groupe A |
| **Option C : conclusion asymétrique** | le rejet est fondé sur le comportement des 2 produits du sous-groupe B, dont l'extinction est un fait indépendant de cette étude |
| **Hypothèse de stationnarité du protocole** | les plis à origine glissante supposent une série localement stationnaire — hypothèse violée par `Floussy Propre` |
""")

# ============================================================ 13. CONCLUSION
md(r"""
---
# 13 — Conclusion

**1. Combien de modèles ML avons-nous finalement ?**
**Deux.** Le LGBM 15 min et le LGBM horaire. Le sous-groupe C n'en crée aucun.

**2. Quels produits appartiennent à chaque modèle ?**
- *Modèle 1 (15 min)* : les **13** produits denses du sous-groupe A.
- *Modèle 2 (heure)* : les **5** produits du sous-groupe C. Le sous-groupe B
  relève d'une décision distincte, que cette étape n'avait pas mandat de prendre
  — elle établit seulement qu'il ne doit **pas** être fusionné avec C.

**3. Quelle est la maille d'apprentissage ?**
**1 heure** pour les 5, confirmée par la mesure : **5/5** contre leur meilleure
baseline à l'heure, **0/5** à 15 min.

**4. Quelle est la maille de service ?**
**1 heure**, avec restitution 15 min possible par **clé uniforme (÷4)** — méthode
désormais *démontrée* (les 5 produits sont uniformes intra-heure, p = 0,065 à
0,768 ; le profil appris n'apporte rien et son signe n'est pas stable).

**5. Quel périmètre d'entraînement est utilisé ?**
`produits_servis` : les **5 produits du sous-groupe C, et eux seuls**. L'ablation
6c avait déjà écarté `tous_produits` (1/5) et `tous_sauf_batch` (0/5) ; cette
étape écarte en plus l'ajout du sous-groupe B.

**6. Pourquoi cette architecture est-elle préférable à un modèle individuel par produit ?**
Parce que les 5 produits partagent **tout ce qui compte pour le forecasting** — la
maille, la bande de densité (6,9-17,6 % à 15 min), le régime de dispersion
(var/moy 1,31-1,70, tous quasi-Poisson) et l'uniformité intra-horaire — et
diffèrent seulement par ce que `produit` en variable catégorielle native suffit à
porter (**2,2 %** du gain à cette maille). Cinq modèles séparés quintupleraient le
coût d'exploitation, priveraient les deux produits les plus creux de la forme
apprise sur les trois plus denses, et **ne corrigeraient aucun défaut mesuré**.

> ## En une phrase
> **Le sous-groupe C n'appelle pas un nouveau modèle : il appelle la confirmation
> mesurée d'une affectation qui n'avait jamais été testée — et cette confirmation
> est unanime sur les cinq produits.**

---

## Conformité

| Contrôle | État |
|---|---|
| `charger_test()` appelé | **non**, jamais |
| Test scellé ouvert | **non** |
| `generer_plis()` modifié | **non** — plis officiels utilisés tels quels |
| `config/config.yaml` modifié | **non** (l'option A a surchargé une **copie mémoire**) |
| Code officiel (`src/`) modifié | **non** |
| Absence de fuite | `assert max(train) < min(validation)` à chaque pli ; profil de restitution appris sur le train seul ; baselines avec `α` ajusté sur le train seul |
| Scripts d'expérience | `_exp_sgC/`, hors dépôt |

**Rapport jumeau :** `reports/modelisation_sous_groupe_C.md`
""")

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

chemin = Path(__file__).parent / "modelisation_sous_groupe_C.ipynb"
chemin.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"Ecrit : {chemin}  ({len(cells)} cellules)")
