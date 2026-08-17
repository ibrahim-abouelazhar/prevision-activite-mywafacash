"""Génère notebooks/10_modele_final_15min.ipynb (notebook de synthèse, lecture seule)."""
import json
from pathlib import Path

cells = []


def md(source):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": source.strip("\n").splitlines(keepends=True)})


def code(source):
    cells.append({
        "cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
        "source": source.strip("\n").splitlines(keepends=True),
    })


# ---------------------------------------------------------------- Titre
md(r"""
# Modèle final 15 minutes — synthèse

**Stage PFA — prévision de l'activité MyWafacash multi-produits**

Ce notebook est un **document de synthèse**. Il ne réentraîne rien, ne relance
aucune expérience et ne recalcule aucune métrique sur le jeu de test : il se
contente de **lire les artefacts déjà produits** par le pipeline du projet
(modèle sauvegardé, métadonnées d'entraînement, CSV d'évaluation, rapports).

Il s'adresse à un lecteur qui découvre le projet, et raconte l'histoire complète :
du problème posé jusqu'aux performances finales et aux limites du modèle.

| | |
|---|---|
| Modèle | `models/final_15min.txt` |
| Métadonnées | `models/final_15min_metadonnees.json` |
| Évaluation finale | `data/processed/evaluation_finale_*.csv` — `reports/evaluation_finale_15min.md` |
| Backtesting | `data/processed/backtest_synthese.csv` — `reports/backtest_objectifs_10.md` |
| Choix des itérations | `data/processed/iterations_candidats.csv` — `reports/iterations_finales_10.md` |
""")

code(r"""
from pathlib import Path
import json

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

RACINE = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
PROCESSED = RACINE / "data" / "processed"
MODELS = RACINE / "models"

pd.set_option("display.max_columns", 50)
pd.set_option("display.width", 160)
plt.rcParams.update({
    "figure.figsize": (10, 4.5),
    "figure.dpi": 110,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 10,
})

# Palette : une couleur d'accent pour le modèle, des gris pour les références.
ACCENT, ACCENT_2, NEUTRE, ALERTE = "#2A6F97", "#89C2D9", "#9AA5B1", "#C1666B"

metadonnees = json.loads((MODELS / "final_15min_metadonnees.json").read_text(encoding="utf-8"))
global_ = pd.read_csv(PROCESSED / "evaluation_finale_global.csv")
par_produit = pd.read_csv(PROCESSED / "evaluation_finale_par_produit.csv")
baselines = pd.read_csv(PROCESSED / "evaluation_finale_baselines.csv")
temporel = pd.read_csv(PROCESSED / "evaluation_finale_temporel.csv")
backtest = pd.read_csv(PROCESSED / "backtest_synthese.csv")
iterations = pd.read_csv(PROCESSED / "iterations_candidats.csv")

print(f"Artefacts chargés depuis {PROCESSED.relative_to(RACINE)} et {MODELS.relative_to(RACINE)}")
""")

# ---------------------------------------------------------------- 1
md(r"""
---
## 1. Le problème

**Objectif.** Prévoir l'activité transactionnelle de MyWafacash à une maille de
**15 minutes**, produit par produit, afin d'anticiper la charge opérationnelle
au sein de la journée.

| | |
|---|---|
| Variable cible | `nb_transactions` — nombre de transactions dans le créneau |
| Granularité | **15 minutes** (96 créneaux par jour) |
| Périmètre | **13 produits** dits *servis* |
| Historique | janvier 2025 → juillet 2026 |

**Pourquoi seulement 13 produits ?** Le catalogue complet contient de nombreux
produits très creux : à une maille de 15 minutes, la plupart de leurs créneaux
valent zéro, et une prévision y est à la fois peu fiable et peu utile. Le
périmètre *servis* retient les produits suffisamment **denses** pour qu'une
prévision infra-journalière ait un sens métier et soit statistiquement évaluable.
Les produits creux ne sont pas abandonnés : ils relèvent d'une maille plus
grossière (horaire ou journalière), traitée séparément.

Cette première version couvre donc le cœur de l'activité, là où la prévision
15 minutes apporte le plus de valeur.
""")

# ---------------------------------------------------------------- 2
md(r"""
---
## 2. Données et découpage temporel

Le découpage est **strictement chronologique** : le jeu de test suit
l'entraînement dans le temps, jamais l'inverse. C'est la seule façon d'imiter
la situation réelle où l'on prévoit un futur inconnu.

```
 DÉVELOPPEMENT                                  TEST (scellé)
 2025-01-15  ──────────────────►  2026-05-17 │ 2026-05-18 ──────► 2026-07-27
             486 jours · 601 944 lignes      │      71 jours · 88 431 lignes
```

**Pourquoi l'entraînement démarre-t-il au 2025-01-15 et non au 2025-01-01 ?**
La feature la plus profonde est `lag_1344`, soit **1 344 créneaux de 15 minutes
= 14 jours** en arrière. Les deux premières semaines de l'historique n'ont pas
de passé suffisant pour la renseigner : elles servent uniquement à *alimenter*
les lags, et sont exclues des lignes d'entraînement.

Le jeu de test est resté **scellé** pendant tout le développement : aucun choix
de modèle, d'hyperparamètre ou de feature n'a été fait en le regardant.
""")

code(r"""
periode = metadonnees["periode_entrainement"]
n_lignes_test = int(temporel["n_lignes"].sum())
n_evalues_test = int(par_produit["n_evalues"].sum())

decoupage = pd.DataFrame([
    {"jeu": "Développement (entraînement final)",
     "début": periode["debut"], "fin": periode["fin"],
     "jours": periode["n_jours"], "lignes": periode["n_lignes"]},
    {"jeu": "Test (scellé)",
     "début": metadonnees["test_scelle"]["date_debut_test"], "fin": str(temporel["periode"].max()),
     "jours": int(temporel["n_jours"].sum()), "lignes": n_lignes_test},
])
decoupage["lignes"] = decoupage["lignes"].map("{:,.0f}".format).str.replace(",", " ")

print(f"Produits : {metadonnees['n_produits']}    Features : {metadonnees['n_features']}")
print(f"Lignes de test effectivement évaluées : {n_evalues_test:,}".replace(",", " "))
decoupage
""")

md(r"""
> **Note de lecture — deux décomptes pour le test.** Le test couvre
> **88 431 lignes** (total brut de la période). L'évaluation en score
> **88 342**, la différence correspondant aux lignes écartées par la règle
> « produit actif » du protocole (un produit n'est pas noté sur des créneaux où
> il n'était pas encore servi). Les deux chiffres sont corrects et désignent des
> choses différentes ; toutes les métriques de ce notebook portent sur les
> 88 342 lignes évaluées.
""")

# ---------------------------------------------------------------- 3
md(r"""
---
## 3. Les 47 features finales

Toutes les features respectent un principe unique, le **principe de
disponibilité** : au moment où l'on prévoit le créneau *t*, seule une
information **réellement connue avant *t*** peut être utilisée. Un lag, une
moyenne mobile ou une variable calendaire remplissent ce critère ; la valeur
observée en *t* ne le remplit évidemment pas. C'est ce qui garantit qu'aucune
fuite du futur ne gonfle artificiellement les performances.

Les 47 variables se répartissent en quatre familles.
""")

code(r"""
FAMILLES = {
    "Calendaire & temporel": [
        "produit", "jour_semaine", "est_weekend", "creneau", "creneau_sin", "creneau_cos",
        "jour_semaine_sin", "jour_semaine_cos", "est_dimanche", "jour_du_mois",
        "jours_depuis_debut_mois", "jours_avant_fin_mois", "mois", "est_ramadan",
        "jour_de_ramadan", "part_de_ramadan", "derniere_semaine_ramadan", "est_aid_fitr",
        "distance_aid_fitr", "est_aid_adha", "distance_aid_adha", "ferie_effet_fort",
        "ferie_effet_modere", "ferie_effet_nul", "est_ferie", "est_veille_ferie",
        "est_lendemain_ferie", "est_veille_pont", "regime_tarifaire", "jours_depuis_bascule",
    ],
    "Lags (retards)": ["lag_1", "lag_2", "lag_3", "lag_4", "lag_96", "lag_672", "lag_1344"],
    "Rolling (moyennes / écarts-types glissants)": [
        "moy_4", "ect_4", "moy_24", "ect_24", "moy_96", "ect_96", "moy_672", "ect_672",
    ],
    "Même créneau (historique horaire)": ["moy_meme_creneau_7j", "moy_meme_creneau_28j"],
}

features_modele = set(metadonnees["features"])
assert set().union(*FAMILLES.values()) == features_modele, "Familles désynchronisées du modèle"

for famille, variables in FAMILLES.items():
    print(f"\n{famille}  ({len(variables)})")
    print("  " + "\n  ".join(", ".join(variables[i:i + 4]) for i in range(0, len(variables), 4)))
print(f"\nTotal : {len(features_modele)} features — "
      f"catégorielles : {', '.join(metadonnees['features_categorielles'])}")
""")

md(r"""
**Lecture des lags** — chaque retard capture une périodicité différente de
l'activité :

| Feature | Recul | Ce qu'elle capture |
|---|---|---|
| `lag_1` … `lag_4` | 15 min → 1 h | l'inertie immédiate de l'activité |
| `lag_96` | 1 jour | le même créneau la veille |
| `lag_672` | 7 jours | le même créneau la semaine précédente (saisonnalité hebdomadaire) |
| `lag_1344` | 14 jours | le même créneau deux semaines avant, pour lisser une semaine atypique |

Les variables `rolling` (`moy_*`, `ect_*`) résument ces mêmes horizons par une
moyenne et une dispersion — respectivement 1 h, 6 h, 1 jour et 7 jours — tandis
que `moy_meme_creneau_7j` / `_28j` moyennent **le créneau horaire lui-même** sur
les jours précédents, ce qui isole le profil intra-journalier du niveau général.
""")

# ---------------------------------------------------------------- 4
md(r"""
---
## 4. Le modèle final

Le modèle retenu est un **LightGBM global multi-produits** : un modèle unique,
entraîné sur les 13 produits ensemble, avec `produit` comme variable
catégorielle. Ce choix permet aux produits de partager les régularités communes
(profil de journée, effet week-end, Ramadan, jours fériés) plutôt que d'estimer
13 fois les mêmes structures sur des historiques plus courts.

L'objectif **Poisson** correspond à la nature de la cible : un **comptage**
positif, souvent faible, dont la variance croît avec le niveau — ce qu'une perte
quadratique classique modélise mal.
""")

code(r"""
hp = metadonnees["hyperparametres"]
config = pd.DataFrame([
    ("Type de modèle", "LightGBM global multi-produits"),
    ("objective", hp["objective"]),
    ("metric", hp["metric"]),
    ("num_iterations", metadonnees["num_iterations"]),
    ("early_stopping", str(metadonnees["early_stopping"]).lower()),
    ("learning_rate", hp["learning_rate"]),
    ("num_leaves", hp["num_leaves"]),
    ("min_data_in_leaf", hp["min_data_in_leaf"]),
    ("feature_fraction", hp["feature_fraction"]),
    ("bagging_fraction", hp["bagging_fraction"]),
    ("bagging_freq", hp["bagging_freq"]),
    ("lambda_l2", hp["lambda_l2"]),
    ("seed", hp["seed"]),
], columns=["paramètre", "valeur"])
config
""")

md(r"""
`early_stopping = false` n'est pas un oubli : le modèle final s'entraîne sur
**tout** le développement, sans fenêtre de validation terminale — il n'y a donc
rien sur quoi s'arrêter. Le nombre d'arbres doit être fixé à l'avance, ce que
justifie la section 6.
""")

# ---------------------------------------------------------------- 5
md(r"""
---
## 5. L'entraînement final

> **Le modèle présenté ici a été entraîné en dehors du notebook, via le pipeline
> final validé** (`python -m src.models.run_final --je-confirme-entrainement-final`).
> Ce notebook se contente d'en relire les métadonnées et de charger le fichier
> sauvegardé pour en vérifier la structure. Aucun entraînement n'y est lancé.

Le pipeline embarque un **garde-fou** explicite : la fonction
`run_final.verifier_hors_test` refuse de démarrer si une seule ligne
d'entraînement porte une date supérieure ou égale au début du test.
""")

code(r"""
resume = pd.DataFrame([
    ("Date d'entraînement", metadonnees["date_entrainement"][:10]),
    ("Période d'entraînement", f"{periode['debut']} → {periode['fin']}  ({periode['n_jours']} jours)"),
    ("Lignes d'entraînement", f"{periode['n_lignes']:,}".replace(",", " ")),
    ("Produits", metadonnees["n_produits"]),
    ("Features", metadonnees["n_features"]),
    ("Objectif", metadonnees["objective"]),
    ("Arbres construits", metadonnees["arbres_construits"]),
    ("Arrêt anticipé", str(metadonnees["early_stopping"]).lower()),
    ("Garde-fou test scellé", metadonnees["test_scelle"]["garde_fou"]),
    ("Graine", metadonnees["reproductibilite"]["seed"]),
], columns=["élément", "valeur"])
resume
""")

code(r"""
# Chargement du modèle sauvegardé — lecture seule, pour vérifier sa structure.
import lightgbm as lgb

booster = lgb.Booster(model_file=str(MODELS / "final_15min.txt"))
print(f"Arbres dans le fichier      : {booster.num_trees()}")
print(f"Features attendues          : {booster.num_feature()}")
print(f"Cohérent avec les métadonnées : "
      f"{booster.num_trees() == metadonnees['arbres_construits'] and booster.num_feature() == metadonnees['n_features']}")
""")

md(r"""
### Les variables les plus utilisées par le modèle

L'importance par **gain** mesure la réduction d'erreur totale apportée par
chaque variable dans les 1 100 arbres. Elle se lit comme un indice de ce sur
quoi le modèle s'appuie — pas comme une relation causale.
""")

code(r"""
importance = (pd.DataFrame({
        "feature": booster.feature_name(),
        "gain": booster.feature_importance(importance_type="gain"),
    })
    .sort_values("gain", ascending=False)
    .head(15)
    .reset_index(drop=True))
importance["part_pct"] = (importance["gain"] / booster.feature_importance("gain").sum() * 100).round(2)

fig, ax = plt.subplots(figsize=(9, 5.5))
ax.barh(importance["feature"], importance["gain"], color=ACCENT)
ax.invert_yaxis()
ax.set_title("Les 15 variables les plus importantes du modèle final (importance par gain)")
ax.set_xlabel("Gain cumulé (réduction d'erreur, unité arbitraire)")
ax.set_ylabel("Variable")
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v/1e6:.0f}M"))
plt.tight_layout()
plt.show()

importance
""")

# ---------------------------------------------------------------- 6
md(r"""
---
## 6. Comment ce modèle a été choisi

Deux décisions structurantes ont précédé l'entraînement final. Toutes deux ont
été prises **sur le développement uniquement**, jeu de test fermé. Les résultats
ci-dessous sont relus depuis les artefacts ; rien n'est recalculé.

### 6.1 Backtesting glissant

Plutôt qu'un unique découpage entraînement/validation, le protocole utilise un
**backtesting glissant** : 11 fenêtres de validation de 28 jours qui avancent
dans le temps, chacune précédée de tout l'historique disponible à sa date. On
mesure ainsi la performance sur 11 périodes différentes plutôt que sur une seule,
ce qui limite le risque de conclure sur une période exceptionnellement favorable.

### 6.2 Fonction objectif — Poisson contre Tweedie

Deux objectifs adaptés aux comptages ont été comparés sur ces 11 fenêtres.
""")

code(r"""
comparaison_objectifs = (backtest[backtest["maille"] == "15min"]
    [["objectif", "mae", "mase", "rmsse", "biais", "rmse",
      "delta_mae_pct", "n_fenetres_gagnees", "n_fenetres_perdues", "p_test_de_signe", "concluant"]]
    .rename(columns={"delta_mae_pct": "écart_mae_pct_vs_poisson",
                     "p_test_de_signe": "p_value_test_de_signe"})
    .reset_index(drop=True))
comparaison_objectifs
""")

md(r"""
**Lecture.** Tweedie (p = 1.3) obtient un MAE légèrement inférieur
(2.366 contre 2.403, soit −1.53 %) et gagne 9 fenêtres sur 11. La tendance lui
est donc favorable — mais elle **n'est pas concluante au regard du protocole
défini à l'avance** :

- le test des signes donne **p = 0.065**, au-dessus du seuil de décision ;
- le rapport signal/bruit de l'écart vaut **0.59** : l'écart moyen est plus
  petit que sa propre dispersion d'une fenêtre à l'autre ;
- Tweedie **dégrade nettement le biais** (−0.189 contre −0.105, soit +80 %).

La règle du projet est de ne remplacer une configuration établie que sur une
preuve nette. Un gain de 1.5 % non significatif, payé par une dégradation
franche du biais, ne la satisfait pas : **Poisson est conservé** pour le modèle
final 15 minutes. Tweedie reste une piste crédible à réexaminer sur un
historique plus long.

### 6.3 Nombre d'itérations — pourquoi 1 100
""")

code(r"""
fig, ax = plt.subplots()
ax.plot(iterations["iterations"], iterations["regret_moyen_pct"],
        marker="o", ms=3.5, color=ACCENT, label="Regret moyen")
ax.plot(iterations["iterations"], iterations["regret_max_pct"],
        marker="o", ms=3.5, color=NEUTRE, ls="--", label="Regret maximal (pire fenêtre)")
ax.axvline(1100, color=ALERTE, lw=1.4, ls=":", label="Retenu : 1 100")
ax.set_title("Choix de num_iterations — regret sur les 11 fenêtres du backtesting")
ax.set_xlabel("Nombre d'itérations (arbres)")
ax.set_ylabel("Regret par rapport à l'optimum de la fenêtre (%)")
ax.legend(frameon=False)
plt.tight_layout()
plt.show()

iterations[iterations["iterations"].between(800, 1600)].reset_index(drop=True)
""")

md(r"""
Les 11 fenêtres n'ont pas le même optimum : leur `best_iteration` s'étale de
**411 à 1 828**, un facteur 4.4. Aucune valeur unique n'est optimale partout, et
la moyenne (887) serait un choix par défaut plutôt qu'un choix raisonné.

Le critère retenu est le **regret** : pour un nombre d'itérations candidat, de
combien s'écarte-t-on, en moyenne sur les 11 fenêtres, du meilleur MAE que
chaque fenêtre pouvait atteindre ?

**1 100 minimise le regret moyen** (0.804 %) et place 8 fenêtres sur 11 à moins
de 0.5 % de leur optimum. La courbe est très plate entre 1 000 et 1 500 : le
choix exact importe peu dans cette plage, ce qui est rassurant quant à sa
robustesse. À noter qu'un critère alternatif — minimiser le regret du **pire**
cas — aurait désigné 1 500 (regret max 2.66 % contre 3.93 %) ; les deux valeurs
sont défendables et donnent un MAE moyen quasi identique (2.417).
""")

# ---------------------------------------------------------------- 7
md(r"""
---
## 7. Évaluation sur le test

Le jeu de test (2026-05-18 → 2026-07-27) n'a été ouvert **qu'une seule fois**,
après le gel complet du modèle. Les chiffres ci-dessous sont donc une estimation
honnête de la performance hors échantillon.

**Convention.** Toutes les métriques agrégées sont une **moyenne non pondérée
sur les produits actifs** : chaque produit compte pour un, quel que soit son
volume. Un modèle ne peut donc pas obtenir un bon score en soignant uniquement
les produits denses.

| Métrique | Lecture |
|---|---|
| **MAE** | erreur absolue moyenne, en nombre de transactions par créneau |
| **RMSE** | racine de l'erreur quadratique — pénalise davantage les grosses erreurs |
| **MASE** | MAE rapporté à celui d'une référence naïve. **< 1 = meilleur que la référence** |
| **RMSSE** | équivalent du MASE pour l'erreur quadratique |
| **Biais** | erreur moyenne signée. Négatif = le modèle **sous-estime** |

> Le **SMAPE n'est pas calculé** : il a été explicitement écarté du protocole du
> projet, car il devient instable et ininterprétable sur des créneaux à valeur
> nulle ou quasi nulle — omniprésents à une maille de 15 minutes.
""")

code(r"""
resultat = global_.iloc[0]
synthese_finale = pd.DataFrame([
    ("MAE", f"{resultat['mae']:.4f}", "transactions / créneau"),
    ("RMSE", f"{resultat['rmse']:.4f}", "transactions / créneau"),
    ("MASE", f"{resultat['mase']:.4f}", "< 1 : bat la référence naïve"),
    ("RMSSE", f"{resultat['rmsse']:.4f}", "< 1 : bat la référence naïve"),
    ("Biais", f"{resultat['biais']:.4f}", "légère sous-estimation"),
    ("Déviance Poisson", f"{resultat['deviance_poisson']:.4f}", "adéquation à la loi de comptage"),
], columns=["métrique", "valeur", "lecture"])
synthese_finale
""")

md(r"""
**MASE = 0.611** signifie que le modèle commet en moyenne **39 % d'erreur en
moins** que la référence naïve utilisée comme dénominateur. **RMSSE = 0.937**,
inférieur à 1 également, indique qu'il conserve son avantage y compris sur les
erreurs importantes — le point le plus exigeant pour un modèle de comptage.
""")

# ---------------------------------------------------------------- 8
md(r"""
---
## 8. Comparaison aux baselines

Une performance ne se juge pas dans l'absolu mais **contre des alternatives
simples**. Quatre références ont été évaluées sur exactement les mêmes lignes de
test et avec les mêmes dénominateurs :

| Baseline | Principe |
|---|---|
| `zero` | prévoir systématiquement 0 — plancher de référence sur données creuses |
| `naif_saisonnier` | reproduire la même valeur qu'à la semaine précédente |
| `moyenne_mobile_4s` | moyenne du même créneau sur les 4 dernières semaines — **la baseline métier** |
| `persistance` | reproduire le créneau précédent — la référence la plus dure à battre |
""")

code(r"""
ETIQUETTES = {
    "zero": "Zéro", "naif_saisonnier": "Naïf saisonnier",
    "moyenne_mobile_4s": "Moyenne mobile 4 sem.\n(baseline métier)",
    "persistance": "Persistance", "lightgbm_final": "LightGBM final",
}
ORDRE = ["zero", "naif_saisonnier", "moyenne_mobile_4s", "persistance", "lightgbm_final"]

tableau_baselines = (baselines.set_index("modele").loc[ORDRE]
    [["mae", "rmse", "mase", "rmsse", "biais", "gain_mae_pct", "gain_mase_pct", "gain_rmsse_pct"]]
    .rename(columns={"gain_mae_pct": "réduction_mae_pct",
                     "gain_mase_pct": "réduction_mase_pct",
                     "gain_rmsse_pct": "réduction_rmsse_pct"})
    .round(4))
tableau_baselines
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
b = baselines.set_index("modele").loc[ORDRE]
etiquettes = [ETIQUETTES[m].replace("\n", " ") for m in ORDRE]
couleurs = [NEUTRE] * 4 + [ACCENT]

for ax, metrique, titre in ((axes[0], "mae", "MAE — erreur absolue moyenne"),
                            (axes[1], "mase", "MASE — erreur relative à la référence naïve")):
    barres = ax.bar(range(len(ORDRE)), b[metrique], color=couleurs)
    ax.set_xticks(range(len(ORDRE)))
    ax.set_xticklabels(etiquettes, rotation=30, ha="right", fontsize=8.5)
    ax.set_title(titre, fontsize=10.5)
    ax.set_ylabel("transactions / créneau" if metrique == "mae" else "MASE (sans unité)")
    ax.bar_label(barres, fmt="%.3f", fontsize=8.5, padding=2)
    ax.margins(y=0.16)

axes[1].axhline(1.0, color=ALERTE, lw=1.2, ls="--")
axes[1].text(0.02, 1.02, "MASE = 1 : niveau de la référence naïve",
             transform=axes[1].get_yaxis_transform(), color=ALERTE, fontsize=8)
fig.suptitle("Le modèle final face aux baselines — jeu de test 2026-05-18 → 2026-07-27", y=1.02)
plt.tight_layout()
plt.show()
""")

md(r"""
### Réductions d'erreur — lecture prudente

Les pourcentages ci-dessous sont des **réductions relatives d'erreur** : « +60.4 % »
signifie que le modèle **supprime 60.4 % de l'erreur** de la baseline, et non
qu'il est « 60 % meilleur » dans un sens absolu.

| Comparaison | MAE | MASE | RMSSE |
|---|---|---|---|
| LightGBM vs **moyenne mobile 4 semaines** (baseline métier) | **−60.4 %** d'erreur | −63.1 % | −25.0 % |
| LightGBM vs **persistance** | **−18.3 %** d'erreur | −18.4 % | −18.2 % |

La baseline métier est battue largement, ce qui justifie le passage à un modèle
appris. L'écart face à la **persistance** est plus modeste — c'est attendu : à
15 minutes, la valeur du créneau précédent est un prédicteur très informatif.
Un gain de 18 % sur une référence aussi solide, **obtenu simultanément sur les
trois métriques**, reste un résultat substantiel — et le modèle, contrairement à
la persistance, sait prévoir à plusieurs créneaux d'avance.
""")

# ---------------------------------------------------------------- 9
md(r"""
---
## 9. Résultats par produit

La moyenne globale masque des situations très contrastées. Le verdict par
produit s'appuie sur le **MASE**, seule métrique comparable d'un produit à
l'autre : un MAE de 4.5 est excellent sur `retrait` (32 transactions par créneau
en moyenne) et catastrophique sur `emission cash express` (0.47).
""")

code(r"""
detail_produits = (par_produit
    .sort_values("mase")
    [["produit", "moyenne_reelle", "n_evalues", "mae", "mase", "rmsse", "biais",
      "biais_relatif_pct", "verdict"]]
    .round({"moyenne_reelle": 3, "mae": 3, "mase": 3, "rmsse": 3, "biais": 4, "biais_relatif_pct": 2})
    .reset_index(drop=True))
detail_produits.index += 1
detail_produits
""")

code(r"""
donnees = par_produit.sort_values("mase")
couleurs_produits = [ALERTE if v >= 1 else ACCENT for v in donnees["mase"]]

fig, ax = plt.subplots(figsize=(9.5, 5.5))
barres = ax.barh(donnees["produit"], donnees["mase"], color=couleurs_produits)
ax.axvline(1.0, color="black", lw=1.3, ls="--")
ax.text(1.02, -0.7, "MASE = 1\nréférence naïve", fontsize=8, va="bottom")
ax.invert_yaxis()
ax.set_title("MASE par produit — jeu de test (13 produits)")
ax.set_xlabel("MASE (sans unité) — plus bas est meilleur")
ax.set_ylabel("Produit")
ax.bar_label(barres, fmt="%.3f", fontsize=8, padding=3)
ax.margins(x=0.13)

from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=ACCENT, label="MASE < 1 — bat la référence (10 produits)"),
                   Patch(color=ALERTE, label="MASE ≥ 1 — ne la bat pas (3 produits)")],
          frameon=False, loc="lower right", fontsize=8.5)
plt.tight_layout()
plt.show()
""")

code(r"""
repartition = par_produit.assign(
    groupe=lambda d: d["mase"].lt(1).map({True: "MASE < 1", False: "MASE ≥ 1"})
).groupby("groupe").agg(
    produits=("produit", "count"),
    mase_min=("mase", "min"),
    mase_max=("mase", "max"),
).round(3)
print(repartition.to_string())
print("\nLes trois produits les plus difficiles :")
print(par_produit.nlargest(3, "mase")[["produit", "moyenne_reelle", "mae", "mase", "rmsse"]]
      .round(3).to_string(index=False))
""")

md(r"""
**10 produits sur 13 ont un MASE < 1** et battent donc la référence naïve.

**Trois produits résistent** — ils constituent la principale limite du modèle :

| Produit | MASE | Moyenne réelle | Lecture |
|---|---|---|---|
| `emission cash express` | **1.026** | 0.47 | tout juste au niveau de la référence ; produit très creux |
| `payement binga` | **1.218** | 4.64 | activité vraisemblablement plus irrégulière |
| `Paiment facture` | **1.369** | 4.74 | le plus difficile ; probablement des pointes mal anticipées |

Ces produits **restent dans le périmètre**. Les retirer améliorerait les moyennes
affichées sans rien améliorer pour le métier : ce serait masquer la difficulté
plutôt que la traiter. Ils sont documentés comme axe de travail (section 13).

À noter que même ces trois produits **battent la baseline métier** (moyenne
mobile 4 semaines) : leur MASE ≥ 1 se mesure contre la référence naïve du MASE,
qui est plus exigeante.
""")

# ---------------------------------------------------------------- 10
md(r"""
---
## 10. Analyse du biais

Le biais est l'erreur **signée** moyenne : il indique si le modèle a tendance à
systématiquement sous-estimer (négatif) ou surestimer (positif) l'activité. Un
modèle peut avoir un excellent MAE tout en étant durablement décalé, ce qui
poserait un problème opérationnel de dimensionnement.
""")

code(r"""
biais_median = par_produit["biais"].median()
biais_pondere = ((par_produit["biais"] * par_produit["moyenne_reelle"]).sum()
                 / par_produit["moyenne_reelle"].sum())
n_sous = int((par_produit["biais"] < 0).sum())
n_sur = int((par_produit["biais"] > 0).sum())

synthese_biais = pd.DataFrame([
    ("Biais moyen (non pondéré)", f"{resultat['biais']:.4f}"),
    ("Biais médian", f"{biais_median:.4f}"),
    ("Biais pondéré par le volume", f"{biais_pondere:.4f}"),
    ("Produits sous-estimés", f"{n_sous} / 13"),
    ("Produits surestimés", f"{n_sur} / 13"),
    ("Amplitude du biais relatif",
     f"{par_produit['biais_relatif_pct'].min():.2f} % → {par_produit['biais_relatif_pct'].max():.2f} %"),
    ("Produits avec |biais relatif| > 10 %", int((par_produit["biais_relatif_pct"].abs() > 10).sum())),
], columns=["indicateur", "valeur"])
synthese_biais
""")

code(r"""
donnees_biais = par_produit.sort_values("biais")
couleurs_biais = [ACCENT if v < 0 else ACCENT_2 for v in donnees_biais["biais"]]

fig, ax = plt.subplots(figsize=(9.5, 5))
barres = ax.barh(donnees_biais["produit"], donnees_biais["biais"], color=couleurs_biais)
ax.axvline(0, color="black", lw=1)
ax.invert_yaxis()
ax.set_title("Biais absolu par produit — jeu de test")
ax.set_xlabel("Biais (transactions / créneau) — négatif = sous-estimation")
ax.set_ylabel("Produit")
ax.bar_label(barres, fmt="%.3f", fontsize=8, padding=3)
ax.margins(x=0.22)
ax.legend(handles=[Patch(color=ACCENT, label="Sous-estimation"),
                   Patch(color=ACCENT_2, label="Surestimation")],
          frameon=False, loc="lower right", fontsize=8.5)
plt.tight_layout()
plt.show()
""")

md(r"""
**Lecture.** Le biais moyen (**−0.0843**) traduit une **légère sous-estimation**
d'environ un douzième de transaction par créneau — négligeable au regard d'un
MAE de 2.09. Le biais médian, presque nul (**−0.0063**), montre que ce résultat
n'est pas la compensation de grands biais de signes opposés : la majorité des
produits est bien centrée.

**Aucun produit ne dépasse 10 % de biais relatif.** L'amplitude va de −2.96 %
(`Paiment facture`) à +4.39 % (`mobile to mobile emission Confrère`). Le biais
n'est donc pas une faiblesse structurelle du modèle.

Il n'a volontairement **pas été corrigé** : appliquer une correction après avoir
vu le test reviendrait à ajuster le modèle sur son propre jeu d'évaluation, ce
qui invaliderait l'estimation de performance.
""")

md(r"""
> ### ⚠ Divergences relevées entre artefacts
>
> Conformément à la consigne de ne pas trancher arbitrairement, deux écarts
> mineurs sont signalés plutôt que résolus :
>
> | Indicateur | Recalculé ici (CSV par produit) | Rapport `evaluation_finale_15min.md` | Note de cadrage |
> |---|---|---|---|
> | Biais médian | −0.0063 | −0.0063 | −0.0064 |
> | Biais pondéré par le volume | **−0.2251** | **−0.2253** | **−0.2093** |
>
> Le CSV et le rapport **concordent** : les écarts résiduels (4ᵉ décimale)
> relèvent de l'arrondi. En revanche, la valeur de **−0.2093** figurant dans la
> note de cadrage du notebook ne se retrouve dans **aucun** des deux artefacts
> officiels pour le biais pondéré ; elle provient vraisemblablement d'une
> pondération différente ou d'une version antérieure de l'évaluation.
>
> Conformément au principe de ne pas trancher arbitrairement, l'écart est
> signalé plutôt que résolu. Les valeurs affichées dans ce notebook sont
> **recalculées à partir des CSV officiels** et cohérentes avec le rapport.
> L'indicateur est secondaire — biais moyen, biais médian, nombre de produits
> sous/surestimés et amplitude relative concordent tous — mais le point reste à
> confirmer avec l'encadrant.
""")

# ---------------------------------------------------------------- 11
md(r"""
---
## 11. Analyse temporelle

Une bonne moyenne sur 71 jours peut cacher une dégradation progressive. Le
découpage hebdomadaire du test permet de vérifier que la performance **tient
dans la durée** et ne s'effondre pas à mesure qu'on s'éloigne de la fin de
l'entraînement.
""")

code(r"""
temporel_affiche = temporel.copy()
temporel_affiche["periode"] = pd.to_datetime(temporel_affiche["periode"])
temporel_affiche[["periode", "n_jours", "n_lignes", "mae", "mase", "rmsse", "biais", "gain_mae_pct"]]
""")

code(r"""
t = temporel_affiche
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True)

ax1.plot(t["periode"], t["mae"], marker="o", color=ACCENT, label="LightGBM final")
ax1.plot(t["periode"], t["mae_moyenne_mobile_4s"], marker="s", ms=4,
         color=NEUTRE, ls="--", label="Baseline métier (moyenne mobile 4 sem.)")
ax1.axhline(resultat["mae"], color=ACCENT, lw=1, ls=":", alpha=0.8,
            label=f"MAE global du test ({resultat['mae']:.2f})")
ax1.set_title("Stabilité de la performance sur les 11 semaines du test")
ax1.set_ylabel("MAE (transactions / créneau)")
ax1.legend(frameon=False, fontsize=8.5)
ax1.set_ylim(bottom=0)

ax2.plot(t["periode"], t["mase"], marker="o", color=ACCENT, label="MASE hebdomadaire")
ax2.axhline(1.0, color=ALERTE, lw=1.2, ls="--", label="MASE = 1 (référence naïve)")
ax2.axhline(resultat["mase"], color=ACCENT, lw=1, ls=":", alpha=0.8,
            label=f"MASE global du test ({resultat['mase']:.3f})")
ax2.set_ylabel("MASE (sans unité)")
ax2.set_xlabel("Semaine de test (date de début)")
ax2.legend(frameon=False, fontsize=8.5)
ax2.set_ylim(0, 1.15)

fig.autofmt_xdate(rotation=30)
plt.tight_layout()
plt.show()
""")

code(r"""
print(f"MASE hebdomadaire — min {t['mase'].min():.3f}  |  max {t['mase'].max():.3f}  "
      f"|  moyenne {t['mase'].mean():.3f}")
print(f"Semaines avec MASE < 1 : {int((t['mase'] < 1).sum())} / {len(t)}")
print(f"Réduction du MAE face à la baseline métier : "
      f"{t['gain_mae_pct'].min():.1f} % → {t['gain_mae_pct'].max():.1f} % selon la semaine")
""")

md(r"""
**Lecture.** Le MASE hebdomadaire reste **inférieur à 1 sur les 11 semaines**,
dans une plage étroite (0.55 → 0.83). Aucune tendance à la dégradation n'apparaît
au fil du temps : les deux dernières semaines complètes comptent même parmi les
meilleures (0.594 et 0.553). Le modèle ne se périme donc pas visiblement sur un
horizon de deux mois et demi.

La semaine du **2026-06-29** se détache (MAE 3.46, MASE 0.831) : c'est la
période la plus difficile du test, avec un RMSE de 6.57 qui signale des pointes
mal anticipées. La baseline y échoue davantage encore (MAE 10.31), ce qui suggère
une semaine intrinsèquement atypique plutôt qu'une défaillance propre au modèle.
La dernière ligne (2026-07-27) ne couvre **qu'un seul jour** et n'est pas
comparable aux autres.
""")

# ---------------------------------------------------------------- 12
md(r"""
---
## 12. Backtesting et test final

Comparer la performance estimée pendant le développement à celle observée sur le
test répond à la question de la **généralisation**.
""")

code(r"""
poisson_bt = backtest[(backtest["maille"] == "15min") & (backtest["objectif"] == "poisson")].iloc[0]
comparaison = pd.DataFrame({
    "métrique": ["MAE", "MASE", "RMSSE", "RMSE", "Biais"],
    "backtesting (11 fenêtres)": [poisson_bt["mae"], poisson_bt["mase"], poisson_bt["rmsse"],
                                  poisson_bt["rmse"], poisson_bt["biais"]],
    "test final (71 jours)": [resultat["mae"], resultat["mase"], resultat["rmsse"],
                              resultat["rmse"], resultat["biais"]],
})
comparaison["écart"] = (comparaison["test final (71 jours)"]
                        - comparaison["backtesting (11 fenêtres)"]).round(4)
comparaison["écart_pct"] = (comparaison["écart"]
                            / comparaison["backtesting (11 fenêtres)"].abs() * 100).round(2)
comparaison = comparaison.round(4)
comparaison
""")

md(r"""
**Le test est meilleur que le backtesting sur toutes les métriques** (MAE −13 %,
MASE −29 %, RMSSE −40 %). C'est inhabituel et mérite d'être interprété avec
prudence. Deux explications, non exclusives :

1. **Le modèle final dispose de plus d'historique.** Les fenêtres de backtesting
   s'entraînent sur 180 à 460 jours ; le modèle final s'entraîne sur les
   **486 jours** complets du développement. Plus d'historique, notamment un cycle
   saisonnier plus complet, améliore mécaniquement la prévision.
2. **La période de test peut être intrinsèquement plus facile.** Elle couvre
   71 jours d'été consécutifs, tandis que le backtesting moyenne 11 fenêtres
   réparties sur l'année — dont des périodes notoirement difficiles (Ramadan,
   fin d'année). Le MASE, dont le dénominateur est calculé sur l'entraînement,
   est particulièrement sensible à ce type d'effet de période.

> **Ce résultat ne démontre pas que le modèle « s'améliore » avec le temps.**
> Il compare deux protocoles différents sur des périodes différentes. La lecture
> prudente est que le backtesting fournissait une estimation **conservatrice** de
> la performance, et que rien n'indique de défaut de généralisation — ce qui est
> déjà l'essentiel. La performance à attendre sur une période future inconnue se
> situe vraisemblablement **entre** les deux colonnes, plus près du backtesting
> si la période est difficile.
""")

# ---------------------------------------------------------------- 13
md(r"""
---
## 13. Visualisation prévision contre réel

Cette section nécessiterait un **artefact de prédictions sauvegardé** sur le jeu
de test : un fichier contenant, pour chaque créneau et chaque produit, la valeur
réelle et la valeur prédite.

**Cet artefact n'existe pas dans le projet.** Le répertoire `data/processed/`
contient bien des fichiers de prédictions — `predictions_modele_6b.parquet`,
`predictions_modele_8.parquet`, `predictions_baselines.parquet` — mais ils
proviennent d'**étapes antérieures** (validation et backtesting) et **ne
correspondent pas au modèle final évalué sur le test**. Les utiliser pour
illustrer les performances finales serait trompeur.

Le produire supposerait de réappliquer le modèle final au jeu de test, ce que le
cadre de ce notebook exclut explicitement. Ces graphiques restent donc **à
produire ultérieurement**, en ajoutant l'export des prédictions au pipeline
`src/models/evaluate_final.py`, puis en réexécutant l'évaluation une fois — sans
modifier ni le modèle ni les métriques déjà publiées.
""")

code(r"""
predictions_finales = PROCESSED / "predictions_finales.parquet"
if predictions_finales.exists():
    print("Artefact de prédictions finales détecté — les graphiques peuvent être ajoutés.")
else:
    print("Artefact 'predictions_finales.parquet' absent : section documentée, aucun calcul lancé.")
    print("Prédictions disponibles (étapes antérieures, NON utilisables ici) :")
    for chemin in sorted(PROCESSED.glob("predictions_*.parquet")):
        print(f"  - {chemin.name}")
""")

# ---------------------------------------------------------------- 14
md(r"""
---
## 14. Conclusion

Le modèle **LightGBM Poisson global 15 minutes**, entraîné sur 486 jours et
601 944 lignes, évalué une seule fois sur 71 jours scellés :

| Résultat | Valeur |
|---|---|
| Réduction d'erreur face à la **baseline métier** (MAE) | **−60.4 %** |
| Réduction d'erreur face à la **persistance** (MAE) | **−18.3 %** |
| **MASE** | **0.611** — 39 % d'erreur en moins que la référence naïve |
| **RMSSE** | **0.937** — l'avantage tient aussi sur les grosses erreurs |
| Produits battant la baseline métier | **13 / 13** |
| Produits avec MASE < 1 | 10 / 13 |
| Biais global | **−0.084** — sous-estimation négligeable |
| Stabilité temporelle | MASE < 1 sur **11 semaines / 11** |

> **Le modèle présente de bonnes performances globales sur les 13 produits denses
> à 15 minutes et constitue une première solution de forecasting opérationnel.
> Les trois produits présentant un MASE supérieur ou égal à 1 constituent une
> piste d'amélioration future.**

La démarche est reproductible de bout en bout : périmètre, features, objectif et
nombre d'itérations ont tous été arrêtés sur le développement, jeu de test fermé,
avec un garde-fou logiciel interdisant toute fuite. Le chiffre de performance
annoncé est donc défendable.
""")

# ---------------------------------------------------------------- 15
md(r"""
---
## 15. Limites et travaux futurs

Ces éléments sont des **perspectives** : aucune expérimentation n'a été relancée
pour les évaluer, et rien ici n'est une conclusion établie.

**Limites identifiées**

1. **Trois produits difficiles.** `Paiment facture` (MASE 1.369),
   `payement binga` (1.218) et `emission cash express` (1.026) ne battent pas la
   référence naïve. Les deux premiers ont un volume moyen non négligeable
   (≈ 4.7 transactions par créneau), leur amélioration aurait donc un impact réel.
2. **Un modèle global unique.** Le partage d'information entre produits est un
   atout pour les produits modestes, mais il contraint tous les produits à
   partager la même structure d'arbres. Un produit au comportement atypique peut
   s'en trouver mal servi.
3. **Les pointes restent difficiles.** Le RMSSE (0.937) est nettement plus élevé
   que le MASE (0.611) : le modèle est plus à l'aise sur le régime courant que
   sur les valeurs extrêmes. La semaine du 2026-06-29 l'illustre.
4. **Une seule période de test.** 71 jours d'été consécutifs ne couvrent ni le
   Ramadan, ni la fin d'année. La performance sur ces périodes reste estimée par
   le backtesting uniquement.
5. **Pas d'artefact de prédictions finales**, ce qui limite l'analyse
   qualitative des erreurs (section 13).

**Pistes futures**

- **Modèles spécialisés** par produit ou par famille de produits pour les trois
  cas difficiles, en comparaison rigoureuse avec le modèle global.
- **Enrichissement des features** ciblé sur les produits faibles : événements
  métier propres à la facturation, échéances de paiement, calendrier de
  facturation des partenaires.
- **Réexamen de Tweedie** sur un historique plus long : la tendance lui était
  favorable (−1.53 % de MAE) sans atteindre la significativité ; davantage de
  fenêtres pourraient trancher.
- **Export des prédictions finales** dans le pipeline d'évaluation, pour ouvrir
  l'analyse qualitative des erreurs.
- **Suivi en production** de la dérive : réévaluer périodiquement le MASE pour
  décider d'un réentraînement.

---

### Reproductibilité

```bash
# Entraînement du modèle final (déjà exécuté — ne pas relancer sans raison)
python -m src.models.run_final --je-confirme-entrainement-final

# Évaluation sur le test scellé (déjà exécutée — le test ne se rouvre pas)
python -m src.models.evaluate_final
```

Graine `42` partout. Sources : `data/processed/features_15min.parquet`,
`config/config.yaml` (section `modele_final`, décision D-065).

*Ce notebook est en lecture seule : il n'entraîne rien, ne recalcule aucune
métrique de test et ne modifie ni le modèle, ni la configuration, ni les features.*
""")

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "pygments_lexer": "ipython3"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

sortie = Path(__file__).parent / "10_modele_final_15min.ipynb"
sortie.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"Écrit : {sortie}  ({len(cells)} cellules)")
