"""Génère notebooks/preparation_modele_C.ipynb.

Notebook de synthèse : il RELIT les exports produits par les scripts de
préparation (_prep_C/*.csv) et ne réentraîne aucun modèle. Le modèle final C
n'est PAS produit. Le test scellé n'est jamais ouvert.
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
# Audit du modèle A et préparation du modèle C

**Stage PFA Wafacash Maroc — prévision de l'activité MyWafacash multi-produits**

> **Ce notebook ne produit AUCUN modèle final.** Le test scellé n'est jamais
> ouvert, `charger_test()` n'est jamais appelé, `config/config.yaml` et `src/`
> ne sont pas modifiés, et le modèle A n'est ni touché ni réentraîné.

Deux objectifs :

1. **Modèle A** — vérifier qu'il est cohérent et qu'il ne faut rien refaire ;
2. **Modèle C** — préparer et verrouiller méthodologiquement son futur
   entraînement final.

Rapport associé : `reports/audit_modele_A_preparation_C.md`.
""")

code(r"""
import json, os, sys
from pathlib import Path
import pandas as pd

# Convention du projet : la racine est resolue explicitement, et le repertoire
# courant s'y place — `load_config()` lit `config/config.yaml` en relatif.
RACINE = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
os.chdir(RACINE)
sys.path.insert(0, str(RACINE))
pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 50)
print("Racine :", RACINE)
""")

# ============================================================ 1. ETAT DE A
md(r"""
## 1. État du modèle A

Le modèle A est le seul des deux à disposer d'un artefact entraîné et d'une
évaluation sur le test scellé. Tout ce qui suit est relu depuis ses métadonnées
— aucune valeur n'est ressaisie à la main.
""")

code(r"""
meta = json.loads((RACINE / "models" / "final_15min_metadonnees.json").read_text(encoding="utf-8"))

resume = {
    "maille": meta["maille"],
    "objective": meta["objective"],
    "metric": meta["metric"],
    "num_iterations": meta["num_iterations"],
    "arbres_construits": meta["arbres_construits"],
    "early_stopping": meta["early_stopping"],
    "validation_terminale": meta["validation_terminale"],
    "n_produits": meta["n_produits"],
    "n_features": meta["n_features"],
    "periode": f"{meta['periode_entrainement']['debut']} -> {meta['periode_entrainement']['fin']}",
    "n_jours": meta["periode_entrainement"]["n_jours"],
    "test_ouvert_a_l_entrainement": meta["test_scelle"]["test_ouvert"],
}
pd.Series(resume).to_frame("valeur")
""")

md(r"""
Points à retenir :

- `arbres_construits` vaut exactement `num_iterations` (1100) : **aucune
  troncature**, le modèle a bien été mené jusqu'au nombre verrouillé ;
- `early_stopping` et `validation_terminale` sont **False** : le modèle final
  s'entraîne sur tout le développement, sans fenêtre de validation ;
- `test_ouvert` était **False** au moment de l'entraînement.
""")

# ============================================================ 2. METRIC / OBJECTIVE
md(r"""
## 2. Audit `metric` / `objective`

C'est le point qui peut prêter à confusion. Les deux paramètres ont des rôles
**disjoints** :

| Paramètre | Rôle | Effet sur l'apprentissage |
|---|---|---|
| `objective: poisson` | **perte optimisée** | définit gradient et hessien → **ce que le modèle apprend** |
| `metric: l1` | **métrique d'évaluation** | aucun effet sur le gradient ; pilote seulement l'arrêt anticipé |

`metric: l1` vient de la **décision D-064** : LightGBM fait dépendre la métrique
d'arrêt de l'objectif (`poisson` → déviance de Poisson, `tweedie` → déviance de
Tweedie). Laisser ce défaut ferait varier **deux choses à la fois** — la perte et
la règle d'arrêt — et l'écart mesuré ne serait plus attribuable à la loi.

Preuve chiffrée au dossier (étape 8.5) : sous arrêt natif, Tweedie 1,7 s'arrête à
**62 itérations** et paraît catastrophique (+40,7 %) ; sous arrêt `l1`, **le même
objectif** tourne 1 610 itérations et gagne 1,24 %. La conclusion s'inverse sans
que la loi ait changé.
""")

code(r"""
# `metric: l1` a-t-il pu influencer le choix de num_iterations ?
controles = pd.DataFrame([
    ("LightGBM optimise-t-il bien Poisson ?", meta["objective"] == "poisson",
     "objective = poisson dans config, metadonnees et rapport final"),
    ("`metric` intervient-elle dans le choix de num_iterations ?", False,
     "1100 choisi sur `mae_projet` (moyenne NON PONDEREE par produit, D-026), "
     "pas sur la metrique l1 de LightGBM (reports/iterations_finales_10.md)"),
    ("`metric` a-t-elle influence l'early stopping du modele FINAL ?", False,
     "le modele final n'a aucun arret anticipe : valid_sets vide, "
     "early_stopping_rounds jamais transmis"),
    ("Critere reel de choix de num_iterations", True,
     "regret moyen minimal sur mae_projet : 0,804 % moyen / 3,934 % au pire cas"),
], columns=["controle", "reponse", "justification"])
controles
""")

md(r"""
L'étape 10 distingue explicitement **deux MAE**, et c'est ce qui tranche :

- **`mae_lgbm`** — la métrique `l1` calculée par LightGBM sur les lignes brutes,
  où un produit dense pèse 46 fois plus qu'un produit creux. Elle pilote l'arrêt
  anticipé pendant le backtesting ;
- **`mae_projet`** — la moyenne **non pondérée par produit** (D-026), restreinte
  aux produits servis et actifs. **C'est la métrique de décision**, et c'est sur
  elle que 1100 a été choisi.

Le rapport note lui-même que le `best_iteration` de LightGBM « n'est pas toujours
l'optimum du projet ».

> ### Verdict
> **`metric: l1` = cas A — simple métrique de suivi, sans problème.**
> Ni incohérence documentaire, ni problème méthodologique.
""")

# ============================================================ 3. COHERENCE A
md(r"""
## 3. Tableau de cohérence du modèle A

Confrontation de la configuration officielle, du backtesting, du notebook final,
de l'artefact et des rapports.
""")

code(r"""
coherence = pd.DataFrame([
    ("objective", "poisson", "poisson", "poisson", meta["objective"], "coherent"),
    ("metric", "l1 (D-064)", "l1, en dur, sans option", "l1", meta["metric"], "coherent, role = suivi"),
    ("num_iterations", "modele_final: 1100", "1100 = regret moyen min.", "1100 fixe",
     meta["num_iterations"], "verrouille"),
    ("early_stopping", "false", "actif (son role)", "valid_sets vide",
     meta["early_stopping"], "desactive au final"),
    ("n_features", "colonnes_exclues", "47", "verifier_features, ordre strict",
     meta["n_features"], "identiques"),
    ("categorielles", "produit, regime_tarifaire", "idem", "idem",
     ", ".join(meta["features_categorielles"]), "coherent"),
    ("learning_rate", "0.05", "0.05", "controle de conformite",
     meta["hyperparametres"]["learning_rate"], "coherent"),
    ("num_leaves", "63", "63", "controle de conformite",
     meta["hyperparametres"]["num_leaves"], "coherent"),
    ("min_data_in_leaf", "200", "200", "controle de conformite",
     meta["hyperparametres"]["min_data_in_leaf"], "coherent"),
    ("Optuna", "non lu (D-061)", "non applique", "non applique", "absent",
     "coherent, ecart nul"),
    ("periode entrainement", "date < date_debut_test", "11 fenetres", "tout le dev",
     f"{meta['periode_entrainement']['n_jours']} j", "dev uniquement"),
    ("test scelle", "2026-05-18", "jamais charge", "garde-fou verifier_hors_test",
     f"ouvert={meta['test_scelle']['test_ouvert']}", "aucune contamination"),
], columns=["Element", "Config", "Backtesting", "Notebook final", "Artefact", "Verdict"])
coherence
""")

md(r"""
**Le test scellé n'a pas influencé le modèle final.** L'artefact a été entraîné
le 2026-08-11 ; le test a été ouvert **ensuite**, à l'étape 12, sur le modèle
**gelé** — son empreinte SHA-256 est identique avant et après l'évaluation, et le
rapport précise qu'il est « une mesure, pas une sélection ».

> ### Conclusion partie 1
> **A = COHÉRENT.** Rien à modifier, rien à réentraîner, rien à retester.
""")

# ============================================================ 4. FEATURES C
md(r"""
## 4. Inventaire des features à la maille heure

**Le piège à éviter :** supposer que les 47 features du modèle A sont valables à
l'heure. Elles ne le sont pas — les lags et fenêtres glissantes sont définis
**en pas de la maille**, et `config.yaml` déclare des fenêtres propres à chaque
maille.
""")

code(r"""
from src.config_loader import load_config, maille_du_produit
from src.models import lightgbm_model as L

cfg = load_config()
h = pd.read_parquet(RACINE / "data" / "processed" / "features_horaire.parquet")
q = pd.read_parquet(RACINE / "data" / "processed" / "features_15min.parquet")

cols_h = L.colonnes_explicatives(h, cfg)
print(f"features explicatives a l'heure  : {len(cols_h)}")
print(f"features du modele A (15 min)    : {meta['n_features']}")
print(f"categorielles retenues           : {L.colonnes_categorielles(h, cfg)}")
print(f"perimetre d'entrainement 'heure'  : {L.perimetre_de_la_maille(cfg, 'heure')}")
""")

code(r"""
sh, sq = set(h.columns), set(q.columns)
pd.DataFrame({
    "specifiques 15 min (absentes a l'heure)": [sorted(sq - sh)],
    "specifiques heure (absentes a 15 min)": [sorted(sh - sq)],
}).T.rename(columns={0: "colonnes"})
""")

md(r"""
La correspondance est **fonctionnelle, pas nominale** :

| Rôle | Modèle A (15 min) | Modèle C (heure) |
|---|---|---|
| pas précédent | `lag_1` | `lag_1` |
| veille, même créneau | `lag_96` | `lag_24` |
| semaine précédente | `lag_672` | `lag_168` |
| deux semaines | `lag_1344` | — |
| fenêtre courte | `moy_4` / `ect_4` | `moy_3` / `ect_3` |
| demi-journée | `moy_24` / `ect_24` | `moy_12` / `ect_12` |
| journée | `moy_96` / `ect_96` | `moy_24` / `ect_24` |
| semaine | `moy_672` / `ect_672` | `moy_168` / `ect_168` |
| profil intra-journalier | `moy_meme_creneau_7j`, `_28j` | identiques |

Toutes les variables calendaires (jour, mois, Ramadan, Aïd, fériés, régime
tarifaire) sont **communes aux deux mailles** : elles dépendent de la date, pas
du pas de temps.

**Résultat : 43 features explicatives à l'heure**, dont 2 catégorielles natives.
""")

code(r"""
# La liste est celle qui a REELLEMENT servi aux experiences C :
# _exp_sgC/a2_integration.py passe par la meme fonction colonnes_explicatives.
pd.Series(cols_h, name="feature").to_frame().assign(rang=lambda d: range(1, len(d) + 1))
""")

# ============================================================ 5. ANTI-LEAKAGE
md(r"""
## 5. Contrôles anti-leakage (maille heure)

Chaque variable est **reconstruite indépendamment** à partir de la cible brute,
puis comparée à la valeur stockée, sur les 5 produits du sous-groupe C.

Le mécanisme est structurellement sain : `ajouter_fenetres_glissantes` applique
`shift(1)` **avant** `rolling` — la période courante n'entre jamais dans sa
propre fenêtre — et `verifier_tri` refuse un panel mal trié.
""")

code(r"""
leak = pd.read_csv(RACINE / "_prep_C" / "c2_controles_leakage.csv")
print(f"{len(leak)} controles | OK : {(leak.resultat == 'OK').sum()}")
leak
""")

md(r"""
> **Note sur l'amorce.** Les toutes premières lignes de chaque série montrent un
> écart avec la reconstruction. Ce n'est **pas une fuite** mais l'inverse : le
> fichier chargé démarre au 2025-01-08 alors que `lag_1` y vaut déjà 1,0 — le
> builder disposait d'un historique **antérieur** au fichier, la reconstruction
> repart de zéro. Ces lignes sont antérieures de 8 à 9 mois à la première
> validation officielle (2025-10-06) : elles ne sont jamais évaluées.

**Aucune fuite détectée.**
""")

# ============================================================ 6. PROTOCOLE C3
md(r"""
## 6. Protocole de backtesting du modèle C

- plis **officiels**, non modifiés (`generer_plis`) ;
- hyperparamètres **figés** de `config.yaml` (Optuna non appliqué, D-061) ;
- graine 42 ; `metric: l1` (D-064) ; périmètre inchangé ;
- `charger_test()` **jamais** appelé.

**Contrôle de reproductibilité du dispositif :** avec l'arrêt anticipé actif, les
tailles obtenues sont **171 / 204 / 206 / 229** arbres — identiques à celles
publiées dans `reports/modelisation_sous_groupe_C.md` (variante V1).

Pour lire la courbe **complète**, l'arrêt anticipé a été neutralisé sur une
**copie mémoire** de la configuration (`config.yaml` n'est pas touché) afin de
construire 2000 arbres par pli ; `predict(num_iteration=n)` tronque ensuite
l'ensemble, ce qui donne exactement le modèle qu'on aurait obtenu en s'arrêtant
à *n*. **C'est la méthode de l'étape 10 du modèle A**, transposée sans
modification.
""")

code(r"""
par_pli = pd.read_csv(RACINE / "_prep_C" / "c3_par_pli_produit.csv")
synth_pli = (par_pli.groupby("pli")
             .agg(best_iteration=("arbres", "first"),
                  mae=("mae", "mean"), biais=("biais", "mean"),
                  deviance_poisson=("deviance_poisson", "mean"),
                  ratio_volume=("ratio_volume", "mean")))
synth_pli.round(4)
""")

# ============================================================ 7. RESULTATS
md(r"""
## 7. Résultats par pli et courbe de regret

Le **regret** d'un pli à *n* itérations est l'écart relatif entre son MAE à *n*
et le meilleur MAE qu'il pouvait atteindre. La métrique est `mae_projet` — la
moyenne **non pondérée par produit** (D-026), comme pour le modèle A.
""")

code(r"""
crb = pd.read_csv(RACINE / "_prep_C" / "c3_courbe_iterations.csv")
piv = crb.pivot(index="iterations", columns="pli", values="mae_projet")
print("optimum par pli :", {int(c): int(piv[c].idxmin()) for c in piv.columns})
piv.round(4)
""")

code(r"""
regret = pd.read_csv(RACINE / "_prep_C" / "c3_regret.csv")
regret.round(4)
""")

md(r"""
Deux lectures qui **confirment** le choix sans le modifier :

1. **Le MAE est plat** entre 250 et 600 itérations (`mae_projet` varie de 0,6531
   à 0,6537, soit moins de 0,1 %) ;
2. **Le biais et le ratio de volume se dégradent de façon monotone** avec les
   itérations : ratio 0,972 à 100 → 0,897 à 2000, c'est-à-dire une
   sous-prévision croissante — le mauvais sens pour du dimensionnement de
   guichet.

C'est le même constat que celui qui a tranché la sélection finale : **le critère
qui départage n'est pas le MAE mais le biais.**
""")

# ============================================================ 8. REGLE
md(r"""
## 8. Règle de choix de `num_iterations`

**La règle du modèle A s'applique sans adaptation**, et elle était
**pré-enregistrée** avant de regarder le résultat :

> Minimiser le **regret moyen** sur `mae_projet`, le regret d'un pli étant
> l'écart relatif entre son MAE à *n* et le meilleur MAE qu'il pouvait atteindre.

Aucune règle nouvelle n'a été inventée. Aucun pli n'a été choisi individuellement.
""")

code(r"""
choix = pd.DataFrame([
    ("Regle du projet — regret MOYEN minimal",
     int(regret.loc[regret.regret_moyen_pct.idxmin(), "iterations"]),
     round(regret.regret_moyen_pct.min(), 3),
     round(regret.loc[regret.regret_moyen_pct.idxmin(), "regret_max_pct"], 3),
     "RETENU"),
    ("Variante minimax — regret MAXIMAL minimal",
     int(regret.loc[regret.regret_max_pct.idxmin(), "iterations"]),
     round(regret.loc[regret.regret_max_pct.idxmin(), "regret_moyen_pct"], 3),
     round(regret.regret_max_pct.min(), 3),
     "mentionne, non retenu"),
    ("Moyenne des best_iteration (arret l1)",
     int(synth_pli.best_iteration.mean()), None, None, "choix par defaut, ecarte"),
], columns=["critere", "iterations", "regret_moyen_pct", "regret_max_pct", "statut"])
choix
""")

md(r"""
> ### Résultat
> **`num_iterations = 300`** — regret moyen **0,176 %**, regret max **0,615 %**.
>
> La dispersion des optima par pli (300 / 250 / 300 / 600) est d'un facteur
> **2,4**, bien plus resserrée que le facteur 4,4 observé sur le modèle A
> (411 → 1828). Le choix est donc plus stable que celui de A.

**Ce chiffre n'est pas encore verrouillé** : la règle était pré-enregistrée, mais
la valeur doit être validée par l'encadrant et actée au registre des décisions.
""")

code(r"""
detail = pd.read_csv(RACINE / "_prep_C" / "c3_detail_par_produit.csv")
detail[detail.iterations == 300].groupby("produit")[
    ["mae", "biais", "deviance_poisson", "ratio_volume"]].mean().round(4)
""")

md(r"""
Aucun ratio de volume aberrant. Seul point de vigilance : **Alimentation carte
Floussy Propre** (ratio 0,864, biais −0,0797) — la sous-prévision la plus marquée
des cinq produits.
""")

# ============================================================ 9. CONFIG CANDIDATE
md(r"""
## 9. Configuration candidate du futur modèle C

**Non appliquée.** `config/config.yaml` n'est pas modifié.
""")

code(r"""
candidate = pd.Series({
    "maille": "heure",
    "perimetre_entrainement": L.perimetre_de_la_maille(cfg, "heure"),
    "n_produits": 5,
    "objective": "poisson",
    "metric": "l1 (D-064)",
    "n_features": len(cols_h),
    "categorielles": ", ".join(L.colonnes_categorielles(h, cfg)),
    "hyperparametres": "ceux de modele_lgbm, inchanges (D-061)",
    "num_iterations": "300 (A VALIDER)",
    "early_stopping": False,
    "seed": 42,
    "entrainement": "tout le developpement, date < 2026-05-18",
}, name="valeur").to_frame()
candidate
""")

# ============================================================ 10. RESTE A FAIRE
md(r"""
## 10. Décisions et points restant à verrouiller

| # | Point | État |
|---|---|---|
| 1 | `num_iterations = 300` | **à valider par l'encadrant** — règle pré-enregistrée, valeur non actée |
| 2 | Arbitrage regret moyen (300) vs minimax (400) | le projet a toujours retenu le regret moyen ; à confirmer pour C |
| 3 | Décision formelle au registre `docs/decisions.md` | à rédiger, sur le modèle de D-065 |
| 4 | Section `modele_final_heure` dans `config.yaml` | non créée |
| 5 | `verifier_features` étendu à 43 variables pour la maille heure | aujourd'hui codé en dur sur les 47 de la maille 15 min |
| 6 | Sort du sous-groupe B | en attente d'arbitrage, sans effet sur C |

### Ce qui est acquis

- périmètre et maille : **vérifiés par assertion** (les produits servis à l'heure
  *sont* le sous-groupe C) ;
- liste des 43 features : **mesurée**, imposée par la maille, pas discrétionnaire ;
- anti-leakage : **aucune fuite** sur 20 contrôles ;
- courbe de regret : **complète sur les 4 plis officiels** ;
- hyperparamètres : figés, Optuna écarté par D-061.

### Ce qui n'a PAS été fait, volontairement

Aucun modèle final C, aucun `models/final_heure.txt`, aucun appel à
`charger_test()`, aucun Optuna, aucune autre famille de modèles, aucune reprise
de l'étude 15 min vs 1 h, aucune modification des plis, du périmètre ou du code
officiel.
""")

# ============================================================ ECRITURE
notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python",
                       "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

sortie = Path(__file__).resolve().parent / "preparation_modele_C.ipynb"
sortie.write_text(json.dumps(notebook, ensure_ascii=False, indent=1),
                  encoding="utf-8")
print(f"Ecrit : {sortie} ({len(cells)} cellules)")
