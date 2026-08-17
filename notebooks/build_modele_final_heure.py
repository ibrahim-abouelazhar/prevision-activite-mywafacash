"""Génère notebooks/10_modele_final_heure.ipynb — entraînement final du modèle C.

Contrairement au notebook du modèle A (`build_10.py`), qui est un document de
synthèse en lecture seule, celui-ci est le notebook **reproductible
d'entraînement** : il exécute réellement le pipeline `run_final_heure`, écrit
l'artefact et calcule son SHA-256.

Il ne contient AUCUN appel à `charger_test()` et aucune métrique de test.
"""
import json
from pathlib import Path

cells = []


def md(source):
    cells.append({
        "cell_type": "markdown", "metadata": {},
        "source": source.strip("\n").splitlines(keepends=True),
    })


def code(source):
    cells.append({
        "cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
        "source": source.strip("\n").splitlines(keepends=True),
    })


# ---------------------------------------------------------------- 1. Présentation
md(r"""
# Modèle final horaire — modèle C — entraînement et gel

**Stage PFA Wafacash Maroc — prévision de l'activité MyWafacash multi-produits**

> ## ⚠️ LE TEST SCELLÉ N'EST PAS OUVERT DANS CE NOTEBOOK
>
> `charger_test()` n'est appelé nulle part. Aucune métrique n'est calculée sur la
> période 2026-05-18 → 2026-07-27. Ce notebook **entraîne et gèle** l'artefact ;
> son évaluation est une **étape séparée**, qui interviendra après le gel.
>
> ```
> ENTRAÎNEMENT FINAL → ARTEFACT GELÉ → SHA-256 → ÉVALUATION DU TEST (étape suivante)
> ```

## Objectif

Produire le **modèle final du sous-groupe C** : le second et dernier modèle ML du
projet, après le modèle A à 15 minutes (déjà final et gelé, non touché ici).

Ce notebook est exécutable **de haut en bas** et constitue la trace reproductible
de l'entraînement.

## Architecture

| Élément | Valeur | Décision |
|---|---|---|
| Modèle | LightGBM **global multi-produits** | `selection_modeles_finaux` |
| Objectif | `poisson` | D-067 |
| Maille d'**apprentissage** | **heure** | D-067 |
| Maille de **service** | heure (restitution 15 min par clé ÷4, étape séparée) | — |
| Produits | **5** | sous-groupe C |
| Périmètre d'entraînement | `produits_servis` | D-059 |
| Variables | **43**, noms **et ordre** figés | D-067 |
| Catégorielles natives | `produit`, `regime_tarifaire` | — |
| Hyperparamètres | ceux, figés, de `modele_lgbm` | D-061 |
| `num_iterations` | **300**, fixe | D-067 |
| Arrêt anticipé | **désactivé** | D-067 |
| Graine | 42 | protocole |
| Entraînement | **tout le développement**, `date < 2026-05-18` | protocole |

## Les 5 produits

1. `Virement émis vers un confrère`
2. `Virement émis vers AWB`
3. `distribution cash express`
4. `resiliation`
5. `Alimentation carte Floussy Propre`

La liste n'est **écrite nulle part dans le code** : elle se déduit de
`maille_prevision` via `maille_du_produit`, source unique de vérité. Elle est
*affichée* et *vérifiée* plus bas, jamais imposée.

## Ce que ce notebook ne fait pas

Les choix ci-dessous sont **déjà tranchés** et ne sont pas rejoués ici :
sélection de la maille (15 min vs 1 h), choix de la famille LightGBM Poisson,
recherche de variables, réglage d'hyperparamètres, détermination des 300
itérations. Voir §11 pour les renvois.
""")

code(r"""
from pathlib import Path
import json
import logging
import sys

import numpy as np
import pandas as pd

import os

RACINE = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))
# Le pipeline lit `config/config.yaml` et les chemins de `config.yaml` en
# RELATIF depuis la racine du projet. On s'y place, pour que le notebook donne
# le même résultat qu'il soit lancé depuis `notebooks/` ou depuis la racine.
os.chdir(RACINE)

from src.config_loader import (
    fixer_graines,
    load_config,
    maille_du_produit,
    parametres_modele_final_heure,
)
from src.models import lightgbm_model as lgbm
from src.models import run_final_heure as rfh

logging.basicConfig(level=logging.INFO, format="%(levelname)-8s %(name)s — %(message)s")
pd.set_option("display.max_columns", 60)
pd.set_option("display.width", 170)

config = load_config()
graine = fixer_graines(config)
print(f"Configuration chargée. Graine appliquée : {graine}")
""")

# ---------------------------------------------------------------- 2. Configuration
md(r"""
## 2. Configuration verrouillée

Tout ce qui suit est lu dans `config/config.yaml` §`modele_final_heure` (D-067) et
dans `modele_lgbm` — **rien n'est écrit en dur dans ce notebook**.

`verifier_coherence_declarative` confronte la configuration déclarée aux
constantes du module `run_final_heure` : le désaccord **lève**, il ne se résout
pas silencieusement en faveur de l'une ou de l'autre.
""")

code(r"""
declare = parametres_modele_final_heure(config)
rfh.verifier_coherence_declarative(config)   # lève si config.yaml et le module divergent
rfh.verifier_maille(config)                  # maille = heure, périmètre = produits_servis

print("=== Section modele_final_heure (config.yaml) ===")
for cle, valeur in declare.items():
    print(f"  {cle:24s} : {valeur}")

parametres = rfh.verifier_configuration(config)
print("\n=== Hyperparamètres RÉELLEMENT transmis à LightGBM ===")
for cle, valeur in sorted(parametres.items()):
    print(f"  {cle:24s} : {valeur}")

print("\n=== Contrôles de configuration ===")
print(f"  objective                : {declare['objective']}")
print(f"  metric                   : {declare['metric']}  (D-064, aucune métrique évaluée ici)")
print(f"  num_iterations           : {declare['num_iterations']}  (FIXE)")
print(f"  early_stopping           : {declare['early_stopping']}")
print(f"  seed                     : {parametres['seed']}")
print(f"  périmètre d'entraînement : {lgbm.perimetre_de_la_maille(config, 'heure')}")
assert declare["num_iterations"] == 300
assert declare["early_stopping"] is False
assert declare["objective"] == "poisson"
assert parametres["seed"] == 42
assert not any(
    c in parametres for c in ("early_stopping_round", "early_stopping_rounds")
), "Un paramètre d'arrêt anticipé a survécu."
print("\n✅ Configuration conforme à D-067.")
""")

md(r"""
### Les 43 variables attendues, dans leur ordre contractuel

L'**ordre** fait partie du contrat : LightGBM stocke ses variables par position.
Il diffère de celui du modèle A dès la 2ᵉ position — un jeu horaire servi dans
l'ordre 15 minutes prédirait faux **sans lever d'erreur**.
""")

code(r"""
attendues = rfh.FEATURES_ATTENDUES_HEURE
print(f"{len(attendues)} variables attendues (modèle C, maille heure) :\n")
for rang, nom in enumerate(attendues, start=1):
    marque = "  ⟵ catégorielle native" if nom in rfh.CATEGORIELLES_ATTENDUES else ""
    print(f"  {rang:2d}. {nom}{marque}")

# La différence avec le modèle A n'est PAS un sous-ensemble : les décalages et
# fenêtres sont définis en pas de la maille.
from src.models import run_final as rf

communes = set(attendues) & set(rf.FEATURES_ATTENDUES)
print(f"\nModèle A : {len(rf.FEATURES_ATTENDUES)} variables · Modèle C : {len(attendues)}")
print(f"Communes : {len(communes)} · propres à C : {sorted(set(attendues) - communes)}")
print(f"Propres à A : {sorted(set(rf.FEATURES_ATTENDUES) - communes)}")
print(f"\nRang de 'creneau' — A : {rf.FEATURES_ATTENDUES.index('creneau')} · "
      f"C : {attendues.index('creneau')}  ⟵ l'ordre diffère, d'où le contrôle strict")
""")

# ---------------------------------------------------------------- 3. Données
md(r"""
## 3. Chargement des données — développement UNIQUEMENT

`charger_developpement` enchaîne deux barrières volontairement redondantes :

1. `decouper_developpement` filtre sur `date < decoupage.date_debut_test` ;
2. `verifier_hors_test` **constate** que le filtre a opéré, sur le maximum des
   dates réellement présentes — pas sur les bornes théoriques d'un découpage.

`charger_test()` n'est pas appelé, et ne l'est nulle part dans le module.
""")

code(r"""
developpement = rfh.charger_developpement(config)

date_max = pd.Timestamp(developpement["date"].max())
date_min = pd.Timestamp(developpement["date"].min())
frontiere = pd.Timestamp(config["decoupage"]["date_debut_test"])

print(f"Lignes chargées      : {len(developpement):,}".replace(",", " "))
print(f"Période              : {date_min.date()} → {date_max.date()}")
print(f"Frontière du test    : {frontiere.date()} (SCELLÉE)")

# ASSERTION OBLIGATOIRE — aucune donnée du test scellé n'est chargée.
assert date_max < frontiere, (
    f"FUITE DE TEST : donnée au {date_max.date()}, frontière {frontiere.date()}"
)
assert date_max <= pd.Timestamp("2026-05-17 23:59:59")
print(f"\n✅ max(date_train) = {date_max} < {frontiere.date()} — test scellé non touché.")

# Contrôle du sens inverse : le module n'a aucun chemin vers le test.
source = (RACINE / "src" / "models" / "run_final_heure.py").read_text(encoding="utf-8")
import io, tokenize
code_seul = "\n".join(
    j.string for j in tokenize.generate_tokens(io.StringIO(source).readline)
    if j.type not in (tokenize.COMMENT, tokenize.STRING)
)
assert "charger_test" not in code_seul, "Le module appelle charger_test !"
print("✅ `charger_test` n'apparaît dans aucun code du pipeline C.")
""")

# ---------------------------------------------------------------- 4. Produits
md(r"""
## 4. Sélection des 5 produits

Le filtrage est fait par `filtrer_perimetre_entrainement` sous le périmètre
`produits_servis` (D-059) : un produit appartient au sous-groupe C **si et
seulement si** `maille_prevision` le sert à l'heure. Aucune liste n'est écrite.

`verifier_perimetre_heure` refuse ensuite tout produit étranger **et** tout écart
d'effectif : un produit déporté vers une autre maille sans décision fait échouer
le pipeline au lieu de le laisser dériver en silence.
""")

code(r"""
avant = developpement["produit"].astype(str).nunique()
travail = rfh.preparer(config, developpement)   # périmètre + cibles NA + catégorielles
retenus = rfh.verifier_perimetre_heure(config, travail)

print(f"Produits présents à la maille heure : {avant}")
print(f"Produits retenus (produits_servis)  : {len(retenus)}\n")
for nom in retenus:
    print(f"  · {nom}  →  maille déclarée : {maille_du_produit(config, nom)}")

assert len(retenus) == 5, f"{len(retenus)} produits au lieu de 5"
assert all(maille_du_produit(config, p) == "heure" for p in retenus)
print("\n✅ 5 produits exacts, tous servis à la maille heure.")

# Volumétrie par produit, sur le développement.
volumetrie = (
    travail.groupby("produit", observed=True)["nb_transactions"]
    .agg(lignes="size", total="sum", moyenne="mean", part_zeros=lambda s: (s == 0).mean())
    .assign(part_zeros=lambda d: (100 * d["part_zeros"]).round(1))
    .sort_values("total", ascending=False)
)
volumetrie
""")

# ---------------------------------------------------------------- 5. Features
md(r"""
## 5. Préparation des variables — 43, noms et ordre

`colonnes_explicatives` déduit les variables du schéma du jeu horaire, en
retirant la cible, les clés, les marqueurs et les préfixes `pred_*` des
baselines. La liste obtenue est ensuite confrontée au contrat de D-067.
""")

code(r"""
colonnes = lgbm.colonnes_explicatives(travail, config)
categorielles = lgbm.colonnes_categorielles(travail, config)

# Garde-fou officiel du modèle C : nombre, noms, ORDRE.
rfh.verifier_features_heure(colonnes, config=config)
rfh.verifier_categorielles(categorielles)

print(f"Variables explicatives : {len(colonnes)}")
print(f"Catégorielles natives  : {categorielles}")
print(f"Ordre conforme         : {tuple(colonnes) == rfh.FEATURES_ATTENDUES_HEURE}")

assert len(colonnes) == 43
assert tuple(colonnes) == rfh.FEATURES_ATTENDUES_HEURE
assert categorielles == ["produit", "regime_tarifaire"]
print("\n✅ 43 variables, noms et ordre conformes au backtesting horaire.")

# Le garde-fou de C refuse le jeu de A, et réciproquement : les deux modèles
# gardent chacun leur contrôle, aucun n'est relâché par l'existence de l'autre.
for libelle, fonction, jeu in (
    ("garde-fou C sur les 47 de A", rfh.verifier_features_heure, list(rf.FEATURES_ATTENDUES)),
    ("garde-fou A sur les 43 de C", rf.verifier_features, list(rfh.FEATURES_ATTENDUES_HEURE)),
):
    try:
        fonction(jeu)
    except ValueError:
        print(f"✅ {libelle} : refusé, comme attendu.")
    else:
        raise AssertionError(f"{libelle} : aurait dû lever !")
""")

# ---------------------------------------------------------------- 6. Anti-leakage
md(r"""
## 6. Contrôles anti-leakage

Les garde-fous **officiels** du projet sont réutilisés, pas réécrits.

L'audit complet des 20 contrôles de reconstruction (lags, fenêtres glissantes,
déterminisme calendaire, étanchéité des 4 plis) a déjà été mené sur ce jeu
horaire : `reports/audit_modele_A_preparation_C.md` §C2, **aucune fuite
détectée**, écart max 3,8 × 10⁻⁷. Il n'est pas rejoué ici ; les contrôles
ci-dessous vérifient que **ce jeu-ci**, celui qui part à l'entraînement, respecte
les mêmes invariants.
""")

code(r"""
controles = []

# (a) Aucune donnée du test scellé, re-vérifiée sur le jeu final de travail.
rfh.verifier_hors_test(config, travail, "jeu d'entraînement final")
controles.append(("Aucune ligne ≥ 2026-05-18", pd.Timestamp(travail["date"].max()) < frontiere))

# (b) Aucune colonne interdite ne survit dans X.
interdites = [c for c in colonnes if c in rfh.COLONNES_INTERDITES]
prefixes = [c for c in colonnes if c.startswith(rfh.PREFIXES_INTERDITS)]
controles.append(("Aucune colonne interdite (cible, date, marqueurs)", not interdites))
controles.append(("Aucune baseline `pred_*` en variable", not prefixes))

# (c) La cible n'est reproduite par aucune variable (corrélation parfaite).
numeriques = [c for c in colonnes if c not in categorielles]
echantillon = travail.sample(min(50_000, len(travail)), random_state=42)
cible = echantillon["nb_transactions"].astype("float64")
suspectes = []
for nom in numeriques:
    serie = pd.to_numeric(echantillon[nom], errors="coerce").astype("float64")
    if serie.notna().sum() > 100:
        r = np.corrcoef(serie[serie.notna() & cible.notna()],
                        cible[serie.notna() & cible.notna()])[0, 1]
        if abs(r) > 0.999:
            suspectes.append((nom, round(float(r), 6)))
controles.append((f"Aucune variable ne reproduit la cible (|r| > 0,999)", not suspectes))

# (d) Aucune cible inconnue n'entre dans l'apprentissage.
controles.append(("Aucune cible NA dans l'entraînement", not travail["nb_transactions"].isna().any()))

# (e) Le tri du panel est celui que les lags supposent.
trie = travail.sort_values(["produit", "date"], kind="mergesort")
controles.append(("Panel trié (produit, date)", trie.index.equals(travail.index)))

for libelle, ok in controles:
    print(f"  {'✅' if ok else '❌'} {libelle}")
if suspectes:
    print(f"\n  Variables suspectes : {suspectes}")
assert all(ok for _, ok in controles), "Un contrôle anti-leakage a échoué."
print("\n✅ Tous les contrôles anti-leakage passent.")
""")

md(r"""
### Les `NA` de variable sont conservés — et ce n'est pas un oubli

Le projet distingue **deux natures** de valeur manquante (D-007) :

| Nature | Origine | Traitement |
|---|---|---|
| `NA` de **cible** | masque d'anomalie | la ligne **sort** de l'entraînement |
| `NA` de **variable** | montée en charge, fenêtre calendaire restreinte | **conservé**, LightGBM le gère nativement |

**Ne jamais remplir par zéro** : un zéro signifie une absence réelle d'activité ;
le confondre avec l'inconnu détruirait le contrat de données du projet.
""")

code(r"""
X_apercu = lgbm._matrice(travail, colonnes)
manquants = (
    X_apercu.isna().sum().loc[lambda s: s > 0]
    .to_frame("n_na").assign(part_pct=lambda d: (100 * d["n_na"] / len(X_apercu)).round(2))
    .sort_values("n_na", ascending=False)
)
print(f"Lignes d'entraînement : {len(X_apercu):,}".replace(",", " "))
print(f"Colonnes portant des NA de variable : {len(manquants)} sur {len(colonnes)}\n")
print(manquants.to_string() if len(manquants) else "  (aucune)")
print("\nCes NA sont ATTENDUS : amorce des lags et des fenêtres glissantes en début")
print("de série. Ils ne sont jamais remplacés par zéro.")
""")

# ---------------------------------------------------------------- 7. Entraînement
md(r"""
## 7. Entraînement FINAL

Un **seul** modèle global : LightGBM Poisson, 5 produits, maille heure,
**300 arbres**, arrêt anticipé **OFF**.

Le modèle est entraîné sur **tout le développement** — aucun pli de validation
n'est mis de côté. `valid_sets` est vide et aucun callback n'est posé : rien ne
peut tronquer le booster. C'est la conséquence directe de D-067 : 300 a déjà été
choisi sur les 4 plis officiels, il n'y a plus rien à décider ici.
""")

code(r"""
%%time
resultat = rfh.entrainer_final(config, travail)
modele = resultat.modele
print(f"\nModèle entraîné : {modele.num_trees()} arbres")
""")

# ---------------------------------------------------------------- 8. Contrôles post
md(r"""
## 8. Contrôles post-entraînement

Le contrôle porte sur le **booster réellement construit**, pas sur l'intention
déclarée : c'est la seule façon de détecter une troncature silencieuse.
""")

code(r"""
meta = resultat.metadonnees
dates_train = pd.to_datetime(travail["date"])

verifications = [
    ("Arbres réellement construits = 300", modele.num_trees() == 300),
    ("num_iterations déclaré = 300", meta["num_iterations"] == 300),
    ("objective = poisson", meta["objective"] == "poisson"),
    ("early_stopping désactivé", meta["early_stopping"] is False),
    ("Aucune validation terminale", meta["validation_terminale"] is False),
    ("Nombre de variables = 43", modele.num_feature() == 43 == meta["n_features"]),
    ("Ordre des variables conservé",
     tuple(modele.feature_name()) == rfh.FEATURES_ATTENDUES_HEURE),
    ("Produits = 5", meta["n_produits"] == 5),
    ("Maille = heure", meta["maille"] == "heure"),
    ("Périmètre = produits_servis", meta["perimetre_entrainement"] == "produits_servis"),
    ("Catégorielles = produit, regime_tarifaire",
     meta["features_categorielles"] == ["produit", "regime_tarifaire"]),
    ("Graine = 42", meta["reproductibilite"]["seed"] == 42),
    ("Aucune donnée ≥ 2026-05-18", dates_train.max() < frontiere),
    ("Test scellé déclaré NON ouvert", meta["test_scelle"]["test_ouvert"] is False),
]
for libelle, ok in verifications:
    print(f"  {'✅' if ok else '❌'} {libelle}")
assert all(ok for _, ok in verifications), "Un contrôle post-entraînement a échoué."

print(f"\nPériode d'entraînement : {meta['periode_entrainement']['debut']} → "
      f"{meta['periode_entrainement']['fin']} "
      f"({meta['periode_entrainement']['n_jours']} jours, "
      f"{meta['periode_entrainement']['n_lignes']:,} lignes)".replace(",", " "))
""")

md(r"""
### Prévisions sur l'entraînement — contrôle de sanité, pas une performance

Les chiffres ci-dessous sont calculés **sur les données d'apprentissage** : ils
ne mesurent aucune capacité de généralisation et **ne sont pas** une performance.
Ils servent à détecter un modèle dégénéré — constante, prévisions nulles, volume
aberrant — qui passerait autrement inaperçu jusqu'à l'évaluation finale.
""")

code(r"""
previsions = rfh.predire(modele, travail, resultat.features, config=config)
reel = travail["nb_transactions"].astype("float64").to_numpy()

print(f"Prévisions            : {len(previsions):,}".replace(",", " "))
print(f"  min / médiane / max : {previsions.min():.4f} / "
      f"{np.median(previsions):.4f} / {previsions.max():.2f}")
print(f"  valeurs négatives   : {(previsions < 0).sum()}  (Poisson ⇒ toujours ≥ 0)")
print(f"  NaN                 : {np.isnan(previsions).sum()}")
print(f"\nRatio de volume (Σprév / Σréel) : {previsions.sum() / reel.sum():.4f}")
print(f"Prévisions distinctes           : {len(np.unique(np.round(previsions, 6))):,}"
      .replace(",", " "))

assert not np.isnan(previsions).any(), "NaN dans les prévisions"
assert (previsions >= 0).all(), "Prévision négative sous objectif Poisson"
assert len(np.unique(np.round(previsions, 6))) > 100, "Modèle dégénéré (quasi-constante)"
print("\n✅ Aucune prévision négative, aucun NaN, modèle non dégénéré.")
""")

code(r"""
# Importance des variables au sens du GAIN (et non du nombre de splits, qui
# favorise mécaniquement les variables à forte cardinalité).
importance = (
    pd.DataFrame({
        "variable": modele.feature_name(),
        "gain": modele.feature_importance(importance_type="gain"),
        "splits": modele.feature_importance(importance_type="split"),
    })
    .assign(gain_pct=lambda d: (100 * d["gain"] / d["gain"].sum()).round(2))
    .sort_values("gain", ascending=False)
    .reset_index(drop=True)
)
print("15 variables les plus contributives (gain) :")
importance.head(15)
""")

# ---------------------------------------------------------------- 9. Sauvegarde
md(r"""
## 9. Sauvegarde de l'artefact et 10. Gel

`sauvegarder` procède dans un ordre qui n'est pas indifférent :

1. le modèle est écrit au format **texte natif LightGBM** — lisible et
   rechargeable sans dépendre de la version de Python ni de pandas ;
2. le **SHA-256 est calculé sur le fichier livré** — un condensat calculé sur
   autre chose que le fichier ne prouverait rien ;
3. les métadonnées sont écrites **en dernier**, condensat inclus.
""")

code(r"""
chemin_modele, chemin_meta, sha256 = rfh.sauvegarder(resultat, *rfh.chemins_sortie(config))

print(f"Artefact     : {chemin_modele}")
print(f"Métadonnées  : {chemin_meta}")
print(f"Taille       : {chemin_modele.stat().st_size:,} octets".replace(",", " "))
print(f"\nSHA-256      : {sha256}")

# Le condensat doit être reproductible par relecture du fichier écrit.
assert sha256 == rfh.sha256_fichier(chemin_modele)
assert len(sha256) == 64
print("\n✅ Condensat vérifié par relecture du fichier.")
""")

md(r"""
### Gel de l'artefact

Le SHA-256 ci-dessus est calculé **avant toute ouverture du test scellé**. Il est
publié dans `reports/entrainement_final_heure.md` et devra être **identique**
après l'évaluation finale : c'est ce qui prouve que le modèle évalué est bien
celui qui a été gelé ici, et qu'aucun réglage n'a suivi l'observation d'un
résultat de test.
""")

code(r"""
metadonnees = json.loads(chemin_meta.read_text(encoding="utf-8"))

print("=== MÉTADONNÉES DE GEL ===")
print(f"  modèle               : {metadonnees['modele']}")
print(f"  date d'entraînement  : {metadonnees['date_entrainement']}")
print(f"  maille               : {metadonnees['maille']}")
print(f"  période              : {metadonnees['periode_entrainement']['debut']} → "
      f"{metadonnees['periode_entrainement']['fin']}")
print(f"  produits             : {metadonnees['n_produits']}")
print(f"  variables            : {metadonnees['n_features']}")
print(f"  objective / metric   : {metadonnees['objective']} / {metadonnees['metric']}")
print(f"  num_iterations       : {metadonnees['num_iterations']} "
      f"(arbres construits : {metadonnees['arbres_construits']})")
print(f"  early_stopping       : {metadonnees['early_stopping']}")
print(f"  graine               : {metadonnees['reproductibilite']['seed']}")
print(f"  configuration        : {metadonnees['reproductibilite']['section_configuration']}")
print(f"  SHA-256              : {metadonnees['artefact']['sha256']}")
print(f"\n  STATUT DU TEST       : {metadonnees['test_scelle']['statut']}")
print(f"  test_ouvert          : {metadonnees['test_scelle']['test_ouvert']}")

assert metadonnees["test_scelle"]["test_ouvert"] is False
assert metadonnees["artefact"]["sha256"] == sha256
""")

# ---------------------------------------------------------------- 11. Bilan
md(r"""
## 11. Vérification finale
""")

code(r"""
tableau = [
    ("5 produits exacts", meta["n_produits"] == 5),
    ("Maille heure", meta["maille"] == "heure"),
    ("43 features", meta["n_features"] == 43),
    ("Feature order", tuple(modele.feature_name()) == rfh.FEATURES_ATTENDUES_HEURE),
    ("Objective Poisson", meta["objective"] == "poisson"),
    ("300 iterations", modele.num_trees() == 300),
    ("Early stopping OFF", meta["early_stopping"] is False),
    ("Seed 42", meta["reproductibilite"]["seed"] == 42),
    ("Développement uniquement", meta["perimetre_entrainement"] == "produits_servis"),
    ("max date < 2026-05-18", pd.Timestamp(travail["date"].max()) < frontiere),
    ("Test scellé non chargé", meta["test_scelle"]["test_ouvert"] is False),
    ("Artefact créé", chemin_modele.exists()),
    ("Métadonnées créées", chemin_meta.exists()),
    ("SHA-256 calculé", len(sha256) == 64),
]
largeur = max(len(libelle) for libelle, _ in tableau)
print(f"| {'Contrôle'.ljust(largeur)} | Résultat |")
print(f"|{'-' * (largeur + 2)}|----------|")
for libelle, ok in tableau:
    print(f"| {libelle.ljust(largeur)} | {'✅ OK' if ok else '❌ ÉCHEC':8s} |")

assert all(ok for _, ok in tableau)
print(f"\nSHA-256 : {sha256}")
""")

md(r"""
## Conclusion

### MODÈLE A
**FINAL — ne pas modifier.** `models/final_15min.txt`, 13 produits, 15 minutes,
47 variables, 1100 itérations. Ni touché ni réentraîné par ce notebook.

### MODÈLE C
**ENTRAÎNÉ ET GELÉ — PRÊT POUR L'ÉVALUATION DU TEST SCELLÉ.**
`models/final_heure.txt`, 5 produits, maille heure, 43 variables, 300 itérations,
graine 42, entraîné sur tout le développement jusqu'au 2026-05-17.

> **Le test scellé n'a pas été ouvert.** `charger_test()` n'a pas été appelé,
> aucune métrique n'a été calculée sur la période 2026-05-18 → 2026-07-27, et
> l'artefact ne doit plus être modifié. Son évaluation est l'étape suivante,
> et elle sera **une mesure, pas une sélection**.

### Renvois — ce qui a été décidé ailleurs

| Question | Où elle a été tranchée |
|---|---|
| 15 min vs 1 h pour le groupe C | `reports/modelisation_sous_groupe_C.md` — 5/5 contre 0/5 |
| Famille LightGBM Poisson | `reports/selection_modeles_finaux.md` — le biais tranche |
| Tweedie écarté sur C | idem §4 — Pearson 1,188 ≈ 1 |
| Optuna non appliqué | D-061 — +0,49 % à l'heure, sous le bruit |
| Les 43 variables | `reports/audit_modele_A_preparation_C.md` §C1 |
| Audit anti-leakage horaire | idem §C2 — 20 contrôles, aucune fuite |
| Les 300 itérations | idem §C3 — regret moyen minimal, 4 plis |
| Configuration finale de C | **D-067**, `docs/decisions.md` |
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

chemin = Path(__file__).parent / "10_modele_final_heure.ipynb"
chemin.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"Notebook écrit : {chemin} ({len(cells)} cellules)")
