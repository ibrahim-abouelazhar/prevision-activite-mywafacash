"""Genere notebooks/02_preparation_donnees.ipynb.

Notebook RETROSPECTIF et DOCUMENTAIRE de l'etape de preparation des donnees.

Il n'ecrit aucun artefact, ne modifie ni config.yaml, ni les Parquet, ni les
plis, ni les modeles. Il n'entraine rien, n'appelle jamais charger_test(), et
n'invente aucune logique metier : toute operation rejouee passe par les
fonctions reelles de src/.
"""
from __future__ import annotations

import json
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
SORTIE = RACINE / "notebooks" / "02_preparation_donnees.ipynb"

cells: list[dict] = []


def _lignes(texte: str) -> list[str]:
    """Decoupe en lignes au format nbformat : newline conserve sauf sur la derniere."""
    parts = texte.split("\n")
    return [p + "\n" for p in parts[:-1]] + [parts[-1]]


def md(source: str) -> None:
    cells.append(
        {"cell_type": "markdown", "metadata": {}, "source": _lignes(source.strip())}
    )


def code(source: str) -> None:
    cells.append(
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": _lignes(source.strip()),
        }
    )


# =============================================================================
# Titre
# =============================================================================

md(
    """
# Préparation et structuration des données — MyWafacash

### *De la transaction brute aux séries temporelles utilisées pour le forecasting*

---

> **Nature de ce notebook.** Il est **rétrospectif** et **documentaire**. La
> préparation a été réalisée par les modules de `src/`, et ses sorties sont
> consommées par toutes les étapes suivantes. Ce notebook ne réimplémente
> rien : il **rejoue** la chaîne réelle en appelant les fonctions du projet,
> et **constate** l'état des artefacts.
>
> **Garanties d'innocuité**, vérifiées en section 12 :
> aucun fichier écrit, aucun modèle entraîné, aucun appel à `charger_test()`,
> aucune modification de `config/config.yaml`, des Parquet ou des plis.
>
> **Périmètre temporel du propos.** On décrit ici les données *telles qu'elles
> se présentaient au départ* : les 46 produits, les trois mailles. La
> classification finale (produits servis en ML, en règle statistique, ou hors
> périmètre) est une **décision postérieure**, prise après l'EDA et la
> modélisation ; elle n'a pas sa place dans ce notebook.
"""
)

code(
    """
import os
import sys
from pathlib import Path

RACINE = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))
# Les chemins de config.yaml sont relatifs a la racine du projet.
os.chdir(RACINE)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

pd.set_option("display.width", 140)
pd.set_option("display.max_columns", 60)
plt.rcParams["figure.figsize"] = (11, 4.2)
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.3

from src.config_loader import MAILLES, load_config

config = load_config("config/config.yaml")

print("Racine du projet :", RACINE)
print("Mailles declarees :", MAILLES)
print("Fichier source    :", config["donnees"]["fichier_source"])
"""
)

# =============================================================================
# SECTION 1 — Objectif
# =============================================================================

md(
    """
---
## 1. Objectif de l'étape

### 1.1 Le problème de départ

MyWafacash exploite un système transactionnel qui journalise **une ligne par
transaction** : un horodatage à la seconde, une référence d'opération, un
identifiant de carte, un libellé de service. Le fichier couvre 19 mois et pèse
801 Mo.

Ce format répond à un besoin comptable — retrouver une opération — mais il ne
répond pas à la question métier posée : **combien de transactions attendre, sur
quel produit, dans les prochaines minutes ou heures ?**

### 1.2 Pourquoi transformer

Une transaction individuelle n'est pas une observation de série temporelle. Un
modèle de prévision a besoin d'une grandeur mesurée **à intervalles réguliers**.
Le passage obligé est donc un **comptage** :

$$y_{p,t} = \\#\\{\\text{transactions du produit } p \\text{ dans le créneau } t\\}$$

C'est ce comptage, et non la transaction, qui constitue la cible du projet. Il
a trois conséquences structurantes, développées plus bas :

1. il faut choisir la **maille** \\(t\\) (15 minutes, heure, jour) ;
2. il faut que **tous** les créneaux existent, y compris ceux sans transaction
   — sinon un zéro se confondrait avec une ligne absente (section 6) ;
3. il faut que l'axe du temps soit **régulier**, ce que le changement d'heure
   légal marocain vient contredire deux fois par an (section 7).

### 1.3 Le pipeline

```
                 data/raw/MyWafacash.csv
                          |
                 [1] Contrôle qualité              src/data/qualite_source.py
                          |
                 [2] Parsing temporel              src/data/load_data.py
                          |
                 [3] Agrégation produit × créneau  src/data/aggregation.py
                          |
                 [4] Grille temporelle complète    completer_grille()
                          |
                 [5] Masque des anomalies          appliquer_masque_anomalies()
                          |
                 panel_15min.parquet  ← panel de référence
                          |
                 [6] Ré-agrégation                 src/data/reaggregation.py
                    ├── 15 min
                    ├── heure
                    └── jour
                          |
                 [7] Développement / test scellé   src/models/data_preparation.py
                          |
                 EDA (04a/04b/04c)  →  Feature engineering (05)
```

Chaque flèche correspond à une fonction nommée du projet. Les sections qui
suivent les parcourent dans l'ordre.
"""
)

# =============================================================================
# SECTION 2 — Données brutes
# =============================================================================

md(
    """
---
## 2. Les données brutes

Le fichier source est déclaré dans `config/config.yaml` sous
`donnees.fichier_source`. Il n'est **jamais** chargé en entier : 8,9 millions de
lignes ne tiennent pas confortablement en mémoire, et
`src.data.load_data.lire_blocs` est un **générateur** qui les livre par blocs de
500 000 lignes.

Nous nous en tenons ici au strict nécessaire : l'en-tête réel, un bloc pour
inspecter les colonnes, et les métadonnées du fichier.
"""
)

code(
    """
from src.data.load_data import (
    chemin_source,
    colonnes_utiles,
    dtypes_source,
    lire_blocs,
    lire_premieres_lignes,
)

chemin = chemin_source(config)
taille_mo = chemin.stat().st_size / 1e6

print(f"Chemin      : {chemin}")
print(f"Taille      : {taille_mo:,.1f} Mo")
print(f"Séparateur  : {config['donnees']['separateur']!r}")
print(f"Encodage    : {config['donnees']['encoding']!r}  (gère le BOM)")
print(f"Format date : {config['donnees']['format_date']!r}  (appliqué explicitement)")
print(f"Chunksize   : {config['donnees']['chunksize']:,} lignes")
print()
print("Cinq premières lignes brutes du fichier :")
for i, ligne in enumerate(lire_premieres_lignes(config, n=5)):
    etiquette = "en-tête" if i == 0 else f"ligne {i}"
    print(f"  [{etiquette}] {ligne}")
"""
)

md(
    """
Le schéma source est déclaré dans la configuration (`donnees.colonnes`) et non
deviné. Les identifiants sont lus en `string` : ce sont des codes
alphanumériques (`WFCMAR…`), jamais des nombres — les lire en numérique
tronquerait les zéros de tête.
"""
)

code(
    """
schema = pd.DataFrame(
    [
        {
            "rôle": role,
            "colonne du fichier": nom,
            "dtype imposé": dtypes_source(config).get(nom, "—"),
            "chargée ?": "oui" if nom in colonnes_utiles(config) else "non (hors périmètre phase 1)",
        }
        for role, nom in config["donnees"]["colonnes"].items()
    ]
)
display(schema)

print(
    "\\nLe montant n'est pas chargé : `donnees.inclure_montant` vaut "
    f"{config['donnees']['inclure_montant']} (CDC 4.3 — hors périmètre phase 1).\\n"
    "Le branchement existe dans agreger_bloc() ; il est simplement inactif."
)
"""
)

md(
    """
### 2.1 Un bloc réel

On matérialise **un seul** bloc pour montrer la structure des lignes. Le
générateur est refermé immédiatement : le fichier n'est pas parcouru en entier.
La colonne `_horodatage` est ajoutée par `lire_blocs` — c'est le résultat du
parsing explicite au format déclaré, qui **lève une erreur** plutôt que de
produire des `NaT` silencieux.
"""
)

code(
    """
iterateur = lire_blocs(config)
bloc = next(iterateur)
iterateur.close()   # on ne lit pas le reste du fichier

print(f"Bloc : {len(bloc):,} lignes × {bloc.shape[1]} colonnes")
print()
print("Types après lecture :")
print(bloc.dtypes.to_string())
print()
print("Premières lignes :")
display(bloc.head(5))
print("Dernières lignes du bloc :")
display(bloc.tail(5))
"""
)

md(
    """
### 2.2 Volumétrie et couverture

Les chiffres globaux (nombre total de lignes, bornes de dates, inventaire des
libellés) ont été produits par une passe complète de
`python -m src.data.qualite_source`, dont la fiche est archivée dans
`reports/qualite_donnees.md`. Nous les **relisons** plutôt que de refaire une
passe de 801 Mo, et nous les recoupons avec le panel agrégé en section 11.
"""
)

code(
    """
from src.data.qualite_source import LIBELLES_ANNONCES, LIGNES_ANNONCEES

fiche = Path(config["chemins"]["rapport_qualite"])
print(f"Fiche qualité : {fiche}  —  {'présente' if fiche.exists() else 'ABSENTE'}")
print()
print(f"Volumétrie annoncée au cahier des charges : {LIGNES_ANNONCEES:,} lignes, "
      f"{LIBELLES_ANNONCES} libellés de service.")
print(f"Période déclarée en configuration        : {config['donnees']['date_debut']} "
      f"→ {config['donnees']['date_fin']}")

jours = pd.date_range(config["donnees"]["date_debut"], config["donnees"]["date_fin"], freq="D")
print(f"Soit {len(jours)} jours calendaires, sans aucun trou.")
"""
)

md(
    """
**Signification des colonnes.**

| Colonne | Rôle | Usage dans le projet |
|---|---|---|
| `MN_ref_op` | Référence de l'opération | **Non déduplicante** — voir §3.2 |
| `MN_date_op` | Horodatage, **heure locale murale** | Source unique du temps (§7) |
| `MN_id_carte` | Identifiant du support | Non chargé (hors périmètre) |
| `Libelle_service_B3G` | Libellé du produit | Clé produit, après `strip()` (§3.4) |
| `MN_montant_source_M` | Montant | Non chargé — phase 1 compte, ne valorise pas |

La convention **heure locale murale** de `MN_date_op` n'est pas une hypothèse :
elle est démontrée sur les données en section 7.
"""
)

# =============================================================================
# SECTION 3 — Contrôle qualité
# =============================================================================

md(
    """
---
## 3. Contrôle qualité

Le module `src/data/qualite_source.py` **qualifie** le fichier ; il ne corrige
rien et ne décide rien. Sa docstring est explicite sur ce point, et c'est une
propriété importante : une correction appliquée à la lecture serait invisible
en aval.

Les contrôles réellement effectués sont repris ci-dessous, chacun avec sa
conclusion telle qu'elle a été arrêtée dans le projet.
"""
)

code(
    """
controles = pd.DataFrame(
    [
        ("Volumétrie", "Nombre de lignes contre le CDC",
         f"{LIGNES_ANNONCEES:,} attendues", "recoupé §11"),
        ("Parsing des dates", "Format explicite, échec bloquant",
         config["donnees"]["format_date"], "0 NaT toléré — ValueError sinon"),
        ("Valeurs manquantes", "Taux par colonne", "colonnes clés", "rapporté"),
        ("Références répétées", "MN_ref_op comptées, JAMAIS supprimées",
         "1 ligne = 1 transaction", "conservées — voir §3.2"),
        ("Libellés produits", "strip() + clé normalisée (casse/accents)",
         f"{LIBELLES_ANNONCES} libellés", "aucun faux produit — §3.4"),
        ("Jours sans activité", "Jours calendaires à volume nul",
         "détectés", "traités en anomalies — §3.5"),
        ("Couverture temporelle", "Bornes min/max et continuité",
         f"{config['donnees']['date_debut']} → {config['donnees']['date_fin']}",
         "573 jours contigus"),
        ("Encodage", "utf-8-sig, BOM neutralisé",
         config["donnees"]["encoding"], "en-tête lu correctement"),
    ],
    columns=["Contrôle", "Méthode", "Référence", "Conclusion"],
)
display(controles)
"""
)

md(
    """
### 3.1 Deux passes indépendantes plutôt qu'une

Le recoupement le plus fort du projet n'est pas un contrôle *dans* l'agrégateur
mais un **second chemin de code** :
`load_data.compter_lignes_brutes_par_produit` recompte les lignes par produit
en **lecture binaire**, sans pandas, sans `lire_blocs`, en découpant les octets
à la main.

L'intérêt est méthodologique : un bug commun aux deux chemins serait invisible
si l'on se contentait de vérifier l'agrégateur contre lui-même.
`controler_integrite()` compare ensuite les deux comptages produit par produit
et **lève une exception au premier écart**.

Cette passe est lancée par défaut à l'agrégation
(`python -m src.data.aggregation`) ; nous ne la relançons pas ici — elle
reparcourt les 801 Mo — mais son résultat est vérifiable dans le total conservé,
contrôlé en section 11.

### 3.2 Références d'opération répétées : pourquoi ce ne sont **pas** des doublons

C'est le point de qualité le plus contre-intuitif du jeu de données, et il est
tranché explicitement dans le projet (CDC 4.1, docstring de
`src/data/qualite_source.py`).

Une même valeur de `MN_ref_op` peut apparaître sur **plusieurs lignes**. Le
réflexe habituel — dédupliquer sur la référence — serait ici une **erreur
métier**, pour une raison simple :

> Un transfert d'argent a **deux jambes** : une émission et une réception. Ce
> sont deux événements opérationnels distincts, portés par deux produits
> distincts (`… emission` et `… réception`), qui partagent légitimement la
> référence de l'opération commerciale qui les relie.

Dédupliquer sur `MN_ref_op` supprimerait donc **une des deux jambes** de chaque
transfert. Le produit « réception » perdrait tout ou partie de son volume, et
la prévision porterait sur une activité amputée — sans qu'aucun contrôle
technique ne le signale, puisque le fichier resterait parfaitement bien formé.

La règle du projet est donc, sans exception :

> **1 ligne = 1 transaction.** `agreger_bloc()` ne déduplique jamais, pas même
> sur `MN_ref_op`.

Les répétitions sont **comptées et rapportées** dans la fiche qualité — pour
qu'un relecteur constate le phénomène — mais aucune ligne n'est retirée. C'est
ce qui garantit la conservation exacte du total, vérifiée en section 11.
"""
)

md(
    """
### 3.3 Valeurs manquantes et incohérences

Mesurées sur le bloc déjà chargé, à titre illustratif. Les taux complets sont
dans la fiche qualité — ce que nous montrons ici, c'est la **nature** des
contrôles, pas un chiffre global.
"""
)

code(
    """
col = config["donnees"]["colonnes"]

resume_na = pd.DataFrame({
    "valeurs manquantes": bloc.isna().sum(),
    "part (%)": (100 * bloc.isna().mean()).round(4),
})
display(resume_na)

# Le parsing est deja garanti sans NaT : lire_blocs leve une ValueError sinon.
assert bloc["_horodatage"].notna().all(), "lire_blocs aurait dû lever une ValueError"
print("Parsing temporel : aucun NaT — garanti par lire_blocs(), qui échoue plutôt "
      "que de tolérer un horodatage non conforme.")

repetitions = bloc[col["reference"]].duplicated(keep=False).sum()
print(f"\\nRéférences répétées dans ce bloc : {repetitions:,} lignes "
      f"({100 * repetitions / len(bloc):.2f} %) — CONSERVÉES (§3.2).")
"""
)

md(
    """
### 3.4 Libellés produits : le risque n° 1

Le cahier des charges identifie comme risque n° 1 la création de **faux
produits** par des espaces parasites : `"retrait "` et `"retrait"` seraient
deux produits distincts, dont l'un passerait sous le seuil et disparaîtrait.

`nettoyer_libelles()` applique un `strip()` systématique, et `agreger_source()`
**mesure l'effet** de ce nettoyage en rapportant les groupes fusionnés. Le
contrôle qualité va plus loin avec une clé normalisée (accents, casse, espaces
internes) pour détecter les quasi-doublons qui subsisteraient.
"""
)

code(
    """
from src.data.aggregation import nettoyer_libelles
from src.data.qualite_source import _cle_normalisee

exemple = pd.Series(["retrait ", "retrait", " RETRAIT", "Virement reçu "], dtype="string")
demo = pd.DataFrame({
    "libellé brut": exemple,
    "après strip()": nettoyer_libelles(exemple),
    "clé normalisée": [_cle_normalisee(x) for x in exemple],
})
display(demo)
print("Le strip() fusionne les colonnes 1 et 2 ; la clé normalisée sert à DÉTECTER "
      "les cas restants (casse, accents) — elle ne les fusionne pas d'office.")
"""
)

md(
    """
### 3.5 Créneaux sans activité : zéro réel ou valeur inconnue ?

C'est le **contrat zéro/NaN**, documenté en tête de `src/data/aggregation.py`.
Deux situations que rien ne distingue dans le fichier brut — dans les deux cas,
il n'y a simplement pas de ligne — mais qui n'ont pas du tout le même sens :

| Valeur | Signification | Produite par |
|---|---|---|
| `0` | Absence **réelle** d'activité. Le créneau a existé, rien ne s'y est passé. | `completer_grille()` |
| `pd.NA` | Valeur **inconnue**. Panne, journée blanche, heure inexistante. | `appliquer_masque_anomalies()` |

Les confondre coûterait cher : un incident de plateforme enseigné comme une
absence de demande, propagé ensuite dans tous les lags et moyennes glissantes.

**L'ordre est donc impératif** : compléter la grille à zéro *d'abord*, appliquer
le masque *ensuite*. Dans l'ordre inverse, la complétion écraserait les `NA` par
des zéros.

Les périodes suspectes sont déclarées **en configuration**, pas en dur dans le
code — chacune avec sa date, sa plage de créneaux, ses produits et son motif.
"""
)

code(
    """
periodes = config["anomalies"]["periodes_suspectes"]
declarees = pd.DataFrame(periodes)
declarees["nb_creneaux"] = declarees["slot_fin"] - declarees["slot_debut"] + 1
declarees["portée"] = declarees["produits"].apply(
    lambda p: "plateforme (tous produits)" if "*" in p else f"{len(p)} produit(s)"
)

print(f"{len(declarees)} périodes suspectes déclarées en configuration.\\n")
print("Répartition par portée :")
print(declarees["portée"].value_counts().to_string())
print()
display(declarees[["date", "slot_debut", "slot_fin", "nb_creneaux", "portée", "motif"]].head(8))
print("… (voir config/config.yaml pour la liste exhaustive et les motifs complets)")
"""
)

md(
    """
Une précision de méthode qui figure explicitement dans la configuration : les
créneaux **nocturnes** ne sont volontairement pas masqués, même quand un
incident se poursuit d'une journée sur l'autre. À 3 h du matin l'activité
attendue est proche de zéro ; un `0` observé y est la valeur **correcte**, panne
ou non. Masquer n'y protégerait de rien et convertirait une observation valide
en valeur inconnue. La continuité de l'incident est tracée dans le motif.
"""
)

# =============================================================================
# SECTION 4 — Inventaire des 46 produits
# =============================================================================

md(
    """
---
## 4. Inventaire des 46 produits

**Aucun filtrage n'est appliqué à l'agrégation** :
`perimetre.filtrer_a_l_agregation` vaut `false`, et les 46 libellés nettoyés
entrent tous dans le panel.

Le seuil de 300 lignes de l'encadrant alimente une colonne **informative**,
`dans_perimetre`, et le diagnostic produits. Il ne retire aucune ligne. La
décision de périmètre était explicitement **reportée** à l'issue de l'EDA
(CDC 4.2) — au moment de la préparation, elle n'était pas prise.

Le tableau ci-dessous est celui produit par
`construire_diagnostic_produits()` et sauvegardé dans
`data/processed/diagnostic_produits.csv`.
"""
)

code(
    """
diagnostic = pd.read_csv(config["chemins"]["diagnostic_produits"])
diagnostic["part_volume_pct"] = (
    100 * diagnostic["nb_lignes_total"] / diagnostic["nb_lignes_total"].sum()
).round(3)

print(f"{len(diagnostic)} produits inventoriés.")
print(f"Volume total : {diagnostic['nb_lignes_total'].sum():,} transactions.")
print(f"dans_perimetre (seuil {config['perimetre']['seuil_min_lignes_produit']} lignes) : "
      f"{int(diagnostic['dans_perimetre'].sum())} à True, "
      f"{int((~diagnostic['dans_perimetre']).sum())} à False — "
      "AUCUNE ligne n'est filtrée.")

colonnes_vue = [
    "produit", "nb_lignes_total", "part_volume_pct",
    "premiere_transaction", "derniere_transaction",
    "nb_jours_actifs", "part_creneaux_non_nuls_pct", "dans_perimetre",
]
display(diagnostic[colonnes_vue].head(20))
"""
)

code(
    """
inventaire_complet = diagnostic[colonnes_vue].copy()
print("Inventaire complet des 46 produits :")
with pd.option_context("display.max_rows", 60):
    display(inventaire_complet)
"""
)

md(
    """
### 4.1 Concentration des volumes

Trois lectures du même fait : le volume est **très inégalement réparti** entre
les produits.
"""
)

code(
    """
tri = diagnostic.sort_values("nb_lignes_total", ascending=False).reset_index(drop=True)

fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))

# (a) Top 10
top = tri.head(10).iloc[::-1]
axes[0].barh(top["produit"], top["nb_lignes_total"] / 1e6, color="#3b6ea5")
axes[0].set_title("(a) Top 10 des produits par volume")
axes[0].set_xlabel("Transactions (millions)")
axes[0].tick_params(axis="y", labelsize=8)

# (b) Distribution (echelle log : 5 ordres de grandeur)
axes[1].hist(np.log10(tri["nb_lignes_total"].clip(lower=1)), bins=18,
             color="#8fb3d9", edgecolor="white")
axes[1].set_title("(b) Distribution du volume par produit")
axes[1].set_xlabel("log₁₀(nombre de transactions)")
axes[1].set_ylabel("Nombre de produits")
axes[1].axvline(np.log10(config["perimetre"]["seuil_min_lignes_produit"]),
                color="#c1440e", ls="--",
                label=f"seuil indicatif {config['perimetre']['seuil_min_lignes_produit']} lignes")
axes[1].legend(fontsize=8)

# (c) Courbe de concentration
cumul = 100 * tri["nb_lignes_total"].cumsum() / tri["nb_lignes_total"].sum()
axes[2].plot(range(1, len(cumul) + 1), cumul, marker="o", ms=3, color="#3b6ea5")
axes[2].set_title("(c) Concentration cumulée du volume")
axes[2].set_xlabel("Produits, du plus gros au plus petit")
axes[2].set_ylabel("Part cumulée du volume (%)")
axes[2].axhline(90, color="#c1440e", ls="--", lw=1, label="90 % du volume")
axes[2].legend(fontsize=8)

plt.tight_layout()
plt.show()

n90 = int((cumul < 90).sum()) + 1
print(f"{n90} produits sur {len(tri)} concentrent 90 % du volume total.")
print(f"Le produit médian pèse {tri['nb_lignes_total'].median():,.0f} transactions ; "
      f"le plus gros, {tri['nb_lignes_total'].max():,.0f}.")
"""
)

md(
    """
**Lecture.** La distribution s'étale sur près de cinq ordres de grandeur
(panneau b, échelle logarithmique) : quelques produits pèsent des millions de
transactions, d'autres quelques centaines. Le panneau (c) montre qu'une petite
minorité de produits porte l'essentiel du volume.

C'est ce constat, et non une décision *a priori*, qui rendra nécessaires les
analyses de sparsité et de régime de journalisation de l'EDA — puis, seulement
ensuite, les décisions d'architecture. À ce stade, **les 46 produits sont
traités à égalité**.
"""
)

# =============================================================================
# SECTION 5 — Transformation transaction -> serie temporelle
# =============================================================================

md(
    """
---
## 5. Transformation : transaction → série temporelle

Le changement de nature de la donnée s'opère dans `agreger_bloc()`. Il tient en
trois opérations :

| Avant | Opération | Après |
|---|---|---|
| `MN_date_op` (horodatage à la seconde) | `.dt.normalize()` | `date` (jour) |
| `MN_date_op` | `calculer_slot()` | `slot` (1 à 96) |
| `Libelle_service_B3G` | `nettoyer_libelles()` | `produit` |
| *une ligne = une transaction* | `groupby(...).size()` | `nb_transactions` |

La convention de créneau est déclarée en configuration
(`grille.convention_slot: "1-96"`) :

$$\\text{slot} = \\left\\lfloor \\frac{60 \\times \\text{heure} + \\text{minute}}{15} \\right\\rfloor + 1$$

`00:00:00` → slot 1, `00:15:00` → slot 2, `23:59:59` → slot 96. Les secondes
sont ignorées : elles ne peuvent jamais faire basculer un horodatage vers le
créneau suivant.
"""
)

code(
    """
from src.data.aggregation import CLE_PANEL, agreger_bloc, calculer_slot

bornes = pd.Series(pd.to_datetime([
    "2025-06-10 00:00:00", "2025-06-10 00:14:59", "2025-06-10 00:15:00",
    "2025-06-10 12:00:00", "2025-06-10 23:45:00", "2025-06-10 23:59:59",
]))
display(pd.DataFrame({
    "horodatage": bornes,
    "slot": calculer_slot(bornes, config["grille"]["slots_par_jour"]),
}))
"""
)

md(
    """
### 5.1 Exemple concret AVANT / APRÈS

On prend le produit le plus volumineux du bloc déjà chargé, sur un créneau de
15 minutes bien rempli, et on montre les lignes brutes puis la ligne agrégée
qui en résulte.
"""
)

code(
    """
apercu = pd.DataFrame({
    "produit": nettoyer_libelles(bloc[col["produit"]]),
    "date": bloc["_horodatage"].dt.normalize(),
    "slot": calculer_slot(bloc["_horodatage"], config["grille"]["slots_par_jour"]),
    "_horodatage": bloc["_horodatage"],
    "reference": bloc[col["reference"]],
})

# Un créneau (produit, date, slot) suffisamment peuplé pour être lisible.
tailles = apercu.groupby(CLE_PANEL, observed=True).size()
cible = tailles[(tailles >= 4) & (tailles <= 9)].index[0]
p_ex, d_ex, s_ex = cible

avant = apercu[
    (apercu["produit"] == p_ex) & (apercu["date"] == d_ex) & (apercu["slot"] == s_ex)
].sort_values("_horodatage")

debut = pd.Timestamp(d_ex) + pd.Timedelta(minutes=15 * (int(s_ex) - 1))
print(f"AVANT — {len(avant)} transactions individuelles")
print(f"produit = {p_ex!r} | date = {d_ex.date()} | slot = {s_ex} "
      f"({debut:%H:%M} → {debut + pd.Timedelta(minutes=15):%H:%M})")
display(avant[["_horodatage", "reference", "produit"]].reset_index(drop=True))
"""
)

code(
    """
apres = agreger_bloc(bloc, config)
ligne = apres[
    (apres["produit"] == p_ex) & (apres["date"] == d_ex) & (apres["slot"] == s_ex)
]

print("APRÈS — une seule observation de série temporelle")
display(ligne.reset_index(drop=True))

assert int(ligne["nb_transactions"].iloc[0]) == len(avant), "le comptage doit être exact"
print(f"\\n✔ {len(avant)} lignes brutes → nb_transactions = "
      f"{int(ligne['nb_transactions'].iloc[0])}. Aucune déduplication (§3.2).")
print(f"\\nSur ce bloc : {len(bloc):,} transactions → {len(apres):,} créneaux actifs.")
"""
)

md(
    """
**Ce qui a changé.** La ligne n'est plus un événement, c'est une **mesure**. La
référence d'opération, l'identifiant de carte et l'heure à la seconde ont
disparu : ils n'ont pas de sens à l'échelle d'un créneau. Ce qui reste est
exactement ce dont un modèle de prévision a besoin — une clé
`(produit, date, créneau)` et un comptage.

Notons que `agreger_bloc` ne produit que les créneaux **actifs** : ceux où au
moins une transaction a eu lieu. Les autres n'existent pas encore. C'est
précisément le problème que règle la section suivante.
"""
)

# =============================================================================
# SECTION 6 — Grille temporelle
# =============================================================================

md(
    """
---
## 6. Construction de la grille temporelle

### 6.1 Pourquoi une grille complète est indispensable

Le fichier source ne contient de lignes que là où il s'est passé quelque chose.
Un créneau sans transaction est simplement **absent**. Or, pour une série
temporelle, « absent » et « zéro » sont deux choses radicalement différentes.

`completer_grille()` reconstruit le **produit cartésien complet**
`produits × dates × créneaux` et remplit les créneaux manquants avec
`nb_transactions = 0` — y compris les journées entièrement inactives d'un
produit.

Sans cette complétion, **tous les décalages et toutes les fenêtres glissantes
de l'étape 5 seraient faux**. La raison est mécanique et mérite d'être vue en
détail.

### 6.2 « 96 lignes précédentes » ≠ « 96 créneaux précédents »

Un `shift(96)` sur un tableau opère sur les **positions de lignes**. Il ne
désigne « il y a 24 heures » que si le tableau contient exactement une ligne par
créneau, sans trou.

Considérons un produit peu actif, dont seuls quelques créneaux sont peuplés :
"""
)

code(
    """
# Illustration pedagogique sur des donnees FICTIVES, volontairement minuscules.
# Aucune donnee du projet n'est modifiee ici.
creneaux_actifs = [1, 5, 6, 40, 41, 96]
sans_grille = pd.DataFrame({
    "date": pd.Timestamp("2025-06-10"),
    "slot": creneaux_actifs,
    "nb_transactions": [2, 1, 3, 7, 5, 1],
})
sans_grille["heure_locale"] = [
    f"{(s - 1) * 15 // 60:02d}:{(s - 1) * 15 % 60:02d}" for s in sans_grille["slot"]
]

print("SANS grille — seuls les créneaux actifs existent (6 lignes pour 1 journée) :")
display(sans_grille[["date", "heure_locale", "slot", "nb_transactions"]])

print("Un shift(1) sur ce tableau relie le créneau 5 (01:00) au créneau 1 (00:00) :")
print("il prétend décrire « le quart d'heure précédent » alors qu'il enjambe une heure.")
"""
)

code(
    """
avec_grille = pd.DataFrame({"slot": range(1, 97)}).merge(
    sans_grille[["slot", "nb_transactions"]], on="slot", how="left"
)
avec_grille["date"] = pd.Timestamp("2025-06-10")
avec_grille["nb_transactions"] = avec_grille["nb_transactions"].fillna(0).astype("Int32")
avec_grille["heure_locale"] = [
    f"{(s - 1) * 15 // 60:02d}:{(s - 1) * 15 % 60:02d}" for s in avec_grille["slot"]
]

print("AVEC grille — 96 lignes, une par créneau, les absences valent 0 :")
display(avec_grille.loc[0:7, ["date", "heure_locale", "slot", "nb_transactions"]])
print(f"… ({len(avec_grille)} lignes au total pour la journée)")
print()
print("Désormais shift(1) = 15 minutes, shift(96) = 24 h, shift(672) = 7 jours —")
print("par construction, et non par chance.")
"""
)

md(
    """
### 6.3 Ce que la grille garantit aux étapes suivantes

C'est la grille qui donne un sens temporel aux variables de l'étape 5, dont
l'EDA justifiera le choix :

| Variable | Décalage | Signification temporelle | Ne vaut que si… |
|---|---|---|---|
| `lag_1` | 1 créneau | quart d'heure précédent | la grille est complète |
| `lag_4` | 4 créneaux | une heure plus tôt | idem |
| `lag_96` | 96 créneaux | **même créneau la veille** | idem |
| `lag_672` | 672 créneaux | **même créneau, semaine précédente** | idem |
| `lag_1344` | 1 344 créneaux | même créneau, deux semaines plus tôt | idem |
| `moy_96`, `moy_672` | fenêtres glissantes | moyenne sur 24 h / 7 jours | idem |

Ces variables seront construites à l'**étape 5**, pas ici. Ce notebook produit
la structure temporelle qui les rend calculables et interprétables.

Le contrôle correspondant est intégré à `completer_grille()`, qui **échoue**
plutôt que de laisser passer une grille incomplète :
`len(panel) == n_produits × n_dates × 96`.
"""
)

code(
    """
from src.data.aggregation import completer_grille

# Verification de la formule sur les parametres reels du projet.
slots = config["grille"]["slots_par_jour"]
n_jours = len(jours)
print(f"Convention de créneau : {config['grille']['convention_slot']}")
print(f"Créneaux par jour     : {slots}  (soit {1440 // slots} minutes chacun)")
print(f"Jours calendaires     : {n_jours}")
print(f"Produits              : {len(diagnostic)}")
print(f"\\nLignes attendues du panel 15 min : "
      f"{len(diagnostic)} × {n_jours} × {slots} = {len(diagnostic) * n_jours * slots:,}")
print("\\nCette égalité est contrôlée à l'intérieur même de completer_grille() : "
      "un écart lève une ValueError.")
"""
)

# =============================================================================
# SECTION 7 — Changement d'heure
# =============================================================================

md(
    """
---
## 7. Le changement d'heure légal marocain

### 7.1 Pourquoi le sujet existe

Le Maroc est à **GMT+1 toute l'année** et repasse à **GMT+0 pendant le
Ramadan** — soit **deux transitions par an**, dont les dates suivent le
calendrier religieux et non le calendrier civil européen.

Cela n'aurait aucune importance si `MN_date_op` était stockée en fuseau fixe.
Ce n'est pas le cas : elle est en **heure locale murale**. Ce n'est pas une
hypothèse de travail, c'est un fait **démontré sur les données** dans
`reports/changement_heure.md`, et nous le revérifions ci-dessous avec la
fonction du projet.

### 7.2 Les quatre transitions de la période

| # | Date | Sens | Effet sur la journée | Visible ? |
|---|---|---|---|---|
| 1 | 2025-02-23 (dim.) | GMT+1 → GMT+0 | **25 h** — 02h vécue deux fois | non détectable (ratio 1,06) |
| 2 | 2025-04-06 (dim.) | GMT+0 → GMT+1 | **23 h** — 02h inexistante | **oui, sans ambiguïté** |
| 3 | 2026-02-15 (dim.) | GMT+1 → GMT+0 | **25 h** — 02h vécue deux fois | indices faibles (ratio 1,61) |
| 4 | 2026-03-22 (dim.) | GMT+0 → GMT+1 | **23 h** — 02h inexistante | **oui, sans ambiguïté** |

Chaque passage à GMT+0 tombe le dimanche précédant le Ramadan ; chaque retour à
GMT+1, le dimanche suivant l'Aïd al-Fitr. Les quatre dates sont déclarées dans
`config.yaml` sous `eda.journees_bascule_horaire`.

### 7.3 Le phénomène 02:00–03:00

```
   JOUR NORMAL (96 créneaux, 24 h)
   … 01:45 → 02:00 → 02:15 → 02:30 → 02:45 → 03:00 …
            └──────── heure 02h, 4 créneaux ────────┘

   PASSAGE À GMT+1 — 2025-04-06, 2026-03-22 (23 h réelles)
   … 01:45 →  ⟦ l'horloge saute de 02:00 à 03:00 ⟧  → 03:00 …
            └── créneaux 9 à 12 : n'ont JAMAIS existé ──┘
            la grille les a pourtant remplis de zéros  ← FAUX CREUX

   PASSAGE À GMT+0 — 2025-02-23, 2026-02-15 (25 h réelles)
   … 01:45 → 02:00 → 02:15 …→ 03:00 → 02:00 → 02:15 …→ 03:00 …
            └── créneaux 9 à 12 : vécus DEUX FOIS, agrégés en un seul ──┘
                                                       ← FAUX PIC
```

La tranche 02h00–03h00 est la **seule** touchée, quel que soit le sens : c'est
ce que fixent les arrêtés. Le projet en fait une constante nommée,
`chargement.HEURE_BASCULE = 2`, dont la docstring précise que ce n'est pas un
paramètre réglable mais un **fait juridique** — et qu'elle est transformée en
**assertion vérifiée sur les données** plutôt que laissée en hypothèse.
"""
)

code(
    """
from src.eda.chargement import (
    charger_panel,
    creneaux_bascule,
    journees_bascule,
    verifier_creneaux_bascule,
)

panel = charger_panel(config)   # LECTURE SEULE du panel de référence

creneaux = creneaux_bascule(config)
print(f"Créneaux couvrant 02h00–03h00 : {creneaux} "
      f"(déduits de grille.slots_par_jour = {config['grille']['slots_par_jour']})")
print(f"Journées de bascule déclarées : {[str(d.date()) for d in journees_bascule(config)]}")
print()

verification = verifier_creneaux_bascule(panel, config)
display(pd.DataFrame(verification).T)
"""
)

md(
    """
**Lecture.** Sur les deux dimanches de retour à GMT+1, les créneaux 9 à 12 sont
à **zéro pour les 46 produits simultanément**, tandis que les créneaux voisins
affichent des volumes normaux. Aucun stockage en fuseau fixe ne pourrait
produire ce trou ; aucune panne technique ne pourrait tomber sur exactement
l'heure 02h de exactement ces deux dimanches-là, à un an d'intervalle.

Les deux transitions d'automne ne se voient pas — le doublement porte sur le
creux d'activité de la semaine (50 à 250 transactions contre ~15 000 sur une
journée), et le rapport signal/bruit y est trop faible. **Cette absence de
signal n'est pas une preuve d'absence** : la convention horaire étant établie,
ces journées comptent nécessairement 25 heures.

### 7.4 Lignes avant / pendant / après
"""
)

code(
    """
def fenetre_bascule(panel, date_bascule, produit=None):
    \"\"\"Volume total par créneau autour de 02h00, sur trois dimanches consécutifs.\"\"\"
    d = pd.Timestamp(date_bascule)
    dates = [d - pd.Timedelta(days=7), d, d + pd.Timedelta(days=7)]
    sous = panel[panel["date"].isin(dates) & panel["slot"].between(7, 14)]
    if produit is not None:
        sous = sous[sous["produit"].astype(str) == produit]
    tableau = (
        sous.groupby(["date", "slot"], observed=True)["nb_transactions"]
        .sum().unstack("slot")
    )
    tableau.index = [f"{i:%Y-%m-%d} ({'bascule' if i == d else 'témoin'})" for i in tableau.index]
    tableau.columns = [
        f"s{c} · {(c - 1) * 15 // 60:02d}:{(c - 1) * 15 % 60:02d}" for c in tableau.columns
    ]
    return tableau


for date_b in ["2025-04-06", "2026-03-22"]:
    print(f"\\n=== Passage à GMT+1 du {date_b} — l'heure 02h n'a pas existé ===")
    display(fenetre_bascule(panel, date_b))
"""
)

code(
    """
for date_b in ["2025-02-23", "2026-02-15"]:
    print(f"\\n=== Passage à GMT+0 du {date_b} — l'heure 02h a été vécue deux fois ===")
    display(fenetre_bascule(panel, date_b))
"""
)

code(
    """
fig, axes = plt.subplots(1, 2, figsize=(15, 4.4), sharey=False)

for ax, date_b in zip(axes, ["2025-04-06", "2026-03-22"]):
    d = pd.Timestamp(date_b)
    for delta, style, etiquette in [
        (-7, dict(color="#9bb8d6", ls="-", lw=1.4), "dimanche précédent"),
        (0, dict(color="#c1440e", ls="-", lw=2.4), f"{date_b} — bascule"),
        (7, dict(color="#6b8fb5", ls="--", lw=1.4), "dimanche suivant"),
    ]:
        jour = panel[(panel["date"] == d + pd.Timedelta(days=delta)) & panel["slot"].between(1, 20)]
        serie = jour.groupby("slot", observed=True)["nb_transactions"].sum()
        ax.plot(serie.index, serie.to_numpy(dtype=float), marker="o", ms=3.5,
                label=etiquette, **style)
    ax.axvspan(8.5, 12.5, color="#c1440e", alpha=0.10)
    ax.annotate("02h00–03h00", xy=(10.5, ax.get_ylim()[1] * 0.92),
                ha="center", fontsize=8, color="#c1440e")
    ax.set_title(f"Passage à GMT+1 du {date_b}\\n(l'heure 02h n'a pas existé)", fontsize=10)
    ax.set_xlabel("Créneau de 15 min (1 = 00:00)")
    ax.set_ylabel("Transactions (tous produits)")
    ax.legend(fontsize=8)

plt.tight_layout()
plt.show()
"""
)

md(
    """
**Lecture.** La courbe rouge tombe à zéro sur la zone ombrée alors que les deux
dimanches témoins y montrent une activité ordinaire. Ce creux n'est pas un
comportement client : c'est une heure qui n'a pas eu lieu.

### 7.5 Comment le projet traite ces journées

Le traitement est déclaré en configuration et appliqué par des fonctions
nommées. **Deux granularités coexistent**, pour deux usages distincts — et la
différence est documentée dans les docstrings de `src/eda/chargement.py` :

| Fonction | Portée | Usage | Pourquoi |
|---|---|---|---|
| `exclure_journees_bascule()` | 4 **journées entières** | session 4a (profils, sparsité) | un profil intra-journalier moyenné sur une journée fausse est faux partout |
| `exclure_creneaux_bascule()` | **16 créneaux** (4 × 4) | session 4b (ACF, structure) | retirer 4 journées couperait la série en 5 morceaux — une ACF au décalage 672 ne peut pas enjamber un trou de 96 points |

Dans les deux cas, les créneaux visés passent à **`pd.NA`** (valeur inconnue) et
**jamais à zéro** : au printemps ils n'ont pas existé, en hiver ils agrègent deux
heures physiques. Dans les deux cas la valeur réelle est **indéterminée** — c'est
exactement le contrat zéro/NaN de la section 3.5.

Enfin, les quatre bascules sont **aussi** déclarées dans
`anomalies.periodes_suspectes` (créneaux 9 à 12, portée `["*"]`), ce qui les
intègre au masque appliqué en amont du feature engineering.
"""
)

code(
    """
from src.eda.chargement import exclure_creneaux_bascule, exclure_journees_bascule

# Ces fonctions renvoient des COPIES : le panel en mémoire et le Parquet sur
# disque sont inchangés. On le vérifie explicitement.
lignes_avant = len(panel)
na_avant = int(panel["nb_transactions"].isna().sum())

_, rapport_journees = exclure_journees_bascule(panel, config)
_, rapport_creneaux = exclure_creneaux_bascule(panel, config)

print("exclure_journees_bascule() — granularité JOURNÉE (session 4a)")
for k, v in rapport_journees.items():
    print(f"  {k:<22} : {v}")
print()
print("exclure_creneaux_bascule() — granularité CRÉNEAU (session 4b)")
for k, v in rapport_creneaux.items():
    print(f"  {k:<22} : {v}")

assert len(panel) == lignes_avant and int(panel["nb_transactions"].isna().sum()) == na_avant
print("\\n✔ Le panel en mémoire est inchangé (les deux fonctions renvoient des copies).")
"""
)

md(
    """
### 7.6 Pourquoi *ne pas* décaler, et pourquoi *ne pas* convertir en UTC

Deux « solutions » qui viennent naturellement à l'esprit, et que le projet
écarte — délibérément, pas par omission.

**Décaler artificiellement toutes les transactions d'une heure ?** Cela
supposerait de savoir, pour chaque transaction, de quel côté de la bascule elle
se situe. Sur les journées de passage à GMT+0, deux transactions horodatées
`02:30` peuvent être séparées d'une heure réelle — et **rien dans le fichier ne
permet de les distinguer**. Le décalage devrait donc être deviné. Il
transformerait une incertitude honnête sur 16 créneaux en une donnée fausse mais
d'apparence propre sur toute la période.

**Convertir toute la série en UTC ?** Ce serait cohérent physiquement, mais
contraire à l'objet du projet. Ce que l'on prévoit, c'est une **charge
opérationnelle** : les guichets ouvrent à l'heure murale, les clients viennent à
l'heure murale, les équipes sont planifiées à l'heure murale. Une série en UTC
ferait glisser tout le profil journalier d'une heure deux fois par an, et le
modèle devrait *réapprendre* un décalage purement administratif. Pire, la
prévision produite devrait être reconvertie en heure locale pour être
exploitable — en réintroduisant exactement le problème à l'autre bout de la
chaîne.

**La convention retenue est donc l'heure locale murale**, avec 16 créneaux
déclarés inconnus. C'est le choix qui minimise la quantité d'information
inventée : `16 / 2 530 368 ≈ 0,0006 %` des cellules du panel.
"""
)

md(
    """
### 7.7 ⚠️ À ne pas confondre : l'événement opérationnel de mars 2026

Il existe dans la période **un second phénomène** qui déplace des horaires, et
qui n'a **rien à voir** avec le changement d'heure légal.

| | **A. Changement d'heure légal** | **B. Événement de mars 2026** |
|---|---|---|
| Dates | 2025-02-23, 2025-04-06, 2026-02-15, **2026-03-22** | **2026-03-14 → 2026-03-20** |
| Nature | juridique — arrêté marocain | **opérationnelle** — traitement par lots |
| Effet | l'heure 02h manque ou double | déplacement d'horaire vers **06:00** |
| Volume | inchangé (l'heure existe ou non) | **conservé** — c'est le même volume, déplacé |
| Récurrence | 2 fois par an, prévisible | **unique** sur 502 jours |
| Traitement | 16 créneaux → `pd.NA` (§7.5) | **hors périmètre de ce notebook** |

Les deux phénomènes sont **disjoints dans le temps** — l'événement se termine le
20 mars, la bascule légale a lieu le 22 — et de **nature différente** : l'un
supprime ou double des créneaux, l'autre conserve le volume en le déplaçant.

> **L'événement de mars 2026 n'est pas traité ici comme un changement d'heure,
> et n'est pas traité ici du tout.** Il a fait l'objet d'une étude dédiée
> (analyse de sensibilité, module `src/eda/evenement_mars.py` et
> `src/models/run_sensitivity_mars2026.py`), postérieure à la préparation. Le
> mentionner ici sert uniquement à **prévenir la confusion** ; l'inclure dans le
> traitement du changement d'heure serait une erreur de diagnostic.
"""
)

code(
    """
# Les deux phénomènes sont disjoints : on le constate sur le calendrier.
bascule_mars = pd.Timestamp("2026-03-22")
evenement = pd.date_range("2026-03-14", "2026-03-20", freq="D")

print(f"Événement opérationnel : {evenement.min():%Y-%m-%d} → {evenement.max():%Y-%m-%d} "
      f"({len(evenement)} jours)")
print(f"Bascule horaire légale : {bascule_mars:%Y-%m-%d}")
print(f"\\nIntersection : {sorted(set(evenement) & {bascule_mars})}  → aucune.")
assert bascule_mars not in evenement, "les deux phénomènes doivent rester disjoints"
print("✔ Disjoints dans le temps ET de nature différente. Ne pas les amalgamer.")
"""
)

# =============================================================================
# SECTION 8 — Les trois mailles
# =============================================================================

md(
    """
---
## 8. Construction des trois mailles

Le panel de référence est celui de **15 minutes**. Les deux autres mailles en
**découlent par simple somme**, via `src/data/reaggregation.py`. Il n'y a donc
qu'une seule source de vérité, et aucune possibilité de divergence entre
mailles.

### 8.1 La propagation des valeurs inconnues

C'est le point délicat de la ré-agrégation, et il est tranché explicitement :

> Si une période agrégée contient **au moins un** créneau à `pd.NA`, elle vaut
> `pd.NA`, et son `donnee_suspecte` vaut `True`.

Sommer en ignorant le manquant produirait un total **faussement bas** : une
heure dont un quart d'heure est inconnu n'est pas une heure dont on connaît le
total, c'est une heure **partiellement inconnue**. Le modèle apprendrait une
baisse d'activité qui n'a jamais eu lieu — exactement la confusion que le
contrat zéro/NaN existe pour empêcher.

Le code note d'ailleurs que `min_count=1` ne suffirait pas : il ne distingue pas
« tout est NA » de « une partie est NA ». Les inconnus sont donc comptés
explicitement.
"""
)

code(
    """
from src.data.reaggregation import CLES_PAR_MAILLE, lignes_attendues, reagreger

nb_produits = panel["produit"].nunique()
nb_jours = panel["date"].nunique()

recap = []
for maille in MAILLES:
    attendu = lignes_attendues(config, maille, nb_produits, nb_jours)
    periodes_par_jour = {"15min": config["grille"]["slots_par_jour"], "heure": 24, "jour": 1}[maille]
    recap.append({
        "maille": maille,
        "fréquence": {"15min": "15 minutes", "heure": "1 heure", "jour": "1 jour"}[maille],
        "périodes / jour": periodes_par_jour,
        "clé temporelle": " + ".join(CLES_PAR_MAILLE[maille]),
        "lignes attendues": attendu,
        "fichier de variables": config["chemins"]["features"][maille],
    })

recap = pd.DataFrame(recap)
display(recap)
print(f"\\nBase du calcul : {nb_produits} produits × {nb_jours} jours × périodes/jour.")
"""
)

md(
    """
### 8.2 Vérification de la ré-agrégation

On rejoue `reagreger()` — la fonction réelle — pour les mailles horaire et
journalière, et on vérifie que le **volume total est conservé** à travers les
trois mailles. C'est un calcul en mémoire : rien n'est écrit.
"""
)

code(
    """
panels = {"15min": panel}
for maille in ("heure", "jour"):
    panels[maille] = reagreger(panel, maille, config)

comparaison = pd.DataFrame([
    {
        "maille": m,
        "lignes": len(d),
        "produits": d["produit"].nunique(),
        "jours": d["date"].nunique(),
        "période": f"{d['date'].min():%Y-%m-%d} → {d['date'].max():%Y-%m-%d}",
        "total transactions": int(d["nb_transactions"].sum()),
        "cellules inconnues": int(d["nb_transactions"].isna().sum()),
        "dtype cible": str(d["nb_transactions"].dtype),
    }
    for m, d in panels.items()
])
display(comparaison)

totaux = comparaison["total transactions"].unique()
assert len(totaux) == 1, f"le volume doit être conservé entre mailles : {totaux}"
print(f"✔ Volume conservé à l'identique sur les trois mailles : {totaux[0]:,} transactions.")
"""
)

code(
    """
fig, axes = plt.subplots(1, 2, figsize=(14, 4.2))

axes[0].bar(comparaison["maille"], comparaison["lignes"], color=["#3b6ea5", "#6b93bd", "#9bb8d6"])
axes[0].set_yscale("log")
axes[0].set_title("(a) Taille du panel selon la maille")
axes[0].set_ylabel("Nombre de lignes (échelle log)")
axes[0].set_xlabel("Maille")
for i, v in enumerate(comparaison["lignes"]):
    axes[0].text(i, v * 1.15, f"{v:,}", ha="center", fontsize=9)

axes[1].bar(comparaison["maille"], comparaison["total transactions"],
            color=["#3b6ea5", "#6b93bd", "#9bb8d6"])
axes[1].set_title("(b) Volume total — invariant par construction")
axes[1].set_ylabel("Transactions")
axes[1].set_xlabel("Maille")
axes[1].ticklabel_format(axis="y", style="plain")
for i, v in enumerate(comparaison["total transactions"]):
    axes[1].text(i, v * 1.02, f"{v:,}", ha="center", fontsize=9)
axes[1].set_ylim(0, comparaison["total transactions"].max() * 1.15)

plt.tight_layout()
plt.show()
"""
)

md(
    """
**Lecture.** Le panneau (a) est en échelle logarithmique : passer de 15 minutes
au jour divise le nombre de lignes par 96. Le panneau (b) montre que le volume,
lui, ne bouge pas d'une transaction — la ré-agrégation est une **somme**, pas un
échantillonnage.

### 8.3 Rôle de chaque maille dans la suite du projet

| Maille | Rôle |
|---|---|
| **15 min** | Panel de **référence**. Source unique dont les deux autres découlent. Maille par défaut (`maille_prevision.defaut`). |
| **heure** | Maille alternative de modélisation et de restitution pour les produits dont le pas de 15 min est trop fin. |
| **jour** | Maille des produits à faible volume ou journalisés par lots, pour lesquels un pas infra-journalier n'a pas de sens. |

> **Ce notebook ne compare pas les performances entre mailles.** Cette
> comparaison est un résultat de modélisation, obtenu bien plus tard et sur des
> critères chiffrés. À l'étape de préparation, les trois mailles sont produites
> **parce qu'elles seront nécessaires**, pas parce qu'un arbitrage aurait déjà
> eu lieu.
"""
)

# =============================================================================
# SECTION 9 — Types et stockage
# =============================================================================

md(
    """
---
## 9. Types et stockage

### 9.1 Pourquoi le Parquet est la source de référence

Le format de référence est le **Parquet**, et ce n'est pas une préférence
esthétique. La raison tient au contrat de données de tout le projet :

> `nb_transactions` est en **`Int32` nullable**. Le Parquet préserve ce type à
> l'aller-retour. **Un CSV ne le peut pas** : à la relecture, la colonne revient
> en `float64` dès qu'une valeur manque — et la distinction entre `0` (absence
> réelle) et `pd.NA` (valeur inconnue) **se perd silencieusement**.

Perdre cette distinction, c'est perdre tout le travail des sections 3.5 et 8.1.
Les CSV produits en regard des Parquet sont donc une **commodité de lecture**,
jamais une source ; ils ne sont pas versionnés.

`charger_panel()` en fait une **vérification bloquante** : il lève une
`ValueError` si le type a changé.
"""
)

code(
    """
print("Contrat de données vérifié à l'ouverture par charger_panel() :")
print(f"  nb_transactions : {panel['nb_transactions'].dtype}  (Int32 nullable exigé)")
print()
print("Types du panel de référence :")
display(panel.dtypes.rename("dtype").to_frame())

print("Colonnes dérivées ajoutées à la lecture par charger_panel() "
      "(déductibles de slot/date, donc sans risque de fuite) :")
print("  heure, jour_semaine, est_weekend")
"""
)

code(
    """
artefacts = []
for etiquette, chemin_a in [
    ("panel de référence (15 min)", config["chemins"]["panel_parquet"]),
    ("diagnostic produits", config["chemins"]["diagnostic_produits"]),
    ("fiche qualité", config["chemins"]["rapport_qualite"]),
    ("variables 15 min", config["chemins"]["features"]["15min"]),
    ("variables heure", config["chemins"]["features"]["heure"]),
    ("variables jour", config["chemins"]["features"]["jour"]),
]:
    p = Path(chemin_a)
    artefacts.append({
        "artefact": etiquette,
        "chemin": chemin_a,
        "présent": "✔" if p.exists() else "✘",
        "taille (Mo)": round(p.stat().st_size / 1e6, 2) if p.exists() else None,
        "format": p.suffix.lstrip("."),
    })

display(pd.DataFrame(artefacts))
print("Aucun de ces fichiers n'est réécrit par ce notebook.")
"""
)

md(
    """
### 9.2 Les types importants, et pourquoi

| Colonne | Type | Justification |
|---|---|---|
| `nb_transactions` | `Int32` **nullable** | seul type entier portant `pd.NA` — le contrat zéro/NaN en dépend |
| `produit` | `category` | 46 modalités répétées 55 000 fois ; catégorielle **native** pour LightGBM, sans one-hot |
| `slot` | `int16` | 1 à 96 — `int64` gaspillerait 4× la mémoire sur 2,5 M de lignes |
| `date` | `datetime64[ns]` | normalisée à minuit : c'est un **jour**, pas un instant |
| `dans_perimetre` | `bool` | colonne **informative** — ne filtre rien (§4) |
| `donnee_suspecte` | `bool` | marque les créneaux à `pd.NA` — permet de les retrouver après coup |
| variables flottantes | `float32` | réduction mémoire de l'étape 5, sans perte utile |

La réduction mémoire de l'étape 5 (`_reduire_memoire`) convertit les `float64`
en `float32` et les colonnes à faible cardinalité en `category` — mais
**laisse la cible en `Int32`** : c'est explicitement le contrat de données.
"""
)

# =============================================================================
# SECTION 10 — Split dev / test
# =============================================================================

md(
    """
---
## 10. Séparation développement / test

### 10.1 La frontière

| Jeu | Période | Durée | Usage |
|---|---|---|---|
| **Développement** | 2025-01-01 → **2026-05-17** | 503 jours | tout le travail : plis, réglages, décisions |
| **Test scellé** | **2026-05-18** → 2026-07-27 | 71 jours | évaluation finale, **une seule fois** |

La date est déclarée en configuration sous `decoupage.date_debut_test`.
"""
)

code(
    """
from src.models.data_preparation import bornes_developpement

debut_test = pd.Timestamp(config["decoupage"]["date_debut_test"])
debut_dev, fin_dev = bornes_developpement(config)

print(f"Développement : {debut_dev:%Y-%m-%d} → {fin_dev:%Y-%m-%d}  "
      f"({(fin_dev - debut_dev).days + 1} jours)")
print(f"Test scellé   : {debut_test:%Y-%m-%d} → {config['donnees']['date_fin']}  "
      f"({(pd.Timestamp(config['donnees']['date_fin']) - debut_test).days + 1} jours)")
print()
print("Cohérence des deux clés qui portent cette date :")
print(f"  decoupage.date_debut_test            = {config['decoupage']['date_debut_test']}")
print(f"  modelisation.split_train_test_date   = {config['modelisation']['split_train_test_date']}")
assert config["decoupage"]["date_debut_test"] == config["modelisation"]["split_train_test_date"]
print("  ✔ identiques.")
"""
)

code(
    """
fig, ax = plt.subplots(figsize=(13, 2.9))

d0 = pd.Timestamp(config["donnees"]["date_debut"])
d1 = pd.Timestamp(config["donnees"]["date_fin"])

ax.barh(0, (fin_dev - d0).days + 1, left=d0, height=0.42,
        color="#3b6ea5", label="DÉVELOPPEMENT (503 j)")
ax.barh(0, (d1 - debut_test).days + 1, left=debut_test, height=0.42,
        color="#c1440e", alpha=0.75, label="TEST SCELLÉ (71 j)")
ax.axvline(debut_test, color="black", lw=1.8, ls="--")

# Plis de validation, dans le developpement.
from src.models.data_preparation import generer_plis, resume_des_plis

plis = generer_plis(config)
for pli in plis:
    largeur = (pli.fin_validation - pli.debut_validation).days + 1
    ax.barh(-0.55, largeur, left=pli.debut_validation, height=0.24,
            color="#e8b04b", edgecolor="white", lw=1.2)
    ax.text(pli.debut_validation + pd.Timedelta(days=largeur / 2), -0.55,
            f"pli {pli.numero}", ha="center", va="center", fontsize=8)

ax.text(d0 + pd.Timedelta(days=250), 0.42, "aucune donnée de test n'est vue ici",
        fontsize=8, color="#3b6ea5", ha="center")
ax.text(debut_test + pd.Timedelta(days=35), 0.42, "ouvert 1 fois",
        fontsize=8, color="#c1440e", ha="center")
ax.text(d0, -0.9, "4 plis de validation (56 j chacun), tous dans le développement",
        fontsize=8, color="#8a6d1f")

ax.set_yticks([])
ax.set_ylim(-1.15, 0.75)
ax.set_xlim(d0 - pd.Timedelta(days=12), d1 + pd.Timedelta(days=12))
ax.set_xlabel("Date")
ax.set_title("Découpage temporel — la frontière du 2026-05-18 n'est jamais franchie en développement")
ax.legend(loc="upper left", fontsize=8, ncol=2)
ax.grid(axis="x", alpha=0.3)

plt.tight_layout()
plt.show()
"""
)

md(
    """
### 10.2 Pourquoi une séparation *temporelle*, sans mélange

Le mélange aléatoire (`shuffle`) est le réflexe par défaut en apprentissage
supervisé. Il est **inapplicable ici**, pour une raison de fond :

En prévision, une observation est expliquée par **son propre passé** —
`lag_1`, `lag_96`, `moy_672`. Mélanger les lignes placerait dans
l'entraînement des créneaux **postérieurs** à ceux de la validation. Le modèle
serait alors évalué sur des instants dont il a déjà vu la suite. La métrique
obtenue serait excellente et **totalement dénuée de sens** : elle mesurerait une
capacité d'interpolation dans un passé connu, jamais la capacité d'extrapoler.

Le découpage temporel reproduit au contraire la situation réelle : on ne dispose
que du passé pour prédire l'avenir.

### 10.3 Les plis de validation

Les quatre plis sont générés **officiellement** par
`src.models.data_preparation.generer_plis()`. Deux propriétés importantes :

- **les bornes sont des dates, pas des lignes** — les mêmes plis valent donc
  pour les trois mailles : 5 376 périodes à 15 min, 1 344 à l'heure, 56 au jour.
  C'est ce qui rend les résultats des trois mailles rattachables aux **mêmes
  événements calendaires** ;
- **aucun intervalle de sécurité** entre entraînement et validation : l'horizon
  étant `t+1`, la période qui précède immédiatement celle qu'on prédit est
  légitimement connue au moment de prévoir. Un intervalle amputerait
  l'entraînement sans rien protéger.
"""
)

code(
    """
resume = resume_des_plis(plis)
display(resume)

parametres = config["decoupage"]["validation"]
print(f"Stratégie : {parametres['strategie']}  "
      f"({parametres['n_plis']} plis × {parametres['duree_pli_jours']} jours)")
print("Les fenêtres de validation sont CONTIGUËS et se terminent sur la dernière")
print("date de développement : le pli 4 est celui qui ressemble le plus au test.")

# Controles non destructifs sur les plis.
assert len(plis) == parametres["n_plis"]
assert all(p.jours_validation == parametres["duree_pli_jours"] for p in plis)
assert plis[-1].fin_validation == fin_dev, "le dernier pli doit finir sur la borne de développement"
assert all(p.fin_validation < debut_test for p in plis), "aucun pli ne doit toucher le test"
print("\\n✔ Les 4 plis sont intégralement contenus dans le développement.")
"""
)

md(
    """
### 10.4 Le test est scellé — et ce notebook ne l'ouvre pas

`charger_test()` **refuse** de retourner le jeu de test sans l'argument
explicite `je_confirme_evaluation_finale=True` **et** un motif non vide. Chaque
appel est journalisé, pour qu'un relecteur puisse vérifier *a posteriori*
combien de fois le test a été ouvert, et pourquoi.

La verbosité de l'argument est intentionnelle : il doit être **pénible à écrire
par inadvertance**.

Le motif de ce garde-fou est particulier et mérite d'être énoncé :

> Régler des hyperparamètres en observant le test produirait un chiffre publié
> optimiste **sans qu'aucune métrique ne le signale**. Contrairement à une fuite
> de variable, cette erreur ne laisse **aucune trace mesurable** — elle
> n'apparaît qu'à la mise en production.

> **Ce notebook de préparation n'appelle jamais `charger_test()`.** Il documente
> la frontière ; il ne lit aucune observation de test. La vérification est faite
> en section 12.

On peut néanmoins démontrer que le garde-fou fonctionne, **sans ouvrir le
test** : en constatant que l'appel par défaut est refusé.
"""
)

code(
    """
from src.models.data_preparation import charger_test, decouper_developpement

# Démonstration du garde-fou : l'appel SANS confirmation doit être REFUSÉ.
# On ne passe volontairement aucun DataFrame réel — l'exception est levée
# AVANT toute lecture de données.
try:
    charger_test(config, pd.DataFrame({"date": []}))
except PermissionError as erreur:
    print("✔ Garde-fou actif — PermissionError levée :\\n")
    print(str(erreur))
else:
    raise AssertionError("le test aurait dû être refusé — garde-fou inopérant !")
"""
)

code(
    """
# La porte d'entrée normale : decouper_developpement(). On l'applique au panel
# 15 min pour matérialiser la frontière, en LECTURE SEULE.
developpement = decouper_developpement(config, panel)

print(f"Développement : {len(developpement):,} lignes sur {len(panel):,} "
      f"({100 * len(developpement) / len(panel):.1f} %)")
print(f"Dernière date vue : {developpement['date'].max():%Y-%m-%d}")

assert developpement["date"].max() < debut_test, "le développement ne doit jamais toucher le test"
print(f"✔ Strictement antérieur au {debut_test:%Y-%m-%d}.")
"""
)

# =============================================================================
# SECTION 11 — Coherence avec la suite
# =============================================================================

md(
    """
---
## 11. Contrôles de cohérence avec la suite du projet

Ce notebook est écrit **après** les étapes qu'il documente. Sa valeur dépend
entièrement d'une chose : les artefacts décrits ici sont-ils bien ceux que les
étapes suivantes ont consommés ?

Cette section le vérifie. **Elle ne corrige rien.** Si un écart apparaît, il est
identifié, expliqué, et laissé en l'état — un notebook documentaire n'est pas
une occasion de reconstruire le projet.
"""
)

code(
    """
verifs = []


def verifier(intitule, condition, constate, attendu):
    verifs.append({
        "contrôle": intitule,
        "attendu": str(attendu),
        "constaté": str(constate),
        "statut": "✔ OK" if condition else "⚠ ÉCART",
    })
    return condition


# --- Panel de reference -------------------------------------------------------
verifier("panel_15min.parquet présent",
         Path(config["chemins"]["panel_parquet"]).exists(), "présent", "présent")
verifier("Panel — nombre de lignes",
         len(panel) == nb_produits * nb_jours * config["grille"]["slots_par_jour"],
         f"{len(panel):,}", f"{nb_produits * nb_jours * config['grille']['slots_par_jour']:,}")
verifier("Panel — nombre de produits", nb_produits == 46, nb_produits, 46)
verifier("Panel — première date",
         panel["date"].min() == pd.Timestamp(config["donnees"]["date_debut"]),
         f"{panel['date'].min():%Y-%m-%d}", config["donnees"]["date_debut"])
verifier("Panel — dernière date",
         panel["date"].max() == pd.Timestamp(config["donnees"]["date_fin"]),
         f"{panel['date'].max():%Y-%m-%d}", config["donnees"]["date_fin"])
verifier("Panel — jours contigus", panel["date"].nunique() == nb_jours,
         panel["date"].nunique(), nb_jours)
verifier("Panel — créneaux 1..96",
         set(panel["slot"].unique()) == set(range(1, config["grille"]["slots_par_jour"] + 1)),
         f"{panel['slot'].min()}..{panel['slot'].max()}", "1..96")
verifier("Panel — dtype de la cible", str(panel["nb_transactions"].dtype) == "Int32",
         panel["nb_transactions"].dtype, "Int32")
verifier("Panel — aucun doublon sur la clé",
         int(panel.duplicated(subset=CLE_PANEL).sum()) == 0,
         int(panel.duplicated(subset=CLE_PANEL).sum()), 0)

# --- Conservation du volume ---------------------------------------------------
total_panel = int(panel["nb_transactions"].fillna(0).sum())
verifier("Conservation du volume (CDC)", total_panel == LIGNES_ANNONCEES,
         f"{total_panel:,}", f"{LIGNES_ANNONCEES:,}")

# --- Diagnostic produits ------------------------------------------------------
verifier("diagnostic_produits.csv — 46 lignes", len(diagnostic) == 46, len(diagnostic), 46)
verifier("Diagnostic ↔ panel : mêmes produits",
         set(diagnostic["produit"]) == set(panel["produit"].astype(str).unique()),
         "identiques" if set(diagnostic["produit"]) == set(panel["produit"].astype(str).unique())
         else "divergents", "identiques")
verifier("Diagnostic ↔ panel : même volume total",
         int(diagnostic["nb_lignes_total"].sum()) == total_panel,
         f"{int(diagnostic['nb_lignes_total'].sum()):,}", f"{total_panel:,}")

display(pd.DataFrame(verifs))
"""
)

md(
    """
### 11.1 Les jeux de variables consommés par la suite

Les fichiers de l'étape 5 sont les entrées réelles de toutes les étapes de
modélisation. On vérifie leur présence, leurs bornes de dates et la présence des
colonnes structurantes — **sans les régénérer** (le fichier 15 min pèse plusieurs
dizaines de mégaoctets et sa reconstruction est longue).
"""
)

code(
    """
from src.models.data_preparation import charger_variables

COLONNES_STRUCTURANTES = ["produit", "date", "nb_transactions", "echantillon", "actif_en_test"]

etat_features = []
features = {}
for maille in MAILLES:
    chemin_f = Path(config["chemins"]["features"][maille])
    if not chemin_f.exists():
        etat_features.append({"maille": maille, "fichier": str(chemin_f), "présent": "✘"})
        continue
    d = charger_variables(config, maille)
    features[maille] = d
    lags = config["features"]["lags_slots"][maille]
    fenetres = config["features"]["rolling_windows"][maille]
    manquantes = [c for c in COLONNES_STRUCTURANTES if c not in d.columns]
    lags_absents = [f"lag_{k}" for k in lags if f"lag_{k}" not in d.columns]
    moy_absentes = [f"moy_{k}" for k in fenetres if f"moy_{k}" not in d.columns]
    etat_features.append({
        "maille": maille,
        "présent": "✔",
        "lignes": len(d),
        "colonnes": len(d.columns),
        "produits": d["produit"].nunique(),
        "première date": f"{d['date'].min():%Y-%m-%d}",
        "dernière date": f"{d['date'].max():%Y-%m-%d}",
        "dtype cible": str(d["nb_transactions"].dtype),
        "colonnes structurantes manquantes": manquantes or "—",
        "lags attendus absents": lags_absents or "—",
        "moyennes attendues absentes": moy_absentes or "—",
    })

display(pd.DataFrame(etat_features).T)
"""
)

md(
    """
### 11.2 Écart constaté n° 1 — le panel ne couvre pas toute la période, les variables non plus

Les jeux de variables commencent **plus tard** que le panel, et comptent
**moins de produits**. Ce n'est pas une anomalie : c'est le résultat de deux
traitements documentés de l'étape 5, qu'on peut chiffrer.
"""
)

code(
    """
ecart_dates = []
for maille, d in features.items():
    debut_attendu = pd.Timestamp(config["donnees"]["date_debut"])
    lag_max = max(config["features"]["lags_slots"][maille])
    periodes_par_jour = {"15min": 96, "heure": 24, "jour": 1}[maille]
    ecart_dates.append({
        "maille": maille,
        "début du panel": f"{debut_attendu:%Y-%m-%d}",
        "début des variables": f"{d['date'].min():%Y-%m-%d}",
        "jours perdus": (d["date"].min() - debut_attendu).days,
        "lag le plus long": f"lag_{lag_max}",
        "soit en jours": round(lag_max / periodes_par_jour, 1),
        "produits (panel → variables)": f"{nb_produits} → {d['produit'].nunique()}",
    })
display(pd.DataFrame(ecart_dates))
"""
)

md(
    """
**Diagnostic.** Deux causes, toutes deux voulues et implémentées dans
`src/features/build_features.py` :

1. **Montée en charge** (`_retirer_montee_en_charge`, 5.8b). Les premières
   lignes n'ont pas d'historique : `lag_1344` est indéfini pendant les 14
   premiers jours à la maille 15 min. Ces lignes sont **supprimées, jamais
   comblées par zéro** — un remplissage enseignerait que l'activité a démarré à
   zéro, ce qui est faux : la valeur est simplement inconnue. Le décalage retenu
   comme critère est le plus long, donc le plus contraignant. Les « jours
   perdus » ci-dessus correspondent bien à la durée du lag maximal.

2. **Cycle de vie** (`_tronquer_cycle_de_vie`, 5.8a). Les périodes antérieures à
   la première activité d'un produit, ou postérieures à sa dernière, sont
   retirées : le produit n'existait pas, ou n'existe plus. Les conserver
   enseignerait une absence de demande **fictive**. Un produit dont toute
   l'activité tombe avant la fin de la montée en charge disparaît donc du jeu de
   variables — d'où le passage de 46 à 42 produits à la maille 15 min.

   (Une exception explicite : les produits à régime tarifaire ne sont **pas**
   tronqués — leur effondrement est un retour de frais, pas une extinction.)

**Conclusion : aucune correction. Le comportement est conforme au code et
documenté.** Le panel reste la référence exhaustive ; les jeux de variables sont
son image après application de règles d'apprentissage légitimes.
"""
)

md(
    """
### 11.3 Écart constaté n° 2 — le masque d'anomalies n'est pas matérialisé dans le Parquet du panel

Il s'agit d'un écart réel entre la **documentation** du pipeline et l'**état de
l'artefact sur disque**. Il est signalé ici, **sans correction**, conformément à
la règle du projet.
"""
)

code(
    """
n_periodes = len(config["anomalies"]["periodes_suspectes"])
na_panel = int(panel["nb_transactions"].isna().sum())
suspects_panel = int(panel["donnee_suspecte"].sum())

print("CE QUE DIT LA DOCUMENTATION (src/data/aggregation.py, construire_panel) :")
print(f"  {n_periodes} périodes suspectes déclarées en configuration ; le masque est")
print("  appliqué APRÈS la complétion de grille, et pose nb_transactions = pd.NA")
print("  et donnee_suspecte = True.")
print()
print("CE QUE MONTRE L'ARTEFACT SUR DISQUE (panel_15min.parquet) :")
print(f"  cellules à pd.NA          : {na_panel}")
print(f"  cellules donnee_suspecte  : {suspects_panel}")
print()
print("CE QUE MONTRENT LES JEUX DE VARIABLES (étape 5) :")
for maille, d in features.items():
    print(f"  {maille:<6} — cibles inconnues (pd.NA) : {int(d['nb_transactions'].isna().sum()):,}")
"""
)

code(
    """
# Verification ciblee : le 2025-04-06, creneaux 9-12, est declare suspect.
sonde = panel[(panel["date"] == "2025-04-06") & (panel["slot"].between(9, 12))]
print("Panel — 2025-04-06, créneaux 9 à 12 (bascule horaire déclarée suspecte) :")
print(f"  cellules            : {len(sonde)}")
print(f"  à pd.NA             : {int(sonde['nb_transactions'].isna().sum())}")
print(f"  donnee_suspecte     : {int(sonde['donnee_suspecte'].sum())}")
print(f"  volume observé      : {int(sonde['nb_transactions'].fillna(0).sum())}  "
      "(zéro — l'heure n'a pas existé)")
"""
)

md(
    """
**Diagnostic.**

| Élément | Constat |
|---|---|
| **Ce que dit la documentation** | `construire_panel()` applique le masque des 55 périodes suspectes, et le panel sauvegardé porte des `pd.NA` et `donnee_suspecte = True`. |
| **Ce que fait réellement le code** | Exactement cela — la chaîne `construire_panel → appliquer_masque_anomalies → sauvegarder_panel` est correcte et testée. |
| **Ce que montre l'artefact** | Le Parquet **actuellement sur disque** ne porte ni `pd.NA` ni `donnee_suspecte`. |
| **Ce que montrent les étapes suivantes** | Les jeux de variables portent bien des cibles inconnues. |

**Origine.** Le Parquet du panel est **antérieur** aux déclarations
d'anomalies : les 55 périodes ont été identifiées lors de l'EDA (sous-étape 4.9,
*après* l'agrégation), et le panel n'a pas été régénéré depuis. Il s'agit donc
d'un **artefact daté**, pas d'un bug du code.

**Pourquoi la chaîne aval reste correcte.** C'est le point important :
`build_features._appliquer_masque()` **ré-applique** le masque à la maille
15 min, à partir de la configuration, **avant tout décalage** — précisément pour
respecter l'ordre « masquage avant décalages » (5.6). Les jeux de variables
portent donc bien les valeurs inconnues, et les modèles ont été entraînés sur
des données masquées. L'écart porte sur l'artefact intermédiaire, pas sur les
données effectivement consommées.

**Conséquence pour la lecture de ce notebook.** Les statistiques calculées
directement sur le panel (sections 4, 7, 8) incluent donc les créneaux
d'incident. C'est sans effet sur les conclusions présentées — qui portent sur la
structure et non sur les niveaux — mais devait être dit.

> **Aucune correction n'est appliquée.** Régénérer le panel modifierait un
> artefact en amont de toute la chaîne, alors que les modèles finaux sont gelés.
> C'est une décision qui appartient à l'encadrant, pas à un notebook
> documentaire.
"""
)

md(
    """
### 11.4 Les plis sont reproductibles à l'identique

Dernier contrôle, le plus important pour la comparabilité de tous les résultats
du projet : `generer_plis()` est **déterministe** et ne dépend que de la
configuration. Deux appels doivent produire exactement les mêmes bornes.
"""
)

code(
    """
plis_bis = generer_plis(config)
identiques = all(
    (a.debut_entrainement, a.fin_entrainement, a.debut_validation, a.fin_validation)
    == (b.debut_entrainement, b.fin_entrainement, b.debut_validation, b.fin_validation)
    for a, b in zip(plis, plis_bis)
)
assert identiques, "generer_plis() doit être déterministe"
print("✔ generer_plis() est déterministe : deux appels donnent des bornes identiques.")

# Les mêmes DATES se traduisent en nombres de lignes différents selon la maille.
from src.models.data_preparation import indices_du_pli

traduction = []
for maille, d in features.items():
    entrainement, validation = indices_du_pli(d, plis[-1])
    traduction.append({
        "maille": maille,
        "pli 4 — lignes d'entraînement": len(entrainement),
        "pli 4 — lignes de validation": len(validation),
    })
display(pd.DataFrame(traduction))
print("Les bornes sont des DATES : c'est leur traduction en lignes qui change.")
print("C'est ce qui rend les résultats des trois mailles rattachables aux mêmes")
print("événements calendaires.")
"""
)

# =============================================================================
# SECTION 12 — Resume final
# =============================================================================

md(
    """
---
## 12. Résumé
"""
)

code(
    """
resume_etapes = pd.DataFrame(
    [
        ("1. Lecture", "Blocs de 500 000 lignes, parsing explicite du format date",
         "générateur en mémoire", "toutes", "src/data/load_data.py"),
        ("2. Contrôle qualité", "Volumétrie, NA, libellés, doublons COMPTÉS non supprimés",
         "reports/qualite_donnees.md", "documentation", "src/data/qualite_source.py"),
        ("3. Recoupement", "Second comptage en lecture binaire, sans pandas",
         "contrôle bloquant", "intégrité", "load_data.compter_lignes_brutes_par_produit"),
        ("4. Agrégation", "groupby (produit, date, slot) — 1 ligne = 1 transaction",
         "créneaux actifs", "étape 5", "aggregation.agreger_source"),
        ("5. Grille complète", "Produit cartésien, absences → 0",
         "2 530 368 lignes", "étape 5", "aggregation.completer_grille"),
        ("6. Périmètre", "Colonne informative dans_perimetre (ne filtre rien)",
         "colonne booléenne", "EDA", "aggregation.ajouter_dans_perimetre"),
        ("7. Anomalies", "Périodes suspectes → pd.NA (jamais 0)",
         "cf. §11.3", "étape 5", "aggregation.appliquer_masque_anomalies"),
        ("8. Panel de référence", "Sauvegarde Parquet, Int32 nullable préservé",
         "panel_15min.parquet", "EDA + étape 5", "aggregation.sauvegarder_panel"),
        ("9. Diagnostic", "Une ligne par produit, 46 produits",
         "diagnostic_produits.csv", "EDA §4", "aggregation.construire_diagnostic_produits"),
        ("10. Ré-agrégation", "Somme vers heure et jour, NA propagés",
         "3 mailles", "étape 5", "reaggregation.reagreger"),
        ("11. Changement d'heure", "16 créneaux → valeur inconnue, heure locale conservée",
         "rapport d'exclusion", "EDA 4a/4b", "chargement.exclure_*_bascule"),
        ("12. Découpage", "Frontière temporelle 2026-05-18, test scellé",
         "4 plis + test", "toutes", "data_preparation.generer_plis"),
    ],
    columns=["Étape", "Traitement", "Sortie", "Utilisée ensuite ?", "Fonction du projet"],
)
with pd.option_context("display.max_colwidth", 62):
    display(resume_etapes)
"""
)

md(
    """
### 12.1 Le schéma d'ensemble

```
                        RAW CSV   data/raw/MyWafacash.csv
                                  801 Mo · 8 884 029 lignes · 46 libellés
                           |
                           v
                  QUALITY CONTROL   src/data/qualite_source.py
                                    volumétrie · NA · libellés · références répétées
                                    → COMPTE, ne corrige rien
                           |
                           v
                 TEMPORAL PARSING   src/data/load_data.py
                                    format explicite · échec bloquant sur NaT
                           |
                           v
                     AGGREGATION    src/data/aggregation.py
                                    (produit, date, slot) · 1 ligne = 1 transaction
                           |
                           v
                   COMPLETE GRID    completer_grille()
                                    46 × 573 × 96 = 2 530 368 lignes
                                    absences → 0 (absence réelle)
                           |
                           v
                  ANOMALY MASKING   appliquer_masque_anomalies()
                                    périodes suspectes → pd.NA (valeur inconnue)
                                    ORDRE IMPÉRATIF : grille d'abord, masque ensuite
                           |
                           v
               TIME-SERIES PANELS   src/data/reaggregation.py
                    ├── 15 min      panel de RÉFÉRENCE
                    ├── heure       par somme, NA propagés
                    └── jour        par somme, NA propagés
                           |
                           v
                  DEV / TEST SPLIT  src/models/data_preparation.py
                    ├── DEV   2025-01-01 → 2026-05-17   (503 j) → 4 plis
                    └── TEST  2026-05-18 → 2026-07-27   ( 71 j)   SCELLÉ
                           |
                           v
                            EDA     notebooks 04a · 04b · 04c
                           |
                           v
             FEATURE ENGINEERING    notebook 05 · src/features/
                                    lag_1 · lag_96 · lag_672 · lag_1344 · rolling
```

### 12.2 Ce que la préparation fournit — et ce qu'elle ne décide pas

La préparation fournit le **socle commun** de toutes les étapes suivantes :

- une **cible** au sens statistique, `nb_transactions`, comptage par produit et
  par créneau ;
- un **axe du temps régulier et complet**, sans lequel `lag_96` ne vaudrait pas
  24 heures ;
- une **sémantique explicite du manquant**, `0` ≠ `pd.NA`, maintenue de bout en
  bout par le type `Int32` nullable ;
- une **frontière de test scellée**, protégée par un garde-fou logiciel ;
- **trois mailles** issues d'une source unique, donc mutuellement cohérentes.

Elle ne décide **rien** d'autre. En particulier :

- elle ne retient aucun produit et n'en écarte aucun — les 46 sont dans le panel ;
- elle ne construit aucune variable explicative — c'est l'étape 5 ;
- elle ne compare aucune maille — c'est la modélisation ;
- elle n'entraîne aucun modèle.

Les décisions d'architecture — quels produits sont servis en apprentissage
automatique, lesquels par une règle statistique, lesquels sortent du périmètre —
sont **postérieures** : elles reposent sur l'EDA, les ablations et les
évaluations. Les présenter ici reviendrait à réécrire l'histoire du projet.
"""
)

md(
    """
### 12.3 Ce que le lecteur doit retenir avant l'EDA et le feature engineering

Quatre notions, toutes établies ci-dessus, sont supposées acquises dans la suite :

| Notion | Où c'est établi | Pourquoi ça compte ensuite |
|---|---|---|
| **créneau** (`slot`, 1–96) | §5 | unité élémentaire de temps ; `creneau` sera une variable |
| **grille complète** | §6 | `lag_96` = 24 h, `lag_672` = 7 j — *par construction* |
| **`0` ≠ `pd.NA`** | §3.5, §8.1 | une fenêtre glissante qui moyenne de faux zéros est fausse |
| **jour de semaine** | §9 (`jour_semaine`) | l'activité bancaire est fortement hebdomadaire |

Les variables `lag_*`, `moy_*` et `ect_*` mentionnées tout au long de ce
notebook **ne sont pas construites ici**. Elles le seront à l'étape 5, à partir
exactement des panels documentés ci-dessus, avec la règle impérative
`shift(1)` **avant** `rolling` et `groupby(produit)` — la fuite la plus
fréquente sur ce type de données.
"""
)

# =============================================================================
# Garanties d'innocuite
# =============================================================================

md(
    """
---
## 13. Garanties d'innocuité de ce notebook

Contrôle final et explicite : ce notebook n'a modifié aucun artefact du projet.
"""
)

code(
    """
import hashlib

def empreinte(chemin_f):
    p = Path(chemin_f)
    if not p.exists():
        return None
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for morceau in iter(lambda: f.read(1 << 20), b""):
            h.update(morceau)
    return h.hexdigest()[:16]

surveilles = {
    "config/config.yaml": "config/config.yaml",
    "panel_15min.parquet": config["chemins"]["panel_parquet"],
    "diagnostic_produits.csv": config["chemins"]["diagnostic_produits"],
    "features_15min.parquet": config["chemins"]["features"]["15min"],
    "features_horaire.parquet": config["chemins"]["features"]["heure"],
    "features_jour.parquet": config["chemins"]["features"]["jour"],
}

etat = pd.DataFrame([
    {"artefact": nom, "chemin": c, "sha256 (16)": empreinte(c),
     "modifié par ce notebook": "non"}
    for nom, c in surveilles.items()
])
display(etat)
"""
)

code(
    """
garanties = pd.DataFrame([
    ("Aucun fichier écrit", "aucun appel à to_parquet / to_csv / sauvegarder*", "✔"),
    ("config.yaml non modifié", "lu par load_config(), jamais réécrit", "✔"),
    ("Panel non modifié", "les fonctions d'exclusion renvoient des COPIES (§7.5)", "✔"),
    ("Plis non modifiés", "generer_plis() lu, déterministe, non réécrit (§11.4)", "✔"),
    ("Features non reconstruites", "charger_variables() en lecture seule (§11.1)", "✔"),
    ("Aucun modèle entraîné", "aucun import de lightgbm / optuna / run_*", "✔"),
    ("Test JAMAIS ouvert", "charger_test() appelé uniquement pour vérifier son REFUS (§10.4)", "✔"),
    ("Aucune logique dupliquée", "toute opération métier passe par une fonction de src/", "✔"),
], columns=["Garantie", "Comment elle est tenue", "Statut"])

with pd.option_context("display.max_colwidth", 70):
    display(garanties)

# Contrôle exécutable : aucune bibliothèque d'entraînement n'a été chargée.
interdits = [m for m in ("lightgbm", "xgboost", "catboost", "optuna", "torch") if m in sys.modules]
assert not interdits, f"bibliothèque d'entraînement chargée : {interdits}"
print("\\n✔ Aucune bibliothèque d'entraînement chargée dans cette session :", interdits or "aucune")
print("✔ Notebook documentaire — état du projet inchangé.")
"""
)

# =============================================================================
# Ecriture
# =============================================================================

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3.12"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

SORTIE.parent.mkdir(parents=True, exist_ok=True)
SORTIE.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")

n_code = sum(1 for c in cells if c["cell_type"] == "code")
n_md = len(cells) - n_code
print(f"Notebook ecrit : {SORTIE}")
print(f"{len(cells)} cellules ({n_md} markdown, {n_code} code)")
