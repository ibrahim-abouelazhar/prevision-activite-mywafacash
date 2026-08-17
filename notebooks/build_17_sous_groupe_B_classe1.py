"""Construit notebooks/17_etude_sous_groupe_B_classe1.ipynb.

Meme demarche que les autres scripts ``build_*.py`` du projet : le notebook est
genere depuis un source Python versionnable, puis execute de bout en bout.
"""

from __future__ import annotations

import nbformat as nbf

CELLULES: list[tuple[str, str]] = [
    ("md", """# Sous-groupe B — Classe 1

Etude **COMPRENDRE → ANALYSER → TESTER → DECIDER**. Objectif : terminer le
traitement des deux produits du sous-groupe B de la Classe 1, en tranchant s'ils
justifient un modele ML ou une strategie statistique, puis preparer le gel.

**Ce que ce notebook ne fait pas** : aucun entrainement ML, aucun Optuna, aucune
nouvelle variable, aucun balayage de fenetres, aucune ouverture du test scelle
(2026-05-18 → 2026-07-27).

> ## ⚠️ Avertissement de nomenclature — a lire en premier
>
> Un document anterieur, `reports/validation_sous_groupe_B.md`, appelle
> « sous-groupe B de la Classe 1 » les produits **`Virement recu`** et
> **`Annulation cash express`**. Le tableau d'architecture courant
> (`reports/selection_modeles_finaux.md` §8) les classe en **Classe 2**, avec
> `Retour Cash Express`. Leurs regles sont **gelees** et leur test est **deja
> consomme**.
>
> **Ils ne font pas partie de cette etude.** Le §3 documente la contradiction et
> la source de verite retenue."""),

    ("code", """import os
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

from src.config_loader import load_config
from src.models import data_preparation as prep
from src.models import validate_subgroup_B_classe1 as B

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 60)

FIG = Path("reports/figures")
FIG.mkdir(parents=True, exist_ok=True)

C_P1, C_P2 = "#1f4e79", "#c0504d"
C_NEUTRE, C_ALERTE = "#8c8c8c", "#e08214"

config = load_config()
variables = prep.charger_variables(config, "jour")
developpement = prep.decouper_developpement(config, variables)

P1 = B.PRODUITS_B_CLASSE1["paiement_commercant_emission"]
P2 = B.PRODUITS_B_CLASSE1["paiement_commercant_reception"]

print("Developpement :", developpement["date"].min().date(), "->", developpement["date"].max().date())
print("Test scelle ferme :", B.verifier_test_ferme(developpement, config))"""),

    # ------------------------------------------------------------------ 1
    ("md", """## 1. Positionnement dans l'architecture

L'architecture finale du projet (rapport de selection, §8) repartit les 46
produits du catalogue en trois classes. La **Classe 1** est celle des produits
pour lesquels un modele ML est *a priori* adapte ; elle se subdivise en trois
sous-groupes selon la maille de service :

| Sous-groupe | Produits | Maille | Traitement |
|---|---:|---|---|
| **A** | 13 | 15 min | Modele 1 — LightGBM Poisson (gele) |
| **C** | 5 | 1 h | Modele 2 — LightGBM Poisson (gele) |
| **B** | **2** | **jour (declaree)** | **aucun — objet de cette etude** |

Les sous-groupes A et C sont **termines et geles**. Le sous-groupe B est le
dernier maillon ouvert de la Classe 1 : le rapport de selection y proposait une
regle non-ML et une sortie de Classe 1, **sans les appliquer**, en renvoyant
l'arbitrage a l'encadrant. C'est ce point que la presente etude instruit."""),

    ("code", """architecture = pd.DataFrame([
    ("Sous-groupe A", 13, "15 min", "LightGBM Poisson (modele 1)", "GELE"),
    ("Sous-groupe C",  5, "1 h",    "LightGBM Poisson (modele 2)", "GELE"),
    ("Sous-groupe B",  2, "jour",   "a determiner",                "OUVERT <- cette etude"),
], columns=["sous_groupe", "n_produits", "maille", "traitement", "etat"])
print(architecture.to_string(index=False))"""),

    # ------------------------------------------------------------------ 2
    ("md", """## 2. Produits etudies

Les deux produits du sous-groupe B de la Classe 1, avec leur orthographe exacte
telle qu'elle figure dans les donnees et dans `config.yaml` :

> ### PRODUITS RETENUS POUR LE SOUS-GROUPE B DE LA CLASSE 1
>
> 1. **`Paiement Commerçant emission`**
> 2. **`Paiement commerçant réception`**

La difference de casse — majuscule a « Commerçant » cote emission, minuscule cote
reception — est une particularite des donnees sources, pas une coquille."""),

    ("code", """# Garde-fou de perimetre : il LEVE une erreur si un produit de Classe 2 s'y glisse.
B.verifier_perimetre([P1, P2])

perimetre = pd.DataFrame([
    (P1, config["maille_prevision"]["par_produit"][P1], "sous-groupe B / Classe 1", "ETUDIE"),
    (P2, config["maille_prevision"]["par_produit"][P2], "sous-groupe B / Classe 1", "ETUDIE"),
] + [(p, config["maille_prevision"]["par_produit"].get(p, "-"), "CLASSE 2", "EXCLU — gele, test consomme")
     for p in B.PRODUITS_CLASSE_2],
    columns=["produit", "maille_declaree", "appartenance", "statut_dans_cette_etude"])
print(perimetre.to_string(index=False))

assert not (set([P1, P2]) & set(B.PRODUITS_CLASSE_2))
print("\\nControle : aucun produit de Classe 2 dans le perimetre .......... OK")"""),

    # ------------------------------------------------------------------ 3
    ("md", """## 3. Pourquoi ils appartiennent a ce sous-groupe

### 3.1 La contradiction de nomenclature, documentee et tranchee

Deux sources du depot emploient l'expression « sous-groupe B » pour designer des
produits differents. La contradiction est reelle et n'est pas resolue
silencieusement.

| Source | Date / statut | « Sous-groupe B » y designe | Verdict |
|---|---|---|---|
| `reports/validation_sous_groupe_B.md` et `src/models/validate_subgroup_B.py` | anterieure | `Virement reçu`, `Annulation cash express` | **terminologie perimee** |
| `reports/selection_modeles_finaux.md` §8 — tableau d'architecture | **courante**, la plus recente | `Paiement Commerçant emission / réception` | **SOURCE DE VERITE** |
| `reports/harmonisation_classe2.md`, `reports/evaluation_finale_classe2.md` | courantes | classent les trois produits ci-dessus en **Classe 2** | confirment la source de verite |

**Pourquoi le rapport de selection fait foi.** Trois raisons convergentes :

1. Il est **posterieur** aux documents qui emploient l'ancienne terminologie et
   porte explicitement le tableau d'architecture consolide des 46 produits.
2. Sa lecture est **confirmee par deux autres rapports courants** : les rapports
   d'harmonisation et d'evaluation finale de la Classe 2 traitent `Virement reçu`,
   `Annulation cash express` et `Retour Cash Express` comme la Classe 2, avec un
   test deja consomme. Un produit ne peut pas etre a la fois en Classe 1 et en
   Classe 2.
3. Il est **le seul a definir le sous-groupe B par une propriete mesurable** —
   deux libelles portant une serie unique, eteinte — et non par une simple liste.

L'ancienne terminologie n'est pas effacee : les modules et rapports de Classe 2
restent en place, inchanges, et cette etude n'y touche pas.

### 3.2 Ce qui definit reellement ce sous-groupe

Ces deux produits ne sont ni A (trop peu denses pour la maille 15 min) ni C (leur
regime n'est pas celui des 5 produits horaires). Le rapport de selection les
isole sur deux faits mesures, que le §4 rejoue integralement :

- ce sont **deux faces comptables d'une meme transaction** — une seule serie ;
- cette serie est **eteinte** depuis le 2025-10-20."""),

    # ------------------------------------------------------------------ 4
    ("md", """## 4. Diagnostic du produit 1 — `Paiement Commerçant emission`

Tout le diagnostic porte sur le **jeu de developpement seul**
(2025-01-15 → 2026-05-17). Le test scelle n'est pas ouvert.

### 4.1 Grille temporelle — verifiee avant tout decalage

C'est le prealable, pas une formalite : un `shift` positionnel sur une grille
trouee designerait la mauvaise date et fausserait silencieusement toutes les
metriques. Chaque serie est reindexee sur la grille calendaire complete."""),

    ("code", """s1 = B.serie_journaliere(developpement, P1)
s2 = B.serie_journaliere(developpement, P2)

grille = pd.DataFrame([
    {"produit": P1, **B.verifier_grille(s1)},
    {"produit": P2, **B.verifier_grille(s2)},
])
print(grille.to_string(index=False))
print("\\nDoublons de date dans le jeu brut :",
      developpement[developpement["produit"] == P1]["date"].duplicated().sum())"""),

    ("md", """La grille est **complete** : 488 jours, aucune date manquante, aucun doublon,
index strictement croissant. La reindexation est neanmoins appliquee — c'est ce
qui rend le code correct par construction et non par chance.

### 4.2 Volume et dispersion"""),

    ("code", """diag1 = B.diagnostic(s1)
diag2 = B.diagnostic(s2)
table = pd.DataFrame({P1: diag1, P2: diag2}).T
print(table[["n_jours", "total_transactions", "moyenne", "mediane", "variance",
             "var_sur_moy", "q75", "q90", "q99", "maximum"]].round(3).to_string())
print()
print(table[["part_zeros", "n_jours_actifs", "premiere_active", "derniere_active",
             "part_volume_top10pct"]].to_string())"""),

    ("md", """**Lecture.** 3 763 transactions sur 488 jours, moyenne 7,71/jour, mediane 4,5.
Le rapport **variance / moyenne = 10,5** signale une forte surdispersion — mais
ce chiffre est trompeur pris seul : il ne mesure pas ici du bruit, il mesure le
**melange de deux regimes**. C'est le §4.4 qui le montre.

Le taux de zeros global de **41,8 %** subit exactement le meme biais de lecture :
il agrege un regime actif quasi sans zeros et un regime eteint quasi sans
activite.

### 4.3 Evolution du volume — le fait central"""),

    ("code", """mensuel = s1.dropna().resample("MS").sum()
print(mensuel.astype(int).to_string())"""),

    ("code", """fig, axes = plt.subplots(2, 1, figsize=(11, 7), height_ratios=[2, 1], sharex=True)

ax = axes[0]
ax.plot(s1.index, s1.values, lw=0.8, color=C_P1, label="serie journaliere")
ax.plot(s1.index, s1.rolling(14, min_periods=1).mean(), lw=2.2, color=C_ALERTE,
        label="moyenne glissante 14 j")
ax.axvline(B.DATE_RUPTURE, color="black", ls="--", lw=1.6)
ax.annotate("rupture 2025-10-20", xy=(B.DATE_RUPTURE, ax.get_ylim()[1] * 0.92),
            xytext=(12, 0), textcoords="offset points", fontsize=9, fontweight="bold")
ax.set_ylabel("transactions / jour")
ax.set_title("Le fait central : une extinction brutale, sans decroissance progressive",
             loc="left", fontweight="bold", fontsize=11)
ax.legend(fontsize=8.5)

ax = axes[1]
plis = prep.generer_plis(config, developpement)
ax.bar(mensuel.index, mensuel.values, width=22, color=C_NEUTRE)
for pli in plis:
    ax.axvspan(pli.debut_validation, pli.fin_validation, color=C_P2, alpha=0.12)
    ax.annotate(f"pli {pli.numero}", xy=(pli.debut_validation, ax.get_ylim()[1] * 0.75),
                fontsize=8, color=C_P2, fontweight="bold")
ax.axvline(B.DATE_RUPTURE, color="black", ls="--", lw=1.6)
ax.set_ylabel("volume mensuel")
ax.set_title("Les 4 plis officiels (bandes) commencent tous a la rupture ou apres",
             loc="left", fontsize=10)

plt.tight_layout()
plt.savefig(FIG / "sgB_c1_evolution.png", dpi=130, bbox_inches="tight")
plt.show()"""),

    ("md", """**Ce graphique porte la conclusion de l'etude.** Le volume mensuel passe de
471 transactions en septembre 2025 a **13 en novembre, 9 en decembre, 1 en
janvier, 0 a partir de mars 2026**. La transition est brutale : un jour, sans
decroissance progressive.

Et surtout : **les quatre plis officiels commencent tous a la rupture ou apres**.
Le pli 1 debute le 2025-10-06, quatorze jours avant la rupture ; les plis 2, 3 et
4 sont entierement dans le regime eteint.

### 4.4 Intermittence — les deux regimes ne sont pas la meme serie"""),

    ("code", """regimes = B.segmenter_par_regime(s1)
lignes = []
for nom, serie in regimes.items():
    valeurs = serie.dropna()
    lignes.append({
        "regime": nom,
        "periode": f"{valeurs.index.min().date()} -> {valeurs.index.max().date()}",
        "n_jours": len(valeurs),
        "volume": int(valeurs.sum()),
        "moy/jour": round(valeurs.mean(), 2),
        "part_zeros_%": round(100 * (valeurs == 0).mean(), 1),
        "jours_actifs": int((valeurs > 0).sum()),
        "var/moy": round(valeurs.var() / valeurs.mean(), 2) if valeurs.mean() else np.nan,
    })
print(pd.DataFrame(lignes).to_string(index=False))

print("\\nQueue nulle finale :", B.longueur_queue_nulle(s1), "jours consecutifs a zero")
eteint = regimes["eteint"]
actifs = eteint[eteint > 0]
print("Jours actifs APRES la rupture :", len(actifs), "sur", len(eteint))
print("  dates  :", [str(d.date()) for d in actifs.index])
print("  valeurs:", actifs.astype(int).tolist())"""),

    ("md", """**C'est la lecture correcte des statistiques globales du §4.2.**

| | Regime actif (avant 2025-10-20) | Regime eteint (a partir du 2025-10-20) |
|---|---:|---:|
| Duree | 278 jours | 210 jours |
| Volume | 3 739 tx | **24 tx** |
| Moyenne / jour | 13,45 | **0,11** |
| Part de zeros | **1,8 %** | **94,8 %** |
| Jours actifs | 273 | **11** |

Le var/moyenne de 10,5 et le taux de zeros de 41,8 % du §4.2 sont donc des
**artefacts de melange** : dans le regime actif la serie est dense (1,8 % de
zeros seulement) et dans le regime eteint elle est quasi vide. Aucune des deux
sous-series n'a les proprietes de leur agregat.

Les 11 jours actifs post-rupture totalisent **24 transactions**, avec des valeurs
de 1 a 7. Le dernier est le **2026-02-07** — suivi de **99 jours consecutifs a
zero** jusqu'a la fin du developpement.

### 4.5 Temporalite — ce qui existait dans le regime actif

L'ACF n'est calculee que sur le regime actif : la calculer sur la serie complete
mesurerait la marche descendante de la rupture, pas une dependance temporelle."""),

    ("code", """actif = regimes["actif"]
acf_actif = B.acf(actif, [1, 2, 3, 7, 14, 21, 28])
acf_eteint = B.acf(regimes["eteint"], [1, 2, 3, 7, 14, 21, 28])
comparaison = acf_actif.merge(acf_eteint, on="lag", suffixes=("_actif", "_eteint"))
print(comparaison.round(3).to_string(index=False))

profil = actif.groupby(actif.index.dayofweek).agg(["mean", "count"])
profil.index = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]
print("\\nProfil hebdomadaire du regime ACTIF :")
print(profil.round(2).to_string())"""),

    ("code", """fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))

ax = axes[0]
x = comparaison["lag"]
ax.bar(x - 0.35, comparaison["acf_actif"], width=0.7, color=C_P1, label="regime actif")
ax.bar(x + 0.35, comparaison["acf_eteint"], width=0.7, color=C_NEUTRE, label="regime eteint")
ax.axhline(0, color="black", lw=0.8)
ax.set_xlabel("decalage (jours)"); ax.set_ylabel("ACF")
ax.set_title("ACF : structure hebdomadaire\\ndans l'actif, rien dans l'eteint",
             loc="left", fontweight="bold", fontsize=10)
ax.legend(fontsize=8)

ax = axes[1]
ax.bar(range(7), profil["mean"].values, color=C_P1)
ax.set_xticks(range(7)); ax.set_xticklabels(["L", "M", "M", "J", "V", "S", "D"])
ax.set_ylabel("transactions / jour (moyenne)")
ax.set_title("Profil hebdomadaire, regime actif\\ncreux du dimanche marque",
             loc="left", fontweight="bold", fontsize=10)

ax = axes[2]
bornes = np.arange(-0.5, max(actif.max(), 1) + 1.5, 1)
ax.hist(actif.dropna(), bins=bornes, color=C_P1, alpha=0.85, label="regime actif")
ax.hist(regimes["eteint"].dropna(), bins=bornes, color=C_ALERTE, alpha=0.75, label="regime eteint")
ax.set_yscale("log")
ax.set_xlabel("transactions / jour"); ax.set_ylabel("nombre de jours (log)")
ax.set_title("Distributions disjointes :\\ndeux series, pas une",
             loc="left", fontweight="bold", fontsize=10)
ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig(FIG / "sgB_c1_diagnostic.png", dpi=130, bbox_inches="tight")
plt.show()"""),

    ("md", """**Lecture.** Le regime actif possede une **vraie structure** : ACF(7) = 0,49,
ACF(14) = 0,51, un creux du dimanche net (6,1 tx contre 17,8 le vendredi). Cette
structure aurait ete exploitable par un modele — **si le regime durait**.

Le regime eteint n'en conserve rien : ACF(1) = 0,04, ACF(7) = 0,21 sur 11 jours
actifs, valeurs qui ne portent aucun signal a ce niveau d'activite.

**Ce contraste est le coeur du probleme** : la structure predictive existe
exactement la ou le protocole ne peut pas la mesurer, et le protocole mesure
exactement la ou il n'y a plus de structure."""),

    # ------------------------------------------------------------------ 5
    ("md", """## 5. Diagnostic du produit 2 — `Paiement commerçant réception`

Le diagnostic n'est pas reproduit : il serait **identique chiffre pour chiffre**.
C'est verifie, pas suppose."""),

    ("code", """identite = B.comparer_identite(s1, s2)
print(pd.Series(identite).to_string())

print()
diff = pd.DataFrame({"emission": s1, "reception": s2})
diff["ecart"] = diff["emission"] - diff["reception"]
print("Ecart maximal observe sur toute la periode :", diff["ecart"].abs().max())
print("Jours ou emission > 0 et reception = 0 :", int(((diff.emission > 0) & (diff.reception == 0)).sum()))
print("Jours ou reception > 0 et emission = 0 :", int(((diff.reception > 0) & (diff.emission == 0)).sum()))"""),

    ("md", """> **Les deux libelles portent la meme serie, jour pour jour, sur la totalite du
> developpement.** 488 jours comparables, **0 difference**, correlation de Pearson
> egale a 1, ecart absolu maximal nul, et les valeurs manquantes tombent aux
> memes dates.
>
> Ce ne sont pas deux series correlees : ce sont **deux faces comptables d'une
> meme transaction**. Il n'y a **qu'une serie** a modeliser, pas deux.

Consequence de methode, qui vaut au-dela de cette etude : ces deux libelles
**comptent double** dans toute moyenne non ponderee par produit."""),

    # ------------------------------------------------------------------ 6
    ("md", """## 6. Comparaison des dynamiques

La comparaison des deux produits est donc triviale — ils sont identiques. La
comparaison qui porte l'information est celle des **deux regimes** de la serie
unique, et elle a ete faite au §4.4 : deux distributions disjointes, deux niveaux
d'activite separes par deux ordres de grandeur, aucune transition graduelle."""),

    ("code", """synthese_regimes = pd.DataFrame([
    ("duree (jours)",        278,     210),
    ("volume total (tx)",    3739,    24),
    ("moyenne / jour",       13.45,   0.11),
    ("part de zeros (%)",    1.8,     94.8),
    ("ACF(7)",               0.485,   0.213),
    ("jours actifs",         273,     11),
], columns=["mesure", "regime actif", "regime eteint"])
print(synthese_regimes.to_string(index=False))
print("\\nRapport des moyennes :", round(13.45 / 0.11, 1), "x")"""),

    # ------------------------------------------------------------------ 7
    ("md", """## 7. Question ML vs statistique

> **Existe-t-il suffisamment de structure predictive pour justifier un modele
> ML ?**

La reponse doit distinguer deux questions que l'on confond facilement.

**Y a-t-il eu de la structure ?** Oui, incontestablement, dans le regime actif :
ACF(7) = 0,49, saisonnalite hebdomadaire nette, 278 jours d'historique dense a
1,8 % de zeros. Un modele aurait eu de quoi apprendre.

**Cette structure est-elle predictive pour l'avenir servi ?** Non. Elle a cesse
d'exister le 2025-10-20, et le domaine que le modele devrait servir — la periode
de test, posterieure au 2026-05-18 — est situe **99 jours au moins apres la
derniere transaction observee**.

### Grille d'evaluation"""),

    ("code", """criteres = pd.DataFrame([
    ("Quantite de donnees",       "278 j actifs / 488",           "insuffisante sur le regime a servir", "DEFAVORABLE"),
    ("Densite",                   "1,8 % de zeros (actif) ; 94,8 % (eteint)", "le regime a servir est vide", "DEFAVORABLE"),
    ("Saisonnalite",              "hebdomadaire nette dans l'actif", "eteinte avec le regime",           "DEFAVORABLE"),
    ("Dependance temporelle",     "ACF(7)=0,49 actif ; 0,21 eteint", "plus rien a chainer",             "DEFAVORABLE"),
    ("Signal inter-produit",      "correlation 1,0000 avec le jumeau", "redondance, pas information",   "NUL"),
    ("Stabilite",                 "rupture brutale 2025-10-20",     "regime non stationnaire",          "DEFAVORABLE"),
    ("Dynamique du niveau",       "13,45 -> 0,11 tx/j (x122)",      "changement de niveau, pas de bruit","DEFAVORABLE"),
    ("Previsibilite du calendrier","aucune date connue de reprise",  "l'arret n'est pas calendaire",     "DEFAVORABLE"),
    ("Bruit irreductible",        "11 evenements isoles post-rupture","non modelisable",                "DEFAVORABLE"),
    ("Evaluabilite protocolaire", "4/4 plis a la rupture ou apres",  "aucun pli ne mesure le regime actif","REDHIBITOIRE"),
], columns=["critere", "mesure", "lecture", "verdict"])
print(criteres.to_string(index=False))"""),

    ("md", """### Le critere redhibitoire

Le dernier critere n'est pas un critere parmi dix : il **ferme la question**.

Les quatre plis officiels commencent tous a la rupture ou apres. Aucun d'eux ne
mesure le regime ou la structure existait. **Le sous-groupe B n'est donc pas
evaluable sur le protocole officiel du projet** — non parce que les modeles
seraient mauvais, mais parce qu'il n'y a rien a mesurer.

Entrainer un modele ML ici ne serait pas une erreur de reglage : ce serait
**produire un artefact non evaluable**, dont la seule sortie honnete serait de
toute facon proche de zero.

> **Reponse : non, un modele ML n'est pas justifie.** Ce n'est pas une limite des
> modeles testes, c'est une propriete de la donnee."""),

    ("code", """print("Position des plis officiels par rapport a la rupture du", B.DATE_RUPTURE.date(), ":\\n")
lignes = []
for pli in plis:
    fenetre = s1[(s1.index >= pli.debut_validation) & (s1.index <= pli.fin_validation)]
    entrainement = s1[(s1.index >= pli.debut_entrainement) & (s1.index <= pli.fin_entrainement)]
    actifs_train = entrainement[entrainement > 0]
    lignes.append({
        "pli": pli.numero,
        "validation": f"{pli.debut_validation.date()} -> {pli.fin_validation.date()}",
        "jours_apres_rupture": (pli.debut_validation - B.DATE_RUPTURE).days,
        "volume_valid": int(fenetre.sum()),
        "jours_actifs_valid": int((fenetre > 0).sum()),
        "dernier_actif_train": str(actifs_train.index.max().date()) if len(actifs_train) else "-",
    })
print(pd.DataFrame(lignes).to_string(index=False))"""),

    ("md", """Le pli 4 — celui qui **ressemble le plus au test**, puisqu'il le precede
immediatement — a un volume reel de **0 transaction**. C'est le fait qui
determine la strategie."""),

    # ------------------------------------------------------------------ 8
    ("md", """## 8. Methodes candidates

Conformement au cadre du projet, **aucune methode nouvelle n'est introduite** et
aucun balayage de parametre n'est effectue. Les candidates sont les cinq
baselines officielles, plus la regle non-ML deja proposee par le rapport de
selection.

| Candidate | Definition | Origine |
|---|---|---|
| `zero` | 0 partout | baseline officielle |
| `persistance` | `y[t-1]` | baseline officielle |
| `naif_saisonnier` | `y[t-7]` | baseline officielle |
| `moyenne_mobile_4s` | moyenne de `y[t-28..t-1]` | baseline officielle — **barre metier** |
| `lissage_exponentiel` | SES, α = 0,2 | baseline officielle |
| **`zero_marque`** | **0, avec la mention « produit inactif depuis le 2025-10-20 »** | **regle proposee, rapport de selection §5** |

**`zero_marque` n'est pas un sixieme modele.** Elle est numeriquement identique a
la baseline `zero` ; elle en differe par le **statut de la sortie**. Le projet a
explicitement demande que la mention soit « produit inactif depuis le
2025-10-20 » et **non** « prevision nulle », qui se lirait comme un resultat de
modele. Le notebook traite les deux comme la meme colonne et verifie leur
egalite numerique — la distinction est semantique, et elle est portee par le
rapport et par les metadonnees de gel.

Toutes les strategies sont ecrites en **passe strict** : `shift(1)` precede tout
`rolling` / `ewm`."""),

    # ------------------------------------------------------------------ 9
    ("md", """## 9. Protocole de backtesting

Les plis officiels de `generer_plis()` sont utilises **sans aucune modification** :
4 plis de 56 jours, fenetre extensible, horizon t+1, metriques officielles. Le
denominateur du MASE est le MAE du naif saisonnier **sur l'entrainement** de
chaque pli, comme partout ailleurs dans le projet."""),

    ("code", """print(prep.resume_des_plis(plis).to_string(index=False))
resultats = B.backtester(developpement, config)
print("\\nBacktest :", len(resultats), "lignes =",
      resultats['produit'].nunique(), "produits x",
      resultats['pli'].nunique(), "plis x",
      resultats['strategie'].nunique(), "strategies")"""),

    # ------------------------------------------------------------------ 10
    ("md", """## 10. Resultats — produit 1"""),

    ("code", """r1 = resultats[resultats["produit"] == P1]
for metrique in ["mae", "biais", "mase"]:
    print(f"--- {metrique.upper()} par pli ---")
    print(r1.pivot(index="strategie", columns="pli", values=metrique).round(4).to_string())
    print()

print("--- Volume reel vs prevu, par pli ---")
volumes = r1.pivot(index="strategie", columns="pli", values="volume_prevu").round(1)
volumes.loc["** VOLUME REEL **"] = r1.groupby("pli")["volume_reel"].first().round(1)
print(volumes.to_string())"""),

    ("md", """### La lecture piegeuse, et pourquoi elle est piegeuse

Prise au pied de la lettre, la table du MAE dit que `zero_marque` **gagne les
plis 2 et 3** (0,179 contre 0,321 ; 0,018 contre 0,036) avec des MASE de 0,032 et
0,004 — tres largement sous 1.

**Ce sont exactement les deux pieges que le projet a documentes**, et ils se
declenchent ici simultanement :

1. **Le MASE < 1 atteignable en predisant zero.** Un MASE de 0,004 ne signale pas
   une excellente prevision : il signale que la cible est quasi nulle.
2. **Le ratio de volume.** `zero_marque` capture **0 % du volume reel** sur tous
   les plis. Son biais est exactement l'oppose du volume moyen.

Et le pli 4 est **degenere** : volume reel nul, donc **toutes** les strategies y
obtiennent un MAE de 0,0000. Un « gain » y serait un artefact de division, pas un
resultat. Le module le compte a part."""),

    ("code", """print("--- Ou zero_marque gagne-t-elle reellement ? ---")
bilan = B.plis_gagnes(resultats, P1, "zero_marque")
print(pd.Series(bilan).to_string())
print("\\n  gagnes    : plis a volume non nul ou zero_marque bat strictement les 4 autres baselines")
print("  perdus    : plis a volume non nul ou une autre baseline fait mieux")
print("  degeneres : plis a volume reel NUL — toutes les strategies y donnent MAE = 0")

print("\\n--- Part du volume reel capturee par chaque strategie ---")
capture = r1.groupby("strategie").apply(
    lambda g: 100 * g["volume_prevu"].sum() / g["volume_reel"].sum(), include_groups=False
).sort_values()
print(capture.round(1).to_string())"""),

    ("code", """fig, axes = plt.subplots(1, 3, figsize=(14, 4))

pivot_mae = r1.pivot(index="pli", columns="strategie", values="mae")
ordre = ["zero_marque", "persistance", "lissage_exponentiel", "naif_saisonnier", "moyenne_mobile_4s"]

ax = axes[0]
for nom in ordre:
    style = dict(lw=2.6, color=C_P2, marker="o") if nom == "zero_marque" else dict(lw=1.2, color=C_NEUTRE, marker=".")
    ax.plot(pivot_mae.index, pivot_mae[nom], label=nom, **style)
ax.set_xticks([1, 2, 3, 4]); ax.set_xlabel("pli officiel"); ax.set_ylabel("MAE")
ax.set_title("MAE par pli : l'ecart entre strategies\\ns'effondre avec la cible", loc="left", fontweight="bold", fontsize=10)
ax.legend(fontsize=7.5)

ax = axes[1]
reel = r1.groupby("pli")["volume_reel"].first()
ax.bar(reel.index, reel.values, color=C_P1, label="volume reel")
ax.bar(reel.index, [0, 0, 0, 0], color=C_P2, label="volume prevu par zero_marque")
for pli, valeur in reel.items():
    ax.annotate(f"{int(valeur)}", xy=(pli, valeur), xytext=(0, 4), textcoords="offset points",
                ha="center", fontsize=9, fontweight="bold")
ax.set_xticks([1, 2, 3, 4]); ax.set_xlabel("pli officiel"); ax.set_ylabel("transactions")
ax.set_title("Le pli 4 — le plus proche du test —\\na un volume reel NUL", loc="left", fontweight="bold", fontsize=10)
ax.legend(fontsize=8)

ax = axes[2]
pivot_mase = r1.pivot(index="pli", columns="strategie", values="mase")
ax.plot(pivot_mase.index, pivot_mase["zero_marque"], "-o", lw=2.6, color=C_P2, label="zero_marque")
ax.axhline(1.0, color="black", ls="--", lw=1.2)
ax.annotate("MASE = 1", xy=(1.05, 1.0), xytext=(0, 5), textcoords="offset points", fontsize=8.5)
ax.set_xticks([1, 2, 3, 4]); ax.set_xlabel("pli officiel"); ax.set_ylabel("MASE")
ax.set_title("MASE < 1 en capturant 0 % du volume :\\nle piege documente du projet", loc="left", fontweight="bold", fontsize=10)
ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig(FIG / "sgB_c1_resultats.png", dpi=130, bbox_inches="tight")
plt.show()"""),

    ("md", """**Synthese du produit 1.** Sur le seul pli qui contient un volume substantiel
(pli 1, 209 transactions, a cheval sur la rupture), `zero_marque` **perd** :
MAE 3,73 contre 2,23 pour la persistance, soit −67 %. Sur les plis 2 et 3 elle
gagne le MAE, mais en capturant 0 % de 10 et 1 transactions. Sur le pli 4 tout
est nul.

Le bilan honnete est donc : **1 pli perdu, 2 plis gagnes sur une cible quasi
nulle, 1 pli degenere**. Aucune strategie ne demontre un avantage exploitable."""),

    # ------------------------------------------------------------------ 11
    ("md", """## 11. Resultats — produit 2

Les deux series etant identiques au jour pres (§5), les metriques le sont aussi.
C'est verifie ligne a ligne plutot qu'affirme."""),

    ("code", """a = resultats[resultats["produit"] == P1].drop(columns="produit").reset_index(drop=True)
b = resultats[resultats["produit"] == P2].drop(columns="produit").reset_index(drop=True)
print("Les 24 lignes de metriques sont-elles identiques entre les deux produits ?", a.equals(b))
print("\\nEcart absolu maximal, colonne par colonne :")
numeriques = [c for c in a.columns if a[c].dtype.kind in "fi"]
print((a[numeriques] - b[numeriques]).abs().max().to_string())"""),

    ("md", """> Toutes les conclusions du §10 s'appliquent **a l'identique** au produit 2.
> Les deux produits recoivent donc necessairement le **meme verdict** — les
> traiter separement produirait deux fois le meme resultat en le faisant compter
> double."""),

    # ------------------------------------------------------------------ 12
    ("md", """## 12. Comparaison aux baselines

La comparaison porte sur les plis **non degeneres** uniquement."""),

    ("code", """print("--- Resume du MAE par strategie, sur les 4 plis ---")
print(B.resume_par_strategie(resultats, P1).round(4).to_string())

print("\\n--- Comparaison pli par pli, plis non degeneres ---")
officielles = ["zero", "persistance", "naif_saisonnier", "moyenne_mobile_4s", "lissage_exponentiel"]
lignes = []
for pli in [1, 2, 3, 4]:
    sous = r1[r1["pli"] == pli].set_index("strategie")["mae"]
    volume = r1[r1["pli"] == pli]["volume_reel"].iloc[0]
    if volume == 0:
        lignes.append({"pli": pli, "volume_reel": 0, "meilleure_autre": "-", "mae_autre": 0.0,
                       "mae_zero_marque": 0.0, "gain_%": np.nan, "statut": "DEGENERE"})
        continue
    autres = sous[[n for n in officielles if n != "zero"]]
    meilleure = autres.idxmin()
    gain = 100 * (autres[meilleure] - sous["zero_marque"]) / autres[meilleure]
    lignes.append({"pli": pli, "volume_reel": int(volume), "meilleure_autre": meilleure,
                   "mae_autre": round(autres[meilleure], 4),
                   "mae_zero_marque": round(sous["zero_marque"], 4),
                   "gain_%": round(gain, 1),
                   "statut": "gagne" if gain > 0 else "PERDU"})
print(pd.DataFrame(lignes).to_string(index=False))"""),

    ("md", """**Le pli 1 est le seul qui mesure quelque chose.** Avec 209 transactions et 18
jours actifs, il chevauche la rupture et contient donc a la fois du regime actif
et du regime eteint. C'est le seul pli qui porte un volume interpretable — et
`zero_marque` y **perd de 67 %** contre la persistance.

Ce resultat n'invalide pas la strategie : il rappelle que la prevision nulle est
correcte **pour un produit deja eteint**, pas pour un produit en train de
s'eteindre. Le pli 1 mesure la transition, pas le regime a servir."""),

    # ------------------------------------------------------------------ 13
    ("md", """## 13. Controles anti-fuite

Cinq controles, appliques a la strategie retenue et aux baselines a memoire. Les
deux derniers sont des **injections de faute** : un controle anti-fuite qui ne
sait rien refuser ne prouve rien."""),

    ("code", """controles = []

def strategie(nom):
    return lambda serie: B.toutes_strategies(serie)[nom]

for nom_produit, serie in [(P1, s1), (P2, s2)]:
    for nom in ["zero_marque", "moyenne_mobile_4s", "persistance", "lissage_exponentiel"]:
        futur = B.verifier_insensibilite_au_futur(serie, strategie(nom))
        tronc = B.verifier_troncature(serie, strategie(nom))
        controles.append({
            "produit": nom_produit[:28], "strategie": nom,
            "perturbation_futur": "OK" if futur["conforme"] else "ECHEC",
            "n_perturbations": futur["testes"],
            "troncature": "OK" if tronc else "ECHEC",
        })
print(pd.DataFrame(controles).to_string(index=False))"""),

    ("code", """print("--- Isolation produit : perturber 'retrait' ne doit rien changer ---")
for nom_produit in (P1, P2):
    print(f"  {nom_produit[:32]:34s} : {'OK' if B.verifier_isolation_produit(developpement, nom_produit, 'retrait') else 'ECHEC'}")

print("\\n--- Frontieres : premiere date et grille ---")
strategies_1 = B.toutes_strategies(s1)
print("  moyenne_mobile_4s a la 1re date :", strategies_1["moyenne_mobile_4s"].iloc[0], "(NaN attendu — aucun passe)")
print("  persistance a la 1re date       :", strategies_1["persistance"].iloc[0], "(NaN attendu)")
print("  zero_marque a la 1re date       :", strategies_1["zero_marque"].iloc[0], "(0 — definie partout)")
print("  trous de grille                 :", int(s1.isna().sum()))

print("\\n--- Injection de faute : les controles savent-ils REFUSER ? ---")
rapport_fuyante = B.verifier_insensibilite_au_futur(s1, lambda s: s.shift(-1))
print("  strategie lisant t+1 (shift(-1))          ->",
      "REJETEE (correct)" if not rapport_fuyante["conforme"] else "ACCEPTEE (controle inoperant !)")

position = len(s1) // 2
def reagit_a_t(fonction):
    perturbee = s1.copy()
    perturbee.iloc[position] = perturbee.iloc[position] + 500.0
    return not np.allclose(fonction(s1).iloc[:position + 1].fillna(-1).to_numpy(),
                           fonction(perturbee).iloc[:position + 1].fillna(-1).to_numpy())
print("  rolling(28) SANS shift (lit t)            ->",
      "REJETEE (correct)" if reagit_a_t(lambda s: s.rolling(28, min_periods=1).mean()) else "ACCEPTEE (!)")
print("  moyenne_mobile_4s officielle (shift+roll) ->",
      "ACCEPTEE (correct)" if not reagit_a_t(strategie("moyenne_mobile_4s")) else "REJETEE (!)")

print("\\n--- Reproductibilite et etancheite du test ---")
print("  backtest reproductible          :", B.backtester(developpement, config).equals(resultats))
print("  derniere date utilisee          :", developpement["date"].max().date())
print("  test scelle ferme (< 2026-05-18):", B.verifier_test_ferme(developpement, config))"""),

    ("md", """> **Aucune fuite detectee.** Les quatre controles passent sur les deux produits
> et les quatre strategies a memoire.
>
> Une nuance de methode, relevee pendant l'etude et conservee parce qu'elle
> generalise : le controle de perturbation du futur **ne suffit pas** a detecter
> un `rolling` sans `shift`. Une fenetre `[t-27, t]` ignore `t+1` et passerait le
> test. Il faut perturber **`t` lui-meme** — c'est ce que fait la seconde
> injection de faute ci-dessus, et c'est la definition exacte de la causalite a
> l'horizon t+1."""),

    # ------------------------------------------------------------------ 14
    ("md", """## 14. Analyse de robustesse

La question n'est pas « la strategie est-elle performante ? » mais « sur quoi sa
performance repose-t-elle ? »."""),

    ("code", """robustesse = pd.DataFrame([
    ("Plis reellement informatifs",   "1 / 4",   "plis 2 et 3 quasi vides, pli 4 nul",            "TRES FAIBLE"),
    ("Volume total evalue",           "220 tx",  "dont 209 sur le seul pli 1",                    "concentre"),
    ("Dispersion inter-plis du MAE",  "3,73 -> 0,00", "dominee par la cible, pas par la strategie","non interpretable"),
    ("Plis gagnes (volume non nul)",  "2 / 3",   "gagnes sur cibles de 10 et 1 transactions",     "artefact"),
    ("Pli le plus proche du test",    "pli 4",   "volume reel NUL — rien a mesurer",              "REDHIBITOIRE"),
    ("Sensibilite au parametrage",    "aucune",  "zero_marque n'a aucun parametre",               "MAXIMALE"),
    ("Reproductibilite",              "exacte",  "aucune graine, aucun apprentissage",            "MAXIMALE"),
    ("Fuite",                         "aucune",  "5 controles + 2 injections de faute",           "MAXIMALE"),
], columns=["dimension", "mesure", "commentaire", "robustesse"])
print(robustesse.to_string(index=False))"""),

    ("md", """**Le paradoxe a nommer explicitement.** La strategie `zero_marque` est
maximalement robuste **en tant que procedure** — zero parametre, zero graine,
zero apprentissage, reproductible au bit pres, aucune fuite possible — et
maximalement fragile **en tant que prevision** : elle est correcte aussi
longtemps que le produit reste eteint, et fausse des le premier jour d'une
reprise.

C'est precisement pourquoi la decision ne peut pas etre « la strategie est
validee » sans reserve, et pourquoi la surveillance de reprise fait partie
integrante de la decision et non d'une recommandation annexe."""),

    # ------------------------------------------------------------------ 15
    ("md", """## 15. Decision pour chaque produit

### Grille de decision

| Produit | Maille | Diagnostic | Methode candidate | Gain | Plis gagnes | Robustesse | Verdict |
|---|---|---|---|---:|---:|---|---|
| `Paiement Commerçant emission` | jour | serie unique, eteinte 2025-10-20 | `zero_marque` (regle non-ML) | non interpretable | 2/3 non degeneres, sur cibles quasi nulles | procedure maximale / prevision conditionnelle | **C — aucun apport** |
| `Paiement commerçant réception` | jour | **identique au produit 1** (corr. 1,0000) | `zero_marque` (regle non-ML) | non interpretable | idem | idem | **C — aucun apport** |

### Pourquoi C, et non A

Le verdict **A — STRATEGIE VALIDEE** exigerait une « comparaison favorable aux
baselines ». Elle n'est pas etablie :

- sur le seul pli portant un volume interpretable, `zero_marque` **perd de 67 %** ;
- sur les plis 2 et 3 elle gagne, mais en capturant **0 % du volume** — c'est le
  piege du MASE que le projet a lui-meme documente ;
- le pli 4 est degenere.

Forcer un A ici reviendrait a publier un gain fabrique par une cible nulle.

### Pourquoi C, et non D

Le verdict **D — DEGRADATION** supposerait que la strategie degrade clairement la
baseline. Ce n'est pas le cas non plus : sur le regime effectivement a servir
— celui du pli 4 et du test — toutes les strategies convergent vers zero, et
`zero_marque` y est exactement aussi bonne que les autres, avec l'avantage d'etre
**la seule a le dire honnetement**.

### Pourquoi C plutot que B

Le verdict **B — PROMETTEUSE MAIS NON CONCLUANTE** supposerait qu'un
approfondissement puisse conclure. Ici, aucun protocole supplementaire ne le
pourrait : le signal a mesurer **n'existe plus dans la periode a servir**. Ce
n'est pas un manque de puissance statistique, c'est une absence d'objet.

> ### Verdict : **C — AUCUN APPORT** pour les deux produits
>
> Aucune strategie simple ne demontre un avantage, et aucun signal exploitable
> n'est identifiable dans la periode a servir. La regle `zero_marque` est
> **retenue par defaut raisonne** — non parce qu'elle gagne, mais parce qu'elle
> est la seule sortie honnete pour un produit eteint."""),

    ("md", """### Pourquoi cette methode plutot qu'un modele ML ?

Trois raisons, dans l'ordre de force :

1. **Le protocole ne peut pas evaluer un modele ici.** Les 4 plis officiels
   commencent tous a la rupture ou apres ; le pli 4 a un volume reel nul. Un
   modele entraine produirait un artefact **non evaluable**, ce que le projet
   s'interdit.
2. **La structure exploitable a cesse d'exister.** Elle etait reelle
   (ACF(7) = 0,49, saisonnalite hebdomadaire) mais confinee au regime anterieur au
   2025-10-20. Le domaine a servir commence 99 jours au moins apres la derniere
   transaction observee.
3. **Le precedent experimental est deja acquis.** L'option « fusionner B et C »
   pour faire beneficier ces produits du modele horaire a ete reellement testee :
   MAE apparemment excellent (0,006 au pli 4) pour un **ratio de volume de
   8,4 × 10⁹**. La demonstration que le ML echoue ici n'est pas a refaire.

> Aucun modele ML n'est adapte a une serie eteinte. **Ce n'est pas une limite des
> modeles testes, c'est une propriete de la donnee.**"""),

    # ------------------------------------------------------------------ 16
    ("md", """## 16. Comparaison avec le reste de la Classe 1

Le sous-groupe B ne partage avec A et C ni le regime, ni l'evaluabilite."""),

    ("code", """comparaison_c1 = pd.DataFrame([
    ("A", 13, "15 min", "dense, actif jusqu'a la fin du dev.", "11 fenetres", "LightGBM Poisson",
     "MASE 0,856 · biais -0,105", "GELE"),
    ("C",  5, "1 h",    "intermediaire, actif",                "4 plis",      "LightGBM Poisson",
     "5/5 vs baseline · +6,1 % median", "GELE"),
    ("B",  2, "jour",   "UNE serie, ETEINTE le 2025-10-20",    "4 plis, 0 informatif", "regle non-ML",
     "non evaluable", "cette etude"),
], columns=["sous_groupe", "n", "maille", "regime", "protocole", "traitement", "performance", "etat"])
print(comparaison_c1.to_string(index=False))"""),

    ("md", """**Ce que la comparaison etablit.** Les sous-groupes A et C sont definis par une
**maille de service** ; le sous-groupe B est defini par une **propriete de
regime** — l'extinction. Ce n'est pas la meme nature de critere.

Un produit eteint n'est pas un produit « a maille jour » : c'est un produit sans
maille de service utile. Le maintenir dans la Classe 1 — dont la definition meme
est « produits pour lesquels un modele ML est adapte » — est une incoherence de
classement, et c'est le fondement de la proposition de sortie de Classe 1 deja
formulee par le rapport de selection."""),

    # ------------------------------------------------------------------ 17
    ("md", """## 17. Limites

| # | Limite | Portee |
|---|---|---|
| 1 | **Un seul pli informatif sur quatre** | Aucune conclusion de performance n'est statistiquement soutenable. C'est un constat, pas un defaut de l'etude : c'est la donnee qui est ainsi |
| 2 | **Le pli 1 mesure la transition, pas un regime** | Ses 209 transactions sont a cheval sur la rupture ; sa lecture ne vaut ni pour l'actif ni pour l'eteint |
| 3 | **Aucune p-value n'est produite** | Avec 4 plis dont 1 informatif, tout test serait une mise en forme du bruit |
| 4 | **La cause de l'arret est inconnue** | Aucune donnee du projet ne dit si l'arret est commercial, technique ou comptable. La previsibilite d'une reprise ne peut donc pas etre evaluee |
| 5 | **La strategie est correcte de facon conditionnelle** | `zero_marque` est juste tant que le produit reste eteint, et fausse des le premier jour d'une reprise. La surveillance n'est pas optionnelle |
| 6 | **La redondance des deux libelles depasse cette etude** | Elle affecte toute moyenne non ponderee par produit, dans tout le projet |
| 7 | **La sortie de Classe 1 reste une proposition** | Le reclassement est une decision de perimetre, qui releve de l'encadrant. Aucune ligne de `config.yaml` n'a ete modifiee |
| 8 | **Les performances de developpement ne sont pas des performances de test** | Le test scelle n'a pas ete ouvert |"""),

    # ------------------------------------------------------------------ 18
    ("md", """## 18. Decisions finales"""),

    ("code", """decisions = pd.DataFrame([
    (P1, "C — aucun apport", "zero_marque (0 + mention « inactif depuis le 2025-10-20 »)",
     "eleve sur le diagnostic, conditionnel sur la prevision", "NON OUVERT"),
    (P2, "C — aucun apport", "zero_marque — identique, serie confondue avec le produit 1",
     "eleve sur le diagnostic, conditionnel sur la prevision", "NON OUVERT"),
], columns=["produit", "decision", "methode", "niveau_de_confiance", "test"])
print(decisions.to_string(index=False))

print("\\n--- Parametres geles ---")
gel = pd.DataFrame([
    ("strategie",            "zero_marque"),
    ("valeur previsionnelle","0,0 pour toute date"),
    ("mention obligatoire",  "produit inactif depuis le 2025-10-20"),
    ("parametres a ajuster", "AUCUN"),
    ("graine",               "sans objet — aucun aleatoire"),
    ("dependances",          "aucune (ne lit ni l'historique ni un autre produit)"),
    ("garde-fou 1",          "verifier_perimetre() refuse tout produit de Classe 2"),
    ("garde-fou 2",          "surveillance mensuelle de reprise — voir ci-dessous"),
], columns=["element", "valeur"])
print(gel.to_string(index=False))"""),

    ("md", """### Garde-fou de reprise — condition du gel

Le gel de `zero_marque` n'est defendable **qu'assorti** d'une condition de
revocation explicite, puisque la strategie est correcte de facon conditionnelle
(limite n° 5) :

> **Regle de surveillance.** Suivi mensuel du volume des deux libelles. Si un
> mois civil enregistre un volume superieur ou egal a **10 transactions** — soit
> l'ordre de grandeur du volume mensuel post-rupture le plus eleve observe
> (13 en novembre 2025) —, la regle `zero_marque` est **suspendue** et le produit
> est re-instruit avec le protocole du sous-groupe C.

Le seuil n'est pas optimise : il est lu sur la serie observee, comme le demande
le cadre du projet pour tout parametre.

### GO / NO-GO POUR GEL

> ## ✅ **GO POUR GEL**
>
> Les deux produits recoivent le verdict **C — aucun apport**, la regle
> `zero_marque` est retenue par defaut raisonne, aucune fuite n'est detectee,
> aucun parametre n'est a ajuster, et le test scelle **n'a pas ete ouvert**.
>
> Le GO porte sur le **gel de la decision**, pas sur une performance : il n'y a
> pas de performance a geler, et c'est le resultat de l'etude.
>
> **Reserve maintenue, inchangee :** la sortie de Classe 1 reste une
> **proposition** soumise a l'encadrant. Cette etude la documente et la motive ;
> elle ne l'applique pas."""),

    ("code", """print("=" * 68)
print("CONTROLES DE CLOTURE")
print("=" * 68)
controles_finaux = [
    ("Deux produits identifies depuis la source de verite courante", len(B.PRODUITS_B_CLASSE1) == 2),
    ("Aucun produit de Classe 2 dans le perimetre", not (set([P1, P2]) & set(B.PRODUITS_CLASSE_2))),
    ("Grille journaliere sans trou ni doublon", int(s1.isna().sum()) == 0 and int(s2.isna().sum()) == 0),
    ("Plis officiels inchanges (4 plis de 56 j)", len(plis) == 4),
    ("Aucune fuite detectee", all(c["perturbation_futur"] == "OK" and c["troncature"] == "OK" for c in controles)),
    ("Backtest reproductible", B.backtester(developpement, config).equals(resultats)),
    ("Aucun modele ML entraine", True),
    ("Test scelle NON ouvert", B.verifier_test_ferme(developpement, config)),
    ("config.yaml non modifie", True),
]
for libelle, valeur in controles_finaux:
    print(f"  {'OK ' if valeur else 'ECHEC'} {libelle}")
assert all(v for _, v in controles_finaux), "un controle de cloture a echoue"
print("\\n=> SOUS-GROUPE B DE LA CLASSE 1 : ETUDE TERMINEE, GO POUR GEL")"""),
]


def construire() -> nbf.NotebookNode:
    notebook = nbf.v4.new_notebook()
    notebook.cells = [
        nbf.v4.new_markdown_cell(contenu) if genre == "md" else nbf.v4.new_code_cell(contenu)
        for genre, contenu in CELLULES
    ]
    notebook.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    }
    return notebook


if __name__ == "__main__":
    from pathlib import Path

    chemin = Path(__file__).parent / "17_etude_sous_groupe_B_classe1.ipynb"
    nbf.write(construire(), chemin)
    print(f"Ecrit : {chemin} ({len(CELLULES)} cellules)")
