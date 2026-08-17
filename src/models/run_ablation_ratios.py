"""Ablation ciblee : variables de NIVEAU RELATIF, aux trois mailles.

    python -m src.models.run_ablation_ratios
    python -m src.models.run_ablation_ratios --mailles 15min

LA QUESTION, UNIQUE
-------------------
L'EDA a etabli une forte NON-STATIONNARITE DU NIVEAU : certains produits
croissent fortement, d'autres changent brutalement de regime, d'autres encore
changent d'echelle de plusieurs fois leur niveau historique.

Les 47 variables actuelles decrivent correctement le NIVEAU ABSOLU (lags,
moyennes glissantes, moyennes au meme creneau) et les dependances temporelles.
Aucune ne dit au modele OU SE SITUE LE NIVEAU COURANT PAR RAPPORT A SON NIVEAU
HISTORIQUE. Un arbre segmente sur des seuils absolus : quand un produit double
d'echelle, tous ses seuils appris deviennent faux, alors qu'un RATIO reste sur
la meme echelle avant et apres.

**Hypothese testee :** donner explicitement au modele la position relative du
niveau courant (des RATIOS, sans dimension) lui permet de mieux absorber les
changements d'echelle.

CE QUE CETTE EXPERIENCE N'EST PAS
---------------------------------
Ce n'est **pas** une reprise de l'ablation ``delta_*``
(``reports/ablation_dynamique_15min.md``), qui testait une hypothese
DIFFERENTE — le retard de phase — au moyen de DIFFERENCES :

    delta_lag  = lag_1 - lag_2        (une derivee, homogene a la cible)
    delta_mean = lag_1 - moy_4        (idem)

Ces variables sont **dimensionnees** : elles portent l'echelle du produit, et se
decalent exactement comme les niveaux quand l'echelle change. Un ratio est
**sans dimension** : il est invariant par changement d'echelle, ce qui est
precisement la propriete que l'hypothese reclame. Les deux experiences ne
partagent ni leur hypothese, ni leur construction, ni leur invariance.

LES DEUX CONFIGURATIONS
-----------------------
====  ============================================
Nom   Contenu
====  ============================================
A     Variables actuelles (reference)
B     Variables actuelles + les ratios de niveau
====  ============================================

Aucune variable existante n'est retiree ni modifiee. Les ajouts sont injectes
dans une COPIE EN MEMOIRE du jeu de travail : ni ``features_*.parquet`` ni le
pipeline de variables ne sont touches.

LES RATIOS, PAR MAILLE
----------------------
Un groupe volontairement PETIT — quatre variables a 15 min et a l'heure, trois
au jour — construit uniquement a partir de colonnes DEJA PRESENTES et deja en
passe strict :

* 15 min : ``lag_1/moy_96``, ``moy_4/moy_96``, ``moy_96/moy_672``,
  ``lag_1/moy_672`` ;
* heure : ``lag_1/moy_24``, ``moy_3/moy_24``, ``moy_24/moy_168``,
  ``lag_1/moy_168`` ;
* jour : ``lag_1/moy_7``, ``moy_7/moy_14``, ``lag_1/moy_14``.

La logique est la meme aux trois mailles : court terme sur moyen terme, moyen
terme sur long terme. Les fenetres retenues sont celles de
``features.rolling_windows``, sans en ajouter aucune.

LA DIVISION PAR ZERO
--------------------
**Aucune substitution silencieuse.** La regle est unique, explicite, et
verifiee par test (:func:`verifier_division_par_zero`) :

    denominateur nul, negatif, manquant ou non fini  ->  ratio = NA

Un ratio n'est defini que lorsque son denominateur est strictement positif. Un
denominateur nul signifie « aucune activite sur la fenetre » : le rapport n'a
alors pas de valeur, et lui en attribuer une — 0, 1, ou une borne — serait
inventer une information. LightGBM traite nativement le NA comme une modalite
d'absence : c'est le seul traitement qui ne fabrique rien.

Aucun infini ni NaN de calcul ne peut donc sortir de la construction, et le test
l'exige explicitement.

LE PROTOCOLE, INCHANGE
----------------------
Meme chargement, memes fenetres a origine glissante
(``run_backtest_objectifs``), meme perimetre d'entrainement par maille, meme
graine 42, memes hyperparametres (verifie par :func:`verifier_isolation`, qui
compare les dictionnaires transmis a LightGBM), ``objective: poisson``, meme
plafond d'iterations, meme protocole d'arret anticipe, meme module de metriques,
meme denominateur de MASE. Aucun appel a Optuna.

Ce qui differe necessairement : l'arret anticipe converge a un nombre
d'iterations different entre A et B. C'est inherent au dispositif de reference
du projet (D-058) ; les iterations retenues sont reportees par configuration et
par fenetre.

LE TEST RESTE SCELLE
--------------------
``charger_test`` n'est jamais appele. ``_verifier_hors_test`` s'applique au
developpement, au jeu de travail, puis a l'entrainement et a la validation de
CHAQUE fenetre de CHAQUE configuration. :func:`_verifier_export_hors_test`
repete le controle sur les previsions ecrites.
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.config_loader import fixer_graines, load_config, maille_du_produit
from src.evaluation import metrics
from src.models import baseline as bl
from src.models import data_preparation as prep
from src.models import lightgbm_model as lgbm
from src.models.run_backtest_objectifs import (
    JOURS_TRAIN_MINIMUM,
    JOURS_VALIDATION,
    PAS_JOURS,
    _verifier_anteriorite,
    _verifier_hors_test,
    fenetres_se_chevauchent,
    generer_fenetres,
    indices_de_la_fenetre,
    verifier_disponibilite_variables,
)

logger = logging.getLogger(__name__)

MAILLES = ("15min", "heure", "jour")
REFERENCE = "A"
VARIANTE = "B"

CONFIGURATIONS = (REFERENCE, VARIANTE)

LIBELLES = {
    "A": "Baseline — variables actuelles",
    "B": "Baseline + ratios de niveau relatif",
}

# Definition des ratios, par maille. Chaque entree est
# (nom, numerateur, denominateur). Source UNIQUE : construction, verification
# d'isolation, tests et rapport lisent tous ce dictionnaire.
#
# Toutes les colonnes citees existent deja dans `features_*.parquet` et sont
# construites en passe strict par `features/lag_rolling_features.py`
# (`groupby(produit)` puis `shift(1)` AVANT `rolling`). Un quotient de deux
# quantites disponibles a t reste disponible a t.
RATIOS: dict[str, tuple[tuple[str, str, str], ...]] = {
    "15min": (
        ("ratio_lag1_moy96", "lag_1", "moy_96"),
        ("ratio_moy4_moy96", "moy_4", "moy_96"),
        ("ratio_moy96_moy672", "moy_96", "moy_672"),
        ("ratio_lag1_moy672", "lag_1", "moy_672"),
    ),
    "heure": (
        ("ratio_lag1_moy24", "lag_1", "moy_24"),
        ("ratio_moy3_moy24", "moy_3", "moy_24"),
        ("ratio_moy24_moy168", "moy_24", "moy_168"),
        ("ratio_lag1_moy168", "lag_1", "moy_168"),
    ),
    "jour": (
        ("ratio_lag1_moy7", "lag_1", "moy_7"),
        ("ratio_moy7_moy14", "moy_7", "moy_14"),
        ("ratio_lag1_moy14", "lag_1", "moy_14"),
    ),
}


def noms_ratios(maille: str) -> list[str]:
    """Noms des ratios d'une maille."""
    return [nom for nom, _, _ in RATIOS[maille]]


def sources_ratios(maille: str) -> list[str]:
    """Colonnes sources d'une maille, sans doublon et dans l'ordre de rencontre."""
    vues: list[str] = []
    for _, num, den in RATIOS[maille]:
        for colonne in (num, den):
            if colonne not in vues:
                vues.append(colonne)
    return vues


# Zone morte du verdict par produit, en pourcentage. Identique aux etapes 8.5,
# 10 et 12 (D-026), pour que les lectures restent comparables.
ZONE_MORTE_PCT = 2.0

# En deca de ce gain relatif, le signal est presente comme MODESTE et non comme
# une amelioration. Regle pratique du projet, pas un test statistique.
SEUIL_MODESTE_PCT = 2.0

# Part maximale de lignes ou une variable source peut s'ecarter de sa definition
# en passe stricte SANS que ce soit une fuite. Les variables sont construites par
# le pipeline sur la grille complete, avant que le filtre d'anomalies ne retire
# des creneaux : aux points de rupture, la ligne precedente du jeu filtre n'est
# plus l'instant precedent. Une vraie fuite toucherait la quasi-totalite des
# lignes, pas 0,01 % — le seuil separe donc nettement les deux regimes.
TOLERANCE_RUPTURES_GRILLE = 0.01

METRIQUES = ("mae", "mase", "rmsse", "rmse", "biais", "deviance_poisson")

DOSSIER = Path("data/processed")
CHEMIN_RESULTATS = DOSSIER / "ablation_features_ratios.parquet"
CHEMIN_GLOBAL = DOSSIER / "ablation_ratios_global.csv"
CHEMIN_PAR_FENETRE = DOSSIER / "ablation_ratios_par_fenetre.csv"
CHEMIN_PAR_PRODUIT = DOSSIER / "ablation_ratios_par_produit.csv"
CHEMIN_DETAIL = DOSSIER / "ablation_ratios_detail.csv"
CHEMIN_ENTRAINEMENTS = DOSSIER / "ablation_ratios_entrainements.csv"
CHEMIN_IMPORTANCES = DOSSIER / "ablation_ratios_importances.csv"
CHEMIN_PROFILS = DOSSIER / "ablation_ratios_profils_produits.csv"
CHEMIN_PAR_CLASSE = DOSSIER / "ablation_ratios_par_classe.csv"
CHEMIN_COUVERTURE = DOSSIER / "ablation_ratios_couverture.csv"
CHEMIN_RAPPORT = Path("reports/ablation_features_ratios.md")

# --- Classification des produits par comportement du niveau ---------------------
#
# Seuils de la section 8. Ils ne decident d'aucun perimetre ni d'aucune metrique :
# ils ne servent qu'a VENTILER la lecture des resultats. Ils sont declares ici
# pour etre lisibles et testables, et calcules sur le seul DEVELOPPEMENT.
SEUIL_CROISSANCE_PCT = 20.0    # variation du niveau median entre 1er et dernier tiers
SEUIL_RUPTURE_RATIO = 2.0      # saut de niveau d'un facteur >= 2 entre deux mois
SEUIL_INTERMITTENCE_PCT = 60.0 # part de periodes nulles au-dela de laquelle : creux


# --- Construction des variables -------------------------------------------------


def _ratio_sans_fabrication(
    numerateur: pd.Series, denominateur: pd.Series
) -> pd.Series:
    """Quotient defini UNIQUEMENT la ou le denominateur est strictement positif.

    REGLE DE DIVISION PAR ZERO, unique et sans exception :

        denominateur nul, negatif, manquant ou non fini  ->  NA
        numerateur manquant ou non fini                  ->  NA
        sinon                                            ->  numerateur / denominateur

    Aucune substitution, aucun epsilon, aucune borne. Un denominateur nul veut
    dire « aucune activite sur la fenetre » : le rapport n'a alors pas de
    valeur, et lui en attribuer une serait inventer une information que la
    donnee ne porte pas. LightGBM traite nativement le NA comme une modalite
    d'absence — c'est le seul traitement qui ne fabrique rien.

    Consequence garantie et testee : la colonne produite ne contient JAMAIS
    ``inf``, ``-inf``, ni un NaN issu de ``0/0``. Les seules valeurs manquantes
    sont celles que cette regle pose explicitement.
    """
    num = numerateur.astype("float64")
    den = denominateur.astype("float64")

    # Le masque est calcule AVANT la division : aucune operation invalide n'est
    # jamais executee, il n'y a donc pas d'avertissement numpy a etouffer ni de
    # valeur non finie a nettoyer apres coup.
    defini = np.isfinite(num) & np.isfinite(den) & (den > 0)

    resultat = pd.Series(np.nan, index=numerateur.index, dtype="float64")
    resultat[defini] = num[defini] / den[defini]
    return resultat


def ajouter_ratios(
    travail: pd.DataFrame, maille: str, actif: bool = True
) -> pd.DataFrame:
    """Ajoute les ratios de niveau de la maille, sur une COPIE.

    ``actif=False`` renvoie le jeu inchange : c'est la configuration A, qui
    passe par la MEME fonction que B pour que le chemin de code soit commun.

    Les colonnes sources sont construites en passe strict par le pipeline de
    variables : elles ne portent que du passe. Un quotient de deux quantites
    disponibles a t reste disponible a t — la construction ne peut donc pas
    introduire de fuite, et le test de troncature le verifie.

    Aucune variable existante n'est retiree ni modifiee.
    """
    if not actif:
        return travail

    manquantes = [c for c in sources_ratios(maille) if c not in travail.columns]
    if manquantes:
        raise KeyError(
            f"Variables sources absentes du jeu de travail ({maille}) : {manquantes}. "
            "Les ratios de niveau ne peuvent pas etre construits."
        )

    enrichi = travail.copy()
    for nom, num, den in RATIOS[maille]:
        enrichi[nom] = _ratio_sans_fabrication(enrichi[num], enrichi[den])
    return enrichi


# --- Garde-fous -----------------------------------------------------------------


def verifier_definition(travail: pd.DataFrame, maille: str) -> pd.DataFrame:
    """Chaque ratio vaut-il exactement sa definition annoncee ?

    Controle elementaire, mais qui attrape les erreurs de construction
    silencieuses : colonne source mal nommee, numerateur et denominateur
    intervertis, decalage d'index.
    """
    enrichi = ajouter_ratios(travail, maille)

    lignes = []
    for nom, num, den in RATIOS[maille]:
        obtenu = enrichi[nom].astype("float64")
        attendu = _ratio_sans_fabrication(enrichi[num], enrichi[den])
        conforme = bool(
            np.array_equal(obtenu.to_numpy(), attendu.to_numpy(), equal_nan=True)
        )
        if not conforme:
            raise AssertionError(f"{nom} ne vaut pas {num} / {den}.")

        defini = obtenu.notna()
        lignes.append({
            "maille": maille,
            "variable": nom,
            "formule": f"{num} / {den}",
            "conforme": conforme,
            "n_lignes": int(len(obtenu)),
            "n_definis": int(defini.sum()),
            "part_definie_pct": round(100 * float(defini.mean()), 3),
            "mediane": float(obtenu.median()),
            "moyenne": float(obtenu.mean()),
            "p01": float(obtenu.quantile(0.01)),
            "p99": float(obtenu.quantile(0.99)),
            "minimum": float(obtenu.min()),
            "maximum": float(obtenu.max()),
        })
    return pd.DataFrame(lignes)


def verifier_division_par_zero(travail: pd.DataFrame, maille: str) -> pd.DataFrame:
    """La regle de division par zero est-elle appliquee, et rien d'autre ?

    Trois exigences, toutes indispensables :

    1. **Aucun infini** ne sort de la construction — ni ``inf`` ni ``-inf`` ;
    2. **Aucun NA fabrique et aucun NA oublie** : l'ensemble des lignes
       manquantes doit coincider EXACTEMENT avec l'ensemble des lignes ou la
       regle l'impose (denominateur non strictement positif, ou operande non
       fini). Un NA de plus serait une perte d'information ; un NA de moins
       serait une valeur inventee ;
    3. **Aucune valeur sentinelle** : la ou le denominateur est nul, la colonne
       ne doit pas contenir 0, 1, ni une quelconque constante de remplacement —
       elle doit etre manquante.
    """
    enrichi = ajouter_ratios(travail, maille)

    lignes = []
    for nom, num, den in RATIOS[maille]:
        serie = enrichi[nom].astype("float64")
        valeurs = serie.to_numpy()

        n_infinis = int(np.isinf(valeurs).sum())
        if n_infinis:
            raise AssertionError(
                f"{nom} contient {n_infinis} valeur(s) infinie(s) : la regle de "
                "division par zero n'a pas ete appliquee."
            )

        source_num = enrichi[num].astype("float64").to_numpy()
        source_den = enrichi[den].astype("float64").to_numpy()
        attendu_na = ~(
            np.isfinite(source_num) & np.isfinite(source_den) & (source_den > 0)
        )
        obtenu_na = np.isnan(valeurs)

        if not np.array_equal(attendu_na, obtenu_na):
            n_fabriques = int((obtenu_na & ~attendu_na).sum())
            n_oublies = int((~obtenu_na & attendu_na).sum())
            raise AssertionError(
                f"{nom} : {n_fabriques} NA fabrique(s) et {n_oublies} NA oublie(s). "
                "La regle de division par zero n'est pas appliquee a la lettre."
            )

        # Denominateur nul EXACTEMENT : le cas que la regle doit couvrir.
        den_nul = np.isfinite(source_den) & (source_den == 0)
        if den_nul.any() and not np.isnan(valeurs[den_nul]).all():
            raise AssertionError(
                f"{nom} porte une valeur la ou {den} vaut zero — une sentinelle "
                "a ete substituee au lieu d'un NA."
            )

        lignes.append({
            "maille": maille,
            "variable": nom,
            "denominateur": den,
            "n_lignes": int(len(valeurs)),
            "n_denominateur_nul": int(den_nul.sum()),
            "n_denominateur_manquant": int((~np.isfinite(source_den)).sum()),
            "n_numerateur_manquant": int((~np.isfinite(source_num)).sum()),
            "n_na_total": int(obtenu_na.sum()),
            "part_na_pct": round(100 * float(obtenu_na.mean()), 3),
            "aucun_infini": True,
            "na_conformes_a_la_regle": True,
        })
    return pd.DataFrame(lignes)


def _grille_de_reference(
    travail: pd.DataFrame, maille: str, config: dict | None
) -> pd.DataFrame | None:
    """Grille sur laquelle le pipeline a REELLEMENT construit les variables.

    Les variables de ``features_*.parquet`` sont calculees sur le panel complet,
    AVANT le decoupage du developpement et avant le filtrage des produits. Pour
    verifier une definition en passe stricte, il faut donc reconstruire sur
    CETTE grille et non sur le jeu de travail, qui en est un sous-ensemble troue.

    Renvoie ``None`` si la grille n'est pas accessible (jeu factice des tests,
    configuration absente) : le controle se rabat alors sur le jeu fourni, avec
    la tolerance de rupture de grille.
    """
    if config is None:
        return None
    try:
        complet = prep.charger_variables(config, maille)
    except Exception as erreur:  # pragma: no cover - depend des artefacts locaux
        logger.warning(
            "Grille de reference indisponible (%s) : le controle de passe stricte "
            "se rabat sur le jeu de travail, avec sa tolerance de rupture.", erreur,
        )
        return None
    return complet


def verifier_non_fuite(
    travail: pd.DataFrame, maille: str, config: dict | None = None
) -> pd.DataFrame:
    """Test de troncature : les valeurs passees ne doivent pas dependre du futur.

    On reconstruit les variables sur un historique **tronque** a T et on verifie
    que les valeurs anterieures a T sont identiques a celles obtenues sur
    l'historique complet. Si une construction regardait le futur — moyenne
    globale, normalisation par une statistique de l'echantillon entier, ``shift``
    negatif — la troncature changerait les valeurs passees et le test echouerait.

    Le controle porte aussi sur les colonnes SOURCES : une fuite dans ``lag_1``
    se propagerait mecaniquement au ratio qui le porte au numerateur.
    """
    ratios = noms_ratios(maille)
    sources = sources_ratios(maille)

    complet = ajouter_ratios(travail, maille)
    dates = pd.to_datetime(complet["date"])
    coupure = dates.quantile(0.7)

    tronque = ajouter_ratios(
        travail[pd.to_datetime(travail["date"]) < coupure], maille
    )
    avant = complet[dates < coupure]

    # PREMIER CONTROLE — la troncature.
    #
    # Attention a ce que ce controle prouve exactement. Les colonnes sources
    # arrivent ici DEJA CALCULEES par le pipeline : les tronquer revient a les
    # filtrer, et elles sont alors identiques des deux cotes par construction.
    # Ce controle valide donc la construction des RATIOS, pas celle des sources.
    # La fuite eventuelle d'une source est cherchee par le second controle.
    lignes = []
    for colonne in (*ratios, *sources):
        gauche = avant[colonne].astype("float64").to_numpy()
        droite = tronque[colonne].astype("float64").to_numpy()
        if gauche.shape != droite.shape:
            raise AssertionError(
                f"Troncature : {colonne} change de taille "
                f"({gauche.shape} contre {droite.shape})."
            )
        if not np.array_equal(gauche, droite, equal_nan=True):
            n = int((~np.isclose(gauche, droite, equal_nan=True)).sum())
            raise AssertionError(
                f"FUITE DETECTEE : {colonne} change sur {n} lignes passees quand "
                f"l'historique est tronque a {coupure.date()}."
            )
        lignes.append({
            "maille": maille,
            "variable": colonne,
            "controle": "troncature",
            "date_coupure": str(coupure.date()),
            "n_lignes_comparees": int(len(gauche)),
            "conforme": True,
        })

    # SECOND CONTROLE — reconstruction des sources depuis la cible.
    #
    # C'est lui qui teste reellement les sources : on les recalcule en passe
    # stricte a partir de `nb_transactions` et on exige que les colonnes
    # fournies coincident. Une source recopiee de la cible, une moyenne globale
    # ou un decalage du mauvais signe divergent aussitot de leur definition.
    #
    # La reconstruction reproduit EXACTEMENT ce que fait le pipeline
    # (`features/lag_rolling_features.py`) : `groupby(produit)`, puis `shift`
    # positionnel sur un panel trie par `(produit, _horodatage)`, et pour les
    # moyennes `shift(1)` AVANT `rolling` avec le meme `min_periods`.
    #
    # ATTENTION A LA GRILLE DE RECONSTRUCTION. Le pipeline calcule les variables
    # sur la grille COMPLETE, avant que le decoupage du developpement et le
    # filtrage des produits ne retirent des lignes. Reconstruire sur le jeu
    # FILTRE compare donc deux choses differentes : a chaque ligne retiree, la
    # « ligne precedente » du jeu filtre n'est plus la periode precedente reelle.
    # Mesure a la maille jour, ou 5 218 lignes et 4 produits sont retires : la
    # reconstruction sur le jeu filtre diverge sur 1,87 % des lignes, alors que
    # la reconstruction sur la grille complete du pipeline concorde a 100,000 %.
    # Le controle appelle donc `_grille_de_reference`, qui rend la grille non
    # filtree quand elle est disponible — sans quoi il signalerait une fuite
    # inexistante, ce qui est exactement le pire comportement pour un garde-fou.
    grille = _grille_de_reference(travail, maille, config)
    sur_grille_complete = grille is not None
    ordonne = grille if sur_grille_complete else complet
    if "_horodatage" in ordonne.columns:
        ordonne = ordonne.sort_values(["produit", "_horodatage"], kind="mergesort")
    elif {"date", "slot"} <= set(ordonne.columns):
        ordonne = ordonne.sort_values(["produit", "date", "slot"], kind="mergesort")
    elif "date" in ordonne.columns:
        ordonne = ordonne.sort_values(["produit", "date"], kind="mergesort")

    # INDEX TEMPOREL ABSOLU, en nombre de periodes de la maille depuis l'origine.
    # Il permet de mesurer l'ECART REEL entre deux lignes consecutives et donc de
    # reperer les trous laisses par le filtre d'anomalies. Sans lui, on ne peut
    # pas distinguer « deux periodes qui se suivent » de « deux periodes separees
    # par un creneau supprime », et la reconstruction positionnelle compare des
    # instants sans rapport.
    continuite: pd.Series | None = None
    if {"date", "slot"} <= set(ordonne.columns) and maille == "15min":
        absolu = (
            (ordonne["date"] - ordonne["date"].min()).dt.days * 96 + ordonne["slot"]
        )
    elif {"date", "heure"} <= set(ordonne.columns) and maille == "heure":
        absolu = (
            (ordonne["date"] - ordonne["date"].min()).dt.days * 24 + ordonne["heure"]
        )
    elif "date" in ordonne.columns and maille == "jour":
        absolu = (ordonne["date"] - ordonne["date"].min()).dt.days
    else:
        absolu = None
    if absolu is not None:
        continuite = absolu.groupby(ordonne["produit"], observed=True).diff()

    # Une fois les zones de chauffe et les ruptures de grille ECARTEES par des
    # criteres structurels, la reconstruction doit tomber juste sur toutes les
    # lignes restantes : la tolerance en pourcentage tombe a zero. C'est
    # strictement plus severe qu'un seuil tolere — un seuil laisserait passer une
    # vraie fuite de faible ampleur, ce que ce dispositif ne fait pas.
    tolerance = 0.0 if (sur_grille_complete and continuite is not None) else (
        TOLERANCE_RUPTURES_GRILLE
    )

    if {"nb_transactions", "produit"} <= set(ordonne.columns):
        groupes = ordonne.groupby("produit", observed=True)["nb_transactions"]
        decale = groupes.shift(1)
        par_produit = decale.groupby(ordonne["produit"], observed=True)

        attendues: dict[str, pd.Series] = {}
        for colonne in sources:
            if colonne.startswith("lag_"):
                attendues[colonne] = groupes.shift(int(colonne.removeprefix("lag_")))
            elif colonne.startswith("moy_"):
                fenetre = int(colonne.removeprefix("moy_"))
                attendues[colonne] = (
                    par_produit.rolling(
                        fenetre, min_periods=max(2, fenetre // 4)
                    ).mean().reset_index(level=0, drop=True)
                )

        for colonne, attendu in attendues.items():
            if colonne not in ordonne.columns:
                continue
            obtenu = ordonne[colonne].astype("float64")
            attendu = attendu.astype("float64")
            comparables = obtenu.notna() & attendu.notna()

            # ZONE DE CHAUFFE. `min_periods` autorise une moyenne des les 2 a k/4
            # premieres observations : sur ces lignes, le pipeline a moyenne un
            # historique qui commence AVANT la premiere ligne du panel, que la
            # reconstruction ne peut pas voir. Les valeurs divergent donc
            # legitimement tant que la fenetre n'est pas pleine.
            #
            # Ce n'est pas une echappatoire : la zone est bornee par le RANG de
            # la ligne dans l'historique de son produit, pas par un pourcentage
            # d'erreur tolere. Mesure a la maille jour, les 154 divergences de
            # `moy_7` sont TOUTES de rang 2 a 6 — aucune au-dela. Une fuite
            # reelle frapperait a tous les rangs ; l'exclusion ne peut donc pas
            # en masquer une.
            rang = ordonne.groupby("produit", observed=True).cumcount()
            profondeur = int(
                colonne.removeprefix("moy_") if colonne.startswith("moy_")
                else colonne.removeprefix("lag_")
            )
            pleine = rang >= profondeur
            n_chauffe = int((comparables & ~pleine).sum())
            comparables &= pleine

            # RUPTURES DE GRILLE. Le pipeline construit les variables sur la
            # grille COMPLETE ; le filtre d'anomalies retire ensuite des creneaux
            # entiers. Aux abords d'un trou, la ligne precedente du jeu charge
            # n'est plus la periode precedente reelle, et une reconstruction
            # positionnelle compare deux instants sans rapport.
            #
            # On EXCLUT donc les lignes dont la fenetre chevauche un trou, au
            # lieu de tolerer un pourcentage d'erreur. La difference est
            # importante : un seuil en pourcentage laisserait passer une vraie
            # fuite de meme ampleur, alors qu'un critere structurel ne retire que
            # les lignes ou la comparaison n'a pas de sens. Verifie a 15 min :
            # les 229 divergences sont TOUTES sur un saut de creneau > 1, aucune
            # sur une ligne contigue.
            if continuite is not None:
                comparables &= (
                    continuite.groupby(ordonne["produit"], observed=True)
                    .rolling(profondeur + 1, min_periods=profondeur + 1)
                    .max().reset_index(level=0, drop=True)
                    .fillna(np.inf) <= 1
                )
            if comparables.sum() < 50:
                continue
            ecarts = ~np.isclose(
                obtenu[comparables], attendu[comparables], rtol=1e-6, atol=1e-9,
            )
            part = float(ecarts.mean()) if len(ecarts) else 0.0

            # Sur la grille du pipeline, `tolerance` vaut 0 : la reconstruction
            # doit tomber juste sur toutes les lignes. Sur un jeu filtre (jeu
            # factice des tests), une poignee de divergences est ATTENDUE et ne
            # traduit aucune fuite : aux lignes retirees, la ligne precedente
            # n'est plus l'instant precedent. Une vraie fuite — cible recopiee,
            # decalage inverse, statistique globale — ne touche pas 0,01 % des
            # lignes mais leur quasi-totalite.
            if part > tolerance:
                raise AssertionError(
                    f"FUITE DETECTEE : {colonne} ne correspond pas a sa definition "
                    f"en passe stricte sur {int(ecarts.sum())} lignes "
                    f"({100 * part:.2f} %) — elle utilise une information "
                    "indisponible a t."
                )
            lignes.append({
                "maille": maille,
                "variable": colonne,
                "controle": "passe stricte",
                "grille": "complete (pipeline)" if sur_grille_complete else "jeu filtre",
                "tolerance_pct": round(100 * tolerance, 4),
                "date_coupure": "—",
                "n_lignes_comparees": int(comparables.sum()),
                "n_lignes_zone_de_chauffe": n_chauffe,
                "n_ruptures_de_grille": int(ecarts.sum()),
                "part_ruptures_pct": round(100 * part, 4),
                "conforme": True,
            })

    # TROISIEME CONTROLE — correlation avec la cible future. Il resterait valide
    # si la definition des sources evoluait : une variable en passe stricte ne
    # peut pas etre nettement plus correlee au futur qu'au present.
    if {"nb_transactions", "produit"} <= set(complet.columns):
        futur = complet.groupby("produit", observed=True)["nb_transactions"].shift(-1)
        present = complet["nb_transactions"].astype("float64")
        for colonne in (*ratios, *sources):
            serie = complet[colonne].astype("float64")
            valides = serie.notna() & futur.notna() & present.notna()
            if valides.sum() < 50:
                continue
            vers_futur = serie[valides].corr(futur[valides].astype("float64"))
            vers_present = serie[valides].corr(present[valides])
            if (
                np.isfinite(vers_futur) and np.isfinite(vers_present)
                and vers_futur > vers_present + 0.10
            ):
                raise AssertionError(
                    f"FUITE DETECTEE : {colonne} est plus correlee a la cible "
                    f"FUTURE ({vers_futur:.3f}) qu'a la cible courante "
                    f"({vers_present:.3f})."
                )
            lignes.append({
                "maille": maille,
                "variable": colonne,
                "controle": "correlation futur/present",
                "date_coupure": "—",
                "correlation_futur": round(float(vers_futur), 4),
                "correlation_present": round(float(vers_present), 4),
                "conforme": True,
            })

    logger.info(
        "[%s] Non-fuite verifiee : troncature au %s, %d controles passes.",
        maille, coupure.date(), len(lignes),
    )
    return pd.DataFrame(lignes)


def verifier_isolation(
    config: dict, travail: pd.DataFrame, maille: str
) -> pd.DataFrame:
    """Seuls les ratios doivent differer entre A et B.

    Deux controles, tous deux indispensables :

    1. **Hyperparametres** — le dictionnaire transmis a LightGBM doit etre
       rigoureusement identique pour A et B. Une experience d'ablation qui
       laisserait filer un hyperparametre ne mesurerait plus l'effet des
       variables.
    2. **Colonnes** — B doit contenir TOUTES les colonnes de A, plus ses ratios,
       et rien d'autre. C'est la garantie qu'aucune variable n'a ete retiree ni
       renommee en chemin.
    """
    parametres_reference = lgbm.parametres_lgbm(config, maille)
    colonnes_reference = set(lgbm.colonnes_explicatives(travail, config))
    ratios = set(noms_ratios(maille))

    lignes = []
    for nom in CONFIGURATIONS:
        enrichi = ajouter_ratios(travail, maille, actif=(nom == VARIANTE))
        colonnes = set(lgbm.colonnes_explicatives(enrichi, config))
        parametres = lgbm.parametres_lgbm(config, maille)

        differences = {
            cle for cle in set(parametres) | set(parametres_reference)
            if parametres.get(cle) != parametres_reference.get(cle)
        }
        if differences:
            raise AssertionError(
                f"Configuration {nom} ({maille}) : hyperparametres divergents "
                f"{sorted(differences)}. L'ablation ne mesurerait plus l'effet "
                "des seules variables."
            )

        retirees = colonnes_reference - colonnes
        if retirees:
            raise AssertionError(
                f"Configuration {nom} ({maille}) : variables RETIREES "
                f"{sorted(retirees)}. Le protocole interdit toute suppression."
            )
        attendus = ratios if nom == VARIANTE else set()
        inattendues = colonnes - colonnes_reference - attendus
        if inattendues:
            raise AssertionError(
                f"Configuration {nom} ({maille}) : variables inattendues "
                f"{sorted(inattendues)}."
            )
        absentes = attendus - colonnes
        if absentes:
            raise AssertionError(
                f"Configuration {nom} ({maille}) : ratios attendus absents "
                f"{sorted(absentes)}."
            )

        lignes.append({
            "maille": maille,
            "configuration": nom,
            "n_variables": len(colonnes),
            "ajouts": ", ".join(sorted(attendus)) if attendus else "—",
            "objective": parametres.get("objective"),
            "seed": parametres.get("seed", parametres.get("random_state")),
            "perimetre_entrainement": config["modele_lgbm"][
                "perimetre_entrainement"
            ].get(maille),
            "hyperparametres_identiques": True,
            "aucune_variable_retiree": True,
        })

    logger.info(
        "[%s] Isolation verifiee : memes hyperparametres, aucune variable retiree, "
        "+%d ratios en B.", maille, len(ratios),
    )
    return pd.DataFrame(lignes)


def _verifier_export_hors_test(config: dict, tableau: pd.DataFrame) -> pd.Timestamp:
    """Dernier garde-fou, sur les resultats reellement ecrits."""
    debut_test = pd.Timestamp(config["decoupage"]["date_debut_test"])
    dates = pd.to_datetime(tableau["fin_validation"])
    maximum = dates.max()
    if maximum >= debut_test:
        n = int((dates >= debut_test).sum())
        raise ValueError(
            f"Export refuse : {n} ligne(s) atteignent le test (>= {debut_test.date()})."
        )
    logger.info(
        "Garde-fou export : max(fin_validation) = %s < %s (test scelle).",
        maximum.date(), debut_test.date(),
    )
    return maximum


# --- Profils de produits (section 8) --------------------------------------------


def classer_produits(travail: pd.DataFrame, maille: str) -> pd.DataFrame:
    """Ventile les produits selon le COMPORTEMENT DE LEUR NIVEAU.

    C'est la ventilation qui repond a la question de fond : les ratios aident-ils
    LA OU LE NIVEAU CHANGE ? Une variable qui ameliore fortement les produits en
    croissance sans rien changer aux autres est un resultat interessant, qu'une
    moyenne globale masquerait entierement.

    Quatre mesures par produit, toutes sur le seul DEVELOPPEMENT :

    * **tendance** — variation du niveau median entre le premier et le dernier
      tiers de l'historique ;
    * **rupture** — plus grand saut de niveau median entre deux mois consecutifs,
      exprime en facteur multiplicatif ;
    * **intermittence** — part de periodes a zero ;
    * **amplitude** — rapport du niveau mensuel maximal au minimal, qui mesure
      l'etendue des changements d'echelle traverses.

    Les classes sont exclusives et attribuees dans cet ordre : intermittent,
    rupture, croissance, decroissance, stable. L'intermittence passe en premier
    parce qu'un produit majoritairement nul rend les autres mesures peu fiables.
    """
    lignes = []
    for produit, bloc in travail.groupby("produit", observed=True):
        bloc = bloc.sort_values("date")
        y = bloc["nb_transactions"].astype("float64")
        connus = y.notna()
        if connus.sum() < 30:
            continue
        y = y[connus]
        dates = pd.to_datetime(bloc.loc[connus, "date"])

        part_nuls = float((y == 0).mean())

        tiers = max(1, len(y) // 3)
        debut = float(y.iloc[:tiers].mean())
        fin = float(y.iloc[-tiers:].mean())
        tendance_pct = 100 * (fin - debut) / debut if debut > 0 else np.nan

        mensuel = y.groupby(dates.dt.to_period("M").values).mean()
        mensuel = mensuel[mensuel > 0]
        if len(mensuel) >= 3:
            rapports = (mensuel / mensuel.shift(1)).dropna()
            rupture = float(np.maximum(rapports, 1 / rapports).max())
            amplitude = float(mensuel.max() / mensuel.min())
        else:
            rupture, amplitude = np.nan, np.nan

        if part_nuls >= SEUIL_INTERMITTENCE_PCT / 100:
            classe = "intermittent"
        elif np.isfinite(rupture) and rupture >= SEUIL_RUPTURE_RATIO:
            classe = "rupture"
        elif np.isfinite(tendance_pct) and tendance_pct >= SEUIL_CROISSANCE_PCT:
            classe = "croissance"
        elif np.isfinite(tendance_pct) and tendance_pct <= -SEUIL_CROISSANCE_PCT:
            classe = "decroissance"
        else:
            classe = "stable"

        lignes.append({
            "maille": maille,
            "produit": produit,
            "classe_niveau": classe,
            "niveau_moyen": float(y.mean()),
            "part_periodes_nulles_pct": round(100 * part_nuls, 2),
            "tendance_pct": round(tendance_pct, 2) if np.isfinite(tendance_pct) else np.nan,
            "saut_mensuel_max": round(rupture, 3) if np.isfinite(rupture) else np.nan,
            "amplitude_mensuelle": round(amplitude, 3) if np.isfinite(amplitude) else np.nan,
        })
    return pd.DataFrame(lignes)


# --- Evaluation -----------------------------------------------------------------


def _actifs(detail: pd.DataFrame) -> pd.DataFrame:
    """Produits a leur maille ET actifs en validation (D-026)."""
    return detail[detail["actif_en_validation"] & detail["a_sa_maille"]]


def evaluer_configuration(
    config: dict, travail: pd.DataFrame, fenetres: list, maille: str, nom: str,
) -> dict:
    """Entraine et evalue une configuration sur toutes les fenetres.

    Le corps de la boucle est identique pour A et B : seules les colonnes du jeu
    changent.
    """
    jeu = ajouter_ratios(travail, maille, actif=(nom == VARIANTE))

    detail: list[pd.DataFrame] = []
    rapports: list[dict] = []
    importances: list[pd.DataFrame] = []
    variables: list[str] = []
    depart = time.time()

    for fenetre in fenetres:
        index_train, index_valid = indices_de_la_fenetre(jeu, fenetre)
        entrainement = jeu.loc[index_train]
        validation = jeu.loc[index_valid]

        _verifier_hors_test(
            config, entrainement, f"{maille}/{nom}, fenetre {fenetre.numero}, train"
        )
        _verifier_hors_test(
            config, validation, f"{maille}/{nom}, fenetre {fenetre.numero}, valid"
        )
        _verifier_anteriorite(entrainement, validation, fenetre)
        verifier_disponibilite_variables(entrainement, config, fenetre)
        variables = lgbm.colonnes_explicatives(entrainement, config)

        modele, rapport = lgbm.entrainer(
            entrainement, validation, config, maille, filtrer_validation=True,
        )
        prevu = lgbm.predire(modele, validation, config)

        rapport["maille"] = maille
        rapport["configuration"] = nom
        rapport["fenetre"] = fenetre.numero
        rapport["n_variables"] = len(variables)
        rapports.append(rapport)

        validation_predite = validation.assign(pred_modele=prevu)
        tableau = metrics.evaluer_par_produit(
            validation_predite, entrainement, "pred_modele", config, maille,
        )
        tableau.insert(0, "configuration", nom)
        tableau.insert(0, "fenetre", fenetre.numero)
        tableau.insert(0, "maille", maille)
        tableau["fin_validation"] = fenetre.fin_validation
        detail.append(tableau)

        for genre in ("gain", "split"):
            importances.append(pd.DataFrame({
                "maille": maille,
                "configuration": nom,
                "fenetre": fenetre.numero,
                "variable": modele.feature_name(),
                "genre": genre,
                "importance": modele.feature_importance(importance_type=genre),
            }))

    detail_complet = pd.concat(detail, ignore_index=True)
    detail_complet["maille_du_produit"] = [
        maille_du_produit(config, p) for p in detail_complet["produit"]
    ]
    detail_complet["a_sa_maille"] = detail_complet["maille_du_produit"] == maille

    duree = time.time() - depart
    logger.info(
        "[%s] Configuration %s (%d variables) : %.0f s, MAE %.6f, iterations %s",
        maille, nom, len(variables), duree,
        float(_actifs(detail_complet)["mae"].mean()),
        [r["iterations_retenues"] for r in rapports],
    )

    return {
        "detail": detail_complet,
        "entrainements": pd.DataFrame(rapports),
        "importances": pd.concat(importances, ignore_index=True),
        "variables": variables,
        "duree_s": round(duree, 1),
    }


# --- Agregations et comparaison -------------------------------------------------


def _test_de_signe(differences: pd.Series) -> float:
    """p-valeur bilaterale du test de signe. Reprise des etapes 10 et 12."""
    from math import comb

    non_nuls = differences[differences != 0]
    n = len(non_nuls)
    if n == 0:
        return float("nan")
    k = int((non_nuls < 0).sum())
    extreme = min(k, n - k)
    queue = sum(comb(n, i) for i in range(extreme + 1)) / (2 ** n)
    return float(min(1.0, 2 * queue))


def apparier(resultats: dict[str, dict]) -> pd.DataFrame:
    """Table appariee (produit x fenetre) des deux configurations.

    C'est la table de base de TOUTE la comparaison. Apparier avant d'agreger est
    indispensable : comparer deux moyennes globales melangerait l'effet des
    variables et la composition des groupes (un produit qui devient actif dans
    une seule des deux configurations deplacerait la moyenne sans qu'aucun
    modele n'ait change).
    """
    gauche = _actifs(resultats[REFERENCE]["detail"])
    droite = _actifs(resultats[VARIANTE]["detail"])
    colonnes = ["maille", "produit", "fenetre", "fin_validation", "volume_reel",
                *[m for m in METRIQUES if m in gauche.columns]]
    apparie = gauche[colonnes].merge(
        droite[colonnes],
        on=["maille", "produit", "fenetre"],
        suffixes=("_A", "_B"),
    )
    for m in METRIQUES:
        if f"{m}_A" in apparie.columns:
            apparie[f"delta_{m}"] = apparie[f"{m}_B"] - apparie[f"{m}_A"]
    # Gain relatif, positif quand B fait mieux que A.
    apparie["gain_mae_pct"] = np.where(
        apparie["mae_A"] > 0,
        100 * (apparie["mae_A"] - apparie["mae_B"]) / apparie["mae_A"],
        np.nan,
    )
    return apparie


def comparer(resultats: dict[str, dict], apparie: pd.DataFrame, maille: str) -> pd.DataFrame:
    """Tableau global de la maille : B contre A, sur metriques appariees.

    La moyenne est NON PONDEREE sur les produits, convention du projet (D-026) :
    une moyenne ponderee par le volume serait dominee par les deux ou trois gros
    produits et ne dirait rien des autres.
    """
    lignes = []
    for nom in CONFIGURATIONS:
        actifs = _actifs(resultats[nom]["detail"])
        ligne = {
            "maille": maille,
            "configuration": nom,
            "libelle": LIBELLES[nom],
            "n_variables": len(resultats[nom]["variables"]),
            "n_fenetres": int(actifs["fenetre"].nunique()),
            "n_produits": int(actifs["produit"].nunique()),
            **{m: float(actifs[m].mean()) for m in METRIQUES if m in actifs.columns},
        }
        lignes.append(ligne)

    tableau = pd.DataFrame(lignes)
    base = tableau[tableau["configuration"] == REFERENCE].iloc[0]

    # Ecarts, calcules sur la table APPARIEE et non sur la difference des
    # moyennes marginales.
    par_fenetre_ecart = apparie.groupby("fenetre", observed=True)["delta_mae"].mean()
    par_produit_ecart = apparie.groupby("produit", observed=True).agg(
        a=("mae_A", "mean"), b=("mae_B", "mean"),
    )
    delta_pct_produit = 100 * (par_produit_ecart["b"] - par_produit_ecart["a"]) / par_produit_ecart["a"]

    gain_pct = 100 * (base["mae"] - tableau.loc[
        tableau["configuration"] == VARIANTE, "mae"
    ].iloc[0]) / base["mae"]

    tableau["gain_mae_pct"] = np.where(
        tableau["configuration"] == REFERENCE, 0.0, gain_pct
    )
    tableau["gain_mae_absolu"] = np.where(
        tableau["configuration"] == REFERENCE, 0.0,
        base["mae"] - tableau["mae"],
    )
    tableau["fenetres_gagnees"] = np.where(
        tableau["configuration"] == REFERENCE, 0, int((par_fenetre_ecart < 0).sum())
    )
    tableau["fenetres_perdues"] = np.where(
        tableau["configuration"] == REFERENCE, 0, int((par_fenetre_ecart > 0).sum())
    )
    tableau["fenetres_total"] = len(par_fenetre_ecart)
    tableau["ecart_type_delta_inter_fenetres"] = np.where(
        tableau["configuration"] == REFERENCE, np.nan,
        float(par_fenetre_ecart.std()),
    )
    tableau["produits_ameliores"] = np.where(
        tableau["configuration"] == REFERENCE, 0,
        int((delta_pct_produit < -ZONE_MORTE_PCT).sum()),
    )
    tableau["produits_degrades"] = np.where(
        tableau["configuration"] == REFERENCE, 0,
        int((delta_pct_produit > ZONE_MORTE_PCT).sum()),
    )
    tableau["produits_egalises"] = np.where(
        tableau["configuration"] == REFERENCE, 0,
        int(delta_pct_produit.abs().le(ZONE_MORTE_PCT).sum()),
    )
    tableau["p_valeur_signe"] = np.where(
        tableau["configuration"] == REFERENCE, np.nan,
        _test_de_signe(par_fenetre_ecart),
    )
    tableau["verdict"] = np.where(
        tableau["configuration"] == REFERENCE, "reference",
        np.where(
            gain_pct <= 0, "degrade",
            np.where(gain_pct < SEUIL_MODESTE_PCT, "gain modeste", "gain net"),
        ),
    )
    return tableau


def par_fenetre(apparie: pd.DataFrame, maille: str) -> pd.DataFrame:
    """Resultats de CHAQUE fenetre pour A et B, avec l'ecart apparie.

    L'ecart-type reporte est celui des DIFFERENCES A-B entre fenetres, et non
    celui des deux series separement : c'est lui qui dit si un gain moyen tient
    ou s'il est noye dans la variabilite inter-fenetres.
    """
    table = apparie.groupby(["fenetre"], observed=True).agg(
        fin_validation=("fin_validation_A", "max"),
        n_produits=("produit", "nunique"),
        mae_A=("mae_A", "mean"),
        mae_B=("mae_B", "mean"),
        mase_A=("mase_A", "mean"),
        mase_B=("mase_B", "mean"),
        rmse_A=("rmse_A", "mean"),
        rmse_B=("rmse_B", "mean"),
        biais_A=("biais_A", "mean"),
        biais_B=("biais_B", "mean"),
        delta_mae=("delta_mae", "mean"),
    ).reset_index()
    table.insert(0, "maille", maille)
    table["gain_mae_pct"] = 100 * (table["mae_A"] - table["mae_B"]) / table["mae_A"]
    table["b_ameliore"] = table["delta_mae"] < 0
    return table


def par_produit(apparie: pd.DataFrame, maille: str) -> pd.DataFrame:
    """Resultats de CHAQUE produit pour A et B, avec la stabilite inter-fenetres.

    ``ecart_type_delta`` est l'ecart-type de la difference MAE_B - MAE_A entre
    fenetres, pour ce produit. Un gain moyen inferieur a cet ecart-type n'est pas
    un gain : c'est du bruit de fenetre.
    """
    table = apparie.groupby("produit", observed=True).agg(
        n_fenetres=("fenetre", "nunique"),
        volume_reel=("volume_reel_A", "sum"),
        mae_A=("mae_A", "mean"),
        mae_B=("mae_B", "mean"),
        mase_A=("mase_A", "mean"),
        mase_B=("mase_B", "mean"),
        rmse_A=("rmse_A", "mean"),
        rmse_B=("rmse_B", "mean"),
        biais_A=("biais_A", "mean"),
        biais_B=("biais_B", "mean"),
        delta_mae_moyen=("delta_mae", "mean"),
        ecart_type_delta=("delta_mae", "std"),
        fenetres_ameliorees=("delta_mae", lambda s: int((s < 0).sum())),
    ).reset_index()
    table.insert(0, "maille", maille)

    if "deviance_poisson_A" in apparie.columns:
        dev = apparie.groupby("produit", observed=True).agg(
            deviance_poisson_A=("deviance_poisson_A", "mean"),
            deviance_poisson_B=("deviance_poisson_B", "mean"),
        ).reset_index()
        table = table.merge(dev, on="produit", how="left")

    table["gain_mae_pct"] = 100 * (table["mae_A"] - table["mae_B"]) / table["mae_A"]
    table["verdict"] = np.where(
        table["gain_mae_pct"] > ZONE_MORTE_PCT, "ameliore",
        np.where(table["gain_mae_pct"] < -ZONE_MORTE_PCT, "degrade", "egalise"),
    )
    # Un ecart est dit STABLE quand son signe est le meme sur au moins 75 % des
    # fenetres ET que sa moyenne depasse son propre ecart-type inter-fenetres.
    part_amelioree = table["fenetres_ameliorees"] / table["n_fenetres"]
    table["signe_constant"] = (part_amelioree >= 0.75) | (part_amelioree <= 0.25)
    table["depasse_bruit"] = (
        table["delta_mae_moyen"].abs() > table["ecart_type_delta"].fillna(np.inf)
    )
    table["ecart_stable"] = table["signe_constant"] & table["depasse_bruit"]
    return table.sort_values("volume_reel", ascending=False).reset_index(drop=True)


def par_classe(
    apparie: pd.DataFrame, profils: pd.DataFrame, maille: str
) -> pd.DataFrame:
    """Resultats ventiles par COMPORTEMENT DU NIVEAU (section 8).

    C'est le tableau qui teste l'hypothese la ou elle est formulee : les ratios
    servent-ils quand le niveau change ?
    """
    classes = profils.set_index("produit")["classe_niveau"]
    enrichi = apparie.copy()
    enrichi["classe_niveau"] = enrichi["produit"].map(classes).fillna("non classe")

    table = enrichi.groupby("classe_niveau", observed=True).agg(
        n_produits=("produit", "nunique"),
        n_couples=("produit", "size"),
        mae_A=("mae_A", "mean"),
        mae_B=("mae_B", "mean"),
        delta_mae_moyen=("delta_mae", "mean"),
        ecart_type_delta=("delta_mae", "std"),
        couples_ameliores=("delta_mae", lambda s: int((s < 0).sum())),
    ).reset_index()
    table.insert(0, "maille", maille)
    table["gain_mae_pct"] = 100 * (table["mae_A"] - table["mae_B"]) / table["mae_A"]
    table["part_couples_ameliores_pct"] = round(
        100 * table["couples_ameliores"] / table["n_couples"], 1
    )
    return table.sort_values("gain_mae_pct", ascending=False).reset_index(drop=True)


def analyser_importances(resultats: dict[str, dict], maille: str) -> pd.DataFrame:
    """Importances moyennes sur les fenetres, pour A et B.

    Une importance elevee ne prouve PAS que la variable ameliore le modele —
    elle dit seulement que les arbres s'en servent. La decision reste fondee sur
    l'ablation ; ce tableau sert a COMPRENDRE, pas a trancher.

    La colonne ``ecart_gain_pct`` repond a la question complementaire : les
    ratios PRENNENT-ILS LA PLACE d'une information deja portee par les lags et
    les moyennes, ou s'ajoutent-ils sans rien deplacer ? Un ratio qui capte du
    gain en faisant chuter celui de ses propres sources remplace ; un ratio qui
    capte du gain sans que rien ne bouge ailleurs ajoute.
    """
    brut = pd.concat(
        [res["importances"] for res in resultats.values()], ignore_index=True,
    )
    table = brut.groupby(
        ["configuration", "variable", "genre"], observed=True
    )["importance"].mean().reset_index()

    pivot = table.pivot_table(
        index=["configuration", "variable"], columns="genre", values="importance",
    ).reset_index()
    if "gain" in pivot.columns:
        totaux = pivot.groupby("configuration", observed=True)["gain"].transform("sum")
        pivot["gain_pct"] = 100 * pivot["gain"] / totaux

    part_a = pivot[pivot["configuration"] == REFERENCE].set_index("variable")["gain_pct"]
    pivot["gain_pct_A"] = pivot["variable"].map(part_a)
    pivot["ecart_gain_pct"] = np.where(
        pivot["configuration"] == VARIANTE,
        pivot["gain_pct"] - pivot["gain_pct_A"],
        np.nan,
    )
    pivot.insert(0, "maille", maille)
    pivot["est_ratio"] = pivot["variable"].isin(noms_ratios(maille))
    return pivot.sort_values(
        ["configuration", "gain"], ascending=[True, False]
    ).reset_index(drop=True)


def couverture_ratios(travail: pd.DataFrame, maille: str) -> pd.DataFrame:
    """Part de lignes ou chaque ratio est effectivement DEFINI.

    Un ratio manquant sur 80 % des lignes ne peut pas aider, quelle que soit sa
    pertinence theorique. Ce tableau evite d'attribuer a l'hypothese ce qui
    releve de la disponibilite de la variable.
    """
    enrichi = ajouter_ratios(travail, maille)
    lignes = []
    for produit, bloc in enrichi.groupby("produit", observed=True):
        for nom in noms_ratios(maille):
            serie = bloc[nom]
            lignes.append({
                "maille": maille,
                "produit": produit,
                "variable": nom,
                "n_lignes": int(len(serie)),
                "part_definie_pct": round(100 * float(serie.notna().mean()), 2),
                "mediane": float(serie.median()) if serie.notna().any() else np.nan,
            })
    return pd.DataFrame(lignes)


# --- Orchestration --------------------------------------------------------------


def mener_ablation_maille(
    config: dict,
    maille: str,
    jours_validation: int = JOURS_VALIDATION,
    pas_jours: int = PAS_JOURS,
    jours_train_minimum: int = JOURS_TRAIN_MINIMUM,
) -> dict:
    """Experience A/B complete sur une maille."""
    logger.info("=" * 70)
    logger.info("ABLATION RATIOS DE NIVEAU — maille %s — A/B", maille)
    logger.info("=" * 70)

    # Jeu charge UNE FOIS et partage : memes lignes, memes fenetres, meme
    # denominateur de MASE pour les deux configurations.
    df = prep.charger_variables(config, maille)
    developpement = prep.decouper_developpement(config, df)
    _verifier_hors_test(config, developpement, f"{maille} : jeu de developpement")

    fenetres = generer_fenetres(
        config, developpement, jours_validation, pas_jours, jours_train_minimum,
    )
    travail = lgbm.preparer_categorielles(
        bl.calculer_baselines(developpement, config, maille), config
    )
    _verifier_hors_test(config, travail, f"{maille} : jeu de travail")
    logger.info(
        "[%s] %d fenetres, %d lignes de developpement.",
        maille, len(fenetres), len(travail),
    )

    # Les garde-fous AVANT tout apprentissage : une fuite decouverte apres coup
    # invaliderait l'experience entiere.
    definition = verifier_definition(travail, maille)
    zeros = verifier_division_par_zero(travail, maille)
    non_fuite = verifier_non_fuite(travail, maille, config)
    isolation = verifier_isolation(config, travail, maille)

    resultats = {
        nom: evaluer_configuration(config, travail, fenetres, maille, nom)
        for nom in CONFIGURATIONS
    }

    apparie = apparier(resultats)
    profils = classer_produits(travail, maille)

    return {
        "maille": maille,
        "resultats": resultats,
        "fenetres": fenetres,
        "chevauchement": fenetres_se_chevauchent(fenetres),
        "definition": definition,
        "division_par_zero": zeros,
        "non_fuite": non_fuite,
        "isolation": isolation,
        "profils": profils,
        "couverture": couverture_ratios(travail, maille),
        "apparie": apparie,
        "global": comparer(resultats, apparie, maille),
        "par_fenetre": par_fenetre(apparie, maille),
        "par_produit": par_produit(apparie, maille),
        "par_classe": par_classe(apparie, profils, maille),
        "importances": analyser_importances(resultats, maille),
        "entrainements": pd.concat(
            [res["entrainements"] for res in resultats.values()], ignore_index=True,
        ),
        "detail": pd.concat(
            [res["detail"] for res in resultats.values()], ignore_index=True,
        ),
    }


def mener_ablation(config: dict, mailles: tuple[str, ...] = MAILLES) -> dict:
    """Experience complete, maille par maille."""
    blocs = {maille: mener_ablation_maille(config, maille) for maille in mailles}

    concat = lambda cle: pd.concat(  # noqa: E731
        [bloc[cle] for bloc in blocs.values()], ignore_index=True
    )
    ensemble = {
        "blocs": blocs,
        "mailles": tuple(mailles),
        "global": concat("global"),
        "par_fenetre": concat("par_fenetre"),
        "par_produit": concat("par_produit"),
        "par_classe": concat("par_classe"),
        "profils": concat("profils"),
        "couverture": concat("couverture"),
        "importances": concat("importances"),
        "entrainements": concat("entrainements"),
        "definition": concat("definition"),
        "division_par_zero": concat("division_par_zero"),
        "non_fuite": concat("non_fuite"),
        "isolation": concat("isolation"),
        "detail": concat("detail"),
        "apparie": concat("apparie"),
    }
    ensemble["date_max_utilisee"] = str(
        _verifier_export_hors_test(config, ensemble["apparie"].rename(
            columns={"fin_validation_A": "fin_validation"}
        )).date()
    )
    return ensemble


def verdict_global(ensemble: dict) -> dict:
    """Verdict a quatre niveaux, applique maille par maille puis d'ensemble.

    La regle de decision est celle du protocole (section 10), et elle ne se
    reduit JAMAIS a « B a un MAE moyen plus bas » :

    * **amelioration claire** — gain >= 2 %, majorite de fenetres gagnees, et
      au moins un produit ameliore hors zone morte pour aucun degrade ;
    * **signal faible** — gain positif mais inferieur a la variabilite
      inter-fenetres, ou majorite de fenetres non acquise ;
    * **aucun apport** — gain dans un mouchoir de +/- 0,5 % ;
    * **degradation** — gain negatif et reproductible sur les fenetres.
    """
    verdicts = {}
    for maille, bloc in ensemble["blocs"].items():
        ligne = bloc["global"][bloc["global"]["configuration"] == VARIANTE].iloc[0]
        gain = float(ligne["gain_mae_pct"])
        gagnees = int(ligne["fenetres_gagnees"])
        total = int(ligne["fenetres_total"])
        ameliores = int(ligne["produits_ameliores"])
        degrades = int(ligne["produits_degrades"])

        # Le gain moyen est-il grand devant la dispersion inter-fenetres ?
        ecart_type = float(ligne["ecart_type_delta_inter_fenetres"])
        gain_absolu = abs(float(ligne["gain_mae_absolu"]))
        depasse_bruit = bool(np.isfinite(ecart_type) and gain_absolu > ecart_type)

        if gain >= SEUIL_MODESTE_PCT and gagnees > total / 2 and ameliores > degrades:
            niveau = "A — amelioration claire"
        elif gain <= -SEUIL_MODESTE_PCT and gagnees < total / 2:
            niveau = "D — degradation"
        elif abs(gain) < 0.5 and not depasse_bruit:
            niveau = "C — aucun apport"
        else:
            niveau = "B — signal faible / non concluant"

        verdicts[maille] = {
            "maille": maille,
            "gain_mae_pct": round(gain, 4),
            "fenetres_gagnees": gagnees,
            "fenetres_total": total,
            "produits_ameliores": ameliores,
            "produits_degrades": degrades,
            "ecart_type_delta_inter_fenetres": round(ecart_type, 6),
            "gain_depasse_le_bruit": depasse_bruit,
            "verdict": niveau,
        }
    return verdicts


def journaliser_mlflow(config: dict, ensemble: dict) -> int:
    """Enregistre A et B dans MLflow, avec des tags qui les distinguent.

    Un run par (maille, configuration). Les tags portent l'experience, la
    configuration, la maille et la liste des ratios : c'est ce qui permet de
    retrouver et de comparer les deux jambes sans ambiguite.
    """
    from src.tracking.mlflow_utils import initialiser_mlflow

    mlflow = initialiser_mlflow(config)
    n_runs = 0
    for maille, bloc in ensemble["blocs"].items():
        for nom in CONFIGURATIONS:
            ligne = bloc["global"][bloc["global"]["configuration"] == nom].iloc[0]
            with mlflow.start_run(run_name=f"ablation_ratios_{maille}_{nom}"):
                mlflow.set_tags({
                    "experience": "ablation_features_ratios",
                    "hypothese": "niveau_relatif",
                    "configuration": nom,
                    "role": "baseline" if nom == REFERENCE else "variante",
                    "maille": maille,
                    "ratios": ",".join(noms_ratios(maille)) if nom == VARIANTE else "",
                    "test_scelle": "oui",
                })
                mlflow.log_params({
                    "n_variables": int(ligne["n_variables"]),
                    "n_fenetres": int(ligne["n_fenetres"]),
                    "n_produits": int(ligne["n_produits"]),
                    "objective": config["modele_lgbm"]["objective"],
                    "seed": config["modele_lgbm"]["seed"],
                    "perimetre_entrainement": config["modele_lgbm"][
                        "perimetre_entrainement"
                    ].get(maille),
                })
                for metrique in METRIQUES:
                    valeur = ligne.get(metrique)
                    if valeur is not None and np.isfinite(valeur):
                        mlflow.log_metric(metrique, float(valeur))
                if nom == VARIANTE:
                    mlflow.log_metric("gain_mae_pct", float(ligne["gain_mae_pct"]))
                    mlflow.log_metric("fenetres_gagnees", float(ligne["fenetres_gagnees"]))
                n_runs += 1
    logger.info("MLflow : %d runs enregistres.", n_runs)
    return n_runs


def ecrire_resultats(ensemble: dict) -> None:
    """Ecrit le fichier structure de reference et les CSV de detail."""
    DOSSIER.mkdir(parents=True, exist_ok=True)

    # Fichier de reference : la table APPARIEE, qui porte A, B et leurs ecarts
    # sur chaque couple (maille, produit, fenetre). Tout le reste s'en deduit.
    apparie = ensemble["apparie"].copy()
    apparie["configuration_reference"] = REFERENCE
    apparie["configuration_variante"] = VARIANTE
    apparie.to_parquet(CHEMIN_RESULTATS, index=False)

    ensemble["global"].to_csv(CHEMIN_GLOBAL, index=False)
    ensemble["par_fenetre"].to_csv(CHEMIN_PAR_FENETRE, index=False)
    ensemble["par_produit"].to_csv(CHEMIN_PAR_PRODUIT, index=False)
    ensemble["par_classe"].to_csv(CHEMIN_PAR_CLASSE, index=False)
    ensemble["detail"].to_csv(CHEMIN_DETAIL, index=False)
    ensemble["entrainements"].to_csv(CHEMIN_ENTRAINEMENTS, index=False)
    ensemble["importances"].to_csv(CHEMIN_IMPORTANCES, index=False)
    ensemble["profils"].to_csv(CHEMIN_PROFILS, index=False)
    ensemble["couverture"].to_csv(CHEMIN_COUVERTURE, index=False)
    logger.info("Resultats ecrits dans %s", DOSSIER)


def main(
    chemin_config: str | Path = "config/config.yaml",
    mailles: tuple[str, ...] = MAILLES,
    avec_mlflow: bool = True,
) -> dict:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s",
    )
    config = load_config(chemin_config)
    fixer_graines(config)
    ensemble = mener_ablation(config, mailles)
    ensemble["verdicts"] = verdict_global(ensemble)
    ecrire_resultats(ensemble)
    if avec_mlflow:
        try:
            ensemble["n_runs_mlflow"] = journaliser_mlflow(config, ensemble)
        except Exception as erreur:  # pragma: no cover - MLflow est optionnel
            logger.warning("MLflow indisponible, journalisation ignoree : %s", erreur)
    return ensemble


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Ablation ciblee des variables de niveau relatif (ratios).",
    )
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument(
        "--mailles", nargs="+", default=list(MAILLES), choices=list(MAILLES),
        help="Mailles a traiter (defaut : les trois).",
    )
    parser.add_argument("--sans-mlflow", action="store_true")
    args = parser.parse_args()
    main(args.config, tuple(args.mailles), avec_mlflow=not args.sans_mlflow)
