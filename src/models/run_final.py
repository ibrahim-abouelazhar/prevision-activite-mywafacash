"""Pipeline d'entrainement du MODELE FINAL a 15 minutes (etape 11).

    python -m src.models.run_final --je-confirme-entrainement-final

CE MODULE N'ENTRAINE RIEN SANS CONFIRMATION EXPLICITE
------------------------------------------------------
Le point d'entree CLI refuse de s'executer sans
``--je-confirme-entrainement-final``. La construction du pipeline et sa
validation technique se font sur une **fixture synthetique**
(:func:`fixture_synthetique`), jamais sur les 503 jours reels.

CE QUE LE MODELE FINAL EST
--------------------------
Un LightGBM **global multi-produits**, a la maille 15 minutes, entraine sur
**tout** le developpement (2025-01-01 -> 2026-05-17), restreint aux
**13 produits servis** a cette maille, sur les **47 variables** du backtesting.

+-------------------------+------------------------------------------------+
| ``objective``           | ``poisson``                                    |
| ``num_iterations``      | **1100**, FIXE                                 |
| ``metric``              | ``l1`` (D-064)                                 |
| Arret anticipe          | **AUCUN**                                      |
| Perimetre               | ``produits_servis`` (D-059/D-063)              |
| Graine                  | 42                                             |
+-------------------------+------------------------------------------------+

POURQUOI AUCUNE VALIDATION TERMINALE, ET AUCUN ARRET ANTICIPE
---------------------------------------------------------------
``num_iterations = 1100`` a deja ete choisi, sur les **11 fenetres du
backtesting** de l'etape 10 (``reports/iterations_finales_10.md``, critere du
regret moyen minimal). Amputer le developpement d'une fenetre terminale pour
re-choisir un nombre d'iterations deja decide couterait des donnees
d'entrainement sans rien apprendre de neuf — et un second choix, fait sur une
seule fenetre, serait moins fiable que celui fait sur onze.

L'arret anticipe n'a donc plus rien sur quoi s'arreter : ``valid_sets`` est
vide, ``early_stopping_rounds`` n'est jamais transmis, et le booster construit
exactement 1100 arbres.

``metric: l1`` est conserve alors qu'aucune metrique n'est evaluee : c'est la
coherence de la trace. Le protocole qui a selectionne 1100 tournait sous ``l1``
(D-064) ; la metadonnee du modele final doit porter la meme mention, faute de
quoi rien ne relierait la valeur retenue au protocole qui l'a produite.

LE TEST RESTE SCELLE
--------------------
Ce module **n'appelle jamais** :func:`data_preparation.charger_test`, et n'a
aucun chemin de code qui charge le test « pour verifier ».
:func:`verifier_hors_test` refuse toute ligne atteignant
``decoupage.date_debut_test`` (2026-05-18) avant tout apprentissage.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.config_loader import fixer_graines, load_config, maille_du_produit
from src.models import data_preparation as prep
from src.models import lightgbm_model as lgbm

logger = logging.getLogger(__name__)

MAILLE = "15min"

# CES CONSTANTES SONT DES REPLIS, PAS LA SOURCE DE VERITE.
#
# La configuration finale est DECLARATIVE : elle vit dans `config.yaml`, section
# `modele_final` (D-065), et se lit par `config_loader.parametres_modele_final`.
# Les constantes ci-dessous ne servent qu'aux appels qui ne disposent pas d'une
# configuration — et `verifier_configuration` refuse de lancer quoi que ce soit
# si les deux divergent. Un projet qui garde une valeur en dur ET une valeur
# declaree finit toujours par ignorer laquelle a servi ; ici, le desaccord leve.
#
# Nombre d'iterations FIXE, choisi a l'etape 10 sur les 11 fenetres du
# backtesting (reports/iterations_finales_10.md).
NUM_ITERATIONS = 1100

# Objectif de reference du projet. Tweedie 1.3 a ete evalue a l'etape 10 et n'a
# pas ete retenu.
OBJECTIVE = "poisson"

# Metrique du protocole d'arret sous lequel 1100 a ete selectionne (D-064).
# Aucune metrique n'est evaluee ici — voir le module.
METRIC = "l1"

# Effectifs attendus du perimetre et du jeu de variables. Constantes de
# CONTROLE : elles ne servent qu'a faire echouer le pipeline si le jeu de
# variables ou la configuration ont diverge depuis le backtesting.
N_PRODUITS_ATTENDUS = 13
N_FEATURES_ATTENDUES = 47

# La liste des 13 produits n'est enumeree NULLE PART, ni ici ni dans
# config.yaml : elle se deduit de `maille_prevision` via `maille_du_produit`
# (`config_loader.produits_de_la_maille`), source unique de verite. Seul
# l'EFFECTIF est controle — voir `verifier_perimetre`.

# Les 47 variables, dans l'ordre exact ou `colonnes_explicatives` les rend sur
# le jeu 15 min du backtesting. Figees ici pour que le controle porte sur les
# NOMS et l'ORDRE, et non sur un simple comptage : une variable substituee a une
# autre laisserait le compte inchange.
FEATURES_ATTENDUES: tuple[str, ...] = (
    "produit",
    "jour_semaine",
    "est_weekend",
    "creneau",
    "creneau_sin",
    "creneau_cos",
    "jour_semaine_sin",
    "jour_semaine_cos",
    "est_dimanche",
    "jour_du_mois",
    "jours_depuis_debut_mois",
    "jours_avant_fin_mois",
    "mois",
    "est_ramadan",
    "jour_de_ramadan",
    "part_de_ramadan",
    "derniere_semaine_ramadan",
    "est_aid_fitr",
    "distance_aid_fitr",
    "est_aid_adha",
    "distance_aid_adha",
    "ferie_effet_fort",
    "ferie_effet_modere",
    "ferie_effet_nul",
    "est_ferie",
    "est_veille_ferie",
    "est_lendemain_ferie",
    "est_veille_pont",
    "regime_tarifaire",
    "jours_depuis_bascule",
    "lag_1",
    "lag_2",
    "lag_3",
    "lag_4",
    "lag_96",
    "lag_672",
    "lag_1344",
    "moy_4",
    "ect_4",
    "moy_24",
    "ect_24",
    "moy_96",
    "ect_96",
    "moy_672",
    "ect_672",
    "moy_meme_creneau_7j",
    "moy_meme_creneau_28j",
)

# Colonnes qui ne doivent JAMAIS entrer dans X. Redondant avec
# `modele_lgbm.colonnes_exclues` — c'est voulu : la liste ci-dessous encode une
# EXIGENCE de l'etape 11, elle ne se realigne pas sur la configuration. Si
# quelqu'un retire `donnee_suspecte` de config.yaml, ce controle doit crier.
COLONNES_INTERDITES = (
    "nb_transactions",
    "date",
    "slot",
    "heure",
    "_horodatage",
    "echantillon",
    "dans_perimetre",
    "donnee_suspecte",
    "actif_en_test",
)
PREFIXES_INTERDITS = ("pred_",)

CHEMIN_MODELE = Path("models/final_15min.txt")
CHEMIN_METADONNEES = Path("models/final_15min_metadonnees.json")

COLONNE_CIBLE = "nb_transactions"
COLONNE_DATE = "date"


# --- Garde-fous ----------------------------------------------------------------


def verifier_hors_test(config: dict, df: pd.DataFrame, contexte: str = "") -> None:
    """Refuse toute ligne atteignant la date de debut du test.

    C'est le garde-fou le plus important du module. Une fuite de test ne laisse
    **aucune trace mesurable** : le modele final s'ameliorerait silencieusement,
    et le chiffre publie a l'evaluation finale serait optimiste sans qu'aucune
    metrique ne le signale.

    Le controle porte sur le **maximum** des dates reellement presentes, pas sur
    les bornes theoriques d'un decoupage : une erreur de filtrage ne serait pas
    rattrapee par les dates declarees.

    Raises
    ------
    PermissionError
        Des qu'une ligne atteint ``decoupage.date_debut_test``.
    """
    debut_test = pd.Timestamp(config["decoupage"]["date_debut_test"])
    if df.empty:
        return
    if COLONNE_DATE not in df.columns:
        raise KeyError(
            f"{contexte or 'garde-fou test'} : colonne 'date' absente. Sans elle "
            "le garde-fou du test scelle ne peut pas s'appliquer, et le pipeline "
            "refuse de poursuivre a l'aveugle."
        )
    maximum = pd.Timestamp(df[COLONNE_DATE].max())
    if maximum >= debut_test:
        raise PermissionError(
            f"{contexte or 'entrainement final'} : une ligne atteint "
            f"{maximum.date()}, or le test commence le {debut_test.date()} et "
            "reste SCELLE. Le modele final s'entraine exclusivement sur le "
            "developpement (date < date_debut_test)."
        )


def verifier_perimetre(config: dict, df: pd.DataFrame) -> list[str]:
    """Verifie que seuls les produits servis a 15 minutes sont presents.

    Le perimetre du modele final est ``produits_servis`` (D-059/D-063) : les
    13 produits dont ``maille_prevision`` fait la maille 15 minutes. Un produit
    etranger dans l'entrainement changerait la population apprise et rendrait le
    modele final incomparable au backtesting qui l'a valide.

    **Aucune liste de produits n'est ecrite ici ni dans ``config.yaml``.**
    L'appartenance se decide produit par produit via :func:`maille_du_produit`,
    source unique de verite ; seul l'EFFECTIF attendu est confronte a
    ``modele_final.n_produits_attendus``. C'est ce qui permet de detecter qu'un
    produit a ete deporte a une autre maille — le compte tombe a 12 — sans
    dupliquer treize libelles dans un second fichier (D-065).

    Returns
    -------
    list[str]
        Les produits retenus, tries.

    Raises
    ------
    ValueError
        Si un produit n'est pas servi a 15 minutes, ou si le compte differe de
        l'effectif declare.
    """
    attendus = int(
        config.get("modele_final", {}).get("n_produits_attendus", N_PRODUITS_ATTENDUS)
    )
    presents = sorted(df["produit"].astype(str).unique())

    etrangers = [p for p in presents if maille_du_produit(config, p) != MAILLE]
    if etrangers:
        raise ValueError(
            f"Perimetre viole : {len(etrangers)} produit(s) ne sont pas servis a "
            f"la maille {MAILLE} et n'ont rien a faire dans l'entrainement final : "
            f"{etrangers}. Le perimetre retenu est 'produits_servis' (D-059/D-063)."
        )
    if len(presents) != attendus:
        raise ValueError(
            f"Perimetre viole : {len(presents)} produit(s) au lieu des "
            f"{attendus} attendus a la maille {MAILLE} : {presents}. "
            "Une divergence de perimetre doit etre signalee, jamais corrigee en "
            "silence — verifier 'maille_prevision' et "
            "'modele_final.n_produits_attendus'."
        )
    return presents


def verifier_features(
    colonnes: list[str], *, ordre_strict: bool = True, config: dict | None = None,
) -> None:
    """Verifie que les variables sont exactement celles du backtesting.

    Quatre controles, du plus grossier au plus fin :

    1. aucune colonne interdite (cible, ``date``, ``slot``, ``echantillon``,
       ``dans_perimetre``, ``donnee_suspecte``) ;
    2. aucun prefixe interdit — les ``pred_*`` des baselines. Elles ne sont pas
       une fuite temporelle, mais un modele qui recoit la moyenne mobile en
       entree ne peut plus etre compare honnetement a elle ;
    3. exactement ``modele_final.n_features_attendues`` variables (47) ;
    4. memes NOMS, et meme ORDRE si ``ordre_strict``.

    Le controle 4 n'est pas un exces de zele. LightGBM stocke ses variables par
    position ; un modele entraine sur un ordre et servi sur un autre predit sans
    lever la moindre erreur, en lisant ``lag_1`` la ou il attend ``creneau``.

    Raises
    ------
    ValueError
        A la premiere divergence. **Le pipeline ne corrige rien** : une
        divergence de variables est un fait a signaler a l'encadrant.
    """
    intruses = [
        c for c in colonnes
        if c in COLONNES_INTERDITES or c.startswith(PREFIXES_INTERDITS)
    ]
    if intruses:
        raise ValueError(
            f"Variables interdites dans X : {intruses}. La cible, l'horodatage, "
            "le decoupage, les marqueurs de qualite et les previsions de baseline "
            "n'y ont pas leur place."
        )

    attendues = int(
        (config or {}).get("modele_final", {}).get(
            "n_features_attendues", N_FEATURES_ATTENDUES
        )
    )
    if len(colonnes) != attendues:
        manquantes = [f for f in FEATURES_ATTENDUES if f not in colonnes]
        surnumeraires = [c for c in colonnes if c not in FEATURES_ATTENDUES]
        raise ValueError(
            f"DIVERGENCE DE VARIABLES : {len(colonnes)} variables au lieu des "
            f"{attendues} validees au backtesting.\n"
            f"  Manquantes    : {manquantes}\n"
            f"  Surnumeraires : {surnumeraires}\n"
            "Le pipeline NE CORRIGE PAS les variables : cette divergence doit "
            "etre arbitree avant tout entrainement final."
        )

    if set(colonnes) != set(FEATURES_ATTENDUES):
        manquantes = [f for f in FEATURES_ATTENDUES if f not in colonnes]
        surnumeraires = [c for c in colonnes if c not in FEATURES_ATTENDUES]
        raise ValueError(
            "DIVERGENCE DE VARIABLES : le compte est bon mais les noms different "
            f"de ceux du backtesting.\n  Manquantes    : {manquantes}\n"
            f"  Surnumeraires : {surnumeraires}"
        )

    if ordre_strict and tuple(colonnes) != FEATURES_ATTENDUES:
        premieres = [
            (rang, attendue, obtenue)
            for rang, (attendue, obtenue) in enumerate(zip(FEATURES_ATTENDUES, colonnes))
            if attendue != obtenue
        ][:5]
        raise ValueError(
            "DIVERGENCE D'ORDRE des variables : memes noms, ordre different de "
            "celui du backtesting. LightGBM stocke ses variables par position ; "
            "un modele servi sur un autre ordre predit faux sans lever d'erreur.\n"
            f"  Premiers ecarts (rang, attendu, obtenu) : {premieres}"
        )


def verifier_coherence_declarative(config: dict) -> dict:
    """Confronte la section ``modele_final`` de ``config.yaml`` au module (D-065).

    La configuration finale est declaree dans ``config.yaml`` pour etre lisible
    sans ouvrir de code ; le module en garde des constantes de repli pour les
    appels qui n'ont pas de configuration sous la main. Deux sources qui
    peuvent diverger sont un piege : un lecteur du YAML croirait le modele
    entraine sur ce qu'il y lit, alors que le code aurait applique autre chose.

    Cette fonction ferme le piege : le desaccord leve, il ne se resout pas
    silencieusement en faveur de l'une ou de l'autre.

    Returns
    -------
    dict
        Les parametres du modele final, normalises.

    Raises
    ------
    ValueError
        Au moindre desaccord entre la configuration declaree et le module.
    """
    from src.config_loader import parametres_modele_final

    declare = parametres_modele_final(config)
    module = {
        "maille": MAILLE,
        "num_iterations": NUM_ITERATIONS,
        "early_stopping": False,
        "objective": OBJECTIVE,
        "metric": METRIC,
        "n_produits_attendus": N_PRODUITS_ATTENDUS,
        "n_features_attendues": N_FEATURES_ATTENDUES,
    }

    ecarts = {
        cle: {"config.yaml": declare[cle], "run_final.py": valeur}
        for cle, valeur in module.items()
        if declare[cle] != valeur
    }
    if ecarts:
        raise ValueError(
            "DIVERGENCE entre la configuration declarative et le module : "
            f"{ecarts}. La section 'modele_final' de config.yaml et les "
            "constantes de src/models/run_final.py doivent dire la meme chose "
            "(D-065). Aucun entrainement final n'est lance tant qu'elles se "
            "contredisent."
        )
    return declare


def verifier_configuration(config: dict) -> dict:
    """Constate que la configuration finale est celle qui a ete decidee.

    Le controle porte sur le dictionnaire **reellement transmis a LightGBM**,
    pas sur l'intention ecrite dans ``config.yaml`` : c'est la seule facon de
    detecter qu'un parametre a diverge par inadvertance.

    Il commence par confronter la section declarative ``modele_final`` (D-065)
    aux constantes du module. Les deux disent la meme chose ; s'ils cessent de
    la dire, le pipeline s'arrete. Une configuration declaree que le code
    n'applique pas est pire qu'une absence de configuration : elle donne au
    lecteur du YAML une certitude fausse.

    Returns
    -------
    dict
        Les parametres transmis a LightGBM, apres controle.

    Raises
    ------
    ValueError
        Si la configuration declarative et le module divergent, si un
        hyperparametre s'ecarte de la configuration validee, ou si un parametre
        d'arret anticipe a survecu.
    """
    verifier_coherence_declarative(config)
    parametres = parametres_finaux(config)

    attendus = {
        "objective": OBJECTIVE,
        "metric": METRIC,
        "learning_rate": 0.05,
        "num_leaves": 63,
        "min_data_in_leaf": 200,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "lambda_l2": 1.0,
        "seed": 42,
    }
    ecarts = {
        cle: (parametres.get(cle, "<absent>"), valeur)
        for cle, valeur in attendus.items()
        if parametres.get(cle, "<absent>") != valeur
    }
    if ecarts:
        raise ValueError(
            "La configuration finale s'ecarte de celle qui a ete validee au "
            f"backtesting (obtenu, attendu) : {ecarts}. Aucun entrainement final "
            "n'est lance sur une configuration divergente."
        )

    # Un parametre d'arret anticipe transmis a LightGBM reintroduirait un arret
    # qui n'a plus de jeu de validation sur quoi s'appuyer.
    residus = [
        c for c in ("early_stopping_round", "early_stopping_rounds", "n_iter_no_change")
        if c in parametres
    ]
    if residus:
        raise ValueError(
            f"Parametres d'arret anticipe presents dans les parametres LightGBM : "
            f"{residus}. L'entrainement final n'a AUCUNE validation ; un arret "
            "anticipe y serait sans objet ou, pire, tronquerait le booster."
        )
    return parametres


# --- Configuration --------------------------------------------------------------


def config_finale(config: dict) -> dict:
    """Copie de la configuration portant la configuration du modele final.

    ``config.yaml`` n'est **ni lu en ecriture ni reecrit** par ce module. La
    copie porte trois ajustements, et rien d'autre :

    * ``metric: l1`` — le protocole sous lequel 1100 a ete choisi (D-064) ;
    * ``num_boost_round: 1100`` — la valeur fixe ;
    * ``early_stopping_rounds: 0`` — neutralise, il n'y a pas de validation.

    Les hyperparametres d'apprentissage viennent inchanges de ``modele_lgbm``.
    ``config/hyperparametres_optimises.yaml`` n'est pas lu : c'est la decision
    D-061, l'apport mesure d'Optuna a 15 minutes etant de +0,06 %.

    Les trois valeurs viennent de la section declarative ``modele_final``
    (D-065), avec repli sur les constantes du module — ``verifier_configuration``
    a deja constate que les deux concordent.
    """
    bloc = config.get("modele_final", {})
    finale = copy.deepcopy(config)
    finale["modele_lgbm"]["metric"] = bloc.get("metric", METRIC)
    finale["modele_lgbm"]["objective"] = bloc.get("objective", OBJECTIVE)
    finale["modele_lgbm"]["num_boost_round"] = int(
        bloc.get("num_iterations", NUM_ITERATIONS)
    )
    finale["modele_lgbm"]["early_stopping_rounds"] = 0
    return finale


def parametres_finaux(config: dict) -> dict:
    """Hyperparametres transmis a LightGBM pour l'entrainement final."""
    return lgbm.parametres_lgbm(config_finale(config), MAILLE)


# --- Donnees --------------------------------------------------------------------


def charger_developpement(config: dict, maille: str = MAILLE) -> pd.DataFrame:
    """Charge le jeu de variables et le restreint au DEVELOPPEMENT.

    Deux barrieres successives, volontairement redondantes :
    :func:`data_preparation.decouper_developpement` filtre sur
    ``date < date_debut_test``, puis :func:`verifier_hors_test` constate que le
    filtre a bien opere. ``charger_test`` n'est jamais appele.
    """
    df = prep.charger_variables(config, maille)
    developpement = prep.decouper_developpement(config, df)
    verifier_hors_test(config, developpement, "jeu de developpement")
    return developpement


def preparer(config: dict, df: pd.DataFrame) -> pd.DataFrame:
    """Applique le perimetre, retire les cibles inconnues, type les categorielles.

    Trois operations, dans cet ordre :

    1. **Garde-fou du test**, avant tout le reste ;
    2. **perimetre** ``produits_servis`` : les 13 produits de la maille ;
    3. **cibles inconnues ecartees** — les ``NA`` de cible viennent du masque
       d'anomalie ; le modele ne doit pas apprendre sur des valeurs inconnues.
       Les ``NA`` de VARIABLE restent, LightGBM les gere nativement, et ils ne
       sont **jamais remplaces par zero** (D-007).

    Le typage des categorielles est fait sur le jeu ENTIER, une seule fois :
    retyper des tranches separement produirait des codes differents.
    """
    verifier_hors_test(config, df, "preparation du jeu final")

    travail = lgbm.filtrer_perimetre_entrainement(df, config, MAILLE)
    verifier_perimetre(config, travail)

    avant = len(travail)
    travail = travail[travail[COLONNE_CIBLE].notna()]
    logger.info(
        "Cibles inconnues ecartees : %d lignes sur %d (%.2f %%)",
        avant - len(travail), avant, 100 * (avant - len(travail)) / max(avant, 1),
    )

    return lgbm.preparer_categorielles(travail, config)


def construire_xy(config: dict, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Construit X et y, apres verification integrale des variables.

    Returns
    -------
    tuple[pandas.DataFrame, pandas.Series, list[str]]
        La matrice explicative, la cible, et la liste ordonnee des variables.
    """
    colonnes = lgbm.colonnes_explicatives(df, config)
    verifier_features(colonnes, config=config)

    X = lgbm._matrice(df, colonnes)
    y = df[COLONNE_CIBLE].astype("float64")

    if y.isna().any():
        raise ValueError(
            f"{int(y.isna().sum())} cible(s) inconnue(s) dans y. Elles auraient du "
            "etre ecartees par `preparer` : le modele ne doit jamais apprendre sur "
            "une valeur qu'on ne connait pas."
        )
    return X, y, colonnes


# --- Entrainement ---------------------------------------------------------------


@dataclass(frozen=True)
class ResultatFinal:
    """Le modele final et tout ce qui permet de le relier a sa configuration."""

    modele: object
    metadonnees: dict
    features: list[str]


def entrainer_final(config: dict, df: pd.DataFrame) -> ResultatFinal:
    """Entraine le modele final : 1100 iterations, sans validation, sans arret.

    ``valid_sets`` est **vide** et aucun callback d'arret n'est pose : le
    booster construit exactement :data:`NUM_ITERATIONS` arbres. C'est la
    consequence directe du choix fait a l'etape 10 — 1100 a ete selectionne sur
    les 11 fenetres du backtesting, il n'y a plus rien a decider ici.

    Parameters
    ----------
    df : pandas.DataFrame
        Jeu deja passe par :func:`preparer`. La fonction re-verifie tout de
        meme le garde-fou du test : une preparation contournee ne doit pas
        pouvoir aboutir a un entrainement.
    """
    import lightgbm as lgb

    verifier_hors_test(config, df, "entrainement final")
    parametres = verifier_configuration(config)
    # `verifier_configuration` a deja constate l'accord entre `modele_final` et
    # les constantes du module : lire l'un ou l'autre est equivalent ici.
    iterations = int(
        config.get("modele_final", {}).get("num_iterations", NUM_ITERATIONS)
    )

    X, y, colonnes = construire_xy(config, df)
    categorielles = lgbm.colonnes_categorielles(df, config)

    jeu = lgb.Dataset(
        X,
        label=y,
        categorical_feature=categorielles,
        free_raw_data=False,
    )

    logger.info(
        "Entrainement final : %d lignes, %d variables, %d produits, "
        "%d iterations FIXES, aucun arret anticipe",
        len(X), len(colonnes), int(df["produit"].nunique()), iterations,
    )
    modele = lgb.train(
        parametres,
        jeu,
        num_boost_round=iterations,
        # Aucun valid_sets, aucun callback : rien ne peut tronquer le booster.
    )

    arbres = int(modele.num_trees())
    if arbres != iterations:
        raise RuntimeError(
            f"Le modele final compte {arbres} arbres au lieu de {iterations}. "
            "Un arret anticipe ou une troncature s'est glissee dans "
            "l'entrainement ; le modele ne correspond plus au protocole."
        )

    metadonnees = construire_metadonnees(config, df, colonnes, parametres, modele)
    return ResultatFinal(modele=modele, metadonnees=metadonnees, features=colonnes)


# --- Metadonnees ----------------------------------------------------------------


def construire_metadonnees(
    config: dict,
    df: pd.DataFrame,
    colonnes: list[str],
    parametres: dict,
    modele,
) -> dict:
    """Tout ce qui relie le modele a la configuration qui l'a produit.

    Un fichier de modele seul est inexploitable six mois plus tard : on ignore
    sur quelle periode il a appris, avec quelles variables et dans quel ordre.
    Ces metadonnees sont ce qui rend le modele **rattachable sans ambiguite** a
    son protocole — et ce qui permettra, a l'evaluation finale, de verifier que
    la matrice de test porte exactement les memes 47 colonnes.
    """
    dates = pd.to_datetime(df[COLONNE_DATE])
    return {
        "date_entrainement": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "maille": MAILLE,
        "periode_entrainement": {
            "debut": dates.min().date().isoformat(),
            "fin": dates.max().date().isoformat(),
            "n_jours": int(dates.dt.normalize().nunique()),
            "n_lignes": int(len(df)),
        },
        "test_scelle": {
            "date_debut_test": str(config["decoupage"]["date_debut_test"]),
            "test_ouvert": False,
            "garde_fou": "run_final.verifier_hors_test — aucune ligne >= date_debut_test",
        },
        "perimetre_entrainement": lgbm.perimetre_de_la_maille(config, MAILLE),
        "produits": sorted(df["produit"].astype(str).unique()),
        "n_produits": int(df["produit"].nunique()),
        "features": list(colonnes),
        "n_features": len(colonnes),
        "features_categorielles": lgbm.colonnes_categorielles(df, config),
        "objective": OBJECTIVE,
        "metric": METRIC,
        "num_iterations": int(
            config.get("modele_final", {}).get("num_iterations", NUM_ITERATIONS)
        ),
        "arbres_construits": int(modele.num_trees()),
        "early_stopping": False,
        "validation_terminale": False,
        "hyperparametres": {c: _json_sur(v) for c, v in sorted(parametres.items())},
        "reproductibilite": {
            "seed": int(config["modele_lgbm"]["seed"]),
            "random_state": int(config["modelisation"]["random_state"]),
            "source_variables": str(config["chemins"]["features"][MAILLE]),
            "source_configuration": "config/config.yaml",
            "section_configuration": "modele_final (D-065)",
            "commande": "python -m src.models.run_final --je-confirme-entrainement-final",
        },
        "justification_num_iterations": (
            "Choisi a l'etape 10 sur les 11 fenetres du backtesting glissant "
            "(reports/iterations_finales_10.md, critere du regret moyen minimal). "
            "Le modele final s'entraine sur tout le developpement, sans fenetre "
            "de validation terminale et sans arret anticipe."
        ),
    }


def _json_sur(valeur):
    """Rend une valeur serialisable en JSON, sans la denaturer."""
    if isinstance(valeur, (np.integer,)):
        return int(valeur)
    if isinstance(valeur, (np.floating,)):
        return float(valeur)
    if isinstance(valeur, (list, tuple)):
        return [_json_sur(v) for v in valeur]
    return valeur


def chemins_sortie(config: dict) -> tuple[Path, Path]:
    """Emplacements du modele final et de ses metadonnees, declares en config."""
    bloc = config.get("modele_final", {})
    return (
        Path(bloc.get("chemin_modele", CHEMIN_MODELE)),
        Path(bloc.get("chemin_metadonnees", CHEMIN_METADONNEES)),
    )


def sauvegarder(
    resultat: ResultatFinal,
    chemin_modele: Path = CHEMIN_MODELE,
    chemin_metadonnees: Path = CHEMIN_METADONNEES,
) -> tuple[Path, Path]:
    """Ecrit le modele et ses metadonnees cote a cote.

    Le modele est ecrit au format texte natif de LightGBM plutot qu'en pickle :
    il reste lisible et rechargeable sans dependre de la version de Python ni de
    celle de pandas.

    Le nombre d'iterations sauvegarde est celui **reellement construit**, lu sur
    le booster : figer :data:`NUM_ITERATIONS` ici masquerait une troncature au
    lieu de la reveler — or c'est exactement ce que `entrainer_final` verifie.
    """
    chemin_modele.parent.mkdir(parents=True, exist_ok=True)
    resultat.modele.save_model(
        str(chemin_modele), num_iteration=resultat.modele.num_trees(),
    )

    chemin_metadonnees.parent.mkdir(parents=True, exist_ok=True)
    chemin_metadonnees.write_text(
        json.dumps(resultat.metadonnees, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info("Modele final ecrit : %s", chemin_modele)
    logger.info("Metadonnees ecrites : %s", chemin_metadonnees)
    return chemin_modele, chemin_metadonnees


def predire(
    modele, df: pd.DataFrame, features: list[str], config: dict | None = None,
) -> np.ndarray:
    """Prevision du modele final sur un jeu portant les memes variables.

    Les variables sont selectionnees **par nom et dans l'ordre des metadonnees**,
    pas dans l'ordre du DataFrame recu : c'est ce qui protege d'un jeu de
    service dont les colonnes auraient ete reordonnees.
    """
    verifier_features(features, config=config)
    manquantes = [f for f in features if f not in df.columns]
    if manquantes:
        raise ValueError(
            f"Variables absentes du jeu a predire : {manquantes}. Le modele final "
            f"attend exactement les {len(features)} variables de son entrainement."
        )
    return modele.predict(lgbm._matrice(df, features))


# --- Fixture synthetique --------------------------------------------------------


def fixture_synthetique(
    config: dict,
    n_jours: int = 40,
    date_debut: str = "2025-01-01",
    graine: int = 42,
) -> pd.DataFrame:
    """Petit panel synthetique portant EXACTEMENT le schema du jeu 15 min.

    Sert a valider le pipeline **techniquement**, sans toucher aux 503 jours
    reels et sans approcher le test.

    LES LIBELLES SONT SYNTHETIQUES, ET C'EST VOLONTAIRE
    ----------------------------------------------------
    Les 13 vrais libelles n'existent **ni dans ``config.yaml`` ni dans le code** :
    ``maille_prevision.par_produit`` ne nomme que les 33 produits deportes a
    l'heure ou au jour, et les 13 autres tombent sur ``defaut: "15min"``. Les
    recopier ici creerait la duplication que D-065 refuse ; les lire dans le
    Parquet coupleraient la fixture aux donnees reelles.

    La fixture emet donc des libelles factices. Le controle de perimetre s'y
    exerce **pleinement** : ces noms sont inconnus de ``par_produit``, donc
    servis a 15 minutes par ``defaut`` — exactement le mecanisme qui designe les
    13 vrais produits. Un libelle deporte a une autre maille (``Virement recu``)
    est bien rejete, comme le verifient les tests.

    Le contenu numerique n'a aucune valeur metier — il n'est la que pour que
    LightGBM ait de quoi construire des arbres. Ce qui compte est le **schema** :
    memes noms de colonnes, memes types, memes categorielles.
    """
    rng = np.random.default_rng(graine)

    attendus = int(
        config.get("modele_final", {}).get("n_produits_attendus", N_PRODUITS_ATTENDUS)
    )
    produits = [f"produit_15min_{rang:02d}" for rang in range(1, attendus + 1)]
    deportes = [p for p in produits if maille_du_produit(config, p) != MAILLE]
    if deportes:  # pragma: no cover - impossible tant que `defaut` vaut 15min
        raise ValueError(
            f"La fixture emet des libelles que la configuration ne sert pas a "
            f"{MAILLE} : {deportes}. Verifier 'maille_prevision.defaut'."
        )

    slots = np.arange(1, config["grille"]["slots_par_jour"] + 1)
    jours = pd.date_range(date_debut, periods=n_jours, freq="D")

    index = pd.MultiIndex.from_product(
        [produits, jours, slots], names=["produit", "jour", "slot"],
    )
    df = index.to_frame(index=False)
    n = len(df)

    df["date"] = df["jour"] + pd.to_timedelta((df["slot"] - 1) * 15, unit="m")
    df = df.drop(columns="jour")
    df["heure"] = df["date"].dt.hour

    df["creneau"] = df["slot"]
    df["jour_semaine"] = df["date"].dt.dayofweek
    df["est_weekend"] = (df["jour_semaine"] >= 5).astype("int8")
    df["est_dimanche"] = (df["jour_semaine"] == 6).astype("int8")
    df["jour_du_mois"] = df["date"].dt.day
    df["mois"] = df["date"].dt.month
    df["jours_depuis_debut_mois"] = df["jour_du_mois"] - 1
    df["jours_avant_fin_mois"] = df["date"].dt.days_in_month - df["jour_du_mois"]
    df["creneau_sin"] = np.sin(2 * np.pi * df["creneau"] / 96)
    df["creneau_cos"] = np.cos(2 * np.pi * df["creneau"] / 96)
    df["jour_semaine_sin"] = np.sin(2 * np.pi * df["jour_semaine"] / 7)
    df["jour_semaine_cos"] = np.cos(2 * np.pi * df["jour_semaine"] / 7)

    for colonne in (
        "est_ramadan", "derniere_semaine_ramadan", "est_aid_fitr", "est_aid_adha",
        "ferie_effet_fort", "ferie_effet_modere", "ferie_effet_nul", "est_ferie",
        "est_veille_ferie", "est_lendemain_ferie", "est_veille_pont",
    ):
        df[colonne] = rng.integers(0, 2, n).astype("int8")
    df["jour_de_ramadan"] = rng.integers(0, 30, n).astype("int16")
    df["part_de_ramadan"] = rng.random(n).astype("float32")
    df["distance_aid_fitr"] = rng.integers(-90, 90, n).astype("int16")
    df["distance_aid_adha"] = rng.integers(-90, 90, n).astype("int16")
    df["jours_depuis_bascule"] = rng.integers(0, 200, n).astype("int16")
    df["regime_tarifaire"] = rng.choice(["r1", "r2"], n)

    # Intensite grossierement realiste : creuse la nuit, pleine en journee.
    intensite = 3.0 * np.exp(-((df["creneau"] - 55) ** 2) / (2 * 18.0 ** 2)) + 0.05
    df["nb_transactions"] = rng.poisson(intensite).astype("float64")

    df = df.sort_values(["produit", "date"], kind="mergesort").reset_index(drop=True)

    # Decalages et fenetres glissantes : shift(1) AVANT rolling, et par produit.
    # C'est la fuite la plus frequente sur ce projet ; la fixture doit respecter
    # le contrat, sans quoi elle ne testerait pas le pipeline qu'on livre.
    par_produit = df.groupby("produit", observed=True)["nb_transactions"]
    for decalage in (1, 2, 3, 4, 96, 672, 1344):
        df[f"lag_{decalage}"] = par_produit.shift(decalage).astype("float32")
    for fenetre in (4, 24, 96, 672):
        decale = par_produit.shift(1)
        groupes = decale.groupby(df["produit"], observed=True)
        df[f"moy_{fenetre}"] = groupes.rolling(fenetre, min_periods=1).mean().reset_index(level=0, drop=True).astype("float32")
        df[f"ect_{fenetre}"] = groupes.rolling(fenetre, min_periods=2).std().reset_index(level=0, drop=True).astype("float32")
    for nom, fenetre in (("moy_meme_creneau_7j", 7), ("moy_meme_creneau_28j", 28)):
        cle = df["produit"].astype(str) + "|" + df["creneau"].astype(str)
        decale = df.groupby(cle, observed=True)["nb_transactions"].shift(1)
        df[nom] = (
            decale.groupby(cle, observed=True)
            .rolling(fenetre, min_periods=1).mean()
            .reset_index(level=0, drop=True).astype("float32")
        )

    # Marqueurs du schema reel : ils doivent EXISTER pour que le pipeline
    # demontre qu'il les exclut.
    df["dans_perimetre"] = True
    df["donnee_suspecte"] = False
    df["echantillon"] = "developpement"
    df["actif_en_test"] = True

    # Ordre de colonnes identique a celui du jeu reel : `colonnes_explicatives`
    # rend les colonnes dans l'ordre du DataFrame, et l'ordre des 47 variables
    # fait partie du contrat verifie par `verifier_features`.
    ordre = [
        "date", "produit", "slot", "nb_transactions", "dans_perimetre",
        "donnee_suspecte", "heure", *FEATURES_ATTENDUES[1:], "echantillon",
        "actif_en_test",
    ]
    return df[[c for c in ordre if c in df.columns]]


def valider_pipeline(config: dict | None = None, n_jours: int = 40) -> dict:
    """Execute le pipeline COMPLET sur la fixture synthetique.

    C'est la validation technique de l'etape 11 : elle demontre que le pipeline
    tourne de bout en bout — perimetre, variables, entrainement, metadonnees,
    prevision — **sans jamais toucher aux donnees reelles ni au test**.

    Returns
    -------
    dict
        Un rapport de validation : effectifs, arbres construits, controles passes.
    """
    config = config or load_config()
    fixer_graines(config)

    df = fixture_synthetique(config, n_jours=n_jours)
    verifier_hors_test(config, df, "fixture synthetique")

    travail = preparer(config, df)
    resultat = entrainer_final(config, travail)
    previsions = predire(resultat.modele, travail, resultat.features)

    return {
        "lignes": int(len(travail)),
        "produits": int(travail["produit"].nunique()),
        "features": len(resultat.features),
        "arbres": int(resultat.modele.num_trees()),
        "previsions": int(len(previsions)),
        "objective": resultat.metadonnees["objective"],
        "num_iterations": resultat.metadonnees["num_iterations"],
        "early_stopping": resultat.metadonnees["early_stopping"],
        "somme_previsions": float(np.sum(previsions)),
    }


# --- Orchestration --------------------------------------------------------------


def main(je_confirme_entrainement_final: bool = False, n_jours_fixture: int = 40) -> dict:
    """Point d'entree.

    Sans ``je_confirme_entrainement_final``, seule la **validation technique sur
    fixture** est executee. L'entrainement final sur les 503 jours reels exige
    une confirmation explicite : il produit le modele qui sera evalue sur le
    test scelle, et ne doit jamais partir par inadvertance.
    """
    config = load_config()
    fixer_graines(config)

    if not je_confirme_entrainement_final:
        rapport = valider_pipeline(config, n_jours=n_jours_fixture)
        logger.info(
            "PIPELINE FINAL VALIDE SUR FIXTURE — aucun entrainement reel lance.\n%s",
            json.dumps(rapport, indent=2, ensure_ascii=False),
        )
        return rapport

    final = verifier_coherence_declarative(config)
    logger.warning(
        "ENTRAINEMENT FINAL REEL — maille %s, %d iterations",
        final["maille"], final["num_iterations"],
    )
    developpement = charger_developpement(config)
    travail = preparer(config, developpement)
    resultat = entrainer_final(config, travail)
    chemins = sauvegarder(resultat, *chemins_sortie(config))

    logger.info(
        "Modele final entraine : %d lignes, %d produits, %d variables, %d arbres",
        resultat.metadonnees["periode_entrainement"]["n_lignes"],
        resultat.metadonnees["n_produits"],
        resultat.metadonnees["n_features"],
        resultat.metadonnees["arbres_construits"],
    )
    return {"metadonnees": resultat.metadonnees, "chemins": [str(c) for c in chemins]}


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-8s %(name)s — %(message)s",
    )
    parser = argparse.ArgumentParser(
        description=(
            "Pipeline final 15 minutes. Sans --je-confirme-entrainement-final, "
            "seule la validation technique sur fixture synthetique est executee."
        ),
    )
    parser.add_argument(
        "--je-confirme-entrainement-final",
        action="store_true",
        help=(
            "Lance l'entrainement REEL sur les 503 jours de developpement. "
            "La verbosite est deliberee : ce drapeau doit etre penible a taper "
            "par inadvertance."
        ),
    )
    parser.add_argument(
        "--jours-fixture", type=int, default=40,
        help="Nombre de jours de la fixture synthetique (defaut : 40).",
    )
    args = parser.parse_args()
    main(args.je_confirme_entrainement_final, args.jours_fixture)
