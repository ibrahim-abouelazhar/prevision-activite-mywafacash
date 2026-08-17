"""Pipeline d'entrainement du MODELE FINAL HORAIRE — modele C (etape 13).

    python -m src.models.run_final_heure --je-confirme-entrainement-final

CE MODULE N'ENTRAINE RIEN SANS CONFIRMATION EXPLICITE
------------------------------------------------------
Comme :mod:`src.models.run_final`, le point d'entree CLI refuse de s'executer
sans ``--je-confirme-entrainement-final``. La validation technique se fait sur
une **fixture synthetique** (:func:`fixture_synthetique_heure`), jamais sur les
503 jours reels.

POURQUOI UN MODULE SEPARE, ET NON UNE OPTION DE ``run_final``
--------------------------------------------------------------
``run_final`` porte le modele A, **FINAL et gele** : son artefact a ete evalue
sur le test scelle, et ses garde-fous (47 variables, 13 produits, 1100
iterations) sont verrouilles par ``tests/test_run_final.py``, qui inspecte
jusqu'au TEXTE du module. Y ajouter un mode « heure » reviendrait a rendre
parametrable ce qui protege un modele deja livre — et le garde-fou de A
cesserait d'etre un invariant pour devenir une valeur par defaut.

Les deux modeles gardent donc chacun leur garde-fou :

+---------------------+---------------------------+---------------------------+
|                     | Modele A                  | Modele C                  |
+=====================+===========================+===========================+
| Module              | ``run_final``             | ``run_final_heure``       |
| Section config      | ``modele_final``          | ``modele_final_heure``    |
| Maille              | 15 minutes                | heure                     |
| Produits            | 13                        | **5**                     |
| Variables           | 47                        | **43**                    |
| ``num_iterations``  | 1100                      | **300**                   |
| Artefact            | ``models/final_15min.txt``| ``models/final_heure.txt``|
+---------------------+---------------------------+---------------------------+

Ce qui est **partage** l'est par appel de fonction, jamais par recopie :
:func:`run_final.verifier_hors_test` est le garde-fou du test scelle des deux
modeles, et les fonctions de ``lightgbm_model`` (perimetre, categorielles,
matrice) sont communes. Seul ce qui DIFFERE est redefini ici.

CE QUE LE MODELE C EST
-----------------------
Un LightGBM **global multi-produits** a la maille **heure**, entraine sur tout
le developpement (jusqu'au 2026-05-17), restreint aux **5 produits servis** a
cette maille, sur les **43 variables** du jeu horaire.

+-------------------------+------------------------------------------------+
| ``objective``           | ``poisson``                                    |
| ``num_iterations``      | **300**, FIXE                                  |
| ``metric``              | ``l1`` (D-064)                                 |
| Arret anticipe          | **AUCUN**                                      |
| Perimetre               | ``produits_servis`` (D-059)                    |
| Graine                  | 42                                             |
+-------------------------+------------------------------------------------+

POURQUOI 300, ET AUCUNE VALIDATION TERMINALE
----------------------------------------------
300 a ete choisi par le backtesting horaire preparatoire sur les **4 plis
officiels** (``reports/audit_modele_A_preparation_C.md`` §C3), sous la **regle
pre-enregistree du modele A** : regret moyen minimal sur ``mae_projet``. Regret
moyen 0,176 %, regret max 0,615 %. Aucune regle nouvelle n'a ete inventee pour C,
et le chiffre n'a jamais ete ajuste apres observation d'un resultat de test.

LE TEST RESTE SCELLE
--------------------
Ce module **n'appelle jamais** ``data_preparation.charger_test``, et n'a aucun
chemin de code qui charge le test « pour verifier ».
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.config_loader import fixer_graines, load_config, maille_du_produit
from src.models import data_preparation as prep
from src.models import lightgbm_model as lgbm
from src.models import run_final as rf

logger = logging.getLogger(__name__)

MAILLE = "heure"

# CES CONSTANTES SONT DES REPLIS, PAS LA SOURCE DE VERITE — meme regle que pour
# le modele A. La configuration vit dans `config.yaml`, section
# `modele_final_heure` (D-067), et `verifier_configuration` refuse de lancer quoi
# que ce soit si les deux divergent.
NUM_ITERATIONS = 300
OBJECTIVE = "poisson"
METRIC = "l1"

N_PRODUITS_ATTENDUS = 5
N_FEATURES_ATTENDUES = 43

# La liste des 5 produits n'est enumeree NULLE PART, ni ici ni dans config.yaml :
# ils sont les produits que `maille_prevision` sert a l'heure. Seul l'EFFECTIF
# est controle — voir `verifier_perimetre_heure`.

# Les 43 variables, dans l'ordre exact ou `colonnes_explicatives` les rend sur le
# jeu HORAIRE. Cet ordre DIFFERE de celui du jeu 15 minutes des la 2e position
# (`creneau` avant `jour_semaine`) : c'est l'ordre des colonnes du Parquet, et il
# fait partie du contrat — LightGBM stocke ses variables par position.
#
# La difference avec les 47 de A n'est pas un sous-ensemble : les decalages et
# les fenetres glissantes sont definis EN PAS DE LA MAILLE
# (`features.lags_slots["heure"] = [1, 24, 168]`,
# `features.rolling_windows["heure"] = [3, 12, 24, 168]`). `lag_24` et `lag_168`
# y jouent le role de `lag_96` et `lag_672` a 15 minutes — la correspondance est
# fonctionnelle, jamais nominale.
FEATURES_ATTENDUES_HEURE: tuple[str, ...] = (
    "produit",
    "creneau",
    "creneau_sin",
    "creneau_cos",
    "jour_semaine",
    "jour_semaine_sin",
    "jour_semaine_cos",
    "est_weekend",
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
    "lag_24",
    "lag_168",
    "moy_3",
    "ect_3",
    "moy_12",
    "ect_12",
    "moy_24",
    "ect_24",
    "moy_168",
    "ect_168",
    "moy_meme_creneau_7j",
    "moy_meme_creneau_28j",
)

# Les deux categorielles natives, dans l'ordre de `colonnes_categorielles`.
CATEGORIELLES_ATTENDUES: tuple[str, ...] = ("produit", "regime_tarifaire")

# Colonnes interdites dans X. Les memes que pour A — c'est le schema du panel
# qui les impose, pas la maille. Reutilisees par reference, sans recopie : si
# l'exigence de l'etape 11 evolue, elle evolue pour les deux modeles.
COLONNES_INTERDITES = rf.COLONNES_INTERDITES
PREFIXES_INTERDITS = rf.PREFIXES_INTERDITS

CHEMIN_MODELE = Path("models/final_heure.txt")
CHEMIN_METADONNEES = Path("models/final_heure_metadonnees.json")

COLONNE_CIBLE = rf.COLONNE_CIBLE
COLONNE_DATE = rf.COLONNE_DATE

# Le garde-fou du test scelle est COMMUN aux deux modeles : c'est le meme
# controle, sur la meme frontiere de date. Alias, pas copie.
verifier_hors_test = rf.verifier_hors_test


# --- Garde-fous -----------------------------------------------------------------


def verifier_perimetre_heure(config: dict, df: pd.DataFrame) -> list[str]:
    """Verifie que seuls les 5 produits servis a l'heure sont presents.

    Pendant exact de :func:`run_final.verifier_perimetre`, a la maille horaire.
    **Aucune liste de produits n'est ecrite ici ni dans ``config.yaml``** :
    l'appartenance se decide produit par produit via :func:`maille_du_produit`,
    et seul l'EFFECTIF attendu est confronte a
    ``modele_final_heure.n_produits_attendus``.

    Raises
    ------
    ValueError
        Si un produit n'est pas servi a l'heure, ou si le compte differe.
    """
    attendus = int(
        config.get("modele_final_heure", {}).get(
            "n_produits_attendus", N_PRODUITS_ATTENDUS
        )
    )
    presents = sorted(df["produit"].astype(str).unique())

    etrangers = [p for p in presents if maille_du_produit(config, p) != MAILLE]
    if etrangers:
        raise ValueError(
            f"Perimetre viole : {len(etrangers)} produit(s) ne sont pas servis a "
            f"la maille {MAILLE} et n'ont rien a faire dans l'entrainement final "
            f"du modele C : {etrangers}. Le perimetre retenu est "
            "'produits_servis' (D-059)."
        )
    if len(presents) != attendus:
        raise ValueError(
            f"Perimetre viole : {len(presents)} produit(s) au lieu des "
            f"{attendus} attendus a la maille {MAILLE} : {presents}. "
            "Une divergence de perimetre doit etre signalee, jamais corrigee en "
            "silence — verifier 'maille_prevision' et "
            "'modele_final_heure.n_produits_attendus'."
        )
    return presents


def verifier_features_heure(
    colonnes: list[str], *, ordre_strict: bool = True, config: dict | None = None,
) -> None:
    """Verifie que les variables sont exactement les 43 du jeu horaire.

    Strict pendant de :func:`run_final.verifier_features`, sur
    :data:`FEATURES_ATTENDUES_HEURE`. Les deux garde-fous coexistent et
    contrôlent chacun leur modele : **celui de A n'est ni remplace ni
    parametre**, parce qu'il protege un artefact deja livre.

    Quatre controles, du plus grossier au plus fin :

    1. aucune colonne interdite (cible, ``date``, ``slot``, ``heure``,
       marqueurs) ;
    2. aucun prefixe interdit — les ``pred_*`` des baselines ;
    3. exactement ``modele_final_heure.n_features_attendues`` variables (43) ;
    4. memes NOMS, et meme ORDRE si ``ordre_strict``.

    Le controle 4 n'est pas un exces de zele, et il est **plus critique encore
    ici que pour A** : les deux modeles partagent 30 noms de variables sur leurs
    30 premieres positions mais **pas leur ordre** — `creneau` est en 2e position
    a l'heure et en 4e a 15 minutes. Un jeu horaire servi dans l'ordre 15 minutes
    passerait le controle des noms et predirait faux sans lever d'erreur.

    Raises
    ------
    ValueError
        A la premiere divergence. **Le pipeline ne corrige rien.**
    """
    intruses = [
        c for c in colonnes
        if c in COLONNES_INTERDITES or c.startswith(PREFIXES_INTERDITS)
    ]
    if intruses:
        raise ValueError(
            f"Variables interdites dans X (modele C) : {intruses}. La cible, "
            "l'horodatage, le decoupage, les marqueurs de qualite et les "
            "previsions de baseline n'y ont pas leur place."
        )

    attendues = int(
        (config or {}).get("modele_final_heure", {}).get(
            "n_features_attendues", N_FEATURES_ATTENDUES
        )
    )
    manquantes = [f for f in FEATURES_ATTENDUES_HEURE if f not in colonnes]
    surnumeraires = [c for c in colonnes if c not in FEATURES_ATTENDUES_HEURE]

    if len(colonnes) != attendues:
        raise ValueError(
            f"DIVERGENCE DE VARIABLES (modele C) : {len(colonnes)} variables au "
            f"lieu des {attendues} du backtesting horaire.\n"
            f"  Manquantes    : {manquantes}\n"
            f"  Surnumeraires : {surnumeraires}\n"
            "Le pipeline NE CORRIGE PAS les variables : cette divergence doit "
            "etre arbitree avant tout entrainement final.\n"
            "Rappel : les 43 variables horaires ne sont PAS un sous-ensemble des "
            "47 de la maille 15 minutes — les decalages et fenetres sont definis "
            "en pas de la maille."
        )

    if set(colonnes) != set(FEATURES_ATTENDUES_HEURE):
        raise ValueError(
            "DIVERGENCE DE VARIABLES (modele C) : le compte est bon mais les noms "
            f"different de ceux du backtesting horaire.\n"
            f"  Manquantes    : {manquantes}\n"
            f"  Surnumeraires : {surnumeraires}"
        )

    if ordre_strict and tuple(colonnes) != FEATURES_ATTENDUES_HEURE:
        premieres = [
            (rang, attendue, obtenue)
            for rang, (attendue, obtenue) in enumerate(
                zip(FEATURES_ATTENDUES_HEURE, colonnes)
            )
            if attendue != obtenue
        ][:5]
        raise ValueError(
            "DIVERGENCE D'ORDRE des variables (modele C) : memes noms, ordre "
            "different de celui du backtesting horaire. LightGBM stocke ses "
            "variables par position ; un modele servi sur un autre ordre predit "
            "faux sans lever d'erreur.\n"
            f"  Premiers ecarts (rang, attendu, obtenu) : {premieres}"
        )


def verifier_categorielles(categorielles: list[str]) -> None:
    """Verifie les deux categorielles natives et leur ordre.

    ``produit`` et ``regime_tarifaire`` sont declarees dans
    ``modele_lgbm.colonnes_categorielles`` et doivent survivre a la selection des
    variables. Une categorielle perdue en route serait traitee par LightGBM comme
    une variable numerique ordonnee — les codes produit deviendraient une
    grandeur, ce qui n'a aucun sens.
    """
    if tuple(categorielles) != CATEGORIELLES_ATTENDUES:
        raise ValueError(
            f"DIVERGENCE DES CATEGORIELLES (modele C) : {categorielles} au lieu "
            f"de {list(CATEGORIELLES_ATTENDUES)}. Elles sont declarees dans "
            "'modele_lgbm.colonnes_categorielles' et doivent etre annoncees "
            "natives a LightGBM, sans encodage one-hot."
        )


def verifier_maille(config: dict) -> None:
    """Verifie que la maille declaree pour le modele C est bien ``heure``.

    Controle a part entiere : la maille commande le jeu de variables lu, les
    decalages, les fenetres et la periode saisonniere. Une maille divergente
    donnerait un modele coherent en apparence et faux en tout.
    """
    declaree = str(config.get("modele_final_heure", {}).get("maille", MAILLE))
    if declaree != MAILLE:
        raise ValueError(
            f"'modele_final_heure.maille' vaut {declaree!r}, or le modele C est "
            f"un modele a la maille {MAILLE!r}. La maille commande le jeu de "
            "variables, les decalages et les fenetres glissantes."
        )
    perimetre = lgbm.perimetre_de_la_maille(config, MAILLE)
    if perimetre != "produits_servis":
        raise ValueError(
            f"Le perimetre d'entrainement a la maille {MAILLE} vaut {perimetre!r} "
            "et non 'produits_servis'. Les 5 produits du modele C ne se "
            "deduiraient plus de 'maille_prevision' (D-059)."
        )


def verifier_coherence_declarative(config: dict) -> dict:
    """Confronte ``modele_final_heure`` de ``config.yaml`` au module (D-067).

    Meme mecanisme que pour le modele A : deux sources qui peuvent diverger sont
    un piege, et le desaccord leve au lieu de se resoudre en silence.
    """
    from src.config_loader import parametres_modele_final_heure

    declare = parametres_modele_final_heure(config)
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
        cle: {"config.yaml": declare[cle], "run_final_heure.py": valeur}
        for cle, valeur in module.items()
        if declare[cle] != valeur
    }
    if ecarts:
        raise ValueError(
            "DIVERGENCE entre la configuration declarative et le module : "
            f"{ecarts}. La section 'modele_final_heure' de config.yaml et les "
            "constantes de src/models/run_final_heure.py doivent dire la meme "
            "chose (D-067). Aucun entrainement final n'est lance tant qu'elles "
            "se contredisent."
        )
    return declare


def verifier_configuration(config: dict) -> dict:
    """Constate que la configuration du modele C est celle qui a ete decidee.

    Le controle porte sur le dictionnaire **reellement transmis a LightGBM**.
    Les hyperparametres d'apprentissage attendus sont ceux de ``modele_lgbm``,
    identiques a ceux du modele A : c'est voulu, D-061 ayant ecarte les valeurs
    Optuna (+0,49 % a l'heure, sous la dispersion inter-plis).
    """
    verifier_coherence_declarative(config)
    verifier_maille(config)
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
            "La configuration finale du modele C s'ecarte de celle qui a ete "
            f"validee au backtesting horaire (obtenu, attendu) : {ecarts}. "
            "Aucun entrainement final n'est lance sur une configuration "
            "divergente."
        )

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


# --- Configuration ---------------------------------------------------------------


def config_finale(config: dict) -> dict:
    """Copie de la configuration portant la configuration du modele C.

    ``config.yaml`` n'est **ni reecrit ni modifie**. La copie porte quatre
    ajustements, et rien d'autre : ``metric``, ``objective``,
    ``num_boost_round: 300`` et ``early_stopping_rounds: 0``. Les
    hyperparametres d'apprentissage viennent inchanges de ``modele_lgbm``.

    ``config/hyperparametres_optimises.yaml`` n'est pas lu (D-061).
    """
    bloc = config.get("modele_final_heure", {})
    finale = copy.deepcopy(config)
    finale["modele_lgbm"]["metric"] = bloc.get("metric", METRIC)
    finale["modele_lgbm"]["objective"] = bloc.get("objective", OBJECTIVE)
    finale["modele_lgbm"]["num_boost_round"] = int(
        bloc.get("num_iterations", NUM_ITERATIONS)
    )
    finale["modele_lgbm"]["early_stopping_rounds"] = 0
    return finale


def parametres_finaux(config: dict) -> dict:
    """Hyperparametres transmis a LightGBM pour l'entrainement final horaire."""
    return lgbm.parametres_lgbm(config_finale(config), MAILLE)


# --- Donnees ---------------------------------------------------------------------


def charger_developpement(config: dict) -> pd.DataFrame:
    """Charge le jeu de variables HORAIRE et le restreint au DEVELOPPEMENT.

    Deux barrieres successives, volontairement redondantes :
    ``decouper_developpement`` filtre sur ``date < date_debut_test``, puis
    :func:`verifier_hors_test` constate que le filtre a bien opere.
    ``charger_test`` n'est jamais appele.
    """
    df = prep.charger_variables(config, MAILLE)
    developpement = prep.decouper_developpement(config, df)
    verifier_hors_test(config, developpement, "jeu de developpement (modele C)")
    return developpement


def preparer(config: dict, df: pd.DataFrame) -> pd.DataFrame:
    """Applique le perimetre, retire les cibles inconnues, type les categorielles.

    Trois operations, dans cet ordre : garde-fou du test, perimetre
    ``produits_servis`` (5 produits), cibles inconnues ecartees. Les ``NA`` de
    VARIABLE restent — LightGBM les gere nativement, et ils ne sont **jamais**
    remplaces par zero (D-007).
    """
    verifier_hors_test(config, df, "preparation du jeu final (modele C)")

    travail = lgbm.filtrer_perimetre_entrainement(df, config, MAILLE)
    verifier_perimetre_heure(config, travail)

    avant = len(travail)
    travail = travail[travail[COLONNE_CIBLE].notna()]
    logger.info(
        "Cibles inconnues ecartees : %d lignes sur %d (%.2f %%)",
        avant - len(travail), avant, 100 * (avant - len(travail)) / max(avant, 1),
    )

    return lgbm.preparer_categorielles(travail, config)


def construire_xy(
    config: dict, df: pd.DataFrame
) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Construit X et y, apres verification integrale des 43 variables."""
    colonnes = lgbm.colonnes_explicatives(df, config)
    verifier_features_heure(colonnes, config=config)

    X = lgbm._matrice(df, colonnes)
    y = df[COLONNE_CIBLE].astype("float64")

    if y.isna().any():
        raise ValueError(
            f"{int(y.isna().sum())} cible(s) inconnue(s) dans y. Elles auraient du "
            "etre ecartees par `preparer` : le modele ne doit jamais apprendre sur "
            "une valeur qu'on ne connait pas."
        )
    return X, y, colonnes


# --- Entrainement ----------------------------------------------------------------


def entrainer_final(config: dict, df: pd.DataFrame) -> rf.ResultatFinal:
    """Entraine le modele C : 300 iterations, sans validation, sans arret.

    ``valid_sets`` est **vide** et aucun callback d'arret n'est pose : le booster
    construit exactement :data:`NUM_ITERATIONS` arbres.

    Reutilise :class:`run_final.ResultatFinal` — c'est le meme contrat de sortie
    (modele, metadonnees, features), et le dupliquer n'apporterait rien.
    """
    import lightgbm as lgb

    verifier_hors_test(config, df, "entrainement final (modele C)")
    parametres = verifier_configuration(config)
    iterations = int(
        config.get("modele_final_heure", {}).get("num_iterations", NUM_ITERATIONS)
    )

    X, y, colonnes = construire_xy(config, df)
    categorielles = lgbm.colonnes_categorielles(df, config)
    verifier_categorielles(categorielles)

    jeu = lgb.Dataset(
        X,
        label=y,
        categorical_feature=categorielles,
        free_raw_data=False,
    )

    logger.info(
        "Entrainement final MODELE C : %d lignes, %d variables, %d produits, "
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
            f"Le modele C compte {arbres} arbres au lieu de {iterations}. "
            "Un arret anticipe ou une troncature s'est glissee dans "
            "l'entrainement ; le modele ne correspond plus au protocole."
        )

    metadonnees = construire_metadonnees(config, df, colonnes, parametres, modele)
    return rf.ResultatFinal(modele=modele, metadonnees=metadonnees, features=colonnes)


# --- Metadonnees ------------------------------------------------------------------


def construire_metadonnees(
    config: dict,
    df: pd.DataFrame,
    colonnes: list[str],
    parametres: dict,
    modele,
) -> dict:
    """Tout ce qui relie le modele C a la configuration qui l'a produit.

    Le SHA-256 n'est pas calcule ici : il porte sur le FICHIER ecrit, qui n'existe
    pas encore. Il est ajoute par :func:`sauvegarder`, apres ecriture — un
    condensat calcule sur autre chose que le fichier livre ne prouverait rien.
    """
    dates = pd.to_datetime(df[COLONNE_DATE])
    return {
        "modele": "C",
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
            "statut": "TEST SCELLE NON OUVERT",
            "garde_fou": (
                "run_final.verifier_hors_test — aucune ligne >= date_debut_test"
            ),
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
            config.get("modele_final_heure", {}).get("num_iterations", NUM_ITERATIONS)
        ),
        "arbres_construits": int(modele.num_trees()),
        "early_stopping": False,
        "validation_terminale": False,
        "hyperparametres": {c: rf._json_sur(v) for c, v in sorted(parametres.items())},
        "reproductibilite": {
            "seed": int(config["modele_lgbm"]["seed"]),
            "random_state": int(config["modelisation"]["random_state"]),
            "source_variables": str(config["chemins"]["features"][MAILLE]),
            "source_configuration": "config/config.yaml",
            "section_configuration": "modele_final_heure (D-067)",
            "commande": (
                "python -m src.models.run_final_heure "
                "--je-confirme-entrainement-final"
            ),
        },
        "justification_num_iterations": (
            "Choisi par le backtesting horaire preparatoire sur les 4 plis "
            "officiels (reports/audit_modele_A_preparation_C.md §C3), sous la "
            "regle pre-enregistree du modele A : regret moyen minimal sur "
            "mae_projet (moyenne non ponderee par produit, D-026). Regret moyen "
            "0,176 %, regret max 0,615 %. Le modele final s'entraine sur tout le "
            "developpement, sans fenetre de validation terminale et sans arret "
            "anticipe."
        ),
    }


def sha256_fichier(chemin: Path) -> str:
    """Condensat SHA-256 du fichier, lu par blocs.

    C'est la preuve de gel de l'artefact : le condensat est publie dans le
    rapport AVANT l'ouverture du test, et devra etre identique apres. Un modele
    reentraine, meme a graine egale, produirait un fichier different — l'en-tete
    de LightGBM porte des informations d'execution.
    """
    condensat = hashlib.sha256()
    with open(chemin, "rb") as fichier:
        for bloc in iter(lambda: fichier.read(1 << 20), b""):
            condensat.update(bloc)
    return condensat.hexdigest()


def chemins_sortie(config: dict) -> tuple[Path, Path]:
    """Emplacements du modele C et de ses metadonnees, declares en config."""
    bloc = config.get("modele_final_heure", {})
    return (
        Path(bloc.get("chemin_modele", CHEMIN_MODELE)),
        Path(bloc.get("chemin_metadonnees", CHEMIN_METADONNEES)),
    )


def sauvegarder(
    resultat: rf.ResultatFinal,
    chemin_modele: Path = CHEMIN_MODELE,
    chemin_metadonnees: Path = CHEMIN_METADONNEES,
) -> tuple[Path, Path, str]:
    """Ecrit le modele, calcule son SHA-256, puis ecrit les metadonnees.

    **L'ordre est essentiel** : le condensat porte sur le fichier livre, il ne
    peut donc etre calcule qu'apres son ecriture ; et il doit figurer dans les
    metadonnees, qui sont donc ecrites en dernier.

    Returns
    -------
    tuple[Path, Path, str]
        Chemin du modele, chemin des metadonnees, et SHA-256 de l'artefact.
    """
    chemin_modele.parent.mkdir(parents=True, exist_ok=True)
    resultat.modele.save_model(
        str(chemin_modele), num_iteration=resultat.modele.num_trees(),
    )

    condensat = sha256_fichier(chemin_modele)
    metadonnees = dict(resultat.metadonnees)
    metadonnees["artefact"] = {
        "chemin": str(chemin_modele).replace("\\", "/"),
        "sha256": condensat,
        "octets": int(chemin_modele.stat().st_size),
        "format": "texte natif LightGBM (save_model)",
        "gel": (
            "Condensat calcule sur le fichier livre, AVANT toute ouverture du "
            "test scelle. Il doit etre identique apres l'evaluation finale."
        ),
    }

    chemin_metadonnees.parent.mkdir(parents=True, exist_ok=True)
    chemin_metadonnees.write_text(
        json.dumps(metadonnees, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info("Modele C ecrit : %s (SHA-256 %s)", chemin_modele, condensat)
    logger.info("Metadonnees ecrites : %s", chemin_metadonnees)
    return chemin_modele, chemin_metadonnees, condensat


def predire(
    modele, df: pd.DataFrame, features: list[str], config: dict | None = None,
) -> np.ndarray:
    """Prevision du modele C sur un jeu portant les memes variables.

    Les variables sont selectionnees **par nom et dans l'ordre des metadonnees**,
    pas dans l'ordre du DataFrame recu.
    """
    verifier_features_heure(features, config=config)
    manquantes = [f for f in features if f not in df.columns]
    if manquantes:
        raise ValueError(
            f"Variables absentes du jeu a predire : {manquantes}. Le modele C "
            f"attend exactement les {len(features)} variables de son entrainement."
        )
    return modele.predict(lgbm._matrice(df, features))


# --- Fixture synthetique ----------------------------------------------------------


def fixture_synthetique_heure(
    config: dict,
    n_jours: int = 60,
    date_debut: str = "2025-01-01",
    graine: int = 42,
) -> pd.DataFrame:
    """Petit panel synthetique portant EXACTEMENT le schema du jeu horaire.

    Sert a valider le pipeline **techniquement**, sans toucher aux donnees
    reelles et sans approcher le test.

    **Les libelles sont les vrais**, contrairement a la fixture 15 minutes — et
    la raison est structurelle : les 5 produits horaires sont **nommes** dans
    ``maille_prevision.par_produit`` (les 13 de A, eux, tombent sur ``defaut``).
    Les lire depuis la configuration n'est donc pas une duplication : c'est
    interroger la source unique de verite, exactement comme le fait le pipeline.
    """
    rng = np.random.default_rng(graine)

    par_produit = config["maille_prevision"]["par_produit"] or {}
    produits = sorted(p for p, m in par_produit.items() if m == MAILLE)
    attendus = int(
        config.get("modele_final_heure", {}).get(
            "n_produits_attendus", N_PRODUITS_ATTENDUS
        )
    )
    if len(produits) != attendus:
        raise ValueError(
            f"La configuration sert {len(produits)} produits a la maille "
            f"{MAILLE} ({produits}), et non les {attendus} attendus."
        )

    heures = np.arange(0, 24)
    jours = pd.date_range(date_debut, periods=n_jours, freq="D")

    index = pd.MultiIndex.from_product(
        [produits, jours, heures], names=["produit", "jour", "creneau"],
    )
    df = index.to_frame(index=False)
    n = len(df)

    df["date"] = df["jour"] + pd.to_timedelta(df["creneau"], unit="h")
    df = df.drop(columns="jour")
    df["heure"] = df["creneau"]

    df["jour_semaine"] = df["date"].dt.dayofweek
    df["est_weekend"] = (df["jour_semaine"] >= 5).astype("int8")
    df["est_dimanche"] = (df["jour_semaine"] == 6).astype("int8")
    df["jour_du_mois"] = df["date"].dt.day
    df["mois"] = df["date"].dt.month
    df["jours_depuis_debut_mois"] = df["jour_du_mois"] - 1
    df["jours_avant_fin_mois"] = df["date"].dt.days_in_month - df["jour_du_mois"]
    df["creneau_sin"] = np.sin(2 * np.pi * df["creneau"] / 24)
    df["creneau_cos"] = np.cos(2 * np.pi * df["creneau"] / 24)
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

    intensite = 2.0 * np.exp(-((df["creneau"] - 13) ** 2) / (2 * 4.0 ** 2)) + 0.05
    df["nb_transactions"] = rng.poisson(intensite).astype("float64")

    df = df.sort_values(["produit", "date"], kind="mergesort").reset_index(drop=True)

    # Decalages et fenetres HORAIRES : shift(1) AVANT rolling, et par produit.
    serie = df.groupby("produit", observed=True)["nb_transactions"]
    for decalage in config["features"]["lags_slots"][MAILLE]:
        df[f"lag_{decalage}"] = serie.shift(decalage).astype("float32")
    for fenetre in config["features"]["rolling_windows"][MAILLE]:
        decale = serie.shift(1)
        groupes = decale.groupby(df["produit"], observed=True)
        df[f"moy_{fenetre}"] = (
            groupes.rolling(fenetre, min_periods=1).mean()
            .reset_index(level=0, drop=True).astype("float32")
        )
        df[f"ect_{fenetre}"] = (
            groupes.rolling(fenetre, min_periods=2).std()
            .reset_index(level=0, drop=True).astype("float32")
        )
    for nom, fenetre in (("moy_meme_creneau_7j", 7), ("moy_meme_creneau_28j", 28)):
        cle = df["produit"].astype(str) + "|" + df["creneau"].astype(str)
        decale = df.groupby(cle, observed=True)["nb_transactions"].shift(1)
        df[nom] = (
            decale.groupby(cle, observed=True)
            .rolling(fenetre, min_periods=1).mean()
            .reset_index(level=0, drop=True).astype("float32")
        )

    df["dans_perimetre"] = True
    df["donnee_suspecte"] = False
    df["echantillon"] = "developpement"
    df["actif_en_test"] = True

    # Ordre de colonnes identique a celui du jeu horaire reel : l'ordre des
    # 43 variables fait partie du contrat verifie par `verifier_features_heure`.
    ordre = [
        "date", "produit", "nb_transactions", "dans_perimetre", "donnee_suspecte",
        "heure", *FEATURES_ATTENDUES_HEURE[1:], "echantillon", "actif_en_test",
    ]
    return df[[c for c in ordre if c in df.columns]]


def valider_pipeline(config: dict | None = None, n_jours: int = 60) -> dict:
    """Execute le pipeline COMPLET du modele C sur la fixture synthetique.

    Validation technique : elle demontre que le pipeline tourne de bout en bout —
    perimetre, variables, entrainement, metadonnees, prevision — **sans jamais
    toucher aux donnees reelles ni au test**.
    """
    config = config or load_config()
    fixer_graines(config)

    df = fixture_synthetique_heure(config, n_jours=n_jours)
    verifier_hors_test(config, df, "fixture synthetique (modele C)")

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


# --- Orchestration ----------------------------------------------------------------


def main(je_confirme_entrainement_final: bool = False, n_jours_fixture: int = 60) -> dict:
    """Point d'entree.

    Sans ``je_confirme_entrainement_final``, seule la **validation technique sur
    fixture** est executee.
    """
    config = load_config()
    fixer_graines(config)

    if not je_confirme_entrainement_final:
        rapport = valider_pipeline(config, n_jours=n_jours_fixture)
        logger.info(
            "PIPELINE C VALIDE SUR FIXTURE — aucun entrainement reel lance.\n%s",
            json.dumps(rapport, indent=2, ensure_ascii=False),
        )
        return rapport

    final = verifier_coherence_declarative(config)
    logger.warning(
        "ENTRAINEMENT FINAL REEL — MODELE C, maille %s, %d iterations",
        final["maille"], final["num_iterations"],
    )
    developpement = charger_developpement(config)
    travail = preparer(config, developpement)
    resultat = entrainer_final(config, travail)
    chemin_modele, chemin_meta, condensat = sauvegarder(resultat, *chemins_sortie(config))

    logger.info(
        "Modele C entraine : %d lignes, %d produits, %d variables, %d arbres",
        resultat.metadonnees["periode_entrainement"]["n_lignes"],
        resultat.metadonnees["n_produits"],
        resultat.metadonnees["n_features"],
        resultat.metadonnees["arbres_construits"],
    )
    return {
        "metadonnees": resultat.metadonnees,
        "chemins": [str(chemin_modele), str(chemin_meta)],
        "sha256": condensat,
    }


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-8s %(name)s — %(message)s",
    )
    parser = argparse.ArgumentParser(
        description=(
            "Pipeline final horaire (modele C). Sans "
            "--je-confirme-entrainement-final, seule la validation technique sur "
            "fixture synthetique est executee."
        ),
    )
    parser.add_argument(
        "--je-confirme-entrainement-final",
        action="store_true",
        help=(
            "Lance l'entrainement REEL sur tout le developpement horaire. "
            "La verbosite est deliberee : ce drapeau doit etre penible a taper "
            "par inadvertance."
        ),
    )
    parser.add_argument(
        "--jours-fixture", type=int, default=60,
        help="Nombre de jours de la fixture synthetique (defaut : 60).",
    )
    args = parser.parse_args()
    main(args.je_confirme_entrainement_final, args.jours_fixture)
