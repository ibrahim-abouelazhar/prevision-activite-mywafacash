"""Chargement et validation de la configuration centrale du projet.

Tous les modules du projet lisent la configuration via ``load_config`` plutot
que de dupliquer des constantes en dur dans le code. Le fichier de reference
est ``config/config.yaml`` (cahier des charges, section 6).

Ce module expose egalement ``fixer_graines``, point d'application unique des
graines aleatoires (CDC 7.2 : « une re-execution produit des chiffres
identiques a ceux du rapport »).
"""

from __future__ import annotations

import logging
import os
import random
from pathlib import Path

import numpy as np
import yaml

logger = logging.getLogger(__name__)

# Mailles de modelisation autorisees (note de cadrage 4.2).
MAILLES = ("15min", "heure", "jour")

# Hyperparametres issus de l'optimisation Optuna (etape 7). Ils vivent dans un
# fichier SEPARE, et non dans config/config.yaml : ce dernier est ecrit a la main
# et documente par ses commentaires, qu'une reecriture par `yaml.dump` detruirait
# integralement. Un fichier genere ne doit jamais partager le support d'un
# fichier redige. L'absence du fichier n'est pas une erreur — il n'existe qu'une
# fois l'etape 7 passee.
CHEMIN_HYPERPARAMETRES_OPTIMISES = "config/hyperparametres_optimises.yaml"

# Champs obligatoires de chaque entree de anomalies.periodes_suspectes.
_CHAMPS_PERIODE_SUSPECTE = ("date", "slot_debut", "slot_fin", "produits", "motif")

# Strategies de validation a origine glissante admises (etape 6a.2).
STRATEGIES_VALIDATION = ("fenetre_extensible", "fenetre_glissante")

# Noms des cinq baselines du protocole d'evaluation (note de synthese 8.1).
BASELINES = (
    "zero",
    "persistance",
    "naif_saisonnier",
    "moyenne_mobile_4s",
    "lissage_exponentiel",
)

# Cles de premier niveau obligatoires dans config/config.yaml
_CLES_OBLIGATOIRES = [
    "donnees",
    "perimetre",
    "grille",
    "anomalies",
    "chemins",
    "eda",
    "maille_prevision",
    "features",
    "modelisation",
    "modele_lgbm",
    "modele_final",
    "decoupage",
    "baselines",
    "metriques",
    "mlflow",
]

# Cles imbriquees obligatoires, sous la forme "section.cle".
# Toute absence ici casserait silencieusement l'agregation ou la
# reproductibilite : on prefere une erreur explicite au demarrage.
_CLES_IMBRIQUEES_OBLIGATOIRES = [
    "donnees.fichier_source",
    "donnees.separateur",
    "donnees.encoding",
    "donnees.chunksize",
    "donnees.date_debut",
    "donnees.date_fin",
    "donnees.format_date",
    "donnees.inclure_montant",
    "donnees.colonnes",
    "perimetre.filtrer_a_l_agregation",
    "perimetre.seuil_min_lignes_produit",
    "grille.slots_par_jour",
    "anomalies.periodes_suspectes",
    "chemins.panel_parquet",
    "chemins.diagnostic_produits",
    "chemins.resultats_baselines",
    "chemins.predictions_baselines",
    "chemins.resultats_modele_6b",
    "chemins.predictions_modele_6b",
    "modele_lgbm.objective",
    "modele_lgbm.num_boost_round",
    "modele_lgbm.early_stopping_rounds",
    "modele_lgbm.seed",
    "modele_lgbm.perimetre_entrainement",
    "modele_lgbm.produits_batch",
    "modele_lgbm.colonnes_exclues",
    "modele_lgbm.colonnes_categorielles",
    "modele_final.maille",
    "modele_final.num_iterations",
    "modele_final.early_stopping",
    "modele_final.objective",
    "modele_final.metric",
    "modele_final.n_produits_attendus",
    "modele_final.n_features_attendues",
    "maille_prevision.defaut",
    "maille_prevision.par_produit",
    "features.lags_slots",
    "features.rolling_windows",
    "modelisation.random_state",
    "modelisation.optuna_seed",
    "modelisation.split_train_test_date",
    "modelisation.objectif",
    "decoupage.date_debut_test",
    "decoupage.validation",
    "baselines.liste",
    "baselines.lissage_exponentiel",
    "baselines.regle_occurrence_masquee",
    "metriques.principale",
    "metriques.fallback",
    "metriques.secondaires",
    "metriques.baseline_de_reference",
    "metriques.periode_saisonniere",
    "metriques.cycles_moyenne_mobile",
    "metriques.seuil_denominateur_instable",
    "mlflow.tracking_uri",
    "mlflow.experiment_name",
]

# Cles obligatoires du sous-dictionnaire donnees.colonnes (schema source).
_COLONNES_OBLIGATOIRES = ["reference", "date", "carte", "produit", "montant"]


def load_config(chemin: str = "config/config.yaml") -> dict:
    """Charge le fichier YAML de configuration et valide sa structure.

    Parameters
    ----------
    chemin : str
        Chemin vers le fichier de configuration (relatif a la racine du projet).

    Returns
    -------
    dict
        La configuration complete sous forme de dictionnaire.

    Raises
    ------
    FileNotFoundError
        Si le fichier de configuration n'existe pas.
    ValueError
        Si le fichier ne contient pas un dictionnaire YAML valide.
    KeyError
        Si une cle obligatoire (de premier niveau ou imbriquee) est absente.
    """
    chemin_config = Path(chemin)
    if not chemin_config.exists():
        raise FileNotFoundError(
            f"Fichier de configuration introuvable : {chemin_config.resolve()}. "
            f"Le projet attend un fichier YAML a l'emplacement '{chemin}'."
        )

    with open(chemin_config, encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if not isinstance(config, dict):
        # ValueError et non TypeError : le defaut porte sur le CONTENU d'un
        # fichier de configuration, pas sur un argument mal type passe a la
        # fonction. L'appelant n'a rien fait de mal, le fichier est invalide.
        raise ValueError(  # noqa: TRY004
            f"Le fichier {chemin} ne contient pas un dictionnaire YAML valide "
            f"(type obtenu : {type(config).__name__})."
        )

    manquantes = [cle for cle in _CLES_OBLIGATOIRES if cle not in config]
    if manquantes:
        raise KeyError(
            f"Cles de premier niveau absentes de {chemin} : {manquantes}. "
            f"Cles attendues : {_CLES_OBLIGATOIRES}"
        )

    _valider_cles_imbriquees(config, chemin)
    _valider_colonnes_source(config, chemin)
    _valider_dictionnaires_par_maille(config, chemin)
    _valider_maille_prevision(config, chemin)
    _valider_periodes_suspectes(config, chemin)
    _valider_decoupage(config, chemin)
    _valider_baselines(config, chemin)
    _valider_perimetre_entrainement(config, chemin)
    _valider_modele_final(config, chemin)
    if "modele_final_heure" in config:
        _valider_modele_final(config, chemin, section="modele_final_heure")

    config["hyperparametres_optimises"] = _charger_hyperparametres_optimises()

    logger.debug("Configuration chargee depuis %s", chemin_config.resolve())
    return config


def _charger_hyperparametres_optimises(
    chemin: str = CHEMIN_HYPERPARAMETRES_OPTIMISES,
) -> dict:
    """Lit le fichier annexe des hyperparametres optimises, s'il existe.

    Retourne un dictionnaire indexe par maille, vide si le fichier est absent —
    ce qui est le cas normal avant l'etape 7. On ne leve donc pas : la
    configuration reste utilisable avec les hyperparametres figes.
    """
    fichier = Path(chemin)
    if not fichier.exists():
        return {}

    with open(fichier, encoding="utf-8") as f:
        contenu = yaml.safe_load(f) or {}

    if not isinstance(contenu, dict):
        raise ValueError(  # noqa: TRY004 - defaut de contenu du fichier YAML
            f"{chemin} ne contient pas un dictionnaire YAML indexe par maille "
            f"(type obtenu : {type(contenu).__name__})."
        )
    inconnues = [m for m in contenu if m not in MAILLES]
    if inconnues:
        raise ValueError(
            f"Mailles inconnues dans {chemin} : {inconnues}. "
            f"Valeurs admises : {list(MAILLES)}"
        )
    return contenu


def hyperparametres_optimises(config: dict, maille: str) -> dict:
    """Hyperparametres retenus par Optuna pour une maille, ou ``{}``.

    **Ils ne sont pas appliques automatiquement.** L'etape 7 a mesure leur apport
    a +0,06 % a 15 minutes et +0,49 % a l'heure — en deca de la dispersion
    inter-plis. Les substituer aux valeurs figees de ``modele_lgbm`` changerait
    les chiffres de toutes les sessions anterieures pour un gain nul ; c'est un
    arbitrage de l'etape 8, pas un effet de bord du chargement (D-061).
    """
    return dict((config.get("hyperparametres_optimises") or {}).get(maille, {}))


def _valider_dictionnaires_par_maille(config: dict, chemin: str) -> None:
    """``lags_slots`` et ``rolling_windows`` sont indexes par MAILLE.

    Une maille absente ne leverait rien au chargement mais produirait un
    ``KeyError`` au milieu de la construction des variables, ou pire, une liste
    vide silencieusement acceptee. On exige donc les trois mailles, chacune avec
    au moins une valeur.
    """
    for cle in ("lags_slots", "rolling_windows"):
        valeur = config["features"][cle]
        if not isinstance(valeur, dict):
            # ValueError et non TypeError : le defaut porte sur le CONTENU du
            # fichier de configuration, pas sur un argument mal type.
            raise ValueError(  # noqa: TRY004
                f"'features.{cle}' doit etre un dictionnaire indexe par maille dans "
                f"{chemin} (type obtenu : {type(valeur).__name__}). "
                f"Mailles attendues : {list(MAILLES)}"
            )
        manquantes = [m for m in MAILLES if m not in valeur]
        if manquantes:
            raise KeyError(
                f"Mailles absentes de 'features.{cle}' dans {chemin} : {manquantes}. "
                f"Les trois mailles {list(MAILLES)} doivent etre renseignees."
            )
        vides = [m for m in MAILLES if not valeur[m]]
        if vides:
            raise ValueError(
                f"'features.{cle}' est vide pour les mailles {vides} dans {chemin}. "
                "Une liste vide priverait le modele de toute variable de cette famille."
            )


def _valider_maille_prevision(config: dict, chemin: str) -> None:
    """Valide ``maille_prevision`` : defaut et affectations par produit."""
    bloc = config["maille_prevision"]
    defaut = bloc["defaut"]
    if defaut not in MAILLES:
        raise ValueError(
            f"'maille_prevision.defaut' vaut {defaut!r} dans {chemin}, "
            f"valeurs admises : {list(MAILLES)}"
        )

    par_produit = bloc["par_produit"] or {}
    if not isinstance(par_produit, dict):
        raise ValueError(  # noqa: TRY004 - defaut de contenu du fichier YAML
            f"'maille_prevision.par_produit' doit etre un dictionnaire dans {chemin} "
            f"(type obtenu : {type(par_produit).__name__})."
        )
    invalides = {p: m for p, m in par_produit.items() if m not in MAILLES}
    if invalides:
        raise ValueError(
            f"Mailles invalides dans 'maille_prevision.par_produit' de {chemin} : "
            f"{invalides}. Valeurs admises : {list(MAILLES)}"
        )


def _valider_periodes_suspectes(config: dict, chemin: str) -> None:
    """Valide le schema de chaque entree de ``anomalies.periodes_suspectes``.

    Une entree malformee ne se manifesterait qu'au moment du masquage, bien
    apres le chargement — et un masque qui ne s'applique pas laisse un incident
    technique dans les donnees d'entrainement sans qu'aucune erreur ne le signale.
    """
    slots_par_jour = config["grille"]["slots_par_jour"]
    for numero, entree in enumerate(config["anomalies"]["periodes_suspectes"], start=1):
        contexte = f"anomalies.periodes_suspectes[{numero}] dans {chemin}"
        if not isinstance(entree, dict):
            raise ValueError(  # noqa: TRY004 - defaut de contenu du fichier YAML
                f"{contexte} : chaque entree doit etre un dictionnaire de champs "
                f"{list(_CHAMPS_PERIODE_SUSPECTE)} (type obtenu : {type(entree).__name__})."
            )
        manquants = [c for c in _CHAMPS_PERIODE_SUSPECTE if c not in entree]
        if manquants:
            raise KeyError(f"{contexte} : champs absents {manquants}.")

        debut, fin = entree["slot_debut"], entree["slot_fin"]
        if not (1 <= debut <= slots_par_jour and 1 <= fin <= slots_par_jour):
            raise ValueError(
                f"{contexte} : creneaux {debut}-{fin} hors de la plage "
                f"[1, {slots_par_jour}]."
            )
        if debut > fin:
            raise ValueError(f"{contexte} : slot_debut ({debut}) > slot_fin ({fin}).")

        produits = entree["produits"]
        if not isinstance(produits, list) or not produits:
            raise ValueError(
                f"{contexte} : 'produits' doit etre une liste non vide "
                "(['*'] pour un incident plateforme)."
            )
        if not str(entree["motif"]).strip():
            raise ValueError(
                f"{contexte} : 'motif' ne peut pas etre vide — chaque masque doit "
                "porter sa justification."
            )


def _valider_decoupage(config: dict, chemin: str) -> None:
    """Valide le bloc ``decoupage`` et son accord avec ``modelisation``.

    Deux cles portent la meme date de debut de test : ``decoupage.date_debut_test``
    et l'ancienne ``modelisation.split_train_test_date``, lue par la construction
    des variables (etape 5). **Elles doivent coincider.** Deux sources de verite
    divergentes produiraient des jeux de variables et des plis de validation
    decales l'un par rapport a l'autre, sans qu'aucune erreur ne se leve.
    """
    bloc = config["decoupage"]
    date_test = str(bloc["date_debut_test"])
    date_etape5 = str(config["modelisation"]["split_train_test_date"])
    if date_test != date_etape5:
        raise ValueError(
            f"Incoherence dans {chemin} : 'decoupage.date_debut_test' vaut "
            f"{date_test!r} alors que 'modelisation.split_train_test_date' vaut "
            f"{date_etape5!r}. Les deux cles designent la meme frontiere ; des "
            "valeurs divergentes decaleraient les plis par rapport aux variables."
        )

    validation = bloc["validation"]
    if not isinstance(validation, dict):
        raise ValueError(  # noqa: TRY004 - defaut de contenu du fichier YAML
            f"'decoupage.validation' doit etre un dictionnaire dans {chemin} "
            f"(type obtenu : {type(validation).__name__})."
        )
    manquantes = [c for c in ("n_plis", "duree_pli_jours", "strategie") if c not in validation]
    if manquantes:
        raise KeyError(f"Cles absentes de 'decoupage.validation' dans {chemin} : {manquantes}.")

    for cle in ("n_plis", "duree_pli_jours"):
        if not isinstance(validation[cle], int) or validation[cle] < 1:
            raise ValueError(
                f"'decoupage.validation.{cle}' doit etre un entier strictement "
                f"positif dans {chemin} (valeur obtenue : {validation[cle]!r})."
            )
    if validation["strategie"] not in STRATEGIES_VALIDATION:
        raise ValueError(
            f"'decoupage.validation.strategie' vaut {validation['strategie']!r} dans "
            f"{chemin}, valeurs admises : {list(STRATEGIES_VALIDATION)}"
        )


def _valider_baselines(config: dict, chemin: str) -> None:
    """Valide le bloc ``baselines`` et les parametres de metriques associes."""
    liste = config["baselines"]["liste"]
    inconnues = [b for b in liste if b not in BASELINES]
    if inconnues:
        raise ValueError(
            f"Baselines inconnues dans {chemin} : {inconnues}. "
            f"Valeurs admises : {list(BASELINES)}"
        )
    alphas = config["baselines"]["lissage_exponentiel"].get("alphas")
    if not alphas or not all(0 < float(a) <= 1 for a in alphas):
        raise ValueError(
            f"'baselines.lissage_exponentiel.alphas' doit etre une liste non vide de "
            f"valeurs dans ]0, 1] dans {chemin} (valeur obtenue : {alphas!r})."
        )

    # La periode saisonniere conditionne le naif, le denominateur du MASE et la
    # moyenne mobile : une maille absente ferait echouer l'evaluation entiere.
    periodes = config["metriques"]["periode_saisonniere"]
    manquantes = [m for m in MAILLES if m not in (periodes or {})]
    if manquantes:
        raise KeyError(
            f"Mailles absentes de 'metriques.periode_saisonniere' dans {chemin} : "
            f"{manquantes}. Les trois mailles {list(MAILLES)} sont requises."
        )


def _valider_perimetre_entrainement(config: dict, chemin: str) -> None:
    """Valide ``modele_lgbm.perimetre_entrainement`` et ``produits_batch``.

    Le perimetre est declare **par maille** : il vaut ``produits_servis`` a
    15 minutes et a l'heure (D-059, qui remplace D-050) et ``tous_produits`` au
    jour, ou le batch est legitimement servi (D-005). Une maille absente ne
    leverait rien au chargement mais produirait un ``KeyError`` au milieu d'un
    entrainement de plusieurs minutes.
    """
    from src.models.lightgbm_model import PERIMETRES

    declare = config["modele_lgbm"]["perimetre_entrainement"]
    valeurs = declare.values() if isinstance(declare, dict) else [declare]
    if isinstance(declare, dict):
        manquantes = [m for m in MAILLES if m not in declare]
        if manquantes:
            raise KeyError(
                f"Mailles absentes de 'modele_lgbm.perimetre_entrainement' dans "
                f"{chemin} : {manquantes}."
            )
    invalides = [v for v in valeurs if v not in PERIMETRES]
    if invalides:
        raise ValueError(
            f"Perimetres inconnus dans {chemin} : {invalides}. "
            f"Valeurs admises : {list(PERIMETRES)}"
        )

    batch = config["modele_lgbm"].get("produits_batch")
    if "tous_sauf_batch" in valeurs and not batch:
        raise ValueError(
            f"'modele_lgbm.produits_batch' est vide dans {chemin} alors qu'une "
            "maille demande 'tous_sauf_batch' : le filtre ne retirerait rien et "
            "le modele divergerait sans qu'aucune erreur ne se leve."
        )


def _valider_modele_final(config: dict, chemin: str, section: str = "modele_final") -> None:
    """Valide un bloc de modele final (etape 11, D-065 ; etape 13, D-067).

    ``section`` designe le bloc controle : ``modele_final`` pour le modele A a
    15 minutes, ``modele_final_heure`` pour le modele C a l'heure. Les deux
    obeissent **aux memes regles** — c'est la raison d'etre du parametre : un
    second validateur recopie divergerait du premier, et le modele C serait alors
    moins bien protege que le modele A sans que rien ne le signale.

    Cette section decrit un entrainement **sans validation** : ``num_iterations``
    y est un nombre d'iterations FIXE, et non un plafond que l'arret anticipe
    viendrait tronquer. Trois controles, chacun ferme une derive silencieuse :

    1. ``num_iterations`` entier strictement positif — une valeur nulle ou
       negative donnerait un modele a zero arbre, qui predit une constante sans
       lever la moindre erreur ;
    2. ``early_stopping`` doit valoir ``false`` — l'entrainement final n'a aucun
       jeu de validation ; un arret anticipe y serait sans objet ou, pire,
       tronquerait le booster sous le nombre d'iterations decide ;
    3. la maille du modele final doit etre une maille connue, et son perimetre
       d'entrainement doit valoir ``produits_servis`` — c'est ce qui garantit
       que les 13 produits se deduisent de ``maille_prevision`` sans qu'aucune
       liste ne soit dupliquee (D-065).
    """
    bloc = config[section]
    if not isinstance(bloc, dict):
        raise ValueError(  # noqa: TRY004 - defaut de contenu du fichier YAML
            f"{section!r} doit etre un dictionnaire dans {chemin} "
            f"(type obtenu : {type(bloc).__name__})."
        )

    iterations = bloc["num_iterations"]
    if not isinstance(iterations, int) or isinstance(iterations, bool) or iterations < 1:
        raise ValueError(
            f"'{section}.num_iterations' doit etre un entier strictement "
            f"positif dans {chemin} (valeur obtenue : {iterations!r}). "
            "L'entrainement final n'a pas de validation : cette valeur est le "
            "nombre d'iterations REEL, pas un plafond."
        )

    if bloc["early_stopping"] is not False:
        raise ValueError(
            f"'{section}.early_stopping' vaut {bloc['early_stopping']!r} dans "
            f"{chemin}, or l'entrainement final n'a AUCUN jeu de validation. Un "
            "arret anticipe y serait sans objet, ou tronquerait le booster sous "
            f"les {iterations} iterations decidees au backtesting (D-065, D-067)."
        )

    maille = bloc["maille"]
    if maille not in MAILLES:
        raise ValueError(
            f"'{section}.maille' vaut {maille!r} dans {chemin}, "
            f"valeurs admises : {list(MAILLES)}"
        )

    for cle in ("n_produits_attendus", "n_features_attendues"):
        valeur = bloc[cle]
        if not isinstance(valeur, int) or isinstance(valeur, bool) or valeur < 1:
            raise ValueError(
                f"'{section}.{cle}' doit etre un entier strictement positif "
                f"dans {chemin} (valeur obtenue : {valeur!r})."
            )

    # Le perimetre du modele final n'est pas declare dans `modele_final` : il est
    # lu dans `modele_lgbm.perimetre_entrainement`, source unique. Encore
    # faut-il qu'il vaille `produits_servis` a cette maille, sans quoi les
    # 13 produits ne se deduiraient plus de `maille_prevision`.
    declare = config["modele_lgbm"]["perimetre_entrainement"]
    perimetre = declare[maille] if isinstance(declare, dict) else declare
    if perimetre != "produits_servis":
        raise ValueError(
            f"Incoherence dans {chemin} : le modele final travaille a la maille "
            f"{maille!r}, dont le perimetre d'entrainement vaut {perimetre!r} et "
            "non 'produits_servis'. Les produits servis a cette maille ne se "
            "deduiraient plus de 'maille_prevision', et le perimetre du modele "
            "final ne serait plus celui du backtesting qui l'a valide (D-059, "
            "D-063, D-065)."
        )


def parametres_modele_final(config: dict) -> dict:
    """Configuration du modele final, sous forme normalisee (D-065).

    Les hyperparametres d'apprentissage ne sont **pas** inclus : ils vivent dans
    ``modele_lgbm`` et sont lus par :func:`lightgbm_model.parametres_lgbm`. Ce
    bloc ne porte que ce qui DIFFERE d'un entrainement avec validation.
    """
    bloc = config["modele_final"]
    return {
        "maille": str(bloc["maille"]),
        "num_iterations": int(bloc["num_iterations"]),
        "early_stopping": bool(bloc["early_stopping"]),
        "objective": str(bloc["objective"]),
        "metric": str(bloc["metric"]),
        "n_produits_attendus": int(bloc["n_produits_attendus"]),
        "n_features_attendues": int(bloc["n_features_attendues"]),
        "chemin_modele": str(bloc.get("chemin_modele", "models/final_15min.txt")),
        "chemin_metadonnees": str(
            bloc.get("chemin_metadonnees", "models/final_15min_metadonnees.json")
        ),
    }


def parametres_modele_final_heure(config: dict) -> dict:
    """Configuration du modele final HORAIRE — modele C (D-067).

    Strict pendant de :func:`parametres_modele_final`, sur la section
    ``modele_final_heure``. Les deux blocs sont **disjoints** : lire l'un pour
    l'autre donnerait 1100 iterations et 47 variables au modele C, qui n'en a ni
    l'une ni l'autre. Comme pour A, les hyperparametres d'apprentissage ne sont
    pas inclus : ils vivent dans ``modele_lgbm``.
    """
    bloc = config["modele_final_heure"]
    return {
        "maille": str(bloc["maille"]),
        "num_iterations": int(bloc["num_iterations"]),
        "early_stopping": bool(bloc["early_stopping"]),
        "objective": str(bloc["objective"]),
        "metric": str(bloc["metric"]),
        "n_produits_attendus": int(bloc["n_produits_attendus"]),
        "n_features_attendues": int(bloc["n_features_attendues"]),
        "chemin_modele": str(bloc.get("chemin_modele", "models/final_heure.txt")),
        "chemin_metadonnees": str(
            bloc.get("chemin_metadonnees", "models/final_heure_metadonnees.json")
        ),
    }


def produits_de_la_maille(config: dict, maille: str, produits: list[str]) -> list[str]:
    """Produits SERVIS a une maille, parmi ceux presents dans les donnees.

    Source unique de verite du perimetre : la liste se **deduit** de
    ``maille_prevision`` via :func:`maille_du_produit`, elle n'est enumeree nulle
    part. Les 13 produits de la maille 15 minutes ne sont d'ailleurs pas nommes
    dans ``maille_prevision.par_produit`` — ce bloc ne liste que les produits
    deportes a l'heure ou au jour, et les autres tombent sur ``defaut``.
    """
    return sorted({p for p in map(str, produits) if maille_du_produit(config, p) == maille})


def parametres_validation(config: dict) -> dict:
    """Parametres de validation a origine glissante, sous forme normalisee."""
    validation = config["decoupage"]["validation"]
    return {
        "n_plis": int(validation["n_plis"]),
        "duree_pli_jours": int(validation["duree_pli_jours"]),
        "strategie": str(validation["strategie"]),
        "date_debut_test": str(config["decoupage"]["date_debut_test"]),
    }


def periode_saisonniere(config: dict, maille: str) -> int:
    """Nombre de periodes d'un cycle hebdomadaire, a la maille donnee."""
    return int(config["metriques"]["periode_saisonniere"][maille])


def maille_du_produit(config: dict, produit: str) -> str:
    """Maille de modelisation d'un produit, avec repli sur ``defaut``."""
    bloc = config["maille_prevision"]
    return (bloc["par_produit"] or {}).get(produit, bloc["defaut"])


def periodes_suspectes_du_produit(config: dict, produit: str) -> list[dict]:
    """Entrees de ``periodes_suspectes`` s'appliquant a un produit donne.

    Une entree portant ``["*"]`` concerne tous les produits ; les autres ne
    concernent que ceux qu'elles nomment.
    """
    return [
        entree
        for entree in config["anomalies"]["periodes_suspectes"]
        if "*" in entree["produits"] or produit in entree["produits"]
    ]


def _valider_cles_imbriquees(config: dict, chemin: str) -> None:
    """Verifie la presence de chaque cle 'section.cle' obligatoire."""
    absentes = []
    for cle_pointee in _CLES_IMBRIQUEES_OBLIGATOIRES:
        section, cle = cle_pointee.split(".", 1)
        bloc = config.get(section)
        if not isinstance(bloc, dict) or cle not in bloc:
            absentes.append(cle_pointee)

    if absentes:
        raise KeyError(
            f"Cles de configuration absentes de {chemin} : {absentes}. "
            "Chacune est requise : voir config/config.yaml pour le gabarit complet."
        )


def _valider_colonnes_source(config: dict, chemin: str) -> None:
    """Verifie que le schema source (donnees.colonnes) est complet."""
    colonnes = config["donnees"]["colonnes"]
    if not isinstance(colonnes, dict):
        # Meme raison qu'au-dessus : defaut de contenu du fichier YAML.
        raise ValueError(  # noqa: TRY004
            f"'donnees.colonnes' doit etre un dictionnaire dans {chemin} "
            f"(type obtenu : {type(colonnes).__name__})."
        )

    absentes = [cle for cle in _COLONNES_OBLIGATOIRES if cle not in colonnes]
    if absentes:
        raise KeyError(
            f"Roles de colonnes absents de 'donnees.colonnes' dans {chemin} : "
            f"{absentes}. Roles attendus : {_COLONNES_OBLIGATOIRES}"
        )


def fixer_graines(config: dict) -> int:
    """Applique de facon centralisee les graines aleatoires de la configuration.

    Point d'entree UNIQUE de la reproductibilite (plan de travail 2.4,
    CDC 7.2). Toute etape produisant des chiffres publies (agregation,
    entrainement, tuning) doit appeler cette fonction au demarrage plutot que
    de fixer une graine localement.

    Applique ``modelisation.random_state`` a ``random``, ``numpy`` et a la
    variable d'environnement ``PYTHONHASHSEED``. ``modelisation.optuna_seed``
    n'est pas applique ici (il est passe explicitement a l'echantillonneur
    Optuna a l'etape 8.3) mais sa presence est validee au chargement.

    Parameters
    ----------
    config : dict
        Configuration chargee par :func:`load_config`.

    Returns
    -------
    int
        La graine appliquee (``modelisation.random_state``).
    """
    graine = int(config["modelisation"]["random_state"])

    os.environ["PYTHONHASHSEED"] = str(graine)
    random.seed(graine)
    np.random.seed(graine)

    logger.info(
        "Graines fixees : random_state=%s (random, numpy, PYTHONHASHSEED), "
        "optuna_seed=%s (applique a l'echantillonneur Optuna)",
        graine,
        config["modelisation"]["optuna_seed"],
    )
    return graine
