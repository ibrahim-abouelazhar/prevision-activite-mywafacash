"""Utilitaires de tracking MLflow (experiences, runs, artefacts).

Role (cahier des charges section 5 — plan de travail 2.3) : centraliser
l'initialisation de MLflow a partir de ``config/config.yaml``
(``mlflow.tracking_uri`` et ``mlflow.experiment_name``), afin que toutes les
familles de modeles soient comparees dans un referentiel UNIQUE.

Etat : SQUELETTE. Aucun run n'est cree a ce stade — la premiere modelisation
intervient a l'etape 6 du plan de travail. Seule l'initialisation est
implementee ici, pour que la configuration soit deja verrouillee et testable.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


def initialiser_mlflow(config: dict) -> Any:
    """Configure MLflow depuis la configuration centrale et renvoie le module.

    Lit ``mlflow.tracking_uri`` (par defaut ``file:./mlruns``, stockage local)
    et ``mlflow.experiment_name``. L'experience est creee si elle n'existe pas.

    L'import de ``mlflow`` est fait DANS la fonction, et non en tete de module :
    l'agregation et la preparation des donnees (etapes 1 a 3) n'ont aucune
    raison de payer le cout d'import d'MLflow.

    Parameters
    ----------
    config : dict
        Configuration chargee par ``src.config_loader.load_config``.

    Returns
    -------
    module
        Le module ``mlflow`` configure, pret pour ``mlflow.start_run()``.

    Raises
    ------
    ImportError
        Si mlflow n'est pas installe (voir requirements.txt).
    """
    try:
        import mlflow
    except ImportError as erreur:  # pragma: no cover - depend de l'environnement
        raise ImportError(
            "mlflow n'est pas installe. Voir requirements.txt : `pip install mlflow`."
        ) from erreur

    tracking_uri = config["mlflow"]["tracking_uri"]
    experiment_name = config["mlflow"]["experiment_name"]

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    logger.info(
        "MLflow initialise | tracking_uri=%s | experiment=%s", tracking_uri, experiment_name
    )
    return mlflow


def parametres_de_run(config: dict) -> dict:
    """Parametres de cadrage a journaliser au demarrage de chaque run.

    Rend tracable, dans MLflow, le contexte de donnees d'un entrainement :
    periode, granularite, perimetre et graines. Sans cela, deux runs aux
    metriques differentes ne seraient pas comparables.
    """
    return {
        "date_debut": config["donnees"]["date_debut"],
        "date_fin": config["donnees"]["date_fin"],
        "slots_par_jour": config["grille"]["slots_par_jour"],
        "seuil_min_lignes_produit": config["perimetre"]["seuil_min_lignes_produit"],
        "filtrer_a_l_agregation": config["perimetre"]["filtrer_a_l_agregation"],
        "inclure_montant": config["donnees"]["inclure_montant"],
        "random_state": config["modelisation"]["random_state"],
        "optuna_seed": config["modelisation"]["optuna_seed"],
        "nb_periodes_suspectes": len(config["anomalies"]["periodes_suspectes"]),
    }
