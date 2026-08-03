"""Chargement et validation de la configuration centrale du projet.

Tous les modules du projet lisent la configuration via ``load_config`` plutot
que de dupliquer des constantes en dur dans le code. Le fichier de reference
est ``config/config.yaml``.
"""

from pathlib import Path

import yaml

# Cles de premier niveau obligatoires dans config/config.yaml
_CLES_OBLIGATOIRES = [
    "donnees",
    "grille",
    "features",
    "modelisation",
    "metriques",
    "mlflow",
]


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
    KeyError
        Si une cle obligatoire de premier niveau est absente.
    """
    chemin_config = Path(chemin)
    if not chemin_config.exists():
        raise FileNotFoundError(
            f"Fichier de configuration introuvable : {chemin_config.resolve()}"
        )

    with open(chemin_config, encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if not isinstance(config, dict):
        raise ValueError(f"Le fichier {chemin} ne contient pas un dictionnaire YAML valide.")

    manquantes = [cle for cle in _CLES_OBLIGATOIRES if cle not in config]
    if manquantes:
        raise KeyError(
            f"Cles obligatoires absentes de {chemin} : {manquantes}. "
            f"Cles attendues : {_CLES_OBLIGATOIRES}"
        )

    return config
