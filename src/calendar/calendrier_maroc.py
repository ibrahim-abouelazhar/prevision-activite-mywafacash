"""Referentiel calendaire marocain : chargement et validation.

Role (plan de travail 1.5, CDC section 10) : lire et valider les deux fichiers
de `data/calendar/` (`feries_civils.csv`, `feries_religieux.csv`), qui partagent
le meme schema ``nom;date_debut;date_fin;type;source``.

PERIMETRE DE CE MODULE
----------------------
Chargement et validation UNIQUEMENT. Les indicateurs derives — ``est_ferie``,
``est_ramadan``, distances aux Aids, veilles et lendemains — relevent du
**feature engineering, etape 5.4** du plan de travail, et ne sont pas
implementes ici.

Le referentiel n'est pas definitif : il doit etre valide par l'encadrant a
partir d'une source officielle. Les niveaux de confiance date par date sont
documentes dans ``data/calendar/README.md``.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

# Colonnes du schema harmonise, dans l'ordre.
COLONNES_REFERENTIEL = ["nom", "date_debut", "date_fin", "type", "source"]

# Valeurs autorisees de la colonne `type`. La distinction porte a consequence
# pour la modelisation : un jour chome n'a pas le meme effet qu'une periode a
# effet comportemental.
TYPES_AUTORISES = frozenset({"ferie_chome", "periode", "evenement"})

SEPARATEUR = ";"
FORMAT_DATE = "%Y-%m-%d"


def charger_feries(chemin: str | Path, origine: str | None = None) -> pd.DataFrame:
    """Charge un fichier de referentiel et valide son schema.

    Parameters
    ----------
    chemin : str | Path
        Chemin du CSV (separateur ``;``, encodage UTF-8, sans ligne de commentaire).
    origine : str, optionnel
        Etiquette ajoutee en colonne ``origine`` (ex. ``"civil"``, ``"religieux"``).
        Par defaut, le nom du fichier sans extension.

    Returns
    -------
    pandas.DataFrame
        Colonnes ``nom``, ``date_debut``, ``date_fin`` (datetime64), ``type``,
        ``source``, ``origine``.

    Raises
    ------
    FileNotFoundError
        Si le fichier n'existe pas.
    ValueError
        Si le schema, les dates ou les valeurs de ``type`` sont invalides.
    """
    chemin = Path(chemin)
    if not chemin.exists():
        raise FileNotFoundError(
            f"Referentiel calendaire introuvable : {chemin.resolve()}. "
            "Verifiez la section 'chemins' de config/config.yaml."
        )

    table = pd.read_csv(chemin, sep=SEPARATEUR, encoding="utf-8", dtype="string")

    manquantes = [c for c in COLONNES_REFERENTIEL if c not in table.columns]
    if manquantes:
        raise ValueError(
            f"Colonnes absentes de {chemin.name} : {manquantes}. "
            f"Schema attendu : {COLONNES_REFERENTIEL}"
        )

    for colonne in ("date_debut", "date_fin"):
        parsees = pd.to_datetime(table[colonne], format=FORMAT_DATE, errors="coerce")
        invalides = table.loc[parsees.isna(), colonne].tolist()
        if invalides:
            raise ValueError(
                f"{chemin.name} : dates non conformes au format ISO {FORMAT_DATE} "
                f"dans '{colonne}' : {invalides}"
            )
        table[colonne] = parsees

    inversees = table[table["date_fin"] < table["date_debut"]]
    if len(inversees):
        raise ValueError(
            f"{chemin.name} : {len(inversees)} ligne(s) avec date_fin < date_debut : "
            f"{inversees['nom'].tolist()}"
        )

    types_inconnus = sorted(set(table["type"]) - TYPES_AUTORISES)
    if types_inconnus:
        raise ValueError(
            f"{chemin.name} : valeurs de 'type' non autorisees : {types_inconnus}. "
            f"Valeurs admises : {sorted(TYPES_AUTORISES)}"
        )

    table["origine"] = origine if origine is not None else chemin.stem
    logger.debug("Referentiel %s charge : %d lignes", chemin.name, len(table))
    return table[[*COLONNES_REFERENTIEL, "origine"]]


def charger_referentiel_calendaire(config: dict) -> pd.DataFrame:
    """Charge et concatene les deux referentiels declares dans la configuration.

    Returns
    -------
    pandas.DataFrame
        Referentiel complet, trie par ``date_debut``, avec la colonne ``origine``
        valant ``"civil"`` ou ``"religieux"``.
    """
    civils = charger_feries(config["chemins"]["feries_civils"], origine="civil")
    religieux = charger_feries(config["chemins"]["feries_religieux"], origine="religieux")

    referentiel = pd.concat([civils, religieux], ignore_index=True)
    referentiel = referentiel.sort_values("date_debut").reset_index(drop=True)

    logger.info(
        "Referentiel calendaire charge : %d evenements (%d civils, %d religieux), "
        "annees couvertes %s",
        len(referentiel),
        len(civils),
        len(religieux),
        sorted(referentiel["date_debut"].dt.year.unique()),
    )
    return referentiel


def annees_couvertes(referentiel: pd.DataFrame) -> set[int]:
    """Ensemble des annees civiles touchees par au moins un evenement.

    Une annee manquante fausserait silencieusement toutes les variables
    calendaires de l'etape 5.4 (risque identifie au CDC section 10) : cette
    fonction est le controle de couverture minimal.
    """
    annees: set[int] = set()
    for debut, fin in zip(
        referentiel["date_debut"], referentiel["date_fin"], strict=True
    ):
        annees.update(range(debut.year, fin.year + 1))
    return annees


def periode_couverte(referentiel: pd.DataFrame) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Bornes ``(premiere date, derniere date)`` du referentiel."""
    return referentiel["date_debut"].min(), referentiel["date_fin"].max()
