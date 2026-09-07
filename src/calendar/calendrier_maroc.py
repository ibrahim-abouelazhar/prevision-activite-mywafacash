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
        Si le schema, les dates ou les valeurs de ``type`` sont invalides, si un
        ``nom`` est manquant / vide / fait d'espaces seuls, ou si deux lignes
        portent le meme triplet ``(nom, date_debut, date_fin)``.

    Notes
    -----
    ``source`` reste VOLONTAIREMENT optionnelle : elle documente la provenance
    et le niveau de confiance d'une date, elle n'identifie rien. La rendre
    obligatoire refuserait un referentiel par ailleurs valide.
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

    # Le NOM est la cle d'identification de l'evenement : c'est par lui que
    # `calendar_features` reconnait le Ramadan et les deux Aids, et que
    # `classes_evenements.csv` attribue une classe d'intensite. Un evenement
    # anonyme resterait pourtant compte comme ferie (`est_ferie = 1`) et
    # tomberait dans `effet_nul` par le defaut du `.get()` — silencieusement.
    #
    # Le fichier est lu avec `dtype="string"` : un champ absent y reste `pd.NA`
    # et ne devient JAMAIS la chaine 'nan'. Les trois formes du vide sont donc
    # bien distinctes ici, et toutes refusees :
    #   `pd.NA`  champ absent, ou l'une des sentinelles de pandas
    #            ('nan', 'NaN', 'NA', 'N/A', 'null') ecrite dans la cellule ;
    #   ''       cellule presente mais vide ;
    #   '   '    espaces seuls, que `NOT NULL` ni aucun autre controle
    #            n'attraperait : ce nom est unique, non nul, de longueur non
    #            nulle, et pourtant il ne designe rien.
    manquants = table["nom"].isna()
    if manquants.any():
        raise ValueError(
            f"{chemin.name} : nom manquant sur {int(manquants.sum())} ligne(s), "
            f"aux dates {table.loc[manquants, 'date_debut'].tolist()}"
        )
    vides = table["nom"].str.strip() == ""
    if vides.any():
        raise ValueError(
            f"{chemin.name} : nom vide sur {int(vides.sum())} ligne(s), "
            f"aux dates {table.loc[vides, 'date_debut'].tolist()}"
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

    # Doublon exact sur le triplet identifiant. Le controle est pose APRES le
    # parsing : il compare des DATES, pas des chaines, et ne dependrait donc pas
    # d'une eventuelle variation d'ecriture. Aucun consommateur ne casse
    # aujourd'hui sur un doublon — tous travaillent sur des `set` de dates, qui
    # l'absorbent — mais rien ne le garantit, et une ligne dupliquee est le
    # signe d'une edition manuelle qui a derape, pas une intention.
    doubles = table.duplicated(subset=["nom", "date_debut", "date_fin"], keep=False)
    if doubles.any():
        detail = sorted(
            {
                f"{nom} ({debut.date()} -> {fin.date()})"
                for nom, debut, fin in zip(
                    table.loc[doubles, "nom"],
                    table.loc[doubles, "date_debut"],
                    table.loc[doubles, "date_fin"],
                )
            }
        )
        raise ValueError(
            f"{chemin.name} : doublon(s) sur (nom, date_debut, date_fin) : {detail}"
        )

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


def couverture_par_origine(
    referentiel: pd.DataFrame,
) -> dict[str, tuple[pd.Timestamp, pd.Timestamp]]:
    """Bornes couvertes, calculees SEPAREMENT pour chaque origine.

    POURQUOI SEPAREMENT — et pourquoi :func:`periode_couverte` ne suffit pas
    ------------------------------------------------------------------------
    Les deux referentiels ne se prolongent pas au meme rythme, et pour une
    raison de fond : les fetes civiles sont a date fixe (on peut les ecrire
    dix ans a l'avance), les fetes religieuses sont mobiles et observees (elles
    ne sont datees avec certitude que peu avant). Le fichier civil court
    aujourd'hui jusqu'au 18 novembre 2026, le religieux jusqu'au 26 aout 2026.

    Prendre le ``max`` sur la CONCATENATION des deux — ce que fait
    :func:`periode_couverte` — donne donc une borne portee par le seul
    calendrier civil, et declare couverts des jours pour lesquels aucune date
    religieuse n'est connue. C'est precisement le silence que le controle de
    couverture doit empecher : entre les deux bornes, un Ramadan ou un Aid
    pourrait tomber sans qu'aucune variable ne le signale.

    La borne prudente est donc le **minimum des bornes hautes** par origine,
    calcule par :func:`fin_couverture_prudente`.

    AUCUNE DATE N'EST ECRITE ICI. Les bornes sont lues des donnees : ajouter une
    annee au CSV etend la couverture sans toucher a ce module.

    Returns
    -------
    dict[str, tuple[pandas.Timestamp, pandas.Timestamp]]
        ``{origine: (premiere date, derniere date)}``. Vide si le referentiel
        l'est.
    """
    if referentiel.empty:
        return {}
    return {
        str(origine): (groupe["date_debut"].min(), groupe["date_fin"].max())
        for origine, groupe in referentiel.groupby("origine")
    }


def fin_couverture_prudente(referentiel: pd.DataFrame) -> pd.Timestamp | None:
    """Derniere date au-dela de laquelle AU MOINS une origine est muette.

    C'est le minimum des bornes hautes rendues par
    :func:`couverture_par_origine` : au-dela, l'un des deux calendriers ne dit
    plus rien, et son silence est indistinguable de « aucun evenement ».

    ``None`` si le referentiel est vide — l'appelant traite ce cas comme une
    absence totale de couverture, jamais comme une couverture infinie.
    """
    bornes = couverture_par_origine(referentiel)
    if not bornes:
        return None
    return min(fin for _, fin in bornes.values())
