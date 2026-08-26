"""Referentiel projet des identifiants de produit (etape P8-1B).

La future table SQL ``monitoring_activite_produits`` designe les produits par
un entier ``produit_id`` et non par leur libelle. Le moteur d'inference, lui,
ne connait que le libelle : c'est la cle du registre de routage
(`config/routage_produits.yaml`) et de toutes les decisions scientifiques du
projet. Il faut donc une table de correspondance.

Statut de ce referentiel
------------------------
Les identifiants 1..46 sont **definis par le projet**, en accord avec
l'encadrant, en attendant l'acces a la base reelle. Ils ne sont PAS un mapping
decouvert dans la vraie base. Ils sont neanmoins destines a etre CONSERVES lors
de l'integration reelle : c'est la contrepartie de les avoir choisis nous-memes.

Ordre retenu
------------
Tri lexicographique croissant (`sorted`) des 46 libelles du registre de
routage, applique une fois puis fige dans `data/referentiel/produits.csv`.
Ce critere est choisi parce qu'il est REPRODUCTIBLE et independant de l'ordre
d'ecriture du YAML : deux relectures du registre rendent le meme mapping. Aucun
libelle n'est renomme, reaccentue ni corrige — les fautes historiques
eventuelles sont conservees telles quelles, sous peine de rompre la jointure
avec le registre et le panel.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.inference.exceptions import DonneesInvalides

RACINE = Path(__file__).resolve().parents[2]
CHEMIN_REFERENTIEL = RACINE / "data" / "referentiel" / "produits.csv"

#: Nombre de produits du panel, verrouille par le cahier des charges (46).
N_PRODUITS = 46

COLONNE_ID = "produit_id"
COLONNE_PRODUIT = "produit"


def charger_referentiel_produits(chemin: Path | str | None = None) -> pd.DataFrame:
    """Lit `data/referentiel/produits.csv` et le valide.

    Returns
    -------
    pandas.DataFrame
        Colonnes ``produit_id`` (int) et ``produit`` (str), triees par id.

    Raises
    ------
    DonneesInvalides
        Cardinalite differente de 46, identifiant duplique, identifiant hors
        1..46, libelle duplique ou colonne manquante.
    """
    chemin = Path(chemin) if chemin is not None else CHEMIN_REFERENTIEL
    if not chemin.exists():
        raise DonneesInvalides(f"Referentiel produits introuvable : {chemin}")

    table = pd.read_csv(chemin, sep=";", encoding="utf-8")
    manquantes = {COLONNE_ID, COLONNE_PRODUIT} - set(table.columns)
    if manquantes:
        raise DonneesInvalides(
            f"Referentiel produits : colonne(s) absente(s) {sorted(manquantes)}"
        )

    valider_referentiel(table)
    table = table[[COLONNE_ID, COLONNE_PRODUIT]].copy()
    table[COLONNE_ID] = table[COLONNE_ID].astype(int)
    table[COLONNE_PRODUIT] = table[COLONNE_PRODUIT].astype(str)
    return table.sort_values(COLONNE_ID).reset_index(drop=True)


def valider_referentiel(table: pd.DataFrame) -> None:
    """Controles C, D, E du plan P8-1B, independamment du registre.

    Raises
    ------
    DonneesInvalides
        Au premier controle en echec, avec le motif exact.
    """
    if len(table) != N_PRODUITS:
        raise DonneesInvalides(
            f"Referentiel produits : {len(table)} lignes, {N_PRODUITS} attendues"
        )

    ids = table[COLONNE_ID]
    if ids.isna().any():
        raise DonneesInvalides("Referentiel produits : produit_id manquant")
    if ids.duplicated().any():
        doublons = sorted(ids[ids.duplicated()].unique().tolist())
        raise DonneesInvalides(f"Referentiel produits : produit_id duplique(s) {doublons}")
    hors = sorted(ids[(ids < 1) | (ids > N_PRODUITS)].unique().tolist())
    if hors:
        raise DonneesInvalides(
            f"Referentiel produits : produit_id hors 1..{N_PRODUITS} : {hors}"
        )

    noms = table[COLONNE_PRODUIT]
    if noms.duplicated().any():
        doublons = sorted(noms[noms.duplicated()].unique().tolist())
        raise DonneesInvalides(f"Referentiel produits : libelle(s) duplique(s) {doublons}")


def verifier_coherence_registre(
    table: pd.DataFrame, produits_registre: set[str] | None = None
) -> None:
    """Controle que le referentiel couvre EXACTEMENT le registre de routage.

    Ni perte ni ajout : c'est le controle qui garantit qu'un ``produit_id``
    remonte de SQL se traduira toujours en un libelle routable.

    Raises
    ------
    DonneesInvalides
        Produit du registre absent du referentiel, ou l'inverse.
    """
    if produits_registre is None:
        from src.models.routage import charger_registre

        produits_registre = set(charger_registre().keys())

    referentiel = set(table[COLONNE_PRODUIT].astype(str))
    manquants = sorted(produits_registre - referentiel)
    supplementaires = sorted(referentiel - produits_registre)
    if manquants or supplementaires:
        raise DonneesInvalides(
            "Referentiel produits incoherent avec le registre de routage :\n"
            f"  - absents du referentiel : {manquants}\n"
            f"  - inconnus du registre   : {supplementaires}"
        )


def mapping_id_vers_produit(table: pd.DataFrame | None = None) -> dict[int, str]:
    """Dictionnaire ``produit_id -> produit``, valide."""
    if table is None:
        table = charger_referentiel_produits()
    return dict(zip(table[COLONNE_ID].astype(int), table[COLONNE_PRODUIT].astype(str)))
