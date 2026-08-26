"""Fixture SIMULEE de la table ``monitoring_activite_produits`` (etape P8-1B).

    ####################################################################
    #  DONNEES DE TEST / SIMULATION — AUCUNE DONNEE DE PRODUCTION ICI  #
    ####################################################################

Tant que l'acces a SQL Server n'est pas ouvert, la couche d'alimentation ne
peut pas etre testee contre la vraie base. Ce module fabrique donc une source
au FORMAT de la future table, que l'adaptateur consomme exactement comme il
consommera l'extraction reelle.

Deux generateurs, deux usages
-----------------------------
`fixture_depuis_panel`
    Re-encode un extrait du panel d'entrainement REEL au format SQL. C'est la
    fixture du test de PARITE : les valeurs ne sont pas inventees, elles sont
    celles du projet, seule leur PRESENTATION change. Si l'adaptateur est
    correct, le chemin `fixture -> adaptateur -> moteur` doit rendre exactement
    ce que rend le chemin `panel -> moteur`.

`fixture_synthetique`
    Fabrique une source de toutes pieces (plusieurs jours, plusieurs mailles,
    vrais zeros, trous, produit hors perimetre). C'est la fixture des tests de
    FORME et de validation, ou la valeur des comptages est sans importance.

Les valeurs de `fixture_synthetique` sont ARBITRAIRES. Elles ne doivent servir
a aucune mesure, aucune metrique, aucune conclusion scientifique. Le module
vit dans `src/data/` et non dans `data/`, precisement pour qu'aucun fichier de
donnees simulees ne puisse etre confondu avec une donnee reelle : rien n'est
ecrit sur disque, tout est produit en memoire a l'appel.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.data.adaptateur_sql import COLONNES_SOURCE, PAS_PAR_NIVEAU, SLOTS_PAR_NIVEAU
from src.data.referentiel_produits import charger_referentiel_produits

RACINE = Path(__file__).resolve().parents[2]
CHEMIN_PANEL = RACINE / "data" / "processed" / "panel_15min.parquet"

#: Marqueur porte par toute source produite ici. Un appelant qui recoit une
#: table portant cet attribut sait qu'il ne regarde PAS une donnee reelle.
MARQUEUR_SIMULATION = "FIXTURE_TEST_P8_1B_NON_PRODUCTION"


def _marquer(source: pd.DataFrame) -> pd.DataFrame:
    source.attrs["origine"] = MARQUEUR_SIMULATION
    return source


def _horodatage_technique(dates: pd.Series, niveau: str) -> tuple[pd.Series, pd.Series]:
    """`date_creation` / `date_derniere_maj` plausibles.

    Convention de simulation : la ligne est creee le lendemain du jour mesure
    (le batch d'alimentation tourne de nuit) et mise a jour au meme instant.
    Ces valeurs ne sont JAMAIS des features ; elles n'existent que pour que les
    controles non bloquants aient quelque chose a lire.
    """
    creation = dates.dt.normalize() + pd.Timedelta(days=1, hours=2)
    return creation, creation


def encoder_slots(instants: pd.Series, niveau: str) -> pd.Series:
    """Inverse de la formule de l'adaptateur : slot_start -> plage_horaire_id.

    ``plage_horaire_id = 1 + (slot_start - minuit) / pas``, donc 1-indexe.
    """
    pas = PAS_PAR_NIVEAU[niveau]
    depuis_minuit = instants - instants.dt.normalize()
    return (depuis_minuit / pas).astype(int) + 1


def fixture_depuis_panel(
    produits: list[str],
    debut: pd.Timestamp,
    fin: pd.Timestamp,
    niveau: str = "15min",
    chemin_panel: Path | str | None = None,
    referentiel: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Re-encode le panel REEL au format de la table SQL.

    Les comptages ne sont pas simules : ils viennent de
    `data/processed/panel_15min.parquet`. Seule la FORME est simulee. C'est
    cette propriete qui rend le test de parite concluant.

    Parameters
    ----------
    produits : list[str]
        Libelles exacts, tels qu'ils figurent au registre de routage.
    debut, fin : pandas.Timestamp
        Fenetre retenue, bornes ``[debut, fin[`` sur ``slot_start``.
    niveau : {"15min", "heure"}
        A la maille horaire, le panel 15 min est somme par heure — la meme
        agregation que celle des tests d'inference existants.

    Returns
    -------
    pandas.DataFrame
        Table au format :data:`COLONNES_SOURCE`, marquee simulation.
    """
    chemin = Path(chemin_panel) if chemin_panel is not None else CHEMIN_PANEL
    panel = pd.read_parquet(chemin, columns=["produit", "date", "slot", "nb_transactions"])
    panel["produit"] = panel["produit"].astype(str)
    panel = panel[panel["produit"].isin(produits)].copy()
    panel["slot_start"] = panel["date"] + pd.to_timedelta(
        (panel["slot"] - 1) * 15, unit="m"
    )

    if niveau == "heure":
        panel["slot_start"] = panel["slot_start"].dt.floor("h")
        panel = panel.groupby(["produit", "slot_start"], as_index=False, observed=True)[
            "nb_transactions"
        ].sum()
    else:
        panel = panel[["produit", "slot_start", "nb_transactions"]]

    panel = panel[
        (panel["slot_start"] >= debut) & (panel["slot_start"] < fin)
    ].reset_index(drop=True)

    if referentiel is None:
        referentiel = charger_referentiel_produits()
    vers_id = dict(
        zip(referentiel["produit"].astype(str), referentiel["produit_id"].astype(int))
    )

    dates = panel["slot_start"].dt.normalize()
    creation, maj = _horodatage_technique(dates, niveau)
    pas = PAS_PAR_NIVEAU[niveau]

    source = pd.DataFrame(
        {
            "date_plage": dates,
            "plage_horaire_id": encoder_slots(panel["slot_start"], niveau),
            "heure_debut": panel["slot_start"],
            "heure_fin": panel["slot_start"] + pas,
            "niveau_agregation": niveau,
            "produit_id": panel["produit"].map(vers_id).astype("Int64"),
            "nb_transactions": panel["nb_transactions"].astype("Int64"),
            "date_creation": creation,
            "date_derniere_maj": maj,
        }
    )
    return _marquer(source[list(COLONNES_SOURCE)].reset_index(drop=True))


def fixture_synthetique(
    produits_15min: list[str],
    produits_heure: list[str],
    produits_jour: list[str],
    debut: pd.Timestamp,
    n_jours: int = 90,
    graine: int = 20260821,
    referentiel: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Source fabriquee de toutes pieces, tous niveaux melanges.

    Contient volontairement, pour que les tests aient de quoi mordre :

    - ``n_jours`` jours consecutifs (90 par defaut = profondeur recommandee,
      largement au-dela des 28 jours contractuels) ;
    - les trois ``niveau_agregation`` dans la MEME table ;
    - de VRAIS zeros, ecrits explicitement et non omis ;
    - des creneaux reellement absents (trous), qui sont autre chose qu'un zero ;
    - au moins un produit hors perimetre, portant sa VRAIE maille SQL.

    Les comptages sont tires d'une loi de Poisson de graine fixe : ils sont
    reproductibles mais n'ont aucune valeur metier.
    """
    if referentiel is None:
        referentiel = charger_referentiel_produits()
    vers_id = dict(
        zip(referentiel["produit"].astype(str), referentiel["produit_id"].astype(int))
    )

    alea = np.random.default_rng(graine)
    debut = pd.Timestamp(debut).normalize()
    jours = pd.date_range(debut, periods=n_jours, freq="D")
    morceaux: list[pd.DataFrame] = []

    for niveau, noms in (("15min", produits_15min), ("heure", produits_heure)):
        if not noms:
            continue
        pas = PAS_PAR_NIVEAU[niveau]
        n_slots = SLOTS_PAR_NIVEAU[niveau]
        for nom in noms:
            grille = pd.MultiIndex.from_product(
                [jours, range(1, n_slots + 1)], names=["date_plage", "plage_horaire_id"]
            ).to_frame(index=False)
            slot_start = grille["date_plage"] + (grille["plage_horaire_id"] - 1) * pas

            # Profil intra-journalier grossier : creux la nuit, activite le jour.
            heure = slot_start.dt.hour
            intensite = np.where((heure >= 8) & (heure < 20), 6.0, 0.2)
            valeurs = alea.poisson(intensite)

            bloc = pd.DataFrame(
                {
                    "date_plage": grille["date_plage"],
                    "plage_horaire_id": grille["plage_horaire_id"],
                    "heure_debut": slot_start,
                    "heure_fin": slot_start + pas,
                    "niveau_agregation": niveau,
                    "produit_id": vers_id[nom],
                    "nb_transactions": valeurs,
                }
            )

            # TROU volontaire : le dernier jour, on RETIRE des lignes. Un trou
            # n'est pas un zero — c'est l'absence de ligne, ce qu'un GROUP BY
            # SQL produit naturellement. Les zeros ecrits plus haut restent.
            dernier = jours[-1]
            a_retirer = (bloc["date_plage"] == dernier) & (
                bloc["plage_horaire_id"].between(2, 4)
            )
            bloc = bloc[~a_retirer]
            morceaux.append(bloc)

    for nom in produits_jour:
        bloc = pd.DataFrame(
            {
                "date_plage": jours,
                "plage_horaire_id": pd.Series([pd.NA] * len(jours), dtype="Int64"),
                "heure_debut": pd.Series([pd.NaT] * len(jours), dtype="datetime64[ns]"),
                "heure_fin": pd.Series([pd.NaT] * len(jours), dtype="datetime64[ns]"),
                "niveau_agregation": "jour",
                "produit_id": vers_id[nom],
                "nb_transactions": alea.poisson(40.0, size=len(jours)),
            }
        )
        morceaux.append(bloc)

    source = pd.concat(morceaux, ignore_index=True)
    creation, maj = _horodatage_technique(source["date_plage"], "15min")
    source["date_creation"] = creation
    source["date_derniere_maj"] = maj
    source["produit_id"] = source["produit_id"].astype("Int64")
    source["nb_transactions"] = source["nb_transactions"].astype("Int64")
    return _marquer(source[list(COLONNES_SOURCE)].reset_index(drop=True))
