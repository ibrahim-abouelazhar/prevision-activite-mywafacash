"""Variables calendaires et de regime tarifaire (sous-etapes 5.4 et 5.5).

ARCHITECTURE HYBRIDE, fondee sur les mesures de la sous-etape 4.7
-----------------------------------------------------------------
Sur 573 jours, chaque fete n'apparait que **deux fois**. Deux observations ne
suffisent pas a estimer un effet propre : seize variables individuelles seraient
seize occasions de surapprendre. Mais trois classes decidees a priori
supposeraient que les evenements d'une meme classe se comportent pareil, ce que
rien ne justifie.

D'ou trois familles :

a) **variables individuelles** pour les seuls evenements a effet fort et
   distinctif — Ramadan et les deux Aids ;
b) **classes d'intensite MESUREE** pour tous les autres, constituees a partir
   des ratios de 4.7 et non d'une typologie a priori
   (``data/referentiel/classes_evenements.csv``) ;
c) **variables generiques** — veille, lendemain, pont.

MyWafacash est une application **mobile**. Un ferie n'empeche personne de
transacter depuis son telephone : l'effet ferie est comportemental, pas un effet
de fermeture. Rien n'impose donc que tous les feries se ressemblent, et le ratio
de 1,03 mesure sur la Marche Verte est un resultat valide — cet evenement rejoint
la classe « effet nul ». **Aucune variable « ferie » unique et indifferenciee
n'est construite.**

La position relative au ftour n'est PAS implementee : la sous-etape 4c a montre
qu'elle n'apporte rien (le coucher du soleil ne derive que de 21 minutes sur un
mois de Ramadan, soit 1 a 2 creneaux de 15 minutes).

VALEURS MANQUANTES ASSUMEES
---------------------------
Les variables a fenetre restreinte — distances aux Aids, ``jours_depuis_bascule``
— valent ``NA`` hors de leur plage de definition. **C'est normal et voulu.** Elles
ne sont pas remplies : LightGBM gere nativement le manquant, et un remplissage
par zero enseignerait « distance nulle », c'est-a-dire le jour de la fete. Ces
colonnes devront etre filtrees avant les traces d'interpretabilite de l'etape 8.4.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

CHEMIN_CLASSES = "data/referentiel/classes_evenements.csv"
CHEMIN_TARIFICATION = "data/referentiel/tarification.csv"

# Fenetre au-dela de laquelle la distance a un Aid n'est plus renseignee.
FENETRE_DISTANCE_AID = 7

CLASSES = ("effet_fort", "effet_modere", "effet_nul")
REGIMES_TARIFAIRES = ("frais_nuls", "frais_normaux", "sans_objet")


# --- Chargement des referentiels --------------------------------------------


def charger_classes_evenements(chemin: str | Path = CHEMIN_CLASSES) -> pd.DataFrame:
    """Classes d'intensite mesurees en 4.7."""
    table = pd.read_csv(chemin, sep=";", comment="#", encoding="utf-8")
    inconnues = set(table["classe"]) - set(CLASSES)
    if inconnues:
        raise ValueError(
            f"Classes inconnues dans {chemin} : {sorted(inconnues)}. "
            f"Valeurs admises : {list(CLASSES)}"
        )
    return table


def charger_tarification(chemin: str | Path = CHEMIN_TARIFICATION) -> pd.DataFrame:
    """Regimes tarifaires, avec ``date_fin`` vide pour un regime en cours."""
    table = pd.read_csv(chemin, sep=";", encoding="utf-8", dtype="string")
    table["date_debut"] = pd.to_datetime(table["date_debut"], format="%Y-%m-%d")
    table["date_fin"] = pd.to_datetime(table["date_fin"], format="%Y-%m-%d", errors="coerce")
    inconnus = set(table["regime_tarifaire"]) - set(REGIMES_TARIFAIRES)
    if inconnus:
        raise ValueError(
            f"Regimes inconnus dans {chemin} : {sorted(inconnus)}. "
            f"Valeurs admises : {list(REGIMES_TARIFAIRES)}"
        )
    return table


# --- a) Variables individuelles ----------------------------------------------


def _table_ramadan(referentiel: pd.DataFrame) -> pd.DataFrame:
    """Une ligne par jour de Ramadan, avec son rang dans le mois."""
    lignes = []
    periodes = referentiel[
        (referentiel["nom"] == "Ramadan") & (referentiel["type"] == "periode")
    ]
    for _, periode in periodes.iterrows():
        jours = pd.date_range(periode["date_debut"], periode["date_fin"], freq="D")
        for rang, jour in enumerate(jours, start=1):
            lignes.append({
                "date": jour,
                "est_ramadan": 1,
                "jour_de_ramadan": rang,
                "part_de_ramadan": rang / len(jours),
                # L'effet de niveau s'INVERSE en fin de mois : 0,66-0,77 les
                # quatre premieres semaines, puis 1,23 avant l'Aid (mesure 4.7).
                # Un indicateur binaire moyennerait une baisse de 30 % et une
                # hausse de 23 % — il serait pire qu'inutile.
                "derniere_semaine_ramadan": int(rang > len(jours) - 7),
            })
    return pd.DataFrame(lignes)


def _table_aids(referentiel: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Indicateurs et distances signees aux deux Aids."""
    table = pd.DataFrame({"date": dates})
    for nom, prefixe in (("Aid al-Fitr", "aid_fitr"), ("Aid al-Adha", "aid_adha")):
        occurrences = referentiel[referentiel["nom"] == nom]
        jours = set()
        ancres = []
        for _, occ in occurrences.iterrows():
            plage = pd.date_range(occ["date_debut"], occ["date_fin"], freq="D")
            jours.update(plage)
            ancres.append(occ["date_debut"])

        table[f"est_{prefixe}"] = table["date"].isin(jours).astype("int8")
        # Distance SIGNEE a l'ancre la plus proche : negative avant, positive
        # apres. Hors fenetre, la valeur reste manquante — voir docstring.
        distances = np.full(len(table), np.nan)
        for position, jour in enumerate(table["date"]):
            ecarts = [(jour - ancre).days for ancre in ancres]
            plus_proche = min(ecarts, key=abs)
            if abs(plus_proche) <= FENETRE_DISTANCE_AID:
                distances[position] = plus_proche
        table[f"distance_{prefixe}"] = distances.astype("float32")
    return table


# --- b) Classes d'intensite mesuree ------------------------------------------


def _table_classes(
    referentiel: pd.DataFrame, classes: pd.DataFrame, dates: pd.DatetimeIndex
) -> pd.DataFrame:
    """Un indicateur par classe d'intensite, pour les evenements non individuels."""
    from src.eda.calendrier import jours_du_referentiel

    individuels = {"Ramadan", "Aid al-Fitr", "Aid al-Adha"}
    deplie = jours_du_referentiel(referentiel)
    deplie = deplie[(deplie["type"] == "ferie_chome") & (~deplie["nom"].isin(individuels))]

    cle = classes.set_index(["evenement", "rang"])["classe"]
    deplie["classe"] = [
        cle.get((nom, rang), "effet_nul")
        for nom, rang in zip(deplie["nom"], deplie["rang_dans_evenement"], strict=True)
    ]

    table = pd.DataFrame({"date": dates})
    for classe in CLASSES:
        jours = set(deplie.loc[deplie["classe"] == classe, "date"])
        table[f"ferie_{classe}"] = table["date"].isin(jours).astype("int8")
    return table


# --- c) Variables generiques -------------------------------------------------


def _table_generiques(referentiel: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Veille, lendemain et pont.

    Seule la **veille de pont** a montre un effet net en 4.7 (+13 %) ; les
    veilles ordinaires (+2 %) et les lendemains (0 %) sont dans le bruit. Les
    trois sont construites, l'etape 8.4 tranchera.
    """
    from src.eda.calendrier import jours_du_referentiel

    deplie = jours_du_referentiel(referentiel)
    feries = set(deplie.loc[deplie["type"] == "ferie_chome", "date"])

    table = pd.DataFrame({"date": dates})
    veilles = {j - pd.Timedelta(days=1) for j in feries}
    lendemains = {j + pd.Timedelta(days=1) for j in feries}
    # Un pont : le ferie voisin tombe un lundi ou un vendredi, donc accole au
    # week-end.
    veilles_pont = {j - pd.Timedelta(days=1) for j in feries if j.dayofweek in (0, 4)}

    table["est_ferie"] = table["date"].isin(feries).astype("int8")
    table["est_veille_ferie"] = (
        table["date"].isin(veilles) & ~table["date"].isin(feries)
    ).astype("int8")
    table["est_lendemain_ferie"] = (
        table["date"].isin(lendemains) & ~table["date"].isin(feries)
    ).astype("int8")
    table["est_veille_pont"] = (
        table["date"].isin(veilles_pont) & ~table["date"].isin(feries)
    ).astype("int8")
    return table


# --- Regime tarifaire (5.5) --------------------------------------------------


def ajouter_regime_tarifaire(
    df: pd.DataFrame, tarification: pd.DataFrame
) -> pd.DataFrame:
    """Ajoute ``regime_tarifaire`` et ``jours_depuis_bascule``.

    Ces produits portent des frais que l'entreprise supprime periodiquement :
    pendant la gratuite les clients consomment massivement, au retour des frais
    l'activite retombe. Ce ne sont **ni des naissances ni des extinctions**.

    ``jours_depuis_bascule`` est indispensable : la bascule est une **rampe, pas
    une marche**. Les volumes mensuels de Micro Paiement (2025-10 : 3 156 →
    2025-11 : 333 → 2025-12 : 9) montrent que les clients ne reagissent pas tous
    instantanement. Un indicateur binaire ne capterait pas cette decroissance.

    Les 41 produits absents du referentiel recoivent ``sans_objet`` et un
    ``jours_depuis_bascule`` manquant — la notion n'a pas de sens pour eux.
    """
    resultat = df.copy()
    noms = resultat["produit"].astype(str)
    resultat["regime_tarifaire"] = "sans_objet"
    resultat["jours_depuis_bascule"] = np.nan

    for produit, regimes in tarification.groupby("produit"):
        cible = noms == produit
        if not cible.any():
            logger.warning("Produit du referentiel tarifaire absent du panel : %s", produit)
            continue
        for _, regime in regimes.iterrows():
            fin = regime["date_fin"] if pd.notna(regime["date_fin"]) else resultat["date"].max()
            dans = cible & resultat["date"].between(regime["date_debut"], fin)
            resultat.loc[dans, "regime_tarifaire"] = regime["regime_tarifaire"]
            resultat.loc[dans, "jours_depuis_bascule"] = (
                resultat.loc[dans, "date"] - regime["date_debut"]
            ).dt.days

    resultat["regime_tarifaire"] = resultat["regime_tarifaire"].astype("category")
    resultat["jours_depuis_bascule"] = resultat["jours_depuis_bascule"].astype("float32")

    concernes = int((resultat["regime_tarifaire"] != "sans_objet").sum())
    logger.info(
        "Regime tarifaire : %d lignes concernees (%d produits), %s",
        concernes,
        tarification["produit"].nunique(),
        resultat["regime_tarifaire"].value_counts().to_dict(),
    )
    return resultat


# --- Assemblage ---------------------------------------------------------------


def ajouter_variables_calendaires(
    df: pd.DataFrame,
    referentiel: pd.DataFrame,
    classes: pd.DataFrame | None = None,
    tarification: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Ajoute l'ensemble des variables calendaires et de regime tarifaire."""
    classes = classes if classes is not None else charger_classes_evenements()
    tarification = tarification if tarification is not None else charger_tarification()

    dates = pd.DatetimeIndex(sorted(df["date"].unique()))
    calendrier = pd.DataFrame({"date": dates})

    ramadan = _table_ramadan(referentiel)
    calendrier = calendrier.merge(ramadan, on="date", how="left")
    for colonne, defaut in (("est_ramadan", 0), ("jour_de_ramadan", np.nan),
                            ("part_de_ramadan", np.nan), ("derniere_semaine_ramadan", 0)):
        calendrier[colonne] = calendrier[colonne].fillna(defaut)

    calendrier = calendrier.merge(_table_aids(referentiel, dates), on="date", how="left")
    calendrier = calendrier.merge(_table_classes(referentiel, classes, dates), on="date", how="left")
    calendrier = calendrier.merge(_table_generiques(referentiel, dates), on="date", how="left")

    for colonne in ("est_ramadan", "derniere_semaine_ramadan"):
        calendrier[colonne] = calendrier[colonne].astype("int8")
    for colonne in ("jour_de_ramadan", "part_de_ramadan"):
        calendrier[colonne] = calendrier[colonne].astype("float32")

    resultat = df.merge(calendrier, on="date", how="left")
    resultat = ajouter_regime_tarifaire(resultat, tarification)

    ajoutees = [c for c in resultat.columns if c not in df.columns]
    logger.info("Variables calendaires ajoutees (%d) : %s", len(ajoutees), ajoutees)
    return resultat


def colonnes_produites() -> list[str]:
    """Liste des colonnes ajoutees par :func:`ajouter_variables_calendaires`."""
    return [
        "est_ramadan", "jour_de_ramadan", "part_de_ramadan", "derniere_semaine_ramadan",
        "est_aid_fitr", "distance_aid_fitr", "est_aid_adha", "distance_aid_adha",
        *[f"ferie_{c}" for c in CLASSES],
        "est_ferie", "est_veille_ferie", "est_lendemain_ferie", "est_veille_pont",
        "regime_tarifaire", "jours_depuis_bascule",
    ]
