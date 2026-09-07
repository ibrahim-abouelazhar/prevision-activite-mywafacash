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


def _produits_du_referentiel() -> set[str]:
    """Libelles connus, lus par le mecanisme EXISTANT du projet.

    Aucune seconde source de verite n'est creee ici :
    :func:`src.data.referentiel_produits.charger_referentiel_produits` reste
    l'unique lecteur, avec sa source SQL (``dbo.ref_produits``) et son repli
    CSV. L'import est TARDIF pour que `calendar_features` ne prenne pas de
    dependance de module a la couche de donnees au simple import.
    """
    from src.data.referentiel_produits import COLONNE_PRODUIT as COLONNE_LIBELLE
    from src.data.referentiel_produits import charger_referentiel_produits
    from src.inference.exceptions import DonneesInvalides

    try:
        return set(charger_referentiel_produits()[COLONNE_LIBELLE].astype(str))
    except DonneesInvalides as erreur:
        # `DonneesInvalides` n'est pas une `ValueError` : on la traduit, pour
        # que l'appelant n'ait pas a connaitre les exceptions du moteur
        # d'inference juste pour charger un referentiel tarifaire.
        raise ValueError(
            f"Referentiel produits illisible, impossible de valider les "
            f"produits de la tarification : {erreur}"
        ) from erreur


def _lignes(masque: pd.Series) -> list[int]:
    """Numeros de ligne DANS LE CSV (l'en-tete est la ligne 1)."""
    return [int(i) + 2 for i in masque[masque].index]


def charger_tarification(
    chemin: str | Path = CHEMIN_TARIFICATION,
    *,
    produits_connus: set[str] | None = None,
) -> pd.DataFrame:
    """Regimes tarifaires, avec ``date_fin`` vide pour un regime en cours.

    Ce que ce chargeur REFUSE, et pourquoi il le refuse ici
    -------------------------------------------------------
    Le referentiel tarifaire ne produit pas un rapport : il produit DEUX des
    features servies au modele gele, ``regime_tarifaire`` (categorielle a
    modalites figees dans l'artefact) et ``jours_depuis_bascule``. Une ligne
    invalide ne provoque donc pas une erreur visible en aval — elle produit un
    VECTEUR FAUX, accepte sans bruit par LightGBM.

    Le cas le plus insidieux est la ``date_debut`` vide : elle devenait un
    ``NaT``, et ``date.between(NaT, fin)`` est faux partout. Le regime ne
    s'appliquait alors JAMAIS, le produit retombait en ``sans_objet``, et rien
    ne le signalait. C'est la raison d'etre de ces controles : transformer un
    silence en refus.

    Parameters
    ----------
    chemin : chemin du CSV versionne.
    produits_connus : libelles admis. ``None`` les lit par le mecanisme
        existant du projet (:func:`_produits_du_referentiel`). Le parametre
        existe pour les tests et pour un appelant qui tient deja le referentiel
        en main : il evite une relecture, il ne cree pas de seconde source.

    Returns
    -------
    pandas.DataFrame
        Colonnes ``produit``, ``date_debut`` (datetime64), ``date_fin``
        (datetime64, ``NaT`` = regime en cours), ``regime_tarifaire``. Ni le
        contenu ni l'ordre des lignes ne sont modifies par les controles.

    Raises
    ------
    ValueError
        Regime inconnu, ``date_debut`` manquante, ``produit`` manquant / vide /
        fait d'espaces, produit absent du referentiel, ``date_fin`` anterieure
        a ``date_debut``, doublon exact, chevauchement de deux periodes d'un
        meme produit, ou deux periodes ouvertes pour un meme produit.
    """
    table = pd.read_csv(chemin, sep=";", encoding="utf-8", dtype="string")

    # --- produit : present, non vide -------------------------------------
    # Controle place AVANT le parsing des dates : un message qui designe une
    # ligne par son produit est inutilisable si la ligne n'en porte pas.
    absents = table["produit"].isna()
    if absents.any():
        raise ValueError(
            f"{chemin} : 'produit' manquant sur la/les ligne(s) {_lignes(absents)}."
        )
    vides = table["produit"].str.strip() == ""
    if vides.any():
        raise ValueError(
            f"{chemin} : 'produit' vide ou fait d'espaces sur la/les ligne(s) "
            f"{_lignes(vides)}."
        )

    # --- dates ------------------------------------------------------------
    # `date_debut` est OBLIGATOIRE. Sans `errors="coerce"`, une date MAL
    # FORMATEE levait deja ; c'est la date ABSENTE qui passait, en devenant NaT.
    table["date_debut"] = pd.to_datetime(table["date_debut"], format="%Y-%m-%d")
    sans_debut = table["date_debut"].isna()
    if sans_debut.any():
        raise ValueError(
            f"{chemin} : 'date_debut' manquante sur la/les ligne(s) "
            f"{_lignes(sans_debut)}. Une date de debut vide donnerait un regime "
            f"qui ne s'applique jamais, sans erreur."
        )

    # `date_fin` vide reste AUTORISEE : c'est la convention du referentiel pour
    # « regime en cours », et `ajouter_regime_tarifaire` la traduit en
    # `resultat["date"].max()`. Le `errors="coerce"` est conserve tel quel.
    table["date_fin"] = pd.to_datetime(
        table["date_fin"], format="%Y-%m-%d", errors="coerce"
    )

    inversees = table["date_fin"].notna() & (table["date_fin"] < table["date_debut"])
    if inversees.any():
        raise ValueError(
            f"{chemin} : 'date_fin' anterieure a 'date_debut' sur la/les "
            f"ligne(s) {_lignes(inversees)}."
        )

    # --- regime : controle historique, INCHANGE ---------------------------
    inconnus = set(table["regime_tarifaire"]) - set(REGIMES_TARIFAIRES)
    if inconnus:
        raise ValueError(
            f"Regimes inconnus dans {chemin} : {sorted(inconnus)}. "
            f"Valeurs admises : {list(REGIMES_TARIFAIRES)}"
        )

    # --- produit connu du referentiel -------------------------------------
    connus = (
        _produits_du_referentiel() if produits_connus is None else set(produits_connus)
    )
    orphelins = sorted(set(table["produit"].astype(str)) - connus)
    if orphelins:
        raise ValueError(
            f"{chemin} : produit(s) absent(s) du referentiel produits : "
            f"{orphelins}. Un libelle qui ne correspond a aucun produit ne "
            f"serait jamais applique, et son regime resterait sans effet."
        )

    # --- doublon exact de periode -----------------------------------------
    cle = ["produit", "date_debut", "date_fin", "regime_tarifaire"]
    doublons = table.duplicated(subset=cle, keep=False)
    if doublons.any():
        raise ValueError(
            f"{chemin} : periode(s) strictement dupliquee(s) sur la/les "
            f"ligne(s) {_lignes(doublons)}."
        )

    _verifier_periodes(table, chemin)
    return table


def _verifier_periodes(table: pd.DataFrame, chemin: str | Path) -> None:
    """Chevauchements et periodes ouvertes multiples, PRODUIT PAR PRODUIT.

    Deux produits peuvent parfaitement partager une meme fenetre de temps : la
    contrainte ne porte que sur les periodes d'un MEME produit, dont une seule
    doit s'appliquer a une date donnee. Deux periodes qui se recouvrent
    rendraient le regime dependant de l'ORDRE DES LIGNES, puisque
    `ajouter_regime_tarifaire` ecrit en boucle et que la derniere ecriture
    gagne — un referentiel dont le sens depend de son ordre de lecture n'est
    pas un referentiel.
    """
    for produit, groupe in table.groupby("produit", sort=True):
        ouvertes = groupe["date_fin"].isna()
        if int(ouvertes.sum()) > 1:
            raise ValueError(
                f"{chemin} : {produit!r} porte {int(ouvertes.sum())} periodes "
                f"ouvertes (date_fin vide), lignes {_lignes(ouvertes)}. Un seul "
                f"regime peut etre en cours a la fois."
            )

        # Une periode ouverte s'etend jusqu'a l'infini : `Timestamp.max` la
        # represente ICI, uniquement pour comparer des bornes. Rien de cette
        # valeur ne sort de cette fonction.
        bornes = sorted(
            (
                ligne.date_debut,
                ligne.date_fin if pd.notna(ligne.date_fin) else pd.Timestamp.max,
                indice,
            )
            for indice, ligne in zip(groupe.index, groupe.itertuples())
        )

        def _borne(valeur: pd.Timestamp) -> str:
            return "(en cours)" if valeur == pd.Timestamp.max else str(valeur.date())

        for (debut_a, fin_a, i_a), (debut_b, fin_b, i_b) in zip(bornes, bornes[1:]):
            # `<=` et non `<` : deux periodes qui partagent ne serait-ce qu'une
            # journee se chevauchent deja. Les periodes CONTIGUES — la suivante
            # commence le LENDEMAIN de la fin de la precedente — restent
            # valides : c'est exactement la forme du referentiel reel.
            if debut_b <= fin_a:
                raise ValueError(
                    f"{chemin} : {produit!r} a deux periodes qui se chevauchent, "
                    f"lignes {i_a + 2} et {i_b + 2} "
                    f"({debut_a.date()} -> {_borne(fin_a)} et "
                    f"{debut_b.date()} -> {_borne(fin_b)})."
                )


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
