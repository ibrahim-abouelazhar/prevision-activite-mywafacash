"""Decalages et fenetres glissantes, par produit (sous-etapes 5.2 et 5.3).

.. warning::

   **DEUX REGLES ABSOLUES, chacune couverte par un test dedie (5.7).**

   1. ``groupby("produit")`` AVANT tout ``shift``. Sans regroupement, les
      dernieres periodes du produit A fuient dans les premieres du produit B.
      C'est l'erreur la plus frequente sur ce type de panel, et elle est
      **silencieuse** : le modele s'entraine, les metriques restent plausibles,
      et rien ne signale la faute.

   2. **Passe strict** pour toute fenetre glissante : ``shift(1)`` AVANT
      ``rolling``. Ecrire ``y.rolling(4).mean()`` inclut l'instant courant — la
      variable voit alors la cible qu'elle sert a predire. C'est la fuite la
      plus courante sur ce type de projet, et elle ne se manifeste que par des
      metriques anormalement bonnes.

   Les decalages eux-memes ne posent aucun probleme : l'horizon etant t+1, la
   valeur ``y[t]`` est connue au moment de prevoir ``y[t+1]``. Tout decalage
   ``>= 1`` est donc legitime.

Le tri par ``(produit, horodatage)`` est **verifie explicitement**, jamais
suppose : un ``shift`` sur un panel mal trie decale des valeurs sans rapport et
ne leve aucune erreur.
"""

from __future__ import annotations

import logging

import pandas as pd

logger = logging.getLogger(__name__)

CLE_TRI = ["produit", "_horodatage"]


def verifier_tri(df: pd.DataFrame) -> None:
    """Verifie que le panel est trie par (produit, horodatage).

    Un ``shift`` sur un panel mal trie produit des valeurs decalees de facon
    arbitraire sans lever la moindre erreur : la verification est indispensable,
    pas defensive.
    """
    manquantes = [c for c in CLE_TRI if c not in df.columns]
    if manquantes:
        raise ValueError(f"Colonnes de tri absentes : {manquantes}")

    # L'index est volontairement remis a plat des deux cotes : apres un filtrage
    # il n'est plus contigu, et comparer les index plutot que l'ORDRE DES VALEURS
    # ferait echouer la verification sur un panel pourtant correctement trie.
    ordre = df[CLE_TRI].copy().reset_index(drop=True)
    ordre["produit"] = ordre["produit"].astype(str)
    if not ordre.equals(ordre.sort_values(CLE_TRI, kind="mergesort").reset_index(drop=True)):
        raise ValueError(
            "Le panel n'est pas trie par (produit, horodatage). Un shift sur un "
            "panel mal trie decalerait des valeurs sans rapport, sans lever d'erreur."
        )


def ajouter_decalages(
    df: pd.DataFrame, decalages: list[int], colonne: str = "nb_transactions"
) -> pd.DataFrame:
    """Ajoute une colonne par decalage, calculee PAR PRODUIT.

    La liste vient strictement de ``features.lags_slots`` : aucun ajout.
    """
    verifier_tri(df)
    resultat = df.copy()
    groupes = resultat.groupby("produit", observed=True)[colonne]
    for decalage in decalages:
        resultat[f"lag_{decalage}"] = groupes.shift(decalage).astype("Float32")
    logger.info("Decalages ajoutes : %s", [f"lag_{d}" for d in decalages])
    return resultat


def ajouter_fenetres_glissantes(
    df: pd.DataFrame, fenetres: list[int], colonne: str = "nb_transactions"
) -> pd.DataFrame:
    """Moyennes et ecarts-types glissants, par produit, sur du PASSE STRICT.

    ``shift(1)`` est applique AVANT ``rolling`` : la periode courante n'entre
    jamais dans sa propre fenetre.
    """
    verifier_tri(df)
    resultat = df.copy()
    decale = resultat.groupby("produit", observed=True)[colonne].shift(1)
    par_produit = decale.groupby(resultat["produit"], observed=True)

    for fenetre in fenetres:
        resultat[f"moy_{fenetre}"] = (
            par_produit.rolling(fenetre, min_periods=max(2, fenetre // 4))
            .mean().reset_index(level=0, drop=True).astype("float32")
        )
        resultat[f"ect_{fenetre}"] = (
            par_produit.rolling(fenetre, min_periods=max(2, fenetre // 4))
            .std().reset_index(level=0, drop=True).astype("float32")
        )
    logger.info(
        "Fenetres glissantes ajoutees : %s",
        [f"{p}_{f}" for f in fenetres for p in ("moy", "ect")],
    )
    return resultat


def ajouter_fenetres_meme_creneau(
    df: pd.DataFrame,
    fenetres_jours: list[int],
    maille: str,
    colonne: str = "nb_transactions",
) -> pd.DataFrame:
    """Moyennes glissantes sur le MEME CRENEAU des N jours precedents.

    Regroupement par ``(produit, creneau)`` et non par produit seul : la moyenne
    du creneau de 14 h sur les sept derniers jours n'a de sens que si elle ne
    melange pas les autres creneaux de la journee. C'est le predicteur qui
    capture le profil intra-journalier a moindre cout.

    Sans objet a la maille journaliere, ou la notion de creneau n'existe pas.
    """
    if maille == "jour":
        return df.copy()

    verifier_tri(df)
    resultat = df.copy()
    creneau = resultat["slot"] if maille == "15min" else resultat["heure"]
    cles = [resultat["produit"].astype(str), creneau]

    decale = resultat.groupby(cles, observed=True)[colonne].shift(1)
    par_creneau = decale.groupby(cles, observed=True)

    for fenetre in fenetres_jours:
        resultat[f"moy_meme_creneau_{fenetre}j"] = (
            par_creneau.rolling(fenetre, min_periods=max(2, fenetre // 2))
            .mean().reset_index(level=[0, 1], drop=True).astype("float32")
        )
    logger.info(
        "Fenetres « meme creneau » ajoutees : %s",
        [f"moy_meme_creneau_{f}j" for f in fenetres_jours],
    )
    return resultat


def colonnes_produites(
    decalages: list[int], fenetres: list[int], fenetres_jours: list[int], maille: str
) -> list[str]:
    """Liste des colonnes produites par ce module."""
    colonnes = [f"lag_{d}" for d in decalages]
    colonnes += [f"{p}_{f}" for f in fenetres for p in ("moy", "ect")]
    if maille != "jour":
        colonnes += [f"moy_meme_creneau_{f}j" for f in fenetres_jours]
    return colonnes
