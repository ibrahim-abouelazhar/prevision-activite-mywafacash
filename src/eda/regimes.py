"""Regime de journalisation et regimes de previsibilite (plan 4.2 bis).

Un produit dont les transactions sont journalisees par **lots techniques**
(plusieurs centaines d'ecritures au meme horodatage, ou concentrees sur un ou
deux creneaux fixes chaque jour) n'est **pas previsible au pas de 15 minutes** :
son horodatage reflete le passage d'un traitement automatique, pas une demande
client. Prevoir un tel produit reviendrait a prevoir l'heure de lancement d'un
script.

Le cas a d'abord ete observe sur ``Virement recu`` lors de la qualification de
la source ; ce module generalise le controle aux 46 produits.

Aucun seuil n'est en dur : tout vient de ``eda.regimes`` et
``eda.previsibilite`` dans ``config/config.yaml``.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

REGIMES = ("continu", "batch", "mixte", "indetermine")

REGIMES_PREVISIBILITE = (
    "previsible_15min",
    "previsible_horaire",
    "previsible_journalier",
    "non_previsible",
    "batch_a_exclure",
)


def statistiques_journalieres(panel: pd.DataFrame) -> pd.DataFrame:
    """Statistiques par (produit, journee) : volume, pic, creneaux actifs, slot du pic.

    Base commune aux trois indicateurs de batch. Les journees sans aucune
    activite sont ecartees : elles ne disent rien du mode de journalisation.
    """
    travail = panel.assign(
        _actif=(panel["nb_transactions"].fillna(0) > 0).astype("int16")
    )
    groupes = travail.groupby(["produit", "date"], observed=True)

    par_jour = groupes.agg(
        volume=("nb_transactions", "sum"),
        pic=("nb_transactions", "max"),
        creneaux_actifs=("_actif", "sum"),
    ).reset_index()

    # Creneau ou se produit le pic : idxmax donne l'index de ligne du panel.
    index_pic = groupes["nb_transactions"].idxmax()
    par_jour["slot_pic"] = panel.loc[index_pic.to_numpy(), "slot"].to_numpy()

    par_jour = par_jour[par_jour["volume"].fillna(0) > 0].copy()
    par_jour["part_volume_pic"] = par_jour["pic"].astype("float64") / par_jour[
        "volume"
    ].astype("float64")
    return par_jour


def indicateurs_batch(panel: pd.DataFrame) -> pd.DataFrame:
    """Les trois indicateurs de journalisation par lots, par produit.

    - ``part_volume_pic_mediane`` : part du volume de la journee concentree sur
      le creneau le plus charge. Proche de 1 = tout le volume tombe d'un coup.
    - ``creneaux_actifs_mediane`` : nombre de creneaux distincts reellement
      actifs dans une journee. 1 ou 2 = ecriture en bloc.
    - ``regularite_pic`` : part des journees dont le pic tombe sur le creneau
      le PLUS FREQUENT. Un pic toujours au meme creneau est la signature d'un
      traitement programme ; un pic qui se deplace est du comportement client.
    """
    par_jour = statistiques_journalieres(panel)

    lignes = []
    for produit, groupe in par_jour.groupby("produit", observed=True):
        slots = groupe["slot_pic"]
        mode = int(slots.mode().iloc[0]) if len(slots) else -1
        regularite = float((slots == mode).mean()) if len(slots) else np.nan
        regularite_elargie = (
            float(slots.between(mode - 1, mode + 1).mean()) if len(slots) else np.nan
        )

        lignes.append(
            {
                "produit": str(produit),
                "nb_jours_actifs": len(groupe),
                "volume_journalier_median": float(groupe["volume"].median()),
                "pic_median": float(groupe["pic"].median()),
                "part_volume_pic_mediane": round(float(groupe["part_volume_pic"].median()), 4),
                "creneaux_actifs_mediane": float(groupe["creneaux_actifs"].median()),
                "creneaux_actifs_max": int(groupe["creneaux_actifs"].max()),
                "slot_pic_modal": mode,
                "heure_pic_modale": (mode - 1) * 15 // 60 if mode > 0 else -1,
                "regularite_pic": round(regularite, 4),
                "regularite_pic_pm1": round(regularite_elargie, 4),
            }
        )

    return pd.DataFrame(lignes)


def classer_regime(indicateurs: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Classe chaque produit en ``continu`` / ``batch`` / ``mixte`` / ``indetermine``.

    Regles, toutes parametrees dans ``eda.regimes``, appliquees DANS CET ORDRE :

    1. volume journalier median < ``volume_journalier_min_pour_classer`` ->
       ``indetermine``. **Ce garde-fou passe en premier** : un produit a une ou
       deux transactions par jour a mecaniquement 100 % de son volume sur un
       creneau unique. C'est de la RARETE, pas du batch, et sans cette regle la
       quasi-totalite des petits produits serait faussement etiquetee ;
    2. pic >= ``part_volume_pic_batch`` ET (creneaux actifs <= ``creneaux_actifs_batch``
       OU regularite >= ``regularite_pic_batch``) -> ``batch``. Ce test passe
       AVANT le controle du nombre de journees : un batch mensuel n'a qu'une
       quinzaine de journees actives, et c'est precisement sa signature ;
    3. moins de ``jours_actifs_min_pour_classer`` journees actives ->
       ``indetermine`` (trop peu d'observations pour trancher) ;
    4. pic <= ``part_volume_pic_continu`` ET creneaux actifs >= ``creneaux_actifs_continu``
       -> ``continu`` ;
    5. sinon -> ``mixte``.
    """
    seuils = config["eda"]["regimes"]
    resultat = indicateurs.copy()

    trop_rare = (
        resultat["volume_journalier_median"] < seuils["volume_journalier_min_pour_classer"]
    )
    est_batch = (resultat["part_volume_pic_mediane"] >= seuils["part_volume_pic_batch"]) & (
        (resultat["creneaux_actifs_mediane"] <= seuils["creneaux_actifs_batch"])
        | (resultat["regularite_pic"] >= seuils["regularite_pic_batch"])
    )
    trop_peu_de_jours = resultat["nb_jours_actifs"] < seuils["jours_actifs_min_pour_classer"]
    est_continu = (
        resultat["part_volume_pic_mediane"] <= seuils["part_volume_pic_continu"]
    ) & (resultat["creneaux_actifs_mediane"] >= seuils["creneaux_actifs_continu"])

    resultat["regime"] = np.select(
        [trop_rare, est_batch, trop_peu_de_jours, est_continu],
        ["indetermine", "batch", "indetermine", "continu"],
        default="mixte",
    )

    logger.info(
        "Regimes de journalisation : %s",
        resultat["regime"].value_counts().to_dict(),
    )
    return resultat


def classer_previsibilite(synthese: pd.DataFrame, config: dict) -> pd.DataFrame:
    """PROPOSITION de regime de previsibilite, par critere chiffre explicite.

    Ce classement ne decide d'aucun perimetre : il ordonne les produits pour la
    discussion avec l'encadrant (plan 4.11). Les seuils viennent de
    ``eda.previsibilite``.

    Regles, appliquees dans l'ordre :

    1. ``batch_a_exclure`` — regime de journalisation ``batch`` : l'horodatage
       ne porte pas d'information client, quelle que soit la granularite ;
    2. ``non_previsible`` — moins de ``jours_actifs_min`` journees actives ou
       moins de ``part_jours_actifs`` % de journees actives : l'historique est
       trop maigre pour apprendre quoi que ce soit ;
    3. ``previsible_15min`` — au moins ``part_creneaux_non_nuls_15min`` % de
       creneaux non nuls au pas de 15 minutes ;
    4. ``previsible_horaire`` — trop creux a 15 minutes, mais au moins
       ``part_creneaux_non_nuls_horaire`` % d'heures non nulles ;
    5. ``previsible_journalier`` — le signal ne subsiste qu'au pas journalier.
    """
    seuils = config["eda"]["previsibilite"]
    resultat = synthese.copy()

    est_batch = resultat["regime"] == "batch"
    trop_rare = (resultat["nb_jours_actifs"] < seuils["jours_actifs_min"]) | (
        resultat["part_jours_actifs_pct"] < seuils["part_jours_actifs"]
    )
    dense_15min = resultat["part_non_nuls_15min"] >= seuils["part_creneaux_non_nuls_15min"]
    dense_heure = resultat["part_non_nuls_heure"] >= seuils["part_creneaux_non_nuls_horaire"]

    resultat["regime_previsibilite"] = np.select(
        [est_batch, trop_rare, dense_15min, dense_heure],
        ["batch_a_exclure", "non_previsible", "previsible_15min", "previsible_horaire"],
        default="previsible_journalier",
    )

    logger.info(
        "Regimes de previsibilite proposes : %s",
        resultat["regime_previsibilite"].value_counts().to_dict(),
    )
    return resultat


# Maille de prevision associee a chaque regime de previsibilite.
# Decision de cadrage acquise : trois mailles, l'horizon restant t+1 a la maille
# du produit. Les produits creux et les batches sont analyses au pas JOUR — les
# etudier a 15 minutes ne produirait que du bruit.
MAILLE_PAR_REGIME = {
    "previsible_15min": "15min",
    "previsible_horaire": "heure",
    "previsible_journalier": "jour",
    "non_previsible": "jour",
    "batch_a_exclure": "jour",
}


def maille_par_produit(synthese: pd.DataFrame) -> dict[str, str]:
    """Correspondance ``produit -> maille de prevision``, depuis les regimes 4a.

    L'affectation definitive sera arretee en session 4c ; celle-ci decoule
    mecaniquement de la proposition de `reports/synthese_4a.md`.
    """
    affectations = {
        str(ligne["produit"]): MAILLE_PAR_REGIME[ligne["regime_previsibilite"]]
        for _, ligne in synthese.iterrows()
    }
    logger.info(
        "Mailles affectees : %s",
        pd.Series(list(affectations.values())).value_counts().to_dict(),
    )
    return affectations


def construire_synthese(
    sparsite: pd.DataFrame,
    distribution: pd.DataFrame,
    cycle: pd.DataFrame,
    indicateurs: pd.DataFrame,
    config: dict,
) -> pd.DataFrame:
    """Assemble le tableau de synthese par produit et applique les deux classements.

    Returns
    -------
    pandas.DataFrame
        Une ligne par produit, triee par volume decroissant.
    """
    synthese = (
        distribution.merge(sparsite, on="produit")
        .merge(cycle, on="produit")
        .merge(indicateurs.drop(columns="nb_jours_actifs"), on="produit", how="left")
    )
    synthese = classer_regime(synthese, config)
    synthese = classer_previsibilite(synthese, config)
    return synthese.sort_values("volume_total", ascending=False).reset_index(drop=True)
