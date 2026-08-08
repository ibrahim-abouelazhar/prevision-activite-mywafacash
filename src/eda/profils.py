"""Profils d'activite et regroupement des produits (plan de travail 4.6).

Repond a la seconde moitie de la question de la session 4a : *les produits se
ressemblent-ils assez pour qu'un modele global multi-produits ait du sens ?*
(CDC section 5.4 retient le modele global a priori, cette etape le confirme ou
l'infirme.)

Tous les profils sont calcules sur des volumes NORMALISES : sans cela, la
comparaison entre un produit a 2,1 M de transactions et un produit a 26
opposerait des echelles, pas des formes.

IMPORTANT : les journees de bascule horaire doivent avoir ete retirees en amont
(``src.eda.chargement.exclure_journees_bascule``), sinon les creneaux 9 a 12
portent de faux creux et de faux pics.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from scipy.spatial.distance import pdist

logger = logging.getLogger(__name__)


def profil_journalier(
    panel: pd.DataFrame, produits: list[str] | None = None, par_type_de_jour: bool = True
) -> pd.DataFrame:
    """Journee type : distribution de l'activite par creneau (1 a 96).

    Renvoie la moyenne et les quartiles par creneau, ce qui permet de tracer une
    bande d'incertitude plutot qu'une courbe moyenne trompeuse : sur une serie
    intermittente, la moyenne peut etre non nulle la ou la mediane est a zero.

    Parameters
    ----------
    par_type_de_jour : bool
        Si ``True``, distingue semaine et week-end — les profils marocains y
        different nettement (le vendredi et le dimanche notamment).
    """
    travail = panel if produits is None else panel[panel["produit"].astype(str).isin(produits)]

    cles = ["produit", "slot"]
    if par_type_de_jour:
        cles.insert(1, "est_weekend")

    profil = (
        travail.groupby(cles, observed=True)["nb_transactions"]
        .agg(
            moyenne="mean",
            q25=lambda s: s.dropna().quantile(0.25) if s.notna().any() else np.nan,
            mediane="median",
            q75=lambda s: s.dropna().quantile(0.75) if s.notna().any() else np.nan,
            maximum="max",
        )
        .reset_index()
    )
    profil["produit"] = profil["produit"].astype(str)
    return profil


def matrice_heure_jour_semaine(
    panel: pd.DataFrame, normaliser: bool = True
) -> dict[str, pd.DataFrame]:
    """Matrice 7 jours x 24 heures par produit.

    Parameters
    ----------
    normaliser : bool
        Si ``True``, chaque matrice est divisee par son total : elle represente
        alors la REPARTITION de l'activite (somme = 1), comparable entre
        produits d'echelles tres differentes.

    Returns
    -------
    dict[str, pandas.DataFrame]
        Une matrice par produit, index = jour de semaine (0 = lundi),
        colonnes = heure (0 a 23).
    """
    agrege = (
        panel.groupby(["produit", "jour_semaine", "heure"], observed=True)["nb_transactions"]
        .sum()
        .reset_index()
    )

    matrices: dict[str, pd.DataFrame] = {}
    for produit, groupe in agrege.groupby("produit", observed=True):
        matrice = (
            groupe.pivot(index="jour_semaine", columns="heure", values="nb_transactions")
            .reindex(index=range(7), columns=range(24))
            .fillna(0)
            .astype("float64")
        )
        total = matrice.to_numpy().sum()
        if normaliser and total > 0:
            matrice = matrice / total
        matrices[str(produit)] = matrice

    return matrices


def matrice_des_profils(matrices: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Aplatit les matrices 7x24 en une table produits x 168 colonnes.

    Format d'entree de la classification ascendante hierarchique.
    """
    lignes = {nom: matrice.to_numpy().ravel() for nom, matrice in matrices.items()}
    return pd.DataFrame.from_dict(lignes, orient="index")


def classification_profils(
    profils: pd.DataFrame,
    nb_groupes: int = 4,
    methode: str = "average",
    metrique: str = "correlation",
) -> tuple[pd.Series, np.ndarray]:
    """Classification ascendante hierarchique des profils normalises.

    Volontairement simple et explicable (plan 4.6) : une CAH sur distance de
    correlation regroupe les produits dont la FORME de profil se ressemble,
    independamment de leur amplitude residuelle.

    Les produits sans aucune activite (profil nul) sont ecartes : leur distance
    de correlation n'est pas definie.

    Returns
    -------
    tuple[pandas.Series, numpy.ndarray]
        L'appartenance de chaque produit a un groupe, et la matrice de liaison
        (pour le dendrogramme).
    """
    exploitables = profils[profils.sum(axis=1) > 0]
    ecartes = sorted(set(profils.index) - set(exploitables.index))
    if ecartes:
        logger.warning("Profils nuls ecartes de la classification : %s", ecartes)

    # Une variance nulle (activite sur une seule cellule) rend la correlation
    # indefinie : un bruit infinitesimal deterministe la rend calculable sans
    # deplacer aucun profil reel.
    valeurs = exploitables.to_numpy(dtype="float64")
    constants = valeurs.std(axis=1) == 0
    if constants.any():
        valeurs[constants, 0] += 1e-12

    distances = pdist(valeurs, metric=metrique)
    liaison = linkage(distances, method=methode)
    groupes = fcluster(liaison, t=nb_groupes, criterion="maxclust")

    appartenance = pd.Series(groupes, index=exploitables.index, name="groupe_profil")
    logger.info(
        "CAH sur %d profils (%s, %s) -> %d groupes : %s",
        len(exploitables),
        methode,
        metrique,
        nb_groupes,
        appartenance.value_counts().sort_index().to_dict(),
    )
    return appartenance, liaison


def ordre_dendrogramme(liaison: np.ndarray, etiquettes: list[str]) -> list[str]:
    """Ordre des feuilles du dendrogramme, pour trier une heatmap de synthese."""
    arbre = dendrogram(liaison, labels=etiquettes, no_plot=True)
    return list(arbre["ivl"])


def profil_moyen_par_groupe(
    matrices: dict[str, pd.DataFrame], appartenance: pd.Series
) -> dict[int, pd.DataFrame]:
    """Profil 7x24 moyen de chaque groupe, pour caracteriser les classes."""
    moyens: dict[int, pd.DataFrame] = {}
    for groupe in sorted(appartenance.unique()):
        membres = appartenance[appartenance == groupe].index
        empile = np.stack([matrices[nom].to_numpy() for nom in membres])
        moyens[int(groupe)] = pd.DataFrame(
            empile.mean(axis=0), index=range(7), columns=range(24)
        )
    return moyens
