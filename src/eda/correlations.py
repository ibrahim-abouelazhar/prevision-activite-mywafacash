"""Correlations inter-produits (plan de travail 4.8).

Trois analyses distinctes :

a) **matrice de correlation** entre produits — des variables croisees
   peuvent-elles apporter du signal a l'etape 5 ?
b) **correlation croisee sur les extournes** — une extourne est l'annulation
   d'une operation : elle n'est pas une demande client, elle est engendree
   mecaniquement par une transaction anterieure. Si l'hypothese se confirme, ces
   produits ne doivent pas etre modelises comme des series autonomes ;
c) **detection des renommages de libelle** — un meme service scinde en deux
   demi-historiques par un changement de libelle serait inexploitable des deux
   cotes.

.. warning::

   Toute variable croisee retenue a l'etape 5 devra porter sur des valeurs
   **strictement passees** du produit amont (decalage >= 1). Une correlation
   instantanee (decalage 0), aussi forte soit-elle, n'est pas exploitable : au
   moment de prevoir ``y[t+1]``, le volume du produit amont a ``t+1`` n'est pas
   connu. Les correlations au decalage 0 sont calculees ici a titre
   DESCRIPTIF uniquement.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

logger = logging.getLogger(__name__)


def matrice_volumes(
    panel: pd.DataFrame, maille: str = "jour", produits: list[str] | None = None
) -> pd.DataFrame:
    """Table horodatage x produit des volumes, a la maille demandee."""
    from src.eda.chargement import agreger_par_heure, agreger_par_jour

    if maille == "jour":
        agrege = agreger_par_jour(panel)
        agrege["horodatage"] = agrege["date"]
    elif maille == "heure":
        agrege = agreger_par_heure(panel)
        agrege["horodatage"] = agrege["date"] + pd.to_timedelta(agrege["heure"], unit="h")
    elif maille == "15min":
        agrege = panel.assign(
            horodatage=panel["date"] + pd.to_timedelta((panel["slot"] - 1) * 15, unit="m")
        )
    else:
        raise ValueError(f"Maille inconnue : {maille!r}")

    agrege["produit"] = agrege["produit"].astype(str)
    if produits is not None:
        agrege = agrege[agrege["produit"].isin(produits)]

    table = agrege.pivot_table(
        index="horodatage", columns="produit", values="nb_transactions", aggfunc="sum"
    )
    return table.astype("float64")


def matrice_correlation(
    volumes: pd.DataFrame, methode: str = "spearman", volume_min: int = 100
) -> pd.DataFrame:
    """Correlation entre produits, sur les volumes.

    ``spearman`` par defaut : la relation entre produits de comptage
    intermittents n'a aucune raison d'etre lineaire, et Pearson serait dicte par
    quelques journees extremes (batches, rattrapages). Une correlation de rang
    est plus robuste ici.

    Les produits sous ``volume_min`` sont ecartes : une correlation calculee sur
    une poignee de transactions n'a pas de sens.
    """
    retenus = volumes.columns[volumes.sum() >= volume_min]
    ecartes = sorted(set(volumes.columns) - set(retenus))
    if ecartes:
        logger.info("Produits ecartes de la matrice (volume < %d) : %s", volume_min, ecartes)
    return volumes[retenus].corr(method=methode)


def groupes_correles(
    correlation: pd.DataFrame, seuil: float = 0.7, nb_groupes: int | None = None
) -> pd.Series:
    """Regroupe les produits fortement lies, par CAH sur distance ``1 - |rho|``.

    Le critere par defaut coupe l'arbre a la distance ``1 - seuil`` : deux
    produits d'un meme groupe ont donc une correlation d'au moins ``seuil`` en
    valeur absolue avec au moins un autre membre.
    """
    distance = 1 - correlation.abs()
    np.fill_diagonal(distance.to_numpy(), 0.0)
    condensee = squareform(distance.to_numpy(), checks=False)
    liaison = linkage(condensee, method="average")

    if nb_groupes is not None:
        etiquettes = fcluster(liaison, t=nb_groupes, criterion="maxclust")
    else:
        etiquettes = fcluster(liaison, t=1 - seuil, criterion="distance")

    groupes = pd.Series(etiquettes, index=correlation.index, name="groupe")
    logger.info(
        "Groupes de produits correles (seuil %.2f) : %s",
        seuil,
        groupes.value_counts().sort_index().to_dict(),
    )
    return groupes


def paires_fortement_correlees(
    correlation: pd.DataFrame, seuil: float = 0.7
) -> pd.DataFrame:
    """Liste des paires depassant le seuil, triee par correlation decroissante."""
    lignes = []
    noms = list(correlation.columns)
    for i, gauche in enumerate(noms):
        for droite in noms[i + 1 :]:
            rho = float(correlation.loc[gauche, droite])
            if abs(rho) >= seuil:
                lignes.append({"produit_a": gauche, "produit_b": droite,
                               "correlation": round(rho, 4)})
    return pd.DataFrame(lignes).sort_values(
        "correlation", key=abs, ascending=False
    ).reset_index(drop=True)


# --- b) Correlation croisee -------------------------------------------------


def correlation_croisee(
    cible: pd.Series, amont: pd.Series, decalages: range, methode: str = "spearman"
) -> pd.DataFrame:
    """Correlation entre ``cible[t]`` et ``amont[t - k]`` pour chaque decalage k.

    Un decalage positif signifie que l'amont PRECEDE la cible : c'est le sens
    exploitable pour la prevision. Le decalage 0 est descriptif seulement (voir
    l'avertissement en tete de module).
    """
    aligne = pd.concat([cible.rename("cible"), amont.rename("amont")], axis=1).dropna()
    lignes = []
    for k in decalages:
        decale = aligne["amont"].shift(k)
        paire = pd.concat([aligne["cible"], decale], axis=1).dropna()
        if len(paire) < 30 or paire.iloc[:, 1].nunique() < 2:
            lignes.append({"decalage": k, "correlation": np.nan, "nb_points": len(paire)})
            continue
        rho = paire.iloc[:, 0].corr(paire.iloc[:, 1], method=methode)
        lignes.append({"decalage": k, "correlation": round(float(rho), 4),
                       "nb_points": len(paire)})
    return pd.DataFrame(lignes)


def chercher_produit_amont(
    volumes: pd.DataFrame,
    produit_cible: str,
    decalages: range,
    volume_min: int = 100,
    methode: str = "spearman",
) -> pd.DataFrame:
    """Cherche quel produit explique le mieux la cible, et a quel decalage.

    Concu pour les extournes et, plus generalement, pour les produits classes
    ``indetermine`` en session 4a : ce sont les candidats a une modelisation
    comme FONCTION d'un volume amont plutot que comme serie autonome.

    Returns
    -------
    pandas.DataFrame
        Une ligne par produit amont candidat : meilleur decalage, correlation a
        ce decalage, et correlation au decalage 0 pour comparaison.
    """
    if produit_cible not in volumes.columns:
        raise ValueError(f"Produit absent : {produit_cible!r}")

    cible = volumes[produit_cible]
    lignes = []
    for amont in volumes.columns:
        if amont == produit_cible or volumes[amont].sum() < volume_min:
            continue
        croisee = correlation_croisee(cible, volumes[amont], decalages, methode)
        exploitables = croisee[croisee["decalage"] >= 1].dropna(subset=["correlation"])
        if exploitables.empty:
            continue
        meilleure = exploitables.loc[exploitables["correlation"].abs().idxmax()]
        au_zero = croisee.loc[croisee["decalage"] == 0, "correlation"]
        lignes.append(
            {
                "produit_amont": amont,
                "meilleur_decalage": int(meilleure["decalage"]),
                "correlation": float(meilleure["correlation"]),
                "correlation_decalage_0": float(au_zero.iloc[0]) if len(au_zero) else np.nan,
                "nb_points": int(meilleure["nb_points"]),
            }
        )

    resultat = pd.DataFrame(lignes)
    if resultat.empty:
        return resultat
    return resultat.reindex(
        resultat["correlation"].abs().sort_values(ascending=False).index
    ).reset_index(drop=True)


# --- c) Detection des renommages de libelle ---------------------------------


def paires_de_renommage_candidates(
    panel: pd.DataFrame,
    synthese: pd.DataFrame,
    tolerance_jours: int = 15,
    volume_min: int = 20,
) -> pd.DataFrame:
    """Cherche les paires (produit eteint -> produit naissant) d'un meme service.

    Un renommage de libelle scinde un service en deux demi-historiques : le
    premier s'arrete, le second demarre quelques jours plus tard. Non detecte,
    aucun des deux n'est exploitable.

    Trois indices sont mesures pour chaque paire candidate :

    * **proximite temporelle** — l'ecart entre la derniere activite de l'un et
      la premiere de l'autre est inferieur a ``tolerance_jours`` ;
    * **continuite de niveau** — rapport des volumes journaliers medians de part
      et d'autre de la jointure. Proche de 1 pour un renommage ;
    * **similarite de forme** — correlation des profils intra-journaliers
      NORMALISES. Proche de 1 pour un meme service.

    Ce module ne fusionne RIEN : la fusion suppose une confirmation metier.
    """
    from src.eda.profils import matrice_heure_jour_semaine

    infos = synthese.set_index("produit")
    eteints = infos[infos["statut_cycle_de_vie"].isin(["eteint", "naissant_eteint"])]
    naissants = infos[infos["statut_cycle_de_vie"].isin(["naissant", "naissant_eteint"])]

    matrices = matrice_heure_jour_semaine(panel, normaliser=True)
    journalier = matrice_volumes(panel, maille="jour")

    lignes = []
    for nom_eteint, ligne_eteint in eteints.iterrows():
        fin = pd.Timestamp(ligne_eteint["derniere_transaction"])
        for nom_naissant, ligne_naissant in naissants.iterrows():
            if nom_naissant == nom_eteint:
                continue
            debut = pd.Timestamp(ligne_naissant["premiere_transaction"])
            ecart = (debut - fin).days
            if min(ligne_eteint["volume_total"], ligne_naissant["volume_total"]) < volume_min:
                continue

            niveau_avant = _niveau_median_autour(journalier, nom_eteint, fin, avant=True)
            niveau_apres = _niveau_median_autour(journalier, nom_naissant, debut, avant=False)
            forme = _similarite_de_forme(matrices, nom_eteint, nom_naissant)

            lignes.append(
                {
                    "produit_eteint": nom_eteint,
                    "produit_naissant": nom_naissant,
                    "derniere_activite": str(fin.date()),
                    "premiere_activite": str(debut.date()),
                    "ecart_jours": ecart,
                    "dans_tolerance": bool(abs(ecart) <= tolerance_jours),
                    "niveau_avant": round(niveau_avant, 3),
                    "niveau_apres": round(niveau_apres, 3),
                    "rapport_niveau": (
                        round(niveau_apres / niveau_avant, 3) if niveau_avant else np.nan
                    ),
                    "similarite_profil": round(forme, 4),
                    "volume_eteint": int(ligne_eteint["volume_total"]),
                    "volume_naissant": int(ligne_naissant["volume_total"]),
                }
            )

    resultat = pd.DataFrame(lignes)
    if resultat.empty:
        logger.info("Aucune paire evaluable (%d eteints x %d naissants)", len(eteints), len(naissants))
        return resultat

    # Toutes les paires sont renvoyees, avec le drapeau `dans_tolerance` : un
    # resultat negatif n'est credible que si l'on montre les paires les plus
    # proches et leur ecart, plutot qu'un tableau vide.
    resultat = resultat.sort_values(
        ["dans_tolerance", "similarite_profil"], ascending=[False, False]
    ).reset_index(drop=True)
    logger.info(
        "%d paire(s) dans la tolerance de +/- %d jours sur %d paires evaluees "
        "(%d eteints x %d naissants)",
        int(resultat["dans_tolerance"].sum()),
        tolerance_jours,
        len(resultat),
        len(eteints),
        len(naissants),
    )
    return resultat


def _niveau_median_autour(
    journalier: pd.DataFrame, produit: str, date: pd.Timestamp, avant: bool, jours: int = 30
) -> float:
    """Volume journalier median dans les ``jours`` precedant ou suivant une date."""
    if produit not in journalier.columns:
        return float("nan")
    serie = journalier[produit].dropna()
    if avant:
        fenetre = serie[(serie.index <= date) & (serie.index > date - pd.Timedelta(days=jours))]
    else:
        fenetre = serie[(serie.index >= date) & (serie.index < date + pd.Timedelta(days=jours))]
    actifs = fenetre[fenetre > 0]
    return float(actifs.median()) if len(actifs) else 0.0


def _similarite_de_forme(matrices: dict[str, pd.DataFrame], gauche: str, droite: str) -> float:
    """Correlation entre deux profils heure x jour de semaine normalises."""
    if gauche not in matrices or droite not in matrices:
        return float("nan")
    a = matrices[gauche].to_numpy().ravel()
    b = matrices[droite].to_numpy().ravel()
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])
