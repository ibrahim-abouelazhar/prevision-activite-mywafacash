"""ACF / PACF et choix des decalages candidats (plan de travail 4.5).

Sous-etape la plus directement utile : elle alimente ``features.lags_slots`` et
``features.rolling_windows`` de ``config/config.yaml``.

Deux lectures obligatoires
--------------------------
L'ACF est calculee **deux fois** :

1. sur la **serie brute** — elle y est ecrasee par le cycle journalier, qui
   domine tout et masque le reste. Utile pour confirmer la saisonnalite, inutile
   pour choisir des decalages ;
2. sur le **residu de la decomposition MSTL** (sous-etape 4.3) — une fois les
   cycles journalier et hebdomadaire retires, ne subsiste que la dependance
   court terme reellement exploitable. **C'est sur le residu que se lisent les
   decalages utiles.**

.. warning::

   **Fuite de donnees : le piege des fenetres glissantes.**

   L'horizon etant t+1, tous les decalages >= 1 sont legitimement disponibles a
   l'instant de la prediction : au moment de prevoir ``y[t+1]``, la valeur
   ``y[t]`` est connue. Aucun risque de fuite de ce cote.

   En revanche une moyenne mobile doit porter sur du passe **STRICT**. Ecrire
   ``y.rolling(4).mean()`` inclut l'instant courant dans la fenetre : la
   variable voit alors la cible qu'elle sert a predire. C'est la fuite la plus
   courante sur ce type de projet, et elle ne se manifeste que par des metriques
   anormalement bonnes.

   La forme correcte est ``y.groupby(produit).shift(1).rolling(4).mean()``, ou
   de facon equivalente ``rolling(..., closed="left")``. Le ``groupby`` par
   produit est tout aussi obligatoire : sans lui, la fenetre glissante deborde
   d'un produit sur le suivant. Ces regles seront verrouillees par les tests de
   l'etape 5.7.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import acf, pacf

logger = logging.getLogger(__name__)

# Nombre de decalages a explorer par maille : au moins DEUX cycles hebdomadaires.
NLAGS_PAR_MAILLE = {"15min": 2 * 672, "heure": 2 * 168, "jour": 60}

# Decalages a examiner en priorite, a CONFIRMER OU INFIRMER par les donnees.
# Aucun n'est retenu d'office : la liste ci-dessous ne fait que cadrer la lecture.
DECALAGES_PRIORITAIRES = {
    "15min": {
        1: "creneau precedent",
        2: "t-30 min",
        3: "t-45 min",
        4: "t-1 h",
        96: "meme creneau la veille",
        672: "meme creneau la semaine passee",
        1344: "meme creneau il y a deux semaines",
    },
    "heure": {
        1: "heure precedente",
        2: "t-2 h",
        3: "t-3 h",
        24: "meme heure la veille",
        168: "meme heure la semaine passee",
    },
    "jour": {
        1: "veille",
        7: "meme jour la semaine passee",
        14: "deux semaines",
        28: "quatre semaines",
    },
}


def autocorrelations(
    serie: pd.Series, nlags: int, methode_pacf: str = "ld"
) -> pd.DataFrame:
    """ACF et PACF d'une serie, avec la bande de confiance a 95 %.

    La serie ne doit pas contenir de valeur manquante : ``acf`` et ``pacf`` ne
    les acceptent pas (voir ``chargement.combler_pour_statsmodels``).

    ``methode_pacf="ld"`` (recursion de Levinson-Durbin) et non ``"ywm"`` : a la
    maille 15 min il faut 1 344 decalages pour couvrir deux cycles
    hebdomadaires, or Yule-Walker resout un systeme independant par ordre, soit
    un cout cubique en nombre de decalages. Mesure sur 55 008 points :
    **environ 325 s par produit en ``ywm``, contre 10 s en ``ld``**, la recursion
    de Levinson-Durbin obtenant tous les ordres en une seule passe. Les deux
    estimateurs sont equivalents a cette taille d'echantillon.

    Returns
    -------
    pandas.DataFrame
        Colonnes ``decalage``, ``acf``, ``pacf``, ``seuil_ic`` (bande a 95 %),
        ``acf_significatif``, ``pacf_significatif``.
    """
    valeurs = serie.to_numpy(dtype="float64")
    if np.isnan(valeurs).any():
        raise ValueError(
            "La serie contient des valeurs manquantes : appelez d'abord "
            "combler_pour_statsmodels()."
        )

    nlags = min(nlags, len(valeurs) // 2 - 1)
    coefficients_acf = acf(valeurs, nlags=nlags, fft=True)
    coefficients_pacf = pacf(valeurs, nlags=nlags, method=methode_pacf)

    seuil = 1.96 / np.sqrt(len(valeurs))
    table = pd.DataFrame(
        {
            "decalage": np.arange(nlags + 1),
            "acf": coefficients_acf,
            "pacf": coefficients_pacf,
            "seuil_ic": seuil,
        }
    )
    table["acf_significatif"] = table["acf"].abs() > seuil
    table["pacf_significatif"] = table["pacf"].abs() > seuil
    return table


def valeurs_aux_decalages(
    table: pd.DataFrame, decalages: dict[int, str]
) -> pd.DataFrame:
    """Extrait l'ACF et la PACF aux decalages prioritaires, avec leur libelle."""
    lignes = []
    for decalage, libelle in decalages.items():
        ligne = table[table["decalage"] == decalage]
        if ligne.empty:
            lignes.append({"decalage": decalage, "libelle": libelle,
                           "acf": np.nan, "pacf": np.nan, "hors_portee": True})
            continue
        lignes.append(
            {
                "decalage": decalage,
                "libelle": libelle,
                "acf": round(float(ligne["acf"].iloc[0]), 4),
                "pacf": round(float(ligne["pacf"].iloc[0]), 4),
                "acf_significatif": bool(ligne["acf_significatif"].iloc[0]),
                "pacf_significatif": bool(ligne["pacf_significatif"].iloc[0]),
                "hors_portee": False,
            }
        )
    return pd.DataFrame(lignes)


def pics_locaux(
    table: pd.DataFrame, colonne: str = "acf", nb: int = 12, decalage_min: int = 1
) -> pd.DataFrame:
    """Maxima locaux de l'ACF ou de la PACF, tries par amplitude.

    Complete la lecture des decalages prioritaires : un pic net a un decalage
    non anticipe est exactement ce qu'on cherche a ne pas manquer.
    """
    sous = table[table["decalage"] >= decalage_min].reset_index(drop=True)
    valeurs = sous[colonne].to_numpy()
    est_pic = np.r_[False, (valeurs[1:-1] > valeurs[:-2]) & (valeurs[1:-1] > valeurs[2:]), False]
    pics = sous[est_pic & (sous[colonne] > sous["seuil_ic"])]
    return pics.nlargest(nb, colonne)[["decalage", colonne, "seuil_ic"]].reset_index(drop=True)


def analyser_serie(
    serie_brute: pd.Series,
    residu: pd.Series | None,
    maille: str,
    nom: str,
) -> dict:
    """Analyse complete d'un produit : ACF/PACF brute et desaisonnalisee."""
    nlags = NLAGS_PAR_MAILLE[maille]
    decalages = DECALAGES_PRIORITAIRES[maille]

    brute = autocorrelations(serie_brute, nlags)
    resultat = {
        "produit": nom,
        "maille": maille,
        "nlags": int(brute["decalage"].max()),
        "table_brute": brute,
        "priorite_brute": valeurs_aux_decalages(brute, decalages),
        "pics_brute": pics_locaux(brute, "acf"),
    }

    if residu is not None:
        sur_residu = autocorrelations(residu, nlags)
        resultat.update(
            {
                "table_residu": sur_residu,
                "priorite_residu": valeurs_aux_decalages(sur_residu, decalages),
                "pics_residu": pics_locaux(sur_residu, "acf"),
                "pics_pacf_residu": pics_locaux(sur_residu, "pacf"),
            }
        )
    return resultat


def synthese_decalages(analyses: list[dict], sur_residu: bool = True) -> pd.DataFrame:
    """Agrege les valeurs d'ACF/PACF aux decalages prioritaires sur tous les produits.

    Un decalage n'est retenu que s'il porte du signal sur PLUSIEURS produits :
    le modele etant global multi-produits, une variable de decalage est
    construite pour tous a la fois. Un pic isole sur un seul produit ne
    justifierait pas d'en creer une.
    """
    cle = "priorite_residu" if sur_residu else "priorite_brute"
    lignes = []
    for analyse in analyses:
        if cle not in analyse:
            continue
        for _, ligne in analyse[cle].iterrows():
            lignes.append(
                {
                    "maille": analyse["maille"],
                    "produit": analyse["produit"],
                    "decalage": ligne["decalage"],
                    "libelle": ligne["libelle"],
                    "acf": ligne["acf"],
                    "pacf": ligne["pacf"],
                    "acf_significatif": ligne.get("acf_significatif", False),
                }
            )

    detail = pd.DataFrame(lignes)
    if detail.empty:
        return detail

    resume = (
        detail.groupby(["maille", "decalage", "libelle"], as_index=False)
        .agg(
            acf_median=("acf", "median"),
            acf_min=("acf", "min"),
            acf_max=("acf", "max"),
            pacf_median=("pacf", "median"),
            produits_significatifs=("acf_significatif", "sum"),
            produits_testes=("acf", "size"),
        )
        .sort_values(["maille", "decalage"])
    )
    resume["part_produits_significatifs"] = (
        100 * resume["produits_significatifs"] / resume["produits_testes"]
    ).round(1)
    return resume


def proposer_decalages(
    resume: pd.DataFrame, seuil_acf: float = 0.10, part_produits_min: float = 60.0
) -> dict[str, list[int]]:
    """PROPOSITION de ``lags_slots`` par maille, sur critere chiffre.

    Un decalage est retenu s'il satisfait les DEUX conditions :

    * ACF mediane sur le residu >= ``seuil_acf`` en valeur absolue — en deca, la
      variable n'apporterait qu'un bruit couteux en memoire ;
    * significatif sur au moins ``part_produits_min`` % des produits testes — le
      modele etant global, une variable construite pour tous doit servir a la
      plupart.

    Ce module PROPOSE ; la liste definitive est arretee avec l'encadrant et
    ecrite dans ``config/config.yaml`` (plan 4.11).
    """
    retenus: dict[str, list[int]] = {}
    for maille, groupe in resume.groupby("maille"):
        selection = groupe[
            (groupe["acf_median"].abs() >= seuil_acf)
            & (groupe["part_produits_significatifs"] >= part_produits_min)
        ]
        retenus[str(maille)] = sorted(int(d) for d in selection["decalage"])
        logger.info(
            "Maille %s : %d decalages retenus sur %d testes -> %s",
            maille,
            len(retenus[str(maille)]),
            len(groupe),
            retenus[str(maille)],
        )
    return retenus


def proposer_decalages_combine(
    resume_brut: pd.DataFrame,
    resume_residu: pd.DataFrame,
    seuil_residu: float = 0.10,
    seuil_brut: float = 0.30,
    part_produits_min: float = 60.0,
) -> pd.DataFrame:
    """PROPOSITION finale, croisant la serie brute et le residu desaisonnalise.

    Les deux lectures repondent a des questions DIFFERENTES, et le modele
    principal a besoin des deux :

    * le **residu** dit quels decalages portent de l'information *au-dela* de la
      saisonnalite. C'est la lecture pertinente pour un modele qui aurait deja
      retire les cycles ;
    * la **serie brute** dit quels decalages portent la saisonnalite *elle-meme*.
      Or un ensemble d'arbres ne decompose rien : il ne connaitra le cycle
      journalier que si on lui fournit le decalage correspondant. Ecarter le
      decalage 96 sous pretexte que MSTL l'a deja explique reviendrait a priver
      le modele du cycle journalier.

    Un decalage est donc retenu s'il est significatif sur au moins
    ``part_produits_min`` % des produits ET satisfait l'un des deux criteres
    d'amplitude. Le motif de retenue est journalise dans la colonne ``motif``.
    """
    cles = ["maille", "decalage", "libelle"]
    fusion = resume_residu.merge(
        resume_brut, on=cles, suffixes=("_residu", "_brut"), how="outer"
    )

    assez_partage = fusion["part_produits_significatifs_residu"].fillna(0) >= part_produits_min
    fort_sur_residu = fusion["acf_median_residu"].abs() >= seuil_residu
    fort_sur_brut = fusion["acf_median_brut"].abs() >= seuil_brut

    fusion["retenu"] = assez_partage & (fort_sur_residu | fort_sur_brut)
    fusion["motif"] = np.select(
        [
            ~fusion["retenu"],
            fort_sur_residu & fort_sur_brut,
            fort_sur_residu,
        ],
        ["ecarte", "structure court terme + saisonnalite", "structure court terme"],
        default="saisonnalite (portee par la serie brute)",
    )

    colonnes = [
        *cles,
        "acf_median_brut",
        "acf_median_residu",
        "pacf_median_residu",
        "part_produits_significatifs_residu",
        "retenu",
        "motif",
    ]
    resultat = fusion[[c for c in colonnes if c in fusion.columns]]
    return resultat.sort_values(["maille", "decalage"]).reset_index(drop=True)


def decalages_retenus(proposition: pd.DataFrame) -> dict[str, list[int]]:
    """Extrait le dictionnaire ``maille -> liste de decalages`` d'une proposition."""
    retenus = {}
    for maille, groupe in proposition[proposition["retenu"]].groupby("maille"):
        retenus[str(maille)] = sorted(int(d) for d in groupe["decalage"])
    logger.info("Decalages retenus par maille : %s", retenus)
    return retenus


def proposer_fenetres(decalages: dict[str, list[int]]) -> dict[str, list[int]]:
    """PROPOSITION de ``rolling_windows``, deduite des decalages retenus.

    Principe : une fenetre glissante resume ce qu'un decalage isole ne capte
    pas — le NIVEAU RECENT plutot qu'une valeur ponctuelle, moins bruitee sur
    une serie de comptage intermittente. On retient donc les fenetres alignees
    sur les cycles effectivement presents.

    RAPPEL IMPERATIF : toute fenetre se calcule sur du passe strict,
    ``shift(1)`` AVANT ``rolling`` (voir l'avertissement en tete de module).
    """
    cycles = {
        "15min": {"1 h": 4, "6 h": 24, "24 h": 96, "7 j": 672},
        "heure": {"3 h": 3, "12 h": 12, "24 h": 24, "7 j": 168},
        "jour": {"7 j": 7, "14 j": 14, "28 j": 28},
    }
    fenetres: dict[str, list[int]] = {}
    for maille, disponibles in cycles.items():
        if maille not in decalages:
            continue
        maximum = max(decalages[maille], default=0)
        fenetres[maille] = sorted(
            taille for taille in disponibles.values() if taille <= max(maximum, 1)
        )
    return fenetres
