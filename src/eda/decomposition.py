"""Decomposition saisonniere multiple (plan de travail 4.3).

Au pas de 15 minutes, la serie n'est pas mono-saisonniere : elle superpose un
cycle **journalier** de periode 96 et un cycle **hebdomadaire** de periode 672.
Une STL classique ne gere qu'une seule periodicite et attribuerait le cycle
hebdomadaire au residu. On utilise donc ``MSTL`` de statsmodels.

Enjeu pour l'etape 5 : la part de variance portee par chaque composante dicte
l'effort a mettre sur chaque famille de variables. Une saisonnalite
hebdomadaire faible ne justifierait pas de decalage a 7 jours.

Mesure de force retenue
-----------------------
Les composantes d'une decomposition additive ne sont pas orthogonales : leurs
parts de variance ne somment PAS a 100 %. On rapporte donc deux mesures :

* ``part_variance_*`` — ``Var(composante) / Var(serie)``, lisible mais non
  additive ;
* ``force_*`` — mesure de Hyndman & Athanasopoulos (*Forecasting: Principles
  and Practice*), ``max(0, 1 - Var(R) / Var(C + R))``, bornee dans [0, 1] et
  comparable entre series d'echelles differentes. **C'est celle qui fait foi.**
"""

from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import MSTL

logger = logging.getLogger(__name__)


def _force(composante: np.ndarray, residu: np.ndarray) -> float:
    """Force d'une composante au sens de Hyndman & Athanasopoulos."""
    variance_totale = np.var(composante + residu)
    if variance_totale == 0:
        return 0.0
    return float(max(0.0, 1.0 - np.var(residu) / variance_totale))


def decomposer(
    serie: pd.Series, periodes: tuple[int, ...], nom_produit: str | None = None
) -> dict:
    """Decompose une serie en tendance, saisonnalites multiples et residu.

    Parameters
    ----------
    serie : pandas.Series
        Serie a index regulier, SANS valeur manquante (voir
        ``chargement.combler_pour_statsmodels``).
    periodes : tuple[int, ...]
        Periodes saisonnieres, par exemple ``(96, 672)`` a la maille 15 min.

    Returns
    -------
    dict
        Composantes, mesures de variance et de force, et duree de calcul.
    """
    if serie.isna().any():
        raise ValueError(
            f"La serie contient {int(serie.isna().sum())} valeur(s) manquante(s). "
            "MSTL ne les accepte pas : appelez d'abord combler_pour_statsmodels()."
        )

    utilisables = [p for p in periodes if len(serie) >= 2 * p]
    ignorees = [p for p in periodes if p not in utilisables]
    if ignorees:
        logger.warning(
            "%s : periodes %s ignorees, moins de deux cycles complets sur %d points",
            nom_produit or serie.name,
            ignorees,
            len(serie),
        )
    if not utilisables:
        raise ValueError(
            f"Aucune periode exploitable parmi {periodes} sur {len(serie)} points."
        )

    depart = time.perf_counter()
    resultat = MSTL(serie, periods=tuple(utilisables)).fit()
    duree = time.perf_counter() - depart

    saisonnieres = resultat.seasonal
    if isinstance(saisonnieres, pd.Series):
        saisonnieres = saisonnieres.to_frame(name=f"seasonal_{utilisables[0]}")

    residu = resultat.resid.to_numpy()
    tendance = resultat.trend.to_numpy()
    variance_serie = float(np.var(serie.to_numpy()))

    mesures = {
        "produit": nom_produit or str(serie.name),
        "nb_points": len(serie),
        "periodes": utilisables,
        "periodes_ignorees": ignorees,
        "duree_s": round(duree, 1),
        "variance_serie": round(variance_serie, 4),
        "part_variance_tendance": _part(tendance, variance_serie),
        "part_variance_residu": _part(residu, variance_serie),
        "force_tendance": round(_force(tendance, residu), 4),
    }
    for periode, colonne in zip(utilisables, saisonnieres.columns, strict=True):
        composante = saisonnieres[colonne].to_numpy()
        mesures[f"part_variance_saison_{periode}"] = _part(composante, variance_serie)
        mesures[f"force_saison_{periode}"] = round(_force(composante, residu), 4)

    logger.info(
        "%s decompose en %.1f s | periodes=%s | force tendance=%.3f | residu=%.1f %%",
        mesures["produit"],
        duree,
        utilisables,
        mesures["force_tendance"],
        mesures["part_variance_residu"],
    )

    return {
        "mesures": mesures,
        "observed": serie,
        "trend": resultat.trend,
        "seasonal": saisonnieres,
        "resid": resultat.resid,
    }


def _part(composante: np.ndarray, variance_serie: float) -> float:
    """Part de variance d'une composante, en pourcentage de la variance totale."""
    if variance_serie == 0:
        return 0.0
    return round(100 * float(np.var(composante)) / variance_serie, 2)


def decomposer_plusieurs(
    series: dict[str, pd.Series],
    periodes_par_maille: dict[str, tuple[int, ...]],
    mailles: dict[str, str],
    methode_comblement: str = "interpolation_lineaire",
) -> tuple[pd.DataFrame, dict[str, dict]]:
    """Decompose plusieurs produits, chacun a sa maille.

    Returns
    -------
    tuple[pandas.DataFrame, dict]
        Le tableau des mesures (une ligne par produit) et les decompositions
        completes, indexees par produit — le residu servira a l'ACF/PACF
        desaisonnalisee de la sous-etape 4.5.
    """
    from src.eda.chargement import combler_pour_statsmodels

    lignes, decompositions = [], {}
    for produit, serie in series.items():
        maille = mailles[produit]
        comblee, rapport = combler_pour_statsmodels(serie, methode=methode_comblement)
        resultat = decomposer(comblee, periodes_par_maille[maille], nom_produit=produit)
        resultat["mesures"]["maille"] = maille
        resultat["mesures"]["points_combles"] = rapport["points_combles"]
        lignes.append(resultat["mesures"])
        decompositions[produit] = resultat

    tableau = pd.DataFrame(lignes)
    duree_totale = tableau["duree_s"].sum()
    logger.info(
        "%d decompositions terminees en %.0f s au total (%.0f s en moyenne)",
        len(tableau),
        duree_totale,
        duree_totale / max(len(tableau), 1),
    )
    return tableau, decompositions


def resume_des_forces(tableau: pd.DataFrame) -> pd.DataFrame:
    """Reordonne le tableau des mesures pour la lecture : forces d'abord."""
    colonnes_forces = [c for c in tableau.columns if c.startswith("force_")]
    colonnes_parts = [c for c in tableau.columns if c.startswith("part_variance_")]
    ordre = [
        "produit",
        "maille",
        "nb_points",
        "duree_s",
        *colonnes_forces,
        *colonnes_parts,
    ]
    return tableau[[c for c in ordre if c in tableau.columns]]
