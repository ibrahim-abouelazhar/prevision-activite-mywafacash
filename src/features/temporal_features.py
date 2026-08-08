"""Variables temporelles cycliques (sous-etape 5.1).

Aucune de ces variables n'est apprise : elles sont toutes deduites de
l'horodatage, donc sans aucun risque de fuite.

LES DEUX FORMES SONT PRODUITES
------------------------------
Chaque variable cyclique existe sous deux formes :

* **entier brut** — ``creneau``, ``jour_semaine`` ;
* **couple sinus/cosinus** — ``creneau_sin``/``creneau_cos``, etc.

L'encodage cyclique est indispensable aux modeles lineaires et aux reseaux, pour
lesquels le creneau 96 et le creneau 1 doivent etre voisins. Il n'apporte en
revanche presque rien aux arbres, qui decoupent tres bien une variable ordinale
et peuvent isoler n'importe quel intervalle par des seuils successifs.

**L'arbitrage se fera par l'analyse d'importance de l'etape 8.4.** Les deux
formes sont donc construites, aucune n'est choisie ici.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Periode du cycle intra-journalier, par maille. La maille jour n'en a pas.
PERIODE_INTRA_JOURNALIERE = {"15min": 96, "heure": 24, "jour": None}
PERIODE_HEBDOMADAIRE = 7


def _cyclique(valeurs: pd.Series, periode: int, prefixe: str) -> pd.DataFrame:
    """Encode une variable cyclique en sinus et cosinus.

    Les valeurs sont ramenees a une base zero avant normalisation : le creneau
    du panel commence a 1, le jour de semaine a 0.
    """
    angle = 2 * np.pi * (valeurs - valeurs.min()) / periode
    return pd.DataFrame(
        {
            f"{prefixe}_sin": np.sin(angle).astype("float32"),
            f"{prefixe}_cos": np.cos(angle).astype("float32"),
        },
        index=valeurs.index,
    )


def ajouter_variables_temporelles(
    df: pd.DataFrame, maille: str, config: dict
) -> pd.DataFrame:
    """Ajoute les variables temporelles cycliques et de position dans le mois."""
    resultat = df.copy()
    dates = resultat["date"]

    # --- Cycle intra-journalier ---------------------------------------------
    periode = PERIODE_INTRA_JOURNALIERE[maille]
    if periode is not None:
        creneau = resultat["slot"] if maille == "15min" else resultat["heure"]
        resultat["creneau"] = creneau.astype("int16")
        resultat = pd.concat(
            [resultat, _cyclique(resultat["creneau"], periode, "creneau")], axis=1
        )

    # --- Cycle hebdomadaire --------------------------------------------------
    resultat["jour_semaine"] = dates.dt.dayofweek.astype("int8")
    resultat = pd.concat(
        [resultat, _cyclique(resultat["jour_semaine"], PERIODE_HEBDOMADAIRE, "jour_semaine")],
        axis=1,
    )
    # Le dimanche est le seul jour reellement a part (ratio 0,55 mesure en 4.7) ;
    # le samedi est un jour ouvre au Maroc. `est_weekend` est construit pour
    # comparaison, mais `jour_semaine` porte davantage d'information.
    resultat["est_weekend"] = (resultat["jour_semaine"] >= 5).astype("int8")
    resultat["est_dimanche"] = (resultat["jour_semaine"] == 6).astype("int8")

    # --- Position dans le mois -----------------------------------------------
    resultat["jour_du_mois"] = dates.dt.day.astype("int8")
    resultat["jours_depuis_debut_mois"] = (dates.dt.day - 1).astype("int8")
    resultat["jours_avant_fin_mois"] = (dates.dt.days_in_month - dates.dt.day).astype("int8")
    resultat["mois"] = dates.dt.month.astype("int8")

    ajoutees = [c for c in resultat.columns if c not in df.columns]
    logger.info("Variables temporelles ajoutees (%d) : %s", len(ajoutees), ajoutees)
    return resultat


def colonnes_produites(maille: str) -> list[str]:
    """Liste des colonnes que :func:`ajouter_variables_temporelles` ajoute."""
    colonnes = [
        "jour_semaine", "jour_semaine_sin", "jour_semaine_cos",
        "est_weekend", "est_dimanche",
        "jour_du_mois", "jours_depuis_debut_mois", "jours_avant_fin_mois", "mois",
    ]
    if PERIODE_INTRA_JOURNALIERE[maille] is not None:
        colonnes = ["creneau", "creneau_sin", "creneau_cos", *colonnes]
    return colonnes
