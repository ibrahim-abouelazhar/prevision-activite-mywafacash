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

DETERMINISME DE L'ENCODAGE CYCLIQUE
-----------------------------------
Toutes les variables de ce module sont des **fonctions pures de l'horodatage**.
Pour un meme instant, elles valent la meme chose quel que soit le lot dans lequel
elles sont calculees — panel complet, sous-ensemble, ou ligne unique au service.

Cette propriete n'allait pas de soi : l'implementation initiale prenait pour
origine du cycle ``valeurs.min()``, c'est-a-dire le minimum PRESENT DANS LE LOT.
Sur un lot complet le defaut etait invisible, le minimum coincidant avec l'origine
reelle ; au service, scorer un seul creneau donnait a 18 h 00 l'encodage de
minuit. L'origine est desormais **declaree** (``ORIGINE_CRENEAU``,
``ORIGINE_JOUR_SEMAINE``) et le comportement est verrouille par
``tests/test_encodage_cyclique.py``.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Periode du cycle intra-journalier, par maille. La maille jour n'en a pas.
PERIODE_INTRA_JOURNALIERE = {"15min": 96, "heure": 24, "jour": None}
PERIODE_HEBDOMADAIRE = 7

# ORIGINE de chaque cycle — la valeur qui doit recevoir l'angle zero.
#
# Elle est DECLAREE et non deduite des donnees. C'est tout l'objet de la
# correction : une origine lue dans le lot (``valeurs.min()``) fait dependre la
# representation d'une meme heure du contenu du lot ou elle est calculee, et
# l'encodage produit au service ne correspond plus a celui vu a l'entrainement.
#
# Les valeurs ci-dessous ne sont pas choisies : elles sont celles du domaine.
#   * creneau a 15 min — la grille est en convention ``1-96``
#     (``config.grille.convention_slot``), le premier creneau porte donc le
#     numero 1 et represente 00 h 00 ;
#   * creneau a l'heure — ``heure`` est un numero d'heure, de 0 a 23 ;
#   * jour de semaine — ``dt.dayofweek``, lundi = 0.
#
# Elles reproduisent EXACTEMENT ce que l'ancienne implementation calculait sur un
# lot complet, ou ``min()`` tombait sur ces memes valeurs. Les jeux de variables
# deja construits restent donc valides au bit pres (verifie par test).
ORIGINE_CRENEAU = {"15min": 1, "heure": 0}
ORIGINE_JOUR_SEMAINE = 0


def _cyclique(
    valeurs: pd.Series, periode: int, prefixe: str, origine: int
) -> pd.DataFrame:
    """Encode une variable cyclique en sinus et cosinus.

    L'angle vaut ``2*pi*(valeur - origine)/periode``, ou ``origine`` est une
    constante DECLAREE par l'appelant — jamais une statistique du lot.

    .. warning::

       **Aucune statistique des donnees ne doit intervenir ici.** Une origine
       calculee par ``valeurs.min()`` (ou ``max``, ``mean``, ``std``) rendrait
       l'encodage dependant du lot : la meme heure recevrait deux representations
       differentes selon les autres lignes presentes. C'est precisement le defaut
       corrige, et il ne se manifestait qu'au service — jamais a l'entrainement,
       ou le lot complet contient toujours l'origine reelle.

    La fonction est ainsi une **pure fonction de la valeur temporelle et de la
    periode** : elle donne le meme resultat sur un panel complet, sur un
    sous-ensemble, et sur une ligne unique.
    """
    angle = 2 * np.pi * (valeurs.astype("float64") - origine) / periode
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
            [
                resultat,
                _cyclique(
                    resultat["creneau"], periode, "creneau", ORIGINE_CRENEAU[maille]
                ),
            ],
            axis=1,
        )

    # --- Cycle hebdomadaire --------------------------------------------------
    resultat["jour_semaine"] = dates.dt.dayofweek.astype("int8")
    resultat = pd.concat(
        [
            resultat,
            _cyclique(
                resultat["jour_semaine"], PERIODE_HEBDOMADAIRE, "jour_semaine",
                ORIGINE_JOUR_SEMAINE,
            ),
        ],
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
