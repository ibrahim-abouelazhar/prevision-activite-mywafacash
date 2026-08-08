"""Re-agregation du panel 15 minutes vers les mailles horaire et journaliere.

Sous-etape 5.0 (note de cadrage 6.4, point 5.9 nouveau). Le panel de reference
reste ``data/processed/panel_15min.parquet`` ; les deux autres mailles en
decoulent par simple somme.

Le 5.9 prevoyait aussi une fonction de DESAGREGATION pour la restitution. Elle
n'est plus une etape du pipeline : la restitution est egale a la maille de
modelisation (decision D-003 de ``docs/decisions.md``, qui remplace D-052). La
desagregation devient un utilitaire d'affichage, appele uniquement pour le
produit batch ``Virement recu`` — dont le placement sur le creneau 17 est exact
et connu, non infere d'un profil. Le reste de la section 5.0 est inchange.

+---------+--------------------+
| Maille  | Lignes attendues   |
+=========+====================+
| 15 min  | 2 530 368          |
| heure   |   632 592          |
| jour    |    26 358          |
+---------+--------------------+

PROPAGATION DES VALEURS INCONNUES
---------------------------------
Si une periode agregee contient **au moins un** creneau a ``pd.NA``, elle vaut
``pd.NA`` et son ``donnee_suspecte`` vaut ``True``.

Sommer en ignorant le manquant produirait un total **faussement bas** : une heure
dont un quart d'heure est inconnu n'est pas une heure dont on connait le total,
c'est une heure partiellement inconnue. Le modele apprendrait une baisse
d'activite qui n'a jamais eu lieu — exactement la confusion que le contrat
zero/NaN existe pour empecher.
"""

from __future__ import annotations

import logging

import pandas as pd

from src.config_loader import MAILLES

logger = logging.getLogger(__name__)

# Cle temporelle de chaque maille, en plus de `produit`.
CLES_PAR_MAILLE = {
    "15min": ["date", "slot"],
    "heure": ["date", "heure"],
    "jour": ["date"],
}

# Colonnes conservees telles quelles (constantes au sein d'un produit).
COLONNES_PRODUIT = ["dans_perimetre"]


def lignes_attendues(config: dict, maille: str, nb_produits: int, nb_jours: int) -> int:
    """Nombre de lignes attendu apres re-agregation, pour controle d'integrite."""
    slots_par_jour = config["grille"]["slots_par_jour"]
    periodes = {"15min": slots_par_jour, "heure": 24, "jour": 1}[maille]
    return nb_produits * nb_jours * periodes


def reagreger(panel: pd.DataFrame, maille: str, config: dict) -> pd.DataFrame:
    """Agrege le panel 15 minutes a la maille demandee.

    Parameters
    ----------
    panel : pandas.DataFrame
        Panel au pas de 15 minutes, colonnes ``produit``, ``date``, ``slot``,
        ``nb_transactions`` (``Int32``), ``donnee_suspecte``.
    maille : str
        ``"15min"``, ``"heure"`` ou ``"jour"``.

    Returns
    -------
    pandas.DataFrame
        Panel a la maille demandee, ``nb_transactions`` toujours en ``Int32``.
    """
    if maille not in MAILLES:
        raise ValueError(f"Maille inconnue : {maille!r}. Attendu : {list(MAILLES)}")

    travail = panel.copy()
    if "heure" not in travail.columns:
        minutes = config["grille"]["slots_par_jour"] and 1440 // config["grille"]["slots_par_jour"]
        travail["heure"] = ((travail["slot"] - 1) * minutes // 60).astype("int8")

    if maille == "15min":
        resultat = travail.copy()
    else:
        cles = ["produit", *CLES_PAR_MAILLE[maille]]
        # `min_count=1` n'aiderait pas : il ne distingue pas « tout est NA » de
        # « une partie est NA ». On compte donc explicitement les inconnus.
        travail["_inconnu"] = travail["nb_transactions"].isna()
        agrege = (
            travail.groupby(cles, observed=True)
            .agg(
                nb_transactions=("nb_transactions", "sum"),
                _inconnus=("_inconnu", "sum"),
                dans_perimetre=("dans_perimetre", "first"),
            )
            .reset_index()
        )
        partiellement_inconnues = agrege["_inconnus"] > 0
        agrege["nb_transactions"] = agrege["nb_transactions"].astype("Int32")
        agrege.loc[partiellement_inconnues, "nb_transactions"] = pd.NA
        agrege["donnee_suspecte"] = partiellement_inconnues
        resultat = agrege.drop(columns="_inconnus")

    resultat["nb_transactions"] = resultat["nb_transactions"].astype("Int32")
    resultat["produit"] = resultat["produit"].astype("category")
    resultat = resultat.sort_values(["produit", *CLES_PAR_MAILLE[maille]]).reset_index(drop=True)

    attendu = lignes_attendues(
        config, maille, resultat["produit"].nunique(), resultat["date"].nunique()
    )
    if len(resultat) != attendu:
        raise ValueError(
            f"Re-agregation a la maille {maille} : {len(resultat)} lignes obtenues "
            f"contre {attendu} attendues. La grille n'est pas complete."
        )

    logger.info(
        "Re-agregation %s : %d lignes | %d inconnues (%.4f %%) | total %d transactions",
        maille,
        len(resultat),
        int(resultat["nb_transactions"].isna().sum()),
        100 * float(resultat["nb_transactions"].isna().mean()),
        int(resultat["nb_transactions"].sum()),
    )
    return resultat


def horodatage(df: pd.DataFrame, maille: str, config: dict) -> pd.Series:
    """Horodatage complet d'une ligne, quelle que soit la maille.

    Sert de cle de tri unique pour les decalages : sans horodatage explicite,
    un tri sur ``(date, slot)`` et un tri sur ``(date, heure)`` n'ont pas la
    meme granularite et le ``shift`` ne designerait pas la meme duree.
    """
    if maille == "15min":
        minutes = 1440 // config["grille"]["slots_par_jour"]
        return df["date"] + pd.to_timedelta((df["slot"] - 1) * minutes, unit="m")
    if maille == "heure":
        return df["date"] + pd.to_timedelta(df["heure"], unit="h")
    return df["date"]


def charger_ou_reagreger(config: dict, maille: str) -> pd.DataFrame:
    """Charge le panel 15 minutes et le re-agrege a la maille demandee."""
    from src.eda.chargement import charger_panel

    panel = charger_panel(config)
    return reagreger(panel, maille, config)
