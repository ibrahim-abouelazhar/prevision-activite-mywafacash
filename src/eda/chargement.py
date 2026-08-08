"""Chargement du panel agrege et preparation commune a toutes les sessions d'EDA.

Point d'entree unique : ``data/processed/panel_15min.parquet``. Le fichier
source de 801 Mo n'est JAMAIS relu — les 2,5 M de lignes du panel tiennent en
memoire.

Contrat de donnees respecte partout (voir ``src/data/aggregation.py``) :

* ``nb_transactions`` en ``Int32`` nullable ;
* ``0`` = absence REELLE d'activite ;
* ``pd.NA`` = valeur INCONNUE (creneau declare suspect), jamais remplacee par
  zero, toujours exclue des statistiques.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

MINUTES_PAR_CRENEAU = 15


def charger_panel(config: dict, chemin: str | Path | None = None) -> pd.DataFrame:
    """Charge le panel 15 minutes et enrichit les colonnes temporelles derivees.

    Ajoute ``heure`` (0-23), ``jour_semaine`` (0 = lundi) et ``est_weekend``,
    toutes deductibles de ``slot`` et ``date`` — donc sans aucun risque de
    fuite : ce ne sont pas des variables construites, seulement des lectures
    differentes de l'horodatage.

    Parameters
    ----------
    config : dict
        Configuration chargee par ``src.config_loader.load_config``.
    chemin : str | Path, optionnel
        Surcharge de ``chemins.panel_parquet`` (reserve aux tests).

    Returns
    -------
    pandas.DataFrame
        Le panel, ``nb_transactions`` toujours en ``Int32``.
    """
    chemin = Path(chemin or config["chemins"]["panel_parquet"])
    if not chemin.exists():
        raise FileNotFoundError(
            f"Panel introuvable : {chemin.resolve()}. "
            "Executez d'abord `python -m src.data.aggregation`."
        )

    panel = pd.read_parquet(chemin)

    if panel["nb_transactions"].dtype != "Int32":
        raise ValueError(
            f"Contrat de donnees rompu : nb_transactions est en "
            f"{panel['nb_transactions'].dtype} au lieu de Int32. "
            "Un type non nullable ne peut pas distinguer un zero d'une valeur inconnue."
        )

    panel["heure"] = ((panel["slot"] - 1) * MINUTES_PAR_CRENEAU // 60).astype("int8")
    panel["jour_semaine"] = panel["date"].dt.dayofweek.astype("int8")
    panel["est_weekend"] = panel["jour_semaine"] >= 5

    logger.info(
        "Panel charge : %d lignes | %d produits | %d dates | %d creneaux inconnus (pd.NA)",
        len(panel),
        panel["produit"].nunique(),
        panel["date"].nunique(),
        int(panel["nb_transactions"].isna().sum()),
    )
    return panel


def journees_bascule(config: dict) -> pd.DatetimeIndex:
    """Dates de bascule horaire declarees dans ``eda.journees_bascule_horaire``."""
    return pd.DatetimeIndex(pd.to_datetime(config["eda"]["journees_bascule_horaire"]))


def exclure_journees_bascule(
    panel: pd.DataFrame, config: dict
) -> tuple[pd.DataFrame, dict]:
    """Retire les journees de changement d'heure marocain.

    POURQUOI c'est indispensable (voir ``reports/changement_heure.md``) :
    ``MN_date_op`` est en heure locale murale. Les journees de retour a GMT+1
    n'ont que 23 heures reelles — les 4 creneaux de 02h00 a 03h00 y sont
    **faussement vides**, la complementation de grille les ayant remplis de
    zeros. Symetriquement, les journees de passage a GMT+0 comptent 25 heures :
    les 4 memes creneaux y agregent **deux heures physiques**.

    Les conserver produirait de faux creux et de faux pics dans tout profil
    intra-journalier, et fausserait la sparsite au pas de 15 minutes.

    Returns
    -------
    tuple[pandas.DataFrame, dict]
        Le panel filtre, et un rapport d'exclusion (dates, lignes, transactions)
        a citer explicitement dans le notebook.
    """
    bascules = journees_bascule(config)
    masque = panel["date"].isin(bascules)

    rapport = {
        "dates_exclues": [str(d.date()) for d in bascules],
        "lignes_exclues": int(masque.sum()),
        "transactions_exclues": int(panel.loc[masque, "nb_transactions"].sum()),
        "jours_restants": int(panel.loc[~masque, "date"].nunique()),
    }
    logger.info(
        "Journees de bascule horaire exclues : %s (%d lignes, %d transactions)",
        rapport["dates_exclues"],
        rapport["lignes_exclues"],
        rapport["transactions_exclues"],
    )
    return panel.loc[~masque].copy(), rapport


def rapport_valeurs_inconnues(panel: pd.DataFrame) -> dict:
    """Denombre les creneaux a ``pd.NA``, exclus de toute statistique.

    Vaut zero tant que ``anomalies.periodes_suspectes`` est vide. Ce compte doit
    etre cite dans le notebook : une statistique calculee sur un panel amoindri
    sans qu'on le dise serait trompeuse.
    """
    manquants = panel["nb_transactions"].isna()
    return {
        "creneaux_inconnus": int(manquants.sum()),
        "part_pct": round(100 * manquants.mean(), 6),
        "produits_touches": int(panel.loc[manquants, "produit"].nunique()),
        "jours_touches": int(panel.loc[manquants, "date"].nunique()),
    }


HEURE_BASCULE = 2
"""Heure locale a laquelle s'operent les bascules horaires marocaines.

Ce n'est pas un parametre reglable mais un FAIT JURIDIQUE : les arretes fixent
le changement a 03h00 -> 02h00 (passage a GMT+0) et 02h00 -> 03h00 (retour a
GMT+1). La tranche 02h00-03h00 est donc la seule touchee, quel que soit le sens.

:func:`verifier_creneaux_bascule` transforme cette constante en assertion
verifiee sur les donnees plutot qu'en hypothese.
"""


def creneaux_bascule(config: dict) -> list[int]:
    """Index des creneaux couvrant l'heure de bascule (02h00-03h00).

    Derives de ``grille.slots_par_jour`` : avec 96 creneaux de 15 minutes, la
    tranche 02h00-03h00 correspond aux creneaux 9 a 12.
    """
    slots_par_jour = config["grille"]["slots_par_jour"]
    par_heure = slots_par_jour // 24
    premier = HEURE_BASCULE * par_heure + 1
    return list(range(premier, premier + par_heure))


def verifier_creneaux_bascule(panel: pd.DataFrame, config: dict) -> dict:
    """Verifie EMPIRIQUEMENT que les creneaux de bascule sont les bons.

    Sur les journees de retour a GMT+1, l'heure 02h00-03h00 n'a pas existe :
    les creneaux correspondants doivent etre a zero pour TOUS les produits
    simultanement. Si ce n'etait pas le cas, la constante
    :data:`HEURE_BASCULE` serait fausse et l'exclusion porterait a cote.
    """
    creneaux = creneaux_bascule(config)
    resultat: dict[str, dict] = {}

    for date in journees_bascule(config):
        jour = panel[panel["date"] == date]
        if jour.empty:
            continue
        vises = jour[jour["slot"].isin(creneaux)]["nb_transactions"].sum()
        voisins = jour[jour["slot"].isin([creneaux[0] - 1, creneaux[-1] + 1])][
            "nb_transactions"
        ].sum()
        resultat[str(date.date())] = {
            "volume_creneaux_bascule": int(vises),
            "volume_creneaux_voisins": int(voisins),
            "heure_absente": bool(vises == 0),
        }

    logger.info("Verification des creneaux de bascule %s : %s", creneaux, resultat)
    return resultat


def exclure_creneaux_bascule(
    panel: pd.DataFrame, config: dict
) -> tuple[pd.DataFrame, dict]:
    """Neutralise les SEULS creneaux affectes par le changement d'heure.

    Difference avec :func:`exclure_journees_bascule`, utilisee en session 4a :
    on ne retire plus les journees entieres mais uniquement la tranche
    02h00-03h00 des quatre dates de bascule, soit **16 creneaux** au total
    (4 creneaux x 4 transitions). Retirer 4 journees completes couperait la
    serie en cinq morceaux et rendrait impossible toute analyse de structure
    temporelle : une ACF au decalage 672 ne peut pas enjamber un trou de 96
    points.

    Les creneaux vises passent a ``pd.NA`` (valeur INCONNUE) et non a zero :
    au printemps ils n'ont pas existe, en hiver ils agregent deux heures
    physiques. Dans les deux cas la valeur reelle est indeterminee.
    """
    creneaux = creneaux_bascule(config)
    masque = panel["date"].isin(journees_bascule(config)) & panel["slot"].isin(creneaux)

    filtre = panel.copy()
    filtre.loc[masque, "nb_transactions"] = pd.NA
    if "donnee_suspecte" in filtre.columns:
        filtre.loc[masque, "donnee_suspecte"] = True

    rapport = {
        "creneaux_vises": creneaux,
        "dates": [str(d.date()) for d in journees_bascule(config)],
        "cellules_neutralisees": int(masque.sum()),
        "creneaux_distincts": int(masque.sum() / panel["produit"].nunique()),
        "transactions_perdues": int(panel.loc[masque, "nb_transactions"].sum()),
    }
    logger.info(
        "Creneaux de bascule neutralises : %d cellules (%d creneaux x %d produits), "
        "%d transactions ecartees",
        rapport["cellules_neutralisees"],
        rapport["creneaux_distincts"],
        panel["produit"].nunique(),
        rapport["transactions_perdues"],
    )
    return filtre, rapport


def _agreger_sur(panel: pd.DataFrame, cles: list[str]) -> pd.DataFrame:
    """Agrege ``nb_transactions`` sur ``cles``, en propageant l'inconnu.

    Un agregat vaut ``pd.NA`` des qu'un SEUL de ses creneaux est inconnu : on ne
    peut pas affirmer qu'une heure est vide si une partie de son contenu ne
    l'est pas. Choix volontairement conservateur, qui evite de transformer une
    panne partielle en absence d'activite.
    """
    travail = panel.assign(_inconnu=panel["nb_transactions"].isna())
    agrege = (
        travail.groupby(cles, observed=True)
        .agg(nb_transactions=("nb_transactions", "sum"), _inconnus=("_inconnu", "sum"))
        .reset_index()
    )
    agrege.loc[agrege["_inconnus"] > 0, "nb_transactions"] = pd.NA
    return agrege.drop(columns="_inconnus")


def agreger_par_heure(panel: pd.DataFrame) -> pd.DataFrame:
    """Agrege le panel au pas HORAIRE (4 creneaux de 15 minutes)."""
    return _agreger_sur(panel, ["produit", "date", "heure"])


def agreger_par_jour(panel: pd.DataFrame) -> pd.DataFrame:
    """Agrege le panel au pas JOURNALIER (96 creneaux)."""
    return _agreger_sur(panel, ["produit", "date"])


def produits_par_volume(panel: pd.DataFrame) -> list[str]:
    """Libelles des produits, tries par volume total decroissant."""
    volumes = panel.groupby("produit", observed=True)["nb_transactions"].sum()
    return [str(p) for p in volumes.sort_values(ascending=False).index]


# --- Series temporelles a la maille de prevision -----------------------------

MAILLES = ("15min", "heure", "jour")

FREQUENCES = {"15min": "15min", "heure": "h", "jour": "D"}

# Periodes saisonnieres par maille : (cycle journalier, cycle hebdomadaire).
# A la maille journaliere le cycle "journalier" n'existe pas ; on y substitue
# le cycle hebdomadaire et le cycle annuel.
PERIODES_SAISONNIERES = {
    "15min": (96, 96 * 7),
    "heure": (24, 24 * 7),
    "jour": (7, 365),
}


def serie_produit(
    panel: pd.DataFrame, produit: str, maille: str = "15min"
) -> pd.Series:
    """Serie temporelle d'un produit, a la maille demandee, index regulier.

    Analyser un produit creux au pas de 15 minutes ne produit que du bruit :
    chaque produit doit etre etudie A SA MAILLE DE PREVISION (session 4a).

    L'index est un ``DatetimeIndex`` a frequence CONSTANTE, sans trou : c'est ce
    qu'exigent ``MSTL``, ``acf`` et ``pacf``. Les valeurs inconnues restent des
    ``NaN`` — jamais des zeros — et devront etre traitees explicitement avant
    tout appel a statsmodels (voir :func:`combler_pour_statsmodels`).

    Returns
    -------
    pandas.Series
        Serie ``float64`` indexee par horodatage, nommee d'apres le produit.
    """
    if maille not in MAILLES:
        raise ValueError(f"Maille inconnue : {maille!r}. Attendu : {MAILLES}")

    sous = panel[panel["produit"].astype(str) == produit]
    if sous.empty:
        raise ValueError(f"Produit absent du panel : {produit!r}")

    if maille == "15min":
        horodatage = sous["date"] + pd.to_timedelta((sous["slot"] - 1) * 15, unit="m")
        serie = pd.Series(
            sous["nb_transactions"].astype("Float64").to_numpy(dtype="float64", na_value=np.nan),
            index=pd.DatetimeIndex(horodatage),
        )
    else:
        cles = ["date", "heure"] if maille == "heure" else ["date"]
        agrege = _agreger_sur(sous, ["produit", *cles])
        if maille == "heure":
            horodatage = agrege["date"] + pd.to_timedelta(agrege["heure"], unit="h")
        else:
            horodatage = agrege["date"]
        serie = pd.Series(
            agrege["nb_transactions"].astype("Float64").to_numpy(
                dtype="float64", na_value=np.nan
            ),
            index=pd.DatetimeIndex(horodatage),
        )

    serie = serie.sort_index()
    serie = serie.asfreq(FREQUENCES[maille])
    serie.name = produit
    return serie


def combler_pour_statsmodels(
    serie: pd.Series, methode: str = "interpolation_lineaire"
) -> tuple[pd.Series, dict]:
    """Comble les valeurs manquantes en vue d'un appel a statsmodels.

    ``MSTL``, ``acf`` et ``pacf`` n'acceptent pas les ``NaN``. Or les valeurs
    inconnues ne doivent JAMAIS etre remplacees par zero : un zero affirmerait
    une absence d'activite, alors que la valeur est indeterminee.

    Le comblement est donc un artefact de CALCUL, explicite et quantifie, et non
    une modification du panel. Il ne concerne ici que les 16 creneaux de bascule
    horaire, soit 0,03 % des points d'une serie a la maille 15 min.

    Methodes disponibles :

    * ``interpolation_lineaire`` (defaut) — moyenne des voisins immediats.
      Adaptee a une tranche nocturne de faible volume ;
    * ``saisonnier`` — valeur du meme instant la semaine precedente, avec repli
      sur l'interpolation lineaire si elle manque aussi. Preserve mieux le cycle
      quand le trou tombe en pleine journee.

    Returns
    -------
    tuple[pandas.Series, dict]
        La serie comblee et le rapport de comblement, a citer dans le notebook.
    """
    manquants = serie.isna()
    rapport = {
        "methode": methode,
        "points_combles": int(manquants.sum()),
        "part_pct": round(100 * float(manquants.mean()), 4),
        "horodatages": [str(h) for h in serie.index[manquants][:20]],
    }

    if not manquants.any():
        return serie.copy(), rapport

    comblee = serie.copy()
    if methode == "saisonnier":
        semaine_avant = serie.shift(_points_par_semaine(serie))
        comblee = comblee.fillna(semaine_avant)
    elif methode != "interpolation_lineaire":
        raise ValueError(f"Methode de comblement inconnue : {methode!r}")

    comblee = comblee.interpolate(method="linear", limit_direction="both")
    rapport["restants"] = int(comblee.isna().sum())
    return comblee, rapport


def _points_par_semaine(serie: pd.Series) -> int:
    """Nombre de points couvrant une semaine, deduit de la frequence de l'index."""
    pas = pd.tseries.frequencies.to_offset(serie.index.freq or "15min").nanos
    return int(pd.Timedelta(days=7).value // pas)


def series_a_la_maille(
    panel: pd.DataFrame, affectations: dict[str, str]
) -> dict[str, pd.Series]:
    """Construit la serie de chaque produit a SA maille de prevision.

    Parameters
    ----------
    affectations : dict[str, str]
        Correspondance ``produit -> maille``, issue des regimes de la session 4a.
    """
    series = {}
    for produit, maille in affectations.items():
        series[produit] = serie_produit(panel, produit, maille=maille)
    logger.info(
        "%d series construites | repartition des mailles : %s",
        len(series),
        pd.Series(list(affectations.values())).value_counts().to_dict(),
    )
    return series
