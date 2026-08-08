"""Decoupage entrainement / validation / test (sous-etape 6a.2).

Trois notions distinctes, a ne jamais confondre :

+-----------------+-------------------------------+-------------------------+
| Jeu             | Periode                       | Usage                   |
+=================+===============================+=========================+
| Developpement   | 2025-01-01 -> 2026-05-17      | Tout le travail : plis  |
|                 | (503 jours)                   | de validation, reglages |
+-----------------+-------------------------------+-------------------------+
| Plis de         | 4 fenetres de 56 jours,       | Comparaison des         |
| validation      | contigues, dans le            | modeles et des          |
|                 | developpement                 | hyperparametres         |
+-----------------+-------------------------------+-------------------------+
| Test **scelle** | 2026-05-18 -> 2026-07-27      | Evaluation finale,      |
|                 | (71 jours)                    | UNE seule fois          |
+-----------------+-------------------------------+-------------------------+

LES BORNES SONT DES DATES, PAS DES LIGNES
-----------------------------------------
Les quatre plis sont definis par des dates, donc **identiques aux trois
mailles**. Seule la traduction en lignes change : un pli de 56 jours vaut 5 376
periodes a 15 minutes, 1 344 a l'heure et 56 au jour. C'est ce qui rend les
resultats des trois mailles rattachables aux memes evenements calendaires.

AUCUN INTERVALLE ENTRE ENTRAINEMENT ET VALIDATION
--------------------------------------------------
L'horizon etant t+1, la periode qui precede immediatement celle qu'on predit est
legitimement connue au moment de prevoir. Un intervalle de securite serait ici
une precaution inutile qui amputerait l'entrainement.

LE TEST EST SCELLE
------------------
:func:`charger_test` refuse de retourner le jeu de test sans l'argument explicite
``je_confirme_evaluation_finale=True``, et journalise chaque appel. Regler des
hyperparametres en observant le test produirait un chiffre publie optimiste
**sans qu'aucun signal ne l'indique** — l'erreur n'apparait dans aucune metrique,
elle n'apparait qu'a la mise en production.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.config_loader import parametres_validation

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Pli:
    """Un pli de validation, defini par des dates.

    Attributes
    ----------
    numero : int
        Rang du pli, de 1 (le plus ancien) a ``n_plis``.
    debut_entrainement, fin_entrainement : pandas.Timestamp
        Bornes INCLUSES de la periode d'entrainement.
    debut_validation, fin_validation : pandas.Timestamp
        Bornes INCLUSES de la periode de validation.
    """

    numero: int
    debut_entrainement: pd.Timestamp
    fin_entrainement: pd.Timestamp
    debut_validation: pd.Timestamp
    fin_validation: pd.Timestamp

    @property
    def jours_entrainement(self) -> int:
        """Duree de la periode d'entrainement, en jours."""
        return (self.fin_entrainement - self.debut_entrainement).days + 1

    @property
    def jours_validation(self) -> int:
        """Duree de la periode de validation, en jours."""
        return (self.fin_validation - self.debut_validation).days + 1

    def resume(self) -> dict:
        """Representation tabulaire du pli, pour les rapports et MLflow."""
        return {
            "pli": self.numero,
            "debut_entrainement": self.debut_entrainement.date().isoformat(),
            "fin_entrainement": self.fin_entrainement.date().isoformat(),
            "jours_entrainement": self.jours_entrainement,
            "debut_validation": self.debut_validation.date().isoformat(),
            "fin_validation": self.fin_validation.date().isoformat(),
            "jours_validation": self.jours_validation,
        }


def bornes_developpement(config: dict, df: pd.DataFrame | None = None) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Premiere et derniere date du jeu de developpement (hors test).

    La borne de debut vient des donnees si elles sont fournies — la montee en
    charge des decalages decale le debut de quelques jours et cette date varie
    d'une maille a l'autre — sinon de ``donnees.date_debut``.
    """
    debut_test = pd.Timestamp(config["decoupage"]["date_debut_test"])
    if df is not None:
        debut = pd.Timestamp(df["date"].min())
    else:
        debut = pd.Timestamp(config["donnees"]["date_debut"])
    return debut, debut_test - pd.Timedelta(days=1)


def generer_plis(
    config: dict,
    df: pd.DataFrame | None = None,
    strategie: str | None = None,
) -> list[Pli]:
    """Genere les plis de validation a origine glissante.

    Les fenetres de validation sont **contigues** et se terminent sur la derniere
    date de developpement : le pli le plus recent est donc celui qui ressemble le
    plus au test, et les autres remontent le temps de ``duree_pli_jours`` en
    ``duree_pli_jours``.

    Parameters
    ----------
    config : dict
        Configuration chargee par :func:`src.config_loader.load_config`.
    df : pandas.DataFrame, optional
        Jeu de variables. Sert uniquement a lire la premiere date disponible ;
        les bornes restent des dates, donc identiques aux trois mailles.
    strategie : str, optional
        ``"fenetre_extensible"`` (defaut de la configuration) ou
        ``"fenetre_glissante"``. Passe explicitement, cet argument prime sur la
        configuration — c'est ce qui permettra de comparer les deux a l'etape 8.

    Returns
    -------
    list[Pli]
        Les plis, du plus ancien au plus recent.

    Raises
    ------
    ValueError
        Si la periode de developpement est trop courte pour loger tous les plis,
        ou si la strategie demandee est inconnue.
    """
    parametres = parametres_validation(config)
    strategie = strategie or parametres["strategie"]
    n_plis = parametres["n_plis"]
    duree = parametres["duree_pli_jours"]

    debut_dev, fin_dev = bornes_developpement(config, df)
    jours_dev = (fin_dev - debut_dev).days + 1
    if jours_dev <= n_plis * duree:
        raise ValueError(
            f"Periode de developpement trop courte : {jours_dev} jours pour "
            f"{n_plis} plis de {duree} jours ({n_plis * duree} jours de validation). "
            "Il ne resterait aucune ligne d'entrainement au premier pli."
        )

    # Longueur d'entrainement du premier pli : c'est aussi la longueur FIXE de la
    # fenetre glissante, pour que les deux strategies partagent le meme point de
    # depart et ne different que par leur evolution.
    jours_entrainement_initial = jours_dev - n_plis * duree

    plis: list[Pli] = []
    for rang in range(n_plis):
        debut_validation = debut_dev + pd.Timedelta(days=jours_entrainement_initial + rang * duree)
        fin_validation = debut_validation + pd.Timedelta(days=duree - 1)
        fin_entrainement = debut_validation - pd.Timedelta(days=1)

        if strategie == "fenetre_extensible":
            debut_entrainement = debut_dev
        elif strategie == "fenetre_glissante":
            debut_entrainement = fin_entrainement - pd.Timedelta(
                days=jours_entrainement_initial - 1
            )
        else:
            raise ValueError(
                f"Strategie de validation inconnue : {strategie!r}. "
                "Valeurs admises : 'fenetre_extensible', 'fenetre_glissante'."
            )

        plis.append(
            Pli(
                numero=rang + 1,
                debut_entrainement=debut_entrainement,
                fin_entrainement=fin_entrainement,
                debut_validation=debut_validation,
                fin_validation=fin_validation,
            )
        )

    logger.info(
        "Plis generes (%s) : %d plis de %d jours | developpement %s -> %s (%d jours)",
        strategie, n_plis, duree, debut_dev.date(), fin_dev.date(), jours_dev,
    )
    return plis


def indices_du_pli(df: pd.DataFrame, pli: Pli) -> tuple[pd.Index, pd.Index]:
    """Traduit un pli (des dates) en index de lignes, pour un jeu donne.

    C'est ici, et seulement ici, que la maille intervient : les memes dates
    designent 5 376 periodes a 15 minutes et 56 au jour.

    Returns
    -------
    tuple[pandas.Index, pandas.Index]
        Les index d'entrainement et de validation.
    """
    dates = df["date"]
    entrainement = df.index[
        (dates >= pli.debut_entrainement) & (dates <= pli.fin_entrainement)
    ]
    validation = df.index[
        (dates >= pli.debut_validation) & (dates <= pli.fin_validation)
    ]
    return entrainement, validation


def decouper_developpement(config: dict, df: pd.DataFrame) -> pd.DataFrame:
    """Restreint un jeu de variables a la periode de developpement.

    C'est la porte d'entree normale : tout ce qui n'est pas l'evaluation finale
    travaille sur ce sous-ensemble et ne voit jamais le test.
    """
    debut_test = pd.Timestamp(config["decoupage"]["date_debut_test"])
    developpement = df[df["date"] < debut_test].copy()
    logger.info(
        "Developpement : %d lignes sur %d (%.1f %%), jusqu'au %s inclus",
        len(developpement), len(df), 100 * len(developpement) / max(len(df), 1),
        (debut_test - pd.Timedelta(days=1)).date(),
    )
    return developpement


def charger_test(
    config: dict,
    df: pd.DataFrame,
    je_confirme_evaluation_finale: bool = False,
    motif: str = "",
) -> pd.DataFrame:
    """Retourne le jeu de test — **uniquement sur confirmation explicite**.

    Le garde-fou est delibere. Un jeu de test consulte pendant les reglages n'est
    plus un jeu de test : les hyperparametres finissent par s'y ajuster par
    selection successive, et le chiffre publie devient optimiste **sans qu'aucune
    metrique ne le signale**. Contrairement a une fuite de variable, cette erreur
    ne laisse aucune trace mesurable.

    Chaque appel est journalise avec son motif, pour qu'un relecteur puisse
    verifier a posteriori combien de fois le test a ete ouvert.

    Parameters
    ----------
    je_confirme_evaluation_finale : bool
        Doit valoir ``True``. La verbosite de l'argument est intentionnelle :
        il doit etre penible a ecrire par inadvertance.
    motif : str
        Raison de l'ouverture, journalisee. Requise.

    Raises
    ------
    PermissionError
        Si la confirmation est absente ou si le motif est vide.
    """
    if not je_confirme_evaluation_finale:
        raise PermissionError(
            "Le jeu de test est scelle. Il n'est ouvert qu'a l'evaluation finale, "
            "en passant explicitement je_confirme_evaluation_finale=True. "
            "Regler des hyperparametres en observant le test produirait un chiffre "
            "publie optimiste que rien ne signalerait ensuite. Pour tout le reste, "
            "utiliser decouper_developpement() et les plis de validation."
        )
    if not motif.strip():
        raise PermissionError(
            "Ouverture du test refusee : le motif est obligatoire. Il est "
            "journalise afin qu'un relecteur puisse verifier a posteriori combien "
            "de fois le test a ete ouvert, et pourquoi."
        )

    debut_test = pd.Timestamp(config["decoupage"]["date_debut_test"])
    test = df[df["date"] >= debut_test].copy()
    logger.warning(
        "OUVERTURE DU JEU DE TEST SCELLE | motif=%r | %d lignes | %s -> %s",
        motif, len(test),
        test["date"].min().date() if len(test) else None,
        test["date"].max().date() if len(test) else None,
    )
    return test


def resume_des_plis(plis: list[Pli]) -> pd.DataFrame:
    """Tableau recapitulatif des plis, pour les rapports."""
    return pd.DataFrame([pli.resume() for pli in plis])


def charger_variables(config: dict, maille: str) -> pd.DataFrame:
    """Charge le jeu de variables d'une maille, trie par (produit, date).

    Le tri est indispensable : toutes les baselines reposent sur des decalages,
    et un ``shift`` sur un panel mal trie decale des valeurs sans rapport sans
    lever la moindre erreur.
    """
    chemin = Path(config["chemins"]["features"][maille])
    df = pd.read_parquet(chemin)
    cles = ["produit", "date"] + (["slot"] if "slot" in df.columns else [])
    if "heure" in df.columns and "slot" not in df.columns:
        cles.append("heure")
    df["produit"] = df["produit"].astype(str)
    df = df.sort_values(cles, kind="mergesort").reset_index(drop=True)
    logger.info("Variables %s chargees : %d lignes, %d colonnes", maille, len(df), len(df.columns))
    return df
