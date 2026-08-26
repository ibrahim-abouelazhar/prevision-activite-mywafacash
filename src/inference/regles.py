"""Regles gelees de la Classe 2, cote inference (etape P4).

Trois produits, trois regles, aucune formule nouvelle. Ce module est une
FACADE : il n'invente aucune convention et ne recopie aucune ligne de calcul.
Chaque regle delegue a la fonction deja validee et gelee par le projet :

+----------------------------+----------------+---------------------------------------+
| Produit                    | Strategie      | Fonction gelee appelee                |
+============================+================+=======================================+
| ``Virement recu``          | ``regle_paie`` | ``B.regle_paie_mensuelle``            |
+----------------------------+----------------+---------------------------------------+
| ``Annulation cash express``| ``mm7``        | ``B.regle_moyenne_mobile``            |
+----------------------------+----------------+---------------------------------------+
| ``Retour Cash Express``    | ``mm56``       | ``R.MM56_CONVENTION_GELEE``           |
+----------------------------+----------------+---------------------------------------+

C'est exactement la table de ``evaluate_final_classe2.fonction_gelee``, qui a
produit les chiffres du test scelle. Une reimplementation « plus logique » ici
ferait diverger la production des resultats publies : le seul point de verite
reste le module de validation.

POURQUOI UNE FACADE PLUTOT QU'UN APPEL DIRECT
----------------------------------------------
Les fonctions gelees prennent une SERIE JOURNALIERE COMPLETE et rendent une
SERIE de previsions. Le predicteur, lui, demande une valeur pour une date. La
facade fait cette conversion, et elle seule :

    historique (DataFrame produit x date)
        -> serie journaliere reindexee (grille calendaire contigue)
        -> regle gelee (serie -> serie)
        -> valeur a la date demandee

Elle porte aussi ce que les modules de validation n'avaient pas a porter,
faute d'exploitation : le besoin d'historique PROPRE A CHAQUE REGLE et la
distinction entre « la regle ne peut pas se prononcer » et « la regle predit
zero ».

LA GRILLE JOURNALIERE EST TROUEE — MEME PIEGE QU'EN VALIDATION
---------------------------------------------------------------
:func:`~src.models.validate_subgroup_B.serie_journaliere` reindexe sur la
grille calendaire complete et laisse ``NaN`` (jamais 0) sur les dates absentes.
Cette fonction est REUTILISEE telle quelle, pour que la production herite de la
meme convention : un jour absent est un jour *inconnu*, pas un jour sans
activite.

LE CONTRAT TEMPOREL
-------------------
Les trois regles gelees sont en passe strict (``shift(1)`` avant ``rolling``,
mediane sur les seuls evenements de date ``< t``). La facade ne peut pas le
degrader : elle tronque l'historique a ``t - 1`` AVANT d'appeler la regle
(:func:`_historique_causal`), de sorte que la valeur predite n'est meme pas
presente dans la serie soumise a la regle. La causalite est donc garantie deux
fois — par la regle, et par la troncature.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from src.models import validate_retour_cash_express as R
from src.models import validate_subgroup_B as B

logger = logging.getLogger(__name__)

__all__ = [
    "BesoinHistorique",
    "HISTORIQUE_MINIMUM",
    "RegleClasse2",
    "REGLES",
    "regle_pour",
    "serie_journaliere",
]

#: Reexport, pour que l'appelant n'ait pas a importer le module de validation
#: juste pour construire la serie d'entree. C'est bien la MEME fonction.
serie_journaliere = B.serie_journaliere


# --- Besoin d'historique, par strategie ---------------------------------------
#
# Il n'y a PAS de constante globale : chaque regle a son propre besoin, derive
# de sa definition et non d'une valeur ronde. `HISTORIQUE_MINIMUM_JOURS = 28`
# du predicteur est la valeur de reference du pipeline de FEATURES ML ; elle
# n'a aucune raison de s'appliquer a une moyenne mobile de 56 jours.
#
# On distingue deux seuils, parce qu'ils ne repondent pas a la meme question :
#
#   * `jours_calculables` — en deca, la regle rend mathematiquement NaN. C'est
#     une propriete de la formule, pas un choix.
#   * `jours_contractuels` — profondeur exigee par le contrat de production
#     avant de servir la valeur. Egale au precedent pour les deux moyennes
#     mobiles (leur `min_periods` est deja strict). Superieure pour la regle
#     paie, dont la formule accepte 1 seul jour (`min_periods=1`) alors que
#     servir une « mediane des 3 derniers evenements » avec zero evenement
#     connu n'aurait pas de sens operationnel.

#: Duree separant deux evenements de paie : un par mois calendaire.
_JOURS_PAR_EVENEMENT_PAIE = 31


@dataclass(frozen=True)
class BesoinHistorique:
    """Profondeur d'anteriorite exigee par une strategie, en jours calendaires.

    Attributes
    ----------
    jours_calculables : int
        Seuil en deca duquel la formule rend ``NaN`` par construction.
    jours_contractuels : int
        Seuil exige avant de servir la valeur en production. Toujours
        ``>= jours_calculables``.
    justification : str
        D'ou vient le nombre. Un seuil sans justification est un nombre
        arbitraire, et c'est precisement ce que P4 doit eviter.
    """

    jours_calculables: int
    jours_contractuels: int
    justification: str

    def __post_init__(self) -> None:
        if self.jours_contractuels < self.jours_calculables:
            raise ValueError(
                "BesoinHistorique : le seuil contractuel ne peut pas etre "
                "inferieur au seuil de calculabilite"
            )


#: Besoin d'historique par code de strategie. Aucune valeur n'est partagee
#: entre les trois : c'est le point demande par P4.
HISTORIQUE_MINIMUM: dict[str, BesoinHistorique] = {
    "regle_paie": BesoinHistorique(
        # La formule tolere 1 jour (`min_periods=1` sur le niveau courant comme
        # sur la mediane des evenements). Elle rend donc une valeur tres tot —
        # mais une valeur qui ne merite pas d'etre servie.
        jours_calculables=1,
        # Trois evenements de paie = trois mois. C'est la profondeur qui rend
        # pleine la mediane de `N_EVENEMENTS_VOLUME = 3` ; en deca, la regle
        # engage un volume estime sur 1 ou 2 evenements seulement.
        jours_contractuels=_JOURS_PAR_EVENEMENT_PAIE * B.N_EVENEMENTS_VOLUME,
        justification=(
            "mediane des N_EVENEMENTS_VOLUME=3 derniers evenements de paie, "
            "a raison d'un evenement par mois ; le niveau hors paie "
            "(FENETRE_MM=7) est couvert a fortiori"
        ),
    ),
    "mm7": BesoinHistorique(
        # `min_periods=fenetre` : la moyenne est NaN tant que les 7 jours ne
        # sont pas tous connus. Calculabilite et contrat coincident.
        jours_calculables=B.FENETRE_MM,
        jours_contractuels=B.FENETRE_MM,
        justification=(
            "validate_subgroup_B.FENETRE_MM=7 avec min_periods=fenetre : "
            "la regle est indefinie tant que les 7 jours ne sont pas connus"
        ),
    ),
    "mm56": BesoinHistorique(
        jours_calculables=R.FENETRE_MM,
        jours_contractuels=R.FENETRE_MM,
        justification=(
            "validate_retour_cash_express.FENETRE_MM=56 avec "
            "min_periods=fenetre (convention glissante gelee)"
        ),
    ),
}


# --- Description d'une regle --------------------------------------------------


@dataclass(frozen=True)
class RegleClasse2:
    """Une strategie gelee de Classe 2, prete a servir une date.

    Attributes
    ----------
    strategie_code : str
        Code du registre de routage (`regle_paie`, `mm7`, `mm56`).
    produit : str
        Produit auquel le registre associe cette strategie. Recopie ici pour
        la tracabilite ; le routage reste la source de verite.
    libelle : str
        Nom lisible de la regle.
    besoin : BesoinHistorique
        Profondeur d'historique exigee.
    """

    strategie_code: str
    produit: str
    libelle: str
    besoin: BesoinHistorique

    #: Fabrique la fonction gelee (serie -> serie de previsions). Elle depend
    #: du calendrier pour `regle_paie` seulement.
    _fabrique: Callable[..., Callable[[pd.Series], pd.Series]]

    @property
    def a_besoin_du_calendrier(self) -> bool:
        """Vrai si la regle consomme le referentiel des feries chomes."""
        return self.strategie_code == "regle_paie"

    def fonction_gelee(
        self, feries: set[pd.Timestamp] | None = None
    ) -> Callable[[pd.Series], pd.Series]:
        """Rend la fonction gelee `serie -> previsions`, telle quelle.

        C'est litteralement celle qu'appelle
        :func:`src.models.evaluate_final_classe2.fonction_gelee`.
        """
        return self._fabrique(feries)

    def prevoir_serie(
        self, serie: pd.Series, feries: set[pd.Timestamp] | None = None
    ) -> pd.Series:
        """Applique la regle gelee a une serie journaliere entiere.

        Utile au backtest et aux tests de reference : c'est le mode d'appel des
        modules de validation, conserve a l'identique.
        """
        return self.fonction_gelee(feries)(serie)

    def prevoir_date(
        self,
        serie: pd.Series,
        date: pd.Timestamp,
        feries: set[pd.Timestamp] | None = None,
    ) -> float:
        """Prevision de la regle pour une date, calculee de facon causale.

        L'historique est tronque a ``date - 1 jour`` avant l'appel : la valeur
        du jour predit n'est pas soumise a la regle, meme si l'appelant la
        connait deja (rejeu, backtest).

        Returns
        -------
        float
            La valeur prevue, ou ``nan`` si la regle reste indefinie. Le
            ``nan`` n'est jamais converti en 0 : c'est a l'appelant d'en faire
            un statut.

        Raises
        ------
        HistoriqueInsuffisant
            Anteriorite strictement inferieure au seuil contractuel.
        DonneesInvalides
            Date invalide, ou historique non journalier.
        """
        from src.inference.exceptions import DonneesInvalides, HistoriqueInsuffisant

        if not isinstance(date, pd.Timestamp) or pd.isna(date):
            raise DonneesInvalides(
                f"{self.strategie_code} : date de prevision invalide ({date!r})"
            )
        if date != date.normalize():
            raise DonneesInvalides(
                f"{self.strategie_code} : la maille est journaliere, l'instant "
                f"{date} porte une heure non nulle. Attendu : minuit."
            )

        historique = _historique_causal(serie, date, self.strategie_code)

        # Profondeur DISPONIBLE = jours connus, pas etendue de la grille. Une
        # grille de 60 jours dont 55 sont NaN ne satisfait pas MM56.
        connus = int(historique.notna().sum())
        if connus < self.besoin.jours_contractuels:
            raise HistoriqueInsuffisant(
                f"{self.strategie_code} : {connus} jour(s) connu(s) avant "
                f"{date.date()}, il en faut {self.besoin.jours_contractuels} "
                f"({self.besoin.justification})"
            )

        # La regle a besoin de la ligne du jour predit dans son index pour y
        # deposer sa prevision. On l'ajoute vide : sa valeur reste inconnue.
        soumise = pd.concat([historique, pd.Series([np.nan], index=[date])])
        soumise = soumise.astype("float64").rename(serie.name)

        previsions = self.prevoir_serie(soumise, feries)
        if date not in previsions.index:
            raise DonneesInvalides(
                f"{self.strategie_code} : la regle n'a produit aucune ligne "
                f"pour {date.date()}"
            )
        return float(previsions.loc[date])


def _historique_causal(
    serie: pd.Series, date: pd.Timestamp, strategie_code: str
) -> pd.Series:
    """Serie reduite aux dates strictement anterieures a ``date``.

    C'est la garantie anti-fuite structurelle de P4 : ce qui n'est pas dans
    cette tranche ne peut pas influencer la prevision, quelle que soit la
    formule appliquee ensuite.
    """
    from src.inference.exceptions import DonneesInvalides

    if not isinstance(serie, pd.Series):
        raise DonneesInvalides(
            f"{strategie_code} : historique attendu en pandas.Series, "
            f"recu {type(serie).__name__}"
        )
    if not isinstance(serie.index, pd.DatetimeIndex):
        raise DonneesInvalides(
            f"{strategie_code} : l'historique doit etre indexe par date "
            f"(DatetimeIndex), recu {type(serie.index).__name__}"
        )
    if not serie.index.is_monotonic_increasing:
        serie = serie.sort_index()
    if serie.index.has_duplicates:
        raise DonneesInvalides(
            f"{strategie_code} : dates dupliquees dans l'historique"
        )

    return serie.loc[: date - pd.Timedelta(days=1)]


def _feries_obligatoires(feries: set[pd.Timestamp] | None) -> set[pd.Timestamp]:
    """La regle paie exige le calendrier ; l'omettre serait une erreur muette.

    Sans feries, `jours_ouvres` compterait un jour chome comme ouvre et la
    regle placerait l'evenement a la mauvaise date. On leve plutot que de
    laisser passer un ensemble vide qui a l'air de fonctionner.
    """
    from src.inference.exceptions import DonneesInvalides

    if feries is None:
        raise DonneesInvalides(
            "regle_paie : le referentiel des feries chomes est obligatoire "
            "(calcul des jours ouvres). Utiliser "
            "validate_subgroup_B.charger_feries_chomes(config)."
        )
    return feries


def _fabrique_paie(feries: set[pd.Timestamp] | None):
    """Ferme la regle paie sur son calendrier, comme le fait l'evaluation finale."""
    validees = _feries_obligatoires(feries)
    return lambda serie: B.regle_paie_mensuelle(serie, validees)


#: Les trois regles gelees, indexees par code de strategie du registre.
#: La table reproduit `evaluate_final_classe2.fonction_gelee` : meme produit,
#: meme fonction, meme convention.
REGLES: dict[str, RegleClasse2] = {
    "regle_paie": RegleClasse2(
        strategie_code="regle_paie",
        produit="Virement re\xe7u",
        libelle="regle paie mensuelle",
        besoin=HISTORIQUE_MINIMUM["regle_paie"],
        _fabrique=_fabrique_paie,
    ),
    "mm7": RegleClasse2(
        strategie_code="mm7",
        produit="Annulation cash express",
        libelle="moyenne mobile 7 jours",
        besoin=HISTORIQUE_MINIMUM["mm7"],
        _fabrique=lambda _feries: B.regle_moyenne_mobile,
    ),
    "mm56": RegleClasse2(
        strategie_code="mm56",
        produit="Retour Cash Express",
        libelle="MM56 glissante",
        besoin=HISTORIQUE_MINIMUM["mm56"],
        _fabrique=lambda _feries: R.MM56_CONVENTION_GELEE,
    ),
}


def regle_pour(strategie_code: str) -> RegleClasse2:
    """Rend la regle gelee d'un code de strategie.

    Raises
    ------
    KeyError
        Code hors des trois regles de Classe 2. Le message nomme les codes
        valides plutot que de laisser un KeyError nu remonter.
    """
    try:
        return REGLES[strategie_code]
    except KeyError:
        raise KeyError(
            f"Strategie {strategie_code!r} : aucune regle de Classe 2. "
            f"Codes valides : {sorted(REGLES)}"
        ) from None
