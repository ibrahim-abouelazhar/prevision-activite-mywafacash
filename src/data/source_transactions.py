"""Sources de transactions pour le batch d'agregation (etape P8-2).

Ce module repond a UNE question, et le batch ne se la pose jamais lui-meme :

    « quelles transactions sont disponibles a cet instant ? »

Trois implementations, une seule interface
------------------------------------------
:class:`SourceSimulee`
    Lit ``dbo.raw_transactions`` en faisant comme si l'on etait a l'instant
    ``T``. Une transaction est declaree disponible si ``MN_date_op <= T``.
:class:`SourceSql`
    Lit la meme table sans borne artificielle : tout ce qui est en base est
    disponible. C'est la forme que prendra la production.
:class:`SourceMemoire`
    Sert un DataFrame deja en memoire. Elle existe pour deux raisons : les
    tests unitaires (aucune base requise) et la performance du simulateur, qui
    charge la tranche de jours UNE fois puis rejoue ses pas de 2 minutes
    dessus au lieu de retaper la base 720 fois.

L'APPROXIMATION, ENONCEE CLAIREMENT
-----------------------------------
``MN_date_op`` est l'heure a laquelle la transaction a eu lieu, PAS l'heure a
laquelle la ligne est devenue lisible dans la base. Le simulateur les confond
faute de mieux : la source ne porte aucun horodatage d'arrivee.

Ce que cela signifie concretement : la simulation suppose une latence
d'alimentation NULLE et un ordre d'arrivee parfaitement chronologique. La vraie
base n'aura ni l'un ni l'autre — une transaction pourra apparaitre avec
plusieurs minutes de retard, et donc APRES que le batch a deja traite sa
fenetre. Le batch est concu pour survivre a ce cas (recalcul en valeur absolue
des fenetres touchees, voir :mod:`src.data.batch_agregation`), mais la
simulation ne le REPRODUIT pas. Aucune conclusion sur la latence reelle ne peut
etre tiree d'ici.

En production, ``SourceSql`` sera remplacee ou parametree pour lire un vrai
horodatage d'arrivee s'il existe. Le batch, lui, ne changera pas.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass

import pandas as pd

logger = logging.getLogger(__name__)

#: Colonnes que toute source doit rendre. Le montant est ABSENT : l'agregation
#: ML est un COUNT(*), le montant n'y participe jamais. Ne pas le lire ecarte
#: aussi la tentation de filtrer sur son signe. De meme, `MN_ref_op` est absent
#: pour que dedoublonner dessus soit structurellement impossible ici.
COLONNES_SOURCE_TX = ("_row_id", "MN_date_op", "Libelle_service_B3G")

TABLE_SOURCE = "dbo.raw_transactions"


@dataclass(frozen=True)
class Lot:
    """Un lot de transactions a agreger, et les bornes qui l'ont produit.

    Attributes
    ----------
    transactions : pandas.DataFrame
        Colonnes de :data:`COLONNES_SOURCE_TX`. Peut etre vide : un batch qui
        ne trouve rien est un batch valide, pas une erreur.
    borne_basse : pandas.Timestamp or None
        Borne temporelle EXCLUE. ``None`` au tout premier lot.
    borne_haute : pandas.Timestamp
        Borne temporelle INCLUSE. C'est le « temps simule » en local.
    row_id_max : int
        Plus grand ``_row_id`` du lot, ou le watermark precedent si le lot est
        vide. Sert au controle de rattrapage, pas au decoupage.
    """

    transactions: pd.DataFrame
    borne_basse: pd.Timestamp | None
    borne_haute: pd.Timestamp
    row_id_max: int

    @property
    def est_vide(self) -> bool:
        return len(self.transactions) == 0


class SourceTransactions(ABC):
    """Interface commune. Le batch ne connait que ceci."""

    @abstractmethod
    def lire(
        self,
        borne_basse: pd.Timestamp | None,
        borne_haute: pd.Timestamp,
        row_id_min: int = 0,
    ) -> Lot:
        """Transactions de ``]borne_basse, borne_haute]``.

        Parameters
        ----------
        borne_basse : pandas.Timestamp or None
            Borne EXCLUE. ``None`` = depuis le debut des temps.
        borne_haute : pandas.Timestamp
            Borne INCLUSE.
        row_id_min : int, default 0
            Watermark technique connu de l'appelant. N'intervient pas dans le
            decoupage : il sert seulement a ce que ``Lot.row_id_max`` ne
            recule pas quand le lot est vide.
        """

    @abstractmethod
    def lire_retardataires(
        self, borne_haute: pd.Timestamp, row_id_min: int
    ) -> pd.DataFrame:
        """Lignes inserees APRES coup dans une fenetre temporelle deja traitee.

        Ce sont les lignes telles que ``_row_id > row_id_min`` ET
        ``MN_date_op <= borne_haute``, ou ``borne_haute`` est le watermark
        temporel deja atteint. En simulation ce jeu est toujours vide (les
        lignes sont chargees une fois pour toutes avant la simulation) ; en
        production il ne le sera pas.
        """

    @abstractmethod
    def instant_max(self) -> pd.Timestamp | None:
        """Plus grand ``MN_date_op`` disponible, ou ``None`` si la source est vide."""


class SourceMemoire(SourceTransactions):
    """Source servie depuis un DataFrame deja charge.

    Utilisee par les tests (aucune base) et par le simulateur (une seule
    lecture SQL pour toute la fenetre simulee, voir docstring du module).
    """

    def __init__(self, transactions: pd.DataFrame) -> None:
        manquantes = [c for c in COLONNES_SOURCE_TX if c not in transactions.columns]
        if manquantes:
            raise ValueError(
                f"SourceMemoire : colonne(s) absente(s) {manquantes}. "
                f"Attendu au minimum {list(COLONNES_SOURCE_TX)}"
            )
        table = transactions.loc[:, list(COLONNES_SOURCE_TX)].copy()
        table["MN_date_op"] = pd.to_datetime(table["MN_date_op"])
        table["_row_id"] = table["_row_id"].astype("int64")
        # Tri par _row_id : l'ordre d'INSERTION, pas l'ordre chronologique.
        # C'est celui dont depend la semantique du watermark technique.
        self._table = table.sort_values("_row_id").reset_index(drop=True)

    def lire(
        self,
        borne_basse: pd.Timestamp | None,
        borne_haute: pd.Timestamp,
        row_id_min: int = 0,
    ) -> Lot:
        dates = self._table["MN_date_op"]
        garde = dates <= borne_haute
        if borne_basse is not None:
            garde &= dates > borne_basse
        lot = self._table.loc[garde].reset_index(drop=True)
        row_id_max = int(lot["_row_id"].max()) if len(lot) else row_id_min
        return Lot(lot, borne_basse, borne_haute, max(row_id_max, row_id_min))

    def lire_retardataires(
        self, borne_haute: pd.Timestamp, row_id_min: int
    ) -> pd.DataFrame:
        garde = (self._table["_row_id"] > row_id_min) & (
            self._table["MN_date_op"] <= borne_haute
        )
        return self._table.loc[garde].reset_index(drop=True)

    def instant_max(self) -> pd.Timestamp | None:
        if self._table.empty:
            return None
        return pd.Timestamp(self._table["MN_date_op"].max())


class SourceSql(SourceTransactions):
    """Source lisant reellement ``dbo.raw_transactions``.

    Ne SELECTionne que les trois colonnes utiles au comptage.
    """

    def __init__(self, fabrique_connexion=None) -> None:
        if fabrique_connexion is None:
            from database.connexion import connexion as fabrique_connexion
        self._connexion = fabrique_connexion

    def _requete(self, sql: str, params: tuple) -> pd.DataFrame:
        with self._connexion() as conn:
            curseur = conn.cursor()
            curseur.execute(sql, params)
            colonnes = [c[0] for c in curseur.description]
            lignes = curseur.fetchall()
        if lignes:
            table = pd.DataFrame.from_records(
                [tuple(ligne) for ligne in lignes], columns=colonnes
            )
        else:
            table = pd.DataFrame({c: pd.Series(dtype="object") for c in colonnes})
        table["MN_date_op"] = pd.to_datetime(table["MN_date_op"])
        table["_row_id"] = table["_row_id"].astype("int64")
        return table

    def lire(
        self,
        borne_basse: pd.Timestamp | None,
        borne_haute: pd.Timestamp,
        row_id_min: int = 0,
    ) -> Lot:
        # Le filtre porte sur MN_date_op, qui est l'index CLUSTERISE de la
        # table : la fenetre est lue par parcours d'intervalle, sans scan.
        if borne_basse is None:
            sql = (
                "SELECT _row_id, MN_date_op, Libelle_service_B3G "
                f"FROM {TABLE_SOURCE} WHERE MN_date_op <= ?"
            )
            params = (borne_haute.to_pydatetime(),)
        else:
            sql = (
                "SELECT _row_id, MN_date_op, Libelle_service_B3G "
                f"FROM {TABLE_SOURCE} WHERE MN_date_op > ? AND MN_date_op <= ?"
            )
            params = (borne_basse.to_pydatetime(), borne_haute.to_pydatetime())

        lot = self._requete(sql, params)
        row_id_max = int(lot["_row_id"].max()) if len(lot) else row_id_min
        return Lot(lot, borne_basse, borne_haute, max(row_id_max, row_id_min))

    def lire_retardataires(
        self, borne_haute: pd.Timestamp, row_id_min: int
    ) -> pd.DataFrame:
        sql = (
            "SELECT _row_id, MN_date_op, Libelle_service_B3G "
            f"FROM {TABLE_SOURCE} WHERE _row_id > ? AND MN_date_op <= ?"
        )
        return self._requete(sql, (int(row_id_min), borne_haute.to_pydatetime()))

    def instant_max(self) -> pd.Timestamp | None:
        with self._connexion() as conn:
            curseur = conn.cursor()
            curseur.execute(f"SELECT MAX(MN_date_op) FROM {TABLE_SOURCE}")
            valeur = curseur.fetchone()[0]
        return pd.Timestamp(valeur) if valeur is not None else None


class SourceSimulee(SourceTransactions):
    """Source bornee par un TEMPS SIMULE, deleguant la lecture a une autre source.

    C'est ici, et nulle part ailleurs, que vit l'hypothese
    « disponible <=> ``MN_date_op <= temps_simule`` ». La retirer suffit a
    passer en production : le batch n'en sait rien.
    """

    def __init__(
        self, source: SourceTransactions, temps_simule: pd.Timestamp | None = None
    ) -> None:
        self._source = source
        self._temps = pd.Timestamp(temps_simule) if temps_simule is not None else None

    @property
    def temps_simule(self) -> pd.Timestamp | None:
        return self._temps

    def avancer_a(self, instant: pd.Timestamp) -> None:
        """Positionne le temps simule. Il ne doit jamais reculer."""
        instant = pd.Timestamp(instant)
        if self._temps is not None and instant < self._temps:
            raise ValueError(
                f"Temps simule en recul : {self._temps} -> {instant}. "
                "La simulation avance, elle ne rejoue pas le passe a l'envers."
            )
        self._temps = instant

    def _borne(self, borne_haute: pd.Timestamp) -> pd.Timestamp:
        """La borne effective ne depasse jamais le temps simule."""
        if self._temps is None:
            return pd.Timestamp(borne_haute)
        return min(pd.Timestamp(borne_haute), self._temps)

    def lire(
        self,
        borne_basse: pd.Timestamp | None,
        borne_haute: pd.Timestamp,
        row_id_min: int = 0,
    ) -> Lot:
        return self._source.lire(borne_basse, self._borne(borne_haute), row_id_min)

    def lire_retardataires(
        self, borne_haute: pd.Timestamp, row_id_min: int
    ) -> pd.DataFrame:
        return self._source.lire_retardataires(self._borne(borne_haute), row_id_min)

    def instant_max(self) -> pd.Timestamp | None:
        reel = self._source.instant_max()
        if reel is None or self._temps is None:
            return reel
        return min(reel, self._temps)
