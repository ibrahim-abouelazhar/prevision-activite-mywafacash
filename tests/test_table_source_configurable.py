"""Table source SQL configurable (etape 3 du passage en production).

Ce qui est verrouille ici : `SourceSql` lit `dbo.raw_transactions` tant que
rien n'est configure, lit la table configuree quand elle l'est, et refuse un
nom hors forme au lieu de le concatener dans le SQL.

Aucun test ne touche SQL Server : la connexion est un double qui se contente
d'enregistrer le SQL recu.
"""

from __future__ import annotations

import sys
from contextlib import contextmanager
from pathlib import Path

import pandas as pd
import pytest

RACINE = Path(__file__).resolve().parents[1]
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))

from src.data.source_transactions import (  # noqa: E402
    TABLE_SOURCE,
    VARIABLE_TABLE_SOURCE,
    SourceSql,
    table_source,
)


class _Curseur:
    """Curseur pyodbc minimal : retient le SQL, ne rend aucune ligne."""

    description = [("_row_id",), ("MN_date_op",), ("Libelle_service_B3G",)]

    def __init__(self, journal: list[str]) -> None:
        self._journal = journal

    def execute(self, sql, params=()):
        self._journal.append(sql)
        return self

    def fetchall(self):
        return []

    def fetchone(self):
        return (None,)


def _fabrique(journal: list[str]):
    class _Conn:
        def cursor(self):
            return _Curseur(journal)

    @contextmanager
    def connexion(*args, **kwargs):
        yield _Conn()

    return connexion


def _sql_emis(source: SourceSql, journal: list[str]) -> list[str]:
    """Declenche les trois requetes de l'interface et rend le SQL emis."""
    journal.clear()
    borne = pd.Timestamp("2026-07-28 10:00")
    source.lire(None, borne)
    source.lire(pd.Timestamp("2026-07-28 09:00"), borne)
    source.lire_retardataires(borne, 0)
    source.instant_max()
    return list(journal)


def test_01_defaut_sans_variable(monkeypatch):
    """Sans configuration, la table reste `dbo.raw_transactions`."""
    monkeypatch.delenv(VARIABLE_TABLE_SOURCE, raising=False)
    assert TABLE_SOURCE == "dbo.raw_transactions"
    assert table_source() == "dbo.raw_transactions"

    journal: list[str] = []
    source = SourceSql(_fabrique(journal))
    assert source.table == "dbo.raw_transactions"
    for sql in _sql_emis(source, journal):
        assert "dbo.raw_transactions" in sql


def test_02_variable_denvironnement_utilisee(monkeypatch):
    """La table configuree remplace le defaut dans les QUATRE requetes."""
    monkeypatch.setenv(VARIABLE_TABLE_SOURCE, "PROD.dbo.OPERATIONS")

    journal: list[str] = []
    source = SourceSql(_fabrique(journal))
    assert source.table == "PROD.dbo.OPERATIONS"

    emis = _sql_emis(source, journal)
    assert len(emis) == 4
    for sql in emis:
        assert "PROD.dbo.OPERATIONS" in sql
        assert "raw_transactions" not in sql


def test_03_argument_prioritaire_sur_lenvironnement(monkeypatch):
    """Un appelant qui SAIT quelle table lire n'est pas soumis a l'environnement."""
    monkeypatch.setenv(VARIABLE_TABLE_SOURCE, "dbo.autre")
    assert SourceSql(_fabrique([]), table="dbo.impose").table == "dbo.impose"


@pytest.mark.parametrize("valeur", ["", "   "])
def test_04_variable_vide_equivaut_a_absente(monkeypatch, valeur):
    monkeypatch.setenv(VARIABLE_TABLE_SOURCE, valeur)
    assert table_source() == TABLE_SOURCE


@pytest.mark.parametrize(
    "valeur",
    [
        "dbo.raw; DROP TABLE dbo.raw_transactions",
        "[dbo].[raw_transactions]",
        "a.b.c.d",
        "dbo.raw transactions",
        "1dbo.raw",
    ],
)
def test_05_nom_hors_forme_refuse(monkeypatch, valeur):
    """Une valeur mal formee echoue au demarrage, elle n'entre pas dans le SQL."""
    monkeypatch.setenv(VARIABLE_TABLE_SOURCE, valeur)
    with pytest.raises(ValueError, match="Table source invalide"):
        SourceSql(_fabrique([]))


def test_06_table_figee_a_la_construction(monkeypatch):
    """L'environnement qui bouge en cours de route ne deplace pas la source."""
    monkeypatch.delenv(VARIABLE_TABLE_SOURCE, raising=False)
    journal: list[str] = []
    source = SourceSql(_fabrique(journal))
    monkeypatch.setenv(VARIABLE_TABLE_SOURCE, "dbo.ailleurs")
    for sql in _sql_emis(source, journal):
        assert "dbo.raw_transactions" in sql
