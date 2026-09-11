"""`_row_id` optionnel au niveau de la source (etape 1 de la migration stateless).

Ce qui est verrouille ici :

1. Une source AVEC `_row_id` se comporte exactement comme avant : SELECT des
   trois colonnes, `Lot.row_id_max` entier, retardataires disponibles.
2. Une source SANS `_row_id` lit uniquement `MN_date_op` et
   `Libelle_service_B3G`, ne genere JAMAIS de `WHERE _row_id > ?`, et rend
   `Lot.row_id_max is None` — la representation explicite de « non disponible ».
3. L'agregation, elle, ne voit pas la difference : elle ne compte que sur
   `MN_date_op` et `Libelle_service_B3G`.
4. L'ancien `Batch.executer()` refuse EXPLICITEMENT une source sans `_row_id`
   plutot que de propager un `None` dans son watermark technique.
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

from src.data.batch_agregation import (  # noqa: E402
    AgregateurBatch,
    Batch,
    BatchInvalide,
)
from src.data.monitoring_memoire import EcrivainMemoire  # noqa: E402
from src.data.source_transactions import (  # noqa: E402
    COLONNES_SOURCE_MINIMALES,
    RowIdIndisponible,
    SourceMemoire,
    SourceSimulee,
    SourceSql,
)

P_15MIN = "versement propre "
BORNE = pd.Timestamp("2026-07-28 10:00")

PAIRES = [
    ("2026-07-28 09:03", P_15MIN),
    ("2026-07-28 09:07", P_15MIN),
    ("2026-07-28 09:21", P_15MIN),
]


def _tx(avec_row_id: bool) -> pd.DataFrame:
    colonnes = {
        "MN_date_op": pd.to_datetime([i for i, _ in PAIRES]),
        "Libelle_service_B3G": [libelle for _, libelle in PAIRES],
    }
    if avec_row_id:
        colonnes = {"_row_id": range(1, len(PAIRES) + 1), **colonnes}
    return pd.DataFrame(colonnes)


# --- doubles SQL -----------------------------------------------------------


class _Curseur:
    """Curseur pyodbc minimal : retient le SQL, rend les colonnes demandees."""

    def __init__(self, journal: list[str], colonnes: tuple[str, ...]) -> None:
        self._journal = journal
        self.description = [(c,) for c in colonnes]

    def execute(self, sql, params=()):
        self._journal.append(sql)
        return self

    def fetchall(self):
        return []

    def fetchone(self):
        return (None,)


def _fabrique(journal: list[str], colonnes: tuple[str, ...]):
    class _Conn:
        def cursor(self):
            return _Curseur(journal, colonnes)

    @contextmanager
    def connexion(*args, **kwargs):
        yield _Conn()

    return connexion


# --------------------------------------------------------------------------
# Test 1 — source AVEC _row_id : comportement historique intact
# --------------------------------------------------------------------------


def test_1a_sql_avec_row_id_selectionne_les_trois_colonnes():
    journal: list[str] = []
    source = SourceSql(
        _fabrique(journal, ("_row_id", "MN_date_op", "Libelle_service_B3G"))
    )
    assert source.porte_row_id is True
    source.lire(None, BORNE)
    source.lire(pd.Timestamp("2026-07-28 09:00"), BORNE)
    source.lire_retardataires(BORNE, 0)
    assert all("SELECT _row_id, MN_date_op, Libelle_service_B3G" in s for s in journal)
    assert any("_row_id > ?" in s for s in journal)


def test_1b_memoire_avec_row_id_rend_row_id_max():
    source = SourceMemoire(_tx(True))
    assert source.porte_row_id is True
    lot = source.lire(None, BORNE)
    assert "_row_id" in lot.transactions.columns
    assert lot.row_id_max == 3


def test_1c_lot_vide_ne_fait_pas_reculer_le_watermark():
    source = SourceMemoire(_tx(True))
    lot = source.lire(None, pd.Timestamp("2026-07-28 08:00"), row_id_min=7)
    assert lot.est_vide
    assert lot.row_id_max == 7


# --------------------------------------------------------------------------
# Test 2 — source SANS _row_id : lecture minimale, aucun _row_id dans le SQL
# --------------------------------------------------------------------------


def test_2a_sql_sans_row_id_ne_selectionne_que_le_minimum():
    journal: list[str] = []
    source = SourceSql(
        _fabrique(journal, COLONNES_SOURCE_MINIMALES), inclure_row_id=False
    )
    assert source.porte_row_id is False
    source.lire(None, BORNE)
    source.lire(pd.Timestamp("2026-07-28 09:00"), BORNE)
    assert journal
    for sql in journal:
        assert "SELECT MN_date_op, Libelle_service_B3G" in sql
        assert "_row_id" not in sql
        assert "MN_date_op" in sql  # la selection reste TEMPORELLE


def test_2b_memoire_sans_row_id_lit_normalement():
    source = SourceMemoire(_tx(False))
    assert source.porte_row_id is False
    lot = source.lire(None, BORNE)
    assert list(lot.transactions.columns) == list(COLONNES_SOURCE_MINIMALES)
    assert len(lot.transactions) == 3


def test_2c_le_choix_est_explicite_jamais_deduit_d_une_erreur_sql():
    """Une colonne `_row_id` presente est ignoree si on l'a explicitement exclue."""
    source = SourceMemoire(_tx(True), inclure_row_id=False)
    assert source.porte_row_id is False
    assert "_row_id" not in source.lire(None, BORNE).transactions.columns


def test_2d_retardataires_refuses_explicitement_sans_row_id():
    for source in (
        SourceMemoire(_tx(False)),
        SourceSql(_fabrique([], COLONNES_SOURCE_MINIMALES), inclure_row_id=False),
    ):
        with pytest.raises(RowIdIndisponible):
            source.lire_retardataires(BORNE, 0)


def test_2e_la_source_simulee_relaie_l_information():
    assert SourceSimulee(SourceMemoire(_tx(False))).porte_row_id is False
    assert SourceSimulee(SourceMemoire(_tx(True))).porte_row_id is True


# --------------------------------------------------------------------------
# Test 3 — agregation sans _row_id
# --------------------------------------------------------------------------


def test_3_agregation_identique_avec_et_sans_row_id():
    agregateur = AgregateurBatch()
    avec = agregateur.agreger(SourceMemoire(_tx(True)).lire(None, BORNE).transactions)
    sans = agregateur.agreger(SourceMemoire(_tx(False)).lire(None, BORNE).transactions)
    pd.testing.assert_frame_equal(
        avec.reset_index(drop=True), sans.reset_index(drop=True)
    )
    assert int(sans["nb_transactions"].sum()) == 3


def test_3b_recalcul_sans_row_id():
    """Le recalcul integral n'a besoin que de la selection temporelle."""
    agregateur = AgregateurBatch()
    source = SourceMemoire(_tx(False))
    lot = agregateur.agreger(source.lire(None, BORNE).transactions)
    recalcule = agregateur.recalculer(source, lot, horizon=BORNE)
    assert int(recalcule["nb_transactions"].sum()) == 3


# --------------------------------------------------------------------------
# Test 4 — row_id_max absent
# --------------------------------------------------------------------------


def test_4_row_id_max_vaut_none_quand_indisponible():
    for source in (
        SourceMemoire(_tx(False)),
        SourceSql(_fabrique([], COLONNES_SOURCE_MINIMALES), inclure_row_id=False),
    ):
        assert source.lire(None, BORNE).row_id_max is None
        # meme avec un row_id_min fourni : la source ne l'invente pas
        assert source.lire(None, BORNE, row_id_min=42).row_id_max is None


# --------------------------------------------------------------------------
# Test 5/6 — l'ancien Batch conserve son comportement
# --------------------------------------------------------------------------


def test_5_ancien_batch_inchange_avec_row_id():
    source = SourceMemoire(_tx(True))
    ecrivain = EcrivainMemoire()
    rapport = Batch(source, AgregateurBatch(), ecrivain, flux="test_row_id").executer(
        BORNE
    )
    assert rapport.transactions_lues == 3
    assert rapport.watermark_row_id == 3
    assert ecrivain.lire_etat("test_row_id") == (BORNE, 3)


def test_6_batch_refuse_explicitement_une_source_sans_row_id():
    batch = Batch(
        SourceMemoire(_tx(False)),
        AgregateurBatch(),
        EcrivainMemoire(),
        flux="stateless",
    )
    with pytest.raises(BatchInvalide, match="_row_id"):
        batch.executer(BORNE)
