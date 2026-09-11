"""Etat du worker TEMPS REEL : table, lecture, ecriture (DDL 08).

Ce que cette suite verrouille
-----------------------------
1. La nouvelle table est DISTINCTE de `dbo.batch_agregation_etat`, qui reste
   intacte et continue de servir les anciens flux.
2. Elle ne porte AUCUN watermark de pilotage : la fenetre de production vient
   de l'horloge, et `derniere_borne_fin` n'est qu'une information de
   COUVERTURE destinee a l'API. Un test le verifie sur le DDL lui-meme.
3. Un cycle en ECHEC n'avance NI `dernier_row_id` NI `derniere_borne_fin`.
   C'est l'invariant central : un etat disant « traite » devant des donnees
   absentes est precisement ce que cette conception interdit.
4. Le T-SQL emis est syntaxiquement VALIDE. La lecon de P8-5 est qu'une base
   double ne prouve rien sur ce point : le controle passe donc par
   `SET PARSEONLY ON` contre le vrai moteur, et non par un double.

Aucun test n'ECRIT en base. Les seuls qui ouvrent une connexion reelle emettent
`SET PARSEONLY ON`, qui analyse sans executer, et ils sont ignores si la base
est injoignable.
"""

from __future__ import annotations

import datetime as dt
import inspect
import pathlib
import re
import sys
from contextlib import contextmanager

import pandas as pd
import pytest

RACINE = pathlib.Path(__file__).resolve().parents[1]
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))

from src.data.batch_agregation import (  # noqa: E402
    STATUTS_TEMPS_REEL,
    TABLE_ETAT,
    TABLE_ETAT_TEMPS_REEL,
    EcrivainMonitoring,
    EtatTempsReel,
)
from src.data.monitoring_memoire import EcrivainMemoire  # noqa: E402

DDL = RACINE / "database" / "sql" / "08_create_batch_temps_reel_etat.sql"
FLUX = "production"
T = pd.Timestamp("2026-05-04 10:02:00")


def _sans_commentaires(sql: str) -> str:
    """Le SQL EXECUTABLE, commentaires retires.

    La distinction compte pour ce DDL : ses commentaires CITENT l'ancienne
    architecture (`watermark_date_op`, `batch_agregation_etat`) pour expliquer
    pourquoi la nouvelle table ne la reprend pas. Chercher ces mots dans le
    texte brut confondrait donc l'explication avec la chose expliquee.
    """
    sansbloc = re.sub(r"/\*.*?\*/", " ", sql, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", " ", sansbloc)


@pytest.fixture(scope="module")
def texte() -> str:
    """DDL brut, commentaires compris."""
    return DDL.read_text(encoding="utf-8", errors="replace")


@pytest.fixture(scope="module")
def code(texte: str) -> str:
    """DDL executable, sans commentaires."""
    return _sans_commentaires(texte)


# ---------------------------------------------------------------------------
# Doubles de connexion : ils ENREGISTRENT le SQL, ils ne l'interpretent pas.
# ---------------------------------------------------------------------------


class _Curseur:
    def __init__(self, journal, ligne):
        self._journal = journal
        self._ligne = ligne

    def execute(self, sql, params=()):
        self._journal.append((sql, params))
        return self

    def fetchone(self):
        return self._ligne


def _fabrique(journal, ligne=None):
    class _Conn:
        def cursor(self):
            return _Curseur(journal, ligne)

        def commit(self):
            journal.append(("COMMIT", ()))

    @contextmanager
    def connexion(*args, **kwargs):
        yield _Conn()

    return connexion


def _base_joignable() -> bool:
    try:
        from database.connexion import connexion

        with connexion() as conn:
            conn.cursor().execute("SELECT 1").fetchone()
        return True
    except Exception:  # noqa: BLE001 - joignable ou non, rien d'autre a dire
        return False


sql_reel = pytest.mark.skipif(
    not _base_joignable(),
    reason="SQL Server injoignable - controle de syntaxe ignore",
)


# ---------------------------------------------------------------------------
# A. Le DDL
# ---------------------------------------------------------------------------


class TestDdl:
    def test_A01_le_fichier_existe(self):
        assert DDL.exists(), f"DDL absent : {DDL}"

    def test_A02_creation_idempotente(self, texte):
        """Rejouer le script ne doit rien casser : meme garde que les DDL 01-07."""
        assert "IF OBJECT_ID('dbo.batch_temps_reel_etat', 'U') IS NULL" in texte
        assert texte.count("CREATE TABLE") == 1

    def test_A03_les_huit_colonnes_attendues(self, code):
        for colonne in (
            "flux",
            "dernier_row_id",
            "derniere_borne_fin",
            "derniere_execution",
            "statut",
            "message",
            "cycles_executes",
            "transactions_traitees",
        ):
            assert colonne in code, colonne

    def test_A04_aucun_watermark_de_pilotage(self, code, texte):
        """LE test de la decision d'architecture.

        `watermark_date_op` appartient a l'ancienne table et a elle seule. Sa
        presence ici signifierait que la fenetre peut se calculer autrement
        que sur l'horloge - exactement ce que cette architecture ecarte.

        Le controle porte sur le SQL EXECUTABLE, pas sur le fichier : les
        commentaires citent l'ancienne colonne pour expliquer pourquoi elle
        n'est pas reprise, et cette explication doit rester possible. Le
        second `assert` verifie d'ailleurs qu'elle est bien presente.
        """
        assert "watermark_date_op" not in code
        assert "watermark_row_id" not in code
        assert "watermark_date_op" in texte, (
            "le DDL doit EXPLIQUER pourquoi il ne reprend pas le watermark "
            "de l'ancienne table"
        )

    def test_A05_aucun_verrou_porte_par_la_table(self, code):
        """Le verrouillage passera par `sp_getapplock`, pas par une colonne."""
        assert "verrou" not in code.lower()
        assert "lock" not in code.lower().replace("holdlock", "")

    def test_A06_l_ancienne_table_n_est_pas_touchee(self, code):
        """Le script ne doit ni ALTER, ni DROP, ni ecrire quoi que ce soit.

        Le controle porte sur le SQL executable : l'ancienne table est CITEE
        en commentaire, ce qui est souhaitable, mais elle ne doit apparaitre
        dans AUCUNE instruction.
        """
        haut = code.upper()
        for verbe in ("DROP", "ALTER", "TRUNCATE", "DELETE", "UPDATE", "INSERT"):
            assert verbe not in haut, verbe
        assert "batch_agregation_etat" not in code

    def test_A07_les_contraintes_validees_sont_presentes(self, code):
        for contrainte in (
            "PK_batch_temps_reel_etat",
            "CK_btr_statut",
            "CK_btr_message_si_erreur",
            "CK_btr_borne_si_ok",
            "CK_btr_row_id_positif",
            "CK_btr_compteurs",
        ):
            assert contrainte in code, contrainte

    def test_A08_aucun_index_secondaire(self, code):
        """Une poignee de lignes, un seul acces : la PK clusterisee suffit."""
        haut = code.upper()
        assert "CREATE INDEX" not in haut
        assert "CREATE NONCLUSTERED" not in haut
        assert "CREATE UNIQUE" not in haut

    def test_A09_le_risque_du_max_row_id_est_documente(self, texte):
        """La decision D-2 (option a) est assumee : elle doit se lire ici."""
        bas = texte.lower()
        assert "commit" in bas
        assert "identity" in bas


# ---------------------------------------------------------------------------
# B. Les deux tables ne se confondent pas
# ---------------------------------------------------------------------------


def test_B01_les_deux_tables_d_etat_sont_distinctes():
    assert TABLE_ETAT == "dbo.batch_agregation_etat"
    assert TABLE_ETAT_TEMPS_REEL == "dbo.batch_temps_reel_etat"
    assert TABLE_ETAT != TABLE_ETAT_TEMPS_REEL


def test_B02_les_statuts_sont_alignes_sur_le_ddl():
    texte = DDL.read_text(encoding="utf-8", errors="replace")
    for statut in STATUTS_TEMPS_REEL:
        assert f"'{statut}'" in texte, statut


# ---------------------------------------------------------------------------
# C. L'etat neutre
# ---------------------------------------------------------------------------


class TestEtatInitial:
    def test_C01_l_etat_par_defaut_n_affirme_rien(self):
        etat = EtatTempsReel()
        assert etat.dernier_row_id == 0
        assert etat.derniere_borne_fin is None
        assert etat.statut == "jamais_execute"
        assert etat.message is None
        assert not etat.a_deja_reussi

    def test_C02_un_flux_inconnu_rend_l_etat_neutre_sans_rien_fabriquer(self):
        assert EcrivainMemoire().lire_etat_temps_reel("inconnu") == EtatTempsReel()

    def test_C03_flux_inconnu_en_sql_rend_l_etat_neutre(self):
        journal = []
        ecrivain = EcrivainMonitoring(_fabrique(journal, ligne=None))
        assert ecrivain.lire_etat_temps_reel(FLUX) == EtatTempsReel()
        sql, params = journal[0]
        assert TABLE_ETAT_TEMPS_REEL in sql
        assert TABLE_ETAT not in sql
        assert params == (FLUX,)

    def test_C04_une_ligne_existante_est_relue_telle_quelle(self):
        ligne = (1050, dt.datetime(2026, 5, 4, 10, 2), "ok", None, 3, 120)
        ecrivain = EcrivainMonitoring(_fabrique([], ligne=ligne))
        etat = ecrivain.lire_etat_temps_reel(FLUX)
        assert etat.dernier_row_id == 1050
        assert etat.derniere_borne_fin == pd.Timestamp("2026-05-04 10:02")
        assert etat.statut == "ok"
        assert etat.cycles_executes == 3
        assert etat.transactions_traitees == 120
        assert etat.a_deja_reussi


# ---------------------------------------------------------------------------
# D. Cycle REUSSI
# ---------------------------------------------------------------------------


class TestSucces:
    def test_D01_le_succes_avance_la_couverture(self):
        e = EcrivainMemoire()
        e.ecrire_succes_temps_reel(FLUX, 1000, T, transactions_traitees=42)
        etat = e.lire_etat_temps_reel(FLUX)
        assert etat.dernier_row_id == 1000
        assert etat.derniere_borne_fin == T
        assert etat.statut == "ok"
        assert etat.message is None
        assert etat.cycles_executes == 1
        assert etat.transactions_traitees == 42
        assert etat.a_deja_reussi

    def test_D02_deux_cycles_cumulent_les_compteurs(self):
        """Le scenario de l'enonce : 10:00 -> 1000, puis 10:02 -> 1050."""
        e = EcrivainMemoire()
        e.ecrire_succes_temps_reel(FLUX, 1000, pd.Timestamp("2026-05-04 10:00"), 40)
        e.ecrire_succes_temps_reel(FLUX, 1050, pd.Timestamp("2026-05-04 10:02"), 10)
        etat = e.lire_etat_temps_reel(FLUX)
        assert etat.dernier_row_id == 1050
        assert etat.derniere_borne_fin == pd.Timestamp("2026-05-04 10:02")
        assert etat.cycles_executes == 2
        assert etat.transactions_traitees == 50

    def test_D03_un_cycle_sans_transaction_reste_un_succes(self):
        """Une fenetre creuse est un cycle VALIDE : la couverture avance, et
        c'est elle qui fondera le `0` de l'API. Le `_row_id`, lui, ne bouge
        pas - aucune ligne nouvelle n'a ete vue."""
        e = EcrivainMemoire()
        e.ecrire_succes_temps_reel(FLUX, 1000, pd.Timestamp("2026-05-04 10:00"), 40)
        e.ecrire_succes_temps_reel(FLUX, 1000, pd.Timestamp("2026-05-04 10:02"), 0)
        etat = e.lire_etat_temps_reel(FLUX)
        assert etat.dernier_row_id == 1000
        assert etat.derniere_borne_fin == pd.Timestamp("2026-05-04 10:02")
        assert etat.statut == "ok"

    def test_D04_la_borne_est_tronquee_a_la_seconde(self):
        """`datetime2(0)` arrondit au plus proche : une couverture arrondie
        vers le HAUT declarerait traitee une periode qui ne l'est pas tout a
        fait. On tronque, ce qui ne peut aller que dans le sens prudent."""
        e = EcrivainMemoire()
        e.ecrire_succes_temps_reel(FLUX, 1, pd.Timestamp("2026-05-04 10:02:59.999"))
        borne = e.lire_etat_temps_reel(FLUX).derniere_borne_fin
        assert borne == pd.Timestamp("2026-05-04 10:02:59")

    def test_D04b_la_troncature_vaut_aussi_pour_la_voie_SQL(self):
        journal = []
        EcrivainMonitoring(_fabrique(journal)).ecrire_succes_temps_reel(
            FLUX, 1, pd.Timestamp("2026-05-04 10:02:59.999")
        )
        assert journal[0][1][2] == dt.datetime(2026, 5, 4, 10, 2, 59)

    def test_D05_le_sql_du_succes_vise_la_bonne_table(self):
        journal = []
        ecrivain = EcrivainMonitoring(_fabrique(journal))
        ecrivain.ecrire_succes_temps_reel(FLUX, 1050, T, 10)
        sql, params = journal[0]
        assert f"MERGE {TABLE_ETAT_TEMPS_REEL}" in sql
        assert TABLE_ETAT not in sql
        assert "WITH (HOLDLOCK)" in sql
        assert params == (FLUX, 1050, dt.datetime(2026, 5, 4, 10, 2, 0), 10)
        assert ("COMMIT", ()) in journal

    def test_D06_le_succes_efface_un_message_d_erreur_precedent(self):
        """Un message survivant a une reprise reussie ferait croire a un
        incident en cours. `CK_btr_message_si_erreur` l'interdit en base ; les
        deux voies doivent donc l'effacer."""
        e = EcrivainMemoire()
        e.ecrire_echec_temps_reel(FLUX, "panne SQL")
        e.ecrire_succes_temps_reel(FLUX, 10, T)
        assert e.lire_etat_temps_reel(FLUX).message is None

        journal = []
        EcrivainMonitoring(_fabrique(journal)).ecrire_succes_temps_reel(FLUX, 10, T)
        assert "message               = NULL" in journal[0][0]


# ---------------------------------------------------------------------------
# E. Cycle en ECHEC - l'invariant central
# ---------------------------------------------------------------------------


class TestEchec:
    def test_E01_l_echec_n_avance_NI_le_row_id_NI_la_couverture(self):
        e = EcrivainMemoire()
        e.ecrire_succes_temps_reel(FLUX, 1000, T, 40)
        avant = e.lire_etat_temps_reel(FLUX)

        e.ecrire_echec_temps_reel(FLUX, "ODBC : connexion perdue")
        apres = e.lire_etat_temps_reel(FLUX)

        assert apres.dernier_row_id == avant.dernier_row_id
        assert apres.derniere_borne_fin == avant.derniere_borne_fin
        assert apres.transactions_traitees == avant.transactions_traitees
        assert apres.statut == "erreur"
        assert apres.message == "ODBC : connexion perdue"
        # Le cycle a bien EU LIEU : il compte, meme rate.
        assert apres.cycles_executes == avant.cycles_executes + 1

    def test_E02_la_voie_de_l_echec_ne_PEUT_PAS_avancer_la_couverture(self):
        """Propriete de CONCEPTION, pas de comportement.

        La signature de la voie d'echec n'accepte ni `dernier_row_id` ni
        `borne_fin`. L'invariant du test precedent n'est donc pas garanti par
        un controle a l'execution, mais par l'impossibilite d'exprimer
        l'inverse. Ce test constate cette impossibilite.
        """
        for ecrivain in (EcrivainMonitoring, EcrivainMemoire):
            parametres = set(
                inspect.signature(ecrivain.ecrire_echec_temps_reel).parameters
            )
            assert parametres == {"self", "flux", "message"}, ecrivain.__name__

    def test_E03_un_echec_des_le_premier_cycle_n_invente_aucune_couverture(self):
        e = EcrivainMemoire()
        e.ecrire_echec_temps_reel(FLUX, "table source introuvable")
        etat = e.lire_etat_temps_reel(FLUX)
        assert etat.dernier_row_id == 0
        assert etat.derniere_borne_fin is None
        assert not etat.a_deja_reussi

    @pytest.mark.parametrize("vide", ["", "   ", None])
    def test_E04_un_echec_sans_cause_est_refuse(self, vide):
        with pytest.raises(ValueError, match="message non vide"):
            EcrivainMemoire().ecrire_echec_temps_reel(FLUX, vide)
        with pytest.raises(ValueError, match="message non vide"):
            EcrivainMonitoring(_fabrique([])).ecrire_echec_temps_reel(FLUX, vide)

    def test_E05_le_sql_de_l_echec_ne_reecrit_pas_la_couverture(self):
        journal = []
        EcrivainMonitoring(_fabrique(journal)).ecrire_echec_temps_reel(FLUX, "boom")
        sql, params = journal[0]
        branche_maj = sql.split("WHEN MATCHED THEN")[1].split("WHEN NOT MATCHED")[0]
        assert "dernier_row_id" not in branche_maj
        assert "derniere_borne_fin" not in branche_maj
        assert "transactions_traitees" not in branche_maj
        assert params == (FLUX, "boom")

    def test_E06_le_message_est_borne_a_la_longueur_de_la_colonne(self):
        e = EcrivainMemoire()
        e.ecrire_echec_temps_reel(FLUX, "x" * 900)
        assert len(e.lire_etat_temps_reel(FLUX).message) == 500

        journal = []
        EcrivainMonitoring(_fabrique(journal)).ecrire_echec_temps_reel(FLUX, "x" * 900)
        assert len(journal[0][1][1]) == 500

    def test_E07_le_cycle_suivant_reprend_au_meme_point(self):
        """La consequence exploitable de E01 : apres un echec, l'etat lu par le
        cycle suivant est celui d'avant l'echec."""
        e = EcrivainMemoire()
        e.ecrire_succes_temps_reel(FLUX, 1000, T, 40)
        e.ecrire_echec_temps_reel(FLUX, "panne")
        assert e.lire_etat_temps_reel(FLUX).dernier_row_id == 1000


# ---------------------------------------------------------------------------
# F. Isolation : entre flux, et entre les deux architectures
# ---------------------------------------------------------------------------


def test_F01_deux_flux_ne_se_contaminent_pas():
    """La cle `flux` existe pour cela : production et recette sur une meme
    base ne doivent jamais se lire l'une l'autre."""
    e = EcrivainMemoire()
    e.ecrire_succes_temps_reel("production", 1000, T, 40)
    e.ecrire_echec_temps_reel("recette", "panne de recette")
    assert e.lire_etat_temps_reel("production").statut == "ok"
    assert e.lire_etat_temps_reel("production").dernier_row_id == 1000
    assert e.lire_etat_temps_reel("recette").statut == "erreur"
    assert e.lire_etat_temps_reel("recette").dernier_row_id == 0


def test_F02_l_ancien_etat_et_le_nouveau_sont_deux_stocks_separes():
    """Ecrire l'un ne doit rien changer a l'autre : l'ancienne architecture
    continue de tourner sur `batch_agregation_etat`, intacte - meme sous un
    nom de flux IDENTIQUE."""
    e = EcrivainMemoire()
    e.ecrire_etat("simulation", pd.Timestamp("2026-01-01"), 7, 3)
    e.ecrire_succes_temps_reel("simulation", 1000, T, 40)
    assert e.lire_etat("simulation") == (pd.Timestamp("2026-01-01"), 7)
    assert e.lire_etat_temps_reel("simulation").dernier_row_id == 1000


def test_F03_l_ancienne_voie_n_a_pas_change_de_comportement():
    """Non-regression explicite : `lire_etat` / `ecrire_etat` sont intactes."""
    e = EcrivainMemoire()
    assert e.lire_etat("inconnu") == (None, 0)
    e.ecrire_etat("f", pd.Timestamp("2026-05-04 08:30"), 12, 5)
    assert e.lire_etat("f") == (pd.Timestamp("2026-05-04 08:30"), 12)
    e.reinitialiser_etat("f")
    assert e.lire_etat("f") == (None, 0)


# ---------------------------------------------------------------------------
# G. Le T-SQL est reellement valide (lecon de P8-5)
# ---------------------------------------------------------------------------


def _analysable(sql: str) -> str:
    """Remplace les `?` par des litteraux TYPES.

    Les marqueurs pyodbc ne sont pas de la syntaxe T-SQL : tels quels, ils
    feraient echouer l'analyse pour une raison sans rapport avec la requete.
    Les litteraux sont types afin que l'analyseur voie les memes types que
    ceux que pyodbc enverra.
    """
    litteraux = [
        "'un_flux'",
        "CAST(0 AS bigint)",
        "CAST('2026-05-04T10:02:00' AS datetime2(0))",
        "CAST(0 AS bigint)",
    ]
    for valeur in litteraux:
        if "?" not in sql:
            break
        sql = sql.replace("?", valeur, 1)
    return sql.replace("?", "'x'")


@sql_reel
def test_G01_le_sql_emis_est_syntaxiquement_valide():
    """`SET PARSEONLY ON` ANALYSE sans EXECUTER : aucune ecriture, aucune
    lecture, et aucune dependance a l'existence de la table.

    Ce controle existe parce qu'une base double ne prouve rien sur la validite
    du T-SQL : en P8-5, un `MERGE` invalide passait tous les tests en double et
    echouait contre le vrai moteur.
    """
    from database.connexion import connexion

    journal = []
    ecrivain = EcrivainMonitoring(_fabrique(journal))
    ecrivain.lire_etat_temps_reel(FLUX)
    ecrivain.ecrire_succes_temps_reel(FLUX, 1050, T, 10)
    ecrivain.ecrire_echec_temps_reel(FLUX, "boom")

    requetes = [sql for sql, _ in journal if sql != "COMMIT"]
    assert len(requetes) == 3, "les trois voies doivent avoir emis du SQL"

    with connexion() as conn:
        curseur = conn.cursor()
        curseur.execute("SET PARSEONLY ON")
        try:
            for sql in requetes:
                curseur.execute(_analysable(sql))
        finally:
            curseur.execute("SET PARSEONLY OFF")


@sql_reel
def test_G02_le_ddl_lui_meme_est_syntaxiquement_valide():
    """Le script de creation doit parser, sinon il echouera au deploiement."""
    from database.connexion import connexion

    texte = DDL.read_text(encoding="utf-8", errors="replace")
    lots = [lot.strip() for lot in texte.split("\nGO") if lot.strip()]
    assert lots, "le DDL doit contenir au moins un lot"

    with connexion() as conn:
        curseur = conn.cursor()
        curseur.execute("SET PARSEONLY ON")
        try:
            for lot in lots:
                curseur.execute(lot)
        finally:
            curseur.execute("SET PARSEONLY OFF")


@sql_reel
def test_G03_la_table_n_a_PAS_ete_creee_par_cette_suite():
    """Garde-fou : cette etape ne cree aucune table.

    Si un test avait EXECUTE le DDL au lieu de l'ANALYSER, il se verrait ici.
    Le jour ou la table sera reellement deployee, ce test devra etre retire -
    il ne verrouille pas une propriete du produit, mais le perimetre de cette
    etape.
    """
    from database.connexion import connexion

    with connexion() as conn:
        curseur = conn.cursor()
        curseur.execute("SELECT OBJECT_ID('dbo.batch_temps_reel_etat', 'U')")
        assert curseur.fetchone()[0] is None, (
            "dbo.batch_temps_reel_etat existe : une execution a eu lieu la ou "
            "seule une analyse etait prevue."
        )
