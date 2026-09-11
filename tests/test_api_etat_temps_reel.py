"""Aiguillage d'architecture de l'etat du batch (etape D-3).

Ce que cette suite verrouille
-----------------------------
1. Sans configuration, RIEN ne change : `MYWAFACASH_BATCH_ARCHITECTURE` absente
   vaut 'historique', et l'API lit `batch_agregation_etat` comme avant.
2. En 'temps_reel', l'API lit `batch_temps_reel_etat.derniere_borne_fin`, et
   n'interroge JAMAIS l'ancienne table.
3. Une valeur inconnue est REFUSEE, jamais rabattue sur le defaut.
4. La distinction metier `0` / `null` est preservee a l'identique sous les deux
   architectures : c'est la seule chose que le dashboard voit.
5. Apres un cycle en echec, la couverture du dernier succes reste SERVIE - on
   ne filtre pas `statut = 'ok'`.
6. Les deux architectures sont etanches, y compris sous un nom de flux
   IDENTIQUE.

`derniere_borne_fin` est une information de COUVERTURE. Aucun test n'en fait un
watermark de pilotage, et le batch ne la lit pas : sa fenetre viendra de
l'horloge, `[T - 30 min ; T]`.

Aucun test n'ouvre de connexion SQL : la base double journalise tout le SQL
recu et refuse le moindre verbe d'ecriture.
"""

from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

import pytest

RACINE = Path(__file__).resolve().parents[1]
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))

from src.api import lecture_dashboard  # noqa: E402
from src.api.app import creer_app  # noqa: E402
from src.api.service_activite import (  # noqa: E402
    ARCHITECTURE_DEFAUT,
    ARCHITECTURES,
    VARIABLE_ARCHITECTURE,
    ArchitectureInvalide,
    architecture_batch,
    construire_activite,
    construire_creneau,
    watermark_batch,
)
from tests.double_lecture_api import (  # noqa: E402
    BaseDouble,
    ligne_etat_temps_reel,
    ligne_reel,
)

FLUX = "flux_test"
LUNDI = dt.date(2026, 7, 13)
P_15MIN = 10  # CMI TO WALLET -> lgbm_15min, comme les autres suites API

#: 08:30 : le creneau [08:15, 08:30[ est integralement traite, [08:30, 08:45[
#: ne l'est pas. La borne est la meme sous les deux architectures, ce qui rend
#: leurs resultats directement comparables.
COUVERTURE = dt.datetime(2026, 7, 13, 8, 30)


@pytest.fixture(autouse=True)
def _flux_de_test(monkeypatch):
    monkeypatch.setenv("MYWAFACASH_BATCH_FLUX", FLUX)


@pytest.fixture
def historique(monkeypatch):
    monkeypatch.setenv(VARIABLE_ARCHITECTURE, "historique")


@pytest.fixture
def temps_reel(monkeypatch):
    monkeypatch.setenv(VARIABLE_ARCHITECTURE, "temps_reel")


def etat_ancien(watermark, flux=FLUX):
    """Une ligne de `dbo.batch_agregation_etat`."""
    return {
        "flux": flux,
        "watermark_date_op": watermark,
        "maj_le": dt.datetime(2026, 7, 13, 9, 0),
    }


def _base_ancienne(watermark=COUVERTURE, **kwargs):
    return BaseDouble(etat_batch=[etat_ancien(watermark)], **kwargs)


def _base_nouvelle(borne=COUVERTURE, statut="ok", **kwargs):
    return BaseDouble(
        etat_temps_reel=[ligne_etat_temps_reel(FLUX, borne, statut=statut)], **kwargs
    )


def _tables_lues(base) -> set[str]:
    """Noms de tables reellement cites dans le SQL emis."""
    lues = set()
    for sql, _params in base.sql_emis:
        haut = sql.upper()
        if "BATCH_TEMPS_REEL_ETAT" in haut:
            lues.add(lecture_dashboard.TABLE_ETAT_TEMPS_REEL)
        elif "BATCH_AGREGATION_ETAT" in haut:
            lues.add(lecture_dashboard.TABLE_ETAT_BATCH)
    return lues


# ---------------------------------------------------------------------------
# 1 a 4. Resolution de l'architecture
# ---------------------------------------------------------------------------


class TestResolution:
    def test_01_variable_absente_vaut_historique(self, monkeypatch):
        """Sans configuration, le comportement est celui d'AVANT D-3."""
        monkeypatch.delenv(VARIABLE_ARCHITECTURE, raising=False)
        assert architecture_batch() == "historique"
        assert ARCHITECTURE_DEFAUT == "historique"

    @pytest.mark.parametrize("valeur", ["historique", "temps_reel"])
    def test_02_les_deux_valeurs_sont_acceptees(self, monkeypatch, valeur):
        monkeypatch.setenv(VARIABLE_ARCHITECTURE, valeur)
        assert architecture_batch() == valeur
        assert valeur in ARCHITECTURES

    @pytest.mark.parametrize("valeur", ["  TEMPS_REEL ", "Historique"])
    def test_03_casse_et_espaces_sont_tolerés(self, monkeypatch, valeur):
        monkeypatch.setenv(VARIABLE_ARCHITECTURE, valeur)
        assert architecture_batch() == valeur.strip().lower()

    @pytest.mark.parametrize(
        "valeur", ["tempsreel", "temps-reel", "realtime", "prod", "historiques"]
    )
    def test_04_valeur_inconnue_est_refusee(self, monkeypatch, valeur):
        """On refuse plutot que de retomber en silence sur le defaut : une
        faute de frappe ferait lire la mauvaise table d'etat, donc afficher une
        couverture qui n'est pas la bonne, sans que rien ne le signale."""
        monkeypatch.setenv(VARIABLE_ARCHITECTURE, valeur)
        with pytest.raises(ArchitectureInvalide, match=VARIABLE_ARCHITECTURE):
            architecture_batch()

    def test_04b_variable_vide_equivaut_a_absente(self, monkeypatch):
        monkeypatch.setenv(VARIABLE_ARCHITECTURE, "   ")
        assert architecture_batch() == ARCHITECTURE_DEFAUT


# ---------------------------------------------------------------------------
# 5 a 8. La table lue, et elle seule
# ---------------------------------------------------------------------------


class TestTableLue:
    def test_05_historique_lit_l_ancienne_table(self, historique):
        base = _base_ancienne()
        assert watermark_batch(fabrique_connexion=base.fabrique()) == COUVERTURE
        assert _tables_lues(base) == {lecture_dashboard.TABLE_ETAT_BATCH}

    def test_06_temps_reel_lit_la_nouvelle_table(self, temps_reel):
        base = _base_nouvelle()
        assert watermark_batch(fabrique_connexion=base.fabrique()) == COUVERTURE
        assert _tables_lues(base) == {lecture_dashboard.TABLE_ETAT_TEMPS_REEL}

    def test_07_temps_reel_n_interroge_JAMAIS_l_ancienne_table(self, temps_reel):
        """Aucun repli, aucune sonde : la decision est prise par la variable."""
        base = _base_nouvelle()
        watermark_batch(fabrique_connexion=base.fabrique())
        for sql, _ in base.sql_emis:
            assert "batch_agregation_etat" not in sql

    def test_08_historique_n_interroge_JAMAIS_la_nouvelle_table(self, historique):
        base = _base_ancienne()
        watermark_batch(fabrique_connexion=base.fabrique())
        for sql, _ in base.sql_emis:
            assert "batch_temps_reel_etat" not in sql

    def test_08b_aucun_alias_trompeur_sur_la_colonne(self):
        """`derniere_borne_fin` n'est pas renommee `watermark_date_op`.

        L'alias rendrait les deux lectures interchangeables au prix d'un
        contresens : un lecteur y verrait un watermark de PILOTAGE la ou il n'y
        a qu'une COUVERTURE.
        """
        sql = lecture_dashboard.SQL_WATERMARK_TEMPS_REEL
        assert "derniere_borne_fin" in sql
        assert "watermark_date_op" not in sql
        assert " AS " not in sql.upper()


# ---------------------------------------------------------------------------
# 9 a 12. Les ignorances, rendues telles quelles
# ---------------------------------------------------------------------------


class TestIgnorance:
    def test_09_flux_inconnu_rend_none(self, temps_reel):
        """Table vide : aucun flux n'y est declare."""
        base = BaseDouble()
        assert watermark_batch(fabrique_connexion=base.fabrique()) is None

    def test_10_borne_nulle_rend_none(self, temps_reel):
        """Flux declare, aucun cycle encore reussi : `derniere_borne_fin` est
        `NULL`. Distinct d'un flux absent en base, identique pour l'appelant."""
        base = _base_nouvelle(borne=None, statut="jamais_execute")
        assert watermark_batch(fabrique_connexion=base.fabrique()) is None

    def test_11_aucune_valeur_n_est_fabriquee(self, temps_reel):
        """L'horloge n'est jamais consultee en remplacement."""
        base = BaseDouble()
        assert watermark_batch(fabrique_connexion=base.fabrique()) is None

    def test_12_le_flux_est_celui_de_l_environnement(self, temps_reel, monkeypatch):
        monkeypatch.setenv("MYWAFACASH_BATCH_FLUX", "un_autre")
        base = BaseDouble(
            etat_temps_reel=[
                ligne_etat_temps_reel(FLUX, COUVERTURE),
                ligne_etat_temps_reel("un_autre", dt.datetime(2026, 7, 13, 18, 0)),
            ]
        )
        marque = watermark_batch(fabrique_connexion=base.fabrique())
        assert marque == dt.datetime(2026, 7, 13, 18, 0)


# ---------------------------------------------------------------------------
# 13 a 15. Echec du worker : la couverture acquise reste servie (decision 12)
# ---------------------------------------------------------------------------


class TestApresEchec:
    def test_13_statut_erreur_ne_masque_pas_la_couverture(self, temps_reel):
        """LE test de la decision 12.

        Apres un cycle en echec, `derniere_borne_fin` conserve la valeur du
        dernier succes. Cette couverture reste ACQUISE : le worker a seulement
        cesse de progresser. La masquer ferait afficher `null` sur des periodes
        bel et bien mesurees.
        """
        base = _base_nouvelle(statut="erreur")
        assert watermark_batch(fabrique_connexion=base.fabrique()) == COUVERTURE

    def test_14_echec_sans_couverture_prealable_rend_none(self, temps_reel):
        """Un echec des le premier cycle n'invente aucune couverture."""
        base = _base_nouvelle(borne=None, statut="erreur")
        assert watermark_batch(fabrique_connexion=base.fabrique()) is None

    def test_15_le_statut_n_est_pas_un_filtre_SQL(self):
        """La requete SELECTionne `statut` sans le filtrer : c'est une
        information, pas un critere."""
        sql = lecture_dashboard.SQL_WATERMARK_TEMPS_REEL
        assert "statut" in sql
        clause_where = sql.upper().split("WHERE")[1]
        assert "STATUT" not in clause_where


# ---------------------------------------------------------------------------
# 16 a 19. La distinction metier 0 / null, identique sous les deux architectures
# ---------------------------------------------------------------------------


def _serie(base, maintenant=dt.datetime(2026, 7, 13, 12, 0)):
    corps = construire_activite(
        P_15MIN, LUNDI, maintenant=maintenant, fabrique_connexion=base.fabrique()
    )
    return {p["plage_horaire_id"]: p["reel"] for p in corps["series"]}


class TestZeroVersusNull:
    #: Slot 34 = [08:15, 08:30[ : traite (heure_fin <= 08:30), sans ligne -> 0
    #: Slot 35 = [08:30, 08:45[ : NON traite, sans ligne                  -> null
    SLOT_TRAITE = 34
    SLOT_NON_TRAITE = 35

    def test_16_historique_zero_et_null(self, historique):
        serie = _serie(_base_ancienne(reel=[ligne_reel(P_15MIN, LUNDI, 33, 5)]))
        assert serie[33] == 5
        assert serie[self.SLOT_TRAITE] == 0
        assert serie[self.SLOT_NON_TRAITE] is None

    def test_17_temps_reel_zero_et_null(self, temps_reel):
        serie = _serie(_base_nouvelle(reel=[ligne_reel(P_15MIN, LUNDI, 33, 5)]))
        assert serie[33] == 5
        assert serie[self.SLOT_TRAITE] == 0
        assert serie[self.SLOT_NON_TRAITE] is None

    def test_18_les_deux_architectures_donnent_la_MEME_serie(
        self, monkeypatch
    ):
        """A couverture egale, la table lue n'a aucun effet observable.

        C'est la propriete qui autorise la bascule : le dashboard ne voit que
        cette serie, et elle ne change pas.
        """
        lignes = [ligne_reel(P_15MIN, LUNDI, 33, 5)]

        monkeypatch.setenv(VARIABLE_ARCHITECTURE, "historique")
        ancienne = _serie(_base_ancienne(reel=lignes))

        monkeypatch.setenv(VARIABLE_ARCHITECTURE, "temps_reel")
        nouvelle = _serie(_base_nouvelle(reel=lignes))

        assert ancienne == nouvelle

    def test_19_apres_un_echec_le_zero_reste_un_zero(self, temps_reel):
        """Corollaire de la decision 12 : un echec ne transforme pas en `null`
        des periodes deja couvertes."""
        base = _base_nouvelle(statut="erreur", reel=[ligne_reel(P_15MIN, LUNDI, 33, 5)])
        serie = _serie(base)
        assert serie[self.SLOT_TRAITE] == 0
        assert serie[self.SLOT_NON_TRAITE] is None


# ---------------------------------------------------------------------------
# 20 a 22. /api/creneau et /api/etat-batch
# ---------------------------------------------------------------------------


class TestEndpoints:
    def test_20_creneau_designe_sa_cible_depuis_la_nouvelle_table(self, temps_reel):
        """Le creneau cible vient de la couverture, jamais de l'horloge."""
        base = _base_nouvelle(reel=[ligne_reel(P_15MIN, LUNDI, 33, 5)])
        corps = construire_creneau(P_15MIN, LUNDI, fabrique_connexion=base.fabrique())
        assert corps["creneau"]["heure_debut"] == "2026-07-13T08:30:00"
        assert _tables_lues(base) == {lecture_dashboard.TABLE_ETAT_TEMPS_REEL}

    def test_21_creneau_sans_couverture_refuse_plutot_que_deviner(self, temps_reel):
        base = BaseDouble()
        app = creer_app(fabrique_connexion=base.fabrique())
        app.config.update(TESTING=True)
        reponse = app.test_client().get(f"/api/creneau?produit_id={P_15MIN}")
        assert reponse.status_code == 409
        assert reponse.get_json()["erreur"]["code"] == "watermark_absent"

    def test_22_etat_batch_expose_l_architecture(self, temps_reel):
        base = _base_nouvelle()
        app = creer_app(fabrique_connexion=base.fabrique())
        app.config.update(TESTING=True)
        corps = app.test_client().get("/api/etat-batch").get_json()
        assert corps == {
            "flux": FLUX,
            "watermark": "2026-07-13T08:30:00",
            "architecture": "temps_reel",
        }

    def test_23_sante_expose_flux_et_architecture(self, temps_reel):
        """`/api/sante` n'ouvre aucune connexion : un exploitant doit pouvoir
        verifier la configuration meme base injoignable."""
        app = creer_app(fabrique_connexion=BaseDouble().fabrique())
        app.config.update(TESTING=True)
        corps = app.test_client().get("/api/sante").get_json()
        assert corps["architecture"] == "temps_reel"
        assert corps["flux"] == FLUX
        assert corps["lecture_seule"] is True

    def test_24_configuration_fautive_n_est_pas_une_erreur_SQL(self, monkeypatch):
        """Un 503 « lecture impossible » enverrait chercher la panne du cote du
        serveur, alors qu'une variable d'environnement est en cause."""
        monkeypatch.setenv(VARIABLE_ARCHITECTURE, "n_importe_quoi")
        app = creer_app(fabrique_connexion=BaseDouble().fabrique())
        app.config.update(TESTING=True)
        client = app.test_client()
        for url in (
            "/api/etat-batch",
            f"/api/activite?produit_id={P_15MIN}&date=2026-07-13",
            f"/api/creneau?produit_id={P_15MIN}",
        ):
            reponse = client.get(url)
            assert reponse.status_code == 500, url
            assert reponse.get_json()["erreur"]["code"] == "configuration_invalide", url


# ---------------------------------------------------------------------------
# 25 a 27. Etancheite et lecture seule
# ---------------------------------------------------------------------------


def test_25_les_deux_architectures_sont_etanches(monkeypatch):
    """Meme nom de flux, deux couvertures independantes : aucune ne voit
    l'autre. C'est ce qui permet a la demonstration de continuer a tourner en
    'historique' pendant que la production tourne en 'temps_reel'."""
    base = BaseDouble(
        etat_batch=[etat_ancien(dt.datetime(2026, 7, 13, 6, 0))],
        etat_temps_reel=[ligne_etat_temps_reel(FLUX, dt.datetime(2026, 7, 13, 18, 0))],
    )
    monkeypatch.setenv(VARIABLE_ARCHITECTURE, "historique")
    assert watermark_batch(fabrique_connexion=base.fabrique()) == dt.datetime(
        2026, 7, 13, 6, 0
    )
    monkeypatch.setenv(VARIABLE_ARCHITECTURE, "temps_reel")
    assert watermark_batch(fabrique_connexion=base.fabrique()) == dt.datetime(
        2026, 7, 13, 18, 0
    )


def test_26_la_nouvelle_lecture_est_strictement_SELECT(temps_reel):
    """La base double refuse tout verbe d'ecriture ; ce test le constate sur la
    nouvelle requete et verifie qu'elle est PARAMETREE."""
    base = _base_nouvelle()
    watermark_batch(fabrique_connexion=base.fabrique())
    sql, params = base.sql_emis[0]
    assert " ".join(sql.split()).upper().startswith("SELECT")
    assert "?" in sql
    assert params == (FLUX,)
    for verbe in lecture_dashboard.VERBES_ECRITURE:
        assert verbe not in sql.upper()


def test_27_aucune_ecriture_sur_le_chemin_complet(temps_reel):
    """Une reponse ENTIERE de `/api/activite` n'emet que des `SELECT`."""
    base = _base_nouvelle(reel=[ligne_reel(P_15MIN, LUNDI, 33, 5)])
    _serie(base)
    assert base.sql_emis
    for sql, _ in base.sql_emis:
        assert " ".join(sql.split()).upper().startswith("SELECT")


def test_28_aucun_aiguillage_parallele_dans_le_projet():
    """Decision 8 : l'aiguillage vit dans `watermark_batch`, et nulle part
    ailleurs.

    Le controle porte sur les CONSOMMATEURS : aucun d'eux ne doit nommer la
    table temps reel ni la colonne de couverture. S'ils le faisaient, deux
    verites pourraient diverger - le defaut meme que P9-6 et P9-13 ont
    supprime.
    """
    consommateurs = (
        RACINE / "src" / "inference" / "ordonnanceur.py",
        RACINE / "src" / "inference" / "historique_jour.py",
        RACINE / "src" / "api" / "app.py",
    )
    for chemin in consommateurs:
        source = chemin.read_text(encoding="utf-8", errors="replace")
        assert "batch_temps_reel_etat" not in source, chemin.name
        assert "derniere_borne_fin" not in source, chemin.name
