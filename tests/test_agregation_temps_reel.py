"""Chemin TEMPS REEL V1 : `executer_temps_reel` (etape 4).

Ce qui est demontre ici
-----------------------
Le CALCUL de l'agregation est deja demontre par `test_batch_agregation_p8_2.py`
et l'ecriture de l'etat par `test_batch_temps_reel_etat.py` ; ni l'un ni
l'autre n'est rejoue. Ce qui est propre a cette etape tient en six points :

1. la CONVENTION `[T - fenetre, T[`, verifiee sur les quatre instants qui la
   definissent : `debut - 1s`, `debut`, `T - 1s`, `T` ;
2. le fait que `T` reste EXCLU jusque dans `recalculer`, dont l'horizon est une
   borne haute INCLUSE — le piege que `horizon = T - EPSILON` desamorce ;
3. l'ABSENCE d'etat DANS LE CALCUL : aucun `lire_etat`, aucun
   `lire_etat_temps_reel`, aucun `lire_retardataires`, aucun `_row_id` ;
4. la PUBLICATION de la couverture, apres succes et apres succes seulement —
   y compris sur un cycle vide, qui est un succes a zero transaction ;
5. le CHEVAUCHEMENT volontaire de deux cycles, qui n'additionne rien ;
6. le DRY-RUN, qui n'ecrit ni agregat ni temoin.

Tout s'execute en memoire avec les doubles de P8-2 (`SourceMemoire`,
`EcrivainMemoire`). Aucune instance SQL Server n'est requise.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.data.agregation_temps_reel import (
    EPSILON,
    FENETRE_DEFAUT,
    CycleInvalide,
    RapportTempsReel,
    executer_temps_reel,
)
from src.data.batch_agregation import AgregateurBatch
from src.data.monitoring_memoire import EcrivainMemoire
from src.data.source_transactions import SourceMemoire

# Memes libelles representatifs que P8-2, espaces finaux d'origine compris.
P_15MIN = "versement propre "  # lgbm_15min, 96 creneaux
P_HEURE = "resiliation"  # lgbm_heure, 24 creneaux
P_JOUR = "Retour Cash Express"  # Classe 2, une ligne par jour

FLUX = "test_temps_reel"
T = pd.Timestamp("2026-05-04 10:02:00")
DEBUT = T - FENETRE_DEFAUT  # 09:32:00


def transactions(paires: list[tuple[str, str]]) -> pd.DataFrame:
    """Lot ``[(instant, libelle), ...]``, SANS `_row_id` : le chemin temps reel
    n'en a pas besoin, et ne pas en fabriquer le prouve."""
    return pd.DataFrame(
        {
            "MN_date_op": pd.to_datetime([i for i, _ in paires]),
            "Libelle_service_B3G": [libelle for _, libelle in paires],
        }
    )


def monter(paires):
    source = SourceMemoire(transactions(paires))
    assert source.porte_row_id is False
    return source, EcrivainMemoire()


def lancer(source, ecrivain, instant=T, **kwargs):
    return executer_temps_reel(
        instant,
        source=source,
        agregateur=AgregateurBatch(),
        ecrivain=ecrivain,
        flux=FLUX,
        **kwargs,
    )


def comptages(ecrivain: EcrivainMemoire) -> dict:
    """``(niveau, produit_id, date_plage, plage) -> nb_transactions`` ecrit."""
    table = ecrivain.table
    if table.empty:
        return {}
    return {
        (
            str(ligne["niveau_agregation"]),
            int(ligne["produit_id"]),
            pd.Timestamp(ligne["date_plage"]).date(),
            None
            if pd.isna(ligne["plage_horaire_id"])
            else int(ligne["plage_horaire_id"]),
        ): int(ligne["nb_transactions"])
        for _, ligne in table.iterrows()
    }


def total_15min(ecrivain: EcrivainMemoire) -> int:
    table = ecrivain.table
    if table.empty:
        return 0
    garde = table["niveau_agregation"] == "15min"
    return int(table.loc[garde, "nb_transactions"].sum())


def couverture(ecrivain: EcrivainMemoire):
    return ecrivain.lire_etat_temps_reel(FLUX).derniere_borne_fin


# ---------------------------------------------------------------------------
# 1. Fenetre normale
# ---------------------------------------------------------------------------


class TestFenetreNormale:
    def test_A01_le_cycle_agrege_et_ecrit(self):
        source, ecrivain = monter(
            [
                ("2026-05-04 09:40:00", P_15MIN),
                ("2026-05-04 09:41:00", P_15MIN),
                ("2026-05-04 10:00:00", P_HEURE),
            ]
        )
        rapport = lancer(source, ecrivain)

        assert isinstance(rapport, RapportTempsReel)
        assert rapport.transactions_lues == 3
        assert rapport.periodes_touchees > 0
        assert rapport.inserees > 0
        assert not ecrivain.table.empty

    def test_A02_la_fenetre_du_rapport_vient_de_T_seul(self):
        source, ecrivain = monter([("2026-05-04 09:40:00", P_15MIN)])
        rapport = lancer(source, ecrivain)

        assert rapport.T == T
        assert rapport.debut == DEBUT
        assert rapport.fenetre == FENETRE_DEFAUT
        assert rapport.debut == rapport.T - rapport.fenetre

    def test_A03_le_recalcul_recompte_la_periode_entiere(self):
        # Le creneau 09:30-09:45 commence AVANT la fenetre [09:32, 10:02[ :
        # la transaction de 09:31 n'est pas LUE, mais elle doit etre COMPTEE,
        # sinon le monitoring porterait un total partiel du creneau.
        source, ecrivain = monter(
            [
                ("2026-05-04 09:31:00", P_15MIN),
                ("2026-05-04 09:40:00", P_15MIN),
            ]
        )
        rapport = lancer(source, ecrivain)

        assert rapport.transactions_lues == 1
        assert rapport.transactions_agregees == 2
        assert total_15min(ecrivain) == 2

    def test_A04_une_fenetre_personnalisee_est_respectee(self):
        source, ecrivain = monter(
            [
                ("2026-05-04 09:40:00", P_15MIN),  # hors [09:57, 10:02[
                ("2026-05-04 10:00:00", P_15MIN),
            ]
        )
        rapport = lancer(source, ecrivain, fenetre=pd.Timedelta(minutes=5))

        assert rapport.debut == pd.Timestamp("2026-05-04 09:57:00")
        assert rapport.transactions_lues == 1


# ---------------------------------------------------------------------------
# 2. Fenetre vide
# ---------------------------------------------------------------------------


class TestFenetreVide:
    """Une fenetre vide est un cycle REUSSI a zero transaction, pas un echec.

    C'est ce qui permet a l'API de distinguer « couvert, aucune transaction »
    (⇒ 0) de « non couvert » (⇒ null).
    """

    def _monter_vide(self):
        # Transaction bien reelle, mais ANTERIEURE a la fenetre.
        return monter([("2026-05-04 08:00:00", P_15MIN)])

    def test_B01_aucune_ecriture_de_monitoring(self):
        source, ecrivain = self._monter_vide()
        rapport = lancer(source, ecrivain)

        assert rapport.transactions_lues == 0
        assert rapport.cycle_vide
        assert ecrivain.table.empty

    def test_B02_ecrire_n_est_meme_pas_appele(self):
        source, ecrivain = self._monter_vide()
        appels = []
        ecrivain.ecrire = lambda *a, **k: appels.append(a)  # type: ignore[method-assign]

        lancer(source, ecrivain)
        assert appels == []

    def test_B03_la_couverture_est_publiee_quand_meme(self):
        source, ecrivain = self._monter_vide()
        rapport = lancer(source, ecrivain)

        assert rapport.couverture_publiee is True
        assert couverture(ecrivain) == T

    def test_B04_le_cycle_vide_ne_compte_aucune_transaction_traitee(self):
        source, ecrivain = self._monter_vide()
        lancer(source, ecrivain)

        etat = ecrivain.lire_etat_temps_reel(FLUX)
        assert etat.transactions_traitees == 0
        assert etat.cycles_executes == 1
        assert etat.statut == "ok"


# ---------------------------------------------------------------------------
# 3 & 4. Les deux bornes
# ---------------------------------------------------------------------------


class TestBornes:
    """`[T - fenetre, T[` : basse INCLUSE, haute EXCLUE.

    Les quatre instants testes ici sont ceux qui DEFINISSENT la convention ;
    tout le reste de la fenetre n'en dit rien.
    """

    def _lues(self, instant_tx: str) -> int:
        source, ecrivain = monter([(instant_tx, P_15MIN)])
        return lancer(source, ecrivain).transactions_lues

    def test_C01_la_borne_gauche_est_incluse(self):
        assert self._lues("2026-05-04 09:32:00") == 1

    def test_C02_juste_avant_la_borne_gauche_est_exclu(self):
        assert self._lues("2026-05-04 09:31:59") == 0

    def test_C03_juste_avant_T_est_inclus(self):
        assert self._lues("2026-05-04 10:01:59") == 1

    def test_C04_T_lui_meme_est_exclu(self):
        assert self._lues("2026-05-04 10:02:00") == 0

    def test_C05_les_bornes_passees_a_la_source_traduisent_la_convention(self):
        source, ecrivain = monter([("2026-05-04 09:40:00", P_15MIN)])
        vues = []
        vraie_lecture = source.lire

        def espion(basse, haute, row_id_min=0):
            vues.append((basse, haute))
            return vraie_lecture(basse, haute, row_id_min)

        source.lire = espion  # type: ignore[method-assign]
        lancer(source, ecrivain)

        # La PREMIERE lecture est celle de la fenetre ; les suivantes sont
        # celles du recalcul, dont l'horizon est teste plus bas.
        assert vues[0] == (DEBUT - EPSILON, T - EPSILON)


# ---------------------------------------------------------------------------
# 5. Protection du recalcul
# ---------------------------------------------------------------------------


class TestHorizonDuRecalcul:
    """`horizon = T - EPSILON`, jamais `T`.

    `recalculer` relit la periode ENTIERE touchee par le lot, avec une borne
    haute INCLUSE. Avec `horizon = T`, une transaction datee exactement de `T`
    — exclue de la fenetre — serait reintroduite par cette relecture, et le
    comptage ecrit ne correspondrait a aucune fenetre.
    """

    def test_D01_une_transaction_exactement_a_T_ne_reapparait_pas(self):
        source, ecrivain = monter(
            [
                ("2026-05-04 10:00:00", P_15MIN),  # creneau 10:00-10:15, LU
                ("2026-05-04 10:02:00", P_15MIN),  # exactement T, meme creneau
            ]
        )
        rapport = lancer(source, ecrivain)

        assert rapport.transactions_lues == 1
        assert rapport.transactions_agregees == 1
        assert total_15min(ecrivain) == 1

    def test_D02_l_horizon_transmis_au_recalcul_est_T_moins_epsilon(self):
        source, ecrivain = monter([("2026-05-04 10:00:00", P_15MIN)])
        horizons = []
        agregateur = AgregateurBatch()
        vrai_recalcul = agregateur.recalculer

        def espion(src, agregat_lot, horizon=None):
            horizons.append(horizon)
            return vrai_recalcul(src, agregat_lot, horizon=horizon)

        agregateur.recalculer = espion  # type: ignore[method-assign]
        executer_temps_reel(
            T, source=source, agregateur=agregateur, ecrivain=ecrivain, flux=FLUX
        )

        assert horizons == [T - EPSILON]

    def test_D03_la_transaction_a_T_est_prise_par_le_cycle_SUIVANT(self):
        """Elle n'est pas perdue : elle appartient au cycle d'apres."""
        source, ecrivain = monter(
            [
                ("2026-05-04 10:00:00", P_15MIN),
                ("2026-05-04 10:02:00", P_15MIN),
            ]
        )
        lancer(source, ecrivain)
        assert total_15min(ecrivain) == 1

        lancer(source, ecrivain, instant=pd.Timestamp("2026-05-04 10:04:00"))
        assert total_15min(ecrivain) == 2


# ---------------------------------------------------------------------------
# 6 & 7. Chevauchement et idempotence
# ---------------------------------------------------------------------------


class TestChevauchementEtIdempotence:
    """La convergence vient de la VALEUR ABSOLUE, pas d'un decoupage exact."""

    def test_E01_deux_cycles_chevauchants_n_additionnent_pas(self):
        source, ecrivain = monter(
            [
                ("2026-05-04 09:40:00", P_15MIN),  # dans les DEUX fenetres
                ("2026-05-04 10:00:00", P_15MIN),  # dans les DEUX fenetres
            ]
        )
        lancer(source, ecrivain, instant=T)  # [09:32, 10:02[
        apres_1 = comptages(ecrivain)

        lancer(source, ecrivain, instant=pd.Timestamp("2026-05-04 10:04:00"))
        apres_2 = comptages(ecrivain)

        assert total_15min(ecrivain) == 2
        assert apres_1 == apres_2

    def test_E02_le_meme_T_rejoue_donne_le_meme_etat(self):
        source, ecrivain = monter(
            [
                ("2026-05-04 09:40:00", P_15MIN),
                ("2026-05-04 10:00:00", P_HEURE),
            ]
        )
        lancer(source, ecrivain)
        attendu = comptages(ecrivain)

        rapport = lancer(source, ecrivain)
        assert comptages(ecrivain) == attendu

    def test_E03_le_rejeu_est_INCHANGE_et_n_insere_rien(self):
        source, ecrivain = monter([("2026-05-04 09:40:00", P_15MIN)])
        premier = lancer(source, ecrivain)
        second = lancer(source, ecrivain)

        assert premier.inserees > 0
        assert second.inserees == 0
        assert second.mises_a_jour == 0
        assert second.inchangees == premier.inserees

    def test_E04_la_couverture_avance_a_chaque_cycle(self):
        source, ecrivain = monter([("2026-05-04 09:40:00", P_15MIN)])
        lancer(source, ecrivain, instant=T)
        assert couverture(ecrivain) == T

        T2 = pd.Timestamp("2026-05-04 10:04:00")
        lancer(source, ecrivain, instant=T2)
        assert couverture(ecrivain) == T2


# ---------------------------------------------------------------------------
# 8 & 9. Aucun `_row_id`, aucun watermark
# ---------------------------------------------------------------------------


class TestSansEtatNiRowId:
    def test_F01_toute_la_chaine_fonctionne_sans_row_id(self):
        source = SourceMemoire(
            transactions([("2026-05-04 09:40:00", P_15MIN)]), inclure_row_id=False
        )
        ecrivain = EcrivainMemoire()
        rapport = lancer(source, ecrivain)

        assert source.porte_row_id is False
        assert rapport.transactions_lues == 1
        assert rapport.inserees > 0
        assert "_row_id" not in rapport.__dict__

    def test_F02_lire_retardataires_n_est_jamais_appele(self):
        source, ecrivain = monter([("2026-05-04 09:40:00", P_15MIN)])
        appels = []
        source.lire_retardataires = lambda *a, **k: appels.append(a)  # type: ignore[method-assign]

        lancer(source, ecrivain)
        assert appels == []

    def test_F03_aucun_etat_n_est_LU_pour_calculer_la_fenetre(self):
        source, ecrivain = monter([("2026-05-04 09:40:00", P_15MIN)])
        lus = []
        ecrivain.lire_etat = lambda *a, **k: lus.append(("lire_etat", a))  # type: ignore[method-assign]
        ecrivain.lire_etat_temps_reel = lambda *a, **k: lus.append(  # type: ignore[method-assign]
            ("lire_etat_temps_reel", a)
        )

        lancer(source, ecrivain)
        assert lus == []

    def test_F04_l_ancien_watermark_n_est_pas_ecrit(self):
        source, ecrivain = monter([("2026-05-04 09:40:00", P_15MIN)])
        ecrits = []
        ecrivain.ecrire_etat = lambda *a, **k: ecrits.append(a)  # type: ignore[method-assign]

        lancer(source, ecrivain)
        assert ecrits == []
        # Et il reste bel et bien neutre.
        assert EcrivainMemoire().lire_etat(FLUX) == (None, 0)

    def test_F05_une_couverture_deja_en_avance_ne_decale_pas_la_fenetre(self):
        """Le temoin est une SORTIE, jamais une entree.

        On pose une couverture tres en avance : si elle etait relue pour
        calculer `debut`, la fenetre changerait. Elle ne change pas.
        """
        source, ecrivain = monter([("2026-05-04 09:40:00", P_15MIN)])
        ecrivain.ecrire_succes_temps_reel(
            FLUX, 9999, pd.Timestamp("2026-05-04 23:00:00"), 100
        )

        rapport = lancer(source, ecrivain)
        assert rapport.debut == DEBUT
        assert rapport.transactions_lues == 1
        assert couverture(ecrivain) == T  # le temoin RECULE : il suit T


# ---------------------------------------------------------------------------
# 10, 11 & 12. Couverture, erreur, dry-run
# ---------------------------------------------------------------------------


class TestPublicationDeCouverture:
    def test_G01_apres_succes_la_couverture_vaut_T(self):
        source, ecrivain = monter([("2026-05-04 09:40:00", P_15MIN)])
        rapport = lancer(source, ecrivain)

        assert rapport.couverture_publiee is True
        assert couverture(ecrivain) == T

    def test_G02_la_couverture_est_ecrite_APRES_le_merge(self):
        """L'ordre inverse laisserait, en cas de panne, un temoin affirmant
        « couvert » devant des donnees absentes."""
        source, ecrivain = monter([("2026-05-04 09:40:00", P_15MIN)])
        ordre = []
        vrai_ecrire = ecrivain.ecrire
        vrai_temoin = ecrivain.ecrire_succes_temps_reel

        def ecrire(agregat, maintenant=None):
            ordre.append("merge")
            return vrai_ecrire(agregat, maintenant)

        def temoin(*a, **k):
            ordre.append("couverture")
            return vrai_temoin(*a, **k)

        ecrivain.ecrire = ecrire  # type: ignore[method-assign]
        ecrivain.ecrire_succes_temps_reel = temoin  # type: ignore[method-assign]
        lancer(source, ecrivain)

        assert ordre == ["merge", "couverture"]


class TestErreur:
    def test_H01_un_merge_en_echec_ne_publie_aucune_couverture(self):
        source, ecrivain = monter([("2026-05-04 09:40:00", P_15MIN)])

        def merge_casse(agregat, maintenant=None):
            raise RuntimeError("ODBC : connexion perdue")

        ecrivain.ecrire = merge_casse  # type: ignore[method-assign]

        with pytest.raises(RuntimeError, match="connexion perdue"):
            lancer(source, ecrivain)

        assert couverture(ecrivain) is None

    def test_H02_l_exception_remonte_telle_quelle(self):
        """Elle n'est ni avalee, ni convertie en rapport « reussi »."""
        source, ecrivain = monter([("2026-05-04 09:40:00", P_15MIN)])

        def lecture_cassee(*a, **k):
            raise RuntimeError("source injoignable")

        source.lire = lecture_cassee  # type: ignore[method-assign]

        with pytest.raises(RuntimeError, match="source injoignable"):
            lancer(source, ecrivain)
        assert couverture(ecrivain) is None

    def test_H03_une_couverture_deja_acquise_n_est_pas_reculee_par_un_echec(self):
        source, ecrivain = monter([("2026-05-04 09:40:00", P_15MIN)])
        lancer(source, ecrivain)
        assert couverture(ecrivain) == T

        ecrivain.ecrire = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("panne"))  # type: ignore[method-assign]
        # T2 est choisi pour que la transaction reste DANS la fenetre : un
        # cycle vide n'appellerait pas `ecrire`, et ne testerait donc rien.
        with pytest.raises(RuntimeError):
            lancer(source, ecrivain, instant=pd.Timestamp("2026-05-04 10:05:00"))

        assert couverture(ecrivain) == T

    @pytest.mark.parametrize(
        "instant, largeur",
        [
            (pd.NaT, FENETRE_DEFAUT),
            (T, pd.Timedelta(0)),
            (T, pd.Timedelta(minutes=-5)),
        ],
    )
    def test_H04_les_arguments_invalides_sont_refuses_AVANT_toute_lecture(
        self, instant, largeur
    ):
        source, ecrivain = monter([("2026-05-04 09:40:00", P_15MIN)])
        source.lire = lambda *a, **k: pytest.fail("lecture emise malgre un refus")  # type: ignore[method-assign]

        with pytest.raises(CycleInvalide):
            executer_temps_reel(
                instant,
                source=source,
                agregateur=AgregateurBatch(),
                ecrivain=ecrivain,
                fenetre=largeur,
                flux=FLUX,
            )
        assert couverture(ecrivain) is None


class TestDryRun:
    def test_I01_aucune_ecriture_de_monitoring(self):
        source, ecrivain = monter([("2026-05-04 09:40:00", P_15MIN)])
        rapport = executer_temps_reel(
            T, source=source, agregateur=AgregateurBatch(), ecrivain=None
        )

        assert rapport.dry_run is True
        assert rapport.transactions_lues == 1
        assert rapport.periodes_touchees > 0  # le calcul a bien eu lieu
        assert ecrivain.table.empty

    def test_I02_aucune_publication_de_couverture(self):
        source, ecrivain = monter([("2026-05-04 09:40:00", P_15MIN)])
        rapport = executer_temps_reel(
            T, source=source, agregateur=AgregateurBatch(), ecrivain=None
        )

        assert rapport.couverture_publiee is False
        assert couverture(ecrivain) is None

    def test_I03_le_dry_run_d_une_fenetre_vide_ne_publie_rien_non_plus(self):
        source, ecrivain = monter([("2026-05-04 08:00:00", P_15MIN)])
        rapport = executer_temps_reel(
            T, source=source, agregateur=AgregateurBatch(), ecrivain=None
        )

        assert rapport.cycle_vide
        assert rapport.couverture_publiee is False
        assert couverture(ecrivain) is None


# ---------------------------------------------------------------------------
# 13. Passage de minuit
# ---------------------------------------------------------------------------


class TestPassageDeMinuit:
    """Une fenetre de 30 minutes a cheval sur minuit touche DEUX dates.

    Les periodes des deux journees doivent etre recalculees, chacune sur sa
    propre date_plage. La maille JOUR est le cas le plus exposé : une journee
    entiere y tient en une ligne, et le recalcul est borne par l'horizon.
    """

    T_MINUIT = pd.Timestamp("2026-08-02 00:02:00")  # fenetre [2026-08-01 23:32, ...[

    def test_J01_les_deux_dates_sont_ecrites_a_la_maille_15min(self):
        source, ecrivain = monter(
            [
                ("2026-08-01 23:40:00", P_15MIN),
                ("2026-08-02 00:01:00", P_15MIN),
            ]
        )
        lancer(source, ecrivain, instant=self.T_MINUIT)

        dates = {
            cle[2] for cle in comptages(ecrivain) if cle[0] == "15min"
        }
        assert dates == {
            pd.Timestamp("2026-08-01").date(),
            pd.Timestamp("2026-08-02").date(),
        }

    def test_J02_la_maille_jour_ne_melange_pas_les_deux_journees(self):
        source, ecrivain = monter(
            [
                ("2026-08-01 10:00:00", P_JOUR),  # hors fenetre, meme journee
                ("2026-08-01 23:40:00", P_JOUR),  # dans la fenetre
                ("2026-08-02 00:01:00", P_JOUR),  # dans la fenetre, J+1
            ]
        )
        lancer(source, ecrivain, instant=self.T_MINUIT)

        jour = {
            cle[2]: valeur
            for cle, valeur in comptages(ecrivain).items()
            if cle[0] == "jour"
        }
        # Le 1er est recalcule EN ENTIER (les 2 transactions de la journee),
        # le 2 ne porte que celle qui precede l'horizon.
        assert jour == {
            pd.Timestamp("2026-08-01").date(): 2,
            pd.Timestamp("2026-08-02").date(): 1,
        }

    def test_J03_l_horizon_reste_actif_de_l_autre_cote_de_minuit(self):
        source, ecrivain = monter(
            [
                ("2026-08-01 23:40:00", P_JOUR),
                ("2026-08-02 00:01:00", P_JOUR),
                ("2026-08-02 00:30:00", P_JOUR),  # APRES T : ne doit rien peser
            ]
        )
        lancer(source, ecrivain, instant=self.T_MINUIT)

        jour = {
            cle[2]: valeur
            for cle, valeur in comptages(ecrivain).items()
            if cle[0] == "jour"
        }
        assert jour[pd.Timestamp("2026-08-02").date()] == 1
