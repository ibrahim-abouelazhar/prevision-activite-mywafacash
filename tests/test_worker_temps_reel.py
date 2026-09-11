"""Worker d'agregation TEMPS REEL V1 (etape 6).

Ce que cette suite verrouille
-----------------------------
1. Le worker est MINCE : il n'appelle rien d'autre que `executer_temps_reel`,
   et n'importe ni `Batch`, ni `SourceSql`, ni `AgregateurBatch`.
2. L'ecrivain et le flux sont OBLIGATOIRES. Les deux defauts qui rendraient un
   worker silencieusement inutile — dry-run implicite, flux `demo_p8_6a` — sont
   structurellement inatteignables.
3. La cadence est une GRILLE : la duree d'un cycle ne la fait pas deriver, et
   un cycle trop long fait SAUTER les echeances manquees plutot que les
   rejouer.
4. Un cycle en echec ne tue pas le worker, trace son echec, et n'avance JAMAIS
   la couverture. L'echec de la trace elle-meme ne le tue pas non plus.
5. `KeyboardInterrupt` traverse le worker : Ctrl+C arrete le processus.
6. Le verrou `sp_getapplock` est pris sur UNE SEULE session pour toute la duree
   du cycle, et libere dans un `finally` meme si le cycle leve.
7. `derniere_borne_fin` ne recule jamais, et la garde est evaluee DANS le
   `MERGE` — donc atomiquement, sans `SELECT` de comparaison prealable.

Aucun test n'attend reellement : l'horloge, l'attente et l'executeur sont
injectes. Aucun test n'ouvre de connexion SQL, sauf ceux marques `sql_reel`,
qui emettent `SET PARSEONLY ON` — analyse sans execution — et sont ignores si
la base est injoignable. C'est la convention deja posee par
`tests/test_batch_temps_reel_etat.py`, et la lecon de P8-5 : une base double ne
prouve rien sur la validite du T-SQL.
"""

from __future__ import annotations

import logging
import pathlib
import sys
from contextlib import contextmanager

import pandas as pd
import pytest

RACINE = pathlib.Path(__file__).resolve().parents[1]
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))

from src.data.batch_agregation import (  # noqa: E402
    PREFIXE_VERROU_TEMPS_REEL,
    EcrivainMonitoring,
)
from src.data.worker_temps_reel import (  # noqa: E402
    FLUX_DEMO,
    INTERVALLE_DEFAUT,
    VARIABLE_ARCHITECTURE,
    VARIABLE_FLUX,
    ConfigurationInvalide,
    WorkerTempsReel,
    horloge_locale,
    verifier_environnement,
)

FLUX = "production"
T0 = pd.Timestamp("2026-05-04 10:00:00")

MODULE_WORKER = RACINE / "src" / "data" / "worker_temps_reel.py"


# ---------------------------------------------------------------------------
# Doubles : ils ENREGISTRENT, ils n'interpretent pas.
# ---------------------------------------------------------------------------


class Horloge:
    """Horloge fictive. N'avance que sur ordre explicite."""

    def __init__(self, depart: pd.Timestamp = T0) -> None:
        self.maintenant = pd.Timestamp(depart)
        self.lectures = 0

    def __call__(self) -> pd.Timestamp:
        self.lectures += 1
        return self.maintenant

    def avancer(self, secondes: float) -> None:
        self.maintenant = self.maintenant + pd.Timedelta(seconds=secondes)


class Attente:
    """Attente fictive : enregistre les delais DEMANDES et avance l'horloge.

    Les assertions de cadence portent donc sur ce que le worker a demande, et
    jamais sur du temps reellement ecoule : la suite s'execute en millisecondes.
    """

    def __init__(self, horloge: Horloge, a_l_appel=None) -> None:
        self.horloge = horloge
        self.delais: list[float] = []
        self._a_l_appel = a_l_appel

    def __call__(self, delai: float) -> bool:
        self.delais.append(delai)
        self.horloge.avancer(delai)
        if self._a_l_appel is not None:
            self._a_l_appel(len(self.delais))
        return False


class Executeur:
    """Double d'`executer_temps_reel`. Memorise les appels, peut lever."""

    def __init__(self, horloge: Horloge, duree: float = 0.0, erreurs=None) -> None:
        self.horloge = horloge
        self.duree = duree
        self.erreurs = dict(erreurs or {})  # numero d'appel (1-based) -> exception
        self.appels: list[dict] = []
        self.couverture_publiee = True

    def __call__(self, T, ecrivain=None, flux=None, fenetre=None):
        self.appels.append(
            {"T": T, "ecrivain": ecrivain, "flux": flux, "fenetre": fenetre}
        )
        self.horloge.avancer(self.duree)
        erreur = self.erreurs.get(len(self.appels))
        if erreur is not None:
            raise erreur
        return _Rapport(T, self.couverture_publiee)

    @property
    def instants(self) -> list[pd.Timestamp]:
        return [appel["T"] for appel in self.appels]


class _Rapport:
    def __init__(self, T, couverture_publiee: bool) -> None:
        self.T = T
        self.couverture_publiee = couverture_publiee


class EcrivainDouble:
    """Ecrivain minimal : verrou configurable, echecs enregistres."""

    def __init__(self, verrou_obtenu: bool = True, echec_de_trace=None) -> None:
        self.verrou_obtenu = verrou_obtenu
        self.echec_de_trace = echec_de_trace
        self.verrous: list[str] = []
        self.liberations: list[str] = []
        self.echecs: list[tuple[str, str]] = []
        self.succes: list[tuple] = []

    @contextmanager
    def verrou_temps_reel(self, flux, timeout_ms: int = 0):
        self.verrous.append(flux)
        try:
            yield self.verrou_obtenu
        finally:
            # Enregistre la liberation MEME si le bloc a leve : c'est
            # exactement ce que le `finally` du vrai verrou garantit.
            self.liberations.append(flux)

    def ecrire_echec_temps_reel(self, flux, message) -> None:
        if self.echec_de_trace is not None:
            raise self.echec_de_trace
        self.echecs.append((flux, message))

    def ecrire_succes_temps_reel(self, flux, row_id, borne_fin, tx=0) -> None:
        self.succes.append((flux, row_id, borne_fin, tx))


def worker(horloge=None, executeur=None, attente=None, ecrivain=None, **kwargs):
    """Worker cable sur des doubles, avec des defauts de test coherents."""
    horloge = horloge if horloge is not None else Horloge()
    executeur = executeur if executeur is not None else Executeur(horloge)
    attente = attente if attente is not None else Attente(horloge)
    ecrivain = ecrivain if ecrivain is not None else EcrivainDouble()
    kwargs.setdefault("flux", FLUX)
    kwargs.setdefault("max_cycles", 3)
    return WorkerTempsReel(
        horloge=horloge,
        executeur=executeur,
        attente=attente,
        ecrivain=ecrivain,
        **kwargs,
    )


# ---------------------------------------------------------------------------
# A. Configuration
# ---------------------------------------------------------------------------


class TestAConfiguration:
    def test_A01_flux_absent_est_refuse(self):
        """`flux` n'a pas de defaut : l'omettre est une erreur d'APPEL."""
        with pytest.raises(TypeError):
            WorkerTempsReel()  # noqa: PLE1120 - c'est l'objet du test

    @pytest.mark.parametrize("vide", ["", "   ", None])
    def test_A02_flux_vide_est_refuse(self, vide):
        with pytest.raises(ConfigurationInvalide) as capture:
            worker(flux=vide)
        assert "flux" in str(capture.value).lower()

    def test_A03_flux_de_demo_refuse_par_defaut(self):
        """Le defaut de `flux_batch()` recu ici est presque toujours un oubli."""
        with pytest.raises(ConfigurationInvalide) as capture:
            worker(flux=FLUX_DEMO)
        assert FLUX_DEMO in str(capture.value)
        assert "autoriser-flux-demo" in str(capture.value)

    def test_A04_flux_de_demo_accepte_avec_option(self):
        w = worker(flux=FLUX_DEMO, autoriser_flux_demo=True)
        assert w.flux == FLUX_DEMO

    @pytest.mark.parametrize("mauvais", [0, -1, -120.0, "abc", None])
    def test_A05_intervalle_invalide_est_refuse(self, mauvais):
        with pytest.raises(ConfigurationInvalide):
            worker(intervalle=mauvais)

    @pytest.mark.parametrize(
        "mauvaise",
        [pd.Timedelta(0), pd.Timedelta(minutes=-5), pd.NaT, "pas une duree"],
    )
    def test_A06_fenetre_invalide_est_refusee(self, mauvaise):
        with pytest.raises(ConfigurationInvalide):
            worker(fenetre=mauvaise)

    def test_A07_la_configuration_est_validee_AVANT_le_premier_cycle(self):
        """Une configuration fautive ne doit pas laisser passer un seul cycle."""
        horloge = Horloge()
        executeur = Executeur(horloge)
        with pytest.raises(ConfigurationInvalide):
            worker(horloge=horloge, executeur=executeur, intervalle=0)
        assert executeur.appels == []

    def test_A08_max_cycles_negatif_est_refuse(self):
        with pytest.raises(ConfigurationInvalide):
            worker(max_cycles=-1)

    def test_A09_les_defauts_de_production_sont_ceux_annonces(self):
        w = worker()
        assert INTERVALLE_DEFAUT == 120.0
        assert w.dry_run is False, "le defaut doit etre la PRODUCTION"


# ---------------------------------------------------------------------------
# B. Execution
# ---------------------------------------------------------------------------


class TestBExecution:
    def test_B01_le_worker_appelle_executer_temps_reel(self):
        horloge = Horloge()
        executeur = Executeur(horloge)
        w = worker(horloge=horloge, executeur=executeur, max_cycles=2)
        assert w.executer() == 0
        assert len(executeur.appels) == 2

    def test_B02_l_ecrivain_est_toujours_transmis_hors_dry_run(self):
        """LE piege : `executer_temps_reel(T)` sans ecrivain est un dry-run MUET."""
        horloge = Horloge()
        executeur = Executeur(horloge)
        ecrivain = EcrivainDouble()
        w = worker(
            horloge=horloge, executeur=executeur, ecrivain=ecrivain, max_cycles=1
        )
        w.executer()
        assert executeur.appels[0]["ecrivain"] is ecrivain

    def test_B03_un_ecrivain_reel_est_construit_par_defaut(self):
        """Sans injection et hors dry-run, l'ecrivain n'est JAMAIS None."""
        w = WorkerTempsReel(flux=FLUX)
        assert isinstance(w.ecrivain, EcrivainMonitoring)

    def test_B04_le_dry_run_doit_etre_demande_explicitement(self):
        w = WorkerTempsReel(flux=FLUX, dry_run=True)
        assert w.ecrivain is None
        assert WorkerTempsReel(flux=FLUX).ecrivain is not None

    def test_B05_le_flux_est_transmis_explicitement(self):
        """Il ne doit jamais etre laisse a `_flux_defaut()`, donc a demo_p8_6a."""
        horloge = Horloge()
        executeur = Executeur(horloge)
        worker(horloge=horloge, executeur=executeur, max_cycles=1).executer()
        assert executeur.appels[0]["flux"] == FLUX

    def test_B06_la_fenetre_est_transmise(self):
        horloge = Horloge()
        executeur = Executeur(horloge)
        fenetre = pd.Timedelta(minutes=45)
        w = worker(
            horloge=horloge, executeur=executeur, fenetre=fenetre, max_cycles=1
        )
        w.executer()
        assert executeur.appels[0]["fenetre"] == fenetre

    def test_B07_T_vient_de_l_horloge_injectee(self):
        horloge = Horloge(pd.Timestamp("2026-07-28 06:30:00"))
        executeur = Executeur(horloge)
        worker(horloge=horloge, executeur=executeur, max_cycles=1).executer()
        assert executeur.appels[0]["T"] == pd.Timestamp("2026-07-28 06:30:00")

    def test_B08_le_dry_run_ne_prend_aucun_verrou(self):
        """Rien a proteger : un dry-run ne doit pas bloquer la production."""
        horloge = Horloge()
        executeur = Executeur(horloge)
        ecrivain = EcrivainDouble()
        w = WorkerTempsReel(
            flux=FLUX,
            dry_run=True,
            max_cycles=1,
            horloge=horloge,
            executeur=executeur,
            attente=Attente(horloge),
            ecrivain=ecrivain,
        )
        w.executer()
        assert ecrivain.verrous == []
        assert executeur.appels[0]["ecrivain"] is None

    def test_B09_couverture_non_publiee_hors_dry_run_est_une_ERREUR(self, caplog):
        horloge = Horloge()
        executeur = Executeur(horloge)
        executeur.couverture_publiee = False
        w = worker(horloge=horloge, executeur=executeur, max_cycles=1)
        with caplog.at_level(logging.ERROR, logger="worker_temps_reel"):
            w.executer()
        assert any(
            enregistrement.levelno == logging.ERROR for enregistrement in caplog.records
        )
        assert w.cycles_reussis == 1, "le cycle reste compte comme rendu sans exception"


# ---------------------------------------------------------------------------
# C. Cadence
# ---------------------------------------------------------------------------


class TestCCadence:
    def test_C01_la_grille_est_fixe_a_deux_minutes(self):
        horloge = Horloge()
        executeur = Executeur(horloge)
        worker(horloge=horloge, executeur=executeur, max_cycles=4).executer()
        assert executeur.instants == [
            T0,
            T0 + pd.Timedelta(minutes=2),
            T0 + pd.Timedelta(minutes=4),
            T0 + pd.Timedelta(minutes=6),
        ]

    def test_C02_l_intervalle_est_configurable(self):
        horloge = Horloge()
        executeur = Executeur(horloge)
        w = worker(
            horloge=horloge, executeur=executeur, intervalle=30, max_cycles=3
        )
        w.executer()
        ecarts = [
            (b - a).total_seconds()
            for a, b in zip(executeur.instants, executeur.instants[1:])
        ]
        assert ecarts == [30.0, 30.0]

    def test_C03_aucune_derive_due_a_la_duree_du_cycle(self):
        """Un cycle de 45 s ne doit pas decaler la grille de 45 s.

        C'est tout l'ecart entre `sleep(120)` et une grille : sur 4 cycles, la
        forme naive aurait accumule 135 s de retard.
        """
        horloge = Horloge()
        executeur = Executeur(horloge, duree=45)
        attente = Attente(horloge)
        w = worker(
            horloge=horloge, executeur=executeur, attente=attente, max_cycles=4
        )
        w.executer()
        assert executeur.instants == [
            T0,
            T0 + pd.Timedelta(minutes=2),
            T0 + pd.Timedelta(minutes=4),
            T0 + pd.Timedelta(minutes=6),
        ]
        assert attente.delais == [75.0, 75.0, 75.0]
        assert w.ticks_sautes == 0

    def test_C04_un_cycle_trop_long_fait_SAUTER_l_echeance_manquee(self):
        """Cycle a 10:00 fini a 10:02:30 : le suivant est a 10:04, pas a 10:02."""
        horloge = Horloge()
        executeur = Executeur(horloge, duree=150)
        attente = Attente(horloge)
        w = worker(
            horloge=horloge, executeur=executeur, attente=attente, max_cycles=2
        )
        w.executer()
        assert executeur.instants == [T0, T0 + pd.Timedelta(minutes=4)]
        assert attente.delais == [90.0]
        assert w.ticks_sautes == 1

    def test_C05_les_echeances_manquees_ne_sont_jamais_rejouees(self):
        """Un cycle de 7 minutes saute 3 echeances et n'en rattrape AUCUNE."""
        horloge = Horloge()
        executeur = Executeur(horloge, duree=420)
        w = worker(horloge=horloge, executeur=executeur, max_cycles=2)
        w.executer()
        assert len(executeur.appels) == 2, "aucun cycle de rattrapage"
        assert w.ticks_sautes == 3
        assert executeur.instants[1] == T0 + pd.Timedelta(minutes=8)

    def test_C06_les_echeances_sautees_sont_journalisees_en_WARNING(self, caplog):
        horloge = Horloge()
        executeur = Executeur(horloge, duree=150)
        w = worker(horloge=horloge, executeur=executeur, max_cycles=2)
        with caplog.at_level(logging.WARNING, logger="worker_temps_reel"):
            w.executer()
        avertissements = [
            enregistrement.getMessage()
            for enregistrement in caplog.records
            if enregistrement.levelno == logging.WARNING
        ]
        assert any("saute" in message.lower() for message in avertissements)

    def test_C07_aucune_attente_negative_n_est_demandee(self):
        horloge = Horloge()
        executeur = Executeur(horloge, duree=150)
        attente = Attente(horloge)
        w = worker(
            horloge=horloge, executeur=executeur, attente=attente, max_cycles=3
        )
        w.executer()
        assert all(delai >= 0 for delai in attente.delais)


# ---------------------------------------------------------------------------
# D. Erreurs
# ---------------------------------------------------------------------------


class TestDErreurs:
    def test_D01_une_exception_de_cycle_ne_tue_pas_le_worker(self):
        horloge = Horloge()
        executeur = Executeur(horloge, erreurs={2: RuntimeError("SQL indisponible")})
        w = worker(horloge=horloge, executeur=executeur, max_cycles=3)
        assert w.executer() == 0
        assert w.cycles_executes == 3
        assert w.cycles_echoues == 1
        assert w.cycles_reussis == 2

    def test_D02_l_echec_est_trace_en_base(self):
        horloge = Horloge()
        executeur = Executeur(horloge, erreurs={1: RuntimeError("boum")})
        ecrivain = EcrivainDouble()
        w = worker(
            horloge=horloge, executeur=executeur, ecrivain=ecrivain, max_cycles=1
        )
        w.executer()
        assert len(ecrivain.echecs) == 1
        flux, message = ecrivain.echecs[0]
        assert flux == FLUX
        assert "RuntimeError" in message and "boum" in message

    def test_D03_le_message_d_echec_tient_dans_la_colonne(self):
        """`message` est un varchar(500) : un texte plus long serait rejete."""
        horloge = Horloge()
        executeur = Executeur(horloge, erreurs={1: RuntimeError("x" * 2000)})
        ecrivain = EcrivainDouble()
        w = worker(
            horloge=horloge, executeur=executeur, ecrivain=ecrivain, max_cycles=1
        )
        w.executer()
        assert len(ecrivain.echecs[0][1]) <= 500

    def test_D04_un_cycle_en_echec_n_ecrit_AUCUNE_couverture(self):
        """L'invariant central : jamais « traite » devant des donnees absentes."""
        horloge = Horloge()
        executeur = Executeur(horloge, erreurs={1: RuntimeError("boum")})
        ecrivain = EcrivainDouble()
        w = worker(
            horloge=horloge, executeur=executeur, ecrivain=ecrivain, max_cycles=1
        )
        w.executer()
        assert ecrivain.succes == []

    def test_D05_l_echec_de_la_TRACE_ne_tue_pas_le_worker(self, caplog):
        """Si SQL est tombe, `ecrire_echec_temps_reel` echoue aussi. C'est le
        cas NOMINAL, pas un cas exceptionnel."""
        horloge = Horloge()
        executeur = Executeur(
            horloge, erreurs={1: RuntimeError("SQL down"), 2: RuntimeError("SQL down")}
        )
        ecrivain = EcrivainDouble(echec_de_trace=OSError("connexion refusee"))
        w = worker(
            horloge=horloge, executeur=executeur, ecrivain=ecrivain, max_cycles=2
        )
        with caplog.at_level(logging.ERROR, logger="worker_temps_reel"):
            assert w.executer() == 0
        assert w.cycles_echoues == 2
        assert any(
            "ECRITURE de l'echec" in enregistrement.getMessage()
            for enregistrement in caplog.records
        )

    def test_D06_le_worker_reprend_au_cycle_suivant(self):
        horloge = Horloge()
        executeur = Executeur(horloge, erreurs={1: RuntimeError("transitoire")})
        w = worker(horloge=horloge, executeur=executeur, max_cycles=2)
        w.executer()
        assert w.cycles_reussis == 1
        assert executeur.instants == [T0, T0 + pd.Timedelta(minutes=2)]

    def test_D07_l_erreur_est_journalisee_avec_son_traceback(self, caplog):
        horloge = Horloge()
        executeur = Executeur(horloge, erreurs={1: RuntimeError("boum")})
        w = worker(horloge=horloge, executeur=executeur, max_cycles=1)
        with caplog.at_level(logging.ERROR, logger="worker_temps_reel"):
            w.executer()
        erreurs = [
            enregistrement
            for enregistrement in caplog.records
            if enregistrement.levelno == logging.ERROR
        ]
        assert erreurs and any(e.exc_info is not None for e in erreurs)

    def test_D08_KeyboardInterrupt_n_est_PAS_avale(self):
        """`except Exception`, jamais `except BaseException` : Ctrl+C doit sortir."""
        horloge = Horloge()
        executeur = Executeur(horloge, erreurs={1: KeyboardInterrupt()})
        w = worker(horloge=horloge, executeur=executeur, max_cycles=3)
        with pytest.raises(KeyboardInterrupt):
            w.executer()

    def test_D09_SystemExit_n_est_PAS_avale(self):
        horloge = Horloge()
        executeur = Executeur(horloge, erreurs={1: SystemExit(3)})
        w = worker(horloge=horloge, executeur=executeur, max_cycles=3)
        with pytest.raises(SystemExit):
            w.executer()


# ---------------------------------------------------------------------------
# E. Arret
# ---------------------------------------------------------------------------


class TestEArret:
    def test_E01_max_cycles_arrete_apres_exactement_N_cycles(self):
        horloge = Horloge()
        executeur = Executeur(horloge)
        w = worker(horloge=horloge, executeur=executeur, max_cycles=3)
        w.executer()
        assert len(executeur.appels) == 3
        assert w.cycles_executes == 3

    def test_E02_max_cycles_n_attend_pas_apres_le_dernier_cycle(self):
        """Sinon `--max-cycles 1` bloquerait deux minutes pour rien."""
        horloge = Horloge()
        attente = Attente(horloge)
        w = worker(horloge=horloge, attente=attente, max_cycles=1)
        w.executer()
        assert attente.delais == []

    def test_E03_max_cycles_zero_n_execute_aucun_cycle(self):
        horloge = Horloge()
        executeur = Executeur(horloge)
        w = worker(horloge=horloge, executeur=executeur, max_cycles=0)
        assert w.executer() == 0
        assert executeur.appels == []

    def test_E04_demander_arret_sort_de_la_boucle(self):
        horloge = Horloge()
        executeur = Executeur(horloge)
        w = worker(horloge=horloge, executeur=executeur, max_cycles=None)
        # L'arret est demande PENDANT la deuxieme attente : la boucle serait
        # sinon infinie, faute de `max_cycles`.
        attente = Attente(
            horloge, a_l_appel=lambda n: w.demander_arret() if n >= 2 else None
        )
        w._attente = attente
        assert w.executer() == 0
        assert len(executeur.appels) == 2

    def test_E05_le_cycle_en_cours_n_est_pas_interrompu(self):
        """L'arret est verifie ENTRE les cycles, jamais au milieu de l'un d'eux."""
        horloge = Horloge()
        w = worker(horloge=horloge, max_cycles=None)
        executeur = Executeur(horloge)
        appels = []

        def executeur_qui_demande_l_arret(T, **kwargs):
            w.demander_arret()
            resultat = executeur(T, **kwargs)
            appels.append("cycle termine apres la demande d'arret")
            return resultat

        w._executeur = executeur_qui_demande_l_arret
        w.executer()
        assert appels == ["cycle termine apres la demande d'arret"]
        assert w.cycles_reussis == 1

    def test_E06_le_code_de_retour_est_zero(self):
        """Une panne SQL est une condition normale, pas un motif de terminaison."""
        horloge = Horloge()
        executeur = Executeur(horloge, erreurs={1: RuntimeError("boum")})
        assert worker(horloge=horloge, executeur=executeur, max_cycles=1).executer() == 0

    def test_E07_l_arret_est_journalise_avec_ses_compteurs(self, caplog):
        horloge = Horloge()
        executeur = Executeur(horloge, erreurs={2: RuntimeError("boum")})
        w = worker(horloge=horloge, executeur=executeur, max_cycles=3)
        with caplog.at_level(logging.INFO, logger="worker_temps_reel"):
            w.executer()
        messages = [e.getMessage() for e in caplog.records]
        assert any("worker demarre" in m for m in messages)
        assert any("worker arrete" in m for m in messages)


# ---------------------------------------------------------------------------
# F. Concurrence
# ---------------------------------------------------------------------------


class TestFConcurrence:
    def test_F01_le_verrou_est_pris_avant_chaque_cycle(self):
        horloge = Horloge()
        executeur = Executeur(horloge)
        ecrivain = EcrivainDouble(verrou_obtenu=True)
        w = worker(
            horloge=horloge, executeur=executeur, ecrivain=ecrivain, max_cycles=2
        )
        w.executer()
        assert ecrivain.verrous == [FLUX, FLUX]
        assert len(executeur.appels) == 2

    def test_F02_verrou_refuse_SAUTE_le_cycle(self):
        horloge = Horloge()
        executeur = Executeur(horloge)
        ecrivain = EcrivainDouble(verrou_obtenu=False)
        w = worker(
            horloge=horloge, executeur=executeur, ecrivain=ecrivain, max_cycles=None
        )
        attente = Attente(
            horloge, a_l_appel=lambda n: w.demander_arret() if n >= 3 else None
        )
        w._attente = attente
        w.executer()
        assert executeur.appels == [], "aucun cycle ne doit s'executer sans verrou"
        assert w.cycles_sautes == 3

    def test_F03_verrou_refuse_n_est_PAS_une_erreur(self):
        """Un second worker rendrait sinon le flux perpetuellement en alarme."""
        horloge = Horloge()
        ecrivain = EcrivainDouble(verrou_obtenu=False)
        w = worker(horloge=horloge, ecrivain=ecrivain, max_cycles=None)
        w._attente = Attente(
            horloge, a_l_appel=lambda n: w.demander_arret() if n >= 2 else None
        )
        w.executer()
        assert ecrivain.echecs == [], "aucune trace d'echec"
        assert ecrivain.succes == [], "aucune couverture"
        assert w.cycles_echoues == 0

    def test_F04_verrou_refuse_est_journalise_en_INFO(self, caplog, monkeypatch):
        # Environnement rendu COHERENT : sans cela, l'avertissement legitime du
        # demarrage ferait passer pour une alarme un tour parfaitement normal.
        monkeypatch.setenv(VARIABLE_FLUX, FLUX)
        monkeypatch.setenv(VARIABLE_ARCHITECTURE, "temps_reel")
        horloge = Horloge()
        ecrivain = EcrivainDouble(verrou_obtenu=False)
        w = worker(horloge=horloge, ecrivain=ecrivain, max_cycles=None)
        w._attente = Attente(
            horloge, a_l_appel=lambda n: w.demander_arret() if n >= 1 else None
        )
        with caplog.at_level(logging.INFO, logger="worker_temps_reel"):
            w.executer()
        infos = [
            e.getMessage() for e in caplog.records if e.levelno == logging.INFO
        ]
        assert any("verrou" in m.lower() for m in infos)
        assert not [e for e in caplog.records if e.levelno >= logging.WARNING]

    def test_F05_verrou_refuse_ne_compte_pas_comme_cycle_execute(self):
        """Convention de `--max-cycles` : il borne les cycles EXECUTES.

        Un tour saute faute de verrou n'a rien traite ; le compter ferait
        terminer `--max-cycles 3` sans avoir agrege une seule fois.
        """
        horloge = Horloge()
        ecrivain = EcrivainDouble(verrou_obtenu=False)
        w = worker(horloge=horloge, ecrivain=ecrivain, max_cycles=None)
        w._attente = Attente(
            horloge, a_l_appel=lambda n: w.demander_arret() if n >= 4 else None
        )
        w.executer()
        assert w.cycles_executes == 0
        assert w.cycles_sautes == 4

    def test_F06_le_verrou_est_libere_meme_si_le_cycle_leve(self):
        horloge = Horloge()
        executeur = Executeur(horloge, erreurs={1: RuntimeError("boum")})
        ecrivain = EcrivainDouble()
        w = worker(
            horloge=horloge, executeur=executeur, ecrivain=ecrivain, max_cycles=1
        )
        w.executer()
        assert ecrivain.liberations == [FLUX]

    def test_F07_le_verrou_est_libere_meme_sur_KeyboardInterrupt(self):
        horloge = Horloge()
        executeur = Executeur(horloge, erreurs={1: KeyboardInterrupt()})
        ecrivain = EcrivainDouble()
        w = worker(
            horloge=horloge, executeur=executeur, ecrivain=ecrivain, max_cycles=1
        )
        with pytest.raises(KeyboardInterrupt):
            w.executer()
        assert ecrivain.liberations == [FLUX]

    # -- le vrai verrou, cote EcrivainMonitoring ---------------------------

    def test_F08_le_verrou_reel_tient_sur_UNE_SEULE_session(self):
        """Point critique : `@LockOwner = 'Session'` exige la MEME connexion.

        Une implementation `acquerir()` / `liberer()` batie sur le `with
        self._connexion()` des autres methodes ouvrirait une connexion A pour
        prendre le verrou, la refermerait aussitot — le liberant — puis
        tenterait de le relacher depuis une connexion B qui ne le detient pas.
        Le worker se croirait protege sans l'etre.
        """
        journal = []
        connexions = []

        class _Curseur:
            def __init__(self, identifiant):
                self.identifiant = identifiant

            def execute(self, sql, params=()):
                journal.append((self.identifiant, sql, params))
                return self

            def fetchone(self):
                return (0,)  # sp_getapplock : 0 = accorde

        class _Conn:
            def __init__(self, identifiant):
                self.identifiant = identifiant
                self.ouverte = True

            def cursor(self):
                return _Curseur(self.identifiant)

            def commit(self):
                journal.append((self.identifiant, "COMMIT", ()))

        @contextmanager
        def fabrique(*args, **kwargs):
            conn = _Conn(len(connexions))
            connexions.append(conn)
            try:
                yield conn
            finally:
                conn.ouverte = False
                journal.append((conn.identifiant, "CLOSE", ()))

        ecrivain = EcrivainMonitoring(fabrique)
        with ecrivain.verrou_temps_reel(FLUX) as obtenu:
            assert obtenu is True
            dedans = [entree for entree in journal if entree[1] == "CLOSE"]
            assert dedans == [], "la connexion du verrou ne doit pas etre refermee"

        identifiants = {entree[0] for entree in journal}
        assert identifiants == {0}, "une seule et meme connexion, du debut a la fin"
        assert len(connexions) == 1

    def test_F09_le_sql_du_verrou_est_celui_attendu(self):
        journal = []

        class _Curseur:
            def execute(self, sql, params=()):
                journal.append((sql, params))
                return self

            def fetchone(self):
                return (1,)  # accorde apres attente : >= 0, donc obtenu

        class _Conn:
            def cursor(self):
                return _Curseur()

            def commit(self):
                pass

        @contextmanager
        def fabrique(*args, **kwargs):
            yield _Conn()

        with EcrivainMonitoring(fabrique).verrou_temps_reel(FLUX) as obtenu:
            assert obtenu is True

        acquisition, liberation = journal[0], journal[-1]
        assert "sp_getapplock" in acquisition[0]
        assert "'Exclusive'" in acquisition[0]
        assert "'Session'" in acquisition[0], "un verrou de transaction ne survivrait pas"
        assert acquisition[1][0] == f"{PREFIXE_VERROU_TEMPS_REEL}{FLUX}"
        assert acquisition[1][1] == 0, "attente nulle : sauter le cycle, pas attendre"
        assert "sp_releaseapplock" in liberation[0]
        assert liberation[1][0] == f"{PREFIXE_VERROU_TEMPS_REEL}{FLUX}"

    @pytest.mark.parametrize("code", [-1, -2, -3, -999])
    def test_F10_un_code_negatif_vaut_verrou_REFUSE(self, code):
        journal = []

        class _Curseur:
            def execute(self, sql, params=()):
                journal.append(sql)
                return self

            def fetchone(self):
                return (code,)

        class _Conn:
            def cursor(self):
                return _Curseur()

            def commit(self):
                pass

        @contextmanager
        def fabrique(*args, **kwargs):
            yield _Conn()

        with EcrivainMonitoring(fabrique).verrou_temps_reel(FLUX) as obtenu:
            assert obtenu is False
        assert not any("sp_releaseapplock" in sql for sql in journal), (
            "on ne relache pas un verrou qu'on ne detient pas"
        )

    def test_F11_le_verrou_est_nomme_PAR_FLUX(self):
        """Deux flux distincts ne doivent jamais s'exclure."""
        noms = []

        class _Curseur:
            def execute(self, sql, params=()):
                if "sp_getapplock" in sql:
                    noms.append(params[0])
                return self

            def fetchone(self):
                return (0,)

        class _Conn:
            def cursor(self):
                return _Curseur()

            def commit(self):
                pass

        @contextmanager
        def fabrique(*args, **kwargs):
            yield _Conn()

        ecrivain = EcrivainMonitoring(fabrique)
        for flux in ("production", "recette"):
            with ecrivain.verrou_temps_reel(flux):
                pass
        assert noms == ["mywafacash_tr_production", "mywafacash_tr_recette"]
        assert len(set(noms)) == 2


# ---------------------------------------------------------------------------
# G. Monotonie de la couverture
# ---------------------------------------------------------------------------


def _journaliser_succes(borne=T0):
    """Emet `ecrire_succes_temps_reel` contre un double et rend le SQL."""
    journal = []

    class _Curseur:
        def execute(self, sql, params=()):
            journal.append((sql, params))
            return self

        def fetchone(self):
            return None

    class _Conn:
        def cursor(self):
            return _Curseur()

        def commit(self):
            journal.append(("COMMIT", ()))

    @contextmanager
    def fabrique(*args, **kwargs):
        yield _Conn()

    EcrivainMonitoring(fabrique).ecrire_succes_temps_reel(FLUX, 0, borne, 5)
    return [(sql, params) for sql, params in journal if sql != "COMMIT"]


class TestGMonotonie:
    def test_G01_la_couverture_ne_peut_pas_reculer(self):
        """`derniere_borne_fin` n'est reecrite que si elle AVANCE."""
        (sql, _), = _journaliser_succes()
        normalise = " ".join(sql.split())
        assert "derniere_borne_fin = CASE" in normalise
        assert "WHEN source.borne_fin > cible.derniere_borne_fin" in normalise
        assert "ELSE cible.derniere_borne_fin" in normalise

    def test_G02_une_premiere_couverture_est_bien_posee(self):
        """`NULL > x` est inconnu en SQL : sans branche dediee, la toute
        premiere couverture ne serait jamais ecrite, et `CK_btr_borne_si_ok`
        rejetterait la ligne."""
        (sql, _), = _journaliser_succes()
        normalise = " ".join(sql.split())
        assert "WHEN cible.derniere_borne_fin IS NULL THEN source.borne_fin" in normalise

    def test_G03_la_garde_est_atomique(self):
        """Evaluee DANS le MERGE : aucun SELECT de comparaison prealable.

        Un `SELECT` puis un `UPDATE` laisserait entre les deux la fenetre que
        cette garde existe pour fermer.
        """
        requetes = _journaliser_succes()
        assert len(requetes) == 1, "une seule instruction, donc une seule passe"
        sql = requetes[0][0]
        assert sql.upper().count("MERGE") == 1
        assert "HOLDLOCK" in sql
        assert "SELECT" not in sql.upper()

    def test_G04_la_voie_de_l_ECHEC_ne_touche_toujours_pas_la_couverture(self):
        """Non-regression : la garde ne devait rien changer a ce chemin."""
        import inspect

        signature = inspect.signature(EcrivainMonitoring.ecrire_echec_temps_reel)
        assert list(signature.parameters) == ["self", "flux", "message"]
        source = inspect.getsource(EcrivainMonitoring.ecrire_echec_temps_reel)
        assert "derniere_borne_fin = " not in source

    def test_G05_le_row_id_n_est_pas_garde(self):
        """Il vaut toujours 0 sur ce chemin : le garder laisserait croire qu'il
        est alimente."""
        (sql, params), = _journaliser_succes()
        assert "dernier_row_id        = source.row_id" in sql
        assert params[1] == 0


# ---------------------------------------------------------------------------
# H. Non-regression : le worker ne touche a aucun ancien chemin
# ---------------------------------------------------------------------------


class TestHNonRegression:
    @pytest.fixture(scope="class")
    @classmethod
    def source_worker(cls) -> str:
        return MODULE_WORKER.read_text(encoding="utf-8", errors="replace")

    def test_H01_le_worker_n_importe_que_le_chemin_temps_reel(self, source_worker):
        importe = [
            ligne
            for ligne in source_worker.splitlines()
            if ligne.startswith(("import ", "from "))
        ]
        assert any("agregation_temps_reel import" in ligne for ligne in importe)
        interdits = ("SourceSql", "AgregateurBatch", "Batch,", "import Batch")
        for interdit in interdits:
            assert not any(interdit in ligne for ligne in importe), interdit

    def test_H02_aucun_appel_au_batch_historique(self, source_worker):
        code = _sans_docstring(source_worker)
        for interdit in ("Batch(", "Batch.executer", "batch_agregation_etat"):
            assert interdit not in code, interdit

    def test_H03_le_chemin_de_MASSE_n_est_pas_sollicite(self, source_worker):
        code = _sans_docstring(source_worker)
        assert "executer_masse" not in code
        assert "agregation_masse" not in code

    def test_H04_aucun_row_id(self, source_worker):
        code = _sans_docstring(source_worker)
        assert "_row_id" not in code
        assert "retardataire" not in code.lower()

    def test_H05_aucun_watermark_ne_sert_a_calculer_T(self, source_worker):
        """`T` vient de l'horloge, et de rien d'autre.

        La garde interdisait tout le mot `watermark`. Depuis le branchement de
        la prediction (etape 4), le worker en cite UN : le lecteur
        `lecteur_watermark_batch_sql(self._flux)` qu'il transmet a
        l'ordonnanceur pour BORNER SA CIBLE. Il ne le lit pas lui-meme, n'en
        derive aucun instant, et sa fenetre reste `[T - 30 min, T[`.

        La garde porte donc desormais sur la propriete, et non sur le mot :
        aucune LECTURE d'etat ici, et le seul `watermark` tolere est ce lecteur
        passe en parametre. Interdire le mot entier obligerait a renoncer au
        flux EXPLICITE, qui est justement ce qui empeche l'ordonnanceur de
        borner ses predictions sur le flux de demonstration.
        """
        code = _sans_docstring(source_worker)
        mentions = [
            ligne.strip()
            for ligne in code.splitlines()
            if "watermark" in ligne.lower()
        ]
        etrangeres = [
            ligne
            for ligne in mentions
            if "lecteur_watermark_batch_sql" not in ligne
            and "lecteur_watermark_batch=" not in ligne
        ]
        assert etrangeres == [], (
            "le worker manipule un watermark autrement qu'en passant son "
            f"lecteur a l'ordonnanceur : {etrangeres}"
        )
        assert "derniere_borne_fin" not in code
        assert "lire_etat" not in code

    def test_H06_T_est_naif_et_local(self):
        instant = horloge_locale()
        assert instant.tz is None, "la convention du projet est le naif LOCAL"
        assert instant == instant.floor("s"), "tronque a la seconde"

    def test_H07_aucune_timezone_n_est_introduite(self, source_worker):
        code = _sans_docstring(source_worker)
        assert "timezone" not in code
        assert "utcnow" not in code
        assert "tz_localize" not in code

    def test_H08_le_worker_ne_modifie_jamais_l_environnement(self, source_worker):
        code = _sans_docstring(source_worker)
        assert "os.environ[" not in code
        assert "setdefault" not in code
        assert "putenv" not in code

    def test_H09_aucun_thread_de_traitement(self, source_worker):
        code = _sans_docstring(source_worker)
        assert "Thread(" not in code
        assert "asyncio" not in code
        assert "time.sleep" not in code, "l'attente doit rester interruptible"

    def test_H10_executer_temps_reel_garde_son_contrat(self):
        """Le worker s'adapte a la signature existante, pas l'inverse."""
        import inspect

        from src.data.agregation_temps_reel import executer_temps_reel

        parametres = list(inspect.signature(executer_temps_reel).parameters)
        assert parametres == [
            "T",
            "source",
            "agregateur",
            "ecrivain",
            "fenetre",
            "flux",
        ]

    def test_H11_les_avertissements_d_environnement_n_arretent_rien(self, monkeypatch):
        monkeypatch.setenv(VARIABLE_FLUX, "un_autre_flux")
        monkeypatch.delenv(VARIABLE_ARCHITECTURE, raising=False)
        avertissements = verifier_environnement(FLUX)
        assert len(avertissements) == 2
        assert any(VARIABLE_FLUX in ligne for ligne in avertissements)
        assert any(VARIABLE_ARCHITECTURE in ligne for ligne in avertissements)

    def test_H12_un_environnement_coherent_n_avertit_pas(self, monkeypatch):
        monkeypatch.setenv(VARIABLE_FLUX, FLUX)
        monkeypatch.setenv(VARIABLE_ARCHITECTURE, "temps_reel")
        assert verifier_environnement(FLUX) == []


def _sans_docstring(source: str) -> str:
    """Le CODE, docstrings du module et des methodes retirees.

    Les docstrings de ce worker CITENT abondamment ce qu'il ne fait pas
    (« il n'appelle pas `Batch.executer` », « aucun `_row_id` ») pour expliquer
    pourquoi. Chercher ces mots dans le texte brut confondrait l'explication
    avec la chose expliquee — meme piege que `_sans_commentaires` dans
    `tests/test_batch_temps_reel_etat.py`.
    """
    import re

    sans_triple = re.sub(r'"""(?:.|\n)*?"""', '""', source)
    return re.sub(r"#[^\n]*", "", sans_triple)


# ---------------------------------------------------------------------------
# I. Point d'entree CLI
# ---------------------------------------------------------------------------


class TestICli:
    @pytest.fixture(scope="class")
    @classmethod
    def cli(cls):
        import importlib.util

        chemin = RACINE / "scripts" / "worker_temps_reel.py"
        specification = importlib.util.spec_from_file_location("cli_worker", chemin)
        module = importlib.util.module_from_spec(specification)
        specification.loader.exec_module(module)
        return module

    def test_I01_le_flux_est_obligatoire(self, cli):
        with pytest.raises(SystemExit):
            cli.analyser_arguments([])

    def test_I02_les_defauts_sont_ceux_de_production(self, cli):
        args = cli.analyser_arguments(["--flux", FLUX])
        assert args.intervalle == 120.0
        assert args.fenetre_minutes == 30.0
        assert args.max_cycles is None
        assert args.dry_run is False, "le defaut doit etre la PRODUCTION"
        assert args.autoriser_flux_demo is False

    def test_I03_le_flux_de_demo_fait_echouer_le_demarrage(self, cli, capsys):
        assert cli.main(["--flux", FLUX_DEMO, "--max-cycles", "0"]) == 2
        assert FLUX_DEMO in capsys.readouterr().err

    def test_I04_un_intervalle_invalide_fait_echouer_le_demarrage(self, cli, capsys):
        assert cli.main(["--flux", FLUX, "--intervalle", "0"]) == 2
        assert "CONFIGURATION" in capsys.readouterr().err

    def test_I05_max_cycles_zero_rend_zero_sans_rien_faire(self, cli, monkeypatch):
        """Chemin le plus court qui traverse tout le CLI sans toucher SQL.

        L'environnement doit etre DECLARE : le CLI active la prediction par
        defaut, et depuis l'etape 6B batir la chaine exige
        `MYWAFACASH_BATCH_ARCHITECTURE=temps_reel`. Ce controle a lieu au
        CONSTRUCTEUR, donc avant que `max_cycles` ait le moindre effet — un
        `--max-cycles 0` mal configure est refuse comme n'importe quel autre.
        Meme convention que `test_F04`, qui rend deja l'environnement coherent
        pour ne pas melanger deux sujets dans un seul test.

        L'objectif du test est INCHANGE : sur un CLI correctement configure,
        `--max-cycles 0` rend 0 sans executer le moindre cycle.
        """
        monkeypatch.setenv(VARIABLE_ARCHITECTURE, "temps_reel")
        assert cli.main(["--flux", FLUX, "--max-cycles", "0"]) == 0


# ---------------------------------------------------------------------------
# J. Le T-SQL emis est reellement valide (lecon de P8-5)
# ---------------------------------------------------------------------------
#
# Une base double ne prouve RIEN sur ce point : en P8-5, un `MERGE` invalide
# passait tous les tests en double et echouait contre le vrai moteur. Les deux
# nouveautes de cette etape — le `CASE` de monotonie et les appels
# `sp_getapplock` — sont donc analysees par le vrai analyseur T-SQL.
#
# `SET PARSEONLY ON` ANALYSE sans EXECUTER : aucune ecriture, aucune lecture,
# aucune dependance a l'existence de la table, et aucun verrou reellement pose.


def _base_joignable() -> bool:
    try:
        from database.connexion import connexion

        with connexion() as conn:
            conn.cursor().execute("SELECT 1").fetchone()
        return True
    except Exception:  # noqa: BLE001 - joignable ou non, rien d'autre a dire
        return False


sql_reel = pytest.mark.skipif(
    not _base_joignable(), reason="base SQL Server injoignable"
)


def _analysable(sql: str) -> str:
    """Remplace les `?` par des litteraux TYPES.

    Meme role que le helper de `tests/test_batch_temps_reel_etat.py` : les
    marqueurs pyodbc ne sont pas de la syntaxe T-SQL et feraient echouer
    l'analyse pour une raison sans rapport avec la requete.

    Les litteraux sont ici NUS, sans `CAST` — contrairement a ceux de l'autre
    suite. Un argument d'`EXEC` doit etre une constante ou une variable, jamais
    une EXPRESSION : `@LockTimeout = CAST(0 AS int)` est un `Incorrect syntax`,
    alors que le `?` de pyodbc, lui, est passe comme une variable et reste
    valide. Typer les litteraux ici ferait donc echouer l'analyse d'un SQL
    parfaitement correct.
    """
    for valeur in ("'mywafacash_tr_production'", "0"):
        if "?" not in sql:
            break
        sql = sql.replace("?", valeur, 1)
    return sql.replace("?", "'x'")


def _sql_du_verrou() -> list[str]:
    """Les deux requetes emises par `verrou_temps_reel`, sans SQL Server."""
    journal = []

    class _Curseur:
        def execute(self, sql, params=()):
            journal.append(sql)
            return self

        def fetchone(self):
            return (0,)

    class _Conn:
        def cursor(self):
            return _Curseur()

        def commit(self):
            pass

    @contextmanager
    def fabrique(*args, **kwargs):
        yield _Conn()

    with EcrivainMonitoring(fabrique).verrou_temps_reel(FLUX):
        pass
    return journal


@sql_reel
def test_J01_le_sql_du_verrou_est_syntaxiquement_valide():
    from database.connexion import connexion

    requetes = _sql_du_verrou()
    assert len(requetes) == 2, "acquisition puis liberation"

    with connexion() as conn:
        curseur = conn.cursor()
        curseur.execute("SET PARSEONLY ON")
        try:
            for sql in requetes:
                curseur.execute(_analysable(sql))
        finally:
            curseur.execute("SET PARSEONLY OFF")


@sql_reel
def test_J02_le_merge_garde_par_la_monotonie_est_syntaxiquement_valide():
    """Le `CASE` ajoute a `ecrire_succes_temps_reel` doit parser.

    `tests/test_batch_temps_reel_etat.py::test_G01` couvre deja les trois
    voies ensemble ; ce test isole la nouveaute pour que son echec designe
    directement la garde.
    """
    from database.connexion import connexion

    (sql, _), = _journaliser_succes()
    analysable = sql.replace("?", "'un_flux'", 1)
    analysable = analysable.replace("?", "CAST(0 AS bigint)", 1)
    analysable = analysable.replace(
        "?", "CAST('2026-05-04T10:02:00' AS datetime2(0))", 1
    )
    analysable = analysable.replace("?", "CAST(0 AS bigint)", 1)
    assert "CASE" in analysable

    with connexion() as conn:
        curseur = conn.cursor()
        curseur.execute("SET PARSEONLY ON")
        try:
            curseur.execute(analysable)
        finally:
            curseur.execute("SET PARSEONLY OFF")
