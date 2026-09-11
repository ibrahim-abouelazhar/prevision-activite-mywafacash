"""Contrat d'integration TEMPS REEL -> PREDICTION (etapes 3 et 4).

Ce que cette suite fait, et ce qu'elle ne fait pas
-------------------------------------------------
Elle DEFINIT, sous forme executable, le contrat livre par l'etape 4 dans
`src/data/worker_temps_reel.py` :

    verrou
      -> lecture + agregation temps reel
      -> MERGE monitoring
      -> publication de la couverture          (deja fait par le cycle lui-meme)
      -> Ordonnanceur.executer()
      -> persister_rapport(rapport, EcrivainPredictions)
      -> liberation du verrou

ETAT : contrat LIVRE (etape 4)
------------------------------
Ces tests ont ete ecrits a l'etape 3 contre un worker qui n'avait aucun
branchement de prediction ; ils y etaient tous portes par
`pytest.mark.xfail(strict=True)`. L'etape 4 a livre le branchement, chaque test
a ete constate au vert, et TOUS les marqueurs ont ete retires. Il n'en reste
aucun : un `xfail` reapparaissant ici serait une regression, pas un jalon.

CONTRAT REEL, TEL QUE LIVRE
---------------------------
Le worker recoit ses objets de prediction par INJECTION, construits une seule
fois pour toute sa vie (test G) :

    WorkerTempsReel(
        flux=...,
        ordonnanceur=<objet expose .executer() -> RapportOrdonnancement>,
        ecrivain_predictions=<objet expose .ecrire(resultats, mapping)>,
        mapping_produit_vers_id=<dict | None>,
        prediction_activee=<bool>,      # False = --sans-prediction (test I)
    )

La persistance n'est PAS injectable : elle passe par `persister_rapport`
(P8-4), et les tests d'echec d'ecriture (F) la traversent pour de bon — c'est
le double d'`EcrivainPredictions` qui leve, pas un substitut de la persistance.

et expose deux compteurs de supervision, symetriques de `cycles_reussis` /
`cycles_echoues` :

    worker.predictions_executees
    worker.predictions_echouees

UN SEUL ECART entre le contrat suppose a l'etape 3 et ce qui a ete livre :
`prediction_activee` vaut `None` par defaut, ce qui signifie AUTO — actif si un
ordonnanceur est injecte, inerte sinon. Un defaut a `True` aurait fait
construire la chaine reelle (donc charger les modeles, et predire contre la
base) a TOUT appelant existant du worker, a commencer par les 40 tests de
`tests/test_worker_temps_reel.py`. C'est le CLI qui porte le defaut de
production, `prediction_activee=not args.sans_prediction`, parce que c'est au
niveau du processus que « normal = agregation + prediction ». Aucune assertion
n'a ete affaiblie pour cela : les tests ci-dessous injectent un ordonnanceur, et
le mode AUTO les sert exactement comme un `True` explicite.

CE QUI N'EST PAS TESTE ICI, ET POURQUOI
---------------------------------------
- R1 : limitation V1 assumee. Aucune assertion sur la continuite de couverture.
- Aucun SQL n'est emis : ni connexion, ni MERGE, ni ecriture dans
  MyWafacash_Dev. Tout est double. `EcrivainPredictions` reel n'est jamais
  instancie ; seule la signature de `persister_rapport` est inspectee.
- Aucun modele n'est charge : le double d'ordonnanceur rend un rapport inerte.
  Les deux seuls tests qui laissent le worker construire sa VRAIE chaine (C01,
  C02) s'arretent a la construction et ne lancent aucun cycle : `Ordonnanceur`,
  `Predicteur` et `SourceMonitoringSql` n'ouvrent rien a l'instanciation, mais
  `executer()` lirait la base.
"""

from __future__ import annotations

import ast
import inspect
import pathlib
import sys
from contextlib import contextmanager

import pandas as pd
import pytest

RACINE = pathlib.Path(__file__).resolve().parents[1]
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))

from src.data import worker_temps_reel as module_worker  # noqa: E402
from src.data.ecrivain_predictions import persister_rapport  # noqa: E402
from src.data.worker_temps_reel import WorkerTempsReel  # noqa: E402

FLUX = "production"
T0 = pd.Timestamp("2026-05-04 10:00:00")

MODULE_WORKER = RACINE / "src" / "data" / "worker_temps_reel.py"
SOURCE_WORKER = MODULE_WORKER.read_text(encoding="utf-8")


def _identifiants_du_code(source: str) -> set[str]:
    """Noms manipules par le CODE. Ni docstring, ni commentaire, ni chaine.

    L'en-tete du worker DECRIT desormais le partage des roles avec
    l'ordonnanceur, et cite donc `JournalMailles` en toutes lettres. Un `grep`
    textuel y verrait une violation ; seul l'AST distingue ce que le module
    RACONTE de ce qu'il FAIT.
    """
    noms: set[str] = set()
    for noeud in ast.walk(ast.parse(source)):
        if isinstance(noeud, ast.Name):
            noms.add(noeud.id)
        elif isinstance(noeud, ast.Attribute):
            noms.add(noeud.attr)
        elif isinstance(noeud, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            noms.add(noeud.name)
        elif isinstance(noeud, ast.arg):
            noms.add(noeud.arg)
        elif isinstance(noeud, ast.alias):
            noms.add((noeud.asname or noeud.name).split(".")[-1])
    return noms


def _modules_importes(source: str, sommet_seulement: bool = False) -> set[str]:
    """Noms reellement IMPORTES par un module. Ni docstring, ni commentaire.

    Un `grep` textuel echouerait ici : l'en-tete du worker CITE precisement les
    symboles qu'il n'importe pas (`AgregateurBatch`, `SourceSql`...) pour en
    faire la preuve. C'est l'AST qui tranche.

    `sommet_seulement` distingue les imports du MODULE de ceux faits dans une
    fonction : la chaine de prediction est importee localement, et c'est une
    propriete a verrouiller (J01b), pas un detail.
    """
    arbre = ast.parse(source)
    noeuds = arbre.body if sommet_seulement else list(ast.walk(arbre))
    noms: set[str] = set()
    for noeud in noeuds:
        if isinstance(noeud, ast.Import):
            for alias in noeud.names:
                noms.add(alias.name)
        elif isinstance(noeud, ast.ImportFrom):
            noms.add(noeud.module or "")
            for alias in noeud.names:
                noms.add(alias.name)
                noms.add(f"{noeud.module or ''}.{alias.name}")
    return noms


IMPORTS_WORKER = _modules_importes(SOURCE_WORKER)
IMPORTS_SOMMET_WORKER = _modules_importes(SOURCE_WORKER, sommet_seulement=True)
IDENTIFIANTS_WORKER = _identifiants_du_code(SOURCE_WORKER)


# ---------------------------------------------------------------------------
# Doubles. Ils ENREGISTRENT dans un journal PARTAGE et ordonne : c'est ce
# journal, et lui seul, qui permet d'asserter un ORDRE et pas une presence.
# ---------------------------------------------------------------------------


class Journal:
    """Suite ordonnee des evenements observables d'un cycle."""

    def __init__(self) -> None:
        self.evenements: list[str] = []

    def noter(self, evenement: str) -> None:
        self.evenements.append(evenement)

    def index(self, evenement: str) -> int:
        return self.evenements.index(evenement)

    def compter(self, evenement: str) -> int:
        return self.evenements.count(evenement)

    def __contains__(self, evenement: str) -> bool:
        return evenement in self.evenements


class Couverture:
    """Etat de couverture publie, partage entre l'agregation et l'ordonnanceur.

    C'est l'objet du TEST D : l'ordonnanceur LIT cet etat au moment ou il
    demarre. S'il demarrait avant la publication, il lirait `None`.
    """

    def __init__(self) -> None:
        self.borne_fin: pd.Timestamp | None = None
        self.publications = 0

    def publier(self, borne_fin: pd.Timestamp) -> None:
        self.borne_fin = borne_fin
        self.publications += 1


class Horloge:
    def __init__(self, depart: pd.Timestamp = T0) -> None:
        self.maintenant = pd.Timestamp(depart)

    def __call__(self) -> pd.Timestamp:
        return self.maintenant

    def avancer(self, secondes: float) -> None:
        self.maintenant = self.maintenant + pd.Timedelta(seconds=secondes)


class Attente:
    """Attente fictive. `a_l_appel` permet de demander l'arret apres N tours.

    C'est l'idiome deja utilise par `tests/test_worker_temps_reel.py` pour les
    scenarios ou AUCUN cycle ne s'execute : `max_cycles` borne les cycles
    EXECUTES, et un tour saute faute de verrou n'en est pas un — sans cet
    arret, la boucle tournerait indefiniment.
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


class _Rapport:
    def __init__(self, T, couverture_publiee: bool, borne_fin=None) -> None:
        self.T = T
        self.couverture_publiee = couverture_publiee
        self.derniere_borne_fin = borne_fin


class Executeur:
    """Double d'`executer_temps_reel` : agrege, puis PUBLIE la couverture."""

    def __init__(
        self,
        journal: Journal,
        couverture: Couverture,
        erreurs: dict[int, BaseException] | None = None,
        couverture_publiee: bool = True,
    ) -> None:
        self.journal = journal
        self.couverture = couverture
        self.erreurs = dict(erreurs or {})
        self.couverture_publiee = couverture_publiee
        self.appels: list[dict] = []

    def __call__(self, T, ecrivain=None, flux=None, fenetre=None):
        self.appels.append(
            {"T": T, "ecrivain": ecrivain, "flux": flux, "fenetre": fenetre}
        )
        self.journal.noter("agregation")
        erreur = self.erreurs.get(len(self.appels))
        if erreur is not None:
            # L'echec survient AVANT toute publication : c'est la garantie
            # structurelle de `executer_temps_reel` (cf. TEST B).
            self.journal.noter("agregation_echouee")
            raise erreur
        borne = pd.Timestamp(T).floor("15min")
        if self.couverture_publiee:
            self.couverture.publier(borne)
            self.journal.noter("couverture_publiee")
        return _Rapport(T, self.couverture_publiee, borne)


class OrdonnanceurDouble:
    """Double d'`Ordonnanceur`. Ne charge aucun modele, ne lit aucune base."""

    def __init__(
        self,
        journal: Journal,
        couverture: Couverture,
        erreurs: dict[int, BaseException] | None = None,
        lecteur_watermark_batch=None,
    ) -> None:
        self.journal = journal
        self.couverture = couverture
        self.erreurs = dict(erreurs or {})
        self.lecteur_watermark_batch = lecteur_watermark_batch
        self.appels = 0
        #: Couverture VUE a chaque demarrage de `executer`. C'est la preuve du
        #: TEST D : aucune valeur `None` ne doit y figurer.
        self.couvertures_vues: list[pd.Timestamp | None] = []

    def executer(self):
        self.appels += 1
        self.couvertures_vues.append(self.couverture.borne_fin)
        self.journal.noter("ordonnanceur")
        erreur = self.erreurs.get(self.appels)
        if erreur is not None:
            self.journal.noter("ordonnanceur_echoue")
            raise erreur
        return _RapportOrdonnancement()


class _RapportOrdonnancement:
    """Minimum exige par `persister_rapport` : un attribut `resultats`."""

    resultats: tuple = ()


class EcrivainPredictionsDouble:
    def __init__(self, journal: Journal, erreurs=None) -> None:
        self.journal = journal
        self.erreurs = dict(erreurs or {})
        self.appels: list[tuple] = []

    def ecrire(self, resultats, mapping_produit_vers_id=None):
        self.appels.append((resultats, mapping_produit_vers_id))
        self.journal.noter("persistance")
        erreur = self.erreurs.get(len(self.appels))
        if erreur is not None:
            self.journal.noter("persistance_echouee")
            raise erreur
        return object()


class EcrivainDouble:
    """Ecrivain d'agregation : verrou et trace d'echec, comme la suite P8-6."""

    def __init__(self, journal: Journal, verrou_obtenu: bool = True) -> None:
        self.journal = journal
        self.verrou_obtenu = verrou_obtenu
        self.echecs: list[tuple[str, str]] = []

    @contextmanager
    def verrou_temps_reel(self, flux, timeout_ms: int = 0):
        self.journal.noter("verrou_pris")
        try:
            yield self.verrou_obtenu
        finally:
            self.journal.noter("verrou_libere")

    def ecrire_echec_temps_reel(self, flux, message) -> None:
        self.journal.noter("echec_trace")
        self.echecs.append((flux, message))


class Attelage:
    """Tous les doubles d'un scenario, cables sur un meme journal."""

    def __init__(
        self,
        erreurs_agregation=None,
        erreurs_ordonnanceur=None,
        erreurs_persistance=None,
        couverture_publiee: bool = True,
        verrou_obtenu: bool = True,
    ) -> None:
        self.journal = Journal()
        self.couverture = Couverture()
        self.horloge = Horloge()
        self.attente = Attente(self.horloge)
        self.executeur = Executeur(
            self.journal,
            self.couverture,
            erreurs_agregation,
            couverture_publiee,
        )
        self.ordonnanceur = OrdonnanceurDouble(
            self.journal, self.couverture, erreurs_ordonnanceur
        )
        self.ecrivain_predictions = EcrivainPredictionsDouble(
            self.journal, erreurs_persistance
        )
        self.ecrivain = EcrivainDouble(self.journal, verrou_obtenu)


def construire(attelage: Attelage, **kwargs) -> WorkerTempsReel:
    """Construit le worker AVEC les parametres de prediction attendus.

    `prediction_activee` n'est pas passe : injecter un ordonnanceur suffit a
    activer la prediction (mode AUTO). Les tests qui veulent la valeur
    EXPLICITE — I02, I03 — la passent eux-memes.
    """
    kwargs.setdefault("flux", FLUX)
    kwargs.setdefault("max_cycles", 1)
    return WorkerTempsReel(
        horloge=attelage.horloge,
        attente=attelage.attente,
        executeur=attelage.executeur,
        ecrivain=attelage.ecrivain,
        ordonnanceur=attelage.ordonnanceur,
        ecrivain_predictions=attelage.ecrivain_predictions,
        **kwargs,
    )


# ---------------------------------------------------------------------------
# TEST A — la prediction suit l'agregation, dans CET ordre
# ---------------------------------------------------------------------------


class TestAPredictionApresAgregation:
    def test_A01_un_cycle_reussi_declenche_l_ordonnanceur(self):
        attelage = Attelage()
        construire(attelage).executer()

        assert attelage.couverture.publications == 1
        assert attelage.ordonnanceur.appels == 1

    def test_A02_l_ordre_est_agregation_couverture_prediction_persistance(self):
        """L'ORDRE, pas la presence : c'est lui qui porte la correction C9."""
        attelage = Attelage()
        construire(attelage).executer()

        journal = attelage.journal
        assert journal.evenements == [
            "verrou_pris",
            "agregation",
            "couverture_publiee",
            "ordonnanceur",
            "persistance",
            "verrou_libere",
        ]

    def test_A03_le_rapport_de_l_ordonnanceur_est_celui_persiste(self):
        """Le rapport n'est ni recalcule ni reconstruit entre les deux etapes."""
        attelage = Attelage()
        construire(attelage).executer()

        assert len(attelage.ecrivain_predictions.appels) == 1
        resultats, _mapping = attelage.ecrivain_predictions.appels[0]
        assert resultats == _RapportOrdonnancement.resultats

    def test_A04_le_mapping_produit_est_transmis_a_la_persistance(self):
        attelage = Attelage()
        mapping = {"Retrait": 1}
        construire(attelage, mapping_produit_vers_id=mapping).executer()

        _resultats, recu = attelage.ecrivain_predictions.appels[0]
        assert recu == mapping

    def test_A05_la_prediction_tourne_SOUS_le_verrou(self):
        """Predire apres liberation exposerait a un second worker entre-temps."""
        attelage = Attelage()
        construire(attelage).executer()

        journal = attelage.journal
        assert journal.index("verrou_pris") < journal.index("ordonnanceur")
        assert journal.index("ordonnanceur") < journal.index("verrou_libere")

    def test_A06_cycle_sans_couverture_publiee_ne_predit_pas(self):
        """Un cycle dry-run-like n'a rien avance : il n'y a rien a predire."""
        attelage = Attelage(couverture_publiee=False)
        construire(attelage).executer()

        assert attelage.ordonnanceur.appels == 0
        assert attelage.ecrivain_predictions.appels == []

    def test_A07_cycle_saute_faute_de_verrou_ne_predit_pas(self):
        attelage = Attelage(verrou_obtenu=False)
        worker = construire(attelage, max_cycles=None)
        # `max_cycles` borne les cycles EXECUTES : aucun ne l'est ici, donc
        # l'arret vient de l'attente, comme dans la suite F de P8-6.
        worker._attente = Attente(
            attelage.horloge,
            a_l_appel=lambda n: worker.demander_arret() if n >= 2 else None,
        )
        worker.executer()

        assert attelage.executeur.appels == []
        assert attelage.ordonnanceur.appels == 0
        assert attelage.ecrivain_predictions.appels == []
        assert worker.cycles_sautes == 2


# ---------------------------------------------------------------------------
# TEST B — echec d'agregation : la chaine de prediction n'est pas entamee
# ---------------------------------------------------------------------------


class TestBEchecAgregation:
    def test_B01_agregation_en_echec_n_appelle_pas_l_ordonnanceur(self):
        attelage = Attelage(erreurs_agregation={1: RuntimeError("SQL tombe")})
        construire(attelage).executer()

        assert attelage.ordonnanceur.appels == 0
        assert attelage.ecrivain_predictions.appels == []

    def test_B02_la_couverture_n_avance_pas(self):
        attelage = Attelage(erreurs_agregation={1: RuntimeError("SQL tombe")})
        construire(attelage).executer()

        assert attelage.couverture.publications == 0
        assert attelage.couverture.borne_fin is None

    def test_B03_la_conduite_d_echec_existante_est_inchangee(self):
        """Compteurs, trace d'echec et survie : le comportement de P8-6."""
        attelage = Attelage(erreurs_agregation={1: RuntimeError("SQL tombe")})
        worker = construire(attelage)
        code = worker.executer()

        assert code == 0
        assert worker.cycles_echoues == 1
        assert worker.cycles_reussis == 0
        assert len(attelage.ecrivain.echecs) == 1
        assert "SQL tombe" in attelage.ecrivain.echecs[0][1]
        assert "echec_trace" in attelage.journal

    def test_B04_un_cycle_suivant_predit_normalement(self):
        """L'echec n'est pas contagieux : le cycle d'apres reprend la chaine."""
        attelage = Attelage(erreurs_agregation={1: RuntimeError("SQL tombe")})
        worker = construire(attelage, max_cycles=2)
        worker.executer()

        assert worker.cycles_echoues == 1
        assert worker.cycles_reussis == 1
        assert attelage.ordonnanceur.appels == 1


# ---------------------------------------------------------------------------
# TEST C — le flux est EXPLICITE, jamais deduit de l'environnement
# ---------------------------------------------------------------------------


class TestCFluxExplicite:
    def test_C01_le_worker_construit_le_lecteur_sur_son_propre_flux(
        self, monkeypatch
    ):
        """`lecteur_watermark_batch_sql(self._flux)` — et rien d'autre.

        Aucun ordonnanceur n'est injecte : le worker construit ICI sa vraie
        chaine (`SourceMonitoringSql`, `Predicteur`, `Ordonnanceur`). Aucun
        cycle n'est lance, et c'est deliberé : les trois constructeurs
        n'ouvrent ni connexion ni modele, mais `executer()` lirait la base de
        developpement et y ecrirait des predictions.

        C'est aussi ce que ce test PROUVE au passage : la chaine est batie au
        DEMARRAGE, pas au premier cycle.

        Le patch porte sur `src.inference.ordonnanceur`, module d'origine du
        symbole, parce que le worker l'importe LOCALEMENT dans sa fabrique.
        """
        recus: list = []

        def fabrique_espionnee(flux=None):
            recus.append(flux)

            def lire():
                return None

            return lire

        monkeypatch.setattr(
            "src.inference.ordonnanceur.lecteur_watermark_batch_sql",
            fabrique_espionnee,
        )
        # Depuis l'etape 6B, batir la chaine en interne EXIGE que
        # l'environnement declare l'architecture. Ce test construit la vraie
        # chaine : il doit donc declarer un environnement coherent, comme le
        # ferait la production. Ce qu'il verifie — le flux transmis au lecteur
        # — est inchange.
        monkeypatch.setenv(
            module_worker.VARIABLE_ARCHITECTURE, module_worker.ARCHITECTURE_ATTENDUE
        )
        attelage = Attelage()
        worker = WorkerTempsReel(
            flux=FLUX,
            max_cycles=1,
            prediction_activee=True,
            horloge=attelage.horloge,
            attente=attelage.attente,
            executeur=attelage.executeur,
            ecrivain=attelage.ecrivain,
        )

        assert recus == [FLUX], (
            "le lecteur de watermark batch doit etre fabrique sur le flux du "
            f"worker, pas sur {module_worker.FLUX_DEMO!r} ni sur None"
        )
        assert worker.ordonnanceur is not None
        assert worker.ecrivain_predictions is not None

    def test_C02_aucun_repli_silencieux_sur_le_flux_de_demo(self, monkeypatch):
        """Meme avec MYWAFACASH_BATCH_FLUX pointant ailleurs, --flux gagne."""
        recus: list = []
        monkeypatch.setenv(module_worker.VARIABLE_FLUX, module_worker.FLUX_DEMO)
        # Architecture declaree : ce test porte sur le FLUX, et l'exigence
        # d'architecture de l'etape 6B ne doit pas s'inviter dans son sujet.
        monkeypatch.setenv(
            module_worker.VARIABLE_ARCHITECTURE, module_worker.ARCHITECTURE_ATTENDUE
        )

        def fabrique_espionnee(flux=None):
            recus.append(flux)
            return lambda: None

        monkeypatch.setattr(
            "src.inference.ordonnanceur.lecteur_watermark_batch_sql",
            fabrique_espionnee,
        )
        attelage = Attelage()
        WorkerTempsReel(
            flux=FLUX,
            max_cycles=1,
            prediction_activee=True,
            horloge=attelage.horloge,
            attente=attelage.attente,
            executeur=attelage.executeur,
            ecrivain=attelage.ecrivain,
        )

        assert recus == [FLUX]
        assert module_worker.FLUX_DEMO not in recus
        assert None not in recus

    def test_C02b_le_dry_run_ne_construit_aucune_chaine_de_prediction(self):
        """Un dry-run ne publie rien : il n'a rien a predire, et n'ecrit pas."""
        attelage = Attelage()
        worker = WorkerTempsReel(
            flux=FLUX,
            max_cycles=1,
            dry_run=True,
            prediction_activee=True,
            horloge=attelage.horloge,
            attente=attelage.attente,
            executeur=attelage.executeur,
        )

        assert worker.prediction_activee is False
        assert worker.ordonnanceur is None

    def test_C03_l_ordonnanceur_injecte_porte_le_flux_du_worker(self):
        """Variante par injection : la borne lue est celle du flux du worker.

        Le symbole est importe de `src.inference.ordonnanceur` et non du module
        du worker : celui-ci ne l'expose pas, precisement parce qu'il l'importe
        LOCALEMENT dans sa fabrique (cf. J01b).
        """
        from src.inference.ordonnanceur import lecteur_watermark_batch_sql

        attelage = Attelage()
        attelage.ordonnanceur.lecteur_watermark_batch = lecteur_watermark_batch_sql(
            FLUX
        )
        worker = construire(attelage)

        assert worker.flux == FLUX
        fermeture = attelage.ordonnanceur.lecteur_watermark_batch
        assert FLUX in fermeture.__closure__[0].cell_contents  # type: ignore[index]


# ---------------------------------------------------------------------------
# TEST D — la couverture est DISPONIBLE quand l'ordonnanceur demarre
# ---------------------------------------------------------------------------


class TestDCouvertureAvantPrediction:
    def test_D01_l_ordonnanceur_voit_la_couverture_du_cycle(self):
        """La dependance couverture -> target -> C9 / densification.

        Le double d'ordonnanceur LIT l'etat de couverture a l'instant ou il
        demarre. Une lecture a `None` signifierait que la prediction a ete
        declenchee avant la publication — la regression que ce test interdit.
        """
        attelage = Attelage()
        construire(attelage).executer()

        assert attelage.ordonnanceur.couvertures_vues == [
            pd.Timestamp(T0).floor("15min")
        ]

    def test_D02_jamais_de_couverture_inconnue_sur_plusieurs_cycles(self):
        attelage = Attelage()
        construire(attelage, max_cycles=3).executer()

        assert attelage.ordonnanceur.appels == 3
        assert None not in attelage.ordonnanceur.couvertures_vues

    def test_D03_la_publication_precede_chaque_prediction(self):
        attelage = Attelage()
        construire(attelage, max_cycles=3).executer()

        evenements = attelage.journal.evenements
        vus = 0
        for evenement in evenements:
            if evenement == "couverture_publiee":
                vus += 1
            if evenement == "ordonnanceur":
                assert vus >= 1, "prediction declenchee sans couverture publiee"


# ---------------------------------------------------------------------------
# TEST E — une erreur de PREDICTION n'est pas une erreur d'AGREGATION
# ---------------------------------------------------------------------------


class TestEErreurPrediction:
    def test_E01_l_agregation_reste_reussie(self):
        attelage = Attelage(erreurs_ordonnanceur={1: RuntimeError("modele KO")})
        worker = construire(attelage)
        code = worker.executer()

        assert code == 0
        assert worker.cycles_reussis == 1
        assert worker.cycles_echoues == 0

    def test_E02_la_couverture_publiee_n_est_pas_annulee(self):
        attelage = Attelage(erreurs_ordonnanceur={1: RuntimeError("modele KO")})
        construire(attelage).executer()

        assert attelage.couverture.publications == 1
        assert attelage.couverture.borne_fin is not None

    def test_E03_aucune_trace_d_echec_d_agregation_n_est_ecrite(self):
        """Tracer ici laisserait le flux en alarme alors que le batch va bien."""
        attelage = Attelage(erreurs_ordonnanceur={1: RuntimeError("modele KO")})
        construire(attelage).executer()

        assert attelage.ecrivain.echecs == []

    def test_E04_le_worker_continue_sa_boucle(self):
        attelage = Attelage(erreurs_ordonnanceur={1: RuntimeError("modele KO")})
        worker = construire(attelage, max_cycles=3)
        worker.executer()

        assert worker.cycles_reussis == 3
        assert attelage.ordonnanceur.appels == 3
        assert attelage.couverture.publications == 3

    def test_E05_l_echec_de_prediction_est_compte_separement(self):
        attelage = Attelage(erreurs_ordonnanceur={1: RuntimeError("modele KO")})
        worker = construire(attelage, max_cycles=2)
        worker.executer()

        assert worker.predictions_echouees == 1
        assert worker.predictions_executees == 1

    def test_E06_une_prediction_en_echec_ne_persiste_rien(self):
        attelage = Attelage(erreurs_ordonnanceur={1: RuntimeError("modele KO")})
        construire(attelage).executer()

        assert attelage.ecrivain_predictions.appels == []


# ---------------------------------------------------------------------------
# TEST F — erreur d'ECRITURE des predictions : isolee au meme titre
# ---------------------------------------------------------------------------


class TestFErreurEcriturePredictions:
    def test_F01_l_agregation_reste_reussie(self):
        attelage = Attelage(erreurs_persistance={1: RuntimeError("MERGE KO")})
        worker = construire(attelage)
        code = worker.executer()

        assert code == 0
        assert worker.cycles_reussis == 1
        assert worker.cycles_echoues == 0

    def test_F02_la_couverture_reste_publiee(self):
        attelage = Attelage(erreurs_persistance={1: RuntimeError("MERGE KO")})
        construire(attelage).executer()

        assert attelage.couverture.publications == 1

    def test_F03_aucune_trace_d_echec_d_agregation(self):
        attelage = Attelage(erreurs_persistance={1: RuntimeError("MERGE KO")})
        construire(attelage).executer()

        assert attelage.ecrivain.echecs == []

    def test_F04_l_erreur_est_isolee_au_chemin_de_prediction(self):
        attelage = Attelage(erreurs_persistance={1: RuntimeError("MERGE KO")})
        worker = construire(attelage, max_cycles=2)
        worker.executer()

        assert worker.predictions_echouees == 1
        assert worker.cycles_reussis == 2
        assert attelage.ordonnanceur.appels == 2


# ---------------------------------------------------------------------------
# TEST G — les objets lourds sont construits UNE FOIS
# ---------------------------------------------------------------------------


class TestGInstanceUnique:
    def test_G01_l_ordonnanceur_injecte_est_reutilise(self):
        """Trois cycles, une seule instance : identite verifiee, pas comptee."""
        attelage = Attelage()
        worker = construire(attelage, max_cycles=3)
        worker.executer()

        assert attelage.ordonnanceur.appels == 3
        assert worker.ordonnanceur is attelage.ordonnanceur
        assert worker.ecrivain_predictions is attelage.ecrivain_predictions

    def test_G02_la_fabrique_interne_n_est_appelee_qu_UNE_fois(self, monkeypatch):
        """Trois cycles, UNE construction. Sans rien injecter de plus.

        La garde porte sur `_fabriquer_ordonnanceur` elle-meme, remplacee le
        temps du test. Aucune surface d'injection n'est ajoutee au worker pour
        les besoins de ce test : le point d'observation existe deja, c'est la
        methode que le constructeur appelle.

        L'assertion est EXACTE — une construction, pas « au plus une » : une
        chaine batie zero fois voudrait dire que la prediction ne tourne pas,
        ce que le compteur d'appels de l'ordonnanceur interdit juste apres.
        """
        attelage = Attelage()
        constructions = {"n": 0}

        def fabrique_espionnee(self):
            constructions["n"] += 1
            return attelage.ordonnanceur

        monkeypatch.setattr(
            WorkerTempsReel, "_fabriquer_ordonnanceur", fabrique_espionnee
        )
        # Le garde-fou de l'etape 6B s'execute AVANT `_fabriquer_ordonnanceur`,
        # donc avant le point d'observation de ce test : remplacer la methode
        # ne le neutralise pas — c'est precisement pourquoi il est place la.
        # L'environnement doit donc etre declare.
        monkeypatch.setenv(
            module_worker.VARIABLE_ARCHITECTURE, module_worker.ARCHITECTURE_ATTENDUE
        )
        worker = WorkerTempsReel(
            flux=FLUX,
            max_cycles=3,
            prediction_activee=True,
            horloge=attelage.horloge,
            attente=attelage.attente,
            executeur=attelage.executeur,
            ecrivain=attelage.ecrivain,
            ecrivain_predictions=attelage.ecrivain_predictions,
        )
        worker.executer()

        assert constructions["n"] == 1, (
            f"la chaine de prediction a ete construite {constructions['n']} "
            "fois : les modeles seraient recharges a chaque cycle"
        )
        assert worker.ordonnanceur is attelage.ordonnanceur
        assert attelage.ordonnanceur.appels == 3
        assert len(attelage.ecrivain_predictions.appels) == 3


# ---------------------------------------------------------------------------
# TEST H — aucune regulation "nouvelle maille" dans le worker
# ---------------------------------------------------------------------------


class TestHPasDeLogiqueNouvelleMaille:
    def test_H01_le_worker_ne_porte_aucune_notion_de_maille(self):
        """Garde de SOURCE, verte des maintenant et a garder verte.

        La regulation appartient a `JournalMailles`, dans l'ordonnanceur. La
        dupliquer ici produirait deux verites sur "faut-il predire", qui
        divergeraient au premier changement de cadence.

        La garde porte sur les identifiants REELLEMENT manipules par le code :
        depuis l'etape 4, l'en-tete du worker cite `JournalMailles` pour
        expliquer a qui la decision appartient. Le citer est sain ; l'appeler ne
        le serait pas.
        """
        interdits = [
            "nouvelle_maille",
            "JournalMailles",
            "deja_servie",
            "dernier_servi",
            "NIVEAUX_CADENCES",
        ]
        presents = sorted(set(interdits) & IDENTIFIANTS_WORKER)
        assert presents == [], (
            f"logique de maille detectee dans le worker : {presents}. La "
            "regulation du declenchement appartient a l'Ordonnanceur."
        )

    def test_H02_l_ordonnanceur_est_appele_a_CHAQUE_cycle_reussi(self):
        """Le worker appelle ; c'est l'ordonnanceur qui decide de servir."""
        attelage = Attelage()
        worker = construire(attelage, max_cycles=5)
        worker.executer()

        assert worker.cycles_reussis == 5
        assert attelage.ordonnanceur.appels == 5

    def test_H03_un_rapport_sans_declenchement_est_neanmoins_persiste(self):
        """Un rapport vide est une SORTIE normale, pas un cas a court-circuiter.

        Court-circuiter la persistance sur un rapport vide reintroduirait, dans
        le worker, la decision que `JournalMailles` prend deja.
        """
        attelage = Attelage()
        construire(attelage, max_cycles=2).executer()

        assert len(attelage.ecrivain_predictions.appels) == 2


# ---------------------------------------------------------------------------
# TEST I — option --sans-prediction, livree au CLI
# ---------------------------------------------------------------------------


class TestIOptionSansPrediction:
    def test_I01_le_cli_porte_l_option(self):
        """Remplace le constat inverse de l'etape 3, devenu faux par livraison."""
        source_cli = (RACINE / "scripts" / "worker_temps_reel.py").read_text(
            encoding="utf-8"
        )
        assert "--sans-prediction" in source_cli

    def test_I02_worker_normal_predit(self):
        attelage = Attelage()
        worker = construire(attelage, prediction_activee=True)
        worker.executer()

        assert attelage.ordonnanceur.appels == 1
        assert len(attelage.ecrivain_predictions.appels) == 1

    def test_I03_sans_prediction_agrege_seulement(self):
        attelage = Attelage()
        worker = construire(attelage, max_cycles=2, prediction_activee=False)
        worker.executer()

        assert worker.cycles_reussis == 2
        assert attelage.couverture.publications == 2
        assert attelage.ordonnanceur.appels == 0
        assert attelage.ecrivain_predictions.appels == []

    def test_I04_le_cli_transmet_l_option_au_worker(self):
        """L'option est DECLAREE par le CLI ; I05 verifie qu'elle est transmise."""
        from scripts.worker_temps_reel import analyser_arguments

        args = analyser_arguments(["--flux", FLUX, "--sans-prediction"])
        assert args.sans_prediction is True

        defaut = analyser_arguments(["--flux", FLUX])
        assert defaut.sans_prediction is False

    def test_I05_le_cli_active_la_prediction_par_defaut(self, monkeypatch):
        """Au niveau du PROCESSUS, normal = agregation + prediction.

        Le defaut de la classe est AUTO (inerte sans ordonnanceur injecte) ;
        c'est le CLI qui porte le defaut de production. Ce test verrouille ce
        partage : si le CLI cessait de transmettre l'option, la prediction
        s'eteindrait silencieusement en production.
        """
        import scripts.worker_temps_reel as cli

        recus: list = []

        class WorkerEspion:
            def __init__(self, **kwargs):
                recus.append(kwargs)

            def executer(self):
                return 0

        monkeypatch.setattr(cli, "WorkerTempsReel", WorkerEspion)

        cli.main(["--flux", FLUX, "--max-cycles", "0"])
        assert recus[-1]["prediction_activee"] is True

        cli.main(["--flux", FLUX, "--max-cycles", "0", "--sans-prediction"])
        assert recus[-1]["prediction_activee"] is False


# ---------------------------------------------------------------------------
# TEST J — non-regression du chemin HISTORIQUE et de la Classe 2
# ---------------------------------------------------------------------------


class TestJNonRegressionHistorique:
    def test_J01_le_worker_n_importe_rien_du_chemin_historique(self):
        """Sur les IMPORTS, pas sur le texte : l'en-tete cite ces symboles."""
        interdits = [
            "src.data.agreger_historique",
            "scripts.prevoir_jour",
            "AgregateurBatch",
            "SourceSql",
            "Batch",
            "src.inference.regles",
        ]
        presents = sorted(set(interdits) & IMPORTS_WORKER)
        assert presents == [], (
            f"le worker temps reel touche au chemin historique : {presents}"
        )

    def test_J01b_les_imports_de_prediction_restent_differes(self):
        """`src.inference` ne doit PAS etre importe au chargement du module.

        Attention a ne pas se tromper de benefice : LightGBM arrive de toute
        facon, tire par la chaine d'agregation (`batch_agregation` ->
        `referentiel_produits` -> `src.inference`), et il en allait deja ainsi
        avant le branchement. Ce que la garde protege est la CONSTRUCTION
        differee : tant que les symboles ne sont resolus que dans la fabrique,
        un worker en dry-run ou `--sans-prediction` ne batit pas la chaine et
        ne lit aucun artefact de modele. Remonter ces imports au sommet serait
        le premier pas vers une construction inconditionnelle.
        """
        remontes = sorted(
            nom for nom in IMPORTS_SOMMET_WORKER if nom.startswith("src.inference")
        )
        assert any(
            nom.startswith("src.inference") for nom in IMPORTS_WORKER
        ), "la chaine de prediction doit bien etre importee, mais localement"

        assert remontes == [], (
            f"import de prediction remonte au sommet du worker : {remontes}"
        )

    def test_J02_persister_rapport_garde_sa_signature(self):
        """Le trait d'union P8-3 -> P8-4 n'est pas elargi pour le temps reel."""
        parametres = list(inspect.signature(persister_rapport).parameters)
        assert parametres == [
            "rapport_ordonnancement",
            "ecrivain",
            "mapping_produit_vers_id",
        ]

    def test_J03_prevoir_jour_reste_sur_son_propre_chemin(self):
        """Classe 2 / maille jour : aucun couplage au worker temps reel."""
        source = (RACINE / "scripts" / "prevoir_jour.py").read_text(
            encoding="utf-8"
        )
        assert "EcrivainPredictions" in source
        assert "worker_temps_reel" not in source
        assert "WorkerTempsReel" not in source

    def test_J04_l_ordonnanceur_ne_cadence_pas_la_maille_jour(self):
        """Garde de principe : la Classe 2 n'entre pas dans la boucle worker."""
        from src.inference.ordonnanceur import NIVEAUX_CADENCES

        assert "jour" not in NIVEAUX_CADENCES


# ---------------------------------------------------------------------------
# TEST K — l'architecture est EXIGEE des lors que le worker predit (etape 6B)
# ---------------------------------------------------------------------------


class TestKArchitectureExigee:
    """`MYWAFACASH_BATCH_ARCHITECTURE=temps_reel` conditionne le DEMARRAGE.

    CE QUE CES TESTS PROTEGENT, ET POURQUOI IL FALLAIT UN REFUS
    -----------------------------------------------------------
    Avant l'etape 6B, les vingt combinaisons (architecture x mode) demarraient
    toutes. Huit d'entre elles lancaient la prediction avec une borne batch
    cherchee dans `dbo.batch_agregation_etat` — table que ce worker n'alimente
    pas — d'ou une couverture `None`, d'ou une densification de bord droit
    (C9) silencieusement inactive. Aucune erreur, aucun symptome : le
    dashboard avancait, les predictions sortaient, et elles etaient calculees
    sous une couverture que personne n'avait prouvee.

    LA PORTEE EST ETROITE, ET C'EST LE POINT DELICAT
    ------------------------------------------------
    Le controle ne vaut QUE pour la chaine que le worker batit lui-meme. Trois
    situations en sont exemptes, chacune pour une raison differente, et K04 a
    K06 verrouillent les trois : `--sans-prediction` et `--dry-run` (le
    drapeau est deja tombe a False), et l'ordonnanceur injecte (il porte deja
    son propre lecteur de watermark).

    Aucun de ces tests n'ouvre SQL : les refus tombent AVANT toute
    construction, et les cas acceptes ne batissent aucune chaine reelle — sauf
    K01, dont le lecteur est espionne comme en C01.
    """

    @staticmethod
    def _sans_architecture(monkeypatch):
        monkeypatch.delenv(module_worker.VARIABLE_ARCHITECTURE, raising=False)

    def test_K01_architecture_temps_reel_autorise_le_demarrage(self, monkeypatch):
        """Le cas nominal : l'environnement declare, la chaine est batie."""
        monkeypatch.setenv(
            module_worker.VARIABLE_ARCHITECTURE, module_worker.ARCHITECTURE_ATTENDUE
        )
        monkeypatch.setattr(
            "src.inference.ordonnanceur.lecteur_watermark_batch_sql",
            lambda flux=None: (lambda: None),
        )
        attelage = Attelage()
        worker = WorkerTempsReel(
            flux=FLUX,
            max_cycles=1,
            prediction_activee=True,
            horloge=attelage.horloge,
            attente=attelage.attente,
            executeur=attelage.executeur,
            ecrivain=attelage.ecrivain,
        )

        assert worker.prediction_activee is True
        assert worker.ordonnanceur is not None
        assert worker.ecrivain_predictions is not None

    def test_K02_architecture_absente_refuse_le_demarrage(self, monkeypatch):
        """Le defaut `'historique'` n'est PAS un repli acceptable ici."""
        self._sans_architecture(monkeypatch)
        attelage = Attelage()

        with pytest.raises(
            module_worker.ConfigurationInvalide,
            match=r"MYWAFACASH_BATCH_ARCHITECTURE",
        ):
            WorkerTempsReel(
                flux=FLUX,
                max_cycles=1,
                prediction_activee=True,
                horloge=attelage.horloge,
                attente=attelage.attente,
                executeur=attelage.executeur,
                ecrivain=attelage.ecrivain,
            )

    def test_K03_architecture_invalide_refuse_et_chaine_la_cause(self, monkeypatch):
        """Faute de frappe : `ArchitectureInvalide` doit rester LISIBLE.

        Sans le chainage, une valeur inconnue et une valeur absente
        produiraient deux messages du meme type et l'exploitant ne saurait pas
        laquelle des deux pannes il regarde. `__cause__` les separe.
        """
        from src.api.service_activite import ArchitectureInvalide

        monkeypatch.setenv(module_worker.VARIABLE_ARCHITECTURE, "temps-reel")
        attelage = Attelage()

        with pytest.raises(module_worker.ConfigurationInvalide) as infos:
            WorkerTempsReel(
                flux=FLUX,
                max_cycles=1,
                prediction_activee=True,
                horloge=attelage.horloge,
                attente=attelage.attente,
                executeur=attelage.executeur,
                ecrivain=attelage.ecrivain,
            )

        assert isinstance(infos.value.__cause__, ArchitectureInvalide)
        assert "temps-reel" in str(infos.value)

    def test_K03b_architecture_historique_refuse_le_demarrage(self, monkeypatch):
        """Le cas le plus insidieux : une valeur VALIDE, mais pas la bonne.

        `'historique'` traverse `architecture_batch` sans lever — c'est une
        architecture reconnue du projet, et celle que l'API sert par defaut.
        Elle est pourtant fausse pour CE processus. Un controle qui se
        contenterait d'attraper `ArchitectureInvalide` laisserait donc passer
        exactement la configuration la plus probable en production.
        """
        monkeypatch.setenv(module_worker.VARIABLE_ARCHITECTURE, "historique")
        attelage = Attelage()

        with pytest.raises(module_worker.ConfigurationInvalide, match=r"historique"):
            WorkerTempsReel(
                flux=FLUX,
                max_cycles=1,
                prediction_activee=True,
                horloge=attelage.horloge,
                attente=attelage.attente,
                executeur=attelage.executeur,
                ecrivain=attelage.ecrivain,
            )

    def test_K04_sans_prediction_n_exige_aucune_architecture(self, monkeypatch):
        """`--sans-prediction` agrege : il n'a aucune borne a resoudre."""
        self._sans_architecture(monkeypatch)
        attelage = Attelage()

        worker = WorkerTempsReel(
            flux=FLUX,
            max_cycles=1,
            prediction_activee=False,
            horloge=attelage.horloge,
            attente=attelage.attente,
            executeur=attelage.executeur,
            ecrivain=attelage.ecrivain,
        )

        assert worker.prediction_activee is False
        assert worker.ordonnanceur is None

    def test_K05_dry_run_n_exige_aucune_architecture(self, monkeypatch):
        """Le drapeau tombe a False AVANT la branche : rien n'est controle.

        Complete `test_C02b` sans le remplacer : celui-la prouve qu'aucune
        chaine n'est batie, celui-ci que l'exigence de l'etape 6B ne s'invite
        pas dans un dry-run mene sans environnement declare.
        """
        self._sans_architecture(monkeypatch)
        attelage = Attelage()

        worker = WorkerTempsReel(
            flux=FLUX,
            max_cycles=1,
            dry_run=True,
            prediction_activee=True,
            horloge=attelage.horloge,
            attente=attelage.attente,
            executeur=attelage.executeur,
        )

        assert worker.prediction_activee is False
        assert worker.ordonnanceur is None

    def test_K06_un_ordonnanceur_injecte_dispense_du_controle(self, monkeypatch):
        """Verrouille la PORTEE du garde-fou, pas seulement son existence.

        Un ordonnanceur injecte apporte son propre `lecteur_watermark_batch` :
        la variable ne le concerne pas. Elargir le controle a ce cas
        refuserait des montages corrects — et c'est ce que ce test empeche.
        """
        self._sans_architecture(monkeypatch)
        attelage = Attelage()

        worker = WorkerTempsReel(
            flux=FLUX,
            max_cycles=1,
            ordonnanceur=attelage.ordonnanceur,
            ecrivain_predictions=attelage.ecrivain_predictions,
            horloge=attelage.horloge,
            attente=attelage.attente,
            executeur=attelage.executeur,
            ecrivain=attelage.ecrivain,
        )

        assert worker.prediction_activee is True
        assert worker.ordonnanceur is attelage.ordonnanceur

    def test_K07_une_variable_vide_vaut_absente(self, monkeypatch):
        """`set VAR=` laisse une chaine vide.

        `architecture_batch` la traite comme absente, et le refus doit suivre
        la MEME convention. La traiter comme une valeur fautive, ou pire
        l'accepter, ferait diverger les deux lectures de la meme variable.
        """
        monkeypatch.setenv(module_worker.VARIABLE_ARCHITECTURE, "")
        attelage = Attelage()

        with pytest.raises(module_worker.ConfigurationInvalide):
            WorkerTempsReel(
                flux=FLUX,
                max_cycles=1,
                prediction_activee=True,
                horloge=attelage.horloge,
                attente=attelage.attente,
                executeur=attelage.executeur,
                ecrivain=attelage.ecrivain,
            )

    def test_K08_le_message_dit_quoi_poser_et_pourquoi(self, monkeypatch):
        """Un message d'exploitation nomme la variable ET la valeur a poser.

        Sans ces deux elements, l'exploitant devrait lire le code pour
        redemarrer son worker.
        """
        self._sans_architecture(monkeypatch)
        attelage = Attelage()

        with pytest.raises(module_worker.ConfigurationInvalide) as infos:
            WorkerTempsReel(
                flux=FLUX,
                max_cycles=1,
                prediction_activee=True,
                horloge=attelage.horloge,
                attente=attelage.attente,
                executeur=attelage.executeur,
                ecrivain=attelage.ecrivain,
            )

        message = str(infos.value)
        assert "MYWAFACASH_BATCH_ARCHITECTURE" in message
        assert "temps_reel" in message
        # La table que ce worker alimente REELLEMENT. La table historique, elle,
        # est designee par periphrase : `test_H02_aucun_appel_au_batch_historique`
        # interdit son nom dans le code du module, et c'est une bonne regle.
        assert "batch_temps_reel_etat" in message
        assert "--sans-prediction" in message

    def test_K09_l_avertissement_redondant_a_disparu(self, monkeypatch):
        """L'ancien avertissement « prediction ACTIVE » est devenu un refus.

        Le conserver aurait laisse deux dispositifs pour un meme risque, dont
        un INATTEIGNABLE : `executer()` ne s'atteint qu'apres un constructeur
        qui a deja valide l'architecture. `verifier_environnement` garde en
        revanche son avertissement destine a l'API, qui lui reste pertinent.
        """
        self._sans_architecture(monkeypatch)
        monkeypatch.delenv(module_worker.VARIABLE_FLUX, raising=False)

        avertissements = module_worker.verifier_environnement(
            FLUX, prediction_activee=True
        )

        assert len(avertissements) == 1, (
            "un seul avertissement d'architecture doit subsister, celui qui "
            f"vise le processus de l'API ; recu : {avertissements}"
        )
        assert "API" in avertissements[0]
