"""Scenario de demonstration REPRENABLE : START / STEP / PAUSE / RESUME / STATUS / RESET.

Ce module n'ajoute AUCUNE logique metier. Il ne sait ni agreger, ni predire, ni
ce qu'est un produit. Il apporte une seule chose que `scripts/demo_pipeline.py`
n'avait pas : la capacite de survivre a l'arret du processus.

Ce qui est reutilise TEL QUEL
-----------------------------
    InjecteurCsv         injection progressive + index d'offsets + ordre inverse
    Batch / Agregateur   agregation et watermark SQL          (P8-2)
    Ordonnanceur         declenchement sur watermark          (P8-3)
    EcrivainPredictions  MERGE sur cle metier                 (P8-4 / P8-5)
    connexion()          acces SQL unique du projet

Aucune de ces pieces n'est modifiee, ni meme sous-classee. Le scenario est un
CHEF D'ORCHESTRE de second niveau : il enveloppe la boucle de `demo_pipeline`
pour la rendre interruptible.

LES TROIS IDEMPOTENCES, DEJA EN PLACE
-------------------------------------
Le §6 du cahier des charges exige qu'un RESUME ne double rien. Le projet dispose
deja de trois mecanismes independants, et ce module n'en cree AUCUN quatrieme :

1. `raw_transactions` — empreinte SHA-256 des 5 champs CSV, portee par
   `UQ_raw_transactions_hash`. Reinjecter un cycle insere 0 ligne.
2. `monitoring_activite_produits` — le batch RECALCULE les periodes touchees en
   valeur absolue, il n'additionne jamais. Rejouer produit la meme valeur.
3. `monitoring_predictions` — `MERGE` sur `(niveau, instant_cible)`. Reecrire la
   meme maille la laisse inchangee.

Un RESUME qui rejoue un pas deja fait est donc SANS EFFET par construction, et
c'est precisement ce qui autorise l'ordre d'ecriture SQL-puis-fichier decrit
dans `src/demo/etat.py`.

LE JOURNAL DES MAILLES, RECONSTRUIT DEPUIS SQL
----------------------------------------------
Seul etat de l'ordonnanceur a vivre en RAM : `JournalMailles`, la memoire des
mailles deja servies. Le perdre a l'arret du processus ferait re-servir une
maille au premier STEP suivant — sans la dupliquer (le MERGE veille), mais en
gaspillant une salve et en faussant les compteurs.

Plutot que d'en persister une copie, ce module le RECONSTRUIT depuis
`monitoring_predictions`, qui porte deja la meme cle `(niveau, instant_cible)`.
Le docstring de `JournalMailles` annonce d'ailleurs cette substitution
explicitement. La table reste donc l'unique source de verite, et le fichier
d'etat n'a pas a porter une liste qui grandirait sans fin.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from database.connexion import connexion, parametres
from src.data.batch_agregation import (
    TABLE_CIBLE,
    TABLE_ETAT,
    AgregateurBatch,
    Batch,
    EcrivainMonitoring,
)
from src.data.ecrivain_predictions import TABLE_PREDICTIONS, EcrivainPredictions
from src.data.injecteur_csv import CSV_DEFAUT, InjecteurCsv
from src.data.source_transactions import SourceSimulee, SourceSql
from src.demo.etat import CHEMIN_ETAT_DEFAUT, EtatInvalide, EtatScenario
from src.inference.source_activite import SourceMonitoringSql
from src.inference.types import STATUT_SERVI

logger = logging.getLogger("demo_scenario")

TABLE_RAW = "dbo.raw_transactions"

#: Identite par defaut du scenario. Distincte de `demo_p8_6a` : le flux de la
#: demonstration P8-6A reste intact et auditable.
SCENARIO_DEFAUT = "demo_scenario"

#: Profondeur d'amorcage, en jours. `jours_recommandes` de `HISTORIQUE_ML`.
AMORCAGE_JOURS = 90

#: Seuil DUR de jours observables (`HISTORIQUE_MINIMUM_JOURS`, P5-D).
AMORCAGE_MINIMUM_JOURS = 28

#: Bases sur lesquelles ce module accepte d'ecrire. Unique rempart contre un
#: `MYWAFACASH_SQL_DATABASE` mal positionne.
BASES_AUTORISEES = frozenset({"MyWafacash_Dev"})


class ScenarioInvalide(RuntimeError):
    """Operation refusee : base inattendue, etat incoherent, temps en recul."""


# ---------------------------------------------------------------------------
# Garde-fou de base
# ---------------------------------------------------------------------------


def verifier_base(attendue: str | None = None) -> str:
    """Refuse toute operation sur une base non autorisee.

    Deux controles distincts, et les deux comptent :

    - la base CONFIGUREE doit figurer dans `BASES_AUTORISEES` ;
    - `DB_NAME()` doit CONFIRMER, cote serveur, que la connexion ouverte pointe
      bien la ou la configuration le pretend. Une chaine ODBC peut etre
      redirigee (alias, `AttachDBFilename`, base par defaut du login) sans que
      la configuration s'en apercoive : seul le serveur dit la verite.

    `attendue` ajoute un troisieme controle, utilise au RESUME : la base doit
    etre celle sur laquelle le scenario a DEMARRE.
    """
    configuree = str(parametres()["base"])
    if configuree not in BASES_AUTORISEES:
        raise ScenarioInvalide(
            f"REFUS : base configuree {configuree!r} hors de la liste autorisee "
            f"{sorted(BASES_AUTORISEES)}. La demonstration est LOCALE. "
            "Verifier MYWAFACASH_SQL_DATABASE."
        )

    # La connexion n'est ouverte QU'APRES le controle du nom configure : viser
    # une base interdite ne doit pas meme etre tente. L'echec de connexion est
    # traduit en refus lisible plutot que remonte en trace pyodbc brute.
    try:
        with connexion() as conn:
            curseur = conn.cursor()
            curseur.execute("SELECT DB_NAME()")
            effective = str(curseur.fetchone()[0])
    except Exception as erreur:  # noqa: BLE001 - traduit, ne masque pas
        raise ScenarioInvalide(
            f"Connexion impossible a la base {configuree!r} : {erreur}"
        ) from erreur

    if effective != configuree:
        raise ScenarioInvalide(
            f"REFUS : la connexion ouvre {effective!r} alors que la "
            f"configuration annonce {configuree!r}. Aucune ecriture ne sera "
            "faite tant que les deux ne concordent pas."
        )
    if effective not in BASES_AUTORISEES:
        raise ScenarioInvalide(
            f"REFUS : DB_NAME() = {effective!r}, hors liste autorisee."
        )
    if attendue is not None and effective != attendue:
        raise ScenarioInvalide(
            f"REFUS : le scenario a demarre sur {attendue!r} et la base courante "
            f"est {effective!r}. Reprendre un scenario sur une autre base rendrait "
            "son watermark et ses compteurs faux."
        )
    return effective


# ---------------------------------------------------------------------------
# Rapports
# ---------------------------------------------------------------------------


@dataclass
class RapportStep:
    """Ce qu'un STEP a reellement fait. Aucune valeur n'y est estimee."""

    instant_precedent: pd.Timestamp
    instant_courant: pd.Timestamp
    injectees: int = 0
    lues_csv: int = 0
    doublons: int = 0
    batch_ok: bool = False
    batch_transactions: int = 0
    lignes_creees: int = 0
    lignes_majs: int = 0
    watermark: pd.Timestamp | None = None
    #: niveau -> nombre de produits servis. Absent = maille non declenchee.
    previsions: dict[str, int] = field(default_factory=dict)
    refus: dict[str, int] = field(default_factory=dict)
    ecrites: int = 0
    maj_predictions: int = 0
    inchangees_predictions: int = 0
    erreurs: list[str] = field(default_factory=list)
    acheve: bool = False


# ---------------------------------------------------------------------------
# Scenario
# ---------------------------------------------------------------------------


class ScenarioDemo:
    """Pilote un scenario reprenable.

    Les composants lourds (artefacts LightGBM, index CSV) sont construits
    PARESSEUSEMENT et memorises : un `status` ne doit pas payer le chargement
    des modeles, et un `run` de 100 STEP ne doit pas le payer 100 fois.
    """

    def __init__(
        self,
        chemin_etat: Path | None = None,
        predire: bool = True,
    ) -> None:
        self.chemin_etat = Path(chemin_etat) if chemin_etat else CHEMIN_ETAT_DEFAUT
        self.predire = predire
        self._etat: EtatScenario | None = None
        self._injecteur: InjecteurCsv | None = None
        self._batch: Batch | None = None
        self._source: SourceSimulee | None = None
        self._ordonnanceur = None
        self._ecrivain_predictions: EcrivainPredictions | None = None
        self._ecrivain_monitoring: EcrivainMonitoring | None = None
        #: Dernier jour CLOTURE deja servi a la maille jour. Garde-fou de cout :
        #: il evite de rejouer les trois regles a chaque STEP pour un MERGE sans
        #: effet. `None` = pas encore relu depuis SQL.
        self._dernier_jour_servi = None

    # -- etat ---------------------------------------------------------------

    @property
    def etat(self) -> EtatScenario:
        if self._etat is None:
            self._etat = EtatScenario.lire(self.chemin_etat)
        return self._etat

    def _sauver(self) -> None:
        """Ecrit l'etat. TOUJOURS appele APRES le commit SQL."""
        self.etat.ecrire(self.chemin_etat)

    # -- watermark SQL ------------------------------------------------------

    def watermark_sql(self, flux: str | None = None) -> pd.Timestamp | None:
        """Watermark REEL du flux, lu en base. Source de verite."""
        nom = flux if flux is not None else self.etat.scenario
        ecrivain = self._ecrivain_monitoring or EcrivainMonitoring()
        self._ecrivain_monitoring = ecrivain
        marque, _row = ecrivain.lire_etat(nom)
        return marque

    # -- START --------------------------------------------------------------

    def start(
        self,
        debut: pd.Timestamp,
        fin: pd.Timestamp,
        pas_minutes: int = 15,
        scenario: str = SCENARIO_DEFAUT,
        chemin_csv: Path | None = None,
        forcer: bool = False,
    ) -> EtatScenario:
        """Initialise un scenario et pose le watermark a l'instant de depart.

        Le watermark est amorce a `debut` pour la raison etablie en P8-6A : un
        flux neuf porte un watermark `None`, que la source interprete —
        correctement — par « depuis le debut des temps ». Le premier batch
        relirait donc les 8,88 M lignes de l'historique au lieu de sa tranche.
        """
        debut = pd.Timestamp(debut)
        fin = pd.Timestamp(fin)
        if fin <= debut:
            raise ScenarioInvalide(f"Fenetre vide : fin {fin} <= debut {debut}.")
        if pas_minutes <= 0:
            raise ScenarioInvalide("Le pas doit etre strictement positif.")

        base = verifier_base()

        if EtatScenario.existe(self.chemin_etat) and not forcer:
            ancien = EtatScenario.lire(self.chemin_etat)
            raise ScenarioInvalide(
                f"Un scenario {ancien.scenario!r} existe deja "
                f"({ancien.statut}, temps simule {ancien.temps_simule}). "
                "Utiliser `resume` pour le reprendre, `reset` pour l'effacer, "
                "ou `start --forcer` pour l'ecraser."
            )

        chemin = Path(chemin_csv) if chemin_csv else CSV_DEFAUT
        if not chemin.exists():
            raise ScenarioInvalide(f"CSV introuvable : {chemin}")

        # Le watermark est pose AVANT l'ecriture du fichier d'etat : si le
        # processus meurt entre les deux, on retrouve un flux amorce sans
        # scenario, ce qu'un nouveau `start` rattrape sans dommage. L'inverse
        # laisserait un scenario croyant a tort que le flux est amorce.
        ecrivain = EcrivainMonitoring()
        self._ecrivain_monitoring = ecrivain
        existant, _row = ecrivain.lire_etat(scenario)
        if existant is None:
            ecrivain.ecrire_etat(scenario, debut, 0, 0)
            logger.info(
                "Watermark du flux %r amorce a %s : l'historique anterieur est "
                "considere comme deja traite.",
                scenario,
                debut,
            )
        elif existant != debut:
            if not forcer:
                raise ScenarioInvalide(
                    f"Le flux {scenario!r} porte deja un watermark a {existant}, "
                    f"different du depart demande ({debut}). Un `reset` remet le "
                    "flux a zero ; `--forcer` passe outre."
                )
            # `--forcer` REPOSE le watermark, il ne se contente pas de taire le
            # refus. Sans cette ecriture, `start` rendait la main sur un flux
            # reste a l'ancienne borne — ou, apres un `reset`, sans borne du
            # tout : le premier batch lisait alors `]None, T]`, c'est-a-dire
            # l'historique entier au lieu de sa tranche.
            ecrivain.ecrire_etat(scenario, debut, 0, 0)
            logger.warning(
                "Watermark du flux %r REPOSE de %s a %s (--forcer).",
                scenario,
                existant,
                debut,
            )

        # FILET DE SECURITE. Les trois branches ci-dessus sont censees laisser
        # le flux amorce a `debut` ; on le CONSTATE en base plutot que de le
        # supposer. Un `start` qui rend la main sans watermark est le pire des
        # etats : il ne signale rien, et c'est le batch qui paie l'addition en
        # relisant tout l'historique.
        #
        # La comparaison tolere l'arrondi a la SECONDE, et rien de plus :
        # `watermark_date_op` est un `datetime2(0)`, donc un `debut` porteur de
        # fractions de seconde ne peut pas se relire a l'identique. Exiger
        # l'egalite stricte ferait echouer un amorcage pourtant reussi.
        verifie, _row = ecrivain.lire_etat(scenario)
        if verifie is None or verifie != debut.floor("s"):
            raise ScenarioInvalide(
                f"REFUS : le watermark du flux {scenario!r} n'a pas ete pose a "
                f"{debut} (relu en base : {verifie}). Le batch lirait "
                "]None, T] et relirait tout l'historique au lieu de sa tranche. "
                "Le scenario ne demarre pas dans cet etat."
            )

        self._etat = EtatScenario(
            scenario=scenario,
            debut=debut,
            fin=fin,
            pas_minutes=int(pas_minutes),
            temps_simule=debut,
            dernier_instant_injecte=None,
            watermark=self.watermark_sql(scenario),
            base=base,
            statut="STARTED",
            csv=str(chemin),
        )
        self._sauver()
        return self._etat

    # -- amorcage -----------------------------------------------------------

    def verifier_amorcage(self, jours: int = AMORCAGE_JOURS) -> dict:
        """Constate que l'historique d'amorcage est present. Ne charge rien."""
        debut = self.etat.debut
        borne_basse = (debut - pd.Timedelta(days=jours)).normalize()
        with connexion() as conn:
            curseur = conn.cursor()
            curseur.execute(
                f"SELECT COUNT_BIG(*), MIN(MN_date_op), MAX(MN_date_op), "
                f"COUNT(DISTINCT CAST(MN_date_op AS date)) FROM {TABLE_RAW} "
                "WHERE MN_date_op > ? AND MN_date_op <= ?",
                (borne_basse.to_pydatetime(), debut.to_pydatetime()),
            )
            lignes, mini, maxi, jours_distincts = curseur.fetchone()
        return {
            "transactions": int(lignes or 0),
            "premiere": pd.Timestamp(mini) if mini else None,
            "derniere": pd.Timestamp(maxi) if maxi else None,
            "jours_couverts": int(jours_distincts or 0),
            "suffisant": int(jours_distincts or 0) >= AMORCAGE_MINIMUM_JOURS,
        }

    # -- machinerie ---------------------------------------------------------

    def _journal_depuis_sql(self):
        """Reconstruit `JournalMailles` depuis `monitoring_predictions`.

        Evite de re-servir une maille deja persistee apres un redemarrage du
        processus. La table porte deja la cle `(niveau, instant_cible)` ; aucune
        memoire parallele n'est donc necessaire.

        `heure_debut` EST l'instant cible de la maille : c'est la colonne que
        `resultats_en_lignes` remplit depuis `ResultatPrevision.heure_debut`, et
        la meme que l'ordonnanceur compare a son watermark.
        """
        from src.inference.ordonnanceur import JournalMailles

        journal = JournalMailles()
        etat = self.etat
        with connexion() as conn:
            curseur = conn.cursor()
            curseur.execute(
                f"SELECT DISTINCT niveau_agregation, heure_debut "
                f"FROM {TABLE_PREDICTIONS} "
                "WHERE date_plage BETWEEN ? AND ? AND heure_debut IS NOT NULL",
                (
                    etat.debut.normalize().to_pydatetime().date(),
                    etat.fin.normalize().to_pydatetime().date(),
                ),
            )
            lignes = curseur.fetchall()
        for niveau, heure_debut in lignes:
            journal.marquer(str(niveau), pd.Timestamp(heure_debut))
        if lignes:
            logger.info(
                "Journal des mailles reconstruit depuis SQL : %d maille(s) "
                "deja servie(s), elles ne seront pas re-servies.",
                len(lignes),
            )
        return journal

    def _dernier_jour_jour_servi_sql(self):
        """Derniere journee JOUR deja predite, relue depuis SQL.

        Meme doctrine que `_journal_depuis_sql` : la table porte deja
        l'information, aucune memoire parallele n'est persistee. Mais la cle
        n'est pas la meme — les lignes `jour` ont `heure_debut = NULL`, donc
        `JournalMailles` (qui filtre sur `heure_debut IS NOT NULL`) ne les voit
        structurellement pas. Leur identite est `date_plage`, et c'est elle qui
        est relue ici.

        La borne est relue sur les seules journees que le scenario peut avoir
        servies, `date_plage <= fin`. Sans ce bornage, une ligne ecrite a la
        main par le CLI (`prevoir_jour.py --date`) sur une date lointaine
        ferait croire au garde-fou que tout est deja servi, et la demo
        n'emettrait plus AUCUNE prevision jour — un saut silencieux, exactement
        la panne que cette correction supprime.
        """
        with connexion() as conn:
            curseur = conn.cursor()
            curseur.execute(
                f"SELECT MAX(date_plage) FROM {TABLE_PREDICTIONS} "
                "WHERE niveau_agregation = 'jour' AND date_plage <= ?",
                (self.etat.fin.normalize().to_pydatetime().date(),),
            )
            ligne = curseur.fetchone()
        if ligne is None or ligne[0] is None:
            return None
        # La ligne persistee porte le jour PREDIT ; le garde-fou raisonne sur le
        # dernier jour CLOTURE, son antecedent d'exactement un jour.
        return pd.Timestamp(ligne[0]).normalize() - pd.Timedelta(days=1)

    def _prevoir_jour_si_cloture(self, rapport: RapportStep, instant) -> None:
        """Sert la maille JOUR quand — et seulement quand — un jour vient de clôturer.

        L'ordonnanceur de P8-3 refuse la maille `jour` par conception : les trois
        regles gelees de Classe 2 ne se declenchent pas sur un watermark
        intra-journalier mais sur une CLOTURE de journee. C'est cette seconde
        cadence, et elle seule, qui est implementee ici.

        Rien n'est recalcule : la clôture est tranchee par
        `_dernier_jour_cloture` (donc par `est_traitee`), et la prevision par
        `scripts.prevoir_jour.prevoir`. Aucune formule metier ne descend dans ce
        module.

        Le flux est passe EXPLICITEMENT. `prevoir()` laisse sinon
        `flux_batch()` lire `MYWAFACASH_BATCH_FLUX`, qui n'a aucune raison de
        designer le scenario en cours : `batch_agregation_etat` porte plusieurs
        flux aux watermarks divergents, et la journee serait declaree clôturee
        sur la foi de l'un d'eux.
        """
        if self._ecrivain_predictions is None:
            return

        from src.api.service_activite import watermark_batch
        from src.inference.historique_jour import _dernier_jour_cloture

        etat = self.etat
        try:
            watermark = watermark_batch(flux=etat.scenario)
            dernier_clos = _dernier_jour_cloture(watermark)
            if dernier_clos is None:
                # Watermark absent, ou trop ancien pour clôturer quoi que ce
                # soit. On ne fabrique aucune date pour compenser.
                return

            if self._dernier_jour_servi is None:
                self._dernier_jour_servi = self._dernier_jour_jour_servi_sql()
            if (
                self._dernier_jour_servi is not None
                and dernier_clos <= self._dernier_jour_servi
            ):
                # Aucune journee nouvellement clôturee. Le garde-fou evite de
                # reconstruire l'historique dense et de rejouer les trois regles
                # a chaque STEP pour un MERGE sans effet.
                return

            # Rattrapage : SEULE la journee la plus recemment clôturee est
            # servie. Prevoir apres coup les journees intermediaires produirait
            # des valeurs retrospectives que personne n'a servies en temps reel,
            # sur une grille dense arretee au watermark d'AUJOURD'HUI et non au
            # leur. Le saut est une decision, pas un oubli.
            cible = dernier_clos + pd.Timedelta(days=1)

            from scripts.prevoir_jour import prevoir

            resultats, _densification, cible = prevoir(
                source=SourceMonitoringSql(),
                date_cible=cible,
                flux=etat.scenario,
            )

            # Les refus sont persistes AVEC leur statut et `prediction = NULL`.
            # `resultats_en_lignes` s'en charge ; aucun statut n'est converti en
            # 0, ce qui ferait passer une ignorance pour une mesure.
            ecriture = self._ecrivain_predictions.ecrire(resultats)
            self._dernier_jour_servi = dernier_clos

            servis = sum(1 for r in resultats if r.statut == STATUT_SERVI)
            rapport.previsions["jour"] = servis
            rapport.refus["jour"] = len(resultats) - servis
            rapport.ecrites += ecriture.inserees
            rapport.maj_predictions += ecriture.mises_a_jour
            rapport.inchangees_predictions += ecriture.inchangees
            logger.info(
                "Maille JOUR servie : jour clôture %s, jour prevu %s, "
                "%d resultat(s) dont %d servi(s).",
                dernier_clos.date(),
                pd.Timestamp(cible).date(),
                len(resultats),
                servis,
            )
        except Exception as erreur:  # noqa: BLE001 - journalise, ne masque pas
            # Les previsions 15min/heure sont DEJA commitees a ce stade. Une
            # defaillance de la maille jour ne doit pas les defaire.
            message = f"{instant} : maille jour — {erreur}"
            rapport.erreurs.append(message)
            etat.erreurs.append(message)
            logger.error(message)

    def _preparer(self) -> None:
        """Construit les composants une seule fois, a la premiere utilisation."""
        if self._injecteur is not None:
            return
        etat = self.etat

        self._ecrivain_monitoring = self._ecrivain_monitoring or EcrivainMonitoring()
        # `SourceSql` lit la table reelle ; `SourceSimulee` la borne au temps
        # simule. La double barriere est voulue : la table ne contient deja que
        # le passe (l'injecteur s'en charge), et la source refuse EN PLUS de
        # lire au-dela de T. Si l'une cedait, l'autre tiendrait.
        self._source = SourceSimulee(SourceSql(), temps_simule=etat.temps_simule)
        self._batch = Batch(
            self._source,
            AgregateurBatch(),
            self._ecrivain_monitoring,
            flux=etat.scenario,
        )

        if self.predire:
            from src.inference.ordonnanceur import (
                Ordonnanceur,
                lecteur_watermark_batch_sql,
            )
            from src.inference.predictor import Predicteur
            from src.inference.source_activite import SourceMonitoringSql

            self._ordonnanceur = Ordonnanceur(
                SourceMonitoringSql(),
                Predicteur(),
                journal=self._journal_depuis_sql(),
                # Le flux du scenario, EXPLICITEMENT. L'ordonnanceur borne son
                # watermark de donnees par ce que le batch a reellement traite
                # (voir l'en-tete de `ordonnanceur`), et le batch de la demo
                # ecrit sur `etat.scenario` — pas sur le flux par defaut de
                # l'API. Le laisser deduire de `MYWAFACASH_BATCH_FLUX` ferait
                # lire l'etat d'un AUTRE flux, donc borner sur une valeur sans
                # rapport avec la demo en cours.
                lecteur_watermark_batch=lecteur_watermark_batch_sql(etat.scenario),
            )
            self._ecrivain_predictions = EcrivainPredictions()

        injecteur = InjecteurCsv(
            chemin_csv=Path(etat.csv) if etat.csv else CSV_DEFAUT,
            batch_id=etat.scenario,
        )
        # LE POINT DE REPRISE. `ouvrir` fixe la borne BASSE, exclue, de la
        # prochaine tranche. La positionner au temps simule RELU garantit que
        # les transactions deja injectees ne sont pas relues : le curseur CSV
        # est ainsi reconstruit a l'identique, sans avoir eu a persister une
        # position en octets — qui aurait ete invalidee par tout changement du
        # fichier.
        injecteur.ouvrir(etat.temps_simule)
        self._injecteur = injecteur

    def fermer(self) -> None:
        if self._injecteur is not None:
            self._injecteur.fermer()
            self._injecteur = None

    def __enter__(self) -> "ScenarioDemo":
        return self

    def __exit__(self, *_exc) -> None:
        self.fermer()

    # -- STEP ---------------------------------------------------------------

    def step(self) -> RapportStep:
        """Avance d'EXACTEMENT un pas de temps simule.

        L'ordre est celui de la production, et il n'est pas negociable : on
        n'agrege que ce qui est en base, et on ne predit que ce qui est agrege.

            1. injecter ]T, T+pas]      2. batch jusqu'a T+pas
            3. ordonnancer              4. ecrire     5. sauver l'etat

        L'etat n'est ecrit qu'a la toute fin, apres les commits SQL.
        """
        etat = self.etat
        if etat.acheve:
            rapport = RapportStep(etat.temps_simule, etat.temps_simule, acheve=True)
            if etat.statut != "FINISHED":
                etat.statut = "FINISHED"
                self._sauver()
            return rapport

        verifier_base(etat.base or None)
        self._preparer()

        precedent = etat.temps_simule
        instant = etat.prochain_instant()
        if instant <= precedent:
            raise ScenarioInvalide(
                f"Pas nul ou negatif : {precedent} -> {instant}. Le temps simule "
                "avance, il ne recule jamais."
            )

        rapport = RapportStep(instant_precedent=precedent, instant_courant=instant)

        # --- 1. arrivee des transactions --------------------------------
        injection = self._injecteur.injecter_jusqu_a(instant)
        rapport.lues_csv = injection.lues
        rapport.injectees = injection.inserees
        rapport.doublons = injection.doublons
        etat.dernier_instant_injecte = instant

        # --- 2. batch ----------------------------------------------------
        self._source.avancer_a(instant)
        batch = self._batch.executer(instant)
        rapport.batch_ok = True
        rapport.batch_transactions = batch.transactions_lues
        rapport.lignes_creees = batch.lignes_inserees
        rapport.lignes_majs = batch.lignes_mises_a_jour

        # --- 3. ordonnancement -------------------------------------------
        if self._ordonnanceur is not None:
            ordonnancement = self._ordonnanceur.executer()
            for declenchement in ordonnancement.declenchements:
                if not declenchement.declenche:
                    continue
                rapport.previsions[declenchement.niveau] = len(declenchement.servis)
                rapport.refus[declenchement.niveau] = len(declenchement.refuses)

            # --- 4. ecriture ---------------------------------------------
            if ordonnancement.resultats and self._ecrivain_predictions is not None:
                try:
                    ecriture = self._ecrivain_predictions.ecrire(
                        list(ordonnancement.resultats)
                    )
                    rapport.ecrites = ecriture.inserees
                    rapport.maj_predictions = ecriture.mises_a_jour
                    rapport.inchangees_predictions = ecriture.inchangees
                except Exception as erreur:  # noqa: BLE001 - journalise, ne masque pas
                    message = f"{instant} : ecriture previsions — {erreur}"
                    rapport.erreurs.append(message)
                    etat.erreurs.append(message)
                    logger.error(message)

        # --- 4-bis. maille JOUR, sur clôture de journee --------------------
        # APRES 15min/heure, et volontairement isolee : une erreur ici ne doit
        # pas defaire des previsions cadencees deja commitees.
        self._prevoir_jour_si_cloture(rapport, instant)

        # --- 5. etat, APRES les commits SQL -------------------------------
        rapport.watermark = self.watermark_sql()
        etat.temps_simule = instant
        etat.watermark = rapport.watermark
        etat.cycles += 1
        etat.transactions_injectees += rapport.injectees
        etat.predictions_produites += rapport.ecrites
        etat.statut = "FINISHED" if etat.acheve else "STARTED"
        rapport.acheve = etat.acheve
        self._sauver()
        return rapport

    # -- RUN ----------------------------------------------------------------

    def run(
        self,
        jusqu_a: pd.Timestamp | None = None,
        max_pas: int | None = None,
        duree_minutes: int | None = None,
        rappel=None,
    ) -> list[RapportStep]:
        """Enchaine des STEP jusqu'a une borne. Chaque pas reste reprenable.

        Trois arrets possibles, et le PLUS PROCHE l'emporte : `jusqu_a`,
        `duree_minutes` (comptee depuis le temps simule courant) et `max_pas`.
        La fin de fenetre du scenario les plafonne tous.

        Ctrl-C n'est pas une perte : l'etat ayant ete sauve a la fin de chaque
        STEP, l'interruption equivaut a un PAUSE au dernier pas complet.
        """
        etat = self.etat
        borne = etat.fin
        if jusqu_a is not None:
            borne = min(borne, pd.Timestamp(jusqu_a))
        if duree_minutes is not None:
            borne = min(borne, etat.temps_simule + pd.Timedelta(minutes=duree_minutes))

        rapports: list[RapportStep] = []
        try:
            while etat.temps_simule < borne:
                if max_pas is not None and len(rapports) >= max_pas:
                    break
                rapport = self.step()
                if rapport.acheve and rapport.injectees == 0 and not rapport.batch_ok:
                    break
                rapports.append(rapport)
                if rappel is not None:
                    rappel(rapport)
        except KeyboardInterrupt:
            logger.warning(
                "Interruption : l'etat du dernier pas complet est sauve. "
                "`resume` reprendra a %s.",
                etat.temps_simule,
            )
            self.pause()
        return rapports

    # -- PAUSE / RESUME -----------------------------------------------------

    def pause(self) -> EtatScenario:
        """Marque le scenario PAUSED et ferme le fichier CSV.

        Rien d'autre n'est necessaire : chaque STEP a deja sauve sa position.
        PAUSE ne fait donc que rendre l'intention explicite.
        """
        etat = self.etat
        if etat.statut != "FINISHED":
            etat.statut = "PAUSED"
        self._sauver()
        self.fermer()
        return etat

    def resume(self) -> EtatScenario:
        """Reprend au dernier etat sauve, APRES rapprochement avec SQL.

        LE CONTROLE QUI COMPTE
        ----------------------
        Le watermark du fichier est confronte a celui de la base. Trois cas :

        - EGAUX : reprise nominale ;
        - SQL en AVANCE : la base a ete alimentee par autre chose que ce
          scenario (un autre processus, une demo concurrente). Reprendre
          reinjecterait un passe deja agrege sous un watermark plus haut, ce que
          le batch refuserait de toute facon. On refuse ici, avec un message
          qui nomme la cause ;
        - SQL en RETARD ou ABSENT : le flux a ete efface (reset de base,
          suppression manuelle) alors que le fichier d'etat a survecu. Reprendre
          ferait relire tout l'historique par le batch. On refuse.

        Dans tous les cas de divergence, le scenario s'ARRETE au lieu de
        choisir. C'est la raison d'etre de la copie du watermark dans le
        fichier : servir de temoin, pas d'autorite.
        """
        etat = self.etat
        if etat.statut == "FINISHED":
            logger.warning(
                "Scenario deja acheve (temps simule %s = fin). Rien a reprendre.",
                etat.temps_simule,
            )
            return etat

        verifier_base(etat.base or None)

        marque_sql = self.watermark_sql()
        if marque_sql is None:
            raise ScenarioInvalide(
                f"REFUS : le flux {etat.scenario!r} n'a plus de watermark en base, "
                f"alors que l'etat local en annonce un a {etat.watermark}. La base "
                "a probablement ete reinitialisee sans le fichier d'etat. "
                "Relancer un `start`, ou supprimer demo_state.json."
            )
        if etat.watermark is not None and marque_sql != etat.watermark:
            sens = "en avance sur" if marque_sql > etat.watermark else "en retard sur"
            raise ScenarioInvalide(
                f"REFUS : watermark SQL {marque_sql} {sens} l'etat local "
                f"{etat.watermark} pour le flux {etat.scenario!r}. Le scenario ne "
                "choisit pas entre deux verites divergentes. Verifier qu'aucun "
                "autre processus n'ecrit sur ce flux, puis `reset` si besoin."
            )

        etat.statut = "STARTED"
        self._sauver()
        logger.info(
            "Reprise du scenario %r a %s (watermark %s, confirme en base).",
            etat.scenario,
            etat.temps_simule,
            marque_sql,
        )
        return etat

    # -- STATUS -------------------------------------------------------------

    def status(self) -> dict:
        """Etat COMPLET, croisant le fichier et des comptages SQL reels.

        Aucun chiffre n'est repris du fichier quand la base peut le donner :
        c'est ce qui fait de `status` un controle, et non un echo.
        """
        etat = self.etat
        # Meme controle qu'ailleurs : `status` lit, mais il lit pour rendre
        # compte, et rendre compte d'une base non autorisee n'aurait pas de sens.
        base_effective = verifier_base(etat.base or None)
        jour_debut = etat.debut.normalize().to_pydatetime().date()
        jour_fin = etat.fin.normalize().to_pydatetime().date()

        with connexion() as conn:
            curseur = conn.cursor()

            curseur.execute(
                f"SELECT COUNT_BIG(*), MAX(MN_date_op) FROM {TABLE_RAW} "
                "WHERE _batch_id = ?",
                (etat.scenario,),
            )
            raw_n, raw_max = curseur.fetchone()

            curseur.execute(
                f"SELECT COUNT_BIG(*) FROM {TABLE_CIBLE} "
                "WHERE date_plage BETWEEN ? AND ?",
                (jour_debut, jour_fin),
            )
            monitoring = curseur.fetchone()[0]

            curseur.execute(
                f"SELECT COUNT_BIG(*) FROM {TABLE_PREDICTIONS} "
                "WHERE date_plage BETWEEN ? AND ?",
                (jour_debut, jour_fin),
            )
            predictions = curseur.fetchone()[0]

            curseur.execute(
                f"SELECT niveau_agregation, COUNT_BIG(*), MAX(heure_debut) "
                f"FROM {TABLE_PREDICTIONS} WHERE date_plage BETWEEN ? AND ? "
                "GROUP BY niveau_agregation",
                (jour_debut, jour_fin),
            )
            par_niveau = {
                str(n): {"lignes": int(c), "dernier": pd.Timestamp(m) if m else None}
                for n, c, m in curseur.fetchall()
            }

            curseur.execute(
                f"SELECT watermark_date_op, batchs_executes, transactions_lues "
                f"FROM {TABLE_ETAT} WHERE flux = ?",
                (etat.scenario,),
            )
            ligne = curseur.fetchone()

        watermark_sql = pd.Timestamp(ligne[0]) if ligne and ligne[0] else None
        return {
            "scenario": etat.scenario,
            "statut": etat.statut,
            "base_configuree": str(parametres()["base"]),
            "base_effective": base_effective,
            "base_scenario": etat.base,
            "csv": etat.csv,
            "fenetre": (etat.debut, etat.fin),
            "pas_minutes": etat.pas_minutes,
            "temps_simule": etat.temps_simule,
            "prochain_instant": None if etat.acheve else etat.prochain_instant(),
            "dernier_instant_injecte": etat.dernier_instant_injecte,
            "curseur_csv": etat.temps_simule,
            "watermark_etat": etat.watermark,
            "watermark_sql": watermark_sql,
            "watermark_concorde": watermark_sql == etat.watermark,
            "batchs_executes": int(ligne[1]) if ligne else 0,
            "cycles": etat.cycles,
            "transactions_injectees_etat": etat.transactions_injectees,
            "transactions_injectees_sql": int(raw_n or 0),
            "derniere_transaction_sql": pd.Timestamp(raw_max) if raw_max else None,
            "monitoring_lignes": int(monitoring or 0),
            "predictions_lignes": int(predictions or 0),
            "predictions_par_niveau": par_niveau,
            "acheve": etat.acheve,
            "erreurs": list(etat.erreurs),
            "chemin_etat": str(self.chemin_etat),
        }

    # -- RESET --------------------------------------------------------------

    def plan_reset(self) -> dict:
        """Ce qu'un RESET supprimerait. N'ECRIT RIEN.

        Toujours execute avant la suppression, et affiche a l'operateur. Le
        scenario doit pouvoir NOMMER ce qu'il s'autorise a effacer avant de le
        faire.

        LES BORNES, ET POURQUOI ELLES SONT CE QU'ELLES SONT
        ---------------------------------------------------
        `raw_transactions` : borne DOUBLE — le `_batch_id` du scenario ET la
        fenetre `]debut, fin]`. La borne basse est STRICTE, donc l'historique
        d'amorcage (anterieur ou egal a `debut`) est hors de portee. Le
        `_batch_id` garantit en outre qu'aucune ligne chargee par P8-0 n'est
        touchee, meme a l'interieur de la fenetre.

        `monitoring_activite_produits` et `monitoring_predictions` : bornes sur
        `date_plage` dans `[debut, fin]`. Ces tables n'ont pas de `_batch_id` ;
        la fenetre du scenario est donc la seule borne disponible, et c'est
        celle qui a ete validee.
        """
        etat = self.etat
        verifier_base(etat.base or None)
        jour_debut = etat.debut.normalize().to_pydatetime().date()
        jour_fin = etat.fin.normalize().to_pydatetime().date()

        with connexion() as conn:
            curseur = conn.cursor()
            curseur.execute("SELECT DB_NAME(), @@SERVERNAME")
            base_effective, serveur = curseur.fetchone()

            curseur.execute(
                f"SELECT COUNT_BIG(*) FROM {TABLE_RAW} "
                "WHERE _batch_id = ? AND MN_date_op > ? AND MN_date_op <= ?",
                (
                    etat.scenario,
                    etat.debut.to_pydatetime(),
                    etat.fin.to_pydatetime(),
                ),
            )
            raw = curseur.fetchone()[0]

            # Controle de non-erosion : ce que le DELETE NE touchera PAS.
            curseur.execute(
                f"SELECT COUNT_BIG(*) FROM {TABLE_RAW} WHERE MN_date_op <= ?",
                (etat.debut.to_pydatetime(),),
            )
            amorcage_protege = curseur.fetchone()[0]

            curseur.execute(
                f"SELECT COUNT_BIG(*) FROM {TABLE_CIBLE} "
                "WHERE date_plage BETWEEN ? AND ?",
                (jour_debut, jour_fin),
            )
            monitoring = curseur.fetchone()[0]

            curseur.execute(
                f"SELECT COUNT_BIG(*) FROM {TABLE_PREDICTIONS} "
                "WHERE date_plage BETWEEN ? AND ?",
                (jour_debut, jour_fin),
            )
            predictions = curseur.fetchone()[0]

            curseur.execute(
                f"SELECT COUNT_BIG(*) FROM {TABLE_ETAT} WHERE flux = ?",
                (etat.scenario,),
            )
            watermark = curseur.fetchone()[0]

        return {
            "serveur": str(serveur),
            "base": str(base_effective),
            "scenario": etat.scenario,
            "fenetre": (etat.debut, etat.fin),
            "cibles": [
                {
                    "table": TABLE_RAW,
                    "lignes": int(raw),
                    "borne": f"_batch_id = {etat.scenario!r} "
                    f"AND MN_date_op > {etat.debut} AND <= {etat.fin}",
                },
                {
                    "table": TABLE_CIBLE,
                    "lignes": int(monitoring),
                    "borne": f"date_plage BETWEEN {jour_debut} AND {jour_fin}",
                },
                {
                    "table": TABLE_PREDICTIONS,
                    "lignes": int(predictions),
                    "borne": f"date_plage BETWEEN {jour_debut} AND {jour_fin}",
                },
                {
                    "table": TABLE_ETAT,
                    "lignes": int(watermark),
                    "borne": f"flux = {etat.scenario!r}",
                },
            ],
            "amorcage_protege": int(amorcage_protege),
        }

    def reset(self, confirme: bool = False, garder_etat: bool = False) -> dict:
        """Remet le SEUL perimetre du scenario a son etat initial.

        Aucun `DROP`, aucun `TRUNCATE`, aucune suppression non bornee : quatre
        `DELETE` dont chaque clause `WHERE` est etablie par `plan_reset`.
        """
        etat = self.etat
        verifier_base(etat.base or None)
        plan = self.plan_reset()
        if not confirme:
            raise ScenarioInvalide(
                "REFUS : reset efface des lignes. Confirmer avec --oui-effacer."
            )

        jour_debut = etat.debut.normalize().to_pydatetime().date()
        jour_fin = etat.fin.normalize().to_pydatetime().date()
        supprimees: dict[str, int] = {}

        with connexion() as conn:
            curseur = conn.cursor()

            curseur.execute(
                f"DELETE FROM {TABLE_PREDICTIONS} WHERE date_plage BETWEEN ? AND ?",
                (jour_debut, jour_fin),
            )
            supprimees[TABLE_PREDICTIONS] = max(curseur.rowcount, 0)

            curseur.execute(
                f"DELETE FROM {TABLE_CIBLE} WHERE date_plage BETWEEN ? AND ?",
                (jour_debut, jour_fin),
            )
            supprimees[TABLE_CIBLE] = max(curseur.rowcount, 0)

            curseur.execute(
                f"DELETE FROM {TABLE_RAW} "
                "WHERE _batch_id = ? AND MN_date_op > ? AND MN_date_op <= ?",
                (
                    etat.scenario,
                    etat.debut.to_pydatetime(),
                    etat.fin.to_pydatetime(),
                ),
            )
            supprimees[TABLE_RAW] = max(curseur.rowcount, 0)

            curseur.execute(
                f"DELETE FROM {TABLE_ETAT} WHERE flux = ?", (etat.scenario,)
            )
            supprimees[TABLE_ETAT] = max(curseur.rowcount, 0)

            conn.commit()

        self.fermer()
        if not garder_etat:
            chemin = Path(self.chemin_etat)
            if chemin.exists():
                chemin.unlink()
            self._etat = None
        else:
            etat.temps_simule = etat.debut
            etat.dernier_instant_injecte = None
            etat.watermark = None
            etat.cycles = 0
            etat.transactions_injectees = 0
            etat.predictions_produites = 0
            etat.erreurs = []
            etat.statut = "PAUSED"
            self._sauver()

        logger.warning(
            "RESET du scenario %r sur %s : %s. Historique d'amorcage INTACT "
            "(%d lignes anterieures a %s, hors de portee du DELETE).",
            plan["scenario"],
            plan["base"],
            ", ".join(f"{t} {n}" for t, n in supprimees.items()),
            plan["amorcage_protege"],
            etat.debut,
        )
        return {"plan": plan, "supprimees": supprimees}
