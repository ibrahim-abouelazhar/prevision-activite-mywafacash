"""Worker d'agregation TEMPS REEL V1 (etape 6).

    toutes les 2 minutes, sur une GRILLE fixe
              -> T = horloge locale naive, tronquee a la seconde
              -> verrou sp_getapplock, nomme sur le flux
              -> executer_temps_reel(T, ecrivain, flux, fenetre)
              -> succes : la couverture est publiee par le cycle lui-meme
              -> echec  : ecrire_echec_temps_reel, puis cycle suivant

C'est le PREMIER processus long-vivant du projet hors serveur Flask. Tout ce
qui tournait en boucle jusqu'ici — `demo_scenario`, `simuler_pipeline` — etait
pilote par un operateur, un pas a la fois.

UN WORKER MINCE, ET RIEN D'AUTRE
--------------------------------
Ce module ne lit aucune transaction, n'agrege rien, ne recalcule rien et
n'emet aucun `MERGE` d'agregats. Il n'y a toujours qu'une seule agregation
(`AgregateurBatch`) et qu'une seule ecriture (`EcrivainMonitoring`) dans le
projet. Ce qui vit ici est le CADENCEMENT, et la conduite a tenir quand un
cycle echoue.

Corollaire, verifiable en lisant les imports : ni `Batch`, ni `SourceSql`, ni
`AgregateurBatch`, ni `batch_agregation_etat`, ni `_row_id`, ni le moindre
watermark n'apparaissent dans ce fichier.

LA GRILLE, PAS LE DELAI
-----------------------
La forme naive — `cycle` puis `sleep(120)` — fait DERIVER les instants : chaque
cycle decale le suivant de sa propre duree. A 6 secondes de cycle moyen, la
derive atteint 40 minutes sur une journee, et les `T` cessent d'etre lisibles.

La grille est donc absolue :

    prochaine = prochaine + intervalle
    attendre(max(0, prochaine - maintenant))

d'ou des cycles a 10:00, 10:02, 10:04 quelle que soit leur duree.

UN CYCLE TROP LONG SAUTE DES ECHEANCES, IL NE LES RATTRAPE PAS
--------------------------------------------------------------
Un cycle commence a 10:00 et fini a 10:02:30 a manque l'echeance de 10:02. Le
worker ne l'enchaine PAS immediatement — sur une base durablement lente, il
tournerait a 100 % sans jamais rattraper, aggravant la cause. Il ne rejoue pas
non plus les echeances manquees : la fenetre etant `[T - 30 min, T[`, un cycle
saute est INTEGRALEMENT recouvert par le suivant tant que le retard reste sous
30 minutes. Rien n'est perdu ; rejouer reecrirait les memes valeurs absolues.

Les echeances manquees sont donc sautees, et leur nombre journalise en
WARNING : c'est le signal precoce que la duree de cycle approche l'intervalle.

L'ECRIVAIN EST OBLIGATOIRE
--------------------------
`executer_temps_reel(T)` appele sans ecrivain tourne en DRY-RUN silencieux :
aucun `MERGE`, aucune couverture publiee, et AUCUNE exception. Un worker ecrit
naivement tournerait ainsi des jours sans rien ecrire et sans rien signaler.
Ce module construit donc explicitement `EcrivainMonitoring`, ne rend le dry-run
accessible que par un `dry_run=True` demande, et journalise une ERREUR si un
cycle non-dry-run revient sans couverture publiee.

LA PREDICTION SUIT L'AGREGATION, ET NE LA COMMANDE PAS (etape 4)
----------------------------------------------------------------
Un cycle REUSSI qui a publie sa couverture enchaine, SOUS LE MEME VERROU :

    Ordonnanceur.executer()  ->  persister_rapport(...)  ->  monitoring_predictions

L'ordre n'est pas negociable. L'ordonnanceur borne son instant cible par la
couverture que le batch a PROUVEE, et c'est cette meme borne qui densifie le
bord droit de l'historique (correction C9, commit c60bb5f). L'appeler avant la
publication lui ferait lire la couverture du cycle PRECEDENT : il predirait un
creneau en arriere, ou refuserait un creneau deja servi.

Deux chemins d'erreur INDEPENDANTS, et deux `try` distincts pour cela :

- l'agregation echoue   -> cycle en erreur, couverture non avancee, AUCUNE
                           prediction tentee ;
- la prediction echoue  -> le cycle d'agregation reste REUSSI, la couverture
                           publiee n'est pas annulee, rien n'est rejoue.

Un `try` unique aurait fait d'un modele illisible ou d'une table de predictions
verrouillee une panne d'agregation : le flux serait passe `statut='erreur'`, et
le dashboard aurait cesse d'avancer pour une raison qui ne le concerne pas.

Le worker ORCHESTRE, et c'est tout : l'ordonnanceur decide quelles mailles
servir (via son `JournalMailles`), le predicteur predit, `EcrivainPredictions`
persiste. Aucune de ces trois decisions n'est dupliquee ici — en particulier,
aucun `if nouvelle_maille` : ce serait une seconde verite sur « faut-il
predire », qui divergerait de celle de l'ordonnanceur.

LES OBJETS DE PREDICTION SONT CONSTRUITS UNE FOIS
-------------------------------------------------
`Predicteur` porte le cache des modeles LightGBM et des grilles preparees ; le
reconstruire a chaque cycle rechargerait les modeles toutes les deux minutes et
jetterait le cache a chaque fois. Ils sont donc bati au CONSTRUCTEUR, une fois
pour la vie du processus, et reutilises.

L'ACTIVATION EST DEMANDEE, JAMAIS DEDUITE
-----------------------------------------
`prediction_activee=None` (le defaut) signifie AUTO : active si un ordonnanceur
est injecte, inerte sinon. Un defaut a `True` ferait predire — donc ouvrir des
connexions et charger des modeles — tout appelant construit avant l'etape 4 qui
n'en demande rien. Le CLI, lui, l'active EXPLICITEMENT : c'est au niveau du
processus de production que « normal = agregation + prediction ».

PREDIRE EXIGE DE DECLARER L'ARCHITECTURE
----------------------------------------
Des lors que la prediction est active ET que le worker batit lui-meme sa
chaine, `MYWAFACASH_BATCH_ARCHITECTURE=temps_reel` est REQUISE dans CE
processus, et son absence arrete le demarrage (voir
`exiger_architecture_temps_reel`). La raison tient en une ligne : c'est cette
variable qui decide dans quelle table d'etat l'ordonnanceur ira chercher sa
borne, et le worker n'en alimente qu'une seule.

Le controle ne s'applique NI a `--sans-prediction`, NI a `--dry-run` — tous
deux mettent `prediction_activee` a False avant d'y arriver — NI a un
ordonnanceur injecte, qui porte deja son propre lecteur de watermark.

LE FLUX EST OBLIGATOIRE
-----------------------
`flux_batch()` retombe sur `demo_p8_6a`. Un worker de production qui laisserait
jouer ce defaut ecrirait sa couverture sur le flux de demonstration — sans
erreur, et le dashboard bornerait ses series sur une couverture sans rapport.
Le flux est donc un parametre REQUIS, transmis explicitement a chaque cycle, et
`demo_p8_6a` est refuse sauf demande expresse. `flux_batch()` n'est pas touche.

Il l'est doublement depuis l'etape 4 : l'ordonnanceur construit ici recoit
`lecteur_watermark_batch_sql(self._flux)`, et non le lecteur par defaut qui
resoudrait le flux par `MYWAFACASH_BATCH_FLUX`. Un worker lance sur un flux et
un environnement declarant l'autre bornerait ses predictions sur une couverture
sans rapport avec ce qu'il vient lui-meme d'ecrire.
"""

from __future__ import annotations

import logging
import os
import threading

import pandas as pd

from src.data.agregation_temps_reel import FENETRE_DEFAUT, executer_temps_reel
from src.data.batch_agregation import EcrivainMonitoring

logger = logging.getLogger("worker_temps_reel")

#: Cadence de production. Deux minutes est un compromis : assez court pour que
#: le dashboard suive l'activite, assez long pour qu'un cycle lent ne se
#: chevauche pas avec le suivant.
INTERVALLE_DEFAUT = 120.0

#: Flux de demonstration, defaut de `flux_batch()`. Le worker le REFUSE sauf
#: autorisation explicite : c'est l'erreur de copier-coller la plus probable
#: depuis la documentation de demo, et elle est silencieuse.
FLUX_DEMO = "demo_p8_6a"

#: Variables d'environnement dont une valeur incoherente ferait diverger ce que
#: le worker ECRIT de ce que l'API LIT. Le worker les CONTROLE et avertit ; il
#: ne les modifie jamais — changer l'environnement d'un processus depuis son
#: code rendrait la configuration reelle indevinable depuis l'exterieur.
VARIABLE_FLUX = "MYWAFACASH_BATCH_FLUX"
VARIABLE_ARCHITECTURE = "MYWAFACASH_BATCH_ARCHITECTURE"
ARCHITECTURE_ATTENDUE = "temps_reel"


class ConfigurationInvalide(ValueError):
    """Configuration de worker incoherente. Levee AVANT le premier cycle."""


def horloge_locale() -> pd.Timestamp:
    """`T` du cycle : instant local NAIF, tronque a la seconde.

    Naif et local parce que c'est la convention de tout le projet :
    `MN_date_op` est en heure locale, et `contrat_donnees` REJETTE une colonne
    d'instant timezone-aware. Introduire ici un `datetime.now(timezone.utc)`
    decalerait `derniere_borne_fin` d'une heure en ete, et l'API declarerait
    couverte une periode qui ne l'est pas.

    Tronque a la seconde EN AMONT, et non au moment de l'ecriture : sans cela,
    le `T` du journal, celui du `RapportTempsReel` et celui ecrit en base
    differeraient de quelques centaines de millisecondes — un ecart minuscule,
    mais qui rend un incident illisible.
    """
    return pd.Timestamp.now().floor("s")


def verifier_environnement(
    flux: str, prediction_activee: bool = False
) -> list[str]:
    """Avertissements de coherence entre le worker et l'API. N'echoue jamais.

    Deux discordances sont possibles, silencieuses toutes les deux :

    - `MYWAFACASH_BATCH_FLUX` differente du `--flux` : le worker ecrirait sur
      un flux que l'API ne lit pas ;
    - `MYWAFACASH_BATCH_ARCHITECTURE` differente de `'temps_reel'` : le worker
      alimente `batch_temps_reel_etat`, mais l'API continue de lire
      `batch_agregation_etat` et n'y verra jamais rien avancer.

    Ce sont des avertissements et non des refus : la variable qui compte pour
    le second point est celle du processus de l'API, que le worker ne peut ni
    voir ni corriger. Refuser de demarrer sur ce motif empecherait un worker
    par ailleurs correct de tourner.
    """
    avertissements = []
    declare = (os.environ.get(VARIABLE_FLUX) or "").strip()
    if declare and declare != flux:
        avertissements.append(
            f"{VARIABLE_FLUX}={declare!r} differe de --flux={flux!r} : le worker "
            f"ecrira sur {flux!r}, mais tout processus qui resout son flux par "
            "l'environnement (API, profils) lira l'autre."
        )
    architecture = (os.environ.get(VARIABLE_ARCHITECTURE) or "").strip().lower()
    if architecture != ARCHITECTURE_ATTENDUE:
        avertissements.append(
            f"{VARIABLE_ARCHITECTURE}={architecture or '(absente)'!r} : le worker "
            f"alimente batch_temps_reel_etat, que l'API ne lit qu'en "
            f"architecture {ARCHITECTURE_ATTENDUE!r}. A poser dans le processus "
            "de l'API, pas ici."
        )
        # PAS de second avertissement pour le cas « prediction active » : ce
        # motif-la n'est plus un avertissement mais un REFUS, prononce par
        # `exiger_architecture_temps_reel` au constructeur. Le laisser ici
        # serait un dispositif MORT — `executer()` ne s'atteint qu'apres un
        # constructeur qui a deja accepte la configuration — et deux verites
        # sur le meme risque, dont une inatteignable, finissent par diverger.
    return avertissements


#: Explication commune aux deux refus d'`exiger_architecture_temps_reel`.
#: Ecrite une fois : deux formulations du meme diagnostic divergeraient a la
#: premiere retouche. Un message d'exploitation doit dire QUOI POSER, pas
#: seulement ce qui cloche.
_POURQUOI_ARCHITECTURE = (
    f"Posez {VARIABLE_ARCHITECTURE}={ARCHITECTURE_ATTENDUE!r} dans le "
    "processus de ce worker avant de le relancer. Sans elle, l'ordonnanceur "
    "borne ses predictions sur la table d'etat de l'architecture 'historique', "
    "que ce worker n'alimente PAS : lui ecrit dans dbo.batch_temps_reel_etat. "
    "La borne ressort inconnue, la couverture batch n'est plus transmise au "
    "predicteur, et la densification du bord droit de l'historique cesse de "
    "s'appliquer sans qu'aucune erreur ne le signale. Pour agreger sans "
    "predire et sans avoir a declarer cette variable, utilisez "
    "--sans-prediction."
)
# NB : la table d'etat historique est designee par sa PERIPHRASE et non par son
# nom. Ce n'est pas une coquetterie : `test_H02_aucun_appel_au_batch_historique`
# interdit ce nom dans tout le code du module, docstrings exclues, et il a
# raison de le faire textuellement — un worker temps reel qui nommerait cette
# table serait presque toujours en train de la lire ou de l'ecrire. Le message
# reste exploitable : il nomme la variable, la valeur a poser, la table que ce
# worker alimente REELLEMENT, et l'echappatoire `--sans-prediction`.


def exiger_architecture_temps_reel() -> None:
    """Refuse le demarrage si l'environnement ne declare pas `'temps_reel'`.

    UN REFUS, LA OU `verifier_environnement` SE CONTENTE D'AVERTIR
    --------------------------------------------------------------
    Les deux fonctions lisent la meme variable et ne disent pas la meme chose,
    parce qu'elles ne couvrent pas le meme risque.

    `verifier_environnement` parle de l'API : la variable qui compte pour elle
    vit dans le processus de l'API, que le worker ne peut ni voir ni corriger.
    Refuser de demarrer sur ce motif-la empecherait un worker par ailleurs
    correct de tourner — d'ou un avertissement.

    Ici, la variable est PORTANTE DANS CE PROCESSUS-CI. Depuis l'etape 4, la
    chaine batie par `_fabriquer_ordonnanceur` resout sa borne batch ainsi :

        lecteur_watermark_batch_sql(flux)
            -> service_activite.watermark_batch(flux)
                -> architecture_batch()      <- LIT CETTE VARIABLE

    Absente, elle vaut `'historique'` : la borne est cherchee dans
    `dbo.batch_agregation_etat`, table que ce worker n'alimente JAMAIS — il
    ecrit dans `dbo.batch_temps_reel_etat`. La lecture ne trouve pas le flux et
    rend `None`, l'ordonnanceur pose une couverture inconnue, et la
    densification du bord droit (correction C9) cesse de s'appliquer. Rien ne
    leve, rien ne manque : les predictions continuent, calculees sous une
    couverture que personne n'a prouvee.

    POURQUOI UN REFUS ET NON UN REPLI
    ---------------------------------
    Il n'existe aucun repli honnete. Forcer `'temps_reel'` en memoire ferait
    diverger ce processus de l'API et des profils, qui liraient l'autre table ;
    predire sans borne reviendrait a servir le defaut qu'on cherche a eliminer.
    La seule issue correcte est que l'exploitant declare la variable.

    Raises
    ------
    ConfigurationInvalide
        Variable absente, vide, portant `'historique'`, ou portant une valeur
        que `architecture_batch` ne reconnait pas. Dans ce dernier cas
        `ArchitectureInvalide` est CHAINEE en cause : les deux pannes se
        ressemblent en exploitation, et seul le chainage les separe.
    """
    # Import LOCAL, comme dans `_fabriquer_ordonnanceur` et pour la meme
    # raison : le worker ne doit pas dependre du paquet `api` au CHARGEMENT du
    # module. C'est aussi ce qui garantit qu'aucune seconde lecture de la
    # variable n'est ecrite ici — on appelle la fonction de l'API, on ne la
    # reimplemente pas.
    from src.api.service_activite import ArchitectureInvalide, architecture_batch

    # `VARIABLE_ARCHITECTURE` est la constante LOCALE du module, celle
    # qu'utilise deja `verifier_environnement` juste au-dessus. Elle porte la
    # meme valeur que son homologue de `service_activite` ; s'en tenir a la
    # locale evite un second nom pour une seule notion dans un meme fichier.
    brute = os.environ.get(VARIABLE_ARCHITECTURE)
    try:
        architecture = architecture_batch()
    except ArchitectureInvalide as erreur:
        raise ConfigurationInvalide(
            f"{VARIABLE_ARCHITECTURE}={brute!r} : valeur inconnue, alors que la "
            f"PREDICTION est active dans ce processus. Attendu "
            f"{ARCHITECTURE_ATTENDUE!r}. {_POURQUOI_ARCHITECTURE}"
        ) from erreur

    if architecture != ARCHITECTURE_ATTENDUE:
        lue = "(absente)" if not (brute or "").strip() else repr(brute)
        raise ConfigurationInvalide(
            f"{VARIABLE_ARCHITECTURE}={lue}, resolue en {architecture!r}, alors que la "
            f"PREDICTION est active dans ce processus. Attendu "
            f"{ARCHITECTURE_ATTENDUE!r}. {_POURQUOI_ARCHITECTURE}"
        )


class WorkerTempsReel:
    """Cadence `executer_temps_reel` sur une grille fixe, jusqu'a l'arret.

    Parameters
    ----------
    flux : str
        Flux des ecritures d'etat. REQUIS et non vide. Transmis explicitement a
        chaque cycle, de sorte que `_flux_defaut()` — donc `demo_p8_6a` — ne
        soit jamais atteint.
    intervalle : float, default 120
        Pas de la grille, en secondes. Strictement positif.
    fenetre : pandas.Timedelta, default 30 minutes
        Profondeur relue par chaque cycle. Strictement positive.
    ecrivain : optional
        Par defaut `EcrivainMonitoring()`. Injectable pour les tests. Ignore si
        `dry_run` est vrai.
    dry_run : bool, default False
        Le defaut est la PRODUCTION. En dry-run, aucun ecrivain n'est passe au
        cycle — donc aucun `MERGE`, aucune couverture — et aucun verrou n'est
        pris, puisqu'il n'y a rien a proteger. Ce mode doit toujours etre
        DEMANDE ; il ne doit jamais resulter d'un oubli.
    autoriser_flux_demo : bool, default False
        Leve le refus de `demo_p8_6a`.
    max_cycles : int, optional
        Arret apres N cycles EXECUTES. `None` = illimite.
    horloge, attente, executeur : optional
        Les trois injections qui rendent ce worker testable sans horloge
        reelle, sans attente reelle et sans SQL. Voir les defauts ci-dessous.
    prediction_activee : bool, optional
        ``None`` (defaut) = AUTO : actif si `ordonnanceur` est injecte. ``True``
        construit la chaine de prediction reelle ; ``False`` la desactive
        totalement (`--sans-prediction`). Le dry-run la desactive de toute
        facon : il n'ecrit rien, donc ne publie aucune couverture.
    ordonnanceur, ecrivain_predictions : optional
        Objets de prediction, construits UNE FOIS ici et reutilises a chaque
        cycle. Defauts : `Ordonnanceur(SourceMonitoringSql(), Predicteur(),
        lecteur_watermark_batch=lecteur_watermark_batch_sql(flux))` et
        `EcrivainPredictions()`.
    mapping_produit_vers_id : dict, optional
        Passe tel quel a `persister_rapport`. ``None`` laisse
        `EcrivainPredictions` resoudre les identifiants, comme la demo.

    La persistance passe par `persister_rapport` (P8-4) et n'est pas
    parametrable : le worker ne REIMPLEMENTE pas le MERGE des predictions, et
    n'a aucune raison d'en emprunter un autre.

    Raises
    ------
    ConfigurationInvalide
        Flux vide, flux de demo non autorise, intervalle ou fenetre non
        strictement positifs, `max_cycles` negatif.
    """

    def __init__(
        self,
        flux: str,
        intervalle: float = INTERVALLE_DEFAUT,
        fenetre: pd.Timedelta = FENETRE_DEFAUT,
        ecrivain=None,
        dry_run: bool = False,
        autoriser_flux_demo: bool = False,
        max_cycles: int | None = None,
        horloge=None,
        attente=None,
        executeur=None,
        prediction_activee: bool | None = None,
        ordonnanceur=None,
        ecrivain_predictions=None,
        mapping_produit_vers_id: dict[str, int] | None = None,
    ) -> None:
        # -- Validation, AVANT toute construction d'ecrivain ----------------
        if flux is None or not str(flux).strip():
            raise ConfigurationInvalide(
                "Le flux est REQUIS et ne peut pas etre vide. Sans lui, le "
                f"cycle retomberait sur {FLUX_DEMO!r} par le defaut de "
                "flux_batch(), et ecrirait sa couverture sur le flux de "
                "demonstration sans qu'aucune erreur ne le signale."
            )
        flux = str(flux).strip()
        if flux == FLUX_DEMO and not autoriser_flux_demo:
            raise ConfigurationInvalide(
                f"Le flux {FLUX_DEMO!r} est celui de la DEMONSTRATION, et le "
                "defaut de flux_batch() : le recevoir ici est presque toujours "
                "un oubli de configuration. Passez --autoriser-flux-demo si "
                "l'intention est bien de valider sur le flux de demo."
            )

        try:
            secondes = float(intervalle)
        except (TypeError, ValueError) as erreur:
            raise ConfigurationInvalide(
                f"intervalle = {intervalle!r} n'est pas un nombre de secondes"
            ) from erreur
        if not secondes > 0:
            raise ConfigurationInvalide(
                f"intervalle = {intervalle!r} : une grille exige un pas "
                "strictement positif. Un pas nul ferait tourner le worker sans "
                "aucune respiration, au detriment de la source."
            )

        try:
            largeur = pd.Timedelta(fenetre)
        except (TypeError, ValueError) as erreur:
            raise ConfigurationInvalide(
                f"fenetre = {fenetre!r} n'est pas une duree"
            ) from erreur
        if pd.isna(largeur) or largeur <= pd.Timedelta(0):
            raise ConfigurationInvalide(
                f"fenetre = {fenetre!r} n'est pas strictement positive. "
                "`executer_temps_reel` la refuserait de toute facon ; l'erreur "
                "est levee ici pour qu'elle arrete le DEMARRAGE plutot que "
                "chaque cycle."
            )

        if max_cycles is not None and int(max_cycles) < 0:
            raise ConfigurationInvalide(
                f"max_cycles = {max_cycles!r} ne peut pas etre negatif"
            )

        self._flux = flux
        self._intervalle = pd.Timedelta(seconds=secondes)
        self._secondes = secondes
        self._fenetre = largeur
        self._dry_run = bool(dry_run)
        self._max_cycles = None if max_cycles is None else int(max_cycles)

        # L'ecrivain n'est construit qu'ici, une fois la configuration acceptee.
        # `EcrivainMonitoring()` n'ouvre AUCUNE connexion a la construction : il
        # ne memorise que la fabrique. Rien n'est donc tente contre SQL avant
        # le premier cycle.
        if self._dry_run:
            self._ecrivain = None
        else:
            self._ecrivain = ecrivain if ecrivain is not None else EcrivainMonitoring()

        # -- chaine de prediction (etape 4) --------------------------------
        # Construite ICI, donc une seule fois pour la vie du processus. Ni
        # `SourceMonitoringSql()`, ni `Predicteur()`, ni `EcrivainPredictions()`
        # n'ouvrent de connexion ni ne chargent de modele a la construction :
        # rien n'est tente contre SQL avant le premier cycle, exactement comme
        # pour `EcrivainMonitoring` ci-dessus.
        if prediction_activee is None:
            prediction_activee = ordonnanceur is not None
        prediction_activee = bool(prediction_activee)
        if prediction_activee and self._dry_run:
            # Un dry-run ne publie aucune couverture : la prediction n'aurait
            # rien de neuf a borner, et elle ECRIRAIT, ce qu'un dry-run promet
            # de ne pas faire.
            logger.info(
                "dry-run : la prediction est desactivee (aucune couverture "
                "n'est publiee, et rien ne doit etre ecrit)."
            )
            prediction_activee = False
        self._prediction_activee = prediction_activee
        self._mapping_produit_vers_id = mapping_produit_vers_id
        self._ordonnanceur = None
        self._ecrivain_predictions = None
        if self._prediction_activee:
            if ordonnanceur is not None:
                # Ordonnanceur INJECTE : aucun controle d'architecture. Ce
                # n'est pas une tolerance pour les tests, c'est la regle
                # exacte. La variable ne pilote QUE le lecteur de watermark
                # batti par `_fabriquer_ordonnanceur` ; un appelant qui
                # apporte son ordonnanceur a deja choisi son
                # `lecteur_watermark_batch`, et la variable ne le concerne
                # plus. La lui imposer refuserait des montages corrects.
                # Le CLI de production, lui, n'injecte jamais rien : le
                # garde-fou ci-dessous s'y applique donc toujours.
                self._ordonnanceur = ordonnanceur
            else:
                # AVANT `_fabriquer_ordonnanceur`, et non dedans : la methode
                # est remplacable par un test, et un garde-fou qu'un
                # `monkeypatch` peut desactiver en silence n'en est pas un.
                exiger_architecture_temps_reel()
                self._ordonnanceur = self._fabriquer_ordonnanceur()
            if ecrivain_predictions is not None:
                self._ecrivain_predictions = ecrivain_predictions
            else:
                from src.data.ecrivain_predictions import EcrivainPredictions

                self._ecrivain_predictions = EcrivainPredictions()

        self._horloge = horloge if horloge is not None else horloge_locale
        self._executeur = executeur if executeur is not None else executer_temps_reel

        # `Event` est utilise pour DEUX roles distincts, et pour rien d'autre :
        # le drapeau d'arret, et une attente INTERRUPTIBLE. Aucun thread de
        # fond n'est demarre ; le worker reste strictement mono-thread. Un
        # `time.sleep(120)` obligerait l'exploitant a attendre jusqu'a deux
        # minutes apres un Ctrl+C ; `Event.wait` rend la main aussitot.
        self._arret = threading.Event()
        self._attente = attente if attente is not None else self._arret.wait

        # Compteurs de supervision. `cycles_executes` compte les cycles ou
        # `executer_temps_reel` a REELLEMENT ete appele — c'est lui que
        # `max_cycles` borne (voir `executer`).
        self.cycles_executes = 0
        self.cycles_reussis = 0
        self.cycles_echoues = 0
        self.cycles_sautes = 0
        self.ticks_sautes = 0
        #: Symetriques des precedents, pour le CHEMIN DE PREDICTION seul. Un
        #: cycle peut etre reussi et sa prediction echouee : ce sont deux
        #: pannes distinctes, et les confondre dans `cycles_echoues` mettrait
        #: le flux en alarme pour une raison qui ne concerne pas l'agregation.
        self.predictions_executees = 0
        self.predictions_echouees = 0

    def _fabriquer_ordonnanceur(self):
        """Chaine de prediction par defaut, batie sur le flux DU WORKER.

        Import LOCAL, et non au sommet du module. Il ne faut pas s'en
        exagerer le benefice : LightGBM est DEJA charge indirectement par la
        chaine d'agregation (`agregation_temps_reel` -> `batch_agregation` ->
        `referentiel_produits` -> `src.inference`), et l'etait avant ce
        branchement. Ce que l'import differe evite est ailleurs, et suffit a le
        justifier : la chaine de prediction n'est CONSTRUITE que si la
        prediction est demandee. Un worker en dry-run ou `--sans-prediction`
        ne la batit pas et ne lit aucun artefact de modele.

        `lecteur_watermark_batch_sql(self._flux)` est le point qui compte. Le
        defaut de l'ordonnanceur — `_watermark_batch_defaut` sans flux —
        resoudrait `MYWAFACASH_BATCH_FLUX`, donc possiblement un AUTRE flux que
        celui sur lequel ce worker vient d'ecrire sa couverture.

        Le `JournalMailles` est laisse vide : au redemarrage, l'ordonnanceur
        peut re-servir une maille deja persistee, et le MERGE de P8-4 la
        reconnaitra INCHANGEE. Reconstruire le journal depuis SQL est le choix
        de la demo, qui a des bornes de scenario ; ici il ajouterait une lecture
        SQL a chaque demarrage pour eviter une reecriture idempotente.
        """
        from src.inference.ordonnanceur import (
            Ordonnanceur,
            lecteur_watermark_batch_sql,
        )
        from src.inference.predictor import Predicteur
        from src.inference.source_activite import SourceMonitoringSql

        return Ordonnanceur(
            SourceMonitoringSql(),
            Predicteur(),
            lecteur_watermark_batch=lecteur_watermark_batch_sql(self._flux),
        )

    # -- proprietes de lecture ---------------------------------------------

    @property
    def flux(self) -> str:
        return self._flux

    @property
    def prediction_activee(self) -> bool:
        return self._prediction_activee

    @property
    def ordonnanceur(self):
        return self._ordonnanceur

    @property
    def ecrivain_predictions(self):
        return self._ecrivain_predictions

    @property
    def dry_run(self) -> bool:
        return self._dry_run

    @property
    def ecrivain(self):
        return self._ecrivain

    def demander_arret(self) -> None:
        """Demande l'arret. Interrompt l'attente en cours et sort de la boucle.

        Sur, et appelable depuis n'importe quel contexte — y compris un
        gestionnaire de signal. Le cycle EN COURS n'est pas interrompu : il
        dure quelques secondes, et le couper entre le `MERGE` et le temoin de
        couverture creerait justement l'etat que l'ordre des ecritures cherche
        a rendre inoffensif.
        """
        self._arret.set()

    # -- boucle -------------------------------------------------------------

    def executer(self) -> int:
        """Boucle jusqu'a l'arret ou `max_cycles`. Rend un code de retour.

        Returns
        -------
        int
            ``0``. Le worker ne rend jamais un code non nul : une panne SQL est
            une condition NORMALE dont il doit se remettre, pas un motif de
            terminaison. Seule une configuration invalide arrete le processus,
            et elle le fait par `ConfigurationInvalide` au constructeur.
        """
        debut_vie = self._horloge()
        for ligne in verifier_environnement(self._flux, self._prediction_activee):
            logger.warning("%s", ligne)
        logger.info(
            "worker demarre | flux=%s | intervalle=%.0fs | fenetre=%s | "
            "architecture=%s | max_cycles=%s | mode=%s | prediction=%s | pid=%s",
            self._flux,
            self._secondes,
            self._fenetre,
            os.environ.get(VARIABLE_ARCHITECTURE) or "(absente)",
            "illimite" if self._max_cycles is None else self._max_cycles,
            "DRY-RUN (aucune ecriture)" if self._dry_run else "production",
            "active" if self._prediction_activee else "DESACTIVEE",
            os.getpid(),
        )

        # La grille est ancree sur le premier `T` et n'est plus jamais recalee
        # sur l'horloge : c'est ce qui empeche la duree des cycles de la faire
        # deriver. Elle n'avance que par ajouts d'`intervalle`.
        prochaine = debut_vie
        try:
            while not self._arret.is_set():
                if self._max_cycles is not None and self.cycles_executes >= self._max_cycles:
                    break

                self._un_tour(self._horloge())

                if self._arret.is_set():
                    break
                if self._max_cycles is not None and self.cycles_executes >= self._max_cycles:
                    break

                prochaine = prochaine + self._intervalle
                prochaine = self._rattraper_grille(prochaine)
                delai = (prochaine - self._horloge()).total_seconds()
                self._attente(max(0.0, delai))
        finally:
            duree = (self._horloge() - debut_vie).total_seconds()
            logger.info(
                "worker arrete | cycles=%d (reussis=%d, echoues=%d) | "
                "predictions=%d (echouees=%d) | cycles sautes (verrou)=%d | "
                "echeances sautees=%d | duree de vie=%.0fs",
                self.cycles_executes,
                self.cycles_reussis,
                self.cycles_echoues,
                self.predictions_executees,
                self.predictions_echouees,
                self.cycles_sautes,
                self.ticks_sautes,
                duree,
            )
        return 0

    def _rattraper_grille(self, prochaine: pd.Timestamp) -> pd.Timestamp:
        """Avance la grille jusqu'a depasser l'instant courant. Rend l'echeance.

        Les echeances depassees sont SAUTEES, jamais rejouees : la fenetre de
        30 minutes recouvre deja ce qu'elles auraient traite.
        """
        maintenant = self._horloge()
        sautes = 0
        while prochaine <= maintenant:
            prochaine = prochaine + self._intervalle
            sautes += 1
        if sautes:
            self.ticks_sautes += sautes
            logger.warning(
                "%d echeance(s) sautee(s) : le cycle a depasse l'intervalle de "
                "%.0fs. Prochain cycle a %s. Aucune donnee n'est perdue (la "
                "fenetre de %s recouvre la periode), mais la duree de cycle "
                "approche la cadence.",
                sautes,
                self._secondes,
                prochaine,
                self._fenetre,
            )
        return prochaine

    # -- un tour ------------------------------------------------------------

    def _un_tour(self, T: pd.Timestamp) -> None:
        """Un passage : verrou, puis cycle. Ne leve jamais `Exception`."""
        logger.debug("cycle demarre | T=%s | flux=%s", T, self._flux)

        if self._ecrivain is None:
            # Dry-run : rien a proteger, donc aucun verrou. Prendre un verrou
            # ici ferait bloquer un dry-run de validation par le worker de
            # production, alors qu'il ne peut rien ecrire.
            self._executer_cycle(T)
            return

        with self._ecrivain.verrou_temps_reel(self._flux) as obtenu:
            if not obtenu:
                # PAS une erreur : un autre worker travaille sur ce flux. Ni
                # trace d'echec, ni ecriture d'etat — marquer le flux
                # `statut='erreur'` pour cette raison le laisserait
                # perpetuellement en alarme alors que tout va bien.
                self.cycles_sautes += 1
                logger.info(
                    "cycle saute, un autre worker detient le verrou | "
                    "flux=%s | T=%s",
                    self._flux,
                    T,
                )
                return
            self._executer_cycle(T)

    def _executer_cycle(self, T: pd.Timestamp) -> None:
        """Appelle `executer_temps_reel` et conduit le succes comme l'echec.

        `except Exception`, JAMAIS `except BaseException` : `KeyboardInterrupt`
        et `SystemExit` doivent traverser pour que Ctrl+C arrete le processus.
        """
        self.cycles_executes += 1
        try:
            rapport = self._executeur(
                T,
                ecrivain=self._ecrivain,
                flux=self._flux,
                fenetre=self._fenetre,
            )
        except Exception as erreur:  # noqa: BLE001 - le worker doit survivre
            self.cycles_echoues += 1
            logger.exception(
                "cycle en echec | T=%s | flux=%s | %s: %s",
                T,
                self._flux,
                type(erreur).__name__,
                erreur,
            )
            self._tracer_echec(T, erreur)
            return

        self.cycles_reussis += 1
        couverture_publiee = bool(getattr(rapport, "couverture_publiee", False))

        # Le resume detaille est deja emis par le logger d'`agregation_temps_reel`
        # a la fin de chaque cycle. Le repeter ici doublerait chaque ligne du
        # journal sans rien y ajouter.
        if not self._dry_run and not couverture_publiee:
            logger.error(
                "cycle T=%s termine SANS publier de couverture alors que le "
                "worker n'est pas en dry-run. C'est la signature d'un ecrivain "
                "absent : le monitoring n'est pas alimente et rien d'autre ne "
                "le signalera. Verifiez la configuration du worker.",
                T,
            )

        # LE BRANCHEMENT DE L'ETAPE 4, et il est tout entier ICI : apres la
        # publication de la couverture, avant la sortie du bloc `with` du
        # verrou. La condition porte sur la couverture et non sur le succes du
        # cycle : un cycle qui n'a rien publie n'a rien rendu predictible de
        # plus, et l'ordonnanceur relirait la meme borne qu'au tour precedent.
        if couverture_publiee:
            self._predire(T)

    def _predire(self, T: pd.Timestamp) -> None:
        """Ordonnance puis persiste. Ne leve JAMAIS, et n'annule jamais rien.

        Appelee sur un cycle d'agregation DEJA REUSSI et DEJA PUBLIE. Tout ce
        qui echoue ici est donc, par construction, posterieur a des ecritures
        commitees : il n'y a rien a defaire, et pretendre le contraire —
        recompter le cycle en echec, retracer `statut='erreur'` — mettrait le
        flux en alarme alors que le batch se porte bien.

        DEUX `try`, et pas un seul. Confondre l'echec de l'ordonnanceur et
        celui de la persistance ferait compter comme « predite » une salve qui
        n'a jamais ete calculee. `predictions_executees` compte les salves
        REELLEMENT calculees ; `predictions_echouees` compte les cycles ou la
        prediction n'est pas allee au bout, quelle qu'en soit la moitie.

        Aucun `if nouvelle_maille` : l'ordonnanceur est appele a CHAQUE cycle
        publie, et c'est son `JournalMailles` qui decide de servir ou non. Un
        rapport sans declenchement est une sortie normale, transmise telle
        quelle a la persistance — qui n'aura rien a ecrire.
        """
        if not self._prediction_activee or self._ordonnanceur is None:
            return

        try:
            rapport = self._ordonnanceur.executer()
        except Exception as erreur:  # noqa: BLE001 - isole de l'agregation
            self.predictions_echouees += 1
            logger.exception(
                "prediction en echec (ordonnancement) | T=%s | flux=%s | "
                "%s: %s. Le cycle d'AGREGATION reste reussi et sa couverture "
                "publiee : rien n'est annule, le cycle suivant reessaiera.",
                T,
                self._flux,
                type(erreur).__name__,
                erreur,
            )
            return

        self.predictions_executees += 1

        try:
            # Le trait d'union de P8-4, appele tel quel. Import local, comme
            # pour l'ordonnanceur et pour la meme raison : un worker sans
            # prediction n'a pas a le resoudre.
            from src.data.ecrivain_predictions import persister_rapport

            persister_rapport(
                rapport,
                self._ecrivain_predictions,
                self._mapping_produit_vers_id,
            )
        except Exception as erreur:  # noqa: BLE001 - isole de l'agregation
            self.predictions_echouees += 1
            logger.exception(
                "prediction en echec (persistance) | T=%s | flux=%s | %s: %s. "
                "La salve a bien ete calculee mais n'a pas ete ecrite ; "
                "l'agregation et sa couverture ne sont pas remises en cause.",
                T,
                self._flux,
                type(erreur).__name__,
                erreur,
            )

    def _tracer_echec(self, T: pd.Timestamp, erreur: BaseException) -> None:
        """Enregistre l'echec en base, sans jamais toucher a la couverture.

        `ecrire_echec_temps_reel` ne prend NI `dernier_row_id` NI `borne_fin` :
        il est structurellement impossible qu'un cycle en echec avance la
        couverture.

        Son propre echec est attendu et non exceptionnel : si SQL est tombe,
        c'est meme le cas NOMINAL. Sans ce `try` interne, la panne que le
        worker doit traverser serait precisement celle qui le tuerait.
        """
        if self._ecrivain is None:
            return
        message = f"{type(erreur).__name__}: {erreur}"[:500]
        try:
            self._ecrivain.ecrire_echec_temps_reel(self._flux, message)
        except Exception:  # noqa: BLE001 - un echec de trace ne tue pas le worker
            logger.exception(
                "echec de l'ECRITURE de l'echec | flux=%s | T=%s : la base est "
                "probablement injoignable. Le cycle suivant reessaiera.",
                self._flux,
                T,
            )
