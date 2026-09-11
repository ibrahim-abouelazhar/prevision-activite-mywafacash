"""Declenchement des previsions au rythme des MAILLES (etape P8-3).

Le chainon manquant
-------------------
P8-2 a branche l'amont (transactions -> batch -> `monitoring_activite_produits`)
et P5/P6/P7 ont gele l'aval (contrat -> features -> `Predicteur`). Entre les
deux il restait une question sans proprietaire :

    « une nouvelle maille est-elle MAINTENANT predictible ?
      si oui, pour quels produits et quel instant cible ? »

C'est la seule responsabilite de ce module. Il ne prevoit rien lui-meme, ne
calcule aucune feature, ne connait aucun nom de produit et ne persiste rien.

    SourceActivite  ->  Ordonnanceur  ->  Predicteur  ->  ResultatPrevision

Deux frequences, pas une
------------------------
Le batch tourne toutes les X minutes et n'a qu'un role : actualiser la table de
monitoring. La prevision, elle, se declenche au debut de chaque nouvelle
MAILLE. Confondre les deux — « le batch vient de tourner, donc je predis » —
donnerait des salves a un rythme arbitraire, et surtout des previsions sur un
creneau dont les transactions ne sont pas encore agregees.

La regle retenue ne regarde donc pas l'horloge mais la DONNEE :

    watermark = fin du dernier creneau complet et ecrit  (voir
                :func:`~src.inference.source_activite.watermark`)

    une prevision pour T est declenchee lorsque   watermark == T

Exemple, maille 15 min :

    dernier creneau observe   [07:45, 08:00[
    watermark                 08:00
    instant cible             08:00       -> le moteur prevoit [08:00, 08:15[

Le meme raisonnement, avec un pas d'une heure, donne [08:00, 09:00[ a la maille
horaire. Les deux cadences sont independantes : sur une heure pleine, la maille
15 min franchit quatre watermarks et la maille horaire un seul.

Deux watermarks, un seul instant cible
--------------------------------------
Le watermark ci-dessus se DEDUIT des lignes ecrites (`MAX(heure_debut) + pas`).
Il repond a « jusqu'ou la table est-elle remplie ? » et il peut DEPASSER ce que
le batch a reellement traite, parce que la borne haute du lot est INCLUSIVE :

    MN_date_op > ancien_watermark  AND  MN_date_op <= nouveau_watermark

Une transaction posee EXACTEMENT sur la frontiere — 12:45:00 pour un watermark
batch a 12:45 — entre donc dans le lot, ouvre le creneau [12:45, 13:00[ et fait
sauter le watermark de donnees a 13:00. Le creneau [12:45, 13:00[ n'est
pourtant PAS complet : seule sa premiere seconde a ete traitee. Predire 13:00
sauterait [12:45, 13:00[ sans jamais le servir.

La borne du batch — `batch_agregation_etat.watermark_date_op` — est la seule
information qui distingue « traite » de « ecrit ». L'instant cible est donc le
plus PRUDENT des deux :

    watermark_effectif = min(watermark_donnees, watermark_batch)

Le `min` ne peut que RETENIR un declenchement, jamais en avancer un : il ne
sert que le creneau dont on sait qu'il est a la fois ecrit ET integralement
traite. Quand le batch est a jour (cas nominal), les deux valeurs coincident et
le `min` est l'identite. Quand la borne batch est inconnue (`NULL`, flux
absent), aucune valeur n'est fabriquee : on retombe sur le watermark de donnees,
qui reste le comportement sur lequel P8-3 a ete gele.

La correction est LOCALE a l'ordonnanceur. Rendre la borne du batch exclusive
aurait le meme effet mais changerait le contrat de `source_transactions`, donc
la definition de tout lot deja joue.

Cette regle n'est pas un choix esthetique : elle est la SEULE compatible avec
les garde-fous deja en place. `preparer_historique` (P5-D, durci en P6-C) exige
`dernier_creneau_observe == instant_prevu - pas` a tolerance ZERO, et
l'anti-fuite refuse toute observation a `>= instant_prevu`. Predire T alors que
le watermark vaut T - pas serait refuse pour retard ; predire T - pas serait
refuse pour fuite. Il ne reste qu'un instant legitime, et le watermark le nomme.

Ce que ce module ne fait PAS
----------------------------
- aucun produit en dur : les demandes sont construites depuis le registre de
  routage, et de lui seul ;
- aucune demande pour les 25 produits hors perimetre — donc aucun chargement de
  modele pour eux, le chargement des artefacts etant paresseux ;
- aucun passage des 3 produits `jour` (Classe 2) dans le chemin ML : ils gardent
  le chemin des regles gelees ;
- aucun usage de `predire_lot(features=...)`, chemin ferme depuis P7-1 ;
- aucune ecriture : `monitoring_predictions` est le sujet de P8-4. Ici, on rend
  des `ResultatPrevision` et un rapport, rien d'autre.

Deux lectures bornees, pas un `SELECT *`
----------------------------------------
Repondre aux deux questions ci-dessus demande deux informations de nature
differente, et l'ordonnanceur fait donc DEUX lectures, chacune bornee :

    1. QUAND ? -> une sonde sur les derniers jours ecrits suffit a dater le
       watermark, qui est un `max` (voir `_sonder_watermark`) ;
    2. QUOI ?  -> l'instant cible etant alors connu, la fenetre d'historique
       l'est aussi, et la lecture est bornee des deux cotes (voir `_servir`).

Auparavant, une lecture unique et NON bornee rapatriait toute la table de
monitoring pour n'en garder ensuite qu'une fenetre, en Python. Les bornes SQL
ne retirent que des lignes que ce filtrage Python retirait deja : a donnee
egale, la fenetre remise au moteur est identique ligne pour ligne, donc les
features et la prevision le sont aussi. Seul le volume lu change.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import pandas as pd

from src.data.adaptateur_sql import PAS_PAR_NIVEAU, adapter_source_sql
from src.inference.predictor import Predicteur
from src.inference.source_activite import (
    NIVEAUX_CADENCES,
    SourceActivite,
    SourceMemoire,
    watermark,
)
from src.inference.types import DemandePrevision, ResultatPrevision
from src.models.routage import EntreeRoutage, charger_registre

logger = logging.getLogger(__name__)

#: Strategie du registre servie par chaque maille cadencee. La table est
#: ecrite dans ce sens — maille -> strategie — parce que c'est la question que
#: l'ordonnanceur se pose. Elle ne redeclare aucun produit : c'est le registre
#: qui dit quels produits portent ces codes.
STRATEGIE_PAR_NIVEAU = {"15min": "lgbm_15min", "heure": "lgbm_heure"}


@dataclass(frozen=True)
class Declenchement:
    """Constat d'une maille pour un appel : declenchee, ou non, et pourquoi.

    L'objet existe meme quand RIEN n'est declenche. Une salve absente est une
    information d'exploitation au moins aussi importante qu'une salve produite :
    sans elle, « le batch tourne mais aucune prevision ne sort » serait un
    silence a diagnostiquer a la main.
    """

    niveau: str
    #: Fin du dernier creneau complet observe. ``None`` = aucune observation.
    watermark: pd.Timestamp | None
    #: Instant que le moteur a ete invite a prevoir. ``None`` si non declenche.
    instant_cible: pd.Timestamp | None
    declenche: bool
    #: Raison lisible, toujours renseignee, y compris en cas de declenchement.
    motif: str
    resultats: tuple[ResultatPrevision, ...] = ()

    @property
    def fin_creneau_prevu(self) -> pd.Timestamp | None:
        """Borne haute du creneau prevu — 08:15 pour une cible 15 min a 08:00.

        Expose parce que c'est la formulation metier (« la prevision de
        08:00-08:15 ») et qu'elle ne doit pas etre recalculee a la main par
        chaque lecteur du rapport.
        """
        if self.instant_cible is None:
            return None
        return self.instant_cible + PAS_PAR_NIVEAU[self.niveau]

    @property
    def servis(self) -> tuple[ResultatPrevision, ...]:
        """Resultats portant reellement une valeur de prevision."""
        return tuple(r for r in self.resultats if r.est_servi)

    @property
    def refuses(self) -> tuple[ResultatPrevision, ...]:
        """Resultats sans prevision. Leur `message` porte toujours la raison."""
        return tuple(r for r in self.resultats if not r.est_servi)


@dataclass
class RapportOrdonnancement:
    """Ce qu'un appel de :meth:`Ordonnanceur.executer` a fait, maille par maille."""

    declenchements: tuple[Declenchement, ...] = ()

    @property
    def a_declenche(self) -> bool:
        return any(d.declenche for d in self.declenchements)

    @property
    def resultats(self) -> tuple[ResultatPrevision, ...]:
        """Tous les resultats de l'appel, toutes mailles confondues."""
        return tuple(r for d in self.declenchements for r in d.resultats)

    def pour(self, niveau: str) -> Declenchement:
        """Constat d'une maille donnee."""
        for d in self.declenchements:
            if d.niveau == niveau:
                return d
        raise KeyError(f"maille {niveau!r} absente du rapport")

    def refus_par_motif(self) -> dict[str, int]:
        """Denombrement des refus par statut — vue d'exploitation."""
        compte: dict[str, int] = {}
        for resultat in self.resultats:
            if not resultat.est_servi:
                compte[resultat.statut] = compte.get(resultat.statut, 0) + 1
        return compte


@dataclass
class JournalMailles:
    """Memoire des mailles deja servies. C'est le mecanisme d'idempotence.

    Deliberement un OBJET et non une variable globale : il est injectable,
    inspectable, comparable et remis a zero par les tests sans toucher a l'etat
    du processus. Une variable globale rendrait l'idempotence dependante de
    l'ordre des tests et impossible a auditer en exploitation.

    La cle est le couple ``(niveau, instant_cible)`` : c'est l'identite complete
    d'une maille servie. Deux mailles differentes peuvent partager un instant
    (08:00 existe a 15 min ET a l'heure) sans se confondre.

    P8-4 remplacera cette memoire de processus par la table
    `monitoring_predictions` — qui portera la meme cle. Le contrat est deja
    celui-la pour que la substitution ne change rien a l'ordonnanceur.
    """

    servies: set[tuple[str, pd.Timestamp]] = field(default_factory=set)

    def deja_servie(self, niveau: str, instant: pd.Timestamp) -> bool:
        return (niveau, pd.Timestamp(instant)) in self.servies

    def marquer(self, niveau: str, instant: pd.Timestamp) -> None:
        self.servies.add((niveau, pd.Timestamp(instant)))

    def dernier_servi(self, niveau: str) -> pd.Timestamp | None:
        instants = [i for (n, i) in self.servies if n == niveau]
        return max(instants) if instants else None


def lecteur_watermark_batch_sql(flux: str | None = None):
    """Fabrique le lecteur de borne batch pour un flux donne.

    ``flux=None`` laisse `service_activite.flux_batch()` trancher, c'est-a-dire
    `MYWAFACASH_BATCH_FLUX` puis le defaut du projet. Un appelant qui SAIT sur
    quel flux il tourne — la demo, par exemple — passe son nom explicitement
    plutot que de dependre d'une variable d'environnement du processus.
    """

    def lire() -> pd.Timestamp | None:
        return _watermark_batch_defaut(flux)

    return lire


def _watermark_batch_defaut(flux: str | None = None) -> pd.Timestamp | None:
    """Borne reellement traitee par le batch, lue en base — ou ``None``.

    Delegue a `src.api.service_activite.watermark_batch`, DEJA en place depuis
    P9-3b : c'est la seule lecture de `batch_agregation_etat` du chemin de
    lecture, et elle porte deja la resolution du flux (`MYWAFACASH_BATCH_FLUX`)
    et la reduction des deux cas d'ignorance — flux absent, `watermark_date_op`
    a `NULL` — a un unique ``None``. En reecrire une seconde ici ferait diverger
    les deux au premier changement de schema.

    L'import est LOCAL et non au sommet du module : l'ordonnanceur est le coeur
    d'inference et ne doit pas dependre du paquet `api` au chargement. Une base
    injoignable ne doit pas non plus faire tomber le declenchement — elle rend
    la borne inconnue, ce qui se traduit par ``None``, donc par le comportement
    d'avant P9-6 : le watermark de donnees seul.
    """
    try:
        from src.api.service_activite import watermark_batch

        valeur = watermark_batch(flux)
    except Exception:  # pragma: no cover - depend de la disponibilite SQL
        logger.warning(
            "Watermark batch illisible : l'instant cible retombe sur le "
            "watermark de donnees seul.",
            exc_info=True,
        )
        return None
    return pd.Timestamp(valeur) if valeur is not None else None


class Ordonnanceur:
    """Decide QUAND predire, pour QUI, et a quel INSTANT.

    Parameters
    ----------
    source : SourceActivite
        Acces a l'activite observee. `SourceMemoire` en simulation,
        `SourceMonitoringSql` en exploitation : la logique ci-dessous ne fait
        pas la difference, et c'est tout l'interet.
    predicteur : Predicteur
        Instance REUTILISEE d'un appel a l'autre. Le predicteur memorise ses
        artefacts LightGBM et ses grilles preparees ; en reconstruire un par
        produit ou par salve relirait les modeles a chaque creneau.
    entrees : dict[str, EntreeRoutage], optional
        Registre de routage deja charge. ``None`` le lit depuis
        `config/routage_produits.yaml`.
    journal : JournalMailles, optional
        Memoire des mailles servies. ``None`` en cree une vide.
    niveaux : Iterable[str], optional
        Mailles a cadencer. Par defaut les deux mailles ML. La maille `jour`
        n'est PAS cadencable ici et sa demande est refusee a la construction.
    fenetre_jours : int, default 120
        Profondeur d'historique relue a chaque salve. Doit couvrir largement la
        profondeur observable minimale de 28 jours exigee par P5-D ; la marge
        absorbe les jours creux et les trous, qui ne comptent pas comme
        observables.
    jours_sonde : int, default 7
        Profondeur de la SONDE de watermark (voir `_examiner`). Le watermark
        etant un `max`, le lire sur les N derniers jours ecrits donne la meme
        valeur que sur toute la table, tant que la sonde couvre l'ecart entre
        le jour le plus recent ecrit et le creneau le plus recent ecrit. Sept
        jours laissent une marge tres large devant un batch qui tourne aux 2
        minutes ; la sonde s'elargit d'elle-meme si elle revient vide.
    lecteur_watermark_batch : callable, optional
        Rend la borne REELLEMENT traitee par le batch, ou ``None`` si elle est
        inconnue (voir l'en-tete du module). ``None`` choisit selon la source :
        une `SourceMemoire` n'a aucun batch derriere elle et la borne reste
        inconnue ; une source SQL installe le lecteur de production,
        `src.api.service_activite.watermark_batch`, qui resout le flux via
        `MYWAFACASH_BATCH_FLUX` et lit `batch_agregation_etat`. Aucune seconde
        logique de lecture SQL n'est ecrite ici. Un appelant qui SAIT sur quel
        flux il tourne passe `lecteur_watermark_batch_sql("son_flux")` plutot
        que de dependre d'une variable d'environnement du processus.

    Notes
    -----
    A chaque salve, les tables agregees fraichement lues sont posees sur
    l'instance EXISTANTE du predicteur, et ses grilles memorisees pour cette
    maille sont invalidees parce que l'historique a change. C'est le seul etat
    du predicteur que l'ordonnanceur touche ; les artefacts LightGBM charges,
    eux, sont preserves d'une salve a l'autre.
    """

    def __init__(
        self,
        source: SourceActivite,
        predicteur: Predicteur,
        entrees: dict[str, EntreeRoutage] | None = None,
        journal: JournalMailles | None = None,
        niveaux: tuple[str, ...] = ("15min", "heure"),
        fenetre_jours: int = 120,
        jours_sonde: int = 7,
        lecteur_watermark_batch=None,
    ) -> None:
        inconnus = sorted(set(niveaux) - NIVEAUX_CADENCES)
        if inconnus:
            raise ValueError(
                f"Ordonnanceur : maille(s) {inconnus} non cadencable(s). "
                f"Seules {sorted(NIVEAUX_CADENCES)} le sont. La maille 'jour' "
                f"sert les trois regles gelees de Classe 2, qui ont leur propre "
                f"chemin d'entree et ne se declenchent pas sur un watermark "
                f"intra-journalier."
            )
        self.source = source
        self.predicteur = predicteur
        self._entrees = entrees if entrees is not None else charger_registre()
        self.journal = journal if journal is not None else JournalMailles()
        self.niveaux = tuple(niveaux)
        self.fenetre_jours = int(fenetre_jours)
        self.jours_sonde = int(jours_sonde)
        if lecteur_watermark_batch is not None:
            self.lecteur_watermark_batch = lecteur_watermark_batch
        elif isinstance(source, SourceMemoire):
            # Une source EN MEMOIRE n'a pas de batch derriere elle : sa table
            # est fabriquee par un test ou un simulateur, et
            # `batch_agregation_etat` — qui decrit une base REELLE et souvent un
            # autre flux — n'a aucune autorite sur elle. Lui appliquer la borne
            # ferait dependre le resultat d'un etat SQL etranger a la fixture.
            # On rend donc `None` : borne inconnue, watermark de donnees seul,
            # exactement le comportement sur lequel P8-3 a ete gele.
            self.lecteur_watermark_batch = lambda: None
        else:
            self.lecteur_watermark_batch = _watermark_batch_defaut
        #: Derniere couverture BATCH lue, par maille, memorisee par
        #: `_borner_par_le_batch` au moment ou elle est deja lue. Elle est
        #: relayee au predicteur dans `_servir` pour corriger le faux retard des
        #: produits intermittents. La memoriser evite une SECONDE lecture SQL
        #: par salve, et surtout garantit que la borne servant a densifier est
        #: EXACTEMENT celle qui a borne l'instant cible — deux lectures
        #: successives pourraient differer si le batch avance entre-temps.
        #: `None` = couverture inconnue, donc aucune densification.
        self._couverture_batch: dict[str, pd.Timestamp | None] = {}

    # ------------------------------------------------------------------
    # Perimetre : construit depuis le registre, jamais ecrit en dur
    # ------------------------------------------------------------------

    def produits_de(self, niveau: str) -> list[str]:
        """Produits ACTIFS routes vers la strategie de cette maille.

        Trois filtres se cumulent, et chacun a sa raison :

        - la strategie, qui exclut les regles de Classe 2 (maille `jour`) ;
        - le statut `actif`, qui exclut les 25 produits hors perimetre — ils ne
          produisent aucune demande, donc aucun chargement de modele ;
        - la maille declaree, controle de coherence du registre.

        Aucun libelle n'apparait ici. Ajouter, retirer ou reclasser un produit
        se fait dans `config/routage_produits.yaml` et nulle part ailleurs.
        """
        strategie = STRATEGIE_PAR_NIVEAU[niveau]
        return sorted(
            entree.produit
            for entree in self._entrees.values()
            if entree.strategie_code == strategie
            and entree.est_servi
            and entree.maille == niveau
        )

    # ------------------------------------------------------------------
    # Declenchement
    # ------------------------------------------------------------------

    def executer(self) -> RapportOrdonnancement:
        """Examine chaque maille et sert celles qui sont devenues predictibles.

        Appelable aussi souvent qu'on veut — a chaque passage du batch, par
        exemple. C'est precisement ce que l'idempotence garantit : appeler dix
        fois sans nouvelle donnee produit une seule salve, celle du premier
        appel.
        """
        return RapportOrdonnancement(
            declenchements=tuple(self._examiner(niveau) for niveau in self.niveaux)
        )

    def _sonder_watermark(self, niveau: str) -> pd.Timestamp | None:
        """Lit la QUEUE de la table pour en deduire le watermark.

        Le watermark est un `max` sur `heure_debut`. Un `max` est insensible a
        la troncature des lignes ANCIENNES : lire les `jours_sonde` derniers
        jours ecrits donne donc exactement la meme valeur que lire toute la
        table — a condition que la sonde ne rate pas le jour le plus recent.

        L'ancre de la sonde est le dernier jour ECRIT (`source.ancre`), pas la
        date du jour. C'est la meme doctrine que le reste du module : ce qui
        commande est l'etat de la donnee, jamais l'horloge. Une base rejouee,
        une fixture historique ou un batch tres en retard rendraient une sonde
        calee sur `now()` systematiquement vide, et la feraient degenerer en
        lecture integrale — exactement ce que ce correctif supprime.

        Comme la borne SQL porte sur `date_plage` (un JOUR), la sonde couvre
        `jours_sonde` jours pleins en arriere depuis cette ancre. Le dernier
        creneau ecrit vit forcement dans le dernier jour ecrit : une sonde d'un
        seul jour suffirait deja, la marge n'est la que pour absorber une
        maille dont le dernier jour ne porterait aucune borne horaire.

        La valeur rendue est ensuite BORNEE par ce que le batch a reellement
        traite (voir `_borner_par_le_batch`, et l'en-tete du module pour le
        pourquoi).
        """
        ancre = self.source.ancre(niveau=niveau)
        if ancre is None:
            # Table vide pour cette maille : rien a dater, et surtout aucune
            # lecture large a declencher pour le constater.
            return None
        queue = self.source.lire(
            niveau=niveau,
            debut=pd.Timestamp(ancre).normalize()
            - pd.Timedelta(days=self.jours_sonde),
        )
        return self._borner_par_le_batch(watermark(queue, niveau), niveau)

    def _borner_par_le_batch(
        self, marque_donnees: pd.Timestamp | None, niveau: str
    ) -> pd.Timestamp | None:
        """``min(watermark_donnees, watermark_batch)`` — le plus prudent des deux.

        Le watermark de DONNEES peut depasser le traite, parce que la borne
        haute du lot est inclusive : une transaction posee exactement sur la
        frontiere ouvre le creneau suivant sans qu'il soit complet. Le
        watermark du BATCH ne le peut pas : il nomme l'instant jusqu'auquel
        toutes les transactions ont ete versees.

        Trois cas, et un seul deplace la valeur :

        - batch inconnu (``None``)   -> watermark de donnees, inchange. On ne
          fabrique aucune borne, et on ne bloque pas le declenchement sur une
          base momentanement illisible ;
        - batch >= donnees           -> watermark de donnees, inchange. C'est le
          cas NOMINAL : le batch a traite au-dela de ce qui est ecrit parce que
          les periodes vides n'ecrivent rien ;
        - batch <  donnees           -> watermark du batch. C'est le cas
          corrige : la donnee deborde le traite d'un creneau entame.

        Le `min` ne peut donc que RETENIR un declenchement. Il ne fait jamais
        reculer le watermark d'un appel a l'autre : le watermark batch est
        lui-meme monotone (`ecrire_etat`), et le watermark de donnees aussi.
        """
        if marque_donnees is None:
            self._couverture_batch[niveau] = None
            return None
        marque_batch = self.lecteur_watermark_batch()
        self._couverture_batch[niveau] = marque_batch
        if marque_batch is None:
            return marque_donnees
        # La borne du batch est un instant QUELCONQUE : le batch la recoit
        # telle quelle (`Batch.executer(borne_haute)`) et la persiste sans
        # l'aligner. Un watermark a 12:50 ne nomme aucune frontiere de creneau
        # 15 min ; le rendre tel quel produirait un instant cible que le
        # controle de fraicheur (tolerance ZERO) refuserait pour retard, sans
        # dire pourquoi. On descend donc au dernier debut de creneau ATTEINT :
        # a 12:50, tout ce qui est integralement traite s'arrete a 12:45.
        # L'operation est l'identite sur une borne deja alignee, donc sans
        # effet sur le cas nominal et sur la demarche par pas de 15 min.
        pas = PAS_PAR_NIVEAU[niveau]
        marque_batch = pd.Timestamp(marque_batch).floor(pas)
        if marque_batch >= marque_donnees:
            return marque_donnees
        logger.info(
            "Maille %r : watermark de donnees %s borne a %s par le batch "
            "(creneau entame, non integralement traite).",
            niveau,
            marque_donnees,
            marque_batch,
        )
        return marque_batch

    def _examiner(self, niveau: str) -> Declenchement:
        # Phase 1 — QUAND ? Une sonde bornee suffit a dater le watermark ; il
        # est inutile de rapatrier l'historique tant qu'on ignore encore s'il y
        # a quelque chose a servir.
        marque = self._sonder_watermark(niveau)

        if marque is None:
            return Declenchement(
                niveau=niveau,
                watermark=None,
                instant_cible=None,
                declenche=False,
                motif=(
                    f"aucune observation a la maille {niveau!r} : rien a "
                    f"declencher (et aucune valeur par defaut fabriquee)"
                ),
            )

        # Le watermark EST l'instant cible. Voir l'en-tete du module : c'est le
        # seul instant que la fraicheur et l'anti-fuite acceptent tous les deux.
        instant_cible = marque

        if self.journal.deja_servie(niveau, instant_cible):
            return Declenchement(
                niveau=niveau,
                watermark=marque,
                instant_cible=None,
                declenche=False,
                motif=(
                    f"maille {niveau!r} deja servie pour {instant_cible} : "
                    f"aucune nouvelle donnee depuis la derniere salve"
                ),
            )

        # Phase 2 — QUOI ? L'instant cible est connu : la fenetre d'historique
        # l'est donc aussi, et la lecture peut enfin etre bornee des deux cotes.
        resultats = self._servir(niveau, instant_cible)

        # La maille est marquee servie DES QU'ELLE A ETE TENTEE, y compris si
        # tous les produits ont ete refuses. Rejouer a l'identique produirait
        # exactement les memes refus : les rejouer en boucle a chaque passage
        # du batch serait du bruit, pas une seconde chance. La donnee qui
        # debloquerait ces refus fera avancer le watermark, donc changera
        # l'instant cible, donc rouvrira le declenchement.
        self.journal.marquer(niveau, instant_cible)

        return Declenchement(
            niveau=niveau,
            watermark=marque,
            instant_cible=instant_cible,
            declenche=True,
            motif=(
                f"watermark {marque} atteint : maille {niveau!r} predictible "
                f"pour [{instant_cible}, "
                f"{instant_cible + PAS_PAR_NIVEAU[niveau]}["
            ),
            resultats=tuple(resultats),
        )

    def _servir(
        self, niveau: str, instant_cible: pd.Timestamp
    ) -> list[ResultatPrevision]:
        """Alimente le predicteur et lui passe le lot. Aucun calcul metier ici.

        La chaine est celle qui existe deja, sans raccourci :

            source lue  ->  adapter_source_sql (P8-1B)  ->  tables agregees
              ->  Predicteur  ->  preparer_historique  ->  construire_features
              ->  LightGBM  ->  ResultatPrevision

        La fenetre est bornee des DEUX cotes, et les bornes descendent jusqu'a
        SQL : `lire(niveau, debut, fin)` produit un `WHERE date_plage BETWEEN`
        au lieu d'un `SELECT` de toute la table suivi d'un filtrage en Python.

        Les bornes SQL portent sur `date_plage`, donc sur le JOUR ; elles ne
        peuvent pas exprimer « avant 10:15 ». La borne haute SQL est par
        consequent posee au JOUR de l'instant cible (inclus), et le filtrage
        anti-fuite fin — au creneau — reste fait ici, a l'identique. SQL ne
        retire donc que des lignes que le filtre Python retirait deja : la
        fenetre remise au moteur est inchangee, ligne pour ligne.
        """
        produits = self.produits_de(niveau)
        if not produits:
            return []

        debut = (instant_cible - pd.Timedelta(days=self.fenetre_jours)).normalize()
        # Borne haute SQL : le jour de l'instant cible, INCLUS. Inclure ce jour
        # entier est indispensable — les creneaux du matin qui precedent
        # l'instant cible y vivent — et sans danger, le filtre au creneau
        # ci-dessous coupant ensuite exactement a `instant_cible`.
        source_lue = self.source.lire(
            niveau=niveau, debut=debut, fin=instant_cible.normalize()
        )
        if source_lue.empty:
            return []
        fenetre = source_lue[
            (source_lue["date_plage"] >= debut)
            # ANTI-LEAKAGE, premiere barriere : aucune ligne a `slot_start >=
            # instant_cible` ne quitte l'ordonnanceur. Le controle est refait
            # par `_verifier_anti_fuite` cote moteur ; le doublon est voulu,
            # il coute une comparaison et son absence couterait une fuite.
            & (pd.to_datetime(source_lue["heure_debut"]) < instant_cible)
        ]
        if fenetre.empty:
            return []

        table, _rapport = adapter_source_sql(fenetre, niveau=niveau)

        # L'instance de Predicteur est REUTILISEE : ses artefacts LightGBM
        # restent charges. Seules les tables changent, et les grilles preparees
        # qui en dependent doivent donc etre invalidees — les garder servirait
        # un historique perime pour un nouvel instant cible.
        self.predicteur._tables[niveau] = table
        # Couverture PROUVEE par le batch, relayee telle quelle. C'est bien la
        # borne du BATCH et jamais le watermark de DONNEES : celui-ci avance des
        # qu'un seul produit a une transaction et n'affirme rien sur les autres,
        # or c'est precisement sur les autres que porte la densification.
        self.predicteur._couverture[niveau] = self._couverture_batch.get(niveau)
        self.predicteur._grilles = {
            cle: valeur
            for cle, valeur in self.predicteur._grilles.items()
            if cle[0] != niveau
        }

        demandes = [
            DemandePrevision(produit=produit, instant=instant_cible, horizon=1)
            for produit in produits
        ]
        # `features=` n'est pas passe : chemin ferme depuis P7-1.
        resultats = self.predicteur.predire_lot(demandes)

        logger.info(
            "Maille %s : salve pour %s — %d produit(s), %d servi(s)",
            niveau,
            instant_cible,
            len(resultats),
            sum(1 for r in resultats if r.est_servi),
        )
        return resultats
