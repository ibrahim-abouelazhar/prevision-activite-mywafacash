"""Moteur d'AGREGATION DE MASSE, sans etat (etape 2 de la migration).

    dbo.raw_transactions
              -> SourceSql(inclure_row_id=False).lire()   (selection TEMPORELLE)
              -> AgregateurBatch.agreger()                (tout le comptage)
              -> verification des invariants de frontiere
              -> EcrivainMonitoring.ecrire()              (MERGE idempotent)
    dbo.monitoring_activite_produits

Ce module ne REIMPLEMENTE rien. Il n'y a toujours qu'une seule implementation
de l'agregation (`AgregateurBatch`) et une seule de l'ecriture
(`EcrivainMonitoring`) ; ce qui vit ici est l'ORCHESTRATION de masse : bornes,
decoupage en tranches, invariants de frontiere.

POURQUOI CE CHEMIN EST SANS ETAT
--------------------------------
`Batch.executer` est INCREMENTAL : il traite `]watermark, borne_haute]`, lit et
ecrit `dbo.batch_agregation_etat`, et rattrape les retardataires par `_row_id`.
C'est le bon comportement pour alimenter le present, et le mauvais pour
reconstruire le passe :

- il refuse une `borne_haute` anterieure au watermark (garde-fou volontaire) ;
- il deplacerait la borne que le dashboard, l'ordonnanceur et les profils
  lisent pour distinguer un vrai zero d'une ignorance.

Le chemin de masse, lui, ne connait NI watermark, NI `_row_id`, NI
retardataires. Sa periode est un PARAMETRE, pas un etat. Deux consequences
directes :

- il est rejouable et interruptible : le `MERGE` ecrit en VALEUR ABSOLUE, donc
  retraiter une periode deja traitee reecrit les memes comptages sans creer de
  doublon (unicite portee par `UX_monitoring_agregat`) ;
- son idempotence vient de la valeur absolue et de la cle unique, jamais d'un
  watermark.

Le `_row_id` n'est meme pas SELECTionne : la source de masse est construite
avec `inclure_row_id=False`, si bien qu'aucun `WHERE _row_id > ?` ne peut etre
emis. La selection est purement temporelle.

DEUX CONVENTIONS DE BORNES, ET C'EST VOULU
------------------------------------------
:func:`executer_masse` expose la convention EXTERNE, la seule qu'un appelant
doive connaitre :

    [date_debut, date_fin[   -- bornes a MINUIT, fin EXCLUE

`agreger_historique`, plus ancien et conserve tel quel pour la CLI, exprime la
meme chose en JOURNEES INCLUSES `[debut, fin]`. La traduction est faite une
fois, dans :func:`executer_masse`, et vaut `dernier_jour = date_fin - 1 jour`.

En dessous, `SourceTransactions.lire` a sa propre convention -- basse EXCLUE,
haute INCLUSE -- d'ou l':data:`EPSILON` ci-dessous. Ces trois conventions ne
sont jamais melangees : chacune est traduite a UNE frontiere precise.

LES TRANCHES SONT ALIGNEES SUR LE JOUR -- ce n'est pas un detail
----------------------------------------------------------------
`tranche_jours` borne la MEMOIRE : une annee represente ~5,9 M transactions,
qu'on ne charge pas d'un bloc. Le decoupage est PUREMENT TECHNIQUE -- il
n'introduit ni etat, ni reprise incrementale -- mais il ne peut pas tomber
n'importe ou.

Le batch ecrit une ligne par PERIODE (15 min, heure, ou jour). Si une frontiere
de tranche coupait une periode en deux, chaque moitie serait comptee seule,
puis ecrite EN VALEUR ABSOLUE : la seconde ecraserait la premiere au lieu de
s'y ajouter, et la periode serait sous-comptee sans qu'aucune erreur ne soit
levee. C'est le piege exact que le mode « valeur absolue » cree.

Les trois mailles sont toutes CONTENUES dans une journee. Aligner les
frontieres sur minuit suffit donc a garantir qu'aucune periode n'est a cheval,
quelle que soit la valeur de `tranche_jours`. C'est pourquoi les bornes de
:func:`executer_masse` sont REFUSEES si elles ne sont pas a minuit, plutot
qu'arrondies en silence.

POURQUOI PAS `recalculer()`
---------------------------
`AgregateurBatch.recalculer` existe parce que la fenetre du batch temps reel
coupe presque toujours un creneau de 15 minutes en cours : il faut alors
recompter la periode ENTIERE pour ne pas ecrire un total partiel. La masse n'a
pas ce probleme -- ses bornes sont des minuits, donc toutes ses periodes sont
COMPLETES par construction. Un recalcul serait une seconde lecture de la meme
plage pour le meme resultat.

CE QUE CE MODULE NE FAIT JAMAIS
-------------------------------
- il n'appelle PAS `Batch.executer` ;
- il ne LIT ni n'ECRIT `dbo.batch_agregation_etat` : le watermark d'aucun flux
  ne bouge, ni en avant ni en arriere ;
- il n'appelle PAS `lire_retardataires` ;
- il n'ouvre JAMAIS `dbo.monitoring_predictions` ;
- il ne touche PAS aux profils : la chaine s'arrete au monitoring, et
  l'alimentation des profils reste un traitement separe qui LIT le monitoring ;
- il n'emet aucun `DELETE`, aucun `TRUNCATE`, aucune reinitialisation. La seule
  ecriture est le `MERGE` de `EcrivainMonitoring`.

`dry_run` LIT ET AGREGE, MAIS N'ECRIT RIEN
------------------------------------------
Le dry-run va volontairement jusqu'au bout du calcul : c'est la seule facon de
detecter AVANT le backfill reel un libelle absent du referentiel, sur lequel
`AgregateurBatch` leve `BatchInvalide`. En dry-run, l'ecrivain n'est meme pas
CONSTRUIT : l'absence d'ecriture n'est pas une precaution conditionnelle, c'est
l'absence de l'objet capable d'ecrire.

LIMITES CONNUES, ASSUMEES ICI
-----------------------------
1. **Periode sans transaction : rien n'est ecrit.** Aucun agregat n'est
   produit, donc aucun `MERGE`. Le monitoring ne portera pas de ligne a zero
   pour cette periode : l'absence de ligne y reste indistinguable d'une
   ignorance, et c'est le watermark du batch -- que ce chemin ne touche pas --
   qui porte ailleurs cette distinction.
2. **Une cle qui DISPARAIT de la source conserve son ancienne valeur.** Le
   `MERGE` ecrit les cles PRESENTES dans l'agregat ; il ne supprime pas celles
   qui n'y sont plus. Si toutes les transactions d'un produit sont effacees de
   la source, l'ancien comptage reste en base. Corriger cela demanderait un
   effacement borne a la periode, decision non prise a ce stade.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import pandas as pd

from src.data.batch_agregation import (
    AgregateurBatch,
    BatchInvalide,
    EcrivainMonitoring,
)
from src.data.source_transactions import SourceSql, SourceTransactions

logger = logging.getLogger("agregation_masse")

#: Epsilon des bornes. `SourceTransactions.lire` lit `]borne_basse,
#: borne_haute]` : la borne basse est EXCLUE. Pour qu'une tranche contienne son
#: propre minuit, sa borne basse est donc « minuit moins epsilon ».
#:
#: La convention n'est pas inventee ici : `AgregateurBatch.recalculer` recule
#: deja sa borne basse d'une seconde pour la meme raison. Une MICROseconde est
#: retenue plutot qu'une seconde parce qu'elle est plus serree — l'intervalle
#: reellement exclu au bord haut est mille fois plus petit — et parce que
#: `MN_date_op` est renseignee a la seconde dans la source.
EPSILON = pd.Timedelta(microseconds=1)


class PlageInvalide(ValueError):
    """Arguments de plage incoherents. Levee AVANT toute lecture."""


# ---------------------------------------------------------------------------
# Decoupage
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Tranche:
    """Une tranche de backfill, bornes de JOURS et bornes de REQUETE.

    Les deux couples ne disent pas la meme chose et ne doivent pas etre
    confondus :

    ``premier_jour`` / ``dernier_jour``
        les journees couvertes, bornes INCLUSES. C'est ce qu'on journalise, et
        ce qui sert a verifier que l'agregat ne deborde pas.
    ``borne_basse`` / ``borne_haute``
        les bornes passees a `SourceTransactions.lire`, dans SA convention :
        basse EXCLUE, haute INCLUSE.
    """

    numero: int
    premier_jour: pd.Timestamp
    dernier_jour: pd.Timestamp

    @property
    def borne_basse(self) -> pd.Timestamp:
        """Minuit du premier jour, moins epsilon : le minuit est INCLUS."""
        return self.premier_jour - EPSILON

    @property
    def borne_haute(self) -> pd.Timestamp:
        """Juste avant le minuit du lendemain : ce minuit appartient a la
        tranche SUIVANTE, et a elle seule."""
        return self.dernier_jour + pd.Timedelta(days=1) - EPSILON

    @property
    def nb_jours(self) -> int:
        return int((self.dernier_jour - self.premier_jour).days) + 1

    def __str__(self) -> str:
        return (
            f"tranche {self.numero:>3} : {self.premier_jour.date()} -> "
            f"{self.dernier_jour.date()} ({self.nb_jours} j)"
        )


def decouper_en_tranches(
    debut: pd.Timestamp | str, fin: pd.Timestamp | str, tranche_jours: int
) -> list[Tranche]:
    """Decoupe ``[debut, fin]`` en tranches contigues alignees sur le jour.

    Les bornes de requete successives se CHAINENT : la borne haute d'une
    tranche est exactement la borne basse de la suivante. Comme la premiere est
    incluse et la seconde exclue, l'union des tranches couvre `[debut, fin]`
    sans trou et sans recouvrement — aucune transaction n'est perdue, aucune
    n'est comptee deux fois.

    La derniere tranche peut etre plus courte : elle s'arrete a `fin`, jamais
    au-dela.
    """
    debut_ts = pd.Timestamp(debut).normalize()
    fin_ts = pd.Timestamp(fin).normalize()

    if tranche_jours < 1:
        raise PlageInvalide(
            f"--tranche-jours vaut {tranche_jours} : il faut au moins 1 jour."
        )
    if fin_ts < debut_ts:
        raise PlageInvalide(
            f"Plage vide : --fin {fin_ts.date()} est anterieure a "
            f"--debut {debut_ts.date()}."
        )

    tranches: list[Tranche] = []
    premier = debut_ts
    numero = 1
    while premier <= fin_ts:
        dernier = min(premier + pd.Timedelta(days=tranche_jours - 1), fin_ts)
        tranches.append(Tranche(numero=numero, premier_jour=premier, dernier_jour=dernier))
        premier = dernier + pd.Timedelta(days=1)
        numero += 1
    return tranches


# ---------------------------------------------------------------------------
# Rapports
# ---------------------------------------------------------------------------


@dataclass
class RapportTranche:
    """Constat d'une tranche, destine au journal et aux controles."""

    tranche: Tranche
    transactions_lues: int = 0
    lignes_agregees: int = 0
    transactions_agregees: int = 0
    niveaux: dict[str, int] = field(default_factory=dict)
    inserees: int = 0
    mises_a_jour: int = 0
    inchangees: int = 0
    secondes: float = 0.0
    ecrit: bool = False
    echec: str | None = None

    @property
    def succes(self) -> bool:
        return self.echec is None

    def resume(self) -> str:
        if self.echec is not None:
            return f"{self.tranche} | ECHEC : {self.echec}"
        detail = " ".join(
            f"{niveau}={nombre}" for niveau, nombre in sorted(self.niveaux.items())
        )
        ecriture = (
            f"I={self.inserees} U={self.mises_a_jour} ={self.inchangees}"
            if self.ecrit
            else "DRY-RUN (aucune ecriture)"
        )
        return (
            f"{self.tranche} | {self.transactions_lues:>8} tx lues | "
            f"{self.lignes_agregees:>6} lignes [{detail}] | {ecriture} | "
            f"{self.secondes:.1f} s | OK"
        )


@dataclass
class RapportGlobal:
    """Cumul des tranches."""

    tranches: list[RapportTranche] = field(default_factory=list)
    secondes: float = 0.0
    ecrit: bool = False

    @property
    def transactions_lues(self) -> int:
        return sum(r.transactions_lues for r in self.tranches)

    @property
    def lignes_agregees(self) -> int:
        return sum(r.lignes_agregees for r in self.tranches)

    @property
    def transactions_agregees(self) -> int:
        return sum(r.transactions_agregees for r in self.tranches)

    @property
    def inserees(self) -> int:
        return sum(r.inserees for r in self.tranches)

    @property
    def mises_a_jour(self) -> int:
        return sum(r.mises_a_jour for r in self.tranches)

    @property
    def inchangees(self) -> int:
        return sum(r.inchangees for r in self.tranches)

    @property
    def echecs(self) -> list[RapportTranche]:
        return [r for r in self.tranches if not r.succes]


# ---------------------------------------------------------------------------
# Traitement
# ---------------------------------------------------------------------------


def _verifier_agregat(agregat: pd.DataFrame, tranche: Tranche, lues: int) -> None:
    """Deux invariants de FRONTIERE, verifies a chaque tranche.

    1. **Conservation.** La somme des comptages egale le nombre de transactions
       lues. `agreger` compte chaque ligne une fois et une seule ; un ecart
       signalerait une ligne perdue ou dupliquee par le decoupage.
    2. **Confinement.** Aucune `date_plage` ne sort des journees de la tranche.
       Une periode d'un jour voisin prouverait qu'une frontiere a coupe une
       periode en deux — le defaut que l'alignement sur minuit existe pour
       empecher, et qui serait autrement SILENCIEUX (l'ecriture en valeur
       absolue ecraserait la moitie deja ecrite).

    Ces controles ne remplacent pas ceux d'`AgregateurBatch` : ils portent sur
    le DECOUPAGE, qui est la seule chose que ce script ajoute.
    """
    if agregat.empty:
        return

    total = int(agregat["nb_transactions"].sum())
    if total != lues:
        raise BatchInvalide(
            f"{tranche} : {lues} transaction(s) lue(s) mais {total} comptee(s) "
            "dans l'agregat. Le decoupage a perdu ou duplique des lignes."
        )

    dates = pd.to_datetime(agregat["date_plage"])
    hors = dates[(dates < tranche.premier_jour) | (dates > tranche.dernier_jour)]
    if len(hors):
        raise BatchInvalide(
            f"{tranche} : {len(hors)} periode(s) hors des journees de la "
            f"tranche (ex. {hors.iloc[0].date()}). Une frontiere a coupe une "
            "periode : le comptage serait ecrase, pas complete."
        )


def traiter_tranche(
    tranche: Tranche,
    source: SourceTransactions,
    agregateur: AgregateurBatch,
    ecrivain=None,
) -> RapportTranche:
    """Lit, agrege, et ecrit UNE tranche. ``ecrivain=None`` = dry-run.

    Aucune exception n'est rattrapee ici : un libelle inconnu doit remonter et
    arreter le traitement, pas etre journalise puis oublie. C'est
    `agreger_historique` qui decide de la suite.
    """
    depart = time.perf_counter()
    rapport = RapportTranche(tranche=tranche, ecrit=ecrivain is not None)

    lot = source.lire(tranche.borne_basse, tranche.borne_haute)
    rapport.transactions_lues = len(lot.transactions)

    if lot.est_vide:
        rapport.secondes = time.perf_counter() - depart
        return rapport

    agregat = agregateur.agreger(lot.transactions)
    _verifier_agregat(agregat, tranche, rapport.transactions_lues)

    rapport.lignes_agregees = len(agregat)
    rapport.transactions_agregees = int(agregat["nb_transactions"].sum())
    rapport.niveaux = {
        str(niveau): int(nombre)
        for niveau, nombre in agregat["niveau_agregation"].value_counts().items()
    }

    if ecrivain is not None:
        compteurs = ecrivain.ecrire(agregat)
        rapport.inserees = compteurs["inserees"]
        rapport.mises_a_jour = compteurs["mises_a_jour"]
        rapport.inchangees = compteurs["inchangees"]

    rapport.secondes = time.perf_counter() - depart
    return rapport


def agreger_historique(
    debut: pd.Timestamp | str,
    fin: pd.Timestamp | str,
    tranche_jours: int,
    dry_run: bool = False,
    source: SourceTransactions | None = None,
    agregateur: AgregateurBatch | None = None,
    ecrivain=None,
) -> RapportGlobal:
    """Backfill de ``[debut, fin]``, tranche par tranche.

    Parameters
    ----------
    dry_run : bool
        `True` n'ECRIT rien : l'ecrivain n'est meme pas construit. La lecture et
        l'agregation ont lieu quand meme — c'est ce qui donne au dry-run son
        pouvoir de detection.
    source, agregateur, ecrivain : optional
        Injectables pour les tests. Par defaut : `SourceSql`, `AgregateurBatch`
        et, hors dry-run, `EcrivainMonitoring`. Aucune de ces classes n'est
        redefinie ici.

    Notes
    -----
    Une tranche en echec ARRETE le traitement. Poursuivre laisserait un
    historique troue dont rien ne dirait ou : les tranches deja ecrites le
    restent (le `MERGE` les rend simplement reecrivables), et relancer la meme
    commande apres correction reprend proprement.
    """
    tranches = decouper_en_tranches(debut, fin, tranche_jours)

    if source is None:
        source = source_masse()
    if agregateur is None:
        agregateur = AgregateurBatch()
    if dry_run:
        # L'ecrivain n'est pas construit : en dry-run, rien dans ce processus
        # ne SAIT ecrire dans la table cible.
        ecrivain = None
    elif ecrivain is None:
        ecrivain = EcrivainMonitoring()

    global_ = RapportGlobal(ecrit=ecrivain is not None)
    depart = time.perf_counter()

    for tranche in tranches:
        try:
            rapport = traiter_tranche(tranche, source, agregateur, ecrivain)
        except Exception as erreur:  # noqa: BLE001 - journalise puis relance
            echec = RapportTranche(tranche=tranche, echec=str(erreur))
            global_.tranches.append(echec)
            global_.secondes = time.perf_counter() - depart
            logger.error("%s", echec.resume())
            raise
        global_.tranches.append(rapport)
        logger.info("%s", rapport.resume())

    global_.secondes = time.perf_counter() - depart
    return global_


# ---------------------------------------------------------------------------
# Interface de masse
# ---------------------------------------------------------------------------


def source_masse(table: str | None = None) -> SourceSql:
    """Source du chemin de masse : lecture TEMPORELLE, sans `_row_id`.

    `inclure_row_id=False` n'est pas une optimisation de colonnes : c'est la
    garantie STRUCTURELLE qu'aucun `WHERE _row_id > ?` ne peut etre emis par ce
    chemin, et que `lire_retardataires` y leve plutot que de s'executer.
    """
    return SourceSql(table=table, inclure_row_id=False)


def _exiger_minuit(nom: str, valeur: pd.Timestamp) -> pd.Timestamp:
    """Refuse une borne qui n'est pas un minuit. N'arrondit JAMAIS.

    Arrondir en silence donnerait une periode INCOMPLETE ecrite en valeur
    absolue -- exactement le sous-comptage muet que l'alignement existe pour
    empecher. Mieux vaut refuser l'appel que produire un agregat faux.
    """
    if valeur != valeur.normalize():
        raise PlageInvalide(
            f"{nom} = {valeur} n'est pas aligne sur minuit. Les bornes de "
            "l'agregation de masse delimitent des JOURNEES completes : une "
            "borne intermediaire couperait une periode, dont le comptage "
            "partiel ecraserait le comptage complet. Aucune date n'est "
            "arrondie en silence."
        )
    return valeur


def executer_masse(
    date_debut: pd.Timestamp | str,
    date_fin: pd.Timestamp | str,
    tranche_jours: int = 7,
    dry_run: bool = False,
    source: SourceTransactions | None = None,
    agregateur: AgregateurBatch | None = None,
    ecrivain=None,
) -> RapportGlobal:
    """Agrege ``[date_debut, date_fin[`` en une seule passe, SANS ETAT.

    C'est l'interface de masse. Elle n'a besoin de rien d'autre que sa periode :
    ni watermark lu, ni watermark ecrit, ni `_row_id`, ni retardataires.

    Parameters
    ----------
    date_debut : pandas.Timestamp or str
        Debut INCLUS. Doit etre a minuit.
    date_fin : pandas.Timestamp or str
        Fin EXCLUE. Doit etre a minuit. Une transaction datee exactement de
        `date_fin` appartient a la periode SUIVANTE, et a elle seule : c'est ce
        qui permet d'enchainer deux appels sans double comptage.
    tranche_jours : int, default 7
        Taille des tranches de lecture. Levier de MEMOIRE uniquement : le
        decoupage est purement technique et ne cree aucune reprise
        incrementale. Le resultat final ne depend pas de sa valeur.
    dry_run : bool, default False
        `True` lit et agrege sans rien ecrire (l'ecrivain n'est pas construit).
    source, agregateur, ecrivain : optional
        Injectables pour les tests. Par defaut : :func:`source_masse`,
        `AgregateurBatch`, et hors dry-run `EcrivainMonitoring`.

    Returns
    -------
    RapportGlobal
        Cumul des tranches. Une periode sans aucune transaction rend un rapport
        valide a zero : ce n'est pas une erreur, et rien n'est ecrit (voir la
        limite 1 dans la docstring du module).

    Raises
    ------
    PlageInvalide
        Bornes non alignees sur minuit, `date_debut >= date_fin`, ou
        `tranche_jours < 1`. Toutes ces verifications ont lieu AVANT la moindre
        lecture : un appel invalide ne touche jamais la base.

    Examples
    --------
    ``executer_masse("2026-05-01", "2026-05-07")`` traite du 1er au 6 mai
    inclus. Une transaction du 07/05 a 00:00:00 en est EXCLUE.
    """
    debut = _exiger_minuit("date_debut", pd.Timestamp(date_debut))
    fin = _exiger_minuit("date_fin", pd.Timestamp(date_fin))

    if debut >= fin:
        raise PlageInvalide(
            f"Plage vide : date_debut {debut} n'est pas anterieure a date_fin "
            f"{fin}. La convention est [date_debut, date_fin[, donc une plage "
            "d'au moins une journee."
        )
    if tranche_jours < 1:
        raise PlageInvalide(
            f"tranche_jours vaut {tranche_jours} : il faut au moins 1 jour."
        )

    # Traduction UNIQUE de la convention externe [debut, fin[ vers la
    # convention interne en journees incluses [debut, dernier_jour].
    dernier_jour = fin - pd.Timedelta(days=1)

    return agreger_historique(
        debut,
        dernier_jour,
        tranche_jours=tranche_jours,
        dry_run=dry_run,
        source=source,
        agregateur=agregateur,
        ecrivain=ecrivain,
    )
