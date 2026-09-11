"""Chemin TEMPS REEL V1, sans etat de decoupage (etape 4 de la migration).

    T (horloge du cycle)
              -> debut = T - fenetre
              -> SourceSql(inclure_row_id=False).lire()   (selection TEMPORELLE)
              -> AgregateurBatch.agreger()
              -> AgregateurBatch.recalculer(horizon=T - EPSILON)
              -> EcrivainMonitoring.ecrire()               (MERGE idempotent)
              -> ecrire_succes_temps_reel(...)             (temoin de COUVERTURE)

Comme :mod:`src.data.agregation_masse`, ce module ne REIMPLEMENTE rien : il
n'existe toujours qu'une seule agregation (`AgregateurBatch`) et qu'une seule
ecriture (`EcrivainMonitoring`). Ce qui vit ici est l'ORCHESTRATION d'un cycle.

LE CALCUL EST SANS ETAT, LA PUBLICATION EST AVEC ETAT
-----------------------------------------------------
C'est la decision d'architecture de cette etape, et la distinction est la seule
chose qu'il faut retenir de ce module :

- la FENETRE d'un cycle est deduite de `T`, et de `T` seul :

      fenetre_lue = [T - fenetre, T[

  Aucune lecture d'etat n'y participe. Deux cycles rapproches produisent donc
  des fenetres qui SE CHEVAUCHENT, volontairement (voir plus bas) ;

- `derniere_borne_fin` est un TEMOIN de couverture, ecrit APRES un cycle
  reussi, a l'usage exclusif de l'aval (API, dashboard, profils) : il leur
  permet de distinguer « periode couverte, zero transaction » (⇒ `0`) de
  « periode non couverte » (⇒ `null`).

`derniere_borne_fin` n'est JAMAIS relu pour calculer `debut`. Le faire
transformerait ce chemin en watermark deguise, avec la fragilite que la V1
existe pour eviter : un temoin en retard (panne entre le MERGE et l'ecriture de
l'etat) ferait alors RELIRE une plage deja traitee, et surtout un temoin en
avance ferait SAUTER une plage — un trou muet dans le monitoring.

POURQUOI LE CHEVAUCHEMENT EST SANS DANGER
-----------------------------------------
Cycle 1 a `T=10:02` lit `[09:32, 10:02[` ; cycle 2 a `T=10:04` lit
`[09:34, 10:04[`. Les 28 minutes communes sont relues, et c'est voulu : le
`MERGE` de `EcrivainMonitoring` ecrit en VALEUR ABSOLUE, jamais en delta. Une
periode relue est donc REECRITE a la meme valeur, pas additionnee. La
convergence ne vient pas d'un decoupage exact des fenetres — elle vient de la
valeur absolue et de la cle unique `UX_monitoring_agregat`.

TROIS CONVENTIONS DE BORNES, TRADUITES CHACUNE UNE FOIS
-------------------------------------------------------
1. convention EXTERNE de ce module, la seule qu'un appelant doive connaitre :

       [T - fenetre, T[      -- debut INCLUS, T EXCLU

2. convention de `SourceTransactions.lire(a, b)`, inchangee :

       ]a, b]                -- basse EXCLUE, haute INCLUSE

   d'ou l'unique traduction, dans :func:`executer_temps_reel` :

       lire(debut - EPSILON, T - EPSILON)   ⇒   debut <= MN_date_op < T

3. convention d'`AgregateurBatch.recalculer(horizon=...)`, dont l'horizon est
   une borne haute INCLUSE — d'ou `horizon = T - EPSILON` et non `horizon = T`.

`T` EXCLU JUSQU'AU BOUT, RECALCUL COMPRIS
-----------------------------------------
Le piege est reel et silencieux. Une periode de 15 minutes est presque toujours
a cheval sur `T` : `recalculer` relit donc la periode ENTIERE pour ecrire un
total non partiel, et cette relecture est bornee par `horizon`. Avec
`horizon=T`, une transaction datee EXACTEMENT de `T` — exclue de la fenetre du
cycle par la convention 1 — serait reintroduite par le recalcul. Le comptage
ecrit ne correspondrait alors a aucune fenetre : ni `[debut, T[`, ni
`[debut, T]`. Elle appartient au cycle SUIVANT, et a lui seul.

CE QUE CE MODULE NE FAIT JAMAIS
-------------------------------
- il n'appelle PAS `Batch.executer`, laisse strictement intact ;
- il ne LIT ni n'ECRIT `dbo.batch_agregation_etat` : le watermark historique ne
  bouge pas, ni en avant ni en arriere ;
- il n'appelle PAS `lire_etat_temps_reel` : rien, dans ce module, ne LIT l'etat ;
- il n'appelle PAS `lire_retardataires`, et ne SELECTionne pas `_row_id` : la
  source est construite avec `inclure_row_id=False`, ce qui rend un
  `WHERE _row_id > ?` structurellement inemettable ;
- il n'ouvre JAMAIS `dbo.monitoring_predictions`, ne touche pas aux profils,
  n'emet aucun `DELETE` ni `TRUNCATE`.

LIMITES V1, ASSUMEES
--------------------
1. **Une transaction inseree APRES le passage de sa fenetre est manquee.** Sans
   `_row_id`, ce chemin ne peut pas voir une ligne apparue sous une plage deja
   lue. La fenetre de 30 minutes est la seule tolerance : elle rattrape les
   retards INFERIEURS a sa largeur. C'est une decision, pas un oubli ; le
   rattrapage des retardataires reste au chemin historique.
2. **Une periode sans transaction ne recoit aucune ligne.** Aucun agregat, donc
   aucun `MERGE`. C'est precisement le temoin de couverture qui porte
   l'information « cette plage a bien ete regardee, et elle etait vide ».
3. **Une cle qui DISPARAIT de la source conserve son ancienne valeur** : le
   `MERGE` ecrit les cles presentes, il ne supprime pas les autres.
4. **Aucune protection de concurrence.** Deux workers sur le meme flux
   ecriraient les memes valeurs absolues (donc sans corruption du comptage),
   mais rien n'ordonne ici leurs temoins de couverture. Le verrou
   (`sp_getapplock`, nomme sur le flux) appartient a l'etape du worker.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import pandas as pd

from src.data.batch_agregation import (
    AgregateurBatch,
    EcrivainMonitoring,
)
from src.data.source_transactions import SourceSql, SourceTransactions

logger = logging.getLogger("agregation_temps_reel")

#: Epsilon des bornes, identique a celui de :mod:`src.data.agregation_masse` :
#: `SourceTransactions.lire` EXCLUT sa borne basse et INCLUT sa borne haute.
#: Une MICROseconde plutot qu'une seconde parce qu'elle est plus serree —
#: l'intervalle reellement retire au bord haut est mille fois plus petit — et
#: parce que `MN_date_op` est renseignee a la seconde dans la source.
EPSILON = pd.Timedelta(microseconds=1)

#: Largeur par defaut de la fenetre d'un cycle. Elle ne DECOUPE rien : elle
#: fixe la PROFONDEUR relue a chaque cycle, donc la tolerance au retard (limite
#: 1 de la docstring du module) et le cout d'un cycle.
FENETRE_DEFAUT = pd.Timedelta(minutes=30)


class CycleInvalide(ValueError):
    """Arguments de cycle incoherents. Levee AVANT toute lecture SQL."""


def source_temps_reel(table: str | None = None) -> SourceSql:
    """Source du chemin temps reel : lecture TEMPORELLE, sans `_row_id`.

    Meme choix que :func:`src.data.agregation_masse.source_masse`, pour la meme
    raison : `inclure_row_id=False` n'economise pas une colonne, il garantit
    STRUCTURELLEMENT qu'aucun `WHERE _row_id > ?` ne peut etre emis par ce
    chemin, et que `lire_retardataires` y leve plutot que de s'executer.
    """
    return SourceSql(table=table, inclure_row_id=False)


def _flux_defaut() -> str:
    """Flux de ce cycle, resolu par la convention DEJA etablie du projet.

    L'API, `alimenter_profils` et `prevoir_jour` resolvent tous leur flux par
    `flux_batch()`, donc par `MYWAFACASH_BATCH_FLUX` (defaut `demo_p8_6a`).
    Inventer ici une constante differente ferait ecrire le worker sur un flux
    que l'API ne lit pas : le dashboard bornerait ses series sur une couverture
    sans rapport, SANS aucune erreur. On reutilise donc la meme resolution.

    L'import est fait dans la fonction, et non au chargement du module : la
    couche `src.data` ne doit pas dependre de `src.api` pour etre importable.
    """
    from src.api.service_activite import flux_batch

    return flux_batch()


@dataclass
class RapportTempsReel:
    """Constat d'UN cycle temps reel.

    Volontairement distinct de `RapportBatch` : celui-ci porte
    `watermark_row_id` et `retardataires`, deux notions qui n'existent pas sur
    ce chemin. Les y laisser a zero laisserait croire qu'elles ont ete
    evaluees.

    Attributes
    ----------
    T : pandas.Timestamp
        Instant du cycle. Borne haute EXCLUE de la fenetre.
    debut : pandas.Timestamp
        Borne basse INCLUSE, valant toujours ``T - fenetre``.
    fenetre : pandas.Timedelta
        Largeur relue.
    transactions_lues : int
        Lignes ramenees par la fenetre. ``0`` est un cycle REUSSI, pas un echec.
    periodes_touchees : int
        Lignes de l'agregat du lot, donc periodes a recalculer.
    transactions_agregees : int
        Somme des comptages ECRITS. Elle est normalement SUPERIEURE a
        `transactions_lues` : le recalcul recompte les periodes touchees en
        ENTIER, y compris leur part anterieure a `debut`.
    niveaux : dict
        Nombre de periodes touchees par maille.
    inserees, mises_a_jour, inchangees : int
        Retour du `MERGE`. Tous a zero en dry-run et sur un cycle vide.
    dry_run : bool
        ``True`` quand aucun ecrivain n'a ete fourni : ni MERGE, ni temoin.
    couverture_publiee : bool
        ``True`` si et seulement si `derniere_borne_fin = T` a ete ecrit. C'est
        la seule affirmation « ce cycle est reellement termine avec succes ».
    secondes : float
        Duree du cycle.
    """

    T: pd.Timestamp
    debut: pd.Timestamp
    fenetre: pd.Timedelta
    transactions_lues: int = 0
    periodes_touchees: int = 0
    transactions_agregees: int = 0
    niveaux: dict[str, int] = field(default_factory=dict)
    inserees: int = 0
    mises_a_jour: int = 0
    inchangees: int = 0
    dry_run: bool = False
    couverture_publiee: bool = False
    secondes: float = 0.0

    @property
    def cycle_vide(self) -> bool:
        """Fenetre sans aucune transaction. Un SUCCES, pas une anomalie."""
        return self.transactions_lues == 0

    def resume(self) -> str:
        ecriture = (
            "DRY-RUN (aucune ecriture)"
            if self.dry_run
            else f"I={self.inserees} U={self.mises_a_jour} ={self.inchangees}"
        )
        detail = " ".join(f"{n}={c}" for n, c in sorted(self.niveaux.items()))
        return (
            f"[{self.debut}, {self.T}[ | {self.transactions_lues:>6} tx lues | "
            f"{self.periodes_touchees:>5} periodes [{detail}] | {ecriture} | "
            f"couverture={'T' if self.couverture_publiee else '-'} | "
            f"{self.secondes:.2f} s"
        )


def executer_temps_reel(
    T: pd.Timestamp | str,
    source: SourceTransactions | None = None,
    agregateur: AgregateurBatch | None = None,
    ecrivain=None,
    fenetre: pd.Timedelta = FENETRE_DEFAUT,
    flux: str | None = None,
) -> RapportTempsReel:
    """Traite UN cycle temps reel sur ``[T - fenetre, T[``.

    Parameters
    ----------
    T : pandas.Timestamp or str
        Instant du cycle, borne haute EXCLUE. Une transaction datee exactement
        de `T` appartient au cycle SUIVANT, et a lui seul — recalcul compris.
    source, agregateur, ecrivain : optional
        Injectables pour les tests. Par defaut : :func:`source_temps_reel`,
        `AgregateurBatch`, `EcrivainMonitoring`. ``ecrivain=None`` explicite
        n'est pas un defaut manquant, c'est le DRY-RUN : sans ecrivain, rien
        dans ce processus ne SAIT ecrire — ni les agregats, ni le temoin.
    fenetre : pandas.Timedelta, default 30 minutes
        Profondeur relue. Doit etre strictement positive.
    flux : str, optional
        Flux du temoin de couverture. Par defaut :func:`_flux_defaut`, resolu
        comme partout ailleurs par `MYWAFACASH_BATCH_FLUX`.

    Returns
    -------
    RapportTempsReel

    Raises
    ------
    CycleInvalide
        `T` non interpretable ou `NaT`, ou `fenetre <= 0`. Ces controles ont
        lieu AVANT la moindre lecture : un appel invalide ne touche pas la base.
    Exception
        Toute erreur de lecture, d'agregation, de recalcul ou d'ecriture est
        LAISSEE REMONTER, et la couverture n'est alors pas publiee. Le temoin
        doit signifier « ce cycle est reellement termine avec succes », jamais
        « le worker a essaye ce cycle » — c'est a l'appelant (le worker) de
        tracer l'echec, via `ecrire_echec_temps_reel`, qui ne touche pas a la
        couverture.

    Notes
    -----
    L'ordre des deux ecritures est significatif et ne doit pas etre inverse :
    le `MERGE` monitoring d'abord, le temoin de couverture ENSUITE. Une panne
    entre les deux laisse des donnees ecrites et un temoin en retard — que le
    cycle suivant corrige en relisant, sans effet grace a la valeur absolue.
    L'ordre inverse laisserait un temoin affirmant « couvert » devant des
    donnees absentes, et l'aval afficherait un `0` mesure a la place d'un
    `null`.
    """
    depart = time.perf_counter()

    # -- 1/2. Validation, AVANT toute lecture -------------------------------
    try:
        instant = pd.Timestamp(T)
    except (TypeError, ValueError) as erreur:
        raise CycleInvalide(f"T = {T!r} n'est pas un instant : {erreur}") from erreur
    if instant is pd.NaT or pd.isna(instant):
        raise CycleInvalide(
            "T vaut NaT : un cycle temps reel exige un instant connu. Une "
            "fenetre calculee depuis NaT ne lirait rien tout en ayant l'air "
            "de reussir, et publierait une couverture inexploitable."
        )

    largeur = pd.Timedelta(fenetre)
    if pd.isna(largeur) or largeur <= pd.Timedelta(0):
        raise CycleInvalide(
            f"fenetre = {fenetre!r} n'est pas strictement positive. Une "
            "fenetre nulle ou negative rendrait un cycle systematiquement "
            "vide, qui publierait pourtant une couverture : le monitoring "
            "serait declare a jour sans avoir jamais rien lu."
        )

    # -- 3. Fenetre, deduite de T et de T SEUL ------------------------------
    debut = instant - largeur

    if source is None:
        source = source_temps_reel()
    if agregateur is None:
        agregateur = AgregateurBatch()

    rapport = RapportTempsReel(
        T=instant, debut=debut, fenetre=largeur, dry_run=ecrivain is None
    )
    if flux is None and ecrivain is not None:
        flux = _flux_defaut()

    # -- 4. Lecture. UNIQUE traduction [debut, T[  ->  ]a, b] ---------------
    lot = source.lire(debut - EPSILON, instant - EPSILON)
    rapport.transactions_lues = len(lot.transactions)

    # -- 5. Cycle vide : aucun MERGE, mais couverture publiee ---------------
    #
    # Une fenetre vide n'est pas une erreur : c'est un cycle reussi a zero
    # transaction. Ne rien publier laisserait l'aval incapable de distinguer
    # « nuit calme » de « worker arrete » — exactement la question que le
    # temoin existe pour trancher. L'ecrivain n'est meme pas sollicite pour
    # les agregats : il n'y a aucun agregat a ecrire.
    if lot.est_vide:
        if ecrivain is not None:
            ecrivain.ecrire_succes_temps_reel(flux, 0, instant, 0)
            rapport.couverture_publiee = True
        rapport.secondes = time.perf_counter() - depart
        logger.info("%s", rapport.resume())
        return rapport

    # -- 6. Agregation du lot -> periodes touchees --------------------------
    agregat_lot = agregateur.agreger(lot.transactions)
    rapport.periodes_touchees = len(agregat_lot)
    rapport.niveaux = {
        str(niveau): int(nombre)
        for niveau, nombre in agregat_lot["niveau_agregation"].value_counts().items()
    }

    # -- 7. Recalcul INTEGRAL des periodes touchees ------------------------
    #
    # `horizon` est une borne haute INCLUSE : `T - EPSILON`, jamais `T`. Voir
    # « T EXCLU JUSQU'AU BOUT » dans la docstring du module.
    agregat = agregateur.recalculer(source, agregat_lot, horizon=instant - EPSILON)
    if not agregat.empty:
        rapport.transactions_agregees = int(agregat["nb_transactions"].sum())

    # -- 8/9. Ecriture en valeur absolue, ou dry-run -----------------------
    if ecrivain is not None:
        compteurs = ecrivain.ecrire(agregat)
        rapport.inserees = compteurs["inserees"]
        rapport.mises_a_jour = compteurs["mises_a_jour"]
        rapport.inchangees = compteurs["inchangees"]

        # -- 10. Temoin de couverture, APRES le MERGE et seulement si tout a
        # reussi. Une exception levee plus haut n'arrive jamais ici.
        #
        # `dernier_row_id = 0` n'est pas une valeur manquante : ce chemin
        # n'utilise AUCUN `_row_id`, et la colonne du DDL 08 reste a zero pour
        # dire qu'aucune selection par `_row_id` n'a eu lieu. Rien ne la lit.
        ecrivain.ecrire_succes_temps_reel(
            flux, 0, instant, rapport.transactions_lues
        )
        rapport.couverture_publiee = True

    rapport.secondes = time.perf_counter() - depart
    logger.info("%s", rapport.resume())
    return rapport
