r"""Agregation HISTORIQUE de `dbo.raw_transactions` (etape P10).

    python -m scripts.agreger_historique --debut 2025-05-06 --fin 2025-05-12 \
        --tranche-jours 7 --dry-run

    python -m scripts.agreger_historique --debut 2025-05-06 --fin 2026-05-04 \
        --tranche-jours 7

Chaine executee — c'est EXACTEMENT celle du batch, sans son orchestration :

    dbo.raw_transactions
              -> SourceSql.lire()             (P8-2, bornes ]basse, haute])
              -> AgregateurBatch.agreger()    (P8-2, tout le comptage)
              -> EcrivainMonitoring.ecrire()  (P8-2, MERGE idempotent)
    dbo.monitoring_activite_produits

POURQUOI CET OUTIL EXISTE
-------------------------
`Batch.executer` est INCREMENTAL : il traite `]watermark, borne_haute]` et
avance le watermark du flux. C'est le bon comportement pour alimenter le
present, et le mauvais pour reconstruire le passe :

- il refuse une `borne_haute` anterieure au watermark (garde-fou volontaire) ;
- rejouer un an au pas du batch coute des centaines de milliers de cycles ;
- il ECRIT dans `dbo.batch_agregation_etat`, donc deplacerait la borne que le
  dashboard, l'ordonnanceur et les profils lisent pour distinguer un vrai zero
  d'une ignorance.

Ce script contourne l'orchestration, PAS le calcul. Il n'y a toujours qu'une
seule implementation de l'agregation, celle de `AgregateurBatch`, et une seule
implementation de l'ecriture, celle de `EcrivainMonitoring`.

CE QU'IL NE FAIT JAMAIS
-----------------------
- il n'appelle PAS `Batch.executer` ;
- il ne LIT ni n'ECRIT `dbo.batch_agregation_etat` : le watermark d'aucun flux
  ne bouge, ni en avant ni en arriere ;
- il n'ouvre JAMAIS `dbo.monitoring_predictions` ;
- il n'emet aucun `DELETE`, aucun `TRUNCATE`, aucune reinitialisation. La seule
  ecriture du script est le `MERGE` de `EcrivainMonitoring`.

Consequence directe : le script est REJOUABLE et INTERRUPTIBLE. Le `MERGE`
ecrit en valeur absolue ; retraiter une tranche deja traitee reecrit les memes
comptages, ne cree aucun doublon (unicite portee par `UX_monitoring_agregat`)
et ne touche meme pas `date_derniere_maj` quand la valeur ne change pas. Une
interruption a la tranche 12 se reprend en relancant la meme commande.

LES TRANCHES SONT ALIGNEES SUR LE JOUR — ce n'est pas un detail
---------------------------------------------------------------
`--tranche-jours` borne la memoire : une annee represente ~5,9 M transactions,
qu'on ne charge pas d'un bloc. Mais le decoupage ne peut pas tomber n'importe
ou.

Le batch ecrit une ligne par PERIODE (15 min, heure, ou jour). Si une frontiere
de tranche coupait une periode en deux, chaque moitie serait comptee seule,
puis ecrite EN VALEUR ABSOLUE : la seconde ecrasserait la premiere au lieu de
s'y ajouter, et la periode serait sous-comptee sans qu'aucune erreur ne soit
levee. C'est le piege exact que le mode « valeur absolue » cree.

Les trois mailles sont toutes CONTENUES dans une journee. Aligner les
frontieres sur minuit suffit donc a garantir qu'aucune periode n'est a cheval,
quelle que soit la valeur de `--tranche-jours`. C'est pourquoi la borne d'une
tranche est un minuit, jamais un instant arbitraire.

`--dry-run` LIT ET AGREGE, MAIS N'ECRIT RIEN
--------------------------------------------
Le dry-run va volontairement jusqu'au bout du calcul : c'est la seule facon de
detecter AVANT le backfill reel un libelle absent du referentiel, sur lequel
`AgregateurBatch` leve `BatchInvalide`. Un an d'historique peut contenir un
produit que les 9 semaines actuelles n'ont jamais montre.

En dry-run, l'ecrivain SQL n'est meme pas CONSTRUIT : l'absence d'ecriture
n'est pas une precaution conditionnelle, c'est l'absence de l'objet capable
d'ecrire.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))

import pandas as pd  # noqa: E402

from database.connexion import parametres  # noqa: E402
from src.data.batch_agregation import (  # noqa: E402
    AgregateurBatch,
    BatchInvalide,
    EcrivainMonitoring,
)
from src.data.source_transactions import SourceSql, SourceTransactions  # noqa: E402

logger = logging.getLogger("agreger_historique")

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
        source = SourceSql()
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
# CLI
# ---------------------------------------------------------------------------


def _date(valeur: str) -> pd.Timestamp:
    """Convertit AAAA-MM-JJ, en refusant clairement le reste."""
    try:
        return pd.Timestamp(valeur).normalize()
    except (ValueError, TypeError) as erreur:
        raise argparse.ArgumentTypeError(
            f"date invalide {valeur!r} : format attendu AAAA-MM-JJ ({erreur})"
        ) from erreur


def analyser_arguments(argv=None) -> argparse.Namespace:
    analyseur = argparse.ArgumentParser(
        description=(
            "Agregation historique de raw_transactions vers "
            "monitoring_activite_produits. N'utilise ni ne modifie le "
            "watermark ; n'efface jamais rien."
        )
    )
    analyseur.add_argument(
        "--debut", required=True, type=_date, help="Premier jour a agreger (INCLUS), AAAA-MM-JJ"
    )
    analyseur.add_argument(
        "--fin", required=True, type=_date, help="Dernier jour a agreger (INCLUS), AAAA-MM-JJ"
    )
    analyseur.add_argument(
        "--tranche-jours",
        type=int,
        default=7,
        help=(
            "Nombre de jours traites par tranche (defaut : 7). Borne la memoire ; "
            "les frontieres restent alignees sur minuit."
        ),
    )
    analyseur.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Lit et agrege sans RIEN ecrire. Detecte notamment un libelle absent "
            "du referentiel avant un backfill reel."
        ),
    )
    return analyseur.parse_args(argv)


def main(argv=None) -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s : %(message)s"
    )
    args = analyser_arguments(argv)

    try:
        tranches = decouper_en_tranches(args.debut, args.fin, args.tranche_jours)
    except PlageInvalide as erreur:
        print(f"ERREUR : {erreur}")
        return 2

    config = parametres()
    jours = int((args.fin - args.debut).days) + 1

    print(f"Serveur : {config['serveur']}    Base : {config['base']}")
    print(
        f"Plage historique : {args.debut.date()} -> {args.fin.date()} "
        f"({jours} jours, bornes incluses)"
    )
    print(f"Decoupage        : {len(tranches)} tranche(s) de {args.tranche_jours} jour(s)")
    if args.dry_run:
        print(
            "Mode             : DRY-RUN - lecture et agregation seules.\n"
            "                   Aucune ecriture dans monitoring_activite_produits,\n"
            "                   batch_agregation_etat ni monitoring_predictions.\n"
        )
    else:
        print(
            "Mode             : ECRITURE (MERGE idempotent).\n"
            "                   Le watermark n'est ni lu ni modifie ; "
            "aucune ligne n'est supprimee.\n"
        )

    # L'entete part sur stdout, le journal des tranches sur stderr : sans ce
    # vidage, le premier « INFO tranche 1 » peut s'afficher AVANT l'entete.
    sys.stdout.flush()

    try:
        rapport = agreger_historique(
            args.debut, args.fin, args.tranche_jours, dry_run=args.dry_run
        )
    except BatchInvalide as erreur:
        print(f"\nARRET : {erreur}")
        print(
            "Les tranches deja traitees restent en base et sont rejouables : "
            "relancez la meme commande apres arbitrage."
        )
        return 1

    print("\n--- RESUME ---")
    print(f"Tranches traitees      : {len(rapport.tranches)}")
    print(f"Transactions lues      : {rapport.transactions_lues}")
    print(f"Transactions agregees  : {rapport.transactions_agregees}")
    print(f"Lignes d'agregat       : {rapport.lignes_agregees}")
    if rapport.ecrit:
        print(
            f"Ecriture               : {rapport.inserees} inseree(s), "
            f"{rapport.mises_a_jour} mise(s) a jour, "
            f"{rapport.inchangees} inchangee(s)"
        )
    else:
        print("Ecriture               : AUCUNE (dry-run)")
    print(f"Duree totale           : {rapport.secondes:.1f} s")

    if not rapport.ecrit:
        print(
            "\nDry-run termine sans erreur : aucun libelle inconnu, aucune "
            "frontiere incoherente.\nLa base n'a pas ete modifiee."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
