"""Simulation locale de l'arrivee progressive des transactions (etape P8-2).

    dbo.raw_transactions --[ temps simule ]--> batch --> monitoring_activite_produits

Ce script ne fait qu'ORCHESTRER : il avance une horloge fictive et appelle le
batch. Toute la logique d'agregation vit dans `src.data.batch_agregation`, qui
sera la meme en production. Le jour ou les transactions arriveront vraiment, ce
script disparaitra sans que le batch change.

Il ne modifie ni ne vide `dbo.raw_transactions` : il la LIT.

L'APPROXIMATION
---------------
Une transaction est declaree disponible quand `MN_date_op <= temps_simule`.
`MN_date_op` est l'heure de l'operation, pas l'heure ou la ligne devient
lisible : la simulation suppose donc une latence nulle et un ordre d'arrivee
chronologique parfait, ce que la production n'aura pas. Voir
`src/data/source_transactions.py` et `docs/p8_2_simulation_batch.md`.

PERFORMANCE
-----------
La fenetre simulee est lue en base UNE SEULE FOIS, puis rejouee en memoire
(`SourceMemoire`). Une simulation de 2 jours au pas de 2 minutes fait 1440 pas
de batch mais UNE requete SQL, au lieu de 1440 requetes sur une table de
8,88 M lignes. Le mode `--en-base` retablit le comportement « une requete par
pas » pour verifier que le chemin SQL reel fonctionne, sur une fenetre courte.

Exemples
--------
    # test rapide : deux heures, pas de 2 minutes
    python -m scripts.simuler_pipeline --debut "2025-01-01 00:00" \
        --fin "2025-01-01 02:00" --pas-minutes 2 --flux essai

    # simulation de plusieurs jours
    python -m scripts.simuler_pipeline --debut "2025-01-01" \
        --fin "2025-01-04" --pas-minutes 2 --flux simulation

    # verification du chemin SQL reel, fenetre courte
    python -m scripts.simuler_pipeline --debut "2025-01-01 00:00" \
        --fin "2025-01-01 00:30" --en-base --flux essai_sql
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import pandas as pd

RACINE = Path(__file__).resolve().parents[1]
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))

from database.connexion import connexion  # noqa: E402
from src.data.batch_agregation import (  # noqa: E402
    TABLE_CIBLE,
    TABLE_ETAT,
    AgregateurBatch,
    Batch,
    EcrivainMonitoring,
)
from src.data.source_transactions import (  # noqa: E402
    COLONNES_SOURCE_TX,
    TABLE_SOURCE,
    SourceMemoire,
    SourceSimulee,
    SourceSql,
)

logger = logging.getLogger("simuler_pipeline")


def charger_fenetre(debut: pd.Timestamp, fin: pd.Timestamp) -> pd.DataFrame:
    """Lit UNE fois la tranche de transactions couverte par la simulation."""
    sql = (
        f"SELECT {', '.join(COLONNES_SOURCE_TX)} FROM {TABLE_SOURCE} "
        "WHERE MN_date_op > ? AND MN_date_op <= ? ORDER BY _row_id"
    )
    with connexion() as conn:
        curseur = conn.cursor()
        curseur.execute(sql, (debut.to_pydatetime(), fin.to_pydatetime()))
        lignes = curseur.fetchall()
    table = pd.DataFrame.from_records(
        [tuple(ligne) for ligne in lignes], columns=list(COLONNES_SOURCE_TX)
    )
    if table.empty:
        table = pd.DataFrame({c: pd.Series(dtype="object") for c in COLONNES_SOURCE_TX})
    return table


def reinitialiser_etat_seul(flux: str) -> None:
    """Efface le WATERMARK du flux, en laissant les agregats en place.

    Sert au rejeu delibere : le batch refuse par defaut de traiter une borne
    anterieure a son watermark, garde-fou contre un ecrasement accidentel du
    passe. Effacer le seul watermark le fait retraiter la meme fenetre PAR
    DESSUS les agregats existants — c'est la situation qui met reellement
    l'idempotence a l'epreuve.
    """
    with connexion() as conn:
        curseur = conn.cursor()
        curseur.execute(f"DELETE FROM {TABLE_ETAT} WHERE flux = ?", (flux,))
        conn.commit()
    logger.info("Watermark du flux %r efface (agregats conserves).", flux)


def reinitialiser_flux(flux: str) -> None:
    """Efface l'ETAT du flux et les agregats qu'il a produits.

    Ne touche JAMAIS `dbo.raw_transactions` : seule la table cible, qui est
    integralement reconstructible depuis la source, est purgee. C'est ce qui
    rend une simulation rejouable a partir d'un etat propre.
    """
    with connexion() as conn:
        curseur = conn.cursor()
        curseur.execute(f"DELETE FROM {TABLE_ETAT} WHERE flux = ?", (flux,))
        curseur.execute(f"DELETE FROM {TABLE_CIBLE}")
        conn.commit()
    logger.warning("Flux %r reinitialise : etat et agregats effaces.", flux)


def simuler(
    debut: pd.Timestamp,
    fin: pd.Timestamp,
    pas_minutes: int,
    flux: str,
    en_base: bool,
    journal_tous_les: int,
    ordonnancer: bool = False,
) -> dict:
    """Avance le temps simule de `pas_minutes` en `pas_minutes` et bat le batch.

    Le parametre `ordonnancer` (P8-3) est OPTIONNEL et par defaut inactif : le
    mode d'origine du simulateur, qui ne fait qu'alimenter la table de
    monitoring, reste inchange. Actif, il interroge l'ordonnanceur APRES chaque
    passage du batch — c'est precisement ainsi qu'on observe que le batch tourne
    a chaque pas alors qu'une prevision ne sort qu'au franchissement d'un
    watermark de maille.
    """
    if fin <= debut:
        raise SystemExit(f"Fenetre vide : fin {fin} <= debut {debut}")

    ecrivain = EcrivainMonitoring()
    agregateur = AgregateurBatch()

    if en_base:
        # Chemin SQL reel : une requete par pas. Correct mais couteux ; reserve
        # a la verification du chemin de production sur une fenetre courte.
        socle = SourceSql()
        logger.info("Mode --en-base : lecture SQL a chaque pas.")
    else:
        depart = time.perf_counter()
        transactions = charger_fenetre(debut, fin)
        logger.info(
            "Fenetre chargee : %d transactions en %.1f s (1 requete SQL).",
            len(transactions),
            time.perf_counter() - depart,
        )
        socle = SourceMemoire(transactions)

    source = SourceSimulee(socle, temps_simule=debut)
    batch = Batch(source, agregateur, ecrivain, flux=flux)

    instants = pd.date_range(
        debut + pd.Timedelta(minutes=pas_minutes), fin, freq=f"{pas_minutes}min"
    )
    total = {"pas": 0, "transactions": 0, "inserees": 0, "maj": 0, "inchangees": 0}
    total["salves"] = 0
    total["previsions"] = 0
    depart = time.perf_counter()

    ordonnanceur = None
    if ordonnancer:
        from src.inference.ordonnanceur import Ordonnanceur
        from src.inference.predictor import Predicteur
        from src.inference.source_activite import SourceMonitoringSql

        # Le predicteur est construit UNE fois pour toute la simulation : ses
        # artefacts LightGBM ne doivent pas etre relus a chaque pas de batch.
        ordonnanceur = Ordonnanceur(SourceMonitoringSql(), Predicteur())
        logger.info(
            "Mode --ordonnancer : l'ordonnanceur est interroge apres chaque pas ; "
            "une prevision ne sort qu'au franchissement d'un watermark de maille."
        )

    for numero, instant in enumerate(instants, start=1):
        source.avancer_a(instant)
        rapport = batch.executer(instant)
        total["pas"] += 1
        total["transactions"] += rapport.transactions_lues
        total["inserees"] += rapport.lignes_inserees
        total["maj"] += rapport.lignes_mises_a_jour
        total["inchangees"] += rapport.lignes_inchangees

        if ordonnanceur is not None:
            ordonnancement = ordonnanceur.executer()
            for declenchement in ordonnancement.declenchements:
                if not declenchement.declenche:
                    continue
                total["salves"] += 1
                total["previsions"] += len(declenchement.servis)
                logger.info(
                    "  %s | SALVE %s | cible %s -> [%s, %s[ | %d servi(s), %d refus",
                    instant,
                    declenchement.niveau,
                    declenchement.instant_cible,
                    declenchement.instant_cible,
                    declenchement.fin_creneau_prevu,
                    len(declenchement.servis),
                    len(declenchement.refuses),
                )

        if journal_tous_les and numero % journal_tous_les == 0:
            logger.info(
                "  %s | pas %d/%d | %d tx cumulees | %d lignes creees",
                instant,
                numero,
                len(instants),
                total["transactions"],
                total["inserees"],
            )

    total["secondes"] = time.perf_counter() - depart
    return total


def analyser_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    analyseur = argparse.ArgumentParser(
        description="Simulation locale de l'alimentation du pipeline (P8-2).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    analyseur.add_argument(
        "--debut", required=True, help="Debut du temps simule (ex. '2025-01-01 00:00')"
    )
    analyseur.add_argument("--fin", required=True, help="Fin du temps simule (INCLUSE)")
    analyseur.add_argument(
        "--pas-minutes",
        type=int,
        default=2,
        help="Periode du batch, en minutes (defaut : 2)",
    )
    analyseur.add_argument(
        "--flux",
        default="simulation",
        help="Nom du flux d'agregation, porte le watermark (defaut : simulation)",
    )
    analyseur.add_argument(
        "--en-base",
        action="store_true",
        help="Lit SQL a chaque pas au lieu de precharger la fenetre. "
        "Verifie le chemin de production ; reserver aux fenetres courtes.",
    )
    analyseur.add_argument(
        "--reinitialiser",
        action="store_true",
        help="Efface l'etat du flux et la table d'agregats AVANT de simuler. "
        "Ne touche jamais raw_transactions.",
    )
    analyseur.add_argument(
        "--ordonnancer",
        action="store_true",
        help="Interroge l'ordonnanceur P8-3 apres chaque pas de batch et "
        "journalise les salves de prevision. Sans ce drapeau, le simulateur "
        "garde son comportement d'origine : il alimente la table, sans prevoir.",
    )
    analyseur.add_argument(
        "--journal-tous-les",
        type=int,
        default=100,
        help="Frequence des lignes de journal, en pas (0 pour les taire)",
    )
    return analyseur.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    args = analyser_arguments(argv)

    debut = pd.Timestamp(args.debut)
    fin = pd.Timestamp(args.fin)
    if args.pas_minutes <= 0:
        raise SystemExit("--pas-minutes doit etre strictement positif")

    if args.reinitialiser:
        reinitialiser_flux(args.flux)

    logger.info(
        "Simulation ]%s, %s] au pas de %d min, flux %r.",
        debut,
        fin,
        args.pas_minutes,
        args.flux,
    )
    total = simuler(
        debut,
        fin,
        args.pas_minutes,
        args.flux,
        args.en_base,
        args.journal_tous_les,
        ordonnancer=args.ordonnancer,
    )

    logger.info(
        "Termine : %d pas, %d transactions lues, %d lignes creees, %d mises a jour, "
        "%d inchangees, en %.1f s.",
        total["pas"],
        total["transactions"],
        total["inserees"],
        total["maj"],
        total["inchangees"],
        total["secondes"],
    )
    if args.ordonnancer:
        logger.info(
            "Ordonnancement : %d salve(s) declenchee(s), %d prevision(s) servie(s) "
            "pour %d pas de batch. L'ecart entre les deux nombres EST le resultat "
            "de P8-3 : le batch tourne a chaque pas, la prevision non.",
            total["salves"],
            total["previsions"],
            total["pas"],
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
