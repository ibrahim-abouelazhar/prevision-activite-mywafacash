r"""Agregation HISTORIQUE de `dbo.raw_transactions` (etape P10) -- CLI.

    python -m scripts.agreger_historique --debut 2025-05-06 --fin 2025-05-12 \
        --tranche-jours 7 --dry-run

    python -m scripts.agreger_historique --debut 2025-05-06 --fin 2026-05-04 \
        --tranche-jours 7

CE FICHIER N'EST QU'UNE INTERFACE EN LIGNE DE COMMANDE
------------------------------------------------------
Tout le moteur -- decoupage en tranches, invariants de frontiere, lecture,
agregation, ecriture -- vit desormais dans :mod:`src.data.agregation_masse`, ou
il est partage avec l'interface programmatique `executer_masse`. Il n'existe
donc toujours qu'UNE implementation du chemin de masse ; ce script en choisit
les parametres depuis `argv` et journalise le resultat.

Les noms historiques (`Tranche`, `decouper_en_tranches`, `traiter_tranche`,
`agreger_historique`, `PlageInvalide`, `EPSILON`, les rapports) restent
importables ICI : deplacer le moteur ne devait casser aucun appelant.

DEUX CONVENTIONS DE BORNES
--------------------------
Cette CLI conserve sa convention historique, celle qui se lit le plus
naturellement dans une commande :

    --debut / --fin  =  JOURNEES INCLUSES, [debut, fin]

L'interface programmatique `executer_masse`, elle, expose `[date_debut,
date_fin[` avec des bornes a minuit. Les deux decrivent la meme periode ; la
traduction est faite a un seul endroit, dans `executer_masse`.

CHAINE EXECUTEE -- c'est EXACTEMENT celle du batch, sans son orchestration :

    dbo.raw_transactions
              -> SourceSql(inclure_row_id=False).lire()  (selection TEMPORELLE)
              -> AgregateurBatch.agreger()               (tout le comptage)
              -> EcrivainMonitoring.ecrire()             (MERGE idempotent)
    dbo.monitoring_activite_produits

Le pourquoi de ce chemin sans etat -- watermark, `_row_id`, retardataires,
alignement des tranches sur minuit, dry-run, limites connues -- est documente
une seule fois, dans la docstring de :mod:`src.data.agregation_masse`.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))

import pandas as pd  # noqa: E402

from database.connexion import parametres  # noqa: E402

# Re-exports : le moteur a demenage, les noms restent. Voir la docstring.
from src.data.agregation_masse import (  # noqa: E402,F401
    EPSILON,
    AgregateurBatch,
    BatchInvalide,
    EcrivainMonitoring,
    PlageInvalide,
    RapportGlobal,
    RapportTranche,
    SourceSql,
    Tranche,
    agreger_historique,
    decouper_en_tranches,
    executer_masse,
    source_masse,
    traiter_tranche,
)

logger = logging.getLogger("agreger_historique")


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
