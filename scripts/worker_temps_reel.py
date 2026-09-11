r"""Point d'entree du worker d'agregation TEMPS REEL (etape 6).

    python scripts/worker_temps_reel.py --flux production

Le worker appelle `executer_temps_reel(T)` toutes les 2 minutes sur une grille
fixe. Il ne lit, n'agrege et n'ecrit rien lui-meme : toute la mecanique vit
dans `src.data.worker_temps_reel` et `src.data.agregation_temps_reel`.

DEUX DEFAUTS VOLONTAIREMENT ABSENTS
-----------------------------------
`--flux` est REQUIS. Le laisser optionnel le ferait retomber sur `demo_p8_6a`
par le defaut de `flux_batch()`, et un worker de production ecrirait sa
couverture sur le flux de demonstration sans qu'aucune erreur ne le signale.
Le meme flux passe explicitement est refuse sauf `--autoriser-flux-demo`.

`--dry-run` doit etre DEMANDE. Le mode par defaut est la production reelle :
un dry-run implicite ferait tourner le worker des jours sans rien ecrire.

MISE EN SERVICE
---------------
Sous Windows, ce script est lancable tel quel par NSSM ou par le Planificateur
de taches en mode « au demarrage, redemarrer en cas d'echec ». Il n'installe
rien et ne suppose aucun service : c'est un processus ordinaire, arretable par
Ctrl+C.

    set MYWAFACASH_BATCH_ARCHITECTURE=temps_reel   (dans le processus de l'API)
    python scripts/worker_temps_reel.py --flux production

Pour une validation bornee, sans laisser le processus vivre :

    python scripts/worker_temps_reel.py --flux production --max-cycles 3
    python scripts/worker_temps_reel.py --flux production --max-cycles 1 --dry-run
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

RACINE = Path(__file__).resolve().parents[1]
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))

from src.data.worker_temps_reel import (  # noqa: E402
    INTERVALLE_DEFAUT,
    ConfigurationInvalide,
    WorkerTempsReel,
)

logger = logging.getLogger("worker_temps_reel")


def analyser_arguments(argv=None) -> argparse.Namespace:
    analyseur = argparse.ArgumentParser(
        prog="worker_temps_reel",
        description=(
            "Worker d'agregation temps reel : appelle executer_temps_reel(T) "
            "sur une grille fixe. N'utilise ni watermark, ni _row_id, ni "
            "Batch.executer ; ne touche jamais batch_agregation_etat."
        ),
    )
    analyseur.add_argument(
        "--flux",
        required=True,
        help=(
            "Flux des ecritures d'etat (dbo.batch_temps_reel_etat). OBLIGATOIRE : "
            "sans lui, le cycle retomberait sur le flux de demonstration."
        ),
    )
    analyseur.add_argument(
        "--intervalle",
        type=float,
        default=INTERVALLE_DEFAUT,
        help="Pas de la grille, en secondes (defaut : 120).",
    )
    analyseur.add_argument(
        "--fenetre-minutes",
        type=float,
        default=30.0,
        help=(
            "Profondeur relue par chaque cycle, en minutes (defaut : 30). Elle "
            "ne decoupe rien : elle fixe la tolerance au retard d'insertion."
        ),
    )
    analyseur.add_argument(
        "--max-cycles",
        type=int,
        default=None,
        help=(
            "Arret apres N cycles EXECUTES (defaut : illimite). Un cycle saute "
            "faute de verrou ne compte pas. Utile pour une validation bornee."
        ),
    )
    analyseur.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Lit et agrege sans RIEN ecrire : ni monitoring, ni couverture, ni "
            "etat. Aucun verrou n'est pris. Doit toujours etre demande "
            "explicitement ; le defaut est la production reelle."
        ),
    )
    analyseur.add_argument(
        "--sans-prediction",
        action="store_true",
        help=(
            "Agrege SANS predire : l'ordonnanceur n'est pas appele et aucune "
            "prediction n'est ecrite. Le defaut est agregation + prediction. "
            "Utile pour isoler un incident : si le dashboard se remet a avancer "
            "avec cette option, la panne est dans le chemin de prediction, pas "
            "dans l'agregation."
        ),
    )
    analyseur.add_argument(
        "--autoriser-flux-demo",
        action="store_true",
        help="Autorise le flux de demonstration 'demo_p8_6a', refuse par defaut.",
    )
    return analyseur.parse_args(argv)


def main(argv=None) -> int:
    # Horodatage OBLIGATOIRE dans le format, contrairement aux scripts one-shot
    # du projet : un journal de processus long-vivant sans heure est
    # inexploitable en incident.
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s : %(message)s",
    )
    args = analyser_arguments(argv)

    try:
        worker = WorkerTempsReel(
            flux=args.flux,
            intervalle=args.intervalle,
            fenetre=pd.Timedelta(minutes=args.fenetre_minutes),
            dry_run=args.dry_run,
            autoriser_flux_demo=args.autoriser_flux_demo,
            max_cycles=args.max_cycles,
            # EXPLICITEMENT, et non par le defaut AUTO de la classe : c'est au
            # niveau du PROCESSUS de production que « normal = agregation +
            # prediction ». La classe, elle, reste inerte pour tout appelant
            # qui ne demande rien — un dry-run ou un test ne doit pas charger
            # les modeles ni ouvrir de connexion de prediction par surprise.
            prediction_activee=not args.sans_prediction,
        )
    except ConfigurationInvalide as erreur:
        # Une configuration fautive doit empecher le DEMARRAGE, et se voir : un
        # superviseur de service distingue ce code de retour d'un arret demande.
        print(f"ERREUR DE CONFIGURATION : {erreur}", file=sys.stderr)
        return 2

    try:
        return worker.executer()
    except KeyboardInterrupt:
        # Arret demande par l'exploitant : c'est un succes, pas un incident. Le
        # worker n'attrape PAS KeyboardInterrupt lui-meme — il le laisse
        # traverser sa boucle pour que Ctrl+C sorte immediatement de l'attente.
        logger.info("arret demande (Ctrl+C)")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
