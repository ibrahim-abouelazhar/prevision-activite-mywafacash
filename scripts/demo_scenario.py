"""Pilote CLI du scenario de demonstration end-to-end.

    MyWafacash.csv -> raw_transactions -> batch -> monitoring_activite_produits
                   -> watermark -> ordonnanceur -> monitoring_predictions
                   -> API Flask -> Dashboard Flask

Ce script n'est qu'une INTERFACE. Toute la mecanique vit dans
`src/demo/scenario.py`, qui lui-meme ne fait qu'orchestrer des composants deja
valides (P8-2 a P8-5). Aucune logique metier n'est definie ici.

Il coexiste avec `scripts/demo_pipeline.py` sans le remplacer : ce dernier
execute une demonstration d'un seul tenant (P8-6A, valide et teste), tandis que
celui-ci ajoute la seule chose qui manquait — la REPRISE apres arret du
processus.

Commandes
---------
    python -m scripts.demo_scenario start --date "2026-05-01 08:00" \
                                          --fin "2026-05-01 12:00" --pas 15
    python -m scripts.demo_scenario step
    python -m scripts.demo_scenario run --pas-max 4
    python -m scripts.demo_scenario pause
    python -m scripts.demo_scenario resume
    python -m scripts.demo_scenario status
    python -m scripts.demo_scenario reset            # plan seul (dry-run)
    python -m scripts.demo_scenario reset --oui-effacer

Le temps est SIMULE : aucun `sleep`, et l'horloge de la machine n'intervient
jamais dans la progression du scenario.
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

from src.data.injecteur_csv import CSV_DEFAUT  # noqa: E402
from src.demo.etat import CHEMIN_ETAT_DEFAUT, EtatInvalide  # noqa: E402
from src.demo.scenario import (  # noqa: E402
    SCENARIO_DEFAUT,
    RapportStep,
    ScenarioDemo,
    ScenarioInvalide,
)

LARGEUR = 60


def _titre(texte: str) -> None:
    print("-" * LARGEUR)
    print(texte)
    print("-" * LARGEUR)


def _heure(valeur) -> str:
    return "-" if valeur is None else pd.Timestamp(valeur).strftime("%Y-%m-%d %H:%M")


# ---------------------------------------------------------------------------
# Affichages
# ---------------------------------------------------------------------------


def afficher_step(rapport: RapportStep) -> None:
    """Resume d'un pas. Toutes les valeurs sont OBSERVEES, aucune n'est estimee."""
    _titre("DEMO STEP")
    print(f"Temps precedent : {_heure(rapport.instant_precedent)}")
    print(f"Temps courant   : {_heure(rapport.instant_courant)}")
    print()
    print(f"Transactions ajoutees : {rapport.injectees:,}")
    if rapport.doublons:
        print(f"  dont deja presentes : {rapport.doublons:,} (idempotence)")
    print(f"Batch                 : {'OK' if rapport.batch_ok else 'NON EXECUTE'}"
          f"  ({rapport.batch_transactions:,} tx lues, "
          f"{rapport.lignes_creees} creees / {rapport.lignes_majs} maj)")
    print(f"Watermark             : {_heure(rapport.watermark)}")
    print()
    print("Predictions :")
    for niveau in ("15min", "heure", "jour"):
        if niveau in rapport.previsions:
            servis = rapport.previsions[niveau]
            refuses = rapport.refus.get(niveau, 0)
            detail = f"{servis} produit(s)"
            if refuses:
                detail += f", {refuses} refus"
            print(f"  {niveau:<6}: {detail}")
        else:
            print(f"  {niveau:<6}: aucune nouvelle maille")
    if rapport.ecrites or rapport.maj_predictions or rapport.inchangees_predictions:
        print(f"  ecrites {rapport.ecrites} / maj {rapport.maj_predictions} "
              f"/ inchangees {rapport.inchangees_predictions}")
    for erreur in rapport.erreurs:
        print(f"  ERREUR : {erreur}")
    print()
    print("Etat sauvegarde." + ("  [FENETRE ACHEVEE]" if rapport.acheve else ""))
    print("-" * LARGEUR)


def afficher_status(etat: dict) -> None:
    _titre("DEMO STATUS")
    print(f"Scenario            : {etat['scenario']}")
    print(f"Statut              : {etat['statut']}")
    print(f"Fenetre             : ]{etat['fenetre'][0]}, {etat['fenetre'][1]}]")
    print(f"Pas                 : {etat['pas_minutes']} min (temps simule)")
    print()
    print(f"Date simulee        : {_heure(etat['temps_simule'])}")
    print(f"Prochain instant    : {_heure(etat['prochain_instant'])}")
    print(f"Curseur CSV         : {_heure(etat['curseur_csv'])}  "
          "(borne basse exclue de la prochaine tranche)")
    print(f"Dernier injecte     : {_heure(etat['dernier_instant_injecte'])}")
    print(f"Cycles executes     : {etat['cycles']}  "
          f"(batchs SQL : {etat['batchs_executes']})")
    print()
    concorde = "OK" if etat["watermark_concorde"] else "DIVERGENCE"
    print(f"Watermark (etat)    : {_heure(etat['watermark_etat'])}")
    print(f"Watermark (SQL)     : {_heure(etat['watermark_sql'])}   [{concorde}]")
    print()
    print(f"Transactions (etat) : {etat['transactions_injectees_etat']:,}")
    print(f"Transactions (SQL)  : {etat['transactions_injectees_sql']:,}  "
          f"derniere a {_heure(etat['derniere_transaction_sql'])}")
    print(f"monitoring_activite : {etat['monitoring_lignes']:,} lignes")
    print(f"monitoring_predict. : {etat['predictions_lignes']:,} lignes")
    for niveau, detail in sorted(etat["predictions_par_niveau"].items()):
        print(f"    {niveau:<6}: {detail['lignes']:,} lignes, "
              f"dernier {_heure(detail['dernier'])}")
    print()
    print(f"Base (configuree)   : {etat['base_configuree']}")
    print(f"Base (DB_NAME)      : {etat['base_effective']}")
    print(f"Base (au start)     : {etat['base_scenario']}")
    print(f"Etat persistant     : {etat['chemin_etat']}")
    if etat["erreurs"]:
        print()
        print(f"Erreurs enregistrees : {len(etat['erreurs'])}")
        for erreur in etat["erreurs"][-5:]:
            print(f"  - {erreur}")
    print("-" * LARGEUR)


def afficher_plan_reset(plan: dict) -> None:
    """Affiche serveur, base, tables et etat actuel AVANT toute ecriture (§10)."""
    _titre("PLAN DE RESET  (aucune ecriture a ce stade)")
    print(f"Serveur  : {plan['serveur']}")
    print(f"Base     : {plan['base']}")
    print(f"Scenario : {plan['scenario']}")
    print(f"Fenetre  : ]{plan['fenetre'][0]}, {plan['fenetre'][1]}]")
    print()
    print("Tables concernees :")
    for cible in plan["cibles"]:
        print(f"  {cible['table']:<38} {cible['lignes']:>10,} ligne(s)")
        print(f"      WHERE {cible['borne']}")
    print()
    print(f"Historique d'amorcage PROTEGE : {plan['amorcage_protege']:,} ligne(s) "
          f"anterieures a {plan['fenetre'][0]},")
    print("  hors de portee des DELETE ci-dessus (borne basse STRICTE).")
    print("Aucun DROP, aucun TRUNCATE, aucune suppression non bornee.")
    print("-" * LARGEUR)


# ---------------------------------------------------------------------------
# Commandes
# ---------------------------------------------------------------------------


def cmd_start(args) -> int:
    scenario = ScenarioDemo(args.etat, predire=not args.sans_prediction)
    debut = pd.Timestamp(args.date)
    fin = pd.Timestamp(args.fin) if args.fin else debut + pd.Timedelta(hours=args.heures)

    etat = scenario.start(
        debut=debut,
        fin=fin,
        pas_minutes=args.pas,
        scenario=args.scenario,
        chemin_csv=args.csv,
        forcer=args.forcer,
    )

    _titre("DEMO START")
    print(f"Scenario      : {etat.scenario}")
    print(f"Base          : {etat.base}")
    print(f"Fenetre       : ]{etat.debut}, {etat.fin}]")
    print(f"Pas           : {etat.pas_minutes} min (temps simule)")
    print(f"Date simulee  : {etat.temps_simule}")
    print(f"Watermark     : {_heure(etat.watermark)}")
    print(f"CSV           : {etat.csv}")

    amorcage = scenario.verifier_amorcage()
    print()
    print(f"Amorcage      : {amorcage['transactions']:,} transactions, "
          f"{amorcage['jours_couverts']} jours couverts")
    if not amorcage["suffisant"]:
        print("  << INSUFFISANT (< 28 jours) : le moteur refusera les previsions")
        print("     pour historique_insuffisant. Refus CORRECT, pas une panne. >>")
    print()
    print(f"Etat sauvegarde dans {scenario.chemin_etat}")
    print("-" * LARGEUR)
    return 0


def cmd_step(args) -> int:
    with ScenarioDemo(args.etat, predire=not args.sans_prediction) as scenario:
        rapport = scenario.step()
        afficher_step(rapport)
    return 0


def cmd_run(args) -> int:
    with ScenarioDemo(args.etat, predire=not args.sans_prediction) as scenario:
        rapports = scenario.run(
            jusqu_a=pd.Timestamp(args.jusqu_a) if args.jusqu_a else None,
            max_pas=args.pas_max,
            duree_minutes=args.duree,
            rappel=afficher_step if args.verbeux else None,
        )
        _titre("DEMO RUN")
        print(f"Pas executes            : {len(rapports)}")
        print(f"Transactions injectees  : {sum(r.injectees for r in rapports):,}")
        print(f"Previsions ecrites      : {sum(r.ecrites for r in rapports):,}")
        print(f"Temps simule courant    : {_heure(scenario.etat.temps_simule)}")
        print(f"Statut                  : {scenario.etat.statut}")
        print("-" * LARGEUR)
    return 0


def cmd_pause(args) -> int:
    scenario = ScenarioDemo(args.etat)
    etat = scenario.pause()
    _titre("DEMO PAUSE")
    print(f"Scenario     : {etat.scenario}")
    print(f"Statut       : {etat.statut}")
    print(f"Date simulee : {etat.temps_simule}")
    print(f"Watermark    : {_heure(etat.watermark)}")
    print(f"Etat sauvegarde dans {scenario.chemin_etat}")
    print("-" * LARGEUR)
    return 0


def cmd_resume(args) -> int:
    scenario = ScenarioDemo(args.etat)
    etat = scenario.resume()
    _titre("DEMO RESUME")
    print(f"Scenario     : {etat.scenario}")
    print(f"Statut       : {etat.statut}")
    print(f"Date simulee : {etat.temps_simule}")
    print(f"Watermark    : {_heure(etat.watermark)}  (concorde avec SQL)")
    print(f"Prochain pas : {_heure(etat.prochain_instant())}")
    print("-" * LARGEUR)
    return 0


def cmd_status(args) -> int:
    scenario = ScenarioDemo(args.etat)
    afficher_status(scenario.status())
    return 0


def cmd_reset(args) -> int:
    scenario = ScenarioDemo(args.etat)
    plan = scenario.plan_reset()
    afficher_plan_reset(plan)
    if not args.oui_effacer:
        print()
        print("DRY-RUN : rien n'a ete supprime.")
        print("Relancer avec --oui-effacer pour executer ce plan.")
        return 0
    resultat = scenario.reset(confirme=True, garder_etat=args.garder_etat)
    print()
    print("RESET EXECUTE :")
    for table, n in resultat["supprimees"].items():
        print(f"  {table:<38} {n:>10,} ligne(s) supprimee(s)")
    print("-" * LARGEUR)
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def analyser_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    analyseur = argparse.ArgumentParser(
        prog="demo_scenario",
        description="Scenario de demonstration reprenable (temps simule).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    analyseur.add_argument(
        "--etat",
        type=Path,
        default=CHEMIN_ETAT_DEFAUT,
        help=f"Fichier d'etat persistant (defaut : {CHEMIN_ETAT_DEFAUT.name}).",
    )
    analyseur.add_argument(
        "--sans-prediction",
        action="store_true",
        help="Alimente les tables sans declencher le moteur ML.",
    )
    sous = analyseur.add_subparsers(dest="commande", required=True)

    p = sous.add_parser("start", help="Initialise un scenario.")
    p.add_argument("--date", required=True, help='Depart simule, ex. "2026-05-01 08:00".')
    p.add_argument("--fin", default=None, help="Fin simulee (INCLUSE).")
    p.add_argument("--heures", type=float, default=4.0,
                   help="Duree si --fin est absent (defaut : 4 h).")
    p.add_argument("--pas", type=int, default=15, help="Pas en minutes (defaut : 15).")
    p.add_argument("--scenario", default=SCENARIO_DEFAUT)
    p.add_argument("--csv", type=Path, default=CSV_DEFAUT)
    p.add_argument("--forcer", action="store_true",
                   help="Ecrase un scenario existant.")
    p.set_defaults(fonction=cmd_start)

    p = sous.add_parser("step", help="Avance d'un seul pas.")
    p.set_defaults(fonction=cmd_step)

    p = sous.add_parser("run", help="Enchaine des pas jusqu'a une borne.")
    p.add_argument("--jusqu-a", default=None, help="Instant simule d'arret.")
    p.add_argument("--duree", type=int, default=None,
                   help="Duree simulee a parcourir, en minutes.")
    p.add_argument("--pas-max", type=int, default=None,
                   help="Nombre maximal de pas.")
    p.add_argument("--verbeux", action="store_true",
                   help="Affiche le detail de chaque pas.")
    p.set_defaults(fonction=cmd_run)

    p = sous.add_parser("pause", help="Suspend le scenario.")
    p.set_defaults(fonction=cmd_pause)

    p = sous.add_parser("resume", help="Reprend au dernier etat sauve.")
    p.set_defaults(fonction=cmd_resume)

    p = sous.add_parser("status", help="Etat courant, croise avec SQL.")
    p.set_defaults(fonction=cmd_status)

    p = sous.add_parser("reset", help="Remet le perimetre du scenario a zero.")
    p.add_argument("--oui-effacer", action="store_true",
                   help="Confirme l'execution du plan affiche.")
    p.add_argument("--garder-etat", action="store_true",
                   help="Conserve demo_state.json, remis au depart.")
    p.set_defaults(fonction=cmd_reset)

    return analyseur.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("src").setLevel(logging.WARNING)
    args = analyser_arguments(argv)
    try:
        return args.fonction(args)
    except (ScenarioInvalide, EtatInvalide) as erreur:
        print()
        # Le message porte deja son propre prefixe le cas echeant.
        print(str(erreur), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
