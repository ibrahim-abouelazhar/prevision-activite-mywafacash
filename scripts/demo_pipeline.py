"""Demonstration locale de bout en bout, temps simule (etape P8-6A).

    MyWafacash.csv
        -> raw_transactions        (injection progressive, curseur CSV)
        -> batch toutes les 2 min  (AgregateurBatch, inchange)
        -> monitoring_activite_produits
        -> watermark
        -> Ordonnanceur            (inchange)
        -> Predicteur / LightGBM   (inchange)
        -> EcrivainPredictions
        -> monitoring_predictions

Ce script n'est qu'un CHEF D'ORCHESTRE. Il n'agrege pas, ne calcule aucune
feature, ne predit rien et ne connait aucun nom de produit. Chaque etape est
deleguee au composant deja valide en P8-2 / P8-3 / P8-4 / P8-5. La seule piece
propre a la demonstration est `InjecteurCsv`, qui remplace la source de
transactions ; en production, elle disparait.

AMORCAGE vs SIMULATION — la distinction centrale
------------------------------------------------
Deux regimes coexistent, et les confondre viderait la demonstration de son sens.

`HISTORIQUE D'AMORCAGE`
    Les transactions ANTERIEURES au debut de la demonstration. Elles sont
    supposees DEJA PRESENTES en base, comme le serait un historique de
    production. Elles ne sont pas « simulees » : elles sont le passe.
    Profondeur : 90 jours, valeur `jours_recommandes` de `HISTORIQUE_ML`
    (`src/inference/contrat_donnees.py`). Le seuil DUR est de 28 jours
    observables (`HISTORIQUE_MINIMUM_JOURS`) ; l'ordonnanceur en relit 120.

`SIMULATION PROGRESSIVE`
    Les transactions de la fenetre demontree. Elles arrivent cycle par cycle,
    et a l'instant T la base ignore tout de T+1. C'est la seule partie
    reellement « jouee ».

Sans amorcage, le moteur refuserait chaque prevision pour
`historique_insuffisant` — un refus correct, mais qui ne demontre rien.

LE TEMPS EST VIRTUEL
--------------------
Aucun `sleep`. Un cycle = +2 minutes SIMULEES. Une demonstration de 3 heures
se joue en quelques minutes de temps reel.

Exemples
--------
    # 1. reinitialisation des tables operationnelles de demonstration
    python -m scripts.demo_pipeline --reset-demo

    # 2. demonstration : 3 heures de la journee du 4 mai 2026
    python -m scripts.demo_pipeline --run-demo \\
        --start "2026-05-04 09:00" --end "2026-05-04 12:00" --step-minutes 2
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

RACINE = Path(__file__).resolve().parents[1]
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))

from database.connexion import connexion, parametres  # noqa: E402
from src.data.batch_agregation import (  # noqa: E402
    TABLE_CIBLE,
    TABLE_ETAT,
    AgregateurBatch,
    Batch,
    EcrivainMonitoring,
)
from src.data.ecrivain_predictions import (  # noqa: E402
    TABLE_PREDICTIONS,
    EcrivainPredictions,
)
from src.data.injecteur_csv import CSV_DEFAUT, InjecteurCsv, RapportInjection  # noqa: E402
from src.data.source_transactions import SourceSimulee, SourceSql  # noqa: E402

logger = logging.getLogger("demo_pipeline")

#: Flux d'agregation propre a la demonstration. Il porte SON watermark, donc la
#: demonstration ne perturbe pas les flux des etapes precedentes.
FLUX_DEMO = "demo_p8_6a"

#: Lot d'injection. Permet de retrouver — et de ne retirer que — les lignes que
#: la demonstration a inserees.
BATCH_ID_DEMO = "demo_p8_6a"

#: Fenetre de demonstration par defaut. Choisie sur les DONNEES (voir
#: `docs/p8_6a_demo_temps_reel.md`) : lundi 4 mai 2026, heures pleines, ~3 200
#: transactions/heure, 90 jours d'historique disponibles en amont.
DEBUT_DEFAUT = "2026-05-04 09:00"
FIN_DEFAUT = "2026-05-04 12:00"

#: Profondeur d'amorcage, en jours. `jours_recommandes` de `HISTORIQUE_ML`.
AMORCAGE_JOURS = 90

#: Bases sur lesquelles `--reset-demo` accepte de travailler. Garde-fou : la
#: demonstration est LOCALE, et une base de production ne doit jamais pouvoir
#: etre atteinte par une commande de nettoyage, meme par erreur de variable
#: d'environnement.
BASES_AUTORISEES = frozenset({"MyWafacash_Dev"})


# ---------------------------------------------------------------------------
# Garde-fou de base
# ---------------------------------------------------------------------------


def verifier_base_locale() -> str:
    """Refuse de continuer si la base visee n'est pas une base de demonstration.

    `--reset-demo` efface des lignes. Le seul rempart contre un `MYWAFACASH_SQL_DATABASE`
    mal positionne est ce controle, fait AVANT toute ecriture.
    """
    base = str(parametres()["base"])
    if base not in BASES_AUTORISEES:
        raise SystemExit(
            f"REFUS : la base configuree est {base!r}, qui n'est pas une base de "
            f"demonstration. Bases autorisees : {sorted(BASES_AUTORISEES)}.\n"
            "La demonstration P8-6A est LOCALE. Verifier "
            "MYWAFACASH_SQL_DATABASE avant de recommencer."
        )
    return base


# ---------------------------------------------------------------------------
# Reinitialisation
# ---------------------------------------------------------------------------


def reinitialiser_demo(
    debut: pd.Timestamp,
    fin: pd.Timestamp,
    batch_id: str = BATCH_ID_DEMO,
    flux: str = FLUX_DEMO,
    confirme: bool = False,
    vider_fenetre: bool = False,
) -> dict[str, int]:
    """Remet a zero les SEULES tables operationnelles de la demonstration.

    Ce qui est efface, et rien d'autre :

    - les lignes de `raw_transactions` inserees par la demonstration, reperees
      par leur `_batch_id` — l'historique charge en P8-0 est donc intact.
      Avec `vider_fenetre=True`, la fenetre demontree est videe QUEL QUE SOIT
      le lot d'origine : c'est ce qui permet de rejouer une demonstration sur
      une fenetre deja chargee en P8-0. La borne `MN_date_op > debut` reste
      stricte, donc l'amorcage n'est jamais atteint ;
    - les agregats de `monitoring_activite_produits` de la fenetre demontree ;
    - les previsions de `monitoring_predictions` de la fenetre demontree ;
    - le watermark du flux de demonstration.

    Ce qui n'est JAMAIS touche : le CSV, les modeles, les artefacts, le code,
    le routage, le referentiel, l'historique d'amorcage. Aucun `DROP`, aucun
    `TRUNCATE`, aucune suppression non bornee.
    """
    base = verifier_base_locale()
    if not confirme:
        raise SystemExit(
            "REFUS : --reset-demo efface des lignes. Confirmer avec --oui-effacer."
        )

    jour_debut = pd.Timestamp(debut).normalize().to_pydatetime().date()
    jour_fin = pd.Timestamp(fin).normalize().to_pydatetime().date()
    compte: dict[str, int] = {}

    with connexion() as conn:
        curseur = conn.cursor()

        curseur.execute(
            f"DELETE FROM {TABLE_PREDICTIONS} WHERE date_plage BETWEEN ? AND ?",
            (jour_debut, jour_fin),
        )
        compte["predictions"] = max(curseur.rowcount, 0)

        curseur.execute(
            f"DELETE FROM {TABLE_CIBLE} WHERE date_plage BETWEEN ? AND ?",
            (jour_debut, jour_fin),
        )
        compte["monitoring"] = max(curseur.rowcount, 0)

        curseur.execute(f"DELETE FROM {TABLE_ETAT} WHERE flux = ?", (flux,))
        compte["watermark"] = max(curseur.rowcount, 0)

        if vider_fenetre:
            # La fenetre demontree est VIDEE, quel que soit le lot qui l'a
            # remplie. Necessaire parce que le chargement initial (P8-0,
            # `_batch_id = 'historique_complet'`) a deja insere ces lignes :
            # sans cela, l'injecteur n'aurait rien a inserer et la
            # demonstration ne montrerait pas la table se remplir.
            #
            # La borne temporelle est STRICTE : `MN_date_op > debut`. Tout
            # l'historique d'amorcage, qui est ANTERIEUR ou EGAL a `debut`,
            # est donc hors de portee de ce DELETE. C'est ce qui rend
            # l'operation rejouable sans jamais eroder le passe.
            curseur.execute(
                "DELETE FROM dbo.raw_transactions "
                "WHERE MN_date_op > ? AND MN_date_op <= ?",
                (
                    pd.Timestamp(debut).to_pydatetime(),
                    pd.Timestamp(fin).to_pydatetime(),
                ),
            )
        else:
            # Borne DOUBLE : le lot d'injection ET la fenetre temporelle. Ne
            # retire que ce que la demonstration a elle-meme insere.
            curseur.execute(
                "DELETE FROM dbo.raw_transactions "
                "WHERE _batch_id = ? AND MN_date_op > ? AND MN_date_op <= ?",
                (
                    batch_id,
                    pd.Timestamp(debut).to_pydatetime(),
                    pd.Timestamp(fin).to_pydatetime(),
                ),
            )
        compte["raw_transactions"] = max(curseur.rowcount, 0)

        conn.commit()

    logger.warning(
        "Reset demo sur [%s] : %d prevision(s), %d agregat(s), %d watermark(s), "
        "%d transaction(s) injectee(s) supprimees. Historique d'amorcage INTACT.",
        base,
        compte["predictions"],
        compte["monitoring"],
        compte["watermark"],
        compte["raw_transactions"],
    )
    return compte


# ---------------------------------------------------------------------------
# Verification de l'amorcage
# ---------------------------------------------------------------------------


def amorcer_watermark(debut: pd.Timestamp, flux: str = FLUX_DEMO) -> bool:
    """Positionne le watermark du flux de demo a l'instant de depart.

    POURQUOI CETTE ETAPE EST INDISPENSABLE
    --------------------------------------
    Le batch traite ``]watermark, borne_haute]``. Un flux neuf a un watermark
    `None`, ce que `SourceTransactions.lire` interprete — correctement — par
    « depuis le debut des temps ». Le TOUT PREMIER cycle relirait donc les
    8,87 M lignes de l'historique d'amorcage pour les agreger a nouveau, au lieu
    des quelques dizaines de transactions de sa tranche de 2 minutes.

    Ce n'est pas un defaut du batch : c'est le comportement voulu pour un flux
    qui doit rattraper tout un historique. C'est en revanche l'inverse de ce que
    veut la demonstration, qui part d'un passe DEJA agrege.

    Amorcer le watermark a `debut` dit donc au batch : « tout ce qui precede est
    considere comme traite ; commence a l'instant de la demonstration ». C'est
    exactement ce que faisait P8-5, dont le flux portait un watermark au
    2026-05-01 10:15.

    Le `watermark_row_id` est laisse a 0 : il ne sert qu'a detecter les
    retardataires, et la demonstration n'en produit pas (l'injecteur insere
    toujours dans l'ordre chronologique).
    """
    ecrivain = EcrivainMonitoring()
    existant, _row = ecrivain.lire_etat(flux)
    if existant is not None:
        logger.info(
            "Watermark du flux %r deja pose a %s : amorcage inutile.", flux, existant
        )
        return False

    ecrivain.ecrire_etat(flux, pd.Timestamp(debut), 0, 0)
    logger.info(
        "Watermark du flux %r amorce a %s : l'historique anterieur est "
        "considere comme deja traite, le batch ne le relira pas.",
        flux,
        pd.Timestamp(debut),
    )
    return True


def verifier_amorcage(debut: pd.Timestamp, jours: int = AMORCAGE_JOURS) -> dict:
    """Constate que l'historique d'amorcage est bien present AVANT de simuler.

    Ne charge rien : l'amorcage est cense etre deja en base (chargement P8-0).
    Une demonstration lancee sans amorcage produirait des refus
    `historique_insuffisant` parfaitement corrects mais sans interet.
    """
    borne_basse = (pd.Timestamp(debut) - pd.Timedelta(days=jours)).normalize()
    with connexion() as conn:
        curseur = conn.cursor()
        curseur.execute(
            "SELECT COUNT_BIG(*), MIN(MN_date_op), MAX(MN_date_op), "
            "       COUNT(DISTINCT CAST(MN_date_op AS date)) "
            "FROM dbo.raw_transactions WHERE MN_date_op > ? AND MN_date_op <= ?",
            (borne_basse.to_pydatetime(), pd.Timestamp(debut).to_pydatetime()),
        )
        lignes, mini, maxi, jours_distincts = curseur.fetchone()

    constat = {
        "debut_historique": borne_basse,
        "fin_historique": pd.Timestamp(debut),
        "transactions": int(lignes or 0),
        "premiere": pd.Timestamp(mini) if mini else None,
        "derniere": pd.Timestamp(maxi) if maxi else None,
        "jours_couverts": int(jours_distincts or 0),
        "suffisant": int(jours_distincts or 0) >= 28,
    }
    return constat


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------


@dataclass
class Totaux:
    """Compteurs de la demonstration, pour le resume final."""

    cycles: int = 0
    injectees: int = 0
    injections_lues: int = 0
    doublons: int = 0
    tx_batch: int = 0
    lignes_creees: int = 0
    lignes_majs: int = 0
    lignes_inchangees: int = 0
    salves_15min: int = 0
    salves_heure: int = 0
    previsions: int = 0
    refus: int = 0
    ecrites: int = 0
    maj_predictions: int = 0
    inchangees_predictions: int = 0
    erreurs: list[str] = field(default_factory=list)
    secondes: float = 0.0


def executer_demo(
    debut: pd.Timestamp,
    fin: pd.Timestamp,
    pas_minutes: int = 2,
    chemin_csv: Path | None = None,
    flux: str = FLUX_DEMO,
    batch_id: str = BATCH_ID_DEMO,
    predire: bool = True,
) -> Totaux:
    """Deroule la demonstration, cycle par cycle, en temps SIMULE.

    L'ordre des operations est celui de la production, et il n'est pas
    negociable : on n'agrege que ce qui est en base, et on ne predit que ce qui
    est agrege.

        1. injecter dans `raw_transactions` ce qui est arrive jusqu'a T
        2. faire tourner le batch jusqu'a T
        3. interroger l'ordonnanceur — qui ne declenchera que si un watermark
           de maille vient d'etre franchi
        4. ecrire les previsions produites
    """
    verifier_base_locale()
    if fin <= debut:
        raise SystemExit(f"Fenetre vide : fin {fin} <= debut {debut}")

    # Sans cet amorcage, le premier cycle relirait tout l'historique. Voir la
    # docstring de `amorcer_watermark`.
    amorcer_watermark(debut, flux)

    totaux = Totaux()
    depart_reel = time.perf_counter()

    ecrivain_monitoring = EcrivainMonitoring()
    agregateur = AgregateurBatch()
    # `SourceSql` lit la table REELLE ; `SourceSimulee` la borne au temps
    # simule. La double borne est voulue : la table ne contient deja que le
    # passe (l'injecteur s'en charge), et la source refuse en plus de lire
    # au-dela de T. Si l'une des deux barrieres cedait, l'autre tiendrait.
    source = SourceSimulee(SourceSql(), temps_simule=debut)
    batch = Batch(source, agregateur, ecrivain_monitoring, flux=flux)

    ordonnanceur = None
    ecrivain_predictions = None
    if predire:
        from src.inference.ordonnanceur import Ordonnanceur
        from src.inference.predictor import Predicteur
        from src.inference.source_activite import SourceMonitoringSql

        # Construits UNE fois : les artefacts LightGBM ne sont pas relus a
        # chaque cycle.
        ordonnanceur = Ordonnanceur(SourceMonitoringSql(), Predicteur())
        ecrivain_predictions = EcrivainPredictions()

    injecteur = InjecteurCsv(
        chemin_csv=chemin_csv or CSV_DEFAUT, batch_id=batch_id
    )
    injecteur.ouvrir(debut)

    instants = pd.date_range(
        pd.Timestamp(debut) + pd.Timedelta(minutes=pas_minutes),
        pd.Timestamp(fin),
        freq=f"{pas_minutes}min",
    )

    try:
        for instant in instants:
            totaux.cycles += 1

            # --- 1. arrivee des transactions -----------------------------
            injection = injecteur.injecter_jusqu_a(instant)
            totaux.injections_lues += injection.lues
            totaux.injectees += injection.inserees
            totaux.doublons += injection.doublons

            # --- 2. batch -------------------------------------------------
            source.avancer_a(instant)
            rapport = batch.executer(instant)
            totaux.tx_batch += rapport.transactions_lues
            totaux.lignes_creees += rapport.lignes_inserees
            totaux.lignes_majs += rapport.lignes_mises_a_jour
            totaux.lignes_inchangees += rapport.lignes_inchangees

            # --- 3. ordonnancement ---------------------------------------
            details_salves: list[str] = []
            if ordonnanceur is not None:
                ordonnancement = ordonnanceur.executer()
                for declenchement in ordonnancement.declenchements:
                    if not declenchement.declenche:
                        continue
                    if declenchement.niveau == "15min":
                        totaux.salves_15min += 1
                    else:
                        totaux.salves_heure += 1
                    servis = len(declenchement.servis)
                    refuses = len(declenchement.refuses)
                    totaux.previsions += servis
                    totaux.refus += refuses
                    details_salves.append(
                        f"{servis} servi(s)/{refuses} refus [{declenchement.niveau} "
                        f"-> {declenchement.instant_cible}]"
                    )

                # --- 4. ecriture -----------------------------------------
                if ordonnancement.resultats and ecrivain_predictions is not None:
                    try:
                        ecriture = ecrivain_predictions.ecrire(
                            list(ordonnancement.resultats)
                        )
                        totaux.ecrites += ecriture.inserees
                        totaux.maj_predictions += ecriture.mises_a_jour
                        totaux.inchangees_predictions += ecriture.inchangees
                    except Exception as erreur:  # noqa: BLE001 - journalise, ne masque pas
                        message = f"{instant} : ecriture previsions — {erreur}"
                        totaux.erreurs.append(message)
                        logger.error(message)

            _journaliser_cycle(instant, injection, rapport, details_salves)

    finally:
        injecteur.fermer()

    totaux.secondes = time.perf_counter() - depart_reel
    return totaux


def _journaliser_cycle(
    instant: pd.Timestamp,
    injection: RapportInjection,
    rapport,
    details_salves: list[str],
) -> None:
    """Une ligne par cycle, lisible. Les salves sont mises en evidence."""
    base = (
        f"[{instant:%H:%M}] +{injection.inserees:>5} tx injectees | "
        f"batch {rapport.transactions_lues:>5} lues, "
        f"{rapport.lignes_inserees:>3} creees, {rapport.lignes_mises_a_jour:>3} maj"
    )
    if details_salves:
        logger.info("%s | PREVISIONS : %s", base, " ; ".join(details_salves))
    else:
        logger.info("%s | previsions : 0", base)


# ---------------------------------------------------------------------------
# Resume
# ---------------------------------------------------------------------------


def compter_en_base(debut: pd.Timestamp, fin: pd.Timestamp, batch_id: str) -> dict:
    """Etat des tables apres la demonstration."""
    jour_debut = pd.Timestamp(debut).normalize().to_pydatetime().date()
    jour_fin = pd.Timestamp(fin).normalize().to_pydatetime().date()
    with connexion() as conn:
        curseur = conn.cursor()
        curseur.execute(
            "SELECT COUNT_BIG(*) FROM dbo.raw_transactions WHERE _batch_id = ?",
            (batch_id,),
        )
        raw_demo = curseur.fetchone()[0]
        curseur.execute("SELECT COUNT_BIG(*) FROM dbo.raw_transactions")
        raw_total = curseur.fetchone()[0]
        curseur.execute(
            f"SELECT COUNT_BIG(*) FROM {TABLE_CIBLE} WHERE date_plage BETWEEN ? AND ?",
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
            f"SELECT COUNT_BIG(*) FROM {TABLE_PREDICTIONS} "
            "WHERE date_plage BETWEEN ? AND ? AND prediction IS NULL",
            (jour_debut, jour_fin),
        )
        nulles = curseur.fetchone()[0]
    return {
        "raw_demo": int(raw_demo),
        "raw_total": int(raw_total),
        "monitoring": int(monitoring),
        "predictions": int(predictions),
        "predictions_nulles": int(nulles),
    }


def transactions_attendues(debut: pd.Timestamp, fin: pd.Timestamp, chemin_csv: Path) -> int:
    """Compte, DEPUIS LE CSV, les transactions de la fenetre ]debut, fin].

    Sert au controle de bouclage : ce que la demonstration a injecte doit egaler
    ce que le fichier contient pour la meme fenetre. Le comptage se fait par
    lecture positionnee, pas par relecture des 8,88 M lignes.
    """
    from src.data.injecteur_csv import ENCODAGE_CSV, SEPARATEUR, IndexCsv

    index = IndexCsv.charger_ou_construire(Path(chemin_csv))
    # Le CSV est DECROISSANT : on part de la borne haute et on remonte le temps.
    offset = index.offset_depart(fin)
    if offset < 0:
        return 0

    borne_basse = pd.Timestamp(debut).strftime("%Y-%m-%d %H:%M:%S")
    borne_haute = pd.Timestamp(fin).strftime("%Y-%m-%d %H:%M:%S")
    total = 0
    with open(chemin_csv, "r", encoding=ENCODAGE_CSV, newline="") as flux:
        flux.seek(offset)
        for ligne in flux:
            champs = ligne.rstrip("\r\n").split(SEPARATEUR)
            if len(champs) != 5:
                continue
            date_op = champs[1]
            if date_op > borne_haute:
                continue
            if date_op <= borne_basse:
                break
            total += 1
    return total


def afficher_resume(
    totaux: Totaux,
    debut: pd.Timestamp,
    fin: pd.Timestamp,
    pas_minutes: int,
    etat: dict,
    attendues: int,
) -> None:
    largeur = 66
    print()
    print("=" * largeur)
    print("RESUME DE LA DEMONSTRATION P8-6A")
    print("=" * largeur)
    print(f"  Periode simulee            : ]{debut}, {fin}]")
    print(f"  Pas                        : {pas_minutes} min (temps virtuel)")
    print(f"  Cycles                     : {totaux.cycles}")
    print(f"  Duree reelle               : {totaux.secondes:.1f} s")
    print("-" * largeur)
    print(f"  Transactions injectees     : {totaux.injectees:,}")
    print(f"  Transactions attendues CSV : {attendues:,}")
    ecart = totaux.injectees - attendues
    verdict = "OK" if ecart == 0 else f"ECART {ecart:+,}"
    print(f"  Bouclage injection         : {verdict}")
    print(f"  Doublons ignores           : {totaux.doublons:,}")
    print("-" * largeur)
    print(f"  raw_transactions (demo)    : {etat['raw_demo']:,}")
    print(f"  raw_transactions (total)   : {etat['raw_total']:,}")
    print(f"  monitoring_activite        : {etat['monitoring']:,} lignes")
    print(f"    dont creees / maj        : {totaux.lignes_creees:,} / {totaux.lignes_majs:,}")
    print("-" * largeur)
    print(f"  Salves 15min               : {totaux.salves_15min}")
    print(f"  Salves heure               : {totaux.salves_heure}")
    print(f"  Previsions servies         : {totaux.previsions}")
    print(f"  Refus                      : {totaux.refus}")
    print("-" * largeur)
    print(f"  monitoring_predictions     : {etat['predictions']:,} lignes")
    print(f"    dont prediction NULL     : {etat['predictions_nulles']:,}")
    print(f"    inserees / maj / inchang.: {totaux.ecrites} / "
          f"{totaux.maj_predictions} / {totaux.inchangees_predictions}")
    print("-" * largeur)
    print(f"  Erreurs                    : {len(totaux.erreurs)}")
    for erreur in totaux.erreurs:
        print(f"    - {erreur}")
    print("=" * largeur)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def analyser_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    analyseur = argparse.ArgumentParser(
        description="Demonstration locale du pipeline en temps simule (P8-6A).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    analyseur.add_argument(
        "--reset-demo",
        action="store_true",
        help="Remet a zero les tables operationnelles de demonstration.",
    )
    analyseur.add_argument(
        "--oui-effacer",
        action="store_true",
        help="Confirme explicitement la suppression demandee par --reset-demo.",
    )
    analyseur.add_argument(
        "--vider-fenetre",
        action="store_true",
        help="Avec --reset-demo : vide la fenetre demontree de raw_transactions "
        "quel que soit le lot d'origine, pour rejouer une demonstration sur une "
        "fenetre deja chargee. N'atteint jamais l'historique d'amorcage.",
    )
    analyseur.add_argument(
        "--run-demo", action="store_true", help="Execute la demonstration."
    )
    analyseur.add_argument("--start", default=DEBUT_DEFAUT, help="Debut du temps simule.")
    analyseur.add_argument("--end", default=FIN_DEFAUT, help="Fin du temps simule (INCLUSE).")
    analyseur.add_argument(
        "--step-minutes", type=int, default=2, help="Periode du batch (defaut : 2)."
    )
    analyseur.add_argument("--csv", type=Path, default=CSV_DEFAUT)
    analyseur.add_argument("--flux", default=FLUX_DEMO)
    analyseur.add_argument("--batch-id", default=BATCH_ID_DEMO)
    analyseur.add_argument(
        "--sans-prediction",
        action="store_true",
        help="Alimente les tables sans declencher le moteur ML.",
    )
    return analyseur.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("src").setLevel(logging.WARNING)

    args = analyser_arguments(argv)
    if not args.reset_demo and not args.run_demo:
        raise SystemExit("Rien a faire : preciser --reset-demo et/ou --run-demo.")

    debut = pd.Timestamp(args.start)
    fin = pd.Timestamp(args.end)
    if args.step_minutes <= 0:
        raise SystemExit("--step-minutes doit etre strictement positif.")

    if args.reset_demo:
        reinitialiser_demo(
            debut,
            fin,
            args.batch_id,
            args.flux,
            confirme=args.oui_effacer,
            vider_fenetre=args.vider_fenetre,
        )

    if not args.run_demo:
        return 0

    amorcage = verifier_amorcage(debut)
    logger.info(
        "Amorcage : %s -> %s | %d transactions, %d jours couverts%s",
        amorcage["debut_historique"].date(),
        amorcage["fin_historique"],
        amorcage["transactions"],
        amorcage["jours_couverts"],
        "" if amorcage["suffisant"] else "  << INSUFFISANT (< 28 jours) >>",
    )
    if not amorcage["suffisant"]:
        logger.warning(
            "L'historique d'amorcage est sous le seuil contractuel de 28 jours "
            "observables : le moteur refusera les previsions pour "
            "historique_insuffisant. C'est un refus CORRECT, pas une panne."
        )

    logger.info("Simulation ]%s, %s] au pas de %d min.", debut, fin, args.step_minutes)
    totaux = executer_demo(
        debut,
        fin,
        args.step_minutes,
        chemin_csv=args.csv,
        flux=args.flux,
        batch_id=args.batch_id,
        predire=not args.sans_prediction,
    )

    etat = compter_en_base(debut, fin, args.batch_id)
    attendues = transactions_attendues(debut, fin, args.csv)
    afficher_resume(totaux, debut, fin, args.step_minutes, etat, attendues)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
