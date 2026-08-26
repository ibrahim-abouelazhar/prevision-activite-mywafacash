"""P8-5 : verification de bout en bout du pipeline, sur SQL Server local reel.

Ce script ne modifie AUCUN composant scientifique. Il n'existe que pour
OBSERVER la chaine deja construite en P8-2/P8-3/P8-4 :

    dbo.raw_transactions
        --[ SourceSimulee + Batch ]-->  dbo.monitoring_activite_produits
        --[ SourceMonitoringSql + Ordonnanceur ]--> Predicteur (LightGBM)
        --[ EcrivainPredictions ]-->    dbo.monitoring_predictions

Tout passe par `database.connexion` : c'est le vrai chemin ODBC/pyodbc, pas une
base double memoire. Le seul artifice est temporel — `SourceSimulee` masque les
transactions dont `MN_date_op > T` pour rejouer une journee de 2026 comme si
elle se deroulait maintenant.

ISOLATION
---------
Le flux de batch porte un nom dedie (`p8_5`) et la fenetre simulee est choisie
hors des dates deja peuplees par P8-2. Rien n'est supprime en masse :
`raw_transactions` n'est jamais videe, et les lignes de monitoring des autres
dates restent intactes.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from database.connexion import connexion
from src.data.batch_agregation import AgregateurBatch, Batch, EcrivainMonitoring
from src.data.ecrivain_predictions import EcrivainPredictions
from src.data.source_transactions import SourceMemoire, SourceSimulee
from src.inference.ordonnanceur import Ordonnanceur
from src.inference.predictor import Predicteur
from src.inference.source_activite import SourceMonitoringSql, watermark

logger = logging.getLogger("p8_5")

FLUX = "p8_5"


# ---------------------------------------------------------------------------
# Acces base
# ---------------------------------------------------------------------------


def charger_transactions(debut: pd.Timestamp, fin: pd.Timestamp) -> pd.DataFrame:
    """Lit ]debut, fin] de raw_transactions en UNE requete.

    Les colonnes rendues sont celles du contrat de `SourceTransactions` :
    ni montant, ni `MN_ref_op` — donc aucun dedoublonnage possible ici.
    """
    sql = (
        "SELECT _row_id, MN_date_op, Libelle_service_B3G "
        "FROM dbo.raw_transactions "
        "WHERE MN_date_op > ? AND MN_date_op <= ? "
        "ORDER BY MN_date_op, _row_id"
    )
    with connexion() as conn:
        table = pd.read_sql(
            sql, conn, params=[debut.to_pydatetime(), fin.to_pydatetime()]
        )
    table["MN_date_op"] = pd.to_datetime(table["MN_date_op"])
    return table


def reinitialiser_flux(flux: str, debut: pd.Timestamp, fin: pd.Timestamp) -> None:
    """Remet le flux et SA fenetre de monitoring a zero, rien d'autre.

    La suppression est bornee aux `date_plage` de la fenetre simulee : les
    agregats des autres jours (P8-2, janvier 2025) ne sont pas touches.
    """
    with connexion() as conn:
        cur = conn.cursor()
        cur.execute("DELETE FROM dbo.batch_agregation_etat WHERE flux = ?", (flux,))
        cur.execute(
            "DELETE FROM dbo.monitoring_activite_produits "
            "WHERE date_plage >= ? AND date_plage <= ?",
            (debut.date(), fin.date()),
        )
        cur.execute(
            "DELETE FROM dbo.monitoring_predictions "
            "WHERE date_plage >= ? AND date_plage <= ?",
            (debut.date(), fin.date()),
        )
        conn.commit()


def amorcer_historique(debut_hist: pd.Timestamp, fin_hist: pd.Timestamp) -> int:
    """Agrege d'un bloc l'historique ANTERIEUR a la fenetre simulee.

    Le moteur exige une profondeur observable d'au moins 28 jours (P5-D). La
    rejouer pas a pas couterait des dizaines de milliers de cycles sans rien
    demontrer de plus : l'amorce utilise le MEME agregateur et le MEME ecrivain
    que le batch, en un seul passage. C'est du remplissage d'historique, pas la
    partie testee — la partie testee commence a `debut_sim`.
    """
    transactions = charger_transactions(debut_hist, fin_hist)
    if transactions.empty:
        return 0
    agregat = AgregateurBatch().agreger(transactions)
    EcrivainMonitoring().ecrire(agregat)
    return len(transactions)


def lire_reel(debut: pd.Timestamp, fin: pd.Timestamp) -> pd.DataFrame:
    sql = (
        "SELECT niveau_agregation, produit_id, date_plage, plage_horaire_id, "
        "heure_debut, heure_fin, nb_transactions, date_creation, date_derniere_maj "
        "FROM dbo.monitoring_activite_produits "
        "WHERE date_plage >= ? AND date_plage <= ?"
    )
    with connexion() as conn:
        return pd.read_sql(sql, conn, params=[debut.date(), fin.date()])


def lire_predictions(debut: pd.Timestamp, fin: pd.Timestamp) -> pd.DataFrame:
    sql = (
        "SELECT niveau_agregation, produit_id, date_plage, plage_horaire_id, "
        "heure_debut, heure_fin, prediction, statut, message, "
        "date_creation, date_derniere_maj "
        "FROM dbo.monitoring_predictions "
        "WHERE date_plage >= ? AND date_plage <= ? "
        "ORDER BY niveau_agregation, heure_debut, produit_id"
    )
    with connexion() as conn:
        return pd.read_sql(sql, conn, params=[debut.date(), fin.date()])


# ---------------------------------------------------------------------------
# Boucle de cycles
# ---------------------------------------------------------------------------


def executer_cycles(
    debut_sim: pd.Timestamp,
    fin_sim: pd.Timestamp,
    pas_minutes: int,
    persister: bool = True,
    ordonnanceur: Ordonnanceur | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Bat le batch toutes les `pas_minutes` et interroge l'ordonnanceur apres.

    Renvoie le tableau de suivi demande par P8-5 section 14 et un dictionnaire
    d'observations pour le rapport.
    """
    transactions = charger_transactions(debut_sim, fin_sim)
    logger.info("Fenetre simulee : %d transactions chargees.", len(transactions))

    socle = SourceMemoire(transactions)
    source = SourceSimulee(socle, temps_simule=debut_sim)
    batch = Batch(source, AgregateurBatch(), EcrivainMonitoring(), flux=FLUX)

    # Une SEULE instance de predicteur pour toute la simulation : les artefacts
    # LightGBM ne doivent pas etre relus a chaque cycle.
    if ordonnanceur is None:
        ordonnanceur = Ordonnanceur(SourceMonitoringSql(), Predicteur())
    ecrivain_pred = EcrivainPredictions() if persister else None

    lignes_suivi: list[dict] = []
    observations: dict = {"salves": []}

    instants = pd.date_range(
        debut_sim + pd.Timedelta(minutes=pas_minutes),
        fin_sim,
        freq=f"{pas_minutes}min",
    )

    for numero, instant in enumerate(instants, start=1):
        source.avancer_a(instant)
        rapport = batch.executer(instant)

        # Watermarks LUS DEPUIS LA BASE, pas depuis une variable locale : c'est
        # l'etat reellement persiste qui pilote le declenchement.
        wm = {
            niveau: watermark(ordonnanceur.source.lire(niveau=niveau), niveau)
            for niveau in ("15min", "heure")
        }

        ordonnancement = ordonnanceur.executer()
        n_pred = {"15min": 0, "heure": 0}
        for d in ordonnancement.declenchements:
            if not d.declenche:
                continue
            n_pred[d.niveau] = len(d.resultats)
            rapport_ecriture = (
                ecrivain_pred.ecrire(d.resultats) if ecrivain_pred is not None else None
            )
            motifs: dict[str, int] = {}
            for r in d.refuses:
                motifs[r.statut] = motifs.get(r.statut, 0) + 1
            observations["salves"].append(
                {
                    "cycle": numero,
                    "maintenant": instant,
                    "niveau": d.niveau,
                    "instant_cible": d.instant_cible,
                    "fin_creneau": d.fin_creneau_prevu,
                    "resultats": len(d.resultats),
                    "servis": len(d.servis),
                    "refuses": len(d.refuses),
                    "refus_par_motif": motifs,
                    "ecrites": rapport_ecriture.ecrites if rapport_ecriture else 0,
                    "ignorees_hors_maille": (
                        rapport_ecriture.ignorees_hors_maille if rapport_ecriture else 0
                    ),
                }
            )

        etat_reel = lire_reel(debut_sim.normalize(), fin_sim.normalize())
        etat_pred = lire_predictions(debut_sim.normalize(), fin_sim.normalize())

        lignes_suivi.append(
            {
                "cycle": numero,
                "maintenant": instant,
                "nouvelles_transactions": rapport.transactions_lues,
                "watermark_15min": wm["15min"],
                "watermark_heure": wm["heure"],
                "predictions_15min": n_pred["15min"],
                "predictions_heure": n_pred["heure"],
                "lignes_reel": len(etat_reel),
                "lignes_prediction": len(etat_pred),
            }
        )

    suivi = pd.DataFrame(lignes_suivi)
    observations["ordonnanceur"] = ordonnanceur
    observations["source"] = source
    observations["batch"] = batch
    return suivi, observations


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="P8-5 : verification du pipeline complet")
    p.add_argument("--debut", default="2026-05-01 08:00")
    p.add_argument("--fin", default="2026-05-01 10:00")
    p.add_argument("--pas", type=int, default=2)
    p.add_argument("--jours-historique", type=int, default=60)
    p.add_argument("--sans-amorce", action="store_true")
    p.add_argument("--sans-persistance", action="store_true")
    args = p.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )

    debut = pd.Timestamp(args.debut)
    fin = pd.Timestamp(args.fin)

    reinitialiser_flux(FLUX, debut.normalize(), fin.normalize())

    if not args.sans_amorce:
        debut_hist = (debut - pd.Timedelta(days=args.jours_historique)).normalize()
        logger.info("Amorce de l'historique %s -> %s ...", debut_hist, debut)
        logger.info("Amorce : %d transactions agregees.", amorcer_historique(debut_hist, debut))

    suivi, observations = executer_cycles(
        debut, fin, args.pas, persister=not args.sans_persistance
    )

    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 400)
    print(suivi.to_string(index=False))

    print("\n--- SALVES ---")
    for s in observations["salves"]:
        print(s)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
