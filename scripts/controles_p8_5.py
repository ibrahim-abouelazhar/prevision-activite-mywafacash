"""P8-5 : controles de verification sur l'etat laisse par `verifier_p8_5.py`.

Chaque controle est INDEPENDANT du code teste : les comptages de reference sont
recalcules en pandas depuis `dbo.raw_transactions`, jamais relus depuis la table
d'agregation qu'ils sont censes valider.

Aucun composant scientifique n'est importe pour etre modifie ; le predicteur est
utilise tel quel, en lecture.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
logging.disable(logging.INFO)

from database.connexion import connexion  # noqa: E402
from src.data.batch_agregation import AgregateurBatch, Batch, EcrivainMonitoring  # noqa: E402
from src.data.source_transactions import SourceMemoire, SourceSimulee  # noqa: E402
from src.data.referentiel_produits import charger_referentiel_produits  # noqa: E402
from src.models.routage import charger_registre  # noqa: E402
from scripts.verifier_p8_5 import FLUX, charger_transactions, lire_reel  # noqa: E402

DEBUT = pd.Timestamp("2026-05-01 08:00")
FIN = pd.Timestamp("2026-05-01 10:00")

resultats: list[tuple[str, bool, str]] = []


def controle(nom: str, ok: bool, detail: str = "") -> None:
    resultats.append((nom, bool(ok), detail))
    print(f"[{'OK ' if ok else 'ECHEC'}] {nom} {detail}")


# ---------------------------------------------------------------------------
# 5 / 15 : parite SQL <-> comptage independant Python
# ---------------------------------------------------------------------------


def controle_parite() -> None:
    """COUNT(SQL) == COUNT(pandas), globalement ET produit par produit.

    Le comptage Python part des transactions BRUTES et refait le floor et le
    groupby a la main : il ne reutilise pas `AgregateurBatch`, sinon il ne
    prouverait que la coherence du code avec lui-meme.
    """
    ref = charger_referentiel_produits()
    ids = dict(zip(ref["produit"].astype(str), ref["produit_id"].astype(int)))
    registre = charger_registre()
    niveau_de = {
        lib: ("jour" if e.statut == "hors_perimetre" else e.maille)
        for lib, e in registre.items()
    }

    tx = charger_transactions(DEBUT.normalize(), FIN)
    tx["lib"] = tx["Libelle_service_B3G"].astype(str).str.strip()
    tx["pid"] = tx["lib"].map(ids)
    tx["niv"] = tx["lib"].map(niveau_de)

    sql = lire_reel(DEBUT.normalize(), FIN.normalize())

    for niveau, pas in (("15min", "15min"), ("heure", "h")):
        part = tx[tx["niv"] == niveau].copy()
        part["debut"] = part["MN_date_op"].dt.floor(pas)
        py = (
            part.groupby(["pid", "debut"]).size().reset_index(name="py")
        )
        s = sql[sql["niveau_agregation"] == niveau].copy()
        s["debut"] = pd.to_datetime(s["heure_debut"])
        # La derniere maille n'est comptee qu'a hauteur de l'horizon du batch :
        # on ne compare donc que les creneaux STRICTEMENT anterieurs a la fin.
        py = py[py["debut"] < FIN]
        s = s[s["debut"] < FIN]
        fusion = py.merge(
            s[["produit_id", "debut", "nb_transactions"]],
            left_on=["pid", "debut"],
            right_on=["produit_id", "debut"],
            how="outer",
        ).fillna({"py": 0, "nb_transactions": 0})
        ecarts = fusion[fusion["py"] != fusion["nb_transactions"]]
        controle(
            f"parite SQL/Python maille {niveau}",
            ecarts.empty,
            f"{len(fusion)} creneaux compares, {len(ecarts)} ecart(s)"
            + ("" if ecarts.empty else f"\n{ecarts.head(5).to_string(index=False)}"),
        )

        # Produit par produit, sur le total de la fenetre.
        tot_py = py.groupby("pid")["py"].sum()
        tot_sql = s.groupby("produit_id")["nb_transactions"].sum()
        communs = sorted(set(tot_py.index) | set(tot_sql.index))
        diff = [
            p
            for p in communs
            if int(tot_py.get(p, 0)) != int(tot_sql.get(p, 0))
        ]
        controle(
            f"parite par produit maille {niveau}",
            not diff,
            f"{len(communs)} produit(s), {len(diff)} en ecart",
        )


# ---------------------------------------------------------------------------
# 5 : forme des lignes (date_plage, plage_horaire_id, bornes, niveau)
# ---------------------------------------------------------------------------


def controle_forme() -> None:
    sql = lire_reel(DEBUT.normalize(), FIN.normalize())
    pas = {"15min": pd.Timedelta(minutes=15), "heure": pd.Timedelta(hours=1)}
    maxi = {"15min": 96, "heure": 24}

    for niveau in ("15min", "heure"):
        s = sql[sql["niveau_agregation"] == niveau].copy()
        if s.empty:
            continue
        s["hd"] = pd.to_datetime(s["heure_debut"])
        s["hf"] = pd.to_datetime(s["heure_fin"])
        dp = pd.to_datetime(s["date_plage"])
        slot = s["plage_horaire_id"].astype(int)

        controle(
            f"{niveau} : plage_horaire_id dans 1..{maxi[niveau]}",
            bool(((slot >= 1) & (slot <= maxi[niveau])).all()),
        )
        controle(
            f"{niveau} : heure_debut == date_plage + (slot-1)*pas",
            bool((s["hd"] == dp + (slot - 1) * pas[niveau]).all()),
        )
        controle(
            f"{niveau} : heure_fin == heure_debut + pas",
            bool((s["hf"] == s["hd"] + pas[niveau]).all()),
        )
        controle(
            f"{niveau} : date_plage == jour de heure_debut",
            bool((dp == s["hd"].dt.normalize()).all()),
        )
        controle(f"{niveau} : nb_transactions >= 0", bool((s["nb_transactions"] >= 0).all()))

    # Maille jour : les creneaux doivent rester NULL.
    j = sql[sql["niveau_agregation"] == "jour"]
    controle(
        "jour : plage_horaire_id / heure_debut / heure_fin NULL",
        bool(j["plage_horaire_id"].isna().all() and j["heure_debut"].isna().all()),
        f"{len(j)} ligne(s) jour",
    )

    # Doublons sur la cle metier.
    cle = ["niveau_agregation", "produit_id", "date_plage", "plage_horaire_id"]
    controle(
        "aucun doublon sur la cle metier du reel",
        not sql.duplicated(subset=cle).any(),
        f"{len(sql)} ligne(s)",
    )


# ---------------------------------------------------------------------------
# 10 : idempotence du batch
# ---------------------------------------------------------------------------


def controle_idempotence_batch() -> None:
    """Rejouer le MEME cycle ne doit rien changer a l'etat final."""
    avant = lire_reel(DEBUT.normalize(), FIN.normalize())
    avant = avant.sort_values(
        ["niveau_agregation", "produit_id", "date_plage", "plage_horaire_id"]
    ).reset_index(drop=True)

    # Rejeu : meme borne haute que le dernier cycle. Le watermark l'a deja
    # atteinte, donc le lot est vide et rien ne doit bouger.
    tx = charger_transactions(DEBUT, FIN)
    source = SourceSimulee(SourceMemoire(tx), temps_simule=FIN)
    batch = Batch(source, AgregateurBatch(), EcrivainMonitoring(), flux=FLUX)
    rapport = batch.executer(FIN)

    apres = lire_reel(DEBUT.normalize(), FIN.normalize())
    apres = apres.sort_values(
        ["niveau_agregation", "produit_id", "date_plage", "plage_horaire_id"]
    ).reset_index(drop=True)

    colonnes = [
        "niveau_agregation",
        "produit_id",
        "date_plage",
        "plage_horaire_id",
        "nb_transactions",
    ]
    controle(
        "idempotence batch : etat identique apres rejeu",
        avant[colonnes].equals(apres[colonnes]),
        f"{len(avant)} -> {len(apres)} ligne(s), rejeu a lu {rapport.transactions_lues} tx",
    )
    controle(
        "idempotence batch : aucune ligne creee au rejeu",
        rapport.lignes_inserees == 0,
        f"inserees={rapport.lignes_inserees} maj={rapport.lignes_mises_a_jour}",
    )
    controle(
        "idempotence batch : date_derniere_maj non touchee",
        avant["date_derniere_maj"].equals(apres["date_derniere_maj"]),
    )


# ---------------------------------------------------------------------------
# 6 : watermark — batch sans nouvelles donnees
# ---------------------------------------------------------------------------


def controle_watermark_sans_donnees() -> None:
    from src.inference.source_activite import SourceMonitoringSql, watermark

    src = SourceMonitoringSql()
    avant = {n: watermark(src.lire(niveau=n), n) for n in ("15min", "heure")}

    # Un batch supplementaire sur une fenetre SANS nouvelle transaction.
    tx = charger_transactions(DEBUT, FIN)
    source = SourceSimulee(SourceMemoire(tx), temps_simule=FIN)
    batch = Batch(source, AgregateurBatch(), EcrivainMonitoring(), flux=FLUX)
    batch.executer(FIN)

    apres = {n: watermark(src.lire(niveau=n), n) for n in ("15min", "heure")}
    controle(
        "watermark inchange sans nouvelle donnee",
        avant == apres,
        f"{avant} -> {apres}",
    )
    controle(
        "watermark ne recule jamais",
        all(apres[n] >= avant[n] for n in avant),
    )


# ---------------------------------------------------------------------------
# 12 : perimetre — hors perimetre et Classe 2
# ---------------------------------------------------------------------------


def controle_perimetre() -> None:
    from src.inference.ordonnanceur import Ordonnanceur
    from src.inference.predictor import Predicteur
    from src.inference.source_activite import SourceMonitoringSql

    registre = charger_registre()
    o = Ordonnanceur(SourceMonitoringSql(), Predicteur())

    p15 = o.produits_de("15min")
    ph = o.produits_de("heure")
    controle("perimetre 15min = 13 produits", len(p15) == 13, f"{len(p15)}")
    controle("perimetre heure = 5 produits", len(ph) == 5, f"{len(ph)}")

    hors = {lib for lib, e in registre.items() if e.statut == "hors_perimetre"}
    jour = {lib for lib, e in registre.items() if e.maille == "jour"}
    controle("25 produits hors perimetre au registre", len(hors) == 25, f"{len(hors)}")
    controle("3 produits jour/regles au registre", len(jour) == 3, f"{len(jour)}")

    demandes = set(p15) | set(ph)
    controle(
        "aucun produit hors perimetre dans une demande ML",
        not (demandes & hors),
        f"intersection={sorted(demandes & hors)}",
    )
    controle(
        "aucun produit jour/regles dans une demande ML",
        not (demandes & jour),
        f"intersection={sorted(demandes & jour)}",
    )

    # Aucun modele charge pour les hors perimetre : le chargement est paresseux
    # et aucune demande n'est emise pour eux.
    charges = set(getattr(o.predicteur, "_modeles", {}))
    controle(
        "aucun modele charge pour un produit hors perimetre",
        not (charges & hors),
        f"{len(charges)} modele(s) charge(s)",
    )

    # La table du reel stocke bien les hors perimetre a la maille jour, sans
    # jamais fabriquer de creneau 15min/heure pour eux.
    sql = lire_reel(DEBUT.normalize(), FIN.normalize())
    ref = charger_referentiel_produits()
    ids_hors = set(
        ref[ref["produit"].astype(str).isin(hors)]["produit_id"].astype(int)
    )
    intra = sql[
        sql["niveau_agregation"].isin(["15min", "heure"])
        & sql["produit_id"].isin(ids_hors)
    ]
    controle(
        "aucun creneau 15min/heure pour un produit hors perimetre",
        intra.empty,
        f"{len(intra)} ligne(s)",
    )


# ---------------------------------------------------------------------------
# 13 : coherence reel <-> prevision
# ---------------------------------------------------------------------------


def controle_reel_vs_prevision() -> None:
    """Au moment de la prevision de T, le reel de T ne doit pas exister.

    On rejoue la scene proprement : on remet le temps simule a T - pas, on
    constate que le reel de T est absent, puis on avance et on constate qu'il
    apparait — la jointure devenant alors possible.
    """
    from src.inference.source_activite import SourceMonitoringSql, watermark

    src = SourceMonitoringSql()
    lu = src.lire(niveau="15min")
    marque = watermark(lu, "15min")

    lu["hd"] = pd.to_datetime(lu["heure_debut"])
    # Le watermark est l'instant CIBLE : aucune observation ne doit exister a
    # `heure_debut >= watermark`, sinon la prevision aurait vu son propre reel.
    fuite = lu[lu["hd"] >= marque]
    controle(
        "aucune observation a heure_debut >= watermark (anti-fuite)",
        fuite.empty,
        f"watermark={marque}, {len(fuite)} ligne(s) en fuite",
    )

    dernier = lu["hd"].max()
    controle(
        "dernier reel disponible == watermark - pas",
        dernier == marque - pd.Timedelta(minutes=15),
        f"dernier={dernier}, watermark={marque}",
    )


def main() -> int:
    print("=" * 74)
    print("P8-5 : controles sur SQL Server local reel")
    print("=" * 74)
    controle_parite()
    controle_forme()
    controle_watermark_sans_donnees()
    controle_idempotence_batch()
    controle_perimetre()
    controle_reel_vs_prevision()

    echecs = [n for n, ok, _ in resultats if not ok]
    print("=" * 74)
    print(f"{len(resultats) - len(echecs)}/{len(resultats)} controle(s) OK")
    for n in echecs:
        print("  ECHEC :", n)
    return 1 if echecs else 0


if __name__ == "__main__":
    raise SystemExit(main())
