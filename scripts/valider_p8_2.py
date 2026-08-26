"""Validation de la chaine P8-2 contre la VRAIE base (etape P8-2).

Les tests de `tests/test_batch_agregation_p8_2.py` demontrent les proprietes de
la LOGIQUE en memoire. Ce script demontre les memes proprietes de bout en bout
contre `dbo.raw_transactions` et `dbo.monitoring_activite_produits` : c'est
lui qui verifie que le chemin SQL (types, collation, MERGE, NULL de la maille
jour) se comporte comme le chemin pandas.

Quatre controles :

  A. PARITE      — un comptage pandas independant, calcule directement depuis
                   raw_transactions, doit egaler ce que le batch a ecrit.
  B. REJEU       — rejouer la simulation ne modifie aucune ligne.
  C. INCREMENT   — etendre la fenetre n'ajoute que le nouveau.
  D. CONSERVATION— somme des agregats = nombre de transactions de la fenetre.

Usage
-----
    python -m scripts.valider_p8_2 --debut "2025-01-01" --fin "2025-01-03"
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

from database.connexion import connexion  # noqa: E402
from scripts.simuler_pipeline import (
    reinitialiser_etat_seul,
    reinitialiser_flux,
    simuler,
)  # noqa: E402
from src.data.batch_agregation import TABLE_CIBLE, AgregateurBatch  # noqa: E402
from src.data.source_transactions import TABLE_SOURCE  # noqa: E402

logger = logging.getLogger("valider_p8_2")

FLUX = "validation_p8_2"


def lire_brut(debut: pd.Timestamp, fin: pd.Timestamp) -> pd.DataFrame:
    """Transactions brutes de la fenetre, sans passer par le batch."""
    with connexion() as conn:
        curseur = conn.cursor()
        curseur.execute(
            f"SELECT MN_date_op, Libelle_service_B3G FROM {TABLE_SOURCE} "
            "WHERE MN_date_op > ? AND MN_date_op <= ?",
            (debut.to_pydatetime(), fin.to_pydatetime()),
        )
        lignes = curseur.fetchall()
    table = pd.DataFrame.from_records(
        [tuple(ligne) for ligne in lignes],
        columns=["MN_date_op", "Libelle_service_B3G"],
    )
    table["MN_date_op"] = pd.to_datetime(table["MN_date_op"])
    return table


def reference_pandas(brut: pd.DataFrame, agregateur: AgregateurBatch) -> pd.DataFrame:
    """Comptage INDEPENDANT du batch : produit x periode -> count."""
    table = brut.copy()
    table["produit"] = table["Libelle_service_B3G"].str.strip()
    table["niveau"] = table["produit"].map(agregateur.niveaux)
    table["produit_id"] = table["produit"].map(agregateur.ids)

    debuts = []
    for niveau, instant in zip(table["niveau"], table["MN_date_op"]):
        if niveau == "jour":
            debuts.append(instant.normalize())
        elif niveau == "heure":
            debuts.append(instant.floor("1h"))
        else:
            debuts.append(instant.floor("15min"))
    table["debut"] = debuts

    return (
        table.groupby(["niveau", "produit_id", "debut"])
        .size()
        .reset_index(name="nb")
        .sort_values(["niveau", "produit_id", "debut"])
        .reset_index(drop=True)
    )


def lire_agregats() -> pd.DataFrame:
    """Ce que le batch a effectivement ecrit en base."""
    with connexion() as conn:
        curseur = conn.cursor()
        curseur.execute(
            "SELECT niveau_agregation, produit_id, date_plage, plage_horaire_id, "
            f"heure_debut, nb_transactions, date_creation, date_derniere_maj "
            f"FROM {TABLE_CIBLE}"
        )
        lignes = curseur.fetchall()
    table = pd.DataFrame.from_records(
        [tuple(ligne) for ligne in lignes],
        columns=[
            "niveau",
            "produit_id",
            "date_plage",
            "plage_horaire_id",
            "heure_debut",
            "nb",
            "date_creation",
            "date_derniere_maj",
        ],
    )
    if table.empty:
        return table
    for colonne in ("date_plage", "heure_debut", "date_creation", "date_derniere_maj"):
        table[colonne] = pd.to_datetime(table[colonne])
    # A la maille jour, la periode commence au jour lui-meme.
    table["debut"] = table["heure_debut"].fillna(table["date_plage"])
    return table.sort_values(["niveau", "produit_id", "debut"]).reset_index(drop=True)


def controle_a_parite(reference: pd.DataFrame, agregats: pd.DataFrame) -> bool:
    """Le batch rend-il exactement le comptage pandas ?"""
    fusion = reference.merge(
        agregats[["niveau", "produit_id", "debut", "nb"]],
        on=["niveau", "produit_id", "debut"],
        how="outer",
        suffixes=("_pandas", "_sql"),
        indicator=True,
    )
    manquantes = fusion[fusion["_merge"] != "both"]
    ecarts = fusion[
        (fusion["_merge"] == "both") & (fusion["nb_pandas"] != fusion["nb_sql"])
    ]

    logger.info(
        "A. PARITE : %d periodes pandas, %d periodes SQL, %d non appariees, "
        "%d ecarts de valeur",
        len(reference),
        len(agregats),
        len(manquantes),
        len(ecarts),
    )
    if len(manquantes):
        logger.error("  periodes non appariees :\n%s", manquantes.head(10).to_string())
    if len(ecarts):
        logger.error("  ecarts de valeur :\n%s", ecarts.head(10).to_string())

    # Detail par maille, pour montrer que les quatre categories sont couvertes.
    for niveau, part in agregats.groupby("niveau"):
        logger.info(
            "    %-6s : %d lignes, %d transactions, %d produits",
            niveau,
            len(part),
            int(part["nb"].sum()),
            part["produit_id"].nunique(),
        )
    return len(manquantes) == 0 and len(ecarts) == 0


def controle_d_conservation(brut: pd.DataFrame, agregats: pd.DataFrame) -> bool:
    """Aucune transaction perdue, aucune inventee."""
    total_brut = len(brut)
    total_agrege = int(agregats["nb"].sum())
    logger.info(
        "D. CONSERVATION : %d transactions brutes, %d agregees, ecart %d",
        total_brut,
        total_agrege,
        total_agrege - total_brut,
    )
    return total_brut == total_agrege


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    analyseur = argparse.ArgumentParser(description="Validation P8-2 contre SQL.")
    analyseur.add_argument("--debut", required=True)
    analyseur.add_argument("--fin", required=True)
    analyseur.add_argument("--pas-minutes", type=int, default=2)
    args = analyseur.parse_args(argv)

    debut = pd.Timestamp(args.debut)
    fin = pd.Timestamp(args.fin)
    agregateur = AgregateurBatch()
    resultats: dict[str, bool] = {}

    # --- simulation de reference -----------------------------------------
    reinitialiser_flux(FLUX)
    simuler(debut, fin, args.pas_minutes, FLUX, en_base=False, journal_tous_les=0)

    brut = lire_brut(debut, fin)
    reference = reference_pandas(brut, agregateur)
    agregats = lire_agregats()

    resultats["A_parite"] = controle_a_parite(reference, agregats)
    resultats["D_conservation"] = controle_d_conservation(brut, agregats)

    # --- B. rejeu ---------------------------------------------------------
    # Rejeu DELIBERE : le batch refuse par defaut de revenir en arriere (garde
    # anti-ecrasement). On efface donc explicitement le watermark, SANS toucher
    # aux agregats deja ecrits : c'est bien le meme travail qui est refait
    # par-dessus lui-meme, et c'est exactement ce que l'on veut mesurer.
    avant = agregats.copy()
    reinitialiser_etat_seul(FLUX)
    simuler(debut, fin, args.pas_minutes, FLUX, en_base=False, journal_tous_les=0)
    apres = lire_agregats()

    # Ce qui doit etre STRICTEMENT identique apres un rejeu :
    #   - l'ensemble des lignes (aucune creation, aucune disparition) ;
    #   - la MESURE de chacune ;
    #   - `date_creation`, qui date la naissance de la ligne.
    memes_lignes = len(avant) == len(apres) and avant[
        ["niveau", "produit_id", "debut"]
    ].equals(apres[["niveau", "produit_id", "debut"]])
    meme_mesure = avant["nb"].equals(apres["nb"])
    meme_creation = avant["date_creation"].equals(apres["date_creation"])

    # `date_derniere_maj`, en revanche, PEUT bouger, et ce n'est pas un defaut.
    # Un rejeu pas-a-pas refait les memes 2 minutes : le creneau 00:15 est
    # reecrit a 1, puis 2, puis 3 au fil de l'horloge simulee, exactement comme
    # la premiere fois. Chacune de ces reecritures est un VRAI changement de
    # valeur au moment ou elle a lieu, et la colonne le consigne fidelement.
    # Exiger qu'elle ne bouge pas reviendrait a exiger que la base mente sur la
    # date de sa derniere ecriture. La propriete qui compte — et qui est
    # verifiee ici — est que l'ETAT FINAL de la mesure est le meme.
    # (Un rejeu en UN seul batch, lui, ne touche rien : c'est ce que verifie
    #  `test_09b_idempotence_retraitement_complet`.)
    maj_bougees = int((avant["date_derniere_maj"] != apres["date_derniere_maj"]).sum())

    logger.info(
        "B. REJEU : memes lignes = %s, meme mesure = %s, meme date_creation = %s "
        "(%d lignes ; date_derniere_maj reecrite sur %d, sans effet sur la mesure)",
        memes_lignes,
        meme_mesure,
        meme_creation,
        len(avant),
        maj_bougees,
    )
    if not meme_mesure and len(avant) == len(apres):
        differentes = avant["nb"] != apres["nb"]
        logger.error("  %d ligne(s) de mesure modifiee(s)", int(differentes.sum()))
    resultats["B_rejeu"] = memes_lignes and meme_mesure and meme_creation

    # --- C. incremental ---------------------------------------------------
    fin_etendue = fin + pd.Timedelta(days=1)
    simuler(
        fin, fin_etendue, args.pas_minutes, FLUX, en_base=False, journal_tous_les=0
    )
    etendu = lire_agregats()
    brut_etendu = lire_brut(debut, fin_etendue)
    reference_etendue = reference_pandas(brut_etendu, agregateur)
    parite_etendue = controle_a_parite(reference_etendue, etendu)
    logger.info(
        "C. INCREMENT : %d lignes -> %d lignes apres extension d'un jour, "
        "parite = %s",
        len(avant),
        len(etendu),
        parite_etendue,
    )
    resultats["C_increment"] = parite_etendue and len(etendu) >= len(avant)

    logger.info("=" * 60)
    for nom, ok in resultats.items():
        logger.info("  %-16s : %s", nom, "OK" if ok else "ECHEC")
    logger.info("=" * 60)
    return 0 if all(resultats.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
