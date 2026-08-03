"""Génère un dataset simulé d'activité transactionnelle MyWafacash.

Reproduit les propriétés statistiques attendues (cahier des charges,
section 4 ; plan de travail, étape 2.4) : saisonnalité intra-journalière
(pics du matin/midi/soir, creux nocturne jamais totalement nul), effet
week-end, effet fin de mois, hétérogénéité entre produits, et un bruit de
comptage (Poisson) autour du niveau attendu.

Sert de solution de repli / d'utilitaire de test : génère directement le
format déjà agrégé (produit, date, slot, nb_transactions), sans passer
par des logs bruts. Les données réelles utilisent maintenant
`src.data.aggregate_raw_logs` (logs à grain fin) comme source primaire ;
ce module reste utile pour tester le pipeline avec un autre nombre de
jours/produits sans dépendre d'un fichier réel.

Note : le cahier des charges mentionne 6 produits ("modalités") alors que
le fichier fourni en contient 8 (transfert_argent, paiement_fawatir,
paiement_vignette, versement_propre, paiement_car, retrait_especes,
rechargement_mobile, paiement_assurance) — point à confirmer avec
l'encadrant (plan de travail, 1.4). Ce générateur reprend par défaut les
8 produits du fichier fourni ; ajuster `PRODUITS_PAR_DEFAUT` (ou passer
`produits=[...]` à `generer_donnees_simulees`) une fois le nombre exact
confirmé.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import NB_SLOTS_JOUR, RACINE_PROJET

PRODUITS_PAR_DEFAUT = [
    "transfert_argent",
    "paiement_fawatir",
    "paiement_vignette",
    "versement_propre",
    "paiement_car",
    "retrait_especes",
    "rechargement_mobile",
    "paiement_assurance",
]

# Paramètres illustratifs par produit (hétérogénéité), à ajuster une fois des
# données réelles disponibles :
#   volume_base    : amplitude moyenne au pic (transactions / créneau de 15 min)
#   poids_matin/midi/soir : poids relatif de chaque pic intra-journalier
#   effet_weekend  : multiplicateur appliqué samedi/dimanche
#   effet_fin_mois : multiplicateur appliqué sur les 5 derniers jours du mois
PARAMETRES_PRODUITS = {
    "transfert_argent": dict(volume_base=14, poids_matin=0.7, poids_midi=0.6, poids_soir=1.0, effet_weekend=0.75, effet_fin_mois=1.35),
    "paiement_fawatir": dict(volume_base=9, poids_matin=0.5, poids_midi=0.7, poids_soir=0.6, effet_weekend=0.55, effet_fin_mois=1.8),
    "paiement_vignette": dict(volume_base=3, poids_matin=0.6, poids_midi=0.8, poids_soir=0.4, effet_weekend=0.4, effet_fin_mois=1.1),
    "versement_propre": dict(volume_base=6, poids_matin=0.8, poids_midi=0.6, poids_soir=0.5, effet_weekend=0.6, effet_fin_mois=1.4),
    "paiement_car": dict(volume_base=4, poids_matin=0.9, poids_midi=0.5, poids_soir=0.6, effet_weekend=0.85, effet_fin_mois=1.05),
    "retrait_especes": dict(volume_base=11, poids_matin=1.0, poids_midi=0.7, poids_soir=0.9, effet_weekend=1.15, effet_fin_mois=1.5),
    "rechargement_mobile": dict(volume_base=8, poids_matin=0.5, poids_midi=0.6, poids_soir=1.0, effet_weekend=1.25, effet_fin_mois=1.1),
    "paiement_assurance": dict(volume_base=2, poids_matin=0.7, poids_midi=0.9, poids_soir=0.3, effet_weekend=0.3, effet_fin_mois=1.2),
}

# Paramètres de repli pour un produit non listé dans PARAMETRES_PRODUITS.
PARAMETRES_DEFAUT = dict(volume_base=6, poids_matin=0.6, poids_midi=0.6, poids_soir=0.6, effet_weekend=0.7, effet_fin_mois=1.2)


def _forme_intra_journaliere(poids_matin: float, poids_midi: float, poids_soir: float) -> np.ndarray:
    """Forme (longueur NB_SLOTS_JOUR, maximum normalisé à 1) combinant trois
    pics gaussiens (matin/midi/soir) et un plancher d'activité nocturne."""
    slots = np.arange(1, NB_SLOTS_JOUR + 1)
    heures = (slots - 1) / 4  # heure décimale de début de chaque slot (0.0 à 23.75)

    def gaussienne(heure_centre: float, largeur: float) -> np.ndarray:
        return np.exp(-0.5 * ((heures - heure_centre) / largeur) ** 2)

    forme = (
        poids_matin * gaussienne(9.5, 1.5)
        + poids_midi * gaussienne(13.0, 1.2)
        + poids_soir * gaussienne(18.5, 2.0)
        + 0.03  # activité résiduelle nocturne, jamais totalement nulle
    )
    return forme / forme.max()


def generer_donnees_simulees(
    nb_jours: int = 120,
    produits: list[str] | None = None,
    date_debut: str = "2026-03-16",
    graine: int | None = 42,
) -> pd.DataFrame:
    """Génère un DataFrame simulé complet (produit, date, slot, nb_transactions).

    Args:
        nb_jours: nombre de jours consécutifs à générer.
        produits: produits à simuler (défaut : PRODUITS_PAR_DEFAUT ; voir la
            note sur l'ambiguïté 6 vs 8 produits en tête de module).
        date_debut: première date générée (YYYY-MM-DD).
        graine: graine du générateur aléatoire pour la reproductibilité
            (None pour un tirage non reproductible).

    Returns:
        DataFrame complet (une ligne par produit x date x slot), trié par
        (produit, date, slot), avec nb_transactions >= 0 (bruit de Poisson).
    """
    produits = produits or PRODUITS_PAR_DEFAUT
    rng = np.random.default_rng(graine)

    dates = pd.date_range(date_debut, periods=nb_jours, freq="D")
    fin_du_mois = dates + pd.offsets.MonthEnd(0)
    est_fin_mois = (fin_du_mois - dates).days < 5
    est_weekend = dates.dayofweek.isin([5, 6])

    blocs = []
    for produit in produits:
        parametres = PARAMETRES_PRODUITS.get(produit, PARAMETRES_DEFAUT)
        forme = _forme_intra_journaliere(parametres["poids_matin"], parametres["poids_midi"], parametres["poids_soir"])

        multiplicateur_jour = np.ones(nb_jours)
        multiplicateur_jour[est_weekend] *= parametres["effet_weekend"]
        multiplicateur_jour[est_fin_mois] *= parametres["effet_fin_mois"]

        lam = parametres["volume_base"] * np.outer(multiplicateur_jour, forme)  # shape (nb_jours, NB_SLOTS_JOUR)
        nb_transactions = rng.poisson(lam)

        blocs.append(
            pd.DataFrame(
                {
                    "produit": produit,
                    "date": np.repeat(dates, NB_SLOTS_JOUR),
                    "slot": np.tile(np.arange(1, NB_SLOTS_JOUR + 1), nb_jours),
                    "nb_transactions": nb_transactions.flatten(),
                }
            )
        )

    df = pd.concat(blocs, ignore_index=True)
    df["produit"] = df["produit"].astype("category")
    df["nb_transactions"] = df["nb_transactions"].astype("int64")

    return df.sort_values(["produit", "date", "slot"]).reset_index(drop=True)


def _parse_arguments() -> argparse.Namespace:
    analyseur = argparse.ArgumentParser(description=__doc__)
    analyseur.add_argument("--nb-jours", type=int, default=120)
    analyseur.add_argument("--graine", type=int, default=42)
    analyseur.add_argument(
        "--sortie",
        type=Path,
        default=RACINE_PROJET / "data" / "raw" / "mywafacash_activite_simulee_generee.csv",
        help="Chemin de sortie (déjà au format agrégé produit/date/slot/nb_transactions).",
    )
    return analyseur.parse_args()


if __name__ == "__main__":
    arguments = _parse_arguments()
    df_genere = generer_donnees_simulees(nb_jours=arguments.nb_jours, graine=arguments.graine)
    arguments.sortie.parent.mkdir(parents=True, exist_ok=True)
    df_genere.to_csv(arguments.sortie, index=False)
    print(f"{len(df_genere)} lignes écrites dans {arguments.sortie}")
