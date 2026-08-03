"""Agrège les logs bruts de transactions en créneaux de 15 minutes.

Point d'entrée principal du pipeline pour les données réelles : les logs
sources (data/raw/mywafacash_logs_bruts_simules.csv) ne sont PAS encore
au format (produit, date, slot, nb_transactions) attendu par
`src.data.load_data` — ils sont à une granularité plus fine (5 minutes
dans le fichier fourni) et doivent d'abord passer par ce module.

Format d'entrée (une ligne par créneau fin, pas par transaction unitaire) :
    produit             : catégorielle
    date                : timestamp complet (date + heure:minute), ex. "2026-06-24 05:05:00"
    nombre_transactions : entier, déjà compté à la granularité source

Pipeline complet pour les données réelles :
    1. agreger_logs_bruts()             (ce module)
    2. completer_slots_manquants()      (src.data.load_data) — INDISPENSABLE
       ici (pas juste une précaution théorique) : la nuit, des dizaines de
       slots par produit n'ont simplement aucune ligne dans les logs bruts.
    3. valider_dataset()                (src.data.load_data)
    4. build_features()                 (src.features.build_features)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.config import CHEMIN_DONNEES_AGREGEES, CHEMIN_LOGS_BRUTS, DUREE_SLOT_MINUTES

CHEMIN_LOGS_PAR_DEFAUT = CHEMIN_LOGS_BRUTS
CHEMIN_SORTIE_PAR_DEFAUT = CHEMIN_DONNEES_AGREGEES


def agreger_logs_bruts(df_logs: pd.DataFrame) -> pd.DataFrame:
    """Agrège les logs bruts (produit, date, nombre_transactions) en créneaux de 15 min.

    Étapes, dans cet ordre précis :
        1. Parse `date` en datetime, et en extrait la date calendaire
           (jour) et l'heure/minute.
        2. Déduplique les lignes STRICTEMENT identiques (produit, date,
           nombre_transactions) — des doublons techniques (même
           enregistrement ingéré deux fois), PAS des comptes légitimes.
           Fait AVANT le groupby par slot : après agrégation, deux
           créneaux différents peuvent légitimement partager la même
           valeur de nb_transactions par pure coïncidence, et les
           "dédupliquer" à ce stade supprimerait des données valides.
        3. Calcule le slot : slot = (heure*60 + minute) // 15 + 1 (floor —
           ex. 05:05 et 05:12 tombent tous les deux dans le slot 05h00-05h15).
        4. Agrège par (produit, date, slot) en SOMMANT nombre_transactions
           (les logs sources sont déjà comptés à une granularité plus
           fine que 15 min ; il ne s'agit pas de compter des lignes mais
           de sommer des comptes déjà partiels).

    Args:
        df_logs: DataFrame avec au moins les colonnes 'produit', 'date'
            (timestamp complet) et 'nombre_transactions'.

    Returns:
        DataFrame agrégé (produit, date, slot, nb_transactions), trié par
        (produit, date, slot), sans doublons sur (produit, date, slot).
        Ne contient que les créneaux ayant eu au moins une transaction —
        appliquer `completer_slots_manquants` (src.data.load_data) pour
        ajouter les créneaux à zéro (indispensable la nuit).
    """
    colonnes_requises = {"produit", "date", "nombre_transactions"}
    if not colonnes_requises.issubset(df_logs.columns):
        raise ValueError(f"Colonnes manquantes pour agreger_logs_bruts : {colonnes_requises - set(df_logs.columns)}")

    df_logs = df_logs.copy()
    df_logs["date"] = pd.to_datetime(df_logs["date"])

    # Dédoublonnage AVANT toute agrégation (voir docstring).
    df_logs = df_logs.drop_duplicates(subset=["produit", "date", "nombre_transactions"])

    date_jour = df_logs["date"].dt.normalize()
    heure = df_logs["date"].dt.hour
    minute = df_logs["date"].dt.minute
    df_logs["date_jour"] = date_jour
    df_logs["slot"] = ((heure * 60 + minute) // DUREE_SLOT_MINUTES).astype("int64") + 1

    agrege = (
        df_logs.groupby(["produit", "date_jour", "slot"], observed=True)["nombre_transactions"]
        .sum()
        .reset_index()
        .rename(columns={"date_jour": "date", "nombre_transactions": "nb_transactions"})
    )
    agrege["produit"] = agrege["produit"].astype("category")
    agrege["nb_transactions"] = agrege["nb_transactions"].astype("int64")

    return agrege.sort_values(["produit", "date", "slot"]).reset_index(drop=True)


def _parse_arguments() -> argparse.Namespace:
    analyseur = argparse.ArgumentParser(description=__doc__)
    analyseur.add_argument(
        "--entree", type=Path, default=CHEMIN_LOGS_PAR_DEFAUT, help="CSV de logs bruts (produit, date, nombre_transactions)."
    )
    analyseur.add_argument("--sortie", type=Path, default=CHEMIN_SORTIE_PAR_DEFAUT)
    return analyseur.parse_args()


if __name__ == "__main__":
    arguments = _parse_arguments()
    if not arguments.entree.exists():
        raise FileNotFoundError(f"Logs bruts introuvables : {arguments.entree}.")

    df_brut = pd.read_csv(arguments.entree)
    df_agrege = agreger_logs_bruts(df_brut)

    arguments.sortie.parent.mkdir(parents=True, exist_ok=True)
    df_agrege.to_csv(arguments.sortie, index=False)
    print(f"{len(df_agrege)} lignes agrégées écrites dans {arguments.sortie}")
