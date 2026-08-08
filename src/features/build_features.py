"""Construction du jeu de variables, par maille (etape 5).

Point d'entree unique du feature engineering. **Idempotent** et entierement
pilote par ``config/config.yaml`` : le jeu de donnees doit etre reconstructible
a partir du seul panel et de la configuration, sans intervention manuelle
(point 12.5 du plan de travail).

Usage
-----
    python -m src.features.build_features --maille 15min
    python -m src.features.build_features --toutes

ORDRE IMPERATIF : masquage AVANT decalages (5.6)
------------------------------------------------
Le masque des periodes suspectes est applique **avant** le calcul des decalages
et des fenetres glissantes. Un incident masque apres coup aurait deja propage de
**faux zeros** dans toutes les variables derivees ; masque avant, il propage des
valeurs inconnues, ce qui est correct. Un incident de deux heures contamine
plusieurs jours de variables si l'ordre est inverse.

C'est la transposition exacte du contrat zero/NaN de l'etape 3, ou la grille est
completee a zero AVANT le masque.

DEUX NATURES DE VALEUR MANQUANTE — a ne jamais confondre (5.8d)
---------------------------------------------------------------
+---------------------+------------------------------------+---------------------------+
| Nature              | Origine                            | Traitement                |
+=====================+====================================+===========================+
| ``NA`` de **cible** | Masque d'anomalie                  | La ligne SORT de          |
|                     |                                    | l'entrainement            |
+---------------------+------------------------------------+---------------------------+
| ``NA`` de           | Montee en charge, variable         | LightGBM le gere          |
| **variable**        | calendaire a fenetre restreinte    | nativement ; la ligne     |
|                     |                                    | RESTE si la cible est     |
|                     |                                    | connue                    |
+---------------------+------------------------------------+---------------------------+
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.calendar.calendrier_maroc import charger_referentiel_calendaire
from src.config_loader import MAILLES, fixer_graines, load_config
from src.data.aggregation import appliquer_masque_anomalies
from src.data.reaggregation import charger_ou_reagreger, horodatage
from src.features import calendar_features, lag_rolling_features, temporal_features

logger = logging.getLogger(__name__)

# Fenetres « meme creneau sur N jours », en JOURS (5.3).
FENETRES_MEME_CRENEAU = [7, 28]


def _controle_bloquant(config: dict) -> None:
    """Refuse de demarrer si une cle requise est absente ou nulle (5.B.0).

    **Aucune valeur n'est inventee** : une valeur par defaut se propagerait dans
    tout l'aval sans jamais lever d'erreur — le modele s'entrainerait,
    produirait des metriques plausibles, et rien ne signalerait la faute.
    """
    requises = {
        "features.lags_slots": config["features"]["lags_slots"],
        "features.rolling_windows": config["features"]["rolling_windows"],
        "modelisation.split_train_test_date": config["modelisation"]["split_train_test_date"],
        "maille_prevision.defaut": config["maille_prevision"]["defaut"],
    }
    nulles = [cle for cle, valeur in requises.items() if valeur in (None, "", [], {})]
    if nulles:
        raise ValueError(
            f"Cles de configuration absentes ou nulles : {nulles}. "
            "La construction des variables est interrompue : une valeur inventee "
            "se propagerait silencieusement dans tout l'aval."
        )


def _appliquer_masque(df: pd.DataFrame, config: dict, maille: str) -> tuple[pd.DataFrame, dict]:
    """Applique le masque des periodes suspectes AVANT tout decalage.

    A la maille 15 min le masque porte sur les creneaux declares ; aux mailles
    plus grossieres, la propagation des inconnus a deja ete faite par la
    re-agregation, qui met a ``NA`` toute periode contenant un creneau inconnu.
    """
    if maille != "15min":
        # La re-agregation a deja propage les NA depuis le panel 15 minutes.
        return df, {"deja_propage": True,
                    "cibles_inconnues": int(df["nb_transactions"].isna().sum())}

    avant = int(df["nb_transactions"].isna().sum())
    masque = appliquer_masque_anomalies(df, config["anomalies"]["periodes_suspectes"])
    apres = int(masque["nb_transactions"].isna().sum())
    return masque, {"deja_propage": False, "cibles_masquees": apres - avant,
                    "cibles_inconnues": apres}


def _bornes_cycle_de_vie(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Premiere et derniere activite de chaque produit.

    Les periodes anterieures a la naissance et posterieures a l'extinction ne
    valent pas zero : le produit n'existait pas, ou n'existe plus. Les conserver
    enseignerait une absence de demande fictive — meme raisonnement que le
    contrat zero/NaN (note de cadrage 4.5).

    **EXCEPTION : les produits a regime tarifaire ne sont PAS tronques.** Leur
    effondrement n'est ni une naissance ni une extinction mais un retour des
    frais : le produit reste en service, a bas niveau. Trois d'entre eux
    emettent encore au 2026-07-23. Le cas de ``Paiement Telecom`` n'est pas
    tranche — aucune troncature ne lui est appliquee non plus, en attendant.
    """
    tarifes = set(calendar_features.charger_tarification()["produit"])
    actifs = df[df["nb_transactions"].fillna(0) > 0]
    bornes = actifs.groupby("produit", observed=True)["date"].agg(["min", "max"])
    bornes.columns = ["premiere_activite", "derniere_activite"]
    bornes = bornes.reset_index()
    bornes["produit"] = bornes["produit"].astype(str)
    bornes["exempte_troncature"] = bornes["produit"].isin(tarifes)
    # Un produit exempte garde toute la periode : bornes ouvertes.
    bornes.loc[bornes["exempte_troncature"], "premiere_activite"] = df["date"].min()
    bornes.loc[bornes["exempte_troncature"], "derniere_activite"] = df["date"].max()
    return bornes


def _tronquer_cycle_de_vie(
    df: pd.DataFrame, config: dict
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Retire les lignes hors du cycle de vie de chaque produit (5.8a)."""
    bornes = _bornes_cycle_de_vie(df, config)
    noms = df["produit"].astype(str)
    debut = noms.map(bornes.set_index("produit")["premiere_activite"])
    fin = noms.map(bornes.set_index("produit")["derniere_activite"])
    garde = (df["date"] >= debut) & (df["date"] <= fin)

    perdues = (
        df.loc[~garde]
        .groupby("produit", observed=True)
        .size()
        .rename("lignes_hors_cycle_de_vie")
        .reset_index()
    )
    perdues["produit"] = perdues["produit"].astype(str)
    logger.info(
        "Cycle de vie : %d lignes retirees (%.2f %%), %d produits exemptes de troncature",
        int((~garde).sum()),
        100 * float((~garde).mean()),
        int(bornes["exempte_troncature"].sum()),
    )
    return df[garde].copy(), perdues


def _retirer_montee_en_charge(
    df: pd.DataFrame, colonnes_lags: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Retire les lignes dont les decalages sont indefinis (5.8b).

    **Ces lignes se suppriment, elles ne se comblent JAMAIS par zero** : un
    remplissage enseignerait que la periode a demarre a zero, ce qui est faux —
    la valeur est simplement inconnue faute d'historique anterieur.

    Le critere porte sur le decalage le plus long, qui est le plus contraignant.
    """
    if not colonnes_lags:
        return df, pd.DataFrame(columns=["produit", "lignes_montee_en_charge"])

    plus_long = max(colonnes_lags, key=lambda c: int(c.split("_")[1]))
    garde = df[plus_long].notna()
    perdues = (
        df.loc[~garde]
        .groupby("produit", observed=True)
        .size()
        .rename("lignes_montee_en_charge")
        .reset_index()
    )
    perdues["produit"] = perdues["produit"].astype(str)
    logger.info(
        "Montee en charge : %d lignes retirees (%.2f %%), critere = %s",
        int((~garde).sum()),
        100 * float((~garde).mean()),
        plus_long,
    )
    return df[garde].copy(), perdues


def _decouper(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Decoupage strictement temporel + colonne ``actif_en_test`` (5.8c)."""
    split = pd.Timestamp(config["modelisation"]["split_train_test_date"])
    resultat = df.copy()
    resultat["echantillon"] = np.where(resultat["date"] < split, "train", "test")

    # Un produit sans activite en test est predit parfaitement par n'importe
    # quel modele (predire zero suffit) et gonflerait les metriques globales.
    # Il n'est ni exclu silencieusement, ni melange au chiffre de tete : il est
    # marque, et sera rapporte separement a l'etape 6.
    en_test = resultat[resultat["echantillon"] == "test"]
    volumes = en_test.groupby("produit", observed=True)["nb_transactions"].sum()
    actifs = set(volumes[volumes.fillna(0) > 0].index.astype(str))
    resultat["actif_en_test"] = resultat["produit"].astype(str).isin(actifs)

    inactifs = sorted(set(resultat["produit"].astype(str).unique()) - actifs)
    logger.info(
        "Decoupage a %s : %d train / %d test | %d produit(s) inactif(s) en test : %s",
        split.date(),
        int((resultat["echantillon"] == "train").sum()),
        int((resultat["echantillon"] == "test").sum()),
        len(inactifs),
        inactifs,
    )
    return resultat


def _reduire_memoire(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Reduit l'empreinte memoire sans toucher au contrat de donnees (5.8e)."""
    avant = df.memory_usage(deep=True).sum()
    resultat = df.copy()

    for colonne in resultat.select_dtypes(include=["float64"]).columns:
        resultat[colonne] = resultat[colonne].astype("float32")
    for colonne in ("produit", "regime_tarifaire", "regime", "maille_prevision",
                    "echantillon"):
        if colonne in resultat.columns:
            resultat[colonne] = resultat[colonne].astype("category")
    # La cible reste en Int32 : c'est le contrat de donnees.
    resultat["nb_transactions"] = resultat["nb_transactions"].astype("Int32")

    apres = resultat.memory_usage(deep=True).sum()
    rapport = {
        "avant_mo": round(avant / 1e6, 1),
        "apres_mo": round(apres / 1e6, 1),
        "gain_pct": round(100 * (1 - apres / avant), 1),
    }
    logger.info("Memoire : %.1f Mo -> %.1f Mo (-%.1f %%)",
                rapport["avant_mo"], rapport["apres_mo"], rapport["gain_pct"])
    return resultat, rapport


def construire(config: dict, maille: str) -> tuple[pd.DataFrame, dict]:
    """Chaine complete de construction des variables pour une maille.

    Returns
    -------
    tuple[pandas.DataFrame, dict]
        Le jeu de variables et le rapport de construction.
    """
    _controle_bloquant(config)
    decalages = config["features"]["lags_slots"][maille]
    fenetres = config["features"]["rolling_windows"][maille]

    rapport: dict = {"maille": maille, "decalages": decalages, "fenetres": fenetres}

    # 1. Panel a la maille demandee.
    df = charger_ou_reagreger(config, maille)
    rapport["lignes_panel"] = len(df)

    # 2. Masque des periodes suspectes — AVANT tout decalage (5.6).
    df, rapport["masque"] = _appliquer_masque(df, config, maille)

    # 3. Cycle de vie (5.8a), avant les decalages pour ne pas calculer des
    #    variables sur des periodes ou le produit n'existait pas.
    df, perdues_cycle = _tronquer_cycle_de_vie(df, config)
    rapport["lignes_apres_cycle_de_vie"] = len(df)

    # 4. Tri et horodatage, prealables indispensables aux decalages.
    df["_horodatage"] = horodatage(df, maille, config)
    df["produit"] = df["produit"].astype(str)
    df = df.sort_values(["produit", "_horodatage"], kind="mergesort").reset_index(drop=True)

    # 5. Variables temporelles et calendaires.
    df = temporal_features.ajouter_variables_temporelles(df, maille, config)
    df = calendar_features.ajouter_variables_calendaires(
        df, charger_referentiel_calendaire(config)
    )

    # 6. Decalages et fenetres glissantes.
    df = lag_rolling_features.ajouter_decalages(df, decalages)
    df = lag_rolling_features.ajouter_fenetres_glissantes(df, fenetres)
    df = lag_rolling_features.ajouter_fenetres_meme_creneau(
        df, FENETRES_MEME_CRENEAU, maille
    )

    # 7. Montee en charge (5.8b).
    colonnes_lags = [f"lag_{d}" for d in decalages]
    df, perdues_montee = _retirer_montee_en_charge(df, colonnes_lags)
    rapport["lignes_apres_montee_en_charge"] = len(df)

    # 8. Decoupage et reduction memoire.
    df = _decouper(df, config)
    df["produit"] = df["produit"].astype("category")
    df, rapport["memoire"] = _reduire_memoire(df)

    rapport["lignes_finales"] = len(df)
    rapport["colonnes"] = len(df.columns)
    rapport["lignes_perdues"] = (
        perdues_cycle.merge(perdues_montee, on="produit", how="outer").fillna(0)
    )
    rapport["produits_inactifs_en_test"] = sorted(
        set(df.loc[~df["actif_en_test"], "produit"].astype(str).unique())
    )
    return df, rapport


def sauvegarder(
    df: pd.DataFrame, maille: str, config: dict, exporter_csv: bool | None = None
) -> dict[str, Path]:
    """Ecrit le jeu de variables en Parquet, et en CSV si la config le demande.

    **Le Parquet reste le format de reference.** Il preserve les types, notamment
    l'``Int32`` nullable de la cible : relu depuis un CSV, ``nb_transactions``
    revient en ``float64`` des qu'une valeur manque, et la distinction entre
    ``0`` (absence reelle) et ``pd.NA`` (valeur inconnue) — le contrat de donnees
    de tout le projet — se perd. Le CSV est une commodite de lecture, pas une
    source.

    Les flottants sont arrondis a ``chemins.features_csv_decimales`` : un
    ``float32`` s'ecrit sinon sur quinze chiffres significatifs, et le fichier de
    la maille 15 minutes depasse le gigaoctet pour aucune precision utile.
    """
    chemins = config["chemins"]
    chemin_parquet = Path(chemins["features"][maille])
    chemin_parquet.parent.mkdir(parents=True, exist_ok=True)

    sortie = df.drop(columns=["_horodatage"], errors="ignore")
    sortie.to_parquet(chemin_parquet, index=False)
    produits = {"parquet": chemin_parquet}
    logger.info(
        "Parquet sauvegarde : %s (%d lignes, %.1f Mo)",
        chemin_parquet, len(sortie), chemin_parquet.stat().st_size / 1e6,
    )

    voulu = chemins.get("features_csv", False) if exporter_csv is None else exporter_csv
    if voulu:
        chemin_csv = chemin_parquet.with_suffix(".csv")
        decimales = chemins.get("features_csv_decimales", 4)
        sortie.to_csv(chemin_csv, index=False, float_format=f"%.{decimales}f")
        produits["csv"] = chemin_csv
        logger.info(
            "CSV sauvegarde : %s (%.1f Mo, soit %.1f fois le Parquet)",
            chemin_csv,
            chemin_csv.stat().st_size / 1e6,
            chemin_csv.stat().st_size / max(chemin_parquet.stat().st_size, 1),
        )
    return produits


def main(
    chemin_config: str = "config/config.yaml",
    mailles: list[str] | None = None,
    exporter_csv: bool | None = None,
) -> None:
    """Point d'entree CLI, idempotent."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
    )
    config = load_config(chemin_config)
    fixer_graines(config)

    for maille in mailles or list(MAILLES):
        logger.info("=== Maille %s ===", maille)
        df, rapport = construire(config, maille)
        sauvegarder(df, maille, config, exporter_csv=exporter_csv)
        logger.info(
            "Maille %s terminee : %d lignes, %d colonnes, %.1f Mo en memoire",
            maille, rapport["lignes_finales"], rapport["colonnes"],
            rapport["memoire"]["apres_mo"],
        )


if __name__ == "__main__":
    parseur = argparse.ArgumentParser(description=__doc__)
    parseur.add_argument("--config", default="config/config.yaml")
    parseur.add_argument("--maille", choices=list(MAILLES), action="append")
    parseur.add_argument("--toutes", action="store_true")
    parseur.add_argument(
        "--csv", dest="csv", action="store_true", default=None,
        help="force la copie CSV, quelle que soit la configuration",
    )
    parseur.add_argument(
        "--sans-csv", dest="csv", action="store_false",
        help="supprime la copie CSV (le fichier 15 min pese plusieurs centaines de Mo)",
    )
    args = parseur.parse_args()
    main(args.config, None if args.toutes else args.maille, exporter_csv=args.csv)
