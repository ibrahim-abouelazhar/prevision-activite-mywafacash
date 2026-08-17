"""Analyse d'erreurs du LightGBM Poisson 15 min (phase 100 % diagnostique).

    python -m src.models.analyse_erreurs_lgbm

CE QUE FAIT CE MODULE, ET CE QU'IL NE FAIT PAS
----------------------------------------------
Il **lit** les previsions ligne a ligne exportees par
:mod:`export_predictions_lgbm` et les decoupe selon tous les axes utiles :
produit, fenetre, creneau, jour de la semaine, niveau d'activite, pics, sens de
l'erreur. Il ne reentraine rien, ne modifie ni la configuration ni les
variables, et n'ouvre jamais le test.

LE PERIMETRE D'EVALUATION
-------------------------
Seules les lignes ``evaluee`` sont analysees — meme regle que
``metrics._aligner`` : cible connue et prevision definie. Les analyses
transversales (creneau, jour, niveau) portent sur **toutes** les lignes
evaluees, pondereees par ligne : c'est la lecture « ou tombent les
transactions mal prevues », qui est la question posee. Le MAE de reference
publie (2,4027) est lui une moyenne par produit et par fenetre, non ponderee ;
les deux coexistent et :func:`metriques_globales` publie les deux pour qu'aucune
comparaison implicite ne soit faite entre elles.

LES SEUILS DE NIVEAU D'ACTIVITE
-------------------------------
Ils viennent des quantiles du reel non nul sur le developpement, pas de valeurs
choisies a la main (:func:`classer_niveaux`). Le zero est une classe a part :
c'est la moitie de la grille, et le confondre avec « faible » masquerait le
comportement du modele sur les creneaux fermes.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.config_loader import load_config
from src.models.export_predictions_lgbm import (
    CHEMIN_IMPORTANCES,
    CHEMIN_PREDICTIONS,
    lignes_evaluees,
)

logger = logging.getLogger(__name__)

CHEMIN_RAPPORT = Path("reports/analyse_erreurs_lightgbm_15min.md")
DOSSIER_SORTIE = Path("data/processed")
DOSSIER_FIGURES = Path("reports/figures/analyse_erreurs_lgbm")

CHEMIN_DETAIL = DOSSIER_SORTIE / "analyse_erreurs_lightgbm_15min.csv"
CHEMIN_PAR_PRODUIT = DOSSIER_SORTIE / "erreurs_par_produit.csv"
CHEMIN_PAR_CRENEAU = DOSSIER_SORTIE / "erreurs_par_creneau.csv"
CHEMIN_PAR_FENETRE = DOSSIER_SORTIE / "erreurs_par_fenetre.csv"
CHEMIN_TOP_ERREURS = DOSSIER_SORTIE / "top_erreurs.csv"

JOURS = ("lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche")

# Une « grosse erreur » est definie une fois pour toutes, par le quantile 99 de
# l'erreur absolue sur les lignes evaluees. Un seuil absolu (ex. 10) ne voudrait
# pas dire la meme chose pour un produit a 300 transactions/creneau et un
# produit a 2.
QUANTILE_GROSSE_ERREUR = 0.99

# Un « pic » est un reel qui depasse nettement le niveau habituel du produit a
# ce creneau. Le multiplicateur s'applique a la moyenne du produit ; le plancher
# evite de qualifier de pic un passage de 0 a 2 transactions.
FACTEUR_PIC = 3.0
PLANCHER_PIC = 5.0

LAGS_DIAGNOSTIC = ("lag_1", "lag_96", "lag_672", "moy_4", "moy_24", "moy_96", "moy_672")


# --- Chargement -----------------------------------------------------------------


def charger(config: dict, chemin: Path = CHEMIN_PREDICTIONS) -> pd.DataFrame:
    """Charge les previsions et repete le garde-fou du test scelle."""
    if not chemin.exists():
        raise FileNotFoundError(
            f"{chemin} est absent. Lancer d'abord "
            "`python -m src.models.export_predictions_lgbm`."
        )
    tableau = pd.read_parquet(chemin)

    debut_test = pd.Timestamp(config["decoupage"]["date_debut_test"])
    dates = pd.to_datetime(tableau["date"])
    if dates.max() >= debut_test:
        raise ValueError(
            f"Previsions contaminees : max(date) = {dates.max().date()} "
            f">= {debut_test.date()}. Analyse interrompue."
        )
    logger.info(
        "Garde-fou : max(date) = %s < %s. %d lignes, %d evaluees.",
        dates.max().date(), debut_test.date(),
        len(tableau), int(tableau["evaluee"].sum()),
    )
    return tableau


def preparer(tableau: pd.DataFrame) -> pd.DataFrame:
    """Restreint au perimetre evalue et ajoute les axes d'analyse."""
    df = lignes_evaluees(tableau).copy()
    df = df[df["a_sa_maille"]]

    df["date"] = pd.to_datetime(df["date"])
    df["reel"] = df["reel"].astype("float64")
    df["prevu"] = df["prevu"].astype("float64")
    df["erreur"] = df["erreur"].astype("float64")
    df["erreur_absolue"] = df["erreur_absolue"].astype("float64")

    df["jour_nom"] = pd.Categorical(
        [JOURS[int(j)] for j in df["jour_semaine"]], categories=JOURS, ordered=True,
    )
    # Le creneau est un index de quart d'heure ; on en fait une etiquette lisible.
    minutes = (df["creneau"].astype(int) * 15) % (24 * 60)
    df["heure_du_jour"] = minutes // 60
    df["creneau_libelle"] = [
        f"{h:02d}:{m:02d}" for h, m in zip(minutes // 60, minutes % 60)
    ]
    df["sens"] = np.where(
        df["erreur"] > 0, "sur-prevision",
        np.where(df["erreur"] < 0, "sous-prevision", "exact"),
    )
    return df


# --- Analyses -------------------------------------------------------------------


def metriques_globales(df: pd.DataFrame, tableau_brut: pd.DataFrame) -> dict:
    """Vue d'ensemble : biais, MAE, RMSE, quantiles, distribution."""
    err = df["erreur"]
    abso = df["erreur_absolue"]
    quantiles = [0.5, 0.75, 0.9, 0.95, 0.99, 0.999]
    return {
        "n_lignes_exportees": int(len(tableau_brut)),
        "n_lignes_analysees": int(len(df)),
        "n_cible_masquee": int(tableau_brut["cible_masquee"].sum()),
        "n_prevision_indefinie": int(tableau_brut["prevision_indefinie"].sum()),
        "mae_par_ligne": float(abso.mean()),
        "rmse_par_ligne": float(np.sqrt((err ** 2).mean())),
        "biais_par_ligne": float(err.mean()),
        "mediane_erreur_absolue": float(abso.median()),
        "quantiles_erreur_absolue": {str(q): float(abso.quantile(q)) for q in quantiles},
        "part_sous_prevision_pct": float(100 * (err < 0).mean()),
        "part_sur_prevision_pct": float(100 * (err > 0).mean()),
        "part_exacte_pct": float(100 * (err == 0).mean()),
        "volume_reel_total": float(df["reel"].sum()),
        "volume_prevu_total": float(df["prevu"].sum()),
        "erreur_absolue_max": float(abso.max()),
    }


def _agreger(df: pd.DataFrame, cles: list[str], seuil_grosse: float) -> pd.DataFrame:
    """Bloc de metriques standard pour n'importe quel axe d'analyse."""
    groupes = df.groupby(cles, observed=True)
    table = groupes.agg(
        n=("erreur", "size"),
        volume_reel=("reel", "sum"),
        volume_moyen=("reel", "mean"),
        volume_prevu=("prevu", "sum"),
        mae=("erreur_absolue", "mean"),
        biais=("erreur", "mean"),
        mediane_err_abs=("erreur_absolue", "median"),
        q90_err_abs=("erreur_absolue", lambda s: s.quantile(0.90)),
        q95_err_abs=("erreur_absolue", lambda s: s.quantile(0.95)),
        max_err_abs=("erreur_absolue", "max"),
    )
    table["rmse"] = groupes["erreur"].apply(lambda s: float(np.sqrt((s ** 2).mean())))
    table["n_grosses_erreurs"] = groupes["erreur_absolue"].apply(
        lambda s: int((s >= seuil_grosse).sum())
    )
    # Somme des erreurs absolues : c'est elle, et non le MAE, qui dit la
    # contribution reelle d'un groupe au total. Un petit groupe tres mauvais ne
    # pese pas forcement.
    table["somme_err_abs"] = groupes["erreur_absolue"].sum()
    table["part_du_total_pct"] = 100 * table["somme_err_abs"] / df["erreur_absolue"].sum()
    table["erreur_relative_pct"] = np.where(
        table["volume_reel"] > 0,
        100 * table["somme_err_abs"] / table["volume_reel"],
        np.nan,
    )
    return table.reset_index().sort_values("somme_err_abs", ascending=False)


def par_produit(df: pd.DataFrame, seuil: float) -> pd.DataFrame:
    return _agreger(df, ["produit"], seuil)


def par_fenetre(df: pd.DataFrame, seuil: float) -> pd.DataFrame:
    return _agreger(df, ["fenetre"], seuil).sort_values("fenetre")


def par_creneau(df: pd.DataFrame, seuil: float) -> pd.DataFrame:
    return _agreger(df, ["creneau", "creneau_libelle"], seuil).sort_values("creneau")


def par_heure(df: pd.DataFrame, seuil: float) -> pd.DataFrame:
    return _agreger(df, ["heure_du_jour"], seuil).sort_values("heure_du_jour")


def par_jour(df: pd.DataFrame, seuil: float) -> pd.DataFrame:
    return _agreger(df, ["jour_nom"], seuil)


def classer_niveaux(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Classe chaque ligne par niveau d'activite reelle.

    Les bornes viennent des quantiles du reel **strictement positif** : sur une
    grille ou la majorite des creneaux sont a zero, des quantiles calcules sur
    tout le jeu ecraseraient toutes les classes sur 0 et 1.
    """
    positifs = df.loc[df["reel"] > 0, "reel"]
    bornes = {q: float(positifs.quantile(q)) for q in (0.25, 0.50, 0.75, 0.95)}

    conditions = [
        df["reel"] == 0,
        df["reel"] <= bornes[0.25],
        df["reel"] <= bornes[0.50],
        df["reel"] <= bornes[0.75],
        df["reel"] <= bornes[0.95],
    ]
    etiquettes = ["zero", "tres faible", "faible", "moyen", "eleve"]
    df = df.copy()
    df["niveau"] = np.select(conditions, etiquettes, default="tres eleve")
    df["niveau"] = pd.Categorical(
        df["niveau"], categories=etiquettes + ["tres eleve"], ordered=True,
    )
    return df, bornes


def par_niveau(df: pd.DataFrame, seuil: float) -> pd.DataFrame:
    return _agreger(df, ["niveau"], seuil).sort_values("niveau")


def top_erreurs(df: pd.DataFrame, n: int = 50) -> pd.DataFrame:
    """Les n plus grosses erreurs absolues, avec leur contexte temporel."""
    colonnes = [
        "date", "produit", "creneau_libelle", "jour_nom", "heure_du_jour", "fenetre",
        "reel", "prevu", "erreur", "erreur_absolue", "sens",
        "est_ferie", "est_ramadan",
    ]
    colonnes += [c for c in LAGS_DIAGNOSTIC if c in df.columns]
    presentes = [c for c in colonnes if c in df.columns]
    return df.nlargest(n, "erreur_absolue")[presentes].reset_index(drop=True)


def analyse_sens(df: pd.DataFrame) -> pd.DataFrame:
    """Sous-prevision contre sur-prevision : frequence et amplitude."""
    lignes = []
    for sens in ("sous-prevision", "sur-prevision"):
        bloc = df[df["sens"] == sens]
        if bloc.empty:
            continue
        lignes.append({
            "sens": sens,
            "n": int(len(bloc)),
            "part_pct": float(100 * len(bloc) / len(df)),
            "amplitude_moyenne": float(bloc["erreur_absolue"].mean()),
            "amplitude_mediane": float(bloc["erreur_absolue"].median()),
            "amplitude_max": float(bloc["erreur_absolue"].max()),
            "somme_err_abs": float(bloc["erreur_absolue"].sum()),
            "part_du_total_pct": float(
                100 * bloc["erreur_absolue"].sum() / df["erreur_absolue"].sum()
            ),
            "volume_reel_moyen": float(bloc["reel"].mean()),
            "produit_dominant": str(
                bloc.groupby("produit", observed=True)["erreur_absolue"].sum().idxmax()
            ),
            "heure_dominante": int(
                bloc.groupby("heure_du_jour")["erreur_absolue"].sum().idxmax()
            ),
        })
    return pd.DataFrame(lignes)


def analyse_pics(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Le modele anticipe-t-il les pics d'activite ?

    Un pic est defini **par produit** : un reel qui depasse ``FACTEUR_PIC`` fois
    la moyenne du produit, avec un plancher absolu. La comparaison porte sur ce
    que valaient les retards au moment de la prevision — si le modele rate les
    pics, la question suivante est de savoir si l'information etait disponible.
    """
    moyennes = df.groupby("produit", observed=True)["reel"].transform("mean")
    seuil = np.maximum(FACTEUR_PIC * moyennes, PLANCHER_PIC)
    df = df.copy()
    df["est_pic"] = df["reel"] >= seuil

    pics = df[df["est_pic"]]
    hors = df[~df["est_pic"]]

    comparaison = pd.DataFrame([
        {
            "population": "pics",
            "n": int(len(pics)),
            "part_pct": float(100 * len(pics) / len(df)),
            "reel_moyen": float(pics["reel"].mean()) if len(pics) else np.nan,
            "prevu_moyen": float(pics["prevu"].mean()) if len(pics) else np.nan,
            "mae": float(pics["erreur_absolue"].mean()) if len(pics) else np.nan,
            "biais": float(pics["erreur"].mean()) if len(pics) else np.nan,
            "part_du_total_err_pct": float(
                100 * pics["erreur_absolue"].sum() / df["erreur_absolue"].sum()
            ) if len(pics) else 0.0,
        },
        {
            "population": "hors pics",
            "n": int(len(hors)),
            "part_pct": float(100 * len(hors) / len(df)),
            "reel_moyen": float(hors["reel"].mean()),
            "prevu_moyen": float(hors["prevu"].mean()),
            "mae": float(hors["erreur_absolue"].mean()),
            "biais": float(hors["erreur"].mean()),
            "part_du_total_err_pct": float(
                100 * hors["erreur_absolue"].sum() / df["erreur_absolue"].sum()
            ),
        },
    ])

    # Sur les pics : le reel etait-il annonce par les retards ?
    colonnes = [c for c in LAGS_DIAGNOSTIC if c in df.columns]
    if len(pics) and colonnes:
        contexte = pd.DataFrame([{
            "variable": c,
            "valeur_moyenne_sur_pics": float(pics[c].astype("float64").mean()),
            "valeur_moyenne_hors_pics": float(hors[c].astype("float64").mean()),
            "reel_moyen_sur_pics": float(pics["reel"].mean()),
            "prevu_moyen_sur_pics": float(pics["prevu"].mean()),
            "correlation_avec_reel_sur_pics": float(
                pics[c].astype("float64").corr(pics["reel"])
            ),
        } for c in colonnes])
    else:
        contexte = pd.DataFrame()
    return comparaison, contexte


def erreur_selon_variables(df: pd.DataFrame) -> pd.DataFrame:
    """Relation entre l'erreur absolue et les retards / moyennes mobiles.

    Purement descriptif : on regarde ou l'erreur se concentre, on ne fabrique
    aucune variable. La correlation de Spearman est preferee a Pearson parce que
    les distributions sont tres asymetriques.
    """
    lignes = []
    for variable in LAGS_DIAGNOSTIC:
        if variable not in df.columns:
            continue
        valeurs = df[variable].astype("float64")
        valides = valeurs.notna()
        if valides.sum() < 100:
            continue
        # Deciles de la variable, et erreur moyenne dans chaque decile.
        try:
            deciles = pd.qcut(valeurs[valides], 10, duplicates="drop")
        except ValueError:
            continue
        profil = df.loc[valides].groupby(deciles, observed=True)["erreur_absolue"].mean()
        lignes.append({
            "variable": variable,
            "spearman_avec_err_abs": float(
                valeurs[valides].corr(df.loc[valides, "erreur_absolue"], method="spearman")
            ),
            "err_abs_decile_bas": float(profil.iloc[0]),
            "err_abs_decile_haut": float(profil.iloc[-1]),
            "rapport_haut_sur_bas": float(profil.iloc[-1] / profil.iloc[0])
            if profil.iloc[0] > 0 else np.nan,
        })
    return pd.DataFrame(lignes)


def importances(chemin: Path = CHEMIN_IMPORTANCES, n: int = 20) -> pd.DataFrame:
    """Importances moyennes sur les 11 fenetres, en gain et en split."""
    if not chemin.exists():
        logger.warning("Importances absentes : %s", chemin)
        return pd.DataFrame()
    brut = pd.read_csv(chemin)
    table = brut.pivot_table(
        index="variable", columns="genre", values="importance", aggfunc="mean",
    ).reset_index()
    if "gain" in table.columns:
        table["gain_pct"] = 100 * table["gain"] / table["gain"].sum()
        table = table.sort_values("gain", ascending=False)
    return table.head(n).reset_index(drop=True)


def produit_x_creneau(df: pd.DataFrame, seuil: float) -> pd.DataFrame:
    """Croisement produit x heure : ou se concentre vraiment l'erreur."""
    return _agreger(df, ["produit", "heure_du_jour"], seuil)


def comparer_moities(df: pd.DataFrame) -> pd.DataFrame:
    """Premiere moitie du backtesting contre seconde : y a-t-il derive ?"""
    fenetres = sorted(df["fenetre"].unique())
    milieu = len(fenetres) // 2
    lignes = []
    for libelle, groupe in (
        (f"fenetres {fenetres[0]}-{fenetres[milieu - 1]}", fenetres[:milieu]),
        (f"fenetres {fenetres[milieu]}-{fenetres[-1]}", fenetres[milieu:]),
    ):
        bloc = df[df["fenetre"].isin(groupe)]
        lignes.append({
            "moitie": libelle,
            "n": int(len(bloc)),
            "mae": float(bloc["erreur_absolue"].mean()),
            "rmse": float(np.sqrt((bloc["erreur"] ** 2).mean())),
            "biais": float(bloc["erreur"].mean()),
            "volume_moyen": float(bloc["reel"].mean()),
        })
    return pd.DataFrame(lignes)
