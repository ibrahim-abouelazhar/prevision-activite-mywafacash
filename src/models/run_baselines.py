"""Evaluation des cinq baselines sur les plis de validation (sous-etape 6a.5).

    python -m src.models.run_baselines --toutes

Produit ``reports/baselines_6a.md``, les exports CSV du detail, et un run MLflow
par couple (maille, baseline) etiquete par la maille — afin que les modeles des
etapes suivantes soient directement comparables dans une seule interface.

**Le jeu de test n'est jamais ouvert.** Tout se joue sur la periode de
developpement, decoupee en quatre plis a origine glissante.

POURQUOI LES BASELINES SE CALCULENT SUR TOUT LE DEVELOPPEMENT
--------------------------------------------------------------
Les previsions sont calculees une fois sur l'ensemble de la periode de
developpement, puis decoupees par pli. Ce n'est pas une fuite : chaque prevision
n'utilise que du passe strict, et une ligne de validation a legitimement besoin
de l'historique d'entrainement qui la precede. Seul le parametre du lissage
exponentiel depend du pli, puisqu'il s'AJUSTE — il est donc reajuste a chaque
fois, sur la seule fenetre d'entrainement du pli.
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.config_loader import MAILLES, fixer_graines, load_config, maille_du_produit
from src.evaluation import metrics
from src.models import baseline as bl
from src.models import data_preparation as prep

logger = logging.getLogger(__name__)

CHEMIN_RAPPORT = Path("reports/baselines_6a.md")
DOSSIER_EXPORTS = Path("data/processed")

# Colonnes de contexte embarquees dans le fichier de predictions.
#
# Elles existent deja dans les jeux de variables de l'etape 5 : les porter ici
# evite au notebook 06a toute jointure, donc toute logique metier en cellule.
# La denormalisation est assumee — le fichier n'est pas versionne, et une
# jointure de 5,3 millions de lignes recrite dans un notebook serait la porte
# ouverte a une erreur d'alignement silencieuse.
COLONNES_CONTEXTE = ("creneau", "jour_semaine", "est_ferie", "est_ramadan")


def _predictions_du_pli(
    validation: pd.DataFrame, colonnes: dict[str, str], maille: str, pli_numero: int
) -> pd.DataFrame:
    """Previsions d'un pli en format long, une ligne par (ligne x baseline).

    Les plis de validation etant disjoints, un couple
    ``(produit, date, creneau, baseline)`` n'apparait qu'une seule fois dans le
    fichier final : il n'y a pas de duplication par pli.
    """
    presentes = {nom: col for nom, col in colonnes.items() if col in validation.columns}
    contexte = [c for c in COLONNES_CONTEXTE if c in validation.columns]

    socle = validation[["produit", "date", *contexte, "nb_transactions"]].copy()
    socle = socle.rename(columns={"nb_transactions": "reel"})
    # La maille jour n'a pas de creneau : la notion n'y existe pas, la colonne
    # reste absente plutot que remplie d'une valeur de convention.
    morceaux = []
    for nom, colonne in presentes.items():
        bloc = socle.copy()
        bloc["baseline"] = nom
        bloc["prevu"] = validation[colonne].astype("float32").to_numpy()
        morceaux.append(bloc)

    resultat = pd.concat(morceaux, ignore_index=True)
    resultat["maille"] = maille
    resultat["pli"] = np.int8(pli_numero)
    for colonne in ("produit", "baseline", "maille"):
        resultat[colonne] = resultat[colonne].astype("category")
    return resultat


def evaluer_une_maille(
    config: dict, maille: str, garder_predictions: bool = True
) -> dict[str, pd.DataFrame]:
    """Evalue les cinq baselines sur les quatre plis, pour une maille."""
    depart = time.time()
    df = prep.charger_variables(config, maille)
    developpement = prep.decouper_developpement(config, df)
    plis = prep.generer_plis(config, developpement)

    # Les quatre baselines deterministes ne dependent pas du pli : une seule
    # passe suffit. Le lissage exponentiel, lui, s'ajuste et sera recalcule.
    avec_previsions = bl.calculer_baselines(developpement, config, maille)
    colonnes = bl.colonnes_de_prevision(config)

    detail: list[pd.DataFrame] = []
    alphas: list[pd.DataFrame] = []
    predictions: list[pd.DataFrame] = []

    for pli in plis:
        index_entrainement, index_validation = prep.indices_du_pli(avec_previsions, pli)
        entrainement = avec_previsions.loc[index_entrainement]
        validation = avec_previsions.loc[index_validation]

        # Alpha ajuste sur le SEUL entrainement du pli, puis applique a tout le
        # developpement pour que la validation herite de son historique.
        table_alphas = bl.ajuster_lissage_par_produit(entrainement, config)
        table_alphas.insert(0, "pli", pli.numero)
        alphas.append(table_alphas)

        # Seule cette colonne depend du pli : les quatre autres baselines sont
        # deterministes et ont deja ete calculees une fois pour toutes.
        avec_ses = bl.ajouter_lissage(
            avec_previsions,
            dict(zip(table_alphas["produit"], table_alphas["alpha"], strict=True)),
        )
        entrainement = avec_ses.loc[index_entrainement]
        validation = avec_ses.loc[index_validation]

        for nom, colonne in colonnes.items():
            if colonne not in validation.columns:
                logger.warning("Baseline %s absente a la maille %s", nom, maille)
                continue
            tableau = metrics.evaluer_par_produit(
                validation, entrainement, colonne, config, maille
            )
            tableau.insert(0, "baseline", nom)
            tableau.insert(0, "pli", pli.numero)
            tableau.insert(0, "maille", maille)
            detail.append(tableau)

        if garder_predictions:
            predictions.append(_predictions_du_pli(validation, colonnes, maille, pli.numero))

        logger.info(
            "Maille %s, pli %d (%s -> %s) : %d lignes de validation",
            maille, pli.numero, pli.debut_validation.date(), pli.fin_validation.date(),
            len(index_validation),
        )

    detail_complet = pd.concat(detail, ignore_index=True)
    detail_complet["maille_du_produit"] = [
        maille_du_produit(config, p) for p in detail_complet["produit"]
    ]
    detail_complet["a_sa_maille"] = detail_complet["maille_du_produit"] == maille

    logger.info("Maille %s evaluee en %.1f s", maille, time.time() - depart)
    return {
        "detail": detail_complet,
        "plis": prep.resume_des_plis(plis),
        "alphas": pd.concat(alphas, ignore_index=True),
        "ventilations": _ventilations(avec_previsions, plis, config, maille),
        "predictions": (
            pd.concat(predictions, ignore_index=True) if predictions else pd.DataFrame()
        ),
    }


def _ventilations(
    df: pd.DataFrame, plis: list, config: dict, maille: str
) -> pd.DataFrame:
    """Erreur de la baseline metier par creneau horaire et par jour de semaine.

    Ventilations obligatoires du niveau 3 du protocole : un bon score global peut
    masquer un echec sur le pic de milieu d'apres-midi, precisement ce que le
    metier observe.
    """
    reference = config["metriques"]["baseline_de_reference"]
    colonne = f"pred_{reference}"
    if colonne not in df.columns:
        return pd.DataFrame()

    # Toute la periode de validation, plis confondus.
    debut = min(p.debut_validation for p in plis)
    validation = df[df["date"] >= debut]

    morceaux = []
    for axe in ("creneau", "jour_semaine"):
        if axe not in validation.columns:
            continue
        table = metrics.ventiler(validation, colonne, axe)
        table = table.rename(columns={axe: "valeur"})
        table.insert(0, "axe", axe)
        morceaux.append(table)

    if not morceaux:
        return pd.DataFrame()
    resultat = pd.concat(morceaux, ignore_index=True)
    resultat.insert(0, "maille", maille)
    resultat.insert(1, "baseline", reference)
    return resultat


# --- Syntheses ----------------------------------------------------------------


def controler_couverture(
    detail: pd.DataFrame, reference: set[str], baselines: list[str]
) -> dict[str, pd.DataFrame]:
    """Couverture des resultats : produits, plis, baselines presentes.

    Sert le controle d'ouverture du notebook 06a. Une combinaison
    ``(produit, maille, baseline, pli)`` manquante ne se voit pas dans une
    moyenne : elle la biaise en silence. Elle est donc enumeree, pas comptee.

    Returns
    -------
    dict[str, pandas.DataFrame]
        ``resume`` par maille, ``manquantes`` les combinaisons absentes,
        ``hors_couverture`` les produits du referentiel evalues nulle part.
    """
    resume = (
        detail.groupby("maille", observed=True)
        .agg(
            produits=("produit", "nunique"),
            plis=("pli", "nunique"),
            baselines=("baseline", "nunique"),
            lignes=("produit", "size"),
        )
        .reset_index()
    )
    resume["baselines_attendues"] = len(baselines)

    attendu = pd.MultiIndex.from_product(
        [
            sorted(detail["maille"].unique()),
            sorted(detail["produit"].unique()),
            sorted(baselines),
            sorted(detail["pli"].unique()),
        ],
        names=["maille", "produit", "baseline", "pli"],
    )
    observe = pd.MultiIndex.from_frame(detail[["maille", "produit", "baseline", "pli"]])
    manquantes = attendu.difference(observe).to_frame(index=False)

    # Un produit peut manquer d'une maille sans anomalie : il n'y existe pas.
    # On ne signale donc que celles ou le produit est present par ailleurs.
    presents_par_maille = detail.groupby("maille", observed=True)["produit"].agg(set).to_dict()
    manquantes = manquantes[
        [
            produit in presents_par_maille.get(maille, set())
            for maille, produit in zip(manquantes["maille"], manquantes["produit"], strict=True)
        ]
    ]

    evalues = set(detail["produit"].astype(str))
    hors = pd.DataFrame({"produit": sorted(reference - evalues)})
    return {"resume": resume, "manquantes": manquantes, "hors_couverture": hors}


def stabilite(detail: pd.DataFrame) -> pd.DataFrame:
    """Moyenne et **ecart-type sur les plis**, par (produit, maille, baseline).

    L'ecart-type est l'information qu'un decoupage unique ne fournit jamais : un
    produit dont la performance varie fortement d'un pli a l'autre sera difficile
    a modeliser, et son chiffre moyen ne veut pas dire grand-chose.
    """
    cles = ["maille", "produit", "baseline"]
    agrege = detail.groupby(cles, observed=True).agg(
        mae_moyen=("mae", "mean"),
        mae_ecart_type=("mae", "std"),
        rmse_moyen=("rmse", "mean"),
        biais_moyen=("biais", "mean"),
        principale_moyenne=("valeur_principale", "mean"),
        principale_ecart_type=("valeur_principale", "std"),
        metrique=("metrique_principale", "first"),
        bascule=("bascule_fallback", "first"),
        part_masquee_pct=("part_masquee_pct", "mean"),
        volume_reel=("volume_reel", "sum"),
        plis_actifs=("actif_en_validation", "sum"),
        n_plis=("pli", "nunique"),
    ).reset_index()
    agrege["mae_coefficient_variation"] = (
        agrege["mae_ecart_type"] / agrege["mae_moyen"].replace(0, np.nan)
    )
    agrege["maille_du_produit"] = detail.groupby(cles, observed=True)["maille_du_produit"].first().to_numpy()
    return agrege


def barre_a_franchir(stab: pd.DataFrame) -> pd.DataFrame:
    """Pour chaque produit, la baseline la plus difficile a battre.

    C'est le livrable principal de la session : le MAE le plus BAS parmi les cinq
    references est la barre que le modele devra franchir.

    Le predicteur zero est conserve dans la comparaison : s'il gagne, ce n'est pas
    une bonne nouvelle mais un diagnostic — la serie ne porte aucun signal
    exploitable a cette maille.
    """
    lignes = []
    for (maille, produit), bloc in stab.groupby(["maille", "produit"], observed=True):
        exploitables = bloc[bloc["mae_moyen"].notna()]
        if exploitables.empty:
            continue
        meilleure = exploitables.loc[exploitables["mae_moyen"].idxmin()]
        # La meme comparaison sur le RMSE. Les deux ne designent PAS toujours la
        # meme baseline : le MAE est minimise par la mediane conditionnelle, nulle
        # des que l'intensite passe sous ~0,7, et il couronne alors le predicteur
        # zero sur des series pourtant porteuses de signal. Le RMSE vise la
        # moyenne conditionnelle. Le desaccord entre les deux est un DIAGNOSTIC,
        # pas une incoherence — il signale les produits ou le choix de metrique
        # decide du resultat.
        sur_rmse = exploitables[exploitables["rmse_moyen"].notna()]
        meilleure_rmse = (
            sur_rmse.loc[sur_rmse["rmse_moyen"].idxmin()] if not sur_rmse.empty else meilleure
        )
        lignes.append({
            "maille": maille,
            "produit": produit,
            "maille_du_produit": meilleure["maille_du_produit"],
            "baseline_a_battre": meilleure["baseline"],
            "mae_a_battre": meilleure["mae_moyen"],
            "baseline_a_battre_rmse": meilleure_rmse["baseline"],
            "rmse_a_battre": meilleure_rmse["rmse_moyen"],
            "desaccord_mae_rmse": meilleure["baseline"] != meilleure_rmse["baseline"],
            "mae_ecart_type": meilleure["mae_ecart_type"],
            "metrique_principale": meilleure["metrique"],
            "principale_a_battre": meilleure["principale_moyenne"],
            "volume_reel": meilleure["volume_reel"],
            "mae_moyenne_mobile_4s": float(
                bloc.loc[bloc["baseline"] == "moyenne_mobile_4s", "mae_moyen"].mean()
            ),
            "part_masquee_pct": meilleure["part_masquee_pct"],
        })
    resultat = pd.DataFrame(lignes)
    resultat["gain_a_produire_sur_metier"] = [
        metrics.gain_relatif(r.mae_moyenne_mobile_4s, r.mae_a_battre)
        for r in resultat.itertuples()
    ]
    return resultat


def produits_inactifs(detail: pd.DataFrame) -> pd.DataFrame:
    """Produits sans aucune transaction sur un pli de validation.

    Une serie entierement nulle est predite parfaitement par le predicteur zero
    et fausserait toute moyenne. Ces produits sont **signales par pli**, sur le
    modele de la colonne ``actif_en_test`` de l'etape 5.
    """
    un_par_pli = detail[detail["baseline"] == "zero"]
    inactifs = un_par_pli[~un_par_pli["actif_en_validation"]]
    return (
        inactifs[["maille", "produit", "pli", "maille_du_produit", "n_evalues"]]
        .sort_values(["maille", "produit", "pli"])
        .reset_index(drop=True)
    )


def compter_gagnantes(barre: pd.DataFrame, a_sa_maille: bool = True) -> pd.DataFrame:
    """Combien de produits chaque baseline domine, par maille."""
    bloc = barre[barre["maille"] == barre["maille_du_produit"]] if a_sa_maille else barre
    return (
        bloc.groupby(["maille", "baseline_a_battre"], observed=True)
        .size()
        .rename("produits")
        .reset_index()
        .rename(columns={"baseline_a_battre": "baseline"})
    )


def produits_representatifs(detail: pd.DataFrame) -> pd.DataFrame:
    """Le produit de plus fort volume de chaque maille, a sa maille.

    Sert a choisir les trois produits contrastes de la vue metier **sans les
    ecrire en dur** : le choix se refait tout seul si le perimetre change.
    """
    bloc = detail[
        (detail["maille"] == detail["maille_du_produit"])
        & (detail["baseline"] == "zero")
    ]
    volumes = (
        bloc.groupby(["maille", "produit"], observed=True)["volume_reel"].sum().reset_index()
    )
    retenus = volumes.loc[volumes.groupby("maille", observed=True)["volume_reel"].idxmax()]
    return retenus.sort_values("volume_reel", ascending=False).reset_index(drop=True)


def creneau_de_pic(predictions: pd.DataFrame, produit: str) -> int | None:
    """Creneau ou le produit realise son plus fort volume moyen.

    ``None`` a la maille jour : la notion de creneau n'y existe pas, et la vue
    metier bascule alors sur la serie journaliere (D-003).
    """
    bloc = predictions[predictions["produit"] == produit]
    if bloc.empty or "creneau" not in bloc.columns or bloc["creneau"].isna().all():
        return None
    profil = bloc.groupby("creneau", observed=True)["reel"].mean()
    return int(profil.idxmax())


def comparer_jours_calendaires(
    predictions: pd.DataFrame, baseline: str, produits: list[str] | None = None
) -> pd.DataFrame:
    """Erreur de la reference les jours calendaires contre les jours ordinaires.

    C'est la demonstration chiffree de la **cecite calendaire** de la moyenne
    mobile : elle ne compare que des instants comparables du passe, donc un
    mercredi ferie lui apparait comme un mercredi ordinaire.

    Les trois categories sont exclusives et testees dans cet ordre : un jour de
    l'Aid tombe pendant le Ramadan serait sinon compte deux fois.
    """
    bloc = predictions[predictions["baseline"] == baseline]
    if produits:
        bloc = bloc[bloc["produit"].isin(produits)]

    categorie = np.where(
        bloc["est_ferie"] == 1, "férié",
        np.where(bloc["est_ramadan"] == 1, "Ramadan", "ordinaire"),
    )
    lignes = []
    for nom in ("ordinaire", "Ramadan", "férié"):
        garde = categorie == nom
        if not garde.any():
            continue
        sous = bloc[garde]
        mesures = metrics.evaluer(sous["reel"], sous["prevu"])
        lignes.append({
            "categorie": nom,
            "jours": sous["date"].nunique(),
            "n_evalues": mesures["n_evalues"],
            "mae": mesures["mae"],
            "biais": mesures["biais"],
        })

    resultat = pd.DataFrame(lignes)
    ordinaire = resultat.loc[resultat["categorie"] == "ordinaire", "mae"]
    if not ordinaire.empty:
        resultat["surcout_vs_ordinaire"] = resultat["mae"] / float(ordinaire.iloc[0]) - 1
    return resultat


def volumes_journaliers_tarifaires(config: dict) -> pd.DataFrame:
    """Volume journalier des cinq produits a regime tarifaire, periode complete.

    Lu depuis le jeu de variables de la maille jour, ou ces produits sont
    modelises. Ils sont exemptes de troncature de cycle de vie (D-012), leur
    historique y est donc entier.
    """
    from src.features.calendar_features import charger_tarification

    tarifes = set(charger_tarification()["produit"])
    journalier = pd.read_parquet(
        config["chemins"]["features"]["jour"], columns=["produit", "date", "nb_transactions"]
    )
    journalier["produit"] = journalier["produit"].astype(str)
    return journalier[journalier["produit"].isin(tarifes)].reset_index(drop=True)


def agregations(detail: pd.DataFrame) -> pd.DataFrame:
    """Agregations non ponderee et ponderee par le volume, par (maille, baseline)."""
    lignes = []
    for (maille, nom), bloc in detail.groupby(["maille", "baseline"], observed=True):
        # Un produit sans activite en validation est ecarte des AGREGATS, mais il
        # reste dans le tableau detaille : il est signale, jamais efface.
        actifs = bloc[bloc["actif_en_validation"]]
        for _, ligne in metrics.agreger(actifs).iterrows():
            lignes.append({
                "maille": maille, "baseline": nom, **ligne.to_dict(),
                "n_produits": actifs["produit"].nunique(),
                "part_masquee_pct": actifs["part_masquee_pct"].mean(),
            })
    return pd.DataFrame(lignes)


# --- MLflow -------------------------------------------------------------------


def journaliser_mlflow(config: dict, agreges: pd.DataFrame, plis: pd.DataFrame) -> int:
    """Un run par couple (maille, baseline), etiquete par la maille."""
    from src.tracking.mlflow_utils import initialiser_mlflow, parametres_de_run

    mlflow = initialiser_mlflow(config)
    validation = config["decoupage"]["validation"]
    n_runs = 0

    for (maille, nom), bloc in agreges.groupby(["maille", "baseline"], observed=True):
        with mlflow.start_run(run_name=f"baseline_{nom}_{maille}"):
            mlflow.set_tags({
                "maille": maille,
                "baseline": nom,
                "type": "baseline",
                "etape": "6a",
                "reference_metier": str(nom == config["metriques"]["baseline_de_reference"]),
            })
            mlflow.log_params({
                **parametres_de_run(config),
                "n_plis": validation["n_plis"],
                "duree_pli_jours": validation["duree_pli_jours"],
                "strategie_validation": validation["strategie"],
                "periode_saisonniere": config["metriques"]["periode_saisonniere"][maille],
                "regle_occurrence_masquee": config["baselines"]["regle_occurrence_masquee"],
            })
            for _, ligne in bloc.iterrows():
                suffixe = ligne["agregation"]
                for colonne in ("mae", "rmse", "biais", "mase", "rmsse", "deviance_poisson"):
                    valeur = ligne.get(colonne)
                    if valeur is not None and np.isfinite(valeur):
                        mlflow.log_metric(f"{colonne}_{suffixe}", float(valeur))
            mlflow.log_metric("n_produits", float(bloc["n_produits"].iloc[0]))
            mlflow.log_metric("part_masquee_pct", float(bloc["part_masquee_pct"].iloc[0]))
            mlflow.log_text(_markdown(plis), "plis_validation.md")
            n_runs += 1

    logger.info("MLflow : %d runs enregistres", n_runs)
    return n_runs


# --- Rapport ------------------------------------------------------------------


def _markdown(df: pd.DataFrame, flottants: int = 3) -> str:
    """Rend un DataFrame en tableau markdown, sans dependance externe.

    ``DataFrame.to_markdown`` de pandas exige ``tabulate`` ; ajouter une
    dependance pour du formatage de rapport n'en vaut pas le cout.
    """
    def cellule(valeur) -> str:
        if valeur is None or (isinstance(valeur, float) and not np.isfinite(valeur)):
            return "—"
        if isinstance(valeur, (float, np.floating)):
            return f"{valeur:,.{flottants}f}".replace(",", " ")
        if isinstance(valeur, (int, np.integer)):
            return f"{valeur:,}".replace(",", " ")
        return str(valeur).replace("|", "\\|")

    entetes = [str(c) for c in df.columns]
    lignes = ["| " + " | ".join(entetes) + " |",
              "|" + "|".join("---" for _ in entetes) + "|"]
    for ligne in df.itertuples(index=False):
        lignes.append("| " + " | ".join(cellule(v) for v in ligne) + " |")
    return "\n".join(lignes)


def _tableau(df: pd.DataFrame, colonnes: dict[str, str], flottants: int = 3) -> str:
    """Rend un DataFrame en markdown, colonnes renommees et arrondies."""
    extrait = df[list(colonnes)].rename(columns=colonnes).copy()
    return _markdown(extrait, flottants)


def ecrire_rapport(
    config: dict,
    detail: pd.DataFrame,
    stab: pd.DataFrame,
    barre: pd.DataFrame,
    agreges: pd.DataFrame,
    inactifs: pd.DataFrame,
    plis: pd.DataFrame,
    alphas: pd.DataFrame,
    ventilations: pd.DataFrame,
    n_runs: int,
) -> None:
    """Redige ``reports/baselines_6a.md``."""
    validation = config["decoupage"]["validation"]
    morceaux: list[str] = []
    ajouter = morceaux.append

    ajouter(f"""# Étape 6a — Le socle d'évaluation : la barre à franchir

**Stage PFA Wafacash Maroc — prévision de l'activité MyWafacash multi-produits**

Aucun modèle n'est entraîné ici. Cette session construit le découpage, les
métriques et les cinq baselines, et mesure **la barre que l'étape 6b devra
franchir**.

> **Le jeu de test n'a pas été ouvert.** Tout ce qui suit est mesuré sur les
> quatre plis de validation de la période de développement, derrière le garde-fou
> de `charger_test()`.

## Protocole

| Paramètre | Valeur |
|---|---|
| Test scellé | {config["decoupage"]["date_debut_test"]} → 2026-07-27 (jamais ouvert) |
| Plis de validation | {validation["n_plis"]} × {validation["duree_pli_jours"]} jours |
| Stratégie | `{validation["strategie"]}` |
| Métrique principale | `{config["metriques"]["principale"]}`, bascule sur `{config["metriques"]["fallback"]}` |
| Référence métier | `{config["metriques"]["baseline_de_reference"]}` |
| Occurrence masquée | `{config["baselines"]["regle_occurrence_masquee"]}` |
| Runs MLflow | {n_runs} |

### Les quatre plis

Les bornes sont des **dates**, donc identiques aux trois mailles — seule la
traduction en lignes change.

{_markdown(plis)}

Les **fenêtres de validation sont rigoureusement identiques aux trois mailles** :
elles sont ancrées sur la fin de la période de développement. Seule la date de
début d'entraînement varie — chaque maille démarre à sa première date
disponible, la montée en charge des décalages ne coûtant pas le même nombre de
jours à 15 minutes (14 j) et à l'heure (7 j). Le tableau ci-dessus est celui de
la maille `15min`.

Aucun intervalle n'est ménagé entre entraînement et validation : l'horizon étant
t+1, la période qui précède celle qu'on prédit est légitimement connue.

> **Alignement des décalages.** Le jeu de variables n'est pas une grille
> complète : la troncature de montée en charge de l'étape 5 retire toute ligne
> dont le décalage le plus long tombe sur un créneau masqué, ce qui perce
> **5 418 trous** à la maille 15 minutes. Toutes les baselines saisonnières sont
> donc alignées **par horodatage** et non par position. Un `shift(672)` sur un
> index troué glisse silencieusement — avant correction, il rendait le naïf
> saisonnier moins bon que le prédicteur zéro sur `mobile to mobile`, un
> artefact et non un résultat.

---
""")

    # --- a) Tableau détaillé --------------------------------------------------
    ajouter("""## a) Tableau détaillé — par produit, à sa propre maille

Une ligne par (produit, baseline), moyennée sur les quatre plis. **Seuls les
produits évalués à leur maille d'affectation figurent ici** ; les trois mailles
complètes sont dans `data/processed/baselines_6a_detail.csv`.

`part masquée` est la part de créneaux exclus du calcul d'erreur — jamais
comptés comme des zéros.
""")
    for maille in MAILLES:
        bloc = stab[(stab["maille"] == maille) & (stab["maille_du_produit"] == maille)]
        if bloc.empty:
            continue
        # Tri sur le volume DU PRODUIT et non de la ligne : les baselines sans
        # ligne evaluable ont un volume nul et disperseraient leur produit.
        volume_produit = bloc.groupby("produit")["volume_reel"].transform("max")
        bloc = bloc.assign(_volume=volume_produit).sort_values(
            ["_volume", "produit", "baseline"], ascending=[False, True, True]
        )
        ajouter(f"\n### Maille `{maille}` — {bloc['produit'].nunique()} produits\n")
        ajouter(_tableau(bloc, {
            "produit": "produit", "baseline": "baseline",
            "mae_moyen": "MAE", "rmse_moyen": "RMSE",
            "metrique": "métrique", "principale_moyenne": "valeur",
            "biais_moyen": "biais", "part_masquee_pct": "part masquée %",
        }))
        ajouter("")

    # --- b) Stabilité ---------------------------------------------------------
    ajouter("""
---

## b) Stabilité sur les quatre plis

L'écart-type inter-plis est une information qu'un découpage unique ne fournit
**jamais**. Un produit dont la performance varie fortement d'un pli à l'autre
sera difficile à modéliser, et son chiffre moyen ne veut pas dire grand-chose.

Les vingt couples les plus instables, mesurés sur la référence métier
(coefficient de variation du MAE = écart-type ÷ moyenne) :
""")
    instables = stab[
        (stab["baseline"] == config["metriques"]["baseline_de_reference"])
        & (stab["maille_du_produit"] == stab["maille"])
        & stab["mae_coefficient_variation"].notna()
    ].nlargest(20, "mae_coefficient_variation")
    ajouter(_tableau(instables, {
        "maille": "maille", "produit": "produit",
        "mae_moyen": "MAE moyen", "mae_ecart_type": "écart-type",
        "mae_coefficient_variation": "coef. variation", "volume_reel": "volume",
    }))

    ajouter("\n### Agrégations par maille et par baseline\n")
    ajouter("""Deux versions, parce qu'elles ne disent pas la même chose : la moyenne **non
pondérée** mesure la performance méthodologique, la moyenne **pondérée par le
volume** mesure la performance métier — où le produit batch pèse 24 % à lui seul.
""")
    ajouter(_tableau(agreges.sort_values(["maille", "agregation", "mae"]), {
        "maille": "maille", "baseline": "baseline", "agregation": "agrégation",
        "mae": "MAE", "rmse": "RMSE", "biais": "biais", "mase": "MASE",
        "n_produits": "produits",
    }))

    # --- c) La barre à franchir ----------------------------------------------
    ajouter("""

---

## c) La barre à franchir — livrable principal

Pour chaque produit, **à sa maille d'affectation**, la baseline la plus difficile
à battre et son MAE. C'est le chiffre que le modèle de l'étape 6b devra passer.

`gain à produire` est le gain relatif que le modèle doit dégager sur la référence
métier **rien que pour égaler la meilleure baseline**. Un gain à produire élevé
signifie qu'une baseline technique bat déjà nettement la moyenne mobile.
""")
    for maille in MAILLES:
        bloc = barre[(barre["maille"] == maille) & (barre["maille_du_produit"] == maille)]
        if bloc.empty:
            continue
        bloc = bloc.sort_values("volume_reel", ascending=False)
        ajouter(f"\n### Maille `{maille}`\n")
        ajouter(_tableau(bloc, {
            "produit": "produit", "baseline_a_battre": "baseline à battre",
            "mae_a_battre": "MAE à battre", "mae_ecart_type": "± écart-type",
            "metrique_principale": "métrique", "principale_a_battre": "valeur",
            "mae_moyenne_mobile_4s": "MAE réf. métier",
            "gain_a_produire_sur_metier": "gain à produire",
            "baseline_a_battre_rmse": "sur RMSE", "desaccord_mae_rmse": "désaccord",
        }))
        ajouter("")

    a_sa_maille = barre[barre["maille"] == barre["maille_du_produit"]]
    compte = a_sa_maille.groupby("baseline_a_battre").size().sort_values(ascending=False)
    ajouter("\n**Combien de fois chaque baseline est la plus dure à battre** "
            "(produits à leur maille) :\n")
    ajouter(_markdown(compte.rename("produits").reset_index()))

    desaccords = a_sa_maille[a_sa_maille["desaccord_mae_rmse"]]
    ajouter(f"""

### ⚠️ Quand le choix de métrique décide du résultat

Sur **{len(desaccords)} produits sur {len(a_sa_maille)}**, le MAE et le RMSE ne
désignent pas la même baseline la plus dure à battre.

Ce n'est pas une incohérence, c'est le diagnostic annoncé en 5.4 de la note de
cadrage : **le MAE est minimisé par la médiane conditionnelle**, nulle dès que
l'intensité passe sous environ 0,7. Sur une série creuse ou très volatile, il
couronne donc le prédicteur zéro alors que la série porte du signal. Le RMSE et
la déviance de Poisson visent la moyenne conditionnelle et ne présentent pas ce
défaut.

**Conséquence directe pour l'étape 6b** : sur ces produits, annoncer « le modèle
bat la meilleure baseline » n'a de sens qu'en nommant la métrique.
""")
    if not desaccords.empty:
        ajouter(_tableau(desaccords.sort_values("volume_reel", ascending=False), {
            "maille": "maille", "produit": "produit",
            "baseline_a_battre": "gagnant MAE", "mae_a_battre": "MAE",
            "baseline_a_battre_rmse": "gagnant RMSE", "rmse_a_battre": "RMSE",
            "volume_reel": "volume",
        }))

    # --- d) Produits inactifs -------------------------------------------------
    ajouter("""

---

## d) Produits sans activité en validation

Une série entièrement nulle est prédite parfaitement par le prédicteur zéro et
fausserait toute moyenne. Ces produits sont **signalés par pli**, jamais effacés :
ils restent dans le tableau détaillé et sortent des seules agrégations.
""")
    if inactifs.empty:
        ajouter("\nAucun produit inactif sur un pli de validation.\n")
    else:
        resume = (
            inactifs.groupby(["produit", "maille_du_produit"])["pli"]
            .agg(["count", lambda s: ", ".join(map(str, sorted(set(s))))])
            .reset_index()
        )
        resume.columns = ["produit", "maille du produit", "nb (maille × pli)", "plis"]
        ajouter(_markdown(resume))

    # --- e) Ventilations et alphas -------------------------------------------
    ajouter("""

---

## e) Diagnostics — ventilations et lissage

### Erreur de la référence métier par jour de semaine
""")
    if not ventilations.empty:
        jours = ventilations[ventilations["axe"] == "jour_semaine"]
        ajouter(_tableau(jours, {
            "maille": "maille", "valeur": "jour (0=lundi)",
            "mae": "MAE", "biais": "biais", "volume_reel": "volume",
        }))
        creneaux = ventilations[ventilations["axe"] == "creneau"]
        if not creneaux.empty:
            ajouter("\n### Créneaux où la référence métier échoue le plus\n")
            ajouter("\nLes dix créneaux au MAE le plus élevé — un bon score global "
                    "peut masquer un échec sur le pic, précisément ce que le métier "
                    "regarde.\n")
            ajouter(_tableau(creneaux.nlargest(10, "mae"), {
                "maille": "maille", "valeur": "créneau",
                "mae": "MAE", "biais": "biais", "volume_reel": "volume",
            }))

    ajouter("\n### Paramètres de lissage exponentiel retenus\n")
    ajouter("\nAjustés sur la **seule fenêtre d'entraînement de chaque pli**, par "
            "minimisation du RMSE. Distribution des alphas retenus :\n")
    distribution = alphas.groupby(["maille", "alpha"]).size().rename("produits×plis").reset_index()
    ajouter(_markdown(distribution))

    ajouter(f"""

---

## Reproductibilité

```bash
python -m src.models.run_baselines --toutes
```

Exports : `data/processed/baselines_6a_detail.csv` (les trois mailles, tous les
plis), `baselines_6a_stabilite.csv`, `baselines_6a_barre.csv`. Non versionnés.

Graine `{config["modelisation"]["random_state"]}`. {len(detail)} évaluations
(produit × maille × baseline × pli).
""")

    CHEMIN_RAPPORT.parent.mkdir(parents=True, exist_ok=True)
    CHEMIN_RAPPORT.write_text("\n".join(morceaux), encoding="utf-8", newline="\n")
    logger.info("Rapport ecrit : %s", CHEMIN_RAPPORT)


def sauvegarder_artefacts(
    config: dict, detail: pd.DataFrame, predictions: pd.DataFrame
) -> dict[str, Path]:
    """Ecrit les artefacts structures que consomme le notebook 06a.

    ``reports/baselines_6a.md`` n'est pas lisible par un programme ; ces deux
    Parquet le sont. Les previsions serviront aussi a l'etape 6b, pour superposer
    le modele aux baselines **sur exactement les memes lignes**.
    """
    chemins = config["chemins"]
    produits: dict[str, Path] = {}

    chemin_resultats = Path(chemins["resultats_baselines"])
    chemin_resultats.parent.mkdir(parents=True, exist_ok=True)
    detail.to_parquet(chemin_resultats, index=False)
    produits["resultats"] = chemin_resultats
    logger.info(
        "Resultats sauvegardes : %s (%d lignes, %.1f Mo)",
        chemin_resultats, len(detail), chemin_resultats.stat().st_size / 1e6,
    )

    if not predictions.empty:
        chemin_predictions = Path(chemins["predictions_baselines"])
        predictions.to_parquet(chemin_predictions, index=False)
        produits["predictions"] = chemin_predictions
        logger.info(
            "Predictions sauvegardees : %s (%d lignes, %.1f Mo)",
            chemin_predictions, len(predictions), chemin_predictions.stat().st_size / 1e6,
        )
    return produits


def main(
    mailles: list[str] | None = None,
    sans_mlflow: bool = False,
    sans_predictions: bool = False,
) -> None:
    """Point d'entree CLI."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
    )
    config = load_config()
    fixer_graines(config)

    resultats = [
        evaluer_une_maille(config, m, garder_predictions=not sans_predictions)
        for m in (mailles or list(MAILLES))
    ]
    detail = pd.concat([r["detail"] for r in resultats], ignore_index=True)
    plis = resultats[0]["plis"]
    alphas = pd.concat(
        [r["alphas"].assign(maille=m) for r, m in zip(resultats, mailles or MAILLES, strict=True)],
        ignore_index=True,
    )
    ventilations = pd.concat(
        [r["ventilations"] for r in resultats if not r["ventilations"].empty],
        ignore_index=True,
    ) if any(not r["ventilations"].empty for r in resultats) else pd.DataFrame()

    stab = stabilite(detail)
    barre = barre_a_franchir(stab)
    agreges = agregations(detail)
    inactifs = produits_inactifs(detail)

    DOSSIER_EXPORTS.mkdir(parents=True, exist_ok=True)
    detail.to_csv(DOSSIER_EXPORTS / "baselines_6a_detail.csv", index=False)
    stab.to_csv(DOSSIER_EXPORTS / "baselines_6a_stabilite.csv", index=False)
    barre.to_csv(DOSSIER_EXPORTS / "baselines_6a_barre.csv", index=False)

    morceaux = [r["predictions"] for r in resultats if not r["predictions"].empty]
    predictions = pd.concat(morceaux, ignore_index=True) if morceaux else pd.DataFrame()
    sauvegarder_artefacts(config, detail, predictions)

    n_runs = 0 if sans_mlflow else journaliser_mlflow(config, agreges, plis)
    ecrire_rapport(config, detail, stab, barre, agreges, inactifs, plis, alphas,
                   ventilations, n_runs)


if __name__ == "__main__":
    parseur = argparse.ArgumentParser(description=__doc__)
    parseur.add_argument("--maille", choices=list(MAILLES), action="append")
    parseur.add_argument("--toutes", action="store_true")
    parseur.add_argument("--sans-mlflow", action="store_true",
                         help="n'enregistre aucun run (utile pour un essai rapide)")
    parseur.add_argument("--sans-predictions", action="store_true",
                         help="n'ecrit pas predictions_baselines.parquet (~50 Mo)")
    args = parseur.parse_args()
    main(None if args.toutes else args.maille, sans_mlflow=args.sans_mlflow,
         sans_predictions=args.sans_predictions)
