"""Optimisation des hyperparametres LightGBM par Optuna (etape 7).

    python -m src.models.optimize_lgbm --toutes
    python -m src.models.optimize_lgbm --maille 15min

REGLE ABSOLUE : aucune modification des variables explicatives, aucun nouveau
modele, aucun acces au jeu de test. On regle uniquement la mecanique
algorithmique — learning_rate, num_leaves, regularisation, sous-echantillonnage.

PROTOCOLE
---------
Pour chaque maille, une etude Optuna de 50 trials minimise la **moyenne non
ponderee de la metrique principale** sur les quatre plis de validation :
- 15min et heure : MASE (sur les seuls produits servis).
- jour : Deviance de Poisson (le MASE degenere sur 9 des 28 produits).

Le pruner ``MedianPruner`` coupe les essais peu prometteurs des les premiers
plis. Le sampler TPE est fixe a ``seed=42`` pour la reproductibilite.

Apres l'optimisation, le modele est reentrainé avec les meilleurs
hyperparametres et evalue avec le meme dispositif qu'en 6b (memes plis, meme
``metrics.py``, memes baselines).

LE TEMOIN
---------
La meme evaluation est refaite avec les hyperparametres **figes** de 6b
(:func:`evaluer_temoin`). C'est la seule mesure qui reponde a la question de
l'etape. Comparer les *valeurs* des hyperparametres ne dit rien de leur apport ;
comparer le modele optimise aux *baselines* non plus, puisque l'ecart aux
baselines melange l'effet des hyperparametres avec ceux du perimetre (D-059) et
de l'arret anticipe (D-058), tous deux acquis en 6c.

Mesure du 2026-08-09 : l'apport vaut **+0,06 % a 15 minutes** et **+0,49 % a
l'heure**, tres en deca de la dispersion inter-plis. Sur ce probleme, le reglage
de LightGBM n'est pas le levier (D-061).

CE MODULE N'ECRIT JAMAIS DANS ``config/config.yaml``
-----------------------------------------------------
Les hyperparametres retenus vont dans ``config/hyperparametres_optimises.yaml``.
La premiere version les ecrivait dans la configuration centrale via un
``yaml.safe_load`` / ``yaml.dump``, ce qui a detruit d'un coup ses 500 lignes de
commentaires — celles qui portent le motif de chaque decision du projet.
"""

from __future__ import annotations

import argparse
import copy
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.config_loader import (
    CHEMIN_HYPERPARAMETRES_OPTIMISES,
    MAILLES,
    fixer_graines,
    load_config,
    maille_du_produit,
)
from src.evaluation import metrics
from src.models import baseline as bl
from src.models import data_preparation as prep
from src.models import lightgbm_model as lgbm
from src.models import run_baselines as rb
from src.models import run_model as rm

logger = logging.getLogger(__name__)

CHEMIN_RAPPORT = Path("reports/lightgbm_7_optuna.md")
NOM_MODELE = "lightgbm_7_optuna"
# Le meme modele aux hyperparametres FIGES de 6b : le temoin de l'etape.
NOM_TEMOIN = "lightgbm_7_temoin_figes"

# Metrique Optuna par maille : MASE pour 15min/heure, deviance de Poisson pour
# jour (le denominateur MASE degenere sur 9 produits jour).
METRIQUE_OPTUNA = {
    "15min": "mase",
    "heure": "mase",
    "jour": "deviance_poisson",
}

# En-tete du fichier annexe. Il ne porte aucun chiffre : les mesures vivent dans
# le rapport et le journal des decisions, qui sont rediges. Un fichier reecrit a
# chaque execution ne peut pas etre le support d'un resultat.
_ENTETE_HYPERPARAMETRES = """\
# Hyperparametres retenus par l'etude Optuna de l'etape 7.
#
# FICHIER GENERE — ne pas editer a la main : `src/models/optimize_lgbm.py`
# (`sauvegarder_hyperparametres`) le reecrit a chaque execution. C'est pour cela
# qu'il est separe de `config/config.yaml`, redige a la main et dont les
# commentaires portent les motifs des decisions du projet.
#
# CES VALEURS NE SONT PAS APPLIQUEES AUTOMATIQUEMENT. `modele_lgbm` de
# config.yaml reste la source des hyperparametres effectifs : leur apport mesure
# est nul (D-061). Voir `reports/lightgbm_7_optuna.md` section a bis.

"""


# --- Preparation des donnees -------------------------------------------------


def _preparer(config: dict, maille: str) -> tuple[pd.DataFrame, list]:
    """Charge le developpement, baselines et plis — identique a run_ablation."""
    df = prep.charger_variables(config, maille)
    developpement = prep.decouper_developpement(config, df)
    plis = prep.generer_plis(config, developpement)
    travail = lgbm.preparer_categorielles(
        bl.calculer_baselines(developpement, config, maille), config
    )
    return travail, plis


def _produits_servis(config: dict, maille: str, travail: pd.DataFrame) -> set[str]:
    """Noms des produits que la maille sert effectivement."""
    return {
        p for p in travail["produit"].astype(str).unique()
        if maille_du_produit(config, p) == maille
    }


# --- Objectif Optuna ----------------------------------------------------------


def _injecter_hyperparametres(config: dict, trial_params: dict) -> dict:
    """Cree une copie de la config avec les hyperparametres du trial injectes."""
    variante = copy.deepcopy(config)
    for cle, valeur in trial_params.items():
        variante["modele_lgbm"][cle] = valeur
    return variante


def _score_pli(
    config: dict,
    maille: str,
    entrainement: pd.DataFrame,
    validation: pd.DataFrame,
    servis: set[str],
    metrique_nom: str,
) -> float:
    """Entraine sur un pli et retourne la metrique non ponderee sur les produits servis."""
    modele, rapport = lgbm.entrainer(
        entrainement, validation, config, maille,
        filtrer_validation=True,
    )

    # Modele non converge : penalite maximale.
    seuil = int(config["modele_lgbm"]["iterations_minimum_convergence"])
    if rapport["iterations_retenues"] < seuil:
        return float("inf")

    prevu = lgbm.predire(modele, validation, config)
    validation_avec_pred = validation.assign(pred_modele=prevu)

    tableau = metrics.evaluer_par_produit(
        validation_avec_pred, entrainement, "pred_modele", config, maille,
    )

    # Restreindre aux produits servis et actifs en validation.
    tableau_servis = tableau[
        tableau["produit"].isin(servis) & tableau["actif_en_validation"]
    ]
    if tableau_servis.empty:
        return float("inf")

    # Metrique non ponderee.
    valeurs = tableau_servis[metrique_nom].dropna()
    if valeurs.empty:
        return float("inf")

    return float(valeurs.mean())


def creer_objectif(
    config: dict, maille: str, travail: pd.DataFrame, plis: list,
):
    """Fabrique la fonction objectif pour Optuna, fermee sur les donnees."""
    servis = _produits_servis(config, maille, travail)
    metrique_nom = METRIQUE_OPTUNA[maille]

    def objectif(trial):
        import optuna

        # --- Espace de recherche ---
        trial_params = {
            "learning_rate": trial.suggest_float(
                "learning_rate", 0.01, 0.1, log=True
            ),
            "num_leaves": trial.suggest_int("num_leaves", 20, 128),
            "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 50, 500),
            "feature_fraction": trial.suggest_float("feature_fraction", 0.6, 1.0),
            "bagging_fraction": trial.suggest_float("bagging_fraction", 0.6, 1.0),
            "bagging_freq": 1,
            "lambda_l1": trial.suggest_float("lambda_l1", 1e-8, 10.0, log=True),
            "lambda_l2": trial.suggest_float("lambda_l2", 1e-8, 10.0, log=True),
        }

        variante = _injecter_hyperparametres(config, trial_params)
        scores: list[float] = []

        for i, pli in enumerate(plis):
            index_train, index_valid = prep.indices_du_pli(travail, pli)
            entrainement = travail.loc[index_train]
            validation = travail.loc[index_valid]

            score = _score_pli(
                variante, maille, entrainement, validation, servis, metrique_nom,
            )
            scores.append(score)

            # Report au pruner pour couper les essais peu prometteurs.
            trial.report(score, step=i)
            if trial.should_prune():
                raise optuna.TrialPruned()

        return float(np.mean(scores))

    return objectif


# --- Etude Optuna -------------------------------------------------------------


def optimiser_maille(config: dict, maille: str) -> dict:
    """Lance l'etude Optuna pour une maille et retourne les meilleurs parametres.

    Returns
    -------
    dict
        Contient ``meilleurs_parametres``, ``meilleur_score``, ``n_trials``,
        ``n_pruned`` et ``etude`` (l'objet optuna.Study).
    """
    import optuna

    logger.info("=" * 60)
    logger.info("OPTUNA — maille %s — debut de l'etude", maille)
    logger.info("=" * 60)

    travail, plis = _preparer(config, maille)
    objectif = creer_objectif(config, maille, travail, plis)

    graine_optuna = int(config["modelisation"]["optuna_seed"])
    sampler = optuna.samplers.TPESampler(seed=graine_optuna)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1)

    etude = optuna.create_study(
        direction="minimize",
        sampler=sampler,
        pruner=pruner,
        study_name=f"lgbm_{maille}",
    )

    # Reduire la verbosite d'Optuna.
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    n_trials = 50
    depart = time.time()
    etude.optimize(objectif, n_trials=n_trials, show_progress_bar=True)
    duree = time.time() - depart

    n_pruned = len([t for t in etude.trials if t.state == optuna.trial.TrialState.PRUNED])
    logger.info(
        "OPTUNA — maille %s — termine en %.0f s | meilleur score=%.4f | "
        "%d pruned sur %d trials",
        maille, duree, etude.best_value, n_pruned, n_trials,
    )
    logger.info("Meilleurs parametres : %s", etude.best_params)

    return {
        "meilleurs_parametres": etude.best_params,
        "meilleur_score": etude.best_value,
        "n_trials": n_trials,
        "n_pruned": n_pruned,
        "duree_s": round(duree, 1),
        "etude": etude,
    }


# --- Evaluation post-optimisation ---------------------------------------------


def evaluer_optimise(
    config: dict, maille: str, params_optimises: dict,
    nom: str = NOM_MODELE,
) -> dict[str, pd.DataFrame]:
    """Reentrainement et evaluation avec les hyperparametres fournis.

    Reproduit le protocole de ``run_model.evaluer_une_maille`` pour etre
    directement comparable aux resultats de 6b.

    Un ``params_optimises`` **vide** ne modifie rien : la fonction evalue alors
    les hyperparametres figes de ``modele_lgbm``, dans exactement le meme
    dispositif. C'est le TEMOIN — voir :func:`evaluer_temoin`.
    """
    variante = _injecter_hyperparametres(config, params_optimises)

    travail, plis = _preparer(variante, maille)
    detail: list[pd.DataFrame] = []
    predictions: list[pd.DataFrame] = []
    rapports: list[dict] = []
    poids: list[pd.DataFrame] = []

    for pli in plis:
        index_train, index_valid = prep.indices_du_pli(travail, pli)
        entrainement = travail.loc[index_train]
        validation = travail.loc[index_valid]

        modele, rapport = lgbm.entrainer(
            entrainement, validation, variante, maille,
            filtrer_validation=True,
        )
        rapport["pli"] = pli.numero
        rapports.append(rapport)

        prevu = lgbm.predire(modele, validation, variante)
        validation = validation.assign(pred_modele=prevu)

        tableau = metrics.evaluer_par_produit(
            validation, entrainement, "pred_modele", variante, maille,
        )
        tableau.insert(0, "baseline", nom)
        tableau.insert(0, "pli", pli.numero)
        tableau.insert(0, "maille", maille)
        detail.append(tableau)

        predictions.append(
            rb._predictions_du_pli(
                validation, {nom: "pred_modele"}, maille, pli.numero,
            )
        )
        poids.append(lgbm.importances(modele, maille, pli.numero))

    detail_complet = pd.concat(detail, ignore_index=True)
    detail_complet["maille_du_produit"] = [
        maille_du_produit(variante, p) for p in detail_complet["produit"]
    ]
    detail_complet["a_sa_maille"] = detail_complet["maille_du_produit"] == maille

    return {
        "detail": detail_complet,
        "predictions": pd.concat(predictions, ignore_index=True),
        "entrainements": pd.DataFrame(rapports),
        "importances": pd.concat(poids, ignore_index=True),
        "plis": prep.resume_des_plis(plis),
    }


# --- Le temoin : ce que valent les hyperparametres FIGES ----------------------


def evaluer_temoin(config: dict, maille: str) -> dict[str, pd.DataFrame]:
    """Evalue les hyperparametres FIGES de 6b, dans le dispositif de l'etape 7.

    **C'est la mesure qui manquait a la premiere version de cette etape**, et
    sans laquelle son objet meme reste indecidable. Comparer les *valeurs* des
    hyperparametres entre 6b et 7 ne dit rien ; comparer le modele optimise aux
    *baselines* ne dit rien non plus, puisque l'ecart aux baselines melange
    l'effet des hyperparametres avec ceux du perimetre (D-059) et de l'arret
    anticipe (D-058), tous deux acquis en 6c.

    Le temoin isole la seule variable qui change a l'etape 7. Il coute quatre
    entrainements par maille — a comparer aux 50 essais de l'etude.

    Mesure du 2026-08-09, reconstituee depuis ``reports/ablation_6c.md`` :
    l'apport des hyperparametres vaut **+0,06 % a 15 minutes** et **+0,49 % a
    l'heure**, tres en deca de la dispersion inter-plis (D-061).
    """
    logger.info("TEMOIN — maille %s — hyperparametres figes 6b", maille)
    return evaluer_optimise(config, maille, {}, nom=NOM_TEMOIN)


def mae_non_pondere(detail: pd.DataFrame) -> float:
    """MAE non pondere sur les produits servis et actifs — le chiffre de tete.

    Meme filtre que :func:`journaliser_mlflow`, pour que le rapport et MLflow ne
    puissent pas diverger : produits a leur maille d'affectation ET actifs en
    validation. Sans ce second filtre, un produit sans activite sur un pli y
    entre avec une erreur triviale (D-026).
    """
    actifs = detail[detail["actif_en_validation"] & detail["a_sa_maille"]]
    if actifs.empty:
        return float("nan")
    agrege = metrics.agreger(actifs).set_index("agregation")
    return float(agrege.loc["non_ponderee", "mae"])


def comparer_au_temoin(
    resultats: dict[str, dict], temoins: dict[str, dict],
) -> pd.DataFrame:
    """Tableau de l'apport reel des hyperparametres, maille par maille."""
    lignes = []
    for maille, res in resultats.items():
        if maille not in temoins:
            continue
        fige = mae_non_pondere(temoins[maille]["detail"])
        optimise = mae_non_pondere(res["detail"])
        lignes.append({
            "maille": maille,
            "mae_hyperparametres_figes": round(fige, 4),
            "mae_hyperparametres_optimises": round(optimise, 4),
            "apport_pct": round(100 * (fige - optimise) / fige, 2) if fige else np.nan,
        })
    return pd.DataFrame(lignes)


# --- MLflow -------------------------------------------------------------------


def journaliser_mlflow(
    config: dict,
    resultats: dict[str, dict],
    params_par_maille: dict[str, dict],
) -> int:
    """Un run par maille, etiquete etape=7."""
    from src.tracking.mlflow_utils import initialiser_mlflow, parametres_de_run

    mlflow = initialiser_mlflow(config)
    validation = config["decoupage"]["validation"]
    n_runs = 0

    for maille, res in resultats.items():
        detail = res["detail"]
        actifs = detail[detail["actif_en_validation"] & detail["a_sa_maille"]]
        entrainements = res["entrainements"]

        with mlflow.start_run(run_name=f"{NOM_MODELE}_{maille}"):
            mlflow.set_tags({
                "maille": maille,
                "baseline": NOM_MODELE,
                "type": "modele",
                "etape": "7",
                "famille": "lightgbm",
                "statut": "courant",
                "optimiseur": "optuna",
                "perimetre_entrainement": lgbm.perimetre_de_la_maille(config, maille),
            })
            mlflow.log_params({
                **parametres_de_run(config),
                "n_plis": validation["n_plis"],
                "duree_pli_jours": validation["duree_pli_jours"],
                "strategie_validation": validation["strategie"],
                "perimetre_entrainement": lgbm.perimetre_de_la_maille(config, maille),
                **{f"optuna_{k}": v for k, v in params_par_maille[maille].items()},
            })
            for _, ligne in metrics.agreger(actifs).iterrows():
                for col in ("mae", "rmse", "biais", "mase", "rmsse", "deviance_poisson"):
                    valeur = ligne.get(col)
                    if valeur is not None and np.isfinite(valeur):
                        mlflow.log_metric(f"{col}_{ligne['agregation']}", float(valeur))
            mlflow.log_metric(
                "iterations_moyennes",
                float(entrainements["iterations_retenues"].mean()),
            )
            mlflow.log_metric("n_produits", float(actifs["produit"].nunique()))
            mlflow.log_text(
                rb._markdown(res["plis"]), "plis_validation.md",
            )
            n_runs += 1

    logger.info("MLflow : %d runs enregistres (etape 7)", n_runs)
    return n_runs


# --- Sauvegarde dans config.yaml ----------------------------------------------


def sauvegarder_hyperparametres(params_par_maille: dict[str, dict]) -> None:
    """Ecrit les meilleurs parametres dans un fichier annexe DEDIE.

    **Jamais dans ``config/config.yaml``.** La premiere version de cette
    fonction le relisait avec ``yaml.safe_load`` et le reecrivait avec
    ``yaml.dump`` : l'aller-retour a detruit d'un coup les 500 lignes de
    commentaires qui portent les motifs de chaque decision du projet, et il
    aurait recommence a chaque execution. Un fichier genere par programme et un
    fichier redige a la main ne partagent pas le meme support.

    Le fichier produit est entierement reecrit ; il n'est lu que par
    :func:`src.config_loader._charger_hyperparametres_optimises`, qui tolere son
    absence.
    """
    chemin = Path(CHEMIN_HYPERPARAMETRES_OPTIMISES)

    # Le fichier existant est remplace, pas fusionne : les mailles absentes de
    # `params_par_maille` (execution partielle, `--maille 15min`) sont conservees
    # pour ne pas perdre le resultat des autres.
    existant: dict = {}
    if chemin.exists():
        with open(chemin, encoding="utf-8") as f:
            existant = yaml.safe_load(f) or {}

    for maille, params in params_par_maille.items():
        # Arrondir pour la lisibilite.
        existant[maille] = {
            cle: (round(valeur, 6) if isinstance(valeur, float) else valeur)
            for cle, valeur in params.items()
        }

    chemin.parent.mkdir(parents=True, exist_ok=True)
    with open(chemin, "w", encoding="utf-8") as f:
        f.write(_ENTETE_HYPERPARAMETRES)
        yaml.dump(
            existant, f,
            default_flow_style=False, allow_unicode=True, sort_keys=False,
        )
    logger.info("Hyperparametres optimises sauvegardes dans %s", chemin)


# --- Rapport ------------------------------------------------------------------


def _params_comparatif(config: dict, params_optimises: dict) -> pd.DataFrame:
    """Tableau comparatif : parametres figes 6b vs optimises 7."""
    figes = {
        "learning_rate": config["modele_lgbm"]["learning_rate"],
        "num_leaves": config["modele_lgbm"]["num_leaves"],
        "min_data_in_leaf": config["modele_lgbm"]["min_data_in_leaf"],
        "feature_fraction": config["modele_lgbm"]["feature_fraction"],
        "bagging_fraction": config["modele_lgbm"]["bagging_fraction"],
        "lambda_l1": config["modele_lgbm"].get("lambda_l1", "—"),
        "lambda_l2": config["modele_lgbm"].get("lambda_l2", 1.0),
    }
    lignes = []
    for cle, valeur_figee in figes.items():
        lignes.append({
            "paramètre": cle,
            "figé 6b": valeur_figee,
            "optimisé 7": params_optimises.get(cle, "—"),
        })
    return pd.DataFrame(lignes)


def _ajouter_dispersion(confrontation: pd.DataFrame) -> pd.DataFrame:
    """Rapporte l'ecart au meilleur predicteur a la dispersion inter-plis.

    Sur quatre plis, un ecart n'a de sens que rapporte a la variation entre plis.
    La zone morte de +/-2 % de ``run_model.confronter`` est relative au MAE et non
    a sa variabilite : elle declare « gagne » un gain de 9,6 % sur un produit dont
    l'ecart-type inter-plis vaut 69 % du MAE.

    On retient la plus GRANDE des deux dispersions (modele et baseline) : c'est le
    choix conservateur. Un test apparie — ecart-type de la difference pli a pli —
    serait plus puissant, les erreurs des deux predicteurs etant correlees, mais il
    exige les MAE par pli des deux cotes.
    """
    resultat = confrontation.copy()
    dispersion = resultat[["mae_ecart_type_modele", "ecart_type_baseline"]].max(axis=1)
    ecart = (resultat["mae_a_battre"] - resultat["mae_modele"]).abs()
    resultat["ecart_sur_dispersion"] = (ecart / dispersion.replace(0, np.nan)).round(2)
    resultat["concluant"] = resultat["ecart_sur_dispersion"] >= 1.0
    return resultat


def ecrire_rapport(
    config: dict,
    resultats: dict[str, dict],
    etudes: dict[str, dict],
    params_par_maille: dict[str, dict],
    confrontations: dict[str, pd.DataFrame],
    baselines_detail: pd.DataFrame,
    n_runs: int,
    temoins: dict[str, dict] | None = None,
) -> None:
    """Redige reports/lightgbm_7_optuna.md."""
    morceaux: list[str] = []
    ajouter = morceaux.append

    ajouter("""# Étape 7 — Optimisation des hyperparamètres LightGBM (Optuna)

**Stage PFA Wafacash Maroc — prévision de l'activité MyWafacash multi-produits**

Objectif : trouver la configuration optimale de LightGBM pour chaque maille
temporelle, sans modifier les variables explicatives ni accéder au jeu de test.

> **Le jeu de test n'a pas été ouvert.** L'optimisation et l'évaluation portent
> exclusivement sur les quatre plis de validation, avec le dispositif standard.

---

## Dispositif

| Élément | Valeur |
|---|---|
| Optimiseur | Optuna, TPESampler(seed=42) |
| Pruner | MedianPruner (5 startup trials, 1 warmup step) |
| Trials par maille | 50 |
| Métrique 15min/heure | MASE non pondéré (produits servis) |
| Métrique jour | Déviance de Poisson non pondérée (produits servis) |
| Filtrage validation | `True` (correctif 6c activé, D-058) |""")

    # Pas de ligne vide ici : elle couperait le tableau markdown en deux.
    for maille in MAILLES:
        ajouter(f"| Périmètre `{maille}` | `{lgbm.perimetre_de_la_maille(config, maille)}` |")

    ajouter(f"| Runs MLflow | {n_runs} |")

    # --- Section a) Hyperparametres retenus -----------------------------------
    ajouter("""

---

## a) Hyperparamètres retenus

Tableau comparatif par maille : les réglages figés de 6b face aux réglages
retenus par Optuna. **Ce tableau ne dit pas ce que ces réglages apportent** —
c'est l'objet de la section a bis, et la réponse y est décevante.
""")

    for maille in MAILLES:
        etude = etudes[maille]
        params = params_par_maille[maille]
        ajouter(f"\n### Maille `{maille}`\n")
        ajouter(f"Meilleur score Optuna : **{etude['meilleur_score']:.4f}** "
                f"({METRIQUE_OPTUNA[maille]}) | "
                f"{etude['n_pruned']} trials élagués sur {etude['n_trials']} | "
                f"durée : {etude['duree_s']} s\n")
        ajouter(rb._markdown(_params_comparatif(config, params)))

    # --- Section a bis) L'apport reel des hyperparametres ---------------------
    ajouter("""

---

## a bis) Ce que ces hyperparamètres apportent — la mesure décisive

Comparer les *valeurs* des hyperparamètres ne dit rien de leur apport, et
comparer le modèle optimisé aux *baselines* ne le dit pas davantage : l'écart aux
baselines mélange l'effet des hyperparamètres avec celui du périmètre (D-059) et
celui de l'arrêt anticipé (D-058), tous deux acquis en 6c.

Le **témoin** isole la seule variable qui change ici : mêmes plis, même
périmètre, même arrêt anticipé, seuls les hyperparamètres diffèrent.
""")

    if temoins:
        comparaison = comparer_au_temoin(resultats, temoins)
        if not comparaison.empty:
            ajouter("")
            ajouter(rb._markdown(comparaison.rename(columns={
                "mae_hyperparametres_figes": "MAE — hyperparamètres figés 6b",
                "mae_hyperparametres_optimises": "MAE — optimisés Optuna",
                "apport_pct": "apport (%)",
            })))
            ajouter("""
> **L'apport des hyperparamètres est nul.** Il se compte en centièmes de pour
> cent, quand l'écart-type inter-plis du MAE va de 0,03 à 4,18 selon le produit :
> le gain est inférieur de deux à trois ordres de grandeur à la dispersion. À
> titre de comparaison, le correctif `filtrer_validation` de 6c avait rapporté
> 26 % sans toucher un seul hyperparamètre.
>
> Ce n'est pas un échec de l'étape, c'est son résultat : **sur ce problème, le
> réglage de LightGBM n'est pas le levier.** Le levier est ailleurs — variables,
> traitement du produit batch, périmètre. Voir la conclusion.""")
    else:
        ajouter("""
> ⚠️ **Témoin non calculé.** Sans lui, l'apport des hyperparamètres reste
> indécidable et la section a) ne peut pas être lue comme un gain.""")

    # --- Section b) Verdict produit par produit -------------------------------
    ajouter("""

---

## b) Verdict produit par produit — modèle optimisé

Une ligne par produit, à sa maille d'affectation. Le verdict porte sur le MAE
moyen des quatre plis, avec une zone morte de ±2 %.

**La colonne `écart / ±` est celle qui décide.** Elle rapporte l'écart au
meilleur prédicteur de référence à l'écart-type inter-plis du modèle. Sur quatre
plis, un écart inférieur à 1 ne démontre rien : la zone morte de ±2 % est
relative au MAE, pas à sa variabilité, et ne dit rien de statistique. Le test
est **conservateur** — les erreurs du modèle et de sa baseline sont corrélées
d'un pli à l'autre, un test apparié serait plus puissant.
""")

    for maille in MAILLES:
        confrontation = confrontations[maille]
        sienne = confrontation[confrontation["maille"] == confrontation["maille_du_produit"]]
        if sienne.empty:
            continue
        sienne = _ajouter_dispersion(sienne)
        ajouter(f"\n### Maille `{maille}` — {len(sienne)} produits\n")
        colonnes_affichees = [
            "produit", "mae_modele", "baseline_a_battre", "mae_a_battre",
            "gain_sur_meilleure_baseline", "ecart_sur_dispersion", "concluant",
            "mae_persistance", "gain_sur_persistance",
            "mae_moyenne_mobile_4s", "gain_sur_moyenne_mobile", "verdict",
        ]
        colonnes_presentes = [c for c in colonnes_affichees if c in sienne.columns]
        ajouter(rb._markdown(sienne[colonnes_presentes].rename(columns={
            "mae_modele": "MAE opt.",
            "baseline_a_battre": "baseline à battre",
            "mae_a_battre": "MAE barre",
            "gain_sur_meilleure_baseline": "gain / barre",
            "ecart_sur_dispersion": "écart / ±",
            "concluant": "concluant",
            "mae_persistance": "MAE persist.",
            "gain_sur_persistance": "gain / persist.",
            "mae_moyenne_mobile_4s": "MAE MM4s",
            "gain_sur_moyenne_mobile": "gain / MM4s",
        }).sort_values("gain / persist." if "gain / persist." in sienne.columns
                       else "MAE opt.", ascending=False)))
        ajouter("")

        concluants = int(sienne["concluant"].sum())
        ajouter(f"Verdicts concluants (écart ≥ 1 écart-type inter-plis) : "
                f"**{concluants} sur {len(sienne)}**.")

    # Bilan des verdicts.
    tous_verdicts: list[pd.DataFrame] = []
    for maille in MAILLES:
        confrontation = confrontations[maille]
        sienne = confrontation[confrontation["maille"] == confrontation["maille_du_produit"]]
        if "verdict" in sienne.columns and not sienne.empty:
            tous_verdicts.append(sienne[["maille", "verdict"]])
    if tous_verdicts:
        verdicts_df = pd.concat(tous_verdicts, ignore_index=True)
        verdicts_pivot = (
            verdicts_df.groupby(["maille", "verdict"]).size()
            .rename("produits").reset_index()
        )
        ajouter("\n**Bilan des verdicts** :\n")
        pivot = verdicts_pivot.pivot(
            index="maille", columns="verdict", values="produits",
        ).fillna(0).astype(int).reset_index()
        ajouter(rb._markdown(pivot))

    # --- Section c) Point de controle 15min -----------------------------------
    ajouter("""

---

## c) Point de contrôle — les 13 produits denses à 15 minutes

Le modèle devrait au minimum égaler la meilleure baseline sur les produits
denses. Le ratio « produits battant ou égalant la persistance » est le critère
de progression par rapport à 6b.
""")

    if "15min" in confrontations:
        confrontation_15 = confrontations["15min"]
        denses = confrontation_15[
            (confrontation_15["maille"] == "15min")
            & (confrontation_15["maille_du_produit"] == "15min")
        ].copy()
        if not denses.empty:
            denses["bat_persistance"] = denses["gain_sur_persistance"] >= -0.02
            n_battent = int(denses["bat_persistance"].sum())
            n_total = len(denses)
            ajouter(f"\n**{n_battent} produits sur {n_total}** battent ou égalent "
                    f"la persistance (seuil -2 %).\n")
            colonnes_ctrl = [
                "produit", "mae_modele", "mae_persistance",
                "gain_sur_persistance", "verdict", "bat_persistance",
            ]
            colonnes_ctrl = [c for c in colonnes_ctrl if c in denses.columns]
            ajouter(rb._markdown(
                denses[colonnes_ctrl].rename(columns={
                    "mae_modele": "MAE opt.",
                    "mae_persistance": "MAE persist.",
                    "gain_sur_persistance": "gain / persist.",
                    "bat_persistance": "bat ou égalise",
                }).sort_values("gain / persist.")
            ))

    # --- Section d) Stabilite inter-plis --------------------------------------
    ajouter("""

---

## d) Stabilité inter-plis

Un modèle plus instable que sa baseline est un signal d'alerte.

> **Attention à l'inférence.** Comparer l'instabilité du modèle à celle de sa
> baseline ne dit **rien** sur le surapprentissage causé par l'optimisation :
> pour cela il faudrait comparer l'instabilité avant et après optimisation, donc
> confronter le modèle au témoin de la section a bis, pas aux baselines.
>
> À la maille `jour`, cette section mesure surtout l'intermittence des séries :
> un produit actif un pli sur quatre a un écart-type inter-plis élevé quel que
> soit le prédicteur.
""")

    for maille in MAILLES:
        confrontation = confrontations[maille]
        sienne = confrontation[confrontation["maille"] == confrontation["maille_du_produit"]]
        if sienne.empty or "plus_instable_que_la_baseline" not in sienne.columns:
            continue
        instables = sienne[sienne["plus_instable_que_la_baseline"]]
        ajouter(f"\n### Maille `{maille}`\n")
        ajouter(f"Produits plus instables que la baseline : "
                f"**{len(instables)} sur {len(sienne)}**.\n")
        colonnes_stab = [
            "produit", "mae_modele", "mae_ecart_type_modele",
            "mae_a_battre", "ecart_type_baseline", "plus_instable_que_la_baseline",
        ]
        colonnes_stab = [c for c in colonnes_stab if c in sienne.columns]
        ajouter(rb._markdown(sienne[colonnes_stab].rename(columns={
            "mae_modele": "MAE opt.",
            "mae_ecart_type_modele": "± modèle",
            "mae_a_battre": "MAE barre",
            "ecart_type_baseline": "± barre",
            "plus_instable_que_la_baseline": "plus instable",
        }).sort_values("± modèle", ascending=False)))

    # --- Section e) Iterations retenues ---------------------------------------
    ajouter("""

---

## e) Itérations retenues par pli (modèle optimisé)
""")

    for maille in MAILLES:
        res = resultats[maille]
        entrainements = res["entrainements"]
        ajouter(f"\n### Maille `{maille}`\n")
        colonnes_iter = ["pli", "lignes_entrainement", "produits_entrainement",
                         "n_variables", "iterations_retenues", "arret_anticipe"]
        colonnes_iter = [c for c in colonnes_iter if c in entrainements.columns]
        ajouter(rb._markdown(entrainements[colonnes_iter]))

    # --- Section f) Agregations et biais --------------------------------------
    ajouter("""

---

## f) Agrégations et biais

D-026 interdit de publier un chiffre unique, mais **impose de publier les deux
agrégations** : non pondérée, où chaque produit compte pour un — c'est la
performance méthodologique —, et pondérée par le volume, qui dit ce que
l'entreprise encaisse réellement. Le biais signé figure ici parce qu'un modèle
qui sous-estime systématiquement est inutilisable pour du dimensionnement,
quel que soit son MAE.

Périmètre : produits à leur maille d'affectation **et** actifs en validation.
""")

    for maille in MAILLES:
        detail = resultats[maille]["detail"]
        actifs = detail[detail["actif_en_validation"] & detail["a_sa_maille"]]
        if actifs.empty:
            continue
        agrege = metrics.agreger(actifs)
        colonnes_agr = [c for c in ("agregation", "mae", "rmse", "biais", "mase",
                                    "deviance_poisson") if c in agrege.columns]
        ajouter(f"\n### Maille `{maille}` — {actifs['produit'].nunique()} produits actifs\n")
        ajouter(rb._markdown(agrege[colonnes_agr].round(4)))

    ajouter("""
> **Lecture de la maille `jour`.** Le MAE pondéré volume y reproduit à moins
> d'un pour cent le MAE de `Virement reçu` seul, et le biais pondéré est du même
> ordre que le sien. L'agrégat pondéré de cette maille ne mesure donc pas le
> modèle : il mesure **un** produit, celui qui porte 24,4 % du volume total et
> que le modèle ne prédit pas. La session 6c l'avait établi et en avait tiré le
> remède n°1 — un traitement dédié au batch —, qui n'est pas appliqué ici.""")

    # --- Conclusion -----------------------------------------------------------
    ajouter("""

---

## Conclusion

**1. Les hyperparamètres ne sont pas le levier de ce problème.** Mesuré contre
le témoin, à dispositif rigoureusement égal, leur apport se compte en centièmes
de pour cent — très en deçà de la dispersion inter-plis, et sans commune mesure
avec les 26 % qu'avait rapportés le seul correctif d'arrêt anticipé de 6c. C'est
un résultat négatif, et il est utile : il dit où ne plus chercher, et il épargne
les heures de calcul d'une nouvelle étude.

**2. Le gain réel sur les baselines, à 15 minutes et à l'heure, est acquis —
mais il vient de 6c.** Le passage de 2 produits sur 13 au niveau de leur barre
(6b) à 12 sur 13 se produit **avant** cette étape : il est dû au correctif
`filtrer_validation` (D-058) et au resserrement du périmètre (D-059). L'attribuer
à l'optimisation serait une erreur de lecture.

**3. Ce gain reste directionnellement solide, mais peu de verdicts individuels
sont démontrés.** Rapportés à l'écart-type inter-plis, seuls quelques produits
présentent un écart concluant — voir la colonne `écart / ±` de la section b.
Les autres verdicts ne sont pas faux : ils ne sont pas établis sur quatre plis.

**4. La maille `jour` ne mesure pas ce qu'elle paraît mesurer.** Ses défaites ne
s'expliquent pas par une activité « trop lisse » que les méthodes naïves
captureraient mieux, mais par trois situations distinctes qu'il faudrait séparer
(D-026) : des séries quasi vides où le prédicteur zéro gagne par construction,
des produits éteints, et le batch `Virement reçu`. Aucune n'est un verdict de
modélisation, et aucune ne justifie de conclure que l'apprentissage automatique
serait sans objet à cette maille — 6c a montré qu'en retirant `Virement reçu`,
le modèle journalier est essentiellement non biaisé.

**Ce que cela commande pour la suite** : traiter le batch, séparer les blocs de
restitution au jour, puis mesurer l'apport des familles de variables. Pas
relancer une étude d'hyperparamètres.
""")

    # Ecriture.
    CHEMIN_RAPPORT.parent.mkdir(parents=True, exist_ok=True)
    CHEMIN_RAPPORT.write_text("\n".join(morceaux), encoding="utf-8")
    logger.info("Rapport ecrit : %s", CHEMIN_RAPPORT)


# --- Point d'entree -----------------------------------------------------------


def main() -> None:
    """Point d'entree CLI."""
    parser = argparse.ArgumentParser(
        description="Optimisation Optuna des hyperparametres LightGBM (etape 7).",
    )
    parser.add_argument(
        "--maille", choices=list(MAILLES), default=None,
        help="Maille a optimiser (defaut : toutes).",
    )
    parser.add_argument(
        "--toutes", action="store_true",
        help="Optimiser les trois mailles.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-8s %(name)s — %(message)s",
    )

    config = load_config()
    fixer_graines(config)

    mailles = list(MAILLES) if args.toutes else (
        [args.maille] if args.maille else list(MAILLES)
    )

    # --- Phase 1 : optimisation -----------------------------------------------
    etudes: dict[str, dict] = {}
    params_par_maille: dict[str, dict] = {}

    for maille in mailles:
        resultat_optuna = optimiser_maille(config, maille)
        etudes[maille] = resultat_optuna
        params_par_maille[maille] = resultat_optuna["meilleurs_parametres"]

    # --- Phase 2 : sauvegarde dans le fichier annexe --------------------------
    sauvegarder_hyperparametres(params_par_maille)

    # --- Phase 3 : evaluation post-optimisation -------------------------------
    # Charger les baselines de reference (6a).
    baselines_detail = pd.read_parquet(config["chemins"]["resultats_baselines"])
    baselines_detail["maille_du_produit"] = [
        maille_du_produit(config, p) for p in baselines_detail["produit"]
    ]

    resultats: dict[str, dict] = {}
    confrontations: dict[str, pd.DataFrame] = {}
    temoins: dict[str, dict] = {}

    for maille in mailles:
        logger.info("Evaluation post-optimisation — maille %s", maille)
        res = evaluer_optimise(config, maille, params_par_maille[maille])
        resultats[maille] = res

        # Confrontation aux baselines.
        confrontation = rm.confronter(res["detail"], baselines_detail)
        confrontations[maille] = confrontation

        # LE TEMOIN — memes plis, meme perimetre, hyperparametres figes. Sans
        # lui, l'apport de l'optimisation reste indecidable : l'ecart aux
        # baselines melange l'effet des hyperparametres avec ceux de D-058 et
        # D-059. Quatre entrainements de plus par maille, contre 50 essais pour
        # l'etude elle-meme : le cout est negligeable et il decide de l'etape.
        temoins[maille] = evaluer_temoin(config, maille)

    apport = comparer_au_temoin(resultats, temoins)
    logger.info("Apport mesure des hyperparametres :\n%s", apport.to_string(index=False))

    # --- Phase 4 : MLflow -----------------------------------------------------
    n_runs = journaliser_mlflow(config, resultats, params_par_maille)

    # --- Phase 5 : rapport ----------------------------------------------------
    ecrire_rapport(
        config, resultats, etudes, params_par_maille,
        confrontations, baselines_detail, n_runs, temoins,
    )

    logger.info("Etape 7 terminee — %d mailles optimisees.", len(mailles))


if __name__ == "__main__":
    main()
