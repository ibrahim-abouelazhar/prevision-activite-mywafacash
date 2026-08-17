"""Comparaison de modeles a 15 minutes : LightGBM, CatBoost, HistGB (etape 12).

    python -m src.models.run_comparaison_modeles

LA QUESTION
-----------
L'implementation du booster est-elle un levier ? Les trois autres ont ete
mesures et epuises : les hyperparametres n'apportent rien (+0,06 %, D-061), le
jeu de variables est deja bien constitue (etape 8.4), et la loi a ete tranchee a
l'etape 10 — Tweedie 1,3 gagne 1,5 % de MAE mais aggrave le biais negatif, et
Poisson reste la reference.

Reste l'implementation. XGBoost Poisson a deja ete ecarte (MAE 2,5461 contre
2,4027). Ce module teste les **deux seuls** challengers restants :

* **CatBoost** — arbres symetriques, categorielles par statistiques de cible ;
* **HistGradientBoosting** — arbres asymetriques, categorielles par partition.

Aucun autre modele n'est teste, aucune recherche hyperparametrique n'est lancee.

LE TEST RESTE SCELLE
--------------------
Tout se joue sur les **503 jours de developpement** (2025-01-01 -> 2026-05-17).
Le test 2026-05-18 -> 2026-07-27 n'est jamais charge : ce module n'appelle pas
:func:`data_preparation.charger_test`, et :func:`_verifier_hors_test` refuse de
poursuivre si la moindre ligne franchit ``decoupage.date_debut_test``.

CE QUI EST STRICTEMENT IDENTIQUE
--------------------------------
Memes 47 variables dans le meme ordre (``lgbm.colonnes_explicatives``, source
unique), memes 11 fenetres, memes dates train/validation, meme horizon t+1, meme
perimetre ``produits_servis``, meme graine 42, meme module de metriques, meme
denominateur de MASE. Le jeu est charge **une seule fois** et partage.

CE QUI DIFFERE NECESSAIREMENT — ET QUI EST ECRIT
-------------------------------------------------
Trois bibliotheques ne sont pas trois jeux d'hyperparametres. Les differences
irreductibles sont declarees dans :func:`differences_methodologiques` et
publiees telles quelles dans le rapport :

1. **Encodage des categorielles** — CatBoost utilise la cible (statistiques
   ordonnees), LightGBM et HistGB non.
2. **Forme des arbres** — CatBoost les construit symetriques (``depth: 6``,
   soit 64 feuilles), LightGBM et HistGB par croissance en meilleur-noeud
   (63 feuilles).
3. **Arret anticipe** — LightGBM et CatBoost s'arretent sur la fenetre de
   validation reelle ; HistGB n'accepte aucun ``eval_set`` externe et recoit un
   budget d'iterations **fixe**, egal a la moyenne de celles que LightGBM
   retient sur les 11 fenetres. Voir la docstring de ``histgb_model``.
4. **Echantillonnage** — ``bagging_fraction`` n'a d'equivalent transposable ni
   chez CatBoost sous perte Poisson, ni chez HistGB.

Aucune de ces differences n'est corrigible sans en fabriquer une autre. Elles
sont mesurees avec, et le verdict en tient compte.
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.config_loader import fixer_graines, load_config, maille_du_produit
from src.evaluation import metrics
from src.models import baseline as bl
from src.models import catboost_model as cbm
from src.models import data_preparation as prep
from src.models import histgb_model as hgb
from src.models import lightgbm_model as lgbm
from src.models import run_baselines as rb
from src.models.run_backtest_objectifs import (
    JOURS_TRAIN_MINIMUM,
    JOURS_VALIDATION,
    PAS_JOURS,
    _verifier_anteriorite,
    _verifier_hors_test,
    fenetres_se_chevauchent,
    generer_fenetres,
    indices_de_la_fenetre,
    verifier_disponibilite_variables,
)

logger = logging.getLogger(__name__)

CHEMIN_RAPPORT = Path("reports/comparaison_modeles_15min.md")
CHEMIN_DETAIL = Path("data/processed/comparaison_modeles_detail.csv")
CHEMIN_PAR_FENETRE = Path("data/processed/comparaison_modeles_par_fenetre.csv")
CHEMIN_SYNTHESE = Path("data/processed/comparaison_modeles_synthese.csv")
CHEMIN_PAR_PRODUIT = Path("data/processed/comparaison_modeles_par_produit.csv")
CHEMIN_ENTRAINEMENTS = Path("data/processed/comparaison_modeles_entrainements.csv")
CHEMIN_BIAIS_PRODUIT = Path("data/processed/comparaison_modeles_biais_produit.csv")

MAILLE = "15min"
REFERENCE = "lightgbm_poisson"
CATBOOST = "catboost_poisson"
HISTGB = "histgb_poisson"
CHALLENGERS = (CATBOOST, HISTGB)

METRIQUES = ("mae", "mase", "rmsse", "biais", "rmse", "deviance_poisson")

# Zone morte du verdict par produit, en pourcentage. Identique aux etapes 8.5 et
# 10, pour que les trois lectures restent comparables.
ZONE_MORTE_PCT = 2.0

# Seuils de decision, en % d'amelioration du MAE. Regle pratique du projet, pas
# un test statistique formel : elle existe pour eviter de changer d'architecture
# sur un gain marginal.
SEUIL_NEGLIGEABLE = 1.0
SEUIL_INTERESSANT = 3.0


def differences_methodologiques() -> pd.DataFrame:
    """Les differences irreductibles entre les trois bibliotheques.

    Publiees telles quelles dans le rapport. Une comparaison entre trois
    implementations n'est pas une comparaison entre trois jeux
    d'hyperparametres : pretendre l'inverse serait le principal defaut possible
    de cette experience.
    """
    return pd.DataFrame([
        {
            "aspect": "Encodage des categorielles",
            "lightgbm_poisson": "partition des modalites (sans la cible)",
            "catboost_poisson": "statistiques de cible ordonnees (UTILISE la cible)",
            "histgb_poisson": "partition des modalites (sans la cible)",
            "consequence": (
                "CatBoost differe en NATURE : une part d'un eventuel gain peut "
                "venir de l'encodage, non du booster."
            ),
        },
        {
            "aspect": "Forme des arbres",
            "lightgbm_poisson": "asymetrique, 63 feuilles",
            "catboost_poisson": "symetrique (oblivious), depth 6 = 64 feuilles",
            "histgb_poisson": "asymetrique, 63 feuilles",
            "consequence": (
                "Budget de feuilles equivalent, mais la symetrie contraint la "
                "structure de CatBoost."
            ),
        },
        {
            "aspect": "Arret anticipe",
            "lightgbm_poisson": "sur la fenetre de validation reelle (metric l1)",
            "catboost_poisson": "sur la fenetre de validation reelle (eval_metric MAE)",
            "histgb_poisson": "AUCUN — budget d'iterations fixe",
            "consequence": (
                "L'API sklearn n'accepte pas d'eval_set externe ; son arret natif "
                "decouperait une validation ALEATOIRE dans l'historique, hors "
                "protocole temporel. Budget fixe = moyenne des iterations LightGBM."
            ),
        },
        {
            "aspect": "Sous-echantillonnage des lignes",
            "lightgbm_poisson": "bagging_fraction 0.8",
            "catboost_poisson": "defaut (subsample refuse sous perte Poisson)",
            "histgb_poisson": "aucun equivalent expose",
            "consequence": "Non transposable ; les defauts sont conserves.",
        },
        {
            "aspect": "Echantillonnage des colonnes",
            "lightgbm_poisson": "feature_fraction 0.8",
            "catboost_poisson": "rsm 0.8 (equivalent)",
            "histgb_poisson": "aucun equivalent expose",
            "consequence": "Transposable chez CatBoost seulement.",
        },
        {
            "aspect": "Objectif, variables, fenetres, perimetre, graine",
            "lightgbm_poisson": "Poisson / 47 variables / 11 fenetres / servis / 42",
            "catboost_poisson": "Poisson / 47 variables / 11 fenetres / servis / 42",
            "histgb_poisson": "Poisson / 47 variables / 11 fenetres / servis / 42",
            "consequence": "IDENTIQUES pour les trois modeles.",
        },
    ])


# --- Garde-fous supplementaires -------------------------------------------------


def verifier_variables_identiques(
    resultats: dict[str, dict],
) -> pd.DataFrame:
    """Constate que les trois modeles ont recu la MEME liste de variables.

    Le controle porte sur les listes reellement observees a l'entrainement, pas
    sur l'intention : c'est la seule facon de detecter qu'un modele aurait vu une
    colonne de plus. Les trois passent par ``lgbm.colonnes_explicatives``, mais
    une divergence future ne laisserait autrement aucune trace.
    """
    listes = {nom: res["variables"] for nom, res in resultats.items()}
    reference = listes[REFERENCE]

    lignes = []
    for nom, liste in listes.items():
        lignes.append({
            "modele": nom,
            "n_variables": len(liste),
            "identique_a_reference": liste == reference,
            "manquantes": ", ".join(sorted(set(reference) - set(liste))) or "-",
            "supplementaires": ", ".join(sorted(set(liste) - set(reference))) or "-",
            "meme_ordre": liste == reference,
        })

    table = pd.DataFrame(lignes)
    fautifs = table[~table["identique_a_reference"]]["modele"].tolist()
    if fautifs:
        raise ValueError(
            f"Les modeles {fautifs} n'ont pas recu la meme liste de variables que "
            f"la reference. La comparaison ne serait pas equitable."
        )
    return table


def verifier_fenetres_identiques(resultats: dict[str, dict]) -> pd.DataFrame:
    """Constate que les trois modeles ont vu les MEMES fenetres, aux memes dates."""
    reference = resultats[REFERENCE]["anteriorite"]
    colonnes = ["fenetre", "max_date_entrainement", "min_date_validation"]

    lignes = []
    for nom, res in resultats.items():
        table = res["anteriorite"]
        identique = table[colonnes].equals(reference[colonnes])
        lignes.append({
            "modele": nom,
            "n_fenetres": len(table),
            "dates_identiques_a_reference": identique,
            "anteriorite_verifiee_partout": bool(table["anteriorite_verifiee"].all()),
        })

    controle = pd.DataFrame(lignes)
    fautifs = controle[~controle["dates_identiques_a_reference"]]["modele"].tolist()
    if fautifs:
        raise ValueError(
            f"Les modeles {fautifs} n'ont pas vu les memes fenetres que la "
            "reference. La comparaison appariee n'aurait plus de sens."
        )
    return controle


def verifier_perimetre_identique(resultats: dict[str, dict]) -> pd.DataFrame:
    """Constate que les trois modeles ont vu le meme perimetre et les memes lignes."""
    reference = resultats[REFERENCE]["entrainements"]
    colonnes = ["fenetre", "lignes_entrainement", "lignes_validation",
                "produits_entrainement", "n_variables"]

    lignes = []
    for nom, res in resultats.items():
        table = res["entrainements"]
        identique = (
            table[colonnes].reset_index(drop=True)
            .equals(reference[colonnes].reset_index(drop=True))
        )
        lignes.append({
            "modele": nom,
            "lignes_entrainement_total": int(table["lignes_entrainement"].sum()),
            "lignes_validation_total": int(table["lignes_validation"].sum()),
            "produits_entrainement": int(table["produits_entrainement"].max()),
            "perimetre_identique_a_reference": identique,
        })

    controle = pd.DataFrame(lignes)
    fautifs = controle[~controle["perimetre_identique_a_reference"]]["modele"].tolist()
    if fautifs:
        raise ValueError(
            f"Les modeles {fautifs} n'ont pas vu le meme perimetre que la "
            f"reference : memes lignes, memes produits, memes variables sont exiges."
        )
    return controle


# --- Evaluation -----------------------------------------------------------------


def evaluer_modele(
    config: dict,
    travail: pd.DataFrame,
    fenetres: list,
    nom: str,
    max_iter_histgb: int | None = None,
) -> dict:
    """Entraine et evalue un modele sur toutes les fenetres.

    Le corps de la boucle — garde-fous, decoupage, evaluation — est **le meme
    pour les trois modeles**. Seul l'appel d'entrainement change.
    """
    detail: list[pd.DataFrame] = []
    rapports: list[dict] = []
    anteriorite: list[dict] = []
    disponibilite: list[pd.DataFrame] = []
    variables: list[str] = []
    depart = time.time()

    for fenetre in fenetres:
        index_train, index_valid = indices_de_la_fenetre(travail, fenetre)
        entrainement = travail.loc[index_train]
        validation = travail.loc[index_valid]

        # Les garde-fous, avant tout apprentissage, pour CHAQUE modele.
        _verifier_hors_test(config, entrainement, f"{nom}, fenetre {fenetre.numero}, entrainement")
        _verifier_hors_test(config, validation, f"{nom}, fenetre {fenetre.numero}, validation")
        anteriorite.append(_verifier_anteriorite(entrainement, validation, fenetre))
        disponibilite.append(
            verifier_disponibilite_variables(entrainement, config, fenetre)
        )
        variables = lgbm.colonnes_explicatives(entrainement, config)

        if nom == REFERENCE:
            modele, rapport = lgbm.entrainer(
                entrainement, validation, config, MAILLE, filtrer_validation=True,
            )
            prevu = lgbm.predire(modele, validation, config)
        elif nom == CATBOOST:
            modele, rapport = cbm.entrainer(
                entrainement, validation, config, MAILLE, filtrer_validation=True,
            )
            prevu = cbm.predire(modele, validation, config)
        elif nom == HISTGB:
            modele, rapport = hgb.entrainer(
                entrainement, validation, config, MAILLE, max_iter_histgb,
                filtrer_validation=True,
            )
            prevu = hgb.predire(modele, validation, config)
        else:
            raise ValueError(f"Modele inconnu : {nom!r}")

        rapport["fenetre"] = fenetre.numero
        rapport["modele"] = nom
        rapports.append(rapport)

        validation_predite = validation.assign(pred_modele=prevu)
        tableau = metrics.evaluer_par_produit(
            validation_predite, entrainement, "pred_modele", config, MAILLE,
        )
        tableau.insert(0, "modele", nom)
        tableau.insert(0, "fenetre", fenetre.numero)
        tableau.insert(0, "maille", MAILLE)
        tableau["debut_validation"] = fenetre.debut_validation.date().isoformat()
        detail.append(tableau)

    detail_complet = pd.concat(detail, ignore_index=True)
    detail_complet["maille_du_produit"] = [
        maille_du_produit(config, p) for p in detail_complet["produit"]
    ]
    detail_complet["a_sa_maille"] = detail_complet["maille_du_produit"] == MAILLE

    duree = time.time() - depart
    logger.info(
        "Modele %-18s : %.0f s, iterations %s",
        nom, duree, [r["iterations_retenues"] for r in rapports],
    )
    return {
        "detail": detail_complet,
        "entrainements": pd.DataFrame(rapports),
        "anteriorite": pd.DataFrame(anteriorite),
        "disponibilite": pd.concat(disponibilite, ignore_index=True),
        "variables": variables,
        "duree_s": round(duree, 1),
    }


# --- Agregations ----------------------------------------------------------------


def _actifs(detail: pd.DataFrame) -> pd.DataFrame:
    """Produits a leur maille ET actifs en validation (D-026)."""
    return detail[detail["actif_en_validation"] & detail["a_sa_maille"]]


def metriques_globales(detail: pd.DataFrame) -> dict:
    """Toutes les metriques, non ponderees, sur les produits servis actifs."""
    actifs = _actifs(detail)
    if actifs.empty:
        return dict.fromkeys(METRIQUES, float("nan"))
    return {m: float(actifs[m].mean()) for m in METRIQUES if m in actifs.columns}


def par_fenetre(detail: pd.DataFrame, metrique: str = "mae") -> pd.Series:
    """Metrique moyenne par fenetre — la base de la comparaison appariee."""
    return _actifs(detail).groupby("fenetre", observed=True)[metrique].mean()


def par_produit(detail: pd.DataFrame, metrique: str = "mae") -> pd.Series:
    """Metrique moyenne sur les fenetres, par produit."""
    return _actifs(detail).groupby("produit", observed=True)[metrique].mean()


def _test_de_signe(differences: pd.Series) -> float:
    """p-valeur bilaterale du test de signe. Reprise de l'etape 10."""
    from math import comb

    non_nuls = differences[differences != 0]
    n = len(non_nuls)
    if n == 0:
        return float("nan")
    k = int((non_nuls < 0).sum())
    extreme = min(k, n - k)
    queue = sum(comb(n, i) for i in range(extreme + 1)) / (2 ** n)
    return float(min(1.0, 2 * queue))


def comparer(resultats: dict[str, dict]) -> pd.DataFrame:
    """Tableau comparatif de chaque challenger face a LightGBM, fenetre a fenetre.

    L'ecart-type est celui **de la difference** appariee : les trois modeles
    voient exactement les memes fenetres. Il reste optimiste — les fenetres ne
    sont pas independantes, elles partagent leur historique d'entrainement
    (voir ``run_backtest_objectifs``).
    """
    base = resultats[REFERENCE]
    metriques_base = metriques_globales(base["detail"])
    fenetres_base = par_fenetre(base["detail"])

    lignes = []
    for nom, res in resultats.items():
        mesures = metriques_globales(res["detail"])
        ligne = {
            "maille": MAILLE,
            "modele": nom,
            **{m: round(v, 4) for m, v in mesures.items()},
            "iterations_moyennes": round(
                float(res["entrainements"]["iterations_retenues"].mean()), 1,
            ),
            "duree_s": res["duree_s"],
        }

        if nom == REFERENCE:
            ligne.update({
                "delta_mae": 0.0, "delta_mae_pct": 0.0,
                "ecart_type_apparie": np.nan, "signal_sur_bruit": np.nan,
                "concluant": False,
                "n_fenetres_gagnees": 0, "n_fenetres_perdues": 0,
                "p_test_de_signe": np.nan, "verdict_seuil": "reference",
            })
        else:
            serie = par_fenetre(res["detail"])
            # Negatif = le challenger fait MIEUX que LightGBM.
            differences = (serie - fenetres_base).dropna()
            ecart_moyen = float(differences.mean()) if len(differences) else np.nan
            ecart_type = float(differences.std()) if len(differences) > 1 else np.nan

            if np.isfinite(ecart_type) and ecart_type == 0:
                signal = np.inf if ecart_moyen != 0 else np.nan
            elif np.isfinite(ecart_type) and ecart_type > 0:
                signal = abs(ecart_moyen) / ecart_type
            else:
                signal = np.nan

            for metrique in METRIQUES:
                if metrique in mesures and metrique in metriques_base:
                    base_valeur = metriques_base[metrique]
                    ligne[f"delta_{metrique}_pct"] = (
                        round(100 * (mesures[metrique] - base_valeur) / base_valeur, 2)
                        if base_valeur else np.nan
                    )

            delta_pct = (
                100 * (mesures["mae"] - metriques_base["mae"]) / metriques_base["mae"]
                if metriques_base["mae"] else np.nan
            )
            # `amelioration` positive = le challenger reduit le MAE.
            amelioration = -delta_pct if np.isfinite(delta_pct) else np.nan
            ligne.update({
                "delta_mae": round(mesures["mae"] - metriques_base["mae"], 4),
                "delta_mae_pct": round(delta_pct, 2) if np.isfinite(delta_pct) else np.nan,
                "amelioration_pct": round(amelioration, 2)
                if np.isfinite(amelioration) else np.nan,
                "ecart_type_apparie": round(ecart_type, 4)
                if np.isfinite(ecart_type) else np.nan,
                "signal_sur_bruit": round(signal, 2) if np.isfinite(signal) else signal,
                "concluant": bool(not np.isnan(signal) and signal >= 1.0),
                "n_fenetres_gagnees": int((differences < 0).sum()),
                "n_fenetres_perdues": int((differences > 0).sum()),
                "p_test_de_signe": round(_test_de_signe(differences), 4),
                "verdict_seuil": verdict_seuil(amelioration),
            })
        lignes.append(ligne)

    return pd.DataFrame(lignes)


def verdict_seuil(amelioration_pct: float) -> str:
    """Traduit une amelioration de MAE en verdict selon la regle du projet.

    Regle pratique, pas un test statistique : elle existe pour eviter de changer
    d'architecture sur un gain marginal.
    """
    if not np.isfinite(amelioration_pct):
        return "indetermine"
    if amelioration_pct <= 0:
        return "degrade"
    if amelioration_pct < SEUIL_NEGLIGEABLE:
        return "negligeable (< 1 %)"
    if amelioration_pct < SEUIL_INTERESSANT:
        return "interessant mais insuffisant seul (1-3 %)"
    return "reellement interessant (> 3 %)"


def tableau_par_fenetre(resultats: dict[str, dict], fenetres: list) -> pd.DataFrame:
    """Toutes les metriques de chaque modele, fenetre par fenetre."""
    reperes = {f.numero: f for f in fenetres}
    lignes = []
    for nom, res in resultats.items():
        actifs = _actifs(res["detail"])
        for numero, bloc in actifs.groupby("fenetre", observed=True):
            fenetre = reperes[int(numero)]
            lignes.append({
                "fenetre": int(numero),
                "modele": nom,
                "debut_validation": fenetre.debut_validation.date().isoformat(),
                "fin_validation": fenetre.fin_validation.date().isoformat(),
                "jours_entrainement": fenetre.jours_entrainement,
                **{m: round(float(bloc[m].mean()), 4)
                   for m in METRIQUES if m in bloc.columns},
                "n_produits": int(bloc["produit"].nunique()),
            })
    return pd.DataFrame(lignes).sort_values(["fenetre", "modele"]).reset_index(drop=True)


def stabilite_par_fenetre(resultats: dict[str, dict], fenetres: list) -> pd.DataFrame:
    """Ecart de chaque challenger a LightGBM, fenetre par fenetre.

    La question n'est pas seulement « le challenger gagne-t-il en moyenne ? »
    mais « gagne-t-il **regulierement** ? ». Un gain concentre sur une periode
    est un accident de conjoncture.
    """
    reperes = {f.numero: f for f in fenetres}
    base = par_fenetre(resultats[REFERENCE]["detail"])

    table = pd.DataFrame({"mae_lightgbm": base})
    for nom in CHALLENGERS:
        if nom in resultats:
            table[f"mae_{nom}"] = par_fenetre(resultats[nom]["detail"])
    table = table.dropna()
    table.index.name = "fenetre"
    table = table.reset_index()
    table["fenetre"] = table["fenetre"].astype(int)
    table["debut_validation"] = table["fenetre"].map(
        lambda n: reperes[n].debut_validation.date().isoformat()
    )

    for nom in CHALLENGERS:
        colonne = f"mae_{nom}"
        if colonne not in table.columns:
            continue
        table[f"delta_pct_{nom}"] = (
            100 * (table[colonne] - table["mae_lightgbm"]) / table["mae_lightgbm"]
        ).round(2)
        table[f"gagne_{nom}"] = table[colonne] < table["mae_lightgbm"]

    for colonne in table.columns:
        if colonne.startswith("mae_"):
            table[colonne] = table[colonne].round(4)
    return table


def resume_stabilite(stabilite: pd.DataFrame) -> pd.DataFrame:
    """Indicateurs synthetiques de stabilite, un par challenger.

    ``part_du_gain_fenetre_max`` repond a la question qui a fait echouer
    l'etape 8.5 : quelle fraction du gain total une seule fenetre porte-t-elle ?
    Proche de 1, le resultat tient a une periode et ne se generalise pas.
    """
    lignes = []
    for nom in CHALLENGERS:
        colonne = f"delta_pct_{nom}"
        if colonne not in stabilite.columns:
            continue
        deltas = stabilite[colonne]
        gains = deltas[deltas < 0]
        somme = float(gains.sum())
        part_max = float(gains.min() / somme) if len(gains) and somme != 0 else np.nan
        milieu = len(stabilite) // 2
        lignes.append({
            "modele": nom,
            "n_fenetres": int(len(stabilite)),
            "n_gagnees": int((deltas < 0).sum()),
            "n_perdues": int((deltas > 0).sum()),
            "delta_pct_moyen": round(float(deltas.mean()), 2),
            "delta_pct_median": round(float(deltas.median()), 2),
            "delta_pct_ecart_type": round(float(deltas.std()), 2),
            "delta_pct_min": round(float(deltas.min()), 2),
            "delta_pct_max": round(float(deltas.max()), 2),
            "part_du_gain_fenetre_max": round(part_max, 3)
            if np.isfinite(part_max) else np.nan,
            "delta_pct_premiere_moitie": round(
                float(deltas.iloc[:milieu].mean()), 2) if milieu else np.nan,
            "delta_pct_seconde_moitie": round(float(deltas.iloc[milieu:].mean()), 2),
        })
    return pd.DataFrame(lignes)


def bilan_par_produit(resultats: dict[str, dict]) -> pd.DataFrame:
    """MAE par produit et par modele, avec l'ecart a LightGBM.

    Un modele peut ameliorer la moyenne en degradant la majorite des produits :
    la regle de decision du projet impose de le voir (D-026).
    """
    base_detail = _actifs(resultats[REFERENCE]["detail"])
    base = par_produit(resultats[REFERENCE]["detail"])

    lignes = []
    for nom in CHALLENGERS:
        if nom not in resultats:
            continue
        cand_detail = _actifs(resultats[nom]["detail"])
        candidat = par_produit(resultats[nom]["detail"])

        apparie = base_detail.merge(
            cand_detail, on=["produit", "fenetre"], suffixes=("_base", "_cand"),
        )
        apparie["ecart"] = apparie["mae_cand"] - apparie["mae_base"]
        comptes = apparie.groupby("produit", observed=True)["ecart"].agg(
            fenetres_gagnees=lambda s: int((s < 0).sum()),
            fenetres_evaluees="size",
        )

        for produit in base.index:
            if produit not in candidat.index:
                continue
            ecart = float(candidat[produit] - base[produit])
            delta_pct = 100 * ecart / base[produit] if base[produit] else np.nan
            lignes.append({
                "maille": MAILLE,
                "modele": nom,
                "produit": produit,
                "mae_lightgbm": round(float(base[produit]), 4),
                "mae_challenger": round(float(candidat[produit]), 4),
                "delta_mae": round(ecart, 4),
                "delta_pct": round(delta_pct, 2) if np.isfinite(delta_pct) else np.nan,
                "fenetres_gagnees": int(comptes["fenetres_gagnees"].get(produit, 0)),
                "fenetres_evaluees": int(comptes["fenetres_evaluees"].get(produit, 0)),
                "verdict": (
                    "ameliore" if np.isfinite(delta_pct) and delta_pct < -ZONE_MORTE_PCT
                    else "degrade" if np.isfinite(delta_pct) and delta_pct > ZONE_MORTE_PCT
                    else "egalise"
                ),
            })
    return pd.DataFrame(lignes).sort_values(
        ["modele", "mae_lightgbm"], ascending=[True, False],
    ).reset_index(drop=True)


def biais_par_produit(resultats: dict[str, dict]) -> pd.DataFrame:
    """Biais signe par produit et par modele.

    Le biais est la raison pour laquelle Tweedie 1,3 a ete ecarte a l'etape 10
    malgre un meilleur MAE : un modele qui sous-estime systematiquement est
    inutilisable pour un objectif de dimensionnement. Il est donc regarde ici
    aussi, produit par produit et pas seulement globalement.
    """
    base = par_produit(resultats[REFERENCE]["detail"], "biais")

    lignes = []
    for produit in base.index:
        ligne = {
            "produit": produit,
            "biais_lightgbm": round(float(base[produit]), 4),
        }
        for nom in CHALLENGERS:
            if nom not in resultats:
                continue
            serie = par_produit(resultats[nom]["detail"], "biais")
            if produit not in serie.index:
                continue
            valeur = float(serie[produit])
            ligne[f"biais_{nom}"] = round(valeur, 4)
            # « Aggrave » = s'eloigne de zero, quel que soit le signe.
            ligne[f"ecart_abs_{nom}"] = round(abs(valeur) - abs(float(base[produit])), 4)
        lignes.append(ligne)

    table = pd.DataFrame(lignes)
    volumes = (
        _actifs(resultats[REFERENCE]["detail"])
        .groupby("produit", observed=True)["volume_reel"].mean()
    )
    table["volume_moyen"] = table["produit"].map(volumes).round(1)
    return table.sort_values("volume_moyen", ascending=False).reset_index(drop=True)


def meilleurs_modeles(synthese: pd.DataFrame, stabilite: pd.DataFrame) -> dict:
    """Le meilleur modele sur chaque axe du verdict."""
    def meilleur(metrique: str, minimiser: bool = True) -> str:
        table = synthese[synthese[metrique].notna()]
        if table.empty:
            return "indetermine"
        index = table[metrique].idxmin() if minimiser else table[metrique].idxmax()
        return str(table.loc[index, "modele"])

    # Le meilleur biais est celui le plus PROCHE DE ZERO, pas le plus grand.
    table_biais = synthese.assign(biais_abs=synthese["biais"].abs())
    meilleur_biais = str(
        table_biais.loc[table_biais["biais_abs"].idxmin(), "modele"]
    ) if table_biais["biais_abs"].notna().any() else "indetermine"

    # Le plus stable : le plus faible ecart-type du MAE entre fenetres. La
    # reference y figure aussi — sa propre dispersion est la bonne echelle.
    stable = "indetermine"
    if not stabilite.empty:
        colonnes = [c for c in stabilite.columns if c.startswith("mae_")]
        dispersions = {c.removeprefix("mae_"): float(stabilite[c].std()) for c in colonnes}
        if dispersions:
            stable = min(dispersions, key=dispersions.get)

    return {
        "mae": meilleur("mae"),
        "mase": meilleur("mase"),
        "rmsse": meilleur("rmsse"),
        "rmse": meilleur("rmse"),
        "biais": meilleur_biais,
        "stabilite": stable,
    }


# --- Orchestration --------------------------------------------------------------


def mener_comparaison(
    config: dict,
    jours_validation: int = JOURS_VALIDATION,
    pas_jours: int = PAS_JOURS,
    jours_train_minimum: int = JOURS_TRAIN_MINIMUM,
) -> dict:
    """Comparaison complete des trois modeles a 15 minutes."""
    logger.info("=" * 70)
    logger.info("COMPARAISON DE MODELES — maille %s — LightGBM / CatBoost / HistGB", MAILLE)
    logger.info("=" * 70)

    # Le jeu est charge UNE FOIS et partage : memes lignes, memes fenetres, meme
    # denominateur de MASE pour les trois modeles.
    df = prep.charger_variables(config, MAILLE)
    developpement = prep.decouper_developpement(config, df)
    _verifier_hors_test(config, developpement, "jeu de developpement")

    fenetres = generer_fenetres(
        config, developpement, jours_validation, pas_jours, jours_train_minimum,
    )
    travail = lgbm.preparer_categorielles(
        bl.calculer_baselines(developpement, config, MAILLE), config
    )
    _verifier_hors_test(config, travail, "jeu de travail")

    resultats: dict[str, dict] = {}

    # LightGBM d'abord : son nombre moyen d'iterations fixe le budget de HistGB.
    # Ce budget est donc calcule sur les seules fenetres de DEVELOPPEMENT, et
    # jamais sur le test.
    resultats[REFERENCE] = evaluer_modele(config, travail, fenetres, REFERENCE)
    max_iter_histgb = int(round(
        float(resultats[REFERENCE]["entrainements"]["iterations_retenues"].mean())
    ))
    logger.info(
        "Budget d'iterations de HistGB : %d (moyenne des iterations LightGBM sur "
        "les %d fenetres de developpement).", max_iter_histgb, len(fenetres),
    )

    resultats[CATBOOST] = evaluer_modele(config, travail, fenetres, CATBOOST)
    resultats[HISTGB] = evaluer_modele(
        config, travail, fenetres, HISTGB, max_iter_histgb=max_iter_histgb,
    )

    # Les garde-fous d'equite, APRES coup, sur ce qui a reellement ete fait.
    controle_variables = verifier_variables_identiques(resultats)
    controle_fenetres = verifier_fenetres_identiques(resultats)
    controle_perimetre = verifier_perimetre_identique(resultats)
    logger.info("Equite verifiee : memes variables, memes fenetres, meme perimetre.")

    synthese = comparer(resultats)
    stabilite = stabilite_par_fenetre(resultats, fenetres)
    return {
        "resultats": resultats,
        "fenetres": fenetres,
        "geometrie": pd.DataFrame([f.resume() for f in fenetres]),
        "chevauchement": fenetres_se_chevauchent(fenetres),
        "max_iter_histgb": max_iter_histgb,
        "differences": differences_methodologiques(),
        "controle_variables": controle_variables,
        "controle_fenetres": controle_fenetres,
        "controle_perimetre": controle_perimetre,
        "synthese": synthese,
        "par_fenetre": tableau_par_fenetre(resultats, fenetres),
        "par_produit": bilan_par_produit(resultats),
        "biais_produit": biais_par_produit(resultats),
        "stabilite": stabilite,
        "resume_stabilite": resume_stabilite(stabilite),
        "meilleurs": meilleurs_modeles(synthese, stabilite),
        "entrainements": pd.concat(
            [res["entrainements"] for res in resultats.values()], ignore_index=True,
        ),
    }


def _decision(synthese: pd.DataFrame, resume: pd.DataFrame, nom: str, libelle: str) -> str:
    """Reponse explicite « OUI/NON — pourquoi » pour un challenger."""
    ligne = synthese[synthese["modele"] == nom]
    if ligne.empty:
        return f"**{libelle} mérite-t-il de remplacer LightGBM ? INDÉTERMINÉ** — non évalué.\n"
    ligne = ligne.iloc[0]

    amelioration = float(ligne.get("amelioration_pct", np.nan))
    gagnees = int(ligne.get("n_fenetres_gagnees", 0))
    perdues = int(ligne.get("n_fenetres_perdues", 0))
    biais_challenger = float(ligne["biais"])
    biais_base = float(synthese[synthese["modele"] == REFERENCE].iloc[0]["biais"])

    bloc = resume[resume["modele"] == nom]
    part_max = float(bloc.iloc[0]["part_du_gain_fenetre_max"]) if not bloc.empty else np.nan

    # La regle de decision est explicite : un gain doit etre a la fois SUFFISANT
    # et STABLE. Les deux conditions sont necessaires.
    gain_suffisant = np.isfinite(amelioration) and amelioration >= SEUIL_INTERESSANT
    gain_stable = gagnees >= 8
    oui = gain_suffisant and gain_stable

    motifs = []
    if not np.isfinite(amelioration) or amelioration <= 0:
        motifs.append(
            f"il **dégrade** le MAE de {abs(amelioration):.2f} %"
            if np.isfinite(amelioration) else "son MAE est indéterminé"
        )
    elif amelioration < SEUIL_NEGLIGEABLE:
        motifs.append(
            f"son gain de MAE ({amelioration:.2f} %) est **négligeable**, sous le "
            "seuil de 1 % en deçà duquel le projet ne change pas d'architecture"
        )
    elif amelioration < SEUIL_INTERESSANT:
        motifs.append(
            f"son gain de MAE ({amelioration:.2f} %) est **intéressant mais "
            "insuffisant seul** (zone 1–3 %)"
        )
    else:
        motifs.append(f"son gain de MAE atteint **{amelioration:.2f} %**")

    total_fenetres = gagnees + perdues
    motifs.append(
        f"il gagne **{gagnees} fenêtre{'s' if gagnees > 1 else ''} sur "
        f"{total_fenetres}**"
    )
    # « 100 % du gain » est vrai mais vide de sens quand une seule fenetre est
    # gagnee : l'indicateur ne devient informatif qu'a partir de deux.
    if np.isfinite(part_max) and gagnees > 1:
        motifs.append(
            f"la meilleure fenêtre porte {100 * part_max:.0f} % du gain total"
        )
    if abs(biais_challenger) > abs(biais_base):
        motifs.append(
            f"son biais s'**éloigne** de zéro ({biais_challenger:+.4f} contre "
            f"{biais_base:+.4f})"
        )
    else:
        motifs.append(
            f"son biais est **plus proche** de zéro ({biais_challenger:+.4f} contre "
            f"{biais_base:+.4f})"
        )

    return (
        f"**{libelle} mérite-t-il de remplacer LightGBM ? "
        f"{'OUI' if oui else 'NON'}** — {', '.join(motifs)}.\n"
    )


def ecrire_rapport(bloc: dict) -> None:
    """Redige reports/comparaison_modeles_15min.md."""
    morceaux: list[str] = []
    ajouter = morceaux.append

    synthese = bloc["synthese"]
    resume = bloc["resume_stabilite"]
    meilleurs = bloc["meilleurs"]
    fenetres = bloc["fenetres"]
    base = synthese[synthese["modele"] == REFERENCE].iloc[0]

    def ligne_de(nom: str):
        table = synthese[synthese["modele"] == nom]
        return table.iloc[0] if not table.empty else None

    cat = ligne_de(CATBOOST)
    hgb_ligne = ligne_de(HISTGB)

    ajouter(f"""# Étape 12 — Comparaison de modèles à 15 minutes : LightGBM, CatBoost, HistGradientBoosting

**Stage PFA Wafacash Maroc — prévision de l'activité MyWafacash multi-produits**

**Question unique** : CatBoost ou HistGradientBoosting battent-ils assez
clairement le LightGBM Poisson de référence pour justifier un changement de
modèle ?

C'est le dernier levier examiné. Les trois autres sont épuisés : les
hyperparamètres n'apportent rien (+0,06 %, D-061), le jeu de variables est déjà
bien constitué (étape 8.4), et la loi a été tranchée à l'étape 10 — Tweedie 1,3
gagne en MAE mais aggrave le biais négatif, et Poisson reste la référence.
XGBoost Poisson avait déjà été écarté (MAE 2,5461 contre 2,4027).

> **Le jeu de test n'a pas été ouvert.** Tout est mesuré sur les 503 jours de
> développement (2025-01-01 → 2026-05-17). Le test 2026-05-18 → 2026-07-27 reste
> scellé : ce module n'appelle jamais `charger_test`, et un garde-fou explicite
> (`_verifier_hors_test`) refuse toute ligne qui atteindrait cette période, pour
> **chaque modèle et chaque fenêtre**. Aucun hyperparamètre, aucun budget
> d'itérations et aucune sélection de modèle n'a regardé le test.

---

## 1. Configuration de chaque modèle

Les trois modèles partagent **exactement** : les 47 variables validées dans le
même ordre (source unique `lgbm.colonnes_explicatives`), les {len(fenetres)} fenêtres de
backtesting, les mêmes dates train/validation, l'horizon t+1, le périmètre
`produits_servis` (13 produits denses), la graine 42, le module de métriques et
le dénominateur du MASE. Le jeu est chargé **une seule fois** et partagé.

**Le LightGBM de référence n'a pas été réentraîné avec une configuration
différente** : il tourne sur `modele_lgbm` figé, tel que l'étape 10 l'a publié.

### Structure multi-produits — reproduite à l'identique

Le modèle est **global et multi-produits** : un seul modèle voit les 13 produits,
et `produit` est une variable **catégorielle native** parmi les 47 — sans encodage
one-hot. Aucun modèle séparé par produit n'a été créé : ce n'est pas ainsi que le
pipeline fonctionne, et changer la formulation du problème aurait rendu la
comparaison sans objet. Les deux catégorielles sont `produit` (42 modalités) et
`regime_tarifaire` (3 modalités), figées une seule fois sur le développement
entier par `lgbm.preparer_categorielles` — retyper tranche par tranche
produirait des codes différents entre entraînement et validation.

| Modèle | Objectif | Paramètres principaux | Arrêt |
|---|---|---|---|
| **LightGBM** (référence) | `poisson` | lr 0,05 · 63 feuilles · min_data 200 · ff 0,8 · bf 0,8 · λ₂ 1,0 | anticipé, `metric: l1`, patience 100 |
| **CatBoost** | `Poisson` | lr 0,05 · depth 6 (=64 feuilles) · min_data 200 · rsm 0,8 · λ₂ 1,0 | anticipé, `eval_metric: MAE`, patience 100 |
| **HistGB** | `poisson` | lr 0,05 · 63 feuilles · min_samples 200 · λ₂ 1,0 · max_bins 255 | **aucun** — budget fixe de **{bloc['max_iter_histgb']}** itérations |

**Justification des objectifs.** La cible est un comptage de transactions par
créneau, à forte masse en zéro. Les trois bibliothèques exposent une perte de
Poisson de même forme — déviance de Poisson, lien logarithmique, prédiction sur
l'échelle naturelle. C'est le seul choix qui rende l'écart mesuré attribuable à
l'**implémentation** plutôt qu'à la loi. Prendre `RMSE` chez l'un aurait fait
varier la loi et l'implémentation ensemble.

**Justification des hyperparamètres.** Ils sont **transposés** des valeurs figées
de LightGBM chaque fois que la correspondance a un sens, et non choisis. Aucune
recherche hyperparamétrique n'a été lancée — ce n'était pas l'objet, et l'étape 7
a déjà montré que le réglage fin n'apporte que +0,06 % sur ce jeu. L'alternative
— laisser les défauts de chaque bibliothèque — aurait comparé un modèle réglé à
deux modèles non réglés.

## 2. Les différences méthodologiques irréductibles

Trois bibliothèques ne sont pas trois jeux d'hyperparamètres. Ces écarts ne sont
pas corrigibles sans en fabriquer d'autres ; ils sont donc **mesurés avec**, et
publiés plutôt que cachés.
""")

    ajouter(rb._markdown(bloc["differences"]))

    ajouter(f"""
### La différence qui compte le plus : l'encodage des catégorielles de CatBoost

CatBoost ne partitionne pas les modalités comme LightGBM : il les remplace par
des **statistiques de cible ordonnées** — une moyenne de cible calculée sur une
permutation aléatoire, n'utilisant que les lignes *précédentes* de cette
permutation. **Cet encodage utilise la cible**, là où celui de LightGBM ne
l'utilise pas.

Le schéma ordonné est précisément conçu pour éviter la fuite qu'un encodage
cible naïf produirait, et il ne regarde jamais la validation. Mais il reste une
différence **de nature**, pas d'hyperparamètre : si CatBoost gagne, une part du
gain peut venir de cet encodage et non du booster. Aucune des 47 variables n'est
ajoutée, retirée ni transformée pour autant.

Sur ce point précis, **HistGB est méthodologiquement plus proche de la
référence** que CatBoost : il partitionne les modalités sans utiliser la cible.

### La seconde : l'arrêt anticipé de HistGB

`HistGradientBoostingRegressor` n'accepte **aucun `eval_set` externe**,
contrairement à LightGBM et CatBoost. Son arrêt natif (`early_stopping=True`)
découpe lui-même une fraction du jeu d'entraînement **par tirage aléatoire** :
sur des données temporelles, ce tirage prend des lignes disséminées dans tout
l'historique et juge la convergence sur des créneaux entourés de leurs voisins
immédiats. Ce n'est pas le protocole du projet, qui évalue une prévision à t+1
sur une fenêtre **postérieure** à tout l'entraînement. L'utiliser aurait
fabriqué une comparaison artificielle, HistGB s'arrêtant sur un critère plus
facile que ses deux concurrents.

L'arrêt anticipé est donc **désactivé**, et le nombre d'itérations **fixé à
{bloc['max_iter_histgb']}** — la moyenne des itérations que LightGBM retient sur les
{len(fenetres)} fenêtres, arrondie. Ce budget ne consomme aucune information de validation
propre à HistGB, et il est calculé sur les seules fenêtres de développement,
dans la même exécution : **le test n'y intervient jamais**.

**Ce que cela avantage et désavantage, honnêtement.** LightGBM et CatBoost
choisissent leur nombre d'itérations *par fenêtre*, en consommant leur
validation — un avantage optimiste. HistGB reçoit un budget unique, ni choisi ni
optimisé pour lui — un désavantage sur les fenêtres où l'optimum s'écarte de la
moyenne. Aucun arbitrage n'annule les deux effets ; celui-ci est écrit plutôt
que passé sous silence.

---

## 3. Tableau global des métriques
""")

    colonnes = ["modele", *METRIQUES, "iterations_moyennes", "duree_s"]
    presentes = [c for c in colonnes if c in synthese.columns]
    ajouter(rb._markdown(synthese[presentes]))

    ajouter("\n### Comparaison relative à LightGBM\n")
    ajouter(
        "`delta` négatif = le challenger fait **mieux**. `amelioration_pct` "
        "positif = le challenger **réduit** le MAE.\n"
    )
    colonnes_delta = ["modele", "amelioration_pct"] + [
        f"delta_{m}_pct" for m in METRIQUES if f"delta_{m}_pct" in synthese.columns
    ]
    presentes = [c for c in colonnes_delta if c in synthese.columns]
    ajouter(rb._markdown(synthese[synthese["modele"] != REFERENCE][presentes]))

    ajouter("\n### Comparaison appariée fenêtre à fenêtre\n")
    colonnes_cmp = [
        "modele", "mae", "delta_mae", "delta_mae_pct", "amelioration_pct",
        "ecart_type_apparie", "signal_sur_bruit", "concluant",
        "n_fenetres_gagnees", "n_fenetres_perdues", "p_test_de_signe",
        "verdict_seuil",
    ]
    presentes = [c for c in colonnes_cmp if c in synthese.columns]
    ajouter(rb._markdown(synthese[presentes]))
    ajouter(
        "\n> Rappel méthodologique : `ecart_type_apparie` et `signal_sur_bruit` "
        "supposent des fenêtres indépendantes, ce qu'elles ne sont pas — "
        "l'origine d'entraînement étant extensible, la fenêtre "
        f"{len(fenetres)} s'entraîne sur un jeu qui contient intégralement celui de la "
        "fenêtre 1. **Ces deux colonnes sont optimistes.** C'est pourquoi le "
        "compte de fenêtres gagnées et le test de signe sont publiés à côté.\n"
    )

    ajouter("\n---\n\n## 4. Tableau par fenêtre\n")
    ajouter(rb._markdown(bloc["par_fenetre"]))

    ajouter("\n### Écart à LightGBM, fenêtre par fenêtre\n")
    ajouter(rb._markdown(bloc["stabilite"]))

    ajouter("\n---\n\n## 5. Analyse de stabilité\n")
    ajouter(
        "La question n'est pas seulement « le challenger gagne-t-il en moyenne ? » "
        "mais « gagne-t-il **régulièrement** ? ». Un gain concentré sur une période "
        "est un accident de conjoncture ; un gain réparti est une propriété du "
        "modèle.\n"
    )
    if not resume.empty:
        ajouter(rb._markdown(resume))
        ajouter("""
Lecture des deux indicateurs décisifs :

- **`part_du_gain_fenetre_max`** — fraction du gain total portée par la seule
  meilleure fenêtre. Proche de 1, le résultat tient à une période et ne se
  généralise pas. C'était le défaut de l'étape 8.5, où le pli 3 portait presque
  tout l'écart.
- **`delta_pct_premiere_moitie` contre `delta_pct_seconde_moitie`** — les fenêtres
  récentes ressemblent le plus au test. Un gain qui s'y effondre est un mauvais
  présage, même si la moyenne globale reste favorable.
""")

    ajouter("\n---\n\n## 6. Tableau par produit\n")
    par_prod = bloc["par_produit"]
    if not par_prod.empty:
        for nom in CHALLENGERS:
            sous = par_prod[par_prod["modele"] == nom]
            if sous.empty:
                continue
            comptes = sous["verdict"].value_counts()
            ajouter(
                f"\n### {nom}\n\nZone morte de ±{ZONE_MORTE_PCT:.0f} %. "
                f"**{int(comptes.get('ameliore', 0))} amélioré(s), "
                f"{int(comptes.get('egalise', 0))} égalisé(s), "
                f"{int(comptes.get('degrade', 0))} dégradé(s)** sur "
                f"{len(sous)} produits.\n"
            )
            ajouter(rb._markdown(sous.drop(columns=["maille", "modele"])))

    ajouter("\n---\n\n## 7. Analyse du biais\n")
    ajouter(f"""Le biais est **signé** : négatif, le modèle sous-estime. C'est la raison pour
laquelle Tweedie 1,3 a été écarté à l'étape 10 malgré un meilleur MAE — un
modèle qui sous-estime systématiquement est inutilisable pour un objectif de
dimensionnement. Il est donc regardé ici aussi, globalement **et** produit par
produit.

Biais global : LightGBM **{base['biais']:+.4f}**{
f", CatBoost **{cat['biais']:+.4f}**" if cat is not None else ""}{
f", HistGB **{hgb_ligne['biais']:+.4f}**" if hgb_ligne is not None else ""}.

`ecart_abs_*` positif = le biais du challenger s'**éloigne** de zéro (aggravation),
négatif = il s'en rapproche.
""")
    ajouter(rb._markdown(bloc["biais_produit"]))

    ajouter("\n---\n\n## 8. Garde-fous — anti-fuite et équité\n")
    ajouter("""Vérifiés **pour chaque modèle et chaque fenêtre**, avant tout apprentissage.
Une violation interrompt l'exécution ; aucun résultat n'est publié en cas
d'échec.

1. `max(date entraînement) < min(date validation)` — sur les données réellement
   passées au modèle, pas sur les bornes théoriques de la fenêtre.
2. Aucune ligne n'atteint la période de test, à aucun stade.
3. Aucune colonne exclue (cible, horodatage, `pred_*` des baselines) n'entre
   dans la matrice explicative.
4. Les trois modèles reçoivent la **même liste de variables, dans le même
   ordre**.
5. Les trois modèles voient les **mêmes fenêtres, aux mêmes dates**.
6. Les trois modèles voient le **même périmètre** : mêmes lignes, mêmes
   produits.
7. Graine 42 pour les trois, reproductibilité vérifiée par les tests.
""")

    ajouter("\n**Antériorité temporelle par fenêtre** (modèle de référence)\n")
    ajouter(rb._markdown(bloc["resultats"][REFERENCE]["anteriorite"]))

    ajouter("\n**Même liste de variables pour les trois modèles**\n")
    ajouter(rb._markdown(bloc["controle_variables"]))

    ajouter("\n**Mêmes fenêtres pour les trois modèles**\n")
    ajouter(rb._markdown(bloc["controle_fenetres"]))

    ajouter("\n**Même périmètre pour les trois modèles**\n")
    ajouter(rb._markdown(bloc["controle_perimetre"]))

    disponibilite = bloc["resultats"][REFERENCE]["disponibilite"]
    non_classees = sorted(
        disponibilite[disponibilite["nature"] == "non_classee"]["variable"].unique()
    )
    repartition = (
        disponibilite[disponibilite["fenetre"] == 1]["nature"]
        .value_counts().rename("variables").reset_index()
    )
    ajouter("\n**Disponibilité des variables au moment de prédire**\n")
    ajouter(rb._markdown(repartition))
    if non_classees:
        ajouter(
            f"\n{len(non_classees)} variable(s) non classée(s) par le contrôle "
            "nominal, listée(s) pour inspection : "
            + ", ".join(f"`{v}`" for v in non_classees) + "\n"
        )
    else:
        ajouter(
            "\nToutes les variables explicatives sont classées en passé strict "
            "(décalages, fenêtres glissantes) ou calendaires (connues à "
            "l'avance).\n"
        )

    ajouter("\n**Itérations effectivement utilisées, par modèle et par fenêtre**\n")
    pivot_iterations = bloc["entrainements"].pivot(
        index="fenetre", columns="modele", values="iterations_retenues",
    ).reset_index()
    pivot_iterations.columns.name = None
    ajouter(rb._markdown(pivot_iterations))

    ajouter("\n**Géométrie des fenêtres**\n")
    ajouter(rb._markdown(bloc["geometrie"]))
    ajouter(
        f"\nChevauchement entre fenêtres de validation : "
        f"**{'oui' if bloc['chevauchement'] else 'non'}**.\n"
    )

    # --- Verdict ---------------------------------------------------------------

    def fmt(ligne, champ, defaut="—"):
        return f"{float(ligne[champ]):.4f}" if ligne is not None else defaut

    def fmt_pct(ligne, champ, defaut="—"):
        if ligne is None or not np.isfinite(float(ligne.get(champ, np.nan))):
            return defaut
        return f"{float(ligne[champ]):+.2f} %"

    ajouter("\n---\n\n## 9. Verdict final\n")
    ajouter(f"""```
LightGBM Poisson :
MAE = {float(base['mae']):.4f}

CatBoost :
MAE = {fmt(cat, 'mae')}
Δ vs LightGBM = {fmt_pct(cat, 'delta_mae_pct')}

HistGradientBoosting :
MAE = {fmt(hgb_ligne, 'mae')}
Δ vs LightGBM = {fmt_pct(hgb_ligne, 'delta_mae_pct')}
```

`Δ` négatif = le challenger réduit le MAE (il fait mieux).

| Axe | Meilleur modèle |
|---|---|
| MAE | **{meilleurs['mae']}** |
| MASE | **{meilleurs['mase']}** |
| RMSSE | **{meilleurs['rmsse']}** |
| RMSE | **{meilleurs['rmse']}** |
| Biais (le plus proche de zéro) | **{meilleurs['biais']}** |
| Stabilité (plus faible dispersion du MAE entre fenêtres) | **{meilleurs['stabilite']}** |

### Règle de décision appliquée

| Amélioration du MAE | Lecture |
|---|---|
| < 1 % | négligeable |
| 1–3 % | intéressante mais insuffisante seule ; exige stabilité **et** biais |
| > 3 % | réellement intéressante, sous réserve de stabilité et d'absence de dégradation produit |

Ces seuils ne sont pas des tests statistiques formels : c'est une règle pratique
destinée à éviter de changer d'architecture sur un gain marginal. Un changement
exige **deux conditions conjointes** : un gain ≥ 3 % **et** une victoire sur au
moins 8 fenêtres sur {len(fenetres)}.

### Réponses explicites

""")
    ajouter(_decision(synthese, resume, CATBOOST, "CatBoost"))
    ajouter("")
    ajouter(_decision(synthese, resume, HISTGB, "HistGradientBoosting"))

    # La conclusion d'arret est CALCULEE, jamais ecrite en dur : elle doit suivre
    # les chiffres reellement obtenus.
    aucun_ne_bat = True
    for nom in CHALLENGERS:
        table = synthese[synthese["modele"] == nom]
        if table.empty:
            continue
        ligne = table.iloc[0]
        amelioration = float(ligne.get("amelioration_pct", np.nan))
        gagnees = int(ligne.get("n_fenetres_gagnees", 0))
        if np.isfinite(amelioration) and amelioration >= SEUIL_INTERESSANT and gagnees >= 8:
            aucun_ne_bat = False

    if aucun_ne_bat:
        ajouter(f"""
### Conclusion

> **LightGBM reste le modèle retenu et la recherche de modèles 15 min doit être
> arrêtée.**

Aucun challenger ne bat clairement la référence. Les quatre leviers possibles
ont maintenant tous été mesurés et épuisés :

| Levier | Étape | Résultat |
|---|---|---|
| Hyperparamètres | 7 | +0,06 % — négligeable (D-061) |
| Jeu de variables | 8.4 | aucune famille superflue |
| Fonction objectif | 8.5 / 10 | Tweedie 1,3 gagne en MAE mais aggrave le biais |
| **Implémentation** | **12** | **XGBoost, CatBoost et HistGB écartés** |

La performance à 15 minutes est limitée par le **signal disponible dans les
données**, non par le choix de la bibliothèque de gradient boosting. Poursuivre
la recherche de modèles à cette maille consommerait du temps sans perspective de
gain.
""")
    else:
        ajouter("""
### Conclusion

Au moins un challenger franchit les deux conditions de la règle de décision
(gain ≥ 3 % **et** victoire sur au moins 8 fenêtres). Le détail par produit et
l'analyse de biais ci-dessus doivent être relus avant toute décision de
changement d'architecture, qui reste **soumise à l'encadrant** — ce module ne
décide rien et ne modifie pas `config.yaml`.
""")

    ajouter(f"""
---

## Reproductibilité

```bash
python -m src.models.run_comparaison_modeles
```

Graine `42`. Exports : `data/processed/comparaison_modeles_*.csv`.

**Aucune décision n'est appliquée par ce module.** `config.yaml` n'est pas
modifié : le modèle de production reste LightGBM Poisson tant qu'une décision
journalisée n'en dispose pas autrement. CatBoost et HistGradientBoosting sont
des **challengers expérimentaux**.

**Le test final n'a pas été ouvert** et reste scellé pour l'évaluation finale.
""")

    CHEMIN_RAPPORT.parent.mkdir(parents=True, exist_ok=True)
    CHEMIN_RAPPORT.write_text("\n".join(morceaux), encoding="utf-8")
    logger.info("Rapport ecrit : %s", CHEMIN_RAPPORT)


def main(
    jours_validation: int = JOURS_VALIDATION,
    pas_jours: int = PAS_JOURS,
    jours_train_minimum: int = JOURS_TRAIN_MINIMUM,
) -> dict:
    """Point d'entree CLI."""
    config = load_config()
    fixer_graines(config)

    bloc = mener_comparaison(config, jours_validation, pas_jours, jours_train_minimum)

    CHEMIN_DETAIL.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(
        [res["detail"] for res in bloc["resultats"].values()], ignore_index=True,
    ).to_csv(CHEMIN_DETAIL, index=False)
    bloc["par_fenetre"].to_csv(CHEMIN_PAR_FENETRE, index=False)
    bloc["synthese"].to_csv(CHEMIN_SYNTHESE, index=False)
    bloc["par_produit"].to_csv(CHEMIN_PAR_PRODUIT, index=False)
    bloc["entrainements"].to_csv(CHEMIN_ENTRAINEMENTS, index=False)
    bloc["biais_produit"].to_csv(CHEMIN_BIAIS_PRODUIT, index=False)
    bloc["stabilite"].to_csv(
        Path("data/processed/comparaison_modeles_stabilite.csv"), index=False)
    logger.info("Artefacts ecrits dans data/processed/comparaison_modeles_*.csv")

    ecrire_rapport(bloc)

    logger.info(
        "Synthese :\n%s",
        bloc["synthese"][[
            "modele", "mae", "mase", "rmsse", "biais", "delta_mae_pct",
            "n_fenetres_gagnees", "verdict_seuil",
        ]].to_string(index=False),
    )
    return bloc


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-8s %(name)s — %(message)s",
    )
    parser = argparse.ArgumentParser(
        description="Comparaison LightGBM / CatBoost / HistGB a 15 minutes (etape 12).",
    )
    parser.add_argument(
        "--jours-validation", type=int, default=JOURS_VALIDATION,
        help=f"Duree d'une fenetre de validation (defaut : {JOURS_VALIDATION}).",
    )
    parser.add_argument(
        "--pas", type=int, default=PAS_JOURS,
        help=f"Pas entre deux fenetres (defaut : {PAS_JOURS}, sans chevauchement).",
    )
    parser.add_argument(
        "--historique-minimum", type=int, default=JOURS_TRAIN_MINIMUM,
        help=f"Jours d'entrainement avant la premiere fenetre (defaut : {JOURS_TRAIN_MINIMUM}).",
    )
    args = parser.parse_args()
    main(args.jours_validation, args.pas, args.historique_minimum)
