"""Ablation ciblee : variables de dynamique recente a 15 minutes.

    python -m src.models.run_ablation_dynamique

LA QUESTION, UNIQUE
-------------------
Donner explicitement au LightGBM Poisson l'information de **dynamique recente**
ameliore-t-il ses performances a 15 minutes ?

L'analyse d'erreurs (``reports/analyse_erreurs_lightgbm_15min.md``) a montre que
le modele est un extrapolateur de tres court terme — ``lag_1`` et ``moy_4``
concentrent 92,6 % du gain — et qu'il reagit avec un pas de retard :
``corr(prevu, lag_1) = 0,988`` depasse ``corr(prevu, reel) = 0,970``, avec un
biais de -3,347 en phase de montee contre +2,671 en descente. Les 47 variables
fournissent des NIVEAUX et des MOYENNES, jamais une DERIVEE.

LES QUATRE VARIANTES
--------------------
====  ==========  =====================================
Nom   Variables   Ajout
====  ==========  =====================================
B0    47          — (reference)
B1    48          ``delta_lag  = lag_1 - lag_2``
B2    48          ``delta_mean = lag_1 - moy_4``
B3    49          les deux
====  ==========  =====================================

Aucune variable existante n'est retiree ni modifiee. Les ajouts sont injectes
dans une COPIE EN MEMOIRE du jeu de travail : ni ``features_15min.parquet`` ni
le pipeline de variables ne sont touches.

LA BASELINE, ET POURQUOI ELLE EST REJOUEE
-----------------------------------------
Le projet publie deux MAE pour « le » LightGBM Poisson 15 min : **2,402734**
(etape 10) et **2,421752** (etape 12). L'ecart de 0,79 % ne vient ni des
donnees, ni des fenetres, ni du calcul de metrique — ``n_evalues`` et
``volume_reel`` sont identiques sur les 141 couples produit x fenetre — mais du
**perimetre d'entrainement**, change entre les deux campagnes par la decision
D-059 :

* etape 10 — ``tous_sauf_batch`` : 1 685 157 lignes, 40 produits ;
* etape 12 — ``produits_servis`` : 605 514 lignes, 13 produits.

Un facteur 2,8. Le perimetre d'EVALUATION est reste le meme (13 produits), ce
qui rend les deux tableaux d'apparence comparable alors que les modeles ne le
sont pas. Seule 2,421752 est coherente avec ``config.yaml`` dans son etat
actuel.

Cela dit, **aucune des deux valeurs historiques ne sert de point de
comparaison** : B0 est rejoue ici, dans le protocole EXACT des variantes, et
c'est a lui que B1/B2/B3 sont compares. La valeur historique n'intervient que
comme controle de fidelite (:func:`controler_fidelite`).

CE QUI EST STRICTEMENT IDENTIQUE ENTRE LES QUATRE
-------------------------------------------------
Jeu charge **une seule fois** et partage ; memes 11 fenetres ; meme perimetre
``produits_servis`` ; meme graine 42 ; memes hyperparametres (verifie par
:func:`verifier_isolation`, qui compare les dictionnaires transmis a LightGBM) ;
``objective: poisson`` ; ``metric: l1`` ; meme plafond d'iterations ; meme
protocole d'arret anticipe sur la fenetre de validation reelle ; meme module de
metriques ; meme denominateur de MASE.

CE QUI DIFFERE NECESSAIREMENT, ET QUI EST ECRIT
------------------------------------------------
L'arret anticipe converge a un nombre d'iterations different selon la variante.
C'est inherent au dispositif de reference du projet (D-058) et il est conserve
tel quel, mais il faut le lire pour ce qu'il est : B1/B2/B3 ne different pas de
B0 par les seules variables, elles en different aussi par un budget
d'iterations qui est lui-meme une CONSEQUENCE des variables. Les iterations
retenues sont donc reportees par variante et par fenetre
(``ablation_dynamique_entrainements.csv``).

LE TEST RESTE SCELLE
--------------------
``charger_test`` n'est jamais appele. ``_verifier_hors_test`` s'applique au
developpement, au jeu de travail, puis a l'entrainement et a la validation de
**chaque fenetre de chaque variante**. :func:`_verifier_export_hors_test`
repete le controle sur les previsions ecrites.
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
from src.models import data_preparation as prep
from src.models import lightgbm_model as lgbm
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

MAILLE = "15min"
REFERENCE = "B0"

# Definition des variantes. La valeur est la liste des variables AJOUTEES ; B0
# n'en ajoute aucune. Source unique : construction, verification d'isolation et
# rapport lisent tous ce dictionnaire.
VARIANTES: dict[str, tuple[str, ...]] = {
    "B0": (),
    "B1": ("delta_lag",),
    "B2": ("delta_mean",),
    "B3": ("delta_lag", "delta_mean"),
}

LIBELLES = {
    "B0": "Baseline — 47 variables",
    "B1": "delta_lag = lag_1 - lag_2",
    "B2": "delta_mean = lag_1 - moy_4",
    "B3": "delta_lag + delta_mean",
}

# Variables sources des ajouts. Toutes existent deja dans le jeu et sont en
# passe strict : les nouvelles colonnes sont de simples differences, elles
# n'introduisent aucune information qui ne soit pas deja disponible a t.
SOURCES = ("lag_1", "lag_2", "moy_4")

# Zone morte du verdict par produit, en pourcentage. Identique aux etapes 8.5,
# 10 et 12 (D-026), pour que les lectures restent comparables.
ZONE_MORTE_PCT = 2.0

# En deca de ce gain relatif, le signal est presente comme MODESTE et non comme
# une amelioration. Regle pratique du projet, pas un test statistique.
SEUIL_MODESTE_PCT = 2.0

# MAE de reference de l'etape 12, seule coherente avec config.yaml actuel. Sert
# de CONTROLE de fidelite du replay de B0, jamais de point de comparaison.
MAE_REFERENCE_ETAPE12 = 2.421752
TOLERANCE_FIDELITE = 1e-3

# Part maximale de lignes ou une variable source peut s'ecarter de sa definition
# en passe stricte SANS que ce soit une fuite. Les variables sont construites par
# le pipeline sur la grille complete, avant que le filtre d'anomalies ne retire
# des creneaux : aux points de rupture, la ligne precedente du jeu filtre n'est
# plus l'instant precedent. Mesure sur ce jeu : 229 lignes sur 2 020 182, soit
# 0,011 %. Une vraie fuite toucherait la quasi-totalite des lignes, pas 0,01 % —
# le seuil separe donc nettement les deux regimes.
TOLERANCE_RUPTURES_GRILLE = 0.01

# Definition d'un pic, identique pour les quatre variantes (exigence du
# protocole). Reprise telle quelle de l'analyse d'erreurs.
FACTEUR_PIC = 3.0
PLANCHER_PIC = 5.0

METRIQUES = ("mae", "mase", "rmsse", "rmse", "biais")

DOSSIER = Path("data/processed")
CHEMIN_GLOBAL = DOSSIER / "ablation_dynamique_global.csv"
CHEMIN_PAR_FENETRE = DOSSIER / "ablation_dynamique_par_fenetre.csv"
CHEMIN_PAR_PRODUIT = DOSSIER / "ablation_dynamique_par_produit.csv"
CHEMIN_DETAIL = DOSSIER / "ablation_dynamique_detail.csv"
CHEMIN_ENTRAINEMENTS = DOSSIER / "ablation_dynamique_entrainements.csv"
CHEMIN_REGIMES = DOSSIER / "ablation_dynamique_regimes.csv"
CHEMIN_IMPORTANCES = DOSSIER / "ablation_dynamique_importances.csv"
CHEMIN_EVENEMENT = DOSSIER / "ablation_dynamique_evenement_mars.csv"
CHEMIN_PREDICTIONS = DOSSIER / "predictions_ablation_dynamique.parquet"

# Evenement de traitement par lot identifie par l'analyse d'erreurs. Il n'est
# PAS masque (le protocole de reference est conserve a l'identique) ; il est
# seulement mesure a part.
EVENEMENT_DEBUT = pd.Timestamp("2026-03-14")
EVENEMENT_FIN = pd.Timestamp("2026-03-20")


# --- Construction des variables -------------------------------------------------


def ajouter_variables_dynamiques(
    travail: pd.DataFrame, ajouts: tuple[str, ...]
) -> pd.DataFrame:
    """Ajoute les variables de dynamique demandees, sur une COPIE.

    Les deux variables sont des differences de colonnes deja presentes :

        delta_lag(t)  = lag_1(t) - lag_2(t)
        delta_mean(t) = lag_1(t) - moy_4(t)

    ``lag_1``, ``lag_2`` et ``moy_4`` sont construites en passe strict par le
    pipeline de variables : elles ne portent que du passe. Une difference de
    deux quantites disponibles a t reste disponible a t — la construction ne
    peut donc pas introduire de fuite, et le test de troncature le verifie.

    Aucune variable existante n'est retiree ni modifiee.
    """
    if not ajouts:
        return travail

    manquantes = [c for c in SOURCES if c not in travail.columns]
    if manquantes:
        raise KeyError(
            f"Variables sources absentes du jeu de travail : {manquantes}. "
            "Les variables de dynamique ne peuvent pas etre construites."
        )

    enrichi = travail.copy()
    if "delta_lag" in ajouts:
        enrichi["delta_lag"] = (
            enrichi["lag_1"].astype("float64") - enrichi["lag_2"].astype("float64")
        )
    if "delta_mean" in ajouts:
        enrichi["delta_mean"] = (
            enrichi["lag_1"].astype("float64") - enrichi["moy_4"].astype("float64")
        )
    return enrichi


# --- Garde-fous -----------------------------------------------------------------


def verifier_isolation(config: dict, travail: pd.DataFrame) -> pd.DataFrame:
    """Seules les variables ajoutees doivent differer entre les variantes.

    Deux controles, tous deux indispensables :

    1. **Hyperparametres** — le dictionnaire transmis a LightGBM doit etre
       rigoureusement identique pour les quatre variantes. Une experience
       d'ablation qui laisserait filer un hyperparametre ne mesurerait plus
       l'effet des variables.
    2. **Colonnes** — chaque variante doit contenir TOUTES les colonnes de B0,
       plus ses ajouts, et rien d'autre. C'est la garantie qu'aucune variable
       n'a ete retiree ni renommee en chemin.
    """
    parametres_reference = lgbm.parametres_lgbm(config, MAILLE)
    colonnes_reference = set(lgbm.colonnes_explicatives(travail, config))

    lignes = []
    for nom, ajouts in VARIANTES.items():
        enrichi = ajouter_variables_dynamiques(travail, ajouts)
        colonnes = set(lgbm.colonnes_explicatives(enrichi, config))
        parametres = lgbm.parametres_lgbm(config, MAILLE)

        differences = {
            cle for cle in set(parametres) | set(parametres_reference)
            if parametres.get(cle) != parametres_reference.get(cle)
        }
        if differences:
            raise AssertionError(
                f"Variante {nom} : hyperparametres divergents {sorted(differences)}. "
                "L'ablation ne mesurerait plus l'effet des seules variables."
            )

        retirees = colonnes_reference - colonnes
        if retirees:
            raise AssertionError(
                f"Variante {nom} : variables RETIREES {sorted(retirees)}. "
                "Le protocole interdit toute suppression."
            )
        inattendues = colonnes - colonnes_reference - set(ajouts)
        if inattendues:
            raise AssertionError(
                f"Variante {nom} : variables inattendues {sorted(inattendues)}."
            )

        lignes.append({
            "variante": nom,
            "n_variables": len(colonnes),
            "ajouts": ", ".join(ajouts) if ajouts else "—",
            "objective": parametres.get("objective"),
            "metric": parametres.get("metric"),
            "seed": parametres.get("seed", parametres.get("random_state")),
            "hyperparametres_identiques": True,
            "aucune_variable_retiree": True,
        })

    table = pd.DataFrame(lignes)
    attendu = {"B0": 47, "B1": 48, "B2": 48, "B3": 49}
    for nom, n in attendu.items():
        obtenu = int(table.loc[table["variante"] == nom, "n_variables"].iloc[0])
        if obtenu != n:
            logger.warning(
                "Variante %s : %d variables, %d attendues. Verifier le jeu de base.",
                nom, obtenu, n,
            )
    logger.info("Isolation verifiee : memes hyperparametres, aucune variable retiree.")
    return table


def verifier_non_fuite(travail: pd.DataFrame) -> pd.DataFrame:
    """Test de troncature : les valeurs passees ne doivent pas dependre du futur.

    On reconstruit les variables sur un historique **tronque** a T et on verifie
    que les valeurs anterieures a T sont identiques a celles obtenues sur
    l'historique complet. Si une construction regardait le futur — moyenne
    globale, normalisation, ``shift`` negatif — la troncature changerait les
    valeurs passees et le test echouerait.

    Le controle porte aussi sur les colonnes SOURCES : une fuite dans ``lag_1``
    se propagerait mecaniquement a ``delta_lag``.
    """
    complet = ajouter_variables_dynamiques(travail, ("delta_lag", "delta_mean"))
    dates = pd.to_datetime(complet["date"])
    coupure = dates.quantile(0.7)

    tronque_source = travail[pd.to_datetime(travail["date"]) < coupure]
    tronque = ajouter_variables_dynamiques(
        tronque_source, ("delta_lag", "delta_mean")
    )
    avant = complet[dates < coupure]

    # PREMIER CONTROLE — la troncature.
    #
    # Attention a ce que ce controle prouve exactement. Les colonnes sources
    # arrivent ici DEJA CALCULEES par le pipeline : les tronquer revient a les
    # filtrer, et elles sont alors identiques des deux cotes par construction.
    # Ce controle valide donc la construction des DELTAS, pas celle des sources.
    # La fuite eventuelle d'une source est cherchee par le second controle.
    lignes = []
    for colonne in ("delta_lag", "delta_mean", *SOURCES):
        gauche = avant[colonne].astype("float64").to_numpy()
        droite = tronque[colonne].astype("float64").to_numpy()
        if gauche.shape != droite.shape:
            raise AssertionError(
                f"Troncature : {colonne} change de taille "
                f"({gauche.shape} contre {droite.shape})."
            )
        identiques = bool(np.array_equal(gauche, droite, equal_nan=True))
        if not identiques:
            n = int((~np.isclose(gauche, droite, equal_nan=True)).sum())
            raise AssertionError(
                f"FUITE DETECTEE : {colonne} change sur {n} lignes passees quand "
                f"l'historique est tronque a {coupure.date()}."
            )
        lignes.append({
            "variable": colonne,
            "date_coupure": str(coupure.date()),
            "n_lignes_comparees": int(len(gauche)),
            "identique_apres_troncature": identiques,
        })

    # SECOND CONTROLE — reconstruction des sources depuis la cible.
    #
    # C'est lui qui teste reellement les sources : on les recalcule en passe
    # stricte a partir de ``nb_transactions`` et on exige que les colonnes
    # fournies coincident. Une source recopiee de la cible, une moyenne globale
    # ou un decalage du mauvais signe divergent aussitot de leur definition.
    #
    # La reconstruction reproduit EXACTEMENT ce que fait le pipeline
    # (``features/lag_rolling_features.py``) : un ``shift`` positionnel sur un
    # panel trie par ``(produit, _horodatage)``, precede d'un ``groupby`` par
    # produit. Reproduire une autre convention — un alignement par ``slot``, par
    # exemple, qui est un index INTRA-JOURNALIER remis a 1 chaque jour —
    # signalerait des fuites inexistantes.
    ordonne = complet
    if "_horodatage" in complet.columns:
        ordonne = complet.sort_values(["produit", "_horodatage"], kind="mergesort")
    elif {"date", "slot"} <= set(complet.columns):
        ordonne = complet.sort_values(["produit", "date", "slot"], kind="mergesort")

    if {"nb_transactions", "produit"} <= set(ordonne.columns):
        groupes = ordonne.groupby("produit", observed=True)["nb_transactions"]
        decale = groupes.shift(1)
        attendues = {
            "lag_1": decale,
            "lag_2": groupes.shift(2),
            # Passe stricte : shift(1) AVANT rolling, comme le pipeline.
            "moy_4": decale.groupby(ordonne["produit"], observed=True)
            .rolling(4, min_periods=max(2, 4 // 4)).mean()
            .reset_index(level=0, drop=True),
        }
        for colonne, attendu in attendues.items():
            if colonne not in ordonne.columns:
                continue
            obtenu = ordonne[colonne].astype("float64")
            attendu = attendu.astype("float64")
            comparables = obtenu.notna() & attendu.notna()
            if comparables.sum() < 50:
                continue
            ecarts = ~np.isclose(
                obtenu[comparables], attendu[comparables], rtol=1e-6, atol=1e-9,
            )
            part = float(ecarts.mean()) if len(ecarts) else 0.0

            # Une poignee de divergences est ATTENDUE et ne traduit aucune fuite.
            # Les variables sont construites par le pipeline sur la grille
            # complete, AVANT que le filtre d'anomalies ne retire des creneaux ;
            # aux points de rupture, la ligne precedente du jeu filtre n'est plus
            # l'instant precedent. Sur ce jeu, cela concerne 229 lignes sur
            # 2 020 182, soit 0,011 %, avec des sauts de slot de 5 a 15.
            #
            # Une vraie fuite — cible recopiee, decalage inverse, statistique
            # globale — ne touche pas 0,01 % des lignes mais leur quasi-totalite.
            # Le seuil separe donc les deux regimes sans laisser passer l'un ni
            # crier sur l'autre.
            if part > TOLERANCE_RUPTURES_GRILLE:
                raise AssertionError(
                    f"FUITE DETECTEE : {colonne} ne correspond pas a sa definition "
                    f"en passe stricte sur {int(ecarts.sum())} lignes "
                    f"({100 * part:.2f} %) — elle utilise une information "
                    "indisponible a t."
                )
            lignes.append({
                "variable": f"{colonne} (passe stricte)",
                "date_coupure": "—",
                "n_lignes_comparees": int(comparables.sum()),
                "n_ruptures_de_grille": int(ecarts.sum()),
                "part_ruptures_pct": round(100 * part, 4),
                "identique_apres_troncature": True,
            })

    # TROISIEME CONTROLE — correlation avec la cible future. Il resterait valide
    # si la definition des sources evoluait : une variable en passe stricte ne
    # peut pas etre nettement plus correlee au futur qu'au present.
    if {"nb_transactions", "produit"} <= set(complet.columns):
        futur = complet.groupby("produit", observed=True)["nb_transactions"].shift(-1)
        for colonne in ("delta_lag", "delta_mean", *SOURCES):
            if colonne not in complet.columns:
                continue
            serie = complet[colonne].astype("float64")
            valides = serie.notna() & futur.notna()
            if valides.sum() < 50:
                continue
            vers_futur = serie[valides].corr(futur[valides].astype("float64"))
            vers_present = serie[valides].corr(
                complet.loc[valides, "nb_transactions"].astype("float64")
            )
            if (
                np.isfinite(vers_futur) and np.isfinite(vers_present)
                and vers_futur > vers_present + 0.10
            ):
                raise AssertionError(
                    f"FUITE DETECTEE : {colonne} est plus correlee a la cible "
                    f"FUTURE ({vers_futur:.3f}) qu'a la cible courante "
                    f"({vers_present:.3f})."
                )

    logger.info(
        "Non-fuite verifiee : troncature au %s, %d variables inchangees.",
        coupure.date(), len(lignes),
    )
    return pd.DataFrame(lignes)


def verifier_definition(travail: pd.DataFrame) -> pd.DataFrame:
    """Les variables valent-elles exactement leur definition annoncee ?

    Un controle de coherence elementaire, mais qui attrape les erreurs de
    construction silencieuses (colonne source mal nommee, decalage d'index).
    """
    enrichi = ajouter_variables_dynamiques(travail, ("delta_lag", "delta_mean"))
    attendu_lag = enrichi["lag_1"].astype("float64") - enrichi["lag_2"].astype("float64")
    attendu_mean = enrichi["lag_1"].astype("float64") - enrichi["moy_4"].astype("float64")

    lignes = []
    for nom, obtenu, attendu, formule in (
        ("delta_lag", enrichi["delta_lag"], attendu_lag, "lag_1 - lag_2"),
        ("delta_mean", enrichi["delta_mean"], attendu_mean, "lag_1 - moy_4"),
    ):
        serie = obtenu.astype("float64")
        conforme = bool(np.array_equal(
            serie.to_numpy(), attendu.to_numpy(), equal_nan=True,
        ))
        if not conforme:
            raise AssertionError(f"{nom} ne vaut pas {formule}.")
        lignes.append({
            "variable": nom,
            "formule": formule,
            "conforme": conforme,
            "n_non_nuls": int((serie.fillna(0) != 0).sum()),
            "moyenne": float(serie.mean()),
            "ecart_type": float(serie.std()),
            "minimum": float(serie.min()),
            "maximum": float(serie.max()),
        })
    return pd.DataFrame(lignes)


def _verifier_export_hors_test(config: dict, tableau: pd.DataFrame) -> pd.Timestamp:
    """Dernier garde-fou, sur les previsions reellement ecrites."""
    debut_test = pd.Timestamp(config["decoupage"]["date_debut_test"])
    dates = pd.to_datetime(tableau["date"])
    maximum = dates.max()
    if maximum >= debut_test:
        n = int((dates >= debut_test).sum())
        raise ValueError(
            f"Export refuse : {n} ligne(s) atteignent le test (>= {debut_test.date()})."
        )
    logger.info(
        "Garde-fou export : max(date) = %s < %s (test scelle).",
        maximum.date(), debut_test.date(),
    )
    return maximum


def controler_fidelite(detail_b0: pd.DataFrame) -> dict:
    """B0 rejoue retombe-t-il sur la reference de l'etape 12 ?

    Controle de coherence uniquement : c'est B0 REJOUE qui sert de point de
    comparaison aux variantes, jamais la valeur historique. Un ecart serait
    signale, pas corrige en silence.
    """
    mae = float(_actifs(detail_b0)["mae"].mean())
    ecart = abs(mae - MAE_REFERENCE_ETAPE12)
    fidele = ecart <= TOLERANCE_FIDELITE
    if fidele:
        logger.info(
            "Fidelite de B0 confirmee : %.6f contre %.6f (etape 12).",
            mae, MAE_REFERENCE_ETAPE12,
        )
    else:
        logger.warning(
            "B0 rejoue = %.6f, etape 12 = %.6f (ecart %.2e). La comparaison "
            "interne B0/B1/B2/B3 reste valide — elle ne depend pas de la valeur "
            "historique — mais l'ecart doit etre explique.",
            mae, MAE_REFERENCE_ETAPE12, ecart,
        )
    return {
        "mae_b0_rejoue": mae,
        "mae_etape12": MAE_REFERENCE_ETAPE12,
        "ecart": ecart,
        "fidele": bool(fidele),
    }


# --- Evaluation -----------------------------------------------------------------


def _actifs(detail: pd.DataFrame) -> pd.DataFrame:
    """Produits a leur maille ET actifs en validation (D-026)."""
    return detail[detail["actif_en_validation"] & detail["a_sa_maille"]]


def evaluer_variante(
    config: dict, travail: pd.DataFrame, fenetres: list, nom: str,
) -> dict:
    """Entraine et evalue une variante sur les 11 fenetres.

    Le corps de la boucle est identique pour les quatre variantes : seules les
    colonnes du jeu changent.
    """
    ajouts = VARIANTES[nom]
    jeu = ajouter_variables_dynamiques(travail, ajouts)

    detail: list[pd.DataFrame] = []
    rapports: list[dict] = []
    previsions: list[pd.DataFrame] = []
    importances: list[pd.DataFrame] = []
    disponibilite: list[pd.DataFrame] = []
    variables: list[str] = []
    depart = time.time()

    for fenetre in fenetres:
        index_train, index_valid = indices_de_la_fenetre(jeu, fenetre)
        entrainement = jeu.loc[index_train]
        validation = jeu.loc[index_valid]

        _verifier_hors_test(config, entrainement, f"{nom}, fenetre {fenetre.numero}, train")
        _verifier_hors_test(config, validation, f"{nom}, fenetre {fenetre.numero}, valid")
        _verifier_anteriorite(entrainement, validation, fenetre)
        disponibilite.append(verifier_disponibilite_variables(entrainement, config, fenetre))
        variables = lgbm.colonnes_explicatives(entrainement, config)

        modele, rapport = lgbm.entrainer(
            entrainement, validation, config, MAILLE, filtrer_validation=True,
        )
        prevu = lgbm.predire(modele, validation, config)

        rapport["fenetre"] = fenetre.numero
        rapport["variante"] = nom
        rapport["n_variables"] = len(variables)
        rapports.append(rapport)

        validation_predite = validation.assign(pred_modele=prevu)
        tableau = metrics.evaluer_par_produit(
            validation_predite, entrainement, "pred_modele", config, MAILLE,
        )
        tableau.insert(0, "variante", nom)
        tableau.insert(0, "fenetre", fenetre.numero)
        tableau.insert(0, "maille", MAILLE)
        detail.append(tableau)

        # Previsions ligne a ligne : indispensables aux analyses pics et phases,
        # qui ne se deduisent pas des agregats par produit.
        colonnes = ["produit", "date", "creneau", "nb_transactions", "lag_1"]
        bloc = validation[[c for c in colonnes if c in validation.columns]].copy()
        bloc["variante"] = nom
        bloc["fenetre"] = fenetre.numero
        bloc["prevu"] = pd.Series(prevu, index=validation.index).astype("Float64")
        previsions.append(bloc)

        for genre in ("gain", "split"):
            importances.append(pd.DataFrame({
                "variante": nom,
                "fenetre": fenetre.numero,
                "variable": modele.feature_name(),
                "genre": genre,
                "importance": modele.feature_importance(importance_type=genre),
            }))

    detail_complet = pd.concat(detail, ignore_index=True)
    detail_complet["maille_du_produit"] = [
        maille_du_produit(config, p) for p in detail_complet["produit"]
    ]
    detail_complet["a_sa_maille"] = detail_complet["maille_du_produit"] == MAILLE

    duree = time.time() - depart
    iterations = [r["iterations_retenues"] for r in rapports]
    logger.info(
        "Variante %s (%d variables) : %.0f s, MAE %.6f, iterations %s",
        nom, len(variables), duree,
        float(_actifs(detail_complet)["mae"].mean()), iterations,
    )

    return {
        "detail": detail_complet,
        "entrainements": pd.DataFrame(rapports),
        "previsions": pd.concat(previsions, ignore_index=True),
        "importances": pd.concat(importances, ignore_index=True),
        "disponibilite": pd.concat(disponibilite, ignore_index=True),
        "variables": variables,
        "duree_s": round(duree, 1),
    }


# --- Agregations et comparaison -------------------------------------------------


def metriques_globales(detail: pd.DataFrame) -> dict:
    """Metriques non ponderees sur les produits actifs a leur maille."""
    actifs = _actifs(detail)
    return {m: float(actifs[m].mean()) for m in METRIQUES if m in actifs.columns}


def _test_de_signe(differences: pd.Series) -> float:
    """p-valeur bilaterale du test de signe. Reprise des etapes 10 et 12."""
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
    """Tableau global : chaque variante contre B0, sur metriques appariees."""
    base_detail = _actifs(resultats[REFERENCE]["detail"])
    base = metriques_globales(resultats[REFERENCE]["detail"])

    lignes = []
    for nom in VARIANTES:
        detail = resultats[nom]["detail"]
        mesures = metriques_globales(detail)
        ligne = {
            "variante": nom,
            "libelle": LIBELLES[nom],
            "n_variables": len(resultats[nom]["variables"]),
            **{m: mesures.get(m, np.nan) for m in METRIQUES},
        }

        if nom == REFERENCE:
            ligne.update({
                "gain_mae_absolu": 0.0, "gain_mae_pct": 0.0,
                "fenetres_gagnees": 0, "fenetres_perdues": 0, "fenetres_egales": 11,
                "produits_ameliores": 0, "produits_degrades": 0, "produits_egalises": 13,
                "p_valeur_signe": np.nan, "verdict": "reference",
            })
            lignes.append(ligne)
            continue

        ligne["gain_mae_absolu"] = base["mae"] - mesures["mae"]
        ligne["gain_mae_pct"] = 100 * (base["mae"] - mesures["mae"]) / base["mae"]

        # Comparaison APPARIEE : meme produit, meme fenetre. Comparer deux
        # moyennes globales melangerait l'effet des variables et la composition
        # des groupes.
        apparie = base_detail.merge(
            _actifs(detail), on=["produit", "fenetre"], suffixes=("_base", "_var"),
        )
        apparie["ecart"] = apparie["mae_var"] - apparie["mae_base"]

        par_fenetre = apparie.groupby("fenetre", observed=True)["ecart"].mean()
        ligne["fenetres_gagnees"] = int((par_fenetre < 0).sum())
        ligne["fenetres_perdues"] = int((par_fenetre > 0).sum())
        ligne["fenetres_egales"] = int((par_fenetre == 0).sum())
        ligne["p_valeur_signe"] = _test_de_signe(par_fenetre)

        # Verdict par produit, avec la zone morte de +/- 2 % (D-026).
        par_produit = apparie.groupby("produit", observed=True).agg(
            base=("mae_base", "mean"), var=("mae_var", "mean"),
        )
        delta_pct = 100 * (par_produit["var"] - par_produit["base"]) / par_produit["base"]
        ligne["produits_ameliores"] = int((delta_pct < -ZONE_MORTE_PCT).sum())
        ligne["produits_degrades"] = int((delta_pct > ZONE_MORTE_PCT).sum())
        ligne["produits_egalises"] = int(delta_pct.abs().le(ZONE_MORTE_PCT).sum())

        gain = ligne["gain_mae_pct"]
        if gain <= 0:
            ligne["verdict"] = "degrade"
        elif gain < SEUIL_MODESTE_PCT:
            ligne["verdict"] = "gain modeste"
        else:
            ligne["verdict"] = "gain net"
        lignes.append(ligne)

    return pd.DataFrame(lignes)


def par_fenetre(resultats: dict[str, dict]) -> pd.DataFrame:
    """MAE de chaque variante par fenetre, avec l'ecart a B0."""
    blocs = []
    for nom, res in resultats.items():
        table = _actifs(res["detail"]).groupby("fenetre", observed=True).agg(
            **{m: (m, "mean") for m in METRIQUES}
        ).reset_index()
        table.insert(0, "variante", nom)
        blocs.append(table)
    tableau = pd.concat(blocs, ignore_index=True)

    base = tableau[tableau["variante"] == REFERENCE].set_index("fenetre")["mae"]
    tableau["mae_b0"] = tableau["fenetre"].map(base)
    tableau["ecart_mae"] = tableau["mae"] - tableau["mae_b0"]
    tableau["ecart_pct"] = 100 * tableau["ecart_mae"] / tableau["mae_b0"]
    return tableau.sort_values(["variante", "fenetre"]).reset_index(drop=True)


def par_produit(resultats: dict[str, dict]) -> pd.DataFrame:
    """MAE de chaque variante par produit, avec l'ecart a B0 et le verdict."""
    blocs = []
    for nom, res in resultats.items():
        table = _actifs(res["detail"]).groupby("produit", observed=True).agg(
            **{m: (m, "mean") for m in METRIQUES},
            volume_reel=("volume_reel", "sum"),
        ).reset_index()
        table.insert(0, "variante", nom)
        blocs.append(table)
    tableau = pd.concat(blocs, ignore_index=True)

    base = tableau[tableau["variante"] == REFERENCE].set_index("produit")["mae"]
    tableau["mae_b0"] = tableau["produit"].map(base)
    tableau["ecart_mae"] = tableau["mae"] - tableau["mae_b0"]
    tableau["ecart_pct"] = 100 * tableau["ecart_mae"] / tableau["mae_b0"]
    tableau["verdict"] = np.where(
        tableau["ecart_pct"] < -ZONE_MORTE_PCT, "ameliore",
        np.where(tableau["ecart_pct"] > ZONE_MORTE_PCT, "degrade", "egalise"),
    )
    return tableau.sort_values(["variante", "volume_reel"], ascending=[True, False]).reset_index(drop=True)


def stabilite(tableau_fenetre: pd.DataFrame) -> pd.DataFrame:
    """Dispersion du MAE entre les 11 fenetres.

    Une variante qui gagne en moyenne mais explose sur une fenetre n'est pas un
    progres : la regle de decision du projet impose de le voir.
    """
    return tableau_fenetre.groupby("variante", observed=True)["mae"].agg(
        mae_moyen="mean", mae_min="min", mae_max="max",
        ecart_type="std", etendue=lambda s: float(s.max() - s.min()),
    ).reset_index()


# --- Analyses par regime --------------------------------------------------------


def preparer_previsions(resultats: dict[str, dict]) -> pd.DataFrame:
    """Rassemble les previsions des quatre variantes et pose les axes d'analyse.

    Les regimes — pic, montee, descente, stable — sont definis **une seule
    fois**, a partir du reel et de ``lag_1`` qui ne dependent pas de la
    variante. Les quatre modeles sont donc juges sur exactement la meme
    partition des lignes, comme l'exige le protocole.
    """
    tableau = pd.concat(
        [res["previsions"] for res in resultats.values()], ignore_index=True,
    )
    tableau["date"] = pd.to_datetime(tableau["date"])
    tableau["reel"] = tableau["nb_transactions"].astype("Float64")
    tableau["prevu"] = tableau["prevu"].astype("Float64")

    # Meme regle d'exclusion que metrics._aligner : cible connue et prevision
    # definie. Marque, pas supprime.
    tableau["evaluee"] = tableau["reel"].notna() & tableau["prevu"].notna()

    tableau["erreur"] = (
        tableau["prevu"].astype("float64") - tableau["reel"].astype("float64")
    )
    tableau["erreur_absolue"] = tableau["erreur"].abs()

    # Le seuil de pic est calcule sur le REEL, identique pour les quatre
    # variantes. Il ne peut donc pas avantager l'une d'elles.
    reference = tableau[tableau["variante"] == REFERENCE]
    moyennes = reference.groupby("produit", observed=True)["reel"].mean().astype("float64")
    seuil = np.maximum(FACTEUR_PIC * tableau["produit"].map(moyennes), PLANCHER_PIC)
    tableau["est_pic"] = tableau["reel"].astype("float64") >= seuil

    delta = tableau["reel"].astype("float64") - tableau["lag_1"].astype("float64")
    tableau["phase"] = np.select(
        [delta > 0, delta < 0], ["montee", "descente"], default="stable",
    )
    tableau["dans_evenement"] = (
        (tableau["date"] >= EVENEMENT_DEBUT) & (tableau["date"] <= EVENEMENT_FIN)
    )
    return tableau


def _bloc_regime(tableau: pd.DataFrame, cles: list[str]) -> pd.DataFrame:
    groupes = tableau.groupby(cles, observed=True)
    table = groupes.agg(
        n=("erreur", "size"),
        reel_moyen=("reel", "mean"),
        prevu_moyen=("prevu", "mean"),
        mae=("erreur_absolue", "mean"),
        biais=("erreur", "mean"),
    )
    table["rmse"] = groupes["erreur"].apply(lambda s: float(np.sqrt((s ** 2).mean())))
    return table.reset_index()


def analyser_regimes(previsions: pd.DataFrame) -> pd.DataFrame:
    """Pics, hors pics, montee, descente, stable — pour les quatre variantes.

    C'est le tableau qui repond a la question de fond : les nouvelles variables
    reduisent-elles REELLEMENT le retard de phase, ou deplacent-elles seulement
    l'erreur ?
    """
    evaluees = previsions[previsions["evaluee"]]

    blocs = []
    pics = _bloc_regime(evaluees[evaluees["est_pic"]], ["variante"])
    pics.insert(1, "regime", "pic")
    blocs.append(pics)

    hors = _bloc_regime(evaluees[~evaluees["est_pic"]], ["variante"])
    hors.insert(1, "regime", "hors pic")
    blocs.append(hors)

    phases = _bloc_regime(evaluees, ["variante", "phase"])
    phases = phases.rename(columns={"phase": "regime"})
    blocs.append(phases)

    ensemble = _bloc_regime(evaluees, ["variante"])
    ensemble.insert(1, "regime", "ensemble")
    blocs.append(ensemble)

    tableau = pd.concat(blocs, ignore_index=True)

    # Ecart a B0, regime par regime.
    base = tableau[tableau["variante"] == REFERENCE].set_index("regime")
    tableau["mae_b0"] = tableau["regime"].map(base["mae"])
    tableau["biais_b0"] = tableau["regime"].map(base["biais"])
    tableau["ecart_mae_pct"] = 100 * (tableau["mae"] - tableau["mae_b0"]) / tableau["mae_b0"]
    # Un biais qui se rapproche de zero est un progres, quel que soit son signe.
    tableau["ecart_biais_absolu"] = tableau["biais"].abs() - tableau["biais_b0"].abs()
    return tableau.sort_values(["regime", "variante"]).reset_index(drop=True)


def analyser_evenement(previsions: pd.DataFrame) -> pd.DataFrame:
    """Performance sur l'evenement de lot du 14-20 mars, mesuree a part.

    L'evenement n'est PAS masque : la metrique principale reste celle du
    protocole de reference. Ce tableau dit seulement si les nouvelles variables
    ameliorent ou aggravent ce cas particulier.
    """
    evaluees = previsions[previsions["evaluee"]]
    blocs = []
    for libelle, sous in (
        ("evenement 14-20 mars", evaluees[evaluees["dans_evenement"]]),
        ("hors evenement", evaluees[~evaluees["dans_evenement"]]),
    ):
        table = _bloc_regime(sous, ["variante"])
        table.insert(1, "perimetre", libelle)
        blocs.append(table)
    tableau = pd.concat(blocs, ignore_index=True)

    base = tableau[tableau["variante"] == REFERENCE].set_index("perimetre")["mae"]
    tableau["mae_b0"] = tableau["perimetre"].map(base)
    tableau["ecart_mae_pct"] = 100 * (tableau["mae"] - tableau["mae_b0"]) / tableau["mae_b0"]
    return tableau.sort_values(["perimetre", "variante"]).reset_index(drop=True)


def analyser_importances(resultats: dict[str, dict]) -> pd.DataFrame:
    """Importances moyennes sur les 11 fenetres, par variante.

    Une importance elevee ne prouve PAS que la variable ameliore le modele —
    elle dit seulement que les arbres s'en servent. La decision reste fondee sur
    le backtesting ; ce tableau sert a comprendre, pas a trancher.
    """
    brut = pd.concat(
        [res["importances"] for res in resultats.values()], ignore_index=True,
    )
    table = brut.groupby(["variante", "variable", "genre"], observed=True)[
        "importance"
    ].mean().reset_index()

    pivot = table.pivot_table(
        index=["variante", "variable"], columns="genre", values="importance",
    ).reset_index()
    if "gain" in pivot.columns:
        totaux = pivot.groupby("variante", observed=True)["gain"].transform("sum")
        pivot["gain_pct"] = 100 * pivot["gain"] / totaux
        pivot = pivot.sort_values(["variante", "gain"], ascending=[True, False])
    return pivot.reset_index(drop=True)


# --- Orchestration --------------------------------------------------------------


def mener_ablation(
    config: dict,
    jours_validation: int = JOURS_VALIDATION,
    pas_jours: int = PAS_JOURS,
    jours_train_minimum: int = JOURS_TRAIN_MINIMUM,
) -> dict:
    """Experience complete B0/B1/B2/B3."""
    logger.info("=" * 70)
    logger.info("ABLATION DYNAMIQUE RECENTE — maille %s — B0/B1/B2/B3", MAILLE)
    logger.info("=" * 70)

    # Jeu charge UNE FOIS et partage : memes lignes, memes fenetres, meme
    # denominateur de MASE pour les quatre variantes.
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
    logger.info("%d fenetres, %d lignes de developpement.", len(fenetres), len(travail))

    # Les garde-fous AVANT tout apprentissage : une fuite decouverte apres coup
    # invaliderait l'experience entiere.
    definition = verifier_definition(travail)
    non_fuite = verifier_non_fuite(travail)
    isolation = verifier_isolation(config, travail)

    resultats: dict[str, dict] = {}
    for nom in VARIANTES:
        resultats[nom] = evaluer_variante(config, travail, fenetres, nom)

    fidelite = controler_fidelite(resultats[REFERENCE]["detail"])
    previsions = preparer_previsions(resultats)
    date_max = _verifier_export_hors_test(config, previsions)

    tableau_fenetre = par_fenetre(resultats)
    return {
        "resultats": resultats,
        "fenetres": fenetres,
        "chevauchement": fenetres_se_chevauchent(fenetres),
        "definition": definition,
        "non_fuite": non_fuite,
        "isolation": isolation,
        "fidelite": fidelite,
        "global": comparer(resultats),
        "par_fenetre": tableau_fenetre,
        "par_produit": par_produit(resultats),
        "stabilite": stabilite(tableau_fenetre),
        "previsions": previsions,
        "regimes": analyser_regimes(previsions),
        "evenement": analyser_evenement(previsions),
        "importances": analyser_importances(resultats),
        "entrainements": pd.concat(
            [res["entrainements"] for res in resultats.values()], ignore_index=True,
        ),
        "detail": pd.concat(
            [res["detail"] for res in resultats.values()], ignore_index=True,
        ),
        "date_max_utilisee": str(date_max.date()),
    }


def ecrire_resultats(bloc: dict) -> None:
    DOSSIER.mkdir(parents=True, exist_ok=True)
    bloc["global"].to_csv(CHEMIN_GLOBAL, index=False)
    bloc["par_fenetre"].to_csv(CHEMIN_PAR_FENETRE, index=False)
    bloc["par_produit"].to_csv(CHEMIN_PAR_PRODUIT, index=False)
    bloc["detail"].to_csv(CHEMIN_DETAIL, index=False)
    bloc["entrainements"].to_csv(CHEMIN_ENTRAINEMENTS, index=False)
    bloc["regimes"].to_csv(CHEMIN_REGIMES, index=False)
    bloc["importances"].to_csv(CHEMIN_IMPORTANCES, index=False)
    bloc["evenement"].to_csv(CHEMIN_EVENEMENT, index=False)
    bloc["previsions"].to_parquet(CHEMIN_PREDICTIONS, index=False)
    logger.info("Resultats ecrits dans %s", DOSSIER)


def main(chemin_config: str | Path = "config/config.yaml") -> dict:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s",
    )
    config = load_config(chemin_config)
    fixer_graines(config)
    bloc = mener_ablation(config)
    ecrire_resultats(bloc)
    return bloc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Ablation ciblee des variables de dynamique recente (15 min).",
    )
    parser.add_argument("--config", default="config/config.yaml")
    args = parser.parse_args()
    main(args.config)
