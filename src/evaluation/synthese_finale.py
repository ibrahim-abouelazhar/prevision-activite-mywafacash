"""Consolidation finale des 46 produits MyWafacash.

Module de RESTITUTION : il ne réentraîne rien, n'ouvre pas le test et ne
recalcule aucune métrique. Il se contente de lire les artefacts d'évaluation
finale déjà produits et de les assembler en une vue unique.

Sources de vérité (test final 2026-05-18 → 2026-07-27, 71 jours) :

* Classe 1 — sous-groupe A (13 produits, 15 min) :
  ``data/processed/evaluation_finale_par_produit.csv`` et
  ``evaluation_finale_baselines.csv`` (rapport ``evaluation_finale_15min.md``)
* Classe 1 — sous-groupe C (5 produits, heure) :
  ``data/processed/evaluation_finale_heure_par_produit.csv`` et
  ``evaluation_finale_heure_baselines.csv`` (rapport ``evaluation_finale_heure.md``)
* Classe 2 (3 produits, jour) :
  ``data/processed/evaluation_finale_classe2_synthese.csv`` et
  ``evaluation_finale_classe2_metriques.csv`` (rapport ``evaluation_finale_classe2.md``)
* Catalogue des 46 produits et mailles : ``data/processed/decision_produits.csv``

Les produits non évalués (Classe 3 et règles non-ML sans test consommé) portent
``N/A`` sur toutes les métriques : aucune valeur n'est inventée ni empruntée à
la validation.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

NA = "N/A"

RACINE = Path(__file__).resolve().parents[2]
PROCESSED = RACINE / "data" / "processed"
FIGURES = RACINE / "reports" / "figures" / "final"

# Période du test final, commune aux trois évaluations.
TEST_DEBUT = "2026-05-18"
TEST_FIN = "2026-07-27"
TEST_JOURS = 71

# --------------------------------------------------------------------------
# Traitements finaux non-ML, repris littéralement des rapports de décision.
# Chaque entrée : (classe, statut, maille, stratégie, verdict, source, commentaire)
# --------------------------------------------------------------------------

TRAITEMENTS_NON_EVALUES: dict[str, dict[str, str]] = {
    # --- Classe 1, sous-groupe B : série unique et éteinte ------------------
    "Paiement Commerçant emission": dict(
        classe="Classe 1 (sous-groupe B)",
        statut="Règle non-ML gelée — sortie de Classe 1 proposée",
        maille="jour",
        strategie="zero_marque (prévision 0 + mention « produit inactif depuis le 2025-10-20 »)",
        verdict="C — aucun apport ; ML non justifié",
        source="reports/decision_sous_groupe_B_classe1.md",
        commentaire=(
            "Série unique (corrélation 1,0000000000 avec la réception, 0 différence sur "
            "488 jours), éteinte le 2025-10-20 ; 4/4 plis non informatifs, pli 4 de volume "
            "réel nul. Test non ouvert : aucune métrique de test."
        ),
    ),
    "Paiement commerçant réception": dict(
        classe="Classe 1 (sous-groupe B)",
        statut="Règle non-ML gelée — sortie de Classe 1 proposée",
        maille="jour",
        strategie="zero_marque (identique — même série que l'émission)",
        verdict="C — aucun apport ; ML non justifié",
        source="reports/decision_sous_groupe_B_classe1.md",
        commentaire=(
            "Même série que « Paiement Commerçant emission ». Décision et paramètres "
            "identiques. Test non ouvert."
        ),
    ),
    # --- Produits étudiés individuellement, non retenus ---------------------
    "Extourne": dict(
        classe="Classe 3",
        statut="Hors périmètre prévisionnel",
        maille="jour (déclarée) — 15 min non atteignable",
        strategie="Aucune prévision fiable ; si une valeur est exigée : LGBM 15 min sur fenêtre récente, explicitement marqué non fiable",
        verdict="Aucune prévision fiable à 15 minutes",
        source="reports/test_extourne.md, reports/test_extourne_inclusion.md",
        commentaire=(
            "Aucune des 9 méthodes testées ne bat le prédicteur zéro en MAE sur aucun pli. "
            "L'inclusion au périmètre d'entraînement 15 min corrige le placement "
            "intra-journalier (4/4 plis) mais reste 37 % moins bonne que zéro. Décision "
            "provisoire, révisable si le régime post-bascule du 2026-02-28 se stabilise."
        ),
    ),
    "Paiement Vignette": dict(
        classe="Classe 3",
        statut="Hors périmètre prévisionnel",
        maille="jour",
        strategie="Aucune — besoin d'information métier préalable",
        verdict="E — non prévisible de façon fiable + F — information métier requise",
        source="reports/test_paiement_vignette.md",
        commentaire=(
            "Aucune méthode ne satisfait la règle pré-enregistrée : erreur de volume de "
            "83,3 % contre un seuil de 50 %. Une seule campagne disponible pour apprendre, "
            "et elle ne ressemble pas à celle à prévoir (29 jours d'écart, facteur 6 en niveau)."
        ),
    ),
    "Alimentation carte Floussy Tier": dict(
        classe="Classe 3",
        statut="Hors périmètre prévisionnel — rattaché au groupe G",
        maille="jour",
        strategie="Statistique de dimensionnement (taux moyen + loi de Poisson), jamais de prévision journalière datée",
        verdict="Cas D — aucune stratégie fiable (nuance cas C sur le cadre probabiliste)",
        source="reports/test_floussy_tier.md",
        commentaire=(
            "Aucune structure prédictive démontrée. La moyenne mobile perd contre zéro "
            "(IC 95 % [−0,235 ; −0,003]). Le cadre de Poisson reste la seule sortie honnête "
            "(CRPS −20 %, déviance ÷15) mais l'intensité n'est pas prévisible."
        ),
    ),
    "Alimentation Détaillant émission": dict(
        classe="Classe 3",
        statut="Hors périmètre prévisionnel",
        maille="jour",
        strategie="Aucune méthode retenue ; option documentée : B3 (moyenne par type de jour) comme estimateur d'intensité seulement",
        verdict="Règle simple insuffisante — non suffisamment prévisible au jour",
        source="reports/test_alimentation_detaillant.md",
        commentaire=(
            "B3 échoue à 4 des 6 conditions pré-enregistrées (MASE moyen 1,1182 ; ratio de "
            "volume 0,588 ; biais relatif jusqu'à −55 %). Le signal ouvré/week-end est réel "
            "et confirmé hors échantillon, mais d'amplitude trop faible. Le zéro reste imbattable."
        ),
    ),
    "Alimentation Détaillant réception": dict(
        classe="Classe 3",
        statut="Hors périmètre prévisionnel",
        maille="jour",
        strategie="Idem émission — série strictement identique",
        verdict="Règle simple insuffisante — non suffisamment prévisible au jour",
        source="reports/test_alimentation_detaillant.md",
        commentaire=(
            "Copie stricte de l'émission (55 008/55 008 créneaux, r = 1,0000000000). "
            "Une seule série évaluée ; la décision vaut identiquement pour les deux libellés."
        ),
    ),
    "Retrait Détaillant émission": dict(
        classe="Classe 3",
        statut="Hors périmètre prévisionnel — groupe H/G",
        maille="jour",
        strategie="Aucune — ne pas modéliser",
        verdict="Aucune valeur ajoutée démontrée → ne pas modéliser",
        source="reports/test_retrait_detaillant.md",
        commentaire=(
            "Ratio de volume 0,47 sur les deux plis juges (borne 0,70), couverture "
            "d'événements nulle (0/32), biais −0,25, signal ouvré/week-end instable entre plis."
        ),
    ),
    "Retrait Détaillant réception": dict(
        classe="Classe 3",
        statut="Hors périmètre prévisionnel — groupe H/G",
        maille="jour",
        strategie="Idem émission — série identique bit à bit",
        verdict="Aucune valeur ajoutée démontrée → ne pas modéliser",
        source="reports/test_retrait_detaillant.md",
        commentaire="Identiques bit à bit (55 008 créneaux, 0 différence). Une seule série analysée.",
    ),
    "Paiement Commerçant emission Confrère": dict(
        classe="Classe 3",
        statut="Exclusion temporaire du périmètre, réexamen programmé",
        maille="jour",
        strategie="Service par défaut à zéro, avec réexamen",
        verdict="Non prévisible de façon fiable — historique post-relance insuffisant",
        source="reports/test_paiement_commercant_confrere_emission.md",
        commentaire=(
            "Produit dormant 293 jours puis relancé le 2025-11-13. Aucune baseline ne bat "
            "ZERO sur aucun pli (−9,4 % à −77,2 %) ; l'oracle lui-même perd de 16 à 49 %. "
            "Niveau non stationnaire, biais changeant de signe entre plis. Produit non éteint."
        ),
    ),
    "Prélèvement CNSS": dict(
        classe="Classe 3",
        statut="Exclusion du périmètre prévisionnel — non publié",
        maille="aucune",
        strategie="Aucune — information métier manquante (date d'échéance)",
        verdict="Aucune prévision fiable — exclusion",
        source="reports/test_batch_produits.md",
        commentaire=(
            "Régime batch. Le volume est prévisible (croissance monotone ±15 %) mais la date "
            "ne l'est pas : jour du mois de 17 à 21 sans ancrage calendaire. 12 événements au "
            "total. Problème d'information manquante, pas de modélisation."
        ),
    ),
    "Paiement Télecom": dict(
        classe="Classe 3",
        statut="En attente d'arbitrage métier (D-030)",
        maille="jour",
        strategie="Aucune — aucune troncature de cycle de vie appliquée en attendant",
        verdict="Non tranché — décision métier requise",
        source="docs/decisions.md D-030, reports/synthese_features.md",
        commentaire=(
            "Plus aucune transaction depuis le 2025-11-29 ; volume de test nul, d'où "
            "actif_en_test = False aux trois mailles. Retrait de service ou retour des "
            "frais suivi d'une demande nulle : la question n'est pas tranchée."
        ),
    ),
}

# --- Groupe G : 13 produits inévaluables, même diagnostic, même traitement --
GROUPE_G = [
    "Paiement commerçant réception Confrère",
    "Alimentation Détaillant émission Tiers",
    "Alimentation Détaillant réception Tiers",
    "Transfert Wafacash",
    "CTM",
    "CASH IN EMISSION",
    "MINTROUTE",
    "CASH IN RECEPTION",
    "Réception de Regul",
    "Commerçant to commerçant emission",
    "Commerçant to commerçant réception",
    "Micro Paiement - Commerçant to commerçant Réc",
    "Micro Paiement - Commerçant to commerçant Emission",
]

COMMENTAIRES_G: dict[str, str] = {
    "Paiement commerçant réception Confrère": "35 tx / 32 jours actifs / 3 plis actifs — le moins mauvais du lot, 1,09 tx par jour actif.",
    "Alimentation Détaillant émission Tiers": "17 tx / 15 jours actifs / 1 pli actif. Miroir de la réception Tiers à une transaction orpheline près.",
    "Alimentation Détaillant réception Tiers": "16 tx / 14 jours actifs / 1 pli actif. Miroir de l'émission Tiers.",
    "Transfert Wafacash": "14 tx / 14 jours actifs / 1 pli actif. Silence de 152 j en développement, mais activité jusqu'au 2026-07-13 : rareté, pas extinction.",
    "CTM": "9 tx / 5 jours actifs / 1 pli actif. Produit naissant (1re tx le 2026-04-29).",
    "CASH IN EMISSION": "7 tx / 3 jours actifs / 1 pli actif. Naissant (2026-04-02), aucune activité connue après le 2026-04-13.",
    "MINTROUTE": "7 tx en développement / 4 jours actifs / 1 pli actif. Naissant le 2026-04-29 ; 84 tx sur la période complète.",
    "CASH IN RECEPTION": "6 tx / 2 jours actifs / 1 pli actif. Naissant, miroir de l'émission à une transaction près.",
    "Réception de Regul": "6 tx / 5 jours actifs / 1 pli actif. Seul produit du lot sans aucune activité connue après le 2025-12-23.",
    "Commerçant to commerçant emission": "3 tx en développement / 1 pli actif. 66 tx sur la période complète : la rareté ressemblait à une extinction sans en être une.",
    "Commerçant to commerçant réception": "3 tx en développement / 1 pli actif. Identique à l'émission sur les 48 192 créneaux.",
    "Micro Paiement - Commerçant to commerçant Réc": "0 transaction sur les 502 jours de développement ; 1 seule sur les 573 jours connus. Zéro cible, zéro gradient, zéro métrique.",
    "Micro Paiement - Commerçant to commerçant Emission": "0 transaction sur les 502 jours de développement ; 1 seule sur les 573 jours connus.",
}

for _p in GROUPE_G:
    TRAITEMENTS_NON_EVALUES[_p] = dict(
        classe="Classe 3 (groupe G)",
        statut="Inévaluable — hors périmètre prévisionnel",
        maille="jour (déclarée)",
        strategie="Gestion non-ML : statistique de dimensionnement, aucune prévision datée",
        verdict="Inévaluable — aucune métrique du protocole n'est définissable",
        source="reports/decision_g_produits_inevaluables.md",
        commentaire=COMMENTAIRES_G[_p],
    )


# --------------------------------------------------------------------------
# Chargement des résultats du test final
# --------------------------------------------------------------------------


def charger_resultats_test() -> dict[str, pd.DataFrame]:
    """Lit les artefacts d'évaluation finale, sans les recalculer."""
    return {
        "a_produits": pd.read_csv(PROCESSED / "evaluation_finale_par_produit.csv"),
        "a_baselines": pd.read_csv(PROCESSED / "evaluation_finale_baselines.csv"),
        "a_global": pd.read_csv(PROCESSED / "evaluation_finale_global.csv"),
        "c_produits": pd.read_csv(PROCESSED / "evaluation_finale_heure_par_produit.csv"),
        "c_baselines": pd.read_csv(PROCESSED / "evaluation_finale_heure_baselines.csv"),
        "c_global": pd.read_csv(PROCESSED / "evaluation_finale_heure_global.csv"),
        "c2_synthese": pd.read_csv(PROCESSED / "evaluation_finale_classe2_synthese.csv"),
        "c2_metriques": pd.read_csv(PROCESSED / "evaluation_finale_classe2_metriques.csv"),
        "catalogue": pd.read_csv(PROCESSED / "decision_produits.csv"),
    }


def gains_horaire_vs_mm4s() -> dict[str, float]:
    """Gain MAE (%) par produit du modèle C contre ``moyenne_mobile_4s``.

    Recalculé depuis ``evaluation_finale_heure_predictions.parquet``, qui stocke
    la cible et les prévisions de toutes les baselines sur le test final. Ce
    n'est pas une ré-évaluation : les prévisions sont lues telles quelles, jamais
    régénérées. Les valeurs reproduisent le tableau §10 du rapport horaire.
    """
    chemin = PROCESSED / "evaluation_finale_heure_predictions.parquet"
    pred = pd.read_parquet(chemin).dropna(subset=["pred_modele"])
    gains: dict[str, float] = {}
    for produit, d in pred.groupby("produit", observed=True):
        mae_modele = (d["nb_transactions"] - d["pred_modele"]).abs().mean()
        mae_baseline = (d["nb_transactions"] - d["pred_moyenne_mobile_4s"]).abs().mean()
        gains[produit] = round((1 - mae_modele / mae_baseline) * 100, 2)
    return gains


def construire_tableau_maitre(res: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Assemble la ligne unique de chacun des 46 produits."""
    lignes: list[dict] = []

    # --- Classe 1 / A : LightGBM Poisson 15 min ---------------------------
    # Gains par produit contre `moyenne_mobile_4s` : repris littéralement du
    # tableau §9 de reports/evaluation_finale_15min.md. Contrairement au modèle C,
    # aucun artefact de test ne stocke les prévisions de baseline à 15 min ; ces
    # valeurs ne sont donc pas recalculables ici et sont citées, non recalculées.
    gain_a = {
        "retrait": 87.68,
        "versement propre": 36.16,
        "mobile to mobile réception": 35.47,
        "mobile to mobile emission": 35.46,
        "mobile to mobile emission Confrère": 22.70,
        "mobile to mobile Réception Confrère": 18.67,
        "payement binga": 16.38,
        "Paiment facture": 13.82,
        "versement tiers": 12.26,
        "CMI TO WALLET": 11.02,
        "emission cash express": 10.58,
        "Micro Paiement - Paiement commerçant Réception": -53.53,
        "Micro Paiement - Paiement commerçant Emission": -54.17,
    }
    for _, r in res["a_produits"].iterrows():
        lignes.append(
            dict(
                produit=r["produit"],
                classe="Classe 1 (sous-groupe A)",
                statut="Servi par modèle ML",
                maille="15 min",
                strategie="LightGBM (modèle A, 1100 arbres, graine 42)",
                objectif="poisson",
                baseline="moyenne_mobile_4s",
                metrique_principale="MASE",
                resultat_test=round(float(r["mase"]), 4),
                mae=round(float(r["mae"]), 4),
                rmse=round(float(r["rmse"]), 4),
                biais=round(float(r["biais"]), 4),
                biais_relatif_pct=round(float(r["biais_relatif_pct"]), 2),
                gain_vs_baseline_pct=gain_a.get(r["produit"], NA),
                verdict=r["verdict"],
                source="reports/evaluation_finale_15min.md",
                commentaire=f"{int(r['n_evalues'])} créneaux évalués ; moyenne réelle {r['moyenne_reelle']:.4f}.",
            )
        )

    # --- Classe 1 / C : LightGBM Poisson horaire --------------------------
    # Recalculé à l'identique depuis les prédictions de test déjà stockées ;
    # les valeurs obtenues reproduisent le tableau §10 de evaluation_finale_heure.md.
    gain_c = gains_horaire_vs_mm4s()
    for _, r in res["c_produits"].iterrows():
        lignes.append(
            dict(
                produit=r["produit"],
                classe="Classe 1 (sous-groupe C)",
                statut="Servi par modèle ML",
                maille="heure (restitution 15 min possible par clé uniforme ÷4)",
                strategie="LightGBM (modèle C, 300 arbres, graine 42)",
                objectif="poisson",
                baseline="moyenne_mobile_4s",
                metrique_principale="MASE",
                resultat_test=round(float(r["mase"]), 4),
                mae=round(float(r["mae"]), 4),
                rmse=round(float(r["rmse"]), 4),
                biais=round(float(r["biais"]), 4),
                biais_relatif_pct=round(float(r["biais_relatif_pct"]), 2),
                gain_vs_baseline_pct=gain_c.get(r["produit"], NA),
                verdict=r["verdict"],
                source="reports/evaluation_finale_heure.md",
                commentaire=f"{int(r['n_evalues'])} heures évaluées ; moyenne réelle {r['moyenne_reelle']:.4f}.",
            )
        )

    # --- Classe 2 : règles statistiques, maille jour ----------------------
    # La baseline de décision est `moyenne_mobile_4s` pour les trois classes :
    # c'est l'outil affiché aujourd'hui par le pilotage interne. Le gain publié
    # au §7 du rapport Classe 2 est bien mesuré contre elle (vérifié par recalcul).
    baselines_c2 = dict.fromkeys(
        ["Virement reçu", "Annulation cash express", "Retour Cash Express"],
        "moyenne_mobile_4s",
    )
    verdicts_c2 = {
        "Virement reçu": "🟠 dégradé au test — conserver sous réserve (convention de date à confirmer par l'émetteur)",
        "Annulation cash express": "🟢 confirmé au test — conserver (verdict de développement reste B)",
        "Retour Cash Express": "🟢 confirmé au test — conserver",
    }
    commentaires_c2 = {
        "Virement reçu": (
            "Flux ouvré régulier + méga-batch de paie mensuel. 29/71 jours gagnés. "
            "Gain dev +84,94 % → test +15,97 % (−69,0 pp) : la convention du vendredi a "
            "échoué sur le seul cas testé. Volume de test 234 221."
        ),
        "Annulation cash express": (
            "42/71 jours gagnés, biais quasi nul (−0,034). Gain dev +5,86 % → test +16,40 %. "
            "MM7 reste battue par le lissage exponentiel au test comme en développement, "
            "ce qui confirme les deux moitiés du verdict B. Volume de test 169."
        ),
        "Retour Cash Express": (
            "35/71 jours gagnés. Gain dev +8,98 % → test +3,82 % : le gain relatif baisse "
            "alors que l'erreur absolue s'améliore (MAE 0,846 → 0,627). Volume de test 45, "
            "le bruit de tirage domine l'interprétation."
        ),
    }
    for _, r in res["c2_synthese"].iterrows():
        lignes.append(
            dict(
                produit=r["produit"],
                classe="Classe 2",
                statut="Servi par règle statistique gelée",
                maille="jour",
                strategie=r["strategie"],
                objectif=NA,
                baseline=baselines_c2[r["produit"]],
                metrique_principale="MASE",
                resultat_test=round(float(r["mase_test"]), 4),
                mae=round(float(r["mae_test"]), 4),
                rmse=round(float(r["rmse_test"]), 4),
                biais=round(float(r["biais_test"]), 4),
                biais_relatif_pct=NA,
                gain_vs_baseline_pct=round(float(r["gain_test"]) * 100, 2),
                verdict=verdicts_c2[r["produit"]],
                source="reports/evaluation_finale_classe2.md",
                commentaire=commentaires_c2[r["produit"]],
            )
        )

    # --- Produits non évalués sur le test final ---------------------------
    for produit, t in TRAITEMENTS_NON_EVALUES.items():
        lignes.append(
            dict(
                produit=produit,
                classe=t["classe"],
                statut=t["statut"],
                maille=t["maille"],
                strategie=t["strategie"],
                objectif=NA,
                baseline=NA,
                metrique_principale=NA,
                resultat_test=NA,
                mae=NA,
                rmse=NA,
                biais=NA,
                biais_relatif_pct=NA,
                gain_vs_baseline_pct=NA,
                verdict=t["verdict"],
                source=t["source"],
                commentaire=t["commentaire"],
            )
        )

    tableau = pd.DataFrame(lignes)

    # Contrôle d'exhaustivité contre le catalogue officiel.
    catalogue = set(res["catalogue"]["produit"])
    consolides = set(tableau["produit"])
    manquants = catalogue - consolides
    surnumeraires = consolides - catalogue
    if manquants or surnumeraires:
        raise AssertionError(
            f"Couverture incorrecte — manquants : {sorted(manquants)} ; "
            f"surnuméraires : {sorted(surnumeraires)}"
        )
    if tableau["produit"].duplicated().any():
        doublons = tableau.loc[tableau["produit"].duplicated(), "produit"].tolist()
        raise AssertionError(f"Produits en double : {doublons}")

    ordre = {"Classe 1 (sous-groupe A)": 0, "Classe 1 (sous-groupe C)": 1,
             "Classe 1 (sous-groupe B)": 2, "Classe 2": 3,
             "Classe 3": 4, "Classe 3 (groupe G)": 5}
    tableau = (
        tableau.assign(_o=tableau["classe"].map(ordre))
        .sort_values(["_o", "produit"])
        .drop(columns="_o")
        .reset_index(drop=True)
    )
    tableau.insert(0, "n", range(1, len(tableau) + 1))
    return tableau


__all__ = [
    "NA",
    "TEST_DEBUT",
    "TEST_FIN",
    "TEST_JOURS",
    "TRAITEMENTS_NON_EVALUES",
    "GROUPE_G",
    "charger_resultats_test",
    "construire_tableau_maitre",
]
