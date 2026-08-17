"""Evaluation finale du MODELE C GELE sur le test scelle (etape 14).

    python -m src.models.evaluate_final_heure --je-confirme-evaluation-finale

CE MODULE N'ENTRAINE RIEN, ET NE PEUT PAS ENTRAINER
----------------------------------------------------
Il ne contient **aucun appel a une fonction d'apprentissage** : ni ``lgb.train``,
ni ``lightgbm_model.entrainer``, ni ``run_final_heure.entrainer_final``, ni le
moindre ``fit``. Le booster est **relu depuis le disque** et sert uniquement a
predire. :func:`run_final_heure.sha256_fichier` — la fonction qui a scelle
l'artefact — est reappelee avant et apres l'evaluation : si le modele avait ete
touche, la comparaison echouerait.

POURQUOI UN MODULE SEPARE DE ``evaluate_final``
------------------------------------------------
Meme raison que pour l'entrainement : ``evaluate_final`` porte l'evaluation du
modele A, deja publiee, dont les garde-fous (47 variables, 13 produits, 1100
arbres, maille 15 min) sont des invariants verrouilles par les tests. Les rendre
parametrables pour accueillir C transformerait le garde-fou de A en valeur par
defaut.

Ce qui est **independant de la maille** est reutilise PAR APPEL, jamais recopie :
les garde-fous de bornes, de disjonction et d'integrite, l'analyse du biais, les
agregations et la lecture par produit viennent tels quels de
:mod:`src.models.evaluate_final`. Seul ce qui DIFFERE est redefini ici — la
maille, le contrat des 43 variables, le perimetre a 5 produits, et la reference
de backtesting horaire.

LE TEST S'OUVRE ICI, ET UNE SEULE FOIS POUR C
----------------------------------------------
Le test 2026-05-18 -> 2026-07-27 n'a jamais ete consulte par le modele C avant
cette etape : ``run_final_heure`` n'appelle jamais ``charger_test``, et son
garde-fou ``verifier_hors_test`` a ete franchi a chaque etape de l'entrainement.

L'evaluation est une **mesure**, pas une selection. Aucun resultat de ce module
ne doit servir a choisir un modele, un hyperparametre ou une variable : ce serait
retransformer le test en jeu de validation, et le chiffre publie redeviendrait
optimiste sans qu'aucune metrique ne le signale.

LES METRIQUES NE SONT PAS REDEFINIES ICI
-----------------------------------------
Tout passe par :mod:`src.evaluation.metrics`, inchange — memes definitions que
les baselines (6a), l'ablation (6c) et le backtesting horaire preparatoire. Le
SMAPE **n'est pas calcule** : il n'appartient pas au protocole du projet, qui l'a
explicitement ecarte. L'ajouter ici inventerait une metrique pour la seule
evaluation finale, apres avoir vu le test.

LE DENOMINATEUR DU MASE VIENT DU DEVELOPPEMENT
-----------------------------------------------
Comme partout ailleurs dans le projet, le denominateur du MASE et du RMSSE est le
MAE du naif saisonnier calcule **sur la periode d'entrainement**, produit par
produit — jamais sur la periode evaluee. C'est ce qui rend le MASE du test
directement comparable a celui du backtesting.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.config_loader import fixer_graines, load_config, maille_du_produit
from src.evaluation import metrics
from src.models import baseline as bl
from src.models import data_preparation as prep
from src.models import evaluate_final as ev
from src.models import lightgbm_model as lgbm
from src.models import run_baselines as rb
from src.models import run_final_heure as rfh

logger = logging.getLogger(__name__)

MAILLE = "heure"
COLONNE_CIBLE = "nb_transactions"
COLONNE_DATE = "date"
COLONNE_PREVISION = "pred_modele"

# Motif journalise a l'ouverture du test scelle. `charger_test` l'exige.
MOTIF_OUVERTURE = (
    "Evaluation finale du modele C gele models/final_heure.txt (etape 14) — "
    "premiere et unique ouverture du test scelle pour ce modele."
)

# Les memes metriques que le backtesting, dans le meme ordre. Le SMAPE n'y
# figure pas : il est ecarte du protocole du projet.
METRIQUES = ev.METRIQUES

# Baseline de decision du projet — la meme que pendant tout le developpement de
# C : c'est elle qui a servi de reference a l'ablation 6c horaire.
BASELINE_DECISION = ev.BASELINE_DECISION

SEUIL_MASE_PERFORMANT = ev.SEUIL_MASE_PERFORMANT
SEUIL_BIAIS_IMPORTANT_PCT = ev.SEUIL_BIAIS_IMPORTANT_PCT

CHEMIN_RAPPORT = Path("reports/evaluation_finale_heure.md")
CHEMIN_PREDICTIONS = Path("data/processed/evaluation_finale_heure_predictions.parquet")
CHEMIN_PAR_PRODUIT = Path("data/processed/evaluation_finale_heure_par_produit.csv")
CHEMIN_GLOBAL = Path("data/processed/evaluation_finale_heure_global.csv")
CHEMIN_BASELINES = Path("data/processed/evaluation_finale_heure_baselines.csv")
CHEMIN_TEMPOREL = Path("data/processed/evaluation_finale_heure_temporel.csv")
CHEMIN_BIAIS_HORAIRE = Path("data/processed/evaluation_finale_heure_biais_temporel.csv")
CHEMIN_BACKTEST = Path("data/processed/evaluation_finale_heure_backtest.csv")
CHEMIN_FIGURES = Path("reports/figures")

# SHA-256 publie dans les metadonnees AVANT l'ouverture du test. Repli seulement :
# la source de verite est `models/final_heure_metadonnees.json`, section
# `artefact.sha256`, ecrite par `run_final_heure.sauvegarder`.
SHA256_ATTENDU = "a509187c18af12e3be8241670dd83558b6f40fb5381bbc0889be685f1a396716"

# Le condensat est calcule par la FONCTION QUI A SCELLE l'artefact, pas par une
# reimplementation : deux implementations du meme condensat pourraient diverger.
empreinte = rfh.sha256_fichier

# Garde-fous independants de la maille, reutilises par reference.
verifier_bornes_test = ev.verifier_bornes_test
verifier_disjonction = ev.verifier_disjonction
verifier_modele_intact = ev.verifier_modele_intact
analyser_biais = ev.analyser_biais
tableau_biais_par_produit = ev.tableau_biais_par_produit
comparer_par_produit = ev.comparer_par_produit
_actifs = ev._actifs


# --- A. Garde-fous du modele ----------------------------------------------------


def charger_modele_gele(config: dict, chemin: Path | None = None) -> tuple:
    """Relit le booster C depuis le disque et verifie son contrat.

    Six controles, tous bloquants :

    1. le fichier existe ;
    2. il est relisible par LightGBM ;
    3. son SHA-256 est celui publie AVANT l'ouverture du test ;
    4. il compte exactement ``modele_final_heure.num_iterations`` arbres (300) ;
    5. il porte exactement ``n_features_attendues`` variables (43) ;
    6. les NOMS et l'ORDRE de ses variables sont ceux du contrat
       :data:`run_final_heure.FEATURES_ATTENDUES_HEURE`.

    Le controle 6 est le plus important, et il l'est **plus encore pour C que
    pour A** : les deux modeles partagent 30 noms de variables sur leurs 30
    premieres positions mais pas leur ordre (``creneau`` est 2e a l'heure, 4e a
    15 minutes). LightGBM stocke ses variables par POSITION : un modele servi sur
    un ordre different predit sans lever la moindre erreur, en lisant ``lag_1``
    la ou il attend ``creneau``. L'evaluation finale serait fausse, et rien ne le
    signalerait.

    Le controle 3 est ce qui distingue une evaluation d'un artefact gele d'une
    evaluation d'un fichier quelconque portant le bon nom.

    Raises
    ------
    FileNotFoundError, ValueError
        Au premier controle qui echoue. **Aucune metrique n'est calculee** tant
        que le modele n'est pas conforme, et le test n'est pas ouvert.
    """
    import lightgbm as lgb

    chemin = Path(chemin) if chemin is not None else rfh.chemins_sortie(config)[0]
    if not chemin.exists():
        raise FileNotFoundError(
            f"Modele C introuvable : {chemin}. L'evaluation finale porte sur "
            "l'artefact GELE de l'etape 13 ; elle ne le reconstruit pas."
        )

    try:
        modele = lgb.Booster(model_file=str(chemin))
    except Exception as erreur:  # pragma: no cover - depend de LightGBM
        raise ValueError(
            f"Modele C illisible : {chemin} ({erreur}). L'artefact est corrompu ; "
            "l'evaluation ne peut pas porter dessus."
        ) from erreur

    bloc = config.get("modele_final_heure", {})
    iterations_attendues = int(bloc.get("num_iterations", rfh.NUM_ITERATIONS))
    features_attendues = int(
        bloc.get("n_features_attendues", rfh.N_FEATURES_ATTENDUES)
    )

    condensat = empreinte(chemin)
    attendu = sha256_publie(config, chemin)
    if condensat != attendu:
        raise ValueError(
            "EMPREINTE NON CONFORME : le fichier de modele ne porte pas le "
            f"condensat publie avant l'ouverture du test.\n"
            f"  Attendu : {attendu}\n"
            f"  Obtenu  : {condensat}\n"
            "Ce n'est pas l'artefact gele a l'etape 13. Le test scelle N'EST PAS "
            "ouvert et l'evaluation est interrompue : NO-GO."
        )

    arbres = int(modele.num_trees())
    if arbres != iterations_attendues:
        raise ValueError(
            f"Le modele C compte {arbres} arbres au lieu des "
            f"{iterations_attendues} attendus. Ce n'est pas l'artefact valide a "
            "l'etape 13 ; l'evaluation est interrompue."
        )

    noms = list(modele.feature_name())
    if len(noms) != features_attendues:
        raise ValueError(
            f"Le modele C porte {len(noms)} variables au lieu des "
            f"{features_attendues} attendues."
        )
    # Le contrat d'ordre est celui du module d'entrainement, appele et non recopie.
    rfh.verifier_features_heure(noms, config=config)

    rapport = {
        "chemin": str(chemin).replace("\\", "/"),
        "existe": True,
        "lisible": True,
        "arbres": arbres,
        "arbres_attendus": iterations_attendues,
        "n_features": len(noms),
        "n_features_attendues": features_attendues,
        "ordre_features_conforme": True,
        "sha256": condensat,
        "sha256_attendu": attendu,
        "sha256_conforme": True,
    }
    logger.info(
        "Modele C gele charge : %s | %d arbres | %d variables | sha256 %s...",
        chemin, arbres, len(noms), condensat[:16],
    )
    return modele, rapport


def sha256_publie(config: dict, chemin_modele: Path) -> str:
    """Condensat de reference, lu dans les METADONNEES du modele.

    La source de verite est ``models/final_heure_metadonnees.json``, ecrit par
    :func:`run_final_heure.sauvegarder` au moment du gel — donc avant toute
    ouverture du test. La constante :data:`SHA256_ATTENDU` n'est qu'un repli, et
    les deux sont confrontees : si elles divergent, l'une des deux a ete
    reecrite, ce qui est exactement ce que le gel doit interdire.
    """
    metadonnees = charger_metadonnees(config)
    publie = str(metadonnees.get("artefact", {}).get("sha256", "")).strip()
    if not publie:
        raise ValueError(
            "Les metadonnees du modele C ne portent aucun condensat "
            "(`artefact.sha256`). Le gel de l'artefact n'est pas verifiable."
        )
    if publie != SHA256_ATTENDU:
        raise ValueError(
            "DIVERGENCE DES CONDENSATS DE REFERENCE : les metadonnees publient "
            f"{publie}, le protocole d'evaluation attend {SHA256_ATTENDU}. "
            "L'une des deux sources a ete reecrite depuis le gel ; l'evaluation "
            "est interrompue."
        )
    return publie


def charger_metadonnees(config: dict, chemin: Path | None = None) -> dict:
    """Relit les metadonnees de l'entrainement du modele C.

    Elles portent la periode d'entrainement, la liste ordonnee des variables et
    le condensat de gel : c'est ce qui permet de verifier que la matrice de test
    porte exactement les memes colonnes, dans le meme ordre, et que l'artefact
    est bien celui qui a ete scelle.
    """
    chemin = Path(chemin) if chemin is not None else rfh.chemins_sortie(config)[1]
    if not chemin.exists():
        raise FileNotFoundError(
            f"Metadonnees du modele C introuvables : {chemin}."
        )
    return json.loads(chemin.read_text(encoding="utf-8"))


def verifier_metadonnees(metadonnees: dict, conformite: dict) -> dict:
    """Confronte la fiche du modele a ce que porte reellement le booster.

    L'artefact et sa fiche doivent decrire le MEME modele. Une fiche qui annonce
    300 arbres devant un booster qui en porte 250 signalerait que l'un des deux
    a ete regenere sans l'autre.
    """
    controles = {
        "modele": (metadonnees.get("modele"), "C"),
        "maille": (metadonnees.get("maille"), MAILLE),
        "objective": (metadonnees.get("objective"), rfh.OBJECTIVE),
        "num_iterations": (metadonnees.get("num_iterations"), conformite["arbres"]),
        "arbres_construits": (
            metadonnees.get("arbres_construits"), conformite["arbres"]
        ),
        "n_features": (metadonnees.get("n_features"), conformite["n_features"]),
        "early_stopping": (metadonnees.get("early_stopping"), False),
        "validation_terminale": (metadonnees.get("validation_terminale"), False),
        "seed": (metadonnees.get("reproductibilite", {}).get("seed"), 42),
        "test_ouvert_a_l_entrainement": (
            metadonnees.get("test_scelle", {}).get("test_ouvert"), False
        ),
    }
    ecarts = {
        cle: {"metadonnees": obtenu, "attendu": attendu}
        for cle, (obtenu, attendu) in controles.items()
        if obtenu != attendu
    }
    if ecarts:
        raise ValueError(
            f"METADONNEES NON CONFORMES : {ecarts}. La fiche du modele et "
            "l'artefact ne decrivent pas le meme modele."
        )
    return {
        "metadonnees_conformes": True,
        "date_entrainement": metadonnees.get("date_entrainement"),
        "periode_entrainement": metadonnees.get("periode_entrainement"),
        **{cle: obtenu for cle, (obtenu, _) in controles.items()},
    }


# --- C. Garde-fou du perimetre --------------------------------------------------


def verifier_perimetre_test(config: dict, test: pd.DataFrame) -> dict:
    """Verifie que le test porte exactement les 5 produits servis a l'heure.

    Le perimetre est obtenu par **la meme fonction que l'entrainement** —
    :func:`run_final_heure.verifier_perimetre_heure` — et non par une liste
    recopiee : deux definitions du perimetre divergeraient tot ou tard, et le
    modele serait evalue sur une population differente de celle qu'il a apprise.

    Aucune liste de produits n'est ecrite ici : l'appartenance se decide produit
    par produit via ``maille_du_produit``, comme partout ailleurs.
    """
    presents = rfh.verifier_perimetre_heure(config, test)

    batch = set(config["modele_lgbm"].get("produits_batch", ()))
    intrus_batch = sorted(batch & set(presents))
    if intrus_batch:
        raise ValueError(
            f"Produits batch presents dans le test horaire : {intrus_batch}. Leur "
            "horodatage reflete un traitement programme, pas une demande client "
            "(D-005)."
        )

    return {
        "perimetre": lgbm.perimetre_de_la_maille(config, MAILLE),
        "n_produits": len(presents),
        "n_produits_attendus": int(
            config.get("modele_final_heure", {}).get(
                "n_produits_attendus", rfh.N_PRODUITS_ATTENDUS
            )
        ),
        "produits": presents,
        "aucun_produit_batch": True,
        "perimetre_conforme": True,
    }


# --- D. Garde-fou des variables -------------------------------------------------


def verifier_features_test(
    config: dict, test: pd.DataFrame, features_modele: list[str],
) -> dict:
    """Verifie que la matrice de test porte les 43 variables du modele C.

    Reutilise :func:`run_final_heure.verifier_features_heure` — le controle de
    l'etape 13, non recopie : colonnes interdites, prefixes ``pred_*``, effectif,
    noms et ordre. Puis constate que les colonnes retenues sur le test sont
    **exactement celles du booster gele**, dans le meme ordre.
    """
    colonnes = lgbm.colonnes_explicatives(test, config)
    rfh.verifier_features_heure(colonnes, config=config)

    if list(colonnes) != list(features_modele):
        manquantes = [f for f in features_modele if f not in colonnes]
        surnumeraires = [c for c in colonnes if c not in features_modele]
        raise ValueError(
            "Les variables du test ne correspondent pas a celles du modele C "
            "gele.\n"
            f"  Manquantes    : {manquantes}\n"
            f"  Surnumeraires : {surnumeraires}"
        )

    return {
        "n_features": len(colonnes),
        "features": list(colonnes),
        "ordre_conforme": True,
        "cible_absente_de_X": COLONNE_CIBLE not in colonnes,
        "aucune_pred_dans_X": not any(c.startswith("pred_") for c in colonnes),
        "features_conformes": True,
    }


def verifier_horizon(test: pd.DataFrame, features: list[str]) -> dict:
    """Controle de coherence du contrat d'horizon t+1. **Aucune modification.**

    Les variables retardees du test sont reconstruites depuis la cible du test
    par la definition officielle du jeu (``shift`` par produit, applique APRES
    tri sur ``(produit, date)``), puis confrontees aux colonnes reellement
    presentes. Une egalite exacte prouve que ``lag_k(t)`` porte bien ``y(t-k)``
    et jamais ``y(t+1)``.

    Le controle ne porte que sur les lignes ou la reconstruction est definie :
    en debut de test, ``lag_168`` puise dans les dernieres lignes du
    developpement, absentes du bloc reconstruit ici. Ces lignes sont comptees,
    pas jugees — l'absence d'une reference n'est pas une violation d'horizon.

    C'est une verification de l'EVALUATION, pas une correction du feature
    engineering : elle ne reecrit aucune colonne.
    """
    travail = test.sort_values(["produit", COLONNE_DATE], kind="mergesort")
    cible = travail.groupby("produit", observed=True)[COLONNE_CIBLE]

    controles = []
    for nom in [f for f in features if f.startswith("lag_")]:
        decalage = int(nom.split("_")[1])
        attendu = cible.shift(decalage).astype("float64")
        obtenu = travail[nom].astype("float64")
        comparable = attendu.notna() & obtenu.notna()
        ecarts = int(
            (
                (attendu[comparable] - obtenu[comparable]).abs() > 1e-9
            ).sum()
        )
        controles.append({
            "variable": nom,
            "n_comparables": int(comparable.sum()),
            "n_non_comparables": int((~comparable).sum()),
            "n_ecarts": ecarts,
            "conforme": ecarts == 0,
        })

    tableau = pd.DataFrame(controles)
    non_conformes = tableau[~tableau["conforme"]]
    if not non_conformes.empty:
        raise ValueError(
            "VIOLATION DU CONTRAT D'HORIZON : les variables retardees du test ne "
            "correspondent pas au passe de la cible.\n"
            f"{non_conformes.to_string(index=False)}"
        )

    return {
        "horizon_conforme": True,
        "n_variables_verifiees": int(len(tableau)),
        "detail": tableau,
    }


# --- Chargement et preparation --------------------------------------------------


def charger_jeux(config: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Charge le developpement HORAIRE et OUVRE le test scelle.

    Le developpement sert a deux choses, et a deux choses seulement :

    1. le **denominateur du MASE et du RMSSE**, calcule sur l'entrainement comme
       partout ailleurs dans le projet ;
    2. le controle de disjonction des periodes.

    Il n'est jamais reappris. Le test est ouvert par
    :func:`data_preparation.charger_test`, avec confirmation explicite et motif
    journalise — le mecanisme officiel du projet, pas un second chargeur.
    """
    df = prep.charger_variables(config, MAILLE)

    # Les baselines sont calculees sur le panel ENTIER, avant decoupage : la
    # moyenne mobile 4 semaines et le naif saisonnier du debut du test ont besoin
    # des dernieres semaines du developpement. Les calculer sur le seul test
    # laisserait indefinies les premieres semaines et fausserait la comparaison —
    # la baseline y serait evaluee sur moins de lignes que le modele. Ce n'est PAS
    # une fuite : toutes ces baselines sont en passe strict.
    df = bl.calculer_baselines(df, config, MAILLE)
    df = lgbm.preparer_categorielles(df, config)

    developpement = prep.decouper_developpement(config, df)
    test = prep.charger_test(
        config, df, je_confirme_evaluation_finale=True, motif=MOTIF_OUVERTURE,
    )
    return developpement, test


def restreindre_perimetre(config: dict, df: pd.DataFrame) -> pd.DataFrame:
    """Applique le perimetre ``produits_servis``, comme a l'entrainement."""
    return lgbm.filtrer_perimetre_entrainement(df, config, MAILLE)


def predire_test(modele, test: pd.DataFrame, features: list[str]) -> np.ndarray:
    """Previsions du modele C gele sur le test.

    Les variables sont selectionnees **par nom et dans l'ordre du booster**, pas
    dans l'ordre du DataFrame. La prevision est calculee sur TOUTES les lignes du
    perimetre, y compris celles dont la cible est masquee : c'est le module de
    metriques qui les exclut du calcul d'erreur, exactement comme pour les
    baselines. Aucune observation n'est ecartee parce qu'elle serait difficile.
    """
    manquantes = [f for f in features if f not in test.columns]
    if manquantes:
        raise ValueError(
            f"Variables absentes du test : {manquantes}. Le modele C attend "
            f"exactement ses {len(features)} variables d'entrainement."
        )
    return modele.predict(lgbm._matrice(test, features))


# --- Evaluation -----------------------------------------------------------------


def evaluer_colonne(
    config: dict,
    test: pd.DataFrame,
    developpement: pd.DataFrame,
    colonne: str,
) -> pd.DataFrame:
    """Tableau par produit d'une colonne de prevision, via ``metrics``."""
    return metrics.evaluer_par_produit(
        test, developpement, colonne, config, MAILLE,
        colonne_cible=COLONNE_CIBLE, colonne_naif="pred_naif_saisonnier",
    )


def metriques_globales(tableau: pd.DataFrame) -> dict:
    """Moyenne NON PONDEREE sur les produits actifs — c'est ``mae_projet``.

    C'est la convention d'agregation du projet (D-026) : chaque produit compte
    pour un. Elle mesure la performance **methodologique**, et c'est la seule qui
    rende le chiffre du test comparable a celui du backtesting horaire, calcule
    sous la meme convention.

    La version ponderee par le volume est produite en plus par
    :func:`metrics.agreger` et publiee a cote — mais **la metrique officielle
    reste la non ponderee**. Substituer silencieusement l'une a l'autre changerait
    la definition du critere apres avoir vu le test.
    """
    return ev.metriques_globales(tableau)


def evaluer_baselines(
    config: dict, test: pd.DataFrame, developpement: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Evalue les baselines DEJA DEFINIES du projet, sur le meme test.

    Aucune baseline nouvelle n'est creee et aucune n'est recalibree sur le test :
    la liste vient de ``config.baselines.liste`` et les previsions ont ete
    calculees par ``baseline.calculer_baselines`` en passe strict.
    """
    tableaux: dict[str, pd.DataFrame] = {}
    lignes = []
    for nom, colonne in bl.colonnes_de_prevision(config).items():
        if colonne not in test.columns:
            logger.info("Baseline %s absente du jeu (%s) : non evaluee.", nom, colonne)
            continue
        tableau = evaluer_colonne(config, test, developpement, colonne)
        tableaux[nom] = tableau
        lignes.append({"modele": nom, **metriques_globales(tableau)})
    return pd.DataFrame(lignes), tableaux


def comparer_aux_baselines(
    global_modele: dict, table_baselines: pd.DataFrame,
) -> pd.DataFrame:
    """Gain relatif du modele C sur chaque baseline, via ``metrics.gain_relatif``."""
    lignes = []
    for ligne in table_baselines.to_dict("records"):
        entree = {"modele": ligne["modele"], **{m: ligne.get(m) for m in METRIQUES}}
        for metrique in ("mae", "rmse", "mase", "rmsse"):
            gain = metrics.gain_relatif(
                ligne.get(metrique), global_modele.get(metrique)
            )
            entree[f"gain_{metrique}_pct"] = (
                round(100 * gain, 2) if np.isfinite(gain) else np.nan
            )
        lignes.append(entree)

    lignes.append({
        "modele": "modele_C",
        **{m: global_modele.get(m) for m in METRIQUES},
        **{f"gain_{m}_pct": 0.0 for m in ("mae", "rmse", "mase", "rmsse")},
    })
    return pd.DataFrame(lignes)


def comparer_baseline_par_produit(
    tableau_modele: pd.DataFrame, tableau_baseline: pd.DataFrame,
) -> pd.DataFrame:
    """MAE, MASE, RMSE et biais du modele contre la baseline, produit par produit.

    Un modele peut ameliorer la moyenne en degradant la majorite des produits :
    la regle de decision du projet impose de le voir (D-026). Aucun produit n'est
    masque, quel que soit son resultat.
    """
    colonnes = ["produit", "mae", "mase", "rmse", "biais"]
    gauche = _actifs(tableau_modele)[colonnes].rename(
        columns={c: f"{c}_modele" for c in colonnes[1:]}
    )
    droite = _actifs(tableau_baseline)[colonnes].rename(
        columns={c: f"{c}_baseline" for c in colonnes[1:]}
    )
    fusion = gauche.merge(droite, on="produit", how="inner")

    for metrique in ("mae", "mase", "rmse"):
        reference = fusion[f"{metrique}_baseline"]
        fusion[f"gain_{metrique}_pct"] = (
            100 * (reference - fusion[f"{metrique}_modele"]) / reference
        ).round(2)
    fusion["delta_mae"] = (fusion["mae_modele"] - fusion["mae_baseline"]).round(4)
    fusion["delta_biais"] = (
        fusion["biais_modele"].abs() - fusion["biais_baseline"].abs()
    ).round(4)
    fusion["modele_gagne"] = fusion["delta_mae"] < 0
    return fusion.sort_values("gain_mae_pct", ascending=False).reset_index(drop=True)


# --- Analyse temporelle et diagnostique -----------------------------------------


def analyser_temporel(
    config: dict, test: pd.DataFrame, developpement: pd.DataFrame, par: str = "semaine",
) -> pd.DataFrame:
    """Metriques par periode du test, pour juger la STABILITE.

    Le denominateur du MASE reste celui du developpement, identique pour toutes
    les periodes : le faire varier d'une semaine a l'autre rendrait les MASE
    hebdomadaires incomparables entre eux.
    """
    travail = test.copy()
    dates = pd.to_datetime(travail[COLONNE_DATE])
    if par == "semaine":
        travail["_periode"] = dates.dt.to_period("W").apply(
            lambda p: p.start_time.date().isoformat()
        )
    elif par == "mois":
        travail["_periode"] = dates.dt.to_period("M").astype(str)
    else:
        raise ValueError(f"Decoupage temporel inconnu : {par!r}.")

    lignes = []
    for periode, bloc in travail.groupby("_periode", observed=True):
        tableau = evaluer_colonne(config, bloc, developpement, COLONNE_PREVISION)
        mesures = metriques_globales(tableau)
        baseline = evaluer_colonne(
            config, bloc, developpement, f"pred_{BASELINE_DECISION}",
        )
        mesures_baseline = metriques_globales(baseline)
        gain = metrics.gain_relatif(mesures_baseline.get("mae"), mesures.get("mae"))
        lignes.append({
            "periode": periode,
            "n_jours": int(
                pd.to_datetime(bloc[COLONNE_DATE]).dt.normalize().nunique()
            ),
            "n_lignes": int(len(bloc)),
            **{m: round(v, 4) for m, v in mesures.items()},
            f"mae_{BASELINE_DECISION}": round(mesures_baseline.get("mae", np.nan), 4),
            "gain_mae_pct": round(100 * gain, 2) if np.isfinite(gain) else np.nan,
        })
    return pd.DataFrame(lignes).sort_values("periode").reset_index(drop=True)


def _erreurs(test: pd.DataFrame) -> pd.DataFrame:
    """Table des erreurs ligne a ligne, sur les seules lignes evaluables.

    Les cibles masquees sont exclues, jamais comptees comme des zeros : c'est la
    regle du module de metriques, reprise ici pour que les diagnostics portent
    exactement sur les lignes qui ont produit les chiffres publies.
    """
    travail = test[test[COLONNE_CIBLE].notna() & test[COLONNE_PREVISION].notna()].copy()
    travail["erreur"] = travail[COLONNE_PREVISION] - travail[COLONNE_CIBLE].astype(float)
    travail["erreur_absolue"] = travail["erreur"].abs()
    return travail


def analyser_biais_temporel(test: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Biais et MAE ventiles par heure, jour de semaine et semaine.

    **Diagnostic uniquement.** Un biais concentre sur quelques heures ne justifie
    aucun recalage : corriger apres avoir vu le test reviendrait a ajuster le
    modele sur le test.
    """
    erreurs = _erreurs(test)
    dates = pd.to_datetime(erreurs[COLONNE_DATE])
    erreurs = erreurs.assign(
        _heure=dates.dt.hour,
        _jour_semaine=dates.dt.dayofweek,
        _semaine=dates.dt.to_period("W").apply(
            lambda p: p.start_time.date().isoformat()
        ),
    )

    tables = {}
    for cle, colonne in (
        ("heure", "_heure"), ("jour_semaine", "_jour_semaine"), ("semaine", "_semaine"),
    ):
        tables[cle] = (
            erreurs.groupby(colonne, observed=True)
            .agg(
                n=("erreur", "size"),
                reel_moyen=(COLONNE_CIBLE, "mean"),
                prevu_moyen=(COLONNE_PREVISION, "mean"),
                mae=("erreur_absolue", "mean"),
                biais=("erreur", "mean"),
            )
            .reset_index()
            .rename(columns={colonne: cle})
            .round(4)
        )
    return tables


def analyser_zeros(test: pd.DataFrame) -> pd.DataFrame:
    """Performance sur ``y = 0`` et sur ``y > 0``, globale et par produit.

    Les deux regimes ne posent pas la meme question : sur ``y = 0`` l'erreur est
    la prevision elle-meme (une fausse alerte), sur ``y > 0`` elle mesure la
    capacite a restituer le volume. Une perte de Poisson equilibre les deux ; la
    ventilation dit ou le compromis s'est place.
    """
    erreurs = _erreurs(test)
    erreurs["_regime"] = np.where(
        erreurs[COLONNE_CIBLE].astype(float) > 0, "y > 0", "y = 0",
    )

    lignes = []
    for cle, bloc in erreurs.groupby(["produit", "_regime"], observed=True):
        produit, regime = cle
        lignes.append({
            "produit": str(produit),
            "regime": regime,
            "n": int(len(bloc)),
            "part_pct": np.nan,
            "reel_moyen": round(float(bloc[COLONNE_CIBLE].mean()), 4),
            "prevu_moyen": round(float(bloc[COLONNE_PREVISION].mean()), 4),
            "mae": round(float(bloc["erreur_absolue"].mean()), 4),
            "biais": round(float(bloc["erreur"].mean()), 4),
        })
    for regime, bloc in erreurs.groupby("_regime", observed=True):
        lignes.append({
            "produit": "TOUS", "regime": regime, "n": int(len(bloc)),
            "part_pct": round(100 * len(bloc) / len(erreurs), 2),
            "reel_moyen": round(float(bloc[COLONNE_CIBLE].mean()), 4),
            "prevu_moyen": round(float(bloc[COLONNE_PREVISION].mean()), 4),
            "mae": round(float(bloc["erreur_absolue"].mean()), 4),
            "biais": round(float(bloc["erreur"].mean()), 4),
        })

    tableau = pd.DataFrame(lignes)
    effectifs = tableau.groupby("produit", observed=True)["n"].transform("sum")
    tableau["part_pct"] = tableau["part_pct"].fillna(
        (100 * tableau["n"] / effectifs).round(2)
    )
    return tableau.sort_values(["produit", "regime"]).reset_index(drop=True)


def distribution_erreurs(test: pd.DataFrame) -> pd.DataFrame:
    """Quantiles de l'erreur signee et de l'erreur absolue, par produit.

    Le MAE est une moyenne : il ne dit pas si l'erreur vient d'un ecart constant
    ou de quelques creneaux tres manques. Les quantiles le disent.
    """
    erreurs = _erreurs(test)
    quantiles = [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]

    lignes = []
    for produit, bloc in list(erreurs.groupby("produit", observed=True)) + [
        ("TOUS", erreurs)
    ]:
        entree = {"produit": str(produit), "n": int(len(bloc))}
        for q in quantiles:
            entree[f"erreur_q{int(q * 100):02d}"] = round(
                float(bloc["erreur"].quantile(q)), 4
            )
        entree["erreur_abs_moyenne"] = round(float(bloc["erreur_absolue"].mean()), 4)
        entree["erreur_abs_q95"] = round(float(bloc["erreur_absolue"].quantile(0.95)), 4)
        entree["erreur_abs_max"] = round(float(bloc["erreur_absolue"].max()), 4)
        lignes.append(entree)
    return pd.DataFrame(lignes)


# --- Periodes particulieres -----------------------------------------------------


def analyser_periodes_connues(config: dict, test: pd.DataFrame) -> pd.DataFrame:
    """Performance sur les periodes DEJA identifiees par le projet.

    **Aucun regime nouveau n'est invente**, et rien n'est exclu : la ventilation
    se lit sur les variables calendaires deja presentes dans le jeu — celles-la
    memes que le modele a apprises. L'evenement de mars 2026 est hors de la
    periode de test (2026-05-18 -> 2026-07-27) ; conformement a la decision
    prise, il reste dans l'historique d'entrainement, sans feature dediee et sans
    exclusion.
    """
    erreurs = _erreurs(test)
    dates = pd.to_datetime(erreurs[COLONNE_DATE])

    regimes = {
        "ensemble du test": pd.Series(True, index=erreurs.index),
        "Ramadan": erreurs.get(
            "est_ramadan", pd.Series(0, index=erreurs.index)
        ).astype(float) > 0,
        "Aid al-Adha (est_aid_adha)": erreurs.get(
            "est_aid_adha", pd.Series(0, index=erreurs.index)
        ).astype(float) > 0,
        "jours feries": erreurs.get(
            "est_ferie", pd.Series(0, index=erreurs.index)
        ).astype(float) > 0,
        "week-end": erreurs.get(
            "est_weekend", pd.Series(0, index=erreurs.index)
        ).astype(float) > 0,
        "jours ouvres": erreurs.get(
            "est_weekend", pd.Series(0, index=erreurs.index)
        ).astype(float) == 0,
        "posterieur a mars 2026": dates >= pd.Timestamp("2026-03-21"),
    }

    lignes = []
    for nom, masque in regimes.items():
        bloc = erreurs[masque.to_numpy()]
        lignes.append({
            "periode": nom,
            "n": int(len(bloc)),
            "n_jours": (
                int(pd.to_datetime(bloc[COLONNE_DATE]).dt.normalize().nunique())
                if len(bloc) else 0
            ),
            "reel_moyen": round(float(bloc[COLONNE_CIBLE].mean()), 4) if len(bloc) else np.nan,
            "mae": round(float(bloc["erreur_absolue"].mean()), 4) if len(bloc) else np.nan,
            "biais": round(float(bloc["erreur"].mean()), 4) if len(bloc) else np.nan,
            "presente_dans_le_test": len(bloc) > 0,
        })
    return pd.DataFrame(lignes)


# --- Comparaison au backtesting -------------------------------------------------

# Reference du backtesting horaire preparatoire a `num_iterations = 300`, sous la
# convention `mae_projet` (moyenne NON PONDEREE par produit, D-026), moyenne sur
# les 4 plis officiels. Recopie de reports/audit_modele_A_preparation_C.md §C3 :
# c'est un chiffre PUBLIE avant l'ouverture du test, et il n'est pas recalcule —
# relancer le backtesting est explicitement exclu de cette etape.
BACKTESTING_HEURE_300 = {
    "mae": 0.6532,
    "biais": -0.0241,
    "ratio_volume": 0.966,
}

# Reference PAR PRODUIT : ablation 6c, maille `heure`, perimetre
# `produits_servis` — le dispositif qui a etabli que les 5 produits gagnent leur
# baseline a cette maille. Lue depuis l'artefact, jamais retranscrite a la main.
CHEMIN_BACKTEST_PAR_PRODUIT = Path("data/processed/ablation_6c_comparaison.csv")


def backtest_par_produit() -> pd.DataFrame:
    """MAE de backtesting par produit, lue depuis l'artefact de l'ablation 6c.

    La lecture depuis le fichier plutot qu'une recopie dans le code est
    deliberee : une transcription manuelle serait invérifiable et pourrait
    diverger du rapport publie.
    """
    if not CHEMIN_BACKTEST_PAR_PRODUIT.exists():
        logger.warning(
            "Artefact de backtesting par produit absent (%s) : la comparaison "
            "par produit backtest/test ne sera pas produite.",
            CHEMIN_BACKTEST_PAR_PRODUIT,
        )
        return pd.DataFrame()

    tableau = pd.read_csv(CHEMIN_BACKTEST_PAR_PRODUIT, encoding="utf-8")
    retenu = tableau[
        (tableau["maille"] == MAILLE) & (tableau["perimetre"] == "produits_servis")
    ]
    return retenu[["produit", "mae_modele", "mae_moyenne_mobile_4s"]].rename(
        columns={
            "mae_modele": "mae_backtest",
            "mae_moyenne_mobile_4s": "mae_backtest_baseline",
        }
    ).reset_index(drop=True)


def comparer_au_backtesting(global_modele: dict) -> pd.DataFrame:
    """Confronte les metriques globales du test a celles du backtesting.

    C'est la question de la **generalisation**. Les deux chiffres partagent la
    convention d'agregation (moyenne non ponderee par produit) et la regle du
    denominateur du MASE, mais ne sont pas identiques par construction : le
    backtesting moyenne 4 plis de 56 jours a l'interieur du developpement, le
    test est une periode unique de 71 jours qui suit l'entrainement. Un ecart
    n'est donc pas mecaniquement un defaut de generalisation — il peut refleter
    la difficulte propre de la periode de test.
    """
    lignes = []
    for metrique, reference in BACKTESTING_HEURE_300.items():
        test = global_modele.get(metrique)
        if test is None or not np.isfinite(test):
            continue
        ecart = float(test) - reference
        lignes.append({
            "metrique": metrique,
            "backtest_300_iterations": round(reference, 4),
            "test_final": round(float(test), 4),
            "ecart": round(ecart, 4),
            "ecart_pct": round(100 * ecart / reference, 2) if reference else np.nan,
        })
    return pd.DataFrame(lignes)


def comparer_generalisation(tableau_modele: pd.DataFrame) -> pd.DataFrame:
    """Ecart test / backtest par produit — analyse de generalisation.

    ``ecart_pct`` positif = le test est **plus mauvais** que le backtesting.
    Cette analyse est **descriptive** : elle nomme les produits stables et les
    produits fragiles, elle ne declenche aucune correction.
    """
    reference = backtest_par_produit()
    if reference.empty:
        return pd.DataFrame()

    mesure = _actifs(tableau_modele)[["produit", "mae", "mase", "biais"]].rename(
        columns={"mae": "mae_test", "mase": "mase_test", "biais": "biais_test"}
    )
    fusion = mesure.merge(reference, on="produit", how="left")
    fusion["ecart_mae"] = (fusion["mae_test"] - fusion["mae_backtest"]).round(4)
    fusion["ecart_pct"] = (
        100 * (fusion["mae_test"] - fusion["mae_backtest"]) / fusion["mae_backtest"]
    ).round(2)
    fusion["lecture"] = np.where(
        fusion["ecart_pct"].isna(), "sans reference",
        np.where(
            fusion["ecart_pct"] <= 0, "meilleur qu'au backtest",
            np.where(fusion["ecart_pct"] <= 10, "stable", "fragile"),
        ),
    )
    return fusion.sort_values("ecart_pct").reset_index(drop=True)


def classer_produits(tableau: pd.DataFrame) -> pd.DataFrame:
    """Tableau par produit enrichi d'un verdict de LECTURE.

    Convention de presentation destinee a empecher qu'un mauvais produit
    disparaisse derriere la moyenne — **elle n'ecarte aucun produit et ne
    selectionne rien**.
    """
    return ev.classer_produits(tableau)


# --- Visualisations -------------------------------------------------------------


def produire_figures(
    bloc: dict, test: pd.DataFrame, dossier: Path = CHEMIN_FIGURES,
) -> list[Path]:
    """Graphiques du rapport final. Matplotlib, sans decoration inutile.

    Six figures : MAE par produit, gain sur la baseline, reel contre prevu dans
    le temps pour chaque produit, distribution des erreurs, biais par produit,
    erreur par heure.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dossier = Path(dossier)
    dossier.mkdir(parents=True, exist_ok=True)
    produits = list(bloc["par_produit"]["produit"])
    ecrites: list[Path] = []

    def _sauver(figure, nom: str) -> None:
        chemin = dossier / nom
        figure.tight_layout()
        figure.savefig(chemin, dpi=140)
        plt.close(figure)
        ecrites.append(chemin)

    # 1. MAE par produit, modele contre baseline de decision.
    compare = bloc["comparaison_par_produit"]
    if not compare.empty:
        figure, axe = plt.subplots(figsize=(9, 4.5))
        rangs = np.arange(len(compare))
        largeur = 0.4
        axe.bar(rangs - largeur / 2, compare["mae_modele"], largeur, label="modele C")
        axe.bar(
            rangs + largeur / 2, compare["mae_baseline"], largeur,
            label=BASELINE_DECISION,
        )
        axe.set_xticks(rangs)
        axe.set_xticklabels(compare["produit"], rotation=30, ha="right", fontsize=8)
        axe.set_ylabel("MAE (transactions/heure)")
        axe.set_title("MAE par produit — test final 2026-05-18 → 2026-07-27")
        axe.legend()
        _sauver(figure, "evaluation_finale_heure_mae_par_produit.png")

        # 2. Gain relatif sur la baseline.
        figure, axe = plt.subplots(figsize=(9, 4.5))
        couleurs = ["#2a7", "#c33"]
        axe.barh(
            compare["produit"], compare["gain_mae_pct"],
            color=[couleurs[0] if g > 0 else couleurs[1] for g in compare["gain_mae_pct"]],
        )
        axe.axvline(0, color="black", linewidth=0.8)
        axe.set_xlabel(f"gain MAE sur {BASELINE_DECISION} (%)")
        axe.set_title("Gain par rapport à la baseline métier")
        axe.tick_params(axis="y", labelsize=8)
        _sauver(figure, "evaluation_finale_heure_gain_baseline.png")

    # 3. Reel contre prevu dans le temps, un panneau par produit (moyenne
    #    journaliere : 71 jours restent lisibles, 1 704 points par produit non).
    erreurs = _erreurs(test)
    figure, axes = plt.subplots(
        len(produits), 1, figsize=(11, 2.3 * len(produits)), sharex=True,
    )
    axes = np.atleast_1d(axes)
    for axe, produit in zip(axes, produits):
        bloc_produit = erreurs[erreurs["produit"] == produit]
        journalier = (
            bloc_produit.assign(
                _jour=pd.to_datetime(bloc_produit[COLONNE_DATE]).dt.normalize()
            )
            .groupby("_jour", observed=True)[[COLONNE_CIBLE, COLONNE_PREVISION]]
            .sum()
        )
        axe.plot(journalier.index, journalier[COLONNE_CIBLE], label="réel", linewidth=1)
        axe.plot(
            journalier.index, journalier[COLONNE_PREVISION], label="prévu",
            linewidth=1, linestyle="--",
        )
        axe.set_title(produit, fontsize=9)
        axe.set_ylabel("transactions/jour", fontsize=8)
    axes[0].legend(fontsize=8)
    axes[-1].set_xlabel("date")
    figure.suptitle("Réel contre prévu — volumes journaliers reconstitués", y=1.0)
    _sauver(figure, "evaluation_finale_heure_reel_vs_prevu.png")

    # 4. Distribution des erreurs.
    figure, (gauche, droite) = plt.subplots(1, 2, figsize=(11, 4))
    borne = float(erreurs["erreur"].abs().quantile(0.99))
    gauche.hist(
        erreurs["erreur"].clip(-borne, borne), bins=60, color="#446", edgecolor="none",
    )
    gauche.axvline(0, color="black", linewidth=0.8)
    gauche.set_title("Erreur signée (prévu − réel), tronquée au 99ᵉ centile")
    gauche.set_xlabel("erreur")
    droite.hist(
        erreurs["erreur_absolue"].clip(upper=borne), bins=60, color="#864",
        edgecolor="none",
    )
    droite.set_title("Erreur absolue")
    droite.set_xlabel("|erreur|")
    droite.set_yscale("log")
    _sauver(figure, "evaluation_finale_heure_distribution_erreurs.png")

    # 5. Biais par produit.
    biais_produit = bloc["biais_par_produit"]
    figure, axe = plt.subplots(figsize=(9, 4))
    axe.barh(
        biais_produit["produit"], biais_produit["biais"],
        color=["#c33" if b < 0 else "#2a7" for b in biais_produit["biais"]],
    )
    axe.axvline(0, color="black", linewidth=0.8)
    axe.set_xlabel("biais moyen (prévu − réel), transactions/heure")
    axe.set_title("Biais par produit — négatif = sous-prévision")
    axe.tick_params(axis="y", labelsize=8)
    _sauver(figure, "evaluation_finale_heure_biais_par_produit.png")

    # 6. Erreur par heure de la journee.
    par_heure = bloc["biais_temporel"]["heure"]
    figure, axe = plt.subplots(figsize=(9, 4))
    axe.plot(par_heure["heure"], par_heure["mae"], marker="o", label="MAE")
    axe.plot(
        par_heure["heure"], par_heure["biais"], marker="s", linestyle="--",
        label="biais",
    )
    axe.axhline(0, color="black", linewidth=0.8)
    axe.set_xlabel("heure de la journée")
    axe.set_ylabel("transactions")
    axe.set_title("Erreur par heure — diagnostic")
    axe.set_xticks(range(0, 24, 2))
    axe.legend()
    _sauver(figure, "evaluation_finale_heure_erreur_par_heure.png")

    logger.info("Figures ecrites : %d dans %s", len(ecrites), dossier)
    return ecrites


# --- Orchestration --------------------------------------------------------------


def mener_evaluation(config: dict) -> dict:
    """Evaluation finale complete du modele C gele. **Aucun apprentissage.**"""
    logger.info("=" * 70)
    logger.info("EVALUATION FINALE — MODELE C gele, maille %s", MAILLE)
    logger.info("=" * 70)

    # --- A. Garde-fous du modele, AVANT toute lecture du test.
    modele, conformite = charger_modele_gele(config)
    metadonnees = charger_metadonnees(config)
    controle_metadonnees = verifier_metadonnees(metadonnees, conformite)
    features = list(modele.feature_name())
    empreinte_initiale = conformite["sha256"]

    if list(metadonnees.get("features", [])) != features:
        raise ValueError(
            "Les variables des metadonnees ne correspondent pas a celles du "
            "booster. L'artefact et sa fiche ne decrivent pas le meme modele."
        )

    debut_declare = str(config["decoupage"]["date_debut_test"])
    if pd.Timestamp(debut_declare) != pd.Timestamp("2026-05-18"):
        raise ValueError(
            f"La date de debut du test declaree vaut {debut_declare} et non "
            "2026-05-18. Le perimetre du test evalue doit etre celui du protocole."
        )

    logger.warning("PRE-TEST CHECK franchi — ouverture du test scelle.")

    # --- Chargement. Le test s'ouvre ici, une seule fois.
    developpement, test = charger_jeux(config)
    developpement = restreindre_perimetre(config, developpement)
    test = restreindre_perimetre(config, test)

    # --- B, C, D. Garde-fous du test, du perimetre, des variables, de l'horizon.
    bornes = verifier_bornes_test(config, test)
    disjonction = verifier_disjonction(developpement, test)
    perimetre = verifier_perimetre_test(config, test)
    controle_features = verifier_features_test(config, test, features)
    horizon = verifier_horizon(test, features)

    logger.info(
        "Garde-fous franchis : test %s -> %s (%d jours, %d lignes), %d produits, "
        "%d variables.",
        bornes["min_date_test"], bornes["max_date_test"], bornes["n_jours"],
        bornes["n_lignes"], perimetre["n_produits"], controle_features["n_features"],
    )

    # --- Previsions du modele gele, sur TOUTES les lignes du perimetre.
    test = test.assign(**{COLONNE_PREVISION: predire_test(modele, test, features)})

    # --- Metriques.
    tableau_modele = evaluer_colonne(config, test, developpement, COLONNE_PREVISION)
    global_modele = metriques_globales(tableau_modele)
    agregations = metrics.agreger(_actifs(tableau_modele), list(METRIQUES))

    table_baselines, tableaux_baselines = evaluer_baselines(config, test, developpement)
    comparaison = comparer_aux_baselines(global_modele, table_baselines)

    tableau_baseline_decision = tableaux_baselines.get(BASELINE_DECISION)
    par_produit_compare = (
        comparer_baseline_par_produit(tableau_modele, tableau_baseline_decision)
        if tableau_baseline_decision is not None else pd.DataFrame()
    )

    # --- Verification finale : le modele n'a pas bouge.
    integrite = verifier_modele_intact(Path(conformite["chemin"]), empreinte_initiale)

    return {
        "conformite_modele": conformite,
        "integrite": integrite,
        "metadonnees": metadonnees,
        "controle_metadonnees": controle_metadonnees,
        "bornes": bornes,
        "disjonction": disjonction,
        "perimetre": perimetre,
        "controle_features": controle_features,
        "horizon": horizon,
        "global": global_modele,
        "agregations": agregations,
        "par_produit": classer_produits(tableau_modele),
        "tableau_brut": tableau_modele,
        "baselines": table_baselines,
        "comparaison_baselines": comparaison,
        "comparaison_par_produit": par_produit_compare,
        "backtesting": comparer_au_backtesting(global_modele),
        "generalisation": comparer_generalisation(tableau_modele),
        "biais": analyser_biais(tableau_modele),
        "biais_par_produit": tableau_biais_par_produit(tableau_modele),
        "biais_temporel": analyser_biais_temporel(test),
        "distribution_erreurs": distribution_erreurs(test),
        "zeros": analyser_zeros(test),
        "periodes": analyser_periodes_connues(config, test),
        "temporel": analyser_temporel(config, test, developpement, "semaine"),
        "test": test,
    }


def sauvegarder_predictions(
    test: pd.DataFrame, chemin: Path = CHEMIN_PREDICTIONS,
) -> Path:
    """Ecrit les previsions du test dans un artefact SEPARE du modele.

    Toutes les lignes du perimetre officiel sont conservees, y compris celles
    dont la cible est masquee : les retirer ici reviendrait a publier un artefact
    qui ne permet plus de recalculer les chiffres du rapport.
    """
    colonnes = [
        COLONNE_DATE, "produit", COLONNE_CIBLE, COLONNE_PREVISION,
        *[c for c in test.columns if c.startswith("pred_") and c != COLONNE_PREVISION],
    ]
    presentes = [c for c in colonnes if c in test.columns]
    sortie = test[presentes].sort_values(["produit", COLONNE_DATE]).reset_index(drop=True)

    chemin = Path(chemin)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    sortie.to_parquet(chemin, index=False)
    logger.info("Previsions ecrites : %s (%d lignes)", chemin, len(sortie))
    return chemin


def _lecture_globale(bloc: dict) -> dict:
    """Les chiffres de synthese qui servent a rediger la conclusion."""
    comparaison = bloc["comparaison_baselines"]
    ligne = comparaison[comparaison["modele"] == BASELINE_DECISION]

    def _gain(nom: str) -> float:
        return float(ligne[f"gain_{nom}_pct"].iloc[0]) if not ligne.empty else np.nan

    par_produit = bloc["par_produit"]
    compare = bloc["comparaison_par_produit"]
    temporel = bloc["temporel"]
    generalisation = bloc["generalisation"]

    return {
        "gain_mae_pct": _gain("mae"),
        "gain_mase_pct": _gain("mase"),
        "gain_rmse_pct": _gain("rmse"),
        "n_performants": int((par_produit["verdict"] == "performant").sum()),
        "n_faibles": int((par_produit["verdict"] == "faible").sum()),
        "n_produits": int(len(par_produit)),
        "n_gagnes_baseline": (
            int(compare["modele_gagne"].sum()) if not compare.empty else 0
        ),
        "n_compares": int(len(compare)),
        "gain_mae_pct_min": (
            float(temporel["gain_mae_pct"].min()) if not temporel.empty else np.nan
        ),
        "gain_mae_pct_max": (
            float(temporel["gain_mae_pct"].max()) if not temporel.empty else np.nan
        ),
        "n_periodes": int(len(temporel)),
        "n_periodes_gagnees": (
            int((temporel["gain_mae_pct"] > 0).sum()) if not temporel.empty else 0
        ),
        "n_fragiles": (
            int((generalisation["lecture"] == "fragile").sum())
            if not generalisation.empty else 0
        ),
        "meilleur_produit": (
            str(par_produit.iloc[0]["produit"]) if not par_produit.empty else "—"
        ),
        "pire_produit": (
            str(par_produit.iloc[-1]["produit"]) if not par_produit.empty else "—"
        ),
    }


def ecrire_rapport(bloc: dict, chemin: Path = CHEMIN_RAPPORT) -> Path:
    """Redige reports/evaluation_finale_heure.md."""
    morceaux: list[str] = []
    ajouter = morceaux.append

    lecture = _lecture_globale(bloc)
    conformite = bloc["conformite_modele"]
    metadonnees = bloc["metadonnees"]
    bornes = bloc["bornes"]
    perimetre = bloc["perimetre"]
    biais = bloc["biais"]
    periode = metadonnees["periode_entrainement"]
    hyper = metadonnees["hyperparametres"]
    global_modele = bloc["global"]

    ajouter(f"""# Évaluation finale — Modèle C

**Stage PFA Wafacash Maroc — prévision de l'activité MyWafacash multi-produits**

> **Le test a été ouvert ici pour la première et unique fois pour le modèle C.**
> Le modèle évalué est l'artefact **gelé** de l'étape 13 : il n'a pas été
> réentraîné, et son empreinte SHA-256 est identique avant et après l'évaluation.

**Ce rapport est une mesure, pas une sélection.** Aucun de ses chiffres ne doit
servir à choisir un modèle, un hyperparamètre ou une variable : ce serait
retransformer le test en jeu de validation, et le chiffre publié redeviendrait
optimiste sans qu'aucune métrique ne le signale.

---

## 1. Objectif

Mesurer, une fois et définitivement, la performance hors échantillon du modèle C
sur la période scellée **2026-05-18 → 2026-07-27**, et la confronter à la
baseline métier du projet ainsi qu'aux résultats de backtesting obtenus pendant
le développement.

Cette étape ne cherche ni à améliorer le modèle, ni à choisir entre plusieurs
configurations. Le modèle C est gelé ; le chiffre obtenu ici est son résultat
officiel, quel qu'il soit.

## 2. Modèle évalué

**C — modèle final horaire**, LightGBM global multi-produits sous perte de
Poisson, servant les 5 produits dont la maille de service est l'heure.

| Élément | Valeur |
|---|---|
| Artefact | `{conformite['chemin']}` |
| Métadonnées | `models/final_heure_metadonnees.json` |
| Entraîné le | {metadonnees.get('date_entrainement')} |
| Maille | `{MAILLE}` |
| Périmètre | `{perimetre['perimetre']}` (D-059) |

## 3. Configuration gelée

| Élément | Valeur |
|---|---|
| `objective` | `{metadonnees['objective']}` |
| `metric` | `{metadonnees['metric']}` (D-064) |
| `num_iterations` | **{metadonnees['num_iterations']}**, fixe |
| Arbres réellement présents | **{conformite['arbres']}** |
| Arrêt anticipé | {metadonnees['early_stopping']} |
| Validation terminale | {metadonnees['validation_terminale']} |
| Variables | **{metadonnees['n_features']}** |
| Produits | **{metadonnees['n_produits']}** |
| `learning_rate` | {hyper.get('learning_rate')} |
| `num_leaves` | {hyper.get('num_leaves')} |
| `min_data_in_leaf` | {hyper.get('min_data_in_leaf')} |
| `feature_fraction` | {hyper.get('feature_fraction')} |
| `bagging_fraction` | {hyper.get('bagging_fraction')} |
| `bagging_freq` | {hyper.get('bagging_freq')} |
| `lambda_l2` | {hyper.get('lambda_l2')} |
| Graine | {metadonnees['reproductibilite']['seed']} |
| Période d'entraînement | **{periode['debut']} → {periode['fin']}** ({periode['n_jours']} jours, {periode['n_lignes']:,} lignes) |

Le nombre d'itérations n'a pas été choisi sur le test : il vient du backtesting
horaire préparatoire sur les 4 plis officiels, sous la règle pré-enregistrée du
modèle A (regret moyen minimal sur `mae_projet`). Regret moyen 0,176 %, regret
max 0,615 %.

## 4. Vérification SHA-256 pré-test

Le condensat a été calculé **avant** toute lecture du test, et comparé à celui
publié dans les métadonnées au moment du gel.

```
PRE-TEST CHECK
----------------
SHA          : OK   {conformite['sha256']}
Features     : OK   {conformite['n_features']} / {conformite['n_features_attendus'] if 'n_features_attendus' in conformite else conformite['n_features_attendues']}
Ordre        : OK   contrat run_final_heure.FEATURES_ATTENDUES_HEURE
Arbres       : OK   {conformite['arbres']} / {conformite['arbres_attendus']}
Objective    : OK   {metadonnees['objective']}
Dates        : OK   début du test = {bornes['debut_test_declare']}
Métadonnées  : OK   fiche et booster décrivent le même modèle
```

Le contrôle de l'ordre des variables n'est pas un excès de zèle : les modèles A
et C partagent 30 noms de variables sur leurs 30 premières positions **mais pas
leur ordre** — `creneau` est en 2ᵉ position à l'heure et en 4ᵉ à 15 minutes.
LightGBM stocke ses variables par position ; un jeu servi dans le mauvais ordre
prédirait faux sans lever la moindre erreur.

## 5. Périmètre du test

**{bornes['min_date_test']} → {bornes['max_date_test']}** — {bornes['n_jours']} jours,
**{bornes['n_lignes']:,} lignes**, **{perimetre['n_produits']} produits**.

| Contrôle | Résultat |
|---|---|
| `min(date test)` ≥ {bornes['debut_test_declare']} | ✅ {bornes['min_date_test']} |
| `max(date test)` ≤ {bornes['fin_test_declaree']} | ✅ {bornes['max_date_test']} |
| `max(date dév.)` < `min(date test)` | ✅ écart {bloc['disjonction']['ecart_heures']} h |
| Produits hors maille horaire | ✅ aucun |
| Produits batch | ✅ aucun |

Produits évalués : {', '.join(f'`{p}`' for p in perimetre['produits'])}.

## 6. Ouverture du test

> **Le test final est ouvert à partir de cette étape uniquement.**

L'ouverture passe par le mécanisme officiel du projet,
`data_preparation.charger_test`, qui exige une confirmation explicite
(`je_confirme_evaluation_finale=True`) et journalise le motif de chaque appel.
Aucun second mécanisme de chargement n'a été créé pour cette étape.

Le modèle C n'avait jamais vu ce test : `run_final_heure` n'appelle jamais
`charger_test`, et son garde-fou `verifier_hors_test` a été franchi à chaque
étape de l'entraînement. Les métadonnées du gel portent
`test_scelle.test_ouvert = false`.

## 7. Méthodologie

**Les variables du test sont construites par le pipeline qui a servi à
l'entraînement**, sans aucune modification : `charger_variables` lit le même
Parquet horaire, `colonnes_explicatives` rend les mêmes {bloc['controle_features']['n_features']} colonnes,
et `run_final_heure.verifier_features_heure` — le contrôle de l'étape 13,
appelé et non recopié — vérifie noms **et** ordre. Aucune variable n'a été
ajoutée : ni `ratio_*`, ni `delta_*`, ni interaction Ramadan × créneau.

**Contrôle d'horizon.** Les {bloc['horizon']['n_variables_verifiees']} variables retardées du test ont été
reconstruites depuis le passé de la cible et confrontées aux colonnes présentes :
aucun écart. `lag_k(t)` porte bien `y(t−k)`, jamais `y(t+1)`. C'est une
vérification de cohérence de l'évaluation, pas une modification du feature
engineering.

**Métriques.** Toutes viennent de `src.evaluation.metrics`, inchangé — mêmes
définitions que les baselines (6a), l'ablation (6c) et le backtesting horaire.
Le dénominateur du MASE et du RMSSE est le MAE du naïf saisonnier calculé **sur
la période d'entraînement**, produit par produit : c'est ce qui rend le MASE du
test comparable à celui du backtesting.

**Le sMAPE n'est pas calculé.** Il n'appartient pas au protocole du projet, qui
l'a explicitement écarté (indéfini quand prévu et réel sont tous deux nuls,
saturé à 200 % dès que l'un des deux l'est). L'ajouter pour la seule évaluation
finale reviendrait à inventer une métrique après avoir vu le test.

## 8. Métriques globales

Convention d'agrégation officielle : **`mae_projet`, moyenne non pondérée sur
les produits actifs** (D-026). Chaque produit compte pour un. C'est la seule
agrégation qui rende le chiffre du test comparable à celui du backtesting, et
c'est celle qui a servi à toutes les décisions du projet.
""")

    table_globale = pd.DataFrame([{
        "modele": "modèle C",
        **{m: round(global_modele.get(m, np.nan), 4) for m in METRIQUES},
    }])
    ajouter(rb._markdown(table_globale))

    ajouter("""
### Les deux agrégations

Les deux sont publiées parce qu'elles ne disent pas la même chose, et qu'une
seule serait toujours l'argument le plus flatteur : `non_ponderee` mesure la
performance **méthodologique** (la méthode marche-t-elle sur des séries
variées ?), `ponderee_volume` la performance **métier** (les gros produits pèsent
ce qu'ils pèsent).

**La métrique officielle du protocole reste `non_ponderee`.** La version pondérée
est donnée pour information ; elle ne se substitue pas au critère.
""")
    ajouter(rb._markdown(bloc["agregations"].round(4)))

    ajouter(f"""
## 9. Résultats par produit

Verdict de **lecture** : `performant` si MASE < {SEUIL_MASE_PERFORMANT:.0f} — le modèle fait mieux
que le naïf saisonnier sur ce produit. C'est une convention de présentation
destinée à empêcher qu'un mauvais produit disparaisse derrière la moyenne ; elle
n'écarte aucun produit et ne sélectionne rien. **Aucun produit n'est masqué.**
""")
    ajouter(rb._markdown(bloc["par_produit"].round(4)))

    ajouter(f"""
**Lecture : {lecture['n_performants']} produit(s) performant(s) (MASE < 1),
{lecture['n_faibles']} faible(s) sur {lecture['n_produits']}.**

### Distribution des erreurs par produit

Le MAE est une moyenne : il ne dit pas si l'erreur vient d'un écart constant ou
de quelques créneaux très manqués. Les quantiles le disent.
""")
    ajouter(rb._markdown(bloc["distribution_erreurs"]))

    ajouter(f"""
## 10. Comparaison avec la baseline

Les baselines sont celles **déjà définies** par le projet
(`config.baselines.liste`), évaluées sur exactement le même test, les mêmes
lignes et les mêmes dénominateurs. **Aucune baseline n'a été créée ni recalibrée
sur le test** : leurs prévisions sont calculées en passe strict par
`baseline.calculer_baselines`.

`gain_*_pct` positif = le modèle C **réduit** l'erreur par rapport à la baseline.
""")
    ajouter(rb._markdown(bloc["comparaison_baselines"].round(4)))

    ajouter(f"""
La baseline qui **décide** est `{BASELINE_DECISION}` : c'est l'outil affiché
aujourd'hui par le pilotage interne, et c'est la référence qui a servi à
l'ablation 6c horaire. Un modèle qui ne la bat pas n'a aucune justification
opérationnelle, quelles que soient ses autres métriques.

### Produit par produit, contre `{BASELINE_DECISION}`

Un modèle peut améliorer la moyenne en dégradant la majorité des produits : la
règle de décision du projet impose de le voir (D-026).
""")
    if not bloc["comparaison_par_produit"].empty:
        ajouter(rb._markdown(bloc["comparaison_par_produit"].round(4)))
        ajouter(
            f"\n**{lecture['n_gagnes_baseline']} produit(s) sur "
            f"{lecture['n_compares']} où le modèle C bat la baseline métier.**\n"
        )

    ajouter("""
## 11. Analyse des erreurs

Cette section est **diagnostique uniquement**. Aucun recalage n'est appliqué :
corriger après avoir vu le test reviendrait à ajuster le modèle sur le test.

### A. Biais global et par produit

Le biais était déjà le critère qui a tranché la sélection finale des modèles, et
la réserve principale de la comparaison Poisson/Tweedie. Il est mesuré ici, et
seulement mesuré.
""")
    ajouter(f"""
| Indicateur | Valeur |
|---|---|
| Biais moyen (non pondéré) | **{biais.get('biais_moyen_non_pondere')}** |
| Biais médian | {biais.get('biais_median')} |
| Biais pondéré par le volume | {biais.get('biais_pondere_volume')} |
| Biais relatif moyen | {biais.get('biais_relatif_moyen_pct')} % |
| Produits sous-estimés | **{biais.get('n_sous_estimes')} / {biais.get('n_produits')}** ({biais.get('part_sous_estimes_pct')} %) |
| Produits surestimés | **{biais.get('n_sur_estimes')} / {biais.get('n_produits')}** ({biais.get('part_sur_estimes_pct')} %) |
| Biais relatif > {biais.get('seuil_biais_important_pct')} % | {biais.get('n_biais_important')} produit(s) |
| Amplitude du biais relatif | {biais.get('biais_relatif_min_pct')} % → {biais.get('biais_relatif_max_pct')} % |

Le biais relatif rapporte le biais absolu à la moyenne réelle du produit : un
biais de −0,5 transaction est négligeable sur un produit à 50 par créneau et
rédhibitoire sur un produit à 0,8.
""")
    ajouter(rb._markdown(bloc["biais_par_produit"].round(4)))

    ajouter("""
### B. Performance sur `y = 0` et sur `y > 0`

Les deux régimes ne posent pas la même question : sur `y = 0` l'erreur est la
prévision elle-même (une fausse alerte), sur `y > 0` elle mesure la capacité à
restituer le volume. La perte de Poisson équilibre les deux ; la ventilation dit
où le compromis s'est placé.
""")
    ajouter(rb._markdown(bloc["zeros"]))

    ajouter("""
## 12. Analyse temporelle

### A. Par semaine

Le dénominateur du MASE reste celui du développement, identique pour toutes les
périodes : le faire varier d'une semaine à l'autre rendrait les MASE
hebdomadaires incomparables entre eux.
""")
    ajouter(rb._markdown(bloc["temporel"]))

    ajouter(f"""
**{lecture['n_periodes_gagnees']} semaine(s) gagnée(s) sur {lecture['n_periodes']}**,
gain compris entre {lecture['gain_mae_pct_min']} % et {lecture['gain_mae_pct_max']} %.

### B. Par heure de la journée
""")
    ajouter(rb._markdown(bloc["biais_temporel"]["heure"]))

    ajouter("""
### C. Par jour de la semaine

`jour_semaine` : 0 = lundi, 6 = dimanche.
""")
    ajouter(rb._markdown(bloc["biais_temporel"]["jour_semaine"]))

    ajouter("""
### D. Périodes particulières

**Aucun régime nouveau n'est inventé**, et rien n'est exclu : la ventilation se
lit sur les variables calendaires déjà présentes dans le jeu — celles-là mêmes
que le modèle a apprises.

L'événement de mars 2026 est **hors de la période de test**
(2026-05-18 → 2026-07-27). Conformément à la décision déjà prise, il reste dans
l'historique d'entraînement, sans feature `mars_2026` et sans exclusion
artificielle. La ligne « postérieur à mars 2026 » couvre donc l'intégralité du
test : elle est donnée pour lever l'ambiguïté, pas pour isoler un régime.
""")
    ajouter(rb._markdown(bloc["periodes"]))

    ajouter("""
## 13. Comparaison backtest / test

C'est la question de la **généralisation** : la performance observée pendant le
développement se retrouve-t-elle hors échantillon ?

Les deux chiffres partagent la convention d'agrégation (`mae_projet`, moyenne non
pondérée par produit) et la règle du dénominateur du MASE. Ils ne sont pas pour
autant identiques par construction : le backtesting moyenne **4 plis de 56 jours**
à l'intérieur du développement, le test est une **période unique de 71 jours** qui
suit l'entraînement. Un écart n'est donc pas mécaniquement un défaut de
généralisation — il peut refléter la difficulté propre de la période de test.

### A. Métriques globales

Référence : backtesting horaire préparatoire à 300 itérations
(`reports/audit_modele_A_preparation_C.md` §C3). **Ce chiffre n'est pas
recalculé** : relancer le backtesting est exclu de cette étape.

`ecart` positif = le test est **plus élevé** que le backtesting (donc pire, sauf
pour le biais dont seuls le signe et l'amplitude comptent).
""")
    ajouter(rb._markdown(bloc["backtesting"].round(4)))

    if not bloc["generalisation"].empty:
        ajouter("""
### B. Par produit

Référence par produit : ablation 6c, maille `heure`, périmètre
`produits_servis` — le dispositif qui a établi que les 5 produits gagnent leur
baseline à cette maille. Les valeurs sont **lues depuis l'artefact**
`data/processed/ablation_6c_comparaison.csv`, jamais retranscrites à la main.
""")
        ajouter(rb._markdown(bloc["generalisation"].round(4)))

    ajouter(f"""
## 14. Analyse de généralisation

Lecture de l'écart test/backtest par produit :

* **meilleur qu'au backtest** — le test est plus favorable que le développement ;
* **stable** — dégradation ≤ 10 % ;
* **fragile** — dégradation > 10 %, produit sensible au changement de régime.

**{lecture['n_fragiles']} produit(s) classé(s) fragile(s).**

Cette analyse est **descriptive**. Elle nomme les produits sensibles ; elle ne
déclenche aucune correction, et elle n'est pas une nouvelle optimisation.

## 15. Points forts

* Le modèle bat la baseline métier `{BASELINE_DECISION}` sur
  **{lecture['n_gagnes_baseline']} produit(s) sur {lecture['n_compares']}**, avec un gain global de
  **{lecture['gain_mae_pct']} %** sur `mae_projet`.
* **{lecture['n_performants']} produit(s) sur {lecture['n_produits']}** ont un MASE inférieur à 1 : ils font
  mieux que le naïf saisonnier.
* La performance tient sur la durée : **{lecture['n_periodes_gagnees']} semaine(s) gagnée(s) sur
  {lecture['n_periodes']}**, ce qui écarte l'hypothèse d'un résultat global porté par
  quelques journées favorables.
* Le produit le plus solide est `{lecture['meilleur_produit']}`.

## 16. Points faibles

* Le produit le plus fragile est `{lecture['pire_produit']}`.
* {lecture['n_faibles']} produit(s) ont un MASE ≥ 1.
* Le biais reste orienté : {biais.get('n_sous_estimes')} produit(s) sous-estimés sur
  {biais.get('n_produits')}, biais relatif moyen {biais.get('biais_relatif_moyen_pct')} %. C'est le
  comportement attendu d'une perte de Poisson à 300 itérations, où le ratio de
  volume se dégradait déjà de façon monotone avec le nombre d'arbres.

## 17. Limites

1. **Une seule période de test.** {bornes['n_jours']} jours, non répétables : le chiffre publié
   porte l'aléa propre de cette fenêtre. Le backtesting, avec ses 4 plis, reste
   la meilleure estimation de la performance *moyenne* ; le test dit ce qui s'est
   passé sur *cette* période.
2. **Le dénominateur du MASE vient du développement.** C'est la règle du projet et
   la condition de la comparabilité, mais elle implique que le MASE du test mesure
   la performance *relative à la difficulté du développement*, pas à celle du test.
3. **Les créneaux masqués sont exclus**, jamais comptés comme des zéros. Un masque
   large embellirait mécaniquement les scores en retirant du dénominateur les
   périodes difficiles ; la part exclue figure dans le tableau par produit.
4. **La référence de backtesting par produit vient de l'ablation 6c**, dont le
   protocole (4 plis, arrêt anticipé actif) n'est pas exactement celui du modèle
   final (300 itérations fixes, aucune validation). L'écart par produit est donc
   indicatif ; l'écart global, lui, est mesuré à configuration identique.
5. **Aucune ré-optimisation n'est permise à partir de ces résultats.** Ils sont une
   mesure finale. Les utiliser pour sélectionner quoi que ce soit transformerait
   le test en jeu de validation.

## 18. Conclusion
""")

    gain = lecture["gain_mae_pct"]
    bat_baseline = np.isfinite(gain) and gain > 0
    majorite = lecture["n_gagnes_baseline"] > lecture["n_compares"] / 2
    ecart_global = bloc["backtesting"]
    ligne_mae = ecart_global[ecart_global["metrique"] == "mae"]
    ecart_mae_pct = float(ligne_mae["ecart_pct"].iloc[0]) if not ligne_mae.empty else np.nan

    verdict = (
        "Le modèle C **bat sa baseline** sur la métrique officielle du projet."
        if bat_baseline else
        "> « La performance obtenue sur le test final est insuffisante selon le "
        "seuil/protocole retenu. »"
    )

    ajouter(f"""
{verdict}

1. **Le modèle C bat-il sa baseline ?** {'Oui' if bat_baseline else 'Non'} — gain de **{gain} %**
   sur `mae_projet` face à `{BASELINE_DECISION}`.
2. **Sur combien de produits ?** **{lecture['n_gagnes_baseline']} sur {lecture['n_compares']}**
   ({'majorité' if majorite else 'minorité'} des produits).
3. **MAE globale selon la métrique officielle** (`mae_projet`, moyenne non
   pondérée) : **{round(global_modele.get('mae', float('nan')), 4)}** transactions par créneau horaire.
4. **Stabilité :** {lecture['n_periodes_gagnees']} semaine(s) gagnée(s) sur {lecture['n_periodes']}, gain
   hebdomadaire compris entre {lecture['gain_mae_pct_min']} % et {lecture['gain_mae_pct_max']} %.
5. **Produits les plus performants :** `{lecture['meilleur_produit']}` en tête du classement
   par MASE.
6. **Produits les plus fragiles :** `{lecture['pire_produit']}` ; {lecture['n_fragiles']} produit(s)
   classé(s) fragile(s) à la comparaison backtest/test.
7. **Écart backtest / test :** {ecart_mae_pct} % sur le MAE global.
8. **Acceptabilité :** {'le modèle remplit la condition opérationnelle du projet — battre la baseline affichée par le pilotage interne — sur la métrique et la convention d’agrégation fixées avant l’ouverture du test.' if bat_baseline else 'la condition opérationnelle du projet n’est pas remplie sur cette période.'}

**Aucune modification du modèle n'est proposée à partir de ces résultats.** Le
test est consommé : le chiffre ci-dessus est le résultat officiel du modèle C.
Toute amélioration éventuelle devra faire l'objet d'une **nouvelle version** du
modèle et d'un **nouveau protocole de validation**, avec un jeu de test qui n'a
pas été ouvert.

## 19. SHA-256 post-évaluation

| Moment | Empreinte |
|---|---|
| Avant l'ouverture du test | `{bloc['integrite']['sha256_avant']}` |
| Après l'évaluation | `{bloc['integrite']['sha256_apres']}` |
| Identiques | **{bloc['integrite']['intact']}** |

Le fichier `models/final_heure.txt` n'a pas été modifié pendant cette étape.
C'est une preuve matérielle, et non une promesse : une réécriture, même
fonctionnellement identique, changerait l'en-tête interne de LightGBM et donc
l'empreinte.

---

## Reproductibilité

```bash
python -m src.models.evaluate_final_heure --je-confirme-evaluation-finale
```

Ce module **n'entraîne rien** : aucun appel à `lgb.train`, à
`lightgbm_model.entrainer` ni à `run_final_heure.entrainer_final`. Le booster est
relu depuis le disque et sert uniquement à prédire.

Artefacts produits :

* `data/processed/evaluation_finale_heure_predictions.parquet` — prévisions ligne à ligne ;
* `data/processed/evaluation_finale_heure_*.csv` — tableaux du rapport ;
* `reports/figures/evaluation_finale_heure_*.png` — figures.
""")

    chemin = Path(chemin)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    chemin.write_text("\n".join(morceaux), encoding="utf-8")
    logger.info("Rapport ecrit : %s", chemin)
    return chemin


def main(je_confirme_evaluation_finale: bool = False) -> dict:
    """Point d'entree.

    L'evaluation finale exige une confirmation explicite : elle ouvre le test
    scelle, ce qui ne doit jamais arriver par inadvertance.
    """
    if not je_confirme_evaluation_finale:
        raise PermissionError(
            "L'evaluation finale du modele C ouvre le jeu de test SCELLE. Elle "
            "exige --je-confirme-evaluation-finale. Pour tout le reste, utiliser "
            "le developpement et les plis de validation."
        )

    config = load_config()
    fixer_graines(config)

    bloc = mener_evaluation(config)

    CHEMIN_PAR_PRODUIT.parent.mkdir(parents=True, exist_ok=True)
    sauvegarder_predictions(bloc["test"])
    bloc["par_produit"].to_csv(CHEMIN_PAR_PRODUIT, index=False)
    pd.DataFrame([bloc["global"]]).to_csv(CHEMIN_GLOBAL, index=False)
    bloc["comparaison_baselines"].to_csv(CHEMIN_BASELINES, index=False)
    bloc["temporel"].to_csv(CHEMIN_TEMPOREL, index=False)
    bloc["biais_temporel"]["heure"].to_csv(CHEMIN_BIAIS_HORAIRE, index=False)
    bloc["backtesting"].to_csv(CHEMIN_BACKTEST, index=False)
    logger.info("Artefacts ecrits dans data/processed/evaluation_finale_heure_*")

    produire_figures(bloc, bloc["test"])
    ecrire_rapport(bloc)

    logger.info(
        "Metriques globales :\n%s",
        pd.DataFrame([bloc["global"]]).round(4).to_string(index=False),
    )
    logger.info(
        "Comparaison aux baselines :\n%s",
        bloc["comparaison_baselines"].round(4).to_string(index=False),
    )
    return bloc


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-8s %(name)s — %(message)s",
    )
    parser = argparse.ArgumentParser(
        description=(
            "Evaluation finale du modele C gele sur le test scelle. Ce module "
            "n'entraine rien : il relit models/final_heure.txt et mesure."
        ),
    )
    parser.add_argument(
        "--je-confirme-evaluation-finale",
        action="store_true",
        help=(
            "Ouvre le jeu de test SCELLE. La verbosite est deliberee : ce "
            "drapeau doit etre penible a taper par inadvertance."
        ),
    )
    args = parser.parse_args()
    main(args.je_confirme_evaluation_finale)
