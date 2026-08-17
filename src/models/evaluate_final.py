"""Evaluation finale du MODELE GELE sur le test scelle (etape 12).

    python -m src.models.evaluate_final --je-confirme-evaluation-finale

CE MODULE N'ENTRAINE RIEN, ET NE PEUT PAS ENTRAINER
----------------------------------------------------
Il ne contient **aucun appel a une fonction d'apprentissage** : ni
``lgb.train``, ni ``lightgbm_model.entrainer``, ni ``run_final.entrainer_final``,
ni le moindre ``fit``. Le booster est **relu depuis le disque** et sert
uniquement a predire. :func:`verifier_modele_intact` compare l'empreinte SHA-256
du fichier avant et apres l'evaluation : si le modele avait ete touche, la
comparaison echouerait.

LE TEST S'OUVRE ICI, ET UNE SEULE FOIS
---------------------------------------
C'est le seul module du projet qui appelle
:func:`data_preparation.charger_test`, derriere sa confirmation explicite et
avec un motif journalise. Le test 2026-05-18 -> 2026-07-27 n'a jamais ete
consulte avant cette etape.

L'evaluation est une **mesure**, pas une selection. Aucun resultat de ce module
ne doit servir a choisir un modele, un hyperparametre ou une variable : ce serait
retransformer le test en jeu de validation, et le chiffre publie redeviendrait
optimiste sans qu'aucune metrique ne le signale.

LES METRIQUES NE SONT PAS REDEFINIES ICI
-----------------------------------------
Tout passe par :mod:`src.evaluation.metrics`, inchange — memes definitions que
les baselines (6a), le modele (6b), l'ablation (8) et le backtesting (10). Le
SMAPE **n'est pas calcule** : il n'appartient pas au protocole du projet, qui
l'a explicitement ecarte (indefini sur 20 % des points a 15 minutes, sature a
200 % des que l'un des deux termes est nul). L'ajouter ici inventerait une
metrique pour la seule evaluation finale.

LE DENOMINATEUR DU MASE VIENT DU DEVELOPPEMENT
-----------------------------------------------
Comme partout ailleurs dans le projet, le denominateur du MASE et du RMSSE est le
MAE du naif saisonnier calcule **sur la periode d'entrainement**, produit par
produit — jamais sur la periode evaluee. C'est ce qui rend le MASE du test
directement comparable a celui du backtesting : les deux divisent par le meme
denominateur. Le calculer sur le test changerait de denominateur et rendrait la
comparaison des deux chiffres trompeuse.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.config_loader import fixer_graines, load_config, maille_du_produit
from src.evaluation import metrics
from src.models import baseline as bl
from src.models import data_preparation as prep
from src.models import lightgbm_model as lgbm
from src.models import run_baselines as rb
from src.models import run_final as rf

logger = logging.getLogger(__name__)

MAILLE = "15min"
COLONNE_CIBLE = "nb_transactions"
COLONNE_DATE = "date"
COLONNE_PREVISION = "pred_modele"

# Motif journalise a l'ouverture du test scelle. `charger_test` l'exige.
MOTIF_OUVERTURE = (
    "Evaluation finale du modele gele models/final_15min.txt (etape 12) — "
    "premiere et unique ouverture du test scelle."
)

# Les memes metriques que le backtesting (etape 10), dans le meme ordre. Le
# SMAPE n'y figure pas : il est ecarte du protocole du projet.
METRIQUES = ("mae", "rmse", "mase", "rmsse", "biais", "deviance_poisson")

# Baseline de decision du projet : c'est l'outil affiche aujourd'hui par le
# pilotage interne. Un modele qui ne la bat pas n'a pas de justification
# operationnelle, quelles que soient ses autres metriques.
BASELINE_DECISION = "moyenne_mobile_4s"

# Seuils de LECTURE des resultats par produit. Ce sont des conventions de
# presentation, pas des criteres de selection : ils servent a compter les
# produits, jamais a en ecarter un.
SEUIL_MASE_PERFORMANT = 1.0   # MASE < 1 : meilleur que le naif saisonnier
SEUIL_BIAIS_IMPORTANT_PCT = 10.0  # |biais| / moyenne reelle, en pourcentage

CHEMIN_RAPPORT = Path("reports/evaluation_finale_15min.md")
CHEMIN_PAR_PRODUIT = Path("data/processed/evaluation_finale_par_produit.csv")
CHEMIN_GLOBAL = Path("data/processed/evaluation_finale_global.csv")
CHEMIN_BASELINES = Path("data/processed/evaluation_finale_baselines.csv")
CHEMIN_TEMPOREL = Path("data/processed/evaluation_finale_temporel.csv")


# --- A. Garde-fous du modele ----------------------------------------------------


def empreinte(chemin: Path) -> str:
    """SHA-256 du fichier de modele.

    Prise avant et apres l'evaluation. C'est la preuve materielle que le modele
    n'a pas ete reecrit : une reecriture, meme a l'identique fonctionnellement,
    changerait l'horodatage interne de LightGBM et donc l'empreinte.
    """
    return hashlib.sha256(Path(chemin).read_bytes()).hexdigest()


def charger_modele_gele(config: dict, chemin: Path | None = None) -> tuple:
    """Relit le booster depuis le disque et verifie son contrat.

    Cinq controles, tous bloquants :

    1. le fichier existe ;
    2. il est relisible par LightGBM ;
    3. il compte exactement ``modele_final.num_iterations`` arbres (1100) ;
    4. il porte exactement ``modele_final.n_features_attendues`` variables (47) ;
    5. les NOMS et l'ORDRE de ses variables sont ceux du contrat
       :data:`run_final.FEATURES_ATTENDUES`.

    Le controle 5 est le plus important. LightGBM stocke ses variables par
    POSITION : un modele servi sur un ordre different predit sans lever la
    moindre erreur, en lisant ``lag_1`` la ou il attend ``creneau``. L'evaluation
    finale serait alors fausse, et rien ne le signalerait.

    Returns
    -------
    tuple[lightgbm.Booster, dict]
        Le booster et son rapport de conformite.

    Raises
    ------
    FileNotFoundError, ValueError
        Au premier controle qui echoue. **Aucune metrique n'est calculee** tant
        que le modele n'est pas conforme.
    """
    import lightgbm as lgb

    chemin = Path(chemin) if chemin is not None else rf.chemins_sortie(config)[0]
    if not chemin.exists():
        raise FileNotFoundError(
            f"Modele final introuvable : {chemin}. L'evaluation finale porte sur "
            "l'artefact GELE de l'etape 11 ; elle ne le reconstruit pas."
        )

    try:
        modele = lgb.Booster(model_file=str(chemin))
    except Exception as erreur:  # pragma: no cover - depend de LightGBM
        raise ValueError(
            f"Modele final illisible : {chemin} ({erreur}). L'artefact est "
            "corrompu ; l'evaluation ne peut pas porter dessus."
        ) from erreur

    bloc = config.get("modele_final", {})
    iterations_attendues = int(bloc.get("num_iterations", rf.NUM_ITERATIONS))
    features_attendues = int(bloc.get("n_features_attendues", rf.N_FEATURES_ATTENDUES))

    arbres = int(modele.num_trees())
    if arbres != iterations_attendues:
        raise ValueError(
            f"Le modele gele compte {arbres} arbres au lieu des "
            f"{iterations_attendues} attendus. Ce n'est pas l'artefact valide a "
            "l'etape 11 ; l'evaluation est interrompue."
        )

    noms = list(modele.feature_name())
    if len(noms) != features_attendues:
        raise ValueError(
            f"Le modele gele porte {len(noms)} variables au lieu des "
            f"{features_attendues} attendues."
        )
    if tuple(noms) != rf.FEATURES_ATTENDUES:
        ecarts = [
            (rang, attendue, obtenue)
            for rang, (attendue, obtenue) in enumerate(
                zip(rf.FEATURES_ATTENDUES, noms)
            )
            if attendue != obtenue
        ][:5]
        raise ValueError(
            "DIVERGENCE D'ORDRE des variables du modele gele : LightGBM stocke "
            "ses variables par position, un modele servi sur un autre ordre "
            f"predit faux sans lever d'erreur.\n  Premiers ecarts : {ecarts}"
        )

    rapport = {
        "chemin": str(chemin),
        "existe": True,
        "lisible": True,
        "arbres": arbres,
        "arbres_attendus": iterations_attendues,
        "n_features": len(noms),
        "n_features_attendues": features_attendues,
        "ordre_features_conforme": True,
        "sha256": empreinte(chemin),
    }
    logger.info(
        "Modele gele charge : %s | %d arbres | %d variables | sha256 %s...",
        chemin, arbres, len(noms), rapport["sha256"][:16],
    )
    return modele, rapport


def verifier_modele_intact(chemin: Path, empreinte_initiale: str) -> dict:
    """Constate que le fichier de modele n'a pas bouge pendant l'evaluation.

    C'est la preuve, et non la promesse, qu'aucun reentrainement n'a eu lieu.
    """
    actuelle = empreinte(chemin)
    if actuelle != empreinte_initiale:
        raise RuntimeError(
            f"LE MODELE A ETE MODIFIE PENDANT L'EVALUATION : empreinte "
            f"{empreinte_initiale[:16]}... devenue {actuelle[:16]}.... "
            "L'evaluation finale doit porter sur un artefact gele ; ce resultat "
            "est invalide."
        )
    return {"sha256_avant": empreinte_initiale, "sha256_apres": actuelle, "intact": True}


def charger_metadonnees(config: dict, chemin: Path | None = None) -> dict:
    """Relit les metadonnees de l'entrainement final.

    Elles portent la periode d'entrainement et la liste ordonnee des variables :
    c'est ce qui permet de verifier que la matrice de test porte exactement les
    memes colonnes, dans le meme ordre.
    """
    chemin = Path(chemin) if chemin is not None else rf.chemins_sortie(config)[1]
    if not chemin.exists():
        raise FileNotFoundError(
            f"Metadonnees du modele final introuvables : {chemin}."
        )
    return json.loads(chemin.read_text(encoding="utf-8"))


# --- B. Garde-fous du test ------------------------------------------------------


def borne_fin_test(config: dict) -> pd.Timestamp:
    """Derniere date admissible du test, lue dans ``donnees.date_fin``."""
    return pd.Timestamp(config["donnees"]["date_fin"])


def verifier_bornes_test(config: dict, test: pd.DataFrame) -> dict:
    """Verifie que le test est exactement 2026-05-18 -> 2026-07-27.

    Le controle porte sur les dates REELLEMENT presentes, pas sur les bornes
    theoriques du decoupage : une erreur de filtrage ne serait pas rattrapee par
    les dates declarees.

    Deux fautes symetriques sont refusees :

    * une ligne **anterieure** a ``date_debut_test`` evaluee comme du test —
      elle a servi a l'entrainement, le score serait optimiste ;
    * une ligne **posterieure** a ``donnees.date_fin`` — elle sort de la periode
      couverte par la source.
    """
    if test.empty:
        raise ValueError(
            "Le jeu de test est vide. L'evaluation finale n'a rien a mesurer ; "
            "verifier `decoupage.date_debut_test` et le jeu de variables."
        )

    debut_test = pd.Timestamp(config["decoupage"]["date_debut_test"])
    fin_test = borne_fin_test(config)
    minimum = pd.Timestamp(test[COLONNE_DATE].min())
    maximum = pd.Timestamp(test[COLONNE_DATE].max())

    if minimum < debut_test:
        raise PermissionError(
            f"CONTAMINATION DU TEST : une ligne date du {minimum}, anterieure au "
            f"debut du test ({debut_test.date()}). Cette ligne a servi a "
            "l'entrainement du modele final ; l'evaluer comme du test produirait "
            "un chiffre optimiste."
        )
    if maximum > fin_test + pd.Timedelta(days=1):
        raise ValueError(
            f"Le test deborde la periode couverte par la source : une ligne date "
            f"du {maximum}, au-dela du {fin_test.date()}."
        )

    return {
        "min_date_test": minimum.isoformat(),
        "max_date_test": maximum.isoformat(),
        "debut_test_declare": debut_test.date().isoformat(),
        "fin_test_declaree": fin_test.date().isoformat(),
        "n_jours": int(pd.to_datetime(test[COLONNE_DATE]).dt.normalize().nunique()),
        "n_lignes": int(len(test)),
        "bornes_conformes": True,
    }


def verifier_disjonction(developpement: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Constate que developpement et test ne partagent aucune date.

    ``max(date de developpement) < min(date de test)``. C'est le garde-fou de
    fuite le plus direct : si une seule ligne d'entrainement etait posterieure a
    la premiere ligne evaluee, le modele aurait vu l'avenir.
    """
    if developpement.empty or test.empty:
        raise ValueError(
            f"Developpement ou test vide ({len(developpement)} / {len(test)} lignes)."
        )

    max_dev = pd.Timestamp(developpement[COLONNE_DATE].max())
    min_test = pd.Timestamp(test[COLONNE_DATE].min())
    if max_dev >= min_test:
        raise PermissionError(
            f"FUITE TEMPORELLE : la derniere date de developpement ({max_dev}) "
            f"n'est pas anterieure a la premiere date de test ({min_test}). Le "
            "modele final aurait appris sur une periode qu'on lui demande de "
            "predire."
        )
    return {
        "max_date_developpement": max_dev.isoformat(),
        "min_date_test": min_test.isoformat(),
        "ecart_heures": round((min_test - max_dev).total_seconds() / 3600, 2),
        "disjonction_verifiee": True,
    }


# --- C. Garde-fou du perimetre --------------------------------------------------


def verifier_perimetre_test(config: dict, test: pd.DataFrame) -> dict:
    """Verifie que le test porte exactement les 13 produits servis a 15 minutes.

    Le perimetre est obtenu par **la meme fonction que l'entrainement** —
    :func:`lightgbm_model.filtrer_perimetre_entrainement` — et non par une
    liste recopiee : deux definitions du perimetre divergeraient tot ou tard, et
    le modele serait evalue sur une population differente de celle qu'il a apprise.

    Le controle de non-batch est explicite bien qu'il soit implique par
    ``produits_servis`` : les deux produits batch (``Virement recu``,
    ``Prelevement CNSS``) sont servis a la maille jour, ils ne peuvent donc pas
    apparaitre ici. Le verifier quand meme rend l'exigence lisible.
    """
    attendus = int(config.get("modele_final", {}).get("n_produits_attendus", rf.N_PRODUITS_ATTENDUS))
    presents = sorted(test["produit"].astype(str).unique())

    etrangers = [p for p in presents if maille_du_produit(config, p) != MAILLE]
    if etrangers:
        raise ValueError(
            f"Perimetre viole : {len(etrangers)} produit(s) ne sont pas servis a "
            f"{MAILLE} : {etrangers}."
        )
    if len(presents) != attendus:
        raise ValueError(
            f"Perimetre viole : {len(presents)} produit(s) au lieu des {attendus} "
            f"attendus : {presents}."
        )

    batch = set(config["modele_lgbm"].get("produits_batch", ()))
    intrus_batch = sorted(batch & set(presents))
    if intrus_batch:
        raise ValueError(
            f"Produits batch presents dans le test 15 min : {intrus_batch}. Leur "
            "horodatage reflete un traitement programme, pas une demande client "
            "(D-005) ; ils sont servis a la maille jour."
        )

    return {
        "perimetre": lgbm.perimetre_de_la_maille(config, MAILLE),
        "n_produits": len(presents),
        "n_produits_attendus": attendus,
        "produits": presents,
        "aucun_produit_batch": True,
        "perimetre_conforme": True,
    }


# --- D. Garde-fou des variables -------------------------------------------------


def verifier_features_test(
    config: dict, test: pd.DataFrame, features_modele: list[str],
) -> dict:
    """Verifie que la matrice de test porte les 47 variables du modele.

    Reutilise :func:`run_final.verifier_features` — le controle de l'etape 11,
    non recopie : colonnes interdites, prefixes ``pred_*``, effectif, noms et
    ordre. Puis constate que les colonnes retenues sur le test sont **exactement
    celles du modele gele**, dans le meme ordre.
    """
    colonnes = lgbm.colonnes_explicatives(test, config)
    rf.verifier_features(colonnes, config=config)

    if list(colonnes) != list(features_modele):
        manquantes = [f for f in features_modele if f not in colonnes]
        surnumeraires = [c for c in colonnes if c not in features_modele]
        raise ValueError(
            "Les variables du test ne correspondent pas a celles du modele gele.\n"
            f"  Manquantes    : {manquantes}\n"
            f"  Surnumeraires : {surnumeraires}"
        )

    interdites = [
        c for c in colonnes
        if c in rf.COLONNES_INTERDITES or c.startswith(rf.PREFIXES_INTERDITS)
    ]
    if interdites:  # pragma: no cover - deja leve par verifier_features
        raise ValueError(f"Variables interdites dans X : {interdites}.")

    return {
        "n_features": len(colonnes),
        "ordre_conforme": True,
        "cible_absente_de_X": COLONNE_CIBLE not in colonnes,
        "aucune_pred_dans_X": not any(c.startswith("pred_") for c in colonnes),
        "features_conformes": True,
    }


# --- Chargement et preparation --------------------------------------------------


def charger_jeux(config: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Charge le developpement et OUVRE le test scelle.

    Le developpement sert a deux choses, et à deux choses seulement :

    1. le **denominateur du MASE et du RMSSE**, calcule sur l'entrainement comme
       partout ailleurs dans le projet ;
    2. le controle de disjonction des periodes.

    Il n'est jamais reappris. Le test est ouvert par
    :func:`data_preparation.charger_test`, avec confirmation explicite et motif
    journalise — le seul appel de ce type dans tout le projet.
    """
    df = prep.charger_variables(config, MAILLE)

    # Les baselines sont calculees sur le panel ENTIER, avant decoupage : le naif
    # saisonnier et la moyenne mobile 4 semaines du debut du test ont besoin des
    # dernieres semaines du developpement. Les calculer sur le seul test
    # laisserait indefinies les quatre premieres semaines et fausserait la
    # comparaison — la baseline y serait evaluee sur moins de lignes que le modele.
    # Ce n'est PAS une fuite : toutes ces baselines sont en passe strict, elles ne
    # regardent que le passe de la ligne qu'elles predisent.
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
    """Previsions du modele gele sur le test.

    Les variables sont selectionnees **par nom et dans l'ordre du modele**, pas
    dans l'ordre du DataFrame. La prevision est calculee sur TOUTES les lignes,
    y compris celles dont la cible est masquee : c'est le module de metriques qui
    les exclut du calcul d'erreur, exactement comme pour les baselines.
    """
    manquantes = [f for f in features if f not in test.columns]
    if manquantes:
        raise ValueError(
            f"Variables absentes du test : {manquantes}. Le modele gele attend "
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
    """Tableau par produit d'une colonne de prevision, via ``metrics``.

    Le denominateur du MASE vient de ``developpement`` — la periode
    d'entrainement — produit par produit. C'est la regle du projet, et c'est ce
    qui rend le MASE du test comparable a celui du backtesting.
    """
    return metrics.evaluer_par_produit(
        test, developpement, colonne, config, MAILLE,
        colonne_cible=COLONNE_CIBLE, colonne_naif="pred_naif_saisonnier",
    )


def _actifs(tableau: pd.DataFrame) -> pd.DataFrame:
    """Produits actifs sur la periode evaluee (D-026).

    Le filtre ``a_sa_maille`` du backtesting est ici sans objet : le perimetre a
    deja restreint le jeu aux 13 produits servis a 15 minutes.
    """
    return tableau[tableau["actif_en_validation"]]


def metriques_globales(tableau: pd.DataFrame) -> dict:
    """Moyenne NON PONDEREE sur les produits actifs.

    C'est la convention d'agregation du backtesting (etape 10) : chaque produit
    compte pour un. Elle mesure la performance **methodologique** — la methode
    marche-t-elle sur des series variees ? — et c'est la seule qui rende le
    chiffre du test comparable a celui du backtesting.

    :func:`src.evaluation.metrics.agreger` fournit en plus la version ponderee
    par le volume (performance metier) ; les deux sont publiees dans le rapport,
    parce qu'une seule des deux serait toujours l'argument le plus flatteur.
    """
    actifs = _actifs(tableau)
    if actifs.empty:
        return dict.fromkeys(METRIQUES, float("nan"))
    return {m: float(actifs[m].mean()) for m in METRIQUES if m in actifs.columns}


def evaluer_baselines(
    config: dict, test: pd.DataFrame, developpement: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Evalue toutes les baselines DEJA DEFINIES du projet, sur le meme test.

    Aucune baseline nouvelle n'est creee : la liste vient de
    ``config.baselines.liste``. Le lissage exponentiel n'est evalue que si ses
    alphas ont ete ajustes sur le developpement — un alpha ajuste sur le test
    serait une fuite, et l'omettre vaut mieux que le fausser.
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
    """Gain relatif du modele sur chaque baseline, via ``metrics.gain_relatif``.

    Le gain relatif est le seul chiffre comparable d'une maille a l'autre, et
    celui qui repond a la question du metier : de combien reduit-on l'erreur par
    rapport a l'outil actuel ?
    """
    lignes = []
    for ligne in table_baselines.to_dict("records"):
        entree = {"modele": ligne["modele"], **{m: ligne.get(m) for m in METRIQUES}}
        for metrique in ("mae", "rmse", "mase", "rmsse"):
            gain = metrics.gain_relatif(ligne.get(metrique), global_modele.get(metrique))
            entree[f"gain_{metrique}_pct"] = round(100 * gain, 2) if np.isfinite(gain) else np.nan
        lignes.append(entree)

    lignes.append({
        "modele": "lightgbm_final",
        **{m: global_modele.get(m) for m in METRIQUES},
        **{f"gain_{m}_pct": 0.0 for m in ("mae", "rmse", "mase", "rmsse")},
    })
    return pd.DataFrame(lignes)


# --- Analyse du biais -----------------------------------------------------------


def analyser_biais(tableau: pd.DataFrame) -> dict:
    """Diagnostic du biais, global et par produit. **Aucune correction.**

    Le biais etait deja la reserve principale de la comparaison Poisson/Tweedie
    (etape 8.5, ou Tweedie ameliorait le MAE de 3 % en degradant le biais de
    80 %). Il est mesure ici, et seulement mesure : corriger un biais apres avoir
    vu le test reviendrait a ajuster le modele sur le test.

    Le biais relatif rapporte le biais absolu a la moyenne reelle du produit :
    un biais de -0,5 transaction est negligeable sur un produit a 50 par creneau
    et redhibitoire sur un produit a 0,8.
    """
    actifs = _actifs(tableau).copy()
    if actifs.empty:
        return {}

    moyenne_reelle = actifs["volume_reel"] / actifs["n_evalues"].replace(0, np.nan)
    actifs["biais_relatif_pct"] = 100 * actifs["biais"] / moyenne_reelle

    sous = actifs[actifs["biais"] < 0]
    sur = actifs[actifs["biais"] > 0]
    importants = actifs[actifs["biais_relatif_pct"].abs() > SEUIL_BIAIS_IMPORTANT_PCT]

    return {
        "biais_moyen_non_pondere": round(float(actifs["biais"].mean()), 4),
        "biais_median": round(float(actifs["biais"].median()), 4),
        "biais_pondere_volume": round(
            float((actifs["biais"] * actifs["volume_reel"]).sum()
                  / max(actifs["volume_reel"].sum(), 1)), 4,
        ),
        "biais_relatif_moyen_pct": round(float(actifs["biais_relatif_pct"].mean()), 2),
        "n_produits": int(len(actifs)),
        "n_sous_estimes": int(len(sous)),
        "n_sur_estimes": int(len(sur)),
        "part_sous_estimes_pct": round(100 * len(sous) / len(actifs), 1),
        "part_sur_estimes_pct": round(100 * len(sur) / len(actifs), 1),
        "n_biais_important": int(len(importants)),
        "seuil_biais_important_pct": SEUIL_BIAIS_IMPORTANT_PCT,
        "produits_biais_important": sorted(importants["produit"].tolist()),
        "biais_relatif_min_pct": round(float(actifs["biais_relatif_pct"].min()), 2),
        "biais_relatif_max_pct": round(float(actifs["biais_relatif_pct"].max()), 2),
    }


def tableau_biais_par_produit(tableau: pd.DataFrame) -> pd.DataFrame:
    """Biais absolu et relatif de chaque produit, du plus negatif au plus positif."""
    actifs = _actifs(tableau).copy()
    moyenne_reelle = actifs["volume_reel"] / actifs["n_evalues"].replace(0, np.nan)
    actifs["moyenne_reelle"] = moyenne_reelle.round(4)
    actifs["biais_relatif_pct"] = (100 * actifs["biais"] / moyenne_reelle).round(2)
    actifs["sens"] = np.where(actifs["biais"] < 0, "sous-estime", "surestime")
    colonnes = ["produit", "moyenne_reelle", "biais", "biais_relatif_pct", "sens"]
    return actifs[colonnes].sort_values("biais").reset_index(drop=True)


# --- Analyse temporelle ---------------------------------------------------------


def analyser_temporel(
    config: dict, test: pd.DataFrame, developpement: pd.DataFrame, par: str = "semaine",
) -> pd.DataFrame:
    """Metriques par periode du test, pour juger la STABILITE.

    La question est de savoir si la performance globale est portee par quelques
    periodes ou si elle tient sur toute la duree du test. Le decoupage par
    semaine calendaire donne une dizaine de points sur 71 jours — assez pour voir
    une derive, assez peu pour rester lisible.

    Le denominateur du MASE reste celui du developpement, **identique pour toutes
    les periodes** : le faire varier d'une semaine a l'autre rendrait les MASE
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
        raise ValueError(f"Decoupage temporel inconnu : {par!r} ('semaine' ou 'mois').")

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
            "n_jours": int(pd.to_datetime(bloc[COLONNE_DATE]).dt.normalize().nunique()),
            "n_lignes": int(len(bloc)),
            **{m: round(v, 4) for m, v in mesures.items()},
            f"mae_{BASELINE_DECISION}": round(mesures_baseline.get("mae", np.nan), 4),
            "gain_mae_pct": round(100 * gain, 2) if np.isfinite(gain) else np.nan,
        })
    return pd.DataFrame(lignes).sort_values("periode").reset_index(drop=True)


# --- Comparaison au backtesting -------------------------------------------------

# Resultats de l'etape 10, objectif `poisson`, moyenne NON PONDEREE sur les
# 11 fenetres de backtesting (reports/backtest_objectifs_10.md, section a).
# Recopies ici comme REFERENCE DE LECTURE : ils viennent d'un rapport publie et
# ne sont pas recalcules — relancer le backtesting est explicitement exclu de
# cette etape.
BACKTESTING_POISSON = {
    "mae": 2.403,
    "mase": 0.856,
    "rmsse": 1.569,
    "biais": -0.105,
    "rmse": 5.230,
    "deviance_poisson": 1.988,
}


def comparer_au_backtesting(global_modele: dict) -> pd.DataFrame:
    """Confronte les metriques du test a celles du backtesting.

    C'est la question de la **generalisation** : la performance observee pendant
    le developpement se retrouve-t-elle hors echantillon ?

    Les deux chiffres sont comparables parce qu'ils partagent la convention
    d'agregation (moyenne non ponderee sur les produits actifs) et la regle du
    denominateur du MASE (calcule sur l'entrainement). Ils ne sont pas pour
    autant identiques par construction : le backtesting moyenne 11 fenetres de
    28 jours a l'interieur du developpement, le test est une periode unique de
    71 jours qui suit l'entrainement. Un ecart n'est donc pas necessairement un
    defaut de generalisation — il peut refleter la difficulte propre de la
    periode de test.
    """
    lignes = []
    for metrique in ("mae", "mase", "rmsse", "biais", "rmse", "deviance_poisson"):
        backtest = BACKTESTING_POISSON.get(metrique)
        test = global_modele.get(metrique)
        if backtest is None or test is None or not np.isfinite(test):
            continue
        ecart = test - backtest
        lignes.append({
            "metrique": metrique,
            "backtesting_10": round(backtest, 4),
            "test_final": round(float(test), 4),
            "ecart": round(float(ecart), 4),
            "ecart_pct": round(100 * ecart / backtest, 2) if backtest else np.nan,
        })
    return pd.DataFrame(lignes)


# --- Lecture par produit --------------------------------------------------------


def classer_produits(tableau: pd.DataFrame) -> pd.DataFrame:
    """Tableau par produit enrichi d'un verdict de LECTURE.

    Le verdict repose sur le MASE, metrique principale du projet : sous 1, le
    modele fait mieux que le naif saisonnier sur ce produit. C'est une convention
    de presentation destinee a empecher qu'un mauvais produit disparaisse
    derriere la moyenne — **elle n'ecarte aucun produit et ne selectionne rien**.
    """
    actifs = _actifs(tableau).copy()
    moyenne_reelle = actifs["volume_reel"] / actifs["n_evalues"].replace(0, np.nan)
    actifs["moyenne_reelle"] = moyenne_reelle.round(4)
    actifs["biais_relatif_pct"] = (100 * actifs["biais"] / moyenne_reelle).round(2)
    actifs["verdict"] = np.where(
        actifs["mase"] < SEUIL_MASE_PERFORMANT, "performant", "faible",
    )
    colonnes = [
        "produit", "n_evalues", "moyenne_reelle", "mae", "mase", "rmsse",
        "biais", "biais_relatif_pct", "rmse", "deviance_poisson",
        "denominateur_mase", "statut_denominateur", "metrique_principale", "verdict",
    ]
    presentes = [c for c in colonnes if c in actifs.columns]
    return actifs[presentes].sort_values("mase").reset_index(drop=True)


def comparer_par_produit(
    tableau_modele: pd.DataFrame, tableau_baseline: pd.DataFrame,
) -> pd.DataFrame:
    """MAE du modele contre la baseline metier, produit par produit.

    Un modele peut ameliorer la moyenne en degradant la majorite des produits :
    la regle de decision du projet impose de le voir (D-026).
    """
    gauche = _actifs(tableau_modele)[["produit", "mae", "mase"]].rename(
        columns={"mae": "mae_modele", "mase": "mase_modele"}
    )
    droite = _actifs(tableau_baseline)[["produit", "mae", "mase"]].rename(
        columns={"mae": "mae_baseline", "mase": "mase_baseline"}
    )
    fusion = gauche.merge(droite, on="produit", how="inner")
    fusion["delta_mae"] = (fusion["mae_modele"] - fusion["mae_baseline"]).round(4)
    fusion["gain_mae_pct"] = (
        100 * (fusion["mae_baseline"] - fusion["mae_modele"]) / fusion["mae_baseline"]
    ).round(2)
    fusion["modele_gagne"] = fusion["delta_mae"] < 0
    return fusion.sort_values("gain_mae_pct", ascending=False).reset_index(drop=True)


# --- Orchestration --------------------------------------------------------------


def mener_evaluation(config: dict) -> dict:
    """Evaluation finale complete du modele gele. **Aucun apprentissage.**"""
    logger.info("=" * 70)
    logger.info("EVALUATION FINALE — modele gele, maille %s", MAILLE)
    logger.info("=" * 70)

    # --- A. Garde-fous du modele, AVANT toute lecture du test.
    modele, conformite = charger_modele_gele(config)
    metadonnees = charger_metadonnees(config)
    features = list(modele.feature_name())
    empreinte_initiale = conformite["sha256"]

    if list(metadonnees.get("features", [])) != features:
        raise ValueError(
            "Les variables des metadonnees ne correspondent pas a celles du "
            "booster. L'artefact et sa fiche ne decrivent pas le meme modele."
        )

    # --- Chargement. Le test s'ouvre ici, une seule fois.
    developpement, test = charger_jeux(config)
    developpement = restreindre_perimetre(config, developpement)
    test = restreindre_perimetre(config, test)

    # --- B, C, D. Garde-fous du test, du perimetre et des variables.
    bornes = verifier_bornes_test(config, test)
    disjonction = verifier_disjonction(developpement, test)
    perimetre = verifier_perimetre_test(config, test)
    controle_features = verifier_features_test(config, test, features)

    logger.info(
        "Garde-fous franchis : test %s -> %s (%d jours, %d lignes), %d produits, "
        "%d variables.",
        bornes["min_date_test"], bornes["max_date_test"], bornes["n_jours"],
        bornes["n_lignes"], perimetre["n_produits"], controle_features["n_features"],
    )

    # --- Previsions du modele gele.
    test = test.assign(**{COLONNE_PREVISION: predire_test(modele, test, features)})

    # --- Metriques.
    tableau_modele = evaluer_colonne(config, test, developpement, COLONNE_PREVISION)
    global_modele = metriques_globales(tableau_modele)
    agregations = metrics.agreger(_actifs(tableau_modele), list(METRIQUES))

    table_baselines, tableaux_baselines = evaluer_baselines(config, test, developpement)
    comparaison = comparer_aux_baselines(global_modele, table_baselines)

    tableau_baseline_decision = tableaux_baselines.get(BASELINE_DECISION)
    par_produit_compare = (
        comparer_par_produit(tableau_modele, tableau_baseline_decision)
        if tableau_baseline_decision is not None else pd.DataFrame()
    )

    # --- Verification finale : le modele n'a pas bouge.
    integrite = verifier_modele_intact(Path(conformite["chemin"]), empreinte_initiale)

    return {
        "conformite_modele": conformite,
        "integrite": integrite,
        "metadonnees": metadonnees,
        "bornes": bornes,
        "disjonction": disjonction,
        "perimetre": perimetre,
        "controle_features": controle_features,
        "global": global_modele,
        "agregations": agregations,
        "par_produit": classer_produits(tableau_modele),
        "tableau_brut": tableau_modele,
        "baselines": table_baselines,
        "comparaison_baselines": comparaison,
        "comparaison_par_produit": par_produit_compare,
        "backtesting": comparer_au_backtesting(global_modele),
        "biais": analyser_biais(tableau_modele),
        "biais_par_produit": tableau_biais_par_produit(tableau_modele),
        "temporel": analyser_temporel(config, test, developpement, "semaine"),
    }


def _lecture_globale(bloc: dict) -> dict:
    """Les chiffres de synthese qui servent a rediger la conclusion."""
    comparaison = bloc["comparaison_baselines"]
    ligne = comparaison[comparaison["modele"] == BASELINE_DECISION]
    gain_mae = float(ligne["gain_mae_pct"].iloc[0]) if not ligne.empty else np.nan
    gain_mase = float(ligne["gain_mase_pct"].iloc[0]) if not ligne.empty else np.nan
    gain_rmsse = float(ligne["gain_rmsse_pct"].iloc[0]) if not ligne.empty else np.nan

    par_produit = bloc["par_produit"]
    compare = bloc["comparaison_par_produit"]
    temporel = bloc["temporel"]

    return {
        "gain_mae_pct": gain_mae,
        "gain_mase_pct": gain_mase,
        "gain_rmsse_pct": gain_rmsse,
        "n_performants": int((par_produit["verdict"] == "performant").sum()),
        "n_faibles": int((par_produit["verdict"] == "faible").sum()),
        "n_produits": int(len(par_produit)),
        "n_gagnes_baseline": int(compare["modele_gagne"].sum()) if not compare.empty else 0,
        "n_compares": int(len(compare)),
        "gain_mae_pct_min": float(temporel["gain_mae_pct"].min()) if not temporel.empty else np.nan,
        "gain_mae_pct_max": float(temporel["gain_mae_pct"].max()) if not temporel.empty else np.nan,
        "n_periodes": int(len(temporel)),
        "n_periodes_gagnees": int((temporel["gain_mae_pct"] > 0).sum()) if not temporel.empty else 0,
    }


def ecrire_rapport(bloc: dict, chemin: Path = CHEMIN_RAPPORT) -> Path:
    """Redige reports/evaluation_finale_15min.md."""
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

    ajouter(f"""# Étape 12 — Évaluation finale du modèle 15 minutes sur le test scellé

**Stage PFA Wafacash Maroc — prévision de l'activité MyWafacash multi-produits**

> **Le test a été ouvert ici pour la première et unique fois.** Le modèle évalué
> est l'artefact **gelé** de l'étape 11 : il n'a pas été réentraîné, et son
> empreinte SHA-256 est identique avant et après l'évaluation.

**Ce rapport est une mesure, pas une sélection.** Aucun de ses chiffres ne doit
servir à choisir un modèle, un hyperparamètre ou une variable : ce serait
retransformer le test en jeu de validation, et le chiffre publié redeviendrait
optimiste sans qu'aucune métrique ne le signale.

---

## 1. Configuration du modèle évalué

| Élément | Valeur |
|---|---|
| Artefact | `{conformite['chemin']}` |
| Empreinte SHA-256 | `{conformite['sha256'][:32]}…` |
| Maille | `{MAILLE}` |
| Périmètre | `{perimetre['perimetre']}` (D-059/D-063) |
| Type | LightGBM global multi-produits |
| `objective` | `{metadonnees['objective']}` |
| `metric` | `{metadonnees['metric']}` (protocole D-064) |
| `num_iterations` | **{metadonnees['num_iterations']}**, fixe |
| Arbres construits | **{conformite['arbres']}** |
| Arrêt anticipé | {metadonnees['early_stopping']} |
| Validation terminale | {metadonnees['validation_terminale']} |
| `learning_rate` | {hyper.get('learning_rate')} |
| `num_leaves` | {hyper.get('num_leaves')} |
| `min_data_in_leaf` | {hyper.get('min_data_in_leaf')} |
| `feature_fraction` | {hyper.get('feature_fraction')} |
| `bagging_fraction` | {hyper.get('bagging_fraction')} |
| `bagging_freq` | {hyper.get('bagging_freq')} |
| `lambda_l2` | {hyper.get('lambda_l2')} |
| Graine | {metadonnees['reproductibilite']['seed']} |

## 2. Période d'entraînement

**{periode['debut']} → {periode['fin']}** — {periode['n_jours']} jours,
{periode['n_lignes']:,} lignes.

Le début au {periode['debut']} et non au 2025-01-01 vient de la profondeur du
décalage le plus long (`lag_1344`, 14 jours) : les premières journées n'ont pas
de variables décalées complètes et ne figurent pas dans le jeu de variables de
l'étape 5.

## 3. Période du test

**{bornes['min_date_test']} → {bornes['max_date_test']}** —
{bornes['n_jours']} jours.

| Contrôle | Résultat |
|---|---|
| `min(date test)` ≥ {bornes['debut_test_declare']} | ✅ {bornes['min_date_test']} |
| `max(date test)` ≤ {bornes['fin_test_declaree']} | ✅ {bornes['max_date_test']} |
| `max(date dév.)` < `min(date test)` | ✅ écart {bloc['disjonction']['ecart_heures']} h |

## 4. Volumétrie

| Élément | Valeur |
|---|---|
| Lignes de test | **{bornes['n_lignes']:,}** |
| Jours de test | {bornes['n_jours']} |
| Produits | **{perimetre['n_produits']}** |
| Variables | **{bloc['controle_features']['n_features']}** |

Produits évalués : {', '.join(f'`{p}`' for p in perimetre['produits'])}.

---

## 7. Métriques globales

Convention d'agrégation : **moyenne non pondérée sur les produits actifs**,
identique à celle du backtesting (étape 10). Chaque produit compte pour un ;
c'est la seule agrégation qui rende le chiffre du test comparable à celui du
développement.
""")

    global_modele = bloc["global"]
    table_globale = pd.DataFrame([{
        "modele": "LightGBM final",
        **{m: round(global_modele.get(m, np.nan), 4) for m in METRIQUES},
    }])
    ajouter(rb._markdown(table_globale))

    ajouter("""
> **Le SMAPE n'est pas calculé.** Il n'appartient pas au protocole du projet,
> qui l'a explicitement écarté : indéfini quand prévu et réel sont tous deux
> nuls (20 % des points à 15 minutes) et saturé à 200 % dès que l'un des deux
> l'est. L'ajouter pour la seule évaluation finale reviendrait à inventer une
> métrique après avoir vu les résultats.

### Les deux agrégations

Les deux sont publiées parce qu'elles ne disent pas la même chose, et qu'une
seule serait toujours l'argument le plus flatteur : `non_ponderee` mesure la
performance **méthodologique** (la méthode marche-t-elle sur des séries
variées ?), `ponderee_volume` la performance **métier** (les gros produits
pèsent ce qu'ils pèsent).
""")
    ajouter(rb._markdown(bloc["agregations"].round(4)))

    ajouter(f"""
### Dénominateurs du MASE et du RMSSE

Le dénominateur est le **MAE du naïf saisonnier calculé sur la période
d'entraînement**, produit par produit — jamais sur la période évaluée. C'est la
règle du projet (`metrics.denominateur_mase`), et c'est ce qui rend le MASE du
test directement comparable à celui du backtesting : les deux divisent par le
même nombre. Le calculer sur le test changerait de dénominateur et rendrait la
comparaison des deux chiffres trompeuse.

Période saisonnière à 15 minutes : **672 créneaux** (une semaine). Les
dénominateurs produit par produit figurent dans le tableau de la section 8,
colonne `denominateur_mase`, avec leur statut.

---

## 8. Métriques par produit

Verdict de **lecture** : `performant` si MASE < {SEUIL_MASE_PERFORMANT:.0f} — le modèle fait mieux
que le naïf saisonnier sur ce produit. C'est une convention de présentation
destinée à empêcher qu'un mauvais produit disparaisse derrière la moyenne ; elle
n'écarte aucun produit et ne sélectionne rien.
""")
    ajouter(rb._markdown(bloc["par_produit"].round(4)))

    ajouter(f"""
**Lecture : {lecture['n_performants']} produit(s) performant(s) (MASE < 1),
{lecture['n_faibles']} faible(s) sur {lecture['n_produits']}.**

---

## 9. Comparaison aux baselines du projet

Les cinq références sont celles **déjà définies** par le projet
(`config.baselines.liste`), évaluées sur exactement le même test, les mêmes
lignes et les mêmes dénominateurs. Aucune baseline n'a été créée pour cette
étape.

`gain_*_pct` positif = le LightGBM **réduit** l'erreur par rapport à la baseline.
""")
    ajouter(rb._markdown(bloc["comparaison_baselines"].round(4)))

    ajouter(f"""
La baseline qui **décide** est `{BASELINE_DECISION}` : c'est l'outil affiché
aujourd'hui par le pilotage interne. Un modèle qui ne la bat pas n'a aucune
justification opérationnelle, quelles que soient ses autres métriques.

### Produit par produit, contre `{BASELINE_DECISION}`

Un modèle peut améliorer la moyenne en dégradant la majorité des produits : la
règle de décision du projet impose de le voir (D-026).
""")
    if not bloc["comparaison_par_produit"].empty:
        ajouter(rb._markdown(bloc["comparaison_par_produit"].round(4)))
        ajouter(
            f"\n**{lecture['n_gagnes_baseline']} produit(s) sur "
            f"{lecture['n_compares']} où le modèle bat la baseline métier.**\n"
        )

    ajouter("""
---

## 10. Comparaison au backtesting (étape 10)

C'est la question de la **généralisation** : la performance observée pendant le
développement se retrouve-t-elle hors échantillon ?

Les deux colonnes sont comparables parce qu'elles partagent la convention
d'agrégation (moyenne non pondérée sur les produits actifs) et la règle du
dénominateur du MASE (calculé sur l'entraînement). Elles ne sont pas pour autant
identiques par construction : le backtesting moyenne **11 fenêtres de 28 jours**
à l'intérieur du développement, le test est une **période unique de 71 jours**
qui suit l'entraînement. Un écart n'est donc pas mécaniquement un défaut de
généralisation — il peut refléter la difficulté propre de la période de test.

`ecart` positif = le test est **plus élevé** que le backtesting (donc pire, sauf
pour le biais dont seul le signe et l'amplitude comptent).
""")
    ajouter(rb._markdown(bloc["backtesting"].round(4)))

    ajouter(f"""
---

## 11. Analyse du biais

Le biais était déjà la réserve principale de la comparaison Poisson/Tweedie
(étape 8.5 : Tweedie améliorait le MAE de 3 % en dégradant le biais de 80 %).
**Cette section est uniquement diagnostique** — aucun recalage n'est appliqué.
Corriger un biais après avoir vu le test reviendrait à ajuster le modèle sur le
test.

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

    ajouter(f"""
---

## 12. Analyse temporelle

Découpage par **semaine calendaire** : une dizaine de points sur
{bornes['n_jours']} jours — assez pour voir une dérive, assez peu pour rester
lisible. Le dénominateur du MASE reste celui du développement, identique pour
toutes les périodes : le faire varier d'une semaine à l'autre rendrait les MASE
hebdomadaires incomparables entre eux.

`gain_mae_pct` compare le modèle à `{BASELINE_DECISION}` **sur la même semaine**.
""")
    ajouter(rb._markdown(bloc["temporel"]))

    ajouter(f"""
**{lecture['n_periodes_gagnees']} semaine(s) gagnée(s) sur {lecture['n_periodes']}**,
gain compris entre {lecture['gain_mae_pct_min']} % et {lecture['gain_mae_pct_max']} %.

---

## 13. Limites

1. **Une seule période de test.** 71 jours, non répétables : le chiffre publié
   porte l'aléa propre de cette fenêtre. Le backtesting, avec ses 11 fenêtres,
   reste la meilleure estimation de la performance *moyenne* ; le test dit ce
   qui s'est passé sur *cette* période.
2. **Le test couvre l'Aïd al-Adha (27-28 mai) et Aouel Moharram (17 juin).** Ces
   événements sont représentés dans l'entraînement, mais une seule fois chacun
   par an : leur effet est appris sur peu d'observations.
3. **Le dénominateur du MASE vient du développement.** C'est la règle du projet
   et la condition de la comparabilité, mais elle implique que le MASE du test
   mesure la performance *relative à la difficulté du développement*, pas à
   celle du test.
4. **Les créneaux masqués sont exclus**, jamais comptés comme des zéros. La part
   exclue figure dans le tableau par produit (`n_cible_masquee`) : un masque
   large embellirait mécaniquement les scores en retirant du dénominateur les
   périodes difficiles.
5. **Aucune ré-optimisation n'est permise à partir de ces résultats.** Ils sont
   une mesure finale. Les utiliser pour sélectionner quoi que ce soit
   transformerait le test en jeu de validation.

---

## 14. Reproductibilité

```bash
python -m src.models.evaluate_final --je-confirme-evaluation-finale
```

Ce module **n'entraîne rien** : aucun appel à `lgb.train`, à
`lightgbm_model.entrainer` ni à `run_final.entrainer_final`. Le booster est relu
depuis le disque et sert uniquement à prédire. L'empreinte SHA-256 du fichier est
prise avant et après l'évaluation et comparée :
**{bloc['integrite']['intact']}**.

Exports : `data/processed/evaluation_finale_*.csv`.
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
            "L'evaluation finale ouvre le jeu de test SCELLE. Elle exige "
            "--je-confirme-evaluation-finale. Pour tout le reste, utiliser le "
            "developpement et les plis de validation."
        )

    config = load_config()
    fixer_graines(config)

    bloc = mener_evaluation(config)

    CHEMIN_PAR_PRODUIT.parent.mkdir(parents=True, exist_ok=True)
    bloc["par_produit"].to_csv(CHEMIN_PAR_PRODUIT, index=False)
    pd.DataFrame([bloc["global"]]).to_csv(CHEMIN_GLOBAL, index=False)
    bloc["comparaison_baselines"].to_csv(CHEMIN_BASELINES, index=False)
    bloc["temporel"].to_csv(CHEMIN_TEMPOREL, index=False)
    logger.info("Artefacts ecrits dans data/processed/evaluation_finale_*.csv")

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
            "Evaluation finale du modele gele sur le test scelle. Ce module "
            "n'entraine rien : il relit models/final_15min.txt et mesure."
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
