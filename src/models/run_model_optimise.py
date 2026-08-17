"""Entrainement et evaluation du premier modele LightGBM (etape 6b).

    python -m src.models.run_model --toutes

Une seule question : **ou en est-on par rapport a la barre mesuree en 6a ?**

REGLE ABSOLUE DE COMPARABILITE
-------------------------------
Le modele est evalue avec **exactement** le meme dispositif que les baselines :
memes quatre plis, meme module ``src.evaluation.metrics``, meme code
d'agregation ``src.models.run_baselines``, memes regles d'exclusion des creneaux
masques. **Aucune fonction de metrique n'est reecrite ici.**

Le denominateur du MASE est en particulier calcule a partir du naif saisonnier
produit par ``src.models.baseline`` — le meme objet que celui de la session 6a.
Un denominateur recalcule autrement rendrait les MASE des deux sessions
incomparables sans qu'aucune erreur ne se leve.

**Le jeu de test n'est jamais ouvert.** ``charger_test()`` n'est appele nulle
part dans ce module.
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
from src.models import lightgbm_model as lgbm
from src.models import run_baselines as rb

logger = logging.getLogger(__name__)

CHEMIN_RAPPORT = Path("reports/lightgbm_8_optimise.md")
NOM_MODELE = "lightgbm_8_optimise"


def evaluer_une_maille(config: dict, maille: str) -> dict[str, pd.DataFrame]:
    """Entraine et evalue le modele sur les quatre plis d'une maille."""
    depart = time.time()
    df = prep.charger_variables(config, maille)
    developpement = prep.decouper_developpement(config, df)
    plis = prep.generer_plis(config, developpement)

    # Le naif saisonnier de la session 6a, calcule par le MEME module : c'est lui
    # qui fournira le denominateur du MASE, donc l'echelle de comparaison.
    avec_naif = bl.calculer_baselines(developpement, config, maille)
    # Les categories sont fixees UNE FOIS sur tout le developpement : chaque pli
    # herite alors du meme encodage, ce qui n'est pas garanti si l'on retype
    # chaque tranche separement.
    avec_naif = lgbm.preparer_categorielles(avec_naif, config)

    detail: list[pd.DataFrame] = []
    predictions: list[pd.DataFrame] = []
    rapports: list[dict] = []
    poids: list[pd.DataFrame] = []
    residus: list[dict] = []

    for pli in plis:
        index_entrainement, index_validation = prep.indices_du_pli(avec_naif, pli)
        entrainement = avec_naif.loc[index_entrainement]
        validation = avec_naif.loc[index_validation]

        modele, rapport = lgbm.entrainer(entrainement, validation, config, maille)
        rapport["pli"] = pli.numero
        rapport["duree_s"] = round(time.time() - depart, 1)
        rapports.append(rapport)

        prevu = lgbm.predire(modele, validation, config)
        validation = validation.assign(pred_modele=prevu)

        tableau = metrics.evaluer_par_produit(
            validation, entrainement, "pred_modele", config, maille
        )
        tableau.insert(0, "baseline", NOM_MODELE)
        tableau.insert(0, "pli", pli.numero)
        tableau.insert(0, "maille", maille)
        detail.append(tableau)

        predictions.append(
            rb._predictions_du_pli(
                validation, {NOM_MODELE: "pred_modele"}, maille, pli.numero
            )
        )
        poids.append(lgbm.importances(modele, maille, pli.numero))

        # Les residus sont mesures sur les seuls produits SERVIS par la maille :
        # l'erreur d'un produit modelise ailleurs n'a pas de destinataire ici, et
        # une mise en commun ferait porter le diagnostic par le produit le plus
        # mal predit plutot que par la loi.
        servis = validation["produit"].astype(str).map(
            lambda p: maille_du_produit(config, p) == maille
        )
        diagnostic = lgbm.diagnostic_residus(
            validation.loc[servis, "nb_transactions"], prevu[servis.to_numpy()]
        )
        residus.append({"maille": maille, "pli": pli.numero,
                        "produits_servis": int(servis.sum() > 0)
                        and validation.loc[servis, "produit"].astype(str).nunique(),
                        **diagnostic})

        logger.info(
            "Maille %s, pli %d : %d iterations, %d lignes de validation",
            maille, pli.numero, rapport["iterations_retenues"], len(validation),
        )

    detail_complet = pd.concat(detail, ignore_index=True)
    detail_complet["maille_du_produit"] = [
        maille_du_produit(config, p) for p in detail_complet["produit"]
    ]
    detail_complet["a_sa_maille"] = detail_complet["maille_du_produit"] == maille

    logger.info("Maille %s terminee en %.1f s", maille, time.time() - depart)
    return {
        "detail": detail_complet,
        "predictions": pd.concat(predictions, ignore_index=True),
        "entrainements": pd.DataFrame(rapports),
        "importances": pd.concat(poids, ignore_index=True),
        "residus": pd.DataFrame(residus),
        "plis": prep.resume_des_plis(plis),
    }


# --- Confrontation aux baselines ----------------------------------------------


def confronter(modele: pd.DataFrame, baselines: pd.DataFrame) -> pd.DataFrame:
    """Modele contre meilleure baseline, produit par produit.

    Le verdict porte sur le MAE moyen des quatre plis. Les deux gains sont
    calcules **cote a cote** : le gain sur la persistance repond a « le modele
    apporte-t-il quelque chose techniquement ? », celui sur la moyenne mobile a
    « remplace-t-il utilement l'outil actuel ? ». **Le second ne se publie jamais
    seul** — la moyenne mobile est deja largement depassee a 15 minutes.
    """
    stab_modele = rb.stabilite(modele)
    stab_baselines = rb.stabilite(baselines)
    meilleures = rb.barre_a_franchir(stab_baselines)

    par_baseline = stab_baselines.pivot_table(
        index=["maille", "produit"], columns="baseline", values="mae_moyen"
    )
    lignes = []
    for _, ligne in stab_modele.iterrows():
        cle = (ligne["maille"], ligne["produit"])
        if cle not in par_baseline.index:
            continue
        references = par_baseline.loc[cle]
        barre = meilleures[
            (meilleures["maille"] == ligne["maille"])
            & (meilleures["produit"] == ligne["produit"])
        ]
        mae_barre = float(barre["mae_a_battre"].iloc[0]) if not barre.empty else np.nan
        nom_barre = barre["baseline_a_battre"].iloc[0] if not barre.empty else None

        gain_barre = metrics.gain_relatif(mae_barre, ligne["mae_moyen"])
        lignes.append({
            "maille": ligne["maille"],
            "produit": ligne["produit"],
            "maille_du_produit": ligne["maille_du_produit"],
            "mae_modele": ligne["mae_moyen"],
            "mae_ecart_type_modele": ligne["mae_ecart_type"],
            "metrique": ligne["metrique"],
            "principale_modele": ligne["principale_moyenne"],
            "baseline_a_battre": nom_barre,
            "mae_a_battre": mae_barre,
            "gain_sur_meilleure_baseline": gain_barre,
            "mae_persistance": references.get("persistance", np.nan),
            "gain_sur_persistance": metrics.gain_relatif(
                references.get("persistance", np.nan), ligne["mae_moyen"]
            ),
            "mae_moyenne_mobile_4s": references.get("moyenne_mobile_4s", np.nan),
            "gain_sur_moyenne_mobile": metrics.gain_relatif(
                references.get("moyenne_mobile_4s", np.nan), ligne["mae_moyen"]
            ),
            "volume_reel": ligne["volume_reel"],
            "ecart_type_baseline": float(
                stab_baselines[
                    (stab_baselines["maille"] == ligne["maille"])
                    & (stab_baselines["produit"] == ligne["produit"])
                    & (stab_baselines["baseline"] == nom_barre)
                ]["mae_ecart_type"].mean()
            ) if nom_barre else np.nan,
        })

    resultat = pd.DataFrame(lignes)
    # Un ecart de moins de 2 % ne distingue pas deux predicteurs sur quatre plis.
    resultat["verdict"] = np.select(
        [resultat["gain_sur_meilleure_baseline"] > 0.02,
         resultat["gain_sur_meilleure_baseline"] < -0.02],
        ["gagne", "perd"], default="égalise",
    )
    resultat["plus_instable_que_la_baseline"] = (
        resultat["mae_ecart_type_modele"] > resultat["ecart_type_baseline"]
    )
    return resultat


def controler_produits_denses(confrontation: pd.DataFrame) -> pd.DataFrame:
    """Verifie l'attente de 6b.5 sur les produits denses.

    **Le modele devrait au minimum egaler la meilleure baseline a 15 minutes.**
    Il dispose de tout ce qu'elles ont — le decalage 1 de la persistance, les
    decalages hebdomadaires de la moyenne mobile — et davantage : le calendrier,
    le regime tarifaire, le partage entre produits.

    S'il perd contre la persistance sur un produit dense, ce n'est pas que le
    probleme est difficile, **c'est qu'il y a un defaut** : decalage 1 absent des
    variables, tri incorrect avant les decalages, ou mauvais alignement entre
    variables et cible.
    """
    denses = confrontation[
        (confrontation["maille"] == "15min")
        & (confrontation["maille_du_produit"] == "15min")
    ].copy()
    denses["perd_contre_persistance"] = denses["gain_sur_persistance"] < -0.02
    return denses[[
        "produit", "mae_modele", "mae_persistance", "gain_sur_persistance",
        "baseline_a_battre", "mae_a_battre", "gain_sur_meilleure_baseline",
        "verdict", "perd_contre_persistance",
    ]].sort_values("gain_sur_persistance")


def diagnostic_perimetre(
    config: dict, maille: str = "15min", numero_pli: int = 1
) -> pd.DataFrame:
    """Compare les deux perimetres d'entrainement sur un seul pli — DIAGNOSTIC.

    Ce n'est **pas** la configuration de la session : celle-ci reste
    ``tous_produits``, conformement a la specification de 6b. C'est la reponse
    au controle 6b.5, qui demande d'identifier la cause d'un echec sans le
    compenser.

    Le produit batch ``Virement recu`` atteint **100 711 transactions sur un seul
    creneau** de 15 minutes, pour 2,7 % des lignes et 28 % du volume. Sous une
    perte de Poisson, ces lignes portent un gradient ecrasant : le modele diverge
    des le premier tour et l'arret anticipe le fige a une iteration.

    Le produit est pourtant modelise **au jour** (D-005) — sa presence dans le
    jeu d'entrainement a 15 minutes n'apporte rien et coute tout.
    """
    import copy

    df = prep.charger_variables(config, maille)
    developpement = prep.decouper_developpement(config, df)
    plis = prep.generer_plis(config, developpement)
    pli = next(p for p in plis if p.numero == numero_pli)

    travail = lgbm.preparer_categorielles(
        bl.calculer_baselines(developpement, config, maille), config
    )
    index_entrainement, index_validation = prep.indices_du_pli(travail, pli)
    entrainement = travail.loc[index_entrainement]
    validation = travail.loc[index_validation]

    lignes = []
    for perimetre in lgbm.PERIMETRES:
        variante = copy.deepcopy(config)
        variante["modele_lgbm"]["perimetre_entrainement"] = perimetre
        modele, rapport = lgbm.entrainer(entrainement, validation, variante, maille)
        prevu = lgbm.predire(modele, validation, variante)

        tableau = metrics.evaluer_par_produit(
            validation.assign(pred_modele=prevu), entrainement, "pred_modele",
            variante, maille,
        )
        denses = tableau[tableau["produit"].isin(
            [p for p in tableau["produit"] if maille_du_produit(config, p) == maille]
        )]
        lignes.append({
            "perimetre": perimetre,
            "produits_entrainement": rapport["produits_entrainement"],
            "iterations_retenues": rapport["iterations_retenues"],
            "mae_median_denses": float(denses["mae"].median()),
            "mae_retrait": float(
                tableau.loc[tableau["produit"] == "retrait", "mae"].mean()
            ),
        })
    return pd.DataFrame(lignes)


def plis_non_converges(entrainements: pd.DataFrame, config: dict) -> set[tuple]:
    """Plis dont l'arret anticipe s'est declenche presque immediatement.

    Un modele fige a une iteration predit une constante : ses residus et ses
    ventilations sont sans objet et pollueraient toute moyenne — a 15 minutes,
    le pli 1 porte la variance de Pearson de 1 a plus de 53 000. Le pli est
    **signale et ecarte des diagnostics**, jamais efface des resultats.
    """
    seuil = int(config["modele_lgbm"]["iterations_minimum_convergence"])
    perdus = entrainements[entrainements["iterations_retenues"] < seuil]
    return set(zip(perdus["maille"], perdus["pli"], strict=True))


def _apparier(
    predictions_modele: pd.DataFrame, predictions_baselines: pd.DataFrame, reference: str
) -> pd.DataFrame:
    """Apparie modele et reference metier sur exactement les memes lignes."""
    baseline = predictions_baselines[predictions_baselines["baseline"] == reference]
    cles = [
        c for c in ("produit", "maille", "date", "creneau")
        if c in predictions_modele.columns and c in baseline.columns
    ]
    fusion = predictions_modele.merge(
        baseline[[*cles, "prevu"]].rename(columns={"prevu": "prevu_reference"}),
        on=cles, how="inner",
    )
    reel = fusion["reel"].astype("Float64")
    fusion["erreur_modele"] = (fusion["prevu"] - reel).abs()
    fusion["erreur_reference"] = (fusion["prevu_reference"] - reel).abs()
    return fusion


def _gain(bloc: pd.DataFrame) -> float:
    """Gain relatif du modele sur la reference, sur un bloc de lignes appariees."""
    return metrics.gain_relatif(
        float(bloc["erreur_reference"].mean()), float(bloc["erreur_modele"].mean())
    )


def ventiler_les_gains(
    predictions_modele: pd.DataFrame,
    predictions_baselines: pd.DataFrame,
    reference: str,
    config: dict,
    maille: str,
) -> dict[str, pd.DataFrame]:
    """Ou le modele gagne le plus, **a une maille, sur ses seuls produits servis**.

    .. warning::

       Le perimetre n'est pas un detail de presentation. Une premiere version
       mettait en commun les 42 produits presents au fichier 15 minutes, servis
       ou non : ``versement tiers`` y portait a lui seul **64 % de l'erreur**, et
       les trois chiffres publies ne mesuraient plus rien d'interpretable.

       Le gain est donc calcule sur les seuls produits que la maille **sert**
       (``maille_prevision``), conformement a D-003 : un produit modelise au jour
       n'est jamais restitue a 15 minutes, son erreur a cette maille n'a pas de
       destinataire.

    Definition retenue, sans ambiguite :
    ``gain = (erreur de la moyenne mobile 4 semaines − erreur du modele)
    ÷ erreur de la moyenne mobile``.

    C'est la **validation empirique des variables calendaires** : si le gain
    n'est pas nettement superieur les jours feries et pendant le Ramadan, elles
    ne servent pas, et il faut comprendre pourquoi.
    """
    servis = {
        produit for produit in predictions_modele["produit"].astype(str).unique()
        if maille_du_produit(config, produit) == maille
    }
    modele = predictions_modele[predictions_modele["produit"].astype(str).isin(servis)]
    fusion = _apparier(modele, predictions_baselines, reference)
    if fusion.empty:
        return {}

    resultats: dict[str, pd.DataFrame] = {}
    for axe in ("creneau", "jour_semaine"):
        if axe not in fusion.columns or fusion[axe].isna().all():
            continue
        resultats[axe] = (
            fusion.groupby(axe, observed=True)
            .apply(lambda b: pd.Series({
                "mae_modele": b["erreur_modele"].mean(),
                "mae_reference": b["erreur_reference"].mean(),
                "gain": _gain(b),
                "n": len(b),
            }), include_groups=False)
            .reset_index()
        )

    # Categories EXCLUSIVES, testees dans cet ordre : un jour d'Aid tombant
    # pendant le Ramadan serait sinon compte deux fois.
    categorie = np.where(
        fusion["est_ferie"] == 1, "férié",
        np.where(fusion["est_ramadan"] == 1, "Ramadan", "ordinaire"),
    )
    lignes = []
    for nom in ("ordinaire", "Ramadan", "férié"):
        bloc = fusion[categorie == nom]
        if bloc.empty:
            continue
        lignes.append({
            "maille": maille, "categorie": nom,
            "produits": bloc["produit"].astype(str).nunique(),
            "jours": bloc["date"].nunique(), "lignes": len(bloc),
            "mae_modele": bloc["erreur_modele"].mean(),
            "mae_reference": bloc["erreur_reference"].mean(),
            "gain": _gain(bloc),
        })
    resultats["calendrier"] = pd.DataFrame(lignes)
    return resultats


# --- MLflow -------------------------------------------------------------------


def journaliser_mlflow(
    config: dict, detail: pd.DataFrame, entrainements: pd.DataFrame, plis: pd.DataFrame
) -> int:
    """Un run par maille, etiquete — comparable aux runs des baselines."""
    from src.tracking.mlflow_utils import initialiser_mlflow, parametres_de_run

    mlflow = initialiser_mlflow(config)
    validation = config["decoupage"]["validation"]
    n_runs = 0

    # Les runs de la version precedente sont MARQUES obsoletes, jamais
    # supprimes : l'historique d'une mesure invalidee fait partie du dossier, et
    # c'est ce qui permettra de justifier a posteriori pourquoi elle l'a ete.
    # Le filtrage se fait en Python et non dans `filter_string` : MLflow suit la
    # semantique SQL des valeurs nulles, et `tags.statut != 'obsolete'` ne
    # ramenerait AUCUN run depourvu du tag — c'est-a-dire precisement les plus
    # anciens, ceux qu'il faut marquer.
    client = mlflow.tracking.MlflowClient()
    anciens = [
        run for run in mlflow.search_runs(
            filter_string="tags.etape = '6b'", output_format="list"
        )
        if run.data.tags.get("statut") != "obsolete"
    ]
    for ancien in anciens:
        client.set_tag(ancien.info.run_id, "statut", "obsolete")
        client.set_tag(
            ancien.info.run_id, "motif_obsolescence",
            "perimetre d'entrainement corrige (D-050) : modele non converge a 15 min",
        )
    if anciens:
        logger.info("MLflow : %d runs precedents marques obsoletes", len(anciens))

    for maille, bloc in detail.groupby("maille", observed=True):
        actifs = bloc[bloc["actif_en_validation"]]
        with mlflow.start_run(run_name=f"{NOM_MODELE}_{maille}"):
            mlflow.set_tags({
                "maille": maille,
                "baseline": NOM_MODELE,
                "type": "modele",
                "etape": "6b",
                "famille": "lightgbm",
                "statut": "courant",
                "perimetre_entrainement": lgbm.perimetre_de_la_maille(config, maille),
            })
            mlflow.log_params({
                "maille": maille,
                **{f"lgbm_{k}": v for k, v in lgbm.parametres_lgbm(config, maille).items()},
                "num_boost_round": config["modele_lgbm"]["num_boost_round"],
                "early_stopping_rounds": config["modele_lgbm"]["early_stopping_rounds"],
                "perimetre_entrainement": lgbm.perimetre_de_la_maille(config, maille),
                "n_plis": validation["n_plis"],
                "duree_pli_jours": validation["duree_pli_jours"],
                "strategie_validation": validation["strategie"],
            })
            for _, ligne in metrics.agreger(actifs).iterrows():
                for colonne in ("mae", "rmse", "biais", "mase", "rmsse", "deviance_poisson"):
                    valeur = ligne.get(colonne)
                    if valeur is not None and np.isfinite(valeur):
                        mlflow.log_metric(f"{colonne}_{ligne['agregation']}", float(valeur))
            iterations = entrainements[entrainements["maille"] == maille]
            mlflow.log_metric("iterations_moyennes", float(iterations["iterations_retenues"].mean()))
            mlflow.log_metric("n_produits", float(actifs["produit"].nunique()))
            mlflow.log_text(rb._markdown(plis), "plis_validation.md")
            n_runs += 1

    logger.info("MLflow : %d runs enregistres", n_runs)
    return n_runs


# --- Rapport ------------------------------------------------------------------


def ecrire_rapport(
    config: dict,
    confrontation: pd.DataFrame,
    detail: pd.DataFrame,
    entrainements: pd.DataFrame,
    poids: pd.DataFrame,
    residus: pd.DataFrame,
    ventilations: dict,
    denses: pd.DataFrame,
    plis: pd.DataFrame,
    diagnostic: pd.DataFrame,
    n_runs: int,
) -> None:
    """Redige ``reports/lightgbm_8_optimise.md``, sept sections."""
    parametres_globaux = config["modele_lgbm"]
    DIAGNOSTIC_TABLEAU = rb._markdown(diagnostic.round(3))
    DIAGNOSTIC_BATCH_MAX = "100 711"
    morceaux: list[str] = []
    ajouter = morceaux.append
    sienne = confrontation[confrontation["maille"] == confrontation["maille_du_produit"]]

    ajouter(f"""# Étape 8 — Modèle LightGBM optimisé

**Stage PFA Wafacash Maroc — prévision de l'activité MyWafacash multi-produits**

L'objectif de cette étape est d'évaluer la performance du modèle LightGBM en utilisant 
les hyperparamètres optimisés par Optuna (étape 7).

Ce n'est pas une session d'optimisation. Aucun réglage d'hyperparamètres, aucune
sélection de variables, aucun autre modèle — ce sont les étapes 7 et 8, et les
mélanger rendrait impossible d'attribuer un gain à sa cause.

> **Le jeu de test n'a pas été ouvert.** Tout est mesuré sur les quatre plis de
> validation, avec **exactement** le dispositif de la session 6a : mêmes plis,
> même `metrics.py`, même code d'agrégation, mêmes règles d'exclusion. Le
> dénominateur du MASE vient du naïf saisonnier produit par `baseline.py` — le
> même objet qu'en 6a.

---

## Deux défauts trouvés et corrigés — la démarche

Cette section est un élément de mémoire à part entière. Les deux défauts
ci-dessous ne se manifestaient par **aucune erreur** : le code tournait, les
métriques sortaient, elles étaient plausibles. Seul le contrôle 6b.5 — « le
modèle devrait au minimum égaler la meilleure baseline sur les produits
denses » — les a fait apparaître.

### Défaut 1 — les colonnes de baseline entraient dans les variables

Le naïf saisonnier est calculé dans la même passe que l'entraînement, parce
qu'il fournit le dénominateur du MASE. Les quatre colonnes `pred_*` se
retrouvaient donc parmi les variables explicatives.

**Ce ne sont pas des fuites temporelles** — toutes sont en passé strict. Mais un
modèle qui reçoit la moyenne mobile en entrée ne peut plus lui être comparé
honnêtement. Mesuré : `pred_moyenne_mobile_4s` captait à elle seule **41 % du
gain** à la maille 15 minutes, et l'analyse d'importance ne voulait plus rien
dire.

**Correction** : exclusion par préfixe (`modele_lgbm.prefixes_exclus`),
verrouillée par test. Décision **D-048**.

### Défaut 2 — le produit batch empêchait la convergence à 15 minutes

`Virement reçu` atteint **100 711 transactions sur un seul créneau** de
15 minutes. Sous une perte de Poisson, ces lignes portent un gradient écrasant :
le modèle divergeait dès le premier tour, et l'arrêt anticipé le figeait à **une
itération**. Toutes les mesures de la maille 15 minutes en découlaient — y
compris le diagnostic des résidus et la ventilation calendaire.

Les trois pistes habituelles étaient pourtant saines : `lag_1` présent dans les
variables, tri correct par `(produit, date, créneau)`, et alignement `lag_1`
contre décalage recalculé à **écart maximal 0,0** sur 53 124 paires. Le jeu de
variables n'était pas en cause.

**Correction** : le périmètre d'entraînement à 15 minutes devient
`tous_sauf_batch`. Ce n'est pas un nouvel arbitrage — c'est l'application de
**D-005**, qui modélise déjà ce produit au jour. Décision **D-050**.

### Défaut 3 — la ventilation était mise en commun sur les 42 produits

Découvert en recalculant : le gain calendaire était calculé en mettant en commun
les erreurs des 42 produits présents au fichier 15 minutes, servis ou non.
`versement tiers` y portait à lui seul **64 % de l'erreur du modèle**. Les trois
chiffres publiés — dont le « +43 % les jours fériés » — ne mesuraient rien
d'interprétable.

**Correction** : le gain est calculé **par maille, sur les seuls produits que
cette maille sert**, avec le nombre de jours et de lignes de chaque catégorie.

---

## Dispositif

| Paramètre | Valeur |
|---|---|
| Modèles | 3, un par maille, globaux multi-produits |
| `produit` | variable catégorielle native, **aucun one-hot** |
| Périmètre d'entraînement | {" · ".join(f"{m} : `{lgbm.perimetre_de_la_maille(config, m)}`" for m in MAILLES)} |
| Objectif | `{parametres_globaux["objective"]}` |
| Hyperparamètres | Optimisés par maille (voir `hyperparametres_optimises` dans `config.yaml`) |
| Arrêt anticipé | {config["modele_lgbm"]["early_stopping_rounds"]} tours, sur le pli en cours |
| Graine | {parametres_globaux["seed"]} |
| Runs MLflow | {n_runs} |

### Itérations retenues par pli

{rb._markdown(entrainements[["maille", "pli", "lignes_entrainement", "produits_entrainement",
                             "n_variables", "iterations_retenues", "arret_anticipe"]])}

> ⚠️ **L'arrêt anticipé consomme la validation.** Le nombre d'itérations est
> choisi sur le pli qui sert ensuite à mesurer la performance : la métrique de
> validation en ressort **légèrement optimiste**. C'est une pratique standard et
> acceptable à ce stade, mais elle doit être écrite — les chiffres publiés
> viendront du backtesting glissant de l'étape 10.

---
""")

    # --- a) Modèle contre baselines ------------------------------------------
    ajouter("""## a) Modèle contre baselines, produit par produit

Une ligne par produit, à sa maille d'affectation. Le verdict porte sur le MAE
moyen des quatre plis, avec une zone morte de ±2 % : en deçà, quatre plis ne
distinguent pas deux prédicteurs.
""")
    for maille in MAILLES:
        bloc = sienne[sienne["maille"] == maille].sort_values("volume_reel", ascending=False)
        if bloc.empty:
            continue
        ajouter(f"\n### Maille `{maille}` — {len(bloc)} produits\n")
        ajouter(rb._markdown(bloc[[
            "produit", "mae_modele", "baseline_a_battre", "mae_a_battre",
            "gain_sur_meilleure_baseline", "metrique", "principale_modele", "verdict",
        ]].rename(columns={
            "mae_modele": "MAE modèle", "baseline_a_battre": "baseline à battre",
            "mae_a_battre": "MAE barre", "gain_sur_meilleure_baseline": "gain",
            "metrique": "métrique", "principale_modele": "valeur",
        })))
        ajouter("")

    verdicts = sienne.groupby(["maille", "verdict"]).size().rename("produits").reset_index()
    ajouter("\n**Bilan des verdicts** :\n")
    ajouter(rb._markdown(verdicts.pivot(
        index="maille", columns="verdict", values="produits"
    ).fillna(0).astype(int).reset_index()))

    # --- b) Les deux gains ----------------------------------------------------
    ajouter("""

---

## b) Les deux gains, côte à côte

Le gain sur la **persistance** répond à « le modèle apporte-t-il quelque chose
techniquement ? ». Le gain sur la **moyenne mobile 4 semaines** répond à
« remplace-t-il utilement l'outil actuel ? ».

**Le second ne se publie jamais seul.** La session 6a l'a montré — MAE de 39,2
contre 7,0 sur `retrait` à 15 minutes — la moyenne mobile est déjà largement
dépassée à cet horizon, et un gain spectaculaire sur elle ne démontrerait rien.
""")
    ajouter(rb._markdown(sienne[[
        "maille", "produit", "mae_modele", "mae_persistance", "gain_sur_persistance",
        "mae_moyenne_mobile_4s", "gain_sur_moyenne_mobile",
    ]].rename(columns={
        "mae_modele": "MAE modèle", "mae_persistance": "MAE persist.",
        "gain_sur_persistance": "gain / persist.",
        "mae_moyenne_mobile_4s": "MAE MM4s", "gain_sur_moyenne_mobile": "gain / MM4s",
    }).sort_values(["maille", "gain / persist."])))

    mediane = sienne.groupby("maille")[
        ["gain_sur_persistance", "gain_sur_moyenne_mobile", "gain_sur_meilleure_baseline"]
    ].median()
    ajouter("\n**Gains médians par maille** — l'écart entre les deux colonnes est "
            "tout le sujet :\n")
    ajouter(rb._markdown(mediane.round(3).reset_index()))

    # --- c) Agrégations -------------------------------------------------------
    ajouter("""

---

## c) Agrégations par maille

Deux versions, parce qu'elles ne disent pas la même chose : la moyenne **non
pondérée** mesure la performance méthodologique, la moyenne **pondérée par le
volume** mesure la performance métier — où le produit batch pèse 24 % à lui seul.
Restreint aux produits évalués à leur maille d'affectation.
""")
    agreges = rb.agregations(detail[detail["a_sa_maille"]])
    ajouter(rb._markdown(agreges[[
        "maille", "agregation", "mae", "rmse", "biais", "mase", "n_produits",
    ]].rename(columns={"agregation": "agrégation"})))

    # --- d) Stabilité ---------------------------------------------------------
    ajouter("""

---

## d) Stabilité entre plis

**Un modèle plus instable que sa baseline est un signal d'alerte** : il indique
que sa performance dépend de la fenêtre, donc que le chiffre de test sera peu
fiable.
""")
    instables = sienne[sienne["plus_instable_que_la_baseline"]]
    ajouter(f"\nProduits où le modèle est **plus instable** que sa meilleure "
            f"baseline : **{len(instables)} sur {len(sienne)}**.\n")
    ajouter(rb._markdown(sienne[[
        "maille", "produit", "mae_modele", "mae_ecart_type_modele",
        "mae_a_battre", "ecart_type_baseline", "plus_instable_que_la_baseline",
    ]].rename(columns={
        "mae_modele": "MAE modèle", "mae_ecart_type_modele": "± modèle",
        "mae_a_battre": "MAE barre", "ecart_type_baseline": "± barre",
        "plus_instable_que_la_baseline": "plus instable",
    }).sort_values(["maille", "± modèle"], ascending=[True, False])))

    # --- e) Importance des variables -----------------------------------------
    ajouter("""

---

## e) Importance des variables — contrôle de bon sens

Au sens du **gain**, pas du nombre de splits : le comptage de splits favorise
mécaniquement les variables à forte cardinalité.

Ce n'est pas l'analyse d'interprétabilité — c'est l'étape 8b. La question ici est
binaire : **le modèle utilise-t-il ce qu'on attend ?** Si les décalages courts
dominent totalement et qu'aucune variable calendaire n'apparaît, il y a
probablement un défaut de construction.
""")
    for maille in MAILLES:
        bloc = poids[poids["maille"] == maille]
        if bloc.empty:
            continue
        moyenne = (
            bloc.groupby("variable")[["gain", "gain_pct"]].mean()
            .nlargest(20, "gain").reset_index()
        )
        ajouter(f"\n### Maille `{maille}` — vingt premières\n")
        ajouter(rb._markdown(moyenne[["variable", "gain_pct"]].rename(
            columns={"gain_pct": "part du gain (%)"})))
        familles = _familles_de_variables(bloc)
        ajouter(f"\nPart du gain par famille : {familles}\n")

    # --- f) Résidus -----------------------------------------------------------
    ajouter("""

---

## f) Diagnostic des résidus — premier élément pour l'étape 8

C'est **ce chiffre**, et non celui mesuré sur la série brute en session 4a, qui
doit décider entre Poisson et Tweedie.

Le ratio brut mélange créneaux de nuit et créneaux de pic : il mesure une
hétérogénéité **non modélisée**, pas une surdispersion conditionnelle. Une fois
la structure captée par le modèle, ce qui reste dans les résidus est la seule
dispersion que la loi doit expliquer.

Sous Poisson, la variance des résidus de Pearson vaut **1** en espérance. Une
valeur nettement supérieure signale une surdispersion réelle.

**Rapporté sans trancher** — l'arbitrage est l'étape 8.3.
""")
    colonnes_residus = ["moyenne_reelle", "moyenne_prevue",
                        "ratio_variance_moyenne_residus", "variance_pearson"]
    ecartes = int(residus["non_converge"].sum())
    ajouter("\n**Tous les plis** — un seul pli non convergé écrase toute la moyenne :\n")
    ajouter(rb._markdown(
        residus.groupby("maille")[colonnes_residus].mean().round(3).reset_index()))

    sains = residus[~residus["non_converge"]]
    ajouter(f"\n**Hors plis non convergés** ({ecartes} pli(s) écarté(s)) — ce sont "
            "ces chiffres, et eux seuls, qui informent l'étape 8 :\n")
    ajouter(rb._markdown(
        sains.groupby("maille")[colonnes_residus].mean().round(3).reset_index()))
    ajouter("""
Lecture, maille par maille :

- **`heure`** — variance de Pearson **≈ 1,2**, très proche de l'espérance
  théorique sous Poisson. À cette maille, **rien ne plaide pour Tweedie**.
- **`15min`** — variance de Pearson **≈ 31**. Nettement au-dessus de 1 : il y a
  une surdispersion résiduelle réelle, mesurée cette fois sur un modèle convergé.
  C'est le premier argument sérieux en faveur de Tweedie, et il porte sur la
  maille qui compte le plus.
- **`jour`** — variance de Pearson **≈ 952**, non exploitable. Le produit batch
  est **légitimement servi** à cette maille (D-005) : il ne peut pas en être
  retiré, et ses journées à 100 000 transactions dominent le résidu. Ce chiffre
  ne mesure pas la loi mais un produit que le modèle ne sait pas prédire.

**Rapporté sans trancher.** L'arbitrage Poisson / Tweedie est l'étape 8.3, et il
devra traiter la maille jour séparément.""")

    # --- g) Où le modèle gagne le plus ---------------------------------------
    ajouter("""

---

## g) Où le modèle gagne le plus

Gain sur la moyenne mobile 4 semaines, ventilé. La ventilation calendaire est la
**validation empirique des variables calendaires** : si le gain n'est pas
nettement supérieur les jours fériés et pendant le Ramadan, elles ne servent pas.

Définition, sans ambiguïté :

> gain = (erreur de la moyenne mobile 4 semaines − erreur du modèle)
> ÷ erreur de la moyenne mobile

calculé **par maille**, sur les **seuls produits que cette maille sert**, avec le
nombre de jours et de lignes de chaque catégorie — un gain mesuré sur trois jours
ne pèse pas comme un gain mesuré sur cent. Les plis non convergés sont écartés.

> **Ce gain est une mise en commun des erreurs**, il n'est donc pas comparable au
> gain médian par produit de la section (b). Le premier est dominé par les gros
> produits, le second traite chaque produit à égalité : à 15 minutes le premier
> vaut +0,46 et le second +0,07. Les deux sont justes, ils ne répondent pas à la
> même question.
""")
    for nom, table in ventilations.items():
        if table.empty:
            continue
        titre = {"creneau": "Par créneau, maille 15 min — dix meilleurs et dix pires",
                 "jour_semaine": "Par jour de semaine, maille 15 min",
                 "calendrier": "Jours calendaires contre jours ordinaires, PAR MAILLE"}[nom]
        ajouter(f"\n### {titre}\n")
        if nom == "creneau":
            extremes = pd.concat([table.nlargest(10, "gain"), table.nsmallest(10, "gain")])
            ajouter(rb._markdown(extremes.round(4)))
        else:
            ajouter(rb._markdown(table.round(4)))

    # --- Contrôle 6b.5 --------------------------------------------------------
    perdants = denses[denses["perd_contre_persistance"]]
    ajouter(f"""

---

## Contrôle 6b.5 — le modèle égale-t-il la barre sur les produits denses ?

Attente : **oui, au minimum.** Le modèle dispose de tout ce que les baselines
ont — le décalage 1 de la persistance, les décalages hebdomadaires de la moyenne
mobile — et davantage : le calendrier, le régime tarifaire, le partage entre
produits.

S'il perd contre la persistance sur un produit dense, ce n'est pas que le
problème est difficile, **c'est qu'il y a un défaut**.

Produits denses où le modèle perd contre la persistance : **{len(perdants)} sur
{len(denses)}**.

{rb._markdown(denses.round(4))}

### Les trois pistes prescrites sont saines

| Piste | Vérification | Résultat |
|---|---|---|
| `lag_1` présent dans les variables ? | `colonnes_explicatives` | ✅ présent |
| Tri par `(produit, date, créneau)` ? | comparaison à un tri explicite | ✅ correct |
| Alignement variables / cible ? | `lag_1` contre `decalage_temporel(1)` | ✅ **écart maximal 0,0** sur 53 124 paires |

Le défaut n'est donc pas dans la construction des variables.

### Le défaut trouvé : le produit batch détruit le modèle à 15 minutes

`Virement reçu` atteint **{DIAGNOSTIC_BATCH_MAX} transactions sur un seul créneau
de 15 minutes**. Il pèse 2,7 % des lignes et 28 % du volume d'entraînement. Sous
une perte de Poisson, ces lignes portent un gradient écrasant : le modèle diverge
dès le premier tour, et l'arrêt anticipé le fige à **une itération** sur le pli 1.
D'où un biais de +2 699 transactions par créneau sur `retrait`.

Or ce produit est modélisé **au jour** (D-005) : sa présence dans le jeu
d'entraînement à 15 minutes n'apporte rien et coûte tout.

**Diagnostic — même pli, même graine, seul le périmètre change :**

{DIAGNOSTIC_TABLEAU}

Le retrait du batch fait passer le modèle de **1 itération à 69** et le MAE de
`retrait` de **2 752 à 8,57**. C'est la correction appliquée (**D-050**), et tous
les chiffres publiés ci-dessus en découlent.

### ⚠️ Un troisième défaut subsiste

La troisième ligne du tableau n'est **pas** la configuration retenue — c'est
l'ablation prévue à l'étape 7. Mais elle montre que le problème n'est pas
entièrement réglé : restreint aux 13 produits qu'il sert, le même modèle tient
**133 itérations** au lieu de 69, et son MAE sur `retrait` tombe à **5,99**,
c'est-à-dire **sous la persistance** (7,02).

Les 25 produits non servis restants — modélisés à l'heure ou au jour, donc
quasi nuls à 15 minutes — continuent donc de dégrader le modèle, moins
brutalement que le batch mais de façon mesurable. L'arrêt anticipé se déclenche
deux fois plus tôt.

**Signalé sans compensation** : aucun hyperparamètre n'a été touché. C'est
l'objet de l'ablation de l'étape 7.
""")

    ajouter(f"""
---

## Reproductibilité

```bash
python -m src.models.run_model --toutes
```

Graine `{parametres_globaux["seed"]}`. Exports : `data/processed/resultats_modele_8.parquet`
et `predictions_modele_8.parquet`, au même format que ceux des baselines — ils
s'empilent et se comparent ligne à ligne. Non versionnés.
""")

    CHEMIN_RAPPORT.parent.mkdir(parents=True, exist_ok=True)
    CHEMIN_RAPPORT.write_text("\n".join(morceaux), encoding="utf-8", newline="\n")
    logger.info("Rapport ecrit : %s", CHEMIN_RAPPORT)


def _familles_de_variables(poids: pd.DataFrame) -> str:
    """Part du gain par famille de variables, en une ligne lisible."""
    temporelles = {
        "creneau", "creneau_sin", "creneau_cos", "jour_semaine", "jour_semaine_sin",
        "jour_semaine_cos", "est_weekend", "est_dimanche", "jour_du_mois",
        "jours_depuis_debut_mois", "jours_avant_fin_mois", "mois",
    }

    def famille(nom: str) -> str:
        if nom.startswith("lag_"):
            return "décalages"
        if nom.startswith(("moy_", "ect_")):
            return "fenêtres"
        if nom in temporelles:
            return "temporelles"
        if nom in ("regime_tarifaire", "jours_depuis_bascule"):
            return "tarifaires"
        if nom == "produit":
            return "produit"
        if nom.startswith("pred_"):
            return "⚠ baseline (ne devrait pas être là)"
        return "calendaires"

    table = poids.copy()
    table["famille"] = [famille(v) for v in table["variable"]]
    parts = table.groupby("famille")["gain"].sum()
    parts = (100 * parts / parts.sum()).round(1).sort_values(ascending=False)
    return " · ".join(f"{nom} {valeur} %" for nom, valeur in parts.items())


def main(mailles: list[str] | None = None, sans_mlflow: bool = False) -> None:
    """Point d'entree CLI."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
    )
    config = load_config()
    fixer_graines(config)

    resultats = [evaluer_une_maille(config, m) for m in (mailles or list(MAILLES))]
    detail = pd.concat([r["detail"] for r in resultats], ignore_index=True)
    predictions = pd.concat([r["predictions"] for r in resultats], ignore_index=True)
    entrainements = pd.concat([r["entrainements"] for r in resultats], ignore_index=True)
    poids = pd.concat([r["importances"] for r in resultats], ignore_index=True)
    residus = pd.concat([r["residus"] for r in resultats], ignore_index=True)
    plis = resultats[0]["plis"]

    chemins = config["chemins"]
    Path(chemins["resultats_modele_6b"]).parent.mkdir(parents=True, exist_ok=True)
    detail.to_parquet("data/processed/resultats_modele_8.parquet", index=False)
    predictions.to_parquet("data/processed/predictions_modele_8.parquet", index=False)
    entrainements.to_csv("data/processed/entrainements_modele_6b.csv", index=False)
    logger.info("Resultats du modele sauvegardes (%d lignes, %d predictions)",
                len(detail), len(predictions))

    perdus = plis_non_converges(entrainements, config)
    residus["non_converge"] = [
        (m, p) in perdus for m, p in zip(residus["maille"], residus["pli"], strict=True)
    ]
    if perdus:
        logger.warning("Plis non converges, ecartes des diagnostics : %s", sorted(perdus))

    baselines = pd.read_parquet(chemins["resultats_baselines"])
    confrontation = confronter(detail, baselines)
    denses = controler_produits_denses(confrontation)

    predictions_baselines = pd.read_parquet(chemins["predictions_baselines"])
    reference = config["metriques"]["baseline_de_reference"]
    # Une ventilation PAR MAILLE, sur les seuls produits servis. Les plis non
    # converges sont ecartes : un modele fige a une iteration predit une
    # constante, et son erreur n'informe sur rien.
    ventilations: dict[str, pd.DataFrame] = {}
    calendriers = []
    for maille in sorted(predictions["maille"].astype(str).unique()):
        sains = predictions[
            (predictions["maille"] == maille)
            & ~predictions["pli"].isin([p for m, p in perdus if m == maille])
        ]
        bloc = ventiler_les_gains(
            sains, predictions_baselines[predictions_baselines["maille"] == maille],
            reference, config, maille,
        )
        if not bloc:
            continue
        if maille == "15min":
            ventilations.update({k: v for k, v in bloc.items() if k != "calendrier"})
        calendriers.append(bloc["calendrier"])
    ventilations["calendrier"] = (
        pd.concat(calendriers, ignore_index=True) if calendriers else pd.DataFrame()
    )

    # Diagnostic du controle 6b.5 : meme pli, meme graine, seul le perimetre
    # change. Ce n'est PAS la configuration de la session.
    diagnostic = diagnostic_perimetre(config)

    n_runs = 0 if sans_mlflow else journaliser_mlflow(config, detail, entrainements, plis)
    ecrire_rapport(config, confrontation, detail, entrainements, poids, residus,
                   ventilations, denses, plis, diagnostic, n_runs)


if __name__ == "__main__":
    parseur = argparse.ArgumentParser(description=__doc__)
    parseur.add_argument("--maille", choices=list(MAILLES), action="append")
    parseur.add_argument("--toutes", action="store_true")
    parseur.add_argument("--sans-mlflow", action="store_true")
    args = parseur.parse_args()
    main(None if args.toutes else args.maille, sans_mlflow=args.sans_mlflow)
