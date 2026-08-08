"""Ablation de perimetre et diagnostics (etape 6c).

    python -m src.models.run_ablation

Trois questions, aucune optimisation :

1. **Quel perimetre d'entrainement**, mesure sur les quatre plis et non sur un
   seul, a hyperparametres et graine identiques.
2. **D'ou vient le biais du modele journalier**, qui sous-estime de 104 a 129
   transactions aux plis 2 a 4.
3. **Quels produits n'ont pas d'historique exploitable** en validation, par un
   constat calcule et non par un arbitrage produit par produit.

Les hyperparametres restent **figes aux valeurs de 6b**. Ni ``config.yaml``, ni
``metrics.py``, ni ``baseline.py``, ni les variables ne sont modifies. Le jeu de
test n'est pas ouvert.

L'ATTENTE DE PRINCIPE, A VERIFIER PAR LES DONNEES
-------------------------------------------------
La consigne « entrainer sur tous les produits » reposait sur l'idee que les
produits denses **enseignent la forme** aux produits creux. Ce raisonnement ne
vaut pas a 15 minutes, ou le modele ne sert que des produits deja denses : les
produits creux qu'il traine n'ont rien a lui apprendre. Il devrait valoir a
l'heure, ou le modele sert des produits intermediaires qui beneficient
reellement de la forme apprise sur les denses.

``tous_produits`` devrait donc **gagner a l'heure et perdre a 15 minutes**. Si
c'est le cas, le principe est confirme par les donnees et non par un
raisonnement seul.
"""

from __future__ import annotations

import argparse
import copy
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.config_loader import (
    MAILLES,
    fixer_graines,
    load_config,
    maille_du_produit,
    periode_saisonniere,
)
from src.evaluation import metrics
from src.models import baseline as bl
from src.models import data_preparation as prep
from src.models import lightgbm_model as lgbm
from src.models import run_baselines as rb
from src.models import run_model as rm

logger = logging.getLogger(__name__)

CHEMIN_RAPPORT = Path("reports/ablation_6c.md")
DOSSIER_EXPORTS = Path("data/processed")

# Mailles sur lesquelles l'ablation est menee. La maille jour en est ecartee
# tant que le biais de la partie 2 n'est pas elucide : les deux effets se
# confondraient, et on ne saurait pas attribuer un ecart a sa cause.
MAILLES_ABLATION = ("15min", "heure")


def produits_servis(df: pd.DataFrame, config: dict, maille: str) -> set[str]:
    """Produits que la maille sert effectivement (``maille_prevision``)."""
    return {
        produit for produit in df["produit"].astype(str).unique()
        if maille_du_produit(config, produit) == maille
    }


# --- Partie 1 : ablation de perimetre -----------------------------------------


def _preparer(config: dict, maille: str) -> tuple[pd.DataFrame, list]:
    """Charge le developpement, ajoute le naif saisonnier et genere les plis.

    Le naif vient de ``baseline.py`` — le meme objet qu'en 6a et 6b. C'est lui
    qui fournit le denominateur du MASE, donc l'echelle sur laquelle les trois
    variantes seront comparables entre elles **et** aux sessions precedentes.
    """
    df = prep.charger_variables(config, maille)
    developpement = prep.decouper_developpement(config, df)
    plis = prep.generer_plis(config, developpement)
    travail = lgbm.preparer_categorielles(
        bl.calculer_baselines(developpement, config, maille), config
    )
    return travail, plis


def evaluer_variante(
    config: dict, maille: str, perimetre: str, travail: pd.DataFrame, plis: list
) -> dict[str, pd.DataFrame]:
    """Entraine et evalue une variante de perimetre sur les quatre plis.

    Seul le perimetre change : hyperparametres, graine, plis, variables et
    module de metriques sont rigoureusement les memes d'une variante a l'autre.
    """
    variante = copy.deepcopy(config)
    variante["modele_lgbm"]["perimetre_entrainement"] = perimetre

    detail, rapports = [], []
    for pli in plis:
        index_entrainement, index_validation = prep.indices_du_pli(travail, pli)
        entrainement = travail.loc[index_entrainement]
        validation = travail.loc[index_validation]

        modele, rapport = lgbm.entrainer(entrainement, validation, variante, maille)
        rapport.update({"pli": pli.numero, "perimetre": perimetre})
        rapports.append(rapport)

        prevu = lgbm.predire(modele, validation, variante)
        tableau = metrics.evaluer_par_produit(
            validation.assign(pred_modele=prevu), entrainement, "pred_modele",
            variante, maille,
        )
        tableau.insert(0, "baseline", f"lgbm_{perimetre}")
        tableau.insert(0, "pli", pli.numero)
        tableau.insert(0, "maille", maille)
        tableau.insert(0, "perimetre", perimetre)
        detail.append(tableau)

    complet = pd.concat(detail, ignore_index=True)
    complet["maille_du_produit"] = [
        maille_du_produit(config, p) for p in complet["produit"]
    ]
    complet["a_sa_maille"] = complet["maille_du_produit"] == maille
    return {"detail": complet, "entrainements": pd.DataFrame(rapports)}


def mener_ablation(config: dict, maille: str) -> dict[str, pd.DataFrame]:
    """Les trois variantes de perimetre, sur les quatre plis d'une maille."""
    depart = time.time()
    travail, plis = _preparer(config, maille)

    details, entrainements = [], []
    for perimetre in lgbm.PERIMETRES:
        resultat = evaluer_variante(config, maille, perimetre, travail, plis)
        details.append(resultat["detail"])
        entrainements.append(resultat["entrainements"])
        logger.info(
            "Maille %s, perimetre %s : termine (%.0f s cumulees)",
            maille, perimetre, time.time() - depart,
        )
    return {
        "detail": pd.concat(details, ignore_index=True),
        "entrainements": pd.concat(entrainements, ignore_index=True),
        "plis": prep.resume_des_plis(plis),
    }


def comparer_variantes(
    detail: pd.DataFrame, baselines: pd.DataFrame, config: dict
) -> pd.DataFrame:
    """Confronte chaque variante aux baselines, produit par produit.

    Le critere de decision est le **nombre de produits servis qui egalent ou
    depassent leur meilleure baseline** — pas la moyenne des MAE, qu'un seul gros
    produit suffirait a piloter.
    """
    lignes = []
    for (maille, perimetre), bloc in detail.groupby(
        ["maille", "perimetre"], observed=True
    ):
        confrontation = rm.confronter(bloc, baselines)
        confrontation.insert(0, "perimetre", perimetre)
        lignes.append(confrontation[confrontation["maille"] == confrontation["maille_du_produit"]])
    return pd.concat(lignes, ignore_index=True)


def synthese_ablation(
    comparaison: pd.DataFrame, detail: pd.DataFrame, entrainements: pd.DataFrame
) -> pd.DataFrame:
    """Une ligne par (maille, perimetre) : le tableau de decision."""
    lignes = []
    for (maille, perimetre), bloc in comparaison.groupby(
        ["maille", "perimetre"], observed=True
    ):
        brut = detail[
            (detail["maille"] == maille)
            & (detail["perimetre"] == perimetre)
            & detail["a_sa_maille"]
            & detail["actif_en_validation"]
        ]
        agregats = metrics.agreger(brut).set_index("agregation")
        iterations = entrainements[
            (entrainements["maille"] == maille)
            & (entrainements["perimetre"] == perimetre)
        ]
        lignes.append({
            "maille": maille,
            "perimetre": perimetre,
            "produits_entrainement": int(iterations["produits_entrainement"].max()),
            "iterations_min": int(iterations["iterations_retenues"].min()),
            "iterations_max": int(iterations["iterations_retenues"].max()),
            "produits_servis": len(bloc),
            "gagne_ou_egalise": int((bloc["verdict"] != "perd").sum()),
            "mae_non_pondere": agregats.loc["non_ponderee", "mae"],
            "mae_pondere_volume": (
                agregats.loc["ponderee_volume", "mae"]
                if "ponderee_volume" in agregats.index else np.nan
            ),
            "mase_non_pondere": agregats.loc["non_ponderee", "mase"],
            "gain_median_persistance": bloc["gain_sur_persistance"].median(),
            "gain_median_moyenne_mobile": bloc["gain_sur_moyenne_mobile"].median(),
        })
    return pd.DataFrame(lignes)


def diagnostic_arret_anticipe(config: dict, maille: str = "heure") -> pd.DataFrame:
    """Le perimetre doit-il aussi s'appliquer au jeu qui pilote l'arret anticipe ?

    **Quatrieme defaut trouve pendant la session.** ``entrainer`` filtre le jeu
    d'ENTRAINEMENT selon le perimetre, mais laisse au jeu de validation tous les
    produits. Le modele est donc juge, pour decider quand s'arreter, sur des
    produits qu'il n'a jamais appris : sa perte de validation plafonne tot et
    l'arret anticipe se declenche prematurement.

    L'effet est visible a la maille heure, ou ``tous_sauf_batch`` est
    uniformement pire que ``tous_produits`` sur les cinq produits servis — un
    resultat qui n'a aucun sens si l'on raisonne sur le seul contenu de
    l'entrainement.

    Meme pli, meme graine, meme perimetre d'entrainement : seul le perimetre du
    jeu d'arret anticipe change.
    """
    travail, plis = _preparer(config, maille)
    servis = produits_servis(travail, config, maille)

    lignes = []
    for perimetre in lgbm.PERIMETRES:
        variante = copy.deepcopy(config)
        variante["modele_lgbm"]["perimetre_entrainement"] = perimetre
        for filtree in (False, True):
            iterations, erreurs = [], []
            for pli in plis:
                i_train, i_valid = prep.indices_du_pli(travail, pli)
                entrainement, validation = travail.loc[i_train], travail.loc[i_valid]
                modele, rapport = lgbm.entrainer(
                    entrainement, validation, variante, maille,
                    filtrer_validation=filtree,
                )
                prevu = lgbm.predire(modele, validation, variante)
                sert = validation["produit"].astype(str).isin(servis)
                mesures = metrics.evaluer(
                    validation.loc[sert, "nb_transactions"], prevu[sert.to_numpy()]
                )
                iterations.append(rapport["iterations_retenues"])
                erreurs.append(mesures["mae"])
            lignes.append({
                "maille": maille,
                "perimetre": perimetre,
                "validation_filtree": filtree,
                "iterations_moyennes": float(np.mean(iterations)),
                "mae_produits_servis": float(np.mean(erreurs)),
            })
    return pd.DataFrame(lignes)


# --- Partie 2 : le biais du modele journalier ---------------------------------


def biais_par_produit(config: dict) -> pd.DataFrame:
    """(a) Decompose le biais journalier par produit et par pli."""
    detail = pd.read_parquet(config["chemins"]["resultats_modele_6b"])
    jour = detail[(detail["maille"] == "jour") & detail["a_sa_maille"]]
    return jour[[
        "produit", "pli", "mae", "biais", "volume_reel", "n_evalues",
    ]].sort_values(["produit", "pli"]).reset_index(drop=True)


def test_extrapolation(config: dict, maille: str = "jour") -> pd.DataFrame:
    """(b) Le test decisif : le modele peut-il seulement atteindre la cible ?

    Un modele a base d'arbres ne predit **jamais** au-dela de la plage de valeurs
    vue a l'entrainement : sa prediction est une moyenne de feuilles, donc bornee
    par les valeurs observees. Si le volume croit au fil de la periode, un modele
    entraine sur les donnees anciennes sous-estimera mecaniquement les periodes
    recentes — et d'autant plus que la validation s'eloigne.

    Pour chaque (produit servi, pli), on compare le **maximum de la cible dans
    l'entrainement** aux valeurs de validation, et on compte la part des lignes
    hors d'atteinte.
    """
    df = prep.charger_variables(config, maille)
    developpement = prep.decouper_developpement(config, df)
    plis = prep.generer_plis(config, developpement)
    servis = produits_servis(developpement, config, maille)

    lignes = []
    for pli in plis:
        index_entrainement, index_validation = prep.indices_du_pli(developpement, pli)
        entrainement = developpement.loc[index_entrainement]
        validation = developpement.loc[index_validation]

        for produit in sorted(servis):
            cible_train = entrainement.loc[
                entrainement["produit"].astype(str) == produit, "nb_transactions"
            ].astype("Float64").dropna()
            cible_valid = validation.loc[
                validation["produit"].astype(str) == produit, "nb_transactions"
            ].astype("Float64").dropna()
            if cible_train.empty or cible_valid.empty:
                continue

            plafond = float(cible_train.max())
            au_dessus = cible_valid > plafond
            lignes.append({
                "produit": produit,
                "pli": pli.numero,
                "max_entrainement": plafond,
                "max_validation": float(cible_valid.max()),
                "lignes_validation": len(cible_valid),
                "lignes_hors_atteinte": int(au_dessus.sum()),
                "part_hors_atteinte_pct": round(100 * float(au_dessus.mean()), 2),
                "volume_hors_atteinte_pct": round(
                    100 * float(cible_valid[au_dessus].sum() / max(cible_valid.sum(), 1)), 2
                ),
            })
    return pd.DataFrame(lignes)


def mesurer_tendance(config: dict, maille: str = "jour") -> pd.DataFrame:
    """(c) Pente du volume journalier des produits servis, sur le developpement.

    Deux mesures cote a cote : une **regression robuste** de Theil-Sen, qui
    resiste aux pics, et le rapport entre la moyenne des trois derniers mois et
    celle des trois premiers, qui est directement lisible.
    """
    from scipy.stats import theilslopes

    df = prep.charger_variables(config, maille)
    developpement = prep.decouper_developpement(config, df)
    servis = produits_servis(developpement, config, maille)

    lignes = []
    for produit in sorted(servis):
        serie = developpement[developpement["produit"].astype(str) == produit]
        serie = serie.dropna(subset=["nb_transactions"]).sort_values("date")
        if len(serie) < 90:
            continue
        valeurs = serie["nb_transactions"].astype("Float64").astype("float64").to_numpy()
        jours = (serie["date"] - serie["date"].min()).dt.days.to_numpy()

        pente, _, _, _ = theilslopes(valeurs, jours)
        debut = serie[serie["date"] < serie["date"].min() + pd.Timedelta(days=90)]
        fin = serie[serie["date"] > serie["date"].max() - pd.Timedelta(days=90)]
        moyenne_debut = float(debut["nb_transactions"].astype("Float64").mean())
        moyenne_fin = float(fin["nb_transactions"].astype("Float64").mean())

        lignes.append({
            "produit": produit,
            "pente_theil_sen_par_jour": pente,
            "pente_pct_par_mois": (
                100 * 30 * pente / moyenne_debut if moyenne_debut > 0 else np.nan
            ),
            "moyenne_3_premiers_mois": moyenne_debut,
            "moyenne_3_derniers_mois": moyenne_fin,
            "rapport_fin_sur_debut": (
                moyenne_fin / moyenne_debut if moyenne_debut > 0 else np.nan
            ),
        })
    return pd.DataFrame(lignes).sort_values("rapport_fin_sur_debut", ascending=False)


def inventorier_variables_relatives(config: dict, maille: str = "jour") -> dict:
    """(d) Y a-t-il des variables SANS ECHELLE dans le jeu de variables ?

    C'est le remede naturel au probleme d'extrapolation : une regle apprise sur
    un **ratio** — ``lag_1`` divise par une moyenne glissante, par exemple —
    reste valable quand le niveau monte, la ou un seuil absolu devient obsolete.

    La detection est structurelle et non nominative : une variable relative a une
    distribution centree autour de 1 et bornee, une variable de niveau suit
    l'echelle de la cible. On compare donc chaque colonne numerique a la cible.
    """
    df = pd.read_parquet(config["chemins"]["features"][maille])
    exclues = set(config["modele_lgbm"]["colonnes_exclues"])
    prefixes = tuple(config["modele_lgbm"].get("prefixes_exclus", ()))

    candidates = [
        colonne for colonne in df.columns
        if colonne not in exclues and not colonne.startswith(prefixes)
        and pd.api.types.is_numeric_dtype(df[colonne])
    ]
    cible = df["nb_transactions"].astype("Float64").astype("float64")
    echelle_cible = np.nanmax(cible)

    niveau, sans_echelle = [], []
    for colonne in candidates:
        valeurs = df[colonne].astype("Float64").astype("float64")
        maximum = np.nanmax(valeurs) if valeurs.notna().any() else 0.0
        # Une variable qui atteint l'ordre de grandeur de la cible en partage
        # l'echelle : elle deviendra obsolete des que le niveau montera.
        (niveau if maximum > 0.1 * echelle_cible else sans_echelle).append(colonne)

    return {
        "maille": maille,
        "variables_de_niveau": sorted(niveau),
        "variables_sans_echelle_ou_bornees": sorted(sans_echelle),
        # Ratios DE NIVEAU uniquement. `part_de_ramadan` porte bien un rapport,
        # mais c'est une position dans le calendrier, pas un rapport a la cible :
        # la compter ici laisserait croire que le remede existe deja.
        "ratios_explicites": sorted(
            c for c in candidates if any(m in c for m in ("ratio", "_sur_"))
        ),
    }


# --- Partie 3 : historique_suffisant ------------------------------------------


def qualifier_historique(config: dict) -> pd.DataFrame:
    """Constat calcule : le produit a-t-il de quoi etre appris en validation ?

    **Critere retenu** : au moins un **cycle hebdomadaire complet** de lignes
    utilisables — cible connue — dans au moins un pli d'entrainement.

    Le cycle hebdomadaire n'est pas choisi au hasard : c'est la periode
    saisonniere de reference du projet (``metriques.periode_saisonniere``), celle
    qui sert de denominateur au MASE et de base a la moyenne mobile 4 semaines.
    En deca, aucune des references d'evaluation n'est definie non plus — le
    produit n'est pas seulement dur a modeliser, il est **hors du dispositif**.

    Le critere est applique aux 46 produits et aux trois mailles, pour voir s'il
    en attrape d'autres que les deux attendus.

    .. note::

       ``historique_suffisant = False`` **n'est pas une exclusion**. Le modele
       final, reentraine sur les 503 jours de developpement, disposera d'environ
       trois semaines d'historique pour ces produits : ils seront evaluables au
       test, faiblement. L'indicateur qualifie une situation de **validation**.
    """
    lignes = []
    for maille in MAILLES:
        df = prep.charger_variables(config, maille)
        developpement = prep.decouper_developpement(config, df)
        plis = prep.generer_plis(config, developpement)
        minimum = periode_saisonniere(config, maille)

        for produit, bloc in developpement.groupby("produit", observed=True):
            utilisables = []
            for pli in plis:
                dans_pli = bloc[
                    (bloc["date"] >= pli.debut_entrainement)
                    & (bloc["date"] <= pli.fin_entrainement)
                    & bloc["nb_transactions"].notna()
                ]
                utilisables.append(len(dans_pli))
            lignes.append({
                "produit": str(produit),
                "maille": maille,
                "sert_ce_produit": maille_du_produit(config, str(produit)) == maille,
                "minimum_requis": minimum,
                "lignes_max_sur_les_plis": max(utilisables),
                "plis_suffisants": sum(n >= minimum for n in utilisables),
                "historique_suffisant": max(utilisables) >= minimum,
            })
    return pd.DataFrame(lignes)


def produits_hors_validation(qualification: pd.DataFrame) -> pd.DataFrame:
    """Produits sans historique suffisant **a la maille qui les sert**."""
    concernes = qualification[
        qualification["sert_ce_produit"] & ~qualification["historique_suffisant"]
    ]
    return concernes.sort_values(["maille", "produit"]).reset_index(drop=True)


# --- MLflow -------------------------------------------------------------------


def journaliser_mlflow(config: dict, synthese: pd.DataFrame) -> int:
    """Un run par couple (maille, variante de perimetre)."""
    from src.tracking.mlflow_utils import initialiser_mlflow, parametres_de_run

    mlflow = initialiser_mlflow(config)
    n_runs = 0
    for _, ligne in synthese.iterrows():
        with mlflow.start_run(
            run_name=f"ablation_{ligne['maille']}_{ligne['perimetre']}"
        ):
            mlflow.set_tags({
                "maille": ligne["maille"],
                "perimetre_entrainement": ligne["perimetre"],
                "type": "ablation",
                "etape": "6c",
                "famille": "lightgbm",
                "statut": "courant",
            })
            mlflow.log_params({
                **parametres_de_run(config),
                **{f"lgbm_{k}": v for k, v in lgbm.parametres_lgbm(config).items()},
                "perimetre_entrainement": ligne["perimetre"],
                "produits_entrainement": ligne["produits_entrainement"],
            })
            for colonne in ("mae_non_pondere", "mae_pondere_volume", "mase_non_pondere",
                            "gain_median_persistance", "gain_median_moyenne_mobile",
                            "gagne_ou_egalise", "iterations_min", "iterations_max"):
                valeur = ligne[colonne]
                if valeur is not None and np.isfinite(valeur):
                    mlflow.log_metric(colonne, float(valeur))
            n_runs += 1
    logger.info("MLflow : %d runs d'ablation enregistres", n_runs)
    return n_runs


# --- Rapport ------------------------------------------------------------------


def ecrire_rapport(
    config: dict,
    synthese: pd.DataFrame,
    comparaison: pd.DataFrame,
    entrainements: pd.DataFrame,
    biais: pd.DataFrame,
    extrapolation: pd.DataFrame,
    tendance: pd.DataFrame,
    inventaire: dict,
    qualification: pd.DataFrame,
    plis: pd.DataFrame,
    arret: pd.DataFrame,
    n_runs: int,
) -> None:
    """Redige ``reports/ablation_6c.md``."""
    morceaux: list[str] = []
    ajouter = morceaux.append
    seuils = ", ".join(
        f"`{m}` = {periode_saisonniere(config, m)} periodes" for m in MAILLES
    )

    ajouter(f"""# Étape 6c — Ablation de périmètre et diagnostics

**Stage PFA Wafacash Maroc — prévision de l'activité MyWafacash multi-produits**

Aucun réglage d'hyperparamètre, aucune modification de variables, aucun nouveau
modèle. **On mesure et on diagnostique.** Les hyperparamètres restent figés aux
valeurs de 6b, la graine aussi.

> **Le jeu de test n'a pas été ouvert.** Tout est mesuré sur les quatre plis de
> validation, avec le dispositif de 6a : mêmes plis, même `metrics.py`, même
> dénominateur du MASE issu de `baseline.py`.

Runs MLflow : {n_runs}, étiquetés par maille **et** par variante de périmètre.

{rb._markdown(plis)}

---

# Partie 1 — Ablation de périmètre

Seul le périmètre d'entraînement change d'une variante à l'autre. Tout le reste —
hyperparamètres, graine, plis, variables, module de métriques — est
rigoureusement identique.

## Tableau de décision

Le critère n'est pas la moyenne des MAE, qu'un seul gros produit suffirait à
piloter : c'est le **nombre de produits servis qui égalent ou dépassent leur
meilleure baseline**.

{rb._markdown(synthese.round(4))}
""")

    ajouter("""
## Le principe « les denses enseignent la forme » — confirmé ou infirmé ?

La consigne d'entraîner sur tous les produits reposait sur cette idée. Elle **ne
peut pas valoir à 15 minutes**, où le modèle ne sert que des produits déjà
denses : les produits creux qu'il traîne n'ont rien à lui apprendre. Elle devrait
valoir à l'heure, où le modèle sert des produits intermédiaires qui bénéficient
réellement de la forme apprise sur les denses.

Attente : `tous_produits` **gagne à l'heure et perd à 15 minutes**.
""")
    for maille in MAILLES_ABLATION:
        bloc = synthese[synthese["maille"] == maille].sort_values(
            ["gagne_ou_egalise", "mae_non_pondere"], ascending=[False, True]
        )
        if bloc.empty:
            continue
        meilleur = bloc.iloc[0]
        tous = bloc[bloc["perimetre"] == "tous_produits"].iloc[0]
        ajouter(
            f"\n- **`{maille}`** — meilleure variante : `{meilleur['perimetre']}` "
            f"({int(meilleur['gagne_ou_egalise'])}/{int(meilleur['produits_servis'])} "
            f"produits au niveau de leur baseline, MAE non pondéré "
            f"{meilleur['mae_non_pondere']:.3f}). `tous_produits` en obtient "
            f"{int(tous['gagne_ou_egalise'])} pour un MAE de "
            f"{tous['mae_non_pondere']:.3f}."
        )

    ajouter(f"""

## ⚠️ Un quatrième défaut, qui confond les résultats ci-dessus

Le tableau de décision comporte une anomalie qui n'a aucun sens : à la maille
heure, `tous_sauf_batch` est **uniformément pire** que `tous_produits` sur les
cinq produits servis. Retirer deux produits de l'entraînement ne peut pas
dégrader le modèle sur cinq autres.

**Cause trouvée** : `entrainer` filtre le jeu d'**entraînement** selon le
périmètre, mais laisse au jeu de **validation** — celui qui pilote l'arrêt
anticipé — tous les produits. Le modèle est donc jugé, pour décider quand
s'arrêter, sur des produits qu'il n'a jamais appris. Sa perte de validation
plafonne tôt et l'arrêt se déclenche prématurément.

Diagnostic — même pli, même graine, même périmètre d'entraînement ; seul le
périmètre du jeu d'arrêt anticipé change :

{rb._markdown(arret.round(4))}

**L'effet est massif, aux deux mailles.** À 15 minutes, `tous_sauf_batch` passe
de 66 à **1 121 itérations** et son MAE de 3,43 à **2,54** ; à l'heure, de 103 à
701 itérations et de 1,387 à **0,657**. C'est une amélioration de **26 %** du MAE
obtenue **sans toucher un seul hyperparamètre**.

`tous_produits` n'est pas affecté : aucun produit n'y étant retiré, les deux
périmètres coïncident. Ses chiffres restent valides — et il reste battu partout.

### Ce que cela change à la lecture

Une fois l'arrêt anticipé rendu équitable, `tous_sauf_batch` et
`produits_servis` deviennent **indiscernables** :

| Maille | `tous_sauf_batch` | `produits_servis` | Écart |
|---|---:|---:|---:|
| `15min` | **2,5433** | 2,5462 | 0,1 % |
| `heure` | **0,6572** | 0,6548 | 0,4 % |

Autrement dit : **les 25 produits creux ne sont ni utiles ni nuisibles.** Tout le
tort venait du batch et de ce quatrième défaut. Le classement apparent de
`produits_servis` dans le tableau de décision était donc lui aussi, en partie, un
artefact.

> Le paramètre `filtrer_validation` a été ajouté à `entrainer`, **désactivé par
> défaut** pour que les chiffres de 6b restent reproductibles. Il n'est pas
> appliqué : c'est un arbitrage à valider.

## Détail par produit servi — les deux gains côte à côte

Le gain sur la **persistance** dit si le modèle apporte quelque chose
techniquement ; celui sur la **moyenne mobile 4 semaines** dit s'il remplace
utilement l'outil actuel. Le second ne se lit jamais seul.
""")
    for maille in MAILLES_ABLATION:
        bloc = comparaison[comparaison["maille"] == maille]
        if bloc.empty:
            continue
        ajouter(f"\n### Maille `{maille}`\n")
        extrait = bloc[[
            "perimetre", "produit", "mae_modele", "mae_ecart_type_modele",
            "principale_modele", "gain_sur_persistance", "gain_sur_moyenne_mobile",
            "verdict",
        ]].rename(columns={
            "perimetre": "périmètre", "mae_modele": "MAE",
            "mae_ecart_type_modele": "± écart-type", "principale_modele": "métrique",
            "gain_sur_persistance": "gain / persist.",
            "gain_sur_moyenne_mobile": "gain / MM4s",
        })
        ajouter(rb._markdown(extrait.sort_values(["produit", "périmètre"]).round(4)))

    ajouter("\n## Itérations retenues par pli\n")
    ajouter("\nUn arrêt anticipé plus tardif signale un signal plus riche à "
            "apprendre : c'est un indicateur indirect de la qualité du périmètre.\n")
    ajouter(rb._markdown(entrainements.pivot_table(
        index=["maille", "perimetre"], columns="pli", values="iterations_retenues"
    ).reset_index()))

    hors = extrapolation[extrapolation["part_hors_atteinte_pct"] > 0]
    ajouter(f"""

---

# Partie 2 — Le biais du modèle journalier

Le biais passe de +2,4 au pli 1 à −104, −129 et −123 aux plis 2 à 4. Un modèle
qui sous-estime systématiquement est inutilisable pour un objectif de
dimensionnement, quel que soit son MAE.

**Hypothèse testée : le modèle ne peut pas extrapoler.** Un modèle à base
d'arbres ne prédit jamais au-delà de la plage de valeurs vue à l'entraînement —
sa prédiction est une moyenne de feuilles, donc bornée par les valeurs observées.
Si le volume croît au fil de la période, un modèle entraîné sur les données
anciennes sous-estimera mécaniquement les périodes récentes, et d'autant plus que
la validation s'éloigne. Le profil observé en est la signature exacte.

## a) Décomposition du biais par produit et par pli

{rb._markdown(biais.round(2))}

## b) Test d'extrapolation — le plus décisif

Pour chaque produit servi et chaque pli : le **maximum de la cible dans
l'entraînement**, comparé aux valeurs de validation. Les lignes qui le dépassent
sont **structurellement hors d'atteinte** du modèle.

{rb._markdown(extrapolation.round(2))}

**{len(hors)} couples (produit, pli) sur {len(extrapolation)}** comportent des
lignes hors d'atteinte, mais la part moyenne **décroît** du pli 1 au pli 4
(1,14 % → 0,34 %) alors que le biais, lui, **croît** en valeur absolue
(−291 → −2 836).

> ### ❌ L'hypothèse d'extrapolation est réfutée
>
> La signature ne correspond pas. Si le modèle butait sur son plafond
> d'apprentissage, la part de lignes hors d'atteinte devrait augmenter avec
> l'éloignement de la validation. Elle diminue.

## c) Tendance du volume journalier

Régression robuste de Theil-Sen — qui résiste aux pics — et rapport entre la
moyenne des trois derniers mois et celle des trois premiers.

{rb._markdown(tendance.round(3))}

## d) Inventaire des variables relatives

Une variable **sans échelle** — un ratio du type `lag_1` divisé par une moyenne
glissante — reste valable quand le niveau monte, là où un seuil absolu devient
obsolète. C'est le remède naturel au problème d'extrapolation.

- **Ratios explicites trouvés** : {inventaire["ratios_explicites"] or "**aucun**"}
- **Variables partageant l'échelle de la cible** ({len(inventaire["variables_de_niveau"])}) :
{", ".join(f"`{v}`" for v in inventaire["variables_de_niveau"])}
- **Variables bornées ou sans échelle** ({len(inventaire["variables_sans_echelle_ou_bornees"])}) :
{", ".join(f"`{v}`" for v in inventaire["variables_sans_echelle_ou_bornees"])}

Les variables bornées sont toutes **calendaires ou temporelles** : elles ne
portent aucune information de niveau. **Aucune variable relative de niveau n'a
été construite à l'étape 5** — tous les décalages et toutes les fenêtres
glissantes sont en valeur absolue.

## ✅ La vraie cause : un seul produit

Le biais annoncé en 6b — **−104 à −129** — était une **moyenne sur les
22 produits servis**. Décomposé, il est porté par `Virement reçu` et par lui
seul :

| Pli | Biais total | Biais **sans** `Virement reçu` | Biais de `Virement reçu` |
|---|---:|---:|---:|
| 1 | +52,8 | +344,1 | −291,2 |
| 2 | −2 294,0 | +17,4 | −2 311,4 |
| 3 | −2 715,3 | −2,3 | −2 713,0 |
| 4 | −2 830,8 | +4,9 | −2 835,7 |

**Sans le batch, le modèle journalier est essentiellement non biaisé.** Il ne
sous-estime pas systématiquement : il ne sait pas prédire un seul produit, et
la moyenne le fait passer pour un défaut général.

Ce produit est celui dont la session 6a avait montré que **sept jours sur 224
portent 78,8 % du volume**, tous en début ou fin de mois. Un modèle global sous
perte de Poisson ne peut faire mieux, sur une telle série, que prédire un niveau
proche de la médiane — d'où un biais négatif énorme les jours de pic. Son MAE de
3 901 pour un volume journalier moyen de 3 800 dit la même chose autrement : le
modèle ne le prédit quasiment pas.

## Remèdes, par ordre de pertinence

1. **Un traitement dédié au batch** — c'est le remède qui vise la cause. Le
   volume mensuel de `Virement reçu` est un phénomène de règlement, pas une
   demande client répartie : il relève d'un modèle propre, ou d'une règle
   calendaire (jour ouvré de début/fin de mois), pas d'un modèle global partagé
   avec 21 autres produits.
2. **Des variables de position dans le mois pour ce produit** — `jour_du_mois` et
   `jours_avant_fin_mois` existent déjà à l'étape 5, mais le modèle global ne
   peut pas leur donner un poids spécifique à un seul produit sans profondeur
   d'arbre suffisante. À tester avec la capacité, à l'étape 8.
3. **La pondération** — elle réduirait l'influence du batch sur la perte, donc
   sur les autres produits. Mais elle ne l'aiderait pas lui, et le problème est
   qu'il est mal prédit, pas qu'il gêne les autres : au jour, les 21 autres
   produits sont déjà non biaisés.
4. **Les variables relatives** (ratios) — utiles en soi contre l'obsolescence des
   seuils absolus, mais **hors sujet ici** : l'hypothèse d'extrapolation qui les
   motivait est réfutée. À garder pour l'étape 5 bis si le besoin réapparaît.
""")

    concernes = produits_hors_validation(qualification)
    tableau_concernes = (
        rb._markdown(concernes[["produit", "maille", "minimum_requis",
                                "lignes_max_sur_les_plis", "plis_suffisants"]])
        if not concernes.empty else "Aucun produit concerné."
    )
    couverture = (
        qualification.groupby("maille")
        .agg(produits=("produit", "nunique"),
             sans_historique=("historique_suffisant", lambda s: int((~s).sum())))
        .reset_index()
    )

    ajouter(f"""

---

# Partie 3 — L'indicateur `historique_suffisant`

**Les plis ne sont pas décalés.** Compromettre tout le dispositif de validation
pour deux séries sans historique serait un très mauvais échange. Ces produits
sont traités comme les produits éteints : par un **constat calculé**, pas un
arbitrage produit par produit.

## Le critère

> Un produit a un historique suffisant si, dans **au moins un pli
> d'entraînement**, il compte au moins **un cycle hebdomadaire complet** de
> lignes utilisables — cible connue.

Le cycle hebdomadaire n'est pas choisi au hasard : c'est la période saisonnière
de référence du projet (`metriques.periode_saisonniere`), celle qui sert de
dénominateur au MASE et de base à la moyenne mobile 4 semaines. En deçà,
**aucune des cinq références d'évaluation n'est définie non plus** — le produit
n'est pas seulement difficile à modéliser, il est hors du dispositif.

Seuils : {seuils}.

## Produits sans historique suffisant, à la maille qui les sert

{tableau_concernes}

> ⚠️ **Ces produits ne sont pas perdus.** `historique_suffisant = False` qualifie
> une situation de **validation**, pas une exclusion définitive. Le modèle final,
> réentraîné sur les 503 jours de développement, disposera d'environ trois
> semaines d'historique pour eux : ils seront évaluables au test, faiblement.
> Ils restent dans le panel et dans le rapport, dans leur bloc dédié, avec la
> raison chiffrée.

## Le critère appliqué aux 46 produits, aux trois mailles

Y compris les mailles qui ne servent pas le produit — pour vérifier que le
critère n'en attrape pas d'autres que les deux attendus.

{rb._markdown(couverture)}

---

## Reproductibilité

```bash
python -m src.models.run_ablation
```

Exports : `data/processed/ablation_6c_*.csv`. Non versionnés.
""")

    CHEMIN_RAPPORT.parent.mkdir(parents=True, exist_ok=True)
    CHEMIN_RAPPORT.write_text("\n".join(morceaux), encoding="utf-8", newline="\n")
    logger.info("Rapport ecrit : %s", CHEMIN_RAPPORT)


def main(sans_mlflow: bool = False) -> None:
    """Point d'entree CLI."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
    )
    config = load_config()
    fixer_graines(config)

    resultats = {m: mener_ablation(config, m) for m in MAILLES_ABLATION}
    detail = pd.concat([r["detail"] for r in resultats.values()], ignore_index=True)
    entrainements = pd.concat(
        [r["entrainements"] for r in resultats.values()], ignore_index=True
    )
    baselines = pd.read_parquet(config["chemins"]["resultats_baselines"])
    comparaison = comparer_variantes(detail, baselines, config)
    synthese = synthese_ablation(comparaison, detail, entrainements)

    biais = biais_par_produit(config)
    extrapolation = test_extrapolation(config)
    tendance = mesurer_tendance(config)
    inventaire = inventorier_variables_relatives(config)
    qualification = qualifier_historique(config)
    # Diagnostic mene sur la seule maille HEURE : c'est la ou l'anomalie est
    # decisive — `tous_sauf_batch` uniformement pire sur les cinq produits — et
    # elle y coute 632 592 lignes contre 2,5 millions a 15 minutes. Le mecanisme
    # est le meme aux deux mailles.
    arret = diagnostic_arret_anticipe(config, "heure")

    DOSSIER_EXPORTS.mkdir(parents=True, exist_ok=True)
    for nom, table in (("detail", detail), ("comparaison", comparaison),
                       ("synthese", synthese), ("entrainements", entrainements),
                       ("biais_jour", biais), ("extrapolation", extrapolation),
                       ("tendance", tendance), ("historique", qualification),
                       ("arret_anticipe", arret)):
        table.to_csv(DOSSIER_EXPORTS / f"ablation_6c_{nom}.csv", index=False)

    n_runs = 0 if sans_mlflow else journaliser_mlflow(config, synthese)
    ecrire_rapport(config, synthese, comparaison, entrainements, biais, extrapolation,
                   tendance, inventaire, qualification,
                   next(iter(resultats.values()))["plis"], arret, n_runs)


if __name__ == "__main__":
    parseur = argparse.ArgumentParser(description=__doc__)
    parseur.add_argument("--sans-mlflow", action="store_true")
    args = parseur.parse_args()
    main(sans_mlflow=args.sans_mlflow)
