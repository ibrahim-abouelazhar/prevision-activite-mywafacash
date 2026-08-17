"""Poisson contre Tweedie, balayage complet de p sur les 11 fenetres (etape 12).

    python -m src.models.run_objective_comparison

LA QUESTION
-----------
L'objectif Poisson est-il adapte a la maille 15 minutes, ou Tweedie apporte-t-il
une amelioration ROBUSTE ? Le diagnostic de surdispersion (variance de Pearson
~31 a 15 min contre ~1 a l'heure) motive la question, mais ne la tranche pas :
une surdispersion residuelle est une propriete des residus, pas une preuve qu'un
autre objectif predira mieux. Le verdict vient du backtesting hors echantillon.

CE QUE CE MODULE AJOUTE AUX DEUX EXPERIENCES EXISTANTES
-------------------------------------------------------
* **Etape 8.5** (``run_objectifs.py``) a balaye p = 1.1 / 1.3 / 1.5 / 1.7 mais sur
  **4 plis seulement**. Son propre verdict etait non concluant : signal/bruit de
  0,57 et un gain porte presque entierement par le pli 3.
* **Etape 10** (``run_backtest_objectifs.py``) a corrige la faiblesse du
  protocole — 11 fenetres disjointes — mais **uniquement pour p = 1.3**. Les
  autres puissances n'ont jamais ete vues sous le protocole robuste.

Ce module comble exactement ce trou : **le balayage complet de p sous le
protocole a 11 fenetres**. C'est la seule facon de distinguer un optimum reel
d'un accident — si p = 1.3 gagne seul pendant que 1.1, 1.5, 1.7 et 1.9 perdent,
le signal est fragile quelle que soit la taille du gain.

p = 1.9 est ajoute a la grille de 8.5 : il approche le regime Gamma (Var = mu^2),
**sans masse en zero**. On l'attend mauvais sur des comptages majoritairement
nuls, et c'est precisement l'interet — une grille qui ne contient que des valeurs
plausibles ne peut pas montrer ou la loi cesse de convenir.

CE QUI CHANGE, ET RIEN D'AUTRE
------------------------------
Ce module **importe** la geometrie des fenetres, les garde-fous de fuite, la
boucle d'evaluation et les agregats de l'etape 10 plutot que de les reecrire.
Reimplementer aurait introduit un second dispositif a maintenir, et toute
divergence involontaire se serait fait passer pour un effet de la loi. Seul
l'ensemble des variantes change.

Memes donnees, memes variables (cycliques comprises), memes fenetres, memes
hyperparametres figes, meme graine 42, meme ``metrics.py``, meme arret ``l1``
(D-064). Seuls changent ``objective`` et ``tweedie_variance_power``.

**Le jeu de test n'est pas ouvert.** Les garde-fous ``_verifier_hors_test`` de
l'etape 10 sont conserves et s'appliquent a chaque fenetre et chaque variante.

**Aucune decision n'est appliquee.** ``config.yaml`` n'est pas modifie.
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.config_loader import fixer_graines, load_config, maille_du_produit
from src.models import baseline as bl
from src.models import data_preparation as prep
from src.models import lightgbm_model as lgbm
from src.models import run_baselines as rb

# La reutilisation est deliberee : voir le docstring du module.
from src.models.run_backtest_objectifs import (
    JOURS_TRAIN_MINIMUM,
    JOURS_VALIDATION,
    MAILLE,
    METRIQUES,
    PAS_JOURS,
    REFERENCE,
    ZONE_MORTE_PCT,
    Fenetre,
    _actifs,
    _test_de_signe,
    _verifier_hors_test,
    config_objectif,
    evaluer_objectif,
    fenetres_se_chevauchent,
    generer_fenetres,
    indices_de_la_fenetre,
    metriques_globales,
    par_fenetre,
    par_produit,
)

logger = logging.getLogger(__name__)

CHEMIN_RAPPORT = Path("reports/comparaison_objectifs_poisson_tweedie.md")
CHEMIN_DETAIL = Path("data/processed/objectif_cmp_detail.csv")
CHEMIN_SYNTHESE = Path("data/processed/objectif_cmp_synthese.csv")
CHEMIN_PAR_FENETRE = Path("data/processed/objectif_cmp_par_fenetre.csv")
CHEMIN_PAR_PRODUIT = Path("data/processed/objectif_cmp_par_produit.csv")
CHEMIN_STABILITE = Path("data/processed/objectif_cmp_stabilite.csv")
CHEMIN_ZEROS = Path("data/processed/objectif_cmp_zeros.csv")
CHEMIN_ACTIVITE = Path("data/processed/objectif_cmp_activite.csv")
CHEMIN_LIGNES = Path("data/processed/objectif_cmp_lignes.parquet")
CHEMIN_DISPERSION = Path("data/processed/objectif_cmp_dispersion.csv")

# La grille de p, FIGEE AVANT de regarder le moindre resultat. C'est ce qui
# distingue un balayage d'une peche au meilleur score : les cinq valeurs seront
# toutes publiees, y compris celles qui perdent.
PUISSANCES_TWEEDIE = (1.1, 1.3, 1.5, 1.7, 1.9)

# Seuils des niveaux d'activite, en transactions par creneau. DEFINIS AVANT
# l'examen des resultats (regle du protocole) et sur la CIBLE OBSERVEE, jamais
# sur l'erreur ni sur la prediction — des categories construites a partir de ce
# qu'on mesure fabriqueraient le resultat qu'on cherche.
SEUILS_ACTIVITE = (1.0, 5.0)
LIBELLES_ACTIVITE = ("faible (y<1)", "moyenne (1<=y<5)", "forte (y>=5)")


def variantes_objectif() -> dict[str, dict]:
    """Poisson, puis Tweedie aux cinq puissances de la grille figee."""
    variantes: dict[str, dict] = {REFERENCE: {"objective": "poisson"}}
    for p in PUISSANCES_TWEEDIE:
        variantes[f"tweedie_{p}"] = {
            "objective": "tweedie",
            "tweedie_variance_power": float(p),
        }
    return variantes


def verifier_isolation(config: dict) -> pd.DataFrame:
    """Constate que les six variantes ne different que par l'objectif.

    Le controle porte sur les dictionnaires **reellement transmis a LightGBM** :
    l'intention declaree ne prouve rien, seul compte ce que le modele recoit.
    Une divergence sur un autre parametre interrompt l'execution — un ecart de
    performance ne serait alors plus attribuable a la loi.
    """
    variantes = variantes_objectif()
    parametres = {
        nom: lgbm.parametres_lgbm(config_objectif(config, p), MAILLE)
        for nom, p in variantes.items()
    }

    autorisees = {"objective", "tweedie_variance_power"}
    toutes = set().union(*(set(p) for p in parametres.values()))

    lignes = []
    for cle in sorted(toutes):
        valeurs = {nom: p.get(cle, "<absent>") for nom, p in parametres.items()}
        identique = len(set(map(repr, valeurs.values()))) == 1
        lignes.append({
            "parametre": cle,
            **{nom: valeurs[nom] for nom in parametres},
            "identique": identique,
            "divergence_autorisee": cle in autorisees,
        })

    table = pd.DataFrame(lignes)
    illicites = table[~table["identique"] & ~table["divergence_autorisee"]]
    if not illicites.empty:
        raise ValueError(
            "Les variantes different sur des parametres autres que l'objectif : "
            f"{illicites['parametre'].tolist()}. La comparaison ne serait plus "
            "attribuable a la fonction objectif."
        )
    return table


# --- Comparaison ---------------------------------------------------------------


def comparer(resultats: dict[str, dict]) -> pd.DataFrame:
    """Chaque objectif face a Poisson, sur toutes les metriques.

    Le **biais est traite comme un critere de decision a part entiere**, pas
    comme une note de bas de page : l'etape 10 avait mesure -1,53 % de MAE pour
    +80 % de biais relatif. Une loi qui gagne au MAE en decalant
    systematiquement ses previsions n'est pas une meilleure loi pour un service
    qui dimensionne des effectifs.
    """
    base = resultats[REFERENCE]
    metriques_base = metriques_globales(base["detail"])
    fenetres_base = par_fenetre(base["detail"])

    lignes = []
    for nom, res in resultats.items():
        mesures = metriques_globales(res["detail"])
        ligne = {
            "objectif": nom,
            **{m: round(v, 4) for m, v in mesures.items()},
            "iterations_moyennes": round(
                float(res["entrainements"]["iterations_retenues"].mean()), 1,
            ),
            "duree_s": res["duree_s"],
        }

        if nom == REFERENCE:
            ligne.update({
                "delta_mae": 0.0, "delta_mae_pct": 0.0,
                "delta_biais_pct": 0.0, "biais_absolu": abs(mesures["biais"]),
                "ecart_type_apparie": np.nan, "signal_sur_bruit": np.nan,
                "concluant": False, "n_fenetres_gagnees": 0,
                "n_fenetres_perdues": 0, "p_test_de_signe": np.nan,
            })
        else:
            fen_variante = par_fenetre(res["detail"])
            # Negatif = Tweedie fait MIEUX que Poisson.
            differences = (fen_variante - fenetres_base).dropna()
            ecart_moyen = float(differences.mean()) if len(differences) else np.nan
            ecart_type = float(differences.std()) if len(differences) > 1 else np.nan
            signal = (
                abs(ecart_moyen) / ecart_type
                if np.isfinite(ecart_type) and ecart_type > 0 else np.nan
            )

            ligne.update({
                "delta_mae": round(mesures["mae"] - metriques_base["mae"], 4),
                "delta_mae_pct": round(
                    100 * (mesures["mae"] - metriques_base["mae"])
                    / metriques_base["mae"], 2,
                ) if metriques_base["mae"] else np.nan,
                # En VALEUR ABSOLUE : un biais qui passe de -0,10 a -0,19
                # s'aggrave, meme si le nombre signe diminue.
                "delta_biais_pct": round(
                    100 * (abs(mesures["biais"]) - abs(metriques_base["biais"]))
                    / abs(metriques_base["biais"]), 2,
                ) if metriques_base["biais"] else np.nan,
                "biais_absolu": round(abs(mesures["biais"]), 4),
                "ecart_type_apparie": round(ecart_type, 4)
                if np.isfinite(ecart_type) else np.nan,
                "signal_sur_bruit": round(signal, 2) if np.isfinite(signal) else np.nan,
                "concluant": bool(np.isfinite(signal) and signal >= 1.0),
                "n_fenetres_gagnees": int((differences < 0).sum()),
                "n_fenetres_perdues": int((differences > 0).sum()),
                "p_test_de_signe": _test_de_signe(differences),
            })
        lignes.append(ligne)

    return pd.DataFrame(lignes)


def tableau_par_fenetre(resultats: dict[str, dict]) -> pd.DataFrame:
    """MAE, MASE, RMSE et biais de chaque objectif, fenetre par fenetre."""
    lignes = []
    for nom, res in resultats.items():
        actifs = _actifs(res["detail"])
        groupe = actifs.groupby("fenetre", observed=True)
        for fenetre, sous in groupe:
            lignes.append({
                "fenetre": int(fenetre),
                "objectif": nom,
                **{m: round(float(sous[m].mean()), 4)
                   for m in METRIQUES if m in sous.columns},
            })
    return pd.DataFrame(lignes).sort_values(["fenetre", "objectif"])


def statistiques_par_fenetre(resultats: dict[str, dict]) -> pd.DataFrame:
    """Moyenne, mediane, ecart-type, min et max du MAE inter-fenetres.

    Le gain doit etre lu **contre cette dispersion** : un ecart de 1 % entre deux
    objectifs ne signifie rien si le MAE varie de 40 % d'une fenetre a l'autre.
    """
    lignes = []
    for nom, res in resultats.items():
        for metrique in ("mae", "mase", "rmse", "biais"):
            serie = par_fenetre(res["detail"], metrique)
            lignes.append({
                "objectif": nom,
                "metrique": metrique,
                "moyenne": round(float(serie.mean()), 4),
                "mediane": round(float(serie.median()), 4),
                "ecart_type": round(float(serie.std()), 4),
                "minimum": round(float(serie.min()), 4),
                "maximum": round(float(serie.max()), 4),
            })
    return pd.DataFrame(lignes)


def stabilite_selon_p(synthese: pd.DataFrame) -> pd.DataFrame:
    """Lecture de la coherence du balayage — le coeur du verdict.

    Un gain qui n'apparait que pour une seule valeur de p est un accident
    d'echantillonnage ; un gain qui varie regulierement avec p est la signature
    d'un effet reel de la loi. Cette table est ce qui permet de trancher.
    """
    table = synthese[synthese["objectif"] != REFERENCE].copy()
    table["p"] = [float(nom.split("_")[1]) for nom in table["objectif"]]
    return table.sort_values("p")[[
        "p", "objectif", "mae", "delta_mae_pct", "biais", "delta_biais_pct",
        "signal_sur_bruit", "n_fenetres_gagnees", "n_fenetres_perdues",
    ]].reset_index(drop=True)


def bilan_par_produit(resultats: dict[str, dict]) -> pd.DataFrame:
    """MAE, MASE et biais par produit et par objectif, avec l'ecart a Poisson.

    Un objectif peut ameliorer la moyenne en degradant la majorite des produits.
    La regle de decision du projet impose de le voir (D-026).
    """
    base_mae = par_produit(resultats[REFERENCE]["detail"], "mae")
    base_mase = par_produit(resultats[REFERENCE]["detail"], "mase")
    base_biais = par_produit(resultats[REFERENCE]["detail"], "biais")

    lignes = []
    for nom, res in resultats.items():
        mae = par_produit(res["detail"], "mae")
        mase = par_produit(res["detail"], "mase")
        biais = par_produit(res["detail"], "biais")
        for produit in base_mae.index:
            if produit not in mae.index:
                continue
            ecart = float(mae[produit] - base_mae[produit])
            delta_pct = (
                100 * ecart / base_mae[produit] if base_mae[produit] else np.nan
            )
            lignes.append({
                "objectif": nom,
                "produit": produit,
                "mae": round(float(mae[produit]), 4),
                "mae_poisson": round(float(base_mae[produit]), 4),
                "delta_mae": round(ecart, 4),
                "delta_pct": round(delta_pct, 2),
                "mase": round(float(mase[produit]), 4),
                "mase_poisson": round(float(base_mase[produit]), 4),
                "biais": round(float(biais[produit]), 4),
                "biais_poisson": round(float(base_biais[produit]), 4),
                "verdict": (
                    "ameliore" if delta_pct < -ZONE_MORTE_PCT
                    else "degrade" if delta_pct > ZONE_MORTE_PCT
                    else "egalise"
                ) if nom != REFERENCE else "reference",
            })
    return pd.DataFrame(lignes)


def compter_gagnants(par_produit_tab: pd.DataFrame) -> pd.DataFrame:
    """Produits ameliores / degrades / egalises par objectif."""
    table = par_produit_tab[par_produit_tab["objectif"] != REFERENCE]
    bilan = (
        table.groupby(["objectif", "verdict"], observed=True)
        .size().rename("produits").reset_index()
        .pivot(index="objectif", columns="verdict", values="produits")
        .fillna(0).astype(int).reset_index()
    )
    bilan.columns.name = None
    for colonne in ("ameliore", "egalise", "degrade"):
        if colonne not in bilan.columns:
            bilan[colonne] = 0
    return bilan[["objectif", "ameliore", "egalise", "degrade"]]


# --- Analyses descriptives : zeros et niveaux d'activite ------------------------
#
# Ces deux analyses demandent les predictions LIGNE A LIGNE, alors que le detail
# de l'etape 10 est agrege par produit et par fenetre. Elles sont donc calculees
# a part, en reentrainant sur les memes fenetres et les memes variantes.


def analyser_lignes(
    config: dict,
    travail: pd.DataFrame,
    fenetres: list[Fenetre],
    variantes: dict[str, dict],
) -> pd.DataFrame:
    """Predictions ligne a ligne, pour les analyses zeros / activite.

    Ces analyses restent **descriptives** : elles eclairent OU un objectif gagne,
    elles ne participent pas au verdict, qui reste fonde sur MAE / MASE / RMSE /
    biais du protocole principal.
    """
    morceaux: list[pd.DataFrame] = []
    for nom, parametres in variantes.items():
        variante = config_objectif(config, parametres)
        for fenetre in fenetres:
            index_train, index_valid = indices_de_la_fenetre(travail, fenetre)
            entrainement = travail.loc[index_train]
            validation = travail.loc[index_valid]
            _verifier_hors_test(
                config, validation, f"lignes fenetre {fenetre.numero}",
            )

            modele, _ = lgbm.entrainer(
                entrainement, validation, variante, MAILLE, filtrer_validation=True,
            )
            prevu = lgbm.predire(modele, validation, variante)

            servis = validation["produit"].astype(str).map(
                lambda p: maille_du_produit(config, p) == MAILLE
            ).to_numpy()

            morceaux.append(pd.DataFrame({
                "objectif": nom,
                "fenetre": fenetre.numero,
                "produit": validation.loc[servis, "produit"].astype(str).to_numpy(),
                "reel": validation.loc[servis, "nb_transactions"].to_numpy(),
                "prevu": prevu[servis],
            }))
        logger.info("Predictions ligne a ligne terminees : %s", nom)
    return pd.concat(morceaux, ignore_index=True)


def analyse_zeros(lignes: pd.DataFrame) -> pd.DataFrame:
    """Performance separee sur y = 0 et y > 0.

    Tweedie est envisage pour un probleme a forte masse en zero : il faut savoir
    si un eventuel gain vient de mieux predire les creneaux vides, ou de mieux
    predire l'activite reelle. Les deux n'ont pas la meme valeur pour le service.
    """
    table = lignes.copy()
    table["groupe"] = np.where(table["reel"] == 0, "y = 0", "y > 0")
    table["erreur"] = table["prevu"] - table["reel"]

    return (
        table.groupby(["objectif", "groupe"], observed=True)
        .apply(lambda g: pd.Series({
            "n_lignes": len(g),
            "mae": round(float(g["erreur"].abs().mean()), 4),
            "rmse": round(float(np.sqrt((g["erreur"] ** 2).mean())), 4),
            "biais": round(float(g["erreur"].mean()), 4),
            "moyenne_reelle": round(float(g["reel"].mean()), 4),
            "moyenne_prevue": round(float(g["prevu"].mean()), 4),
        }), include_groups=False)
        .reset_index()
    )


def analyse_activite(lignes: pd.DataFrame) -> pd.DataFrame:
    """Performance par niveau d'activite observe.

    Les seuils sont ceux de ``SEUILS_ACTIVITE``, figes avant l'examen des
    resultats et definis sur la cible observee — jamais sur l'erreur ni sur la
    prevision, ce qui reviendrait a decouper les donnees avec la reponse.
    """
    table = lignes.copy()
    bas, haut = SEUILS_ACTIVITE
    table["niveau"] = pd.cut(
        table["reel"],
        bins=[-np.inf, bas - 1e-9, haut - 1e-9, np.inf],
        labels=list(LIBELLES_ACTIVITE),
    )
    table["erreur"] = table["prevu"] - table["reel"]

    return (
        table.groupby(["objectif", "niveau"], observed=True)
        .apply(lambda g: pd.Series({
            "n_lignes": len(g),
            "mae": round(float(g["erreur"].abs().mean()), 4),
            "rmse": round(float(np.sqrt((g["erreur"] ** 2).mean())), 4),
            "biais": round(float(g["erreur"].mean()), 4),
        }), include_groups=False)
        .reset_index()
    )


def diagnostic_dispersion(lignes: pd.DataFrame) -> pd.DataFrame:
    """Variance de Pearson des residus, par objectif.

    C'est le diagnostic qui a motive l'experience, relu APRES coup : la loi
    a-t-elle effectivement absorbe la surdispersion qu'on lui reprochait de ne
    pas modeliser ?

    Le calcul est **delegue a ``lgbm.diagnostic_residus``**, celui-la meme qui a
    produit la valeur de reference (~31 a 15 min). Redefinir la statistique ici
    donnerait des chiffres non comparables a ceux qui ont motive l'experience —
    et c'est precisement ce qu'il ne faut pas faire quand on relit un diagnostic.

    .. warning::

       La variance de Pearson divise par ``mu`` : elle explose quand un objectif
       predit des valeurs arbitrairement proches de zero. Tweedie a p eleve le
       fait massivement. **Les valeurs pour p >= 1.7 sont donc a lire comme le
       signe d'un ecrasement des previsions vers zero, pas comme une mesure de
       surdispersion exploitable.**
    """
    globales = (
        lignes.groupby("objectif", observed=True)
        .apply(lambda g: pd.Series(
            lgbm.diagnostic_residus(g["reel"], g["prevu"].to_numpy())
        ), include_groups=False)
        .reset_index()
    )

    # La MEDIANE des fenetres, a cote de la valeur globale. L'ecart entre les
    # deux est la mesure elle-meme : une variance de Pearson globale portee par
    # une seule fenetre n'est pas une surdispersion structurelle, c'est un
    # evenement. Publier la seule valeur globale masquerait exactement cela.
    par_fenetre_objectif = (
        lignes.groupby(["objectif", "fenetre"], observed=True)
        .apply(lambda g: lgbm.diagnostic_residus(
            g["reel"], g["prevu"].to_numpy())["variance_pearson"],
            include_groups=False)
        .rename("variance_pearson_fenetre").reset_index()
    )
    resume = (
        par_fenetre_objectif.groupby("objectif", observed=True)
        ["variance_pearson_fenetre"]
        .agg(variance_pearson_mediane_fenetres="median",
             variance_pearson_min_fenetre="min",
             variance_pearson_max_fenetre="max")
        .reset_index()
    )
    return globales.merge(resume, on="objectif")


def dispersion_par_fenetre(lignes: pd.DataFrame) -> pd.DataFrame:
    """Variance de Pearson fenetre par fenetre, pour Poisson.

    Sert a montrer d'ou vient la valeur globale — et, en l'occurrence, qu'elle
    ne vient pas d'un phenomene reparti.
    """
    poisson = lignes[lignes["objectif"] == REFERENCE]
    return (
        poisson.groupby("fenetre", observed=True)
        .apply(lambda g: pd.Series({
            "variance_pearson": round(float(lgbm.diagnostic_residus(
                g["reel"], g["prevu"].to_numpy())["variance_pearson"]), 2),
        }), include_groups=False)
        .reset_index()
    )


# --- Confrontation aux experiences precedentes ---------------------------------

# Resultats PUBLIES des deux experiences anterieures, recopies depuis leurs
# rapports. Ils servent de temoin : si ce replay retrouve des ordres de grandeur
# tres differents pour p = 1.3, c'est le dispositif qu'il faut suspecter avant
# d'interpreter quoi que ce soit.
HISTORIQUE = (
    {
        "source": "etape 8.5 (4 plis, arret l1)",
        "objectif": "tweedie_1.1", "delta_mae_pct": -1.73,
        "signal_sur_bruit": 0.44, "n_gagnees": 2, "n_evaluees": 4,
    },
    {
        "source": "etape 8.5 (4 plis, arret l1)",
        "objectif": "tweedie_1.3", "delta_mae_pct": -3.01,
        "signal_sur_bruit": 0.57, "n_gagnees": 3, "n_evaluees": 4,
    },
    {
        "source": "etape 8.5 (4 plis, arret l1)",
        "objectif": "tweedie_1.5", "delta_mae_pct": -2.94,
        "signal_sur_bruit": 0.58, "n_gagnees": 3, "n_evaluees": 4,
    },
    {
        "source": "etape 8.5 (4 plis, arret l1)",
        "objectif": "tweedie_1.7", "delta_mae_pct": -1.24,
        "signal_sur_bruit": 0.39, "n_gagnees": 3, "n_evaluees": 4,
    },
    {
        "source": "etape 10 (11 fenetres)",
        "objectif": "tweedie_1.3", "delta_mae_pct": -1.53,
        "signal_sur_bruit": 0.59, "n_gagnees": 9, "n_evaluees": 11,
    },
)


def comparaison_historique(synthese: pd.DataFrame) -> pd.DataFrame:
    """Confronte ce replay aux resultats publies de 8.5 et 10."""
    lignes = [dict(h) for h in HISTORIQUE]
    for _, ligne in synthese[synthese["objectif"] != REFERENCE].iterrows():
        lignes.append({
            "source": "ce replay (11 fenetres)",
            "objectif": ligne["objectif"],
            "delta_mae_pct": ligne["delta_mae_pct"],
            "signal_sur_bruit": ligne["signal_sur_bruit"],
            "n_gagnees": ligne["n_fenetres_gagnees"],
            "n_evaluees": ligne["n_fenetres_gagnees"] + ligne["n_fenetres_perdues"],
        })
    return pd.DataFrame(lignes).sort_values(["objectif", "source"])


# --- Stabilite temporelle ------------------------------------------------------


def stabilite_temporelle(resultats: dict[str, dict], candidat: str) -> pd.DataFrame:
    """Gain fenetre par fenetre pour un candidat — gagne-t-il REGULIEREMENT ?"""
    base = par_fenetre(resultats[REFERENCE]["detail"])
    autre = par_fenetre(resultats[candidat]["detail"])
    table = pd.DataFrame({"mae_poisson": base, "mae_tweedie": autre}).dropna()
    table["delta"] = (table["mae_tweedie"] - table["mae_poisson"]).round(4)
    table["delta_pct"] = (
        100 * (table["mae_tweedie"] - table["mae_poisson"]) / table["mae_poisson"]
    ).round(2)
    table["tweedie_gagne"] = table["delta"] < 0
    table.insert(0, "objectif", candidat)
    return table.reset_index()


def resume_stabilite(stabilite: pd.DataFrame) -> dict:
    """Indicateurs de concentration du gain.

    ``part_du_gain_fenetre_max`` est le plus important : proche de 1, le gain
    tient a une seule periode et ne se generalise pas.
    """
    gains = stabilite.loc[stabilite["delta"] < 0, "delta"]
    total = float(gains.sum())
    return {
        "objectif": stabilite["objectif"].iloc[0],
        "n_fenetres": len(stabilite),
        "n_gagnees": int(stabilite["tweedie_gagne"].sum()),
        "n_perdues": int((~stabilite["tweedie_gagne"]).sum()),
        "delta_pct_moyen": round(float(stabilite["delta_pct"].mean()), 3),
        "delta_pct_median": round(float(stabilite["delta_pct"].median()), 3),
        "delta_pct_ecart_type": round(float(stabilite["delta_pct"].std()), 3),
        "delta_pct_min": round(float(stabilite["delta_pct"].min()), 3),
        "delta_pct_max": round(float(stabilite["delta_pct"].max()), 3),
        "part_du_gain_fenetre_max": round(
            float(gains.min() / total), 3) if total else np.nan,
        "delta_pct_premiere_moitie": round(
            float(stabilite.iloc[: len(stabilite) // 2]["delta_pct"].mean()), 3),
        "delta_pct_seconde_moitie": round(
            float(stabilite.iloc[len(stabilite) // 2 :]["delta_pct"].mean()), 3),
    }


# --- Orchestration -------------------------------------------------------------


def mener_comparaison(
    config: dict,
    jours_validation: int = JOURS_VALIDATION,
    pas_jours: int = PAS_JOURS,
    jours_train_minimum: int = JOURS_TRAIN_MINIMUM,
    avec_analyse_lignes: bool = True,
) -> dict:
    """Balayage complet de p sur les fenetres glissantes."""
    logger.info("=" * 70)
    logger.info("OBJECTIF — Poisson contre Tweedie, p = %s", list(PUISSANCES_TWEEDIE))
    logger.info("=" * 70)

    isolation = verifier_isolation(config)
    logger.info("Isolation verifiee : seul l'objectif differe entre les variantes.")

    # Le jeu est charge UNE FOIS et partage : memes lignes, memes fenetres, meme
    # denominateur de MASE pour toutes les variantes.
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

    variantes = variantes_objectif()
    resultats: dict[str, dict] = {}
    for nom, parametres in variantes.items():
        depart = time.time()
        resultats[nom] = evaluer_objectif(config, travail, fenetres, nom, parametres)
        logger.info("%s termine en %.0f s", nom, time.time() - depart)

    synthese = comparer(resultats)

    stabilites = pd.concat(
        [stabilite_temporelle(resultats, nom) for nom in variantes if nom != REFERENCE],
        ignore_index=True,
    )
    resumes = pd.DataFrame([
        resume_stabilite(stabilites[stabilites["objectif"] == nom])
        for nom in variantes if nom != REFERENCE
    ])

    bloc = {
        "resultats": resultats,
        "fenetres": fenetres,
        "geometrie": pd.DataFrame([f.resume() for f in fenetres]),
        "chevauchement": fenetres_se_chevauchent(fenetres),
        "isolation": isolation,
        "synthese": synthese,
        "stabilite_p": stabilite_selon_p(synthese),
        "par_fenetre": tableau_par_fenetre(resultats),
        "statistiques_fenetres": statistiques_par_fenetre(resultats),
        "par_produit": bilan_par_produit(resultats),
        "stabilite": stabilites,
        "resume_stabilite": resumes,
    }
    bloc["compte_produits"] = compter_gagnants(bloc["par_produit"])
    bloc["comparaison_historique"] = comparaison_historique(synthese)

    if avec_analyse_lignes:
        lignes = analyser_lignes(config, travail, fenetres, variantes)
        # Conservees : elles coutent un second entrainement complet, et toute
        # analyse descriptive ulterieure doit pouvoir se refaire sans le repayer.
        CHEMIN_LIGNES.parent.mkdir(parents=True, exist_ok=True)
        lignes.to_parquet(CHEMIN_LIGNES, index=False)
        logger.info("Predictions ligne a ligne conservees : %s", CHEMIN_LIGNES)
        bloc["zeros"] = analyse_zeros(lignes)
        bloc["activite"] = analyse_activite(lignes)
        bloc["dispersion"] = diagnostic_dispersion(lignes)
        bloc["dispersion_par_fenetre"] = dispersion_par_fenetre(lignes)

    return bloc


def main(
    jours_validation: int = JOURS_VALIDATION,
    pas_jours: int = PAS_JOURS,
    jours_train_minimum: int = JOURS_TRAIN_MINIMUM,
    avec_analyse_lignes: bool = True,
) -> dict:
    """Point d'entree CLI."""
    config = load_config()
    fixer_graines(config)

    bloc = mener_comparaison(
        config, jours_validation, pas_jours, jours_train_minimum,
        avec_analyse_lignes,
    )

    CHEMIN_DETAIL.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(
        [res["detail"] for res in bloc["resultats"].values()], ignore_index=True,
    ).to_csv(CHEMIN_DETAIL, index=False)
    bloc["synthese"].to_csv(CHEMIN_SYNTHESE, index=False)
    bloc["par_fenetre"].to_csv(CHEMIN_PAR_FENETRE, index=False)
    bloc["par_produit"].to_csv(CHEMIN_PAR_PRODUIT, index=False)
    bloc["stabilite"].to_csv(CHEMIN_STABILITE, index=False)
    if "zeros" in bloc:
        bloc["zeros"].to_csv(CHEMIN_ZEROS, index=False)
        bloc["activite"].to_csv(CHEMIN_ACTIVITE, index=False)
        bloc["dispersion"].to_csv(CHEMIN_DISPERSION, index=False)
    logger.info("Artefacts ecrits dans data/processed/objectif_cmp_*.csv")

    ecrire_rapport(bloc)

    logger.info("Synthese :\n%s", bloc["synthese"].to_string(index=False))
    logger.info("Stabilite selon p :\n%s", bloc["stabilite_p"].to_string(index=False))
    return bloc


def ecrire_rapport(bloc: dict) -> None:
    """Redige reports/comparaison_objectifs_poisson_tweedie.md."""
    from src.models.rapport_objectif_comparison import rediger

    CHEMIN_RAPPORT.parent.mkdir(parents=True, exist_ok=True)
    CHEMIN_RAPPORT.write_text(rediger(bloc), encoding="utf-8")
    logger.info("Rapport ecrit : %s", CHEMIN_RAPPORT)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-8s %(name)s — %(message)s",
    )
    parser = argparse.ArgumentParser(
        description="Poisson contre Tweedie, balayage de p sur 11 fenetres.",
    )
    parser.add_argument(
        "--jours-validation", type=int, default=JOURS_VALIDATION,
        help=f"Duree d'une fenetre de validation (defaut : {JOURS_VALIDATION}).",
    )
    parser.add_argument(
        "--pas", type=int, default=PAS_JOURS,
        help=f"Pas entre deux fenetres (defaut : {PAS_JOURS}).",
    )
    parser.add_argument(
        "--historique-minimum", type=int, default=JOURS_TRAIN_MINIMUM,
        help=f"Jours d'entrainement avant la premiere fenetre (defaut : {JOURS_TRAIN_MINIMUM}).",
    )
    parser.add_argument(
        "--sans-analyse-lignes", action="store_true",
        help="Omet les analyses zeros / activite (evite un second entrainement).",
    )
    args = parser.parse_args()
    main(
        args.jours_validation, args.pas, args.historique_minimum,
        not args.sans_analyse_lignes,
    )
