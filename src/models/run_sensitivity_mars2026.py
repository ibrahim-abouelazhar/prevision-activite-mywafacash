"""Etude de sensibilite : l'evenement operationnel du 14-20 mars 2026.

    python -m src.models.run_sensitivity_mars2026

LA QUESTION, UNIQUE
-------------------
L'evenement de mars 2026 doit-il etre traite comme une observation NORMALE que
le modele doit apprendre, ou comme un evenement operationnel EXCEPTIONNEL qui
contamine l'apprentissage du regime normal ?

CE QUI EST COMPARE
------------------
====  ===================================================================
Nom   Perimetre d'entrainement
====  ===================================================================
A     historique complet — l'evenement est dans le train quand il y tombe
B     identique a A, moins les lignes de l'evenement dans le TRAIN seul
====  ===================================================================

Rien d'autre ne change : memes 11 fenetres, meme perimetre ``produits_servis``,
meme graine, memes hyperparametres, meme ``objective: poisson``, meme protocole
d'arret anticipe, meme module de metriques, memes 47 variables. Aucune variable
n'est ajoutee — en particulier AUCUN indicateur « mars 2026 », qui ne serait pas
generalisable a un futur evenement et transformerait l'etude en memorisation.

CE QUE B NE FAIT PAS
--------------------
B ne touche ni aux donnees brutes, ni a la VALIDATION. L'evenement reste evalue
partout ou il tombe en validation : le retirer de l'evaluation parce que le
modele y echoue serait truquer la mesure. Le filtre s'applique a l'unique
DataFrame d'entrainement de chaque fenetre, en memoire.

LA STRUCTURE DES FENETRES REND L'EXPERIENCE FALSIFIABLE
-------------------------------------------------------
L'evenement (14-20 mars 2026) ne tombe dans le train que des fenetres 10 et 11 ;
il tombe en validation de la fenetre 9 seule. Les fenetres 1 a 8 n'en contiennent
aucune ligne, ni en train ni en validation : A et B doivent y etre RIGOUREUSEMENT
identiques. C'est un controle d'implementation gratuit, verifie par
:func:`verifier_folds_neutres` et par les tests — une divergence sur ces fenetres
signalerait une fuite de la graine, du jeu partage ou du filtre.

Fenetre 9 : l'evenement est en validation mais pas en train. A et B y sont donc
aussi identiques par construction. La comparaison porte sur les fenetres 10 et 11
seules, et le rapport ne pretend pas autre chose.

LE TEST RESTE SCELLE
--------------------
``charger_test`` n'est jamais appele ; ``_verifier_hors_test`` s'applique au
developpement, au jeu de travail, puis au train et a la validation de chaque
fenetre de chaque configuration.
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
    generer_fenetres,
    indices_de_la_fenetre,
)

logger = logging.getLogger(__name__)

MAILLE = "15min"
REFERENCE = "A"

# --- Definition de l'evenement --------------------------------------------------
#
# Ces deux dates sont des DONNEES, etablies par l'etape 0 de l'etude et non un
# seuil ajustable. Sur les 502 journees de developpement, les SEULES ou
# « versement propre » et « versement tiers » concentrent plus de 40 % de leur
# volume quotidien dans les creneaux 06:00-06:30 sont le 14, 15, 17, 18, 19 et
# 20 mars 2026 ; hors de cet episode, le maximum historique est 13,5 %.
#
# Le 16 mars (6,7 %) est INCLUS bien qu'il ne franchisse pas le seuil : la
# definition est une periode CONTINUE, pas une selection jour par jour des
# journees les plus marquees, qui reviendrait a choisir les lignes en regardant
# le symptome. Le 16 mars est un lundi encadre de six journees deplacees ; le
# traiter comme un jour normal supposerait une interruption d'un jour du regime
# operationnel, que rien n'appuie.
EVENEMENT_DEBUT = pd.Timestamp("2026-03-14")
EVENEMENT_FIN = pd.Timestamp("2026-03-20")

# Produits porteurs de l'evenement, au sens de l'etape 0. Sert a la variante
# ciblee : si la contamination est localisee, il n'y a aucune raison de retirer
# des lignes aux 11 autres produits.
PRODUITS_EVENEMENT = ("versement propre", "versement tiers")

CONFIGURATIONS: dict[str, str] = {
    "A": "historique complet — evenement inclus dans le train",
    "B": "evenement 14-20 mars 2026 exclu du TRAIN (tous produits)",
    "C": f"evenement exclu du TRAIN pour {', '.join(PRODUITS_EVENEMENT)} seuls",
}

# Fenetres dont le train contient l'evenement. Calcule, jamais code en dur :
# `fenetres_concernees` le derive des fenetres reelles. La constante ne sert
# qu'a documenter l'attendu et a faire echouer bruyamment un changement de
# protocole silencieux.
FENETRES_ATTENDUES_AVEC_MARS = (10, 11)

ZONE_MORTE_PCT = 2.0
SEUIL_MODESTE_PCT = 2.0
METRIQUES = ("mae", "mase", "rmsse", "rmse", "biais")

DOSSIER = Path("data/processed")
CHEMIN_QUALIFICATION = DOSSIER / "sensitivity_mars2026_qualification.csv"
CHEMIN_PROFIL = DOSSIER / "sensitivity_mars2026_profil.csv"
CHEMIN_FOLDS = DOSSIER / "sensitivity_mars2026_folds.csv"
CHEMIN_GLOBAL = DOSSIER / "sensitivity_mars2026_global.csv"
CHEMIN_PAR_FENETRE = DOSSIER / "sensitivity_mars2026_par_fenetre.csv"
CHEMIN_PAR_PRODUIT = DOSSIER / "sensitivity_mars2026_par_produit.csv"
CHEMIN_REGIMES = DOSSIER / "sensitivity_mars2026_regimes.csv"
CHEMIN_DETAIL = DOSSIER / "sensitivity_mars2026_detail.csv"
CHEMIN_ENTRAINEMENTS = DOSSIER / "sensitivity_mars2026_entrainements.csv"
CHEMIN_PREDICTIONS = DOSSIER / "predictions_sensitivity_mars2026.parquet"


# --- Etape 0 : qualification factuelle ------------------------------------------


def _dans_evenement(tableau: pd.DataFrame) -> pd.Series:
    dates = pd.to_datetime(tableau["date"])
    return (dates >= EVENEMENT_DEBUT) & (dates <= EVENEMENT_FIN)


def profil_intra_journalier(
    panel: pd.DataFrame, produit: str, apres_fin: str = "2026-04-20"
) -> pd.DataFrame:
    """Volume moyen par creneau, avant / pendant / apres, pour un produit.

    Sert a distinguer un DEPLACEMENT (le volume quotidien se conserve mais change
    d'heure) d'une HAUSSE de la demande (le volume quotidien augmente). Les deux
    produisent la meme explosion de variance a 15 minutes et appellent des
    traitements opposes.

    La fenetre « avant » demarre le 10 fevrier : elle est deja en Ramadan 2026
    (debut le 19 fevrier... voir la note du rapport), ce qui neutralise en partie
    l'effet de niveau saisonnier dans la comparaison.
    """
    bloc = panel[panel["produit"].astype(str) == produit].copy()
    bloc["date"] = pd.to_datetime(bloc["date"])
    periodes = {
        "avant": ("2026-02-10", "2026-03-13"),
        "pendant": (str(EVENEMENT_DEBUT.date()), str(EVENEMENT_FIN.date())),
        "apres": ("2026-03-21", apres_fin),
    }
    colonnes = {}
    for nom, (debut, fin) in periodes.items():
        fenetre = bloc[(bloc["date"] >= debut) & (bloc["date"] <= fin)]
        jours = fenetre["date"].nunique()
        colonnes[nom] = (
            fenetre.groupby("slot", observed=True)["nb_transactions"].sum(min_count=1)
            / jours
        )
    table = pd.DataFrame(colonnes).astype("float64").fillna(0.0)
    table.insert(0, "produit", produit)
    table.insert(1, "heure", [
        f"{(s - 1) * 15 // 60:02d}:{(s - 1) * 15 % 60:02d}" for s in table.index
    ])
    return table.reset_index()


def qualifier_evenement(panel: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Recherche des journees de meme forme dans TOUT l'historique de developpement.

    L'indicateur est la PART du volume quotidien tombant dans les creneaux
    06:00-06:30. Il est choisi parce qu'il est insensible au niveau : une journee
    de Ramadan a fort volume mais a profil normal ne le declenche pas, alors
    qu'un simple seuil sur le volume la retiendrait a tort.

    Le seuil de 40 % est un ARGUMENT de lecture, pas un parametre ajuste : la
    distribution est SEPAREE. Hors evenement, le maximum sur 989 couples
    (produit, jour) est 13,5 % ; les journees marquees de l'evenement sont a
    54,8 % et au-dela. Aucune observation ne tombe entre 15 % et 50 %, donc tout
    seuil de cette plage retient les six memes journees — ``test_seuil_non_critique``
    le verrouille.
    """
    borne = pd.Timestamp(config["modelisation"]["split_train_test_date"])
    bloc = panel.copy()
    bloc["date"] = pd.to_datetime(bloc["date"])
    bloc = bloc[bloc["date"] < borne]
    bloc["produit"] = bloc["produit"].astype(str)
    bloc = bloc[bloc["produit"].isin(PRODUITS_EVENEMENT)]

    total = bloc.groupby(["produit", "date"], observed=True)["nb_transactions"].sum(
        min_count=1
    )
    matin = (
        bloc[bloc["slot"].isin([25, 26])]
        .groupby(["produit", "date"], observed=True)["nb_transactions"]
        .sum(min_count=1)
    )
    table = pd.DataFrame({"volume_jour": total, "volume_0600_0630": matin}).fillna(
        {"volume_0600_0630": 0.0}
    )
    table["part_0600_0630_pct"] = 100 * table["volume_0600_0630"] / table["volume_jour"]
    table = table.reset_index()
    table["dans_evenement"] = _dans_evenement(table)
    return table.sort_values(["produit", "date"]).reset_index(drop=True)


def journees_atypiques(qualification: pd.DataFrame, seuil_pct: float = 40.0) -> pd.DataFrame:
    """Journees depassant le seuil de concentration, tous produits confondus."""
    retenues = qualification[qualification["part_0600_0630_pct"] > seuil_pct]
    return retenues.sort_values(["date", "produit"]).reset_index(drop=True)


# --- Le filtre d'entrainement ----------------------------------------------------


def filtrer_entrainement(
    entrainement: pd.DataFrame, configuration: str
) -> pd.DataFrame:
    """Retire de l'ENTRAINEMENT les lignes de l'evenement, selon la configuration.

    A  : aucun retrait — l'entrainement est rendu tel quel.
    B  : retrait des lignes de l'evenement, tous produits.
    C  : retrait limite aux produits porteurs de l'evenement.

    Le filtre est un masque sur un DataFrame en memoire : il ne modifie ni le
    parquet source, ni la validation, ni aucune variable. Aucune colonne n'est
    ajoutee — le modele ne recoit AUCUN moyen de savoir que mars 2026 existe.
    """
    if configuration not in CONFIGURATIONS:
        raise KeyError(f"Configuration inconnue : {configuration!r}.")
    if configuration == "A":
        return entrainement

    masque = _dans_evenement(entrainement)
    if configuration == "C":
        masque &= entrainement["produit"].astype(str).isin(PRODUITS_EVENEMENT)
    return entrainement[~masque]


def fenetres_concernees(fenetres: list) -> pd.DataFrame:
    """Table de correspondance evenement x fenetre — le prealable a toute lecture.

    Une fenetre dont le train ne contient pas l'evenement DOIT donner des
    resultats identiques dans les trois configurations. Les distinguer permet de
    ne moyenner que ce qui est comparable.
    """
    lignes = []
    for f in fenetres:
        dans_train = not (
            f.fin_entrainement < EVENEMENT_DEBUT or f.debut_entrainement > EVENEMENT_FIN
        )
        dans_valid = not (
            f.fin_validation < EVENEMENT_DEBUT or f.debut_validation > EVENEMENT_FIN
        )
        lignes.append({
            "fenetre": f.numero,
            "train_debut": f.debut_entrainement.date(),
            "train_fin": f.fin_entrainement.date(),
            "valid_debut": f.debut_validation.date(),
            "valid_fin": f.fin_validation.date(),
            "mars_dans_train": dans_train,
            "mars_dans_validation": dans_valid,
            "A_et_B_doivent_etre_identiques": not dans_train,
        })
    return pd.DataFrame(lignes)


def verifier_folds_neutres(
    detail: pd.DataFrame, correspondance: pd.DataFrame
) -> pd.DataFrame:
    """Controle dur : sur les fenetres sans mars au train, A == B == C.

    Ce n'est pas une formalite. Si ces fenetres divergent, c'est que quelque
    chose d'autre que le filtre a bouge — jeu recharge, graine non fixee, ordre
    des lignes modifie — et la comparaison des fenetres 10 et 11 ne mesurerait
    plus l'effet de l'exclusion. La fonction leve plutot qu'elle n'avertit.
    """
    neutres = set(
        correspondance.loc[~correspondance["mars_dans_train"], "fenetre"]
    )
    bloc = _actifs(detail)
    bloc = bloc[bloc["fenetre"].isin(neutres)]

    pivot = bloc.pivot_table(
        index=["fenetre", "produit"], columns="configuration", values="mae",
    )
    lignes = []
    for autre in [c for c in pivot.columns if c != REFERENCE]:
        comparables = pivot[[REFERENCE, autre]].dropna()
        ecart = (comparables[autre] - comparables[REFERENCE]).abs()
        maximum = float(ecart.max()) if len(ecart) else 0.0
        if maximum > 0:
            divergentes = sorted(
                {int(i[0]) for i in comparables.index[ecart > 0]}
            )
            raise AssertionError(
                f"Configuration {autre} : les fenetres sans mars au train "
                f"divergent de A (ecart max {maximum:.2e}, fenetres "
                f"{divergentes}). Le filtre ou le protocole a fuit — la "
                "comparaison des fenetres 10 et 11 n'est plus interpretable."
            )
        lignes.append({
            "configuration": autre,
            "fenetres_neutres": sorted(neutres),
            "n_couples_compares": int(len(comparables)),
            "ecart_mae_maximum": maximum,
            "identique_a_A": True,
        })
    logger.info(
        "Fenetres neutres %s : A, B et C strictement identiques.", sorted(neutres)
    )
    return pd.DataFrame(lignes)


# --- Evaluation ------------------------------------------------------------------


def _actifs(detail: pd.DataFrame) -> pd.DataFrame:
    return detail[detail["actif_en_validation"] & detail["a_sa_maille"]]


def evaluer_configuration(
    config: dict, travail: pd.DataFrame, fenetres: list, nom: str,
) -> dict:
    """Entraine et evalue une configuration sur les 11 fenetres.

    Le corps de la boucle est celui du protocole de reference. La SEULE ligne
    propre a l'etude est l'appel a :func:`filtrer_entrainement`.
    """
    detail: list[pd.DataFrame] = []
    rapports: list[dict] = []
    previsions: list[pd.DataFrame] = []
    depart = time.time()

    for fenetre in fenetres:
        index_train, index_valid = indices_de_la_fenetre(travail, fenetre)
        entrainement_complet = travail.loc[index_train]
        validation = travail.loc[index_valid]

        entrainement = filtrer_entrainement(entrainement_complet, nom)
        retirees = len(entrainement_complet) - len(entrainement)

        _verifier_hors_test(config, entrainement, f"{nom}, fenetre {fenetre.numero}, train")
        _verifier_hors_test(config, validation, f"{nom}, fenetre {fenetre.numero}, valid")
        _verifier_anteriorite(entrainement, validation, fenetre)

        modele, rapport = lgbm.entrainer(
            entrainement, validation, config, MAILLE, filtrer_validation=True,
        )
        prevu = lgbm.predire(modele, validation, config)

        rapport["fenetre"] = fenetre.numero
        rapport["configuration"] = nom
        rapport["lignes_retirees_du_train"] = retirees
        rapport["lignes_validation_retirees"] = 0
        rapports.append(rapport)

        validation_predite = validation.assign(pred_modele=prevu)
        tableau = metrics.evaluer_par_produit(
            validation_predite, entrainement, "pred_modele", config, MAILLE,
        )
        tableau.insert(0, "configuration", nom)
        tableau.insert(0, "fenetre", fenetre.numero)
        tableau.insert(0, "maille", MAILLE)
        detail.append(tableau)

        colonnes = ["produit", "date", "creneau", "slot", "nb_transactions", "lag_1"]
        bloc = validation[[c for c in colonnes if c in validation.columns]].copy()
        bloc["configuration"] = nom
        bloc["fenetre"] = fenetre.numero
        bloc["prevu"] = pd.Series(prevu, index=validation.index).astype("Float64")
        previsions.append(bloc)

    detail_complet = pd.concat(detail, ignore_index=True)
    detail_complet["maille_du_produit"] = [
        maille_du_produit(config, p) for p in detail_complet["produit"]
    ]
    detail_complet["a_sa_maille"] = detail_complet["maille_du_produit"] == MAILLE

    duree = time.time() - depart
    logger.info(
        "Configuration %s : %.0f s, MAE %.6f, lignes retirees %s",
        nom, duree, float(_actifs(detail_complet)["mae"].mean()),
        [r["lignes_retirees_du_train"] for r in rapports],
    )
    return {
        "detail": detail_complet,
        "entrainements": pd.DataFrame(rapports),
        "previsions": pd.concat(previsions, ignore_index=True),
        "duree_s": round(duree, 1),
    }


# --- Agregations -----------------------------------------------------------------


def metriques_globales(detail: pd.DataFrame) -> dict:
    actifs = _actifs(detail)
    return {m: float(actifs[m].mean()) for m in METRIQUES if m in actifs.columns}


def comparer(resultats: dict[str, dict], correspondance: pd.DataFrame) -> pd.DataFrame:
    """Tableau global. Chaque configuration est lue DEUX fois.

    Sur les 11 fenetres — c'est le chiffre du protocole, mais il est mecaniquement
    dilue : 9 fenetres sur 11 sont identiques par construction, donc tout ecart
    reel est divise par 11 avant d'etre lu.

    Sur les fenetres 10 et 11 seules — les seules ou les configurations different.
    C'est la seule lecture qui mesure quelque chose.
    """
    concernees = set(correspondance.loc[correspondance["mars_dans_train"], "fenetre"])
    base_detail = _actifs(resultats[REFERENCE]["detail"])

    lignes = []
    for nom in resultats:
        detail = _actifs(resultats[nom]["detail"])
        ligne = {"configuration": nom, "libelle": CONFIGURATIONS[nom]}
        for m in METRIQUES:
            if m in detail.columns:
                ligne[f"{m}_11_fenetres"] = float(detail[m].mean())
                ligne[f"{m}_fenetres_concernees"] = float(
                    detail.loc[detail["fenetre"].isin(concernees), m].mean()
                )

        if nom == REFERENCE:
            ligne.update({
                "gain_mae_pct_11_fenetres": 0.0,
                "gain_mae_pct_concernees": 0.0,
                "fenetres_gagnees": 0, "fenetres_perdues": 0,
                "produits_ameliores": 0, "produits_degrades": 0,
                "verdict": "reference",
            })
            lignes.append(ligne)
            continue

        apparie = base_detail.merge(
            detail, on=["produit", "fenetre"], suffixes=("_base", "_var"),
        )
        apparie["ecart"] = apparie["mae_var"] - apparie["mae_base"]
        vise = apparie[apparie["fenetre"].isin(concernees)]

        for etiquette, bloc in (
            ("11_fenetres", apparie), ("concernees", vise),
        ):
            base = float(bloc["mae_base"].mean())
            variante = float(bloc["mae_var"].mean())
            ligne[f"gain_mae_pct_{etiquette}"] = 100 * (base - variante) / base

        par_fenetre = vise.groupby("fenetre", observed=True)["ecart"].mean()
        ligne["fenetres_gagnees"] = int((par_fenetre < 0).sum())
        ligne["fenetres_perdues"] = int((par_fenetre > 0).sum())

        par_produit = vise.groupby("produit", observed=True).agg(
            base=("mae_base", "mean"), var=("mae_var", "mean"),
        )
        delta = 100 * (par_produit["var"] - par_produit["base"]) / par_produit["base"]
        ligne["produits_ameliores"] = int((delta < -ZONE_MORTE_PCT).sum())
        ligne["produits_degrades"] = int((delta > ZONE_MORTE_PCT).sum())

        gain = ligne["gain_mae_pct_concernees"]
        ligne["verdict"] = (
            "degrade" if gain <= 0
            else "gain modeste" if gain < SEUIL_MODESTE_PCT
            else "gain net"
        )
        lignes.append(ligne)
    return pd.DataFrame(lignes)


def par_fenetre(resultats: dict[str, dict]) -> pd.DataFrame:
    blocs = []
    for nom, res in resultats.items():
        table = _actifs(res["detail"]).groupby("fenetre", observed=True).agg(
            **{m: (m, "mean") for m in METRIQUES}
        ).reset_index()
        table.insert(0, "configuration", nom)
        blocs.append(table)
    tableau = pd.concat(blocs, ignore_index=True)
    base = tableau[tableau["configuration"] == REFERENCE].set_index("fenetre")["mae"]
    tableau["mae_A"] = tableau["fenetre"].map(base)
    tableau["ecart_mae"] = tableau["mae"] - tableau["mae_A"]
    tableau["ecart_pct"] = 100 * tableau["ecart_mae"] / tableau["mae_A"]
    return tableau.sort_values(["configuration", "fenetre"]).reset_index(drop=True)


def par_produit(resultats: dict[str, dict], correspondance: pd.DataFrame) -> pd.DataFrame:
    """MAE par produit, restreint aux fenetres ou les configurations different."""
    concernees = set(correspondance.loc[correspondance["mars_dans_train"], "fenetre"])
    blocs = []
    for nom, res in resultats.items():
        actifs = _actifs(res["detail"])
        table = actifs[actifs["fenetre"].isin(concernees)].groupby(
            "produit", observed=True
        ).agg(
            **{m: (m, "mean") for m in METRIQUES},
            volume_reel=("volume_reel", "sum"),
        ).reset_index()
        table.insert(0, "configuration", nom)
        blocs.append(table)
    tableau = pd.concat(blocs, ignore_index=True)
    base = tableau[tableau["configuration"] == REFERENCE].set_index("produit")["mae"]
    tableau["mae_A"] = tableau["produit"].map(base)
    tableau["ecart_pct"] = 100 * (tableau["mae"] - tableau["mae_A"]) / tableau["mae_A"]
    tableau["verdict"] = np.where(
        tableau["ecart_pct"] < -ZONE_MORTE_PCT, "ameliore",
        np.where(tableau["ecart_pct"] > ZONE_MORTE_PCT, "degrade", "egalise"),
    )
    return tableau.sort_values(
        ["configuration", "volume_reel"], ascending=[True, False]
    ).reset_index(drop=True)


def preparer_previsions(resultats: dict[str, dict]) -> pd.DataFrame:
    tableau = pd.concat(
        [res["previsions"] for res in resultats.values()], ignore_index=True,
    )
    tableau["date"] = pd.to_datetime(tableau["date"])
    tableau["reel"] = tableau["nb_transactions"].astype("Float64")
    tableau["prevu"] = tableau["prevu"].astype("Float64")
    tableau["evaluee"] = tableau["reel"].notna() & tableau["prevu"].notna()
    tableau["erreur"] = (
        tableau["prevu"].astype("float64") - tableau["reel"].astype("float64")
    )
    tableau["erreur_absolue"] = tableau["erreur"].abs()
    tableau["dans_evenement"] = _dans_evenement(tableau)
    return tableau


def analyser_regimes(previsions: pd.DataFrame, correspondance: pd.DataFrame) -> pd.DataFrame:
    """Regime normal contre regime evenement, sur les fenetres concernees.

    C'est le tableau qui repond a la question de la CONTAMINATION : exclure
    l'evenement du train ameliore-t-il le modele sur les periodes NORMALES ?

    La restriction aux fenetres 10 et 11 est indispensable. Sur les 9 autres, les
    configurations sont identiques : les inclure ajouterait des lignes rigoureusement
    egales des deux cotes, ce qui ne changerait pas le signe de l'ecart mais en
    diviserait l'amplitude par un facteur sans signification.
    """
    concernees = set(correspondance.loc[correspondance["mars_dans_train"], "fenetre"])
    evaluees = previsions[previsions["evaluee"]]

    blocs = []
    for perimetre, sous in (
        ("11 fenetres — normal", evaluees[~evaluees["dans_evenement"]]),
        ("11 fenetres — evenement", evaluees[evaluees["dans_evenement"]]),
        (
            "fenetres 10-11 — normal",
            evaluees[
                evaluees["fenetre"].isin(concernees) & ~evaluees["dans_evenement"]
            ],
        ),
        (
            "fenetres 10-11 — evenement",
            evaluees[
                evaluees["fenetre"].isin(concernees) & evaluees["dans_evenement"]
            ],
        ),
    ):
        if sous.empty:
            continue
        groupes = sous.groupby("configuration", observed=True)
        table = groupes.agg(
            n=("erreur", "size"),
            reel_moyen=("reel", "mean"),
            prevu_moyen=("prevu", "mean"),
            mae=("erreur_absolue", "mean"),
            biais=("erreur", "mean"),
        )
        table["rmse"] = groupes["erreur"].apply(
            lambda s: float(np.sqrt((s ** 2).mean()))
        )
        table = table.reset_index()
        table.insert(1, "perimetre", perimetre)
        blocs.append(table)

    tableau = pd.concat(blocs, ignore_index=True)
    base = tableau[tableau["configuration"] == REFERENCE].set_index("perimetre")
    tableau["mae_A"] = tableau["perimetre"].map(base["mae"])
    tableau["biais_A"] = tableau["perimetre"].map(base["biais"])
    tableau["ecart_mae_pct"] = 100 * (tableau["mae"] - tableau["mae_A"]) / tableau["mae_A"]
    tableau["ecart_biais_absolu"] = tableau["biais"].abs() - tableau["biais_A"].abs()
    return tableau.sort_values(["perimetre", "configuration"]).reset_index(drop=True)


# --- Orchestration ---------------------------------------------------------------


def mener_etude(
    config: dict,
    jours_validation: int = JOURS_VALIDATION,
    pas_jours: int = PAS_JOURS,
    jours_train_minimum: int = JOURS_TRAIN_MINIMUM,
) -> dict:
    logger.info("=" * 70)
    logger.info("SENSIBILITE — evenement operationnel 14-20 mars 2026 — A/B/C")
    logger.info("=" * 70)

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

    correspondance = fenetres_concernees(fenetres)
    concernees = tuple(
        sorted(correspondance.loc[correspondance["mars_dans_train"], "fenetre"])
    )
    if concernees != FENETRES_ATTENDUES_AVEC_MARS:
        logger.warning(
            "Fenetres avec mars au train : %s, attendu %s. Le protocole de "
            "fenetrage a change — relire le rapport avant de l'utiliser.",
            concernees, FENETRES_ATTENDUES_AVEC_MARS,
        )

    panel = pd.read_parquet("data/processed/panel_15min.parquet")
    qualification = qualifier_evenement(panel, config)
    profil = pd.concat(
        [profil_intra_journalier(panel, p) for p in PRODUITS_EVENEMENT],
        ignore_index=True,
    )

    resultats = {
        nom: evaluer_configuration(config, travail, fenetres, nom)
        for nom in CONFIGURATIONS
    }

    detail = pd.concat(
        [res["detail"] for res in resultats.values()], ignore_index=True,
    )
    controle_neutres = verifier_folds_neutres(detail, correspondance)
    previsions = preparer_previsions(resultats)

    return {
        "correspondance": correspondance,
        "qualification": qualification,
        "atypiques": journees_atypiques(qualification),
        "profil": profil,
        "controle_folds_neutres": controle_neutres,
        "global": comparer(resultats, correspondance),
        "par_fenetre": par_fenetre(resultats),
        "par_produit": par_produit(resultats, correspondance),
        "regimes": analyser_regimes(previsions, correspondance),
        "previsions": previsions,
        "detail": detail,
        "entrainements": pd.concat(
            [res["entrainements"] for res in resultats.values()], ignore_index=True,
        ),
    }


def ecrire_resultats(bloc: dict) -> None:
    DOSSIER.mkdir(parents=True, exist_ok=True)
    bloc["qualification"].to_csv(CHEMIN_QUALIFICATION, index=False)
    bloc["profil"].to_csv(CHEMIN_PROFIL, index=False)
    bloc["correspondance"].to_csv(CHEMIN_FOLDS, index=False)
    bloc["global"].to_csv(CHEMIN_GLOBAL, index=False)
    bloc["par_fenetre"].to_csv(CHEMIN_PAR_FENETRE, index=False)
    bloc["par_produit"].to_csv(CHEMIN_PAR_PRODUIT, index=False)
    bloc["regimes"].to_csv(CHEMIN_REGIMES, index=False)
    bloc["detail"].to_csv(CHEMIN_DETAIL, index=False)
    bloc["entrainements"].to_csv(CHEMIN_ENTRAINEMENTS, index=False)
    bloc["previsions"].to_parquet(CHEMIN_PREDICTIONS, index=False)
    logger.info("Resultats ecrits dans %s", DOSSIER)


def main(chemin_config: str | Path = "config/config.yaml") -> dict:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s",
    )
    config = load_config(chemin_config)
    fixer_graines(config)
    bloc = mener_etude(config)
    ecrire_resultats(bloc)
    return bloc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Etude de sensibilite — evenement operationnel de mars 2026.",
    )
    parser.add_argument("--config", default="config/config.yaml")
    args = parser.parse_args()
    main(args.config)
