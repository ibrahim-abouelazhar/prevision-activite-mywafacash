"""Backtesting glissant : Poisson contre Tweedie 1.3 a 15 minutes (etape 10).

    python -m src.models.run_backtest_objectifs

LA QUESTION, ET POURQUOI CE MODULE EXISTE
------------------------------------------
L'etape 8.5 a compare Poisson et Tweedie sur les quatre plis de validation. A
15 minutes le verdict est reste **non concluant** : Tweedie 1.3 gagne 3,01 % de
MAE, mais le rapport signal/bruit apparie vaut 0,57 — tres en deca de 1 — et le
gain repose presque entierement sur le pli 3. La dispersion inter-plis mesuree a
l'etape 8.4 (17,6 % du MAE) avale sans peine un ecart de 3 %.

Quatre plis ne suffisent donc pas a trancher. Ce module multiplie les fenetres
d'evaluation pour savoir si le gain de Tweedie 1.3 **survit a la repetition**.

**Objectif unique** : determiner si Tweedie 1.3 est assez robuste pour remplacer
Poisson a 15 minutes. Ce module ne decide rien — il mesure, et le rapport
presente. Aucune ecriture dans ``config.yaml``.

LE TEST RESTE SCELLE
--------------------
Tout se joue sur les **503 jours de developpement** (2025-01-01 -> 2026-05-17).
Le test 2026-05-18 -> 2026-07-27 n'est jamais charge : ce module n'appelle pas
:func:`data_preparation.charger_test`, et :func:`_verifier_hors_test` refuse de
poursuivre si la moindre ligne franchit ``decoupage.date_debut_test``.

LA GEOMETRIE DES FENETRES — ET CE QU'ELLE NE POUVAIT PAS ETRE
--------------------------------------------------------------
Validation de **28 jours**, origine d'entrainement glissante, fenetres
**contigues** (pas de 28 jours, donc sans chevauchement), avec un minimum de
**180 jours** d'historique d'entrainement avant la premiere fenetre.

Cette geometrie donne **11 fenetres**, non 14. Les trois contraintes demandees —
28 jours de validation, pas de fenetres de 14 jours, environ 14 fenetres — ne
sont pas simultanement satisfiables sur 502 jours :

* pas de 28 jours, 180 jours d'historique minimum -> 11 fenetres ;
* pas de 28 jours, 210 jours d'historique minimum -> 10 fenetres ;
* atteindre 14 fenetres imposerait soit un pas inferieur a 28 jours (donc du
  chevauchement, ecarte), soit un historique initial d'environ 110 jours — moins
  de deux cycles saisonniers, ce qui rendrait les premieres fenetres peu fiables.

Les deux contraintes explicites (28 jours, pas de pas de 14 jours) ont ete
tenues ; le nombre de fenetres s'en deduit. Le manque est ecrit dans le rapport
plutot que masque.

DEPENDANCE ENTRE FENETRES — CE QU'IL NE FAUT PAS CONCLURE
----------------------------------------------------------
Les fenetres de validation sont **disjointes** : aucune ligne evaluee n'est
partagee, contrairement a ce qu'aurait produit un pas de 14 jours. Mais elles ne
sont pas independantes pour autant :

1. **Historique d'entrainement commun.** L'origine etant extensible, la fenetre
   11 s'entraine sur un jeu qui contient tout celui de la fenetre 1. Deux
   modeles voisins partagent l'essentiel de leurs donnees d'apprentissage : leurs
   erreurs sont correlees.
2. **Continuite du phenomene.** Deux fenetres consecutives couvrent des periodes
   voisines, soumises aux memes regimes tarifaires et aux memes saisonnalites.

En consequence, l'ecart-type apparie calcule sur 11 fenetres **sous-estime**
l'incertitude reelle, et le rapport signal/bruit qui en decoule est optimiste.
Il est publie parce qu'il reste la meilleure mesure disponible, mais il ne doit
pas etre lu comme un test sur 11 observations independantes. C'est pourquoi le
module publie aussi le **compte de fenetres gagnees** et un **test de signe**,
qui ne supposent pas l'independance de la meme facon et resistent mieux a un
gain porte par une seule periode.

CE QUI CHANGE, ET RIEN D'AUTRE
------------------------------
Memes variables, memes hyperparametres figes, meme graine, meme perimetre
(``produits_servis``), memes fenetres, meme preparation, meme
``early_stopping_rounds``, meme ``metric: l1``. **Seul change ``objective``** —
et ``tweedie_variance_power`` qui n'a de sens que pour Tweedie.

Le protocole d'arret ``metric: l1`` n'est pas un detail : sous l'arret natif de
LightGBM, la deviance de Tweedie plafonne tot et coupe l'apprentissage a
quelques dizaines d'iterations, fabriquant une degradation apparente qui mesure
la regle d'arret et non la loi. Voir D-064 et ``reports/objectifs_8.md``.
"""

from __future__ import annotations

import argparse
import copy
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.config_loader import fixer_graines, load_config, maille_du_produit
from src.evaluation import metrics
from src.models import baseline as bl
from src.models import data_preparation as prep
from src.models import lightgbm_model as lgbm
from src.models import run_baselines as rb

logger = logging.getLogger(__name__)

CHEMIN_RAPPORT = Path("reports/backtest_objectifs_10.md")
CHEMIN_DETAIL = Path("data/processed/backtest_detail.csv")
CHEMIN_PAR_FENETRE = Path("data/processed/backtest_par_fenetre.csv")
CHEMIN_SYNTHESE = Path("data/processed/backtest_synthese.csv")
CHEMIN_PAR_PRODUIT = Path("data/processed/backtest_par_produit.csv")
CHEMIN_STABILITE = Path("data/processed/backtest_stabilite.csv")

MAILLE = "15min"
REFERENCE = "poisson"
CANDIDAT = "tweedie_1.3"
PUISSANCE_TWEEDIE = 1.3

# Geometrie du backtesting. Voir le module pour pourquoi 11 fenetres et non 14.
JOURS_VALIDATION = 28
PAS_JOURS = 28
JOURS_TRAIN_MINIMUM = 180

METRIQUES = ("mae", "mase", "rmsse", "biais", "rmse", "deviance_poisson")

# Zone morte du verdict par produit, en pourcentage. Identique a l'etape 8.5,
# pour que les deux lectures restent comparables.
ZONE_MORTE_PCT = 2.0


# --- Geometrie -----------------------------------------------------------------


@dataclass(frozen=True)
class Fenetre:
    """Une fenetre de backtesting, definie par des dates.

    Volontairement distincte de :class:`data_preparation.Pli` : les plis sont
    l'objet de la validation a quatre plis, figes par la configuration et
    verrouilles par des tests. Les fenetres de backtesting ont une geometrie
    propre, plus fine, qui ne doit pas pouvoir etre confondue avec eux ni
    modifier leur comportement.
    """

    numero: int
    debut_entrainement: pd.Timestamp
    fin_entrainement: pd.Timestamp
    debut_validation: pd.Timestamp
    fin_validation: pd.Timestamp

    @property
    def jours_entrainement(self) -> int:
        return (self.fin_entrainement - self.debut_entrainement).days + 1

    @property
    def jours_validation(self) -> int:
        return (self.fin_validation - self.debut_validation).days + 1

    def resume(self) -> dict:
        return {
            "fenetre": self.numero,
            "debut_entrainement": self.debut_entrainement.date().isoformat(),
            "fin_entrainement": self.fin_entrainement.date().isoformat(),
            "jours_entrainement": self.jours_entrainement,
            "debut_validation": self.debut_validation.date().isoformat(),
            "fin_validation": self.fin_validation.date().isoformat(),
            "jours_validation": self.jours_validation,
        }


def generer_fenetres(
    config: dict,
    df: pd.DataFrame | None = None,
    jours_validation: int = JOURS_VALIDATION,
    pas_jours: int = PAS_JOURS,
    jours_train_minimum: int = JOURS_TRAIN_MINIMUM,
) -> list[Fenetre]:
    """Fenetres a origine glissante sur le seul jeu de developpement.

    L'entrainement est **extensible** : il part toujours de la premiere date
    disponible et s'arrete la veille de la validation, comme en production ou
    l'historique s'accumule. C'est la strategie de reference du projet
    (``decoupage.validation.strategie``), conservee ici pour que le backtesting
    reste comparable aux quatre plis de l'etape 8.5.

    Aucune fenetre ne peut depasser ``fin_dev`` : la borne vient de
    :func:`data_preparation.bornes_developpement`, qui s'arrete la veille du
    test. Le test n'est donc jamais atteignable, meme si les parametres de
    geometrie changent.
    """
    if pas_jours < jours_validation:
        logger.warning(
            "Pas de %d jours inferieur a la fenetre de %d jours : les fenetres se "
            "CHEVAUCHENT, les lignes evaluees sont partagees et l'ecart-type "
            "apparie sera d'autant plus optimiste.",
            pas_jours, jours_validation,
        )

    debut_dev, fin_dev = prep.bornes_developpement(config, df)

    fenetres: list[Fenetre] = []
    debut_validation = debut_dev + pd.Timedelta(days=jours_train_minimum)
    numero = 1
    while debut_validation + pd.Timedelta(days=jours_validation - 1) <= fin_dev:
        fin_validation = debut_validation + pd.Timedelta(days=jours_validation - 1)
        fenetres.append(
            Fenetre(
                numero=numero,
                debut_entrainement=debut_dev,
                fin_entrainement=debut_validation - pd.Timedelta(days=1),
                debut_validation=debut_validation,
                fin_validation=fin_validation,
            )
        )
        numero += 1
        debut_validation = debut_validation + pd.Timedelta(days=pas_jours)

    if not fenetres:
        raise ValueError(
            f"Aucune fenetre ne tient : developpement {debut_dev.date()} -> "
            f"{fin_dev.date()}, historique minimum {jours_train_minimum} jours, "
            f"validation {jours_validation} jours."
        )

    logger.info(
        "%d fenetres de %d jours (pas %d j, historique initial %d j) | "
        "developpement %s -> %s | validation %s -> %s",
        len(fenetres), jours_validation, pas_jours, jours_train_minimum,
        debut_dev.date(), fin_dev.date(),
        fenetres[0].debut_validation.date(), fenetres[-1].fin_validation.date(),
    )
    return fenetres


def fenetres_se_chevauchent(fenetres: list[Fenetre]) -> bool:
    """Vrai si deux fenetres de validation partagent au moins une journee."""
    ordonnees = sorted(fenetres, key=lambda f: f.debut_validation)
    return any(
        suivante.debut_validation <= courante.fin_validation
        for courante, suivante in zip(ordonnees, ordonnees[1:])
    )


def indices_de_la_fenetre(df: pd.DataFrame, fenetre: Fenetre) -> tuple[pd.Index, pd.Index]:
    """Traduit une fenetre (des dates) en index de lignes."""
    dates = df["date"]
    entrainement = df.index[
        (dates >= fenetre.debut_entrainement) & (dates <= fenetre.fin_entrainement)
    ]
    validation = df.index[
        (dates >= fenetre.debut_validation) & (dates <= fenetre.fin_validation)
    ]
    return entrainement, validation


# --- Garde-fous ----------------------------------------------------------------


def _verifier_hors_test(config: dict, df: pd.DataFrame, contexte: str) -> None:
    """Refuse toute ligne au-dela de la date de debut du test.

    Ce module ne doit jamais voir le test. Le garde-fou est redondant avec
    :func:`data_preparation.decouper_developpement` — c'est voulu : une erreur de
    geometrie qui ferait deborder une fenetre ne laisserait autrement aucune
    trace, et le chiffre publie serait optimiste sans qu'aucune metrique ne le
    signale.
    """
    debut_test = pd.Timestamp(config["decoupage"]["date_debut_test"])
    if df.empty:
        return
    maximum = pd.Timestamp(df["date"].max())
    if maximum >= debut_test:
        raise PermissionError(
            f"{contexte} : une ligne atteint {maximum.date()}, or le test commence "
            f"le {debut_test.date()} et reste scelle. Le backtesting travaille "
            "exclusivement sur le developpement."
        )


def _verifier_anteriorite(
    entrainement: pd.DataFrame, validation: pd.DataFrame, fenetre: Fenetre,
) -> dict:
    """Verifie max(date d'entrainement) < min(date de validation).

    C'est le garde-fou de fuite temporelle le plus direct : si une seule ligne
    d'entrainement est posterieure a la premiere ligne evaluee, le modele a vu
    l'avenir. La verification porte sur les donnees reellement passees au
    modele, pas sur les bornes theoriques de la fenetre — une erreur de
    decoupage ne serait pas rattrapee par les dates declarees.
    """
    if entrainement.empty or validation.empty:
        raise ValueError(
            f"Fenetre {fenetre.numero} : entrainement ou validation vide "
            f"({len(entrainement)} / {len(validation)} lignes)."
        )

    max_train = pd.Timestamp(entrainement["date"].max())
    min_valid = pd.Timestamp(validation["date"].min())
    if max_train >= min_valid:
        raise PermissionError(
            f"FUITE TEMPORELLE, fenetre {fenetre.numero} : la derniere date "
            f"d'entrainement ({max_train}) n'est pas anterieure a la premiere date "
            f"de validation ({min_valid})."
        )
    return {
        "fenetre": fenetre.numero,
        "max_date_entrainement": max_train.isoformat(),
        "min_date_validation": min_valid.isoformat(),
        "ecart_heures": round((min_valid - max_train).total_seconds() / 3600, 2),
        "anteriorite_verifiee": True,
    }


# Variables dont le nom seul suffit a etablir qu'elles sont connues au moment de
# prevoir : decalages, fenetres glissantes en passe strict, et calendrier (une
# date feriee est connue des annees a l'avance).
#
# Les prefixes `moy_` et `ect_` sont ceux de `lag_rolling_features` : moyennes et
# ecarts-types glissants, tous construits avec `shift(1)` AVANT `rolling`, donc
# en passe strict. Les nommer ici n'est pas une commodite — sans eux le controle
# signalait 10 variables parfaitement sures, et un controle qui crie au loup sur
# des variables saines finit par etre ignore quand il signale la vraie.
_PREFIXES_PASSE_STRICT = (
    "lag_", "roll_", "rolling_", "ewm_", "moy_", "ect_",
)
# `jours_*` couvre les distances calendaires (`jours_depuis_debut_mois`,
# `jours_avant_fin_mois`, `jours_depuis_bascule`) : toutes se deduisent de la
# seule date. Y compris celles qui regardent « en avant » — la longueur du mois
# courant est connue le premier du mois, ce n'est pas une information future.
_PREFIXES_CALENDRIER = (
    "est_", "jour_", "jours_", "mois", "semaine_", "creneau", "annee",
    "trimestre", "ferie", "ramadan", "aid", "veille_", "lendemain_", "sin_",
    "cos_", "regime_", "produit", "debut_", "fin_", "num_", "quinzaine",
    "part_de_ramadan", "derniere_semaine_ramadan", "distance_aid_",
)


def verifier_disponibilite_variables(
    df: pd.DataFrame, config: dict, fenetre: Fenetre,
) -> pd.DataFrame:
    """Controle que chaque variable explicative est connue au moment de prevoir.

    Deux verifications, de nature differente :

    1. **Structurelle** — aucune colonne exclue par la configuration
       (``nb_transactions``, ``date``, les ``pred_*`` des baselines) ne doit se
       retrouver dans la matrice. C'est un controle exact.
    2. **Nominale** — chaque variable retenue est classee : passe strict
       (decalage ou fenetre glissante), calendaire (connue a l'avance), ou
       **non classee**. Une variable non classee n'est pas une fuite prouvee,
       mais elle n'est pas non plus prouvee sure : elle est listee pour
       inspection, et le rapport la signale.

    Cette seconde verification est deliberement nominale. Prouver l'absence de
    fuite exigerait de recalculer chaque variable a partir des seules donnees
    anterieures, ce qui reviendrait a reimplementer l'etape 5 ; le contrat de
    non-fuite y est deja verrouille par ``tests/test_features.py``. Ce controle
    est un filet, pas une preuve.
    """
    colonnes = lgbm.colonnes_explicatives(df, config)
    exclues = set(config["modele_lgbm"]["colonnes_exclues"])
    prefixes_exclus = tuple(config["modele_lgbm"].get("prefixes_exclus", ()))

    intruses = [c for c in colonnes if c in exclues or c.startswith(prefixes_exclus)]
    if intruses:
        raise PermissionError(
            f"Fenetre {fenetre.numero} : des colonnes interdites sont entrees dans "
            f"la matrice explicative : {intruses}. La cible, l'horodatage ou une "
            "prevision de baseline y donneraient une fuite directe."
        )

    lignes = []
    for colonne in colonnes:
        minuscule = colonne.lower()
        if minuscule.startswith(_PREFIXES_PASSE_STRICT):
            nature = "passe_strict"
        elif minuscule.startswith(_PREFIXES_CALENDRIER):
            nature = "calendaire"
        else:
            nature = "non_classee"
        lignes.append({"fenetre": fenetre.numero, "variable": colonne, "nature": nature})

    table = pd.DataFrame(lignes)
    non_classees = table[table["nature"] == "non_classee"]["variable"].tolist()
    if non_classees:
        logger.info(
            "Fenetre %d : %d variable(s) non classee(s) par le controle nominal, "
            "listee(s) dans le rapport : %s",
            fenetre.numero, len(non_classees), non_classees[:10],
        )
    return table


# --- Variantes -----------------------------------------------------------------


def variantes_objectif() -> dict[str, dict]:
    """Les deux seules variantes de cette experience."""
    return {
        REFERENCE: {"objective": "poisson"},
        CANDIDAT: {
            "objective": "tweedie",
            "tweedie_variance_power": float(PUISSANCE_TWEEDIE),
        },
    }


def config_objectif(config: dict, parametres: dict) -> dict:
    """Copie de la configuration portant l'objectif demande, arret ``l1`` impose.

    ``metric: l1`` est impose sans option : c'est la decision D-064. Laisser
    LightGBM choisir sa metrique d'arret par objectif ferait varier la regle
    d'arret en meme temps que la loi, et l'ecart mesure ne serait plus
    attribuable a la fonction objectif.

    La configuration d'origine n'est jamais modifiee : ``config.yaml`` n'est ni
    lu en ecriture ni reecrit par ce module.
    """
    variante = copy.deepcopy(config)
    variante["modele_lgbm"].update(parametres)
    variante["modele_lgbm"]["metric"] = "l1"
    return variante


def verifier_isolation(config: dict) -> pd.DataFrame:
    """Constate que les deux variantes ne different que par l'objectif.

    Le controle est fait **sur les dictionnaires reellement transmis a
    LightGBM**, pas sur l'intention : c'est la seule facon de detecter qu'un
    parametre a diverge par inadvertance.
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
            "Les deux variantes different sur des parametres autres que "
            f"l'objectif : {illicites['parametre'].tolist()}. La comparaison ne "
            "serait plus attribuable a la loi."
        )
    return table


# --- Evaluation ----------------------------------------------------------------


def evaluer_objectif(
    config: dict,
    travail: pd.DataFrame,
    fenetres: list[Fenetre],
    nom: str,
    parametres: dict,
) -> dict:
    """Entraine et evalue une variante sur toutes les fenetres."""
    variante = config_objectif(config, parametres)

    detail: list[pd.DataFrame] = []
    rapports: list[dict] = []
    anteriorite: list[dict] = []
    disponibilite: list[pd.DataFrame] = []
    depart = time.time()

    for fenetre in fenetres:
        index_train, index_valid = indices_de_la_fenetre(travail, fenetre)
        entrainement = travail.loc[index_train]
        validation = travail.loc[index_valid]

        # Les trois garde-fous, avant tout apprentissage.
        _verifier_hors_test(config, entrainement, f"fenetre {fenetre.numero}, entrainement")
        _verifier_hors_test(config, validation, f"fenetre {fenetre.numero}, validation")
        anteriorite.append(_verifier_anteriorite(entrainement, validation, fenetre))
        disponibilite.append(
            verifier_disponibilite_variables(entrainement, variante, fenetre)
        )

        modele, rapport = lgbm.entrainer(
            entrainement, validation, variante, MAILLE, filtrer_validation=True,
        )
        rapport["fenetre"] = fenetre.numero
        rapport["objectif"] = nom
        rapports.append(rapport)

        prevu = lgbm.predire(modele, validation, variante)
        validation_predite = validation.assign(pred_modele=prevu)

        tableau = metrics.evaluer_par_produit(
            validation_predite, entrainement, "pred_modele", variante, MAILLE,
        )
        tableau.insert(0, "objectif", nom)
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
        "Objectif %-12s : %.0f s, iterations %s",
        nom, duree, [r["iterations_retenues"] for r in rapports],
    )
    return {
        "detail": detail_complet,
        "entrainements": pd.DataFrame(rapports),
        "anteriorite": pd.DataFrame(anteriorite),
        "disponibilite": pd.concat(disponibilite, ignore_index=True),
        "duree_s": round(duree, 1),
    }


# --- Agregations ---------------------------------------------------------------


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
    """p-valeur bilaterale du test de signe, sans dependance externe.

    Le test de signe ne suppose ni normalite ni egalite des variances : il
    compte simplement combien de fenetres vont dans le sens du gain. Il reste
    sensible a la dependance entre fenetres — il n'est pas une preuve
    d'independance — mais il resiste bien mieux qu'une moyenne a un gain porte
    par une seule periode extreme, ce qui est exactement le defaut constate a
    l'etape 8.5.
    """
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
    """Tableau comparatif Tweedie contre Poisson, fenetre par fenetre appariee.

    L'ecart-type est celui **de la difference** appariee : les deux variantes
    voient exactement les memes fenetres, donc la variance commune aux fenetres
    s'annule. C'est bien plus puissant que deux ecarts-types marginaux — mais
    cela reste optimiste ici, les fenetres n'etant pas independantes (voir le
    module).
    """
    base = resultats[REFERENCE]
    metriques_base = metriques_globales(base["detail"])
    fenetres_base = par_fenetre(base["detail"])

    lignes = []
    for nom, res in resultats.items():
        mesures = metriques_globales(res["detail"])
        ligne = {
            "maille": MAILLE,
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
                "ecart_type_apparie": np.nan, "signal_sur_bruit": np.nan,
                "concluant": False,
                "n_fenetres_gagnees": 0, "n_fenetres_perdues": 0,
                "p_test_de_signe": np.nan,
            })
        else:
            serie = par_fenetre(res["detail"])
            # Negatif = Tweedie fait MIEUX que Poisson.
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

            ligne.update({
                "delta_mae": round(mesures["mae"] - metriques_base["mae"], 4),
                "delta_mae_pct": round(
                    100 * (mesures["mae"] - metriques_base["mae"])
                    / metriques_base["mae"], 2,
                ) if metriques_base["mae"] else np.nan,
                "ecart_type_apparie": round(ecart_type, 4)
                if np.isfinite(ecart_type) else np.nan,
                "signal_sur_bruit": round(signal, 2) if np.isfinite(signal) else signal,
                "concluant": bool(not np.isnan(signal) and signal >= 1.0),
                "n_fenetres_gagnees": int((differences < 0).sum()),
                "n_fenetres_perdues": int((differences > 0).sum()),
                "p_test_de_signe": round(_test_de_signe(differences), 4),
            })
        lignes.append(ligne)

    return pd.DataFrame(lignes)


def tableau_par_fenetre(resultats: dict[str, dict], fenetres: list[Fenetre]) -> pd.DataFrame:
    """Toutes les metriques de chaque objectif, fenetre par fenetre.

    C'est le tableau qui permet de voir si le gain est porte par une periode
    unique — le defaut constate a l'etape 8.5, ou le pli 3 portait presque tout
    l'ecart a lui seul.
    """
    reperes = {f.numero: f for f in fenetres}
    lignes = []
    for nom, res in resultats.items():
        actifs = _actifs(res["detail"])
        for numero, bloc in actifs.groupby("fenetre", observed=True):
            fenetre = reperes[int(numero)]
            lignes.append({
                "fenetre": int(numero),
                "objectif": nom,
                "debut_validation": fenetre.debut_validation.date().isoformat(),
                "fin_validation": fenetre.fin_validation.date().isoformat(),
                "jours_entrainement": fenetre.jours_entrainement,
                **{m: round(float(bloc[m].mean()), 4)
                   for m in METRIQUES if m in bloc.columns},
                "n_produits": int(bloc["produit"].nunique()),
            })
    return pd.DataFrame(lignes).sort_values(["fenetre", "objectif"]).reset_index(drop=True)


def stabilite_temporelle(resultats: dict[str, dict], fenetres: list[Fenetre]) -> pd.DataFrame:
    """Evolution de l'ecart Tweedie - Poisson dans le temps.

    La question n'est pas seulement « Tweedie gagne-t-il en moyenne ? » mais
    « gagne-t-il **regulierement** ? ». Un gain concentre sur une periode est un
    accident de conjoncture ; un gain reparti sur toutes les fenetres est une
    propriete de la loi.

    Le tableau donne, fenetre par fenetre, l'ecart absolu et relatif, son signe,
    et une moyenne mobile sur trois fenetres qui lisse le bruit local.
    """
    reperes = {f.numero: f for f in fenetres}
    base = par_fenetre(resultats[REFERENCE]["detail"])
    candidat = par_fenetre(resultats[CANDIDAT]["detail"])

    table = pd.DataFrame({"mae_poisson": base, "mae_tweedie": candidat}).dropna()
    table.index.name = "fenetre"
    table = table.reset_index()
    table["fenetre"] = table["fenetre"].astype(int)
    table["debut_validation"] = table["fenetre"].map(
        lambda n: reperes[n].debut_validation.date().isoformat()
    )
    table["delta"] = (table["mae_tweedie"] - table["mae_poisson"]).round(4)
    table["delta_pct"] = (
        100 * (table["mae_tweedie"] - table["mae_poisson"]) / table["mae_poisson"]
    ).round(2)
    table["tweedie_gagne"] = table["delta"] < 0
    table["delta_pct_mobile_3"] = (
        table["delta_pct"].rolling(3, min_periods=1).mean().round(2)
    )
    table["mae_poisson"] = table["mae_poisson"].round(4)
    table["mae_tweedie"] = table["mae_tweedie"].round(4)
    return table


def resume_stabilite(stabilite: pd.DataFrame) -> dict:
    """Indicateurs synthetiques de la stabilite du gain.

    ``part_du_gain_fenetre_max`` repond directement au defaut de l'etape 8.5 :
    quelle fraction du gain total une seule fenetre porte-t-elle ? Proche de 1,
    le resultat tient a une periode et ne se generalise pas.
    """
    if stabilite.empty:
        return {}

    deltas = stabilite["delta"]
    gains = deltas[deltas < 0]
    somme_gains = float(gains.sum())
    part_max = (
        float(gains.min() / somme_gains) if len(gains) and somme_gains != 0 else np.nan
    )

    # Le gain se retracte-t-il sur la seconde moitie de la periode ? Les fenetres
    # recentes ressemblent le plus au test : un gain qui s'y effondre est un
    # mauvais presage, meme si la moyenne globale reste favorable.
    milieu = len(stabilite) // 2
    return {
        "n_fenetres": int(len(stabilite)),
        "n_gagnees": int(stabilite["tweedie_gagne"].sum()),
        "n_perdues": int((~stabilite["tweedie_gagne"]).sum()),
        "delta_pct_moyen": round(float(stabilite["delta_pct"].mean()), 2),
        "delta_pct_median": round(float(stabilite["delta_pct"].median()), 2),
        "delta_pct_ecart_type": round(float(stabilite["delta_pct"].std()), 2),
        "delta_pct_min": round(float(stabilite["delta_pct"].min()), 2),
        "delta_pct_max": round(float(stabilite["delta_pct"].max()), 2),
        "part_du_gain_fenetre_max": round(part_max, 3)
        if np.isfinite(part_max) else np.nan,
        "delta_pct_premiere_moitie": round(
            float(stabilite["delta_pct"].iloc[:milieu].mean()), 2
        ) if milieu else np.nan,
        "delta_pct_seconde_moitie": round(
            float(stabilite["delta_pct"].iloc[milieu:].mean()), 2
        ),
    }


def bilan_par_produit(resultats: dict[str, dict]) -> pd.DataFrame:
    """MAE par produit, avec l'ecart a Poisson et le compte de fenetres gagnees.

    Un objectif peut ameliorer la moyenne en degradant la majorite des produits :
    la regle de decision du projet impose de le voir (D-026). Le compte de
    fenetres gagnees par produit ajoute la dimension que l'etape 8.5 n'avait pas.
    """
    base_detail = _actifs(resultats[REFERENCE]["detail"])
    cand_detail = _actifs(resultats[CANDIDAT]["detail"])

    base = par_produit(resultats[REFERENCE]["detail"])
    candidat = par_produit(resultats[CANDIDAT]["detail"])

    # Ecart par (produit, fenetre) : c'est lui qui donne le compte de fenetres.
    apparie = base_detail.merge(
        cand_detail, on=["produit", "fenetre"], suffixes=("_poisson", "_tweedie"),
    )
    apparie["ecart"] = apparie["mae_tweedie"] - apparie["mae_poisson"]
    comptes = apparie.groupby("produit", observed=True)["ecart"].agg(
        fenetres_gagnees=lambda s: int((s < 0).sum()),
        fenetres_evaluees="size",
    )

    lignes = []
    for produit in base.index:
        if produit not in candidat.index:
            continue
        ecart = float(candidat[produit] - base[produit])
        delta_pct = 100 * ecart / base[produit] if base[produit] else np.nan
        lignes.append({
            "maille": MAILLE,
            "produit": produit,
            "mae_poisson": round(float(base[produit]), 4),
            "mae_tweedie": round(float(candidat[produit]), 4),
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
    return pd.DataFrame(lignes).sort_values("mae_poisson", ascending=False).reset_index(drop=True)


# --- Orchestration -------------------------------------------------------------


def mener_backtest(
    config: dict,
    jours_validation: int = JOURS_VALIDATION,
    pas_jours: int = PAS_JOURS,
    jours_train_minimum: int = JOURS_TRAIN_MINIMUM,
) -> dict:
    """Backtesting complet : Poisson contre Tweedie 1.3 a 15 minutes."""
    logger.info("=" * 70)
    logger.info("BACKTESTING GLISSANT — maille %s — %s contre %s", MAILLE, REFERENCE, CANDIDAT)
    logger.info("=" * 70)

    isolation = verifier_isolation(config)
    logger.info("Isolation verifiee : seul l'objectif differe entre les deux variantes.")

    # Le jeu est charge UNE FOIS et partage : memes lignes, memes fenetres, meme
    # denominateur de MASE pour les deux variantes.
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
    for nom, parametres in variantes_objectif().items():
        resultats[nom] = evaluer_objectif(config, travail, fenetres, nom, parametres)

    stabilite = stabilite_temporelle(resultats, fenetres)
    return {
        "resultats": resultats,
        "fenetres": fenetres,
        "geometrie": pd.DataFrame([f.resume() for f in fenetres]),
        "chevauchement": fenetres_se_chevauchent(fenetres),
        "isolation": isolation,
        "synthese": comparer(resultats),
        "par_fenetre": tableau_par_fenetre(resultats, fenetres),
        "par_produit": bilan_par_produit(resultats),
        "stabilite": stabilite,
        "resume_stabilite": resume_stabilite(stabilite),
    }


def ecrire_rapport(bloc: dict) -> None:
    """Redige reports/backtest_objectifs_10.md."""
    morceaux: list[str] = []
    ajouter = morceaux.append

    synthese = bloc["synthese"]
    stabilite = bloc["stabilite"]
    resume = bloc["resume_stabilite"]
    fenetres = bloc["fenetres"]
    candidat = synthese[synthese["objectif"] == CANDIDAT].iloc[0]

    ajouter(f"""# Étape 10 — Backtesting glissant : Poisson contre Tweedie 1,3 à 15 minutes

**Stage PFA Wafacash Maroc — prévision de l'activité MyWafacash multi-produits**

**Question unique** : Tweedie *p* = 1,3 est-il assez robuste pour remplacer
Poisson à la maille 15 minutes ?

L'étape 8.5 avait mesuré un gain de 3,01 % du MAE en faveur de Tweedie 1,3, mais
**non concluant** : rapport signal/bruit apparié de 0,57, et un gain porté
presque entièrement par le pli 3 sur quatre. Quatre plis ne suffisaient pas. Ce
backtesting multiplie les fenêtres d'évaluation pour savoir si le gain survit à
la répétition.

> **Le jeu de test n'a pas été ouvert.** Tout est mesuré sur les 503 jours de
> développement (2025-01-01 → 2026-05-17). Le test 2026-05-18 → 2026-07-27 reste
> scellé : ce module n'appelle jamais `charger_test`, et un garde-fou explicite
> (`_verifier_hors_test`) refuse toute ligne qui atteindrait cette période.

---

## Géométrie — et pourquoi 11 fenêtres et non 14

| Paramètre | Valeur |
|---|---|
| Maille | `15min`, produits servis (`produits_servis`, D-059/D-063) |
| Validation | **{JOURS_VALIDATION} jours** par fenêtre |
| Pas | **{PAS_JOURS} jours** — fenêtres contiguës, **sans chevauchement** |
| Historique minimum | **{JOURS_TRAIN_MINIMUM} jours** avant la première fenêtre |
| Origine d'entraînement | extensible (comme les quatre plis de 8.5) |
| Fenêtres obtenues | **{len(fenetres)}** |

Les trois contraintes visées — 28 jours de validation, pas de fenêtres de
14 jours, environ 14 fenêtres — **ne sont pas simultanément satisfiables** sur
502 jours de développement :

| Configuration | Fenêtres |
|---|---|
| pas 28 j, historique 180 j | 11 |
| pas 28 j, historique 210 j | 10 |
| pas 28 j, historique 252 j | 8 |
| pas 35 j, historique 180 j | 9 |

Atteindre 14 fenêtres imposerait soit un pas inférieur à 28 jours — donc du
chevauchement, explicitement écarté — soit un historique initial d'environ
110 jours, moins de deux cycles saisonniers, ce qui rendrait les premières
fenêtres peu fiables. Les deux contraintes explicites ont été tenues ; le nombre
de fenêtres s'en déduit, et le manque est écrit plutôt que masqué.

**Ce choix sert la question posée.** Onze fenêtres disjointes n'évaluent aucune
ligne deux fois, là où quatorze fenêtres au pas de 14 jours auraient partagé la
moitié de chaque fenêtre avec sa voisine — gonflant le nombre d'observations
sans ajouter d'information.

## Dépendance entre fenêtres — ce qu'il ne faut pas conclure

Les fenêtres de validation sont **disjointes** : aucune ligne évaluée n'est
partagée. Elles ne sont pas indépendantes pour autant.

1. **Historique d'entraînement commun.** L'origine étant extensible, la
   fenêtre {len(fenetres)} s'entraîne sur un jeu qui contient intégralement celui de la
   fenêtre 1. Deux modèles voisins partagent l'essentiel de leur apprentissage :
   leurs erreurs sont corrélées.
2. **Continuité du phénomène.** Deux fenêtres consécutives couvrent des périodes
   voisines, soumises aux mêmes régimes tarifaires et aux mêmes saisonnalités.

**Conséquence à retenir : l'écart-type apparié calculé sur {len(fenetres)} fenêtres
sous-estime l'incertitude réelle, et le rapport signal/bruit qui en découle est
optimiste.** Il est publié parce qu'il reste la meilleure mesure disponible, mais
il ne doit pas être lu comme un test sur {len(fenetres)} observations indépendantes. C'est
pourquoi le rapport publie aussi le **compte de fenêtres gagnées**, un **test de
signe** et une **analyse de stabilité temporelle**, qui résistent mieux à un gain
porté par une seule période.

## Ce qui change, et rien d'autre

| Élément | Valeur |
|---|---|
| Jeu de variables | inchangé, cycliques comprises |
| Hyperparamètres | figés `modele_lgbm` (D-061, D-062) |
| Graine | 42 |
| Périmètre | `produits_servis` (D-059, D-063) |
| Fenêtres | identiques aux deux variantes |
| Arrêt anticipé | `metric: l1`, `early_stopping_rounds` identiques (**D-064**) |
| Métriques | `metrics.py`, inchangé |

Seuls changent `objective` et `tweedie_variance_power`. L'isolation est vérifiée
par programme sur les dictionnaires **réellement transmis à LightGBM** : toute
divergence sur un autre paramètre interrompt l'exécution.

### Pourquoi `metric: l1` — décision D-064

Sous l'arrêt natif de LightGBM, la métrique d'arrêt dépend de l'objectif : la
déviance de Tweedie plafonne tôt et coupe l'apprentissage à quelques dizaines
d'itérations, fabriquant une dégradation apparente qui mesure **la règle d'arrêt
et non la loi**. À l'étape 8.5, Tweedie 1,7 tournait 62 itérations sous l'arrêt
natif contre 1 610 sous `l1`, et son verdict s'inversait entre les deux
protocoles. Les chiffres justificatifs sont dans `reports/objectifs_8.md`.

---

## a) Résultat global
""")

    colonnes = ["objectif", *METRIQUES, "iterations_moyennes", "duree_s"]
    presentes = [c for c in colonnes if c in synthese.columns]
    ajouter(rb._markdown(synthese[presentes]))

    ajouter("\n### Écarts relatifs à Poisson\n")
    ajouter("`delta` négatif = Tweedie fait **mieux** que Poisson.\n")
    colonnes_delta = ["objectif"] + [
        f"delta_{m}_pct" for m in METRIQUES if f"delta_{m}_pct" in synthese.columns
    ]
    ajouter(rb._markdown(synthese[synthese["objectif"] == CANDIDAT][colonnes_delta]))

    ajouter("\n### Comparaison appariée\n")
    colonnes_cmp = [
        "objectif", "mae", "delta_mae", "delta_mae_pct", "ecart_type_apparie",
        "signal_sur_bruit", "concluant", "n_fenetres_gagnees",
        "n_fenetres_perdues", "p_test_de_signe",
    ]
    presentes = [c for c in colonnes_cmp if c in synthese.columns]
    ajouter(rb._markdown(synthese[presentes]))
    ajouter(
        "\n> Rappel : `ecart_type_apparie` et `signal_sur_bruit` supposent des "
        "fenêtres indépendantes, ce qu'elles ne sont pas (historique "
        "d'entraînement commun). Ces deux colonnes sont **optimistes**.\n"
    )

    ajouter("\n## b) Fenêtre par fenêtre\n")
    ajouter(rb._markdown(bloc["par_fenetre"]))

    ajouter("\n## c) Stabilité temporelle du gain\n")
    ajouter(
        "La question n'est pas seulement « Tweedie gagne-t-il en moyenne ? » mais "
        "« gagne-t-il **régulièrement** ? ». Un gain concentré sur une période est "
        "un accident de conjoncture ; un gain réparti est une propriété de la loi.\n"
    )
    ajouter(rb._markdown(stabilite))

    if resume:
        ajouter("\n**Indicateurs de stabilité**\n")
        ajouter(rb._markdown(pd.DataFrame([resume])))
        ajouter(f"""
Lecture des deux indicateurs décisifs :

- **`part_du_gain_fenetre_max` = {resume.get('part_du_gain_fenetre_max')}** — fraction du gain
  total portée par la seule meilleure fenêtre. Proche de 1, le résultat tient à
  une période et ne se généralise pas. C'était le défaut de l'étape 8.5, où le
  pli 3 portait presque tout l'écart.
- **`delta_pct_premiere_moitie` = {resume.get('delta_pct_premiere_moitie')}** contre
  **`delta_pct_seconde_moitie` = {resume.get('delta_pct_seconde_moitie')}** — les fenêtres
  récentes ressemblent le plus au test. Un gain qui s'y effondre est un mauvais
  présage, même si la moyenne globale reste favorable.
""")

    ajouter("\n## d) Par produit\n")
    par_prod = bloc["par_produit"]
    if not par_prod.empty:
        comptes = par_prod["verdict"].value_counts()
        ajouter(
            f"Zone morte de ±{ZONE_MORTE_PCT:.0f} %. "
            f"**{int(comptes.get('ameliore', 0))} amélioré(s), "
            f"{int(comptes.get('egalise', 0))} égalisé(s), "
            f"{int(comptes.get('degrade', 0))} dégradé(s).**\n"
        )
        ajouter(rb._markdown(par_prod))

    ajouter("\n## e) Garde-fous de fuite temporelle\n")
    ajouter(
        "Vérifiés **pour chaque fenêtre et chaque variante**, avant tout "
        "apprentissage. Une violation interrompt l'exécution.\n"
    )
    anteriorite = bloc["resultats"][REFERENCE]["anteriorite"]
    ajouter(
        "1. `max(date entraînement) < min(date validation)` — sur les données "
        "réellement passées au modèle, pas sur les bornes théoriques.\n"
        "2. Aucune ligne n'atteint la période de test.\n"
        "3. Aucune colonne exclue (cible, horodatage, `pred_*`) n'entre dans la "
        "matrice explicative.\n"
    )
    ajouter(rb._markdown(anteriorite))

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
            "nominal. Ce n'est pas une fuite démontrée — le contrôle est nominal, "
            "et le contrat de non-fuite des variables est verrouillé par "
            "`tests/test_features.py` — mais ces variables ne sont pas non plus "
            "*prouvées* sûres ici, et sont listées pour inspection :\n"
        )
        ajouter("\n".join(f"- `{v}`" for v in non_classees))
    else:
        ajouter(
            "\nToutes les variables explicatives sont classées en passé strict "
            "(décalages, fenêtres glissantes) ou calendaires (connues à l'avance).\n"
        )

    ajouter("\n## f) Isolation des deux variantes\n")
    ajouter(
        "Paramètres **réellement transmis à LightGBM**. Seules "
        "`objective` et `tweedie_variance_power` ont le droit de diverger.\n"
    )
    ajouter(rb._markdown(bloc["isolation"]))

    ajouter("\n## g) Géométrie détaillée des fenêtres\n")
    ajouter(rb._markdown(bloc["geometrie"]))
    ajouter(
        f"\nChevauchement entre fenêtres de validation : "
        f"**{'oui' if bloc['chevauchement'] else 'non'}**.\n"
    )

    ajouter(f"""
---

## Reproductibilité

```bash
python -m src.models.run_backtest_objectifs
```

Graine `42`. Exports : `data/processed/backtest_*.csv`.

**Aucune décision n'est appliquée par ce module.** `config.yaml` n'est pas
modifié : l'objectif de production reste `poisson` tant qu'une décision
journalisée n'en dispose pas autrement.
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

    bloc = mener_backtest(config, jours_validation, pas_jours, jours_train_minimum)

    CHEMIN_DETAIL.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(
        [res["detail"] for res in bloc["resultats"].values()], ignore_index=True,
    ).to_csv(CHEMIN_DETAIL, index=False)
    bloc["par_fenetre"].to_csv(CHEMIN_PAR_FENETRE, index=False)
    bloc["synthese"].to_csv(CHEMIN_SYNTHESE, index=False)
    bloc["par_produit"].to_csv(CHEMIN_PAR_PRODUIT, index=False)
    bloc["stabilite"].to_csv(CHEMIN_STABILITE, index=False)
    logger.info("Artefacts ecrits dans data/processed/backtest_*.csv")

    ecrire_rapport(bloc)

    logger.info(
        "Synthese :\n%s",
        bloc["synthese"][[
            "objectif", "mae", "mase", "rmsse", "biais", "delta_mae_pct",
            "signal_sur_bruit", "concluant", "n_fenetres_gagnees",
        ]].to_string(index=False),
    )
    logger.info("Stabilite :\n%s", pd.DataFrame([bloc["resume_stabilite"]]).to_string(index=False))
    return bloc


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-8s %(name)s — %(message)s",
    )
    parser = argparse.ArgumentParser(
        description="Backtesting glissant Poisson / Tweedie 1.3 a 15 minutes (etape 10).",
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
