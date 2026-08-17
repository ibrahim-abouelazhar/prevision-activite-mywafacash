"""Validation de la strategie non-ML de « Retour Cash Express » (Classe 2).

Le tableau consolide retient pour ce produit, a la maille JOUR :

+---------------------------+------------------------------------------------+
| Produit                   | Strategie du tableau consolide                 |
+===========================+================================================+
| ``Retour Cash Express``   | Jour — **MM56 si une valeur est requise**      |
+---------------------------+------------------------------------------------+

Ce module ne cherche pas une meilleure fenetre : il verifie que la strategie
existante est formalisable sans ambiguite, calculable avec les seules donnees
disponibles a l'origine de prevision, et au moins aussi bonne que les baselines
officielles du projet. Le balayage de fenetres est **volontairement absent** —
ce serait une recherche d'hyperparametre, pas une validation.

AUCUN MODELE ML N'EST ENTRAINE ICI, ET LE TEST N'EST JAMAIS OUVERT
------------------------------------------------------------------
Tout le module travaille sur ``decouper_developpement()``. ``charger_test()``
n'est pas importe. Les plis sont ceux de ``generer_plis()``, dates inchangees.

DEUX CONVENTIONS DE MM56 COEXISTENT DANS LE PROJET, ET ELLES DIFFERENT
----------------------------------------------------------------------
C'est le point de formalisation le plus delicat de cette etude.

* ``reports/test_retour_cash_express.md`` definit **B3** comme une *constante par
  pli* : ``mean(train[-56:])``, calculee une fois a l'origine de prevision et
  maintenue plate sur les 56 jours de la fenetre. C'est la convention qui a
  produit les chiffres publies (deviance 1,175 et 1,301 aux plis 3 et 4).
* La convention ``_aligner`` du sous-groupe B (:mod:`validate_subgroup_B`) definit
  une moyenne mobile comme *glissante* : ``shift(1).rolling(56)``, reestimee
  chaque jour.

Les deux sont strictement causales et les deux portent le nom « MM56 ». Elles ne
donnent pas les memes nombres. Le module implemente **les deux**
(:func:`mm56_constante_du_pli` et :func:`mm56_glissante`) et le rapport les
compare, parce que figer une strategie dont la definition est ambigue serait
precisement le defaut que cette validation doit detecter.

CONVENTION GELEE POUR L'EVALUATION FINALE : LA GLISSANTE
---------------------------------------------------------
L'harmonisation de la Classe 2 (``reports/harmonisation_classe2.md``, §13) a
tranche en faveur de la **convention glissante**, :func:`mm56_glissante`, exposee
sous l'alias :data:`MM56_CONVENTION_GELEE`. Les quatre criteres examines
convergent : c'est la convention generale des moyennes mobiles du projet
(``shift`` puis ``rolling``, cf. ``eda/autocorrelation.py`` et
``features/lag_rolling_features.py``), elle est **bit a bit identique** a la MM7
d'``Annulation cash express``, et elle est la seule des deux a rester definie sur
un horizon de test de 71 jours plus long que les plis de 56 jours ou la
convention constante a ete mesuree.

La convention constante n'est pas supprimee : elle reste necessaire pour
reproduire les chiffres publies du rapport TESTER.

LA GRILLE JOURNALIERE EST TROUEE, ET C'EST LE PIEGE PRINCIPAL
-------------------------------------------------------------
Comme pour le sous-groupe B, chaque serie est **reindexee sur la grille
calendaire complete** avant tout decalage, et la cible d'une date absente reste
``NaN`` — jamais 0 : un jour absent du jeu de variables est un jour *inconnu*,
pas un jour sans activite.

LE CONTRAT TEMPOREL
-------------------
Toute statistique servant a prevoir la date ``t`` n'utilise que des observations
de date ``<= t - 1``. :func:`verifier_contrat_temporel` du module du sous-groupe
B est reutilise tel quel, plutot que reecrit : c'est le meme contrat.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.evaluation import metrics
from src.models import baseline, data_preparation as prep
from src.models.validate_subgroup_B import (
    calculer_baselines_jour,
    decrire_serie,
    serie_journaliere,
    verifier_contrat_temporel,
)

logger = logging.getLogger(__name__)

PRODUIT = "Retour Cash Express"

# Fenetre de la moyenne mobile decidee par le projet pour ce produit
# (tableau consolide ; reports/test_retour_cash_express.md, baseline B3).
# Elle n'est PAS un hyperparametre a rechercher ici.
FENETRE_MM = 56

__all__ = [
    "PRODUIT",
    "FENETRE_MM",
    "MM56_CONVENTION_GELEE",
    "serie_journaliere",
    "decrire_serie",
    "verifier_contrat_temporel",
    "calculer_baselines_jour",
    "mm56_constante_du_pli",
    "mm56_glissante",
    "previsions_constantes_par_pli",
    "verifier_insensibilite_au_futur",
    "backtester",
    "comparer_a_la_reference",
    "profil_hebdomadaire",
    "acf_journaliere",
    "acf_detendue",
    "segmenter_erreurs",
]


# --- Les deux conventions de MM56 ---------------------------------------------


def mm56_constante_du_pli(train: pd.Series, fenetre: int = FENETRE_MM) -> float:
    """Convention **B3** : moyenne des ``fenetre`` derniers jours de l'entrainement.

    Formellement, pour une origine de prevision ``T`` (dernier jour du train) :

    .. math::

       \\hat{y}(t) = \\frac{1}{k} \\sum_{i=0}^{k-1} y(T - i)
       \\quad \\text{pour tout } t > T

    La prevision est une **constante** maintenue plate sur toute la fenetre de
    validation. C'est la convention qui a produit les chiffres publies au §5 de
    ``reports/test_retour_cash_express.md``.

    Les jours inconnus sont ecartes avant le calcul : la moyenne porte sur les
    valeurs **connues** des 56 dernieres dates calendaires. Sur ce produit la
    grille est contigue, donc la distinction est sans effet — mais la laisser
    implicite exposerait a un ``NaN`` propage silencieusement.

    Returns
    -------
    float
        ``nan`` si aucune valeur connue dans la fenetre.
    """
    fenetre_recente = train.iloc[-fenetre:].dropna()
    if fenetre_recente.empty:
        return float("nan")
    return float(fenetre_recente.mean())


def mm56_glissante(serie: pd.Series, fenetre: int = FENETRE_MM) -> pd.Series:
    """Convention **glissante** : moyenne mobile reestimee chaque jour.

    Formellement, pour une prevision de la date ``t`` :

    .. math::

       \\hat{y}(t) = \\frac{1}{k} \\sum_{i=1}^{k} y(t - i)

    Le ``shift(1)`` precede le ``rolling`` : la fenetre s'arrete a ``t-1`` et la
    valeur predite n'entre jamais dans sa propre moyenne. ``min_periods=fenetre``
    rend la prevision indefinie tant que les ``k`` jours ne sont pas tous connus,
    au demarrage comme apres un trou — meme convention que ``regle_moyenne_mobile``
    du sous-groupe B.

    .. warning::

       Cette convention n'est **pas** celle qui a produit les chiffres publies.
       Elle est implementee pour que le rapport puisse mesurer l'ecart entre les
       deux lectures possibles de « MM56 », pas pour la substituer a l'autre.
    """
    return serie.shift(1).rolling(fenetre, min_periods=fenetre).mean()


# Convention gelee pour l'evaluation finale — voir l'en-tete de module.
# L'alias est un point d'entree unique : le pipeline final appelle celui-ci, pas
# l'une ou l'autre implementation, de sorte qu'un changement de convention soit
# un changement de ligne visible et non un choix implicite au point d'appel.
MM56_CONVENTION_GELEE = mm56_glissante


def previsions_constantes_par_pli(
    serie: pd.Series, plis: list[prep.Pli], fenetre: int = FENETRE_MM
) -> pd.Series:
    """Serie de previsions issue de la convention constante, pli par pli.

    Chaque fenetre de validation recoit la constante calculee sur **son propre**
    entrainement : la fenetre de 56 jours est donc reconstruite a chaque origine,
    comme l'exige le protocole de backtesting. Les dates hors validation restent
    ``NaN``.

    C'est la difference essentielle avec la convention glissante, qui se calcule
    une fois sur toute la serie : ici, la prevision d'une meme date depend du pli
    qui l'evalue, et deux plis ne peuvent pas se recouvrir.
    """
    resultat = pd.Series(np.nan, index=serie.index, dtype="float64")
    for pli in plis:
        train = serie.loc[pli.debut_entrainement : pli.fin_entrainement]
        constante = mm56_constante_du_pli(train, fenetre)
        resultat.loc[pli.debut_validation : pli.fin_validation] = constante
    return resultat


# --- Backtesting sur les plis officiels ---------------------------------------


def _denominateur_du_pli(serie: pd.Series, config: dict, pli: prep.Pli) -> dict:
    """Denominateur du MASE : MAE du naif saisonnier **sur l'entrainement du pli**.

    Convention officielle du module de metriques, identique a celle du
    sous-groupe B : le denominateur se calcule sur l'entrainement, jamais sur la
    fenetre evaluee.
    """
    periode = int(config["metriques"]["periode_saisonniere"]["jour"])
    seuil = float(config["metriques"]["seuil_denominateur_instable"])
    train = serie.loc[pli.debut_entrainement : pli.fin_entrainement]
    naif = baseline.prediction_naif_saisonnier(train, periode)
    return metrics.denominateur_mase(train, naif, seuil)


def backtester(
    serie: pd.Series,
    config: dict,
    plis: list[prep.Pli],
    fenetre: int = FENETRE_MM,
) -> pd.DataFrame:
    """Evalue les deux conventions de MM56 et toutes les baselines, pli par pli.

    Pour chaque pli : le train est le seul passe disponible, la constante MM56 y
    est recalculee, la validation est predite, les metriques officielles sont
    calculees et comparees aux baselines. Aucun pli n'est modifie, aucune
    observation de validation n'entre dans une prevision.

    L'alpha du lissage exponentiel est reajuste sur l'entrainement de chaque pli —
    un alpha ajuste sur la periode evaluee serait une fuite.

    Returns
    -------
    pandas.DataFrame
        Une ligne par (pli, methode), avec les metriques officielles.
    """
    parametres = config["baselines"]["lissage_exponentiel"]
    alphas = [float(a) for a in parametres["alphas"]]
    critere = str(parametres.get("critere_ajustement", "rmse"))

    glissante = mm56_glissante(serie, fenetre)
    constantes = previsions_constantes_par_pli(serie, plis, fenetre)

    lignes = []
    for pli in plis:
        train = serie.loc[pli.debut_entrainement : pli.fin_entrainement]
        diagnostic = _denominateur_du_pli(serie, config, pli)

        alpha, _ = baseline.ajuster_alpha(train, alphas, critere)
        previsions = calculer_baselines_jour(serie, config, alpha=alpha)
        previsions["mm56"] = constantes
        previsions["mm56_glissante"] = glissante

        reel = serie.loc[pli.debut_validation : pli.fin_validation]
        for methode in previsions.columns:
            prevu = previsions[methode].loc[pli.debut_validation : pli.fin_validation]
            mesures = metrics.evaluer(
                reel,
                prevu,
                denominateur=diagnostic["denominateur"],
                statut_denominateur=diagnostic["statut"],
                config=config,
            )
            volume_reel = float(reel.dropna().sum())
            aligne = pd.concat([reel, prevu], axis=1).dropna()
            lignes.append({
                "pli": pli.numero,
                "methode": methode,
                "alpha_lissage": alpha if methode == "lissage_exponentiel" else np.nan,
                "ratio_volume": (
                    float(aligne.iloc[:, 1].sum()) / volume_reel
                    if volume_reel > 0 else np.nan
                ),
                **mesures,
            })

    return pd.DataFrame(lignes)


def comparer_a_la_reference(
    resultats: pd.DataFrame,
    nom_strategie: str = "mm56",
    reference: str = "moyenne_mobile_4s",
) -> pd.DataFrame:
    """Gain relatif de la strategie contre une baseline, pli par pli.

    La reference par defaut est la **moyenne mobile 4 semaines** : c'est la barre
    metier du projet, la meme que celle utilisee pour le sous-groupe B. Comparer
    les trois produits de Classe 2 exige la meme reference partout.
    """
    pivot = resultats.pivot(index="pli", columns="methode", values="mae")
    if nom_strategie not in pivot.columns or reference not in pivot.columns:
        manquantes = {nom_strategie, reference} - set(pivot.columns)
        raise KeyError(f"Methode absente des resultats : {sorted(manquantes)}")

    return pd.DataFrame({
        "pli": pivot.index,
        "mae_strategie": pivot[nom_strategie].to_numpy(),
        "mae_reference": pivot[reference].to_numpy(),
        "gain": [
            metrics.gain_relatif(r, m)
            for r, m in zip(pivot[reference], pivot[nom_strategie], strict=True)
        ],
    }).assign(gagne=lambda t: t["gain"] > 0)


# --- Controle anti-fuite propre a la convention constante ---------------------


def verifier_insensibilite_au_futur(
    serie: pd.Series, plis: list[prep.Pli], fenetre: int = FENETRE_MM
) -> pd.DataFrame:
    """Verifie que la constante d'un pli ne depend pas de ce qui suit son origine.

    .. warning::

       **Le controle naif donne un faux positif ici, et il faut comprendre
       pourquoi.** Perturber la validation du pli 3 puis recalculer *toutes* les
       previsions fait bouger celles du **pli 4** — de la totalite de la
       perturbation. Ce n'est pas une fuite : les plis sont a fenetre extensible,
       donc la validation du pli 3 (2026-01-26 → 2026-03-22) appartient au
       **train** du pli 4. Un train doit reagir a ses propres observations.

    Le controle correct est donc mene **pli par pli** : on perturbe tout ce qui
    est posterieur a l'origine de prevision du pli, et on verifie que la constante
    calculee sur son train est inchangee. C'est la formulation exacte du contrat
    temporel pour une prevision a origine fixe.

    Returns
    -------
    pandas.DataFrame
        Une ligne par pli : constante de reference, constante apres perturbation
        du futur, et ecart absolu (qui doit valoir 0).
    """
    lignes = []
    for pli in plis:
        train = serie.loc[pli.debut_entrainement : pli.fin_entrainement]
        reference = mm56_constante_du_pli(train, fenetre)

        perturbee = serie.copy()
        perturbee.loc[pli.debut_validation :] += 1000.0
        train_perturbe = perturbee.loc[pli.debut_entrainement : pli.fin_entrainement]
        obtenu = mm56_constante_du_pli(train_perturbe, fenetre)

        lignes.append({
            "pli": pli.numero,
            "constante": reference,
            "constante_futur_perturbe": obtenu,
            "ecart": abs(reference - obtenu),
        })
    return pd.DataFrame(lignes)


# --- Analyses descriptives : saisonnalite, robustesse -------------------------


def profil_hebdomadaire(serie: pd.Series) -> pd.DataFrame:
    """Moyenne, part de jours actifs et volume par jour de semaine."""
    connue = serie.dropna()
    table = pd.DataFrame({
        "valeur": connue,
        "jour_semaine": connue.index.dayofweek,
    })
    return (
        table.groupby("jour_semaine")["valeur"]
        .agg(
            n="count",
            moyenne="mean",
            volume="sum",
            part_active=lambda s: float((s > 0).mean()),
        )
        .reset_index()
    )


def acf_journaliere(serie: pd.Series, lags: list[int]) -> pd.DataFrame:
    """Autocorrelation brute a la maille jour, avec le nombre de paires.

    Le nombre de paires est rapporte parce qu'il est decisif sur une serie creuse :
    une correlation calculee sur quelques dizaines de paires informatives n'a pas
    le meme statut qu'une correlation sur plusieurs centaines.
    """
    lignes = []
    for lag in lags:
        paires = pd.concat([serie, serie.shift(lag)], axis=1).dropna()
        if len(paires) < 3:
            lignes.append({"lag": lag, "acf": np.nan, "n_paires": len(paires)})
            continue
        lignes.append({
            "lag": lag,
            "acf": float(paires.iloc[:, 0].corr(paires.iloc[:, 1])),
            "n_paires": int(len(paires)),
        })
    return pd.DataFrame(lignes)


def acf_detendue(
    serie: pd.Series, lags: list[int], fenetre_niveau: int = 28
) -> pd.DataFrame:
    """ACF du residu ``y - moyenne glissante passee``, pour retirer la tendance.

    Une serie dont le niveau triple produit mecaniquement de l'autocorrelation
    positive a **tous** les lags. Retirer le niveau local est le seul moyen de
    distinguer une memoire reelle d'un artefact de tendance — c'est la
    demonstration centrale du §8 de ``reports/analyse_retour_cash_express.md``,
    reproduite ici pour verifier qu'elle tient sur le perimetre de validation.
    """
    niveau = serie.shift(1).rolling(fenetre_niveau, min_periods=fenetre_niveau).mean()
    return acf_journaliere((serie - niveau).dropna(), lags)


def segmenter_erreurs(
    reel: pd.Series, prevu: pd.Series, seuil_pic: float
) -> pd.DataFrame:
    """Erreur et biais separes entre jours de pic, jours actifs ordinaires et zeros.

    Le decoupage repond a la question de robustesse : une methode de niveau ne
    peut pas anticiper un depassement, et il faut savoir ce que cela coute
    separement de son comportement en regime ordinaire.

    ``seuil_pic`` doit etre estime sur un **entrainement**, jamais sur la fenetre
    evaluee.
    """
    paires = pd.concat([reel.rename("reel"), prevu.rename("prevu")], axis=1).dropna()
    if paires.empty:
        return pd.DataFrame(columns=["segment", "n", "mae", "biais", "volume_reel"])

    segment = pd.Series("actif ordinaire", index=paires.index)
    segment[paires["reel"] == 0] = "jour a zero"
    segment[paires["reel"] > seuil_pic] = "pic"

    erreur = paires["prevu"] - paires["reel"]
    return (
        pd.DataFrame({
            "segment": segment,
            "abs_erreur": erreur.abs(),
            "erreur": erreur,
            "reel": paires["reel"],
        })
        .groupby("segment")
        .agg(
            n=("erreur", "size"),
            mae=("abs_erreur", "mean"),
            biais=("erreur", "mean"),
            volume_reel=("reel", "sum"),
        )
        .reset_index()
    )
