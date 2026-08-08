"""Metriques d'evaluation des previsions (sous-etape 6a.3).

C'est le module le plus consomme du projet : baselines, modele principal,
interpretabilite et backtesting le traversent tous. Toute erreur ici contamine
l'ensemble des resultats publies, et ne se manifeste par aucun symptome.

CINQ REGLES IMPERATIVES
-----------------------
1. **Le denominateur du MASE se calcule sur l'ENTRAINEMENT**, produit par
   produit, jamais sur la periode evaluee. C'est la definition standard et la
   plus stable : sur un produit creux, une fenetre d'evaluation courte peut
   produire un denominateur nul et faire diverger la metrique sans que le modele
   y soit pour rien.

2. **Bascule CONDITIONNELLE vers la deviance de Poisson.** La condition se teste
   produit par produit, elle ne s'approxime pas par la maille : neuf produits de
   la maille jour sont concernes, dix-neuf autres conservent le MASE. Le tableau
   de sortie porte une colonne ``metrique_principale`` qui nomme celle
   effectivement retenue, et un indicateur ``bascule_fallback``.

3. **Les creneaux masques (``pd.NA``) sont EXCLUS du calcul**, jamais traites
   comme des zeros. Les compter comme zeros reviendrait a noter le modele sur des
   valeurs qu'on ne connait pas. La part exclue est rapportee, globalement et par
   produit : un masque trop large embellirait mecaniquement les scores en
   retirant du denominateur les periodes difficiles.

4. **Jamais un chiffre global unique.** La sortie elementaire est un tableau par
   produit. Les agregations viennent ensuite, en DEUX versions — moyenne non
   ponderee (performance methodologique) et moyenne ponderee par le volume
   (performance metier, ou le produit batch pese 24 % a lui seul).

5. **Le gain relatif est le seul chiffre comparable d'une maille a l'autre.** Un
   MAE horaire est mecaniquement plus grand qu'un MAE a 15 minutes ; les comparer
   mesurerait la maille, pas le modele.

METRIQUE ECARTEE
----------------
Le **SMAPE n'est pas implemente**, et ne doit pas l'etre : il est indefini quand
prevu et reel sont tous deux nuls, et sature a 200 % des que l'un des deux l'est.
Mesure en 4.10 : indefini sur 20 % des points a 15 minutes et 42 % a l'heure.
Le MAPE est ecarte pour la meme raison.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Plancher applique aux previsions avant le calcul de la deviance de Poisson.
# La deviance fait intervenir log(prevu) : une prevision nulle la rendrait
# infinie. Le plancher est numerique, il ne modifie aucune autre metrique.
PLANCHER_DEVIANCE = 1e-9


# --- Metriques elementaires ---------------------------------------------------


def _aligner(reel: pd.Series | np.ndarray, prevu: pd.Series | np.ndarray) -> tuple:
    """Aligne deux series et retire les paires inexploitables.

    Sont retires : les creneaux dont la CIBLE est inconnue (``pd.NA``, issu du
    masque d'anomalie) et ceux dont la PREVISION est indefinie (montee en charge
    de la baseline). Les deux exclusions sont comptees separement — elles n'ont
    pas la meme signification et ne se corrigent pas de la meme facon.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray, dict]
        Le reel, le prevu, et le rapport d'exclusion.
    """
    reel = pd.Series(reel).astype("Float64").to_numpy(dtype="float64", na_value=np.nan)
    prevu = pd.Series(prevu).astype("Float64").to_numpy(dtype="float64", na_value=np.nan)

    total = len(reel)
    cible_inconnue = np.isnan(reel)
    prevision_indefinie = np.isnan(prevu) & ~cible_inconnue
    garde = ~cible_inconnue & ~prevision_indefinie

    rapport = {
        "n_total": total,
        "n_evalues": int(garde.sum()),
        "n_cible_masquee": int(cible_inconnue.sum()),
        "n_prevision_indefinie": int(prevision_indefinie.sum()),
        "part_masquee_pct": round(100 * float(cible_inconnue.mean()), 4) if total else 0.0,
    }
    return reel[garde], prevu[garde], rapport


def mae(reel: np.ndarray, prevu: np.ndarray) -> float:
    """Erreur absolue moyenne. Interpretable en nombre de transactions."""
    return float(np.mean(np.abs(prevu - reel))) if len(reel) else np.nan


def rmse(reel: np.ndarray, prevu: np.ndarray) -> float:
    """Racine de l'erreur quadratique moyenne. Vise la moyenne conditionnelle."""
    return float(np.sqrt(np.mean((prevu - reel) ** 2))) if len(reel) else np.nan


def biais(reel: np.ndarray, prevu: np.ndarray) -> float:
    """Erreur moyenne **signee** — positive si le modele surestime.

    Elle n'est pas absolue, et c'est tout son interet : un modele qui
    sous-estime systematiquement les pics est inutilisable pour un objectif de
    dimensionnement, malgre un bon MAE. Un biais nul ne garantit rien de plus
    qu'une compensation entre sur- et sous-estimations.
    """
    return float(np.mean(prevu - reel)) if len(reel) else np.nan


def deviance_poisson(reel: np.ndarray, prevu: np.ndarray) -> float:
    """Deviance de Poisson moyenne : ``2 * (y*log(y/mu) - (y - mu))``.

    Definie en zero — la limite ``y*log(y)`` vaut 0 quand ``y`` tend vers 0 — et
    coherente avec l'objectif d'entrainement. C'est la metrique de secours quand
    le denominateur du MASE degenere.
    """
    if not len(reel):
        return np.nan
    mu = np.maximum(prevu, PLANCHER_DEVIANCE)
    # np.where evaluerait les DEUX branches et inonderait la sortie d'avertissements
    # log(0) : le terme est calcule par masque booleen sur les seuls y > 0.
    terme = np.zeros_like(reel, dtype="float64")
    positifs = reel > 0
    terme[positifs] = reel[positifs] * np.log(reel[positifs] / mu[positifs])
    return float(np.mean(2 * (terme - (reel - mu))))


# --- Denominateur du MASE -----------------------------------------------------


def denominateur_mase(
    serie_entrainement: pd.Series,
    naif_saisonnier: pd.Series,
    seuil_instable: float,
) -> dict:
    """Denominateur du MASE : MAE du naif saisonnier SUR L'ENTRAINEMENT.

    .. warning::

       ``naif_saisonnier`` doit etre **deja aligne sur l'horodatage**, pas
       obtenu par un ``shift`` positionnel. Le jeu de variables n'est pas une
       grille complete, et un decalage positionnel y designerait la mauvaise
       periode de reference — le denominateur, donc tous les MASE publies,
       seraient faux sans qu'aucune erreur ne se leve.
       Voir :func:`src.models.baseline.decalage_temporel`.

    Trois statuts possibles :

    * ``non calculable`` — moins d'une paire exploitable ;
    * ``instable`` — denominateur strictement positif mais inferieur au seuil.
      Une erreur de baseline aussi faible rend le rapport hypersensible : sur le
      produit le plus extreme le denominateur vaut 0,0036, et une erreur absolue
      de 1 transaction donnerait un MASE de 279 ;
    * ``exploitable``.

    Parameters
    ----------
    serie_entrainement : pandas.Series
        Cible sur la periode d'entrainement.
    naif_saisonnier : pandas.Series
        Prevision du naif saisonnier sur les MEMES lignes.
    seuil_instable : float
        Vient de ``metriques.seuil_denominateur_instable``.
    """
    valeurs = pd.Series(serie_entrainement).astype("Float64").reset_index(drop=True)
    naif = pd.Series(naif_saisonnier).astype("Float64").reset_index(drop=True)
    ecarts = (valeurs - naif).abs().dropna()
    if ecarts.empty:
        return {"denominateur": np.nan, "statut": "non calculable", "n": 0}

    valeur = float(ecarts.mean())
    if valeur <= 0:
        statut = "nul"
    elif valeur < seuil_instable:
        statut = "instable"
    else:
        statut = "exploitable"
    return {"denominateur": round(valeur, 6), "statut": statut, "n": len(ecarts)}


def bascule_vers_fallback(statut: str) -> bool:
    """Le statut du denominateur declenche-t-il la metrique de secours ?

    La condition porte sur le denominateur, **jamais sur la maille**.
    """
    return statut in {"nul", "instable", "non calculable"}


# --- Evaluation d'un couple (reel, prevu) -------------------------------------


def evaluer(
    reel: pd.Series | np.ndarray,
    prevu: pd.Series | np.ndarray,
    denominateur: float | None = None,
    statut_denominateur: str = "exploitable",
    config: dict | None = None,
) -> dict:
    """Toutes les metriques d'un couple (reel, prevu), avec la bascule.

    Returns
    -------
    dict
        MAE, RMSE, biais, deviance de Poisson, MASE et RMSSE si le denominateur
        le permet, le nom de la metrique principale effectivement retenue, sa
        valeur, et le rapport d'exclusion.
    """
    reel_net, prevu_net, rapport = _aligner(reel, prevu)

    mesures: dict = {
        **rapport,
        "mae": mae(reel_net, prevu_net),
        "rmse": rmse(reel_net, prevu_net),
        "biais": biais(reel_net, prevu_net),
        "deviance_poisson": deviance_poisson(reel_net, prevu_net),
        "volume_reel": float(np.sum(reel_net)) if len(reel_net) else 0.0,
    }

    fallback = bascule_vers_fallback(statut_denominateur)
    exploitable = denominateur is not None and not fallback and denominateur > 0
    mesures["mase"] = mesures["mae"] / denominateur if exploitable else np.nan
    mesures["rmsse"] = mesures["rmse"] / denominateur if exploitable else np.nan

    nom_principale = (config or {}).get("metriques", {}).get("principale", "mase")
    nom_fallback = (config or {}).get("metriques", {}).get("fallback", "deviance_poisson")
    mesures["bascule_fallback"] = bool(fallback or not exploitable)
    mesures["statut_denominateur"] = statut_denominateur
    mesures["denominateur_mase"] = denominateur
    mesures["metrique_principale"] = nom_fallback if mesures["bascule_fallback"] else nom_principale
    mesures["valeur_principale"] = mesures[mesures["metrique_principale"]]
    return mesures


def evaluer_par_produit(
    validation: pd.DataFrame,
    entrainement: pd.DataFrame,
    colonne_prevision: str,
    config: dict,
    maille: str,
    colonne_cible: str = "nb_transactions",
    colonne_naif: str = "pred_naif_saisonnier",
) -> pd.DataFrame:
    """Tableau d'evaluation, **une ligne par produit**.

    Le denominateur du MASE de chaque produit est calcule sur ``entrainement``,
    la performance sur ``validation``. Les deux jeux sont donc tous les deux
    necessaires : evaluer sur la seule fenetre de validation reviendrait a
    changer de denominateur a chaque pli, et les MASE ne seraient plus
    comparables entre plis.

    ``colonne_naif`` doit porter le naif saisonnier **aligne sur l'horodatage**,
    produit par :func:`src.models.baseline.calculer_baselines`.
    """
    seuil = float(config["metriques"]["seuil_denominateur_instable"])

    lignes = []
    entrainement_par_produit = dict(list(entrainement.groupby("produit", observed=True)))
    for produit, bloc in validation.groupby("produit", observed=True):
        bloc_entrainement = entrainement_par_produit.get(produit)
        if bloc_entrainement is None or bloc_entrainement.empty:
            diagnostic = {"denominateur": np.nan, "statut": "non calculable", "n": 0}
        elif colonne_naif not in bloc_entrainement.columns:
            raise KeyError(
                f"Colonne du naif saisonnier absente : {colonne_naif!r}. Le "
                "denominateur du MASE exige un naif ALIGNE SUR L'HORODATAGE ; il "
                "n'est pas recalcule ici par un shift positionnel, qui serait faux "
                "sur une grille trouee."
            )
        else:
            diagnostic = denominateur_mase(
                bloc_entrainement[colonne_cible], bloc_entrainement[colonne_naif], seuil
            )

        mesures = evaluer(
            bloc[colonne_cible],
            bloc[colonne_prevision],
            denominateur=diagnostic["denominateur"],
            statut_denominateur=diagnostic["statut"],
            config=config,
        )
        # Un produit sans aucune transaction en validation est predit
        # parfaitement par le predicteur zero : il est MARQUE, pas exclu.
        mesures["actif_en_validation"] = mesures["volume_reel"] > 0
        lignes.append({"produit": str(produit), **mesures})

    return pd.DataFrame(lignes)


# --- Agregations et gain ------------------------------------------------------


def agreger(tableau: pd.DataFrame, colonnes: list[str] | None = None) -> pd.DataFrame:
    """Agrege un tableau par produit, en DEUX versions.

    * ``non_ponderee`` — chaque produit compte pour un : performance
      **methodologique**, elle dit si la methode marche sur des series variees ;
    * ``ponderee_volume`` — chaque produit compte pour son volume : performance
      **metier**, ou le produit batch pese 24 % a lui seul.

    Les deux sont fournies parce qu'elles ne disent pas la meme chose, et qu'une
    seule des deux serait toujours l'argument le plus flatteur.
    """
    colonnes = colonnes or ["mae", "rmse", "biais", "deviance_poisson", "mase", "rmsse"]
    presentes = [c for c in colonnes if c in tableau.columns]
    poids = tableau["volume_reel"].fillna(0)

    lignes = [{"agregation": "non_ponderee", **{c: tableau[c].mean() for c in presentes}}]
    if poids.sum() > 0:
        ponderee = {}
        for colonne in presentes:
            valides = tableau[colonne].notna()
            somme_poids = poids[valides].sum()
            ponderee[colonne] = (
                float((tableau.loc[valides, colonne] * poids[valides]).sum() / somme_poids)
                if somme_poids > 0
                else np.nan
            )
        lignes.append({"agregation": "ponderee_volume", **ponderee})
    return pd.DataFrame(lignes)


def gain_relatif(erreur_reference: float, erreur_modele: float) -> float:
    """``(erreur_reference - erreur_modele) / erreur_reference``.

    Sans dimension, donc **le seul chiffre comparable d'une maille a l'autre**.
    Positif, le modele fait mieux que la reference. Il repond a la question que
    pose reellement le metier : de combien reduit-on l'erreur par rapport a
    l'outil actuel ?

    Retourne ``NaN`` si la reference est nulle ou indefinie : un gain relatif a
    une erreur nulle n'a pas de sens, et le forcer a 0 ou a 1 mentirait.
    """
    if erreur_reference is None or not np.isfinite(erreur_reference) or erreur_reference == 0:
        return np.nan
    if erreur_modele is None or not np.isfinite(erreur_modele):
        return np.nan
    return float((erreur_reference - erreur_modele) / erreur_reference)


# --- Ventilations de diagnostic -----------------------------------------------


def ventiler(
    df: pd.DataFrame,
    colonne_prevision: str,
    par: str | list[str],
    colonne_cible: str = "nb_transactions",
) -> pd.DataFrame:
    """Erreur ventilee par un ou plusieurs axes.

    Un bon score global peut masquer un echec sur le pic de milieu
    d'apres-midi — precisement ce que le metier observe. Ces ventilations sont
    obligatoires au niveau 3 du protocole d'evaluation.

    Parameters
    ----------
    par : str or list of str
        Colonne(s) de ventilation : ``"heure"``, ``"creneau"``,
        ``"jour_semaine"``... Une liste de deux axes produit la table longue
        d'une carte de chaleur — par exemple creneau x jour de semaine, qui
        localise **quand** la reference se trompe, et non seulement de combien.
    """
    axes = [par] if isinstance(par, str) else list(par)
    absentes = [axe for axe in axes if axe not in df.columns]
    if absentes:
        raise KeyError(
            f"Colonne de ventilation absente : {absentes}. "
            f"Colonnes disponibles : {sorted(df.columns)[:20]}..."
        )

    lignes = []
    for valeurs, bloc in df.groupby(axes, observed=True):
        valeurs = valeurs if isinstance(valeurs, tuple) else (valeurs,)
        reel_net, prevu_net, rapport = _aligner(bloc[colonne_cible], bloc[colonne_prevision])
        lignes.append({
            **dict(zip(axes, valeurs, strict=True)),
            "n_evalues": rapport["n_evalues"],
            "mae": mae(reel_net, prevu_net),
            "biais": biais(reel_net, prevu_net),
            "volume_reel": float(np.sum(reel_net)) if len(reel_net) else 0.0,
        })
    return pd.DataFrame(lignes).sort_values(axes).reset_index(drop=True)
