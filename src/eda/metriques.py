"""Validation empirique de la metrique d'evaluation (plan de travail 4.10).

Le CDC section 5.5 retient le **MASE** en metrique principale. Cette sous-etape
doit **verifier que ce choix tient sur les donnees**, et non le confirmer par
principe.

Le point de fragilite du MASE
-----------------------------
Son denominateur est l'erreur absolue moyenne de la baseline naive saisonniere.
Sur une serie tres creuse, ou la valeur du cycle precedent est presque toujours
egale a la valeur courante (zero contre zero), cette erreur tend vers zero : le
MASE explose ou devient indefini. Ce module compte combien de produits sont dans
ce cas — c'est ce chiffre qui decide.

Aucune metrique n'est calculee sur un modele : uniquement sur les deux baselines
de reference, ce qui suffit a diagnostiquer le comportement des metriques.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Periode saisonniere de la baseline naive, par maille de prevision.
PERIODE_SAISONNIERE = {"15min": 672, "heure": 168, "jour": 7}

# Nombre de cycles hebdomadaires de la moyenne mobile metier.
CYCLES_MOYENNE_MOBILE = 4

# En deca de ce denominateur, le MASE est considere instable : une erreur de
# baseline aussi faible rend le rapport hypersensible au moindre ecart.
SEUIL_DENOMINATEUR_INSTABLE = 0.10


def baseline_naive_saisonniere(serie: pd.Series, periode: int) -> pd.Series:
    """Valeur de la meme periode du cycle precedent. C'est la barre TECHNIQUE."""
    return serie.shift(periode)


def baseline_moyenne_mobile(
    serie: pd.Series, periode: int, cycles: int = CYCLES_MOYENNE_MOBILE
) -> pd.Series:
    """Moyenne des ``cycles`` derniers memes creneaux du meme jour de semaine.

    C'est la barre **METIER** : l'outil de pilotage interne de Wafacash affiche
    deja une moyenne mobile 4 semaines, et c'est elle que le modele doit battre
    pour justifier son existence (CDC section 1).

    Calculee sur du passe STRICT : la valeur a l'instant t n'entre jamais dans sa
    propre moyenne. ``shift(periode)`` place la fenetre sur les cycles anterieurs,
    puis ``rolling`` remonte les cycles un a un.
    """
    decale = serie.shift(periode)
    return (
        decale.rolling(window=cycles * periode, min_periods=1)
        .apply(lambda f: np.nanmean(f[::-periode]), raw=True)
    )


def baseline_moyenne_mobile_rapide(
    serie: pd.Series, periode: int, cycles: int = CYCLES_MOYENNE_MOBILE
) -> pd.Series:
    """Version vectorisee de :func:`baseline_moyenne_mobile`.

    Moyenne des valeurs a t-periode, t-2*periode, ... t-cycles*periode. Le
    resultat est identique, sans le cout d'un ``rolling.apply`` sur des series de
    55 000 points.
    """
    decales = [serie.shift(periode * (k + 1)) for k in range(cycles)]
    empile = pd.concat(decales, axis=1)
    return empile.mean(axis=1, skipna=True)


def _erreurs(reel: np.ndarray, prevu: np.ndarray) -> dict:
    """Metriques elementaires sur un couple (reel, prevu) deja aligne et nettoye."""
    erreur = prevu - reel
    absolue = np.abs(erreur)
    return {
        "n": len(reel),
        "mae": float(np.mean(absolue)),
        "rmse": float(np.sqrt(np.mean(erreur**2))),
        "biais": float(np.mean(erreur)),
        "biais_relatif_pct": (
            float(100 * np.mean(erreur) / np.mean(reel)) if np.mean(reel) > 0 else np.nan
        ),
    }


def smape(reel: np.ndarray, prevu: np.ndarray) -> tuple[float, float]:
    """SMAPE et part de points ou il est INDEFINI.

    Le SMAPE vaut ``200 * |p - r| / (|p| + |r|)``. Quand reel et prevu valent
    tous deux zero, le denominateur est nul et la valeur est indefinie ; quand
    l'un des deux seulement est nul, elle sature a 200 %. Sur une cible a 48 % de
    zeros, ces deux cas dominent — d'ou l'interet de compter leur frequence
    plutot que de rapporter une moyenne trompeuse.
    """
    denominateur = np.abs(prevu) + np.abs(reel)
    indefinis = denominateur == 0
    part_indefinis = float(np.mean(indefinis))

    valides = ~indefinis
    if not valides.any():
        return np.nan, part_indefinis
    valeurs = 200 * np.abs(prevu[valides] - reel[valides]) / denominateur[valides]
    return float(np.mean(valeurs)), part_indefinis


def deviance_poisson(reel: np.ndarray, prevu: np.ndarray) -> float:
    """Deviance de Poisson moyenne, definie en zero.

    ``2 * (r * log(r / p) - (r - p))``, avec la convention ``r * log(r) -> 0``
    quand ``r -> 0``. Adaptee aux comptages et **coherente avec l'objectif de
    modelisation** du CDC section 5.4, contrairement aux metriques d'erreur
    absolue. Les previsions nulles sont ecretees a une valeur minimale, le
    logarithme n'etant pas defini en zero.
    """
    prevu = np.clip(prevu, 1e-9, None)
    # `np.where` evaluerait les DEUX branches et calculerait log(0) la ou reel
    # vaut zero — resultat correct mais avertissements en masse. On applique donc
    # le logarithme uniquement sur le sous-ensemble ou il est defini.
    terme = np.zeros(len(reel), dtype="float64")
    positifs = reel > 0
    terme[positifs] = reel[positifs] * np.log(reel[positifs] / prevu[positifs])
    return float(np.mean(2 * (terme - (reel - prevu))))


def evaluer_baseline(
    serie: pd.Series, prevision: pd.Series, denominateur_mase: float | None = None
) -> dict:
    """Panel complet de metriques pour une baseline donnee."""
    aligne = pd.concat([serie.rename("reel"), prevision.rename("prevu")], axis=1).dropna()
    if aligne.empty:
        return {"n": 0}

    reel = aligne["reel"].to_numpy(dtype="float64")
    prevu = aligne["prevu"].to_numpy(dtype="float64")

    mesures = _erreurs(reel, prevu)
    valeur_smape, part_indefinis = smape(reel, prevu)
    mesures["smape"] = valeur_smape
    mesures["smape_part_indefinie_pct"] = round(100 * part_indefinis, 2)
    mesures["deviance_poisson"] = deviance_poisson(reel, prevu)
    mesures["part_zeros_reels_pct"] = round(100 * float(np.mean(reel == 0)), 2)

    if denominateur_mase is not None and denominateur_mase > 0:
        mesures["mase"] = mesures["mae"] / denominateur_mase
        mesures["rmsse"] = mesures["rmse"] / denominateur_mase
    else:
        mesures["mase"] = np.nan
        mesures["rmsse"] = np.nan
    return mesures


def denominateur_mase(serie: pd.Series, periode: int) -> dict:
    """Denominateur du MASE : erreur absolue moyenne de la baseline naive.

    C'est LE chiffre qui decide si le MASE tient. Trois issues :

    * ``nul`` — la baseline naive est parfaite (serie constante ou vide), le
      MASE est indefini ;
    * ``instable`` — denominateur inferieur a
      :data:`SEUIL_DENOMINATEUR_INSTABLE`, le rapport devient hypersensible ;
    * ``exploitable``.
    """
    naive = baseline_naive_saisonniere(serie, periode)
    aligne = pd.concat([serie.rename("reel"), naive.rename("prevu")], axis=1).dropna()
    if aligne.empty:
        return {"denominateur": np.nan, "statut": "non calculable", "n": 0}

    erreur = float(np.mean(np.abs(aligne["prevu"] - aligne["reel"])))
    if erreur == 0:
        statut = "nul"
    elif erreur < SEUIL_DENOMINATEUR_INSTABLE:
        statut = "instable"
    else:
        statut = "exploitable"
    return {
        "denominateur": round(erreur, 6),
        "statut": statut,
        "n": len(aligne),
        "part_zeros_pct": round(100 * float(np.mean(aligne["reel"] == 0)), 2),
    }


def diagnostiquer_mase(
    series: dict[str, pd.Series], mailles: dict[str, str]
) -> pd.DataFrame:
    """Diagnostic du denominateur du MASE sur l'ensemble des produits.

    Le comptage des statuts ``nul`` et ``instable`` est le resultat qui tranche
    la question de la metrique principale.
    """
    lignes = []
    for produit, serie in series.items():
        maille = mailles[produit]
        periode = PERIODE_SAISONNIERE[maille]
        mesure = denominateur_mase(serie, periode)
        lignes.append({"produit": produit, "maille": maille, "periode": periode, **mesure})

    resultat = pd.DataFrame(lignes)
    logger.info(
        "Diagnostic MASE : %s", resultat["statut"].value_counts().to_dict()
    )
    return resultat


def comparer_baselines(
    series: dict[str, pd.Series], mailles: dict[str, str]
) -> pd.DataFrame:
    """Evalue les deux baselines sur chaque produit, avec toutes les metriques.

    La baseline naive sert aussi de denominateur au MASE : son propre MASE vaut
    donc 1 par construction, ce qui est le controle de coherence attendu.
    """
    lignes = []
    for produit, serie in series.items():
        maille = mailles[produit]
        periode = PERIODE_SAISONNIERE[maille]
        diagnostic = denominateur_mase(serie, periode)
        denominateur = (
            diagnostic["denominateur"] if diagnostic["statut"] == "exploitable" else None
        )

        for nom, prevision in (
            ("naive_saisonniere", baseline_naive_saisonniere(serie, periode)),
            ("moyenne_mobile_4s", baseline_moyenne_mobile_rapide(serie, periode)),
        ):
            mesures = evaluer_baseline(serie, prevision, denominateur)
            lignes.append(
                {
                    "produit": produit,
                    "maille": maille,
                    "baseline": nom,
                    "statut_mase": diagnostic["statut"],
                    **mesures,
                }
            )
    return pd.DataFrame(lignes)


def resume_par_maille(comparaison: pd.DataFrame) -> pd.DataFrame:
    """Agrege les metriques par maille et par baseline, pour la recommandation."""
    colonnes = ["mae", "rmse", "biais", "mase", "rmsse", "smape",
                "smape_part_indefinie_pct", "deviance_poisson", "part_zeros_reels_pct"]
    disponibles = [c for c in colonnes if c in comparaison.columns]
    return (
        comparaison.groupby(["maille", "baseline"], as_index=False)[disponibles]
        .median()
        .round(4)
    )


def laquelle_gagne(comparaison: pd.DataFrame, metrique: str = "mae") -> pd.DataFrame:
    """Compare les deux baselines produit par produit sur une metrique donnee.

    Enjeu direct : si la moyenne mobile 4 semaines — la barre metier deja
    affichee par l'outil interne — bat systematiquement la naive saisonniere,
    c'est elle qui devient la reference a battre, et non la naive.
    """
    pivot = comparaison.pivot_table(
        index=["produit", "maille"], columns="baseline", values=metrique
    ).dropna()
    if pivot.empty:
        return pivot
    pivot["gagnante"] = np.where(
        pivot["moyenne_mobile_4s"] < pivot["naive_saisonniere"],
        "moyenne_mobile_4s",
        "naive_saisonniere",
    )
    pivot["gain_pct"] = (
        100 * (pivot["naive_saisonniere"] - pivot["moyenne_mobile_4s"])
        / pivot["naive_saisonniere"].replace(0, np.nan)
    ).round(2)
    return pivot.reset_index()
