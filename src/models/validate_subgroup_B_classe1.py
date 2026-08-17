"""Validation du sous-groupe B de la CLASSE 1 — « Paiement Commercant ».

AVERTISSEMENT DE NOMENCLATURE — A LIRE AVANT TOUTE CHOSE
--------------------------------------------------------
Le module :mod:`src.models.validate_subgroup_B` porte un nom presque identique et
traite **d'autres produits** : ``Virement recu`` et ``Annulation cash express``.
Ces deux-la relevent de la **Classe 2** dans le tableau d'architecture courant
(``reports/selection_modeles_finaux.md`` §8), leurs regles sont gelees et leur
test est deja consomme (``reports/evaluation_finale_classe2.md``).

Le present module traite le **sous-groupe B de la Classe 1**, tel que le definit
l'architecture courante : les **deux** produits

+-------------------------------------+-------------------------------------+
| ``Paiement Commercant emission``    | maille declaree ``jour``            |
+-------------------------------------+-------------------------------------+
| ``Paiement commercant reception``   | maille declaree ``jour``            |
+-------------------------------------+-------------------------------------+

(orthographes exactes : majuscule a « Commercant » cote emission, minuscule cote
reception ; c'est une particularite des donnees, pas une coquille).

CE QUE CE MODULE FAIT, ET CE QU'IL NE FAIT PAS
-----------------------------------------------
Il ne cherche pas un meilleur modele et ne balaye aucun hyperparametre. Il
verifie que la regle non-ML **deja proposee** par le projet — prevision nulle
*marquee* « produit inactif depuis le 2025-10-20 » — est formalisable sans
ambiguite, strictement causale, et comparable aux cinq baselines officielles sur
les quatre plis officiels.

AUCUN MODELE ML N'EST ENTRAINE ICI, ET LE TEST N'EST JAMAIS OUVERT
------------------------------------------------------------------
Tout passe par ``decouper_developpement()``. La fonction d'ouverture du test
scelle n'est pas importee, et un test le verifie sur le source de ce module. Les
plis sont ceux de ``generer_plis()``, dates inchangees.

LA GRILLE JOURNALIERE EST REINDEXEE AVANT TOUT DECALAGE
--------------------------------------------------------
Meme convention que les deux modules de validation existants : chaque serie est
reindexee sur la grille calendaire complete avant tout ``shift``, et la cible
d'une date absente reste ``NaN`` — jamais 0. Sur ces deux produits la grille se
trouve etre complete (488 jours, 0 manquant, 0 doublon), mais la reindexation est
faite quand meme : elle est la condition qui rend le code correct *par
construction* et non par chance.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.evaluation import metrics
from src.models import data_preparation as prep

logger = logging.getLogger(__name__)

#: Les deux produits du sous-groupe B de la Classe 1, orthographes exactes.
PRODUITS_B_CLASSE1 = {
    "paiement_commercant_emission": "Paiement Commer\xe7ant emission",
    "paiement_commercant_reception": "Paiement commer\xe7ant r\xe9ception",
}

#: Produits de la CLASSE 2. Explicitement listes pour que le garde-fou
#: :func:`verifier_perimetre` puisse refuser leur presence dans cette etude.
PRODUITS_CLASSE_2 = (
    "Virement re\xe7u",
    "Annulation cash express",
    "Retour Cash Express",
)

#: Date de rupture, etablie par ``reports/analyse_paiement_commercant_emission.md``.
#: Ni le 2025-10-08 de l'EDA ni le 2025-11-16 du diagnostic MM30 : les deux
#: hypotheses initiales etaient fausses.
DATE_RUPTURE = pd.Timestamp("2025-10-20")

#: Fenetre de la moyenne mobile 4 semaines, baseline metier de reference (jours).
FENETRE_MM4S = 28

#: Periode du naif saisonnier a la maille jour.
PERIODE_SAISONNIERE = 7


# --- Grille journaliere -------------------------------------------------------


def serie_journaliere(df: pd.DataFrame, produit: str) -> pd.Series:
    """Cible journaliere d'un produit, **reindexee sur la grille calendaire**.

    Les dates absentes du jeu de variables recoivent ``NaN`` et non ``0`` : un
    jour absent est un jour *inconnu*, pas un jour sans activite.
    """
    lignes = df[df["produit"] == produit]
    if lignes.empty:
        raise KeyError(f"Produit absent du jeu fourni : {produit!r}")
    serie = (
        lignes.set_index("date")["nb_transactions"].astype("float64").sort_index()
    )
    grille = pd.date_range(serie.index.min(), serie.index.max(), freq="D")
    return serie.reindex(grille)


def verifier_grille(serie: pd.Series) -> dict:
    """Controles de grille : trous, doublons, ordre."""
    return {
        "n_jours_grille": int(len(serie)),
        "n_dates_presentes": int(serie.notna().sum()),
        "n_dates_manquantes": int(serie.isna().sum()),
        "index_monotone": bool(serie.index.is_monotonic_increasing),
        "index_unique": bool(serie.index.is_unique),
    }


# --- Strategies, toutes strictement causales ----------------------------------


def strategie_zero_marque(serie: pd.Series) -> pd.Series:
    """Regle non-ML retenue : **prevision nulle, marquee « produit inactif »**.

    Numeriquement identique a la baseline ``zero``. La difference n'est pas dans
    les nombres mais dans le **statut** de la sortie : une prevision de modele
    n'est pas produite, une mention d'inactivite l'est. Le module traite donc les
    deux comme la meme colonne et le rapport porte la distinction.
    """
    return pd.Series(0.0, index=serie.index, name="zero_marque")


def baselines_officielles(serie: pd.Series) -> dict[str, pd.Series]:
    """Les cinq baselines du protocole, en passe strict (``shift`` avant tout).

    Le ``shift(1)`` precede systematiquement tout ``rolling`` / ``ewm`` : une
    fenetre incluant la periode courante est la fuite la plus frequente du projet.
    """
    passe = serie.shift(1)
    return {
        "zero": pd.Series(0.0, index=serie.index),
        "persistance": passe,
        "naif_saisonnier": serie.shift(PERIODE_SAISONNIERE),
        "moyenne_mobile_4s": passe.rolling(FENETRE_MM4S, min_periods=1).mean(),
        "lissage_exponentiel": passe.ewm(alpha=0.2, adjust=False).mean(),
    }


def toutes_strategies(serie: pd.Series) -> dict[str, pd.Series]:
    """Baselines officielles + la regle candidate du projet."""
    strategies = baselines_officielles(serie)
    strategies["zero_marque"] = strategie_zero_marque(serie)
    return strategies


# --- Backtesting sur les plis officiels ---------------------------------------


def _denominateur_du_pli(serie: pd.Series, config: dict, pli: prep.Pli) -> dict:
    """Denominateur du MASE : MAE du naif saisonnier SUR L'ENTRAINEMENT du pli."""
    seuil = config["metriques"]["seuil_denominateur_instable"]
    masque = (serie.index >= pli.debut_entrainement) & (serie.index <= pli.fin_entrainement)
    naif = serie.shift(PERIODE_SAISONNIERE)
    return metrics.denominateur_mase(serie[masque], naif[masque], seuil)


def backtester(df: pd.DataFrame, config: dict, produits: list[str] | None = None) -> pd.DataFrame:
    """Backtest des strategies sur les **plis officiels**, dates inchangees.

    Returns
    -------
    pandas.DataFrame
        Une ligne par (produit, pli, strategie), avec les metriques officielles.
    """
    produits = produits or list(PRODUITS_B_CLASSE1.values())
    plis = prep.generer_plis(config, df)
    lignes: list[dict] = []

    for produit in produits:
        serie = serie_journaliere(df, produit)
        strategies = toutes_strategies(serie)
        for pli in plis:
            validation = (serie.index >= pli.debut_validation) & (serie.index <= pli.fin_validation)
            denom = _denominateur_du_pli(serie, config, pli)
            for nom, prevision in strategies.items():
                mesures = metrics.evaluer(
                    serie[validation],
                    prevision[validation],
                    denom["denominateur"],
                    denom["statut"],
                    config,
                )
                lignes.append(
                    {
                        "produit": produit,
                        "pli": pli.numero,
                        "strategie": nom,
                        "mae": mesures["mae"],
                        "rmse": mesures["rmse"],
                        "biais": mesures["biais"],
                        "mase": mesures["mase"],
                        "rmsse": mesures["rmsse"],
                        "deviance_poisson": mesures["deviance_poisson"],
                        "volume_reel": mesures["volume_reel"],
                        "volume_prevu": float(np.nansum(prevision[validation].to_numpy())),
                        "denominateur_mase": denom["denominateur"],
                        "statut_denominateur": denom["statut"],
                        "metrique_principale": mesures["metrique_principale"],
                    }
                )
    return pd.DataFrame(lignes)


def resume_par_strategie(resultats: pd.DataFrame, produit: str) -> pd.DataFrame:
    """Moyenne / mediane / min / max du MAE par strategie, pour un produit."""
    sous = resultats[resultats["produit"] == produit]
    return (
        sous.groupby("strategie")["mae"]
        .agg(moyenne="mean", mediane="median", ecart_type="std", minimum="min", maximum="max")
        .sort_values("moyenne")
    )


def plis_gagnes(resultats: pd.DataFrame, produit: str, strategie: str) -> dict:
    """Nombre de plis ou ``strategie`` bat strictement la meilleure autre baseline.

    Les plis dont le volume reel est nul sont comptes a part : toutes les
    strategies y donnent le meme MAE de 0, et un « gain » y serait un artefact.
    """
    sous = resultats[resultats["produit"] == produit]
    officielles = [n for n in baselines_officielles(pd.Series(dtype=float)) if n != strategie]
    gagnes = perdus = degeneres = 0
    for pli, groupe in sous.groupby("pli"):
        table = groupe.set_index("strategie")["mae"]
        if float(groupe["volume_reel"].iloc[0]) == 0.0:
            degeneres += 1
            continue
        concurrentes = table[[n for n in officielles if n in table.index]]
        if table[strategie] < concurrentes.min():
            gagnes += 1
        else:
            perdus += 1
    return {"gagnes": gagnes, "perdus": perdus, "degeneres": degeneres}


# --- Controles anti-fuite ------------------------------------------------------


def verifier_insensibilite_au_futur(serie: pd.Series, fonction, pas: int = 37) -> dict:
    """Perturber ``t+1`` ne doit modifier aucune prevision de date ``<= t``."""
    violations = 0
    testes = 0
    for i in range(PERIODE_SAISONNIERE + FENETRE_MM4S, len(serie) - 1, pas):
        perturbee = serie.copy()
        valeur = perturbee.iloc[i + 1]
        perturbee.iloc[i + 1] = (0.0 if pd.isna(valeur) else valeur) + 500.0
        avant = fonction(serie).iloc[: i + 1]
        apres = fonction(perturbee).iloc[: i + 1]
        testes += 1
        if not np.allclose(avant.fillna(-1.0).to_numpy(), apres.fillna(-1.0).to_numpy()):
            violations += 1
    return {"testes": testes, "violations": violations, "conforme": violations == 0}


def verifier_troncature(serie: pd.Series, fonction, fraction: float = 0.75) -> bool:
    """Tronquer l'historique ne doit pas changer les previsions du prefixe conserve."""
    coupe = int(len(serie) * fraction)
    plein = fonction(serie).iloc[:coupe]
    tronque = fonction(serie.iloc[:coupe])
    return bool(
        np.allclose(plein.fillna(-1.0).to_numpy(), tronque.fillna(-1.0).to_numpy())
    )


def verifier_isolation_produit(df: pd.DataFrame, produit: str, autre: str) -> bool:
    """Modifier un autre produit ne doit pas modifier la serie etudiee."""
    perturbe = df.copy()
    masque = perturbe["produit"] == autre
    if not masque.any():
        raise KeyError(f"Produit temoin absent : {autre!r}")
    perturbe.loc[masque, "nb_transactions"] = (
        perturbe.loc[masque, "nb_transactions"] * 3 + 77
    )
    return bool(serie_journaliere(df, produit).equals(serie_journaliere(perturbe, produit)))


def verifier_perimetre(produits: list[str]) -> None:
    """Refuse tout produit de Classe 2 dans le perimetre de cette etude.

    Garde-fou de nomenclature : c'est exactement la confusion que cette etude
    doit eviter, et une assertion vaut mieux qu'un paragraphe.
    """
    intrus = sorted(set(produits) & set(PRODUITS_CLASSE_2))
    if intrus:
        raise ValueError(
            "Produits de CLASSE 2 dans le perimetre du sous-groupe B de la "
            f"Classe 1 : {intrus}. Leurs regles sont gelees et leur test consomme."
        )
    attendus = set(PRODUITS_B_CLASSE1.values())
    if set(produits) != attendus:
        raise ValueError(
            f"Perimetre attendu {sorted(attendus)}, recu {sorted(produits)}."
        )


def verifier_test_ferme(df: pd.DataFrame, config: dict) -> bool:
    """La derniere date utilisee precede strictement la frontiere du test."""
    return bool(df["date"].max() < pd.Timestamp(config["decoupage"]["date_debut_test"]))


# --- Diagnostic ----------------------------------------------------------------


def diagnostic(serie: pd.Series) -> dict:
    """Volume, dispersion, intermittence — sur le developpement uniquement."""
    valeurs = serie.dropna()
    non_nuls = valeurs[valeurs > 0]
    tries = np.sort(valeurs.to_numpy())[::-1]
    total = tries.sum()
    return {
        "n_jours": int(len(valeurs)),
        "total_transactions": float(valeurs.sum()),
        "moyenne": float(valeurs.mean()),
        "mediane": float(valeurs.median()),
        "variance": float(valeurs.var()),
        "var_sur_moy": float(valeurs.var() / valeurs.mean()) if valeurs.mean() else np.nan,
        "q75": float(valeurs.quantile(0.75)),
        "q90": float(valeurs.quantile(0.90)),
        "q99": float(valeurs.quantile(0.99)),
        "maximum": float(valeurs.max()),
        "part_zeros": float((valeurs == 0).mean()),
        "n_jours_actifs": int((valeurs > 0).sum()),
        "premiere_active": non_nuls.index.min() if len(non_nuls) else pd.NaT,
        "derniere_active": non_nuls.index.max() if len(non_nuls) else pd.NaT,
        "part_volume_top10pct": float(tries[: max(1, len(tries) // 10)].sum() / total)
        if total
        else np.nan,
    }


def longueur_queue_nulle(serie: pd.Series) -> int:
    """Nombre de jours consecutifs a zero en fin de serie."""
    compte = 0
    for valeur in serie.dropna().to_numpy()[::-1]:
        if valeur == 0:
            compte += 1
        else:
            break
    return compte


def comparer_identite(serie_a: pd.Series, serie_b: pd.Series) -> dict:
    """Les deux libelles portent-ils la meme serie, jour par jour ?"""
    table = pd.DataFrame({"a": serie_a, "b": serie_b})
    comparables = table.dropna()
    return {
        "n_comparables": int(len(comparables)),
        "n_identiques": int((comparables["a"] == comparables["b"]).sum()),
        "n_differentes": int((comparables["a"] != comparables["b"]).sum()),
        "correlation": float(comparables["a"].corr(comparables["b"]))
        if len(comparables) > 1
        else np.nan,
        "na_alignes": bool((serie_a.isna() == serie_b.isna()).all()),
        "ecart_absolu_max": float((comparables["a"] - comparables["b"]).abs().max()),
    }


def acf(serie: pd.Series, lags: list[int]) -> pd.DataFrame:
    """ACF journaliere, sur la serie fournie telle quelle."""
    return pd.DataFrame(
        [{"lag": lag, "acf": float(serie.autocorr(lag))} for lag in lags]
    )


def segmenter_par_regime(serie: pd.Series) -> dict[str, pd.Series]:
    """Coupe la serie en regime actif / regime eteint a :data:`DATE_RUPTURE`."""
    return {
        "actif": serie[serie.index < DATE_RUPTURE],
        "eteint": serie[serie.index >= DATE_RUPTURE],
    }
