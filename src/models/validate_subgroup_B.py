"""Validation des regles non-ML du sous-groupe B de la Classe 1.

Deux produits, deux regles deja decidees par le projet. Ce module ne cherche pas
un meilleur modele : il verifie que les regles existantes sont formalisables sans
ambiguite, calculables avec les seules donnees disponibles a l'origine de
prevision, et au moins aussi bonnes que les baselines officielles.

+---------------------------+------------------------------------------------+
| Produit                   | Regle du tableau consolide                     |
+===========================+================================================+
| ``Virement recu``         | Jour — regle « paie mensuelle »                |
+---------------------------+------------------------------------------------+
| ``Annulation cash express``| Jour — moyenne mobile 7 jours                  |
+---------------------------+------------------------------------------------+

AUCUN MODELE ML N'EST ENTRAINE ICI, ET LE TEST N'EST JAMAIS OUVERT
------------------------------------------------------------------
Tout le module travaille sur ``decouper_developpement()``. ``charger_test()``
n'est pas importe. Les plis sont ceux de ``generer_plis()``, dates inchangees.

LA GRILLE JOURNALIERE EST TROUEE, ET C'EST LE PIEGE PRINCIPAL
-------------------------------------------------------------
Le jeu de variables journalier n'est pas contigu (la date 2025-07-06 manque, cf.
``reports/test_annulation_cash_express.md``). Un ``shift`` positionnel y
designerait la mauvaise date pour ``lag_1`` et la moyenne mobile, faussant
silencieusement toutes les metriques. Chaque serie est donc **reindexee sur la
grille calendaire complete** avant tout decalage, et la cible d'une date absente
reste ``NaN`` — jamais 0 : un jour absent du jeu de variables est un jour
*inconnu*, pas un jour sans activite. C'est la meme convention que ``_aligner``
du module de metriques.

LE CONTRAT TEMPOREL
-------------------
Toute statistique servant a prevoir la date ``t`` n'utilise que des observations
de date ``<= t - 1``. Les deux regles sont ecrites en passe strict, et
:func:`verifier_contrat_temporel` le teste empiriquement en perturbant le futur.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.evaluation import metrics
from src.models import baseline, data_preparation as prep

logger = logging.getLogger(__name__)

PRODUITS_B = {
    "virement_recu": "Virement re\xe7u",
    "annulation_cash_express": "Annulation cash express",
}

# Fenetre de la moyenne mobile du produit « Annulation cash express ».
# Valeur decidee par le projet (tableau consolide, reports/test_annulation_cash_express.md).
# Elle n'est PAS un hyperparametre a rechercher ici.
FENETRE_MM = 7

# Nombre d'evenements de paie passes servant a estimer le volume du prochain.
# Convention de reports/test_batch_produits.md : mediane des 3 derniers.
N_EVENEMENTS_VOLUME = 3


# --- Grille journaliere -------------------------------------------------------


def serie_journaliere(df: pd.DataFrame, produit: str) -> pd.Series:
    """Cible journaliere d'un produit, **reindexee sur la grille calendaire**.

    Les dates absentes du jeu de variables recoivent ``NaN`` et non ``0``. Voir
    l'avertissement en tete de module : c'est la condition pour que tout decalage
    ulterieur designe la bonne date.

    Returns
    -------
    pandas.Series
        Indexee par date, dtype ``float64``, du premier au dernier jour observe.
    """
    bloc = df.loc[df["produit"].astype(str) == produit, ["date", "nb_transactions"]]
    if bloc.empty:
        raise KeyError(
            f"Produit absent du jeu de variables : {produit!r}. "
            f"Produits disponibles : {sorted(df['produit'].astype(str).unique())[:10]}..."
        )
    serie = (
        bloc.set_index("date")["nb_transactions"]
        .astype("Float64")
        .sort_index()
    )
    grille = pd.date_range(serie.index.min(), serie.index.max(), freq="D")
    return serie.reindex(grille).astype("float64").rename(produit)


# --- Regle 1 : moyenne mobile 7 jours -----------------------------------------


def regle_moyenne_mobile(serie: pd.Series, fenetre: int = FENETRE_MM) -> pd.Series:
    """Moyenne mobile ``fenetre`` jours, en passe strict.

    Formellement, pour une prevision de la date ``t`` :

    .. math::

       \\hat{y}(t) = \\frac{1}{k} \\sum_{i=1}^{k} y(t - i)

    Le ``shift(1)`` precede le ``rolling`` : la fenetre s'arrete a ``t-1`` et la
    valeur predite n'entre jamais dans sa propre moyenne.

    ``min_periods=fenetre`` rend la prevision **indefinie** tant que les ``k``
    jours ne sont pas tous connus, au demarrage comme apres un trou. C'est
    volontaire : une moyenne sur 2 jours porterait le meme nom qu'une moyenne sur
    7 sans avoir la meme variance, et ``_aligner`` exclut proprement les points
    indefinis du calcul d'erreur au lieu de les noter sur une prevision degradee.
    """
    return serie.shift(1).rolling(fenetre, min_periods=fenetre).mean()


# --- Regle 2 : paie mensuelle -------------------------------------------------


def jours_ouvres(index: pd.DatetimeIndex, feries: set[pd.Timestamp]) -> pd.Series:
    """Indicatrice de jour ouvre : ni samedi, ni dimanche, ni ferie chome."""
    est_semaine = index.dayofweek < 5
    est_ferie = pd.Series(index, index=index).isin(feries).to_numpy()
    return pd.Series(est_semaine & ~est_ferie, index=index)


def jours_de_paie(index: pd.DatetimeIndex, feries: set[pd.Timestamp]) -> pd.Series:
    """Indicatrice du jour de paie attendu, **derivee du seul calendrier**.

    Regle etablie empiriquement dans ``reports/test_batch_produits.md`` (16 mois
    sur 16) :

    1. reperer le **dernier jour ouvre du mois** ;
    2. si ce jour est un **vendredi**, l'evenement bascule au **lundi ouvre
       suivant** ; sinon il tombe sur ce jour meme.

    La regle ne consomme aucune observation de la cible : elle est entierement
    determinee par le calendrier, donc calculable a n'importe quelle date future
    sans rien connaitre du passe recent. C'est ce qui la rend applicable en
    production — et ce qui la distingue d'une detection de pic a posteriori.

    .. note::

       Le report du vendredi repose sur **5 cas observes sur 5**. C'est une
       regularite forte mais un petit echantillon : elle est signalee comme
       dependance metier a confirmer, pas comme un fait acquis.
    """
    ouvres = jours_ouvres(index, feries)
    resultat = pd.Series(False, index=index)

    # Le dernier jour ouvre se cherche sur le mois calendaire complet, et non sur
    # la seule portion presente dans l'index : un index tronque en milieu de mois
    # designerait un « dernier ouvre » qui n'en est pas un.
    for periode in index.to_period("M").unique():
        mois = pd.date_range(periode.start_time, periode.end_time, freq="D")
        ouvres_mois = mois[jours_ouvres(mois, feries).to_numpy()]
        if len(ouvres_mois) == 0:
            continue
        dernier = ouvres_mois[-1]

        if dernier.dayofweek == 4:  # vendredi -> lundi ouvre suivant
            candidat = dernier + pd.Timedelta(days=3)
            while candidat in feries or candidat.dayofweek >= 5:
                candidat += pd.Timedelta(days=1)
            jour = candidat
        else:
            jour = dernier

        if jour in resultat.index:
            resultat.loc[jour] = True

    return resultat


def regle_paie_mensuelle(
    serie: pd.Series,
    feries: set[pd.Timestamp],
    fenetre_courante: int = FENETRE_MM,
    n_evenements: int = N_EVENEMENTS_VOLUME,
) -> pd.Series:
    """Regle « paie mensuelle » : niveau courant + engagement sur le jour de paie.

    Deux regimes, selon que la date predite est un jour de paie ou non :

    .. math::

       \\hat{y}(t) = \\begin{cases}
         \\mathrm{med}\\{v_1, \\dots, v_m\\} & \\text{si } t \\text{ est un jour de paie} \\\\
         \\frac{1}{k}\\sum_{i=1}^{k} y^{\\ast}(t-i) & \\text{sinon}
       \\end{cases}

    ou :

    * :math:`v_1 \\dots v_m` sont les volumes des ``n_evenements`` derniers jours
      de paie **anterieurs a** ``t`` — la mediane est preferee a la moyenne parce
      qu'un unique evenement aberrant deplacerait la moyenne de tous les mois
      suivants ;
    * :math:`y^{\\ast}` est la serie **privee de ses jours de paie**. Sans cette
      exclusion, un batch de ~94 000 resterait sept jours dans la fenetre courante
      et gonflerait la prevision de tous les jours ouvres qui suivent la paie.

    La regle « s'engage » : elle place la totalite du volume attendu sur un seul
    jour au lieu de le repartir sur plusieurs candidats. C'est ce qui la separe
    d'un modele a perte Poisson, qui dilue la masse et ne restitue que 13 a 29 %
    du volume des jours de paie (``reports/test_batch_produits.md``).

    Passe strict : a la date ``t``, la mediane ne porte que sur des evenements de
    date ``< t`` et la moyenne courante s'arrete a ``t-1``.
    """
    index = serie.index
    est_paie = jours_de_paie(index, feries)

    # --- Niveau courant, calcule hors jours de paie ---
    hors_paie = serie.where(~est_paie)
    niveau = hors_paie.shift(1).rolling(
        fenetre_courante, min_periods=1
    ).mean()

    # --- Volume engage les jours de paie : mediane des m derniers evenements ---
    # Le decalage d'un jour est applique AVANT l'extraction des evenements : a la
    # date t, seuls les jours de paie strictement anterieurs sont visibles.
    volumes_passes = serie.shift(1).where(est_paie.shift(1, fill_value=False))
    engage = (
        volumes_passes.dropna()
        .rolling(n_evenements, min_periods=1)
        .median()
        .reindex(index)
        .ffill()
    )

    return niveau.where(~est_paie, engage)


def charger_feries_chomes(config: dict) -> set[pd.Timestamp]:
    """Dates des feries **chomes**, seules pertinentes pour le calcul des ouvres.

    Les entrees de type ``periode`` (Ramadan) et ``evenement`` sont ecartees :
    ce sont des effets comportementaux, pas des fermetures — les banques y
    travaillent, donc le dernier jour ouvre du mois n'en depend pas.
    """
    from src.calendar.calendrier_maroc import charger_referentiel_calendaire

    referentiel = charger_referentiel_calendaire(config)
    chomes = referentiel[referentiel["type"] == "ferie_chome"]

    dates: set[pd.Timestamp] = set()
    for _, ligne in chomes.iterrows():
        dates.update(pd.date_range(ligne["date_debut"], ligne["date_fin"], freq="D"))
    return dates


# --- Baselines officielles, a la maille jour ----------------------------------


def calculer_baselines_jour(
    serie: pd.Series, config: dict, alpha: float | None = None
) -> pd.DataFrame:
    """Les baselines officielles du projet, sur une serie journaliere reindexee.

    La serie etant deja sur une grille calendaire contigue, un ``shift``
    positionnel y designe bien la bonne date : c'est exactement la condition que
    ``decalage_temporel`` fait respecter sur le panel multi-produits.

    ``alpha`` doit avoir ete ajuste sur l'entrainement du pli. S'il est absent, la
    colonne du lissage exponentiel n'est pas produite — un alpha ajuste sur la
    periode evaluee serait une fuite.
    """
    periode = int(config["metriques"]["periode_saisonniere"]["jour"])
    cycles = int(config["metriques"]["cycles_moyenne_mobile"])

    colonnes = {
        "zero": baseline.prediction_zero(serie),
        "persistance": baseline.prediction_persistance(serie),
        "naif_saisonnier": baseline.prediction_naif_saisonnier(serie, periode),
        "moyenne_mobile_4s": baseline.prediction_moyenne_mobile(serie, periode, cycles),
    }
    if alpha is not None:
        colonnes["lissage_exponentiel"] = baseline.prediction_lissage_exponentiel(
            serie, alpha
        )
    return pd.DataFrame(colonnes, index=serie.index)


# --- Backtesting sur les plis officiels ---------------------------------------


def _denominateur_du_pli(serie: pd.Series, config: dict, pli: prep.Pli) -> dict:
    """Denominateur du MASE : MAE du naif saisonnier **sur l'entrainement du pli**.

    Convention officielle du module de metriques : le denominateur se calcule sur
    l'entrainement, jamais sur la fenetre evaluee — sinon il changerait a chaque
    pli et les MASE ne seraient plus comparables entre eux.
    """
    periode = int(config["metriques"]["periode_saisonniere"]["jour"])
    seuil = float(config["metriques"]["seuil_denominateur_instable"])
    train = serie.loc[pli.debut_entrainement : pli.fin_entrainement]
    naif = baseline.prediction_naif_saisonnier(train, periode)
    return metrics.denominateur_mase(train, naif, seuil)


def backtester_produit(
    serie: pd.Series,
    config: dict,
    plis: list[prep.Pli],
    previsions_regle: pd.Series,
    nom_regle: str,
) -> pd.DataFrame:
    """Evalue la regle et toutes les baselines, pli par pli.

    Les previsions de la regle sont calculees **une seule fois sur toute la
    serie** et decoupees ensuite. C'est legitime, et meme preferable, parce que
    les deux regles sont en passe strict : la prevision de la date ``t`` ne
    depend que de ``y(< t)``. Recalculer la regle en tronquant la serie a chaque
    origine donnerait exactement les memes nombres — ce que
    :func:`verifier_contrat_temporel` verifie explicitement plutot que de le
    supposer.

    Le lissage exponentiel, lui, depend du pli : son alpha est reajuste sur
    chaque entrainement.

    Returns
    -------
    pandas.DataFrame
        Une ligne par (pli, methode), avec les metriques officielles.
    """
    parametres = config["baselines"]["lissage_exponentiel"]
    alphas = [float(a) for a in parametres["alphas"]]
    critere = str(parametres.get("critere_ajustement", "rmse"))

    lignes = []
    for pli in plis:
        train = serie.loc[pli.debut_entrainement : pli.fin_entrainement]
        diagnostic = _denominateur_du_pli(serie, config, pli)

        alpha, _ = baseline.ajuster_alpha(train, alphas, critere)
        previsions = calculer_baselines_jour(serie, config, alpha=alpha)
        previsions[nom_regle] = previsions_regle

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
            lignes.append({
                "pli": pli.numero,
                "methode": methode,
                "alpha_lissage": alpha if methode == "lissage_exponentiel" else np.nan,
                **mesures,
            })

    return pd.DataFrame(lignes)


def comparer_a_la_reference(
    resultats: pd.DataFrame, nom_regle: str, reference: str = "moyenne_mobile_4s"
) -> pd.DataFrame:
    """Gain relatif de la regle contre une baseline, pli par pli.

    La reference par defaut est la **moyenne mobile 4 semaines** : c'est la barre
    metier du projet (``metriques.baseline_de_reference``), l'outil affiche
    aujourd'hui par le pilotage interne. Un gain contre le predicteur zero ne
    prouverait rien d'operationnel.
    """
    pivot = resultats.pivot(index="pli", columns="methode", values="mae")
    if nom_regle not in pivot.columns or reference not in pivot.columns:
        manquantes = {nom_regle, reference} - set(pivot.columns)
        raise KeyError(f"Methode absente des resultats : {sorted(manquantes)}")

    return pd.DataFrame({
        "pli": pivot.index,
        "mae_regle": pivot[nom_regle].to_numpy(),
        "mae_reference": pivot[reference].to_numpy(),
        "gain": [
            metrics.gain_relatif(r, m)
            for r, m in zip(pivot[reference], pivot[nom_regle], strict=True)
        ],
    }).assign(gagne=lambda t: t["gain"] > 0)


# --- Controles anti-fuite -----------------------------------------------------


def verifier_contrat_temporel(
    serie: pd.Series, fonction_regle, n_essais: int = 25, graine: int = 20260815
) -> dict:
    """Teste empiriquement qu'aucune prevision ne depend de son propre futur.

    Deux controles complementaires, parce qu'ils n'attrapent pas les memes
    erreurs :

    * **perturbation** — on multiplie par 1000 une valeur a la date ``t`` et on
      verifie qu'aucune prevision de date ``<= t`` ne bouge. Attrape une fenetre
      centree ou un ``shift`` oublie ;
    * **troncature** — on recalcule la regle sur la serie coupee a ``t-1`` et on
      verifie que la prevision de ``t`` est inchangee. Attrape une statistique
      ajustee sur la serie entiere (moyenne globale, alpha optimise a posteriori)
      que la perturbation ponctuelle laisserait passer.

    Returns
    -------
    dict
        ``n_essais``, ``violations_perturbation``, ``violations_troncature`` et
        la liste des dates fautives.
    """
    rng = np.random.default_rng(graine)
    reference = fonction_regle(serie)

    candidats = [
        d for d in serie.index
        if serie.loc[d] == serie.loc[d] and not reference.loc[:d].isna().all()
    ]
    if len(candidats) > n_essais:
        positions = rng.choice(len(candidats), size=n_essais, replace=False)
        candidats = [candidats[i] for i in sorted(positions)]

    fautes_perturbation: list[str] = []
    fautes_troncature: list[str] = []

    for date in candidats:
        perturbee = serie.copy()
        perturbee.loc[date] = (perturbee.loc[date] + 1) * 1000
        obtenu = fonction_regle(perturbee)

        avant = reference.loc[:date]
        if not np.allclose(
            avant.to_numpy(dtype="float64"),
            obtenu.loc[:date].to_numpy(dtype="float64"),
            equal_nan=True,
        ):
            fautes_perturbation.append(str(date.date()))

        tronquee = serie.loc[:date].iloc[:-1]
        if len(tronquee) == 0:
            continue
        recalcule = fonction_regle(serie.loc[:date])
        attendu, obtenu_t = reference.loc[date], recalcule.loc[date]
        if not (
            (attendu != attendu and obtenu_t != obtenu_t)
            or np.isclose(float(attendu), float(obtenu_t), equal_nan=True)
        ):
            fautes_troncature.append(str(date.date()))

    return {
        "n_essais": len(candidats),
        "violations_perturbation": len(fautes_perturbation),
        "violations_troncature": len(fautes_troncature),
        "dates_perturbation": fautes_perturbation,
        "dates_troncature": fautes_troncature,
    }


def test_extrapolation(serie: pd.Series, plis: list[prep.Pli]) -> pd.DataFrame:
    """Compare le maximum de validation au maximum vu en entrainement.

    Une regle statistique ne peut pas depasser le niveau de son historique : elle
    interpole toujours. Cette table quantifie ce que cela coute — combien
    d'observations tombent hors du domaine appris, et surtout **quelle part du
    volume** elles representent, qui est le chiffre metier.
    """
    lignes = []
    for pli in plis:
        train = serie.loc[pli.debut_entrainement : pli.fin_entrainement].dropna()
        val = serie.loc[pli.debut_validation : pli.fin_validation].dropna()
        if train.empty or val.empty:
            continue
        max_train = float(train.max())
        hors = val[val > max_train]
        lignes.append({
            "pli": pli.numero,
            "max_train": max_train,
            "max_validation": float(val.max()),
            "n_hors_domaine": int(len(hors)),
            "part_observations_pct": round(100 * len(hors) / len(val), 2),
            "part_volume_pct": round(
                100 * float(hors.sum()) / float(val.sum()), 2
            ) if val.sum() > 0 else 0.0,
        })
    return pd.DataFrame(lignes)


def profil_par_jour_du_mois(serie: pd.Series) -> pd.DataFrame:
    """Moyenne, mediane et maximum de la cible par jour du mois.

    Sert a verifier empiriquement l'hypothese « paie mensuelle » : si les pics ne
    se concentraient pas en fin de mois, la regle calendaire n'aurait aucun
    fondement, quelle que soit sa performance apparente.
    """
    table = pd.DataFrame({"valeur": serie, "jour_du_mois": serie.index.day})
    return (
        table.dropna()
        .groupby("jour_du_mois")["valeur"]
        .agg(["count", "mean", "median", "max"])
        .reset_index()
    )


def decrire_serie(serie: pd.Series) -> dict:
    """Statistiques descriptives d'une serie journaliere, pour l'audit d'entree."""
    connue = serie.dropna()
    return {
        "debut": str(serie.index.min().date()),
        "fin": str(serie.index.max().date()),
        "n_jours_grille": int(len(serie)),
        "n_observes": int(len(connue)),
        "n_manquants": int(serie.isna().sum()),
        "n_jours_actifs": int((connue > 0).sum()),
        "part_zeros_pct": round(100 * float((connue == 0).mean()), 2),
        "moyenne": round(float(connue.mean()), 4),
        "mediane": float(connue.median()),
        "variance": round(float(connue.var()), 4),
        "maximum": float(connue.max()),
        "q90": float(connue.quantile(0.90)),
        "q99": float(connue.quantile(0.99)),
        "volume_total": float(connue.sum()),
    }
