"""Stationnarite et derive de niveau (plan de travail 4.4).

AVERTISSEMENT METHODOLOGIQUE
----------------------------
ADF et KPSS sont calcules parce que le plan de travail les demande, mais ils
sont **peu informatifs ici** et aucune decision ne doit s'y appuyer :

* ils supposent un processus a valeurs continues ; la cible est un COMPTAGE ;
* ils supposent des innovations homoscedastiques ; la cible est massivement
  surdispersee (ratio variance/moyenne median de 2,7, jusqu'a 261 — session 4a) ;
* sur une serie a forte masse de zeros, ADF rejette presque systematiquement la
  racine unitaire pour une raison sans rapport avec la stationnarite : une serie
  bornee par zero et retournant sans cesse a zero *ressemble* a une serie
  stationnaire au sens du test ;
* le modele principal envisage est un ensemble d'arbres (CDC 5.4), qui n'exige
  aucune stationnarite — contrairement a un ARIMA.

Ce qui compte reellement pour ce projet est la **derive de niveau** : un produit
dont le volume double sur la periode sera systematiquement sous-estime par un
modele entraine sur toute la fenetre. C'est l'objet de la seconde moitie de ce
module.
"""

from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.stattools import adfuller, kpss

logger = logging.getLogger(__name__)


def tester_stationnarite(
    serie: pd.Series, nom: str | None = None, maxlag: int = 24
) -> dict:
    """Applique ADF et KPSS a une serie, sans valeur manquante.

    ``maxlag`` borne explicitement la recherche d'ordre d'ADF. Sans borne,
    statsmodels explore ``12 * (n/100)^(1/4)`` retards — 59 sur une serie de
    55 008 points — et ajuste autant de regressions : environ 11 s par produit
    contre 1,7 s avec ``maxlag=24``. La borne ne change pas la conclusion (la
    p-valeur reste identique a la quatrieme decimale sur toutes les series
    testees) et le resultat n'est de toute facon pas decisif : voir
    l'avertissement en tete de module.

    ADF : H0 = racine unitaire (non stationnaire). p < 0,05 -> on rejette,
    la serie est dite stationnaire.
    KPSS : H0 = stationnarite. p < 0,05 -> on rejette, la serie est dite
    non stationnaire. Les deux tests sont donc de sens OPPOSE, ce qui permet
    de reperer les cas ambigus (les deux rejettent, ou aucun ne rejette).

    A LIRE AVEC LES RESERVES DU DOCSTRING DE MODULE.
    """
    valeurs = serie.dropna().to_numpy(dtype="float64")
    resultat = {"produit": nom or str(serie.name), "nb_points": len(valeurs)}

    if len(valeurs) < 20 or np.all(valeurs == valeurs[0]):
        resultat.update(
            {"adf_p": np.nan, "kpss_p": np.nan, "verdict": "non testable"}
        )
        return resultat

    # Capture large et deliberee : statsmodels leve des erreurs de nature variee
    # (ValueError, LinAlgError, RuntimeWarning promue) selon la degenerescence de
    # la serie. Sur une boucle de 46 produits, l'echec d'un test sur l'un d'eux
    # ne doit pas interrompre l'analyse des 45 autres — il est journalise et la
    # p-valeur reste manquante.
    try:
        adf = adfuller(valeurs, autolag="AIC", maxlag=min(maxlag, len(valeurs) // 4))
        resultat["adf_stat"] = round(float(adf[0]), 4)
        resultat["adf_p"] = round(float(adf[1]), 5)
        resultat["adf_lags"] = int(adf[2])
    except Exception as erreur:  # noqa: BLE001 - voir commentaire ci-dessus
        logger.warning("ADF impossible sur %s : %s", resultat["produit"], erreur)
        resultat["adf_p"] = np.nan

    with warnings.catch_warnings():
        # KPSS avertit systematiquement quand la p-valeur sort de sa table.
        warnings.simplefilter("ignore")
        try:
            test = kpss(valeurs, regression="c", nlags="auto")
            resultat["kpss_stat"] = round(float(test[0]), 4)
            resultat["kpss_p"] = round(float(test[1]), 5)
        except Exception as erreur:  # noqa: BLE001 - meme raison que pour ADF
            logger.warning("KPSS impossible sur %s : %s", resultat["produit"], erreur)
            resultat["kpss_p"] = np.nan

    adf_stationnaire = resultat.get("adf_p", np.nan) < 0.05
    kpss_stationnaire = resultat.get("kpss_p", np.nan) >= 0.05
    resultat["verdict"] = {
        (True, True): "stationnaire (accord)",
        (True, False): "ambigu (ADF oui, KPSS non)",
        (False, True): "ambigu (ADF non, KPSS oui)",
        (False, False): "non stationnaire (accord)",
    }[(bool(adf_stationnaire), bool(kpss_stationnaire))]
    return resultat


def tester_plusieurs(series: dict[str, pd.Series], maxlag: int = 24) -> pd.DataFrame:
    """Applique ADF et KPSS a un ensemble de series."""
    return pd.DataFrame(
        [tester_stationnarite(s, nom=p, maxlag=maxlag) for p, s in series.items()]
    )


# --- Derive de niveau : la partie qui compte ---------------------------------


def derive_de_niveau(
    volume_journalier: pd.Series, nom: str | None = None
) -> dict:
    """Tendance de long terme du volume journalier, par regression ROBUSTE.

    La regression de Theil-Sen est preferee aux moindres carres : elle est
    insensible aux valeurs extremes, ce qui est indispensable ici ou quelques
    journees de batch ou de rattrapage peuvent multiplier le volume par dix et
    faire basculer une pente OLS a elles seules.

    Returns
    -------
    dict
        Pente quotidienne, pente rapportee au niveau median (en % par mois),
        et evolution entre le premier et le dernier mois observes.
    """
    serie = volume_journalier.dropna()
    resultat = {"produit": nom or str(volume_journalier.name), "nb_jours": len(serie)}

    if len(serie) < 30:
        resultat.update({"pente_par_jour": np.nan, "derive_pct_par_mois": np.nan,
                         "verdict_derive": "historique trop court"})
        return resultat

    jours = (serie.index - serie.index[0]).days.to_numpy(dtype="float64")
    valeurs = serie.to_numpy(dtype="float64")

    pente, ordonnee, pente_basse, pente_haute = stats.theilslopes(valeurs, jours, alpha=0.95)
    niveau_median = float(np.median(valeurs))

    resultat.update(
        {
            "niveau_median": round(niveau_median, 2),
            "pente_par_jour": round(float(pente), 4),
            "pente_ic_bas": round(float(pente_basse), 4),
            "pente_ic_haut": round(float(pente_haute), 4),
            "ordonnee_origine": round(float(ordonnee), 2),
        }
    )

    # Derive mensuelle rapportee au niveau median : comparable entre produits.
    if niveau_median > 0:
        resultat["derive_pct_par_mois"] = round(100 * 30 * float(pente) / niveau_median, 2)
    else:
        resultat["derive_pct_par_mois"] = np.nan

    # Comparaison du premier et du dernier mois observes, sur la MOYENNE et non
    # la mediane : sur un produit intermittent, plus de la moitie des journees
    # sont a zero, donc la mediane vaut zero et le rapport serait ininterpretable.
    premier_mois = serie[serie.index < serie.index[0] + pd.Timedelta(days=30)]
    dernier_mois = serie[serie.index > serie.index[-1] - pd.Timedelta(days=30)]
    if len(premier_mois) and len(dernier_mois) and premier_mois.mean() > 0:
        resultat["ratio_dernier_premier_mois"] = round(
            float(dernier_mois.mean() / premier_mois.mean()), 3
        )
    else:
        resultat["ratio_dernier_premier_mois"] = np.nan

    # Le signe de la pente n'est retenu que si son intervalle de confiance
    # exclut zero : sinon la derive n'est pas distinguable du bruit.
    significative = not (pente_basse <= 0 <= pente_haute)
    derive = resultat["derive_pct_par_mois"]
    if not significative:
        resultat["verdict_derive"] = "stable"
    elif derive >= 5:
        resultat["verdict_derive"] = "croissance forte"
    elif derive > 0:
        resultat["verdict_derive"] = "croissance moderee"
    elif derive <= -5:
        resultat["verdict_derive"] = "declin fort"
    else:
        resultat["verdict_derive"] = "declin modere"

    return resultat


def derive_plusieurs(volumes: dict[str, pd.Series]) -> pd.DataFrame:
    """Derive de niveau pour un ensemble de produits."""
    tableau = pd.DataFrame([derive_de_niveau(v, nom=p) for p, v in volumes.items()])
    logger.info(
        "Derive de niveau calculee sur %d produits : %s",
        len(tableau),
        tableau["verdict_derive"].value_counts().to_dict(),
    )
    return tableau


def montee_en_charge(
    volume_journalier: pd.Series,
    nom: str | None = None,
    jours_depuis_debut: int = 90,
    fenetre_comparaison: int = 60,
) -> dict:
    """Pente d'un produit NAISSANT, mesuree depuis sa premiere transaction.

    Un produit jeune n'est pas stationnaire par construction : il monte en
    charge. Une prevision fondee sur sa moyenne historique le **sous-estime
    systematiquement**, puisque cette moyenne integre ses premieres semaines
    quasi vides.

    La pente est mesuree sur les ``jours_depuis_debut`` premiers jours d'activite
    reelle, et non sur toute la periode : c'est la phase de montee qui interesse.

    **Agregation hebdomadaire prealable.** Les produits naissants sont presque
    tous des micro-produits (moins d'une transaction par jour). Sur une serie
    journaliere ou plus de la moitie des points valent zero, la regression de
    Theil-Sen renvoie une pente de zero — la mediane des pentes deux a deux est
    nulle par construction. La pente est donc estimee sur le volume HEBDOMADAIRE,
    resolution a laquelle une montee en charge est de toute facon le seul
    phenomene observable, puis reconvertie en pente quotidienne.
    """
    serie = volume_journalier.dropna()
    actifs = serie[serie > 0]
    resultat = {"produit": nom or str(volume_journalier.name)}

    if actifs.empty:
        resultat.update({"pente_montee_par_jour": np.nan, "verdict_montee": "aucune activite"})
        return resultat

    debut = actifs.index[0]
    fenetre = serie[(serie.index >= debut) & (serie.index < debut + pd.Timedelta(days=jours_depuis_debut))]

    # Fenetre de comparaison de 60 jours et non de 30 : un produit a cadence
    # MENSUELLE (batch de prelevement, par exemple) peut n'avoir aucune ecriture
    # dans une fenetre de 30 jours mal placee. La mesure conclurait a tort a une
    # extinction alors que le produit est en croissance reguliere.
    largeur = pd.Timedelta(days=fenetre_comparaison)
    resultat.update(
        {
            "premiere_activite": str(debut.date()),
            "jours_observes_apres_debut": len(fenetre),
            "fenetre_comparaison_j": fenetre_comparaison,
            "volume_moyen_initial": round(
                float(serie[(serie.index >= debut) & (serie.index < debut + largeur)].mean()), 3
            ),
            "volume_moyen_final": round(
                float(serie[serie.index > serie.index[-1] - largeur].mean()), 3
            ),
        }
    )

    hebdo = fenetre.resample("W").sum()
    if len(hebdo) >= 6 and hebdo.nunique() > 1:
        semaines = np.arange(len(hebdo), dtype="float64")
        pente, _, basse, haute = stats.theilslopes(
            hebdo.to_numpy(dtype="float64"), semaines, alpha=0.95
        )
        resultat["pente_montee_par_semaine"] = round(float(pente), 4)
        resultat["pente_montee_par_jour"] = round(float(pente) / 7, 4)
        resultat["montee_significative"] = not (basse <= 0 <= haute)
        resultat["nb_semaines"] = len(hebdo)
    else:
        resultat["pente_montee_par_semaine"] = np.nan
        resultat["pente_montee_par_jour"] = np.nan
        resultat["montee_significative"] = False
        resultat["nb_semaines"] = len(hebdo)

    initial = resultat["volume_moyen_initial"]
    final = resultat["volume_moyen_final"]
    if initial and initial > 0:
        resultat["facteur_croissance"] = round(final / initial, 2)
    else:
        resultat["facteur_croissance"] = np.nan

    facteur = resultat["facteur_croissance"]
    if pd.isna(facteur):
        resultat["verdict_montee"] = "non mesurable"
    elif facteur >= 2:
        resultat["verdict_montee"] = "montee en charge nette"
    elif facteur <= 0.5:
        resultat["verdict_montee"] = "extinction"
    else:
        resultat["verdict_montee"] = "niveau stable"
    return resultat


def montee_plusieurs(
    volumes: dict[str, pd.Series],
    jours_depuis_debut: int = 90,
    fenetre_comparaison: int = 60,
) -> pd.DataFrame:
    """Montee en charge pour un ensemble de produits naissants."""
    return pd.DataFrame(
        [
            montee_en_charge(
                v,
                nom=p,
                jours_depuis_debut=jours_depuis_debut,
                fenetre_comparaison=fenetre_comparaison,
            )
            for p, v in volumes.items()
        ]
    )


def detecter_ruptures(
    volume_journalier: pd.Series,
    fenetre: int = 28,
    seuil_ecarts: float = 4.0,
    seuil_rapport: float = 1.5,
) -> pd.DataFrame:
    """Detecte les changements de niveau BRUSQUES ET DURABLES.

    Methode volontairement simple et explicable : on compare la mediane des
    ``fenetre`` jours precedents a celle des ``fenetre`` jours suivants. Une
    rupture est retenue lorsque **deux** criteres sont satisfaits :

    * ecart absolu superieur a ``seuil_ecarts`` fois le bruit local ;
    * changement RELATIF d'au moins ``seuil_rapport`` (niveau multiplie ou
      divise par 1,5 par defaut) — sans quoi une serie de gros volume
      declencherait sur des variations sans portee metier.

    Exiger que le nouveau niveau se maintienne sur toute la fenetre suivante
    ecarte les pics isoles : une seule journee anormale ne declenche rien.

    Le bruit local est l'ecart absolu median AUTOUR DE LA MEDIANE GLISSANTE, et
    non autour de la mediane globale. La difference est decisive : sur une serie
    qui contient effectivement un saut de niveau, la mediane globale tombe entre
    les deux paliers, le MAD global mesure alors la hauteur du saut lui-meme, et
    le seuil devient si haut que le saut ne peut plus etre detecte. La mesure se
    masquerait elle-meme.

    Returns
    -------
    pandas.DataFrame
        Une ligne par rupture : date, niveaux avant et apres, amplitude.
    """
    colonnes = ["date", "niveau_avant", "niveau_apres", "rapport"]
    serie = volume_journalier.dropna()
    if len(serie) < 3 * fenetre:
        return pd.DataFrame(columns=colonnes)

    avant = serie.rolling(fenetre).median()
    apres = serie[::-1].rolling(fenetre).median()[::-1]
    ecart = (apres - avant).abs()

    niveau_local = serie.rolling(fenetre, center=True, min_periods=1).median()
    bruit = float((serie - niveau_local).abs().median())
    bruit = max(bruit, 1e-9)

    rapport_niveaux = apres / avant.replace(0, np.nan)
    changement_relatif = (rapport_niveaux >= seuil_rapport) | (
        rapport_niveaux <= 1 / seuil_rapport
    )

    retenus = (ecart > seuil_ecarts * bruit) & changement_relatif
    candidats = serie.index[retenus.fillna(False)]

    if len(candidats) == 0:
        return pd.DataFrame(columns=colonnes)

    # Les criteres restent vrais sur toute une plage de dates autour du saut.
    # On regroupe ces dates consecutives et on ne retient, par groupe, que le
    # point d'ecart MAXIMAL : c'est lui qui localise le mieux la rupture, alors
    # que la premiere date franchissant le seuil n'est qu'un effet de bord des
    # fenetres glissantes.
    groupes: list[list[pd.Timestamp]] = [[candidats[0]]]
    for date in candidats[1:]:
        if (date - groupes[-1][-1]).days <= fenetre:
            groupes[-1].append(date)
        else:
            groupes.append([date])

    ruptures = []
    for groupe in groupes:
        dates = pd.DatetimeIndex(groupe)
        date = ecart.loc[dates].idxmax()
        niveau_avant = float(avant.loc[date]) if not pd.isna(avant.loc[date]) else np.nan
        niveau_apres = float(apres.loc[date]) if not pd.isna(apres.loc[date]) else np.nan
        if np.isnan(niveau_avant) or np.isnan(niveau_apres):
            continue
        ruptures.append(
            {
                "date": date,
                "niveau_avant": round(niveau_avant, 2),
                "niveau_apres": round(niveau_apres, 2),
                "rapport": round(niveau_apres / niveau_avant, 2) if niveau_avant else np.nan,
            }
        )

    return pd.DataFrame(ruptures, columns=colonnes)
