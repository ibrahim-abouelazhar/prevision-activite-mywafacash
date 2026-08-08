"""Les cinq references d'evaluation (sous-etape 6a.4).

Toutes sont calculees **en passe strict**, produit par produit, a la maille du
produit. Aucune ne peut voir la periode qu'elle predit.

+------------------------+---------------------------------------------------+
| Baseline               | Ce qu'elle teste                                  |
+========================+===================================================+
| ``zero``               | Vacuite : si le modele ne la bat pas, la serie ne |
|                        | porte aucun signal                                |
+------------------------+---------------------------------------------------+
| ``persistance``        | La barre la plus difficile a t+1 sur les produits |
|                        | denses — l'autocorrelation immediate est forte    |
+------------------------+---------------------------------------------------+
| ``naif_saisonnier``    | Barre technique ; sert de denominateur au MASE    |
+------------------------+---------------------------------------------------+
| ``moyenne_mobile_4s``  | **Barre METIER** : c'est l'outil affiche          |
|                        | aujourd'hui par le pilotage interne               |
+------------------------+---------------------------------------------------+
| ``lissage_exponentiel``| Diagnostic sur les produits a regime tarifaire    |
+------------------------+---------------------------------------------------+

LA MOYENNE MOBILE 4 SEMAINES EST LA SEULE QUI DECIDE
-----------------------------------------------------
Un modele qui ne la bat pas n'a aucune justification operationnelle, quelle que
soit la qualite apparente de ses metriques. Elle capture gratuitement le profil
intra-journalier et l'effet jour de semaine, puisqu'elle ne compare que des
instants comparables — c'est ce qui la rend difficile a battre et en fait une
reference honnete.

**Regle sur les occurrences masquees** : lorsque l'une des quatre occurrences est
inconnue, la moyenne porte sur les occurrences **disponibles**. L'alternative —
rendre la prevision indefinie des qu'une occurrence manque — retirerait ces
points du calcul d'erreur et avantagerait artificiellement la reference sur les
periodes suivant un incident. La regle retenue change les chiffres publies ; elle
est donc parametree (``baselines.regle_occurrence_masquee``) et journalisee.

LE LISSAGE EXPONENTIEL EST UN DIAGNOSTIC, PAS UN CONCURRENT
------------------------------------------------------------
S'il bat le modele global sur les cinq produits a regime tarifaire, c'est que
l'indicateur de regime n'a pas joue son role. Ni le naif saisonnier ni la moyenne
mobile ne revelent ce diagnostic : ils encaissent la rupture de la meme maniere.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.config_loader import periode_saisonniere
from src.data.reaggregation import horodatage

logger = logging.getLogger(__name__)

# Duree d'une periode, par maille. Sert a decaler des HORODATAGES et non des
# positions de ligne — voir decalage_temporel().
PAS_PAR_MAILLE = {
    "15min": pd.Timedelta(minutes=15),
    "heure": pd.Timedelta(hours=1),
    "jour": pd.Timedelta(days=1),
}


# --- Decalage par horodatage, et non par position -----------------------------


def decalage_temporel(
    df: pd.DataFrame,
    periodes: int,
    maille: str,
    config: dict,
    colonne_cible: str = "nb_transactions",
) -> pd.Series:
    """Valeur de la cible ``periodes`` periodes plus tot, alignee sur l'HORODATAGE.

    .. warning::

       **Ne jamais utiliser ``shift`` positionnel ici.** Le jeu de variables de
       l'etape 5 n'est pas une grille complete : la troncature de montee en
       charge retire toute ligne dont le decalage le plus long tombe sur un
       creneau masque, ce qui perce **5 418 trous** dans la grille a 15 minutes.
       Un ``shift(672)`` sur un index troue ne designe plus le meme creneau sept
       jours plus tot, il glisse — et la baseline naive saisonniere devient alors
       moins bonne que le predicteur zero, ce qui est un artefact et non un
       resultat.

    La valeur est donc retrouvee par jointure sur ``(produit, horodatage)``.
    Lorsque la periode de reference est absente du jeu, la prevision reste
    indefinie et la ligne sort du calcul d'erreur — jamais remplacee par zero.
    """
    if "_horodatage" not in df.columns:
        df = df.assign(_horodatage=horodatage(df, maille, config))

    source = df[["produit", "_horodatage", colonne_cible]].rename(
        columns={colonne_cible: "_valeur"}
    )
    source = source.assign(
        _horodatage=source["_horodatage"] + periodes * PAS_PAR_MAILLE[maille]
    )
    fusion = df[["produit", "_horodatage"]].merge(
        source, on=["produit", "_horodatage"], how="left", validate="one_to_one"
    )
    return pd.Series(
        fusion["_valeur"].astype("Float64").to_numpy(dtype="float64", na_value=np.nan),
        index=df.index,
    )


# --- Baselines elementaires, sur une serie ordonnee ---------------------------
#
# Ces fonctions travaillent sur une serie CONTIGUE (un produit, sans trou) et
# servent aux tests et aux usages unitaires. Le calcul multi-produits de
# calculer_baselines() passe, lui, par decalage_temporel().


def prediction_zero(serie: pd.Series) -> pd.Series:
    """Predit 0 partout. Test de vacuite."""
    return pd.Series(0.0, index=serie.index, dtype="float64")


def prediction_persistance(serie: pd.Series) -> pd.Series:
    """Valeur de la periode precedente. Legitime : l'horizon est t+1."""
    return serie.astype("Float64").shift(1).astype("float64")


def prediction_naif_saisonnier(serie: pd.Series, periode: int) -> pd.Series:
    """Meme periode du cycle precedent (672 / 168 / 7 selon la maille)."""
    return serie.astype("Float64").shift(periode).astype("float64")


def prediction_moyenne_mobile(
    serie: pd.Series, periode: int, cycles: int = 4
) -> pd.Series:
    """Moyenne des ``cycles`` dernieres occurrences hebdomadaires.

    A 15 minutes, decalages 672 / 1344 / 2016 / 2688 ; a l'heure 168 / 336 / 504
    / 672 ; au jour 7 / 14 / 21 / 28.

    Les occurrences inconnues sont ignorees et la moyenne porte sur celles qui
    restent — voir la regle documentee en tete de module. La prevision n'est
    indefinie que si les QUATRE occurrences manquent.
    """
    valeurs = serie.astype("Float64")
    decales = [valeurs.shift(periode * (k + 1)) for k in range(cycles)]
    return pd.concat(decales, axis=1).mean(axis=1, skipna=True).astype("float64")


def _lissage_exponentiel_niveau(valeurs: np.ndarray, alpha: float) -> np.ndarray:
    """Niveau du lissage exponentiel simple, en passe strict.

    Recurrence ``l[t] = alpha * y[t] + (1 - alpha) * l[t-1]``, initialisee a
    ``l[0] = y[0]``. La prevision de la periode ``t`` est ``l[t-1]`` : le niveau
    n'integre jamais la valeur qu'il sert a predire.

    C'est un filtre a reponse impulsionnelle infinie du premier ordre, calcule
    par ``scipy.signal.lfilter`` : une recurrence Python sur les 2 millions de
    lignes de la maille 15 minutes, repetee pour sept valeurs d'alpha et quatre
    plis, couterait plusieurs minutes pour un resultat identique.
    """
    from scipy.signal import lfilter

    if len(valeurs) == 0:
        return np.empty(0, dtype="float64")

    # zi porte l'etat initial : (1 - alpha) * y[0] donne bien l[0] = y[0].
    niveau = lfilter(
        [alpha], [1.0, -(1.0 - alpha)], valeurs, zi=np.array([(1.0 - alpha) * valeurs[0]])
    )[0]
    return np.asarray(niveau, dtype="float64")


def prediction_lissage_exponentiel(serie: pd.Series, alpha: float) -> pd.Series:
    """Lissage exponentiel simple, en passe strict, robuste aux inconnues.

    Les periodes a valeur inconnue **ne mettent pas le niveau a jour** : la
    recurrence est calculee sur la serie compactee, puis les previsions sont
    reportees sur la grille complete par report avant. Remplacer une inconnue par
    zero ferait chuter le niveau d'un incident technique, exactement la confusion
    que le contrat zero/NaN existe pour empecher.
    """
    valeurs = serie.astype("Float64")
    connues = valeurs.notna()
    resultat = pd.Series(np.nan, index=serie.index, dtype="float64")
    if not connues.any():
        return resultat

    compacte = valeurs[connues].to_numpy(dtype="float64")
    niveau = _lissage_exponentiel_niveau(compacte, alpha)
    # La prevision de la n-ieme observation connue est le niveau de la (n-1)-ieme.
    previsions = np.empty_like(niveau)
    previsions[0] = np.nan
    previsions[1:] = niveau[:-1]

    resultat.loc[connues] = previsions
    # Une periode masquee herite du dernier niveau connu : sa cible etant
    # inconnue, elle sera de toute facon exclue du calcul d'erreur.
    return resultat.ffill()


def ajuster_alpha(
    serie_entrainement: pd.Series, alphas: list[float], critere: str = "rmse"
) -> tuple[float, float]:
    """Choisit le parametre de lissage sur la periode d'entrainement.

    Le critere par defaut est le **RMSE** et non le MAE. Le MAE est minimise par
    la mediane conditionnelle, nulle des que l'intensite passe sous environ 0,7 :
    l'ajuster sur des produits creux pousserait le lissage vers zero partout,
    exactement le comportement que le projet cherche a eviter. Le RMSE vise la
    moyenne conditionnelle, coherente avec l'objectif de comptage.

    Returns
    -------
    tuple[float, float]
        L'alpha retenu et la valeur du critere associee.
    """
    reel = serie_entrainement.astype("Float64")
    meilleur, meilleure_valeur = alphas[0], np.inf

    for alpha in alphas:
        prevu = prediction_lissage_exponentiel(serie_entrainement, alpha)
        paires = pd.concat([reel, prevu], axis=1).dropna()
        if paires.empty:
            continue
        erreur = paires.iloc[:, 1] - paires.iloc[:, 0].astype("float64")
        valeur = (
            float(np.sqrt(np.mean(erreur**2))) if critere == "rmse"
            else float(np.mean(np.abs(erreur)))
        )
        if valeur < meilleure_valeur:
            meilleur, meilleure_valeur = alpha, valeur

    return meilleur, meilleure_valeur


# --- Application a un panel multi-produits ------------------------------------


def calculer_baselines(
    df: pd.DataFrame,
    config: dict,
    maille: str,
    alphas_par_produit: dict[str, float] | None = None,
    colonne_cible: str = "nb_transactions",
) -> pd.DataFrame:
    """Ajoute une colonne de prevision par baseline, calculee PAR PRODUIT.

    Le regroupement par produit est imperatif : sans lui, les dernieres periodes
    du produit A fuiraient dans les premieres du produit B, silencieusement.

    Le panel doit etre trie par ``(produit, date, creneau)`` — c'est ce que
    garantit :func:`src.models.data_preparation.charger_variables`.

    Parameters
    ----------
    alphas_par_produit : dict, optional
        Parametres de lissage deja ajustes sur l'entrainement. S'ils sont
        absents, la colonne du lissage exponentiel n'est pas produite : un alpha
        ajuste sur la periode evaluee serait une fuite.
    """
    periode = periode_saisonniere(config, maille)
    cycles = int(config["metriques"]["cycles_moyenne_mobile"])
    demandees = list(config["baselines"]["liste"])

    resultat = df.copy()
    if "_horodatage" not in resultat.columns:
        resultat["_horodatage"] = horodatage(resultat, maille, config)

    def decale(periodes: int) -> pd.Series:
        return decalage_temporel(resultat, periodes, maille, config, colonne_cible)

    if "zero" in demandees:
        resultat["pred_zero"] = 0.0
    if "persistance" in demandees:
        resultat["pred_persistance"] = decale(1)
    if "naif_saisonnier" in demandees:
        resultat["pred_naif_saisonnier"] = decale(periode)
    if "moyenne_mobile_4s" in demandees:
        decales = [decale(periode * (k + 1)) for k in range(cycles)]
        resultat["pred_moyenne_mobile_4s"] = (
            pd.concat(decales, axis=1).mean(axis=1, skipna=True).astype("float64")
        )

    if "lissage_exponentiel" in demandees and alphas_par_produit:
        resultat = ajouter_lissage(resultat, alphas_par_produit, colonne_cible)

    produites = [c for c in resultat.columns if c.startswith("pred_")]
    logger.info("Baselines calculees (%s) : %s", maille, produites)
    return resultat


def ajouter_lissage(
    df: pd.DataFrame,
    alphas_par_produit: dict[str, float],
    colonne_cible: str = "nb_transactions",
) -> pd.DataFrame:
    """Ajoute la seule colonne du lissage exponentiel, alphas deja ajustes.

    Isolee des quatre autres baselines parce qu'elle est la seule a dependre du
    pli : les quatre references deterministes se calculent une fois pour toutes,
    celle-ci se recalcule a chaque reajustement d'alpha.
    """
    resultat = df.copy()
    colonne = pd.Series(np.nan, index=resultat.index, dtype="float64")
    for produit, bloc in resultat.groupby("produit", observed=True):
        alpha = alphas_par_produit.get(str(produit))
        if alpha is None:
            continue
        colonne.loc[bloc.index] = prediction_lissage_exponentiel(
            bloc[colonne_cible], alpha
        ).to_numpy()
    resultat["pred_lissage_exponentiel"] = colonne
    return resultat


def ajuster_lissage_par_produit(
    entrainement: pd.DataFrame, config: dict, colonne_cible: str = "nb_transactions"
) -> pd.DataFrame:
    """Ajuste un alpha par produit, **sur la seule periode d'entrainement**.

    Ajuster sur la periode evaluee reviendrait a choisir le parametre en
    regardant la reponse : la baseline paraitrait meilleure qu'elle ne l'est, et
    la barre a franchir serait faussee vers le haut.
    """
    parametres = config["baselines"]["lissage_exponentiel"]
    alphas = [float(a) for a in parametres["alphas"]]
    critere = str(parametres.get("critere_ajustement", "rmse"))

    lignes = []
    for produit, bloc in entrainement.groupby("produit", observed=True):
        alpha, valeur = ajuster_alpha(bloc[colonne_cible], alphas, critere)
        lignes.append({"produit": str(produit), "alpha": alpha, f"{critere}_entrainement": valeur})
    return pd.DataFrame(lignes)


def colonnes_de_prevision(config: dict) -> dict[str, str]:
    """Correspondance nom de baseline -> nom de colonne de prevision."""
    return {nom: f"pred_{nom}" for nom in config["baselines"]["liste"]}
