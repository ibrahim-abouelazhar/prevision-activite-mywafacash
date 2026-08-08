"""Distribution de la cible, sparsite et cycle de vie (plan de travail 4.2).

Repond a la premiere moitie de la question de la session 4a : *a quelle
granularite chaque produit porte-t-il encore un signal ?*

Les valeurs ``pd.NA`` sont systematiquement exclues des denominateurs comme des
numerateurs : une part de creneaux non nuls se calcule sur les creneaux
OBSERVES, jamais sur la grille theorique.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.eda.chargement import agreger_par_heure, agreger_par_jour

logger = logging.getLogger(__name__)


def _part_non_nuls(valeurs: pd.Series) -> float:
    """Part (%) de valeurs strictement positives parmi les valeurs OBSERVEES."""
    observees = valeurs.notna().sum()
    if observees == 0:
        return float("nan")
    return round(100 * float((valeurs.fillna(0) > 0).sum()) / float(observees), 4)


def sparsite_par_produit(panel: pd.DataFrame) -> pd.DataFrame:
    """Part de creneaux non nuls aux TROIS granularites : 15 min, heure, jour.

    C'est le coeur de la session : un produit peut etre desesperement creux au
    pas de 15 minutes tout en portant un signal net au pas journalier. Le volume
    seul ne dit rien de la previsibilite (CDC section 10).

    Returns
    -------
    pandas.DataFrame
        Une ligne par produit : ``part_non_nuls_15min``, ``part_non_nuls_heure``,
        ``part_non_nuls_jour`` (en %), et les effectifs observes correspondants.
    """
    granularites = {
        "15min": panel[["produit", "nb_transactions"]],
        "heure": agreger_par_heure(panel),
        "jour": agreger_par_jour(panel),
    }

    colonnes = {}
    for suffixe, table in granularites.items():
        groupes = table.groupby("produit", observed=True)["nb_transactions"]
        colonnes[f"part_non_nuls_{suffixe}"] = groupes.apply(_part_non_nuls)
        colonnes[f"observes_{suffixe}"] = groupes.apply(lambda s: int(s.notna().sum()))

    resultat = pd.DataFrame(colonnes)
    resultat.index = resultat.index.astype(str)
    resultat = resultat.rename_axis("produit").reset_index()

    logger.info("Sparsite calculee pour %d produits aux 3 granularites", len(resultat))
    return resultat


def distribution_par_produit(panel: pd.DataFrame) -> pd.DataFrame:
    """Statistiques de distribution de la cible, par produit.

    Calculees deux fois : sur TOUS les creneaux observes (zeros compris) et sur
    les seuls creneaux ACTIFS. La comparaison des deux est ce qui revele une
    serie intermittente — moyenne globale ecrasee par les zeros, moyenne active
    tres superieure.

    Le **ratio variance / moyenne** est calcule sur l'ensemble des creneaux
    observes. Il porte a consequence : le CDC section 5.4 retient l'objectif
    **Poisson**, qui suppose variance ~ moyenne (ratio ~ 1). Un ratio nettement
    superieur signale une **surdispersion** et remettrait ce choix en cause au
    profit d'une binomiale negative ou d'un objectif Tweedie. Ce module ne
    tranche pas : c'est une decision de modelisation pour l'etape 8.
    """
    lignes = []
    for produit, groupe in panel.groupby("produit", observed=True):
        valeurs = groupe["nb_transactions"].dropna().astype("int64")
        actifs = valeurs[valeurs > 0]

        moyenne = float(valeurs.mean()) if len(valeurs) else float("nan")
        variance = float(valeurs.var(ddof=1)) if len(valeurs) > 1 else float("nan")
        ratio = variance / moyenne if moyenne and moyenne > 0 else float("nan")

        lignes.append(
            {
                "produit": str(produit),
                "volume_total": int(valeurs.sum()),
                "moyenne": round(moyenne, 4),
                "variance": round(variance, 4),
                "ratio_variance_moyenne": round(ratio, 3) if np.isfinite(ratio) else np.nan,
                "mediane": float(valeurs.median()) if len(valeurs) else np.nan,
                "q90": float(valeurs.quantile(0.90)) if len(valeurs) else np.nan,
                "q99": float(valeurs.quantile(0.99)) if len(valeurs) else np.nan,
                "maximum": int(valeurs.max()) if len(valeurs) else 0,
                "moyenne_si_actif": round(float(actifs.mean()), 4) if len(actifs) else np.nan,
                "mediane_si_actif": float(actifs.median()) if len(actifs) else np.nan,
                "q90_si_actif": float(actifs.quantile(0.90)) if len(actifs) else np.nan,
            }
        )

    return pd.DataFrame(lignes)


def fenetre_active(
    volume_journalier: pd.Series,
    seuil_ratio: float = 0.10,
    fenetre: int = 28,
    nom: str | None = None,
) -> dict:
    """Bornes de la periode ou le produit est reellement en service.

    POURQUOI cette notion est necessaire. Les statistiques de sparsite de la
    session 4a ont ete calculees sur l'historique COMPLET. Or plusieurs produits
    ne sont pas stationnaires : certains s'eteignent en cours de periode,
    d'autres naissent tardivement. Appliquer une statistique de periode a une
    serie non stationnaire biaise le classement dans les deux sens :

    * un produit **eteint** garde une bonne statistique globale, heritee de ses
      mois d'activite — il est donc SURclasse (cas ``Micro Paiement``) ;
    * un produit **naissant** voit sa statistique ecrasee par les mois ou il
      n'existait pas — il est donc SOUSclasse.

    Methode : volume glissant sur ``fenetre`` jours ; la fenetre active court du
    premier au dernier jour ou ce volume atteint ``seuil_ratio`` fois sa mediane
    sur la periode d'activite. Le seuil est volontairement bas (10 %) : il s'agit
    de distinguer le service en marche du residu, pas de detecter un ralentissement.

    La borne de fin ainsi obtenue est une **date d'effondrement**, distincte de
    la date de derniere transaction : quelques operations residuelles ne suffisent
    pas a considerer un service comme actif.
    """
    serie = volume_journalier.dropna()
    resultat = {"produit": nom or str(volume_journalier.name)}
    actifs = serie[serie > 0]
    if actifs.empty:
        resultat.update({"debut_actif": pd.NaT, "fin_active": pd.NaT,
                         "jours_fenetre_active": 0, "tronquee": False})
        return resultat

    glissant = serie.rolling(fenetre, min_periods=1).sum()
    # Reference : mediane du volume glissant sur la seule plage d'activite brute.
    plage = glissant.loc[actifs.index[0]:actifs.index[-1]]
    reference = float(plage.median())
    if reference <= 0:
        debut, fin = actifs.index[0], actifs.index[-1]
    else:
        en_service = plage[plage >= seuil_ratio * reference]
        if en_service.empty:
            debut, fin = actifs.index[0], actifs.index[-1]
        else:
            # Le volume glissant est retrospectif : sa premiere occurrence au-dessus
            # du seuil couvre les `fenetre` jours precedents, d'ou le recul.
            debut = max(actifs.index[0], en_service.index[0] - pd.Timedelta(days=fenetre - 1))
            fin = en_service.index[-1]

    resultat.update({
        "debut_actif": debut,
        "fin_active": fin,
        "premiere_transaction": actifs.index[0],
        "derniere_transaction": actifs.index[-1],
        "jours_fenetre_active": int((fin - debut).days) + 1,
        "jours_historique": len(serie),
        "tronquee": bool(debut > serie.index[0] or fin < serie.index[-1]),
        "volume_hors_fenetre": int(serie[(serie.index < debut) | (serie.index > fin)].sum()),
    })
    return resultat


def fenetres_actives(volumes: dict[str, pd.Series], **kwargs) -> pd.DataFrame:
    """Fenetre active de chaque produit."""
    table = pd.DataFrame([fenetre_active(v, nom=p, **kwargs) for p, v in volumes.items()])
    logger.info(
        "Fenetres actives : %d produits, dont %d tronques",
        len(table),
        int(table["tronquee"].sum()),
    )
    return table


def restreindre_aux_fenetres_actives(
    panel: pd.DataFrame, fenetres: pd.DataFrame
) -> pd.DataFrame:
    """Ne conserve, pour chaque produit, que les lignes de sa fenetre active.

    Permet de recalculer les statistiques de sparsite sur la periode ou le
    produit etait effectivement en service, plutot que sur l'historique complet.
    """
    bornes = fenetres.set_index("produit")[["debut_actif", "fin_active"]]
    nom = panel["produit"].astype(str)
    debut = nom.map(bornes["debut_actif"])
    fin = nom.map(bornes["fin_active"])
    garde = (panel["date"] >= debut) & (panel["date"] <= fin)
    logger.info(
        "Restriction aux fenetres actives : %d lignes sur %d conservees (%.1f %%)",
        int(garde.sum()),
        len(panel),
        100 * garde.mean(),
    )
    return panel[garde.fillna(False)].copy()


def cycle_de_vie_par_produit(panel: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Naissance, extinction et continuite d'activite, par produit.

    Les ruptures de regime sont un risque identifie au CDC section 10 : un
    produit eteint depuis des mois ou apparu en cours de periode ne peut pas
    etre appris sur toute la fenetre. Les seuils viennent de
    ``eda.cycle_de_vie`` dans la configuration.

    Statuts possibles : ``actif``, ``eteint``, ``naissant``, ``naissant_eteint``.
    """
    fenetre_fin = config["eda"]["cycle_de_vie"]["fenetre_extinction_jours"]
    fenetre_debut = config["eda"]["cycle_de_vie"]["fenetre_naissance_jours"]

    debut_periode = panel["date"].min()
    fin_periode = panel["date"].max()
    nb_jours_periode = panel["date"].nunique()

    lignes = []
    for produit, groupe in panel.groupby("produit", observed=True):
        actifs = groupe.loc[groupe["nb_transactions"].fillna(0) > 0, "date"]
        if len(actifs) == 0:
            lignes.append(
                {
                    "produit": str(produit),
                    "premiere_transaction": pd.NaT,
                    "derniere_transaction": pd.NaT,
                    "nb_jours_actifs": 0,
                    "part_jours_actifs_pct": 0.0,
                    "silence_final_jours": nb_jours_periode,
                    "demarrage_tardif_jours": nb_jours_periode,
                    "statut_cycle_de_vie": "eteint",
                }
            )
            continue

        premiere, derniere = actifs.min(), actifs.max()
        silence_final = (fin_periode - derniere).days
        demarrage_tardif = (premiere - debut_periode).days

        eteint = silence_final >= fenetre_fin
        naissant = demarrage_tardif >= fenetre_debut
        statut = (
            "naissant_eteint"
            if (eteint and naissant)
            else "eteint"
            if eteint
            else "naissant"
            if naissant
            else "actif"
        )

        lignes.append(
            {
                "produit": str(produit),
                "premiere_transaction": premiere,
                "derniere_transaction": derniere,
                "nb_jours_actifs": int(actifs.nunique()),
                "part_jours_actifs_pct": round(100 * actifs.nunique() / nb_jours_periode, 2),
                "silence_final_jours": int(silence_final),
                "demarrage_tardif_jours": int(demarrage_tardif),
                "statut_cycle_de_vie": statut,
            }
        )

    return pd.DataFrame(lignes)
