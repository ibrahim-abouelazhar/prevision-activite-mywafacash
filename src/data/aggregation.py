"""Agregation du fichier brut en panel produit x date x creneau de 15 minutes.

Role (cahier des charges section 5.1 — plan de travail etape 3) : lire
``data/raw/MyWafacash.csv`` par blocs, compter les transactions par
``(produit, date, slot)``, completer la grille cartesienne complete et
sauvegarder ``data/processed/panel_15min.parquet``.

Perimetre
---------
AUCUN filtrage de produit n'est applique par defaut
(``perimetre.filtrer_a_l_agregation: false``) : les 46 libelles nettoyes
entrent tous dans le panel. Le seuil de 300 lignes de l'encadrant alimente la
colonne **informative** ``dans_perimetre`` et le diagnostic produits ; il ne
retire aucune ligne. La decision de perimetre est reportee a l'issue de l'EDA
(CDC 4.2).

Contrat zero / NaN — a ne jamais confondre
------------------------------------------
Deux valeurs signifient deux choses opposees dans ``nb_transactions`` :

* ``0``   : absence REELLE d'activite. Le creneau existe, aucune transaction
  n'y a eu lieu. Produit par la completion de grille (:func:`completer_grille`).
* ``NaN`` : valeur INCONNUE. Le creneau est couvert par une anomalie declaree
  (panne, journee incomplete) ; la valeur reelle n'est pas observable et sera
  exclue du calcul d'erreur a l'evaluation. Produit par
  :func:`appliquer_masque_anomalies`, qui pose aussi ``donnee_suspecte=True``.

L'ORDRE EST IMPERATIF : completer la grille a zero D'ABORD, appliquer le
masque d'anomalies ENSUITE. Dans l'ordre inverse, la completion de grille
remplirait a zero les creneaux mis a NaN — un incident technique deviendrait
une absence d'activite, et les fenetres glissantes de l'etape 5 propageraient
de faux zeros.

Usage
-----
    python -m src.data.aggregation
    python -m src.data.aggregation --sans-controle-independant
"""

from __future__ import annotations

import argparse
import logging
from collections import Counter
from collections.abc import Iterable, Iterator
from pathlib import Path

import pandas as pd

from src.config_loader import fixer_graines, load_config
from src.data.load_data import compter_lignes_brutes_par_produit, lire_blocs

logger = logging.getLogger(__name__)

# Cle metier du panel : une ligne et une seule par combinaison.
CLE_PANEL = ["produit", "date", "slot"]

# Colonnes finales du panel, dans l'ordre (CDC 4.3 + plan de travail 3.4).
COLONNES_PANEL = [*CLE_PANEL, "nb_transactions", "dans_perimetre", "donnee_suspecte"]

# Nombre de blocs agreges avant fusion intermediaire. Borne la memoire sans
# refaire un groupby a chaque bloc.
_BLOCS_PAR_FUSION = 8

MINUTES_PAR_JOUR = 24 * 60


def calculer_slot(horodatage: pd.Series, slots_par_jour: int = 96) -> pd.Series:
    """Index du creneau de 15 minutes dans la journee, convention 1 a 96.

    ``slot = (heure * 60 + minute) // duree_creneau + 1``, ou ``duree_creneau``
    vaut ``1440 / slots_par_jour``.

    Bornes : ``00:00:00`` et ``00:14:59`` -> 1 ; ``00:15:00`` -> 2 ;
    ``23:59:59`` -> 96. Les secondes sont ignorees : elles ne peuvent jamais
    faire basculer un horodatage vers le creneau suivant.
    """
    if MINUTES_PAR_JOUR % slots_par_jour != 0:
        raise ValueError(
            f"slots_par_jour={slots_par_jour} ne divise pas les {MINUTES_PAR_JOUR} "
            "minutes d'une journee : la grille ne serait pas reguliere."
        )
    duree_creneau = MINUTES_PAR_JOUR // slots_par_jour
    minutes = horodatage.dt.hour * 60 + horodatage.dt.minute
    return (minutes // duree_creneau + 1).astype("int16")


def nettoyer_libelles(libelles: pd.Series) -> pd.Series:
    """Neutralise les espaces parasites en fin (et debut) de chaine.

    Risque n 1 du CDC section 10 : sans ce nettoyage, ``"RETRAIT "`` et
    ``"RETRAIT"`` deviennent deux produits distincts — l'un des deux passant
    sous le seuil et disparaissant silencieusement du perimetre.
    """
    return libelles.astype("string").str.strip()


def agreger_bloc(bloc: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Agrege UN bloc de transactions unitaires par ``(produit, date, slot)``.

    Une ligne du fichier vaut une transaction : aucun dedoublonnage, meme sur
    ``MN_ref_op`` (CDC 4.1 — les jambes emission et reception d'un meme
    transfert sont deux produits distincts).

    Le bloc doit porter la colonne ``_horodatage`` produite par
    :func:`src.data.load_data.lire_blocs`.
    """
    col = config["donnees"]["colonnes"]
    slots_par_jour = config["grille"]["slots_par_jour"]

    intermediaire = pd.DataFrame(
        {
            "produit": nettoyer_libelles(bloc[col["produit"]]),
            "date": bloc["_horodatage"].dt.normalize(),
            "slot": calculer_slot(bloc["_horodatage"], slots_par_jour),
        }
    )

    if config["donnees"]["inclure_montant"]:
        # CDC 4.3 : branchement prevu pour l'integration ulterieure du montant.
        intermediaire["montant"] = bloc[col["montant"]].astype("float64")
        agrege = intermediaire.groupby(CLE_PANEL, observed=True, dropna=False)["montant"].agg(
            nb_transactions="size", montant_total="sum"
        )
        return agrege.reset_index()

    agrege = (
        intermediaire.groupby(CLE_PANEL, observed=True, dropna=False)
        .size()
        .rename("nb_transactions")
        .reset_index()
    )
    return agrege


def _fusionner(agregats: list[pd.DataFrame]) -> pd.DataFrame:
    """Somme une liste d'agregats partiels sur la cle du panel."""
    colonnes_valeurs = [c for c in agregats[0].columns if c not in CLE_PANEL]
    return (
        pd.concat(agregats, ignore_index=True)
        .groupby(CLE_PANEL, observed=True, dropna=False)[colonnes_valeurs]
        .sum()
        .reset_index()
    )


def agreger_source(
    config: dict, blocs: Iterable[pd.DataFrame] | None = None
) -> tuple[pd.DataFrame, dict]:
    """Agrege l'integralite du fichier source, bloc par bloc.

    Chaque bloc est agrege PUIS somme aux precedents : les blocs bruts ne sont
    jamais concatenes (le fichier ne tient pas en memoire).

    Parameters
    ----------
    config : dict
        Configuration chargee par ``load_config``.
    blocs : iterable de DataFrame, optionnel
        Source de blocs a utiliser a la place du fichier reel. Reserve aux
        tests, qui n'ouvrent jamais data/raw/.

    Returns
    -------
    tuple[pandas.DataFrame, dict]
        - l'agregat ``(produit, date, slot, nb_transactions[, montant_total])``,
          restreint aux creneaux reellement actifs ;
        - un dictionnaire de statistiques de lecture, dont l'effet du nettoyage
          des libelles (``libelles_bruts``, ``libelles_nettoyes``,
          ``groupes_fusionnes``).
    """
    iterateur: Iterator[pd.DataFrame] = iter(
        blocs if blocs is not None else lire_blocs(config)
    )
    col_produit = config["donnees"]["colonnes"]["produit"]

    partiels: list[pd.DataFrame] = []
    accumule: pd.DataFrame | None = None
    lignes_lues = 0
    libelles_bruts: Counter = Counter()

    for numero, bloc in enumerate(iterateur, start=1):
        lignes_lues += len(bloc)
        libelles_bruts.update(bloc[col_produit].dropna().value_counts().to_dict())
        partiels.append(agreger_bloc(bloc, config))

        if numero % _BLOCS_PAR_FUSION == 0:
            accumule = _fusionner(([accumule] if accumule is not None else []) + partiels)
            partiels = []
            logger.info(
                "Fusion intermediaire apres %d blocs : %d creneaux actifs",
                numero,
                len(accumule),
            )

    restants = ([accumule] if accumule is not None else []) + partiels
    if not restants:
        raise ValueError("Aucun bloc lu : le fichier source est vide ou illisible.")
    agregat = _fusionner(restants)

    # Effet mesure du nettoyage des libelles
    nettoyes: Counter = Counter()
    for libelle, nb in libelles_bruts.items():
        nettoyes[libelle.strip()] += nb
    groupes_fusionnes = {
        propre: sorted(b for b in libelles_bruts if b.strip() == propre)
        for propre in nettoyes
        if len({b for b in libelles_bruts if b.strip() == propre}) > 1
    }

    stats = {
        "lignes_lues": lignes_lues,
        "creneaux_actifs": len(agregat),
        "libelles_bruts": libelles_bruts,
        "libelles_nettoyes": nettoyes,
        "groupes_fusionnes": groupes_fusionnes,
    }
    logger.info(
        "Agregation terminee : %d lignes lues -> %d creneaux actifs | "
        "%d libelles bruts -> %d libelles nettoyes (%d groupes fusionnes)",
        lignes_lues,
        len(agregat),
        len(libelles_bruts),
        len(nettoyes),
        len(groupes_fusionnes),
    )
    return agregat, stats


def completer_grille(
    agregat: pd.DataFrame,
    config: dict,
    produits: Iterable[str] | None = None,
    dates: pd.DatetimeIndex | None = None,
) -> pd.DataFrame:
    """Reconstruit la grille cartesienne complete produits x dates x creneaux.

    Les creneaux sans transaction n'existent pas dans le fichier source : ils
    sont crees ici avec ``nb_transactions = 0`` — y compris les journees
    entierement inactives d'un produit. Sans cette completion, tous les lags
    et fenetres glissantes de l'etape 5 seraient faux.

    ``nb_transactions`` est type en ENTIER NULLABLE ``Int32`` : le remplissage
    n'introduit aucun flottant, et le type porte deja ``pd.NA`` sans changer de
    nature lorsqu'un masque d'anomalie est applique ensuite
    (:func:`appliquer_masque_anomalies`). C'est le type contractuel du panel :
    il traverse l'aller-retour Parquet a l'identique, ce que ``int32`` ne
    permettrait pas des qu'une valeur manque.

    Parameters
    ----------
    produits : iterable de str, optionnel
        Liste complete des produits. Par defaut, ceux presents dans l'agregat.
    dates : DatetimeIndex, optionnel
        Calendrier complet. Par defaut, ``donnees.date_debut`` ..
        ``donnees.date_fin`` de la configuration.

    Raises
    ------
    ValueError
        Si la grille demandee ne couvre pas toutes les lignes de l'agregat :
        le reindex les perdrait silencieusement.
    """
    slots_par_jour = config["grille"]["slots_par_jour"]
    if dates is None:
        dates = pd.date_range(
            config["donnees"]["date_debut"], config["donnees"]["date_fin"], freq="D"
        )
    dates = pd.DatetimeIndex(dates)
    produits = sorted(produits if produits is not None else agregat["produit"].unique())
    slots = range(1, slots_par_jour + 1)

    hors_grille = agregat[
        ~agregat["produit"].isin(produits)
        | ~agregat["date"].isin(dates)
        | ~agregat["slot"].between(1, slots_par_jour)
    ]
    if len(hors_grille) > 0:
        raise ValueError(
            f"La grille demandee ne couvre pas toutes les donnees : "
            f"{len(hors_grille)} ligne(s) de l'agregat en sortent "
            f"(produits/dates/slots hors bornes). Exemple : "
            f"{hors_grille.iloc[0].to_dict()}"
        )

    grille = pd.MultiIndex.from_product([produits, dates, slots], names=CLE_PANEL)
    colonnes_valeurs = [c for c in agregat.columns if c not in CLE_PANEL]

    panel = (
        agregat.set_index(CLE_PANEL)[colonnes_valeurs]
        .reindex(grille)
        .reset_index()
    )
    panel["nb_transactions"] = panel["nb_transactions"].fillna(0).astype("Int32")
    if "montant_total" in panel.columns:
        # Un montant total de zero sur un creneau sans transaction est exact.
        panel["montant_total"] = panel["montant_total"].fillna(0.0).astype("float64")
        panel["montant_moyen"] = (
            panel["montant_total"] / panel["nb_transactions"].where(panel["nb_transactions"] > 0)
        )

    panel["produit"] = panel["produit"].astype("category")
    panel["slot"] = panel["slot"].astype("int16")

    attendu = len(produits) * len(dates) * slots_par_jour
    logger.info(
        "Grille completee : %d produits x %d dates x %d creneaux = %d lignes",
        len(produits),
        len(dates),
        slots_par_jour,
        len(panel),
    )
    if len(panel) != attendu:
        raise ValueError(f"Grille incoherente : {len(panel)} lignes au lieu de {attendu}.")
    return panel


def ajouter_dans_perimetre(
    panel: pd.DataFrame, lignes_par_produit: pd.Series, seuil: int
) -> pd.DataFrame:
    """Ajoute la colonne booleenne INFORMATIVE ``dans_perimetre``.

    Elle ne filtre RIEN. Elle documente le critere de l'encadrant (produits de
    moins de ``seuil`` lignes sur la periode) et permettra de reproduire son
    perimetre en une ligne le jour ou la decision sera tranchee, a l'issue de
    l'EDA (CDC 4.2).
    """
    retenus = set(lignes_par_produit[lignes_par_produit >= seuil].index)
    panel = panel.copy()
    panel["dans_perimetre"] = panel["produit"].astype(str).isin(retenus)
    logger.info(
        "dans_perimetre (seuil %d lignes) : %d produits a True, %d a False — "
        "AUCUNE ligne n'est filtree",
        seuil,
        len(retenus),
        panel["produit"].nunique() - len(retenus),
    )
    return panel


def appliquer_masque_anomalies(
    panel: pd.DataFrame,
    periodes: Iterable,
    produits: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Met a NaN — JAMAIS a zero — les creneaux declares suspects.

    A APPELER APRES :func:`completer_grille`, jamais avant. Voir le contrat
    zero/NaN documente en tete de module : un zero de grille est une absence
    reelle d'activite, un NaN d'anomalie est une valeur inconnue. Inverser
    l'ordre ferait ecraser les NaN par des zeros lors de la completion.

    Parameters
    ----------
    periodes : iterable
        Chaque element vaut soit une date ``"AAAA-MM-JJ"`` (journee entiere),
        soit un triplet ``(date, slot_debut, slot_fin)`` bornes incluses.
    produits : iterable de str, optionnel
        Restreint le masque a ces produits. ``None`` ou liste vide : tous.

    Returns
    -------
    pandas.DataFrame
        Copie du panel. ``nb_transactions`` est deja en entier nullable
        ``Int32`` a la sortie de :func:`completer_grille` : poser ``pd.NA`` ne
        change donc jamais son type, et un creneau masque reste distinguable
        d'un creneau a zero.
    """
    panel = panel.copy()
    if "donnee_suspecte" not in panel.columns:
        panel["donnee_suspecte"] = False

    periodes = list(periodes or [])
    if not periodes:
        logger.info("Aucune periode suspecte declaree : panel inchange.")
        return panel

    colonnes_a_masquer = [
        c for c in ("nb_transactions", "montant_total", "montant_moyen") if c in panel.columns
    ]
    masque_total = pd.Series(False, index=panel.index)

    for periode in periodes:
        produits_entree = produits
        if isinstance(periode, dict):
            # Schema issu de la sous-etape 4.9 : chaque entree porte ses propres
            # produits, ce qui permet d'exprimer un incident limite a un libelle.
            # `["*"]` designe un incident plateforme, donc tous les produits.
            date = periode["date"]
            slot_debut, slot_fin = periode["slot_debut"], periode["slot_fin"]
            declares = periode.get("produits") or ["*"]
            produits_entree = None if "*" in declares else declares
        elif isinstance(periode, str):
            date, slot_debut, slot_fin = periode, None, None
        elif isinstance(periode, (list, tuple)) and len(periode) == 3:
            date, slot_debut, slot_fin = periode
        else:
            raise ValueError(
                f"Periode suspecte malformee : {periode!r}. Attendu : "
                "'AAAA-MM-JJ', ('AAAA-MM-JJ', slot_debut, slot_fin), ou un "
                "dictionnaire {date, slot_debut, slot_fin, produits, motif}."
            )

        masque = panel["date"] == pd.Timestamp(date)
        if slot_debut is not None:
            masque &= panel["slot"].between(int(slot_debut), int(slot_fin))
        if produits_entree:
            masque &= panel["produit"].astype(str).isin(list(produits_entree))
        masque_total |= masque

    # Defensif : `completer_grille` produit deja de l'Int32, mais un appelant
    # pourrait fournir un panel en int32 numpy, incapable de porter pd.NA —
    # l'affectation le convertirait alors silencieusement en float64.
    if "nb_transactions" in colonnes_a_masquer:
        panel["nb_transactions"] = panel["nb_transactions"].astype("Int32")

    panel.loc[masque_total, colonnes_a_masquer] = pd.NA
    panel.loc[masque_total, "donnee_suspecte"] = True

    logger.info(
        "Masque d'anomalies applique : %d creneaux mis a NaN sur %d periodes declarees",
        int(masque_total.sum()),
        len(periodes),
    )
    return panel


def construire_diagnostic_produits(
    panel: pd.DataFrame, lignes_par_produit: pd.Series, seuil: int
) -> pd.DataFrame:
    """Tableau de decision du perimetre, une ligne par produit.

    Alimente la discussion de perimetre a l'EDA (plan de travail 4.2). Ce
    module ne DECIDE rien : il fournit les chiffres.
    """
    lignes = []
    for produit, groupe in panel.groupby("produit", observed=True):
        valeurs = groupe["nb_transactions"]
        non_nuls = valeurs[valeurs.fillna(0) > 0]
        actifs = groupe.loc[valeurs.fillna(0) > 0, "date"]
        total = int(lignes_par_produit.get(str(produit), 0))
        lignes.append(
            {
                "produit": str(produit),
                "nb_lignes_total": total,
                "nb_creneaux_grille": len(groupe),
                "nb_creneaux_non_nuls": len(non_nuls),
                "part_creneaux_non_nuls_pct": round(100 * len(non_nuls) / len(groupe), 4),
                "mediane_creneaux_non_nuls": float(non_nuls.median()) if len(non_nuls) else 0.0,
                "max_creneaux_non_nuls": int(non_nuls.max()) if len(non_nuls) else 0,
                "nb_jours_actifs": int(actifs.nunique()),
                "premiere_transaction": actifs.min().date() if len(actifs) else None,
                "derniere_transaction": actifs.max().date() if len(actifs) else None,
                "dans_perimetre": total >= seuil,
            }
        )

    diagnostic = pd.DataFrame(lignes).sort_values("nb_lignes_total", ascending=False)
    return diagnostic.reset_index(drop=True)


def controler_integrite(
    panel: pd.DataFrame,
    config: dict,
    lignes_par_produit: pd.Series,
    comptage_independant: pd.Series | None = None,
) -> dict:
    """Controles d'integrite du panel (plan de travail 3.3).

    Leve ``ValueError`` au premier controle en echec : un panel silencieusement
    faux contaminerait toutes les etapes aval.
    """
    slots_par_jour = config["grille"]["slots_par_jour"]
    dates = pd.date_range(
        config["donnees"]["date_debut"], config["donnees"]["date_fin"], freq="D"
    )
    nb_produits = panel["produit"].nunique()
    attendu = nb_produits * len(dates) * slots_par_jour

    resultats: dict = {
        "nb_produits": nb_produits,
        "nb_dates": len(dates),
        "slots_par_jour": slots_par_jour,
        "lignes_attendues": attendu,
        "lignes_obtenues": len(panel),
    }

    if len(panel) != attendu:
        raise ValueError(
            f"Nombre de lignes du panel : {len(panel)} au lieu de {attendu} attendues "
            f"({nb_produits} produits x {len(dates)} dates x {slots_par_jour} creneaux)."
        )

    doublons = int(panel.duplicated(subset=CLE_PANEL).sum())
    resultats["doublons_cle"] = doublons
    if doublons:
        raise ValueError(f"{doublons} doublon(s) sur la cle {CLE_PANEL}.")

    dates_panel = pd.DatetimeIndex(panel["date"].unique()).sort_values()
    resultats["date_min"] = dates_panel.min()
    resultats["date_max"] = dates_panel.max()
    manquantes = dates.difference(dates_panel)
    resultats["jours_manquants"] = len(manquantes)
    if len(manquantes):
        raise ValueError(f"{len(manquantes)} jour(s) absent(s) de la grille : {list(manquantes[:5])}")

    slots_panel = set(panel["slot"].unique())
    attendus_slots = set(range(1, slots_par_jour + 1))
    if slots_panel != attendus_slots:
        raise ValueError(
            f"Creneaux incoherents : {sorted(attendus_slots - slots_panel)} absents, "
            f"{sorted(slots_panel - attendus_slots)} en trop."
        )

    total_panel = int(panel["nb_transactions"].fillna(0).sum())
    total_lu = int(lignes_par_produit.sum())
    resultats["total_panel"] = total_panel
    resultats["total_lignes_lues"] = total_lu
    if total_panel != total_lu:
        raise ValueError(
            f"Conservation rompue : {total_panel} transactions dans le panel contre "
            f"{total_lu} lignes agregees ({total_panel - total_lu:+d})."
        )

    if comptage_independant is not None:
        par_produit_panel = (
            panel.groupby("produit", observed=True)["nb_transactions"].sum().astype("int64")
        )
        par_produit_panel.index = par_produit_panel.index.astype(str)
        ecarts = par_produit_panel.subtract(comptage_independant, fill_value=0)
        ecarts = ecarts[ecarts != 0]
        resultats["total_independant"] = int(comptage_independant.sum())
        resultats["produits_en_ecart"] = len(ecarts)
        if len(ecarts):
            raise ValueError(
                "Recoupement independant en echec — ecarts par produit :\n"
                f"{ecarts.to_string()}"
            )
        logger.info(
            "Recoupement independant OK : %d transactions, %d produits, aucun ecart",
            int(comptage_independant.sum()),
            len(comptage_independant),
        )

    logger.info(
        "Controles d'integrite OK | %d lignes (%d x %d x %d) | 0 doublon | "
        "total conserve = %d",
        len(panel),
        nb_produits,
        len(dates),
        slots_par_jour,
        total_panel,
    )
    return resultats


def sauvegarder_panel(panel: pd.DataFrame, config: dict) -> Path:
    """Ecrit le panel en Parquet (et en CSV si ``chemins.panel_csv`` est defini)."""
    chemin = Path(config["chemins"]["panel_parquet"])
    chemin.parent.mkdir(parents=True, exist_ok=True)
    panel[[c for c in COLONNES_PANEL if c in panel.columns] +
          [c for c in panel.columns if c not in COLONNES_PANEL]].to_parquet(chemin, index=False)
    logger.info("Panel sauvegarde : %s (%d lignes)", chemin, len(panel))

    chemin_csv = config["chemins"].get("panel_csv")
    if chemin_csv:
        Path(chemin_csv).parent.mkdir(parents=True, exist_ok=True)
        panel.to_csv(chemin_csv, index=False)
        logger.info("Copie CSV (non versionnee) : %s", chemin_csv)
    return chemin


def construire_panel(
    config: dict,
    blocs: Iterable[pd.DataFrame] | None = None,
    comptage_independant: pd.Series | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Chaine complete : agregation -> grille -> perimetre -> anomalies -> controles.

    Returns
    -------
    tuple
        ``(panel, diagnostic_produits, statistiques)``.
    """
    agregat, stats = agreger_source(config, blocs=blocs)

    lignes_par_produit = (
        agregat.groupby("produit", observed=True)["nb_transactions"].sum().astype("int64")
    )
    lignes_par_produit.index = lignes_par_produit.index.astype(str)
    seuil = config["perimetre"]["seuil_min_lignes_produit"]

    if config["perimetre"]["filtrer_a_l_agregation"]:
        retenus = lignes_par_produit[lignes_par_produit >= seuil].index
        logger.warning(
            "FILTRAGE ACTIF (perimetre.filtrer_a_l_agregation=true) : %d produits sur %d "
            "sont EXCLUS du panel. Le reglage de reference est 'false'.",
            len(lignes_par_produit) - len(retenus),
            len(lignes_par_produit),
        )
        agregat = agregat[agregat["produit"].astype(str).isin(set(retenus))]
        produits = sorted(retenus)
    else:
        produits = sorted(lignes_par_produit.index)

    # 1. Grille complete, zeros explicites.
    panel = completer_grille(agregat, config, produits=produits)
    # 2. Colonne informative de perimetre (ne filtre rien).
    panel = ajouter_dans_perimetre(panel, lignes_par_produit, seuil)

    # 3. Controles d'integrite AVANT le masque d'anomalies. La conservation est
    #    une propriete de l'agregation et de la completion ; le masque retire
    #    ensuite DELIBEREMENT des valeurs (elles deviennent inconnues), ce qui
    #    ferait echouer a tort un controle de conservation applique apres lui.
    lignes_panel = lignes_par_produit.loc[list(produits)]
    comptage_panel = (
        comptage_independant[comptage_independant.index.isin(produits)]
        if comptage_independant is not None
        else None
    )
    stats["controles"] = controler_integrite(
        panel, config, lignes_panel, comptage_independant=comptage_panel
    )

    # 4. Masque d'anomalies APRES la completion — voir le contrat zero/NaN en
    #    tete de module. Il ne modifie ni le nombre de lignes, ni la cle, ni les
    #    bornes de dates : les controles structurels ci-dessus restent valides.
    total_avant = int(panel["nb_transactions"].sum())
    panel = appliquer_masque_anomalies(
        panel,
        config["anomalies"]["periodes_suspectes"],
        produits=config["anomalies"].get("produits_concernes"),
    )
    stats["controles"]["creneaux_suspects"] = int(panel["donnee_suspecte"].sum())
    stats["controles"]["transactions_masquees"] = total_avant - int(
        panel["nb_transactions"].fillna(0).sum()
    )

    diagnostic = construire_diagnostic_produits(panel, lignes_panel, seuil)
    stats["lignes_par_produit"] = lignes_par_produit
    return panel, diagnostic, stats


def main(chemin_config: str = "config/config.yaml", controle_independant: bool = True) -> None:
    """Point d'entree CLI, idempotent : deux executions produisent le meme panel."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
    )
    config = load_config(chemin_config)
    fixer_graines(config)

    comptage = None
    if controle_independant:
        # Passe supplementaire sur le fichier brut, par un chemin de code
        # DIFFERENT de l'agregateur (lecture binaire, sans pandas).
        brut, total, malformees = compter_lignes_brutes_par_produit(config)
        if malformees:
            logger.warning("%d ligne(s) brute(s) malformee(s) ignoree(s)", malformees)
        nettoye: Counter = Counter()
        for libelle, nb in brut.items():
            nettoye[libelle.strip()] += nb
        comptage = pd.Series(nettoye, dtype="int64").sort_index()
        logger.info("Comptage independant : %d lignes, %d produits", total, len(comptage))

    panel, diagnostic, stats = construire_panel(config, comptage_independant=comptage)

    sauvegarder_panel(panel, config)
    chemin_diag = Path(config["chemins"]["diagnostic_produits"])
    chemin_diag.parent.mkdir(parents=True, exist_ok=True)
    diagnostic.to_csv(chemin_diag, index=False)
    logger.info("Diagnostic produits sauvegarde : %s (%d produits)", chemin_diag, len(diagnostic))

    if stats["groupes_fusionnes"]:
        logger.info("Libelles fusionnes par le nettoyage : %s", stats["groupes_fusionnes"])
    else:
        logger.info("Aucun libelle fusionne par le nettoyage.")


if __name__ == "__main__":
    parseur = argparse.ArgumentParser(description=__doc__)
    parseur.add_argument("--config", default="config/config.yaml")
    parseur.add_argument(
        "--sans-controle-independant",
        action="store_true",
        help="Ignore la passe de recoupement (plan 3.3). Deconseille.",
    )
    args = parseur.parse_args()
    main(args.config, controle_independant=not args.sans_controle_independant)
