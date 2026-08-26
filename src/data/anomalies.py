"""Referentiel versionne des periodes historiques non fiables (P5-C2).

Pourquoi ce module existe
-------------------------
A l'entrainement, ``src.data.aggregation.appliquer_masque_anomalies`` lit les
periodes depuis ``config/config.yaml`` et met ``nb_transactions`` a ``pd.NA``,
si bien que les lags et rolling ignorent ces observations. A l'inference, la
meme periode historique etait relue telle quelle depuis la source (valeur brute
ou zero) et pouvait donc entrer dans les rolling : les deux chemins ne voyaient
pas le meme historique.

Ce module fournit la source unique, sous forme de DONNEE versionnee
(``data/referentiel/anomalies.csv``) et non de constantes en dur, au meme statut
que ``data/referentiel/tarification.csv`` et ``data/calendar/``.

Confirme vs provisoire
----------------------
Seuls les changements d'heure legaux sont ``confirme`` : ils sont deterministes
et verifiables au calendrier. Les incidents (plateforme et produit) ont ete
DEDUITS d'un volume observe nul et restent en attente de confirmation IT ; ils
sont conserves pour tracabilite. Les promouvoir est une decision metier, pas une
decision de code. Aucun decompte n'est fige dans cette docstring : le referentiel
est une donnee versionnee, son contenu se lit par ``charger_anomalies()``.

Politique de masquage : elle depend de la MAILLE
------------------------------------------------
``STATUTS_ACTIFS_DEFAUT`` ne vaut que pour un appel generique. Le moteur
d'inference, lui, doit reproduire la convention d'entrainement du modele gele
qu'il sert : voir :data:`POLITIQUES_ANOMALIES_PAR_MAILLE` et
:func:`politique_pour_maille`.

Ce module ne touche a aucun modele ni a aucune feature scientifique.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

CHEMIN_DEFAUT = Path("data/referentiel/anomalies.csv")

COLONNES_OBLIGATOIRES = (
    "type",
    "date_debut",
    "slot_debut",
    "date_fin",
    "slot_fin",
    "produit",
    "statut",
)

STATUTS_VALIDES = frozenset({"confirme", "provisoire"})
TYPES_VALIDES = frozenset({"changement_heure", "incident_plateforme", "incident_produit"})

#: Statuts masques par defaut, HORS contexte de maille. Conserve pour les
#: appels generiques (audit, exploration) : un incident provisoire n'est pas une
#: verite metier, on ne l'applique pas silencieusement.
#:
#: ATTENTION : ce n'est PAS la politique du moteur d'inference. Celui-ci doit
#: reproduire la convention d'ENTRAINEMENT du modele gele qu'il sert, laquelle
#: depend de la maille. Voir :data:`POLITIQUES_ANOMALIES_PAR_MAILLE`.
STATUTS_ACTIFS_DEFAUT = frozenset({"confirme"})

#: Politique de masquage a l'INFERENCE, par maille servie par un LightGBM gele.
#:
#: Ces valeurs ne sont pas un choix d'opportunite : elles CONSTATENT ce que
#: chaque modele a reellement vu a l'entrainement (audit P5). Les changer sans
#: reentrainer romprait la coherence entrainement / inference.
#:
#: - ``"15min"`` : ``build_features._appliquer_masque`` a applique le masque
#:   issu de ``config/config.yaml -> anomalies.periodes_suspectes`` sur le panel
#:   15 minutes. Les 40 entrees de cette liste se deploient en 58 lignes, dont
#:   AUCUNE distinction de statut n'existait alors : toutes ont ete masquees.
#:   Dans le referentiel versionne, ces memes 58 lignes portent 4 ``confirme``
#:   et 54 ``provisoire`` — d'ou ``{"confirme", "provisoire"}``, qui est la
#:   seule combinaison reproduisant l'entrainement.
#:
#: - ``"heure"`` : AUCUN masquage. Ce n'est pas un oubli de ce module. A la
#:   maille horaire, ``_appliquer_masque`` ne masque rien et delegue a la
#:   re-agregation, censee propager les ``pd.NA`` depuis le panel 15 minutes ;
#:   or la re-agregation relit ``data/processed/panel_15min.parquet``, qui est
#:   persiste AVANT masque (0 valeur inconnue). Aucun ``NA`` n'avait donc a etre
#:   propage, et ``features_horaire.parquet`` porte de fait 0 cible masquee.
#:   Le modele ``final_heure`` a appris sur les creneaux d'anomalie, valeurs
#:   brutes comprises.
#:
#:   Consequence volontaire : meme un ``changement_heure`` de statut
#:   ``confirme`` n'est PAS masque a l'inference horaire. Masquer ici
#:   introduirait a l'inference des ``pd.NA``, donc des lags et rolling, que le
#:   modele gele n'a jamais rencontres. NE PAS "corriger" ce frozenset vide sans
#:   regenerer les features horaires ET reentrainer ``models/final_heure.txt``.
POLITIQUES_ANOMALIES_PAR_MAILLE: dict[str, frozenset[str]] = {
    "15min": frozenset({"confirme", "provisoire"}),
    "heure": frozenset(),
}


def politique_pour_maille(maille: str) -> frozenset[str]:
    """Statuts a masquer a l'inference pour la maille d'un modele gele.

    La politique depend de la MAILLE, jamais du produit : deux produits servis
    par le meme modele partagent forcement la meme convention d'entrainement.

    Parameters
    ----------
    maille : {"15min", "heure"}

    Returns
    -------
    frozenset[str]
        Statuts actifs. Peut etre VIDE — c'est un resultat legitime, pas une
        absence de configuration (voir :data:`POLITIQUES_ANOMALIES_PAR_MAILLE`).

    Raises
    ------
    KeyError
        Maille sans modele LightGBM gele. La maille ``"jour"`` est servie par
        les regles de Classe 2, qui ne consomment pas ce referentiel.
    """
    if maille not in POLITIQUES_ANOMALIES_PAR_MAILLE:
        raise KeyError(
            f"Aucune politique d'anomalies pour la maille {maille!r}. "
            f"Mailles couvertes : {sorted(POLITIQUES_ANOMALIES_PAR_MAILLE)}."
        )
    return POLITIQUES_ANOMALIES_PAR_MAILLE[maille]

#: Marqueur "tous les produits", reserve aux anomalies de portee plateforme.
TOUS_PRODUITS = "*"

_TRI = ["date_debut", "slot_debut", "produit", "type", "statut"]


def charger_anomalies(
    chemin: str | Path = CHEMIN_DEFAUT,
    *,
    slots_par_jour: int = 96,
) -> pd.DataFrame:
    """Charge et valide le referentiel des anomalies.

    Parameters
    ----------
    chemin : chemin du CSV versionne. Les lignes commencant par ``#`` sont des
        commentaires d'en-tete et sont ignorees.
    slots_par_jour : borne haute admise pour ``slot_debut`` / ``slot_fin``.

    Returns
    -------
    pandas.DataFrame
        Colonnes validees, dates en ``datetime64[ns]``, slots en ``int``.
        Trie de facon DETERMINISTE (voir ``_TRI``), index reinitialise.

    Raises
    ------
    FileNotFoundError
        Le referentiel est absent.
    KeyError
        Une colonne obligatoire manque.
    ValueError
        Date illisible, slot hors plage, ``date_fin`` < ``date_debut``,
        statut ou type inconnu, produit vide, ou doublon strict de ligne.
    """
    chemin = Path(chemin)
    if not chemin.exists():
        raise FileNotFoundError(f"Referentiel d'anomalies introuvable : {chemin}")

    table = pd.read_csv(chemin, comment="#", dtype=str, keep_default_na=False)

    manquantes = [c for c in COLONNES_OBLIGATOIRES if c not in table.columns]
    if manquantes:
        raise KeyError(f"{chemin} : colonnes obligatoires absentes {manquantes}.")

    if table.empty:
        raise ValueError(f"{chemin} : referentiel vide.")

    for colonne in ("date_debut", "date_fin"):
        dates = pd.to_datetime(table[colonne], format="%Y-%m-%d", errors="coerce")
        invalides = table.loc[dates.isna(), colonne].tolist()
        if invalides:
            raise ValueError(
                f"{chemin} : dates illisibles dans '{colonne}' (attendu AAAA-MM-JJ) : "
                f"{invalides[:5]}."
            )
        table[colonne] = dates

    for colonne in ("slot_debut", "slot_fin"):
        slots = pd.to_numeric(table[colonne], errors="coerce")
        if slots.isna().any() or (slots % 1 != 0).any():
            raise ValueError(f"{chemin} : '{colonne}' doit etre un entier.")
        slots = slots.astype(int)
        hors = slots[(slots < 1) | (slots > slots_par_jour)]
        if not hors.empty:
            raise ValueError(
                f"{chemin} : '{colonne}' hors de la plage [1, {slots_par_jour}] : "
                f"{hors.tolist()[:5]}."
            )
        table[colonne] = slots

    inverse = table["date_fin"] < table["date_debut"]
    if inverse.any():
        raise ValueError(
            f"{chemin} : date_fin < date_debut sur les lignes "
            f"{inverse[inverse].index.tolist()[:5]}."
        )

    # Sur une anomalie tenant dans une seule journee, l'ordre des slots compte
    # aussi : slot_fin < slot_debut donnerait une plage vide, donc un masque
    # silencieusement sans effet.
    meme_jour = table["date_fin"] == table["date_debut"]
    slots_inverses = meme_jour & (table["slot_fin"] < table["slot_debut"])
    if slots_inverses.any():
        raise ValueError(
            f"{chemin} : slot_fin < slot_debut sur les lignes "
            f"{slots_inverses[slots_inverses].index.tolist()[:5]}."
        )

    statuts_inconnus = sorted(set(table["statut"]) - STATUTS_VALIDES)
    if statuts_inconnus:
        raise ValueError(
            f"{chemin} : statut(s) inconnu(s) {statuts_inconnus}. "
            f"Valeurs admises : {sorted(STATUTS_VALIDES)}."
        )

    types_inconnus = sorted(set(table["type"]) - TYPES_VALIDES)
    if types_inconnus:
        raise ValueError(
            f"{chemin} : type(s) inconnu(s) {types_inconnus}. "
            f"Valeurs admises : {sorted(TYPES_VALIDES)}."
        )

    if (table["produit"].str.strip() == "").any():
        raise ValueError(
            f"{chemin} : 'produit' vide ('{TOUS_PRODUITS}' pour toute la plateforme)."
        )

    doublons = table.duplicated(subset=list(COLONNES_OBLIGATOIRES))
    if doublons.any():
        raise ValueError(
            f"{chemin} : lignes strictement dupliquees aux index "
            f"{doublons[doublons].index.tolist()[:5]}."
        )

    table = table.sort_values(_TRI, kind="mergesort").reset_index(drop=True)
    logger.info(
        "Referentiel d'anomalies charge : %d lignes (%s).",
        len(table),
        ", ".join(f"{s}={n}" for s, n in table["statut"].value_counts().sort_index().items()),
    )
    return table


def _cle_temporelle(dates: pd.Series, slots: pd.Series, slots_par_jour: int) -> pd.Series:
    """Ordonne (date, slot) sur un axe unique, pour comparer des bornes.

    Permet a une anomalie de couvrir plusieurs journees sans avoir a enumerer
    les creneaux intermediaires.
    """
    secondes = pd.to_datetime(dates).astype("int64") // 10**9
    return secondes * slots_par_jour + slots.astype("int64")


def appliquer_masque_anomalies(
    panel: pd.DataFrame,
    anomalies: pd.DataFrame,
    *,
    statuts_actifs: frozenset[str] | set[str] | tuple[str, ...] = STATUTS_ACTIFS_DEFAUT,
    slots_par_jour: int = 96,
    colonne_cible: str = "nb_transactions",
) -> pd.DataFrame:
    """Met a ``pd.NA`` la cible des observations HISTORIQUES declarees suspectes.

    Aucune ligne n'est supprimee et aucune colonne autre que ``colonne_cible``
    (et ``donnee_suspecte``, la trace du masque) n'est modifiee.

    Distinction historique / futur
    ------------------------------
    Une ligne dont la cible est deja inconnue (``pd.NA``) est une ligne de
    PREVISION : elle est laissee telle quelle et n'est jamais marquee
    ``donnee_suspecte``. Le referentiel decrit des observations passees non
    fiables ; il ne dit rien du futur, dont la valeur est inconnue pour une
    tout autre raison.

    Parameters
    ----------
    panel : table historique. Colonnes requises : ``produit``, ``date``,
        ``slot`` et ``colonne_cible``.
    anomalies : referentiel issu de :func:`charger_anomalies`.
    statuts_actifs : statuts effectivement appliques. Par defaut
        ``{"confirme"}`` : les incidents provisoires sont conserves dans le
        referentiel mais NON masques. Passer ``{"confirme", "provisoire"}``
        pour les activer explicitement.

    Returns
    -------
    pandas.DataFrame
        Copie du panel, meme index et meme ordre de lignes qu'en entree.
    """
    manquantes = [c for c in ("produit", "date", "slot", colonne_cible) if c not in panel.columns]
    if manquantes:
        raise KeyError(f"Panel : colonnes absentes {manquantes}.")

    statuts_actifs = frozenset(statuts_actifs)
    inconnus = sorted(statuts_actifs - STATUTS_VALIDES)
    if inconnus:
        raise ValueError(
            f"statuts_actifs : valeur(s) inconnue(s) {inconnus}. "
            f"Valeurs admises : {sorted(STATUTS_VALIDES)}."
        )

    panel = panel.copy()
    if "donnee_suspecte" not in panel.columns:
        panel["donnee_suspecte"] = False

    retenues = anomalies[anomalies["statut"].isin(statuts_actifs)]
    if retenues.empty:
        logger.info(
            "Aucune anomalie active pour statuts_actifs=%s : panel inchange.",
            sorted(statuts_actifs),
        )
        return panel

    # `completer_grille` produit deja de l'Int32, mais un panel en int32 numpy
    # ne peut pas porter pd.NA : l'affectation le basculerait en float64.
    if str(panel[colonne_cible].dtype) == "int32":
        panel[colonne_cible] = panel[colonne_cible].astype("Int32")

    cle_panel = _cle_temporelle(panel["date"], panel["slot"], slots_par_jour)
    produits_panel = panel["produit"].astype(str)
    # Une ligne dont la cible est deja inconnue est une ligne de prevision :
    # elle sort du champ du masque (cf. docstring, distinction historique/futur).
    historique = panel[colonne_cible].notna()

    masque_total = pd.Series(False, index=panel.index)
    for entree in retenues.itertuples(index=False):
        debut = pd.Timestamp(entree.date_debut).value // 10**9 * slots_par_jour + entree.slot_debut
        fin = pd.Timestamp(entree.date_fin).value // 10**9 * slots_par_jour + entree.slot_fin
        masque = cle_panel.between(debut, fin)
        if entree.produit != TOUS_PRODUITS:
            masque &= produits_panel == entree.produit
        masque_total |= masque

    masque_total &= historique
    panel.loc[masque_total, colonne_cible] = pd.NA
    panel.loc[masque_total, "donnee_suspecte"] = True

    logger.info(
        "Masque d'anomalies applique : %d observations mises a NA sur %d entrees actives "
        "(statuts %s).",
        int(masque_total.sum()),
        len(retenues),
        sorted(statuts_actifs),
    )
    return panel
