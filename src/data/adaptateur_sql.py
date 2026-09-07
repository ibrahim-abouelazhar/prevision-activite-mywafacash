"""Adaptateur de la source SQL vers le contrat d'inference (etape P8-1B).

Pourquoi ce module existe
-------------------------
La future table ``monitoring_activite_produits`` ne parle pas la langue du
moteur. Elle designe les produits par un entier, decoupe le temps en
``(date_plage, plage_horaire_id, niveau_agregation)`` et nomme la mesure
``nb_transactions``. Le contrat d'entree du moteur (P5-A, voir
`src.inference.contrat_donnees`) demande exactement trois colonnes :

    produit | slot_start | nbre_transaction

La traduction doit se faire UNE SEULE FOIS, ici, et jamais en aval : c'est la
raison d'etre de cette couche. En particulier le renommage
``nb_transactions -> nbre_transaction`` est fait ici ; le renommage vers le nom
interne du panel (``nb_transactions`` a nouveau) reste la responsabilite de
`src.inference.historique`, qui le fait deja et qu'on ne touche pas.

Chaine complete
---------------
    source SQL (ou fixture)  ->  adapter_source_sql()  ->  table normalisee
      ->  preparer_historique()  ->  construire_features()  ->  Predicteur

Ce que ce module ne fait PAS
----------------------------
- il ne calcule AUCUNE feature ML ;
- il n'invente AUCUNE ligne : un creneau absent reste absent, le remplissage a
  zero appartient a `src.inference.historique`, qui sait le faire sans fuite ;
- il ne decide PAS du perimetre : le statut ``hors_perimetre`` vient du
  registre de routage, jamais de la table SQL ;
- il ne touche ni a la politique d'anomalies, ni au controle de fraicheur P6.

date_creation / date_derniere_maj
---------------------------------
Ces deux colonnes sont des metadonnees d'alimentation de la base. Elles ne sont
PAS des features, n'entrent jamais dans LightGBM et ne remplacent pas le
controle de fraicheur P6 (qui raisonne, lui, sur ``slot_start``). Elles ne
servent ici qu'a des controles de coherence NON BLOQUANTS, remontes dans le
rapport.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import pandas as pd

from src.data.referentiel_produits import (
    charger_referentiel_produits,
    mapping_id_vers_produit,
    verifier_coherence_registre,
)
from src.inference.contrat_donnees import (
    COLONNE_CIBLE,
    COLONNE_INSTANT,
    COLONNE_PRODUIT,
)
from src.inference.exceptions import DonneesInvalides

logger = logging.getLogger(__name__)

#: Colonnes de la table SQL source utiles au moteur. Les colonnes
#: `pay_id`, `region_id`, `ville_id`, `secteur_id` et `montant_total` existent
#: dans la future table mais n'entrent PAS dans le contrat ML : le moteur est
#: entraine sur un panel national, tous canaux confondus.
COLONNES_SOURCE = (
    "date_plage",
    "plage_horaire_id",
    "heure_debut",
    "heure_fin",
    "niveau_agregation",
    "produit_id",
    "nb_transactions",
    "date_creation",
    "date_derniere_maj",
)

#: Nom de la mesure cote SQL. Le contrat d'inference la nomme
#: `nbre_transaction` : la difference est historique, elle est absorbee ici et
#: nulle part ailleurs.
COLONNE_MESURE_SQL = "nb_transactions"

#: Mailles reconnues cote SQL et leur pas. `jour` est reconnue mais n'est PAS
#: servie par un modele : voir `adapter_source_sql`.
PAS_PAR_NIVEAU = {
    "15min": pd.Timedelta(minutes=15),
    "heure": pd.Timedelta(hours=1),
}
SLOTS_PAR_NIVEAU = {"15min": 96, "heure": 24}

#: Mailles servies par un modele ML a partir de cette table.
NIVEAUX_SERVIS = frozenset({"15min", "heure"})
NIVEAUX_RECONNUS = frozenset({"15min", "heure", "jour"})


@dataclass
class RapportAdaptation:
    """Constat de l'adaptation. Les anomalies BLOQUANTES ont deja leve."""

    lignes_source: int = 0
    lignes_sorties: int = 0
    niveaux_vus: dict[str, int] = field(default_factory=dict)
    produits_vus: int = 0
    produits_hors_perimetre: list[str] = field(default_factory=list)
    lignes_jour_ignorees: int = 0
    #: Controles NON bloquants sur `date_creation` / `date_derniere_maj`.
    avertissements: list[str] = field(default_factory=list)
    #: Trous temporels constates, a titre informatif. Le comblement est le
    #: travail de `preparer_historique`, pas celui de ce module.
    trous_par_produit: dict[str, int] = field(default_factory=dict)


def _exiger_colonnes(source: pd.DataFrame) -> None:
    manquantes = [c for c in COLONNES_SOURCE if c not in source.columns]
    if manquantes:
        raise DonneesInvalides(
            f"Source SQL : colonne(s) absente(s) {manquantes}. "
            f"Colonnes attendues : {list(COLONNES_SOURCE)}"
        )


def _valider_niveaux(source: pd.DataFrame) -> None:
    if source["niveau_agregation"].isna().any():
        raise DonneesInvalides("Source SQL : niveau_agregation manquant")
    niveaux = set(source["niveau_agregation"].astype(str).unique())
    inconnus = sorted(niveaux - NIVEAUX_RECONNUS)
    if inconnus:
        raise DonneesInvalides(
            f"Source SQL : niveau_agregation inconnu {inconnus}. "
            f"Valeurs reconnues : {sorted(NIVEAUX_RECONNUS)}. "
            "Rappel : 'hors_perimetre' n'est pas une maille, c'est un statut du "
            "registre de routage."
        )


def _valider_produits(source: pd.DataFrame, mapping: dict[int, str]) -> pd.Series:
    """Traduit `produit_id` en libelle. Un id inconnu est un REJET."""
    ids = source["produit_id"]
    if ids.isna().any():
        raise DonneesInvalides("Source SQL : produit_id manquant")
    try:
        ids = ids.astype(int)
    except (TypeError, ValueError) as err:
        raise DonneesInvalides(f"Source SQL : produit_id non entier ({err})") from err

    inconnus = sorted(set(ids.unique()) - set(mapping))
    if inconnus:
        raise DonneesInvalides(
            f"Source SQL : produit_id absent du referentiel projet : {inconnus}. "
            "Un identifiant inconnu n'est jamais absorbe en statut : cela "
            "signalerait une derive du referentiel amont."
        )
    return ids.map(mapping)


def _valider_dates(source: pd.DataFrame) -> pd.Series:
    dates = pd.to_datetime(source["date_plage"], errors="coerce")
    if dates.isna().any():
        lignes = source.index[dates.isna()].tolist()[:5]
        raise DonneesInvalides(
            f"Source SQL : date_plage invalide ou manquante (lignes {lignes})"
        )
    non_minuit = dates != dates.dt.normalize()
    if non_minuit.any():
        raise DonneesInvalides(
            "Source SQL : date_plage doit designer un JOUR (minuit), "
            f"{int(non_minuit.sum())} ligne(s) portent une heure"
        )
    return dates


def _valider_mesure(source: pd.DataFrame) -> pd.Series:
    """Cible en Int32 nullable, type attendu par `construire_historique`.

    Politique des valeurs NEGATIVES : REJET. Ce n'est pas une politique
    inventee ici, c'est la lecture stricte du contrat P5-A, ou la cible est un
    COMPTAGE de transactions. Une valeur negative n'est pas une activite faible,
    c'est une incoherence de la source ; l'absorber silencieusement (en zero ou
    en NA) reviendrait a fabriquer de la donnee. Le cas est donc remonte a
    l'appelant, et l'arbitrage metier (extourne ? correction ?) revient a
    l'encadrant.

    Le zero, lui, est un VRAI zero et reste zero. Le NA reste NA. Aucune des
    deux valeurs n'est convertie en l'autre.
    """
    brut = source[COLONNE_MESURE_SQL]
    valeurs = pd.to_numeric(brut, errors="coerce")
    # Un NA d'entree reste NA ; en revanche une valeur NON convertible qui
    # n'etait pas nulle au depart est une erreur de type, pas un NA.
    non_convertible = valeurs.isna() & brut.notna()
    if non_convertible.any():
        exemples = brut[non_convertible].unique().tolist()[:5]
        raise DonneesInvalides(
            f"Source SQL : nb_transactions non numerique, exemples {exemples}"
        )

    fractionnaire = valeurs.notna() & (valeurs != valeurs.round())
    if fractionnaire.any():
        exemples = valeurs[fractionnaire].unique().tolist()[:5]
        raise DonneesInvalides(
            f"Source SQL : nb_transactions non entier, exemples {exemples}. "
            "La cible est un comptage de transactions."
        )

    negatives = valeurs.notna() & (valeurs < 0)
    if negatives.any():
        exemples = valeurs[negatives].unique().tolist()[:5]
        raise DonneesInvalides(
            f"Source SQL : nb_transactions negatif, exemples {exemples}. "
            "Rejet : un comptage ne peut pas etre negatif. L'arbitrage (extourne, "
            "correction de la source) releve du metier, pas de l'adaptateur."
        )

    return valeurs.astype("Int32")


def _construire_slot_start(
    dates: pd.Series, source: pd.DataFrame, niveau: str
) -> pd.Series:
    """slot_start = date_plage + (plage_horaire_id - 1) * pas.

    Convention P8-1B section 3 : `plage_horaire_id` est 1-indexe. La valeur 1
    designe le PREMIER creneau du jour (00:00), pas le second.
    """
    slots = source["plage_horaire_id"]
    if slots.isna().any():
        raise DonneesInvalides(
            f"Source SQL (niveau '{niveau}') : plage_horaire_id manquant. "
            "Seule la maille 'jour' autorise un plage_horaire_id NULL."
        )
    try:
        slots = slots.astype(int)
    except (TypeError, ValueError) as err:
        raise DonneesInvalides(
            f"Source SQL (niveau '{niveau}') : plage_horaire_id non entier ({err})"
        ) from err

    maxi = SLOTS_PAR_NIVEAU[niveau]
    hors = sorted(set(slots[(slots < 1) | (slots > maxi)].unique().tolist()))
    if hors:
        raise DonneesInvalides(
            f"Source SQL (niveau '{niveau}') : plage_horaire_id hors 1..{maxi} : {hors}"
        )

    return dates + (slots - 1) * PAS_PAR_NIVEAU[niveau]


def _valider_bornes_horaires(
    source: pd.DataFrame, slot_start: pd.Series, niveau: str
) -> None:
    """`heure_debut` / `heure_fin` doivent CONFIRMER slot_start, jamais le corriger.

    Les deux colonnes sont redondantes avec `(date_plage, plage_horaire_id)`.
    Cette redondance est un controle, pas une source : en cas de desaccord on
    refuse, on ne choisit pas silencieusement l'une des deux versions.
    """
    pas = PAS_PAR_NIVEAU[niveau]
    for colonne, attendu in (
        ("heure_debut", slot_start),
        ("heure_fin", slot_start + pas),
    ):
        valeurs = pd.to_datetime(source[colonne], errors="coerce")
        if valeurs.isna().any():
            raise DonneesInvalides(
                f"Source SQL (niveau '{niveau}') : {colonne} manquante ou invalide. "
                "Seule la maille 'jour' autorise un NULL."
            )
        ecart = valeurs != attendu
        if ecart.any():
            ligne = source.index[ecart][0]
            raise DonneesInvalides(
                f"Source SQL (niveau '{niveau}') : {colonne} incoherente avec "
                f"(date_plage, plage_horaire_id) — ligne {ligne} porte "
                f"{valeurs[ecart].iloc[0]}, attendu {attendu[ecart].iloc[0]}"
            )


def _valider_forme_jour(source: pd.DataFrame) -> None:
    """La maille jour exige plage_horaire_id / heure_debut / heure_fin NULL."""
    for colonne in ("plage_horaire_id", "heure_debut", "heure_fin"):
        renseignee = source[colonne].notna()
        if renseignee.any():
            lignes = source.index[renseignee].tolist()[:5]
            raise DonneesInvalides(
                f"Source SQL (niveau 'jour') : {colonne} doit etre NULL, "
                f"{int(renseignee.sum())} ligne(s) renseignee(s) (ex. {lignes}). "
                "A la maille jour, date_plage designe le jour entier."
            )


def _controler_metadonnees(
    source: pd.DataFrame, dates: pd.Series, rapport: RapportAdaptation
) -> None:
    """Controles NON bloquants sur date_creation / date_derniere_maj.

    Non bloquants par construction : ces colonnes decrivent l'alimentation de
    la base, pas la mesure. Les rendre bloquantes creerait une politique de
    fraicheur concurrente de celle de P6, ce que P8-1B interdit explicitement.
    """
    creation = pd.to_datetime(source["date_creation"], errors="coerce")
    maj = pd.to_datetime(source["date_derniere_maj"], errors="coerce")

    if creation.isna().any():
        rapport.avertissements.append(
            f"date_creation manquante ou invalide sur "
            f"{int(creation.isna().sum())} ligne(s)"
        )
    if maj.isna().any():
        rapport.avertissements.append(
            f"date_derniere_maj manquante ou invalide sur "
            f"{int(maj.isna().sum())} ligne(s)"
        )

    anterieure = (creation.notna() & maj.notna()) & (maj < creation)
    if anterieure.any():
        rapport.avertissements.append(
            f"date_derniere_maj anterieure a date_creation sur "
            f"{int(anterieure.sum())} ligne(s)"
        )

    avant_mesure = creation.notna() & (creation < dates)
    if avant_mesure.any():
        rapport.avertissements.append(
            f"date_creation anterieure a date_plage sur {int(avant_mesure.sum())} "
            "ligne(s) : la ligne aurait ete creee avant le jour qu'elle mesure"
        )


def _compter_trous(table: pd.DataFrame, niveau: str) -> dict[str, int]:
    """Creneaux absents entre la premiere et la derniere observation, par produit.

    Purement INFORMATIF : le comblement appartient a `preparer_historique`.
    """
    pas = PAS_PAR_NIVEAU[niveau]
    trous: dict[str, int] = {}
    for produit, groupe in table.groupby(COLONNE_PRODUIT, observed=True):
        instants = groupe[COLONNE_INSTANT]
        attendus = int((instants.max() - instants.min()) / pas) + 1
        manquants = attendus - len(instants)
        if manquants > 0:
            trous[str(produit)] = manquants
    return trous


def adapter_source_sql(
    source: pd.DataFrame,
    niveau: str,
    referentiel: pd.DataFrame | None = None,
    verifier_registre: bool = True,
) -> tuple[pd.DataFrame, RapportAdaptation]:
    """Transforme la table SQL source en table conforme au contrat P5-A.

    Parameters
    ----------
    source : pandas.DataFrame
        Extraction de ``monitoring_activite_produits`` (ou fixture simulee).
        Doit porter les colonnes de :data:`COLONNES_SOURCE`. Peut melanger
        plusieurs ``niveau_agregation`` : seules les lignes du niveau demande
        sont adaptees, les autres sont ecartees et COMPTEES.
    niveau : {"15min", "heure"}
        Maille a servir. La maille ``jour`` est RECONNUE et sa forme est
        validee, mais elle n'est pas adaptable ici : aucun modele 15 min /
        heure ne doit etre alimente par un agregat journalier, et les regles de
        Classe 2 ont leur propre chemin d'entree
        (``Predicteur(historique=...)``).
    referentiel : pandas.DataFrame, optional
        Referentiel ``produit_id -> produit`` deja charge. ``None`` le lit
        via :func:`src.data.referentiel_produits.charger_referentiel_produits`
        (``dbo.ref_produits``, repli `data/referentiel/produits.csv`).
    verifier_registre : bool, default True
        Controle que le referentiel couvre exactement le registre de routage,
        et renseigne les produits hors perimetre du rapport.

    Returns
    -------
    tuple[pandas.DataFrame, RapportAdaptation]
        Table ``produit | slot_start | nbre_transaction`` et son constat.

    Raises
    ------
    DonneesInvalides
        Colonne absente, niveau inconnu, produit_id inconnu, slot hors bornes,
        borne horaire incoherente, mesure non entiere ou negative, doublon
        ``(produit, slot_start)``.
    """
    if niveau not in NIVEAUX_SERVIS:
        raise DonneesInvalides(
            f"Niveau '{niveau}' non servi par l'adaptateur ML. "
            f"Niveaux servis : {sorted(NIVEAUX_SERVIS)}. La maille 'jour' est "
            "reconnue par la source mais alimente les regles de Classe 2, qui "
            "ont leur propre chemin d'entree."
        )

    _exiger_colonnes(source)
    _valider_niveaux(source)

    if referentiel is None:
        referentiel = charger_referentiel_produits()
    if verifier_registre:
        verifier_coherence_registre(referentiel)
    mapping = mapping_id_vers_produit(referentiel)

    rapport = RapportAdaptation(lignes_source=len(source))
    rapport.niveaux_vus = (
        source["niveau_agregation"].astype(str).value_counts().to_dict()
    )

    # La maille jour est VALIDEE dans sa forme meme si elle n'est pas servie :
    # une source malformee doit se voir refusee, pas ignoree en silence.
    lignes_jour = source[source["niveau_agregation"].astype(str) == "jour"]
    if len(lignes_jour):
        _valider_forme_jour(lignes_jour)
        rapport.lignes_jour_ignorees = len(lignes_jour)

    retenu = source[source["niveau_agregation"].astype(str) == niveau].copy()
    if retenu.empty:
        raise DonneesInvalides(
            f"Source SQL : aucune ligne au niveau '{niveau}' "
            f"(niveaux presents : {sorted(rapport.niveaux_vus)})"
        )
    retenu = retenu.reset_index(drop=True)

    produits = _valider_produits(retenu, mapping)
    dates = _valider_dates(retenu)
    slot_start = _construire_slot_start(dates, retenu, niveau)
    _valider_bornes_horaires(retenu, slot_start, niveau)
    mesure = _valider_mesure(retenu)
    _controler_metadonnees(retenu, dates, rapport)

    table = pd.DataFrame(
        {
            COLONNE_PRODUIT: produits.astype(str),
            COLONNE_INSTANT: slot_start,
            COLONNE_CIBLE: mesure,
        }
    )

    doublons = table.duplicated(subset=[COLONNE_PRODUIT, COLONNE_INSTANT])
    if doublons.any():
        exemples = table.loc[doublons, [COLONNE_PRODUIT, COLONNE_INSTANT]].head(3)
        raise DonneesInvalides(
            f"Source SQL : {int(doublons.sum())} doublon(s) (produit, slot_start). "
            f"Exemples :\n{exemples.to_string(index=False)}"
        )

    table = table.sort_values([COLONNE_PRODUIT, COLONNE_INSTANT]).reset_index(drop=True)

    rapport.lignes_sorties = len(table)
    rapport.produits_vus = int(table[COLONNE_PRODUIT].nunique())
    rapport.trous_par_produit = _compter_trous(table, niveau)

    if verifier_registre:
        from src.models.routage import charger_registre

        entrees = charger_registre()
        rapport.produits_hors_perimetre = sorted(
            nom
            for nom in table[COLONNE_PRODUIT].unique()
            if entrees[nom].statut == "hors_perimetre"
        )

    logger.info(
        "Adaptation SQL '%s' : %d lignes source -> %d lignes, %d produits, %d trous",
        niveau,
        rapport.lignes_source,
        rapport.lignes_sorties,
        rapport.produits_vus,
        sum(rapport.trous_par_produit.values()),
    )
    return table, rapport
