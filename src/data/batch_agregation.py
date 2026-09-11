"""Batch d'agregation des transactions vers ``monitoring_activite_produits`` (P8-2).

    dbo.raw_transactions  --[ SourceTransactions ]-->  Lot
                          --[ AgregateurBatch     ]-->  agregats
                          --[ EcrivainMonitoring  ]-->  dbo.monitoring_activite_produits

Ce module porte la logique METIER et elle seule. Il ne sait pas si les
transactions viennent d'une simulation ou de la production : c'est le role de
:mod:`src.data.source_transactions`. Il n'existe donc qu'UNE implementation de
l'agregation, partagee par les deux mondes.

CE QUI EST CALCULE
------------------
``nb_transactions = COUNT(*)`` par ``(produit_id, date_plage, plage_horaire_id,
niveau_agregation)``. Rien d'autre. Le montant n'entre pas dans le calcul, son
signe ne retire aucune ligne, et ``MN_ref_op`` n'est jamais lu — deux
transactions partageant une reference sont deux transactions.

Aucune feature ML n'est calculee ici. Les lags, moyennes glissantes et
encodages restent en aval, dans le moteur d'inference, inchanges.

LA MAILLE VIENT DU REGISTRE, PAS DE LA TABLE
--------------------------------------------
``config/routage_produits.yaml`` est la seule source de verite. Un produit
``lgbm_15min`` est agrege en 96 creneaux, un ``lgbm_heure`` en 24, un produit
de Classe 2 (``mm7`` / ``mm56`` / ``regle_paie``) et un produit
``hors_perimetre`` en UNE ligne par jour.

Stocker les 25 produits hors perimetre a la maille jour est une decision de
MONITORING : la table reste exploitable pour un suivi global. Cela ne les rend
pas previsibles. Le moteur continue de repondre ``statut='hors_perimetre'``,
``prediction=None`` pour eux, et ce module ne fabrique jamais de creneau 15min
ou heure pour un produit jour.

IDEMPOTENCE : RECALCUL EN VALEUR ABSOLUE
----------------------------------------
Le piege naturel serait d'ecrire ``nb_transactions = nb_transactions + delta``.
C'est faux : rejouer le meme lot doublerait le comptage, et il n'existe aucun
moyen fiable de savoir a posteriori si un lot a deja contribue.

La regle retenue est donc : quand un lot touche une periode, le batch RECALCULE
le comptage de cette periode ENTIERE depuis la source, et l'ecrit en valeur
absolue. Rejouer le meme lot recalcule le meme ``COUNT`` et reecrit la meme
valeur : l'etat final est identique, et ``date_derniere_maj`` n'est meme pas
touchee puisque la valeur n'a pas change.

C'est cette propriete — et non un journal de lots — qui porte l'idempotence.
Elle a un cout (relire les periodes touchees) et un benefice majeur : elle
survit a une transaction arrivee en retard dans une fenetre deja traitee, cas
que la production connaitra et que la simulation ne reproduit pas.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from dataclasses import dataclass, field

import pandas as pd

from src.data.referentiel_produits import (
    charger_referentiel_produits,
    verifier_coherence_registre,
)
from src.data.source_transactions import Lot, SourceTransactions
from src.inference.exceptions import DonneesInvalides

logger = logging.getLogger(__name__)

TABLE_CIBLE = "dbo.monitoring_activite_produits"
TABLE_ETAT = "dbo.batch_agregation_etat"

#: Etat du worker TEMPS REEL (production V1, DDL 08). Table DISTINCTE de
#: `TABLE_ETAT` : l'ancienne porte un `watermark_date_op` qui DECOUPE les lots,
#: la nouvelle n'en porte aucun — la fenetre y est calculee sur l'horloge. Les
#: deux coexistent sans se lire l'une l'autre.
TABLE_ETAT_TEMPS_REEL = "dbo.batch_temps_reel_etat"

#: Valeurs autorisees de `batch_temps_reel_etat.statut`, alignees sur la
#: contrainte `CK_btr_statut` du DDL.
STATUTS_TEMPS_REEL = ("ok", "erreur", "jamais_execute")

#: Prefixe de la ressource `sp_getapplock` du worker temps reel. Le nom complet
#: est `PREFIXE_VERROU_TEMPS_REEL + flux` : l'exclusion est PAR FLUX, jamais
#: globale, pour qu'une validation de demonstration et la production puissent
#: tourner cote a cote sans s'exclure.
PREFIXE_VERROU_TEMPS_REEL = "mywafacash_tr_"

#: Pas et cardinalite de chaque maille. Doit rester aligne sur
#: `src.data.adaptateur_sql`, qui lit ce que ce module ecrit.
PAS_PAR_NIVEAU = {
    "15min": pd.Timedelta(minutes=15),
    "heure": pd.Timedelta(hours=1),
    "jour": pd.Timedelta(days=1),
}
SLOTS_PAR_NIVEAU = {"15min": 96, "heure": 24, "jour": None}

NIVEAUX_RECONNUS = frozenset(PAS_PAR_NIVEAU)

#: Colonnes de l'agregat produit par :meth:`AgregateurBatch.agreger`.
COLONNES_AGREGAT = (
    "date_plage",
    "plage_horaire_id",
    "heure_debut",
    "heure_fin",
    "niveau_agregation",
    "produit_id",
    "nb_transactions",
)

#: Cle metier de l'agregat. Une ligne et une seule par combinaison.
CLE_AGREGAT = ("niveau_agregation", "produit_id", "date_plage", "plage_horaire_id")


class BatchInvalide(DonneesInvalides):
    """Le batch refuse de traiter le lot : anomalie de qualite bloquante."""


@dataclass
class RapportBatch:
    """Constat d'une execution. Les anomalies bloquantes ont deja leve."""

    transactions_lues: int = 0
    transactions_agregees: int = 0
    periodes_touchees: int = 0
    lignes_inserees: int = 0
    lignes_mises_a_jour: int = 0
    lignes_inchangees: int = 0
    borne_basse: pd.Timestamp | None = None
    borne_haute: pd.Timestamp | None = None
    watermark_row_id: int = 0
    retardataires: int = 0
    #: Anomalies NON bloquantes, journalisees et remontees.
    avertissements: list[str] = field(default_factory=list)
    niveaux: dict[str, int] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Mapping produit
# ---------------------------------------------------------------------------


def construire_mapping_produits(
    referentiel: pd.DataFrame | None = None,
    entrees_registre: dict | None = None,
) -> tuple[dict[str, int], dict[str, str]]:
    """Construit ``libelle brut -> produit_id`` et ``libelle brut -> niveau``.

    Le libelle de ``raw_transactions`` porte ses espaces finaux d'origine
    (``'Extourne '``, ``'versement propre '``, ...) ; le referentiel et le
    registre portent le libelle NETTOYE. Le rapprochement se fait par
    ``.strip()``, exactement comme le fait deja `src.data.aggregation`. Ce
    nettoyage est verifie BIJECTIF plus bas : si deux libelles bruts se
    rejoignaient apres nettoyage, on refuserait plutot que de les fusionner
    silencieusement.

    Le niveau d'agregation vient du REGISTRE, jamais d'une heuristique :

        strategie lgbm_15min                -> '15min'
        strategie lgbm_heure                -> 'heure'
        strategie mm7 / mm56 / regle_paie   -> 'jour'
        statut hors_perimetre               -> 'jour'  (stockage monitoring)

    Returns
    -------
    tuple[dict[str, int], dict[str, str]]
        ``(id_par_libelle_nettoye, niveau_par_libelle_nettoye)``.

    Raises
    ------
    BatchInvalide
        Referentiel incoherent avec le registre, produit_id duplique, ou deux
        libelles distincts portant le meme identifiant.
    """
    if referentiel is None:
        referentiel = charger_referentiel_produits()
    if entrees_registre is None:
        from src.models.routage import charger_registre

        entrees_registre = charger_registre()

    # Le referentiel est deja valide (cardinalite, unicite, bornes) par
    # `charger_referentiel_produits`. On y ajoute le controle croise avec le
    # registre : sans lui, un produit_id pourrait exister sans maille.
    verifier_coherence_registre(referentiel, set(entrees_registre))

    ids: dict[str, int] = {}
    libelle_par_id: dict[int, str] = {}
    for libelle, produit_id in zip(
        referentiel["produit"].astype(str), referentiel["produit_id"].astype(int)
    ):
        if libelle in ids:
            raise BatchInvalide(
                f"Referentiel : libelle {libelle!r} present deux fois"
            )
        if produit_id in libelle_par_id:
            raise BatchInvalide(
                f"Referentiel : produit_id {produit_id} porte par deux libelles "
                f"differents ({libelle_par_id[produit_id]!r} et {libelle!r})"
            )
        ids[libelle] = produit_id
        libelle_par_id[produit_id] = libelle

    niveaux: dict[str, str] = {}
    for libelle, entree in entrees_registre.items():
        if entree.statut == "hors_perimetre":
            # Maille de STOCKAGE, pas une promotion en produit ML.
            niveaux[libelle] = "jour"
        elif entree.maille in NIVEAUX_RECONNUS:
            niveaux[libelle] = entree.maille
        else:
            raise BatchInvalide(
                f"{libelle!r} : maille {entree.maille!r} du registre inconnue du "
                f"batch. Mailles reconnues : {sorted(NIVEAUX_RECONNUS)}"
            )

    manquants = sorted(set(ids) - set(niveaux))
    if manquants:
        raise BatchInvalide(
            f"Produits sans niveau d'agregation : {manquants}"
        )
    return ids, niveaux


# ---------------------------------------------------------------------------
# Agregation
# ---------------------------------------------------------------------------


def _periode_de(instants: pd.Series, niveau: str) -> pd.Series:
    """Debut de la periode contenant chaque instant, a la maille donnee."""
    if niveau == "jour":
        return instants.dt.normalize()
    return instants.dt.floor(PAS_PAR_NIVEAU[niveau])


def _plage_horaire_id(debuts: pd.Series, niveau: str) -> pd.Series:
    """Rang 1-indexe du creneau dans la journee.

    Convention P8-1B section 3, reprise a l'identique : la valeur 1 designe le
    PREMIER creneau (00:00). C'est l'inverse exact de la formule de lecture de
    `src.data.adaptateur_sql._construire_slot_start`.
    """
    pas = PAS_PAR_NIVEAU[niveau]
    return ((debuts - debuts.dt.normalize()) // pas).astype("int64") + 1


class AgregateurBatch:
    """Transforme un :class:`Lot` de transactions en agregats.

    Pur calcul, sans effet de bord : c'est l':class:`EcrivainMonitoring` qui
    ecrit. Cette separation permet de tester la parite pandas/SQL sans base.
    """

    def __init__(
        self,
        referentiel: pd.DataFrame | None = None,
        entrees_registre: dict | None = None,
    ) -> None:
        self.ids, self.niveaux = construire_mapping_produits(
            referentiel, entrees_registre
        )

    # -- controles de qualite ------------------------------------------------

    def _normaliser(self, transactions: pd.DataFrame) -> pd.DataFrame:
        """Nettoie le libelle, valide les dates, refuse les produits inconnus."""
        table = transactions.copy()

        instants = pd.to_datetime(table["MN_date_op"], errors="coerce")
        if instants.isna().any():
            lignes = table.index[instants.isna()].tolist()[:5]
            raise BatchInvalide(
                f"Batch : MN_date_op invalide ou manquante (lignes {lignes}). "
                "Aucune date n'est inventee pour reparer une ligne."
            )
        table["_instant"] = instants

        # Nettoyage du libelle : voir `construire_mapping_produits`.
        libelles = table["Libelle_service_B3G"].astype(str).str.strip()
        inconnus = sorted(set(libelles.unique()) - set(self.ids))
        if inconnus:
            raise BatchInvalide(
                f"Batch : produit source inconnu du referentiel : {inconnus}. "
                "Un libelle inconnu n'est ni ignore ni rattache d'office : il "
                "signale une derive de la source et doit etre arbitre."
            )
        table["_libelle"] = libelles
        table["_produit_id"] = libelles.map(self.ids).astype("int64")
        table["_niveau"] = libelles.map(self.niveaux).astype(str)
        return table

    # -- calcul --------------------------------------------------------------

    def agreger(self, transactions: pd.DataFrame) -> pd.DataFrame:
        """Compte les transactions par ``(produit, periode, maille)``.

        La maille de chaque ligne est celle de SON produit : un lot melange les
        trois mailles, et c'est normal.

        Returns
        -------
        pandas.DataFrame
            Colonnes de :data:`COLONNES_AGREGAT`, triees par cle.
        """
        if transactions.empty:
            return self._agregat_vide()

        table = self._normaliser(transactions)

        morceaux = []
        for niveau, groupe in table.groupby("_niveau", sort=True):
            debuts = _periode_de(groupe["_instant"], niveau)
            compte = (
                groupe.assign(_debut=debuts)
                .groupby(["_produit_id", "_debut"], sort=True)
                .size()
                .reset_index(name="nb_transactions")
            )

            morceau = pd.DataFrame(
                {
                    "date_plage": compte["_debut"].dt.normalize(),
                    "niveau_agregation": niveau,
                    "produit_id": compte["_produit_id"].astype("int64"),
                    "nb_transactions": compte["nb_transactions"].astype("int64"),
                }
            )
            if niveau == "jour":
                # Une seule ligne par produit et par jour. Les trois colonnes
                # de creneau restent NULL : la journee n'est PAS eclatee.
                morceau["plage_horaire_id"] = pd.Series(
                    [pd.NA] * len(morceau), dtype="Int64"
                )
                morceau["heure_debut"] = pd.NaT
                morceau["heure_fin"] = pd.NaT
            else:
                morceau["plage_horaire_id"] = _plage_horaire_id(
                    compte["_debut"], niveau
                ).astype("Int64")
                morceau["heure_debut"] = compte["_debut"]
                morceau["heure_fin"] = compte["_debut"] + PAS_PAR_NIVEAU[niveau]
            morceaux.append(morceau[list(COLONNES_AGREGAT)])

        agregat = pd.concat(morceaux, ignore_index=True)
        self._valider_agregat(agregat)
        return agregat.sort_values(list(CLE_AGREGAT)).reset_index(drop=True)

    @staticmethod
    def _agregat_vide() -> pd.DataFrame:
        return pd.DataFrame(
            {
                "date_plage": pd.Series(dtype="datetime64[ns]"),
                "plage_horaire_id": pd.Series(dtype="Int64"),
                "heure_debut": pd.Series(dtype="datetime64[ns]"),
                "heure_fin": pd.Series(dtype="datetime64[ns]"),
                "niveau_agregation": pd.Series(dtype="object"),
                "produit_id": pd.Series(dtype="int64"),
                "nb_transactions": pd.Series(dtype="int64"),
            }
        )[list(COLONNES_AGREGAT)]

    def _valider_agregat(self, agregat: pd.DataFrame) -> None:
        """Controles de sortie. Chacun correspond a un refus explicite."""
        niveaux = set(agregat["niveau_agregation"].unique())
        inconnus = sorted(niveaux - NIVEAUX_RECONNUS)
        if inconnus:
            raise BatchInvalide(f"Batch : niveau_agregation incoherent {inconnus}")

        if (agregat["nb_transactions"] < 0).any():
            raise BatchInvalide(
                "Batch : nb_transactions negatif. Un COUNT(*) ne peut pas l'etre ; "
                "c'est un defaut de calcul, pas une donnee a absorber."
            )

        # Bornes de creneau, maille par maille.
        for niveau, maxi in SLOTS_PAR_NIVEAU.items():
            part = agregat[agregat["niveau_agregation"] == niveau]
            if part.empty:
                continue
            if niveau == "jour":
                for colonne in ("plage_horaire_id", "heure_debut", "heure_fin"):
                    if part[colonne].notna().any():
                        raise BatchInvalide(
                            f"Batch (maille 'jour') : {colonne} devrait etre NULL. "
                            "Une journee n'est jamais eclatee en creneaux."
                        )
                continue

            slots = part["plage_horaire_id"]
            if slots.isna().any():
                raise BatchInvalide(
                    f"Batch (maille {niveau!r}) : plage_horaire_id manquant"
                )
            hors = sorted(set(slots[(slots < 1) | (slots > maxi)].dropna().tolist()))
            if hors:
                raise BatchInvalide(
                    f"Batch (maille {niveau!r}) : plage_horaire_id hors 1..{maxi} : {hors}"
                )
            # Coherence des bornes : elles doivent CONFIRMER la cle, sinon
            # l'adaptateur les refusera en aval.
            attendu = part["date_plage"] + (slots.astype("int64") - 1) * PAS_PAR_NIVEAU[
                niveau
            ]
            if (part["heure_debut"] != attendu).any():
                raise BatchInvalide(
                    f"Batch (maille {niveau!r}) : heure_debut incoherente avec "
                    "(date_plage, plage_horaire_id)"
                )

        doublons = agregat.duplicated(subset=list(CLE_AGREGAT))
        if doublons.any():
            exemples = agregat.loc[doublons, list(CLE_AGREGAT)].head(3)
            raise BatchInvalide(
                f"Batch : {int(doublons.sum())} doublon(s) d'agregation sur "
                f"{list(CLE_AGREGAT)}.\n{exemples.to_string(index=False)}"
            )

    # -- recalcul en valeur absolue -----------------------------------------

    def periodes_touchees(self, agregat: pd.DataFrame) -> dict[str, pd.DataFrame]:
        """Periodes que le lot a modifiees, par maille.

        C'est l'ensemble a RECALCULER integralement pour rester idempotent.
        """
        touchees: dict[str, pd.DataFrame] = {}
        for niveau, part in agregat.groupby("niveau_agregation", sort=True):
            touchees[str(niveau)] = part[list(CLE_AGREGAT)].drop_duplicates()
        return touchees

    def recalculer(
        self,
        source: SourceTransactions,
        agregat_lot: pd.DataFrame,
        horizon: pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        """Recompte INTEGRALEMENT chaque periode touchee par le lot.

        C'est le coeur de l'idempotence : le resultat ne depend que du contenu
        de la source sur ces periodes, jamais de l'historique des lots.

        Le recalcul lit ``]debut_min - epsilon, fin_max]`` en une seule requete
        par maille, puis recompte en memoire : on ne fait pas une requete par
        periode.

        Parameters
        ----------
        horizon : pandas.Timestamp, optional
            Borne haute INCLUSE au-dela de laquelle le recalcul ne doit RIEN
            lire. C'est une garantie de causalite, et elle est essentielle :
            une periode de 15 minutes est presque toujours a cheval sur
            l'instant courant, et sans cette borne le recalcul compterait des
            transactions du FUTUR par rapport au batch. Le creneau 00:00-00:15
            vu a 00:02 doit valoir ce qui s'est produit jusqu'a 00:02, pas le
            total final du creneau. Sans horizon, le comptage ne serait pas
            faux a la fin de la journee, mais il serait faux a chaque instant
            intermediaire — et c'est precisement ce que le dashboard affiche.
        """
        if agregat_lot.empty:
            return agregat_lot

        recalcules = []
        for niveau, part in agregat_lot.groupby("niveau_agregation", sort=True):
            pas = PAS_PAR_NIVEAU[niveau]
            if niveau == "jour":
                debuts = part["date_plage"]
            else:
                debuts = part["heure_debut"]
            debut_min = pd.Timestamp(debuts.min())
            fin_max = pd.Timestamp(debuts.max()) + pas

            produits = set(part["produit_id"].astype(int))

            # Borne basse EXCLUE cote source : on veut ]debut_min - 1s, fin_max]
            # pour inclure debut_min lui-meme. La borne haute ne depasse jamais
            # l'horizon du batch (voir docstring).
            borne_haute = fin_max - pd.Timedelta(seconds=1)
            if horizon is not None:
                borne_haute = min(borne_haute, pd.Timestamp(horizon))

            lot_complet = source.lire(debut_min - pd.Timedelta(seconds=1), borne_haute)
            if lot_complet.est_vide:
                continue

            complet = self.agreger(lot_complet.transactions)
            garde = (complet["niveau_agregation"] == niveau) & complet[
                "produit_id"
            ].isin(produits)
            recalcules.append(complet[garde])

        if not recalcules:
            return self._agregat_vide()

        resultat = pd.concat(recalcules, ignore_index=True)
        # On ne garde que les periodes effectivement touchees par le lot : le
        # recalcul a pu ramener des periodes voisines de la meme fenetre.
        cle = list(CLE_AGREGAT)
        attendues = agregat_lot[cle].drop_duplicates()
        resultat = resultat.merge(attendues, on=cle, how="inner")
        return resultat.sort_values(cle).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Ecriture
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EtatTempsReel:
    """Etat du worker temps reel, tel que la base le porte (DDL 08).

    Attributes
    ----------
    dernier_row_id : int
        Plus grand ``_row_id`` dont le traitement a ete ECRIT avec succes.
        ``0`` = rien traite. Le worker s'en sert pour UNE seule chose :
        retrouver les lignes insérées apres coup dont ``MN_date_op`` tombe
        HORS de la fenetre courante.
    derniere_borne_fin : pandas.Timestamp or None
        ``T`` du dernier cycle REUSSI. Information de COUVERTURE, destinee a
        l'API pour distinguer un ``0`` mesure d'un ``null`` ignore. **Elle
        n'est jamais lue pour calculer une fenetre** : la fenetre vient de
        l'horloge, et d'elle seule. ``None`` = aucun cycle n'a reussi.
    statut : str
        L'une de :data:`STATUTS_TEMPS_REEL`.
    message : str or None
        Cause de l'echec, non vide si et seulement si ``statut == 'erreur'``.
    cycles_executes, transactions_traitees : int
        Compteurs cumules de supervision. Aucune brique metier n'en depend.
    """

    dernier_row_id: int = 0
    derniere_borne_fin: pd.Timestamp | None = None
    statut: str = "jamais_execute"
    message: str | None = None
    cycles_executes: int = 0
    transactions_traitees: int = 0

    @property
    def a_deja_reussi(self) -> bool:
        """Un cycle au moins s'est termine par une ecriture reussie."""
        return self.derniere_borne_fin is not None


class EcrivainMonitoring:
    """UPSERT idempotent dans ``dbo.monitoring_activite_produits``.

    Convention des horodatages, appliquee sans exception :

    ``date_creation``
        posee a l'INSERT, JAMAIS reecrite. Elle date la naissance de la ligne
        d'agregation.
    ``date_derniere_maj``
        posee a l'INSERT, puis reecrite a chaque UPDATE qui change
        EFFECTIVEMENT ``nb_transactions``. Un rejeu qui reecrit la meme valeur
        ne la touche pas : sans cette precaution, l'idempotence serait vraie
        pour la mesure mais fausse pour les metadonnees, et un rejeu se verrait
        dans la base.

    Ni l'une ni l'autre n'est une feature ML. Elles ne remplacent pas le
    controle de fraicheur P6, qui raisonne sur ``slot_start``.
    """

    def __init__(self, fabrique_connexion=None) -> None:
        if fabrique_connexion is None:
            from database.connexion import connexion as fabrique_connexion
        self._connexion = fabrique_connexion

    def ecrire(self, agregat: pd.DataFrame, maintenant=None) -> dict[str, int]:
        """Ecrit l'agregat en valeur absolue. Renvoie les compteurs I/U/inchange."""
        compteurs = {"inserees": 0, "mises_a_jour": 0, "inchangees": 0}
        if agregat.empty:
            return compteurs

        lignes = [
            (
                str(r.niveau_agregation),
                int(r.produit_id),
                pd.Timestamp(r.date_plage).to_pydatetime().date(),
                None if pd.isna(r.plage_horaire_id) else int(r.plage_horaire_id),
                None if pd.isna(r.heure_debut) else pd.Timestamp(r.heure_debut).to_pydatetime(),
                None if pd.isna(r.heure_fin) else pd.Timestamp(r.heure_fin).to_pydatetime(),
                int(r.nb_transactions),
            )
            for r in agregat.itertuples(index=False)
        ]

        # MERGE plutot qu'un aller-retour SELECT puis INSERT/UPDATE : une seule
        # passe, et l'unicite est garantie par UX_monitoring_agregat.
        # `date_creation` n'apparait QUE dans la branche INSERT.
        # `date_derniere_maj` n'est reecrite que si la valeur change vraiment.
        merge = f"""
        MERGE {TABLE_CIBLE} WITH (HOLDLOCK) AS cible
        USING (VALUES (?, ?, ?, ?, ?, ?, ?))
              AS source (niveau_agregation, produit_id, date_plage,
                         plage_horaire_id, heure_debut, heure_fin, nb_transactions)
        ON  cible.niveau_agregation = source.niveau_agregation
        AND cible.produit_id        = source.produit_id
        AND cible.date_plage        = source.date_plage
        AND (cible.plage_horaire_id = source.plage_horaire_id
             OR (cible.plage_horaire_id IS NULL AND source.plage_horaire_id IS NULL))
        WHEN MATCHED AND cible.nb_transactions <> source.nb_transactions THEN
            UPDATE SET nb_transactions   = source.nb_transactions,
                       date_derniere_maj = SYSUTCDATETIME()
        WHEN NOT MATCHED BY TARGET THEN
            INSERT (date_plage, plage_horaire_id, heure_debut, heure_fin,
                    niveau_agregation, produit_id, nb_transactions,
                    date_creation, date_derniere_maj)
            VALUES (source.date_plage, source.plage_horaire_id, source.heure_debut,
                    source.heure_fin, source.niveau_agregation, source.produit_id,
                    source.nb_transactions, SYSUTCDATETIME(), SYSUTCDATETIME())
        OUTPUT $action;
        """

        with self._connexion() as conn:
            curseur = conn.cursor()
            for ligne in lignes:
                curseur.execute(merge, ligne)
                action = curseur.fetchone()
                if action is None:
                    compteurs["inchangees"] += 1
                elif action[0] == "INSERT":
                    compteurs["inserees"] += 1
                else:
                    compteurs["mises_a_jour"] += 1
                curseur.nextset()
            conn.commit()
        return compteurs

    # -- etat du batch -------------------------------------------------------

    def lire_etat(self, flux: str) -> tuple[pd.Timestamp | None, int]:
        """``(watermark_date_op, watermark_row_id)`` du flux, ou ``(None, 0)``."""
        with self._connexion() as conn:
            curseur = conn.cursor()
            curseur.execute(
                f"SELECT watermark_date_op, watermark_row_id FROM {TABLE_ETAT} "
                "WHERE flux = ?",
                (flux,),
            )
            ligne = curseur.fetchone()
        if ligne is None:
            return None, 0
        date_op = pd.Timestamp(ligne[0]) if ligne[0] is not None else None
        return date_op, int(ligne[1])

    def ecrire_etat(
        self,
        flux: str,
        watermark_date_op: pd.Timestamp | None,
        watermark_row_id: int,
        transactions_lues: int,
    ) -> None:
        """Avance l'etat du flux. Le watermark ne recule jamais."""
        sql = f"""
        MERGE {TABLE_ETAT} WITH (HOLDLOCK) AS cible
        USING (VALUES (?, ?, ?, ?)) AS source (flux, wm_date, wm_row, lues)
        ON cible.flux = source.flux
        WHEN MATCHED THEN
            UPDATE SET watermark_date_op = source.wm_date,
                       watermark_row_id  = source.wm_row,
                       batchs_executes   = cible.batchs_executes + 1,
                       transactions_lues = cible.transactions_lues + source.lues,
                       maj_le            = SYSUTCDATETIME()
        WHEN NOT MATCHED BY TARGET THEN
            INSERT (flux, watermark_date_op, watermark_row_id,
                    batchs_executes, transactions_lues, maj_le)
            VALUES (source.flux, source.wm_date, source.wm_row,
                    1, source.lues, SYSUTCDATETIME());
        """
        with self._connexion() as conn:
            curseur = conn.cursor()
            curseur.execute(
                sql,
                (
                    flux,
                    watermark_date_op.to_pydatetime()
                    if watermark_date_op is not None
                    else None,
                    int(watermark_row_id),
                    int(transactions_lues),
                ),
            )
            conn.commit()

    # -- etat du worker TEMPS REEL (DDL 08) ----------------------------------
    #
    # Trois methodes, et le decoupage n'est pas cosmetique : la voie de l'ECHEC
    # ne prend NI `dernier_row_id` NI `borne_fin` en parametre. Il est donc
    # structurellement impossible qu'un cycle en echec avance la couverture,
    # sans qu'aucun controle a l'execution n'ait a le verifier.

    def lire_etat_temps_reel(self, flux: str) -> EtatTempsReel:
        """Etat du flux temps reel, ou l'etat neutre si le flux est inconnu.

        Un flux absent rend :class:`EtatTempsReel` par defaut — `row_id` a 0,
        couverture a ``None``, statut ``'jamais_execute'``. Aucune valeur n'est
        fabriquee : « rien traite » et « traite jusqu'a un instant inconnu »
        seraient deux affirmations differentes, et seule la premiere est vraie.
        """
        with self._connexion() as conn:
            curseur = conn.cursor()
            curseur.execute(
                "SELECT dernier_row_id, derniere_borne_fin, statut, message, "
                f"cycles_executes, transactions_traitees FROM {TABLE_ETAT_TEMPS_REEL} "
                "WHERE flux = ?",
                (str(flux),),
            )
            ligne = curseur.fetchone()
        if ligne is None:
            return EtatTempsReel()
        return EtatTempsReel(
            dernier_row_id=int(ligne[0]),
            derniere_borne_fin=(
                pd.Timestamp(ligne[1]) if ligne[1] is not None else None
            ),
            statut=str(ligne[2]),
            message=ligne[3],
            cycles_executes=int(ligne[4]),
            transactions_traitees=int(ligne[5]),
        )

    def ecrire_succes_temps_reel(
        self,
        flux: str,
        dernier_row_id: int,
        borne_fin: pd.Timestamp,
        transactions_traitees: int = 0,
    ) -> None:
        """Enregistre un cycle REUSSI. A appeler APRES `ecrire`, jamais avant.

        L'ordre importe et ne doit pas etre inverse : ecrire l'etat avant les
        agregats laisserait, en cas de panne entre les deux, un etat affirmant
        « traite » devant des donnees absentes. Dans l'ordre retenu, la meme
        panne laisse des donnees ecrites et un etat en retard — que le cycle
        suivant corrige en rejouant, sans effet grace au MERGE en valeur
        absolue.

        `borne_fin` est TRONQUEE a la seconde cote Python, et non laissee a
        l'arrondi de `datetime2(0)` : celui-ci arrondit au plus proche et
        pourrait rendre une couverture SUPERIEURE au `T` reellement traite,
        donc faire declarer traitee par l'API une periode qui ne l'est pas
        tout a fait. Tronquer ne peut qu'aller dans le sens prudent.

        GARDE DE MONOTONIE (etape 6)
        ----------------------------
        `derniere_borne_fin` ne RECULE jamais : la branche `WHEN MATCHED`
        n'ecrit `source.borne_fin` que s'il est STRICTEMENT superieur a la
        valeur en place. Le `CASE` est evalue a l'interieur du `MERGE`, donc
        dans la meme instruction atomique et sous le `HOLDLOCK` deja pose : il
        n'y a pas de fenetre entre un `SELECT` de comparaison et l'`UPDATE`.

        Ce que la garde empeche, et que le verrou seul ne suffisait pas a
        exclure — deux workers dont les ecritures se croisent :

            A : T=10:02, lent   B : T=10:04, rapide
            B ecrit 10:04 ; A ecrit ensuite 10:02  ->  REGRESSION

        Une couverture qui recule fait afficher `null` a l'API sur des minutes
        pourtant mesurees. Le `sp_getapplock` de :meth:`verrou_temps_reel`
        rend deja ce croisement improbable ; cette garde le rend IMPOSSIBLE,
        y compris si un exploitant lance deux workers depuis deux sessions.

        `dernier_row_id` n'est volontairement PAS garde de la meme facon : le
        chemin temps reel y ecrit toujours `0` (il ne SELECTionne aucun
        `_row_id`), il n'y a donc rien a faire reculer. Lui poser une garde
        laisserait croire que cette colonne est alimentee.
        """
        borne = pd.Timestamp(borne_fin).floor("s").to_pydatetime()
        sql = f"""
        MERGE {TABLE_ETAT_TEMPS_REEL} WITH (HOLDLOCK) AS cible
        USING (VALUES (?, ?, ?, ?)) AS source (flux, row_id, borne_fin, tx)
        ON cible.flux = source.flux
        WHEN MATCHED THEN
            UPDATE SET dernier_row_id        = source.row_id,
                       derniere_borne_fin    =
                           CASE
                               WHEN cible.derniere_borne_fin IS NULL
                                   THEN source.borne_fin
                               WHEN source.borne_fin > cible.derniere_borne_fin
                                   THEN source.borne_fin
                               ELSE cible.derniere_borne_fin
                           END,
                       derniere_execution    = SYSDATETIME(),
                       statut                = 'ok',
                       message               = NULL,
                       cycles_executes       = cible.cycles_executes + 1,
                       transactions_traitees = cible.transactions_traitees
                                               + source.tx
        WHEN NOT MATCHED BY TARGET THEN
            INSERT (flux, dernier_row_id, derniere_borne_fin,
                    derniere_execution, statut, message,
                    cycles_executes, transactions_traitees)
            VALUES (source.flux, source.row_id, source.borne_fin,
                    SYSDATETIME(), 'ok', NULL,
                    1, source.tx);
        """
        with self._connexion() as conn:
            curseur = conn.cursor()
            curseur.execute(
                sql,
                (str(flux), int(dernier_row_id), borne, int(transactions_traitees)),
            )
            conn.commit()

    def ecrire_echec_temps_reel(self, flux: str, message: str) -> None:
        """Enregistre un cycle en ECHEC, sans toucher a la couverture.

        `dernier_row_id` et `derniere_borne_fin` sont laisses EXACTEMENT en
        l'etat : un cycle qui a echoue n'a rien traite de plus, et le cycle
        suivant doit reprendre au meme point. Seuls la trace d'execution, le
        statut, le message et le compteur de cycles bougent.

        Un flux encore inconnu qui echoue des son premier cycle est cree avec
        `dernier_row_id = 0` et une couverture `NULL` : l'echec est trace sans
        qu'aucune couverture ne soit inventee.

        Raises
        ------
        ValueError
            Message vide. `CK_btr_message_si_erreur` le refuserait en base ;
            l'erreur est levee ici pour qu'elle porte le nom du flux plutot
            qu'un numero de contrainte.
        """
        if message is None or not str(message).strip():
            raise ValueError(
                f"Etat temps reel du flux {flux!r} : un statut 'erreur' exige "
                "un message non vide. Un echec sans cause n'est pas "
                "exploitable en supervision."
            )
        sql = f"""
        MERGE {TABLE_ETAT_TEMPS_REEL} WITH (HOLDLOCK) AS cible
        USING (VALUES (?, ?)) AS source (flux, message)
        ON cible.flux = source.flux
        WHEN MATCHED THEN
            UPDATE SET derniere_execution = SYSDATETIME(),
                       statut             = 'erreur',
                       message            = source.message,
                       cycles_executes    = cible.cycles_executes + 1
        WHEN NOT MATCHED BY TARGET THEN
            INSERT (flux, dernier_row_id, derniere_borne_fin,
                    derniere_execution, statut, message,
                    cycles_executes, transactions_traitees)
            VALUES (source.flux, 0, NULL,
                    SYSDATETIME(), 'erreur', source.message,
                    1, 0);
        """
        with self._connexion() as conn:
            curseur = conn.cursor()
            curseur.execute(sql, (str(flux), str(message)[:500]))
            conn.commit()

    # -- exclusion mutuelle des workers temps reel ---------------------------

    @contextmanager
    def verrou_temps_reel(self, flux: str, timeout_ms: int = 0):
        """Verrou exclusif PAR FLUX, tenu pendant tout le bloc `with`.

        Usage :

            with ecrivain.verrou_temps_reel(flux) as obtenu:
                if not obtenu:
                    return            # un autre worker travaille : on saute
                ...                   # le cycle, protege

        POURQUOI UN GESTIONNAIRE DE CONTEXTE, ET PAS DEUX METHODES
        -----------------------------------------------------------
        C'est la seule forme qui rende la contrainte de `sp_getapplock`
        STRUCTURELLE plutot que documentaire. Avec `@LockOwner = 'Session'`, le
        verrou n'existe que tant que vit LA CONNEXION qui l'a pris — or toutes
        les autres methodes de cette classe ouvrent puis referment leur
        connexion dans un `with self._connexion()`. Un couple
        `acquerir()` / `liberer()` bati sur ce meme mecanisme prendrait le
        verrou sur une connexion A, la refermerait aussitot — liberant le
        verrou — et tenterait de le relacher depuis une connexion B qui ne le
        detient pas. Le worker croirait etre protege sans l'etre, et rien ne le
        signalerait.

        Ici la connexion du verrou est ouverte a l'entree du bloc et refermee a
        la sortie : elle EST la duree de vie du verrou. C'est une connexion
        SUPPLEMENTAIRE et dediee, ouverte le temps d'un cycle ; le comportement
        de `ecrire`, `ecrire_succes_temps_reel` et de toutes les autres
        methodes est strictement inchange — elles continuent d'ouvrir la leur.

        Le `commit` qui suit l'acquisition n'est pas cosmetique : sans lui, la
        transaction implicite ouverte par pyodbc resterait active pendant tout
        le cycle et retiendrait des verrous de la base. Il ne relache PAS le
        verrou applicatif, qui est possede par la SESSION et non par la
        transaction — c'est precisement pourquoi `'Session'` est retenu.

        Parameters
        ----------
        flux : str
            Nomme la ressource : ``mywafacash_tr_<flux>``. Deux flux distincts
            ne s'excluent donc jamais.
        timeout_ms : int, default 0
            Attente maximale. `0` = echec IMMEDIAT si le verrou est pris. C'est
            le defaut voulu : un worker qui attendrait le verrou verrait son
            `T` vieillir pendant l'attente et traiterait une fenetre decalee.
            Mieux vaut sauter le cycle et repartir sur la grille.

        Yields
        ------
        bool
            ``True`` si le verrou est detenu par ce bloc. ``False`` = un autre
            worker le detient. Ce n'est PAS une erreur, et l'appelant ne doit
            ni le tracer comme un echec ni ecrire quoi que ce soit.

        Notes
        -----
        Codes de retour de `sp_getapplock` : `0` accorde, `1` accorde apres
        attente, `-1` expire, `-2` annule, `-3` victime d'un interblocage,
        `-999` erreur de parametre. Seuls les codes >= 0 valent « obtenu ».
        """
        ressource = f"{PREFIXE_VERROU_TEMPS_REEL}{flux}"
        acquerir = """
        DECLARE @resultat int;
        EXEC @resultat = sp_getapplock
             @Resource   = ?,
             @LockMode   = 'Exclusive',
             @LockOwner  = 'Session',
             @LockTimeout = ?;
        SELECT @resultat;
        """
        liberer = """
        DECLARE @resultat int;
        EXEC @resultat = sp_releaseapplock
             @Resource  = ?,
             @LockOwner = 'Session';
        SELECT @resultat;
        """
        with self._connexion() as conn:
            curseur = conn.cursor()
            curseur.execute(acquerir, (ressource, int(timeout_ms)))
            ligne = curseur.fetchone()
            code = int(ligne[0]) if ligne is not None and ligne[0] is not None else -999
            conn.commit()
            obtenu = code >= 0
            if not obtenu:
                logger.debug("verrou %s refuse (code %s)", ressource, code)
            try:
                yield obtenu
            finally:
                # Libere explicitement plutot que de compter sur la fermeture
                # de la session : l'echec de liberation ne doit jamais masquer
                # l'exception du cycle, d'ou le `try` interne. La fermeture de
                # la connexion, juste apres, relache de toute facon le verrou.
                if obtenu:
                    try:
                        curseur.execute(liberer, (ressource,))
                        curseur.fetchone()
                        conn.commit()
                    except Exception:  # noqa: BLE001 - la fermeture suffira
                        logger.exception("echec de liberation du verrou %s", ressource)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


class Batch:
    """Un tour de batch : lire un lot, agreger, recalculer, ecrire, avancer.

    Le batch ne connait de la source que l'interface
    :class:`~src.data.source_transactions.SourceTransactions`. Passer de la
    simulation a la production consiste a changer l'objet passe au
    constructeur — pas une ligne de ce code.
    """

    def __init__(
        self,
        source: SourceTransactions,
        agregateur: AgregateurBatch | None = None,
        ecrivain: EcrivainMonitoring | None = None,
        flux: str = "simulation",
    ) -> None:
        self.source = source
        self.agregateur = agregateur if agregateur is not None else AgregateurBatch()
        self.ecrivain = ecrivain if ecrivain is not None else EcrivainMonitoring()
        self.flux = flux

    def executer(self, borne_haute: pd.Timestamp) -> RapportBatch:
        """Traite ``]watermark, borne_haute]`` et avance le watermark.

        Rejouer cet appel avec la meme ``borne_haute`` est SANS EFFET : le
        watermark a deja atteint la borne, le lot est vide.

        Rejouer avec un watermark force en arriere recalcule les memes periodes
        et reecrit les memes valeurs : l'etat final est identique.
        """
        borne_haute = pd.Timestamp(borne_haute)
        # Ce chemin-ci est celui du WATERMARK TECHNIQUE : il lit `_row_id` et
        # les retardataires. Une source qui n'en porte pas n'est pas une source
        # degradee, c'est une source destinee aux chemins SANS ETAT. On le dit
        # ici plutot que de laisser un `None` se propager jusqu'a un `max()`.
        if not self.source.porte_row_id:
            raise BatchInvalide(
                f"Batch.executer : la source {type(self.source).__name__} ne "
                "porte pas `_row_id`, indispensable au watermark technique et "
                "aux retardataires. Utiliser un chemin sans etat."
            )
        watermark_date, watermark_row = self.ecrivain.lire_etat(self.flux)

        rapport = RapportBatch(
            borne_basse=watermark_date,
            borne_haute=borne_haute,
            watermark_row_id=watermark_row,
        )

        if watermark_date is not None and borne_haute < watermark_date:
            raise BatchInvalide(
                f"Batch : borne_haute {borne_haute} anterieure au watermark "
                f"{watermark_date}. Le batch n'ecrase pas le passe a l'aveugle ; "
                "un rejeu deliberé passe par une reinitialisation explicite du flux."
            )

        # 1. Lot nominal : la fenetre de temps non encore traitee.
        lot = self.source.lire(watermark_date, borne_haute, watermark_row)

        # 2. Retardataires : lignes inserees APRES coup sous le watermark deja
        #    atteint. Vides en simulation, pas en production. Elles sont
        #    ajoutees au lot pour que leurs periodes soient recalculees.
        retardataires = pd.DataFrame()
        if watermark_date is not None and watermark_row > 0:
            retardataires = self.source.lire_retardataires(
                watermark_date, watermark_row
            )
            rapport.retardataires = len(retardataires)
            if len(retardataires):
                rapport.avertissements.append(
                    f"{len(retardataires)} transaction(s) arrivee(s) apres coup sous "
                    f"le watermark {watermark_date} : leurs periodes sont recalculees."
                )

        transactions = (
            pd.concat([lot.transactions, retardataires], ignore_index=True)
            if len(retardataires)
            else lot.transactions
        )
        rapport.transactions_lues = len(transactions)

        if transactions.empty:
            # Un batch sans transaction est normal (creneau creux, nuit). On
            # avance quand meme le watermark temporel : sinon le batch relirait
            # indefiniment la meme fenetre vide.
            self.ecrivain.ecrire_etat(
                self.flux, borne_haute, max(watermark_row, lot.row_id_max), 0
            )
            rapport.watermark_row_id = max(watermark_row, lot.row_id_max)
            return rapport

        # 3. Agregation du lot -> periodes touchees.
        agregat_lot = self.agregateur.agreger(transactions)
        rapport.periodes_touchees = len(agregat_lot)
        rapport.niveaux = (
            agregat_lot["niveau_agregation"].value_counts().to_dict()
        )

        # 4. Recalcul INTEGRAL de ces periodes : c'est ce qui rend le batch
        #    idempotent et tolerant a un lot partiel (une periode a cheval sur
        #    deux batchs est recomptee en entier, pas additionnee).
        agregat = self.agregateur.recalculer(
            self.source, agregat_lot, horizon=borne_haute
        )
        rapport.transactions_agregees = int(agregat["nb_transactions"].sum())

        # 5. Ecriture en valeur absolue.
        compteurs = self.ecrivain.ecrire(agregat)
        rapport.lignes_inserees = compteurs["inserees"]
        rapport.lignes_mises_a_jour = compteurs["mises_a_jour"]
        rapport.lignes_inchangees = compteurs["inchangees"]

        # 6. Avancee du watermark.
        nouveau_row = max(watermark_row, lot.row_id_max)
        if len(retardataires):
            nouveau_row = max(nouveau_row, int(retardataires["_row_id"].max()))
        self.ecrivain.ecrire_etat(
            self.flux, borne_haute, nouveau_row, len(transactions)
        )
        rapport.watermark_row_id = nouveau_row

        logger.info(
            "Batch %s ]%s, %s] : %d tx -> %d periodes (%d I / %d U / %d =)",
            self.flux,
            watermark_date,
            borne_haute,
            rapport.transactions_lues,
            rapport.periodes_touchees,
            rapport.lignes_inserees,
            rapport.lignes_mises_a_jour,
            rapport.lignes_inchangees,
        )
        return rapport
