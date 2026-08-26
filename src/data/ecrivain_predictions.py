"""Persistance des previsions ML dans ``monitoring_predictions`` (etape P8-4).

Le dernier maillon
------------------
P8-3 s'arretait en memoire : l'ordonnanceur rendait des `ResultatPrevision` et
un rapport, rien de plus. Ce module ferme la chaine :

    raw_transactions -> batch -> monitoring_activite_produits
        -> Ordonnanceur -> Predicteur -> ResultatPrevision
        -> EcrivainPredictions -> monitoring_predictions -> Dashboard

Responsabilite UNIQUE : traduire un resultat Python en une ligne SQL. Ce module

- ne recalcule aucune feature et n'en persiste aucune ;
- ne recalcule aucune prevision et ne charge aucun modele ;
- ne modifie ni le statut, ni le message, ni la valeur ;
- ne decide d'aucun routage ;
- n'applique ni clip, ni ``max(0, .)``, ni ``fillna(0)``. Le moteur reste seul
  responsable de la validite de sa sortie ; « corriger » ici une valeur
  negative masquerait un defaut du moteur au lieu de le reveler.

Ce qui n'est PAS ecrit
----------------------
Un resultat sans maille du registre ne produit AUCUNE ligne. Cela couvre les 25
produits hors perimetre (`maille=None`) : il n'y a pas de prevision a ecrire.
Le refus est comptabilise dans le rapport, jamais silencieux.

Les 3 regles gelees de Classe 2 (`maille='jour'`) SONT persistees, a leur propre
grain : une ligne par (produit, date), avec `plage_horaire_id`, `heure_debut` et
`heure_fin` a NULL. Aucun creneau 1..96 n'est fabrique pour elles -- les
transformer en previsions 15min ou heure inventerait de la donnee, et la
contrainte `CK_predictions_forme_maille` l'interdit structurellement.

En revanche un resultat de la bonne maille mais SANS valeur (`prediction=None`,
statut `donnees_invalides`, `historique_insuffisant`, ...) EST ecrit, avec
`prediction = NULL` et son message. Savoir qu'une prevision etait attendue et
n'a pas pu etre produite est une information d'exploitation ; la supprimer
rendrait le trou indiscernable d'une maille jamais declenchee.

Cle d'idempotence
-----------------
    (produit_id, niveau_agregation, date_plage, plage_horaire_id)

C'est la projection exacte de la cle `(niveau, instant_cible)` du
`JournalMailles` de P8-3, produit par produit : un instant cible et une maille
determinent `date_plage` et `plage_horaire_id`, et le lot decline les produits.
L'ecrivain n'introduit donc pas une seconde logique d'idempotence, il porte la
meme en base. La contrainte est tenue par `UX_predictions_maille`, pas seulement
par ce code.

Local et production
-------------------
La fabrique de connexion est injectee. En exploitation elle vient de
`database.connexion` (SQL Server / pyodbc) ; en simulation locale, les tests
injectent une base double. Le SQL emis est du T-SQL `MERGE`, celui de la cible
reelle : aucune branche « mode CSV ».
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import pandas as pd

from src.data.adaptateur_sql import PAS_PAR_NIVEAU, SLOTS_PAR_NIVEAU
from src.data.referentiel_produits import charger_referentiel_produits
from src.inference.exceptions import DonneesInvalides
from src.inference.types import STATUT_SERVI, ResultatPrevision

logger = logging.getLogger(__name__)

TABLE_PREDICTIONS = "dbo.monitoring_predictions"

#: Mailles persistables : les trois que declare le registre de routage. C'est
#: volontairement PLUS LARGE que `NIVEAUX_CADENCES` de P8-3, qui ne parle que de
#: cadencement intra-journalier. Une maille non cadencee par l'ordonnanceur
#: reste parfaitement persistable des lors que le moteur produit son resultat.
NIVEAUX_PERSISTES = frozenset({"15min", "heure", "jour"})

#: Mailles portant un creneau dans la journee. La maille `jour` n'en fait pas
#: partie : son grain est (produit, date), et lui attribuer un
#: `plage_horaire_id` fabriquerait un creneau qui n'a jamais ete predit.
NIVEAUX_AVEC_CRENEAU = frozenset({"15min", "heure"})

#: Colonnes de la table, dans l'ordre du schema. `prediction_id` est omis :
#: il est genere par SQL (IDENTITY) et n'est jamais fourni par le code.
COLONNES_PREDICTIONS = (
    "date_plage",
    "plage_horaire_id",
    "heure_debut",
    "heure_fin",
    "niveau_agregation",
    "produit_id",
    "prediction",
    "statut",
    "message",
)

#: Colonnes dont l'ABSENCE (`None`) doit survivre au DataFrame. Elles sont
#: forcees en dtype `object` : laisser pandas inferer promouvrait un lot mixte
#: en float64 et transformerait chaque `None` en `NaN` — donc une valeur ecrite
#: la ou le contrat exige un NULL. Les trois colonnes de forme en font partie
#: depuis que la maille `jour` les laisse NULL.
COLONNES_OBJET = frozenset(
    {"prediction", "message", "plage_horaire_id", "heure_debut", "heure_fin"}
)

#: Cle metier, celle que porte `UX_predictions_maille`.
CLE_PREDICTION = ("produit_id", "niveau_agregation", "date_plage", "plage_horaire_id")


@dataclass
class RapportEcriture:
    """Ce qu'un appel a :meth:`EcrivainPredictions.ecrire` a fait.

    `ignorees_hors_maille` n'est pas un detail : c'est la trace explicite que
    des resultats ont ete VUS et volontairement non ecrits. Sans ce compteur,
    « aucune ligne pour ce produit » serait indiscernable d'un oubli.
    """

    lignes_recues: int = 0
    inserees: int = 0
    mises_a_jour: int = 0
    inchangees: int = 0
    #: Resultats non persistes faute de maille cadencee (hors perimetre, jour).
    ignorees_hors_maille: int = 0
    #: Libelles concernes, pour l'exploitation.
    produits_ignores: list[str] = field(default_factory=list)

    @property
    def ecrites(self) -> int:
        return self.inserees + self.mises_a_jour + self.inchangees


# ---------------------------------------------------------------------------
# Traduction : ResultatPrevision -> lignes SQL
# ---------------------------------------------------------------------------


def _plage_horaire_id(instant: pd.Timestamp, niveau: str) -> int:
    """Rang 1-indexe du creneau dans la journee, a la maille donnee.

    Inverse exact de `adaptateur_sql._construire_slot_start`, et identique a
    `batch_agregation._plage_horaire_id` : les trois formules doivent rendre le
    meme entier, sans quoi la jointure reel <-> prevision serait decalee. La
    convention depend de `niveau` : 1..96 a 15 min, 1..24 a l'heure. Jamais
    1..96 pour la maille heure.
    """
    pas = PAS_PAR_NIVEAU[niveau]
    depuis_minuit = instant - instant.normalize()
    if depuis_minuit % pas != pd.Timedelta(0):
        raise DonneesInvalides(
            f"EcrivainPredictions : instant {instant} non aligne sur la maille "
            f"{niveau!r} (pas {pas}). Un instant desaligne donnerait un "
            f"plage_horaire_id faux, donc une jointure fausse au reel."
        )
    slot = int(depuis_minuit // pas) + 1
    maxi = SLOTS_PAR_NIVEAU[niveau]
    if not 1 <= slot <= maxi:
        raise DonneesInvalides(
            f"EcrivainPredictions : plage_horaire_id {slot} hors 1..{maxi} "
            f"pour la maille {niveau!r}"
        )
    return slot


def resultats_en_lignes(
    resultats: list[ResultatPrevision] | tuple[ResultatPrevision, ...],
    mapping_produit_vers_id: dict[str, int] | None = None,
) -> tuple[pd.DataFrame, RapportEcriture]:
    """Traduit des resultats du moteur en lignes de `monitoring_predictions`.

    Pure : aucune connexion, aucun effet de bord. C'est ce qui permet de tester
    la structure temporelle et la conservation des valeurs sans base.

    Les resultats sans maille (``None``, produits hors perimetre) sont ECARTES
    et comptes. Les resultats de maille ``'jour'`` sont ECRITS, au grain
    (produit, date), avec creneau et bornes horaires a ``None``.

    Returns
    -------
    (DataFrame, RapportEcriture)
        Le DataFrame porte :data:`COLONNES_PREDICTIONS`, une ligne par resultat
        persistable, deduplique sur :data:`CLE_PREDICTION` (dernier gagnant).
    """
    if mapping_produit_vers_id is None:
        referentiel = charger_referentiel_produits()
        mapping_produit_vers_id = dict(
            zip(referentiel["produit"].astype(str), referentiel["produit_id"].astype(int))
        )

    rapport = RapportEcriture(lignes_recues=len(resultats))
    lignes: list[dict] = []

    for resultat in resultats:
        if resultat.maille not in NIVEAUX_PERSISTES:
            # Hors perimetre (maille None) : le moteur n'a servi aucune maille,
            # il n'y a donc rien a ecrire. Fabriquer une ligne reviendrait a
            # inventer une prevision a une maille jamais servie.
            rapport.ignorees_hors_maille += 1
            rapport.produits_ignores.append(resultat.produit)
            continue

        niveau = resultat.maille
        instant = pd.Timestamp(resultat.instant)
        produit_id = mapping_produit_vers_id.get(resultat.produit)
        if produit_id is None:
            # Jamais deduit d'un ordre SQL ni fabrique : un produit absent du
            # referentiel est une incoherence de configuration, pas une ligne.
            raise DonneesInvalides(
                f"EcrivainPredictions : produit {resultat.produit!r} absent du "
                f"referentiel `data/referentiel/produits.csv`. L'identifiant "
                f"n'est jamais deduit d'un ordre de lignes."
            )

        # La forme de la ligne suit la maille. A la maille `jour`, les trois
        # colonnes de creneau restent NULL : `date_plage` designe la journee
        # entiere a elle seule, exactement comme au reel.
        if niveau in NIVEAUX_AVEC_CRENEAU:
            slot = _plage_horaire_id(instant, niveau)
            debut, fin = instant, instant + PAS_PAR_NIVEAU[niveau]
        else:
            if instant != instant.normalize():
                raise DonneesInvalides(
                    f"EcrivainPredictions : instant {instant} porte une heure "
                    f"non nulle a la maille {niveau!r}. Une prevision "
                    f"journaliere se date a minuit ; l'accepter ecrirait une "
                    f"date_plage decalee par la troncature."
                )
            slot, debut, fin = None, None, None

        lignes.append(
            {
                "date_plage": instant.normalize(),
                "plage_horaire_id": slot,
                "heure_debut": debut,
                "heure_fin": fin,
                "niveau_agregation": niveau,
                "produit_id": int(produit_id),
                # Recopie stricte. Aucune transformation, aucun arrondi.
                "prediction": resultat.prediction,
                "statut": resultat.statut,
                "message": resultat.message,
            }
        )

    if not lignes:
        return pd.DataFrame(columns=list(COLONNES_PREDICTIONS)), rapport

    # Les colonnes de :data:`COLONNES_OBJET` sont construites en dtype `object`,
    # et non laissees a l'inference de pandas. Sans cela, un lot
    # melangeant des `ok` et des refus ferait promouvoir `prediction` en
    # float64, et le `None` d'un refus deviendrait `NaN` — donc une VALEUR
    # ecrite sur une ligne de refus, ce que le contrat interdit. Un
    # `astype(object)` APRES coup ne repare rien : le `None` est deja perdu.
    # L'absence doit traverser le DataFrame sans se transformer en autre chose.
    # Le meme piege vaut pour les trois colonnes de forme : un lot melangeant du
    # 15min et du `jour` promouvrait `plage_horaire_id` en float64 et le `None`
    # du jour deviendrait `NaN`, donc `int(NaN)` a la liaison des parametres.
    table = pd.DataFrame(
        {
            colonne: pd.Series(
                [ligne[colonne] for ligne in lignes],
                dtype=object if colonne in COLONNES_OBJET else None,
            )
            for colonne in COLONNES_PREDICTIONS
        },
        columns=list(COLONNES_PREDICTIONS),
    )
    # Un lot ne devrait pas contenir deux fois la meme cle ; s'il le fait, la
    # derniere occurrence gagne, ce qui est exactement ce que le MERGE ferait.
    table = table.drop_duplicates(subset=list(CLE_PREDICTION), keep="last").reset_index(
        drop=True
    )
    return table, rapport


# ---------------------------------------------------------------------------
# Ecriture
# ---------------------------------------------------------------------------


class EcrivainPredictions:
    """UPSERT idempotent dans ``dbo.monitoring_predictions``.

    Convention des horodatages, alignee sur `EcrivainMonitoring` (P8-2) :

    ``date_creation``
        posee a l'INSERT, JAMAIS reecrite. Elle date le moment ou la prevision
        a ete ENREGISTREE, pas l'instant predit.
    ``date_derniere_maj``
        posee a l'INSERT, puis reecrite a chaque UPDATE qui change EFFECTIVEMENT
        la sortie du moteur. Un rejeu a l'identique ne la touche pas.

    Parameters
    ----------
    fabrique_connexion : callable, optional
        Gestionnaire de contexte rendant une connexion DB-API. ``None`` prend
        `database.connexion.connexion` (SQL Server). C'est ce parametre, et lui
        seul, qui distingue local et production.
    """

    def __init__(self, fabrique_connexion=None) -> None:
        if fabrique_connexion is None:
            from database.connexion import connexion as fabrique_connexion
        self._connexion = fabrique_connexion

    # -- SQL -----------------------------------------------------------------

    #: Une seule passe : l'unicite est garantie par UX_predictions_maille, donc
    #: un SELECT prealable n'apporterait qu'une fenetre de concurrence.
    #: `date_creation` n'apparait QUE dans la branche INSERT.
    #: La branche UPDATE ne se declenche que si la sortie du moteur a REELLEMENT
    #: change : la nullite est comparee explicitement pour que NULL = NULL compte
    #: comme « inchange » (sinon tout refus serait reecrit a chaque rejeu).
    #: Cette comparaison passe par `CASE WHEN ... IS NULL THEN 1 ELSE 0 END` et
    #: NON par `(cible.x IS NULL) <> (source.x IS NULL)` : T-SQL n'a pas de
    #: booleen de premiere classe, `x IS NULL` y est un PREDICAT et non une
    #: expression comparable par `<>`. La forme parenthesee, legale en
    #: PostgreSQL, est refusee par SQL Server a la preparation (erreur 102,
    #: « Incorrect syntax near '<' ») — elle bloquait TOUTE ecriture (P8-5 A-1).
    #: La semantique est identique : 1 si NULL, 0 sinon, donc `<>` est vrai
    #: exactement quand l'une des deux valeurs est NULL et pas l'autre.
    #:
    #: `plage_horaire_id` est rapproche par `EXISTS (... INTERSECT ...)` et non
    #: par `=`. A la maille `jour` la colonne vaut NULL des deux cotes, et
    #: `NULL = NULL` s'evalue a UNKNOWN : le MERGE ne trouverait jamais la ligne
    #: existante, tenterait un INSERT, et se ferait refuser par
    #: `UX_predictions_maille`. Un rejeu journalier echouerait donc au lieu
    #: d'etre inchange. `INTERSECT` compare avec la semantique de l'index UNIQUE
    #: — deux NULL sont EGAUX — ce qui aligne exactement le MERGE sur la cle
    #: metier que porte la base. Les mailles cadencees sont inchangees : la
    #: colonne y est NON NULL, ou `INTERSECT` et `=` coincident.
    MERGE = f"""
    MERGE {TABLE_PREDICTIONS} WITH (HOLDLOCK) AS cible
    USING (VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?))
          AS source (date_plage, plage_horaire_id, heure_debut, heure_fin,
                     niveau_agregation, produit_id, prediction, statut, message)
    ON  cible.niveau_agregation = source.niveau_agregation
    AND cible.produit_id        = source.produit_id
    AND cible.date_plage        = source.date_plage
    AND EXISTS (SELECT cible.plage_horaire_id
                INTERSECT
                SELECT source.plage_horaire_id)
    WHEN MATCHED AND (
             CASE WHEN cible.prediction  IS NULL THEN 1 ELSE 0 END
          <> CASE WHEN source.prediction IS NULL THEN 1 ELSE 0 END
          OR cible.prediction <> source.prediction
          OR cible.statut     <> source.statut
          OR CASE WHEN cible.message  IS NULL THEN 1 ELSE 0 END
          <> CASE WHEN source.message IS NULL THEN 1 ELSE 0 END
          OR cible.message    <> source.message
         ) THEN
        UPDATE SET prediction        = source.prediction,
                   statut            = source.statut,
                   message           = source.message,
                   heure_debut       = source.heure_debut,
                   heure_fin         = source.heure_fin,
                   date_derniere_maj = SYSUTCDATETIME()
    WHEN NOT MATCHED BY TARGET THEN
        INSERT (date_plage, plage_horaire_id, heure_debut, heure_fin,
                niveau_agregation, produit_id, prediction, statut, message,
                date_creation, date_derniere_maj)
        VALUES (source.date_plage, source.plage_horaire_id, source.heure_debut,
                source.heure_fin, source.niveau_agregation, source.produit_id,
                source.prediction, source.statut, source.message,
                SYSUTCDATETIME(), SYSUTCDATETIME())
    OUTPUT $action;
    """

    def ecrire(
        self,
        resultats: list[ResultatPrevision] | tuple[ResultatPrevision, ...],
        mapping_produit_vers_id: dict[str, int] | None = None,
    ) -> RapportEcriture:
        """Persiste des `ResultatPrevision`. Renvoie le constat de l'ecriture.

        Appelable autant de fois qu'on veut sur le meme lot : la cle metier
        garantit qu'aucune duplication n'est possible.
        """
        table, rapport = resultats_en_lignes(resultats, mapping_produit_vers_id)
        if table.empty:
            return rapport

        parametres = [
            (
                pd.Timestamp(r.date_plage).to_pydatetime().date(),
                # Les trois colonnes de forme sont NULL a la maille `jour`.
                # `pd.isna` couvre a la fois le `None` d'origine et un `NaN`
                # qui viendrait d'une promotion de dtype ailleurs.
                None if pd.isna(r.plage_horaire_id) else int(r.plage_horaire_id),
                None if pd.isna(r.heure_debut) else pd.Timestamp(r.heure_debut).to_pydatetime(),
                None if pd.isna(r.heure_fin) else pd.Timestamp(r.heure_fin).to_pydatetime(),
                str(r.niveau_agregation),
                int(r.produit_id),
                # Seconde barriere : `None` ET `NaN` se traduisent tous deux en
                # NULL. Le contrat garantit deja qu'un `ok` porte une valeur
                # finie, donc aucune valeur legitime ne peut etre perdue ici ;
                # en revanche un `NaN` introduit par une promotion de dtype
                # deviendrait, sans ce test, une valeur ecrite sur un refus.
                None if r.prediction is None or pd.isna(r.prediction) else float(r.prediction),
                str(r.statut),
                None if r.message is None or pd.isna(r.message) else str(r.message),
            )
            for r in table.itertuples(index=False)
        ]

        with self._connexion() as conn:
            curseur = conn.cursor()
            for ligne in parametres:
                curseur.execute(self.MERGE, ligne)
                action = curseur.fetchone()
                if action is None:
                    rapport.inchangees += 1
                elif str(action[0]).upper() == "INSERT":
                    rapport.inserees += 1
                else:
                    rapport.mises_a_jour += 1
                curseur.nextset()
            conn.commit()

        logger.info(
            "monitoring_predictions : %d insertion(s), %d mise(s) a jour, "
            "%d inchangee(s), %d resultat(s) hors maille cadencee",
            rapport.inserees,
            rapport.mises_a_jour,
            rapport.inchangees,
            rapport.ignorees_hors_maille,
        )
        return rapport

    # -- lecture, pour le dashboard et les tests -----------------------------

    def lire(
        self,
        niveau: str | None = None,
        debut: pd.Timestamp | str | None = None,
        fin: pd.Timestamp | str | None = None,
    ) -> pd.DataFrame:
        """Relit les previsions, meme semantique que `lire_monitoring` :
        bornes INCLUSES sur ``date_plage``, tri par cle metier."""
        colonnes = ("prediction_id",) + COLONNES_PREDICTIONS + (
            "date_creation",
            "date_derniere_maj",
        )
        sql = f"SELECT {', '.join(colonnes)} FROM {TABLE_PREDICTIONS}"
        clauses: list[str] = []
        parametres: list = []
        if niveau is not None:
            clauses.append("niveau_agregation = ?")
            parametres.append(str(niveau))
        if debut is not None:
            clauses.append("date_plage >= ?")
            parametres.append(pd.Timestamp(debut).normalize().to_pydatetime().date())
        if fin is not None:
            clauses.append("date_plage <= ?")
            parametres.append(pd.Timestamp(fin).normalize().to_pydatetime().date())
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += (
            " ORDER BY niveau_agregation, produit_id, date_plage, plage_horaire_id"
        )

        with self._connexion() as conn:
            curseur = conn.cursor()
            curseur.execute(sql, parametres)
            lignes = curseur.fetchall()

        brutes = [tuple(l) for l in lignes]
        if not brutes:
            return pd.DataFrame(columns=list(colonnes))

        # Construction COLONNE PAR COLONNE depuis les lignes brutes. Passer par
        # `pd.DataFrame(liste_de_tuples)` promeut une colonne mixte en float64
        # AVANT toute reparation possible, et le NULL de la base y devient
        # `NaN` : le dashboard ne pourrait plus distinguer « prevision nulle »
        # (0.0) de « pas de prevision » (NULL). Le meme piege qu'a l'ecriture,
        # dans l'autre sens.
        table = pd.DataFrame(
            {
                nom: pd.Series(
                    [ligne[rang] for ligne in brutes],
                    dtype=object if nom in COLONNES_OBJET else None,
                )
                for rang, nom in enumerate(colonnes)
            },
            columns=list(colonnes),
        )
        table["date_plage"] = pd.to_datetime(table["date_plage"])
        for colonne in ("heure_debut", "heure_fin", "date_creation", "date_derniere_maj"):
            # NaT a la maille `jour` : les bornes y sont NULL en base, et
            # `to_datetime` conserve cette absence sans la transformer.
            table[colonne] = pd.to_datetime(table[colonne])
        # `Int64` (nullable) et non `int` : les lignes `jour` portent NULL, et
        # `astype(int)` leverait. Le type reste entier pour les mailles
        # cadencees — pas de promotion en float qui rendrait 96 illisible.
        table["plage_horaire_id"] = table["plage_horaire_id"].astype("Int64")
        table["produit_id"] = table["produit_id"].astype(int)
        return table


def persister_rapport(
    rapport_ordonnancement,
    ecrivain: EcrivainPredictions,
    mapping_produit_vers_id: dict[str, int] | None = None,
) -> RapportEcriture:
    """Ecrit tous les resultats d'un `RapportOrdonnancement` de P8-3.

    Trait d'union entre les deux etapes, garde ici plutot que dans
    l'ordonnanceur : celui-ci ne persiste rien, c'est sa definition. L'ordre des
    operations est celui exige par P8-4 section 7 — le moteur a deja fini quand
    cette fonction est appelee, puisqu'elle recoit son rapport.
    """
    return ecrivain.ecrire(rapport_ordonnancement.resultats, mapping_produit_vers_id)
