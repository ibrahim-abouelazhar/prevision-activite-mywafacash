"""Historique journalier DENSE pour les regles gelees de Classe 2 (etape P9-4).

Pourquoi ce module existe
-------------------------
`monitoring_activite_produits` est SPARSE : le batch n'ecrit une ligne que la
ou il a compte au moins une transaction. Une journee sans aucune transaction
n'y laisse aucune trace.

Les trois regles gelees de Classe 2 consomment, elles, une SERIE JOURNALIERE.
`validate_subgroup_B.serie_journaliere` reindexe cette serie sur la grille
calendaire et laisse `NaN` sur les dates absentes — convention juste en
VALIDATION, ou toute date absente etait effectivement inconnue.

En PRODUCTION, cette convention confond deux situations distinctes :

    journee clôturee par le batch, sans transaction  -> le volume vaut 0
    journee non clôturee                             -> le volume est inconnu

`RegleClasse2.prevoir_date` compte les jours CONNUS (`notna()`), pas l'etendue
de la grille. Les zeros perdus faisaient donc echouer les trois regles en
`historique_insuffisant` alors que la donnee etait la : un produit a 39 jours
ecrits sur 63 jours clôtures n'atteignait jamais les 56 jours de `mm56`.

Ce module reconstitue la densite, EN AMONT du predicteur. Il ne touche ni aux
regles, ni au predicteur, ni a la table SQL source.

LES TROIS ETATS D'UNE JOURNEE
-----------------------------
La grille produite distingue trois cas, et jamais moins :

    ligne reelle presente                  -> valeur reelle, conservee telle quelle
    aucune ligne + journee clôturee        -> 0.0   (l'absence est une MESURE)
    aucune ligne + journee non clôturee    -> NaN   (l'absence est une IGNORANCE)

C'est exactement la doctrine deja posee en P9-3c pour la densification de
lecture de l'API : « une periode traitee et SANS ligne en base peut etre
representee par reel = 0 ; une periode non traitee ne le peut pas ».

Il n'y a donc AUCUN `fillna(0)` global dans ce module : un `fillna` ne sait pas
distinguer les deux absences, et c'est precisement la distinction a tenir.

LA BORNE GAUCHE — arbitrage valide en P9-4
------------------------------------------
La grille commence a la PREMIERE OBSERVATION REELLE du produit, jamais avant.

Avant cette date, le produit n'est pas « a zero » : il est hors de l'historique
observable. Un produit lance le 2026-03-02 n'a pas realise zero transaction en
2025 — il n'existait pas. Reculer la borne gauche fabriquerait des centaines de
faux zeros, qui gonfleraient artificiellement le nombre de jours « connus » et
feraient passer une regle pour servable alors que son historique est trop court.
C'est le contresens que cet arbitrage interdit.

LA BORNE DROITE — le watermark batch, jamais l'horloge
------------------------------------------------------
La clôture d'une journee est decidee par `batch_agregation_etat.watermark_date_op`
via :func:`src.api.service_activite.est_traitee`, REUTILISEE telle quelle. Le
critere y est deja celui de la maille jour :

    journee j clôturee  <=>  minuit(j) + 1 jour <= watermark

`datetime.now()` n'est jamais consulte. Une journee close depuis une heure
reste inconnue si le batch a une heure de retard : fabriquer un 0 dans ce cas
inventerait une mesure que personne n'a prise.

Le flux interroge est celui de :func:`src.api.service_activite.flux_batch`
(surcharge par `MYWAFACASH_BATCH_FLUX`) — le meme mecanisme qu'en P9-3b. On ne
retient PAS le watermark le plus recent parmi les flux : ce serait laisser un
flux d'essai piloter la production.

CAUSALITE
---------
Ce module ne tronque rien au jour predit : la causalite est deja garantie deux
fois en aval (`RegleClasse2.prevoir_date` tronque a `date - 1 jour`, et les
regles gelees sont en passe strict). Il garantit seulement qu'aucune valeur
POSTERIEURE au watermark n'entre dans la grille — donc qu'aucune donnee non
encore traitee ne peut influencer une prevision.
"""

from __future__ import annotations

import datetime as dt
import logging
from dataclasses import dataclass, field

import pandas as pd

from src.api.service_activite import est_traitee, watermark_batch
from src.inference.exceptions import DonneesInvalides

logger = logging.getLogger(__name__)

__all__ = [
    "AUTO",
    "COLONNES_HISTORIQUE",
    "NIVEAU_JOUR",
    "RapportDensification",
    "historique_jour_dense",
]

class _Auto:
    """Sentinelle : « lis le watermark toi-meme ».

    `None` ne peut pas jouer ce role : il est une REPONSE legitime de
    `watermark_batch` (« rien n'est affirme traite »), et un appelant doit
    pouvoir l'imposer pour verifier qu'aucun zero n'est alors fabrique. Les
    confondre ferait silencieusement retomber ce cas sur la base reelle.
    """

    def __repr__(self) -> str:  # pragma: no cover - confort de journal
        return "AUTO"


#: Valeur par defaut du parametre `watermark`.
AUTO = _Auto()

#: Maille lue en source. Ce module ne connait que celle-la : densifier une
#: maille intra-journaliere releverait de P9-3c, cote lecture API.
NIVEAU_JOUR = "jour"

#: Format attendu par `validate_subgroup_B.serie_journaliere`, et donc par
#: `Predicteur(historique=...)`. Les noms ne sont pas negociables : ce sont
#: ceux que la fonction gelee indexe.
COLONNES_HISTORIQUE = ("produit", "date", "nb_transactions")


@dataclass
class RapportDensification:
    """Ce que la densification a fait, produit par produit.

    Sert la tracabilite exigee par P9-4 : combien de jours ont ete FABRIQUES a
    zero, combien restent inconnus, et si la regle peut se prononcer. Sans ce
    compte, un historique dense est indistinguable d'un historique invente.

    Attributes
    ----------
    premiere_observation : dict[str, pandas.Timestamp]
        Borne gauche retenue par produit — sa premiere ligne reelle.
    jours_grille : dict[str, int]
        Etendue de la grille calendaire construite.
    jours_reels : dict[str, int]
        Journees portant une ligne en base.
    jours_zeros : dict[str, int]
        Journees sans ligne, clôturees, donc fixees a 0.
    jours_inconnus : dict[str, int]
        Journees sans ligne et non clôturees, laissees a NaN.
    produits_absents : list[str]
        Produits demandes n'ayant AUCUNE observation. Aucune ligne n'est
        fabriquee pour eux.
    watermark : datetime.datetime | None
        Borne de clôture effectivement appliquee.
    """

    watermark: dt.datetime | None = None
    premiere_observation: dict[str, pd.Timestamp] = field(default_factory=dict)
    jours_grille: dict[str, int] = field(default_factory=dict)
    jours_reels: dict[str, int] = field(default_factory=dict)
    jours_zeros: dict[str, int] = field(default_factory=dict)
    jours_inconnus: dict[str, int] = field(default_factory=dict)
    produits_absents: list[str] = field(default_factory=list)

    @property
    def jours_connus(self) -> dict[str, int]:
        """Jours exploitables par une regle = reels + zeros mesures."""
        return {
            produit: self.jours_reels.get(produit, 0) + self.jours_zeros.get(produit, 0)
            for produit in self.jours_grille
        }


def _dernier_jour_cloture(watermark: dt.datetime | None) -> pd.Timestamp | None:
    """Derniere journee INTEGRALEMENT couverte par le batch.

    Deleguee a :func:`est_traitee` plutot que recalculee : la convention de
    clôture doit rester definie a UN seul endroit. On part de la journee du
    watermark et on recule d'au plus un jour — `est_traitee` tranche.
    """
    if watermark is None:
        return None
    candidat = pd.Timestamp(watermark).normalize()
    for _ in range(2):
        if est_traitee(None, None, candidat.date(), NIVEAU_JOUR, watermark):
            return candidat
        candidat -= pd.Timedelta(days=1)
    return None


def historique_jour_dense(
    produit_ids,
    source,
    watermark: dt.datetime | None | _Auto = AUTO,
    referentiel: pd.DataFrame | None = None,
    flux: str | None = None,
    fabrique_connexion=None,
) -> tuple[pd.DataFrame, RapportDensification]:
    """Construit l'historique journalier dense des produits demandes.

    Responsabilite unique : rendre, au format
    :data:`COLONNES_HISTORIQUE`, la grille journaliere que les regles gelees de
    Classe 2 attendent — avec les zeros mesures restitues et les journees non
    traitees laissees inconnues.

    Parameters
    ----------
    produit_ids : Iterable[int]
        Identifiants des produits a densifier.
    source : SourceActivite
        Source de lecture (`SourceMonitoringSql` ou `SourceMemoire`). Seule la
        maille `jour` est lue.
    watermark : datetime.datetime | None, optional
        Borne de clôture. Laisse a :data:`AUTO`, elle est lue via
        :func:`src.api.service_activite.watermark_batch` sur le flux configure.
        Un `None` EXPLICITE signifie « rien n'est affirme traite » : aucun zero
        n'est alors fabrique. Les deux cas sont distincts, d'ou la sentinelle.
    referentiel : pandas.DataFrame, optional
        Table `produit_id -> produit`. Chargee par defaut.
    flux : str, optional
        Flux d'agregation interroge. Par defaut celui de `flux_batch()`.

    Returns
    -------
    (DataFrame, RapportDensification)
        Le DataFrame porte une ligne par (produit, journee) de la grille, y
        compris les journees a `NaN` : c'est `serie_journaliere` qui les
        reindexera, et laisser le trou ferait perdre la borne droite.

    Raises
    ------
    DonneesInvalides
        Referentiel incoherent, ou source rendant une maille inattendue.
    """
    from src.data.referentiel_produits import charger_referentiel_produits

    ids = [int(p) for p in produit_ids]
    if not ids:
        raise DonneesInvalides(
            "historique_jour_dense : aucun produit demande. La densification "
            "n'a pas de sens sur un perimetre vide."
        )

    if referentiel is None:
        referentiel = charger_referentiel_produits()
    libelle_de = dict(
        zip(
            referentiel["produit_id"].astype(int),
            referentiel["produit"].astype(str),
        )
    )
    inconnus = [p for p in ids if p not in libelle_de]
    if inconnus:
        raise DonneesInvalides(
            f"historique_jour_dense : produit_id {inconnus} absent(s) du "
            f"referentiel. L'identifiant n'est jamais devine."
        )

    if isinstance(watermark, _Auto):
        watermark = watermark_batch(flux=flux, fabrique_connexion=fabrique_connexion)
    borne_droite = _dernier_jour_cloture(watermark)

    rapport = RapportDensification(watermark=watermark)
    if borne_droite is None:
        # Sans borne connue, rien n'est traite : on ne fabrique aucun zero.
        # Ce n'est pas un echec — c'est le refus d'inventer une mesure.
        logger.warning(
            "historique_jour_dense : watermark absent ou trop ancien (%s). "
            "Aucune journee n'est declaree clôturee, aucun zero fabrique.",
            watermark,
        )

    lu = source.lire(niveau=NIVEAU_JOUR)
    if not lu.empty:
        niveaux = set(lu["niveau_agregation"].astype(str).unique())
        if niveaux - {NIVEAU_JOUR}:
            raise DonneesInvalides(
                f"historique_jour_dense : la source a rendu les mailles "
                f"{sorted(niveaux)} pour une lecture 'jour'."
            )

    blocs: list[pd.DataFrame] = []
    for produit_id in ids:
        produit = libelle_de[produit_id]
        blocs.append(
            _densifier_produit(lu, produit_id, produit, borne_droite, rapport)
        )

    retenus = [bloc for bloc in blocs if not bloc.empty]
    if not retenus:
        historique = pd.DataFrame(
            {
                "produit": pd.Series(dtype="object"),
                "date": pd.Series(dtype="datetime64[ns]"),
                "nb_transactions": pd.Series(dtype="float64"),
            }
        )
    else:
        historique = pd.concat(retenus, ignore_index=True)

    return historique.loc[:, list(COLONNES_HISTORIQUE)], rapport


def _densifier_produit(
    lu: pd.DataFrame,
    produit_id: int,
    produit: str,
    borne_droite: pd.Timestamp | None,
    rapport: RapportDensification,
) -> pd.DataFrame:
    """Grille dense d'un seul produit. Voir la doctrine en tete de module."""
    if lu.empty:
        bloc = lu
    else:
        bloc = lu[lu["produit_id"].astype("int64") == produit_id]

    if bloc.empty:
        # Aucune observation : le produit n'a PAS de premiere date, donc pas de
        # borne gauche. On ne fabrique rien — pas meme une grille de zeros.
        rapport.produits_absents.append(produit)
        logger.warning(
            "historique_jour_dense : produit %s (%s) sans aucune observation "
            "a la maille jour ; aucune ligne fabriquee.",
            produit_id,
            produit,
        )
        return pd.DataFrame(columns=list(COLONNES_HISTORIQUE))

    reels = (
        bloc.assign(date=pd.to_datetime(bloc["date_plage"]).dt.normalize())
        .groupby("date", as_index=True)["nb_transactions"]
        .sum()
        .astype("float64")
        .sort_index()
    )

    # --- Borne gauche : premiere observation REELLE, jamais avant -----------
    premiere = pd.Timestamp(reels.index.min())

    # --- Borne droite : derniere journee clôturee, sinon derniere observee --
    # Une observation posterieure au watermark existe (le batch ecrit au fil de
    # l'eau) : elle est CONSERVEE si presente, mais elle n'etend pas la zone ou
    # l'on fabrique des zeros. La grille s'arrete a la plus tardive des deux,
    # pour ne perdre aucune valeur reelle.
    derniere_reelle = pd.Timestamp(reels.index.max())
    fin_grille = derniere_reelle
    if borne_droite is not None and borne_droite > fin_grille:
        fin_grille = borne_droite
    if fin_grille < premiere:
        fin_grille = premiere

    grille = pd.date_range(premiere, fin_grille, freq="D")
    serie = reels.reindex(grille)

    # --- Les trois etats ----------------------------------------------------
    # Un vrai 0 ecrit en base est deja dans `reels` : il est `notna()` et n'est
    # jamais reecrit ici. Seules les journees ABSENTES sont candidates au 0,
    # et seulement si le watermark les declare traitees.
    manquantes = serie.isna()
    if borne_droite is None:
        cloturees = pd.Series(False, index=grille)
    else:
        cloturees = pd.Series(
            [jour <= borne_droite for jour in grille], index=grille
        )
    a_zero = manquantes & cloturees
    serie.loc[a_zero] = 0.0

    rapport.premiere_observation[produit] = premiere
    rapport.jours_grille[produit] = int(len(grille))
    rapport.jours_reels[produit] = int((~manquantes).sum())
    rapport.jours_zeros[produit] = int(a_zero.sum())
    rapport.jours_inconnus[produit] = int(serie.isna().sum())

    return pd.DataFrame(
        {
            "produit": produit,
            "date": grille,
            "nb_transactions": serie.to_numpy(dtype="float64"),
        }
    )
