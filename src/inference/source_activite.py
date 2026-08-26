"""Acces a l'activite observee, sous une interface unique (etape P8-3).

Pourquoi ce module existe
-------------------------
L'ordonnanceur de P8-3 doit repondre a une question de DONNEES — « jusqu'ou la
table de monitoring est-elle remplie ? » — avant de pouvoir repondre a sa
question de METIER — « une nouvelle maille est-elle predictible ? ». S'il
appelait directement `lire_monitoring`, il serait soude a SQL Server et la
simulation locale exigerait une base.

Ce module interpose donc un protocole minimal :

    SourceActivite.lire(niveau, debut, fin) -> DataFrame au format SQL source

et deux implementations qui le respectent au bit pres :

    SourceMonitoringSql   enveloppe `lecture_monitoring.lire_monitoring` ;
    SourceMemoire         sert un DataFrame deja en memoire (simulateur P8-2,
                          fixtures, tests).

Le passage « simulation locale -> vraie base » se fait alors en changeant
l'objet injecte, sans toucher a une ligne de l'ordonnanceur. C'est la propriete
que teste la parite des sources.

Ce que ce module ne fait PAS
----------------------------
- il ne TRADUIT rien : la sortie reste au format de la table SQL
  (`produit_id`, `date_plage`, `plage_horaire_id`, ...). La traduction vers le
  contrat ML appartient a `src.data.adaptateur_sql`, et a lui seul ;
- il ne calcule AUCUNE feature, aucun lag, aucun rolling ;
- il n'invente aucune ligne : un creneau absent reste absent ;
- il ne decide d'aucun perimetre : le statut vient du registre de routage.

Le calcul du watermark est en revanche ici, parce qu'il ne depend que de la
donnee lue et doit donner le meme resultat quelle que soit l'implementation.
"""

from __future__ import annotations

import logging
from typing import Protocol, runtime_checkable

import pandas as pd

from src.data.adaptateur_sql import COLONNES_SOURCE, PAS_PAR_NIVEAU
from src.data.lecture_monitoring import dernier_jour_ecrit, lire_monitoring

logger = logging.getLogger(__name__)

#: Niveaux dont un watermark intra-journalier a un sens. La maille `jour` est
#: lisible par les sources (le dashboard en a besoin, et les regles gelees de
#: Classe 2 s'en nourrissent) mais elle n'est pas cadencee par l'ordonnanceur
#: de P8-3 : ces trois produits ont leur propre chemin d'entree.
NIVEAUX_CADENCES = frozenset({"15min", "heure"})


@runtime_checkable
class SourceActivite(Protocol):
    """Contrat de lecture de l'activite observee.

    Volontairement reduit a une seule methode. Tout ce que l'ordonnanceur sait
    faire doit pouvoir se deduire de cette lecture ; lui donner un acces plus
    riche (une connexion, un curseur) rouvrirait la porte a du calcul dans SQL.
    """

    def lire(
        self,
        niveau: str | None = None,
        debut: pd.Timestamp | str | None = None,
        fin: pd.Timestamp | str | None = None,
    ) -> pd.DataFrame:
        """Extrait la table de monitoring, au format :data:`COLONNES_SOURCE`.

        Parameters
        ----------
        niveau : {"15min", "heure", "jour"}, optional
            Maille demandee. ``None`` les lit toutes.
        debut, fin : optional
            Bornes sur ``date_plage``, INCLUSES toutes les deux — meme
            convention que `lire_monitoring`, dont ce protocole est le calque.
        """
        ...

    def ancre(self, niveau: str | None = None) -> pd.Timestamp | None:
        """Jour le plus recent ecrit a cette maille, ou ``None`` si vide.

        Necessaire pour qu'un consommateur puisse demander « les N derniers
        jours ECRITS » sans lire toute la table et sans consulter l'horloge.
        Fonder cette ancre sur `datetime.now()` serait un contresens : ce
        module tout entier existe pour que les decisions suivent la DONNEE, et
        une base rejouee ou une fixture historique placeraient alors la fenetre
        a cote de la donnee.
        """
        ...


class SourceMonitoringSql:
    """Lecture de ``monitoring_activite_produits`` en base.

    Enveloppe pure : toute la connaissance du schema, du SQL et des types reste
    dans `lecture_monitoring`. Cette classe n'ajoute que la conformite au
    protocole et l'injection de la fabrique de connexion, pour que les tests
    puissent la faire tourner sur une base double sans instance reelle.
    """

    def __init__(self, fabrique_connexion=None) -> None:
        self._fabrique = fabrique_connexion

    def lire(
        self,
        niveau: str | None = None,
        debut: pd.Timestamp | str | None = None,
        fin: pd.Timestamp | str | None = None,
    ) -> pd.DataFrame:
        return lire_monitoring(
            niveau=niveau,
            debut=debut,
            fin=fin,
            fabrique_connexion=self._fabrique,
        )

    def ancre(self, niveau: str | None = None) -> pd.Timestamp | None:
        """Delegue a un `MAX(date_plage)` : une agregation, aucune ligne lue."""
        return dernier_jour_ecrit(
            niveau=niveau, fabrique_connexion=self._fabrique
        )


class SourceMemoire:
    """Sert une table deja en memoire — simulateur P8-2, fixture, test.

    La table fournie est CONSERVEE PAR REFERENCE et relue a chaque appel, pas
    copiee au constructeur : c'est ce qui permet a un test de faire avancer le
    batch entre deux appels de l'ordonnanceur et de constater qu'un nouveau
    creneau devient predictible. Chaque `lire` rend en revanche une copie, pour
    qu'aucun consommateur ne puisse modifier la source en aval.

    Le filtrage reproduit EXACTEMENT la semantique SQL de `lire_monitoring` :
    bornes incluses sur ``date_plage``, tri identique. Sans cette identite, le
    test de parite des sources ne prouverait rien.
    """

    def __init__(self, table: pd.DataFrame) -> None:
        manquantes = [c for c in COLONNES_SOURCE if c not in table.columns]
        if manquantes:
            raise ValueError(
                f"SourceMemoire : colonne(s) absente(s) {manquantes}. La table "
                f"doit etre au format de `monitoring_activite_produits`."
            )
        self.table = table

    def lire(
        self,
        niveau: str | None = None,
        debut: pd.Timestamp | str | None = None,
        fin: pd.Timestamp | str | None = None,
    ) -> pd.DataFrame:
        vue = self.table
        if niveau is not None:
            vue = vue[vue["niveau_agregation"].astype(str) == str(niveau)]
        if debut is not None:
            vue = vue[vue["date_plage"] >= pd.Timestamp(debut).normalize()]
        if fin is not None:
            vue = vue[vue["date_plage"] <= pd.Timestamp(fin).normalize()]
        return (
            vue.sort_values(
                ["niveau_agregation", "produit_id", "date_plage", "plage_horaire_id"]
            )
            .reset_index(drop=True)
            .copy()
        )

    def ancre(self, niveau: str | None = None) -> pd.Timestamp | None:
        """Meme reponse que le `MAX(date_plage)` SQL, sur la table en memoire."""
        vue = self.table
        if niveau is not None:
            vue = vue[vue["niveau_agregation"].astype(str) == str(niveau)]
        if vue.empty:
            return None
        return pd.Timestamp(vue["date_plage"].max())


def watermark(source_lue: pd.DataFrame, niveau: str) -> pd.Timestamp | None:
    """Fin du dernier creneau COMPLET et ecrit, pour une maille donnee.

    Convention, fixee ici une fois pour toutes :

        creneau observe [07:45, 08:00[  ->  watermark = 08:00

    Le watermark est donc l'instant a partir duquel plus rien n'est observe.
    C'est exactement l'instant que le moteur peut prevoir : `preparer_historique`
    exige `dernier_creneau_observe == instant_prevu - pas` (tolerance zero), et
    l'anti-fuite refuse toute observation a `>= instant_prevu`. Les deux
    garde-fous se referment sur la meme valeur, et cette fonction la nomme.

    On ne se fie PAS a l'heure systeme : ce qui declenche une prevision est
    l'etat de la DONNEE, pas la position de l'horloge. Un batch qui a du retard
    ne doit pas faire predire un creneau dont les transactions ne sont pas
    encore agregees.

    Returns
    -------
    pandas.Timestamp | None
        ``None`` si aucune ligne n'est observee a cette maille : il n'y a alors
        rien a declencher, et surtout aucune valeur par defaut a fabriquer.
    """
    if niveau not in PAS_PAR_NIVEAU:
        raise ValueError(
            f"watermark : niveau {niveau!r} non cadence. "
            f"Niveaux cadences : {sorted(NIVEAUX_CADENCES)}."
        )
    lignes = source_lue[source_lue["niveau_agregation"].astype(str) == str(niveau)]
    if lignes.empty:
        return None

    debuts = pd.to_datetime(lignes["heure_debut"])
    if debuts.isna().any():
        # Une maille cadencee sans borne horaire est une source malformee.
        # L'adaptateur la refusera ; on ne devine surtout pas a sa place.
        raise ValueError(
            f"watermark (niveau {niveau!r}) : heure_debut manquante sur "
            f"{int(debuts.isna().sum())} ligne(s)."
        )
    return pd.Timestamp(debuts.max()) + PAS_PAR_NIVEAU[niveau]
