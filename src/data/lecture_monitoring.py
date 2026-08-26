"""Lecture de ``monitoring_activite_produits`` (etape P8-2).

Service de lecture partage par deux consommateurs qui n'ont pas les memes
besoins :

- le MOTEUR, via :mod:`src.data.adaptateur_sql`, qui veut une maille et une
  fenetre precises et refuse tout ce qui s'ecarte du contrat ;
- le futur DASHBOARD, qui veut lire l'activite OBSERVEE, toutes mailles
  confondues, y compris celle des produits hors perimetre.

Ce module ne fait que LIRE et nommer. Il ne calcule aucune feature, ne produit
aucune prevision, et ne decide pas du perimetre : le statut de chaque produit
vient du registre de routage, joint ici a titre d'information.

Le dashboard lui-meme n'est PAS construit a cette etape. Seule la fonction
d'acces l'est, pour que la couche de donnees soit validee avant qu'une
interface ne s'appuie dessus.
"""

from __future__ import annotations

import logging

import pandas as pd

from src.data.batch_agregation import TABLE_CIBLE
from src.data.referentiel_produits import charger_referentiel_produits

logger = logging.getLogger(__name__)

COLONNES_LECTURE = (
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


def lire_monitoring(
    niveau: str | None = None,
    debut: pd.Timestamp | str | None = None,
    fin: pd.Timestamp | str | None = None,
    produit_ids: list[int] | None = None,
    fabrique_connexion=None,
) -> pd.DataFrame:
    """Extraction brute de la table, au format attendu par l'adaptateur.

    Parameters
    ----------
    niveau : {"15min", "heure", "jour"}, optional
        Maille a lire. ``None`` les lit toutes — utile au dashboard, qui veut
        une vue globale, jamais au moteur, qui sert une maille a la fois.
    debut, fin : optional
        Bornes sur ``date_plage``, INCLUSES toutes les deux.
    produit_ids : list[int], optional
        Restriction aux identifiants projet donnes.

    Returns
    -------
    pandas.DataFrame
        Colonnes de :data:`COLONNES_LECTURE`, directement consommables par
        :func:`src.data.adaptateur_sql.adapter_source_sql`.
    """
    if fabrique_connexion is None:
        from database.connexion import connexion as fabrique_connexion

    conditions: list[str] = []
    params: list = []
    if niveau is not None:
        conditions.append("niveau_agregation = ?")
        params.append(niveau)
    if debut is not None:
        conditions.append("date_plage >= ?")
        params.append(pd.Timestamp(debut).to_pydatetime().date())
    if fin is not None:
        conditions.append("date_plage <= ?")
        params.append(pd.Timestamp(fin).to_pydatetime().date())
    if produit_ids:
        marques = ", ".join("?" for _ in produit_ids)
        conditions.append(f"produit_id IN ({marques})")
        params.extend(int(p) for p in produit_ids)

    sql = f"SELECT {', '.join(COLONNES_LECTURE)} FROM {TABLE_CIBLE}"
    if conditions:
        sql += " WHERE " + " AND ".join(conditions)
    sql += " ORDER BY niveau_agregation, produit_id, date_plage, plage_horaire_id"

    with fabrique_connexion() as conn:
        curseur = conn.cursor()
        curseur.execute(sql, tuple(params))
        lignes = curseur.fetchall()

    if not lignes:
        return pd.DataFrame(
            {c: pd.Series(dtype="object") for c in COLONNES_LECTURE}
        )

    table = pd.DataFrame.from_records(
        [tuple(ligne) for ligne in lignes], columns=list(COLONNES_LECTURE)
    )
    for colonne in ("date_plage", "heure_debut", "heure_fin", "date_creation",
                    "date_derniere_maj"):
        table[colonne] = pd.to_datetime(table[colonne])
    table["plage_horaire_id"] = table["plage_horaire_id"].astype("Int64")
    table["produit_id"] = table["produit_id"].astype("int64")
    table["nb_transactions"] = table["nb_transactions"].astype("int64")
    return table


def dernier_jour_ecrit(
    niveau: str | None = None,
    fabrique_connexion=None,
) -> pd.Timestamp | None:
    """Jour le plus recent present dans la table, pour une maille donnee.

    Sert a ANCRER une lecture bornee sur la donnee plutot que sur l'horloge.
    Un consommateur qui veut « les N derniers jours ecrits » ne peut pas les
    deduire de `datetime.now()` : une base rejouee, une fixture historique ou
    un batch en retard placeraient la fenetre a cote de la donnee. Cette
    fonction rend l'ancre reelle en une seule agregation, sans rapatrier une
    seule ligne de detail.

    Returns
    -------
    pandas.Timestamp | None
        ``None`` si la table est vide pour cette maille.
    """
    if fabrique_connexion is None:
        from database.connexion import connexion as fabrique_connexion

    sql = f"SELECT MAX(date_plage) FROM {TABLE_CIBLE}"
    params: tuple = ()
    if niveau is not None:
        sql += " WHERE niveau_agregation = ?"
        params = (niveau,)

    with fabrique_connexion() as conn:
        curseur = conn.cursor()
        curseur.execute(sql, params)
        ligne = curseur.fetchone()

    if not ligne or ligne[0] is None:
        return None
    return pd.Timestamp(ligne[0])


def activite_observee(
    debut: pd.Timestamp | str | None = None,
    fin: pd.Timestamp | str | None = None,
    fabrique_connexion=None,
) -> pd.DataFrame:
    """Vue enrichie pour le futur dashboard : activite observee, produit nomme.

    Ajoute a l'extraction brute le LIBELLE du produit (via le referentiel
    projet) et son STATUT de routage. Le statut est une information affichable,
    pas un filtre : un produit ``hors_perimetre`` a une activite reelle a
    montrer, il n'a simplement pas de prevision.

    Returns
    -------
    pandas.DataFrame
        Colonnes ``produit_id | produit | statut | niveau_agregation |
        date_plage | plage_horaire_id | debut_periode | nb_transactions``.
        ``debut_periode`` est l'instant de debut de la periode, quelle que soit
        la maille : ``heure_debut`` pour 15min/heure, ``date_plage`` pour jour.
    """
    from src.models.routage import charger_registre

    table = lire_monitoring(
        debut=debut, fin=fin, fabrique_connexion=fabrique_connexion
    )
    if table.empty:
        return table.assign(produit=pd.Series(dtype="object"),
                            statut=pd.Series(dtype="object"),
                            debut_periode=pd.Series(dtype="datetime64[ns]"))

    referentiel = charger_referentiel_produits()
    noms = dict(
        zip(referentiel["produit_id"].astype(int), referentiel["produit"].astype(str))
    )
    entrees = charger_registre()

    table["produit"] = table["produit_id"].map(noms)
    table["statut"] = table["produit"].map(lambda p: entrees[p].statut)
    # A la maille jour, la periode commence au jour lui-meme.
    table["debut_periode"] = table["heure_debut"].fillna(table["date_plage"])

    colonnes = [
        "produit_id",
        "produit",
        "statut",
        "niveau_agregation",
        "date_plage",
        "plage_horaire_id",
        "debut_periode",
        "nb_transactions",
    ]
    return table[colonnes].sort_values(
        ["niveau_agregation", "produit_id", "debut_periode"]
    ).reset_index(drop=True)
