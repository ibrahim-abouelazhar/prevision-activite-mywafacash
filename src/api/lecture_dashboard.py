"""Requetes de LECTURE des trois tables de restitution (etape P9-2).

Ce module est la seule porte SQL de l'API. Il est strictement READ-ONLY : il
n'emet que des `SELECT`, jamais d'`INSERT`, `UPDATE`, `DELETE` ni `MERGE`. La
garantie n'est pas seulement documentaire — chaque requete est construite ici,
et le test `test_api_p9_2.py` verifie qu'aucun verbe d'ecriture n'apparait dans
le SQL emis ni dans le source de ce module.

Trois lectures, une par table, et surtout PAS une jointure unique :

    reel     dbo.monitoring_activite_produits   cle (niveau, produit, date, slot)
    prevision dbo.monitoring_predictions        MEME cle, calque exact
    profil   dbo.monitoring_profils_produits    cle SANS date : jour_semaine + type_jour

Le contrat de donnees (`docs/dashboard_data_contract.md` §7) impose de partir du
REEL et d'aller vers les deux autres en LEFT JOIN. C'est fait ici en trois
requetes bornees plutot qu'en une seule jointure a trois tables, pour une raison
de correction et non de gout : la cle du profil n'est pas celle de la prevision,
et melanger les deux dans un seul `LEFT JOIN` a trois branches multiplie les
lignes des que le profil porte plusieurs `type_jour`. Trois lectures indexees,
assemblees par cle exacte en Python, ne peuvent pas dupliquer une ligne.

Chaque requete est BORNEE cote SQL sur (niveau_agregation, produit_id, date) :
aucune table n'est rapatriee en entier pour etre filtree ensuite en Python
(§17 de la demande).
"""

from __future__ import annotations

import datetime as dt
import logging

logger = logging.getLogger(__name__)

TABLE_REEL = "dbo.monitoring_activite_produits"
TABLE_ETAT_BATCH = "dbo.batch_agregation_etat"
TABLE_PREVISIONS = "dbo.monitoring_predictions"
TABLE_PROFILS = "dbo.monitoring_profils_produits"

#: Verbes interdits dans cette couche. Sert au controle automatique du test 20.
VERBES_ECRITURE = ("INSERT", "UPDATE", "DELETE", "MERGE", "TRUNCATE", "DROP", "ALTER")

SQL_REEL = f"""
SELECT  niveau_agregation,
        produit_id,
        date_plage,
        plage_horaire_id,
        heure_debut,
        heure_fin,
        nb_transactions,
        date_derniere_maj
FROM    {TABLE_REEL}
WHERE   niveau_agregation = ?
  AND   produit_id        = ?
  AND   date_plage        = ?
ORDER BY plage_horaire_id
"""

SQL_PREVISIONS = f"""
SELECT  niveau_agregation,
        produit_id,
        date_plage,
        plage_horaire_id,
        heure_debut,
        heure_fin,
        prediction,
        statut,
        message,
        date_derniere_maj
FROM    {TABLE_PREVISIONS}
WHERE   niveau_agregation = ?
  AND   produit_id        = ?
  AND   date_plage        = ?
ORDER BY plage_horaire_id
"""

# Le profil n'a PAS de `date_plage` : il resume un jour de SEMAINE. `type_jour`
# est passe en parametre et n'est jamais fige a 'NORMAL' (piege documente en
# §7 du contrat : un jour ferie perdrait silencieusement son profil).
SQL_PROFILS = f"""
SELECT  niveau_agregation,
        produit_id,
        plage_horaire_id,
        jour_semaine,
        type_jour,
        nb_transactions_moyen,
        nb_transactions_median,
        ecart_type,
        nb_transactions_min,
        nb_transactions_max,
        nb_jours_analyse,
        date_derniere_maj
FROM    {TABLE_PROFILS}
WHERE   niveau_agregation = ?
  AND   produit_id        = ?
  AND   jour_semaine      = ?
  AND   type_jour         = ?
ORDER BY plage_horaire_id
"""


# Borne temporelle REELLEMENT traitee par le batch (etape P9-3b). Cette table
# est la seule source du projet qui distingue « aucune transaction » de « pas
# encore traite » : le batch avance `watermark_date_op` meme quand le lot est
# vide (`batch_agregation.Batch.executer`, branche `transactions.empty`).
# Deduire la borne des lignes ecrites — ce que fait `source_activite.watermark`
# — confond precisement ces deux cas. Lecture seule, une agregation, zero ligne
# de detail rapatriee.
SQL_WATERMARK_BATCH = f"""
SELECT  flux,
        watermark_date_op,
        maj_le
FROM    {TABLE_ETAT_BATCH}
WHERE   flux = ?
"""


def lire_watermark_batch(flux: str, fabrique_connexion=None) -> dict | None:
    """Etat du batch pour un flux, ou `None` si le flux est inconnu.

    Rend le dictionnaire brut ; l'interpretation (par maille, comparaison a une
    periode) appartient au service. Un flux present avec
    `watermark_date_op = NULL` signifie « flux declare, rien traite » et se
    distingue d'un flux absent : les deux sont rendus tels quels, sans defaut
    fabrique.
    """
    lignes = _executer(SQL_WATERMARK_BATCH, (str(flux),), fabrique_connexion)
    return lignes[0] if lignes else None


def _lignes(curseur) -> list[dict]:
    """Curseur pyodbc vers une liste de dictionnaires, sans pandas.

    L'API sert du JSON : passer par un DataFrame ferait transiter les valeurs
    par des dtypes numpy, dont `NaN`, qui confondrait precisement l'absence
    (`null`) et une valeur. On reste sur les objets Python rendus par pyodbc.
    """
    colonnes = [c[0] for c in curseur.description]
    return [dict(zip(colonnes, tuple(ligne))) for ligne in curseur.fetchall()]


def lire_reel(niveau: str, produit_id: int, date: dt.date, fabrique_connexion=None) -> list[dict]:
    """Le REEL d'un produit pour une journee. Source unique du reel."""
    return _executer(SQL_REEL, (niveau, int(produit_id), date), fabrique_connexion)


def lire_previsions(
    niveau: str, produit_id: int, date: dt.date, fabrique_connexion=None
) -> list[dict]:
    """La PREVISION, meme cle que le reel."""
    return _executer(SQL_PREVISIONS, (niveau, int(produit_id), date), fabrique_connexion)


def lire_profils(
    niveau: str, produit_id: int, jour_semaine: int, type_jour: str, fabrique_connexion=None
) -> list[dict]:
    """Le PROFIL historique, joint SANS date_plage."""
    return _executer(
        SQL_PROFILS, (niveau, int(produit_id), int(jour_semaine), type_jour), fabrique_connexion
    )


def _executer(sql: str, params: tuple, fabrique_connexion=None) -> list[dict]:
    if fabrique_connexion is None:
        from database.connexion import connexion as fabrique_connexion

    with fabrique_connexion() as conn:
        curseur = conn.cursor()
        curseur.execute(sql, params)
        return _lignes(curseur)
