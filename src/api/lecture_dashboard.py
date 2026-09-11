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

#: Etat du worker TEMPS REEL (DDL 08). Table DISTINCTE de la precedente : les
#: deux architectures coexistent, et aucune ne lit l'etat de l'autre.
TABLE_ETAT_TEMPS_REEL = "dbo.batch_temps_reel_etat"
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


# Meme question, autre architecture (etape D-3). La colonne lue est
# `derniere_borne_fin` : le `T` du dernier cycle REUSSI du worker temps reel.
#
# Elle n'est PAS un watermark de pilotage et ne doit jamais le devenir : la
# fenetre du worker est `[T - 30 min ; T]`, calculee sur l'horloge et sur elle
# seule. Ce que cette colonne dit, c'est « jusqu'ou la donnee est-elle reputee
# traitee » — une information de COUVERTURE, dont l'API a besoin pour separer
# un `0` mesure d'un `null` ignore.
#
# `statut` est SELECTionne mais n'est pas un filtre, et c'est voulu (decision
# 12) : apres un cycle en echec, `derniere_borne_fin` conserve la valeur du
# dernier succes. Cette couverture reste acquise — le worker a simplement
# cesse de progresser. Filtrer sur `statut = 'ok'` effacerait une couverture
# reelle et ferait afficher `null` sur des periodes bel et bien mesurees.
SQL_WATERMARK_TEMPS_REEL = f"""
SELECT  flux,
        derniere_borne_fin,
        derniere_execution,
        statut
FROM    {TABLE_ETAT_TEMPS_REEL}
WHERE   flux = ?
"""


def lire_watermark_temps_reel(flux: str, fabrique_connexion=None) -> dict | None:
    """Etat du worker temps reel pour un flux, ou `None` si le flux est inconnu.

    Meme contrat que :func:`lire_watermark_batch` : le dictionnaire BRUT est
    rendu, l'interpretation appartient au service. Un flux present dont
    `derniere_borne_fin` est `NULL` — aucun cycle n'a encore reussi — se
    distingue d'un flux absent : les deux sont rendus tels quels, sans defaut
    fabrique.

    Aucun alias n'est pose sur `derniere_borne_fin`. La renommer
    `watermark_date_op` rendrait la fonction interchangeable avec la
    precedente, au prix d'un contresens : un lecteur y verrait un watermark de
    pilotage la ou il n'y a qu'une couverture.
    """
    lignes = _executer(SQL_WATERMARK_TEMPS_REEL, (str(flux),), fabrique_connexion)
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


# ---------------------------------------------------------------------------
# Lecture multi-dates d'un MEME creneau (etape P9-5)
# ---------------------------------------------------------------------------
#
# La vue « prochain creneau » de P9-5 a besoin du meme creneau observe sur les
# 8 occurrences precedentes du meme jour de semaine. `lire_reel` ne peut pas
# servir : elle est bornee sur UNE date et rend les 96 slots de la journee. La
# repeter huit fois marcherait, mais poserait huit allers-retours SQL la ou un
# `IN` borne en pose un seul.
#
# Cette requete reste dans le meme moule que les autres : `SELECT` seul, bornee
# sur (niveau, produit, slot) et sur une liste EXPLICITE de dates, entierement
# parametree. Les dates sont passees en parametres positionnels — jamais
# interpolees dans la chaine — et leur nombre est celui de la liste recue, donc
# borne par l'appelant.
SQL_REEL_MULTI_DATES = f"""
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
  AND   {{filtre_slot}}
  AND   date_plage IN ({{marques}})
ORDER BY date_plage
"""


def lire_reel_multi_dates(
    niveau: str,
    produit_id: int,
    plage_horaire_id: int | None,
    dates: list,
    fabrique_connexion=None,
) -> list[dict]:
    """Le REEL d'un MEME creneau sur plusieurs dates, en une seule requete.

    `plage_horaire_id` vaut `None` a la maille `jour`, ou la colonne est `NULL`
    en base : le filtre devient alors `IS NULL`. Ecrire `= ?` avec un parametre
    `None` ne ramenerait AUCUNE ligne — en SQL, `NULL = NULL` est inconnu, pas
    vrai. C'est la seule variation de forme de la requete, et elle est choisie
    ici et non par l'appelant.

    Une liste de dates vide rend `[]` sans ouvrir de connexion : un `IN ()` est
    invalide en T-SQL, et la base double ne l'aurait pas signale (piege P8-5).
    """
    if not dates:
        return []

    filtre_slot = (
        "plage_horaire_id IS NULL"
        if plage_horaire_id is None
        else "plage_horaire_id = ?"
    )
    marques = ", ".join("?" for _ in dates)
    sql = SQL_REEL_MULTI_DATES.format(filtre_slot=filtre_slot, marques=marques)

    params: list = [niveau, int(produit_id)]
    if plage_horaire_id is not None:
        params.append(int(plage_horaire_id))
    params.extend(dates)
    return _executer(sql, tuple(params), fabrique_connexion)


# ---------------------------------------------------------------------------
# Lecture multi-dates de JOURNEES ENTIERES (etape P9-7)
# ---------------------------------------------------------------------------
#
# La courbe de reference « moyenne 8 semaines » de P9-7 n'est pas une valeur
# par date : c'est une valeur par CRENEAU DE LA JOURNEE, moyennee sur les 8
# occurrences precedentes du meme jour de semaine. Elle a donc besoin des
# journees COMPLETES de ces 8 dates, la ou `lire_reel_multi_dates` ne rend
# qu'un slot unique.
#
# Trois facons de l'obtenir, et une seule est retenue :
#
#   - 8 appels a `lire_reel` (une date chacun)  -> 8 allers-retours ;
#   - 96 appels a `lire_reel_multi_dates`       -> 96 allers-retours ;
#   - CETTE requete                             -> 1 aller-retour.
#
# C'est `lire_reel_multi_dates` sans le filtre de slot, et rien d'autre : meme
# table, memes colonnes, meme bornage sur (niveau, produit, dates explicites),
# meme parametrage integral. Le tri porte le slot en second, pour que
# l'assemblage cote service lise les journees dans l'ordre de l'axe temporel.
SQL_REEL_JOURNEE_MULTI_DATES = f"""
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
  AND   date_plage IN ({{marques}})
ORDER BY date_plage, plage_horaire_id
"""


def lire_reel_journee_multi_dates(
    niveau: str,
    produit_id: int,
    dates: list,
    fabrique_connexion=None,
) -> list[dict]:
    """Le REEL de JOURNEES ENTIERES sur plusieurs dates, en une seule requete.

    Aucun filtre de slot : tous les creneaux ecrits de chaque date sont rendus.
    La table restant SPARSE, les creneaux absents ne remontent pas — c'est le
    service qui decide de leur valeur (`0` si le batch a couvert la periode,
    `null` sinon), exactement comme pour les autres lectures. Cette fonction ne
    fabrique aucun creneau et ne comble aucun trou.

    Une liste de dates vide rend `[]` sans ouvrir de connexion : un `IN ()` est
    invalide en T-SQL, et la base double ne l'aurait pas signale (piege P8-5).
    """
    if not dates:
        return []

    marques = ", ".join("?" for _ in dates)
    sql = SQL_REEL_JOURNEE_MULTI_DATES.format(marques=marques)

    params: list = [niveau, int(produit_id)]
    params.extend(dates)
    return _executer(sql, tuple(params), fabrique_connexion)
