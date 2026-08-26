r"""Connexion a la base SQL locale de developpement.

Cette couche isole le RESTE du pipeline de la source. Aujourd'hui elle pointe
vers une instance SQL Server Express locale (`MyWafacash_Dev`) alimentee depuis
`data/raw/MyWafacash.csv` ; demain, seuls les parametres de connexion changeront
pour viser la base de production, sans toucher au code appelant.

Les parametres sont surchargeables par variables d'environnement, afin que le
passage a la vraie base ne demande aucune modification de code :

    MYWAFACASH_SQL_SERVER    (defaut : localhost\SQLEXPRESS)
    MYWAFACASH_SQL_DATABASE  (defaut : MyWafacash_Dev)
    MYWAFACASH_SQL_DRIVER    (defaut : ODBC Driver 18 for SQL Server)
    MYWAFACASH_SQL_USER      (si absent : authentification Windows integree)
    MYWAFACASH_SQL_PASSWORD
"""

from __future__ import annotations

import os
from contextlib import contextmanager

SERVEUR_DEFAUT = r"localhost\SQLEXPRESS"
BASE_DEFAUT = "MyWafacash_Dev"
DRIVER_DEFAUT = "ODBC Driver 18 for SQL Server"


def parametres() -> dict[str, str | None]:
    """Parametres de connexion effectifs, environnement pris en compte."""
    return {
        "serveur": os.environ.get("MYWAFACASH_SQL_SERVER", SERVEUR_DEFAUT),
        "base": os.environ.get("MYWAFACASH_SQL_DATABASE", BASE_DEFAUT),
        "driver": os.environ.get("MYWAFACASH_SQL_DRIVER", DRIVER_DEFAUT),
        "utilisateur": os.environ.get("MYWAFACASH_SQL_USER"),
        "mot_de_passe": os.environ.get("MYWAFACASH_SQL_PASSWORD"),
    }


def chaine_connexion(base: str | None = None) -> str:
    """Chaine ODBC. `base=None` utilise la base configuree ; 'master' sert a
    creer la base elle-meme."""
    p = parametres()
    cible = base if base is not None else p["base"]
    morceaux = [
        f"DRIVER={{{p['driver']}}}",
        f"SERVER={p['serveur']}",
        f"DATABASE={cible}",
        "TrustServerCertificate=yes",
    ]
    if p["utilisateur"]:
        morceaux += [f"UID={p['utilisateur']}", f"PWD={p['mot_de_passe'] or ''}"]
    else:
        morceaux.append("Trusted_Connection=yes")
    return ";".join(morceaux) + ";"


@contextmanager
def connexion(base: str | None = None, autocommit: bool = False):
    """Connexion pyodbc refermee automatiquement."""
    import pyodbc

    conn = pyodbc.connect(chaine_connexion(base), autocommit=autocommit)
    try:
        yield conn
    finally:
        conn.close()
