r"""Cree `dbo.monitoring_profils_produits` dans SQL Server (etape P8-6).

    python -m scripts.creer_table_profils

Le script est REJOUABLE : la DDL est gardee par `IF OBJECT_ID(...) IS NULL`,
donc un second passage ne fait rien et n'efface aucune donnee. Il ne touche
AUCUNE autre table : ni `raw_transactions`, ni `monitoring_activite_produits`,
ni `monitoring_predictions`.

Le seul point de variation entre le local et la production est la connexion,
resolue par `database.connexion` a partir des variables d'environnement.
"""

from __future__ import annotations

import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))

from database.connexion import connexion, parametres  # noqa: E402

CHEMIN_DDL = RACINE / "database" / "sql" / "06_create_monitoring_profils_produits.sql"

TABLE = "dbo.monitoring_profils_produits"


def lots(sql: str) -> list[str]:
    """Decoupe le script sur les separateurs `GO`.

    `GO` n'est pas du T-SQL : c'est un separateur de LOT reconnu par les
    outils clients (sqlcmd, SSMS) et jamais par le pilote ODBC. L'envoyer tel
    quel provoquerait une erreur de syntaxe, d'ou ce decoupage.
    """
    morceaux: list[str] = []
    courant: list[str] = []
    for ligne in sql.splitlines():
        if ligne.strip().upper() == "GO":
            morceaux.append("\n".join(courant))
            courant = []
        else:
            courant.append(ligne)
    morceaux.append("\n".join(courant))
    return [m for m in morceaux if m.strip()]


def main() -> int:
    config = parametres()
    print(f"Serveur : {config['serveur']}    Base : {config['base']}")

    sql = CHEMIN_DDL.read_text(encoding="utf-8")
    with connexion(autocommit=True) as conn:
        curseur = conn.cursor()

        curseur.execute(
            "SELECT COUNT(*) FROM sys.tables WHERE object_id = OBJECT_ID(?)", TABLE
        )
        existait = curseur.fetchone()[0] == 1

        for lot in lots(sql):
            curseur.execute(lot)

        curseur.execute(
            """
            SELECT c.name, t.name, c.is_nullable
            FROM sys.columns c
            JOIN sys.types t ON t.user_type_id = c.user_type_id
            WHERE c.object_id = OBJECT_ID(?)
            ORDER BY c.column_id
            """,
            TABLE,
        )
        colonnes = curseur.fetchall()

        curseur.execute(
            "SELECT name FROM sys.check_constraints WHERE parent_object_id = OBJECT_ID(?) "
            "ORDER BY name",
            TABLE,
        )
        contraintes = [r[0] for r in curseur.fetchall()]

        curseur.execute(
            "SELECT name, is_unique FROM sys.indexes "
            "WHERE object_id = OBJECT_ID(?) AND name IS NOT NULL ORDER BY name",
            TABLE,
        )
        index = curseur.fetchall()

        curseur.execute(f"SELECT COUNT(*) FROM {TABLE}")
        lignes = curseur.fetchone()[0]

    print(
        f"\n{TABLE} : "
        + ("deja presente, DDL sans effet" if existait else "CREEE")
        + f"  ({lignes} ligne(s))"
    )
    print(f"\n{len(colonnes)} colonnes :")
    for nom, type_sql, nullable in colonnes:
        print(f"  {nom:<24} {type_sql:<12} {'NULL' if nullable else 'NOT NULL'}")
    print(f"\n{len(contraintes)} contraintes CHECK :")
    for nom in contraintes:
        print(f"  {nom}")
    print(f"\n{len(index)} index :")
    for nom, unique in index:
        print(f"  {nom}{'  (UNIQUE)' if unique else ''}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
