"""Applique 05b_migration_predictions_jour.sql sur la base configuree.

Idempotent : rejouable sans effet. N'ecrit, ne supprime et ne modifie AUCUNE
ligne de donnees -- seulement la forme de la table.
"""

from __future__ import annotations

import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))

from database.connexion import connexion, parametres  # noqa: E402

SCRIPT = RACINE / "database" / "sql" / "05b_migration_predictions_jour.sql"
TABLE = "dbo.monitoring_predictions"


def lots(sql: str) -> list[str]:
    """Decoupe le script sur les separateurs `GO` (separateur de LOT, pas du
    T-SQL : pyodbc ne le comprend pas)."""
    morceaux, courant = [], []
    for ligne in sql.splitlines():
        if ligne.strip().upper() == "GO":
            if "".join(courant).strip():
                morceaux.append("\n".join(courant))
            courant = []
        else:
            courant.append(ligne)
    if "".join(courant).strip():
        morceaux.append("\n".join(courant))
    return morceaux


def main() -> None:
    p = parametres()
    print("=" * 62)
    print(f"  SERVEUR : {p['serveur']}")
    print(f"  BASE    : {p['base']}")
    print(f"  TABLE   : {TABLE}")
    print("=" * 62)

    with connexion(autocommit=True) as conn:
        curseur = conn.cursor()
        curseur.execute(f"SELECT COUNT(*) FROM {TABLE}")
        avant = curseur.fetchone()[0]
        print(f"lignes avant : {avant}")

        for lot in lots(SCRIPT.read_text(encoding="utf-8")):
            curseur.execute(lot)
            while curseur.nextset():
                pass
        for message in conn.cursor().messages or []:
            print(message)

        curseur.execute(f"SELECT COUNT(*) FROM {TABLE}")
        apres = curseur.fetchone()[0]
        print(f"lignes apres : {apres}")
        if avant != apres:
            raise SystemExit(f"ANOMALIE : {avant} -> {apres} lignes. Migration non neutre.")

        curseur.execute(
            "SELECT name, is_nullable FROM sys.columns "
            f"WHERE object_id = OBJECT_ID('{TABLE}') "
            "AND name IN ('plage_horaire_id', 'heure_debut', 'heure_fin')"
        )
        print("nullabilite :", dict(curseur.fetchall()))
        curseur.execute(
            "SELECT name, definition FROM sys.check_constraints "
            f"WHERE parent_object_id = OBJECT_ID('{TABLE}')"
        )
        for nom, definition in curseur.fetchall():
            print(f"  CK {nom}")
        curseur.execute(
            "SELECT name, is_unique FROM sys.indexes "
            f"WHERE object_id = OBJECT_ID('{TABLE}') AND name IS NOT NULL"
        )
        print("index :", curseur.fetchall())
    print("Migration OK.")


if __name__ == "__main__":
    main()
