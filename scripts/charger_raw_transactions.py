"""Chargement idempotent de MyWafacash.csv dans dbo.raw_transactions.

    MyWafacash.csv  ->  dbo.raw_transactions

Ce script cree la base et les tables si besoin, puis charge un LOT de lignes.
Il est concu pour etre rejouable : reinjecter un lot deja charge n'ajoute
aucune ligne.

Methode (adaptee au volume : 801 Mo, 8,88 M lignes)
--------------------------------------------------
Un `cursor.executemany` ligne a ligne prendrait des heures. On utilise donc :

  1. le CSV (ou une tranche de celui-ci) est reecrit en fichier temporaire
     UTF-8 sans BOM, avec une colonne supplementaire : l'empreinte SHA-256 des
     5 champs, calculee en Python ;
  2. BULK INSERT charge ce fichier dans une table de STAGING ;
  3. un unique INSERT ... WHERE NOT EXISTS deverse le staging vers la table
     cible en ignorant les lignes deja presentes -> idempotence ;
  4. le lot est journalise dans dbo.chargement_batches.

L'empreinte est calculee en PYTHON et non en SQL : cela garantit qu'elle ne
depend ni de la collation, ni de la conversion de type SQL, mais uniquement des
octets du CSV.

AUCUNE transformation des donnees n'est appliquee : les libelles gardent leurs
espaces finaux, les montants leur signe, les horodatages leur valeur. Le
nettoyage appartient a l'agregation, en aval.

Exemples
--------
    # creation + chargement complet
    python -m scripts.charger_raw_transactions --batch-id historique

    # simulation d'une arrivee progressive
    python -m scripts.charger_raw_transactions --batch-id lot1 --lignes 1000000
    python -m scripts.charger_raw_transactions --batch-id lot2 --debut 1000000 --lignes 500000

    # rejeu (doit inserer 0 ligne)
    python -m scripts.charger_raw_transactions --batch-id lot1 --lignes 1000000
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import sys
import tempfile
import time
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))

from database.connexion import connexion, parametres  # noqa: E402

CSV_DEFAUT = RACINE / "data" / "raw" / "MyWafacash.csv"
SEPARATEUR = ";"
ENCODAGE_CSV = "utf-8-sig"

COLONNES = [
    "MN_ref_op",
    "MN_date_op",
    "MN_id_carte",
    "Libelle_service_B3G",
    "MN_montant_source_M",
]

#: Separateur de champs du fichier intermediaire. U+001F (unit separator) est un
#: caractere de controle qui ne peut pas apparaitre dans les donnees ; il evite
#: tout conflit avec le ';' ou un eventuel guillemet present dans un libelle.
SEP_STAGING = "\x1f"
#: Terminateur de ligne : U+001E suivi du saut de ligne, pour la meme raison.
FIN_LIGNE_STAGING = "\x1e\n"

TABLE_CIBLE = "dbo.raw_transactions"
TABLE_STAGING = "dbo.raw_transactions_staging"


def empreinte(champs: list[str]) -> str:
    """SHA-256 des 5 champs CSV bruts, en hexadecimal.

    Porte l'idempotence. Calculee sur les valeurs TEXTE d'origine, donc
    insensible aux choix de typage SQL et a la collation.
    """
    brut = SEP_STAGING.join(champs).encode("utf-8")
    return hashlib.sha256(brut).hexdigest()


def preparer_fichier_staging(
    chemin_csv: Path, debut: int, lignes: int | None
) -> tuple[Path, int, str | None, str | None]:
    """Reecrit une tranche du CSV en fichier temporaire, empreinte comprise.

    Renvoie (chemin, nb_lignes, date_min, date_max). Les dates sont comparees
    en TEXTE : le format 'YYYY-MM-DD HH:MM:SS' est lexicographiquement ordonne.
    """
    fd, tmp = tempfile.mkstemp(suffix=".staging.txt", prefix="raw_tx_")
    os.close(fd)
    chemin_tmp = Path(tmp)

    n = 0
    dmin: str | None = None
    dmax: str | None = None

    with open(chemin_csv, "r", encoding=ENCODAGE_CSV, newline="") as src, open(
        chemin_tmp, "w", encoding="utf-8", newline=""
    ) as dst:
        lecteur = csv.reader(src, delimiter=SEPARATEUR)
        entete = next(lecteur)
        if entete != COLONNES:
            raise SystemExit(
                f"En-tete CSV inattendu.\n  attendu : {COLONNES}\n  recu    : {entete}"
            )

        for index, ligne in enumerate(lecteur):
            if index < debut:
                continue
            if lignes is not None and n >= lignes:
                break
            if len(ligne) != 5:
                raise SystemExit(
                    f"Ligne {index + 2} : {len(ligne)} champs au lieu de 5 -> {ligne!r}"
                )

            date_op = ligne[1]
            if dmin is None or date_op < dmin:
                dmin = date_op
            if dmax is None or date_op > dmax:
                dmax = date_op

            dst.write(SEP_STAGING.join(ligne))
            dst.write(SEP_STAGING)
            dst.write(empreinte(ligne))
            dst.write(FIN_LIGNE_STAGING)
            n += 1

    return chemin_tmp, n, dmin, dmax


def executer_script_sql(curseur, chemin: Path) -> None:
    """Execute un fichier .sql en decoupant sur les separateurs GO."""
    texte = chemin.read_text(encoding="utf-8")
    for bloc in texte.split("\nGO"):
        if bloc.strip():
            curseur.execute(bloc)


def creer_base_si_absente() -> None:
    base = parametres()["base"]
    with connexion(base="master", autocommit=True) as conn:
        cur = conn.cursor()
        cur.execute("SELECT DB_ID(?)", base)
        if cur.fetchone()[0] is None:
            cur.execute(f"CREATE DATABASE [{base}]")
            print(f"Base [{base}] creee.")
        else:
            print(f"Base [{base}] deja presente.")


def creer_tables_si_absentes(conn) -> None:
    cur = conn.cursor()
    dossier = RACINE / "database" / "sql"
    for nom in ("01_create_raw_transactions.sql", "02_create_chargement_batches.sql"):
        executer_script_sql(cur, dossier / nom)
    conn.commit()
    print("Tables verifiees / creees.")


def _sql_bulk_insert(chemin_fichier: Path) -> str:
    """Construit l'ordre BULK INSERT.

    Le chemin est injecte en litteral (BULK INSERT n'accepte pas de parametre
    lie) ; les apostrophes sont doublees par securite.
    """
    litteral = str(chemin_fichier).replace("'", "''")
    return (
        f"BULK INSERT {TABLE_STAGING} "
        f"FROM '{litteral}' "
        "WITH ("
        "  DATAFILETYPE = 'char',"
        "  CODEPAGE = '65001',"
        f"  FIELDTERMINATOR = '{SEP_STAGING}',"
        f"  ROWTERMINATOR = '{FIN_LIGNE_STAGING}',"
        "  TABLOCK,"
        "  BATCHSIZE = 500000"
        ")"
    )


def charger(chemin_csv: Path, batch_id: str, debut: int, lignes: int | None) -> int:
    t0 = time.time()
    creer_base_si_absente()

    with connexion() as conn:
        creer_tables_si_absentes(conn)
        cur = conn.cursor()

        print(f"Preparation du lot '{batch_id}' (debut={debut}, lignes={lignes})...")
        fichier, n_lues, dmin, dmax = preparer_fichier_staging(chemin_csv, debut, lignes)
        print(f"  {n_lues:,} lignes preparees, fenetre {dmin} -> {dmax}")

        if n_lues == 0:
            fichier.unlink(missing_ok=True)
            print("Lot vide : rien a charger.")
            return 0

        try:
            cur.execute(
                f"IF OBJECT_ID('{TABLE_STAGING}','U') IS NOT NULL DROP TABLE {TABLE_STAGING}"
            )
            cur.execute(
                f"""
                CREATE TABLE {TABLE_STAGING} (
                    MN_ref_op            char(24)       COLLATE Latin1_General_BIN2 NOT NULL,
                    MN_date_op           datetime2(0)   NOT NULL,
                    MN_id_carte          char(19)       COLLATE Latin1_General_BIN2 NOT NULL,
                    Libelle_service_B3G  nvarchar(60)   COLLATE Latin1_General_BIN2 NOT NULL,
                    MN_montant_source_M  decimal(12,2)  NOT NULL,
                    _hash_hex            char(64)       COLLATE Latin1_General_BIN2 NOT NULL
                )
                """
            )
            conn.commit()

            print("  BULK INSERT vers le staging...")
            cur.execute(_sql_bulk_insert(fichier))
            conn.commit()

            cur.execute(f"SELECT COUNT_BIG(*) FROM {TABLE_STAGING}")
            n_staging = cur.fetchone()[0]
            if n_staging != n_lues:
                raise SystemExit(
                    f"BULK INSERT incoherent : {n_staging} lignes chargees "
                    f"pour {n_lues} preparees."
                )

            print("  Deversement idempotent vers la table cible...")
            # ROW_NUMBER dedoublonne A L'INTERIEUR du lot ; NOT EXISTS ecarte ce
            # qui est deja en base. Les deux sont necessaires : la contrainte
            # UQ_raw_transactions_hash echouerait sinon sur un lot auto-duplique.
            cur.execute(
                f"""
                INSERT INTO {TABLE_CIBLE} (
                    MN_ref_op, MN_date_op, MN_id_carte,
                    Libelle_service_B3G, MN_montant_source_M,
                    _hash_ligne, _batch_id
                )
                SELECT s.MN_ref_op, s.MN_date_op, s.MN_id_carte,
                       s.Libelle_service_B3G, s.MN_montant_source_M,
                       CONVERT(binary(32), s._hash_hex, 2), ?
                FROM (
                    SELECT st.*, ROW_NUMBER() OVER (
                               PARTITION BY st._hash_hex ORDER BY (SELECT NULL)) AS rn
                    FROM {TABLE_STAGING} AS st
                ) AS s
                WHERE s.rn = 1
                  AND NOT EXISTS (
                        SELECT 1 FROM {TABLE_CIBLE} c
                        WHERE c._hash_ligne = CONVERT(binary(32), s._hash_hex, 2)
                  )
                """,
                batch_id,
            )
            n_inserees = cur.rowcount
            conn.commit()

            cur.execute(
                """
                MERGE dbo.chargement_batches AS cible
                USING (SELECT ? AS b) AS src ON cible._batch_id = src.b
                WHEN MATCHED THEN UPDATE SET
                    lignes_lues = ?,
                    lignes_inserees = cible.lignes_inserees + ?,
                    date_op_min = ?, date_op_max = ?,
                    termine_le = SYSUTCDATETIME()
                WHEN NOT MATCHED THEN INSERT
                    (_batch_id, lignes_lues, lignes_inserees, date_op_min,
                     date_op_max, demarre_le, termine_le)
                    VALUES (?, ?, ?, ?, ?, SYSUTCDATETIME(), SYSUTCDATETIME());
                """,
                batch_id, n_lues, n_inserees, dmin, dmax,
                batch_id, n_lues, n_inserees, dmin, dmax,
            )
            conn.commit()

        finally:
            cur.execute(
                f"IF OBJECT_ID('{TABLE_STAGING}','U') IS NOT NULL DROP TABLE {TABLE_STAGING}"
            )
            conn.commit()
            fichier.unlink(missing_ok=True)

        cur.execute(f"SELECT COUNT_BIG(*) FROM {TABLE_CIBLE}")
        total = cur.fetchone()[0]

    print()
    print(
        f"Lot '{batch_id}' : {n_lues:,} lues, {n_inserees:,} inserees, "
        f"{n_lues - n_inserees:,} doublons ignores."
    )
    print(f"Total {TABLE_CIBLE} : {total:,} lignes.")
    print(f"Duree : {time.time() - t0:.1f} s.")
    return n_inserees


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--csv", type=Path, default=CSV_DEFAUT)
    p.add_argument("--batch-id", required=True, help="Identifiant du lot.")
    p.add_argument(
        "--debut", type=int, default=0,
        help="Index de la 1re ligne de donnees a charger (0 = debut du CSV).",
    )
    p.add_argument(
        "--lignes", type=int, default=None,
        help="Nombre de lignes du lot (defaut : jusqu'a la fin du CSV).",
    )
    a = p.parse_args()

    if not a.csv.exists():
        raise SystemExit(f"CSV introuvable : {a.csv}")
    charger(a.csv, a.batch_id, a.debut, a.lignes)


if __name__ == "__main__":
    main()
