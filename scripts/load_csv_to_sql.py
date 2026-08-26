import pandas as pd
import pyodbc


# ============================================================
# Configuration
# ============================================================

CSV_PATH = "data/raw/MyWafacash.csv"

SERVER = r"localhost\SQLEXPRESS"
DATABASE = "MyWafacash_Dev"

TABLE_NAME = "raw_transactions"

CHUNK_SIZE = 500_000

# Les 10 000 premières lignes sont déjà chargées
ROWS_ALREADY_LOADED = 10_000


# ============================================================
# Connexion SQL Server
# ============================================================

connection_string = (
    "DRIVER={ODBC Driver 18 for SQL Server};"
    f"SERVER={SERVER};"
    f"DATABASE={DATABASE};"
    "Trusted_Connection=yes;"
    "TrustServerCertificate=yes;"
)

conn = pyodbc.connect(connection_string)
cursor = conn.cursor()

cursor.fast_executemany = True

print("Connexion SQL Server réussie.")


# ============================================================
# Lecture du CSV par chunks
# ============================================================

rows_loaded = ROWS_ALREADY_LOADED

first_chunk = True

for chunk in pd.read_csv(
    CSV_PATH,
    sep=";",
    encoding="utf-8-sig",
    chunksize=CHUNK_SIZE,
    parse_dates=["MN_date_op"]
):

    # Ignorer les 10 000 premières lignes déjà chargées
    if first_chunk:
        chunk = chunk.iloc[ROWS_ALREADY_LOADED:]
        first_chunk = False

    if chunk.empty:
        continue

    # ========================================================
    # Insertion
    # ========================================================

    insert_query = f"""
        INSERT INTO {TABLE_NAME} (
            MN_ref_op,
            MN_date_op,
            MN_id_carte,
            Libelle_service_B3G,
            MN_montant_source_M
        )
        VALUES (?, ?, ?, ?, ?)
    """

    data = list(
        chunk[
            [
                "MN_ref_op",
                "MN_date_op",
                "MN_id_carte",
                "Libelle_service_B3G",
                "MN_montant_source_M",
            ]
        ].itertuples(index=False, name=None)
    )

    cursor.executemany(insert_query, data)

    conn.commit()

    rows_loaded += len(chunk)

    print(f"{rows_loaded:,} lignes chargées.")


# ============================================================
# Fermeture
# ============================================================

cursor.close()
conn.close()

print()
print(f"Chargement terminé : {rows_loaded:,} lignes.")