import pyodbc

SERVER = r"localhost\SQLEXPRESS"
DATABASE = "MyWafacash_Dev"

connection_string = (
    "DRIVER={ODBC Driver 18 for SQL Server};"
    f"SERVER={SERVER};"
    f"DATABASE={DATABASE};"
    "Trusted_Connection=yes;"
    "TrustServerCertificate=yes;"
)

try:
    conn = pyodbc.connect(connection_string, timeout=10)

    cursor = conn.cursor()
    cursor.execute("SELECT DB_NAME();")

    result = cursor.fetchone()

    print("Connexion réussie !")
    print("Base :", result[0])

    cursor.close()
    conn.close()

except Exception as e:
    print("Erreur de connexion :")
    print(e)