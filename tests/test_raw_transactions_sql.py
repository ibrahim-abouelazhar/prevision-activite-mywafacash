"""Validation de la source locale dbo.raw_transactions (etape pipeline P9-1).

Ces tests comparent la table SQL au CSV de reference, ligne par ligne sur les
agregats. Ils ne touchent NI aux modeles, NI aux features, NI au moteur
d'inference : ils valident uniquement la premiere brique du pipeline

    MyWafacash.csv  ->  dbo.raw_transactions

Les tests sont ignores (skip) si SQL Server n'est pas joignable ou si la table
n'a pas encore ete chargee, afin que la suite reste executable sur une machine
sans base locale.

Les valeurs de reference sont RECALCULEES depuis le CSV (et mises en cache pour
la session), jamais codees en dur : un test qui compare la base a des constantes
figees ne detecterait pas un rechargement partiel du CSV.
"""

from __future__ import annotations

import csv
import hashlib
import subprocess
import sys
from collections import Counter
from decimal import Decimal
from pathlib import Path

import pytest

RACINE = Path(__file__).resolve().parents[1]
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))

CSV = RACINE / "data" / "raw" / "MyWafacash.csv"
REFERENTIEL = RACINE / "data" / "referentiel" / "produits.csv"
SCRIPT_CHARGEMENT = RACINE / "scripts" / "charger_raw_transactions.py"

COLONNES_CSV = [
    "MN_ref_op",
    "MN_date_op",
    "MN_id_carte",
    "Libelle_service_B3G",
    "MN_montant_source_M",
]

NB_PRODUITS_ATTENDU = 46


# --------------------------------------------------------------------------
# Acces base
# --------------------------------------------------------------------------


def _connexion():
    try:
        from database.connexion import connexion
    except ImportError:  # pragma: no cover
        pytest.skip("module database.connexion indisponible")
    try:
        import pyodbc  # noqa: F401
    except ImportError:
        pytest.skip("pyodbc non installe")
    try:
        return connexion()
    except Exception as exc:  # pragma: no cover
        pytest.skip(f"SQL Server injoignable : {exc}")


@pytest.fixture(scope="module")
def conn():
    with _connexion() as c:
        cur = c.cursor()
        cur.execute("SELECT OBJECT_ID('dbo.raw_transactions','U')")
        if cur.fetchone()[0] is None:
            pytest.skip("dbo.raw_transactions absente : lancer le chargement d'abord")
        cur.execute("SELECT COUNT_BIG(*) FROM dbo.raw_transactions")
        if cur.fetchone()[0] == 0:
            pytest.skip("dbo.raw_transactions vide : lancer le chargement d'abord")
        yield c


def _scalaires(conn, requete: str):
    cur = conn.cursor()
    cur.execute(requete)
    return cur.fetchone()


# --------------------------------------------------------------------------
# Reference CSV (calculee une fois par session)
# --------------------------------------------------------------------------


@pytest.fixture(scope="session")
def reference_csv():
    """Agregats de reference relus depuis le CSV."""
    if not CSV.exists():
        pytest.skip(f"CSV absent : {CSV}")

    n = 0
    produits: Counter[str] = Counter()
    dmin = dmax = None
    somme = Decimal("0")
    mmin = mmax = None

    with open(CSV, "r", encoding="utf-8-sig", newline="") as f:
        lecteur = csv.reader(f, delimiter=";")
        entete = next(lecteur)
        assert entete == COLONNES_CSV, f"en-tete CSV inattendu : {entete}"
        for ligne in lecteur:
            n += 1
            date_op, libelle, montant = ligne[1], ligne[3], Decimal(ligne[4])
            produits[libelle] += 1
            if dmin is None or date_op < dmin:
                dmin = date_op
            if dmax is None or date_op > dmax:
                dmax = date_op
            somme += montant
            if mmin is None or montant < mmin:
                mmin = montant
            if mmax is None or montant > mmax:
                mmax = montant

    return {
        "lignes": n,
        "produits": produits,
        "date_min": dmin,
        "date_max": dmax,
        "somme": somme,
        "montant_min": mmin,
        "montant_max": mmax,
    }


# --------------------------------------------------------------------------
# 1. Structure SQL conforme au CSV
# --------------------------------------------------------------------------


def test_structure_colonnes_csv_preservees(conn):
    """Les 5 colonnes du CSV existent, avec leur nom exact et NOT NULL."""
    cur = conn.cursor()
    cur.execute(
        """
        SELECT c.name, TYPE_NAME(c.user_type_id), c.is_nullable
        FROM sys.columns c
        WHERE c.object_id = OBJECT_ID('dbo.raw_transactions')
        ORDER BY c.column_id
        """
    )
    colonnes = {nom: (typ, nullable) for nom, typ, nullable in cur.fetchall()}

    for nom in COLONNES_CSV:
        assert nom in colonnes, f"colonne du CSV absente en base : {nom}"
        assert colonnes[nom][1] == 0, f"{nom} devrait etre NOT NULL (0 NULL dans le CSV)"

    attendus = {
        "MN_ref_op": "char",
        "MN_date_op": "datetime2",
        "MN_id_carte": "char",
        "Libelle_service_B3G": "nvarchar",
        "MN_montant_source_M": "decimal",
    }
    for nom, typ in attendus.items():
        assert colonnes[nom][0] == typ, f"{nom} : type {colonnes[nom][0]} != {typ}"


def test_structure_aucune_colonne_metier_ajoutee(conn):
    """Aucune colonne metier en plus du CSV : les ajouts sont prefixes '_'.

    Verrouille en particulier l'absence de produit_id, qui appartient au
    referentiel projet et non a la source des transactions.
    """
    cur = conn.cursor()
    cur.execute(
        """
        SELECT c.name FROM sys.columns c
        WHERE c.object_id = OBJECT_ID('dbo.raw_transactions')
        """
    )
    noms = [r[0] for r in cur.fetchall()]
    extra = [n for n in noms if n not in COLONNES_CSV]
    assert all(n.startswith("_") for n in extra), (
        f"colonne non prefixee '_' ajoutee a la source : {extra}"
    )
    assert "produit_id" not in noms, "produit_id ne doit pas exister dans raw_transactions"


def test_collation_binaire_sur_le_libelle(conn):
    """Le libelle produit est en collation binaire.

    Sous une collation CI/AI, deux libelles distincts par la casse ou les
    accents seraient fusionnes par un GROUP BY, ce qui fausserait le comptage
    des 46 produits.
    """
    cur = conn.cursor()
    cur.execute(
        """
        SELECT c.collation_name FROM sys.columns c
        WHERE c.object_id = OBJECT_ID('dbo.raw_transactions')
          AND c.name = 'Libelle_service_B3G'
        """
    )
    collation = cur.fetchone()[0]
    assert collation is not None and collation.endswith("BIN2"), (
        f"collation {collation} : une collation binaire est requise"
    )


# --------------------------------------------------------------------------
# 2. Nombre de lignes
# --------------------------------------------------------------------------


def test_nombre_de_lignes_identique_au_csv(conn, reference_csv):
    (n_sql,) = _scalaires(conn, "SELECT COUNT_BIG(*) FROM dbo.raw_transactions")
    assert n_sql == reference_csv["lignes"], (
        f"SQL {n_sql} != CSV {reference_csv['lignes']}"
    )


# --------------------------------------------------------------------------
# 3. Les 46 produits
# --------------------------------------------------------------------------


def test_46_produits_presents(conn):
    (n,) = _scalaires(
        conn,
        "SELECT COUNT(DISTINCT Libelle_service_B3G) FROM dbo.raw_transactions",
    )
    assert n == NB_PRODUITS_ATTENDU, f"{n} produits distincts au lieu de 46"


def test_comptage_par_produit_identique_au_csv(conn, reference_csv):
    """Aucun libelle n'a ete tronque, fusionne ni renormalise au chargement."""
    cur = conn.cursor()
    cur.execute(
        """
        SELECT Libelle_service_B3G, COUNT_BIG(*)
        FROM dbo.raw_transactions
        GROUP BY Libelle_service_B3G
        """
    )
    sql = {lib: n for lib, n in cur.fetchall()}
    csv_ref = dict(reference_csv["produits"])
    assert sql == csv_ref, (
        f"ecarts CSV/SQL : "
        f"{ {k: (csv_ref.get(k), sql.get(k)) for k in set(csv_ref) ^ set(sql)} }"
    )


def test_espaces_finaux_des_libelles_conserves(conn):
    """Les libelles a espace final ne sont PAS nettoyes a l'ingestion.

    Le strip() est la convention de l'AGREGATION (src/data/aggregation.py) ;
    la source doit rester fidele au CSV.
    """
    cur = conn.cursor()
    # DATALENGTH, et non LEN(), qui ignore les espaces finaux.
    cur.execute(
        """
        SELECT COUNT(*) FROM (
            SELECT DISTINCT Libelle_service_B3G AS l FROM dbo.raw_transactions
        ) d
        WHERE DATALENGTH(d.l) / 2 > LEN(d.l)
        """
    )
    assert cur.fetchone()[0] > 0, (
        "aucun libelle a espace final : les donnees ont ete nettoyees a tort"
    )


def test_correspondance_avec_le_referentiel_produits(conn):
    """Bijection referentiel <-> source, apres strip() uniquement.

    Documente que le SEUL ecart entre les 46 libelles de la source et les 46
    du referentiel est l'espace final. Aucune correspondance n'est devinee.
    """
    if not REFERENTIEL.exists():
        pytest.skip("referentiel produits absent")

    with open(REFERENTIEL, "r", encoding="utf-8", newline="") as f:
        lecteur = csv.DictReader(f, delimiter=";")
        referentiel = {r["produit"] for r in lecteur}

    cur = conn.cursor()
    cur.execute("SELECT DISTINCT Libelle_service_B3G FROM dbo.raw_transactions")
    source = {r[0] for r in cur.fetchall()}

    assert len(referentiel) == NB_PRODUITS_ATTENDU
    assert {s.strip() for s in source} == referentiel, (
        "la source et le referentiel ne se correspondent pas apres strip()"
    )


# --------------------------------------------------------------------------
# 4-5. Bornes temporelles et integrite des horodatages
# --------------------------------------------------------------------------


def test_bornes_temporelles_identiques_au_csv(conn, reference_csv):
    dmin, dmax = _scalaires(
        conn,
        """
        SELECT CONVERT(varchar(19), MIN(MN_date_op), 121),
               CONVERT(varchar(19), MAX(MN_date_op), 121)
        FROM dbo.raw_transactions
        """,
    )
    assert dmin == reference_csv["date_min"], f"min SQL {dmin} != CSV {reference_csv['date_min']}"
    assert dmax == reference_csv["date_max"], f"max SQL {dmax} != CSV {reference_csv['date_max']}"


def test_horodatages_non_corrompus(conn):
    """Aucune seconde fractionnaire, aucune date hors plage plausible.

    Detecte une conversion de type erronee (ex. un parsing jour/mois inverse
    produirait des dates hors des bornes du jeu).
    """
    (n_frac,) = _scalaires(
        conn,
        """
        SELECT COUNT_BIG(*) FROM dbo.raw_transactions
        WHERE DATEPART(NANOSECOND, MN_date_op) <> 0
        """,
    )
    assert n_frac == 0, f"{n_frac} horodatages a fraction de seconde non nulle"

    (n_hors,) = _scalaires(
        conn,
        """
        SELECT COUNT_BIG(*) FROM dbo.raw_transactions
        WHERE MN_date_op < '2025-01-01' OR MN_date_op >= '2026-08-01'
        """,
    )
    assert n_hors == 0, f"{n_hors} horodatages hors de la plage attendue"


def test_repartition_horaire_identique_au_csv(conn):
    """Comptage par (jour, heure) sur un echantillon de jours.

    Controle plus fin que les bornes : une conversion de fuseau horaire
    decalerait les comptages horaires sans changer les bornes globales.
    """
    jours = ["2025-01-15", "2025-06-30", "2026-03-22", "2026-07-27"]

    attendu: Counter[tuple[str, int]] = Counter()
    with open(CSV, "r", encoding="utf-8-sig", newline="") as f:
        lecteur = csv.reader(f, delimiter=";")
        next(lecteur)
        cibles = set(jours)
        for ligne in lecteur:
            d = ligne[1]
            if d[:10] in cibles:
                attendu[(d[:10], int(d[11:13]))] += 1

    cur = conn.cursor()
    marqueurs = ",".join("?" for _ in jours)
    cur.execute(
        f"""
        SELECT CONVERT(varchar(10), MN_date_op, 23) AS j,
               DATEPART(HOUR, MN_date_op) AS h,
               COUNT_BIG(*)
        FROM dbo.raw_transactions
        WHERE CONVERT(varchar(10), MN_date_op, 23) IN ({marqueurs})
        GROUP BY CONVERT(varchar(10), MN_date_op, 23), DATEPART(HOUR, MN_date_op)
        """,
        *jours,
    )
    obtenu = {(j, int(h)): n for j, h, n in cur.fetchall()}

    assert obtenu == dict(attendu), "repartition horaire CSV/SQL divergente"


# --------------------------------------------------------------------------
# 6. Montants
# --------------------------------------------------------------------------


def test_agregats_montants_identiques_au_csv(conn, reference_csv):
    somme, mmin, mmax = _scalaires(
        conn,
        """
        SELECT SUM(MN_montant_source_M), MIN(MN_montant_source_M),
               MAX(MN_montant_source_M)
        FROM dbo.raw_transactions
        """,
    )
    assert Decimal(somme) == reference_csv["somme"], (
        f"somme SQL {somme} != CSV {reference_csv['somme']}"
    )
    assert Decimal(mmin) == reference_csv["montant_min"]
    assert Decimal(mmax) == reference_csv["montant_max"]


def test_montants_negatifs_conserves(conn):
    """Le CSV contient des montants negatifs ; ils ne doivent pas etre corriges."""
    (n,) = _scalaires(
        conn, "SELECT COUNT_BIG(*) FROM dbo.raw_transactions WHERE MN_montant_source_M < 0"
    )
    assert n > 0, "les montants negatifs du CSV ont disparu"


# --------------------------------------------------------------------------
# 7. Absence de doublons introduits par le chargement
# --------------------------------------------------------------------------


def test_aucun_doublon_de_ligne_complete(conn):
    """La cle logique est le 5-uplet complet : il doit etre unique.

    Verifie sur les DONNEES, pas seulement via la contrainte d'unicite du hash.
    """
    (n,) = _scalaires(
        conn,
        """
        SELECT COUNT_BIG(*) FROM (
            SELECT MN_ref_op, MN_date_op, MN_id_carte,
                   Libelle_service_B3G, MN_montant_source_M
            FROM dbo.raw_transactions
            GROUP BY MN_ref_op, MN_date_op, MN_id_carte,
                     Libelle_service_B3G, MN_montant_source_M
            HAVING COUNT_BIG(*) > 1
        ) d
        """,
    )
    assert n == 0, f"{n} 5-uplets dupliques"


def test_mn_ref_op_non_unique_est_attendu(conn):
    """MN_ref_op n'est PAS une cle : 400 references portent 2 lignes.

    Ce test verrouille le constat qui justifie de ne pas en faire une cle
    primaire. S'il echoue, l'hypothese sur la source a change.
    """
    (n,) = _scalaires(
        conn,
        """
        SELECT COUNT_BIG(*) FROM (
            SELECT MN_ref_op FROM dbo.raw_transactions
            GROUP BY MN_ref_op HAVING COUNT_BIG(*) > 1
        ) d
        """,
    )
    assert n == 400, (
        f"{n} references multi-lignes au lieu de 400 : "
        "l'hypothese sur MN_ref_op doit etre reexaminee"
    )


def test_contrainte_unicite_du_hash_presente(conn):
    """L'idempotence repose sur une contrainte, pas sur la discipline du script."""
    cur = conn.cursor()
    cur.execute(
        """
        SELECT COUNT(*) FROM sys.indexes
        WHERE object_id = OBJECT_ID('dbo.raw_transactions')
          AND is_unique = 1
          AND name = 'UQ_raw_transactions_hash'
        """
    )
    assert cur.fetchone()[0] == 1, "contrainte d'unicite sur _hash_ligne absente"


def _montant_forme_csv(montant) -> str:
    """Reconstitue l'ecriture du montant telle qu'elle figure dans le CSV.

    Le CSV ecrit une seule decimale ('30.0', '60.0'), la base stocke un
    decimal(12,2) ('30.00'). On retire le zero de centimes superflu.

    `Decimal.normalize()` est inutilisable ici : il produit une notation
    scientifique ('6E+1' pour 60.00), qui n'est pas la forme du CSV.
    """
    texte = f"{Decimal(montant):.2f}"
    return texte[:-1] if texte.endswith("0") else texte


def test_hash_recalculable_depuis_les_colonnes(conn):
    """L'empreinte stockee correspond bien aux donnees de la ligne.

    Recalcule le SHA-256 en Python sur un echantillon et le compare a la base :
    prouve que le hash n'est pas un simple compteur et que l'idempotence porte
    reellement sur le CONTENU.
    """
    cur = conn.cursor()
    cur.execute(
        """
        SELECT TOP 200 MN_ref_op,
               CONVERT(varchar(19), MN_date_op, 121),
               MN_id_carte, Libelle_service_B3G,
               MN_montant_source_M, _hash_ligne
        FROM dbo.raw_transactions
        ORDER BY _row_id
        """
    )
    verifiees = 0
    for ref, date_op, carte, libelle, montant, hash_base in cur.fetchall():
        champs = [ref, date_op, carte, libelle, _montant_forme_csv(montant)]
        attendu = hashlib.sha256("\x1f".join(champs).encode("utf-8")).digest()
        assert bytes(hash_base) == attendu, (
            f"hash incoherent pour la ligne {champs!r}"
        )
        verifiees += 1
    assert verifiees == 200


# --------------------------------------------------------------------------
# 8-9. Rejeu d'un lot et ajout d'un nouveau lot
# --------------------------------------------------------------------------


def _lancer_chargement(*args: str) -> str:
    resultat = subprocess.run(
        [sys.executable, "-m", "scripts.charger_raw_transactions", *args],
        cwd=RACINE,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert resultat.returncode == 0, f"echec du chargement :\n{resultat.stdout}\n{resultat.stderr}"
    return resultat.stdout


@pytest.mark.lent
def test_rejeu_du_meme_lot_n_ajoute_rien(conn):
    """Reinjecter un lot deja charge ne cree aucun doublon (idempotence)."""
    (avant,) = _scalaires(conn, "SELECT COUNT_BIG(*) FROM dbo.raw_transactions")

    _lancer_chargement("--batch-id", "test_rejeu", "--lignes", "20000")

    (apres,) = _scalaires(conn, "SELECT COUNT_BIG(*) FROM dbo.raw_transactions")
    assert apres == avant, (
        f"le rejeu a ajoute {apres - avant} lignes : idempotence rompue"
    )


@pytest.mark.lent
def test_lot_chevauchant_n_insere_que_le_nouveau(conn):
    """Un lot partiellement deja charge n'insere que sa partie nouvelle.

    Cas le plus realiste d'une alimentation incrementale : la fenetre d'export
    recouvre la precedente.
    """
    (avant,) = _scalaires(conn, "SELECT COUNT_BIG(*) FROM dbo.raw_transactions")

    # Toutes ces lignes sont deja en base (chargement complet) : 0 insertion.
    _lancer_chargement(
        "--batch-id", "test_chevauchement", "--debut", "1000", "--lignes", "5000"
    )

    (apres,) = _scalaires(conn, "SELECT COUNT_BIG(*) FROM dbo.raw_transactions")
    assert apres == avant, f"{apres - avant} lignes dupliquees par un lot chevauchant"


def test_journal_des_lots_coherent(conn):
    """Les lots journalises expliquent le contenu de la table."""
    cur = conn.cursor()
    cur.execute("SELECT OBJECT_ID('dbo.chargement_batches','U')")
    if cur.fetchone()[0] is None:
        pytest.skip("journal des lots absent")

    cur.execute(
        """
        SELECT ISNULL(SUM(lignes_inserees), 0) FROM dbo.chargement_batches
        """
    )
    total_journal = cur.fetchone()[0]
    (total_table,) = _scalaires(conn, "SELECT COUNT_BIG(*) FROM dbo.raw_transactions")
    assert total_journal == total_table, (
        f"journal {total_journal} != table {total_table}"
    )

    cur.execute(
        """
        SELECT COUNT(*) FROM dbo.chargement_batches WHERE lignes_inserees > lignes_lues
        """
    )
    assert cur.fetchone()[0] == 0, "un lot declare plus d'insertions que de lectures"


def test_chaque_ligne_porte_un_lot(conn):
    (n,) = _scalaires(
        conn,
        "SELECT COUNT_BIG(*) FROM dbo.raw_transactions WHERE _batch_id IS NULL OR _batch_id = ''",
    )
    assert n == 0, f"{n} lignes sans identifiant de lot"
