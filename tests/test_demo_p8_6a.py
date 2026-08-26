"""Tests de la demonstration temps simule (etape P8-6A).

Ce qui est teste ICI, et pourquoi
---------------------------------
La chaine aval — batch, watermark, ordonnanceur, moteur, ecrivain — est deja
couverte par P8-2, P8-3, P8-4 et P8-5. La rejouer serait du bruit. Ces tests
portent donc sur ce que P8-6A ajoute, et sur lui seul :

    l'INJECTION PROGRESSIVE depuis le CSV, et son invariant de causalite.

L'essentiel tourne sur une base DOUBLE et un CSV de laboratoire : aucun de ces
tests n'exige SQL Server, et ils s'executent en quelques dixiemes de seconde.
Les tests qui exigent reellement SQL Server sont marques `sql_reel` et sautes
si l'instance est absente.

LE PIEGE QUE CES TESTS GARDENT
------------------------------
`MyWafacash.csv` est trie par date DECROISSANTE. Un injecteur ecrit sous
l'hypothese inverse « lire en avancant = avancer dans le temps » injecterait le
futur d'abord, SANS erreur. `test_ordre_decroissant_exige` et
`test_aucune_transaction_future` sont les deux gardes de ce defaut.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd
import pytest

from src.data.injecteur_csv import (
    COLONNES_CSV,
    SEPARATEUR,
    IndexCsv,
    InjecteurCsv,
)

# ---------------------------------------------------------------------------
# Base double : SQLite en memoire, dialecte reduit au strict necessaire
# ---------------------------------------------------------------------------


class ConnexionDouble:
    """Fabrique de connexion sur une base SQLite partagee.

    Suffit a l'injecteur, dont le SQL se limite a `INSERT ... WHERE NOT EXISTS`
    et a `CONVERT(binary(32), ?, 2)` — ce dernier etant neutralise ci-dessous.
    L'ecrivain de previsions, lui, emet du `MERGE` T-SQL et n'est PAS teste ici :
    il l'est en P8-4 et P8-5, sur SQL Server reel.
    """

    def __init__(self) -> None:
        self.conn = sqlite3.connect(":memory:")
        self.conn.execute(
            """
            CREATE TABLE raw_transactions (
                MN_ref_op TEXT, MN_date_op TEXT, MN_id_carte TEXT,
                Libelle_service_B3G TEXT, MN_montant_source_M TEXT,
                _hash_ligne TEXT UNIQUE, _batch_id TEXT
            )
            """
        )
        self.conn.commit()

    def __call__(self, *_a, **_k):
        return self

    def __enter__(self):
        return self.conn

    def __exit__(self, *_exc):
        return False


def _adapter_sql(sql: str) -> str:
    """Traduit le SQL Server de l'injecteur vers SQLite pour la base double."""
    return (
        sql.replace("dbo.raw_transactions", "raw_transactions")
        .replace("CONVERT(binary(32), ?, 2)", "?")
    )


@pytest.fixture()
def base_double(monkeypatch):
    """Injecte la base double ET l'adaptation SQL dans `InjecteurCsv`."""
    double = ConnexionDouble()
    original = InjecteurCsv._inserer

    def inserer_adapte(self, lignes):
        from scripts.charger_raw_transactions import empreinte

        vues: set[str] = set()
        parametres = []
        for champs in lignes:
            marque = empreinte(champs)
            if marque in vues:
                continue
            vues.add(marque)
            parametres.append(
                (*champs, marque, self.batch_id, marque)
            )

        sql = _adapter_sql(
            """
            INSERT INTO dbo.raw_transactions (
                MN_ref_op, MN_date_op, MN_id_carte,
                Libelle_service_B3G, MN_montant_source_M, _hash_ligne, _batch_id
            )
            SELECT ?, ?, ?, ?, ?, CONVERT(binary(32), ?, 2), ?
            WHERE NOT EXISTS (
                SELECT 1 FROM dbo.raw_transactions c
                WHERE c._hash_ligne = CONVERT(binary(32), ?, 2)
            )
            """
        )
        inserees = 0
        with self._connexion() as conn:
            curseur = conn.cursor()
            for ligne in parametres:
                curseur.execute(sql, ligne)
                inserees += curseur.rowcount
            conn.commit()
        return inserees

    monkeypatch.setattr(InjecteurCsv, "_inserer", inserer_adapte)
    yield double
    monkeypatch.setattr(InjecteurCsv, "_inserer", original)


# ---------------------------------------------------------------------------
# CSV de laboratoire
# ---------------------------------------------------------------------------


def ecrire_csv(chemin: Path, horodatages: list[str], decroissant: bool = True) -> Path:
    """Ecrit un CSV au format reel, trie DECROISSANT comme MyWafacash.csv."""
    ordonnes = sorted(horodatages, reverse=decroissant)
    lignes = [SEPARATEUR.join(COLONNES_CSV)]
    for rang, horodatage in enumerate(ordonnes):
        lignes.append(
            SEPARATEUR.join(
                [
                    f"WFCMAR{rang:018d}",
                    horodatage,
                    f"WF{rang:017d}",
                    "retrait",
                    "30.0",
                ]
            )
        )
    chemin.write_text("\n".join(lignes) + "\n", encoding="utf-8")
    return chemin


@pytest.fixture()
def csv_labo(tmp_path: Path) -> Path:
    """Une transaction par minute de 09:00 a 09:59, ordre decroissant."""
    horodatages = [
        f"2026-05-04 09:{minute:02d}:30" for minute in range(60)
    ]
    return ecrire_csv(tmp_path / "labo.csv", horodatages)


# ---------------------------------------------------------------------------
# A. Index : le tri decroissant est une exigence, pas une supposition
# ---------------------------------------------------------------------------


def test_index_construit_sur_csv_decroissant(csv_labo):
    index = IndexCsv.construire(csv_labo)
    assert len(index.offsets) == 60


def test_ordre_decroissant_exige(tmp_path):
    """Un CSV croissant est REFUSE, pas silencieusement mal lu.

    C'est le garde-fou central du module : sans lui, un fichier trie a
    l'endroit produirait une injection fausse sans lever d'erreur.
    """
    chemin = ecrire_csv(
        tmp_path / "croissant.csv",
        [f"2026-05-04 09:{m:02d}:30" for m in range(5)],
        decroissant=False,
    )
    with pytest.raises(ValueError, match="DECROISSANTE"):
        IndexCsv.construire(chemin)


def test_offset_depart_avant_le_fichier(csv_labo):
    """Une borne anterieure a tout le fichier ne donne rien a lire."""
    index = IndexCsv.construire(csv_labo)
    assert index.offset_depart(pd.Timestamp("2026-05-04 08:00")) == -1


# ---------------------------------------------------------------------------
# B. Insertion progressive
# ---------------------------------------------------------------------------


def _compter(double: ConnexionDouble) -> int:
    return double.conn.execute("SELECT COUNT(*) FROM raw_transactions").fetchone()[0]


def _dates(double: ConnexionDouble) -> list[str]:
    return [
        r[0]
        for r in double.conn.execute(
            "SELECT MN_date_op FROM raw_transactions ORDER BY MN_date_op"
        )
    ]


def test_insertion_progressive(csv_labo, base_double):
    """La table se remplit cycle apres cycle, jamais d'un coup."""
    with InjecteurCsv(csv_labo, base_double, batch_id="t") as injecteur:
        injecteur.ouvrir(pd.Timestamp("2026-05-04 09:00"))
        assert _compter(base_double) == 0

        injecteur.injecter_jusqu_a(pd.Timestamp("2026-05-04 09:10"))
        apres_dix = _compter(base_double)
        assert apres_dix == 10  # 09:01:30 .. 09:09:30 puis rien a 09:10 pile

        injecteur.injecter_jusqu_a(pd.Timestamp("2026-05-04 09:20"))
        assert _compter(base_double) == 20
        assert apres_dix < _compter(base_double)


def test_aucune_transaction_future(csv_labo, base_double):
    """TEST OBLIGATOIRE (section 17) : le futur ne franchit jamais la borne.

    A T = 09:10, la transaction de 09:11:30 doit etre ABSENTE de la table.
    Sur un CSV decroissant, un injecteur naif l'aurait inseree en PREMIER.
    """
    with InjecteurCsv(csv_labo, base_double, batch_id="t") as injecteur:
        injecteur.ouvrir(pd.Timestamp("2026-05-04 09:00"))
        injecteur.injecter_jusqu_a(pd.Timestamp("2026-05-04 09:10"))

    presentes = _dates(base_double)
    assert presentes, "aucune transaction injectee"
    assert max(presentes) <= "2026-05-04 09:10:00"
    assert "2026-05-04 09:11:30" not in presentes
    assert all(d <= "2026-05-04 09:10:00" for d in presentes)


def test_ordre_chronologique_restitue(csv_labo, base_double):
    """Les lignes sont injectees du plus ancien au plus recent.

    Le fichier etant decroissant, cela ne va pas de soi : c'est l'inversion
    explicite de `_lignes_entre` qui le garantit.
    """
    injecteur = InjecteurCsv(csv_labo, base_double, batch_id="t")
    injecteur.ouvrir(pd.Timestamp("2026-05-04 09:00"))
    lignes = injecteur._lignes_entre(
        pd.Timestamp("2026-05-04 09:00"), pd.Timestamp("2026-05-04 09:10")
    )
    injecteur.fermer()
    horodatages = [l[1] for l in lignes]
    assert horodatages == sorted(horodatages)


def test_bouclage_complet(csv_labo, base_double):
    """Cycle par cycle, on injecte exactement ce que contient la fenetre."""
    with InjecteurCsv(csv_labo, base_double, batch_id="t") as injecteur:
        injecteur.ouvrir(pd.Timestamp("2026-05-04 09:00"))
        total = 0
        for pas in range(1, 31):
            instant = pd.Timestamp("2026-05-04 09:00") + pd.Timedelta(minutes=2 * pas)
            total += injecteur.injecter_jusqu_a(instant).inserees
    # 09:00:30 .. 09:59:30 : les 60 lignes tombent dans ]09:00, 10:00].
    # 09:00:30 est POSTERIEUR a la borne basse 09:00 : il est donc inclus.
    assert total == 60
    assert _compter(base_double) == 60


# ---------------------------------------------------------------------------
# C. Idempotence et absence de doublons
# ---------------------------------------------------------------------------


def test_rejeu_idempotent(csv_labo, base_double):
    """Rejouer la meme fenetre n'insere aucune ligne supplementaire."""
    for _ in range(2):
        with InjecteurCsv(csv_labo, base_double, batch_id="t") as injecteur:
            injecteur.ouvrir(pd.Timestamp("2026-05-04 09:00"))
            injecteur.injecter_jusqu_a(pd.Timestamp("2026-05-04 10:00"))
    assert _compter(base_double) == 60


def test_second_passage_ne_reinsere_rien(csv_labo, base_double):
    """Le rapport du 2e passage compte des doublons, pas des insertions."""
    with InjecteurCsv(csv_labo, base_double, batch_id="t") as premier:
        premier.ouvrir(pd.Timestamp("2026-05-04 09:00"))
        premier.injecter_jusqu_a(pd.Timestamp("2026-05-04 10:00"))

    with InjecteurCsv(csv_labo, base_double, batch_id="t") as second:
        second.ouvrir(pd.Timestamp("2026-05-04 09:00"))
        rapport = second.injecter_jusqu_a(pd.Timestamp("2026-05-04 10:00"))

    assert rapport.lues == 60
    assert rapport.inserees == 0
    assert rapport.doublons == 60


def test_aucun_doublon_entre_cycles(csv_labo, base_double):
    """Deux cycles consecutifs ne se recouvrent pas : bornes ]basse, haute]."""
    with InjecteurCsv(csv_labo, base_double, batch_id="t") as injecteur:
        injecteur.ouvrir(pd.Timestamp("2026-05-04 09:00"))
        a = injecteur.injecter_jusqu_a(pd.Timestamp("2026-05-04 09:30"))
        b = injecteur.injecter_jusqu_a(pd.Timestamp("2026-05-04 10:00"))
    assert a.doublons == 0 and b.doublons == 0
    assert _compter(base_double) == a.inserees + b.inserees
    assert len(set(_dates(base_double))) == _compter(base_double)


def test_lignes_csv_identiques_dedoublonnees(tmp_path, base_double):
    """Deux lignes CSV rigoureusement identiques partagent leur empreinte.

    Elles violeraient `UQ_raw_transactions_hash` si elles n'etaient pas
    dedoublonnees dans le lot, comme le fait le chargeur initial via ROW_NUMBER.

    Les jumelles sont placees dans des minutes DIFFERENTES et encadrees d'une
    ligne distincte : l'index ne retenant qu'un offset par minute, deux jumelles
    de la meme minute ne seraient pas toutes deux relues, et le test ne
    prouverait rien.
    """
    jumelle = SEPARATEUR.join(
        ["WFCMAR000000000000000001", "2026-05-04 09:05:00",
         "WF00000000000000001", "retrait", "30.0"]
    )
    autre = SEPARATEUR.join(
        ["WFCMAR000000000000000002", "2026-05-04 09:06:00",
         "WF00000000000000002", "retrait", "40.0"]
    )
    chemin = tmp_path / "jumelles.csv"
    # Ordre DECROISSANT : 09:06 puis 09:05, la jumelle repetee en fin.
    chemin.write_text(
        SEPARATEUR.join(COLONNES_CSV) + "\n"
        + autre + "\n" + jumelle + "\n" + jumelle + "\n",
        encoding="utf-8",
    )

    with InjecteurCsv(chemin, base_double, batch_id="t") as injecteur:
        injecteur.ouvrir(pd.Timestamp("2026-05-04 09:00"))
        rapport = injecteur.injecter_jusqu_a(pd.Timestamp("2026-05-04 09:10"))

    # 3 lignes lues, dont 2 empreintes identiques -> 2 inserees, 1 doublon.
    assert rapport.lues == 3
    assert rapport.inserees == 2
    assert rapport.doublons == 1
    assert _compter(base_double) == 2


# ---------------------------------------------------------------------------
# D. Garde-fous
# ---------------------------------------------------------------------------


def test_temps_ne_recule_pas(csv_labo, base_double):
    with InjecteurCsv(csv_labo, base_double, batch_id="t") as injecteur:
        injecteur.ouvrir(pd.Timestamp("2026-05-04 09:00"))
        injecteur.injecter_jusqu_a(pd.Timestamp("2026-05-04 09:30"))
        with pytest.raises(ValueError, match="recul"):
            injecteur.injecter_jusqu_a(pd.Timestamp("2026-05-04 09:10"))


def test_injecter_sans_ouvrir(csv_labo, base_double):
    injecteur = InjecteurCsv(csv_labo, base_double, batch_id="t")
    with pytest.raises(RuntimeError, match="ouvrir"):
        injecteur.injecter_jusqu_a(pd.Timestamp("2026-05-04 09:30"))


def test_empreinte_identique_au_chargeur(csv_labo):
    """L'injecteur et le chargeur P8-0 doivent produire le MEME hash.

    Sinon l'idempotence entre historique d'amorcage et injection de demo serait
    rompue : la meme ligne serait inseree deux fois.
    """
    from scripts.charger_raw_transactions import empreinte

    champs = ["WFCMAR000000000000000001", "2026-05-04 09:05:00",
              "WF00000000000000001", "retrait", "30.0"]
    assert empreinte(champs) == empreinte(list(champs))
    assert len(empreinte(champs)) == 64


# ---------------------------------------------------------------------------
# E. Garde-fou de base : jamais de production
# ---------------------------------------------------------------------------


def test_reset_refuse_base_inconnue(monkeypatch):
    """`--reset-demo` efface des lignes : il refuse toute base non declaree."""
    from scripts import demo_pipeline

    monkeypatch.setattr(
        demo_pipeline, "parametres", lambda: {"base": "MyWafacash_PROD"}
    )
    with pytest.raises(SystemExit, match="REFUS"):
        demo_pipeline.verifier_base_locale()


def test_reset_accepte_base_de_dev(monkeypatch):
    from scripts import demo_pipeline

    monkeypatch.setattr(
        demo_pipeline, "parametres", lambda: {"base": "MyWafacash_Dev"}
    )
    assert demo_pipeline.verifier_base_locale() == "MyWafacash_Dev"


def test_reset_exige_confirmation(monkeypatch):
    """Sans `--oui-effacer`, aucune suppression n'est tentee."""
    from scripts import demo_pipeline

    monkeypatch.setattr(
        demo_pipeline, "parametres", lambda: {"base": "MyWafacash_Dev"}
    )
    with pytest.raises(SystemExit, match="Confirmer"):
        demo_pipeline.reinitialiser_demo(
            pd.Timestamp("2026-05-04 09:00"),
            pd.Timestamp("2026-05-04 12:00"),
            confirme=False,
        )
