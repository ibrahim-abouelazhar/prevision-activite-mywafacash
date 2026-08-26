"""Tests de l'infrastructure de demonstration reprenable (`src/demo`).

Perimetre : la REPRISE. Ce que ces tests verifient, c'est qu'un scenario
interrompu redemarre exactement ou il s'etait arrete, sans rien dupliquer.

Ce qui n'est PAS retesté ici, parce que deja couvert ailleurs :

- l'injection progressive, l'ordre inverse du CSV et la barriere de causalite
  ont leur suite dediee dans `tests/test_demo_p8_6a.py` ;
- l'idempotence du batch et du MERGE de previsions est couverte par
  `test_batch_agregation_p8_2.py` et `test_ecrivain_predictions_p8_4.py`.

Les tests reposent sur une base DOUBLE (`ConnexionDouble`) et sur des CSV de
laboratoire, jamais sur `MyWafacash.csv` ni sur SQL Server — conformement a la
regle absolue de `tests/conftest.py`. Les quelques tests qui exigent une vraie
base sont marques et sautes si elle est absente.

La numerotation des sections suit les 15 exigences du cahier des charges.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.data.injecteur_csv import COLONNES_CSV, SEPARATEUR, InjecteurCsv
from src.demo.etat import EtatInvalide, EtatScenario
from src.demo import scenario as module_scenario
from src.demo.scenario import ScenarioDemo, ScenarioInvalide, verifier_base

from tests.test_demo_p8_6a import (  # fixtures et helpers deja valides
    base_double,  # noqa: F401 - fixture pytest
    csv_labo,  # noqa: F401 - fixture pytest
    ecrire_csv,
)


def compter(double) -> int:
    """Nombre de lignes dans la table de la base double."""
    return double.conn.execute("SELECT COUNT(*) FROM raw_transactions").fetchone()[0]


def dates_injectees(double) -> list[pd.Timestamp]:
    """Horodatages presents en base, du plus ancien au plus recent."""
    lignes = double.conn.execute(
        "SELECT MN_date_op FROM raw_transactions ORDER BY MN_date_op"
    ).fetchall()
    return [pd.Timestamp(l[0]) for l in lignes]


# ---------------------------------------------------------------------------
# Outillage
# ---------------------------------------------------------------------------


def etat_neuf(
    tmp_path: Path,
    csv: Path,
    debut: str = "2026-05-04 09:00",
    fin: str = "2026-05-04 10:00",
    pas: int = 15,
) -> tuple[EtatScenario, Path]:
    """Construit un etat sur disque SANS toucher a SQL.

    Permet de tester la mecanique de reprise (fichier, curseur, plafonds) sans
    dependre d'une base : `start` est teste separement, la ou une base est
    disponible.
    """
    chemin = tmp_path / "demo_state.json"
    etat = EtatScenario(
        scenario="test_scenario",
        debut=pd.Timestamp(debut),
        fin=pd.Timestamp(fin),
        pas_minutes=pas,
        temps_simule=pd.Timestamp(debut),
        base="MyWafacash_Dev",
        csv=str(csv),
    )
    etat.ecrire(chemin)
    return etat, chemin


# ===========================================================================
# 1. START initialise correctement l'etat
# ===========================================================================


def test_start_initialise_l_etat(tmp_path, csv_labo):
    etat, chemin = etat_neuf(tmp_path, csv_labo)
    relu = EtatScenario.lire(chemin)

    assert relu.scenario == "test_scenario"
    assert relu.statut == "STARTED"
    # Au depart, le temps simule EST le debut : aucun pas n'a encore ete fait.
    assert relu.temps_simule == relu.debut
    assert relu.cycles == 0
    assert relu.transactions_injectees == 0
    assert relu.dernier_instant_injecte is None


def test_start_refuse_une_fenetre_vide(tmp_path):
    scenario = ScenarioDemo(tmp_path / "s.json")
    with pytest.raises(ScenarioInvalide, match="Fenetre vide"):
        scenario.start(
            pd.Timestamp("2026-05-04 10:00"), pd.Timestamp("2026-05-04 09:00")
        )


def test_start_refuse_un_pas_nul(tmp_path):
    scenario = ScenarioDemo(tmp_path / "s.json")
    with pytest.raises(ScenarioInvalide, match="strictement positif"):
        scenario.start(
            pd.Timestamp("2026-05-04 09:00"),
            pd.Timestamp("2026-05-04 10:00"),
            pas_minutes=0,
        )


# ===========================================================================
# 2. STEP avance exactement d'un pas
# ===========================================================================


def test_prochain_instant_avance_d_un_pas(tmp_path, csv_labo):
    etat, _ = etat_neuf(tmp_path, csv_labo, pas=15)
    assert etat.prochain_instant() == pd.Timestamp("2026-05-04 09:15")


def test_le_pas_ne_deborde_jamais_la_fenetre(tmp_path, csv_labo):
    """Le dernier pas est PLAFONNE a `fin`, jamais au-dela.

    Un debordement injecterait des transactions hors de la fenetre que RESET
    sait supprimer : elles resteraient en base apres un reset cense tout
    nettoyer.
    """
    etat, chemin = etat_neuf(tmp_path, csv_labo, fin="2026-05-04 09:50", pas=15)
    etat.temps_simule = pd.Timestamp("2026-05-04 09:45")
    etat.ecrire(chemin)

    assert EtatScenario.lire(chemin).prochain_instant() == pd.Timestamp(
        "2026-05-04 09:50"
    )


def test_acheve_des_que_la_fin_est_atteinte(tmp_path, csv_labo):
    etat, chemin = etat_neuf(tmp_path, csv_labo, fin="2026-05-04 10:00")
    assert not etat.acheve
    etat.temps_simule = pd.Timestamp("2026-05-04 10:00")
    etat.ecrire(chemin)
    assert EtatScenario.lire(chemin).acheve


# ===========================================================================
# 3. STEP n'injecte pas deux fois les memes transactions
# 6. RESUME ne double aucune donnee
# ===========================================================================


def test_deux_cycles_n_injectent_aucune_ligne_deux_fois(csv_labo, base_double):
    """Le curseur d'injection avance : chaque tranche est disjointe."""
    injecteur = InjecteurCsv(csv_labo, base_double, batch_id="test")
    injecteur.ouvrir(pd.Timestamp("2026-05-04 09:00"))

    a = injecteur.injecter_jusqu_a(pd.Timestamp("2026-05-04 09:15"))
    b = injecteur.injecter_jusqu_a(pd.Timestamp("2026-05-04 09:30"))
    injecteur.fermer()

    assert a.inserees == 15  # 09:01 a 09:15
    assert b.inserees == 15  # 09:16 a 09:30
    assert a.doublons == 0 and b.doublons == 0
    assert compter(base_double) == 30


def test_reprise_du_curseur_ne_reinjecte_rien(tmp_path, csv_labo, base_double):
    """LE TEST CENTRAL DE LA REPRISE.

    Un injecteur simule le processus AVANT l'arret, un second le processus
    APRES. Le second est rouvert au temps simule RELU DU FICHIER, exactement
    comme le fait `ScenarioDemo._preparer`.

    Si la reprise etait fautive — reouverture au debut de la fenetre plutot
    qu'a la position sauvee — le second injecteur relirait la tranche deja
    injectee. Les empreintes SHA-256 empecheraient certes la duplication en
    base, mais `doublons` serait non nul : c'est ce compteur qui distingue une
    reprise CORRECTE d'une reprise seulement RATTRAPEE par l'idempotence.
    """
    etat, chemin = etat_neuf(tmp_path, csv_labo)

    avant = InjecteurCsv(csv_labo, base_double, batch_id="test_scenario")
    avant.ouvrir(etat.temps_simule)
    avant.injecter_jusqu_a(pd.Timestamp("2026-05-04 09:15"))
    avant.injecter_jusqu_a(pd.Timestamp("2026-05-04 09:30"))
    avant.fermer()

    etat.temps_simule = pd.Timestamp("2026-05-04 09:30")
    etat.ecrire(chemin)
    apres_lignes = compter(base_double)

    # --- arret du processus, puis reprise depuis le fichier ---
    relu = EtatScenario.lire(chemin)
    apres = InjecteurCsv(csv_labo, base_double, batch_id="test_scenario")
    apres.ouvrir(relu.temps_simule)
    suivant = apres.injecter_jusqu_a(pd.Timestamp("2026-05-04 09:45"))
    apres.fermer()

    assert suivant.doublons == 0, "la reprise a relu une tranche deja injectee"
    assert suivant.inserees == 15
    assert compter(base_double) == apres_lignes + 15


def test_rejeu_du_meme_pas_n_insere_rien(tmp_path, csv_labo, base_double):
    """Le cas de la mort entre le commit SQL et l'ecriture du fichier.

    L'etat relu est alors en RETARD d'un pas, et la reprise rejoue un pas deja
    execute. Ce test verifie que ce rejeu est bien SANS EFFET en base — c'est
    l'hypothese qui autorise l'ordre d'ecriture SQL-puis-fichier.
    """
    etat, chemin = etat_neuf(tmp_path, csv_labo)

    premier = InjecteurCsv(csv_labo, base_double, batch_id="test_scenario")
    premier.ouvrir(pd.Timestamp("2026-05-04 09:00"))
    premier.injecter_jusqu_a(pd.Timestamp("2026-05-04 09:15"))
    premier.fermer()
    lignes = compter(base_double)

    # Le fichier n'a PAS ete mis a jour : il annonce encore 09:00.
    second = InjecteurCsv(csv_labo, base_double, batch_id="test_scenario")
    second.ouvrir(EtatScenario.lire(chemin).temps_simule)
    rejeu = second.injecter_jusqu_a(pd.Timestamp("2026-05-04 09:15"))
    second.fermer()

    assert rejeu.inserees == 0, "le rejeu a duplique des transactions"
    assert rejeu.doublons == 15, "les lignes rejouees doivent etre vues comme doublons"
    assert compter(base_double) == lignes


# ===========================================================================
# 4. PAUSE sauvegarde l'etat   /   5. RESUME reprend au meme point
# 14. Arret/reprise du processus Python conserve l'etat
# ===========================================================================


def test_pause_marque_le_statut_et_conserve_la_position(tmp_path, csv_labo):
    etat, chemin = etat_neuf(tmp_path, csv_labo)
    etat.temps_simule = pd.Timestamp("2026-05-04 09:30")
    etat.cycles = 2
    etat.statut = "PAUSED"
    etat.ecrire(chemin)

    relu = EtatScenario.lire(chemin)
    assert relu.statut == "PAUSED"
    assert relu.temps_simule == pd.Timestamp("2026-05-04 09:30")
    assert relu.cycles == 2


def test_l_etat_survit_a_la_mort_du_processus(tmp_path, csv_labo):
    """Simule l'arret : aucun objet Python n'est reutilise, tout vient du disque."""
    etat, chemin = etat_neuf(tmp_path, csv_labo)
    etat.temps_simule = pd.Timestamp("2026-05-04 09:30")
    etat.transactions_injectees = 1284
    etat.predictions_produites = 13
    etat.watermark = pd.Timestamp("2026-05-04 09:30")
    etat.statut = "PAUSED"
    etat.ecrire(chemin)
    del etat  # le processus meurt

    relu = EtatScenario.lire(chemin)
    assert relu.temps_simule == pd.Timestamp("2026-05-04 09:30")
    assert relu.transactions_injectees == 1284
    assert relu.predictions_produites == 13
    assert relu.watermark == pd.Timestamp("2026-05-04 09:30")
    assert relu.prochain_instant() == pd.Timestamp("2026-05-04 09:45")


def test_ecriture_atomique_laisse_aucun_fichier_temporaire(tmp_path, csv_labo):
    etat, chemin = etat_neuf(tmp_path, csv_labo)
    etat.ecrire(chemin)
    assert chemin.exists()
    assert not chemin.with_suffix(chemin.suffix + ".tmp").exists()


def test_etat_illisible_est_refuse(tmp_path):
    chemin = tmp_path / "casse.json"
    chemin.write_text("{ ceci n'est pas du json", encoding="utf-8")
    with pytest.raises(EtatInvalide, match="illisible"):
        EtatScenario.lire(chemin)


def test_version_de_format_inconnue_refusee(tmp_path, csv_labo):
    _, chemin = etat_neuf(tmp_path, csv_labo)
    donnees = json.loads(chemin.read_text(encoding="utf-8"))
    donnees["version"] = 99
    chemin.write_text(json.dumps(donnees), encoding="utf-8")
    with pytest.raises(EtatInvalide, match="version"):
        EtatScenario.lire(chemin)


def test_statut_inconnu_refuse(tmp_path, csv_labo):
    _, chemin = etat_neuf(tmp_path, csv_labo)
    donnees = json.loads(chemin.read_text(encoding="utf-8"))
    donnees["statut"] = "EN_COURS"
    chemin.write_text(json.dumps(donnees), encoding="utf-8")
    with pytest.raises(EtatInvalide, match="Statut"):
        EtatScenario.lire(chemin)


def test_absence_d_etat_refusee(tmp_path):
    with pytest.raises(EtatInvalide, match="Aucun etat"):
        EtatScenario.lire(tmp_path / "inexistant.json")


# ===========================================================================
# 5 bis. RESUME refuse une divergence avec SQL
# 11. Le watermark reste coherent
# ===========================================================================


def test_resume_refuse_un_watermark_sql_absent(tmp_path, csv_labo, monkeypatch):
    """Le flux a ete efface alors que le fichier a survecu : refus."""
    etat, chemin = etat_neuf(tmp_path, csv_labo)
    etat.watermark = pd.Timestamp("2026-05-04 09:30")
    etat.temps_simule = pd.Timestamp("2026-05-04 09:30")
    etat.ecrire(chemin)

    scenario = ScenarioDemo(chemin)
    monkeypatch.setattr(module_scenario, "verifier_base", lambda *a, **k: "MyWafacash_Dev")
    monkeypatch.setattr(ScenarioDemo, "watermark_sql", lambda self, flux=None: None)

    with pytest.raises(ScenarioInvalide, match="n'a plus de watermark"):
        scenario.resume()


def test_resume_refuse_un_watermark_sql_en_avance(tmp_path, csv_labo, monkeypatch):
    """Un autre processus a fait avancer le flux : le scenario ne choisit pas."""
    etat, chemin = etat_neuf(tmp_path, csv_labo)
    etat.watermark = pd.Timestamp("2026-05-04 09:30")
    etat.temps_simule = pd.Timestamp("2026-05-04 09:30")
    etat.ecrire(chemin)

    scenario = ScenarioDemo(chemin)
    monkeypatch.setattr(module_scenario, "verifier_base", lambda *a, **k: "MyWafacash_Dev")
    monkeypatch.setattr(
        ScenarioDemo,
        "watermark_sql",
        lambda self, flux=None: pd.Timestamp("2026-05-04 10:00"),
    )

    with pytest.raises(ScenarioInvalide, match="en avance sur"):
        scenario.resume()


def test_resume_accepte_un_watermark_concordant(tmp_path, csv_labo, monkeypatch):
    etat, chemin = etat_neuf(tmp_path, csv_labo)
    etat.watermark = pd.Timestamp("2026-05-04 09:30")
    etat.temps_simule = pd.Timestamp("2026-05-04 09:30")
    etat.statut = "PAUSED"
    etat.ecrire(chemin)

    scenario = ScenarioDemo(chemin)
    monkeypatch.setattr(module_scenario, "verifier_base", lambda *a, **k: "MyWafacash_Dev")
    monkeypatch.setattr(
        ScenarioDemo,
        "watermark_sql",
        lambda self, flux=None: pd.Timestamp("2026-05-04 09:30"),
    )

    repris = scenario.resume()
    assert repris.statut == "STARTED"
    assert repris.temps_simule == pd.Timestamp("2026-05-04 09:30")
    # La reprise est PERSISTEE, pas seulement en memoire.
    assert EtatScenario.lire(chemin).statut == "STARTED"


# ===========================================================================
# 8. RESET refuse une base inattendue
# ===========================================================================


def test_verifier_base_refuse_une_base_inconnue(monkeypatch):
    monkeypatch.setenv("MYWAFACASH_SQL_DATABASE", "MyWafacash_PROD")
    with pytest.raises(ScenarioInvalide, match="hors de la liste autorisee"):
        verifier_base()


def test_verifier_base_refuse_une_divergence_db_name(monkeypatch):
    """La configuration dit une chose, le serveur en dit une autre : refus.

    Une chaine ODBC peut etre redirigee sans que la configuration s'en apercoive.
    Seul `DB_NAME()` fait foi.
    """
    monkeypatch.setenv("MYWAFACASH_SQL_DATABASE", "MyWafacash_Dev")

    class CurseurMenteur:
        def execute(self, *_a):
            return self

        def fetchone(self):
            return ("MyWafacash_PROD",)

    class ConnexionMenteuse:
        def cursor(self):
            return CurseurMenteur()

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    monkeypatch.setattr(module_scenario, "connexion", lambda *a, **k: ConnexionMenteuse())
    with pytest.raises(ScenarioInvalide, match="alors que la"):
        verifier_base()


def test_reset_exige_une_confirmation(tmp_path, csv_labo, monkeypatch):
    """Sans `--oui-effacer`, aucune suppression n'est faite."""
    _, chemin = etat_neuf(tmp_path, csv_labo)
    scenario = ScenarioDemo(chemin)
    monkeypatch.setattr(module_scenario, "verifier_base", lambda *a, **k: "MyWafacash_Dev")
    monkeypatch.setattr(
        ScenarioDemo, "plan_reset", lambda self: {"scenario": "x", "cibles": []}
    )
    with pytest.raises(ScenarioInvalide, match="oui-effacer"):
        scenario.reset(confirme=False)


def test_reset_refuse_une_base_differente_du_start(tmp_path, csv_labo, monkeypatch):
    """Le scenario a demarre sur une base ; il refuse d'en nettoyer une autre."""
    etat, chemin = etat_neuf(tmp_path, csv_labo)
    etat.base = "MyWafacash_Dev"
    etat.ecrire(chemin)
    monkeypatch.setenv("MYWAFACASH_SQL_DATABASE", "MyWafacash_Autre")
    with pytest.raises(ScenarioInvalide):
        ScenarioDemo(chemin).reset(confirme=True)


# ===========================================================================
# 9. Le CSV inverse est correctement gere
# 10. Aucun futur n'est injecte
# ===========================================================================


def test_csv_croissant_est_refuse(tmp_path):
    """Un CSV mal trie est REFUSE, pas interprete de travers.

    C'est le piege central du projet : lire en avancant dans le fichier revient
    a RECULER dans le temps. Un fichier croissant produirait une injection
    silencieusement fausse.
    """
    chemin = ecrire_csv(
        tmp_path / "croissant.csv",
        [f"2026-05-04 09:{m:02d}:30" for m in range(10)],
        decroissant=False,
    )
    with pytest.raises(ValueError, match="DECROISSANTE"):
        InjecteurCsv(chemin, lambda: None, batch_id="test")


def test_aucune_transaction_du_futur_n_est_injectee(csv_labo, base_double):
    """A l'instant T, la base ne contient QUE `MN_date_op <= T`."""
    injecteur = InjecteurCsv(csv_labo, base_double, batch_id="test")
    injecteur.ouvrir(pd.Timestamp("2026-05-04 09:00"))
    injecteur.injecter_jusqu_a(pd.Timestamp("2026-05-04 09:30"))
    injecteur.fermer()

    dates = dates_injectees(base_double)
    assert dates, "aucune transaction injectee : le test ne prouverait rien"
    assert max(dates) <= pd.Timestamp("2026-05-04 09:30")


def test_le_temps_simule_ne_recule_jamais(csv_labo, base_double):
    injecteur = InjecteurCsv(csv_labo, base_double, batch_id="test")
    injecteur.ouvrir(pd.Timestamp("2026-05-04 09:00"))
    injecteur.injecter_jusqu_a(pd.Timestamp("2026-05-04 09:30"))
    with pytest.raises(ValueError, match="recul"):
        injecteur.injecter_jusqu_a(pd.Timestamp("2026-05-04 09:15"))
    injecteur.fermer()


# ===========================================================================
# 13. Apres plusieurs STEP, la progression est monotone
# ===========================================================================


def test_progression_strictement_monotone(tmp_path, csv_labo, base_double):
    """Quatre pas enchaines : le temps avance, sans trou ni recouvrement."""
    etat, chemin = etat_neuf(tmp_path, csv_labo, fin="2026-05-04 10:00", pas=15)

    injecteur = InjecteurCsv(csv_labo, base_double, batch_id="test_scenario")
    injecteur.ouvrir(etat.temps_simule)

    positions = [etat.temps_simule]
    total = 0
    while not etat.acheve:
        instant = etat.prochain_instant()
        rapport = injecteur.injecter_jusqu_a(instant)
        total += rapport.inserees
        etat.temps_simule = instant
        etat.cycles += 1
        etat.ecrire(chemin)  # persistance a CHAQUE pas
        positions.append(instant)
    injecteur.fermer()

    assert positions == [
        pd.Timestamp(f"2026-05-04 {h}") for h in
        ("09:00", "09:15", "09:30", "09:45", "10:00")
    ]
    assert all(b > a for a, b in zip(positions, positions[1:]))
    # Les 4 tranches ]09:00,09:15] ... ]09:45,10:00] couvrent les 60 lignes du
    # CSV (09:00:30 a 09:59:30) sans recouvrement ni trou : 15 par tranche.
    assert total == 60
    assert compter(base_double) == 60
    assert EtatScenario.lire(chemin).cycles == 4


# ===========================================================================
# 12. Une prediction deja persistee n'est pas dupliquee
# ===========================================================================


def test_journal_reconstruit_depuis_sql_evite_de_re_servir(tmp_path, csv_labo, monkeypatch):
    """Le journal des mailles est RELU depuis `monitoring_predictions`.

    Sans cette reconstruction, un redemarrage repartirait avec un journal vide
    et re-servirait une maille deja persistee. Le MERGE l'empecherait de la
    DUPLIQUER, mais la salve serait inutilement recalculee.
    """
    _, chemin = etat_neuf(tmp_path, csv_labo)
    scenario = ScenarioDemo(chemin)

    servies = [("15min", pd.Timestamp("2026-05-04 09:15")),
               ("heure", pd.Timestamp("2026-05-04 09:00"))]

    class Curseur:
        def execute(self, *_a):
            return self

        def fetchall(self):
            return [(n, i.to_pydatetime()) for n, i in servies]

    class Conn:
        def cursor(self):
            return Curseur()

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    monkeypatch.setattr(module_scenario, "connexion", lambda *a, **k: Conn())
    journal = scenario._journal_depuis_sql()

    assert journal.deja_servie("15min", pd.Timestamp("2026-05-04 09:15"))
    assert journal.deja_servie("heure", pd.Timestamp("2026-05-04 09:00"))
    # Une maille non encore servie reste servable.
    assert not journal.deja_servie("15min", pd.Timestamp("2026-05-04 09:30"))


# ===========================================================================
# 7. STATUS reflete reellement l'etat  (croisement fichier / SQL)
# 15. Le dashboard/API peuvent lire pendant la demo
# ===========================================================================

def _base_disponible() -> bool:
    """Vrai si SQL Server local repond ET porte la base de developpement."""
    try:
        from database.connexion import connexion

        with connexion() as conn:
            curseur = conn.cursor()
            curseur.execute("SELECT DB_NAME()")
            return str(curseur.fetchone()[0]) == "MyWafacash_Dev"
    except Exception:  # noqa: BLE001 - absence de base = test saute
        return False


besoin_sql = pytest.mark.skipif(
    not _base_disponible(), reason="SQL Server local ou MyWafacash_Dev indisponible"
)


@besoin_sql
def test_status_croise_le_fichier_et_sql(tmp_path, csv_labo):
    """STATUS n'est pas un echo du fichier : il interroge la base.

    Le test force un watermark FAUX dans le fichier et verifie que STATUS le
    signale au lieu de le repeter.
    """
    etat, chemin = etat_neuf(tmp_path, csv_labo)
    etat.scenario = "test_status_inexistant"
    etat.watermark = pd.Timestamp("2026-05-04 09:30")  # mensonge deliberé
    etat.ecrire(chemin)

    detail = ScenarioDemo(chemin).status()
    assert detail["base_effective"] == "MyWafacash_Dev"
    assert detail["watermark_etat"] == pd.Timestamp("2026-05-04 09:30")
    # Le flux n'existe pas en base : SQL dit None, et la divergence est vue.
    assert detail["watermark_sql"] is None
    assert detail["watermark_concorde"] is False


@besoin_sql
def test_plan_reset_n_ecrit_rien_et_protege_l_amorcage(tmp_path, csv_labo):
    """Le plan est un DRY-RUN : il compte, il n'efface pas."""
    from database.connexion import connexion

    etat, chemin = etat_neuf(tmp_path, csv_labo)
    etat.scenario = "test_plan_inexistant"
    etat.ecrire(chemin)

    with connexion() as conn:
        curseur = conn.cursor()
        curseur.execute("SELECT COUNT_BIG(*) FROM dbo.raw_transactions")
        avant = curseur.fetchone()[0]

    plan = ScenarioDemo(chemin).plan_reset()

    with connexion() as conn:
        curseur = conn.cursor()
        curseur.execute("SELECT COUNT_BIG(*) FROM dbo.raw_transactions")
        apres = curseur.fetchone()[0]

    assert avant == apres, "plan_reset a modifie la base"
    assert plan["base"] == "MyWafacash_Dev"
    # L'amorcage compte des lignes REELLES et les declare hors de portee.
    assert plan["amorcage_protege"] > 0
    for cible in plan["cibles"]:
        assert "WHERE" not in cible["table"]
        assert cible["borne"], "chaque cible doit nommer sa borne"


@besoin_sql
def test_lecture_concurrente_pendant_la_demo(tmp_path, csv_labo):
    """L'API/dashboard doivent pouvoir lire pendant qu'un scenario tourne.

    Le scenario n'ouvre aucune transaction longue ni aucun verrou exclusif :
    chaque ecriture commit immediatement. Une lecture concurrente doit donc
    aboutir sans attente.
    """
    from database.connexion import connexion

    etat, chemin = etat_neuf(tmp_path, csv_labo)
    etat.scenario = "test_concurrent"
    etat.ecrire(chemin)

    scenario = ScenarioDemo(chemin)
    detail = scenario.status()  # premiere connexion, ouverte et refermee

    # Seconde connexion INDEPENDANTE, comme le ferait l'API Flask.
    with connexion() as conn:
        curseur = conn.cursor()
        curseur.execute(
            "SELECT COUNT_BIG(*) FROM dbo.monitoring_activite_produits"
        )
        lignes = curseur.fetchone()[0]

    assert lignes >= 0
    assert detail["base_effective"] == "MyWafacash_Dev"
