"""Le watermark du batch expose a l'API (etape P9-3b).

Ce que cette etape prouve — et ce qu'elle ne prouve PAS
-------------------------------------------------------
Elle rend disponible a l'API la borne temporelle REELLEMENT traitee par le
batch, et rien de plus. La densification (96 / 24 creneaux, series multi-jours)
n'est pas commencee : aucun test ici ne fabrique de creneau absent.

Le point defendu est une DISTINCTION, celle que `datetime.now()` ne peut pas
faire :

    periode close a l'horloge  +  traitee par le batch  +  aucune ligne
        -> l'absence est une MESURE  (le futur `reel = 0`)
    periode close a l'horloge  +  NON traitee
        -> l'absence est une IGNORANCE  (`reel = null`)

Les deux notions sont portees par deux champs distincts et jamais fusionnees :
`disponibilite_reel` (horloge) et `traite_par_batch` (donnee).
"""

from __future__ import annotations

import datetime as dt

import pytest

from src.api import lecture_dashboard
from src.api.app import creer_app
from src.api.service_activite import (
    DISPO_CLOSE,
    bornes_periode,
    construire_activite,
    est_traitee,
    watermark_batch,
)
from tests.double_lecture_api import BaseDouble, ligne_reel

LUNDI = dt.date(2026, 7, 13)
P_15MIN = 10  # CMI TO WALLET -> lgbm_15min
P_HEURE = 43  # resiliation   -> lgbm_heure
P_MM56 = 28  # Retour Cash Express -> mm56, maille jour

FLUX = "flux_test"
WM_0830 = dt.datetime(2026, 7, 13, 8, 30)


def etat(watermark, flux=FLUX):
    return {
        "flux": flux,
        "watermark_date_op": watermark,
        "maj_le": dt.datetime(2026, 7, 13, 9, 0),
    }


def _bornes(slot):
    ligne = ligne_reel(P_15MIN, LUNDI, slot, 0)
    return ligne["heure_debut"], ligne["heure_fin"]


def creneau(corps, slot):
    """Le point de `series` portant ce `plage_horaire_id`.

    Depuis P9-3c, `series` couvre la grille complete de la journee : la position
    d'un creneau n'est plus celle de sa ligne en base, et les tests s'adressent
    au slot qu'ils ont fabrique.
    """
    points = [p for p in corps["series"] if p["plage_horaire_id"] == slot]
    assert len(points) == 1, f"slot {slot!r} : {len(points)} point(s) dans series"
    return points[0]


@pytest.fixture(autouse=True)
def _flux_de_test(monkeypatch):
    """Le flux interroge est un parametre, pas une constante figee dans le code."""
    monkeypatch.setenv("MYWAFACASH_BATCH_FLUX", FLUX)


# ---------------------------------------------------------------------------
# 1 : le watermark est recupere depuis batch_agregation_etat
# ---------------------------------------------------------------------------


def test_01_watermark_recupere():
    base = BaseDouble(etat_batch=[etat(WM_0830)])
    assert watermark_batch(fabrique_connexion=base.fabrique()) == WM_0830


def test_01b_flux_inconnu_rend_none_sans_defaut_fabrique():
    base = BaseDouble(etat_batch=[etat(WM_0830, flux="un_autre")])
    assert watermark_batch(fabrique_connexion=base.fabrique()) is None


def test_01c_flux_declare_mais_rien_traite_rend_none():
    """`watermark_date_op = NULL` n'est pas remplace par l'horloge."""
    base = BaseDouble(etat_batch=[etat(None)])
    assert watermark_batch(fabrique_connexion=base.fabrique()) is None


def test_01d_flux_lu_depuis_l_environnement(monkeypatch):
    monkeypatch.setenv("MYWAFACASH_BATCH_FLUX", "production")
    base = BaseDouble(etat_batch=[etat(WM_0830, flux="production")])
    assert watermark_batch(fabrique_connexion=base.fabrique()) == WM_0830


# ---------------------------------------------------------------------------
# 2 a 4 : la bonne valeur a chaque maille — le critere est `heure_fin`
# ---------------------------------------------------------------------------
#
# Cas cardinal de l'audit : l'etat REEL du flux `demo_p8_6a` porte un watermark
# a 09:10 alors que le creneau 15min [09:00, 09:15[ et le creneau horaire
# [09:00, 10:00[ sont tous deux ECRITS en base — donc partiels. Les declarer
# traites sur la foi de leur presence figerait un comptage incomplet.


@pytest.mark.parametrize(
    "slot, attendu",
    [
        (33, True),  # [08:00, 08:15[ -> fin 08:15 <= 08:30
        (34, True),  # [08:15, 08:30[ -> fin 08:30 <= 08:30, borne INCLUSE
        (35, False),  # [08:30, 08:45[ -> fin 08:45 >  08:30
        (36, False),  # [08:45, 09:00[
    ],
)
def test_02_valeur_pour_15min(slot, attendu):
    assert est_traitee(*_bornes(slot), LUNDI, "15min", WM_0830) is attendu


@pytest.mark.parametrize(
    "slot, attendu",
    [
        (8, True),  # [07:00, 08:00[ -> fin 08:00 <= 08:30
        (9, False),  # [08:00, 09:00[ -> fin 09:00 >  08:30 : PARTIEL
    ],
)
def test_03_valeur_pour_heure(slot, attendu):
    """Un creneau horaire ecrit mais a cheval sur le watermark n'est pas traite."""
    ligne = ligne_reel(P_HEURE, LUNDI, slot, 1, niveau="heure")
    assert (
        est_traitee(ligne["heure_debut"], ligne["heure_fin"], LUNDI, "heure", WM_0830)
        is attendu
    )


def test_04_valeur_pour_jour():
    """La journee du watermark est EN COURS de traitement, la veille est finie."""
    assert est_traitee(None, None, LUNDI, "jour", WM_0830) is False
    veille = LUNDI - dt.timedelta(days=1)
    assert est_traitee(None, None, veille, "jour", WM_0830) is True
    # Bornes exactes : minuit du lendemain suffit, et pas une seconde de moins.
    assert est_traitee(None, None, LUNDI, "jour", dt.datetime(2026, 7, 14, 0, 0)) is True
    assert (
        est_traitee(None, None, LUNDI, "jour", dt.datetime(2026, 7, 13, 23, 59, 59))
        is False
    )


def test_04b_bornes_periode_identiques_a_celles_de_disponibilite():
    """Les deux notions reposent sur les MEMES bornes, pas sur deux calculs."""
    assert bornes_periode(*_bornes(33), LUNDI, "15min") == (
        dt.datetime(2026, 7, 13, 8, 0),
        dt.datetime(2026, 7, 13, 8, 15),
    )
    assert bornes_periode(None, None, LUNDI, "jour") == (
        dt.datetime(2026, 7, 13, 0, 0),
        dt.datetime(2026, 7, 14, 0, 0),
    )


# ---------------------------------------------------------------------------
# 5 : la cloture ne se decide pas sur la seule horloge
# ---------------------------------------------------------------------------


def test_05_horloge_seule_ne_decide_pas_du_traitement():
    """Meme creneau, meme horloge, deux watermarks : deux verdicts.

    Preuve directe que `traite_par_batch` ne se deduit pas de `datetime.now()`.
    Le creneau est clos a l'horloge dans les DEUX cas.
    """
    maintenant = dt.datetime(2026, 7, 13, 12, 0)  # largement apres : clos
    for wm, attendu in (
        (dt.datetime(2026, 7, 13, 8, 30), True),
        (dt.datetime(2026, 7, 13, 7, 0), False),
    ):
        base = BaseDouble(
            reel=[ligne_reel(P_15MIN, LUNDI, 33, 5)], etat_batch=[etat(wm)]
        )
        corps = construire_activite(
            P_15MIN, LUNDI, maintenant=maintenant, fabrique_connexion=base.fabrique()
        )
        point = creneau(corps, 33)
        assert point["disponibilite_reel"] == DISPO_CLOSE
        assert point["traite_par_batch"] is attendu


def test_05b_batch_en_retard_periode_close_mais_non_traitee():
    """Le cas metier vise : close a l'horloge, pas encore arrivee en donnee."""
    base = BaseDouble(
        reel=[ligne_reel(P_15MIN, LUNDI, 33, 5)],
        etat_batch=[etat(dt.datetime(2026, 7, 13, 7, 0))],
    )
    corps = construire_activite(
        P_15MIN,
        LUNDI,
        maintenant=dt.datetime(2026, 7, 13, 18, 0),
        fabrique_connexion=base.fabrique(),
    )
    assert creneau(corps, 33)["disponibilite_reel"] == DISPO_CLOSE
    assert creneau(corps, 33)["traite_par_batch"] is False


def test_05c_watermark_absent_rien_n_est_affirme_traite():
    base = BaseDouble(reel=[ligne_reel(P_15MIN, LUNDI, 33, 5)])
    corps = construire_activite(
        P_15MIN,
        LUNDI,
        maintenant=dt.datetime(2026, 7, 13, 18, 0),
        fabrique_connexion=base.fabrique(),
    )
    assert corps["contexte"]["batch"]["watermark"] is None
    assert creneau(corps, 33)["traite_par_batch"] is False


# ---------------------------------------------------------------------------
# 6 et 7 : avant le watermark = traite, apres = pas traite
# ---------------------------------------------------------------------------


def test_06_periode_avant_le_watermark_est_traitee():
    assert est_traitee(*_bornes(33), LUNDI, "15min", WM_0830) is True


def test_07_periode_apres_le_watermark_ne_l_est_pas():
    assert est_traitee(*_bornes(40), LUNDI, "15min", WM_0830) is False


# ---------------------------------------------------------------------------
# 8 : aucun futur n'est declare traite
# ---------------------------------------------------------------------------


def test_08_aucun_futur_n_est_traite():
    """Un watermark ne legitime aucun creneau posterieur a lui-meme.

    Verifie sur les 96 creneaux : la frontiere est unique et monotone.
    """
    traites = [
        slot
        for slot in range(1, 97)
        if est_traitee(*_bornes(slot), LUNDI, "15min", WM_0830)
    ]
    assert traites == list(range(1, 35))  # jusqu'a [08:15, 08:30[ inclus


# ---------------------------------------------------------------------------
# 9 et 10 : lecture seule stricte, tables inchangees
# ---------------------------------------------------------------------------


def test_09_aucune_ecriture_sql():
    """Journal du SQL reellement emis, nouvelle requete d'etat comprise."""
    base = BaseDouble(
        reel=[ligne_reel(P_15MIN, LUNDI, 33, 5)], etat_batch=[etat(WM_0830)]
    )
    construire_activite(
        P_15MIN,
        LUNDI,
        maintenant=dt.datetime(2026, 7, 13, 12, 0),
        fabrique_connexion=base.fabrique(),
    )
    assert base.sql_emis, "aucun SQL emis : le test ne prouverait rien"
    assert any(
        "batch_agregation_etat" in sql for sql, _ in base.sql_emis
    ), "l'etat du batch n'a pas ete lu"
    for sql, _params in base.sql_emis:
        normalise = " ".join(sql.split()).upper()
        assert normalise.startswith("SELECT")
        for verbe in lecture_dashboard.VERBES_ECRITURE:
            assert f" {verbe} " not in f" {normalise} "


def test_09b_requete_d_etat_est_un_select_borne():
    """La nouvelle requete est bornee sur `flux` : aucune table rapatriee."""
    sql = " ".join(lecture_dashboard.SQL_WATERMARK_BATCH.split()).upper()
    assert sql.startswith("SELECT")
    assert "WHERE FLUX = ?" in sql
    for verbe in lecture_dashboard.VERBES_ECRITURE:
        assert f" {verbe} " not in f" {sql} "


def test_10_tables_sql_inchangees():
    """Aucune DDL ajoutee : la table d'etat preexiste (P8-2), et
    `monitoring_activite_produits` n'est pas touchee — elle reste SPARSE."""
    import pathlib

    ddl = pathlib.Path("database/sql/04_create_batch_agregation_etat.sql").read_text(
        encoding="utf-8", errors="replace"
    )
    assert "watermark_date_op" in ddl
    source = pathlib.Path("src/api/lecture_dashboard.py").read_text(
        encoding="utf-8", errors="replace"
    )
    assert "CREATE TABLE" not in source.upper()


# ---------------------------------------------------------------------------
# Exposition HTTP
# ---------------------------------------------------------------------------


def test_11_route_etat_batch():
    """Le contrat de la route, `architecture` comprise (ajoutee en D-3).

    Les deux cles historiques gardent leur nom et leur valeur : `architecture`
    dit seulement DE QUELLE table vient la borne. Sans configuration, elle vaut
    'historique' — c'est-a-dire le comportement d'avant D-3.
    """
    base = BaseDouble(etat_batch=[etat(WM_0830)])
    app = creer_app(fabrique_connexion=base.fabrique())
    app.config.update(TESTING=True)
    reponse = app.test_client().get("/api/etat-batch")
    assert reponse.status_code == 200
    assert reponse.get_json() == {
        "flux": FLUX,
        "watermark": "2026-07-13T08:30:00",
        "architecture": "historique",
    }


def test_11b_route_etat_batch_sans_watermark():
    app = creer_app(fabrique_connexion=BaseDouble().fabrique())
    app.config.update(TESTING=True)
    assert app.test_client().get("/api/etat-batch").get_json()["watermark"] is None


def test_12_contexte_porte_le_watermark():
    base = BaseDouble(
        reel=[ligne_reel(P_15MIN, LUNDI, 33, 5)], etat_batch=[etat(WM_0830)]
    )
    corps = construire_activite(
        P_15MIN,
        LUNDI,
        maintenant=dt.datetime(2026, 7, 13, 12, 0),
        fabrique_connexion=base.fabrique(),
    )
    # `genere_a` (horloge) et `batch.watermark` (donnee) sont DEUX champs.
    assert corps["contexte"]["genere_a"] == "2026-07-13T12:00:00"
    assert corps["contexte"]["batch"] == {
        "flux": FLUX,
        "watermark": "2026-07-13T08:30:00",
    }


def test_13_maille_jour_dans_la_reponse():
    base = BaseDouble(
        reel=[ligne_reel(P_MM56, LUNDI, None, 4, niveau="jour")],
        etat_batch=[etat(dt.datetime(2026, 7, 15, 3, 0))],
    )
    corps = construire_activite(
        P_MM56,
        LUNDI,
        maintenant=dt.datetime(2026, 7, 15, 12, 0),
        fabrique_connexion=base.fabrique(),
    )
    assert corps["series"][0]["traite_par_batch"] is True


# ---------------------------------------------------------------------------
# Justification du choix architectural, demontree et non affirmee
# ---------------------------------------------------------------------------


def test_14_source_activite_watermark_ne_distingue_pas_les_deux_cas():
    """Pourquoi l'API ne reutilise pas `source_activite.watermark`.

    Cette fonction se deduit du MAX(heure_debut) des lignes ECRITES. Deux etats
    du monde radicalement differents — « le batch s'est arrete a 08:30 » et
    « le batch est alle jusqu'a 18:00 mais plus aucune transaction apres 08:30 »
    — lui donnent la MEME valeur, parce qu'une periode sans transaction n'ecrit
    aucune ligne. C'est exactement la confusion que cette etape doit lever.
    """
    import pandas as pd

    from src.inference.source_activite import watermark as watermark_donnee

    lignes = pd.DataFrame([ligne_reel(P_15MIN, LUNDI, slot, 3) for slot in (32, 33, 34)])
    assert watermark_donnee(lignes, "15min") == pd.Timestamp("2026-07-13 08:30")

    # La MEME donnee ecrite, sous deux etats de batch differents : la borne
    # deduite des lignes est aveugle a la difference, celle de l'etat ne l'est pas.
    arrete_tot = BaseDouble(reel=lignes.to_dict("records"), etat_batch=[etat(WM_0830)])
    alle_loin = BaseDouble(
        reel=lignes.to_dict("records"),
        etat_batch=[etat(dt.datetime(2026, 7, 13, 18, 0))],
    )
    assert watermark_batch(fabrique_connexion=arrete_tot.fabrique()) != watermark_batch(
        fabrique_connexion=alle_loin.fabrique()
    )


def test_15_ancre_est_un_jour_donc_sans_resolution_intra_jour():
    """Pourquoi l'API ne reutilise pas non plus `source_activite.ancre`.

    `ancre` est un MAX(date_plage) : elle ne peut pas dater 08:30, donc ne peut
    pas trancher entre deux creneaux du meme jour — ce que l'etape exige.
    """
    import pandas as pd

    from src.inference.source_activite import SourceMemoire

    lignes = pd.DataFrame([ligne_reel(P_15MIN, LUNDI, slot, 3) for slot in (32, 34)])
    lignes["date_plage"] = pd.to_datetime(lignes["date_plage"])
    # `SourceMemoire` exige le format complet de la table source ; le helper de
    # l API ne construit que les colonnes que l API lit.
    lignes["date_creation"] = lignes["date_derniere_maj"]
    ancre = SourceMemoire(lignes).ancre(niveau="15min")
    assert ancre == pd.Timestamp("2026-07-13")
    assert ancre.time() == dt.time(0, 0)  # aucune information intra-journaliere
