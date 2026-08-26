"""Densification de la grille a la LECTURE (etape P9-3c).

Ce que cette etape prouve
-------------------------
`monitoring_activite_produits` est SPARSE : le batch n'y ecrit que la ou il a
compte quelque chose. Une heure creuse n'y laisse aucune ligne, et le dashboard
recevait jusqu'ici une serie a trous dont il ne pouvait pas dire si le creneau
manquant valait zero ou n'etait pas encore calcule.

L'API rend desormais la grille complete de la journee — 96 / 24 / 1 points — en
tranchant chaque absence par le WATERMARK du batch, et par lui seul :

    ligne presente                    -> sa valeur exacte, un vrai `0` compris
    absente + heure_fin <= watermark  -> `0`    (absence MESUREE)
    absente + heure_fin >  watermark  -> `null` (absence IGNOREE)

Ce que cette etape ne fait PAS, et que plusieurs tests ici verrouillent : ecrire
en base, fabriquer une prevision, ou combler un trou par `fillna(0)`.
"""

from __future__ import annotations

import datetime as dt
import json

import pytest

from src.api.app import creer_app
from src.api.service_activite import bornes_slot, construire_activite, grille_slots
from tests.double_lecture_api import (
    BaseDouble,
    bornes_15min,
    ligne_prevision,
    ligne_reel,
)

LUNDI = dt.date(2026, 7, 13)
P_15MIN = 10  # CMI TO WALLET       -> lgbm_15min
P_HEURE = 43  # resiliation          -> lgbm_heure
P_MM56 = 28  # Retour Cash Express  -> mm56, maille jour

FLUX = "flux_test"
#: Instant courant tres posterieur a la journee testee : l'horloge ne masque
#: aucun creneau, et c'est donc bien le WATERMARK qui tranche partout.
TARD = dt.datetime(2026, 7, 20, 12, 0)


def etat(watermark, flux=FLUX):
    return {"flux": flux, "watermark_date_op": watermark, "maj_le": TARD}


@pytest.fixture(autouse=True)
def _flux_de_test(monkeypatch):
    monkeypatch.setenv("MYWAFACASH_BATCH_FLUX", FLUX)


def _serie(base, produit=P_15MIN, date=LUNDI, maintenant=TARD):
    return construire_activite(
        produit, date, maintenant=maintenant, fabrique_connexion=base.fabrique()
    )["series"]


def _par_slot(series):
    return {p["plage_horaire_id"]: p for p in series}


# ---------------------------------------------------------------------------
# 1 a 3 : cardinalite de la grille, par maille
# ---------------------------------------------------------------------------


def test_01_96_creneaux_pour_une_journee_15min():
    """Une seule ligne en base, 96 points rendus."""
    base = BaseDouble(
        reel=[ligne_reel(P_15MIN, LUNDI, 33, 5)], etat_batch=[etat(TARD)]
    )
    series = _serie(base)
    assert len(series) == 96
    assert [p["plage_horaire_id"] for p in series] == list(range(1, 97))


def test_02_24_creneaux_pour_une_journee_heure():
    base = BaseDouble(
        reel=[ligne_reel(P_HEURE, LUNDI, 9, 7, niveau="heure")],
        etat_batch=[etat(TARD)],
    )
    series = _serie(base, produit=P_HEURE)
    assert len(series) == 24
    assert [p["plage_horaire_id"] for p in series] == list(range(1, 25))


def test_03_un_seul_point_pour_une_journee_jour():
    """Contrat section 10 : pas de faux creneaux 1..96 a la maille jour."""
    base = BaseDouble(
        reel=[ligne_reel(P_MM56, LUNDI, None, 4, niveau="jour")],
        etat_batch=[etat(TARD)],
    )
    series = _serie(base, produit=P_MM56)
    assert len(series) == 1
    point = series[0]
    assert point["plage_horaire_id"] is None
    assert point["heure_debut"] is None and point["heure_fin"] is None
    assert point["reel"] == 4


def test_03b_grille_slots_est_la_cardinalite_du_batch():
    """La grille n'est pas redite dans l'API : elle vient du module qui ECRIT."""
    from src.data.batch_agregation import SLOTS_PAR_NIVEAU

    assert len(grille_slots("15min")) == SLOTS_PAR_NIVEAU["15min"] == 96
    assert len(grille_slots("heure")) == SLOTS_PAR_NIVEAU["heure"] == 24
    assert grille_slots("jour") == [None]


# ---------------------------------------------------------------------------
# 4 a 9 : les cas A a F de la demande
# ---------------------------------------------------------------------------


def test_04_cas_A_trou_traite_devient_zero():
    """08:00 -> 5, 08:15 -> 3, 08:30 absent, watermark 08:45 : 08:30 vaut 0."""
    base = BaseDouble(
        reel=[ligne_reel(P_15MIN, LUNDI, 33, 5), ligne_reel(P_15MIN, LUNDI, 34, 3)],
        etat_batch=[etat(dt.datetime(2026, 7, 13, 8, 45))],
    )
    points = _par_slot(_serie(base))
    assert points[33]["reel"] == 5
    assert points[34]["reel"] == 3
    assert points[35]["reel"] == 0  # [08:30, 08:45[
    assert points[35]["traite_par_batch"] is True


def test_05_cas_B_trou_non_traite_reste_null():
    """Meme donnee, watermark 08:15 : le creneau 08:30 n'est pas encore calcule."""
    base = BaseDouble(
        reel=[ligne_reel(P_15MIN, LUNDI, 33, 5), ligne_reel(P_15MIN, LUNDI, 34, 3)],
        etat_batch=[etat(dt.datetime(2026, 7, 13, 8, 15))],
    )
    points = _par_slot(_serie(base))
    assert points[33]["reel"] == 5
    assert points[34]["reel"] == 3
    assert points[35]["reel"] is None
    assert points[35]["traite_par_batch"] is False


def test_06_cas_C_vrai_zero_sql_conserve():
    """Un `0` ECRIT reste `0` et n'est jamais retourne en `null`, meme quand le
    watermark ne couvre pas encore sa periode."""
    base = BaseDouble(
        reel=[ligne_reel(P_15MIN, LUNDI, 40, 0)],
        etat_batch=[etat(dt.datetime(2026, 7, 13, 0, 0))],
    )
    point = _par_slot(_serie(base))[40]
    assert point["reel"] == 0
    assert point["traite_par_batch"] is False


def test_07_cas_D_prediction_sans_reel_sur_periode_future():
    """Le futur porte sa prevision et AUCUN reel, ni stocke ni fabrique."""
    base = BaseDouble(
        previsions=[ligne_prevision(P_15MIN, LUNDI, 60, 12.5)],
        etat_batch=[etat(dt.datetime(2026, 7, 13, 8, 0))],
    )
    # Instant courant place AVANT le creneau 60 ([14:45, 15:00[).
    points = _par_slot(_serie(base, maintenant=dt.datetime(2026, 7, 13, 9, 0)))
    point = points[60]
    assert point["reel"] is None
    assert point["prediction"] == 12.5
    assert point["disponibilite_reel"] == "futur"


def test_07b_cas_D_le_futur_prime_sur_le_watermark():
    """Garde-fou : un watermark aberrant, place dans le futur de l'horloge, ne
    doit pas fabriquer un `0` sur un creneau non encore advenu."""
    base = BaseDouble(etat_batch=[etat(dt.datetime(2026, 7, 13, 23, 59))])
    points = _par_slot(_serie(base, maintenant=dt.datetime(2026, 7, 13, 9, 0)))
    assert points[60]["disponibilite_reel"] == "futur"
    assert points[60]["reel"] is None


def test_08_cas_E_absent_des_deux_tables_mais_traite():
    base = BaseDouble(etat_batch=[etat(TARD)])
    point = _par_slot(_serie(base))[50]
    assert point["reel"] == 0
    assert point["prediction"] is None
    assert point["statut"] is None


def test_09_cas_F_absent_des_deux_tables_et_non_traite():
    base = BaseDouble(etat_batch=[etat(dt.datetime(2026, 7, 13, 8, 0))])
    point = _par_slot(_serie(base))[50]
    assert point["reel"] is None
    assert point["prediction"] is None


# ---------------------------------------------------------------------------
# 10 a 12 : trous INTERNES, et le zero qui depend du watermark
# ---------------------------------------------------------------------------


def test_10_trou_interne_comble_selon_le_watermark():
    """L'exemple de l'etape 5 : 08:00 -> 5, 08:15 -> 3, 08:45 -> 7, trou en
    08:30 comble a 0 parce que le batch a couvert la periode."""
    base = BaseDouble(
        reel=[
            ligne_reel(P_15MIN, LUNDI, 33, 5),
            ligne_reel(P_15MIN, LUNDI, 34, 3),
            ligne_reel(P_15MIN, LUNDI, 36, 7),
        ],
        etat_batch=[etat(dt.datetime(2026, 7, 13, 9, 0))],
    )
    points = _par_slot(_serie(base))
    assert [points[s]["reel"] for s in (33, 34, 35, 36)] == [5, 3, 0, 7]


def test_11_le_zero_n_est_pas_un_fillna_la_frontiere_suit_le_watermark():
    """Le meme trou vaut `0` ou `null` selon le SEUL watermark. Un `fillna(0)`
    donnerait la meme reponse dans les deux cas : c'est ce qui est exclu ici."""
    lignes = [ligne_reel(P_15MIN, LUNDI, 33, 5)]
    marque = dt.datetime(2026, 7, 13, 10, 0)  # fin du creneau 40 = 10:00
    points = _par_slot(_serie(BaseDouble(reel=lignes, etat_batch=[etat(marque)])))
    assert points[40]["reel"] == 0  # [09:45, 10:00[ : fin == watermark
    assert points[41]["reel"] is None  # [10:00, 10:15[ : au-dela
    # Et la frontiere se deplace avec le watermark, sans que la donnee change.
    plus_tard = dt.datetime(2026, 7, 13, 10, 15)
    points2 = _par_slot(_serie(BaseDouble(reel=lignes, etat_batch=[etat(plus_tard)])))
    assert points2[41]["reel"] == 0


def test_12_sans_watermark_aucun_zero_n_est_fabrique():
    """Flux inconnu : rien n'est affirme traite, donc toute absence reste `null`."""
    base = BaseDouble(reel=[ligne_reel(P_15MIN, LUNDI, 33, 5)])
    series = _serie(base)
    assert len(series) == 96
    points = _par_slot(series)
    assert points[33]["reel"] == 5
    assert all(p["reel"] is None for p in series if p["plage_horaire_id"] != 33)
    assert all(p["traite_par_batch"] is False for p in series)


def test_12b_maille_heure_meme_regle():
    base = BaseDouble(
        reel=[ligne_reel(P_HEURE, LUNDI, 8, 11, niveau="heure")],
        etat_batch=[etat(dt.datetime(2026, 7, 13, 10, 0))],
    )
    points = _par_slot(_serie(base, produit=P_HEURE))
    assert points[8]["reel"] == 11  # [07:00, 08:00[ : valeur ecrite
    assert points[9]["reel"] == 0  # [08:00, 09:00[ : traite, rien compte
    assert points[10]["reel"] == 0  # [09:00, 10:00[ : fin == watermark
    assert points[11]["reel"] is None  # [10:00, 11:00[ : partiel


def test_12c_maille_jour_absente_et_traitee():
    """La journee entiere sans ligne : `0` si le lendemain minuit est couvert."""
    base = BaseDouble(etat_batch=[etat(dt.datetime(2026, 7, 14, 0, 0))])
    series = _serie(base, produit=P_MM56)
    assert len(series) == 1 and series[0]["reel"] == 0
    base2 = BaseDouble(etat_batch=[etat(dt.datetime(2026, 7, 13, 23, 59))])
    assert _serie(base2, produit=P_MM56)[0]["reel"] is None


# ---------------------------------------------------------------------------
# 13 a 16 : ce qui ne doit PAS bouger
# ---------------------------------------------------------------------------


def test_13_aucune_prediction_n_est_inventee():
    """95 creneaux combles, une seule prevision : les 95 autres restent `null`,
    statut `null`, message `null`."""
    base = BaseDouble(
        previsions=[ligne_prevision(P_15MIN, LUNDI, 33, 4.25)],
        etat_batch=[etat(TARD)],
    )
    series = _serie(base)
    prevues = [p for p in series if p["prediction"] is not None]
    assert len(prevues) == 1 and prevues[0]["plage_horaire_id"] == 33
    assert prevues[0]["prediction"] == 4.25  # recopiee sans arrondi
    autres = [p for p in series if p["plage_horaire_id"] != 33]
    assert all(p["prediction"] is None for p in autres)
    assert all(p["statut"] is None and p["message"] is None for p in autres)


def test_14_bornes_fabriquees_identiques_a_celles_du_batch():
    """Un creneau fabrique porte exactement les bornes que le batch aurait
    ecrites — verifiees contre la formule independante du double de test."""
    base = BaseDouble(etat_batch=[etat(TARD)])
    points = _par_slot(_serie(base))
    for slot in (1, 33, 35, 96):
        debut, fin = bornes_15min(LUNDI, slot)
        assert points[slot]["heure_debut"] == debut.isoformat()
        assert points[slot]["heure_fin"] == fin.isoformat()
    assert bornes_slot(1, LUNDI, "15min")[0] == dt.datetime.combine(LUNDI, dt.time.min)


def test_15_bornes_stockees_priment_sur_les_bornes_fabriquees():
    """Si une ligne existe, ses bornes ECRITES sont rendues telles quelles."""
    ligne = ligne_reel(P_15MIN, LUNDI, 33, 5)
    base = BaseDouble(reel=[ligne], etat_batch=[etat(TARD)])
    point = _par_slot(_serie(base))[33]
    assert point["heure_debut"] == ligne["heure_debut"].isoformat()
    assert point["heure_fin"] == ligne["heure_fin"].isoformat()


def test_16_aucun_futur_n_est_utilise_ni_comble():
    """A 09:00, les creneaux posterieurs restent `futur` et sans reel, quel que
    soit le nombre de points ajoutes par la densification."""
    base = BaseDouble(etat_batch=[etat(dt.datetime(2026, 7, 13, 9, 0))])
    series = _serie(base, maintenant=dt.datetime(2026, 7, 13, 9, 0))
    futurs = [p for p in series if p["disponibilite_reel"] == "futur"]
    assert futurs, "la journee doit comporter des creneaux futurs a 09:00"
    assert all(p["reel"] is None for p in futurs)
    # 09:00 exactement : les 36 creneaux de [00:00, 09:00[ sont couverts.
    assert sum(1 for p in series if p["reel"] == 0) == 36


# ---------------------------------------------------------------------------
# 17 a 20 : lecture seule, contrat, exposition HTTP
# ---------------------------------------------------------------------------


def test_17_aucune_ecriture_sql():
    """Le double leve sur tout verbe d'ecriture ; on verifie en plus que le SQL
    emis reste des SELECT bornes, densification comprise."""
    base = BaseDouble(reel=[ligne_reel(P_15MIN, LUNDI, 33, 5)], etat_batch=[etat(TARD)])
    _serie(base)
    assert base.sql_emis, "aucune requete emise"
    for sql, _ in base.sql_emis:
        assert " ".join(sql.split()).upper().startswith("SELECT")


def test_18_tables_sql_strictement_inchangees():
    """La densification est une transformation de PRESENTATION : la table reste
    sparse, et aucune DDL ni ecriture n'apparait dans la couche API."""
    import pathlib

    for chemin in ("src/api/service_activite.py", "src/api/lecture_dashboard.py"):
        source = pathlib.Path(chemin).read_text(encoding="utf-8", errors="replace")
        majuscule = source.upper()
        for verbe in ("INSERT INTO", "UPDATE ", "DELETE FROM", "MERGE ", "CREATE TABLE"):
            assert verbe not in majuscule, f"{verbe!r} present dans {chemin}"

    # Le contenu de la base double est INTACT apres la lecture : la
    # densification n'a rien ajoute a la table, seulement a la reponse.
    base = BaseDouble(reel=[ligne_reel(P_15MIN, LUNDI, 33, 5)], etat_batch=[etat(TARD)])
    avant = json.dumps(base.reel, default=str)
    series = _serie(base)
    assert len(series) == 96
    assert json.dumps(base.reel, default=str) == avant
    assert len(base.reel) == 1


def test_19_contrat_json_inchange_champs_identiques():
    """Aucun champ supprime ni renomme : le dashboard P9-3 recoit la meme forme,
    avec davantage de points."""
    base = BaseDouble(
        reel=[ligne_reel(P_15MIN, LUNDI, 33, 5)],
        previsions=[ligne_prevision(P_15MIN, LUNDI, 33, 5.5)],
        etat_batch=[etat(TARD)],
    )
    attendus = {
        "plage_horaire_id",
        "heure_debut",
        "heure_fin",
        "disponibilite_reel",
        "traite_par_batch",
        "reel",
        "prediction",
        "statut",
        "message",
        "profil",
    }
    for point in _serie(base):
        assert set(point) == attendus


def test_20_route_http_rend_la_grille_complete():
    base = BaseDouble(reel=[ligne_reel(P_15MIN, LUNDI, 33, 5)], etat_batch=[etat(TARD)])
    app = creer_app(fabrique_connexion=base.fabrique())
    reponse = app.test_client().get(
        f"/api/activite?produit_id={P_15MIN}&date={LUNDI.isoformat()}"
    )
    assert reponse.status_code == 200
    corps = reponse.get_json()
    assert len(corps["series"]) == 96
    # `null` et `0` restent distincts dans le JSON serialise.
    brut = reponse.get_data(as_text=True)
    assert '"reel": 0' in brut or '"reel":0' in brut
