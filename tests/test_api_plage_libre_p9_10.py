"""Selection LIBRE de la plage horaire (etape P9-10).

Ce que cette etape prouve
-------------------------
Jusqu'ici, `/api/creneau` designait son creneau cible d'UNE seule facon : le
watermark du batch. La date pouvait etre choisie, mais elle ne deplacait que le
JOUR — le rang du creneau restait celui du watermark, reporte sur la journee
demandee. Demander « le 13 juillet a 15:00 » etait donc impossible.

P9-10 ajoute la SECONDE dimension : `plage_horaire_id`. Les deux restent
independantes, et l'ancienne reste le defaut.

La propriete centrale n'est pas la nouvelle fonctionnalite, c'est sa
NON-REGRESSION : sans `plage_horaire_id`, la reponse doit etre identique a
celle d'avant l'etape, jusqu'au SQL emis. Elle est verifiee ici
structurellement (tests 01 et 02) et non par simple relecture du code.

Le second risque couvert est la CONFUSION D'INDEX. La convention est 1-base :
slot 1 = 00:00, slot 61 = 15:00-15:15, slot 96 = 23:45-00:00. Un decalage d'un
rang ne leve aucune erreur et ne se voit pas a l'ecran — il affiche simplement
le mauvais creneau. Les bornes sont donc verifiees explicitement, aux positions
ou une erreur de 1 se manifeste (premier, milieu, dernier).
"""

from __future__ import annotations

import datetime as dt

import pytest

from src.api.app import creer_app
from src.api.service_activite import (
    PlageInvalide,
    construire_creneau,
    valider_slot,
)
from tests.double_lecture_api import (
    BaseDouble,
    ligne_prevision,
    ligne_profil,
    ligne_reel,
)

#: 2026-07-13 est un LUNDI : c'est la date de l'exemple de la demande.
LUNDI = dt.date(2026, 7, 13)
WATERMARK = dt.datetime(2026, 7, 13, 12, 30)

P_15MIN = 10  # CMI TO WALLET       -> lgbm_15min
P_HEURE = 43  # resiliation         -> lgbm_heure
P_JOUR = 28   # Retour Cash Express -> mm56, maille jour

FLUX = "flux_test"

#: Rang du creneau que le WATERMARK designe a 12:30 (mode automatique).
SLOT_AUTO_15MIN = 51
#: Rang de 15:00-15:15, l'exemple de la demande. 15 h = 60 creneaux ecoules.
SLOT_15H = 61
#: Rang de 15:00-16:00 a la maille heure.
SLOT_15H_HEURE = 16


@pytest.fixture(autouse=True)
def _flux_de_test(monkeypatch):
    monkeypatch.setenv("MYWAFACASH_BATCH_FLUX", FLUX)


def _neuf_dates(date=LUNDI):
    """Les 8 occurrences precedentes du meme jour de semaine, puis le jour."""
    return [date - dt.timedelta(weeks=k) for k in range(8, 0, -1)] + [date]


def _base(produit, slot, niveau, watermark=WATERMARK, avec_prevision=True):
    """Une base ou les 9 dates portent une valeur AU SLOT DEMANDE."""
    reel = [
        ligne_reel(produit, jour, slot, 10 * (rang + 1), niveau=niveau)
        for rang, jour in enumerate(_neuf_dates())
    ]
    previsions = (
        [ligne_prevision(produit, LUNDI, slot, 611.84, niveau=niveau)]
        if avec_prevision
        else []
    )
    return BaseDouble(
        reel=reel,
        previsions=previsions,
        profils=[ligne_profil(produit, slot, jour_semaine=0, moyen=97.6, niveau=niveau)],
        etat_batch=[
            {"flux": FLUX, "watermark_date_op": watermark, "maj_le": watermark}
        ],
    )


# ---------------------------------------------------------------------------
# 1. NON-REGRESSION : sans plage, rien ne change
# ---------------------------------------------------------------------------


def test_01_sans_plage_la_reponse_est_identique_au_mode_automatique():
    """L'appel nu et l'appel `plage_horaire_id=None` sont le MEME appel.

    C'est la garantie de non-regression, exprimee structurellement : il n'y a
    pas deux chemins de calcul a comparer, seulement deux origines pour la
    valeur de `slot`. Le SQL emis est compare lui aussi — une divergence de
    requete ne se verrait pas dans le seul JSON.
    """
    base_a = _base(P_15MIN, SLOT_AUTO_15MIN, "15min")
    base_b = _base(P_15MIN, SLOT_AUTO_15MIN, "15min")

    sans = construire_creneau(P_15MIN, fabrique_connexion=base_a.fabrique())
    explicite_none = construire_creneau(
        P_15MIN, plage_horaire_id=None, fabrique_connexion=base_b.fabrique()
    )

    assert sans == explicite_none
    assert base_a.sql_emis == base_b.sql_emis
    # Et le creneau reste bien celui du WATERMARK, pas un defaut fabrique.
    assert sans["creneau"]["plage_horaire_id"] == SLOT_AUTO_15MIN


def test_02_demander_le_slot_automatique_rend_la_meme_reponse():
    """Demander explicitement le slot que le watermark aurait choisi.

    Les deux origines convergent alors sur la meme valeur, et l'aval etant
    commun, la reponse doit etre identique. Si ce test echoue, c'est que la
    branche explicite a introduit un traitement que la branche automatique n'a
    pas — exactement la divergence que l'etape doit eviter.
    """
    base_a = _base(P_15MIN, SLOT_AUTO_15MIN, "15min")
    base_b = _base(P_15MIN, SLOT_AUTO_15MIN, "15min")

    auto = construire_creneau(P_15MIN, fabrique_connexion=base_a.fabrique())
    demande = construire_creneau(
        P_15MIN,
        plage_horaire_id=SLOT_AUTO_15MIN,
        fabrique_connexion=base_b.fabrique(),
    )
    assert auto == demande


# ---------------------------------------------------------------------------
# 2. L'exemple de la demande, verifie de bout en bout
# ---------------------------------------------------------------------------


def test_03_15min_date_et_plage_libres():
    """Date = 2026-07-13, plage = 15:00-15:15 => slot 61, sur CETTE date.

    Le point du test n'est pas seulement que le slot soit 61 : c'est que la
    date ET le slot soient tous deux ceux demandes. Avant P9-10, le slot
    revenait au watermark (51) meme quand la date etait fournie.
    """
    base = _base(P_15MIN, SLOT_15H, "15min")
    reponse = construire_creneau(
        P_15MIN, LUNDI, plage_horaire_id=SLOT_15H, fabrique_connexion=base.fabrique()
    )
    creneau = reponse["creneau"]
    assert creneau["plage_horaire_id"] == SLOT_15H
    assert creneau["heure_debut"] == "2026-07-13T15:00:00"
    assert creneau["heure_fin"] == "2026-07-13T15:15:00"
    assert reponse["date_plage"] == "2026-07-13"
    # Le slot du watermark n'a PAS survecu a la demande explicite.
    assert creneau["plage_horaire_id"] != SLOT_AUTO_15MIN


def test_04_les_neuf_dates_exactes_de_la_demande():
    """S-8..S-1 puis D, espacees de 7 jours, au MEME creneau."""
    base = _base(P_15MIN, SLOT_15H, "15min")
    reponse = construire_creneau(
        P_15MIN, LUNDI, plage_horaire_id=SLOT_15H, fabrique_connexion=base.fabrique()
    )

    attendues = [
        "2026-05-18", "2026-05-25", "2026-06-01", "2026-06-08",
        "2026-06-15", "2026-06-22", "2026-06-29", "2026-07-06",
    ]
    assert [h["date"] for h in reponse["historique"]] == attendues
    assert reponse["date_plage"] == "2026-07-13"
    assert [h["label"] for h in reponse["historique"]] == [
        f"S-{k}" for k in range(8, 0, -1)
    ]
    # Toutes les occurrences sont un LUNDI : un pas de 7 jours ne peut pas
    # changer de jour de semaine, et le verifier ferme la confusion S-n/jour.
    assert {h["jour_semaine"] for h in reponse["historique"]} == {0}


def test_05_le_slot_demande_borne_reellement_le_SQL():
    """Le slot voyage jusqu'a la requete : ni ignore, ni filtre en Python.

    Une lecture des 96 slots suivie d'un filtre Python rendrait le meme JSON
    tout en rapatriant 96 fois trop de lignes. Le test porte donc sur le SQL
    EMIS, seul endroit ou la difference est visible.
    """
    base = _base(P_15MIN, SLOT_15H, "15min")
    construire_creneau(
        P_15MIN, LUNDI, plage_horaire_id=SLOT_15H, fabrique_connexion=base.fabrique()
    )
    multi = [
        (sql, params)
        for sql, params in base.sql_emis
        if "date_plage IN (" in sql and "plage_horaire_id = ?" in sql
    ]
    assert multi, "aucune lecture multi-dates bornee sur le slot"
    for _, params in multi:
        assert SLOT_15H in params


def test_06_heure_slot_16():
    """Meme principe a la maille heure : 15:00-16:00 = slot 16."""
    base = _base(P_HEURE, SLOT_15H_HEURE, "heure")
    reponse = construire_creneau(
        P_HEURE,
        LUNDI,
        plage_horaire_id=SLOT_15H_HEURE,
        fabrique_connexion=base.fabrique(),
    )
    creneau = reponse["creneau"]
    assert creneau["plage_horaire_id"] == SLOT_15H_HEURE
    assert creneau["heure_debut"] == "2026-07-13T15:00:00"
    assert creneau["heure_fin"] == "2026-07-13T16:00:00"
    assert [h["date"] for h in reponse["historique"]][0] == "2026-05-18"


# ---------------------------------------------------------------------------
# 3. Les BORDS de la grille : ou une erreur de 1 se manifeste
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "slot, debut, fin",
    [
        (1, "2026-07-13T00:00:00", "2026-07-13T00:15:00"),
        (53, "2026-07-13T13:00:00", "2026-07-13T13:15:00"),
        (61, "2026-07-13T15:00:00", "2026-07-13T15:15:00"),
        # Le dernier creneau finit au LENDEMAIN. C'est correct et voulu : la
        # borne est `[debut, fin[`. Le front n'affiche que `HH:MM`, donc
        # « 23:45-00:00 ».
        (96, "2026-07-13T23:45:00", "2026-07-14T00:00:00"),
    ],
)
def test_07_bornes_15min_1_base(slot, debut, fin):
    base = _base(P_15MIN, slot, "15min")
    reponse = construire_creneau(
        P_15MIN, LUNDI, plage_horaire_id=slot, fabrique_connexion=base.fabrique()
    )
    assert reponse["creneau"]["heure_debut"] == debut
    assert reponse["creneau"]["heure_fin"] == fin


@pytest.mark.parametrize(
    "slot, debut, fin",
    [
        (1, "2026-07-13T00:00:00", "2026-07-13T01:00:00"),
        (16, "2026-07-13T15:00:00", "2026-07-13T16:00:00"),
        (24, "2026-07-13T23:00:00", "2026-07-14T00:00:00"),
    ],
)
def test_08_bornes_heure_1_base(slot, debut, fin):
    base = _base(P_HEURE, slot, "heure")
    reponse = construire_creneau(
        P_HEURE, LUNDI, plage_horaire_id=slot, fabrique_connexion=base.fabrique()
    )
    assert reponse["creneau"]["heure_debut"] == debut
    assert reponse["creneau"]["heure_fin"] == fin


def test_09_dernier_creneau_affichable_en_23h45_00h00():
    """Le libelle du front ne garde que `HH:MM` : la date ne fuit pas.

    Ce test reproduit la transformation exacte de `heureCourte` cote JS. Il
    n'appartient pas au service, mais il verrouille l'INTERFACE entre les deux :
    si l'API changeait de format d'horodatage, l'affichage du dernier creneau
    deviendrait « 23:45-2026-07-14 » sans qu'aucun test JS ne le voie.
    """
    base = _base(P_15MIN, 96, "15min")
    creneau = construire_creneau(
        P_15MIN, LUNDI, plage_horaire_id=96, fabrique_connexion=base.fabrique()
    )["creneau"]

    def court(iso):  # miroir exact de `heureCourte` cote JS
        return iso.split("T")[1][:5]

    assert f"{court(creneau['heure_debut'])}-{court(creneau['heure_fin'])}" == "23:45-00:00"


# ---------------------------------------------------------------------------
# 4. Maille JOUR : la plage est ignoree, le slot reste NULL
# ---------------------------------------------------------------------------


def test_10_jour_ignore_la_plage_demandee():
    """La journee EST le creneau : son slot vaut `NULL`, quoi qu'on demande."""
    base_a = _base(P_JOUR, None, "jour")
    base_b = _base(P_JOUR, None, "jour")

    sans = construire_creneau(P_JOUR, LUNDI, fabrique_connexion=base_a.fabrique())
    avec = construire_creneau(
        P_JOUR, LUNDI, plage_horaire_id=SLOT_15H, fabrique_connexion=base_b.fabrique()
    )
    assert avec == sans
    assert avec["creneau"]["plage_horaire_id"] is None
    assert avec["creneau"]["heure_debut"] is None
    assert avec["creneau"]["heure_fin"] is None


def test_11_jour_lit_bien_IS_NULL_et_jamais_un_slot():
    """`= ?` avec `None` ne ramenerait AUCUNE ligne : `NULL = NULL` est inconnu."""
    base = _base(P_JOUR, None, "jour")
    construire_creneau(
        P_JOUR, LUNDI, plage_horaire_id=SLOT_15H, fabrique_connexion=base.fabrique()
    )
    bornees = [
        s
        for s, _ in base.sql_emis
        if "date_plage IN (" in s and "AND   plage_horaire_id" in s
    ]
    assert bornees, "la lecture du creneau jour n'est pas bornee sur le slot"
    for sql in bornees:
        assert "plage_horaire_id IS NULL" in sql
        assert "plage_horaire_id = ?" not in sql
    # Et aucun parametre ne porte le slot demande, qui n'a pas de sens au jour.
    for _, params in base.sql_emis:
        assert SLOT_15H not in params


def test_12_jour_conserve_ses_neuf_dates():
    base = _base(P_JOUR, None, "jour")
    reponse = construire_creneau(P_JOUR, LUNDI, fabrique_connexion=base.fabrique())
    assert [h["date"] for h in reponse["historique"]] == [
        "2026-05-18", "2026-05-25", "2026-06-01", "2026-06-08",
        "2026-06-15", "2026-06-22", "2026-06-29", "2026-07-06",
    ]
    assert reponse["date_plage"] == "2026-07-13"


# ---------------------------------------------------------------------------
# 5. Validation : un slot hors grille est un DEFAUT, pas une journee vide
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "niveau, valeur",
    [
        ("15min", 0), ("15min", -1), ("15min", 97), ("15min", 1000),
        ("heure", 0), ("heure", 25), ("heure", 97),
        ("15min", "abc"), ("15min", "12.5"), ("heure", "x"),
    ],
)
def test_13_valider_slot_refuse_hors_grille(niveau, valeur):
    with pytest.raises(PlageInvalide):
        valider_slot(valeur, niveau)


@pytest.mark.parametrize(
    "niveau, valeur, attendu",
    [
        ("15min", 1, 1), ("15min", 96, 96), ("15min", "61", 61),
        ("heure", 1, 1), ("heure", 24, 24),
        # `None` = automatique, a toutes les mailles.
        ("15min", None, None), ("heure", None, None), ("jour", None, None),
        # A la maille jour, toute plage est ignoree plutot que refusee : le
        # selecteur peut encore porter une valeur au changement de produit.
        ("jour", 61, None), ("jour", 9999, None), ("jour", "abc", None),
    ],
)
def test_14_valider_slot_accepte_la_grille(niveau, valeur, attendu):
    assert valider_slot(valeur, niveau) == attendu


def test_15_les_bornes_ne_sont_pas_redites_mais_lues_de_la_grille():
    """La validation suit `SLOTS_PAR_NIVEAU`, elle ne le recopie pas.

    Ce test documente et verrouille la source de verite reellement utilisee :
    la cardinalite de la grille, importee du module qui ECRIT. Si la grille
    changeait, la validation suivrait sans retouche.
    """
    from src.api.service_activite import cardinal_grille

    for niveau in ("15min", "heure"):
        cardinal = cardinal_grille(niveau)
        assert valider_slot(cardinal, niveau) == cardinal
        with pytest.raises(PlageInvalide):
            valider_slot(cardinal + 1, niveau)


# ---------------------------------------------------------------------------
# 6. La ROUTE : 400 nomme, jamais un graphique vide
# ---------------------------------------------------------------------------


def _client(base):
    return creer_app(fabrique_connexion=base.fabrique()).test_client()


@pytest.mark.parametrize(
    "produit, niveau, valeur",
    [
        (P_15MIN, "15min", 0),
        (P_15MIN, "15min", 97),
        (P_15MIN, "15min", -1),
        (P_15MIN, "15min", "abc"),
        (P_HEURE, "heure", 25),
        (P_HEURE, "heure", 0),
    ],
)
def test_16_route_refuse_un_slot_hors_grille(produit, niveau, valeur):
    """400 et non 200 : sinon le dashboard afficherait neuf points vides.

    C'est la difference entre « la base ne contient rien pour ce creneau » et
    « ce creneau n'existe pas ». Les deux se ressemblent a l'ecran ; seul le
    code HTTP les distingue.
    """
    base = _base(produit, 1, niveau)
    reponse = _client(base).get(
        f"/api/creneau?produit_id={produit}&plage_horaire_id={valeur}"
    )
    assert reponse.status_code == 400
    assert reponse.get_json()["erreur"]["code"] == "plage_invalide"


def test_17_route_accepte_un_slot_valide():
    base = _base(P_15MIN, SLOT_15H, "15min")
    reponse = _client(base).get(
        f"/api/creneau?produit_id={P_15MIN}&date=2026-07-13&plage_horaire_id={SLOT_15H}"
    )
    assert reponse.status_code == 200
    corps = reponse.get_json()
    assert corps["creneau"]["plage_horaire_id"] == SLOT_15H
    assert corps["creneau"]["heure_debut"] == "2026-07-13T15:00:00"
    assert corps["date_plage"] == "2026-07-13"


def test_18_route_sans_plage_reste_automatique():
    """Le parametre ABSENT laisse la route sur son comportement d'origine."""
    base = _base(P_15MIN, SLOT_AUTO_15MIN, "15min")
    reponse = _client(base).get(f"/api/creneau?produit_id={P_15MIN}")
    assert reponse.status_code == 200
    assert reponse.get_json()["creneau"]["plage_horaire_id"] == SLOT_AUTO_15MIN


def test_19_route_plage_vide_vaut_automatique():
    """`plage_horaire_id=` (chaine vide) n'est pas une erreur : c'est l'auto.

    Le front envoie `""` pour « Automatique » ; l'interpreter comme `0` serait
    un 400 sur un usage parfaitement legitime.
    """
    base = _base(P_15MIN, SLOT_AUTO_15MIN, "15min")
    reponse = _client(base).get(f"/api/creneau?produit_id={P_15MIN}&plage_horaire_id=")
    assert reponse.status_code == 200
    assert reponse.get_json()["creneau"]["plage_horaire_id"] == SLOT_AUTO_15MIN


def test_20_route_jour_ignore_la_plage():
    base = _base(P_JOUR, None, "jour")
    reponse = _client(base).get(
        f"/api/creneau?produit_id={P_JOUR}&date=2026-07-13&plage_horaire_id=61"
    )
    assert reponse.status_code == 200
    assert reponse.get_json()["creneau"]["plage_horaire_id"] is None


# ---------------------------------------------------------------------------
# 7. L'invariant `null != 0`, sur une plage CHOISIE
# ---------------------------------------------------------------------------


def test_21_creneau_futur_choisi_rend_null_et_jamais_zero():
    """Un creneau posterieur au watermark n'a pas de reel : `null`.

    Choisir explicitement un creneau du futur ne doit pas le faire passer pour
    une mesure a zero. C'est l'invariant central du projet, verifie ici sur le
    chemin NOUVEAU.
    """
    # Watermark a 12:30, creneau demande a 20:00 (slot 81) : futur.
    base = _base(P_15MIN, 81, "15min", avec_prevision=False)
    base.reel = [l for l in base.reel if l["date_plage"] != LUNDI]
    reponse = construire_creneau(
        P_15MIN, LUNDI, plage_horaire_id=81, fabrique_connexion=base.fabrique()
    )
    assert reponse["reel_courant"] is None
    assert reponse["creneau"]["statut"] == "futur"
    assert reponse["reel_partiel"] is False


def test_22_creneau_passe_couvert_sans_ligne_rend_zero():
    """Le batch a couvert la periode et n'a rien compte : `0` MESURE.

    Le pendant exact du test precedent. Les deux forment la paire qui protege
    l'invariant : l'un doit rendre `null`, l'autre `0`, et les intervertir
    serait invisible a l'ecran.
    """
    # Slot 5 = 01:00-01:15, largement avant le watermark de 12:30. Aucune
    # ligne n'est ecrite pour ce creneau : absence, et non futur.
    base = _base(P_15MIN, 5, "15min", avec_prevision=False)
    base.reel = [l for l in base.reel if l["date_plage"] != LUNDI]
    reponse = construire_creneau(
        P_15MIN, LUNDI, plage_horaire_id=5, fabrique_connexion=base.fabrique()
    )
    assert reponse["reel_courant"] == 0
    assert reponse["creneau"]["statut"] == "close"


def test_23_prediction_absente_reste_null():
    """Aucune prevision pour la plage choisie : `null`, jamais `0`.

    Cas NORMAL et non exceptionnel : le batch ne predit que le creneau a venir,
    donc une plage passee choisie librement n'a en general aucune prevision.
    """
    base = _base(P_15MIN, SLOT_15H, "15min", avec_prevision=False)
    reponse = construire_creneau(
        P_15MIN, LUNDI, plage_horaire_id=SLOT_15H, fabrique_connexion=base.fabrique()
    )
    assert reponse["prediction"]["value"] is None
    assert reponse["prediction"]["statut"] is None
    # La serie d'alignement porte `null` a l'index cible, pas `0`.
    assert reponse["journee"]["prediction"][reponse["index_cible"]] is None


def test_24_historique_absent_reste_null_si_non_traite():
    """Une date historique non couverte par le watermark reste `null`.

    Le `0` est conditionne au WATERMARK, jamais au simple fait qu'une date soit
    passee. Un watermark ancien laisse donc des `null` dans l'historique.
    """
    ancien = dt.datetime(2026, 1, 1, 0, 0)
    base = _base(P_15MIN, SLOT_15H, "15min", watermark=ancien, avec_prevision=False)
    base.reel = []
    reponse = construire_creneau(
        P_15MIN, LUNDI, plage_horaire_id=SLOT_15H, fabrique_connexion=base.fabrique()
    )
    assert all(h["reel"] is None for h in reponse["historique"])
    assert all(h["traite_par_batch"] is False for h in reponse["historique"])


def test_25_date_future_avec_plage_choisie_ne_leve_pas():
    """Une date posterieure au watermark rend des `null`, pas une erreur."""
    futur = LUNDI + dt.timedelta(weeks=4)
    base = _base(P_15MIN, SLOT_15H, "15min", avec_prevision=False)
    base.reel = []
    reponse = construire_creneau(
        P_15MIN, futur, plage_horaire_id=SLOT_15H, fabrique_connexion=base.fabrique()
    )
    assert reponse["reel_courant"] is None
    assert reponse["date_plage"] == futur.isoformat()
    # Les huit dates historiques restent des reculs stricts de 7 jours : aucune
    # ne peut depasser la date demandee.
    assert all(h["date"] < reponse["date_plage"] for h in reponse["historique"])


# ---------------------------------------------------------------------------
# 8. La FENETRE d'axe reste coherente aux bords
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("slot", [1, 2, 48, 95, 96])
def test_26_fenetre_reste_dans_la_grille(slot):
    """Aux deux bords, la fenetre reste un intervalle valide contenant la cible.

    `fenetre_lecture` s'ancre sur l'index cible ; un slot choisi tres tot ou
    tres tard n'avait jamais ete exerce avant P9-10, ou seul le watermark
    pouvait le designer.
    """
    base = _base(P_15MIN, slot, "15min")
    reponse = construire_creneau(
        P_15MIN, LUNDI, plage_horaire_id=slot, fabrique_connexion=base.fabrique()
    )
    fenetre = reponse["fenetre"]
    cardinal = fenetre["cardinal"]
    assert 0 <= fenetre["debut"] <= fenetre["fin"] <= cardinal - 1
    assert fenetre["debut"] <= reponse["index_cible"] <= fenetre["fin"]


def test_27_index_cible_designe_le_bon_creneau_de_la_grille():
    """`index_cible` est un index 0-base sur `grille`, le slot est 1-base.

    C'est exactement l'endroit ou une confusion d'index produirait un decalage
    d'un creneau, silencieux et faux.
    """
    base = _base(P_15MIN, SLOT_15H, "15min")
    reponse = construire_creneau(
        P_15MIN, LUNDI, plage_horaire_id=SLOT_15H, fabrique_connexion=base.fabrique()
    )
    assert reponse["index_cible"] == SLOT_15H - 1
    vise = reponse["grille"][reponse["index_cible"]]
    assert vise["plage_horaire_id"] == SLOT_15H
    assert vise["heure_debut"] == reponse["creneau"]["heure_debut"]


# ---------------------------------------------------------------------------
# 9. PRODUITS : aucune logique specifique
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("produit", [1, 10, 20, 44])
def test_28_le_produit_reste_une_simple_dimension(produit):
    """Le mecanisme ne connait aucun produit en particulier.

    Le produit n'entre que comme dimension de filtrage : le slot demande est
    respecte a l'identique quel qu'il soit, tant que la maille le porte.
    """
    from src.api.service_activite import resoudre_produit

    niveau = resoudre_produit(produit)["niveau_agregation"]
    if niveau == "jour":
        pytest.skip("maille jour : couverte par les tests 10 a 12")
    slot = SLOT_15H if niveau == "15min" else SLOT_15H_HEURE
    base = _base(produit, slot, niveau)
    reponse = construire_creneau(
        produit, LUNDI, plage_horaire_id=slot, fabrique_connexion=base.fabrique()
    )
    assert reponse["creneau"]["plage_horaire_id"] == slot
    assert reponse["creneau"]["heure_debut"] == "2026-07-13T15:00:00"


def test_29_la_lecture_reste_strictement_read_only():
    """Aucun verbe d'ecriture, y compris sur le chemin nouveau."""
    base = _base(P_15MIN, SLOT_15H, "15min")
    construire_creneau(
        P_15MIN, LUNDI, plage_horaire_id=SLOT_15H, fabrique_connexion=base.fabrique()
    )
    assert base.sql_emis
    for sql, _ in base.sql_emis:
        assert sql.strip().upper().startswith("SELECT")
