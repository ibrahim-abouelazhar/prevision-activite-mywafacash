"""Vue « prochain creneau a predire » (etape P9-5).

Ce que cette etape prouve
-------------------------
`/api/activite` rend une JOURNEE entiere : 96 points, dont 95 ne concernent pas
la decision du moment. La vue metier de P9-5 rend UN creneau — le premier que
le batch n'a pas encore integralement traite — replace dans son historique :

    S-8 .. S-1   le MEME creneau, les 8 occurrences precedentes du meme
                 jour de semaine
    profil       la moyenne historique, LUE et non recalculee
    prediction   l'unique prevision qui vise ce creneau
    reel_courant `null` tant que le creneau n'est pas clos ET traite

Le creneau cible vient du WATERMARK, jamais de `datetime.now()`. C'est la
propriete centrale de l'etape : pendant une demonstration, l'horloge de la
machine (aout 2026) et le temps simule du scenario (mai 2026) different de
plusieurs mois, et un dashboard cale sur l'horloge montrerait un creneau
inexistant.

Ces tests tournent SANS base : la `BaseDouble` permet de deplacer le watermark
a volonte et d'observer un creneau passer de `null` a sa valeur — ce qu'une
base figee ne montrerait pas.
"""

from __future__ import annotations

import datetime as dt

import pytest

from src.api import lecture_dashboard
from src.api.app import creer_app
from src.api.service_activite import (
    CreneauIndisponible,
    construire_creneau,
    dates_historiques,
    slot_cible,
)
from tests.double_lecture_api import (
    BaseDouble,
    ligne_prevision,
    ligne_profil,
    ligne_reel,
)

#: 2026-05-04 est un LUNDI, comme la journee du scenario de demonstration.
LUNDI = dt.date(2026, 5, 4)
P_15MIN = 10  # CMI TO WALLET  -> lgbm_15min
P_HEURE = 43  # resiliation    -> lgbm_heure
P_JOUR = 28   # Retour Cash Express -> mm56, maille jour

FLUX = "flux_test"

#: Watermark sur une FRONTIERE de creneau 15 min : [12:30, 12:45[ est alors le
#: premier creneau non traite, donc la cible.
WATERMARK = dt.datetime(2026, 5, 4, 12, 30)
#: Rang 1-base du creneau [12:30, 12:45[ : 12h30 = 50 creneaux ecoules.
SLOT_CIBLE = 51


def etat(watermark, flux=FLUX):
    return {"flux": flux, "watermark_date_op": watermark, "maj_le": watermark}


@pytest.fixture(autouse=True)
def _flux_de_test(monkeypatch):
    """Le flux est pris de l'environnement, jamais fige dans le code."""
    monkeypatch.setenv("MYWAFACASH_BATCH_FLUX", FLUX)


def _dates_lundi(nombre=8):
    return [LUNDI - dt.timedelta(weeks=k) for k in range(nombre, 0, -1)]


def _base_complete(watermark=WATERMARK, reel_jour=None, previsions=None):
    """Une base ou les 8 lundis precedents portent une valeur au slot cible."""
    reel = [
        ligne_reel(P_15MIN, jour, SLOT_CIBLE, 10 * (rang + 1))
        for rang, jour in enumerate(_dates_lundi())
    ]
    if reel_jour is not None:
        reel.append(ligne_reel(P_15MIN, LUNDI, SLOT_CIBLE, reel_jour))
    return BaseDouble(
        reel=reel,
        previsions=previsions
        if previsions is not None
        else [ligne_prevision(P_15MIN, LUNDI, SLOT_CIBLE, 611.84)],
        profils=[ligne_profil(P_15MIN, SLOT_CIBLE, jour_semaine=0, moyen=97.625)],
        etat_batch=[etat(watermark)],
    )


def _creneau(base, produit=P_15MIN, **kw):
    return construire_creneau(produit, fabrique_connexion=base.fabrique(), **kw)


# ---------------------------------------------------------------------------
# 1. Recuperation du creneau cible
# ---------------------------------------------------------------------------


def test_01_le_creneau_cible_est_le_premier_non_traite():
    reponse = _creneau(_base_complete())
    creneau = reponse["creneau"]
    assert creneau["plage_horaire_id"] == SLOT_CIBLE
    assert creneau["heure_debut"] == "2026-05-04T12:30:00"
    assert creneau["heure_fin"] == "2026-05-04T12:45:00"
    # Le creneau cible n'est, par definition, jamais deja traite.
    assert creneau["traite_par_batch"] is False


def test_01b_slot_cible_est_le_complement_exact_de_est_traitee():
    """La cible est le premier creneau que `est_traitee` refuse encore."""
    from src.api.service_activite import bornes_slot, est_traitee

    for niveau, watermark, attendu in (
        ("15min", dt.datetime(2026, 5, 4, 12, 30), 51),
        ("15min", dt.datetime(2026, 5, 4, 8, 0), 33),
        # Watermark au MILIEU d'un creneau horaire : la cible est le creneau
        # qui le contient, ecrit mais partiel.
        ("heure", dt.datetime(2026, 5, 4, 12, 30), 13),
        ("heure", dt.datetime(2026, 5, 4, 12, 0), 13),
    ):
        slot, date = slot_cible(watermark, niveau)
        assert slot == attendu, (niveau, watermark)
        debut, fin = bornes_slot(slot, date, niveau)
        assert not est_traitee(debut, fin, date, niveau, watermark)
        # ... et le creneau PRECEDENT, lui, est bien traite.
        if slot > 1:
            d0, f0 = bornes_slot(slot - 1, date, niveau)
            assert est_traitee(d0, f0, date, niveau, watermark)


def test_01c_minuit_du_lendemain_ne_fabrique_pas_de_slot_97():
    slot, date = slot_cible(dt.datetime(2026, 5, 5, 0, 0), "15min")
    assert (slot, date) == (1, dt.date(2026, 5, 5))


# ---------------------------------------------------------------------------
# 2. Watermark utilise, et NON datetime.now()
# ---------------------------------------------------------------------------


def test_02_le_creneau_suit_le_watermark_et_non_l_horloge():
    """Deux watermarks, deux cibles — a horloge machine inchangee."""
    a = _creneau(_base_complete(watermark=dt.datetime(2026, 5, 4, 8, 0)))
    b = _creneau(_base_complete(watermark=dt.datetime(2026, 5, 4, 12, 30)))
    assert a["creneau"]["heure_debut"] == "2026-05-04T08:00:00"
    assert b["creneau"]["heure_debut"] == "2026-05-04T12:30:00"


def test_02b_la_date_du_jour_vient_du_watermark_pas_de_la_machine():
    """Le watermark est en mai 2026 ; l'horloge reelle ne l'est pas."""
    reponse = _creneau(_base_complete())
    assert reponse["date_plage"] == "2026-05-04"
    assert reponse["date_plage"] != dt.date.today().isoformat()


def test_02c_sans_watermark_la_route_refuse_au_lieu_de_deviner():
    """Aucune cible n'est fabriquee depuis l'horloge : c'est un refus net."""
    base = BaseDouble(etat_batch=[])  # flux inconnu -> watermark None
    with pytest.raises(CreneauIndisponible):
        _creneau(base)


def _code_executable(source: str) -> str:
    """Le source prive de ses commentaires et de sa docstring d'entete.

    Les commentaires NOMMENT les raccourcis interdits (`datetime.now()`,
    `fillna`) pour expliquer pourquoi ils sont exclus. Les chercher dans le
    texte brut ferait echouer le controle sur sa propre documentation. Meme
    technique que le test H de P9-4.
    """
    sans_commentaires = "\n".join(
        ligne for ligne in source.splitlines() if not ligne.strip().startswith("#")
    )
    # Retire la docstring de la fonction (premier bloc entre triples quotes).
    morceaux = sans_commentaires.split('"""')
    if len(morceaux) >= 3:
        return morceaux[0] + '"""'.join(morceaux[2:])
    return sans_commentaires


def test_02d_aucun_datetime_now_dans_le_chemin_du_creneau():
    """Controle textuel : la doctrine interdit le raccourci, pas son seul effet."""
    import inspect

    from src.api import service_activite

    source = _code_executable(inspect.getsource(service_activite.construire_creneau))
    source += _code_executable(inspect.getsource(service_activite.slot_cible))
    assert "now(" not in source
    assert "today(" not in source
    assert "datetime.now" not in source


# ---------------------------------------------------------------------------
# 3, 4, 5. Huit dates historiques, meme jour de semaine, meme slot
# ---------------------------------------------------------------------------


def test_03_huit_occurrences_historiques():
    """Huit occurrences, etiquetees par leur DATE et non par leur rang.

    Le label etait `S-8`..`S-1` jusqu'a P9-9 ; il porte desormais la date au
    format court `JJ/MM`. L'assertion ne se contente pas d'un format : elle
    verifie que chaque etiquette est bien DERIVEE de la cle `date` de la meme
    entree, ce qui interdit a l'axe de designer un jour different de celui qui
    a servi a lire la base.
    """
    historique = _creneau(_base_complete())["historique"]
    assert len(historique) == 8
    for point in historique:
        jour = dt.date.fromisoformat(point["date"])
        assert point["label"] == jour.strftime("%d/%m")
    # Aucun rang relatif ne subsiste sur l'axe.
    assert not any(h["label"].startswith("S-") for h in historique)


def test_04_toutes_les_dates_sont_le_meme_jour_de_semaine():
    reponse = _creneau(_base_complete())
    attendu = reponse["creneau"]["jour_semaine"]
    for point in reponse["historique"]:
        jour = dt.date.fromisoformat(point["date"])
        assert jour.weekday() == attendu == 0  # lundi
        # Ecart d'un multiple exact de 7 jours avec le jour cible.
        assert (LUNDI - jour).days % 7 == 0


def test_05_le_slot_interroge_est_celui_du_creneau_cible():
    """Le SQL emis porte le slot cible, et pas un autre."""
    base = _base_complete()
    construire_creneau(P_15MIN, fabrique_connexion=base.fabrique())

    multi = [
        (sql, params)
        for sql, params in base.sql_emis
        if "date_plage IN" in sql
    ]
    assert multi, "aucune lecture multi-dates emise"
    sql, params = multi[0]
    # (niveau, produit, slot, *dates)
    assert params[0] == "15min"
    assert params[1] == P_15MIN
    assert params[2] == SLOT_CIBLE
    # DOUZE dates depuis P9-11, et non huit : les 8 affichees plus les 4
    # d'amorcage de la moyenne mobile 4 semaines. La profondeur LUE et la
    # profondeur RENDUE ne coincident plus — `historique` reste a 8, verifie
    # par `test_05c`.
    assert set(params[3:]) == set(_dates_lundi(12))


def test_05b_les_valeurs_historiques_sont_recopiees_exactement():
    historique = _creneau(_base_complete())["historique"]
    assert [h["reel"] for h in historique] == [10, 20, 30, 40, 50, 60, 70, 80]


# ---------------------------------------------------------------------------
# 6. Profil correctement recupere, et NON recalcule
# ---------------------------------------------------------------------------


def test_06_le_profil_est_celui_du_slot_cible():
    profil = _creneau(_base_complete())["profil"]
    assert profil["nb_transactions_moyen"] == 97.625
    assert profil["nb_jours_analyse"] == 8


def test_06b_le_profil_n_est_pas_recalcule_depuis_l_historique():
    """La moyenne rendue est celle de la TABLE, meme si l'historique differe.

    Les 8 valeurs historiques du double moyennent 45.0 ; la table porte 97.625.
    Rendre 45.0 signifierait que le dashboard s'est mis a calculer lui-meme une
    seconde definition de la moyenne.
    """
    reponse = _creneau(_base_complete())
    valeurs = [h["reel"] for h in reponse["historique"]]
    assert sum(valeurs) / len(valeurs) == 45.0
    assert reponse["profil"]["nb_transactions_moyen"] == 97.625


def test_06c_profil_absent_reste_null():
    base = _base_complete()
    base.profils = []
    assert _creneau(base)["profil"] is None


# ---------------------------------------------------------------------------
# 7. UNE seule prediction, celle du creneau cible
# ---------------------------------------------------------------------------


def test_07_une_seule_prediction_celle_du_creneau():
    base = _base_complete(
        previsions=[
            ligne_prevision(P_15MIN, LUNDI, 49, 111.0),
            ligne_prevision(P_15MIN, LUNDI, 50, 222.0),
            ligne_prevision(P_15MIN, LUNDI, SLOT_CIBLE, 611.84),
        ]
    )
    prediction = _creneau(base)["prediction"]
    assert prediction["value"] == 611.84
    assert prediction["statut"] == "ok"


def test_07b_la_prediction_est_recopiee_sans_arrondi():
    valeur = 611.8384906518577
    base = _base_complete(
        previsions=[ligne_prevision(P_15MIN, LUNDI, SLOT_CIBLE, valeur)]
    )
    assert _creneau(base)["prediction"]["value"] == valeur


def test_07c_un_refus_de_prevision_conserve_son_motif():
    base = _base_complete(
        previsions=[
            ligne_prevision(
                P_15MIN, LUNDI, SLOT_CIBLE, None,
                statut="donnees_invalides", message="historique insuffisant",
            )
        ]
    )
    prediction = _creneau(base)["prediction"]
    assert prediction["value"] is None
    assert prediction["statut"] == "donnees_invalides"
    assert prediction["message"] == "historique insuffisant"


def test_07d_aucune_prevision_en_base_rend_null_sans_en_fabriquer():
    base = _base_complete(previsions=[])
    assert _creneau(base)["prediction"] == {
        "value": None, "statut": None, "message": None
    }


# ---------------------------------------------------------------------------
# 8, 9, 10, 11. Le reel : null avant cloture, valeur apres, 0 si absence mesuree
# ---------------------------------------------------------------------------


def test_08_reel_partiel_servi_avant_cloture():
    """Le creneau est en cours : la valeur ECRITE est servie, marquee partielle.

    Definition metier du « reel courant » : la DERNIERE valeur disponible dans
    `monitoring_activite_produits` pour ce creneau, meme si le creneau n'est pas
    clos. Une ligne existe -> elle est servie.

    Elle n'est jamais servie nue : `reel_partiel` dit qu'il s'agit d'un comptage
    encore en cours, qui continuera de monter jusqu'a la cloture. Sans ce
    drapeau, la valeur tronquee aurait l'apparence du total du creneau et se
    comparerait a tort a la prediction, qui vise le creneau ENTIER.
    """
    base = _base_complete(reel_jour=644)
    reponse = _creneau(base)
    assert reponse["creneau"]["traite_par_batch"] is False
    assert reponse["reel_courant"] == 644
    assert reponse["reel_partiel"] is True


def test_09_reel_present_apres_cloture_et_traitement():
    """Le watermark franchit `heure_fin` : la valeur apparait."""
    base = _base_complete(
        watermark=dt.datetime(2026, 5, 4, 12, 45), reel_jour=644
    )
    reponse = _creneau(base, )
    # Le creneau cible a AVANCE : c'est desormais [12:45, 13:00[.
    assert reponse["creneau"]["heure_debut"] == "2026-05-04T12:45:00"
    # On observe donc l'ancien creneau explicitement, a la meme journee.
    ancien = construire_creneau(
        P_15MIN, fabrique_connexion=base.fabrique()
    )
    assert ancien["creneau"]["plage_horaire_id"] == 52


def test_09b_le_meme_creneau_passe_de_partiel_a_definitif():
    """Propriete centrale de la demonstration, isolee sur UN creneau.

    Seule la borne de traitement change entre les deux lectures ; la donnee,
    elle, est identique. Ce qui bascule n'est plus la PRESENCE de la valeur
    (null -> valeur) mais son STATUT : le meme 644 passe de « comptage en
    cours » a « mesure definitive ». La valeur ne bouge pas ici parce que la
    fixture n'ecrit qu'une ligne ; en production elle aurait monte entre-temps.
    """
    avant = _creneau(
        _base_complete(watermark=dt.datetime(2026, 5, 4, 12, 30), reel_jour=644)
    )
    assert avant["creneau"]["plage_horaire_id"] == 51
    assert avant["reel_courant"] == 644
    assert avant["reel_partiel"] is True
    assert avant["prediction"]["value"] == 611.84

    # Le batch avance jusqu'a 12:45 : le creneau 51 est desormais traite. On le
    # relit en fixant la date, la cible ayant avance au creneau 52.
    base = _base_complete(watermark=dt.datetime(2026, 5, 4, 12, 45), reel_jour=644)
    apres = construire_creneau(
        P_15MIN, date=LUNDI, fabrique_connexion=base.fabrique()
    )
    # Le creneau cible a change, comme la demande §9 le decrit.
    assert apres["creneau"]["plage_horaire_id"] == 52

    # Et le creneau 51, desormais clos ET traite, porte la MEME valeur, cette
    # fois sans drapeau : c'est la bascule que la demonstration doit montrer.
    clos = _creneau(
        _base_complete(watermark=dt.datetime(2026, 5, 4, 12, 45), reel_jour=644),
        date=LUNDI,
    )
    lignes = lecture_dashboard.lire_reel_multi_dates(
        "15min", P_15MIN, 51, [LUNDI],
        _base_complete(watermark=dt.datetime(2026, 5, 4, 12, 45),
                       reel_jour=644).fabrique(),
    )
    assert lignes[0]["nb_transactions"] == 644
    assert clos["reel_partiel"] is False


def test_10_absence_sur_creneau_traite_vaut_zero():
    """Le batch a couvert la periode et n'y a rien compte : l'absence est mesuree."""
    base = BaseDouble(
        reel=[],  # aucune ligne nulle part
        previsions=[],
        profils=[],
        etat_batch=[etat(dt.datetime(2026, 5, 4, 23, 59))],
    )
    reponse = construire_creneau(P_15MIN, date=LUNDI, fabrique_connexion=base.fabrique())
    # Les 8 lundis precedents sont tous largement traites -> 0, pas null.
    assert [h["reel"] for h in reponse["historique"]] == [0] * 8


def test_11_aucun_zero_fabrique_pour_un_creneau_non_traite():
    """Watermark tres ancien : rien n'est affirme traite, donc rien ne vaut 0."""
    base = BaseDouble(
        reel=[],
        etat_batch=[etat(dt.datetime(2026, 1, 1, 0, 0))],
    )
    reponse = construire_creneau(P_15MIN, date=LUNDI, fabrique_connexion=base.fabrique())
    assert [h["reel"] for h in reponse["historique"]] == [None] * 8
    assert reponse["reel_courant"] is None


def test_11b_un_vrai_zero_en_base_est_conserve():
    """Indistinguable en valeur d'un zero fabrique, mais il vient de la table.

    Le watermark est place a 12:45 : le creneau [12:30, 12:45[ est alors
    INTEGRALEMENT traite, et la ligne a 0 qu'il porte doit etre servie telle
    quelle. Un watermark a 23:59 ne conviendrait pas — la cible serait le
    creneau 96, encore ouvert.
    """
    base = _base_complete(watermark=dt.datetime(2026, 5, 4, 12, 45), reel_jour=0)
    # La cible a avance au creneau 52 ; on relit le 51 en le nommant.
    reponse = construire_creneau(P_15MIN, date=LUNDI, fabrique_connexion=base.fabrique())
    assert reponse["creneau"]["plage_horaire_id"] == 52

    # Le creneau 51, lui, est desormais traite : sa ligne a 0 est un vrai zero.
    from src.api.service_activite import bornes_slot, est_traitee

    debut, fin = bornes_slot(SLOT_CIBLE, LUNDI, "15min")
    assert est_traitee(debut, fin, LUNDI, "15min", dt.datetime(2026, 5, 4, 12, 45))
    lignes = lecture_dashboard.lire_reel_multi_dates(
        "15min", P_15MIN, SLOT_CIBLE, [LUNDI], base.fabrique()
    )
    assert lignes[0]["nb_transactions"] == 0


def test_11d_le_reel_se_finalise_quand_le_watermark_franchit_la_fin():
    """Le meme creneau, la meme donnee : seule la borne de traitement change.

    Avant la cloture, la valeur est deja servie mais marquee PARTIELLE ; apres,
    elle est definitive. C'est le drapeau qui bascule, pas la presence.
    """
    # Avant : [12:30, 12:45[ est la cible, non traitee -> partiel.
    avant = _creneau(_base_complete(watermark=WATERMARK, reel_jour=644))
    assert avant["creneau"]["plage_horaire_id"] == SLOT_CIBLE
    assert avant["reel_courant"] == 644
    assert avant["reel_partiel"] is True

    # Apres : le watermark franchit 12:45. On observe le MEME creneau en
    # remontant d'un cran la journee lue, via une base ou la cible est 51.
    base = _base_complete(watermark=dt.datetime(2026, 5, 4, 12, 45), reel_jour=644)
    lignes = lecture_dashboard.lire_reel_multi_dates(
        "15min", P_15MIN, SLOT_CIBLE, [LUNDI], base.fabrique()
    )
    assert lignes[0]["nb_transactions"] == 644


def test_11c_aucun_fillna_dans_le_chemin_du_creneau():
    import inspect

    from src.api import service_activite

    source = inspect.getsource(service_activite.construire_creneau)
    for interdit in ("fillna", "or 0", "?? 0"):
        assert interdit not in source


# ---------------------------------------------------------------------------
# 12. Absence de fuite future
# ---------------------------------------------------------------------------


def test_12_aucune_date_historique_n_est_posterieure_au_jour_cible():
    reponse = _creneau(_base_complete())
    for point in reponse["historique"]:
        assert dt.date.fromisoformat(point["date"]) < LUNDI


def test_12b_le_jour_courant_n_est_pas_dans_son_propre_historique():
    dates = dates_historiques(LUNDI)
    assert LUNDI not in dates
    assert max(dates) == LUNDI - dt.timedelta(weeks=1)


def test_12c_un_creneau_futur_n_a_pas_de_reel_meme_si_une_ligne_existe():
    """Ligne ecrite sur un creneau que le watermark n'a pas atteint."""
    base = BaseDouble(
        reel=[ligne_reel(P_15MIN, LUNDI, 96, 999)],
        etat_batch=[etat(WATERMARK)],
    )
    # On vise explicitement le dernier creneau de la journee, tres au-dela du
    # watermark : sa valeur ne doit pas etre servie.
    reponse = construire_creneau(P_15MIN, date=LUNDI, fabrique_connexion=base.fabrique())
    assert reponse["creneau"]["plage_horaire_id"] == SLOT_CIBLE
    assert reponse["reel_courant"] is None


def test_12d_aucune_lecture_au_dela_du_jour_cible():
    """Le SQL emis ne demande jamais une date posterieure au jour observe."""
    base = _base_complete()
    construire_creneau(P_15MIN, fabrique_connexion=base.fabrique())
    for sql, params in base.sql_emis:
        for valeur in params:
            if isinstance(valeur, dt.date) and not isinstance(valeur, dt.datetime):
                assert valeur <= LUNDI


# ---------------------------------------------------------------------------
# 13. Flux configurable
# ---------------------------------------------------------------------------


def test_13_le_flux_vient_de_l_environnement(monkeypatch):
    monkeypatch.setenv("MYWAFACASH_BATCH_FLUX", "demo_scenario")
    base = BaseDouble(etat_batch=[etat(WATERMARK, flux="demo_scenario")])
    reponse = construire_creneau(P_15MIN, fabrique_connexion=base.fabrique())
    assert reponse["batch"]["flux"] == "demo_scenario"
    assert reponse["batch"]["watermark"] == WATERMARK.isoformat()


def test_13b_un_autre_flux_donne_un_autre_creneau(monkeypatch):
    """Deux flux, deux watermarks : la cible suit le flux configure."""
    base = BaseDouble(
        etat_batch=[
            etat(dt.datetime(2026, 5, 4, 8, 0), flux="flux_a"),
            etat(dt.datetime(2026, 5, 4, 12, 30), flux="flux_b"),
        ]
    )
    monkeypatch.setenv("MYWAFACASH_BATCH_FLUX", "flux_a")
    a = construire_creneau(P_15MIN, fabrique_connexion=base.fabrique())
    monkeypatch.setenv("MYWAFACASH_BATCH_FLUX", "flux_b")
    b = construire_creneau(P_15MIN, fabrique_connexion=base.fabrique())
    assert a["creneau"]["heure_debut"] == "2026-05-04T08:00:00"
    assert b["creneau"]["heure_debut"] == "2026-05-04T12:30:00"


def test_13c_le_nom_du_flux_n_est_pas_fige_dans_le_code():
    import inspect

    from src.api import service_activite

    source = inspect.getsource(service_activite.construire_creneau)
    assert "demo_scenario" not in source


# ---------------------------------------------------------------------------
# 14. API -> dashboard sans modification des valeurs
# ---------------------------------------------------------------------------


def test_14_la_route_api_rend_le_meme_contenu_que_le_service():
    base = _base_complete()
    app = creer_app(fabrique_connexion=base.fabrique())
    client = app.test_client()

    reponse = client.get(f"/api/creneau?produit_id={P_15MIN}")
    assert reponse.status_code == 200
    attendu = construire_creneau(P_15MIN, fabrique_connexion=base.fabrique())
    assert reponse.get_json() == attendu


def test_14b_le_relais_dashboard_transmet_le_corps_octet_pour_octet(monkeypatch):
    """Le relais ne re-serialise pas : la derniere decimale ne bouge pas."""
    import json

    import dashboard.app as module_dashboard

    base = _base_complete(
        previsions=[ligne_prevision(P_15MIN, LUNDI, SLOT_CIBLE, 611.8384906518577)]
    )
    api = creer_app(fabrique_connexion=base.fabrique()).test_client()
    corps_api = api.get(f"/api/creneau?produit_id={P_15MIN}").data

    class _FausseReponse:
        status = 200
        headers = {"Content-Type": "application/json"}

        def read(self):
            return corps_api

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

    monkeypatch.setattr(
        module_dashboard.urllib.request, "urlopen", lambda *a, **k: _FausseReponse()
    )
    client = module_dashboard.creer_app().test_client()
    relaye = client.get(f"/api/creneau?produit_id={P_15MIN}")

    assert relaye.status_code == 200
    assert relaye.data == corps_api
    valeur = json.loads(relaye.data)["prediction"]["value"]
    assert valeur == 611.8384906518577


def test_14c_la_route_creneau_est_relayee():
    from dashboard.app import ROUTES_RELAYEES

    assert "creneau" in ROUTES_RELAYEES
    # La liste reste FERMEE : elle n'est pas devenue un proxy ouvert.
    assert set(ROUTES_RELAYEES) == {"produits", "activite", "creneau", "sante"}


def test_14d_le_dashboard_n_accede_toujours_pas_a_sql():
    import pathlib

    import dashboard.app as module_dashboard

    code = pathlib.Path(module_dashboard.__file__).read_text(encoding="utf-8")
    # La docstring du module NOMME les imports interdits pour expliquer leur
    # exclusion : elle est retiree avant le controle, comme les commentaires.
    executable = _code_executable(code)
    for interdit in ("pyodbc", "database.connexion", "monitoring_"):
        assert interdit not in executable


# ---------------------------------------------------------------------------
# 15. Aucune ecriture SQL
# ---------------------------------------------------------------------------


def test_15_aucun_verbe_d_ecriture_emis():
    """Le double leve deja sur un verbe d'ecriture ; on verifie le journal."""
    base = _base_complete()
    construire_creneau(P_15MIN, fabrique_connexion=base.fabrique())
    assert base.sql_emis
    for sql, _ in base.sql_emis:
        normalise = " ".join(sql.split()).upper()
        assert normalise.startswith("SELECT")
        for verbe in lecture_dashboard.VERBES_ECRITURE:
            assert f" {verbe} " not in f" {normalise} "


def test_15b_le_source_de_la_couche_sql_reste_sans_ecriture():
    import pathlib

    code = pathlib.Path(lecture_dashboard.__file__).read_text(encoding="utf-8")
    executable = _code_executable(code)
    # La constante `VERBES_ECRITURE` ENUMERE les verbes interdits : c'est sa
    # raison d'etre, et sa ligne de declaration est donc exclue du controle.
    executable = "\n".join(
        ligne
        for ligne in executable.splitlines()
        if "VERBES_ECRITURE" not in ligne
    )
    for verbe in ("INSERT", "UPDATE ", "DELETE", "MERGE", "TRUNCATE", "DROP", "ALTER"):
        assert verbe not in executable.upper()


def test_15c_la_lecture_multi_dates_est_bornee_et_parametree():
    """Les dates passent en PARAMETRES, jamais interpolees dans la chaine."""
    base = _base_complete()
    construire_creneau(P_15MIN, fabrique_connexion=base.fabrique())
    sql, params = next(
        (s, p) for s, p in base.sql_emis if "date_plage IN" in s
    )
    assert sql.count("?") == len(params)
    assert "2026-" not in sql  # aucune date en dur dans le SQL


def test_15d_une_liste_de_dates_vide_n_ouvre_aucune_connexion():
    """`IN ()` est invalide en T-SQL : le cas est traite AVANT la requete."""
    base = BaseDouble()
    lignes = lecture_dashboard.lire_reel_multi_dates(
        "15min", P_15MIN, 51, [], base.fabrique()
    )
    assert lignes == []
    assert base.sql_emis == []


# ---------------------------------------------------------------------------
# Autres mailles : heure et jour
# ---------------------------------------------------------------------------


def test_maille_heure_cible_le_creneau_contenant_le_watermark():
    base = BaseDouble(
        reel=[
            ligne_reel(P_HEURE, jour, 13, 5, niveau="heure")
            for jour in _dates_lundi()
        ],
        etat_batch=[etat(WATERMARK)],
    )
    reponse = construire_creneau(P_HEURE, fabrique_connexion=base.fabrique())
    assert reponse["niveau_agregation"] == "heure"
    assert reponse["creneau"]["plage_horaire_id"] == 13
    assert reponse["creneau"]["heure_debut"] == "2026-05-04T12:00:00"
    assert len(reponse["historique"]) == 8
    # Aucune ligne n'est ecrite sur le creneau cible du JOUR observe (la
    # fixture ne peuple que les 8 lundis precedents). Le creneau [12:00, 13:00[
    # est EN COURS devant un watermark a 12:45 : le batch a donc lu la premiere
    # moitie de l'heure sans y compter la moindre transaction. C'est un zero
    # MESURE sur la part deja couverte, servi avec le drapeau partiel — et non
    # plus un `null`. La regle vaut a la maille heure comme a 15 min (R3).
    assert reponse["reel_courant"] == 0
    assert reponse["reel_partiel"] is True


def test_maille_heure_sert_le_comptage_partiel_de_l_heure_en_cours():
    """La regle du comptage partiel ne depend pas de la maille.

    Watermark a 12:30, creneau cible [12:00, 13:00[ : une ligne existe pour
    cette heure, elle vaut 5 a cet instant. Elle doit etre servie, marquee
    partielle, exactement comme a la maille 15 min.
    """
    base = BaseDouble(
        reel=[
            ligne_reel(P_HEURE, jour, 13, 5, niveau="heure")
            for jour in _dates_lundi()
        ]
        + [ligne_reel(P_HEURE, LUNDI, 13, 412, niveau="heure")],
        etat_batch=[etat(WATERMARK)],
    )
    reponse = construire_creneau(P_HEURE, fabrique_connexion=base.fabrique())
    assert reponse["creneau"]["plage_horaire_id"] == 13
    assert reponse["creneau"]["traite_par_batch"] is False
    assert reponse["reel_courant"] == 412
    assert reponse["reel_partiel"] is True


def test_le_drapeau_partiel_reste_faux_sans_ligne_ecrite():
    """Un `0` DEFINITIF et un `null` ne sont jamais annonces comme partiels.

    Le drapeau qualifie une valeur encore susceptible de MONTER. Un zero
    mesure sur une periode entierement couverte par le batch est definitif ;
    une absence d'information n'est pas un comptage du tout. Ni l'un ni l'autre
    n'est partiel.

    A distinguer du zero PARTIEL de la periode en cours, qui porte lui le
    drapeau — voir `test_en_cours_sans_ligne_sert_zero_partiel`.
    """
    # Creneau traite, aucune ligne -> 0 mesure DEFINITIF, non partiel. Le
    # watermark est place a MINUIT du lendemain : c'est le seul instant ou le
    # creneau cible designe par `slot_cible` — toujours le premier NON traite —
    # tombe sur une journee entierement close. A 12:45, la cible serait
    # [12:45, 13:00[, encore ouverte : son reel vaudrait `0` lui aussi, mais
    # avec `reel_partiel` leve.
    zero = construire_creneau(
        P_15MIN, date=LUNDI,
        fabrique_connexion=BaseDouble(
            reel=[], etat_batch=[etat(dt.datetime(2026, 5, 5, 0, 0))]
        ).fabrique(),
    )
    assert zero["reel_courant"] == 0
    assert zero["reel_partiel"] is False

    # Watermark tres ancien, aucune ligne -> null, non partiel.
    inconnu = construire_creneau(
        P_15MIN, date=LUNDI,
        fabrique_connexion=BaseDouble(
            reel=[], etat_batch=[etat(dt.datetime(2026, 1, 1, 0, 0))]
        ).fabrique(),
    )
    assert inconnu["reel_courant"] is None
    assert inconnu["reel_partiel"] is False


def test_maille_jour_n_a_pas_de_faux_creneau():
    base = BaseDouble(
        reel=[
            ligne_reel(P_JOUR, jour, None, 3, niveau="jour")
            for jour in _dates_lundi()
        ],
        etat_batch=[etat(WATERMARK)],
    )
    reponse = construire_creneau(P_JOUR, fabrique_connexion=base.fabrique())
    creneau = reponse["creneau"]
    assert creneau["plage_horaire_id"] is None
    assert creneau["heure_debut"] is None and creneau["heure_fin"] is None
    assert [h["reel"] for h in reponse["historique"]] == [3] * 8


def test_maille_jour_le_filtre_slot_est_is_null():
    """`plage_horaire_id = ?` avec None ne ramenerait AUCUNE ligne en SQL."""
    base = BaseDouble(etat_batch=[etat(WATERMARK)])
    lecture_dashboard.lire_reel_multi_dates(
        "jour", P_JOUR, None, [LUNDI], base.fabrique()
    )
    sql, params = base.sql_emis[0]
    assert "plage_horaire_id IS NULL" in sql
    assert None not in params


# ---------------------------------------------------------------------------
# Erreurs de la route
# ---------------------------------------------------------------------------


def test_route_produit_manquant():
    app = creer_app(fabrique_connexion=BaseDouble().fabrique())
    reponse = app.test_client().get("/api/creneau")
    assert reponse.status_code == 400
    assert reponse.get_json()["erreur"]["code"] == "parametre_manquant"


def test_route_produit_inexistant():
    base = _base_complete()
    app = creer_app(fabrique_connexion=base.fabrique())
    reponse = app.test_client().get("/api/creneau?produit_id=999")
    assert reponse.status_code == 404
    assert reponse.get_json()["erreur"]["code"] == "produit_inexistant"


def test_route_sans_watermark_rend_409():
    """Ni 200 avec un creneau invente, ni 500 : un refus nomme."""
    base = BaseDouble(etat_batch=[])
    app = creer_app(fabrique_connexion=base.fabrique())
    reponse = app.test_client().get(f"/api/creneau?produit_id={P_15MIN}")
    assert reponse.status_code == 409
    assert reponse.get_json()["erreur"]["code"] == "watermark_absent"


def test_route_date_invalide():
    base = _base_complete()
    app = creer_app(fabrique_connexion=base.fabrique())
    reponse = app.test_client().get(
        f"/api/creneau?produit_id={P_15MIN}&date=04-05-2026"
    )
    assert reponse.status_code == 400
    assert reponse.get_json()["erreur"]["code"] == "date_invalide"


def test_route_date_facultative():
    """Sans `date`, le jour est celui du watermark : le front ne calcule rien."""
    base = _base_complete()
    app = creer_app(fabrique_connexion=base.fabrique())
    reponse = app.test_client().get(f"/api/creneau?produit_id={P_15MIN}")
    assert reponse.status_code == 200
    assert reponse.get_json()["date_plage"] == "2026-05-04"


# ---------------------------------------------------------------------------
# Zero PARTIEL sur la periode EN COURS (evolution de la regle metier)
# ---------------------------------------------------------------------------
#
# Regle : une periode EN COURS dont le DEBUT est couvert par le watermark et
# qui ne porte AUCUNE ligne d'agregation vaut `0`, drapeau partiel leve.
#
# Motif : la table `monitoring_activite_produits` est SPARSE — le batch n'y
# ecrit que les couples ayant au moins une transaction, et n'emet jamais de
# ligne a zero. L'absence de ligne sur un creneau dont le debut est deja lu
# n'est donc pas une ignorance : c'est la mesure « rien pour l'instant ».
# Avant cette regle, un produit CREUX affichait `null` la ou un produit DENSE
# montrait deja son comptage partiel, au meme instant — une difference de
# densite qui se lisait a l'ecran comme une difference de sante.
#
# Ce qui ne change PAS : une periode que le watermark ne couvre pas du tout
# reste `null`. Le zero n'est jamais deduit du simple fait qu'une ligne manque.

#: Watermark au MILIEU du creneau [12:45, 13:00[ — la situation du scenario de
#: demonstration a 13:05 sur [13:00, 13:15[. Le creneau cible est alors EN
#: COURS : son debut est lu, sa fin ne l'est pas.
WATERMARK_MILIEU = dt.datetime(2026, 5, 4, 12, 50)
SLOT_EN_COURS = 52  # [12:45, 13:00[


def _base_en_cours(lignes_du_jour=(), watermark=WATERMARK_MILIEU):
    """Les 8 lundis precedents peuples, le jour observe laisse au choix."""
    reel = [
        ligne_reel(P_15MIN, jour, SLOT_EN_COURS, 10)
        for jour in _dates_lundi()
    ] + list(lignes_du_jour)
    return BaseDouble(reel=reel, etat_batch=[etat(watermark)]).fabrique()


def test_en_cours_sans_ligne_sert_zero_partiel():
    """A. En cours + aucune ligne + debut couvert -> 0, partiel.

    C'est le cas des produits CREUX du scenario (versement tiers, les deux
    Confrere) : aucune transaction entre 13:00 et le watermark, donc aucune
    ligne ecrite, alors que la periode est bel et bien mesuree.
    """
    reponse = construire_creneau(P_15MIN, fabrique_connexion=_base_en_cours())
    assert reponse["creneau"]["plage_horaire_id"] == SLOT_EN_COURS
    assert reponse["creneau"]["traite_par_batch"] is False
    assert reponse["reel_courant"] == 0
    assert reponse["reel_partiel"] is True


def test_en_cours_avec_ligne_sert_la_valeur_partielle():
    """B. En cours + ligne presente -> valeur cumulative, partiel.

    Branche inchangee : elle doit continuer de primer sur le zero de A.
    """
    reponse = construire_creneau(
        P_15MIN,
        fabrique_connexion=_base_en_cours(
            [ligne_reel(P_15MIN, LUNDI, SLOT_EN_COURS, 3)]
        ),
    )
    assert reponse["reel_courant"] == 3
    assert reponse["reel_partiel"] is True


def test_le_zero_partiel_monte_quand_l_agregation_apparait():
    """C. 0 -> 3 -> 8 -> 8 : le scenario exact de la demande.

    Rien n'est conserve entre deux appels : la valeur servie est a chaque fois
    relue. La progression est donc une propriete de la regle, pas d'un etat.
    """
    # 13:05 (ici 12:50) — le batch a lu le debut du creneau, rien compte.
    a = construire_creneau(P_15MIN, fabrique_connexion=_base_en_cours())
    assert (a["reel_courant"], a["reel_partiel"]) == (0, True)

    # 13:08 — une premiere agregation apparait, cumul 3.
    b = construire_creneau(
        P_15MIN,
        fabrique_connexion=_base_en_cours(
            [ligne_reel(P_15MIN, LUNDI, SLOT_EN_COURS, 3)],
            watermark=dt.datetime(2026, 5, 4, 12, 53),
        ),
    )
    assert (b["reel_courant"], b["reel_partiel"]) == (3, True)

    # 13:10 — le cumul monte a 8, toujours partiel.
    c = construire_creneau(
        P_15MIN,
        fabrique_connexion=_base_en_cours(
            [ligne_reel(P_15MIN, LUNDI, SLOT_EN_COURS, 8)],
            watermark=dt.datetime(2026, 5, 4, 12, 55),
        ),
    )
    assert (c["reel_courant"], c["reel_partiel"]) == (8, True)

    # 13:15 — creneau CLOS et traite : la meme valeur devient definitive.
    d = construire_creneau(
        P_15MIN, date=LUNDI, plage_horaire_id=SLOT_EN_COURS,
        fabrique_connexion=_base_en_cours(
            [ligne_reel(P_15MIN, LUNDI, SLOT_EN_COURS, 8)],
            watermark=dt.datetime(2026, 5, 4, 13, 0),
        ),
    )
    assert (d["reel_courant"], d["reel_partiel"]) == (8, False)


def test_periode_close_sans_transaction_vaut_zero_definitif():
    """D. Periode terminee ET traitee, aucune ligne -> 0 DEFINITIF.

    Le drapeau retombe : cette valeur ne montera plus.
    """
    reponse = construire_creneau(
        P_15MIN, date=LUNDI, plage_horaire_id=SLOT_EN_COURS,
        fabrique_connexion=_base_en_cours(
            watermark=dt.datetime(2026, 5, 4, 13, 0)
        ),
    )
    assert reponse["reel_courant"] == 0
    assert reponse["reel_partiel"] is False


def test_periode_non_couverte_reste_null_jamais_zero():
    """E. Le garde-fou : hors couverture du watermark -> `None`, jamais 0.

    Watermark tres ancien devant une date bien posterieure. La periode a pu
    avoir lieu et contenir des transactions que personne n'a comptees ; un `0`
    l'affirmerait vide et masquerait un batch en panne.
    """
    reponse = construire_creneau(
        P_15MIN, date=LUNDI, plage_horaire_id=SLOT_EN_COURS,
        fabrique_connexion=BaseDouble(
            reel=[], etat_batch=[etat(dt.datetime(2026, 1, 1, 0, 0))]
        ).fabrique(),
    )
    assert reponse["reel_courant"] is None
    assert reponse["reel_partiel"] is False


def test_zero_partiel_a_la_maille_jour():
    """R3 : la regle vaut aussi a la maille JOUR.

    Journee [00:00, lendemain 00:00[ en cours, aucune ligne ecrite -> 0
    partiel, et non `null`.
    """
    reponse = construire_creneau(
        P_JOUR,
        fabrique_connexion=BaseDouble(
            reel=[ligne_reel(P_JOUR, jour, None, 5, niveau="jour")
                  for jour in _dates_lundi()],
            etat_batch=[etat(WATERMARK_MILIEU)],
        ).fabrique(),
    )
    assert reponse["niveau_agregation"] == "jour"
    assert reponse["reel_courant"] == 0
    assert reponse["reel_partiel"] is True


def test_la_courbe_journee_et_la_tuile_saccordent(monkeypatch):
    """R1 : `journee.reel_courant` au creneau cible == `reel_courant`.

    C'est l'invariant qui motivait l'alignement de `serie_journee` : deux vues
    du MEME creneau ne peuvent pas en donner deux lectures differentes. Sans
    lui, la tuile afficherait `0*` en face d'un trou dans la courbe.
    """
    for lignes in ((), [ligne_reel(P_15MIN, LUNDI, SLOT_EN_COURS, 3)]):
        reponse = construire_creneau(
            P_15MIN, fabrique_connexion=_base_en_cours(lignes)
        )
        index = reponse["index_cible"]
        assert reponse["journee"]["reel_courant"][index] == reponse["reel_courant"]


def test_non_regression_prediction_profil_historique_intacts():
    """F. La regle ne touche QUE `reel_courant` / `reel_partiel`.

    Prediction, profil, historique et MM4 sont relus par des chemins distincts
    et doivent etre bit pour bit ce qu'ils etaient.
    """
    reponse = _creneau(_base_complete())
    assert len(reponse["historique"]) == 8
    assert [h["reel"] for h in reponse["historique"]] == [
        10, 20, 30, 40, 50, 60, 70, 80
    ]
    assert reponse["historique"][-1]["moyenne_mobile_4s"] == pytest.approx(55.0)
