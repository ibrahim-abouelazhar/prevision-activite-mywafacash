"""Moyenne mobile 4 semaines sur l'axe des observations (etape P9-11).

Ce que cette etape prouve
-------------------------
P9-5 rend UN creneau replace dans son historique : 8 occurrences du meme jour
de semaine, puis le jour observe. Cet axe repond a « ce creneau est-il
habituel ? » en montrant huit points bruts, mais il ne porte aucune REFERENCE
contre laquelle les lire.

P9-11 ajoute cette reference : pour CHACUNE des 8 observations, la moyenne des
4 occurrences hebdomadaires qui la precedent.

    MM4(D) = moyenne( V(D-7), V(D-14), V(D-21), V(D-28) )

Ce n'est PAS une moyenne unique calculee sur les 8 semaines : c'est une serie
de 8 valeurs, chacune ayant sa propre fenetre. La MM4 de la plus ancienne
observation regarde 4 semaines encore avant elle — d'ou DOUZE dates lues pour
huit rendues.

Trois grandeurs voisines par le nom, distinctes par la definition, et qu'aucun
test ne doit laisser se confondre :

    MM4 (ici)      4 occurrences du meme jour de semaine, RECALCULEE a la
                   lecture, une valeur par observation
    profil batch   `monitoring_profils_produits.nb_transactions_moyen`, LU,
                   resume 8 semaines, indexe SANS date
    mm7 / mm56     regles de Classe 2, jours CONSECUTIFS, deux produits

Ces tests tournent SANS base : la `BaseDouble` permet de retirer une occurrence
precise et d'observer la MM4 se replier sur les disponibles — ce qu'une base
figee ne montrerait pas.
"""

from __future__ import annotations

import datetime as dt

import pytest

from src.api.app import creer_app
from src.api.service_activite import (
    CYCLES_MOYENNE_MOBILE,
    SEMAINES_HISTORIQUE,
    construire_creneau,
    moyenne_disponibles,
)
from tests.double_lecture_api import (
    BaseDouble,
    ligne_prevision,
    ligne_profil,
    ligne_reel,
)

LUNDI = dt.date(2026, 5, 4)
P_15MIN = 10
P_HEURE = 43
P_JOUR = 28

FLUX = "flux_test"
WATERMARK = dt.datetime(2026, 5, 4, 12, 30)
SLOT_CIBLE = 51
SLOT_HEURE = 13


def etat(watermark=WATERMARK, flux=FLUX):
    return {"flux": flux, "watermark_date_op": watermark, "maj_le": watermark}


@pytest.fixture(autouse=True)
def _flux_de_test(monkeypatch):
    monkeypatch.setenv("MYWAFACASH_BATCH_FLUX", FLUX)


def _dates(nombre=12):
    """Les `nombre` lundis precedant la cible, du plus ancien au plus recent."""
    return [LUNDI - dt.timedelta(weeks=k) for k in range(nombre, 0, -1)]


def _base(valeurs: dict, niveau="15min", produit=P_15MIN, slot=SLOT_CIBLE):
    """Une base ou `valeurs` associe une date a son `nb_transactions`.

    Une date ABSENTE du dictionnaire n'a aucune ligne en base : c'est le cas
    sparse, que le trilemme resout selon le watermark et non selon un defaut.
    """
    reel = [
        ligne_reel(produit, jour, slot, nb, niveau=niveau)
        for jour, nb in valeurs.items()
    ]
    return BaseDouble(
        reel=reel,
        previsions=[ligne_prevision(produit, LUNDI, slot, 611.84, niveau=niveau)],
        profils=[
            ligne_profil(produit, slot, jour_semaine=0, moyen=97.625, niveau=niveau)
        ],
        etat_batch=[etat()],
    )


def _creneau(base, produit=P_15MIN, **kw):
    return construire_creneau(produit, fabrique_connexion=base.fabrique(), **kw)


def _mm4(reponse):
    return [point["moyenne_mobile_4s"] for point in reponse["historique"]]


# ---------------------------------------------------------------------------
# 1. La regle D-043, isolee de tout SQL
# ---------------------------------------------------------------------------


def test_01a_quatre_valeurs_presentes():
    assert moyenne_disponibles([10, 20, 30, 40]) == 25.0


def test_01b_une_valeur_manquante_moyenne_sur_les_disponibles():
    """D-043 : la moyenne porte sur les TROIS restantes, pas sur quatre."""
    assert moyenne_disponibles([10, None, 30, 40]) == pytest.approx(80 / 3)


def test_01c_deux_valeurs_manquantes():
    assert moyenne_disponibles([10, None, None, 40]) == 25.0


def test_01d_trois_valeurs_manquantes_ne_sont_pas_un_refus():
    """Aucun seuil minimum n'est pose : une seule occurrence suffit (D-043).

    Exiger les quatre rendrait la MM4 indefinie apres le moindre incident et
    avantagerait artificiellement la reference metier sur ces periodes — ce que
    D-043 refuse explicitement.
    """
    assert moyenne_disponibles([None, None, None, 40]) == 40.0


def test_01e_quatre_valeurs_absentes_donnent_none():
    assert moyenne_disponibles([None, None, None, None]) is None


def test_01f_un_zero_mesure_participe_a_la_moyenne():
    """Le `0` est un comptage, pas une absence : il tire la moyenne vers le bas.

    C'est la distinction que tout le contrat zero/`None` du projet existe pour
    preserver. La confondre ferait remonter la moyenne de 25 a 26,67.
    """
    assert moyenne_disponibles([10, 0, 30, 40]) == 20.0
    assert moyenne_disponibles([10, 0, 30, 40]) != moyenne_disponibles([10, None, 30, 40])


def test_01g_le_nombre_de_cycles_suit_la_configuration():
    """La constante du service ne diverge pas de `config/config.yaml`.

    Elle y est redite plutot qu'importee — `src.models.baseline` tire scipy et
    MLflow — mais une redite non verrouillee finit par diverger.
    """
    from src.config_loader import load_config

    config = load_config()
    assert CYCLES_MOYENNE_MOBILE == int(config["metriques"]["cycles_moyenne_mobile"])


# ---------------------------------------------------------------------------
# 2. Douze dates LUES, huit RENDUES
# ---------------------------------------------------------------------------


def test_02a_douze_dates_sont_lues():
    base = _base({jour: 10 for jour in _dates()})
    _creneau(base)
    multi = [(s, p) for s, p in base.sql_emis if "date_plage IN" in s]
    assert multi, "aucune lecture multi-dates emise"
    _, params = multi[0]
    assert set(params[3:]) == set(_dates(12))
    assert len(params[3:]) == SEMAINES_HISTORIQUE + CYCLES_MOYENNE_MOBILE == 12


def test_02b_seules_huit_observations_sont_exposees():
    """L'axe du dashboard ne passe pas de 9 a 13 positions."""
    reponse = _creneau(_base({jour: 10 for jour in _dates()}))
    assert len(reponse["historique"]) == 8
    assert [p["date"] for p in reponse["historique"]] == [
        j.isoformat() for j in _dates(8)
    ]


def test_02c_les_quatre_dates_d_amorcage_n_apparaissent_nulle_part():
    """Elles servent au calcul, jamais a l'affichage."""
    reponse = _creneau(_base({jour: 10 for jour in _dates()}))
    amorcage = {j.isoformat() for j in _dates(12)[:4]}
    rendues = {p["date"] for p in reponse["historique"]}
    rendues |= {p["date"] for p in reponse["journee"]["historique"]}
    assert not (rendues & amorcage)


def test_02d_chaque_observation_porte_sa_propre_mm4():
    """Huit valeurs, pas une seule repetee huit fois."""
    # Une forme croissante : chaque MM4 doit differer de la precedente.
    base = _base({jour: 10 * (rang + 1) for rang, jour in enumerate(_dates())})
    valeurs = _mm4(_creneau(base))
    assert len(valeurs) == 8
    assert all(v is not None for v in valeurs)
    assert len(set(valeurs)) == 8, "la MM4 est constante : ce n'est pas une MM4"


def test_02e_la_mm4_vaut_la_moyenne_des_quatre_precedentes():
    """La propriete centrale, verifiee date par date contre la definition."""
    valeurs_par_date = {jour: 10 * (rang + 1) for rang, jour in enumerate(_dates())}
    reponse = _creneau(_base(valeurs_par_date))
    for point in reponse["historique"]:
        jour = dt.date.fromisoformat(point["date"])
        attendu = moyenne_disponibles(
            [
                valeurs_par_date.get(jour - dt.timedelta(weeks=k))
                for k in range(CYCLES_MOYENNE_MOBILE, 0, -1)
            ]
        )
        assert point["moyenne_mobile_4s"] == pytest.approx(attendu), point["date"]


# ---------------------------------------------------------------------------
# 3. Anti-fuite
# ---------------------------------------------------------------------------


def test_03a_aucune_date_lue_n_est_posterieure_a_la_cible():
    base = _base({jour: 10 for jour in _dates()})
    _creneau(base)
    for _, params in base.sql_emis:
        for valeur in params:
            if isinstance(valeur, dt.datetime):
                assert valeur.date() <= LUNDI
            elif isinstance(valeur, dt.date):
                assert valeur <= LUNDI


def test_03b_la_mm4_n_utilise_jamais_l_observation_elle_meme():
    """Une observation isolee, sans passe, n'a pas de MM4.

    Si la MM4 s'incluait, elle vaudrait la valeur du jour et serait non nulle.
    """
    plus_ancienne = _dates(8)[0]
    reponse = _creneau(_base({plus_ancienne: 999}))
    premier = reponse["historique"][0]
    assert premier["date"] == plus_ancienne.isoformat()
    assert premier["reel"] == 999
    # Les 4 dates d'amorcage sont anterieures au watermark, donc TRAITEES : le
    # trilemme les resout a 0, et la MM4 vaut 0 — surtout pas 999.
    assert premier["moyenne_mobile_4s"] == 0.0


def test_03c_la_mm4_ignore_le_jour_observe():
    """Le reel du jour cible n'entre dans aucune MM4."""
    valeurs = {jour: 10 for jour in _dates()}
    sans = _mm4(_creneau(_base(valeurs)))
    avec = _mm4(_creneau(_base({**valeurs, LUNDI: 5000})))
    assert sans == avec


# ---------------------------------------------------------------------------
# 4. Le trilemme, en amont de D-043
# ---------------------------------------------------------------------------


def test_04a_une_occurrence_non_traitee_est_exclue_et_non_comptee_zero():
    """Watermark recule : les dates au-dela ne sont plus affirmees traitees.

    C'est le coeur du contrat zero/`None`. Une occurrence dont le batch n'a
    rien dit doit sortir du denominateur, pas y entrer comme un zero.
    """
    # Watermark tres ancien : AUCUNE des 12 dates n'est traitee.
    base = BaseDouble(
        reel=[],
        previsions=[],
        profils=[],
        etat_batch=[etat(dt.datetime(2026, 1, 1, 0, 0))],
    )
    reponse = construire_creneau(
        P_15MIN, date=LUNDI, plage_horaire_id=SLOT_CIBLE,
        fabrique_connexion=base.fabrique(),
    )
    # Rien n'est traite et rien n'est ecrit : tout est inconnu, pas zero.
    assert all(p["reel"] is None for p in reponse["historique"])
    assert all(p["moyenne_mobile_4s"] is None for p in reponse["historique"])


def test_04b_une_date_traitee_et_absente_compte_pour_zero():
    """L'autre branche du trilemme : le batch a couvert, il n'a rien vu."""
    dates = _dates(12)
    # Seule la plus recente des 4 sources de la derniere observation porte une
    # valeur ; les 3 autres sont absentes MAIS traitees, donc valent 0.
    derniere = _dates(8)[-1]
    sources = [derniere - dt.timedelta(weeks=k) for k in (4, 3, 2, 1)]
    base = _base({sources[-1]: 40})
    reponse = _creneau(base)
    assert reponse["historique"][-1]["moyenne_mobile_4s"] == pytest.approx(10.0)
    assert dates  # les 12 dates existent bien comme donnees de travail


def test_04c_un_zero_ecrit_et_un_zero_deduit_se_valent():
    """Le trilemme rend `0` ; que la ligne existe a 0 ou manque ne change rien."""
    derniere = _dates(8)[-1]
    sources = [derniere - dt.timedelta(weeks=k) for k in (4, 3, 2, 1)]
    ecrits = _creneau(_base({j: 0 for j in sources}))
    deduits = _creneau(_base({}))
    assert (
        ecrits["historique"][-1]["moyenne_mobile_4s"]
        == deduits["historique"][-1]["moyenne_mobile_4s"]
        == 0.0
    )


# ---------------------------------------------------------------------------
# 5. Les trois mailles
# ---------------------------------------------------------------------------


def test_05a_maille_15min():
    base = _base({jour: 20 for jour in _dates()})
    reponse = _creneau(base)
    assert reponse["niveau_agregation"] == "15min"
    assert all(p["moyenne_mobile_4s"] == 20.0 for p in reponse["historique"])


def test_05b_maille_heure():
    base = _base(
        {jour: 20 for jour in _dates()},
        niveau="heure", produit=P_HEURE, slot=SLOT_HEURE,
    )
    reponse = _creneau(base, produit=P_HEURE)
    assert reponse["niveau_agregation"] == "heure"
    assert all(p["moyenne_mobile_4s"] == 20.0 for p in reponse["historique"])


def test_05c_maille_jour_slot_null():
    """Au jour, la journee EST le creneau : `plage_horaire_id` vaut `NULL`.

    Le SQL doit alors porter `IS NULL` et non `= ?` — un `= NULL` ne ramenerait
    aucune ligne, et la MM4 serait silencieusement nulle partout.
    """
    base = _base(
        {jour: 20 for jour in _dates()},
        niveau="jour", produit=P_JOUR, slot=None,
    )
    reponse = _creneau(base, produit=P_JOUR)
    assert reponse["niveau_agregation"] == "jour"
    assert reponse["creneau"]["plage_horaire_id"] is None
    assert all(p["moyenne_mobile_4s"] == 20.0 for p in reponse["historique"])

    multi = [(s, p) for s, p in base.sql_emis if "date_plage IN" in s]
    sql, params = multi[0]
    assert "PLAGE_HORAIRE_ID IS NULL" in " ".join(sql.split()).upper()
    # Sans parametre de slot : (niveau, produit, *dates)
    assert len(params) == 2 + 12


def test_05d_les_trois_mailles_utilisent_les_memes_dates():
    """La maille change la granularite de la valeur, jamais le calendrier."""
    attendues = set(_dates(12))
    for niveau, produit, slot in (
        ("15min", P_15MIN, SLOT_CIBLE),
        ("heure", P_HEURE, SLOT_HEURE),
        ("jour", P_JOUR, None),
    ):
        base = _base({}, niveau=niveau, produit=produit, slot=slot)
        _creneau(base, produit=produit)
        multi = [(s, p) for s, p in base.sql_emis if "date_plage IN" in s]
        _, params = multi[0]
        dates = {v for v in params if isinstance(v, dt.date)}
        assert dates == attendues, niveau


# ---------------------------------------------------------------------------
# 6. Le selecteur libre
# ---------------------------------------------------------------------------


def test_06a_mode_automatique():
    """Sans `date` ni `plage_horaire_id`, le watermark designe la cible."""
    reponse = _creneau(_base({jour: 10 for jour in _dates()}))
    assert reponse["creneau"]["plage_horaire_id"] == SLOT_CIBLE
    assert len(_mm4(reponse)) == 8


def test_06b_plage_choisie_manuellement():
    autre = 20
    base = _base({jour: 10 for jour in _dates()}, slot=autre)
    reponse = _creneau(base, plage_horaire_id=autre)
    assert reponse["creneau"]["plage_horaire_id"] == autre
    assert all(p["moyenne_mobile_4s"] == 10.0 for p in reponse["historique"])


def test_06c_date_choisie_manuellement():
    """Une autre date deplace l'axe ET les 12 dates de travail."""
    cible = LUNDI - dt.timedelta(weeks=1)
    base = _base({jour: 10 for jour in _dates()})
    reponse = _creneau(base, date=cible)
    assert reponse["date_plage"] == cible.isoformat()
    attendues = {cible - dt.timedelta(weeks=k) for k in range(12, 0, -1)}
    multi = [(s, p) for s, p in base.sql_emis if "date_plage IN" in s]
    _, params = multi[0]
    assert {v for v in params if isinstance(v, dt.date)} == attendues


# ---------------------------------------------------------------------------
# 7. Non-regression : ce que P9-11 ne doit PAS toucher
# ---------------------------------------------------------------------------


def test_07a_journee_historique_reste_a_huit():
    """La vue JOURNEE de P9-7 ne suit pas la profondeur elargie.

    C'est le risque central de l'etape : `dates` est partagee avec le bloc
    journee. L'elargir a 12 ferait de `moyenne_8_semaines` une moyenne DOUZE
    semaines, sous son nom de huit.
    """
    reponse = _creneau(_base({jour: 10 for jour in _dates()}))
    assert len(reponse["journee"]["historique"]) == 8


def test_07b_la_moyenne_8_semaines_porte_bien_sur_huit_occurrences():
    """Verifiee par recalcul, et non sur la seule foi de la longueur."""
    reponse = _creneau(_base({jour: 10 for jour in _dates()}))
    journee = reponse["journee"]
    for index, moyenne in enumerate(journee["moyenne_8_semaines"]):
        valeurs = [
            jour["valeurs"][index]
            for jour in journee["historique"]
            if jour["valeurs"][index] is not None
        ]
        assert len(valeurs) <= 8
        attendu = sum(valeurs) / len(valeurs) if valeurs else None
        assert moyenne == attendu, index


def test_07c_mm4_et_profil_batch_restent_distincts():
    """Deux grandeurs, deux cles, deux valeurs. Jamais confondues."""
    # Profil a 97,625 ; les observations a 10 : la MM4 ne peut pas valoir le profil.
    reponse = _creneau(_base({jour: 10 for jour in _dates()}))
    assert reponse["profil"]["nb_transactions_moyen"] == 97.625
    assert all(p["moyenne_mobile_4s"] == 10.0 for p in reponse["historique"])


def test_07d_la_prediction_est_inchangee():
    """La MM4 est une baseline INDEPENDANTE de la prevision."""
    reponse = _creneau(_base({jour: 10 for jour in _dates()}))
    assert reponse["prediction"]["value"] == pytest.approx(611.84)
    assert reponse["prediction"]["statut"] == "ok"


def test_07e_la_mm4_ne_lit_ni_prediction_ni_profil():
    """Aucune MM4 ne bouge quand la prevision ou le profil change."""
    valeurs = {jour: 10 for jour in _dates()}
    normale = _base(valeurs)
    autre = _base(valeurs)
    autre.previsions = [ligne_prevision(P_15MIN, LUNDI, SLOT_CIBLE, 99999.0)]
    autre.profils = [ligne_profil(P_15MIN, SLOT_CIBLE, jour_semaine=0, moyen=99999.0)]
    assert _mm4(_creneau(normale)) == _mm4(_creneau(autre))


def test_07f_le_reel_des_observations_est_inchange():
    valeurs = {jour: 10 * (rang + 1) for rang, jour in enumerate(_dates())}
    reponse = _creneau(_base(valeurs))
    for point in reponse["historique"]:
        jour = dt.date.fromisoformat(point["date"])
        assert point["reel"] == valeurs[jour]


# ---------------------------------------------------------------------------
# 8. Le contrat de la route, et le front
# ---------------------------------------------------------------------------


def test_08a_la_route_expose_la_cle():
    base = _base({jour: 10 for jour in _dates()})
    app = creer_app(fabrique_connexion=base.fabrique())
    reponse = app.test_client().get(f"/api/creneau?produit_id={P_15MIN}")
    assert reponse.status_code == 200
    historique = reponse.get_json()["historique"]
    assert len(historique) == 8
    assert all("moyenne_mobile_4s" in p for p in historique)


def test_08b_le_javascript_consomme_la_cle_sans_la_recalculer():
    """Le front LIT `moyenne_mobile_4s` ; il ne fabrique aucune moyenne.

    La recalculer en JS creerait une seconde definition de la MM4, libre de
    diverger : le front n'a ni les 4 dates d'amorcage, ni le watermark que
    reclame le trilemme.
    """
    import pathlib
    import re

    code = pathlib.Path("dashboard/static/js/dashboard.js").read_text(encoding="utf-8")
    # Retire les commentaires : ils NOMMENT les raccourcis interdits pour
    # expliquer pourquoi ils le sont.
    executable = re.sub(r"/\*.*?\*/", "", code, flags=re.S)
    executable = "\n".join(
        ligne for ligne in executable.splitlines()
        if not ligne.strip().startswith("//")
    )

    assert "moyenne_mobile_4s" in executable
    assert "Moyenne mobile (4 sem)" in executable
    # Aucune arithmetique de fenetre glissante cote front.
    for interdit in ("timedelta", "getDate() - 7", "setDate(", "* 7 *"):
        assert interdit not in executable
    # Le `null` d'une MM4 absente ne doit jamais devenir 0.
    assert "moyenne_mobile_4s || 0" not in executable
    assert "moyenne_mobile_4s ?? 0" not in executable


def test_08c_le_profil_batch_est_nomme_pour_ce_qu_il_est():
    """Le libelle « Moyenne mobile (profil) » designait une moyenne 8 semaines.

    Deux courbes nommees « moyenne mobile » et portant des valeurs differentes
    rendraient le graphique illisible.
    """
    import pathlib

    code = pathlib.Path("dashboard/static/js/dashboard.js").read_text(encoding="utf-8")
    assert '"Profil batch (8 sem)"' in code
    assert '"Moyenne mobile (profil)"' not in code


def test_08d_neuf_positions_sur_l_axe_du_creneau():
    """8 observations + le jour observe. La MM4 n'ajoute aucune position."""
    import pathlib

    code = pathlib.Path("dashboard/static/js/dashboard.js").read_text(encoding="utf-8")
    # La serie MM4 est construite depuis `historique`, puis complete d'un
    # `null` final — le meme motif que `serieReel`.
    assert ".map((point) => point.moyenne_mobile_4s)" in code
    assert ".concat([null])" in code
