"""Courbe de reference sur l'axe de la JOURNEE (etape P9-7).

Ce que cette etape prouve
-------------------------
P9-5 rend UN creneau replace dans son historique : un axe a neuf positions
(`S-8`..`S-1`, puis le jour). Sur cet axe, une « moyenne 8 semaines » ne peut
etre qu'un scalaire repete — une ligne horizontale, qui n'apprend rien sur la
forme de l'activite.

P9-7 ajoute le second axe, celui du TEMPS DE LA JOURNEE, et quatre series qui
y vivent sans jamais se melanger :

    A. reel_courant        le reel du jour, creneau par creneau
    B. historique          les 8 memes journees des 8 semaines precedentes
    C. moyenne_8_semaines  l'agregation de B, CRENEAU PAR CRENEAU
    D. prediction          UNE valeur, a l'index du seul creneau cible

La propriete centrale est que C est une SERIE et non un scalaire : c'est ce qui
fait la difference entre une courbe qui suit la forme de la journee et une
ligne plate. Plusieurs tests ci-dessous ne verifient rien d'autre que cela,
sous des angles differents.

Aucune de ces series ne recalcule quoi que ce soit : la prediction est LUE dans
`monitoring_predictions`, le reel dans `monitoring_activite_produits`, et la
moyenne est une moyenne arithmetique de valeurs deja ecrites par le batch.
"""

from __future__ import annotations

import datetime as dt

import pytest

from src.api import lecture_dashboard
from src.api.app import creer_app
from src.api.service_activite import (
    construire_creneau,
    dates_historiques,
    moyenne_par_creneau,
    serie_journee,
)
from tests.double_lecture_api import (
    BaseDouble,
    ligne_prevision,
    ligne_profil,
    ligne_reel,
)

#: 2026-05-04 est un LUNDI. Les jours de semaine testes plus bas sont derives
#: de cette date par decalage, JAMAIS ecrits en dur.
LUNDI = dt.date(2026, 5, 4)
MARDI = LUNDI + dt.timedelta(days=1)
MERCREDI = LUNDI + dt.timedelta(days=2)

P_15MIN = 10   # CMI TO WALLET       -> lgbm_15min
P_HEURE = 43   # resiliation          -> lgbm_heure
P_JOUR = 28    # Retour Cash Express  -> mm56, maille jour

FLUX = "flux_test"

#: L'exemple de la demande : T = 08:05, cible attendue [08:00, 08:15[.
#: 08:00 = 32 creneaux ecoules -> le creneau de rang 33 est le premier dont la
#: fin (08:15) est strictement posterieure au watermark.
T_0805 = dt.datetime(2026, 5, 4, 8, 5)
SLOT_0805 = 33

#: Creneaux sur lesquels les fixtures posent une FORME (une valeur croissante),
#: pour que la moyenne par creneau soit visiblement non constante.
SLOTS_FORME = range(30, 37)


def etat(watermark, flux=FLUX):
    return {"flux": flux, "watermark_date_op": watermark, "maj_le": watermark}


@pytest.fixture(autouse=True)
def _flux_de_test(monkeypatch):
    monkeypatch.setenv("MYWAFACASH_BATCH_FLUX", FLUX)


def _base_journee(cible=LUNDI, watermark=T_0805, produit=P_15MIN,
                  slot=SLOT_0805, niveau="15min", reel_du_jour=True,
                  previsions=None):
    """8 occurrences precedentes portant une FORME, plus le jour cible.

    Chaque creneau `s` vaut `(s - 29) * 10 + rang` : la valeur depend du
    CRENEAU (la forme) et du rang de la semaine (la dispersion). Une moyenne
    par creneau doit donc varier d'un creneau a l'autre ; une moyenne globale
    unique serait constante. C'est ce contraste que les tests exploitent.
    """
    dates = dates_historiques(cible)
    reel = [
        ligne_reel(produit, jour, s, (s - 29) * 10 + rang, niveau=niveau)
        for rang, jour in enumerate(dates)
        for s in SLOTS_FORME
    ]
    if reel_du_jour:
        # Le jour cible n'est renseigne QUE sur les creneaux deja clos.
        reel += [
            ligne_reel(produit, cible, s, 100 + s, niveau=niveau)
            for s in SLOTS_FORME
            if s < slot
        ]
    return BaseDouble(
        reel=reel,
        previsions=previsions
        if previsions is not None
        else [ligne_prevision(produit, cible, slot, 611.84, niveau=niveau)],
        profils=[ligne_profil(produit, slot, jour_semaine=cible.weekday(), moyen=97.6)],
        etat_batch=[etat(watermark)],
    )


def _creneau(base, produit=P_15MIN, **kw):
    return construire_creneau(produit, fabrique_connexion=base.fabrique(), **kw)


def _bloc_dessin(sans_commentaires=False):
    """Le corps de `dessinerCreneau` seul, isole du reste du fichier JS.

    `sans_commentaires` retire les lignes de commentaire avant le controle.
    Sans cela, un commentaire qui NOMME une construction interdite pour
    expliquer pourquoi elle est absente ferait echouer le test — le meme piege
    que la docstring de `dashboard/app.py` en P9-5, resolu de la meme facon.
    """
    import pathlib

    code = pathlib.Path("dashboard/static/js/dashboard.js").read_text(encoding="utf-8")
    debut = code.index("function dessinerCreneau")
    fin = code.index("async function rafraichirCreneau")
    bloc = code[debut:fin]
    if not sans_commentaires:
        return bloc
    return "\n".join(
        ligne
        for ligne in bloc.splitlines()
        if not ligne.strip().startswith(("//", "*", "/*", "/**"))
    )


# ---------------------------------------------------------------------------
# 1. Le creneau cible : 08:05 -> [08:00, 08:15[
# ---------------------------------------------------------------------------


def test_01_a_0805_la_cible_est_le_creneau_de_8h():
    """L'exemple litteral de la demande."""
    reponse = _creneau(_base_journee())
    creneau = reponse["creneau"]
    assert creneau["heure_debut"] == "2026-05-04T08:00:00"
    assert creneau["heure_fin"] == "2026-05-04T08:15:00"
    assert creneau["plage_horaire_id"] == SLOT_0805


def test_01b_l_index_cible_designe_bien_ce_creneau_dans_la_grille():
    """`index_cible` est l'index de la grille, pas le slot 1-base."""
    reponse = _creneau(_base_journee())
    index = reponse["index_cible"]
    assert reponse["grille"][index]["plage_horaire_id"] == SLOT_0805
    assert reponse["grille"][index]["heure_debut"] == "2026-05-04T08:00:00"


def test_01c_la_grille_couvre_la_journee_entiere():
    """96 creneaux en 15 min, et toutes les series ont cette longueur."""
    reponse = _creneau(_base_journee())
    journee = reponse["journee"]
    assert len(reponse["grille"]) == 96
    for cle in ("reel_courant", "moyenne_8_semaines", "prediction"):
        assert len(journee[cle]) == 96, cle
    for jour in journee["historique"]:
        assert len(jour["valeurs"]) == 96


# ---------------------------------------------------------------------------
# 2. Le reel courant vient de monitoring_activite_produits
# ---------------------------------------------------------------------------


def test_02_le_reel_vient_de_la_table_d_activite():
    """Les valeurs rendues sont celles ECRITES, recopiees sans transformation."""
    reponse = _creneau(_base_journee())
    serie = reponse["journee"]["reel_courant"]
    for s in SLOTS_FORME:
        if s < SLOT_0805:
            assert serie[s - 1] == 100 + s
    assert reponse["batch"]["watermark"] == T_0805.isoformat()


def test_02b_aucune_lecture_de_raw_transactions():
    """Cette fonctionnalite ne lit QUE les tables de monitoring."""
    base = _base_journee()
    _creneau(base)
    assert base.sql_emis
    for sql, _ in base.sql_emis:
        normalise = " ".join(sql.split()).upper()
        assert "RAW_TRANSACTIONS" not in normalise


def test_02c_aucune_reagregation_dans_l_api():
    """L'API n'agrege rien : elle lit des agregats deja ecrits.

    Un `SUM`, un `COUNT` ou un `GROUP BY` dans le SQL emis signifierait que
    l'API refabrique un agregat que le batch a deja produit — c'est
    exactement ce que la demande interdit.
    """
    base = _base_journee()
    _creneau(base)
    for sql, _ in base.sql_emis:
        normalise = " ".join(sql.split()).upper()
        for verbe in ("SUM(", "COUNT(", "GROUP BY", "AVG("):
            assert verbe not in normalise, f"{verbe} dans {sql}"


def test_03_absence_de_reel_rend_null_jamais_zero():
    """Batch EN RETARD sur la journee demandee : la serie reste `null`.

    Le watermark est place quatre mois en arriere. La journee du 04/05 est donc
    au-dela de lui, mais elle n'est PAS la journee que le watermark occupe :
    avec la seule information disponible, rien ne distingue « ce jour n'a pas
    encore eu lieu » de « le batch est arrete depuis quatre mois ». Des deux
    lectures, l'API retient la prudente et ne mesure rien.

    C'est la garantie que le zero de P9-9 n'a pas remplace la regle de P9-3c :
    il ne s'applique qu'a un creneau dont on peut AFFIRMER qu'il n'a pas
    commence, jamais a une periode simplement non traitee.
    """
    base = BaseDouble(
        reel=[],
        previsions=[],
        profils=[],
        etat_batch=[etat(dt.datetime(2026, 1, 1, 0, 0))],
    )
    # La date est demandee EXPLICITEMENT : sans elle, la journee servie serait
    # celle du watermark (le 01/01), qui est justement le seul jour ou le zero
    # s'applique. C'est bien le 04/05 — un jour que le watermark n'occupe pas —
    # qui doit rester inconnu de bout en bout.
    journee = _creneau(base, date=LUNDI)["journee"]
    assert all(v is None for v in journee["reel_courant"])
    assert 0 not in journee["reel_courant"]


def test_03_futur_le_jour_du_watermark_vaut_zero_pas_null():
    """Le pendant de P9-9 : sur la journee du watermark, l'a-venir vaut `0`.

    Watermark a MINUIT du jour cible : la journee est celle que le batch
    occupe, et aucun de ses creneaux n'a commence. Chacun vaut donc `0` — la
    courbe se prolonge a plat au lieu de disparaitre.

    Ce test et le precedent encadrent la meme regle par ses deux faces, sur des
    series par ailleurs identiques : seule la position du watermark change.
    """
    base = BaseDouble(
        reel=[],
        previsions=[],
        profils=[],
        etat_batch=[etat(dt.datetime(2026, 5, 4, 0, 0))],
    )
    journee = _creneau(base, date=LUNDI)["journee"]
    # A minuit pile, le creneau [00:00, 00:15[ a COMMENCE (il contient le
    # watermark) : il est « en cours », pas futur, et reste donc `null`. Tous
    # les suivants n'ont pas commence et valent `0`.
    assert journee["reel_courant"][0] is None
    assert all(v == 0 for v in journee["reel_courant"][1:])


def test_03c_les_journees_historiques_closes_valent_zero_pas_null():
    """Le pendant du test precedent, et la preuve qu'il ne passe pas par hasard.

    Les 8 dates historiques sont ENTIEREMENT anterieures au watermark : le
    batch les a couvertes et n'y a rien vu. Leurs creneaux valent donc `0` —
    un vrai zero, une mesure — et la moyenne vaut `0.0`, pas `null`.

    Les deux tests encadrent la meme regle par ses deux faces : `null` quand le
    batch n'a rien dit, `0` quand il a dit « rien ». Verifier une seule des
    deux laisserait passer un code qui rendrait toujours la meme chose.
    """
    base = BaseDouble(
        reel=[],
        previsions=[],
        profils=[],
        etat_batch=[etat(dt.datetime(2026, 5, 4, 0, 0))],
    )
    journee = _creneau(base)["journee"]
    assert all(v == 0.0 for v in journee["moyenne_8_semaines"])
    for jour in journee["historique"]:
        assert all(v == 0 for v in jour["valeurs"])


def test_03b_le_reel_se_prolonge_a_zero_apres_le_watermark():
    """Apres le watermark, la serie vaut `0` — la courbe ne se coupe plus.

    Trois regions distinctes sur le meme axe, et c'est leur enchainement qui
    fait la continuite recherchee :

        avant l'index cible   des mesures, non nulles
        a l'index cible       `null` : le creneau est EN COURS, son comptage
                              serait partiel — inchange depuis P9-7
        apres l'index cible   `0` : ces creneaux n'ont pas commence

    Le creneau cible porte desormais son zero PARTIEL — le batch a lu le debut
    du creneau sans rien y compter — et la serie n'a donc plus de trou du tout
    sur cette journee. Les deux zeros restent de natures differentes : celui de
    la cible est une MESURE partielle, ceux qui suivent une deduction de
    calendrier. Seule une periode ECOULEE non couverte donne encore `null`.
    """
    reponse = _creneau(_base_journee())
    serie = reponse["journee"]["reel_courant"]
    index = reponse["index_cible"]
    # Le creneau cible est en cours : son comptage est PARTIEL, servi a zero.
    assert serie[index] == 0
    # Tout ce qui SUIT n'a pas commence : zero, et aucun trou.
    assert all(v == 0 for v in serie[index + 1:])
    assert None not in serie[index + 1:]
    # Et il existe bien du reel AVANT, sinon le test ne prouverait rien.
    assert any(v is not None for v in serie[:index])


def test_04_un_zero_legitime_reste_zero():
    """Un `0` ECRIT en base est une mesure : il n'est pas confondu avec `null`."""
    base = _base_journee()
    base.reel.append(ligne_reel(P_15MIN, LUNDI, 20, 0))
    serie = _creneau(base)["journee"]["reel_courant"]
    assert serie[19] == 0


def test_04b_un_creneau_traite_sans_ligne_vaut_zero():
    """Convention P9-3c : le batch a couvert la periode et n'a rien vu."""
    serie = _creneau(_base_journee())["journee"]["reel_courant"]
    # Le creneau 1 ([00:00, 00:15[) est clos et traite, mais sans ligne.
    assert serie[0] == 0


def test_04c_aucun_fillna_dans_le_chemin_de_la_journee():
    """Le code ne convertit jamais une absence en zero."""
    import inspect

    for fonction in (serie_journee, moyenne_par_creneau):
        source = inspect.getsource(fonction)
        for interdit in ("fillna", "or 0", "?? 0"):
            assert interdit not in source, f"{interdit} dans {fonction.__name__}"


# ---------------------------------------------------------------------------
# 3. L'historique : les MEMES creneaux, 8 semaines en arriere
# ---------------------------------------------------------------------------


def test_05_huit_journees_historiques():
    journee = _creneau(_base_journee())["journee"]
    assert len(journee["historique"]) == 8


def test_05b_les_dates_sont_les_memes_que_celles_du_creneau():
    """Les deux vues de la reponse ne peuvent pas designer des jours differents."""
    reponse = _creneau(_base_journee())
    dates_creneau = [point["date"] for point in reponse["historique"]]
    dates_journee = [jour["date"] for jour in reponse["journee"]["historique"]]
    assert dates_creneau == dates_journee


@pytest.mark.parametrize("cible", [LUNDI, MARDI, MERCREDI])
def test_06_toutes_les_dates_sont_le_meme_jour_de_semaine(cible):
    """Lundi -> lundis, mardi -> mardis, mercredi -> mercredis.

    Le jour attendu est DERIVE de la cible (`cible.weekday()`), jamais ecrit
    en dur : un test qui comparerait a la constante `0` passerait pour lundi
    et masquerait un jour code en dur dans le service.
    """
    watermark = dt.datetime.combine(cible, dt.time(8, 5))
    base = _base_journee(cible=cible, watermark=watermark)
    reponse = _creneau(base)

    attendu = cible.weekday()
    for jour in reponse["journee"]["historique"]:
        date = dt.date.fromisoformat(jour["date"])
        assert date.weekday() == attendu
        assert jour["jour_semaine"] == attendu


@pytest.mark.parametrize("cible", [LUNDI, MARDI, MERCREDI])
def test_06b_les_dates_reculent_de_7_en_7(cible):
    """`date_cible - 7k`, pour k de 1 a 8, dans l'ordre chronologique."""
    watermark = dt.datetime.combine(cible, dt.time(8, 5))
    reponse = _creneau(_base_journee(cible=cible, watermark=watermark))
    dates = [dt.date.fromisoformat(j["date"]) for j in reponse["journee"]["historique"]]
    attendu = [cible - dt.timedelta(weeks=k) for k in range(8, 0, -1)]
    assert dates == attendu
    assert dates[-1] == cible - dt.timedelta(days=7)
    assert dates[0] == cible - dt.timedelta(days=56)


def test_07_aucun_jour_de_semaine_code_en_dur():
    """Le service ne nomme aucun jour et ne compare a aucun indice de jour.

    Un `weekday() == 0` ou un `"lundi"` dans le chemin de la journee ferait
    passer les tests ci-dessus pour lundi et echouer silencieusement ailleurs.
    """
    import inspect

    import src.api.service_activite as module

    source = inspect.getsource(module.construire_creneau)
    source += inspect.getsource(module.dates_historiques)
    source += inspect.getsource(serie_journee)
    minuscule = source.lower()
    for nom in ("lundi", "mardi", "dimanche", "monday", "sunday"):
        assert nom not in minuscule
    for comparaison in ("weekday() ==", "weekday()==", "isoweekday() =="):
        assert comparaison not in source


def test_08_aucune_date_historique_n_est_posterieure_a_la_cible():
    """Fuite future : impossible par construction, verifiee tout de meme."""
    reponse = _creneau(_base_journee())
    cible = dt.date.fromisoformat(reponse["date_plage"])
    for jour in reponse["journee"]["historique"]:
        assert dt.date.fromisoformat(jour["date"]) < cible


def test_08b_aucune_lecture_au_dela_du_jour_cible():
    """Aucun parametre SQL ne porte une date posterieure a la cible."""
    base = _base_journee()
    reponse = _creneau(base)
    cible = dt.date.fromisoformat(reponse["date_plage"])
    for _, params in base.sql_emis:
        for valeur in params:
            if isinstance(valeur, dt.datetime):
                assert valeur.date() <= cible
            elif isinstance(valeur, dt.date):
                assert valeur <= cible


# ---------------------------------------------------------------------------
# 4. La moyenne : PAR CRENEAU, jamais une valeur unique
# ---------------------------------------------------------------------------


def test_09_la_moyenne_est_calculee_creneau_par_creneau():
    """Chaque position vaut la moyenne des 8 valeurs de CETTE position."""
    reponse = _creneau(_base_journee())
    journee = reponse["journee"]
    for index, moyenne in enumerate(journee["moyenne_8_semaines"]):
        valeurs = [
            jour["valeurs"][index]
            for jour in journee["historique"]
            if jour["valeurs"][index] is not None
        ]
        attendu = sum(valeurs) / len(valeurs) if valeurs else None
        assert moyenne == attendu, index


def test_09b_la_moyenne_n_est_pas_une_constante():
    """La propriete METIER : la courbe suit la forme de la journee.

    Une moyenne globale unique produirait une seule valeur distincte, donc une
    ligne horizontale. La fixture pose une forme croissante sur sept creneaux :
    on doit retrouver au moins autant de niveaux distincts.
    """
    journee = _creneau(_base_journee())["journee"]
    distinctes = {v for v in journee["moyenne_8_semaines"] if v is not None}
    assert len(distinctes) >= len(SLOTS_FORME)


def test_09c_la_moyenne_n_est_pas_la_moyenne_globale():
    """Explicitement : la serie ne vaut pas partout la moyenne de tout."""
    journee = _creneau(_base_journee())["journee"]
    serie = journee["moyenne_8_semaines"]
    connues = [v for v in serie if v is not None]
    globale = sum(connues) / len(connues)
    assert any(abs(v - globale) > 1e-9 for v in connues)


def test_09d_la_moyenne_suit_la_forme_posee_par_la_fixture():
    """Valeur attendue calculee a la main, creneau par creneau.

    La fixture pose `(s - 29) * 10 + rang` pour rang de 0 a 7 : la moyenne du
    creneau `s` vaut donc `(s - 29) * 10 + 3.5`.
    """
    serie = _creneau(_base_journee())["journee"]["moyenne_8_semaines"]
    for s in SLOTS_FORME:
        assert serie[s - 1] == pytest.approx((s - 29) * 10 + 3.5)


def test_10_les_absences_sont_exclues_de_la_moyenne_pas_comptees_zero():
    """Une occurrence absente ne tire pas la moyenne vers le bas."""
    assert moyenne_par_creneau([[10, None], [20, 4], [None, None]]) == [15.0, 4.0]


def test_10b_un_creneau_sans_aucune_occurrence_vaut_null():
    assert moyenne_par_creneau([[None], [None]]) == [None]


def test_10c_les_zeros_legitimes_participent_a_la_moyenne():
    """Un `0` est une mesure : il compte, contrairement a un `null`."""
    assert moyenne_par_creneau([[0], [10]]) == [5.0]
    assert moyenne_par_creneau([[None], [10]]) == [10.0]


def test_10d_la_moyenne_est_une_serie_pas_un_scalaire():
    resultat = moyenne_par_creneau([[10, 15, 20], [12, 14, 22], [11, 16, 19]])
    assert isinstance(resultat, list)
    assert len(resultat) == 3
    assert resultat[0] == pytest.approx(11.0)
    assert resultat[1] == pytest.approx(15.0)
    assert resultat[2] == pytest.approx(20 + 1 / 3)


# ---------------------------------------------------------------------------
# 5. La prediction : UNE valeur, LUE, jamais recalculee
# ---------------------------------------------------------------------------


def test_11_une_seule_prediction_sur_tout_l_axe():
    journee = _creneau(_base_journee())["journee"]
    non_nulles = [v for v in journee["prediction"] if v is not None]
    assert len(non_nulles) == 1
    assert non_nulles[0] == 611.84


def test_11b_la_prediction_est_a_l_index_du_creneau_cible():
    reponse = _creneau(_base_journee())
    serie = reponse["journee"]["prediction"]
    assert serie[reponse["index_cible"]] == 611.84


def test_11c_la_prediction_de_l_axe_est_celle_du_bandeau():
    """UNE valeur, deux emplacements. Aucun second calcul."""
    reponse = _creneau(_base_journee())
    serie = reponse["journee"]["prediction"]
    assert serie[reponse["index_cible"]] == reponse["prediction"]["value"]


def test_11d_la_prediction_est_lue_et_non_recalculee():
    """Aucun modele, aucune regle, aucune feature dans le chemin de l'API.

    Le seul import de `src.models` tolere est `routage.charger_registre`, qui
    lit un YAML de configuration (perimetre et strategie par produit) et ne
    charge aucun artefact : il est present depuis P9-2 et ne predit rien. Tout
    le reste — moteur, features, regles, chargement de modele — est interdit.
    """
    import pathlib

    import src.api.service_activite as module

    code = pathlib.Path(module.__file__).read_text(encoding="utf-8")
    executable = "\n".join(
        ligne for ligne in code.splitlines() if not ligne.strip().startswith("#")
    )
    for interdit in (
        "lightgbm",
        "src.features",
        "src.inference",
        "predict(",
        "Booster",
        "joblib",
        "src.models.lightgbm_model",
    ):
        assert interdit not in executable, interdit

    # `src.models` n'apparait QUE pour le registre de routage.
    for ligne in executable.splitlines():
        if "src.models" in ligne:
            assert "routage" in ligne, ligne


def test_11e_aucune_prevision_en_base_laisse_l_axe_vide():
    """Rien n'est fabrique : la serie reste entierement `null`."""
    base = _base_journee(previsions=[])
    journee = _creneau(base)["journee"]
    assert all(v is None for v in journee["prediction"])


def test_11f_une_prevision_refusee_ne_pose_aucun_point():
    """Statut non `ok` : la valeur est `null` et le motif est conserve."""
    base = _base_journee(
        previsions=[
            ligne_prevision(
                P_15MIN, LUNDI, SLOT_0805, None,
                statut="refus_fraicheur", message="historique en retard",
            )
        ]
    )
    reponse = _creneau(base)
    assert all(v is None for v in reponse["journee"]["prediction"])
    assert reponse["prediction"]["statut"] == "refus_fraicheur"


# ---------------------------------------------------------------------------
# 6. Reel et prediction restent SEPARES
# ---------------------------------------------------------------------------


def test_12_reel_et_prediction_ne_se_chevauchent_qu_au_creneau_cible():
    """Le SEUL index portant les deux grandeurs est le creneau cible.

    L'invariant « jamais de chevauchement » datait du temps ou le creneau en
    cours n'avait pas de reel. Depuis que ce creneau porte son comptage
    partiel, il porte legitimement les deux : c'est exactement ce que la tuile
    affiche cote a cote (reel partiel et prevision du meme creneau), et la
    courbe doit en dire autant. Partout AILLEURS la separation demeure.
    """
    reponse = _creneau(_base_journee())
    journee = reponse["journee"]
    cible = reponse["index_cible"]
    for index, (reel, prevu) in enumerate(
        zip(journee["reel_courant"], journee["prediction"])
    ):
        if index == cible:
            continue
        assert reel is None or prevu is None


def test_12b_le_trou_entre_reel_et_prediction_n_est_pas_comble():
    """Le dernier reel et la prediction ne sont pas rendus adjacents.

    L'API ne FABRIQUE toujours rien entre le dernier reel ecrit et la cible :
    le creneau cible porte son propre comptage partiel — mesure sur la part
    deja lue — et non une valeur extrapolee depuis le creneau precedent.
    """
    reponse = _creneau(_base_journee())
    journee = reponse["journee"]
    index = reponse["index_cible"]
    assert journee["reel_courant"][index] == 0
    assert journee["prediction"][index] == 611.84


def test_12c_les_series_sont_bien_quatre_cles_distinctes():
    journee = _creneau(_base_journee())["journee"]
    assert set(journee) == {
        "reel_courant",
        "moyenne_8_semaines",
        "historique",
        "prediction",
    }


def test_12d_le_profil_lu_reste_distinct_de_la_moyenne_calculee():
    """Deux notions, deux cles. Le profil du batch n'est pas ecrase.

    La fixture pose un profil a 97.6 et une moyenne de creneau a 43.5 : si les
    deux notions etaient confondues, l'une porterait la valeur de l'autre.
    """
    reponse = _creneau(_base_journee())
    assert reponse["profil"]["nb_transactions_moyen"] == 97.6
    index = reponse["index_cible"]
    assert reponse["journee"]["moyenne_8_semaines"][index] == pytest.approx(43.5)


# ---------------------------------------------------------------------------
# 7. Non-regression : les autres mailles, le contrat P9-5, le dashboard
# ---------------------------------------------------------------------------


def test_13_les_cles_de_p9_5_sont_toutes_conservees():
    """L'extension est ADDITIVE : aucune cle existante n'a disparu."""
    reponse = _creneau(_base_journee())
    for cle in (
        "produit", "niveau_agregation", "date_plage", "creneau",
        "historique", "profil", "prediction", "reel_courant", "batch",
    ):
        assert cle in reponse
    # Et les nouvelles sont bien la, a cote.
    for cle in ("grille", "index_cible", "journee"):
        assert cle in reponse


def test_13b_la_vue_creneau_de_p9_5_est_inchangee():
    """`historique` garde sa forme : un point par semaine, pas une journee."""
    reponse = _creneau(_base_journee())
    assert len(reponse["historique"]) == 8
    for point in reponse["historique"]:
        assert set(point) == {
            "date", "label", "jour_semaine", "reel", "traite_par_batch",
            # P9-11 : la MM4 de CETTE observation. Ajout ADDITIF — aucune des
            # cles precedentes n'a bouge, ni de nom ni de valeur.
            "moyenne_mobile_4s",
        }
    # Le label porte la DATE (P9-9), plus le rang relatif `S-k`. La cle `date`,
    # elle, n'a pas bouge : c'est d'elle que le label est derive.
    for point in reponse["historique"]:
        jour = dt.date.fromisoformat(point["date"])
        assert point["label"] == jour.strftime("%d/%m")


def test_14_maille_heure_grille_de_24():
    watermark = dt.datetime(2026, 5, 4, 8, 30)
    base = _base_journee(
        watermark=watermark, produit=P_HEURE, slot=9, niveau="heure",
    )
    reponse = _creneau(base, produit=P_HEURE)
    assert reponse["niveau_agregation"] == "heure"
    assert len(reponse["grille"]) == 24
    for cle in ("reel_courant", "moyenne_8_semaines", "prediction"):
        assert len(reponse["journee"][cle]) == 24
    # [08:00, 09:00[ contient 08:30 : c'est la cible.
    assert reponse["creneau"]["heure_debut"] == "2026-05-04T08:00:00"


def test_14b_maille_jour_un_seul_point_sans_bornes():
    watermark = dt.datetime(2026, 5, 4, 8, 5)
    dates = dates_historiques(LUNDI)
    base = BaseDouble(
        reel=[
            ligne_reel(P_JOUR, jour, None, 40 + rang, niveau="jour")
            for rang, jour in enumerate(dates)
        ],
        previsions=[ligne_prevision(P_JOUR, LUNDI, None, 44.0, niveau="jour")],
        profils=[],
        etat_batch=[etat(watermark)],
    )
    reponse = _creneau(base, produit=P_JOUR)
    assert reponse["niveau_agregation"] == "jour"
    assert len(reponse["grille"]) == 1
    assert reponse["grille"][0]["plage_horaire_id"] is None
    assert reponse["grille"][0]["heure_debut"] is None
    assert reponse["index_cible"] == 0
    # La moyenne des 8 valeurs 40..47.
    assert reponse["journee"]["moyenne_8_semaines"][0] == pytest.approx(43.5)
    assert reponse["journee"]["prediction"][0] == 44.0


def test_15_la_route_api_rend_les_nouvelles_cles():
    base = _base_journee()
    app = creer_app(fabrique_connexion=base.fabrique())
    client = app.test_client()
    reponse = client.get(f"/api/creneau?produit_id={P_15MIN}")
    assert reponse.status_code == 200
    corps = reponse.get_json()
    assert corps["index_cible"] == SLOT_0805 - 1
    assert len(corps["grille"]) == 96
    assert len(corps["journee"]["moyenne_8_semaines"]) == 96


def test_15b_le_json_est_serialisable_sans_nan():
    """`null` traverse le JSON comme `None`, jamais comme `NaN`."""
    import json

    base = _base_journee()
    app = creer_app(fabrique_connexion=base.fabrique())
    brut = app.test_client().get(f"/api/creneau?produit_id={P_15MIN}").data.decode()
    assert "NaN" not in brut
    assert "Infinity" not in brut
    json.loads(brut)  # strict : leverait sur NaN


def test_16_le_dashboard_consomme_l_axe_des_occurrences():
    """Le front construit l'axe `S-8..S-1, Aujourd'hui` depuis `historique`.

    Le graphique de la vue creneau a change d'AXE : il ne porte plus le temps
    de la journee (96 creneaux) mais les NEUF occurrences d'un seul et meme
    creneau horaire. Ce test decrit le comportement voulu, source par source :
    chaque grandeur affichee doit venir de la cle d'API qui en est la verite,
    et d'aucune autre.

    Les cles `journee`, `grille` et `fenetre` restent SERVIES par l'API — les
    tests 14, 15 et G03 le verifient toujours — mais ne sont plus consommees
    par ce graphique. C'est un changement de vue, pas un retrait de contrat.
    """
    bloc = _bloc_dessin(sans_commentaires=True)

    # 1 & 3. Les huit positions historiques et leurs valeurs viennent de
    # `historique[].label` et `historique[].reel`. Le front ne recalcule ni les
    # dates, ni les etiquettes `JJ/MM` : il les lit.
    assert "donnees.historique" in bloc
    assert "point.label" in bloc
    assert "point.reel" in bloc

    # 2. La neuvieme position est ajoutee explicitement, et porte la date du
    # jour observe mise en forme depuis `date_plage` — la valeur SERVIE par
    # l'API. Aucune date n'est reconstruite depuis l'horloge du navigateur :
    # `new Date()` et `dateLocaleIso` sont absents de ce bloc.
    assert "dateCourte(donnees.date_plage)" in bloc
    assert "new Date(" not in bloc
    assert "dateLocaleIso" not in bloc

    # 4 & 5. Le reel du jour et la prediction viennent de leurs cles propres.
    assert "donnees.reel_courant" in bloc
    assert "prediction.value" in bloc

    # 7. Le profil n'est PLUS une serie du graphique. Sur un axe dont les neuf
    # positions partagent le meme creneau, sa moyenne ne serait qu'une
    # horizontale. Il reste affiche dans le bandeau, hors de ce bloc.
    assert "COULEURS.profil" not in bloc
    assert "donnees.profil" not in bloc

    # 8. Aucune trace de l'axe de la journee dans CE graphique.
    for abandonnee in ("donnees.journee", "donnees.grille", "donnees.fenetre",
                       "donnees.index_cible"):
        assert abandonnee not in bloc, abandonnee


def test_16_bis_le_profil_reste_affiche_hors_du_graphique():
    """Le profil quitte la COURBE, pas le dashboard.

    Le distinguo est la raison d'etre du test : un `donnees.profil` absent du
    fichier ENTIER signalerait que la valeur a ete perdue, alors qu'elle doit
    seulement avoir change de place — du graphique vers le bandeau.
    """
    import pathlib

    code = pathlib.Path("dashboard/static/js/dashboard.js").read_text(encoding="utf-8")
    assert "donnees.profil" in code
    assert "nb_transactions_moyen" in code


def test_16_ter_la_prediction_est_un_point_unique_sur_aujourd_hui():
    """6. Un seul point de prediction, a la derniere position, non relie.

    Les huit positions historiques recoivent `null` — la prediction ne vise
    QUE le creneau cible — et `showLine: false` interdit a Chart.js de relier
    ce point a quoi que ce soit : le reel et la prevision sont deux grandeurs
    distinctes, jamais deux morceaux d'une meme courbe.
    """
    bloc = _bloc_dessin(sans_commentaires=True)
    assert "showLine: false" in bloc
    # Les huit positions historiques de la serie de prediction sont vides.
    # `.map(() => null)` : la serie de prediction est vide partout sauf a
    # la derniere position. Le controle ignore les espaces pour ne pas
    # dependre du formatage du fichier.
    compact = "".join(bloc.split())
    assert "historique.map(()=>null)" in compact


def test_16b_le_front_ne_calcule_ni_date_ni_jour_de_semaine():
    """Aucune arithmetique de calendrier dans le rendu du creneau."""
    bloc = _bloc_dessin()
    for interdit in ("getDay(", "setDate(", "new Date(", "* 7", "86400"):
        assert interdit not in bloc, interdit
    # Aucun nom de jour en dur non plus.
    for nom in ("lundi", "Lundi", "Monday", "dimanche"):
        assert nom not in bloc


def test_16c_le_front_ne_reconnecte_pas_les_series():
    """Aucun trou n'est enjambe, quel que soit le NOMBRE de series.

    Le controle ne compte plus les occurrences de `spanGaps: false` : ce
    comptage figeait le nombre de series (trois, a l'epoque de l'axe de la
    journee) et cassait des que la vue en affichait deux. Ce n'etait pas la
    propriete a garantir.

    La propriete, elle, ne change pas : aucune serie ne doit RECONNECTER les
    `null`. Elle se verifie en interdisant `spanGaps: true` et en exigeant que
    CHAQUE serie declaree porte son `spanGaps: false` — donc en comparant deux
    quantites lues dans le code, jamais un nombre fixe ecrit dans le test.

    Un trou dans la serie du reel est une information : il dit que le batch n'a
    rien dit de cette occurrence, ou que le creneau courant n'est pas clos. Le
    combler d'un segment donnerait a une absence l'apparence d'une mesure.
    """
    bloc = _bloc_dessin(sans_commentaires=True)
    assert "spanGaps: true" not in bloc
    # Une serie se declare par un `data:` dans le tableau `jeux`. Compter les
    # `label:` ne marcherait pas : l'infobulle en porte un aussi, qui est un
    # callback et non une serie — le test tomberait sur un troisieme jeu
    # inexistant. Autant de `spanGaps: false` que de series : aucune n'est
    # laissee sans la garde.
    nb_series = bloc.count("data: serie")
    assert nb_series >= 2, "l'axe porte au moins le reel et la prediction"
    assert bloc.count("spanGaps: false") == nb_series


def test_16d_le_front_ne_convertit_aucune_absence_en_zero():
    """Aucune coercition d'une absence vers zero dans le code EXECUTABLE.

    `|| []` sur un tableau absent est autorise et distinct : il protege contre
    une cle manquante dans la reponse, il ne transforme pas un `null` de
    VALEUR en `0`. Le controle porte donc sur `|| 0` et `?? 0`, jamais sur
    l'idiome de garde.
    """
    bloc = _bloc_dessin(sans_commentaires=True)
    for interdit in ("|| 0", "?? 0", "Number(", "parseInt(", "fillna"):
        assert interdit not in bloc, interdit


# ---------------------------------------------------------------------------
# 8. Aucune ecriture SQL
# ---------------------------------------------------------------------------


def test_17_aucun_verbe_d_ecriture_emis():
    base = _base_journee()
    _creneau(base)
    assert base.sql_emis
    for sql, _ in base.sql_emis:
        normalise = " ".join(sql.split()).upper()
        assert normalise.startswith("SELECT")
        for verbe in lecture_dashboard.VERBES_ECRITURE:
            assert f" {verbe} " not in f" {normalise} "


def test_17b_la_lecture_des_journees_est_bornee_et_parametree():
    """Dates en PARAMETRES, requete bornee sur (niveau, produit)."""
    base = _base_journee()
    _creneau(base)
    sql, params = next(
        (s, p) for s, p in base.sql_emis
        if "date_plage IN" in s and "plage_horaire_id = ?" not in s
    )
    assert sql.count("?") == len(params)
    assert "2026-" not in sql
    normalise = " ".join(sql.split()).upper()
    assert "WHERE NIVEAU_AGREGATION = ?" in normalise
    assert "AND PRODUIT_ID = ?" in normalise


def test_17c_le_nombre_d_allers_retours_reste_borne():
    """Une lecture par besoin, pas une par creneau ni une par date.

    Sans requete multi-dates, l'axe de la journee couterait 8 lectures de plus.
    Le controle fige le nombre pour qu'une regression en boucle se voie.
    """
    base = _base_journee()
    _creneau(base)
    lectures_activite = [
        s for s, _ in base.sql_emis
        if "monitoring_activite_produits" in s
    ]
    assert len(lectures_activite) == 4
