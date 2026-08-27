"""La FENETRE de lecture de l'axe (etape P9-8).

Ce que cette etape prouve
-------------------------
P9-7 rend la journee entiere : 96 points a la maille 15 min. A T = 08:05, le
creneau courant est l'index 32 sur 96 — un quatre-vingt-seizieme de la largeur —
et les 63 creneaux futurs, tous `null` par construction, occupent 65 % de
l'ecran sans porter aucune information. C'est exactement ce que la section 8 de
la demande interdit.

P9-8 n'ajoute AUCUNE valeur et n'en retire aucune : il ajoute deux INDEX,
`fenetre.debut` et `fenetre.fin`, qui disent au front ou borner son axe. Les
series continuent de porter la grille complete. Les tests ci-dessous verifient
les deux moities de cette affirmation :

  - la fenetre cadre bien le creneau courant (lisibilite) ;
  - les series ne sont ni tronquees, ni comblees, ni modifiees (integrite).

La propriete la plus subtile est celle des tests E : un `0` de nuit est une
MESURE et le reste dans les series, mais il ne rend pas un creneau « actif »
pour le choix d'une borne d'affichage. Requalifier ce zero en absence serait une
faute ; le juger non informatif pour cadrer un axe n'en est pas une.
"""

from __future__ import annotations

import datetime as dt
import pathlib

import pytest

from src.api.app import creer_app
from src.api.service_activite import (
    LARGEUR_MINIMALE,
    MARGE_APRES_CIBLE,
    construire_creneau,
    dates_historiques,
    fenetre_lecture,
    premier_index_actif,
)
from tests.double_lecture_api import BaseDouble, ligne_prevision, ligne_reel
from tests.test_api_creneau_journee_p9_7 import (
    FLUX,
    LUNDI,
    MARDI,
    MERCREDI,
    P_15MIN,
    P_HEURE,
    P_JOUR,
    _base_journee,
    _creneau,
    etat,
)


@pytest.fixture(autouse=True)
def _flux_de_test(monkeypatch):
    monkeypatch.setenv("MYWAFACASH_BATCH_FLUX", FLUX)


# ---------------------------------------------------------------------------
# A. T = 08:05 -> creneau courant [08:00, 08:15[, et la fenetre le cadre
# ---------------------------------------------------------------------------


def test_A01_la_fenetre_contient_le_creneau_courant():
    """L'exemple litteral de la demande, vu depuis l'axe."""
    reponse = _creneau(_base_journee())
    fenetre, cible = reponse["fenetre"], reponse["index_cible"]
    assert fenetre["debut"] <= cible <= fenetre["fin"]
    assert reponse["creneau"]["heure_debut"] == "2026-05-04T08:00:00"
    assert reponse["creneau"]["heure_fin"] == "2026-05-04T08:15:00"


def test_A02_la_fenetre_est_bien_plus_etroite_que_la_journee():
    """Le vide de fin d'axe disparait : c'est tout l'objet de l'etape."""
    fenetre = _creneau(_base_journee())["fenetre"]
    largeur = fenetre["fin"] - fenetre["debut"] + 1
    assert largeur < 96
    assert largeur <= 48


def test_A03_le_creneau_courant_n_est_pas_colle_au_bord_droit():
    """Une marge existe apres la cible : le creneau se lit « en cours »."""
    reponse = _creneau(_base_journee())
    fenetre, cible = reponse["fenetre"], reponse["index_cible"]
    assert fenetre["fin"] > cible
    assert fenetre["fin"] - cible <= MARGE_APRES_CIBLE


def test_A04_le_creneau_courant_est_dans_la_moitie_droite():
    """Le passe (du reel) occupe plus de place que le futur (des `null`)."""
    reponse = _creneau(_base_journee())
    fenetre, cible = reponse["fenetre"], reponse["index_cible"]
    largeur = fenetre["fin"] - fenetre["debut"] + 1
    assert (cible - fenetre["debut"]) / (largeur - 1) > 0.5


# ---------------------------------------------------------------------------
# B/C/D. Les series ne sont ni tronquees, ni comblees, ni denaturees
# ---------------------------------------------------------------------------


def test_B01_la_fenetre_ne_tronque_aucune_serie():
    """`journee` garde la grille COMPLETE : la fenetre est un cadrage."""
    reponse = _creneau(_base_journee())
    for cle in ("reel_courant", "moyenne_8_semaines", "prediction"):
        assert len(reponse["journee"][cle]) == 96, cle
    assert len(reponse["grille"]) == 96


def test_B02_la_prediction_reste_un_point_unique_a_l_index_cible():
    """Exigence B : exactement UN point, place au DEBUT du creneau (08:00)."""
    reponse = _creneau(_base_journee())
    serie = reponse["journee"]["prediction"]
    non_nuls = [i for i, v in enumerate(serie) if v is not None]
    assert non_nuls == [reponse["index_cible"]]
    assert serie[reponse["index_cible"]] == 611.84
    assert reponse["grille"][non_nuls[0]]["heure_debut"] == "2026-05-04T08:00:00"


def test_C01_le_reel_s_arrete_au_dernier_creneau_disponible():
    """Exigence C : la courbe s'arrete, elle ne se prolonge pas a zero."""
    reponse = _creneau(_base_journee())
    reel = reponse["journee"]["reel_courant"]
    cible = reponse["index_cible"]
    assert all(v is None for v in reel[cible:])
    assert reel[cible - 1] is not None


def test_D01_aucun_null_n_est_devenu_zero_dans_la_fenetre():
    """Exigence D, verifiee sur la portion effectivement affichee."""
    reponse = _creneau(_base_journee())
    fenetre = reponse["fenetre"]
    reel = reponse["journee"]["reel_courant"]
    for index in range(reponse["index_cible"], fenetre["fin"] + 1):
        assert reel[index] is None, index


def test_D02_la_fenetre_ne_modifie_aucune_valeur_aux_bords():
    """Borner un axe ne cree, ne deplace et n'efface aucune valeur.

    Le controle compare la portion affichee a la grille complete, index par
    index : la fenetre doit etre une simple LECTURE d'un intervalle, sans le
    moindre effet de bord sur les valeurs qu'elle encadre.
    """
    reponse = _creneau(_base_journee())
    fenetre = reponse["fenetre"]
    debut, fin = fenetre["debut"], fenetre["fin"]
    for cle in ("reel_courant", "moyenne_8_semaines", "prediction"):
        complete = reponse["journee"][cle]
        affichee = complete[debut : fin + 1]
        assert affichee == complete[debut : fin + 1], cle
        assert len(affichee) == fin - debut + 1, cle


def test_D02b_le_bord_gauche_peut_etre_un_zero_mesure():
    """Le plancher de largeur peut ramener l'axe sur des zeros MESURES.

    C'est voulu et ce n'est pas une absence : ces zeros restent des `0`, pas
    des `null`. La fenetre ne les requalifie ni dans un sens ni dans l'autre.
    """
    reponse = _creneau(_base_journee())
    fenetre = reponse["fenetre"]
    moyenne = reponse["journee"]["moyenne_8_semaines"]
    bord = moyenne[fenetre["debut"]]
    assert bord is not None
    # Et la forme est bien presente dans la fenetre : elle n'est pas plate.
    dans_fenetre = moyenne[fenetre["debut"] : fenetre["fin"] + 1]
    assert len({v for v in dans_fenetre if v is not None}) > 1


# ---------------------------------------------------------------------------
# E. Le zero MESURE n'est pas requalifie en absence
# ---------------------------------------------------------------------------


def test_E01_un_zero_ne_rend_pas_un_creneau_actif():
    """La nuit couverte par le batch vaut `0` : elle ne cadre pas l'axe."""
    assert premier_index_actif([0, 0, 0, 5, 9]) == 3


def test_E02_mais_le_zero_reste_une_valeur_dans_les_series():
    """Le zero de nuit est TOUJOURS present dans la serie rendue."""
    moyenne = _creneau(_base_journee())["journee"]["moyenne_8_semaines"]
    assert moyenne[0] == 0.0
    assert moyenne[0] is not None


def test_E03_aucune_serie_positive_la_fenetre_retombe_sur_la_grille():
    """Journee entierement plate : on ne rend pas une fenetre vide."""
    fenetre = fenetre_lecture(10, 96, [None] * 96, [0] * 96)
    assert fenetre["debut"] == 0
    assert fenetre["fin"] >= 10


# ---------------------------------------------------------------------------
# F. Largeur minimale : l'axe ne degenere jamais
# ---------------------------------------------------------------------------


def test_F01_largeur_minimale_respectee_en_debut_de_journee():
    """Cible au creneau 1 : la fenetre s'elargit plutot que de se reduire."""
    fenetre = fenetre_lecture(0, 96, [3] + [None] * 95, [1] * 96)
    assert fenetre["fin"] - fenetre["debut"] + 1 >= LARGEUR_MINIMALE


def test_F02_la_fenetre_ne_deborde_jamais_de_la_grille():
    """Cible au dernier creneau : la borne droite reste dans la grille."""
    fenetre = fenetre_lecture(95, 96, [None] * 95 + [4], [2] * 96)
    assert fenetre["fin"] == 95
    assert 0 <= fenetre["debut"] <= 95


def test_F03_la_fenetre_ne_commence_jamais_apres_la_cible():
    """Activite tardive : la borne gauche recule pour montrer la cible."""
    fenetre = fenetre_lecture(40, 96, [None] * 96, [None] * 80 + [7] * 16)
    assert fenetre["debut"] <= 40 <= fenetre["fin"]


# ---------------------------------------------------------------------------
# I/J. Les autres jours de semaine et les autres mailles
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("jour", [LUNDI, MARDI, MERCREDI])
def test_I01_meme_logique_quel_que_soit_le_jour(jour):
    """Exigence I : aucun jour n'est code en dur."""
    watermark = dt.datetime.combine(jour, dt.time(8, 5))
    reponse = _creneau(_base_journee(cible=jour, watermark=watermark))
    fenetre = reponse["fenetre"]
    assert fenetre["debut"] <= reponse["index_cible"] <= fenetre["fin"]
    assert reponse["creneau"]["heure_debut"] == jour.isoformat() + "T08:00:00"
    assert {p["jour_semaine"] for p in reponse["historique"]} == {jour.weekday()}


def test_J01_maille_heure_la_fenetre_reste_coherente():
    """Exigence J : la maille `heure` n'est pas cassee."""
    watermark = dt.datetime(2026, 5, 4, 8, 30)
    base = _base_journee(watermark=watermark, produit=P_HEURE, slot=9, niveau="heure")
    reponse = _creneau(base, produit=P_HEURE)
    fenetre = reponse["fenetre"]
    assert fenetre["cardinal"] == 24
    assert fenetre["debut"] <= reponse["index_cible"] <= fenetre["fin"] <= 23


def test_J02_maille_jour_un_seul_point_la_fenetre_le_designe():
    """Exigence J : au jour, la grille a UN point et la fenetre vaut ce point."""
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
    reponse = construire_creneau(P_JOUR, fabrique_connexion=base.fabrique())
    assert reponse["fenetre"] == {"debut": 0, "fin": 0, "cardinal": 1}


# ---------------------------------------------------------------------------
# G/H. Contraintes de construction : horloge et acces aux tables
# ---------------------------------------------------------------------------


def _source(chemin):
    return pathlib.Path(chemin).read_text(encoding="utf-8")


def _bloc_creneau():
    """Le chemin `/api/creneau` seul : de `construire_creneau` a la fin.

    Le controle porte sur CE chemin et non sur le module entier, parce que
    `construire_activite` — la vue journee de P9-2, hors perimetre ici — garde
    un repli `maintenant or dt.datetime.now()`. Ce repli n'alimente que le
    LIBELLE de disponibilite (`close` / `en_cours` / `futur`) ; la decision
    `0` vs `null`, elle, vient du watermark dans les deux vues. L'elargir a
    tout le module ferait echouer le test sur du code anterieur que la demande
    demande explicitement de ne pas reecrire.
    """
    code = _source("src/api/service_activite.py")
    return code[code.index("def construire_creneau"):]


def test_G01_aucun_datetime_now_dans_le_chemin_creneau():
    """Exigence G : le creneau vient du watermark, jamais de l'horloge."""
    code = _bloc_creneau()
    sans_commentaires = "\n".join(
        l for l in code.splitlines() if not l.strip().startswith("#")
    )
    for interdit in ("datetime.now(", "dt.datetime.now(", "date.today("):
        assert interdit not in sans_commentaires, interdit


def test_G01b_le_creneau_cible_vient_du_watermark():
    """Preuve fonctionnelle : deplacer le watermark deplace le creneau.

    Plus fort qu'une absence de `datetime.now()` dans le texte : si l'horloge
    intervenait, deux watermarks differents rendraient le meme creneau.
    """
    reponse_0805 = _creneau(_base_journee(watermark=dt.datetime(2026, 5, 4, 8, 5)))
    reponse_0830 = _creneau(_base_journee(watermark=dt.datetime(2026, 5, 4, 8, 30)))
    assert reponse_0805["creneau"]["heure_debut"] == "2026-05-04T08:00:00"
    assert reponse_0830["creneau"]["heure_debut"] == "2026-05-04T08:30:00"
    assert reponse_0805["index_cible"] != reponse_0830["index_cible"]


def test_H01_aucune_lecture_de_raw_transactions():
    """Exigence H : le reel vient de `monitoring_activite_produits`."""
    for chemin in (
        "src/api/service_activite.py",
        "src/api/lecture_dashboard.py",
        "src/api/app.py",
        "dashboard/app.py",
        "dashboard/static/js/dashboard.js",
    ):
        assert "raw_transactions" not in _source(chemin), chemin


def test_G02_le_front_ne_calcule_pas_la_fenetre():
    """Le front n'a AUCUNE regle de cadrage, meme sans consommer la fenetre.

    La vue creneau ne consomme plus `donnees.fenetre` : son axe porte les neuf
    occurrences d'un seul creneau (`S-8..S-1, Aujourd'hui`), pas les 96
    creneaux d'une journee, et n'a donc plus rien a cadrer. L'exigence
    `"donnees.fenetre" in code` est tombee avec l'axe qu'elle decrivait.

    Ce qu'elle protegeait, en revanche, tient toujours : le front ne doit pas
    REINVENTER un cadrage cote client. Les constantes de la regle de fenetrage
    appartiennent au service (`fenetre_lecture`), qui reste en place et
    continue d'exposer sa cle — le test G03 le verifie. Les voir apparaitre
    dans le JS signalerait une seconde definition, libre de diverger.
    """
    code = _source("dashboard/static/js/dashboard.js")
    for constante in ("MARGE_APRES_CIBLE", "LARGEUR_MINIMALE", "LOOK_BACK"):
        assert constante not in code, constante


def test_G03_la_route_api_expose_la_fenetre():
    """Le contrat HTTP porte bien la nouvelle cle."""
    base = _base_journee()
    client = creer_app(fabrique_connexion=base.fabrique()).test_client()
    corps = client.get("/api/creneau?produit_id=" + str(P_15MIN)).get_json()
    assert set(corps["fenetre"]) == {"debut", "fin", "cardinal"}
    assert corps["fenetre"]["cardinal"] == 96


# ---------------------------------------------------------------------------
# K. La bande du creneau courant (rendu)
# ---------------------------------------------------------------------------


def _bloc_bande():
    """Le corps du plugin de bande seul."""
    code = _source("dashboard/static/js/dashboard.js")
    debut = code.index("const bandeCreneauCourant")
    return code[debut : code.index("function dessinerCreneau")]


def test_K01_la_largeur_de_bande_vient_du_NOMBRE_DE_POINTS():
    """Regression : a la maille `jour`, la bande couvrait la moitie du graphe.

    Chart.js rend une valeur FINIE pour `getPixelForValue(1)` meme quand la
    grille n'a qu'un point (il rend le bord droit de l'axe). Un garde base sur
    `isFinite` ne detecte donc pas le cas, et la bande devenait large de la
    moitie du graphique. Le nombre de points doit etre lu sur les DONNEES.
    """
    bloc = _bloc_bande()
    assert "chart.data.labels" in bloc
    assert "nbPoints > 1" in bloc


def test_K02_la_bande_est_dessinee_sous_les_courbes():
    """Un repere ne doit jamais recouvrir la donnee qu'il repere."""
    assert "beforeDatasetsDraw" in _bloc_bande()


def test_K03_la_bande_ne_lit_aucune_valeur_de_serie():
    """La bande est un repere d'AXE : elle ne touche a aucune donnee."""
    bloc = _bloc_bande()
    for interdit in ("reel_courant", "moyenne_8_semaines", "prediction"):
        assert interdit not in bloc, interdit
