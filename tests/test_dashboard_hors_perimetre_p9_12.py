"""Monitoring JOUR des produits hors perimetre (etape P9-12).

Ce que cette etape prouve
-------------------------
Les 25 produits `hors_perimetre` n'ont volontairement AUCUNE prevision. Leur
reel, lui, est bien agrege par le batch a la maille `jour` (une ligne par
produit et par date). Le dashboard les affichait deja, mais en presentant
l'absence de prevision comme une anomalie : « Aucune prevision enregistree pour
ce creneau » est le message d'un produit PREVISIBLE dont la prevision manque
par incident.

La distinction que ces tests verrouillent est donc celle-ci :

    A. `statut_perimetre = "hors_perimetre"`         -> pas de prevision, VOULU
    B. `statut_perimetre = "actif"` + valeur absente -> anomalie technique

Le discriminant est le STATUT, jamais `prediction.value === null` — les deux cas
produisent la meme valeur nulle, et les confondre ferait passer une decision de
perimetre pour une panne.

Aucun backend n'a ete modifie pour cette etape : ces tests le PROUVENT en
verifiant que la reponse d'un hors perimetre porte deja tout ce qu'il faut. La
modification est entierement dans `dashboard/static/js/dashboard.js`, dont la
part testable ici est le CONTRAT qui l'alimente.
"""

from __future__ import annotations

import datetime as dt

import pytest

from src.api.service_activite import construire_creneau, dates_historiques
from tests.double_lecture_api import (
    BaseDouble,
    ligne_prevision,
    ligne_profil,
    ligne_reel,
)

#: Meme lundi de reference que P9-5 : la journee du scenario de demonstration.
LUNDI = dt.date(2026, 5, 4)

#: Deux produits HORS PERIMETRE du registre (classe 3, strategie `aucune`,
#: maille `null` -> restitution `jour`).
P_HORS = 14   # Extourne
P_HORS_2 = 1  # Alimentation Detaillant reception

#: Le temoin de non-regression : un produit ACTIF a la MEME maille `jour`.
#: Meme maille, statut different — c'est ce qui isole le statut comme seule
#: variable entre les deux.
P_JOUR_ACTIF = 28  # Retour Cash Express -> mm56

FLUX = "flux_test"

#: A la maille `jour`, le creneau est la journee : son slot est `NULL`.
SLOT_JOUR = None

#: Watermark en cours de journee : le 4 mai n'est pas clos.
WATERMARK = dt.datetime(2026, 5, 4, 12, 30)

#: Le reel servi aux 8 lundis. Ces valeurs sont celles observees en base reelle
#: pour `Extourne` : un produit hors perimetre a une activite faible mais NON
#: NULLE, et c'est precisement ce que l'evolution rend visible.
REEL_8_LUNDIS = [13, 10, 2, 1, 8, 0, 5, 4]


def etat(watermark, flux=FLUX):
    return {"flux": flux, "watermark_date_op": watermark, "maj_le": watermark}


@pytest.fixture(autouse=True)
def _flux_de_test(monkeypatch):
    """Le flux est pris de l'environnement, jamais fige dans le code."""
    monkeypatch.setenv("MYWAFACASH_BATCH_FLUX", FLUX)


def _huit_lundis():
    """Les 8 occurrences que l'API doit lire.

    NON recalculees ici : la liste vient de `dates_historiques`, la fonction
    meme que le service utilise. Recopier les dates a la main les laisserait
    diverger silencieusement de celles qui sont reellement lues.
    """
    return dates_historiques(LUNDI)


def _reel_jour(produit, valeurs=None):
    """Le reel JOUR d'un produit sur les 8 lundis precedents."""
    return [
        ligne_reel(produit, jour, SLOT_JOUR, valeur, niveau="jour")
        for jour, valeur in zip(_huit_lundis(), valeurs or REEL_8_LUNDIS)
    ]


def _base_hors_perimetre(produit=P_HORS, previsions=None, profils=None):
    """Une base ou les 8 lundis precedents portent un reel JOUR au produit."""
    return BaseDouble(
        reel=_reel_jour(produit),
        # Aucune prevision, aucun profil : c'est l'etat REEL de la base pour un
        # produit hors perimetre, pas une base appauvrie pour le test.
        previsions=previsions if previsions is not None else [],
        profils=profils if profils is not None else [],
        etat_batch=[etat(WATERMARK)],
    )


def _creneau(base, produit=P_HORS, **kw):
    return construire_creneau(produit, fabrique_connexion=base.fabrique(), **kw)


# ---------------------------------------------------------------------------
# Test 1 — le produit est selectionnable
# ---------------------------------------------------------------------------


def test_T01_un_produit_hors_perimetre_est_servi_sans_erreur():
    """Le selecteur du dashboard est peuple depuis `/api/produits`, qui ne
    filtre rien. Encore faut-il que la lecture du produit CHOISI aboutisse : un
    404 ou une exception le rendrait selectionnable mais inutilisable."""
    reponse = _creneau(_base_hors_perimetre())

    assert reponse["produit"]["produit_id"] == P_HORS
    # Le statut et la strategie sont SERVIS : c'est sur eux que le front se
    # branche, et non sur la nullite de la prevision.
    assert reponse["produit"]["statut_perimetre"] == "hors_perimetre"
    assert reponse["produit"]["strategie_code"] == "aucune"


def test_T01b_la_maille_de_restitution_est_jour():
    """`maille: null` au registre (pas de maille de SERVICE) doit donner une
    restitution `jour`, et surtout aucun faux creneau 15 min."""
    reponse = _creneau(_base_hors_perimetre())

    assert reponse["niveau_agregation"] == "jour"
    assert reponse["creneau"]["plage_horaire_id"] is None
    # Contrainte `CK_monitoring_forme_maille` : au jour, les bornes sont NULL.
    assert reponse["creneau"]["heure_debut"] is None
    assert reponse["creneau"]["heure_fin"] is None
    # UN seul point dans la grille : la journee EST le creneau.
    assert reponse["grille"] == [
        {"plage_horaire_id": None, "heure_debut": None, "heure_fin": None}
    ]


# ---------------------------------------------------------------------------
# Test 2 — l'activite reelle journaliere est affichee
# ---------------------------------------------------------------------------


def test_T02_le_reel_journalier_est_servi():
    """Le coeur de la demande : le reel doit rester VISIBLE. « Hors perimetre »
    signifie « pas de prevision fiable demontree », pas « pas de donnee »."""
    reponse = _creneau(_base_hors_perimetre())

    valeurs = [point["reel"] for point in reponse["historique"]]
    assert valeurs == REEL_8_LUNDIS

    # La serie de la journee porte le meme axe, a un seul point.
    assert len(reponse["journee"]["reel_courant"]) == 1


def test_T02b_un_zero_reste_un_zero_mesure():
    """Le `0` du 6e lundi est une MESURE, pas une absence. Le confondre avec
    `null` ferait disparaitre une journee reellement observee a zero."""
    reponse = _creneau(_base_hors_perimetre())

    sixieme = reponse["historique"][5]
    assert sixieme["reel"] == 0
    assert sixieme["reel"] is not None


# ---------------------------------------------------------------------------
# Test 3 — l'historique 8 semaines est celui de la vue jour existante
# ---------------------------------------------------------------------------


def test_T03_l_historique_est_les_8_occurrences_du_meme_jour_de_semaine():
    """Le mecanisme des « 8 semaines » n'est PAS modifie : 8 occurrences du
    meme jour de semaine, espacees de 7 jours, du plus ancien au plus recent,
    la date du jour exclue. C'est exactement `dates_historiques`."""
    reponse = _creneau(_base_hors_perimetre())
    historique = reponse["historique"]

    assert len(historique) == 8

    dates = [dt.date.fromisoformat(point["date"]) for point in historique]
    assert dates == _huit_lundis()

    # Pas de 7 jours, ordre croissant, aucune date posterieure au jour cible.
    for precedent, suivant in zip(dates, dates[1:]):
        assert (suivant - precedent).days == 7
    assert all(date < LUNDI for date in dates)
    # Toutes un LUNDI, comme le jour observe.
    assert {date.weekday() for date in dates} == {0}


def test_T03b_l_etiquette_d_axe_est_la_date_de_l_occurrence():
    """Le front affiche `label` tel quel : il doit dater la BONNE occurrence."""
    reponse = _creneau(_base_hors_perimetre())

    for point in reponse["historique"]:
        attendu = dt.date.fromisoformat(point["date"]).strftime("%d/%m")
        assert point["label"] == attendu


# ---------------------------------------------------------------------------
# Test 4 — la prediction reste absente, et aucune valeur n'est fabriquee
# ---------------------------------------------------------------------------


def test_T04_aucune_prediction_n_est_produite():
    """`value = null` — et surtout pas `0`. Un zero serait une PREVISION
    (« nous prevoyons zero transaction »), pas une absence de prevision."""
    reponse = _creneau(_base_hors_perimetre())

    assert reponse["prediction"] == {"value": None, "statut": None, "message": None}


def test_T04b_l_axe_de_la_journee_ne_porte_aucune_prediction():
    """`journee.prediction` est l'axe d'alignement du front. Il doit rester
    entierement nul : y poser un `0` dessinerait une courbe de prevision."""
    reponse = _creneau(_base_hors_perimetre())

    assert reponse["journee"]["prediction"] == [None]


def test_T04c_le_front_distingue_l_absence_VOULUE_de_l_absence_ANORMALE():
    """La propriete centrale de l'etape.

    Les deux produits rendent `prediction.value = null`. Seul `statut_perimetre`
    les separe — et c'est donc lui, et lui seul, que le JS doit lire.
    """
    base_hors = _base_hors_perimetre(produit=P_HORS)
    # Un produit ACTIF dont la prevision manque : la base n'en porte aucune
    # pour lui non plus.
    base_actif = BaseDouble(
        reel=_reel_jour(P_JOUR_ACTIF),
        previsions=[],
        profils=[],
        etat_batch=[etat(WATERMARK)],
    )

    hors = _creneau(base_hors, produit=P_HORS)
    actif = _creneau(base_actif, produit=P_JOUR_ACTIF)

    # Meme valeur nulle des deux cotes : la valeur ne peut donc PAS servir de
    # discriminant.
    assert hors["prediction"]["value"] is None
    assert actif["prediction"]["value"] is None

    # Mais des statuts differents : voila le discriminant.
    assert hors["produit"]["statut_perimetre"] == "hors_perimetre"
    assert actif["produit"]["statut_perimetre"] == "actif"
    assert hors["produit"]["strategie_code"] == "aucune"
    assert actif["produit"]["strategie_code"] != "aucune"


# ---------------------------------------------------------------------------
# Test 5 — aucune serie « Prediction » n'est traçable
# ---------------------------------------------------------------------------


def test_T05_aucune_donnee_ne_permettrait_de_tracer_une_serie_prediction():
    """Le JS retire le jeu « Prediction » sur le statut. Ce test verrouille le
    versant DONNEES : meme si le jeu etait trace, il n'y aurait rien dedans."""
    reponse = _creneau(_base_hors_perimetre())

    # La serie que `dessinerCreneau` construirait : 8 `null` puis la valeur du
    # jour observe.
    serie = [None] * len(reponse["historique"]) + [reponse["prediction"]["value"]]
    assert all(valeur is None for valeur in serie)


def test_T05b_l_API_recopie_ce_qu_elle_lit_le_front_decide_de_l_affichage():
    """Garde-fou sur la repartition des roles.

    L'API ne CENSURE pas : si une ligne de prevision existait, elle la
    recopierait. C'est le FRONT qui ne la trace pas, sur le STATUT. En
    exploitation aucune ligne n'existe pour ces produits ; ce test documente
    que le `null` habituel vient de l'absence de ligne, pas d'un filtrage API.
    """
    base = _base_hors_perimetre(
        previsions=[ligne_prevision(P_HORS, LUNDI, SLOT_JOUR, 42.0, niveau="jour")]
    )
    reponse = _creneau(base)

    assert reponse["prediction"]["value"] == 42.0
    # Le statut, lui, reste celui du registre : c'est sur lui que le JS coupe.
    assert reponse["produit"]["statut_perimetre"] == "hors_perimetre"


# ---------------------------------------------------------------------------
# Test 6 — la MM4 n'est pas modifiee
# ---------------------------------------------------------------------------


def test_T06_la_mm4_est_servie_pour_un_hors_perimetre():
    """La MM4 n'est PAS une prevision : c'est une reference metier calculee sur
    le reel OBSERVE. Elle doit donc continuer de fonctionner exactement comme
    avant, hors perimetre compris — l'evolution ne la touche pas."""
    reponse = _creneau(_base_hors_perimetre())

    for point in reponse["historique"]:
        assert "moyenne_mobile_4s" in point


def test_T06b_la_mm4_ne_depend_pas_du_statut_du_produit():
    """Aucun recalcul specifique aux hors perimetre.

    Le MEME reel est servi a un produit hors perimetre et a un produit actif :
    si le statut entrait dans le calcul de la MM4, les deux series
    differeraient. Elles doivent etre identiques.
    """
    base_hors = _base_hors_perimetre(produit=P_HORS)
    base_actif = BaseDouble(
        reel=_reel_jour(P_JOUR_ACTIF),
        previsions=[],
        profils=[],
        etat_batch=[etat(WATERMARK)],
    )

    mm4_hors = [
        point["moyenne_mobile_4s"]
        for point in _creneau(base_hors, P_HORS)["historique"]
    ]
    mm4_actif = [
        point["moyenne_mobile_4s"]
        for point in _creneau(base_actif, P_JOUR_ACTIF)["historique"]
    ]

    assert mm4_hors == mm4_actif


# ---------------------------------------------------------------------------
# Test 7 — non-regression des produits actifs
# ---------------------------------------------------------------------------


def test_T07_un_produit_jour_actif_garde_sa_prevision_et_son_profil():
    """Le temoin. Meme maille `jour`, meme forme de base, mais statut `actif` :
    tout ce que l'evolution retire au hors perimetre doit rester ici."""
    base = BaseDouble(
        reel=_reel_jour(P_JOUR_ACTIF),
        previsions=[
            ligne_prevision(P_JOUR_ACTIF, LUNDI, SLOT_JOUR, 8.5, niveau="jour")
        ],
        profils=[
            ligne_profil(
                P_JOUR_ACTIF, SLOT_JOUR, jour_semaine=0, moyen=7.25, niveau="jour"
            )
        ],
        etat_batch=[etat(WATERMARK)],
    )
    reponse = _creneau(base, produit=P_JOUR_ACTIF)

    assert reponse["produit"]["statut_perimetre"] == "actif"
    # La prevision est LUE et servie : inchangee.
    assert reponse["prediction"]["value"] == 8.5
    assert reponse["prediction"]["statut"] == "ok"
    # Le profil aussi : la garde `statut == "actif"` du service le laisse lire.
    assert reponse["profil"] is not None
    assert reponse["profil"]["nb_transactions_moyen"] == 7.25
    # Et l'axe de la journee porte bien la prevision.
    assert reponse["journee"]["prediction"] == [8.5]


def test_T07b_le_profil_est_desormais_lu_pour_un_hors_perimetre():
    """Le profil d'un hors-perimetre REMONTE (P9-15).

    Ce test assertait l'inverse jusqu'a P9-15 : la lecture etait gardee derriere
    `statut_perimetre == "actif"`, si bien qu'un profil present en base ne
    remontait pas. La garde est levee — le profil est une valeur de SECOURS, et
    c'est pour un produit qu'aucune prevision ne couvre qu'elle sert le plus.

    Le profil est LU, jamais fabrique : la base double en porte un, et c'est
    celui-la qui remonte. Aucune prevision n'est ouverte pour autant.
    """
    base = _base_hors_perimetre(
        profils=[
            ligne_profil(P_HORS, SLOT_JOUR, jour_semaine=0, moyen=99.0, niveau="jour")
        ]
    )
    reponse = _creneau(base)

    assert reponse["profil"] is not None
    assert reponse["profil"]["nb_transactions_moyen"] == 99.0
    # Le fallback n'ouvre AUCUNE prevision : l'enveloppe reste vide de valeur.
    assert reponse["prediction"]["value"] is None


def test_T07c_un_second_produit_hors_perimetre_se_comporte_identiquement():
    """Le comportement tient au STATUT, pas a un identifiant particulier."""
    reponse = _creneau(_base_hors_perimetre(produit=P_HORS_2), produit=P_HORS_2)

    assert reponse["produit"]["statut_perimetre"] == "hors_perimetre"
    assert reponse["niveau_agregation"] == "jour"
    assert reponse["prediction"]["value"] is None
    assert [p["reel"] for p in reponse["historique"]] == REEL_8_LUNDIS
