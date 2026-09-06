"""Le PROFIL des produits hors perimetre atteint le dashboard (etape P9-15).

Ce que cette etape prouve
-------------------------
P9-15 a ouvert `perimetre_profils()` aux 46 produits du referentiel : un produit
hors perimetre ML possede desormais un profil historique, et l'API le sert (voir
`test_dashboard_hors_perimetre_p9_12.py::test_T07b`). Le dernier maillon
manquait : `dashboard.js` n'ajoutait la serie « Profil batch (8 sem) » que sous
une garde `if (!horsPerimetre)`, heritee du temps ou ces produits n'avaient
effectivement aucun profil. La donnee etait donc envoyee par l'API, puis jetee
par le front — precisement pour les 25 produits que P9-15 visait, et pour qui le
profil est le SEUL reperage disponible puisque rien ne les predit.

Ces tests verrouillent la separation qui subsiste, et elle seule :

    prevision ML  -> reservee aux produits servis   (garde CONSERVEE)
    profil batch  -> ouvert a TOUS les produits     (garde LEVEE)

La part JS est testee sur le SOURCE, comme partout ailleurs dans ce projet : la
structure du `if` est verifiee par appariement d'accolades, et non par une
recherche de sous-chaine — un `assert "Profil batch" in code` passerait aussi
bien avant qu'apres la correction, et ne prouverait donc rien. C'est exactement
la faiblesse de `test_dashboard_p9_3.py::test_17`, qui reste inchange : il
verrouille la PRESENCE du mecanisme de statut, pas ce que ce mecanisme masque.

La part API verrouille les deux confusions que la valeur `0` rend possibles :
un profil de moyenne nulle est une VALEUR, une absence de profil est un `null`,
et rien ne doit les rapprocher.
"""

from __future__ import annotations

import datetime as dt
import pathlib

import pytest

from src.api.service_activite import construire_creneau
from tests.double_lecture_api import BaseDouble, ligne_profil, ligne_reel

SOURCE_JS = pathlib.Path("dashboard/static/js/dashboard.js")

#: Meme lundi de reference que P9-5 et P9-12.
LUNDI = dt.date(2026, 5, 4)

#: Produit HORS PERIMETRE (classe 3, strategie `aucune`, restitution `jour`).
P_HORS = 14  # Extourne

#: Produit ACTIF a 15 min, temoin de non-regression.
P_ACTIF = 39  # mobile to mobile emission

FLUX = "flux_test"
SLOT_JOUR = None
SLOT_15MIN = 51
WATERMARK = dt.datetime(2026, 5, 4, 12, 30)


def etat(watermark=WATERMARK, flux=FLUX):
    return {"flux": flux, "watermark_date_op": watermark, "maj_le": watermark}


@pytest.fixture(autouse=True)
def _flux_de_test(monkeypatch):
    """Le flux est pris de l'environnement, jamais fige dans le code."""
    monkeypatch.setenv("MYWAFACASH_BATCH_FLUX", FLUX)


# ---------------------------------------------------------------------------
# Outillage : lire la STRUCTURE du JS, pas seulement son texte
# ---------------------------------------------------------------------------


def _sans_commentaires(code: str) -> str:
    """Le source prive de ses commentaires `//`.

    Les commentaires NOMMENT `horsPerimetre` et « Profil batch » pour expliquer
    la regle. Les laisser fausserait l'appariement d'accolades comme la
    recherche des positions : un commentaire mentionnant un `if` n'est pas un
    `if`. Meme technique que `_code_executable` de P9-5.
    """
    return "\n".join(
        ligne.split("//")[0] if "//" in ligne else ligne
        for ligne in code.splitlines()
    )


def _blocs_des_gardes(code: str) -> list[tuple[int, int]]:
    """Bornes `[debut, fin]` de CHAQUE bloc gouverne par `if (!horsPerimetre)`.

    Toutes les gardes sont rendues, pas seulement la premiere. C'est le point
    important : avant la correction il y en avait DEUX — la prevision puis le
    profil — et ne regarder que la premiere aurait declare le profil « hors
    garde » alors qu'il etait masque par la seconde. Un tel test aurait passe
    avant comme apres, donc n'aurait rien prouve.

    L'accolade fermante est trouvee par APPARIEMENT, pas par une indentation
    supposee : c'est ce qui rend le test insensible au reformatage.
    """
    garde = "if (!horsPerimetre) {"
    blocs: list[tuple[int, int]] = []
    depart = 0
    while (debut := code.find(garde, depart)) != -1:
        profondeur = 0
        for position in range(debut + len(garde) - 1, len(code)):
            if code[position] == "{":
                profondeur += 1
            elif code[position] == "}":
                profondeur -= 1
                if profondeur == 0:
                    blocs.append((debut, position))
                    break
        else:
            raise AssertionError(
                "accolade fermante introuvable pour `if (!horsPerimetre)`"
            )
        depart = debut + len(garde)
    assert blocs, "aucune garde `if (!horsPerimetre)` trouvee"
    return blocs


# ---------------------------------------------------------------------------
# 1. Le front : ce que la garde de statut masque, et ce qu'elle ne masque plus
# ---------------------------------------------------------------------------


def test_01_une_seule_garde_de_statut_subsiste():
    """Deux gardes existaient ; celle du profil a ete levee, pas les deux.

    Le compte est verifie sur le code NU : si une seconde garde reapparaissait
    — autour du profil ou d'une future serie — ce test la signalerait avant
    qu'elle ne masque quoi que ce soit en silence.
    """
    code = _sans_commentaires(SOURCE_JS.read_text(encoding="utf-8"))
    assert code.count("if (!horsPerimetre) {") == 1, (
        "une seule garde de statut doit subsister : celle de la PREVISION"
    )


def test_02_la_prevision_reste_masquee_hors_perimetre():
    """Regle CONSERVEE : un hors perimetre ne recoit aucune prevision ML."""
    code = _sans_commentaires(SOURCE_JS.read_text(encoding="utf-8"))
    blocs = _blocs_des_gardes(code)
    assert any(
        'label: "Prédiction"' in code[debut:fin] for debut, fin in blocs
    ), "la serie « Prédiction » doit rester DANS une garde de statut"


def test_03_le_profil_est_trace_pour_tous_les_produits():
    """Regle LEVEE (P9-15) : le profil sort de la garde de statut.

    C'est le coeur de la correction. La serie doit exister dans le fichier ET
    se trouver hors de TOUTE garde de statut — les deux ensemble, car
    « presente dans le fichier » etait deja vrai quand elle etait masquee, et
    « hors de la PREMIERE garde » l'etait aussi (elle vivait dans la seconde).
    """
    code = _sans_commentaires(SOURCE_JS.read_text(encoding="utf-8"))
    profil = code.index('label: "Profil batch (8 sem)"')
    for debut, fin in _blocs_des_gardes(code):
        assert not (debut < profil < fin), (
            "la serie « Profil batch (8 sem) » ne doit plus dependre du "
            "statut : un produit hors perimetre ML possede un profil depuis "
            "P9-15"
        )


def test_04_la_serie_profil_ne_retombe_jamais_a_zero():
    """Un profil absent laisse un TROU, il ne devient pas un zero.

    C'est ce qui rend la garde inutile : la serie porte deja `null` la ou
    aucun profil n'existe, et `spanGaps: false` y interrompt la courbe. Sans
    cette propriete, lever la garde ferait apparaitre une fausse ligne a zero.
    """
    code = SOURCE_JS.read_text(encoding="utf-8")
    assert "estAbsent(point.profil) ? null : point.profil.nb_transactions_moyen" in code
    code_nu = _sans_commentaires(code)
    for interdit in ("point.profil || 0", "point.profil ?? 0"):
        assert interdit not in code_nu, (
            f"{interdit!r} traiterait un profil de moyenne 0 comme absent"
        )


# ---------------------------------------------------------------------------
# 2. Le contrat API qui alimente ces series
# ---------------------------------------------------------------------------


def _reponse(produit, profils, niveau_slot):
    base = BaseDouble(
        reel=[ligne_reel(produit, LUNDI, niveau_slot,
                         5, niveau="jour" if niveau_slot is None else "15min")],
        previsions=[],
        profils=profils,
        etat_batch=[etat()],
    )
    return construire_creneau(
        produit, date=LUNDI, fabrique_connexion=base.fabrique()
    )


def test_05_un_hors_perimetre_porte_son_profil_sans_prevision():
    """Les deux regles dans la MEME reponse : profil oui, prevision non."""
    reponse = _reponse(
        P_HORS,
        [ligne_profil(P_HORS, SLOT_JOUR, jour_semaine=0, moyen=4.25,
                      niveau="jour")],
        SLOT_JOUR,
    )
    assert reponse["produit"]["statut_perimetre"] == "hors_perimetre"
    assert reponse["profil"] is not None
    assert reponse["profil"]["nb_transactions_moyen"] == 4.25
    assert reponse["prediction"]["value"] is None


def test_06_un_profil_de_moyenne_zero_est_une_valeur():
    """`0` n'est PAS une absence.

    Depuis P9-13, une moyenne nulle est un resultat courant : 3 471 lignes de
    `monitoring_profils_produits` en portent une. Servir `None` a leur place
    ferait passer une mesure pour une ignorance.
    """
    reponse = _reponse(
        P_HORS,
        [ligne_profil(P_HORS, SLOT_JOUR, jour_semaine=0, moyen=0.0,
                      median=0.0, ecart_type=0.0, mini=0, maxi=0, nb_jours=7,
                      niveau="jour")],
        SLOT_JOUR,
    )
    profil = reponse["profil"]
    assert profil is not None, "un profil de moyenne 0 ne doit jamais valoir None"
    assert profil["nb_transactions_moyen"] == 0.0
    assert profil["nb_transactions_max"] == 0
    assert profil["nb_jours_analyse"] == 7


def test_07_une_absence_reelle_de_profil_reste_nulle():
    """Aucun profil en base -> `None`. Rien n'est fabrique.

    Le pendant du test precedent : `0` et `None` doivent rester distincts DANS
    LES DEUX SENS. Lever la garde du front ne doit pas s'accompagner d'un
    profil de complaisance cote API.
    """
    reponse = _reponse(P_HORS, [], SLOT_JOUR)
    assert reponse["profil"] is None


def test_08_non_regression_un_produit_actif_garde_son_profil():
    """Le temoin : la correction ne retire rien aux produits servis."""
    reponse = _reponse(
        P_ACTIF,
        [ligne_profil(P_ACTIF, SLOT_15MIN, jour_semaine=0, moyen=39.5)],
        SLOT_15MIN,
    )
    assert reponse["produit"]["statut_perimetre"] == "actif"
    assert reponse["profil"]["nb_transactions_moyen"] == 39.5
