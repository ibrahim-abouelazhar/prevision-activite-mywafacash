"""Profils historiques : la fenetre en OCCURRENCES (etape P9-14).

Ce que ces tests demontrent
---------------------------
La regle metier — `absence couverte -> 0`, `absence non couverte -> exclue` —
etait deja acquise en P9-13. Ce que cette etape ajoute est le PARAMETRAGE : la
profondeur de la fenetre est nommee dans son unite metier (le nombre
d'observations qui fondent la moyenne de secours) et n'est ecrite qu'a UN seul
endroit, `NB_OCCURRENCES_DEFAUT`.

L'enjeu reel de ces tests est donc le test 15 : demontrer que passer de 8 a une
autre valeur ne demande AUCUNE reecriture de la logique. C'est ce qui rendra la
migration vers 52, en fin de projet, mecanique.

Le fait porteur, verifie ici plutot que suppose : la cle metier ne contient
aucune date, donc un profil retient exactement UNE periode par semaine, a
chacune des trois mailles. N semaines valent donc exactement N occurrences.

Aucune base SQL n'est touchee : tout est en memoire. Aucun modele n'est
reentraine, et `monitoring_activite_produits` reste sparse.
"""

from __future__ import annotations

import datetime as dt

import pandas as pd
import pytest

from src.data.profils_produits import (
    FENETRE_SEMAINES_DEFAUT,
    NB_OCCURRENCES_DEFAUT,
    calculer_profils,
    fenetre_occurrences,
)

FERIES_VIDES: set[pd.Timestamp] = set()

PERIMETRE_TEST = {7: "15min", 8: "heure", 9: "jour"}

SLOT = 33

#: Huit lundis consecutifs : la cle de profil les regroupe tous les huit, ce
#: qui donne exactement OCCURRENCES_FIXTURE occurrences a une seule cle.
LUNDIS = [
    "2026-03-02", "2026-03-09", "2026-03-16", "2026-03-23",
    "2026-03-30", "2026-04-06", "2026-04-13", "2026-04-20",
]

#: Profondeur de la FIXTURE, deliberement decouplee de `NB_OCCURRENCES_DEFAUT`.
#:
#: Ces tests demontrent la REGLE de couverture — « absence couverte -> 0,
#: absence non couverte -> exclue » — sur un jeu de huit occurrences dont
#: chacune est posee a la main. Ils n'ont jamais porte sur la valeur du defaut,
#: qui est verifiee par le seul `test_15c`.
#:
#: Les faire dependre du defaut les a rendus faux quand P10 l'a porte a 52 : la
#: fenetre remontait alors 44 semaines avant le premier lundi de la fixture, et
#: `nb_jours_analyse` valait 52 la ou le jeu de donnees n'en decrit que 8. Le
#: nombre est donc ecrit ici, aupres des donnees qu'il decrit.
OCCURRENCES_FIXTURE = len(LUNDIS)

#: Watermark couvrant integralement le dernier lundi de LUNDIS.
WM_TOUT_COUVERT = dt.datetime(2026, 4, 21)


def ligne(date, nb, niveau="15min", slot=SLOT, produit_id=7):
    return {
        "date_plage": pd.Timestamp(date),
        "plage_horaire_id": slot,
        "niveau_agregation": niveau,
        "produit_id": produit_id,
        "nb_transactions": nb,
    }


def source(*lignes):
    return pd.DataFrame(list(lignes))


def profil_du_slot(profils, slot=SLOT, jour_semaine=0, niveau=None):
    """Le profil du creneau observe, un LUNDI par defaut.

    `niveau` doit etre precise des que le meme numero de slot existe a
    plusieurs mailles : la deduction peuple les trois produits du perimetre, et
    le slot 9 vit a la fois dans la grille 15 min (1..96) et horaire (1..24).
    """
    retenues = profils[profils["jour_semaine"] == jour_semaine]
    if niveau is not None:
        retenues = retenues[retenues["niveau_agregation"] == niveau]
    if slot is None:
        retenues = retenues[retenues["plage_horaire_id"].isna()]
    else:
        retenues = retenues[retenues["plage_horaire_id"] == slot]
    assert len(retenues) == 1, f"attendu 1 profil pour le slot {slot}, {len(retenues)}"
    return retenues.iloc[0]


def calcul(table, nb_occurrences=OCCURRENCES_FIXTURE, fin=LUNDIS[-1],
           watermark=WM_TOUT_COUVERT, perimetre=None):
    return calculer_profils(
        table,
        fenetre=fenetre_occurrences(fin, nb_occurrences),
        perimetre=perimetre or PERIMETRE_TEST,
        feries=FERIES_VIDES,
        watermark=watermark,
    )


# ----------------------------------------------------------------------
# TEST 1 — huit occurrences couvertes et toutes actives
# ----------------------------------------------------------------------


def test_01_huit_occurrences_actives():
    table = source(*(ligne(j, 10 + i) for i, j in enumerate(LUNDIS)))
    profils, _ = calcul(table)
    profil = profil_du_slot(profils)
    assert profil["nb_jours_analyse"] == 8
    assert profil["nb_transactions_moyen"] == pytest.approx(13.5)


# ----------------------------------------------------------------------
# TEST 2 / 4 / 6 — les absences couvertes valent zero et comptent
# ----------------------------------------------------------------------


def test_02_absences_couvertes_valent_zero():
    """[10, absence, 8, absence, 12, 5, absence, 7] -> 8 observations.

    L'exemple metier de l'encadrant, mot pour mot. Le denominateur est 8 et non
    5 : c'est tout l'objet de la regle.
    """
    table = source(
        ligne(LUNDIS[0], 10), ligne(LUNDIS[2], 8), ligne(LUNDIS[4], 12),
        ligne(LUNDIS[5], 5), ligne(LUNDIS[7], 7),
    )
    profils, rapport = calcul(table)
    profil = profil_du_slot(profils)

    assert profil["nb_jours_analyse"] == 8
    assert profil["nb_transactions_moyen"] == pytest.approx(42 / 8)
    assert rapport.zeros_deduits > 0
    # Le piege : la moyenne des seules valeurs presentes vaudrait 8,4.
    assert profil["nb_transactions_moyen"] != pytest.approx(42 / 5)


def test_04_absence_couverte_est_un_zero():
    table = source(ligne(LUNDIS[0], 10))
    profil = profil_du_slot(calcul(table)[0])
    assert profil["nb_jours_analyse"] == 8
    assert profil["nb_transactions_min"] == 0
    assert profil["nb_transactions_moyen"] == pytest.approx(10 / 8)


def test_06_denominateur_de_la_moyenne():
    """somme / nb periodes COUVERTES, jamais / nb periodes actives."""
    table = source(ligne(LUNDIS[0], 30), ligne(LUNDIS[3], 30))
    profil = profil_du_slot(calcul(table)[0])
    assert profil["nb_transactions_moyen"] == pytest.approx(60 / 8)


# ----------------------------------------------------------------------
# TEST 3 / 5 — les periodes NON couvertes sont exclues, pas mises a zero
# ----------------------------------------------------------------------


def test_03_occurrences_non_couvertes_exclues():
    """Watermark au 4e lundi : les lundis suivants ne sont pas couverts."""
    table = source(ligne(LUNDIS[0], 10), ligne(LUNDIS[2], 8))
    profils, rapport = calcul(table, watermark=dt.datetime(2026, 3, 24))
    profil = profil_du_slot(profils)

    assert profil["nb_jours_analyse"] == 4
    assert profil["nb_transactions_moyen"] == pytest.approx(18 / 4)
    assert rapport.periodes_non_couvertes > 0


def test_05_absence_non_couverte_nest_pas_zero():
    table = source(ligne(LUNDIS[0], 10))
    sans = profil_du_slot(calcul(table, watermark=dt.datetime(2026, 3, 3))[0])
    # Une seule occurrence couverte : la moyenne est la valeur elle-meme.
    assert sans["nb_jours_analyse"] == 1
    assert sans["nb_transactions_moyen"] == pytest.approx(10.0)


# ----------------------------------------------------------------------
# TEST 7 — toutes les statistiques portent le meme vecteur
# ----------------------------------------------------------------------


def test_07_toutes_les_stats_incluent_les_zeros():
    table = source(ligne(LUNDIS[0], 10), ligne(LUNDIS[1], 6))
    profil = profil_du_slot(calcul(table)[0])
    vecteur = pd.Series([10, 6, 0, 0, 0, 0, 0, 0])

    assert profil["nb_transactions_moyen"] == pytest.approx(vecteur.mean())
    assert profil["nb_transactions_median"] == pytest.approx(vecteur.median())
    assert profil["ecart_type"] == pytest.approx(vecteur.std())
    assert profil["nb_transactions_min"] == 0
    assert profil["nb_transactions_max"] == 10


# ----------------------------------------------------------------------
# TEST 8 / 9 / 10 / 11 — les trois mailles
# ----------------------------------------------------------------------


def test_10_maille_15min():
    table = source(*(ligne(j, 4) for j in LUNDIS))
    assert profil_du_slot(calcul(table)[0], niveau="15min")["nb_jours_analyse"] == 8


def test_09_maille_heure():
    table = source(*(ligne(j, 4, niveau="heure", slot=9, produit_id=8) for j in LUNDIS))
    profil = profil_du_slot(calcul(table)[0], slot=9, niveau="heure")
    assert profil["nb_jours_analyse"] == 8
    assert profil["niveau_agregation"] == "heure"


def test_08_maille_jour():
    table = source(
        *(ligne(j, 4, niveau="jour", slot=None, produit_id=9) for j in LUNDIS)
    )
    profil = profil_du_slot(calcul(table)[0], slot=None, niveau="jour")
    assert profil["nb_jours_analyse"] == 8
    assert profil["niveau_agregation"] == "jour"


def test_11_maille_jour_plage_horaire_reste_null():
    """La maille jour ne doit jamais fabriquer de faux creneau 1..96.

    Ni etre avalee par `groupby(dropna=True)`, qui ferait disparaitre TOUS les
    profils journaliers en silence.
    """
    table = source(ligne(LUNDIS[0], 4, niveau="jour", slot=None, produit_id=9))
    profils, _ = calcul(table)
    journaliers = profils[profils["niveau_agregation"] == "jour"]
    assert len(journaliers) > 0
    assert journaliers["plage_horaire_id"].isna().all()


# ----------------------------------------------------------------------
# TEST 12 / 13 — produit intermittent, et Virement recu
# ----------------------------------------------------------------------


def test_12_produit_intermittent():
    """Une seule occurrence active sur huit : la moyenne s'effondre, et c'est
    le comportement VOULU — un produit qui n'agit qu'un lundi sur huit a bien
    une activite habituelle faible."""
    table = source(ligne(LUNDIS[0], 80))
    profil = profil_du_slot(calcul(table)[0])
    assert profil["nb_jours_analyse"] == 8
    assert profil["nb_transactions_moyen"] == pytest.approx(10.0)
    assert profil["nb_transactions_median"] == pytest.approx(0.0)


def test_13_virement_recu_produit_33():
    """Produit 33, maille jour, strategie `regle_paie` — non modifiee ici."""
    perimetre = {33: "jour"}
    table = source(
        ligne(LUNDIS[0], 97328, niveau="jour", slot=None, produit_id=33),
        ligne(LUNDIS[4], 1215, niveau="jour", slot=None, produit_id=33),
    )
    profils, _ = calcul(table, perimetre=perimetre)
    profil = profil_du_slot(profils, slot=None, niveau="jour")

    assert profil["produit_id"] == 33
    assert profil["nb_jours_analyse"] == 8
    assert profil["nb_transactions_max"] == 97328
    assert profil["nb_transactions_moyen"] == pytest.approx((97328 + 1215) / 8)


# ----------------------------------------------------------------------
# TEST 14 — le perimetre reste celui des produits actifs
# ----------------------------------------------------------------------


def test_14_hors_perimetre_reste_exclu():
    """Un produit hors perimetre n'obtient AUCUN profil, et surtout aucune
    grille de zeros : il est ecarte, pas mis a zero."""
    table = source(
        ligne(LUNDIS[0], 10),
        ligne(LUNDIS[0], 99, produit_id=42),
    )
    profils, rapport = calcul(table)
    assert 42 not in set(profils["produit_id"])
    assert 42 in rapport.produits_hors_perimetre_ecartes


# ----------------------------------------------------------------------
# TEST 15 — LE test de la migration vers 52
# ----------------------------------------------------------------------


def test_15_le_nombre_d_occurrences_pilote_seul_la_fenetre():
    """Changer le seul parametre change la fenetre, et rien d'autre.

    C'est la garantie demandee pour la fin de projet : `8 -> 52` devra etre un
    changement de valeur, pas une reecriture.
    """
    table = source(*(ligne(j, 5) for j in LUNDIS))
    wm = dt.datetime(2026, 4, 21)

    p8 = profil_du_slot(calcul(table, nb_occurrences=8, watermark=wm)[0])
    p10 = profil_du_slot(calcul(table, nb_occurrences=10, watermark=wm)[0])

    assert p8["nb_jours_analyse"] == 8
    assert p10["nb_jours_analyse"] == 10
    # Deux occurrences de plus, toutes deux sans activite : la somme est
    # inchangee, seul le denominateur bouge.
    assert p8["nb_transactions_moyen"] == pytest.approx(40 / 8)
    assert p10["nb_transactions_moyen"] == pytest.approx(40 / 10)


def test_15b_une_occurrence_vaut_une_semaine_a_toute_profondeur():
    """Le fait qui autorise a nommer la fenetre en occurrences.

    Verifie jusqu'a 52 : c'est la profondeur cible de fin de projet.
    """
    for n in (8, 10, 26, 52):
        f = fenetre_occurrences("2026-05-04", n)
        jours = pd.date_range(f.debut, f.fin, freq="D")
        assert (jours.dayofweek == 0).sum() == n, f"profondeur {n}"


def test_15c_le_defaut_est_unique_et_vaut_cinquante_deux():
    """La profondeur du profil moyen, ecrite a un seul endroit du projet.

    Passee de 8 a 52 en P10, une fois l'historique agrege sur 364/364 dates.
    L'alias en semaines la SUIT et n'est pas une seconde valeur reglable.
    """
    assert NB_OCCURRENCES_DEFAUT == 52
    assert FENETRE_SEMAINES_DEFAUT == NB_OCCURRENCES_DEFAUT


def test_15d_le_profil_est_independant_des_courbes_du_dashboard():
    """La profondeur du PROFIL ne pilote AUCUNE courbe.

    Les deux `8` du projet etaient numeriquement egaux et sans lien : l'un
    resume l'historique long, l'autre borne les observations affichees. Les
    separer est precisement l'objet de P10, et rien ne doit les recoupler —
    d'ou ce test, qui echouerait si quelqu'un derivait l'un de l'autre.
    """
    from src.api.service_activite import CYCLES_MOYENNE_MOBILE, SEMAINES_HISTORIQUE

    assert SEMAINES_HISTORIQUE == 8, "la courbe des 8 observations doit rester a 8"
    assert CYCLES_MOYENNE_MOBILE == 4, "la moyenne mobile doit rester a 4 cycles"
    assert NB_OCCURRENCES_DEFAUT != SEMAINES_HISTORIQUE
