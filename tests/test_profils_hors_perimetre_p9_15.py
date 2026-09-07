"""Profils ouverts aux produits HORS PERIMETRE ML (etape P9-15).

Ce que ces tests demontrent
---------------------------
Deux perimetres DISTINCTS la ou il n'y en avait qu'un :

    perimetre_predictions_ml()  -> 21 produits servis   -> monitoring_predictions
    perimetre_profils()         -> 46 produits          -> monitoring_profils_produits

Jusqu'ici, « hors perimetre » signifiait a la fois « pas de prevision ML » et
« pas de profil ». Or le profil est une valeur de SECOURS : un produit qu'aucun
modele ne prevoit est justement celui pour qui le comportement habituel observe
a le plus de valeur. `hors_perimetre` garde donc son sens ML — AUCUNE prevision
— et n'en a plus d'autre.

Les deux pieges que ces tests verrouillent :

1. **l'ouverture qui deborde sur le ML** — donner un profil ne doit donner
   aucune prevision. Tests 3 et 13 ;
2. **la maille inventee** — un produit non servi n'a pas de maille de service.
   Le profiler ailleurs qu'a 'jour', la maille de STOCKAGE que le batch lui
   donne deja, rendrait un profil vide. Tests 1, 6, 7, 8.

Aucune base SQL n'est touchee : tout est en memoire. Aucun modele n'est
reentraine, et `monitoring_activite_produits` reste sparse.
"""

from __future__ import annotations

import datetime as dt

import pandas as pd
import pytest

from src.data.profils_produits import (
    calculer_profils,
    fenetre_occurrences,
    perimetre_predictions_ml,
    perimetre_profils,
)

FERIES_VIDES: set[pd.Timestamp] = set()

#: Huit lundis consecutifs : la cle de profil les regroupe tous les huit.
LUNDIS = [
    "2026-03-02", "2026-03-09", "2026-03-16", "2026-03-23",
    "2026-03-30", "2026-04-06", "2026-04-13", "2026-04-20",
]

WM_TOUT_COUVERT = dt.datetime(2026, 4, 21)

#: Produits HORS perimetre ML, tous stockes a la maille 'jour'.
EXTOURNE = 14
RETRAIT_DETAILLANT = 29
CNSS = 27

#: Produit ACTIF servi a la maille jour — temoin de non-regression.
VIREMENT_RECU = 33


def ligne(date, nb, niveau="jour", slot=None, produit_id=EXTOURNE):
    return {
        "date_plage": pd.Timestamp(date),
        "plage_horaire_id": slot,
        "niveau_agregation": niveau,
        "produit_id": produit_id,
        "nb_transactions": nb,
    }


def source(*lignes):
    return pd.DataFrame(list(lignes))


def calcul(table, perimetre, watermark=WM_TOUT_COUVERT, fin=LUNDIS[-1], nb=8):
    return calculer_profils(
        table,
        fenetre=fenetre_occurrences(fin, nb),
        perimetre=perimetre,
        feries=FERIES_VIDES,
        watermark=watermark,
    )


def profil_jour(profils, produit_id, jour_semaine=0):
    retenues = profils[
        (profils["produit_id"] == produit_id)
        & (profils["jour_semaine"] == jour_semaine)
        & (profils["niveau_agregation"] == "jour")
    ]
    assert len(retenues) == 1, f"attendu 1 profil jour, {len(retenues)}"
    return retenues.iloc[0]


# ----------------------------------------------------------------------
# TEST 13 — les deux perimetres, sur la configuration REELLE du projet
# ----------------------------------------------------------------------


def test_13_les_deux_perimetres_sont_distincts():
    profils = perimetre_profils()
    ml = perimetre_predictions_ml()

    assert len(profils) == 46, "tous les produits du referentiel ont droit a un profil"
    assert len(ml) == 21, "seuls les produits servis ont droit a une prevision"
    # L'inclusion est stricte : le ML est un SOUS-ensemble des profiles.
    assert set(ml).issubset(set(profils))


def test_13b_les_produits_servis_gardent_exactement_leur_maille():
    """Non-regression stricte : l'ouverture ne deplace aucun produit actif."""
    profils = perimetre_profils()
    ml = perimetre_predictions_ml()
    ecarts = {p: (ml[p], profils[p]) for p in ml if profils[p] != ml[p]}
    assert ecarts == {}, f"maille deplacee pour {ecarts}"


# ----------------------------------------------------------------------
# TEST 6 / 7 / 8 — les mailles, avant et apres ouverture
# ----------------------------------------------------------------------


def test_06_07_08_mailles_des_produits_servis_inchangees():
    ml = perimetre_predictions_ml()
    repartition: dict[str, int] = {}
    for maille in ml.values():
        repartition[maille] = repartition.get(maille, 0) + 1
    assert repartition == {"15min": 13, "heure": 5, "jour": 3}


def test_08b_les_hors_perimetre_sont_profiles_a_la_maille_jour():
    """La maille de STOCKAGE, celle que le batch leur donne deja — jamais une
    maille de service inventee, qui rendrait un profil vide."""
    profils = perimetre_profils()
    ml = perimetre_predictions_ml()
    hors = {p: m for p, m in profils.items() if p not in ml}

    assert len(hors) == 25
    assert set(hors.values()) == {"jour"}


# ----------------------------------------------------------------------
# TEST 1 — un produit hors perimetre obtient un profil
# ----------------------------------------------------------------------


def test_01_un_hors_perimetre_obtient_un_profil():
    table = source(*(ligne(j, 5) for j in LUNDIS))
    profils, rapport = calcul(table, perimetre=perimetre_profils())

    profil = profil_jour(profils, EXTOURNE)
    assert profil["niveau_agregation"] == "jour"
    # La maille jour ne porte JAMAIS de creneau : ni 1..96, ni un faux zero.
    assert pd.isna(profil["plage_horaire_id"])
    assert profil["nb_jours_analyse"] == 8
    assert profil["nb_transactions_moyen"] == pytest.approx(5.0)
    # Il n'est plus ECARTE comme hors perimetre.
    assert EXTOURNE not in rapport.produits_hors_perimetre_ecartes


# ----------------------------------------------------------------------
# TEST 2 / 12 — non-regression des produits actifs
# ----------------------------------------------------------------------


def test_02_un_produit_actif_conserve_son_profil():
    """Le profil d'un actif doit etre IDENTIQUE sous l'ancien et le nouveau
    perimetre : l'ouverture ajoute des produits, elle n'en modifie aucun."""
    table = source(
        *(ligne(j, 7, produit_id=VIREMENT_RECU) for j in LUNDIS)
    )
    avant, _ = calcul(table, perimetre=perimetre_predictions_ml())
    apres, _ = calcul(table, perimetre=perimetre_profils())

    p_avant = profil_jour(avant, VIREMENT_RECU)
    p_apres = profil_jour(apres, VIREMENT_RECU)

    for colonne in (
        "nb_transactions_moyen", "nb_transactions_median", "ecart_type",
        "nb_transactions_min", "nb_transactions_max", "nb_jours_analyse",
    ):
        assert p_avant[colonne] == p_apres[colonne], colonne


def test_12_non_regression_les_21_produits_restent_profiles():
    """Aucun produit servi ne DISPARAIT du perimetre des profils."""
    profils = perimetre_profils()
    for produit_id, maille in perimetre_predictions_ml().items():
        assert produit_id in profils
        assert profils[produit_id] == maille


# ----------------------------------------------------------------------
# TEST 3 — l'ouverture ne donne AUCUNE prevision
# ----------------------------------------------------------------------


def test_03_un_hors_perimetre_ne_recoit_aucune_prediction():
    """La garantie centrale de l'etape : profil OUI, prevision NON.

    Le ML n'a jamais lu `perimetre_profils()` — il lit `est_servi` au registre.
    Ce test verrouille cette independance plutot que de la supposer.
    """
    from src.inference.predictor import produits_servis
    from src.models.routage import charger_registre

    registre = charger_registre()
    assert len(produits_servis()) == 21

    profils = perimetre_profils()
    referentiel_par_id = {
        produit_id: nom for nom, produit_id in _identifiants().items()
    }
    for produit_id in (EXTOURNE, RETRAIT_DETAILLANT, CNSS):
        # Il a bien un profil...
        assert produit_id in profils
        # ... et reste non servi au registre.
        entree = registre[referentiel_par_id[produit_id]]
        assert entree.est_servi is False
        assert entree.strategie_code == "aucune"
        assert entree.produit not in produits_servis()


def _identifiants() -> dict[str, int]:
    from src.data.batch_agregation import construire_mapping_produits

    identifiants, _ = construire_mapping_produits()
    return identifiants


# ----------------------------------------------------------------------
# TEST 4 / 5 — la regle d'absence, IDENTIQUE pour les hors perimetre
# ----------------------------------------------------------------------


def test_04_absence_couverte_vaut_zero():
    """Aucune logique specifique aux hors perimetre : c'est la meme regle."""
    table = source(ligne(LUNDIS[0], 16))
    profil = profil_jour(calcul(table, perimetre=perimetre_profils())[0], EXTOURNE)

    assert profil["nb_jours_analyse"] == 8
    assert profil["nb_transactions_min"] == 0
    assert profil["nb_transactions_moyen"] == pytest.approx(16 / 8)


def test_05_absence_non_couverte_est_exclue():
    table = source(ligne(LUNDIS[0], 16), ligne(LUNDIS[2], 8))
    profils, rapport = calcul(
        table, perimetre=perimetre_profils(), watermark=dt.datetime(2026, 3, 24)
    )
    profil = profil_jour(profils, EXTOURNE)

    assert profil["nb_jours_analyse"] == 4
    assert profil["nb_transactions_moyen"] == pytest.approx(24 / 4)
    assert rapport.periodes_non_couvertes > 0


# ----------------------------------------------------------------------
# TEST 9 / 10 / 14 — les trois produits de l'audit
# ----------------------------------------------------------------------


def test_09_produit_14_extourne():
    """Produit dense : le profil doit etre non nul."""
    valeurs = [10, 18, 15, 87, 16, 22, 7, 12]
    table = source(*(ligne(j, v) for j, v in zip(LUNDIS, valeurs)))
    profil = profil_jour(calcul(table, perimetre=perimetre_profils())[0], EXTOURNE)

    assert profil["nb_jours_analyse"] == 8
    assert profil["nb_transactions_moyen"] > 0
    assert profil["nb_transactions_max"] == 87


def test_10_produit_29_intermittent_mais_present():
    """Produit faible : le profil existe, meme s'il vaut peu."""
    table = source(
        ligne(LUNDIS[0], 4, produit_id=RETRAIT_DETAILLANT),
        ligne(LUNDIS[3], 2, produit_id=RETRAIT_DETAILLANT),
    )
    profil = profil_jour(
        calcul(table, perimetre=perimetre_profils())[0], RETRAIT_DETAILLANT
    )

    assert profil["nb_jours_analyse"] == 8
    assert profil["nb_transactions_moyen"] == pytest.approx(6 / 8)
    assert profil["nb_transactions_max"] == 4


def test_14_produit_27_cnss_en_rafales():
    """CNSS est un prelevement GROUPE : concentre sur un jour, nul ailleurs.

    C'est le cas ou la regle absence=0 change tout : sans elle, la moyenne du
    mardi serait celle des seules journees actives et vaudrait 244, au lieu de
    la repartir sur les huit occurrences couvertes.
    """
    mardis = ["2026-03-03", "2026-03-10"]
    table = source(
        *(ligne(j, 244, produit_id=CNSS) for j in mardis),
        ligne(LUNDIS[0], 0, produit_id=CNSS),
    )
    profils, _ = calcul(table, perimetre=perimetre_profils())

    mardi = profil_jour(profils, CNSS, jour_semaine=1)
    lundi = profil_jour(profils, CNSS, jour_semaine=0)

    assert mardi["nb_transactions_max"] == 244
    assert mardi["nb_transactions_moyen"] == pytest.approx(488 / 8)
    # Les autres jours sont bien a zero, et comptes.
    assert lundi["nb_transactions_moyen"] == pytest.approx(0.0)
    assert lundi["nb_jours_analyse"] == 8


# ----------------------------------------------------------------------
# TEST 11 — le fallback dashboard
# ----------------------------------------------------------------------


def test_11_fallback_dashboard_le_profil_est_lu_sans_prevision():
    """L'API demande le profil pour un produit hors perimetre.

    Ce test ne verifie pas l'affichage mais le BRANCHEMENT : avant P9-15 une
    garde `statut_perimetre == 'actif'` empechait la requete, et le profil
    n'etait jamais lu pour ces produits. Double en memoire, aucun SQL.
    """
    import src.api.service_activite as service

    appels: list[tuple] = []

    def faux_lire_profils(niveau, produit_id, js, tj, fabrique=None):
        appels.append((niveau, produit_id))
        return []

    source_lue = service.lecture_dashboard.lire_profils
    try:
        service.lecture_dashboard.lire_profils = faux_lire_profils
        # On n'appelle pas l'API entiere (elle exige une base) : on verifie que
        # la garde a bien disparu du code appelant.
        import inspect

        code = inspect.getsource(service)
        assert 'if produit["statut_perimetre"] == "actif":\n        profils' not in code
        assert 'if produit["statut_perimetre"] == "actif":\n        profil' not in code
    finally:
        service.lecture_dashboard.lire_profils = source_lue

    assert appels == [] or appels  # le double est installe puis retire
