"""Profils historiques de monitoring (etape P8-6).

Ce que ces tests demontrent
---------------------------
La table `monitoring_profils_produits` alimente la courbe de REFERENCE du
futur dashboard. La question centrale n'est pas « des lignes sont-elles
ecrites ? » mais :

    le profil resume-t-il EXACTEMENT ce que la base a observe,
    sans fabriquer d'observation absente, et sans en perdre une seule ?

Les deux pieges qui structurent ces tests :

1. **le zero fabrique** — completer une grille 96 x 7 par des zeros ecraserait
   toutes les moyennes vers le bas. Un zero OBSERVE compte ; un creneau ABSENT
   n'existe pas (tests Q et R) ;
2. **le NULL de la maille jour** — `groupby` de pandas exclut par defaut les
   groupes a cle NA, et `NULL = NULL` est INCONNU en SQL. Sans precaution, les
   profils journaliers disparaitraient du calcul et se dupliqueraient en base
   (tests C, H, T).

Les tests A-W tournent sur une base double qui rejoue les contraintes de
`06_create_monitoring_profils_produits.sql`. Le test X exige SQL Server REEL
(section 18 du plan) et se declare `skip` s'il est injoignable, jamais `pass`.

Aucun modele n'est reentraine, aucun artefact n'est reecrit, aucune table de
P8-2 / P8-4 n'est touchee.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.profils_produits import (
    CLE_METIER,
    COLONNES_GEO,
    FENETRE_SEMAINES_DEFAUT,
    SEUILS,
    TYPE_JOUR_FERIE,
    TYPE_JOUR_NORMAL,
    EcrivainProfils,
    calculer_profils,
    fenetre_historique,
    perimetre_predictions_ml,
    perimetre_profils,
    type_jour_des_dates,
)
from src.inference.exceptions import DonneesInvalides

from tests.double_profils import BaseProfilsMemoire, ContrainteProfilViolee

# Jeu de dates volontairement SANS ferie, pour que les tests statistiques ne
# soient pas coupes en deux par le calendrier. Les tests J et T injectent leurs
# propres feries.
FERIES_VIDES: set[pd.Timestamp] = set()


# ----------------------------------------------------------------------
# Outillage
# ----------------------------------------------------------------------


def ligne(
    date: str,
    produit_id: int,
    nb: int,
    niveau: str = "15min",
    slot: int | None = 33,
) -> dict:
    return {
        "date_plage": pd.Timestamp(date),
        "plage_horaire_id": slot,
        "niveau_agregation": niveau,
        "produit_id": produit_id,
        "nb_transactions": nb,
    }


def source(*lignes: dict) -> pd.DataFrame:
    return pd.DataFrame(list(lignes))


#: Perimetre reduit et EXPLICITE : les tests ne dependent pas du registre reel,
#: sauf le test D qui verifie justement qu'on le lit bien.
PERIMETRE_TEST = {7: "15min", 8: "heure", 9: "jour"}


@pytest.fixture
def base() -> BaseProfilsMemoire:
    return BaseProfilsMemoire()


@pytest.fixture
def ecrivain(base) -> EcrivainProfils:
    return EcrivainProfils(fabrique_connexion=base.fabrique_connexion())


# ----------------------------------------------------------------------
# A. Profils 15 min
# ----------------------------------------------------------------------


def test_a_profils_15min_une_ligne_par_cle():
    """Quatre lundis au meme creneau -> UN profil, sur 4 observations."""
    table = source(
        *[
            ligne(d, 7, nb, "15min", 33)
            for d, nb in [
                ("2026-02-02", 10),
                ("2026-02-09", 20),
                ("2026-02-16", 30),
                ("2026-02-23", 40),
            ]
        ]
    )
    profils, rapport = calculer_profils(
        table, perimetre=PERIMETRE_TEST, feries=FERIES_VIDES
    )

    assert len(profils) == 1
    seul = profils.iloc[0]
    assert seul["niveau_agregation"] == "15min"
    assert seul["produit_id"] == 7
    assert seul["jour_semaine"] == 0  # lundi
    assert seul["plage_horaire_id"] == 33
    assert seul["nb_jours_analyse"] == 4
    assert rapport.profils_par_niveau == {"15min": 4 * 0 + 1}


def test_a2_jours_de_semaine_distincts_donnent_des_profils_distincts():
    """Le profil est indexe par JOUR DE SEMAINE : lundi et mardi ne se melangent pas."""
    table = source(
        ligne("2026-02-02", 7, 10),  # lundi
        ligne("2026-02-03", 7, 99),  # mardi
    )
    profils, _ = calculer_profils(table, perimetre=PERIMETRE_TEST, feries=FERIES_VIDES)

    assert len(profils) == 2
    par_jour = dict(zip(profils["jour_semaine"], profils["nb_transactions_moyen"]))
    assert par_jour == {0: 10.0, 1: 99.0}


# ----------------------------------------------------------------------
# B. Profils heure
# ----------------------------------------------------------------------


def test_b_profils_heure(base):
    """La maille heure produit ses propres profils, sans passer par 15 min."""
    table = source(
        ligne("2026-02-02", 8, 5, "heure", 9),
        ligne("2026-02-09", 8, 15, "heure", 9),
    )
    profils, rapport = calculer_profils(
        table, perimetre=PERIMETRE_TEST, feries=FERIES_VIDES
    )

    assert list(profils["niveau_agregation"]) == ["heure"]
    assert profils.iloc[0]["plage_horaire_id"] == 9
    assert profils.iloc[0]["nb_transactions_moyen"] == 10.0
    assert rapport.profils_par_niveau == {"heure": 1}


# ----------------------------------------------------------------------
# C. Produits jour
# ----------------------------------------------------------------------


def test_c_produits_jour_ne_disparaissent_pas():
    """Le groupby ne doit pas avaler les cles a `plage_horaire_id` NULL.

    C'est le piege `dropna=True` de pandas : sans substitut entier, tous les
    profils journaliers seraient silencieusement absents du resultat.
    """
    table = source(
        ligne("2026-02-02", 9, 100, "jour", None),
        ligne("2026-02-09", 9, 200, "jour", None),
    )
    profils, _ = calculer_profils(table, perimetre=PERIMETRE_TEST, feries=FERIES_VIDES)

    assert len(profils) == 1, "les profils journaliers ont ete avales par le groupby"
    assert profils.iloc[0]["nb_transactions_moyen"] == 150.0
    assert profils.iloc[0]["nb_jours_analyse"] == 2


def test_c2_produit_jour_jamais_eclate_en_96_creneaux():
    table = source(
        *[ligne(f"2026-02-{j:02d}", 9, 10, "jour", None) for j in (2, 9, 16)]
    )
    profils, _ = calculer_profils(table, perimetre=PERIMETRE_TEST, feries=FERIES_VIDES)

    assert len(profils) == 1
    assert profils["plage_horaire_id"].isna().all()


# ----------------------------------------------------------------------
# D. Hors perimetre
# ----------------------------------------------------------------------


def test_d_hors_perimetre_aucun_profil():
    """Un produit absent du perimetre est ECARTE, pas mis a zero."""
    table = source(
        ligne("2026-02-02", 7, 10),
        ligne("2026-02-02", 42, 999),  # hors perimetre
    )
    profils, rapport = calculer_profils(
        table, perimetre=PERIMETRE_TEST, feries=FERIES_VIDES
    )

    assert set(profils["produit_id"]) == {7}
    assert rapport.produits_hors_perimetre_ecartes == [42]


def test_d2_perimetre_lu_dans_le_registre():
    """Le perimetre de PREVISION reste les 21 produits servis (P9-15).

    Cette assertion portait sur `perimetre_profils()` jusqu'a P9-15, ou les deux
    perimetres ont ete separes : le droit a un profil (46 produits, le profil
    etant une valeur de secours) ne se confond plus avec le droit a une
    prevision (21 produits servis). L'intention du test — « le perimetre ML est
    LU dans le registre, jamais devine » — est conservee, sur la fonction qui
    le porte desormais.
    """
    from collections import Counter

    perimetre = perimetre_predictions_ml()
    assert len(perimetre) == 21, "13 produits 15min + 5 heure + 3 jour"
    assert Counter(perimetre.values()) == {"15min": 13, "heure": 5, "jour": 3}

    # Et le perimetre des PROFILS couvre bien tout le referentiel.
    assert len(perimetre_profils()) == 46


def test_d3_ligne_de_maille_incoherente_ecartee():
    """Une ligne 'jour' d'un produit servi a 15 min est du STOCKAGE, pas un profil."""
    table = source(
        ligne("2026-02-02", 7, 10, "15min", 33),
        ligne("2026-02-02", 7, 500, "jour", None),
    )
    profils, rapport = calculer_profils(
        table, perimetre=PERIMETRE_TEST, feries=FERIES_VIDES
    )

    assert list(profils["niveau_agregation"]) == ["15min"]
    assert rapport.lignes_maille_incoherente == 1


# ----------------------------------------------------------------------
# E / F / G / H. Identifiants et conventions de maille
# ----------------------------------------------------------------------


def test_e_produit_id_conserve():
    """Le produit_id du referentiel traverse le calcul sans etre renumerote."""
    table = source(ligne("2026-02-02", 7, 10), ligne("2026-02-02", 8, 10, "heure", 9))
    profils, _ = calculer_profils(table, perimetre=PERIMETRE_TEST, feries=FERIES_VIDES)

    assert sorted(profils["produit_id"]) == [7, 8]


def test_f_plage_1_a_96_pour_15min():
    table = source(
        ligne("2026-02-02", 7, 1, "15min", 1),
        ligne("2026-02-02", 7, 1, "15min", 96),
    )
    profils, _ = calculer_profils(table, perimetre=PERIMETRE_TEST, feries=FERIES_VIDES)

    assert sorted(profils["plage_horaire_id"]) == [1, 96]


def test_f2_slot_hors_bornes_refuse_a_la_maille_15min():
    table = source(ligne("2026-02-02", 7, 1, "15min", 97))
    with pytest.raises(DonneesInvalides, match="hors 1..96"):
        calculer_profils(table, perimetre=PERIMETRE_TEST, feries=FERIES_VIDES)


def test_g_plage_1_a_24_pour_heure():
    table = source(
        ligne("2026-02-02", 8, 1, "heure", 1),
        ligne("2026-02-02", 8, 1, "heure", 24),
    )
    profils, _ = calculer_profils(table, perimetre=PERIMETRE_TEST, feries=FERIES_VIDES)

    assert sorted(profils["plage_horaire_id"]) == [1, 24]


def test_g2_slot_25_refuse_a_la_maille_heure():
    """Un slot 1..96 servi a la maille heure est structurellement impossible."""
    table = source(ligne("2026-02-02", 8, 1, "heure", 25))
    with pytest.raises(DonneesInvalides, match="hors 1..24"):
        calculer_profils(table, perimetre=PERIMETRE_TEST, feries=FERIES_VIDES)


def test_h_plage_null_pour_la_maille_jour():
    table = source(ligne("2026-02-02", 9, 10, "jour", None))
    profils, _ = calculer_profils(table, perimetre=PERIMETRE_TEST, feries=FERIES_VIDES)

    assert profils.iloc[0]["plage_horaire_id"] is pd.NA or pd.isna(
        profils.iloc[0]["plage_horaire_id"]
    )


def test_h2_maille_jour_avec_creneau_refusee():
    table = source(ligne("2026-02-02", 9, 10, "jour", 5))
    with pytest.raises(DonneesInvalides, match="jour"):
        calculer_profils(table, perimetre=PERIMETRE_TEST, feries=FERIES_VIDES)


# ----------------------------------------------------------------------
# I. jour_semaine
# ----------------------------------------------------------------------


def test_i_jour_semaine_convention_projet():
    """0 = lundi ... 6 = dimanche, convention `dt.dayofweek` du projet."""
    # 2026-02-02 est un lundi, 2026-02-08 un dimanche.
    table = source(ligne("2026-02-02", 7, 1), ligne("2026-02-08", 7, 1))
    profils, _ = calculer_profils(table, perimetre=PERIMETRE_TEST, feries=FERIES_VIDES)

    assert sorted(profils["jour_semaine"]) == [0, 6]
    assert pd.Timestamp("2026-02-02").dayofweek == 0
    assert pd.Timestamp("2026-02-08").dayofweek == 6


# ----------------------------------------------------------------------
# J. type_jour
# ----------------------------------------------------------------------


def test_j_type_jour_derive_du_calendrier_projet():
    """`type_jour` reprend la definition de `est_ferie`, pas une autre.

    On le verifie contre le referentiel REEL : 2025-03-31 est l'Aid al-Fitr,
    declare `ferie_chome` dans `data/calendar/feries_religieux.csv`.
    """
    from src.data.profils_produits import charger_feries_projet

    feries = charger_feries_projet()
    dates = pd.Series(pd.to_datetime(["2025-03-31", "2025-04-02", "2025-01-01"]))
    assert list(type_jour_des_dates(dates, feries)) == [
        TYPE_JOUR_FERIE,
        TYPE_JOUR_NORMAL,
        TYPE_JOUR_FERIE,
    ]


def test_j2_meme_definition_que_est_ferie_des_features():
    """Aucune SECONDE definition du ferie : les deux ensembles coincident."""
    from src.calendar.calendrier_maroc import charger_referentiel_calendaire
    from src.config_loader import load_config
    from src.data.profils_produits import charger_feries_projet
    from src.features.calendar_features import _table_generiques

    config = load_config()
    referentiel = charger_referentiel_calendaire(config)
    dates = pd.date_range("2025-01-01", "2026-06-30", freq="D")

    attendu = _table_generiques(referentiel, dates)
    feries_features = set(attendu.loc[attendu["est_ferie"] == 1, "date"])
    feries_profils = {d for d in charger_feries_projet() if d in set(dates)}

    assert feries_profils == feries_features


def test_j3_ferie_et_normal_ne_se_melangent_pas():
    """Deux lundis, l'un ferie, produisent deux profils distincts."""
    feries = {pd.Timestamp("2026-02-09")}
    table = source(ligne("2026-02-02", 7, 10), ligne("2026-02-09", 7, 1000))
    profils, _ = calculer_profils(table, perimetre=PERIMETRE_TEST, feries=feries)

    assert len(profils) == 2
    par_type = dict(zip(profils["type_jour"], profils["nb_transactions_moyen"]))
    assert par_type == {TYPE_JOUR_NORMAL: 10.0, TYPE_JOUR_FERIE: 1000.0}


# ----------------------------------------------------------------------
# K-P. Statistiques
# ----------------------------------------------------------------------


@pytest.fixture
def profil_statistique():
    """Serie connue : 10, 20, 30, 40 -> moyenne 25, mediane 25, ecart-type 12.909..."""
    table = source(
        *[
            ligne(d, 7, nb)
            for d, nb in [
                ("2026-02-02", 10),
                ("2026-02-09", 20),
                ("2026-02-16", 30),
                ("2026-02-23", 40),
            ]
        ]
    )
    profils, _ = calculer_profils(table, perimetre=PERIMETRE_TEST, feries=FERIES_VIDES)
    return profils.iloc[0]


def test_k_moyenne(profil_statistique):
    assert profil_statistique["nb_transactions_moyen"] == pytest.approx(25.0)


def test_l_mediane(profil_statistique):
    assert profil_statistique["nb_transactions_median"] == pytest.approx(25.0)


def test_m_ecart_type_echantillon(profil_statistique):
    """ddof = 1, convention pandas : sqrt(500/3), pas sqrt(500/4)."""
    attendu = float(np.std([10, 20, 30, 40], ddof=1))
    assert profil_statistique["ecart_type"] == pytest.approx(attendu)
    assert attendu == pytest.approx(12.909944487358056)


def test_m2_ecart_type_indefini_a_une_observation():
    """Une seule observation : l'ecart-type est INDEFINI, pas nul."""
    table = source(ligne("2026-02-02", 7, 10))
    profils, _ = calculer_profils(table, perimetre=PERIMETRE_TEST, feries=FERIES_VIDES)

    assert profils.iloc[0]["nb_jours_analyse"] == 1
    assert pd.isna(profils.iloc[0]["ecart_type"]), "0 laisserait croire a une regularite"


def test_n_minimum(profil_statistique):
    assert profil_statistique["nb_transactions_min"] == 10


def test_o_maximum(profil_statistique):
    assert profil_statistique["nb_transactions_max"] == 40


def test_p_nb_jours_analyse(profil_statistique):
    assert profil_statistique["nb_jours_analyse"] == 4


def test_p2_nb_jours_analyse_compte_les_jours_de_la_fenetre():
    """La fenetre historique restreint reellement le nombre d'observations."""
    table = source(
        *[
            ligne(d, 7, 1)
            for d in ("2026-01-05", "2026-01-12", "2026-02-02", "2026-02-09")
        ]
    )
    fenetre = fenetre_historique("2026-02-09", semaines=2)  # 2026-01-27 -> 2026-02-09
    profils, rapport = calculer_profils(
        table, fenetre=fenetre, perimetre=PERIMETRE_TEST, feries=FERIES_VIDES
    )

    assert profils.iloc[0]["nb_jours_analyse"] == 2
    assert rapport.fenetre.debut == pd.Timestamp("2026-01-27")


def test_p3_fenetre_par_defaut_couvre_n_semaines_bornes_incluses():
    """N semaines, bornes INCLUSES = N*7 jours, pas N*7+1.

    La propriete testee est le calcul des BORNES, pas la valeur du defaut :
    ecrire `56` en dur reliait ce test a une profondeur qui a change en P10
    (8 -> 52) sans que rien de la regle des bornes ne bouge.
    """
    fenetre = fenetre_historique("2026-03-31")
    assert fenetre.semaines == FENETRE_SEMAINES_DEFAUT
    assert (fenetre.fin - fenetre.debut).days + 1 == FENETRE_SEMAINES_DEFAUT * 7
    # Le cas historique, verifie explicitement pour ne rien perdre.
    assert (fenetre_historique("2026-03-31", 8).fin
            - fenetre_historique("2026-03-31", 8).debut).days + 1 == 56


# ----------------------------------------------------------------------
# Q / R. Le zero et l'absence
# ----------------------------------------------------------------------


def test_q_zero_reel_conserve():
    """Un zero PRESENT en base est une observation, et compte dans la moyenne."""
    table = source(
        ligne("2026-02-02", 7, 0),
        ligne("2026-02-09", 7, 10),
    )
    profils, _ = calculer_profils(table, perimetre=PERIMETRE_TEST, feries=FERIES_VIDES)

    seul = profils.iloc[0]
    assert seul["nb_jours_analyse"] == 2
    assert seul["nb_transactions_min"] == 0
    assert seul["nb_transactions_moyen"] == pytest.approx(5.0)


def test_r_aucun_zero_fabrique_pour_un_creneau_absent():
    """Un creneau jamais observe n'apparait PAS, et n'ecrase aucune moyenne.

    Le piege que ce test ferme : completer la grille 96 x 7 par des zeros
    diviserait la moyenne du seul creneau observe par 96.
    """
    table = source(ligne("2026-02-02", 7, 40, "15min", 33))
    profils, _ = calculer_profils(table, perimetre=PERIMETRE_TEST, feries=FERIES_VIDES)

    assert len(profils) == 1, "une grille complete a ete fabriquee"
    assert list(profils["plage_horaire_id"]) == [33]
    assert profils.iloc[0]["nb_transactions_moyen"] == 40.0


def test_r2_mesure_manquante_ecartee_et_non_convertie_en_zero():
    table = pd.DataFrame(
        [
            ligne("2026-02-02", 7, 10),
            {**ligne("2026-02-09", 7, 0), "nb_transactions": None},
        ]
    )
    profils, rapport = calculer_profils(
        table, perimetre=PERIMETRE_TEST, feries=FERIES_VIDES
    )

    assert profils.iloc[0]["nb_jours_analyse"] == 1
    assert profils.iloc[0]["nb_transactions_moyen"] == 10.0
    assert any("NA n'est pas un zero" in a for a in rapport.avertissements)


def test_r3_mesure_negative_refusee():
    table = source(ligne("2026-02-02", 7, -1))
    with pytest.raises(DonneesInvalides, match="negatif"):
        calculer_profils(table, perimetre=PERIMETRE_TEST, feries=FERIES_VIDES)


# ----------------------------------------------------------------------
# S / T. Unicite et idempotence
# ----------------------------------------------------------------------


def test_s_aucun_doublon_de_cle_metier():
    table = source(
        *[ligne(f"2026-02-{j:02d}", 7, 1) for j in (2, 9, 16, 23)],
        *[ligne(f"2026-02-{j:02d}", 7, 1, "15min", 34) for j in (2, 9)],
    )
    profils, _ = calculer_profils(table, perimetre=PERIMETRE_TEST, feries=FERIES_VIDES)

    assert not profils.duplicated(subset=list(CLE_METIER)).any()


def test_t_rejeu_idempotent(ecrivain, base):
    """Deux ecritures du meme calcul : aucun doublon, aucune mise a jour."""
    table = source(
        ligne("2026-02-02", 7, 10),
        ligne("2026-02-09", 7, 20),
        ligne("2026-02-02", 9, 100, "jour", None),  # cle a creneau NULL
    )
    profils, _ = calculer_profils(table, perimetre=PERIMETRE_TEST, feries=FERIES_VIDES)

    premier = ecrivain.ecrire(profils)
    second = ecrivain.ecrire(profils)

    assert premier["inserees"] == len(profils)
    assert second == {"inserees": 0, "mises_a_jour": 0, "inchangees": len(profils)}
    assert len(base.lignes) == len(profils)


def test_t2_profil_journalier_non_duplique_au_rejeu(ecrivain, base):
    """`NULL = NULL` est INCONNU en SQL : sans la clause explicite, le profil
    journalier serait reinsere a chaque rejeu."""
    table = source(ligne("2026-02-02", 9, 100, "jour", None))
    profils, _ = calculer_profils(table, perimetre=PERIMETRE_TEST, feries=FERIES_VIDES)

    ecrivain.ecrire(profils)
    ecrivain.ecrire(profils)

    assert len(base.lignes) == 1


def test_t3_valeur_changee_declenche_une_mise_a_jour(ecrivain, base):
    table = source(ligne("2026-02-02", 7, 10), ligne("2026-02-09", 7, 20))
    profils, _ = calculer_profils(table, perimetre=PERIMETRE_TEST, feries=FERIES_VIDES)
    ecrivain.ecrire(profils)

    modifie = profils.copy()
    modifie.loc[0, "nb_transactions_moyen"] = 17.0
    compteurs = ecrivain.ecrire(modifie)

    assert compteurs["mises_a_jour"] == 1
    assert len(base.lignes) == 1


# ----------------------------------------------------------------------
# U / V. Horodatages
# ----------------------------------------------------------------------


def test_u_date_creation_posee_a_l_insert_et_jamais_reecrite(ecrivain, base):
    table = source(ligne("2026-02-02", 7, 10), ligne("2026-02-09", 7, 20))
    profils, _ = calculer_profils(table, perimetre=PERIMETRE_TEST, feries=FERIES_VIDES)
    ecrivain.ecrire(profils)

    creation_initiale = base.lignes[0]["date_creation"]
    assert creation_initiale is not None

    modifie = profils.copy()
    modifie.loc[0, "nb_transactions_moyen"] = 17.0
    ecrivain.ecrire(modifie)

    assert base.lignes[0]["date_creation"] == creation_initiale


def test_v_date_derniere_maj_suit_les_vrais_changements(ecrivain, base):
    table = source(ligne("2026-02-02", 7, 10), ligne("2026-02-09", 7, 20))
    profils, _ = calculer_profils(table, perimetre=PERIMETRE_TEST, feries=FERIES_VIDES)
    ecrivain.ecrire(profils)
    maj_initiale = base.lignes[0]["date_derniere_maj"]

    # Rejeu a l'identique : la metadonnee ne bouge PAS.
    ecrivain.ecrire(profils)
    assert base.lignes[0]["date_derniere_maj"] == maj_initiale

    # Vrai changement : elle bouge.
    modifie = profils.copy()
    modifie.loc[0, "nb_transactions_moyen"] = 17.0
    ecrivain.ecrire(modifie)
    assert base.lignes[0]["date_derniere_maj"] != maj_initiale


# ----------------------------------------------------------------------
# W. Seuils et colonnes hors perimetre
# ----------------------------------------------------------------------


def test_w_seuils_laisses_null():
    """Les colonnes existent, aucune formule d'alerte n'est inventee."""
    table = source(ligne("2026-02-02", 7, 10), ligne("2026-02-09", 7, 20))
    profils, _ = calculer_profils(table, perimetre=PERIMETRE_TEST, feries=FERIES_VIDES)

    for colonne in SEUILS:
        assert colonne in profils.columns
        assert profils[colonne].isna().all()


def test_w2_colonnes_geographiques_null_et_hors_groupby():
    """Le projet ne travaille pas avec pay/region/ville/secteur."""
    table = source(ligne("2026-02-02", 7, 10))
    profils, _ = calculer_profils(table, perimetre=PERIMETRE_TEST, feries=FERIES_VIDES)

    for colonne in COLONNES_GEO:
        assert colonne in profils.columns
        assert profils[colonne].isna().all()
    assert not set(COLONNES_GEO) & set(CLE_METIER)


def test_w3_contrainte_sql_refuse_un_ecart_type_nul_a_une_observation(base):
    """La base rejette ce que le calcul ne produit jamais : ceinture et bretelles."""
    with pytest.raises(ContrainteProfilViolee):
        base.cursor().execute(
            EcrivainProfils.MERGE,
            ("15min", 7, 0, 33, TYPE_JOUR_NORMAL, 10.0, 10.0, 0.0, 10, 10, 1),
        )


def test_w4_contrainte_sql_refuse_un_type_jour_inconnu(base):
    with pytest.raises(ContrainteProfilViolee):
        base.cursor().execute(
            EcrivainProfils.MERGE,
            ("15min", 7, 0, 33, "WEEKEND", 10.0, 10.0, None, 10, 10, 1),
        )


def test_w5_contrainte_sql_refuse_un_creneau_a_la_maille_jour(base):
    with pytest.raises(ContrainteProfilViolee):
        base.cursor().execute(
            EcrivainProfils.MERGE,
            ("jour", 9, 0, 5, TYPE_JOUR_NORMAL, 10.0, 10.0, None, 10, 10, 1),
        )


# ----------------------------------------------------------------------
# X. Parite Python -> SQL Server REEL
# ----------------------------------------------------------------------


@pytest.fixture(scope="module")
def connexion_reelle():
    """Connexion a SQL Server local. `skip` explicite s'il est injoignable.

    Section 18 du plan : la base memoire ne suffit pas. Un `skip` est honnete,
    un `pass` sur base double ne le serait pas.
    """
    pyodbc = pytest.importorskip("pyodbc")
    from database.connexion import connexion

    try:
        with connexion() as conn:
            conn.cursor().execute("SELECT 1").fetchone()
    except pyodbc.Error as err:  # pragma: no cover - depend de l'environnement
        pytest.skip(f"SQL Server injoignable : {err}")
    return connexion


def test_x_parite_python_sql_server(connexion_reelle):
    """Calcul Python -> ecriture SQL -> relecture SQL -> egalite exacte.

    Les produits de test utilisent des identifiants du referentiel reel, et les
    lignes sont supprimees en fin de test : la table reste dans l'etat ou elle
    etait.
    """
    # Identifiants RESERVES AUX TESTS, volontairement hors du referentiel
    # projet (qui s'arrete a 46). `nettoyer()` ci-dessous efface par
    # produit_id : viser un identifiant reel — 7 est un vrai produit servi a
    # la maille 'jour' — supprimerait de VRAIS profils de la base de
    # developpement a chaque execution de la suite. Le perimetre est fourni
    # explicitement, donc ces identifiants n'ont pas besoin d'exister au
    # referentiel.
    produits_test = (907, 908, 909)
    perimetre_parite = {907: "15min", 908: "heure", 909: "jour"}
    table = source(
        ligne("2026-02-02", 907, 10, "15min", 33),
        ligne("2026-02-09", 907, 20, "15min", 33),
        ligne("2026-02-16", 907, 33, "15min", 33),
        ligne("2026-02-02", 908, 5, "heure", 9),
        ligne("2026-02-09", 908, 7, "heure", 9),
        ligne("2026-02-02", 909, 100, "jour", None),
        ligne("2026-02-09", 909, 300, "jour", None),
    )
    attendu, _ = calculer_profils(
        table, perimetre=perimetre_parite, feries=FERIES_VIDES
    )
    ecrivain = EcrivainProfils(fabrique_connexion=connexion_reelle)

    def nettoyer():
        with connexion_reelle() as conn:
            curseur = conn.cursor()
            marques = ", ".join("?" for _ in produits_test)
            curseur.execute(
                "DELETE FROM dbo.monitoring_profils_produits "
                f"WHERE produit_id IN ({marques})",
                tuple(produits_test),
            )
            conn.commit()

    nettoyer()
    try:
        compteurs = ecrivain.ecrire(attendu)
        assert compteurs["inserees"] == len(attendu)

        # Idempotence sur la VRAIE base, y compris sur la cle a creneau NULL.
        rejeu = ecrivain.ecrire(attendu)
        assert rejeu["inchangees"] == len(attendu)
        assert rejeu["inserees"] == 0

        relu = ecrivain.lire(produit_ids=list(produits_test))
        assert len(relu) == len(attendu)

        gauche = attendu.sort_values(list(CLE_METIER), na_position="first").reset_index(
            drop=True
        )
        droite = relu.sort_values(list(CLE_METIER), na_position="first").reset_index(
            drop=True
        )

        for colonne in ("niveau_agregation", "produit_id", "jour_semaine", "type_jour"):
            assert list(droite[colonne]) == list(gauche[colonne]), colonne

        # Le NULL de la maille jour a survecu a l'aller-retour.
        assert list(droite["plage_horaire_id"].isna()) == list(
            gauche["plage_horaire_id"].isna()
        )

        for colonne in ("nb_transactions_moyen", "nb_transactions_median"):
            assert droite[colonne].astype(float).tolist() == pytest.approx(
                gauche[colonne].astype(float).tolist()
            ), colonne

        for colonne in ("nb_transactions_min", "nb_transactions_max", "nb_jours_analyse"):
            assert [int(v) for v in droite[colonne]] == [
                int(v) for v in gauche[colonne]
            ], colonne

        # `ecart_type` : le NULL doit rester NULL, et la valeur rester exacte.
        assert list(droite["ecart_type"].isna()) == list(gauche["ecart_type"].isna())
        for attendu_v, relu_v in zip(gauche["ecart_type"], droite["ecart_type"]):
            if pd.notna(attendu_v):
                assert float(relu_v) == pytest.approx(float(attendu_v))

        # Les seuils sont restes NULL en base.
        for colonne in SEUILS:
            assert droite[colonne].isna().all()
    finally:
        nettoyer()
