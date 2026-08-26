"""Tests de la preparation d'historique d'inference (etape P5-B).

Ce que ces tests demontrent, dans l'ordre du critere de fin :

    table agregee creuse -> construire_historique -> grille complete
                         -> structure identique au panel d'entrainement

Deux familles, volontairement separees :

* **fixtures synthetiques** pour les proprietes structurelles (completion,
  refus, bornes, determinisme). Elles sont minuscules et lisibles, ce qui rend
  chaque echec diagnosticable ;
* **extrait du panel REEL** pour la compatibilite. Une fixture ne peut pas
  prouver qu'on reproduit l'entrainement : seul le panel livre le peut.

Aucun test n'ecrit dans `data/` — le panel est ouvert en LECTURE seule.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.inference.contrat_donnees import (
    COLONNE_CIBLE,
    COLONNE_INSTANT,
    COLONNE_PRODUIT,
    CRENEAUX_PAR_JOUR,
    controler_table_agregee,
)
from src.inference.exceptions import DonneesInvalides
from src.inference.historique import (
    COLONNE_CIBLE_PANEL,
    COLONNES_SORTIE,
    construire_historique,
    profondeur_a_charger,
    verifier_grille_conforme,
)

PANEL = Path("data/processed/panel_15min.parquet")


# --------------------------------------------------------------------------- #
# Fabriques
# --------------------------------------------------------------------------- #
def table(produit: str, instants, valeurs) -> pd.DataFrame:
    """Table agregee au format du contrat P5-A."""
    return pd.DataFrame(
        {
            COLONNE_PRODUIT: [produit] * len(instants),
            COLONNE_INSTANT: pd.to_datetime(list(instants)),
            COLONNE_CIBLE: list(valeurs),
        }
    )


def table_dense(produit: str, debut: str, jours: int, maille: str = "15min", valeur: int = 1):
    """Table agregee DENSE couvrant `jours` journees entieres.

    Sert de socle aux tests qui ont besoin d'une profondeur suffisante pour ne
    pas declencher les avertissements de profondeur.
    """
    pas = "15min" if maille == "15min" else "h"
    instants = pd.date_range(debut, periods=jours * CRENEAUX_PAR_JOUR[maille], freq=pas)
    return table(produit, instants, [valeur] * len(instants))


# --------------------------------------------------------------------------- #
# 1-3. Grille complete, creneau absent -> 0
# --------------------------------------------------------------------------- #
def test_exemple_du_contrat_le_creneau_absent_devient_zero():
    """L'exemple pose par la specification, verifie valeur par valeur.

    08:00 -> 5, 08:15 -> 3, 08:45 -> 7 ; 08:30 est ABSENT en entree et doit
    ressortir a 0 — ni NaN, ni absent.
    """
    entree = table(
        "produit_a",
        ["2025-03-10 08:00", "2025-03-10 08:15", "2025-03-10 08:45"],
        [5, 3, 7],
    )
    grille, _ = construire_historique(entree, "15min")
    valeurs = grille.set_index(COLONNE_INSTANT)[COLONNE_CIBLE_PANEL]

    assert valeurs[pd.Timestamp("2025-03-10 08:00")] == 5
    assert valeurs[pd.Timestamp("2025-03-10 08:15")] == 3
    assert valeurs[pd.Timestamp("2025-03-10 08:30")] == 0
    assert valeurs[pd.Timestamp("2025-03-10 08:45")] == 7
    # Le zero fabrique est un ZERO, pas un manquant : la nuance est le contrat.
    assert not valeurs.isna().any()


def test_grille_15min_complete_96_creneaux_par_jour():
    """Sur une periode entiere, exactement 96 creneaux par jour et par produit."""
    entree = table(
        "produit_a",
        ["2025-03-10 00:00", "2025-03-11 12:00", "2025-03-12 23:45"],
        [1, 2, 3],
    )
    grille, _ = construire_historique(entree, "15min")

    par_jour = grille.groupby("date").size()
    assert par_jour.tolist() == [96, 96, 96]
    # La convention de slot est celle de l'entrainement : 1-96, sans trou.
    assert sorted(grille["slot"].unique()) == list(range(1, 97))


def test_grille_horaire_complete_24_creneaux_par_jour():
    """Meme propriete a la maille horaire : 24 creneaux, convention 0-23."""
    entree = table(
        "produit_a", ["2025-03-10 00:00", "2025-03-11 09:00", "2025-03-12 23:00"], [1, 2, 3]
    )
    grille, _ = construire_historique(entree, "heure")

    assert grille.groupby("date").size().tolist() == [24, 24, 24]
    assert sorted(grille["heure"].unique()) == list(range(24))
    # `slot_start` reste l'heure ronde : c'est la cle du contrat d'inference.
    assert (grille[COLONNE_INSTANT].dt.minute == 0).all()


def test_creneau_manquant_au_milieu_est_comble_a_zero():
    """Un trou INTERIEUR est une absence de transaction : il vaut 0.

    C'est le cas A du contrat. Il se distingue du cas B (retard) par sa
    POSITION : au milieu, il est encadre par des observations qui prouvent que
    la source a bien couvert la periode.
    """
    dense = table_dense("produit_a", "2025-03-01", jours=30)
    troue = dense.drop(index=dense.index[500:520])  # 20 creneaux au milieu

    grille, rapport = construire_historique(troue, "15min")

    assert len(grille) == len(dense)
    assert grille[COLONNE_CIBLE_PANEL].notna().all()
    assert rapport.produits["produit_a"].creneaux_completes == 20


# --------------------------------------------------------------------------- #
# 4. Absence confirmee != retard de la source
# --------------------------------------------------------------------------- #
def test_le_retard_de_la_source_n_est_pas_comble_a_zero():
    """Un manque en BORD DROIT n'est jamais complete : il est CONSTATE.

    C'est la distinction centrale de P5-B. Completer ici transformerait un
    retard de collecte en absence d'activite — l'hypothese metier que le
    contrat zero/NaN interdit, et que P5-A laisse a l'encadrant.
    """
    dense = table_dense("produit_a", "2025-03-01", jours=30)
    en_retard = dense.iloc[:-3]  # les 3 derniers creneaux n'ont pas ete collectes
    instant_prevu = dense[COLONNE_INSTANT].iloc[-1] + pd.Timedelta(minutes=15)

    grille, rapport = construire_historique(en_retard, "15min", instant_prevu=instant_prevu)
    etat = rapport.produits["produit_a"]

    # La grille s'ARRETE au dernier creneau reellement observe.
    assert etat.derniere_observation == en_retard[COLONNE_INSTANT].max()
    assert len(grille) == len(en_retard)
    # Et le retard est mesure, nomme, et remonte.
    assert etat.retard_creneaux == 3
    assert not etat.est_a_jour
    assert rapport.produits_en_retard == ["produit_a"]
    assert any("retard" in a for a in rapport.avertissements)


def test_le_bord_droit_ne_fabrique_pas_la_fin_de_journee():
    """Une journee terminale PARTIELLE reste partielle.

    `completer_grille` raisonne en journees entieres ; sans la troncature du
    bord droit, une derniere observation a 10:00 remonterait a 23:45 et le
    controle de fraicheur deviendrait aveugle.
    """
    entree = table("produit_a", ["2025-03-10 09:00", "2025-03-10 10:00"], [1, 2])
    grille, rapport = construire_historique(entree, "15min")

    assert grille[COLONNE_INSTANT].max() == pd.Timestamp("2025-03-10 10:00")
    assert rapport.produits["produit_a"].derniere_observation == pd.Timestamp(
        "2025-03-10 10:00"
    )


def test_le_bord_gauche_complete_la_journee_de_naissance():
    """Le bord GAUCHE, lui, est complete : ce sont de vrais zeros.

    Le produit existait ce jour-la ; il n'a simplement rien enregistre avant sa
    premiere transaction. Asymetrie voulue avec le bord droit.
    """
    entree = table("produit_a", ["2025-03-10 09:00", "2025-03-10 10:00"], [1, 2])
    grille, _ = construire_historique(entree, "15min")

    assert grille[COLONNE_INSTANT].min() == pd.Timestamp("2025-03-10 00:00")
    assert (grille[grille[COLONNE_INSTANT] < "2025-03-10 09:00"][COLONNE_CIBLE_PANEL] == 0).all()


def test_les_valeurs_inconnues_sont_preservees_jamais_ecrasees():
    """Un `pd.NA` d'entree ressort en `pd.NA`, pas en zero.

    La completion CREE des zeros la ou il n'y avait pas de ligne ; elle ne
    touche jamais a une valeur explicitement declaree inconnue.
    """
    entree = table(
        "produit_a",
        ["2025-03-10 08:00", "2025-03-10 08:15", "2025-03-10 08:45"],
        [5, pd.NA, 7],
    )
    entree[COLONNE_CIBLE] = entree[COLONNE_CIBLE].astype("Int32")
    grille, rapport = construire_historique(entree, "15min")
    valeurs = grille.set_index(COLONNE_INSTANT)[COLONNE_CIBLE_PANEL]

    assert pd.isna(valeurs[pd.Timestamp("2025-03-10 08:15")])  # inconnu preserve
    assert valeurs[pd.Timestamp("2025-03-10 08:30")] == 0  # absent -> zero
    assert rapport.produits["produit_a"].creneaux_inconnus == 1


# --------------------------------------------------------------------------- #
# 5-7. Refus : doublon, timestamp invalide, produit absent
# --------------------------------------------------------------------------- #
def test_doublon_sur_la_cle_refuse():
    """Un doublon fausse les decalages sans lever d'erreur : il est refuse ici."""
    entree = table(
        "produit_a", ["2025-03-10 08:00", "2025-03-10 08:00", "2025-03-10 08:15"], [5, 2, 3]
    )
    with pytest.raises(DonneesInvalides, match="doublon"):
        construire_historique(entree, "15min")


def test_timestamp_hors_frequence_refuse():
    """Un creneau a 08:07 n'est pas a la maille 15 min : la table est rejetee."""
    entree = table("produit_a", ["2025-03-10 08:00", "2025-03-10 08:07"], [5, 3])
    with pytest.raises(DonneesInvalides, match="alignes"):
        construire_historique(entree, "15min")


def test_horodatage_avec_fuseau_refuse():
    """L'entrainement est en heure locale NAIVE : un tz-aware est un refus."""
    entree = table("produit_a", ["2025-03-10 08:00", "2025-03-10 08:15"], [5, 3])
    entree[COLONNE_INSTANT] = entree[COLONNE_INSTANT].dt.tz_localize("Africa/Casablanca")
    with pytest.raises(DonneesInvalides, match="timezone-aware"):
        construire_historique(entree, "15min")


def test_colonne_manquante_refusee():
    entree = table("produit_a", ["2025-03-10 08:00"], [5]).drop(columns=COLONNE_CIBLE)
    with pytest.raises(DonneesInvalides, match="colonnes absentes"):
        construire_historique(entree, "15min")


def test_table_vide_refusee():
    """Produit totalement absent de la source : refus explicite, pas grille vide."""
    vide = table("produit_a", [], []).astype({COLONNE_CIBLE: "Int64"})
    with pytest.raises(DonneesInvalides, match="vide"):
        construire_historique(vide, "15min")


def test_produit_absent_du_lot_n_apparait_pas_dans_le_rapport():
    """Ce module ne connait que ce qu'on lui donne.

    Un produit sans aucune ligne n'a pas d'historique a preparer : il est
    simplement absent du rapport. C'est au routage (`ProduitInconnu`) et a P5-E
    de statuer sur son sort — pas a la couche de grille d'inventer une serie.
    """
    entree = table_dense("produit_a", "2025-03-01", jours=30)
    _, rapport = construire_historique(entree, "15min")

    assert set(rapport.produits) == {"produit_a"}
    assert "produit_b" not in rapport.produits


def test_maille_jour_refusee():
    """La maille `jour` releve des regles gelees de Classe 2, pas de ce module."""
    entree = table("produit_a", ["2025-03-10 08:00"], [5])
    with pytest.raises(ValueError, match="maille"):
        construire_historique(entree, "jour")


# --------------------------------------------------------------------------- #
# 8, 12. Plusieurs produits, unicite, pas de melange
# --------------------------------------------------------------------------- #
def test_deux_produits_aux_historiques_differents_gardent_leurs_bornes():
    """Chaque produit a SA grille : aucun alignement sur les extremes globaux.

    C'est le cas C du contrat. Aligner `produit_b` sur le debut de `produit_a`
    lui fabriquerait dix jours d'inactivite fictive, alors qu'il n'existait pas.
    """
    a = table_dense("produit_a", "2025-03-01", jours=30)
    b = table_dense("produit_b", "2025-03-11", jours=20)
    grille, rapport = construire_historique(pd.concat([a, b], ignore_index=True), "15min")

    etat_a, etat_b = rapport.produits["produit_a"], rapport.produits["produit_b"]
    assert etat_a.premiere_observation == pd.Timestamp("2025-03-01 00:00")
    assert etat_b.premiere_observation == pd.Timestamp("2025-03-11 00:00")
    # Aucun zero invente avant la naissance de b.
    lignes_b = grille[grille[COLONNE_PRODUIT] == "produit_b"]
    assert lignes_b[COLONNE_INSTANT].min() == pd.Timestamp("2025-03-11 00:00")
    assert len(lignes_b) == 20 * 96


def test_aucun_melange_entre_produits():
    """Les valeurs d'un produit ne fuient pas dans l'autre.

    Deux produits aux valeurs constantes distinctes : toute contamination par la
    completion ou le tri se verrait immediatement.
    """
    a = table_dense("produit_a", "2025-03-01", jours=30, valeur=7)
    b = table_dense("produit_b", "2025-03-01", jours=30, valeur=99)
    grille, _ = construire_historique(pd.concat([a, b], ignore_index=True), "15min")

    valeurs_a = set(grille.loc[grille[COLONNE_PRODUIT] == "produit_a", COLONNE_CIBLE_PANEL])
    valeurs_b = set(grille.loc[grille[COLONNE_PRODUIT] == "produit_b", COLONNE_CIBLE_PANEL])
    assert valeurs_a == {7}
    assert valeurs_b == {99}


def test_unicite_produit_slot_start():
    """La cle logique reste unique apres construction."""
    a = table_dense("produit_a", "2025-03-01", jours=30)
    b = table_dense("produit_b", "2025-03-05", jours=25)
    grille, _ = construire_historique(pd.concat([a, b], ignore_index=True), "15min")

    assert not grille.duplicated([COLONNE_PRODUIT, COLONNE_INSTANT]).any()


def test_tri_par_produit_puis_horodatage():
    """Precondition de `verifier_tri` et de tous les `groupby().shift()` de P5-C."""
    b = table_dense("produit_b", "2025-03-01", jours=15)
    a = table_dense("produit_a", "2025-03-01", jours=15)
    # Entree volontairement desordonnee : b avant a.
    grille, _ = construire_historique(pd.concat([b, a], ignore_index=True), "15min")

    attendu = grille.sort_values([COLONNE_PRODUIT, COLONNE_INSTANT], kind="mergesort")
    pd.testing.assert_frame_equal(grille, attendu.reset_index(drop=True))
    assert grille.index.tolist() == list(range(len(grille)))


# --------------------------------------------------------------------------- #
# 9. Historique court
# --------------------------------------------------------------------------- #
def test_historique_court_detecte_mais_non_bloquant():
    """Un historique court est MESURE, pas refuse.

    Refuser est une decision de service, qui appartient a P5-E. Ce module
    fournit les trois grandeurs qui permettront de la prendre.
    """
    entree = table_dense("produit_a", "2025-03-01", jours=5)
    grille, rapport = construire_historique(entree, "15min")
    etat = rapport.produits["produit_a"]

    assert len(grille) == 5 * 96  # la grille est bien produite
    assert etat.jours == pytest.approx(5.0)
    assert not etat.profondeur_suffisante("15min", "jours_calculables")
    assert not etat.profondeur_suffisante("15min", "jours_contractuels")
    assert rapport.produits_trop_courts() == ["produit_a"]
    assert any("CALCULABLE" in a for a in rapport.avertissements)


def test_profondeur_entre_les_deux_seuils():
    """20 jours : au-dessus du calculable (14), sous le contractuel (28)."""
    entree = table_dense("produit_a", "2025-03-01", jours=20)
    _, rapport = construire_historique(entree, "15min")
    etat = rapport.produits["produit_a"]

    assert etat.profondeur_suffisante("15min", "jours_calculables")
    assert not etat.profondeur_suffisante("15min", "jours_contractuels")


def test_profondeur_suffisante_ne_declenche_aucun_avertissement():
    entree = table_dense("produit_a", "2025-01-01", jours=30)
    _, rapport = construire_historique(entree, "15min")

    assert rapport.produits_trop_courts() == []
    assert rapport.avertissements == []


# --------------------------------------------------------------------------- #
# 10. Fraicheur
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("derniere", "attendu_retard"),
    [
        ("2025-03-31 07:45", 0),  # nominal
        ("2025-03-31 07:30", 1),  # un creneau de retard
        ("2025-03-31 07:00", 3),  # trois creneaux de retard
    ],
)
def test_fraicheur_15min(derniere, attendu_retard):
    """La derniere observation exigee pour prevoir `t` est `t - un pas`.

    Prevision a 08:00 : 07:45 est nominal, 07:30 est un retard d'un creneau.
    La tolerance technique est de ZERO creneau (P5-A §8).
    """
    instants = pd.date_range("2025-03-01", derniere, freq="15min")
    entree = table("produit_a", instants, [1] * len(instants))
    _, rapport = construire_historique(
        entree, "15min", instant_prevu=pd.Timestamp("2025-03-31 08:00")
    )

    assert rapport.produits["produit_a"].retard_creneaux == attendu_retard
    assert rapport.produits["produit_a"].est_a_jour is (attendu_retard == 0)


def test_fraicheur_horaire():
    """Meme regle a la maille horaire : prevoir 08:00 exige 07:00."""
    instants = pd.date_range("2025-03-01", "2025-03-31 07:00", freq="h")
    entree = table("produit_a", instants, [1] * len(instants))
    _, rapport = construire_historique(
        entree, "heure", instant_prevu=pd.Timestamp("2025-03-31 08:00")
    )
    assert rapport.produits["produit_a"].est_a_jour


def test_fraicheur_donnees_au_dela_de_t_signalee_comme_fuite():
    """Une table qui contient `t` lui-meme est une FUITE, pas un simple ecart.

    `lag_1` designerait alors la cible. Le signe negatif du retard porte cette
    distinction ; l'avertissement la nomme.
    """
    instants = pd.date_range("2025-03-01", "2025-03-31 08:00", freq="15min")
    entree = table("produit_a", instants, [1] * len(instants))
    _, rapport = construire_historique(
        entree, "15min", instant_prevu=pd.Timestamp("2025-03-31 08:00")
    )

    assert rapport.produits["produit_a"].retard_creneaux == -1
    assert rapport.produits_en_avance == ["produit_a"]
    assert any("fuite" in a for a in rapport.avertissements)


def test_fraicheur_non_calculee_sans_instant_prevu():
    """Sans `instant_prevu`, la fraicheur n'est pas INVENTEE : elle vaut None."""
    entree = table_dense("produit_a", "2025-03-01", jours=30)
    _, rapport = construire_historique(entree, "15min")

    assert rapport.produits["produit_a"].retard_creneaux is None
    assert rapport.produits_en_retard == []


def test_profondeur_a_charger_exclut_le_creneau_a_prevoir():
    """La borne haute est `t - un pas` : le creneau `t` n'est jamais charge."""
    t = pd.Timestamp("2026-07-20 08:00")
    debut, fin = profondeur_a_charger(t, "15min")

    assert fin == pd.Timestamp("2026-07-20 07:45")
    assert debut == pd.Timestamp("2026-04-21")  # 90 jours par defaut
    assert profondeur_a_charger(t, "heure")[1] == pd.Timestamp("2026-07-20 07:00")
    # La profondeur est un choix explicite de l'appelant, pas un implicite.
    assert profondeur_a_charger(t, "15min", jours=28)[0] == pd.Timestamp("2026-06-22")


# --------------------------------------------------------------------------- #
# 11. Changement d'heure
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "bascule", ["2025-02-23", "2025-04-06", "2026-02-15", "2026-03-22"]
)
def test_journee_de_changement_d_heure_garde_96_creneaux(bascule):
    """Grille RIGIDE : une bascule horaire ne donne jamais 92 ni 100 creneaux.

    La convention du projet est l'horodatage naif et la grille a 96 creneaux
    (P5-A §10). Ce module ne doit introduire AUCUNE logique de fuseau — ces
    quatre journees sont celles declarees dans `anomalies.periodes_suspectes`.
    """
    veille = (pd.Timestamp(bascule) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    instants = pd.date_range(veille, periods=3 * 96, freq="15min")
    entree = table("produit_a", instants, [1] * len(instants))

    grille, _ = construire_historique(entree, "15min")
    jour = grille[grille["date"] == pd.Timestamp(bascule)]

    assert len(jour) == 96
    assert jour["slot"].min() == 1 and jour["slot"].max() == 96


def test_creneau_02h_de_bascule_absent_devient_zero_et_reste_distinct_d_un_NA():
    """Les creneaux 9-12 (02:00-03:00) suivent la regle generale.

    A l'entrainement ils sont mis a `pd.NA` par le masque d'anomalies, APRES la
    completion. Ce module reproduit la meme sequence : absents en entree, ils
    valent 0 ; declares inconnus en entree, ils restent `pd.NA`. Le choix entre
    les deux est la decision B-7, laissee a l'encadrant (P5-A §14.4).
    """
    instants = pd.date_range("2026-03-22", periods=96, freq="15min")
    valeurs = pd.array([1] * 96, dtype="Int32")
    entree = table("produit_a", instants, valeurs)

    # (a) creneaux 9-12 simplement absents de la table
    absent = entree.drop(index=range(8, 12))
    grille_a, _ = construire_historique(absent, "15min")
    creneaux_a = grille_a[grille_a["slot"].between(9, 12)][COLONNE_CIBLE_PANEL]
    assert (creneaux_a == 0).all()

    # (b) creneaux 9-12 declares inconnus
    inconnu = entree.copy()
    inconnu.loc[8:11, COLONNE_CIBLE] = pd.NA
    grille_b, rapport_b = construire_historique(inconnu, "15min")
    creneaux_b = grille_b[grille_b["slot"].between(9, 12)][COLONNE_CIBLE_PANEL]
    assert creneaux_b.isna().all()
    assert rapport_b.produits["produit_a"].creneaux_inconnus == 4


# --------------------------------------------------------------------------- #
# 14. Determinisme
# --------------------------------------------------------------------------- #
def test_deux_appels_produisent_exactement_la_meme_grille():
    entree = pd.concat(
        [
            table_dense("produit_b", "2025-03-05", jours=20),
            table_dense("produit_a", "2025-03-01", jours=25),
        ],
        ignore_index=True,
    )
    premiere, _ = construire_historique(entree, "15min")
    seconde, _ = construire_historique(entree, "15min")
    pd.testing.assert_frame_equal(premiere, seconde)


def test_l_ordre_des_lignes_d_entree_ne_change_pas_la_sortie():
    """Le determinisme ne doit pas dependre de l'ordre de la source.

    Un `GROUP BY` SQL ne garantit aucun ordre : melanger l'entree doit produire
    la meme grille, au bit pres.
    """
    entree = pd.concat(
        [
            table_dense("produit_a", "2025-03-01", jours=20, valeur=3),
            table_dense("produit_b", "2025-03-01", jours=20, valeur=8),
        ],
        ignore_index=True,
    )
    melangee = entree.sample(frac=1.0, random_state=1234).reset_index(drop=True)

    reference, _ = construire_historique(entree, "15min")
    melange, _ = construire_historique(melangee, "15min")
    pd.testing.assert_frame_equal(reference, melange)


def test_l_entree_n_est_pas_modifiee():
    """Effet de bord : la table de l'appelant doit ressortir intacte."""
    entree = table_dense("produit_a", "2025-03-01", jours=10)
    copie = entree.copy(deep=True)
    construire_historique(entree, "15min")
    pd.testing.assert_frame_equal(entree, copie)


# --------------------------------------------------------------------------- #
# 16. Format de sortie
# --------------------------------------------------------------------------- #
def test_colonnes_index_et_types_de_sortie():
    """Le contrat de sortie, verifie explicitement.

    `nb_transactions` en `Int32` nullable est le point non negociable : c'est le
    seul type qui porte a la fois l'entier et `pd.NA`, donc la seule facon de
    faire survivre la distinction zero / inconnu jusqu'a P5-C.
    """
    entree = table_dense("produit_a", "2025-03-01", jours=10)
    grille, _ = construire_historique(entree, "15min")

    assert list(grille.columns) == COLONNES_SORTIE["15min"]
    assert grille[COLONNE_CIBLE_PANEL].dtype == "Int32"
    assert grille[COLONNE_INSTANT].dtype == "datetime64[ns]"
    assert grille[COLONNE_INSTANT].dt.tz is None
    assert grille["date"].dtype == "datetime64[ns]"
    assert grille["slot"].dtype == "int16"
    # `produit` en `str` et NON en `category` : les niveaux geles viennent de
    # l'artefact du modele, pas des donnees du lot (P5-A §12).
    assert grille[COLONNE_PRODUIT].dtype == object
    assert grille.index.tolist() == list(range(len(grille)))


def test_la_sortie_satisfait_le_validateur_de_P5A_en_mode_strict():
    """La boucle qui ferme P5-B : la grille produite passe le contrat entier.

    En entree, la completude etait tolerable puisque c'est ce que le module
    repare. En sortie, plus aucune tolerance : tous les controles de P5-A
    doivent passer, fraicheur comprise.
    """
    instants = pd.date_range("2025-03-01", "2025-04-30 07:45", freq="15min")
    dense = table("produit_a", instants, [1] * len(instants))
    # Tres creuse, MAIS le dernier creneau est conserve : la fraicheur est une
    # propriete du bord droit, que ce module ne comble jamais.
    creuse = pd.concat([dense.iloc[::3], dense.iloc[[-1]]]).drop_duplicates(
        subset=[COLONNE_PRODUIT, COLONNE_INSTANT]
    )
    grille, _ = construire_historique(creuse, "15min")

    verifier_grille_conforme(grille, "15min", instant_prevu=pd.Timestamp("2025-04-30 08:00"))


# --------------------------------------------------------------------------- #
# 13. Compatibilite avec le panel REEL — le test de reference de P5-B
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(not PANEL.exists(), reason="panel_15min.parquet absent")
def test_reconstruction_a_l_identique_du_panel_reel_15min():
    """LE test de reference : sparse -> P5-B -> grille == panel d'entrainement.

    Protocole (specification P5-B §13) :

    1. extraire un morceau reel de `panel_15min.parquet` ;
    2. le rendre CREUX en retirant les lignes a zero — c'est exactement ce que
       renverrait un `GROUP BY` SQL, qui ne connait pas les creneaux vides ;
    3. le repasser dans `construire_historique` ;
    4. verifier que la grille reconstruite est identique a l'originale,
       VALEUR PAR VALEUR et pas seulement en nombre de lignes.

    **Reserve sur le bord droit, et elle est structurelle.** Le panel se termine
    a 23:45 pour tous les produits, parce que l'entrainement connait ses bornes
    par la configuration. Une table creuse, elle, s'arrete a la derniere
    transaction OBSERVEE : sur cet extrait, `retrait` n'emet plus apres le slot
    92 du 2026-03-31. Ce module refuse de fabriquer les 4 derniers creneaux —
    c'est le comportement voulu (un zero de fin de fenetre serait indiscernable
    d'un retard de collecte), mais il rend le dernier jour non comparable.
    La comparaison porte donc sur l'intersection temporelle, et le bord droit
    est verifie separement.

    Le panel est ouvert en LECTURE seule : aucun test n'ecrit dans `data/`.
    """
    panel = pd.read_parquet(PANEL)
    produits = ["retrait", "versement propre"]
    extrait = panel[
        panel["produit"].astype(str).isin(produits)
        & panel["date"].between("2026-01-01", "2026-03-31")
    ].copy()

    original = pd.DataFrame(
        {
            COLONNE_PRODUIT: extrait["produit"].astype(str),
            COLONNE_INSTANT: extrait["date"]
            + pd.to_timedelta((extrait["slot"] - 1) * 15, unit="m"),
            COLONNE_CIBLE_PANEL: extrait["nb_transactions"],
        }
    ).sort_values([COLONNE_PRODUIT, COLONNE_INSTANT]).reset_index(drop=True)

    # Le panel reel porte des `pd.NA` (masque d'anomalies) : on les conserve
    # dans la table creuse, sans quoi on testerait un cas plus facile que la
    # realite.
    creuse = original[
        original[COLONNE_CIBLE_PANEL].isna() | (original[COLONNE_CIBLE_PANEL] != 0)
    ].rename(columns={COLONNE_CIBLE_PANEL: COLONNE_CIBLE})
    assert len(creuse) < len(original), "l'extrait doit contenir des zeros a retirer"

    grille, rapport = construire_historique(creuse, "15min")

    # Comparaison VALEUR PAR VALEUR sur l'intersection des cles.
    reconstruit = grille[[COLONNE_PRODUIT, COLONNE_INSTANT, COLONNE_CIBLE_PANEL]]
    fusion = original.merge(
        reconstruit, on=[COLONNE_PRODUIT, COLONNE_INSTANT], how="left",
        suffixes=("_panel", "_p5b"),
    )
    commun = fusion[fusion[f"{COLONNE_CIBLE_PANEL}_p5b"].notna() | fusion[
        f"{COLONNE_CIBLE_PANEL}_panel"].isna()]
    assert (
        commun[f"{COLONNE_CIBLE_PANEL}_panel"].fillna(-1)
        == commun[f"{COLONNE_CIBLE_PANEL}_p5b"].fillna(-1)
    ).all(), "une valeur reconstruite differe du panel"

    # Le seul ecart admis est le bord droit, et uniquement lui.
    manquantes = fusion[fusion[f"{COLONNE_CIBLE_PANEL}_p5b"].isna()
                        & fusion[f"{COLONNE_CIBLE_PANEL}_panel"].notna()]
    assert (manquantes[COLONNE_CIBLE_PANEL + "_panel"] == 0).all()
    for produit, lignes in manquantes.groupby(COLONNE_PRODUIT):
        dernier = rapport.produits[produit].derniere_observation
        assert (lignes[COLONNE_INSTANT] > dernier).all(), (
            f"{produit} : des creneaux INTERIEURS manquent, ce n'est pas le bord droit"
        )

    # 96 creneaux par jour et par produit, dernier jour excepte (bord droit).
    par_jour = grille.groupby([COLONNE_PRODUIT, "date"]).size()
    assert (par_jour.drop(index=pd.Timestamp("2026-03-31"), level="date") == 96).all()
    for etat in rapport.produits.values():
        assert etat.creneaux_completes > 0  # des zeros ont bien ete reconstruits


@pytest.mark.skipif(not PANEL.exists(), reason="panel_15min.parquet absent")
def test_reconstruction_a_l_identique_du_panel_reel_horaire():
    """Meme demonstration a la maille horaire, apres re-agregation du panel.

    La re-agregation 15 min -> heure est celle de l'entrainement
    (`src.data.reaggregation.reagreger`, somme avec propagation des NA) : on
    reconstruit donc la meme cible que celle vue par `final_heure.txt`.
    """
    from src.config_loader import load_config
    from src.data.reaggregation import reagreger

    config = load_config("config/config.yaml")
    panel = pd.read_parquet(PANEL)
    horaire = reagreger(panel, "heure", config)

    produits = ["retrait", "versement propre"]
    extrait = horaire[
        horaire["produit"].astype(str).isin(produits)
        & horaire["date"].between("2026-01-01", "2026-03-31")
    ].copy()

    original = pd.DataFrame(
        {
            COLONNE_PRODUIT: extrait["produit"].astype(str),
            COLONNE_INSTANT: extrait["date"] + pd.to_timedelta(extrait["heure"], unit="h"),
            COLONNE_CIBLE_PANEL: extrait["nb_transactions"],
        }
    ).sort_values([COLONNE_PRODUIT, COLONNE_INSTANT]).reset_index(drop=True)

    creuse = original[
        original[COLONNE_CIBLE_PANEL].isna() | (original[COLONNE_CIBLE_PANEL] != 0)
    ].rename(columns={COLONNE_CIBLE_PANEL: COLONNE_CIBLE})

    grille, rapport = construire_historique(creuse, "heure")

    fusion = original.merge(
        grille[[COLONNE_PRODUIT, COLONNE_INSTANT, COLONNE_CIBLE_PANEL]],
        on=[COLONNE_PRODUIT, COLONNE_INSTANT], how="left", suffixes=("_panel", "_p5b"),
    )
    presentes = fusion[fusion[f"{COLONNE_CIBLE_PANEL}_p5b"].notna()]
    assert (
        presentes[f"{COLONNE_CIBLE_PANEL}_panel"] == presentes[f"{COLONNE_CIBLE_PANEL}_p5b"]
    ).all()

    # Meme reserve de bord droit qu'a la maille 15 min.
    manquantes = fusion[fusion[f"{COLONNE_CIBLE_PANEL}_p5b"].isna()]
    for produit, lignes in manquantes.groupby(COLONNE_PRODUIT):
        assert (
            lignes[COLONNE_INSTANT] > rapport.produits[produit].derniere_observation
        ).all()

    par_jour = grille.groupby([COLONNE_PRODUIT, "date"]).size()
    assert (par_jour.drop(index=pd.Timestamp("2026-03-31"), level="date") == 24).all()


@pytest.mark.skipif(not PANEL.exists(), reason="panel_15min.parquet absent")
def test_les_bascules_horaires_reelles_reconstruisent_96_creneaux():
    """Les quatre journees de changement d'heure du panel livre, en reel.

    Ce test verifie la RIGIDITE de la grille : 96 creneaux, quoi qu'il arrive.
    Les horodatages sont naifs et aucune logique de fuseau n'est introduite,
    donc une bascule ne peut produire ni 92 ni 100 creneaux.

    **Constat sur l'artefact livre, a signaler.** P5-A §10 documente que les
    creneaux 9-12 (02:00-03:00) de ces journees sont mis a `pd.NA` par le masque
    d'anomalies. Ce n'est PAS ce que porte `panel_15min.parquet` tel qu'il est
    sur disque : il contient **zero** valeur inconnue au total, et ces creneaux
    y valent 0. Le fichier a ete ecrit le 2025-08-04, avant que les periodes
    suspectes ne soient declarees en configuration ; il n'a pas ete regenere
    depuis. Le test constate l'artefact REEL et non la specification — le
    regenerer sort du perimetre de P5-B (§14 : ne pas reecrire le panel).
    """
    panel = pd.read_parquet(PANEL)
    bascules = ["2025-02-23", "2025-04-06", "2026-02-15", "2026-03-22"]

    for bascule in bascules:
        jour = pd.Timestamp(bascule)
        extrait = panel[
            (panel["produit"].astype(str) == "retrait")
            & panel["date"].between(jour - pd.Timedelta(days=1), jour + pd.Timedelta(days=1))
        ].copy()

        original = pd.DataFrame(
            {
                COLONNE_PRODUIT: extrait["produit"].astype(str),
                COLONNE_INSTANT: extrait["date"]
                + pd.to_timedelta((extrait["slot"] - 1) * 15, unit="m"),
                COLONNE_CIBLE: extrait["nb_transactions"],
            }
        )
        creuse = original[original[COLONNE_CIBLE].isna() | (original[COLONNE_CIBLE] != 0)]

        grille, rapport = construire_historique(creuse, "15min")
        du_jour = grille[grille["date"] == jour]

        assert len(du_jour) == 96, f"{bascule} : {len(du_jour)} creneaux"
        assert du_jour["slot"].min() == 1 and du_jour["slot"].max() == 96
        # Ce que porte l'artefact : des zeros, pas des inconnus (cf. docstring).
        creneaux_bascule = du_jour[du_jour["slot"].between(9, 12)][COLONNE_CIBLE_PANEL]
        assert len(creneaux_bascule) == 4
        assert (creneaux_bascule == 0).all()
        assert rapport.produits["retrait"].creneaux_inconnus == 0


@pytest.mark.skipif(not PANEL.exists(), reason="panel_15min.parquet absent")
def test_produits_reels_aux_naissances_differentes():
    """Deux produits reels dont l'un nait 15 mois apres l'autre.

    `retrait` demarre au 2025-01-01, `MINTROUTE` au 2026-04-29. La grille doit
    respecter cette realite et ne pas fabriquer 15 mois de zeros pour MINTROUTE.
    """
    panel = pd.read_parquet(PANEL)
    extrait = panel[
        panel["produit"].astype(str).isin(["retrait", "MINTROUTE"])
        & panel["date"].between("2026-04-01", "2026-05-31")
    ].copy()

    original = pd.DataFrame(
        {
            COLONNE_PRODUIT: extrait["produit"].astype(str),
            COLONNE_INSTANT: extrait["date"]
            + pd.to_timedelta((extrait["slot"] - 1) * 15, unit="m"),
            COLONNE_CIBLE: extrait["nb_transactions"],
        }
    )
    # Table creuse REELLE : seuls les creneaux actifs, comme un GROUP BY SQL.
    creuse = original[original[COLONNE_CIBLE].fillna(1) != 0]

    _, rapport = construire_historique(creuse, "15min")

    assert rapport.produits["retrait"].premiere_observation == pd.Timestamp("2026-04-01")
    assert rapport.produits["MINTROUTE"].premiere_observation == pd.Timestamp("2026-04-29")
    assert rapport.produits["MINTROUTE"].jours < rapport.produits["retrait"].jours


# --------------------------------------------------------------------------- #
# Le validateur de P5-A n'est jamais contourne
# --------------------------------------------------------------------------- #
def test_le_validateur_de_P5A_est_bien_appele():
    """Garde-fou d'architecture.

    `construire_historique` doit passer par `controler_table_agregee` et non par
    des controles maison qui divergeraient. On le prouve en remplacant le
    validateur : s'il n'etait pas appele, le refus ne se produirait pas.
    """
    import src.inference.historique as module

    appels: list[str] = []
    vrai = module.controler_table_agregee

    def espion(*args, **kwargs):
        appels.append("appele")
        return vrai(*args, **kwargs)

    module.controler_table_agregee = espion
    try:
        construire_historique(table_dense("produit_a", "2025-03-01", jours=5), "15min")
    finally:
        module.controler_table_agregee = vrai

    assert appels, "controler_table_agregee n'a pas ete appele"


def test_controle_d_entree_desactivable_mais_non_par_defaut():
    """L'echappatoire existe pour les appels internes, et elle est explicite."""
    doublon = table("produit_a", ["2025-03-10 08:00", "2025-03-10 08:00"], [1, 2])
    with pytest.raises(DonneesInvalides):
        construire_historique(doublon, "15min")
    # Desactive, le controle ne s'oppose plus a rien : la table passe au
    # traitement, ou le doublon casse le `reindex` de `completer_grille` avec
    # une erreur pandas illisible. C'est precisement ce que le validateur evite,
    # et pourquoi le defaut est a True.
    with pytest.raises(ValueError, match="non-unique"):
        construire_historique(doublon, "15min", controler_entree=False)
