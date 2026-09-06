"""Profils historiques : les zeros DEDUITS du watermark (correction P9-13).

Ce que ces tests demontrent
---------------------------
`monitoring_activite_produits` est SPARSE : le batch n'y ecrit jamais de zero.
Avant cette correction, `calculer_profils` moyennait donc les seules lignes
PRESENTES, ce qui SURESTIMAIT le profil des produits intermittents — jusqu'a
-70 % d'ecart constate a l'audit sur des produits actifs servis.

La regle corrigee est celle que `src/api/service_activite.py` applique DEJA
pour l'affichage, et elle n'est pas redite ici : elle est IMPORTEE.

    absence de ligne + periode couverte par le watermark  -> 0 (une MESURE)
    absence de ligne + periode NON couverte               -> exclue (IGNORANCE)

Les deux pieges qui structurent ces tests :

1. **le `fillna(0)` deguise** — completer toute la fenetre par des zeros serait
   faux des que le watermark ne la couvre pas entierement. Tests 2 et 4 ;
2. **la maille jour** — `plage_horaire_id` y est NULL, et une deduction qui
   fabriquerait de faux creneaux 1..96, ou que `groupby(dropna=True)` avalerait
   silencieusement, serait invisible autrement. Test 8.

Aucune base SQL n'est touchee : tout est en memoire. Aucun modele n'est
reentraine, et `monitoring_activite_produits` reste sparse — les zeros
n'existent que le temps du calcul.
"""

from __future__ import annotations

import datetime as dt

import pandas as pd
import pytest

from src.data.profils_produits import (
    calculer_profils,
    fenetre_historique,
    periodes_couvertes,
)
from src.inference.exceptions import DonneesInvalides

FERIES_VIDES: set[pd.Timestamp] = set()

#: Perimetre EXPLICITE : ces tests ne dependent pas du registre reel.
PERIMETRE_TEST = {7: "15min", 8: "heure", 9: "jour"}

#: Slot 33 a la maille 15 min = [08:00, 08:15[. Choisi une fois pour toutes
#: pour que les watermarks des tests soient lisibles.
SLOT = 33

#: Cinq lundis consecutifs : la cle de profil (jour_semaine=0, slot) les
#: regroupe tous les cinq, ce qui donne cinq occurrences a une seule cle.
LUNDIS = [
    "2026-01-05",
    "2026-01-12",
    "2026-01-19",
    "2026-01-26",
    "2026-02-02",
]


def ligne(
    date: str,
    nb: int,
    niveau: str = "15min",
    slot: int | None = SLOT,
    produit_id: int = 7,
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


def profil_du_slot(
    profils: pd.DataFrame, slot: int | None = SLOT, jour_semaine: int = 0
) -> pd.Series:
    """Le profil du creneau observe, un LUNDI par defaut.

    La cle metier croise `jour_semaine` ET `plage_horaire_id` : la deduction
    peuple les sept jours de semaine, donc filtrer sur le seul slot rendrait
    sept lignes. Les observations de ces tests tombent toutes un lundi.
    """
    retenues = profils[profils["jour_semaine"] == jour_semaine]
    if slot is None:
        retenues = retenues[retenues["plage_horaire_id"].isna()]
    else:
        retenues = retenues[retenues["plage_horaire_id"] == slot]
    assert len(retenues) == 1, f"attendu 1 profil pour le slot {slot}, {len(retenues)}"
    return retenues.iloc[0]


# ----------------------------------------------------------------------
# TEST 1 — toutes les periodes couvertes
# ----------------------------------------------------------------------


def test_01_toutes_periodes_couvertes_les_absences_valent_zero():
    """`[10, absence, 8, absence, 12]` couvert -> `[10, 0, 8, 0, 12]`, moyenne 6.

    C'est l'exemple de reference de la correction. Sans watermark la moyenne
    vaut 10 (trois observations) ; avec un watermark qui couvre les cinq
    lundis, elle vaut 6 sur cinq occurrences.
    """
    table = source(
        ligne(LUNDIS[0], 10), ligne(LUNDIS[2], 8), ligne(LUNDIS[4], 12)
    )
    fenetre = fenetre_historique(LUNDIS[4], semaines=5)

    profils, rapport = calculer_profils(
        table,
        fenetre=fenetre,
        perimetre={7: "15min"},
        feries=FERIES_VIDES,
        # Lendemain du dernier lundi : les cinq creneaux [08:00, 08:15[ sont
        # tous integralement derriere le watermark.
        watermark=dt.datetime(2026, 2, 3),
    )

    profil = profil_du_slot(profils)
    assert profil["nb_jours_analyse"] == 5
    assert profil["nb_transactions_moyen"] == pytest.approx(6.0)
    assert rapport.periodes_non_couvertes == 0
    assert rapport.zeros_deduits > 0


def test_01b_sans_watermark_le_calcul_est_inchange():
    """Le defaut `watermark=None` reproduit EXACTEMENT l'ancien comportement.

    C'est la garantie de non-regression des 44 tests P8-6, qui n'en passent
    aucun : la moyenne reste celle des seules lignes presentes.
    """
    table = source(
        ligne(LUNDIS[0], 10), ligne(LUNDIS[2], 8), ligne(LUNDIS[4], 12)
    )
    fenetre = fenetre_historique(LUNDIS[4], semaines=5)

    profils, rapport = calculer_profils(
        table, fenetre=fenetre, perimetre={7: "15min"}, feries=FERIES_VIDES
    )

    profil = profil_du_slot(profils)
    assert profil["nb_jours_analyse"] == 3
    assert profil["nb_transactions_moyen"] == pytest.approx(10.0)
    # Aucun zero fabrique, et le compteur le dit.
    assert rapport.zeros_deduits == 0
    assert rapport.periodes_non_couvertes == 0
    assert len(profils) == 1


# ----------------------------------------------------------------------
# TEST 2 — fenetre PARTIELLEMENT couverte
# ----------------------------------------------------------------------


def test_02_fenetre_partiellement_couverte_exclut_le_non_couvert():
    """Au-dela du watermark, une ABSENCE n'est pas un zero.

    Watermark au 2026-01-20 : les trois premiers lundis sont couverts, les deux
    derniers non. Le vecteur est `[10, 0, 8]` plus l'observation `12` du
    2026-02-02 — qui est CONSERVEE : une valeur mesuree ne disparait jamais
    parce que le batch a avance moins loin. Moyenne = 30 / 4 = 7,5.

    C'est ce test qui separe la correction d'un `reindex().fillna(0)` : ce
    dernier aurait fabrique deux zeros de plus et rendu 6,0.
    """
    table = source(
        ligne(LUNDIS[0], 10), ligne(LUNDIS[2], 8), ligne(LUNDIS[4], 12)
    )
    fenetre = fenetre_historique(LUNDIS[4], semaines=5)

    profils, rapport = calculer_profils(
        table,
        fenetre=fenetre,
        perimetre={7: "15min"},
        feries=FERIES_VIDES,
        watermark=dt.datetime(2026, 1, 20),
    )

    profil = profil_du_slot(profils)
    assert profil["nb_jours_analyse"] == 4
    assert profil["nb_transactions_moyen"] == pytest.approx(7.5)
    # La preuve que des periodes ont ete volontairement laissees absentes.
    assert rapport.periodes_non_couvertes > 0


# ----------------------------------------------------------------------
# TEST 3 / 4 — l'absence avant et apres le watermark
# ----------------------------------------------------------------------


def test_03_absence_avant_watermark_vaut_zero():
    """Une seule observation, une seule absence, toutes deux couvertes."""
    table = source(ligne(LUNDIS[0], 10))
    fenetre = fenetre_historique(LUNDIS[1], semaines=2)

    profils, _ = calculer_profils(
        table,
        fenetre=fenetre,
        perimetre={7: "15min"},
        feries=FERIES_VIDES,
        watermark=dt.datetime(2026, 1, 13),
    )

    profil = profil_du_slot(profils)
    assert profil["nb_jours_analyse"] == 2
    assert profil["nb_transactions_moyen"] == pytest.approx(5.0)
    assert profil["nb_transactions_min"] == 0


def test_04_absence_apres_watermark_est_exclue():
    """Le second lundi n'est PAS couvert : il ne doit rien peser.

    Le profil doit rester celui de la seule occurrence observee — pas une
    moyenne diluee par un zero que rien n'a mesure.
    """
    table = source(ligne(LUNDIS[0], 10))
    fenetre = fenetre_historique(LUNDIS[1], semaines=2)

    profils, _ = calculer_profils(
        table,
        fenetre=fenetre,
        perimetre={7: "15min"},
        feries=FERIES_VIDES,
        # Juste apres le PREMIER lundi seulement.
        watermark=dt.datetime(2026, 1, 6),
    )

    profil = profil_du_slot(profils)
    assert profil["nb_jours_analyse"] == 1
    assert profil["nb_transactions_moyen"] == pytest.approx(10.0)
    # Une seule observation : l'ecart-type reste INDEFINI, jamais zero.
    assert pd.isna(profil["ecart_type"])


def test_04b_watermark_pose_sur_la_borne_de_fin_couvre_la_periode():
    """`est_traitee` tranche sur `fin <= watermark`, borne INCLUSE.

    Le creneau [08:00, 08:15[ du 2026-01-12 est couvert par un watermark pose
    exactement a 08:15, et pas par un watermark a 08:14. Ce test fige la
    frontiere, qui est celle de l'API et n'est pas redefinie ici.
    """
    table = source(ligne(LUNDIS[0], 10))
    fenetre = fenetre_historique(LUNDIS[1], semaines=2)
    commun = dict(
        fenetre=fenetre, perimetre={7: "15min"}, feries=FERIES_VIDES
    )

    juste_avant, _ = calculer_profils(
        table, **commun, watermark=dt.datetime(2026, 1, 12, 8, 14)
    )
    pile, _ = calculer_profils(
        table, **commun, watermark=dt.datetime(2026, 1, 12, 8, 15)
    )

    assert profil_du_slot(juste_avant)["nb_jours_analyse"] == 1
    assert profil_du_slot(pile)["nb_jours_analyse"] == 2


# ----------------------------------------------------------------------
# TEST 5 / 6 — dense contre intermittent
# ----------------------------------------------------------------------


def test_05_produit_dense_resultat_proche_de_lancien_calcul():
    """Un produit sans trou n'est PAS deplace par la correction.

    C'est le controle de proportionnalite : la correction doit mordre sur les
    intermittents et laisser les denses ou ils sont. Ici, aucune absence a
    combler, donc le profil doit etre IDENTIQUE au bit pres.
    """
    table = source(*[ligne(jour, 10) for jour in LUNDIS])
    fenetre = fenetre_historique(LUNDIS[4], semaines=5)
    commun = dict(fenetre=fenetre, perimetre={7: "15min"}, feries=FERIES_VIDES)

    avant, _ = calculer_profils(table, **commun)
    apres, _ = calculer_profils(table, **commun, watermark=dt.datetime(2026, 2, 3))

    a, b = profil_du_slot(avant), profil_du_slot(apres)
    assert a["nb_jours_analyse"] == b["nb_jours_analyse"] == 5
    assert a["nb_transactions_moyen"] == pytest.approx(b["nb_transactions_moyen"])
    assert b["nb_transactions_moyen"] == pytest.approx(10.0)


def test_06_produit_intermittent_la_surestimation_disparait():
    """Une occurrence sur cinq : le profil passe de 10 a 2.

    C'est le defaut que l'audit a mesure. Avant correction, un produit qui
    n'a servi qu'un lundi sur cinq affichait le meme profil qu'un produit
    actif tous les lundis.
    """
    table = source(ligne(LUNDIS[0], 10))
    fenetre = fenetre_historique(LUNDIS[4], semaines=5)
    commun = dict(fenetre=fenetre, perimetre={7: "15min"}, feries=FERIES_VIDES)

    avant, _ = calculer_profils(table, **commun)
    apres, _ = calculer_profils(table, **commun, watermark=dt.datetime(2026, 2, 3))

    assert profil_du_slot(avant)["nb_transactions_moyen"] == pytest.approx(10.0)
    corrige = profil_du_slot(apres)
    assert corrige["nb_transactions_moyen"] == pytest.approx(2.0)
    assert corrige["nb_jours_analyse"] == 5
    # La mediane suit le vecteur complet : quatre zeros sur cinq points.
    assert corrige["nb_transactions_median"] == pytest.approx(0.0)


# ----------------------------------------------------------------------
# TEST 7 / 8 — les autres mailles
# ----------------------------------------------------------------------


def test_07_maille_heure():
    """La correction vaut aussi a l'heure, ou l'audit mesurait -33 % a -54 %.

    Slot 9 = [08:00, 09:00[. La grille de la maille est celle du registre, pas
    une constante recopiee : un profil horaire ne doit jamais recevoir 96
    creneaux.
    """
    table = source(
        ligne(LUNDIS[0], 6, niveau="heure", slot=9, produit_id=8),
        ligne(LUNDIS[2], 4, niveau="heure", slot=9, produit_id=8),
    )
    fenetre = fenetre_historique(LUNDIS[4], semaines=5)

    profils, _ = calculer_profils(
        table,
        fenetre=fenetre,
        perimetre={8: "heure"},
        feries=FERIES_VIDES,
        watermark=dt.datetime(2026, 2, 3),
    )

    profil = profil_du_slot(profils, slot=9)
    assert profil["nb_jours_analyse"] == 5
    assert profil["nb_transactions_moyen"] == pytest.approx(2.0)
    # Aucun creneau au-dela de 24 n'a ete fabrique.
    assert int(profils["plage_horaire_id"].max()) <= 24


def test_08_maille_jour_plage_horaire_reste_null():
    """A la maille jour, la deduction ne fabrique AUCUN faux creneau.

    Deux pieges en un : `plage_horaire_id` doit rester NULL, et les profils
    journaliers ne doivent pas etre avales par `groupby(dropna=True)`.
    """
    table = source(
        ligne("2026-01-05", 10, niveau="jour", slot=None, produit_id=9),
        ligne("2026-01-07", 8, niveau="jour", slot=None, produit_id=9),
    )
    fenetre = fenetre_historique("2026-01-08", semaines=1)

    profils, rapport = calculer_profils(
        table,
        fenetre=fenetre,
        perimetre={9: "jour"},
        feries=FERIES_VIDES,
        watermark=dt.datetime(2026, 1, 9),
    )

    # Sept jours de semaine distincts, donc sept profils — et pas un de plus.
    assert len(profils) == 7
    assert profils["plage_horaire_id"].isna().all()

    # Le lundi porte l'observation, le mardi le zero deduit.
    lundi = profils[profils["jour_semaine"] == 0].iloc[0]
    mardi = profils[profils["jour_semaine"] == 1].iloc[0]
    assert lundi["nb_transactions_moyen"] == pytest.approx(10.0)
    assert mardi["nb_transactions_moyen"] == pytest.approx(0.0)
    assert rapport.zeros_deduits == 5


# ----------------------------------------------------------------------
# TEST 9 — coherence des six statistiques
# ----------------------------------------------------------------------


def test_09_une_observation_et_des_zeros_toutes_les_stats_suivent():
    """La correction ne touche pas QUE la moyenne.

    Vecteur `[12, 0, 0, 0]` : moyenne 3, mediane 0, min 0, max 12, et un
    ecart-type d'ECHANTILLON (ddof=1) desormais DEFINI — il valait NULL avant
    la correction, faute d'une seconde observation.
    """
    table = source(ligne(LUNDIS[0], 12))
    fenetre = fenetre_historique(LUNDIS[3], semaines=4)

    profils, _ = calculer_profils(
        table,
        fenetre=fenetre,
        perimetre={7: "15min"},
        feries=FERIES_VIDES,
        watermark=dt.datetime(2026, 1, 27),
    )

    profil = profil_du_slot(profils)
    assert profil["nb_jours_analyse"] == 4
    assert profil["nb_transactions_moyen"] == pytest.approx(3.0)
    assert profil["nb_transactions_median"] == pytest.approx(0.0)
    assert profil["nb_transactions_min"] == 0
    assert profil["nb_transactions_max"] == 12
    assert profil["ecart_type"] == pytest.approx(6.0)


def test_09b_max_est_invariant_par_la_deduction():
    """Ajouter des zeros ne peut pas deplacer le maximum d'un comptage."""
    table = source(ligne(LUNDIS[0], 12), ligne(LUNDIS[2], 5))
    fenetre = fenetre_historique(LUNDIS[4], semaines=5)
    commun = dict(fenetre=fenetre, perimetre={7: "15min"}, feries=FERIES_VIDES)

    avant, _ = calculer_profils(table, **commun)
    apres, _ = calculer_profils(table, **commun, watermark=dt.datetime(2026, 2, 3))

    assert profil_du_slot(avant)["nb_transactions_max"] == 12
    assert profil_du_slot(apres)["nb_transactions_max"] == 12


# ----------------------------------------------------------------------
# TEST 10 — non-regression du perimetre
# ----------------------------------------------------------------------


def test_10_le_perimetre_reste_celui_des_produits_actifs():
    """Les hors perimetre ne recoivent AUCUN profil, meme avec un watermark.

    L'ouverture des profils aux produits hors perimetre est une etape
    SEPAREE. La deduction des zeros ne doit pas l'anticiper : elle enumere la
    grille des seuls produits du perimetre recu.
    """
    table = source(
        ligne(LUNDIS[0], 10),
        # 99 n'est pas dans le perimetre : ni sa ligne, ni des zeros deduits
        # ne doivent produire de profil.
        ligne(LUNDIS[0], 40, produit_id=99),
    )
    fenetre = fenetre_historique(LUNDIS[4], semaines=5)

    profils, rapport = calculer_profils(
        table,
        fenetre=fenetre,
        perimetre={7: "15min"},
        feries=FERIES_VIDES,
        watermark=dt.datetime(2026, 2, 3),
    )

    assert set(profils["produit_id"].unique()) == {7}
    assert rapport.produits_hors_perimetre_ecartes == [99]


def test_10b_watermark_sans_fenetre_leve():
    """Deduire des zeros suppose une periode bornee : le dire tot."""
    table = source(ligne(LUNDIS[0], 10))
    with pytest.raises(DonneesInvalides, match="exige `fenetre`"):
        calculer_profils(
            table,
            perimetre={7: "15min"},
            feries=FERIES_VIDES,
            watermark=dt.datetime(2026, 2, 3),
        )


def test_10c_watermark_none_ne_deduit_rien():
    """Sans borne connue, RIEN n'est affirme traite.

    C'est le contrat de `watermark_batch`, qui rend `None` aussi bien pour un
    flux inconnu que pour un watermark NULL. La consequence doit etre la
    prudence, jamais une grille de zeros.
    """
    dates = pd.date_range("2026-01-05", periods=3, freq="D")
    assert periodes_couvertes(7, "15min", dates, None) == []


# ----------------------------------------------------------------------
# COHERENCE — le profil et la moyenne de l'API sur la MEME fenetre
# ----------------------------------------------------------------------


def test_coherence_profil_et_moyenne_api():
    """Profil SQL et « moyenne 8 semaines » de l'API doivent concorder.

    C'est la divergence exacte relevee par l'audit : les deux repondaient a la
    meme question — « a quoi ressemble d'ordinaire ce creneau ? » — avec deux
    valeurs differentes, parce que l'API resolvait les absences par le
    watermark et le profil non.

    Le test rejoue les deux chemins sur les MEMES donnees et le MEME
    watermark, et exige l'egalite. Aucune base n'est ouverte : `serie_journee`
    est une fonction pure des lignes qu'on lui passe.
    """
    from src.api.service_activite import moyenne_par_creneau, serie_journee

    watermark = dt.datetime(2026, 2, 3)
    valeurs = {LUNDIS[0]: 10, LUNDIS[2]: 8, LUNDIS[4]: 12}

    # --- chemin PROFIL ---
    table = source(*[ligne(j, n) for j, n in valeurs.items()])
    profils, _ = calculer_profils(
        table,
        fenetre=fenetre_historique(LUNDIS[4], semaines=5),
        perimetre={7: "15min"},
        feries=FERIES_VIDES,
        watermark=watermark,
    )
    cote_profil = profil_du_slot(profils)["nb_transactions_moyen"]

    # --- chemin API ---
    # `serie_journee` attend les lignes TELLES QU'ELLES SORTENT DE SQL, donc
    # avec leurs bornes stockees : c'est sur `heure_fin` que `est_traitee`
    # tranche, exactement comme pour le profil.
    series = []
    for jour in LUNDIS:
        date = pd.Timestamp(jour).date()
        debut = dt.datetime.combine(date, dt.time(8, 0))
        lignes_jour = (
            [
                {
                    "plage_horaire_id": SLOT,
                    "heure_debut": debut,
                    "heure_fin": debut + dt.timedelta(minutes=15),
                    "nb_transactions": valeurs[jour],
                }
            ]
            if jour in valeurs
            else []
        )
        series.append(serie_journee(lignes_jour, date, "15min", watermark))

    cote_api = moyenne_par_creneau(series)[SLOT - 1]

    assert cote_api == pytest.approx(6.0)
    assert cote_profil == pytest.approx(cote_api)
