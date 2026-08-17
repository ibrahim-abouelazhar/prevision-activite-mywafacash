"""Tests des regles non-ML du sous-groupe B.

Ces regles n'ont pas d'entrainement : leur seule garantie de correction est le
**contrat temporel**. Une regle statistique fausse ne leve aucune erreur et ne
degrade aucune metrique visible — elle produit simplement un score trop beau.
Ces tests existent pour rendre cette erreur impossible a commettre en silence.

Les cas limites testes ici correspondent tous a des situations reellement
presentes dans les donnees du projet : grille journaliere trouee, jours a cible
inconnue, demarrage de fenetre, fin de mois tombant un vendredi.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.models import validate_subgroup_B as B


# --- Fixtures -----------------------------------------------------------------


@pytest.fixture
def serie_simple() -> pd.Series:
    """Serie journaliere contigue de 40 jours, valeurs 1..40."""
    index = pd.date_range("2025-01-01", periods=40, freq="D")
    return pd.Series(np.arange(1, 41, dtype="float64"), index=index)


@pytest.fixture
def feries_vides() -> set:
    return set()


# --- Moyenne mobile : definition exacte ---------------------------------------


def test_mm7_est_la_moyenne_des_sept_jours_precedents(serie_simple):
    """La prevision du jour t est la moyenne de t-7..t-1, jamais de t."""
    prevu = B.regle_moyenne_mobile(serie_simple, fenetre=7)
    # Jour 8 (index 7, valeur 8) : moyenne de 1..7 = 4.0
    assert prevu.iloc[7] == pytest.approx(4.0)
    # Jour 20 : moyenne de 13..19 = 16.0
    assert prevu.iloc[19] == pytest.approx(np.mean(np.arange(13, 20)))


def test_mm7_indefinie_pendant_la_montee_en_charge(serie_simple):
    """Tant que les 7 jours ne sont pas connus, la prevision reste NaN.

    Elle n'est pas remplacee par une moyenne partielle : ``_aligner`` exclut
    proprement les points indefinis, alors qu'une moyenne sur 2 jours porterait
    le meme nom sans avoir la meme variance.
    """
    prevu = B.regle_moyenne_mobile(serie_simple, fenetre=7)
    assert prevu.iloc[:7].isna().all()
    assert prevu.iloc[7:].notna().all()


def test_mm7_propage_les_valeurs_inconnues(serie_simple):
    """Un jour inconnu rend indefinies les 7 previsions qui le suivent."""
    trouee = serie_simple.copy()
    trouee.iloc[10] = np.nan
    prevu = B.regle_moyenne_mobile(trouee, fenetre=7)
    # Les previsions des jours 11 a 17 ont le trou dans leur fenetre.
    assert prevu.iloc[11:18].isna().all()
    # Le jour 18 a de nouveau 7 valeurs connues.
    assert prevu.iloc[18] == pytest.approx(np.mean(np.arange(12, 19)))


def test_mm7_ne_confond_jamais_inconnu_et_zero():
    """Un jour inconnu ne doit pas tirer la moyenne vers le bas comme un zero."""
    index = pd.date_range("2025-01-01", periods=20, freq="D")
    avec_nan = pd.Series([10.0] * 20, index=index)
    avec_nan.iloc[5] = np.nan
    avec_zero = pd.Series([10.0] * 20, index=index)
    avec_zero.iloc[5] = 0.0

    p_nan = B.regle_moyenne_mobile(avec_nan)
    p_zero = B.regle_moyenne_mobile(avec_zero)
    # Le zero produit une prevision definie mais abaissee ; l'inconnu, une
    # prevision indefinie. Les deux ne doivent surtout pas coincider.
    assert pd.isna(p_nan.iloc[8])
    assert p_zero.iloc[8] < 10.0


# --- Regle paie : calendrier --------------------------------------------------


def test_jour_de_paie_est_le_dernier_ouvre_hors_vendredi(feries_vides):
    """Avril 2025 : le 30 est un mercredi, donc jour de paie lui-meme."""
    index = pd.date_range("2025-04-01", "2025-05-31", freq="D")
    paie = B.jours_de_paie(index, feries_vides)
    assert paie.loc[pd.Timestamp("2025-04-30")]


def test_vendredi_de_fin_de_mois_bascule_au_lundi(feries_vides):
    """2025-01-31 est un vendredi : l'evenement est attendu le lundi 2025-02-03."""
    index = pd.date_range("2025-01-01", "2025-02-28", freq="D")
    paie = B.jours_de_paie(index, feries_vides)
    assert not paie.loc[pd.Timestamp("2025-01-31")]
    assert paie.loc[pd.Timestamp("2025-02-03")]


def test_le_ferie_chome_n_est_jamais_un_jour_ouvre():
    """Un dernier jour de mois ferie recule au jour ouvre precedent."""
    feries = {pd.Timestamp("2025-04-30")}
    index = pd.date_range("2025-04-01", "2025-04-30", freq="D")
    paie = B.jours_de_paie(index, feries)
    # Le 30 (mercredi) etant chome, le dernier ouvre est le mardi 29.
    assert not paie.loc[pd.Timestamp("2025-04-30")]
    assert paie.loc[pd.Timestamp("2025-04-29")]


def test_un_seul_jour_de_paie_par_mois_de_paie(feries_vides):
    """Un evenement par MOIS DE PAIE — ce qui n'est pas un par mois calendaire.

    Quand la fin de mois tombe un vendredi, l'evenement bascule au lundi suivant,
    donc dans le mois calendaire *suivant*. Ce mois-la porte alors deux dates :
    la paie reportee du mois precedent et la sienne. L'invariant correct porte
    donc sur le nombre total d'evenements, un par mois de paie, et sur leur
    espacement — jamais deux evenements a moins de dix jours d'intervalle.
    """
    index = pd.date_range("2025-01-01", "2026-05-17", freq="D")
    paie = B.jours_de_paie(index, feries_vides)
    dates = list(paie[paie].index)

    n_mois = len(index.to_period("M").unique())
    assert abs(len(dates) - n_mois) <= 1

    ecarts = pd.Series(dates).diff().dropna().dt.days
    assert (ecarts >= 10).all(), f"Deux evenements trop rapproches : {ecarts.min()} jours"


def test_jour_de_paie_ne_depend_pas_de_la_cible(feries_vides):
    """Le calendrier seul determine la date : aucune observation n'intervient.

    C'est la propriete qui rend la regle applicable en production, ou l'on doit
    annoncer la date avant d'avoir observe quoi que ce soit.
    """
    index = pd.date_range("2025-01-01", "2025-12-31", freq="D")
    premier = B.jours_de_paie(index, feries_vides)
    second = B.jours_de_paie(index, feries_vides)
    assert premier.equals(second)


# --- Regle paie : contrat temporel --------------------------------------------


def test_regle_paie_n_utilise_pas_le_futur(feries_vides):
    """Perturber une valeur ne doit modifier aucune prevision anterieure ou egale."""
    index = pd.date_range("2025-01-01", periods=400, freq="D")
    rng = np.random.default_rng(0)
    serie = pd.Series(rng.poisson(200, size=400).astype("float64"), index=index)
    paie = B.jours_de_paie(index, feries_vides)
    serie[paie.to_numpy()] = 95000.0

    rapport = B.verifier_contrat_temporel(
        serie, lambda s: B.regle_paie_mensuelle(s, feries_vides)
    )
    assert rapport["violations_perturbation"] == 0
    assert rapport["violations_troncature"] == 0


def test_mm7_n_utilise_pas_le_futur(serie_simple):
    rapport = B.verifier_contrat_temporel(serie_simple, B.regle_moyenne_mobile)
    assert rapport["violations_perturbation"] == 0
    assert rapport["violations_troncature"] == 0


def test_le_volume_engage_exclut_l_evenement_courant(feries_vides):
    """Le jour de paie ne doit pas se predire lui-meme.

    Le premier evenement observe n'a aucun predecesseur : sa prevision doit
    rester indefinie plutot que d'utiliser sa propre valeur.
    """
    index = pd.date_range("2025-01-01", "2025-06-30", freq="D")
    serie = pd.Series(100.0, index=index)
    paie = B.jours_de_paie(index, feries_vides)
    dates_paie = list(paie[paie].index)
    serie.loc[dates_paie] = 90000.0

    prevu = B.regle_paie_mensuelle(serie, feries_vides)
    assert pd.isna(prevu.loc[dates_paie[0]])
    # Le deuxieme evenement est predit par le premier.
    assert prevu.loc[dates_paie[1]] == pytest.approx(90000.0)


def test_le_niveau_courant_ignore_les_jours_de_paie(feries_vides):
    """Un batch de 90 000 ne doit pas gonfler les previsions des jours suivants."""
    index = pd.date_range("2025-01-01", "2025-06-30", freq="D")
    serie = pd.Series(100.0, index=index)
    paie = B.jours_de_paie(index, feries_vides)
    serie[paie.to_numpy()] = 90000.0

    prevu = B.regle_paie_mensuelle(serie, feries_vides)
    lendemains = prevu[~paie.to_numpy()].dropna()
    # Sans l'exclusion, le lendemain d'une paie vaudrait environ 90000/7.
    assert lendemains.max() < 200.0


# --- Determinisme et isolation ------------------------------------------------


def test_les_deux_regles_sont_deterministes(serie_simple, feries_vides):
    assert B.regle_moyenne_mobile(serie_simple).equals(
        B.regle_moyenne_mobile(serie_simple)
    )
    assert B.regle_paie_mensuelle(serie_simple, feries_vides).equals(
        B.regle_paie_mensuelle(serie_simple, feries_vides)
    )


def test_serie_journaliere_reindexe_les_trous_en_nan():
    """Une date absente du jeu doit devenir NaN, jamais 0."""
    df = pd.DataFrame({
        "produit": ["P"] * 4,
        "date": pd.to_datetime(["2025-01-01", "2025-01-02", "2025-01-04", "2025-01-05"]),
        "nb_transactions": [1.0, 2.0, 4.0, 5.0],
    })
    serie = B.serie_journaliere(df, "P")
    assert len(serie) == 5
    assert pd.isna(serie.loc[pd.Timestamp("2025-01-03")])


def test_serie_journaliere_isole_les_produits():
    """La serie d'un produit ne doit contenir aucune valeur d'un autre."""
    dates = pd.to_datetime(["2025-01-01", "2025-01-02"])
    df = pd.DataFrame({
        "produit": ["A", "A", "B", "B"],
        "date": list(dates) * 2,
        "nb_transactions": [1.0, 2.0, 100.0, 200.0],
    })
    assert B.serie_journaliere(df, "A").tolist() == [1.0, 2.0]
    assert B.serie_journaliere(df, "B").tolist() == [100.0, 200.0]


def test_produit_absent_leve_une_erreur_explicite():
    df = pd.DataFrame({
        "produit": ["A"], "date": pd.to_datetime(["2025-01-01"]),
        "nb_transactions": [1.0],
    })
    with pytest.raises(KeyError, match="Produit absent"):
        B.serie_journaliere(df, "Inexistant")


# --- Le module n'ouvre jamais le test -----------------------------------------


def test_le_module_n_appelle_jamais_charger_test():
    """Garde-fou de relecture : aucun chemin de code ne peut ouvrir le test.

    Le controle porte sur l'arbre syntaxique et non sur le texte : la docstring
    du module *mentionne* ``charger_test`` pour expliquer pourquoi il n'est pas
    utilise, et une simple recherche de chaine confondrait les deux.
    """
    import ast
    import inspect

    arbre = ast.parse(inspect.getsource(B))
    appels = {
        n.func.id if isinstance(n.func, ast.Name) else getattr(n.func, "attr", "")
        for n in ast.walk(arbre)
        if isinstance(n, ast.Call)
    }
    assert "charger_test" not in appels

    importes = {
        alias.name for n in ast.walk(arbre)
        if isinstance(n, ast.ImportFrom) for alias in n.names
    }
    assert "charger_test" not in importes
