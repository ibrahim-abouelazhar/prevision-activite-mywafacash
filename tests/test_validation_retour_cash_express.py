"""Tests de la strategie MM56 de « Retour Cash Express » (Classe 2).

Cette strategie n'a pas d'entrainement : sa seule garantie de correction est le
**contrat temporel**. Une moyenne mobile mal decalee ne leve aucune erreur et ne
degrade aucune metrique visible — elle produit simplement un score trop beau.
Ces tests existent pour rendre cette erreur impossible a commettre en silence.

Le module expose **deux** conventions de MM56 (constante par pli et glissante) :
les deux sont testees, parce que le risque principal identifie par l'etude est
justement qu'un nom unique recouvre deux definitions differentes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.models import data_preparation as prep
from src.models import validate_retour_cash_express as R


# --- Fixtures -----------------------------------------------------------------


@pytest.fixture
def serie_simple() -> pd.Series:
    """Serie journaliere contigue de 120 jours, valeurs 1..120."""
    index = pd.date_range("2025-01-01", periods=120, freq="D")
    return pd.Series(np.arange(1, 121, dtype="float64"), index=index)


@pytest.fixture
def plis_jouets() -> list[prep.Pli]:
    """Deux plis a fenetre extensible sur la serie jouet de 120 jours."""
    return [
        prep.Pli(
            numero=1,
            debut_entrainement=pd.Timestamp("2025-01-01"),
            fin_entrainement=pd.Timestamp("2025-03-01"),
            debut_validation=pd.Timestamp("2025-03-02"),
            fin_validation=pd.Timestamp("2025-03-31"),
        ),
        prep.Pli(
            numero=2,
            debut_entrainement=pd.Timestamp("2025-01-01"),
            fin_entrainement=pd.Timestamp("2025-03-31"),
            debut_validation=pd.Timestamp("2025-04-01"),
            fin_validation=pd.Timestamp("2025-04-30"),
        ),
    ]


# --- Definition exacte de MM56 ------------------------------------------------


def test_mm56_constante_est_la_moyenne_des_56_derniers_jours(serie_simple):
    """La constante d'un pli est la moyenne des 56 dernieres valeurs du train."""
    train = serie_simple.iloc[:100]  # valeurs 1..100
    # Les 56 dernieres sont 45..100, de moyenne (45+100)/2 = 72,5.
    assert R.mm56_constante_du_pli(train) == pytest.approx(72.5)


def test_mm56_constante_n_utilise_que_la_fenetre(serie_simple):
    """Allonger l'histoire AVANT la fenetre ne change pas la constante.

    C'est ce qui distingue MM56 d'une moyenne globale : seuls les 56 derniers
    jours comptent, et l'estimateur suit donc la tendance au lieu d'etre leste
    par les niveaux anciens.
    """
    court = serie_simple.iloc[40:100]
    long = serie_simple.iloc[:100]
    assert R.mm56_constante_du_pli(court) == pytest.approx(
        R.mm56_constante_du_pli(long)
    )


def test_mm56_glissante_est_la_moyenne_des_56_jours_precedents(serie_simple):
    """La prevision du jour t est la moyenne de t-56..t-1, jamais de t."""
    prevu = R.mm56_glissante(serie_simple)
    # Jour d'index 56 (valeur 57) : moyenne de 1..56 = 28,5.
    assert prevu.iloc[56] == pytest.approx(28.5)


def test_mm56_glissante_indefinie_pendant_la_montee_en_charge(serie_simple):
    """Tant que les 56 jours ne sont pas connus, la prevision reste NaN.

    Elle n'est pas remplacee par une moyenne partielle : une moyenne sur 3 jours
    porterait le meme nom sans avoir la meme variance.
    """
    prevu = R.mm56_glissante(serie_simple)
    assert prevu.iloc[:56].isna().all()
    assert prevu.iloc[56:].notna().all()


def test_les_deux_conventions_different_sur_une_serie_en_tendance(serie_simple):
    """Les deux lectures de « MM56 » ne donnent pas le meme nombre.

    C'est le constat qui motive la section de formalisation du rapport : figer
    une strategie dont le nom recouvre deux definitions serait ambigu.
    """
    plis = [
        prep.Pli(
            numero=1,
            debut_entrainement=serie_simple.index[0],
            fin_entrainement=serie_simple.index[99],
            debut_validation=serie_simple.index[100],
            fin_validation=serie_simple.index[119],
        )
    ]
    constante = R.previsions_constantes_par_pli(serie_simple, plis)
    glissante = R.mm56_glissante(serie_simple)
    date = serie_simple.index[110]
    assert not np.isclose(constante.loc[date], glissante.loc[date])


# --- Gestion des NaN et frontiere ---------------------------------------------


def test_mm56_constante_ignore_les_jours_inconnus():
    """Un jour inconnu est ecarte, il ne compte pas comme un zero."""
    index = pd.date_range("2025-01-01", periods=56, freq="D")
    pleine = pd.Series(10.0, index=index)
    trouee = pleine.copy()
    trouee.iloc[10] = np.nan

    assert R.mm56_constante_du_pli(pleine) == pytest.approx(10.0)
    # Avec un NaN : moyenne des 55 valeurs restantes, toujours 10 — et surtout
    # pas 10 * 55/56 comme le donnerait un remplacement par zero.
    assert R.mm56_constante_du_pli(trouee) == pytest.approx(10.0)


def test_mm56_glissante_ne_confond_jamais_inconnu_et_zero():
    """Un jour inconnu ne doit pas tirer la moyenne vers le bas comme un zero."""
    index = pd.date_range("2025-01-01", periods=120, freq="D")
    avec_nan = pd.Series(10.0, index=index)
    avec_nan.iloc[5] = np.nan
    avec_zero = pd.Series(10.0, index=index)
    avec_zero.iloc[5] = 0.0

    p_nan = R.mm56_glissante(avec_nan)
    p_zero = R.mm56_glissante(avec_zero)
    assert pd.isna(p_nan.iloc[60])
    assert p_zero.iloc[60] < 10.0


def test_frontiere_moins_de_56_observations():
    """Avec moins de 56 jours, la constante porte sur ce qui est disponible.

    La convention constante degrade gracieusement (elle moyenne ce qu'elle a),
    la convention glissante reste indefinie. Les deux comportements sont
    volontaires et doivent etre distincts.
    """
    index = pd.date_range("2025-01-01", periods=10, freq="D")
    courte = pd.Series(np.arange(1, 11, dtype="float64"), index=index)

    assert R.mm56_constante_du_pli(courte) == pytest.approx(5.5)
    assert R.mm56_glissante(courte).isna().all()


def test_serie_entierement_inconnue_donne_nan():
    index = pd.date_range("2025-01-01", periods=60, freq="D")
    vide = pd.Series(np.nan, index=index)
    assert np.isnan(R.mm56_constante_du_pli(vide))


# --- Contrat temporel ---------------------------------------------------------


def test_mm56_glissante_n_utilise_pas_le_futur(serie_simple):
    """Perturbation et troncature : aucune prevision ne bouge."""
    rapport = R.verifier_contrat_temporel(serie_simple, R.mm56_glissante)
    assert rapport["violations_perturbation"] == 0
    assert rapport["violations_troncature"] == 0


def test_la_constante_du_pli_est_insensible_a_son_futur(serie_simple, plis_jouets):
    """Perturber tout ce qui suit l'origine ne change aucune constante."""
    rapport = R.verifier_insensibilite_au_futur(serie_simple, plis_jouets)
    assert (rapport["ecart"] == 0).all()


def test_la_constante_est_invariante_par_troncature(serie_simple, plis_jouets):
    """Calculer sur la serie tronquee a l'origine donne le meme resultat.

    Attrape une statistique qui aurait ete ajustee sur la serie entiere, ce que
    la seule perturbation ponctuelle laisserait passer.
    """
    for pli in plis_jouets:
        complet = R.mm56_constante_du_pli(
            serie_simple.loc[pli.debut_entrainement : pli.fin_entrainement]
        )
        tronque = R.mm56_constante_du_pli(serie_simple.loc[: pli.fin_entrainement])
        assert complet == pytest.approx(tronque)


def test_les_previsions_ne_debordent_jamais_des_fenetres_de_validation(
    serie_simple, plis_jouets
):
    """Hors validation, la serie de previsions reste indefinie.

    Garantit qu'aucune prevision n'est produite — donc notee — sur une periode
    que le protocole n'evalue pas.
    """
    previsions = R.previsions_constantes_par_pli(serie_simple, plis_jouets)
    couvert = pd.Series(False, index=serie_simple.index)
    for pli in plis_jouets:
        couvert.loc[pli.debut_validation : pli.fin_validation] = True
    assert previsions[~couvert].isna().all()
    assert previsions[couvert].notna().all()


def test_chaque_pli_recoit_sa_propre_constante(serie_simple, plis_jouets):
    """La fenetre est reconstruite a chaque origine, pas calculee une fois.

    Sur une serie croissante, la constante du pli 2 doit etre strictement
    superieure a celle du pli 1 : sinon la fenetre n'aurait pas ete reestimee.
    """
    previsions = R.previsions_constantes_par_pli(serie_simple, plis_jouets)
    valeur_1 = previsions.loc[plis_jouets[0].debut_validation]
    valeur_2 = previsions.loc[plis_jouets[1].debut_validation]
    assert valeur_2 > valeur_1


# --- Determinisme et isolation ------------------------------------------------


def test_la_strategie_est_deterministe(serie_simple, plis_jouets):
    assert R.mm56_glissante(serie_simple).equals(R.mm56_glissante(serie_simple))
    assert R.previsions_constantes_par_pli(serie_simple, plis_jouets).equals(
        R.previsions_constantes_par_pli(serie_simple, plis_jouets)
    )


def test_serie_journaliere_isole_les_produits():
    """Aucune donnee d'un autre produit n'entre dans la serie etudiee."""
    dates = pd.to_datetime(["2025-01-01", "2025-01-02"])
    df = pd.DataFrame({
        "produit": [R.PRODUIT, R.PRODUIT, "Autre produit", "Autre produit"],
        "date": list(dates) * 2,
        "nb_transactions": [1.0, 2.0, 500.0, 900.0],
    })
    serie = R.serie_journaliere(df, R.PRODUIT)
    assert serie.tolist() == [1.0, 2.0]
    assert serie.max() < 500.0


def test_serie_journaliere_reindexe_les_trous_en_nan():
    """Une date absente du jeu doit devenir NaN, jamais 0."""
    df = pd.DataFrame({
        "produit": [R.PRODUIT] * 4,
        "date": pd.to_datetime(
            ["2025-01-01", "2025-01-02", "2025-01-04", "2025-01-05"]
        ),
        "nb_transactions": [1.0, 2.0, 4.0, 5.0],
    })
    serie = R.serie_journaliere(df, R.PRODUIT)
    assert len(serie) == 5
    assert pd.isna(serie.loc[pd.Timestamp("2025-01-03")])


# --- La fenetre reste celle decidee par le projet ------------------------------


def test_la_fenetre_officielle_est_56():
    """Garde-fou : la strategie validee est MM56, pas une fenetre reglable.

    Si une session ulterieure modifiait cette constante, ce test le signalerait —
    le rapport de validation ne porterait plus sur la strategie implementee.
    """
    assert R.FENETRE_MM == 56


# --- Le module n'ouvre jamais le test -----------------------------------------


def test_le_module_n_appelle_jamais_charger_test():
    """Garde-fou de relecture : aucun chemin de code ne peut ouvrir le test.

    Le controle porte sur l'arbre syntaxique et non sur le texte : la docstring
    du module *mentionne* ``charger_test`` pour expliquer pourquoi il n'est pas
    utilise, et une simple recherche de chaine confondrait les deux.
    """
    import ast
    import inspect

    arbre = ast.parse(inspect.getsource(R))
    appels = {
        n.func.id if isinstance(n.func, ast.Name) else getattr(n.func, "attr", "")
        for n in ast.walk(arbre)
        if isinstance(n, ast.Call)
    }
    assert "charger_test" not in appels

    importes = {
        alias.name
        for n in ast.walk(arbre)
        if isinstance(n, ast.ImportFrom)
        for alias in n.names
    }
    assert "charger_test" not in importes
