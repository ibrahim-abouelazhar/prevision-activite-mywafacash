"""Tests de l'audit de GEL FINAL de la Classe 2 — etat AVANT ouverture du test.

Ces tests verrouillent l'etat dans lequel la Classe 2 a ete gelee : les trois
strategies, leurs definitions exactes, la convention MM56 et le protocole.

.. important::

   Les controles de type « le test n'a jamais ete ouvert » (DATA-05 : absence de
   rapport d'evaluation) changent NATURELLEMENT d'etat une fois l'evaluation
   finale realisee. Ils ne sont pas falsifies pour faire croire le contraire :
   ils sont ici marques comme controles d'ANTERIORITE, et le fichier
   ``tests/test_evaluation_finale_classe2.py`` prend le relais apres ouverture.
"""

from __future__ import annotations

import inspect

import pandas as pd
import pytest

from src.models import audit_final_classe2 as audit
from src.models import validate_retour_cash_express as R
from src.models import validate_subgroup_B as B


@pytest.fixture(scope="module")
def rapport_audit():
    rapport, _ = audit.executer_audit()
    return rapport


@pytest.fixture(scope="module")
def constats(rapport_audit):
    return {c.check: c for c in rapport_audit.constats}


# --- Strategies gelees --------------------------------------------------------


def test_le_perimetre_est_de_trois_produits():
    assert set(audit.STRATEGIES_GELEES) == {
        "Virement re\xe7u",
        "Annulation cash express",
        "Retour Cash Express",
    }


@pytest.mark.parametrize(
    ("produit", "strategie", "verdict"),
    [
        ("Virement re\xe7u", "r\xe8gle paie mensuelle", "A"),
        ("Annulation cash express", "MM7", "B"),
        ("Retour Cash Express", "MM56 glissante", "A"),
    ],
)
def test_chaque_produit_porte_sa_strategie_et_son_verdict(produit, strategie, verdict):
    attendu = audit.STRATEGIES_GELEES[produit]
    assert attendu["strategie"] == strategie
    assert attendu["verdict"] == verdict


def test_le_verdict_de_developpement_d_annulation_ce_reste_b():
    """Un bon resultat au test ne doit pas reecrire le verdict historique."""
    assert audit.STRATEGIES_GELEES["Annulation cash express"]["verdict"] == "B"
    assert audit.STRATEGIES_GELEES["Annulation cash express"]["plis_gagnes"] == 2


# --- Convention MM56 ----------------------------------------------------------


def test_l_alias_mm56_gelee_est_la_glissante():
    assert R.MM56_CONVENTION_GELEE is R.mm56_glissante


def test_l_alias_mm56_gelee_n_est_pas_la_constante():
    assert R.MM56_CONVENTION_GELEE is not R.mm56_constante_du_pli


def test_le_gain_gele_de_retour_ce_est_celui_de_la_glissante():
    """+8,98 %, et non les +11,41 % de la convention ecartee."""
    assert audit.STRATEGIES_GELEES["Retour Cash Express"]["gain_developpement"] == 0.0898
    assert audit.GAIN_CONVENTION_CONSTANTE == 0.1141


def test_mm56_appelee_avec_7_reproduit_exactement_mm7():
    serie = pd.Series(
        [float(x % 11) for x in range(120)],
        index=pd.date_range("2025-01-01", periods=120, freq="D"),
    )
    assert B.regle_moyenne_mobile(serie, 7).equals(R.mm56_glissante(serie, 7))


# --- Definitions exactes ------------------------------------------------------


@pytest.mark.parametrize("fonction", [B.regle_moyenne_mobile, R.mm56_glissante])
def test_shift_precede_toujours_le_rolling(fonction):
    source = inspect.getsource(fonction)
    assert "serie.shift(1).rolling(fenetre, min_periods=fenetre).mean()" in source


def test_les_fenetres_gelees_sont_7_et_56():
    assert B.FENETRE_MM == 7
    assert R.FENETRE_MM == 56


def test_min_periods_rend_la_prevision_indefinie_avant_la_fenetre_complete():
    serie = pd.Series(
        range(30), index=pd.date_range("2025-01-01", periods=30, freq="D"), dtype=float
    )
    prevu = B.regle_moyenne_mobile(serie, 7)
    assert prevu.iloc[:7].isna().all()
    assert prevu.iloc[7:].notna().all()


def test_la_regle_paie_prend_la_mediane_des_trois_derniers_evenements():
    assert B.N_EVENEMENTS_VOLUME == 3
    assert ".median()" in inspect.getsource(B.regle_paie_mensuelle)


def test_la_regle_paie_reporte_le_vendredi_au_lundi():
    index = pd.date_range("2025-01-01", "2025-12-31", freq="D")
    paie = B.jours_de_paie(index, set())
    dates = index[paie.to_numpy()]
    assert len(dates) == 12
    # Aucun jour de paie ne tombe un vendredi : la convention les reporte.
    assert not any(d.dayofweek == 4 for d in dates)


# --- Causalite ----------------------------------------------------------------


@pytest.mark.parametrize("check", ["CAUS-regle_paie", "CAUS-mm7", "CAUS-mm56"])
def test_aucune_regle_ne_consulte_son_futur(constats, check):
    assert constats[check].ok


# --- Protocole ----------------------------------------------------------------


@pytest.mark.parametrize("check", ["PROTO-01", "PROTO-02", "PROTO-03", "PROTO-06"])
def test_le_protocole_est_intact(constats, check):
    assert constats[check].ok, constats[check].detail


# --- Etancheite du test (controles d'ANTERIORITE) -----------------------------


def test_la_date_maximale_du_developpement_est_le_17_mai_2026(constats):
    assert constats["DATA-01"].ok
    assert audit.DATE_MAX_DEVELOPPEMENT == pd.Timestamp("2026-05-17")


def test_la_frontiere_et_la_fin_du_test_sont_celles_du_projet():
    assert audit.DEBUT_TEST == pd.Timestamp("2026-05-18")
    assert audit.FIN_TEST == pd.Timestamp("2026-07-27")


@pytest.mark.parametrize(
    "module", ["DATA-04:validate_subgroup_B", "DATA-04:validate_retour_cash_express"]
)
def test_les_modules_de_strategie_n_ouvrent_pas_le_test(constats, module):
    """Controle sur l'AST : les docstrings mentionnent charger_test sans l'appeler."""
    assert constats[module].ok


# --- Verdict global -----------------------------------------------------------


def test_l_audit_de_gel_final_rend_un_go(rapport_audit):
    assert rapport_audit.verdict == "GO", [
        (c.check, c.libelle, c.detail) for c in rapport_audit.bloquantes
    ]


def test_l_audit_ne_signale_aucune_anomalie_d_integrite(rapport_audit):
    """Toute anomalie hors anteriorite est une atteinte au gel.

    Les controles d'ANTERIORITE sont exclus a dessein : ils constatent que le
    test n'a pas encore ete ouvert et basculent naturellement apres
    l'evaluation finale. Les exiger ici reviendrait a interdire la reexecution
    de la suite une fois le test ouvert — ou, pire, a devoir les falsifier.
    Leur bascule est verifiee separement par
    ``test_evaluation_finale_classe2.test_l_audit_declare_honnetement_que_le_test_est_ouvert``.
    """
    hors_anteriorite = [c for c in rapport_audit.anomalies if c.gravite != "anteriorite"]
    assert hors_anteriorite == [], [(c.check, c.detail) for c in hors_anteriorite]


def test_l_audit_couvre_tous_les_domaines_demandes(rapport_audit):
    prefixes = {c.check.split("-")[0] for c in rapport_audit.constats}
    assert {"STRAT", "DEF", "CAUS", "PROTO", "DATA", "CHIF", "INTE"} <= prefixes


def test_les_condensats_sont_calculables_pour_les_fichiers_de_strategie():
    condensats = audit.condensats_suivis()
    for fichier in (
        "src/models/validate_subgroup_B.py",
        "src/models/validate_retour_cash_express.py",
    ):
        assert len(condensats[fichier]) == 64
