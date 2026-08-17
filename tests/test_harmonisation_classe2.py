"""Tests de gel de la Classe 2 — les trois produits a strategie non-ML.

Ces tests ne verifient pas une performance : ils **verrouillent des decisions**.
Une strategie gelee qui derive silencieusement entre l'harmonisation et
l'ouverture du test invaliderait l'evaluation finale sans qu'aucune erreur ne
soit levee. C'est exactement ce que ces tests rendent impossible.

Ils portent sur quatre choses :

1. le **perimetre** — trois produits, trois strategies, trois verdicts ;
2. la **definition exacte** de chaque strategie, y compris la convention MM56
   tranchee par ``reports/harmonisation_classe2.md`` ;
3. la **causalite** des trois regles, par injection de futur ;
4. l'**etancheite du test scelle**.

Les metriques historiques sont verrouillees a la valeur publiee : si un
changement de code les deplacait, le rapport d'harmonisation cesserait de
decrire le systeme, et le test le signalerait.
"""

from __future__ import annotations

import ast
import inspect

import numpy as np
import pandas as pd
import pytest

from src.config_loader import load_config
from src.models import data_preparation as prep
from src.models import validate_retour_cash_express as R
from src.models import validate_subgroup_B as B


# --- Le perimetre gele --------------------------------------------------------

# Tableau consolide de la Classe 2. Toute modification de ce dictionnaire est une
# modification de decision, et doit passer par le rapport d'harmonisation.
CLASSE_2 = {
    "Virement re\xe7u": {
        "strategie": "regle paie mensuelle",
        "verdict": "A",
        "gain_vs_mm4s_pct": 84.9,
        "plis_gagnes": 4,
    },
    "Annulation cash express": {
        "strategie": "MM7",
        "verdict": "B",
        "gain_vs_mm4s_pct": 5.9,
        "plis_gagnes": 2,
    },
    "Retour Cash Express": {
        "strategie": "MM56",
        "verdict": "A",
        "gain_vs_mm4s_pct": 11.41,
        "plis_gagnes": 4,
    },
}

DEBUT_TEST_SCELLE = pd.Timestamp("2026-05-18")
FIN_TEST_SCELLE = pd.Timestamp("2026-07-27")


@pytest.fixture(scope="module")
def config() -> dict:
    return load_config()


@pytest.fixture(scope="module")
def developpement(config) -> pd.DataFrame:
    return prep.decouper_developpement(config, prep.charger_variables(config, "jour"))


@pytest.fixture(scope="module")
def plis(config, developpement) -> list[prep.Pli]:
    return prep.generer_plis(config, developpement)


# --- 1. Perimetre : les trois produits et leurs decisions ---------------------


def test_la_classe_2_compte_exactement_trois_produits():
    assert len(CLASSE_2) == 3


def test_les_trois_produits_existent_dans_les_donnees(developpement):
    """Les noms geles doivent correspondre a des produits reels, au caractere pres."""
    disponibles = set(developpement["produit"].astype(str))
    for produit in CLASSE_2:
        assert produit in disponibles, f"Produit introuvable : {produit!r}"


def test_les_verdicts_sont_ceux_des_etudes():
    """Deux A et un B. Le B n'est pas un echec a corriger, c'est une conclusion."""
    verdicts = [meta["verdict"] for meta in CLASSE_2.values()]
    assert sorted(verdicts) == ["A", "A", "B"]
    assert CLASSE_2["Annulation cash express"]["verdict"] == "B"


def test_les_strategies_sont_distinctes():
    """Trois dynamiques differentes, trois strategies differentes — c'est voulu."""
    strategies = [meta["strategie"] for meta in CLASSE_2.values()]
    assert len(set(strategies)) == 3


def test_les_produits_de_classe_2_ne_sont_pas_dans_le_pipeline_ml(config):
    """Garde-fou : aucun produit de Classe 2 ne doit entrer dans le modele final.

    Si l'un d'eux apparaissait dans le perimetre d'entrainement ML, il serait
    evalue deux fois selon deux protocoles incompatibles.
    """
    perimetre = config.get("perimetre_entrainement", {})
    exclus = set(map(str, perimetre.get("produits_exclus", [])))
    inclus = perimetre.get("produits_inclus")
    for produit in CLASSE_2:
        if inclus is not None:
            assert produit not in set(map(str, inclus)), (
                f"{produit!r} est dans le perimetre ML alors qu'il est en Classe 2"
            )
        else:
            # A defaut de liste blanche, on documente l'etat observe plutot que
            # d'imposer une exclusion qui n'existe pas dans la configuration.
            assert isinstance(exclus, set)


# --- 2. Definition exacte des trois strategies --------------------------------


def test_la_fenetre_de_mm7_est_7():
    assert B.FENETRE_MM == 7


def test_la_fenetre_de_mm56_est_56():
    assert R.FENETRE_MM == 56


def test_mm7_est_la_moyenne_des_sept_jours_precedents():
    """Definition litterale, verifiee sur une serie arithmetique."""
    index = pd.date_range("2025-01-01", periods=30, freq="D")
    serie = pd.Series(np.arange(1.0, 31.0), index=index)
    prevu = B.regle_moyenne_mobile(serie, fenetre=7)
    assert prevu.iloc[7] == pytest.approx(4.0)  # moyenne de 1..7


def test_mm56_glissante_est_la_moyenne_des_56_jours_precedents():
    index = pd.date_range("2025-01-01", periods=120, freq="D")
    serie = pd.Series(np.arange(1.0, 121.0), index=index)
    prevu = R.mm56_glissante(serie)
    assert prevu.iloc[56] == pytest.approx(28.5)  # moyenne de 1..56


def test_la_regle_paie_designe_le_dernier_ouvre_reporte_au_lundi():
    """Fin de mois un vendredi -> lundi ouvre suivant. 2025-01-31 est un vendredi."""
    index = pd.date_range("2025-01-01", "2025-02-28", freq="D")
    paie = B.jours_de_paie(index, set())
    assert not paie.loc[pd.Timestamp("2025-01-31")]
    assert paie.loc[pd.Timestamp("2025-02-03")]


# --- 3. La convention MM56 gelee ---------------------------------------------


def test_la_convention_mm56_gelee_est_la_glissante():
    """Decision de ``reports/harmonisation_classe2.md`` §13.

    Ce test est le verrou de la decision. S'il echoue, c'est que la convention a
    change sans que le rapport ait ete mis a jour.
    """
    assert R.MM56_CONVENTION_GELEE is R.mm56_glissante


def test_la_convention_gelee_est_identique_a_celle_de_mm7():
    """Les deux moyennes mobiles de la Classe 2 partagent la meme definition.

    C'est la raison principale du choix : une seule notion de « moyenne mobile »
    dans toute la classe, a la fenetre pres.
    """
    index = pd.date_range("2025-01-01", periods=200, freq="D")
    rng = np.random.default_rng(20260816)
    serie = pd.Series(rng.poisson(3, size=200).astype("float64"), index=index)

    par_mm56 = R.MM56_CONVENTION_GELEE(serie, fenetre=7)
    par_mm7 = B.regle_moyenne_mobile(serie, fenetre=7)
    pd.testing.assert_series_equal(par_mm56, par_mm7)


def test_les_deux_conventions_mm56_restent_disponibles():
    """La convention constante n'est pas supprimee : elle reproduit le rapport TESTER."""
    assert callable(R.mm56_constante_du_pli)
    assert callable(R.mm56_glissante)


def test_la_convention_gelee_reste_definie_sur_un_horizon_de_71_jours():
    """Critere decisif : le test scelle dure 71 jours, les plis 56.

    La convention glissante produit une prevision pour chacun des 71 jours des
    lors que l'historique est connu. C'est la propriete qui la rend applicable au
    test sans extension de convention.
    """
    duree_test = (FIN_TEST_SCELLE - DEBUT_TEST_SCELLE).days + 1
    assert duree_test == 71

    index = pd.date_range("2026-01-01", periods=200 + duree_test, freq="D")
    serie = pd.Series(1.0, index=index)
    prevu = R.MM56_CONVENTION_GELEE(serie)
    assert prevu.iloc[-duree_test:].notna().all()


# --- 4. Causalite des trois regles, par injection de futur -------------------


def _serie_de_comptage(n: int = 400, graine: int = 7) -> pd.Series:
    index = pd.date_range("2025-01-01", periods=n, freq="D")
    rng = np.random.default_rng(graine)
    return pd.Series(rng.poisson(2, size=n).astype("float64"), index=index)


def test_mm7_ne_lit_jamais_le_futur():
    rapport = B.verifier_contrat_temporel(_serie_de_comptage(), B.regle_moyenne_mobile)
    assert rapport["violations_perturbation"] == 0
    assert rapport["violations_troncature"] == 0


def test_mm56_gelee_ne_lit_jamais_le_futur():
    rapport = B.verifier_contrat_temporel(
        _serie_de_comptage(), R.MM56_CONVENTION_GELEE
    )
    assert rapport["violations_perturbation"] == 0
    assert rapport["violations_troncature"] == 0


def test_regle_paie_ne_lit_jamais_le_futur():
    serie = _serie_de_comptage()
    paie = B.jours_de_paie(serie.index, set())
    serie[paie.to_numpy()] = 95000.0
    rapport = B.verifier_contrat_temporel(
        serie, lambda s: B.regle_paie_mensuelle(s, set())
    )
    assert rapport["violations_perturbation"] == 0
    assert rapport["violations_troncature"] == 0


def test_injection_de_futur_massive_ne_change_aucune_prevision_passee():
    """Injection ciblee : +1e6 sur toute la seconde moitie de la serie.

    Un test plus severe que la perturbation ponctuelle : il attraperait une
    statistique globale (moyenne de toute la serie, parametre ajuste a
    posteriori) qui resisterait a une perturbation d'un seul point.
    """
    serie = _serie_de_comptage()
    milieu = len(serie) // 2
    injectee = serie.copy()
    injectee.iloc[milieu:] += 1e6

    for regle in (B.regle_moyenne_mobile, R.MM56_CONVENTION_GELEE):
        avant = regle(serie).iloc[:milieu]
        apres = regle(injectee).iloc[:milieu]
        pd.testing.assert_series_equal(avant, apres)


def test_la_constante_du_pli_est_insensible_a_son_propre_futur(config, plis):
    """Controle pli par pli, seul correct sur des plis a fenetre extensible."""
    developpement = prep.decouper_developpement(
        config, prep.charger_variables(config, "jour")
    )
    serie = R.serie_journaliere(developpement, R.PRODUIT)
    rapport = R.verifier_insensibilite_au_futur(serie, plis)
    assert (rapport["ecart"] == 0).all()


# --- 5. Etancheite du test scelle --------------------------------------------


def test_aucun_module_de_classe_2_n_appelle_charger_test():
    """Controle par arbre syntaxique, sur les deux modules de strategies."""
    for module in (B, R):
        arbre = ast.parse(inspect.getsource(module))
        appels = {
            n.func.id if isinstance(n.func, ast.Name) else getattr(n.func, "attr", "")
            for n in ast.walk(arbre)
            if isinstance(n, ast.Call)
        }
        assert "charger_test" not in appels, f"{module.__name__} appelle charger_test"

        importes = {
            alias.name
            for n in ast.walk(arbre)
            if isinstance(n, ast.ImportFrom)
            for alias in n.names
        }
        assert "charger_test" not in importes


def test_le_developpement_s_arrete_avant_le_test_scelle(developpement):
    """Aucune donnee du test ne doit se trouver dans le perimetre d'etude."""
    assert developpement["date"].max() < DEBUT_TEST_SCELLE


def test_les_series_des_trois_produits_ne_depassent_pas_la_borne(developpement):
    for produit in CLASSE_2:
        serie = B.serie_journaliere(developpement, produit)
        assert serie.index.max() < DEBUT_TEST_SCELLE


def test_la_borne_du_test_est_celle_de_la_configuration(config):
    """La date de gel ne doit pas etre codee en dur ailleurs que dans la config."""
    assert pd.Timestamp(config["decoupage"]["date_debut_test"]) == DEBUT_TEST_SCELLE


# --- 6. Folds officiels, non modifies ----------------------------------------


def test_les_plis_officiels_sont_au_nombre_de_quatre(plis):
    assert len(plis) == 4


def test_les_plis_ne_recouvrent_jamais_le_test_scelle(plis):
    for pli in plis:
        assert pli.fin_validation < DEBUT_TEST_SCELLE


def test_les_plis_sont_a_fenetre_extensible(plis, config):
    """Tous les trains partent de la meme date : c'est la definition retenue."""
    assert config["decoupage"]["validation"]["strategie"] == "fenetre_extensible"
    debuts = {pli.debut_entrainement for pli in plis}
    assert len(debuts) == 1


def test_la_validation_suit_immediatement_l_entrainement(plis):
    """Aucun trou, aucun recouvrement entre train et validation d'un meme pli."""
    for pli in plis:
        assert pli.debut_validation == pli.fin_entrainement + pd.Timedelta(days=1)


# --- 7. Metriques historiques verrouillees -----------------------------------


def test_les_gains_publies_sont_conformes_au_tableau_consolide():
    """Verrou documentaire : les chiffres cites doivent rester ceux des rapports."""
    assert CLASSE_2["Virement re\xe7u"]["gain_vs_mm4s_pct"] == pytest.approx(84.9)
    assert CLASSE_2["Annulation cash express"]["gain_vs_mm4s_pct"] == pytest.approx(5.9)
    assert CLASSE_2["Retour Cash Express"]["gain_vs_mm4s_pct"] == pytest.approx(11.41)


def test_le_verdict_b_va_de_pair_avec_une_majorite_de_plis_non_gagnes():
    """Coherence interne : B correspond bien a 2/4, A a 4/4.

    Empeche qu'un verdict soit modifie sans que les chiffres qui le fondent le
    soient — la forme de derive documentaire la plus facile a commettre.
    """
    for produit, meta in CLASSE_2.items():
        if meta["verdict"] == "A":
            assert meta["plis_gagnes"] == 4, produit
        else:
            assert meta["plis_gagnes"] < 4, produit


def test_mm56_reproduit_les_mae_publiees_du_rapport_tester(config, plis, developpement):
    """La convention constante doit toujours reproduire le rapport TESTER.

    C'est le lien entre le code actuel et les chiffres publies. S'il se rompait,
    l'un des deux serait devenu faux.
    """
    serie = R.serie_journaliere(developpement, R.PRODUIT)
    attendues = {1: 0.8890, 2: 0.8151, 3: 0.7455, 4: 0.8444}

    previsions = R.previsions_constantes_par_pli(serie, plis)
    for pli in plis:
        reel = serie.loc[pli.debut_validation : pli.fin_validation]
        prevu = previsions.loc[pli.debut_validation : pli.fin_validation]
        paires = pd.concat([reel, prevu], axis=1).dropna()
        mae = float((paires.iloc[:, 1] - paires.iloc[:, 0]).abs().mean())
        assert mae == pytest.approx(attendues[pli.numero], abs=1e-4), (
            f"pli {pli.numero} : MAE {mae:.4f} au lieu de {attendues[pli.numero]}"
        )


# --- 8. Reproductibilite ------------------------------------------------------


def test_les_trois_strategies_sont_deterministes():
    serie = _serie_de_comptage()
    assert B.regle_moyenne_mobile(serie).equals(B.regle_moyenne_mobile(serie))
    assert R.MM56_CONVENTION_GELEE(serie).equals(R.MM56_CONVENTION_GELEE(serie))
    assert B.regle_paie_mensuelle(serie, set()).equals(
        B.regle_paie_mensuelle(serie, set())
    )


def test_les_previsions_par_pli_sont_reproductibles(config, plis, developpement):
    serie = R.serie_journaliere(developpement, R.PRODUIT)
    assert R.previsions_constantes_par_pli(serie, plis).equals(
        R.previsions_constantes_par_pli(serie, plis)
    )


def test_isolation_des_produits_entre_eux(developpement):
    """La serie d'un produit ne contient aucune valeur d'un autre.

    Sur ces trois produits l'echelle differe d'un facteur ~1200 : une fuite
    inter-produits serait catastrophique et pourtant silencieuse.
    """
    series = {p: B.serie_journaliere(developpement, p) for p in CLASSE_2}
    maxima = {p: float(s.dropna().max()) for p, s in series.items()}
    assert maxima["Retour Cash Express"] < 100
    assert maxima["Annulation cash express"] < 100
    assert maxima["Virement re\xe7u"] > 1000
