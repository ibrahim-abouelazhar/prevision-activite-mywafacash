"""Tests du sous-groupe B de la CLASSE 1 (« Paiement Commercant »).

Ne pas confondre avec ``tests/test_subgroup_B.py``, qui teste les regles de la
CLASSE 2 (``Virement recu``, ``Annulation cash express``). Les deux fichiers
coexistent volontairement : le present module verifie en outre, par assertion,
que les produits de Classe 2 ne peuvent pas entrer dans ce perimetre.

Les tests marques « injection de faute » construisent deliberement une strategie
incorrecte et exigent que le controle correspondant la rejette : un controle
anti-fuite qui ne sait rien refuser ne prouve rien.
"""

from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
import pytest

from src.models import data_preparation as prep
from src.models import validate_subgroup_B_classe1 as sgb


# --- Fixtures -----------------------------------------------------------------


@pytest.fixture(scope="module")
def config():
    from src.config_loader import load_config

    return load_config()


@pytest.fixture(scope="module")
def developpement(config):
    """Jeu journalier restreint au developpement. ``charger_test`` jamais appele."""
    return prep.decouper_developpement(config, prep.charger_variables(config, "jour"))


@pytest.fixture(scope="module")
def series(developpement):
    return {
        nom: sgb.serie_journaliere(developpement, nom)
        for nom in sgb.PRODUITS_B_CLASSE1.values()
    }


@pytest.fixture(scope="module")
def resultats(developpement, config):
    return sgb.backtester(developpement, config)


# --- 1. Identification des produits -------------------------------------------


def test_deux_produits_exactement():
    assert len(sgb.PRODUITS_B_CLASSE1) == 2


def test_noms_exacts_des_produits():
    assert set(sgb.PRODUITS_B_CLASSE1.values()) == {
        "Paiement Commer\xe7ant emission",
        "Paiement commer\xe7ant r\xe9ception",
    }


def test_les_deux_produits_existent_dans_les_donnees(developpement):
    presents = set(developpement["produit"].unique())
    for produit in sgb.PRODUITS_B_CLASSE1.values():
        assert produit in presents, f"{produit!r} absent du jeu journalier"


def test_maille_declaree_jour_dans_la_configuration(config):
    par_produit = config["maille_prevision"]["par_produit"]
    for produit in sgb.PRODUITS_B_CLASSE1.values():
        assert par_produit[produit] == "jour"


# --- 2. Exclusion explicite de la Classe 2 ------------------------------------


def test_aucun_produit_de_classe_2_dans_le_perimetre():
    assert not (set(sgb.PRODUITS_B_CLASSE1.values()) & set(sgb.PRODUITS_CLASSE_2))


@pytest.mark.parametrize("intrus", sgb.PRODUITS_CLASSE_2)
def test_perimetre_refuse_les_produits_de_classe_2(intrus):
    """Injection de faute : un produit de Classe 2 doit faire echouer le garde-fou."""
    with pytest.raises(ValueError, match="CLASSE 2"):
        sgb.verifier_perimetre(list(sgb.PRODUITS_B_CLASSE1.values()) + [intrus])


def test_perimetre_accepte_les_deux_vrais_produits():
    sgb.verifier_perimetre(list(sgb.PRODUITS_B_CLASSE1.values()))


def test_perimetre_refuse_un_perimetre_incomplet():
    with pytest.raises(ValueError, match="Perimetre attendu"):
        sgb.verifier_perimetre(["Paiement Commer\xe7ant emission"])


def test_les_resultats_ne_portent_que_sur_les_deux_produits(resultats):
    assert set(resultats["produit"].unique()) == set(sgb.PRODUITS_B_CLASSE1.values())


# --- 3. Dates de developpement et test scelle ---------------------------------


def test_developpement_s_arrete_avant_le_test(developpement, config):
    assert sgb.verifier_test_ferme(developpement, config)
    assert developpement["date"].max() == pd.Timestamp("2026-05-17")


def test_frontiere_du_test_inchangee(config):
    assert config["decoupage"]["date_debut_test"] == "2026-05-18"


def test_le_module_n_importe_pas_charger_test():
    source = inspect.getsource(sgb)
    assert "charger_test" not in source


def test_aucune_donnee_posterieure_au_test_dans_les_series(series):
    for serie in series.values():
        assert serie.index.max() < pd.Timestamp("2026-05-18")


# --- 4. Grille temporelle ------------------------------------------------------


def test_grille_journaliere_complete_sans_trou_ni_doublon(series):
    for nom, serie in series.items():
        controle = sgb.verifier_grille(serie)
        assert controle["n_dates_manquantes"] == 0, nom
        assert controle["index_monotone"] and controle["index_unique"], nom


def test_grille_reindexee_meme_si_des_dates_manquent():
    """Une date absente doit devenir ``NaN``, jamais 0."""
    brut = pd.DataFrame(
        {
            "produit": ["X"] * 3,
            "date": pd.to_datetime(["2025-01-01", "2025-01-02", "2025-01-04"]),
            "nb_transactions": [1.0, 2.0, 4.0],
        }
    )
    serie = sgb.serie_journaliere(brut, "X")
    assert len(serie) == 4
    assert pd.isna(serie.loc[pd.Timestamp("2025-01-03")])


def test_produit_absent_leve_une_erreur(developpement):
    with pytest.raises(KeyError):
        sgb.serie_journaliere(developpement, "produit inexistant")


# --- 5. Plis officiels ---------------------------------------------------------


def test_plis_officiels_inchanges(developpement, config):
    plis = prep.generer_plis(config, developpement)
    assert len(plis) == 4
    assert [(p.debut_validation.date().isoformat(), p.fin_validation.date().isoformat()) for p in plis] == [
        ("2025-10-06", "2025-11-30"),
        ("2025-12-01", "2026-01-25"),
        ("2026-01-26", "2026-03-22"),
        ("2026-03-23", "2026-05-17"),
    ]


def test_backtest_couvre_les_quatre_plis(resultats):
    assert sorted(resultats["pli"].unique()) == [1, 2, 3, 4]


def test_toutes_les_baselines_officielles_sont_evaluees(resultats, config):
    for nom in config["baselines"]["liste"]:
        assert nom in set(resultats["strategie"].unique()), nom


# --- 6. Causalite et anti-fuite ------------------------------------------------


@pytest.mark.parametrize("strategie", ["zero_marque", "moyenne_mobile_4s", "persistance"])
def test_insensibilite_au_futur(series, strategie):
    def calculer(serie):
        return sgb.toutes_strategies(serie)[strategie]

    for nom, serie in series.items():
        rapport = sgb.verifier_insensibilite_au_futur(serie, calculer)
        assert rapport["testes"] > 0
        assert rapport["conforme"], f"{nom} / {strategie} : {rapport}"


@pytest.mark.parametrize("strategie", ["zero_marque", "moyenne_mobile_4s", "lissage_exponentiel"])
def test_troncature_ne_change_pas_le_prefixe(series, strategie):
    def calculer(serie):
        return sgb.toutes_strategies(serie)[strategie]

    for nom, serie in series.items():
        assert sgb.verifier_troncature(serie, calculer), f"{nom} / {strategie}"


def test_injection_de_faute_le_controle_de_futur_rejette_une_strategie_fuyante(series):
    """Injection de faute : une strategie qui lit ``t+1`` doit etre detectee."""
    serie = next(iter(series.values()))

    def fuyante(s):
        return s.shift(-1)  # lit le futur

    rapport = sgb.verifier_insensibilite_au_futur(serie, fuyante)
    assert not rapport["conforme"], "le controle n'a pas detecte une fuite evidente"


def test_injection_de_faute_le_controle_de_futur_rejette_une_moyenne_non_causale(series):
    """Injection de faute : ``rolling`` **sans** ``shift`` inclut la periode courante.

    Nuance de methode, et c'est le piege : perturber ``t+1`` ne suffit **pas** a
    detecter cette faute — une fenetre ``[t-27, t]`` ignore ``t+1`` et le
    controle d'insensibilite au futur la declare conforme. Il faut perturber
    ``t`` lui-meme. Le controle est donc rejoue avec un decalage de perturbation
    nul, ce qui est exactement la definition de la causalite a l'horizon t+1 :
    la prevision de ``t`` ne doit pas dependre de l'observation de ``t``.
    """
    serie = next(iter(series.values()))

    def perturber_a_t(fonction, position):
        perturbee = serie.copy()
        perturbee.iloc[position] = perturbee.iloc[position] + 500.0
        return np.allclose(
            fonction(serie).iloc[: position + 1].fillna(-1.0).to_numpy(),
            fonction(perturbee).iloc[: position + 1].fillna(-1.0).to_numpy(),
        )

    position = len(serie) // 2

    def non_causale(s):
        return s.rolling(28, min_periods=1).mean()

    assert not perturber_a_t(non_causale, position), (
        "une moyenne mobile sans shift doit reagir a l'observation de t"
    )
    # La strategie retenue et la baseline metier, elles, resistent au meme test.
    for nom in ("zero_marque", "moyenne_mobile_4s"):
        assert perturber_a_t(lambda s, n=nom: sgb.toutes_strategies(s)[n], position), nom


def test_isolation_produit(developpement):
    for produit in sgb.PRODUITS_B_CLASSE1.values():
        assert sgb.verifier_isolation_produit(developpement, produit, "retrait")


def test_frontiere_premiere_date(series):
    """A la premiere date, une moyenne mobile causale n'a aucun passe : ``NaN``."""
    for serie in series.values():
        strategies = sgb.toutes_strategies(serie)
        assert pd.isna(strategies["moyenne_mobile_4s"].iloc[0])
        assert pd.isna(strategies["persistance"].iloc[0])
        assert strategies["zero_marque"].iloc[0] == 0.0


# --- 7. Strategie retenue ------------------------------------------------------


def test_zero_marque_est_identiquement_nul(series):
    for serie in series.values():
        prevision = sgb.strategie_zero_marque(serie)
        assert (prevision == 0.0).all()
        assert prevision.index.equals(serie.index)


def test_zero_marque_coincide_numeriquement_avec_la_baseline_zero(resultats):
    """La regle vaut la baseline ``zero`` en nombres ; elle en differe par le statut."""
    for (produit, pli), groupe in resultats.groupby(["produit", "pli"]):
        table = groupe.set_index("strategie")
        assert table.loc["zero_marque", "mae"] == pytest.approx(table.loc["zero", "mae"])
        assert table.loc["zero_marque", "biais"] == pytest.approx(table.loc["zero", "biais"])


def test_reproductibilite_du_backtest(developpement, config):
    a = sgb.backtester(developpement, config)
    b = sgb.backtester(developpement, config)
    pd.testing.assert_frame_equal(a, b)


# --- 8. Faits qui fondent le verdict ------------------------------------------


def test_les_deux_libelles_portent_la_meme_serie(series):
    a, b = (series[nom] for nom in sgb.PRODUITS_B_CLASSE1.values())
    identite = sgb.comparer_identite(a, b)
    assert identite["n_differentes"] == 0
    assert identite["ecart_absolu_max"] == 0.0
    assert identite["na_alignes"]


def test_la_serie_est_eteinte_en_fin_de_developpement(series):
    for nom, serie in series.items():
        assert sgb.longueur_queue_nulle(serie) >= 90, nom


def test_le_dernier_pli_a_un_volume_reel_nul(resultats):
    dernier = resultats[resultats["pli"] == 4]
    assert dernier["volume_reel"].abs().max() == 0.0


def test_les_quatre_plis_commencent_apres_la_rupture(developpement, config):
    plis = prep.generer_plis(config, developpement)
    for pli in plis:
        assert pli.debut_validation >= sgb.DATE_RUPTURE - pd.Timedelta(days=15)


def test_le_regime_actif_precede_bien_la_rupture(series):
    for serie in series.values():
        regimes = sgb.segmenter_par_regime(serie)
        assert regimes["actif"].mean() > 10 * regimes["eteint"].mean()


def test_metriques_officielles_toutes_presentes(resultats):
    for colonne in ["mae", "rmse", "biais", "mase", "rmsse", "deviance_poisson"]:
        assert colonne in resultats.columns


# --- 9. Le pipeline ML principal n'est pas touche -----------------------------


def test_le_module_n_entraine_aucun_modele():
    source = inspect.getsource(sgb)
    for interdit in ["lightgbm", "LGBM", "xgboost", "catboost", "optuna", "fit("]:
        assert interdit not in source, f"{interdit!r} present dans le module"


def test_le_module_ne_modifie_pas_la_configuration(config):
    avant = dict(config["maille_prevision"]["par_produit"])
    df = prep.charger_variables(config, "jour")
    sgb.backtester(prep.decouper_developpement(config, df), config)
    assert dict(config["maille_prevision"]["par_produit"]) == avant


def test_perimetre_du_modele_15min_ne_contient_pas_ces_produits(config):
    """Les deux produits sont declares ``jour`` : ils sont hors du modele A."""
    par_produit = config["maille_prevision"]["par_produit"]
    for produit in sgb.PRODUITS_B_CLASSE1.values():
        assert par_produit.get(produit) != "15min"
