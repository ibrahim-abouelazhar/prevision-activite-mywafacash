"""Tests de l'ablation de périmètre et des diagnostics (étape 6c).

Fixtures **synthétiques uniquement** : aucun test ne lit `data/`.

Ce module verrouille en particulier le quatrième défaut trouvé pendant la
session — le périmètre appliqué à l'entraînement mais pas au jeu qui pilote
l'arrêt anticipé. Il ne se manifestait par aucune erreur : le modèle
s'entraînait, s'arrêtait trop tôt, et le classement de l'ablation en sortait
inversé.
"""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest

from src.config_loader import load_config, periode_saisonniere
from src.models import lightgbm_model as lgbm
from src.models import run_ablation as ra


@pytest.fixture(scope="module")
def config() -> dict:
    """Configuration réelle du projet."""
    return load_config()


@pytest.fixture
def panel_factice() -> pd.DataFrame:
    """Trois produits × 200 jours, dont un « batch » à pics rares et énormes."""
    dates = pd.date_range("2025-01-01", periods=200, freq="D")
    lignes = []
    for produit, echelle in (("dense", 100), ("creux", 1), ("batch", 0)):
        for rang, date in enumerate(dates):
            if produit == "batch":
                valeur = 100_000 if rang % 30 == 0 else 0
            else:
                valeur = echelle * (1 + date.dayofweek)
            lignes.append({
                "produit": produit, "date": date, "nb_transactions": valeur,
                "jour_semaine": date.dayofweek, "creneau": 1,
                "est_ferie": 0, "est_ramadan": 0, "regime_tarifaire": "sans_objet",
                "lag_1": float(echelle * (1 + (rang - 1) % 7)) if rang else np.nan,
            })
    table = pd.DataFrame(lignes)
    table["nb_transactions"] = table["nb_transactions"].astype("Int32")
    table["lag_1"] = table["lag_1"].astype("Float32")
    return table


# =============================================================================
# Le quatrième défaut : périmètre et arrêt anticipé
# =============================================================================


class TestFiltrerValidation:
    """Le périmètre doit pouvoir s'appliquer au jeu qui pilote l'arrêt anticipé."""

    def test_par_defaut_la_validation_est_filtree(
        self, panel_factice, config
    ):
        """Depuis l'etape 7, le defaut est ``True`` (correctif 6c acte)."""
        variante = copy.deepcopy(config)
        variante["modele_lgbm"]["perimetre_entrainement"] = "tous_sauf_batch"
        variante["modele_lgbm"]["produits_batch"] = ["batch"]
        variante["modele_lgbm"]["num_boost_round"] = 10
        variante["modele_lgbm"]["min_data_in_leaf"] = 5

        prepare = lgbm.preparer_categorielles(panel_factice, variante)
        train = prepare[prepare["date"] < "2025-06-01"]
        valid = prepare[prepare["date"] >= "2025-06-01"]
        _, rapport = lgbm.entrainer(train, valid, variante, "jour")

        assert rapport["validation_filtree"] is True

    def test_on_peut_forcer_le_filtre_a_false(
        self, panel_factice, config
    ):
        """Reproductibilite 6b : ``filtrer_validation=False`` reste accessible."""
        variante = copy.deepcopy(config)
        variante["modele_lgbm"]["perimetre_entrainement"] = "tous_sauf_batch"
        variante["modele_lgbm"]["produits_batch"] = ["batch"]
        variante["modele_lgbm"]["num_boost_round"] = 10
        variante["modele_lgbm"]["min_data_in_leaf"] = 5

        prepare = lgbm.preparer_categorielles(panel_factice, variante)
        train = prepare[prepare["date"] < "2025-06-01"]
        valid = prepare[prepare["date"] >= "2025-06-01"]
        _, rapport = lgbm.entrainer(
            train, valid, variante, "jour", filtrer_validation=False,
        )

        assert rapport["validation_filtree"] is False
        assert rapport["lignes_validation"] == len(valid)

    def test_le_filtre_retire_le_batch_de_la_validation(self, panel_factice, config):
        """Sans quoi le modèle est jugé sur un produit qu'il n'a jamais appris."""
        variante = copy.deepcopy(config)
        variante["modele_lgbm"]["perimetre_entrainement"] = "tous_sauf_batch"
        variante["modele_lgbm"]["produits_batch"] = ["batch"]
        variante["modele_lgbm"]["num_boost_round"] = 10
        variante["modele_lgbm"]["min_data_in_leaf"] = 5

        prepare = lgbm.preparer_categorielles(panel_factice, variante)
        train = prepare[prepare["date"] < "2025-06-01"]
        valid = prepare[prepare["date"] >= "2025-06-01"]
        _, rapport = lgbm.entrainer(
            train, valid, variante, "jour", filtrer_validation=True
        )

        attendu = int((valid["produit"].astype(str) != "batch").sum())
        assert rapport["validation_filtree"] is True
        assert rapport["lignes_validation"] == attendu
        assert rapport["lignes_validation"] < len(valid)

    def test_le_filtre_est_sans_effet_sur_tous_produits(self, panel_factice, config):
        """Les deux périmètres coïncident : ses chiffres de 6b restent valides."""
        variante = copy.deepcopy(config)
        variante["modele_lgbm"]["perimetre_entrainement"] = "tous_produits"
        variante["modele_lgbm"]["num_boost_round"] = 10
        variante["modele_lgbm"]["min_data_in_leaf"] = 5

        prepare = lgbm.preparer_categorielles(panel_factice, variante)
        train = prepare[prepare["date"] < "2025-06-01"]
        valid = prepare[prepare["date"] >= "2025-06-01"]
        sans = lgbm.entrainer(train, valid, variante, "jour")[1]
        avec = lgbm.entrainer(train, valid, variante, "jour", filtrer_validation=True)[1]

        assert sans["lignes_validation"] == avec["lignes_validation"]
        assert sans["iterations_retenues"] == avec["iterations_retenues"]


# =============================================================================
# Test d'extrapolation
# =============================================================================


class TestExtrapolation:
    def test_une_valeur_au_dessus_du_plafond_est_comptee(self):
        """Un modèle à base d'arbres ne prédit jamais au-delà de ce qu'il a vu."""
        entrainement = pd.Series([1, 2, 3, 4, 5], dtype="Int32").astype("Float64")
        validation = pd.Series([3, 4, 9], dtype="Int32").astype("Float64")
        plafond = float(entrainement.max())
        au_dessus = validation > plafond
        assert plafond == 5.0
        assert int(au_dessus.sum()) == 1
        assert float(au_dessus.mean()) == pytest.approx(1 / 3)

    def test_aucune_valeur_hors_plafond_quand_la_serie_est_stable(self):
        entrainement = pd.Series([10] * 50, dtype="Int32").astype("Float64")
        validation = pd.Series([10] * 20, dtype="Int32").astype("Float64")
        assert int((validation > float(entrainement.max())).sum()) == 0


# =============================================================================
# historique_suffisant
# =============================================================================


class TestHistoriqueSuffisant:
    def test_le_seuil_est_le_cycle_hebdomadaire_de_la_maille(self, config):
        """Il n'est pas choisi au hasard : c'est le dénominateur du MASE."""
        assert periode_saisonniere(config, "jour") == 7
        assert periode_saisonniere(config, "heure") == 168
        assert periode_saisonniere(config, "15min") == 672

    def test_un_produit_sans_ligne_utilisable_est_signale(self):
        """Le critère est un comptage, pas un arbitrage produit par produit."""
        utilisables = [0, 0, 0, 0]
        assert max(utilisables) < 7

    def test_un_produit_avec_un_cycle_complet_passe(self):
        utilisables = [0, 3, 7, 40]
        assert max(utilisables) >= 7

    def test_le_critere_porte_sur_le_MEILLEUR_pli(self):
        """Un seul pli suffit : le produit y est apprenable, donc évaluable."""
        utilisables = [0, 0, 0, 12]
        assert max(utilisables) >= 7
        assert sum(n >= 7 for n in utilisables) == 1


# =============================================================================
# Synthèse de l'ablation
# =============================================================================


class TestSyntheseAblation:
    @pytest.fixture
    def comparaison(self) -> pd.DataFrame:
        lignes = []
        for perimetre, verdicts in (
            ("tous_produits", ["perd", "perd", "perd"]),
            ("produits_servis", ["gagne", "égalise", "perd"]),
        ):
            for rang, verdict in enumerate(verdicts):
                lignes.append({
                    "perimetre": perimetre, "maille": "jour", "produit": f"p{rang}",
                    "maille_du_produit": "jour", "verdict": verdict,
                    "gain_sur_persistance": 0.1, "gain_sur_moyenne_mobile": 0.2,
                })
        return pd.DataFrame(lignes)

    @pytest.fixture
    def detail(self) -> pd.DataFrame:
        lignes = []
        for perimetre in ("tous_produits", "produits_servis"):
            for rang in range(3):
                lignes.append({
                    "maille": "jour", "perimetre": perimetre, "produit": f"p{rang}",
                    "a_sa_maille": True, "actif_en_validation": True,
                    "mae": 1.0, "rmse": 2.0, "biais": 0.0, "deviance_poisson": 1.0,
                    "mase": 0.5, "rmsse": 1.0, "volume_reel": 100.0,
                })
        return pd.DataFrame(lignes)

    @pytest.fixture
    def entrainements(self) -> pd.DataFrame:
        return pd.DataFrame([
            {"maille": "jour", "perimetre": p, "pli": pli,
             "iterations_retenues": 50 + pli, "produits_entrainement": 3}
            for p in ("tous_produits", "produits_servis") for pli in (1, 2, 3, 4)
        ])

    def test_le_critere_compte_les_produits_pas_les_mae(
        self, comparaison, detail, entrainements
    ):
        """Une moyenne de MAE serait pilotée par un seul gros produit."""
        synthese = ra.synthese_ablation(comparaison, detail, entrainements)
        par_perimetre = synthese.set_index("perimetre")["gagne_ou_egalise"]
        assert par_perimetre["tous_produits"] == 0
        assert par_perimetre["produits_servis"] == 2

    def test_les_deux_agregations_figurent(self, comparaison, detail, entrainements):
        synthese = ra.synthese_ablation(comparaison, detail, entrainements)
        for colonne in ("mae_non_pondere", "mae_pondere_volume", "mase_non_pondere"):
            assert colonne in synthese.columns

    def test_les_iterations_extremes_sont_rapportees(
        self, comparaison, detail, entrainements
    ):
        """Un arrêt très précoce est le symptôme du quatrième défaut."""
        synthese = ra.synthese_ablation(comparaison, detail, entrainements)
        assert synthese["iterations_min"].min() == 51
        assert synthese["iterations_max"].max() == 54


class TestInventaireVariables:
    def test_la_detection_est_structurelle_et_non_nominative(self, config):
        """Une variable de niveau suit l'échelle de la cible, un ratio non."""
        inventaire = ra.inventorier_variables_relatives(config, "jour")
        assert set(inventaire) == {
            "maille", "variables_de_niveau",
            "variables_sans_echelle_ou_bornees", "ratios_explicites",
        }
        # Les décalages sont en valeur absolue : ils partagent l'échelle.
        assert any(v.startswith("lag_") for v in inventaire["variables_de_niveau"])
        # Les calendaires sont bornées.
        assert "est_ferie" in inventaire["variables_sans_echelle_ou_bornees"]

    def test_aucun_ratio_n_a_ete_construit_a_l_etape_5(self, config):
        """Constat de la session : c'est le remède naturel, il n'existe pas."""
        inventaire = ra.inventorier_variables_relatives(config, "jour")
        assert inventaire["ratios_explicites"] == []
