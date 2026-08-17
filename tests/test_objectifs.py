"""Tests de la comparaison des fonctions objectif (etape 8.5).

Ce que ces tests gardent :

1. **Seul l'objectif change.** Si une variante modifiait un hyperparametre, le
   perimetre ou les variables, l'ecart mesure ne serait plus attribuable a la
   loi. C'est l'exigence centrale de l'experience.
2. **L'arret anticipe est unifie.** LightGBM change de metrique d'arret avec
   l'objectif ; sans `metric: l1`, deux choses varieraient a la fois.
3. **Le domaine de `tweedie_variance_power` est respecte.** LightGBM exige
   1.0 <= p < 2.0 et leve au-dela.
4. **Le signe du delta.** Negatif doit signifier « Tweedie fait mieux ».
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config_loader import load_config
from src.models import lightgbm_model as lgbm
from src.models import run_objectifs as ro


@pytest.fixture(scope="module")
def config() -> dict:
    return load_config()


class TestVariantes:
    def test_les_cinq_variantes_sont_produites(self):
        variantes = ro.variantes_objectif()
        assert list(variantes) == [
            "poisson", "tweedie_1.1", "tweedie_1.3", "tweedie_1.5", "tweedie_1.7",
        ]

    def test_poisson_est_la_reference(self):
        assert ro.REFERENCE == "poisson"
        assert ro.variantes_objectif()[ro.REFERENCE]["objective"] == "poisson"

    def test_les_puissances_sont_dans_le_domaine_lightgbm(self):
        """LightGBM exige 1.0 <= p < 2.0 et refuse p = 2.0.

        A p = 2 la loi devient Gamma, sans masse en zero : inadaptee a des
        comptages dont une large part vaut zero.
        """
        for p in ro.PUISSANCES_TWEEDIE:
            assert 1.0 <= p < 2.0

    def test_chaque_variante_tweedie_porte_sa_puissance(self):
        for nom, parametres in ro.variantes_objectif().items():
            if nom == ro.REFERENCE:
                assert "tweedie_variance_power" not in parametres
            else:
                assert parametres["objective"] == "tweedie"
                assert parametres["tweedie_variance_power"] == float(nom.split("_")[1])


class TestIsolationDeLObjectif:
    """L'exigence centrale : seul l'objectif change."""

    def test_les_hyperparametres_sont_identiques_partout(self, config):
        base = lgbm.parametres_lgbm(config, "15min")
        pilotage = {"objective", "tweedie_variance_power", "metric"}
        for parametres in ro.variantes_objectif().values():
            for arret_l1 in (True, False):
                variante = ro.config_objectif(config, parametres, arret_l1)
                effectifs = lgbm.parametres_lgbm(variante, "15min")
                for cle, valeur in base.items():
                    if cle in pilotage:
                        continue
                    assert effectifs[cle] == valeur, (
                        f"{cle} a change : {valeur} -> {effectifs[cle]}"
                    )

    def test_le_perimetre_et_les_variables_ne_bougent_pas(self, config):
        for parametres in ro.variantes_objectif().values():
            variante = ro.config_objectif(config, parametres, arret_l1=True)
            assert (
                variante["modele_lgbm"]["colonnes_exclues"]
                == config["modele_lgbm"]["colonnes_exclues"]
            )
            assert (
                variante["modele_lgbm"]["perimetre_entrainement"]
                == config["modele_lgbm"]["perimetre_entrainement"]
            )

    def test_les_cycliques_restent_dans_le_jeu(self, config):
        """D-020 se tranche separement : les melanger rendrait les deux effets
        inattribuables."""
        variante = ro.config_objectif(
            config, {"objective": "tweedie", "tweedie_variance_power": 1.5},
            arret_l1=True,
        )
        exclues = set(variante["modele_lgbm"]["colonnes_exclues"])
        for cyclique in ("creneau_sin", "creneau_cos",
                         "jour_semaine_sin", "jour_semaine_cos"):
            assert cyclique not in exclues

    def test_la_config_source_reste_intacte(self, config):
        avant = config["modele_lgbm"]["objective"]
        ro.config_objectif(config, {"objective": "tweedie"}, arret_l1=True)
        assert config["modele_lgbm"]["objective"] == avant
        assert "metric" not in config["modele_lgbm"]


class TestArretAnticipe:
    def test_le_protocole_l1_impose_la_metrique(self, config):
        for parametres in ro.variantes_objectif().values():
            variante = ro.config_objectif(config, parametres, arret_l1=True)
            assert lgbm.parametres_lgbm(variante, "15min")["metric"] == "l1"

    def test_le_protocole_natif_ne_declare_aucune_metrique(self, config):
        for parametres in ro.variantes_objectif().values():
            variante = ro.config_objectif(config, parametres, arret_l1=False)
            assert "metric" not in lgbm.parametres_lgbm(variante, "15min")

    def test_lightgbm_change_de_metrique_avec_l_objectif(self):
        """La justification du protocole `l1`, verifiee sur LightGBM lui-meme.

        Sans `metric`, l'arret de `poisson` est juge sur la deviance de Poisson
        et celui de `tweedie` sur la deviance de Tweedie : deux choses
        varieraient a la fois.
        """
        import lightgbm as lgb

        rng = np.random.default_rng(0)
        X = rng.random((600, 3))
        y = rng.poisson(2, 600).astype(float)
        train = lgb.Dataset(X[:400], label=y[:400])
        valid = lgb.Dataset(X[400:], label=y[400:], reference=train)

        metriques = {}
        for nom, parametres in (
            ("poisson", {"objective": "poisson"}),
            ("tweedie", {"objective": "tweedie", "tweedie_variance_power": 1.5}),
        ):
            evaluations: dict = {}
            lgb.train(
                {**parametres, "verbosity": -1, "num_leaves": 5},
                train, num_boost_round=10,
                valid_sets=[valid], valid_names=["validation"],
                callbacks=[lgb.record_evaluation(evaluations)],
            )
            metriques[nom] = list(evaluations["validation"])

        assert metriques["poisson"] != metriques["tweedie"]

    def test_la_metrique_l1_unifie_les_deux_objectifs(self):
        """Contre-epreuve : avec `metric: l1`, la regle d'arret est la meme."""
        import lightgbm as lgb

        rng = np.random.default_rng(0)
        X = rng.random((600, 3))
        y = rng.poisson(2, 600).astype(float)
        train = lgb.Dataset(X[:400], label=y[:400])
        valid = lgb.Dataset(X[400:], label=y[400:], reference=train)

        metriques = {}
        for nom, parametres in (
            ("poisson", {"objective": "poisson"}),
            ("tweedie", {"objective": "tweedie", "tweedie_variance_power": 1.5}),
        ):
            evaluations: dict = {}
            lgb.train(
                {**parametres, "metric": "l1", "verbosity": -1, "num_leaves": 5},
                train, num_boost_round=10,
                valid_sets=[valid], valid_names=["validation"],
                callbacks=[lgb.record_evaluation(evaluations)],
            )
            metriques[nom] = list(evaluations["validation"])

        assert metriques["poisson"] == metriques["tweedie"] == ["l1"]


class TestComparaison:
    @staticmethod
    def _detail(mae_par_pli: list[float], produit: str = "p") -> pd.DataFrame:
        n = len(mae_par_pli)
        return pd.DataFrame({
            "pli": range(1, n + 1),
            "produit": produit,
            "mae": mae_par_pli,
            "mase": mae_par_pli,
            "rmsse": mae_par_pli,
            "biais": [0.0] * n,
            "rmse": mae_par_pli,
            "deviance_poisson": mae_par_pli,
            "volume_reel": 100.0,
            "actif_en_validation": True,
            "a_sa_maille": True,
        })

    @staticmethod
    def _resultat(detail: pd.DataFrame) -> dict:
        return {
            "detail": detail,
            "entrainements": pd.DataFrame({
                "iterations_retenues": [100] * detail["pli"].nunique(),
            }),
            "duree_s": 1.0,
        }

    def test_un_delta_negatif_signifie_que_tweedie_gagne(self):
        """La convention de lecture de tout le rapport."""
        resultats = {
            "poisson": self._resultat(self._detail([2.0, 2.0, 2.0, 2.0])),
            "tweedie_1.5": self._resultat(self._detail([1.5, 1.5, 1.5, 1.5])),
        }
        synthese = ro.comparer_a_poisson(resultats, "15min", "l1").set_index("objectif")
        assert synthese.loc["tweedie_1.5", "delta_mae"] == pytest.approx(-0.5)
        assert synthese.loc["tweedie_1.5", "delta_mae_pct"] == pytest.approx(-25.0)
        assert synthese.loc["tweedie_1.5", "n_plis_ameliores"] == 4

    def test_poisson_est_a_zero_de_lui_meme(self):
        resultats = {
            "poisson": self._resultat(self._detail([2.0, 2.0, 2.0, 2.0])),
            "tweedie_1.1": self._resultat(self._detail([2.5, 2.5, 2.5, 2.5])),
        }
        synthese = ro.comparer_a_poisson(resultats, "15min", "l1").set_index("objectif")
        assert synthese.loc["poisson", "delta_mae"] == 0.0
        assert synthese.loc["tweedie_1.1", "delta_mae"] == pytest.approx(0.5)
        assert synthese.loc["tweedie_1.1", "n_plis_ameliores"] == 0

    def test_un_ecart_reproductible_est_concluant(self):
        """Dispersion appariee nulle : l'effet est parfaitement reproductible."""
        resultats = {
            "poisson": self._resultat(self._detail([1.0, 5.0, 2.0, 8.0])),
            "tweedie_1.5": self._resultat(self._detail([0.8, 4.8, 1.8, 7.8])),
        }
        synthese = ro.comparer_a_poisson(resultats, "15min", "l1").set_index("objectif")
        assert synthese.loc["tweedie_1.5", "ecart_type_apparie"] == pytest.approx(0.0, abs=1e-9)
        assert bool(synthese.loc["tweedie_1.5", "concluant"])

    def test_un_ecart_erratique_n_est_pas_concluant(self):
        resultats = {
            "poisson": self._resultat(self._detail([2.0, 2.0, 2.0, 2.0])),
            "tweedie_1.7": self._resultat(self._detail([1.0, 3.0, 1.0, 3.0])),
        }
        synthese = ro.comparer_a_poisson(resultats, "15min", "l1").set_index("objectif")
        assert synthese.loc["tweedie_1.7", "delta_mae"] == pytest.approx(0.0)
        assert not bool(synthese.loc["tweedie_1.7", "concluant"])

    def test_le_bilan_par_produit_compte_les_trois_cas(self):
        detail_poisson = pd.concat([
            self._detail([1.0] * 4, produit="ameliore"),
            self._detail([1.0] * 4, produit="egal"),
            self._detail([1.0] * 4, produit="degrade"),
        ], ignore_index=True)
        detail_tweedie = pd.concat([
            self._detail([0.5] * 4, produit="ameliore"),
            self._detail([1.0] * 4, produit="egal"),
            self._detail([1.5] * 4, produit="degrade"),
        ], ignore_index=True)
        resultats = {
            "poisson": self._resultat(detail_poisson),
            "tweedie_1.5": self._resultat(detail_tweedie),
        }
        par_produit = ro.bilan_par_produit(resultats, "15min", "l1")
        bilan = ro.compter_gagnants(par_produit).iloc[0]
        assert bilan["ameliore"] == 1
        assert bilan["egalise"] == 1
        assert bilan["degrade"] == 1

    def test_les_produits_inactifs_sortent_de_l_agregat(self):
        """D-026 : un produit sans activite entre avec une erreur triviale."""
        detail = pd.concat([
            self._detail([1.0] * 4, produit="actif"),
            self._detail([0.0] * 4, produit="inactif"),
        ], ignore_index=True)
        detail.loc[detail["produit"] == "inactif", "actif_en_validation"] = False
        assert ro.metriques_globales(detail)["mae"] == pytest.approx(1.0)
        assert set(ro.par_produit(detail).index) == {"actif"}


class TestArtefacts:
    def test_le_detail_porte_le_protocole_d_arret(self):
        """Le detail empile les deux protocoles : il doit pouvoir les separer.

        Sans cette colonne, une lecture par (maille, objectif, pli) moyennerait
        les lignes `l1` et `natif` ensemble — deux dispositifs distincts
        confondus en silence, et aucune erreur pour le signaler.
        """
        from pathlib import Path

        source = Path("src/models/run_objectifs.py").read_text(encoding="utf-8")
        assert 'insert(0, "protocole_arret"' in source


class TestTestScelle:
    def test_le_module_n_ouvre_jamais_le_test(self):
        from pathlib import Path

        source = Path("src/models/run_objectifs.py").read_text(encoding="utf-8")
        for interdit in ("charger_test", "echantillon == 'test'", 'echantillon == "test"'):
            assert interdit not in source, (
                f"{interdit!r} apparait dans le module : le jeu de test doit "
                "rester scelle jusqu'a l'etape 10."
            )
