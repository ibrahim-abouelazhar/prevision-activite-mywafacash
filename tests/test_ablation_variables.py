"""Tests de l'ablation des familles de variables (etape 8.4).

Ce que ces tests gardent, par ordre d'importance :

1. **La taxonomie est une partition.** Si une variable tombait dans deux
   familles, une ablation en retirerait deux a la fois et son resultat serait
   inattribuable. Si elle ne tombait dans aucune, elle ne serait jamais testee.
2. **Une variante ne touche pas aux donnees.** Le mecanisme passe par
   ``colonnes_exclues`` ; toute variante qui modifierait le jeu casserait la
   comparabilite entre variantes.
3. **Le signe du cout est celui qu'annonce le rapport.** Un signe inverse
   retournerait toutes les conclusions sans lever d'erreur.
"""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest

from src.config_loader import load_config
from src.models import lightgbm_model as lgbm
from src.models import run_ablation_variables as av


@pytest.fixture(scope="module")
def config() -> dict:
    return load_config()


@pytest.fixture
def jeu_factice() -> pd.DataFrame:
    """Panel minimal portant une variable de chaque famille."""
    return pd.DataFrame({
        "produit": ["a", "b"] * 4,
        "nb_transactions": pd.array([1, 2, 3, 4, 5, 6, 7, 8], dtype="Int32"),
        "lag_1": np.arange(8, dtype="float32"),
        "moy_4": np.arange(8, dtype="float32"),
        "ect_4": np.arange(8, dtype="float32"),
        "creneau": np.arange(8),
        "creneau_sin": np.zeros(8, dtype="float32"),
        "jour_semaine": np.arange(8) % 7,
        "jour_semaine_cos": np.zeros(8, dtype="float32"),
        "est_ferie": np.zeros(8, dtype="int8"),
        "regime_tarifaire": ["sans_objet"] * 8,
        "jours_depuis_bascule": np.zeros(8, dtype="float32"),
    })


class TestTaxonomie:
    """La taxonomie doit etre une partition des variables explicatives."""

    @pytest.mark.parametrize(
        ("variable", "attendue"),
        [
            ("lag_1", "decalages"),
            ("lag_1344", "decalages"),
            ("moy_672", "fenetres"),
            ("ect_4", "fenetres"),
            ("moy_meme_creneau_7j", "fenetres"),
            ("creneau_sin", "cycliques"),
            ("jour_semaine_cos", "cycliques"),
            ("creneau", "temporelles"),
            ("jour_semaine", "temporelles"),
            ("mois", "temporelles"),
            ("produit", "produit"),
            ("regime_tarifaire", "tarifaires"),
            ("jours_depuis_bascule", "tarifaires"),
            ("est_ferie", "calendaires"),
            ("distance_aid_fitr", "calendaires"),
            ("part_de_ramadan", "calendaires"),
        ],
    )
    def test_chaque_variable_a_sa_famille(self, variable, attendue):
        assert av.famille_de(variable) == attendue

    def test_ordinal_et_cyclique_sont_separes(self):
        """Le coeur de l'arbitrage D-020.

        `jour_semaine` et `jour_semaine_sin` portent la meme information sous
        deux encodages. Les confondre rendrait la question indecidable : on ne
        saurait pas si le retrait mesure la perte de l'information ou celle
        d'une representation redondante.
        """
        assert av.famille_de("jour_semaine") != av.famille_de("jour_semaine_sin")
        assert av.famille_de("creneau") != av.famille_de("creneau_sin")

    def test_les_familles_partitionnent_le_jeu_reel(self, config):
        """Sur les vrais jeux : aucun chevauchement, aucune variable orpheline."""
        for maille, chemin in (
            ("15min", "data/processed/features_15min.parquet"),
            ("heure", "data/processed/features_horaire.parquet"),
        ):
            df = pd.read_parquet(chemin)
            attendues = set(lgbm.colonnes_explicatives(df, config))
            familles = av.inventorier_familles(df, config)

            classees = [c for colonnes in familles.values() for c in colonnes]
            assert len(classees) == len(set(classees)), (
                f"{maille} : une variable appartient a deux familles"
            )
            assert set(classees) == attendues, (
                f"{maille} : variables non classees "
                f"{attendues - set(classees)}"
            )

    def test_une_colonne_de_baseline_leve(self):
        """`pred_*` ne doit jamais atteindre les variables (D-048)."""
        with pytest.raises(ValueError, match="Colonne de baseline"):
            av.famille_de("pred_moyenne_mobile_4s")


class TestVariantes:
    def test_la_variante_exclut_les_colonnes_demandees(self, jeu_factice, config):
        variante = av.config_sans_famille(config, ["lag_1", "moy_4"])
        restantes = lgbm.colonnes_explicatives(jeu_factice, variante)
        assert "lag_1" not in restantes
        assert "moy_4" not in restantes
        assert "creneau" in restantes

    def test_la_variante_ne_modifie_pas_la_config_source(self, config):
        """Un `deepcopy` manquant contaminerait toutes les variantes suivantes."""
        avant = list(config["modele_lgbm"]["colonnes_exclues"])
        av.config_sans_famille(config, ["lag_1"])
        assert config["modele_lgbm"]["colonnes_exclues"] == avant

    def test_les_variantes_ne_touchent_pas_aux_donnees(self, jeu_factice, config):
        """Le mecanisme passe par la configuration, jamais par le jeu."""
        empreinte = jeu_factice.copy()
        av.config_sans_famille(config, ["lag_1"])
        pd.testing.assert_frame_equal(jeu_factice, empreinte)

    def test_retirer_une_famille_vide_ne_change_rien(self, jeu_factice, config):
        avant = lgbm.colonnes_explicatives(jeu_factice, config)
        variante = av.config_sans_famille(config, [])
        assert lgbm.colonnes_explicatives(jeu_factice, variante) == avant


class TestComparaison:
    """Le signe et l'appariement — deux erreurs qui inverseraient les conclusions."""

    @staticmethod
    def _detail(mae_par_pli: list[float], produit: str = "p") -> pd.DataFrame:
        """Detail synthetique : un produit, quatre plis, MAE impose."""
        return pd.DataFrame({
            "pli": range(1, len(mae_par_pli) + 1),
            "produit": produit,
            "mae": mae_par_pli,
            "volume_reel": 100.0,
            "actif_en_validation": True,
            "a_sa_maille": True,
        })

    def test_le_cout_est_positif_quand_le_retrait_degrade(self):
        """`cout > 0` doit signifier « la famille est utile ».

        C'est la convention de lecture de tout le rapport. Un signe inverse
        retournerait chaque conclusion sans lever d'erreur.
        """
        resultats = {
            av.NOM_COMPLET: {"detail": self._detail([1.0, 1.0, 1.0, 1.0]),
                             "colonnes_retirees": [], "n_variables": 10,
                             "duree_s": 1.0},
            "sans_decalages": {"detail": self._detail([2.0, 2.0, 2.0, 2.0]),
                               "colonnes_retirees": ["lag_1"], "n_variables": 9,
                               "duree_s": 1.0},
        }
        synthese = av.comparer_au_complet(resultats, "15min")
        ligne = synthese.iloc[0]
        assert ligne["cout_du_retrait"] == pytest.approx(1.0)
        assert ligne["cout_pct"] == pytest.approx(100.0)
        assert ligne["n_plis_degrades"] == 4

    def test_le_cout_est_negatif_quand_le_retrait_ameliore(self):
        resultats = {
            av.NOM_COMPLET: {"detail": self._detail([2.0, 2.0, 2.0, 2.0]),
                             "colonnes_retirees": [], "n_variables": 10,
                             "duree_s": 1.0},
            "sans_cycliques": {"detail": self._detail([1.0, 1.0, 1.0, 1.0]),
                               "colonnes_retirees": ["creneau_sin"],
                               "n_variables": 9, "duree_s": 1.0},
        }
        synthese = av.comparer_au_complet(resultats, "15min")
        assert synthese.iloc[0]["cout_du_retrait"] == pytest.approx(-1.0)
        assert synthese.iloc[0]["n_plis_degrades"] == 0

    def test_un_ecart_constant_est_concluant(self):
        """Ecart identique sur les quatre plis : dispersion appariee nulle.

        C'est tout l'interet du test apparie. Deux variantes qui different de
        +0,5 sur chaque pli ont un ecart parfaitement reproductible, meme si le
        MAE lui-meme varie fortement d'un pli a l'autre.
        """
        resultats = {
            av.NOM_COMPLET: {"detail": self._detail([1.0, 5.0, 2.0, 8.0]),
                             "colonnes_retirees": [], "n_variables": 10,
                             "duree_s": 1.0},
            "sans_decalages": {"detail": self._detail([1.5, 5.5, 2.5, 8.5]),
                               "colonnes_retirees": ["lag_1"], "n_variables": 9,
                               "duree_s": 1.0},
        }
        synthese = av.comparer_au_complet(resultats, "15min")
        ligne = synthese.iloc[0]
        assert ligne["ecart_type_apparie"] == pytest.approx(0.0, abs=1e-9)
        assert bool(ligne["concluant"])
        assert ligne["n_plis_degrades"] == 4

    def test_un_ecart_erratique_n_est_pas_concluant(self):
        """Cout moyen positif, mais ecart de signe variable : non concluant.

        Le retrait degrade deux plis et en ameliore deux autres. Le cout moyen
        (+0,5) ressemble a celui d'une famille utile, mais il ne se reproduit
        pas : c'est exactement le cas que la zone morte de +/-2 % declarait
        « gagne » a l'etape 7 et que le test apparie doit rejeter.
        """
        resultats = {
            av.NOM_COMPLET: {"detail": self._detail([1.0, 1.0, 1.0, 1.0]),
                             "colonnes_retirees": [], "n_variables": 10,
                             "duree_s": 1.0},
            "sans_calendaires": {"detail": self._detail([4.0, -1.0, 4.0, -1.0]),
                                 "colonnes_retirees": ["est_ferie"],
                                 "n_variables": 9, "duree_s": 1.0},
        }
        synthese = av.comparer_au_complet(resultats, "15min")
        ligne = synthese.iloc[0]
        assert ligne["cout_du_retrait"] == pytest.approx(0.5)
        assert ligne["signal_sur_bruit"] < 1.0
        assert not bool(ligne["concluant"])
        # Le signe alterne : deux plis degrades sur quatre.
        assert ligne["n_plis_degrades"] == 2

    def test_les_produits_inactifs_sortent_de_l_agregat(self):
        """D-026 : un produit sans activite entre avec une erreur triviale."""
        detail = pd.concat([
            self._detail([1.0, 1.0, 1.0, 1.0], produit="actif"),
            self._detail([0.0, 0.0, 0.0, 0.0], produit="inactif"),
        ], ignore_index=True)
        detail.loc[detail["produit"] == "inactif", "actif_en_validation"] = False
        detail.loc[detail["produit"] == "inactif", "volume_reel"] = 0.0

        assert av.mae_global(detail) == pytest.approx(1.0)
        assert set(av.mae_par_produit(detail)["produit"]) == {"actif"}


class TestBilanParProduit:
    def test_la_zone_morte_classe_les_trois_cas(self):
        par_produit = pd.DataFrame({
            "maille": ["15min"] * 3,
            "famille_retiree": ["sans_decalages"] * 3,
            "produit": ["utile", "neutre", "nuisible"],
            "mae_complet": [1.0, 1.0, 1.0],
            "mae_sans": [1.5, 1.0, 0.5],
            "cout_du_retrait": [0.5, 0.0, -0.5],
            "cout_pct": [50.0, 0.0, -50.0],
        })
        bilan = av.bilan_par_produit(par_produit).iloc[0]
        assert bilan["famille utile"] == 1
        assert bilan["sans effet"] == 1
        assert bilan["famille nuisible"] == 1


class TestTestScelle:
    def test_le_module_n_ouvre_jamais_le_test(self):
        """Garde-fou textuel — etendu a ce module (constat M-1 de l'audit)."""
        from pathlib import Path

        source = Path("src/models/run_ablation_variables.py").read_text(encoding="utf-8")
        for interdit in ("charger_test", "echantillon == 'test'", 'echantillon == "test"'):
            assert interdit not in source, (
                f"{interdit!r} apparait dans le module : le jeu de test doit "
                "rester scelle jusqu'a l'etape 10."
            )
