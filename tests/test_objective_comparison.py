"""Tests de la comparaison Poisson / Tweedie (module run_objective_comparison).

Ces tests portent sur ce qui rendrait la comparaison ININTERPRETABLE :

* les variantes ne different que par l'objectif — sinon l'ecart mesure autre
  chose que la loi ;
* le protocole d'arret est identique pour toutes — c'est la decision D-064 ;
* la grille de p est figee et publiee en entier — sinon la selection a
  posteriori se maquille en resultat ;
* le jeu de test n'est jamais atteint ;
* le calcul du verdict suit des regles ecrites, pas une lecture apres coup.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

from src.config_loader import load_config
from src.models import lightgbm_model as lgbm
from src.models import run_objective_comparison as roc
from src.models.rapport_objectif_comparison import verdict


@pytest.fixture
def config() -> dict:
    """Configuration reelle du projet.

    Portee fonction et non module : plusieurs tests verifient justement que la
    configuration source n'est pas modifiee, et une instance partagee ferait
    dependre leur resultat de l'ordre d'execution.
    """
    return load_config()


# --- La grille de p ------------------------------------------------------------


class TestGrilleDesPuissances:
    """La grille est figee AVANT l'analyse : c'est ce qui interdit la peche."""

    def test_grille_conforme_au_protocole(self):
        assert roc.PUISSANCES_TWEEDIE == (1.1, 1.3, 1.5, 1.7, 1.9)

    def test_toutes_les_puissances_sont_dans_le_domaine_lightgbm(self):
        # LightGBM exige 1.0 <= p < 2.0. Une valeur hors domaine ne leverait pas
        # toujours d'erreur explicite : elle produirait un modele silencieusement
        # different.
        for p in roc.PUISSANCES_TWEEDIE:
            assert 1.0 <= p < 2.0

    def test_une_variante_par_puissance_plus_la_reference(self):
        variantes = roc.variantes_objectif()
        assert len(variantes) == len(roc.PUISSANCES_TWEEDIE) + 1
        assert roc.REFERENCE in variantes

    def test_chaque_variante_tweedie_porte_sa_puissance(self):
        variantes = roc.variantes_objectif()
        for p in roc.PUISSANCES_TWEEDIE:
            parametres = variantes[f"tweedie_{p}"]
            assert parametres["objective"] == "tweedie"
            assert parametres["tweedie_variance_power"] == pytest.approx(p)

    def test_la_reference_est_bien_poisson(self):
        assert roc.variantes_objectif()[roc.REFERENCE] == {"objective": "poisson"}


# --- L'isolation : le test qui doit echouer si autre chose change --------------


class TestIsolationDesVariantes:
    """Le controle porte sur ce qui est REELLEMENT transmis a LightGBM."""

    def test_isolation_passe_sur_la_configuration_reelle(self, config):
        table = roc.verifier_isolation(config)
        illicites = table[~table["identique"] & ~table["divergence_autorisee"]]
        assert illicites.empty, (
            f"Parametres divergents non autorises : {illicites['parametre'].tolist()}"
        )

    def test_seuls_objective_et_variance_power_divergent(self, config):
        table = roc.verifier_isolation(config)
        divergents = set(table.loc[~table["identique"], "parametre"])
        assert divergents <= {"objective", "tweedie_variance_power"}

    def test_l_objectif_diverge_vraiment(self, config):
        # Si `objective` etait identique partout, on comparerait Poisson a
        # lui-meme et toutes les differences seraient nulles : l'experience
        # n'aurait aucun sens tout en paraissant parfaitement propre.
        table = roc.verifier_isolation(config)
        ligne = table[table["parametre"] == "objective"].iloc[0]
        assert not ligne["identique"]

    def test_echoue_si_un_autre_parametre_diverge(self, config, monkeypatch):
        """Le garde-fou doit se declencher — verifie en le provoquant."""
        def variantes_corrompues():
            return {
                roc.REFERENCE: {"objective": "poisson"},
                "tweedie_1.3": {
                    "objective": "tweedie",
                    "tweedie_variance_power": 1.3,
                    "learning_rate": 0.2,   # <- la divergence interdite
                },
            }

        monkeypatch.setattr(roc, "variantes_objectif", variantes_corrompues)
        with pytest.raises(ValueError, match="autres que l'objectif"):
            roc.verifier_isolation(config)

    def test_hyperparametres_identiques_a_ceux_du_pipeline(self, config):
        """La variante Poisson doit reproduire le pipeline de reference.

        Sans cela, le bras de controle ne serait pas le modele actuel, et le
        verdict ne dirait rien sur le remplacement de Poisson EN PRODUCTION.
        """
        reference = lgbm.parametres_lgbm(config, roc.MAILLE)
        variante = lgbm.parametres_lgbm(
            roc.config_objectif(config, {"objective": "poisson"}), roc.MAILLE,
        )
        for cle, valeur in reference.items():
            if cle == "metric":
                continue
            assert variante[cle] == valeur, f"{cle} a change"


class TestProtocoleArret:
    """D-064 : `metric: l1` impose a toutes les variantes."""

    def test_metric_l1_impose_a_toutes_les_variantes(self, config):
        for parametres in roc.variantes_objectif().values():
            variante = roc.config_objectif(config, parametres)
            assert variante["modele_lgbm"]["metric"] == "l1"

    def test_arret_anticipe_identique_pour_toutes(self, config):
        valeurs = {
            roc.config_objectif(config, p)["modele_lgbm"]["early_stopping_rounds"]
            for p in roc.variantes_objectif().values()
        }
        assert len(valeurs) == 1

    def test_plafond_iterations_identique_pour_toutes(self, config):
        valeurs = {
            roc.config_objectif(config, p)["modele_lgbm"]["num_boost_round"]
            for p in roc.variantes_objectif().values()
        }
        assert len(valeurs) == 1

    def test_la_configuration_source_n_est_jamais_modifiee(self, config):
        avant = config["modele_lgbm"]["objective"]
        roc.config_objectif(config, {"objective": "tweedie",
                                     "tweedie_variance_power": 1.5})
        assert config["modele_lgbm"]["objective"] == avant


class TestGraine:
    """Meme graine pour toutes les variantes — la reproductibilite en depend."""

    def test_graine_42_partout(self, config):
        for parametres in roc.variantes_objectif().values():
            transmis = lgbm.parametres_lgbm(
                roc.config_objectif(config, parametres), roc.MAILLE,
            )
            assert transmis["seed"] == 42


# --- Les analyses descriptives -------------------------------------------------


@pytest.fixture
def lignes_synthetiques():
    """Deux objectifs, des zeros et des valeurs positives, valeurs connues."""
    return pd.DataFrame({
        "objectif": ["poisson"] * 6 + ["tweedie_1.3"] * 6,
        "fenetre": [1] * 6 + [1] * 6,
        "produit": ["a"] * 12,
        "reel": [0.0, 0.0, 2.0, 3.0, 7.0, 10.0] * 2,
        "prevu": [0.5, 1.5, 2.0, 2.0, 6.0, 12.0,
                  0.1, 0.1, 3.0, 3.0, 8.0, 11.0],
    })


class TestAnalyseZeros:

    def test_separe_bien_les_deux_groupes(self, lignes_synthetiques):
        table = roc.analyse_zeros(lignes_synthetiques)
        assert set(table["groupe"]) == {"y = 0", "y > 0"}
        assert len(table) == 4

    def test_comptes_de_lignes_exacts(self, lignes_synthetiques):
        table = roc.analyse_zeros(lignes_synthetiques)
        zeros = table[(table["objectif"] == "poisson") & (table["groupe"] == "y = 0")]
        assert int(zeros["n_lignes"].iloc[0]) == 2

    def test_mae_calcule_a_la_main(self, lignes_synthetiques):
        table = roc.analyse_zeros(lignes_synthetiques)
        ligne = table[(table["objectif"] == "poisson") & (table["groupe"] == "y = 0")]
        # |0.5-0| et |1.5-0| -> moyenne 1.0
        assert ligne["mae"].iloc[0] == pytest.approx(1.0)

    def test_biais_signe_conserve(self, lignes_synthetiques):
        """Sur les zeros, toute prevision positive est un biais positif."""
        table = roc.analyse_zeros(lignes_synthetiques)
        ligne = table[(table["objectif"] == "poisson") & (table["groupe"] == "y = 0")]
        assert ligne["biais"].iloc[0] > 0


class TestAnalyseActivite:

    def test_seuils_figes_par_le_protocole(self):
        assert roc.SEUILS_ACTIVITE == (1.0, 5.0)
        assert len(roc.LIBELLES_ACTIVITE) == 3

    def test_les_trois_niveaux_apparaissent(self, lignes_synthetiques):
        table = roc.analyse_activite(lignes_synthetiques)
        assert set(table["niveau"]) == set(roc.LIBELLES_ACTIVITE)

    def test_affectation_aux_niveaux(self, lignes_synthetiques):
        """y=0 -> faible ; y=2,3 -> moyenne ; y=7,10 -> forte."""
        table = roc.analyse_activite(lignes_synthetiques)
        poisson = table[table["objectif"] == "poisson"].set_index("niveau")
        assert int(poisson.loc["faible (y<1)", "n_lignes"]) == 2
        assert int(poisson.loc["moyenne (1<=y<5)", "n_lignes"]) == 2
        assert int(poisson.loc["forte (y>=5)", "n_lignes"]) == 2

    def test_niveaux_definis_sur_la_cible_et_non_sur_l_erreur(
        self, lignes_synthetiques,
    ):
        """Les effectifs par niveau ne doivent PAS dependre de l'objectif.

        Si les categories etaient construites a partir de la prevision ou de
        l'erreur, chaque objectif serait juge sur un decoupage different — et la
        comparaison n'aurait plus de sens.
        """
        table = roc.analyse_activite(lignes_synthetiques)
        pivot = table.pivot(index="niveau", columns="objectif", values="n_lignes")
        assert (pivot["poisson"] == pivot["tweedie_1.3"]).all()


class TestDiagnosticDispersion:

    def test_variance_pearson_positive(self, lignes_synthetiques):
        table = roc.diagnostic_dispersion(lignes_synthetiques)
        assert (table["variance_pearson"] >= 0).all()

    def test_une_ligne_par_objectif(self, lignes_synthetiques):
        table = roc.diagnostic_dispersion(lignes_synthetiques)
        assert len(table) == 2

    def test_delegue_au_diagnostic_du_projet(self, lignes_synthetiques):
        """La statistique ne doit pas etre redefinie ici.

        Une seconde definition de la meme quantite donnerait des chiffres non
        comparables a la valeur de reference qui a motive l'experience.
        """
        table = roc.diagnostic_dispersion(lignes_synthetiques)
        poisson = lignes_synthetiques[lignes_synthetiques["objectif"] == "poisson"]
        attendu = lgbm.diagnostic_residus(
            poisson["reel"], poisson["prevu"].to_numpy(),
        )["variance_pearson"]
        obtenu = table.loc[table["objectif"] == "poisson", "variance_pearson"].iloc[0]
        assert obtenu == pytest.approx(attendu)

    def test_publie_la_mediane_des_fenetres_a_cote_de_la_valeur_globale(
        self, lignes_synthetiques,
    ):
        """L'ecart entre les deux EST la mesure.

        Une variance de Pearson globale portee par une seule fenetre n'est pas
        une surdispersion structurelle. Publier la seule valeur globale
        masquerait ce que l'experience a precisement etabli.
        """
        table = roc.diagnostic_dispersion(lignes_synthetiques)
        assert "variance_pearson_mediane_fenetres" in table.columns

    def test_une_fenetre_aberrante_ne_deplace_pas_la_mediane(self):
        """Le cas reel, reproduit en miniature.

        Dix fenetres conformes a Poisson et une aberrante : la valeur globale
        doit exploser pendant que la mediane reste basse. C'est ce contraste qui
        a revise la premisse de l'experience.
        """
        normales = pd.DataFrame({
            "objectif": "poisson",
            "fenetre": np.repeat(np.arange(1, 11), 4),
            "produit": "a",
            "reel": np.tile([4.0, 5.0, 6.0, 5.0], 10),
            "prevu": 5.0,
        })
        aberrante = pd.DataFrame({
            "objectif": "poisson", "fenetre": 11, "produit": "a",
            "reel": [500.0, 0.0, 500.0, 0.0], "prevu": 5.0,
        })
        table = roc.diagnostic_dispersion(pd.concat([normales, aberrante]))
        globale = table["variance_pearson"].iloc[0]
        mediane = table["variance_pearson_mediane_fenetres"].iloc[0]
        assert mediane < 5
        assert globale > 10 * mediane

    def test_dispersion_par_fenetre_couvre_toutes_les_fenetres(
        self, lignes_synthetiques,
    ):
        table = roc.dispersion_par_fenetre(lignes_synthetiques)
        attendues = set(
            lignes_synthetiques.loc[
                lignes_synthetiques["objectif"] == roc.REFERENCE, "fenetre"]
        )
        assert set(table["fenetre"]) == attendues


# --- Le verdict ----------------------------------------------------------------


def _bloc_verdict(deltas, signaux, biais_pct, concentration=0.3):
    """Fabrique un bloc minimal suffisant pour `verdict`."""
    return {
        "stabilite_p": pd.DataFrame({
            "p": [1.1, 1.3, 1.5, 1.7, 1.9][: len(deltas)],
            "objectif": [f"tweedie_{p}" for p in
                         [1.1, 1.3, 1.5, 1.7, 1.9][: len(deltas)]],
            "delta_mae_pct": deltas,
            "signal_sur_bruit": signaux,
            "delta_biais_pct": biais_pct,
        }),
        "resume_stabilite": pd.DataFrame(
            {"part_du_gain_fenetre_max": [concentration]}),
    }


class TestVerdict:
    """Le verdict suit des regles ecrites d'avance, pas une lecture apres coup."""

    def test_c_si_aucun_p_ne_gagne(self):
        bloc = _bloc_verdict([1.0, 2.0, 1.5], [0.2, 0.3, 0.1], [5.0, 5.0, 5.0])
        assert verdict(bloc)[0] == "C"

    def test_b_si_gain_mais_signal_insuffisant(self):
        """Le cas de l'etape 10 : gain reel, signal/bruit sous 1."""
        bloc = _bloc_verdict([-1.5, -1.4, -1.2], [0.59, 0.5, 0.4], [80.0, 70.0, 60.0])
        assert verdict(bloc)[0] == "B"

    def test_b_si_gain_concluant_mais_biais_degrade(self):
        bloc = _bloc_verdict([-2.0, -2.1, -1.9], [1.5, 1.4, 1.2], [80.0, 75.0, 70.0])
        assert verdict(bloc)[0] == "B"

    def test_a_si_gain_coherent_concluant_et_biais_sain(self):
        bloc = _bloc_verdict([-2.0, -2.1, -1.9], [1.5, 1.4, 1.2], [2.0, 1.0, 3.0])
        assert verdict(bloc)[0] == "A"

    def test_b_si_un_seul_p_gagne(self):
        """Un p gagnant isole ne suffit jamais a un verdict A."""
        bloc = _bloc_verdict([-3.0, 1.0, 2.0], [1.5, 0.2, 0.3], [1.0, 1.0, 1.0])
        assert verdict(bloc)[0] == "B"

    def test_les_motifs_sont_toujours_fournis(self):
        bloc = _bloc_verdict([-1.5, -1.4], [0.5, 0.4], [80.0, 70.0])
        lettre, motifs = verdict(bloc)
        assert lettre in {"A", "B", "C", "D"}
        assert len(motifs) >= 3


# --- Comparaison a l'historique ------------------------------------------------


class TestComparaisonHistorique:

    def test_contient_les_deux_experiences_anterieures(self):
        sources = {h["source"] for h in roc.HISTORIQUE}
        assert any("8.5" in s for s in sources)
        assert any("10" in s for s in sources)

    def test_le_chiffre_de_l_etape_10_est_bien_recopie(self):
        etape10 = [h for h in roc.HISTORIQUE if "10" in h["source"]]
        assert len(etape10) == 1
        assert etape10[0]["delta_mae_pct"] == pytest.approx(-1.53)
        assert etape10[0]["objectif"] == "tweedie_1.3"

    def test_le_replay_s_ajoute_a_l_historique(self):
        synthese = pd.DataFrame({
            "objectif": ["poisson", "tweedie_1.3"],
            "delta_mae_pct": [0.0, -1.6],
            "signal_sur_bruit": [np.nan, 0.6],
            "n_fenetres_gagnees": [0, 9],
            "n_fenetres_perdues": [0, 2],
        })
        table = roc.comparaison_historique(synthese)
        assert "ce replay (11 fenetres)" in set(table["source"])
        # La reference Poisson n'a pas de delta a elle-meme : elle est exclue.
        assert "poisson" not in set(table["objectif"])


# --- Reproductibilite ----------------------------------------------------------


class TestReproductibilite:
    """Meme objectif, meme fenetre, deux executions -> memes chiffres.

    Sans cette propriete, un ecart entre Poisson et Tweedie pourrait n'etre que
    du bruit d'execution, et aucune des comparaisons du rapport ne tiendrait.
    Le test entraine reellement le modele, sur une fenetre reduite pour rester
    rapide.
    """

    @pytest.mark.skipif(
        not os.environ.get("TESTS_LENTS"),
        reason="Entraine reellement LightGBM (~1 min) ; activer avec TESTS_LENTS=1.",
    )
    def test_deux_executions_identiques(self, config):
        from src.models import baseline as bl
        from src.models import data_preparation as prep

        df = prep.charger_variables(config, roc.MAILLE)
        developpement = prep.decouper_developpement(config, df)
        fenetres = roc.generer_fenetres(
            config, developpement,
            jours_validation=28, pas_jours=28, jours_train_minimum=180,
        )
        travail = lgbm.preparer_categorielles(
            bl.calculer_baselines(developpement, config, roc.MAILLE), config
        )

        # Une seule fenetre suffit : la reproductibilite est une propriete de
        # l'entrainement, pas du nombre de fenetres.
        une = fenetres[:1]
        parametres = {"objective": "tweedie", "tweedie_variance_power": 1.3}

        premier = roc.evaluer_objectif(config, travail, une, "t", parametres)
        second = roc.evaluer_objectif(config, travail, une, "t", parametres)

        colonnes = ["produit", "mae", "mase", "rmse", "biais"]
        pd.testing.assert_frame_equal(
            premier["detail"][colonnes].reset_index(drop=True),
            second["detail"][colonnes].reset_index(drop=True),
        )
        assert (
            premier["entrainements"]["iterations_retenues"].tolist()
            == second["entrainements"]["iterations_retenues"].tolist()
        )


# --- Etancheite du jeu de test -------------------------------------------------


class TestJeuDeTestScelle:

    def test_le_module_n_appelle_jamais_charger_test(self):
        import inspect
        source = inspect.getsource(roc)
        assert "charger_test" not in source

    def test_le_garde_fou_hors_test_est_utilise(self):
        import inspect
        source = inspect.getsource(roc)
        assert "_verifier_hors_test" in source

    def test_le_garde_fou_refuse_une_ligne_de_test(self, config):
        """Verifie en le provoquant, pas seulement par presence du nom."""
        debut_test = pd.Timestamp(config["decoupage"]["date_debut_test"])
        fautif = pd.DataFrame({"date": [debut_test + pd.Timedelta(days=1)]})
        with pytest.raises(PermissionError, match="reste scelle"):
            roc._verifier_hors_test(config, fautif, "test de garde-fou")
