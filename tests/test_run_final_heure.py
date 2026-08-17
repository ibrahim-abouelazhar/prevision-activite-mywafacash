"""Tests du pipeline final HORAIRE — modele C (etape 13, D-067).

Pendant de ``tests/test_run_final.py``, qui verrouille le modele A. Les deux
fichiers coexistent et verrouillent chacun leur modele : **aucun test de A n'est
modifie ici**, et aucun test d'ici ne relache une exigence de A.

Aucun test ne touche aux donnees reelles : tout passe par
``run_final_heure.fixture_synthetique_heure``. Aucun n'approche le test scelle.
"""

from __future__ import annotations

import copy
from pathlib import Path

import pandas as pd
import pytest

from src.config_loader import load_config
from src.models import run_final as rf
from tests.test_run_final import _code_seul
from src.models import run_final_heure as rfh

_CHEMIN_MODULE = Path("src/models/run_final_heure.py")

# Le source prive de ses commentaires et de ses litteraux. Les garde-fous
# textuels cherchent des APPELS interdits ; sans ce filtrage ils se
# declencheraient sur la prose du module — qui explique justement que
# `charger_test` n'est pas appele et que `valid_sets` est vide. Le filtre est
# celui de `tests/test_run_final.py`, reutilise et non recopie : les deux
# modeles doivent etre contrôles par le meme mecanisme.
CODE = _code_seul(_CHEMIN_MODULE.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def config():
    return load_config()


@pytest.fixture(scope="module")
def panel(config):
    return rfh.fixture_synthetique_heure(config, n_jours=45)


class TestEtancheiteDuTest:
    """Le test scelle ne doit etre accessible par aucun chemin de code."""

    def test_aucun_appel_a_charger_test(self):
        assert "charger_test" not in CODE, (
            "run_final_heure.py contient un appel a charger_test. Le pipeline "
            "final s'entraine exclusivement sur le developpement."
        )

    def test_aucune_lecture_parquet_directe(self):
        assert "decouper_developpement" in CODE
        assert "read_parquet" not in CODE, (
            "run_final_heure.py lit un Parquet en direct, court-circuitant le "
            "decoupage developpement / test."
        )

    def test_une_ligne_de_test_fait_lever(self, config, panel):
        contamine = panel.copy()
        contamine.loc[contamine.index[0], "date"] = pd.Timestamp("2026-05-18")
        with pytest.raises(PermissionError, match="SCELLE"):
            rfh.verifier_hors_test(config, contamine, "test")

    def test_metadonnees_declarent_le_test_ferme(self, config, panel):
        travail = rfh.preparer(config, panel)
        resultat = rfh.entrainer_final(config, travail)
        assert resultat.metadonnees["test_scelle"]["test_ouvert"] is False
        assert resultat.metadonnees["test_scelle"]["statut"] == "TEST SCELLE NON OUVERT"


class TestPerimetre:
    """5 produits, deduits de `maille_prevision` — jamais enumeres."""

    def test_effectif_declare(self, config):
        assert config["modele_final_heure"]["n_produits_attendus"] == 5

    def test_les_cinq_produits_sont_ceux_servis_a_l_heure(self, config):
        par_produit = config["maille_prevision"]["par_produit"]
        servis = sorted(p for p, m in par_produit.items() if m == "heure")
        assert len(servis) == 5
        assert servis == [
            "Alimentation carte Floussy Propre",
            "Virement émis vers AWB",
            "Virement émis vers un confrère",
            "distribution cash express",
            "resiliation",
        ]

    def test_un_produit_etranger_fait_lever(self, config, panel):
        intrus = panel.copy()
        intrus.loc[intrus.index[:24], "produit"] = "Virement reçu"
        with pytest.raises(ValueError, match="Perimetre viole"):
            rfh.verifier_perimetre_heure(config, intrus)

    def test_un_produit_manquant_fait_lever(self, config, panel):
        ampute = panel[panel["produit"] != "resiliation"]
        with pytest.raises(ValueError, match="4 produit"):
            rfh.verifier_perimetre_heure(config, ampute)


class TestGardeFouFeatures:
    """43 variables, leurs noms et leur ORDRE — le garde-fou propre a C."""

    def test_effectif_declare(self, config):
        assert config["modele_final_heure"]["n_features_attendues"] == 43
        assert len(rfh.FEATURES_ATTENDUES_HEURE) == 43

    def test_la_liste_de_reference_passe(self, config):
        rfh.verifier_features_heure(list(rfh.FEATURES_ATTENDUES_HEURE), config=config)

    @pytest.mark.parametrize("interdite", rfh.COLONNES_INTERDITES)
    def test_colonne_interdite(self, interdite):
        with pytest.raises(ValueError, match="interdites"):
            rfh.verifier_features_heure([*rfh.FEATURES_ATTENDUES_HEURE, interdite])

    def test_prefixe_baseline_interdit(self):
        with pytest.raises(ValueError, match="interdites"):
            rfh.verifier_features_heure(
                [*rfh.FEATURES_ATTENDUES_HEURE, "pred_moyenne_mobile_4s"]
            )

    def test_variable_manquante(self):
        with pytest.raises(ValueError, match="DIVERGENCE DE VARIABLES"):
            rfh.verifier_features_heure(list(rfh.FEATURES_ATTENDUES_HEURE[:-1]))

    def test_variable_substituee_compte_egal(self):
        substituee = [*rfh.FEATURES_ATTENDUES_HEURE[:-1], "variable_inventee"]
        with pytest.raises(ValueError, match="les noms different"):
            rfh.verifier_features_heure(substituee)

    def test_ordre_permute(self):
        permute = list(rfh.FEATURES_ATTENDUES_HEURE)
        permute[1], permute[4] = permute[4], permute[1]
        with pytest.raises(ValueError, match="DIVERGENCE D'ORDRE"):
            rfh.verifier_features_heure(permute)
        rfh.verifier_features_heure(permute, ordre_strict=False)  # ne leve pas

    def test_les_47_de_A_sont_refusees_par_le_garde_fou_de_C(self):
        """Le controle le plus important : les deux jeux ne sont pas compatibles."""
        with pytest.raises(ValueError, match="DIVERGENCE DE VARIABLES"):
            rfh.verifier_features_heure(list(rf.FEATURES_ATTENDUES))

    def test_les_43_de_C_sont_refusees_par_le_garde_fou_de_A(self):
        """Reciproque : le garde-fou de A n'est pas relache par l'arrivee de C."""
        with pytest.raises(ValueError, match="DIVERGENCE DE VARIABLES"):
            rf.verifier_features(list(rfh.FEATURES_ATTENDUES_HEURE))

    def test_les_deux_jeux_different_par_l_ordre_des_noms_communs(self):
        """L'ordre n'est pas un detail : `creneau` n'est pas au meme rang."""
        assert rf.FEATURES_ATTENDUES.index("creneau") == 3
        assert rfh.FEATURES_ATTENDUES_HEURE.index("creneau") == 1

    def test_categorielles(self):
        rfh.verifier_categorielles(["produit", "regime_tarifaire"])
        with pytest.raises(ValueError, match="CATEGORIELLES"):
            rfh.verifier_categorielles(["produit"])
        with pytest.raises(ValueError, match="CATEGORIELLES"):
            rfh.verifier_categorielles(["regime_tarifaire", "produit"])


class TestMaille:
    def test_maille_declaree(self, config):
        assert config["modele_final_heure"]["maille"] == "heure"
        rfh.verifier_maille(config)

    def test_maille_divergente_fait_lever(self, config):
        derive = copy.deepcopy(config)
        derive["modele_final_heure"]["maille"] = "15min"
        with pytest.raises(ValueError, match="maille"):
            rfh.verifier_maille(derive)

    def test_perimetre_non_produits_servis_fait_lever(self, config):
        derive = copy.deepcopy(config)
        derive["modele_lgbm"]["perimetre_entrainement"]["heure"] = "tous_produits"
        with pytest.raises(ValueError, match="produits_servis"):
            rfh.verifier_maille(derive)


class TestConfigurationDeclarative:
    """La section `modele_final_heure` dit ce que le module applique (D-067)."""

    def test_section_presente(self, config):
        assert "modele_final_heure" in config

    @pytest.mark.parametrize(
        ("cle", "attendu"),
        [
            ("maille", "heure"),
            ("num_iterations", 300),
            ("early_stopping", False),
            ("objective", "poisson"),
            ("metric", "l1"),
            ("n_produits_attendus", 5),
            ("n_features_attendues", 43),
        ],
    )
    def test_valeur_declaree(self, config, cle, attendu):
        from src.config_loader import parametres_modele_final_heure

        assert parametres_modele_final_heure(config)[cle] == attendu

    def test_divergence_config_module_fait_lever(self, config):
        derive = copy.deepcopy(config)
        derive["modele_final_heure"]["num_iterations"] = 250
        with pytest.raises(ValueError, match="DIVERGENCE"):
            rfh.verifier_coherence_declarative(derive)

    def test_early_stopping_vrai_refuse_au_chargement(self, config):
        from src.config_loader import _valider_modele_final

        derive = copy.deepcopy(config)
        derive["modele_final_heure"]["early_stopping"] = True
        with pytest.raises(ValueError, match="early_stopping"):
            _valider_modele_final(derive, "config/config.yaml", section="modele_final_heure")

    def test_aucun_hyperparametre_duplique(self, config):
        """`modele_final_heure` ne redeclare aucun hyperparametre d'apprentissage."""
        appris = (
            "learning_rate", "num_leaves", "min_data_in_leaf", "feature_fraction",
            "bagging_fraction", "bagging_freq", "lambda_l2", "seed",
        )
        dupliques = [c for c in appris if c in config["modele_final_heure"]]
        assert not dupliques, (
            f"Ces hyperparametres sont dupliques dans `modele_final_heure` : "
            f"{dupliques}. Ils doivent rester lus dans `modele_lgbm`."
        )

    def test_aucune_liste_de_produits_dans_la_section(self, config):
        """Les 5 produits se deduisent de `maille_prevision`, on ne les recopie pas."""
        bloc = config["modele_final_heure"]
        assert not any(isinstance(v, list) for v in bloc.values())

    def test_hyperparametres_transmis(self, config):
        parametres = rfh.verifier_configuration(config)
        assert parametres["objective"] == "poisson"
        assert parametres["metric"] == "l1"
        assert parametres["seed"] == 42
        assert "early_stopping_rounds" not in parametres


class TestModeleAIntact:
    """L'arrivee du modele C ne doit RIEN changer au modele A."""

    def test_section_modele_final_inchangee(self, config):
        from src.config_loader import parametres_modele_final

        assert parametres_modele_final(config) == {
            "maille": "15min",
            "num_iterations": 1100,
            "early_stopping": False,
            "objective": "poisson",
            "metric": "l1",
            "n_produits_attendus": 13,
            "n_features_attendues": 47,
            "chemin_modele": "models/final_15min.txt",
            "chemin_metadonnees": "models/final_15min_metadonnees.json",
        }

    def test_constantes_du_module_a_inchangees(self):
        assert rf.NUM_ITERATIONS == 1100
        assert rf.N_PRODUITS_ATTENDUS == 13
        assert rf.N_FEATURES_ATTENDUES == 47
        assert len(rf.FEATURES_ATTENDUES) == 47

    def test_les_artefacts_ont_des_chemins_distincts(self, config):
        assert set(rf.chemins_sortie(config)) & set(rfh.chemins_sortie(config)) == set()


class TestEntrainementFinal:
    """Aucun arret anticipe, exactement 300 arbres."""

    def test_aucun_callback_d_arret(self):
        assert "early_stopping(" not in CODE, (
            "run_final_heure.py pose un callback d'arret anticipe. "
            "L'entrainement final n'a aucune validation sur quoi s'arreter."
        )
        assert "valid_sets" not in CODE, (
            "run_final_heure.py declare un valid_sets. Le modele C s'entraine "
            "sur TOUT le developpement, sans fenetre de validation terminale."
        )

    def test_pipeline_complet_sur_fixture(self, config):
        rapport = rfh.valider_pipeline(config, n_jours=45)
        assert rapport["produits"] == 5
        assert rapport["features"] == 43
        assert rapport["arbres"] == 300
        assert rapport["objective"] == "poisson"
        assert rapport["early_stopping"] is False

    def test_troncature_detectee(self, config, panel):
        """Un booster tronque doit lever, jamais passer en silence."""
        derive = copy.deepcopy(config)
        derive["modele_final_heure"]["num_iterations"] = 20
        travail = rfh.preparer(derive, panel)
        with pytest.raises(ValueError, match="DIVERGENCE"):
            rfh.entrainer_final(derive, travail)

    def test_sha256_reproductible(self, tmp_path, config, panel):
        travail = rfh.preparer(config, panel)
        resultat = rfh.entrainer_final(config, travail)
        chemin, _, condensat = rfh.sauvegarder(
            resultat, tmp_path / "m.txt", tmp_path / "m.json",
        )
        assert len(condensat) == 64
        assert condensat == rfh.sha256_fichier(chemin)
