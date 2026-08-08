"""Tests du premier modèle LightGBM (étape 6b).

Fixtures **synthétiques uniquement** : aucun test ne lit `data/`.

Ce module verrouille en particulier le défaut trouvé pendant la session — les
colonnes `pred_*` des baselines entrant dans les variables explicatives. Elles
ne sont pas des fuites temporelles, mais un modèle qui reçoit la moyenne mobile
en entrée ne peut plus lui être comparé honnêtement, et rien ne le signalerait.
"""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest

from src.config_loader import load_config
from src.models import lightgbm_model as lgbm
from src.models import run_model as rm


@pytest.fixture(scope="module")
def config() -> dict:
    """Configuration réelle du projet."""
    return load_config()


@pytest.fixture
def jeu_factice() -> pd.DataFrame:
    """Panel journalier synthétique, deux produits × 200 jours.

    La cible suit un motif hebdomadaire net : un modèle correct doit le trouver.
    """
    dates = pd.date_range("2025-01-01", periods=200, freq="D")
    lignes = []
    for produit, echelle in (("dense", 100), ("creux", 1)):
        for rang, date in enumerate(dates):
            valeur = echelle * (1 + date.dayofweek)
            lignes.append({
                "produit": produit,
                "date": date,
                "nb_transactions": valeur,
                "jour_semaine": date.dayofweek,
                "creneau": 1,
                "est_ferie": 0,
                "est_ramadan": 0,
                "regime_tarifaire": "sans_objet",
                "lag_1": float(echelle * (1 + (rang - 1) % 7)) if rang else np.nan,
                "pred_persistance": float(echelle * (1 + (rang - 1) % 7)) if rang else np.nan,
                "pred_naif_saisonnier": float(valeur) if rang >= 7 else np.nan,
                "dans_perimetre": True,
                "donnee_suspecte": False,
            })
    table = pd.DataFrame(lignes)
    table["nb_transactions"] = table["nb_transactions"].astype("Int32")
    table["lag_1"] = table["lag_1"].astype("Float32")
    return table


# =============================================================================
# Variables explicatives — le défaut verrouillé
# =============================================================================


class TestColonnesExplicatives:
    def test_la_cible_et_les_marqueurs_sont_exclus(self, jeu_factice, config):
        colonnes = lgbm.colonnes_explicatives(jeu_factice, config)
        for exclue in ("nb_transactions", "date", "dans_perimetre", "donnee_suspecte"):
            assert exclue not in colonnes

    def test_les_colonnes_de_baseline_sont_exclues(self, jeu_factice, config):
        """Le défaut de la session : `pred_moyenne_mobile_4s` captait 41 % du gain.

        Ce ne sont pas des fuites temporelles — toutes sont en passé strict —
        mais elles n'existent pas dans le jeu de l'étape 5, et un modèle qui
        reçoit la moyenne mobile en entrée ne peut plus lui être comparé.
        """
        colonnes = lgbm.colonnes_explicatives(jeu_factice, config)
        fautives = [c for c in colonnes if c.startswith("pred_")]
        assert not fautives, f"colonnes de baseline dans les variables : {fautives}"

    def test_les_vraies_variables_sont_conservees(self, jeu_factice, config):
        colonnes = lgbm.colonnes_explicatives(jeu_factice, config)
        for gardee in ("produit", "lag_1", "jour_semaine", "creneau", "regime_tarifaire"):
            assert gardee in colonnes

    def test_le_prefixe_vient_de_la_configuration(self, jeu_factice, config):
        """Sans le préfixe déclaré, les colonnes fautives repassent — preuve que
        c'est bien la configuration qui pilote, et non un filtre en dur."""
        sans = copy.deepcopy(config)
        sans["modele_lgbm"]["prefixes_exclus"] = []
        colonnes = lgbm.colonnes_explicatives(jeu_factice, sans)
        assert any(c.startswith("pred_") for c in colonnes)


class TestParametres:
    def test_les_cles_de_boucle_ne_partent_pas_a_lightgbm(self, config):
        parametres = lgbm.parametres_lgbm(config)
        for cle in ("num_boost_round", "early_stopping_rounds", "colonnes_exclues",
                    "colonnes_categorielles", "perimetre_entrainement"):
            assert cle not in parametres

    def test_l_objectif_et_la_graine_sont_transmis(self, config):
        parametres = lgbm.parametres_lgbm(config)
        assert parametres["objective"] == config["modelisation"]["objectif"]
        assert parametres["seed"] == config["modelisation"]["random_state"]


class TestCategorielles:
    def test_les_categories_sont_identiques_entre_tranches(self, jeu_factice, config):
        """Retyper chaque tranche séparément produirait des codes différents :
        le modèle apprendrait sur un encodage et prédirait sur un autre."""
        prepare = lgbm.preparer_categorielles(jeu_factice, config)
        avant = prepare[prepare["date"] < "2025-05-01"]
        apres = prepare[prepare["date"] >= "2025-05-01"]
        assert list(avant["produit"].cat.categories) == list(apres["produit"].cat.categories)

    def test_le_produit_redevient_categoriel(self, jeu_factice, config):
        prepare = lgbm.preparer_categorielles(jeu_factice.astype({"produit": str}), config)
        assert isinstance(prepare["produit"].dtype, pd.CategoricalDtype)


class TestPerimetreEntrainement:
    def test_tous_produits_ne_filtre_rien(self, jeu_factice, config):
        assert len(lgbm.filtrer_perimetre_entrainement(jeu_factice, config, "jour")) == len(jeu_factice)

    def test_produits_servis_restreint(self, jeu_factice, config):
        """Aucun produit factice n'est affecté à la maille jour du référentiel :
        le filtre doit donc tout retirer."""
        variante = copy.deepcopy(config)
        variante["modele_lgbm"]["perimetre_entrainement"] = "produits_servis"
        restreint = lgbm.filtrer_perimetre_entrainement(jeu_factice, variante, "jour")
        assert len(restreint) < len(jeu_factice)

    def test_tous_sauf_batch_retire_les_produits_batch(self, jeu_factice, config):
        """La correction de la session : le batch écrasait le gradient."""
        variante = copy.deepcopy(config)
        variante["modele_lgbm"]["perimetre_entrainement"] = "tous_sauf_batch"
        variante["modele_lgbm"]["produits_batch"] = ["dense"]
        restreint = lgbm.filtrer_perimetre_entrainement(jeu_factice, variante, "15min")
        assert set(restreint["produit"].astype(str)) == {"creux"}

    def test_le_perimetre_se_lit_par_maille(self, config):
        """15 min exclut le batch (D-050), le jour le sert (D-005)."""
        assert lgbm.perimetre_de_la_maille(config, "15min") == "tous_sauf_batch"
        assert lgbm.perimetre_de_la_maille(config, "jour") == "tous_produits"

    def test_un_perimetre_inconnu_est_refuse(self, jeu_factice, config):
        variante = copy.deepcopy(config)
        variante["modele_lgbm"]["perimetre_entrainement"] = "au_hasard"
        with pytest.raises(ValueError, match="perimetre_entrainement inconnu"):
            lgbm.filtrer_perimetre_entrainement(jeu_factice, variante, "jour")


class TestMatrice:
    def test_les_nullables_deviennent_des_flottants(self, jeu_factice, config):
        colonnes = lgbm.colonnes_explicatives(jeu_factice, config)
        matrice = lgbm._matrice(jeu_factice, colonnes)
        assert matrice["lag_1"].dtype == np.float32

    def test_un_manquant_ne_devient_jamais_zero(self, jeu_factice, config):
        """Le remplir détruirait le contrat de données : 0 est une absence
        réelle, NA une valeur inconnue."""
        colonnes = lgbm.colonnes_explicatives(jeu_factice, config)
        matrice = lgbm._matrice(jeu_factice, colonnes)
        assert matrice["lag_1"].isna().sum() == jeu_factice["lag_1"].isna().sum()
        assert matrice["lag_1"].isna().any()

    def test_les_categorielles_restent_categorielles(self, jeu_factice, config):
        prepare = lgbm.preparer_categorielles(jeu_factice, config)
        colonnes = lgbm.colonnes_explicatives(prepare, config)
        matrice = lgbm._matrice(prepare, colonnes)
        assert isinstance(matrice["produit"].dtype, pd.CategoricalDtype)


# =============================================================================
# Entraînement
# =============================================================================


class TestEntrainement:
    def test_le_modele_apprend_un_motif_hebdomadaire(self, jeu_factice, config):
        """Contrôle de bon sens : sur un motif déterministe, le modèle doit
        écraser le prédicteur constant."""
        variante = copy.deepcopy(config)
        variante["modele_lgbm"]["num_boost_round"] = 60
        variante["modele_lgbm"]["min_data_in_leaf"] = 5
        prepare = lgbm.preparer_categorielles(jeu_factice, variante)
        train = prepare[prepare["date"] < "2025-06-01"]
        valid = prepare[prepare["date"] >= "2025-06-01"]

        modele, rapport = lgbm.entrainer(train, valid, variante, "jour")
        prevu = lgbm.predire(modele, valid, variante)
        reel = valid["nb_transactions"].astype("Float64").astype("float64").to_numpy()

        mae_modele = float(np.mean(np.abs(prevu - reel)))
        mae_constant = float(np.mean(np.abs(reel.mean() - reel)))
        assert mae_modele < mae_constant
        assert rapport["iterations_retenues"] >= 1

    def test_les_lignes_a_cible_inconnue_sortent_de_l_entrainement(
        self, jeu_factice, config
    ):
        variante = copy.deepcopy(config)
        variante["modele_lgbm"]["num_boost_round"] = 10
        variante["modele_lgbm"]["min_data_in_leaf"] = 5
        avec_trous = lgbm.preparer_categorielles(jeu_factice, variante).copy()
        avec_trous.loc[avec_trous.index[:50], "nb_transactions"] = pd.NA

        train = avec_trous[avec_trous["date"] < "2025-06-01"]
        valid = avec_trous[avec_trous["date"] >= "2025-06-01"]
        _, rapport = lgbm.entrainer(train, valid, variante, "jour")
        assert rapport["lignes_entrainement"] == int(train["nb_transactions"].notna().sum())

    def test_la_prevision_couvre_toutes_les_lignes(self, jeu_factice, config):
        """Y compris celles à cible inconnue : c'est `metrics` qui les exclura."""
        variante = copy.deepcopy(config)
        variante["modele_lgbm"]["num_boost_round"] = 10
        variante["modele_lgbm"]["min_data_in_leaf"] = 5
        prepare = lgbm.preparer_categorielles(jeu_factice, variante)
        train = prepare[prepare["date"] < "2025-06-01"]
        valid = prepare[prepare["date"] >= "2025-06-01"]
        modele, _ = lgbm.entrainer(train, valid, variante, "jour")
        assert len(lgbm.predire(modele, valid, variante)) == len(valid)


class TestImportances:
    def test_le_gain_somme_a_cent_pour_cent(self, jeu_factice, config):
        variante = copy.deepcopy(config)
        variante["modele_lgbm"]["num_boost_round"] = 20
        variante["modele_lgbm"]["min_data_in_leaf"] = 5
        prepare = lgbm.preparer_categorielles(jeu_factice, variante)
        train = prepare[prepare["date"] < "2025-06-01"]
        valid = prepare[prepare["date"] >= "2025-06-01"]
        modele, _ = lgbm.entrainer(train, valid, variante, "jour")

        poids = lgbm.importances(modele, "jour", 1)
        assert poids["gain_pct"].sum() == pytest.approx(100.0, abs=0.1)
        assert not any(v.startswith("pred_") for v in poids["variable"])


# =============================================================================
# Diagnostic des résidus
# =============================================================================


class TestDiagnosticResidus:
    def test_une_prevision_parfaite_donne_une_dispersion_nulle(self):
        reel = pd.Series([10, 20, 30], dtype="Int32")
        diagnostic = lgbm.diagnostic_residus(reel, np.array([10.0, 20.0, 30.0]))
        assert diagnostic["variance_residus"] == pytest.approx(0.0)
        assert diagnostic["variance_pearson"] == pytest.approx(0.0)

    def test_les_lignes_a_cible_inconnue_sont_ecartees(self):
        reel = pd.Series([10, pd.NA, 30], dtype="Int32")
        diagnostic = lgbm.diagnostic_residus(reel, np.array([10.0, 999.0, 30.0]))
        assert diagnostic["n"] == 2
        assert diagnostic["variance_residus"] == pytest.approx(0.0)

    def test_la_surdispersion_se_voit(self):
        """Sous Poisson, la variance de Pearson vaut 1 ; au-delà, surdispersion."""
        rng = np.random.default_rng(42)
        mu = np.full(5000, 20.0)
        surdisperse = rng.negative_binomial(5, 5 / 25, 5000).astype("float64")
        diagnostic = lgbm.diagnostic_residus(pd.Series(surdisperse), mu)
        assert diagnostic["variance_pearson"] > 1.5


# =============================================================================
# Confrontation aux baselines
# =============================================================================


class TestConfrontation:
    @pytest.fixture
    def resultats(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        def bloc(nom: str, mae: float) -> list[dict]:
            return [{
                "maille": "jour", "produit": "p", "baseline": nom, "pli": pli,
                "mae": mae, "rmse": mae * 2, "biais": 0.0, "deviance_poisson": 1.0,
                "mase": mae / 2, "rmsse": 1.0, "valeur_principale": mae / 2,
                "metrique_principale": "mase", "bascule_fallback": False,
                "statut_denominateur": "exploitable", "denominateur_mase": 2.0,
                "part_masquee_pct": 0.0, "n_evalues": 100, "volume_reel": 500.0,
                "actif_en_validation": True, "maille_du_produit": "jour",
                "a_sa_maille": True,
            } for pli in (1, 2, 3, 4)]

        baselines = pd.DataFrame(
            bloc("persistance", 10.0) + bloc("moyenne_mobile_4s", 20.0)
            + bloc("zero", 30.0)
        )
        return baselines, bloc

    def test_un_modele_meilleur_gagne(self, resultats):
        baselines, bloc = resultats
        modele = pd.DataFrame(bloc("lightgbm_6b", 8.0))
        confrontation = rm.confronter(modele, baselines)
        assert confrontation.loc[0, "verdict"] == "gagne"
        assert confrontation.loc[0, "gain_sur_persistance"] == pytest.approx(0.2)
        assert confrontation.loc[0, "gain_sur_moyenne_mobile"] == pytest.approx(0.6)

    def test_un_modele_moins_bon_perd(self, resultats):
        baselines, bloc = resultats
        confrontation = rm.confronter(pd.DataFrame(bloc("lightgbm_6b", 15.0)), baselines)
        assert confrontation.loc[0, "verdict"] == "perd"

    def test_un_ecart_negligeable_egalise(self, resultats):
        """Moins de 2 % : quatre plis ne distinguent pas deux prédicteurs."""
        baselines, bloc = resultats
        confrontation = rm.confronter(pd.DataFrame(bloc("lightgbm_6b", 10.1)), baselines)
        assert confrontation.loc[0, "verdict"] == "égalise"

    def test_les_deux_gains_sont_toujours_produits(self, resultats):
        """Le gain sur la moyenne mobile ne se publie jamais seul."""
        baselines, bloc = resultats
        confrontation = rm.confronter(pd.DataFrame(bloc("lightgbm_6b", 9.0)), baselines)
        for colonne in ("gain_sur_persistance", "gain_sur_moyenne_mobile",
                        "gain_sur_meilleure_baseline"):
            assert colonne in confrontation.columns
            assert confrontation[colonne].notna().all()


class TestTestScelle:
    def test_le_module_n_ouvre_jamais_le_test(self):
        """Contrôle textuel : `charger_test` ne doit apparaître nulle part."""
        from pathlib import Path
        for module in ("src/models/run_model.py", "src/models/lightgbm_model.py"):
            texte = Path(module).read_text(encoding="utf-8")
            appels = [
                ligne for ligne in texte.splitlines()
                if "charger_test(" in ligne and not ligne.strip().startswith("#")
                and "``charger_test()``" not in ligne
            ]
            assert not appels, f"{module} ouvre le jeu de test : {appels}"
