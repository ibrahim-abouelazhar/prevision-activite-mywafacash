"""Tests de l'evaluation finale sur le test scelle (etape 12).

Ce que ces tests gardent :

A. **Le modele n'est jamais reentraine.** Aucun appel d'apprentissage n'existe
   dans le module, et son empreinte SHA-256 est inchangee apres evaluation.
B. **Le modele gele est conforme** — 1100 arbres, 47 variables, meme ordre.
C. **Le test est correctement borne** — rien avant 2026-05-18, rien apres
   2026-07-27, et aucune ligne de developpement evaluee comme du test.
D. **Aucune ligne >= 2026-05-18 ne sert a l'entrainement** — la disjonction des
   periodes est verifiee sur les dates reellement presentes.
E. **Le perimetre est celui de l'entrainement** — 13 produits, aucun batch.
F. **Les variables sont les 47 du contrat**, aucune interdite, aucune `pred_*`.
G. **Les previsions sont alignees** sur les observations, ligne a ligne.
H. **Les metriques sont celles du projet**, non redefinies.

Les tests structurels tournent sur une **fixture synthetique** derivee de celle
de l'etape 11, decalee dans la periode de test : ils n'exigent ni les donnees
reelles ni l'artefact entraine. Les tests qui portent sur l'artefact reel sont
marques et se sautent proprement s'il est absent.
"""

from __future__ import annotations

import io
import json
import tokenize
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config_loader import load_config
from src.evaluation import metrics
from src.models import evaluate_final as ef
from src.models import run_final as rf

_CHEMIN_MODULE = Path("src/models/evaluate_final.py")
SOURCE = _CHEMIN_MODULE.read_text(encoding="utf-8")


def _code_seul(source: str) -> str:
    """Le source prive de ses commentaires et de ses litteraux.

    Meme motif que dans `tests/test_run_final.py` : les garde-fous textuels
    cherchent des APPELS interdits. Sans ce filtrage ils se declencheraient sur
    la prose du module — qui explique justement qu'il n'entraine rien.
    """
    morceaux = []
    for jeton in tokenize.generate_tokens(io.StringIO(source).readline):
        if jeton.type in (tokenize.COMMENT, tokenize.STRING):
            continue
        if jeton.type == getattr(tokenize, "FSTRING_MIDDLE", None):
            continue
        morceaux.append(jeton.string)
    return "\n".join(morceaux)


CODE = _code_seul(SOURCE)


@pytest.fixture(scope="module")
def config() -> dict:
    return load_config()


@pytest.fixture(scope="module")
def panel_test(config) -> pd.DataFrame:
    """Fixture synthetique placee DANS la periode de test.

    Reutilise `run_final.fixture_synthetique` — meme schema, memes 47 variables,
    memes libelles servis a 15 minutes — mais demarre a `date_debut_test`. Elle
    permet de tester les garde-fous du test sans les donnees reelles.
    """
    debut = str(config["decoupage"]["date_debut_test"])
    return rf.fixture_synthetique(config, n_jours=10, date_debut=debut)


@pytest.fixture(scope="module")
def panel_developpement(config) -> pd.DataFrame:
    """Fixture synthetique placee dans le developpement, avant le test."""
    return rf.fixture_synthetique(config, n_jours=20, date_debut="2025-01-01")


# --- A. Aucun apprentissage -----------------------------------------------------


class TestAucunApprentissage:
    """Le module ne peut pas entrainer : il n'en a pas les moyens."""

    @pytest.mark.parametrize(
        "appel",
        ["lgb.train", "train(", "entrainer_final", ".fit(", "LGBMRegressor",
         "LGBMClassifier", "optuna", "create_study"],
    )
    def test_aucun_appel_d_apprentissage(self, appel):
        """Aucune fonction d'entrainement ni d'optimisation dans le code."""
        assert appel not in CODE, (
            f"L'evaluation finale ne doit contenir aucun apprentissage : {appel!r} "
            "trouve dans le code. Le modele est GELE ; il est relu, pas reconstruit."
        )

    def test_pas_d_appel_a_entrainer_de_lightgbm_model(self):
        """`lightgbm_model.entrainer` n'est jamais appele."""
        assert "lgbm.entrainer" not in CODE, (
            "`lightgbm_model.entrainer` entrainerait un nouveau modele."
        )

    def test_le_module_ne_sauvegarde_jamais_le_modele(self):
        """Aucun `save_model` : l'artefact ne doit pas etre reecrit."""
        assert "save_model" not in CODE, (
            "L'evaluation ne doit jamais reecrire l'artefact gele."
        )

    def test_empreinte_detecte_une_modification(self, tmp_path):
        """`verifier_modele_intact` leve si le fichier a change."""
        chemin = tmp_path / "modele.txt"
        chemin.write_text("modele initial", encoding="utf-8")
        initiale = ef.empreinte(chemin)

        assert ef.verifier_modele_intact(chemin, initiale)["intact"] is True

        chemin.write_text("modele modifie", encoding="utf-8")
        with pytest.raises(RuntimeError, match="MODIFIE PENDANT L'EVALUATION"):
            ef.verifier_modele_intact(chemin, initiale)

    def test_empreinte_stable_sans_modification(self, tmp_path):
        """La meme lecture donne deux fois la meme empreinte."""
        chemin = tmp_path / "modele.txt"
        chemin.write_text("contenu", encoding="utf-8")
        assert ef.empreinte(chemin) == ef.empreinte(chemin)


# --- B. Conformite du modele gele -----------------------------------------------


class TestModeleGele:
    """1100 arbres, 47 variables, meme ordre — sinon rien n'est calcule."""

    def test_modele_absent_leve(self, config, tmp_path):
        """Un artefact manquant interrompt l'evaluation."""
        with pytest.raises(FileNotFoundError, match="introuvable"):
            ef.charger_modele_gele(config, tmp_path / "absent.txt")

    def test_modele_illisible_leve(self, config, tmp_path):
        """Un artefact corrompu interrompt l'evaluation."""
        chemin = tmp_path / "corrompu.txt"
        chemin.write_text("ceci n'est pas un booster LightGBM", encoding="utf-8")
        with pytest.raises(ValueError, match="illisible"):
            ef.charger_modele_gele(config, chemin)

    def test_artefact_reel_conforme(self, config):
        """L'artefact reel porte 1100 arbres et 47 variables ordonnees."""
        chemin = rf.chemins_sortie(config)[0]
        if not chemin.exists():
            pytest.skip("Modele final non entraine.")

        modele, rapport = ef.charger_modele_gele(config)
        assert rapport["arbres"] == 1100
        assert rapport["n_features"] == 47
        assert tuple(modele.feature_name()) == rf.FEATURES_ATTENDUES
        assert rapport["ordre_features_conforme"] is True

    def test_metadonnees_coherentes_avec_le_booster(self, config):
        """Les metadonnees et le booster decrivent le meme modele."""
        chemin, chemin_meta = rf.chemins_sortie(config)
        if not (chemin.exists() and chemin_meta.exists()):
            pytest.skip("Artefacts du modele final absents.")

        modele, _ = ef.charger_modele_gele(config)
        metadonnees = ef.charger_metadonnees(config)
        assert list(metadonnees["features"]) == list(modele.feature_name())
        assert metadonnees["arbres_construits"] == modele.num_trees()
        assert metadonnees["n_produits"] == 13
        assert metadonnees["n_features"] == 47
        assert metadonnees["early_stopping"] is False


# --- C et D. Bornes du test et disjonction --------------------------------------


class TestBornesDuTest:
    """Le test est exactement 2026-05-18 -> 2026-07-27, et rien d'autre."""

    def test_bornes_conformes(self, config, panel_test):
        rapport = ef.verifier_bornes_test(config, panel_test)
        debut = pd.Timestamp(config["decoupage"]["date_debut_test"])
        assert pd.Timestamp(rapport["min_date_test"]) >= debut
        assert pd.Timestamp(rapport["max_date_test"]) <= ef.borne_fin_test(config) + pd.Timedelta(days=1)
        assert rapport["bornes_conformes"] is True

    def test_ligne_anterieure_refusee(self, config, panel_test, panel_developpement):
        """Une ligne de developpement evaluee comme du test est une contamination."""
        melange = pd.concat([panel_developpement.head(5), panel_test], ignore_index=True)
        with pytest.raises(PermissionError, match="CONTAMINATION DU TEST"):
            ef.verifier_bornes_test(config, melange)

    def test_test_vide_refuse(self, config, panel_test):
        with pytest.raises(ValueError, match="vide"):
            ef.verifier_bornes_test(config, panel_test.head(0))

    def test_ligne_posterieure_a_la_source_refusee(self, config, panel_test):
        """Une ligne au-dela de `donnees.date_fin` sort de la periode couverte."""
        tardif = panel_test.head(3).copy()
        tardif["date"] = ef.borne_fin_test(config) + pd.Timedelta(days=30)
        with pytest.raises(ValueError, match="deborde"):
            ef.verifier_bornes_test(config, pd.concat([panel_test, tardif]))


class TestDisjonction:
    """Aucune ligne >= 2026-05-18 n'a servi a l'entrainement."""

    def test_disjonction_verifiee(self, panel_developpement, panel_test):
        rapport = ef.verifier_disjonction(panel_developpement, panel_test)
        assert rapport["disjonction_verifiee"] is True
        assert pd.Timestamp(rapport["max_date_developpement"]) < pd.Timestamp(
            rapport["min_date_test"]
        )

    def test_chevauchement_refuse(self, panel_test):
        """Un developpement qui deborde sur le test est une fuite temporelle."""
        with pytest.raises(PermissionError, match="FUITE TEMPORELLE"):
            ef.verifier_disjonction(panel_test, panel_test)

    def test_entrainement_reel_anterieur_au_test(self, config):
        """Les metadonnees attestent que l'entrainement s'arrete avant le test."""
        chemin_meta = rf.chemins_sortie(config)[1]
        if not chemin_meta.exists():
            pytest.skip("Metadonnees absentes.")

        metadonnees = ef.charger_metadonnees(config)
        fin = pd.Timestamp(metadonnees["periode_entrainement"]["fin"])
        debut_test = pd.Timestamp(config["decoupage"]["date_debut_test"])
        assert fin < debut_test, (
            "Le modele final aurait appris sur la periode de test."
        )
        assert metadonnees["test_scelle"]["test_ouvert"] is False


# --- E. Perimetre ---------------------------------------------------------------


class TestPerimetre:
    """13 produits servis a 15 minutes, aucun batch."""

    def test_perimetre_conforme(self, config, panel_test):
        rapport = ef.verifier_perimetre_test(config, panel_test)
        assert rapport["n_produits"] == 13
        assert rapport["aucun_produit_batch"] is True
        assert rapport["perimetre"] == "produits_servis"

    def test_produit_etranger_refuse(self, config, panel_test):
        """Un produit servi a une autre maille n'a rien a faire ici."""
        intrus = panel_test.head(10).copy()
        intrus["produit"] = "Virement reçu"  # servi a la maille jour
        melange = pd.concat([panel_test, intrus], ignore_index=True)
        with pytest.raises(ValueError, match="Perimetre viole"):
            ef.verifier_perimetre_test(config, melange)

    def test_effectif_different_refuse(self, config, panel_test):
        """12 produits au lieu de 13 doit etre signale, jamais corrige."""
        premier = sorted(panel_test["produit"].unique())[0]
        ampute = panel_test[panel_test["produit"] != premier]
        with pytest.raises(ValueError, match="Perimetre viole"):
            ef.verifier_perimetre_test(config, ampute)

    def test_meme_perimetre_qu_a_l_entrainement(self, config, panel_test):
        """Le filtrage passe par la MEME fonction que l'entrainement.

        `run_final.preparer` applique le perimetre puis ecarte les cibles
        inconnues ; on compare donc les produits retenus, pas les lignes.
        """
        from src.models import lightgbm_model as lgbm

        restreint = ef.restreindre_perimetre(config, panel_test)
        attendu = lgbm.filtrer_perimetre_entrainement(panel_test, config, ef.MAILLE)
        assert set(restreint["produit"].astype(str).unique()) == set(
            attendu["produit"].astype(str).unique()
        )


# --- F. Variables ---------------------------------------------------------------


class TestFeatures:
    """47 variables, meme ordre, aucune interdite."""

    def test_features_conformes(self, config, panel_test):
        rapport = ef.verifier_features_test(
            config, panel_test, list(rf.FEATURES_ATTENDUES),
        )
        assert rapport["n_features"] == 47
        assert rapport["ordre_conforme"] is True
        assert rapport["cible_absente_de_X"] is True
        assert rapport["aucune_pred_dans_X"] is True

    def test_cible_jamais_dans_X(self, config, panel_test):
        from src.models import lightgbm_model as lgbm

        colonnes = lgbm.colonnes_explicatives(panel_test, config)
        assert ef.COLONNE_CIBLE not in colonnes

    def test_colonnes_pred_exclues(self, config, panel_test):
        """Les `pred_*` des baselines n'entrent jamais dans X."""
        from src.models import lightgbm_model as lgbm

        avec_pred = panel_test.assign(
            pred_moyenne_mobile_4s=1.0, pred_naif_saisonnier=2.0,
        )
        colonnes = lgbm.colonnes_explicatives(avec_pred, config)
        assert not any(c.startswith("pred_") for c in colonnes)
        rapport = ef.verifier_features_test(
            config, avec_pred, list(rf.FEATURES_ATTENDUES),
        )
        assert rapport["aucune_pred_dans_X"] is True

    def test_ordre_different_refuse(self, config, panel_test):
        """Un ordre different doit lever : LightGBM lit par position."""
        permute = list(rf.FEATURES_ATTENDUES)
        permute[1], permute[2] = permute[2], permute[1]
        with pytest.raises(ValueError, match="ne correspondent pas|DIVERGENCE"):
            ef.verifier_features_test(config, panel_test, permute)

    def test_variable_manquante_refusee(self, config, panel_test):
        """Une variable absente du test interrompt l'evaluation."""
        ampute = panel_test.drop(columns=["lag_1"])
        with pytest.raises(ValueError, match="DIVERGENCE|ne correspondent pas"):
            ef.verifier_features_test(config, ampute, list(rf.FEATURES_ATTENDUES))


# --- G. Alignement des previsions -----------------------------------------------


class TestPrevisions:
    """Les previsions correspondent ligne a ligne aux observations.

    Ces deux tests exigent les DONNEES REELLES, et non la fixture synthetique :
    les libelles factices de la fixture sont inconnus de l'encodage categoriel du
    modele gele, que LightGBM refuse a juste titre. Ils portent sur un petit
    echantillon du DEVELOPPEMENT — jamais sur le test, qu'aucun test unitaire ne
    doit ouvrir.
    """

    @staticmethod
    def _echantillon_developpement(config, n: int = 400):
        """Quelques lignes reelles du developpement, deja typees."""
        chemin = Path(config["chemins"]["features"][ef.MAILLE])
        if not chemin.exists():
            pytest.skip("Jeu de variables 15 min absent.")

        from src.models import data_preparation as prep
        from src.models import lightgbm_model as lgbm

        df = prep.charger_variables(config, ef.MAILLE)
        developpement = prep.decouper_developpement(config, df)
        travail = lgbm.preparer_categorielles(
            ef.restreindre_perimetre(config, developpement), config,
        )
        return travail.tail(n)

    def test_alignement_et_longueur(self, config):
        chemin = rf.chemins_sortie(config)[0]
        if not chemin.exists():
            pytest.skip("Modele final non entraine.")

        modele, _ = ef.charger_modele_gele(config)
        travail = self._echantillon_developpement(config)
        previsions = ef.predire_test(modele, travail, list(modele.feature_name()))

        assert len(previsions) == len(travail), (
            "Une prevision par ligne evaluee, sans exception."
        )
        assert np.all(np.isfinite(previsions))
        assert np.all(previsions >= 0), "Un objectif Poisson ne predit pas de negatif."

    def test_previsions_deterministes(self, config):
        """Deux appels sur les memes lignes donnent le meme resultat."""
        chemin = rf.chemins_sortie(config)[0]
        if not chemin.exists():
            pytest.skip("Modele final non entraine.")

        modele, _ = ef.charger_modele_gele(config)
        travail = self._echantillon_developpement(config)
        features = list(modele.feature_name())
        premier = ef.predire_test(modele, travail, features)
        second = ef.predire_test(modele, travail, features)
        np.testing.assert_allclose(premier, second)

    def test_variable_absente_refusee(self, config, panel_test):
        """Predire sans toutes les variables du modele doit lever."""
        class BoosterFactice:
            def predict(self, matrice):  # pragma: no cover - jamais atteint
                return np.zeros(len(matrice))

        with pytest.raises(ValueError, match="Variables absentes"):
            ef.predire_test(
                BoosterFactice(), panel_test.drop(columns=["lag_1"]),
                list(rf.FEATURES_ATTENDUES),
            )


# --- H. Metriques ---------------------------------------------------------------


class TestMetriques:
    """Les metriques sont celles du projet, pas de nouvelles definitions."""

    def test_aucune_redefinition_de_metrique(self):
        """Le module ne redefinit ni MAE, ni RMSE, ni MASE, ni biais."""
        for interdite in ("def mae", "def rmse", "def mase", "def rmsse", "def biais"):
            assert interdite not in CODE, (
                f"{interdite!r} redefinit une metrique du projet. Toutes doivent "
                "venir de src/evaluation/metrics.py, inchange."
            )

    def test_smape_absent_du_protocole(self):
        """Le SMAPE est explicitement ecarte par le projet ; il n'est pas calcule."""
        assert "def smape" not in CODE
        assert "smape" not in ef.METRIQUES

    def test_metriques_identiques_au_backtesting(self):
        """Le jeu de metriques est celui de l'etape 10."""
        from src.models import run_backtest_objectifs as rbo

        assert set(ef.METRIQUES) == set(rbo.METRIQUES), (
            "L'evaluation finale doit mesurer exactement ce que mesurait le "
            "backtesting, sans quoi les deux chiffres ne sont pas comparables."
        )

    def test_calcul_conforme_a_metrics(self):
        """MAE, RMSE et biais calcules a la main correspondent a `metrics`."""
        reel = np.array([0.0, 1.0, 4.0, 2.0, 3.0])
        prevu = np.array([0.5, 1.5, 3.0, 2.0, 2.0])

        assert metrics.mae(reel, prevu) == pytest.approx(np.mean(np.abs(prevu - reel)))
        assert metrics.rmse(reel, prevu) == pytest.approx(
            np.sqrt(np.mean((prevu - reel) ** 2))
        )
        assert metrics.biais(reel, prevu) == pytest.approx(np.mean(prevu - reel))

    def test_mase_divise_par_le_denominateur_d_entrainement(self):
        """Le MASE est bien MAE / denominateur, et le denominateur est fourni."""
        reel = pd.Series([1.0, 2.0, 3.0, 4.0])
        prevu = pd.Series([1.5, 2.5, 2.5, 3.5])
        mesures = metrics.evaluer(reel, prevu, denominateur=2.0)
        assert mesures["mase"] == pytest.approx(mesures["mae"] / 2.0)
        assert mesures["rmsse"] == pytest.approx(mesures["rmse"] / 2.0)

    def test_denominateur_instable_bascule(self, config):
        """Un denominateur sous le seuil bascule vers la deviance de Poisson."""
        mesures = metrics.evaluer(
            pd.Series([1.0, 2.0]), pd.Series([1.0, 2.0]),
            denominateur=0.001, statut_denominateur="instable", config=config,
        )
        assert mesures["bascule_fallback"] is True
        assert mesures["metrique_principale"] == "deviance_poisson"

    def test_cibles_masquees_exclues(self):
        """Un `NA` de cible sort du calcul, il n'est jamais compte comme zero."""
        reel = pd.Series([1.0, pd.NA, 3.0], dtype="Float64")
        prevu = pd.Series([1.0, 99.0, 3.0], dtype="float64")
        mesures = metrics.evaluer(reel, prevu)
        assert mesures["n_evalues"] == 2
        assert mesures["n_cible_masquee"] == 1
        assert mesures["mae"] == pytest.approx(0.0), (
            "La ligne masquee ne doit pas polluer l'erreur."
        )

    def test_agregation_non_ponderee_par_defaut(self):
        """La convention globale est la moyenne non ponderee, comme l'etape 10."""
        tableau = pd.DataFrame({
            "produit": ["a", "b"],
            "actif_en_validation": [True, True],
            "mae": [1.0, 3.0],
            "volume_reel": [10.0, 1000.0],
        })
        assert ef.metriques_globales(tableau)["mae"] == pytest.approx(2.0)

    def test_produits_inactifs_exclus_de_l_agregation(self):
        """Un produit sans transaction est marque, et sort de la moyenne (D-026)."""
        tableau = pd.DataFrame({
            "produit": ["a", "b"],
            "actif_en_validation": [True, False],
            "mae": [2.0, 0.0],
            "volume_reel": [10.0, 0.0],
        })
        assert ef.metriques_globales(tableau)["mae"] == pytest.approx(2.0)

    def test_gain_relatif_signe(self):
        """Gain positif quand le modele reduit l'erreur."""
        assert metrics.gain_relatif(4.0, 3.0) == pytest.approx(0.25)
        assert metrics.gain_relatif(3.0, 4.0) == pytest.approx(-1 / 3)
        assert np.isnan(metrics.gain_relatif(0.0, 1.0))


# --- Comparaisons et diagnostics ------------------------------------------------


class TestComparaisons:
    """Baselines et backtesting : aucune reference inventee."""

    def test_aucune_baseline_nouvelle(self, config):
        """Les baselines evaluees sont celles declarees en configuration."""
        from src.models import baseline as bl

        declarees = set(bl.colonnes_de_prevision(config))
        assert declarees == set(config["baselines"]["liste"])
        assert ef.BASELINE_DECISION in declarees

    def test_baseline_de_decision_est_celle_du_projet(self, config):
        """La barre metier est bien `moyenne_mobile_4s`."""
        assert ef.BASELINE_DECISION == config["metriques"]["baseline_de_reference"]

    def test_reference_backtesting_non_recalculee(self):
        """Les chiffres du backtesting viennent du rapport publie."""
        assert ef.BACKTESTING_POISSON["mae"] == pytest.approx(2.403)
        assert ef.BACKTESTING_POISSON["mase"] == pytest.approx(0.856)
        assert ef.BACKTESTING_POISSON["rmsse"] == pytest.approx(1.569)

    def test_comparaison_backtesting_calcule_les_ecarts(self):
        table = ef.comparer_au_backtesting({"mae": 2.5, "mase": 0.9})
        ligne = table[table["metrique"] == "mae"].iloc[0]
        assert ligne["ecart"] == pytest.approx(2.5 - 2.403, abs=1e-4)

    def test_comparaison_baselines_gain_positif(self):
        """Un modele meilleur que la baseline affiche un gain positif."""
        baselines = pd.DataFrame([{"modele": "moyenne_mobile_4s", "mae": 4.0, "mase": 1.2}])
        table = ef.comparer_aux_baselines({"mae": 3.0, "mase": 0.9}, baselines)
        ligne = table[table["modele"] == "moyenne_mobile_4s"].iloc[0]
        assert ligne["gain_mae_pct"] == pytest.approx(25.0)
        assert "lightgbm_final" in set(table["modele"])


class TestBiais:
    """Le biais est diagnostique, jamais corrige."""

    def test_aucune_correction_de_biais(self):
        for interdite in ("recalage", "corriger_biais", "calibrer", "* facteur"):
            assert interdite not in CODE, (
                f"{interdite!r} corrigerait le biais apres avoir vu le test."
            )

    def test_comptes_sous_et_sur_estimation(self):
        tableau = pd.DataFrame({
            "produit": ["a", "b", "c"],
            "actif_en_validation": [True, True, True],
            "biais": [-0.5, 0.3, -0.1],
            "volume_reel": [100.0, 50.0, 20.0],
            "n_evalues": [100, 50, 20],
        })
        rapport = ef.analyser_biais(tableau)
        assert rapport["n_sous_estimes"] == 2
        assert rapport["n_sur_estimes"] == 1
        assert rapport["n_produits"] == 3

    def test_biais_relatif_rapporte_a_la_moyenne(self):
        """Le biais relatif divise par la moyenne reelle du produit."""
        tableau = pd.DataFrame({
            "produit": ["a"],
            "actif_en_validation": [True],
            "biais": [-0.5],
            "volume_reel": [100.0],
            "n_evalues": [100],
        })
        table = ef.tableau_biais_par_produit(tableau)
        assert table["moyenne_reelle"].iloc[0] == pytest.approx(1.0)
        assert table["biais_relatif_pct"].iloc[0] == pytest.approx(-50.0)


class TestClassementProduits:
    """Aucun produit faible ne disparait derriere la moyenne."""

    def test_verdict_sur_le_mase(self):
        tableau = pd.DataFrame({
            "produit": ["bon", "mauvais"],
            "actif_en_validation": [True, True],
            "mase": [0.7, 1.4],
            "mae": [1.0, 2.0],
            "biais": [0.0, 0.0],
            "volume_reel": [100.0, 100.0],
            "n_evalues": [100, 100],
        })
        table = ef.classer_produits(tableau)
        verdicts = dict(zip(table["produit"], table["verdict"]))
        assert verdicts["bon"] == "performant"
        assert verdicts["mauvais"] == "faible"

    def test_tous_les_produits_actifs_sont_presents(self):
        """Le classement n'ecarte aucun produit actif."""
        tableau = pd.DataFrame({
            "produit": [f"p{i}" for i in range(13)],
            "actif_en_validation": [True] * 13,
            "mase": np.linspace(0.5, 1.5, 13),
            "mae": np.ones(13),
            "biais": np.zeros(13),
            "volume_reel": np.full(13, 100.0),
            "n_evalues": np.full(13, 100),
        })
        assert len(ef.classer_produits(tableau)) == 13


# --- Ouverture du test ----------------------------------------------------------


class TestOuvertureDuTest:
    """Le test ne s'ouvre que sur confirmation explicite et motive."""

    def test_main_refuse_sans_confirmation(self):
        with pytest.raises(PermissionError, match="je-confirme-evaluation-finale"):
            ef.main(je_confirme_evaluation_finale=False)

    def test_charger_test_exige_un_motif(self, config, panel_test):
        from src.models import data_preparation as prep

        with pytest.raises(PermissionError, match="motif"):
            prep.charger_test(config, panel_test, True, motif="")

    def test_charger_test_exige_la_confirmation(self, config, panel_test):
        from src.models import data_preparation as prep

        with pytest.raises(PermissionError, match="scelle"):
            prep.charger_test(config, panel_test, False, motif="essai")

    def test_motif_journalise_non_vide(self):
        """Le module fournit un motif explicite a l'ouverture."""
        assert ef.MOTIF_OUVERTURE.strip()
        assert "evaluation finale" in ef.MOTIF_OUVERTURE.lower()

    def test_ouverture_unique_dans_le_module(self):
        """Le test n'est ouvert qu'UNE fois, en un seul endroit du code."""
        assert CODE.count("charger_test") == 1, (
            "Le test scelle ne doit etre ouvert qu'a un seul endroit."
        )

    def test_seul_module_de_modelisation_a_ouvrir_le_test(self):
        """`evaluate_final` est le SEUL module de `src/models/` a ouvrir le test.

        Contre-partie de l'exemption accordee dans
        `tests/test_modele.py::TestTestScelle` : celle-ci autorise ce module a
        appeler `charger_test`, celui-ci verifie qu'aucun autre ne le fait. Les
        deux tests forment la paire — sans ce second, l'exemption pourrait
        s'elargir sans que rien ne le signale.
        """
        import ast

        # `evaluate_final_heure.py` est l'evaluation finale du modele C, et il
        # est exempte pour EXACTEMENT la meme raison que celui du modele A : il
        # est le module d'evaluation finale de son modele. L'exemption ne
        # s'elargit pas — elle nomme un second module d'evaluation finale, elle
        # n'ouvre pas la porte aux modules d'entrainement, qui restent tous
        # soumis au controle.
        exemptes = {
            "data_preparation.py", "evaluate_final.py", "evaluate_final_heure.py",
        }
        # Le controle porte sur l'ARBRE SYNTAXIQUE : seul un veritable appel
        # compte. Un balayage textuel se declenchait sur les chaines qui NOMMENT
        # l'appel pour le rechercher — la liste `APPELS_TEST_INTERDITS` de
        # `audit_final_freeze.py`, l'outil qui audite justement son absence.
        fautifs = []
        for module in Path("src/models").glob("*.py"):
            if module.name in exemptes:
                continue
            for noeud in ast.walk(ast.parse(module.read_text(encoding="utf-8"))):
                if not isinstance(noeud, ast.Call):
                    continue
                fonction = noeud.func
                nom = (
                    fonction.attr if isinstance(fonction, ast.Attribute)
                    else fonction.id if isinstance(fonction, ast.Name)
                    else None
                )
                if nom == "charger_test":
                    fautifs.append(module.as_posix())
        assert not fautifs, f"Ces modules ouvrent aussi le test : {sorted(set(fautifs))}"
