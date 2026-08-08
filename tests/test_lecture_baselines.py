"""Tests des artefacts et des figures de lecture des baselines (étape 6a).

Fixtures **synthétiques uniquement** : aucun test ne lit `data/`, ni les
artefacts de production. Les figures sont écrites dans un dossier temporaire —
un test ne doit jamais polluer `reports/figures/`.

Ce module verrouille le contrat de `resultats_baselines.parquet` et de
`predictions_baselines.parquet`. Le notebook 06a et l'étape 6b lisent ces deux
fichiers : une colonne renommée sans test casserait les deux, silencieusement.
"""

from __future__ import annotations

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")  # aucune fenêtre : les tests tournent sans écran.

from src.config_loader import load_config
from src.evaluation import metrics, visualisation
from src.models import run_baselines as rb

# Colonnes que le notebook 06a et l'étape 6b attendent. Le contrat, pas un
# inventaire : chacune est effectivement lue en aval.
COLONNES_RESULTATS = (
    "produit", "maille", "baseline", "pli",
    "mae", "rmse", "biais", "valeur_principale", "metrique_principale",
    "bascule_fallback", "part_masquee_pct", "n_evalues", "actif_en_validation",
)
COLONNES_PREDICTIONS = (
    "produit", "maille", "date", "baseline", "pli", "prevu", "reel",
)


@pytest.fixture(scope="module")
def config() -> dict:
    """Configuration réelle du projet."""
    return load_config()


@pytest.fixture
def config_figures(config, tmp_path) -> dict:
    """Configuration dont les figures partent dans un dossier temporaire."""
    copie = {**config, "eda": {**config["eda"]}}
    copie["eda"]["figures"] = {**config["eda"]["figures"], "dossier": str(tmp_path)}
    return copie


@pytest.fixture
def validation_factice() -> pd.DataFrame:
    """Fenêtre de validation d'un pli : deux produits × 14 jours × 4 créneaux."""
    dates = pd.date_range("2026-01-05", periods=14, freq="D")
    lignes = [
        {
            "produit": produit,
            "date": date,
            "creneau": creneau,
            "jour_semaine": date.dayofweek,
            "est_ferie": int(date.day == 11),
            "est_ramadan": 0,
            "nb_transactions": 10 * creneau + rang,
            "pred_zero": 0.0,
            "pred_persistance": float(10 * creneau + rang - 1),
            "pred_moyenne_mobile_4s": float(10 * creneau),
        }
        for produit in ("produit_a", "produit_b")
        for rang, date in enumerate(dates)
        for creneau in (1, 2, 3, 4)
    ]
    table = pd.DataFrame(lignes)
    table["nb_transactions"] = table["nb_transactions"].astype("Int32")
    return table


@pytest.fixture
def resultats_factices() -> pd.DataFrame:
    """Tableau de résultats minimal, deux mailles × deux produits × 4 plis."""
    lignes = []
    for maille, produit in (("15min", "dense"), ("jour", "creux")):
        for baseline in ("zero", "persistance", "moyenne_mobile_4s"):
            for pli in (1, 2, 3, 4):
                lignes.append({
                    "maille": maille, "produit": produit, "baseline": baseline, "pli": pli,
                    "mae": 1.0 + pli * 0.1 + (baseline == "zero") * 2,
                    "rmse": 2.0 + pli * 0.1,
                    "biais": -0.5 if baseline == "zero" else 0.1,
                    "deviance_poisson": 0.4,
                    "mase": 0.9 + pli * 0.05,
                    "rmsse": 1.1,
                    "valeur_principale": 0.9 + pli * 0.05,
                    "metrique_principale": "mase",
                    "bascule_fallback": False,
                    "statut_denominateur": "exploitable",
                    "denominateur_mase": 3.0,
                    "part_masquee_pct": 0.4,
                    "n_evalues": 500,
                    "volume_reel": 1000.0 if produit == "dense" else 20.0,
                    "actif_en_validation": True,
                    "maille_du_produit": maille,
                    "a_sa_maille": True,
                })
    return pd.DataFrame(lignes)


# =============================================================================
# Contrat des artefacts
# =============================================================================


class TestPredictionsPersistees:
    """Le format long des prévisions, que consommeront le notebook et l'étape 6b."""

    def test_une_ligne_par_ligne_de_validation_et_par_baseline(self, validation_factice):
        colonnes = {"zero": "pred_zero", "persistance": "pred_persistance",
                    "moyenne_mobile_4s": "pred_moyenne_mobile_4s"}
        long = rb._predictions_du_pli(validation_factice, colonnes, "15min", 2)
        assert len(long) == len(validation_factice) * 3

    def test_les_colonnes_du_contrat_sont_presentes(self, validation_factice):
        colonnes = {"zero": "pred_zero"}
        long = rb._predictions_du_pli(validation_factice, colonnes, "15min", 1)
        manquantes = [c for c in COLONNES_PREDICTIONS if c not in long.columns]
        assert not manquantes, f"colonnes du contrat absentes : {manquantes}"

    def test_le_contexte_calendaire_est_embarque(self, validation_factice):
        """Il évite au notebook toute jointure, donc toute logique en cellule."""
        long = rb._predictions_du_pli(validation_factice, {"zero": "pred_zero"}, "15min", 1)
        for colonne in ("creneau", "jour_semaine", "est_ferie", "est_ramadan"):
            assert colonne in long.columns

    def test_la_valeur_reelle_est_reportee_telle_quelle(self, validation_factice):
        long = rb._predictions_du_pli(validation_factice, {"zero": "pred_zero"}, "15min", 1)
        assert long["reel"].sum() == validation_factice["nb_transactions"].sum()

    def test_une_baseline_absente_du_jeu_est_ignoree(self, validation_factice):
        """Le lissage n'est pas calculé si aucun alpha n'a été ajusté."""
        colonnes = {"zero": "pred_zero", "lissage_exponentiel": "pred_lissage_exponentiel"}
        long = rb._predictions_du_pli(validation_factice, colonnes, "15min", 1)
        assert set(long["baseline"].astype(str)) == {"zero"}

    def test_la_maille_jour_n_a_pas_de_creneau(self, validation_factice):
        """La notion n'y existe pas : la colonne reste absente, pas remplie."""
        sans_creneau = validation_factice.drop(columns=["creneau"])
        long = rb._predictions_du_pli(sans_creneau, {"zero": "pred_zero"}, "jour", 1)
        assert "creneau" not in long.columns

    def test_les_cles_sont_categorielles(self, validation_factice):
        """5,3 millions de lignes : sans catégorielles le fichier serait énorme."""
        long = rb._predictions_du_pli(validation_factice, {"zero": "pred_zero"}, "15min", 1)
        for colonne in ("produit", "baseline", "maille"):
            assert isinstance(long[colonne].dtype, pd.CategoricalDtype)


class TestSauvegardeArtefacts:
    def test_les_deux_fichiers_sont_ecrits_et_relisibles(
        self, config, resultats_factices, validation_factice, tmp_path
    ):
        predictions = rb._predictions_du_pli(
            validation_factice, {"zero": "pred_zero"}, "15min", 1
        )
        copie = {**config, "chemins": {
            **config["chemins"],
            "resultats_baselines": str(tmp_path / "resultats.parquet"),
            "predictions_baselines": str(tmp_path / "predictions.parquet"),
        }}
        produits = rb.sauvegarder_artefacts(copie, resultats_factices, predictions)

        assert set(produits) == {"resultats", "predictions"}
        relu = pd.read_parquet(produits["resultats"])
        manquantes = [c for c in COLONNES_RESULTATS if c not in relu.columns]
        assert not manquantes, f"colonnes du contrat absentes : {manquantes}"
        assert len(relu) == len(resultats_factices)

    def test_sans_predictions_seul_le_resultat_est_ecrit(
        self, config, resultats_factices, tmp_path
    ):
        copie = {**config, "chemins": {
            **config["chemins"],
            "resultats_baselines": str(tmp_path / "resultats.parquet"),
            "predictions_baselines": str(tmp_path / "predictions.parquet"),
        }}
        produits = rb.sauvegarder_artefacts(copie, resultats_factices, pd.DataFrame())
        assert set(produits) == {"resultats"}
        assert not (tmp_path / "predictions.parquet").exists()


# =============================================================================
# Contrôles et synthèses
# =============================================================================


class TestControlerCouverture:
    def test_une_couverture_complete_ne_signale_rien(self, resultats_factices):
        couverture = rb.controler_couverture(
            resultats_factices, {"dense", "creux"},
            ["zero", "persistance", "moyenne_mobile_4s"],
        )
        assert couverture["manquantes"].empty
        assert couverture["hors_couverture"].empty
        assert set(couverture["resume"]["maille"]) == {"15min", "jour"}

    def test_une_combinaison_manquante_est_enumeree(self, resultats_factices):
        """Elle ne se voit pas dans une moyenne : elle la biaise en silence."""
        ampute = resultats_factices[
            ~((resultats_factices["produit"] == "dense")
              & (resultats_factices["baseline"] == "persistance")
              & (resultats_factices["pli"] == 3))
        ]
        couverture = rb.controler_couverture(
            ampute, {"dense", "creux"}, ["zero", "persistance", "moyenne_mobile_4s"]
        )
        assert len(couverture["manquantes"]) == 1
        ligne = couverture["manquantes"].iloc[0]
        assert (ligne["produit"], ligne["baseline"], ligne["pli"]) == ("dense", "persistance", 3)

    def test_un_produit_absent_d_une_maille_n_est_pas_signale(self, resultats_factices):
        """Il n'y existe pas : ce n'est pas une combinaison manquante."""
        couverture = rb.controler_couverture(
            resultats_factices, {"dense", "creux"},
            ["zero", "persistance", "moyenne_mobile_4s"],
        )
        # `creux` n'est évalué qu'au jour, `dense` qu'à 15 min : aucun signalement.
        assert couverture["manquantes"].empty

    def test_un_produit_du_referentiel_jamais_evalue_est_signale(self, resultats_factices):
        couverture = rb.controler_couverture(
            resultats_factices, {"dense", "creux", "fantome"},
            ["zero", "persistance", "moyenne_mobile_4s"],
        )
        assert list(couverture["hors_couverture"]["produit"]) == ["fantome"]


class TestSynthesesDeLecture:
    def test_compter_gagnantes_totalise_les_produits(self, resultats_factices):
        stab = rb.stabilite(resultats_factices)
        barre = rb.barre_a_franchir(stab)
        compte = rb.compter_gagnantes(barre)
        assert compte["produits"].sum() == 2

    def test_produits_representatifs_retient_un_produit_par_maille(self, resultats_factices):
        retenus = rb.produits_representatifs(resultats_factices)
        assert set(retenus["maille"]) == {"15min", "jour"}
        assert len(retenus) == 2

    def test_creneau_de_pic_trouve_le_creneau_le_plus_charge(self, validation_factice):
        long = rb._predictions_du_pli(validation_factice, {"zero": "pred_zero"}, "15min", 1)
        # La cible croît avec le créneau : le pic est le dernier.
        assert rb.creneau_de_pic(long, "produit_a") == 4

    def test_creneau_de_pic_vaut_none_sans_creneau(self, validation_factice):
        """Maille jour : la notion n'existe pas, et la vue métier le dira."""
        sans = validation_factice.drop(columns=["creneau"])
        long = rb._predictions_du_pli(sans, {"zero": "pred_zero"}, "jour", 1)
        assert rb.creneau_de_pic(long, "produit_a") is None

    def test_comparer_jours_calendaires_isole_les_feries(self, validation_factice):
        long = rb._predictions_du_pli(
            validation_factice, {"moyenne_mobile_4s": "pred_moyenne_mobile_4s"}, "15min", 1
        )
        comparaison = rb.comparer_jours_calendaires(long, "moyenne_mobile_4s")
        assert set(comparaison["categorie"]) == {"ordinaire", "férié"}
        assert comparaison.loc[comparaison["categorie"] == "férié", "jours"].iloc[0] == 1
        assert "surcout_vs_ordinaire" in comparaison.columns


# =============================================================================
# Ventilation à deux axes
# =============================================================================


class TestVentilationDeuxAxes:
    @pytest.fixture
    def jeu(self) -> pd.DataFrame:
        return pd.DataFrame({
            "jour_semaine": [0, 0, 1, 1],
            "creneau": [10, 20, 10, 20],
            "nb_transactions": pd.array([10, 10, 10, 10], dtype="Int32"),
            "pred": [10.0, 0.0, 10.0, 10.0],
        })

    def test_la_ventilation_croisee_localise_l_erreur(self, jeu):
        table = metrics.ventiler(jeu, "pred", ["jour_semaine", "creneau"])
        assert len(table) == 4
        cellule = table[(table["jour_semaine"] == 0) & (table["creneau"] == 20)]
        assert cellule["mae"].iloc[0] == pytest.approx(10.0)
        saines = table[~((table["jour_semaine"] == 0) & (table["creneau"] == 20))]
        assert (saines["mae"] == 0).all()

    def test_un_seul_axe_reste_accepte(self, jeu):
        """Extension rétrocompatible : l'appel historique ne change pas."""
        table = metrics.ventiler(jeu, "pred", "creneau")
        assert list(table.columns[:1]) == ["creneau"]
        assert len(table) == 2

    def test_un_axe_absent_leve_une_erreur_explicite(self, jeu):
        with pytest.raises(KeyError, match="ventilation absente"):
            metrics.ventiler(jeu, "pred", ["creneau", "mois"])


# =============================================================================
# Figures
# =============================================================================


class TestFigures:
    """Tests de fumée : la figure se produit, le fichier est écrit."""

    def test_baselines_gagnantes(self, config_figures, resultats_factices):
        stab = rb.stabilite(resultats_factices)
        compte = rb.compter_gagnantes(rb.barre_a_franchir(stab))
        chemin = visualisation.tracer_baselines_gagnantes(compte, config_figures)
        assert chemin.exists() and chemin.stat().st_size > 0

    def test_stabilite_plis(self, config_figures, resultats_factices):
        chemin = visualisation.tracer_stabilite_plis(
            resultats_factices, ["dense", "creux"], config_figures,
            baseline="moyenne_mobile_4s",
        )
        assert chemin.exists()

    def test_vue_metier_avec_creneau(self, config_figures, validation_factice):
        long = rb._predictions_du_pli(
            validation_factice, {"moyenne_mobile_4s": "pred_moyenne_mobile_4s",
                                 "persistance": "pred_persistance"}, "15min", 1
        )
        chemin = visualisation.tracer_vue_metier(
            long, "produit_a", config_figures, creneau=2,
            baselines=["moyenne_mobile_4s", "persistance"],
        )
        assert chemin.exists()

    def test_vue_metier_sans_creneau_bascule_en_journalier(
        self, config_figures, validation_factice
    ):
        """Maille jour : aucun créneau à afficher, la figure le dit (D-003)."""
        sans = validation_factice.drop(columns=["creneau"])
        long = rb._predictions_du_pli(
            sans, {"moyenne_mobile_4s": "pred_moyenne_mobile_4s"}, "jour", 1
        )
        chemin = visualisation.tracer_vue_metier(long, "produit_a", config_figures)
        assert chemin.exists()

    def test_vue_metier_refuse_un_produit_inconnu(self, config_figures, validation_factice):
        long = rb._predictions_du_pli(validation_factice, {"zero": "pred_zero"}, "15min", 1)
        with pytest.raises(ValueError, match="Aucune prediction"):
            visualisation.tracer_vue_metier(long, "produit_inexistant", config_figures)

    def test_journee_type(self, config_figures, validation_factice):
        long = rb._predictions_du_pli(
            validation_factice, {"moyenne_mobile_4s": "pred_moyenne_mobile_4s",
                                 "zero": "pred_zero"}, "15min", 1
        )
        chemin = visualisation.tracer_journee_type_baselines(
            long, ["produit_a", "produit_b"], config_figures
        )
        assert chemin.exists()

    def test_journee_type_refuse_une_maille_sans_creneau(
        self, config_figures, validation_factice
    ):
        sans = validation_factice.drop(columns=["creneau"])
        long = rb._predictions_du_pli(sans, {"zero": "pred_zero"}, "jour", 1)
        long["creneau"] = np.nan
        with pytest.raises(ValueError, match="journée type sans objet"):
            visualisation.tracer_journee_type_baselines(long, ["produit_a"], config_figures)

    def test_distribution_performances(self, config_figures, resultats_factices):
        stab = rb.stabilite(resultats_factices)
        chemin = visualisation.tracer_distribution_performances(
            rb.barre_a_franchir(stab), config_figures
        )
        assert chemin.exists()

    def test_carte_erreur(self, config_figures, validation_factice):
        long = rb._predictions_du_pli(
            validation_factice, {"moyenne_mobile_4s": "pred_moyenne_mobile_4s"}, "15min", 1
        )
        ventilation = metrics.ventiler(
            long, "prevu", ["jour_semaine", "creneau"], colonne_cible="reel"
        )
        chemin = visualisation.tracer_carte_erreur(ventilation, config_figures)
        assert chemin.exists()

    def test_biais_par_produit(self, config_figures, resultats_factices):
        stab = rb.stabilite(resultats_factices)
        chemin = visualisation.tracer_biais_par_produit(
            stab, config_figures, baseline="moyenne_mobile_4s"
        )
        assert chemin.exists()

    def test_regimes_tarifaires(self, config_figures):
        dates = pd.date_range("2025-09-01", periods=120, freq="D")
        volumes = pd.DataFrame({
            "produit": "produit_tarife",
            "date": dates,
            "nb_transactions": pd.array(
                [100 if d < pd.Timestamp("2025-10-26") else 3 for d in dates], dtype="Int32"
            ),
        })
        tarification = pd.DataFrame({
            "produit": ["produit_tarife", "produit_tarife"],
            "date_debut": [pd.Timestamp("2025-01-01"), pd.Timestamp("2025-10-27")],
            "date_fin": [pd.Timestamp("2025-10-26"), pd.NaT],
            "regime_tarifaire": ["frais_nuls", "frais_normaux"],
        })
        chemin = visualisation.tracer_regimes_tarifaires(volumes, tarification, config_figures)
        assert chemin.exists()

    def test_aucune_figure_n_atterrit_dans_reports(self, config_figures, tmp_path):
        """Un test ne doit jamais polluer reports/figures/."""
        assert config_figures["eda"]["figures"]["dossier"] == str(tmp_path)
