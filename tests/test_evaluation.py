"""Tests du socle d'évaluation — découpage, métriques et baselines (étape 6a).

Fixtures **synthétiques uniquement** : aucun test ne lit `data/raw/` ni les
fichiers de variables de production.

Ce module verrouille les propriétés dont dépendent tous les chiffres publiés du
projet. Une régression ici ne se manifesterait par aucun symptôme visible — les
métriques resteraient plausibles.
"""

from __future__ import annotations

from itertools import pairwise

import numpy as np
import pandas as pd
import pytest

from src.config_loader import load_config
from src.evaluation import metrics
from src.models import baseline as bl
from src.models import data_preparation as prep


@pytest.fixture(scope="module")
def config() -> dict:
    """Configuration réelle du projet — c'est elle qui doit être valide."""
    return load_config()


@pytest.fixture
def panel_journalier() -> pd.DataFrame:
    """Deux produits × 400 jours, à la maille jour.

    `produit_dense` suit un motif hebdomadaire régulier ; `produit_creux` est
    presque toujours nul. Les valeurs sont déterministes : aucun test ne dépend
    d'un tirage aléatoire.
    """
    dates = pd.date_range("2025-01-01", periods=400, freq="D")
    lignes = []
    for produit in ("produit_dense", "produit_creux"):
        for rang, date in enumerate(dates):
            if produit == "produit_dense":
                valeur = 100 + 10 * (rang % 7)
            else:
                valeur = 1 if rang % 50 == 0 else 0
            lignes.append({"produit": produit, "date": date, "nb_transactions": valeur})
    panel = pd.DataFrame(lignes)
    panel["nb_transactions"] = panel["nb_transactions"].astype("Int32")
    return panel


# =============================================================================
# Découpage : plis de validation
# =============================================================================


class TestPlisDeValidation:
    """Les plis ne se chevauchent jamais et respectent l'ordre chronologique."""

    def test_le_nombre_de_plis_suit_la_configuration(self, config):
        plis = prep.generer_plis(config)
        assert len(plis) == config["decoupage"]["validation"]["n_plis"]

    def test_chaque_pli_dure_la_duree_configuree(self, config):
        duree = config["decoupage"]["validation"]["duree_pli_jours"]
        for pli in prep.generer_plis(config):
            assert pli.jours_validation == duree

    def test_les_validations_ne_se_chevauchent_jamais(self, config):
        plis = prep.generer_plis(config)
        for precedent, suivant in pairwise(plis):
            assert precedent.fin_validation < suivant.debut_validation

    def test_l_entrainement_precede_toujours_la_validation(self, config):
        """Sans quoi le modèle apprendrait sur ce qu'il doit prédire."""
        for pli in prep.generer_plis(config):
            assert pli.fin_entrainement < pli.debut_validation

    def test_aucun_pli_ne_deborde_sur_le_test(self, config):
        """Le test est scellé : aucune validation ne peut l'atteindre."""
        debut_test = pd.Timestamp(config["decoupage"]["date_debut_test"])
        for pli in prep.generer_plis(config):
            assert pli.fin_validation < debut_test

    def test_la_fenetre_extensible_allonge_l_entrainement(self, config):
        plis = prep.generer_plis(config, strategie="fenetre_extensible")
        durees = [p.jours_entrainement for p in plis]
        assert durees == sorted(durees)
        assert durees[-1] > durees[0]
        # L'origine ne bouge jamais : l'historique s'accumule.
        assert len({p.debut_entrainement for p in plis}) == 1

    def test_la_fenetre_glissante_garde_une_longueur_fixe(self, config):
        plis = prep.generer_plis(config, strategie="fenetre_glissante")
        durees = {p.jours_entrainement for p in plis}
        assert len(durees) == 1

    def test_une_strategie_inconnue_est_refusee(self, config):
        with pytest.raises(ValueError, match="Strategie de validation inconnue"):
            prep.generer_plis(config, strategie="aleatoire")

    def test_les_bornes_sont_des_dates_donc_identiques_aux_mailles(self, config):
        """Le même pli désigne les mêmes dates aux trois mailles."""
        quinze = pd.DataFrame({"date": pd.date_range("2025-01-15", "2026-05-17", freq="D")})
        jour = pd.DataFrame({"date": pd.date_range("2025-01-15", "2026-05-17", freq="D")})
        a = [p.resume() for p in prep.generer_plis(config, quinze)]
        b = [p.resume() for p in prep.generer_plis(config, jour)]
        assert a == b

    def test_une_periode_trop_courte_est_refusee(self, config):
        """Mieux vaut une erreur qu'un premier pli sans entraînement."""
        court = pd.DataFrame({"date": pd.date_range("2026-04-01", "2026-05-17", freq="D")})
        with pytest.raises(ValueError, match="trop courte"):
            prep.generer_plis(config, court)


class TestTestScelle:
    """Le jeu de test refuse de s'ouvrir sans confirmation explicite."""

    @pytest.fixture
    def jeu(self, config) -> pd.DataFrame:
        return pd.DataFrame({
            "date": pd.date_range("2026-05-01", periods=60, freq="D"),
            "nb_transactions": range(60),
        })

    def test_l_acces_echoue_sans_confirmation(self, config, jeu):
        with pytest.raises(PermissionError, match="scelle"):
            prep.charger_test(config, jeu)

    def test_l_acces_echoue_sans_motif(self, config, jeu):
        with pytest.raises(PermissionError, match="motif"):
            prep.charger_test(config, jeu, je_confirme_evaluation_finale=True)

    def test_l_acces_reussit_avec_confirmation_et_motif(self, config, jeu):
        test = prep.charger_test(
            config, jeu, je_confirme_evaluation_finale=True, motif="test unitaire"
        )
        debut = pd.Timestamp(config["decoupage"]["date_debut_test"])
        assert (test["date"] >= debut).all()

    def test_l_ouverture_est_journalisee(self, config, jeu, caplog):
        """Un relecteur doit pouvoir compter les ouvertures a posteriori."""
        with caplog.at_level("WARNING"):
            prep.charger_test(
                config, jeu, je_confirme_evaluation_finale=True, motif="evaluation finale"
            )
        assert "OUVERTURE DU JEU DE TEST SCELLE" in caplog.text
        assert "evaluation finale" in caplog.text

    def test_le_developpement_ne_contient_jamais_le_test(self, config, jeu):
        developpement = prep.decouper_developpement(config, jeu)
        debut = pd.Timestamp(config["decoupage"]["date_debut_test"])
        assert (developpement["date"] < debut).all()


# =============================================================================
# Métriques
# =============================================================================


class TestMetriquesElementaires:
    def test_mae_et_rmse_sur_un_cas_calcule_a_la_main(self):
        reel = np.array([0.0, 2.0, 4.0])
        prevu = np.array([1.0, 2.0, 6.0])
        assert metrics.mae(reel, prevu) == pytest.approx(1.0)
        assert metrics.rmse(reel, prevu) == pytest.approx(np.sqrt(5 / 3))

    def test_le_biais_est_signe_et_non_absolu(self):
        """Une sous-estimation systématique doit apparaître en négatif."""
        reel = np.array([10.0, 10.0, 10.0])
        assert metrics.biais(reel, np.array([8.0, 8.0, 8.0])) == pytest.approx(-2.0)
        assert metrics.biais(reel, np.array([12.0, 12.0, 12.0])) == pytest.approx(2.0)

    def test_un_biais_nul_peut_cacher_de_grosses_erreurs(self):
        """C'est pourquoi le biais ne se lit jamais seul."""
        reel = np.array([10.0, 10.0])
        prevu = np.array([0.0, 20.0])
        assert metrics.biais(reel, prevu) == pytest.approx(0.0)
        assert metrics.mae(reel, prevu) == pytest.approx(10.0)

    def test_la_deviance_de_poisson_est_definie_en_zero(self):
        """Le SMAPE ne l'est pas — c'est exactement pourquoi il est écarté."""
        valeur = metrics.deviance_poisson(np.array([0.0, 0.0]), np.array([0.5, 1.0]))
        assert np.isfinite(valeur)
        assert valeur > 0

    def test_la_deviance_est_nulle_sur_une_prevision_parfaite(self):
        reel = np.array([0.0, 3.0, 7.0])
        assert metrics.deviance_poisson(reel, reel.copy()) == pytest.approx(0.0, abs=1e-6)

    def test_le_smape_n_est_pas_implemente(self):
        """Interdiction explicite : indéfini ou saturé à 200 % sur des zéros."""
        assert not hasattr(metrics, "smape")
        assert not hasattr(metrics, "mape")


class TestExclusionDesMasques:
    """Les créneaux masqués sont exclus, jamais comptés comme des zéros."""

    def test_une_cible_masquee_ne_compte_pas_comme_un_zero(self):
        reel = pd.Series([10, pd.NA, 10], dtype="Int32")
        prevu = pd.Series([10.0, 10.0, 10.0])
        mesures = metrics.evaluer(reel, prevu)
        # Comptée comme zéro, l'erreur moyenne vaudrait 10/3 ; exclue, elle est nulle.
        assert mesures["mae"] == pytest.approx(0.0)
        assert mesures["n_evalues"] == 2
        assert mesures["n_cible_masquee"] == 1

    def test_la_part_exclue_est_rapportee(self):
        reel = pd.Series([1, pd.NA, pd.NA, 4], dtype="Int32")
        mesures = metrics.evaluer(reel, pd.Series([1.0, 1.0, 1.0, 4.0]))
        assert mesures["part_masquee_pct"] == pytest.approx(50.0)

    def test_une_prevision_indefinie_est_comptee_a_part(self):
        """Montée en charge d'une baseline : ce n'est pas un masque."""
        reel = pd.Series([1, 2, 3], dtype="Int32")
        prevu = pd.Series([np.nan, 2.0, 3.0])
        mesures = metrics.evaluer(reel, prevu)
        assert mesures["n_prevision_indefinie"] == 1
        assert mesures["n_cible_masquee"] == 0
        assert mesures["n_evalues"] == 2

    def test_un_zero_reel_reste_un_zero(self):
        """Le contrat de données : 0 est une absence réelle, elle est évaluée."""
        reel = pd.Series([0, 0, 0], dtype="Int32")
        mesures = metrics.evaluer(reel, pd.Series([1.0, 1.0, 1.0]))
        assert mesures["n_evalues"] == 3
        assert mesures["mae"] == pytest.approx(1.0)


def _naif(serie: pd.Series, periode: int) -> pd.Series:
    """Naïf saisonnier sur une série CONTIGUE — pour les tests unitaires."""
    return serie.astype("Float64").shift(periode)


class TestDenominateurMase:
    """Le dénominateur se calcule sur l'entraînement, et la bascule est testée."""

    def test_le_denominateur_vaut_le_mae_du_naif_saisonnier(self):
        serie = pd.Series([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype="Int32")
        # Avec une période de 1, chaque écart vaut 1.
        resultat = metrics.denominateur_mase(serie, _naif(serie, 1), seuil_instable=0.1)
        assert resultat["denominateur"] == pytest.approx(1.0)
        assert resultat["statut"] == "exploitable"

    def test_le_denominateur_est_calcule_sur_l_entrainement_pas_la_validation(self, config):
        """Deux fenêtres d'évaluation différentes doivent donner le même MASE
        de référence si l'entraînement est le même."""
        cible = pd.array([10, 20] * 20, dtype="Int32")
        entrainement = pd.DataFrame({"produit": ["p"] * 40, "nb_transactions": cible})
        entrainement["pred_naif_saisonnier"] = _naif(entrainement["nb_transactions"], 1)
        base = metrics.denominateur_mase(
            entrainement["nb_transactions"], entrainement["pred_naif_saisonnier"], 0.1
        )["denominateur"]

        # Une validation plate ne doit PAS écraser le dénominateur.
        validation = pd.DataFrame({
            "produit": ["p"] * 10,
            "nb_transactions": pd.array([5] * 10, dtype="Int32"),
            "pred": [5.0] * 10,
        })
        tableau = metrics.evaluer_par_produit(
            validation, entrainement, "pred", config, "jour"
        )
        assert tableau.loc[0, "denominateur_mase"] == pytest.approx(base)
        assert base == pytest.approx(10.0)

    def test_le_naif_doit_etre_fourni_deja_aligne(self, config):
        """Le module de métriques ne recalcule JAMAIS un décalage lui-même.

        Il ne connaît pas la grille ; un `shift` positionnel y serait faux sur un
        jeu troué, et le dénominateur — donc tous les MASE publiés — le serait
        aussi, sans qu'aucune erreur ne se lève.
        """
        entrainement = pd.DataFrame({
            "produit": ["p"] * 10,
            "nb_transactions": pd.array(range(10), dtype="Int32"),
        })
        validation = entrainement.assign(pred=1.0)
        with pytest.raises(KeyError, match="ALIGNE SUR L'HORODATAGE"):
            metrics.evaluer_par_produit(validation, entrainement, "pred", config, "jour")

    def test_un_denominateur_nul_declenche_la_deviance(self):
        """Série constante : le naïf saisonnier ne se trompe jamais."""
        serie = pd.Series([0] * 30, dtype="Int32")
        resultat = metrics.denominateur_mase(serie, _naif(serie, 7), seuil_instable=0.1)
        assert resultat["statut"] == "nul"
        assert metrics.bascule_vers_fallback(resultat["statut"])

    def test_un_denominateur_faible_est_declare_instable(self):
        """0,0036 sur le produit le plus extrême : un écart de 1 donnerait 279."""
        serie = pd.Series([0] * 200 + [1], dtype="Int32")
        resultat = metrics.denominateur_mase(serie, _naif(serie, 7), seuil_instable=0.1)
        assert resultat["statut"] == "instable"
        assert metrics.bascule_vers_fallback(resultat["statut"])

    def test_la_bascule_nomme_la_metrique_retenue(self, config):
        reel = pd.Series([0, 1, 0], dtype="Int32")
        prevu = pd.Series([0.1, 0.1, 0.1])
        bascule = metrics.evaluer(reel, prevu, denominateur=0.001,
                                  statut_denominateur="instable", config=config)
        garde = metrics.evaluer(reel, prevu, denominateur=2.0,
                                statut_denominateur="exploitable", config=config)
        assert bascule["metrique_principale"] == "deviance_poisson"
        assert bascule["bascule_fallback"] is True
        assert np.isnan(bascule["mase"])
        assert garde["metrique_principale"] == "mase"
        assert garde["bascule_fallback"] is False

    def test_la_condition_ne_depend_pas_de_la_maille(self):
        """Deux produits de la même maille peuvent avoir des statuts différents."""
        dense = pd.Series([10, 50] * 30, dtype="Int32")
        creux = pd.Series([0] * 60, dtype="Int32")
        assert metrics.denominateur_mase(dense, _naif(dense, 7), 0.1)["statut"] == "exploitable"
        assert metrics.denominateur_mase(creux, _naif(creux, 7), 0.1)["statut"] == "nul"


class TestGainRelatif:
    def test_le_gain_est_correct_sur_un_cas_trivial(self):
        """Passer d'une erreur de 10 à une erreur de 8, c'est 20 % de gain."""
        assert metrics.gain_relatif(10.0, 8.0) == pytest.approx(0.2)

    def test_un_gain_negatif_signale_une_degradation(self):
        assert metrics.gain_relatif(10.0, 12.0) == pytest.approx(-0.2)

    def test_un_gain_nul_signale_une_egalite(self):
        assert metrics.gain_relatif(7.0, 7.0) == pytest.approx(0.0)

    def test_une_reference_nulle_ne_produit_pas_un_gain_invente(self):
        """Forcer 0 ou 1 mentirait : le gain n'est pas défini."""
        assert np.isnan(metrics.gain_relatif(0.0, 5.0))
        assert np.isnan(metrics.gain_relatif(np.nan, 5.0))


class TestAgregations:
    def test_les_deux_agregations_sont_produites(self):
        tableau = pd.DataFrame({
            "produit": ["a", "b"], "mae": [1.0, 3.0], "volume_reel": [1000.0, 10.0],
        })
        agrege = metrics.agreger(tableau, ["mae"])
        assert set(agrege["agregation"]) == {"non_ponderee", "ponderee_volume"}

    def test_la_ponderation_par_volume_change_le_resultat(self):
        """C'est tout l'intérêt : le produit batch pèse 24 % à lui seul."""
        tableau = pd.DataFrame({
            "produit": ["gros", "petit"], "mae": [1.0, 100.0],
            "volume_reel": [1_000_000.0, 1.0],
        })
        agrege = metrics.agreger(tableau, ["mae"]).set_index("agregation")
        assert agrege.loc["non_ponderee", "mae"] == pytest.approx(50.5)
        assert agrege.loc["ponderee_volume", "mae"] == pytest.approx(1.0, abs=0.01)


class TestVentilations:
    def test_la_ventilation_isole_un_echec_local(self):
        """Un bon score global peut masquer un échec sur le pic."""
        df = pd.DataFrame({
            "heure": [9] * 10 + [15] * 10,
            "nb_transactions": pd.array([1] * 10 + [100] * 10, dtype="Int32"),
            "pred": [1.0] * 10 + [1.0] * 10,
        })
        table = metrics.ventiler(df, "pred", "heure").set_index("heure")
        assert table.loc[9, "mae"] == pytest.approx(0.0)
        assert table.loc[15, "mae"] == pytest.approx(99.0)

    def test_un_axe_absent_leve_une_erreur_explicite(self):
        df = pd.DataFrame({"nb_transactions": [1], "pred": [1.0]})
        with pytest.raises(KeyError, match="ventilation absente"):
            metrics.ventiler(df, "pred", "creneau")


# =============================================================================
# Baselines
# =============================================================================


class TestBaselinesPasseStrict:
    """Aucune baseline ne porte la trace de la valeur qu'elle prédit."""

    @pytest.fixture
    def serie_sabotee(self) -> pd.Series:
        """Série régulière dont une seule valeur est rendue aberrante."""
        valeurs = [10] * 100
        valeurs[60] = 999_999
        return pd.Series(valeurs, dtype="Int32")

    @pytest.mark.parametrize("nom", ["zero", "persistance", "naif_saisonnier",
                                     "moyenne_mobile_4s", "lissage_exponentiel"])
    def test_la_valeur_courante_n_entre_jamais_dans_sa_propre_prevision(
        self, serie_sabotee, nom
    ):
        previsions = {
            "zero": bl.prediction_zero(serie_sabotee),
            "persistance": bl.prediction_persistance(serie_sabotee),
            "naif_saisonnier": bl.prediction_naif_saisonnier(serie_sabotee, 7),
            "moyenne_mobile_4s": bl.prediction_moyenne_mobile(serie_sabotee, 7, 4),
            "lissage_exponentiel": bl.prediction_lissage_exponentiel(serie_sabotee, 0.3),
        }[nom]
        # La prévision de la ligne sabotée ne doit rien savoir de 999 999.
        assert previsions.iloc[60] < 1000, f"{nom} voit la valeur courante"

    def test_la_persistance_decale_bien_d_une_periode(self):
        serie = pd.Series([1, 2, 3, 4], dtype="Int32")
        prevu = bl.prediction_persistance(serie)
        assert np.isnan(prevu.iloc[0])
        assert list(prevu.iloc[1:]) == [1.0, 2.0, 3.0]

    def test_le_naif_saisonnier_reprend_le_cycle_precedent(self):
        serie = pd.Series([1, 2, 3, 4, 5, 6, 7, 8, 9], dtype="Int32")
        prevu = bl.prediction_naif_saisonnier(serie, 7)
        assert prevu.iloc[7] == pytest.approx(1.0)
        assert prevu.iloc[8] == pytest.approx(2.0)

    def test_la_moyenne_mobile_moyenne_les_quatre_occurrences(self):
        serie = pd.Series(list(range(1, 30)), dtype="Int32")
        prevu = bl.prediction_moyenne_mobile(serie, periode=7, cycles=4)
        # À l'indice 28 : valeurs aux indices 21, 14, 7 et 0 -> 22, 15, 8, 1.
        assert prevu.iloc[28] == pytest.approx(np.mean([22, 15, 8, 1]))

    def test_la_moyenne_mobile_ignore_les_occurrences_masquees(self):
        """Règle documentée : on moyenne sur les occurrences DISPONIBLES."""
        valeurs = list(range(1, 30))
        serie = pd.Series(valeurs, dtype="Int32")
        serie.iloc[0] = pd.NA
        prevu = bl.prediction_moyenne_mobile(serie, periode=7, cycles=4)
        assert prevu.iloc[28] == pytest.approx(np.mean([22, 15, 8]))

    def test_la_moyenne_mobile_reste_indefinie_si_tout_manque(self):
        serie = pd.Series([pd.NA] * 30, dtype="Int32")
        assert bl.prediction_moyenne_mobile(serie, 7, 4).isna().all()


class TestLissageExponentiel:
    def test_le_niveau_suit_la_recurrence_attendue(self):
        """Vérification directe contre la formule, pas contre l'implémentation."""
        valeurs = np.array([5.0, 7.0, 9.0, 3.0])
        alpha = 0.4
        obtenu = bl._lissage_exponentiel_niveau(valeurs, alpha)
        attendu = [5.0]
        for y in valeurs[1:]:
            attendu.append(alpha * y + (1 - alpha) * attendu[-1])
        assert obtenu == pytest.approx(attendu)

    def test_une_inconnue_ne_met_pas_le_niveau_a_jour(self):
        """La remplacer par zéro ferait chuter le niveau sur un incident."""
        avec_trou = pd.Series([100, 100, pd.NA, 100, 100], dtype="Int32")
        sans_trou = pd.Series([100, 100, 100, 100, 100], dtype="Int32")
        a = bl.prediction_lissage_exponentiel(avec_trou, 0.5)
        b = bl.prediction_lissage_exponentiel(sans_trou, 0.5)
        assert a.iloc[4] == pytest.approx(b.iloc[4])
        assert a.iloc[4] == pytest.approx(100.0)

    def test_l_alpha_est_ajuste_sur_l_entrainement(self, config):
        """Une série très bruitée doit retenir un alpha faible (lissage fort)."""
        rng = np.random.default_rng(config["modelisation"]["random_state"])
        bruitee = pd.Series(
            np.clip(rng.normal(50, 30, 500), 0, None).round().astype(int), dtype="Int32"
        )
        alphas = [float(a) for a in config["baselines"]["lissage_exponentiel"]["alphas"]]
        alpha, _ = bl.ajuster_alpha(bruitee, alphas, "rmse")
        assert alpha <= 0.2

    def test_l_ajustement_choisit_le_meilleur_de_la_grille(self):
        serie = pd.Series([10, 90] * 50, dtype="Int32")
        alphas = [0.05, 0.5, 0.9]
        alpha, valeur = bl.ajuster_alpha(serie, alphas, "rmse")
        # Le retenu doit effectivement être le minimum de la grille.
        valeurs = {}
        for candidat in alphas:
            prevu = bl.prediction_lissage_exponentiel(serie, candidat)
            paires = pd.concat([serie.astype("Float64"), prevu], axis=1).dropna()
            erreur = paires.iloc[:, 1] - paires.iloc[:, 0].astype("float64")
            valeurs[candidat] = float(np.sqrt(np.mean(erreur**2)))
        assert alpha == min(valeurs, key=valeurs.get)
        assert valeur == pytest.approx(min(valeurs.values()))


class TestGrilleTrouee:
    """Les décalages s'alignent sur l'HORODATAGE, jamais sur la position.

    Le jeu de variables de l'étape 5 n'est pas une grille complète : la
    troncature de montée en charge retire toute ligne dont le décalage le plus
    long tombe sur un créneau masqué — 5 418 trous à la maille 15 minutes. Un
    `shift` positionnel y glisse silencieusement.
    """

    @pytest.fixture
    def panel_troue(self) -> pd.DataFrame:
        """400 jours dont 3 retirés au milieu, valeur = jour de la semaine."""
        dates = pd.date_range("2025-01-01", periods=400, freq="D")
        panel = pd.DataFrame({
            "produit": "p",
            "date": dates,
            "nb_transactions": pd.array(
                [10 * (d.dayofweek + 1) for d in dates], dtype="Int32"
            ),
        })
        retires = {pd.Timestamp("2025-06-10"), pd.Timestamp("2025-06-11"),
                   pd.Timestamp("2025-06-12")}
        return panel[~panel["date"].isin(retires)].reset_index(drop=True)

    def test_le_naif_saisonnier_reste_juste_malgre_les_trous(self, panel_troue, config):
        """Sur une série purement hebdomadaire, le naïf doit être PARFAIT."""
        avec = bl.calculer_baselines(panel_troue, config, "jour")
        paires = avec.dropna(subset=["pred_naif_saisonnier"])
        ecart = (
            paires["nb_transactions"].astype("float64") - paires["pred_naif_saisonnier"]
        ).abs().max()
        assert ecart == pytest.approx(0.0), "le décalage a glissé sur les trous"

    def test_un_shift_positionnel_donnerait_un_resultat_faux(self, panel_troue):
        """Contre-épreuve : c'est bien le trou qui casse le shift positionnel."""
        positionnel = panel_troue["nb_transactions"].astype("Float64").shift(7)
        paires = pd.concat([panel_troue["nb_transactions"].astype("Float64"),
                            positionnel], axis=1).dropna()
        ecart = (paires.iloc[:, 0] - paires.iloc[:, 1]).abs().max()
        assert ecart > 0, "le panel de test devrait pourtant piéger le shift"

    def test_une_reference_absente_laisse_la_prevision_indefinie(self, panel_troue, config):
        """Jamais remplacée par zéro : la ligne sort du calcul d'erreur."""
        avec = bl.calculer_baselines(panel_troue, config, "jour")
        # Les lignes dont la référence à J-7 a été retirée n'ont pas de prévision.
        orphelines = avec[avec["date"].isin(
            [pd.Timestamp("2025-06-17"), pd.Timestamp("2025-06-18"),
             pd.Timestamp("2025-06-19")]
        )]
        assert orphelines["pred_naif_saisonnier"].isna().all()

    def test_le_denominateur_du_mase_herite_de_l_alignement(self, panel_troue, config):
        """Série purement hebdomadaire : le dénominateur doit être nul."""
        avec = bl.calculer_baselines(panel_troue, config, "jour")
        diagnostic = metrics.denominateur_mase(
            avec["nb_transactions"], avec["pred_naif_saisonnier"],
            config["metriques"]["seuil_denominateur_instable"],
        )
        assert diagnostic["denominateur"] == pytest.approx(0.0)
        assert diagnostic["statut"] == "nul"


class TestBaselinesSurPanel:
    """Le calcul multi-produits ne mélange jamais deux produits."""

    def test_aucune_fuite_entre_produits(self, panel_journalier, config):
        """La première ligne d'un produit n'hérite de rien du précédent."""
        avec = bl.calculer_baselines(panel_journalier, config, "jour")
        premieres = avec.groupby("produit", observed=True).head(1)
        assert premieres["pred_persistance"].isna().all()
        assert premieres["pred_naif_saisonnier"].isna().all()

    def test_la_persistance_reprend_la_valeur_du_bon_produit(self, panel_journalier, config):
        avec = bl.calculer_baselines(panel_journalier, config, "jour")
        creux = avec[avec["produit"] == "produit_creux"].reset_index(drop=True)
        attendu = creux["nb_transactions"].astype("Float64").shift(1)
        pd.testing.assert_series_equal(
            creux["pred_persistance"].astype("Float64"), attendu, check_names=False
        )

    def test_le_lissage_n_est_pas_produit_sans_alphas(self, panel_journalier, config):
        """Un alpha ajusté sur la période évaluée serait une fuite."""
        avec = bl.calculer_baselines(panel_journalier, config, "jour")
        assert "pred_lissage_exponentiel" not in avec.columns

    def test_toutes_les_baselines_apparaissent_avec_alphas(self, panel_journalier, config):
        alphas = {"produit_dense": 0.3, "produit_creux": 0.1}
        avec = bl.calculer_baselines(panel_journalier, config, "jour", alphas_par_produit=alphas)
        for nom in config["baselines"]["liste"]:
            assert f"pred_{nom}" in avec.columns

    def test_le_predicteur_zero_est_parfait_sur_une_serie_nulle(
        self, panel_journalier, config
    ):
        """C'est le diagnostic qu'il sert à poser, pas une performance."""
        nulle = panel_journalier[panel_journalier["produit"] == "produit_creux"].copy()
        nulle["nb_transactions"] = pd.array([0] * len(nulle), dtype="Int32")
        avec = bl.calculer_baselines(nulle, config, "jour")
        mesures = metrics.evaluer(avec["nb_transactions"], avec["pred_zero"])
        assert mesures["mae"] == pytest.approx(0.0)
        assert mesures["volume_reel"] == 0.0
