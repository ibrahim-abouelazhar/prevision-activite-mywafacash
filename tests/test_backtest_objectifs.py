"""Tests du backtesting glissant Poisson / Tweedie 1.3 (etape 10).

Ce que ces tests gardent :

1. **Le test reste scelle.** Aucune fenetre ne peut atteindre la periode de
   test, et le module n'appelle jamais `charger_test`. C'est la garantie la plus
   importante du projet : une fuite de test ne laisse aucune trace mesurable.
2. **Aucune fuite temporelle.** `max(date entrainement) < min(date validation)`
   pour chaque fenetre, verifie sur les donnees reellement passees au modele.
3. **Seul l'objectif change.** Hyperparametres, perimetre, variables, graine,
   fenetres et arret anticipe identiques entre les deux variantes.
4. **La geometrie est celle qui a ete decidee.** 28 jours de validation, pas de
   28 jours, sans chevauchement.
5. **Les agregats disent ce qu'ils pretendent dire.** Signe du delta, comptes de
   fenetres, test de signe, indicateurs de stabilite.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config_loader import load_config
from src.models import lightgbm_model as lgbm
from src.models import run_backtest_objectifs as rb


_CHEMIN_MODULE = Path("src/models/run_backtest_objectifs.py")
SOURCE = _CHEMIN_MODULE.read_text(encoding="utf-8")


def _code_seul(source: str) -> str:
    """Le source prive de ses commentaires et de son texte litteral.

    Les garde-fous textuels de ce fichier cherchent des APPELS interdits. Sans
    ce filtrage ils se declencheraient sur la prose du module — docstrings qui
    expliquent que `charger_test` n'est pas appele, et gabarit du rapport qui
    affirme que `config.yaml` n'est pas modifie. Un test qui echoue parce que le
    module se documente bien est un test qui finira par etre desactive.

    Les chaines sont donc toutes retirees, pas seulement les docstrings : le
    rapport est ecrit dans des f-strings, qui sont du code au sens de l'AST mais
    de la prose au sens de ce controle. Un appel reel — `prep.charger_test(...)`
    — n'est jamais un litteral et reste visible.
    """
    import io
    import tokenize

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


def _developpement_factice(config: dict) -> pd.DataFrame:
    """Jeu minimal couvrant exactement la periode de developpement."""
    debut = pd.Timestamp(config["donnees"]["date_debut"])
    fin = pd.Timestamp(config["decoupage"]["date_debut_test"]) - pd.Timedelta(days=1)
    return pd.DataFrame({"date": pd.date_range(debut, fin, freq="D")})


# --- Le test scelle -------------------------------------------------------------


class TestTestScelle:
    """La garantie centrale : le backtesting ne voit jamais le test."""

    def test_le_module_n_ouvre_jamais_le_test(self):
        """Aucun APPEL a l'ouverture du test. La prose du module, elle, en parle.

        Le controle porte sur le code seul : le module documente longuement
        qu'il n'ouvre pas le test, et le prendre pour un aveu serait absurde.
        """
        for interdit in (
            "charger_test", "echantillon == 'test'", 'echantillon == "test"',
            "je_confirme_evaluation_finale",
        ):
            assert interdit not in CODE, (
                f"{interdit!r} apparait dans le CODE : le test doit rester scelle."
            )

    def test_aucune_fenetre_n_atteint_le_test(self, config):
        fenetres = rb.generer_fenetres(config, _developpement_factice(config))
        debut_test = pd.Timestamp(config["decoupage"]["date_debut_test"])
        for fenetre in fenetres:
            assert fenetre.fin_validation < debut_test
            assert fenetre.fin_entrainement < debut_test

    def test_une_geometrie_debordante_ne_franchit_pas_la_borne(self, config):
        """Meme avec des parametres absurdes, la borne de developpement tient.

        La borne vient de `bornes_developpement`, pas de la boucle : une erreur
        de geometrie ne peut pas la contourner.
        """
        fenetres = rb.generer_fenetres(
            config, _developpement_factice(config),
            jours_validation=200, pas_jours=5, jours_train_minimum=30,
        )
        debut_test = pd.Timestamp(config["decoupage"]["date_debut_test"])
        assert all(f.fin_validation < debut_test for f in fenetres)

    def test_le_garde_fou_refuse_une_ligne_de_test(self, config):
        debut_test = pd.Timestamp(config["decoupage"]["date_debut_test"])
        intrus = pd.DataFrame({"date": [debut_test]})
        with pytest.raises(PermissionError, match="scelle"):
            rb._verifier_hors_test(config, intrus, "test unitaire")

    def test_le_garde_fou_accepte_la_veille_du_test(self, config):
        debut_test = pd.Timestamp(config["decoupage"]["date_debut_test"])
        veille = pd.DataFrame({"date": [debut_test - pd.Timedelta(days=1)]})
        rb._verifier_hors_test(config, veille, "test unitaire")


# --- Fuite temporelle -----------------------------------------------------------


class TestFuiteTemporelle:
    def test_l_anteriorite_est_verifiee_sur_chaque_fenetre(self, config):
        df = _developpement_factice(config)
        for fenetre in rb.generer_fenetres(config, df):
            index_train, index_valid = rb.indices_de_la_fenetre(df, fenetre)
            rapport = rb._verifier_anteriorite(
                df.loc[index_train], df.loc[index_valid], fenetre,
            )
            assert rapport["anteriorite_verifiee"]
            assert (
                pd.Timestamp(rapport["max_date_entrainement"])
                < pd.Timestamp(rapport["min_date_validation"])
            )

    def test_une_ligne_d_entrainement_posterieure_est_refusee(self, config):
        fenetre = rb.generer_fenetres(config, _developpement_factice(config))[0]
        entrainement = pd.DataFrame({"date": [fenetre.debut_validation]})
        validation = pd.DataFrame({"date": [fenetre.debut_validation]})
        with pytest.raises(PermissionError, match="FUITE TEMPORELLE"):
            rb._verifier_anteriorite(entrainement, validation, fenetre)

    def test_l_egalite_stricte_est_refusee(self, config):
        """`max(train) == min(valid)` est deja une fuite : la borne est stricte."""
        fenetre = rb.generer_fenetres(config, _developpement_factice(config))[0]
        instant = pd.Timestamp("2025-06-01 12:00")
        with pytest.raises(PermissionError, match="FUITE TEMPORELLE"):
            rb._verifier_anteriorite(
                pd.DataFrame({"date": [instant]}),
                pd.DataFrame({"date": [instant]}),
                fenetre,
            )

    def test_les_indices_respectent_les_bornes_de_la_fenetre(self, config):
        df = _developpement_factice(config)
        fenetre = rb.generer_fenetres(config, df)[3]
        index_train, index_valid = rb.indices_de_la_fenetre(df, fenetre)
        assert df.loc[index_train, "date"].max() == fenetre.fin_entrainement
        assert df.loc[index_valid, "date"].min() == fenetre.debut_validation
        assert df.loc[index_valid, "date"].max() == fenetre.fin_validation
        # Aucune ligne partagee entre entrainement et validation.
        assert not set(index_train) & set(index_valid)

    def test_une_colonne_interdite_dans_la_matrice_est_refusee(self, config):
        """La cible ou une prevision de baseline y donneraient une fuite directe."""
        fenetre = rb.generer_fenetres(config, _developpement_factice(config))[0]
        df = pd.DataFrame({
            "produit": ["a"], "nb_transactions": [1], "creneau": [1],
        })

        # Le piege doit reproduire une INCOHERENCE reelle : la cible reste
        # declaree interdite, mais `colonnes_explicatives` la laisse passer.
        # Vider `colonnes_exclues` ne testerait rien — le garde-fou et le
        # selecteur liraient la meme liste vide et seraient d'accord entre eux.
        def selecteur_defaillant(_df, _config):
            return ["produit", "creneau", "nb_transactions"]

        monkeypatch = pytest.MonkeyPatch()
        monkeypatch.setattr(lgbm, "colonnes_explicatives", selecteur_defaillant)
        try:
            with pytest.raises(PermissionError, match="colonnes interdites"):
                rb.verifier_disponibilite_variables(df, config, fenetre)
        finally:
            monkeypatch.undo()

    def test_les_variables_sont_classees_par_disponibilite(self, config):
        fenetre = rb.generer_fenetres(config, _developpement_factice(config))[0]
        df = pd.DataFrame({
            "lag_1": [1.0], "roll_mean_96": [1.0], "est_ferie": [0],
            "creneau": [1], "variable_mystere": [0.0], "nb_transactions": [1],
        })
        table = rb.verifier_disponibilite_variables(df, config, fenetre)
        natures = dict(zip(table["variable"], table["nature"]))
        assert natures["lag_1"] == "passe_strict"
        assert natures["roll_mean_96"] == "passe_strict"
        assert natures["est_ferie"] == "calendaire"
        assert natures["creneau"] == "calendaire"
        assert natures["variable_mystere"] == "non_classee"
        assert "nb_transactions" not in natures

    def test_les_fenetres_glissantes_du_projet_sont_reconnues(self, config):
        """`moy_*` et `ect_*` sont les noms reels de `lag_rolling_features`.

        Elles sont construites avec `shift(1)` AVANT `rolling` — passe strict.
        Sans ces prefixes, le controle signalait dix variables parfaitement
        sures, et un controle qui crie au loup finit par etre ignore quand il
        signale la vraie.
        """
        fenetre = rb.generer_fenetres(config, _developpement_factice(config))[0]
        df = pd.DataFrame({
            "moy_4": [1.0], "ect_4": [1.0], "moy_672": [1.0],
            "moy_meme_creneau_7j": [1.0], "creneau": [1],
        })
        table = rb.verifier_disponibilite_variables(df, config, fenetre)
        natures = dict(zip(table["variable"], table["nature"]))
        for variable in ("moy_4", "ect_4", "moy_672", "moy_meme_creneau_7j"):
            assert natures[variable] == "passe_strict", variable

    def test_le_jeu_reel_ne_laisse_aucune_variable_non_classee(self, config):
        """Sur les vraies variables 15 min, tout doit etre classe.

        Ce test est le garde-fou utile : si l'etape 5 ajoute demain une variable
        dont la nature temporelle n'est pas lisible dans son nom, il echoue et
        force a se poser la question plutot qu'a la decouvrir dans un rapport.
        """
        chemin = Path(config["chemins"]["features"][rb.MAILLE])
        if not chemin.exists():
            pytest.skip("jeu de variables 15 min absent")

        df = pd.read_parquet(chemin).head(50)
        fenetre = rb.generer_fenetres(config, _developpement_factice(config))[0]
        table = rb.verifier_disponibilite_variables(df, config, fenetre)
        non_classees = table[table["nature"] == "non_classee"]["variable"].tolist()
        assert not non_classees, (
            f"variables de nature temporelle non identifiable : {non_classees}"
        )


# --- Geometrie ------------------------------------------------------------------


class TestGeometrie:
    def test_la_geometrie_decidee_donne_des_fenetres_de_28_jours(self, config):
        for fenetre in rb.generer_fenetres(config, _developpement_factice(config)):
            assert fenetre.jours_validation == 28

    def test_les_fenetres_ne_se_chevauchent_pas(self, config):
        fenetres = rb.generer_fenetres(config, _developpement_factice(config))
        assert not rb.fenetres_se_chevauchent(fenetres)

    def test_un_pas_court_est_detecte_comme_chevauchant(self, config):
        """Le detecteur doit reellement detecter — sinon il ne garantit rien."""
        fenetres = rb.generer_fenetres(
            config, _developpement_factice(config),
            jours_validation=28, pas_jours=14, jours_train_minimum=180,
        )
        assert rb.fenetres_se_chevauchent(fenetres)

    def test_l_origine_d_entrainement_est_extensible(self, config):
        fenetres = rb.generer_fenetres(config, _developpement_factice(config))
        debuts = {f.debut_entrainement for f in fenetres}
        assert len(debuts) == 1, "l'entrainement doit toujours partir du meme jour"
        durees = [f.jours_entrainement for f in fenetres]
        assert durees == sorted(durees), "l'entrainement doit s'allonger"

    def test_l_entrainement_s_arrete_la_veille_de_la_validation(self, config):
        for fenetre in rb.generer_fenetres(config, _developpement_factice(config)):
            assert (
                fenetre.debut_validation - fenetre.fin_entrainement
                == pd.Timedelta(days=1)
            )

    def test_la_premiere_fenetre_respecte_l_historique_minimum(self, config):
        fenetres = rb.generer_fenetres(config, _developpement_factice(config))
        assert fenetres[0].jours_entrainement >= rb.JOURS_TRAIN_MINIMUM

    def test_les_fenetres_sont_numerotees_dans_l_ordre(self, config):
        fenetres = rb.generer_fenetres(config, _developpement_factice(config))
        assert [f.numero for f in fenetres] == list(range(1, len(fenetres) + 1))
        debuts = [f.debut_validation for f in fenetres]
        assert debuts == sorted(debuts)

    def test_une_geometrie_impossible_leve(self, config):
        with pytest.raises(ValueError, match="Aucune fenetre"):
            rb.generer_fenetres(
                config, _developpement_factice(config),
                jours_validation=28, pas_jours=28, jours_train_minimum=10_000,
            )

    def test_le_backtesting_produit_plus_de_fenetres_que_de_plis(self, config):
        """Sa raison d'etre : les quatre plis de 8.5 ne suffisaient pas."""
        fenetres = rb.generer_fenetres(config, _developpement_factice(config))
        n_plis = config["decoupage"]["validation"]["n_plis"]
        assert len(fenetres) > n_plis


# --- Isolation de l'objectif ----------------------------------------------------


class TestIsolationDeLObjectif:
    def test_les_deux_variantes_attendues(self):
        variantes = rb.variantes_objectif()
        assert list(variantes) == ["poisson", "tweedie_1.3"]
        assert variantes["poisson"]["objective"] == "poisson"
        assert variantes["tweedie_1.3"]["objective"] == "tweedie"
        assert variantes["tweedie_1.3"]["tweedie_variance_power"] == 1.3

    def test_la_puissance_est_dans_le_domaine_lightgbm(self):
        assert 1.0 <= rb.PUISSANCE_TWEEDIE < 2.0

    def test_seul_l_objectif_differe(self, config):
        """L'exigence centrale, verifiee sur les parametres reellement transmis."""
        table = rb.verifier_isolation(config)
        divergents = table[~table["identique"]]["parametre"].tolist()
        assert set(divergents) <= {"objective", "tweedie_variance_power"}

    def test_les_hyperparametres_sont_identiques_a_la_reference(self, config):
        base = lgbm.parametres_lgbm(config, rb.MAILLE)
        pilotage = {"objective", "tweedie_variance_power", "metric"}
        for parametres in rb.variantes_objectif().values():
            effectifs = lgbm.parametres_lgbm(
                rb.config_objectif(config, parametres), rb.MAILLE,
            )
            for cle, valeur in base.items():
                if cle in pilotage:
                    continue
                assert effectifs[cle] == valeur, f"{cle} a change"

    def test_la_graine_est_identique(self, config):
        graines = {
            lgbm.parametres_lgbm(rb.config_objectif(config, p), rb.MAILLE).get("seed")
            for p in rb.variantes_objectif().values()
        }
        assert len(graines) == 1

    def test_le_perimetre_et_les_variables_ne_bougent_pas(self, config):
        for parametres in rb.variantes_objectif().values():
            variante = rb.config_objectif(config, parametres)
            for cle in ("colonnes_exclues", "perimetre_entrainement",
                        "prefixes_exclus", "colonnes_categorielles"):
                assert variante["modele_lgbm"][cle] == config["modele_lgbm"][cle]

    def test_l_arret_anticipe_est_identique(self, config):
        for parametres in rb.variantes_objectif().values():
            variante = rb.config_objectif(config, parametres)
            assert (
                variante["modele_lgbm"]["early_stopping_rounds"]
                == config["modele_lgbm"]["early_stopping_rounds"]
            )
            assert (
                variante["modele_lgbm"]["num_boost_round"]
                == config["modele_lgbm"]["num_boost_round"]
            )

    def test_une_divergence_illicite_est_refusee(self, config, monkeypatch):
        """Le verificateur doit reellement refuser — sinon il ne garantit rien."""
        def variantes_truquees():
            return {
                "poisson": {"objective": "poisson"},
                "tweedie_1.3": {
                    "objective": "tweedie",
                    "tweedie_variance_power": 1.3,
                    "learning_rate": 0.99,
                },
            }

        monkeypatch.setattr(rb, "variantes_objectif", variantes_truquees)
        with pytest.raises(ValueError, match="learning_rate"):
            rb.verifier_isolation(config)

    def test_la_config_source_reste_intacte(self, config):
        avant = config["modele_lgbm"]["objective"]
        rb.config_objectif(config, {"objective": "tweedie"})
        assert config["modele_lgbm"]["objective"] == avant
        assert "metric" not in config["modele_lgbm"]


class TestArretL1:
    def test_la_metrique_l1_est_imposee_aux_deux(self, config):
        """D-064 : sans elle, la regle d'arret varierait avec la loi."""
        for parametres in rb.variantes_objectif().values():
            variante = rb.config_objectif(config, parametres)
            assert lgbm.parametres_lgbm(variante, rb.MAILLE)["metric"] == "l1"

    def test_le_module_n_offre_pas_l_arret_natif(self):
        """L'arret natif est ecarte par decision, pas laissable en option ici.

        Contrairement a `run_objectifs`, ce module ne prend aucun parametre de
        protocole : `metric: l1` est en dur. Une option rouvrirait la porte au
        biais que D-064 ferme.
        """
        assert "arret_natif" not in CODE
        assert "arret_l1" not in CODE


# --- Agregations ----------------------------------------------------------------


class TestComparaison:
    @staticmethod
    def _detail(mae_par_fenetre: list[float], produit: str = "p") -> pd.DataFrame:
        n = len(mae_par_fenetre)
        return pd.DataFrame({
            "fenetre": range(1, n + 1),
            "produit": produit,
            "mae": mae_par_fenetre,
            "mase": mae_par_fenetre,
            "rmsse": mae_par_fenetre,
            "biais": [0.0] * n,
            "rmse": mae_par_fenetre,
            "deviance_poisson": mae_par_fenetre,
            "actif_en_validation": True,
            "a_sa_maille": True,
        })

    @staticmethod
    def _resultat(detail: pd.DataFrame) -> dict:
        return {
            "detail": detail,
            "entrainements": pd.DataFrame({
                "iterations_retenues": [100] * detail["fenetre"].nunique(),
            }),
            "duree_s": 1.0,
        }

    def _resultats(self, poisson: list[float], tweedie: list[float]) -> dict:
        return {
            rb.REFERENCE: self._resultat(self._detail(poisson)),
            rb.CANDIDAT: self._resultat(self._detail(tweedie)),
        }

    def test_un_delta_negatif_signifie_que_tweedie_gagne(self):
        synthese = rb.comparer(
            self._resultats([2.0] * 11, [1.5] * 11)
        ).set_index("objectif")
        assert synthese.loc[rb.CANDIDAT, "delta_mae"] == pytest.approx(-0.5)
        assert synthese.loc[rb.CANDIDAT, "delta_mae_pct"] == pytest.approx(-25.0)
        assert synthese.loc[rb.CANDIDAT, "n_fenetres_gagnees"] == 11
        assert synthese.loc[rb.CANDIDAT, "n_fenetres_perdues"] == 0

    def test_poisson_est_a_zero_de_lui_meme(self):
        synthese = rb.comparer(
            self._resultats([2.0] * 11, [2.5] * 11)
        ).set_index("objectif")
        assert synthese.loc[rb.REFERENCE, "delta_mae"] == 0.0
        assert synthese.loc[rb.CANDIDAT, "n_fenetres_gagnees"] == 0
        assert synthese.loc[rb.CANDIDAT, "n_fenetres_perdues"] == 11

    def test_les_fenetres_gagnees_et_perdues_se_comptent(self):
        poisson = [2.0] * 10
        tweedie = [1.0] * 7 + [3.0] * 3
        synthese = rb.comparer(self._resultats(poisson, tweedie)).set_index("objectif")
        assert synthese.loc[rb.CANDIDAT, "n_fenetres_gagnees"] == 7
        assert synthese.loc[rb.CANDIDAT, "n_fenetres_perdues"] == 3

    def test_un_ecart_reproductible_est_concluant(self):
        poisson = [1.0, 5.0, 2.0, 8.0, 3.0, 6.0, 4.0, 7.0, 2.5, 5.5, 3.5]
        tweedie = [v - 0.2 for v in poisson]
        synthese = rb.comparer(self._resultats(poisson, tweedie)).set_index("objectif")
        assert synthese.loc[rb.CANDIDAT, "ecart_type_apparie"] == pytest.approx(0.0, abs=1e-9)
        assert bool(synthese.loc[rb.CANDIDAT, "concluant"])

    def test_un_ecart_erratique_n_est_pas_concluant(self):
        poisson = [2.0] * 10
        tweedie = [1.0, 3.0] * 5
        synthese = rb.comparer(self._resultats(poisson, tweedie)).set_index("objectif")
        assert synthese.loc[rb.CANDIDAT, "delta_mae"] == pytest.approx(0.0)
        assert not bool(synthese.loc[rb.CANDIDAT, "concluant"])

    def test_toutes_les_metriques_ont_leur_ecart_relatif(self):
        synthese = rb.comparer(
            self._resultats([2.0] * 11, [1.5] * 11)
        ).set_index("objectif")
        for metrique in ("mae", "mase", "rmsse", "rmse", "deviance_poisson"):
            assert f"delta_{metrique}_pct" in synthese.columns

    def test_les_produits_inactifs_sortent_de_l_agregat(self):
        """D-026 : un produit sans activite entre avec une erreur triviale."""
        detail = pd.concat([
            self._detail([1.0] * 11, produit="actif"),
            self._detail([0.0] * 11, produit="inactif"),
        ], ignore_index=True)
        detail.loc[detail["produit"] == "inactif", "actif_en_validation"] = False
        assert rb.metriques_globales(detail)["mae"] == pytest.approx(1.0)
        assert set(rb.par_produit(detail).index) == {"actif"}

    def test_les_produits_d_une_autre_maille_sortent_de_l_agregat(self):
        detail = pd.concat([
            self._detail([1.0] * 11, produit="a_sa_maille"),
            self._detail([9.0] * 11, produit="autre_maille"),
        ], ignore_index=True)
        detail.loc[detail["produit"] == "autre_maille", "a_sa_maille"] = False
        assert rb.metriques_globales(detail)["mae"] == pytest.approx(1.0)


class TestTestDeSigne:
    def test_un_gain_systematique_donne_une_p_valeur_faible(self):
        differences = pd.Series([-0.1] * 11)
        assert rb._test_de_signe(differences) < 0.01

    def test_un_partage_egal_donne_une_p_valeur_de_un(self):
        differences = pd.Series([-0.1] * 5 + [0.1] * 5)
        assert rb._test_de_signe(differences) == pytest.approx(1.0)

    def test_les_egalites_sont_ecartees(self):
        """Une fenetre a ecart nul n'apporte aucune information de signe."""
        avec = rb._test_de_signe(pd.Series([-0.1] * 5 + [0.0] * 6))
        sans = rb._test_de_signe(pd.Series([-0.1] * 5))
        assert avec == pytest.approx(sans)

    def test_aucune_difference_non_nulle_donne_nan(self):
        assert np.isnan(rb._test_de_signe(pd.Series([0.0, 0.0])))


class TestStabilite:
    @staticmethod
    def _fenetres(n: int) -> list[rb.Fenetre]:
        debut = pd.Timestamp("2025-07-01")
        return [
            rb.Fenetre(
                numero=i + 1,
                debut_entrainement=pd.Timestamp("2025-01-01"),
                fin_entrainement=debut + pd.Timedelta(days=28 * i - 1),
                debut_validation=debut + pd.Timedelta(days=28 * i),
                fin_validation=debut + pd.Timedelta(days=28 * i + 27),
            )
            for i in range(n)
        ]

    def _resultats(self, poisson: list[float], tweedie: list[float]) -> dict:
        faire = TestComparaison._resultat
        detail = TestComparaison._detail
        return {rb.REFERENCE: faire(detail(poisson)), rb.CANDIDAT: faire(detail(tweedie))}

    def test_le_tableau_suit_chaque_fenetre(self):
        n = 6
        table = rb.stabilite_temporelle(
            self._resultats([2.0] * n, [1.8] * n), self._fenetres(n),
        )
        assert len(table) == n
        assert list(table["fenetre"]) == list(range(1, n + 1))
        assert table["tweedie_gagne"].all()
        assert table["delta_pct"].iloc[0] == pytest.approx(-10.0)

    def test_un_gain_concentre_est_signale(self):
        """Le defaut exact de l'etape 8.5 : une seule periode porte tout."""
        n = 6
        poisson = [2.0] * n
        tweedie = [2.0] * (n - 1) + [1.0]
        resume = rb.resume_stabilite(
            rb.stabilite_temporelle(self._resultats(poisson, tweedie), self._fenetres(n))
        )
        assert resume["n_gagnees"] == 1
        assert resume["part_du_gain_fenetre_max"] == pytest.approx(1.0)

    def test_un_gain_reparti_n_est_pas_concentre(self):
        n = 6
        resume = rb.resume_stabilite(
            rb.stabilite_temporelle(
                self._resultats([2.0] * n, [1.8] * n), self._fenetres(n),
            )
        )
        assert resume["n_gagnees"] == n
        # Le resume arrondit a trois decimales : la tolerance suit.
        assert resume["part_du_gain_fenetre_max"] == pytest.approx(1 / n, abs=5e-4)

    def test_les_deux_moities_sont_distinguees(self):
        """Un gain qui s'effondre sur les fenetres recentes doit se voir."""
        n = 6
        poisson = [2.0] * n
        tweedie = [1.0] * 3 + [2.0] * 3
        resume = rb.resume_stabilite(
            rb.stabilite_temporelle(self._resultats(poisson, tweedie), self._fenetres(n))
        )
        assert resume["delta_pct_premiere_moitie"] == pytest.approx(-50.0)
        assert resume["delta_pct_seconde_moitie"] == pytest.approx(0.0)

    def test_un_resume_vide_ne_leve_pas(self):
        assert rb.resume_stabilite(pd.DataFrame()) == {}


class TestBilanParProduit:
    def test_les_trois_verdicts_sont_distingues(self):
        detail = TestComparaison._detail
        poisson = pd.concat([
            detail([1.0] * 5, produit="ameliore"),
            detail([1.0] * 5, produit="egal"),
            detail([1.0] * 5, produit="degrade"),
        ], ignore_index=True)
        tweedie = pd.concat([
            detail([0.5] * 5, produit="ameliore"),
            detail([1.0] * 5, produit="egal"),
            detail([1.5] * 5, produit="degrade"),
        ], ignore_index=True)
        resultats = {
            rb.REFERENCE: TestComparaison._resultat(poisson),
            rb.CANDIDAT: TestComparaison._resultat(tweedie),
        }
        bilan = rb.bilan_par_produit(resultats).set_index("produit")
        assert bilan.loc["ameliore", "verdict"] == "ameliore"
        assert bilan.loc["egal", "verdict"] == "egalise"
        assert bilan.loc["degrade", "verdict"] == "degrade"

    def test_les_fenetres_gagnees_sont_comptees_par_produit(self):
        detail = TestComparaison._detail
        poisson = detail([2.0] * 10, produit="p")
        tweedie = detail([1.0] * 6 + [3.0] * 4, produit="p")
        resultats = {
            rb.REFERENCE: TestComparaison._resultat(poisson),
            rb.CANDIDAT: TestComparaison._resultat(tweedie),
        }
        ligne = rb.bilan_par_produit(resultats).iloc[0]
        assert ligne["fenetres_gagnees"] == 6
        assert ligne["fenetres_evaluees"] == 10


# --- Non-regression sur la configuration ----------------------------------------


class TestAucuneEcriture:
    def test_le_module_n_ecrit_pas_dans_la_configuration(self):
        for interdit in ("yaml", "dump", "safe_dump"):
            assert interdit not in CODE, (
                f"{interdit!r} apparait dans le CODE : ce module ne doit rien "
                "ecrire dans la configuration."
            )

    def test_la_seule_ecriture_texte_est_le_rapport(self):
        """Une seule `write_text`, et elle vise `CHEMIN_RAPPORT`."""
        assert CODE.count("write_text") == 1
        assert "CHEMIN_RAPPORT . write_text" in " ".join(CODE.split())

    def test_les_chemins_ecrits_restent_dans_reports_et_processed(self):
        for chemin in (rb.CHEMIN_RAPPORT, rb.CHEMIN_DETAIL, rb.CHEMIN_PAR_FENETRE,
                       rb.CHEMIN_SYNTHESE, rb.CHEMIN_PAR_PRODUIT, rb.CHEMIN_STABILITE):
            assert chemin.parts[0] in ("reports", "data"), chemin
            assert "config" not in chemin.parts, chemin

    def test_le_module_ne_lance_ni_optuna_ni_recalage(self):
        for interdit in ("optuna", "optimize_lgbm", "recalage"):
            assert interdit.lower() not in CODE.lower(), (
                f"{interdit!r} apparait dans le CODE : hors perimetre de cette "
                "experience."
            )

    def test_le_module_ne_traite_que_la_maille_15min(self):
        assert rb.MAILLE == "15min"
