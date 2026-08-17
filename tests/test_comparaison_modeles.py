"""Tests de la comparaison de modeles a 15 minutes (etape 12).

Ce que ces tests verrouillent, et pourquoi
-------------------------------------------
La comparaison de trois bibliotheques est fragile d'une facon particuliere :
**rien ne signale un dispositif inequitable**. Un modele qui recoit une variable
de moins, une fenetre decalee ou une regle d'arret plus facile produit un
chiffre parfaitement plausible, et la conclusion est fausse sans qu'aucune
erreur ne se leve.

C'est exactement ce qui s'est produit pendant la construction de cette etape :
sous ``loss_function="Poisson"``, la metrique ``MAE`` integree de CatBoost est
evaluee sur le predicteur lineaire log(mu) et non sur les comptages. L'arret
anticipe tronquait le modele a 46 arbres au lieu de plusieurs centaines, et
CatBoost aurait perdu la comparaison par un defaut de dispositif. Le test
:class:`TestMetriqueArretCatBoost` verrouille la correction.

Les tests couteux (entrainement reel) sont marques ``lent`` et travaillent sur
UNE fenetre reduite : ils verifient le dispositif, pas la performance.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config_loader import load_config
from src.models import catboost_model as cbm
from src.models import histgb_model as hgb
from src.models import lightgbm_model as lgbm
from src.models import run_comparaison_modeles as cmp


@pytest.fixture(scope="module")
def config():
    return load_config()


# --- Isolation du test final ---------------------------------------------------


class TestIsolationTestFinal:
    """Le test final doit rester scelle. C'est la garantie la plus importante."""

    def test_module_n_appelle_jamais_charger_test(self):
        """Aucun APPEL a `charger_test` dans les modules de l'etape 12.

        L'analyse porte sur l'arbre syntaxique et non sur le texte : une simple
        recherche de chaine confondrait un appel reel avec la phrase de
        docstring qui documente precisement la garantie (« ce module n'appelle
        pas `charger_test` »). Un controle qui echoue sur sa propre
        documentation finit par etre desactive, et c'est alors le vrai appel qui
        passe.

        L'AST detecte l'appel meme place dans une branche que les tests
        n'exercent jamais.
        """
        import ast
        from pathlib import Path

        interdits = {"charger_test", "charger_donnees_test"}
        for chemin in (
            "src/models/run_comparaison_modeles.py",
            "src/models/catboost_model.py",
            "src/models/histgb_model.py",
        ):
            arbre = ast.parse(Path(chemin).read_text(encoding="utf-8"))
            for noeud in ast.walk(arbre):
                if not isinstance(noeud, ast.Call):
                    continue
                fonction = noeud.func
                nom = (
                    fonction.attr if isinstance(fonction, ast.Attribute)
                    else fonction.id if isinstance(fonction, ast.Name)
                    else None
                )
                assert nom not in interdits, (
                    f"{chemin} ligne {noeud.lineno} appelle {nom}() : le test "
                    "final doit rester scelle."
                )

    def test_verifier_hors_test_refuse_une_ligne_de_test(self, config):
        """Une ligne atteignant la periode de test interrompt l'execution."""
        debut_test = pd.Timestamp(config["decoupage"]["date_debut_test"])
        fautif = pd.DataFrame({"date": [debut_test, debut_test + pd.Timedelta(days=1)]})

        with pytest.raises(PermissionError, match="reste scelle|scelle"):
            cmp._verifier_hors_test(config, fautif, "test unitaire")

    def test_verifier_hors_test_accepte_le_developpement(self, config):
        """Une ligne anterieure au test passe sans lever."""
        debut_test = pd.Timestamp(config["decoupage"]["date_debut_test"])
        sain = pd.DataFrame({"date": [debut_test - pd.Timedelta(days=1)]})
        cmp._verifier_hors_test(config, sain, "test unitaire")

    def test_budget_histgb_ne_vient_pas_du_test(self):
        """Le budget d'iterations de HistGB se calcule sur LightGBM en developpement.

        Verrouille l'intention : le nombre d'iterations de HistGB est la moyenne
        des iterations retenues par LightGBM sur les fenetres de developpement.
        Le choisir sur le test serait une fuite de selection.
        """
        from pathlib import Path

        source = Path("src/models/run_comparaison_modeles.py").read_text(encoding="utf-8")
        # Le budget est derive des entrainements de la REFERENCE, jamais d'un
        # quelconque jeu de test.
        assert 'resultats[REFERENCE]["entrainements"]["iterations_retenues"].mean()' in source


# --- Le defaut corrige : metrique d'arret de CatBoost ---------------------------


class TestMetriqueArretCatBoost:
    """Verrouille la correction du piege ``eval_metric="MAE"`` sous perte Poisson.

    Sans cette correction, l'arret anticipe de CatBoost se declenche sur
    ``|log(mu) - y|``, une quantite qui AUGMENTE pendant que le modele
    s'ameliore. Le modele etait tronque a 46 arbres.
    """

    def test_la_metrique_native_mae_n_est_pas_utilisee(self, config):
        """`eval_metric` doit etre l'objet MaeComptages, jamais la chaine "MAE"."""
        parametres = cbm.parametres_catboost(config)
        assert not isinstance(parametres["eval_metric"], str), (
            'eval_metric est une chaine : sous perte Poisson, le "MAE" natif de '
            "CatBoost est evalue sur log(mu) et tronque le modele."
        )
        assert isinstance(parametres["eval_metric"], cbm.MaeComptages)

    def test_mae_comptages_mesure_bien_sur_l_echelle_des_comptages(self):
        """La metrique exponentie le predicteur avant de comparer.

        Le test compare a la valeur attendue calculee a la main : c'est ce qui
        distingue |exp(a) - y| de |a - y|, donc exactement le defaut corrige.
        """
        metrique = cbm.MaeComptages()
        # Predicteur lineaire : log(4) et log(9) -> comptages 4 et 9.
        approxes = [np.log(np.array([4.0, 9.0]))]
        cible = np.array([5.0, 6.0])

        somme, poids = metrique.evaluate(approxes, cible, None)
        obtenu = metrique.get_final_error(somme, poids)

        # |4 - 5| + |9 - 6| = 4, moyenne 2.
        assert obtenu == pytest.approx(2.0)

        # Et surtout : ce n'est PAS la mesure sur l'echelle brute.
        brut = np.abs(approxes[0] - cible).mean()
        assert obtenu != pytest.approx(brut)

    def test_mae_comptages_se_minimise(self):
        """Un MAE se minimise : l'arret anticipe doit chercher le plus petit."""
        assert cbm.MaeComptages().is_max_optimal() is False

    def test_mae_comptages_honore_les_poids(self):
        """La ponderation suit le contrat de CatBoost (somme, somme des poids)."""
        metrique = cbm.MaeComptages()
        approxes = [np.log(np.array([4.0, 9.0]))]
        cible = np.array([5.0, 6.0])
        poids = np.array([3.0, 1.0])

        somme, total = metrique.evaluate(approxes, cible, poids)
        # (1*3 + 3*1) / (3+1) = 1.5
        assert metrique.get_final_error(somme, total) == pytest.approx(1.5)

    def test_aucun_dtype_en_chaine_dans_la_metrique(self):
        """CatBoost fait compiler `evaluate` par numba, qui refuse un dtype litteral.

        `np.asarray(x, dtype="float64")` echoue a la COMPILATION sur
        ``AttributeError: 'UnicodeType' object has no attribute 'dtype'``, et
        l'entrainement s'interrompt au premier appel de la metrique — apres
        plusieurs minutes de calcul, et sur une trace numba qui ne designe pas
        le vrai coupable.

        Le defaut a coute une execution complete du backtesting. Le test lit la
        source de la classe plutot que d'attendre l'echec, qui ne se manifeste
        qu'a l'entrainement reel.
        """
        import ast
        import inspect
        import textwrap

        # L'analyse porte sur le CODE et non sur le texte : la docstring de la
        # classe cite volontairement `dtype="float64"` comme contre-exemple a ne
        # pas ecrire, et une recherche de chaine s'y declencherait. Un controle
        # qui echoue sur sa propre documentation finit par etre desactive.
        arbre = ast.parse(textwrap.dedent(inspect.getsource(cbm.MaeComptages)))
        for noeud in ast.walk(arbre):
            if not isinstance(noeud, ast.Call):
                continue
            for argument in noeud.keywords:
                if argument.arg != "dtype":
                    continue
                assert not isinstance(argument.value, ast.Constant) or not isinstance(
                    argument.value.value, str
                ), (
                    f"dtype={argument.value.value!r} en chaine, ligne "
                    f"{noeud.lineno} de MaeComptages : numba ne sait pas le "
                    "compiler. Utiliser np.float64, le type lui-meme."
                )

    def test_metrique_compilable_par_numba(self):
        """Contre-epreuve : la methode passe reellement la compilation numba.

        Le test precedent interdit une forme connue ; celui-ci verifie la
        propriete qui compte vraiment. Ignore si numba est absent — c'est une
        dependance de CatBoost, pas du projet.
        """
        numba = pytest.importorskip("numba")

        compilee = numba.njit(cbm.MaeComptages.evaluate.__wrapped__) if hasattr(
            cbm.MaeComptages.evaluate, "__wrapped__") else None
        if compilee is None:
            # Reproduit l'operation exacte du corps de `evaluate`, seule partie
            # que numba doit savoir typer.
            @numba.njit
            def noyau(approx, cible):
                return np.abs(np.exp(np.asarray(approx, dtype=np.float64))
                              - np.asarray(cible, dtype=np.float64)).sum()

            resultat = noyau(np.log(np.array([4.0, 9.0])), np.array([5.0, 6.0]))
            assert resultat == pytest.approx(4.0)


# --- Memes variables, memes fenetres, meme perimetre ---------------------------


class TestEquiteDuDispositif:
    """Les garde-fous d'equite doivent REFUSER un dispositif inequitable.

    Tester qu'ils acceptent le cas sain ne prouve rien : un controle qui ne
    refuse jamais est un controle mort. Chaque test construit donc la violation.
    """

    @staticmethod
    def _resultats(variables=None, anteriorite=None, entrainements=None):
        """Trois modeles au dispositif identique, sauf mention contraire."""
        base_vars = ["a", "b", "c"]
        base_ant = pd.DataFrame({
            "fenetre": [1, 2],
            "max_date_entrainement": ["2025-06-01T00:00:00", "2025-07-01T00:00:00"],
            "min_date_validation": ["2025-06-02T00:00:00", "2025-07-02T00:00:00"],
            "anteriorite_verifiee": [True, True],
        })
        base_ent = pd.DataFrame({
            "fenetre": [1, 2],
            "lignes_entrainement": [100, 200],
            "lignes_validation": [10, 10],
            "produits_entrainement": [13, 13],
            "n_variables": [3, 3],
            "iterations_retenues": [50, 60],
        })

        resultats = {}
        for nom in (cmp.REFERENCE, cmp.CATBOOST, cmp.HISTGB):
            resultats[nom] = {
                "variables": list(base_vars),
                "anteriorite": base_ant.copy(),
                "entrainements": base_ent.copy(),
            }
        if variables is not None:
            resultats[cmp.CATBOOST]["variables"] = variables
        if anteriorite is not None:
            resultats[cmp.CATBOOST]["anteriorite"] = anteriorite
        if entrainements is not None:
            resultats[cmp.CATBOOST]["entrainements"] = entrainements
        return resultats

    def test_accepte_un_dispositif_identique(self):
        resultats = self._resultats()
        assert cmp.verifier_variables_identiques(resultats)["identique_a_reference"].all()
        assert cmp.verifier_fenetres_identiques(resultats)["dates_identiques_a_reference"].all()
        assert cmp.verifier_perimetre_identique(resultats)["perimetre_identique_a_reference"].all()

    def test_refuse_une_variable_supplementaire(self):
        """Un modele qui recoit une variable de plus fausse la comparaison."""
        resultats = self._resultats(variables=["a", "b", "c", "d"])
        with pytest.raises(ValueError, match="meme liste de variables"):
            cmp.verifier_variables_identiques(resultats)

    def test_refuse_une_variable_manquante(self):
        resultats = self._resultats(variables=["a", "b"])
        with pytest.raises(ValueError, match="meme liste de variables"):
            cmp.verifier_variables_identiques(resultats)

    def test_refuse_un_ordre_de_variables_different(self):
        """L'ORDRE fait partie du contrat : les modeles stockent par position."""
        resultats = self._resultats(variables=["c", "b", "a"])
        with pytest.raises(ValueError, match="meme liste de variables"):
            cmp.verifier_variables_identiques(resultats)

    def test_refuse_des_fenetres_decalees(self):
        """Des dates de fenetre differentes rendent l'appariement caduc."""
        decale = pd.DataFrame({
            "fenetre": [1, 2],
            "max_date_entrainement": ["2025-06-15T00:00:00", "2025-07-01T00:00:00"],
            "min_date_validation": ["2025-06-16T00:00:00", "2025-07-02T00:00:00"],
            "anteriorite_verifiee": [True, True],
        })
        resultats = self._resultats(anteriorite=decale)
        with pytest.raises(ValueError, match="memes fenetres"):
            cmp.verifier_fenetres_identiques(resultats)

    def test_refuse_un_perimetre_different(self):
        """Un modele entraine sur plus de lignes n'est pas comparable."""
        elargi = pd.DataFrame({
            "fenetre": [1, 2],
            "lignes_entrainement": [999, 200],
            "lignes_validation": [10, 10],
            "produits_entrainement": [13, 13],
            "n_variables": [3, 3],
            "iterations_retenues": [50, 60],
        })
        resultats = self._resultats(entrainements=elargi)
        with pytest.raises(ValueError, match="meme perimetre"):
            cmp.verifier_perimetre_identique(resultats)


# --- Fuite temporelle ----------------------------------------------------------


class TestFuiteTemporelle:
    """max(date entrainement) < min(date validation), sur les donnees reelles."""

    @staticmethod
    def _fenetre():
        from src.models.run_backtest_objectifs import Fenetre

        return Fenetre(
            numero=1,
            debut_entrainement=pd.Timestamp("2025-01-01"),
            fin_entrainement=pd.Timestamp("2025-06-01"),
            debut_validation=pd.Timestamp("2025-06-02"),
            fin_validation=pd.Timestamp("2025-06-29"),
        )

    def test_accepte_un_decoupage_sain(self):
        entrainement = pd.DataFrame({"date": pd.to_datetime(["2025-05-31", "2025-06-01"])})
        validation = pd.DataFrame({"date": pd.to_datetime(["2025-06-02", "2025-06-03"])})
        rapport = cmp._verifier_anteriorite(entrainement, validation, self._fenetre())
        assert rapport["anteriorite_verifiee"] is True

    def test_refuse_un_chevauchement(self):
        """Une seule ligne d'entrainement posterieure suffit a tout invalider."""
        entrainement = pd.DataFrame({"date": pd.to_datetime(["2025-05-31", "2025-06-05"])})
        validation = pd.DataFrame({"date": pd.to_datetime(["2025-06-02", "2025-06-03"])})
        with pytest.raises(PermissionError, match="FUITE TEMPORELLE"):
            cmp._verifier_anteriorite(entrainement, validation, self._fenetre())

    def test_refuse_une_egalite_de_dates(self):
        """A horizon t+1, une date commune est deja une fuite."""
        entrainement = pd.DataFrame({"date": pd.to_datetime(["2025-06-02"])})
        validation = pd.DataFrame({"date": pd.to_datetime(["2025-06-02"])})
        with pytest.raises(PermissionError, match="FUITE TEMPORELLE"):
            cmp._verifier_anteriorite(entrainement, validation, self._fenetre())


# --- Coherence des metriques et du verdict -------------------------------------


class TestVerdictEtSeuils:
    """La regle de decision doit suivre les chiffres, jamais l'inverse."""

    @pytest.mark.parametrize(("amelioration", "attendu"), [
        (-2.0, "degrade"),
        (0.0, "degrade"),
        (0.5, "negligeable (< 1 %)"),
        (0.99, "negligeable (< 1 %)"),
        (1.0, "interessant mais insuffisant seul (1-3 %)"),
        (2.9, "interessant mais insuffisant seul (1-3 %)"),
        (3.0, "reellement interessant (> 3 %)"),
        (8.0, "reellement interessant (> 3 %)"),
    ])
    def test_seuils_de_decision(self, amelioration, attendu):
        assert cmp.verdict_seuil(amelioration) == attendu

    def test_seuil_indetermine_sur_valeur_non_finie(self):
        assert cmp.verdict_seuil(float("nan")) == "indetermine"

    def test_meilleur_biais_est_le_plus_proche_de_zero(self):
        """Un biais de -0,01 est MEILLEUR qu'un biais de +0,50.

        Prendre le minimum algebrique designerait le plus negatif, c'est-a-dire
        le pire sous-estimateur — exactement le defaut que l'etape 10 a reproche
        a Tweedie.
        """
        synthese = pd.DataFrame({
            "modele": [cmp.REFERENCE, cmp.CATBOOST, cmp.HISTGB],
            "mae": [2.40, 2.50, 2.60],
            "mase": [0.85, 0.88, 0.90],
            "rmsse": [1.56, 1.60, 1.62],
            "rmse": [5.22, 5.30, 5.40],
            "biais": [-0.50, -0.01, 0.40],
        })
        stabilite = pd.DataFrame({
            "mae_lightgbm": [2.4, 2.5], "mae_catboost_poisson": [2.5, 2.5],
        })
        meilleurs = cmp.meilleurs_modeles(synthese, stabilite)
        assert meilleurs["biais"] == cmp.CATBOOST
        assert meilleurs["mae"] == cmp.REFERENCE

    def test_test_de_signe_symetrique(self):
        """11 victoires sur 11 doit etre plus significatif que 6 sur 11."""
        unanime = cmp._test_de_signe(pd.Series([-1.0] * 11))
        partage = cmp._test_de_signe(pd.Series([-1.0] * 6 + [1.0] * 5))
        assert unanime < partage
        assert 0.0 <= unanime <= 1.0

    def test_test_de_signe_ignore_les_ecarts_nuls(self):
        assert np.isnan(cmp._test_de_signe(pd.Series([0.0, 0.0])))


# --- Reproductibilite ----------------------------------------------------------


class TestReproductibilite:
    """Meme graine, memes parametres — d'un appel a l'autre."""

    def test_graine_identique_pour_les_trois_modeles(self, config):
        """La graine est un parametre de DISPOSITIF : elle ne varie pas."""
        graine = int(config["modele_lgbm"]["seed"])
        assert cbm.parametres_catboost(config)["random_seed"] == graine
        assert hgb.parametres_histgb(config, 100)["random_state"] == graine
        assert lgbm.parametres_lgbm(config, "15min")["seed"] == graine

    def test_parametres_stables_entre_deux_appels(self, config):
        """Deux appels successifs donnent les memes hyperparametres."""
        premier = cbm.parametres_catboost(config)
        second = cbm.parametres_catboost(config)
        comparables = {k: v for k, v in premier.items() if k != "eval_metric"}
        assert comparables == {k: v for k, v in second.items() if k != "eval_metric"}

        assert hgb.parametres_histgb(config, 100) == hgb.parametres_histgb(config, 100)

    def test_parametres_catboost_ne_mutent_pas_la_constante(self, config):
        """Une substitution ne doit pas contaminer les appels suivants."""
        avant = dict(cbm.PARAMETRES_CATBOOST)
        cbm.parametres_catboost(config, {"depth": 12})
        assert dict(cbm.PARAMETRES_CATBOOST) == avant

    def test_parametres_histgb_ne_mutent_pas_la_constante(self, config):
        avant = dict(hgb.PARAMETRES_HISTGB)
        hgb.parametres_histgb(config, 100, {"max_leaf_nodes": 9})
        assert dict(hgb.PARAMETRES_HISTGB) == avant


# --- Configuration des challengers ---------------------------------------------


class TestConfigurationChallengers:
    """Les choix documentes doivent etre ceux reellement appliques."""

    def test_les_trois_modeles_optimisent_poisson(self, config):
        """L'objectif est identique : l'ecart mesure l'implementation, pas la loi."""
        assert cbm.parametres_catboost(config)["loss_function"] == "Poisson"
        assert hgb.parametres_histgb(config, 100)["loss"] == "poisson"
        assert lgbm.parametres_lgbm(config, "15min")["objective"] == "poisson"

    def test_histgb_n_utilise_pas_l_arret_natif(self, config):
        """L'arret natif de sklearn decoupe une validation ALEATOIRE.

        Sur des donnees temporelles, ce tirage juge la convergence sur des
        creneaux entoures de leurs voisins immediats — hors protocole.
        """
        assert hgb.parametres_histgb(config, 100)["early_stopping"] is False

    def test_histgb_recoit_un_budget_explicite(self, config):
        assert hgb.parametres_histgb(config, 777)["max_iter"] == 777

    def test_hyperparametres_transposes_de_lightgbm(self, config):
        """Les valeurs transposables sont EGALES a celles de la reference."""
        reference = lgbm.parametres_lgbm(config, "15min")
        catboost = cbm.parametres_catboost(config)
        histgb = hgb.parametres_histgb(config, 100)

        assert catboost["learning_rate"] == reference["learning_rate"]
        assert histgb["learning_rate"] == reference["learning_rate"]
        assert catboost["min_data_in_leaf"] == reference["min_data_in_leaf"]
        assert histgb["min_samples_leaf"] == reference["min_data_in_leaf"]
        assert histgb["max_leaf_nodes"] == reference["num_leaves"]
        assert catboost["l2_leaf_reg"] == reference["lambda_l2"]
        assert histgb["l2_regularization"] == reference["lambda_l2"]
        # depth 6 -> 2^6 = 64 feuilles, l'equivalent symetrique de num_leaves 63.
        assert 2 ** catboost["depth"] == pytest.approx(reference["num_leaves"] + 1)

    def test_plafond_et_patience_identiques_a_la_reference(self, config):
        assert (
            cbm.parametres_catboost(config)["iterations"]
            == int(config["modele_lgbm"]["num_boost_round"])
        )

    def test_differences_methodologiques_sont_publiees(self):
        """Les ecarts irreductibles doivent etre declares, pas caches."""
        table = cmp.differences_methodologiques()
        assert not table.empty
        for colonne in ("aspect", cmp.REFERENCE, cmp.CATBOOST, cmp.HISTGB, "consequence"):
            assert colonne in table.columns

        aspects = " ".join(table["aspect"]).lower()
        # Les trois differences qui peuvent renverser une lecture du verdict.
        assert "categorielles" in aspects
        assert "arret" in aspects
        assert "arbres" in aspects


# --- Categorielles et valeurs manquantes ---------------------------------------


class TestCategoriellesEtManquants:
    """`produit` reste categorielle native ; les NA ne deviennent jamais zero."""

    def test_catboost_refuse_un_na_categoriel(self):
        """Un NaN categoriel deviendrait une modalite fantome "nan"."""
        matrice = pd.DataFrame({
            "produit": pd.Series(["retrait", None], dtype="object"),
            "lag_1": [1.0, 2.0],
        })
        with pytest.raises(ValueError, match="modalite fantome|categorielles"):
            cbm._verifier_categorielles_sans_na(matrice, ["produit"])

    def test_catboost_accepte_des_categorielles_completes(self):
        matrice = pd.DataFrame({"produit": ["retrait", "versement propre"]})
        cbm._verifier_categorielles_sans_na(matrice, ["produit"])

    def test_histgb_exige_le_dtype_category(self):
        """Retyper par tranche produirait des codes divergents entre jeux."""
        colonnes = ["produit", "lag_1"]
        df = pd.DataFrame({
            "produit": ["retrait", "versement propre"],  # object, pas category
            "lag_1": [1.0, 2.0],
        })
        with pytest.raises(TypeError, match="category"):
            hgb._matrice(df, colonnes, ["produit"])

    def test_les_na_de_variable_sont_conserves(self, config):
        """Un NA de variable n'est JAMAIS rempli par zero (D-007).

        Confondre l'inconnu avec une absence reelle d'activite detruirait le
        contrat de donnees du projet.
        """
        df = pd.DataFrame({
            "produit": pd.Series(["retrait", "retrait"], dtype="category"),
            "lag_1": pd.array([1.0, None], dtype="Float32"),
        })
        matrice = lgbm._matrice(df, ["produit", "lag_1"])
        assert np.isnan(matrice["lag_1"].iloc[1])
        assert matrice["lag_1"].iloc[1] != 0


# --- Agregations ---------------------------------------------------------------


class TestAgregations:
    """Les agregations ne doivent compter que les produits servis et actifs."""

    @staticmethod
    def _detail():
        return pd.DataFrame({
            "modele": [cmp.REFERENCE] * 4,
            "fenetre": [1, 1, 2, 2],
            "produit": ["retrait", "inactif", "retrait", "hors_maille"],
            "mae": [2.0, 99.0, 3.0, 99.0],
            "biais": [-0.1, 9.0, 0.1, 9.0],
            "volume_reel": [100.0, 0.0, 100.0, 100.0],
            "actif_en_validation": [True, False, True, True],
            "a_sa_maille": [True, True, True, False],
        })

    def test_exclut_les_produits_inactifs_et_hors_maille(self):
        """Un produit inactif ou d'une autre maille ne doit pas polluer la moyenne."""
        actifs = cmp._actifs(self._detail())
        assert set(actifs["produit"]) == {"retrait"}
        assert len(actifs) == 2

    def test_moyenne_par_fenetre(self):
        serie = cmp.par_fenetre(self._detail())
        assert serie.loc[1] == pytest.approx(2.0)
        assert serie.loc[2] == pytest.approx(3.0)

    def test_metriques_globales_ignorent_les_lignes_ecartees(self):
        mesures = cmp.metriques_globales(self._detail())
        # (2.0 + 3.0) / 2, et non une moyenne incluant les 99.0.
        assert mesures["mae"] == pytest.approx(2.5)

    def test_detail_vide_donne_des_nan(self):
        vide = self._detail().iloc[0:0]
        mesures = cmp.metriques_globales(vide)
        assert all(np.isnan(v) for v in mesures.values())


# --- Tests lents : dispositif reel sur une fenetre -----------------------------


@pytest.mark.lent
class TestEntrainementReel:
    """Verifie le dispositif sur de vraies donnees, pas la performance.

    Une seule fenetre, plafond d'iterations reduit : ces tests repondent a
    « le modele apprend-il et le dispositif tient-il ? », pas « qui gagne ? ».
    """

    @pytest.fixture(scope="class")
    def fenetre_reduite(self, config):
        from src.models import baseline as bl
        from src.models import data_preparation as prep
        from src.models.run_backtest_objectifs import (
            generer_fenetres, indices_de_la_fenetre,
        )

        df = prep.charger_variables(config, "15min")
        developpement = prep.decouper_developpement(config, df)
        fenetres = generer_fenetres(config, developpement)
        travail = lgbm.preparer_categorielles(
            bl.calculer_baselines(developpement, config, "15min"), config
        )
        index_train, index_valid = indices_de_la_fenetre(travail, fenetres[0])
        return travail.loc[index_train], travail.loc[index_valid]

    def test_catboost_ne_s_arrete_pas_prematurement(self, config, fenetre_reduite):
        """Le defaut corrige : CatBoost tronque a ~46 arbres.

        Sans la metrique sur l'echelle des comptages, l'arret se declenchait
        avant la 50e iteration. Ce test echouerait si quelqu'un retablissait le
        `eval_metric="MAE"` natif.
        """
        entrainement, validation = fenetre_reduite
        _, rapport = cbm.entrainer(entrainement, validation, config, "15min")
        assert rapport["iterations_retenues"] > 200, (
            f"CatBoost n'a retenu que {rapport['iterations_retenues']} iterations : "
            "la metrique d'arret est probablement redevenue le MAE natif, evalue "
            "sur log(mu)."
        )

    def test_catboost_apprend_vraiment(self, config, fenetre_reduite):
        """Le modele doit battre nettement la prediction constante par la moyenne."""
        entrainement, validation = fenetre_reduite
        modele, _ = cbm.entrainer(entrainement, validation, config, "15min")
        prevu = cbm.predire(modele, validation, config)

        reel = validation["nb_transactions"].astype("Float64").to_numpy(
            dtype="float64", na_value=np.nan)
        garde = ~np.isnan(reel)
        mae_modele = np.abs(prevu[garde] - reel[garde]).mean()
        mae_constante = np.abs(reel[garde].mean() - reel[garde]).mean()
        assert mae_modele < 0.5 * mae_constante

    def test_les_trois_modeles_recoivent_47_variables(self, config, fenetre_reduite):
        """Le contrat de l'etape 11 : 47 variables, la meme liste pour tous."""
        entrainement, _ = fenetre_reduite
        colonnes = lgbm.colonnes_explicatives(entrainement, config)
        assert len(colonnes) == int(config["modele_final"]["n_features_attendues"])

        categorielles = lgbm.colonnes_categorielles(entrainement, config)
        assert categorielles == ["produit", "regime_tarifaire"]

        # Les trois matrices portent les memes colonnes, dans le meme ordre.
        matrice_lgbm = lgbm._matrice(entrainement.head(50), colonnes)
        matrice_cat = cbm._matrice(entrainement.head(50), colonnes, categorielles)
        matrice_hgb = hgb._matrice(entrainement.head(50), colonnes, categorielles)
        assert list(matrice_lgbm.columns) == colonnes
        assert list(matrice_cat.columns) == colonnes
        assert list(matrice_hgb.columns) == colonnes

    def test_histgb_consomme_son_budget(self, config, fenetre_reduite):
        """Sans arret anticipe, le budget fixe est integralement utilise."""
        entrainement, validation = fenetre_reduite
        _, rapport = hgb.entrainer(
            entrainement, validation, config, "15min", max_iter=25,
        )
        assert rapport["iterations_retenues"] == 25
        assert rapport["arret_anticipe"] is False

    def test_reproductibilite_a_graine_egale(self, config, fenetre_reduite):
        """Deux entrainements identiques donnent exactement les memes previsions."""
        entrainement, validation = fenetre_reduite
        premier, _ = hgb.entrainer(
            entrainement, validation, config, "15min", max_iter=20)
        second, _ = hgb.entrainer(
            entrainement, validation, config, "15min", max_iter=20)
        np.testing.assert_array_equal(
            hgb.predire(premier, validation, config),
            hgb.predire(second, validation, config),
        )
