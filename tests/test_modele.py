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

from src.config_loader import MAILLES, load_config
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

    def test_une_categorielle_exclue_n_est_pas_annoncee(self, jeu_factice, config):
        """Une categorielle ECARTEE des variables ne part pas a LightGBM.

        Le filtre doit porter sur les colonnes explicatives, pas sur celles du
        DataFrame : la colonne reste dans le jeu, mais elle n'est plus une
        variable. L'annoncer quand meme fait lever LightGBM —

            Wrong type(str) or unknown name(produit) in categorical_feature

        — parce qu'il ne la trouve pas dans la matrice recue. Le cas se produit
        des qu'une experience retire une categorielle : l'ablation de la famille
        `produit` (etape 8.4) est la premiere a le faire.
        """
        variante = copy.deepcopy(config)
        variante["modele_lgbm"]["colonnes_exclues"] = (
            list(variante["modele_lgbm"]["colonnes_exclues"]) + ["produit"]
        )
        assert "produit" in jeu_factice.columns
        assert "produit" not in lgbm.colonnes_explicatives(jeu_factice, variante)
        assert "produit" not in lgbm.colonnes_categorielles(jeu_factice, variante)

    def test_une_categorielle_retenue_est_annoncee(self, jeu_factice, config):
        """Contre-epreuve : sans exclusion, `produit` reste bien declare."""
        assert "produit" in lgbm.colonnes_categorielles(jeu_factice, config)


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
        """Verrou de D-059 : `produits_servis` a 15min et a l'heure, `tous_produits` au jour.

        **Ce test encode une decision, pas un comportement.** S'il echoue, la
        question n'est pas de le realigner sur la configuration : c'est que la
        configuration s'est ecartee du journal. Il faut alors soit revenir a la
        valeur decidee, soit ecrire une nouvelle entree qui remplace D-059 — et
        mettre ce test a jour EN MEME TEMPS, en citant le nouveau numero.

        Le precedent : la version 6b de ce test verrouillait D-050
        (`tous_sauf_batch` a 15 minutes). L'etape 7 a change la configuration et
        reecrit le test pour qu'il passe, sans entree au journal. Le seul
        mecanisme du depot capable de signaler l'ecart a ainsi ete desarme, et
        l'ecart n'a ete retrouve qu'a l'audit.
        """
        assert lgbm.perimetre_de_la_maille(config, "15min") == "produits_servis"
        assert lgbm.perimetre_de_la_maille(config, "heure") == "produits_servis"
        assert lgbm.perimetre_de_la_maille(config, "jour") == "tous_produits"

    def test_les_hyperparametres_optimises_ne_sont_pas_appliques(self, config):
        """Verrou de D-061 : le fichier annexe existe, mais `modele_lgbm` fait foi.

        Leur apport mesure est nul (+0,06 % a 15 min). Les appliquer rendrait 6a,
        6b et 6c incomparables sans rien gagner : c'est un arbitrage d'etape 8,
        pas un effet de bord du chargement de la configuration.
        """
        from src.config_loader import hyperparametres_optimises

        optimises = hyperparametres_optimises(config, "15min")
        if not optimises:
            pytest.skip("config/hyperparametres_optimises.yaml absent (avant etape 7)")

        # SANS maille.
        effectifs = lgbm.parametres_lgbm(config)
        assert effectifs["learning_rate"] == config["modele_lgbm"]["learning_rate"]
        assert effectifs["learning_rate"] != optimises["learning_rate"]
        assert effectifs["num_leaves"] != optimises["num_leaves"]

        # AVEC maille — le trou par lequel le defaut est passe. La version
        # precedente de ce test n'appelait que la forme sans maille, alors que
        # `entrainer` appelle TOUJOURS la forme avec maille : le verrou etait
        # pose a cote de la porte. `parametres_lgbm` lisait alors
        # `config["hyperparametres_optimises"]` et ecrasait `modele_lgbm`,
        # exactement ce que D-061 interdit.
        for maille in MAILLES:
            avec_maille = lgbm.parametres_lgbm(config, maille)
            assert avec_maille == effectifs, (
                f"parametres_lgbm(config, {maille!r}) doit etre identique a la "
                "forme sans maille : les hyperparametres optimises ne sont pas "
                "appliques automatiquement (D-061)."
            )

    def test_les_hyperparametres_explicites_sont_appliques(self, config):
        """La seule voie ouverte : une substitution explicite, comme le fait Optuna."""
        effectifs = lgbm.parametres_lgbm(
            config, "15min", hyperparametres={"learning_rate": 0.123},
        )
        assert effectifs["learning_rate"] == 0.123
        assert effectifs["num_leaves"] == config["modele_lgbm"]["num_leaves"]

    def test_les_cles_hors_lgbm_ne_sont_pas_transmises(self, config):
        """Aucune cle de pilotage ne part dans `lgb.train`.

        `produits_batch` est une liste de libelles produit, `prefixes_exclus` une
        liste de prefixes de colonnes, `iterations_minimum_convergence` un seuil
        de diagnostic : aucune n'est un parametre LightGBM. Elles etaient
        transmises jusqu'ici et silencieusement ignorees.
        """
        effectifs = lgbm.parametres_lgbm(config, "15min")
        for cle in lgbm._CLES_HORS_LGBM:
            assert cle not in effectifs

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
    def test_aucun_module_de_modelisation_n_ouvre_le_test(self):
        """Contrôle textuel : `charger_test` n'apparaît dans AUCUN module de `src/models/`.

        Le balayage est exhaustif et non plus nominatif. La version précédente
        listait deux fichiers en dur ; `optimize_lgbm.py` et `run_ablation.py`,
        créés depuis, échappaient donc au garde-fou. Un contrôle qui ne suit pas
        la création des modules ne protège que le passé.

        Deux modules sont exemptés, et deux seulement :

        - `data_preparation.py`, qui DÉFINIT la fonction et son garde-fou (D-040) ;
        - `evaluate_final.py`, l'évaluation finale de l'étape 12 — le seul module
          du projet AUTORISÉ à ouvrir le test, et la raison d'être du scellé.
          L'exemption est nominative : elle nomme un module précis plutôt que
          d'assouplir le balayage, pour qu'un nouveau module qui ouvrirait le
          test continue d'échouer ici. Ce que ce test protège reste intact —
          aucun module de RÉGLAGE ne peut consulter le test.
          `tests/test_evaluate_final.py` verrouille de son côté que cette
          ouverture est unique, motivée et sans réentraînement.

        Le contrôle porte sur l'ARBRE SYNTAXIQUE, pas sur le texte : seul un
        véritable appel `charger_test(...)` compte. Un balayage textuel se
        déclenchait sur les mentions en docstring et — surtout — sur les
        chaînes de caractères qui NOMMENT l'appel pour le rechercher, comme la
        liste `APPELS_TEST_INTERDITS` de `audit_final_freeze.py`, qui audite
        précisément l'absence de cet appel. Un garde-fou qui accuse l'outil
        chargé de le faire respecter finit par être désactivé, et c'est
        exactement ce qu'il ne faut pas.

        L'AST est aussi plus STRICT que le texte : il ne peut pas être contourné
        en coupant l'appel sur deux lignes ou en l'entourant d'accents graves.
        """
        import ast
        from pathlib import Path

        # `evaluate_final_heure.py` — evaluation finale du modele C — est
        # exempte au meme titre que celle du modele A : ces deux modules SONT
        # l'ouverture legitime du test, chacun pour son modele. Le pendant de
        # cette exemption est
        # `test_evaluate_final.py::test_seul_module_de_modelisation_a_ouvrir_le_test`,
        # qui verifie qu'aucun AUTRE module ne le fait : les deux tests forment
        # la paire, et l'exemption ne peut pas s'elargir en silence.
        exemptes = {
            "data_preparation.py", "evaluate_final.py", "evaluate_final_heure.py",
        }
        modules = [
            m for m in Path("src/models").glob("*.py") if m.name not in exemptes
        ]
        assert modules, "aucun module trouvé — le glob est-il correct ?"

        fautifs = {}
        for module in modules:
            source = module.read_text(encoding="utf-8")
            try:
                arbre = ast.parse(source)
            except SyntaxError as erreur:  # pragma: no cover - defensif
                raise AssertionError(
                    f"{module.as_posix()} est illisible ({erreur}) : le garde-fou "
                    "ne peut pas se prononcer, ce qui vaut echec."
                ) from erreur

            appels = []
            for noeud in ast.walk(arbre):
                if not isinstance(noeud, ast.Call):
                    continue
                # `charger_test(...)` comme `prep.charger_test(...)`.
                fonction = noeud.func
                nom = (
                    fonction.attr if isinstance(fonction, ast.Attribute)
                    else fonction.id if isinstance(fonction, ast.Name)
                    else None
                )
                if nom == "charger_test":
                    appels.append(f"ligne {noeud.lineno}")
            if appels:
                fautifs[module.as_posix()] = appels
        assert not fautifs, f"Ces modules ouvrent le jeu de test : {fautifs}"
