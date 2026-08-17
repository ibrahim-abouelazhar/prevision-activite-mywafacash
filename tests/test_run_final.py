"""Tests du pipeline final 15 minutes (etape 11).

Ce que ces tests gardent :

A. **Le test reste scelle.** Une ligne >= 2026-05-18 fait echouer le pipeline,
   et le module n'appelle jamais `charger_test`. C'est la garantie la plus
   importante du projet : une fuite de test ne laisse aucune trace mesurable.
B. **Le perimetre est celui qui a ete decide** — les 13 produits servis a
   15 minutes, et eux seuls.
C. **Les variables sont celles du backtesting** — 47, memes noms, meme ordre,
   aucune interdite.
D. **La configuration est celle qui a ete validee** — Poisson, 1100 iterations,
   hyperparametres figes.
E. **Aucun arret anticipe** dans l'entrainement final.
F. **Reproductibilite** — meme fixture et meme graine donnent le meme modele.
G. **Compatibilite** — le modele predit sur les 47 memes variables.

Aucun test ne touche aux donnees reelles : tout passe par
`run_final.fixture_synthetique`.
"""

from __future__ import annotations

import io
import tokenize
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config_loader import load_config
from src.models import lightgbm_model as lgbm
from src.models import run_final as rf


_CHEMIN_MODULE = Path("src/models/run_final.py")
SOURCE = _CHEMIN_MODULE.read_text(encoding="utf-8")


def _code_seul(source: str) -> str:
    """Le source prive de ses commentaires et de ses litteraux.

    Meme motif que dans `tests/test_backtest_objectifs.py` : les garde-fous
    textuels cherchent des APPELS interdits. Sans ce filtrage ils se
    declencheraient sur la prose du module — qui explique justement que
    `charger_test` n'est pas appele. Un test qui echoue parce que le module se
    documente bien est un test qui finira par etre desactive.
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
def fixture(config) -> pd.DataFrame:
    """Petit panel synthetique, 12 jours : assez pour entrainer, rapide a tester."""
    return rf.fixture_synthetique(config, n_jours=12)


@pytest.fixture(scope="module")
def travail(config, fixture) -> pd.DataFrame:
    return rf.preparer(config, fixture)


# --- A. Test scelle -------------------------------------------------------------


class TestTestScelle:
    """Le garde-fou absolu : rien de la periode de test n'atteint l'entrainement."""

    def test_une_ligne_dans_le_test_leve(self, config, fixture):
        """Une seule ligne >= 2026-05-18 suffit a faire echouer le pipeline."""
        pollue = fixture.copy()
        pollue.loc[pollue.index[0], "date"] = pd.Timestamp("2026-05-18 00:00:00")

        with pytest.raises(PermissionError, match="SCELLE"):
            rf.verifier_hors_test(config, pollue, "test unitaire")

    def test_la_borne_est_inclusive(self, config, fixture):
        """2026-05-18 EST dans le test ; 2026-05-17 est le dernier jour permis."""
        debut_test = pd.Timestamp(config["decoupage"]["date_debut_test"])
        assert debut_test == pd.Timestamp("2026-05-18")

        veille = fixture.copy()
        veille.loc[veille.index[0], "date"] = debut_test - pd.Timedelta(minutes=15)
        rf.verifier_hors_test(config, veille, "veille")  # ne leve pas

        pile = fixture.copy()
        pile.loc[pile.index[0], "date"] = debut_test
        with pytest.raises(PermissionError):
            rf.verifier_hors_test(config, pile, "pile")

    def test_preparer_refuse_une_donnee_de_test(self, config, fixture):
        """Le garde-fou est pose AVANT toute preparation, pas apres."""
        pollue = fixture.copy()
        pollue.loc[pollue.index[-1], "date"] = pd.Timestamp("2026-06-01 12:00:00")
        with pytest.raises(PermissionError):
            rf.preparer(config, pollue)

    def test_entrainer_refuse_une_donnee_de_test(self, config, travail):
        """Meme si `preparer` etait contourne, `entrainer_final` re-verifie."""
        pollue = travail.copy()
        pollue.loc[pollue.index[0], "date"] = pd.Timestamp("2026-07-01 08:00:00")
        with pytest.raises(PermissionError):
            rf.entrainer_final(config, pollue)

    def test_le_module_n_appelle_jamais_charger_test(self):
        """Aucun appel a `charger_test`, sous aucune forme, dans le code reel."""
        assert "charger_test" not in CODE, (
            "run_final.py contient un appel a charger_test. Le pipeline "
            "d'entrainement final ne doit avoir AUCUN acces au test scelle, pas "
            "meme « pour verifier »."
        )

    def test_aucune_lecture_directe_du_parquet_hors_developpement(self):
        """Le seul chemin de chargement passe par `decouper_developpement`."""
        assert "decouper_developpement" in CODE
        assert "read_parquet" not in CODE, (
            "run_final.py lit un Parquet en direct, court-circuitant "
            "`decouper_developpement` et donc le filtrage du test."
        )

    def test_absence_de_colonne_date_leve(self, config, fixture):
        """Sans colonne `date`, le garde-fou ne peut pas s'appliquer : on refuse."""
        with pytest.raises(KeyError, match="date"):
            rf.verifier_hors_test(config, fixture.drop(columns="date"), "sans date")


# --- B. Perimetre ---------------------------------------------------------------


class TestPerimetre:
    """Seuls les 13 produits servis a 15 minutes entrent dans l'entrainement."""

    def test_treize_produits(self, config, travail):
        assert travail["produit"].nunique() == rf.N_PRODUITS_ATTENDUS == 13
        assert config["modele_final"]["n_produits_attendus"] == 13

    def test_aucune_liste_de_produits_n_est_dupliquee(self):
        """Le perimetre se DEDUIT de `maille_prevision` ; il n'est jamais enumere.

        D-065 : dupliquer treize libelles dans un second fichier creerait deux
        sources de verite, dont rien n'indiquerait laquelle a servi. Le module
        ne doit donc porter aucune liste de produits.
        """
        assert not hasattr(rf, "PRODUITS_ATTENDUS"), (
            "run_final.py enumere a nouveau les produits. Le perimetre doit se "
            "deduire de `maille_prevision` via `maille_du_produit` (D-065)."
        )
        for libelle in ("CMI TO WALLET", "payement binga", "versement tiers"):
            assert libelle not in CODE

    def test_le_perimetre_se_deduit_de_maille_prevision(self, config):
        """Les 13 produits sortent de `maille_du_produit`, pas d'une liste.

        Ce test lit le vrai jeu de variables s'il est disponible : c'est le seul
        endroit qui peut constater que la configuration designe bien 13 produits
        sur les donnees reelles. Il est ignore si le Parquet est absent — les
        tests ne dependent jamais des donnees (regle de `conftest.py`).
        """
        from src.config_loader import produits_de_la_maille

        chemin = Path(config["chemins"]["features"][rf.MAILLE])
        if not chemin.exists():
            pytest.skip(f"Jeu de variables absent : {chemin}")

        presents = pd.read_parquet(chemin, columns=["produit"])["produit"]
        servis = produits_de_la_maille(config, rf.MAILLE, presents.unique().tolist())
        assert len(servis) == config["modele_final"]["n_produits_attendus"] == 13

    def test_un_produit_etranger_leve(self, config, travail):
        """Un produit servi a une autre maille ne peut pas entrer."""
        intrus = travail.head(96).copy()
        intrus["produit"] = "Virement reçu"  # servi au jour (config.yaml)
        pollue = pd.concat([travail, intrus], ignore_index=True)
        pollue["produit"] = pollue["produit"].astype(str)

        with pytest.raises(ValueError, match="Perimetre viole"):
            rf.verifier_perimetre(config, pollue)

    def test_un_produit_manquant_leve(self, config, travail):
        """Douze produits sur treize est une divergence, pas un detail."""
        premier = sorted(travail["produit"].astype(str).unique())[0]
        ampute = travail[travail["produit"].astype(str) != premier]
        with pytest.raises(ValueError, match="Perimetre viole"):
            rf.verifier_perimetre(config, ampute)

    def test_le_perimetre_configure_est_produits_servis(self, config):
        assert lgbm.perimetre_de_la_maille(config, rf.MAILLE) == "produits_servis"


# --- C. Variables ---------------------------------------------------------------


class TestFeatures:
    """47 variables, memes noms, meme ordre, aucune interdite."""

    def test_quarante_sept_variables(self, config, travail):
        colonnes = lgbm.colonnes_explicatives(travail, config)
        assert len(colonnes) == rf.N_FEATURES_ATTENDUES == 47

    def test_memes_noms_et_meme_ordre_que_le_backtesting(self, config, travail):
        colonnes = lgbm.colonnes_explicatives(travail, config)
        assert tuple(colonnes) == rf.FEATURES_ATTENDUES

    def test_la_liste_figee_compte_bien_47_noms_distincts(self):
        assert len(rf.FEATURES_ATTENDUES) == 47
        assert len(set(rf.FEATURES_ATTENDUES)) == 47

    def test_aucune_variable_interdite_dans_X(self, config, travail):
        X, _, colonnes = rf.construire_xy(config, travail)
        for interdite in rf.COLONNES_INTERDITES:
            assert interdite not in X.columns, f"{interdite} est entree dans X"

    @pytest.mark.parametrize(
        "interdite",
        ["nb_transactions", "date", "slot", "echantillon", "dans_perimetre",
         "donnee_suspecte", "heure", "actif_en_test"],
    )
    def test_chaque_colonne_interdite_est_refusee(self, interdite):
        """Chacune, individuellement, doit faire lever `verifier_features`."""
        with pytest.raises(ValueError, match="interdites"):
            rf.verifier_features([*rf.FEATURES_ATTENDUES, interdite])

    def test_aucune_pred_dans_X(self, config, travail):
        """Les `pred_*` des baselines ne sont pas des variables.

        Elles ne sont pas une fuite temporelle — toutes sont en passe strict —
        mais un modele qui recoit la moyenne mobile en entree ne peut plus etre
        compare honnetement a elle.
        """
        X, _, _ = rf.construire_xy(config, travail)
        assert not [c for c in X.columns if c.startswith("pred_")]

        with pytest.raises(ValueError, match="interdites"):
            rf.verifier_features([*rf.FEATURES_ATTENDUES, "pred_moyenne_mobile_4s"])

    def test_la_cible_n_est_pas_dans_X(self, config, travail):
        X, y, _ = rf.construire_xy(config, travail)
        assert "nb_transactions" not in X.columns
        assert len(X) == len(y)
        assert not y.isna().any()

    def test_une_variable_manquante_leve(self):
        with pytest.raises(ValueError, match="DIVERGENCE DE VARIABLES"):
            rf.verifier_features(list(rf.FEATURES_ATTENDUES[:-1]))

    def test_une_variable_substituee_leve(self):
        """Le compte reste bon : seul un controle par NOM le detecte."""
        substituee = [*rf.FEATURES_ATTENDUES[:-1], "une_variable_inventee"]
        assert len(substituee) == 47
        with pytest.raises(ValueError, match="les noms different"):
            rf.verifier_features(substituee)

    def test_un_ordre_different_leve(self):
        """LightGBM stocke ses variables par position : l'ordre fait partie du contrat."""
        permute = list(rf.FEATURES_ATTENDUES)
        permute[1], permute[2] = permute[2], permute[1]
        with pytest.raises(ValueError, match="DIVERGENCE D'ORDRE"):
            rf.verifier_features(permute)
        rf.verifier_features(permute, ordre_strict=False)  # ne leve pas

    def test_le_pipeline_ne_corrige_jamais_les_variables(self):
        """Aucune reparation silencieuse : le module leve, il ne rattrape pas."""
        assert "DIVERGENCE" in SOURCE
        assert "NE CORRIGE PAS" in SOURCE


# --- D. Configuration -----------------------------------------------------------


class TestConfiguration:
    """Les parametres reellement transmis a LightGBM sont ceux qui ont ete decides."""

    def test_objectif_poisson(self, config):
        assert rf.parametres_finaux(config)["objective"] == "poisson"
        assert rf.OBJECTIVE == "poisson"

    def test_num_iterations_vaut_1100(self):
        assert rf.NUM_ITERATIONS == 1100

    def test_metric_l1(self, config):
        """`metric: l1` — le protocole sous lequel 1100 a ete choisi (D-064)."""
        assert rf.parametres_finaux(config)["metric"] == "l1"

    @pytest.mark.parametrize(
        ("cle", "attendu"),
        [
            ("learning_rate", 0.05),
            ("num_leaves", 63),
            ("min_data_in_leaf", 200),
            ("feature_fraction", 0.8),
            ("bagging_fraction", 0.8),
            ("bagging_freq", 1),
            ("lambda_l2", 1.0),
            ("seed", 42),
        ],
    )
    def test_hyperparametres_conformes(self, config, cle, attendu):
        assert rf.parametres_finaux(config)[cle] == attendu

    def test_random_state_42(self, config):
        assert int(config["modelisation"]["random_state"]) == 42

    def test_verifier_configuration_detecte_une_derive(self, config):
        """Un hyperparametre modifie doit interrompre, pas passer."""
        import copy

        derive = copy.deepcopy(config)
        derive["modele_lgbm"]["num_leaves"] = 31
        with pytest.raises(ValueError, match="s'ecarte"):
            rf.verifier_configuration(derive)

    def test_config_yaml_n_est_jamais_reecrit(self):
        """Le module lit la configuration ; il ne l'ecrit sous aucune forme."""
        assert "yaml.dump" not in CODE
        assert "write_text(yaml" not in CODE


class TestConfigurationDeclarative:
    """La section `modele_final` de config.yaml dit ce que run_final.py applique.

    D-065 : la configuration finale est declarative. Une valeur ecrite dans le
    YAML que le code n'appliquerait pas serait pire qu'une absence de
    configuration — elle donnerait au lecteur une certitude fausse.
    """

    def test_la_section_existe(self, config):
        assert "modele_final" in config

    @pytest.mark.parametrize(
        ("cle", "attendu"),
        [
            ("maille", "15min"),
            ("num_iterations", 1100),
            ("early_stopping", False),
            ("objective", "poisson"),
            ("metric", "l1"),
            ("n_produits_attendus", 13),
            ("n_features_attendues", 47),
        ],
    )
    def test_valeur_declaree(self, config, cle, attendu):
        from src.config_loader import parametres_modele_final

        assert parametres_modele_final(config)[cle] == attendu

    def test_le_yaml_et_le_module_concordent(self, config):
        """Le controle qu'exerce le pipeline avant tout entrainement."""
        declare = rf.verifier_coherence_declarative(config)
        assert declare["num_iterations"] == rf.NUM_ITERATIONS
        assert declare["objective"] == rf.OBJECTIVE
        assert declare["metric"] == rf.METRIC
        assert declare["maille"] == rf.MAILLE

    def test_une_divergence_yaml_module_leve(self, config):
        """Si le YAML disait 900 et le module 1100, le pipeline doit s'arreter."""
        import copy

        derive = copy.deepcopy(config)
        derive["modele_final"]["num_iterations"] = 900
        with pytest.raises(ValueError, match="DIVERGENCE"):
            rf.verifier_coherence_declarative(derive)
        with pytest.raises(ValueError, match="DIVERGENCE"):
            rf.verifier_configuration(derive)

    def test_la_configuration_declaree_pilote_l_entrainement(self, config, travail):
        """La valeur du YAML est bien celle qui atteint LightGBM, pas un defaut.

        La contre-epreuve du test precedent : on aligne YAML *et* module sur une
        valeur basse, et on constate que le booster la respecte. Sans ce test,
        une lecture ignoree passerait inapercue — le modele ferait 1100 arbres
        quoi qu'on declare.
        """
        import copy

        reduit = copy.deepcopy(config)
        reduit["modele_final"]["num_iterations"] = 20
        monkey = pytest.MonkeyPatch()
        monkey.setattr(rf, "NUM_ITERATIONS", 20)
        try:
            resultat = rf.entrainer_final(reduit, travail)
            assert resultat.modele.num_trees() == 20
            assert resultat.metadonnees["num_iterations"] == 20
        finally:
            monkey.undo()

    def test_num_boost_round_des_experiences_est_intact(self, config):
        """La configuration avec validation n'a PAS ete ecrasee.

        `modele_lgbm.num_boost_round` est le plafond des entrainements avec
        arret anticipe (6b, 6c, 7, 8, 10). Le remplacer par 1100 casserait ces
        etapes ; la section `modele_final` existe precisement pour l'eviter.
        """
        assert config["modele_lgbm"]["num_boost_round"] == 3000
        assert config["modele_lgbm"]["early_stopping_rounds"] == 100

    def test_config_finale_n_altere_pas_la_configuration_source(self, config):
        """`config_finale` travaille sur une copie : la source reste intacte."""
        avant = config["modele_lgbm"]["num_boost_round"]
        finale = rf.config_finale(config)
        assert finale["modele_lgbm"]["num_boost_round"] == 1100
        assert config["modele_lgbm"]["num_boost_round"] == avant == 3000

    def test_les_hyperparametres_ne_sont_pas_dupliques(self, config):
        """`modele_final` ne redeclare aucun hyperparametre d'apprentissage.

        Deux copies de `learning_rate` divergeraient tot ou tard, et rien
        n'indiquerait laquelle a servi. Ils restent lus dans `modele_lgbm`.
        """
        dupliques = [
            cle for cle in (
                "learning_rate", "num_leaves", "min_data_in_leaf",
                "feature_fraction", "bagging_fraction", "bagging_freq",
                "lambda_l2", "seed",
            )
            if cle in config["modele_final"]
        ]
        assert not dupliques, (
            f"Ces hyperparametres sont dupliques dans `modele_final` : "
            f"{dupliques}. Ils doivent rester lus dans `modele_lgbm` (D-065)."
        )

    def test_le_chargement_refuse_un_early_stopping_actif(self, config, tmp_path):
        """`config_loader` valide la section : `early_stopping: true` est refuse."""
        import copy

        from src.config_loader import _valider_modele_final

        derive = copy.deepcopy(config)
        derive["modele_final"]["early_stopping"] = True
        with pytest.raises(ValueError, match="early_stopping"):
            _valider_modele_final(derive, "config/config.yaml")

    def test_le_chargement_refuse_des_iterations_invalides(self, config):
        import copy

        from src.config_loader import _valider_modele_final

        for valeur in (0, -5, 1.5, "1100"):
            derive = copy.deepcopy(config)
            derive["modele_final"]["num_iterations"] = valeur
            with pytest.raises(ValueError, match="num_iterations"):
                _valider_modele_final(derive, "config/config.yaml")

    def test_le_chargement_refuse_un_perimetre_incoherent(self, config):
        """Si la maille finale cessait d'etre `produits_servis`, on s'arrete.

        C'est ce qui garantit que les 13 produits continuent de se deduire de
        `maille_prevision` sans qu'aucune liste ne soit dupliquee.
        """
        import copy

        from src.config_loader import _valider_modele_final

        derive = copy.deepcopy(config)
        derive["modele_lgbm"]["perimetre_entrainement"]["15min"] = "tous_produits"
        with pytest.raises(ValueError, match="produits_servis"):
            _valider_modele_final(derive, "config/config.yaml")


# --- E. Arret anticipe ----------------------------------------------------------


class TestAucunArretAnticipe:
    """L'entrainement final n'a pas de validation : un arret y serait sans objet."""

    def test_aucun_parametre_d_arret_transmis(self, config):
        parametres = rf.parametres_finaux(config)
        for cle in ("early_stopping_round", "early_stopping_rounds", "n_iter_no_change"):
            assert cle not in parametres

    def test_le_code_ne_pose_aucun_callback_d_arret(self):
        assert "early_stopping(" not in CODE, (
            "run_final.py pose un callback d'arret anticipe. L'entrainement "
            "final n'a aucune validation sur quoi s'arreter."
        )
        assert "valid_sets" not in CODE, (
            "run_final.py declare un valid_sets. Le modele final s'entraine sur "
            "TOUT le developpement, sans fenetre de validation terminale."
        )

    def test_exactement_1100_arbres(self, config, travail):
        """Le booster n'est ni tronque ni ecourte."""
        resultat = rf.entrainer_final(config, travail)
        assert resultat.modele.num_trees() == rf.NUM_ITERATIONS == 1100
        assert resultat.metadonnees["early_stopping"] is False
        assert resultat.metadonnees["validation_terminale"] is False

    def test_un_arret_residuel_leve(self, config):
        """Un `early_stopping_rounds` qui survivrait aux parametres LightGBM."""
        import copy

        pollue = copy.deepcopy(config)
        # Simule une cle d'arret que `_CLES_HORS_LGBM` ne filtrerait pas.
        pollue["modele_lgbm"]["early_stopping_round"] = 100
        with pytest.raises(ValueError, match="arret anticipe"):
            rf.verifier_configuration(pollue)


# --- F. Reproductibilite --------------------------------------------------------


class TestReproductibilite:
    """Meme fixture, meme graine, memes resultats."""

    def test_la_fixture_est_deterministe(self, config):
        a = rf.fixture_synthetique(config, n_jours=8)
        b = rf.fixture_synthetique(config, n_jours=8)
        pd.testing.assert_frame_equal(a, b)

    def test_deux_entrainements_donnent_les_memes_previsions(self, config, travail):
        """Le critere qui compte : les previsions, pas seulement la structure."""
        premier = rf.entrainer_final(config, travail)
        second = rf.entrainer_final(config, travail)

        p1 = rf.predire(premier.modele, travail, premier.features)
        p2 = rf.predire(second.modele, travail, second.features)
        np.testing.assert_array_equal(p1, p2)

    def test_le_modele_serialise_est_identique(self, config, travail):
        premier = rf.entrainer_final(config, travail)
        second = rf.entrainer_final(config, travail)
        assert premier.modele.model_to_string() == second.modele.model_to_string()

    def test_les_metadonnees_portent_les_graines(self, config, travail):
        resultat = rf.entrainer_final(config, travail)
        repro = resultat.metadonnees["reproductibilite"]
        assert repro["seed"] == 42
        assert repro["random_state"] == 42


# --- G. Compatibilite et metadonnees --------------------------------------------


class TestCompatibilite:
    """Le modele entraine predit sur exactement les 47 variables attendues."""

    def test_prediction_sur_les_47_variables(self, config, travail):
        resultat = rf.entrainer_final(config, travail)
        previsions = rf.predire(resultat.modele, travail, resultat.features)

        assert len(previsions) == len(travail)
        assert np.isfinite(previsions).all()
        # Objectif Poisson : la prevision est un taux, donc positive.
        assert (previsions >= 0).all()

    def test_le_modele_declare_47_variables(self, config, travail):
        resultat = rf.entrainer_final(config, travail)
        assert resultat.modele.num_feature() == 47
        assert list(resultat.modele.feature_name()) == list(rf.FEATURES_ATTENDUES)

    def test_une_variable_manquante_au_service_leve(self, config, travail):
        resultat = rf.entrainer_final(config, travail)
        ampute = travail.drop(columns=["lag_1"])
        with pytest.raises(ValueError, match="absentes"):
            rf.predire(resultat.modele, ampute, resultat.features)

    def test_un_jeu_reordonne_predit_pareil(self, config, travail):
        """Les variables sont prises par NOM, pas dans l'ordre du DataFrame recu."""
        resultat = rf.entrainer_final(config, travail)
        attendu = rf.predire(resultat.modele, travail, resultat.features)

        melange = travail[list(reversed(travail.columns))]
        obtenu = rf.predire(resultat.modele, melange, resultat.features)
        np.testing.assert_array_equal(attendu, obtenu)


class TestMetadonnees:
    """Le modele doit etre rattachable sans ambiguite a sa configuration."""

    @pytest.fixture(scope="module")
    def metadonnees(self, config, travail) -> dict:
        return rf.entrainer_final(config, travail).metadonnees

    @pytest.mark.parametrize(
        "champ",
        ["date_entrainement", "periode_entrainement", "maille", "produits",
         "features", "objective", "num_iterations", "hyperparametres",
         "reproductibilite", "test_scelle", "perimetre_entrainement"],
    )
    def test_champ_present(self, metadonnees, champ):
        assert champ in metadonnees

    def test_contenu_essentiel(self, metadonnees):
        assert metadonnees["maille"] == "15min"
        assert metadonnees["objective"] == "poisson"
        assert metadonnees["metric"] == "l1"
        assert metadonnees["num_iterations"] == 1100
        assert metadonnees["arbres_construits"] == 1100
        assert metadonnees["n_features"] == 47
        assert metadonnees["n_produits"] == 13
        assert list(metadonnees["features"]) == list(rf.FEATURES_ATTENDUES)
        assert metadonnees["perimetre_entrainement"] == "produits_servis"

    def test_la_periode_reste_hors_test(self, config, metadonnees):
        fin = pd.Timestamp(metadonnees["periode_entrainement"]["fin"])
        assert fin < pd.Timestamp(config["decoupage"]["date_debut_test"])
        assert metadonnees["test_scelle"]["test_ouvert"] is False

    def test_les_metadonnees_sont_serialisables(self, metadonnees):
        """Un JSON illisible ne relie plus rien : le format doit tenir."""
        import json

        recharge = json.loads(json.dumps(metadonnees, ensure_ascii=False))
        assert recharge["num_iterations"] == 1100

    def test_sauvegarde_et_rechargement(self, config, travail, tmp_path):
        import lightgbm as lgb

        resultat = rf.entrainer_final(config, travail)
        chemin_modele, chemin_meta = rf.sauvegarder(
            resultat, tmp_path / "modele.txt", tmp_path / "meta.json",
        )
        assert chemin_modele.exists() and chemin_meta.exists()

        recharge = lgb.Booster(model_file=str(chemin_modele))
        assert recharge.num_trees() == 1100
        np.testing.assert_allclose(
            recharge.predict(lgbm._matrice(travail, resultat.features)),
            rf.predire(resultat.modele, travail, resultat.features),
            rtol=1e-10,
        )


# --- Validation d'ensemble ------------------------------------------------------


class TestValidationPipeline:
    """Le pipeline tourne de bout en bout sur la fixture, sans donnees reelles."""

    def test_valider_pipeline(self, config):
        rapport = rf.valider_pipeline(config, n_jours=10)
        assert rapport["produits"] == 13
        assert rapport["features"] == 47
        assert rapport["arbres"] == 1100
        assert rapport["objective"] == "poisson"
        assert rapport["early_stopping"] is False

    def test_main_sans_confirmation_n_entraine_pas_reellement(self, config):
        """Sans le drapeau, `main` ne fait que la validation sur fixture."""
        rapport = rf.main(je_confirme_entrainement_final=False, n_jours_fixture=8)
        assert "metadonnees" not in rapport
        assert rapport["arbres"] == 1100

    def test_l_entrainement_reel_exige_un_drapeau_explicite(self):
        """La verbosite du drapeau est deliberee : penible a taper par megarde."""
        assert "je_confirme_entrainement_final" in CODE
