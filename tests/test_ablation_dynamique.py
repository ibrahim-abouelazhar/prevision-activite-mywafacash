"""Garde-fous de l'ablation des variables de dynamique recente.

Ces tests encodent le PROTOCOLE de l'experience, pas son resultat. Ils doivent
echouer si quelqu'un — y compris une execution future — modifie la
configuration, retire une variable, laisse filer un hyperparametre ou ouvre le
test scelle. Ils ne se realignent pas sur le code : c'est le code qui suit le
protocole.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config_loader import load_config
from src.models import lightgbm_model as lgbm
from src.models import run_ablation_dynamique as abl


@pytest.fixture(scope="module")
def config():
    return load_config("config/config.yaml")


@pytest.fixture(scope="module")
def travail_factice():
    """Jeu minimal portant les colonnes sources, sans toucher aux donnees reelles.

    Les tests de definition, de troncature et d'isolation n'ont pas besoin du
    jeu complet : ils portent sur la MECANIQUE de construction. Un jeu factice
    les rend rapides et deterministes.
    """
    generateur = np.random.default_rng(42)
    n_jours, n_creneaux = 40, 8
    dates = pd.date_range("2025-01-01", periods=n_jours, freq="D")
    lignes = []
    for produit in ("A", "B"):
        slot = 0
        for date in dates:
            for creneau in range(n_creneaux):
                lignes.append({
                    "produit": produit,
                    "date": date,
                    "slot": slot,
                    "creneau": creneau,
                    "nb_transactions": float(generateur.poisson(5)),
                })
                slot += 1
    df = pd.DataFrame(lignes)
    # Retards en passe stricte, par produit, alignes sur l'horodatage — comme le
    # pipeline reel, dont la grille peut etre trouee.
    cible = df.set_index(["produit", "slot"])["nb_transactions"].astype("float64")

    def decale(pas: int) -> pd.Series:
        cles = pd.MultiIndex.from_arrays([df["produit"], df["slot"] - pas])
        return pd.Series(cible.reindex(cles).to_numpy(), index=df.index)

    df["lag_1"] = decale(1)
    df["lag_2"] = decale(2)
    df["moy_4"] = pd.concat([decale(k) for k in (1, 2, 3, 4)], axis=1).mean(axis=1)
    return df


class TestDefinitionDesVariables:
    """Les variables valent exactement leur definition annoncee."""

    def test_delta_lag_vaut_lag1_moins_lag2(self, travail_factice):
        enrichi = abl.ajouter_variables_dynamiques(travail_factice, ("delta_lag",))
        attendu = enrichi["lag_1"].astype("float64") - enrichi["lag_2"].astype("float64")
        assert np.array_equal(
            enrichi["delta_lag"].to_numpy(), attendu.to_numpy(), equal_nan=True,
        )

    def test_delta_mean_vaut_lag1_moins_moy4(self, travail_factice):
        enrichi = abl.ajouter_variables_dynamiques(travail_factice, ("delta_mean",))
        attendu = enrichi["lag_1"].astype("float64") - enrichi["moy_4"].astype("float64")
        assert np.array_equal(
            enrichi["delta_mean"].to_numpy(), attendu.to_numpy(), equal_nan=True,
        )

    def test_verifier_definition_passe(self, travail_factice):
        table = abl.verifier_definition(travail_factice)
        assert bool(table["conforme"].all())
        assert set(table["variable"]) == {"delta_lag", "delta_mean"}


class TestNonFuite:
    """Les variables ne doivent porter que du passe."""

    def test_troncature_ne_change_pas_le_passe(self, travail_factice):
        """Le test exige du protocole (paragraphe 5).

        Si une construction regardait le futur, tronquer l'historique
        changerait les valeurs passees.
        """
        table = abl.verifier_non_fuite(travail_factice)
        assert bool(table["identique_apres_troncature"].all())

    def test_aucune_ligne_ne_depend_de_son_propre_present(self, travail_factice):
        """delta a t ne doit jamais utiliser nb_transactions a t.

        Controle direct : on modifie la cible d'une ligne et on verifie que les
        variables de dynamique de CETTE ligne ne bougent pas.
        """
        avant = abl.ajouter_variables_dynamiques(
            travail_factice, ("delta_lag", "delta_mean")
        )
        modifie = travail_factice.copy()
        cible = len(modifie) // 2
        modifie.loc[modifie.index[cible], "nb_transactions"] += 1000.0
        # Les colonnes sources ne sont PAS recalculees : on verifie seulement que
        # la construction du delta ne relit pas la cible.
        apres = abl.ajouter_variables_dynamiques(
            modifie, ("delta_lag", "delta_mean")
        )
        for colonne in ("delta_lag", "delta_mean"):
            assert np.array_equal(
                avant[colonne].to_numpy(), apres[colonne].to_numpy(), equal_nan=True,
            ), f"{colonne} depend de la cible a t"

    def test_fuite_par_decalage_negatif_detectee(self, travail_factice):
        """Controle du controle : une vraie fuite doit faire echouer le garde-fou.

        Un garde-fou qu'on n'a jamais vu echouer ne prouve rien. On injecte ici
        la fuite la plus classique — un ``shift`` du mauvais signe, qui fait
        regarder la valeur SUIVANTE — et on verifie qu'elle est attrapee.
        """
        piege = travail_factice.copy()
        piege["lag_1"] = piege.groupby("produit", observed=True)[
            "nb_transactions"
        ].shift(-1)
        with pytest.raises(AssertionError, match="FUITE DETECTEE"):
            abl.verifier_non_fuite(piege)

    def test_fuite_par_recopie_de_la_cible_detectee(self, travail_factice):
        """La fuite la plus grossiere : la variable EST la cible."""
        piege = travail_factice.copy()
        piege["lag_1"] = piege["nb_transactions"]
        with pytest.raises(AssertionError, match="FUITE DETECTEE"):
            abl.verifier_non_fuite(piege)

    def test_moyenne_globale_detectee_par_troncature(self, travail_factice):
        """Une statistique calculee sur TOUT l'historique depend du futur.

        Elle ne se voit pas dans la correlation — une constante n'est correlee a
        rien — mais la troncature la revele : la moyenne d'un historique tronque
        n'est pas celle de l'historique complet.
        """
        piege = travail_factice.copy()
        piege["moy_4"] = piege["nb_transactions"].mean()
        with pytest.raises(AssertionError, match="FUITE DETECTEE"):
            abl.verifier_non_fuite(piege)


class TestIsolationDuProtocole:
    """La seule difference entre les variantes doit etre les variables ajoutees."""

    def test_quatre_variantes_declarees(self):
        assert list(abl.VARIANTES) == ["B0", "B1", "B2", "B3"]
        assert abl.VARIANTES["B0"] == ()
        assert abl.VARIANTES["B1"] == ("delta_lag",)
        assert abl.VARIANTES["B2"] == ("delta_mean",)
        assert abl.VARIANTES["B3"] == ("delta_lag", "delta_mean")

    def test_aucune_variable_existante_retiree(self, travail_factice):
        base = set(travail_factice.columns)
        for nom, ajouts in abl.VARIANTES.items():
            enrichi = abl.ajouter_variables_dynamiques(travail_factice, ajouts)
            assert base <= set(enrichi.columns), f"{nom} a retire une colonne"
            assert set(enrichi.columns) - base == set(ajouts)

    def test_construction_ne_modifie_pas_le_jeu_source(self, travail_factice):
        """Les ajouts se font sur une COPIE."""
        avant = travail_factice.copy()
        abl.ajouter_variables_dynamiques(travail_factice, ("delta_lag", "delta_mean"))
        pd.testing.assert_frame_equal(travail_factice, avant)

    def test_hyperparametres_identiques_entre_variantes(self, config):
        """Aucun hyperparametre ne doit differer d'une variante a l'autre."""
        reference = lgbm.parametres_lgbm(config, abl.MAILLE)
        for _ in abl.VARIANTES:
            assert lgbm.parametres_lgbm(config, abl.MAILLE) == reference

    def test_objectif_poisson_inchange(self, config):
        assert config["modele_lgbm"]["objective"] == "poisson"

    def test_metrique_arret_inchangee(self, config):
        """``modele_lgbm`` ne declare AUCUNE metrique — et c'est significatif.

        L'arret anticipe utilise donc la metrique par defaut de l'objectif
        (deviance de Poisson). L'etape 10 forcait au contraire ``metric="l1"``
        via ``run_backtest_amelioration_15min.config_variante`` : c'est, avec le
        perimetre d'entrainement, la SECONDE difference de protocole entre les
        campagnes 10 et 12.

        Ce test verrouille l'etat actuel : si une cle ``metric`` apparaissait
        dans ``modele_lgbm``, B0 cesserait de reproduire la reference de
        l'etape 12 et la comparaison serait faussee.
        """
        assert "metric" not in config["modele_lgbm"]

    def test_perimetre_produits_servis(self, config):
        """Le perimetre est celui de l'etape 12, seul coherent avec la baseline."""
        assert config["modele_lgbm"]["perimetre_entrainement"]["15min"] == "produits_servis"


class TestTestScelle:
    """Le test final ne doit jamais etre atteint."""

    def test_date_debut_test_inchangee(self, config):
        assert str(config["decoupage"]["date_debut_test"]) == "2026-05-18"

    def test_export_refuse_une_ligne_dans_le_test(self, config):
        """Le garde-fou d'export doit lever, pas avertir."""
        contamine = pd.DataFrame({"date": pd.to_datetime(["2026-05-17", "2026-05-18"])})
        with pytest.raises(ValueError, match="test"):
            abl._verifier_export_hors_test(config, contamine)

    def test_export_accepte_le_developpement(self, config):
        propre = pd.DataFrame({"date": pd.to_datetime(["2026-05-16", "2026-05-17"])})
        maximum = abl._verifier_export_hors_test(config, propre)
        assert maximum == pd.Timestamp("2026-05-17")

    def test_module_n_appelle_jamais_charger_test(self):
        """Le CODE ne doit pas appeler ``charger_test``.

        La docstring du module, elle, le mentionne — pour dire precisement
        qu'il n'est jamais appele. On analyse donc l'arbre syntaxique plutot que
        le texte brut : seuls les appels reels comptent.
        """
        import ast
        import pathlib

        arbre = ast.parse(
            pathlib.Path("src/models/run_ablation_dynamique.py").read_text(
                encoding="utf-8"
            )
        )
        appels = {
            noeud.func.attr if isinstance(noeud.func, ast.Attribute) else
            getattr(noeud.func, "id", None)
            for noeud in ast.walk(arbre) if isinstance(noeud, ast.Call)
        }
        assert "charger_test" not in appels

        importes = {
            alias.name
            for noeud in ast.walk(arbre) if isinstance(noeud, ast.ImportFrom)
            for alias in noeud.names
        }
        assert "charger_test" not in importes


class TestParametresDuProtocole:
    """Les constantes de l'experience sont celles du projet."""

    def test_zone_morte_deux_pourcent(self):
        assert abl.ZONE_MORTE_PCT == 2.0

    def test_reference_est_b0(self):
        assert abl.REFERENCE == "B0"

    def test_definition_du_pic_partagee(self):
        """La definition du pic doit etre unique, donc identique aux 4 variantes."""
        assert abl.FACTEUR_PIC == 3.0
        assert abl.PLANCHER_PIC == 5.0

    def test_metriques_exigees_par_le_protocole(self):
        for metrique in ("mae", "mase", "rmsse", "rmse", "biais"):
            assert metrique in abl.METRIQUES


class TestSourcesAbsentes:
    """Une source manquante doit lever, pas produire des NaN silencieux."""

    def test_erreur_explicite_si_source_absente(self):
        incomplet = pd.DataFrame({"lag_1": [1.0, 2.0], "date": pd.to_datetime(["2025-01-01"] * 2)})
        with pytest.raises(KeyError, match="lag_2|sources"):
            abl.ajouter_variables_dynamiques(incomplet, ("delta_lag",))

    def test_b0_ne_demande_aucune_source(self):
        """B0 n'ajoute rien : il doit fonctionner meme sans les colonnes sources."""
        vide = pd.DataFrame({"x": [1.0]})
        assert abl.ajouter_variables_dynamiques(vide, ()) is vide
