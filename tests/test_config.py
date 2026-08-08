"""Tests de `config/config.yaml` et de son chargeur (partie A de l'etape 5).

Ces tests portent sur le fichier de configuration REEL du projet, pas sur une
fixture : c'est lui qui pilote tout l'aval, et une cle absente ou mal formee s'y
propagerait sans jamais lever d'erreur — le modele s'entrainerait, produirait des
metriques plausibles, et rien ne signalerait la faute.

Les tests de validation du chargeur utilisent en revanche des configurations
synthetiques, pour verifier que chaque controle leve bien.
"""

import copy
from pathlib import Path

import pandas as pd
import pytest
import yaml

from src.config_loader import (
    MAILLES,
    load_config,
    maille_du_produit,
    periodes_suspectes_du_produit,
)

# Les 46 produits du panel, source de verite pour les noms de libelles.
CHEMIN_DECISION = "data/processed/decision_produits.csv"


@pytest.fixture(scope="module")
def config() -> dict:
    return load_config()


@pytest.fixture(scope="module")
def produits() -> list[str]:
    return pd.read_csv(CHEMIN_DECISION)["produit"].tolist()


class TestChargement:
    def test_le_fichier_se_charge_sans_erreur(self, config):
        assert isinstance(config, dict)

    def test_toutes_les_cles_de_premier_niveau_sont_presentes(self, config):
        attendues = {"donnees", "perimetre", "grille", "anomalies", "chemins", "eda",
                     "maille_prevision", "features", "modelisation", "metriques", "mlflow"}
        assert attendues <= set(config)

    def test_produits_concernes_a_disparu(self, config):
        """La cle globale est remplacee par un champ `produits` PAR ENTREE :
        elle rendait les incidents propres a un produit inexprimables."""
        assert "produits_concernes" not in config["anomalies"]


class TestMaillePrevision:
    def test_les_46_produits_ont_une_maille_resolue(self, config, produits):
        assert len(produits) == 46
        for produit in produits:
            assert maille_du_produit(config, produit) in MAILLES

    def test_un_produit_inconnu_retombe_sur_le_defaut(self, config):
        assert maille_du_produit(config, "LIBELLE INEXISTANT") == config["maille_prevision"]["defaut"]

    def test_les_valeurs_declarees_sont_valides(self, config):
        assert set(config["maille_prevision"]["par_produit"].values()) <= set(MAILLES)

    def test_les_produits_declares_existent_dans_le_panel(self, config, produits):
        declares = set(config["maille_prevision"]["par_produit"])
        inconnus = declares - set(produits)
        assert not inconnus, f"produits declares mais absents du panel : {inconnus}"

    def test_effectifs_conformes_a_la_decision_1(self, config, produits):
        """13 produits a 15min, 5 a l'heure, 28 au jour (synthese_eda.md)."""
        effectifs = {m: 0 for m in MAILLES}
        for produit in produits:
            effectifs[maille_du_produit(config, produit)] += 1
        assert effectifs == {"15min": 13, "heure": 5, "jour": 28}


class TestFeatures:
    @pytest.mark.parametrize("cle", ["lags_slots", "rolling_windows"])
    def test_les_trois_mailles_sont_renseignees(self, config, cle):
        assert set(config["features"][cle]) == set(MAILLES)

    @pytest.mark.parametrize("cle", ["lags_slots", "rolling_windows"])
    def test_aucune_maille_n_est_vide(self, config, cle):
        for maille in MAILLES:
            assert config["features"][cle][maille], f"{cle}.{maille} est vide"

    @pytest.mark.parametrize("cle", ["lags_slots", "rolling_windows"])
    def test_valeurs_entieres_strictement_positives(self, config, cle):
        for maille in MAILLES:
            valeurs = config["features"][cle][maille]
            assert all(isinstance(v, int) and v > 0 for v in valeurs), f"{cle}.{maille}"

    def test_decalages_tries_et_sans_doublon(self, config):
        for maille in MAILLES:
            valeurs = config["features"]["lags_slots"][maille]
            assert valeurs == sorted(set(valeurs))


class TestDecoupage:
    def test_split_est_une_date_valide(self, config):
        assert pd.Timestamp(config["modelisation"]["split_train_test_date"])

    def test_split_compris_entre_les_bornes_des_donnees(self, config):
        debut = pd.Timestamp(config["donnees"]["date_debut"])
        fin = pd.Timestamp(config["donnees"]["date_fin"])
        split = pd.Timestamp(config["modelisation"]["split_train_test_date"])
        assert debut < split < fin

    def test_periode_de_test_non_triviale(self, config):
        """Un test de moins d'un mois ne permettrait d'evaluer aucun effet
        calendaire, qui sont l'un des apports attendus du modele."""
        fin = pd.Timestamp(config["donnees"]["date_fin"])
        split = pd.Timestamp(config["modelisation"]["split_train_test_date"])
        assert (fin - split).days >= 30

    def test_objectif_est_poisson(self, config):
        """Poisson en reference ; Tweedie sera compare a l'etape 8 sur les
        residus, pas sur le ratio variance/moyenne de la serie brute."""
        assert config["modelisation"]["objectif"] == "poisson"


class TestMetriques:
    def test_regle_conditionnelle_et_non_constante_par_maille(self, config):
        """Le MASE est principal partout ; la deviance de Poisson prend le relais
        produit par produit la ou le denominateur degenere."""
        metriques = config["metriques"]
        assert metriques["principale"] == "mase"
        assert metriques["fallback"] == "deviance_poisson"
        assert metriques["condition_fallback"]

    def test_secondaires_non_vides_et_sans_smape(self, config):
        secondaires = config["metriques"]["secondaires"]
        assert secondaires
        assert "smape" not in secondaires  # ecarte : indefini sur 20 a 83 % des points
        assert "biais" in secondaires  # obligatoire (note de cadrage 5.3)

    def test_baseline_de_reference_est_la_barre_metier(self, config):
        assert config["metriques"]["baseline_de_reference"] == "moyenne_mobile_4s"


class TestChemins:
    """Les chemins de sortie sont des DONNEES, pas des constantes du code."""

    def test_un_chemin_par_maille(self, config):
        assert set(config["chemins"]["features"]) == set(MAILLES)

    def test_les_chemins_sont_des_parquet(self, config):
        for maille, chemin in config["chemins"]["features"].items():
            assert chemin.endswith(".parquet"), f"{maille} : {chemin}"

    def test_chemins_distincts(self, config):
        chemins = list(config["chemins"]["features"].values())
        assert len(set(chemins)) == len(chemins)

    def test_export_csv_parametrable(self, config):
        assert isinstance(config["chemins"]["features_csv"], bool)
        assert isinstance(config["chemins"]["features_csv_decimales"], int)

    def test_referentiels_declares(self, config):
        for cle in ("tarification", "classes_evenements"):
            assert Path(config["chemins"][cle]).exists(), cle


class TestPeriodesSuspectes:
    def test_la_liste_est_non_vide(self, config):
        assert config["anomalies"]["periodes_suspectes"]

    def test_chaque_entree_respecte_le_schema(self, config):
        attendus = {"date", "slot_debut", "slot_fin", "produits", "motif"}
        for entree in config["anomalies"]["periodes_suspectes"]:
            assert attendus <= set(entree), f"champs manquants : {attendus - set(entree)}"

    def test_slot_debut_inferieur_ou_egal_a_slot_fin(self, config):
        for entree in config["anomalies"]["periodes_suspectes"]:
            assert entree["slot_debut"] <= entree["slot_fin"], entree

    def test_creneaux_dans_la_grille(self, config):
        maximum = config["grille"]["slots_par_jour"]
        for entree in config["anomalies"]["periodes_suspectes"]:
            assert 1 <= entree["slot_debut"] <= maximum, entree
            assert 1 <= entree["slot_fin"] <= maximum, entree

    def test_dates_dans_la_periode_des_donnees(self, config):
        debut = pd.Timestamp(config["donnees"]["date_debut"])
        fin = pd.Timestamp(config["donnees"]["date_fin"])
        for entree in config["anomalies"]["periodes_suspectes"]:
            assert debut <= pd.Timestamp(entree["date"]) <= fin, entree

    def test_produits_existants_ou_etoile(self, config, produits):
        connus = set(produits)
        for entree in config["anomalies"]["periodes_suspectes"]:
            for produit in entree["produits"]:
                assert produit == "*" or produit in connus, f"produit inconnu : {produit!r}"

    def test_chaque_entree_porte_un_motif(self, config):
        for entree in config["anomalies"]["periodes_suspectes"]:
            assert str(entree["motif"]).strip(), entree

    def test_les_bascules_horaires_sont_declarees(self, config):
        """Les 4 transitions legales, creneaux 9 a 12, sur tous les produits."""
        bascules = {
            entree["date"]
            for entree in config["anomalies"]["periodes_suspectes"]
            if entree["slot_debut"] == 9 and entree["slot_fin"] == 12
            and entree["produits"] == ["*"]
        }
        assert bascules == {"2025-02-23", "2025-04-06", "2026-02-15", "2026-03-22"}

    def test_selection_par_produit(self, config, produits):
        """Un produit non nomme ne recoit que les incidents plateforme."""
        plateforme = [
            e for e in config["anomalies"]["periodes_suspectes"] if "*" in e["produits"]
        ]
        assert periodes_suspectes_du_produit(config, "CTM") == plateforme

    def test_part_masquee_sous_le_seuil_de_vigilance(self, config, produits):
        """Le CDC 4.3 exclut les creneaux masques du calcul d'erreur : un masque
        trop large embellirait mecaniquement les metriques."""
        slots_par_jour = config["grille"]["slots_par_jour"]
        jours = (
            pd.Timestamp(config["donnees"]["date_fin"])
            - pd.Timestamp(config["donnees"]["date_debut"])
        ).days + 1
        total = len(produits) * jours * slots_par_jour

        masquees = 0
        for entree in config["anomalies"]["periodes_suspectes"]:
            largeur = entree["slot_fin"] - entree["slot_debut"] + 1
            nb = len(produits) if "*" in entree["produits"] else len(entree["produits"])
            masquees += largeur * nb

        assert 100 * masquees / total < 1.0


class TestValidationDuChargeur:
    """Chaque controle doit lever un message explicite : une configuration
    silencieusement acceptee se propagerait dans tout l'aval."""

    @staticmethod
    def _ecrire(tmp_path, config):
        chemin = tmp_path / "config.yaml"
        chemin.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
        return str(chemin)

    def test_maille_absente_leve_un_message_explicite(self, config, tmp_path):
        casse = copy.deepcopy(config)
        del casse["features"]["lags_slots"]["heure"]
        with pytest.raises(KeyError, match="Mailles absentes"):
            load_config(self._ecrire(tmp_path, casse))

    def test_maille_vide_leve(self, config, tmp_path):
        casse = copy.deepcopy(config)
        casse["features"]["rolling_windows"]["jour"] = []
        with pytest.raises(ValueError, match="est vide pour les mailles"):
            load_config(self._ecrire(tmp_path, casse))

    def test_lags_slots_en_liste_plate_leve(self, config, tmp_path):
        """L'ancien schema (liste plate) ne doit plus passer en silence."""
        casse = copy.deepcopy(config)
        casse["features"]["lags_slots"] = [1, 2, 3]
        with pytest.raises(ValueError, match="dictionnaire indexe par maille"):
            load_config(self._ecrire(tmp_path, casse))

    def test_maille_prevision_invalide_leve(self, config, tmp_path):
        casse = copy.deepcopy(config)
        casse["maille_prevision"]["par_produit"]["retrait"] = "semaine"
        with pytest.raises(ValueError, match="Mailles invalides"):
            load_config(self._ecrire(tmp_path, casse))

    def test_defaut_invalide_leve(self, config, tmp_path):
        casse = copy.deepcopy(config)
        casse["maille_prevision"]["defaut"] = "mois"
        with pytest.raises(ValueError, match="maille_prevision.defaut"):
            load_config(self._ecrire(tmp_path, casse))

    def test_periode_suspecte_sans_motif_leve(self, config, tmp_path):
        casse = copy.deepcopy(config)
        casse["anomalies"]["periodes_suspectes"][0]["motif"] = "  "
        with pytest.raises(ValueError, match="motif"):
            load_config(self._ecrire(tmp_path, casse))

    def test_slots_inverses_levent(self, config, tmp_path):
        casse = copy.deepcopy(config)
        casse["anomalies"]["periodes_suspectes"][0]["slot_debut"] = 50
        casse["anomalies"]["periodes_suspectes"][0]["slot_fin"] = 10
        with pytest.raises(ValueError, match="slot_debut"):
            load_config(self._ecrire(tmp_path, casse))

    def test_slot_hors_grille_leve(self, config, tmp_path):
        casse = copy.deepcopy(config)
        casse["anomalies"]["periodes_suspectes"][0]["slot_fin"] = 200
        with pytest.raises(ValueError, match="hors de la plage"):
            load_config(self._ecrire(tmp_path, casse))

    def test_produits_vide_leve(self, config, tmp_path):
        casse = copy.deepcopy(config)
        casse["anomalies"]["periodes_suspectes"][0]["produits"] = []
        with pytest.raises(ValueError, match="liste non vide"):
            load_config(self._ecrire(tmp_path, casse))

    def test_ancien_schema_tuple_leve(self, config, tmp_path):
        """Les entrees de l'ancien format ['date', debut, fin] sont refusees."""
        casse = copy.deepcopy(config)
        casse["anomalies"]["periodes_suspectes"] = [["2025-06-22", 1, 96]]
        with pytest.raises(ValueError, match="dictionnaire de champs"):
            load_config(self._ecrire(tmp_path, casse))

    def test_maille_prevision_absente_leve(self, config, tmp_path):
        casse = copy.deepcopy(config)
        del casse["maille_prevision"]
        with pytest.raises(KeyError, match="maille_prevision"):
            load_config(self._ecrire(tmp_path, casse))
