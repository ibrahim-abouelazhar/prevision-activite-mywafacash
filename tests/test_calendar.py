"""Tests du référentiel calendaire marocain (plan de travail 1.5, CDC §10).

Portent sur les FICHIERS de `data/calendar/` et sur leur chargement par
`src.calendar.calendrier_maroc` : schéma harmonisé, couverture des deux années,
absence de doublons, cohérence des intervalles, énumération de `type`.

Le CDC §10 classe le référentiel en risque : « une année manquante fausserait
silencieusement les variables calendaires ». Silencieusement, donc sans qu'aucun
calcul ne lève — d'où ces tests, qui sont le seul filet.

Les indicateurs dérivés (est_ferie, distances aux Aïds) relèvent de l'étape 5.4
et sont testés dans `tests/test_calendar_features.py`.
"""

import pandas as pd
import pytest

from src.calendar.calendrier_maroc import (
    COLONNES_REFERENTIEL,
    TYPES_AUTORISES,
    annees_couvertes,
    charger_feries,
    charger_referentiel_calendaire,
    periode_couverte,
)
from src.config_loader import load_config

# Le référentiel couvre les ANNÉES CIVILES 2025 et 2026 completes, et non
# seulement la période des données (qui s'arrête au 2026-07-27) : voir
# data/calendar/README.md §6. Les dates postérieures sont inertes sur le panel
# actuel mais évitent de reprendre le référentiel dès que l'historique s'allonge.
ANNEES_ATTENDUES = {2025, 2026}
BORNE_MIN = pd.Timestamp("2025-01-01")
BORNE_MAX = pd.Timestamp("2026-12-31")

# Les neuf fériés civils marocains à date fixe, exigés pour chaque année.
FERIES_CIVILS_ATTENDUS = {
    (1, 1): "Nouvel An",
    (1, 11): "Manifeste de l'Independance",
    (5, 1): "Fete du Travail",
    (7, 30): "Fete du Trone",
    (8, 14): "Allegeance Oued Eddahab",
    (8, 20): "Revolution du Roi et du Peuple",
    (8, 21): "Fete de la Jeunesse",
    (11, 6): "Marche Verte",
    (11, 18): "Fete de l'Independance",
}

# Fêtes mobiles exigées pour chaque année couverte.
FETES_RELIGIEUSES_ATTENDUES = [
    "Ramadan",
    "Aid al-Fitr",
    "Aid al-Adha",
    "Aouel Moharram",
    "Aid al-Mawlid",
]


@pytest.fixture(scope="module")
def config() -> dict:
    return load_config()


@pytest.fixture(scope="module")
def civils(config) -> pd.DataFrame:
    return charger_feries(config["chemins"]["feries_civils"], origine="civil")


@pytest.fixture(scope="module")
def religieux(config) -> pd.DataFrame:
    return charger_feries(config["chemins"]["feries_religieux"], origine="religieux")


@pytest.fixture(scope="module")
def referentiel(config) -> pd.DataFrame:
    return charger_referentiel_calendaire(config)


class TestSchema:
    """Les deux fichiers partagent EXACTEMENT le même schéma. C'est ce qui
    permet à l'étape 5.4 de les traiter d'une seule façon."""

    @pytest.mark.parametrize("nom_fixture", ["civils", "religieux"])
    def test_colonnes_du_schema_harmonise(self, nom_fixture, request):
        table = request.getfixturevalue(nom_fixture)
        assert list(table.columns) == [*COLONNES_REFERENTIEL, "origine"]

    @pytest.mark.parametrize("nom_fixture", ["civils", "religieux"])
    def test_dates_typees_en_datetime(self, nom_fixture, request):
        table = request.getfixturevalue(nom_fixture)
        assert pd.api.types.is_datetime64_any_dtype(table["date_debut"])
        assert pd.api.types.is_datetime64_any_dtype(table["date_fin"])

    @pytest.mark.parametrize("nom_fixture", ["civils", "religieux"])
    def test_aucune_valeur_manquante(self, nom_fixture, request):
        table = request.getfixturevalue(nom_fixture)
        assert not table[COLONNES_REFERENTIEL].isna().any().any()

    @pytest.mark.parametrize("nom_fixture", ["civils", "religieux"])
    def test_source_renseignee_sur_chaque_ligne(self, nom_fixture, request):
        """Le plan 1.5 impose une source validée : chaque ligne doit dire d'où
        elle vient, pour que l'encadrant puisse la contrôler date par date."""
        table = request.getfixturevalue(nom_fixture)
        assert (table["source"].str.strip().str.len() > 0).all()

    def test_les_deux_fichiers_ont_le_meme_schema(self, civils, religieux):
        assert list(civils.columns) == list(religieux.columns)


class TestTypes:
    @pytest.mark.parametrize("nom_fixture", ["civils", "religieux"])
    def test_valeurs_dans_l_enumeration_autorisee(self, nom_fixture, request):
        table = request.getfixturevalue(nom_fixture)
        assert set(table["type"]) <= TYPES_AUTORISES

    def test_type_inconnu_leve_valueerror(self, tmp_path):
        fichier = tmp_path / "faux.csv"
        fichier.write_text(
            "nom;date_debut;date_fin;type;source\n"
            "Test;2025-01-01;2025-01-01;jour_ferie;source bidon\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="non autorisees"):
            charger_feries(fichier)

    def test_ramadan_est_une_periode_pas_un_ferie(self, religieux):
        """Le Ramadan modifie les habitudes de consommation mais n'est pas chômé :
        le distinguer d'un jour férié est un choix de modélisation, pas un détail."""
        ramadan = religieux[religieux["nom"] == "Ramadan"]
        assert len(ramadan) == 2  # une ligne par année
        assert (ramadan["type"] == "periode").all()

    def test_les_aids_sont_des_feries_chomes(self, religieux):
        aids = religieux[religieux["nom"].str.startswith("Aid")]
        assert (aids["type"] == "ferie_chome").all()


class TestIntervalles:
    @pytest.mark.parametrize("nom_fixture", ["civils", "religieux"])
    def test_date_debut_inferieure_ou_egale_a_date_fin(self, nom_fixture, request):
        table = request.getfixturevalue(nom_fixture)
        assert (table["date_debut"] <= table["date_fin"]).all()

    def test_intervalle_inverse_leve_valueerror(self, tmp_path):
        fichier = tmp_path / "faux.csv"
        fichier.write_text(
            "nom;date_debut;date_fin;type;source\n"
            "Test;2025-03-10;2025-03-01;ferie_chome;source bidon\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="date_fin < date_debut"):
            charger_feries(fichier)

    def test_evenement_d_un_jour_a_des_bornes_egales(self, civils):
        """Tous les fériés civils marocains sont des journées uniques."""
        assert (civils["date_debut"] == civils["date_fin"]).all()

    def test_format_de_date_non_iso_leve_valueerror(self, tmp_path):
        fichier = tmp_path / "faux.csv"
        fichier.write_text(
            "nom;date_debut;date_fin;type;source\n"
            "Test;01/01/2025;01/01/2025;ferie_chome;source bidon\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="format ISO"):
            charger_feries(fichier)


class TestDoublons:
    @pytest.mark.parametrize("nom_fixture", ["civils", "religieux"])
    def test_aucun_doublon_nom_date(self, nom_fixture, request):
        table = request.getfixturevalue(nom_fixture)
        assert not table.duplicated(subset=["nom", "date_debut"]).any()

    def test_aucun_ferie_civil_a_la_meme_date(self, civils):
        assert not civils.duplicated(subset=["date_debut"]).any()

    def test_aucun_chevauchement_entre_evenements_religieux(self, religieux):
        """Deux fêtes ne peuvent pas se superposer : un chevauchement signalerait
        une date fausse (le cas classique étant l'Aïd confondu avec Moharram)."""
        chevauchements = []
        lignes = religieux.reset_index(drop=True)
        for i in range(len(lignes)):
            for j in range(i + 1, len(lignes)):
                a, b = lignes.loc[i], lignes.loc[j]
                if a["date_debut"] <= b["date_fin"] and b["date_debut"] <= a["date_fin"]:
                    chevauchements.append((a["nom"], b["nom"]))
        assert chevauchements == []


class TestCouvertureAnnuelle:
    """Le risque du CDC §10 : une année manquante ne lève aucune erreur, elle
    met simplement toutes les variables calendaires à False sur cette moitié
    des données. C'est exactement ce qui s'était produit avec un référentiel
    limité à 2026 alors que les données démarrent au 2025-01-01."""

    def test_les_deux_annees_sont_couvertes(self, referentiel):
        assert annees_couvertes(referentiel) == ANNEES_ATTENDUES

    @pytest.mark.parametrize("nom_fixture", ["civils", "religieux"])
    def test_chaque_fichier_couvre_les_deux_annees(self, nom_fixture, request):
        table = request.getfixturevalue(nom_fixture)
        assert annees_couvertes(table) == ANNEES_ATTENDUES

    @pytest.mark.parametrize("annee", sorted(ANNEES_ATTENDUES))
    @pytest.mark.parametrize(("mois_jour", "nom"), sorted(FERIES_CIVILS_ATTENDUS.items()))
    def test_les_neuf_feries_civils_sont_presents_chaque_annee(
        self, civils, annee, mois_jour, nom
    ):
        mois, jour = mois_jour
        attendue = pd.Timestamp(year=annee, month=mois, day=jour)
        assert (civils["date_debut"] == attendue).any(), f"{nom} {annee} absent"

    @pytest.mark.parametrize("annee", sorted(ANNEES_ATTENDUES))
    @pytest.mark.parametrize("fete", FETES_RELIGIEUSES_ATTENDUES)
    def test_les_cinq_fetes_mobiles_sont_presentes_chaque_annee(
        self, religieux, annee, fete
    ):
        de_l_annee = religieux[religieux["date_debut"].dt.year == annee]
        assert fete in set(de_l_annee["nom"]), f"{fete} {annee} absent"

    def test_periode_des_donnees_entierement_couverte(self, referentiel, config):
        """Le référentiel doit encadrer la période du panel, sans quoi les
        premiers ou derniers jours n'auraient aucun contexte calendaire."""
        debut_donnees = pd.Timestamp(config["donnees"]["date_debut"])
        fin_donnees = pd.Timestamp(config["donnees"]["date_fin"])
        premiere, derniere = periode_couverte(referentiel)

        assert premiere <= debut_donnees
        assert derniere >= fin_donnees

    @pytest.mark.parametrize("nom_fixture", ["civils", "religieux"])
    def test_aucune_date_hors_des_annees_declarees(self, nom_fixture, request):
        table = request.getfixturevalue(nom_fixture)
        assert (table["date_debut"] >= BORNE_MIN).all()
        assert (table["date_fin"] <= BORNE_MAX).all()


class TestDureesMetier:
    """Au Maroc, l'Aïd al-Fitr et l'Aïd al-Adha sont chômés sur DEUX jours.
    Une durée d'un seul jour amputerait l'effet calendaire de moitié."""

    @pytest.mark.parametrize("annee", sorted(ANNEES_ATTENDUES))
    @pytest.mark.parametrize("aid", ["Aid al-Fitr", "Aid al-Adha"])
    def test_les_aids_durent_deux_jours(self, religieux, annee, aid):
        ligne = religieux[
            (religieux["nom"] == aid) & (religieux["date_debut"].dt.year == annee)
        ]
        assert len(ligne) == 1
        duree = (ligne["date_fin"].iloc[0] - ligne["date_debut"].iloc[0]).days + 1
        assert duree == 2, f"{aid} {annee} dure {duree} jour(s) au lieu de 2"

    @pytest.mark.parametrize("annee", sorted(ANNEES_ATTENDUES))
    def test_ramadan_dure_29_ou_30_jours(self, religieux, annee):
        ligne = religieux[
            (religieux["nom"] == "Ramadan") & (religieux["date_debut"].dt.year == annee)
        ]
        duree = (ligne["date_fin"].iloc[0] - ligne["date_debut"].iloc[0]).days + 1
        assert duree in (29, 30), f"Ramadan {annee} dure {duree} jours"

    @pytest.mark.parametrize("annee", sorted(ANNEES_ATTENDUES))
    def test_aid_al_fitr_suit_immediatement_la_fin_du_ramadan(self, religieux, annee):
        """Contrôle de cohérence interne : l'Aïd al-Fitr marque la rupture du
        jeûne, il tombe donc le lendemain du dernier jour de Ramadan. C'est ce
        lien qui valide indirectement les bornes du Ramadan, non observables
        dans les volumes (le début du jeûne n'est pas un jour chômé)."""
        de_l_annee = religieux[religieux["date_debut"].dt.year == annee]
        fin_ramadan = de_l_annee.loc[de_l_annee["nom"] == "Ramadan", "date_fin"].iloc[0]
        debut_aid = de_l_annee.loc[de_l_annee["nom"] == "Aid al-Fitr", "date_debut"].iloc[0]
        assert debut_aid == fin_ramadan + pd.Timedelta(days=1)


class TestChargementReferentiel:
    def test_concatenation_des_deux_fichiers(self, referentiel, civils, religieux):
        assert len(referentiel) == len(civils) + len(religieux)

    def test_colonne_origine_renseignee(self, referentiel):
        assert set(referentiel["origine"]) == {"civil", "religieux"}

    def test_referentiel_trie_par_date(self, referentiel):
        assert referentiel["date_debut"].is_monotonic_increasing

    def test_fichier_absent_leve_filenotfounderror(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="introuvable"):
            charger_feries(tmp_path / "inexistant.csv")

    def test_colonne_manquante_leve_valueerror(self, tmp_path):
        fichier = tmp_path / "faux.csv"
        fichier.write_text(
            "nom;date_debut;type;source\nTest;2025-01-01;ferie_chome;bidon\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="Colonnes absentes"):
            charger_feries(fichier)

    def test_aucun_acces_aux_donnees_brutes(self, config):
        """Garde-fou : le référentiel calendaire ne doit dépendre en rien du
        fichier source de 801 Mo."""
        from pathlib import Path

        for cle in ("feries_civils", "feries_religieux"):
            chemin = Path(config["chemins"][cle])
            assert "raw" not in chemin.parts
