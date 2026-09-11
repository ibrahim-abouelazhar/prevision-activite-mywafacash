"""Tests du référentiel calendaire marocain (plan de travail 1.5, CDC §10).

Portent sur les FICHIERS de `data/calendar/` et sur leur chargement par
`src.calendar.calendrier_maroc` : schéma harmonisé, couverture annuelle de
chaque origine, absence de doublons, cohérence des intervalles, énumération
de `type`.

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

# Le référentiel couvre des ANNÉES CIVILES COMPLÈTES, et non seulement la
# période des données (qui s'arrête au 2026-07-27) : voir
# data/calendar/README.md §6. Les dates postérieures sont inertes sur le panel
# actuel mais évitent de reprendre le référentiel dès que l'historique s'allonge.
#
# LES DEUX ORIGINES NE VONT PLUS AUSSI LOIN L'UNE QUE L'AUTRE, et c'est la
# raison d'être de ces deux constantes séparées. Les fériés civils sont à date
# FIXE : on peut les écrire des années à l'avance, et le fichier civil court
# désormais jusqu'à fin 2028. Les fêtes religieuses sont MOBILES et datées à
# l'observation lunaire : au-delà de 2026 elles attendent une validation
# externe, et le fichier religieux s'arrête donc à fin 2026.
#
# Une constante unique masquerait précisément cet écart — or c'est lui que
# `fin_couverture_prudente` (minimum des bornes hautes par origine) mesure, et
# c'est lui qui borne aujourd'hui la couverture réelle du projet.
ANNEES_CIVILES = {2025, 2026, 2027, 2028}
ANNEES_RELIGIEUSES = {2025, 2026}
ANNEES_ATTENDUES = ANNEES_CIVILES | ANNEES_RELIGIEUSES

BORNE_MIN = pd.Timestamp("2025-01-01")
#: Dernier 31 décembre admissible, PAR ORIGINE. Clés : noms des fixtures.
BORNE_MAX_PAR_ORIGINE = {
    "civils": pd.Timestamp("2028-12-31"),
    "religieux": pd.Timestamp("2026-12-31"),
}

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

    def test_toutes_les_annees_sont_couvertes(self, referentiel):
        assert annees_couvertes(referentiel) == ANNEES_ATTENDUES

    @pytest.mark.parametrize(
        ("nom_fixture", "annees"),
        [("civils", ANNEES_CIVILES), ("religieux", ANNEES_RELIGIEUSES)],
    )
    def test_chaque_fichier_couvre_ses_annees(self, nom_fixture, annees, request):
        table = request.getfixturevalue(nom_fixture)
        assert annees_couvertes(table) == annees

    @pytest.mark.parametrize("annee", sorted(ANNEES_CIVILES))
    @pytest.mark.parametrize(("mois_jour", "nom"), sorted(FERIES_CIVILS_ATTENDUS.items()))
    def test_les_neuf_feries_civils_sont_presents_chaque_annee(
        self, civils, annee, mois_jour, nom
    ):
        mois, jour = mois_jour
        attendue = pd.Timestamp(year=annee, month=mois, day=jour)
        assert (civils["date_debut"] == attendue).any(), f"{nom} {annee} absent"

    @pytest.mark.parametrize("annee", sorted(ANNEES_RELIGIEUSES))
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
        borne_max = BORNE_MAX_PAR_ORIGINE[nom_fixture]
        assert (table["date_debut"] >= BORNE_MIN).all()
        assert (table["date_fin"] <= borne_max).all()


class TestDureesMetier:
    """Au Maroc, l'Aïd al-Fitr et l'Aïd al-Adha sont chômés sur DEUX jours.
    Une durée d'un seul jour amputerait l'effet calendaire de moitié."""

    @pytest.mark.parametrize("annee", sorted(ANNEES_RELIGIEUSES))
    @pytest.mark.parametrize("aid", ["Aid al-Fitr", "Aid al-Adha"])
    def test_les_aids_durent_deux_jours(self, religieux, annee, aid):
        ligne = religieux[
            (religieux["nom"] == aid) & (religieux["date_debut"].dt.year == annee)
        ]
        assert len(ligne) == 1
        duree = (ligne["date_fin"].iloc[0] - ligne["date_debut"].iloc[0]).days + 1
        assert duree == 2, f"{aid} {annee} dure {duree} jour(s) au lieu de 2"

    @pytest.mark.parametrize("annee", sorted(ANNEES_RELIGIEUSES))
    def test_ramadan_dure_29_ou_30_jours(self, religieux, annee):
        ligne = religieux[
            (religieux["nom"] == "Ramadan") & (religieux["date_debut"].dt.year == annee)
        ]
        duree = (ligne["date_fin"].iloc[0] - ligne["date_debut"].iloc[0]).days + 1
        assert duree in (29, 30), f"Ramadan {annee} dure {duree} jours"

    @pytest.mark.parametrize("annee", sorted(ANNEES_RELIGIEUSES))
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


class TestNomEtDoublonsExacts:
    """Validation du `nom` et refus du doublon exact.

    Deux trous relevés à l'audit du calendrier, et qui n'étaient rattrapés par
    aucun autre contrôle : un événement anonyme passait, et une ligne dupliquée
    aussi.

    Un nom manquant n'est pas anodin : c'est PAR LE NOM que
    `calendar_features` reconnaît le Ramadan et les deux Aïds, et que
    `classes_evenements.csv` attribue une classe d'intensité. Un férié anonyme
    aurait quand même compté comme férié et serait tombé dans `effet_nul` par le
    défaut du `.get()` — silencieusement.

    Ces tests vérifient AUSSI ce que la correction ne doit pas faire : le
    calendrier réel reste accepté à l'identique, `source` reste optionnelle, et
    un même nom porté par deux dates différentes reste valide (le cas normal —
    « Nouvel An » figure une fois par année couverte).
    """

    EN_TETE = "nom;date_debut;date_fin;type;source"
    LIGNE_VALIDE = "Nouvel An;2025-01-01;2025-01-01;ferie_chome;source bidon"

    def _fichier(self, tmp_path, *lignes):
        fichier = tmp_path / "faux.csv"
        fichier.write_text(
            "\n".join([self.EN_TETE, self.LIGNE_VALIDE, *lignes]) + "\n",
            encoding="utf-8",
        )
        return fichier

    # --- 1 à 3 : le nom ---------------------------------------------------

    def test_nom_manquant_leve_valueerror(self, tmp_path):
        """Champ absent : pandas le lit `pd.NA` (le fichier est chargé en
        `dtype="string"`, donc il ne devient jamais la chaîne 'nan')."""
        fichier = self._fichier(tmp_path, ";2025-02-01;2025-02-01;ferie_chome;bidon")
        with pytest.raises(ValueError, match="nom manquant"):
            charger_feries(fichier)

    @pytest.mark.parametrize("sentinelle", ["nan", "NaN", "NA", "N/A", "null"])
    def test_nom_sentinelle_pandas_leve_valueerror(self, tmp_path, sentinelle):
        """Ces cinq écritures figurent dans `na_values` par défaut de pandas :
        après lecture, elles sont indiscernables d'un champ absent."""
        fichier = self._fichier(
            tmp_path, f"{sentinelle};2025-02-01;2025-02-01;ferie_chome;bidon"
        )
        with pytest.raises(ValueError, match="nom manquant"):
            charger_feries(fichier)

    def test_nom_vide_leve_valueerror(self, tmp_path):
        """Une cellule présente mais vide, écrite comme une chaîne vide `""`.

        Elle est REJETÉE — c'est ce qui compte — mais par la branche « manquant »
        et non par la branche « vide » : pandas traite la chaîne vide entre
        guillemets exactement comme un champ absent, et rend `pd.NA` dans les
        deux cas. Le test l'accepte donc sous l'un ou l'autre motif plutôt que
        de prétendre distinguer deux états que le format ne distingue pas. Le
        cas réellement vide sans être NA est celui des espaces seuls, couvert
        par le test suivant.
        """
        fichier = self._fichier(
            tmp_path, '"";2025-02-01;2025-02-01;ferie_chome;bidon'
        )
        with pytest.raises(ValueError, match="nom manquant|nom vide"):
            charger_feries(fichier)

    def test_nom_fait_d_espaces_leve_valueerror(self, tmp_path):
        """Le cas qu'aucun autre contrôle n'attrape : ce nom est unique, non
        nul, de longueur non nulle — et ne désigne pourtant rien."""
        fichier = self._fichier(tmp_path, "   ;2025-02-01;2025-02-01;ferie_chome;bidon")
        with pytest.raises(ValueError, match="nom vide"):
            charger_feries(fichier)

    def test_le_message_nomme_la_date_fautive(self, tmp_path):
        """Un refus doit dire OÙ, sinon il faut relire le fichier à la main."""
        fichier = self._fichier(tmp_path, "   ;2025-02-01;2025-02-01;ferie_chome;bidon")
        with pytest.raises(ValueError, match="2025-02-01"):
            charger_feries(fichier)

    # --- 4 : le doublon exact ---------------------------------------------

    def test_doublon_exact_du_triplet_leve_valueerror(self, tmp_path):
        fichier = self._fichier(tmp_path, self.LIGNE_VALIDE)
        with pytest.raises(ValueError, match="doublon"):
            charger_feries(fichier)

    def test_doublon_detecte_meme_si_source_differe(self, tmp_path):
        """Le triplet identifie l'événement ; `source` ne l'identifie pas."""
        fichier = self._fichier(
            tmp_path, "Nouvel An;2025-01-01;2025-01-01;ferie_chome;une autre source"
        )
        with pytest.raises(ValueError, match="doublon"):
            charger_feries(fichier)

    def test_le_message_de_doublon_nomme_le_triplet(self, tmp_path):
        fichier = self._fichier(tmp_path, self.LIGNE_VALIDE)
        with pytest.raises(ValueError, match=r"Nouvel An \(2025-01-01"):
            charger_feries(fichier)

    def test_meme_nom_a_une_autre_date_reste_valide(self, tmp_path):
        """Le cas NORMAL, qu'il ne faut surtout pas refuser : « Nouvel An »
        figure une fois par année couverte dans le vrai fichier."""
        fichier = self._fichier(
            tmp_path, "Nouvel An;2026-01-01;2026-01-01;ferie_chome;bidon"
        )
        table = charger_feries(fichier)
        assert len(table) == 2
        assert table["nom"].tolist() == ["Nouvel An", "Nouvel An"]

    def test_meme_date_pour_deux_noms_reste_valide(self, tmp_path):
        """Un chevauchement de dates n'est pas un doublon : il est contrôlé
        ailleurs, et sur le référentiel réel, pas sur un fichier isolé."""
        fichier = self._fichier(
            tmp_path, "Autre fete;2025-01-01;2025-01-01;ferie_chome;bidon"
        )
        assert len(charger_feries(fichier)) == 2

    def test_source_reste_optionnelle(self, tmp_path):
        """`source` documente la provenance, elle n'identifie rien : la rendre
        obligatoire refuserait un référentiel par ailleurs valide."""
        fichier = self._fichier(
            tmp_path, "Autre fete;2025-02-01;2025-02-01;ferie_chome;"
        )
        assert len(charger_feries(fichier)) == 2

    # --- 5 : le calendrier réel est inchangé -------------------------------

    @pytest.mark.parametrize(
        "nom_fixture,lignes_attendues", [("civils", 40), ("religieux", 10)]
    )
    def test_le_calendrier_reel_traverse_la_validation_renforcee(
        self, nom_fixture, lignes_attendues, request
    ):
        """La preuve que la correction ne mord sur aucune donnée valide."""
        table = request.getfixturevalue(nom_fixture)
        assert len(table) == lignes_attendues
        assert not table["nom"].isna().any()
        assert not (table["nom"].str.strip() == "").any()
        assert not table.duplicated(subset=["nom", "date_debut", "date_fin"]).any()

    def test_le_referentiel_concatene_est_inchange(self, referentiel):
        """50 événements, 2 origines, bornes attendues.

        La borne haute est portée par le seul calendrier CIVIL (2028-11-18) :
        c'est le maximum naïf, celui que `fin_couverture_prudente` refuse
        justement de retenir. La borne réellement exploitable reste celle de
        l'origine la plus courte, le religieux — voir le bloc de constantes.
        """
        assert len(referentiel) == 50
        assert set(referentiel["origine"]) == {"civil", "religieux"}
        assert referentiel["date_debut"].min() == pd.Timestamp("2025-01-01")
        assert referentiel["date_fin"].max() == pd.Timestamp("2028-11-18")


class TestDateAbsenteResteNormale:
    """RÈGLE MÉTIER : une date absente du calendrier est `NORMAL`.

    C'est l'invariant que la validation renforcée ne doit pas égratigner. Le
    contrôle porte sur le CONTENU du fichier (un nom manquant, une ligne en
    double) — jamais sur les dates qu'on lui demande ensuite. Aucune date n'est
    refusée, transformée, ni traitée à part au motif qu'elle sort de la
    couverture du calendrier.

    `type_jour_des_dates` reste donc à deux valeurs, et son défaut reste
    `NORMAL` : c'est un `isin` sur l'ensemble des fériés chômés, et rien d'autre.
    """

    def test_date_hors_calendrier_est_normale(self, config):
        from src.data.profils_produits import (
            charger_feries_projet,
            type_jour_des_dates,
        )

        feries = charger_feries_projet(config)
        dates = pd.Series(
            pd.to_datetime(
                [
                    "2026-03-01",  # en plein Ramadan : une PERIODE, pas un ferie
                    "2026-11-19",  # lendemain d'un ferie, dans la couverture
                    "2026-12-25",  # Noel : hors calendrier marocain
                    "2029-01-01",  # 1er janvier au-dela de toute couverture
                    "2030-05-01",  # tres au-dela
                ]
            )
        )
        assert type_jour_des_dates(dates, feries).tolist() == ["NORMAL"] * 5

    def test_date_feriee_reste_feriee(self, config):
        """Le témoin : la règle « absent = NORMAL » ne doit pas avaler les vrais
        fériés."""
        from src.data.profils_produits import (
            charger_feries_projet,
            type_jour_des_dates,
        )

        feries = charger_feries_projet(config)
        dates = pd.Series(pd.to_datetime(["2026-01-01", "2026-03-20", "2026-11-18"]))
        assert type_jour_des_dates(dates, feries).tolist() == ["FERIE"] * 3

    def test_aucune_date_hors_couverture_n_est_refusee(self):
        """La validation renforcée porte sur le FICHIER, jamais sur la date
        demandée : interroger l'an 2040 ne lève rien."""
        from src.data.profils_produits import type_jour_des_dates

        lointaines = pd.Series(pd.to_datetime(["2030-01-01", "2040-06-15"]))
        assert set(type_jour_des_dates(lointaines, set())) == {"NORMAL"}
