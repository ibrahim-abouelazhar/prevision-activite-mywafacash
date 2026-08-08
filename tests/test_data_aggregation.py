"""Tests de l'agregation brut -> produit x creneau 15 min (src/data/aggregation.py).

RÈGLE ABSOLUE : aucun test de ce module ne touche data/raw/ ni le fichier de
801 Mo. Les blocs sont fabriques en memoire et passes a
``construire_panel(config, blocs=...)``.

Couvre le plan de travail 3.6 : conservation des volumes, equivalence
bloc-par-bloc / une passe, taille de la grille completee, bornes du calcul de
creneau, nettoyage des libelles, non-filtrage des produits, coherence de
``dans_perimetre``, et contrat zero/NaN du masque d'anomalies.
"""

from pathlib import Path

import pandas as pd
import pytest

from src.data.aggregation import (
    agreger_bloc,
    agreger_source,
    ajouter_dans_perimetre,
    appliquer_masque_anomalies,
    calculer_slot,
    completer_grille,
    construire_diagnostic_produits,
    construire_panel,
    nettoyer_libelles,
    sauvegarder_panel,
)

FORMAT_DATE = "%Y-%m-%d %H:%M:%S"


@pytest.fixture
def config_factice() -> dict:
    """Configuration minimale, au meme schema que config/config.yaml."""
    return {
        "donnees": {
            "fichier_source": "data/raw/INEXISTANT.csv",  # jamais ouvert par ces tests
            "separateur": ";",
            "encoding": "utf-8-sig",
            "chunksize": 100,
            "date_debut": "2025-01-01",
            "date_fin": "2025-01-03",
            "format_date": FORMAT_DATE,
            "inclure_montant": False,
            "colonnes": {
                "reference": "MN_ref_op",
                "date": "MN_date_op",
                "carte": "MN_id_carte",
                "produit": "Libelle_service_B3G",
                "montant": "MN_montant_source_M",
            },
        },
        "perimetre": {"filtrer_a_l_agregation": False, "seuil_min_lignes_produit": 3},
        "grille": {"slots_par_jour": 96, "convention_slot": "1-96"},
        "anomalies": {"periodes_suspectes": [], "produits_concernes": []},
        "chemins": {
            "panel_parquet": "data/processed/panel_15min.parquet",
            "diagnostic_produits": "data/processed/diagnostic_produits.csv",
        },
        "modelisation": {"random_state": 42, "optuna_seed": 42},
    }


def _bloc(horodatages: list[str], produits: list[str]) -> pd.DataFrame:
    """Fabrique un bloc au schema attendu en sortie de ``lire_blocs``."""
    dates = pd.Series(horodatages, dtype="string")
    return pd.DataFrame(
        {
            "MN_ref_op": pd.Series([f"OP{i:06d}" for i in range(len(horodatages))], dtype="string"),
            "MN_date_op": dates,
            "Libelle_service_B3G": pd.Series(produits, dtype="string"),
            "_horodatage": pd.to_datetime(dates, format=FORMAT_DATE),
        }
    )


def _bloc_depuis_fixture(df: pd.DataFrame) -> pd.DataFrame:
    """Adapte la fixture partagee `df_transactions_factice` au format d'un bloc."""
    return df.assign(_horodatage=pd.to_datetime(df["MN_date_op"], format=FORMAT_DATE))


class TestCalculerSlot:
    """Convention 1 a 96 : 00:00:00 -> 1 et 23:59:59 -> 96."""

    @pytest.mark.parametrize(
        ("horodatage", "attendu"),
        [
            ("2025-01-01 00:00:00", 1),
            ("2025-01-01 00:14:59", 1),
            ("2025-01-01 00:15:00", 2),
            ("2025-01-01 00:29:59", 2),
            ("2025-01-01 00:30:00", 3),
            ("2025-01-01 12:00:00", 49),
            ("2025-01-01 23:45:00", 96),
            ("2025-01-01 23:59:59", 96),
        ],
    )
    def test_bornes_de_creneau(self, horodatage, attendu):
        serie = pd.Series(pd.to_datetime([horodatage]))
        assert int(calculer_slot(serie).iloc[0]) == attendu

    def test_slot_toujours_dans_1_96(self):
        minutes = pd.date_range("2025-01-01", "2025-01-01 23:59:00", freq="1min").to_series()
        slots = calculer_slot(minutes)
        assert slots.min() == 1
        assert slots.max() == 96
        assert slots.nunique() == 96

    def test_slots_par_jour_non_diviseur_leve(self):
        serie = pd.Series(pd.to_datetime(["2025-01-01 00:00:00"]))
        with pytest.raises(ValueError, match="ne divise pas"):
            calculer_slot(serie, slots_par_jour=7)


class TestNettoyageLibelles:
    def test_espaces_de_fin_fusionnent(self):
        propre = nettoyer_libelles(pd.Series(["RETRAIT ", "RETRAIT", "RETRAIT  "], dtype="string"))
        assert propre.nunique() == 1
        assert propre.iloc[0] == "RETRAIT"

    def test_retrait_espace_et_retrait_agreges_ensemble(self, config_factice):
        bloc = _bloc(
            ["2025-01-01 08:00:00"] * 4,
            ["RETRAIT ", "RETRAIT", "RETRAIT  ", " RETRAIT"],
        )
        agrege = agreger_bloc(bloc, config_factice)
        assert len(agrege) == 1
        assert agrege.loc[0, "produit"] == "RETRAIT"
        assert agrege.loc[0, "nb_transactions"] == 4

    def test_libelles_reellement_differents_ne_fusionnent_pas(self, config_factice):
        bloc = _bloc(["2025-01-01 08:00:00"] * 2, ["RETRAIT", "VERSEMENT"])
        assert len(agreger_bloc(bloc, config_factice)) == 2


class TestConservation:
    def test_somme_egale_nombre_de_lignes_en_entree(self, config_factice):
        bloc = _bloc(
            ["2025-01-01 00:00:00", "2025-01-01 00:07:00", "2025-01-02 23:59:59"] * 5,
            ["RETRAIT", "VERSEMENT", "RETRAIT"] * 5,
        )
        agregat, stats = agreger_source(config_factice, blocs=[bloc])
        assert agregat["nb_transactions"].sum() == len(bloc)
        assert stats["lignes_lues"] == len(bloc)

    def test_conservation_sur_la_fixture_partagee(self, config_factice, df_transactions_factice):
        """La fixture synthetique partagee (tests/conftest.py) traverse la chaine
        sans perte : 500 lignes en entree, 500 transactions dans le panel."""
        config_factice["donnees"]["date_debut"] = "2025-01-01"
        config_factice["donnees"]["date_fin"] = "2025-01-05"
        config_factice["perimetre"]["seuil_min_lignes_produit"] = 300

        bloc = _bloc_depuis_fixture(df_transactions_factice)
        panel, _, _ = construire_panel(config_factice, blocs=[bloc])

        assert panel["nb_transactions"].sum() == len(df_transactions_factice)

    def test_conservation_a_travers_la_grille_complete(self, config_factice):
        bloc = _bloc(["2025-01-01 05:00:00"] * 7, ["RETRAIT"] * 7)
        panel, _, _ = construire_panel(config_factice, blocs=[bloc])
        assert panel["nb_transactions"].sum() == 7


class TestAgregationParBlocs:
    """L'agregation par blocs doit donner EXACTEMENT le meme resultat qu'une
    agregation en une passe : c'est la garantie qui autorise le chunksize."""

    @staticmethod
    def _donnees() -> tuple[list[str], list[str]]:
        horodatages, produits = [], []
        for jour in ("2025-01-01", "2025-01-02", "2025-01-03"):
            for heure in range(0, 24, 3):
                for minute in (0, 7, 14, 15, 44, 59):
                    horodatages.append(f"{jour} {heure:02d}:{minute:02d}:00")
                    produits.append("RETRAIT" if minute % 2 == 0 else "VERSEMENT ")
        return horodatages, produits

    def test_un_bloc_unique_vs_plusieurs_blocs(self, config_factice):
        horodatages, produits = self._donnees()
        une_passe, _ = agreger_source(config_factice, blocs=[_bloc(horodatages, produits)])

        decoupe = [
            _bloc(horodatages[i : i + 17], produits[i : i + 17])
            for i in range(0, len(horodatages), 17)
        ]
        par_blocs, _ = agreger_source(config_factice, blocs=decoupe)

        tri = ["produit", "date", "slot"]
        pd.testing.assert_frame_equal(
            une_passe.sort_values(tri).reset_index(drop=True),
            par_blocs.sort_values(tri).reset_index(drop=True),
        )

    def test_decoupage_tres_fin_donne_le_meme_total(self, config_factice):
        horodatages, produits = self._donnees()
        blocs = [_bloc([h], [p]) for h, p in zip(horodatages, produits, strict=True)]
        par_blocs, _ = agreger_source(config_factice, blocs=blocs)
        assert par_blocs["nb_transactions"].sum() == len(horodatages)

    def test_fusion_intermediaire_declenchee_reste_exacte(self, config_factice):
        """Plus de 8 blocs : la fusion intermediaire de l'accumulateur s'active."""
        blocs = [_bloc(["2025-01-01 09:00:00"], ["RETRAIT"]) for _ in range(25)]
        agregat, _ = agreger_source(config_factice, blocs=blocs)
        assert len(agregat) == 1
        assert agregat.loc[0, "nb_transactions"] == 25

    def test_aucun_bloc_leve_valueerror(self, config_factice):
        with pytest.raises(ValueError, match="Aucun bloc lu"):
            agreger_source(config_factice, blocs=[])


class TestCompletionGrille:
    def test_taille_egale_produits_x_jours_x_96(self, config_factice):
        bloc = _bloc(["2025-01-01 05:00:00", "2025-01-02 18:30:00"], ["RETRAIT", "VERSEMENT"])
        agregat, _ = agreger_source(config_factice, blocs=[bloc])
        panel = completer_grille(agregat, config_factice)
        assert len(panel) == 2 * 3 * 96  # 2 produits x 3 jours x 96 creneaux

    def test_journee_entierement_inactive_est_materialisee(self, config_factice):
        """VERSEMENT n'a aucune transaction le 2 ni le 3 janvier : ces journees
        doivent tout de meme exister a zero, sinon les lags seront faux."""
        bloc = _bloc(
            ["2025-01-01 05:00:00", "2025-01-02 05:00:00"], ["VERSEMENT", "RETRAIT"]
        )
        agregat, _ = agreger_source(config_factice, blocs=[bloc])
        panel = completer_grille(agregat, config_factice)

        versement_2 = panel[
            (panel["produit"] == "VERSEMENT") & (panel["date"] == pd.Timestamp("2025-01-02"))
        ]
        assert len(versement_2) == 96
        assert (versement_2["nb_transactions"] == 0).all()

    def test_nb_transactions_reste_entier(self, config_factice):
        bloc = _bloc(["2025-01-01 05:00:00"], ["RETRAIT"])
        agregat, _ = agreger_source(config_factice, blocs=[bloc])
        panel = completer_grille(agregat, config_factice)
        assert pd.api.types.is_integer_dtype(panel["nb_transactions"])
        assert not pd.api.types.is_float_dtype(panel["nb_transactions"])

    def test_aucun_doublon_sur_la_cle(self, config_factice):
        bloc = _bloc(["2025-01-01 05:00:00"] * 3, ["RETRAIT", "VERSEMENT", "RETRAIT"])
        agregat, _ = agreger_source(config_factice, blocs=[bloc])
        panel = completer_grille(agregat, config_factice)
        assert panel.duplicated(subset=["produit", "date", "slot"]).sum() == 0

    def test_toutes_les_dates_de_la_periode_sont_presentes(self, config_factice):
        bloc = _bloc(["2025-01-02 05:00:00"], ["RETRAIT"])
        agregat, _ = agreger_source(config_factice, blocs=[bloc])
        panel = completer_grille(agregat, config_factice)
        attendues = pd.date_range("2025-01-01", "2025-01-03", freq="D")
        assert set(panel["date"].unique()) == set(attendues)

    def test_grille_trop_etroite_leve_plutot_que_perdre_des_lignes(self, config_factice):
        """Un reindex sur une grille amputee perdrait des donnees en silence."""
        bloc = _bloc(["2025-01-05 05:00:00"], ["RETRAIT"])  # hors [01-01, 01-03]
        agregat, _ = agreger_source(config_factice, blocs=[bloc])
        with pytest.raises(ValueError, match="ne couvre pas toutes les donnees"):
            completer_grille(agregat, config_factice)


class TestNonFiltrageDesProduits:
    """Decision de cadrage : le panel couvre TOUS les produits. Le seuil de
    l'encadrant est informatif et ne retire aucun produit (CDC 4.2)."""

    def test_aucun_produit_perdu_entre_entree_et_panel(self, config_factice):
        bloc = _bloc(
            ["2025-01-01 05:00:00"] * 6,
            ["GROS", "GROS", "GROS", "GROS", "MOYEN", "RARE"],
        )
        panel, _, _ = construire_panel(config_factice, blocs=[bloc])
        assert set(panel["produit"].astype(str).unique()) == {"GROS", "MOYEN", "RARE"}

    def test_produit_a_une_seule_ligne_reste_dans_le_panel(self, config_factice):
        bloc = _bloc(["2025-01-01 05:00:00"] * 5, ["GROS"] * 4 + ["UNIQUE"])
        panel, _, _ = construire_panel(config_factice, blocs=[bloc])

        rare = panel[panel["produit"].astype(str) == "UNIQUE"]
        assert len(rare) == 3 * 96  # grille complete, comme tout autre produit
        assert rare["nb_transactions"].sum() == 1

    def test_total_conserve_meme_avec_produits_sous_le_seuil(self, config_factice):
        bloc = _bloc(["2025-01-01 05:00:00"] * 5, ["GROS"] * 4 + ["UNIQUE"])
        panel, _, _ = construire_panel(config_factice, blocs=[bloc])
        assert panel["nb_transactions"].sum() == 5

    def test_filtrage_optionnel_exclut_bien_quand_il_est_active(self, config_factice):
        """Le branchement existe pour reproduire le perimetre de l'encadrant,
        mais son reglage de reference est False."""
        config_factice["perimetre"]["filtrer_a_l_agregation"] = True
        bloc = _bloc(["2025-01-01 05:00:00"] * 5, ["GROS"] * 4 + ["UNIQUE"])
        panel, _, _ = construire_panel(config_factice, blocs=[bloc])
        assert set(panel["produit"].astype(str).unique()) == {"GROS"}


class TestDansPerimetre:
    def test_coherent_avec_le_seuil_de_la_config(self, config_factice):
        config_factice["perimetre"]["seuil_min_lignes_produit"] = 3
        bloc = _bloc(
            ["2025-01-01 05:00:00"] * 6,
            ["GROS", "GROS", "GROS", "GROS", "PILE", "PILE"],
        )
        panel, _, _ = construire_panel(config_factice, blocs=[bloc])

        par_produit = panel.groupby(panel["produit"].astype(str))["dans_perimetre"].first()
        assert par_produit["GROS"] is True or bool(par_produit["GROS"])
        assert not bool(par_produit["PILE"])  # 2 lignes < seuil 3

    def test_produit_exactement_au_seuil_est_inclus(self, config_factice):
        config_factice["perimetre"]["seuil_min_lignes_produit"] = 3
        bloc = _bloc(["2025-01-01 05:00:00"] * 3, ["PILE"] * 3)
        panel, _, _ = construire_panel(config_factice, blocs=[bloc])
        assert bool(panel["dans_perimetre"].all())

    def test_ne_filtre_aucune_ligne(self, config_factice):
        config_factice["perimetre"]["seuil_min_lignes_produit"] = 1000
        bloc = _bloc(["2025-01-01 05:00:00"] * 4, ["A", "A", "B", "B"])
        panel, _, _ = construire_panel(config_factice, blocs=[bloc])

        assert not panel["dans_perimetre"].any()  # aucun produit n'atteint 1000
        assert len(panel) == 2 * 3 * 96  # ... et pourtant la grille est complete
        assert panel["nb_transactions"].sum() == 4

    def test_valeur_constante_par_produit(self, config_factice):
        bloc = _bloc(["2025-01-01 05:00:00"] * 4, ["A", "A", "A", "B"])
        panel, _, _ = construire_panel(config_factice, blocs=[bloc])
        assert (panel.groupby("produit", observed=True)["dans_perimetre"].nunique() == 1).all()

    def test_seuil_applique_sur_le_total_periode_pas_par_jour(self, config_factice):
        """4 lignes reparties sur 3 jours restent 4 lignes au total."""
        config_factice["perimetre"]["seuil_min_lignes_produit"] = 4
        bloc = _bloc(
            ["2025-01-01 05:00:00", "2025-01-02 05:00:00", "2025-01-03 05:00:00", "2025-01-03 06:00:00"],
            ["ETALE"] * 4,
        )
        panel, _, _ = construire_panel(config_factice, blocs=[bloc])
        assert bool(panel["dans_perimetre"].all())


class TestMasqueAnomalies:
    """Contrat zero/NaN : un zero de grille est une absence REELLE d'activite,
    un NaN d'anomalie est une valeur INCONNUE. Jamais l'un pour l'autre."""

    @pytest.fixture
    def panel_base(self, config_factice) -> pd.DataFrame:
        bloc = _bloc(
            ["2025-01-01 05:00:00", "2025-01-02 05:00:00", "2025-01-03 05:00:00"],
            ["RETRAIT"] * 3,
        )
        panel, _, _ = construire_panel(config_factice, blocs=[bloc])
        return panel

    def test_produit_des_nan_et_jamais_des_zeros(self, panel_base):
        marque = appliquer_masque_anomalies(panel_base, ["2025-01-02"])
        jour = marque[marque["date"] == pd.Timestamp("2025-01-02")]

        assert jour["nb_transactions"].isna().all()
        assert not (jour["nb_transactions"] == 0).any()
        assert jour["donnee_suspecte"].all()

    def test_necrase_pas_les_zeros_de_grille_hors_periode(self, panel_base):
        marque = appliquer_masque_anomalies(panel_base, ["2025-01-02"])
        hors = marque[marque["date"] != pd.Timestamp("2025-01-02")]

        assert not hors["nb_transactions"].isna().any()
        assert not hors["donnee_suspecte"].any()
        # les zeros de grille du 1er et du 3 sont intacts
        assert (hors["nb_transactions"] == 0).sum() == 2 * 96 - 2

    def test_les_zeros_de_grille_ne_deviennent_pas_nan(self, panel_base):
        """Un creneau vide MASQUE devient NaN ; un creneau vide NON masque
        reste un zero. La distinction est le coeur du contrat."""
        marque = appliquer_masque_anomalies(panel_base, ["2025-01-02"])
        assert int(marque["nb_transactions"].isna().sum()) == 96
        assert int((marque["nb_transactions"] == 0).sum()) == 2 * 96 - 2

    def test_reste_de_type_entier_nullable(self, panel_base):
        marque = appliquer_masque_anomalies(panel_base, ["2025-01-02"])
        assert pd.api.types.is_integer_dtype(marque["nb_transactions"])
        assert marque["nb_transactions"].dtype == "Int32"

    def test_liste_vide_laisse_le_panel_intact(self, panel_base):
        marque = appliquer_masque_anomalies(panel_base, [])
        assert not marque["donnee_suspecte"].any()
        assert not marque["nb_transactions"].isna().any()
        assert pd.api.types.is_integer_dtype(marque["nb_transactions"])

    def test_plage_de_slots_bornes_incluses(self, panel_base):
        marque = appliquer_masque_anomalies(panel_base, [("2025-01-02", 10, 20)])
        marquees = marque[marque["donnee_suspecte"]]

        assert marquees["slot"].min() == 10
        assert marquees["slot"].max() == 20
        assert len(marquees) == 11

    def test_restriction_par_produit(self, config_factice):
        bloc = _bloc(["2025-01-02 05:00:00"] * 2, ["A", "B"])
        panel, _, _ = construire_panel(config_factice, blocs=[bloc])

        marque = appliquer_masque_anomalies(panel, ["2025-01-02"], produits=["A"])

        jour = marque["date"] == pd.Timestamp("2025-01-02")
        est_a = marque["produit"].astype(str) == "A"

        assert marque.loc[jour & est_a, "donnee_suspecte"].all()  # A le 2 : masque
        assert not marque.loc[jour & ~est_a, "donnee_suspecte"].any()  # B le 2 : intact
        assert not marque.loc[~jour, "donnee_suspecte"].any()  # autres jours : intacts
        assert int(marque["donnee_suspecte"].sum()) == 96

    def test_periodes_multiples_cumulent(self, panel_base):
        marque = appliquer_masque_anomalies(panel_base, ["2025-01-01", "2025-01-03"])
        assert int(marque["donnee_suspecte"].sum()) == 2 * 96

    def test_periode_malformee_leve_valueerror(self, panel_base):
        with pytest.raises(ValueError, match="malformee"):
            appliquer_masque_anomalies(panel_base, [("2025-01-02", 5)])

    def test_masque_lu_depuis_la_configuration(self, config_factice):
        """Le mecanisme est pilote par la config, pas par du code (CDC 6)."""
        config_factice["anomalies"]["periodes_suspectes"] = ["2025-01-02"]
        bloc = _bloc(["2025-01-01 05:00:00"], ["RETRAIT"])
        panel, _, _ = construire_panel(config_factice, blocs=[bloc])

        assert int(panel["donnee_suspecte"].sum()) == 96
        assert panel.loc[panel["donnee_suspecte"], "nb_transactions"].isna().all()

    def test_ordre_impose_grille_puis_masque(self, config_factice):
        """Si le masque etait applique AVANT la completion, la completion
        remplirait les NaN a zero : un incident deviendrait une absence
        d'activite. Ce test verrouille l'ordre."""
        config_factice["anomalies"]["periodes_suspectes"] = ["2025-01-02"]
        bloc = _bloc(["2025-01-02 05:00:00"], ["RETRAIT"])
        panel, _, _ = construire_panel(config_factice, blocs=[bloc])

        jour = panel[panel["date"] == pd.Timestamp("2025-01-02")]
        assert jour["nb_transactions"].isna().all()
        assert int(jour["nb_transactions"].fillna(-1).eq(0).sum()) == 0


class TestDiagnosticProduits:
    def test_une_ligne_par_produit_triee_par_volume(self, config_factice):
        bloc = _bloc(
            ["2025-01-01 05:00:00"] * 6,
            ["GROS", "GROS", "GROS", "MOYEN", "MOYEN", "PETIT"],
        )
        _, diagnostic, _ = construire_panel(config_factice, blocs=[bloc])

        assert len(diagnostic) == 3
        assert list(diagnostic["produit"]) == ["GROS", "MOYEN", "PETIT"]
        assert list(diagnostic["nb_lignes_total"]) == [3, 2, 1]

    def test_colonnes_attendues(self, config_factice):
        bloc = _bloc(["2025-01-01 05:00:00"], ["RETRAIT"])
        _, diagnostic, _ = construire_panel(config_factice, blocs=[bloc])
        attendues = {
            "produit",
            "nb_lignes_total",
            "part_creneaux_non_nuls_pct",
            "mediane_creneaux_non_nuls",
            "max_creneaux_non_nuls",
            "nb_jours_actifs",
            "premiere_transaction",
            "derniere_transaction",
            "dans_perimetre",
        }
        assert attendues <= set(diagnostic.columns)

    def test_bornes_et_jours_actifs(self, config_factice):
        bloc = _bloc(
            ["2025-01-01 05:00:00", "2025-01-01 06:00:00", "2025-01-03 05:00:00"],
            ["RETRAIT"] * 3,
        )
        _, diagnostic, _ = construire_panel(config_factice, blocs=[bloc])
        ligne = diagnostic.iloc[0]

        assert ligne["nb_jours_actifs"] == 2
        assert str(ligne["premiere_transaction"]) == "2025-01-01"
        assert str(ligne["derniere_transaction"]) == "2025-01-03"
        assert ligne["nb_creneaux_non_nuls"] == 3

    def test_diagnostic_ignore_les_creneaux_suspects(self, config_factice):
        """Un creneau masque (NaN) ne compte ni comme actif ni comme nul."""
        config_factice["anomalies"]["periodes_suspectes"] = ["2025-01-02"]
        bloc = _bloc(
            ["2025-01-01 05:00:00", "2025-01-02 05:00:00"], ["RETRAIT"] * 2
        )
        _, diagnostic, _ = construire_panel(config_factice, blocs=[bloc])
        assert diagnostic.loc[0, "nb_creneaux_non_nuls"] == 1


class TestControlesIntegrite:
    def test_statistiques_de_controle_publiees(self, config_factice):
        bloc = _bloc(["2025-01-01 05:00:00"] * 4, ["A", "A", "B", "B"])
        _, _, stats = construire_panel(config_factice, blocs=[bloc])
        controles = stats["controles"]

        assert controles["lignes_attendues"] == 2 * 3 * 96
        assert controles["lignes_obtenues"] == controles["lignes_attendues"]
        assert controles["doublons_cle"] == 0
        assert controles["total_panel"] == 4
        assert controles["total_lignes_lues"] == 4

    def test_recoupement_independant_concordant_passe(self, config_factice):
        bloc = _bloc(["2025-01-01 05:00:00"] * 4, ["A", "A", "B", "B"])
        comptage = pd.Series({"A": 2, "B": 2}, dtype="int64")
        _, _, stats = construire_panel(config_factice, blocs=[bloc], comptage_independant=comptage)
        assert stats["controles"]["produits_en_ecart"] == 0

    def test_recoupement_independant_discordant_leve(self, config_factice):
        bloc = _bloc(["2025-01-01 05:00:00"] * 4, ["A", "A", "B", "B"])
        comptage = pd.Series({"A": 2, "B": 3}, dtype="int64")  # un ecart volontaire
        with pytest.raises(ValueError, match="Recoupement independant en echec"):
            construire_panel(config_factice, blocs=[bloc], comptage_independant=comptage)


class TestMontantOptionnel:
    """CDC 4.3 : le montant est hors perimetre, mais le branchement existe."""

    def test_desactive_par_defaut(self, config_factice):
        bloc = _bloc(["2025-01-01 05:00:00"], ["RETRAIT"])
        panel, _, _ = construire_panel(config_factice, blocs=[bloc])
        assert "montant_total" not in panel.columns

    def test_active_ajoute_total_et_moyenne(self, config_factice):
        config_factice["donnees"]["inclure_montant"] = True
        bloc = _bloc(["2025-01-01 05:00:00"] * 2, ["RETRAIT"] * 2)
        bloc["MN_montant_source_M"] = [100.0, 50.0]

        panel, _, _ = construire_panel(config_factice, blocs=[bloc])
        actif = panel[panel["nb_transactions"] > 0]

        assert actif["montant_total"].iloc[0] == 150.0
        assert actif["montant_moyen"].iloc[0] == 75.0

    def test_creneau_vide_a_un_montant_moyen_nan_pas_zero(self, config_factice):
        config_factice["donnees"]["inclure_montant"] = True
        bloc = _bloc(["2025-01-01 05:00:00"], ["RETRAIT"])
        bloc["MN_montant_source_M"] = [100.0]

        panel, _, _ = construire_panel(config_factice, blocs=[bloc])
        vides = panel[panel["nb_transactions"] == 0]

        assert vides["montant_total"].eq(0.0).all()  # somme de rien = 0, exact
        assert vides["montant_moyen"].isna().all()  # moyenne de rien = indefinie


class TestAucunAccesAuFichierBrut:
    def test_la_config_de_test_pointe_un_fichier_inexistant(self, config_factice):
        """Garde-fou : si un test ouvrait reellement la source, il echouerait
        ici plutot que de lire les 801 Mo de production."""
        from pathlib import Path

        assert not Path(config_factice["donnees"]["fichier_source"]).exists()


class TestContratDonneesPanel:
    """Le contrat de données du panel, invariant pour toutes les étapes aval.

    `nb_transactions` en `Int32` nullable ; `0` = absence RÉELLE d'activité ;
    `pd.NA` = valeur INCONNUE ; `donnee_suspecte` marque exactement les seconds.
    Ces quatre tests protègent le contrat lui-même, pas la mécanique qui le
    produit (couverte par les classes précédentes).
    """

    @pytest.fixture
    def panel_avec_anomalie(self, config_factice) -> pd.DataFrame:
        config_factice["anomalies"]["periodes_suspectes"] = [("2025-01-02", 10, 20)]
        bloc = _bloc(
            ["2025-01-01 05:00:00", "2025-01-02 02:30:00", "2025-01-03 05:00:00"],
            ["RETRAIT"] * 3,
        )
        panel, _, _ = construire_panel(config_factice, blocs=[bloc])
        return panel

    # --- 1. Aller-retour Parquet ---------------------------------------------

    def test_aller_retour_parquet_preserve_le_dtype_int32(
        self, config_factice, panel_avec_anomalie, tmp_path
    ):
        """Ni `int32` (incapable de porter pd.NA), ni `float64` (qui rendrait un
        comptage indistinguable d'une moyenne). Parquet doit rendre exactement
        ce qu'on lui a confié."""
        config_factice["chemins"]["panel_parquet"] = str(tmp_path / "panel.parquet")
        config_factice["chemins"]["panel_csv"] = None

        chemin = sauvegarder_panel(panel_avec_anomalie, config_factice)
        relu = pd.read_parquet(chemin)

        assert relu["nb_transactions"].dtype == "Int32"
        assert str(relu["nb_transactions"].dtype) != "int32"
        assert not pd.api.types.is_float_dtype(relu["nb_transactions"])

    def test_aller_retour_parquet_preserve_les_na_et_les_zeros(
        self, config_factice, panel_avec_anomalie, tmp_path
    ):
        """Le point qui compte vraiment : après relecture, un créneau masqué
        reste distinct d'un créneau vide."""
        config_factice["chemins"]["panel_parquet"] = str(tmp_path / "panel.parquet")
        config_factice["chemins"]["panel_csv"] = None

        relu = pd.read_parquet(sauvegarder_panel(panel_avec_anomalie, config_factice))

        assert relu["nb_transactions"].isna().sum() == panel_avec_anomalie[
            "nb_transactions"
        ].isna().sum()
        assert (relu["nb_transactions"] == 0).sum() == (
            panel_avec_anomalie["nb_transactions"] == 0
        ).sum()

    def test_aller_retour_parquet_preserve_les_booleens_du_contrat(
        self, config_factice, panel_avec_anomalie, tmp_path
    ):
        config_factice["chemins"]["panel_parquet"] = str(tmp_path / "panel.parquet")
        config_factice["chemins"]["panel_csv"] = None

        relu = pd.read_parquet(sauvegarder_panel(panel_avec_anomalie, config_factice))

        assert relu["dans_perimetre"].dtype == bool
        assert relu["donnee_suspecte"].dtype == bool
        assert relu["donnee_suspecte"].sum() == panel_avec_anomalie["donnee_suspecte"].sum()

    # --- 2. Invariant croisé --------------------------------------------------

    def test_donnee_suspecte_implique_valeur_manquante(self, panel_avec_anomalie):
        suspects = panel_avec_anomalie[panel_avec_anomalie["donnee_suspecte"]]
        assert len(suspects) > 0  # sinon le test ne prouverait rien
        assert suspects["nb_transactions"].isna().all()

    def test_valeur_manquante_implique_donnee_suspecte(self, panel_avec_anomalie):
        manquantes = panel_avec_anomalie[panel_avec_anomalie["nb_transactions"].isna()]
        assert len(manquantes) > 0
        assert manquantes["donnee_suspecte"].all()

    def test_equivalence_stricte_dans_les_deux_sens(self, panel_avec_anomalie):
        """L'invariant complet : `donnee_suspecte` ⟺ `nb_transactions.isna()`.
        Une seule ligne en écart signifierait qu'un NA a une autre origine que
        le masque — donc que le contrat zéro/NaN a fui quelque part."""
        pd.testing.assert_series_equal(
            panel_avec_anomalie["donnee_suspecte"],
            panel_avec_anomalie["nb_transactions"].isna(),
            check_names=False,
        )

    def test_invariant_vrai_aussi_sans_aucune_anomalie(self, config_factice):
        """Cas nominal du projet aujourd'hui : `periodes_suspectes` est vide,
        donc aucun NA et aucun créneau suspect. L'équivalence tient toujours."""
        bloc = _bloc(["2025-01-01 05:00:00"], ["RETRAIT"])
        panel, _, _ = construire_panel(config_factice, blocs=[bloc])

        assert not panel["donnee_suspecte"].any()
        assert not panel["nb_transactions"].isna().any()

    # --- 3. Conservation et masquage -----------------------------------------

    def test_conservation_mesuree_avant_le_masque(self, config_factice):
        """CHOIX DOCUMENTÉ : le contrôle de conservation s'exécute AVANT le
        masque d'anomalies.

        `Series.sum()` ignore `pd.NA` par défaut. Après masquage, la somme du
        panel est donc mécaniquement inférieure au nombre de lignes lues, et un
        contrôle placé après confondrait « transactions masquées » et
        « transactions perdues ». La conservation est une propriété de
        l'agrégation et de la complétion ; le masque retire ensuite
        délibérément des valeurs. Les deux se mesurent séparément.
        """
        config_factice["anomalies"]["periodes_suspectes"] = ["2025-01-02"]
        bloc = _bloc(
            ["2025-01-01 05:00:00", "2025-01-02 05:00:00", "2025-01-02 06:00:00"],
            ["RETRAIT"] * 3,
        )
        _, _, stats = construire_panel(config_factice, blocs=[bloc])
        controles = stats["controles"]

        assert controles["total_panel"] == 3  # avant masque : conservation stricte
        assert controles["total_lignes_lues"] == 3
        assert controles["transactions_masquees"] == 2  # comptabilisées à part
        assert controles["creneaux_suspects"] == 96

    def test_somme_apres_masque_egale_lignes_moins_masquees(self, config_factice):
        """Le complément du test précédent : après masque, la somme retrouve le
        compte exact dès qu'on rajoute le volume masqué."""
        config_factice["anomalies"]["periodes_suspectes"] = ["2025-01-02"]
        bloc = _bloc(
            ["2025-01-01 05:00:00", "2025-01-02 05:00:00", "2025-01-02 06:00:00"],
            ["RETRAIT"] * 3,
        )
        panel, _, stats = construire_panel(config_factice, blocs=[bloc])

        somme_apres = int(panel["nb_transactions"].sum())  # ignore les pd.NA
        assert somme_apres == 1
        assert somme_apres + stats["controles"]["transactions_masquees"] == len(bloc)

    def test_conservation_stricte_quand_aucune_anomalie(self, config_factice):
        bloc = _bloc(["2025-01-01 05:00:00"] * 7, ["RETRAIT"] * 7)
        panel, _, stats = construire_panel(config_factice, blocs=[bloc])

        assert int(panel["nb_transactions"].sum()) == 7
        assert stats["controles"]["transactions_masquees"] == 0

    # --- 4. Non-régression sur l'ordre : le cas de la panne totale -----------

    def test_masque_une_journee_absente_de_l_agregat(self, config_factice):
        """LE cas qui motive l'ordre imposé, et que
        `test_ordre_impose_grille_puis_masque` ne couvre PAS : lors d'une panne,
        AUCUNE ligne n'est journalisée de la journée.

        Si le masque s'appliquait avant la complétion, il ne trouverait aucune
        ligne à masquer — puis la complétion remplirait la journée de zéros.
        La panne disparaîtrait, convertie en « aucune activité ». Ici le bloc
        ne contient rien le 2025-01-02, et pourtant les 96 créneaux doivent
        ressortir à NA, pas à 0.
        """
        config_factice["anomalies"]["periodes_suspectes"] = ["2025-01-02"]
        bloc = _bloc(
            ["2025-01-01 05:00:00", "2025-01-03 05:00:00"], ["RETRAIT"] * 2
        )  # rien le 2025-01-02

        panel, _, _ = construire_panel(config_factice, blocs=[bloc])
        jour_de_panne = panel[panel["date"] == pd.Timestamp("2025-01-02")]

        assert len(jour_de_panne) == 96
        assert jour_de_panne["nb_transactions"].isna().all()
        assert int((jour_de_panne["nb_transactions"] == 0).sum()) == 0
        assert jour_de_panne["donnee_suspecte"].all()

    def test_panne_partielle_sur_creneaux_absents_de_l_agregat(self, config_factice):
        """Variante : la journée existe, mais pas les créneaux masqués."""
        config_factice["anomalies"]["periodes_suspectes"] = [("2025-01-02", 40, 50)]
        bloc = _bloc(["2025-01-02 05:00:00"], ["RETRAIT"])  # slot 21, hors [40, 50]

        panel, _, _ = construire_panel(config_factice, blocs=[bloc])
        masques = panel[panel["slot"].between(40, 50) & (panel["date"] == pd.Timestamp("2025-01-02"))]

        assert len(masques) == 11
        assert masques["nb_transactions"].isna().all()

    def test_les_zeros_des_journees_voisines_restent_des_zeros(self, config_factice):
        """Contre-épreuve : le masque ne doit pas déborder sur les journées
        saines, dont les créneaux vides sont de vrais zéros."""
        config_factice["anomalies"]["periodes_suspectes"] = ["2025-01-02"]
        bloc = _bloc(["2025-01-01 05:00:00", "2025-01-03 05:00:00"], ["RETRAIT"] * 2)

        panel, _, _ = construire_panel(config_factice, blocs=[bloc])
        voisines = panel[panel["date"] != pd.Timestamp("2025-01-02")]

        assert not voisines["nb_transactions"].isna().any()
        assert int((voisines["nb_transactions"] == 0).sum()) == 2 * 96 - 2


class TestRetrocompatibiliteDuMasque:
    """Le masque accepte DEUX schemas de periodes suspectes.

    Le schema en dictionnaire est celui de `config/config.yaml` depuis la
    sous-etape 4.9 ; les formes anciennes restent acceptees pour ne pas casser
    les appels existants. Sans ce test, la retrocompatibilite se romprait
    silencieusement — un masque qui ne s'applique plus laisse un incident
    technique dans les donnees d'entrainement sans lever d'erreur.
    """

    @pytest.fixture
    def panel(self, config_factice) -> pd.DataFrame:
        bloc = _bloc(
            ["2025-01-01 05:00:00", "2025-01-02 05:00:00", "2025-01-03 05:00:00"],
            ["A", "B", "A"],
        )
        panel, _, _ = construire_panel(config_factice, blocs=[bloc])
        return panel

    def test_schema_dictionnaire_accepte(self, panel):
        periodes = [{
            "date": "2025-01-02", "slot_debut": 10, "slot_fin": 20,
            "produits": ["*"], "motif": "test",
        }]
        marque = appliquer_masque_anomalies(panel, periodes)
        assert int(marque["donnee_suspecte"].sum()) == 11 * panel["produit"].nunique()

    def test_schema_dictionnaire_restreint_aux_produits_nommes(self, panel):
        periodes = [{
            "date": "2025-01-02", "slot_debut": 10, "slot_fin": 20,
            "produits": ["A"], "motif": "incident propre a A",
        }]
        marque = appliquer_masque_anomalies(panel, periodes)
        suspects = marque[marque["donnee_suspecte"]]
        assert set(suspects["produit"].astype(str)) == {"A"}
        assert len(suspects) == 11

    def test_etoile_vaut_tous_les_produits(self, panel):
        periodes = [{
            "date": "2025-01-02", "slot_debut": 1, "slot_fin": 96,
            "produits": ["*"], "motif": "incident plateforme",
        }]
        marque = appliquer_masque_anomalies(panel, periodes)
        assert marque[marque["donnee_suspecte"]]["produit"].nunique() == 2

    @pytest.mark.parametrize(
        "periode",
        ["2025-01-02", ("2025-01-02", 10, 20), ["2025-01-02", 10, 20]],
    )
    def test_anciens_schemas_toujours_acceptes(self, panel, periode):
        marque = appliquer_masque_anomalies(panel, [periode])
        assert int(marque["donnee_suspecte"].sum()) > 0

    def test_schema_inconnu_leve(self, panel):
        with pytest.raises(ValueError, match="malformee"):
            appliquer_masque_anomalies(panel, [("2025-01-02", 10)])

    def test_les_deux_schemas_donnent_le_meme_resultat(self, panel):
        ancien = appliquer_masque_anomalies(panel, [("2025-01-02", 10, 20)])
        nouveau = appliquer_masque_anomalies(panel, [{
            "date": "2025-01-02", "slot_debut": 10, "slot_fin": 20,
            "produits": ["*"], "motif": "identique",
        }])
        pd.testing.assert_series_equal(
            ancien["donnee_suspecte"], nouveau["donnee_suspecte"]
        )


@pytest.mark.skipif(
    not Path("data/processed/panel_15min.parquet").exists(),
    reason="panel reel absent — executer `python -m src.data.aggregation`",
)
class TestMasqueSurLePanelReel:
    """Controle de volumetrie sur le panel reel.

    Exception assumee a la regle « fixtures uniquement » : ce chiffre verrouille
    la configuration reelle des periodes suspectes. Une entree ajoutee, retiree
    ou mal formee le ferait bouger immediatement.
    """

    CELLULES_ATTENDUES = 10_683

    @pytest.fixture(scope="class")
    def masque(self):
        from src.config_loader import load_config

        config = load_config()
        panel = pd.read_parquet(config["chemins"]["panel_parquet"])
        return appliquer_masque_anomalies(panel, config["anomalies"]["periodes_suspectes"])

    def test_volumetrie_du_masque(self, masque):
        assert int(masque["nb_transactions"].isna().sum()) == self.CELLULES_ATTENDUES

    def test_part_masquee_sous_le_seuil(self, masque):
        assert 100 * float(masque["nb_transactions"].isna().mean()) < 1.0

    def test_contrat_de_donnees_preserve(self, masque):
        assert masque["nb_transactions"].dtype == "Int32"
        pd.testing.assert_series_equal(
            masque["donnee_suspecte"], masque["nb_transactions"].isna(), check_names=False
        )


class TestFonctionsUnitaires:
    def test_ajouter_dans_perimetre_ne_modifie_pas_l_entree(self):
        panel = pd.DataFrame(
            {
                "produit": pd.Series(["A", "B"], dtype="category"),
                "date": pd.to_datetime(["2025-01-01", "2025-01-01"]),
                "slot": [1, 1],
                "nb_transactions": [5, 1],
            }
        )
        lignes = pd.Series({"A": 5, "B": 1}, dtype="int64")

        resultat = ajouter_dans_perimetre(panel, lignes, seuil=3)

        assert "dans_perimetre" not in panel.columns  # entree intacte
        assert list(resultat["dans_perimetre"]) == [True, False]

    def test_construire_diagnostic_sans_creneau_actif(self):
        panel = pd.DataFrame(
            {
                "produit": pd.Series(["A"] * 3, dtype="category"),
                "date": pd.to_datetime(["2025-01-01"] * 3),
                "slot": [1, 2, 3],
                "nb_transactions": [0, 0, 0],
            }
        )
        diagnostic = construire_diagnostic_produits(panel, pd.Series({"A": 0}), seuil=3)

        assert diagnostic.loc[0, "nb_creneaux_non_nuls"] == 0
        assert diagnostic.loc[0, "premiere_transaction"] is None
        assert diagnostic.loc[0, "max_creneaux_non_nuls"] == 0
