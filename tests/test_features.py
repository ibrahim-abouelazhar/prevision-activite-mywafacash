"""Tests du feature engineering (etape 5).

Fixtures SYNTHETIQUES uniquement — jamais `data/raw/`, jamais le panel reel.

Les trois tests anti-fuite de la sous-etape 5.7 sont le coeur de ce fichier :
une fuite de donnees ne se manifeste que par des metriques anormalement bonnes,
jamais par une erreur. Sans ces tests, elle passerait inapercue jusqu'a la mise
en production.
"""

import numpy as np
import pandas as pd
import pytest

from src.data.reaggregation import horodatage, lignes_attendues, reagreger
from src.features import calendar_features, lag_rolling_features, temporal_features

GRAINE = 42


@pytest.fixture(scope="module")
def config() -> dict:
    from src.config_loader import load_config

    return load_config()


def _panel(produits: list[str], dates: list[str], valeur) -> pd.DataFrame:
    """Panel 15 minutes au contrat de donnees."""
    panel = pd.DataFrame(
        [
            {"produit": p, "date": d, "slot": s, "nb_transactions": valeur(p, d, s)}
            for p in produits
            for d in dates
            for s in range(1, 97)
        ]
    )
    panel["produit"] = panel["produit"].astype("category")
    panel["date"] = pd.to_datetime(panel["date"])
    panel["slot"] = panel["slot"].astype("int16")
    panel["nb_transactions"] = panel["nb_transactions"].astype("Int32")
    panel["dans_perimetre"] = True
    panel["donnee_suspecte"] = panel["nb_transactions"].isna()
    return panel


def _jours(n: int, depart: str = "2025-06-02") -> list[str]:
    return pd.date_range(depart, periods=n, freq="D").strftime("%Y-%m-%d").tolist()


# --- 5.0 Re-agregation --------------------------------------------------------


class TestReagregation:
    @pytest.fixture
    def panel(self):
        return _panel(["A", "B"], _jours(3), lambda p, d, s: 2)

    @pytest.mark.parametrize(
        ("maille", "attendu"), [("15min", 2 * 3 * 96), ("heure", 2 * 3 * 24), ("jour", 2 * 3)]
    )
    def test_nombre_de_lignes(self, panel, config, maille, attendu):
        assert len(reagreger(panel, maille, config)) == attendu

    def test_volumetries_du_panel_reel(self, config):
        """Les trois volumetries annoncees par la note de cadrage 4.1."""
        assert lignes_attendues(config, "15min", 46, 573) == 2_530_368
        assert lignes_attendues(config, "heure", 46, 573) == 632_592
        assert lignes_attendues(config, "jour", 46, 573) == 26_358

    @pytest.mark.parametrize("maille", ["heure", "jour"])
    def test_volume_conserve(self, panel, config, maille):
        agrege = reagreger(panel, maille, config)
        assert agrege["nb_transactions"].sum() == panel["nb_transactions"].sum()

    @pytest.mark.parametrize("maille", ["15min", "heure", "jour"])
    def test_type_int32_conserve(self, panel, config, maille):
        assert reagreger(panel, maille, config)["nb_transactions"].dtype == "Int32"

    def test_somme_horaire_correcte(self, panel, config):
        """Quatre creneaux a 2 font une heure a 8."""
        assert (reagreger(panel, "heure", config)["nb_transactions"] == 8).all()

    def test_maille_inconnue_leve(self, panel, config):
        with pytest.raises(ValueError, match="Maille inconnue"):
            reagreger(panel, "semaine", config)


class TestPropagationDesInconnues:
    """Une heure dont un quart d'heure est inconnu est PARTIELLEMENT inconnue.

    Sommer en ignorant le manquant produirait un total faussement bas, et le
    modele apprendrait une baisse d'activite qui n'a jamais eu lieu.
    """

    @pytest.fixture
    def panel(self):
        return _panel(["A"], _jours(2), lambda p, d, s: pd.NA if s == 1 else 3)

    def test_une_heure_partiellement_inconnue_vaut_na(self, panel, config):
        horaire = reagreger(panel, "heure", config)
        assert horaire[horaire["heure"] == 0]["nb_transactions"].isna().all()

    def test_les_heures_saines_restent_chiffrees(self, panel, config):
        horaire = reagreger(panel, "heure", config)
        assert (horaire[horaire["heure"] == 1]["nb_transactions"] == 12).all()

    def test_donnee_suspecte_marque_les_inconnues(self, panel, config):
        horaire = reagreger(panel, "heure", config)
        pd.testing.assert_series_equal(
            horaire["donnee_suspecte"], horaire["nb_transactions"].isna(), check_names=False
        )

    def test_le_jour_entier_devient_inconnu(self, panel, config):
        assert reagreger(panel, "jour", config)["nb_transactions"].isna().all()

    def test_la_somme_n_est_jamais_faussement_basse(self, panel, config):
        """Contre-epreuve : sans propagation, l'heure vaudrait 9 au lieu de NA."""
        assert not (reagreger(panel, "heure", config)["nb_transactions"] == 9).any()


# --- 5.1 Variables temporelles -----------------------------------------------


class TestVariablesTemporelles:
    @pytest.fixture
    def df(self, config):
        return reagreger(_panel(["A"], _jours(7), lambda p, d, s: 1), "15min", config)

    def test_les_deux_formes_sont_produites(self, df, config):
        """Entier brut ET sinus/cosinus : l'arbitrage revient a l'etape 8.4."""
        resultat = temporal_features.ajouter_variables_temporelles(df, "15min", config)
        for colonne in ("creneau", "creneau_sin", "creneau_cos",
                        "jour_semaine", "jour_semaine_sin", "jour_semaine_cos"):
            assert colonne in resultat.columns

    def test_encodage_cyclique_referme_le_cycle(self, df, config):
        """Le dernier creneau doit etre proche du premier — c'est tout l'interet
        de l'encodage cyclique face a une variable ordinale."""
        resultat = temporal_features.ajouter_variables_temporelles(df, "15min", config)
        premier = resultat[resultat["creneau"] == 1].iloc[0]
        dernier = resultat[resultat["creneau"] == 96].iloc[0]
        distance = np.hypot(
            premier["creneau_sin"] - dernier["creneau_sin"],
            premier["creneau_cos"] - dernier["creneau_cos"],
        )
        assert distance < 0.1

    def test_pas_de_creneau_a_la_maille_jour(self, config):
        journalier = reagreger(_panel(["A"], _jours(7), lambda p, d, s: 1), "jour", config)
        resultat = temporal_features.ajouter_variables_temporelles(journalier, "jour", config)
        assert "creneau" not in resultat.columns
        assert "jour_semaine" in resultat.columns

    def test_position_dans_le_mois(self, df, config):
        resultat = temporal_features.ajouter_variables_temporelles(df, "15min", config)
        ligne = resultat[resultat["date"] == pd.Timestamp("2025-06-02")].iloc[0]
        assert ligne["jour_du_mois"] == 2
        assert ligne["jours_depuis_debut_mois"] == 1
        assert ligne["jours_avant_fin_mois"] == 28  # juin compte 30 jours


# --- 5.4 / 5.5 Variables calendaires et tarifaires ---------------------------


class TestRegimeTarifaire:
    @pytest.fixture
    def tarification(self):
        return pd.DataFrame({
            "produit": ["A", "A"],
            "date_debut": pd.to_datetime(["2025-06-02", "2025-06-05"]),
            "date_fin": pd.to_datetime(["2025-06-04", None]),
            "regime_tarifaire": ["frais_nuls", "frais_normaux"],
        })

    @pytest.fixture
    def df(self, config):
        return reagreger(_panel(["A", "B"], _jours(7), lambda p, d, s: 1), "jour", config)

    def test_regimes_affectes(self, df, tarification):
        resultat = calendar_features.ajouter_regime_tarifaire(df, tarification)
        a = resultat[resultat["produit"].astype(str) == "A"].set_index("date")
        assert a.loc["2025-06-03", "regime_tarifaire"] == "frais_nuls"
        assert a.loc["2025-06-06", "regime_tarifaire"] == "frais_normaux"

    def test_produits_hors_referentiel_sans_objet(self, df, tarification):
        resultat = calendar_features.ajouter_regime_tarifaire(df, tarification)
        b = resultat[resultat["produit"].astype(str) == "B"]
        assert (b["regime_tarifaire"] == "sans_objet").all()
        assert b["jours_depuis_bascule"].isna().all()

    def test_jours_depuis_bascule_repart_a_zero(self, df, tarification):
        """La bascule est une RAMPE, pas une marche : cette variable doit
        absorber la decroissance progressive."""
        resultat = calendar_features.ajouter_regime_tarifaire(df, tarification)
        a = resultat[resultat["produit"].astype(str) == "A"].set_index("date")
        assert a.loc["2025-06-02", "jours_depuis_bascule"] == 0
        assert a.loc["2025-06-04", "jours_depuis_bascule"] == 2
        assert a.loc["2025-06-05", "jours_depuis_bascule"] == 0  # nouveau regime
        assert a.loc["2025-06-08", "jours_depuis_bascule"] == 3

    def test_regime_en_cours_sans_date_de_fin(self, df, tarification):
        resultat = calendar_features.ajouter_regime_tarifaire(df, tarification)
        a = resultat[resultat["produit"].astype(str) == "A"]
        assert (a["regime_tarifaire"] != "sans_objet").all()


class TestReferentielsCalendaires:
    def test_classes_evenements_chargeables(self):
        classes = calendar_features.charger_classes_evenements()
        assert set(classes["classe"]) <= set(calendar_features.CLASSES)
        assert len(classes) >= 10

    def test_tarification_chargeable(self):
        tarification = calendar_features.charger_tarification()
        assert set(tarification["regime_tarifaire"]) <= set(calendar_features.REGIMES_TARIFAIRES)
        assert tarification["produit"].nunique() == 5

    def test_marche_verte_en_effet_nul(self):
        """Ratio mesure de 1,03 : aucun creux. MyWafacash est une application
        mobile — un ferie n'empeche personne de transacter depuis son telephone."""
        classes = calendar_features.charger_classes_evenements()
        assert classes[classes["evenement"] == "Marche Verte"]["classe"].iloc[0] == "effet_nul"

    def test_les_aids_en_effet_fort(self):
        classes = calendar_features.charger_classes_evenements()
        aids = classes[classes["evenement"].str.startswith("Aid al-")]
        assert (aids["classe"] == "effet_fort").all()

    def test_aucune_variable_ferie_indifferenciee(self):
        """Le rapport entre le ferie le plus marque et le plus neutre est de 4 :
        une variable unique melangerait ce facteur."""
        colonnes = calendar_features.colonnes_produites()
        for classe in calendar_features.CLASSES:
            assert f"ferie_{classe}" in colonnes


# --- 5.2 / 5.3 Decalages et fenetres -----------------------------------------


def _panel_features(config, produits=("A", "B"), n_jours=40, maille="jour"):
    """Panel prepare pour les tests de decalage : trie et horodate."""
    rng = np.random.default_rng(GRAINE)
    valeurs: dict = {}

    def valeur(produit, date, slot):
        cle = (produit, date)
        if cle not in valeurs:
            valeurs[cle] = int(rng.integers(1, 50))
        return valeurs[cle] if slot == 40 else 0

    df = reagreger(_panel(list(produits), _jours(n_jours), valeur), maille, config)
    df["_horodatage"] = horodatage(df, maille, config)
    df["produit"] = df["produit"].astype(str)
    return df.sort_values(["produit", "_horodatage"], kind="mergesort").reset_index(drop=True)


class TestDecalages:
    def test_decalage_par_produit(self, config):
        resultat = lag_rolling_features.ajouter_decalages(_panel_features(config), [1])
        a = resultat[resultat["produit"] == "A"].reset_index(drop=True)
        assert pd.isna(a.loc[0, "lag_1"])
        assert a.loc[1, "lag_1"] == a.loc[0, "nb_transactions"]

    def test_aucune_fuite_entre_produits(self, config):
        """Frontiere produit : la premiere ligne de B ne doit RIEN recevoir de A."""
        resultat = lag_rolling_features.ajouter_decalages(_panel_features(config), [1, 7])
        b = resultat[resultat["produit"] == "B"].reset_index(drop=True)
        assert pd.isna(b.loc[0, "lag_1"])
        assert b.loc[:6, "lag_7"].isna().all()

    def test_tri_verifie_et_non_suppose(self, config):
        melange = _panel_features(config).sample(frac=1, random_state=GRAINE)
        with pytest.raises(ValueError, match="n'est pas trie"):
            lag_rolling_features.ajouter_decalages(melange, [1])

    def test_colonnes_de_tri_absentes_levent(self, config):
        sans_horodatage = _panel_features(config).drop(columns=["_horodatage"])
        with pytest.raises(ValueError, match="Colonnes de tri absentes"):
            lag_rolling_features.ajouter_decalages(sans_horodatage, [1])


class TestFenetresGlissantes:
    def test_passe_strict(self, config):
        """La periode courante n'entre JAMAIS dans sa propre fenetre."""
        resultat = lag_rolling_features.ajouter_fenetres_glissantes(_panel_features(config), [3])
        a = resultat[resultat["produit"] == "A"].reset_index(drop=True)
        attendu = a.loc[1:3, "nb_transactions"].astype("float64").mean()
        assert a.loc[4, "moy_3"] == pytest.approx(attendu, rel=1e-5)

    def test_valeur_courante_aberrante_sans_trace(self, config):
        """Fenetre stricte (5.7.3) : une valeur courante extreme ne doit
        apparaitre dans aucune moyenne de la MEME periode."""
        df = _panel_features(config)
        cible = df[df["produit"] == "A"].index[20]
        df.loc[cible, "nb_transactions"] = 999_999

        resultat = lag_rolling_features.ajouter_fenetres_glissantes(df, [3, 7])
        assert resultat.loc[cible, "moy_3"] < 1000
        assert resultat.loc[cible, "moy_7"] < 1000

    def test_fenetre_par_produit(self, config):
        resultat = lag_rolling_features.ajouter_fenetres_glissantes(_panel_features(config), [7])
        b = resultat[resultat["produit"] == "B"].reset_index(drop=True)
        assert pd.isna(b.loc[0, "moy_7"])

    def test_meme_creneau_groupe_par_creneau(self, config):
        """La moyenne du creneau de 14 h sur 7 jours ne doit pas melanger les
        autres creneaux de la journee."""
        df = _panel_features(config, n_jours=20, maille="heure")
        resultat = lag_rolling_features.ajouter_fenetres_meme_creneau(df, [7], "heure")
        assert "moy_meme_creneau_7j" in resultat.columns
        creneau_vide = resultat[resultat["heure"] == 10]["moy_meme_creneau_7j"].dropna()
        assert (creneau_vide == 0).all()

    def test_meme_creneau_sans_objet_au_jour(self, config):
        resultat = lag_rolling_features.ajouter_fenetres_meme_creneau(
            _panel_features(config), [7], "jour"
        )
        assert not [c for c in resultat.columns if "meme_creneau" in c]


# --- 5.6 Ordre masquage puis decalages ---------------------------------------


class TestOrdreMasquagePuisDecalages:
    """Un incident masque APRES coup aurait deja propage de faux zeros dans
    toutes les variables derivees. Masque AVANT, il propage des inconnues."""

    def test_le_masque_propage_des_inconnues_pas_des_zeros(self, config):
        df = _panel_features(config, n_jours=30)
        cible = df[df["produit"] == "A"].index[10]
        df.loc[cible, "nb_transactions"] = pd.NA

        resultat = lag_rolling_features.ajouter_decalages(df, [1])
        suivante = df[df["produit"] == "A"].index[11]
        assert pd.isna(resultat.loc[suivante, "lag_1"])

    def test_un_zero_reste_un_zero_dans_les_decalages(self, config):
        """Contre-epreuve : un vrai zero se propage bien comme un zero."""
        df = _panel_features(config, n_jours=30)
        cible = df[df["produit"] == "A"].index[10]
        df.loc[cible, "nb_transactions"] = 0

        resultat = lag_rolling_features.ajouter_decalages(df, [1])
        suivante = df[df["produit"] == "A"].index[11]
        assert resultat.loc[suivante, "lag_1"] == 0

    def test_l_inconnue_ne_devient_jamais_zero_en_fenetre(self, config):
        df = _panel_features(config, n_jours=30)
        for position in df[df["produit"] == "A"].index[5:15]:
            df.loc[position, "nb_transactions"] = pd.NA

        resultat = lag_rolling_features.ajouter_fenetres_glissantes(df, [3])
        a = resultat[resultat["produit"] == "A"].reset_index(drop=True)
        assert pd.isna(a.loc[12, "moy_3"])


# --- 5.7 Anti-fuite : le test de troncature ----------------------------------


class TestTroncature:
    """LE test le plus important. Construire les variables sur la serie complete
    puis sur la meme serie tronquee a T doit donner des lignes rigoureusement
    identiques avant T. Une seule difference signifierait qu'une variable
    regarde le futur."""

    @staticmethod
    def _construire(df, config):
        resultat = temporal_features.ajouter_variables_temporelles(df, "jour", config)
        resultat = lag_rolling_features.ajouter_decalages(resultat, [1, 7])
        return lag_rolling_features.ajouter_fenetres_glissantes(resultat, [7])

    def test_les_lignes_anterieures_sont_identiques(self, config):
        complet = _panel_features(config, n_jours=60)
        coupure = pd.Timestamp("2025-06-30")
        tronque = complet[complet["date"] < coupure].copy()

        variables_completes = self._construire(complet, config)
        variables_tronquees = self._construire(tronque, config)

        avant = variables_completes[variables_completes["date"] < coupure].reset_index(drop=True)
        colonnes = [c for c in variables_tronquees.columns if c != "_horodatage"]

        pd.testing.assert_frame_equal(
            avant[colonnes],
            variables_tronquees[colonnes].reset_index(drop=True),
            check_dtype=False,
        )

    def test_la_troncature_ne_perd_aucune_ligne_anterieure(self, config):
        complet = _panel_features(config, n_jours=60)
        coupure = pd.Timestamp("2025-06-30")
        variables = self._construire(complet, config)
        tronque = self._construire(complet[complet["date"] < coupure].copy(), config)
        assert len(variables[variables["date"] < coupure]) == len(tronque)
