"""Tests des outils d'exploration (src/eda/).

Sur panels synthetiques uniquement : aucun test ne lit
`data/processed/panel_15min.parquet` ni, a plus forte raison, `data/raw/`.

Deux garanties sont verrouillees ici :

* le contrat zero/NaN survit a toutes les agregations — un `pd.NA` ne devient
  jamais un zero, et un zero ne devient jamais un `pd.NA` ;
* le garde-fou de rarete de la detection de batch — sans lui, tout produit a
  une transaction par jour serait faussement etiquete `batch`.
"""

import numpy as np
import pandas as pd
import pytest

from src.config_loader import load_config
from src.eda import chargement, descriptifs, profils, regimes


@pytest.fixture(scope="module")
def config() -> dict:
    return load_config()


def _panel(lignes: list[dict]) -> pd.DataFrame:
    """Construit un panel au contrat de donnees a partir de lignes explicites."""
    panel = pd.DataFrame(lignes)
    panel["produit"] = panel["produit"].astype("category")
    panel["date"] = pd.to_datetime(panel["date"])
    panel["slot"] = panel["slot"].astype("int16")
    panel["nb_transactions"] = panel["nb_transactions"].astype("Int32")
    panel["heure"] = ((panel["slot"] - 1) * 15 // 60).astype("int8")
    panel["jour_semaine"] = panel["date"].dt.dayofweek.astype("int8")
    panel["est_weekend"] = panel["jour_semaine"] >= 5
    if "donnee_suspecte" not in panel.columns:
        panel["donnee_suspecte"] = panel["nb_transactions"].isna()
    return panel


def _grille(produit: str, dates: list[str], valeurs_par_slot) -> list[dict]:
    """Genere une grille complete 96 creneaux pour un produit."""
    return [
        {"produit": produit, "date": date, "slot": slot,
         "nb_transactions": valeurs_par_slot(date, slot)}
        for date in dates
        for slot in range(1, 97)
    ]


class TestChargerPanel:
    def test_colonnes_temporelles_derivees(self, config, tmp_path):
        panel = _panel(_grille("A", ["2025-06-09"], lambda d, s: s % 3))  # lundi
        chemin = tmp_path / "panel.parquet"
        panel.drop(columns=["heure", "jour_semaine", "est_weekend"]).to_parquet(chemin)

        charge = chargement.charger_panel(config, chemin=chemin)

        assert charge.loc[charge["slot"] == 1, "heure"].iloc[0] == 0
        assert charge.loc[charge["slot"] == 5, "heure"].iloc[0] == 1
        assert charge.loc[charge["slot"] == 96, "heure"].iloc[0] == 23
        assert charge["jour_semaine"].iloc[0] == 0  # lundi
        assert not charge["est_weekend"].any()

    def test_weekend_correctement_identifie(self, config, tmp_path):
        panel = _panel(_grille("A", ["2025-06-14", "2025-06-15"], lambda d, s: 1))
        chemin = tmp_path / "panel.parquet"
        panel.drop(columns=["heure", "jour_semaine", "est_weekend"]).to_parquet(chemin)

        charge = chargement.charger_panel(config, chemin=chemin)
        assert charge["est_weekend"].all()  # samedi et dimanche

    def test_dtype_non_nullable_leve(self, config, tmp_path):
        """Un int32 numpy ne peut pas porter pd.NA : il confondrait un creneau
        inconnu avec un creneau vide. Le chargement doit le refuser."""
        panel = _panel(_grille("A", ["2025-06-09"], lambda d, s: 1))
        panel["nb_transactions"] = panel["nb_transactions"].astype("int32")
        chemin = tmp_path / "panel.parquet"
        panel.to_parquet(chemin)

        with pytest.raises(ValueError, match="Contrat de donnees rompu"):
            chargement.charger_panel(config, chemin=chemin)

    def test_fichier_absent_leve(self, config, tmp_path):
        with pytest.raises(FileNotFoundError, match="Panel introuvable"):
            chargement.charger_panel(config, chemin=tmp_path / "absent.parquet")


class TestJourneesBascule:
    def test_les_quatre_journees_sont_retirees(self, config):
        dates = [*config["eda"]["journees_bascule_horaire"], "2025-06-09"]
        panel = _panel(_grille("A", dates, lambda d, s: 1))

        filtre, rapport = chargement.exclure_journees_bascule(panel, config)

        assert filtre["date"].nunique() == 1
        assert rapport["lignes_exclues"] == 4 * 96
        assert rapport["transactions_exclues"] == 4 * 96
        assert len(rapport["dates_exclues"]) == 4

    def test_journees_normales_intactes(self, config):
        panel = _panel(_grille("A", ["2025-06-09", "2025-06-10"], lambda d, s: 2))
        filtre, rapport = chargement.exclure_journees_bascule(panel, config)

        assert len(filtre) == len(panel)
        assert rapport["lignes_exclues"] == 0


class TestPropagationDesValeursInconnues:
    """Le point le plus sensible : une agregation ne doit jamais transformer un
    `pd.NA` en zero. Une heure dont un seul creneau est inconnu est inconnue."""

    @pytest.fixture
    def panel_avec_na(self) -> pd.DataFrame:
        def valeur(date, slot):
            if slot == 1:
                return pd.NA          # 1er creneau de l'heure 0 : inconnu
            return 0 if slot > 8 else 5
        return _panel(_grille("A", ["2025-06-09"], valeur))

    def test_rapport_valeurs_inconnues(self, panel_avec_na):
        rapport = chargement.rapport_valeurs_inconnues(panel_avec_na)
        assert rapport["creneaux_inconnus"] == 1
        assert rapport["produits_touches"] == 1

    def test_une_heure_partiellement_inconnue_est_inconnue(self, panel_avec_na):
        horaire = chargement.agreger_par_heure(panel_avec_na)
        heure_0 = horaire[horaire["heure"] == 0]["nb_transactions"].iloc[0]
        assert pd.isna(heure_0)

    def test_les_heures_saines_restent_chiffrees(self, panel_avec_na):
        horaire = chargement.agreger_par_heure(panel_avec_na)
        heure_1 = horaire[horaire["heure"] == 1]["nb_transactions"].iloc[0]
        assert heure_1 == 20  # slots 5 a 8, tous a 5

    def test_une_heure_vide_reste_un_zero_pas_un_na(self, panel_avec_na):
        """Contre-epreuve : l'absence d'activite n'est pas de l'inconnu."""
        horaire = chargement.agreger_par_heure(panel_avec_na)
        heure_5 = horaire[horaire["heure"] == 5]["nb_transactions"].iloc[0]
        assert heure_5 == 0
        assert not pd.isna(heure_5)

    def test_le_jour_entier_devient_inconnu(self, panel_avec_na):
        journalier = chargement.agreger_par_jour(panel_avec_na)
        assert pd.isna(journalier["nb_transactions"].iloc[0])

    def test_sparsite_exclut_les_na_du_denominateur(self, panel_avec_na):
        """7 creneaux actifs sur 95 OBSERVES (et non sur 96)."""
        sparsite = descriptifs.sparsite_par_produit(panel_avec_na)
        assert sparsite["observes_15min"].iloc[0] == 95
        assert sparsite["part_non_nuls_15min"].iloc[0] == pytest.approx(100 * 7 / 95, abs=1e-3)


class TestSparsite:
    def test_trois_granularites_coherentes(self):
        # Un creneau actif par heure : 25 % a 15 min, 100 % a l'heure et au jour.
        panel = _panel(_grille("A", ["2025-06-09"], lambda d, s: 1 if s % 4 == 1 else 0))
        sparsite = descriptifs.sparsite_par_produit(panel)

        assert sparsite["part_non_nuls_15min"].iloc[0] == pytest.approx(25.0)
        assert sparsite["part_non_nuls_heure"].iloc[0] == pytest.approx(100.0)
        assert sparsite["part_non_nuls_jour"].iloc[0] == pytest.approx(100.0)

    def test_produit_totalement_vide(self):
        panel = _panel(_grille("A", ["2025-06-09"], lambda d, s: 0))
        sparsite = descriptifs.sparsite_par_produit(panel)
        assert sparsite["part_non_nuls_15min"].iloc[0] == 0.0
        assert sparsite["part_non_nuls_jour"].iloc[0] == 0.0


class TestDistribution:
    def test_ratio_variance_moyenne_sur_serie_constante(self):
        """Variance nulle : ratio nul, jamais une division par zero non geree."""
        panel = _panel(_grille("A", ["2025-06-09"], lambda d, s: 4))
        distribution = descriptifs.distribution_par_produit(panel)
        assert distribution["moyenne"].iloc[0] == 4.0
        assert distribution["ratio_variance_moyenne"].iloc[0] == 0.0

    def test_moyenne_si_actif_superieure_a_la_moyenne_globale(self):
        """Signature de l'intermittence : les zeros ecrasent la moyenne globale."""
        panel = _panel(_grille("A", ["2025-06-09"], lambda d, s: 10 if s <= 10 else 0))
        distribution = descriptifs.distribution_par_produit(panel)
        assert distribution["moyenne_si_actif"].iloc[0] == 10.0
        assert distribution["moyenne"].iloc[0] < distribution["moyenne_si_actif"].iloc[0]

    def test_volume_total_conserve(self):
        panel = _panel(_grille("A", ["2025-06-09"], lambda d, s: 3))
        distribution = descriptifs.distribution_par_produit(panel)
        assert distribution["volume_total"].iloc[0] == 96 * 3


class TestCycleDeVie:
    def test_produit_actif(self, config):
        dates = pd.date_range("2025-01-01", periods=200, freq="D").strftime("%Y-%m-%d").tolist()
        panel = _panel(_grille("A", dates, lambda d, s: 1 if s == 40 else 0))
        cycle = descriptifs.cycle_de_vie_par_produit(panel, config)
        assert cycle["statut_cycle_de_vie"].iloc[0] == "actif"
        assert cycle["nb_jours_actifs"].iloc[0] == 200

    def test_produit_eteint(self, config):
        dates = pd.date_range("2025-01-01", periods=200, freq="D")
        limite = dates[100]
        panel = _panel(
            _grille(
                "A",
                dates.strftime("%Y-%m-%d").tolist(),
                lambda d, s: 1 if (s == 40 and pd.Timestamp(d) <= limite) else 0,
            )
        )
        cycle = descriptifs.cycle_de_vie_par_produit(panel, config)
        assert cycle["statut_cycle_de_vie"].iloc[0] == "eteint"

    def test_produit_naissant(self, config):
        dates = pd.date_range("2025-01-01", periods=200, freq="D")
        debut = dates[120]
        panel = _panel(
            _grille(
                "A",
                dates.strftime("%Y-%m-%d").tolist(),
                lambda d, s: 1 if (s == 40 and pd.Timestamp(d) >= debut) else 0,
            )
        )
        cycle = descriptifs.cycle_de_vie_par_produit(panel, config)
        assert cycle["statut_cycle_de_vie"].iloc[0] == "naissant"


class TestDetectionBatch:
    """Le resultat le plus important de la session 4a."""

    @staticmethod
    def _dates(n: int = 120) -> list[str]:
        return pd.date_range("2025-01-01", periods=n, freq="D").strftime("%Y-%m-%d").tolist()

    def test_batch_detecte(self, config):
        """Tout le volume sur un creneau fixe, chaque jour : c'est un batch."""
        panel = _panel(_grille("BATCH", self._dates(), lambda d, s: 500 if s == 17 else 0))
        indicateurs = regimes.indicateurs_batch(panel)
        classe = regimes.classer_regime(indicateurs, config)

        assert classe["part_volume_pic_mediane"].iloc[0] == 1.0
        assert classe["creneaux_actifs_mediane"].iloc[0] == 1.0
        assert classe["regularite_pic"].iloc[0] == 1.0
        assert classe["slot_pic_modal"].iloc[0] == 17
        assert classe["regime"].iloc[0] == "batch"

    def test_produit_continu_detecte(self, config):
        rng = np.random.default_rng(42)
        volumes = {}

        def valeur(date, slot):
            if not 30 <= slot <= 80:
                return 0
            volumes.setdefault((date, slot), int(rng.integers(5, 30)))
            return volumes[(date, slot)]

        panel = _panel(_grille("CONTINU", self._dates(), valeur))
        classe = regimes.classer_regime(regimes.indicateurs_batch(panel), config)

        assert classe["creneaux_actifs_mediane"].iloc[0] >= 10
        assert classe["part_volume_pic_mediane"].iloc[0] < 0.4
        assert classe["regime"].iloc[0] == "continu"

    def test_garde_fou_de_rarete(self, config):
        """LE test qui compte : un produit a une transaction par jour a
        mecaniquement 100 % de son volume sur un creneau unique. C'est de la
        RARETE, pas du batch. Sans ce garde-fou, la quasi-totalite des petits
        produits serait faussement etiquetee."""
        rng = np.random.default_rng(7)
        creneaux = {d: int(rng.integers(1, 97)) for d in self._dates()}
        panel = _panel(
            _grille("RARE", self._dates(), lambda d, s: 1 if s == creneaux[d] else 0)
        )

        classe = regimes.classer_regime(regimes.indicateurs_batch(panel), config)

        assert classe["part_volume_pic_mediane"].iloc[0] == 1.0  # signature trompeuse
        assert classe["creneaux_actifs_mediane"].iloc[0] == 1.0  # idem
        assert classe["regime"].iloc[0] == "indetermine"  # ... mais pas batch

    def test_batch_mensuel_detecte_malgre_peu_de_jours(self, config):
        """Un batch mensuel n'a qu'une quinzaine de journees actives : le test
        de batch doit passer AVANT le controle du nombre de journees."""
        dates = pd.date_range("2025-01-01", periods=450, freq="D")
        actives = set(dates[::30].strftime("%Y-%m-%d"))
        panel = _panel(
            _grille(
                "MENSUEL",
                dates.strftime("%Y-%m-%d").tolist(),
                lambda d, s: 200 if (s == 42 and d in actives) else 0,
            )
        )

        classe = regimes.classer_regime(regimes.indicateurs_batch(panel), config)

        assert classe["nb_jours_actifs"].iloc[0] < config["eda"]["regimes"][
            "jours_actifs_min_pour_classer"
        ]
        assert classe["regime"].iloc[0] == "batch"

    def test_heure_du_pic_derivee_du_slot(self, config):
        panel = _panel(_grille("BATCH", self._dates(), lambda d, s: 500 if s == 42 else 0))
        indicateurs = regimes.indicateurs_batch(panel)
        assert indicateurs["heure_pic_modale"].iloc[0] == 10  # slot 42 -> 10h15


class TestClassementPrevisibilite:
    def test_un_batch_est_exclu_quelle_que_soit_sa_densite(self, config):
        synthese = pd.DataFrame(
            [{"produit": "B", "regime": "batch", "nb_jours_actifs": 500,
              "part_jours_actifs_pct": 99.0, "part_non_nuls_15min": 95.0,
              "part_non_nuls_heure": 99.0}]
        )
        classe = regimes.classer_previsibilite(synthese, config)
        assert classe["regime_previsibilite"].iloc[0] == "batch_a_exclure"

    @pytest.mark.parametrize(
        ("part_15min", "part_heure", "attendu"),
        [
            (95.0, 99.0, "previsible_15min"),
            (5.0, 60.0, "previsible_horaire"),
            (1.0, 5.0, "previsible_journalier"),
        ],
    )
    def test_granularite_selon_la_densite(self, config, part_15min, part_heure, attendu):
        synthese = pd.DataFrame(
            [{"produit": "P", "regime": "continu", "nb_jours_actifs": 500,
              "part_jours_actifs_pct": 99.0, "part_non_nuls_15min": part_15min,
              "part_non_nuls_heure": part_heure}]
        )
        classe = regimes.classer_previsibilite(synthese, config)
        assert classe["regime_previsibilite"].iloc[0] == attendu

    def test_historique_trop_maigre_est_non_previsible(self, config):
        synthese = pd.DataFrame(
            [{"produit": "P", "regime": "continu", "nb_jours_actifs": 10,
              "part_jours_actifs_pct": 2.0, "part_non_nuls_15min": 99.0,
              "part_non_nuls_heure": 99.0}]
        )
        classe = regimes.classer_previsibilite(synthese, config)
        assert classe["regime_previsibilite"].iloc[0] == "non_previsible"


class TestProfils:
    def test_matrice_normalisee_somme_a_un(self):
        panel = _panel(_grille("A", ["2025-06-09", "2025-06-14"], lambda d, s: s % 5))
        matrices = profils.matrice_heure_jour_semaine(panel, normaliser=True)
        assert matrices["A"].to_numpy().sum() == pytest.approx(1.0)

    def test_matrice_a_la_bonne_forme(self):
        panel = _panel(_grille("A", ["2025-06-09"], lambda d, s: 1))
        matrices = profils.matrice_heure_jour_semaine(panel)
        assert matrices["A"].shape == (7, 24)

    def test_profils_identiques_se_regroupent(self):
        """Deux produits au profil identique doivent tomber dans le meme groupe :
        c'est la propriete minimale attendue de la CAH."""
        def jumeau(date, slot):
            return 10 if 40 <= slot <= 60 else 0

        def different(date, slot):
            return 10 if slot <= 8 else 0

        dates = ["2025-06-09", "2025-06-10", "2025-06-11"]
        panel = _panel(
            _grille("JUMEAU_1", dates, jumeau)
            + _grille("JUMEAU_2", dates, jumeau)
            + _grille("AUTRE", dates, different)
        )
        matrices = profils.matrice_heure_jour_semaine(panel)
        appartenance, _ = profils.classification_profils(
            profils.matrice_des_profils(matrices), nb_groupes=2
        )

        assert appartenance["JUMEAU_1"] == appartenance["JUMEAU_2"]
        assert appartenance["AUTRE"] != appartenance["JUMEAU_1"]

    def test_produits_sans_activite_ecartes_de_la_cah(self):
        dates = ["2025-06-09", "2025-06-10"]
        panel = _panel(
            _grille("ACTIF_1", dates, lambda d, s: 5 if s < 40 else 0)
            + _grille("ACTIF_2", dates, lambda d, s: 5 if s > 60 else 0)
            + _grille("VIDE", dates, lambda d, s: 0)
        )
        matrices = profils.matrice_heure_jour_semaine(panel)
        appartenance, _ = profils.classification_profils(
            profils.matrice_des_profils(matrices), nb_groupes=2
        )
        assert "VIDE" not in appartenance.index
        assert len(appartenance) == 2

    def test_profil_journalier_distingue_semaine_et_weekend(self):
        panel = _panel(
            _grille("A", ["2025-06-09", "2025-06-14"], lambda d, s: 10 if s == 40 else 0)
        )
        profil = profils.profil_journalier(panel, par_type_de_jour=True)
        assert set(profil["est_weekend"]) == {True, False}
        assert len(profil) == 2 * 96
