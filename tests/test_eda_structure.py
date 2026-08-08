"""Tests des outils de structure temporelle (session EDA 4b).

Couvre `src/eda/decomposition.py`, `stationnarite.py`, `autocorrelation.py` et
`correlations.py`, ainsi que les ajouts a `chargement.py` (creneaux de bascule,
series a la maille, comblement pour statsmodels).

Methode : series SYNTHETIQUES a proprietes connues — un AR(1) de coefficient
connu, une tendance de pente connue, un decalage de valeur connue. Un test qui
se contenterait de verifier qu'une fonction « renvoie quelque chose » ne
prouverait rien sur la justesse du calcul.

Aucun test ne lit `data/processed/` ni `data/raw/`.
"""

import numpy as np
import pandas as pd
import pytest

from src.config_loader import load_config
from src.eda import (
    autocorrelation,
    chargement,
    correlations,
    decomposition,
    stationnarite,
)

GRAINE = 42


@pytest.fixture(scope="module")
def config() -> dict:
    return load_config()


def _panel(lignes: list[dict]) -> pd.DataFrame:
    panel = pd.DataFrame(lignes)
    panel["produit"] = panel["produit"].astype("category")
    panel["date"] = pd.to_datetime(panel["date"])
    panel["slot"] = panel["slot"].astype("int16")
    panel["nb_transactions"] = panel["nb_transactions"].astype("Int32")
    panel["heure"] = ((panel["slot"] - 1) * 15 // 60).astype("int8")
    panel["jour_semaine"] = panel["date"].dt.dayofweek.astype("int8")
    panel["est_weekend"] = panel["jour_semaine"] >= 5
    panel["donnee_suspecte"] = panel["nb_transactions"].isna()
    return panel


def _grille(produits: list[str], dates: list[str], valeur) -> pd.DataFrame:
    return _panel(
        [
            {"produit": p, "date": d, "slot": s, "nb_transactions": valeur(p, d, s)}
            for p in produits
            for d in dates
            for s in range(1, 97)
        ]
    )


class TestCreneauxBascule:
    def test_creneaux_derives_de_la_grille(self, config):
        """02h00-03h00 avec 96 creneaux de 15 min = creneaux 9 a 12."""
        assert chargement.creneaux_bascule(config) == [9, 10, 11, 12]

    def test_derivation_robuste_a_une_autre_granularite(self):
        """Avec 24 creneaux d'une heure, la tranche 02h-03h est le creneau 3."""
        config_horaire = {"grille": {"slots_par_jour": 24}}
        assert chargement.creneaux_bascule(config_horaire) == [3]

    def test_seize_creneaux_neutralises_par_produit(self, config):
        dates = [*config["eda"]["journees_bascule_horaire"], "2025-06-09"]
        panel = _grille(["A", "B"], dates, lambda p, d, s: 5)

        _, rapport = chargement.exclure_creneaux_bascule(panel, config)

        assert rapport["creneaux_distincts"] == 16  # 4 creneaux x 4 transitions
        assert rapport["cellules_neutralisees"] == 16 * 2  # x 2 produits
        assert rapport["transactions_perdues"] == 16 * 2 * 5

    def test_journees_conservees_entieres(self, config):
        """Difference cle avec la session 4a : on ne coupe plus la serie en cinq
        morceaux, on neutralise 16 points."""
        dates = [*config["eda"]["journees_bascule_horaire"], "2025-06-09"]
        panel = _grille(["A"], dates, lambda p, d, s: 5)

        filtre, _ = chargement.exclure_creneaux_bascule(panel, config)

        assert len(filtre) == len(panel)
        assert filtre["date"].nunique() == 5

    def test_valeurs_a_na_et_jamais_a_zero(self, config):
        dates = [config["eda"]["journees_bascule_horaire"][0]]
        panel = _grille(["A"], dates, lambda p, d, s: 5)

        filtre, _ = chargement.exclure_creneaux_bascule(panel, config)
        vises = filtre[filtre["slot"].isin([9, 10, 11, 12])]

        assert vises["nb_transactions"].isna().all()
        assert not (vises["nb_transactions"] == 0).any()
        assert vises["donnee_suspecte"].all()

    def test_creneaux_voisins_intacts(self, config):
        dates = [config["eda"]["journees_bascule_horaire"][0]]
        panel = _grille(["A"], dates, lambda p, d, s: 5)

        filtre, _ = chargement.exclure_creneaux_bascule(panel, config)
        voisins = filtre[filtre["slot"].isin([8, 13])]

        assert (voisins["nb_transactions"] == 5).all()

    def test_verification_empirique_detecte_l_heure_absente(self, config):
        """Sur une journee de printemps, les creneaux 9-12 sont a zero pour tous
        les produits : c'est ce que la verification doit constater."""
        date = "2025-04-06"
        panel = _grille(["A", "B"], [date], lambda p, d, s: 0 if 9 <= s <= 12 else 7)

        rapport = chargement.verifier_creneaux_bascule(panel, config)

        assert rapport[date]["heure_absente"] is True
        assert rapport[date]["volume_creneaux_bascule"] == 0
        assert rapport[date]["volume_creneaux_voisins"] > 0


class TestSerieALaMaille:
    @pytest.fixture
    def panel(self) -> pd.DataFrame:
        dates = pd.date_range("2025-06-09", periods=7, freq="D").strftime("%Y-%m-%d").tolist()
        return _grille(["A"], dates, lambda p, d, s: s % 4)

    @pytest.mark.parametrize(
        ("maille", "points", "pas"),
        [
            ("15min", 7 * 96, pd.Timedelta(minutes=15)),
            ("heure", 7 * 24, pd.Timedelta(hours=1)),
            ("jour", 7, pd.Timedelta(days=1)),
        ],
    )
    def test_longueur_et_frequence(self, panel, maille, points, pas):
        serie = chargement.serie_produit(panel, "A", maille)
        assert len(serie) == points
        assert pd.tseries.frequencies.to_offset(serie.index.freq).nanos == pas.value

    def test_index_strictement_regulier(self, panel):
        """MSTL, acf et pacf exigent un index sans trou."""
        serie = chargement.serie_produit(panel, "A", "15min")
        assert serie.index.freq is not None
        assert (serie.index.to_series().diff().dropna() == pd.Timedelta(minutes=15)).all()

    def test_conservation_du_volume_entre_mailles(self, panel):
        total = sum(
            chargement.serie_produit(panel, "A", m).sum() for m in ("15min",)
        )
        assert chargement.serie_produit(panel, "A", "heure").sum() == total
        assert chargement.serie_produit(panel, "A", "jour").sum() == total

    def test_produit_absent_leve(self, panel):
        with pytest.raises(ValueError, match="Produit absent"):
            chargement.serie_produit(panel, "INEXISTANT", "jour")

    def test_maille_inconnue_leve(self, panel):
        with pytest.raises(ValueError, match="Maille inconnue"):
            chargement.serie_produit(panel, "A", "semaine")


class TestComblement:
    def test_rapport_de_comblement(self):
        serie = pd.Series(
            [1.0, np.nan, 3.0, 4.0],
            index=pd.date_range("2025-01-01", periods=4, freq="D"),
        )
        comblee, rapport = chargement.combler_pour_statsmodels(serie)

        assert rapport["points_combles"] == 1
        assert rapport["part_pct"] == 25.0
        assert not comblee.isna().any()

    def test_interpolation_lineaire_prend_la_moyenne_des_voisins(self):
        serie = pd.Series(
            [10.0, np.nan, 30.0],
            index=pd.date_range("2025-01-01", periods=3, freq="D"),
        )
        comblee, _ = chargement.combler_pour_statsmodels(serie)
        assert comblee.iloc[1] == 20.0

    def test_le_comblement_ne_pose_jamais_de_zero_arbitraire(self):
        """Un zero affirmerait une absence d'activite ; la valeur est inconnue."""
        serie = pd.Series(
            [8.0, np.nan, 8.0],
            index=pd.date_range("2025-01-01", periods=3, freq="D"),
        )
        comblee, _ = chargement.combler_pour_statsmodels(serie)
        assert comblee.iloc[1] == 8.0

    def test_serie_sans_manquant_inchangee(self):
        serie = pd.Series(
            [1.0, 2.0, 3.0], index=pd.date_range("2025-01-01", periods=3, freq="D")
        )
        comblee, rapport = chargement.combler_pour_statsmodels(serie)
        assert rapport["points_combles"] == 0
        pd.testing.assert_series_equal(comblee, serie)

    def test_methode_inconnue_leve(self):
        serie = pd.Series(
            [1.0, np.nan], index=pd.date_range("2025-01-01", periods=2, freq="D")
        )
        with pytest.raises(ValueError, match="Methode de comblement inconnue"):
            chargement.combler_pour_statsmodels(serie, methode="magique")


class TestDecomposition:
    @staticmethod
    def _serie_saisonniere(n: int = 24 * 60, periode: int = 24, amplitude: float = 10.0):
        """Cycle sinusoidal de periode connue + tendance lineaire + bruit faible."""
        rng = np.random.default_rng(GRAINE)
        t = np.arange(n)
        valeurs = (
            50.0
            + 0.01 * t
            + amplitude * np.sin(2 * np.pi * t / periode)
            + rng.normal(0, 0.5, n)
        )
        return pd.Series(valeurs, index=pd.date_range("2025-01-01", periods=n, freq="h"))

    def test_saisonnalite_connue_est_detectee(self):
        resultat = decomposition.decomposer(self._serie_saisonniere(), periodes=(24,))
        assert resultat["mesures"]["force_saison_24"] > 0.95

    def test_tendance_connue_est_detectee(self):
        resultat = decomposition.decomposer(self._serie_saisonniere(), periodes=(24,))
        assert resultat["mesures"]["force_tendance"] > 0.9

    def test_serie_sans_saisonnalite_donne_une_force_faible(self):
        rng = np.random.default_rng(GRAINE)
        bruit = pd.Series(
            rng.normal(50, 5, 24 * 60),
            index=pd.date_range("2025-01-01", periods=24 * 60, freq="h"),
        )
        resultat = decomposition.decomposer(bruit, periodes=(24,))
        assert resultat["mesures"]["force_saison_24"] < 0.35

    def test_periode_trop_longue_est_ignoree(self):
        serie = self._serie_saisonniere(n=200)
        resultat = decomposition.decomposer(serie, periodes=(24, 5000))
        assert 5000 in resultat["mesures"]["periodes_ignorees"]
        assert resultat["mesures"]["periodes"] == [24]

    def test_valeurs_manquantes_levent(self):
        serie = self._serie_saisonniere(n=200)
        serie.iloc[10] = np.nan
        with pytest.raises(ValueError, match="valeur\\(s\\) manquante\\(s\\)"):
            decomposition.decomposer(serie, periodes=(24,))

    def test_aucune_periode_exploitable_leve(self):
        serie = self._serie_saisonniere(n=30)
        with pytest.raises(ValueError, match="Aucune periode exploitable"):
            decomposition.decomposer(serie, periodes=(500,))

    def test_composantes_renvoyees(self):
        resultat = decomposition.decomposer(self._serie_saisonniere(n=500), periodes=(24,))
        assert set(resultat) >= {"mesures", "observed", "trend", "seasonal", "resid"}
        assert len(resultat["resid"]) == 500


class TestStationnarite:
    def test_bruit_blanc_declare_stationnaire(self):
        rng = np.random.default_rng(GRAINE)
        serie = pd.Series(rng.normal(0, 1, 500))
        resultat = stationnarite.tester_stationnarite(serie, nom="bruit")
        assert resultat["adf_p"] < 0.05

    def test_marche_aleatoire_non_stationnaire_selon_adf(self):
        rng = np.random.default_rng(GRAINE)
        serie = pd.Series(np.cumsum(rng.normal(0, 1, 500)))
        resultat = stationnarite.tester_stationnarite(serie, nom="marche")
        assert resultat["adf_p"] > 0.05

    def test_serie_constante_non_testable(self):
        resultat = stationnarite.tester_stationnarite(pd.Series([3.0] * 100))
        assert resultat["verdict"] == "non testable"

    def test_serie_trop_courte_non_testable(self):
        resultat = stationnarite.tester_stationnarite(pd.Series([1.0, 2.0, 3.0]))
        assert resultat["verdict"] == "non testable"


class TestDerive:
    @staticmethod
    def _tendance(pente: float, n: int = 400, niveau: float = 100.0):
        rng = np.random.default_rng(GRAINE)
        valeurs = niveau + pente * np.arange(n) + rng.normal(0, 1, n)
        return pd.Series(valeurs, index=pd.date_range("2025-01-01", periods=n, freq="D"))

    def test_pente_connue_est_retrouvee(self):
        resultat = stationnarite.derive_de_niveau(self._tendance(0.5))
        assert resultat["pente_par_jour"] == pytest.approx(0.5, abs=0.05)

    def test_serie_plate_declaree_stable(self):
        resultat = stationnarite.derive_de_niveau(self._tendance(0.0))
        assert resultat["verdict_derive"] == "stable"

    def test_croissance_forte_detectee(self):
        resultat = stationnarite.derive_de_niveau(self._tendance(1.0, niveau=100.0))
        assert resultat["verdict_derive"] == "croissance forte"
        assert resultat["derive_pct_par_mois"] > 5

    def test_declin_detecte(self):
        resultat = stationnarite.derive_de_niveau(self._tendance(-1.0, niveau=500.0))
        assert "declin" in resultat["verdict_derive"]

    def test_robustesse_aux_valeurs_extremes(self):
        """Theil-Sen doit ignorer quelques journees de batch qui feraient
        basculer une regression par moindres carres."""
        serie = self._tendance(0.0)
        serie.iloc[[10, 50, 300]] = 100000.0
        resultat = stationnarite.derive_de_niveau(serie)
        assert abs(resultat["pente_par_jour"]) < 0.1

    def test_historique_trop_court(self):
        serie = self._tendance(0.5, n=10)
        resultat = stationnarite.derive_de_niveau(serie)
        assert resultat["verdict_derive"] == "historique trop court"


class TestRuptures:
    def test_saut_de_niveau_durable_detecte(self):
        valeurs = np.r_[np.full(120, 10.0), np.full(120, 100.0)]
        serie = pd.Series(valeurs, index=pd.date_range("2025-01-01", periods=240, freq="D"))
        ruptures = stationnarite.detecter_ruptures(serie)
        assert len(ruptures) >= 1
        assert ruptures["rapport"].iloc[0] == pytest.approx(10.0, rel=0.2)

    def test_pic_isole_non_signale(self):
        """Une seule journee anormale n'est pas une rupture de niveau."""
        serie = pd.Series(
            np.full(240, 10.0), index=pd.date_range("2025-01-01", periods=240, freq="D")
        )
        serie.iloc[120] = 5000.0
        assert len(stationnarite.detecter_ruptures(serie)) == 0

    def test_serie_stable_sans_rupture(self):
        rng = np.random.default_rng(GRAINE)
        serie = pd.Series(
            rng.normal(100, 5, 240), index=pd.date_range("2025-01-01", periods=240, freq="D")
        )
        assert len(stationnarite.detecter_ruptures(serie)) == 0


class TestMonteeEnCharge:
    def test_montee_detectee(self):
        valeurs = np.r_[np.zeros(100), np.linspace(0, 50, 200)]
        serie = pd.Series(valeurs, index=pd.date_range("2025-01-01", periods=300, freq="D"))
        resultat = stationnarite.montee_en_charge(serie)
        assert resultat["verdict_montee"] == "montee en charge nette"
        assert resultat["facteur_croissance"] > 2

    def test_extinction_detectee(self):
        valeurs = np.r_[np.full(150, 20.0), np.zeros(150)]
        serie = pd.Series(valeurs, index=pd.date_range("2025-01-01", periods=300, freq="D"))
        assert stationnarite.montee_en_charge(serie)["verdict_montee"] == "extinction"

    def test_fenetre_de_60_jours_ne_rate_pas_un_batch_mensuel(self):
        """Un produit a cadence mensuelle peut n'avoir aucune ecriture dans une
        fenetre de 30 jours mal placee : la mesure conclurait a tort a une
        extinction. La fenetre de 60 jours garantit au moins une occurrence."""
        valeurs = np.zeros(300)
        valeurs[::30] = 100.0  # une ecriture tous les 30 jours
        index = pd.date_range("2025-01-01", periods=300, freq="D")
        serie = pd.Series(valeurs, index=index)

        resultat = stationnarite.montee_en_charge(serie, fenetre_comparaison=60)

        assert resultat["verdict_montee"] == "niveau stable"
        assert resultat["volume_moyen_final"] > 0

    def test_produit_sans_activite(self):
        serie = pd.Series(
            np.zeros(100), index=pd.date_range("2025-01-01", periods=100, freq="D")
        )
        assert stationnarite.montee_en_charge(serie)["verdict_montee"] == "aucune activite"


class TestAutocorrelation:
    @staticmethod
    def _ar1(phi: float = 0.7, n: int = 2000):
        rng = np.random.default_rng(GRAINE)
        bruit = rng.normal(0, 1, n)
        valeurs = np.zeros(n)
        for i in range(1, n):
            valeurs[i] = phi * valeurs[i - 1] + bruit[i]
        return pd.Series(valeurs, index=pd.date_range("2025-01-01", periods=n, freq="h"))

    def test_acf_d_un_ar1_decroit_geometriquement(self):
        table = autocorrelation.autocorrelations(self._ar1(0.7), nlags=5)
        assert table.loc[1, "acf"] == pytest.approx(0.7, abs=0.06)
        assert table.loc[2, "acf"] == pytest.approx(0.49, abs=0.08)

    def test_pacf_d_un_ar1_se_coupe_apres_le_premier_decalage(self):
        """Signature d'un AR(1) : PACF significative au decalage 1, nulle ensuite."""
        table = autocorrelation.autocorrelations(self._ar1(0.7), nlags=5)
        assert table.loc[1, "pacf_significatif"]
        assert not table.loc[3, "pacf_significatif"]

    def test_decalage_zero_vaut_un(self):
        table = autocorrelation.autocorrelations(self._ar1(), nlags=5)
        assert table.loc[0, "acf"] == pytest.approx(1.0)

    def test_valeurs_manquantes_levent(self):
        serie = self._ar1(n=100)
        serie.iloc[5] = np.nan
        with pytest.raises(ValueError, match="valeurs manquantes"):
            autocorrelation.autocorrelations(serie, nlags=5)

    def test_extraction_aux_decalages_prioritaires(self):
        table = autocorrelation.autocorrelations(self._ar1(), nlags=10)
        valeurs = autocorrelation.valeurs_aux_decalages(table, {1: "t-1", 2: "t-2"})
        assert list(valeurs["decalage"]) == [1, 2]
        assert list(valeurs["libelle"]) == ["t-1", "t-2"]

    def test_decalage_hors_portee_signale(self):
        table = autocorrelation.autocorrelations(self._ar1(), nlags=5)
        valeurs = autocorrelation.valeurs_aux_decalages(table, {999: "trop loin"})
        assert bool(valeurs["hors_portee"].iloc[0])

    def test_pic_saisonnier_detecte(self):
        """Une serie de periode 24 doit produire un pic d'ACF au decalage 24."""
        n = 2000
        t = np.arange(n)
        serie = pd.Series(
            10 * np.sin(2 * np.pi * t / 24),
            index=pd.date_range("2025-01-01", periods=n, freq="h"),
        )
        table = autocorrelation.autocorrelations(serie, nlags=60)
        pics = autocorrelation.pics_locaux(table, "acf", nb=3)
        assert 24 in set(pics["decalage"])

    def test_nlags_borne_par_la_longueur(self):
        table = autocorrelation.autocorrelations(self._ar1(n=100), nlags=10_000)
        assert table["decalage"].max() < 100


class TestPropositionDecalages:
    def _resume(self, lignes):
        return pd.DataFrame(lignes)

    def test_decalage_fort_et_partage_est_retenu(self, ):
        resume = self._resume(
            [{"maille": "jour", "decalage": 7, "acf_median": 0.45,
              "part_produits_significatifs": 100.0}]
        )
        assert autocorrelation.proposer_decalages(resume)["jour"] == [7]

    def test_decalage_faible_est_ecarte(self):
        resume = self._resume(
            [{"maille": "jour", "decalage": 14, "acf_median": 0.02,
              "part_produits_significatifs": 100.0}]
        )
        assert autocorrelation.proposer_decalages(resume)["jour"] == []

    def test_decalage_isole_sur_un_seul_produit_est_ecarte(self):
        """Le modele etant global, une variable construite pour tous les produits
        doit servir a la plupart d'entre eux."""
        resume = self._resume(
            [{"maille": "jour", "decalage": 28, "acf_median": 0.5,
              "part_produits_significatifs": 10.0}]
        )
        assert autocorrelation.proposer_decalages(resume)["jour"] == []

    def test_fenetres_deduites_des_decalages(self):
        fenetres = autocorrelation.proposer_fenetres({"jour": [1, 7, 28]})
        assert fenetres["jour"] == [7, 14, 28]

    def test_fenetres_bornees_par_le_decalage_maximal(self):
        fenetres = autocorrelation.proposer_fenetres({"15min": [1, 2, 4]})
        assert fenetres["15min"] == [4]


class TestCorrelationsInterProduits:
    @pytest.fixture
    def volumes(self) -> pd.DataFrame:
        rng = np.random.default_rng(GRAINE)
        n = 300
        index = pd.date_range("2025-01-01", periods=n, freq="D")
        base = rng.normal(100, 20, n)
        return pd.DataFrame(
            {
                "A": base,
                "A_jumeau": base + rng.normal(0, 1, n),   # quasi identique a A
                "B": rng.normal(50, 10, n),               # independant
            },
            index=index,
        )

    def test_produits_jumeaux_fortement_correles(self, volumes):
        correlation = correlations.matrice_correlation(volumes)
        assert correlation.loc["A", "A_jumeau"] > 0.95

    def test_produits_independants_peu_correles(self, volumes):
        correlation = correlations.matrice_correlation(volumes)
        assert abs(correlation.loc["A", "B"]) < 0.3

    def test_paires_au_dessus_du_seuil(self, volumes):
        correlation = correlations.matrice_correlation(volumes)
        paires = correlations.paires_fortement_correlees(correlation, seuil=0.9)
        assert len(paires) == 1
        assert set(paires.iloc[0][["produit_a", "produit_b"]]) == {"A", "A_jumeau"}

    def test_groupes_regroupent_les_jumeaux(self, volumes):
        correlation = correlations.matrice_correlation(volumes)
        groupes = correlations.groupes_correles(correlation, seuil=0.9)
        assert groupes["A"] == groupes["A_jumeau"]
        assert groupes["B"] != groupes["A"]

    def test_produits_de_faible_volume_ecartes(self, volumes):
        volumes["minuscule"] = 0.01
        correlation = correlations.matrice_correlation(volumes, volume_min=100)
        assert "minuscule" not in correlation.columns


class TestCorrelationCroisee:
    def test_decalage_connu_est_retrouve(self):
        """y[t] = x[t-3] : le pic de correlation croisee doit tomber a 3."""
        rng = np.random.default_rng(GRAINE)
        n = 400
        index = pd.date_range("2025-01-01", periods=n, freq="D")
        amont = pd.Series(rng.normal(100, 20, n), index=index)
        cible = amont.shift(3) + rng.normal(0, 1, n)

        courbe = correlations.correlation_croisee(cible, amont, range(8))
        meilleur = courbe.loc[courbe["correlation"].idxmax(), "decalage"]

        assert meilleur == 3

    def test_series_independantes_donnent_une_courbe_plate(self):
        rng = np.random.default_rng(GRAINE)
        n = 400
        index = pd.date_range("2025-01-01", periods=n, freq="D")
        cible = pd.Series(rng.normal(100, 20, n), index=index)
        amont = pd.Series(rng.normal(50, 10, n), index=index)

        courbe = correlations.correlation_croisee(cible, amont, range(10))
        assert courbe["correlation"].abs().max() < 0.25

    def test_recherche_du_produit_amont(self):
        rng = np.random.default_rng(GRAINE)
        n = 400
        index = pd.date_range("2025-01-01", periods=n, freq="D")
        amont = pd.Series(rng.normal(100, 20, n), index=index)
        volumes = pd.DataFrame(
            {
                "amont": amont,
                "bruit": rng.normal(100, 20, n),
                "cible": (amont.shift(2) + rng.normal(0, 1, n)).fillna(0),
            },
            index=index,
        )

        resultat = correlations.chercher_produit_amont(volumes, "cible", range(8))

        assert resultat.iloc[0]["produit_amont"] == "amont"
        assert resultat.iloc[0]["meilleur_decalage"] == 2

    def test_cible_absente_leve(self):
        volumes = pd.DataFrame(
            {"A": [1.0, 2.0]}, index=pd.date_range("2025-01-01", periods=2, freq="D")
        )
        with pytest.raises(ValueError, match="Produit absent"):
            correlations.chercher_produit_amont(volumes, "INEXISTANT", range(3))


class TestRenommage:
    @pytest.fixture
    def contexte(self):
        """Un produit qui s'eteint et un autre qui demarre trois jours plus tard,
        au meme niveau et au meme profil : signature d'un renommage."""
        avant = pd.date_range("2025-01-01", periods=60, freq="D").strftime("%Y-%m-%d").tolist()
        apres = pd.date_range("2025-03-05", periods=60, freq="D").strftime("%Y-%m-%d").tolist()

        def valeur(produit, date, slot):
            actif = 40 <= slot <= 44
            if produit == "ANCIEN" and date in avant:
                return 5 if actif else 0
            if produit == "NOUVEAU" and date in apres:
                return 5 if actif else 0
            return 0

        panel = _grille(["ANCIEN", "NOUVEAU"], avant + apres, valeur)
        synthese = pd.DataFrame(
            [
                {"produit": "ANCIEN", "statut_cycle_de_vie": "eteint",
                 "derniere_transaction": avant[-1], "premiere_transaction": avant[0],
                 "volume_total": 1500},
                {"produit": "NOUVEAU", "statut_cycle_de_vie": "naissant",
                 "derniere_transaction": apres[-1], "premiere_transaction": apres[0],
                 "volume_total": 1500},
            ]
        )
        return panel, synthese

    def test_paire_de_renommage_identifiee(self, contexte):
        panel, synthese = contexte
        paires = correlations.paires_de_renommage_candidates(panel, synthese, tolerance_jours=15)

        assert len(paires) >= 1
        premiere = paires.iloc[0]
        assert premiere["produit_eteint"] == "ANCIEN"
        assert premiere["produit_naissant"] == "NOUVEAU"

    def test_continuite_de_niveau_et_de_forme(self, contexte):
        panel, synthese = contexte
        paires = correlations.paires_de_renommage_candidates(panel, synthese, tolerance_jours=15)
        premiere = paires.iloc[0]

        assert premiere["rapport_niveau"] == pytest.approx(1.0, abs=0.2)
        assert premiere["similarite_profil"] > 0.9

    def test_paires_hors_tolerance_signalees_mais_conservees(self, contexte):
        """Un resultat negatif n'est credible que si l'on montre les paires les
        plus proches et leur ecart, plutot qu'un tableau vide."""
        panel, synthese = contexte
        paires = correlations.paires_de_renommage_candidates(panel, synthese, tolerance_jours=1)

        assert len(paires) >= 1
        assert not paires["dans_tolerance"].any()
