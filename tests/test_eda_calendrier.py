"""Tests des modules de la session EDA 4c.

Couvre `src/eda/calendrier.py`, `anomalies.py` et `metriques.py`.

Methode : donnees SYNTHETIQUES a proprietes connues — un effet calendaire de
facteur connu, une panne posee a des bornes connues, une baseline dont l'erreur
est calculable a la main. Aucun test ne lit `data/processed/` ni `data/raw/`.
"""

import numpy as np
import pandas as pd
import pytest

from src.eda import anomalies, calendrier, metriques

GRAINE = 42


# --- Fabriques ---------------------------------------------------------------


def _referentiel(lignes: list[dict]) -> pd.DataFrame:
    colonnes = ["nom", "date_debut", "date_fin", "type", "origine"]
    table = pd.DataFrame(lignes, columns=colonnes)
    table["date_debut"] = pd.to_datetime(table["date_debut"])
    table["date_fin"] = pd.to_datetime(table["date_fin"])
    return table


def _panel(produits: list[str], dates: list[str], valeur) -> pd.DataFrame:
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
    panel["heure"] = ((panel["slot"] - 1) * 15 // 60).astype("int8")
    panel["jour_semaine"] = panel["date"].dt.dayofweek.astype("int8")
    panel["est_weekend"] = panel["jour_semaine"] >= 5
    panel["donnee_suspecte"] = panel["nb_transactions"].isna()
    return panel


class TestCoucherDuSoleil:
    """Le ftour tombe au coucher du soleil : une erreur de signe dans la formule
    NOAA renverrait l'heure du LEVER, soit environ 12 heures d'ecart."""

    def test_ordre_de_grandeur_a_casablanca(self):
        """Casablanca : coucher entre 17 h et 20 h UTC toute l'annee."""
        for date in ("2025-01-15", "2025-04-15", "2025-07-15", "2025-10-15"):
            heure = calendrier.heure_coucher_soleil(pd.Timestamp(date))
            assert 17.0 < heure < 20.0, f"{date} : {heure}"

    def test_coucher_plus_tardif_au_solstice_d_ete(self):
        ete = calendrier.heure_coucher_soleil(pd.Timestamp("2025-06-21"))
        hiver = calendrier.heure_coucher_soleil(pd.Timestamp("2025-12-21"))
        assert ete > hiver
        assert ete - hiver == pytest.approx(2.3, abs=0.4)

    def test_valeur_de_reference_au_solstice(self):
        """19 h 43 UTC le 21 juin, soit 20 h 43 en heure legale marocaine."""
        heure = calendrier.heure_coucher_soleil(pd.Timestamp("2025-06-21"))
        assert heure == pytest.approx(19.72, abs=0.1)

    def test_derive_lente_pendant_le_ramadan(self):
        """Environ 20 minutes de derive sur un mois : c'est cette faible
        amplitude qui rend l'alignement sur le ftour inutile a 15 minutes."""
        debut = calendrier.heure_coucher_soleil(pd.Timestamp("2025-03-02"))
        fin = calendrier.heure_coucher_soleil(pd.Timestamp("2025-03-30"))
        derive_minutes = (fin - debut) * 60
        assert 15 < derive_minutes < 30

    def test_table_ftour_convertit_en_creneaux(self):
        table = calendrier.table_ftour(pd.DatetimeIndex(["2025-03-02"]))
        assert table["slot_ftour"].iloc[0] == 74  # 18 h 27 -> creneau 74


class TestReferentielEtContexte:
    @pytest.fixture
    def referentiel(self):
        return _referentiel([
            {"nom": "Aid", "date_debut": "2025-01-10", "date_fin": "2025-01-11",
             "type": "ferie_chome", "origine": "religieux"},
            {"nom": "Ramadan", "date_debut": "2025-01-20", "date_fin": "2025-01-25",
             "type": "periode", "origine": "religieux"},
        ])

    def test_intervalle_deplie_jour_par_jour(self, referentiel):
        deplie = calendrier.jours_du_referentiel(referentiel)
        assert len(deplie) == 2 + 6
        aid = deplie[deplie["nom"] == "Aid"]
        assert list(aid["rang_dans_evenement"]) == [1, 2]

    def test_contexte_marque_les_bonnes_journees(self, referentiel):
        volumes = pd.Series(
            1.0, index=pd.date_range("2025-01-01", "2025-01-31", freq="D")
        )
        contexte = calendrier.marquer_contexte_calendaire(volumes, referentiel)

        assert contexte.loc["2025-01-10", "est_ferie"]
        assert contexte.loc["2025-01-22", "est_ramadan"]
        assert contexte.loc["2025-01-09", "est_veille_ferie"]
        assert contexte.loc["2025-01-12", "est_lendemain_ferie"]
        assert contexte.loc["2025-01-05", "est_reference"]

    def test_une_journee_calendaire_n_est_jamais_de_reference(self, referentiel):
        volumes = pd.Series(
            1.0, index=pd.date_range("2025-01-01", "2025-01-31", freq="D")
        )
        contexte = calendrier.marquer_contexte_calendaire(volumes, referentiel)
        for colonne in ("est_ferie", "est_ramadan", "est_veille_ferie",
                        "est_lendemain_ferie"):
            assert not contexte.loc[contexte[colonne], "est_reference"].any()


class TestEffetsCalendaires:
    @pytest.fixture
    def contexte_et_volumes(self):
        dates = pd.date_range("2025-01-01", "2025-06-30", freq="D")
        # Volume de base 100, moitie le dimanche, et un ferie a 25 % le 15 mars.
        valeurs = pd.Series(100.0, index=dates)
        valeurs[valeurs.index.dayofweek == 6] = 50.0
        valeurs["2025-03-15"] = 25.0

        referentiel = _referentiel([
            {"nom": "TestFerie", "date_debut": "2025-03-15", "date_fin": "2025-03-15",
             "type": "ferie_chome", "origine": "civil"},
        ])
        volumes = valeurs.to_frame("PRODUIT")
        contexte = calendrier.marquer_contexte_calendaire(volumes, referentiel)
        return volumes, contexte, referentiel

    def test_effet_dimanche_retrouve(self, contexte_et_volumes):
        volumes, contexte, _ = contexte_et_volumes
        effet = calendrier.effet_jour_semaine(volumes, contexte, ["PRODUIT"])
        dimanche = effet[effet["libelle"] == "dimanche"]["ratio"].iloc[0]
        lundi = effet[effet["libelle"] == "lundi"]["ratio"].iloc[0]
        assert dimanche == pytest.approx(0.5, abs=0.01)
        assert lundi == pytest.approx(1.0, abs=0.01)

    def test_effet_ferie_retrouve(self, contexte_et_volumes):
        """Le ferie vaut 25 sur une reference de 100 : le ratio doit valoir 0,25."""
        volumes, contexte, referentiel = contexte_et_volumes
        effets = calendrier.effet_par_evenement(volumes, contexte, referentiel, ["PRODUIT"])
        assert effets["ratio"].iloc[0] == pytest.approx(0.25, abs=0.01)

    def test_reference_prise_au_meme_jour_de_semaine(self, contexte_et_volumes):
        """Le 15 mars 2025 est un samedi : la reference doit etre faite de samedis,
        pas de la moyenne de la semaine (qui inclurait les dimanches a 50)."""
        volumes, contexte, _ = contexte_et_volumes
        mesure = calendrier.ratio_au_meme_jour_semaine(
            volumes["PRODUIT"], pd.Timestamp("2025-03-15"), contexte
        )
        assert mesure["reference"] == pytest.approx(100.0)

    def test_resume_agrege_sur_les_occurrences(self, contexte_et_volumes):
        volumes, contexte, referentiel = contexte_et_volumes
        effets = calendrier.effet_par_evenement(volumes, contexte, referentiel, ["PRODUIT"])
        resume = calendrier.resume_par_evenement(effets, min_references=1)
        assert len(resume) == 1
        assert resume["nb_occurrences"].iloc[0] == 1


class TestDeformationDuProfil:
    def test_profils_identiques_donnent_une_distance_nulle(self):
        comparaison = pd.DataFrame({
            "produit": ["A"] * 4,
            "slot": [1, 2, 3, 4],
            "part_ramadan": [0.25, 0.25, 0.25, 0.25],
            "part_hors": [0.25, 0.25, 0.25, 0.25],
            "ecart_part": [0.0, 0.0, 0.0, 0.0],
        })
        resultat = calendrier.deformation_du_profil(comparaison)
        assert resultat["distance_l1"].iloc[0] == 0.0

    def test_profils_disjoints_donnent_une_distance_de_un(self):
        """La distance L1 s'interprete comme la part du volume qui a change de
        creneau : 1 signifie que les deux profils n'ont aucun creneau commun."""
        comparaison = pd.DataFrame({
            "produit": ["A"] * 2,
            "slot": [1, 2],
            "part_ramadan": [1.0, 0.0],
            "part_hors": [0.0, 1.0],
            "ecart_part": [1.0, -1.0],
        })
        resultat = calendrier.deformation_du_profil(comparaison)
        assert resultat["distance_l1"].iloc[0] == pytest.approx(1.0)


class TestProfilAttenduEtAnomalies:
    @pytest.fixture
    def contexte_panel(self):
        dates = pd.date_range("2025-01-01", "2025-03-31", freq="D")
        ramadan = pd.date_range("2025-03-01", "2025-03-20", freq="D")

        def valeur(produit, date, slot):
            jour = pd.Timestamp(date)
            base = 10 if 30 <= slot <= 80 else 0
            # Pendant le "Ramadan", l'activite s'effondre sur les creneaux 70-80.
            if jour in ramadan and 70 <= slot <= 80:
                return 0
            # Panne franche le 2025-02-10, creneaux 40 a 60, sur A et B.
            if jour == pd.Timestamp("2025-02-10") and 40 <= slot <= 60:
                return 0
            return base

        panel = _panel(["A", "B"], dates.strftime("%Y-%m-%d").tolist(), valeur)
        referentiel = _referentiel([
            {"nom": "Ramadan", "date_debut": "2025-03-01", "date_fin": "2025-03-20",
             "type": "periode", "origine": "religieux"},
        ])
        volumes = panel.groupby("date")["nb_transactions"].sum().astype("float64")
        contexte = calendrier.marquer_contexte_calendaire(volumes.to_frame("t"), referentiel)
        return panel, contexte

    def test_profil_attendu_distingue_le_ramadan(self, contexte_panel):
        panel, contexte = contexte_panel
        attendu = anomalies.profil_attendu(panel, contexte)
        assert "est_ramadan" in attendu.columns

        creneau_ftour = attendu[(attendu["slot"] == 75) & (attendu["produit"] == "A")]
        hors = creneau_ftour[~creneau_ftour["est_ramadan"]]["attendu"].iloc[0]
        pendant = creneau_ftour[creneau_ftour["est_ramadan"]]["attendu"].iloc[0]
        assert hors == 10
        assert pendant == 0

    def test_la_chute_du_ftour_n_est_pas_une_anomalie(self, contexte_panel):
        """Sans profil propre au Ramadan, l'effondrement quotidien du soir serait
        detecte comme une panne 20 fois de suite."""
        panel, contexte = contexte_panel
        attendu = anomalies.profil_attendu(panel, contexte)
        creneaux = anomalies.creneaux_eteints(panel, attendu, seuil_attendu=5.0,
                                              contexte=contexte)
        pendant_ramadan = creneaux[
            creneaux["date"].isin(contexte[contexte["est_ramadan"]].index)
            & creneaux["slot"].between(70, 80)
        ]
        assert not pendant_ramadan["eteint"].any()

    def test_la_vraie_panne_est_detectee(self, contexte_panel):
        panel, contexte = contexte_panel
        attendu = anomalies.profil_attendu(panel, contexte)
        creneaux = anomalies.creneaux_eteints(panel, attendu, seuil_attendu=5.0,
                                              contexte=contexte)
        plages = anomalies.plages_contigues(creneaux, duree_min=4)

        panne = plages[plages["date"] == pd.Timestamp("2025-02-10")]
        assert len(panne) == 2  # un produit A, un produit B
        assert set(panne["slot_debut"]) == {40}
        assert set(panne["slot_fin"]) == {60}

    def test_incident_plateforme_identifie(self, contexte_panel):
        panel, contexte = contexte_panel
        attendu = anomalies.profil_attendu(panel, contexte)
        creneaux = anomalies.creneaux_eteints(panel, attendu, seuil_attendu=5.0,
                                              contexte=contexte)
        etat = anomalies.etat_par_creneau(creneaux)
        incidents = anomalies.detecter_incidents_plateforme(
            etat, part_min=0.8, duree_min=4, detectables_min=2, volume_min=50
        )
        assert len(incidents) == 1
        assert incidents["date"].iloc[0] == pd.Timestamp("2025-02-10")
        assert incidents["slot_debut"].iloc[0] == 40
        assert incidents["slot_fin"].iloc[0] == 60

    def test_journee_blanche_detectee(self):
        dates = pd.date_range("2025-01-01", "2025-02-28", freq="D")

        def valeur(produit, date, slot):
            if pd.Timestamp(date) == pd.Timestamp("2025-02-05"):
                return 0
            return 10 if 30 <= slot <= 80 else 0

        panel = _panel(["A"], dates.strftime("%Y-%m-%d").tolist(), valeur)
        referentiel = _referentiel([])
        volumes = panel.groupby("date")["nb_transactions"].sum().astype("float64")
        contexte = calendrier.marquer_contexte_calendaire(volumes.to_frame("t"), referentiel)

        attendu = anomalies.profil_attendu(panel, contexte)
        blanches = anomalies.detecter_journees_blanches(panel, attendu, contexte)

        assert len(blanches) == 1
        assert blanches["date"].iloc[0] == pd.Timestamp("2025-02-05")
        assert blanches["ratio"].iloc[0] == 0.0

    def test_plage_trop_courte_ignoree(self, contexte_panel):
        panel, contexte = contexte_panel
        attendu = anomalies.profil_attendu(panel, contexte)
        creneaux = anomalies.creneaux_eteints(panel, attendu, seuil_attendu=5.0,
                                              contexte=contexte)
        assert len(anomalies.plages_contigues(creneaux, duree_min=100)) == 0


class TestPartMasquee:
    def test_pas_de_depassement_d_entier_sur_les_bornes(self):
        """Les bornes de creneau sont en int16 : sommer quelques centaines de
        plages depasserait 32 767 et repasserait en negatif."""
        panel = _panel(["A"], ["2025-01-01"], lambda p, d, s: 1)
        entrees = pd.DataFrame({
            "produit": ["A"] * 500,
            "slot_fin": np.full(500, 96, dtype="int16"),
            "slot_debut": np.full(500, 1, dtype="int16"),
        })
        part = anomalies.part_creneaux_masques(
            panel, pd.DataFrame(columns=["slot_debut", "slot_fin"]), entrees, [], pd.DatetimeIndex([])
        )
        assert part["cellules_masquees"] == 500 * 96
        assert all(v > 0 for v in part["part_par_produit_pct"].values())

    def test_comptage_des_bascules(self):
        panel = _panel(["A", "B"], ["2025-01-01"], lambda p, d, s: 1)
        vide = pd.DataFrame(columns=["produit", "slot_debut", "slot_fin"])
        part = anomalies.part_creneaux_masques(
            panel, vide, vide, [9, 10, 11, 12], pd.DatetimeIndex(["2025-04-06"])
        )
        assert part["detail"]["bascules_horaires"] == 4 * 1 * 2


class TestBaselines:
    @staticmethod
    def _serie(n: int = 60, periode: int = 7):
        rng = np.random.default_rng(GRAINE)
        index = pd.date_range("2025-01-01", periods=n, freq="D")
        return pd.Series(rng.integers(0, 20, n).astype("float64"), index=index)

    def test_naive_reprend_la_valeur_du_cycle_precedent(self):
        serie = self._serie()
        naive = metriques.baseline_naive_saisonniere(serie, 7)
        assert naive.iloc[7] == serie.iloc[0]
        assert pd.isna(naive.iloc[0])

    def test_moyenne_mobile_sur_du_passe_strict(self):
        """La valeur a l'instant t ne doit JAMAIS entrer dans sa propre moyenne :
        c'est la fuite de donnees la plus courante sur ce type de projet."""
        serie = self._serie()
        mobile = metriques.baseline_moyenne_mobile_rapide(serie, periode=7, cycles=4)
        attendu = np.mean([serie.iloc[28 - 7 * k] for k in range(1, 5)])
        assert mobile.iloc[28] == pytest.approx(attendu)

    def test_moyenne_mobile_indefinie_au_debut(self):
        serie = self._serie()
        mobile = metriques.baseline_moyenne_mobile_rapide(serie, periode=7, cycles=4)
        assert pd.isna(mobile.iloc[0])

    def test_les_deux_implementations_concordent(self):
        serie = self._serie(n=40)
        lente = metriques.baseline_moyenne_mobile(serie, periode=7, cycles=4)
        rapide = metriques.baseline_moyenne_mobile_rapide(serie, periode=7, cycles=4)
        pd.testing.assert_series_equal(
            lente.dropna(), rapide.dropna(), check_names=False, rtol=1e-9
        )


class TestDenominateurMase:
    def test_serie_constante_donne_un_denominateur_nul(self):
        serie = pd.Series(5.0, index=pd.date_range("2025-01-01", periods=60, freq="D"))
        resultat = metriques.denominateur_mase(serie, 7)
        assert resultat["denominateur"] == 0
        assert resultat["statut"] == "nul"

    def test_serie_quasi_vide_donne_un_denominateur_instable(self):
        valeurs = np.zeros(200)
        valeurs[[10, 120]] = 1.0
        serie = pd.Series(valeurs, index=pd.date_range("2025-01-01", periods=200, freq="D"))
        resultat = metriques.denominateur_mase(serie, 7)
        assert resultat["statut"] == "instable"
        assert resultat["part_zeros_pct"] > 95

    def test_serie_variable_donne_un_denominateur_exploitable(self):
        rng = np.random.default_rng(GRAINE)
        serie = pd.Series(
            rng.integers(0, 50, 200).astype("float64"),
            index=pd.date_range("2025-01-01", periods=200, freq="D"),
        )
        assert metriques.denominateur_mase(serie, 7)["statut"] == "exploitable"

    def test_le_mase_de_la_naive_vaut_un_par_construction(self):
        rng = np.random.default_rng(GRAINE)
        serie = pd.Series(
            rng.integers(0, 50, 200).astype("float64"),
            index=pd.date_range("2025-01-01", periods=200, freq="D"),
        )
        diagnostic = metriques.denominateur_mase(serie, 7)
        mesures = metriques.evaluer_baseline(
            serie, metriques.baseline_naive_saisonniere(serie, 7), diagnostic["denominateur"]
        )
        assert mesures["mase"] == pytest.approx(1.0, abs=1e-6)


class TestMetriquesElementaires:
    def test_smape_indefini_quand_les_deux_valent_zero(self):
        reel = np.array([0.0, 0.0, 10.0, 20.0])
        prevu = np.array([0.0, 0.0, 10.0, 30.0])
        valeur, part = metriques.smape(reel, prevu)
        assert part == 0.5
        assert np.isfinite(valeur)

    def test_smape_sature_quand_un_seul_vaut_zero(self):
        reel = np.array([0.0, 5.0])
        prevu = np.array([7.0, 0.0])
        valeur, part = metriques.smape(reel, prevu)
        assert part == 0.0
        assert valeur == pytest.approx(200.0)

    def test_deviance_poisson_nulle_pour_une_prevision_parfaite(self):
        valeurs = np.array([0.0, 3.0, 7.0, 12.0])
        assert metriques.deviance_poisson(valeurs, valeurs) == pytest.approx(0.0, abs=1e-6)

    def test_deviance_poisson_definie_en_zero(self):
        """Contrairement au SMAPE, elle reste calculable sur une cible nulle."""
        reel = np.zeros(5)
        prevu = np.full(5, 2.0)
        assert np.isfinite(metriques.deviance_poisson(reel, prevu))

    def test_deviance_poisson_croit_avec_l_erreur(self):
        reel = np.array([10.0, 10.0, 10.0])
        proche = metriques.deviance_poisson(reel, np.array([11.0, 11.0, 11.0]))
        loin = metriques.deviance_poisson(reel, np.array([20.0, 20.0, 20.0]))
        assert loin > proche

    def test_biais_signe(self):
        reel = np.array([10.0, 10.0])
        mesures = metriques._erreurs(reel, np.array([8.0, 8.0]))
        assert mesures["biais"] == -2.0
        assert mesures["mae"] == 2.0
