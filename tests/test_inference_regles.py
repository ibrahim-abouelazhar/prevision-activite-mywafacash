"""Tests de l'etape P4 : les trois regles gelees de Classe 2 dans le predicteur.

Ce que ces tests cherchent a attraper, dans l'ordre d'importance :

1. **une divergence avec les fonctions gelees** — si la facade d'inference ne
   rend pas exactement ce que rendent `validate_subgroup_B` et
   `validate_retour_cash_express`, la production ne reproduit plus les chiffres
   du test scelle. C'est le test de reference (§12 de la commande P4) ;
2. **une fuite temporelle** — perturber le futur ne doit rien changer ;
3. **un 0 fabrique** — une absence de prevision doit rester `None`, jamais 0.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.inference import regles as G
from src.inference.exceptions import DonneesInvalides, HistoriqueInsuffisant
from src.inference.predictor import Predicteur, date_visee
from src.inference.types import DemandePrevision
from src.models import validate_retour_cash_express as R
from src.models import validate_subgroup_B as B

PRODUITS = {
    "regle_paie": "Virement re\xe7u",
    "mm7": "Annulation cash express",
    "mm56": "Retour Cash Express",
}


# --- Outillage ----------------------------------------------------------------


def serie_synthetique(n: int, debut: str = "2025-01-01", valeur=None) -> pd.Series:
    """Serie journaliere contigue, sans trou, de valeurs maitrisees."""
    index = pd.date_range(debut, periods=n, freq="D")
    if valeur is None:
        valeurs = np.arange(1.0, n + 1.0)
    elif callable(valeur):
        valeurs = np.array([float(valeur(i)) for i in range(n)])
    else:
        valeurs = np.full(n, float(valeur))
    return pd.Series(valeurs, index=index, name="produit_test")


def historique_de(serie: pd.Series, produit: str) -> pd.DataFrame:
    """Passe d'une serie a la forme (produit, date, nb_transactions) attendue."""
    return pd.DataFrame(
        {
            "produit": produit,
            "date": serie.index,
            "nb_transactions": serie.to_numpy(),
        }
    )


@pytest.fixture(scope="module")
def config() -> dict:
    from src.config_loader import load_config

    return load_config()


@pytest.fixture(scope="module")
def feries(config) -> set[pd.Timestamp]:
    return B.charger_feries_chomes(config)


@pytest.fixture(scope="module")
def donnees_jour(config) -> pd.DataFrame:
    """Vraies donnees journalieres des trois produits de Classe 2."""
    chemin = config["chemins"]["features"]["jour"]
    df = pd.read_parquet(chemin, columns=["produit", "date", "nb_transactions"])
    df["produit"] = df["produit"].astype(str)
    return df[df["produit"].isin(PRODUITS.values())].reset_index(drop=True)


# --- 1. Reference : la facade ne diverge pas des fonctions gelees -------------


class TestEquivalenceAvecLesFonctionsGelees:
    """La facade DELEGUE — elle ne doit rien recalculer differemment."""

    @pytest.mark.parametrize("code", sorted(PRODUITS))
    def test_la_regle_pointe_sur_la_fonction_gelee_du_projet(self, code, feries):
        """Meme table que `evaluate_final_classe2.fonction_gelee`."""
        regle = G.regle_pour(code)
        serie = serie_synthetique(200)

        attendu = {
            "regle_paie": lambda s: B.regle_paie_mensuelle(s, feries),
            "mm7": B.regle_moyenne_mobile,
            "mm56": R.MM56_CONVENTION_GELEE,
        }[code](serie)

        obtenu = regle.prevoir_serie(serie, feries)
        pd.testing.assert_series_equal(obtenu, attendu)

    def test_mm56_est_bien_la_convention_glissante_et_non_la_constante(self):
        """Le gel a tranche pour la glissante ; la constante existe encore."""
        assert R.MM56_CONVENTION_GELEE is R.mm56_glissante
        assert G.REGLES["mm56"].fonction_gelee() is R.mm56_glissante

    @pytest.mark.parametrize("code", sorted(PRODUITS))
    def test_prevoir_date_reproduit_la_serie_gelee_sur_vraies_donnees(
        self, code, feries, donnees_jour
    ):
        """Mode production (date par date) == mode validation (serie entiere).

        C'est le test de reference demande : si ces deux modes divergeaient, le
        predicteur ne servirait plus la strategie evaluee sur le test scelle.
        """
        regle = G.regle_pour(code)
        serie = G.serie_journaliere(donnees_jour, PRODUITS[code])
        reference = regle.prevoir_serie(serie, feries)

        for date in serie.index[-60:]:
            attendu = reference.loc[date]
            if pd.isna(attendu):
                continue
            assert regle.prevoir_date(serie, date, feries) == pytest.approx(
                float(attendu)
            )


# --- 2. regle_paie ------------------------------------------------------------


class TestReglePaie:
    """Deux regimes : jour de paie (volume engage) / hors paie (niveau courant)."""

    def test_jour_de_paie_engage_la_mediane_des_trois_derniers_evenements(
        self, feries
    ):
        serie = serie_synthetique(400, valeur=10.0)
        est_paie = B.jours_de_paie(serie.index, feries)
        dates_paie = serie.index[est_paie.to_numpy()]
        # Trois evenements passes de volumes connus.
        for date, volume in zip(dates_paie[:3], [100.0, 300.0, 200.0]):
            serie.loc[date] = volume

        cible = dates_paie[3]
        obtenu = G.regle_pour("regle_paie").prevoir_date(serie, cible, feries)
        assert obtenu == pytest.approx(200.0)  # mediane(100, 300, 200)

    def test_hors_paie_rend_le_niveau_courant_hors_jours_de_paie(self, feries):
        """Le batch de paie ne doit pas gonfler les jours ouvres suivants."""
        serie = serie_synthetique(400, valeur=10.0)
        est_paie = B.jours_de_paie(serie.index, feries)
        serie[est_paie.to_numpy()] = 90_000.0

        dates_paie = serie.index[est_paie.to_numpy()]
        lendemain = dates_paie[5] + pd.Timedelta(days=1)
        obtenu = G.regle_pour("regle_paie").prevoir_date(serie, lendemain, feries)

        # 10 et non une moyenne contaminee par les 90 000 de la veille.
        assert obtenu == pytest.approx(10.0)

    def test_le_vendredi_est_reporte_au_lundi_ouvre_suivant(self, feries):
        """CONVENTION GELEE, telle quelle — voir la note du rapport final.

        Mai 2026 : dernier jour ouvre = vendredi 2026-05-29, l'evenement est
        donc attendu le lundi 2026-06-01. Le test scelle a montre que cette
        convention a echoue sur ce cas precis ; elle n'est PAS corrigee ici.
        """
        index = pd.date_range("2026-05-01", "2026-06-30", freq="D")
        est_paie = B.jours_de_paie(index, feries)
        attendus = set(index[est_paie.to_numpy()])

        assert pd.Timestamp("2026-06-01") in attendus  # report du vendredi 29/05
        assert pd.Timestamp("2026-05-29") not in attendus

    def test_sans_report_quand_le_dernier_ouvre_n_est_pas_vendredi(self, feries):
        """Juin 2026 finit un mardi : l'evenement tombe le jour meme."""
        index = pd.date_range("2026-06-01", "2026-06-30", freq="D")
        est_paie = B.jours_de_paie(index, feries)
        assert pd.Timestamp("2026-06-30") in set(index[est_paie.to_numpy()])

    def test_historique_insuffisant_sous_trois_evenements_de_paie(self, feries):
        serie = serie_synthetique(50, valeur=10.0)
        with pytest.raises(HistoriqueInsuffisant, match="93"):
            G.regle_pour("regle_paie").prevoir_date(
                serie, serie.index[-1], feries
            )

    def test_le_calendrier_est_obligatoire(self):
        """Sans feries, les jours ouvres seraient faux : on leve, on ne devine pas."""
        serie = serie_synthetique(200, valeur=10.0)
        with pytest.raises(DonneesInvalides, match="feries"):
            G.regle_pour("regle_paie").prevoir_date(serie, serie.index[-1], None)


# --- 3. mm7 et mm56 -----------------------------------------------------------


class TestMoyennesMobiles:
    """Meme formule, deux fenetres : shift(1) puis rolling(k, min_periods=k)."""

    @pytest.mark.parametrize("code,fenetre", [("mm7", 7), ("mm56", 56)])
    def test_la_fenetre_est_celle_gelee_par_le_projet(self, code, fenetre):
        assert G.HISTORIQUE_MINIMUM[code].jours_calculables == fenetre
        assert G.regle_pour(code).besoin.jours_contractuels == fenetre

    @pytest.mark.parametrize("code,fenetre", [("mm7", 7), ("mm56", 56)])
    def test_calcul_correct_sur_valeurs_connues(self, code, fenetre):
        serie = serie_synthetique(200)  # 1, 2, 3, ...
        cible = serie.index[100]
        # Moyenne des `fenetre` jours precedant strictement la cible.
        attendu = serie.loc[: cible - pd.Timedelta(days=1)].iloc[-fenetre:].mean()
        assert G.regle_pour(code).prevoir_date(serie, cible) == pytest.approx(
            float(attendu)
        )

    @pytest.mark.parametrize("code,fenetre", [("mm7", 7), ("mm56", 56)])
    def test_la_fenetre_exclut_la_valeur_predite(self, code, fenetre):
        """Une fenetre qui se contiendrait elle-meme donnerait un autre nombre."""
        serie = serie_synthetique(200, valeur=1.0)
        cible = serie.index[100]
        serie.loc[cible] = 10_000.0  # la valeur du jour predit, connue mais interdite
        assert G.regle_pour(code).prevoir_date(serie, cible) == pytest.approx(1.0)

    @pytest.mark.parametrize("code,fenetre", [("mm7", 7), ("mm56", 56)])
    def test_historique_insuffisant_juste_sous_la_fenetre(self, code, fenetre):
        serie = serie_synthetique(fenetre - 1)
        cible = serie.index[-1] + pd.Timedelta(days=1)
        with pytest.raises(HistoriqueInsuffisant):
            G.regle_pour(code).prevoir_date(serie, cible)

    @pytest.mark.parametrize("code,fenetre", [("mm7", 7), ("mm56", 56)])
    def test_exactement_la_fenetre_suffit(self, code, fenetre):
        serie = serie_synthetique(fenetre, valeur=4.0)
        cible = serie.index[-1] + pd.Timedelta(days=1)
        assert G.regle_pour(code).prevoir_date(serie, cible) == pytest.approx(4.0)

    @pytest.mark.parametrize("code,fenetre", [("mm7", 7), ("mm56", 56)])
    def test_un_trou_dans_la_fenetre_rend_la_regle_indefinie(self, code, fenetre):
        """`min_periods=fenetre` : un NaN dans la fenetre => NaN, jamais 0.

        Le trou est place dans la fenetre tout en gardant assez de jours
        connus ailleurs pour passer le seuil contractuel : c'est bien la regle
        qui refuse, pas le garde-fou d'anteriorite.
        """
        serie = serie_synthetique(3 * fenetre, valeur=5.0)
        cible = serie.index[-1]
        serie.loc[cible - pd.Timedelta(days=2)] = np.nan
        assert np.isnan(G.regle_pour(code).prevoir_date(serie, cible))


# --- 4. Anti-fuite, les trois regles -----------------------------------------


class TestAbsenceDeFuiteTemporelle:
    """valeur predite <- historique anterieur, jamais l'inverse."""

    @pytest.mark.parametrize("code", sorted(PRODUITS))
    def test_perturber_le_futur_ne_change_aucune_prevision(self, code, feries):
        """Controle par perturbation, comme `verifier_contrat_temporel`."""
        regle = G.regle_pour(code)
        serie = serie_synthetique(400, valeur=10.0)
        cible = serie.index[300]

        avant = regle.prevoir_date(serie, cible, feries)

        perturbee = serie.copy()
        perturbee.loc[cible:] = 999_999.0  # tout le present et le futur
        apres = regle.prevoir_date(perturbee, cible, feries)

        assert apres == pytest.approx(avant)

    @pytest.mark.parametrize("code", sorted(PRODUITS))
    def test_tronquer_l_historique_apres_la_cible_ne_change_rien(self, code, feries):
        """Controle par troncature : attrape une statistique ajustee globalement."""
        regle = G.regle_pour(code)
        serie = serie_synthetique(400, valeur=lambda i: 10 + (i % 5))
        cible = serie.index[300]

        complet = regle.prevoir_date(serie, cible, feries)
        tronque = regle.prevoir_date(serie.loc[:cible], cible, feries)
        assert tronque == pytest.approx(complet)

    @pytest.mark.parametrize("code", sorted(PRODUITS))
    def test_l_historique_soumis_s_arrete_la_veille(self, code):
        """Garantie structurelle : la cible n'est meme pas dans la serie soumise."""
        serie = serie_synthetique(120)
        cible = serie.index[100]
        tranche = G._historique_causal(serie, cible, code)
        assert tranche.index.max() == cible - pd.Timedelta(days=1)
        assert cible not in tranche.index


# --- 5. Semantique de la maille jour -----------------------------------------


class TestMailleJour:
    def test_horizon_compte_des_jours(self):
        """`date_visee` compte bien des JOURS — verifie a l'horizon supporte.

        Ce test demandait auparavant ``horizon=3`` pour montrer que l'unite
        etait le jour et non le creneau. P5-F verrouille V1 a ``horizon=1`` :
        la formule reste ``instant + horizon jours``, mais elle n'est plus
        exercable qu'a 1. Le refus des autres valeurs est teste dans
        `tests/test_inference_horizon.py`.
        """
        demande = DemandePrevision(
            produit="x", instant=pd.Timestamp("2026-07-01"), horizon=1
        )
        assert date_visee(demande) == pd.Timestamp("2026-07-02")

    def test_horizon_un_designe_le_lendemain(self):
        demande = DemandePrevision(produit="x", instant=pd.Timestamp("2026-07-01"))
        assert date_visee(demande) == pd.Timestamp("2026-07-02")

    def test_un_instant_intra_journalier_est_refuse(self):
        demande = DemandePrevision(
            produit="x", instant=pd.Timestamp("2026-07-01 10:15")
        )
        with pytest.raises(DonneesInvalides, match="minuit"):
            date_visee(demande)


# --- 6. Historique minimum, par strategie et non global ----------------------


class TestBesoinsHistorique:
    def test_les_trois_seuils_sont_distincts(self):
        contractuels = {
            code: besoin.jours_contractuels
            for code, besoin in G.HISTORIQUE_MINIMUM.items()
        }
        assert contractuels == {"regle_paie": 93, "mm7": 7, "mm56": 56}

    def test_aucun_seuil_n_est_la_constante_ml_globale(self):
        """La valeur 28 du pipeline de features ne gouverne aucune regle."""
        from src.inference.predictor import HISTORIQUE_MINIMUM_JOURS

        assert all(
            besoin.jours_contractuels != HISTORIQUE_MINIMUM_JOURS
            for besoin in G.HISTORIQUE_MINIMUM.values()
        )

    def test_chaque_seuil_est_justifie(self):
        for besoin in G.HISTORIQUE_MINIMUM.values():
            assert besoin.justification.strip()

    def test_le_seuil_contractuel_ne_peut_pas_etre_sous_le_calculable(self):
        with pytest.raises(ValueError):
            G.BesoinHistorique(
                jours_calculables=56, jours_contractuels=7, justification="x"
            )

    def test_les_trois_codes_du_registre_ont_une_regle(self):
        from src.models.routage import STRATEGIES_PAR_REGLE

        assert set(G.REGLES) == set(STRATEGIES_PAR_REGLE)

    def test_un_code_hors_classe_2_est_rejete_avec_un_message_utile(self):
        with pytest.raises(KeyError, match="lgbm_15min"):
            G.regle_pour("lgbm_15min")


# --- 7. Integration avec le Predicteur ---------------------------------------


class TestIntegrationPredicteur:
    @pytest.fixture()
    def predicteur(self, donnees_jour, feries) -> Predicteur:
        return Predicteur(historique=donnees_jour, feries=feries)

    @pytest.mark.parametrize("code", sorted(PRODUITS))
    def test_chaque_produit_est_servi_par_sa_regle(self, predicteur, code):
        demande = DemandePrevision(
            produit=PRODUITS[code], instant=pd.Timestamp("2026-07-26")
        )
        resultat = predicteur.predire(demande)

        assert resultat.statut == "ok"
        assert resultat.strategie_code == code
        assert resultat.maille == "jour"
        assert resultat.prediction is not None
        assert resultat.instant == pd.Timestamp("2026-07-27")

    @pytest.mark.parametrize("code", sorted(PRODUITS))
    def test_la_valeur_servie_est_celle_de_la_fonction_gelee(
        self, predicteur, code, donnees_jour, feries
    ):
        cible = pd.Timestamp("2026-07-27")
        serie = G.serie_journaliere(donnees_jour, PRODUITS[code])
        attendu = G.regle_pour(code).prevoir_serie(serie, feries).loc[cible]

        resultat = predicteur.predire(
            DemandePrevision(
                produit=PRODUITS[code], instant=cible - pd.Timedelta(days=1)
            )
        )
        assert resultat.prediction == pytest.approx(float(attendu))

    def test_aucun_modele_lightgbm_n_est_charge_pour_la_classe_2(self, predicteur):
        """Exigence explicite de P4 : les regles ne touchent aucun artefact."""
        for produit in PRODUITS.values():
            predicteur.predire(
                DemandePrevision(produit=produit, instant=pd.Timestamp("2026-07-26"))
            )
        assert predicteur.modeles_charges() == {}

    def test_historique_insuffisant_ressort_en_statut_pas_en_zero(
        self, donnees_jour, feries
    ):
        """Le batch doit traverser ce cas — et surtout sans fabriquer un 0."""
        court = donnees_jour[donnees_jour["date"] <= "2025-02-01"]
        predicteur = Predicteur(historique=court, feries=feries)

        resultat = predicteur.predire(
            DemandePrevision(
                produit=PRODUITS["mm56"], instant=pd.Timestamp("2025-02-01")
            )
        )
        assert resultat.statut == "historique_insuffisant"
        assert resultat.prediction is None
        assert resultat.message

    def test_instant_intra_journalier_ressort_en_donnees_invalides(self, predicteur):
        resultat = predicteur.predire(
            DemandePrevision(
                produit=PRODUITS["mm7"], instant=pd.Timestamp("2026-07-26 10:15")
            )
        )
        assert resultat.statut == "donnees_invalides"
        assert resultat.prediction is None

    def test_sans_historique_injecte_le_refus_est_explicite(self, feries):
        predicteur = Predicteur(feries=feries)
        resultat = predicteur.predire(
            DemandePrevision(
                produit=PRODUITS["mm7"], instant=pd.Timestamp("2026-07-26")
            )
        )
        assert resultat.statut == "donnees_invalides"
        assert "historique" in resultat.message

    def test_le_hors_perimetre_reste_inchange(self, predicteur):
        """P4 ne doit rien changer aux 25 produits de Classe 3."""
        from src.inference.predictor import produits_du_registre

        registre = predicteur._registre()
        hors = [
            nom
            for nom, e in registre.items()
            if e.strategie_code == "aucune"
        ]
        resultat = predicteur.predire(
            DemandePrevision(produit=hors[0], instant=pd.Timestamp("2026-07-26"))
        )
        assert resultat.statut == "hors_perimetre"
        assert resultat.prediction is None
        assert produits_du_registre(registre)

    def test_les_strategies_ml_n_empruntent_pas_le_chemin_des_regles(self, predicteur):
        """Un produit ML ne doit jamais etre servi par une regle gelee.

        Ce predicteur porte un historique JOURNALIER (celui des regles) et
        aucune table agregee : depuis P5-G, la branche ML lui repond donc en
        refus motive. C'est la preuve que le dispatch a bien envoye ce produit
        vers le scoring et non vers `mm7` / `mm56` / `regle_paie`, qui auraient
        rendu une valeur a partir de la mauvaise serie.
        """
        registre = predicteur._registre()
        produit_ml = next(nom for nom, e in registre.items() if e.est_ml)

        resultat = predicteur.predire(
            DemandePrevision(produit=produit_ml, instant=pd.Timestamp("2026-07-26"))
        )

        assert resultat.statut == "donnees_invalides"
        assert resultat.prediction is None
        assert "tables_agregees" in resultat.message

    def test_le_lot_melange_les_trois_regles_sans_s_interrompre(self, predicteur):
        demandes = [
            DemandePrevision(produit=p, instant=pd.Timestamp("2026-07-26"))
            for p in PRODUITS.values()
        ]
        resultats = predicteur.predire_lot(demandes)
        assert [r.statut for r in resultats] == ["ok", "ok", "ok"]
        assert [r.strategie_code for r in resultats] == [
            "regle_paie",
            "mm7",
            "mm56",
        ]

    def test_la_serie_d_un_produit_n_est_extraite_qu_une_fois(self, predicteur):
        produit = PRODUITS["mm7"]
        a = predicteur.serie_du_produit(produit)
        b = predicteur.serie_du_produit(produit)
        assert a is b
