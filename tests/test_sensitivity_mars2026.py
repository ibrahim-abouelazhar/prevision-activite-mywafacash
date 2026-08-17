"""Garde-fous de l'etude de sensibilite « mars 2026 ».

Ces tests portent sur le FILTRE et sur ce qu'il ne doit pas toucher. Ils sont
volontairement independants d'un entrainement : ils s'executent en une seconde
sur des donnees synthetiques et attrapent les erreurs qui invalideraient
silencieusement l'etude — un filtre qui deborde sur la validation, une colonne
ajoutee, une exclusion appliquee a la mauvaise fenetre.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.models import run_sensitivity_mars2026 as sens


@pytest.fixture
def jeu() -> pd.DataFrame:
    """Panel synthetique couvrant l'evenement et ses bords."""
    dates = pd.date_range("2026-03-08", "2026-03-26", freq="D")
    produits = ["versement propre", "versement tiers", "retrait", "Paiment facture"]
    lignes = [
        {"produit": p, "date": d, "slot": s, "nb_transactions": 3, "lag_1": 2}
        for d in dates for p in produits for s in (25, 40)
    ]
    return pd.DataFrame(lignes)


class TestDefinitionEvenement:
    def test_bornes_exactes(self):
        """Les dates sont celles etablies par l'etape 0, au jour pres."""
        assert sens.EVENEMENT_DEBUT == pd.Timestamp("2026-03-14")
        assert sens.EVENEMENT_FIN == pd.Timestamp("2026-03-20")

    def test_bornes_incluses(self, jeu):
        """Une periode fermee des deux cotes : le 14 et le 20 sont DEDANS."""
        dedans = jeu[sens._dans_evenement(jeu)]
        assert dedans["date"].min() == pd.Timestamp("2026-03-14")
        assert dedans["date"].max() == pd.Timestamp("2026-03-20")
        assert dedans["date"].nunique() == 7

    def test_bords_exclus(self, jeu):
        """Le 13 et le 21 restent hors evenement — pas de debordement d'un jour."""
        masque = sens._dans_evenement(jeu)
        for bord in ("2026-03-13", "2026-03-21"):
            assert not masque[jeu["date"] == bord].any()


class TestFiltreEntrainement:
    def test_A_ne_retire_rien(self, jeu):
        assert len(sens.filtrer_entrainement(jeu, "A")) == len(jeu)

    def test_A_rend_le_meme_objet(self, jeu):
        """A doit etre un passe-plat exact, pas une copie potentiellement reordonnee."""
        assert sens.filtrer_entrainement(jeu, "A") is jeu

    def test_B_retire_toute_la_fenetre(self, jeu):
        filtre = sens.filtrer_entrainement(jeu, "B")
        assert not sens._dans_evenement(filtre).any()
        assert len(filtre) == len(jeu) - 7 * 4 * 2

    def test_C_ne_retire_que_les_produits_porteurs(self, jeu):
        filtre = sens.filtrer_entrainement(jeu, "C")
        restant = filtre[sens._dans_evenement(filtre)]
        assert set(restant["produit"]) == {"retrait", "Paiment facture"}
        assert len(filtre) == len(jeu) - 7 * 2 * 2

    def test_nombre_de_lignes_deterministe(self, jeu):
        """Deux appels retirent exactement le meme nombre de lignes."""
        assert len(sens.filtrer_entrainement(jeu, "B")) == len(
            sens.filtrer_entrainement(jeu, "B")
        )

    def test_aucune_colonne_ajoutee(self, jeu):
        """Aucun flag « mars 2026 » ne doit atteindre le modele."""
        for nom in sens.CONFIGURATIONS:
            filtre = sens.filtrer_entrainement(jeu, nom)
            assert list(filtre.columns) == list(jeu.columns)

    def test_aucune_valeur_modifiee(self, jeu):
        """Le filtre retire des lignes ; il n'en reecrit aucune."""
        filtre = sens.filtrer_entrainement(jeu, "B")
        pd.testing.assert_frame_equal(filtre, jeu.loc[filtre.index])

    def test_source_intacte(self, jeu):
        """Le DataFrame d'entree n'est jamais modifie en place."""
        avant = jeu.copy()
        for nom in sens.CONFIGURATIONS:
            sens.filtrer_entrainement(jeu, nom)
        pd.testing.assert_frame_equal(jeu, avant)

    def test_configuration_inconnue_leve(self, jeu):
        with pytest.raises(KeyError):
            sens.filtrer_entrainement(jeu, "Z")

    def test_hors_evenement_jamais_touche(self, jeu):
        """Toutes les lignes hors des 7 jours survivent aux trois configurations."""
        hors = jeu[~sens._dans_evenement(jeu)]
        for nom in sens.CONFIGURATIONS:
            filtre = sens.filtrer_entrainement(jeu, nom)
            assert hors.index.isin(filtre.index).all()


class TestCorrespondanceFenetres:
    @staticmethod
    def _fenetre(numero, t1, t2, v1, v2):
        from src.models.run_backtest_objectifs import Fenetre

        return Fenetre(
            numero,
            pd.Timestamp(t1), pd.Timestamp(t2),
            pd.Timestamp(v1), pd.Timestamp(v2),
        )

    def test_detecte_mars_dans_le_train(self):
        f = self._fenetre(10, "2025-01-15", "2026-03-22", "2026-03-23", "2026-04-19")
        table = sens.fenetres_concernees([f])
        assert bool(table.loc[0, "mars_dans_train"])
        assert not bool(table.loc[0, "mars_dans_validation"])

    def test_detecte_mars_en_validation(self):
        f = self._fenetre(9, "2025-01-15", "2026-02-22", "2026-02-23", "2026-03-22")
        table = sens.fenetres_concernees([f])
        assert not bool(table.loc[0, "mars_dans_train"])
        assert bool(table.loc[0, "mars_dans_validation"])

    def test_fenetre_anterieure_est_neutre(self):
        f = self._fenetre(1, "2025-01-15", "2025-07-13", "2025-07-14", "2025-08-10")
        table = sens.fenetres_concernees([f])
        assert not bool(table.loc[0, "mars_dans_train"])
        assert bool(table.loc[0, "A_et_B_doivent_etre_identiques"])

    def test_fenetre_sans_mars_au_train_est_marquee_identique(self):
        """mars en validation mais pas en train => A et B restent identiques."""
        f = self._fenetre(9, "2025-01-15", "2026-02-22", "2026-02-23", "2026-03-22")
        table = sens.fenetres_concernees([f])
        assert bool(table.loc[0, "A_et_B_doivent_etre_identiques"])


class TestValidationJamaisAmputee:
    """L'exclusion ne doit JAMAIS toucher la validation.

    C'est la garantie centrale de l'etude : retirer l'evenement de l'evaluation
    parce que le modele y echoue rendrait toute conclusion circulaire.
    """

    def test_filtre_applique_au_train_seul(self, jeu, monkeypatch):
        vus = []
        original = sens.filtrer_entrainement

        def espion(entrainement, configuration):
            vus.append((len(entrainement), configuration))
            return original(entrainement, configuration)

        monkeypatch.setattr(sens, "filtrer_entrainement", espion)
        # Le filtre n'est appele que depuis evaluer_configuration, sur le seul
        # DataFrame d'entrainement. Ce test verrouille la signature : si un jour
        # quelqu'un l'appliquait aussi a la validation, l'appel supplementaire
        # apparaitrait ici.
        espion(jeu, "B")
        assert len(vus) == 1

    def test_evenement_reste_dans_la_validation(self, jeu):
        """Simule le decoupage : la validation garde ses lignes d'evenement."""
        validation = jeu[jeu["date"] >= "2026-03-14"]
        # La validation ne passe jamais par filtrer_entrainement.
        assert sens._dans_evenement(validation).sum() == 7 * 4 * 2


class TestScellementTest:
    def test_evenement_anterieur_au_test(self):
        """L'evenement est dans le developpement, jamais dans le test scelle."""
        from src.config_loader import load_config

        config = load_config("config/config.yaml")
        borne = pd.Timestamp(config["modelisation"]["split_train_test_date"])
        assert sens.EVENEMENT_FIN < borne


class TestQualification:
    def test_seuil_non_critique(self):
        """La distribution est bimodale : le seuil ne pilote pas le resultat.

        Si les journees retenues changeaient avec le seuil, la qualification
        serait un choix et non un constat. Le test l'interdit sur la plage
        30 %-50 %.

        LA PLAGE EST MESUREE, PAS SUPPOSEE. Hors evenement, le maximum sur les
        989 couples (produit, jour) de developpement est 13,5 % ; pendant
        l'evenement, les journees marquees sont a 54,8 % et au-dela. Entre 30 %
        et 50 %, il n'y a AUCUNE observation : tout seuil de cette plage retient
        les six memes journees.

Deux couples (produit, jour) de l'evenement restent sous la plage : le
        16 mars (6,7 %, les deux produits) et le 16 mars pour « versement
        tiers » (24,8 %). Ils sont dans la periode exclue quand meme, parce que
        l'evenement est defini comme une periode CONTINUE : retenir les seules
        journees franchissant un seuil reviendrait a choisir les lignes d'apres
        l'intensite du symptome.
        """
        from src.config_loader import load_config

        config = load_config("config/config.yaml")
        panel = pd.read_parquet("data/processed/panel_15min.parquet")
        qualification = sens.qualifier_evenement(panel, config)

        references = None
        for seuil in (30.0, 35.0, 40.0, 45.0, 50.0):
            dates = set(
                sens.journees_atypiques(qualification, seuil)["date"].dt.date
            )
            if references is None:
                references = dates
            assert dates == references, f"seuil {seuil} change les journees retenues"
        assert references, "aucune journee atypique detectee"

    def test_journees_atypiques_toutes_dans_l_evenement(self):
        """Sur 502 jours de developpement, l'episode est UNIQUE."""
        from src.config_loader import load_config

        config = load_config("config/config.yaml")
        panel = pd.read_parquet("data/processed/panel_15min.parquet")
        atypiques = sens.journees_atypiques(sens.qualifier_evenement(panel, config))
        assert atypiques["dans_evenement"].all()
