"""Controle structurel de la table agregee d'inference (etape P5-A).

Ces tests ne construisent AUCUNE feature, n'entrainent AUCUN modele et
n'ouvrent pas le test scelle. Ils verifient uniquement que
`controler_table_agregee` reconnait une table conforme et refuse chacune des
formes non conformes qu'une source SQL peut produire.

Le cas central est la GRILLE INCOMPLETE : un `GROUP BY` ne renvoie que les
creneaux actifs, et l'absence des creneaux a zero fausse tous les decalages
sans lever la moindre erreur. C'est le seul defaut de ce contrat qui soit
entierement silencieux en aval, donc celui qui merite le plus de tests.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.inference.contrat_donnees import (
    COLONNE_CIBLE,
    COLONNE_INSTANT,
    COLONNE_PRODUIT,
    CRENEAUX_PAR_JOUR,
    HISTORIQUE_ML,
    PAS_PAR_MAILLE,
    controler_table_agregee,
)
from src.inference.exceptions import DonneesInvalides


def table_conforme(
    maille: str = "15min",
    jours: int = 30,
    produits: tuple[str, ...] = ("retrait", "versement propre"),
    debut: str = "2026-01-01",
) -> pd.DataFrame:
    """Table agregee complete : grille pleine, creneaux vides a zero."""
    pas = PAS_PAR_MAILLE[maille]
    n = jours * CRENEAUX_PAR_JOUR[maille]
    instants = pd.date_range(debut, periods=n, freq=pas)
    return pd.DataFrame(
        [
            {COLONNE_PRODUIT: p, COLONNE_INSTANT: t, COLONNE_CIBLE: 0}
            for p in produits
            for t in instants
        ]
    )


class TestTableConforme:
    """Une table bien formee doit passer sans anomalie ni avertissement."""

    @pytest.mark.parametrize("maille", ["15min", "heure"])
    def test_table_complete_est_conforme(self, maille: str) -> None:
        rapport = controler_table_agregee(table_conforme(maille), maille)
        assert rapport.conforme, rapport.anomalies
        assert not rapport.avertissements

    def test_fraicheur_exacte_est_conforme(self) -> None:
        """Derniere observation = instant prevu - 1 pas : c'est le cas nominal."""
        table = table_conforme("15min", jours=30)
        dernier = table[COLONNE_INSTANT].max()
        rapport = controler_table_agregee(
            table, "15min", instant_prevu=dernier + PAS_PAR_MAILLE["15min"]
        )
        assert rapport.conforme, rapport.anomalies


class TestGrilleIncomplete:
    """Le defaut central : les creneaux vides absents au lieu d'etre a zero."""

    def test_creneau_manquant_est_refuse(self) -> None:
        table = table_conforme("15min", jours=30)
        # On retire un seul creneau, comme le ferait un GROUP BY sur un creneau
        # sans transaction.
        ampute = table.drop(table.index[50]).reset_index(drop=True)

        rapport = controler_table_agregee(ampute, "15min")
        assert not rapport.conforme
        assert any("manquant" in a for a in rapport.anomalies)

    def test_journee_entiere_absente_est_refusee(self) -> None:
        """Une journee sans aucune transaction ne doit pas disparaitre."""
        table = table_conforme("15min", jours=30)
        jour = pd.Timestamp("2026-01-10")
        ampute = table[table[COLONNE_INSTANT].dt.normalize() != jour].reset_index(drop=True)

        rapport = controler_table_agregee(ampute, "15min")
        assert not rapport.conforme
        assert any(str(CRENEAUX_PAR_JOUR["15min"]) in a for a in rapport.anomalies)

    def test_trou_sur_un_seul_produit_est_detecte(self) -> None:
        """Le controle est PAR PRODUIT : un produit complet n'excuse pas l'autre."""
        table = table_conforme("15min", jours=30)
        cible = table[COLONNE_PRODUIT] == "retrait"
        index_a_retirer = table[cible].index[100]
        ampute = table.drop(index_a_retirer).reset_index(drop=True)

        rapport = controler_table_agregee(ampute, "15min")
        assert not rapport.conforme
        assert any(a.startswith("retrait") for a in rapport.anomalies)

    def test_creneau_desaligne_est_refuse(self) -> None:
        """Un horodatage a 10:07 n'appartient a aucune grille de 15 minutes."""
        table = table_conforme("15min", jours=30)
        table.loc[table.index[10], COLONNE_INSTANT] += pd.Timedelta(minutes=7)

        rapport = controler_table_agregee(table, "15min")
        assert not rapport.conforme
        assert any("alignes" in a for a in rapport.anomalies)

    def test_table_horaire_presentee_comme_15min_est_refusee(self) -> None:
        """Se tromper de maille laisse 3 creneaux sur 4 manquants."""
        rapport = controler_table_agregee(table_conforme("heure", jours=30), "15min")
        assert not rapport.conforme


class TestColonnesEtTypes:
    """Colonnes, types et unicite de la cle."""

    @pytest.mark.parametrize(
        "colonne", [COLONNE_PRODUIT, COLONNE_INSTANT, COLONNE_CIBLE]
    )
    def test_colonne_absente_est_refusee(self, colonne: str) -> None:
        table = table_conforme().drop(columns=[colonne])
        rapport = controler_table_agregee(table, "15min")
        assert not rapport.conforme
        assert "colonnes absentes" in rapport.anomalies[0]

    def test_instant_timezone_aware_est_refuse(self) -> None:
        """L'entrainement est en heure locale NAIVE : un fuseau change le sens."""
        table = table_conforme()
        table[COLONNE_INSTANT] = table[COLONNE_INSTANT].dt.tz_localize("Africa/Casablanca")

        rapport = controler_table_agregee(table, "15min")
        assert not rapport.conforme
        assert any("timezone-aware" in a for a in rapport.anomalies)

    def test_instant_texte_est_refuse(self) -> None:
        table = table_conforme()
        table[COLONNE_INSTANT] = table[COLONNE_INSTANT].astype(str)

        rapport = controler_table_agregee(table, "15min")
        assert not rapport.conforme
        assert any("datetime64" in a for a in rapport.anomalies)

    def test_cible_negative_est_refusee(self) -> None:
        table = table_conforme()
        table.loc[table.index[0], COLONNE_CIBLE] = -1

        rapport = controler_table_agregee(table, "15min")
        assert not rapport.conforme
        assert any("negatives" in a for a in rapport.anomalies)

    def test_doublon_de_cle_est_refuse(self) -> None:
        """Deux lignes pour (produit, slot_start) faussent les decalages."""
        table = table_conforme()
        double = pd.concat([table, table.iloc[[5]]], ignore_index=True)

        rapport = controler_table_agregee(double, "15min")
        assert not rapport.conforme
        assert any("doublon" in a for a in rapport.anomalies)

    def test_table_vide_est_refusee(self) -> None:
        vide = table_conforme().iloc[0:0]
        rapport = controler_table_agregee(vide, "15min")
        assert not rapport.conforme


class TestProfondeurHistorique:
    """Les deux seuils : calculabilite et contrat."""

    def test_historique_trop_court_est_refuse(self) -> None:
        """Sous `jours_calculables`, lag_1344 est NaN par construction."""
        court = table_conforme("15min", jours=5)
        rapport = controler_table_agregee(court, "15min")
        assert not rapport.conforme
        assert any("NaN par construction" in a for a in rapport.anomalies)

    def test_historique_intermediaire_avertit_sans_bloquer(self) -> None:
        """Entre 14 et 28 jours : calculable, mais sous le seuil contractuel."""
        seuils = HISTORIQUE_ML["15min"]
        intermediaire = table_conforme("15min", jours=20)
        rapport = controler_table_agregee(intermediaire, "15min")

        assert seuils["jours_calculables"] < 20 < seuils["jours_contractuels"]
        assert rapport.conforme, rapport.anomalies
        assert any("seuil contractuel" in a for a in rapport.avertissements)


class TestFraicheur:
    """Retard et fuite sont deux defauts distincts, tous deux bloquants."""

    def test_donnees_en_retard_sont_refusees(self) -> None:
        """Prevision de 08:00 avec des donnees s'arretant a 07:15 : refus."""
        table = table_conforme("15min", jours=30)
        dernier = table[COLONNE_INSTANT].max()
        # Trois creneaux de retard.
        prevu = dernier + 4 * PAS_PAR_MAILLE["15min"]

        rapport = controler_table_agregee(table, "15min", instant_prevu=prevu)
        assert not rapport.conforme
        assert any("retard" in a for a in rapport.anomalies)

    def test_donnees_incluant_la_cible_sont_refusees(self) -> None:
        """Une table contenant l'instant a prevoir est une fuite."""
        table = table_conforme("15min", jours=30)
        dernier = table[COLONNE_INSTANT].max()

        rapport = controler_table_agregee(table, "15min", instant_prevu=dernier)
        assert not rapport.conforme
        assert any("fuite" in a for a in rapport.anomalies)

    def test_fraicheur_sautee_si_instant_absent(self) -> None:
        """Sans `instant_prevu`, aucun controle de fraicheur n'est fait."""
        rapport = controler_table_agregee(table_conforme("15min", jours=30), "15min")
        assert rapport.conforme


class TestInterface:
    """Comportement du drapeau `lever` et des mailles admises."""

    def test_lever_produit_une_exception_du_projet(self) -> None:
        court = table_conforme("15min", jours=5)
        with pytest.raises(DonneesInvalides, match="non conforme"):
            controler_table_agregee(court, "15min", lever=True)

    def test_lever_ne_leve_pas_sur_table_conforme(self) -> None:
        rapport = controler_table_agregee(
            table_conforme("15min", jours=30), "15min", lever=True
        )
        assert rapport.conforme

    def test_maille_jour_est_refusee(self) -> None:
        """La maille jour releve des regles de Classe 2, pas de ce contrat."""
        with pytest.raises(ValueError, match="Classe 2"):
            controler_table_agregee(table_conforme(), "jour")

    def test_controle_ne_modifie_pas_la_table(self) -> None:
        """Le controle constate, il ne repare pas."""
        table = table_conforme("15min", jours=30)
        avant = table.copy()
        controler_table_agregee(table, "15min")
        pd.testing.assert_frame_equal(table, avant)
