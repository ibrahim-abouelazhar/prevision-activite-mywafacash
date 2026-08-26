"""Tests de P5-F : verrouillage de l'horizon et couverture du calendrier.

Deux verrous independants, reunis parce qu'ils repondent a la meme question :
« sur quoi le predicteur est-il autorise a se prononcer ? »

    - en TEMPS D'AVANCE : uniquement t+1 (partie A) ;
    - en TEMPS CALENDAIRE : uniquement la plage reellement decrite par le
      referentiel, bornee par la plus prudente des origines (parties C a F).

Le principe est celui du projet : on teste ce que le code REFUSE, et on teste
qu'aucune date n'est ecrite en dur — un referentiel etendu doit suffire.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pandas as pd
import pytest

from src.calendar.calendrier_maroc import (
    charger_referentiel_calendaire,
    couverture_par_origine,
    fin_couverture_prudente,
)
from src.config_loader import load_config
from src.inference.features_inference import controler_couverture_calendaire
from src.inference.types import HORIZON_SUPPORTE, DemandePrevision

INSTANT = pd.Timestamp("2026-04-15 10:15")


@pytest.fixture(scope="module")
def config():
    return load_config()


@pytest.fixture(scope="module")
def referentiel(config):
    return charger_referentiel_calendaire(config)


def referentiel_vide() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "nom": pd.Series(dtype="string"),
            "date_debut": pd.Series(dtype="datetime64[ns]"),
            "date_fin": pd.Series(dtype="datetime64[ns]"),
            "type": pd.Series(dtype="string"),
            "source": pd.Series(dtype="string"),
            "origine": pd.Series(dtype="string"),
        }
    )


def _ligne(nom: str, date: pd.Timestamp, origine: str) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "nom": nom,
                "date_debut": date,
                "date_fin": date,
                "type": "ferie_chome",
                "source": "test",
                "origine": origine,
            }
        ]
    )


# --- Partie A : horizon -------------------------------------------------------


class TestHorizon:
    """V1 : seule la valeur 1 est supportee, et le refus est explicite."""

    def test_horizon_un_est_accepte(self):
        assert DemandePrevision(produit="x", instant=INSTANT, horizon=1).horizon == 1

    def test_horizon_un_est_le_defaut(self):
        assert DemandePrevision(produit="x", instant=INSTANT).horizon == HORIZON_SUPPORTE

    @pytest.mark.parametrize("horizon", [0, 2, 3, 96, -1, -3])
    def test_tout_autre_horizon_est_refuse(self, horizon):
        with pytest.raises(ValueError):
            DemandePrevision(produit="x", instant=INSTANT, horizon=horizon)

    @pytest.mark.parametrize("horizon", [0, 2, -1])
    def test_le_message_nomme_la_seule_valeur_supportee(self, horizon):
        """Un refus muet obligerait l'appelant a deviner la regle."""
        with pytest.raises(ValueError, match=r"horizon=1 est supportee"):
            DemandePrevision(produit="x", instant=INSTANT, horizon=horizon)

    def test_le_message_ferme_la_decomposition_en_appels_successifs(self):
        """Le contournement naturel — boucler sur horizon=1 — est faux.

        Predire t+2 en rebouclant sur t+1 nourrirait les lags de t+2 avec une
        PREVISION prise pour une observation. Le message doit le dire, sinon
        l'appelant l'implementera de bonne foi.
        """
        with pytest.raises(ValueError, match=r"(?si)pas decomposable.*inventees"):
            DemandePrevision(produit="x", instant=INSTANT, horizon=2)

    def test_un_horizon_non_entier_reste_une_erreur_de_type(self):
        """La distinction TypeError / ValueError du contrat P1 est preservee."""
        with pytest.raises(TypeError):
            DemandePrevision(produit="x", instant=INSTANT, horizon=1.0)


# --- Parties C et F : couverture deduite du referentiel -----------------------


class TestCouvertureDeduite:
    def test_la_couverture_est_calculee_par_origine(self, referentiel):
        bornes = couverture_par_origine(referentiel)
        assert set(bornes) == {"civil", "religieux"}
        for debut, fin in bornes.values():
            assert debut <= fin

    def test_la_borne_prudente_est_le_minimum_des_bornes_hautes(self, referentiel):
        bornes = couverture_par_origine(referentiel)
        assert fin_couverture_prudente(referentiel) == min(
            fin for _, fin in bornes.values()
        )

    def test_la_borne_prudente_est_strictement_anterieure_au_max_global(
        self, referentiel
    ):
        """LE test qui justifie l'existence de la borne prudente.

        Si les deux origines s'arretaient au meme jour, la distinction serait
        theorique. Elle ne l'est pas : le calendrier civil, a date fixe, court
        plus loin que le religieux, mobile et date a l'observation.
        """
        assert fin_couverture_prudente(referentiel) < referentiel["date_fin"].max()

    def test_un_referentiel_vide_ne_couvre_rien(self):
        """Le cas degenere doit rendre « rien », jamais « tout »."""
        vide = referentiel_vide()
        assert couverture_par_origine(vide) == {}
        assert fin_couverture_prudente(vide) is None
        couvert, message = controler_couverture_calendaire(INSTANT, vide)
        assert not couvert and message


# --- Partie D : detection en inference ----------------------------------------


class TestControleDeCouverture:
    def test_une_date_interieure_est_couverte(self, referentiel):
        debut = referentiel["date_debut"].min()
        fin = fin_couverture_prudente(referentiel)
        milieu = debut + (fin - debut) / 2
        couvert, message = controler_couverture_calendaire(milieu, referentiel)
        assert couvert and message is None

    def test_la_derniere_date_connue_est_couverte(self, referentiel):
        """Borne INCLUSE : ce jour-la, les deux origines parlent encore."""
        fin = fin_couverture_prudente(referentiel)
        couvert, _ = controler_couverture_calendaire(fin, referentiel)
        assert couvert

    def test_le_lendemain_de_la_derniere_date_est_hors_couverture(self, referentiel):
        fin = fin_couverture_prudente(referentiel)
        couvert, message = controler_couverture_calendaire(
            fin + pd.Timedelta(days=1), referentiel
        )
        assert not couvert
        assert "depasse la couverture" in message

    def test_une_date_anterieure_au_referentiel_est_hors_couverture(self, referentiel):
        debut = referentiel["date_debut"].min()
        couvert, message = controler_couverture_calendaire(
            debut - pd.Timedelta(days=1), referentiel
        )
        assert not couvert and "precede" in message

    def test_l_heure_du_creneau_ne_change_pas_le_verdict(self, referentiel):
        """La couverture se juge au JOUR : 23:45 le dernier jour reste couvert."""
        fin = fin_couverture_prudente(referentiel)
        couvert, _ = controler_couverture_calendaire(
            fin + pd.Timedelta(hours=23, minutes=45), referentiel
        )
        assert couvert

    def test_le_message_nomme_les_bornes_de_chaque_origine(self, referentiel):
        """L'exploitant doit savoir QUEL fichier prolonger."""
        fin = fin_couverture_prudente(referentiel)
        _, message = controler_couverture_calendaire(
            fin + pd.Timedelta(days=1), referentiel
        )
        assert "civil" in message and "religieux" in message


# --- Partie E : maintenance future --------------------------------------------


class TestMaintenanceFuture:
    def test_ajouter_une_date_etend_la_couverture_sans_toucher_au_code(
        self, referentiel
    ):
        """LE test de la propriete de maintenance.

        On simule l'arrivee de nouvelles dates en ajoutant UNE ligne au
        referentiel charge, exactement comme le ferait une ligne de plus dans le
        CSV. Aucun appel a une fonction differente, aucun parametre
        supplementaire : la borne doit bouger d'elle-meme.
        """
        avant = fin_couverture_prudente(referentiel)
        nouvelle = avant + pd.Timedelta(days=400)
        etendu = pd.concat(
            [referentiel, _ligne("Evenement hypothetique", nouvelle, "religieux")],
            ignore_index=True,
        )
        assert fin_couverture_prudente(etendu) > avant

        # Et la date qui etait refusee juste avant devient acceptee.
        cible = avant + pd.Timedelta(days=1)
        assert not controler_couverture_calendaire(cible, referentiel)[0]
        assert controler_couverture_calendaire(cible, etendu)[0]

    def test_prolonger_le_seul_calendrier_civil_n_etend_PAS_la_couverture(
        self, referentiel
    ):
        """Le piege que la borne prudente existe pour eviter.

        Ajouter les feries civils de l'annee suivante — faciles, a date fixe —
        ne doit surtout pas faire croire que l'annee est couverte : les dates
        religieuses, elles, restent inconnues.
        """
        avant = fin_couverture_prudente(referentiel)
        loin = referentiel["date_fin"].max() + pd.Timedelta(days=365)
        etendu = pd.concat(
            [referentiel, _ligne("Ferie civil hypothetique", loin, "civil")],
            ignore_index=True,
        )
        assert fin_couverture_prudente(etendu) == avant

    def test_le_csv_reel_se_relit_sans_modification_de_python(self, tmp_path, config):
        """Scenario de maintenance grandeur nature (partie F.5).

        Copie temporaire du CSV religieux + une ligne : seul le FICHIER change,
        `charger_referentiel_calendaire` est rappele tel quel.
        """
        source = Path(config["chemins"]["feries_religieux"])
        copie = tmp_path / source.name
        nouvelle_date = "2099-01-15"
        ligne = ";".join(
            [
                "Evenement hypothetique",
                nouvelle_date,
                nouvelle_date,
                "ferie_chome",
                "test P5-F",
            ]
        )
        texte = source.read_text(encoding="utf-8").rstrip("\n")
        copie.write_text(texte + "\n" + ligne + "\n", encoding="utf-8")

        config_modifiee = {
            "chemins": {
                "feries_civils": config["chemins"]["feries_civils"],
                "feries_religieux": str(copie),
            }
        }
        etendu = charger_referentiel_calendaire(config_modifiee)
        bornes = couverture_par_origine(etendu)
        assert bornes["religieux"][1] == pd.Timestamp(nouvelle_date)
        # La borne prudente devient celle du calendrier civil, desormais la plus
        # courte : la logique du minimum joue bien dans les deux sens.
        assert fin_couverture_prudente(etendu) == bornes["civil"][1]


# --- Partie F.6 : aucune date en dur ------------------------------------------


def test_aucune_date_religieuse_n_est_codee_en_dur_dans_le_code_de_couverture():
    """Le referentiel doit rester l'unique source de verite.

    On interdit toute date ISO complete dans le CODE des deux modules touches.
    Les docstrings peuvent citer une date a titre d'illustration (et le font) :
    elles n'ont aucun effet a l'execution. Ce qui compte est qu'aucune chaine
    litterale evaluee n'en contienne.
    """
    motif = re.compile(r"\d{4}-\d{2}-\d{2}")
    for chemin in (
        Path("src/calendar/calendrier_maroc.py"),
        Path("src/inference/features_inference.py"),
    ):
        arbre = ast.parse(chemin.read_text(encoding="utf-8"))
        docstrings = {
            id(noeud.body[0].value)
            for noeud in ast.walk(arbre)
            if isinstance(
                noeud, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
            )
            and noeud.body
            and isinstance(noeud.body[0], ast.Expr)
            and isinstance(noeud.body[0].value, ast.Constant)
            and isinstance(noeud.body[0].value.value, str)
        }
        for noeud in ast.walk(arbre):
            if (
                isinstance(noeud, ast.Constant)
                and isinstance(noeud.value, str)
                and id(noeud) not in docstrings
            ):
                assert not motif.search(noeud.value), (
                    f"{chemin} ligne {noeud.lineno} : date en dur "
                    f"{noeud.value!r}. Le referentiel CSV est la seule source "
                    f"de verite des dates religieuses."
                )
