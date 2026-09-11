"""CLI de `scripts/prevoir_jour.py` : le flux ne peut plus etre implicite (C1).

LE RISQUE FERME ICI (R4 de l'audit de passage en production)
------------------------------------------------------------
Avant cette etape, `main()` appelait `prevoir()` sans flux. Le flux etait donc
resolu par `flux_batch()`, donc par `MYWAFACASH_BATCH_FLUX` — et cette variable
absente, par le flux de DEMONSTRATION. Une tache planifiee de production aurait
lu le watermark de la demo, declare clôturee une journee sans rapport, et servi
des previsions plausibles sur la mauvaise date. Aucune exception, aucun journal.
C'est ce defaut SILENCIEUX que ces tests rendent impossible.

CE QUI N'EST PAS RETESTE ICI
----------------------------
Les regles gelees de Classe 2, la densification journaliere, la forme des
lignes persistees et le calcul du watermark : aucun n'est touche par C1, et
chacun a deja sa suite (`test_historique_jour_p9_4.py`,
`test_ecrivain_predictions_p8_4.py`, `test_demo_jour_p9_9.py`).

AUCUN TEST N'OUVRE SQL. `prevoir` et l'ecrivain sont doubles : ce qui est
exerce est la DECISION du CLI — refuser, ou transmettre — pas la chaine.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import ClassVar

import pandas as pd
import pytest

RACINE = Path(__file__).resolve().parents[1]
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))

import scripts.prevoir_jour as cli

FLUX_PROD = "production"


# ---------------------------------------------------------------------------
# Outillage
# ---------------------------------------------------------------------------


class _Densification:
    """Le minimum que `_journaliser` lit. Aucune valeur metier n'y est jouee."""

    watermark = pd.Timestamp("2026-07-28 00:00:00")
    jours_grille: ClassVar[dict] = {}
    jours_reels: ClassVar[dict] = {}
    jours_zeros: ClassVar[dict] = {}
    jours_inconnus: ClassVar[dict] = {}
    jours_connus: ClassVar[dict] = {}
    premiere_observation: ClassVar[dict] = {}
    produits_absents: ClassVar[tuple] = ()


class _Resultat:
    """Resultat `ok` minimal, au format attendu par `_journaliser`."""

    def __init__(self, produit="Annulation cash express", statut="ok"):
        self.produit = produit
        self.strategie_code = "mm7"
        self.maille = "jour"
        self.statut = statut
        self.prediction = 12.0
        self.message = None


@pytest.fixture
def prevoir_espion(monkeypatch):
    """Remplace `prevoir` : enregistre ses arguments, n'ouvre rien.

    Le double est pose sur le MODULE, donc sur le symbole que `main` resout —
    espionner ailleurs laisserait la vraie fonction tourner et lire SQL.
    """
    vus: dict = {}

    def _faux(produit_ids=cli.PRODUITS_JOUR, source=None, date_cible=None, flux=None):
        vus["flux"] = flux
        vus["date_cible"] = date_cible
        cible = date_cible if date_cible is not None else pd.Timestamp("2026-07-29")
        return [_Resultat()], _Densification(), cible

    monkeypatch.setattr(cli, "prevoir", _faux)
    return vus


# ===========================================================================
# 1. `--flux` est obligatoire
# ===========================================================================


def test_flux_absent_refuse(prevoir_espion, capsys):
    """`argparse` refuse lui-meme, en sortie 2, et `prevoir` n'est pas appele."""
    with pytest.raises(SystemExit) as sortie:
        cli.main(["--ecrire"])
    assert sortie.value.code == 2
    assert "--flux" in capsys.readouterr().err
    assert vide(prevoir_espion)


def test_flux_vide_refuse(prevoir_espion, capsys):
    """`--flux ""` passe argparse mais pas le garde-fou : meme code de retour.

    Le cas n'est pas theorique : `--flux %MYWAFACASH_BATCH_FLUX%` dans un `.bat`
    ou la variable n'est pas posee arrive EXACTEMENT sous cette forme.
    """
    assert cli.main(["--flux", "   "]) == 2
    assert "REQUIS" in capsys.readouterr().err
    assert vide(prevoir_espion)


# ===========================================================================
# 2. Le flux de demonstration est refuse sauf autorisation explicite
# ===========================================================================


def test_flux_demo_refuse_sans_autorisation(prevoir_espion, capsys):
    assert cli.main(["--flux", cli.FLUX_DEMO]) == 2
    erreur = capsys.readouterr().err
    assert cli.FLUX_DEMO in erreur
    assert "DEMONSTRATION" in erreur
    assert vide(prevoir_espion), "aucune lecture ne doit avoir lieu apres un refus"


def test_flux_demo_accepte_si_autorise(prevoir_espion):
    assert cli.main(["--flux", cli.FLUX_DEMO, "--autoriser-flux-demo"]) == 0
    assert prevoir_espion["flux"] == cli.FLUX_DEMO


def test_le_flux_demo_est_celui_de_l_api(prevoir_espion):
    """La constante est REPRISE, pas recopiee : un ecart annulerait la garde."""
    from src.api.service_activite import FLUX_BATCH_DEFAUT

    assert cli.FLUX_DEMO == FLUX_BATCH_DEFAUT


# ===========================================================================
# 3. Flux de production : accepte, et TRANSMIS
# ===========================================================================


def test_flux_production_accepte_et_transmis(prevoir_espion):
    assert cli.main(["--flux", FLUX_PROD]) == 0
    assert prevoir_espion["flux"] == FLUX_PROD


def test_le_flux_est_nettoye_avant_transmission(prevoir_espion):
    """Espaces de bord retires : un `.bat` en produit facilement."""
    assert cli.main(["--flux", "  production  "]) == 0
    assert prevoir_espion["flux"] == FLUX_PROD


def test_la_variable_d_environnement_ne_prime_pas(prevoir_espion, monkeypatch):
    """`--flux` est la SEULE source. Sinon le garde-fou serait contournable."""
    monkeypatch.setenv("MYWAFACASH_BATCH_FLUX", "un_autre_flux")
    assert cli.main(["--flux", FLUX_PROD]) == 0
    assert prevoir_espion["flux"] == FLUX_PROD


def test_le_flux_est_journalise(prevoir_espion, capsys):
    """Une tache planifiee laisse un log ; le flux doit y etre lisible."""
    cli.main(["--flux", FLUX_PROD])
    assert FLUX_PROD in capsys.readouterr().out


# ===========================================================================
# 4. `--date` et `--forcer` : comportement PRESERVE
# ===========================================================================


def test_date_toujours_transmise_normalisee(prevoir_espion):
    assert cli.main(["--flux", FLUX_PROD, "--date", "2026-08-03"]) == 0
    assert prevoir_espion["date_cible"] == pd.Timestamp("2026-08-03")


def test_sans_date_la_cible_reste_deduite(prevoir_espion):
    """`None` transmis : c'est `prevoir` qui deduit, comme avant C1."""
    assert cli.main(["--flux", FLUX_PROD]) == 0
    assert prevoir_espion["date_cible"] is None


def test_lecture_seule_par_defaut(monkeypatch, prevoir_espion, capsys):
    """Sans `--ecrire`, aucun ecrivain n'est meme construit."""
    monkeypatch.setattr(cli, "EcrivainPredictions", _interdit("ecriture sans --ecrire"))
    assert cli.main(["--flux", FLUX_PROD]) == 0
    assert "lecture seule" in capsys.readouterr().out


def test_un_refus_bloque_l_ecriture_sans_forcer(monkeypatch, capsys):
    """Inchange : statut non `ok` + pas de `--forcer` => code 1, zero ecriture."""
    monkeypatch.setattr(cli, "prevoir", _prevoir_refus())
    monkeypatch.setattr(cli, "EcrivainPredictions", _interdit("ecriture d'un refus"))
    assert cli.main(["--flux", FLUX_PROD, "--ecrire"]) == 1
    assert "ECRITURE ANNULEE" in capsys.readouterr().out


def test_forcer_persiste_les_statuts_tels_quels(monkeypatch):
    """Inchange : `--forcer` ecrit, et le code de retour reste 1."""
    ecrits: dict = {}
    monkeypatch.setattr(cli, "prevoir", _prevoir_refus())
    monkeypatch.setattr(cli, "EcrivainPredictions", _ecrivain_double(ecrits))
    assert cli.main(["--flux", FLUX_PROD, "--ecrire", "--forcer"]) == 1
    assert len(ecrits["resultats"]) == 1


def test_ecriture_nominale(monkeypatch, prevoir_espion):
    ecrits: dict = {}
    monkeypatch.setattr(cli, "EcrivainPredictions", _ecrivain_double(ecrits))
    assert cli.main(["--flux", FLUX_PROD, "--ecrire"]) == 0
    assert ecrits["resultats"][0].statut == "ok"


def test_aucune_ecriture_possible_apres_un_refus_de_flux(monkeypatch, capsys):
    """Le refus tombe AVANT `prevoir` ET avant tout ecrivain. Garde de bout en bout."""
    monkeypatch.setattr(cli, "prevoir", _interdit("prevision sur flux refuse"))
    monkeypatch.setattr(
        cli, "EcrivainPredictions", _interdit("ecriture sur flux refuse")
    )
    assert cli.main(["--flux", cli.FLUX_DEMO, "--ecrire", "--forcer"]) == 2


# ===========================================================================
# 5. `valider_flux` isolement
# ===========================================================================


@pytest.mark.parametrize("mauvais", [None, "", "   ", "\t"])
def test_valider_flux_refuse_le_vide(mauvais):
    with pytest.raises(cli.FluxInvalide):
        cli.valider_flux(mauvais)


def test_valider_flux_refuse_la_demo_et_l_autorise_sur_demande():
    with pytest.raises(cli.FluxInvalide):
        cli.valider_flux(cli.FLUX_DEMO)
    assert cli.valider_flux(cli.FLUX_DEMO, autoriser_flux_demo=True) == cli.FLUX_DEMO


def test_valider_flux_rend_le_flux_nettoye():
    assert cli.valider_flux(" production ") == FLUX_PROD


# ===========================================================================
# 6. Non-regression : C1 ne couple pas la maille jour au temps reel
# ===========================================================================


def test_le_script_ne_mentionne_toujours_pas_le_worker():
    """Miroir local du test J03, qui vit cote worker. C1 ne doit pas le casser."""
    source = (RACINE / "scripts" / "prevoir_jour.py").read_text(encoding="utf-8")
    assert "worker_temps_reel" not in source
    assert "WorkerTempsReel" not in source


def test_prevoir_garde_son_flux_optionnel():
    """La SIGNATURE de `prevoir` est inchangee : le garde-fou est dans le CLI.

    `ScenarioDemo._prevoir_jour_si_cloture` appelle `prevoir(flux=...)`
    directement ; rendre le parametre obligatoire la casserait, et rendre le
    defaut refusant casserait `test_prevoir_transmet_le_flux_a_historique_jour_dense`.
    """
    import inspect

    parametres = inspect.signature(cli.prevoir).parameters
    assert parametres["flux"].default is None


# ---------------------------------------------------------------------------
# Petits doubles
# ---------------------------------------------------------------------------


def vide(vus: dict) -> bool:
    return vus == {}


def _interdit(quoi: str):
    def _leve(*_a, **_kw):
        raise AssertionError(f"interdit : {quoi}")

    return _leve


def _prevoir_refus():
    def _faux(**_kw):
        return (
            [_Resultat(statut="historique_insuffisant")],
            _Densification(),
            pd.Timestamp("2026-07-29"),
        )

    return _faux


def _ecrivain_double(journal: dict):
    class _Rapport:
        ecrites = 1
        ignorees_hors_maille = 0

    class _Ecrivain:
        def ecrire(self, resultats):
            journal["resultats"] = list(resultats)
            return _Rapport()

    return _Ecrivain
