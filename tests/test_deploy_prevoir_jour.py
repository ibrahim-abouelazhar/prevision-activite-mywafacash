"""Wrapper de production de la maille JOUR : `deploy\\prevoir_jour.bat` (C3).

CE QUI EST REELLEMENT EXERCE
----------------------------
Le `.bat` est EXECUTE, pas seulement relu. Les garde-fous de configuration
tombent avant tout appel Python, donc ils s'exercent sans SQL ni interpreteur
reel. Pour les chemins qui vont jusqu'au bout, `MYWAFACASH_PYTHON` designe un
faux interpreteur — un `.cmd` qui sort sur le code demande — ce qui permet de
verifier la PROPAGATION des codes 0 / 1 / 2 / autre sans jamais toucher a une
base : `scripts\\prevoir_jour.py` n'est pas execute.

Aucun test n'installe de tache Windows, n'ouvre SQL, ni n'ecrit dans le depot :
tout se passe dans `tmp_path`, journaux compris.

CE QUI N'EST PAS TESTE ICI
--------------------------
Le CLI lui-meme (`--flux` obligatoire, refus du flux de demo, codes de retour)
a sa propre suite : `test_prevoir_jour_cli.py`. Ici, on ne teste que
l'enveloppe : configuration, journal, code de retour.
"""

from __future__ import annotations

import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

RACINE = Path(__file__).resolve().parents[1]
WRAPPER = RACINE / "deploy" / "prevoir_jour.bat"
TACHE = RACINE / "deploy" / "MyWafacash-PrevisionJour.xml"
MODELE_ENV = RACINE / "deploy" / ".env.exemple"

FLUX_PROD = "production"
FLUX_DEMO = "demo_p8_6a"

windows_seulement = pytest.mark.skipif(
    sys.platform != "win32", reason="wrapper .bat : Windows uniquement"
)


# ---------------------------------------------------------------------------
# Outillage
# ---------------------------------------------------------------------------


def faux_python(dossier: Path, code: int) -> Path:
    """Faux interpreteur : repond a `-c` puis sort sur `code`.

    Le wrapper demande d'abord la date du jour (`python -c ...`) ; ce double
    doit donc y repondre, sinon le wrapper refuse avant d'appeler le script.
    """
    chemin = dossier / "faux_python.cmd"
    chemin.write_text(
        "@echo off\r\n"
        'if "%~1"=="-c" (\r\n'
        "    echo 2026-09-11\r\n"
        "    exit /b 0\r\n"
        ")\r\n"
        "echo faux interpreteur : %*\r\n"
        f"exit /b {code}\r\n",
        encoding="ascii",
    )
    return chemin


def lancer(tmp_path: Path, flux=None, code_python=0, **extra):
    """Execute le wrapper dans un environnement MAITRISE, et rend (code, log).

    Toutes les variables du projet sont effacees avant d'ajouter celles du
    test : l'environnement du developpeur ne doit pas decider du resultat.
    """
    env = {k: v for k, v in os.environ.items() if not k.startswith("MYWAFACASH_")}
    env["MYWAFACASH_LOG_DIR"] = str(tmp_path / "logs")
    # Fichier de configuration VIDE et dedie : sans cela, un `deploy\.env`
    # present sur la machine de l'exploitant rendrait ces tests dependants de
    # sa configuration locale.
    # Nom DISTINCT de celui qu'emploient les tests de configuration : ecrire
    # ici `config.env` ecraserait le fichier qu'un test vient de composer, et
    # le test passerait pour une raison qui n'est pas la sienne.
    vide = tmp_path / "config_par_defaut.env"
    vide.write_text("# vide\r\n", encoding="ascii")
    env["MYWAFACASH_ENV_FILE"] = str(vide)
    env["MYWAFACASH_PYTHON"] = str(faux_python(tmp_path, code_python))
    if flux is not None:
        env["MYWAFACASH_BATCH_FLUX"] = flux
    env.update(extra)

    acheve = subprocess.run(
        ["cmd", "/c", str(WRAPPER)],
        check=False,  # le code de retour EST l'objet du test
        capture_output=True,
        text=True,
        env=env,
        cwd=str(tmp_path),
    )
    journaux = sorted((tmp_path / "logs").glob("prevoir_jour_*.log"))
    contenu = (
        journaux[0].read_text(encoding="utf-8", errors="replace") if journaux else ""
    )
    return acheve.returncode, acheve.stdout + acheve.stderr + contenu


# ===========================================================================
# 1. Configuration : le flux ne peut etre ni absent, ni la demo
# ===========================================================================


@windows_seulement
def test_flux_absent_refuse_en_code_2(tmp_path):
    code, sortie = lancer(tmp_path, flux=None)
    assert code == 2
    assert "MYWAFACASH_BATCH_FLUX" in sortie


@windows_seulement
def test_aucun_flux_par_defaut_n_est_applique(tmp_path):
    """Le refus doit etre TOTAL : pas de repli discret sur la demo."""
    code, sortie = lancer(tmp_path, flux=None)
    assert code == 2
    assert "prevoir_jour.py" not in sortie, "le script a ete appele malgre le refus"


@windows_seulement
def test_flux_demo_refuse_en_code_2(tmp_path):
    code, sortie = lancer(tmp_path, flux=FLUX_DEMO)
    assert code == 2
    assert FLUX_DEMO in sortie


@windows_seulement
def test_flux_demo_refuse_quelle_que_soit_la_casse(tmp_path):
    """`Demo_P8_6A` est le meme flux ; la comparaison est insensible a la casse."""
    assert lancer(tmp_path, flux="Demo_P8_6A")[0] == 2


@windows_seulement
def test_architecture_incoherente_refusee(tmp_path):
    code, sortie = lancer(
        tmp_path, flux=FLUX_PROD, MYWAFACASH_BATCH_ARCHITECTURE="historique"
    )
    assert code == 2
    assert "historique" in sortie


@windows_seulement
def test_interpreteur_introuvable_refuse_en_code_2(tmp_path):
    env_absent = {"MYWAFACASH_PYTHON": str(tmp_path / "inexistant.exe")}
    code, sortie = lancer(tmp_path, flux=FLUX_PROD, **env_absent)
    assert code == 2
    assert "introuvable" in sortie


# ===========================================================================
# 2. Flux de production : accepte, et codes de retour PROPAGES
# ===========================================================================


@windows_seulement
def test_flux_production_accepte_et_code_0(tmp_path):
    code, sortie = lancer(tmp_path, flux=FLUX_PROD, code_python=0)
    assert code == 0
    assert FLUX_PROD in sortie


@windows_seulement
def test_code_1_propage_et_qualifie_de_refus_metier(tmp_path):
    """R6 arrive ici. Le code doit remonter TEL QUEL au Planificateur."""
    code, sortie = lancer(tmp_path, flux=FLUX_PROD, code_python=1)
    assert code == 1
    assert "RESULTAT 1" in sortie
    assert "mm56" in sortie


@windows_seulement
def test_code_2_du_script_propage(tmp_path):
    code, sortie = lancer(tmp_path, flux=FLUX_PROD, code_python=2)
    assert code == 2
    assert "RESULTAT 2" in sortie


@windows_seulement
def test_code_inattendu_propage_tel_quel(tmp_path):
    code, sortie = lancer(tmp_path, flux=FLUX_PROD, code_python=9)
    assert code == 9
    assert "INATTENDUE" in sortie


@windows_seulement
def test_l_architecture_est_posee_a_temps_reel(tmp_path):
    code, sortie = lancer(tmp_path, flux=FLUX_PROD)
    assert code == 0
    assert "architecture: temps_reel" in sortie


@windows_seulement
def test_le_flux_du_processus_prime_sur_le_fichier(tmp_path):
    """Le fichier ne remplit que les trous : un rejeu manuel reste possible."""
    config = tmp_path / "config.env"
    config.write_text(f"MYWAFACASH_BATCH_FLUX={FLUX_DEMO}\r\n", encoding="ascii")
    code, sortie = lancer(tmp_path, flux=FLUX_PROD, MYWAFACASH_ENV_FILE=str(config))
    assert code == 0
    assert FLUX_PROD in sortie


@windows_seulement
def test_le_fichier_de_configuration_alimente_le_flux(tmp_path):
    """Et inversement : sans variable posee, le fichier fournit bien le flux."""
    config = tmp_path / "config.env"
    config.write_text(
        f"# commentaire ignore\r\nMYWAFACASH_BATCH_FLUX={FLUX_PROD}\r\n",
        encoding="ascii",
    )
    code, sortie = lancer(tmp_path, flux=None, MYWAFACASH_ENV_FILE=str(config))
    assert code == 0
    assert FLUX_PROD in sortie


@windows_seulement
def test_un_journal_date_est_ecrit(tmp_path):
    lancer(tmp_path, flux=FLUX_PROD)
    journaux = list((tmp_path / "logs").glob("prevoir_jour_2026-09-11.log"))
    assert len(journaux) == 1, "un journal par jour, nomme en date ISO"
    assert "demarrage" in journaux[0].read_text(encoding="utf-8", errors="replace")


# ===========================================================================
# 3. `--forcer` n'est JAMAIS automatique
# ===========================================================================


@windows_seulement
def test_forcer_n_est_pas_passe_au_script(tmp_path):
    """Le faux interpreteur reproduit ses arguments : `--forcer` ne doit pas y etre."""
    code, sortie = lancer(tmp_path, flux=FLUX_PROD)
    assert code == 0
    assert "--flux" in sortie and FLUX_PROD in sortie
    assert "--forcer" not in sortie


def test_le_wrapper_ne_contient_pas_forcer():
    """Garde de principe, lisible sans Windows : le mot ne doit pas etre EMIS.

    Il apparait dans les commentaires d'explication ; ce qui est interdit,
    c'est qu'il figure dans la ligne d'appel.
    """
    appel = [
        ligne
        for ligne in WRAPPER.read_text(encoding="utf-8").splitlines()
        if "prevoir_jour.py" in ligne and not ligne.strip().startswith("rem")
    ]
    assert len(appel) == 1, "une seule ligne doit appeler le script"
    assert "--forcer" not in appel[0]
    assert "--ecrire" in appel[0]


def test_le_wrapper_ne_contient_aucune_valeur_d_entreprise():
    """Aucun serveur, base ou flux reel ne doit etre fige dans le depot."""
    texte = WRAPPER.read_text(encoding="utf-8")
    assert "MYWAFACASH_SQL_SERVER=" not in texte
    assert "MYWAFACASH_BATCH_FLUX=" not in texte


def test_le_modele_de_configuration_ne_porte_aucun_secret():
    texte = MODELE_ENV.read_text(encoding="utf-8")
    assert "a_renseigner" in texte
    for ligne in texte.splitlines():
        if ligne.startswith("MYWAFACASH_SQL_PASSWORD"):
            pytest.fail("le modele ne doit porter aucun mot de passe actif")


# ===========================================================================
# 4. La definition de tache porte bien la configuration demandee
# ===========================================================================

ESPACE = {"t": "http://schemas.microsoft.com/windows/2004/02/mit/task"}


@pytest.fixture(scope="module")
def tache():
    return ET.parse(TACHE).getroot()


def test_la_tache_est_quotidienne_a_06h30(tache):
    debut = tache.find(".//t:CalendarTrigger/t:StartBoundary", ESPACE).text
    assert debut.endswith("T06:30:00")
    intervalle = tache.find(
        ".//t:CalendarTrigger/t:ScheduleByDay/t:DaysInterval", ESPACE
    ).text
    assert intervalle == "1"


def test_la_tache_rattrape_une_echeance_manquee(tache):
    """Serveur eteint a 06:30 : l'execution doit partir au rallumage."""
    assert tache.find(".//t:Settings/t:StartWhenAvailable", ESPACE).text == "true"


def test_la_tache_tourne_sans_session_ouverte(tache):
    """S4U : ni session interactive, ni mot de passe stocke."""
    assert tache.find(".//t:Principals/t:Principal/t:LogonType", ESPACE).text == "S4U"


def test_la_tache_ne_se_chevauche_pas(tache):
    assert (
        tache.find(".//t:Settings/t:MultipleInstancesPolicy", ESPACE).text
        == "IgnoreNew"
    )


def test_la_tache_appelle_le_wrapper_et_pas_python_directement(tache):
    """Passer par le wrapper est ce qui garantit garde-fous et journal."""
    commande = tache.find(".//t:Actions/t:Exec/t:Command", ESPACE).text
    assert commande.endswith("prevoir_jour.bat")
    assert "python" not in commande.lower()


def test_la_tache_ne_porte_aucun_compte_reel(tache):
    utilisateur = tache.find(".//t:Principals/t:Principal/t:UserId", ESPACE).text
    assert utilisateur == "DOMAINE\\compte_de_service"


def test_la_definition_est_lisible_dans_son_encodage_declare():
    """Declaration et encodage reel doivent coincider, sinon l'import echoue."""
    entete = TACHE.read_bytes()[:200].decode("utf-8", errors="replace")
    assert 'encoding="UTF-8"' in entete
