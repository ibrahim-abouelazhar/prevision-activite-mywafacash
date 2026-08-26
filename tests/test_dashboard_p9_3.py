"""Tests du dashboard Flask (etape P9-3).

Ce que ces tests verifient, et ce qu'ils NE verifient pas
---------------------------------------------------------
Ils portent sur le SERVEUR du dashboard et sur le CONTRAT que son client
JavaScript doit respecter. Ils ne pilotent pas de navigateur : la fidelite
visuelle a ete controlee par capture d'ecran (voir `docs/p9_3_dashboard.md`),
ce qu'un test automatique ne remplace pas.

Trois familles de controles :

1. **Isolation SQL** — le dashboard ne doit contenir AUCUN acces a la base.
   C'est l'exigence structurante de l'etape : verifiee sur le source, pas
   promise en commentaire.
2. **Relais** — les reponses de l'API P9-2 (succes comme erreurs) sont
   transmises telles quelles, sans reinterpretation.
3. **Traitement de `null` et de `0`** — la regle la plus facile a casser et la
   plus couteuse : un `null` transforme en `0` fait apparaitre une activite
   nulle la ou il n'y a pas de mesure. Verifiee a la fois sur le corps relaye
   et sur le source JavaScript.

Les tests de l'API P9-2 (`tests/test_api_p9_2.py`) restent la reference pour la
couche de lecture ; ils ne sont pas redits ici.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from dashboard import app as module_dashboard

RACINE = Path(__file__).resolve().parents[1]
DOSSIER_DASHBOARD = RACINE / "dashboard"
SOURCE_JS = DOSSIER_DASHBOARD / "static" / "js" / "dashboard.js"
SOURCE_HTML = DOSSIER_DASHBOARD / "templates" / "index.html"
SOURCE_CSS = DOSSIER_DASHBOARD / "static" / "css" / "dashboard.css"
SOURCE_APP = DOSSIER_DASHBOARD / "app.py"


# ---------------------------------------------------------------------------
# Doubles : une API P9-2 simulee, pour ne dependre ni du reseau ni de SQL
# ---------------------------------------------------------------------------


class _ReponseDouble:
    """Imite l'objet rendu par `urllib.request.urlopen`."""

    def __init__(self, corps: bytes, statut: int = 200):
        self._corps = corps
        self.status = statut
        self.headers = {"Content-Type": "application/json"}

    def read(self) -> bytes:
        return self._corps

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False


@pytest.fixture
def client():
    return module_dashboard.creer_app().test_client()


@pytest.fixture
def api_simulee(monkeypatch):
    """Branche une fausse API P9-2 et journalise les URL demandees."""
    appels: list[str] = []
    etat = {"corps": {"series": []}, "statut": 200}

    def _faux_urlopen(requete, timeout=None):
        appels.append(requete.full_url)
        corps = json.dumps(etat["corps"], ensure_ascii=False).encode("utf-8")
        return _ReponseDouble(corps, etat["statut"])

    monkeypatch.setattr(module_dashboard.urllib.request, "urlopen", _faux_urlopen)
    return {"appels": appels, "etat": etat}


# ---------------------------------------------------------------------------
# 1. Isolation SQL — l'exigence structurante de l'etape
# ---------------------------------------------------------------------------


def test_01_aucun_acces_sql_dans_le_source_du_dashboard():
    """Aucun fichier du dashboard ne nomme pyodbc, la connexion ou les tables.

    Le controle porte sur le SOURCE et non sur le comportement observe : une
    connexion SQL ouverte dans une branche rarement prise ne serait pas
    detectee par un test fonctionnel, mais l'est ici.
    """
    interdits = (
        "pyodbc",
        "database.connexion",
        "database/connexion",
        "monitoring_activite_produits",
        "monitoring_predictions",
        "monitoring_profils_produits",
        "SQLEXPRESS",
        "MyWafacash_Dev",
    )

    fichiers = [
        SOURCE_APP,
        SOURCE_JS,
        SOURCE_HTML,
        SOURCE_CSS,
    ]
    for fichier in fichiers:
        texte = fichier.read_text(encoding="utf-8")
        for motif in interdits:
            # Les mentions en commentaire disent precisement ce qui est
            # INTERDIT : on ne cherche donc que le code, commentaires retires.
            code = _sans_commentaires(texte, fichier.suffix)
            assert motif not in code, (
                f"{fichier.name} contient {motif!r} hors commentaire : "
                f"le dashboard doit passer exclusivement par l'API P9-2"
            )


def _sans_commentaires(texte: str, extension: str) -> str:
    """Retire les commentaires, pour ne controler que le code executable."""
    if extension == ".py":
        # Docstrings de module/fonction et commentaires `#`.
        texte = re.sub(r'""".*?"""', "", texte, flags=re.DOTALL)
        texte = re.sub(r"#[^\n]*", "", texte)
    elif extension == ".js":
        texte = re.sub(r"/\*.*?\*/", "", texte, flags=re.DOTALL)
        texte = re.sub(r"//[^\n]*", "", texte)
    elif extension == ".css":
        texte = re.sub(r"/\*.*?\*/", "", texte, flags=re.DOTALL)
    elif extension == ".html":
        texte = re.sub(r"<!--.*?-->", "", texte, flags=re.DOTALL)
    return texte


def test_02_le_module_dashboard_n_importe_pas_la_connexion(client):
    """Importer le dashboard ne doit charger aucun module de base de donnees."""
    import sys

    # `dashboard.app` est deja importe en tete de fichier ; si son import avait
    # tire `pyodbc`, le module serait present.
    assert "dashboard.app" in sys.modules
    charge_par_le_dashboard = module_dashboard.__dict__
    for interdit in ("pyodbc", "connexion", "parametres"):
        assert interdit not in charge_par_le_dashboard, (
            f"le dashboard expose {interdit!r} : acces SQL suspecte"
        )


# ---------------------------------------------------------------------------
# 2. Demarrage et page
# ---------------------------------------------------------------------------


def test_03_flask_demarre_et_sert_la_page(client):
    reponse = client.get("/")
    assert reponse.status_code == 200
    page = reponse.get_data(as_text=True)
    assert "Wafacash Monitoring" in page


def test_04_la_page_ne_contient_aucune_donnee_metier(client):
    """Le HTML est servi VIDE : aucun produit, aucune serie n'y est injecte.

    Garantit qu'il n'existe qu'UN chemin de donnees (le `fetch`), donc pas de
    second rendu susceptible de diverger.
    """
    page = client.get("/").get_data(as_text=True)
    assert "CMI TO WALLET" not in page
    assert "lgbm_15min" not in page
    assert "series" not in page


def test_05_la_page_reference_les_zones_de_la_capture(client):
    """Header, filtres, graphique et zone d'information sont presents."""
    page = client.get("/").get_data(as_text=True)
    for ancre in (
        "Wafacash Monitoring",   # marque du header
        "Monitoring Par :",      # bandeau geographique
        "Pays", "Région", "Ville",
        "Produit", "Plage horaire", "Date de référence", "Nombre de semaines",
        "graphique",             # canevas
    ):
        assert ancre in page, f"zone absente de la page : {ancre!r}"


# ---------------------------------------------------------------------------
# 3. Relais vers l'API P9-2
# ---------------------------------------------------------------------------


def test_06_produits_est_relaye(client, api_simulee):
    api_simulee["etat"]["corps"] = {
        "produits": [
            {
                "produit_id": 10,
                "libelle": "CMI TO WALLET",
                "statut_perimetre": "actif",
                "strategie_code": "lgbm_15min",
                "niveau_agregation": "15min",
            }
        ]
    }
    reponse = client.get("/api/produits")
    assert reponse.status_code == 200
    assert reponse.get_json()["produits"][0]["produit_id"] == 10
    assert api_simulee["appels"][-1].endswith("/api/produits")


def test_07_activite_transmet_les_parametres(client, api_simulee):
    client.get("/api/activite?produit_id=10&date=2026-05-01")
    url = api_simulee["appels"][-1]
    assert "produit_id=10" in url
    assert "date=2026-05-01" in url
    assert url.startswith(module_dashboard.URL_API)


def test_08_les_erreurs_de_l_api_sont_transmises_telles_quelles(client, monkeypatch):
    """400/404/503 gardent leur code ET leur corps : jamais convertis en 500."""
    import urllib.error

    for code, nom in ((400, "date_invalide"), (404, "produit_inexistant"), (503, "erreur_sql")):
        corps = json.dumps({"erreur": {"code": nom, "message": "detail"}}).encode()

        def _leve(requete, timeout=None, _corps=corps, _code=code):
            raise urllib.error.HTTPError(
                requete.full_url, _code, nom, {"Content-Type": "application/json"},
                __import__("io").BytesIO(_corps),
            )

        monkeypatch.setattr(module_dashboard.urllib.request, "urlopen", _leve)
        reponse = client.get("/api/activite?produit_id=1&date=2026-05-01")
        assert reponse.status_code == code
        assert reponse.get_json()["erreur"]["code"] == nom


def test_09_api_injoignable_donne_un_503_explicite(client, monkeypatch):
    """API eteinte : message actionnable, jamais une reponse vide silencieuse."""
    import urllib.error

    def _leve(requete, timeout=None):
        raise urllib.error.URLError("connexion refusee")

    monkeypatch.setattr(module_dashboard.urllib.request, "urlopen", _leve)
    reponse = client.get("/api/activite?produit_id=10&date=2026-05-01")
    assert reponse.status_code == 503
    corps = reponse.get_json()
    assert corps["erreur"]["code"] == "api_injoignable"
    assert "src.api.app" in corps["erreur"]["message"]


def test_10_une_route_non_relayee_est_refusee(client, api_simulee):
    """Le relais a une liste FERMEE : il n'est pas un proxy ouvert."""
    reponse = client.get("/api/n_importe_quoi")
    assert reponse.status_code == 404
    assert reponse.get_json()["erreur"]["code"] == "route_inconnue"
    assert api_simulee["appels"] == []


# ---------------------------------------------------------------------------
# 4. `null` et `0` — la regle la plus facile a casser
# ---------------------------------------------------------------------------


def test_11_null_et_zero_traversent_le_relais_sans_alteration(client, api_simulee):
    """`null` reste `null`, `0` reste `0`, la prediction garde ses decimales."""
    api_simulee["etat"]["corps"] = {
        "produit": {
            "produit_id": 10, "libelle": "CMI TO WALLET",
            "niveau_agregation": "15min", "statut_perimetre": "actif",
            "strategie_code": "lgbm_15min",
        },
        "contexte": {"date_plage": "2026-05-01", "fraicheur": {}},
        "series": [
            {"plage_horaire_id": 1, "reel": 0, "prediction": None, "profil": None},
            {"plage_horaire_id": 2, "reel": None, "prediction": 0.0, "profil": None},
            {"plage_horaire_id": 3, "reel": 5,
             "prediction": 1.0250468700244084, "profil": None},
        ],
    }
    series = client.get("/api/activite?produit_id=10&date=2026-05-01").get_json()["series"]

    # Un zero MESURE reste un zero.
    assert series[0]["reel"] == 0
    # Une ABSENCE reste une absence — et n'est pas devenue 0.
    assert series[1]["reel"] is None
    # Une prediction nulle EN VALEUR n'est pas une absence.
    assert series[2]["prediction"] == pytest.approx(1.0250468700244084)
    assert series[1]["prediction"] == 0.0


def test_12_le_relais_ne_reecrit_pas_les_flottants(client, api_simulee):
    """Le corps est recopie en octets : la derniere decimale ne bouge pas."""
    valeur = 1.0250468700244084
    api_simulee["etat"]["corps"] = {"series": [{"prediction": valeur}]}
    brut = client.get("/api/activite?produit_id=10&date=2026-05-01").get_data(as_text=True)
    assert repr(valeur) in brut or str(valeur) in brut


def test_13_le_javascript_ne_convertit_jamais_null_en_zero():
    """Aucune des trois ecritures qui transforment une absence en zero.

    `?? 0`, `|| 0` et `Number(null)` sont recherchees dans le code, hors
    commentaires (les commentaires les citent justement pour les interdire).
    """
    code = _sans_commentaires(SOURCE_JS.read_text(encoding="utf-8"), ".js")
    for motif in ("?? 0", "|| 0", "Number(null)", "fillna"):
        assert motif not in code, (
            f"le client contient {motif!r} : une absence deviendrait un zero"
        )


def test_14_le_javascript_interrompt_la_courbe_sur_une_absence():
    """`spanGaps: false` : un trou reste un trou, la courbe ne l'enjambe pas."""
    code = SOURCE_JS.read_text(encoding="utf-8")
    assert "spanGaps: false" in code
    assert "spanGaps: true" not in code


# ---------------------------------------------------------------------------
# 5. Mailles et perimetre — cote client
# ---------------------------------------------------------------------------


def test_15_le_client_ne_fabrique_aucun_creneau_horaire():
    """Les heures viennent de `heure_debut`/`heure_fin`, jamais du numero.

    Un `slot * 15` calcule ici serait faux a la maille `heure` et absurde a la
    maille `jour` : le contrat (§20.4) impose d'utiliser les bornes stockees.
    """
    code = _sans_commentaires(SOURCE_JS.read_text(encoding="utf-8"), ".js")
    assert "heure_debut" in code, "les heures doivent venir de l'API"
    for motif in ("* 15", "*15", "* 900", "plage_horaire_id * "):
        assert motif not in code, (
            f"le client calcule un horaire ({motif!r}) au lieu de lire l'API"
        )


def test_16_le_client_gere_les_trois_mailles():
    """`15min`, `heure` et `jour` sont traitees, sans supposer 96 creneaux."""
    code = SOURCE_JS.read_text(encoding="utf-8")
    assert '"jour"' in code, "la maille jour doit etre traitee a part"
    # Aucun nombre de creneaux code en dur.
    code_nu = _sans_commentaires(code, ".js")
    for motif in ("96", "1..96", "24 creneaux"):
        assert motif not in code_nu, f"nombre de creneaux code en dur : {motif!r}"


def test_17_le_client_masque_prevision_et_profil_hors_perimetre():
    """Hors perimetre : le reel est trace, pas la prevision ni le profil."""
    code = SOURCE_JS.read_text(encoding="utf-8")
    assert "hors_perimetre" in code
    assert "horsPerimetre" in code, (
        "le statut doit piloter la construction des series, "
        "et non etre devine a partir d'une prediction manquante"
    )


def test_18_aucun_seuil_n_est_implemente():
    """Les seuils sont explicitement hors perimetre de P9-3."""
    for fichier in (SOURCE_JS, SOURCE_CSS, SOURCE_HTML, SOURCE_APP):
        code = _sans_commentaires(
            fichier.read_text(encoding="utf-8"), fichier.suffix
        )
        for motif in ("seuil_jaune", "seuil_orange", "seuil_rouge"):
            assert motif not in code, (
                f"{fichier.name} implemente un seuil : hors perimetre de P9-3"
            )


def test_19_le_selecteur_produit_n_est_pas_code_en_dur():
    """Les 46 produits viennent de l'API, pas du HTML (demande §5)."""
    page = SOURCE_HTML.read_text(encoding="utf-8")
    for libelle in ("CMI TO WALLET", "Virement reçu", "Retour Cash Express"):
        assert libelle not in page, (
            f"{libelle!r} est ecrit dans le HTML : le selecteur doit etre "
            f"peuple par GET /api/produits"
        )
    assert "/api/produits" in SOURCE_JS.read_text(encoding="utf-8")


def test_20_un_etat_de_chargement_et_d_erreur_existe():
    """Un graphique vide n'est jamais affiche en silence (demande §14)."""
    code = SOURCE_JS.read_text(encoding="utf-8")
    assert "Chargement" in code
    assert "afficherEtat" in code
    assert "Aucune donnée pour cette journée" in code
