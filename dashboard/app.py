"""Dashboard Flask de restitution (etape P9-3).

    SQL Server  ->  API Flask P9-2  ->  Dashboard Flask  ->  navigateur

Ce module sert UNIQUEMENT une page et des fichiers statiques. Il ne contient
aucune logique metier, aucun calcul, aucune statistique et — point capital —
aucun acces a SQL Server.

Pourquoi aucune connexion SQL ici
---------------------------------
Le contrat de l'etape est explicite : le dashboard ne doit jamais importer
`pyodbc`, `database.connexion`, ni nommer les tables `monitoring_*`. Le seul
chemin vers la donnee est HTTP, vers l'API P9-2. Cette contrainte n'est pas une
preference de style : elle garantit qu'il n'existe qu'UNE definition de ce
qu'est le reel, la prevision et le profil (celle de l'API), et donc qu'aucune
seconde interpretation ne peut diverger silencieusement.

Le navigateur appelle-t-il l'API directement ?
----------------------------------------------
Non. Le JavaScript appelle ce serveur, qui relaie vers l'API (`_relayer`).
Deux raisons, aucune n'est cosmetique :

1. l'API P9-2 tourne sur un autre port ; un `fetch` direct depuis la page
   serait une requete cross-origin, refusee par le navigateur tant que l'API
   n'expose pas CORS — or modifier l'API P9-2 est hors perimetre de P9-3 ;
2. le relais est un tuyau, pas une couche : il recopie le JSON et le code HTTP
   TELS QUELS, sans lire le corps, sans remplir un `null`, sans arrondir. Il ne
   peut donc pas introduire de logique metier.

Lancement local :

    python -m dashboard.app          -> http://127.0.0.1:8050

L'API P9-2 doit tourner en parallele :

    python -m src.api.app            -> http://127.0.0.1:5000
"""

from __future__ import annotations

import json
import logging
import os
import urllib.error
import urllib.parse
import urllib.request

from flask import Flask, Response, render_template, request

logger = logging.getLogger(__name__)

#: Adresse de l'API P9-2. Surchargeable sans toucher au code, comme les
#: parametres SQL le sont pour l'API elle-meme.
URL_API = os.environ.get("MYWAFACASH_API_URL", "http://127.0.0.1:5000").rstrip("/")

#: Delai au-dela duquel l'API est declaree injoignable. Une lecture `15min`
#: rend au plus 96 creneaux : si cela prend plus de 30 s, quelque chose est
#: casse, et il vaut mieux le dire que faire patienter l'utilisateur.
DELAI_API = float(os.environ.get("MYWAFACASH_API_TIMEOUT", "30"))

#: Routes relayees, liste FERMEE. Un chemin non liste est refuse plutot que
#: transmis : le dashboard ne doit pas pouvoir servir de proxy ouvert vers
#: n'importe quelle route de l'API, presente ou future.
ROUTES_RELAYEES = ("produits", "activite", "creneau", "sante")


def _erreur_json(code_http: int, code: str, message: str) -> Response:
    """Erreur au MEME format que l'API, pour que le client n'ait qu'un cas.

    Si le relais rendait une erreur d'une autre forme, le JavaScript devrait
    savoir distinguer « erreur venue de l'API » de « erreur venue du relais ».
    Il n'a pas a le savoir.
    """
    corps = json.dumps(
        {"erreur": {"code": code, "message": message}}, ensure_ascii=False
    )
    return Response(corps, status=code_http, mimetype="application/json")


def _relayer(chemin: str, parametres: str) -> Response:
    """Recopie une reponse de l'API P9-2, corps et code HTTP inchanges.

    Le corps est transmis en OCTETS, jamais decode puis re-encode : un
    `json.loads` suivi d'un `json.dumps` reecrirait les flottants et pourrait
    deplacer la derniere decimale d'une prediction. Le contrat impose que la
    prediction soit recopiee telle quelle ; le relais respecte la meme regle.
    """
    url = f"{URL_API}/api/{chemin}"
    if parametres:
        url = f"{url}?{parametres}"

    requete = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(requete, timeout=DELAI_API) as reponse:
            corps = reponse.read()
            statut = reponse.status
            type_mime = reponse.headers.get("Content-Type", "application/json")
    except urllib.error.HTTPError as erreur:
        # 400/404/503 de l'API : ce sont des reponses METIER (produit inconnu,
        # date invalide, base injoignable). Elles sont transmises telles
        # quelles, avec leur code : les convertir en 500 detruirait
        # l'information dont le client a besoin pour son message.
        corps = erreur.read()
        return Response(
            corps,
            status=erreur.code,
            mimetype=erreur.headers.get("Content-Type", "application/json"),
        )
    except urllib.error.URLError as erreur:
        # L'API ne repond pas du tout (pas lancee, port ferme, delai depasse).
        # Ce cas est distinct d'une journee sans donnee, et doit le rester.
        logger.warning("API injoignable sur %s : %s", url, erreur.reason)
        return _erreur_json(
            503,
            "api_injoignable",
            f"API P9-2 injoignable sur {URL_API} ({erreur.reason}). "
            f"Lancer `python -m src.api.app`.",
        )

    return Response(corps, status=statut, mimetype=type_mime)


def creer_app() -> Flask:
    """Fabrique l'application du dashboard."""
    app = Flask(__name__)
    app.json.ensure_ascii = False
    app.json.sort_keys = False

    @app.get("/")
    def page():
        """La page unique du dashboard. Ne lit aucune donnee metier.

        Le HTML est servi VIDE de donnees : ni produits, ni series ne sont
        injectes au rendu. Tout arrive ensuite par `fetch`, ce qui garantit
        qu'il n'existe pas deux chemins de donnees (un au rendu, un a la mise
        a jour) susceptibles de diverger.
        """
        return render_template("index.html")

    @app.get("/api/<chemin>")
    def relais(chemin: str):
        """Relais vers l'API P9-2, sur une liste fermee de routes."""
        if chemin not in ROUTES_RELAYEES:
            return _erreur_json(
                404, "route_inconnue", f"route non relayee : /api/{chemin}"
            )
        return _relayer(chemin, request.query_string.decode("utf-8"))

    @app.errorhandler(404)
    def route_inconnue(_erreur_flask):
        if request.path.startswith("/api/"):
            return _erreur_json(
                404, "route_inconnue", f"route inconnue : {request.path}"
            )
        return _erreur_json(404, "page_inconnue", f"page inconnue : {request.path}")

    return app


def main() -> None:  # pragma: no cover - point d'entree manuel
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s | %(message)s")
    print("dashboard  : http://127.0.0.1:8050")
    print(f"API P9-2   : {URL_API}  (doit tourner : python -m src.api.app)")
    print("acces SQL  : AUCUN depuis ce processus")
    creer_app().run(host="127.0.0.1", port=8050, debug=False)


if __name__ == "__main__":  # pragma: no cover
    main()
