"""API Flask de restitution, READ-ONLY (etape P9-2).

    SQL Server  ->  API Flask  ->  Dashboard (etape suivante, non commencee)

Elle expose au futur dashboard, pour un produit et une journee, les trois
series deja calculees par le pipeline : le REEL observe, la PREVISION du
moteur, et le PROFIL historique. Elle ne calcule aucune statistique, ne produit
aucune prevision et ne touche a aucune logique ML.

READ-ONLY, au sens strict
-------------------------
Toutes les requetes vivent dans :mod:`src.api.lecture_dashboard` et sont des
`SELECT`. L'API n'emet jamais `INSERT`, `UPDATE`, `DELETE` ni `MERGE` dans les
tables du pipeline. Les connexions sont ouvertes sans `autocommit` et refermees
par le gestionnaire de contexte de `database.connexion` sans `commit` : meme une
ecriture accidentelle serait annulee.

Connexion
---------
Une seule facon de joindre SQL Server dans tout le projet :
`database/connexion.py`. L'API ne cree pas la sienne et ne lit aucun parametre
de connexion en propre — les surcharges `MYWAFACASH_SQL_*` restent le seul
levier local/production.

Lancement local :

    set FLASK_APP=src.api.app          (Windows / PowerShell : $env:FLASK_APP=...)
    flask run

ou directement :

    python -m src.api.app
"""

from __future__ import annotations

import datetime as dt
import logging

from flask import Flask, jsonify, request

from src.api.service_activite import (
    ArchitectureInvalide,
    CreneauIndisponible,
    DateInvalide,
    NiveauIncoherent,
    PlageInvalide,
    ProduitInexistant,
    analyser_date,
    construire_activite,
    construire_creneau,
)

logger = logging.getLogger(__name__)


def _erreur(code_http: int, code: str, message: str):
    """Reponse d'erreur uniforme.

    Une erreur n'est jamais rendue comme une reponse vide : un dashboard qui
    recoit `series: []` doit pouvoir distinguer « journee sans donnee » de
    « la base est injoignable ».
    """
    return jsonify({"erreur": {"code": code, "message": message}}), code_http


def journaliser_cible() -> str:
    """Serveur, base et tables interrogees — affiche avant tout test reel.

    Exigence de la section 3 de la demande : savoir CONTRE QUOI on lit avant de
    lire. La cible est demandee a `database.connexion`, jamais redite ici.
    """
    from database.connexion import parametres

    from src.api import lecture_dashboard

    p = parametres()
    tables = ", ".join(
        (
            lecture_dashboard.TABLE_REEL,
            lecture_dashboard.TABLE_PREVISIONS,
            lecture_dashboard.TABLE_PROFILS,
        )
    )
    authentification = (
        f"utilisateur {p['utilisateur']}" if p["utilisateur"] else "authentification Windows"
    )
    return (
        f"serveur   : {p['serveur']}\n"
        f"base      : {p['base']}\n"
        f"tables    : {tables}\n"
        f"acces     : {authentification} — LECTURE SEULE"
    )


def creer_app(fabrique_connexion=None) -> Flask:
    """Fabrique l'application.

    `fabrique_connexion` n'existe que pour les tests : il permet de brancher une
    base double sans qu'aucun code de production ne connaisse une seconde facon
    de se connecter. Laisse a `None`, l'API passe par `database.connexion`.
    """
    app = Flask(__name__)
    # Les libelles du referentiel portent des accents : les echapper en \uXXXX
    # rendrait la reponse illisible sans rien apporter.
    app.json.ensure_ascii = False
    # L'ordre des cles du JSON est celui du contrat de donnees, pas l'ordre
    # alphabetique : `produit`, `contexte`, `series` se lisent dans cet ordre.
    app.json.sort_keys = False

    @app.get("/api/sante")
    def sante():
        """Vivacite de l'API et cible SQL configuree. N'ouvre pas de connexion."""
        from database.connexion import parametres

        from src.api.service_activite import architecture_batch, flux_batch

        p = parametres()
        return jsonify(
            {
                "statut": "ok",
                "lecture_seule": True,
                # Sans ces deux cles, un exploitant ne peut pas verifier sur
                # QUOI l'API tourne avant de croire un chiffre : le flux et
                # l'architecture decident de la table d'etat lue, donc de la
                # distinction `0` / `null` de tout le dashboard.
                "flux": flux_batch(),
                "architecture": architecture_batch(),
                "serveur": p["serveur"],
                "base": p["base"],
            }
        )

    @app.get("/api/produits")
    def produits():
        """Referentiel des 46 produits, avec perimetre et maille de restitution.

        Le dashboard a besoin de peupler un selecteur sans lire ni
        `produits.csv` ni `routage_produits.yaml` : c'est exactement le manque
        M-2 du contrat de donnees.
        """
        from src.api.service_activite import _registre_produits

        registre = _registre_produits()
        lignes = []
        for produit_id in sorted(registre):
            entree = registre[produit_id]
            lignes.append(
                {
                    "produit_id": produit_id,
                    "libelle": entree["libelle"],
                    "statut_perimetre": entree["statut_perimetre"],
                    "strategie_code": entree["strategie_code"],
                    # Maille de RESTITUTION : `jour` pour un hors-perimetre, qui
                    # n'a pas de maille de service mais a bien un reel journalier.
                    "niveau_agregation": entree["maille"] or "jour",
                }
            )
        return jsonify({"produits": lignes})

    @app.get("/api/etat-batch")
    def etat_batch():
        """Borne temporelle REELLEMENT traitee par le batch d'agregation.

        Le dashboard en a besoin pour distinguer « aucune transaction » de
        « donnee pas encore arrivee » — distinction que `datetime.now()` ne
        peut pas faire. La valeur est celle de `batch_agregation_etat`, rendue
        sans interpretation : `watermark: null` signifie qu'aucune periode ne
        peut etre affirmee traitee, et n'est jamais remplace par l'horloge.
        """
        from src.api.service_activite import (
            architecture_batch,
            flux_batch,
            watermark_batch,
        )

        # Resolus AVANT le `try` : une variable d'environnement fautive est un
        # defaut de configuration, et le rendre comme une « erreur SQL »
        # enverrait l'exploitant chercher la panne au mauvais endroit.
        flux = flux_batch()
        architecture = architecture_batch()
        try:
            marque = watermark_batch(flux, fabrique_connexion=fabrique_connexion)
        except Exception as erreur:  # pragma: no cover - chemin d'incident
            logger.exception("echec de lecture de l'etat du batch %s", flux)
            return _erreur(
                503, "erreur_sql", f"lecture impossible : {type(erreur).__name__}: {erreur}"
            )
        return jsonify(
            {
                "flux": flux,
                "watermark": marque.isoformat() if marque is not None else None,
                # AJOUT (D-3) : sans lui, rien ne permet de savoir DE QUELLE
                # table vient la borne affichee. Les deux cles preexistantes
                # gardent leur nom et leur semantique ; le front, qui indexe
                # par cle, n'est pas affecte.
                "architecture": architecture,
            }
        )

    @app.get("/api/activite")
    def activite():
        """Reel + prevision + profil d'un produit pour une journee.

        Parametres : `produit_id` (entier), `date` (AAAA-MM-JJ), `niveau`
        (optionnel — deduit du registre, valide s'il est fourni).
        """
        brut_id = request.args.get("produit_id")
        if brut_id is None or not brut_id.strip():
            return _erreur(400, "parametre_manquant", "parametre `produit_id` requis")
        try:
            produit_id = int(brut_id)
        except ValueError:
            return _erreur(
                400, "produit_id_invalide", f"produit_id {brut_id!r} n'est pas un entier"
            )

        try:
            date = analyser_date(request.args.get("date", ""))
        except DateInvalide as erreur:
            return _erreur(400, "date_invalide", str(erreur))

        niveau = request.args.get("niveau")
        if niveau is not None and not niveau.strip():
            niveau = None

        try:
            reponse = construire_activite(
                produit_id, date, niveau, fabrique_connexion=fabrique_connexion
            )
        except ProduitInexistant as erreur:
            return _erreur(404, "produit_inexistant", str(erreur))
        except NiveauIncoherent as erreur:
            return _erreur(400, "niveau_incoherent", str(erreur))
        except ArchitectureInvalide:
            # Laisse remonter au gestionnaire dedie : un defaut de
            # configuration n'est pas une erreur de lecture.
            raise
        except Exception as erreur:  # pragma: no cover - chemin d'incident
            # Une erreur SQL n'est JAMAIS masquee par une reponse vide : le
            # dashboard doit pouvoir la distinguer d'une journee sans donnee.
            logger.exception("echec de lecture pour produit %s au %s", produit_id, date)
            return _erreur(
                503,
                "erreur_sql",
                f"lecture impossible : {type(erreur).__name__}: {erreur}",
            )

        return jsonify(reponse)

    @app.get("/api/creneau")
    def creneau():
        """Le PROCHAIN creneau a predire, replace dans son historique (P9-5).

        La ou `/api/activite` rend une journee entiere — 96 points dont 95 ne
        concernent pas la decision du moment — cette route rend UN creneau : le
        premier que le batch n'a pas encore integralement traite, avec les 8
        occurrences precedentes du meme jour de semaine au meme creneau, le
        profil, l'unique prevision qui le vise, et son reel des qu'il arrive.

        Le creneau cible vient du WATERMARK du batch, jamais de l'horloge : le
        dashboard suit ainsi le temps SIMULE de la demonstration. Sans
        watermark, la route refuse plutot que de deviner (409).

        Parametres : `produit_id` (entier, requis), `date` (AAAA-MM-JJ,
        optionnelle — par defaut le jour du watermark), `plage_horaire_id`
        (entier, optionnel — par defaut le creneau que le watermark designe),
        `niveau` (optionnel).

        `plage_horaire_id` ABSENT vaut « automatique » et rend exactement la
        reponse d'avant son introduction. Fourni, il doit exister dans la
        grille de la maille (1..96 en 15 min, 1..24 a l'heure) : un rang hors
        grille est un 400 et jamais une reponse a neuf points vides, qui se
        lirait comme « aucune donnee » au lieu de « demande impossible ».
        """
        brut_id = request.args.get("produit_id")
        if brut_id is None or not brut_id.strip():
            return _erreur(400, "parametre_manquant", "parametre `produit_id` requis")
        try:
            produit_id = int(brut_id)
        except ValueError:
            return _erreur(
                400, "produit_id_invalide", f"produit_id {brut_id!r} n'est pas un entier"
            )

        # `date` est FACULTATIVE ici, contrairement a `/api/activite` : le jour
        # par defaut est celui du watermark, pour que le front n'ait aucun
        # calendrier a calculer.
        brut_date = request.args.get("date")
        date = None
        if brut_date is not None and brut_date.strip():
            try:
                date = analyser_date(brut_date)
            except DateInvalide as erreur:
                return _erreur(400, "date_invalide", str(erreur))

        niveau = request.args.get("niveau")
        if niveau is not None and not niveau.strip():
            niveau = None

        # `plage_horaire_id` est FACULTATIF : absent ou vide, il vaut
        # « automatique ». La conversion en entier est faite ici pour rendre un
        # 400 explicite sur `abc` ; les bornes, elles, dependent de la maille du
        # produit — que seul le service connait — et sont verifiees la-bas.
        brut_plage = request.args.get("plage_horaire_id")
        plage_horaire_id = None
        if brut_plage is not None and brut_plage.strip():
            try:
                plage_horaire_id = int(brut_plage)
            except ValueError:
                return _erreur(
                    400,
                    "plage_invalide",
                    f"plage_horaire_id {brut_plage!r} n'est pas un entier",
                )

        try:
            reponse = construire_creneau(
                produit_id,
                date,
                niveau,
                plage_horaire_id=plage_horaire_id,
                fabrique_connexion=fabrique_connexion,
            )
        except ProduitInexistant as erreur:
            return _erreur(404, "produit_inexistant", str(erreur))
        except NiveauIncoherent as erreur:
            return _erreur(400, "niveau_incoherent", str(erreur))
        except PlageInvalide as erreur:
            # 400 et non 200 : un slot hors grille est une demande impossible,
            # pas une journee sans donnee. Rendre 200 ferait afficher un
            # graphique vide sans que rien ne signale la cause.
            return _erreur(400, "plage_invalide", str(erreur))
        except CreneauIndisponible as erreur:
            # 409 et non 200 : l'absence de watermark n'est pas une journee
            # vide, c'est une impossibilite de designer la cible. La rendre
            # comme une reponse normale ferait afficher un creneau invente.
            return _erreur(409, "watermark_absent", str(erreur))
        except ArchitectureInvalide:
            raise
        except Exception as erreur:  # pragma: no cover - chemin d'incident
            logger.exception("echec de lecture du creneau pour produit %s", produit_id)
            return _erreur(
                503,
                "erreur_sql",
                f"lecture impossible : {type(erreur).__name__}: {erreur}",
            )

        return jsonify(reponse)

    @app.errorhandler(ArchitectureInvalide)
    def architecture_invalide(erreur):
        """500 et un code DEDIE, jamais un 503 « erreur_sql ».

        Le serveur repond, la base est joignable : c'est le processus qui est
        mal configure. Le dire evite une recherche de panne au mauvais endroit.
        """
        return _erreur(500, "configuration_invalide", str(erreur))

    @app.errorhandler(404)
    def route_inconnue(_erreur_flask):
        return _erreur(404, "route_inconnue", f"route inconnue : {request.path}")

    return app


def main() -> None:  # pragma: no cover - point d'entree manuel
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s | %(message)s")
    print(journaliser_cible())
    creer_app().run(host="127.0.0.1", port=5000, debug=False)


if __name__ == "__main__":  # pragma: no cover
    main()
