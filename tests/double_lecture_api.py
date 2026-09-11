"""Base double en memoire pour les lectures de l'API (etape P9-2).

Elle rejoue le comportement de SQL Server pour les seules requetes de
:mod:`src.api.lecture_dashboard` : un `SELECT` borne sur trois tables, avec des
parametres positionnels comme pyodbc les recoit.

Pourquoi un double EN PLUS des tests sur la vraie base
------------------------------------------------------
La base de developpement `MyWafacash_Dev` ne contient pas tous les cas que le
contrat impose de couvrir : elle n'a aucune prevision a la maille `jour`, aucun
statut de refus, et sa donnee la plus recente est anterieure a l'instant
courant, donc elle ne peut produire ni creneau `futur` ni creneau `en_cours`.
Le double sert a fabriquer ces cas-la, et rien d'autre.

Il ne DISPENSE PAS des tests sur SQL Server reel : il ne prouve pas que le SQL
emis est valide (c'est precisement le trou qu'une base double avait laisse
passer en P8-5, ou un `MERGE` invalide passait en test et echouait en base).
Les deux dispositifs sont complementaires et tous deux presents dans
`tests/test_api_p9_2.py`.

Il journalise par ailleurs TOUT le SQL recu, ce qui permet au test 20 de
verifier qu'aucun verbe d'ecriture n'a ete emis.
"""

from __future__ import annotations

import datetime as dt
import re
from contextlib import contextmanager

VERBES_ECRITURE = ("INSERT", "UPDATE", "DELETE", "MERGE", "TRUNCATE", "DROP", "ALTER")


class _Curseur:
    def __init__(self, base: "BaseDouble"):
        self._base = base
        self.description = None
        self._resultat: list[tuple] = []

    def execute(self, sql: str, params=()):
        self._base.sql_emis.append((sql, tuple(params)))

        normalise = " ".join(sql.split()).upper()
        for verbe in VERBES_ECRITURE:
            if re.search(rf"\b{verbe}\b", normalise):
                raise AssertionError(
                    f"la base double a recu un verbe d'ecriture {verbe!r} : "
                    f"l'API doit etre strictement READ-ONLY. SQL : {sql}"
                )
        if not normalise.startswith("SELECT"):
            raise AssertionError(f"requete non-SELECT recue par le double : {sql}")

        # L'ordre compte : `BATCH_TEMPS_REEL_ETAT` est teste EN PREMIER. Les
        # deux noms partagent le prefixe `BATCH_`, et un test trop large sur
        # l'ancien ferait servir l'ancienne table a une requete visant la
        # nouvelle — le double rendrait alors des colonnes inexistantes sans
        # qu'aucune erreur ne le signale.
        if "BATCH_TEMPS_REEL_ETAT" in normalise:
            self._servir_etat_temps_reel(params)
        elif "BATCH_AGREGATION_ETAT" in normalise:
            self._servir_etat_batch(params)
        elif "MONITORING_ACTIVITE_PRODUITS" in normalise:
            # Deux formes de lecture du reel coexistent depuis P9-5 : la lecture
            # d'UNE journee (P9-2) et celle d'UN creneau sur PLUSIEURS dates.
            # Elles n'ont ni le meme nombre de parametres ni la meme cle ; les
            # confondre ferait echouer le deballage.
            if "DATE_PLAGE IN (" in normalise:
                # TROIS formes coexistent depuis P9-7. Les deux multi-dates se
                # distinguent par la presence d'un filtre de slot dans la
                # clause WHERE : celle de P9-5 borne UN creneau, celle de P9-7
                # rend les JOURNEES entieres et n'en porte aucun. Le critere
                # porte sur `WHERE ... AND PLAGE_HORAIRE_ID`, et non sur la
                # simple presence du mot : `plage_horaire_id` figure dans la
                # liste des colonnes SELECTionnees des DEUX requetes, ce qui
                # ferait basculer les journees dans la mauvaise branche.
                if "AND PLAGE_HORAIRE_ID" in normalise:
                    self._servir_reel_multi_dates(normalise, params)
                else:
                    self._servir_reel_journees(params)
            else:
                self._servir_reel(params)
        elif "MONITORING_PREDICTIONS" in normalise:
            self._servir_previsions(params)
        elif "MONITORING_PROFILS_PRODUITS" in normalise:
            self._servir_profils(params)
        else:
            raise AssertionError(f"table inconnue du double : {sql}")
        return self

    def _poser(self, colonnes: tuple[str, ...], lignes: list[dict]):
        self.description = [(c,) for c in colonnes]
        self._resultat = [tuple(l.get(c) for c in colonnes) for l in lignes]

    def _servir_etat_batch(self, params):
        """Etat du batch, cle sur `flux`. Un flux absent rend zero ligne — ce
        qui est bien distinct d'un flux present a `watermark_date_op = NULL`."""
        (flux,) = params
        colonnes = ("flux", "watermark_date_op", "maj_le")
        lignes = [l for l in self._base.etat_batch if l["flux"] == flux]
        self._poser(colonnes, lignes)

    def _servir_etat_temps_reel(self, params):
        """Etat du worker temps reel (DDL 08), cle sur `flux`.

        Stock SEPARE de `etat_batch` : les deux architectures coexistent sans
        se lire l'une l'autre, y compris sous un nom de flux identique. Un
        `derniere_borne_fin` a `NULL` — aucun cycle n'a encore reussi — reste
        distinct d'un flux absent.
        """
        (flux,) = params
        colonnes = ("flux", "derniere_borne_fin", "derniere_execution", "statut")
        lignes = [l for l in self._base.etat_temps_reel if l["flux"] == flux]
        self._poser(colonnes, lignes)

    def _servir_reel(self, params):
        niveau, produit_id, date = params
        colonnes = (
            "niveau_agregation",
            "produit_id",
            "date_plage",
            "plage_horaire_id",
            "heure_debut",
            "heure_fin",
            "nb_transactions",
            "date_derniere_maj",
        )
        lignes = [
            l
            for l in self._base.reel
            if l["niveau_agregation"] == niveau
            and l["produit_id"] == produit_id
            and l["date_plage"] == date
        ]
        lignes.sort(key=lambda l: (l["plage_horaire_id"] is not None, l["plage_horaire_id"]))
        self._poser(colonnes, lignes)

    def _servir_reel_multi_dates(self, normalise, params):
        """Le MEME creneau sur plusieurs dates (P9-5).

        Le filtre de slot a deux formes, exactement comme en SQL reel :
        `plage_horaire_id = ?` porte un parametre, `IS NULL` n'en porte aucun.
        Le double reproduit cette difference plutot que de la lisser — c'est
        precisement le piege qu'un `= NULL` silencieux poserait en base, ou il
        ne ramenerait aucune ligne.
        """
        colonnes = (
            "niveau_agregation",
            "produit_id",
            "date_plage",
            "plage_horaire_id",
            "heure_debut",
            "heure_fin",
            "nb_transactions",
            "date_derniere_maj",
        )
        if "PLAGE_HORAIRE_ID IS NULL" in normalise:
            niveau, produit_id = params[0], params[1]
            slot = None
            dates = set(params[2:])
        else:
            niveau, produit_id, slot = params[0], params[1], params[2]
            dates = set(params[3:])

        lignes = [
            l
            for l in self._base.reel
            if l["niveau_agregation"] == niveau
            and l["produit_id"] == produit_id
            and l["plage_horaire_id"] == slot
            and l["date_plage"] in dates
        ]
        lignes.sort(key=lambda l: l["date_plage"])
        self._poser(colonnes, lignes)

    def _servir_reel_journees(self, params):
        """Des JOURNEES ENTIERES sur plusieurs dates (P9-7).

        Aucun filtre de slot : tous les creneaux ECRITS de chaque date sont
        rendus. Le double reste SPARSE comme la table — il ne fabrique aucun
        creneau manquant, c'est au service de decider de leur valeur.
        """
        colonnes = (
            "niveau_agregation",
            "produit_id",
            "date_plage",
            "plage_horaire_id",
            "heure_debut",
            "heure_fin",
            "nb_transactions",
            "date_derniere_maj",
        )
        niveau, produit_id = params[0], params[1]
        dates = set(params[2:])
        lignes = [
            l
            for l in self._base.reel
            if l["niveau_agregation"] == niveau
            and l["produit_id"] == produit_id
            and l["date_plage"] in dates
        ]
        lignes.sort(
            key=lambda l: (
                l["date_plage"],
                l["plage_horaire_id"] is not None,
                l["plage_horaire_id"],
            )
        )
        self._poser(colonnes, lignes)

    def _servir_previsions(self, params):
        niveau, produit_id, date = params
        colonnes = (
            "niveau_agregation",
            "produit_id",
            "date_plage",
            "plage_horaire_id",
            "heure_debut",
            "heure_fin",
            "prediction",
            "statut",
            "message",
            "date_derniere_maj",
        )
        lignes = [
            l
            for l in self._base.previsions
            if l["niveau_agregation"] == niveau
            and l["produit_id"] == produit_id
            and l["date_plage"] == date
        ]
        lignes.sort(key=lambda l: (l["plage_horaire_id"] is not None, l["plage_horaire_id"]))
        self._poser(colonnes, lignes)

    def _servir_profils(self, params):
        niveau, produit_id, jour_semaine, type_jour = params
        colonnes = (
            "niveau_agregation",
            "produit_id",
            "plage_horaire_id",
            "jour_semaine",
            "type_jour",
            "nb_transactions_moyen",
            "nb_transactions_median",
            "ecart_type",
            "nb_transactions_min",
            "nb_transactions_max",
            "nb_jours_analyse",
            "date_derniere_maj",
        )
        lignes = [
            l
            for l in self._base.profils
            if l["niveau_agregation"] == niveau
            and l["produit_id"] == produit_id
            and l["jour_semaine"] == jour_semaine
            and l["type_jour"] == type_jour
        ]
        lignes.sort(key=lambda l: (l["plage_horaire_id"] is not None, l["plage_horaire_id"]))
        self._poser(colonnes, lignes)

    def fetchall(self):
        return list(self._resultat)


class _Connexion:
    def __init__(self, base: "BaseDouble"):
        self._base = base

    def cursor(self):
        return _Curseur(self._base)

    def close(self):
        pass

    # Volontairement absents : `commit` et `rollback`. Si un jour du code de
    # l'API tentait d'ecrire puis de valider, le double leverait AttributeError
    # au lieu de laisser passer silencieusement.


class BaseDouble:
    """Les tables de lecture en memoire et le journal du SQL recu."""

    def __init__(
        self,
        reel=None,
        previsions=None,
        profils=None,
        etat_batch=None,
        etat_temps_reel=None,
    ):
        self.reel: list[dict] = list(reel or [])
        self.previsions: list[dict] = list(previsions or [])
        self.profils: list[dict] = list(profils or [])
        #: `dbo.batch_agregation_etat` : une ligne par flux. Laisse vide, tout
        #: flux est inconnu et le watermark rendu est `None`.
        self.etat_batch: list[dict] = list(etat_batch or [])
        #: `dbo.batch_temps_reel_etat` (DDL 08) : une ligne par flux. Laisse
        #: vide, tout flux est inconnu de l'architecture temps reel.
        self.etat_temps_reel: list[dict] = list(etat_temps_reel or [])
        self.sql_emis: list[tuple[str, tuple]] = []

    def fabrique(self):
        """Objet appelable au meme contrat que `database.connexion.connexion`."""

        @contextmanager
        def _connexion(base=None, autocommit=False):
            yield _Connexion(self)

        return _connexion


# ---------------------------------------------------------------------------
# Constructeurs de lignes, aux types que pyodbc rend reellement
# ---------------------------------------------------------------------------

MAJ_DEFAUT = dt.datetime(2026, 7, 13, 10, 5, 0)


def ligne_etat_temps_reel(
    flux,
    derniere_borne_fin,
    statut="ok",
    derniere_execution=MAJ_DEFAUT,
):
    """Une ligne de `dbo.batch_temps_reel_etat`, telle que le double la sert.

    `statut` est servi mais n'est PAS un filtre : apres un echec, la couverture
    du dernier succes reste acquise et doit continuer d'etre rendue.
    """
    return {
        "flux": flux,
        "derniere_borne_fin": derniere_borne_fin,
        "derniere_execution": derniere_execution,
        "statut": statut,
    }


def bornes_15min(date: dt.date, slot: int) -> tuple[dt.datetime, dt.datetime]:
    """Bornes du creneau 15 min de rang `slot` (1-indexe, 1 -> 00:00-00:15)."""
    debut = dt.datetime.combine(date, dt.time.min) + dt.timedelta(minutes=15 * (slot - 1))
    return debut, debut + dt.timedelta(minutes=15)


def ligne_reel(produit_id, date, slot, nb, niveau="15min", maj=MAJ_DEFAUT):
    if niveau == "jour":
        debut = fin = None
    elif niveau == "heure":
        debut = dt.datetime.combine(date, dt.time.min) + dt.timedelta(hours=slot - 1)
        fin = debut + dt.timedelta(hours=1)
    else:
        debut, fin = bornes_15min(date, slot)
    return {
        "niveau_agregation": niveau,
        "produit_id": produit_id,
        "date_plage": date,
        "plage_horaire_id": slot,
        "heure_debut": debut,
        "heure_fin": fin,
        "nb_transactions": nb,
        "date_derniere_maj": maj,
    }


def ligne_prevision(
    produit_id, date, slot, prediction, statut="ok", message=None, niveau="15min", maj=MAJ_DEFAUT
):
    if niveau == "jour":
        debut = fin = None
    elif niveau == "heure":
        debut = dt.datetime.combine(date, dt.time.min) + dt.timedelta(hours=slot - 1)
        fin = debut + dt.timedelta(hours=1)
    else:
        debut, fin = bornes_15min(date, slot)
    # L'invariant CK_predictions_valeur_si_ok, redit ici : une fixture qui le
    # violerait rendrait le test menteur.
    if statut == "ok":
        assert prediction is not None, "statut 'ok' sans valeur de prevision"
        assert message is None or message == ""
    else:
        assert prediction is None, f"statut {statut!r} avec une prediction"
        assert message, f"statut {statut!r} sans message"
    return {
        "niveau_agregation": niveau,
        "produit_id": produit_id,
        "date_plage": date,
        "plage_horaire_id": slot,
        "heure_debut": debut,
        "heure_fin": fin,
        "prediction": prediction,
        "statut": statut,
        "message": message,
        "date_derniere_maj": maj,
    }


def ligne_profil(
    produit_id,
    slot,
    jour_semaine,
    type_jour="NORMAL",
    niveau="15min",
    moyen=10.0,
    median=9.0,
    ecart_type=2.5,
    mini=4,
    maxi=18,
    nb_jours=8,
    maj=MAJ_DEFAUT,
):
    return {
        "niveau_agregation": niveau,
        "produit_id": produit_id,
        "plage_horaire_id": slot,
        "jour_semaine": jour_semaine,
        "type_jour": type_jour,
        "nb_transactions_moyen": moyen,
        "nb_transactions_median": median,
        "ecart_type": ecart_type,
        "nb_transactions_min": mini,
        "nb_transactions_max": maxi,
        "nb_jours_analyse": nb_jours,
        "date_derniere_maj": maj,
    }
