"""Base double pour ``monitoring_predictions`` : local et tests (etape P8-4).

Pourquoi une base double, et pas sqlite
---------------------------------------
Le SQL emis par :class:`~src.data.ecrivain_predictions.EcrivainPredictions` est
du T-SQL (`MERGE ... WITH (HOLDLOCK) ... OUTPUT $action`, `SYSUTCDATETIME()`).
sqlite ne le parse pas. Le reecrire en dialecte portable ferait exactement ce
que P8-4 interdit : coder une solution adaptee au local, avec un second chemin
d'execution qui ne serait plus celui de la production.

Ce double prend l'autre route : il accepte la requete de production telle
quelle, la reconnait, et rejoue sa SEMANTIQUE en memoire — la meme cle metier,
les memes contraintes CHECK, les memes conventions d'horodatage. Le code de
l'ecrivain est donc EXACTEMENT le meme en local et en production ; seule la
fabrique de connexion change.

Ce n'est pas un moteur SQL : il ne sert que les deux requetes de l'ecrivain
(MERGE et SELECT). Toute autre requete leve, plutot que de renvoyer un resultat
plausible mais faux.
"""

from __future__ import annotations

import datetime as _dt
import re
from contextlib import contextmanager

#: Contraintes CHECK de `05_create_monitoring_predictions.sql`, rejouees ici.
#: Leur duplication est voulue : une base double qui accepterait ce que la vraie
#: base refuse rendrait les tests menteurs.
SLOTS_MAX = {"15min": 96, "heure": 24}

#: Mailles acceptees par `CK_predictions_niveau`. La maille `jour` n'a pas de
#: creneau : elle n'apparait donc pas dans :data:`SLOTS_MAX`, mais elle est
#: bien un niveau valide.
NIVEAUX_VALIDES = frozenset(SLOTS_MAX) | {"jour"}


class ContrainteViolee(Exception):
    """Equivalent d'une violation de CHECK / UNIQUE cote SQL Server."""


class _Ligne(list):
    """Ligne de resultat indexable, comme un `pyodbc.Row`."""


class _Curseur:
    def __init__(self, base: "BasePredictionsMemoire") -> None:
        self._base = base
        self._resultats: list[_Ligne] = []

    # -- API DB-API utilisee par l'ecrivain ---------------------------------

    def execute(self, sql: str, parametres=()):
        texte = " ".join(sql.split())
        if texte.upper().startswith("MERGE"):
            action = self._base.fusionner(parametres)
            # `OUTPUT $action` n'emet une ligne QUE si le MERGE a agi. Une
            # ligne inchangee ne declenche aucune branche, donc aucun OUTPUT :
            # rendre ici `[None]` ferait lire un `_Ligne([None])` a l'appelant,
            # qui compterait a tort une mise a jour.
            self._resultats = [] if action is None else [_Ligne([action])]
        elif texte.upper().startswith("SELECT"):
            self._resultats = self._base.selectionner(texte, parametres)
        else:
            raise NotImplementedError(
                f"BasePredictionsMemoire ne sert que le MERGE et le SELECT de "
                f"l'ecrivain de previsions. Requete recue : {texte[:80]!r}"
            )
        return self

    def fetchone(self):
        return self._resultats.pop(0) if self._resultats else None

    def fetchall(self):
        lignes, self._resultats = self._resultats, []
        return lignes

    def nextset(self):
        return None

    def close(self):
        return None


class BasePredictionsMemoire:
    """Table `monitoring_predictions` en memoire, contraintes comprises.

    Parameters
    ----------
    horloge : callable, optional
        Rend l'instant d'ecriture. Remplace `SYSUTCDATETIME()`. Injectable pour
        que les tests puissent distinguer sans ambiguite `date_creation` et
        `date_derniere_maj` sans dependre de la resolution de l'horloge.
    """

    def __init__(self, horloge=None) -> None:
        self.lignes: dict[tuple, dict] = {}
        self._prochain_id = 1
        self._horloge = horloge or (
            lambda: _dt.datetime.now(_dt.timezone.utc).replace(tzinfo=None)
        )
        self.commits = 0

    # -- connexion ----------------------------------------------------------

    def cursor(self):
        return _Curseur(self)

    def commit(self):
        self.commits += 1

    def close(self):
        return None

    def fabrique_connexion(self):
        """Gestionnaire de contexte a injecter dans l'ecrivain."""
        base = self

        @contextmanager
        def _fabrique(*_args, **_kwargs):
            yield base

        return _fabrique

    # -- contraintes --------------------------------------------------------

    @staticmethod
    def _verifier(valeurs: dict) -> None:
        niveau = valeurs["niveau_agregation"]
        if niveau not in NIVEAUX_VALIDES:
            raise ContrainteViolee(f"CK_predictions_niveau : {niveau!r}")
        slot = valeurs["plage_horaire_id"]
        forme = (slot, valeurs["heure_debut"], valeurs["heure_fin"])
        if niveau == "jour":
            # Branche 'jour' de CK_predictions_forme_maille : les trois colonnes
            # de forme sont NULL. C'est ce qui interdit de fabriquer un faux
            # creneau 1..96 pour une prevision journaliere.
            if any(valeur is not None for valeur in forme):
                raise ContrainteViolee(
                    f"CK_predictions_forme_maille : la maille 'jour' exige "
                    f"plage_horaire_id / heure_debut / heure_fin NULL, recu {forme!r}"
                )
        else:
            if any(valeur is None for valeur in forme):
                raise ContrainteViolee(
                    f"CK_predictions_forme_maille : la maille {niveau!r} exige "
                    f"plage_horaire_id / heure_debut / heure_fin non NULL"
                )
            if not 1 <= slot <= SLOTS_MAX[niveau]:
                raise ContrainteViolee(
                    f"CK_predictions_forme_maille : slot {slot} hors 1..{SLOTS_MAX[niveau]} "
                    f"pour la maille {niveau!r}"
                )
        est_ok = valeurs["statut"] == "ok"
        if est_ok and valeurs["prediction"] is None:
            raise ContrainteViolee("CK_predictions_valeur_si_ok : 'ok' sans valeur")
        if not est_ok and valeurs["prediction"] is not None:
            raise ContrainteViolee(
                "CK_predictions_valeur_si_ok : refus porteur d'une valeur"
            )
        if not est_ok and not (valeurs["message"] or "").strip():
            raise ContrainteViolee("CK_predictions_message_si_refus : refus muet")

    # -- MERGE --------------------------------------------------------------

    def fusionner(self, parametres) -> str:
        """Rejoue la semantique du MERGE. Rend ``'INSERT'``, ``'UPDATE'`` ou
        ``None`` (inchange), comme le ferait `OUTPUT $action`."""
        (
            date_plage,
            plage_horaire_id,
            heure_debut,
            heure_fin,
            niveau_agregation,
            produit_id,
            prediction,
            statut,
            message,
        ) = parametres

        valeurs = {
            "date_plage": date_plage,
            # NULL a la maille 'jour', comme en base. Pas de `int(None)`.
            "plage_horaire_id": (
                None if plage_horaire_id is None else int(plage_horaire_id)
            ),
            "heure_debut": heure_debut,
            "heure_fin": heure_fin,
            "niveau_agregation": str(niveau_agregation),
            "produit_id": int(produit_id),
            "prediction": prediction,
            "statut": str(statut),
            "message": message,
        }
        self._verifier(valeurs)

        cle = (
            valeurs["niveau_agregation"],
            valeurs["produit_id"],
            valeurs["date_plage"],
            valeurs["plage_horaire_id"],
        )
        maintenant = self._horloge()
        existante = self.lignes.get(cle)

        if existante is None:
            valeurs["prediction_id"] = self._prochain_id
            self._prochain_id += 1
            valeurs["date_creation"] = maintenant
            valeurs["date_derniere_maj"] = maintenant
            self.lignes[cle] = valeurs
            return "INSERT"

        # Meme condition que la branche WHEN MATCHED : la sortie du moteur
        # a-t-elle REELLEMENT change ? Un rejeu a l'identique ne touche rien.
        change = any(
            existante[colonne] != valeurs[colonne]
            for colonne in ("prediction", "statut", "message")
        )
        if not change:
            return None

        existante.update(
            {
                "prediction": valeurs["prediction"],
                "statut": valeurs["statut"],
                "message": valeurs["message"],
                "heure_debut": valeurs["heure_debut"],
                "heure_fin": valeurs["heure_fin"],
                # date_creation n'est JAMAIS reecrite.
                "date_derniere_maj": maintenant,
            }
        )
        return "UPDATE"

    # -- SELECT -------------------------------------------------------------

    def selectionner(self, sql: str, parametres) -> list[_Ligne]:
        colonnes = [
            c.strip()
            for c in re.search(r"SELECT (.+?) FROM", sql, re.IGNORECASE).group(1).split(",")
        ]
        lignes = list(self.lignes.values())

        restants = list(parametres)
        if "niveau_agregation = ?" in sql:
            niveau = restants.pop(0)
            lignes = [l for l in lignes if l["niveau_agregation"] == niveau]
        if "date_plage >= ?" in sql:
            debut = restants.pop(0)
            lignes = [l for l in lignes if l["date_plage"] >= debut]
        if "date_plage <= ?" in sql:
            fin = restants.pop(0)
            lignes = [l for l in lignes if l["date_plage"] <= fin]

        lignes.sort(
            key=lambda l: (
                l["niveau_agregation"],
                l["produit_id"],
                l["date_plage"],
                l["plage_horaire_id"],
            )
        )
        return [_Ligne([l[c] for c in colonnes]) for l in lignes]
