"""Table `monitoring_profils_produits` en memoire (etape P8-6).

Double de test qui rejoue la semantique de SQL Server pour le seul MERGE de
:class:`src.data.profils_produits.EcrivainProfils` : `WITH (HOLDLOCK)`,
`OUTPUT $action`, `SYSUTCDATETIME()`, et surtout les CHECK de
`database/sql/06_create_monitoring_profils_produits.sql`.

Pourquoi rejouer les CONTRAINTES et pas seulement le stockage
-------------------------------------------------------------
Un double permissif rendrait les tests menteurs : ils passeraient sur une
valeur que la vraie base refuserait. Les CHECK sont donc reimplementes ici,
avec les memes noms, pour que l'echec cite la contrainte violee.

Ce double ne dispense PAS du test sur SQL Server reel (section 18 du plan) : il
ne prouve pas que le T-SQL emis est syntaxiquement valide. C'est precisement ce
qu'une base double avait manque en P8-5, ou un `MERGE` invalide passait ici et
echouait en base. Le test X de `test_profils_produits_p8_6.py` ferme ce trou.
"""

from __future__ import annotations

import datetime as _dt
from contextlib import contextmanager

SLOTS_MAX = {"15min": 96, "heure": 24}
TYPES_JOUR = {"NORMAL", "FERIE"}

#: Ordre des parametres du MERGE de `EcrivainProfils`. Le double ne parse pas
#: le SQL : il s'appuie sur ce contrat de position, comme le fait pyodbc.
PARAMETRES = (
    "niveau_agregation",
    "produit_id",
    "jour_semaine",
    "plage_horaire_id",
    "type_jour",
    "nb_transactions_moyen",
    "nb_transactions_median",
    "ecart_type",
    "nb_transactions_min",
    "nb_transactions_max",
    "nb_jours_analyse",
)

#: Colonnes dont un changement doit declencher l'UPDATE, calquees sur la clause
#: `WHEN MATCHED AND (...)` du MERGE.
COLONNES_COMPAREES = (
    "nb_transactions_moyen",
    "nb_transactions_median",
    "ecart_type",
    "nb_transactions_min",
    "nb_transactions_max",
    "nb_jours_analyse",
)

CLE = ("niveau_agregation", "produit_id", "jour_semaine", "plage_horaire_id", "type_jour")


class ContrainteProfilViolee(Exception):
    """Equivalent d'une violation de CHECK / UNIQUE cote SQL Server."""


class _Ligne(list):
    """Ligne de resultat indexable, comme un `pyodbc.Row`."""


class _Curseur:
    def __init__(self, base: "BaseProfilsMemoire") -> None:
        self._base = base
        self._resultats: list[_Ligne] = []

    def execute(self, sql: str, parametres=()):
        texte = " ".join(sql.split())
        if texte.upper().startswith("MERGE"):
            action = self._base.fusionner(parametres)
            # `OUTPUT $action` n'emet une ligne QUE si le MERGE a agi : une
            # ligne inchangee ne declenche aucune branche.
            self._resultats = [] if action is None else [_Ligne([action])]
        elif texte.upper().startswith("SELECT"):
            self._resultats = self._base.selectionner(texte, parametres)
        else:
            raise NotImplementedError(
                "BaseProfilsMemoire ne sert que le MERGE et le SELECT de "
                f"l'ecrivain de profils. Requete recue : {texte[:80]!r}"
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


class BaseProfilsMemoire:
    """Table de profils en memoire, contraintes comprises.

    Parameters
    ----------
    horloge : callable, optional
        Rend l'instant d'ecriture, en remplacement de `SYSUTCDATETIME()`.
        Injectable pour que les tests distinguent `date_creation` de
        `date_derniere_maj` sans dependre de la resolution de l'horloge.

    Attributes
    ----------
    lignes : list[dict]
        Lignes stockees, dans leur ordre d'INSERTION. Une mise a jour modifie
        la ligne en place et ne la deplace pas : c'est ce qui permet aux tests
        d'horodatage de suivre `lignes[0]` d'un rejeu a l'autre.
    """

    def __init__(self, horloge=None) -> None:
        self.lignes: list[dict] = []
        self._index: dict[tuple, dict] = {}
        self._prochain_id = 1
        self._compteur = 0
        self._horloge_injectee = horloge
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

    def _maintenant(self):
        if self._horloge_injectee is not None:
            return self._horloge_injectee()
        # L'horloge par defaut est STRICTEMENT croissante : deux ecritures
        # successives ne doivent pas rendre le meme instant, sinon le test
        # « date_derniere_maj a bouge » serait faux-negatif sur une machine
        # rapide. SQL Server, lui, a une resolution suffisante en pratique.
        self._compteur += 1
        return _dt.datetime(2026, 1, 1) + _dt.timedelta(microseconds=self._compteur)

    # -- contraintes --------------------------------------------------------

    @staticmethod
    def _verifier(v: dict) -> None:
        niveau = v["niveau_agregation"]
        if niveau not in ("15min", "heure", "jour"):
            raise ContrainteProfilViolee(f"CK_profils_niveau : {niveau!r}")

        if v["type_jour"] not in TYPES_JOUR:
            raise ContrainteProfilViolee(
                f"CK_profils_type_jour : {v['type_jour']!r} hors {sorted(TYPES_JOUR)}"
            )

        if not 0 <= v["jour_semaine"] <= 6:
            raise ContrainteProfilViolee(
                f"CK_profils_jour_semaine : {v['jour_semaine']} hors 0..6"
            )

        slot = v["plage_horaire_id"]
        if niveau == "jour":
            if slot is not None:
                raise ContrainteProfilViolee(
                    f"CK_profils_forme_maille : la maille 'jour' porte le creneau {slot}"
                )
        else:
            if slot is None or not 1 <= slot <= SLOTS_MAX[niveau]:
                raise ContrainteProfilViolee(
                    f"CK_profils_forme_maille : slot {slot} hors "
                    f"1..{SLOTS_MAX[niveau]} pour la maille {niveau!r}"
                )

        for colonne in (
            "nb_transactions_moyen",
            "nb_transactions_median",
            "nb_transactions_min",
            "nb_transactions_max",
        ):
            if v[colonne] < 0:
                raise ContrainteProfilViolee(
                    f"CK_profils_valeurs_positives : {colonne} = {v[colonne]}"
                )
        if v["ecart_type"] is not None and v["ecart_type"] < 0:
            raise ContrainteProfilViolee(
                f"CK_profils_valeurs_positives : ecart_type = {v['ecart_type']}"
            )

        bas, haut = v["nb_transactions_min"], v["nb_transactions_max"]
        if bas > haut:
            raise ContrainteProfilViolee(f"CK_profils_bornes : min {bas} > max {haut}")
        for colonne in ("nb_transactions_moyen", "nb_transactions_median"):
            if not bas <= v[colonne] <= haut:
                raise ContrainteProfilViolee(
                    f"CK_profils_bornes : {colonne} = {v[colonne]} hors [{bas}, {haut}]"
                )

        if v["nb_jours_analyse"] < 1:
            raise ContrainteProfilViolee(
                f"CK_profils_nb_jours : {v['nb_jours_analyse']}"
            )

        # L'ecart-type est INDEFINI a une observation, DEFINI au-dela.
        if v["nb_jours_analyse"] == 1 and v["ecart_type"] is not None:
            raise ContrainteProfilViolee(
                "CK_profils_ecart_type_defini : ecart-type renseigne sur une "
                "observation unique"
            )
        if v["nb_jours_analyse"] > 1 and v["ecart_type"] is None:
            raise ContrainteProfilViolee(
                "CK_profils_ecart_type_defini : ecart-type absent sur "
                f"{v['nb_jours_analyse']} observations"
            )

    # -- MERGE --------------------------------------------------------------

    def fusionner(self, parametres) -> str | None:
        """Rejoue la semantique du MERGE. Rend ``'INSERT'``, ``'UPDATE'`` ou
        ``None`` quand aucune branche ne se declenche."""
        if len(parametres) != len(PARAMETRES):
            raise ContrainteProfilViolee(
                f"MERGE : {len(parametres)} parametre(s), {len(PARAMETRES)} attendus"
            )
        valeurs = dict(zip(PARAMETRES, parametres, strict=True))
        self._verifier(valeurs)

        # La cle inclut `plage_horaire_id`, qui vaut None a la maille 'jour'.
        # Un index UNIQUE de SQL Server traite tous les NULL comme EGAUX entre
        # eux ; un dict Python fait de meme avec None. Les deux coincident.
        cle = tuple(valeurs[c] for c in CLE)
        maintenant = self._maintenant()

        existante = self._index.get(cle)
        if existante is None:
            ligne = dict(valeurs)
            ligne["profil_id"] = self._prochain_id
            self._prochain_id += 1
            ligne["date_creation"] = maintenant
            ligne["date_derniere_maj"] = maintenant
            for colonne in ("pay_id", "region_id", "ville_id", "secteur_id",
                            "seuil_jaune", "seuil_orange", "seuil_rouge"):
                ligne[colonne] = None
            self._index[cle] = ligne
            self.lignes.append(ligne)
            return "INSERT"

        change = any(
            existante[c] != valeurs[c]
            # `None != None` est faux, donc la comparaison directe suffit et
            # traduit fidelement le `CASE WHEN ... IS NULL` du MERGE.
            for c in COLONNES_COMPAREES
        )
        if not change:
            return None

        for colonne in COLONNES_COMPAREES:
            existante[colonne] = valeurs[colonne]
        # `date_creation` n'est JAMAIS reecrite.
        existante["date_derniere_maj"] = maintenant
        return "UPDATE"

    # -- SELECT --------------------------------------------------------------

    def selectionner(self, sql: str, parametres) -> list[_Ligne]:
        """Sert le SELECT de `EcrivainProfils.lire`, filtres compris."""
        from src.data.profils_produits import COLONNES_PROFIL

        colonnes = ("profil_id",) + COLONNES_PROFIL + (
            "date_creation",
            "date_derniere_maj",
        )
        lignes = list(self.lignes)

        params = list(parametres)
        if "niveau_agregation = ?" in sql:
            attendu = params.pop(0)
            lignes = [l for l in lignes if l["niveau_agregation"] == attendu]
        if "produit_id IN" in sql:
            vises = {int(p) for p in params}
            lignes = [l for l in lignes if int(l["produit_id"]) in vises]

        lignes.sort(
            key=lambda l: (
                l["niveau_agregation"],
                l["produit_id"],
                l["jour_semaine"],
                # SQL Server trie les NULL en PREMIER en ordre croissant.
                (l["plage_horaire_id"] is not None, l["plage_horaire_id"] or 0),
                l["type_jour"],
            )
        )
        return [_Ligne([l[c] for c in colonnes]) for l in lignes]
