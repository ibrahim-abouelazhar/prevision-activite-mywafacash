"""Table `dbo.ref_produits` en memoire.

Double de test qui rejoue la semantique de SQL Server pour les seules requetes
emises par `scripts/initialiser_ref_produits.py`, et qui fait respecter les
contraintes de `database/sql/07_create_ref_produits.sql` :

    PK_ref_produits                  produit_id unique
    UQ_ref_produits_libelle          libelle unique, SENSIBLE A LA CASSE
                                     (collation Latin1_General_BIN2)
    CK_ref_produits_libelle_non_vide LEN(libelle) > 0
    CK_ref_produits_id_positif       produit_id >= 1

Pourquoi rejouer les CONTRAINTES et pas seulement le stockage
-------------------------------------------------------------
Meme raison qu'en P8-6 (`tests/double_profils.py`) : un double permissif rendrait
les tests menteurs, en les faisant passer sur une valeur que la vraie base
refuserait. La collation binaire est le point sensible ici — sous la collation
par defaut de la base, 'Extourne' et 'EXTOURNE' seraient confondus, et un double
qui comparerait sans casse ne le verrait jamais.

Ce double ne dispense PAS du test sur SQL Server reel : il ne parse pas le
T-SQL, et n'aurait donc pas vu le `MERGE` invalide de P8-5. Le test marque
`sql_reel` de `test_initialiser_ref_produits.py` ferme ce trou.
"""

from __future__ import annotations

from contextlib import contextmanager

TABLE = "dbo.ref_produits"

LONGUEUR_MAX = 60


class ContrainteRefProduitsViolee(Exception):
    """Equivalent d'une violation de PK / UNIQUE / CHECK cote SQL Server."""


class _Ligne(list):
    """Ligne de resultat indexable, comme un `pyodbc.Row`."""


class BaseRefProduitsMemoire:
    """Etat de la base : la table existe ou non, et son contenu."""

    def __init__(self, existe: bool = False, lignes=None) -> None:
        self.existe = existe
        self.lignes: list[tuple[int, str]] = list(lignes or [])
        #: Journal des requetes, pour prouver ce que le script a EMIS —
        #: notamment qu'il n'emet aucun DELETE ni UPDATE.
        self.sql_emis: list[str] = []
        self.commits = 0
        #: Nombre d'executions de la DDL, pour distinguer creation et rejeu.
        self.ddl_executee = 0

    # --- contraintes ------------------------------------------------------

    def _verifier(self, produit_id: int, libelle: str) -> None:
        if produit_id < 1:
            raise ContrainteRefProduitsViolee("CK_ref_produits_id_positif")
        if len(libelle) == 0:
            raise ContrainteRefProduitsViolee("CK_ref_produits_libelle_non_vide")
        if len(libelle) > LONGUEUR_MAX:
            raise ContrainteRefProduitsViolee(
                f"String or binary data would be truncated ({len(libelle)} > {LONGUEUR_MAX})"
            )
        if any(i == produit_id for i, _ in self.lignes):
            raise ContrainteRefProduitsViolee("PK_ref_produits")
        # Comparaison BINAIRE : la collation de la colonne est
        # Latin1_General_BIN2, donc casse et accents distinguent deux libelles.
        if any(l == libelle for _, l in self.lignes):
            raise ContrainteRefProduitsViolee("UQ_ref_produits_libelle")

    def inserer(self, produit_id: int, libelle: str) -> None:
        if not self.existe:
            raise ContrainteRefProduitsViolee(f"Invalid object name '{TABLE}'")
        self._verifier(int(produit_id), str(libelle))
        self.lignes.append((int(produit_id), str(libelle)))

    def contenu_trie(self) -> list[tuple[int, str]]:
        return sorted(self.lignes, key=lambda ligne: ligne[0])


class _Curseur:
    def __init__(self, base: BaseRefProduitsMemoire) -> None:
        self._base = base
        self._resultats: list[_Ligne] = []

    # --- API pyodbc utilisee par le script --------------------------------

    def execute(self, sql: str, parametres=()):
        texte = " ".join(sql.split())
        self._base.sql_emis.append(texte)
        haut = texte.upper()

        if "SYS.TABLES" in haut:
            self._resultats = [_Ligne([1 if self._base.existe else 0])]
        elif "CREATE TABLE" in haut or "SET ANSI_NULLS" in haut:
            # La DDL est gardee par `IF OBJECT_ID(...) IS NULL` : rejouee sur une
            # table presente, elle ne fait rien. C'est cette garde qui porte
            # l'idempotence de la creation.
            if "CREATE TABLE" in haut:
                self._base.ddl_executee += 1
                if not self._base.existe:
                    self._base.existe = True
        elif haut.startswith("SELECT COUNT(*), MIN("):
            self._resultats = [_Ligne(self._agregats())]
        elif haut.startswith("SELECT PRODUIT_ID, LIBELLE"):
            self._resultats = [
                _Ligne([i, libelle]) for i, libelle in self._base.contenu_trie()
            ]
        elif haut.startswith("INSERT INTO"):
            self._base.inserer(parametres[0], parametres[1])
        else:
            raise NotImplementedError(
                "BaseRefProduitsMemoire ne sert que les requetes de "
                f"scripts/initialiser_ref_produits.py. Requete recue : {texte[:90]!r}"
            )
        return self

    def executemany(self, sql: str, sequence):
        for parametres in sequence:
            self.execute(sql, parametres)
        return self

    def _agregats(self) -> list:
        lignes = self._base.contenu_trie()
        if not lignes:
            return [0, None, None, 0, 0]
        ids = [i for i, _ in lignes]
        libelles = [l for _, l in lignes]
        return [len(lignes), min(ids), max(ids), len(set(ids)), len(set(libelles))]

    def fetchone(self):
        return self._resultats.pop(0) if self._resultats else None

    def fetchall(self):
        resultats, self._resultats = self._resultats, []
        return resultats


class _Connexion:
    def __init__(self, base: BaseRefProduitsMemoire) -> None:
        self._base = base

    def cursor(self) -> _Curseur:
        return _Curseur(self._base)

    def commit(self) -> None:
        self._base.commits += 1


def fabrique(base: BaseRefProduitsMemoire):
    """Fabrique de connexion injectable, meme forme que
    `database.connexion.connexion` : un gestionnaire de contexte sans argument."""

    @contextmanager
    def _fabrique():
        yield _Connexion(base)

    return _fabrique
