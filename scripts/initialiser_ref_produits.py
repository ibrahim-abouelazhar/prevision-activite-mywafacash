r"""Initialise `dbo.ref_produits` depuis `data/referentiel/produits.csv`.

    python -m scripts.initialiser_ref_produits
    python -m scripts.initialiser_ref_produits --verifier-seulement

Chaine executee :

    data/referentiel/produits.csv
              -> charger_referentiel_csv()     (validation partagee, P8-1B)
              -> controle de longueur          (NVARCHAR(60))
              -> DDL 07_create_ref_produits    (idempotente, IF OBJECT_ID NULL)
              -> INSERT des 46 couples         (UNIQUEMENT si la table est vide)
    dbo.ref_produits

Ce script FERME le manque signale a l'etape precedente : `dbo.ref_produits`
existait sans qu'aucun mecanisme versionne ne sache la reconstruire. Tant que
ce chemin n'existait pas, le CSV ne pouvait pas etre retire du depot, puisqu'il
etait la seule source capable de recreer la table.

Il n'ECRIT que `dbo.ref_produits`. Aucune des trois tables de production
(`monitoring_activite_produits`, `monitoring_predictions`,
`monitoring_profils_produits`) ni `raw_transactions` n'est ouverte, meme en
lecture. Aucun modele n'est charge, aucune prevision n'est produite.

CE QU'IL FAIT SELON L'ETAT DE LA TABLE
--------------------------------------
    A. absente              -> creee par la DDL, puis alimentee   ('creee')
    B. presente et vide     -> alimentee                          ('alimentee')
    C. presente, identique  -> AUCUNE ecriture                    ('inchangee')
    D. presente, differente -> REFUS, avec le detail des ecarts   (exception)

Le cas C est le cas nominal d'un rejeu : ne rien ecrire est le resultat, pas
une optimisation. `date_creation` n'existe pas sur cette table, mais le
principe est le meme que pour le MERGE des profils — un rejeu a l'identique ne
doit laisser aucune trace.

POURQUOI UN REFUS ET PAS UN ECRASEMENT (cas D)
----------------------------------------------
Un `DELETE` suivi d'un `INSERT` serait rejouable, et c'est precisement le
piege : il rendrait le script incapable de distinguer « la table est vide » de
« la table a ete corrigee en production ». Or les `produit_id` sont des CLES
ETRANGERES DE FAIT : ils sont deja ecrits dans les trois tables de monitoring.
Renumeroter un produit en base par un ecrasement silencieux reattribuerait
l'historique d'un produit a un autre, sans erreur visible et sans retour
possible.

Le script REFUSE donc, affiche les ecarts couple par couple, et laisse
l'arbitrage humain. Il n'existe volontairement AUCUNE option `--forcer` : une
divergence entre le CSV et la base est une decision de referentiel, pas un
detail d'execution.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))

from src.data.referentiel_produits import (  # noqa: E402
    COLONNE_ID,
    COLONNE_PRODUIT,
    N_PRODUITS,
    TABLE_SQL,
    charger_referentiel_csv,
)
from src.inference.exceptions import DonneesInvalides  # noqa: E402

CHEMIN_DDL = RACINE / "database" / "sql" / "07_create_ref_produits.sql"

#: Largeur declaree par la DDL. Un libelle plus long serait tronque ou refuse
#: par SQL Server ; on le refuse ICI, avant l'ecriture, pour que le message
#: nomme le produit fautif au lieu d'un code d'erreur ODBC.
LONGUEUR_MAX_LIBELLE = 60


class ReferentielDivergent(DonneesInvalides):
    """Le contenu SQL differe du CSV (cas D).

    Herite de :class:`DonneesInvalides` pour rester attrapable par les appelants
    qui couvrent deja les erreurs de referentiel, tout en restant distinguable :
    ce n'est pas un CSV invalide, c'est un DESACCORD entre deux sources valides.
    """


@dataclass
class RapportInitialisation:
    """Ce qui a ete fait, et pas seulement ce qui a ete tente."""

    #: 'creee' | 'alimentee' | 'inchangee'
    statut: str = ""
    table_existait: bool = False
    lignes_avant: int = 0
    lignes_inserees: int = 0
    lignes_apres: int = 0
    controles: dict[str, int] = field(default_factory=dict)
    identique_au_csv: bool = False

    def resume(self) -> str:
        return (
            f"{TABLE_SQL} : {self.statut} — "
            f"{self.lignes_avant} ligne(s) avant, "
            f"{self.lignes_inserees} inseree(s), "
            f"{self.lignes_apres} apres"
        )


# ---------------------------------------------------------------------------
# Lecture et validation de la source
# ---------------------------------------------------------------------------


def lire_source(chemin_csv: Path | str | None = None) -> list[tuple[int, str]]:
    """Les 46 couples du CSV, valides, tries par id.

    La validation de cardinalite, d'unicite et de bornes n'est PAS reecrite :
    elle est celle de `charger_referentiel_csv`, donc exactement celle que le
    code de production applique deja. Seuls s'y ajoutent les deux controles
    qu'elle ne fait pas parce qu'il n'a de sens que face a une colonne SQL :
    la longueur declaree par `nvarchar(60)`.
    """
    # Le libelle manquant ou vide est refuse par `valider_referentiel`, donc
    # par le validateur PARTAGE avec la source SQL. Il n'est volontairement pas
    # recontrole ici : deux listes de controles tenues en parallele finiraient
    # par diverger, et c'est la source SQL qui en paierait le prix.
    table = charger_referentiel_csv(chemin_csv)

    for produit_id, libelle in zip(table[COLONNE_ID], table[COLONNE_PRODUIT]):
        if len(libelle) > LONGUEUR_MAX_LIBELLE:
            raise DonneesInvalides(
                f"Referentiel produits : libelle de {len(libelle)} caracteres "
                f"pour produit_id {produit_id} ({libelle!r}), maximum "
                f"{LONGUEUR_MAX_LIBELLE} impose par {TABLE_SQL}.libelle"
            )

    return [
        (int(i), str(libelle))
        for i, libelle in zip(table[COLONNE_ID], table[COLONNE_PRODUIT])
    ]


# ---------------------------------------------------------------------------
# Acces SQL
# ---------------------------------------------------------------------------


def lots(sql: str) -> list[str]:
    """Decoupe le script sur les separateurs `GO`.

    `GO` n'est pas du T-SQL : c'est un separateur de LOT reconnu par les outils
    clients et jamais par le pilote ODBC. Meme fonction que dans
    `scripts/creer_table_profils.py` et `scripts/migrer_predictions_jour.py`.
    """
    morceaux: list[str] = []
    courant: list[str] = []
    for ligne in sql.splitlines():
        if ligne.strip().upper() == "GO":
            if "".join(courant).strip():
                morceaux.append("\n".join(courant))
            courant = []
        else:
            courant.append(ligne)
    if "".join(courant).strip():
        morceaux.append("\n".join(courant))
    return morceaux


def _table_existe(curseur) -> bool:
    curseur.execute(
        "SELECT COUNT(*) FROM sys.tables WHERE object_id = OBJECT_ID(?)", TABLE_SQL
    )
    return curseur.fetchone()[0] == 1


def _contenu(curseur) -> list[tuple[int, str]]:
    curseur.execute(f"SELECT produit_id, libelle FROM {TABLE_SQL} ORDER BY produit_id")
    return [(int(ligne[0]), str(ligne[1])) for ligne in curseur.fetchall()]


def _controles(curseur) -> dict[str, int]:
    """Les cinq controles de lecture, executes par la base elle-meme."""
    curseur.execute(
        "SELECT COUNT(*), MIN(produit_id), MAX(produit_id), "
        f"COUNT(DISTINCT produit_id), COUNT(DISTINCT libelle) FROM {TABLE_SQL}"
    )
    n, minimum, maximum, ids_distincts, libelles_distincts = curseur.fetchone()
    return {
        "COUNT(*)": int(n),
        "MIN(produit_id)": int(minimum),
        "MAX(produit_id)": int(maximum),
        "COUNT(DISTINCT produit_id)": int(ids_distincts),
        "COUNT(DISTINCT libelle)": int(libelles_distincts),
    }


def comparer(csv: list[tuple[int, str]], sql: list[tuple[int, str]]) -> list[str]:
    """Ecarts CSV <-> SQL, formules produit par produit.

    Rend une liste de phrases plutot qu'un booleen : quand ce controle echoue,
    ce qu'il faut savoir n'est pas QU'il a echoue mais SUR QUOI.
    """
    par_id_csv = dict(csv)
    par_id_sql = dict(sql)
    ecarts: list[str] = []

    for produit_id in sorted(set(par_id_csv) - set(par_id_sql)):
        ecarts.append(f"  id {produit_id} : present au CSV ({par_id_csv[produit_id]!r}), absent de SQL")
    for produit_id in sorted(set(par_id_sql) - set(par_id_csv)):
        ecarts.append(f"  id {produit_id} : present en SQL ({par_id_sql[produit_id]!r}), absent du CSV")
    for produit_id in sorted(set(par_id_csv) & set(par_id_sql)):
        if par_id_csv[produit_id] != par_id_sql[produit_id]:
            ecarts.append(
                f"  id {produit_id} : CSV {par_id_csv[produit_id]!r} "
                f"!= SQL {par_id_sql[produit_id]!r}"
            )
    return ecarts


# ---------------------------------------------------------------------------
# Mecanisme
# ---------------------------------------------------------------------------


def initialiser(
    fabrique_connexion=None,
    chemin_csv: Path | str | None = None,
    verifier_seulement: bool = False,
) -> RapportInitialisation:
    """Cree et alimente `dbo.ref_produits` si — et seulement si — c'est sur.

    Parameters
    ----------
    fabrique_connexion : callable, optional
        Fabrique de connexion, injectee pour les tests. ``None`` prend celle du
        projet (`database.connexion.connexion`), exactement comme
        `lecture_monitoring` et `EcrivainProfils`.
    chemin_csv : optional
        Source. ``None`` prend `data/referentiel/produits.csv`.
    verifier_seulement : bool
        N'ecrit rien et ne cree rien : se contente de constater l'etat. Une
        table absente ou vide devient alors un refus, puisque la verification
        ne peut pas conclure.

    Raises
    ------
    DonneesInvalides
        CSV invalide, ou controles SQL en echec apres alimentation.
    ReferentielDivergent
        Cas D : la table contient autre chose que le CSV.
    """
    if fabrique_connexion is None:
        from database.connexion import connexion as fabrique_connexion

    attendu = lire_source(chemin_csv)
    rapport = RapportInitialisation()

    with fabrique_connexion() as conn:
        curseur = conn.cursor()
        rapport.table_existait = _table_existe(curseur)

        if not rapport.table_existait:
            if verifier_seulement:
                raise DonneesInvalides(
                    f"{TABLE_SQL} absente : rien a verifier. Relancer sans "
                    "--verifier-seulement pour la creer."
                )
            for lot in lots(CHEMIN_DDL.read_text(encoding="utf-8")):
                curseur.execute(lot)

        existant = _contenu(curseur)
        rapport.lignes_avant = len(existant)

        if existant and existant != attendu:
            # Cas D. On refuse AVANT toute ecriture, et on dit quoi.
            ecarts = comparer(attendu, existant)
            raise ReferentielDivergent(
                f"{TABLE_SQL} contient {len(existant)} ligne(s) qui ne "
                f"correspondent pas a {chemin_csv or 'data/referentiel/produits.csv'} :\n"
                + "\n".join(ecarts)
                + "\n\nAucune ecriture n'a ete faite. Les produit_id sont deja "
                "references par les tables de monitoring : les ecraser "
                "reattribuerait de l'historique. Arbitrer manuellement."
            )

        if existant == attendu:
            # Cas C : rejeu nominal. Ne rien ecrire EST le resultat.
            rapport.statut = "inchangee"
        elif verifier_seulement:
            raise DonneesInvalides(
                f"{TABLE_SQL} est vide : rien a verifier. Relancer sans "
                "--verifier-seulement pour l'alimenter."
            )
        else:
            # Cas A (apres DDL) ou B : la table est vide.
            curseur.executemany(
                f"INSERT INTO {TABLE_SQL} (produit_id, libelle) VALUES (?, ?)",
                attendu,
            )
            rapport.lignes_inserees = len(attendu)
            rapport.statut = "creee" if not rapport.table_existait else "alimentee"
            valider(conn)

        rapport.controles = _controles(curseur)
        apres = _contenu(curseur)
        rapport.lignes_apres = len(apres)
        rapport.identique_au_csv = not comparer(attendu, apres)

    verifier_controles(rapport, apres, attendu)
    return rapport


def valider(conn) -> None:
    """Valide la transaction si la connexion n'est pas en autocommit.

    `database.connexion.connexion()` rend une connexion pyodbc NON autocommit
    par defaut : sans ce commit, l'INSERT serait annule a la fermeture et le
    script mentirait en annoncant 46 lignes inserees.
    """
    commit = getattr(conn, "commit", None)
    if callable(commit):
        commit()


def verifier_controles(
    rapport: RapportInitialisation,
    apres: list[tuple[int, str]],
    attendu: list[tuple[int, str]],
) -> None:
    """Controles post-alimentation. Un echec ici est un incident, pas un ecart
    de donnees : la base a accepte quelque chose que le CSV n'a pas dit."""
    exiges = {
        "COUNT(*)": N_PRODUITS,
        "MIN(produit_id)": 1,
        "MAX(produit_id)": N_PRODUITS,
        "COUNT(DISTINCT produit_id)": N_PRODUITS,
        "COUNT(DISTINCT libelle)": N_PRODUITS,
    }
    echecs = [
        f"{nom} = {rapport.controles.get(nom)}, attendu {valeur}"
        for nom, valeur in exiges.items()
        if rapport.controles.get(nom) != valeur
    ]
    if echecs:
        raise DonneesInvalides(
            f"{TABLE_SQL} : controles post-alimentation en echec :\n  "
            + "\n  ".join(echecs)
        )

    ecarts = comparer(attendu, apres)
    if ecarts:
        raise DonneesInvalides(
            f"{TABLE_SQL} : le contenu ecrit differe du CSV :\n" + "\n".join(ecarts)
        )


# ---------------------------------------------------------------------------
# Entree ligne de commande
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    analyseur = argparse.ArgumentParser(
        description="Initialise dbo.ref_produits depuis data/referentiel/produits.csv."
    )
    analyseur.add_argument(
        "--verifier-seulement",
        action="store_true",
        help="Ne cree rien et n'ecrit rien : constate l'etat et compare au CSV.",
    )
    arguments = analyseur.parse_args(argv)

    from database.connexion import parametres

    config = parametres()
    print("=" * 62)
    print(f"  SERVEUR : {config['serveur']}")
    print(f"  BASE    : {config['base']}")
    print(f"  TABLE   : {TABLE_SQL}")
    print(f"  SOURCE  : data/referentiel/produits.csv")
    print("=" * 62)

    try:
        rapport = initialiser(verifier_seulement=arguments.verifier_seulement)
    except ReferentielDivergent as erreur:
        print(f"\nREFUS — referentiel divergent\n{erreur}")
        return 2
    except DonneesInvalides as erreur:
        print(f"\nREFUS — {erreur}")
        return 1

    print(f"\n{rapport.resume()}")
    print("\ncontroles SQL :")
    for nom, valeur in rapport.controles.items():
        print(f"  {nom:<28} = {valeur}")
    print(f"\ncomparaison CSV <-> SQL : "
          f"{'identique' if rapport.identique_au_csv else 'DIVERGENTE'}")
    return 0 if rapport.identique_au_csv else 1


if __name__ == "__main__":
    raise SystemExit(main())
