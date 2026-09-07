"""Referentiel projet des identifiants de produit (etape P8-1B).

La future table SQL ``monitoring_activite_produits`` designe les produits par
un entier ``produit_id`` et non par leur libelle. Le moteur d'inference, lui,
ne connait que le libelle : c'est la cle du registre de routage
(`config/routage_produits.yaml`) et de toutes les decisions scientifiques du
projet. Il faut donc une table de correspondance.

Statut de ce referentiel
------------------------
Les identifiants 1..46 sont **definis par le projet**, en accord avec
l'encadrant, en attendant l'acces a la base reelle. Ils ne sont PAS un mapping
decouvert dans la vraie base. Ils sont neanmoins destines a etre CONSERVES lors
de l'integration reelle : c'est la contrepartie de les avoir choisis nous-memes.

Ordre retenu
------------
Tri lexicographique croissant (`sorted`) des 46 libelles du registre de
routage, applique une fois puis fige dans `data/referentiel/produits.csv`.
Ce critere est choisi parce qu'il est REPRODUCTIBLE et independant de l'ordre
d'ecriture du YAML : deux relectures du registre rendent le meme mapping. Aucun
libelle n'est renomme, reaccentue ni corrige — les fautes historiques
eventuelles sont conservees telles quelles, sous peine de rompre la jointure
avec le registre et le panel.

Source de la donnee
-------------------
Le referentiel est desormais lu en priorite depuis ``dbo.ref_produits``
(cf. `database/sql/07_create_ref_produits.sql`), qui contient exactement les
memes 46 couples que `data/referentiel/produits.csv`. Le CSV reste present et
sert de REPLI si la base est indisponible.

L'INTERFACE NE CHANGE PAS. `charger_referentiel_produits()` rend le meme
DataFrame (`produit_id`, `produit`), trie par id, valide par les memes
controles. Les modules appelants ignorent d'ou vient la donnee, et c'est le
but : on deplace la source, pas la semantique.

La colonne SQL se nomme `libelle` ; elle est renommee en `produit` a la
lecture, parce que c'est ce nom-la que le code consomme depuis P8-1B. Le
CONTENU n'est pas touche : ni strip, ni normalisation d'accent, ni casse.

Le choix de la source est pilotable par ``MYWAFACASH_REFERENTIEL_SOURCE`` :

    'auto' (defaut)  SQL, puis repli CSV avec un WARNING si SQL echoue
    'sql'            SQL uniquement, echec franc si la base est indisponible
    'csv'            CSV uniquement, comportement d'avant cette etape

Pourquoi un repli, et pourquoi il est temporaire
------------------------------------------------
Ce referentiel est lu sur le chemin chaud de l'API et par une quinzaine de
fichiers de tests. Rendre SQL obligatoire d'un bloc casserait toute execution
sans SQL Server (integration continue, poste sans pilote ODBC) : ce serait une
regression, precisement ce que cette etape doit eviter. Le repli n'est donc pas
un mecanisme de confort, c'est un filet de transition. Il est BRUYANT par
construction (WARNING), pour qu'une base absente se voie au lieu de se faire
oublier ; le jour ou SQL est la seule source assumee, il suffit de fixer
``MYWAFACASH_REFERENTIEL_SOURCE=sql``.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import pandas as pd

from src.inference.exceptions import DonneesInvalides

logger = logging.getLogger(__name__)

RACINE = Path(__file__).resolve().parents[2]
CHEMIN_REFERENTIEL = RACINE / "data" / "referentiel" / "produits.csv"

#: Table SQL portant le referentiel, alimentee depuis le meme CSV.
TABLE_SQL = "dbo.ref_produits"

#: Nom de la colonne de libelle cote SQL. Elle est renommee `produit` a la
#: lecture : c'est le nom que le code consomme, et le changer casserait les
#: neuf modules appelants pour un gain nul.
COLONNE_LIBELLE_SQL = "libelle"

#: Variable d'environnement de pilotage de la source.
VARIABLE_SOURCE = "MYWAFACASH_REFERENTIEL_SOURCE"

SOURCES_VALIDES = ("auto", "sql", "csv")

#: Nombre de produits du panel, verrouille par le cahier des charges (46).
N_PRODUITS = 46

COLONNE_ID = "produit_id"
COLONNE_PRODUIT = "produit"


def source_effective() -> str:
    """Source demandee par l'environnement, validee.

    Raises
    ------
    DonneesInvalides
        Valeur non reconnue. On refuse plutot que de retomber silencieusement
        sur 'auto' : une faute de frappe dans une variable d'environnement de
        production doit se voir, pas se traduire par un comportement par
        defaut.
    """
    demande = os.environ.get(VARIABLE_SOURCE, "auto").strip().lower()
    if demande not in SOURCES_VALIDES:
        raise DonneesInvalides(
            f"{VARIABLE_SOURCE} = {demande!r} : valeur inconnue, "
            f"attendu l'une de {list(SOURCES_VALIDES)}"
        )
    return demande


def _normaliser(table: pd.DataFrame, origine: str) -> pd.DataFrame:
    """Controles communs et mise en forme finale, identiques quelle que soit
    la source. C'est ce qui garantit que SQL et CSV rendent le MEME objet."""
    manquantes = {COLONNE_ID, COLONNE_PRODUIT} - set(table.columns)
    if manquantes:
        raise DonneesInvalides(
            f"Referentiel produits ({origine}) : "
            f"colonne(s) absente(s) {sorted(manquantes)}"
        )

    valider_referentiel(table)
    table = table[[COLONNE_ID, COLONNE_PRODUIT]].copy()
    table[COLONNE_ID] = table[COLONNE_ID].astype(int)
    table[COLONNE_PRODUIT] = table[COLONNE_PRODUIT].astype(str)
    return table.sort_values(COLONNE_ID).reset_index(drop=True)


def charger_referentiel_csv(chemin: Path | str | None = None) -> pd.DataFrame:
    """Lit `data/referentiel/produits.csv` et le valide.

    C'est le lecteur historique, inchange. Il reste la source de REPLI et le
    temoin de reference des tests de comparaison.
    """
    chemin = Path(chemin) if chemin is not None else CHEMIN_REFERENTIEL
    if not chemin.exists():
        raise DonneesInvalides(f"Referentiel produits introuvable : {chemin}")

    table = pd.read_csv(chemin, sep=";", encoding="utf-8")
    return _normaliser(table, origine=str(chemin))


def charger_referentiel_sql() -> pd.DataFrame:
    """Lit `dbo.ref_produits` et le valide.

    La requete est volontairement la plus simple possible : deux colonnes,
    aucune jointure, aucun filtre. Le tri est refait en pandas par
    :func:`_normaliser`, donc l'ordre rendu par SQL n'entre JAMAIS dans la
    construction du mapping — meme regle que partout ailleurs dans le projet.

    Le libelle est repris tel quel. Aucun RTRIM n'est applique : le referentiel
    est deja propre, et la normalisation des libelles BRUTS de
    `raw_transactions` appartient a l'agregation
    (`src/data/aggregation.py`, `.str.strip()`), pas ici.

    Raises
    ------
    DonneesInvalides
        Base injoignable, table absente, ou contenu invalide.
    """
    # Import tardif : `pyodbc` n'est pas requis pour les usages purement CSV,
    # et le module est importe par des chemins qui ne touchent pas la base.
    try:
        from database.connexion import connexion
    except ImportError as erreur:  # pragma: no cover - environnement degrade
        raise DonneesInvalides(
            f"Referentiel produits ({TABLE_SQL}) : couche de connexion "
            f"indisponible ({erreur})"
        ) from erreur

    try:
        with connexion() as conn:
            curseur = conn.cursor()
            curseur.execute(
                f"SELECT produit_id, {COLONNE_LIBELLE_SQL} FROM {TABLE_SQL}"
            )
            lignes = curseur.fetchall()
    except Exception as erreur:
        # Volontairement large : pyodbc leve des erreurs de familles variees
        # (pilote absent, base injoignable, table manquante, droits). Toutes
        # signifient la meme chose pour l'appelant : la source SQL n'a pas
        # repondu. Le detail est conserve dans le message et le chainage.
        raise DonneesInvalides(
            f"Referentiel produits ({TABLE_SQL}) illisible : {erreur}"
        ) from erreur

    # Construction explicite plutot que `pd.read_sql` : c'est le motif deja
    # employe par `src/data/lecture_monitoring.py`, et il evite la dependance
    # de pandas a une couche SQLAlchemy que le projet n'utilise pas.
    table = pd.DataFrame(
        [(ligne[0], ligne[1]) for ligne in lignes],
        columns=[COLONNE_ID, COLONNE_PRODUIT],
    )
    return _normaliser(table, origine=TABLE_SQL)


def charger_referentiel_produits(chemin: Path | str | None = None) -> pd.DataFrame:
    """Referentiel produits valide, quelle que soit sa source.

    Parameters
    ----------
    chemin :
        Force la lecture d'un CSV donne. Present pour les tests et les
        diagnostics : passer un chemin court-circuite entierement SQL, sans
        quoi l'argument ne voudrait plus rien dire.

    Returns
    -------
    pandas.DataFrame
        Colonnes ``produit_id`` (int) et ``produit`` (str), triees par id.
        Structure STRICTEMENT identique a celle rendue avant cette etape.

    Raises
    ------
    DonneesInvalides
        Cardinalite differente de 46, identifiant duplique, identifiant hors
        1..46, libelle duplique, colonne manquante, ou source illisible.
    """
    if chemin is not None:
        return charger_referentiel_csv(chemin)

    source = source_effective()
    if source == "csv":
        return charger_referentiel_csv()
    if source == "sql":
        return charger_referentiel_sql()

    # 'auto' : SQL d'abord, repli CSV BRUYANT.
    try:
        return charger_referentiel_sql()
    except DonneesInvalides as erreur:
        logger.warning(
            "Referentiel produits : lecture de %s impossible (%s). "
            "Repli temporaire sur %s. Ce repli disparaitra quand SQL sera la "
            "seule source assumee (%s=sql).",
            TABLE_SQL,
            erreur,
            CHEMIN_REFERENTIEL,
            VARIABLE_SOURCE,
        )
        return charger_referentiel_csv()


def valider_referentiel(table: pd.DataFrame) -> None:
    """Controles C, D, E du plan P8-1B, independamment du registre.

    Validateur PARTAGE : `charger_referentiel_csv` et `charger_referentiel_sql`
    passent tous deux par `_normaliser`, qui appelle cette fonction. Les deux
    sources respectent donc le meme contrat metier par CONSTRUCTION, et non par
    deux listes de controles tenues en parallele.

    Raises
    ------
    DonneesInvalides
        Au premier controle en echec, avec le motif exact : cardinalite,
        produit_id manquant / duplique / hors bornes, libelle manquant / vide /
        duplique.
    """
    if len(table) != N_PRODUITS:
        raise DonneesInvalides(
            f"Referentiel produits : {len(table)} lignes, {N_PRODUITS} attendues"
        )

    ids = table[COLONNE_ID]
    if ids.isna().any():
        raise DonneesInvalides("Referentiel produits : produit_id manquant")
    if ids.duplicated().any():
        doublons = sorted(ids[ids.duplicated()].unique().tolist())
        raise DonneesInvalides(f"Referentiel produits : produit_id duplique(s) {doublons}")
    hors = sorted(ids[(ids < 1) | (ids > N_PRODUITS)].unique().tolist())
    if hors:
        raise DonneesInvalides(
            f"Referentiel produits : produit_id hors 1..{N_PRODUITS} : {hors}"
        )

    noms = table[COLONNE_PRODUIT]

    # Un libelle MANQUANT. Ce controle doit imperativement rester AVANT le
    # `.astype(str)` de `_normaliser` : apres conversion, le NaN de pandas
    # devient la chaine litterale 'nan', un libelle d'apparence valide, unique,
    # et qui traverserait alors toutes les validations suivantes.
    #
    # Trois ecritures du CSV se confondent ici, et c'est voulu : la cellule
    # vide (`7;`), le champ absent (`7`) et le texte 'nan' ecrit tel quel sont
    # TOUS lus comme NaN par pandas, dont la liste `na_values` par defaut
    # contient 'nan', 'NaN', 'NA', 'N/A' et 'null'. Ils sont donc
    # indiscernables apres lecture, et les traiter differemment supposerait de
    # deviner une intention que le fichier ne porte plus.
    if noms.isna().any():
        manquants = sorted(table.loc[noms.isna(), COLONNE_ID].tolist())
        raise DonneesInvalides(
            f"Referentiel produits : libelle manquant pour produit_id {manquants}"
        )

    # Un libelle VIDE ou fait de seuls espaces. `NOT NULL` ne l'interdit pas
    # cote SQL, et il ne serait rattrape par aucun autre controle : il est
    # unique, non nul, de longueur acceptable. Un produit sans nom n'est
    # pourtant pas routable.
    vides = noms.astype(str).str.strip() == ""
    if vides.any():
        ids_vides = sorted(table.loc[vides, COLONNE_ID].tolist())
        raise DonneesInvalides(
            f"Referentiel produits : libelle vide pour produit_id {ids_vides}"
        )

    if noms.duplicated().any():
        doublons = sorted(noms[noms.duplicated()].unique().tolist())
        raise DonneesInvalides(f"Referentiel produits : libelle(s) duplique(s) {doublons}")


def verifier_coherence_registre(
    table: pd.DataFrame, produits_registre: set[str] | None = None
) -> None:
    """Controle que le referentiel couvre EXACTEMENT le registre de routage.

    Ni perte ni ajout : c'est le controle qui garantit qu'un ``produit_id``
    remonte de SQL se traduira toujours en un libelle routable.

    Raises
    ------
    DonneesInvalides
        Produit du registre absent du referentiel, ou l'inverse.
    """
    if produits_registre is None:
        from src.models.routage import charger_registre

        produits_registre = set(charger_registre().keys())

    referentiel = set(table[COLONNE_PRODUIT].astype(str))
    manquants = sorted(produits_registre - referentiel)
    supplementaires = sorted(referentiel - produits_registre)
    if manquants or supplementaires:
        raise DonneesInvalides(
            "Referentiel produits incoherent avec le registre de routage :\n"
            f"  - absents du referentiel : {manquants}\n"
            f"  - inconnus du registre   : {supplementaires}"
        )


def mapping_id_vers_produit(table: pd.DataFrame | None = None) -> dict[int, str]:
    """Dictionnaire ``produit_id -> produit``, valide."""
    if table is None:
        table = charger_referentiel_produits()
    return dict(zip(table[COLONNE_ID].astype(int), table[COLONNE_PRODUIT].astype(str)))
