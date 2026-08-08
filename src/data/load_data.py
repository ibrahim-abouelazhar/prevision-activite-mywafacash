"""Lecture par blocs du fichier source brut MyWafacash.csv.

Role (cahier des charges, section 4.1 — plan de travail 1.3) : exposer un
iterateur de blocs sur le fichier de 801 Mo, entierement pilote par
``config/config.yaml``.

CONTRAINTE MATERIELLE ABSOLUE
----------------------------
Le fichier ne tient pas en memoire (8 884 029 lignes, 801 Mo). Aucune fonction
de ce module ne renvoie le fichier entier : ``lire_blocs`` est un generateur.
L'appelant agrege CHAQUE bloc puis somme les agregats — il ne concatene jamais
les blocs bruts.

Le format de ``MN_date_op`` est declare dans la configuration
(``donnees.format_date``) et applique EXPLICITEMENT au parsing : l'inference
ligne a ligne de pandas est prohibitive sur 8,9 M de lignes.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

# Taille des blocs binaires du comptage independant (16 Mio).
_TAILLE_BLOC_BINAIRE = 16 * 1024 * 1024


def chemin_source(config: dict) -> Path:
    """Renvoie le chemin du fichier source, en verifiant son existence."""
    chemin = Path(config["donnees"]["fichier_source"])
    if not chemin.exists():
        raise FileNotFoundError(
            f"Fichier source introuvable : {chemin.resolve()}. "
            "Verifiez 'donnees.fichier_source' dans config/config.yaml."
        )
    return chemin


def lire_premieres_lignes(config: dict, n: int = 5) -> list[str]:
    """Lit les ``n`` premieres lignes brutes du fichier source.

    Sert a qualifier le fichier (en-tete, separateur, format de date reel)
    avant tout parsing de masse — on ne presuppose jamais le format.
    """
    chemin = chemin_source(config)
    encoding = config["donnees"]["encoding"]
    lignes = []
    with open(chemin, encoding=encoding, newline="") as f:
        for _ in range(n):
            ligne = f.readline()
            if not ligne:
                break
            lignes.append(ligne.rstrip("\r\n"))
    return lignes


def dtypes_source(config: dict) -> dict[str, str]:
    """Dtypes explicites du fichier source, derives de ``donnees.colonnes``.

    Les identifiants (reference, carte) sont lus en ``str`` : ce sont des
    codes alphanumeriques (``WFCMAR...``, ``WF...``), jamais des nombres.
    La date est lue en ``str`` puis parsee separement avec le format declare.
    """
    col = config["donnees"]["colonnes"]
    return {
        col["reference"]: "string",
        col["date"]: "string",
        col["carte"]: "string",
        col["produit"]: "string",
        col["montant"]: "float32",
    }


def colonnes_utiles(config: dict) -> list[str]:
    """Colonnes reellement chargees, selon ``donnees.inclure_montant``.

    Le montant est hors perimetre de la phase 1 (CDC 4.3) : on evite de le
    charger tant que ``inclure_montant`` vaut ``false``, ce qui allege
    sensiblement chaque bloc.
    """
    col = config["donnees"]["colonnes"]
    retenues = [col["reference"], col["date"], col["produit"]]
    if config["donnees"]["inclure_montant"]:
        retenues.append(col["montant"])
    return retenues


def lire_blocs(
    config: dict,
    colonnes: list[str] | None = None,
    parser_date: bool = True,
) -> Iterator[pd.DataFrame]:
    """Itere sur le fichier source par blocs de ``donnees.chunksize`` lignes.

    Parameters
    ----------
    config : dict
        Configuration chargee par ``src.config_loader.load_config``.
    colonnes : list[str] | None
        Sous-ensemble de colonnes a charger. Par defaut :
        :func:`colonnes_utiles` (le montant n'est charge que si
        ``donnees.inclure_montant`` vaut ``true``).
    parser_date : bool
        Si ``True``, ajoute une colonne ``_horodatage`` (datetime64) parsee
        avec ``donnees.format_date``. Mettre a ``False`` pour un simple
        comptage, ou pour inspecter la colonne date sous forme de texte.

    Yields
    ------
    pandas.DataFrame
        Un bloc de lignes brutes. Ne JAMAIS concatener les blocs entre eux.

    Raises
    ------
    ValueError
        Si des horodatages ne respectent pas ``donnees.format_date`` : un
        parsing silencieusement permissif produirait des NaT, donc des
        transactions perdues sans trace.
    """
    chemin = chemin_source(config)
    donnees = config["donnees"]
    colonnes = colonnes if colonnes is not None else colonnes_utiles(config)
    dtypes = {c: t for c, t in dtypes_source(config).items() if c in colonnes}
    col_date = donnees["colonnes"]["date"]

    logger.info(
        "Lecture de %s (%.0f Mo) par blocs de %d lignes | colonnes=%s",
        chemin,
        chemin.stat().st_size / 1e6,
        donnees["chunksize"],
        colonnes,
    )

    lecteur = pd.read_csv(
        chemin,
        sep=donnees["separateur"],
        encoding=donnees["encoding"],
        chunksize=donnees["chunksize"],
        usecols=colonnes,
        dtype=dtypes,
    )

    lignes_lues = 0
    for numero, bloc in enumerate(lecteur, start=1):
        if parser_date:
            horodatage = pd.to_datetime(
                bloc[col_date], format=donnees["format_date"], errors="coerce"
            )
            non_parsees = int(horodatage.isna().sum()) - int(bloc[col_date].isna().sum())
            if non_parsees > 0:
                exemples = bloc.loc[horodatage.isna(), col_date].dropna().head(3).tolist()
                raise ValueError(
                    f"Bloc {numero} : {non_parsees} horodatages ne respectent pas le "
                    f"format declare '{donnees['format_date']}'. Exemples : {exemples}. "
                    "Corrigez 'donnees.format_date' plutot que de tolerer des NaT."
                )
            bloc = bloc.assign(_horodatage=horodatage)

        lignes_lues += len(bloc)
        logger.info("Bloc %d lu : %d lignes (cumul %d)", numero, len(bloc), lignes_lues)
        yield bloc

    logger.info("Lecture terminee : %d lignes au total", lignes_lues)


def compter_lignes_brutes_par_produit(config: dict) -> tuple[Counter, int, int]:
    """Comptage INDEPENDANT des lignes du fichier brut, par libelle produit.

    Methode volontairement DIFFERENTE de celle de l'agregateur (plan de
    travail 3.3) : lecture binaire par blocs d'octets, decoupage manuel des
    lignes et des champs, aucun recours a pandas ni a ``lire_blocs``. Un bug
    commun aux deux chemins de code serait donc invisible ; c'est precisement
    ce que ce recoupement cherche a exclure.

    Le libelle est renvoye NON nettoye (espaces parasites conserves) : c'est
    ce qui permet de mesurer l'effet du nettoyage de l'agregateur.

    Returns
    -------
    tuple[Counter, int, int]
        - comptage par libelle brut (non nettoye) ;
        - nombre total de lignes de donnees (en-tete exclu) ;
        - nombre de lignes ignorees car mal formees (moins de 5 champs).
    """
    chemin = chemin_source(config)
    separateur = config["donnees"]["separateur"].encode("utf-8")
    nom_produit = config["donnees"]["colonnes"]["produit"]
    nb_colonnes = len(config["donnees"]["colonnes"])

    comptage: Counter = Counter()
    total = 0
    malformees = 0
    reste = b""
    index_produit: int | None = None  # determine depuis l'en-tete reel

    logger.info("Comptage independant (lecture binaire) de %s", chemin)
    with open(chemin, "rb") as f:
        while True:
            bloc = f.read(_TAILLE_BLOC_BINAIRE)
            if not bloc:
                break
            lignes = (reste + bloc).split(b"\n")
            reste = lignes.pop()  # derniere ligne potentiellement tronquee
            for ligne in lignes:
                ligne = ligne.rstrip(b"\r")
                if not ligne:
                    continue
                if index_produit is None:
                    # Premiere ligne non vide = en-tete : on y lit la position
                    # reelle de la colonne produit plutot que de la supposer.
                    entete = [
                        c.decode("utf-8-sig", errors="replace").strip()
                        for c in ligne.split(separateur)
                    ]
                    if nom_produit not in entete:
                        raise ValueError(
                            f"Colonne '{nom_produit}' absente de l'en-tete de {chemin}. "
                            f"En-tete lu : {entete}"
                        )
                    index_produit = entete.index(nom_produit)
                    continue
                champs = ligne.split(separateur)
                if len(champs) < nb_colonnes:
                    malformees += 1
                    continue
                comptage[champs[index_produit].decode("utf-8", errors="replace")] += 1
                total += 1

    if reste and index_produit is not None:
        ligne = reste.rstrip(b"\r")
        if ligne:
            champs = ligne.split(separateur)
            if len(champs) >= nb_colonnes:
                comptage[champs[index_produit].decode("utf-8", errors="replace")] += 1
                total += 1
            else:
                malformees += 1

    logger.info(
        "Comptage independant termine : %d lignes, %d libelles bruts, %d lignes malformees",
        total,
        len(comptage),
        malformees,
    )
    return comptage, total, malformees
