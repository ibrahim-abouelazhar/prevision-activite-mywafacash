"""Injection PROGRESSIVE de MyWafacash.csv dans ``dbo.raw_transactions`` (P8-6A).

Le chainon que P8-5 n'avait pas
-------------------------------
P8-5 validait la chaine a partir d'une table `raw_transactions` DEJA remplie de
ses 8,88 M lignes : le « temps simule » n'y bornait que la LECTURE. La table,
elle, contenait deja le futur. C'etait suffisant pour prouver que le batch et
l'ordonnanceur ne regardent pas le futur ; ce n'est pas suffisant pour une
demonstration, ou l'on veut voir la table se REMPLIR.

Ce module fournit la piece manquante :

    MyWafacash.csv --[ curseur de progression ]--> dbo.raw_transactions

et rien d'autre. Il n'agrege pas, ne predit pas, ne connait ni produit ni
feature. En production il DISPARAIT : la vraie table de transactions sera
alimentee par le systeme amont, et `SourceSql` la lira telle quelle.

L'INVARIANT DE CAUSALITE
------------------------
A l'instant simule ``T``, la table ne contient que des lignes verifiant
``MN_date_op <= T``. Le futur du CSV reste DANS LE FICHIER. C'est la difference
de fond avec P8-5, et c'est ce que teste `tests/test_demo_p8_6a.py`.

PERFORMANCE : pourquoi un index prealable
-----------------------------------------
Le CSV fait 801 Mo / 8,88 M lignes et n'est PAS relu a chaque cycle. Une passe
unique construit un INDEX D'OFFSETS : pour chaque MINUTE rencontree, la
position en octets de la premiere ligne la portant. Les cycles suivants font
alors un `seek()` direct puis lisent en avancant, sans jamais revenir en arriere.

Cet index est mis en CACHE sur disque : la passe complete ne se paie qu'une
fois pour toutes les demonstrations d'une meme fenetre.

LE CSV EST TRIE A L'ENVERS
--------------------------
Point non evident, et verifie exhaustivement (8 884 029 lignes, 0 violation) :
`MyWafacash.csv` est trie par `MN_date_op` **DECROISSANT**. Sa premiere ligne de
donnees est `2026-07-27 23:59:34`, sa derniere `2025-01-01 00:01:00`.

    avancer dans le fichier  ==  RECULER dans le temps

Un curseur naif « je lis en avancant, donc j'avance dans le temps » injecterait
donc le futur en premier, sans lever la moindre erreur. C'est precisement le
piege que l'ordre du fichier tend, et la raison pour laquelle ce module ne lit
jamais « en avancant » : il se positionne par index, lit la tranche voulue,
puis l'INVERSE pour la rendre chronologique.

L'ordre decroissant est verifie a la construction de l'index. Un fichier qui ne
le respecterait pas est refuse, plutot que de produire une injection
silencieusement incomplete.

IDEMPOTENCE
-----------
Aucune deduplication n'est faite sur `MN_ref_op` : le projet a etabli que cette
reference porte legitimement plusieurs lignes (les deux jambes d'une operation,
ou une operation et son Extourne). L'idempotence reste celle deja en place :
l'empreinte SHA-256 des 5 champs CSV, portee par `UQ_raw_transactions_hash` et
calculee par `scripts.charger_raw_transactions.empreinte`. Reinjecter un cycle
deja injecte insere 0 ligne.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

RACINE = Path(__file__).resolve().parents[2]
CSV_DEFAUT = RACINE / "data" / "raw" / "MyWafacash.csv"

SEPARATEUR = ";"
ENCODAGE_CSV = "utf-8-sig"

COLONNES_CSV = [
    "MN_ref_op",
    "MN_date_op",
    "MN_id_carte",
    "Libelle_service_B3G",
    "MN_montant_source_M",
]

TABLE_CIBLE = "dbo.raw_transactions"

#: Semantique de l'index d'offsets. Incrementee quand le SENS des offsets
#: change, faute de quoi un cache ecrit par la version precedente serait relu
#: tel quel et reintroduirait le defaut corrige. La date de modification du CSV
#: ne peut pas jouer ce role : le fichier, lui, n'a pas bouge.
#:   1 : dernier offset de chaque minute (ligne la plus ancienne)  -- defaut A-1
#:   2 : premier offset de chaque minute (ligne la plus recente)
VERSION_INDEX = 2


@dataclass
class RapportInjection:
    """Ce qu'un cycle d'injection a fait."""

    lues: int = 0
    inserees: int = 0
    doublons: int = 0

    def cumuler(self, autre: "RapportInjection") -> None:
        self.lues += autre.lues
        self.inserees += autre.inserees
        self.doublons += autre.doublons


def _cle_minute(horodatage: str) -> str:
    """'2026-05-04 09:37:12' -> '2026-05-04 09:37'. Purement lexical.

    Le format est 'YYYY-MM-DD HH:MM:SS' pour 100 % des lignes (profilage P8-0) :
    tronquer a 16 caracteres est donc exact, et evite de parser 8,88 M
    horodatages pour construire l'index.
    """
    return horodatage[:16]


class IndexCsv:
    """Index d'offsets minute -> position en octets dans le CSV.

    Construit en UNE passe, puis mis en cache sur disque. Permet a chaque cycle
    de simulation de se positionner sans relire le fichier depuis le debut.
    """

    def __init__(
        self, chemin_csv: Path, offsets: dict[str, int], entete_fin: int
    ) -> None:
        self.chemin_csv = Path(chemin_csv)
        self.offsets = offsets
        self.entete_fin = int(entete_fin)

    @classmethod
    def construire(cls, chemin_csv: Path) -> "IndexCsv":
        """Passe unique sur le CSV. Verifie AUSSI l'ordre DECROISSANT.

        La verification n'est pas un luxe : tout ce module repose sur le sens du
        tri. Un fichier trie autrement rendrait l'injection fausse SANS erreur
        visible — le pire des defauts.

        Pour chaque minute on retient le PREMIER offset rencontre. Le fichier
        etant decroissant, la premiere ligne d'une minute donnee est la PLUS
        RECENTE de cette minute : cet offset est donc le seul point a partir
        duquel TOUTE la minute est lisible en avancant.

        Retenir le DERNIER offset (ligne la plus ancienne de la minute) etait le
        defaut A-1 : un `seek()` sur cette position saute les lignes de la MEME
        minute qui la precedent dans le fichier, alors qu'elles sont tout aussi
        `<= instant`. Les lignes exactement en `HH:MM:00` d'une minute-frontiere
        partagee etaient ainsi perdues, sans erreur ni doublon.
        """
        chemin_csv = Path(chemin_csv)
        offsets: dict[str, int] = {}
        precedent: str | None = None
        n = 0

        with open(chemin_csv, "r", encoding=ENCODAGE_CSV, newline="") as flux:
            entete_ligne = flux.readline()
            entete = entete_ligne.rstrip("\r\n").split(SEPARATEUR)
            if entete != COLONNES_CSV:
                raise ValueError(
                    "En-tete CSV inattendu.\n"
                    f"  attendu : {COLONNES_CSV}\n"
                    f"  recu    : {entete}"
                )
            entete_fin = flux.tell()

            position = entete_fin
            while True:
                ligne = flux.readline()
                if not ligne:
                    break
                champs = ligne.rstrip("\r\n").split(SEPARATEUR)
                if len(champs) == 5:
                    date_op = champs[1]
                    if precedent is not None and date_op > precedent:
                        raise ValueError(
                            f"CSV non trie par date DECROISSANTE : {date_op!r} "
                            f"suit {precedent!r} (ligne {n + 2}). Ce module "
                            "suppose l'ordre decroissant observe sur "
                            "MyWafacash.csv (plus recent en tete) et serait "
                            "silencieusement faux sans lui."
                        )
                    precedent = date_op
                    # On garde le PREMIER offset de la minute, donc sa ligne
                    # la plus RECENTE : lire a partir de la couvre la minute
                    # entiere. Ecraser donnerait la plus ancienne et sauterait
                    # les autres lignes de la meme minute (defaut A-1).
                    offsets.setdefault(_cle_minute(date_op), position)
                    n += 1
                position = flux.tell()

        logger.info(
            "Index CSV construit : %d lignes, %d minutes distinctes "
            "(fichier decroissant).",
            n,
            len(offsets),
        )
        return cls(chemin_csv, offsets, entete_fin)

    # -- cache disque --------------------------------------------------------

    @staticmethod
    def chemin_cache(chemin_csv: Path) -> Path:
        chemin_csv = Path(chemin_csv)
        return chemin_csv.with_suffix(chemin_csv.suffix + ".index_demo.json")

    @classmethod
    def charger_ou_construire(cls, chemin_csv: Path) -> "IndexCsv":
        chemin_csv = Path(chemin_csv)
        cache = cls.chemin_cache(chemin_csv)
        if cache.exists() and cache.stat().st_mtime >= chemin_csv.stat().st_mtime:
            donnees = json.loads(cache.read_text(encoding="utf-8"))
            if int(donnees.get("version", 1)) == VERSION_INDEX:
                logger.info("Index CSV relu depuis le cache (%s).", cache.name)
                return cls(chemin_csv, donnees["offsets"], donnees["entete_fin"])
            logger.info(
                "Cache d'index ignore (version %s, attendue %s) : reconstruction.",
                donnees.get("version", 1),
                VERSION_INDEX,
            )

        index = cls.construire(chemin_csv)
        try:
            cache.write_text(
                json.dumps(
                    {
                        "version": VERSION_INDEX,
                        "offsets": index.offsets,
                        "entete_fin": index.entete_fin,
                    }
                ),
                encoding="utf-8",
            )
            logger.info("Index CSV mis en cache (%s).", cache.name)
        except OSError as erreur:  # cache best-effort : ne bloque pas la demo
            logger.warning("Cache d'index non ecrit (%s).", erreur)
        return index

    # -- positionnement ------------------------------------------------------

    def offset_depart(self, instant: pd.Timestamp) -> int:
        """Offset a partir duquel lire pour couvrir tout ce qui est <= `instant`.

        Le fichier etant DECROISSANT, lire a partir d'un offset donne rend des
        lignes de plus en plus ANCIENNES. Pour disposer de toutes les lignes
        `<= instant`, il faut donc partir de la minute indexee la plus RECENTE
        qui soit encore `<= instant` : tout ce qui la suit dans le fichier est
        plus ancien, donc egalement `<= instant`.

        La comparaison porte sur la MINUTE de `instant`, tronquee. Une minute
        indexee egale a celle de `instant` est donc retenue, et son offset
        pointe — depuis la correction A-1 — sur sa ligne la PLUS RECENTE : la
        minute entiere est ainsi lisible, y compris ses lignes en `HH:MM:00`.
        Les quelques lignes de cette minute posterieures a `instant` a la
        seconde pres sont ecartees par le test de causalite de `_lignes_entre`,
        et non par le positionnement.

        Si aucune minute indexee n'est `<= instant`, la fenetre demandee precede
        entierement le fichier : il n'y a rien a lire (-1).
        """
        cle = pd.Timestamp(instant).strftime("%Y-%m-%d %H:%M")
        candidates = [k for k in self.offsets if k <= cle]
        if not candidates:
            return -1
        return int(self.offsets[max(candidates)])


class InjecteurCsv:
    """Injecte la tranche ``]precedent, T]`` a chaque appel.

    Le temps simule ne recule JAMAIS, et chaque cycle reprend exactement la ou
    le precedent s'est arrete : aucune ligne n'est injectee deux fois, aucune
    n'est sautee.

    Le fichier etant DECROISSANT (voir l'en-tete du module), un cycle ne peut
    pas se contenter d'avancer : il se positionne par index sur la borne HAUTE
    de sa tranche, lit vers l'arriere dans le temps jusqu'a franchir la borne
    BASSE, puis inverse le resultat pour le rendre chronologique.
    """

    def __init__(
        self,
        chemin_csv: Path | None = None,
        fabrique_connexion=None,
        batch_id: str = "demo",
        taille_lot: int = 5000,
    ) -> None:
        if fabrique_connexion is None:
            from database.connexion import connexion as fabrique_connexion
        self._connexion = fabrique_connexion
        self.chemin_csv = Path(chemin_csv) if chemin_csv else CSV_DEFAUT
        self.batch_id = batch_id
        self.taille_lot = int(taille_lot)

        self._index = IndexCsv.charger_ou_construire(self.chemin_csv)
        self._flux = None
        #: Borne BASSE, exclue, de la prochaine tranche. C'est la memoire de
        #: progression : elle seule garantit qu'on ne relit pas le passe.
        self._instant_courant: pd.Timestamp | None = None

    # -- cycle de vie --------------------------------------------------------

    def ouvrir(self, depuis: pd.Timestamp) -> None:
        """Ouvre le fichier et fixe l'origine du temps simule."""
        self.fermer()
        self._flux = open(self.chemin_csv, "r", encoding=ENCODAGE_CSV, newline="")
        self._instant_courant = pd.Timestamp(depuis)

    def fermer(self) -> None:
        if self._flux is not None:
            self._flux.close()
            self._flux = None

    def __enter__(self) -> "InjecteurCsv":
        return self

    def __exit__(self, *_exc) -> None:
        self.fermer()

    # -- lecture -------------------------------------------------------------

    def _lignes_entre(
        self, borne_basse: pd.Timestamp, borne_haute: pd.Timestamp
    ) -> list[list[str]]:
        """Lignes telles que ``borne_basse < MN_date_op <= borne_haute``.

        Rendues dans l'ordre CHRONOLOGIQUE, alors que le fichier est decroissant.

        La lecture demarre a l'offset de la minute indexee la plus recente qui
        soit `<= borne_haute`, et progresse donc vers le passe. Deux tests
        bornent la tranche :

        - `> borne_haute` : ligne du FUTUR. Ecartee sans etre injectee — c'est
          la barriere de causalite. On ne s'arrete pas pour autant, car les
          premieres lignes lues peuvent appartenir a la minute de depart et
          depasser la borne a la seconde pres.
        - `<= borne_basse` : on a franchi le bord ancien de la tranche. Le
          fichier etant decroissant, tout ce qui suit est plus ancien encore :
          on peut s'arreter la.
        """
        if self._flux is None:
            raise RuntimeError("InjecteurCsv : appeler ouvrir() avant d'injecter.")

        depart = self._index.offset_depart(borne_haute)
        if depart < 0:
            return []

        basse = pd.Timestamp(borne_basse).strftime("%Y-%m-%d %H:%M:%S")
        haute = pd.Timestamp(borne_haute).strftime("%Y-%m-%d %H:%M:%S")

        self._flux.seek(depart)
        recoltees: list[list[str]] = []
        for ligne in self._flux:
            champs = ligne.rstrip("\r\n").split(SEPARATEUR)
            if len(champs) != 5:
                continue
            date_op = champs[1]
            if date_op > haute:
                continue  # futur : jamais injecte
            if date_op <= basse:
                break  # deja injecte lors d'un cycle precedent
            recoltees.append(champs)

        recoltees.reverse()  # du plus ancien au plus recent
        return recoltees

    # -- injection -----------------------------------------------------------

    def injecter_jusqu_a(self, borne_haute: pd.Timestamp) -> RapportInjection:
        """Insere dans ``raw_transactions`` tout ce qui est arrive jusqu'a `T`.

        Idempotent : l'empreinte SHA-256 des 5 champs porte l'unicite, et une
        ligne deja presente n'est pas reinseree.
        """
        instant = pd.Timestamp(borne_haute)
        if self._instant_courant is None:
            raise RuntimeError("InjecteurCsv : appeler ouvrir() avant d'injecter.")
        if instant < self._instant_courant:
            raise ValueError(
                f"Temps simule en recul : {self._instant_courant} -> {instant}. "
                "Le curseur d'injection avance, il ne rejoue pas le passe."
            )

        lignes = self._lignes_entre(self._instant_courant, instant)
        self._instant_courant = instant
        rapport = RapportInjection(lues=len(lignes))
        if not lignes:
            return rapport

        rapport.inserees = self._inserer(lignes)
        rapport.doublons = rapport.lues - rapport.inserees
        return rapport

    def _inserer(self, lignes: list[list[str]]) -> int:
        """INSERT ... WHERE NOT EXISTS, par lots. Renvoie le nombre insere.

        L'empreinte est calculee en PYTHON, exactement comme au chargement
        initial (`scripts.charger_raw_transactions.empreinte`) : les deux
        chemins doivent produire le MEME hash pour une meme ligne, sans quoi
        l'idempotence entre chargement historique et injection de demo serait
        rompue. `test_empreinte_identique_au_chargeur` le verifie.
        """
        from scripts.charger_raw_transactions import empreinte

        sql = f"""
        INSERT INTO {TABLE_CIBLE} (
            MN_ref_op, MN_date_op, MN_id_carte,
            Libelle_service_B3G, MN_montant_source_M, _hash_ligne, _batch_id
        )
        SELECT ?, ?, ?, ?, ?, CONVERT(binary(32), ?, 2), ?
        WHERE NOT EXISTS (
            SELECT 1 FROM {TABLE_CIBLE} c
            WHERE c._hash_ligne = CONVERT(binary(32), ?, 2)
        )
        """

        # Dedoublonnage INTRA-lot : deux lignes CSV rigoureusement identiques
        # partagent leur empreinte et violeraient UQ_raw_transactions_hash. Le
        # chargeur initial fait de meme via ROW_NUMBER ; on reproduit ici sa
        # semantique, en memoire.
        vues: set[str] = set()
        parametres = []
        for champs in lignes:
            marque = empreinte(champs)
            if marque in vues:
                continue
            vues.add(marque)
            parametres.append(
                (
                    champs[0],
                    champs[1],
                    champs[2],
                    champs[3],
                    champs[4],
                    marque,
                    self.batch_id,
                    marque,
                )
            )

        inserees = 0
        with self._connexion() as conn:
            curseur = conn.cursor()
            for depart in range(0, len(parametres), self.taille_lot):
                tranche = parametres[depart : depart + self.taille_lot]
                for ligne in tranche:
                    curseur.execute(sql, ligne)
                    inserees += curseur.rowcount
                conn.commit()
        return inserees
