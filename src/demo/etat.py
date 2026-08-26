"""Etat PERSISTANT d'un scenario de demonstration.

Pourquoi un fichier alors que le watermark est deja en SQL
----------------------------------------------------------
L'audit prealable a etabli que l'essentiel de la progression est DEJA durable :

- le watermark du batch vit dans `dbo.batch_agregation_etat` ;
- les transactions injectees vivent dans `dbo.raw_transactions` ;
- les mailles servies vivent dans `dbo.monitoring_predictions`.

Il ne reste donc a persister QUE ce qui n'existe qu'en RAM dans
`scripts/demo_pipeline.py` : le temps simule courant, le curseur d'injection et
le statut du scenario. C'est peu, et c'est voulu — plus l'etat de fichier est
maigre, moins il peut mentir.

CE FICHIER N'EST PAS LA SOURCE DE VERITE
----------------------------------------
Point de conception central. Le watermark ecrit ici est une COPIE de celui de
SQL, conservee dans un seul but : etre RAPPROCHEE de SQL au RESUME. Si les deux
divergent, le scenario REFUSE de reprendre plutot que de choisir. Un fichier
JSON peut etre edite a la main, copie d'une machine a l'autre ou survivre a un
RESET de base ; lui faire confiance seul reviendrait a reprendre une
demonstration sur un etat imaginaire.

ORDRE D'ECRITURE : SQL D'ABORD, FICHIER ENSUITE
-----------------------------------------------
`ScenarioDemo.step` commit en SQL AVANT d'ecrire ce fichier. Si le processus
meurt entre les deux, l'etat relu est en RETARD d'un pas : le RESUME rejoue un
pas deja fait, ce qui est inoffensif puisque les trois mecanismes d'idempotence
du projet absorbent le rejeu (empreinte SHA-256, recalcul en valeur absolue,
MERGE sur cle metier).

L'ordre inverse serait FAUTIF : un fichier en AVANCE ferait sauter un pas, et un
pas saute est un trou definitif que rien ne rattrape.

L'ecriture elle-meme est ATOMIQUE (fichier temporaire + `os.replace`, precede
d'un `fsync`). Une coupure d'alimentation pendant l'ecriture laisse donc
l'ancien etat intact, jamais un JSON tronque.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pandas as pd

RACINE = Path(__file__).resolve().parents[2]

#: Emplacement par defaut. A la racine du depot : c'est un artefact
#: d'exploitation, pas une donnee du projet.
CHEMIN_ETAT_DEFAUT = RACINE / "demo_state.json"

#: Version du format. Un etat ecrit par une version anterieure est refuse plutot
#: que reinterprete au juge.
VERSION_FORMAT = 1

STATUTS = frozenset({"STARTED", "PAUSED", "FINISHED"})


class EtatInvalide(RuntimeError):
    """L'etat relu est inutilisable ou incoherent avec la base."""


def _horodatage(valeur) -> str | None:
    if valeur is None:
        return None
    return pd.Timestamp(valeur).strftime("%Y-%m-%d %H:%M:%S")


def _relire(valeur) -> pd.Timestamp | None:
    if valeur is None:
        return None
    return pd.Timestamp(valeur)


@dataclass
class EtatScenario:
    """Photographie reprenable d'un scenario en cours.

    Les champs sont volontairement PLATS et peu nombreux. Aucune donnee
    volumineuse n'y figure : ni transactions, ni agregats, ni previsions. Tout
    cela est en base, et le fichier ne fait que dire OU l'on en est.
    """

    #: Identifiant du scenario. Sert aussi de `_batch_id` d'injection et de nom
    #: de flux de batch : une seule identite, donc aucun risque qu'un scenario
    #: efface les traces d'un autre.
    scenario: str

    #: Bornes de la fenetre demontree. `fin` borne aussi ce que RESET a le droit
    #: de supprimer — voir `ScenarioDemo.reset`.
    debut: pd.Timestamp
    fin: pd.Timestamp

    #: Pas du temps simule, en minutes.
    pas_minutes: int

    #: Instant simule courant. C'est LA position du scenario : le prochain STEP
    #: traitera `]temps_simule, temps_simule + pas]`.
    temps_simule: pd.Timestamp

    #: Borne haute du dernier instant reellement injecte. Egale a
    #: `temps_simule` en regime nominal ; les deux se separent si un STEP a
    #: echoue apres l'injection.
    dernier_instant_injecte: pd.Timestamp | None = None

    #: COPIE du watermark SQL, pour rapprochement au RESUME. Jamais faisant foi.
    watermark: pd.Timestamp | None = None

    #: Base sur laquelle le scenario a demarre. Reprendre sur une AUTRE base est
    #: refuse : les compteurs et le watermark n'y auraient aucun sens.
    base: str = ""

    statut: str = "STARTED"

    cycles: int = 0
    transactions_injectees: int = 0
    predictions_produites: int = 0

    #: Chemin du CSV source, memorise pour que le RESUME reprenne le meme
    #: fichier — un CSV different invaliderait la correspondance
    #: position/instant.
    csv: str = ""

    version: int = VERSION_FORMAT
    erreurs: list[str] = field(default_factory=list)

    # -- serialisation -----------------------------------------------------

    def en_json(self) -> dict:
        donnees = asdict(self)
        for champ in (
            "debut",
            "fin",
            "temps_simule",
            "dernier_instant_injecte",
            "watermark",
        ):
            donnees[champ] = _horodatage(donnees[champ])
        return donnees

    @classmethod
    def depuis_json(cls, donnees: dict) -> "EtatScenario":
        version = int(donnees.get("version", 0))
        if version != VERSION_FORMAT:
            raise EtatInvalide(
                f"Etat de demonstration en version {version}, attendu "
                f"{VERSION_FORMAT}. Relancer un `start` plutot que de "
                "reinterpreter un format inconnu."
            )
        statut = donnees.get("statut")
        if statut not in STATUTS:
            raise EtatInvalide(
                f"Statut {statut!r} inconnu. Attendus : {sorted(STATUTS)}."
            )
        return cls(
            scenario=str(donnees["scenario"]),
            debut=_relire(donnees["debut"]),
            fin=_relire(donnees["fin"]),
            pas_minutes=int(donnees["pas_minutes"]),
            temps_simule=_relire(donnees["temps_simule"]),
            dernier_instant_injecte=_relire(donnees.get("dernier_instant_injecte")),
            watermark=_relire(donnees.get("watermark")),
            base=str(donnees.get("base", "")),
            statut=statut,
            cycles=int(donnees.get("cycles", 0)),
            transactions_injectees=int(donnees.get("transactions_injectees", 0)),
            predictions_produites=int(donnees.get("predictions_produites", 0)),
            csv=str(donnees.get("csv", "")),
            version=version,
            erreurs=list(donnees.get("erreurs", [])),
        )

    # -- disque ------------------------------------------------------------

    def ecrire(self, chemin: Path | None = None) -> Path:
        """Ecriture ATOMIQUE : temporaire, fsync, puis `os.replace`.

        `os.replace` est atomique sur Windows comme sur POSIX. Une coupure
        laisse donc soit l'ancien etat, soit le nouveau — jamais un JSON
        tronque qui rendrait le scenario irreprenable.
        """
        cible = Path(chemin) if chemin else CHEMIN_ETAT_DEFAUT
        cible.parent.mkdir(parents=True, exist_ok=True)
        temporaire = cible.with_suffix(cible.suffix + ".tmp")
        contenu = json.dumps(self.en_json(), indent=2, ensure_ascii=False)
        with open(temporaire, "w", encoding="utf-8") as flux:
            flux.write(contenu)
            flux.flush()
            os.fsync(flux.fileno())
        os.replace(temporaire, cible)
        return cible

    @classmethod
    def lire(cls, chemin: Path | None = None) -> "EtatScenario":
        cible = Path(chemin) if chemin else CHEMIN_ETAT_DEFAUT
        if not cible.exists():
            raise EtatInvalide(
                f"Aucun etat de demonstration a {cible}. Demarrer par "
                "`python -m scripts.demo_scenario start --date ...`."
            )
        try:
            donnees = json.loads(cible.read_text(encoding="utf-8"))
        except json.JSONDecodeError as erreur:
            raise EtatInvalide(f"Etat illisible ({cible}) : {erreur}") from erreur
        return cls.depuis_json(donnees)

    @staticmethod
    def existe(chemin: Path | None = None) -> bool:
        return (Path(chemin) if chemin else CHEMIN_ETAT_DEFAUT).exists()

    # -- invariants --------------------------------------------------------

    @property
    def acheve(self) -> bool:
        return self.temps_simule >= self.fin

    def prochain_instant(self) -> pd.Timestamp:
        """Borne haute du prochain STEP, plafonnee a `fin`.

        Le plafond evite qu'un dernier pas deborde la fenetre demontree et
        injecte des transactions qu'un RESET borne a `[debut, fin]` ne saurait
        pas reprendre.
        """
        candidat = self.temps_simule + pd.Timedelta(minutes=self.pas_minutes)
        return min(candidat, self.fin)
