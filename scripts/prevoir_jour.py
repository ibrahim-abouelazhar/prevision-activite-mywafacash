"""Previsions a la maille JOUR pour les trois produits de Classe 2 (etape P9-4).

Chaine assemblee ici, et rien d'autre :

    historique_jour_dense  (P9-4)
            v
    Predicteur(historique=..., feries=...)
            v
    DemandePrevision x 3
            v
    mm7 / mm56 / regle_paie          <- regles GELEES, appelees telles quelles
            v
    EcrivainPredictions.ecrire       <- chemin de persistance existant (P8-4)
            v
    dbo.monitoring_predictions       <- niveau_agregation = 'jour'

Ce script ORCHESTRE. Il ne contient aucune formule metier : les trois regles
vivent dans `src.inference.regles`, qui delegue elle-meme aux modules de
validation geles. Recopier ici une moyenne mobile ferait diverger la production
des chiffres publies, et c'est exactement ce que P9-4 interdit.

LE JOUR PREVU
-------------
Par defaut, le lendemain de la derniere journee CLOTUREE par le batch. C'est le
premier jour dont l'historique causal est complet : les regles tronquent a
`date - 1 jour`, donc prevoir `dernier_clos + 1` consomme exactement tout le
connu et rien de plus. L'horloge systeme n'intervient a aucun moment.

STATUTS
-------
Un produit dont l'historique dense reste trop court ressort en
`historique_insuffisant` — jamais en `prediction = 0`. C'est le predicteur qui
le decide, sur le compte des jours CONNUS ; ce script ne fabrique aucun jour
pour l'aider a franchir le seuil.

L'ecriture n'a lieu que si les trois resultats sont `ok`, sauf `--forcer`.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.ecrivain_predictions import EcrivainPredictions
from src.inference.historique_jour import historique_jour_dense
from src.inference.predictor import Predicteur
from src.inference.source_activite import SourceMonitoringSql
from src.inference.types import DemandePrevision

logger = logging.getLogger(__name__)

#: Perimetre FERME de cette etape. Les trois produits de Classe 2, et eux
#: seuls : les mailles `15min`, `heure` et `hors_perimetre` ont leur propre
#: chemin d'entree (l'ordonnanceur de P8-3) et ne sont pas touchees ici.
PRODUITS_JOUR: tuple[int, ...] = (7, 28, 33)

#: Rappel de la strategie attendue par produit. Sert au JOURNAL et au controle
#: de coherence ; la source de verite reste `config/routage_produits.yaml`.
STRATEGIE_ATTENDUE: dict[int, str] = {7: "mm7", 28: "mm56", 33: "regle_paie"}


def jour_a_prevoir(rapport) -> pd.Timestamp:
    """Lendemain de la derniere journee clôturee par le batch.

    Deduit du WATERMARK, jamais de l'horloge : un batch en retard doit faire
    reculer la prevision, pas la laisser courir sur un historique troue.
    """
    from src.inference.historique_jour import _dernier_jour_cloture

    dernier = _dernier_jour_cloture(rapport.watermark)
    if dernier is None:
        raise SystemExit(
            "prevoir_jour : aucune journee clôturee (watermark "
            f"{rapport.watermark!r}). Rien ne peut etre prevu ; aucun jour "
            "n'est fabrique pour compenser."
        )
    return dernier + pd.Timedelta(days=1)


def construire_predicteur(historique: pd.DataFrame) -> Predicteur:
    """Predicteur porteur de l'historique DENSE et du calendrier des feries.

    `regle_paie` exige le referentiel des feries chomes : sans lui, le dernier
    jour ouvre du mois serait mal place et l'evenement de paie tomberait a la
    mauvaise date. `regles.py` leve plutot que de l'accepter vide.
    """
    from src.config_loader import load_config
    from src.models.validate_subgroup_B import charger_feries_chomes

    config = load_config()
    return Predicteur(
        historique=historique,
        feries=charger_feries_chomes(config),
        config=config,
    )


def prevoir(
    produit_ids: tuple[int, ...] = PRODUITS_JOUR,
    source=None,
    date_cible: pd.Timestamp | None = None,
    flux: str | None = None,
):
    """Produit les trois previsions jour. Aucune ecriture.

    Parameters
    ----------
    flux : str, optional
        Flux d'agregation dont le watermark decide de la clôture des journees.
        Simple PASSE-PLAT vers `historique_jour_dense` : aucune logique n'est
        ajoutee ici. ``None`` conserve le comportement du CLI — le flux est
        alors resolu par `flux_batch()`, donc par `MYWAFACASH_BATCH_FLUX`.

        Un appelant qui SAIT sur quel flux il tourne — le scenario de demo, dont
        le batch ecrit sur `etat.scenario` — passe son nom explicitement. Le
        laisser deduire de la variable d'environnement ferait lire l'etat d'un
        AUTRE flux : `batch_agregation_etat` en porte plusieurs, aux watermarks
        divergents, et la journee serait declaree clôturee sur la foi d'un flux
        sans rapport avec la demonstration en cours.

    Returns
    -------
    (list[ResultatPrevision], RapportDensification, pandas.Timestamp)
    """
    from src.data.referentiel_produits import charger_referentiel_produits

    if source is None:
        source = SourceMonitoringSql()

    historique, densification = historique_jour_dense(
        produit_ids, source=source, flux=flux
    )
    cible = date_cible if date_cible is not None else jour_a_prevoir(densification)

    referentiel = charger_referentiel_produits()
    libelle_de = dict(
        zip(
            referentiel["produit_id"].astype(int),
            referentiel["produit"].astype(str),
        )
    )

    predicteur = construire_predicteur(historique)
    resultats = []
    for produit_id in produit_ids:
        produit = libelle_de[int(produit_id)]
        # `horizon=1` a la maille jour : l'instant d'ORIGINE est la veille du
        # jour vise (cf. `date_visee` dans le predicteur).
        demande = DemandePrevision(
            produit=produit,
            instant=cible - pd.Timedelta(days=1),
            horizon=1,
        )
        resultats.append(predicteur.predire(demande))
    return resultats, densification, cible


def _journaliser(resultats, densification, cible) -> bool:
    """Affiche le constat et rend `True` si les trois resultats sont `ok`."""
    print(f"\nwatermark batch      : {densification.watermark}")
    print(f"jour prevu           : {cible.date()}")

    print("\n--- historique dense ---")
    for produit, grille in densification.jours_grille.items():
        print(
            f"  {produit:<28} premiere={densification.premiere_observation[produit].date()} "
            f"grille={grille:>4} reels={densification.jours_reels[produit]:>4} "
            f"zeros={densification.jours_zeros[produit]:>4} "
            f"nan={densification.jours_inconnus[produit]:>3} "
            f"connus={densification.jours_connus[produit]:>4}"
        )
    if densification.produits_absents:
        print(f"  AUCUNE observation : {densification.produits_absents}")

    print("\n--- previsions ---")
    tous_ok = True
    for resultat in resultats:
        print(
            f"  {resultat.produit:<28} strategie={resultat.strategie_code:<12} "
            f"maille={resultat.maille!s:<6} statut={resultat.statut:<24} "
            f"prediction={resultat.prediction}"
        )
        if resultat.statut != "ok":
            tous_ok = False
            if resultat.message:
                print(f"      -> {resultat.message}")
    return tous_ok


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    parseur = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parseur.add_argument(
        "--ecrire",
        action="store_true",
        help="persiste les resultats dans monitoring_predictions",
    )
    parseur.add_argument(
        "--forcer",
        action="store_true",
        help="ecrit meme si un produit n'est pas 'ok' (les refus ne sont "
        "jamais convertis en valeur : ils s'ecrivent AVEC leur statut)",
    )
    parseur.add_argument(
        "--date",
        default=None,
        help="jour a prevoir (AAAA-MM-JJ). Par defaut, lendemain du dernier "
        "jour clôture par le batch.",
    )
    args = parseur.parse_args(argv)

    cible_forcee = pd.Timestamp(args.date).normalize() if args.date else None
    resultats, densification, cible = prevoir(date_cible=cible_forcee)
    tous_ok = _journaliser(resultats, densification, cible)

    if not args.ecrire:
        print("\n(lecture seule ; utiliser --ecrire pour persister)")
        return 0 if tous_ok else 1

    if not tous_ok and not args.forcer:
        print(
            "\nECRITURE ANNULEE : au moins un produit n'est pas 'ok'. "
            "Aucun jour n'est fabrique pour y remedier ; utiliser --forcer "
            "pour persister les statuts tels quels."
        )
        return 1

    rapport = EcrivainPredictions().ecrire(resultats)
    print(
        f"\necriture : {rapport.ecrites} ligne(s) persistee(s), "
        f"{rapport.ignorees_hors_maille} ignoree(s) hors maille"
    )
    return 0 if tous_ok else 1


if __name__ == "__main__":
    sys.exit(main())
