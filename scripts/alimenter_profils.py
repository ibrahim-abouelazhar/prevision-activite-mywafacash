r"""Alimente `dbo.monitoring_profils_produits` (etape P8-6).

    python -m scripts.alimenter_profils --fin 2026-05-01
    python -m scripts.alimenter_profils --fin 2026-05-01 --semaines 12

Chaine executee, sans aucun calcul dans le dashboard :

    dbo.monitoring_activite_produits
              -> lire_monitoring()            (P8-2)
              -> calculer_profils()           (P8-6, tout le calcul Python)
              -> EcrivainProfils.ecrire()     (MERGE idempotent)
    dbo.monitoring_profils_produits

Le script est REJOUABLE : la cle metier interdit tout doublon, et un recalcul
a l'identique ne touche meme pas `date_derniere_maj`.

Il ne LIT que `monitoring_activite_produits` et `dbo.batch_agregation_etat`, et
n'ECRIT que `monitoring_profils_produits`. Aucune autre table n'est ouverte en
ecriture, aucun modele n'est charge, aucune prevision n'est produite.

`--fin` est OBLIGATOIRE : la fenetre d'observation qui a produit un profil doit
etre explicite et tracable, jamais deduite silencieusement de l'horloge.

LE WATERMARK (branchement P9-13)
--------------------------------
`monitoring_activite_produits` est SPARSE : le batch n'y ecrit jamais de zero.
Une periode absente y recouvre donc deux realites — « couverte, rien compte »
(un VRAI zero) et « pas encore traitee » (une ignorance) — que seule la borne
de traitement du batch separe.

Ce script transmet donc a `calculer_profils` le watermark REEL du flux, lu par
`src.api.service_activite.watermark_batch`. Ni le flux ni la table d'etat ne
sont choisis ici : le flux vient de `flux_batch()` (`MYWAFACASH_BATCH_FLUX`) et
la table de `architecture_batch()` (`MYWAFACASH_BATCH_ARCHITECTURE`), exactement
comme pour le dashboard. Les deux vues lisent ainsi la meme borne, et le profil
cesse de diverger de la moyenne historique affichee — c'est la raison d'etre de
la correction P9-13, et elle serait perdue si ce script portait son propre
aiguillage.

Sans watermark, le script REFUSE plutot que de retomber silencieusement sur
l'ancien calcul : des profils biaises ecrits dans la vraie table seraient
indiscernables des profils corrigés. `--sans-watermark` permet de forcer
l'ancien comportement, mais il faut alors le demander explicitement — c'est le
meme principe que `--fin`.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))

import pandas as pd  # noqa: E402

from database.connexion import parametres  # noqa: E402

# La lecture du watermark n'est PAS reecrite ici : `watermark_batch` resout le
# flux (`MYWAFACASH_BATCH_FLUX`) et interprete `watermark_date_op` exactement
# comme le dashboard. Une seconde implementation ferait diverger le profil de
# la moyenne affichee — le defaut meme que la correction P9-13 supprime.
from src.api.service_activite import (  # noqa: E402
    architecture_batch,
    flux_batch,
    watermark_batch,
)
from src.data.lecture_monitoring import lire_monitoring  # noqa: E402
from src.data.profils_produits import (  # noqa: E402
    NB_OCCURRENCES_DEFAUT,
    EcrivainProfils,
    calculer_profils,
    fenetre_occurrences,
)


def analyser_arguments(argv=None) -> argparse.Namespace:
    analyseur = argparse.ArgumentParser(description=__doc__)
    analyseur.add_argument(
        "--fin",
        required=True,
        help="Derniere date OBSERVEE de la fenetre historique (incluse), AAAA-MM-JJ",
    )
    # `--occurrences` nomme la fenetre dans son unite METIER : le nombre
    # d'observations qui fonderont la moyenne de secours. `--semaines` reste
    # accepte et vise la MEME variable — une occurrence vaut une semaine a
    # chacune des trois mailles — pour ne casser aucune invocation existante.
    analyseur.add_argument(
        "--occurrences",
        "--semaines",
        dest="occurrences",
        type=int,
        default=NB_OCCURRENCES_DEFAUT,
        help=(
            "Profondeur de la fenetre, en occurrences par profil "
            f"(defaut : {NB_OCCURRENCES_DEFAUT}). Une occurrence = une semaine."
        ),
    )
    analyseur.add_argument(
        "--simulation",
        action="store_true",
        help="Calcule et affiche, sans ecrire en base",
    )
    analyseur.add_argument(
        "--sans-watermark",
        action="store_true",
        help=(
            "Calcule SANS deduire les zeros des periodes couvertes (ancien "
            "comportement, profils surestimes sur les produits intermittents). "
            "A n'utiliser que sciemment."
        ),
    )
    return analyseur.parse_args(argv)


def _origine_watermark() -> tuple[str, str]:
    """`(table, colonne)` d'ou vient la borne, selon l'architecture du processus.

    Sert UNIQUEMENT a rediger un message d'erreur exact. Les noms sont pris aux
    constantes de `lecture_dashboard`, jamais recopies : une table renommee
    la-bas ne doit pas laisser ici un message perime.
    """
    from src.api import lecture_dashboard

    if architecture_batch() == "temps_reel":
        return lecture_dashboard.TABLE_ETAT_TEMPS_REEL, "derniere_borne_fin"
    return lecture_dashboard.TABLE_ETAT_BATCH, "watermark_date_op"


def resoudre_watermark(sans_watermark: bool = False):
    """Watermark a transmettre a `calculer_profils`, ou leve.

    Rend `(watermark, flux)`. `watermark` vaut `None` UNIQUEMENT si l'ancien
    comportement a ete demande explicitement.

    Le refus est volontaire. Retomber en silence sur `watermark=None` ecrirait
    dans la vraie table des profils calcules selon l'ancienne regle — donc
    surestimes sur les produits intermittents — sans que rien ne les distingue
    ensuite des profils corriges. Le meme raisonnement rend `--fin` obligatoire.
    """
    flux = flux_batch()
    if sans_watermark:
        return None, flux

    watermark = watermark_batch()
    if watermark is None:
        # La table et la colonne dependent de l'architecture du PROCESSUS
        # (D-3). Les nommer en dur enverrait l'exploitant verifier la mauvaise
        # table le jour ou le processus tourne en architecture temps reel.
        table, colonne = _origine_watermark()
        raise SystemExit(
            f"Aucun watermark pour le flux {flux!r} : le flux est inconnu de "
            f"{table}, ou son {colonne} est NULL.\n"
            "Sans borne de traitement, une periode absente ne peut pas etre "
            "distinguee d'un vrai zero, et les profils seraient surestimes.\n"
            "Verifiez MYWAFACASH_BATCH_FLUX, ou passez --sans-watermark pour "
            "forcer sciemment l'ancien calcul."
        )
    return watermark, flux


def main(argv=None) -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s : %(message)s"
    )
    args = analyser_arguments(argv)

    config = parametres()
    fenetre = fenetre_occurrences(args.fin, args.occurrences)
    watermark, flux = resoudre_watermark(args.sans_watermark)

    print(f"Serveur : {config['serveur']}    Base : {config['base']}")
    print(f"Fenetre historique : {fenetre}")
    if watermark is None:
        print(f"Flux : {flux}    Watermark : AUCUN (--sans-watermark)")
        print("  ATTENTION : les periodes absentes ne sont PAS comptees comme "
              "zero.\n  Les profils des produits intermittents sont "
              "surestimes.\n")
    else:
        print(f"Flux : {flux}    Watermark : {watermark}\n")

    source = lire_monitoring(debut=fenetre.debut, fin=fenetre.fin)
    profils, rapport = calculer_profils(
        source, fenetre=fenetre, watermark=watermark
    )

    print(f"Lignes lues dans monitoring_activite_produits : {rapport.lignes_source}")
    print(f"Lignes retenues apres perimetre et maille     : {rapport.lignes_retenues}")
    print(f"  dont ecartees pour maille incoherente       : "
          f"{rapport.lignes_maille_incoherente}")
    print(f"Produits hors perimetre ecartes               : "
          f"{len(rapport.produits_hors_perimetre_ecartes)} "
          f"{rapport.produits_hors_perimetre_ecartes}")
    if watermark is not None:
        # Les deux compteurs de la correction P9-13. `periodes_non_couvertes`
        # est ce qu'un `fillna(0)` global aurait fabrique a tort : le voir non
        # nul est normal des que la fenetre depasse le watermark.
        print(f"Zeros DEDUITS (periode couverte, aucune ligne): "
              f"{rapport.zeros_deduits}")
        print(f"Periodes NON couvertes, laissees absentes     : "
              f"{rapport.periodes_non_couvertes}")
    print(f"\nProfils calcules : {rapport.profils} "
          f"sur {rapport.produits_profiles} produit(s)")
    for niveau, nombre in sorted(rapport.profils_par_niveau.items()):
        print(f"  {niveau:<6} : {nombre}")
    for avertissement in rapport.avertissements:
        print(f"  AVERTISSEMENT : {avertissement}")

    if profils.empty:
        print("\nAucun profil a ecrire.")
        return 0

    apercu = profils.head(8)[
        [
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
        ]
    ]
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(f"\nApercu :\n{apercu.to_string(index=False)}")

    if args.simulation:
        print("\n--simulation : rien n'a ete ecrit.")
        return 0

    compteurs = EcrivainProfils().ecrire(profils)
    print(
        f"\nEcriture : {compteurs['inserees']} insertion(s), "
        f"{compteurs['mises_a_jour']} mise(s) a jour, "
        f"{compteurs['inchangees']} inchangee(s)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
