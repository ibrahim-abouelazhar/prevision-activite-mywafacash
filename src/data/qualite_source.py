"""Fiche technique de qualite du fichier source (plan de travail 1.3).

Produit ``reports/qualite_donnees.md`` a partir d'UNE seule passe de lecture
par blocs sur ``data/raw/MyWafacash.csv`` : volumetrie reelle, bornes de dates,
taux de valeurs manquantes, doublons de reference, inventaire exhaustif des
libelles de service, jours calendaires sans activite et distribution horaire.

Ce module ne DECIDE rien et ne corrige rien : il qualifie. En particulier les
doublons de ``MN_ref_op`` sont COMPTES et rapportes, jamais supprimes — la
regle metier arretee avec l'encadrant est « 1 ligne = 1 transaction »
(CDC 4.1), les jambes emission et reception d'un meme transfert partageant
legitimement la meme reference.

Usage
-----
    python -m src.data.qualite_source
"""

from __future__ import annotations

import argparse
import logging
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from src.config_loader import load_config
from src.data.load_data import chemin_source, lire_blocs, lire_premieres_lignes

logger = logging.getLogger(__name__)

# Volumetrie annoncee au cahier des charges (section 4.1), a confronter au reel.
LIGNES_ANNONCEES = 8_884_029
LIBELLES_ANNONCES = 46


def _cle_normalisee(libelle: str) -> str:
    """Cle de rapprochement des libelles quasi identiques.

    Neutralise successivement : espaces de bord, casse, accents et espaces
    internes multiples. Deux libelles partageant cette cle sans etre
    strictement egaux sont le risque n 1 du CDC section 10 (faux produits
    crees, ou produits ecartes silencieusement).
    """
    sans_accent = "".join(
        c for c in unicodedata.normalize("NFKD", libelle) if not unicodedata.combining(c)
    )
    return " ".join(sans_accent.casefold().split())


def profiler_source(config: dict) -> dict:
    """Parcourt le fichier source par blocs et renvoie les statistiques brutes.

    Une seule passe, aucun bloc conserve : seuls des agregats de taille bornee
    sont accumules (compteurs par libelle, par date, par heure, empreintes des
    references).
    """
    col = config["donnees"]["colonnes"]
    colonnes = [col["reference"], col["date"], col["carte"], col["produit"], col["montant"]]

    lignes_totales = 0
    manquants = Counter()
    libelles_bruts: Counter = Counter()
    par_date: Counter = Counter()
    par_heure: Counter = Counter()
    par_date_heure: Counter = Counter()
    empreintes: list[np.ndarray] = []
    horodatage_min: pd.Timestamp | None = None
    horodatage_max: pd.Timestamp | None = None

    for bloc in lire_blocs(config, colonnes=colonnes, parser_date=True):
        lignes_totales += len(bloc)

        for nom in colonnes:
            manquants[nom] += int(bloc[nom].isna().sum())

        libelles_bruts.update(bloc[col["produit"]].dropna().value_counts().to_dict())

        # Empreintes 64 bits des references : un set Python de 8,9 M de chaines
        # depasserait le gigaoctet, l'empreinte tient en 8 octets par ligne.
        empreintes.append(pd.util.hash_array(bloc[col["reference"]].to_numpy(dtype=object)))

        horodatage = bloc["_horodatage"]
        courant_min, courant_max = horodatage.min(), horodatage.max()
        horodatage_min = courant_min if horodatage_min is None else min(horodatage_min, courant_min)
        horodatage_max = courant_max if horodatage_max is None else max(horodatage_max, courant_max)

        dates = horodatage.dt.normalize()
        heures = horodatage.dt.hour
        par_date.update(dates.value_counts().to_dict())
        par_heure.update(heures.value_counts().to_dict())
        par_date_heure.update(
            pd.DataFrame({"date": dates.to_numpy(), "heure": heures.to_numpy()})
            .value_counts()
            .to_dict()
        )

    empreintes_concat = np.concatenate(empreintes) if empreintes else np.array([], dtype=np.uint64)
    _, occurrences = np.unique(empreintes_concat, return_counts=True)
    references_distinctes = len(occurrences)
    lignes_en_doublon = int(occurrences[occurrences > 1].sum())
    references_dupliquees = int((occurrences > 1).sum())

    return {
        "lignes_totales": lignes_totales,
        "manquants": dict(manquants),
        "libelles_bruts": libelles_bruts,
        "par_date": par_date,
        "par_heure": par_heure,
        "par_date_heure": par_date_heure,
        "horodatage_min": horodatage_min,
        "horodatage_max": horodatage_max,
        "references_distinctes": references_distinctes,
        "references_dupliquees": references_dupliquees,
        "lignes_en_doublon": lignes_en_doublon,
        "colonnes": colonnes,
    }


def groupes_libelles_ambigus(libelles: Counter) -> list[list[tuple[str, int]]]:
    """Regroupe les libelles qui ne different que par espaces, casse ou accents."""
    groupes: dict[str, list[tuple[str, int]]] = {}
    for libelle, nb in libelles.items():
        groupes.setdefault(_cle_normalisee(libelle), []).append((libelle, nb))
    return [
        sorted(membres, key=lambda x: -x[1])
        for membres in groupes.values()
        if len(membres) > 1
    ]


def _table_markdown(entetes: list[str], lignes: list[list[str]]) -> str:
    """Rend une table markdown simple."""
    sortie = ["| " + " | ".join(entetes) + " |"]
    sortie.append("|" + "|".join("---" for _ in entetes) + "|")
    for ligne in lignes:
        sortie.append("| " + " | ".join(str(c) for c in ligne) + " |")
    return "\n".join(sortie)


def rediger_rapport(config: dict, stats: dict, entete_brut: list[str]) -> str:
    """Compose le contenu markdown de ``reports/qualite_donnees.md``."""
    donnees = config["donnees"]
    col = donnees["colonnes"]
    debut = pd.Timestamp(donnees["date_debut"])
    fin = pd.Timestamp(donnees["date_fin"])
    total = stats["lignes_totales"]

    lignes = [
        "# Fiche technique de qualite — fichier source MyWafacash",
        "",
        "Genere par `python -m src.data.qualite_source` (plan de travail 1.3).",
        "Document DESCRIPTIF : rien n'est corrige ni supprime ici.",
        "",
        "## 1. Identification du fichier",
        "",
        _table_markdown(
            ["Propriete", "Valeur"],
            [
                ["Chemin", f"`{donnees['fichier_source']}`"],
                ["Taille", f"{chemin_source(config).stat().st_size / 1e6:.1f} Mo"],
                ["Separateur", f"`{donnees['separateur']}`"],
                ["Encodage", f"`{donnees['encoding']}`"],
                ["Format de date constate", f"`{donnees['format_date']}`"],
                ["Taille de bloc (chunksize)", f"{donnees['chunksize']:,}".replace(",", " ")],
            ],
        ),
        "",
        "En-tete reel du fichier :",
        "",
        "```",
        entete_brut[0] if entete_brut else "(vide)",
        "```",
        "",
        "Premieres lignes de donnees :",
        "",
        "```",
        *entete_brut[1:4],
        "```",
        "",
        "## 2. Volumetrie",
        "",
        _table_markdown(
            ["Mesure", "Valeur"],
            [
                ["Lignes annoncees (CDC 4.1)", f"{LIGNES_ANNONCEES:,}".replace(",", " ")],
                ["Lignes reellement lues", f"{total:,}".replace(",", " ")],
                [
                    "Ecart",
                    f"{total - LIGNES_ANNONCEES:+,}".replace(",", " "),
                ],
            ],
        ),
        "",
        "## 3. Bornes de dates",
        "",
        _table_markdown(
            ["Mesure", "Valeur"],
            [
                ["Periode annoncee", f"{debut.date()} -> {fin.date()}"],
                ["Horodatage minimum reel", str(stats["horodatage_min"])],
                ["Horodatage maximum reel", str(stats["horodatage_max"])],
                [
                    "Lignes hors periode annoncee",
                    f"{_lignes_hors_periode(stats['par_date'], debut, fin):,}".replace(",", " "),
                ],
                [
                    "Jours calendaires distincts avec au moins une transaction",
                    f"{len(stats['par_date'])}",
                ],
                [
                    "Jours attendus sur la periode",
                    f"{(fin - debut).days + 1}",
                ],
            ],
        ),
        "",
    ]

    # Jours sans aucune transaction
    calendrier_complet = pd.date_range(debut, fin, freq="D")
    presents = set(stats["par_date"])
    absents = [d for d in calendrier_complet if d not in presents]
    lignes += [
        "### 3.1 Jours calendaires sans aucune transaction (tous produits confondus)",
        "",
        f"**{len(absents)} jour(s)** sur les {len(calendrier_complet)} de la periode.",
        "",
    ]
    if absents:
        lignes += [
            "```",
            *[f"{d.date()} ({d.day_name()})" for d in absents],
            "```",
            "",
        ]

    # Valeurs manquantes
    lignes += [
        "## 4. Valeurs manquantes par colonne",
        "",
        _table_markdown(
            ["Colonne", "Manquants", "Taux"],
            [
                [
                    f"`{nom}`",
                    f"{stats['manquants'][nom]:,}".replace(",", " "),
                    f"{100 * stats['manquants'][nom] / total:.4f} %",
                ]
                for nom in stats["colonnes"]
            ],
        ),
        "",
        "## 5. Doublons de reference d'operation",
        "",
        "> Les doublons sont **comptes, jamais supprimes**. La regle metier arretee",
        "> avec l'encadrant est « 1 ligne = 1 transaction » : les jambes emission et",
        "> reception d'un meme transfert partagent legitimement la meme reference",
        "> et constituent deux produits distincts (CDC 4.1).",
        "",
        _table_markdown(
            ["Mesure", "Valeur"],
            [
                [f"Valeurs distinctes de `{col['reference']}`", f"{stats['references_distinctes']:,}".replace(",", " ")],
                ["References apparaissant plus d'une fois", f"{stats['references_dupliquees']:,}".replace(",", " ")],
                ["Lignes concernees par un doublon", f"{stats['lignes_en_doublon']:,}".replace(",", " ")],
                ["Part des lignes concernees", f"{100 * stats['lignes_en_doublon'] / total:.2f} %"],
            ],
        ),
        "",
        "## 6. Inventaire exhaustif des libelles de service",
        "",
        (
            f"**{len(stats['libelles_bruts'])} libelles bruts distincts** "
            f"(annonce au CDC : {LIBELLES_ANNONCES})."
        ),
        "",
        "Libelles **bruts**, tels qu'ils figurent dans le fichier : les espaces de",
        "bord sont rendus visibles par des delimiteurs `«` `»`.",
        "",
        _table_markdown(
            ["#", "Libelle brut", "Lignes", "Part"],
            [
                [
                    i,
                    f"«{libelle}»",
                    f"{nb:,}".replace(",", " "),
                    f"{100 * nb / total:.4f} %",
                ]
                for i, (libelle, nb) in enumerate(stats["libelles_bruts"].most_common(), start=1)
            ],
        ),
        "",
    ]

    # Libelles ambigus
    groupes = groupes_libelles_ambigus(stats["libelles_bruts"])
    lignes += [
        "### 6.1 Libelles ambigus (risque n 1 du CDC section 10)",
        "",
        "Libelles qui ne different que par des espaces de bord, la casse, les",
        "accents ou des espaces internes multiples. Sans nettoyage, chacun de ces",
        "groupes creerait de **faux produits distincts**.",
        "",
    ]
    if groupes:
        lignes += [
            _table_markdown(
                ["Groupe", "Libelles bruts confondus", "Lignes cumulees"],
                [
                    [
                        i,
                        " + ".join(f"«{lib}» ({nb:,})".replace(",", " ") for lib, nb in membres),
                        f"{sum(nb for _, nb in membres):,}".replace(",", " "),
                    ]
                    for i, membres in enumerate(groupes, start=1)
                ],
            ),
            "",
        ]
    else:
        lignes += ["Aucun groupe ambigu detecte.", ""]

    # Libelles porteurs d'espaces de bord, meme sans collision
    avec_espaces = [
        (lib, nb) for lib, nb in stats["libelles_bruts"].most_common() if lib != lib.strip()
    ]
    lignes += [
        "### 6.2 Libelles porteurs d'espaces de bord",
        "",
        "Libelles dont la version brute differe de sa version `.strip()`, meme",
        "lorsqu'aucune collision n'en resulte aujourd'hui. Le nettoyage reste",
        "indispensable : une seule ligne future ecrite sans espace suffirait a",
        "scinder le produit en deux.",
        "",
    ]
    if avec_espaces:
        lignes += [
            _table_markdown(
                ["Libelle brut", "Apres strip()", "Lignes"],
                [
                    [f"«{lib}»", f"«{lib.strip()}»", f"{nb:,}".replace(",", " ")]
                    for lib, nb in avec_espaces
                ],
            ),
            "",
        ]
    else:
        lignes += ["Aucun libelle porteur d'espaces de bord.", ""]

    # Distribution horaire
    heures = [stats["par_heure"].get(h, 0) for h in range(24)]
    maximum = max(heures) if heures else 0
    lignes += [
        "## 7. Distribution horaire globale",
        "",
        "Toutes transactions et tous produits confondus, sur l'integralite de la",
        "periode. Le comptage detaille (date, heure) est exporte dans",
        "`reports/comptage_date_heure.csv` ; il sert de matiere premiere a",
        "l'analyse du changement d'heure marocain (`reports/changement_heure.md`).",
        "",
        _table_markdown(
            ["Heure", "Transactions", "Part", "Histogramme"],
            [
                [
                    f"{h:02d}h",
                    f"{heures[h]:,}".replace(",", " "),
                    f"{100 * heures[h] / total:.2f} %",
                    "#" * round(40 * heures[h] / maximum) if maximum else "",
                ]
                for h in range(24)
            ],
        ),
        "",
    ]

    return "\n".join(lignes) + "\n"


def _lignes_hors_periode(par_date: Counter, debut: pd.Timestamp, fin: pd.Timestamp) -> int:
    """Nombre de lignes dont la date sort de la periode annoncee."""
    return sum(nb for date, nb in par_date.items() if date < debut or date > fin)


def exporter_par_date_heure(stats: dict, chemin: Path) -> pd.DataFrame:
    """Exporte le comptage (date, heure) : matiere premiere de l'analyse 3.7."""
    lignes = [
        {"date": date, "heure": heure, "nb_transactions": nb}
        for (date, heure), nb in stats["par_date_heure"].items()
    ]
    table = pd.DataFrame(lignes).sort_values(["date", "heure"]).reset_index(drop=True)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(chemin, index=False)
    logger.info("Comptage (date, heure) exporte vers %s (%d lignes)", chemin, len(table))
    return table


def main(chemin_config: str = "config/config.yaml") -> None:
    """Point d'entree CLI : profile la source et ecrit la fiche de qualite."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
    )
    config = load_config(chemin_config)

    entete_brut = lire_premieres_lignes(config, n=4)
    stats = profiler_source(config)

    chemin_rapport = Path(config["chemins"]["rapport_qualite"])
    chemin_rapport.parent.mkdir(parents=True, exist_ok=True)
    chemin_rapport.write_text(rediger_rapport(config, stats, entete_brut), encoding="utf-8")
    logger.info("Fiche de qualite ecrite : %s", chemin_rapport)

    exporter_par_date_heure(stats, Path("reports/comptage_date_heure.csv"))


if __name__ == "__main__":
    parseur = argparse.ArgumentParser(description=__doc__)
    parseur.add_argument("--config", default="config/config.yaml")
    main(parseur.parse_args().config)
