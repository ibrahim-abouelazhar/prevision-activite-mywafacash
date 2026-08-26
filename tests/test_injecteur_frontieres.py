"""Frontieres de STEP de `InjecteurCsv` — non-regression du defaut A-1.

Le defaut, tel qu'observe en P9-5
---------------------------------
Quatre transactions de `MyWafacash.csv` (2026-05-04 a 09:30, 10:45, 11:15 et
11:45, toutes en `HH:MM:00`) n'etaient injectees par AUCUN pas : ni perdues par
un doublon, ni rejetees par SQL, ni ecartees par la causalite — simplement
jamais lues.

Cause : `IndexCsv.construire` retenait, pour chaque minute, le DERNIER offset
rencontre. Le CSV etant decroissant, c'est la ligne la plus ANCIENNE de cette
minute. Un `seek()` sur cette position saute donc toutes les autres lignes de
la MEME minute, qui la precedent dans le fichier alors qu'elles sont tout aussi
`<= instant`. Une minute-frontiere portant plusieurs lignes perdait ainsi
toutes celles qui n'etaient pas la derniere du fichier.

Ces tests fixent le contrat que la correction doit tenir : la PARTITION en pas
d'un intervalle est exacte — chaque ligne appartient a exactement un pas.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.data.injecteur_csv import (
    SEPARATEUR,
    VERSION_INDEX,
    IndexCsv,
    InjecteurCsv,
)
from tests.test_demo_p8_6a import ecrire_csv


BORNES_QUART = [
    f"2026-05-04 {h:02d}:{m:02d}" for h in range(9, 12) for m in (0, 15, 30, 45)
][1:] + ["2026-05-04 12:00"]


# ---------------------------------------------------------------------------
# Outils : la partition en pas, jouee sans SQL
# ---------------------------------------------------------------------------


def _injecteur(csv: Path, index: IndexCsv | None = None) -> InjecteurCsv:
    """`InjecteurCsv` sans connexion : seul le chemin de LECTURE est teste.

    Le defaut A-1 se situait dans le positionnement par index, donc en amont de
    toute ecriture. Monter une base double ici n'ajouterait rien et masquerait
    la perte derriere l'idempotence SHA-256.
    """
    injecteur = InjecteurCsv.__new__(InjecteurCsv)
    injecteur.chemin_csv = Path(csv)
    injecteur.batch_id = "test"
    injecteur.taille_lot = 100
    injecteur._connexion = None
    injecteur._index = index if index is not None else IndexCsv.construire(csv)
    injecteur._flux = None
    injecteur._instant_courant = None
    return injecteur


def recolter(csv: Path, depart: str, bornes: list[str]) -> list[tuple[str, str]]:
    """Joue les pas `bornes` depuis `depart` et rend les (ref, date) collectes."""
    injecteur = _injecteur(csv)
    injecteur.ouvrir(pd.Timestamp(depart))
    recoltees: list[tuple[str, str]] = []
    try:
        for borne in bornes:
            instant = pd.Timestamp(borne)
            for champs in injecteur._lignes_entre(injecteur._instant_courant, instant):
                recoltees.append((champs[0], champs[1]))
            injecteur._instant_courant = instant
    finally:
        injecteur.fermer()
    return recoltees


def attendues(horodatages: list[str], depart: str, fin: str) -> int:
    """Nombre de lignes dans `]depart, fin]`, compte independamment de l'index."""
    bas = pd.Timestamp(depart).strftime("%Y-%m-%d %H:%M:%S")
    haut = pd.Timestamp(fin).strftime("%Y-%m-%d %H:%M:%S")
    return sum(1 for h in horodatages if bas < h <= haut)


def verifier_partition(csv, horodatages, depart, bornes):
    """Assemble les trois proprietes : 0 doublon, 0 perte, causalite."""
    recoltees = recolter(csv, depart, bornes)
    refs = [r for r, _ in recoltees]

    assert len(refs) == len(set(refs)), "une ligne a ete injectee deux fois"
    assert len(refs) == attendues(horodatages, depart, bornes[-1]), (
        "perte : toutes les lignes de la fenetre ne sont pas recoltees"
    )
    bas = pd.Timestamp(depart).strftime("%Y-%m-%d %H:%M:%S")
    haut = pd.Timestamp(bornes[-1]).strftime("%Y-%m-%d %H:%M:%S")
    for _, date_op in recoltees:
        assert bas < date_op <= haut, f"hors fenetre : {date_op}"
    return recoltees


# ---------------------------------------------------------------------------
# A. Le defaut A-1 lui-meme
# ---------------------------------------------------------------------------


def test_ligne_exactement_sur_la_borne_haute(tmp_path):
    """`HH:MM:00` sur la borne haute appartient au pas — bornes `]bas, haut]`."""
    horodatages = ["2026-05-04 09:29:00", "2026-05-04 09:30:00"]
    csv = ecrire_csv(tmp_path / "c.csv", horodatages)
    recoltees = recolter(csv, "2026-05-04 09:00", ["2026-05-04 09:30"])
    assert [d for _, d in recoltees] == horodatages


def test_ligne_exactement_sur_la_borne_basse_exclue(tmp_path):
    """La borne basse est EXCLUE : elle appartient au pas precedent, une fois."""
    horodatages = ["2026-05-04 09:15:00", "2026-05-04 09:20:00"]
    csv = ecrire_csv(tmp_path / "c.csv", horodatages)
    recoltees = recolter(
        csv, "2026-05-04 09:00", ["2026-05-04 09:15", "2026-05-04 09:30"]
    )
    assert [d for _, d in recoltees] == horodatages
    assert len({r for r, _ in recoltees}) == 2


def test_minute_frontiere_partagee_defaut_a1(tmp_path):
    """Le cas exact du defaut : la minute de la borne porte PLUSIEURS lignes.

    Avec l'ancien index (dernier offset de la minute), seule la plus ancienne
    des lignes de `09:30` etait atteignable ; les autres etaient perdues.
    """
    horodatages = [
        "2026-05-04 09:29:00",
        "2026-05-04 09:30:00",
        "2026-05-04 09:30:20",
        "2026-05-04 09:30:59",
        "2026-05-04 09:31:00",
    ]
    csv = ecrire_csv(tmp_path / "c.csv", horodatages)
    verifier_partition(
        csv,
        horodatages,
        "2026-05-04 09:00",
        ["2026-05-04 09:30", "2026-05-04 09:45"],
    )


def test_plusieurs_lignes_a_la_meme_seconde_de_frontiere(tmp_path):
    """Trois lignes distinctes a `09:30:00` : les trois sont recoltees."""
    horodatages = [
        "2026-05-04 09:29:00",
        "2026-05-04 09:30:00",
        "2026-05-04 09:30:00",
        "2026-05-04 09:30:00",
        "2026-05-04 09:31:00",
    ]
    csv = ecrire_csv(tmp_path / "c.csv", horodatages)
    recoltees = verifier_partition(
        csv,
        horodatages,
        "2026-05-04 09:00",
        ["2026-05-04 09:30", "2026-05-04 09:45"],
    )
    assert sum(1 for _, d in recoltees if d == "2026-05-04 09:30:00") == 3


def test_plusieurs_lignes_a_la_meme_minute_hors_frontiere(tmp_path):
    """Une minute dense NON frontiere reste complete elle aussi."""
    horodatages = [f"2026-05-04 09:22:{s:02d}" for s in range(0, 60, 7)]
    csv = ecrire_csv(tmp_path / "c.csv", horodatages)
    verifier_partition(csv, horodatages, "2026-05-04 09:00", ["2026-05-04 09:30"])


def test_les_quatre_horodatages_de_p9_5(tmp_path):
    """Les 4 lignes nommement perdues en P9-5, chacune sur une frontiere de pas.

    Chaque minute concernee porte volontairement plusieurs lignes : c'est cette
    configuration, et non le `:00` seul, qui declenchait la perte.
    """
    frontieres = [
        "2026-05-04 09:30",
        "2026-05-04 10:45",
        "2026-05-04 11:15",
        "2026-05-04 11:45",
    ]
    horodatages = []
    for minute in frontieres:
        horodatages += [f"{minute}:00", f"{minute}:00", f"{minute}:41"]
    csv = ecrire_csv(tmp_path / "c.csv", horodatages)

    recoltees = verifier_partition(
        csv, horodatages, "2026-05-04 09:00", BORNES_QUART
    )
    for minute in frontieres:
        obtenues = [d for _, d in recoltees if d.startswith(minute)]
        assert obtenues.count(f"{minute}:00") == 2, minute


# ---------------------------------------------------------------------------
# B. Proprietes generales de la partition
# ---------------------------------------------------------------------------


@pytest.fixture()
def csv_dense(tmp_path: Path) -> tuple[Path, list[str]]:
    """09:00 -> 12:00, plusieurs lignes par minute, dont beaucoup en `:00`."""
    horodatages: list[str] = []
    instant = pd.Timestamp("2026-05-04 09:00:00")
    fin = pd.Timestamp("2026-05-04 12:00:00")
    rang = 0
    while instant <= fin:
        for seconde in (0, 0, 13, 47):
            if rang % 3 == 0 or seconde == 0:
                horodatages.append(
                    (instant + pd.Timedelta(seconds=seconde)).strftime(
                        "%Y-%m-%d %H:%M:%S"
                    )
                )
        rang += 1
        instant += pd.Timedelta(minutes=1)
    horodatages = [h for h in horodatages if h <= "2026-05-04 12:00:00"]
    return ecrire_csv(tmp_path / "dense.csv", horodatages), horodatages


def test_partition_complete_sans_perte_ni_doublon(csv_dense):
    """La reunion des pas de 15 min reconstitue EXACTEMENT la fenetre."""
    csv, horodatages = csv_dense
    verifier_partition(csv, horodatages, "2026-05-04 09:00", BORNES_QUART)


def test_pas_de_15_min_et_pas_d_une_heure_donnent_le_meme_ensemble(csv_dense):
    """La reunion ne depend pas du DECOUPAGE choisi."""
    csv, _ = csv_dense
    fins = ["2026-05-04 10:00", "2026-05-04 11:00", "2026-05-04 12:00"]
    par_heure = sorted(recolter(csv, "2026-05-04 09:00", fins))
    par_quart = sorted(recolter(csv, "2026-05-04 09:00", BORNES_QUART))
    assert par_heure == par_quart


def test_un_seul_pas_equivaut_a_la_somme_des_pas(csv_dense):
    """Un pas unique couvrant la fenetre rend le meme ensemble que 12 pas."""
    csv, _ = csv_dense
    entier = sorted(recolter(csv, "2026-05-04 09:00", ["2026-05-04 12:00"]))
    decoupe = sorted(recolter(csv, "2026-05-04 09:00", BORNES_QUART))
    assert entier == decoupe


def test_causalite_aucune_ligne_du_futur(csv_dense):
    """Aucun pas ne rend `MN_date_op > temps simule` (invariant P8-6A)."""
    csv, _ = csv_dense
    injecteur = _injecteur(csv)
    injecteur.ouvrir(pd.Timestamp("2026-05-04 09:00"))
    try:
        for borne in BORNES_QUART:
            instant = pd.Timestamp(borne)
            haut = instant.strftime("%Y-%m-%d %H:%M:%S")
            for champs in injecteur._lignes_entre(injecteur._instant_courant, instant):
                assert champs[1] <= haut, f"futur injecte : {champs[1]} > {haut}"
            injecteur._instant_courant = instant
    finally:
        injecteur.fermer()


def test_ordre_chronologique_croissant_malgre_csv_decroissant(csv_dense):
    """Le CSV est decroissant ; ce qui sort d'un pas est CROISSANT."""
    csv, _ = csv_dense
    dates = [d for _, d in recolter(csv, "2026-05-04 09:00", ["2026-05-04 12:00"])]
    assert dates == sorted(dates)


def test_reprise_pause_resume_ne_perd_ni_ne_duplique(csv_dense):
    """Un arret entre deux pas, puis reouverture au temps relu, est neutre.

    C'est le scenario P9-5 : `ouvrir()` est rappele avec le temps simule
    persiste, sans aucune position en octets. Un injecteur NEUF est construit a
    chaque pas, ce qui simule autant de couples PAUSE / RESUME.
    """
    csv, horodatages = csv_dense
    index = IndexCsv.construire(csv)

    recoltees: list[tuple[str, str]] = []
    courant = "2026-05-04 09:00"
    for borne in BORNES_QUART:
        injecteur = _injecteur(csv, index)
        injecteur.ouvrir(pd.Timestamp(courant))
        try:
            for champs in injecteur._lignes_entre(
                pd.Timestamp(courant), pd.Timestamp(borne)
            ):
                recoltees.append((champs[0], champs[1]))
        finally:
            injecteur.fermer()
        courant = borne

    refs = [r for r, _ in recoltees]
    assert len(refs) == len(set(refs)), "doublon apres reprise"
    assert len(refs) == attendues(
        horodatages, "2026-05-04 09:00", "2026-05-04 12:00"
    ), "perte apres reprise"


# ---------------------------------------------------------------------------
# C. L'index lui-meme
# ---------------------------------------------------------------------------


def test_offset_de_minute_pointe_sur_la_ligne_la_plus_recente(tmp_path):
    """Contrat de l'index apres correction : PREMIER offset de la minute.

    C'est l'inversion exacte du defaut. Le verifier ici evite qu'une
    optimisation future retablisse l'ecrasement sans que rien ne s'en apercoive.
    """
    horodatages = [
        "2026-05-04 09:30:00",
        "2026-05-04 09:30:30",
        "2026-05-04 09:30:59",
    ]
    csv = ecrire_csv(tmp_path / "c.csv", horodatages)
    index = IndexCsv.construire(csv)
    with open(csv, "r", encoding="utf-8-sig", newline="") as flux:
        flux.seek(index.offsets["2026-05-04 09:30"])
        lues = [ligne.split(SEPARATEUR)[1] for ligne in flux]
    assert lues[0] == "2026-05-04 09:30:59"  # la plus RECENTE de la minute
    assert len(lues) == 3  # toute la minute reste lisible en avancant


def test_cache_d_index_ancienne_version_est_reconstruit(tmp_path):
    """Un cache ecrit AVANT la correction ne doit pas etre relu tel quel.

    Sans ce garde-fou, `MyWafacash.csv.index_demo.json` deja present sur disque
    reintroduirait le defaut A-1 alors meme que le code est corrige : le CSV,
    lui, n'a pas change, donc la comparaison des dates de modification declare
    le cache valide.
    """
    horodatages = ["2026-05-04 09:30:00", "2026-05-04 09:30:30"]
    csv = ecrire_csv(tmp_path / "c.csv", horodatages)
    cache = IndexCsv.chemin_cache(csv)
    cache.write_text(
        json.dumps(
            {"version": 1, "offsets": {"2026-05-04 09:30": 99999}, "entete_fin": 0}
        ),
        encoding="utf-8",
    )

    index = IndexCsv.charger_ou_construire(csv)
    assert index.offsets["2026-05-04 09:30"] != 99999
    assert json.loads(cache.read_text(encoding="utf-8"))["version"] == VERSION_INDEX


def test_cache_de_version_courante_est_relu(tmp_path):
    """Le cache reste utile : meme version, aucune reconstruction."""
    horodatages = ["2026-05-04 09:30:00", "2026-05-04 09:31:00"]
    csv = ecrire_csv(tmp_path / "c.csv", horodatages)
    IndexCsv.charger_ou_construire(csv)  # ecrit le cache

    cache = IndexCsv.chemin_cache(csv)
    donnees = json.loads(cache.read_text(encoding="utf-8"))
    donnees["offsets"]["marqueur-temoin"] = 42
    cache.write_text(json.dumps(donnees), encoding="utf-8")

    relu = IndexCsv.charger_ou_construire(csv)
    assert "marqueur-temoin" in relu.offsets  # le cache a bien ete relu
