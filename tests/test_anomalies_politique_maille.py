"""Verrouillage de la politique de masquage des anomalies, PAR MAILLE (audit P5).

Ces tests ne verifient pas une preference de conception : ils CONSTATENT la
convention d'entrainement des deux LightGBM geles, et interdisent qu'elle derive
sans reentrainement.

    maille   entrainement observe                inference exigee
    15min    masque config.yaml, 58 lignes,      {"confirme", "provisoire"}
             sans distinction de statut
    heure    aucun masque (0 cible masquee)      frozenset()

Aucun modele n'est charge, aucune feature scientifique n'est recalculee.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.anomalies import (
    POLITIQUES_ANOMALIES_PAR_MAILLE,
    charger_anomalies,
    politique_pour_maille,
)
from src.inference.preparation import COLONNE_TRACE, preparer_historique

RACINE = Path(__file__).resolve().parents[1]
PRODUIT = "distribution cash express"


def _referentiel(lignes):
    table = pd.DataFrame(
        lignes,
        columns=[
            "type",
            "date_debut",
            "slot_debut",
            "date_fin",
            "slot_fin",
            "produit",
            "statut",
            "motif",
        ],
    )
    for colonne in ("date_debut", "date_fin"):
        table[colonne] = pd.to_datetime(table[colonne])
    for colonne in ("slot_debut", "slot_fin"):
        table[colonne] = table[colonne].astype(int)
    return table


def _entree(type_, date, slot_debut, slot_fin, statut, produit="*"):
    return (type_, date, slot_debut, date, slot_fin, produit, statut, "test")


def _table(maille, debut="2026-01-01", instant="2026-04-01 08:00"):
    pas = "15min" if maille == "15min" else "h"
    fin = pd.Timestamp(instant) - pd.Timedelta(minutes=15 if maille == "15min" else 60)
    idx = pd.date_range(pd.Timestamp(debut), fin, freq=pas)
    rng = np.random.default_rng(7)
    return pd.DataFrame(
        {
            "produit": PRODUIT,
            "slot_start": idx,
            "nbre_transaction": rng.integers(1, 50, len(idx)),
        }
    )


# --- 1 et 2. La politique elle-meme -------------------------------------------


def test_politique_15min_est_confirme_et_provisoire():
    """Exigence 1 : reproduit le masque config.yaml applique a l'entrainement."""
    assert politique_pour_maille("15min") == frozenset({"confirme", "provisoire"})


def test_politique_heure_est_vide():
    """Exigence 2 : final_heure a ete entraine SANS aucun masque."""
    assert politique_pour_maille("heure") == frozenset()


def test_politique_heure_est_bien_vide_et_non_absente():
    """Le frozenset vide est un choix, pas une cle oubliee dans le registre."""
    assert "heure" in POLITIQUES_ANOMALIES_PAR_MAILLE
    assert POLITIQUES_ANOMALIES_PAR_MAILLE["heure"] == frozenset()


def test_maille_jour_na_pas_de_politique():
    """La maille jour releve des regles de Classe 2, pas de ce referentiel."""
    with pytest.raises(KeyError):
        politique_pour_maille("jour")


# --- 3. Changement d'heure confirme -------------------------------------------


def test_changement_heure_confirme_masque_en_15min():
    """Exigence 3a."""
    ref = _referentiel([_entree("changement_heure", "2026-02-10", 9, 12, "confirme")])
    grille, rapport = preparer_historique(_table("15min"), "15min", anomalies=ref)

    assert rapport.statuts_actifs == ("confirme", "provisoire")
    assert rapport.total_masque == 4


def test_changement_heure_confirme_NON_masque_en_heure():
    """Exigence 3b - comportement VOLONTAIRE, voir docstring de module.

    Masquer ici poserait a l'inference des pd.NA que final_heure n'a jamais vus
    a l'entrainement : les lags et rolling en seraient decales.
    """
    ref = _referentiel([_entree("changement_heure", "2026-02-10", 3, 3, "confirme")])
    grille, rapport = preparer_historique(_table("heure"), "heure", anomalies=ref)

    assert rapport.statuts_actifs == ()
    assert rapport.total_masque == 0
    assert not grille[COLONNE_TRACE].any()
    assert grille["nb_transactions"].isna().sum() == 0


# --- 4. Incident provisoire ---------------------------------------------------


def test_incident_provisoire_masque_en_15min():
    """Exigence 4a."""
    ref = _referentiel(
        [_entree("incident_plateforme", "2026-02-10", 40, 44, "provisoire")]
    )
    _, rapport = preparer_historique(_table("15min"), "15min", anomalies=ref)

    assert rapport.total_masque == 5


def test_incident_provisoire_NON_masque_en_heure():
    """Exigence 4b."""
    ref = _referentiel(
        [_entree("incident_plateforme", "2026-02-10", 10, 10, "provisoire")]
    )
    grille, rapport = preparer_historique(_table("heure"), "heure", anomalies=ref)

    assert rapport.total_masque == 0
    assert not grille[COLONNE_TRACE].any()


# --- 5. Hors referentiel ------------------------------------------------------


@pytest.mark.parametrize("maille", ["15min", "heure"])
def test_anomalie_absente_du_referentiel_jamais_masquee(maille):
    """Exigence 5 : aucune detection automatique. Vide -> rien de masque.

    Une valeur elevee ou inhabituelle reste du signal : le modele a appris
    dessus.
    """
    table = _table(maille)
    table.loc[table.index[100], "nbre_transaction"] = 10**6

    grille, rapport = preparer_historique(table, maille, anomalies=_referentiel([]))

    assert rapport.total_masque == 0
    assert not grille[COLONNE_TRACE].any()
    assert grille["nb_transactions"].isna().sum() == 0
    assert int(grille["nb_transactions"].max()) == 10**6


# --- 10. Aucune date en dur ---------------------------------------------------


def test_aucune_date_codee_en_dur_dans_le_code_de_politique():
    """Exigence 10 : la source des anomalies reste anomalies.csv.

    Une date AAAA-MM-JJ litterale dans ces modules signalerait une seconde
    source de verite. Les docstrings sont exclues : elles documentent, elles ne
    pilotent rien.
    """
    motif = re.compile(r"\d{4}-\d{2}-\d{2}")
    for relatif in ("src/data/anomalies.py", "src/inference/preparation.py"):
        source = (RACINE / relatif).read_text(encoding="utf-8")
        arbre = ast.parse(source)
        docstrings = set()
        for noeud in ast.walk(arbre):
            if isinstance(
                noeud, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
            ):
                texte = ast.get_docstring(noeud, clean=False)
                if texte:
                    docstrings.add(texte)
        for noeud in ast.walk(arbre):
            if isinstance(noeud, ast.Constant) and isinstance(noeud.value, str):
                if noeud.value in docstrings:
                    continue
                assert not motif.search(noeud.value), (
                    f"{relatif} ligne {noeud.lineno} : date en dur "
                    f"{noeud.value!r}. La source unique est anomalies.csv."
                )


# --- 11. La politique suit la maille, pas le produit --------------------------


def test_politique_selectionnee_par_maille_et_non_par_produit():
    """Exigence 11 : deux produits differents, meme maille -> meme politique."""
    ref = _referentiel(
        [_entree("incident_plateforme", "2026-02-10", 40, 44, "provisoire")]
    )
    table = _table("15min")
    autre = table.copy()
    autre["produit"] = "resiliation"

    _, r1 = preparer_historique(table, "15min", anomalies=ref)
    _, r2 = preparer_historique(autre, "15min", anomalies=ref)

    assert r1.statuts_actifs == r2.statuts_actifs == ("confirme", "provisoire")
    assert r1.total_masque == r2.total_masque == 5


def test_meme_produit_deux_mailles_deux_politiques():
    """Le corollaire : c'est bien la MAILLE qui commande, a produit constant."""
    entree_15 = _referentiel(
        [_entree("incident_plateforme", "2026-02-10", 40, 44, "provisoire")]
    )
    entree_h = _referentiel(
        [_entree("incident_plateforme", "2026-02-10", 10, 10, "provisoire")]
    )

    _, en_15min = preparer_historique(_table("15min"), "15min", anomalies=entree_15)
    _, en_heure = preparer_historique(_table("heure"), "heure", anomalies=entree_h)

    assert en_15min.total_masque > 0
    assert en_heure.total_masque == 0


# --- Coherence du referentiel livre -------------------------------------------


def test_decompte_du_referentiel_est_lu_et_non_ecrit():
    """Le decompte est determine PROGRAMMATIQUEMENT, jamais recopie.

    Ce test ne fige aucun nombre : il verifie que le referentiel livre est
    coherent (statuts connus, confirmes = changements d'heure) sans dependre
    d'un decompte grave dans une docstring.
    """
    reel = charger_anomalies()
    assert set(reel["statut"]) <= {"confirme", "provisoire"}
    confirmes = reel[reel["statut"] == "confirme"]
    assert set(confirmes["type"]) == {"changement_heure"}
    assert len(reel) == len(confirmes) + int((reel["statut"] == "provisoire").sum())
