"""Validation du registre de routage `config/routage_produits.yaml`.

Deux familles de controles :

* structure du registre (etape 6 du cahier de routage) — 46 produits, noms
  conformes aux sources, strategies dans l'ensemble ferme, coherence
  strategie/modele, et interdiction de ``zero_marque`` sur les produits eteints ;
* comportement conceptuel du routage (etape 7) — produit actif, produit hors
  perimetre, produit inconnu.

Ces tests ne chargent aucun modele et ne produisent aucune prevision.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.models import routage as R

RACINE = Path(__file__).resolve().parents[1]

# Produits reclasses en Classe 3 depuis l'ancien Classe 1 / sous-groupe B.
ANCIEN_SOUS_GROUPE_B = (
    "Paiement Commerçant emission",
    "Paiement commerçant réception",
)


@pytest.fixture(scope="module")
def entrees() -> dict[str, R.EntreeRoutage]:
    return R.charger_registre()


# --------------------------------------------------------------------------
# 1-3. Completude : 46 produits, aucun doublon, aucun manquant
# --------------------------------------------------------------------------


def test_le_registre_contient_exactement_46_produits(entrees):
    assert len(entrees) == 46


def test_aucun_doublon_dans_le_fichier_yaml():
    """Le dict masquerait un doublon : on relit la liste brute."""
    import yaml

    brut = yaml.safe_load(R.CHEMIN_REGISTRE.read_text(encoding="utf-8"))
    noms = [p["produit"] for p in brut["produits"]]
    assert len(noms) == len(set(noms)) == 46


def test_aucun_produit_manquant_par_rapport_a_la_synthese_finale(entrees):
    synthese = pd.read_csv(RACINE / "data/processed/synthese_finale_46_produits.csv")
    assert set(entrees) == set(synthese["produit"])


# --------------------------------------------------------------------------
# 4. Noms conformes aux donnees et aux modeles
# --------------------------------------------------------------------------


def test_noms_conformes_a_la_source_de_donnees(entrees):
    decisions = pd.read_csv(RACINE / "data/processed/decision_produits.csv")
    assert set(entrees) == set(decisions["produit"])


@pytest.mark.parametrize(
    ("metadonnees", "strategie"),
    [
        ("models/final_15min_metadonnees.json", "lgbm_15min"),
        ("models/final_heure_metadonnees.json", "lgbm_heure"),
    ],
)
def test_le_perimetre_ml_correspond_exactement_aux_metadonnees(entrees, metadonnees, strategie):
    """Le registre ne doit ni ajouter ni retirer un produit au perimetre servi."""
    servis = json.loads((RACINE / metadonnees).read_text(encoding="utf-8"))["produits"]
    routes = {nom for nom, e in entrees.items() if e.strategie_code == strategie}
    assert routes == set(servis)


# --------------------------------------------------------------------------
# 5-8. Strategies, modeles, regles
# --------------------------------------------------------------------------


def test_toutes_les_strategies_sont_autorisees(entrees):
    assert {e.strategie_code for e in entrees.values()} <= R.STRATEGIES_AUTORISEES


def test_aucune_strategie_n_est_une_phrase_francaise(entrees):
    """Garde-fou contre une recopie des libelles de la synthese finale."""
    for entree in entrees.values():
        assert " " not in entree.strategie_code
        assert entree.strategie_code == entree.strategie_code.lower()


@pytest.mark.parametrize(
    ("strategie", "modele"),
    [("lgbm_15min", "models/final_15min.txt"), ("lgbm_heure", "models/final_heure.txt")],
)
def test_les_strategies_ml_pointent_sur_leur_modele(entrees, strategie, modele):
    concernes = [e for e in entrees.values() if e.strategie_code == strategie]
    assert concernes
    for entree in concernes:
        assert entree.modele == modele
    assert (RACINE / modele).exists()


def test_les_strategies_par_regle_n_ont_pas_de_modele_ml(entrees):
    concernes = [e for e in entrees.values() if e.strategie_code in R.STRATEGIES_PAR_REGLE]
    assert len(concernes) == 3  # Virement recu, Annulation CE, Retour CE
    for entree in concernes:
        assert entree.modele is None
        assert entree.classe == 2
        assert entree.maille == "jour"


def test_les_mailles_sont_coherentes_avec_les_strategies(entrees):
    attendu = {
        "lgbm_15min": "15min",
        "lgbm_heure": "heure",
        "regle_paie": "jour",
        "mm7": "jour",
        "mm56": "jour",
        "aucune": None,
    }
    for entree in entrees.values():
        assert entree.maille == attendu[entree.strategie_code]


# --------------------------------------------------------------------------
# 9-10. Produits Classe 3 / eteints
# --------------------------------------------------------------------------


def test_les_produits_classe_3_sont_hors_perimetre(entrees):
    concernes = [e for e in entrees.values() if e.classe == 3]
    assert len(concernes) == 25
    for entree in concernes:
        assert entree.statut == "hors_perimetre"
        assert entree.strategie_code == "aucune"
        assert entree.modele is None
        assert entree.maille is None


def test_zero_marque_n_apparait_nulle_part_dans_le_registre(entrees):
    """Regle centrale du reclassement : un produit eteint n'est pas servi a 0."""
    assert R.STRATEGIE_INTERDITE not in {e.strategie_code for e in entrees.values()}
    texte = R.CHEMIN_REGISTRE.read_text(encoding="utf-8")
    for ligne in texte.splitlines():
        if ligne.strip().startswith("strategie_code:"):
            assert R.STRATEGIE_INTERDITE not in ligne


@pytest.mark.parametrize("produit", ANCIEN_SOUS_GROUPE_B)
def test_ancien_sous_groupe_B_reclasse_en_classe_3(entrees, produit):
    entree = entrees[produit]
    assert entree.classe == 3
    assert entree.statut == "hors_perimetre"
    assert entree.strategie_code == "aucune"
    assert entree.strategie_code != R.STRATEGIE_INTERDITE
    assert entree.modele is None
    assert entree.maille is None
    assert entree.sous_groupe is None


@pytest.mark.parametrize("produit", ANCIEN_SOUS_GROUPE_B)
def test_ancien_sous_groupe_B_n_est_plus_en_classe_1(entrees, produit):
    assert entrees[produit].classe != 1


# --------------------------------------------------------------------------
# La validation elle-meme detecte bien les registres fautifs
# --------------------------------------------------------------------------


def _muter(entrees, produit, **champs):
    copie = dict(entrees)
    from dataclasses import replace

    copie[produit] = replace(copie[produit], **champs)
    return copie


def test_la_validation_rejette_zero_marque_sur_un_produit_eteint(entrees):
    fautif = _muter(entrees, ANCIEN_SOUS_GROUPE_B[0], strategie_code="zero_marque")
    with pytest.raises(R.RegistreInvalide):
        R.valider_registre(fautif)


def test_la_validation_rejette_un_modele_sur_une_strategie_par_regle(entrees):
    fautif = _muter(entrees, "Retour Cash Express", modele="models/final_15min.txt")
    with pytest.raises(R.RegistreInvalide):
        R.valider_registre(fautif)


def test_la_validation_rejette_un_produit_manquant(entrees):
    fautif = dict(entrees)
    fautif.pop("retrait")
    with pytest.raises(R.RegistreInvalide):
        R.valider_registre(fautif)


def test_la_validation_rejette_un_mauvais_modele_ml(entrees):
    fautif = _muter(entrees, "retrait", modele="models/final_heure.txt")
    with pytest.raises(R.RegistreInvalide):
        R.valider_registre(fautif)


# --------------------------------------------------------------------------
# Etape 7 — comportement conceptuel du routage
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("produit", "strategie", "maille", "modele"),
    [
        ("retrait", "lgbm_15min", "15min", "models/final_15min.txt"),
        ("resiliation", "lgbm_heure", "heure", "models/final_heure.txt"),
        ("Virement reçu", "regle_paie", "jour", None),
        ("Annulation cash express", "mm7", "jour", None),
        ("Retour Cash Express", "mm56", "jour", None),
    ],
)
def test_produit_actif_connu_route_vers_la_bonne_strategie(
    entrees, produit, strategie, maille, modele
):
    entree = R.router(produit, entrees)
    assert entree.est_servi
    assert entree.strategie_code == strategie
    assert entree.maille == maille
    assert entree.modele == modele


@pytest.mark.parametrize("produit", [*ANCIEN_SOUS_GROUPE_B, "Extourne", "MINTROUTE"])
def test_produit_hors_perimetre_ne_donne_aucune_prevision(entrees, produit):
    entree = R.router(produit, entrees)
    assert not entree.est_servi
    assert not entree.est_ml
    assert entree.statut == "hors_perimetre"
    assert entree.strategie_code == "aucune"
    assert entree.modele is None


@pytest.mark.parametrize(
    "produit", ["produit inexistant", "", "RETRAIT", "retrait ", "Paiement Commercant emission"]
)
def test_produit_inconnu_est_rejete(entrees, produit):
    """Y compris les variantes de casse et d'accent : le rejet doit etre strict."""
    with pytest.raises(R.ProduitInconnu):
        R.router(produit, entrees)


def test_le_nombre_de_produits_servis_est_celui_attendu(entrees):
    servis = [e for e in entrees.values() if e.est_servi]
    assert len(servis) == 21  # 13 (15 min) + 5 (heure) + 3 (regles Classe 2)
    assert len([e for e in servis if e.est_ml]) == 18
