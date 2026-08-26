"""Resolution du routage par le predicteur (etape P2).

Ces tests ne chargent AUCUN modele LightGBM, ne construisent AUCUNE feature et
ne produisent AUCUNE prevision. Ils verifient que le predicteur repond de
maniere deterministe a une seule question — « pour ce produit, quelle strategie
dois-je utiliser ? » — et qu'il y repond en lisant le registre, pas en
connaissant les produits.

La distinction avec `tests/test_routage_produits.py` : celui-la valide le
REGISTRE, celui-ci valide que le PREDICTEUR s'y conforme sans le contourner.
Les comptages sont donc recalcules depuis le YAML, jamais recopies.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.inference.predictor import (
    BRANCHES_PAR_STRATEGIE,
    Predicteur,
    produits_du_registre,
    produits_servis,
)
from src.inference.types import DemandePrevision, ResultatPrevision
from src.models import routage as R

INSTANT = pd.Timestamp("2026-08-18 10:15:00")

#: Repartition attendue, telle qu'annoncee par la note de routage. Elle est
#: ecrite ici comme une ATTENTE a confronter au registre, pas comme une source.
REPARTITION_ATTENDUE = {
    "lgbm_15min": 13,
    "lgbm_heure": 5,
    "regle_paie": 1,
    "mm7": 1,
    "mm56": 1,
    "aucune": 25,
}

ANCIEN_SOUS_GROUPE_B = ["Paiement Commerçant emission", "Paiement commerçant réception"]


@pytest.fixture(scope="module")
def entrees() -> dict[str, R.EntreeRoutage]:
    return R.charger_registre()


@pytest.fixture
def predicteur(entrees) -> Predicteur:
    return Predicteur(entrees)


# --------------------------------------------------------------------------
# 1. strategie_de : les trois cas du contrat
# --------------------------------------------------------------------------


def test_produit_actif_rend_son_entree_de_routage(predicteur):
    entree = predicteur.strategie_de("retrait")
    assert isinstance(entree, R.EntreeRoutage)
    assert entree.strategie_code == "lgbm_15min"
    assert entree.est_servi


@pytest.mark.parametrize("produit", ANCIEN_SOUS_GROUPE_B)
def test_produit_hors_perimetre_rend_la_strategie_aucune(predicteur, produit):
    """Les deux reclasses restent hors perimetre, sans strategie de repli."""
    entree = predicteur.strategie_de(produit)
    assert entree.strategie_code == "aucune"
    assert entree.statut == "hors_perimetre"
    assert entree.classe == 3
    assert not entree.est_servi


def test_produit_inconnu_leve(predicteur):
    with pytest.raises(R.ProduitInconnu):
        predicteur.strategie_de("Produit qui n'existe pas")


def test_le_predicteur_ne_redecide_jamais_d_un_routage(predicteur, entrees):
    """Pour les 46 produits, `strategie_de` rend exactement l'objet du registre."""
    for nom, attendue in entrees.items():
        assert predicteur.strategie_de(nom) is attendue


def test_le_registre_est_charge_au_plus_une_fois():
    """Un predicteur sans registre injecte le lit, puis le reutilise."""
    predicteur = Predicteur()
    assert predicteur._entrees is None  # rien n'est lu a la construction
    premier = predicteur.strategie_de("retrait")
    assert predicteur._entrees is not None
    assert predicteur.strategie_de("retrait") is premier


# --------------------------------------------------------------------------
# 2. Couverture des 46 produits
# --------------------------------------------------------------------------


def test_les_46_produits_du_registre_sont_tous_routables(predicteur, entrees):
    assert len(entrees) == R.N_PRODUITS_ATTENDU == 46
    for nom in entrees:
        assert predicteur.strategie_de(nom).produit == nom


def test_la_repartition_des_strategies_est_celle_attendue(predicteur, entrees):
    """13 / 5 / 1+1+1 / 25 — recompte depuis le registre via le predicteur."""
    comptes: dict[str, int] = {}
    for nom in entrees:
        code = predicteur.strategie_de(nom).strategie_code
        comptes[code] = comptes.get(code, 0) + 1
    assert comptes == REPARTITION_ATTENDUE
    assert sum(comptes.values()) == 46


def test_les_trois_regles_de_classe_2_forment_bien_trois_produits(predicteur, entrees):
    regles = [
        nom
        for nom in entrees
        if predicteur.strategie_de(nom).strategie_code in R.STRATEGIES_PAR_REGLE
    ]
    assert len(regles) == 3
    assert all(predicteur.strategie_de(n).classe == 2 for n in regles)
    assert all(not predicteur.strategie_de(n).est_ml for n in regles)


def test_aucun_produit_n_est_route_vers_zero_marque(predicteur, entrees):
    """Garde-fou de l'ancienne architecture, verifie du cote predicteur."""
    for nom in entrees:
        entree = predicteur.strategie_de(nom)
        assert entree.strategie_code != R.STRATEGIE_INTERDITE
        assert entree.strategie_code in R.STRATEGIES_AUTORISEES


def test_coherence_strategie_maille(predicteur, entrees):
    mailles = {
        "lgbm_15min": "15min",
        "lgbm_heure": "heure",
        "regle_paie": "jour",
        "mm7": "jour",
        "mm56": "jour",
        "aucune": None,
    }
    for nom in entrees:
        entree = predicteur.strategie_de(nom)
        assert entree.maille == mailles[entree.strategie_code], nom


# --------------------------------------------------------------------------
# 3. produits_servis / produits_du_registre
# --------------------------------------------------------------------------


def test_produits_servis_est_le_perimetre_actif(entrees):
    servis = produits_servis(entrees)
    assert len(servis) == 21  # 13 + 5 + 3
    assert len(set(servis)) == len(servis)
    assert all(entrees[nom].est_servi for nom in servis)


def test_produits_du_registre_couvre_les_46_sans_doublon(entrees):
    tous = produits_du_registre(entrees)
    assert len(tous) == 46
    assert len(set(tous)) == 46
    assert set(tous) == set(entrees)


def test_les_listes_ne_sont_pas_ecrites_en_dur_dans_le_predictor():
    """Retirer un produit du registre doit le retirer des listes servies.

    C'est le test qui distingue une derivation d'une recopie : il n'y a pas
    d'autre facon de le faire passer que de lire le registre.
    """
    entrees = dict(R.charger_registre())
    entrees.pop("retrait")
    assert "retrait" not in produits_servis(entrees)
    assert "retrait" not in produits_du_registre(entrees)
    assert len(produits_du_registre(entrees)) == 45


def test_produits_servis_exclut_les_deux_reclasses(entrees):
    servis = set(produits_servis(entrees))
    for produit in ANCIEN_SOUS_GROUPE_B:
        assert produit in entrees  # connu
        assert produit not in servis  # mais pas servi


# --------------------------------------------------------------------------
# 4. Dispatch minimal — identifier, pas executer
# --------------------------------------------------------------------------


def test_chaque_strategie_autorisee_a_une_branche():
    """Ajouter une strategie au registre sans branche doit casser ici."""
    assert set(BRANCHES_PAR_STRATEGIE) == set(R.STRATEGIES_AUTORISEES)


@pytest.mark.parametrize(
    ("produit", "branche"),
    [
        ("retrait", "modele_15min"),
        ("resiliation", "modele_heure"),
        ("Virement reçu", "regle_paie"),
        ("Annulation cash express", "regle_mm7"),
        ("Retour Cash Express", "regle_mm56"),
        ("Paiement Commerçant emission", "hors_perimetre"),
    ],
)
def test_la_branche_identifiee_est_celle_de_la_strategie(predicteur, produit, branche):
    assert predicteur.branche_de(produit) == branche


def test_les_branches_ml_sont_exactement_les_produits_ml(predicteur, entrees):
    ml = {nom for nom in entrees if predicteur.strategie_de(nom).est_ml}
    par_branche = {
        nom
        for nom in entrees
        if predicteur.branche_de(nom) in {"modele_15min", "modele_heure"}
    }
    assert ml == par_branche
    assert len(ml) == 18


def test_branche_de_leve_sur_un_produit_inconnu(predicteur):
    with pytest.raises(R.ProduitInconnu):
        predicteur.branche_de("Produit qui n'existe pas")


# --------------------------------------------------------------------------
# 5. predire() : hors perimetre conclu, actif differe
# --------------------------------------------------------------------------


@pytest.mark.parametrize("produit", ANCIEN_SOUS_GROUPE_B)
def test_predire_hors_perimetre_rend_none_et_jamais_zero(predicteur, produit):
    resultat = predicteur.predire(DemandePrevision(produit=produit, instant=INSTANT))
    assert isinstance(resultat, ResultatPrevision)
    assert resultat.prediction is None
    assert resultat.strategie_code == "aucune"
    assert resultat.maille is None
    assert resultat.statut == "hors_perimetre"
    assert resultat.message
    assert not resultat.est_servi


def test_les_25_hors_perimetre_sont_tous_conclus_sans_valeur(predicteur, entrees):
    hors = [nom for nom in entrees if not entrees[nom].est_servi]
    assert len(hors) == 25
    for nom in hors:
        resultat = predicteur.predire(DemandePrevision(produit=nom, instant=INSTANT))
        assert resultat.statut == "hors_perimetre"
        assert resultat.prediction is None


def test_predire_conserve_l_identite_de_la_demande(predicteur):
    # `horizon=3` servait ici a rendre la demande distinctive ; V1 est
    # verrouillee a `horizon=1` (P5-F), l'identite testee reste produit+instant.
    demande = DemandePrevision(produit="Extourne", instant=INSTANT, horizon=1)
    resultat = predicteur.predire(demande)
    assert resultat.produit == demande.produit
    assert resultat.instant == demande.instant


@pytest.mark.parametrize("produit", ["retrait", "resiliation"])
def test_predire_sur_une_strategie_ml_sans_historique_refuse(predicteur, produit):
    """Une strategie ML sans historique injecte REFUSE, elle n'invente rien.

    .. note::

       Ce test couvrait aussi les trois produits de Classe 2 (`Virement recu`,
       `Annulation cash express`, `Retour Cash Express`) tant que leurs regles
       n'etaient pas ecrites. **P4 les a implementees** ; leur comportement est
       teste dans `tests/test_inference_regles.py`.

       **P5-G a implemente la branche ML** : elle ne leve plus
       `NotImplementedError`. La garantie de fond est INCHANGEE, et c'est elle
       que ce test verifie desormais — un produit ML que le predicteur ne peut
       pas servir (ici : aucune table agregee injectee, ce predicteur etant
       construit sans source de donnees) ressort sans prevision, avec un motif.
       Le scoring lui-meme est teste dans `tests/test_inference_scoring.py`.
    """
    resultat = predicteur.predire(DemandePrevision(produit=produit, instant=INSTANT))

    assert resultat.statut == "donnees_invalides"
    assert resultat.prediction is None, "aucune valeur de remplacement n'est fabriquee"
    assert resultat.message and "tables_agregees" in resultat.message


def test_predire_leve_sur_un_produit_inconnu(predicteur):
    """Convention P1 conservee : appel unitaire -> exception, pas statut."""
    with pytest.raises(R.ProduitInconnu):
        predicteur.predire(DemandePrevision(produit="Inexistant", instant=INSTANT))


# --------------------------------------------------------------------------
# 6. predire_lot() : lot mixte, complet et ordonne
# --------------------------------------------------------------------------


def test_lot_mixte_conserve_l_ordre_et_la_completude(predicteur):
    """Un lot melangeant hors-perimetre et produit inconnu.

    Les strategies actives ne sont pas encore calculables : le lot est donc
    construit avec les seuls cas que P2 sait conclure, plus l'inconnu. Le
    comportement des actifs en lot est teste juste apres.
    """
    produits = [
        "Paiement Commerçant emission",
        "Inexistant",
        "Extourne",
        "Paiement commerçant réception",
    ]
    demandes = [DemandePrevision(produit=p, instant=INSTANT) for p in produits]
    resultats = predicteur.predire_lot(demandes)

    assert len(resultats) == len(demandes)
    assert [r.produit for r in resultats] == produits  # ordre d'entree
    assert resultats[1].statut == "produit_inconnu"
    assert all(r.statut == "hors_perimetre" for i, r in enumerate(resultats) if i != 1)


def test_le_lot_ne_filtre_jamais_un_produit(predicteur):
    demandes = [
        DemandePrevision(produit=p, instant=INSTANT)
        for p in ["Extourne", "Inexistant", "MINTROUTE"]
    ]
    resultats = predicteur.predire_lot(demandes)
    assert len(resultats) == 3
    assert [r.produit for r in resultats] == ["Extourne", "Inexistant", "MINTROUTE"]


def test_produit_inconnu_en_lot_devient_un_statut(predicteur):
    """Convention P1 : le lot ne s'interrompt pas sur un produit inconnu."""
    (resultat,) = predicteur.predire_lot(
        [DemandePrevision(produit="Inexistant", instant=INSTANT)]
    )
    assert resultat.statut == "produit_inconnu"
    assert resultat.prediction is None
    assert resultat.strategie_code is None
    assert resultat.maille is None
    assert "Inexistant" in resultat.message


def test_un_lot_contenant_un_actif_n_invente_aucune_valeur(predicteur):
    """Le lot ne doit pas inventer de valeur de remplacement pour un actif.

    Depuis P5-G le lot ne s'interrompt plus sur un produit ML : il le TRAVERSE
    en refus motive, ce qui est le comportement attendu d'un batch. La garantie
    testee reste la meme — aucun des deux resultats ne porte de valeur.
    """
    demandes = [
        DemandePrevision(produit="Extourne", instant=INSTANT),   # hors perimetre
        DemandePrevision(produit="retrait", instant=INSTANT),    # ML, sans historique
    ]
    resultats = predicteur.predire_lot(demandes)

    assert len(resultats) == len(demandes)
    assert [r.statut for r in resultats] == ["hors_perimetre", "donnees_invalides"]
    assert all(r.prediction is None for r in resultats)
    assert all(r.message for r in resultats)


def test_lot_vide(predicteur):
    assert predicteur.predire_lot([]) == []
