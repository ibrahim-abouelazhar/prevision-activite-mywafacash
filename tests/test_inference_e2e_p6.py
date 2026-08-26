"""Validation END-TO-END du moteur d'inference (etape P6).

Les tests P1-P5 verrouillent chaque composant SEPAREMENT. P6 verifie ce
qu'aucun d'eux ne peut voir : que le CHEMIN COMPLET, assemble, se comporte
comme la somme de ses garanties.

    DemandePrevision -> routage -> historique -> masque -> features
                     -> alignement -> LightGBM -> ResultatPrevision

Trois proprietes seulement sont verrouillees ici, celles qui ne sont vraies
qu'a l'echelle de la chaine entiere :

1. ANTI-FUITE COMPORTEMENTAL. Non pas « le code contient un shift(1) », mais
   « perturber t ou t+1 ne peut pas atteindre la prevision, et perturber t-1
   l'atteint ». C'est la contre-epreuve exigee par P6 section 5 ;
2. INVARIANTS DE LOT. Sur les 46 produits du registre, valeur <=> statut `ok`,
   et toute absence de prevision est motivee ;
3. ETANCHEITE DU ROUTAGE. Un produit de Classe 2 ou 3 ne provoque AUCUN
   chargement d'artefact LightGBM.

Aucun instant utilise ici n'atteint le test final scelle (2026-05-18).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.inference.predictor import Predicteur, produits_du_registre
from src.inference.types import DemandePrevision
from src.models.routage import charger_registre

#: Instant de reference, anterieur au test scelle du 2026-05-18.
INSTANT_15MIN = pd.Timestamp("2026-05-04 10:15")
INSTANT_HEURE = pd.Timestamp("2026-05-04 10:00")
PRODUIT_15MIN = "versement propre"
PRODUIT_HEURE = "distribution cash express"


def _tables(fin: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tables agregees REELLES du contrat P5-A, tronquees avant `fin`.

    Aucune donnee n'est fabriquee : elles derivent du panel d'entrainement,
    seule source reelle disponible hors base.
    """
    panel = pd.read_parquet("data/processed/panel_15min.parquet")
    panel = panel[["produit", "date", "slot", "nb_transactions"]].copy()
    panel["slot_start"] = panel["date"] + pd.to_timedelta(
        (panel["slot"] - 1) * 15, unit="m"
    )
    t15 = panel.rename(columns={"nb_transactions": "nbre_transaction"})[
        ["produit", "slot_start", "nbre_transaction"]
    ]
    t15 = t15[t15["slot_start"] < fin].reset_index(drop=True)

    horaire = t15.copy()
    horaire["slot_start"] = horaire["slot_start"].dt.floor("h")
    horaire = horaire.groupby(
        ["produit", "slot_start"], as_index=False, observed=True
    )[
        "nbre_transaction"
    ].sum()
    return t15, horaire


@pytest.fixture(scope="module")
def tables_15min() -> pd.DataFrame:
    return _tables(INSTANT_15MIN)[0]


# ---------------------------------------------------------------------------
# 1. Chemin nominal complet
# ---------------------------------------------------------------------------


def test_chemin_complet_15min_rend_une_prevision_finie(tables_15min):
    """De la demande a la valeur, sans court-circuit : le cas nominal 15 min."""
    resultat = Predicteur(tables_agregees={"15min": tables_15min}).predire(
        DemandePrevision(produit=PRODUIT_15MIN, instant=INSTANT_15MIN)
    )
    assert resultat.statut == "ok"
    assert resultat.strategie_code == "lgbm_15min"
    assert resultat.maille == "15min"
    assert np.isfinite(resultat.prediction)
    assert resultat.prediction >= 0.0


def test_chemin_complet_heure_rend_une_prevision_finie():
    """Meme chemin a la maille horaire, avec l'autre artefact."""
    _, horaire = _tables(INSTANT_HEURE)
    resultat = Predicteur(tables_agregees={"heure": horaire}).predire(
        DemandePrevision(produit=PRODUIT_HEURE, instant=INSTANT_HEURE)
    )
    assert resultat.statut == "ok"
    assert resultat.strategie_code == "lgbm_heure"
    assert resultat.maille == "heure"
    assert np.isfinite(resultat.prediction)
    assert resultat.prediction >= 0.0


# ---------------------------------------------------------------------------
# 2. Contre-epreuve anti-fuite (P6 section 5)
# ---------------------------------------------------------------------------


def _predire(table: pd.DataFrame):
    return Predicteur(tables_agregees={"15min": table}).predire(
        DemandePrevision(produit=PRODUIT_15MIN, instant=INSTANT_15MIN)
    )


@pytest.mark.parametrize(
    "decalage", [0, 1], ids=["observation_a_t", "observation_a_t_plus_1"]
)
def test_une_grille_atteignant_t_est_refusee(decalage):
    """Fournir `t` ou `t+1` fait REFUSER : la fuite n'est pas absorbee en valeur.

    C'est la garantie qui compte : le systeme ne peut pas servir une prevision
    en ayant lu la cible, meme si l'appelant la lui presente.
    """
    borne = INSTANT_15MIN + decalage * pd.Timedelta(minutes=15)
    table = _tables(borne + pd.Timedelta(minutes=15))[0]
    table = table[table["slot_start"] <= borne]

    resultat = _predire(table)

    assert resultat.statut == "donnees_invalides"
    assert resultat.prediction is None
    assert "fuite" in resultat.message.lower()


def test_perturber_t_moins_1_change_la_prevision(tables_15min):
    """Reciproque indispensable : le passe immediat DOIT etre lu.

    Sans ce test, un predicteur qui ignorerait tout l'historique passerait les
    deux tests precedents. Il prouve que l'anti-fuite ne masque pas une
    inertie : la chaine lit reellement `t-1`.
    """
    reference = _predire(tables_15min)
    assert reference.statut == "ok"

    perturbee = tables_15min.copy()
    cible = (perturbee["produit"] == PRODUIT_15MIN) & (
        perturbee["slot_start"] == INSTANT_15MIN - pd.Timedelta(minutes=15)
    )
    assert cible.sum() == 1, "le creneau t-1 doit exister dans l'historique reel"
    perturbee.loc[cible, "nbre_transaction"] = 9999

    resultat = _predire(perturbee)

    assert resultat.statut == "ok"
    assert resultat.prediction != reference.prediction


# ---------------------------------------------------------------------------
# 3. Etancheite du routage
# ---------------------------------------------------------------------------


def test_classe_2_et_3_ne_chargent_aucun_artefact():
    """Un produit servi par une regle ou non servi ne lit AUCUN fichier modele.

    Propriete de bout en bout : elle ne se voit qu'en observant le cache du
    predicteur apres un appel reel.
    """
    registre = charger_registre()
    predicteur = Predicteur(entrees=registre)

    for nom, entree in registre.items():
        if entree.strategie_code in {"mm7", "mm56", "regle_paie", "aucune"}:
            assert predicteur.modele_du_produit(nom) is None

    assert predicteur.modeles_charges() == {}


def test_artefact_charge_une_seule_fois(tables_15min):
    """Le cache d'artefacts tient : deux previsions, une seule lecture."""
    predicteur = Predicteur(tables_agregees={"15min": tables_15min})
    demande = DemandePrevision(produit=PRODUIT_15MIN, instant=INSTANT_15MIN)

    predicteur.predire(demande)
    premier = predicteur.modele_pour("lgbm_15min")
    predicteur.predire(demande)

    assert predicteur.modele_pour("lgbm_15min") is premier
    assert sorted(predicteur.modeles_charges()) == ["lgbm_15min"]


# ---------------------------------------------------------------------------
# 4. Invariants du lot complet
# ---------------------------------------------------------------------------


def test_lot_des_46_produits_respecte_les_invariants_du_contrat():
    """Sur le perimetre ENTIER : valeur <=> `ok`, et tout refus est motive.

    C'est le test que P6 exige et qu'aucun test unitaire ne remplace : il fait
    passer les 46 produits du registre par le meme appel que la production.
    """
    t15, horaire = _tables(INSTANT_15MIN)
    journalier = t15.copy()
    journalier["date"] = journalier["slot_start"].dt.normalize()
    journalier = journalier.groupby(
        ["produit", "date"], as_index=False, observed=True
    )[
        "nbre_transaction"
    ].sum()
    journalier = journalier.rename(columns={"nbre_transaction": "nb_transactions"})

    registre = charger_registre()
    predicteur = Predicteur(
        entrees=registre,
        tables_agregees={"15min": t15, "heure": horaire},
        historique=journalier,
    )
    instants = {
        "15min": INSTANT_15MIN,
        "heure": INSTANT_HEURE,
        "jour": INSTANT_15MIN.normalize() - pd.Timedelta(days=1),
    }
    demandes = [
        DemandePrevision(
            produit=nom, instant=instants.get(registre[nom].maille, INSTANT_15MIN)
        )
        for nom in produits_du_registre(registre)
    ]

    resultats = predicteur.predire_lot(demandes)

    assert len(resultats) == len(demandes)
    for resultat in resultats:
        # L'invariant central du contrat, verifie sur donnees reelles.
        assert (resultat.prediction is not None) == (resultat.statut == "ok")
        if resultat.statut == "ok":
            assert np.isfinite(resultat.prediction) and resultat.prediction >= 0.0
        else:
            assert resultat.message and resultat.message.strip()

    # Les 25 produits de Classe 3 sortent tous en `hors_perimetre`, jamais a 0.
    hors = [r for r in resultats if r.statut == "hors_perimetre"]
    assert len(hors) == 25
    assert all(r.prediction is None for r in hors)
