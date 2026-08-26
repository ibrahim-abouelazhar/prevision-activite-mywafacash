"""Contrat d'interface du moteur d'inference (etape P1).

Ces tests ne chargent AUCUN modele, ne construisent AUCUNE feature et ne
produisent AUCUNE prevision. Ils verifient une seule chose, mais entierement :
que les structures d'echange rendent representables les sept cas prevus, et
qu'elles rendent IMPOSSIBLE la confusion entre une prevision nulle et une
absence de prevision.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.inference import exceptions as E
from src.inference import types as T
from src.inference.predictor import Predicteur

INSTANT = pd.Timestamp("2026-08-18 10:15:00")
PRODUIT_ACTIF = "CMI TO WALLET"
PRODUIT_ETEINT = "Paiement Commerçant emission"


def _hors_perimetre(produit: str = PRODUIT_ETEINT) -> T.ResultatPrevision:
    return T.ResultatPrevision(
        produit=produit,
        instant=INSTANT,
        prediction=None,
        strategie_code="aucune",
        maille=None,
        statut="hors_perimetre",
        message="produit de Classe 3, non servi",
    )


# --------------------------------------------------------------------------
# 1. DemandePrevision
# --------------------------------------------------------------------------


def test_demande_valide():
    demande = T.DemandePrevision(produit=PRODUIT_ACTIF, instant=INSTANT)
    assert demande.produit == PRODUIT_ACTIF
    assert demande.instant == INSTANT
    assert demande.horizon == 1
    assert demande.contexte is None


def test_la_demande_ne_porte_ni_strategie_ni_maille():
    """La source de verite du routage reste le registre, pas la demande."""
    champs = set(T.DemandePrevision.__dataclass_fields__)
    assert "strategie_code" not in champs
    assert "maille" not in champs


def test_la_demande_est_immuable():
    demande = T.DemandePrevision(produit=PRODUIT_ACTIF, instant=INSTANT)
    with pytest.raises(Exception):
        demande.produit = "autre"  # type: ignore[misc]


@pytest.mark.parametrize(
    ("kwargs", "erreur"),
    [
        ({"produit": ""}, ValueError),
        ({"produit": "   "}, ValueError),
        ({"instant": "2026-08-18 10:15"}, TypeError),
        ({"instant": pd.NaT}, TypeError),  # NaTType n'est pas un Timestamp
        ({"horizon": 0}, ValueError),
        ({"horizon": -3}, ValueError),
        ({"horizon": 1.5}, TypeError),
    ],
)
def test_demande_invalide_rejetee(kwargs, erreur):
    base = {"produit": PRODUIT_ACTIF, "instant": INSTANT}
    with pytest.raises(erreur):
        T.DemandePrevision(**{**base, **kwargs})


# --------------------------------------------------------------------------
# 2. Resultat avec prediction (CAS 1)
# --------------------------------------------------------------------------


def test_resultat_avec_prediction():
    resultat = T.ResultatPrevision(
        produit=PRODUIT_ACTIF,
        instant=INSTANT,
        prediction=42.0,
        strategie_code="lgbm_15min",
        maille="15min",
        statut="ok",
    )
    assert resultat.est_servi
    assert resultat.prediction == 42.0
    assert resultat.message is None


def test_une_prediction_nulle_est_une_prevision_valide():
    """0.0 est une activite prevue nulle : le contrat doit l'accepter."""
    resultat = T.ResultatPrevision(
        produit=PRODUIT_ACTIF,
        instant=INSTANT,
        prediction=0.0,
        strategie_code="mm7",
        maille="15min",
        statut="ok",
    )
    assert resultat.est_servi
    assert resultat.prediction == 0.0


def test_statut_ok_sans_valeur_refuse():
    with pytest.raises(ValueError, match="sans valeur"):
        T.ResultatPrevision(
            produit=PRODUIT_ACTIF,
            instant=INSTANT,
            prediction=None,
            strategie_code="lgbm_15min",
            maille="15min",
            statut="ok",
        )


def test_prediction_nan_refusee():
    with pytest.raises(ValueError):
        T.ResultatPrevision(
            produit=PRODUIT_ACTIF,
            instant=INSTANT,
            prediction=float("nan"),
            strategie_code="lgbm_15min",
            maille="15min",
            statut="ok",
        )


# --------------------------------------------------------------------------
# 3-4. Hors perimetre, et impossibilite de le confondre avec zero (CAS 2)
# --------------------------------------------------------------------------


def test_resultat_hors_perimetre():
    resultat = _hors_perimetre()
    assert resultat.prediction is None
    assert resultat.statut == "hors_perimetre"
    assert not resultat.est_servi
    assert resultat.maille is None
    assert resultat.message


def test_hors_perimetre_avec_prediction_zero_est_interdit():
    """Le coeur du contrat : une absence de prevision ne peut pas valoir 0.0."""
    with pytest.raises(ValueError, match="0.0 comprise"):
        T.ResultatPrevision(
            produit=PRODUIT_ETEINT,
            instant=INSTANT,
            prediction=0.0,
            strategie_code="aucune",
            maille=None,
            statut="hors_perimetre",
            message="produit de Classe 3",
        )


@pytest.mark.parametrize(
    "statut",
    sorted(T.STATUTS_RESULTAT - {"ok"}),
)
def test_aucun_statut_non_ok_ne_porte_de_valeur(statut):
    with pytest.raises(ValueError):
        T.ResultatPrevision(
            produit=PRODUIT_ETEINT,
            instant=INSTANT,
            prediction=0.0,
            strategie_code=None,
            maille=None,
            statut=statut,
            message="peu importe",
        )


def test_une_absence_de_prevision_doit_etre_expliquee():
    with pytest.raises(ValueError, match="sans message"):
        T.ResultatPrevision(
            produit=PRODUIT_ETEINT,
            instant=INSTANT,
            prediction=None,
            strategie_code="aucune",
            maille=None,
            statut="hors_perimetre",
            message=None,
        )


def test_un_resultat_servi_et_un_hors_perimetre_ne_sont_pas_egaux():
    servi = T.ResultatPrevision(
        produit=PRODUIT_ETEINT,
        instant=INSTANT,
        prediction=0.0,
        strategie_code="mm7",
        maille="15min",
        statut="ok",
    )
    assert servi != _hors_perimetre()
    assert servi.en_ligne()["prediction"] == 0.0
    assert _hors_perimetre().en_ligne()["prediction"] is None


# --------------------------------------------------------------------------
# 5-7. Les autres cas sont representables (CAS 3 a 7)
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("statut", "message"),
    [
        ("produit_inconnu", "produit absent du registre de routage"),
        ("historique_insuffisant", "12 jours d'historique, 28 requis"),
        ("donnees_invalides", "instant hors de la grille de 15 min"),
        ("features_invalides", "colonne lag_1 manquante"),
        ("erreur_prediction", "echec de l'appel au modele"),
    ],
)
def test_cas_representables(statut, message):
    resultat = T.ResultatPrevision(
        produit="Produit fantome",
        instant=INSTANT,
        prediction=None,
        strategie_code=None,
        maille=None,
        statut=statut,
        message=message,
    )
    assert resultat.statut == statut
    assert resultat.prediction is None
    assert not resultat.est_servi
    assert resultat.message == message


# --------------------------------------------------------------------------
# 8. Coherence de l'ensemble ferme des statuts et du routage
# --------------------------------------------------------------------------


def test_ensemble_ferme_des_statuts():
    assert T.STATUTS_RESULTAT == {
        "ok",
        "hors_perimetre",
        "produit_inconnu",
        "historique_insuffisant",
        "donnees_invalides",
        "features_invalides",
        "erreur_prediction",
    }
    assert T.STATUT_SERVI in T.STATUTS_RESULTAT


def test_statut_hors_ensemble_refuse():
    with pytest.raises(ValueError, match="hors de l'ensemble ferme"):
        T.ResultatPrevision(
            produit=PRODUIT_ACTIF,
            instant=INSTANT,
            prediction=None,
            strategie_code=None,
            maille=None,
            statut="ok_mais_pas_vraiment",
            message="x",
        )


def test_la_strategie_du_resultat_reste_celle_du_registre():
    """Aucun code de strategie invente : l'ensemble vient de `src.models.routage`."""
    from src.models.routage import STRATEGIES_AUTORISEES

    for code in STRATEGIES_AUTORISEES:
        T.ResultatPrevision(
            produit=PRODUIT_ACTIF,
            instant=INSTANT,
            prediction=None,
            strategie_code=code,
            maille=None,
            statut="donnees_invalides",
            message="verification du domaine",
        )

    with pytest.raises(ValueError, match="hors de l'ensemble"):
        T.ResultatPrevision(
            produit=PRODUIT_ACTIF,
            instant=INSTANT,
            prediction=None,
            strategie_code="zero_marque",
            maille=None,
            statut="donnees_invalides",
            message="ancienne strategie interdite",
        )


def test_mailles_autorisees():
    """Corrige en P2 : le registre declare trois mailles, pas deux.

    P1 avait ferme l'ensemble sur {15min, heure} et testait le rejet de
    "jour". Or le registre attribue precisement `maille: "jour"` aux trois
    produits de Classe 2 (`regle_paie`, `mm7`, `mm56`) : le contrat rendait
    donc ces trois produits litteralement non representables. Le registre
    etant la source de verite, c'est le contrat qui s'aligne.
    """
    assert T.MAILLES_AUTORISEES == {"15min", "heure", "jour"}

    # Une maille journaliere est desormais representable...
    resultat = T.ResultatPrevision(
        produit="Virement reçu",
        instant=INSTANT,
        prediction=1.0,
        strategie_code="regle_paie",
        maille="jour",
        statut="ok",
    )
    assert resultat.maille == "jour"

    # ... mais l'ensemble reste ferme.
    with pytest.raises(ValueError, match="maille"):
        T.ResultatPrevision(
            produit=PRODUIT_ACTIF,
            instant=INSTANT,
            prediction=1.0,
            strategie_code="lgbm_15min",
            maille="semaine",
            statut="ok",
        )


# --------------------------------------------------------------------------
# Hierarchie d'exceptions et interface du predicteur
# --------------------------------------------------------------------------


def test_hierarchie_des_exceptions():
    for classe in (
        E.HistoriqueInsuffisant,
        E.DonneesInvalides,
        E.FeaturesInvalides,
        E.ErreurPrediction,
    ):
        assert issubclass(classe, E.PredictionError)


def test_produit_inconnu_est_celle_du_registre():
    """Le moteur ne redefinit pas l'erreur du registre, il la reexporte."""
    from src.models.routage import ProduitInconnu as DuRegistre

    assert E.ProduitInconnu is DuRegistre
    # Elle reste un KeyError, et n'est deliberement pas une PredictionError :
    # un rejet de referentiel ne doit pas etre avale par le batch.
    assert issubclass(E.ProduitInconnu, KeyError)
    assert not issubclass(E.ProduitInconnu, E.PredictionError)


def test_aucune_prevision_n_est_produite_sans_donnees():
    """Mis a jour en P5-G : le calcul existe, mais il exige ses donnees.

    Histoire de ce test, qui suit celle du predicteur sans jamais relacher sa
    garantie :

      * P1 attendait `NotImplementedError` sur les trois methodes ;
      * P2 a implemente le routage : seule la production d'une VALEUR devait
        rester non implementee ;
      * P5-G a implemente le scoring LightGBM. `NotImplementedError` disparait
        donc, et la garantie s'exprime autrement : un predicteur construit SANS
        source de donnees ne peut servir aucun produit ML, et il le DIT au lieu
        de fabriquer un nombre.

    La propriete de fond est inchangee depuis P1 : aucune prevision n'apparait
    sans les donnees qui la justifient.
    """
    predicteur = Predicteur()
    demande = T.DemandePrevision(produit=PRODUIT_ACTIF, instant=INSTANT)

    resultat = predicteur.predire(demande)
    assert resultat.statut != "ok"
    assert resultat.prediction is None
    assert resultat.message

    (en_lot,) = predicteur.predire_lot([demande])
    assert en_lot.prediction is None

    # Et le routage, lui, repond.
    assert predicteur.strategie_de(PRODUIT_ACTIF).strategie_code == "lgbm_15min"
