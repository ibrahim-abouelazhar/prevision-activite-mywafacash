"""Fermeture du chemin `features=` — correction du defaut P7-1.

L'audit P7 a identifie un seul cas ou le systeme produisait un NOMBRE FAUX ET
CREDIBLE : `predire_lot(features=...)`. La table de features n'etait pas
decoupee par produit ; l'objet entier partait a chaque demande. Une table d'une
seule ligne servait donc le MEME vecteur a tous les produits ML du lot, en
statut ``ok``, sans message ni warning — `retrait` recevait la prevision de
`versement propre`, soit une erreur de -88 %.

Ce chemin court-circuitait en outre la preparation de l'historique, le masque
d'anomalies, le controle de fraicheur, la profondeur observable et l'anti-fuite
— tous les garde-fous acquis en P5 et P6.

DECISION (option (a) de l'audit) : le chemin est FERME. Le parametre survit
dans la signature pour qu'un appelant existant echoue explicitement plutot que
sur un `TypeError` illisible, mais toute valeur non ``None`` leve
``NotImplementedError``.

Ces tests verrouillent les deux moities du critere :

* le chemin NOMINAL (`features=None`) est strictement inchange — la reference
  scellee `versement propre` @ 2026-05-01 10:15 -> 10.705375321004464 est
  verifiee a l'egalite STRICTE ;
* le chemin FERME ne produit aucune prevision, ne peut pas devenir ``ok``, et
  ne contourne plus aucun garde-fou.

Aucun instant utilise ici n'atteint le split train/test (2026-05-18) : le test
final scelle reste ferme.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.inference.exceptions import PredictionError
from src.inference.predictor import Predicteur
from src.inference.types import DemandePrevision

#: Reference nominale scellee, telle que citee par l'audit P7 et par la
#: demande de correction. Comparee a l'EGALITE STRICTE : la correction ne
#: touche ni feature, ni modele, ni seuil, elle ne doit donc pas deplacer le
#: dernier bit.
PRODUIT_REFERENCE = "versement propre"
INSTANT = pd.Timestamp("2026-05-01 10:15")
PREDICTION_REFERENCE = 10.705375321004464

#: Second produit ML a 15 minutes, celui-la meme que l'audit a vu recevoir la
#: prevision du premier. Sa presence dans le lot est ce qui rend le test E
#: capable de detecter l'attribution croisee.
PRODUIT_SECOND = "retrait"


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    df = pd.read_parquet(
        "data/processed/panel_15min.parquet",
        columns=["produit", "date", "slot", "nb_transactions"],
    )
    df["slot_start"] = df["date"] + pd.to_timedelta((df["slot"] - 1) * 15, unit="m")
    return df


def _table(panel: pd.DataFrame, produits: list[str]) -> pd.DataFrame:
    """Table agregee du contrat P5-A, bornee STRICTEMENT avant `INSTANT`."""
    sous = panel[panel["produit"].astype(str).isin(produits)]
    sous = sous[sous["slot_start"] < INSTANT]
    table = (
        sous[["produit", "slot_start", "nb_transactions"]]
        .rename(columns={"nb_transactions": "nbre_transaction"})
        .copy()
    )
    table["produit"] = table["produit"].astype(str)
    table["nbre_transaction"] = table["nbre_transaction"].astype("Int32")
    return table


@pytest.fixture(scope="module")
def predicteur(panel) -> Predicteur:
    return Predicteur(
        tables_agregees={"15min": _table(panel, [PRODUIT_REFERENCE, PRODUIT_SECOND])}
    )


@pytest.fixture(scope="module")
def vecteur_quelconque() -> pd.DataFrame:
    """Un vecteur PLAUSIBLE, pas un vecteur malforme.

    Le refus ne doit pas dependre de la qualite du vecteur : c'est le CHEMIN
    qui est ferme. Un DataFrame d'une ligne suffit — c'est exactement la forme
    qui, avant correction, passait les controles et produisait un ``ok``.
    """
    return pd.DataFrame([{"lag_1": 1.0, "produit": PRODUIT_REFERENCE}])


# --- A / B / G. Le chemin nominal est strictement inchange -------------------


def test_A_predire_features_none_rend_la_reference_scellee(predicteur):
    """A + G. `predire(features=None)` : egalite STRICTE avec la reference."""
    resultat = predicteur.predire(
        DemandePrevision(produit=PRODUIT_REFERENCE, instant=INSTANT)
    )

    assert resultat.statut == "ok"
    assert resultat.prediction == PREDICTION_REFERENCE


def test_B_predire_lot_features_none_rend_la_reference_scellee(predicteur):
    """B + G. Meme egalite stricte par le lot, sur un lot MULTI-produits.

    Le lot contient les deux produits ML : c'est la configuration exacte dans
    laquelle l'audit observait l'attribution croisee. Les deux previsions
    doivent etre distinctes et chacune la sienne.
    """
    demandes = [
        DemandePrevision(produit=PRODUIT_REFERENCE, instant=INSTANT),
        DemandePrevision(produit=PRODUIT_SECOND, instant=INSTANT),
    ]

    reference, second = predicteur.predire_lot(demandes)

    assert reference.produit == PRODUIT_REFERENCE
    assert reference.statut == "ok"
    assert reference.prediction == PREDICTION_REFERENCE

    assert second.produit == PRODUIT_SECOND
    assert second.statut == "ok"
    # La propriete qui manquait : le second produit ne recoit PAS la valeur du
    # premier. C'est la signature exacte du defaut P7-1.
    assert second.prediction != PREDICTION_REFERENCE


# --- C / D. Le chemin ferme refuse -------------------------------------------


def test_C_predire_avec_features_est_refuse(predicteur, vecteur_quelconque):
    """C. `predire(features=...)` leve, et ne rend aucun resultat."""
    with pytest.raises(NotImplementedError, match="P7-1"):
        predicteur.predire(
            DemandePrevision(produit=PRODUIT_REFERENCE, instant=INSTANT),
            features=vecteur_quelconque,
        )


def test_D_predire_lot_avec_features_est_refuse(predicteur, vecteur_quelconque):
    """D. `predire_lot(features=...)` leve, et ne rend aucun resultat."""
    with pytest.raises(NotImplementedError, match="P7-1"):
        predicteur.predire_lot(
            [DemandePrevision(produit=PRODUIT_REFERENCE, instant=INSTANT)],
            features=vecteur_quelconque,
        )


def test_D_bis_le_refus_precede_toute_demande(predicteur, vecteur_quelconque):
    """D. Le lot refuse AVANT d'en servir une seule : aucun resultat partiel.

    Verifie par la contre-epreuve la plus dure disponible : un lot dont la
    PREMIERE demande porte un produit inconnu. Sur le chemin nominal, ce
    produit ressortirait en statut `produit_inconnu` — donc la boucle a bien
    demarre. Ici rien ne demarre : le refus est leve en amont de la boucle.
    """
    demandes = [
        DemandePrevision(produit="Inexistant", instant=INSTANT),
        DemandePrevision(produit=PRODUIT_REFERENCE, instant=INSTANT),
    ]

    with pytest.raises(NotImplementedError, match="P7-1"):
        predicteur.predire_lot(demandes, features=vecteur_quelconque)


def test_C_D_le_refus_ne_peut_pas_devenir_un_statut(predicteur, vecteur_quelconque):
    """C + D. Le refus n'est pas absorbable par le contrat d'erreur du moteur.

    `predire_lot` traverse les etats metier en STATUT et n'interrompt un lot
    que sur `ErreurPrediction`. Si le refus heritait de `PredictionError`, un
    appelant enveloppant sa boucle d'un `except PredictionError` le
    transformerait en silence. `NotImplementedError` n'en herite pas : ce test
    verrouille cette propriete, qui est la raison du choix de l'exception.
    """
    assert not issubclass(NotImplementedError, PredictionError)

    with pytest.raises(NotImplementedError):
        try:
            predicteur.predire_lot(
                [DemandePrevision(produit=PRODUIT_REFERENCE, instant=INSTANT)],
                features=vecteur_quelconque,
            )
        except PredictionError:  # pragma: no cover - ne doit jamais s'executer
            raise AssertionError(
                "le refus P7-1 a ete absorbe par un `except PredictionError` : "
                "il pourrait etre converti en statut par un appelant."
            )


# --- E. L'attribution croisee n'est plus atteignable -------------------------


def test_E_aucun_vecteur_ne_peut_etre_attribue_a_un_autre_produit(
    predicteur, panel
):
    """E. Le scenario exact de l'audit ne produit plus de nombre credible.

    Reproduction litterale : le vecteur de `versement propre` passe a un lot de
    deux produits. Avant correction, `retrait` sortait a 10.705375321004464 en
    statut `ok`. Desormais l'appel leve : il n'existe plus d'entree par
    laquelle un vecteur puisse etre attribue a un produit qui n'est pas le sien.
    """
    modele_like = pd.DataFrame([{"lag_1": 1.0, "produit": PRODUIT_REFERENCE}])
    demandes = [
        DemandePrevision(produit=PRODUIT_REFERENCE, instant=INSTANT),
        DemandePrevision(produit=PRODUIT_SECOND, instant=INSTANT),
    ]

    with pytest.raises(NotImplementedError, match="P7-1"):
        predicteur.predire_lot(demandes, features=modele_like)


def test_E_bis_le_raccourci_interne_a_disparu():
    """E. Le helper qui realisait le raccourci n'existe plus.

    Il ne suffit pas que les entrees publiques refusent : tant que
    `_aligner_features_fournies` existait, un appelant interne pouvait rouvrir
    le contournement. La correction l'a supprime.
    """
    assert not hasattr(Predicteur, "_aligner_features_fournies")


def test_E_ter_la_branche_interne_refuse_aussi(predicteur):
    """E. Meme atteinte directement, `_servir_modele` refuse un vecteur.

    Garde-fou de defense en profondeur : les entrees publiques transmettent
    `None` en dur, mais si une evolution future rebranchait un vecteur ici, il
    faut que cela echoue bruyamment plutot que de rouvrir P7-1 en silence.
    """
    entree = predicteur.strategie_de(PRODUIT_REFERENCE)
    demande = DemandePrevision(produit=PRODUIT_REFERENCE, instant=INSTANT)

    with pytest.raises(PredictionError, match="P7-1"):
        predicteur._servir_modele(
            demande, entree, pd.DataFrame([{"lag_1": 1.0}])
        )


# --- F. Aucun garde-fou n'est contournable par ce chemin ---------------------


@pytest.mark.parametrize(
    "garde_fou, table_factory",
    [
        # Fraicheur : historique en retard d'une journee entiere.
        (
            "fraicheur",
            lambda panel: _table(panel, [PRODUIT_REFERENCE]).pipe(
                lambda t: t[t["slot_start"] < INSTANT - pd.Timedelta(days=1)]
            ),
        ),
        # Profondeur observable : moins de 28 jours d'historique.
        (
            "profondeur",
            lambda panel: _table(panel, [PRODUIT_REFERENCE]).pipe(
                lambda t: t[t["slot_start"] >= INSTANT - pd.Timedelta(days=5)]
            ),
        ),
    ],
)
def test_F_fraicheur_et_profondeur_ne_sont_pas_contournables(
    panel, vecteur_quelconque, garde_fou, table_factory
):
    """F. Historique volontairement fautif + `features=` : refus, jamais `ok`.

    C'etait le coeur du danger : fournir un vecteur dispensait de lire
    l'historique, donc de le controler. Un historique en retard (fraicheur) ou
    trop court (profondeur) sortait quand meme en `ok`.

    Deux verifications complementaires :

    1. avec `features=`, l'appel LEVE — donc aucune prevision, a fortiori
       aucune prevision qui aurait ignore le garde-fou ;
    2. sans `features=`, le meme historique fautif ressort en REFUS motive —
       preuve que le garde-fou est bien actif sur ce jeu de donnees, et que le
       test 1 n'est pas vert pour la mauvaise raison.
    """
    table = table_factory(panel)
    predicteur = Predicteur(tables_agregees={"15min": table})
    demande = DemandePrevision(produit=PRODUIT_REFERENCE, instant=INSTANT)

    with pytest.raises(NotImplementedError, match="P7-1"):
        predicteur.predire(demande, features=vecteur_quelconque)

    nominal = predicteur.predire(demande)
    assert nominal.statut != "ok", (
        f"garde-fou {garde_fou} inactif sur cette fixture : le test de "
        f"non-contournement serait vert sans rien prouver."
    )
    assert nominal.prediction is None


def test_F_anti_fuite_n_est_pas_contournable(panel, vecteur_quelconque):
    """F. Une grille contenant la cible : refus par les DEUX chemins."""
    sous = panel[panel["produit"].astype(str) == PRODUIT_REFERENCE]
    # Borne LARGE (`<=`) : la cible elle-meme est presente. C'est la fuite.
    sous = sous[sous["slot_start"] <= INSTANT]
    table = (
        sous[["produit", "slot_start", "nb_transactions"]]
        .rename(columns={"nb_transactions": "nbre_transaction"})
        .copy()
    )
    table["produit"] = table["produit"].astype(str)
    table["nbre_transaction"] = table["nbre_transaction"].astype("Int32")

    predicteur = Predicteur(tables_agregees={"15min": table})
    demande = DemandePrevision(produit=PRODUIT_REFERENCE, instant=INSTANT)

    with pytest.raises(NotImplementedError, match="P7-1"):
        predicteur.predire(demande, features=vecteur_quelconque)

    nominal = predicteur.predire(demande)
    assert nominal.statut == "donnees_invalides"
    assert nominal.prediction is None


def test_F_masque_anomalies_reste_applique_sur_le_chemin_nominal(predicteur):
    """F. Le masque d'anomalies n'est plus court-circuitable.

    Il s'appliquait dans `preparer_historique`, etape que `features=` sautait
    entierement. Le chemin ferme ne pouvant plus rien produire, la seule voie
    restante est celle qui le traverse — ce que la reference scellee atteste :
    elle a ete produite AVEC le masque actif.
    """
    resultat = predicteur.predire(
        DemandePrevision(produit=PRODUIT_REFERENCE, instant=INSTANT)
    )
    assert resultat.prediction == PREDICTION_REFERENCE
