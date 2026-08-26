"""Persistance de la maille `jour` dans la VRAIE base (etape P9-1).

Les trois regles gelees de Classe 2 (`mm7`, `mm56`, `regle_paie`) previsionnent
un volume JOURNALIER. Leur resultat etait produit par le moteur mais ecarte a
l'ecriture, faute de contrainte SQL l'autorisant. Ce module verifie la chaine
refermee, contre `dbo.monitoring_predictions` sur SQL Server -- pas contre la
base double : ce qui bloquait etait precisement une contrainte SQL, qu'un
double ne peut pas prouver.

ISOLATION
---------
Toutes les lignes ecrites ici vivent sur des dates de test reservees (an 2099)
et sont supprimees a la fin du module. Aucune ligne du pipeline n'est lue,
modifiee ni supprimee : le nombre de lignes hors fenetre de test est releve
avant et compare apres.
"""

from __future__ import annotations

import datetime as _dt

import pandas as pd
import pytest

from database.connexion import connexion, parametres
from src.data.ecrivain_predictions import (
    TABLE_PREDICTIONS,
    EcrivainPredictions,
    resultats_en_lignes,
)
from src.data.referentiel_produits import charger_referentiel_produits
from src.inference.types import ResultatPrevision
from src.models.routage import charger_registre

#: Fenetre de dates RESERVEE aux tests. Volontairement en 2099 : aucune donnee
#: du pipeline n'y vit, la suppression finale ne peut donc rien emporter.
DATE_TEST = pd.Timestamp("2099-01-15")
DATE_TEST_2 = pd.Timestamp("2099-01-16")
DEBUT_TEST = pd.Timestamp("2099-01-01")
FIN_TEST = pd.Timestamp("2099-12-31")


def _nettoyer() -> None:
    """Supprime UNIQUEMENT les lignes de la fenetre de test."""
    with connexion() as conn:
        curseur = conn.cursor()
        curseur.execute(
            f"DELETE FROM {TABLE_PREDICTIONS} WHERE date_plage >= ? AND date_plage <= ?",
            DEBUT_TEST.date(),
            FIN_TEST.date(),
        )
        conn.commit()


def _hors_fenetre() -> int:
    with connexion() as conn:
        curseur = conn.cursor()
        curseur.execute(
            f"SELECT COUNT(*) FROM {TABLE_PREDICTIONS} "
            "WHERE date_plage < ? OR date_plage > ?",
            DEBUT_TEST.date(),
            FIN_TEST.date(),
        )
        return curseur.fetchone()[0]


@pytest.fixture(scope="module", autouse=True)
def annonce_et_isolation():
    """Annonce la cible, garantit une fenetre propre, et verifie a la sortie
    qu'aucune ligne HORS fenetre de test n'a bouge."""
    p = parametres()
    print("\n" + "=" * 62)
    print(f"  SERVEUR : {p['serveur']}")
    print(f"  BASE    : {p['base']}")
    print(f"  TABLE   : {TABLE_PREDICTIONS}")
    print(f"  FENETRE DE TEST : {DEBUT_TEST.date()} -> {FIN_TEST.date()}")
    print("=" * 62)

    _nettoyer()
    avant = _hors_fenetre()
    print(f"  lignes de pipeline hors fenetre de test : {avant}")

    yield

    _nettoyer()
    apres = _hors_fenetre()
    assert apres == avant, (
        f"Les tests ont touche des lignes hors fenetre de test : {avant} -> {apres}"
    )


@pytest.fixture
def ecrivain() -> EcrivainPredictions:
    """Ecrivain branche sur la VRAIE connexion. Fenetre de test nettoyee avant
    chaque test, pour que chacun parte d'un etat connu."""
    _nettoyer()
    return EcrivainPredictions()


@pytest.fixture(scope="module")
def produits_jour() -> dict[str, str]:
    """`strategie_code -> libelle produit`, pour les trois regles de Classe 2."""
    entrees = charger_registre()
    trouves = {
        entree.strategie_code: entree.produit
        for entree in entrees.values()
        if entree.maille == "jour" and entree.est_servi
    }
    assert set(trouves) == {"mm7", "mm56", "regle_paie"}, trouves
    return trouves


@pytest.fixture(scope="module")
def vers_id() -> dict[str, int]:
    referentiel = charger_referentiel_produits()
    return dict(
        zip(referentiel["produit"].astype(str), referentiel["produit_id"].astype(int))
    )


def _jour(produit: str, date: pd.Timestamp, valeur: float, strategie: str = "mm7"):
    return ResultatPrevision(
        produit=produit,
        instant=date,
        prediction=valeur,
        strategie_code=strategie,
        maille="jour",
        statut="ok",
    )


def _lire_jour(ecrivain: EcrivainPredictions) -> pd.DataFrame:
    return ecrivain.lire(niveau="jour", debut=DEBUT_TEST, fin=FIN_TEST)


# ---------------------------------------------------------------------------
# Test 1 -- insertion jour
# ---------------------------------------------------------------------------


def test_1_insertion_jour(ecrivain, produits_jour):
    """Une prevision journaliere valide cree exactement une ligne."""
    produit = produits_jour["mm7"]
    rapport = ecrivain.ecrire([_jour(produit, DATE_TEST, 3.5)])

    assert rapport.lignes_recues == 1
    assert rapport.inserees == 1
    assert rapport.ignorees_hors_maille == 0
    assert len(_lire_jour(ecrivain)) == 1


# ---------------------------------------------------------------------------
# Test 2 -- structure de la ligne jour
# ---------------------------------------------------------------------------


def test_2_structure_ligne_jour(ecrivain, produits_jour, vers_id):
    """Le grain jour est (produit, date) : aucune colonne de creneau."""
    produit = produits_jour["mm56"]
    ecrivain.ecrire([_jour(produit, DATE_TEST, 12.25, "mm56")])

    ligne = _lire_jour(ecrivain).iloc[0]
    assert ligne["niveau_agregation"] == "jour"
    assert ligne["produit_id"] == vers_id[produit]
    assert ligne["date_plage"] == DATE_TEST
    assert pd.isna(ligne["plage_horaire_id"])
    assert pd.isna(ligne["heure_debut"])
    assert pd.isna(ligne["heure_fin"])
    assert ligne["prediction"] == 12.25


# ---------------------------------------------------------------------------
# Test 3 -- zero n'est pas NULL
# ---------------------------------------------------------------------------


def test_3_zero_distinct_de_null(ecrivain, produits_jour):
    """`0.0` est une prevision d'activite nulle, PAS une absence."""
    produit = produits_jour["mm7"]
    ecrivain.ecrire([_jour(produit, DATE_TEST, 0.0)])

    ligne = _lire_jour(ecrivain).iloc[0]
    assert ligne["prediction"] is not None
    assert not pd.isna(ligne["prediction"])
    assert ligne["prediction"] == 0.0
    assert ligne["statut"] == "ok"

    # Et la base le voit bien comme une VALEUR, pas comme un NULL.
    with connexion() as conn:
        curseur = conn.cursor()
        curseur.execute(
            f"SELECT COUNT(*) FROM {TABLE_PREDICTIONS} "
            "WHERE niveau_agregation = 'jour' AND date_plage = ? AND prediction IS NULL",
            DATE_TEST.date(),
        )
        assert curseur.fetchone()[0] == 0


# ---------------------------------------------------------------------------
# Test 4 -- refus : statut != ok, prediction NULL
# ---------------------------------------------------------------------------


def test_4_refus_jour_accepte(ecrivain, produits_jour):
    """Un refus journalier est ecrit avec `prediction = NULL` et son message.

    Savoir qu'une prevision etait attendue et n'a pas pu etre produite est une
    information d'exploitation ; la supprimer rendrait le trou indiscernable
    d'une journee jamais traitee.
    """
    produit = produits_jour["regle_paie"]
    refus = ResultatPrevision(
        produit=produit,
        instant=DATE_TEST,
        prediction=None,
        strategie_code="regle_paie",
        maille="jour",
        statut="historique_insuffisant",
        message="regle indefinie : fenetre incomplete",
    )
    rapport = ecrivain.ecrire([refus])

    assert rapport.inserees == 1
    ligne = _lire_jour(ecrivain).iloc[0]
    assert ligne["statut"] == "historique_insuffisant"
    assert ligne["prediction"] is None
    assert ligne["message"] == "regle indefinie : fenetre incomplete"
    assert pd.isna(ligne["plage_horaire_id"])


def test_4_bis_ok_sans_valeur_refuse_par_sql(produits_jour, vers_id):
    """`CK_predictions_valeur_si_ok` tient aussi a la maille jour."""
    import pyodbc

    with connexion() as conn:
        curseur = conn.cursor()
        with pytest.raises(pyodbc.Error):
            curseur.execute(
                f"INSERT INTO {TABLE_PREDICTIONS} (date_plage, plage_horaire_id, "
                "heure_debut, heure_fin, niveau_agregation, produit_id, prediction, "
                "statut, message, date_creation, date_derniere_maj) VALUES "
                "(?, NULL, NULL, NULL, 'jour', ?, NULL, 'ok', NULL, "
                "SYSUTCDATETIME(), SYSUTCDATETIME())",
                DATE_TEST.date(),
                vers_id[produits_jour["mm7"]],
            )
        conn.rollback()


# ---------------------------------------------------------------------------
# Test 5 -- idempotence
# ---------------------------------------------------------------------------


def test_5_idempotence_rejeu_identique(ecrivain, produits_jour):
    """Rejouer la meme prevision jour : 0 insertion, 0 update.

    C'est le test qui prouve que le rapprochement du MERGE traite NULL = NULL
    comme EGAL. Avec un `=` nu, la ligne existante ne serait jamais retrouvee et
    le rejeu tenterait un INSERT en doublon.
    """
    produit = produits_jour["mm7"]
    resultat = _jour(produit, DATE_TEST, 7.125)

    premier = ecrivain.ecrire([resultat])
    assert premier.inserees == 1

    second = ecrivain.ecrire([resultat])
    assert second.inserees == 0
    assert second.mises_a_jour == 0
    assert second.inchangees == 1
    assert len(_lire_jour(ecrivain)) == 1


def test_5_bis_idempotence_refus(ecrivain, produits_jour):
    """Un refus rejoue ne se reecrit pas non plus (NULL = NULL sur prediction)."""
    refus = ResultatPrevision(
        produit=produits_jour["mm56"],
        instant=DATE_TEST,
        prediction=None,
        strategie_code="mm56",
        maille="jour",
        statut="historique_insuffisant",
        message="fenetre incomplete",
    )
    ecrivain.ecrire([refus])
    second = ecrivain.ecrire([refus])
    assert (second.inserees, second.mises_a_jour, second.inchangees) == (0, 0, 1)


# ---------------------------------------------------------------------------
# Test 6 -- update reel
# ---------------------------------------------------------------------------


def test_6_update_conserve_date_creation(ecrivain, produits_jour):
    """Un changement REEL de valeur : 1 update, `date_creation` intacte."""
    produit = produits_jour["mm7"]
    ecrivain.ecrire([_jour(produit, DATE_TEST, 3.0)])
    avant = _lire_jour(ecrivain).iloc[0]

    rapport = ecrivain.ecrire([_jour(produit, DATE_TEST, 4.0)])
    assert rapport.mises_a_jour == 1
    assert rapport.inserees == 0

    table = _lire_jour(ecrivain)
    assert len(table) == 1
    apres = table.iloc[0]
    assert apres["prediction"] == 4.0
    assert apres["prediction_id"] == avant["prediction_id"]
    assert apres["date_creation"] == avant["date_creation"]
    assert apres["date_derniere_maj"] >= avant["date_derniere_maj"]


# ---------------------------------------------------------------------------
# Test 7 -- coexistence des trois mailles
# ---------------------------------------------------------------------------


def test_7_coexistence_trois_mailles(ecrivain, produits_jour):
    """15min, heure et jour cohabitent sans collision de cle."""
    entrees = charger_registre()
    produit_15 = next(
        e.produit for e in entrees.values() if e.maille == "15min" and e.est_servi
    )
    produit_h = next(
        e.produit for e in entrees.values() if e.maille == "heure" and e.est_servi
    )

    lot = [
        ResultatPrevision(
            produit=produit_15,
            instant=DATE_TEST + pd.Timedelta(hours=8),
            prediction=1.0,
            strategie_code=entrees[produit_15].strategie_code,
            maille="15min",
            statut="ok",
        ),
        ResultatPrevision(
            produit=produit_h,
            instant=DATE_TEST + pd.Timedelta(hours=8),
            prediction=2.0,
            strategie_code=entrees[produit_h].strategie_code,
            maille="heure",
            statut="ok",
        ),
        _jour(produits_jour["mm7"], DATE_TEST, 3.0),
    ]
    rapport = ecrivain.ecrire(lot)
    assert rapport.inserees == 3

    table = ecrivain.lire(debut=DEBUT_TEST, fin=FIN_TEST)
    assert len(table) == 3
    assert set(table["niveau_agregation"]) == {"15min", "heure", "jour"}

    # Le rejeu du lot complet ne bouge rien : les trois cles sont distinctes.
    second = ecrivain.ecrire(lot)
    assert (second.inserees, second.mises_a_jour, second.inchangees) == (0, 0, 3)


# ---------------------------------------------------------------------------
# Test 8 -- aucun creneau artificiel
# ---------------------------------------------------------------------------


def test_8_aucun_creneau_artificiel(ecrivain, produits_jour):
    """Une prevision jour ne fabrique aucune ligne 1..96, ni aucune borne."""
    produit = produits_jour["mm56"]
    ecrivain.ecrire([_jour(produit, DATE_TEST, 9.0, "mm56")])

    with connexion() as conn:
        curseur = conn.cursor()
        curseur.execute(
            f"SELECT COUNT(*) FROM {TABLE_PREDICTIONS} "
            "WHERE date_plage = ? AND plage_horaire_id IS NOT NULL",
            DATE_TEST.date(),
        )
        assert curseur.fetchone()[0] == 0

        curseur.execute(
            f"SELECT COUNT(*) FROM {TABLE_PREDICTIONS} WHERE date_plage = ?",
            DATE_TEST.date(),
        )
        assert curseur.fetchone()[0] == 1


def test_8_bis_jour_avec_creneau_refuse_par_sql(produits_jour, vers_id):
    """`CK_predictions_forme_maille` interdit STRUCTURELLEMENT un slot au jour."""
    import pyodbc

    with connexion() as conn:
        curseur = conn.cursor()
        with pytest.raises(pyodbc.Error):
            curseur.execute(
                f"INSERT INTO {TABLE_PREDICTIONS} (date_plage, plage_horaire_id, "
                "heure_debut, heure_fin, niveau_agregation, produit_id, prediction, "
                "statut, message, date_creation, date_derniere_maj) VALUES "
                "(?, 33, ?, ?, 'jour', ?, 1.0, 'ok', NULL, "
                "SYSUTCDATETIME(), SYSUTCDATETIME())",
                DATE_TEST.date(),
                _dt.datetime(2099, 1, 15, 8, 0),
                _dt.datetime(2099, 1, 15, 8, 15),
                vers_id[produits_jour["mm7"]],
            )
        conn.rollback()


def test_8_ter_15min_sans_creneau_refuse_par_sql(vers_id):
    """La reciproque tient : une ligne cadencee SANS creneau reste impossible."""
    import pyodbc

    entrees = charger_registre()
    produit_15 = next(
        e.produit for e in entrees.values() if e.maille == "15min" and e.est_servi
    )
    with connexion() as conn:
        curseur = conn.cursor()
        with pytest.raises(pyodbc.Error):
            curseur.execute(
                f"INSERT INTO {TABLE_PREDICTIONS} (date_plage, plage_horaire_id, "
                "heure_debut, heure_fin, niveau_agregation, produit_id, prediction, "
                "statut, message, date_creation, date_derniere_maj) VALUES "
                "(?, NULL, NULL, NULL, '15min', ?, 1.0, 'ok', NULL, "
                "SYSUTCDATETIME(), SYSUTCDATETIME())",
                DATE_TEST.date(),
                vers_id[produit_15],
            )
        conn.rollback()


def test_8_quater_unicite_jour_une_ligne_par_produit_et_date(
    ecrivain, produits_jour, vers_id
):
    """L'index UNIQUE traite NULL comme egal : un doublon jour est refuse."""
    import pyodbc

    produit = produits_jour["mm7"]
    ecrivain.ecrire([_jour(produit, DATE_TEST, 5.0)])

    with connexion() as conn:
        curseur = conn.cursor()
        with pytest.raises(pyodbc.Error):
            curseur.execute(
                f"INSERT INTO {TABLE_PREDICTIONS} (date_plage, plage_horaire_id, "
                "heure_debut, heure_fin, niveau_agregation, produit_id, prediction, "
                "statut, message, date_creation, date_derniere_maj) VALUES "
                "(?, NULL, NULL, NULL, 'jour', ?, 6.0, 'ok', NULL, "
                "SYSUTCDATETIME(), SYSUTCDATETIME())",
                DATE_TEST.date(),
                vers_id[produit],
            )
        conn.rollback()


# ---------------------------------------------------------------------------
# Test 9 -- les trois regles atteignent reellement la persistance
# ---------------------------------------------------------------------------


def test_9_les_trois_regles_atteignent_la_persistance(
    ecrivain, produits_jour, vers_id
):
    """mm7, mm56 et regle_paie : trois lignes, une par produit, meme date.

    Les VALEURS proviennent ici du contrat de sortie du moteur, pas d'un
    recalcul : ce test verifie le CHEMIN de persistance, pas la formule. La
    logique scientifique des trois regles n'est ni rejouee ni modifiee.
    """
    lot = [
        _jour(produits_jour["mm7"], DATE_TEST, 2.5, "mm7"),
        _jour(produits_jour["mm56"], DATE_TEST, 0.4642857142857143, "mm56"),
        _jour(produits_jour["regle_paie"], DATE_TEST, 118.75, "regle_paie"),
    ]
    rapport = ecrivain.ecrire(lot)
    assert rapport.inserees == 3
    assert rapport.ignorees_hors_maille == 0

    table = _lire_jour(ecrivain)
    assert len(table) == 3
    obtenu = dict(zip(table["produit_id"], table["prediction"]))
    for resultat in lot:
        assert obtenu[vers_id[resultat.produit]] == resultat.prediction
    assert table["plage_horaire_id"].isna().all()


def test_9_bis_predicteur_vers_ecrivain_sans_perte(produits_jour):
    """Le resultat du moteur traverse `resultats_en_lignes` sans deformation.

    Fonction pure : c'est la traduction qui est verifiee, sans base.
    """
    resultat = _jour(produits_jour["regle_paie"], DATE_TEST, 118.75, "regle_paie")
    table, rapport = resultats_en_lignes([resultat])

    assert rapport.ignorees_hors_maille == 0
    assert len(table) == 1
    ligne = table.iloc[0]
    assert ligne["niveau_agregation"] == "jour"
    assert ligne["prediction"] == 118.75
    assert ligne["plage_horaire_id"] is None
    assert ligne["heure_debut"] is None
    assert ligne["heure_fin"] is None


def test_9_ter_instant_jour_non_minuit_refuse(produits_jour):
    """Une prevision journaliere se date a minuit ; sinon on refuse.

    Accepter arrondirait en silence et ecrirait la prevision d'un jour sous
    l'identite d'un autre grain.
    """
    from src.inference.exceptions import DonneesInvalides

    resultat = _jour(
        produits_jour["mm7"], DATE_TEST + pd.Timedelta(hours=10, minutes=15), 1.0
    )
    with pytest.raises(DonneesInvalides, match="heure"):
        resultats_en_lignes([resultat])


# ---------------------------------------------------------------------------
# Test 10 -- non-regression : la reference reste intacte
# ---------------------------------------------------------------------------


def test_10_reference_bit_a_bit_a_la_maille_jour(ecrivain, produits_jour):
    """La valeur de reference du projet traverse la maille jour sans arrondi.

    Le stockage est `float` : 10.705375321004464 porte 17 chiffres
    significatifs, donc tout arrondi (decimal, float32, round) se verrait.
    """
    reference = 10.705375321004464
    ecrivain.ecrire([_jour(produits_jour["mm7"], DATE_TEST_2, reference)])

    lue = _lire_jour(ecrivain).iloc[0]["prediction"]
    assert lue == reference
    assert repr(lue) == repr(reference)
