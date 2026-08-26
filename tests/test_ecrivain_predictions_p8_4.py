"""Persistance des previsions ML dans `monitoring_predictions` (etape P8-4).

Ce que ces tests demontrent
---------------------------
P8-3 s'arretait a `ResultatPrevision`. P8-4 ferme la chaine jusqu'a SQL. La
question centrale n'est pas « une ligne est-elle ecrite ? » mais :

    la ligne SQL dit-elle EXACTEMENT ce que le moteur a dit,
    ni plus (pas de valeur fabriquee), ni moins (pas de refus supprime) ?

Les tests A-K portent sur l'ecrivain isole, sur une base double qui rejoue les
contraintes de `05_create_monitoring_predictions.sql`. Le test L traverse la
chaine complete monitoring -> ordonnanceur -> predicteur -> SQL, aux deux
mailles.

Aucun modele n'est reentraine, aucun artefact n'est reecrit.
"""

from __future__ import annotations

import datetime as _dt

import numpy as np
import pandas as pd
import pytest

from src.data.adaptateur_sql import COLONNES_SOURCE, PAS_PAR_NIVEAU
from src.data.base_predictions_double import BasePredictionsMemoire, ContrainteViolee
from src.data.ecrivain_predictions import (
    CLE_PREDICTION,
    COLONNES_PREDICTIONS,
    EcrivainPredictions,
    persister_rapport,
    resultats_en_lignes,
)
from src.data.referentiel_produits import charger_referentiel_produits
from src.inference.ordonnanceur import STRATEGIE_PAR_NIVEAU, Ordonnanceur
from src.inference.predictor import Predicteur
from src.inference.source_activite import SourceMemoire
from src.inference.types import ResultatPrevision
from src.models.routage import charger_registre

INSTANT_15MIN = pd.Timestamp("2026-08-23 08:00:00")  # slot 33
INSTANT_HEURE = pd.Timestamp("2026-08-23 08:00:00")  # slot 9


# ----------------------------------------------------------------------
# Outillage
# ----------------------------------------------------------------------


@pytest.fixture
def base() -> BasePredictionsMemoire:
    return BasePredictionsMemoire()


@pytest.fixture
def ecrivain(base) -> EcrivainPredictions:
    return EcrivainPredictions(fabrique_connexion=base.fabrique_connexion())


@pytest.fixture(scope="module")
def vers_id() -> dict[str, int]:
    referentiel = charger_referentiel_produits()
    return dict(
        zip(referentiel["produit"].astype(str), referentiel["produit_id"].astype(int))
    )


def _produits(niveau: str) -> list[str]:
    entrees = charger_registre()
    return sorted(
        e.produit
        for e in entrees.values()
        if e.strategie_code == STRATEGIE_PAR_NIVEAU[niveau] and e.est_servi
    )


def _ok(produit: str, instant: pd.Timestamp, valeur: float, niveau: str = "15min"):
    return ResultatPrevision(
        produit=produit,
        instant=instant,
        prediction=valeur,
        strategie_code=STRATEGIE_PAR_NIVEAU[niveau],
        maille=niveau,
        statut="ok",
    )


def _refus(produit: str, instant: pd.Timestamp, statut: str, message: str, niveau="15min"):
    return ResultatPrevision(
        produit=produit,
        instant=instant,
        prediction=None,
        strategie_code=STRATEGIE_PAR_NIVEAU[niveau],
        maille=niveau,
        statut=statut,
        message=message,
    )


# ----------------------------------------------------------------------
# A — INSERT nominal
# ----------------------------------------------------------------------


def test_A_insert_nominal(ecrivain, vers_id):
    """Un resultat `ok` a valeur finie devient une ligne, et une seule."""
    produit = _produits("15min")[0]
    rapport = ecrivain.ecrire([_ok(produit, INSTANT_15MIN, 12.5)])

    assert rapport.lignes_recues == 1
    assert rapport.inserees == 1
    assert rapport.mises_a_jour == 0
    assert rapport.ignorees_hors_maille == 0

    table = ecrivain.lire()
    assert len(table) == 1
    ligne = table.iloc[0]
    assert ligne["produit_id"] == vers_id[produit]
    assert ligne["statut"] == "ok"
    assert ligne["prediction"] == 12.5
    assert ligne["message"] is None
    # L'identifiant technique existe, mais il n'est PAS la cle metier.
    assert ligne["prediction_id"] == 1


# ----------------------------------------------------------------------
# B / I — structure temporelle, les deux conventions
# ----------------------------------------------------------------------


def test_B_structure_temporelle_15min_slot_33(ecrivain):
    """15min : 08:00 -> slot 33, bornes [08:00, 08:15[."""
    produit = _produits("15min")[0]
    ecrivain.ecrire([_ok(produit, INSTANT_15MIN, 5.0, "15min")])

    ligne = ecrivain.lire().iloc[0]
    assert ligne["niveau_agregation"] == "15min"
    assert ligne["plage_horaire_id"] == 33
    assert ligne["heure_debut"] == pd.Timestamp("2026-08-23 08:00:00")
    assert ligne["heure_fin"] == pd.Timestamp("2026-08-23 08:15:00")
    assert ligne["date_plage"] == pd.Timestamp("2026-08-23")


def test_I_structure_temporelle_heure_slot_9(ecrivain):
    """heure : 08:00 -> slot 9, bornes [08:00, 09:00[.

    Le point critique : la maille heure ne doit JAMAIS recevoir un slot 1..96.
    Ici 08:00 vaudrait 33 a 15 min et vaut 9 a l'heure.
    """
    produit = _produits("heure")[0]
    ecrivain.ecrire([_ok(produit, INSTANT_HEURE, 40.0, "heure")])

    ligne = ecrivain.lire().iloc[0]
    assert ligne["niveau_agregation"] == "heure"
    assert ligne["plage_horaire_id"] == 9
    assert ligne["plage_horaire_id"] != 33
    assert ligne["heure_fin"] == pd.Timestamp("2026-08-23 09:00:00")


def test_I_bis_bornes_extremes_des_deux_conventions(ecrivain):
    """Premier et dernier creneau de chaque maille : 1 et 96 / 1 et 24."""
    p15 = _produits("15min")[0]
    ph = _produits("heure")[0]
    jour = pd.Timestamp("2026-08-23")
    ecrivain.ecrire(
        [
            _ok(p15, jour, 1.0, "15min"),
            _ok(p15, jour + pd.Timedelta(hours=23, minutes=45), 2.0, "15min"),
            _ok(ph, jour, 3.0, "heure"),
            _ok(ph, jour + pd.Timedelta(hours=23), 4.0, "heure"),
        ]
    )
    table = ecrivain.lire()
    slots = dict(
        zip(
            zip(table["niveau_agregation"], table["heure_debut"]),
            table["plage_horaire_id"],
        )
    )
    assert slots[("15min", jour)] == 1
    assert slots[("15min", jour + pd.Timedelta(hours=23, minutes=45))] == 96
    assert slots[("heure", jour)] == 1
    assert slots[("heure", jour + pd.Timedelta(hours=23))] == 24


def test_B_bis_slot_coherent_avec_l_adaptateur(vers_id):
    """La formule de l'ecrivain est l'inverse exact de celle de l'adaptateur.

    Sans cette identite, la jointure reel <-> prevision serait decalee d'un
    creneau sans qu'aucun test de l'ecrivain seul ne s'en apercoive.
    """
    from src.data.adaptateur_sql import adapter_source_sql

    produit = _produits("15min")[0]
    instants = pd.date_range("2026-08-23", periods=96, freq="15min")
    lignes, _ = resultats_en_lignes(
        [_ok(produit, t, 1.0, "15min") for t in instants], vers_id
    )

    source = pd.DataFrame(
        {
            "date_plage": lignes["date_plage"],
            "plage_horaire_id": lignes["plage_horaire_id"],
            "heure_debut": lignes["heure_debut"],
            "heure_fin": lignes["heure_fin"],
            "niveau_agregation": "15min",
            "produit_id": lignes["produit_id"],
            "nb_transactions": 1,
            "date_creation": lignes["heure_fin"],
            "date_derniere_maj": lignes["heure_fin"],
        }
    )[list(COLONNES_SOURCE)]

    table, _rapport = adapter_source_sql(source, niveau="15min")
    # L'adaptateur reconstruit slot_start depuis (date_plage, plage_horaire_id).
    # Il doit retomber sur les instants de depart, un par un.
    assert sorted(pd.to_datetime(table["slot_start"])) == sorted(instants)


# ----------------------------------------------------------------------
# C — deux produits, meme maille
# ----------------------------------------------------------------------


def test_C_deux_produits_deux_lignes(ecrivain, vers_id):
    """Meme instant, meme maille, produits differents : deux lignes distinctes."""
    a, b = _produits("15min")[:2]
    rapport = ecrivain.ecrire(
        [_ok(a, INSTANT_15MIN, 10.0), _ok(b, INSTANT_15MIN, 20.0)]
    )
    assert rapport.inserees == 2

    table = ecrivain.lire()
    assert len(table) == 2
    assert set(table["produit_id"]) == {vers_id[a], vers_id[b]}
    # La cle metier les distingue bien par le produit, et par lui seul.
    assert table["plage_horaire_id"].nunique() == 1


def test_C_bis_meme_produit_mailles_differentes_sont_deux_predictions(ecrivain):
    """`niveau_agregation` fait partie de la cle : 15min et heure coexistent."""
    produit = _produits("15min")[0]
    ecrivain.ecrire(
        [
            _ok(produit, INSTANT_15MIN, 10.0, "15min"),
            # Meme produit, meme instant, autre maille. Le registre ne le route
            # pas ainsi en vrai ; le test porte sur la CLE, pas sur le routage.
            ResultatPrevision(
                produit=produit,
                instant=INSTANT_HEURE,
                prediction=40.0,
                strategie_code="lgbm_heure",
                maille="heure",
                statut="ok",
            ),
        ]
    )
    table = ecrivain.lire()
    assert len(table) == 2
    assert set(table["niveau_agregation"]) == {"15min", "heure"}


# ----------------------------------------------------------------------
# D — idempotence
# ----------------------------------------------------------------------


def test_D_idempotence_aucune_duplication(ecrivain):
    """Rejouer exactement la meme prevision n'ajoute aucune ligne."""
    produit = _produits("15min")[0]
    lot = [_ok(produit, INSTANT_15MIN, 12.5)]

    premier = ecrivain.ecrire(lot)
    assert premier.inserees == 1

    for _ in range(4):
        rejeu = ecrivain.ecrire(lot)
        assert rejeu.inserees == 0
        assert rejeu.mises_a_jour == 0
        assert rejeu.inchangees == 1

    assert len(ecrivain.lire()) == 1


def test_D_bis_cle_est_bien_celle_de_la_specification():
    """La cle declaree par le module est celle exigee par P8-4 section 4."""
    assert set(CLE_PREDICTION) == {
        "produit_id",
        "niveau_agregation",
        "date_plage",
        "plage_horaire_id",
    }


def test_D_ter_contrainte_portee_par_sql_pas_seulement_par_python(base, vers_id):
    """La base refuse d'elle-meme une seconde ligne sur la meme cle metier.

    L'ecrivain passe par un MERGE, donc ne peut pas dupliquer ; on verifie ici
    que la base double — calque des contraintes du DDL — porte l'unicite,
    conformement a l'exigence « pas seulement par du code Python ».
    """
    produit = _produits("15min")[0]
    cle = ("15min", vers_id[produit], _dt.date(2026, 8, 23), 33)
    parametres = (
        _dt.date(2026, 8, 23),
        33,
        _dt.datetime(2026, 8, 23, 8, 0),
        _dt.datetime(2026, 8, 23, 8, 15),
        "15min",
        vers_id[produit],
        12.5,
        "ok",
        None,
    )
    assert base.fusionner(parametres) == "INSERT"
    # Second appel sur la meme cle : jamais une seconde ligne.
    assert base.fusionner(parametres) is None
    assert list(base.lignes) == [cle]


# ----------------------------------------------------------------------
# E — statut non-OK
# ----------------------------------------------------------------------


def test_E_statut_non_ok_conserve_avec_prediction_null(ecrivain):
    """Un refus est ECRIT : prediction NULL, statut et message conserves."""
    produit = _produits("15min")[0]
    message = "historique insuffisant : 12 jours observables sur 28 requis"
    rapport = ecrivain.ecrire(
        [_refus(produit, INSTANT_15MIN, "donnees_invalides", message)]
    )
    assert rapport.inserees == 1

    ligne = ecrivain.lire().iloc[0]
    assert ligne["statut"] == "donnees_invalides"
    assert ligne["prediction"] is None
    assert ligne["message"] == message
    # NULL n'est pas zero : la distinction est le coeur du contrat.
    assert ligne["prediction"] is not 0 and ligne["prediction"] != 0.0


def test_E_bis_refus_et_ok_cohabitent_dans_le_meme_lot(ecrivain):
    """Un refus ne fait pas tomber les previsions servies du meme lot."""
    a, b = _produits("15min")[:2]
    rapport = ecrivain.ecrire(
        [
            _ok(a, INSTANT_15MIN, 7.25),
            _refus(b, INSTANT_15MIN, "features_invalides", "vecteur non conforme"),
        ]
    )
    assert rapport.inserees == 2
    table = ecrivain.lire()
    # Lecture par `itertuples` et non par `.loc` : le passage par un index
    # pandas re-promeut une colonne `object` mixte en float64 et rendrait `NaN`
    # la ou la base dit NULL. Le defaut serait alors dans l'assertion, pas dans
    # la donnee.
    valeurs = {l.statut: l.prediction for l in table.itertuples(index=False)}
    assert valeurs["ok"] == 7.25
    assert valeurs["features_invalides"] is None


def test_E_bis_2_lot_mixte_ne_promeut_pas_none_en_nan(vers_id):
    """Piege de dtype : un lot mixte ne doit pas transformer `None` en `NaN`.

    pandas promeut une colonne `object` melangeant floats et `None` en float64,
    ou `None` devient `NaN`. Un `NaN` n'est PAS `None` : il serait ecrit comme
    une valeur sur une ligne de refus, violant l'invariant central du contrat.
    Le test porte sur la traduction pure, avant toute base.
    """
    a, b = _produits("15min")[:2]
    table, _ = resultats_en_lignes(
        [
            _ok(a, INSTANT_15MIN, 7.25),
            _refus(b, INSTANT_15MIN, "features_invalides", "vecteur non conforme"),
        ],
        vers_id,
    )
    refus = table[table["statut"] == "features_invalides"].iloc[0]["prediction"]
    assert refus is None
    assert not (isinstance(refus, float) and pd.isna(refus))


def test_E_ter_zero_est_une_prevision_pas_une_absence(ecrivain):
    """`prediction = 0.0` est ecrit comme une VALEUR, statut `ok`."""
    produit = _produits("15min")[0]
    ecrivain.ecrire([_ok(produit, INSTANT_15MIN, 0.0)])
    ligne = ecrivain.lire().iloc[0]
    assert ligne["statut"] == "ok"
    assert ligne["prediction"] == 0.0
    assert ligne["prediction"] is not None


def test_E_quater_base_refuse_un_refus_porteur_de_valeur(base, vers_id):
    """L'invariant valeur <=> 'ok' est redit par SQL, pas seulement par Python."""
    produit = _produits("15min")[0]
    with pytest.raises(ContrainteViolee, match="valeur_si_ok"):
        base.fusionner(
            (
                _dt.date(2026, 8, 23),
                33,
                _dt.datetime(2026, 8, 23, 8, 0),
                _dt.datetime(2026, 8, 23, 8, 15),
                "15min",
                vers_id[produit],
                0.0,  # une valeur...
                "donnees_invalides",  # ...sur un refus
                "incoherent",
            )
        )


# ----------------------------------------------------------------------
# F — valeur exacte, aucun arrondi silencieux
# ----------------------------------------------------------------------


def test_F_valeur_exacte_sans_arrondi(ecrivain):
    """La valeur SQL est identique au bit pres a celle du moteur.

    La reference P5-G est utilisee telle quelle : elle a 15 chiffres
    significatifs, donc tout arrondi de stockage (decimal, float32, round) se
    verrait immediatement.
    """
    produit = _produits("15min")[0]
    valeur = 10.705375321004464
    ecrivain.ecrire([_ok(produit, INSTANT_15MIN, valeur)])

    lue = ecrivain.lire().iloc[0]["prediction"]
    assert lue == valeur
    assert repr(float(lue)) == repr(valeur)


@pytest.mark.parametrize(
    "valeur",
    [0.0, 1e-12, 0.1 + 0.2, 1234567.891011, 10.705375321004464],
)
def test_F_bis_aucune_transformation_de_la_valeur(ecrivain, valeur):
    """Ni clip, ni max(0,.), ni fillna : la couche est un tuyau."""
    produit = _produits("15min")[0]
    ecrivain.ecrire([_ok(produit, INSTANT_15MIN, valeur)])
    assert ecrivain.lire().iloc[0]["prediction"] == valeur


def test_F_ter_ecrivain_ne_corrige_pas_une_valeur_negative(ecrivain):
    """Une valeur negative est ECRITE telle quelle.

    Le moteur ne doit pas en produire ; si cela arrivait, la masquer par un
    `max(0, .)` ici cacherait le defaut au lieu de le reveler. La couche de
    persistance n'est pas un garde-fou scientifique.
    """
    produit = _produits("15min")[0]
    ecrivain.ecrire([_ok(produit, INSTANT_15MIN, -3.5)])
    assert ecrivain.lire().iloc[0]["prediction"] == -3.5


# ----------------------------------------------------------------------
# G / H — horodatages
# ----------------------------------------------------------------------


def test_G_date_creation_est_l_instant_d_insertion(vers_id):
    """`date_creation` = moment d'ecriture, jamais `heure_debut`."""
    instants = iter(
        [_dt.datetime(2026, 8, 23, 8, 1, 37), _dt.datetime(2026, 8, 23, 8, 1, 38)]
    )
    base = BasePredictionsMemoire(horloge=lambda: next(instants))
    ecrivain = EcrivainPredictions(fabrique_connexion=base.fabrique_connexion())

    produit = _produits("15min")[0]
    ecrivain.ecrire([_ok(produit, INSTANT_15MIN, 12.5)])

    ligne = ecrivain.lire().iloc[0]
    assert ligne["date_creation"] == pd.Timestamp("2026-08-23 08:01:37")
    assert ligne["heure_debut"] == pd.Timestamp("2026-08-23 08:00:00")
    assert ligne["heure_fin"] == pd.Timestamp("2026-08-23 08:15:00")
    # L'ecriture suit la periode predite : c'est le sens de la convention.
    assert ligne["date_creation"] > ligne["heure_debut"]


def test_H_date_derniere_maj_lors_d_une_mise_a_jour(vers_id):
    """`date_derniere_maj` bouge a l'UPDATE, `date_creation` jamais.

    Et un rejeu a l'identique ne touche NI l'une NI l'autre : sans cela,
    l'idempotence serait vraie pour la valeur et fausse pour les metadonnees.
    """
    instants = iter(
        [
            _dt.datetime(2026, 8, 23, 8, 1, 0),  # insert
            _dt.datetime(2026, 8, 23, 8, 2, 0),  # rejeu identique (non consomme)
            _dt.datetime(2026, 8, 23, 8, 3, 0),  # update reel
        ]
    )
    base = BasePredictionsMemoire(horloge=lambda: next(instants))
    ecrivain = EcrivainPredictions(fabrique_connexion=base.fabrique_connexion())
    produit = _produits("15min")[0]

    ecrivain.ecrire([_ok(produit, INSTANT_15MIN, 12.5)])
    apres_insert = ecrivain.lire().iloc[0]
    assert apres_insert["date_creation"] == apres_insert["date_derniere_maj"]

    # Rejeu strictement identique : rien ne doit bouger.
    rapport = ecrivain.ecrire([_ok(produit, INSTANT_15MIN, 12.5)])
    assert rapport.inchangees == 1
    inchange = ecrivain.lire().iloc[0]
    assert inchange["date_derniere_maj"] == apres_insert["date_derniere_maj"]

    # Vraie correction de la valeur : seule `date_derniere_maj` avance.
    rapport = ecrivain.ecrire([_ok(produit, INSTANT_15MIN, 13.75)])
    assert rapport.mises_a_jour == 1
    apres_update = ecrivain.lire().iloc[0]
    assert apres_update["prediction"] == 13.75
    assert apres_update["date_creation"] == apres_insert["date_creation"]
    assert apres_update["date_derniere_maj"] == pd.Timestamp("2026-08-23 08:03:00")
    assert len(ecrivain.lire()) == 1


def test_H_bis_passage_ok_vers_refus_est_une_mise_a_jour(ecrivain):
    """Changer de statut sur la meme cle met a jour, ne duplique pas."""
    produit = _produits("15min")[0]
    ecrivain.ecrire([_ok(produit, INSTANT_15MIN, 12.5)])
    rapport = ecrivain.ecrire(
        [_refus(produit, INSTANT_15MIN, "erreur_prediction", "incident technique")]
    )
    assert rapport.mises_a_jour == 1
    table = ecrivain.lire()
    assert len(table) == 1
    assert table.iloc[0]["prediction"] is None
    assert table.iloc[0]["statut"] == "erreur_prediction"


# ----------------------------------------------------------------------
# J — hors perimetre
# ----------------------------------------------------------------------


def test_J_hors_perimetre_ne_cree_aucune_ligne(ecrivain):
    """Aucune prevision ML n'est fabriquee pour un produit hors perimetre."""
    hors = ResultatPrevision(
        produit="produit hors perimetre",
        instant=INSTANT_15MIN,
        prediction=None,
        strategie_code=None,
        maille=None,  # pas de maille : le moteur ne l'a jamais servi
        statut="hors_perimetre",
        message="produit non servi (Classe 3)",
    )
    rapport = ecrivain.ecrire([hors])

    assert rapport.lignes_recues == 1
    assert rapport.ecrites == 0
    assert rapport.ignorees_hors_maille == 1
    assert rapport.produits_ignores == ["produit hors perimetre"]
    assert ecrivain.lire().empty


def test_J_bis_maille_jour_non_transformee_en_15min(ecrivain):
    """Une regle de Classe 2 (maille `jour`) est ECRITE, mais a son propre grain.

    Le comportement a change en P9-1 : la maille `jour` etait auparavant ecartee
    faute de contrainte SQL l'autorisant. Ce que le test defendait vraiment —
    « aucun faux creneau 1..96 » — reste vrai et reste verifie ici.
    """
    entrees = charger_registre()
    regle = next(e for e in entrees.values() if e.maille == "jour" and e.est_servi)
    resultat = ResultatPrevision(
        produit=regle.produit,
        instant=pd.Timestamp("2026-08-23"),
        prediction=42.0,
        strategie_code=regle.strategie_code,
        maille="jour",
        statut="ok",
    )
    rapport = ecrivain.ecrire([resultat])

    assert rapport.ignorees_hors_maille == 0
    assert rapport.inserees == 1

    table = ecrivain.lire()
    assert len(table) == 1
    ligne = table.iloc[0]
    assert ligne["niveau_agregation"] == "jour"
    assert ligne["date_plage"] == pd.Timestamp("2026-08-23")
    assert ligne["prediction"] == 42.0
    # Le grain jour ne designe AUCUN creneau : les trois colonnes de forme
    # restent NULL plutot que de porter un slot invente.
    assert pd.isna(ligne["plage_horaire_id"])
    assert pd.isna(ligne["heure_debut"])
    assert pd.isna(ligne["heure_fin"])


def test_J_ter_niveau_hors_perimetre_impossible_en_base(base, vers_id):
    """`hors_perimetre` est un STATUT, jamais une valeur de `niveau_agregation`."""
    with pytest.raises(ContrainteViolee, match="niveau"):
        base.fusionner(
            (
                _dt.date(2026, 8, 23),
                33,
                _dt.datetime(2026, 8, 23, 8, 0),
                _dt.datetime(2026, 8, 23, 8, 15),
                "hors_perimetre",
                1,
                None,
                "hors_perimetre",
                "non servi",
            )
        )


# ----------------------------------------------------------------------
# K — aucune feature stockee
# ----------------------------------------------------------------------


def test_K_aucune_feature_dans_la_table(ecrivain):
    """La table ne porte AUCUNE feature ni colonne metier inutile au ML."""
    produit = _produits("15min")[0]
    ecrivain.ecrire([_ok(produit, INSTANT_15MIN, 12.5)])
    colonnes = set(ecrivain.lire().columns)

    interdites = {
        "lag_1",
        "lag_96",
        "lag_672",
        "rolling_mean96",
        "ect_4",
        "pay_id",
        "region_id",
        "ville_id",
        "secteur_id",
        "montant_total",
    }
    assert colonnes & interdites == set()
    assert colonnes == {"prediction_id", *COLONNES_PREDICTIONS} | {
        "date_creation",
        "date_derniere_maj",
    }


def test_K_bis_ddl_ne_declare_aucune_feature():
    """Controle sur le fichier DDL lui-meme, pas seulement sur la lecture."""
    from pathlib import Path

    racine = Path(__file__).resolve().parents[1]
    ddl = (racine / "database" / "sql" / "05_create_monitoring_predictions.sql").read_text(
        encoding="utf-8"
    )
    # Les noms apparaissent dans le commentaire d'en-tete (qui les INTERDIT
    # explicitement) : on controle donc la partie declarative seulement.
    declaration = ddl.split("CREATE TABLE", 1)[1]
    corps = "\n".join(
        ligne for ligne in declaration.splitlines() if not ligne.strip().startswith(("--", "*", "/*"))
    )
    for interdite in ("lag_", "rolling_", "ect_", "pay_id", "montant_total", "region_id"):
        assert interdite not in corps


# ----------------------------------------------------------------------
# L — bout en bout
# ----------------------------------------------------------------------

JOURS = 60
DEBUT = pd.Timestamp("2025-03-03")  # un lundi
FIN = DEBUT + pd.Timedelta(days=JOURS - 1, hours=10)


def _bloc(produits: list[str], niveau: str, fin: pd.Timestamp) -> pd.DataFrame:
    """Table SQL synthetique, calquee sur la fixture P8-3.

    Les comptages sont tires d'une loi de Poisson de graine fixe : ils sont
    reproductibles et n'ont AUCUNE valeur metier. Ce test verifie une
    PERSISTANCE, jamais une performance.
    """
    pas = PAS_PAR_NIVEAU[niveau]
    alea = np.random.default_rng(20260823)
    referentiel = charger_referentiel_produits()
    vers = dict(
        zip(referentiel["produit"].astype(str), referentiel["produit_id"].astype(int))
    )
    instants = pd.date_range(DEBUT, fin, freq=pas, inclusive="left")
    morceaux = []
    for nom in produits:
        heure = instants.hour
        intensite = np.where((heure >= 8) & (heure < 20), 8.0, 0.5)
        if niveau == "heure":
            intensite = intensite * 4
        morceaux.append(
            pd.DataFrame(
                {
                    "date_plage": instants.normalize(),
                    "plage_horaire_id": ((instants - instants.normalize()) // pas).astype(
                        "Int64"
                    )
                    + 1,
                    "heure_debut": instants,
                    "heure_fin": instants + pas,
                    "niveau_agregation": niveau,
                    "produit_id": vers[nom],
                    "nb_transactions": alea.poisson(intensite),
                    "date_creation": instants + pas,
                    "date_derniere_maj": instants + pas,
                }
            )
        )
    return pd.concat(morceaux, ignore_index=True)


@pytest.fixture(scope="module")
def monitoring() -> pd.DataFrame:
    table = pd.concat(
        [
            _bloc(_produits("15min"), "15min", FIN),
            _bloc(_produits("heure"), "heure", FIN.floor("h")),
        ],
        ignore_index=True,
    )
    return table[list(COLONNES_SOURCE)].reset_index(drop=True)


def test_L_bout_en_bout_monitoring_vers_predictions(monitoring, vers_id):
    """monitoring -> ordonnanceur -> predicteur -> ResultatPrevision -> SQL.

    Aux DEUX mailles, en une seule traversee, sans raccourci : la table lue est
    au format de `monitoring_activite_produits`, et la table ecrite est
    `monitoring_predictions`.
    """
    base = BasePredictionsMemoire()
    ecrivain = EcrivainPredictions(fabrique_connexion=base.fabrique_connexion())
    ordonnanceur = Ordonnanceur(SourceMemoire(monitoring), Predicteur())

    rapport_ordo = ordonnanceur.executer()
    assert rapport_ordo.a_declenche

    rapport_ecriture = persister_rapport(rapport_ordo, ecrivain, vers_id)
    assert rapport_ecriture.ecrites > 0
    assert rapport_ecriture.inserees == rapport_ecriture.ecrites

    table = ecrivain.lire()
    # Les deux mailles ont bien produit des lignes.
    assert set(table["niveau_agregation"]) == {"15min", "heure"}

    # La valeur SQL est celle du moteur, resultat par resultat.
    attendus = {
        (
            vers_id[r.produit],
            r.maille,
            pd.Timestamp(r.instant).normalize(),
        ): r
        for r in rapport_ordo.resultats
        if r.maille in {"15min", "heure"}
    }
    assert len(table) == len(attendus)
    for ligne in table.itertuples(index=False):
        resultat = attendus[
            (ligne.produit_id, ligne.niveau_agregation, ligne.date_plage)
        ]
        assert ligne.statut == resultat.statut
        if resultat.prediction is None:
            assert ligne.prediction is None
        else:
            assert ligne.prediction == resultat.prediction

    # Les bornes correspondent a l'instant cible de chaque maille.
    for niveau in ("15min", "heure"):
        cible = rapport_ordo.pour(niveau).instant_cible
        vue = table[table["niveau_agregation"] == niveau]
        assert (vue["heure_debut"] == cible).all()
        assert (vue["heure_fin"] == cible + PAS_PAR_NIVEAU[niveau]).all()


def test_L_bis_rejouer_la_salve_ne_duplique_rien(monitoring, vers_id):
    """L'idempotence de P8-3 et celle de P8-4 ne se contredisent pas.

    L'ordonnanceur refuse de reservir la maille (JournalMailles) ; meme en le
    forcant a reproduire le lot, la table ne double pas. Les deux mecanismes
    portent la MEME cle, projetee produit par produit.
    """
    base = BasePredictionsMemoire()
    ecrivain = EcrivainPredictions(fabrique_connexion=base.fabrique_connexion())
    ordonnanceur = Ordonnanceur(SourceMemoire(monitoring), Predicteur())

    rapport_ordo = ordonnanceur.executer()
    premier = persister_rapport(rapport_ordo, ecrivain, vers_id)
    apres_premier = len(ecrivain.lire())

    # Le meme lot, reecrit trois fois.
    for _ in range(3):
        rejeu = persister_rapport(rapport_ordo, ecrivain, vers_id)
        assert rejeu.inserees == 0
        assert rejeu.mises_a_jour == 0
    assert len(ecrivain.lire()) == apres_premier == premier.inserees

    # Et l'ordonnanceur, lui, ne redeclenche pas la maille.
    assert not ordonnanceur.executer().a_declenche


def test_L_ter_jointure_reel_prevision(monitoring, vers_id):
    """La jointure du dashboard fonctionne sur les 4 colonnes annoncees."""
    base = BasePredictionsMemoire()
    ecrivain = EcrivainPredictions(fabrique_connexion=base.fabrique_connexion())
    ordonnanceur = Ordonnanceur(SourceMemoire(monitoring), Predicteur())
    persister_rapport(ordonnanceur.executer(), ecrivain, vers_id)

    previsions = ecrivain.lire()
    cles = ["produit_id", "niveau_agregation", "date_plage", "plage_horaire_id"]
    reel = monitoring[cles + ["nb_transactions"]].copy()
    reel["date_plage"] = pd.to_datetime(reel["date_plage"])
    reel["plage_horaire_id"] = reel["plage_horaire_id"].astype(int)

    jointure = previsions.merge(reel, on=cles, how="left")
    assert len(jointure) == len(previsions)
    # Les mailles predites sont a t+1 : le reel n'existe pas encore pour elles,
    # et c'est bien la preuve que la prevision porte sur le FUTUR observable.
    assert jointure["nb_transactions"].isna().all()

    # La jointure retrouve en revanche le reel du creneau PRECEDENT.
    precedent = previsions.copy()
    for niveau in ("15min", "heure"):
        masque = precedent["niveau_agregation"] == niveau
        precedent.loc[masque, "plage_horaire_id"] -= 1
    retro = precedent.merge(reel, on=cles, how="inner")
    assert len(retro) == len(previsions)
    assert retro["nb_transactions"].notna().all()
