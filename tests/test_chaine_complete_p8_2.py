"""Chaine complete P8-2 : transactions -> batch -> adaptateur -> predicteur.

    raw_transactions -> simulateur -> batch -> monitoring_activite_produits
        -> adaptateur SQL (P8-1B) -> preparer_historique -> features -> Predicteur

Le point demontre ici n'est pas la qualite des previsions — elle a ete etablie
et gelee bien avant — mais le fait que le moteur consomme SANS MODIFICATION ce
que la nouvelle couche amont produit. Le moteur ignore que la simulation
existe : il recoit une table au format du contrat P5-A, et rien d'autre.

Les quatre categories du plan sont couvertes :
    A. produit ML 15min       -> une prevision
    B. produit ML heure       -> une prevision
    C. produit Classe 2 jour  -> servi par une regle gelee, pas par la table ML
    D. produit hors perimetre -> AUCUNE prevision, statut explicite

Aucun modele n'est reentraine et aucun artefact n'est reecrit : les modeles
sont lus tels qu'ils ont ete geles.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.adaptateur_sql import adapter_source_sql
from src.data.batch_agregation import AgregateurBatch, Batch
from src.data.monitoring_memoire import EcrivainMemoire
from src.data.source_transactions import SourceMemoire, SourceSimulee
from src.inference.predictor import Predicteur
from src.inference.types import DemandePrevision
from src.models.routage import charger_registre

P_15MIN = "versement propre "
P_HEURE = "resiliation"
P_JOUR = "Retour Cash Express"
P_HORS = "Extourne "

#: Profondeur d'historique fabriquee. Elle est dictee par la contrainte la
#: PLUS exigeante des trois voies : la regle gelee MM56 demande 56 jours pleins
#: avant de rendre une valeur. Une fenetre plus courte ferait repondre
#: `historique_insuffisant`, ce qui testerait le garde-fou et non le chainage.
JOURS = 70
DEBUT = pd.Timestamp("2025-01-01")


@pytest.fixture(scope="module")
def monitoring() -> pd.DataFrame:
    """Table monitoring produite par le batch, a partir de transactions simulees.

    Les transactions sont SYNTHETIQUES : ce test verifie un chainage, pas une
    performance. Aucune metrique ne doit en etre tiree.
    """
    generateur = np.random.default_rng(20825)
    lignes: list[tuple[pd.Timestamp, str]] = []

    for jour in range(JOURS):
        base = DEBUT + pd.Timedelta(days=jour)
        # Produit 15 min : quelques transactions par heure ouvree.
        for heure in range(8, 20):
            for _ in range(int(generateur.integers(1, 5))):
                minute = int(generateur.integers(0, 60))
                lignes.append((base + pd.Timedelta(hours=heure, minutes=minute), P_15MIN))
        # Produit horaire : plus rare.
        for heure in (9, 14, 17):
            lignes.append((base + pd.Timedelta(hours=heure, minutes=30), P_HEURE))
        # Produit Classe 2 et produit hors perimetre : quelques-uns par jour.
        for _ in range(int(generateur.integers(1, 4))):
            lignes.append((base + pd.Timedelta(hours=11), P_JOUR))
        lignes.append((base + pd.Timedelta(hours=15), P_HORS))

    lignes.sort(key=lambda couple: couple[0])
    transactions = pd.DataFrame(
        {
            "_row_id": range(1, len(lignes) + 1),
            "MN_date_op": [instant for instant, _ in lignes],
            "Libelle_service_B3G": [produit for _, produit in lignes],
        }
    )

    source = SourceMemoire(transactions)
    simulee = SourceSimulee(source, temps_simule=DEBUT)
    ecrivain = EcrivainMemoire()
    batch = Batch(simulee, AgregateurBatch(), ecrivain, flux="e2e")

    # Simulation au pas horaire : le pas de 2 minutes est demontre ailleurs
    # (test_batch_agregation_p8_2), et 40 jours a ce pas seraient inutilement
    # lents pour ce que ce test verifie.
    fin = DEBUT + pd.Timedelta(days=JOURS)
    for instant in pd.date_range(DEBUT + pd.Timedelta(hours=1), fin, freq="1h"):
        simulee.avancer_a(instant)
        batch.executer(instant)

    return ecrivain.snapshot()


def test_batch_produit_les_quatre_categories(monitoring):
    """Les quatre categories cohabitent dans la table, chacune a sa maille."""
    par_niveau = monitoring.groupby("niveau_agregation")["produit_id"].nunique()

    assert par_niveau["15min"] == 1
    assert par_niveau["heure"] == 1
    # Classe 2 et hors perimetre partagent la maille jour.
    assert par_niveau["jour"] == 2

    # Les lignes 'jour' n'ont AUCUN creneau : la journee n'est pas eclatee.
    jour = monitoring[monitoring["niveau_agregation"] == "jour"]
    assert jour["plage_horaire_id"].isna().all()
    assert jour["heure_debut"].isna().all()
    assert len(jour) == 2 * JOURS  # deux produits x JOURS jours


def test_adaptateur_consomme_la_sortie_du_batch(monitoring):
    """L'adaptateur de P8-1B lit la table sans aucune adaptation supplementaire."""
    table_15, rapport_15 = adapter_source_sql(monitoring, niveau="15min")
    table_h, _ = adapter_source_sql(monitoring, niveau="heure")

    assert list(table_15.columns) == ["produit", "slot_start", "nbre_transaction"]
    assert table_15["produit"].unique().tolist() == [P_15MIN.strip()]
    assert table_h["produit"].unique().tolist() == [P_HEURE.strip()]
    # Les lignes 'jour' sont vues et validees, mais ecartees du service ML.
    assert rapport_15.lignes_jour_ignorees == 2 * JOURS


@pytest.fixture(scope="module")
def predicteur(monitoring) -> Predicteur:
    """Predicteur alimente par la table issue du batch, et par elle seule."""
    table_15, _ = adapter_source_sql(monitoring, niveau="15min")
    table_h, _ = adapter_source_sql(monitoring, niveau="heure")

    # Historique journalier des regles de Classe 2, reconstruit depuis les
    # lignes 'jour' de la meme table : c'est bien la sortie du batch qui sert
    # les trois voies du moteur.
    jour = monitoring[monitoring["niveau_agregation"] == "jour"].copy()
    registre = charger_registre()
    noms = {
        entree.produit: entree.produit for entree in registre.values()
    }  # identite : le libelle est deja la cle
    from src.data.referentiel_produits import charger_referentiel_produits

    referentiel = charger_referentiel_produits()
    libelle_par_id = dict(
        zip(referentiel["produit_id"].astype(int), referentiel["produit"].astype(str))
    )
    historique = pd.DataFrame(
        {
            "produit": jour["produit_id"].map(libelle_par_id).map(noms),
            "date": jour["date_plage"],
            "nb_transactions": jour["nb_transactions"].astype(int),
        }
    )

    return Predicteur(
        tables_agregees={"15min": table_15, "heure": table_h},
        historique=historique,
    )


def _demande(produit: str, instant: str) -> DemandePrevision:
    return DemandePrevision(produit=produit, instant=pd.Timestamp(instant))


#: Dernier instant couvert par la simulation. Le batch a ete battu jusqu'a
#: cet instant inclus, donc le dernier creneau OBSERVE se termine ici.
FIN = DEBUT + pd.Timedelta(days=JOURS)


def _creneau_a_prevoir(table: pd.DataFrame, produit: str, pas: pd.Timedelta):
    """Premier creneau NON observe : c'est celui que le moteur doit prevoir.

    Deux garde-fous se referment ici en meme temps, et il faut satisfaire les
    deux a la fois :

    - la fraicheur (P6) refuse un creneau en retard sur l'historique ;
    - l'anti-fuite refuse un creneau dont la grille connaitrait deja la valeur.

    Il ne reste donc qu'une seule cible legitime : le creneau qui suit
    immediatement le dernier observe. On la lit dans la donnee plutot que de la
    deviner.
    """
    lignes = table[table["produit"] == produit]
    return pd.Timestamp(lignes["slot_start"].max()) + pas


def test_A_produit_ml_15min_sert_une_prevision(predicteur, monitoring):
    """Categorie A : produit ML 15 min, servi par LightGBM."""
    table, _ = adapter_source_sql(monitoring, niveau="15min")
    cible = _creneau_a_prevoir(table, P_15MIN.strip(), pd.Timedelta(minutes=15))
    resultat = predicteur.predire(_demande(P_15MIN.strip(), cible))

    assert resultat.statut == "ok", resultat.message
    assert resultat.prediction is not None
    assert resultat.prediction >= 0
    assert predicteur.branche_de(P_15MIN.strip()) == "modele_15min"


def test_B_produit_ml_heure_sert_une_prevision(predicteur, monitoring):
    """Categorie B : produit ML horaire, servi par le second modele."""
    table, _ = adapter_source_sql(monitoring, niveau="heure")
    cible = _creneau_a_prevoir(table, P_HEURE, pd.Timedelta(hours=1))
    resultat = predicteur.predire(_demande(P_HEURE, cible))

    assert resultat.statut == "ok", resultat.message
    assert resultat.prediction is not None
    assert resultat.prediction >= 0


def test_C_produit_classe2_sert_une_regle(predicteur):
    """Categorie C : produit 'jour', servi par une regle gelee, pas par le ML."""
    resultat = predicteur.predire(_demande(P_JOUR, FIN))

    assert resultat.statut == "ok", resultat.message
    assert resultat.prediction is not None
    # La voie est bien la regle : aucun modele LightGBM n'est implique.
    assert predicteur.branche_de(P_JOUR) == "regle_mm56"
    assert charger_registre()[P_JOUR].strategie_code == "mm56"


def test_D_produit_hors_perimetre_ne_recoit_aucune_prevision(predicteur):
    """Categorie D : hors perimetre, AUCUNE prevision — pas meme un zero.

    C'est la propriete que la maille de stockage 'jour' ne doit pas eroder :
    le produit a une activite observee dans la table de monitoring, et
    pourtant le moteur refuse de le prevoir.
    """
    resultat = predicteur.predire(_demande(P_HORS.strip(), FIN))

    assert resultat.statut == "hors_perimetre"
    # None, et surtout pas 0.0 : un zero serait une prevision consommable.
    assert resultat.prediction is None


def test_D_bis_activite_observee_malgre_le_hors_perimetre(monitoring):
    """Le produit hors perimetre a bien une activite observee dans la table.

    Sans ce controle, le test precedent passerait aussi pour un produit
    simplement absent de la table.
    """
    from src.data.referentiel_produits import charger_referentiel_produits

    referentiel = charger_referentiel_produits()
    identifiant = dict(
        zip(referentiel["produit"].astype(str), referentiel["produit_id"].astype(int))
    )[P_HORS.strip()]

    lignes = monitoring[monitoring["produit_id"] == identifiant]
    assert len(lignes) == JOURS
    assert int(lignes["nb_transactions"].sum()) == JOURS


def test_moteur_ignore_la_simulation(predicteur):
    """Le predicteur n'expose aucune notion de simulation ni de watermark."""
    interdits = [
        nom
        for nom in dir(predicteur)
        if any(
            marqueur in nom.lower()
            for marqueur in ("simul", "watermark", "batch_agreg")
        )
    ]
    assert interdits == []
