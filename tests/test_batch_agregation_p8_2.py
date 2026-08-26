"""Tests du batch d'agregation et de la simulation (etape P8-2).

Couvre les 20 controles exiges par le plan P8-2, dans l'ordre :

  1-2   mapping des 46 produits, produit inconnu
  3-6   slot 15min, slot heure, maille jour, hors perimetre
  7-8   montant negatif, deux lignes de meme MN_ref_op
  9-11  idempotence, batch incremental, batch rejoue
  12-13 changement de periode, changement de jour
  14-15 parite pandas, absence de double comptage
  16-17 date_creation, date_derniere_maj
  18-19 simulation de quelques heures, de plusieurs jours
  20    compatibilite avec l'adaptateur SQL de P8-1B

Tout s'execute EN MEMOIRE : aucune instance SQL Server n'est requise. Les
proprietes verifiees sont celles de la logique d'agregation, qui est la meme en
local et en production. La validation contre la vraie base est faite a part par
`scripts/valider_p8_2.py`.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.data.adaptateur_sql import adapter_source_sql
from src.data.batch_agregation import (
    AgregateurBatch,
    Batch,
    BatchInvalide,
    construire_mapping_produits,
)
from src.data.monitoring_memoire import EcrivainMemoire
from src.data.referentiel_produits import N_PRODUITS
from src.data.source_transactions import SourceMemoire, SourceSimulee

# Un produit representatif de chaque categorie. Les libelles portent leurs
# espaces finaux d'origine quand la source en a (colonne brute).
P_15MIN = "versement propre "  # lgbm_15min
P_HEURE = "resiliation"  # lgbm_heure
P_JOUR = "Retour Cash Express"  # Classe 2, mm56
P_HORS = "Extourne "  # hors perimetre


def transactions(paires: list[tuple[str, str]], depart: int = 1) -> pd.DataFrame:
    """Fabrique un lot ``[(instant, libelle), ...]`` avec des _row_id croissants."""
    return pd.DataFrame(
        {
            "_row_id": range(depart, depart + len(paires)),
            "MN_date_op": pd.to_datetime([i for i, _ in paires]),
            "Libelle_service_B3G": [libelle for _, libelle in paires],
        }
    )


def monter(tx: pd.DataFrame, flux: str = "test"):
    """Source + ecrivain + batch prets a l'emploi."""
    source = SourceMemoire(tx)
    ecrivain = EcrivainMemoire()
    return source, ecrivain, Batch(source, AgregateurBatch(), ecrivain, flux=flux)


@pytest.fixture(scope="module")
def agregateur() -> AgregateurBatch:
    return AgregateurBatch()


# --------------------------------------------------------------------------
# 1-2. Mapping produit
# --------------------------------------------------------------------------


def test_01_mapping_des_46_produits():
    """Les 46 produits du referentiel recoivent un id et une maille."""
    ids, niveaux = construire_mapping_produits()

    assert len(ids) == N_PRODUITS
    assert sorted(ids.values()) == list(range(1, N_PRODUITS + 1))
    # Aucun libelle sans maille, et aucune maille inventee.
    assert set(ids) <= set(niveaux)
    assert set(niveaux.values()) <= {"15min", "heure", "jour"}

    # La repartition vient du registre de routage : 13 ML 15min, 5 ML heure,
    # 3 Classe 2 jour + 25 hors perimetre stockes au jour.
    repartition = pd.Series(niveaux).value_counts().to_dict()
    assert repartition == {"jour": 28, "15min": 13, "heure": 5}


def test_02_produit_inconnu_refuse(agregateur):
    """Un libelle absent du referentiel est REFUSE, jamais absorbe."""
    tx = transactions([("2025-01-01 00:05", "Produit Qui N Existe Pas")])
    with pytest.raises(BatchInvalide, match="produit source inconnu"):
        agregateur.agreger(tx)


def test_02b_espaces_finaux_rapproches(agregateur):
    """Les libelles a espace final rejoignent le referentiel nettoye."""
    tx = transactions(
        [("2025-01-01 00:05", P_HORS), ("2025-01-01 00:06", "Extourne")]
    )
    agregat = agregateur.agreger(tx)
    # 'Extourne ' et 'Extourne' sont le MEME produit : une seule ligne, 2 tx.
    assert len(agregat) == 1
    assert int(agregat["nb_transactions"].iloc[0]) == 2


# --------------------------------------------------------------------------
# 3-6. Conventions de maille
# --------------------------------------------------------------------------


def test_03_slot_15min(agregateur):
    """plage_horaire_id est 1-indexe : 00:00 -> 1, 00:15 -> 2, 23:45 -> 96."""
    tx = transactions(
        [
            ("2025-01-01 00:00:00", P_15MIN),
            ("2025-01-01 00:14:59", P_15MIN),
            ("2025-01-01 00:15:00", P_15MIN),
            ("2025-01-01 23:45:00", P_15MIN),
        ]
    )
    agregat = agregateur.agreger(tx).sort_values("plage_horaire_id")

    assert agregat["niveau_agregation"].unique().tolist() == ["15min"]
    assert agregat["plage_horaire_id"].tolist() == [1, 2, 96]
    assert agregat["nb_transactions"].tolist() == [2, 1, 1]
    # heure_debut / heure_fin CONFIRMENT la cle.
    premiere = agregat.iloc[0]
    assert premiere["heure_debut"] == pd.Timestamp("2025-01-01 00:00")
    assert premiere["heure_fin"] == pd.Timestamp("2025-01-01 00:15")


def test_04_slot_heure(agregateur):
    """A la maille heure, plage_horaire_id va de 1 a 24."""
    tx = transactions(
        [
            ("2025-01-01 00:30", P_HEURE),
            ("2025-01-01 05:10", P_HEURE),
            ("2025-01-01 05:59", P_HEURE),
            ("2025-01-01 23:00", P_HEURE),
        ]
    )
    agregat = agregateur.agreger(tx).sort_values("plage_horaire_id")

    assert agregat["niveau_agregation"].unique().tolist() == ["heure"]
    assert agregat["plage_horaire_id"].tolist() == [1, 6, 24]
    assert agregat["nb_transactions"].tolist() == [1, 2, 1]
    ligne = agregat[agregat["plage_horaire_id"] == 6].iloc[0]
    assert ligne["heure_debut"] == pd.Timestamp("2025-01-01 05:00")
    assert ligne["heure_fin"] == pd.Timestamp("2025-01-01 06:00")


def test_05_maille_jour_une_seule_ligne(agregateur):
    """Un produit 'jour' donne UNE ligne par jour, jamais 96 creneaux."""
    tx = transactions(
        [(f"2025-01-01 {h:02d}:30", P_JOUR) for h in range(0, 24, 3)]
    )
    agregat = agregateur.agreger(tx)

    assert len(agregat) == 1
    ligne = agregat.iloc[0]
    assert ligne["niveau_agregation"] == "jour"
    assert int(ligne["nb_transactions"]) == 8
    # La journee n'est pas eclatee : les trois colonnes de creneau sont NULL.
    assert pd.isna(ligne["plage_horaire_id"])
    assert pd.isna(ligne["heure_debut"])
    assert pd.isna(ligne["heure_fin"])


def test_06_hors_perimetre_stocke_au_jour(agregateur):
    """Un produit hors perimetre est stocke au jour, sans devenir un produit ML."""
    tx = transactions(
        [("2025-01-01 08:00", P_HORS), ("2025-01-01 14:00", P_HORS)]
    )
    agregat = agregateur.agreger(tx)

    assert len(agregat) == 1
    assert agregat["niveau_agregation"].iloc[0] == "jour"
    assert pd.isna(agregat["plage_horaire_id"].iloc[0])

    # Et le registre continue de le declarer hors perimetre : la maille de
    # stockage ne l'a pas promu.
    from src.models.routage import charger_registre

    assert charger_registre()[P_HORS.strip()].statut == "hors_perimetre"


def test_06b_aucun_creneau_15min_pour_un_produit_jour(agregateur):
    """Aucune ligne 15min/heure ne peut naitre d'un produit 'jour'."""
    tx = transactions(
        [("2025-01-01 08:00", P_JOUR), ("2025-01-01 08:05", P_HORS)]
    )
    agregat = agregateur.agreger(tx)
    assert set(agregat["niveau_agregation"]) == {"jour"}


# --------------------------------------------------------------------------
# 7-8. Fidelite a la source
# --------------------------------------------------------------------------


def test_07_montant_negatif_compte_quand_meme(agregateur):
    """Un montant negatif ne retire aucune ligne : le batch ne le lit meme pas."""
    tx = transactions([("2025-01-01 00:05", P_15MIN), ("2025-01-01 00:06", P_15MIN)])
    tx["MN_montant_source_M"] = [-7.00, 120.50]

    agregat = agregateur.agreger(tx)
    assert int(agregat["nb_transactions"].sum()) == 2


def test_08_meme_ref_op_compte_deux_fois(agregateur):
    """Deux transactions de meme MN_ref_op sont DEUX transactions."""
    tx = transactions([("2025-01-01 00:05", P_15MIN), ("2025-01-01 00:06", P_15MIN)])
    # Reference identique : les deux jambes d'une meme operation, ou une
    # operation et son extourne. Ce ne sont pas des doublons.
    tx["MN_ref_op"] = ["REF00000000000000000001"] * 2

    agregat = agregateur.agreger(tx)
    assert len(agregat) == 1
    assert int(agregat["nb_transactions"].iloc[0]) == 2


# --------------------------------------------------------------------------
# 9-11. Idempotence
# --------------------------------------------------------------------------


def test_09_idempotence_rejeu_immediat():
    """Rejouer le meme batch ne change RIEN, ni la mesure ni les metadonnees."""
    tx = transactions(
        [("2025-01-01 00:01", P_15MIN), ("2025-01-01 00:04", P_15MIN)]
    )
    _, ecrivain, batch = monter(tx)

    batch.executer(pd.Timestamp("2025-01-01 00:10"))
    avant = ecrivain.snapshot().copy()

    # Rejeu a la meme borne : le watermark l'a deja atteinte.
    ecrivain.horloge = pd.Timestamp("2026-12-31")
    rapport = batch.executer(pd.Timestamp("2025-01-01 00:10"))

    assert rapport.transactions_lues == 0
    pd.testing.assert_frame_equal(avant, ecrivain.snapshot())


def test_09b_idempotence_retraitement_complet():
    """Retraiter TOUTE la fenetre depuis zero reproduit le meme etat."""
    tx = transactions(
        [
            ("2025-01-01 00:01", P_15MIN),
            ("2025-01-01 00:04", P_HEURE),
            ("2025-01-01 00:11", P_JOUR),
            ("2025-01-01 00:20", P_HORS),
        ]
    )
    _, ecrivain, batch = monter(tx)

    batch.executer(pd.Timestamp("2025-01-01 01:00"))
    avant = ecrivain.snapshot().copy()

    # Watermark efface : le batch relit tout et recalcule tout.
    ecrivain.reinitialiser_etat("test")
    ecrivain.horloge = pd.Timestamp("2026-12-31")
    batch.executer(pd.Timestamp("2025-01-01 01:00"))

    apres = ecrivain.snapshot()
    # Meme mesure ET meme date_derniere_maj : le recalcul a reecrit des valeurs
    # identiques, donc l'ecrivain n'a rien touche.
    pd.testing.assert_frame_equal(avant, apres)


def test_09c_rejeu_pas_a_pas_meme_mesure_maj_reecrite():
    """Un rejeu PAS A PAS rend la meme mesure, mais reecrit date_derniere_maj.

    Distinction importante, et facile a confondre avec un defaut. Rejouer la
    simulation minute par minute refait les memes ecritures intermediaires : le
    creneau passe a nouveau par 1, puis 2, puis 3. Chacune est un vrai
    changement de valeur AU MOMENT ou elle a lieu, et `date_derniere_maj` le
    consigne fidelement.

    Ce qui doit etre identique est l'ETAT FINAL de la mesure — et il l'est.
    Exiger en plus que la metadonnee ne bouge pas reviendrait a exiger que la
    base mente sur la date de sa derniere ecriture.
    """
    tx = transactions(
        [
            ("2025-01-01 00:01", P_15MIN),
            ("2025-01-01 00:04", P_15MIN),
            ("2025-01-01 00:11", P_15MIN),
        ]
    )
    source = SourceMemoire(tx)
    ecrivain = EcrivainMemoire()
    batch = Batch(source, AgregateurBatch(), ecrivain, flux="rejeu")

    pas = pd.date_range("2025-01-01 00:02", "2025-01-01 00:20", freq="2min")
    for instant in pas:
        batch.executer(instant)
    avant = ecrivain.snapshot().copy()

    # Rejeu pas a pas, horloge d'ecriture avancee pour rendre tout ecart visible.
    ecrivain.reinitialiser_etat("rejeu")
    ecrivain.horloge = pd.Timestamp("2026-12-31")
    for instant in pas:
        batch.executer(instant)
    apres = ecrivain.snapshot()

    # La mesure et la naissance des lignes sont intactes...
    assert apres["nb_transactions"].tolist() == avant["nb_transactions"].tolist()
    assert apres["date_creation"].tolist() == avant["date_creation"].tolist()
    assert len(apres) == len(avant)
    # ... et aucune transaction n'a ete comptee deux fois.
    assert int(apres["nb_transactions"].sum()) == len(tx)


def test_10_batch_incremental_accumule_dans_la_meme_ligne():
    """Trois batchs alimentent progressivement UNE ligne : 1 puis 2 puis 3.

    C'est l'exemple de la section 10 du plan : trois transactions du meme
    creneau 00:00-00:15 arrivent dans trois batchs successifs.
    """
    tx = transactions(
        [
            ("2025-01-01 00:01", P_15MIN),
            ("2025-01-01 00:04", P_15MIN),
            ("2025-01-01 00:11", P_15MIN),
        ]
    )
    _, ecrivain, batch = monter(tx)

    attendus = [1, 2, 3]
    for instant, attendu in zip(["00:02", "00:06", "00:12"], attendus):
        batch.executer(pd.Timestamp(f"2025-01-01 {instant}"))
        table = ecrivain.snapshot()
        # UNE seule ligne, dont la valeur monte : pas trois lignes.
        assert len(table) == 1
        assert int(table["nb_transactions"].iloc[0]) == attendu


def test_11_batch_rejoue_ne_double_pas():
    """Batch A, puis B avec du nouveau, puis B rejoue : aucun double comptage."""
    tx = transactions(
        [
            ("2025-01-01 00:01", P_15MIN),
            ("2025-01-01 00:04", P_15MIN),
            ("2025-01-01 00:20", P_15MIN),
        ]
    )
    _, ecrivain, batch = monter(tx)

    batch.executer(pd.Timestamp("2025-01-01 00:10"))  # batch A
    assert ecrivain.snapshot()["nb_transactions"].tolist() == [2]

    batch.executer(pd.Timestamp("2025-01-01 00:30"))  # batch B
    apres_b = ecrivain.snapshot().copy()
    assert apres_b["nb_transactions"].tolist() == [2, 1]

    rapport = batch.executer(pd.Timestamp("2025-01-01 00:30"))  # B rejoue
    assert rapport.transactions_lues == 0
    pd.testing.assert_frame_equal(apres_b, ecrivain.snapshot())


# --------------------------------------------------------------------------
# 12-13. Transitions
# --------------------------------------------------------------------------


def test_12_changement_de_periode():
    """Une transaction a cheval sur deux creneaux cree deux lignes distinctes."""
    tx = transactions(
        [("2025-01-01 00:14:59", P_15MIN), ("2025-01-01 00:15:00", P_15MIN)]
    )
    _, ecrivain, batch = monter(tx)
    batch.executer(pd.Timestamp("2025-01-01 00:20"))

    table = ecrivain.snapshot()
    assert table["plage_horaire_id"].tolist() == [1, 2]
    assert table["nb_transactions"].tolist() == [1, 1]


def test_13_changement_de_jour():
    """Le passage de minuit ouvre une nouvelle date_plage, sans melange."""
    tx = transactions(
        [
            ("2025-01-01 23:59:00", P_15MIN),
            ("2025-01-02 00:00:00", P_15MIN),
            ("2025-01-01 23:00:00", P_JOUR),
            ("2025-01-02 01:00:00", P_JOUR),
        ]
    )
    _, ecrivain, batch = monter(tx)
    batch.executer(pd.Timestamp("2025-01-02 01:00"))

    table = ecrivain.snapshot()
    quinze = table[table["niveau_agregation"] == "15min"]
    assert quinze["plage_horaire_id"].tolist() == [96, 1]
    assert sorted(quinze["date_plage"].dt.strftime("%Y-%m-%d")) == [
        "2025-01-01",
        "2025-01-02",
    ]

    # Le produit 'jour' a bien DEUX lignes, une par jour.
    jour = table[table["niveau_agregation"] == "jour"]
    assert len(jour) == 2
    assert jour["nb_transactions"].tolist() == [1, 1]


# --------------------------------------------------------------------------
# 14-15. Parite et non double comptage
# --------------------------------------------------------------------------


def _reference_pandas(tx: pd.DataFrame, agregateur: AgregateurBatch) -> pd.DataFrame:
    """Comptage INDEPENDANT, ecrit sans reutiliser la logique du batch."""
    table = tx.copy()
    table["produit"] = table["Libelle_service_B3G"].str.strip()
    table["instant"] = pd.to_datetime(table["MN_date_op"])
    table["niveau"] = table["produit"].map(agregateur.niveaux)
    table["produit_id"] = table["produit"].map(agregateur.ids)

    debuts = []
    for niveau, instant in zip(table["niveau"], table["instant"]):
        if niveau == "jour":
            debuts.append(instant.normalize())
        elif niveau == "heure":
            debuts.append(instant.floor("1h"))
        else:
            debuts.append(instant.floor("15min"))
    table["debut"] = debuts

    return (
        table.groupby(["niveau", "produit_id", "debut"])
        .size()
        .reset_index(name="nb")
        .sort_values(["niveau", "produit_id", "debut"])
        .reset_index(drop=True)
    )


def test_14_parite_pandas(agregateur):
    """Le batch rend exactement le comptage d'un calcul pandas independant."""
    import numpy as np

    generateur = np.random.default_rng(20802)
    libelles = [P_15MIN, P_HEURE, P_JOUR, P_HORS]
    instants = pd.Timestamp("2025-03-10") + pd.to_timedelta(
        generateur.integers(0, 3 * 24 * 3600, size=2000), unit="s"
    )
    tx = transactions(
        [
            (instant.strftime("%Y-%m-%d %H:%M:%S"), libelles[i % len(libelles)])
            for i, instant in enumerate(sorted(instants))
        ]
    )

    _, ecrivain, batch = monter(tx)
    batch.executer(pd.Timestamp("2025-03-14"))

    obtenu = (
        ecrivain.snapshot()
        .assign(
            debut=lambda t: t["heure_debut"].fillna(t["date_plage"]),
            niveau=lambda t: t["niveau_agregation"],
            nb=lambda t: t["nb_transactions"],
        )[["niveau", "produit_id", "debut", "nb"]]
        .sort_values(["niveau", "produit_id", "debut"])
        .reset_index(drop=True)
    )
    attendu = _reference_pandas(tx, agregateur)

    pd.testing.assert_frame_equal(obtenu, attendu, check_dtype=False)
    # Aucune transaction perdue ni inventee.
    assert int(obtenu["nb"].sum()) == len(tx)


def test_15_aucun_double_comptage_en_simulation():
    """Sur une simulation pas a pas, le total final egale le nombre de transactions."""
    tx = transactions(
        [
            (f"2025-01-01 {h:02d}:{m:02d}:00", P_15MIN)
            for h in range(3)
            for m in range(0, 60, 7)
        ]
    )
    source = SourceMemoire(tx)
    simulee = SourceSimulee(source, temps_simule=pd.Timestamp("2025-01-01 00:00"))
    ecrivain = EcrivainMemoire()
    batch = Batch(simulee, AgregateurBatch(), ecrivain, flux="sim")

    for instant in pd.date_range("2025-01-01 00:02", "2025-01-01 03:00", freq="2min"):
        simulee.avancer_a(instant)
        batch.executer(instant)

    assert int(ecrivain.snapshot()["nb_transactions"].sum()) == len(tx)


# --------------------------------------------------------------------------
# 16-17. Metadonnees d'alimentation
# --------------------------------------------------------------------------


def test_16_date_creation_jamais_reecrite():
    """date_creation date la naissance de la ligne et ne bouge plus."""
    tx = transactions(
        [("2025-01-01 00:01", P_15MIN), ("2025-01-01 00:05", P_15MIN)]
    )
    _, ecrivain, batch = monter(tx)

    ecrivain.horloge = pd.Timestamp("2026-01-01 10:00")
    batch.executer(pd.Timestamp("2025-01-01 00:02"))
    creation = ecrivain.snapshot()["date_creation"].iloc[0]

    # Second batch : la MEME ligne est mise a jour (1 -> 2).
    ecrivain.horloge = pd.Timestamp("2026-01-01 11:00")
    batch.executer(pd.Timestamp("2025-01-01 00:06"))

    table = ecrivain.snapshot()
    assert len(table) == 1
    assert int(table["nb_transactions"].iloc[0]) == 2
    assert table["date_creation"].iloc[0] == creation  # inchangee


def test_17_date_derniere_maj_suit_les_vrais_changements():
    """date_derniere_maj bouge quand la valeur change, et SEULEMENT alors."""
    tx = transactions(
        [("2025-01-01 00:01", P_15MIN), ("2025-01-01 00:05", P_15MIN)]
    )
    _, ecrivain, batch = monter(tx)

    ecrivain.horloge = pd.Timestamp("2026-01-01 10:00")
    batch.executer(pd.Timestamp("2025-01-01 00:02"))
    maj_initiale = ecrivain.snapshot()["date_derniere_maj"].iloc[0]

    # Changement reel : la valeur passe de 1 a 2.
    ecrivain.horloge = pd.Timestamp("2026-01-01 11:00")
    batch.executer(pd.Timestamp("2025-01-01 00:06"))
    maj_apres_changement = ecrivain.snapshot()["date_derniere_maj"].iloc[0]
    assert maj_apres_changement > maj_initiale

    # Batch sans changement de valeur : la metadonnee ne bouge PAS. Sans cela,
    # un rejeu serait invisible dans la mesure mais visible dans la base.
    ecrivain.horloge = pd.Timestamp("2026-01-01 12:00")
    batch.executer(pd.Timestamp("2025-01-01 00:10"))
    assert ecrivain.snapshot()["date_derniere_maj"].iloc[0] == maj_apres_changement


# --------------------------------------------------------------------------
# 18-19. Simulation
# --------------------------------------------------------------------------


def test_18_simulation_de_quelques_heures():
    """Le temps simule masque le futur : a T, rien apres T n'est compte."""
    tx = transactions(
        [
            ("2025-01-01 00:05", P_15MIN),
            ("2025-01-01 01:05", P_15MIN),
            ("2025-01-01 02:05", P_15MIN),
        ]
    )
    source = SourceMemoire(tx)
    simulee = SourceSimulee(source, temps_simule=pd.Timestamp("2025-01-01 00:00"))
    ecrivain = EcrivainMemoire()
    batch = Batch(simulee, AgregateurBatch(), ecrivain, flux="sim")

    for instant, attendu in [
        ("2025-01-01 00:30", 1),
        ("2025-01-01 01:30", 2),
        ("2025-01-01 02:30", 3),
    ]:
        simulee.avancer_a(pd.Timestamp(instant))
        batch.executer(pd.Timestamp(instant))
        assert int(ecrivain.snapshot()["nb_transactions"].sum()) == attendu


def test_18b_temps_simule_ne_recule_pas():
    """Faire reculer l'horloge simulee est une erreur, pas un rejeu."""
    source = SourceMemoire(transactions([("2025-01-01 00:05", P_15MIN)]))
    simulee = SourceSimulee(source, temps_simule=pd.Timestamp("2025-01-01 02:00"))
    with pytest.raises(ValueError, match="recul"):
        simulee.avancer_a(pd.Timestamp("2025-01-01 01:00"))


def test_19_simulation_de_plusieurs_jours():
    """Trois jours au pas de 2 minutes : chaque jour recoit ses propres lignes."""
    paires = []
    for jour in range(1, 4):
        for heure in (0, 6, 12, 18, 23):
            paires.append((f"2025-01-{jour:02d} {heure:02d}:30:00", P_15MIN))
            paires.append((f"2025-01-{jour:02d} {heure:02d}:45:00", P_JOUR))
    tx = transactions(paires)

    source = SourceMemoire(tx)
    simulee = SourceSimulee(source, temps_simule=pd.Timestamp("2025-01-01 00:00"))
    ecrivain = EcrivainMemoire()
    batch = Batch(simulee, AgregateurBatch(), ecrivain, flux="sim")

    instants = pd.date_range("2025-01-01 00:02", "2025-01-04 00:00", freq="30min")
    for instant in instants:
        simulee.avancer_a(instant)
        batch.executer(instant)

    table = ecrivain.snapshot()

    # Le batch compte ce qui s'est produit jusqu'au dernier instant SIMULE, et
    # rien au-dela : une transaction posterieure au dernier pas n'est pas encore
    # « arrivee ». C'est la propriete de causalite du temps simule, pas une
    # perte de donnee — le pas suivant la compterait.
    attendu = int((tx["MN_date_op"] <= instants.max()).sum())
    assert int(table["nb_transactions"].sum()) == attendu

    # Le produit 'jour' a exactement une ligne par jour, pas une par creneau.
    jour = table[table["niveau_agregation"] == "jour"]
    assert len(jour) == 3
    assert jour["date_plage"].dt.day.tolist() == [1, 2, 3]
    # Les deux premiers jours sont complets ; le troisieme s'arrete au dernier
    # pas simule, qui precede sa derniere transaction.
    assert jour["nb_transactions"].tolist() == [5, 5, 4]


# --------------------------------------------------------------------------
# 20. Compatibilite avec l'adaptateur P8-1B
# --------------------------------------------------------------------------


def test_20_sortie_consommable_par_adaptateur_sql():
    """Ce que le batch ecrit, l'adaptateur de P8-1B sait le lire."""
    paires = []
    for jour in (1, 2):
        for creneau in range(0, 96, 4):
            heure, minute = divmod(creneau * 15, 60)
            paires.append((f"2025-01-{jour:02d} {heure:02d}:{minute:02d}:30", P_15MIN))
        paires.append((f"2025-01-{jour:02d} 10:00:00", P_HORS))
    tx = transactions(paires)

    _, ecrivain, batch = monter(tx)
    batch.executer(pd.Timestamp("2025-01-03"))

    # La table telle qu'ecrite, complete de ses metadonnees : c'est exactement
    # la forme de COLONNES_SOURCE attendue par l'adaptateur.
    table, rapport = adapter_source_sql(ecrivain.snapshot(), niveau="15min")

    assert list(table.columns) == ["produit", "slot_start", "nbre_transaction"]
    assert table["produit"].unique().tolist() == [P_15MIN.strip()]
    assert int(table["nbre_transaction"].sum()) == 48
    # Les lignes 'jour' du produit hors perimetre ont ete vues, validees dans
    # leur forme, et ecartees du service ML.
    assert rapport.lignes_jour_ignorees == 2
