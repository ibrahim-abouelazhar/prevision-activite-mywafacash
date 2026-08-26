"""Tests du referentiel versionne des anomalies (P5-C2).

Couvre le chargement, sa validation, le masquage par produit et par periode, la
distinction historique / cible future, et l'equivalence avec le mecanisme
d'entrainement actuel sur donnees reelles.

Aucun modele, aucune feature scientifique, aucun test final scelle n'est touche.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import yaml

from src.data.aggregation import appliquer_masque_anomalies as masque_entrainement
from src.data.anomalies import (
    CHEMIN_DEFAUT,
    STATUTS_ACTIFS_DEFAUT,
    appliquer_masque_anomalies,
    charger_anomalies,
)

RACINE = Path(__file__).resolve().parents[1]
CHEMIN_REFERENTIEL = RACINE / CHEMIN_DEFAUT
CHEMIN_CONFIG = RACINE / "config" / "config.yaml"
CHEMIN_PANEL = RACINE / "data" / "processed" / "panel_15min.parquet"

ENTETE = "type,date_debut,slot_debut,date_fin,slot_fin,produit,statut,motif\n"


def _ecrire(tmp_path: Path, corps: str, entete: str = ENTETE) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    chemin = tmp_path / "anomalies.csv"
    chemin.write_text("# commentaire ignore\n" + entete + corps, encoding="utf-8")
    return chemin


@pytest.fixture(scope="module")
def referentiel() -> pd.DataFrame:
    return charger_anomalies(CHEMIN_REFERENTIEL)


@pytest.fixture(scope="module")
def periodes_config() -> list[dict]:
    config = yaml.safe_load(CHEMIN_CONFIG.read_text(encoding="utf-8"))
    return config["anomalies"]["periodes_suspectes"]


@pytest.fixture
def panel() -> pd.DataFrame:
    """Petit panel synthetique : 2 produits x 2 jours x 4 creneaux."""
    lignes = [
        {"produit": produit, "date": pd.Timestamp(date), "slot": slot, "nb_transactions": valeur}
        for produit in ("retrait", "versement")
        for date, valeur in (("2025-02-23", 10), ("2025-02-24", 20))
        for slot in (8, 9, 12, 13)
    ]
    table = pd.DataFrame(lignes)
    table["nb_transactions"] = table["nb_transactions"].astype("Int32")
    table["montant_total"] = 100.0
    return table


# --- 1. chargement valide -------------------------------------------------


def test_chargement_valide(referentiel: pd.DataFrame) -> None:
    assert len(referentiel) == 58
    assert set(referentiel["statut"]) == {"confirme", "provisoire"}
    assert referentiel["date_debut"].dtype == "datetime64[ns]"
    assert referentiel["slot_debut"].dtype.kind == "i"


def test_referentiel_couvre_les_40_periodes(referentiel: pd.DataFrame) -> None:
    """40 periodes config = 4 changements d'heure + 36 incidents.

    Ne pas confondre avec le decompte en LIGNES du CSV (une ligne = un couple
    periode x produit) : 4 confirmes et 54 provisoires.
    """
    periodes = referentiel.groupby(["type", "date_debut", "slot_debut", "slot_fin"]).ngroup()
    assert periodes.nunique() == 40

    par_type = referentiel.drop_duplicates(
        ["type", "date_debut", "slot_debut", "slot_fin"]
    )["type"].value_counts()
    assert par_type["changement_heure"] == 4
    assert par_type["incident_plateforme"] == 15
    assert par_type["incident_produit"] == 21

    confirmes = referentiel[referentiel["statut"] == "confirme"]
    assert set(confirmes["type"]) == {"changement_heure"}


# --- 2 a 5. validations ---------------------------------------------------


def test_colonne_obligatoire_absente(tmp_path: Path) -> None:
    entete = "type,date_debut,slot_debut,date_fin,slot_fin,produit\n"  # statut absent
    chemin = _ecrire(tmp_path, "changement_heure,2025-02-23,9,2025-02-23,12,*\n", entete)
    with pytest.raises(KeyError, match="statut"):
        charger_anomalies(chemin)


def test_date_invalide(tmp_path: Path) -> None:
    chemin = _ecrire(tmp_path, "changement_heure,2025-13-45,9,2025-02-23,12,*,confirme,x\n")
    with pytest.raises(ValueError, match="dates illisibles"):
        charger_anomalies(chemin)


def test_date_fin_avant_date_debut(tmp_path: Path) -> None:
    chemin = _ecrire(tmp_path, "changement_heure,2025-02-23,9,2025-02-20,12,*,confirme,x\n")
    with pytest.raises(ValueError, match="date_fin < date_debut"):
        charger_anomalies(chemin)


def test_slot_fin_avant_slot_debut(tmp_path: Path) -> None:
    chemin = _ecrire(tmp_path, "changement_heure,2025-02-23,12,2025-02-23,9,*,confirme,x\n")
    with pytest.raises(ValueError, match="slot_fin < slot_debut"):
        charger_anomalies(chemin)


def test_slot_hors_plage(tmp_path: Path) -> None:
    chemin = _ecrire(tmp_path, "changement_heure,2025-02-23,9,2025-02-23,120,*,confirme,x\n")
    with pytest.raises(ValueError, match="hors de la plage"):
        charger_anomalies(chemin)


def test_statut_inconnu(tmp_path: Path) -> None:
    chemin = _ecrire(tmp_path, "changement_heure,2025-02-23,9,2025-02-23,12,*,peut_etre,x\n")
    with pytest.raises(ValueError, match="statut"):
        charger_anomalies(chemin)


def test_type_inconnu(tmp_path: Path) -> None:
    chemin = _ecrire(tmp_path, "meteo,2025-02-23,9,2025-02-23,12,*,confirme,x\n")
    with pytest.raises(ValueError, match="type"):
        charger_anomalies(chemin)


def test_doublon_strict(tmp_path: Path) -> None:
    ligne = "changement_heure,2025-02-23,9,2025-02-23,12,*,confirme,x\n"
    chemin = _ecrire(tmp_path, ligne * 2)
    with pytest.raises(ValueError, match="dupliquees"):
        charger_anomalies(chemin)


def test_referentiel_absent(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        charger_anomalies(tmp_path / "inexistant.csv")


# --- 6 a 9. comportement du masque ---------------------------------------


def test_anomalie_confirmee_masquee_et_hors_periode_inchange(panel: pd.DataFrame) -> None:
    ref = pd.DataFrame(
        [
            {
                "type": "changement_heure",
                "date_debut": pd.Timestamp("2025-02-23"),
                "slot_debut": 9,
                "date_fin": pd.Timestamp("2025-02-23"),
                "slot_fin": 12,
                "produit": "*",
                "statut": "confirme",
            }
        ]
    )
    sortie = appliquer_masque_anomalies(panel, ref)

    dans = (sortie["date"] == "2025-02-23") & sortie["slot"].between(9, 12)
    assert sortie.loc[dans, "nb_transactions"].isna().all()
    assert sortie.loc[dans, "donnee_suspecte"].all()

    # hors periode : ni la valeur ni le drapeau ne bougent
    assert sortie.loc[~dans, "nb_transactions"].notna().all()
    assert not sortie.loc[~dans, "donnee_suspecte"].any()
    assert sortie.loc[~dans, "nb_transactions"].tolist() == panel.loc[~dans, "nb_transactions"].tolist()


def test_masque_cible_un_seul_produit(panel: pd.DataFrame) -> None:
    ref = pd.DataFrame(
        [
            {
                "type": "incident_produit",
                "date_debut": pd.Timestamp("2025-02-23"),
                "slot_debut": 9,
                "date_fin": pd.Timestamp("2025-02-23"),
                "slot_fin": 12,
                "produit": "retrait",
                "statut": "confirme",
            }
        ]
    )
    sortie = appliquer_masque_anomalies(panel, ref)
    masques = sortie[sortie["nb_transactions"].isna()]
    assert set(masques["produit"]) == {"retrait"}
    assert len(masques) == 2  # slots 9 et 12


def test_masque_global_etoile_touche_tous_les_produits(panel: pd.DataFrame) -> None:
    ref = pd.DataFrame(
        [
            {
                "type": "changement_heure",
                "date_debut": pd.Timestamp("2025-02-23"),
                "slot_debut": 9,
                "date_fin": pd.Timestamp("2025-02-23"),
                "slot_fin": 12,
                "produit": "*",
                "statut": "confirme",
            }
        ]
    )
    sortie = appliquer_masque_anomalies(panel, ref)
    masques = sortie[sortie["nb_transactions"].isna()]
    assert set(masques["produit"]) == {"retrait", "versement"}


# --- 10 et 11. statuts ----------------------------------------------------


def test_incident_provisoire_non_masque_par_defaut(panel: pd.DataFrame) -> None:
    ref = pd.DataFrame(
        [
            {
                "type": "incident_plateforme",
                "date_debut": pd.Timestamp("2025-02-23"),
                "slot_debut": 9,
                "date_fin": pd.Timestamp("2025-02-23"),
                "slot_fin": 12,
                "produit": "*",
                "statut": "provisoire",
            }
        ]
    )
    assert STATUTS_ACTIFS_DEFAUT == frozenset({"confirme"})
    sortie = appliquer_masque_anomalies(panel, ref)
    assert sortie["nb_transactions"].notna().all()
    assert not sortie["donnee_suspecte"].any()


def test_provisoire_activable_explicitement(panel: pd.DataFrame) -> None:
    ref = pd.DataFrame(
        [
            {
                "type": "incident_plateforme",
                "date_debut": pd.Timestamp("2025-02-23"),
                "slot_debut": 9,
                "date_fin": pd.Timestamp("2025-02-23"),
                "slot_fin": 12,
                "produit": "*",
                "statut": "provisoire",
            }
        ]
    )
    sortie = appliquer_masque_anomalies(panel, ref, statuts_actifs={"confirme", "provisoire"})
    assert int(sortie["nb_transactions"].isna().sum()) == 4


def test_statut_actif_inconnu_rejete(panel: pd.DataFrame, referentiel: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="statuts_actifs"):
        appliquer_masque_anomalies(panel, referentiel, statuts_actifs={"peut_etre"})


# --- 12 et 13. invariants structurels ------------------------------------


def test_aucune_ligne_supprimee_et_seule_la_cible_change(
    panel: pd.DataFrame, referentiel: pd.DataFrame
) -> None:
    sortie = appliquer_masque_anomalies(
        panel, referentiel, statuts_actifs={"confirme", "provisoire"}
    )
    assert len(sortie) == len(panel)
    assert sortie.index.equals(panel.index)
    for colonne in ("produit", "date", "slot", "montant_total"):
        assert sortie[colonne].equals(panel[colonne])
    assert str(sortie["nb_transactions"].dtype) == "Int32"


# --- 14. historique vs cible future ---------------------------------------


def test_ligne_future_ni_supprimee_ni_marquee(panel: pd.DataFrame) -> None:
    """Une ligne de prevision (cible deja NA) traverse le masque intacte."""
    futur = pd.DataFrame(
        [
            {
                "produit": "retrait",
                "date": pd.Timestamp("2026-02-15"),
                "slot": slot,
                "nb_transactions": pd.NA,
                "montant_total": float("nan"),
            }
            for slot in (9, 12)
        ]
    )
    futur["nb_transactions"] = futur["nb_transactions"].astype("Int32")
    complet = pd.concat([panel, futur], ignore_index=True)

    ref = pd.DataFrame(
        [
            {
                "type": "changement_heure",
                "date_debut": pd.Timestamp("2026-02-15"),
                "slot_debut": 9,
                "date_fin": pd.Timestamp("2026-02-15"),
                "slot_fin": 12,
                "produit": "*",
                "statut": "confirme",
            }
        ]
    )
    sortie = appliquer_masque_anomalies(complet, ref)

    assert len(sortie) == len(complet)  # rien n'est supprime
    lignes_futures = sortie["date"] == pd.Timestamp("2026-02-15")
    assert int(lignes_futures.sum()) == 2
    assert sortie.loc[lignes_futures, "nb_transactions"].isna().all()
    # la cible future n'est PAS requalifiee en anomalie historique
    assert not sortie.loc[lignes_futures, "donnee_suspecte"].any()
    # et l'historique du meme panel reste, lui, intact
    assert sortie.loc[~lignes_futures, "nb_transactions"].notna().all()


# --- 15. determinisme -----------------------------------------------------


def test_chargement_deterministe(tmp_path: Path) -> None:
    lignes = [
        "incident_produit,2026-01-16,48,2026-01-16,62,retrait,provisoire,b\n",
        "changement_heure,2025-02-23,9,2025-02-23,12,*,confirme,a\n",
    ]
    trie = charger_anomalies(_ecrire(tmp_path / "a", "".join(lignes)))
    inverse = charger_anomalies(_ecrire(tmp_path / "b", "".join(reversed(lignes))))
    pd.testing.assert_frame_equal(trie, inverse)


def test_masque_insensible_a_l_ordre_des_lignes(
    panel: pd.DataFrame, referentiel: pd.DataFrame
) -> None:
    melange = panel.sample(frac=1.0, random_state=0)
    attendu = appliquer_masque_anomalies(
        panel, referentiel, statuts_actifs={"confirme", "provisoire"}
    )
    obtenu = appliquer_masque_anomalies(
        melange, referentiel, statuts_actifs={"confirme", "provisoire"}
    )
    pd.testing.assert_frame_equal(obtenu.sort_index(), attendu)


# --- 16. equivalence avec le mecanisme d'entrainement --------------------


def test_referentiel_reproduit_la_config_sans_perte_ni_invention(
    referentiel: pd.DataFrame, periodes_config: list[dict]
) -> None:
    depuis_config = {
        (entree["date"], int(entree["slot_debut"]), int(entree["slot_fin"]), produit)
        for entree in periodes_config
        for produit in entree["produits"]
    }
    depuis_csv = {
        (
            ligne.date_debut.strftime("%Y-%m-%d"),
            ligne.slot_debut,
            ligne.slot_fin,
            ligne.produit,
        )
        for ligne in referentiel.itertuples()
    }
    assert depuis_csv == depuis_config, (
        f"perdues={sorted(depuis_config - depuis_csv)} "
        f"inventees={sorted(depuis_csv - depuis_config)}"
    )


@pytest.mark.skipif(not CHEMIN_PANEL.exists(), reason="panel reel absent")
def test_equivalence_avec_le_masque_d_entrainement_sur_donnees_reelles(
    referentiel: pd.DataFrame, periodes_config: list[dict]
) -> None:
    """Meme periode -> meme observation masquee, sur les 2,53 M lignes du panel."""
    panel_reel = pd.read_parquet(CHEMIN_PANEL)

    ancien = masque_entrainement(panel_reel, periodes_config, produits=None)
    nouveau = appliquer_masque_anomalies(
        panel_reel, referentiel, statuts_actifs={"confirme", "provisoire"}
    )

    pd.testing.assert_series_equal(
        ancien["nb_transactions"].isna(),
        nouveau["nb_transactions"].isna(),
        check_names=False,
    )
    pd.testing.assert_series_equal(
        ancien["donnee_suspecte"], nouveau["donnee_suspecte"], check_names=False
    )
    assert len(nouveau) == len(panel_reel)


@pytest.mark.skipif(not CHEMIN_PANEL.exists(), reason="panel reel absent")
def test_changements_d_heure_masques_par_defaut_sur_donnees_reelles(
    referentiel: pd.DataFrame,
) -> None:
    """Par defaut, seuls les 4 changements d'heure agissent : 4 dates x 4 slots x N produits."""
    panel_reel = pd.read_parquet(CHEMIN_PANEL)
    sortie = appliquer_masque_anomalies(panel_reel, referentiel)

    attendu = 4 * 4 * panel_reel["produit"].nunique()
    assert int(sortie["nb_transactions"].isna().sum()) == attendu

    dates_bascule = {"2025-02-23", "2025-04-06", "2026-02-15", "2026-03-22"}
    masquees = sortie.loc[sortie["nb_transactions"].isna()]
    assert set(masquees["date"].dt.strftime("%Y-%m-%d")) == dates_bascule
    assert set(masquees["slot"]) == {9, 10, 11, 12}
