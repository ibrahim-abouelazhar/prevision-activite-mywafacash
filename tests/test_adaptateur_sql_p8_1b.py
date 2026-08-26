"""Validation de la couche d'alimentation SQL simulee (etape P8-1B).

Trois familles de tests, dans cet ordre d'importance croissante :

1. REFERENTIEL — les 46 identifiants projet sont bien 46, uniques, dans 1..46,
   et couvrent exactement le registre de routage ;
2. VALIDATIONS — chacun des cas A..Z du plan P8-1B est soit accepte, soit
   refuse avec un motif, jamais absorbe en silence ;
3. BOUT EN BOUT et PARITE — le chemin complet
   `fixture SQL -> adaptateur -> preparer_historique -> features -> LightGBM`
   rend une prevision, et cette prevision est IDENTIQUE a celle obtenue depuis
   l'historique existant du projet quand les donnees sont les memes.

Aucun instant utilise ici n'atteint le test final scelle (2026-05-18).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.adaptateur_sql import (
    COLONNES_SOURCE,
    RapportAdaptation,
    adapter_source_sql,
)
from src.data.fixture_sql import (
    MARQUEUR_SIMULATION,
    fixture_depuis_panel,
    fixture_synthetique,
)
from src.data.referentiel_produits import (
    N_PRODUITS,
    charger_referentiel_produits,
    mapping_id_vers_produit,
    valider_referentiel,
    verifier_coherence_registre,
)
from src.inference.exceptions import DonneesInvalides
from src.inference.predictor import Predicteur
from src.inference.types import DemandePrevision
from src.models.routage import charger_registre

#: Memes reperes que `tests/test_inference_e2e_p6.py`, anterieurs au test scelle.
INSTANT_15MIN = pd.Timestamp("2026-05-04 10:15")
INSTANT_HEURE = pd.Timestamp("2026-05-04 10:00")
PRODUIT_15MIN = "versement propre"
PRODUIT_HEURE = "distribution cash express"
PRODUIT_HORS_PERIMETRE = "CTM"
PRODUIT_JOUR = "Retour Cash Express"

#: 90 jours = profondeur recommandee du contrat (`HISTORIQUE_ML`), bien au-dela
#: des 28 jours contractuels.
PROFONDEUR = pd.Timedelta(days=90)


@pytest.fixture(scope="module")
def referentiel() -> pd.DataFrame:
    return charger_referentiel_produits()


@pytest.fixture(scope="module")
def registre():
    return charger_registre()


@pytest.fixture(scope="module")
def source_15min() -> pd.DataFrame:
    """Fixture REELLE re-encodee : 90 jours, un produit servi a 15 min."""
    return fixture_depuis_panel(
        [PRODUIT_15MIN], INSTANT_15MIN - PROFONDEUR, INSTANT_15MIN, "15min"
    )


@pytest.fixture(scope="module")
def source_heure() -> pd.DataFrame:
    return fixture_depuis_panel(
        [PRODUIT_HEURE], INSTANT_HEURE - PROFONDEUR, INSTANT_HEURE, "heure"
    )


@pytest.fixture(scope="module")
def source_synthetique() -> pd.DataFrame:
    """Source fabriquee : trois mailles, dont un produit hors perimetre."""
    return fixture_synthetique(
        produits_15min=[PRODUIT_15MIN, PRODUIT_HORS_PERIMETRE],
        produits_heure=[PRODUIT_HEURE],
        produits_jour=[PRODUIT_JOUR],
        debut=pd.Timestamp("2026-02-01"),
        n_jours=90,
    )


def _muter(source: pd.DataFrame, **valeurs) -> pd.DataFrame:
    """Copie de la source avec une ou plusieurs cellules alterees en ligne 0."""
    copie = source.copy()
    for colonne, valeur in valeurs.items():
        copie.loc[0, colonne] = valeur
    return copie


# ---------------------------------------------------------------------------
# 1. Referentiel des 46 produits (controles C, D, E, F du plan)
# ---------------------------------------------------------------------------


def test_referentiel_compte_exactement_46_produits(referentiel):
    assert len(referentiel) == N_PRODUITS


def test_referentiel_identifiants_uniques_et_dans_les_bornes(referentiel):
    ids = referentiel["produit_id"]
    assert ids.is_unique
    assert ids.min() == 1 and ids.max() == N_PRODUITS
    assert sorted(ids.tolist()) == list(range(1, N_PRODUITS + 1))


def test_referentiel_libelles_uniques(referentiel):
    assert referentiel["produit"].is_unique


def test_referentiel_correspond_exactement_au_registre(referentiel, registre):
    """Ni perte, ni produit supplementaire : la jointure est totale."""
    assert set(referentiel["produit"]) == set(registre)
    verifier_coherence_registre(referentiel)


def test_referentiel_conserve_les_libelles_au_caractere_pres(referentiel, registre):
    """Aucun accent normalise, aucune faute historique corrigee."""
    for nom in referentiel["produit"]:
        assert nom in registre, f"libelle altere : {nom!r}"


def test_referentiel_ordre_reproductible(referentiel):
    """L'ordre retenu est le tri lexicographique, verifiable a la relecture."""
    assert referentiel["produit"].tolist() == sorted(referentiel["produit"].tolist())


# C. produit_id doublonne dans le referentiel
def test_referentiel_refuse_un_identifiant_duplique(referentiel):
    casse = referentiel.copy()
    casse.loc[1, "produit_id"] = casse.loc[0, "produit_id"]
    with pytest.raises(DonneesInvalides, match="duplique"):
        valider_referentiel(casse)


# D. produit_id hors 1..46
def test_referentiel_refuse_un_identifiant_hors_bornes(referentiel):
    casse = referentiel.copy()
    casse.loc[0, "produit_id"] = 99
    with pytest.raises(DonneesInvalides, match="hors 1..46"):
        valider_referentiel(casse)


# E. produit absent du mapping / F. mauvais libelle
def test_referentiel_refuse_un_libelle_qui_ne_route_pas(referentiel):
    casse = referentiel.copy()
    casse.loc[0, "produit"] = "Produit Inexistant"
    with pytest.raises(DonneesInvalides, match="inconnus du registre"):
        verifier_coherence_registre(casse)


def test_referentiel_refuse_une_cardinalite_differente(referentiel):
    with pytest.raises(DonneesInvalides, match="45 lignes"):
        valider_referentiel(referentiel.iloc[:-1])


# ---------------------------------------------------------------------------
# 2. Forme de la fixture
# ---------------------------------------------------------------------------


def test_fixture_est_marquee_simulation(source_synthetique, source_15min):
    """Une donnee simulee doit se declarer comme telle."""
    assert source_synthetique.attrs["origine"] == MARQUEUR_SIMULATION
    assert source_15min.attrs["origine"] == MARQUEUR_SIMULATION


def test_fixture_porte_les_colonnes_de_la_table_sql(source_synthetique):
    assert list(source_synthetique.columns) == list(COLONNES_SOURCE)


def test_fixture_ne_porte_pas_les_colonnes_hors_contrat_ml(source_synthetique):
    """pay_id, region_id, ville_id, secteur_id, montant_total restent dehors."""
    for colonne in ("pay_id", "region_id", "ville_id", "secteur_id", "montant_total"):
        assert colonne not in source_synthetique.columns


def test_fixture_couvre_les_trois_mailles(source_synthetique):
    assert set(source_synthetique["niveau_agregation"]) == {"15min", "heure", "jour"}


def test_fixture_offre_la_profondeur_contractuelle(source_15min):
    """90 jours charges : au-dela des 28 jours contractuels du contrat ML."""
    couverture = (
        source_15min["date_plage"].max() - source_15min["date_plage"].min()
    ).days
    assert couverture >= 28
    assert couverture >= 85


def test_fixture_contient_de_vrais_zeros(source_synthetique):
    quinze = source_synthetique[source_synthetique["niveau_agregation"] == "15min"]
    assert (quinze["nb_transactions"] == 0).any()


# ---------------------------------------------------------------------------
# 3. Validations de l'adaptateur (cas A..Z du plan)
# ---------------------------------------------------------------------------


# A. produit_id valide / G. maille 15min valide
def test_adaptateur_rend_le_contrat_attendu(source_15min):
    table, rapport = adapter_source_sql(source_15min, "15min")
    assert list(table.columns) == ["produit", "slot_start", "nbre_transaction"]
    assert isinstance(rapport, RapportAdaptation)
    assert rapport.lignes_sorties == len(source_15min)


def test_adaptateur_traduit_le_nom_de_la_mesure_une_seule_fois(source_15min):
    """`nb_transactions` (SQL) devient `nbre_transaction` (contrat P5-A)."""
    table, _ = adapter_source_sql(source_15min, "15min")
    assert "nbre_transaction" in table.columns
    assert "nb_transactions" not in table.columns


def test_adaptateur_type_la_cible_en_entier_nullable(source_15min):
    """Int32 : le seul type qui porte a la fois les entiers et pd.NA."""
    table, _ = adapter_source_sql(source_15min, "15min")
    assert str(table["nbre_transaction"].dtype) == "Int32"


def test_adaptateur_applique_la_convention_de_slot_1_indexe(referentiel):
    """plage_horaire_id = 1 -> 00:00 ; 41 -> 10:00 ; 96 -> 23:45."""
    mapping = mapping_id_vers_produit(referentiel)
    ident = next(k for k, v in mapping.items() if v == PRODUIT_15MIN)
    jour = pd.Timestamp("2026-03-02")
    source = pd.DataFrame(
        {
            "date_plage": [jour, jour, jour],
            "plage_horaire_id": [1, 41, 96],
            "heure_debut": [jour, jour + pd.Timedelta(hours=10), jour + pd.Timedelta(hours=23, minutes=45)],
            "heure_fin": [
                jour + pd.Timedelta(minutes=15),
                jour + pd.Timedelta(hours=10, minutes=15),
                jour + pd.Timedelta(days=1),
            ],
            "niveau_agregation": "15min",
            "produit_id": ident,
            "nb_transactions": [1, 2, 3],
            "date_creation": jour + pd.Timedelta(days=1),
            "date_derniere_maj": jour + pd.Timedelta(days=1),
        }
    )
    table, _ = adapter_source_sql(source, "15min")
    assert table["slot_start"].tolist() == [
        jour,
        jour + pd.Timedelta(hours=10),
        jour + pd.Timedelta(hours=23, minutes=45),
    ]


# I. maille heure valide
def test_adaptateur_applique_la_convention_horaire(source_heure):
    table, _ = adapter_source_sql(source_heure, "heure")
    assert (table["slot_start"].dt.minute == 0).all()
    assert (table["slot_start"] == table["slot_start"].dt.floor("h")).all()


# B. produit_id inconnu
def test_adaptateur_refuse_un_produit_id_inconnu(source_15min):
    casse = _muter(source_15min, produit_id=999)
    with pytest.raises(DonneesInvalides, match="absent du referentiel"):
        adapter_source_sql(casse, "15min")


# H. slot 15min hors 1..96
@pytest.mark.parametrize("mauvais", [0, 97, -1])
def test_adaptateur_refuse_un_slot_15min_hors_bornes(source_15min, mauvais):
    casse = _muter(source_15min, plage_horaire_id=mauvais)
    with pytest.raises(DonneesInvalides, match="hors 1..96"):
        adapter_source_sql(casse, "15min")


# J. slot heure hors 1..24
@pytest.mark.parametrize("mauvais", [0, 25])
def test_adaptateur_refuse_un_slot_horaire_hors_bornes(source_heure, mauvais):
    casse = _muter(source_heure, plage_horaire_id=mauvais)
    with pytest.raises(DonneesInvalides, match="hors 1..24"):
        adapter_source_sql(casse, "heure")


# K, L, M. maille jour avec slot / heure_debut / heure_fin non NULL -> refus
@pytest.mark.parametrize(
    ("colonne", "valeur"),
    [
        ("plage_horaire_id", 41),
        ("heure_debut", pd.Timestamp("2026-02-01 10:00")),
        ("heure_fin", pd.Timestamp("2026-02-01 11:00")),
    ],
)
def test_adaptateur_refuse_une_ligne_jour_renseignee(
    source_synthetique, colonne, valeur
):
    casse = source_synthetique.copy()
    ligne = casse.index[casse["niveau_agregation"] == "jour"][0]
    casse.loc[ligne, colonne] = valeur
    with pytest.raises(DonneesInvalides, match="doit etre NULL"):
        adapter_source_sql(casse, "15min")


# N. 15min avec heure_fin incorrecte
def test_adaptateur_refuse_une_borne_de_fin_15min_incoherente(source_15min):
    casse = source_15min.copy()
    casse.loc[0, "heure_fin"] = casse.loc[0, "heure_fin"] + pd.Timedelta(minutes=5)
    with pytest.raises(DonneesInvalides, match="heure_fin incoherente"):
        adapter_source_sql(casse, "15min")


def test_adaptateur_refuse_une_borne_de_debut_incoherente(source_15min):
    """heure_debut est un CONTROLE de slot_start, pas une seconde source."""
    casse = source_15min.copy()
    casse.loc[0, "heure_debut"] = casse.loc[0, "heure_debut"] + pd.Timedelta(minutes=15)
    with pytest.raises(DonneesInvalides, match="heure_debut incoherente"):
        adapter_source_sql(casse, "15min")


# O. heure avec heure_fin incorrecte
def test_adaptateur_refuse_une_borne_de_fin_horaire_incoherente(source_heure):
    casse = source_heure.copy()
    casse.loc[0, "heure_fin"] = casse.loc[0, "heure_fin"] + pd.Timedelta(hours=1)
    with pytest.raises(DonneesInvalides, match="heure_fin incoherente"):
        adapter_source_sql(casse, "heure")


# P. nb_transactions non entier
def test_adaptateur_refuse_une_mesure_fractionnaire(source_15min):
    casse = source_15min.copy()
    casse["nb_transactions"] = casse["nb_transactions"].astype(float)
    casse.loc[0, "nb_transactions"] = 3.5
    with pytest.raises(DonneesInvalides, match="non entier"):
        adapter_source_sql(casse, "15min")


def test_adaptateur_refuse_une_mesure_non_numerique(source_15min):
    casse = source_15min.copy()
    casse["nb_transactions"] = casse["nb_transactions"].astype(object)
    casse.loc[0, "nb_transactions"] = "douze"
    with pytest.raises(DonneesInvalides, match="non numerique"):
        adapter_source_sql(casse, "15min")


# Q. nb_transactions negatif -> comportement DOCUMENTE (rejet)
def test_adaptateur_refuse_une_mesure_negative(source_15min):
    """Politique documentee : rejet, pas de conversion silencieuse.

    Un comptage negatif est une incoherence de la source. Le convertir en zero
    ou en NA fabriquerait de la donnee ; l'arbitrage revient au metier.
    """
    casse = source_15min.copy()
    casse.loc[0, "nb_transactions"] = -1
    with pytest.raises(DonneesInvalides, match="negatif"):
        adapter_source_sql(casse, "15min")


# R. date_plage invalide
def test_adaptateur_refuse_une_date_plage_invalide(source_15min):
    casse = source_15min.copy()
    casse["date_plage"] = casse["date_plage"].astype(object)
    casse.loc[0, "date_plage"] = "pas une date"
    with pytest.raises(DonneesInvalides, match="date_plage invalide"):
        adapter_source_sql(casse, "15min")


def test_adaptateur_refuse_une_date_plage_qui_porte_une_heure(source_15min):
    casse = source_15min.copy()
    casse.loc[0, "date_plage"] = casse.loc[0, "date_plage"] + pd.Timedelta(hours=3)
    with pytest.raises(DonneesInvalides, match="designer un JOUR"):
        adapter_source_sql(casse, "15min")


# S. date_creation incoherente -> NON bloquant
def test_adaptateur_signale_une_date_creation_incoherente_sans_bloquer(source_15min):
    """Metadonnee d'alimentation : signalee, jamais bloquante.

    La rendre bloquante creerait une politique de fraicheur concurrente de
    celle de P6, que P8-1B interdit de modifier.
    """
    casse = source_15min.copy()
    casse.loc[0, "date_creation"] = casse.loc[0, "date_plage"] - pd.Timedelta(days=5)
    table, rapport = adapter_source_sql(casse, "15min")
    assert len(table) == len(source_15min)
    assert any("date_creation anterieure" in a for a in rapport.avertissements)


# T. date_derniere_maj incoherente -> NON bloquant
def test_adaptateur_signale_une_maj_anterieure_a_la_creation_sans_bloquer(source_15min):
    casse = source_15min.copy()
    casse.loc[0, "date_derniere_maj"] = casse.loc[0, "date_creation"] - pd.Timedelta(
        days=2
    )
    table, rapport = adapter_source_sql(casse, "15min")
    assert len(table) == len(source_15min)
    assert any("date_derniere_maj anterieure" in a for a in rapport.avertissements)


def test_adaptateur_n_expose_aucune_metadonnee_technique(source_15min):
    """date_creation / date_derniere_maj ne franchissent pas l'adaptateur."""
    table, _ = adapter_source_sql(source_15min, "15min")
    assert "date_creation" not in table.columns
    assert "date_derniere_maj" not in table.columns


# U. doublon produit + creneau
def test_adaptateur_refuse_un_doublon_produit_creneau(source_15min):
    casse = pd.concat([source_15min, source_15min.iloc[[0]]], ignore_index=True)
    with pytest.raises(DonneesInvalides, match="doublon"):
        adapter_source_sql(casse, "15min")


# V. trou temporel : constate, jamais comble par l'adaptateur
def test_adaptateur_constate_un_trou_sans_le_combler(source_15min):
    troue = source_15min.drop(index=[10, 11, 12]).reset_index(drop=True)
    table, rapport = adapter_source_sql(troue, "15min")
    assert len(table) == len(troue)
    assert rapport.trous_par_produit.get(PRODUIT_15MIN, 0) >= 3


# W. vrai zero conserve / X. pas de zero -> NA / Y. pas de NA -> zero
def test_adaptateur_conserve_les_zeros_et_les_na_tels_quels(referentiel):
    mapping = mapping_id_vers_produit(referentiel)
    ident = next(k for k, v in mapping.items() if v == PRODUIT_15MIN)
    jour = pd.Timestamp("2026-03-02")
    slots = [1, 2, 3]
    debuts = [jour + (s - 1) * pd.Timedelta(minutes=15) for s in slots]
    source = pd.DataFrame(
        {
            "date_plage": jour,
            "plage_horaire_id": slots,
            "heure_debut": debuts,
            "heure_fin": [d + pd.Timedelta(minutes=15) for d in debuts],
            "niveau_agregation": "15min",
            "produit_id": ident,
            "nb_transactions": pd.array([0, pd.NA, 7], dtype="Int64"),
            "date_creation": jour + pd.Timedelta(days=1),
            "date_derniere_maj": jour + pd.Timedelta(days=1),
        }
    )
    table, _ = adapter_source_sql(source, "15min")
    cible = table["nbre_transaction"]
    assert cible.iloc[0] == 0 and not pd.isna(cible.iloc[0])  # zero reste zero
    assert pd.isna(cible.iloc[1])  # NA reste NA
    assert cible.iloc[2] == 7


def test_adaptateur_conserve_le_volume_total(source_15min):
    """Aucune valeur inventee, aucune perdue."""
    table, _ = adapter_source_sql(source_15min, "15min")
    assert table["nbre_transaction"].sum() == source_15min["nb_transactions"].sum()


# Z. produit hors perimetre conserve avec sa VRAIE maille
def test_adaptateur_conserve_un_hors_perimetre_a_sa_maille_sql(
    source_synthetique, registre
):
    """Le statut vient du registre ; la table SQL, elle, garde sa maille."""
    table, rapport = adapter_source_sql(source_synthetique, "15min")
    assert PRODUIT_HORS_PERIMETRE in set(table["produit"])
    assert registre[PRODUIT_HORS_PERIMETRE].statut == "hors_perimetre"
    assert PRODUIT_HORS_PERIMETRE in rapport.produits_hors_perimetre
    # Il n'a pas ete converti en zero, ni en produit inconnu.
    lignes = table[table["produit"] == PRODUIT_HORS_PERIMETRE]
    assert len(lignes) > 0
    assert lignes["nbre_transaction"].sum() > 0


def test_hors_perimetre_n_est_pas_une_valeur_de_niveau_agregation(source_synthetique):
    casse = source_synthetique.copy()
    casse.loc[0, "niveau_agregation"] = "hors_perimetre"
    with pytest.raises(DonneesInvalides, match="niveau_agregation inconnu"):
        adapter_source_sql(casse, "15min")


# ---------------------------------------------------------------------------
# 4. Maille jour : reconnue, validee, mais jamais branchee sur un modele
# ---------------------------------------------------------------------------


def test_maille_jour_est_reconnue_mais_pas_servie(source_synthetique):
    with pytest.raises(DonneesInvalides, match="non servi"):
        adapter_source_sql(source_synthetique, "jour")


def test_maille_jour_n_est_pas_eclatee_en_creneaux(source_synthetique):
    """Un agregat journalier ne doit jamais devenir 96 creneaux 15 min."""
    table, rapport = adapter_source_sql(source_synthetique, "15min")
    assert PRODUIT_JOUR not in set(table["produit"])
    assert rapport.lignes_jour_ignorees == 90


def test_colonnes_hors_contrat_ml_sont_ignorees_si_presentes(source_15min):
    """La vraie table portera pay_id, montant_total... ; ils ne passent pas."""
    enrichie = source_15min.copy()
    enrichie["pay_id"] = 1
    enrichie["region_id"] = 2
    enrichie["montant_total"] = 1234.5
    table, _ = adapter_source_sql(enrichie, "15min")
    assert list(table.columns) == ["produit", "slot_start", "nbre_transaction"]


def test_adaptateur_refuse_une_colonne_source_absente(source_15min):
    with pytest.raises(DonneesInvalides, match="colonne\\(s\\) absente"):
        adapter_source_sql(source_15min.drop(columns=["heure_fin"]), "15min")


# ---------------------------------------------------------------------------
# 5. Bout en bout : fixture SQL -> adaptateur -> moteur -> LightGBM
# ---------------------------------------------------------------------------


def test_bout_en_bout_15min_rend_une_prevision_valide(source_15min):
    """Le chemin complet, depuis la source SQL simulee jusqu'au LGBM 15 min."""
    table, _ = adapter_source_sql(source_15min, "15min")
    resultat = Predicteur(tables_agregees={"15min": table}).predire(
        DemandePrevision(produit=PRODUIT_15MIN, instant=INSTANT_15MIN)
    )
    assert resultat.statut == "ok"
    assert resultat.strategie_code == "lgbm_15min"
    assert resultat.maille == "15min"
    assert np.isfinite(resultat.prediction)
    assert resultat.prediction >= 0.0


def test_bout_en_bout_heure_rend_une_prevision_valide(source_heure):
    """Meme chemin sur l'autre artefact, a la maille horaire."""
    table, _ = adapter_source_sql(source_heure, "heure")
    resultat = Predicteur(tables_agregees={"heure": table}).predire(
        DemandePrevision(produit=PRODUIT_HEURE, instant=INSTANT_HEURE)
    )
    assert resultat.statut == "ok"
    assert resultat.strategie_code == "lgbm_heure"
    assert resultat.maille == "heure"
    assert np.isfinite(resultat.prediction)
    assert resultat.prediction >= 0.0


def test_bout_en_bout_hors_perimetre_ne_produit_aucune_prevision(source_synthetique):
    """Statut `hors_perimetre`, prediction None — comportement existant, inchange."""
    table, _ = adapter_source_sql(source_synthetique, "15min")
    resultat = Predicteur(tables_agregees={"15min": table}).predire(
        DemandePrevision(
            produit=PRODUIT_HORS_PERIMETRE, instant=pd.Timestamp("2026-04-25 10:15")
        )
    )
    assert resultat.statut == "hors_perimetre"
    assert resultat.prediction is None


def test_bout_en_bout_hors_perimetre_ne_charge_aucun_artefact(source_synthetique):
    """Etancheite du routage : aucun LightGBM n'est lu pour un hors perimetre."""
    table, _ = adapter_source_sql(source_synthetique, "15min")
    predicteur = Predicteur(tables_agregees={"15min": table})
    predicteur.predire(
        DemandePrevision(
            produit=PRODUIT_HORS_PERIMETRE, instant=pd.Timestamp("2026-04-25 10:15")
        )
    )
    assert predicteur.modeles_charges() == {}


# ---------------------------------------------------------------------------
# 6. Parite : la source SQL et l'historique existant sont interchangeables
# ---------------------------------------------------------------------------


def _table_depuis_panel(produit: str, fin: pd.Timestamp, niveau: str) -> pd.DataFrame:
    """Chemin HISTORIQUE du projet, tel que `test_inference_e2e_p6.py` le batit.

    C'est le terme de comparaison : il ne passe pas par l'adaptateur.
    """
    panel = pd.read_parquet(
        "data/processed/panel_15min.parquet",
        columns=["produit", "date", "slot", "nb_transactions"],
    )
    panel["produit"] = panel["produit"].astype(str)
    panel = panel[panel["produit"] == produit].copy()
    panel["slot_start"] = panel["date"] + pd.to_timedelta(
        (panel["slot"] - 1) * 15, unit="m"
    )
    if niveau == "heure":
        panel["slot_start"] = panel["slot_start"].dt.floor("h")
        panel = panel.groupby(["produit", "slot_start"], as_index=False, observed=True)[
            "nb_transactions"
        ].sum()
    table = panel.rename(columns={"nb_transactions": "nbre_transaction"})[
        ["produit", "slot_start", "nbre_transaction"]
    ]
    debut = fin - PROFONDEUR
    table = table[(table["slot_start"] >= debut) & (table["slot_start"] < fin)]
    return table.sort_values(["produit", "slot_start"]).reset_index(drop=True)


def test_parite_table_normalisee_identique_a_l_historique(source_15min):
    """Meme donnee, deux chemins : les tables doivent coincider."""
    par_sql, _ = adapter_source_sql(source_15min, "15min")
    par_panel = _table_depuis_panel(PRODUIT_15MIN, INSTANT_15MIN, "15min")

    assert par_sql["produit"].tolist() == par_panel["produit"].tolist()
    assert par_sql["slot_start"].tolist() == par_panel["slot_start"].tolist()
    assert (
        par_sql["nbre_transaction"].astype("Int64").tolist()
        == par_panel["nbre_transaction"].astype("Int64").tolist()
    )


def test_parite_features_identiques(source_15min):
    """La parite doit tenir jusqu'au vecteur de features, pas seulement a l'entree."""
    par_sql, _ = adapter_source_sql(source_15min, "15min")
    par_panel = _table_depuis_panel(PRODUIT_15MIN, INSTANT_15MIN, "15min")

    grille_sql = Predicteur(tables_agregees={"15min": par_sql}).grille_preparee(
        "15min", INSTANT_15MIN
    )
    grille_panel = Predicteur(tables_agregees={"15min": par_panel}).grille_preparee(
        "15min", INSTANT_15MIN
    )
    pd.testing.assert_frame_equal(grille_sql, grille_panel)


def test_parite_prediction_identique_au_bit_pres(source_15min):
    """Le resultat final ne doit pas dependre du chemin d'alimentation."""
    par_sql, _ = adapter_source_sql(source_15min, "15min")
    par_panel = _table_depuis_panel(PRODUIT_15MIN, INSTANT_15MIN, "15min")
    demande = DemandePrevision(produit=PRODUIT_15MIN, instant=INSTANT_15MIN)

    depuis_sql = Predicteur(tables_agregees={"15min": par_sql}).predire(demande)
    depuis_panel = Predicteur(tables_agregees={"15min": par_panel}).predire(demande)

    assert depuis_sql.statut == depuis_panel.statut == "ok"
    assert depuis_sql.prediction == depuis_panel.prediction


def test_parite_prediction_identique_a_la_maille_horaire(source_heure):
    par_sql, _ = adapter_source_sql(source_heure, "heure")
    par_panel = _table_depuis_panel(PRODUIT_HEURE, INSTANT_HEURE, "heure")
    demande = DemandePrevision(produit=PRODUIT_HEURE, instant=INSTANT_HEURE)

    depuis_sql = Predicteur(tables_agregees={"heure": par_sql}).predire(demande)
    depuis_panel = Predicteur(tables_agregees={"heure": par_panel}).predire(demande)

    assert depuis_sql.statut == depuis_panel.statut == "ok"
    assert depuis_sql.prediction == depuis_panel.prediction
