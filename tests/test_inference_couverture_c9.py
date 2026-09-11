"""Densification du bord droit par la couverture PROUVEE du batch (correction C9).

Le defaut corrige
-----------------
`monitoring_activite_produits` est SPARSE : le batch n'ecrit une ligne que la ou
il a compte au moins une transaction. La borne droite de la grille etant LOCALE
au produit (`_bornes_produit`), un produit sans transaction dans le dernier
creneau voyait sa derniere observation rester en arriere, alors que le watermark
— un `max` GLOBAL — avancait. L'ecart etait lu comme un retard de collecte et
refuse en `donnees_invalides`, tolerance zero.

Mesure faite sur la base avant correction : 711 refus sur 1 200 previsions,
dont 711 C9 et 0 C11 ; et 192/192 des refus 15 min du 2026-07-28 portaient sur
une periode que le batch avait prouve avoir couverte.

C'est la meme distinction que P9-3c et P9-4 ont deja posee au grain jour :

    ligne presente                  -> valeur reelle
    absente + periode COUVERTE      -> 0    (l'absence est une MESURE)
    absente + periode NON couverte  -> rien (l'absence est une IGNORANCE)

Ce que ces tests verrouillent
-----------------------------
La correction est ADDITIVE : sans `couverture`, rien ne bouge. Avec couverture,
elle n'etend que le bord DROIT, jamais au-dela de `instant_prevu - pas`, et la
profondeur d'historique ne grandit pas sur des zeros fabriques.

La tolerance C9 reste de ZERO creneau : elle n'est pas assouplie, elle est
evaluee contre la bonne reference.

Tous les instants sont anterieurs au 2026-05-18 : le test scelle reste ferme.
"""

from __future__ import annotations

import inspect

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from src.inference.historique import construire_historique
from src.inference.predictor import Predicteur
from src.inference.preparation import preparer_historique
from src.inference.types import DemandePrevision

PRODUIT = "versement propre"
INSTANT = pd.Timestamp("2026-05-01 10:15")
PAS = pd.Timedelta(minutes=15)


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    df = pd.read_parquet(
        "data/processed/panel_15min.parquet",
        columns=["produit", "date", "slot", "nb_transactions"],
    )
    df["slot_start"] = df["date"] + pd.to_timedelta((df["slot"] - 1) * 15, unit="m")
    return df


def _table(
    panel: pd.DataFrame,
    borne_haute: pd.Timestamp,
    *,
    debut: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Table agregee P5-A bornee STRICTEMENT sous `borne_haute`.

    Aucune ligne n'est falsifiee : la source s'arrete simplement plus tot, ce
    qui est exactement la forme que prend un produit sans transaction sur ses
    derniers creneaux.
    """
    sous = panel[panel["produit"].astype(str) == PRODUIT]
    sous = sous[sous["slot_start"] < borne_haute]
    if debut is not None:
        sous = sous[sous["slot_start"] >= debut]
    table = (
        sous[["produit", "slot_start", "nb_transactions"]]
        .rename(columns={"nb_transactions": "nbre_transaction"})
        .copy()
    )
    table["produit"] = table["produit"].astype(str)
    table["nbre_transaction"] = table["nbre_transaction"].astype("Int32")
    return table


def _predire(table: pd.DataFrame, couverture: pd.Timestamp | None = None):
    predicteur = Predicteur(tables_agregees={"15min": table})
    if couverture is not None:
        predicteur._couverture["15min"] = couverture
    return predicteur.predire(DemandePrevision(produit=PRODUIT, instant=INSTANT))


# --- TEST 1. Produit dense : la densification est l'IDENTITE ------------------


def test_1_produit_dense_grille_identique_avec_et_sans_couverture(panel):
    """Une observation deja presente a `t - pas` rend l'extension sans objet.

    `max(fin_produit, dernier_couvert)` vaut alors `fin_produit` : meme borne,
    donc meme grille, ligne pour ligne.
    """
    table = _table(panel, INSTANT)

    sans, rapport_sans = construire_historique(table, "15min", instant_prevu=INSTANT)
    avec, rapport_avec = construire_historique(
        table, "15min", instant_prevu=INSTANT, couverture=INSTANT
    )

    assert_frame_equal(sans, avec)
    assert rapport_sans.produits[PRODUIT].retard_creneaux == 0
    assert rapport_avec.produits[PRODUIT].retard_creneaux == 0
    # Aucun creneau fabrique : il n'y avait rien a combler.
    assert rapport_avec.produits[PRODUIT].creneaux_densifies == 0


def test_1bis_produit_dense_prediction_identique_au_bit_pres(panel):
    """Meme grille => meme vecteur de features => MEME reel, a l'egalite exacte.

    Aucune tolerance approximative : `==` sur des `float`. Une difference, meme
    au dernier bit, signalerait que la densification a touche un produit qu'elle
    devait laisser intact.
    """
    table = _table(panel, INSTANT)

    sans = _predire(table)
    avec = _predire(table, couverture=INSTANT)

    assert sans.statut == "ok"
    assert avec.statut == "ok"
    assert avec.prediction == sans.prediction


# --- TEST 2. Intermittent COUVERT -> 0, retard 0, statut ok -------------------


def test_2_intermittent_couvert_produit_un_zero_et_non_un_refus(panel):
    """Derniere observation a `t - 2 pas`, couverture `t` -> creneau a 0.

    C'est le coeur de la correction : le batch affirme avoir traite la periode,
    l'absence de ligne y est donc une MESURE a zero, pas une ignorance.
    """
    table = _table(panel, INSTANT - PAS)  # derniere observation : t - 2 pas
    assert table["slot_start"].max() == INSTANT - 2 * PAS

    grille, rapport = construire_historique(
        table, "15min", instant_prevu=INSTANT, couverture=INSTANT
    )
    etat = rapport.produits[PRODUIT]

    assert etat.retard_creneaux == 0
    assert etat.derniere_observation == INSTANT - PAS
    assert etat.creneaux_densifies == 1

    # Le creneau fabrique vaut ZERO, et non pd.NA.
    comble = grille[grille["slot_start"] == INSTANT - PAS]
    assert len(comble) == 1
    assert comble["nb_transactions"].iloc[0] == 0
    assert not pd.isna(comble["nb_transactions"].iloc[0])


def test_2bis_intermittent_couvert_est_servi(panel):
    """Bout en bout : le meme cas produit desormais une prevision, pas un refus."""
    table = _table(panel, INSTANT - PAS)

    assert _predire(table).statut == "donnees_invalides"  # comportement anterieur
    servi = _predire(table, couverture=INSTANT)
    assert servi.statut == "ok"
    assert servi.prediction is not None and servi.prediction >= 0


# --- TEST 3. Intermittent NON couvert -> refus C9 inchange --------------------


def test_3_intermittent_non_couvert_reste_refuse(panel):
    """Couverture a `t - 3 pas` : rien n'est fabrique au-dela, le retard demeure.

    Le creneau `t - 3 pas` est le dernier ECRIT, mais la couverture s'arretant
    la, le creneau `[t - 3 pas, t - 2 pas[` n'est pas integralement traite : il
    ne peut pas etre declare a zero.
    """
    table = _table(panel, INSTANT - 2 * PAS)  # derniere observation : t - 3 pas
    assert table["slot_start"].max() == INSTANT - 3 * PAS

    grille, rapport = construire_historique(
        table, "15min", instant_prevu=INSTANT, couverture=INSTANT - 3 * PAS
    )
    etat = rapport.produits[PRODUIT]

    assert etat.retard_creneaux > 0
    assert etat.creneaux_densifies == 0
    # Aucun zero fabrique au-dela de la couverture.
    assert grille["slot_start"].max() == INSTANT - 3 * PAS

    resultat = _predire(table, couverture=INSTANT - 3 * PAS)
    assert resultat.statut == "donnees_invalides"
    assert resultat.prediction is None


def test_3bis_couverture_partielle_ne_fabrique_pas_le_creneau_entame(panel):
    """Un watermark a 10:05 ne couvre PAS le creneau [10:00, 10:15[.

    `est_traitee` tranche sur la borne de FIN. Arrondir 10:05 a 10:00 ferait
    fabriquer un zero sur un comptage partiel : c'est ce que la soustraction du
    pas AVANT l'arrondi interdit.
    """
    table = _table(panel, INSTANT - PAS)  # derniere observation : t - 2 pas

    _, rapport = construire_historique(
        table,
        "15min",
        instant_prevu=INSTANT,
        couverture=pd.Timestamp("2026-05-01 10:05"),
    )
    etat = rapport.produits[PRODUIT]

    # 10:05 ne prouve que jusqu'a la fin du creneau [09:45, 10:00[.
    assert etat.derniere_observation == INSTANT - 2 * PAS
    assert etat.creneaux_densifies == 0
    assert etat.retard_creneaux == 1


# --- TEST 4. couverture=None -> comportement anterieur STRICT -----------------


def test_4_sans_couverture_le_comportement_est_inchange(panel):
    """Le defaut `None` ne densifie rien, meme sur un produit en retard."""
    table = _table(panel, INSTANT - PAS)

    grille, rapport = construire_historique(table, "15min", instant_prevu=INSTANT)
    etat = rapport.produits[PRODUIT]

    assert etat.retard_creneaux == 1
    assert etat.creneaux_densifies == 0
    assert grille["slot_start"].max() == INSTANT - 2 * PAS
    assert _predire(table).statut == "donnees_invalides"


def test_4bis_preparer_historique_transmet_la_couverture(panel):
    """Le passe-plat de P5-D relaie bien la borne, sans en faire autre chose."""
    table = _table(panel, INSTANT - PAS)

    _, sans = preparer_historique(table, "15min", instant_prevu=INSTANT)
    _, avec = preparer_historique(
        table, "15min", instant_prevu=INSTANT, couverture=INSTANT
    )

    assert sans.historique.produits[PRODUIT].retard_creneaux == 1
    assert avec.historique.produits[PRODUIT].retard_creneaux == 0


# --- TEST 5. GARDE-FOU C11 : pas de profondeur gagnee sur des zeros -----------


def test_5_produit_jeune_ne_franchit_pas_28_jours_par_densification(panel):
    """29 jours d'etendue dont 4 densifies = 25 jours REELS -> refus maintenu.

    Sans ce garde-fou, un produit gagnerait de la profondeur en restant
    silencieux, et le seuil contractuel serait franchi sur des zeros fabriques.
    La densification corrige la FRAICHEUR ; elle ne cree pas d'historique.
    """
    table = _table(
        panel, INSTANT - pd.Timedelta(days=4), debut=INSTANT - pd.Timedelta(days=29)
    )

    _, rapport = preparer_historique(
        table, "15min", instant_prevu=INSTANT, couverture=INSTANT
    )

    # La fraicheur est bien corrigee : ce n'est plus C9 qui bloque.
    assert rapport.historique.produits[PRODUIT].retard_creneaux == 0
    assert rapport.historique.produits[PRODUIT].creneaux_densifies == 4 * 96
    # Mais la profondeur reste celle de la MATIERE observee, sous les 28 jours.
    assert rapport.profondeur_observable[PRODUIT] < 28

    resultat = _predire(table, couverture=INSTANT)
    assert resultat.statut == "historique_insuffisant"
    assert resultat.prediction is None


def test_5bis_le_seuil_reste_28_jours(panel):
    """Le seuil contractuel n'est ni abaisse ni deplace par la correction."""
    from src.inference.contrat_donnees import HISTORIQUE_ML

    assert HISTORIQUE_ML["15min"]["jours_contractuels"] == 28
    assert HISTORIQUE_ML["heure"]["jours_contractuels"] == 28


# --- TEST 6. Borne gauche intouchee -------------------------------------------


def test_6_aucun_zero_avant_la_premiere_observation(panel):
    """La densification n'etend QUE le bord droit.

    Un produit n'a pas realise zero transaction avant d'exister : reculer la
    borne gauche fabriquerait des faux zeros et gonflerait la profondeur.
    """
    debut = INSTANT - pd.Timedelta(days=40)
    table = _table(panel, INSTANT - PAS, debut=debut)
    premiere_reelle = table["slot_start"].min()

    grille, _ = construire_historique(
        table, "15min", instant_prevu=INSTANT, couverture=INSTANT
    )

    # La journee de naissance est completee (comportement anterieur), mais
    # jamais au-dela : rien avant le jour de la premiere observation.
    assert grille["slot_start"].min() == premiere_reelle.normalize()
    assert grille["slot_start"].min() >= debut.normalize()


# --- TEST 7. ANTI-FUITE : le plafond `t - pas` tient -------------------------


def test_7_couverture_aberrante_ne_depasse_jamais_t_moins_un_pas(panel):
    """Une couverture posterieure a `t` est PLAFONNEE, jamais suivie."""
    table = _table(panel, INSTANT - PAS)

    grille, rapport = construire_historique(
        table,
        "15min",
        instant_prevu=INSTANT,
        couverture=INSTANT + pd.Timedelta(days=10),
    )

    assert grille["slot_start"].max() == INSTANT - PAS
    assert (grille["slot_start"] < INSTANT).all()
    assert rapport.produits[PRODUIT].retard_creneaux == 0


def test_7bis_aucune_ligne_a_t_ni_au_dela_ne_survit(panel):
    """Le contrat anti-fuite reste verifiable sur la grille densifiee."""
    table = _table(panel, INSTANT - PAS)
    grille, _ = construire_historique(
        table, "15min", instant_prevu=INSTANT, couverture=INSTANT
    )
    assert grille[grille["slot_start"] >= INSTANT].empty

    # Et le scoring aboutit, donc `_verifier_anti_fuite` a laisse passer.
    assert _predire(table, couverture=INSTANT).statut == "ok"


# --- TESTS 8 et 9. Les deux architectures de couverture ----------------------


def _watermark_sous_architecture(monkeypatch, architecture: str):
    """Appelle `watermark_batch` sous une architecture donnee, sans SQL.

    Les deux lecteurs de `lecture_dashboard` sont remplaces par des doubles qui
    rendent une valeur DIFFERENTE : le test peut ainsi dire laquelle des deux
    tables a ete lue, sans toucher a la base.
    """
    from src.api import lecture_dashboard, service_activite

    monkeypatch.setenv("MYWAFACASH_BATCH_ARCHITECTURE", architecture)
    monkeypatch.setattr(
        lecture_dashboard,
        "lire_watermark_batch",
        lambda flux, fc=None: {"watermark_date_op": pd.Timestamp("2026-05-01 10:15")},
    )
    monkeypatch.setattr(
        lecture_dashboard,
        "lire_watermark_temps_reel",
        lambda flux, fc=None: {"derniere_borne_fin": pd.Timestamp("2026-05-01 11:30")},
    )
    return service_activite.watermark_batch(flux="peu_importe")


def test_8_architecture_historique_lit_watermark_date_op(monkeypatch):
    """Chemin historique -> `batch_agregation_etat.watermark_date_op`."""
    assert _watermark_sous_architecture(monkeypatch, "historique") == pd.Timestamp(
        "2026-05-01 10:15"
    )


def test_9_architecture_temps_reel_lit_derniere_borne_fin(monkeypatch):
    """Chemin temps reel -> `batch_temps_reel_etat.derniere_borne_fin`."""
    assert _watermark_sous_architecture(monkeypatch, "temps_reel") == pd.Timestamp(
        "2026-05-01 11:30"
    )


def test_9bis_l_ordonnanceur_relaie_la_couverture_batch_et_non_les_donnees():
    """La borne relayee au predicteur est celle du BATCH, jamais des donnees.

    Le watermark de DONNEES avance des qu'un seul produit a une transaction ;
    densifier sur lui affirmerait sur les autres produits quelque chose que
    rien ne prouve. Le test le distingue en donnant deux valeurs differentes.
    """
    from src.inference.ordonnanceur import Ordonnanceur

    signature = inspect.signature(Ordonnanceur._servir)
    assert "instant_cible" in signature.parameters

    source_servir = inspect.getsource(Ordonnanceur._servir)
    # La couverture posee sur le predicteur vient du lecteur BATCH memorise,
    # et d'aucune autre variable.
    assert "_couverture[niveau] = self._couverture_batch" in source_servir
    assert "_couverture[niveau] = marque" not in source_servir


def test_9ter_couverture_batch_inconnue_ne_densifie_pas():
    """`wm_batch = None` -> aucune densification. Garde-fou obligatoire."""
    from src.inference.ordonnanceur import Ordonnanceur

    source_init = inspect.getsource(Ordonnanceur.__init__)
    assert "self._couverture_batch" in source_init

    # Et au niveau du moteur : une couverture absente laisse tout en place.
    grille_sans, rapport_sans = construire_historique(
        pd.DataFrame(
            {
                "produit": ["p"] * 96 * 30,
                "slot_start": pd.date_range(
                    INSTANT - pd.Timedelta(days=30), periods=96 * 30, freq="15min"
                ),
                "nbre_transaction": pd.array([1] * (96 * 30), dtype="Int32"),
            }
        ),
        "15min",
        instant_prevu=INSTANT + pd.Timedelta(days=30),
        couverture=None,
    )
    assert rapport_sans.produits["p"].creneaux_densifies == 0


# --- TEST 10. Classe 2 / maille jour : chemin disjoint, intouche -------------


def test_10_historique_jour_dense_ne_connait_pas_la_couverture():
    """Le chemin Classe 2 est disjoint : il n'appelle ni P5-B ni P5-D.

    `historique_jour_dense` porte DEJA sa propre densification (P9-4), fondee
    sur `est_traitee`. La correction C9 ne doit ni la doubler ni la modifier.
    """
    from src.inference import historique_jour

    signature = inspect.signature(historique_jour.historique_jour_dense)
    assert "couverture" not in signature.parameters

    source = inspect.getsource(historique_jour)
    assert "construire_historique" not in source
    assert "preparer_historique" not in source


def test_10bis_le_chemin_regle_ne_consulte_pas_la_couverture():
    """Servir une regle gelee ne lit ni `_couverture` ni aucune grille ML."""
    from src.inference.predictor import Predicteur

    source = inspect.getsource(Predicteur._servir_regle)
    assert "_couverture" not in source
    assert "_preparation" not in source
