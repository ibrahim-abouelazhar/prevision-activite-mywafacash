"""Tests de la construction des features d'inference (etape P5-C).

Les douze exigences de P5-C sont couvertes dans l'ordre du cahier des charges ;
chaque test porte en tete le numero auquel il repond.

Le principe de verification est celui de tout le projet : on ne teste pas que
le code s'execute, on teste qu'il REFUSE ce qu'il doit refuser. Un module qui
comble silencieusement une feature manquante passerait n'importe quel test de
bon fonctionnement.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config_loader import load_config
from src.inference.contrat_donnees import HISTORIQUE_ML
from src.inference.exceptions import (
    DonneesInvalides,
    FeaturesInvalides,
    HistoriqueInsuffisant,
)
from src.inference.features_inference import (
    aligner_sur_contrat,
    construire_features,
    construire_ligne_future,
    controler_couverture_calendaire,
)
from src.inference.historique import construire_historique
from src.inference.modeles import charger_modele

PRODUIT_15MIN = "mobile to mobile emission"
PRODUIT_TARIFE = "Micro Paiement - Paiement commerçant Emission"
PRODUIT_HEURE = "distribution cash express"

#: Instant de reference des cas nominaux. Il est ANTERIEUR au split
#: train/test (2026-05-18) : le test final scelle n'est jamais ouvert ici,
#: conformement a P5-C section 10.
INSTANT = pd.Timestamp("2026-05-01 10:15")


@pytest.fixture(scope="module")
def config() -> dict:
    return load_config("config/config.yaml")


@pytest.fixture(scope="module")
def modele_15min():
    return charger_modele("lgbm_15min")


@pytest.fixture(scope="module")
def modele_heure():
    return charger_modele("lgbm_heure")


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    """Panel SOURCE a 15 minutes, avec `slot_start` reconstitue.

    C'est le panel d'entree du pipeline, pas le jeu de features : ce dernier a
    des lignes retirees par `_retirer_montee_en_charge`, ce qui en fait une
    source d'historique trompeuse (cf. RAPPORT P5-C, probleme n.1).
    """
    df = pd.read_parquet(
        "data/processed/panel_15min.parquet",
        columns=["produit", "date", "slot", "nb_transactions"],
    )
    df["slot_start"] = df["date"] + pd.to_timedelta((df["slot"] - 1) * 15, unit="m")
    return df


def _table_agregee(
    panel: pd.DataFrame, produit: str, instant: pd.Timestamp, jours: int = 95
) -> pd.DataFrame:
    """Table agregee au format du contrat P5-A, bornee a `instant - 1 pas`."""
    sous = panel[panel["produit"].astype(str) == produit]
    sous = sous[
        (sous["slot_start"] < instant)
        & (sous["slot_start"] >= instant - pd.Timedelta(days=jours))
    ]
    table = sous[["produit", "slot_start", "nb_transactions"]].rename(
        columns={"nb_transactions": "nbre_transaction"}
    )
    table = table.copy()
    table["produit"] = table["produit"].astype(str)
    table["nbre_transaction"] = table["nbre_transaction"].astype("Int32")
    return table


@pytest.fixture(scope="module")
def grille(panel) -> pd.DataFrame:
    table = _table_agregee(panel, PRODUIT_15MIN, INSTANT)
    grille, _ = construire_historique(table, "15min", instant_prevu=INSTANT)
    return grille


# --- 1 et 2. Ligne future ajoutee correctement, cible NaN ---------------------


def test_ligne_future_valeurs_derivees():
    """1. La ligne future porte les colonnes derivees, aux bonnes conventions."""
    ligne = construire_ligne_future(PRODUIT_15MIN, INSTANT, "15min")

    assert len(ligne) == 1
    assert ligne["produit"].iloc[0] == PRODUIT_15MIN
    assert ligne["slot_start"].iloc[0] == INSTANT
    assert ligne["date"].iloc[0] == pd.Timestamp("2026-05-01")
    # 10:15 -> (10*60 + 15) // 15 + 1 = 42, convention 1-96 de l'entrainement.
    assert int(ligne["slot"].iloc[0]) == 42


def test_ligne_future_maille_heure():
    """1. A la maille horaire, la colonne de creneau est `heure`, convention 0-23."""
    ligne = construire_ligne_future(PRODUIT_HEURE, pd.Timestamp("2026-05-01 10:00"), "heure")

    assert int(ligne["heure"].iloc[0]) == 10
    assert "slot" not in ligne.columns


def test_cible_future_est_na():
    """2. La cible de la ligne future est INCONNUE, jamais une valeur inventee."""
    ligne = construire_ligne_future(PRODUIT_15MIN, INSTANT, "15min")

    assert pd.isna(ligne["nb_transactions"].iloc[0])
    # Int32 nullable : le seul type qui porte a la fois les entiers et pd.NA.
    assert str(ligne["nb_transactions"].dtype) == "Int32"


def test_instant_desaligne_refuse():
    """1. Un instant hors grille ne correspond a aucune ligne du panel."""
    with pytest.raises(DonneesInvalides, match="aligne"):
        construire_ligne_future(PRODUIT_15MIN, pd.Timestamp("2026-05-01 10:07"), "15min")


def test_cible_reste_na_apres_feature_engineering(grille, modele_15min, config):
    """2. La cible n'est renseignee par AUCUNE etape du feature engineering."""
    vecteur, rapport = construire_features(
        grille, PRODUIT_15MIN, INSTANT, "15min", modele_15min, config
    )

    # `construire_features` leve si la cible a ete renseignee ; on verifie en
    # plus que la cible n'est pas devenue une feature.
    assert "nb_transactions" not in vecteur.columns
    assert rapport.instant == INSTANT


# --- 3. Aucune fuite temporelle ----------------------------------------------


def test_perturber_la_cible_future_ne_change_rien(panel, grille, modele_15min, config):
    """3. ANTI-LEAKAGE par perturbation, exigence explicite de P5-C section 7.

    On ne peut pas perturber `nb_transactions(t)` dans la grille : le module
    REFUSE une grille qui contient `t` (voir le test suivant). La perturbation
    porte donc sur la seule voie par laquelle la cible pourrait entrer — la
    valeur que porterait la ligne future elle-meme.

    On compare le vecteur produit a partir de la grille nominale avec celui
    produit apres avoir force une cible aberrante sur la ligne future. Les deux
    doivent etre IDENTIQUES : la cible de `t` n'entre dans aucune feature de `t`.
    """
    vecteur_nominal, _ = construire_features(
        grille, PRODUIT_15MIN, INSTANT, "15min", modele_15min, config
    )

    # Perturbation : on injecte une cible enorme sur le creneau `t` par le seul
    # chemin possible, en contournant `construire_ligne_future`.
    import src.inference.features_inference as fi

    original = fi.construire_ligne_future

    def ligne_empoisonnee(produit, instant, maille):
        ligne = original(produit, instant, maille)
        ligne["nb_transactions"] = pd.array([999_999], dtype="Int32")
        return ligne

    fi.construire_ligne_future = ligne_empoisonnee
    try:
        # La cible perturbee doit etre DETECTEE : le module verifie qu'elle est
        # restee inconnue de bout en bout.
        with pytest.raises(DonneesInvalides, match="renseignee"):
            construire_features(
                grille, PRODUIT_15MIN, INSTANT, "15min", modele_15min, config
            )
    finally:
        fi.construire_ligne_future = original

    # Et le comportement nominal n'a pas bouge.
    vecteur_apres, _ = construire_features(
        grille, PRODUIT_15MIN, INSTANT, "15min", modele_15min, config
    )
    pd.testing.assert_frame_equal(vecteur_nominal, vecteur_apres)


def test_perturber_le_passe_change_les_features(panel, modele_15min, config):
    """3. Contre-epreuve : le PASSE, lui, doit influencer les features.

    Sans ce test, le precedent serait satisfait par un module qui ignore
    l'historique. On perturbe `t - 1 pas` et on exige que `lag_1` suive.
    """
    table = _table_agregee(panel, PRODUIT_15MIN, INSTANT)
    grille_a, _ = construire_historique(table, "15min", instant_prevu=INSTANT)
    vecteur_a, _ = construire_features(
        grille_a, PRODUIT_15MIN, INSTANT, "15min", modele_15min, config
    )

    perturbee = table.copy()
    dernier = perturbee["slot_start"].max()
    perturbee.loc[perturbee["slot_start"] == dernier, "nbre_transaction"] = 4242
    grille_b, _ = construire_historique(perturbee, "15min", instant_prevu=INSTANT)
    vecteur_b, _ = construire_features(
        grille_b, PRODUIT_15MIN, INSTANT, "15min", modele_15min, config
    )

    assert float(vecteur_b["lag_1"].iloc[0]) == 4242.0
    assert float(vecteur_a["lag_1"].iloc[0]) != float(vecteur_b["lag_1"].iloc[0])


def test_grille_contenant_l_instant_cible_refusee(grille, modele_15min, config):
    """3. Une grille qui contient `t` est une fuite : elle est refusee."""
    fuite = pd.concat(
        [
            grille,
            pd.DataFrame(
                {
                    "produit": [PRODUIT_15MIN],
                    "slot_start": [INSTANT],
                    "date": [INSTANT.normalize()],
                    "slot": np.array([42], dtype="int16"),
                    "nb_transactions": pd.array([999], dtype="Int32"),
                }
            ),
        ],
        ignore_index=True,
    )

    with pytest.raises(DonneesInvalides, match="fuite"):
        construire_features(fuite, PRODUIT_15MIN, INSTANT, "15min", modele_15min, config)


# --- 4. Grille temporelle conservee ------------------------------------------


def test_grille_temporelle_conservee(grille, modele_15min, config):
    """4. Les decalages designent bien des durees, pas des rangs.

    `lag_96` doit valoir la veille au meme creneau. On le verifie contre la
    grille elle-meme, ce qui teste du meme coup que la ligne future n'a pas
    decale l'indexation.
    """
    construire_features(grille, PRODUIT_15MIN, INSTANT, "15min", modele_15min, config)
    vecteur, _ = construire_features(
        grille, PRODUIT_15MIN, INSTANT, "15min", modele_15min, config
    )

    attendu_lag_1 = grille.loc[
        grille["slot_start"] == INSTANT - pd.Timedelta(minutes=15), "nb_transactions"
    ].iloc[0]
    attendu_lag_96 = grille.loc[
        grille["slot_start"] == INSTANT - pd.Timedelta(days=1), "nb_transactions"
    ].iloc[0]

    assert float(vecteur["lag_1"].iloc[0]) == float(attendu_lag_1)
    assert float(vecteur["lag_96"].iloc[0]) == float(attendu_lag_96)


# --- 5. Categories LightGBM exactes ------------------------------------------


def test_categories_exactes_et_ordonnees(grille, modele_15min, config):
    """5. Les modalites viennent de l'ARTEFACT, pas du lot mono-produit."""
    vecteur, _ = construire_features(
        grille, PRODUIT_15MIN, INSTANT, "15min", modele_15min, config
    )
    modalites = modele_15min.modalites_apprises()

    for colonne, attendues in modalites.items():
        assert isinstance(vecteur[colonne].dtype, pd.CategoricalDtype)
        # Noms ET ordre : LightGBM encode par le CODE de la modalite.
        assert list(vecteur[colonne].cat.categories) == list(attendues)

    # Le lot ne contient qu'un produit, mais le dtype en porte 13.
    assert len(vecteur["produit"].cat.categories) == len(modalites["produit"])
    assert vecteur["produit"].iloc[0] == PRODUIT_15MIN


def test_modalite_inconnue_refusee(grille, modele_15min, config):
    """5. Une modalite hors artefact serait encodee comme manquante : refus."""
    vecteur, _ = construire_features(
        grille, PRODUIT_15MIN, INSTANT, "15min", modele_15min, config
    )
    falsifie = vecteur.copy()
    falsifie["produit"] = np.array(["produit inexistant"], dtype=object)
    # Garde-fou du test lui-meme : une affectation mal alignee produirait un NaN,
    # et le test passerait pour une mauvaise raison.
    assert falsifie["produit"].iloc[0] == "produit inexistant"

    with pytest.raises(FeaturesInvalides, match="inconnue"):
        aligner_sur_contrat(falsifie, modele_15min)


def test_vecteur_rendu_a_un_index_a_plat(grille, modele_15min, config):
    """5. Le vecteur est une ligne autonome : son index est 0, pas celui du panel.

    Un index herite du panel enrichi ferait produire des NaN a toute affectation
    par `pd.Series` chez l'appelant, par alignement pandas et sans erreur.
    """
    vecteur, _ = construire_features(
        grille, PRODUIT_15MIN, INSTANT, "15min", modele_15min, config
    )

    assert list(vecteur.index) == [0]


# --- 6. Ordre exact des features ---------------------------------------------


def test_ordre_exact_des_features(grille, modele_15min, config):
    """6. Noms et ORDRE identiques au contrat : LightGBM predit sur positions."""
    vecteur, _ = construire_features(
        grille, PRODUIT_15MIN, INSTANT, "15min", modele_15min, config
    )

    assert list(vecteur.columns) == modele_15min.features
    assert len(vecteur.columns) == modele_15min.metadonnees["n_features"]
    assert len(vecteur) == 1


def test_permutation_de_deux_colonnes_detectee(grille, modele_15min, config):
    """6. Deux colonnes permutees passeraient une comparaison d'ensembles.

    `aligner_sur_contrat` reordonne par `modele.features`, donc une entree
    permutee ressort CORRECTE. C'est la propriete voulue : le test verifie que
    l'ordre de sortie ne depend pas de l'ordre d'entree.
    """
    vecteur, _ = construire_features(
        grille, PRODUIT_15MIN, INSTANT, "15min", modele_15min, config
    )
    melange = vecteur[list(reversed(vecteur.columns))]

    realigne = aligner_sur_contrat(melange, modele_15min)
    assert list(realigne.columns) == modele_15min.features


# --- 7. Feature manquante -> erreur ------------------------------------------


def test_feature_manquante_leve(grille, modele_15min, config):
    """7. Une feature absente n'est JAMAIS comblee a zero."""
    vecteur, _ = construire_features(
        grille, PRODUIT_15MIN, INSTANT, "15min", modele_15min, config
    )
    ampute = vecteur.drop(columns=["lag_96"])

    with pytest.raises(FeaturesInvalides, match="lag_96"):
        aligner_sur_contrat(ampute, modele_15min)


def test_feature_manquante_message_explicite(grille, modele_15min, config):
    """7. Le message nomme les colonnes absentes, pour le diagnostic."""
    vecteur, _ = construire_features(
        grille, PRODUIT_15MIN, INSTANT, "15min", modele_15min, config
    )
    ampute = vecteur.drop(columns=["moy_meme_creneau_28j", "ect_672"])

    with pytest.raises(FeaturesInvalides) as erreur:
        aligner_sur_contrat(ampute, modele_15min)
    assert "moy_meme_creneau_28j" in str(erreur.value)
    assert "ect_672" in str(erreur.value)


# --- 8. Regime tarifaire des deux Micro Paiement ------------------------------


def test_regime_tarifaire_micro_paiement(panel, modele_15min, config):
    """8. Le produit tarife recoit son regime ET `jours_depuis_bascule`.

    La bascule `frais_normaux` date du 2025-10-27 et son `date_fin` est OUVERTE.
    C'est le cas qui exige que la ligne future soit presente dans le DataFrame
    au moment ou `ajouter_regime_tarifaire` est appelee : la fonction borne un
    regime ouvert par `df["date"].max()`.
    """
    table = _table_agregee(panel, PRODUIT_TARIFE, INSTANT)
    grille, _ = construire_historique(table, "15min", instant_prevu=INSTANT)
    vecteur, rapport = construire_features(
        grille, PRODUIT_TARIFE, INSTANT, "15min", modele_15min, config
    )

    assert vecteur["regime_tarifaire"].iloc[0] == "frais_normaux"
    # 2025-10-27 -> 2026-05-01 = 186 jours.
    attendu = (INSTANT.normalize() - pd.Timestamp("2025-10-27")).days
    assert float(vecteur["jours_depuis_bascule"].iloc[0]) == float(attendu)
    assert rapport.jours_depuis_bascule == float(attendu)


def test_ligne_future_indispensable_au_regime_ouvert():
    """8. Sans la ligne future, le creneau cible tomberait en `sans_objet`.

    Ce test documente le mecanisme plutot qu'il ne teste notre code : il
    verifie la propriete de `ajouter_regime_tarifaire` sur laquelle repose
    l'ordre d'appel de `_appliquer_feature_engineering`.
    """
    from src.features import calendar_features

    tarification = calendar_features.charger_tarification()
    dates = pd.to_datetime(["2026-04-30", "2026-05-01"])

    avec = calendar_features.ajouter_regime_tarifaire(
        pd.DataFrame({"produit": [PRODUIT_TARIFE] * 2, "date": dates}), tarification
    )
    # Les deux lignes sont couvertes quand la derniere date borne le regime.
    assert set(avec["regime_tarifaire"]) == {"frais_normaux"}
    assert avec["jours_depuis_bascule"].notna().all()


# --- 9. Autres produits non concernes -----------------------------------------


def test_produit_non_tarife_recoit_sans_objet(grille, modele_15min, config):
    """9. Un produit hors referentiel tarifaire garde `sans_objet` et NA.

    `sans_objet` est une modalite APPRISE (les trois le sont) : la presenter
    n'est donc pas une modalite inconnue. `jours_depuis_bascule` reste NA — la
    notion n'a pas de sens pour ce produit, et un zero enseignerait « bascule
    aujourd'hui ».
    """
    vecteur, rapport = construire_features(
        grille, PRODUIT_15MIN, INSTANT, "15min", modele_15min, config
    )

    assert vecteur["regime_tarifaire"].iloc[0] == "sans_objet"
    assert pd.isna(vecteur["jours_depuis_bascule"].iloc[0])
    assert rapport.jours_depuis_bascule is None
    assert "jours_depuis_bascule" in rapport.features_nan


# --- 10. Historique insuffisant -> refus --------------------------------------


def test_historique_insuffisant_refuse(panel, modele_15min, config):
    """10. Sous le seuil contractuel de 28 jours, aucune prevision n'est produite."""
    table = _table_agregee(panel, PRODUIT_15MIN, INSTANT, jours=10)
    grille, _ = construire_historique(table, "15min", instant_prevu=INSTANT)

    with pytest.raises(HistoriqueInsuffisant, match="28"):
        construire_features(
            grille, PRODUIT_15MIN, INSTANT, "15min", modele_15min, config
        )


def test_historique_insuffisant_ne_comble_pas(panel, modele_15min, config):
    """10. Le refus est un REFUS : rien n'est produit, rien n'est mis a zero."""
    table = _table_agregee(panel, PRODUIT_15MIN, INSTANT, jours=5)
    grille, _ = construire_historique(table, "15min", instant_prevu=INSTANT)

    with pytest.raises(HistoriqueInsuffisant) as erreur:
        construire_features(
            grille, PRODUIT_15MIN, INSTANT, "15min", modele_15min, config
        )
    assert "zero" in str(erreur.value)


def test_seuil_contractuel_est_bien_28_jours():
    """10. Le garde-fou est celui de P5-A, pas une valeur inventee ici."""
    assert HISTORIQUE_ML["15min"]["jours_contractuels"] == 28
    assert HISTORIQUE_ML["heure"]["jours_contractuels"] == 28


def test_profondeur_desactivable_pour_les_tests(panel, modele_15min, config):
    """10. Le seuil est un parametre explicite, jamais un implicite du module."""
    table = _table_agregee(panel, PRODUIT_15MIN, INSTANT, jours=20)
    grille, _ = construire_historique(table, "15min", instant_prevu=INSTANT)

    vecteur, rapport = construire_features(
        grille,
        PRODUIT_15MIN,
        INSTANT,
        "15min",
        modele_15min,
        config,
        profondeur_minimale=None,
    )
    assert len(vecteur) == 1
    assert rapport.jours_historique < 28


# --- 11. Calendrier non couvert -> comportement explicite ---------------------


def test_couverture_calendaire_nominale(config):
    """11. Une date dans la plage du referentiel est signalee couverte."""
    from src.calendar.calendrier_maroc import charger_referentiel_calendaire

    referentiel = charger_referentiel_calendaire(config)
    couvert, message = controler_couverture_calendaire(INSTANT, referentiel)

    assert couvert is True
    assert message is None


def test_couverture_calendaire_hors_plage(config):
    """11. Hors plage, le defaut est EXPLICITE et non suppose inexistant.

    Le module ne refuse pas — la politique n'est pas tranchee (P5-C section 8) —
    mais il rend le constat, qui remonte dans `RapportFeatures`.
    """
    from src.calendar.calendrier_maroc import charger_referentiel_calendaire

    referentiel = charger_referentiel_calendaire(config)
    lointain = referentiel["date_fin"].max() + pd.Timedelta(days=30)
    couvert, message = controler_couverture_calendaire(lointain, referentiel)

    assert couvert is False
    assert "INDISTINGUABLE" in message


def test_couverture_calendaire_remonte_dans_le_rapport(grille, modele_15min, config):
    """11. Le constat de couverture est porte par le rapport, pas seulement logue."""
    _, rapport = construire_features(
        grille, PRODUIT_15MIN, INSTANT, "15min", modele_15min, config
    )

    assert rapport.calendrier_couvert is True
    assert rapport.calendrier_message is None


# --- 12. Donnees reelles -> features acceptees par LightGBM -------------------


def test_lightgbm_accepte_le_vecteur_reel(grille, modele_15min, config):
    """12. Cas d'inference realiste : le Booster accepte et rend un reel fini.

    L'instant est anterieur au split train/test : le test final scelle n'est
    PAS ouvert (P5-C section 10).
    """
    vecteur, rapport = construire_features(
        grille, PRODUIT_15MIN, INSTANT, "15min", modele_15min, config
    )

    sortie = modele_15min.booster.predict(vecteur)
    valeur = float(np.asarray(sortie).ravel()[0])

    assert np.isfinite(valeur)
    assert valeur >= 0.0  # objectif poisson : la sortie est un taux positif
    assert rapport.jours_historique >= 28


def test_aucun_nan_hors_de_ceux_prevus(grille, modele_15min, config):
    """12. Les seuls NaN admis sont ceux que le feature engineering PRODUIT.

    `jour_de_ramadan`, `part_de_ramadan` et les deux distances aux Aids valent
    NA hors de leur fenetre de definition — c'est documente et voulu dans
    `calendar_features`. Tout autre NaN signalerait un historique incomplet.
    """
    _, rapport = construire_features(
        grille, PRODUIT_15MIN, INSTANT, "15min", modele_15min, config
    )

    admis = {
        "jour_de_ramadan",
        "part_de_ramadan",
        "distance_aid_fitr",
        "distance_aid_adha",
        "jours_depuis_bascule",
    }
    assert set(rapport.features_nan) <= admis


def test_maille_horaire_bout_en_bout(panel, modele_heure, config):
    """12. Le second modele, a 43 features, est servi par le meme code.

    La maille horaire est obtenue en re-agregeant le panel 15 min, ce qui teste
    du meme coup la branche `heure` de la ligne future et de la grille.
    """
    sous = panel[panel["produit"].astype(str) == PRODUIT_HEURE].copy()
    sous["slot_start_h"] = sous["slot_start"].dt.floor("h")
    horaire = (
        sous.groupby(["produit", "slot_start_h"], observed=True)["nb_transactions"]
        .sum()
        .reset_index()
        .rename(columns={"slot_start_h": "slot_start", "nb_transactions": "nbre_transaction"})
    )
    horaire["produit"] = horaire["produit"].astype(str)
    horaire["nbre_transaction"] = horaire["nbre_transaction"].astype("Int32")

    instant = pd.Timestamp("2026-05-01 10:00")
    horaire = horaire[
        (horaire["slot_start"] < instant)
        & (horaire["slot_start"] >= instant - pd.Timedelta(days=95))
    ]

    grille, _ = construire_historique(horaire, "heure", instant_prevu=instant)
    vecteur, _ = construire_features(
        grille, PRODUIT_HEURE, instant, "heure", modele_heure, config
    )

    assert list(vecteur.columns) == modele_heure.features
    assert len(vecteur.columns) == 43
    valeur = float(np.asarray(modele_heure.booster.predict(vecteur)).ravel()[0])
    assert np.isfinite(valeur)


def test_maille_incompatible_avec_le_modele_refusee(grille, modele_heure, config):
    """12. Servir un modele a la mauvaise maille est refuse explicitement."""
    with pytest.raises(DonneesInvalides, match="maille"):
        construire_features(
            grille, PRODUIT_15MIN, INSTANT, "15min", modele_heure, config
        )


# --- Equivalence avec l'entrainement (regle de securite P5-C) -----------------


def test_features_identiques_a_l_entrainement(panel, modele_15min, config):
    """Le vecteur d'inference reproduit celui de l'entrainement, feature a feature.

    C'est le test qui donne son sens a tout le module : si les formules avaient
    ete recopiees au lieu d'etre reutilisees, une divergence apparaitrait ici.

    Le produit choisi est `versement propre`, qui ne porte AUCUN creneau masque
    par `config.anomalies.periodes_suspectes` sur la fenetre testee. Sur un
    produit masque, l'entrainement calcule ses moyennes glissantes en IGNORANT
    les creneaux mis a NA par le masque, alors que l'inference recoit ces memes
    creneaux a leur valeur brute : les deux divergent legitimement. Ce point est
    documente dans le RAPPORT P5-C (probleme n.2) et attend une decision.
    """
    produit = "versement propre"
    colonnes = list(
        dict.fromkeys(
            ["produit", "date", "slot", "echantillon"] + modele_15min.features
        )
    )
    reference = pd.read_parquet(
        "data/processed/features_15min.parquet", columns=colonnes
    )
    reference = reference[
        (reference["produit"].astype(str) == produit)
        & (reference["echantillon"] == "train")
    ].copy()
    reference["slot_start"] = reference["date"] + pd.to_timedelta(
        (reference["slot"] - 1) * 15, unit="m"
    )
    attendu = reference[reference["slot_start"] == INSTANT]
    assert len(attendu) == 1, "l'instant de reference doit exister a l'entrainement"

    sous = panel[panel["produit"].astype(str) == produit]
    table = sous[sous["slot_start"] < INSTANT][
        ["produit", "slot_start", "nb_transactions"]
    ].rename(columns={"nb_transactions": "nbre_transaction"})
    table = table.copy()
    table["produit"] = table["produit"].astype(str)
    table["nbre_transaction"] = table["nbre_transaction"].astype("Int32")

    grille, _ = construire_historique(table, "15min", instant_prevu=INSTANT)
    vecteur, _ = construire_features(
        grille, produit, INSTANT, "15min", modele_15min, config
    )

    ecarts = []
    for colonne in modele_15min.features:
        obtenu = vecteur[colonne].iloc[0]
        cible = attendu[colonne].iloc[0]
        if colonne in ("produit", "regime_tarifaire"):
            if str(obtenu) != str(cible):
                ecarts.append((colonne, str(cible), str(obtenu)))
            continue
        a, b = float(cible), float(obtenu)
        if np.isnan(a) and np.isnan(b):
            continue
        if np.isnan(a) != np.isnan(b) or abs(a - b) > 1e-2:
            ecarts.append((colonne, a, b))

    assert not ecarts, f"features divergentes entre entrainement et inference : {ecarts}"


def test_prediction_identique_a_celle_de_l_entrainement(panel, modele_15min, config):
    """Consequence directe du test precedent : LightGBM rend la MEME valeur."""
    produit = "versement propre"
    colonnes = list(
        dict.fromkeys(
            ["produit", "date", "slot", "echantillon"] + modele_15min.features
        )
    )
    reference = pd.read_parquet(
        "data/processed/features_15min.parquet", columns=colonnes
    )
    reference = reference[
        (reference["produit"].astype(str) == produit)
        & (reference["echantillon"] == "train")
    ].copy()
    reference["slot_start"] = reference["date"] + pd.to_timedelta(
        (reference["slot"] - 1) * 15, unit="m"
    )
    attendu = reference[reference["slot_start"] == INSTANT]

    sous = panel[panel["produit"].astype(str) == produit]
    table = sous[sous["slot_start"] < INSTANT][
        ["produit", "slot_start", "nb_transactions"]
    ].rename(columns={"nb_transactions": "nbre_transaction"})
    table = table.copy()
    table["produit"] = table["produit"].astype(str)
    table["nbre_transaction"] = table["nbre_transaction"].astype("Int32")

    grille, _ = construire_historique(table, "15min", instant_prevu=INSTANT)
    vecteur, _ = construire_features(
        grille, produit, INSTANT, "15min", modele_15min, config
    )

    inference = float(np.asarray(modele_15min.booster.predict(vecteur)).ravel()[0])
    entrainement = float(
        np.asarray(modele_15min.booster.predict(attendu[modele_15min.features])).ravel()[0]
    )
    assert inference == pytest.approx(entrainement, rel=1e-9)
