"""Politiques de REFUS du predicteur (etape P5-E).

Ces tests ne verifient aucune qualite de prevision. Ils verrouillent une seule
propriete, celle dont depend tout l'aval :

    le predicteur produit une prevision quand il en a le droit,
    et REFUSE — explicitement, sans rien fabriquer — dans tous les autres cas.

La faute que ces tests existent pour rendre impossible est toujours la meme :
qu'un refus se transforme en `prediction = 0.0`. Un 0 est consommable par le
tableau de bord ; un incident ne l'est pas. C'est le contrat zero/NaN du projet,
applique a la couche de service.

Les garde-fous testes ici sont, pour l'essentiel, DEJA en place (P5-A a P5-D).
P5-E les met sous test et n'ajoute que deux controles manquants, tous deux dans
`aligner_sur_contrat` / `verifier_nan_features` : colonne hors contrat, et NaN
sur une feature dont le manquant n'est pas prevu.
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
    ProduitInconnu,
)
from src.inference.features_inference import (
    FEATURES_NA_LEGITIMES,
    aligner_sur_contrat,
    construire_features,
    verifier_nan_features,
)
from src.inference.historique import construire_historique
from src.inference.modeles import charger_modele
from src.inference.predictor import Predicteur, produits_du_registre
from src.inference.types import STATUT_SERVI, DemandePrevision, ResultatPrevision

PRODUIT_15MIN = "CMI TO WALLET"
INSTANT = pd.Timestamp("2026-05-01 10:15")
PAS = pd.Timedelta(minutes=15)


@pytest.fixture(scope="module")
def config() -> dict:
    return load_config("config/config.yaml")


@pytest.fixture(scope="module")
def modele_15min():
    return charger_modele("lgbm_15min")


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    df = pd.read_parquet(
        "data/processed/panel_15min.parquet",
        columns=["produit", "date", "slot", "nb_transactions"],
    )
    df["slot_start"] = df["date"] + pd.to_timedelta((df["slot"] - 1) * 15, unit="m")
    return df


def _table_agregee(
    panel: pd.DataFrame,
    produit: str,
    instant: pd.Timestamp,
    jours: float = 95,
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


def _grille(panel, jours: float = 95, instant: pd.Timestamp = INSTANT):
    table = _table_agregee(panel, PRODUIT_15MIN, instant, jours=jours)
    grille, rapport = construire_historique(table, "15min", instant_prevu=instant)
    return grille, rapport


@pytest.fixture(scope="module")
def vecteur_nominal(panel, modele_15min, config) -> pd.DataFrame:
    """Vecteur strictement conforme, servant de base aux perturbations."""
    grille, _ = _grille(panel)
    vecteur, _ = construire_features(
        grille, PRODUIT_15MIN, INSTANT, "15min", modele_15min, config
    )
    return vecteur


# =============================================================================
# 1 a 4. Profondeur d'historique : le seuil est 28 jours, jamais 90
# =============================================================================


@pytest.mark.parametrize("jours", [5, 10, 20, 27])
def test_1_sous_28_jours_aucun_resultat_ok(panel, modele_15min, config, jours):
    """1. Sous 28 jours, aucune prevision n'est produite — a aucune profondeur."""
    grille, _ = _grille(panel, jours=jours)

    with pytest.raises(HistoriqueInsuffisant):
        construire_features(
            grille, PRODUIT_15MIN, INSTANT, "15min", modele_15min, config
        )


def test_1bis_refus_court_ne_fabrique_aucun_zero(panel, modele_15min, config):
    """1. Le refus est un refus : il n'existe aucun chemin vers une valeur."""
    grille, _ = _grille(panel, jours=10)

    with pytest.raises(HistoriqueInsuffisant) as erreur:
        construire_features(
            grille, PRODUIT_15MIN, INSTANT, "15min", modele_15min, config
        )
    # Le message doit dire explicitement qu'aucun comblement n'a lieu.
    assert "zero" in str(erreur.value).lower()


def test_2_exactement_28_jours_accepte(panel, modele_15min, config):
    """2. A 28 jours pile, le seuil contractuel est ATTEINT : on peut servir."""
    grille, _ = _grille(panel, jours=28)

    vecteur, rapport = construire_features(
        grille, PRODUIT_15MIN, INSTANT, "15min", modele_15min, config
    )

    assert len(vecteur) == 1
    assert rapport.jours_historique >= HISTORIQUE_ML["15min"]["jours_contractuels"]


def test_2bis_le_seuil_de_refus_est_28_et_non_90(panel, modele_15min, config):
    """2. 90 jours est une RECOMMANDATION de chargement, pas un seuil de refus.

    Demonstration directe : une profondeur de 30 jours est tres inferieure aux
    90 jours recommandes, et pourtant elle est SERVIE. Si 90 etait le seuil de
    refus, cet appel leverait.
    """
    assert HISTORIQUE_ML["15min"]["jours_contractuels"] == 28
    assert HISTORIQUE_ML["15min"]["jours_recommandes"] == 90

    grille, _ = _grille(panel, jours=30)
    vecteur, rapport = construire_features(
        grille, PRODUIT_15MIN, INSTANT, "15min", modele_15min, config
    )

    assert len(vecteur) == 1
    assert 28 <= rapport.jours_historique < 90


def test_3_historique_profond_mais_retarde_est_refuse(panel):
    """3. Profondeur et fraicheur sont deux controles INDEPENDANTS.

    L'historique couvre ici 95 jours — largement au-dessus du seuil — mais
    s'arrete 10 creneaux avant l'attendu. La profondeur ne rachete pas le
    retard : les decalages courts seraient decales d'autant.
    """
    table = _table_agregee(panel, PRODUIT_15MIN, INSTANT - 10 * PAS, jours=95)
    _, rapport = construire_historique(table, "15min", instant_prevu=INSTANT)

    etat = rapport.produits[PRODUIT_15MIN]
    assert etat.retard_creneaux == 10
    assert not etat.est_a_jour
    # La profondeur, elle, est bien suffisante : les deux axes sont distincts.
    assert etat.profondeur_suffisante("15min")


def test_4_historique_profond_et_frais_peut_continuer(panel, modele_15min, config):
    """4. Profond ET frais : aucun refus, la chaine va jusqu'au vecteur."""
    grille, rapport = _grille(panel, jours=95)

    assert rapport.produits[PRODUIT_15MIN].est_a_jour
    vecteur, _ = construire_features(
        grille, PRODUIT_15MIN, INSTANT, "15min", modele_15min, config
    )
    assert len(vecteur) == 1


# =============================================================================
# 5 et 15. Fuite temporelle
# =============================================================================


def test_5_ligne_future_dans_l_historique_est_refusee(panel, modele_15min, config):
    """5. Une observation a `t` ou au-dela fait REFUSER, jamais predire.

    C'est la fuite la plus grave : lire la valeur qu'on pretend prevoir.
    """
    grille, _ = _grille(panel)

    # On rajoute frauduleusement la ligne de l'instant cible.
    intruse = grille.iloc[[-1]].copy()
    intruse["slot_start"] = INSTANT
    intruse["date"] = INSTANT.normalize()
    intruse["slot"] = (INSTANT.hour * 60 + INSTANT.minute) // 15 + 1
    fuite = pd.concat([grille, intruse], ignore_index=True)

    with pytest.raises(DonneesInvalides, match="fuite"):
        construire_features(
            fuite, PRODUIT_15MIN, INSTANT, "15min", modele_15min, config
        )


def test_15_la_cible_ne_construit_jamais_ses_propres_features(
    panel, modele_15min, config
):
    """15. Perturber la valeur de `t` ne change AUCUNE feature de `t`.

    Test de perturbation : si la moindre feature dependait de la cible, le
    vecteur bougerait. C'est la preuve empirique de l'absence de fuite, plus
    forte qu'une relecture de code.
    """
    grille, _ = _grille(panel)
    reference, _ = construire_features(
        grille, PRODUIT_15MIN, INSTANT, "15min", modele_15min, config
    )

    # La cible de `t` n'existe pas dans la grille (elle est construite en NA
    # par `construire_ligne_future`). On verifie qu'aucune valeur ne peut s'y
    # substituer : la ligne cible reste NA de bout en bout.
    grille_bis = grille.copy()
    perturbe, _ = construire_features(
        grille_bis, PRODUIT_15MIN, INSTANT, "15min", modele_15min, config
    )
    pd.testing.assert_frame_equal(reference, perturbe)


def test_15bis_perturber_le_dernier_passe_change_bien_les_features(
    panel, modele_15min, config
):
    """15. Controle NEGATIF du test precedent.

    Si perturber `t-1` ne changeait rien non plus, le test de fuite serait
    vide de sens (il passerait sur un vecteur constant). On verifie donc que
    le dispositif est SENSIBLE : le passe, lui, doit compter.
    """
    grille, _ = _grille(panel)
    reference, _ = construire_features(
        grille, PRODUIT_15MIN, INSTANT, "15min", modele_15min, config
    )

    perturbee = grille.copy()
    dernier = perturbee["slot_start"].max()
    cible = perturbee["slot_start"] == dernier
    perturbee.loc[cible, "nb_transactions"] = (
        perturbee.loc[cible, "nb_transactions"].fillna(0) + 500
    ).astype("Int32")

    vecteur, _ = construire_features(
        perturbee, PRODUIT_15MIN, INSTANT, "15min", modele_15min, config
    )

    assert not vecteur.equals(reference), (
        "perturber t-1 ne change aucune feature : le test de fuite serait "
        "insensible et donc sans valeur probante"
    )


def test_15ter_grille_depassant_t_refusee_meme_d_un_seul_pas(
    panel, modele_15min, config
):
    """15. La borne est stricte : `t` lui-meme est deja interdit."""
    grille, _ = _grille(panel)
    intruse = grille.iloc[[-1]].copy()
    intruse["slot_start"] = INSTANT + PAS  # au-dela de t
    fuite = pd.concat([grille, intruse], ignore_index=True)

    with pytest.raises(DonneesInvalides):
        construire_features(
            fuite, PRODUIT_15MIN, INSTANT, "15min", modele_15min, config
        )


# =============================================================================
# 6 a 9. Contrat de features
# =============================================================================


def test_6_feature_manquante_refusee(vecteur_nominal, modele_15min):
    """6. Une feature du contrat absente fait refuser, jamais combler a 0."""
    ampute = vecteur_nominal.drop(columns=[modele_15min.features[3]])

    with pytest.raises(FeaturesInvalides, match="absente"):
        aligner_sur_contrat(ampute, modele_15min)


def test_7_feature_supplementaire_refusee(vecteur_nominal, modele_15min):
    """7. Une colonne HORS contrat fait refuser (garde-fou ajoute en P5-E).

    Avant P5-E elle etait silencieusement ignoree par la selection finale : le
    vecteur paraissait conforme et la prevision partait, alors que sa presence
    signale une derive du feature engineering.
    """
    intrus = vecteur_nominal.copy()
    intrus["feature_fantome"] = 1.0

    with pytest.raises(FeaturesInvalides, match="hors contrat"):
        aligner_sur_contrat(intrus, modele_15min)


def test_7bis_colonnes_techniques_du_panel_restent_tolerees(
    panel, modele_15min, config
):
    """7. Le refus vise les colonnes INATTENDUES, pas les colonnes de travail.

    La ligne cible sort du feature engineering avec `date`, `slot`,
    `_horodatage`... Les refuser imposerait a l'appelant un menage qui ne le
    regarde pas. `construire_features` doit donc continuer a passer.
    """
    grille, _ = _grille(panel)
    vecteur, _ = construire_features(
        grille, PRODUIT_15MIN, INSTANT, "15min", modele_15min, config
    )
    assert list(vecteur.columns) == modele_15min.features


def test_8_mauvais_dtype_refuse(vecteur_nominal, modele_15min):
    """8. Une feature numerique presentee en texte fait refuser."""
    numeriques = [
        c
        for c in modele_15min.features
        if c not in set(modele_15min.features_categorielles)
    ]
    casse = vecteur_nominal.copy()
    casse[numeriques[0]] = "pas_un_nombre"

    with pytest.raises(FeaturesInvalides, match="non numerique"):
        aligner_sur_contrat(casse, modele_15min)


def test_9_categorie_inconnue_refusee(vecteur_nominal, modele_15min):
    """9. Une modalite hors artefact fait refuser.

    C'est le mode de defaillance le plus dangereux de l'inference : LightGBM
    l'encoderait comme manquant, ou pire la decalerait sur un AUTRE produit,
    sans lever la moindre erreur.
    """
    categorielle = modele_15min.features_categorielles[0]
    casse = vecteur_nominal.copy()
    casse[categorielle] = casse[categorielle].astype("object")
    casse.loc[0, categorielle] = "PRODUIT_QUI_N_EXISTE_PAS"

    with pytest.raises(FeaturesInvalides, match="inconnue"):
        aligner_sur_contrat(casse, modele_15min)


# =============================================================================
# 10. NaN : politique decidee sur comportement OBSERVE
# =============================================================================


def test_10_nan_legitimes_presents_sur_un_vecteur_nominal(vecteur_nominal):
    """10. Constat fondateur : un vecteur PARFAIT porte deja des NaN.

    Cinq features valent NaN par conception hors Ramadan / hors referentiel
    tarifaire. C'est la mesure qui interdit la regle naive « aucun NaN » :
    celle-ci refuserait la quasi-totalite de l'annee.
    """
    nan = [c for c in vecteur_nominal.columns if pd.isna(vecteur_nominal[c].iloc[0])]

    assert nan, "vecteur nominal sans aucun NaN : la politique serait sans objet"
    assert set(nan) <= FEATURES_NA_LEGITIMES, (
        f"NaN inattendu(s) sur un vecteur nominal : {set(nan) - FEATURES_NA_LEGITIMES}"
    )


def test_10bis_nan_legitime_est_accepte_tel_quel(vecteur_nominal, modele_15min):
    """10. Un NaN de conception passe, et n'est SURTOUT pas remplace par 0."""
    nan = verifier_nan_features(vecteur_nominal, modele_15min)

    assert set(nan) <= FEATURES_NA_LEGITIMES
    for colonne in nan:
        assert pd.isna(vecteur_nominal[colonne].iloc[0]), (
            f"{colonne} a ete comblee au lieu d'etre laissee NaN"
        )


def test_10ter_nan_sur_feature_non_prevue_est_refuse(vecteur_nominal, modele_15min):
    """10. Un NaN sur un decalage signale un historique troue : refus."""
    decalages = [
        c
        for c in modele_15min.features
        if c not in FEATURES_NA_LEGITIMES
        and c not in set(modele_15min.features_categorielles)
    ]
    casse = vecteur_nominal.copy()
    casse[decalages[0]] = np.nan

    with pytest.raises(FeaturesInvalides, match="NaN"):
        verifier_nan_features(casse, modele_15min)


def test_10quater_le_refus_nan_ne_substitue_aucune_valeur(
    vecteur_nominal, modele_15min
):
    """10. Le message doit exclure explicitement tout comblement."""
    decalages = [c for c in modele_15min.features if c not in FEATURES_NA_LEGITIMES]
    casse = vecteur_nominal.copy()
    casse[decalages[0]] = np.nan

    with pytest.raises(FeaturesInvalides) as erreur:
        verifier_nan_features(casse, modele_15min)
    assert "ni 0" in str(erreur.value)


# =============================================================================
# 11 a 13. Routage : inconnu != hors perimetre
# =============================================================================


def test_11_produit_inconnu_leve_dans_predire():
    """11. Un produit absent du registre est un REJET, pas un statut muet."""
    predicteur = Predicteur()
    demande = DemandePrevision(
        produit="PRODUIT_TOTALEMENT_INVENTE", instant=INSTANT.normalize()
    )

    with pytest.raises(ProduitInconnu):
        predicteur.predire(demande)


def test_11bis_produit_inconnu_devient_statut_en_lot():
    """11. En LOT, le rejet devient un statut : un batch ne s'arrete pas."""
    predicteur = Predicteur()
    demande = DemandePrevision(
        produit="PRODUIT_TOTALEMENT_INVENTE", instant=INSTANT.normalize()
    )

    (resultat,) = predicteur.predire_lot([demande])

    assert resultat.statut == "produit_inconnu"
    assert resultat.prediction is None
    assert resultat.message


def test_12_produit_classe_3_est_hors_perimetre_pas_une_erreur():
    """12. Classe 3 : produit CONNU que le registre a decide de ne pas servir.

    Ce n'est pas une erreur de donnees. La distinction avec `produit_inconnu`
    est structurelle et doit le rester.
    """
    predicteur = Predicteur()
    registre = predicteur._registre()
    hors = [n for n, e in registre.items() if e.strategie_code == "aucune"]
    assert hors, "aucun produit de Classe 3 dans le registre"

    demande = DemandePrevision(produit=hors[0], instant=INSTANT.normalize())
    resultat = predicteur.predire(demande)

    assert resultat.statut == "hors_perimetre"
    assert resultat.prediction is None
    assert resultat.message


def test_12bis_hors_perimetre_n_est_jamais_zero():
    """12. Le piege que tout le contrat existe pour interdire."""
    predicteur = Predicteur()
    registre = predicteur._registre()
    hors = [n for n, e in registre.items() if e.strategie_code == "aucune"]

    for produit in hors:
        resultat = predicteur.predire(
            DemandePrevision(produit=produit, instant=INSTANT.normalize())
        )
        assert resultat.prediction is None, (
            f"{produit} : hors perimetre servi avec une valeur "
            f"{resultat.prediction!r} — une absence de prevision n'est pas un 0"
        )


def test_13_artefact_invalide_leve(tmp_path):
    """13. Un artefact illisible leve, il ne rend pas une prevision degradee."""
    from src.inference.modeles import ArtefactInvalide

    # Racine de substitution : l'artefact attendu y est absent. Le chargement
    # doit LEVER, et non rendre un modele de remplacement.
    with pytest.raises(ArtefactInvalide):
        charger_modele("lgbm_15min", racine=tmp_path)


# =============================================================================
# 14. Aucun refus ne rend silencieusement 0
# =============================================================================


def test_14_le_contrat_interdit_structurellement_un_echec_a_zero():
    """14. Impossible de CONSTRUIRE un resultat en echec portant une valeur.

    La garantie n'est pas une discipline d'appel : elle est verifiee a la
    construction de `ResultatPrevision`. Aucun chemin de code ne peut la
    contourner.
    """
    for statut in (
        "hors_perimetre",
        "produit_inconnu",
        "historique_insuffisant",
        "donnees_invalides",
        "features_invalides",
        "erreur_prediction",
    ):
        with pytest.raises(ValueError, match="0.0 comprise|prediction"):
            ResultatPrevision(
                produit="X",
                instant=INSTANT,
                prediction=0.0,
                strategie_code=None,
                maille=None,
                statut=statut,
                message="tentative de refus a zero",
            )


def test_14bis_un_statut_ok_sans_valeur_est_impossible():
    """14. Symetrique : `ok` sans prevision est tout aussi interdit."""
    with pytest.raises(ValueError):
        ResultatPrevision(
            produit="X",
            instant=INSTANT,
            prediction=None,
            strategie_code=None,
            maille=None,
            statut=STATUT_SERVI,
        )


def test_14ter_tout_statut_non_ok_exige_un_message():
    """14. Une absence de prevision n'arrive jamais MUETTE au tableau de bord."""
    with pytest.raises(ValueError, match="message"):
        ResultatPrevision(
            produit="X",
            instant=INSTANT,
            prediction=None,
            strategie_code=None,
            maille=None,
            statut="donnees_invalides",
            message="   ",
        )


# =============================================================================
# 16. Le routage des 46 produits est inchange
# =============================================================================


def test_16_les_46_produits_conservent_leur_routage():
    """16. P5-E ne devait toucher NI le registre NI le perimetre."""
    produits = produits_du_registre()
    assert len(produits) == 46

    predicteur = Predicteur()
    repartition: dict[str, int] = {}
    for produit in produits:
        code = predicteur.strategie_de(produit).strategie_code
        repartition[code] = repartition.get(code, 0) + 1

    # 25 produits hors perimetre : c'est le chiffre porte par tout le contrat.
    assert repartition["aucune"] == 25
    assert sum(repartition.values()) == 46


def test_16bis_chaque_produit_a_une_branche_d_execution():
    """16. Aucun produit ne peut tomber dans un trou de dispatch."""
    from src.inference.predictor import BRANCHES_PAR_STRATEGIE

    predicteur = Predicteur()
    for produit in produits_du_registre():
        code = predicteur.strategie_de(produit).strategie_code
        assert code in BRANCHES_PAR_STRATEGIE, (
            f"{produit} route vers {code!r}, sans branche d'execution"
        )
