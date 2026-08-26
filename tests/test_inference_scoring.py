"""Scoring LightGBM unitaire par le predicteur (etape P5-G).

P5-A a P5-F ont construit et verrouille la chaine amont : contrat de donnees,
grille, masque d'anomalies, features, politiques de refus. Chacune de ces
etapes a ses tests. P5-G n'ajoute qu'un maillon — l'appel a
``Booster.predict`` — mais c'est celui a partir duquel une erreur cesse d'etre
une exception et devient un NOMBRE, publiable et indistinguable d'un bon.

Ces tests verrouillent donc trois choses, et rien d'autre :

1. le bon MODELE est choisi pour le bon produit, et lui seul est charge ;
2. le vecteur presente a LightGBM est celui du contrat, si bien que la
   prevision d'inference est EGALE a celle de l'entrainement sur une ligne
   dont on connait les deux ;
3. tout ce qui n'est pas un scoring legitime ressort en refus explicite,
   jamais en valeur — le contrat zero/NaN applique a la couche de service.

Aucun test n'ouvre le test final scelle : tous les instants utilises sont
anterieurs au 2026-05-18.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config_loader import load_config
from src.inference.exceptions import ErreurPrediction, ProduitInconnu
from src.inference.modeles import charger_modele
from src.inference.predictor import Predicteur
from src.inference.types import DemandePrevision, ResultatPrevision

#: Produit de reference des cas nominaux a 15 minutes. C'est celui sur lequel
#: P5-C a etabli l'egalite 47/47 features avec l'entrainement : il ne porte
#: aucun creneau masque par le referentiel d'anomalies sur la fenetre testee,
#: ce qui rend la comparaison avec `features_15min.parquet` licite.
PRODUIT_15MIN = "versement propre"
PRODUIT_HEURE = "distribution cash express"

#: Antérieur au split train/test (2026-05-18) : le test scelle reste ferme.
INSTANT = pd.Timestamp("2026-05-01 10:15")
INSTANT_HEURE = pd.Timestamp("2026-05-01 10:00")

#: Les deux produits de contre-epreuve sont DERIVES du registre et non
#: recopies : leurs libelles portent des accents et des majuscules dont une
#: faute de frappe ferait un `ProduitInconnu`, c'est-a-dire un test qui echoue
#: pour la mauvaise raison. Le registre reste la seule source de verite, ici
#: comme dans le code de production.
def _premier_produit(strategie: str) -> str:
    from src.models.routage import charger_registre

    for nom, entree in charger_registre().items():
        if entree.strategie_code == strategie:
            return nom
    raise AssertionError(f"aucun produit route vers {strategie!r}")


PRODUIT_CLASSE2 = _premier_produit("mm56")
PRODUIT_HORS_PERIMETRE = _premier_produit("aucune")


# --- Fixtures -----------------------------------------------------------------


@pytest.fixture(scope="module")
def config() -> dict:
    return load_config("config/config.yaml")


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    """Panel SOURCE a 15 minutes, avec `slot_start` reconstitue.

    C'est le panel d'entree du pipeline et non le jeu de features : ce dernier
    a des lignes retirees par `_retirer_montee_en_charge`, ce qui en ferait une
    source d'historique trompeuse (cf. RAPPORT P5-C, probleme n.1).
    """
    df = pd.read_parquet(
        "data/processed/panel_15min.parquet",
        columns=["produit", "date", "slot", "nb_transactions"],
    )
    df["slot_start"] = df["date"] + pd.to_timedelta((df["slot"] - 1) * 15, unit="m")
    return df


def _table_15min(
    panel: pd.DataFrame,
    produit: str,
    instant: pd.Timestamp,
    jours: float | None = None,
) -> pd.DataFrame:
    """Table agregee du contrat P5-A, bornee a `instant - 1 pas`.

    La borne haute STRICTE (`< instant`) est la propriete anti-fuite de la
    fixture elle-meme : rien de ce que le predicteur recoit ne peut contenir la
    cible.
    """
    sous = panel[panel["produit"].astype(str) == produit]
    sous = sous[sous["slot_start"] < instant]
    if jours is not None:
        sous = sous[sous["slot_start"] >= instant - pd.Timedelta(days=jours)]
    table = sous[["produit", "slot_start", "nb_transactions"]].rename(
        columns={"nb_transactions": "nbre_transaction"}
    ).copy()
    table["produit"] = table["produit"].astype(str)
    table["nbre_transaction"] = table["nbre_transaction"].astype("Int32")
    return table


def _table_heure(
    panel: pd.DataFrame, produit: str, instant: pd.Timestamp, jours: float | None = None
) -> pd.DataFrame:
    """Meme table, re-agregee a l'heure depuis le panel a 15 minutes."""
    sous = panel[panel["produit"].astype(str) == produit].copy()
    sous["slot_start_h"] = sous["slot_start"].dt.floor("h")
    horaire = (
        sous.groupby(["produit", "slot_start_h"], observed=True)["nb_transactions"]
        .sum()
        .reset_index()
        .rename(
            columns={"slot_start_h": "slot_start", "nb_transactions": "nbre_transaction"}
        )
    )
    horaire["produit"] = horaire["produit"].astype(str)
    horaire["nbre_transaction"] = horaire["nbre_transaction"].astype("Int32")
    horaire = horaire[horaire["slot_start"] < instant]
    if jours is not None:
        horaire = horaire[horaire["slot_start"] >= instant - pd.Timedelta(days=jours)]
    return horaire


@pytest.fixture(scope="module")
def predicteur_15min(panel) -> Predicteur:
    return Predicteur(tables_agregees={"15min": _table_15min(panel, PRODUIT_15MIN, INSTANT)})


@pytest.fixture(scope="module")
def predicteur_heure(panel) -> Predicteur:
    return Predicteur(
        tables_agregees={"heure": _table_heure(panel, PRODUIT_HEURE, INSTANT_HEURE)}
    )


def _reference_entrainement(produit: str, instant: pd.Timestamp, modele) -> pd.DataFrame:
    """Ligne du jeu de features d'ENTRAINEMENT pour ce produit et cet instant."""
    colonnes = list(
        dict.fromkeys(["produit", "date", "slot", "echantillon"] + modele.features)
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
    return reference[reference["slot_start"] == instant]


# --- 1 et 2. Une prevision reelle sort, aux deux mailles ----------------------


def test_1_produit_ml_15min_rend_une_prediction_reelle(predicteur_15min):
    """1. Le chemin complet aboutit a un `ok` porteur d'un nombre."""
    resultat = predicteur_15min.predire(
        DemandePrevision(produit=PRODUIT_15MIN, instant=INSTANT)
    )

    assert isinstance(resultat, ResultatPrevision)
    assert resultat.statut == "ok"
    assert resultat.est_servi
    assert resultat.prediction is not None


def test_2_produit_ml_heure_rend_une_prediction_reelle(predicteur_heure):
    """2. Le second artefact, a 43 features, est servi par le meme code."""
    resultat = predicteur_heure.predire(
        DemandePrevision(produit=PRODUIT_HEURE, instant=INSTANT_HEURE)
    )

    assert resultat.statut == "ok"
    assert resultat.maille == "heure"
    assert resultat.strategie_code == "lgbm_heure"


# --- 3 et 15. Le bon modele, et lui seul ------------------------------------


def test_3_le_modele_charge_est_celui_de_la_strategie(predicteur_15min, predicteur_heure):
    """3. Chaque maille est servie par l'artefact que le registre lui associe."""
    predicteur_15min.predire(DemandePrevision(produit=PRODUIT_15MIN, instant=INSTANT))
    predicteur_heure.predire(
        DemandePrevision(produit=PRODUIT_HEURE, instant=INSTANT_HEURE)
    )

    modele_a = predicteur_15min.modeles_charges()["lgbm_15min"]
    modele_b = predicteur_heure.modeles_charges()["lgbm_heure"]

    assert modele_a.maille == "15min" and len(modele_a.features) == 47
    assert modele_b.maille == "heure" and len(modele_b.features) == 43
    assert modele_a.chemin.name == "final_15min.txt"
    assert modele_b.chemin.name == "final_heure.txt"


def test_15_aucun_chargement_du_mauvais_modele(panel):
    """15. Servir un produit a 15 min ne lit JAMAIS l'artefact horaire.

    Le cout n'est pas seulement la lecture inutile de plusieurs mega-octets :
    un predicteur qui charge les deux modeles pour en servir un seul rend
    indetectable, en journal, la confusion d'artefacts que P3 existe pour
    empecher.
    """
    predicteur = Predicteur(
        tables_agregees={"15min": _table_15min(panel, PRODUIT_15MIN, INSTANT)}
    )
    assert predicteur.modeles_charges() == {}

    predicteur.predire(DemandePrevision(produit=PRODUIT_15MIN, instant=INSTANT))

    assert sorted(predicteur.modeles_charges()) == ["lgbm_15min"]
    assert "lgbm_heure" not in predicteur.modeles_charges()


def test_15bis_le_modele_n_est_charge_qu_une_fois(predicteur_15min):
    """15. Deux appels rendent le MEME objet : le batch de P6 reste tenable."""
    predicteur_15min.predire(DemandePrevision(produit=PRODUIT_15MIN, instant=INSTANT))
    premier = predicteur_15min.modeles_charges()["lgbm_15min"]
    predicteur_15min.predire(DemandePrevision(produit=PRODUIT_15MIN, instant=INSTANT))
    second = predicteur_15min.modeles_charges()["lgbm_15min"]

    assert premier is second


# --- 4. La valeur est un reel fini, et positive ------------------------------


def test_4_prediction_numerique_et_finie(predicteur_15min, predicteur_heure):
    """4. Ni NaN, ni inf, ni tableau : un flottant Python."""
    for predicteur, produit, instant in (
        (predicteur_15min, PRODUIT_15MIN, INSTANT),
        (predicteur_heure, PRODUIT_HEURE, INSTANT_HEURE),
    ):
        valeur = predicteur.predire(
            DemandePrevision(produit=produit, instant=instant)
        ).prediction

        assert isinstance(valeur, float)
        assert np.isfinite(valeur)
        # Consequence de `objective=poisson` : lien inverse exponentiel, donc
        # sortie strictement positive. Ce n'est PAS un ecretage — aucun
        # `max(0, .)` n'est applique ; c'est une propriete de l'artefact, et
        # ce test la constate pour que sa perte soit visible.
        assert valeur > 0.0


# --- 5. Le ResultatPrevision est correctement construit ----------------------


def test_5_resultat_correctement_construit(predicteur_15min):
    """5. Les quatre niveaux du contrat sont renseignes et coherents."""
    demande = DemandePrevision(produit=PRODUIT_15MIN, instant=INSTANT)
    resultat = predicteur_15min.predire(demande)

    assert resultat.produit == PRODUIT_15MIN          # identite
    assert resultat.instant == INSTANT
    assert resultat.strategie_code == "lgbm_15min"    # routage
    assert resultat.maille == "15min"
    assert resultat.statut == "ok"                    # etat
    ligne = resultat.en_ligne()
    assert ligne["slot_start"] == INSTANT
    assert ligne["prediction"] == resultat.prediction


# --- 6, 7, 8. Les autres branches sont INCHANGEES ---------------------------


def test_6_produit_hors_perimetre_ne_produit_aucune_prediction(panel):
    """6. Comportement P2 inchange : `None`, un statut, un message. Jamais 0."""
    predicteur = Predicteur(
        tables_agregees={"15min": _table_15min(panel, PRODUIT_15MIN, INSTANT)}
    )
    resultat = predicteur.predire(
        DemandePrevision(produit=PRODUIT_HORS_PERIMETRE, instant=INSTANT.normalize())
    )

    assert resultat.statut == "hors_perimetre"
    assert resultat.prediction is None
    assert resultat.message
    # Le hors-perimetre ne doit declencher AUCUNE lecture d'artefact.
    assert predicteur.modeles_charges() == {}


def test_7_produit_classe2_conserve_le_comportement_p4():
    """7. Une regle gelee n'est pas passee par LightGBM et ne charge rien.

    Le predicteur est construit SANS `tables_agregees` : si la branche ML
    avait capture ce produit, le refus porterait sur la table manquante.
    """
    jours = pd.date_range("2026-01-01", "2026-04-30", freq="D")
    historique = pd.DataFrame(
        {
            "produit": PRODUIT_CLASSE2,
            "date": jours,
            "nb_transactions": np.arange(len(jours), dtype=float) % 5,
        }
    )
    predicteur = Predicteur(historique=historique)
    entree = predicteur.strategie_de(PRODUIT_CLASSE2)

    resultat = predicteur.predire(
        DemandePrevision(produit=PRODUIT_CLASSE2, instant=pd.Timestamp("2026-04-30"))
    )

    assert entree.strategie_code == "mm56"
    assert resultat.strategie_code == entree.strategie_code
    assert resultat.maille == "jour"
    assert predicteur.modeles_charges() == {}, "une regle gelee ne lit aucun artefact"


def test_8_produit_inconnu_conserve_le_comportement_p1_p2(panel):
    """8. `predire` leve, `predire_lot` transforme en statut. Inchange."""
    predicteur = Predicteur(
        tables_agregees={"15min": _table_15min(panel, PRODUIT_15MIN, INSTANT)}
    )
    demande = DemandePrevision(produit="produit qui n existe pas", instant=INSTANT)

    with pytest.raises(ProduitInconnu):
        predicteur.predire(demande)

    (resultat,) = predicteur.predire_lot([demande])
    assert resultat.statut == "produit_inconnu"
    assert resultat.prediction is None


# --- 9 a 12. Les refus : jamais une valeur ----------------------------------


@pytest.mark.parametrize("jours", [7, 20, 27])
def test_9_historique_trop_court_refuse(panel, jours):
    """9. Sous 28 jours, aucun `ok` — et aucune feature comblee a zero."""
    table = _table_15min(panel, PRODUIT_15MIN, INSTANT, jours=jours)
    predicteur = Predicteur(tables_agregees={"15min": table})

    resultat = predicteur.predire(
        DemandePrevision(produit=PRODUIT_15MIN, instant=INSTANT)
    )

    assert resultat.statut == "historique_insuffisant"
    assert resultat.prediction is None
    assert resultat.message and "jours" in resultat.message


def test_10_fuite_temporelle_refusee(panel):
    """10. Une table contenant la cible est refusee, pas exploitee.

    C'est le scenario qui compte : si l'observation de `t` etait lue, la
    prevision serait excellente et FAUSSE, et rien ne le signalerait.
    """
    table = _table_15min(panel, PRODUIT_15MIN, INSTANT)
    fuite = pd.DataFrame(
        {
            "produit": [PRODUIT_15MIN],
            "slot_start": [INSTANT],
            "nbre_transaction": pd.array([999], dtype="Int32"),
        }
    )
    predicteur = Predicteur(
        tables_agregees={"15min": pd.concat([table, fuite], ignore_index=True)}
    )

    resultat = predicteur.predire(
        DemandePrevision(produit=PRODUIT_15MIN, instant=INSTANT)
    )

    assert resultat.prediction is None
    assert resultat.statut in ("donnees_invalides", "historique_insuffisant")


def test_10bis_perturber_la_cible_ne_change_pas_la_prevision(panel):
    """10. Verification par PERTURBATION de la propriete anti-fuite.

    Le controle precedent refuse une table qui contient `t`. Celui-ci verifie
    la propriete complementaire, et plus forte : la valeur du dernier creneau
    OBSERVE, lui, change bien la prevision — donc l'historique est reellement
    lu — tandis qu'aucune information de `t` n'y entre, par construction.
    """
    table = _table_15min(panel, PRODUIT_15MIN, INSTANT)
    reference = Predicteur(tables_agregees={"15min": table}).predire(
        DemandePrevision(produit=PRODUIT_15MIN, instant=INSTANT)
    )

    perturbee = table.copy()
    dernier = perturbee["slot_start"].max()
    perturbee.loc[perturbee["slot_start"] == dernier, "nbre_transaction"] = 5000
    modifiee = Predicteur(tables_agregees={"15min": perturbee}).predire(
        DemandePrevision(produit=PRODUIT_15MIN, instant=INSTANT)
    )

    assert modifiee.prediction != reference.prediction, (
        "le dernier creneau observe doit influencer la prevision, sans quoi "
        "l'historique n'est pas reellement lu"
    )


def test_11_12_chemin_features_ferme(panel):
    """11-12. Le chemin `features=` est FERME (correction P7-1).

    Ces deux tests verifiaient auparavant qu'un vecteur ampute (11) ou portant
    une modalite inconnue (12) ressortait en statut `features_invalides`. Ils
    exercaient donc le parametre `features=`, que l'audit P7 a montre
    structurellement faux : il n'etait pas decoupe par produit et contournait
    masque d'anomalies, fraicheur, profondeur et anti-fuite.

    La propriete qu'ils protegeaient — un vecteur non conforme ne devient
    jamais une valeur — est desormais garantie plus fortement : AUCUN vecteur
    fourni n'est accepte, conforme ou non. Les memes deux vecteurs sont
    conserves ici pour verifier que ni l'ampute ni le falsifie ne passent.
    """
    modele = charger_modele("lgbm_15min")
    attendu = _reference_entrainement(PRODUIT_15MIN, INSTANT, modele)
    ampute = attendu[modele.features].drop(columns=["lag_1"])
    falsifie = attendu[modele.features].copy()
    falsifie["produit"] = falsifie["produit"].astype("object")
    falsifie.loc[:, "produit"] = "produit jamais vu a l entrainement"
    conforme = attendu[modele.features].copy()

    predicteur = Predicteur(
        tables_agregees={"15min": _table_15min(panel, PRODUIT_15MIN, INSTANT)}
    )
    demande = DemandePrevision(produit=PRODUIT_15MIN, instant=INSTANT)

    for vecteur in (ampute, falsifie, conforme):
        with pytest.raises(NotImplementedError, match="P7-1"):
            predicteur.predire(demande, features=vecteur)
        with pytest.raises(NotImplementedError, match="P7-1"):
            predicteur.predire_lot([demande], features=vecteur)


# --- 13. Un NaN legitime n'empeche pas de servir -----------------------------


def test_13_nan_legitime_autorise_le_scoring(predicteur_15min, config):
    """13. Les NaN de CONCEPTION passent, sans etre combles.

    Hors Ramadan, `jour_de_ramadan` et `part_de_ramadan` valent NA par
    construction (`calendar_features`), et le modele a ETE ENTRAINE avec.
    Refuser sur ces NaN interdirait toute prevision la quasi-totalite de
    l'annee ; les combler presenterait au modele une valeur qu'il n'a jamais
    associee a cette situation.
    """
    modele = predicteur_15min.modele_du_produit(PRODUIT_15MIN)
    grille = predicteur_15min.grille_preparee("15min", INSTANT)
    from src.inference.features_inference import construire_features

    vecteur, rapport = construire_features(
        grille, PRODUIT_15MIN, INSTANT, "15min", modele, config
    )

    assert rapport.features_nan, "le cas nominal porte bien des NaN legitimes"
    assert vecteur[rapport.features_nan].isna().all().all(), (
        "aucun NaN legitime ne doit avoir ete comble"
    )

    resultat = predicteur_15min.predire(
        DemandePrevision(produit=PRODUIT_15MIN, instant=INSTANT)
    )
    assert resultat.statut == "ok"


# --- 14. Calendrier hors couverture : DECISION A ----------------------------


def test_14_calendrier_hors_couverture_avertit_mais_sert(panel, monkeypatch, caplog):
    """14. DECISION A : hors couverture, on AVERTIT et on continue.

    Trois proprietes sont verifiees ensemble, parce qu'aucune ne suffit :

      * la prevision SORT (statut `ok`, valeur presente) — c'est la decision A,
        et non un refus ;
      * l'avertissement est TRACE dans le resultat (`message`), donc il survit
        au journal et atteint la table de previsions ;
      * il est aussi journalise, par le mecanisme deja en place en P5-C/P5-F.

    Le defaut de couverture est simule en retrecissant le referentiel
    calendaire, et non en avancant l'instant au-dela des donnees reelles : on
    teste la POLITIQUE, sans dependre de la date du jour ni ouvrir le test
    scelle.
    """
    import logging

    from src.calendar import calendrier_maroc

    referentiel = calendrier_maroc.charger_referentiel_calendaire(
        load_config("config/config.yaml")
    )
    tronque = referentiel[referentiel["date_fin"] < pd.Timestamp("2026-01-01")]
    assert not tronque.empty, "le referentiel tronque doit rester exploitable"

    predicteur = Predicteur(
        tables_agregees={"15min": _table_15min(panel, PRODUIT_15MIN, INSTANT)},
        referentiel_calendaire=tronque,
    )

    with caplog.at_level(logging.WARNING):
        resultat = predicteur.predire(
            DemandePrevision(produit=PRODUIT_15MIN, instant=INSTANT)
        )

    assert resultat.statut == "ok", "decision A : le defaut de couverture ne bloque pas"
    assert resultat.prediction is not None
    assert resultat.message and "couverture calendaire" in resultat.message.lower()
    assert any(
        "couverture calendaire" in enregistrement.message.lower()
        for enregistrement in caplog.records
    ), "l'avertissement doit rester visible dans le journal"


def test_14bis_calendrier_couvert_ne_produit_aucun_message(predicteur_15min):
    """14. Symetrique : sans defaut, aucun message parasite n'est fabrique."""
    resultat = predicteur_15min.predire(
        DemandePrevision(produit=PRODUIT_15MIN, instant=INSTANT)
    )

    assert resultat.statut == "ok"
    assert resultat.message is None


# --- Test de reference : egalite avec l'entrainement ------------------------


def test_reference_prediction_identique_a_l_entrainement(panel):
    """LE test de P5-G : le predicteur rend la valeur de l'entrainement.

    Ce test est la raison d'etre de tous les autres. Il porte sur une
    observation REELLE choisie pour que la comparaison soit licite :

      * `versement propre` est actif et a un historique profond a cette date ;
      * il ne porte AUCUN creneau masque par le referentiel d'anomalies sur la
        fenetre utilisee — sur un produit masque, l'entrainement calcule ses
        moyennes glissantes en IGNORANT les creneaux mis a NA, alors que
        l'inference les recoit a leur valeur brute, et les deux divergeraient
        legitimement (RAPPORT P5-C, probleme n.2) ;
      * la date est couverte par le referentiel calendaire ;
      * elle est anterieure au split : le test scelle n'est pas ouvert.

    P5-C avait etabli la propriete sur le VECTEUR (47/47 features identiques)
    et sur `booster.predict` appele directement. P5-G la reetablit a travers
    le chemin de SERVICE complet — routage, preparation, features, alignement,
    scoring — ce qui est la seule facon de prouver qu'aucune de ces couches
    n'a introduit de decalage.

    L'egalite exigee est stricte (`rel=1e-9`) : ce n'est pas une comparaison de
    performance, c'est un controle d'identite de calcul.
    """
    modele = charger_modele("lgbm_15min")
    attendu = _reference_entrainement(PRODUIT_15MIN, INSTANT, modele)
    assert len(attendu) == 1, "l'instant de reference doit exister a l'entrainement"

    entrainement = float(
        np.asarray(modele.booster.predict(attendu[modele.features])).ravel()[0]
    )

    predicteur = Predicteur(
        tables_agregees={"15min": _table_15min(panel, PRODUIT_15MIN, INSTANT)}
    )
    resultat = predicteur.predire(
        DemandePrevision(produit=PRODUIT_15MIN, instant=INSTANT)
    )

    assert resultat.statut == "ok"
    assert resultat.prediction == pytest.approx(entrainement, rel=1e-9)


def test_reference_47_features_identiques_par_le_chemin_de_service(panel, config):
    """Complement du precedent : l'egalite tient feature par feature.

    Une egalite de PREVISION pourrait theoriquement masquer deux ecarts qui se
    compensent. On verifie donc les 47 valeurs, en passant par la grille que le
    PREDICTEUR a preparee — et non par un appel direct a P5-C.
    """
    from src.inference.features_inference import construire_features

    modele = charger_modele("lgbm_15min")
    attendu = _reference_entrainement(PRODUIT_15MIN, INSTANT, modele)

    predicteur = Predicteur(
        tables_agregees={"15min": _table_15min(panel, PRODUIT_15MIN, INSTANT)}
    )
    grille = predicteur.grille_preparee("15min", INSTANT)
    vecteur, _ = construire_features(
        grille, PRODUIT_15MIN, INSTANT, "15min", modele, config
    )

    assert list(vecteur.columns) == modele.features
    ecarts = []
    for colonne in modele.features:
        obtenu, cible = vecteur[colonne].iloc[0], attendu[colonne].iloc[0]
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


# --- Garde-fous de la couche de scoring elle-meme ---------------------------


def test_absence_de_table_agregee_est_un_refus_explicite():
    """Servir un produit ML sans historique injecte ne fabrique rien.

    Ce module ne lit AUCUNE source de donnees : la lecture BD est le sujet de
    P6. L'oubli doit donc etre dit, pas comble.
    """
    predicteur = Predicteur()
    resultat = predicteur.predire(
        DemandePrevision(produit=PRODUIT_15MIN, instant=INSTANT)
    )

    assert resultat.statut == "donnees_invalides"
    assert resultat.prediction is None
    assert "tables_agregees" in resultat.message


def test_sortie_lightgbm_non_finie_est_un_incident(panel, monkeypatch):
    """Une sortie non finie leve, elle n'est ni corrigee ni servie."""
    predicteur = Predicteur(
        tables_agregees={"15min": _table_15min(panel, PRODUIT_15MIN, INSTANT)}
    )
    modele = predicteur.modele_pour("lgbm_15min")
    monkeypatch.setattr(
        modele.booster, "predict", lambda *a, **k: np.array([np.nan])
    )

    with pytest.raises(ErreurPrediction, match="non finie"):
        predicteur.predire(DemandePrevision(produit=PRODUIT_15MIN, instant=INSTANT))


def test_sortie_lightgbm_negative_est_un_incident(panel, monkeypatch):
    """Une sortie negative signale un artefact douteux : elle n'est PAS rabotee.

    Sous `objective=poisson`, le lien inverse est exponentiel et la sortie ne
    peut pas etre negative. Un `max(0, .)` masquerait donc un artefact qui
    n'est pas celui que ses metadonnees decrivent — exactement le scenario que
    P3 existe pour rendre impossible.
    """
    predicteur = Predicteur(
        tables_agregees={"15min": _table_15min(panel, PRODUIT_15MIN, INSTANT)}
    )
    modele = predicteur.modele_pour("lgbm_15min")
    monkeypatch.setattr(modele.booster, "predict", lambda *a, **k: np.array([-3.5]))

    with pytest.raises(ErreurPrediction, match="NEGATIVE"):
        predicteur.predire(DemandePrevision(produit=PRODUIT_15MIN, instant=INSTANT))


def test_echec_lightgbm_ne_fabrique_aucune_valeur(panel, monkeypatch):
    """Un `predict` qui echoue leve : jamais de prevision de remplacement."""
    predicteur = Predicteur(
        tables_agregees={"15min": _table_15min(panel, PRODUIT_15MIN, INSTANT)}
    )
    modele = predicteur.modele_pour("lgbm_15min")

    def refuse(*args, **kwargs):
        raise RuntimeError("panne simulee du Booster")

    monkeypatch.setattr(modele.booster, "predict", refuse)

    with pytest.raises(ErreurPrediction, match="refuse le vecteur"):
        predicteur.predire(DemandePrevision(produit=PRODUIT_15MIN, instant=INSTANT))


def test_aucun_refus_ne_devient_zero(panel):
    """Invariant transverse : aucun statut non-`ok` ne porte de valeur.

    C'est le contrat zero/NaN applique a la couche de service, verifie sur
    l'ensemble des situations de refus que P5-G sait produire.
    """
    situations = [
        Predicteur().predire(
            DemandePrevision(produit=PRODUIT_15MIN, instant=INSTANT)
        ),
        Predicteur(
            tables_agregees={"15min": _table_15min(panel, PRODUIT_15MIN, INSTANT, jours=10)}
        ).predire(DemandePrevision(produit=PRODUIT_15MIN, instant=INSTANT)),
        Predicteur(
            tables_agregees={"15min": _table_15min(panel, PRODUIT_15MIN, INSTANT)}
        ).predire(
            DemandePrevision(produit=PRODUIT_HORS_PERIMETRE, instant=INSTANT.normalize())
        ),
    ]

    for resultat in situations:
        assert resultat.statut != "ok"
        assert resultat.prediction is None, "un refus ne devient jamais une valeur"
        assert resultat.message
