"""Tests de l'evaluation finale de la Classe 2 — etat APRES ouverture du test.

Complement de ``tests/test_audit_final_classe2.py``, qui verrouille l'etat
AVANT ouverture. La separation est deliberee :

* les controles d'ANTERIORITE (« aucun resultat de test prealable ») valent
  avant l'evaluation et basculent naturellement apres ;
* les controles de cette suite valent apres, et verifient que rien n'a bouge
  PENDANT l'evaluation.

Aucun test ici ne pretend que le test est encore ferme. L'audit expose son etat
temporel via ``rapport.test_deja_ouvert`` plutot que de le dissimuler.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.models import audit_final_classe2 as audit
from src.models import evaluate_final_classe2 as E
from src.models import validate_retour_cash_express as R
from src.models import validate_subgroup_B as B

RACINE = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def evaluation():
    return E.executer_evaluation()


@pytest.fixture(scope="module")
def tableau(evaluation):
    return E.synthese(evaluation)


# --- Les trois bonnes strategies ont ete utilisees -----------------------------


def test_exactement_trois_strategies_evaluees(evaluation):
    assert len(E.STRATEGIES) == 3
    assert len(evaluation["par_produit"]) == 3


@pytest.mark.parametrize(
    ("produit", "nom_court", "libelle"),
    [
        ("Virement re\xe7u", "regle_paie", "r\xe8gle paie mensuelle"),
        ("Annulation cash express", "mm7", "MM7"),
        ("Retour Cash Express", "mm56", "MM56 glissante"),
    ],
)
def test_chaque_produit_a_recu_sa_strategie_gelee(evaluation, produit, nom_court, libelle):
    strategie = evaluation["par_produit"][produit]["strategie"]
    assert strategie.nom_court == nom_court
    assert strategie.libelle == libelle
    # La methode notee dans les resultats est bien celle de la strategie.
    methodes = set(evaluation["par_produit"][produit]["resultats"]["methode"])
    assert nom_court in methodes


def test_la_fonction_gelee_est_celle_du_module_de_strategie():
    """Aucune formule n'est redefinie dans le module d'evaluation."""
    feries: set[pd.Timestamp] = set()
    assert E.fonction_gelee(E.STRATEGIES[1], feries) is B.regle_moyenne_mobile
    assert E.fonction_gelee(E.STRATEGIES[2], feries) is R.MM56_CONVENTION_GELEE


# --- MM56 = convention glissante ----------------------------------------------


def test_mm56_utilisee_est_la_convention_glissante():
    assert R.MM56_CONVENTION_GELEE is R.mm56_glissante
    assert R.MM56_CONVENTION_GELEE is not R.mm56_constante_du_pli


def test_les_previsions_mm56_du_test_sont_reproductibles_par_la_glissante(evaluation):
    """Recalcul independant : la prevision publiee EST la glissante."""
    serie = evaluation["series"]["Retour Cash Express"]
    attendu = R.mm56_glissante(serie).loc[E.DEBUT_TEST : E.FIN_TEST]
    obtenu = evaluation["par_produit"]["Retour Cash Express"]["detail"].set_index("date")["prevu"]
    pd.testing.assert_series_equal(
        attendu.reset_index(drop=True),
        obtenu.reset_index(drop=True),
        check_names=False,
    )


def test_le_gain_de_developpement_de_reference_reste_898(evaluation):
    strategie = evaluation["par_produit"]["Retour Cash Express"]["strategie"]
    assert strategie.gain_developpement == 0.0898


# --- Dates du test -------------------------------------------------------------


def test_les_bornes_du_test_sont_celles_du_projet():
    assert E.DEBUT_TEST == pd.Timestamp("2026-05-18")
    assert E.FIN_TEST == pd.Timestamp("2026-07-27")


def test_le_test_charge_couvre_exactement_la_periode_attendue(evaluation):
    test = evaluation["test"]
    assert test["date"].min() == E.DEBUT_TEST
    assert test["date"].max() == E.FIN_TEST


@pytest.mark.parametrize("produit", [s.produit for s in E.STRATEGIES])
def test_les_predictions_couvrent_exactement_les_71_jours(evaluation, produit):
    detail = evaluation["par_produit"][produit]["detail"]
    assert len(detail) == 71
    assert detail["date"].min() == E.DEBUT_TEST
    assert detail["date"].max() == E.FIN_TEST
    # Grille contigue, sans trou.
    assert detail["date"].diff().dropna().eq(pd.Timedelta(days=1)).all()


@pytest.mark.parametrize("produit", [s.produit for s in E.STRATEGIES])
def test_aucune_date_hors_test_n_est_notee(evaluation, produit):
    detail = evaluation["par_produit"][produit]["detail"]
    assert (detail["date"] >= E.DEBUT_TEST).all()
    assert (detail["date"] <= E.FIN_TEST).all()


# --- Aucune information du test n'a servi a regler quoi que ce soit -------------


def test_l_alpha_du_lissage_est_ajuste_sur_le_developpement_seul(evaluation):
    """Un alpha ajuste sur le test avantagerait une baseline d'une info future."""
    from src.models import baseline

    config = evaluation["config"]
    parametres = config["baselines"]["lissage_exponentiel"]
    for produit, bloc in evaluation["par_produit"].items():
        serie = evaluation["series"][produit]
        train = serie.loc[: E.DEBUT_TEST - pd.Timedelta(days=1)]
        attendu, _ = baseline.ajuster_alpha(
            train,
            [float(a) for a in parametres["alphas"]],
            str(parametres.get("critere_ajustement", "rmse")),
        )
        assert bloc["alpha"] == attendu


def test_le_denominateur_mase_est_calcule_sur_le_developpement(evaluation):
    for bloc in evaluation["par_produit"].values():
        assert bloc["denominateur"]["statut"] == "exploitable"
        # n = taille du developpement, pas des 71 jours de test.
        assert bloc["denominateur"]["n"] > 400


def test_les_previsions_ne_dependent_pas_du_futur_du_test(evaluation):
    """Perturber la fin du test ne change aucune prevision anterieure."""
    for produit, bloc in evaluation["par_produit"].items():
        strategie = bloc["strategie"]
        serie = evaluation["series"][produit]
        regle = E.fonction_gelee(strategie, evaluation["feries"])

        reference = regle(serie).loc[E.DEBUT_TEST : E.FIN_TEST]
        perturbee = serie.copy()
        coupure = pd.Timestamp("2026-07-01")
        perturbee.loc[coupure:] = perturbee.loc[coupure:] + 1e6
        apres = regle(perturbee).loc[E.DEBUT_TEST : E.FIN_TEST]

        avant = pd.Timestamp("2026-06-30")
        assert reference.loc[:avant].equals(apres.loc[:avant]), produit


# --- Reproductibilite des metriques -------------------------------------------


def test_deux_executions_donnent_les_memes_metriques(tableau):
    """Aucune source d'alea : la seconde execution doit etre identique."""
    seconde = E.synthese(E.executer_evaluation())
    pd.testing.assert_frame_equal(tableau, seconde)


@pytest.mark.parametrize("produit", [s.produit for s in E.STRATEGIES])
def test_le_gain_publie_se_recalcule_depuis_les_mae(evaluation, produit):
    from src.evaluation import metrics

    bloc = evaluation["par_produit"][produit]
    assert bloc["gain_test"] == pytest.approx(
        metrics.gain_relatif(bloc["mae_baseline"], bloc["mae_test"])
    )


def test_la_baseline_de_decision_est_la_moyenne_mobile_4_semaines(evaluation):
    assert E.BASELINE_DECISION == "moyenne_mobile_4s"
    for bloc in evaluation["par_produit"].values():
        assert E.BASELINE_DECISION in set(bloc["resultats"]["methode"])


def test_les_cinq_baselines_officielles_sont_presentes_sans_ajout(evaluation):
    """Aucune baseline n'est ajoutee apres coup pour flatter un resultat."""
    attendues = {
        "zero", "persistance", "naif_saisonnier",
        "moyenne_mobile_4s", "lissage_exponentiel",
    }
    for bloc in evaluation["par_produit"].values():
        methodes = set(bloc["resultats"]["methode"])
        assert attendues <= methodes
        assert len(methodes) == len(attendues) + 1  # + la strategie du produit


def test_les_metriques_officielles_sont_toutes_produites(evaluation):
    attendues = {"mae", "rmse", "mase", "rmsse", "biais"}
    for bloc in evaluation["par_produit"].values():
        assert attendues <= set(bloc["resultats"].columns)
        assert bloc["resultats"][sorted(attendues)].notna().all().all()


# --- Le verdict de developpement n'est pas reecrit par le test -----------------


def test_le_verdict_de_developpement_d_annulation_ce_reste_b(evaluation):
    """Un bon resultat au test ne transforme pas retroactivement un B en A."""
    strategie = evaluation["par_produit"]["Annulation cash express"]["strategie"]
    assert strategie.verdict_developpement == "B"
    assert strategie.plis_gagnes == 2


def test_les_verdicts_de_developpement_sont_ceux_du_gel(tableau):
    verdicts = dict(zip(tableau["produit"], tableau["verdict_developpement"], strict=True))
    assert verdicts == {
        "Virement re\xe7u": "A",
        "Annulation cash express": "B",
        "Retour Cash Express": "A",
    }


def test_les_chiffres_de_developpement_ne_sont_pas_recalcules_depuis_le_test(tableau):
    """Les colonnes _dev viennent du gel, pas d'un recalcul sur le test."""
    dev = dict(zip(tableau["produit"], tableau["gain_dev"], strict=True))
    assert dev["Virement re\xe7u"] == 0.8494
    assert dev["Annulation cash express"] == 0.0586
    assert dev["Retour Cash Express"] == 0.0898


# --- Integrite des artefacts ---------------------------------------------------


def test_les_fichiers_de_strategie_sont_intacts_apres_evaluation():
    """SHA-256 releves dans reports/audit_final_classe2.md, avant ouverture."""
    attendus = {
        "src/models/validate_subgroup_B.py":
            "cd531a6be0e20440692d7b9355dc0b7178f075c223b2d43c6febfb5e6dc2fdb5",
        "src/models/validate_retour_cash_express.py":
            "ba9a13933f72b60b037f13583762d8c1a137a4cfb40beaaf90ee293892591d17",
        "src/models/baseline.py":
            "cefb22b3a7ea7731869bed4b3b645d4db3235cb2f9baa914015641588c68e427",
        "src/evaluation/metrics.py":
            "b4dc9b2d4dce93abd766dcbc6766c23a003c7381d9124f3b5c09d62ffba66152",
        "reports/harmonisation_classe2.md":
            "509d6c3d5e14254a459108adf3b4e199247579f68ee105e3ea298db223c5f187",
    }
    condensats = audit.condensats_suivis()
    for fichier, attendu in attendus.items():
        assert condensats[fichier] == attendu, f"{fichier} a change depuis le gel"


def test_l_audit_reste_go_apres_evaluation():
    """L'integrite des strategies ne depend pas de l'ouverture du test."""
    rapport, _ = audit.executer_audit()
    assert rapport.verdict == "GO", [
        (c.check, c.libelle, c.detail) for c in rapport.bloquantes
    ]


def test_l_audit_declare_honnetement_que_le_test_est_ouvert():
    """Les controles d'anteriorite ne sont pas falsifies pour cacher l'ouverture."""
    rapport, _ = audit.executer_audit()
    assert rapport.test_deja_ouvert is True
    assert len(rapport.anteriorite) == 3
    # Ils ne bloquent pas le verdict : ils informent.
    assert all(c.gravite == "anteriorite" for c in rapport.anteriorite)


@pytest.mark.parametrize(
    "artefact",
    [
        "data/processed/evaluation_finale_classe2_predictions.csv",
        "data/processed/evaluation_finale_classe2_metriques.csv",
        "data/processed/evaluation_finale_classe2_synthese.csv",
        "reports/evaluation_finale_classe2.md",
        "reports/audit_final_classe2.md",
        "notebooks/16_evaluation_finale_classe2.ipynb",
    ],
)
def test_les_artefacts_de_l_evaluation_existent(artefact):
    assert (RACINE / artefact).exists(), artefact


def test_le_fichier_de_predictions_couvre_les_trois_produits_sur_71_jours():
    chemin = RACINE / "data" / "processed" / "evaluation_finale_classe2_predictions.csv"
    predictions = pd.read_csv(chemin, parse_dates=["date"])
    assert len(predictions) == 213  # 3 produits x 71 jours
    assert predictions["produit"].nunique() == 3
    assert predictions["date"].min() == E.DEBUT_TEST
    assert predictions["date"].max() == E.FIN_TEST


# --- Motif d'ouverture ---------------------------------------------------------


def test_le_motif_d_ouverture_est_explicite():
    assert "EVALUATION FINALE CLASSE 2" in E.MOTIF_OUVERTURE
    assert E.MOTIF_OUVERTURE.strip()


def test_charger_test_refuse_sans_confirmation_explicite(evaluation):
    """Le garde-fou du projet reste actif : le test n'est pas ouvrable par erreur."""
    from src.models import data_preparation as prep

    with pytest.raises(PermissionError):
        prep.charger_test(evaluation["config"], evaluation["test"])

    with pytest.raises(PermissionError):
        prep.charger_test(
            evaluation["config"], evaluation["test"],
            je_confirme_evaluation_finale=True, motif="",
        )
