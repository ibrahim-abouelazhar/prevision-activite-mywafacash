"""Evaluation finale de la Classe 2 sur le test scelle — OUVERTURE UNIQUE.

    python -m src.models.evaluate_final_classe2

Ce module est le SEUL de la Classe 2 a appeler
:func:`data_preparation.charger_test`, derriere sa confirmation explicite et
avec un motif journalise. Il ne s'execute qu'apres le GO de
:mod:`src.models.audit_final_classe2`.

AUCUNE STRATEGIE N'EST DEFINIE ICI
-----------------------------------
Les trois regles sont importees telles qu'elles ont ete gelees :

* ``validate_subgroup_B.regle_paie_mensuelle`` — Virement recu ;
* ``validate_subgroup_B.regle_moyenne_mobile`` (k=7) — Annulation cash express ;
* ``validate_retour_cash_express.MM56_CONVENTION_GELEE`` — Retour Cash Express.

Ce module ne contient donc aucune formule : il assemble, applique et mesure.
Aucun parametre n'est ajuste sur le test, aucune fenetre n'est rebalayee, aucune
baseline n'est ajoutee.

POURQUOI LES REGLES TOURNENT SUR LA SERIE COMPLETE
---------------------------------------------------
MM56 a besoin de 56 jours d'historique pour predire le 2026-05-18. Cet
historique est du DEVELOPPEMENT, deja vu — l'utiliser n'est pas une fuite, c'est
la condition normale d'une prevision en production. Les regles sont donc
calculees sur la concatenation developpement + test, puis **seules les dates du
test sont notees**. La causalite garantit que la prevision de la date ``t`` ne
depend que de ``y(< t)`` : aucune valeur du test n'influence une prevision
anterieure a elle-meme.

L'alpha du lissage exponentiel, lui, est ajuste sur le DEVELOPPEMENT SEUL —
l'ajuster sur le test serait une fuite qui avantagerait une baseline.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation import metrics
from src.models import baseline
from src.models import data_preparation as prep
from src.models import validate_retour_cash_express as R
from src.models import validate_subgroup_B as B

logger = logging.getLogger(__name__)

RACINE = Path(__file__).resolve().parents[2]

# Motif journalise a l'ouverture du test scelle. `charger_test` l'exige.
MOTIF_OUVERTURE = "EVALUATION FINALE CLASSE 2 - ouverture unique apres gel"

DEBUT_TEST = pd.Timestamp("2026-05-18")
FIN_TEST = pd.Timestamp("2026-07-27")

# Baseline metier du projet : la barre de decision, pas un adversaire de
# circonstance. Elle est celle du developpement, non choisie apres coup.
BASELINE_DECISION = "moyenne_mobile_4s"


@dataclass(frozen=True)
class Strategie:
    """Une strategie gelee, telle qu'elle sort de l'harmonisation."""

    produit: str
    libelle: str
    nom_court: str
    verdict_developpement: str
    gain_developpement: float
    plis_gagnes: int
    mae_developpement: float
    mase_developpement: float


# Les trois decisions gelees (reports/harmonisation_classe2.md §14). Les chiffres
# de developpement sont recopies ici pour la comparaison dev -> test ; ils ne
# sont jamais recalcules a partir du test.
STRATEGIES: tuple[Strategie, ...] = (
    Strategie(
        produit="Virement re\xe7u",
        libelle="r\xe8gle paie mensuelle",
        nom_court="regle_paie",
        verdict_developpement="A",
        gain_developpement=0.8494,
        plis_gagnes=4,
        mae_developpement=976.0,
        mase_developpement=0.135,
    ),
    Strategie(
        produit="Annulation cash express",
        libelle="MM7",
        nom_court="mm7",
        verdict_developpement="B",
        gain_developpement=0.0586,
        plis_gagnes=2,
        mae_developpement=2.563,
        mase_developpement=0.943,
    ),
    Strategie(
        produit="Retour Cash Express",
        libelle="MM56 glissante",
        nom_court="mm56",
        # Convention GELEE = glissante. Le +11,41 % de la convention constante
        # n'est PAS le resultat de la strategie finale.
        verdict_developpement="A",
        gain_developpement=0.0898,
        plis_gagnes=4,
        mae_developpement=0.8463,
        mase_developpement=1.1845,
    ),
)


def fonction_gelee(strategie: Strategie, feries: set[pd.Timestamp]):
    """Retourne la regle gelee du produit. Aucune n'est definie ici."""
    if strategie.nom_court == "regle_paie":
        return lambda serie: B.regle_paie_mensuelle(serie, feries)
    if strategie.nom_court == "mm7":
        return B.regle_moyenne_mobile
    if strategie.nom_court == "mm56":
        return R.MM56_CONVENTION_GELEE
    raise KeyError(f"Strategie inconnue : {strategie.nom_court!r}")


# --- Ouverture unique du test -------------------------------------------------


def charger_serie_complete(config: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Ouvre le test **une fois** et retourne (developpement, test).

    C'est le seul point du module ou le test est lu. Le motif est journalise en
    WARNING par ``charger_test`` afin qu'un relecteur puisse compter les
    ouvertures a posteriori.
    """
    df = prep.charger_variables(config, "jour")
    developpement = prep.decouper_developpement(config, df)
    test = prep.charger_test(
        config, df, je_confirme_evaluation_finale=True, motif=MOTIF_OUVERTURE
    )
    return developpement, test


def serie_continue(developpement: pd.DataFrame, test: pd.DataFrame, produit: str) -> pd.Series:
    """Serie journaliere du produit sur developpement + test, grille contigue.

    La concatenation precede la reindexation : une grille reconstruite par
    morceaux laisserait un trou a la frontiere, et le ``shift(1)`` designerait
    alors la mauvaise date le 2026-05-18.
    """
    complet = pd.concat([developpement, test], ignore_index=True)
    return B.serie_journaliere(complet, produit)


# --- Prevision et notation ----------------------------------------------------


def previsions_du_test(
    serie_complete: pd.Series, strategie: Strategie, feries: set[pd.Timestamp]
) -> pd.Series:
    """Previsions de la regle gelee, restreintes a la fenetre de test.

    La regle est appliquee a la serie complete (l'historique de developpement
    est necessaire et legitime), puis tronquee au test.
    """
    regle = fonction_gelee(strategie, feries)
    return regle(serie_complete).loc[DEBUT_TEST:FIN_TEST]


def denominateur_du_test(serie_complete: pd.Series, config: dict) -> dict:
    """MASE : naif saisonnier periode 7, calcule sur le DEVELOPPEMENT.

    Convention officielle du projet — le denominateur se calcule sur
    l'entrainement, jamais sur la fenetre evaluee. Ici l'« entrainement » du test
    est l'integralite du developpement.
    """
    periode = int(config["metriques"]["periode_saisonniere"]["jour"])
    seuil = float(config["metriques"]["seuil_denominateur_instable"])
    train = serie_complete.loc[: DEBUT_TEST - pd.Timedelta(days=1)]
    naif = baseline.prediction_naif_saisonnier(train, periode)
    return metrics.denominateur_mase(train, naif, seuil)


def evaluer_produit(
    serie_complete: pd.Series, strategie: Strategie, config: dict, feries: set[pd.Timestamp]
) -> dict:
    """Evalue la strategie gelee et les 5 baselines officielles sur le test.

    Aucune baseline n'est ajoutee, aucune n'est retiree : ce sont exactement
    celles du developpement.
    """
    diagnostic = denominateur_du_test(serie_complete, config)

    # Alpha ajuste sur le DEVELOPPEMENT seul. L'ajuster sur le test avantagerait
    # le lissage exponentiel d'une information qu'il n'aurait pas en production.
    parametres = config["baselines"]["lissage_exponentiel"]
    train = serie_complete.loc[: DEBUT_TEST - pd.Timedelta(days=1)]
    alpha, _ = baseline.ajuster_alpha(
        train,
        [float(a) for a in parametres["alphas"]],
        str(parametres.get("critere_ajustement", "rmse")),
    )

    previsions = B.calculer_baselines_jour(serie_complete, config, alpha=alpha)
    previsions[strategie.nom_court] = previsions_du_test(serie_complete, strategie, feries)

    reel = serie_complete.loc[DEBUT_TEST:FIN_TEST]

    lignes = []
    for methode in previsions.columns:
        prevu = previsions[methode].loc[DEBUT_TEST:FIN_TEST]
        mesures = metrics.evaluer(
            reel,
            prevu,
            denominateur=diagnostic["denominateur"],
            statut_denominateur=diagnostic["statut"],
            config=config,
        )
        lignes.append({
            "produit": strategie.produit,
            "methode": methode,
            "alpha_lissage": alpha if methode == "lissage_exponentiel" else np.nan,
            **mesures,
        })

    resultats = pd.DataFrame(lignes)

    mae_regle = float(resultats.loc[resultats["methode"] == strategie.nom_court, "mae"].iloc[0])
    mae_ref = float(resultats.loc[resultats["methode"] == BASELINE_DECISION, "mae"].iloc[0])

    detail = pd.DataFrame({
        "date": reel.index,
        "produit": strategie.produit,
        "reel": reel.to_numpy(),
        "prevu": previsions[strategie.nom_court].loc[DEBUT_TEST:FIN_TEST].to_numpy(),
        "baseline_mm4s": previsions[BASELINE_DECISION].loc[DEBUT_TEST:FIN_TEST].to_numpy(),
    }).assign(
        erreur=lambda t: t["prevu"] - t["reel"],
        erreur_absolue=lambda t: (t["prevu"] - t["reel"]).abs(),
        erreur_absolue_baseline=lambda t: (t["baseline_mm4s"] - t["reel"]).abs(),
    )

    return {
        "strategie": strategie,
        "resultats": resultats,
        "detail": detail,
        "alpha": alpha,
        "denominateur": diagnostic,
        "gain_test": metrics.gain_relatif(mae_ref, mae_regle),
        "mae_test": mae_regle,
        "mae_baseline": mae_ref,
    }


# --- Analyse specifique : jours de paie ---------------------------------------


def analyse_jours_de_paie(
    serie_complete: pd.Series, feries: set[pd.Timestamp], detail: pd.DataFrame
) -> pd.DataFrame:
    """Comportement de la regle paie sur les journees d'evenement du test.

    Point le plus expose de la Classe 2 : la convention du vendredi n'est
    verifiee que 6 fois sur 9 en developpement, et aucune de ses exceptions ne
    tombait dans un pli de validation.
    """
    est_paie = B.jours_de_paie(serie_complete.index, feries)
    dates_paie = serie_complete.index[est_paie.to_numpy()]
    dates_test = [d for d in dates_paie if DEBUT_TEST <= d <= FIN_TEST]

    indexe = detail.set_index("date")
    lignes = []
    for date in dates_test:
        # Le dernier jour ouvre brut du mois, avant application du report.
        mois = pd.date_range(date.to_period("M").start_time, date.to_period("M").end_time, freq="D")
        ouvres = mois[B.jours_ouvres(mois, feries).to_numpy()]
        dernier_ouvre = ouvres[-1] if len(ouvres) else pd.NaT

        ligne = indexe.loc[date] if date in indexe.index else None
        lignes.append({
            "date_predite": date,
            "jour_semaine": date.day_name(),
            "dernier_jour_ouvre": dernier_ouvre,
            "dernier_ouvre_est_vendredi": bool(
                pd.notna(dernier_ouvre) and dernier_ouvre.dayofweek == 4
            ),
            "report_applique": bool(pd.notna(dernier_ouvre) and date != dernier_ouvre),
            "reel": float(ligne["reel"]) if ligne is not None else np.nan,
            "prevu": float(ligne["prevu"]) if ligne is not None else np.nan,
            "erreur_absolue": float(ligne["erreur_absolue"]) if ligne is not None else np.nan,
            # Volume reellement observe le jour ouvre brut : dit si l'evenement
            # a eu lieu la ou la regle l'attendait.
            "reel_au_dernier_ouvre": (
                float(serie_complete.loc[dernier_ouvre])
                if pd.notna(dernier_ouvre) and dernier_ouvre in serie_complete.index
                else np.nan
            ),
        })
    return pd.DataFrame(lignes)


def pic_observe_du_mois(serie_complete: pd.Series, mois: pd.Period) -> pd.Series:
    """Date et volume du maximum observe dans un mois du test.

    Sert a constater si l'evenement de paie est tombe la ou la regle l'attendait.
    C'est un CONSTAT a posteriori, jamais une correction de la regle.
    """
    bloc = serie_complete.loc[
        max(mois.start_time, DEBUT_TEST) : min(mois.end_time, FIN_TEST)
    ].dropna()
    if bloc.empty:
        return pd.Series({"date": pd.NaT, "volume": np.nan})
    return pd.Series({"date": bloc.idxmax(), "volume": float(bloc.max())})


# --- Analyse temporelle des erreurs -------------------------------------------


def erreurs_hebdomadaires(detail: pd.DataFrame) -> pd.DataFrame:
    """MAE de la strategie et de la baseline, semaine par semaine."""
    bloc = detail.dropna(subset=["erreur_absolue"]).copy()
    bloc["semaine"] = bloc["date"].dt.to_period("W").dt.start_time
    return (
        bloc.groupby("semaine")
        .agg(
            n_jours=("reel", "size"),
            volume=("reel", "sum"),
            mae=("erreur_absolue", "mean"),
            mae_baseline=("erreur_absolue_baseline", "mean"),
            biais=("erreur", "mean"),
        )
        .assign(gain=lambda t: (t["mae_baseline"] - t["mae"]) / t["mae_baseline"])
        .reset_index()
    )


def jours_gagnes(detail: pd.DataFrame) -> dict:
    """Compte des journees ou la strategie fait strictement mieux que la baseline."""
    bloc = detail.dropna(subset=["erreur_absolue", "erreur_absolue_baseline"])
    mieux = int((bloc["erreur_absolue"] < bloc["erreur_absolue_baseline"]).sum())
    pire = int((bloc["erreur_absolue"] > bloc["erreur_absolue_baseline"]).sum())
    return {
        "jours_evalues": int(len(bloc)),
        "jours_gagnes": mieux,
        "jours_perdus": pire,
        "jours_egaux": int(len(bloc)) - mieux - pire,
    }


# --- Orchestration ------------------------------------------------------------


def executer_evaluation() -> dict:
    """Ouvre le test une seule fois et evalue les trois strategies gelees."""
    from src.config_loader import load_config

    config = load_config()
    developpement, test = charger_serie_complete(config)
    feries = B.charger_feries_chomes(config)

    par_produit: dict[str, dict] = {}
    series: dict[str, pd.Series] = {}

    for strategie in STRATEGIES:
        serie = serie_continue(developpement, test, strategie.produit)
        series[strategie.produit] = serie
        resultat = evaluer_produit(serie, strategie, config, feries)
        resultat["hebdomadaire"] = erreurs_hebdomadaires(resultat["detail"])
        resultat["jours"] = jours_gagnes(resultat["detail"])
        if strategie.nom_court == "regle_paie":
            resultat["paie"] = analyse_jours_de_paie(serie, feries, resultat["detail"])
        par_produit[strategie.produit] = resultat

    return {
        "config": config,
        "developpement": developpement,
        "test": test,
        "series": series,
        "par_produit": par_produit,
        "feries": feries,
    }


def synthese(evaluation: dict) -> pd.DataFrame:
    """Tableau comparatif final des trois produits."""
    lignes = []
    for strategie in STRATEGIES:
        bloc = evaluation["par_produit"][strategie.produit]
        regle = bloc["resultats"].set_index("methode").loc[strategie.nom_court]
        lignes.append({
            "produit": strategie.produit,
            "strategie": strategie.libelle,
            "verdict_developpement": strategie.verdict_developpement,
            "mae_dev": strategie.mae_developpement,
            "mae_test": float(regle["mae"]),
            "rmse_test": float(regle["rmse"]),
            "mase_dev": strategie.mase_developpement,
            "mase_test": float(regle["mase"]),
            "rmsse_test": float(regle["rmsse"]),
            "biais_test": float(regle["biais"]),
            "gain_dev": strategie.gain_developpement,
            "gain_test": bloc["gain_test"],
            "plis_gagnes_dev": strategie.plis_gagnes,
            "jours_gagnes_test": bloc["jours"]["jours_gagnes"],
            "jours_evalues_test": bloc["jours"]["jours_evalues"],
            "volume_test": float(regle["volume_reel"]),
        })
    return pd.DataFrame(lignes)


def sauvegarder(evaluation: dict, dossier: Path | None = None) -> dict[str, Path]:
    """Ecrit predictions, metriques et synthese. Ne touche a aucune strategie."""
    dossier = dossier or RACINE / "data" / "processed"
    dossier.mkdir(parents=True, exist_ok=True)

    predictions = pd.concat(
        [bloc["detail"] for bloc in evaluation["par_produit"].values()], ignore_index=True
    )
    metriques = pd.concat(
        [bloc["resultats"] for bloc in evaluation["par_produit"].values()], ignore_index=True
    )

    chemins = {
        "predictions": dossier / "evaluation_finale_classe2_predictions.csv",
        "metriques": dossier / "evaluation_finale_classe2_metriques.csv",
        "synthese": dossier / "evaluation_finale_classe2_synthese.csv",
    }
    predictions.to_csv(chemins["predictions"], index=False)
    metriques.to_csv(chemins["metriques"], index=False)
    synthese(evaluation).to_csv(chemins["synthese"], index=False)
    return chemins


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    from src.models import audit_final_classe2 as audit

    rapport, _ = audit.executer_audit()
    if rapport.verdict != "GO":
        print(f"AUDIT : {rapport.verdict} — le test N'EST PAS ouvert.")
        for c in rapport.bloquantes:
            print(f"  [{c.check}] {c.libelle} : {c.detail}")
        return 1

    print(f"AUDIT : GO ({len(rapport.constats)} controles, 0 anomalie)")
    evaluation = executer_evaluation()
    tableau = synthese(evaluation)
    print(tableau.to_string(index=False))
    chemins = sauvegarder(evaluation)
    for nom, chemin in chemins.items():
        print(f"{nom:12s} -> {chemin.relative_to(RACINE)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
