"""Ablation des familles de variables (etape 8.4).

    python -m src.models.run_ablation_variables --maille 15min
    python -m src.models.run_ablation_variables --toutes

LA QUESTION
-----------
L'etape 7 a etabli que les hyperparametres ne sont pas le levier de ce probleme :
mesure contre temoin, leur apport vaut +0,06 % a 15 minutes et +0,49 % a l'heure
(D-061). Le levier restant est le jeu de variables, et **il n'a jamais ete
mesure** : les six familles sont toutes presentes depuis l'etape 5, aucune n'a
ete evaluee pour son apport marginal.

ABLATION PAR RETRAIT, PAS CUMULATIVE
------------------------------------
Chaque variante retire **une seule famille** du jeu complet ; tout le reste est
inchange. On lit directement « ce que coute la perte de cette famille ».

L'ablation cumulative — partir d'un modele nu et ajouter les familles une par
une — a ete ecartee pour une raison de fond : son resultat depend de l'ORDRE
d'ajout. Entre deux familles correlees, la premiere ajoutee capte tout le gain et
la seconde n'apporte plus rien ; en inversant l'ordre, le verdict s'inverse. Sur
ce jeu, `moy_meme_creneau_7j` et `lag_672` portent la meme information
hebdomadaire : n'importe quelle conclusion cumulative sur ces deux familles
serait un artefact du plan d'experience.

Le retrait a la faiblesse symetrique — il **sous-estime** l'apport d'une famille
dont l'information est disponible ailleurs — et c'est la bonne faiblesse ici :
une famille qu'on peut retirer sans rien perdre est une famille dont on peut se
passer, ce qui est exactement la decision a prendre. Le retrait ne repond pas a
« quelle famille porte le signal ? » mais a « laquelle est-elle necessaire ? ».

CE QUE CE MODULE NE FAIT PAS
----------------------------
Aucun reglage d'hyperparametre, aucun changement de fonction objectif, aucun
acces au jeu de test. Les hyperparametres restent ceux de ``modele_lgbm``
(D-061, D-062) — les faire varier en meme temps que les variables rendrait tout
gain inattribuable.

LE MECANISME
------------
Une variante est une **copie de la configuration** dont ``colonnes_exclues`` est
etendue aux colonnes de la famille retiree. ``lgbm.colonnes_explicatives`` les
ecarte alors naturellement. Les donnees ne sont jamais modifiees, ni relues, ni
reconstruites : le jeu de variables est charge **une fois par maille** et
partage par toutes les variantes. C'est ce qui garantit que la seule difference
entre deux variantes est la liste des colonnes.
"""

from __future__ import annotations

import argparse
import copy
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.config_loader import MAILLES, fixer_graines, load_config, maille_du_produit
from src.evaluation import metrics
from src.models import baseline as bl
from src.models import data_preparation as prep
from src.models import lightgbm_model as lgbm
from src.models import run_baselines as rb

logger = logging.getLogger(__name__)

CHEMIN_RAPPORT = Path("reports/ablation_variables_8.md")
CHEMIN_DETAIL = Path("data/processed/ablation_variables_detail.csv")
CHEMIN_SYNTHESE = Path("data/processed/ablation_variables_synthese.csv")
CHEMIN_PAR_PRODUIT = Path("data/processed/ablation_variables_par_produit.csv")
CHEMIN_PAR_PLI = Path("data/processed/ablation_variables_par_pli.csv")

NOM_COMPLET = "complet"


# --- Taxonomie des familles ---------------------------------------------------

# Variables temporelles ORDINALES. La liste est explicite et non deduite d'un
# prefixe : `jour_semaine` est ordinale, `jour_semaine_sin` est cyclique, et les
# deux se ressemblent trop pour etre separees par une regle de nommage.
_TEMPORELLES_ORDINALES = frozenset({
    "creneau", "jour_semaine", "est_weekend", "est_dimanche", "jour_du_mois",
    "jours_depuis_debut_mois", "jours_avant_fin_mois", "mois",
})

# Encodage cyclique : sin/cos d'une variable deja presente sous forme ordinale.
# Les separer permet de trancher D-020 (statut *provisoire*), qui renvoyait
# explicitement l'arbitrage a « l'analyse d'importance de l'etape 8.4 ».
_CYCLIQUES = frozenset({
    "creneau_sin", "creneau_cos", "jour_semaine_sin", "jour_semaine_cos",
})

_TARIFAIRES = frozenset({"regime_tarifaire", "jours_depuis_bascule"})


def famille_de(nom: str) -> str:
    """Famille d'une variable explicative.

    Le classement est **exclusif** : chaque variable appartient a une famille et
    une seule, sans quoi une ablation en retirerait deux a la fois et son
    resultat serait inattribuable.
    """
    if nom.startswith("lag_"):
        return "decalages"
    if nom.startswith(("moy_", "ect_")):
        return "fenetres"
    if nom in _CYCLIQUES:
        return "cycliques"
    if nom in _TEMPORELLES_ORDINALES:
        return "temporelles"
    if nom in _TARIFAIRES:
        return "tarifaires"
    if nom == "produit":
        return "produit"
    if nom.startswith("pred_"):
        # Ne devrait jamais arriver : `prefixes_exclus` les ecarte en amont
        # (D-048). Si une colonne de baseline arrive ici, c'est un defaut de
        # configuration, pas une famille.
        raise ValueError(
            f"Colonne de baseline dans les variables explicatives : {nom!r}. "
            "`modele_lgbm.prefixes_exclus` doit les ecarter (D-048)."
        )
    return "calendaires"


def inventorier_familles(df: pd.DataFrame, config: dict) -> dict[str, list[str]]:
    """Colonnes explicatives regroupees par famille, pour un jeu donne."""
    familles: dict[str, list[str]] = {}
    for colonne in lgbm.colonnes_explicatives(df, config):
        familles.setdefault(famille_de(colonne), []).append(colonne)
    return {nom: sorted(colonnes) for nom, colonnes in sorted(familles.items())}


# --- Construction des variantes ------------------------------------------------


def config_sans_famille(
    config: dict, colonnes_retirees: list[str],
) -> dict:
    """Copie de la configuration ou les colonnes indiquees sont exclues.

    Les donnees ne sont pas touchees : c'est ``colonnes_exclues`` qui est etendue,
    et ``lgbm.colonnes_explicatives`` fait le reste. Toutes les variantes
    partagent donc exactement le meme jeu de lignes, les memes plis et le meme
    denominateur de MASE.
    """
    variante = copy.deepcopy(config)
    exclues = list(variante["modele_lgbm"]["colonnes_exclues"])
    variante["modele_lgbm"]["colonnes_exclues"] = exclues + list(colonnes_retirees)
    return variante


# --- Evaluation d'une variante -------------------------------------------------


def evaluer_variante(
    config: dict,
    maille: str,
    travail: pd.DataFrame,
    plis: list,
    nom: str,
    colonnes_retirees: list[str],
) -> dict[str, pd.DataFrame]:
    """Entraine et evalue une variante sur les quatre plis.

    Reproduit le protocole de ``run_model.evaluer_une_maille`` : memes plis, meme
    ``metrics.py``, meme ``filtrer_validation`` (D-058), memes hyperparametres
    figes (D-061, D-062). **Seule la liste des colonnes change.**
    """
    variante = config_sans_famille(config, colonnes_retirees)
    colonnes_utilisees = lgbm.colonnes_explicatives(travail, variante)

    detail: list[pd.DataFrame] = []
    rapports: list[dict] = []
    depart = time.time()

    for pli in plis:
        index_train, index_valid = prep.indices_du_pli(travail, pli)
        entrainement = travail.loc[index_train]
        validation = travail.loc[index_valid]

        modele, rapport = lgbm.entrainer(
            entrainement, validation, variante, maille, filtrer_validation=True,
        )
        rapport["pli"] = pli.numero
        rapport["variante"] = nom
        rapports.append(rapport)

        prevu = lgbm.predire(modele, validation, variante)
        validation_predite = validation.assign(pred_modele=prevu)

        tableau = metrics.evaluer_par_produit(
            validation_predite, entrainement, "pred_modele", variante, maille,
        )
        tableau.insert(0, "variante", nom)
        tableau.insert(0, "pli", pli.numero)
        tableau.insert(0, "maille", maille)
        detail.append(tableau)

    detail_complet = pd.concat(detail, ignore_index=True)
    detail_complet["maille_du_produit"] = [
        maille_du_produit(config, p) for p in detail_complet["produit"]
    ]
    detail_complet["a_sa_maille"] = detail_complet["maille_du_produit"] == maille

    duree = time.time() - depart
    logger.info(
        "Variante %-14s (%s) : %d variables, %.0f s",
        nom, maille, len(colonnes_utilisees), duree,
    )
    return {
        "detail": detail_complet,
        "entrainements": pd.DataFrame(rapports),
        "n_variables": len(colonnes_utilisees),
        "colonnes_retirees": colonnes_retirees,
        "duree_s": round(duree, 1),
    }


# --- Agregation des resultats --------------------------------------------------


def _actifs_servis(detail: pd.DataFrame) -> pd.DataFrame:
    """Produits a leur maille d'affectation ET actifs en validation.

    Meme filtre que ``optimize_lgbm.mae_non_pondere`` et que le journal MLflow,
    pour que les chiffres de cette etape se comparent directement a ceux de
    l'etape 7. Sans le second filtre, un produit sans activite sur un pli entre
    dans la moyenne avec une erreur triviale (D-026).
    """
    return detail[detail["actif_en_validation"] & detail["a_sa_maille"]]


def mae_par_pli(detail: pd.DataFrame) -> pd.DataFrame:
    """MAE non pondere, un chiffre par pli — la base du test apparie."""
    actifs = _actifs_servis(detail)
    return (
        actifs.groupby("pli", observed=True)["mae"]
        .mean().rename("mae").reset_index()
    )


def mae_par_produit(detail: pd.DataFrame) -> pd.DataFrame:
    """MAE moyen sur les plis, un chiffre par produit, avec sa dispersion."""
    actifs = _actifs_servis(detail)
    return (
        actifs.groupby("produit", observed=True)["mae"]
        .agg(mae="mean", ecart_type="std", n_plis="count")
        .reset_index()
    )


def mae_global(detail: pd.DataFrame) -> float:
    """MAE non pondere, tous plis et tous produits servis confondus."""
    actifs = _actifs_servis(detail)
    if actifs.empty:
        return float("nan")
    agrege = metrics.agreger(actifs).set_index("agregation")
    return float(agrege.loc["non_ponderee", "mae"])


def comparer_au_complet(
    resultats: dict[str, dict], maille: str,
) -> pd.DataFrame:
    """Tableau de l'apport de chaque famille : cout de son retrait.

    Le **test apparie** est ce que l'audit de l'etape 7 reclamait sans pouvoir le
    faire, faute d'artefact persiste (constat I-8). Les deux variantes voient les
    memes plis dans le meme ordre : on peut donc comparer pli a pli, et rapporter
    l'ecart moyen a l'ecart-type **de la difference**. C'est nettement plus
    puissant que de comparer deux ecarts-types marginaux, les erreurs des deux
    variantes etant fortement correlees d'un pli a l'autre.

    Avec quatre plis, ce rapport n'est pas un test de Student — l'echantillon est
    trop petit pour que la loi soit fiable. Il se lit comme un **rapport signal
    sur bruit** : au-dela de 1, l'ecart depasse sa propre variabilite.
    """
    complet = resultats[NOM_COMPLET]
    mae_complet = mae_global(complet["detail"])
    plis_complet = mae_par_pli(complet["detail"]).set_index("pli")["mae"]

    lignes = []
    for nom, res in resultats.items():
        if nom == NOM_COMPLET:
            continue
        mae_variante = mae_global(res["detail"])
        plis_variante = mae_par_pli(res["detail"]).set_index("pli")["mae"]

        # Difference PLI A PLI : positive si le retrait degrade le modele.
        differences = (plis_variante - plis_complet).dropna()
        ecart_moyen = float(differences.mean()) if len(differences) else np.nan
        ecart_type = float(differences.std()) if len(differences) > 1 else np.nan

        # Dispersion appariee NULLE : l'ecart est identique sur les quatre plis.
        # C'est le cas le PLUS concluant qui soit — l'effet est parfaitement
        # reproductible — et un rapport `ecart / 0` le ferait passer pour
        # indetermine, donc pour non concluant. Le signal sur bruit est declare
        # infini, sauf si l'ecart lui-meme est nul : deux variantes rigoureusement
        # identiques ne demontrent rien, dans un sens ni dans l'autre.
        if np.isfinite(ecart_type) and ecart_type == 0:
            signal_sur_bruit = np.inf if ecart_moyen != 0 else np.nan
        elif ecart_type and np.isfinite(ecart_type) and ecart_type > 0:
            signal_sur_bruit = abs(ecart_moyen) / ecart_type
        else:
            signal_sur_bruit = np.nan

        lignes.append({
            "maille": maille,
            "famille_retiree": nom,
            "n_variables_retirees": len(res["colonnes_retirees"]),
            "n_variables_restantes": res["n_variables"],
            "mae_complet": round(mae_complet, 4),
            "mae_sans": round(mae_variante, 4),
            # Positif = le retrait DEGRADE, donc la famille apporte quelque chose.
            "cout_du_retrait": round(mae_variante - mae_complet, 4),
            "cout_pct": round(100 * (mae_variante - mae_complet) / mae_complet, 2)
            if mae_complet else np.nan,
            "ecart_type_apparie": round(ecart_type, 4) if np.isfinite(ecart_type) else np.nan,
            "signal_sur_bruit": round(signal_sur_bruit, 2)
            if np.isfinite(signal_sur_bruit) else signal_sur_bruit,
            # `np.inf >= 1` est vrai : une dispersion appariee nulle est
            # concluante, et `np.isfinite` la rejetterait.
            "concluant": bool(not np.isnan(signal_sur_bruit) and signal_sur_bruit >= 1.0),
            "n_plis_degrades": int((differences > 0).sum()),
            "n_plis": int(len(differences)),
            "duree_s": res["duree_s"],
        })

    tableau = pd.DataFrame(lignes)
    return tableau.sort_values("cout_du_retrait", ascending=False).reset_index(drop=True)


def comparer_par_produit(
    resultats: dict[str, dict], maille: str,
) -> pd.DataFrame:
    """Cout du retrait de chaque famille, produit par produit.

    Une famille peut ameliorer la moyenne en degradant la majorite des produits :
    c'est exactement ce que la regle de decision du projet interdit de laisser
    passer (D-026). Ce tableau est le seul qui puisse le montrer.
    """
    complet = mae_par_produit(resultats[NOM_COMPLET]["detail"]).set_index("produit")["mae"]

    lignes = []
    for nom, res in resultats.items():
        if nom == NOM_COMPLET:
            continue
        variante = mae_par_produit(res["detail"]).set_index("produit")["mae"]
        for produit in complet.index:
            if produit not in variante.index:
                continue
            cout = float(variante[produit] - complet[produit])
            lignes.append({
                "maille": maille,
                "famille_retiree": nom,
                "produit": produit,
                "mae_complet": round(float(complet[produit]), 4),
                "mae_sans": round(float(variante[produit]), 4),
                "cout_du_retrait": round(cout, 4),
                "cout_pct": round(100 * cout / complet[produit], 2)
                if complet[produit] else np.nan,
            })
    return pd.DataFrame(lignes)


def bilan_par_produit(par_produit: pd.DataFrame) -> pd.DataFrame:
    """Combien de produits chaque famille aide-t-elle reellement ?

    La zone morte de +/-2 % est celle de ``run_model.confronter``, conservee pour
    que les verdicts de cette etape se lisent avec la meme regle que ceux des
    sessions 6a a 7 (D-046).
    """
    if par_produit.empty:
        return pd.DataFrame()
    table = par_produit.copy()
    table["verdict"] = np.select(
        [table["cout_pct"] > 2, table["cout_pct"] < -2],
        ["famille utile", "famille nuisible"],
        default="sans effet",
    )
    bilan = (
        table.groupby(["maille", "famille_retiree", "verdict"], observed=True)
        .size().rename("produits").reset_index()
        .pivot(index=["maille", "famille_retiree"], columns="verdict", values="produits")
        .fillna(0).astype(int).reset_index()
    )
    bilan.columns.name = None
    for colonne in ("famille utile", "sans effet", "famille nuisible"):
        if colonne not in bilan.columns:
            bilan[colonne] = 0
    return bilan


def tableau_par_pli(resultats: dict[str, dict], maille: str) -> pd.DataFrame:
    """MAE de chaque variante, pli par pli — la stabilite se lit ici."""
    lignes = []
    for nom, res in resultats.items():
        for _, ligne in mae_par_pli(res["detail"]).iterrows():
            lignes.append({
                "maille": maille,
                "variante": nom,
                "pli": int(ligne["pli"]),
                "mae": round(float(ligne["mae"]), 4),
            })
    tableau = pd.DataFrame(lignes)
    if tableau.empty:
        return tableau
    return tableau.pivot(
        index=["maille", "variante"], columns="pli", values="mae",
    ).reset_index()


# --- Orchestration --------------------------------------------------------------


def mener_ablation(config: dict, maille: str) -> dict:
    """Ablation complete d'une maille : le jeu complet, puis un retrait par famille."""
    logger.info("=" * 70)
    logger.info("ABLATION DES VARIABLES — maille %s", maille)
    logger.info("=" * 70)

    # Le jeu est charge UNE FOIS et partage par toutes les variantes : c'est ce
    # qui garantit que la seule difference entre elles est la liste des colonnes.
    df = prep.charger_variables(config, maille)
    developpement = prep.decouper_developpement(config, df)
    plis = prep.generer_plis(config, developpement)
    travail = lgbm.preparer_categorielles(
        bl.calculer_baselines(developpement, config, maille), config
    )

    familles = inventorier_familles(travail, config)
    logger.info(
        "Familles inventoriees (%s) : %s",
        maille,
        " · ".join(f"{nom} ({len(cols)})" for nom, cols in familles.items()),
    )

    resultats: dict[str, dict] = {}

    # Le jeu complet : la reference de toutes les comparaisons.
    resultats[NOM_COMPLET] = evaluer_variante(
        config, maille, travail, plis, NOM_COMPLET, [],
    )

    # Un retrait par famille.
    for nom, colonnes in familles.items():
        resultats[f"sans_{nom}"] = evaluer_variante(
            config, maille, travail, plis, f"sans_{nom}", colonnes,
        )

    return {
        "resultats": resultats,
        "familles": familles,
        "plis": prep.resume_des_plis(plis),
    }


def _table_familles(familles: dict[str, list[str]]) -> pd.DataFrame:
    """Inventaire lisible des familles et de leurs colonnes."""
    return pd.DataFrame([
        {
            "famille": nom,
            "n_variables": len(colonnes),
            "variables": ", ".join(colonnes[:8]) + (" …" if len(colonnes) > 8 else ""),
        }
        for nom, colonnes in familles.items()
    ])


# --- Rapport ------------------------------------------------------------------


def ecrire_rapport(config: dict, par_maille: dict[str, dict]) -> None:
    """Redige reports/ablation_variables_8.md."""
    morceaux: list[str] = []
    ajouter = morceaux.append

    ajouter("""# Étape 8.4 — Ablation des familles de variables

**Stage PFA Wafacash Maroc — prévision de l'activité MyWafacash multi-produits**

Quelles familles de variables le modèle utilise-t-il réellement ? La question
n'avait jamais été posée dans ce projet : les six familles sont présentes depuis
l'étape 5, aucune n'avait été évaluée pour son apport marginal.

Elle devient prioritaire après l'étape 7, qui a établi contre témoin que les
hyperparamètres ne sont pas le levier — +0,06 % à 15 minutes, +0,49 % à l'heure
(D-061). Le jeu de variables est le levier restant.

> **Le jeu de test n'a pas été ouvert.** Tout est mesuré sur les quatre plis de
> validation de la période de développement, avec le dispositif standard.

---

## Méthode — ablation par retrait

Chaque variante retire **une seule famille** du jeu complet ; tout le reste est
inchangé. On lit directement ce que coûte la perte de cette famille.

**Pourquoi pas l'ablation cumulative ?** Son résultat dépend de l'ordre d'ajout.
Entre deux familles corrélées, la première ajoutée capte tout le gain et la
seconde n'apporte plus rien ; en inversant l'ordre, le verdict s'inverse. Sur ce
jeu, `moy_meme_creneau_7j` et `lag_672` portent la même information
hebdomadaire — n'importe quelle conclusion cumulative sur ces deux familles
serait un artefact du plan d'expérience.

Le retrait a la faiblesse symétrique : il **sous-estime** l'apport d'une famille
dont l'information reste disponible ailleurs. C'est la bonne faiblesse ici — une
famille qu'on peut retirer sans rien perdre est une famille dont on peut se
passer, ce qui est exactement la décision à prendre.

> **Lecture du signe.** `coût du retrait` **positif** = retirer la famille
> dégrade le modèle = **la famille est utile**. Négatif = retirer la famille
> l'améliore.

**Le test apparié.** Les deux variantes voient les mêmes plis dans le même ordre.
L'écart se mesure donc pli à pli, et se rapporte à l'écart-type **de la
différence** — nettement plus puissant que de comparer deux écarts-types
marginaux, les erreurs étant fortement corrélées d'un pli à l'autre. C'est le
test que l'audit de l'étape 7 réclamait sans pouvoir le faire, faute d'artefact
persisté (constat I-8).

Avec quatre plis, le rapport `signal / bruit` n'est pas un test de Student —
l'échantillon est trop petit pour que la loi soit fiable. Il se lit comme un
rapport signal sur bruit : **au-delà de 1, l'écart dépasse sa propre
variabilité**.

### Ce qui ne bouge pas d'une variante à l'autre

| Élément | Valeur |
|---|---|
| Plis de validation | 4, fenêtre extensible (D-039) |
| Hyperparamètres | figés `modele_lgbm` (D-061, D-062) |
| Objectif | `poisson` |
| Arrêt anticipé | 100 tours, validation filtrée (D-058) |
| Périmètre d'entraînement | `produits_servis` à 15 min et à l'heure (D-059, D-063) |
| Métriques | `metrics.py`, inchangé |
| Graine | 42 |
| Périmètre d'agrégation | produits à leur maille **et** actifs en validation (D-026) |

Le jeu de variables est chargé **une fois par maille** et partagé par toutes les
variantes : les lignes, les plis et le dénominateur du MASE sont rigoureusement
identiques. Seule la liste des colonnes change.
""")

    for maille, bloc in par_maille.items():
        resultats = bloc["resultats"]
        familles = bloc["familles"]
        synthese = bloc["synthese"]
        par_produit = bloc["par_produit"]
        bilan = bloc["bilan"]
        par_pli = bloc["par_pli"]

        ajouter(f"\n---\n\n# Maille `{maille}`\n")

        ajouter("## Familles inventoriées\n")
        ajouter(rb._markdown(_table_familles(familles)))

        mae_ref = mae_global(resultats[NOM_COMPLET]["detail"])
        n_var = resultats[NOM_COMPLET]["n_variables"]
        ajouter(f"\n**Jeu complet** : {n_var} variables, "
                f"MAE non pondéré = **{mae_ref:.4f}**.\n")

        ajouter("\n## a) Coût du retrait, par famille\n")
        ajouter("Trié du plus coûteux au moins coûteux. `coût > 0` = famille utile.\n")
        colonnes = [
            "famille_retiree", "n_variables_retirees", "n_variables_restantes",
            "mae_complet", "mae_sans", "cout_du_retrait", "cout_pct",
            "ecart_type_apparie", "signal_sur_bruit", "concluant",
            "n_plis_degrades", "duree_s",
        ]
        presentes = [c for c in colonnes if c in synthese.columns]
        ajouter(rb._markdown(synthese[presentes].rename(columns={
            "famille_retiree": "famille retirée",
            "n_variables_retirees": "n retirées",
            "n_variables_restantes": "n restantes",
            "mae_complet": "MAE complet",
            "mae_sans": "MAE sans",
            "cout_du_retrait": "coût",
            "cout_pct": "coût (%)",
            "ecart_type_apparie": "± apparié",
            "signal_sur_bruit": "signal/bruit",
            "n_plis_degrades": "plis dégradés",
            "duree_s": "durée (s)",
        })))

        concluantes = synthese[synthese["concluant"] & (synthese["cout_du_retrait"] > 0)]
        ajouter(f"\n**Familles dont l'apport est concluant** (signal/bruit ≥ 1) : "
                f"**{len(concluantes)} sur {len(synthese)}** — "
                f"{', '.join(concluantes['famille_retiree']) or 'aucune'}.\n")

        ajouter("\n## b) MAE par pli, variante par variante\n")
        ajouter("La stabilité se lit ici : une famille dont le retrait dégrade "
                "trois plis sur quatre et en améliore un n'a pas le même statut "
                "qu'une famille qui dégrade partout.\n")
        ajouter(rb._markdown(par_pli))

        ajouter("\n## c) Bilan par produit\n")
        ajouter("Une famille peut améliorer la moyenne en dégradant la majorité "
                "des produits. Zone morte de ±2 %, celle de `run_model.confronter`.\n")
        if not bilan.empty:
            ajouter(rb._markdown(bilan))

        ajouter("\n## d) Détail par produit et par famille\n")
        if not par_produit.empty:
            interessantes = par_produit[par_produit["cout_pct"].abs() > 2].copy()
            if interessantes.empty:
                ajouter("\nAucun produit ne bouge de plus de 2 % sur aucune famille.\n")
            else:
                ajouter(f"\nProduits dont le MAE bouge de plus de 2 % — "
                        f"{len(interessantes)} lignes sur {len(par_produit)}.\n")
                ajouter(rb._markdown(
                    interessantes.sort_values("cout_du_retrait", ascending=False)[[
                        "famille_retiree", "produit", "mae_complet", "mae_sans",
                        "cout_du_retrait", "cout_pct",
                    ]].rename(columns={
                        "famille_retiree": "famille retirée",
                        "mae_complet": "MAE complet",
                        "mae_sans": "MAE sans",
                        "cout_du_retrait": "coût",
                        "cout_pct": "coût (%)",
                    })
                ))

    ajouter("""

---

## Reproductibilité

```bash
python -m src.models.run_ablation_variables --maille 15min --maille heure
```

Graine `42`. Exports : `data/processed/ablation_variables_*.csv`.
""")

    CHEMIN_RAPPORT.parent.mkdir(parents=True, exist_ok=True)
    CHEMIN_RAPPORT.write_text("\n".join(morceaux), encoding="utf-8")
    logger.info("Rapport ecrit : %s", CHEMIN_RAPPORT)


# --- Point d'entree -----------------------------------------------------------


def main(mailles: list[str] | None = None) -> None:
    """Point d'entree CLI."""
    config = load_config()
    fixer_graines(config)

    # Priorite a 15 minutes puis a l'heure. La maille `jour` est exclue par
    # defaut : le produit batch `Virement recu` n'y est pas traite, et tout
    # verdict y mesurerait ce seul produit (audit etape 7, constat B-2).
    mailles = mailles or ["15min", "heure"]

    par_maille: dict[str, dict] = {}
    detail_global: list[pd.DataFrame] = []
    synthese_globale: list[pd.DataFrame] = []
    produit_global: list[pd.DataFrame] = []
    pli_global: list[pd.DataFrame] = []

    for maille in mailles:
        bloc = mener_ablation(config, maille)
        resultats = bloc["resultats"]

        synthese = comparer_au_complet(resultats, maille)
        par_produit = comparer_par_produit(resultats, maille)
        bloc["synthese"] = synthese
        bloc["par_produit"] = par_produit
        bloc["bilan"] = bilan_par_produit(par_produit)
        bloc["par_pli"] = tableau_par_pli(resultats, maille)
        par_maille[maille] = bloc

        for nom, res in resultats.items():
            detail_global.append(res["detail"])
        synthese_globale.append(synthese)
        produit_global.append(par_produit)
        pli_global.append(bloc["par_pli"])

        logger.info("Synthese %s :\n%s", maille, synthese.to_string(index=False))

    CHEMIN_DETAIL.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(detail_global, ignore_index=True).to_csv(CHEMIN_DETAIL, index=False)
    pd.concat(synthese_globale, ignore_index=True).to_csv(CHEMIN_SYNTHESE, index=False)
    pd.concat(produit_global, ignore_index=True).to_csv(CHEMIN_PAR_PRODUIT, index=False)
    pd.concat(pli_global, ignore_index=True).to_csv(CHEMIN_PAR_PLI, index=False)
    logger.info("Artefacts ecrits dans data/processed/ablation_variables_*.csv")

    ecrire_rapport(config, par_maille)
    logger.info("Ablation des variables terminee — mailles : %s", mailles)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-8s %(name)s — %(message)s",
    )
    parser = argparse.ArgumentParser(
        description="Ablation des familles de variables (etape 8.4).",
    )
    parser.add_argument(
        "--maille", choices=list(MAILLES), action="append", default=None,
        help="Maille a traiter (repetable ; defaut : 15min puis heure).",
    )
    parser.add_argument(
        "--toutes", action="store_true",
        help="Traiter les trois mailles, y compris `jour` (non recommande : "
             "le produit batch n'y est pas traite).",
    )
    args = parser.parse_args()
    main(list(MAILLES) if args.toutes else args.maille)
