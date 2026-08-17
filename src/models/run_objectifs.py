"""Comparaison des fonctions objectif : Poisson contre Tweedie (etape 8.5).

    python -m src.models.run_objectifs --maille 15min --maille heure

LA QUESTION
-----------
L'etape 7 a ecarte les hyperparametres comme levier (+0,06 % contre temoin,
D-061). L'etape 8.4 a montre que le jeu de variables est deja bien constitue :
aucune famille n'est superflue, et decalages et fenetres sont redondantes mais
conjointement indispensables — les retirer ensemble double le MAE.

Reste la **loi**. Le diagnostic des residus de `lgbm.diagnostic_residus` mesure
une variance de Pearson d'environ **32 a 15 minutes** contre **1 a l'heure**.
Sous Poisson cette variance vaut 1 en esperance : a 15 minutes il y a donc une
surdispersion residuelle massive, que la perte de Poisson ne modelise pas. C'est
la premiere fois dans ce projet qu'une raison MECANIQUE laisse attendre un effet.

A l'heure, la meme mesure predit exactement l'inverse : variance de Pearson
proche de 1, donc rien a gagner. Les deux mailles sont traitees, et un resultat
negatif a l'heure serait une confirmation du diagnostic, pas un echec.

CE QUI CHANGE, ET RIEN D'AUTRE
------------------------------
Meme jeu, memes variables (**cycliques comprises** — D-020 se tranche dans une
experience separee, les melanger rendrait les deux effets inattribuables), memes
plis, meme perimetre, memes hyperparametres figes, meme graine, meme
``metrics.py``. Seuls changent ``objective`` et, pour Tweedie,
``tweedie_variance_power``.

LE PIEGE DE L'ARRET ANTICIPE
----------------------------
LightGBM fait dependre la metrique d'arret de l'objectif : ``poisson`` s'arrete
sur la deviance de Poisson, ``tweedie`` sur la deviance de Tweedie. **Laisser ce
defaut ferait varier deux choses a la fois** — la perte optimisee et la regle
d'arret — et la comparaison ne serait plus interpretable.

Deux protocoles sont donc mesures :

* ``arret_l1`` — ``metric: l1`` impose a toutes les variantes. L'arret est juge
  au MAE, la metrique de decision du projet. **C'est le protocole de reference**,
  le seul ou la fonction objectif est la seule difference.
* ``arret_natif`` — le defaut de LightGBM, celui qu'ont utilise 6b, 6c et 7.
  Conserve pour que le chiffre Poisson reste comparable a l'historique, et pour
  mesurer ce que change le choix lui-meme.

Publier les deux evite d'avoir a choisir en silence.

LES VALEURS DE ``tweedie_variance_power``
-----------------------------------------
Le parametre p gouverne la relation variance/moyenne : Var(Y) proportionnelle a
mu^p. LightGBM exige **1.0 <= p < 2.0** (verifie sur la version installee).

* p -> 1 : loi de Poisson (Var = mu). Borne inferieure du continuum.
* p = 1.1, 1.3 : Poisson composee, faible surdispersion, masse en zero.
* p = 1.5 : milieu du continuum, valeur usuelle pour des comptages surdisperses.
* p = 1.7 : proche du regime Gamma, forte surdispersion.
* p -> 2 : loi Gamma (Var = mu^2), sans masse en zero — inadaptee a des comptages
  dont une large part vaut zero, et refusee par LightGBM.

Le balayage encadre donc la surdispersion mesuree sans sortir du domaine ou la
loi garde un sens pour des comptages. **p est choisi sur la validation, jamais
sur le test.**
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

CHEMIN_RAPPORT = Path("reports/objectifs_8.md")
CHEMIN_DETAIL = Path("data/processed/objectifs_detail.csv")
CHEMIN_SYNTHESE = Path("data/processed/objectifs_synthese.csv")
CHEMIN_PAR_PLI = Path("data/processed/objectifs_par_pli.csv")
CHEMIN_PAR_PRODUIT = Path("data/processed/objectifs_par_produit.csv")

REFERENCE = "poisson"

# Valeurs de p balayees. Voir le module pour leur justification.
PUISSANCES_TWEEDIE = (1.1, 1.3, 1.5, 1.7)

# Metriques rapportees pour chaque objectif, dans l'ordre du rapport.
METRIQUES = ("mae", "mase", "rmsse", "biais", "rmse", "deviance_poisson")


def variantes_objectif() -> dict[str, dict]:
    """Les cinq variantes : Poisson, puis Tweedie a quatre puissances."""
    variantes: dict[str, dict] = {REFERENCE: {"objective": "poisson"}}
    for p in PUISSANCES_TWEEDIE:
        variantes[f"tweedie_{p}"] = {
            "objective": "tweedie",
            "tweedie_variance_power": float(p),
        }
    return variantes


def config_objectif(
    config: dict, parametres: dict, arret_l1: bool,
) -> dict:
    """Copie de la configuration portant l'objectif demande.

    ``arret_l1`` impose ``metric: l1`` : l'arret anticipe est alors juge au MAE
    pour toutes les variantes. Sans lui, LightGBM choisit une metrique d'arret
    differente par objectif, et la comparaison melangerait deux effets.
    """
    variante = copy.deepcopy(config)
    variante["modele_lgbm"].update(parametres)
    if arret_l1:
        variante["modele_lgbm"]["metric"] = "l1"
    else:
        variante["modele_lgbm"].pop("metric", None)
    return variante


# --- Evaluation ----------------------------------------------------------------


def evaluer_objectif(
    config: dict,
    maille: str,
    travail: pd.DataFrame,
    plis: list,
    nom: str,
    parametres: dict,
    arret_l1: bool,
) -> dict:
    """Entraine et evalue une variante d'objectif sur les quatre plis."""
    variante = config_objectif(config, parametres, arret_l1)

    detail: list[pd.DataFrame] = []
    rapports: list[dict] = []
    residus: list[dict] = []
    depart = time.time()

    for pli in plis:
        index_train, index_valid = prep.indices_du_pli(travail, pli)
        entrainement = travail.loc[index_train]
        validation = travail.loc[index_valid]

        modele, rapport = lgbm.entrainer(
            entrainement, validation, variante, maille, filtrer_validation=True,
        )
        rapport["pli"] = pli.numero
        rapport["objectif"] = nom
        rapports.append(rapport)

        prevu = lgbm.predire(modele, validation, variante)
        validation_predite = validation.assign(pred_modele=prevu)

        tableau = metrics.evaluer_par_produit(
            validation_predite, entrainement, "pred_modele", variante, maille,
        )
        # Le protocole d'arret est une CLE du detail, pas une note de contexte :
        # les deux protocoles sont empiles dans le meme fichier, et sans cette
        # colonne une lecture par (maille, objectif, pli) moyennerait `l1` et
        # `natif` ensemble — deux dispositifs differents confondus en silence.
        tableau.insert(0, "protocole_arret", "l1" if arret_l1 else "natif")
        tableau.insert(0, "objectif", nom)
        tableau.insert(0, "pli", pli.numero)
        tableau.insert(0, "maille", maille)
        detail.append(tableau)

        # Le diagnostic de surdispersion sur les seuls produits servis : c'est
        # lui qui motive Tweedie, et il doit etre relu APRES coup pour voir si
        # la loi a effectivement absorbe la dispersion.
        servis = validation["produit"].astype(str).map(
            lambda p: maille_du_produit(config, p) == maille
        )
        residus.append({
            "maille": maille, "objectif": nom, "pli": pli.numero,
            **lgbm.diagnostic_residus(
                validation.loc[servis, "nb_transactions"], prevu[servis.to_numpy()],
            ),
        })

    detail_complet = pd.concat(detail, ignore_index=True)
    detail_complet["maille_du_produit"] = [
        maille_du_produit(config, p) for p in detail_complet["produit"]
    ]
    detail_complet["a_sa_maille"] = detail_complet["maille_du_produit"] == maille

    duree = time.time() - depart
    logger.info(
        "Objectif %-14s (%s, arret=%s) : %.0f s, iterations %s",
        nom, maille, "l1" if arret_l1 else "natif", duree,
        [r["iterations_retenues"] for r in rapports],
    )
    return {
        "detail": detail_complet,
        "entrainements": pd.DataFrame(rapports),
        "residus": pd.DataFrame(residus),
        "duree_s": round(duree, 1),
    }


# --- Agregations ---------------------------------------------------------------


def _actifs(detail: pd.DataFrame) -> pd.DataFrame:
    """Produits a leur maille ET actifs en validation (D-026)."""
    return detail[detail["actif_en_validation"] & detail["a_sa_maille"]]


def metriques_globales(detail: pd.DataFrame) -> dict:
    """Toutes les metriques, non ponderees, sur les produits servis actifs."""
    actifs = _actifs(detail)
    if actifs.empty:
        return dict.fromkeys(METRIQUES, float("nan"))
    return {m: float(actifs[m].mean()) for m in METRIQUES if m in actifs.columns}


def par_pli(detail: pd.DataFrame, metrique: str = "mae") -> pd.Series:
    """Metrique moyenne par pli — la base du test apparie."""
    actifs = _actifs(detail)
    return actifs.groupby("pli", observed=True)[metrique].mean()


def par_produit(detail: pd.DataFrame, metrique: str = "mae") -> pd.Series:
    """Metrique moyenne sur les plis, par produit."""
    actifs = _actifs(detail)
    return actifs.groupby("produit", observed=True)[metrique].mean()


def comparer_a_poisson(
    resultats: dict[str, dict], maille: str, protocole: str,
) -> pd.DataFrame:
    """Tableau comparatif : chaque objectif face a Poisson, test apparie.

    Les variantes voient les memes plis dans le meme ordre : l'ecart se mesure
    pli a pli et se rapporte a l'ecart-type **de la difference**, bien plus
    puissant que deux ecarts-types marginaux.
    """
    base = resultats[REFERENCE]
    metriques_base = metriques_globales(base["detail"])
    plis_base = par_pli(base["detail"])

    lignes = []
    for nom, res in resultats.items():
        mesures = metriques_globales(res["detail"])
        ligne = {
            "maille": maille,
            "protocole_arret": protocole,
            "objectif": nom,
            **{m: round(v, 4) for m, v in mesures.items()},
            "iterations_moyennes": round(
                float(res["entrainements"]["iterations_retenues"].mean()), 1,
            ),
            "duree_s": res["duree_s"],
        }

        if nom == REFERENCE:
            ligne.update({
                "delta_mae": 0.0, "delta_mae_pct": 0.0,
                "ecart_type_apparie": np.nan, "signal_sur_bruit": np.nan,
                "concluant": False, "n_plis_ameliores": 0,
            })
        else:
            plis_variante = par_pli(res["detail"])
            # Negatif = Tweedie fait MIEUX que Poisson.
            differences = (plis_variante - plis_base).dropna()
            ecart_moyen = float(differences.mean()) if len(differences) else np.nan
            ecart_type = float(differences.std()) if len(differences) > 1 else np.nan

            if np.isfinite(ecart_type) and ecart_type == 0:
                signal = np.inf if ecart_moyen != 0 else np.nan
            elif np.isfinite(ecart_type) and ecart_type > 0:
                signal = abs(ecart_moyen) / ecart_type
            else:
                signal = np.nan

            ligne.update({
                "delta_mae": round(mesures["mae"] - metriques_base["mae"], 4),
                "delta_mae_pct": round(
                    100 * (mesures["mae"] - metriques_base["mae"])
                    / metriques_base["mae"], 2,
                ) if metriques_base["mae"] else np.nan,
                "ecart_type_apparie": round(ecart_type, 4)
                if np.isfinite(ecart_type) else np.nan,
                "signal_sur_bruit": round(signal, 2) if np.isfinite(signal) else signal,
                "concluant": bool(not np.isnan(signal) and signal >= 1.0),
                "n_plis_ameliores": int((differences < 0).sum()),
            })
        lignes.append(ligne)

    return pd.DataFrame(lignes)


def bilan_par_produit(
    resultats: dict[str, dict], maille: str, protocole: str,
) -> pd.DataFrame:
    """MAE par produit et par objectif, avec l'ecart a Poisson.

    Un objectif peut ameliorer la moyenne en degradant la majorite des
    produits : la regle de decision du projet impose de le voir (D-026).
    """
    base = par_produit(resultats[REFERENCE]["detail"])
    lignes = []
    for nom, res in resultats.items():
        serie = par_produit(res["detail"])
        for produit in base.index:
            if produit not in serie.index:
                continue
            ecart = float(serie[produit] - base[produit])
            lignes.append({
                "maille": maille,
                "protocole_arret": protocole,
                "objectif": nom,
                "produit": produit,
                "mae": round(float(serie[produit]), 4),
                "mae_poisson": round(float(base[produit]), 4),
                "delta_mae": round(ecart, 4),
                "delta_pct": round(100 * ecart / base[produit], 2)
                if base[produit] else np.nan,
            })
    return pd.DataFrame(lignes)


def compter_gagnants(par_produit_tab: pd.DataFrame) -> pd.DataFrame:
    """Produits ameliores / degrades par objectif, zone morte de +/-2 %."""
    if par_produit_tab.empty:
        return pd.DataFrame()
    table = par_produit_tab[par_produit_tab["objectif"] != REFERENCE].copy()
    if table.empty:
        return pd.DataFrame()
    table["verdict"] = np.select(
        [table["delta_pct"] < -2, table["delta_pct"] > 2],
        ["ameliore", "degrade"], default="egalise",
    )
    bilan = (
        table.groupby(["maille", "protocole_arret", "objectif", "verdict"], observed=True)
        .size().rename("produits").reset_index()
        .pivot(index=["maille", "protocole_arret", "objectif"],
               columns="verdict", values="produits")
        .fillna(0).astype(int).reset_index()
    )
    bilan.columns.name = None
    for colonne in ("ameliore", "egalise", "degrade"):
        if colonne not in bilan.columns:
            bilan[colonne] = 0
    return bilan


def tableau_par_pli(resultats: dict[str, dict], maille: str, protocole: str) -> pd.DataFrame:
    """MAE de chaque objectif, pli par pli."""
    lignes = []
    for nom, res in resultats.items():
        serie = par_pli(res["detail"])
        lignes.append({
            "maille": maille, "protocole_arret": protocole, "objectif": nom,
            **{f"pli_{int(p)}": round(float(v), 4) for p, v in serie.items()},
            "moyenne": round(float(serie.mean()), 4),
            "ecart_type": round(float(serie.std()), 4),
        })
    return pd.DataFrame(lignes)


# --- Orchestration -------------------------------------------------------------


def mener_comparaison(config: dict, maille: str, arret_l1: bool) -> dict:
    """Compare les cinq objectifs sur une maille, sous un protocole d'arret."""
    protocole = "l1" if arret_l1 else "natif"
    logger.info("=" * 70)
    logger.info("OBJECTIFS — maille %s — arret anticipe : %s", maille, protocole)
    logger.info("=" * 70)

    # Le jeu est charge UNE FOIS et partage : memes lignes, memes plis, meme
    # denominateur de MASE pour toutes les variantes.
    df = prep.charger_variables(config, maille)
    developpement = prep.decouper_developpement(config, df)
    plis = prep.generer_plis(config, developpement)
    travail = lgbm.preparer_categorielles(
        bl.calculer_baselines(developpement, config, maille), config
    )

    resultats: dict[str, dict] = {}
    for nom, parametres in variantes_objectif().items():
        resultats[nom] = evaluer_objectif(
            config, maille, travail, plis, nom, parametres, arret_l1,
        )

    return {
        "resultats": resultats,
        "protocole": protocole,
        "synthese": comparer_a_poisson(resultats, maille, protocole),
        "par_pli": tableau_par_pli(resultats, maille, protocole),
        "par_produit": bilan_par_produit(resultats, maille, protocole),
        "plis": prep.resume_des_plis(plis),
    }


def ecrire_rapport(config: dict, blocs: list[dict]) -> None:
    """Redige reports/objectifs_8.md."""
    morceaux: list[str] = []
    ajouter = morceaux.append

    ajouter("""# Étape 8.5 — Poisson contre Tweedie

**Stage PFA Wafacash Maroc — prévision de l'activité MyWafacash multi-produits**

Le modèle est-il limité par sa **loi** ? Les deux autres leviers ont été mesurés
et écartés : les hyperparamètres n'apportent rien (+0,06 %, D-061), et le jeu de
variables est déjà bien constitué — aucune famille superflue, décalages et
fenêtres redondantes mais conjointement indispensables (étape 8.4).

Reste la fonction objectif. Contrairement aux deux précédents, ce levier repose
sur une **raison mécanique** : le diagnostic des résidus mesure une variance de
Pearson d'environ **32 à 15 minutes** contre **1 à l'heure**. Sous Poisson cette
variance vaut 1 en espérance — il y a donc une surdispersion résiduelle massive
à 15 minutes, que la perte de Poisson ne modélise pas.

À l'heure, la même mesure prédit l'inverse : rien à gagner. Les deux mailles
sont traitées ; un résultat négatif à l'heure confirmerait le diagnostic.

> **Le jeu de test n'a pas été ouvert.** Tout est mesuré sur les quatre plis de
> validation. Le paramètre `tweedie_variance_power` est choisi sur la validation,
> jamais sur le test.

---

## Ce qui change, et rien d'autre

| Élément | Valeur |
|---|---|
| Jeu de variables | **inchangé, cycliques comprises** — D-020 se tranche séparément |
| Plis | 4, fenêtre extensible (D-039) |
| Périmètre | `produits_servis` à 15 min et à l'heure (D-059, D-063) |
| Hyperparamètres | figés `modele_lgbm` (D-061, D-062) |
| Graine | 42 |
| Métriques | `metrics.py`, inchangé |

Seuls changent `objective` et `tweedie_variance_power`.

## Le piège de l'arrêt anticipé — et pourquoi deux protocoles

LightGBM fait dépendre la **métrique d'arrêt** de l'objectif : `poisson` s'arrête
sur la déviance de Poisson, `tweedie` sur la déviance de Tweedie. Laisser ce
défaut ferait varier **deux choses à la fois** — la perte optimisée et la règle
d'arrêt — et l'écart mesuré ne serait plus attribuable à la loi seule.

Les deux protocoles sont donc mesurés :

- **`l1`** — `metric: l1` imposé à toutes les variantes, l'arrêt est jugé au MAE.
  **C'est le protocole de référence** : la fonction objectif y est la seule
  différence.
- **`natif`** — le défaut de LightGBM, celui qu'ont utilisé 6b, 6c et 7. Conservé
  pour que le chiffre Poisson reste comparable à l'historique.

Publier les deux évite de choisir en silence.

## Les valeurs de `tweedie_variance_power`

Le paramètre *p* gouverne Var(Y) ∝ μ^p. LightGBM exige **1,0 ≤ p < 2,0**
(vérifié sur la version installée : `p = 2.0` est refusé).

| p | Régime | Pourquoi cette valeur |
|---|---|---|
| → 1 | Poisson (Var = μ) | borne inférieure du continuum |
| 1,1 · 1,3 | Poisson composée | faible surdispersion, masse en zéro |
| 1,5 | milieu du continuum | valeur usuelle pour comptages surdispersés |
| 1,7 | proche Gamma | forte surdispersion |
| → 2 | Gamma (Var = μ²) | **sans masse en zéro** — inadapté à des comptages dont une large part vaut zéro |

Le balayage encadre la surdispersion mesurée sans quitter le domaine où la loi
garde un sens pour des comptages.
""")

    for bloc in blocs:
        maille = bloc["maille"]
        protocole = bloc["protocole"]
        synthese = bloc["synthese"]

        ajouter(f"\n---\n\n# Maille `{maille}` — arrêt `{protocole}`\n")

        ajouter("## a) Toutes métriques, par objectif\n")
        colonnes = ["objectif", *METRIQUES, "iterations_moyennes", "duree_s"]
        presentes = [c for c in colonnes if c in synthese.columns]
        ajouter(rb._markdown(synthese[presentes].round(4)))

        ajouter("\n## b) Comparaison à Poisson — test apparié\n")
        ajouter("`delta` négatif = Tweedie fait **mieux** que Poisson.\n")
        colonnes_cmp = [
            "objectif", "mae", "delta_mae", "delta_mae_pct",
            "ecart_type_apparie", "signal_sur_bruit", "concluant",
            "n_plis_ameliores",
        ]
        presentes = [c for c in colonnes_cmp if c in synthese.columns]
        ajouter(rb._markdown(synthese[presentes].round(4)))

        ajouter("\n## c) MAE pli par pli\n")
        ajouter(rb._markdown(bloc["par_pli"]))

        ajouter("\n## d) Par produit\n")
        gagnants = compter_gagnants(bloc["par_produit"])
        if not gagnants.empty:
            ajouter("Zone morte de ±2 %.\n")
            ajouter(rb._markdown(gagnants))
        pp = bloc["par_produit"]
        if not pp.empty:
            pivot = pp.pivot(index="produit", columns="objectif", values="mae")
            ordre = [REFERENCE] + [c for c in pivot.columns if c != REFERENCE]
            pivot = pivot[[c for c in ordre if c in pivot.columns]]
            ajouter("\n**MAE par produit et par objectif**\n")
            ajouter(rb._markdown(
                pivot.sort_values(REFERENCE, ascending=False).round(4).reset_index()
            ))

    ajouter("""

---

## Reproductibilité

```bash
python -m src.models.run_objectifs --maille 15min --maille heure
```

Graine `42`. Exports : `data/processed/objectifs_*.csv`.
""")

    CHEMIN_RAPPORT.parent.mkdir(parents=True, exist_ok=True)
    CHEMIN_RAPPORT.write_text("\n".join(morceaux), encoding="utf-8")
    logger.info("Rapport ecrit : %s", CHEMIN_RAPPORT)


def main(mailles: list[str] | None = None, protocoles: tuple[bool, ...] = (True, False)) -> None:
    """Point d'entree CLI."""
    config = load_config()
    fixer_graines(config)

    # La maille `jour` est exclue par defaut : le produit batch `Virement recu`
    # n'y est pas traite, et tout verdict y mesurerait ce seul produit.
    mailles = mailles or ["15min", "heure"]

    blocs: list[dict] = []
    detail_global: list[pd.DataFrame] = []

    for maille in mailles:
        for arret_l1 in protocoles:
            bloc = mener_comparaison(config, maille, arret_l1)
            bloc["maille"] = maille
            blocs.append(bloc)
            for res in bloc["resultats"].values():
                detail_global.append(res["detail"])
            logger.info(
                "Synthese %s (arret %s) :\n%s",
                maille, bloc["protocole"],
                bloc["synthese"][[
                    "objectif", "mae", "mase", "rmsse", "biais",
                    "delta_mae_pct", "signal_sur_bruit", "concluant",
                ]].to_string(index=False),
            )

    CHEMIN_DETAIL.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(detail_global, ignore_index=True).to_csv(CHEMIN_DETAIL, index=False)
    pd.concat([b["synthese"] for b in blocs], ignore_index=True).to_csv(
        CHEMIN_SYNTHESE, index=False)
    pd.concat([b["par_pli"] for b in blocs], ignore_index=True).to_csv(
        CHEMIN_PAR_PLI, index=False)
    pd.concat([b["par_produit"] for b in blocs], ignore_index=True).to_csv(
        CHEMIN_PAR_PRODUIT, index=False)
    logger.info("Artefacts ecrits dans data/processed/objectifs_*.csv")

    ecrire_rapport(config, blocs)
    logger.info("Comparaison des objectifs terminee — mailles : %s", mailles)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-8s %(name)s — %(message)s",
    )
    parser = argparse.ArgumentParser(
        description="Comparaison des fonctions objectif Poisson / Tweedie (etape 8.5).",
    )
    parser.add_argument(
        "--maille", choices=list(MAILLES), action="append", default=None,
        help="Maille a traiter (repetable ; defaut : 15min puis heure).",
    )
    parser.add_argument(
        "--arret", choices=("l1", "natif", "les-deux"), default="les-deux",
        help="Protocole d'arret anticipe (defaut : les deux).",
    )
    args = parser.parse_args()
    choix = {
        "l1": (True,), "natif": (False,), "les-deux": (True, False),
    }[args.arret]
    main(args.maille, choix)
