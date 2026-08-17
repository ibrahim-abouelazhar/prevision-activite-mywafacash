"""Premier modele LightGBM, hyperparametres figes (etape 6b).

**Trois modeles, un par maille.** Chacun est global et multi-produits, avec
``produit`` en variable categorielle **native** : aucun encodage one-hot, il
exploserait la dimension sans rien apporter a un modele a base d'arbres.

PERIMETRE D'ENTRAINEMENT
------------------------
Par defaut chaque modele s'entraine sur les 46 produits presents a sa maille,
mais ne **sert** que ceux qui lui sont affectes dans ``maille_prevision``. Les
produits denses enseignent la forme — profil intra-journalier, effet jour de
semaine, effets calendaires — dont les produits creux ont besoin et qu'ils ne
peuvent pas apprendre seuls.

``modele_lgbm.perimetre_entrainement`` permet de restreindre l'entrainement aux
seuls produits servis. L'ablation est une question reelle a 15 minutes, ou les
33 produits non servis n'ajoutent guere que des lignes quasi nulles — mais elle
releve de l'etape 7, pas de celle-ci.

LES DEUX NATURES DE VALEUR MANQUANTE
-------------------------------------
+---------------------+-----------------------------+--------------------------+
| Nature              | Origine                     | Traitement               |
+=====================+=============================+==========================+
| ``NA`` de **cible** | Masque d'anomalie           | La ligne SORT de         |
|                     |                             | l'entrainement           |
+---------------------+-----------------------------+--------------------------+
| ``NA`` de           | Montee en charge, variable  | CONSERVE : LightGBM le   |
| **variable**        | calendaire a fenetre        | gere nativement          |
|                     | restreinte                  |                          |
+---------------------+-----------------------------+--------------------------+

**Ne jamais remplir par zero.** Un zero signifie une absence reelle d'activite ;
le confondre avec l'inconnu detruirait le contrat de donnees du projet (D-007).

ARRET ANTICIPE
--------------
Il porte sur le pli de validation en cours. Le nombre d'iterations retenu
**differe donc d'un pli a l'autre**, et il est enregistre pour chacun.

L'arret anticipe **consomme la validation** : la metrique de validation en
ressort legerement optimiste, puisque le pli a servi a choisir le nombre
d'iterations. C'est une pratique standard et acceptable a ce stade, mais elle
doit etre ecrite — les chiffres publies viendront du backtesting de l'etape 10.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Cles de `modele_lgbm` qui pilotent la boucle, le perimetre ou la restitution,
# et non l'apprentissage : elles ne sont **jamais** transmises a LightGBM.
#
# Les quatre dernieres etaient transmises jusqu'ici. LightGBM les ignorait
# silencieusement, mais une cle inconnue n'est jamais une garantie : une version
# ulterieure peut lui donner un sens, et `produits_batch` est une LISTE de
# libelles produit — elle n'a rien a faire dans un dictionnaire de parametres.
_CLES_HORS_LGBM = (
    "num_boost_round",
    "early_stopping_rounds",
    "perimetre_entrainement",
    "colonnes_exclues",
    "colonnes_categorielles",
    "produits_batch",
    "iterations_minimum_convergence",
    "prefixes_exclus",
)


def parametres_lgbm(
    config: dict, maille: str = None, hyperparametres: dict | None = None,
) -> dict:
    """Hyperparametres transmis a LightGBM, lus depuis ``modele_lgbm``.

    **``config/hyperparametres_optimises.yaml`` n'est PAS lu ici** — et ce
    silence est la decision D-061, pas un oubli. L'etude Optuna de l'etape 7 a
    mesure l'apport de ces valeurs contre un temoin a dispositif rigoureusement
    egal : **+0,06 % a 15 minutes et +0,49 % a l'heure**, deux a trois ordres de
    grandeur sous la dispersion inter-plis. Les substituer par defaut rendrait
    6a, 6b et 6c incomparables pour un gain nul.

    Le risque n'est pas theorique. Les valeurs retenues au ``jour`` sont, au
    dernier chiffre, celles de ``15min`` : un essai d'amorcage aleatoire que le
    TPE n'a jamais quitte, faute d'essais complets. Leur ``min_data_in_leaf`` de
    369 depasse ce qu'une maille de 9 700 lignes peut fournir — applique par
    defaut, il empeche **tout** decoupage, et le modele se fige a une iteration
    en predisant une constante. Sans lever la moindre erreur.

    Parameters
    ----------
    maille : str, optional
        Conserve pour la signature ; aucun effet sur les hyperparametres.
    hyperparametres : dict, optional
        Substitution **explicite**, seule voie par laquelle des valeurs autres
        que celles de ``modele_lgbm`` atteignent LightGBM. C'est ce que fait
        ``optimize_lgbm`` a chaque essai, sur une copie de la configuration.
    """
    bloc = dict(config["modele_lgbm"])
    if hyperparametres:
        bloc.update(hyperparametres)
    return {cle: valeur for cle, valeur in bloc.items() if cle not in _CLES_HORS_LGBM}


def colonnes_explicatives(df: pd.DataFrame, config: dict) -> list[str]:
    """Variables explicatives : tout sauf la cible, les cles et les marqueurs.

    La liste des exclusions vient de ``modele_lgbm.colonnes_exclues``. ``date``
    en fait partie : un horodatage ordinal laisserait le modele ajuster une
    tendance qu'il ne saurait pas extrapoler au-dela de la periode
    d'entrainement. ``slot`` et ``heure`` aussi : ce sont des doublons exacts de
    ``creneau`` a leur maille, et les garder eclaterait l'importance entre
    colonnes identiques.

    ``modele_lgbm.prefixes_exclus`` couvre les colonnes ``pred_*`` des baselines.
    Elles sont presentes dans le jeu de travail parce que le naif saisonnier
    fournit le denominateur du MASE — mais **ce ne sont pas des variables**.
    Toutes sont en passe strict, il n'y a donc pas de fuite temporelle ; en
    revanche elles n'existent pas dans le jeu de l'etape 5, et un modele qui
    recoit la moyenne mobile en entree ne peut plus etre compare honnetement a
    elle. Sans cette exclusion, ``pred_moyenne_mobile_4s`` capte a elle seule
    41 % du gain a la maille 15 minutes, et l'analyse d'importance ne veut
    plus rien dire.
    """
    exclues = set(config["modele_lgbm"]["colonnes_exclues"])
    prefixes = tuple(config["modele_lgbm"].get("prefixes_exclus", ()))
    return [
        colonne for colonne in df.columns
        if colonne not in exclues and not (prefixes and colonne.startswith(prefixes))
    ]


def colonnes_categorielles(df: pd.DataFrame, config: dict) -> list[str]:
    """Variables categorielles natives effectivement **retenues**.

    Le filtre porte sur les colonnes explicatives, et non sur les colonnes du
    DataFrame : une categorielle declaree mais ECARTEE par ``colonnes_exclues``
    ne doit pas etre annoncee a LightGBM, qui leve alors

        Wrong type(str) or unknown name(produit) in categorical_feature

    parce qu'il ne la trouve pas dans la matrice qu'on lui passe. Le cas se
    produit des qu'une experience retire une categorielle du jeu — l'ablation de
    la famille ``produit`` a l'etape 8.4 est la premiere a le faire.
    """
    declarees = config["modele_lgbm"]["colonnes_categorielles"]
    retenues = set(colonnes_explicatives(df, config))
    return [colonne for colonne in declarees if colonne in retenues]


def preparer_categorielles(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Fixe le type ``category`` des variables categorielles, **une seule fois**.

    A appeler sur le jeu de developpement ENTIER, avant tout decoupage en plis.
    ``charger_variables`` remet ``produit`` en chaine pour trier ; il faut le
    retyper, mais surtout il faut que l'ensemble des categories soit **identique
    entre entrainement et validation**.

    Retyper chaque tranche separement produirait des codes differents si un
    produit manque d'un cote : LightGBM apprendrait alors sur un encodage et
    predirait sur un autre, silencieusement.
    """
    resultat = df.copy()
    for colonne in colonnes_categorielles(resultat, config):
        resultat[colonne] = resultat[colonne].astype("category")
    return resultat


PERIMETRES = ("tous_produits", "tous_sauf_batch", "produits_servis")


def perimetre_de_la_maille(config: dict, maille: str) -> str:
    """Perimetre d'entrainement declare pour une maille.

    Accepte aussi une valeur scalaire, pour ne pas casser un appel qui passerait
    une configuration allegee.
    """
    declare = config["modele_lgbm"]["perimetre_entrainement"]
    return declare[maille] if isinstance(declare, dict) else declare


def filtrer_perimetre_entrainement(
    df: pd.DataFrame, config: dict, maille: str
) -> pd.DataFrame:
    """Restreint l'entrainement selon le perimetre declare pour la maille.

    ``tous_sauf_batch`` retire les produits de ``modele_lgbm.produits_batch``.
    Leur horodatage ne reflete pas une demande client mais le passage d'un
    travail programme (D-005) : leur profil intra-journalier est un **artefact de
    traitement automatique**, il n'enseigne rien aux autres produits, et leurs
    creneaux a 100 711 transactions ecrasent le gradient de la perte de Poisson.
    """
    from src.config_loader import maille_du_produit

    perimetre = perimetre_de_la_maille(config, maille)
    if perimetre not in PERIMETRES:
        raise ValueError(
            f"perimetre_entrainement inconnu : {perimetre!r}. "
            f"Valeurs admises : {list(PERIMETRES)}."
        )
    if perimetre == "tous_produits":
        return df

    noms = df["produit"].astype(str)
    if perimetre == "tous_sauf_batch":
        batch = set(config["modele_lgbm"]["produits_batch"])
        garde = ~noms.isin(batch)
        motif = f"batch retire ({sorted(batch & set(noms.unique()))})"
    else:
        servis = {p for p in noms.unique() if maille_du_produit(config, p) == maille}
        garde = noms.isin(servis)
        motif = f"{len(servis)} produits servis"

    restreint = df[garde]
    logger.info(
        "Perimetre %s (%s) : %d produits, %d lignes sur %d",
        perimetre, motif, restreint["produit"].astype(str).nunique(),
        len(restreint), len(df),
    )
    return restreint


def _matrice(df: pd.DataFrame, colonnes: list[str]) -> pd.DataFrame:
    """Sous-tableau des variables, avec les nullables convertis pour LightGBM.

    Les ``Float32`` nullables des decalages deviennent des ``float32`` ordinaires :
    ``pd.NA`` devient ``np.nan``, que LightGBM traite nativement comme un
    manquant. La valeur n'est **jamais remplacee par zero**.
    """
    matrice = df[colonnes].copy()
    nullables = [
        colonne for colonne in matrice.columns
        if isinstance(matrice[colonne].dtype, pd.api.extensions.ExtensionDtype)
        and not isinstance(matrice[colonne].dtype, pd.CategoricalDtype)
    ]
    for colonne in nullables:
        matrice[colonne] = matrice[colonne].astype("float32")
    return matrice


def entrainer(
    entrainement: pd.DataFrame,
    validation: pd.DataFrame,
    config: dict,
    maille: str,
    colonne_cible: str = "nb_transactions",
    filtrer_validation: bool = True,
) -> tuple:
    """Entraine un modele sur un pli, avec arret anticipe sur sa validation.

    Parameters
    ----------
    filtrer_validation : bool
        Applique le meme perimetre au jeu qui pilote l'arret anticipe. ``True``
        par defaut depuis l'etape 7, actant le diagnostic 6c : le jeu de
        validation non filtre coupait l'apprentissage prematurement.

    Returns
    -------
    tuple[lightgbm.Booster, dict]
        Le modele et son rapport d'entrainement (iterations, tailles, duree).
    """
    import lightgbm as lgb

    colonnes = colonnes_explicatives(entrainement, config)
    categorielles = colonnes_categorielles(entrainement, config)
    parametres = parametres_lgbm(config, maille)

    # Les lignes a cible inconnue sortent de l'entrainement : le modele ne doit
    # pas apprendre sur des valeurs qu'on ne connait pas. Celles a VARIABLE
    # inconnue restent — LightGBM gere le manquant.
    train = filtrer_perimetre_entrainement(entrainement, config, maille)
    train = train[train[colonne_cible].notna()]

    # Par defaut, le jeu qui pilote l'arret anticipe garde TOUS les produits,
    # meme ceux que le perimetre a retires de l'entrainement. C'est le
    # comportement de la session 6b, conserve pour que ses chiffres restent
    # reproductibles — mais il est discutable : le modele est alors juge sur des
    # produits qu'il n'a jamais appris, sa perte de validation plafonne tot, et
    # l'arret anticipe se declenche prematurement.
    # `filtrer_validation=True` aligne les deux perimetres. Voir le diagnostic
    # de la session 6c.
    valid = (
        filtrer_perimetre_entrainement(validation, config, maille)
        if filtrer_validation else validation
    )
    valid = valid[valid[colonne_cible].notna()]

    jeu_train = lgb.Dataset(
        _matrice(train, colonnes),
        label=train[colonne_cible].astype("float64"),
        categorical_feature=categorielles,
        free_raw_data=False,
    )
    jeu_valid = lgb.Dataset(
        _matrice(valid, colonnes),
        label=valid[colonne_cible].astype("float64"),
        categorical_feature=categorielles,
        reference=jeu_train,
        free_raw_data=False,
    )

    evaluations: dict = {}
    modele = lgb.train(
        parametres,
        jeu_train,
        num_boost_round=int(config["modele_lgbm"]["num_boost_round"]),
        valid_sets=[jeu_valid],
        valid_names=["validation"],
        callbacks=[
            lgb.early_stopping(
                int(config["modele_lgbm"]["early_stopping_rounds"]), verbose=False
            ),
            lgb.record_evaluation(evaluations),
        ],
    )

    rapport = {
        "maille": maille,
        "lignes_entrainement": len(train),
        "lignes_validation": len(valid),
        "produits_entrainement": int(train["produit"].nunique()),
        "n_variables": len(colonnes),
        "iterations_retenues": int(modele.best_iteration or modele.num_trees()),
        "iterations_maximum": int(config["modele_lgbm"]["num_boost_round"]),
        "validation_filtree": filtrer_validation,
        "arret_anticipe": bool(
            modele.best_iteration
            and modele.best_iteration < int(config["modele_lgbm"]["num_boost_round"])
        ),
    }
    logger.info(
        "Modele %s entraine : %d lignes, %d variables, %d iterations retenues",
        maille, rapport["lignes_entrainement"], rapport["n_variables"],
        rapport["iterations_retenues"],
    )
    return modele, rapport


def predire(modele, df: pd.DataFrame, config: dict) -> np.ndarray:
    """Prevision du modele sur un jeu, a son meilleur nombre d'iterations.

    La prevision est calculee sur **toutes** les lignes, y compris celles dont la
    cible est inconnue : c'est le module de metriques qui les exclura du calcul
    d'erreur, exactement comme pour les baselines.
    """
    colonnes = colonnes_explicatives(df, config)
    return modele.predict(_matrice(df, colonnes), num_iteration=modele.best_iteration)


def importances(modele, maille: str, pli: int) -> pd.DataFrame:
    """Importance des variables au sens du **gain**, pas du nombre de splits.

    Le comptage de splits favorise mecaniquement les variables a forte
    cardinalite ; le gain mesure la reduction d'erreur reellement apportee.
    """
    table = pd.DataFrame({
        "variable": modele.feature_name(),
        "gain": modele.feature_importance(importance_type="gain"),
        "splits": modele.feature_importance(importance_type="split"),
    })
    table["gain_pct"] = 100 * table["gain"] / max(table["gain"].sum(), 1)
    table.insert(0, "pli", pli)
    table.insert(0, "maille", maille)
    return table.sort_values("gain", ascending=False).reset_index(drop=True)


def diagnostic_residus(
    reel: pd.Series, prevu: np.ndarray | pd.Series
) -> dict:
    """Rapport variance/moyenne **des residus** — premier element pour l'etape 8.

    C'est ce chiffre, et non celui mesure sur la serie brute en session 4a, qui
    doit decider entre Poisson et Tweedie.

    Le ratio brut melange creneaux de nuit et creneaux de pic : il mesure une
    heterogeneite **non modelisee**, pas une surdispersion conditionnelle. Une
    fois la structure captee par le modele, ce qui reste dans les residus est la
    seule dispersion que la loi doit expliquer.

    Sous Poisson, la variance des residus de Pearson vaut 1 en esperance. Une
    valeur nettement superieure signale une surdispersion reelle, donc un
    argument pour Tweedie.
    """
    y = pd.Series(reel).astype("Float64").to_numpy(dtype="float64", na_value=np.nan)
    mu = np.asarray(prevu, dtype="float64")
    garde = ~np.isnan(y) & ~np.isnan(mu)
    y, mu = y[garde], mu[garde]
    if not len(y):
        return {"n": 0}

    residus = y - mu
    # Residu de Pearson : (y - mu) / sqrt(mu). Sa variance vaut 1 sous Poisson.
    positifs = mu > 0
    pearson = np.zeros_like(y)
    pearson[positifs] = residus[positifs] / np.sqrt(mu[positifs])

    return {
        "n": len(y),
        "moyenne_reelle": float(np.mean(y)),
        "moyenne_prevue": float(np.mean(mu)),
        "variance_residus": float(np.var(residus)),
        "ratio_variance_moyenne_residus": (
            float(np.var(residus) / np.mean(y)) if np.mean(y) > 0 else np.nan
        ),
        "variance_pearson": float(np.var(pearson[positifs])) if positifs.any() else np.nan,
        "surdispersion_pearson": (
            float(np.sum(pearson[positifs] ** 2) / max(positifs.sum() - 1, 1))
            if positifs.any() else np.nan
        ),
    }
