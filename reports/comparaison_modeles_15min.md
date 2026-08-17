# Étape 12 — Comparaison de modèles à 15 minutes : LightGBM, CatBoost, HistGradientBoosting

**Stage PFA Wafacash Maroc — prévision de l'activité MyWafacash multi-produits**

**Question unique** : CatBoost ou HistGradientBoosting battent-ils assez
clairement le LightGBM Poisson de référence pour justifier un changement de
modèle ?

C'est le dernier levier examiné. Les trois autres sont épuisés : les
hyperparamètres n'apportent rien (+0,06 %, D-061), le jeu de variables est déjà
bien constitué (étape 8.4), et la loi a été tranchée à l'étape 10 — Tweedie 1,3
gagne en MAE mais aggrave le biais négatif, et Poisson reste la référence.
XGBoost Poisson avait déjà été écarté (MAE 2,5461 contre 2,4027).

> **Le jeu de test n'a pas été ouvert.** Tout est mesuré sur les 503 jours de
> développement (2025-01-01 → 2026-05-17). Le test 2026-05-18 → 2026-07-27 reste
> scellé : ce module n'appelle jamais `charger_test`, et un garde-fou explicite
> (`_verifier_hors_test`) refuse toute ligne qui atteindrait cette période, pour
> **chaque modèle et chaque fenêtre**. Aucun hyperparamètre, aucun budget
> d'itérations et aucune sélection de modèle n'a regardé le test.

---

## 1. Configuration de chaque modèle

Les trois modèles partagent **exactement** : les 47 variables validées dans le
même ordre (source unique `lgbm.colonnes_explicatives`), les 11 fenêtres de
backtesting, les mêmes dates train/validation, l'horizon t+1, le périmètre
`produits_servis` (13 produits denses), la graine 42, le module de métriques et
le dénominateur du MASE. Le jeu est chargé **une seule fois** et partagé.

**Le LightGBM de référence n'a pas été réentraîné avec une configuration
différente** : il tourne sur `modele_lgbm` figé, tel que l'étape 10 l'a publié.

### Structure multi-produits — reproduite à l'identique

Le modèle est **global et multi-produits** : un seul modèle voit les 13 produits,
et `produit` est une variable **catégorielle native** parmi les 47 — sans encodage
one-hot. Aucun modèle séparé par produit n'a été créé : ce n'est pas ainsi que le
pipeline fonctionne, et changer la formulation du problème aurait rendu la
comparaison sans objet. Les deux catégorielles sont `produit` (42 modalités) et
`regime_tarifaire` (3 modalités), figées une seule fois sur le développement
entier par `lgbm.preparer_categorielles` — retyper tranche par tranche
produirait des codes différents entre entraînement et validation.

| Modèle | Objectif | Paramètres principaux | Arrêt |
|---|---|---|---|
| **LightGBM** (référence) | `poisson` | lr 0,05 · 63 feuilles · min_data 200 · ff 0,8 · bf 0,8 · λ₂ 1,0 | anticipé, `metric: l1`, patience 100 |
| **CatBoost** | `Poisson` | lr 0,05 · depth 6 (=64 feuilles) · min_data 200 · rsm 0,8 · λ₂ 1,0 | anticipé, MAE **sur l'échelle des comptages** (métrique personnalisée, voir §2 bis), patience 100 |
| **HistGB** | `poisson` | lr 0,05 · 63 feuilles · min_samples 200 · λ₂ 1,0 · max_bins 255 | **aucun** — budget fixe de **939** itérations |

**Justification des objectifs.** La cible est un comptage de transactions par
créneau, à forte masse en zéro. Les trois bibliothèques exposent une perte de
Poisson de même forme — déviance de Poisson, lien logarithmique, prédiction sur
l'échelle naturelle. C'est le seul choix qui rende l'écart mesuré attribuable à
l'**implémentation** plutôt qu'à la loi. Prendre `RMSE` chez l'un aurait fait
varier la loi et l'implémentation ensemble.

**Justification des hyperparamètres.** Ils sont **transposés** des valeurs figées
de LightGBM chaque fois que la correspondance a un sens, et non choisis. Aucune
recherche hyperparamétrique n'a été lancée — ce n'était pas l'objet, et l'étape 7
a déjà montré que le réglage fin n'apporte que +0,06 % sur ce jeu. L'alternative
— laisser les défauts de chaque bibliothèque — aurait comparé un modèle réglé à
deux modèles non réglés.

## 2. Les différences méthodologiques irréductibles

Trois bibliothèques ne sont pas trois jeux d'hyperparamètres. Ces écarts ne sont
pas corrigibles sans en fabriquer d'autres ; ils sont donc **mesurés avec**, et
publiés plutôt que cachés.

| aspect | lightgbm_poisson | catboost_poisson | histgb_poisson | consequence |
|---|---|---|---|---|
| Encodage des categorielles | partition des modalites (sans la cible) | statistiques de cible ordonnees (UTILISE la cible) | partition des modalites (sans la cible) | CatBoost differe en NATURE : une part d'un eventuel gain peut venir de l'encodage, non du booster. |
| Forme des arbres | asymetrique, 63 feuilles | symetrique (oblivious), depth 6 = 64 feuilles | asymetrique, 63 feuilles | Budget de feuilles equivalent, mais la symetrie contraint la structure de CatBoost. |
| Arret anticipe | sur la fenetre de validation reelle (metric l1) | sur la fenetre de validation reelle (eval_metric MAE) | AUCUN — budget d'iterations fixe | L'API sklearn n'accepte pas d'eval_set externe ; son arret natif decouperait une validation ALEATOIRE dans l'historique, hors protocole temporel. Budget fixe = moyenne des iterations LightGBM. |
| Sous-echantillonnage des lignes | bagging_fraction 0.8 | defaut (subsample refuse sous perte Poisson) | aucun equivalent expose | Non transposable ; les defauts sont conserves. |
| Echantillonnage des colonnes | feature_fraction 0.8 | rsm 0.8 (equivalent) | aucun equivalent expose | Transposable chez CatBoost seulement. |
| Objectif, variables, fenetres, perimetre, graine | Poisson / 47 variables / 11 fenetres / servis / 42 | Poisson / 47 variables / 11 fenetres / servis / 42 | Poisson / 47 variables / 11 fenetres / servis / 42 | IDENTIQUES pour les trois modeles. |

## 2 bis. Un défaut de dispositif trouvé et corrigé avant publication — D-066

**Sans cette correction, ce rapport aurait conclu que CatBoost est mauvais, et
il aurait eu tort.**

Sous `loss_function="Poisson"`, CatBoost optimise en interne le **prédicteur
linéaire** log(μ), et sa métrique `MAE` intégrée est évaluée **sur cette échelle
brute** : elle mesure `|log(μ) − y|`, non `|μ − y|`. LightGBM, avec `metric: l1`,
mesure bien `|μ − y|`. Les deux protocoles portent le même nom et ne mesurent pas
la même chose.

L'effet est déterminant, et surtout **silencieux**. Mesuré sur la fenêtre 1 :

| Itération | `\|log(μ) − y\|` (MAE natif) | Déviance de Poisson | MAE réel des comptages |
|---|---|---|---|
| 0 | 7,76 | 0,67 | — |
| 45 | **7,24 (minimum)** | −20,24 | — |
| 200 | 7,61 | −21,37 | — |
| 1199 | 7,82 | **−21,47 (minimum)** | **1,85** |

La quantité surveillée par l'arrêt anticipé **augmente pendant que le modèle
s'améliore réellement**. L'arrêt se déclenchait donc à la **46ᵉ itération** — là
où LightGBM en retient 411 à 1828 — et le CatBoost publié aurait été un modèle
tronqué prédisant une quasi-constante. Il aurait perdu la comparaison **par un
défaut de dispositif et non par ses qualités propres**.

Rien ne le signalait : aucune erreur n'est levée, la courbe d'arrêt paraît
normale, et 46 itérations est un nombre plausible pour qui n'a pas en tête
l'ordre de grandeur des autres modèles.

**Correction** : une métrique personnalisée (`catboost_model.MaeComptages`)
exponentie le prédicteur avant de calculer l'écart absolu — donc le même chiffre
que `metrics.mae`, et la même règle d'arrêt que LightGBM. Après correction,
CatBoost retient **255 à 1853 itérations** selon la fenêtre, le même ordre de
grandeur que LightGBM (182–2111). **C'est cette version corrigée qui est
évaluée ici**, et elle perd malgré tout.

> **Règle retenue pour l'avenir (D-066)** : un nombre d'itérations très inférieur
> à celui des modèles concurrents n'est pas une propriété du modèle — c'est
> d'abord un symptôme de dispositif à instruire avant toute publication.

### La différence qui compte le plus : l'encodage des catégorielles de CatBoost

CatBoost ne partitionne pas les modalités comme LightGBM : il les remplace par
des **statistiques de cible ordonnées** — une moyenne de cible calculée sur une
permutation aléatoire, n'utilisant que les lignes *précédentes* de cette
permutation. **Cet encodage utilise la cible**, là où celui de LightGBM ne
l'utilise pas.

Le schéma ordonné est précisément conçu pour éviter la fuite qu'un encodage
cible naïf produirait, et il ne regarde jamais la validation. Mais il reste une
différence **de nature**, pas d'hyperparamètre : si CatBoost gagne, une part du
gain peut venir de cet encodage et non du booster. Aucune des 47 variables n'est
ajoutée, retirée ni transformée pour autant.

Sur ce point précis, **HistGB est méthodologiquement plus proche de la
référence** que CatBoost : il partitionne les modalités sans utiliser la cible.

### La seconde : l'arrêt anticipé de HistGB

`HistGradientBoostingRegressor` n'accepte **aucun `eval_set` externe**,
contrairement à LightGBM et CatBoost. Son arrêt natif (`early_stopping=True`)
découpe lui-même une fraction du jeu d'entraînement **par tirage aléatoire** :
sur des données temporelles, ce tirage prend des lignes disséminées dans tout
l'historique et juge la convergence sur des créneaux entourés de leurs voisins
immédiats. Ce n'est pas le protocole du projet, qui évalue une prévision à t+1
sur une fenêtre **postérieure** à tout l'entraînement. L'utiliser aurait
fabriqué une comparaison artificielle, HistGB s'arrêtant sur un critère plus
facile que ses deux concurrents.

L'arrêt anticipé est donc **désactivé**, et le nombre d'itérations **fixé à
939** — la moyenne des itérations que LightGBM retient sur les
11 fenêtres, arrondie. Ce budget ne consomme aucune information de validation
propre à HistGB, et il est calculé sur les seules fenêtres de développement,
dans la même exécution : **le test n'y intervient jamais**.

**Ce que cela avantage et désavantage, honnêtement.** LightGBM et CatBoost
choisissent leur nombre d'itérations *par fenêtre*, en consommant leur
validation — un avantage optimiste. HistGB reçoit un budget unique, ni choisi ni
optimisé pour lui — un désavantage sur les fenêtres où l'optimum s'écarte de la
moyenne. Aucun arbitrage n'annule les deux effets ; celui-ci est écrit plutôt
que passé sous silence.

---

## 3. Tableau global des métriques

| modele | mae | mase | rmsse | biais | rmse | deviance_poisson | iterations_moyennes | duree_s |
|---|---|---|---|---|---|---|---|---|
| lightgbm_poisson | 2.422 | 0.863 | 1.595 | -0.102 | 5.299 | 1.939 | 938.800 | 449.400 |
| catboost_poisson | 2.529 | 0.911 | 1.667 | -0.118 | 5.551 | 2.064 | 1 127.200 | 3 729.900 |
| histgb_poisson | 2.682 | 0.861 | 1.597 | -0.199 | 6.625 | 2.195 | 939.000 | 945.200 |

### Pourquoi le MAE LightGBM vaut 2,4218 et non 2,4027

Le chiffre de référence publié à l'étape 10 est **2,4027** ; celui mesuré ici est
**2,4218**, soit **+0,78 %**. L'écart a été instruit avant publication — il ne
remet pas en cause la comparaison, et voici pourquoi.

Le modèle est **rigoureusement le même** : les itérations retenues sur les
11 fenêtres sont identiques au chiffre près (1308, 885, 686, 411, 705, 889, 416,
2111, 182, 1135, 1599), tout comme le périmètre, les variables et les lignes
évaluées. L'écart se concentre sur **deux fenêtres** :

| Fenêtre | MAE étape 10 | MAE étape 12 | Écart |
|---|---|---|---|
| 8 | 2,9952 | 2,8991 | **−0,096** |
| 9 | 3,2527 | 3,5467 | **+0,294** |
| les 9 autres | — | — | ≤ 0,003 (médiane 0,0024) |

La fenêtre 9 est celle où LightGBM ne retient que **182 itérations**, de loin le
pli le moins convergé. Un modèle arrêté si tôt reste sensible au
non-déterminisme d'exécution de LightGBM (ordonnancement multi-thread lors de la
construction des histogrammes), et l'effet se propage aux deux produits qui
pèsent le plus dans cette fenêtre — `versement propre` (13,78 → 15,37) et
`retrait` (6,80 → 7,83).

Vérification faite : **dans cette exécution, la fenêtre 9 est parfaitement
reproductible** — trois entraînements successifs redonnent 182 itérations et un
MAE de 3,5467 à l'identique. Le dispositif n'a donc rien d'aléatoire ; c'est la
variation d'une exécution à l'autre qui est en cause, sur un pli mal convergé.

**Portée** : +0,78 % représente **0,04 écart-type** de la dispersion
inter-fenêtres (0,4951, soit 20,4 % du MAE moyen). C'est deux ordres de grandeur
sous les écarts mesurés ici (−4,45 % et −10,73 %).

**Et surtout, la comparaison n'en dépend pas** : les trois modèles ont tourné
**dans la même exécution**, sur les mêmes fenêtres et face aux **mêmes**
prédictions LightGBM. Les deltas publiés opposent bien 2,4218 aux deux
challengers, jamais un chiffre issu d'une autre exécution.

### Comparaison relative à LightGBM

`delta` négatif = le challenger fait **mieux**. `amelioration_pct` positif = le challenger **réduit** le MAE.

| modele | amelioration_pct | delta_mae_pct | delta_mase_pct | delta_rmsse_pct | delta_biais_pct | delta_rmse_pct | delta_deviance_poisson_pct |
|---|---|---|---|---|---|---|---|
| catboost_poisson | -4.450 | 4.450 | 5.620 | 4.490 | 16.030 | 4.750 | 6.440 |
| histgb_poisson | -10.730 | 10.730 | -0.240 | 0.090 | 95.230 | 25.030 | 13.190 |

### Comparaison appariée fenêtre à fenêtre

| modele | mae | delta_mae | delta_mae_pct | amelioration_pct | ecart_type_apparie | signal_sur_bruit | concluant | n_fenetres_gagnees | n_fenetres_perdues | p_test_de_signe | verdict_seuil |
|---|---|---|---|---|---|---|---|---|---|---|---|
| lightgbm_poisson | 2.422 | 0.000 | 0.000 | — | — | — | 0 | 0 | 0 | — | reference |
| catboost_poisson | 2.529 | 0.108 | 4.450 | -4.450 | 0.151 | 0.720 | 0 | 1 | 10 | 0.012 | degrade |
| histgb_poisson | 2.682 | 0.260 | 10.730 | -10.730 | 0.267 | 0.980 | 0 | 1 | 10 | 0.012 | degrade |

> Rappel méthodologique : `ecart_type_apparie` et `signal_sur_bruit` supposent des fenêtres indépendantes, ce qu'elles ne sont pas — l'origine d'entraînement étant extensible, la fenêtre 11 s'entraîne sur un jeu qui contient intégralement celui de la fenêtre 1. **Ces deux colonnes sont optimistes.** C'est pourquoi le compte de fenêtres gagnées et le test de signe sont publiés à côté.


---

## 4. Tableau par fenêtre

| fenetre | modele | debut_validation | fin_validation | jours_entrainement | mae | mase | rmsse | biais | rmse | deviance_poisson | n_produits |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | catboost_poisson | 2025-07-14 | 2025-08-10 | 180 | 1.792 | 0.810 | 1.230 | -0.024 | 3.487 | 1.250 | 13 |
| 1 | histgb_poisson | 2025-07-14 | 2025-08-10 | 180 | 2.715 | 0.809 | 1.336 | 0.597 | 10.194 | 2.090 | 13 |
| 1 | lightgbm_poisson | 2025-07-14 | 2025-08-10 | 180 | 1.747 | 0.790 | 1.206 | -0.068 | 3.361 | 1.175 | 13 |
| 2 | catboost_poisson | 2025-08-11 | 2025-09-07 | 208 | 1.981 | 0.885 | 1.388 | -0.165 | 3.748 | 1.359 | 13 |
| 2 | histgb_poisson | 2025-08-11 | 2025-09-07 | 208 | 2.178 | 0.877 | 1.385 | -0.161 | 4.527 | 1.399 | 13 |
| 2 | lightgbm_poisson | 2025-08-11 | 2025-09-07 | 208 | 1.931 | 0.867 | 1.357 | -0.184 | 3.591 | 1.282 | 13 |
| 3 | catboost_poisson | 2025-09-08 | 2025-10-05 | 236 | 2.291 | 1.012 | 1.652 | -0.272 | 4.451 | 1.607 | 13 |
| 3 | histgb_poisson | 2025-09-08 | 2025-10-05 | 236 | 2.391 | 0.993 | 1.621 | -0.270 | 4.742 | 1.530 | 13 |
| 3 | lightgbm_poisson | 2025-09-08 | 2025-10-05 | 236 | 2.225 | 0.988 | 1.610 | -0.236 | 4.251 | 1.462 | 13 |
| 4 | catboost_poisson | 2025-10-06 | 2025-11-02 | 264 | 2.153 | 0.988 | 1.576 | -0.153 | 3.626 | 1.456 | 13 |
| 4 | histgb_poisson | 2025-10-06 | 2025-11-02 | 264 | 2.230 | 0.979 | 1.567 | -0.400 | 3.866 | 1.446 | 13 |
| 4 | lightgbm_poisson | 2025-10-06 | 2025-11-02 | 264 | 2.106 | 0.968 | 1.539 | -0.243 | 3.542 | 1.378 | 13 |
| 5 | catboost_poisson | 2025-11-03 | 2025-11-30 | 292 | 2.598 | 0.864 | 1.348 | -0.143 | 5.183 | 1.541 | 13 |
| 5 | histgb_poisson | 2025-11-03 | 2025-11-30 | 292 | 2.900 | 0.819 | 1.351 | -0.609 | 7.027 | 1.691 | 13 |
| 5 | lightgbm_poisson | 2025-11-03 | 2025-11-30 | 292 | 2.469 | 0.807 | 1.292 | -0.067 | 4.973 | 1.382 | 13 |
| 6 | catboost_poisson | 2025-12-01 | 2025-12-28 | 320 | 2.458 | 0.787 | 1.225 | 0.014 | 4.646 | 1.450 | 13 |
| 6 | histgb_poisson | 2025-12-01 | 2025-12-28 | 320 | 2.567 | 0.759 | 1.212 | 0.280 | 5.145 | 1.424 | 13 |
| 6 | lightgbm_poisson | 2025-12-01 | 2025-12-28 | 320 | 2.349 | 0.749 | 1.184 | 0.082 | 4.348 | 1.327 | 13 |
| 7 | catboost_poisson | 2025-12-29 | 2026-01-25 | 348 | 2.368 | 0.803 | 1.415 | -0.157 | 5.002 | 1.652 | 13 |
| 7 | histgb_poisson | 2025-12-29 | 2026-01-25 | 348 | 2.526 | 0.786 | 1.435 | -0.503 | 5.702 | 1.759 | 13 |
| 7 | lightgbm_poisson | 2025-12-29 | 2026-01-25 | 348 | 2.299 | 0.771 | 1.365 | -0.175 | 4.772 | 1.570 | 13 |
| 8 | catboost_poisson | 2026-01-26 | 2026-02-22 | 376 | 3.419 | 1.210 | 2.124 | 0.522 | 6.666 | 2.647 | 13 |
| 8 | histgb_poisson | 2026-01-26 | 2026-02-22 | 376 | 2.979 | 0.925 | 1.598 | -0.181 | 6.037 | 2.099 | 13 |
| 8 | lightgbm_poisson | 2026-01-26 | 2026-02-22 | 376 | 2.899 | 0.918 | 1.584 | 0.071 | 5.755 | 2.014 | 13 |
| 9 | catboost_poisson | 2026-02-23 | 2026-03-22 | 404 | 3.454 | 1.089 | 3.911 | -0.674 | 14.353 | 6.363 | 13 |
| 9 | histgb_poisson | 2026-02-23 | 2026-03-22 | 404 | 3.493 | 1.010 | 3.655 | -0.778 | 14.480 | 7.387 | 13 |
| 9 | lightgbm_poisson | 2026-02-23 | 2026-03-22 | 404 | 3.547 | 1.130 | 4.040 | -0.069 | 14.346 | 6.621 | 13 |
| 10 | catboost_poisson | 2026-03-23 | 2026-04-19 | 432 | 2.468 | 0.740 | 1.113 | -0.221 | 4.434 | 1.584 | 13 |
| 10 | histgb_poisson | 2026-03-23 | 2026-04-19 | 432 | 2.509 | 0.703 | 1.078 | -0.221 | 4.710 | 1.515 | 13 |
| 10 | lightgbm_poisson | 2026-03-23 | 2026-04-19 | 432 | 2.378 | 0.701 | 1.073 | -0.263 | 4.305 | 1.454 | 13 |
| 11 | catboost_poisson | 2026-04-20 | 2026-05-17 | 460 | 2.899 | 0.825 | 1.298 | -0.007 | 5.444 | 1.746 | 11 |
| 11 | histgb_poisson | 2026-04-20 | 2026-05-17 | 460 | 3.068 | 0.801 | 1.276 | 0.111 | 6.416 | 1.730 | 11 |
| 11 | lightgbm_poisson | 2026-04-20 | 2026-05-17 | 460 | 2.737 | 0.793 | 1.245 | 0.059 | 4.995 | 1.614 | 11 |

### Écart à LightGBM, fenêtre par fenêtre

| fenetre | mae_lightgbm | mae_catboost_poisson | mae_histgb_poisson | debut_validation | delta_pct_catboost_poisson | gagne_catboost_poisson | delta_pct_histgb_poisson | gagne_histgb_poisson |
|---|---|---|---|---|---|---|---|---|
| 1 | 1.747 | 1.792 | 2.715 | 2025-07-14 | 2.550 | 0 | 55.380 | 0 |
| 2 | 1.931 | 1.981 | 2.178 | 2025-08-11 | 2.570 | 0 | 12.780 | 0 |
| 3 | 2.225 | 2.291 | 2.391 | 2025-09-08 | 2.930 | 0 | 7.450 | 0 |
| 4 | 2.106 | 2.153 | 2.230 | 2025-10-06 | 2.270 | 0 | 5.910 | 0 |
| 5 | 2.469 | 2.598 | 2.900 | 2025-11-03 | 5.210 | 0 | 17.440 | 0 |
| 6 | 2.349 | 2.458 | 2.567 | 2025-12-01 | 4.640 | 0 | 9.290 | 0 |
| 7 | 2.299 | 2.368 | 2.526 | 2025-12-29 | 2.990 | 0 | 9.880 | 0 |
| 8 | 2.899 | 3.419 | 2.979 | 2026-01-26 | 17.930 | 0 | 2.770 | 0 |
| 9 | 3.547 | 3.454 | 3.493 | 2026-02-23 | -2.610 | 1 | -1.500 | 1 |
| 10 | 2.378 | 2.468 | 2.509 | 2026-03-23 | 3.800 | 0 | 5.510 | 0 |
| 11 | 2.737 | 2.899 | 3.068 | 2026-04-20 | 5.900 | 0 | 12.070 | 0 |

---

## 5. Analyse de stabilité

La question n'est pas seulement « le challenger gagne-t-il en moyenne ? » mais « gagne-t-il **régulièrement** ? ». Un gain concentré sur une période est un accident de conjoncture ; un gain réparti est une propriété du modèle.

| modele | n_fenetres | n_gagnees | n_perdues | delta_pct_moyen | delta_pct_median | delta_pct_ecart_type | delta_pct_min | delta_pct_max | part_du_gain_fenetre_max | delta_pct_premiere_moitie | delta_pct_seconde_moitie |
|---|---|---|---|---|---|---|---|---|---|---|---|
| catboost_poisson | 11 | 1 | 10 | 4.380 | 2.990 | 5.010 | -2.610 | 17.930 | 1.000 | 3.110 | 5.440 |
| histgb_poisson | 11 | 1 | 10 | 12.450 | 9.290 | 15.130 | -1.500 | 55.380 | 1.000 | 19.790 | 6.340 |

Lecture des deux indicateurs décisifs :

- **`part_du_gain_fenetre_max`** — fraction du gain total portée par la seule
  meilleure fenêtre. Proche de 1, le résultat tient à une période et ne se
  généralise pas. C'était le défaut de l'étape 8.5, où le pli 3 portait presque
  tout l'écart.
- **`delta_pct_premiere_moitie` contre `delta_pct_seconde_moitie`** — les fenêtres
  récentes ressemblent le plus au test. Un gain qui s'y effondre est un mauvais
  présage, même si la moyenne globale reste favorable.


---

## 6. Tableau par produit


### catboost_poisson

Zone morte de ±2 %. **0 amélioré(s), 3 égalisé(s), 10 dégradé(s)** sur 13 produits.

| produit | mae_lightgbm | mae_challenger | delta_mae | delta_pct | fenetres_gagnees | fenetres_evaluees | verdict |
|---|---|---|---|---|---|---|---|
| mobile to mobile réception | 5.867 | 6.006 | 0.139 | 2.370 | 0 | 11 | degrade |
| mobile to mobile emission | 5.867 | 6.006 | 0.139 | 2.370 | 0 | 11 | degrade |
| retrait | 5.781 | 6.151 | 0.370 | 6.400 | 1 | 11 | degrade |
| versement propre | 5.301 | 5.558 | 0.257 | 4.860 | 1 | 11 | degrade |
| Paiment facture | 1.446 | 1.474 | 0.028 | 1.950 | 4 | 11 | egalise |
| payement binga | 1.379 | 1.422 | 0.043 | 3.120 | 1 | 11 | degrade |
| versement tiers | 1.261 | 1.490 | 0.229 | 18.180 | 1 | 11 | degrade |
| mobile to mobile Réception Confrère | 1.192 | 1.189 | -0.003 | -0.240 | 5 | 11 | egalise |
| CMI TO WALLET | 1.048 | 1.074 | 0.027 | 2.560 | 1 | 11 | degrade |
| mobile to mobile emission Confrère | 0.923 | 0.939 | 0.015 | 1.650 | 2 | 11 | egalise |
| emission cash express | 0.466 | 0.481 | 0.015 | 3.240 | 1 | 11 | degrade |
| Micro Paiement - Paiement commerçant Emission | 0.281 | 0.347 | 0.066 | 23.300 | 1 | 10 | degrade |
| Micro Paiement - Paiement commerçant Réception | 0.281 | 0.347 | 0.066 | 23.360 | 1 | 10 | degrade |

### histgb_poisson

Zone morte de ±2 %. **3 amélioré(s), 7 égalisé(s), 3 dégradé(s)** sur 13 produits.

> **Lecture indispensable : le −10,73 % de HistGB est porté par un seul
> produit.** Sur 13 produits, 10 sont égalisés ou améliorés — et sur les petits
> volumes, HistGB gagne même régulièrement (7 à 8 fenêtres sur 11 pour
> `CMI TO WALLET`, `emission cash express`, les deux `Micro Paiement`).
>
> La dégradation vient de **`retrait` : +54,5 %** (MAE 5,78 → 8,93, **0 fenêtre
> gagnée sur 11**), soit à lui seul +3,15 de MAE sur une moyenne non pondérée de
> 13 produits — c'est-à-dire **+0,24 sur le MAE global de 2,68**. Sans ce
> produit, HistGB serait au niveau de LightGBM.
>
> Ce n'est pas une raison de le retenir, c'est une raison de ne pas le retenir :
> `retrait` est le **premier produit du périmètre en volume** (107 664
> transactions en moyenne par fenêtre). Un modèle qui échoue sur le produit le
> plus lourd, sur **toutes** les fenêtres sans exception, n'est pas utilisable
> en production quel que soit son comportement ailleurs.
>
> L'échec est par ailleurs cohérent avec le dispositif : `retrait` est le produit
> dont l'optimum d'itérations s'écarte le plus de la moyenne, et c'est
> précisément lui qui pâtit le plus du budget fixe de 939 itérations imposé à
> HistGB faute d'`eval_set` externe (section 2). Une part de cette dégradation
> est donc imputable à la contrainte d'API, non au booster — mais elle n'est pas
> corrigeable sans rompre l'équité du protocole.

| produit | mae_lightgbm | mae_challenger | delta_mae | delta_pct | fenetres_gagnees | fenetres_evaluees | verdict |
|---|---|---|---|---|---|---|---|
| mobile to mobile réception | 5.867 | 6.046 | 0.179 | 3.060 | 1 | 11 | degrade |
| mobile to mobile emission | 5.867 | 6.046 | 0.179 | 3.060 | 1 | 11 | degrade |
| retrait | 5.781 | 8.930 | 3.149 | 54.460 | 0 | 11 | degrade |
| versement propre | 5.301 | 5.252 | -0.049 | -0.920 | 3 | 11 | egalise |
| Paiment facture | 1.446 | 1.447 | 0.001 | 0.070 | 4 | 11 | egalise |
| payement binga | 1.379 | 1.377 | -0.002 | -0.120 | 6 | 11 | egalise |
| versement tiers | 1.261 | 1.175 | -0.086 | -6.850 | 6 | 11 | ameliore |
| mobile to mobile Réception Confrère | 1.192 | 1.187 | -0.005 | -0.460 | 7 | 11 | egalise |
| CMI TO WALLET | 1.048 | 1.043 | -0.004 | -0.430 | 7 | 11 | egalise |
| mobile to mobile emission Confrère | 0.923 | 0.918 | -0.005 | -0.580 | 7 | 11 | egalise |
| emission cash express | 0.466 | 0.461 | -0.006 | -1.220 | 7 | 11 | egalise |
| Micro Paiement - Paiement commerçant Emission | 0.281 | 0.270 | -0.011 | -3.970 | 8 | 10 | ameliore |
| Micro Paiement - Paiement commerçant Réception | 0.281 | 0.270 | -0.011 | -3.950 | 8 | 10 | ameliore |

---

## 7. Analyse du biais

Le biais est **signé** : négatif, le modèle sous-estime. C'est la raison pour
laquelle Tweedie 1,3 a été écarté à l'étape 10 malgré un meilleur MAE — un
modèle qui sous-estime systématiquement est inutilisable pour un objectif de
dimensionnement. Il est donc regardé ici aussi, globalement **et** produit par
produit.

Biais global : LightGBM **-0.1017**, CatBoost **-0.1179**, HistGB **-0.1985**.

`ecart_abs_*` positif = le biais du challenger s'**éloigne** de zéro (aggravation),
négatif = il s'en rapproche.

| produit | biais_lightgbm | biais_catboost_poisson | ecart_abs_catboost_poisson | biais_histgb_poisson | ecart_abs_histgb_poisson | volume_moyen |
|---|---|---|---|---|---|---|
| retrait | -0.505 | -0.801 | 0.295 | 0.014 | -0.491 | 107 664.300 |
| mobile to mobile réception | -0.502 | -0.183 | -0.319 | -0.794 | 0.292 | 74 848.800 |
| mobile to mobile emission | -0.507 | -0.183 | -0.324 | -0.794 | 0.287 | 74 848.600 |
| versement propre | 0.164 | -0.191 | 0.026 | -0.691 | 0.527 | 57 794.500 |
| Paiment facture | -0.036 | -0.217 | 0.181 | -0.052 | 0.016 | 8 106.100 |
| payement binga | -0.036 | -0.150 | 0.114 | -0.034 | -0.002 | 7 283.500 |
| mobile to mobile Réception Confrère | 0.011 | -0.124 | 0.113 | 0.000 | -0.011 | 5 718.500 |
| versement tiers | 0.048 | 0.167 | 0.119 | -0.207 | 0.159 | 5 533.700 |
| CMI TO WALLET | 0.022 | 0.049 | 0.027 | 0.018 | -0.004 | 4 773.400 |
| mobile to mobile emission Confrère | 0.005 | -0.055 | 0.050 | -0.003 | -0.002 | 3 635.700 |
| emission cash express | -0.000 | 0.020 | 0.020 | -0.009 | 0.009 | 1 175.500 |
| Micro Paiement - Paiement commerçant Emission | 0.018 | 0.086 | 0.068 | 0.004 | -0.014 | 1 010.600 |
| Micro Paiement - Paiement commerçant Réception | 0.018 | 0.086 | 0.068 | 0.004 | -0.014 | 1 010.600 |

---

## 8. Garde-fous — anti-fuite et équité

Vérifiés **pour chaque modèle et chaque fenêtre**, avant tout apprentissage.
Une violation interrompt l'exécution ; aucun résultat n'est publié en cas
d'échec.

1. `max(date entraînement) < min(date validation)` — sur les données réellement
   passées au modèle, pas sur les bornes théoriques de la fenêtre.
2. Aucune ligne n'atteint la période de test, à aucun stade.
3. Aucune colonne exclue (cible, horodatage, `pred_*` des baselines) n'entre
   dans la matrice explicative.
4. Les trois modèles reçoivent la **même liste de variables, dans le même
   ordre**.
5. Les trois modèles voient les **mêmes fenêtres, aux mêmes dates**.
6. Les trois modèles voient le **même périmètre** : mêmes lignes, mêmes
   produits.
7. Graine 42 pour les trois, reproductibilité vérifiée par les tests.


**Antériorité temporelle par fenêtre** (modèle de référence)

| fenetre | max_date_entrainement | min_date_validation | ecart_heures | anteriorite_verifiee |
|---|---|---|---|---|
| 1 | 2025-07-13T00:00:00 | 2025-07-14T00:00:00 | 24.000 | 1 |
| 2 | 2025-08-10T00:00:00 | 2025-08-11T00:00:00 | 24.000 | 1 |
| 3 | 2025-09-07T00:00:00 | 2025-09-08T00:00:00 | 24.000 | 1 |
| 4 | 2025-10-05T00:00:00 | 2025-10-06T00:00:00 | 24.000 | 1 |
| 5 | 2025-11-02T00:00:00 | 2025-11-03T00:00:00 | 24.000 | 1 |
| 6 | 2025-11-30T00:00:00 | 2025-12-01T00:00:00 | 24.000 | 1 |
| 7 | 2025-12-28T00:00:00 | 2025-12-29T00:00:00 | 24.000 | 1 |
| 8 | 2026-01-25T00:00:00 | 2026-01-26T00:00:00 | 24.000 | 1 |
| 9 | 2026-02-22T00:00:00 | 2026-02-23T00:00:00 | 24.000 | 1 |
| 10 | 2026-03-22T00:00:00 | 2026-03-23T00:00:00 | 24.000 | 1 |
| 11 | 2026-04-19T00:00:00 | 2026-04-20T00:00:00 | 24.000 | 1 |

**Même liste de variables pour les trois modèles**

| modele | n_variables | identique_a_reference | manquantes | supplementaires | meme_ordre |
|---|---|---|---|---|---|
| lightgbm_poisson | 47 | 1 | - | - | 1 |
| catboost_poisson | 47 | 1 | - | - | 1 |
| histgb_poisson | 47 | 1 | - | - | 1 |

**Mêmes fenêtres pour les trois modèles**

| modele | n_fenetres | dates_identiques_a_reference | anteriorite_verifiee_partout |
|---|---|---|---|
| lightgbm_poisson | 11 | 1 | 1 |
| catboost_poisson | 11 | 1 | 1 |
| histgb_poisson | 11 | 1 | 1 |

**Même périmètre pour les trois modèles**

| modele | lignes_entrainement_total | lignes_validation_total | produits_entrainement | perimetre_identique_a_reference |
|---|---|---|---|---|
| lightgbm_poisson | 4 332 665 | 381 688 | 13 | 1 |
| catboost_poisson | 4 332 665 | 381 688 | 13 | 1 |
| histgb_poisson | 4 332 665 | 381 688 | 13 | 1 |

**Disponibilité des variables au moment de prédire**

| nature | variables |
|---|---|
| calendaire | 30 |
| passe_strict | 17 |

Toutes les variables explicatives sont classées en passé strict (décalages, fenêtres glissantes) ou calendaires (connues à l'avance).


**Itérations effectivement utilisées, par modèle et par fenêtre**

| fenetre | catboost_poisson | histgb_poisson | lightgbm_poisson |
|---|---|---|---|
| 1 | 1 768 | 939 | 1 308 |
| 2 | 1 853 | 939 | 885 |
| 3 | 1 093 | 939 | 686 |
| 4 | 891 | 939 | 411 |
| 5 | 586 | 939 | 705 |
| 6 | 1 022 | 939 | 889 |
| 7 | 1 548 | 939 | 416 |
| 8 | 255 | 939 | 2 111 |
| 9 | 1 000 | 939 | 182 |
| 10 | 1 115 | 939 | 1 135 |
| 11 | 1 268 | 939 | 1 599 |

**Géométrie des fenêtres**

| fenetre | debut_entrainement | fin_entrainement | jours_entrainement | debut_validation | fin_validation | jours_validation |
|---|---|---|---|---|---|---|
| 1 | 2025-01-15 | 2025-07-13 | 180 | 2025-07-14 | 2025-08-10 | 28 |
| 2 | 2025-01-15 | 2025-08-10 | 208 | 2025-08-11 | 2025-09-07 | 28 |
| 3 | 2025-01-15 | 2025-09-07 | 236 | 2025-09-08 | 2025-10-05 | 28 |
| 4 | 2025-01-15 | 2025-10-05 | 264 | 2025-10-06 | 2025-11-02 | 28 |
| 5 | 2025-01-15 | 2025-11-02 | 292 | 2025-11-03 | 2025-11-30 | 28 |
| 6 | 2025-01-15 | 2025-11-30 | 320 | 2025-12-01 | 2025-12-28 | 28 |
| 7 | 2025-01-15 | 2025-12-28 | 348 | 2025-12-29 | 2026-01-25 | 28 |
| 8 | 2025-01-15 | 2026-01-25 | 376 | 2026-01-26 | 2026-02-22 | 28 |
| 9 | 2025-01-15 | 2026-02-22 | 404 | 2026-02-23 | 2026-03-22 | 28 |
| 10 | 2025-01-15 | 2026-03-22 | 432 | 2026-03-23 | 2026-04-19 | 28 |
| 11 | 2025-01-15 | 2026-04-19 | 460 | 2026-04-20 | 2026-05-17 | 28 |

Chevauchement entre fenêtres de validation : **non**.


---

## 9. Verdict final

```
LightGBM Poisson :
MAE = 2.4218

CatBoost :
MAE = 2.5294
Δ vs LightGBM = +4.45 %

HistGradientBoosting :
MAE = 2.6816
Δ vs LightGBM = +10.73 %
```

`Δ` négatif = le challenger réduit le MAE (il fait mieux).

| Axe | Meilleur modèle |
|---|---|
| MAE | **lightgbm_poisson** |
| MASE | **histgb_poisson** |
| RMSSE | **lightgbm_poisson** |
| RMSE | **lightgbm_poisson** |
| Biais (le plus proche de zéro) | **lightgbm_poisson** |
| Stabilité (plus faible dispersion du MAE entre fenêtres) | **histgb_poisson** |

> **Les deux lignes en faveur de HistGB sont des artefacts de mesure et ne
> doivent pas être lues comme des victoires.**
>
> - **MASE (0,8609 contre 0,8630)** — l'écart est de **0,24 %**, très en deçà du
>   seuil de négligeabilité de 1 %. Le MASE divise par le dénominateur du naïf
>   saisonnier, calculé **par produit** : il repondère mécaniquement en faveur
>   des petits produits, là où HistGB se comporte bien, et atténue son échec sur
>   `retrait`. Le MAE, le RMSSE et le RMSE — qui ne font pas cette
>   repondération — donnent tous les trois LightGBM gagnant.
> - **Stabilité** — une faible dispersion inter-fenêtres n'est une qualité que
>   si le niveau d'erreur est bon. HistGB est régulier **à un MAE 10,7 % plus
>   élevé** : il est stablement moins bon. La régularité découle d'ailleurs
>   directement de son budget d'itérations fixe (939 partout), qui supprime la
>   variation que l'arrêt anticipé introduit chez les deux autres.
>
> Aucune de ces deux lignes ne renverse le verdict : sur les métriques de
> décision du projet, LightGBM gagne.

### Règle de décision appliquée

| Amélioration du MAE | Lecture |
|---|---|
| < 1 % | négligeable |
| 1–3 % | intéressante mais insuffisante seule ; exige stabilité **et** biais |
| > 3 % | réellement intéressante, sous réserve de stabilité et d'absence de dégradation produit |

Ces seuils ne sont pas des tests statistiques formels : c'est une règle pratique
destinée à éviter de changer d'architecture sur un gain marginal. Un changement
exige **deux conditions conjointes** : un gain ≥ 3 % **et** une victoire sur au
moins 8 fenêtres sur 11.

### Réponses explicites


**CatBoost mérite-t-il de remplacer LightGBM ? NON** — il **dégrade** le MAE de 4.45 %, il gagne **1 fenêtre sur 11**, son biais s'**éloigne** de zéro (-0.1179 contre -0.1017).


**HistGradientBoosting mérite-t-il de remplacer LightGBM ? NON** — il **dégrade** le MAE de 10.73 %, il gagne **1 fenêtre sur 11**, son biais s'**éloigne** de zéro (-0.1985 contre -0.1017).


### Conclusion

> **LightGBM reste le modèle retenu et la recherche de modèles 15 min doit être
> arrêtée.**

Aucun challenger ne bat clairement la référence. Les quatre leviers possibles
ont maintenant tous été mesurés et épuisés :

| Levier | Étape | Résultat |
|---|---|---|
| Hyperparamètres | 7 | +0,06 % — négligeable (D-061) |
| Jeu de variables | 8.4 | aucune famille superflue |
| Fonction objectif | 8.5 / 10 | Tweedie 1,3 gagne en MAE mais aggrave le biais |
| **Implémentation** | **12** | **XGBoost, CatBoost et HistGB écartés** |

La performance à 15 minutes est limitée par le **signal disponible dans les
données**, non par le choix de la bibliothèque de gradient boosting. Poursuivre
la recherche de modèles à cette maille consommerait du temps sans perspective de
gain.


---

## Reproductibilité

```bash
python -m src.models.run_comparaison_modeles
```

Graine `42`. Exports : `data/processed/comparaison_modeles_*.csv`.

**Aucune décision n'est appliquée par ce module.** `config.yaml` n'est pas
modifié : le modèle de production reste LightGBM Poisson tant qu'une décision
journalisée n'en dispose pas autrement. CatBoost et HistGradientBoosting sont
des **challengers expérimentaux**.

**Le test final n'a pas été ouvert** et reste scellé pour l'évaluation finale.
