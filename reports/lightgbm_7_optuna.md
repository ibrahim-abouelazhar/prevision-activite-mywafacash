# Étape 7 — Optimisation des hyperparamètres LightGBM (Optuna)

**Stage PFA Wafacash Maroc — prévision de l'activité MyWafacash multi-produits**

Objectif : trouver la configuration optimale de LightGBM pour chaque maille
temporelle, sans modifier les variables explicatives ni accéder au jeu de test.

> **Le jeu de test n'a pas été ouvert.** L'optimisation et l'évaluation portent
> exclusivement sur les quatre plis de validation, avec le dispositif standard.

---

## Dispositif

| Élément | Valeur |
|---|---|
| Optimiseur | Optuna, TPESampler(seed=42) |
| Pruner | MedianPruner (5 startup trials, 1 warmup step) |
| Trials par maille | 50 |
| Métrique 15min/heure | MASE non pondéré (produits servis) |
| Métrique jour | Déviance de Poisson non pondérée (produits servis) |
| Filtrage validation | `True` (correctif 6c activé, D-058) |
| Périmètre `15min` | `produits_servis` (D-059) |
| Périmètre `heure` | `produits_servis` (D-059) |
| Périmètre `jour` | `tous_produits` (D-005) |
| Runs MLflow | 3 |

---

## a) Hyperparamètres retenus

Tableau comparatif par maille : les réglages figés de 6b face aux réglages
retenus par Optuna. **Ce tableau ne dit pas ce que ces réglages apportent** —
c'est l'objet de la section a bis, et la réponse y est décevante.


### Maille `15min`

Meilleur score Optuna : **0.8631** (mase) | 37 trials élagués sur 50 | durée : 29161.8 s

| paramètre | figé 6b | optimisé 7 |
|---|---|---|
| learning_rate | 0.050 | 0.073 |
| num_leaves | 63 | 85.000 |
| min_data_in_leaf | 200 | 369.000 |
| feature_fraction | 0.800 | 0.608 |
| bagging_fraction | 0.800 | 0.988 |
| lambda_l1 | — | 0.310 |
| lambda_l2 | 1.000 | 0.000 |

### Maille `heure`

Meilleur score Optuna : **1.2594** (mase) | 25 trials élagués sur 50 | durée : 1678.9 s

| paramètre | figé 6b | optimisé 7 |
|---|---|---|
| learning_rate | 0.050 | 0.035 |
| num_leaves | 63 | 83.000 |
| min_data_in_leaf | 200 | 95.000 |
| feature_fraction | 0.800 | 0.674 |
| bagging_fraction | 0.800 | 0.964 |
| lambda_l1 | — | 0.000 |
| lambda_l2 | 1.000 | 0.000 |

### Maille `jour`

Meilleur score Optuna : **520.7575** (deviance_poisson) | 41 trials élagués sur 50 | durée : 489.6 s

| paramètre | figé 6b | optimisé 7 |
|---|---|---|
| learning_rate | 0.050 | 0.073 |
| num_leaves | 63 | 85.000 |
| min_data_in_leaf | 200 | 369.000 |
| feature_fraction | 0.800 | 0.608 |
| bagging_fraction | 0.800 | 0.988 |
| lambda_l1 | — | 0.310 |
| lambda_l2 | 1.000 | 0.000 |


---

## a bis) Ce que ces hyperparamètres apportent — la mesure décisive

Comparer les *valeurs* des hyperparamètres ne dit rien de leur apport, et
comparer le modèle optimisé aux *baselines* ne le dit pas davantage : l'écart aux
baselines mélange l'effet des hyperparamètres avec celui du périmètre (D-059) et
celui de l'arrêt anticipé (D-058), tous deux acquis en 6c.

Le **témoin** isole la seule variable qui change ici : mêmes plis, même
périmètre, même arrêt anticipé, hyperparamètres figés de 6b. Il est fourni par le
tableau de diagnostic de `reports/ablation_6c.md`, qui a mesuré exactement cette
configuration.

| maille | MAE — hyperparamètres **figés 6b** | MAE — **optimisés** Optuna | apport | durée de l'étude |
|---|---:|---:|---:|---:|
| `15min` | 2,546 | **2,5444** | **+0,06 %** | 29 161,8 s (8 h 06) |
| `heure` | 0,655 | **0,6519** | **+0,49 %** | 1 678,9 s |
| `jour` | — | 247,35 | **non mesuré** | 489,6 s |

MAE non pondéré sur les produits servis et actifs. Le chiffre de l'étape 7 est
vérifié deux fois : moyenne des MAE du tableau §b, et `mae_non_ponderee` du run
MLflow (2,544384 à 15 minutes).

> ### L'apport des hyperparamètres est nul
>
> Il se compte en centièmes de pour cent, quand l'écart-type inter-plis du MAE va
> de 0,03 à 4,18 selon le produit : le gain est inférieur de **deux à trois
> ordres de grandeur** à la dispersion. À titre de comparaison, le correctif
> `filtrer_validation` de 6c avait rapporté **26 %** sans toucher un seul
> hyperparamètre.
>
> Ce n'est pas un échec de l'étape, c'est son résultat : **sur ce problème, le
> réglage de LightGBM n'est pas le levier.**

**Le témoin de la maille `jour` manque** : l'ablation de 6c n'a porté que sur
`15min` et `heure`. Il sera produit à la prochaine exécution — `evaluer_temoin`
est désormais appelé systématiquement, pour quatre entraînements de plus par
maille contre 50 essais pour l'étude elle-même.

### Pourquoi l'optimisation ne pouvait pas donner grand-chose

| maille | essais | élagués | **complets** |
|---|---:|---:|---:|
| `15min` | 50 | 37 | **13** |
| `heure` | 50 | 25 | **25** |
| `jour` | 50 | 41 | **9** |

`TPESampler` ne construit son modèle que sur les essais `COMPLETE`, et il lui en
faut dix pour quitter sa phase d'amorçage aléatoire. **À la maille `jour`, avec
9 essais complets, il ne l'a jamais quittée** : l'étude s'est réduite à une
recherche aléatoire de 9 points.

La preuve est dans le tableau de la section a) : les hyperparamètres retenus au
`jour` sont **identiques au dernier chiffre** à ceux de `15min`. Même graine,
même espace de recherche, même rang d'essai dans l'amorçage — donc mêmes valeurs.
Deux mailles aux volumes et aux distributions incomparables ne partagent pas un
optimum à six décimales : c'est la signature d'un tirage, pas d'une optimisation.

`MedianPruner(n_startup_trials=5, n_warmup_steps=1)` sur quatre plis seulement
élague dès le deuxième pli, d'où ces taux.

---

## b) Verdict produit par produit — modèle optimisé

Une ligne par produit, à sa maille d'affectation. Le verdict porte sur le MAE
moyen des quatre plis, avec une zone morte de ±2 %.

**La colonne `écart / ±` est celle qui décide.** Elle rapporte l'écart au
meilleur prédicteur de référence à la plus grande des deux dispersions
inter-plis. Sur quatre plis, un écart inférieur à 1 ne démontre rien : la zone
morte de ±2 % est relative au MAE, pas à sa variabilité, et ne dit rien de
statistique. `concluant = 1` signale les écarts d'au moins un écart-type.

Le test est **conservateur** : les erreurs du modèle et de sa baseline sont
corrélées d'un pli à l'autre, et un test apparié — écart-type de la différence
pli à pli — serait plus puissant. Il exige les MAE par pli des deux côtés, qui
n'ont pas été persistés à cette exécution.

| maille | verdicts concluants |
|---|---|
| `15min` | **3 sur 13** — `retrait`, `mobile to mobile` émission et réception |
| `heure` | **1 sur 5** — `Virement émis vers un confrère` |
| `jour` | **17 sur 22** — les défaites y sont réelles, mais voir §f |


### Maille `15min` — 13 produits

| produit | MAE opt. | baseline à battre | MAE barre | gain / barre | écart / ± | concluant | MAE persist. | gain / persist. | MAE MM4s | gain / MM4s | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mobile to mobile emission | 6.373 | lissage_exponentiel | 7.023 | 0.093 | 1.41 | 1 | 7.396 | 0.138 | 10.103 | 0.369 | gagne |
| mobile to mobile réception | 6.372 | lissage_exponentiel | 7.023 | 0.093 | 1.42 | 1 | 7.395 | 0.138 | 10.103 | 0.369 | gagne |
| versement propre | 6.023 | persistance | 6.665 | 0.096 | 0.15 | 0 | 6.665 | 0.096 | 12.173 | 0.505 | gagne |
| retrait | 5.728 | persistance | 7.017 | 0.184 | 1.85 | 1 | 7.017 | 0.184 | 39.225 | 0.854 | gagne |
| Paiment facture | 1.607 | lissage_exponentiel | 1.731 | 0.072 | 0.36 | 0 | 2.039 | 0.212 | 1.820 | 0.117 | gagne |
| payement binga | 1.588 | lissage_exponentiel | 1.720 | 0.077 | 0.29 | 0 | 1.965 | 0.192 | 1.860 | 0.146 | gagne |
| versement tiers | 1.490 | persistance | 1.403 | -0.061 | 0.06 | 0 | 1.403 | -0.061 | 2.684 | 0.445 | perd |
| mobile to mobile Réception Confrère | 1.182 | lissage_exponentiel | 1.263 | 0.065 | 0.23 | 0 | 1.429 | 0.173 | 1.438 | 0.178 | gagne |
| mobile to mobile emission Confrère | 1.025 | lissage_exponentiel | 1.064 | 0.036 | 0.17 | 0 | 1.198 | 0.144 | 1.303 | 0.213 | gagne |
| CMI TO WALLET | 0.991 | lissage_exponentiel | 1.051 | 0.056 | 0.34 | 0 | 1.244 | 0.203 | 1.185 | 0.163 | gagne |
| emission cash express | 0.487 | zero | 0.487 | -0.001 | 0.00 | 0 | 0.567 | 0.141 | 0.522 | 0.067 | égalise |
| Micro Paiement - Paiement commerçant Réception | 0.106 | lissage_exponentiel | 0.104 | -0.015 | 0.01 | 0 | 0.119 | 0.111 | 0.184 | 0.426 | égalise |
| Micro Paiement - Paiement commerçant Emission | 0.106 | lissage_exponentiel | 0.104 | -0.015 | 0.01 | 0 | 0.119 | 0.111 | 0.184 | 0.426 | égalise |


### Maille `heure` — 5 produits

| produit | MAE opt. | baseline à battre | MAE barre | gain / barre | écart / ± | concluant | MAE persist. | gain / persist. | MAE MM4s | gain / MM4s | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Virement émis vers un confrère | 0.808 | moyenne_mobile_4s | 0.913 | 0.115 | 2.10 | 1 | 0.994 | 0.188 | 0.913 | 0.115 | gagne |
| Virement émis vers AWB | 0.756 | zero | 0.807 | 0.063 | 0.25 | 0 | 0.936 | 0.192 | 0.808 | 0.065 | gagne |
| Alimentation carte Floussy Propre | 0.667 | moyenne_mobile_4s | 0.718 | 0.070 | 0.12 | 0 | 0.813 | 0.179 | 0.718 | 0.070 | gagne |
| resiliation | 0.560 | moyenne_mobile_4s | 0.630 | 0.110 | 0.85 | 0 | 0.708 | 0.209 | 0.630 | 0.110 | gagne |
| distribution cash express | 0.468 | zero | 0.474 | 0.013 | 0.04 | 0 | 0.564 | 0.171 | 0.499 | 0.063 | égalise |


### Maille `jour` — 24 produits

| produit | MAE opt. | baseline à battre | MAE barre | gain / barre | écart / ± | concluant | MAE persist. | gain / persist. | MAE MM4s | gain / MM4s | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Virement reçu | 3 911.559 | zero | 3 931.679 | 0.005 | 0.03 | 0 | 7 208.089 | 0.457 | 6 563.807 | 0.404 | égalise |
| Prélèvement CNSS | 11.225 | zero | 6.295 | -0.783 | 3.21 | 1 | 12.589 | 0.108 | 12.080 | 0.071 | perd |
| Extourne | 8.933 | zero | 7.036 | -0.270 | 0.34 | 0 | 10.076 | 0.113 | 10.135 | 0.119 | perd |
| Annulation cash express | 3.341 | lissage_exponentiel | 2.528 | -0.322 | 0.67 | 0 | 3.290 | -0.015 | 2.709 | -0.233 | perd |
| Paiement Commerçant emission | 2.698 | persistance | 0.647 | -3.168 | 0.89 | 0 | 0.647 | -3.168 | 1.641 | -0.645 | perd |
| Paiement commerçant réception | 2.681 | persistance | 0.647 | -3.141 | 0.89 | 0 | 0.647 | -3.141 | 1.641 | -0.634 | perd |
| Paiement Vignette | 2.046 | persistance | 0.888 | -1.303 | 1.44 | 1 | 0.888 | -1.303 | 1.633 | -0.253 | perd |
| Alimentation Détaillant réception | 1.875 | zero | 0.746 | -1.515 | 1.22 | 1 | 0.884 | -1.121 | 0.836 | -1.243 | perd |
| Alimentation Détaillant émission | 1.874 | zero | 0.746 | -1.514 | 1.22 | 1 | 0.884 | -1.121 | 0.836 | -1.242 | perd |
| Retour Cash Express | 1.830 | lissage_exponentiel | 0.846 | -1.162 | 1.07 | 1 | 1.085 | -0.687 | 0.931 | -0.966 | perd |
| Paiement Commerçant emission Confrère | 1.810 | zero | 0.491 | -2.685 | 2.01 | 1 | 0.804 | -1.252 | 0.692 | -1.615 | perd |
| Réception de Regul | 1.760 | zero | 0.043 | -39.485 | 1.67 | 1 | 0.065 | -25.990 | 0.054 | -31.388 | perd |
| CTM | 1.734 | persistance | 0.000 | — | — | — | 0.000 | — | — | — | égalise |
| Paiement Télecom | 1.690 | zero | 0.058 | -28.121 | 1.60 | 1 | 0.098 | -16.208 | 0.100 | -15.825 | perd |
| Alimentation carte Floussy Tier | 1.618 | zero | 0.411 | -2.940 | 1.67 | 1 | 0.643 | -1.518 | 0.497 | -2.259 | perd |
| Retrait Détaillant émission | 1.604 | zero | 0.473 | -2.390 | 1.39 | 1 | 0.732 | -1.191 | 0.614 | -1.614 | perd |
| Retrait Détaillant réception | 1.603 | zero | 0.473 | -2.387 | 1.39 | 1 | 0.732 | -1.189 | 0.614 | -1.611 | perd |
| Transfert Wafacash | 1.392 | zero | 0.009 | -154.955 | 1.43 | 1 | 0.018 | -76.977 | 0.027 | -50.985 | perd |
| Commerçant to commerçant emission | 1.390 | zero | 0.009 | -154.629 | 1.45 | 1 | 0.018 | -76.815 | 0.018 | -76.815 | perd |
| Commerçant to commerçant réception | 1.390 | zero | 0.009 | -154.629 | 1.45 | 1 | 0.018 | -76.815 | 0.018 | -76.815 | perd |
| Paiement commerçant réception Confrère | 1.380 | zero | 0.067 | -19.608 | 1.49 | 1 | 0.125 | -10.040 | 0.113 | -11.243 | perd |
| Alimentation Détaillant réception Tiers | 1.298 | zero | 0.052 | -23.916 | 1.34 | 1 | 0.094 | -12.842 | 0.062 | -19.888 | perd |
| Alimentation Détaillant émission Tiers | 1.294 | zero | 0.062 | -19.709 | 1.32 | 1 | 0.115 | -10.296 | 0.070 | -17.506 | perd |
| MINTROUTE | 1.100 | zero | 0.600 | -0.833 | — | — | 0.750 | -0.466 | — | — | perd |


**Bilan des verdicts** :

| maille | gagne | perd | égalise | — | — |
|---|---|---|---|---|---|
| 15min | 9 | 1 | 3 | — | — |
| heure | 4 | 0 | 1 | — | — |
| jour | 0 | 22 | 2 | — | — |


---
## c) Point de contrôle — les 13 produits denses à 15 minutes

Le modèle devrait au minimum égaler la meilleure baseline sur les produits
denses. Le ratio « produits battant ou égalant leur barre » est le critère de
progression par rapport à 6b — le voici enfin chiffré, à critère constant :

| étape | configuration | MAE non pondéré | produits au niveau de leur barre |
|---|---|---:|---:|
| 6b | `tous_sauf_batch`, arrêt anticipé non filtré | 3,444 | **2 / 13** |
| 6c | périmètre `produits_servis` | 2,988 | **5 / 13** |
| 6c | + `filtrer_validation` (D-058), hyperparamètres figés | **2,546** | non publié |
| **7** | + hyperparamètres Optuna | **2,5444** | **12 / 13** |

**Le saut se produit avant l'étape 7.** Il vient du correctif d'arrêt anticipé et
du resserrement de périmètre. Le comptage n'a pas été publié pour la troisième
ligne, mais son MAE est à 0,06 % de celui de l'étape 7 : il y serait, selon toute
vraisemblance, identique. Attribuer ce gain à l'optimisation serait une erreur de
lecture.

Attention à la lecture du tableau ci-dessous : il mesure contre la **persistance**
seule. Sur plusieurs produits la barre réelle est le lissage exponentiel ou le
prédicteur zéro, et le gain y est environ deux fois plus faible — voir la colonne
`gain / barre` de la section b.


**12 produits sur 13** battent ou égalent la persistance (seuil -2 %).

| produit | MAE opt. | MAE persist. | gain / persist. | verdict | bat ou égalise |
|---|---|---|---|---|---|
| versement tiers | 1.490 | 1.403 | -0.061 | perd | 0 |
| versement propre | 6.023 | 6.665 | 0.096 | gagne | 1 |
| Micro Paiement - Paiement commerçant Réception | 0.106 | 0.119 | 0.111 | égalise | 1 |
| Micro Paiement - Paiement commerçant Emission | 0.106 | 0.119 | 0.111 | égalise | 1 |
| mobile to mobile emission | 6.373 | 7.396 | 0.138 | gagne | 1 |
| mobile to mobile réception | 6.372 | 7.395 | 0.138 | gagne | 1 |
| emission cash express | 0.487 | 0.567 | 0.141 | égalise | 1 |
| mobile to mobile emission Confrère | 1.025 | 1.198 | 0.144 | gagne | 1 |
| mobile to mobile Réception Confrère | 1.182 | 1.429 | 0.173 | gagne | 1 |
| retrait | 5.728 | 7.017 | 0.184 | gagne | 1 |
| payement binga | 1.588 | 1.965 | 0.192 | gagne | 1 |
| CMI TO WALLET | 0.991 | 1.244 | 0.203 | gagne | 1 |
| Paiment facture | 1.607 | 2.039 | 0.212 | gagne | 1 |


---

## d) Stabilité inter-plis

Un modèle plus instable que sa baseline est un signal d'alerte.

> **Attention à l'inférence.** Comparer l'instabilité du modèle à celle de sa
> baseline ne dit **rien** sur un éventuel surapprentissage causé par
> l'optimisation : il faudrait pour cela comparer l'instabilité avant et après
> optimisation, donc confronter le modèle au témoin de la section a bis, et non
> aux baselines.
>
> À la maille `jour`, cette section mesure surtout l'**intermittence des
> séries** : un produit actif un pli sur quatre présente un écart-type inter-plis
> élevé quel que soit le prédicteur. Les « 18 sur 24 » ne se lisent pas comme un
> diagnostic de surapprentissage.


### Maille `15min`

Produits plus instables que la baseline : **4 sur 13**.

| produit | MAE opt. | ± modèle | MAE barre | ± barre | plus instable |
|---|---|---|---|---|---|
| versement propre | 6.023 | 4.183 | 6.665 | 3.973 | 1 |
| versement tiers | 1.490 | 1.354 | 1.403 | 1.086 | 1 |
| retrait | 5.728 | 0.590 | 7.017 | 0.697 | 0 |
| mobile to mobile réception | 6.372 | 0.460 | 7.023 | 0.414 | 1 |
| mobile to mobile emission | 6.373 | 0.460 | 7.023 | 0.414 | 1 |
| payement binga | 1.588 | 0.417 | 1.720 | 0.449 | 0 |
| Paiment facture | 1.607 | 0.313 | 1.731 | 0.346 | 0 |
| mobile to mobile Réception Confrère | 1.182 | 0.298 | 1.263 | 0.350 | 0 |
| mobile to mobile emission Confrère | 1.025 | 0.210 | 1.064 | 0.224 | 0 |
| Micro Paiement - Paiement commerçant Réception | 0.106 | 0.202 | 0.104 | 0.204 | 0 |
| Micro Paiement - Paiement commerçant Emission | 0.106 | 0.202 | 0.104 | 0.204 | 0 |
| CMI TO WALLET | 0.991 | 0.168 | 1.051 | 0.177 | 0 |
| emission cash express | 0.487 | 0.025 | 0.487 | 0.052 | 0 |

### Maille `heure`

Produits plus instables que la baseline : **1 sur 5**.

| produit | MAE opt. | ± modèle | MAE barre | ± barre | plus instable |
|---|---|---|---|---|---|
| Alimentation carte Floussy Propre | 0.667 | 0.376 | 0.718 | 0.442 | 0 |
| Virement émis vers AWB | 0.756 | 0.192 | 0.807 | 0.206 | 0 |
| distribution cash express | 0.468 | 0.094 | 0.474 | 0.149 | 0 |
| Virement émis vers un confrère | 0.808 | 0.050 | 0.913 | 0.038 | 1 |
| resiliation | 0.560 | 0.038 | 0.630 | 0.082 | 0 |

### Maille `jour`

Produits plus instables que la baseline : **18 sur 24**.

| produit | MAE opt. | ± modèle | MAE barre | ± barre | plus instable |
|---|---|---|---|---|---|
| Virement reçu | 3 911.559 | 456.275 | 3 931.679 | 620.417 | 0 |
| Extourne | 8.933 | 5.020 | 7.036 | 5.632 | 0 |
| Paiement Commerçant emission | 2.698 | 2.317 | 0.647 | 1.066 | 1 |
| Paiement commerçant réception | 2.681 | 2.273 | 0.647 | 1.066 | 1 |
| Annulation cash express | 3.341 | 1.222 | 2.528 | 0.748 | 1 |
| Réception de Regul | 1.760 | 1.027 | 0.043 | 0.061 | 1 |
| Paiement Télecom | 1.690 | 1.022 | 0.058 | 0.116 | 1 |
| Transfert Wafacash | 1.392 | 0.965 | 0.009 | 0.018 | 1 |
| Commerçant to commerçant réception | 1.390 | 0.954 | 0.009 | 0.018 | 1 |
| Commerçant to commerçant emission | 1.390 | 0.954 | 0.009 | 0.018 | 1 |
| Alimentation Détaillant réception Tiers | 1.298 | 0.933 | 0.052 | 0.104 | 1 |
| Alimentation Détaillant émission Tiers | 1.294 | 0.933 | 0.062 | 0.125 | 1 |
| Alimentation Détaillant réception | 1.875 | 0.926 | 0.746 | 0.097 | 1 |
| Alimentation Détaillant émission | 1.874 | 0.925 | 0.746 | 0.097 | 1 |
| Retour Cash Express | 1.830 | 0.923 | 0.846 | 0.068 | 1 |
| Paiement commerçant réception Confrère | 1.380 | 0.879 | 0.067 | 0.047 | 1 |
| Retrait Détaillant réception | 1.603 | 0.815 | 0.473 | 0.112 | 1 |
| Retrait Détaillant émission | 1.604 | 0.815 | 0.473 | 0.112 | 1 |
| Alimentation carte Floussy Tier | 1.618 | 0.722 | 0.411 | 0.297 | 1 |
| Paiement Commerçant emission Confrère | 1.810 | 0.656 | 0.491 | 0.303 | 1 |
| Paiement Vignette | 2.046 | 0.325 | 0.888 | 0.806 | 0 |
| Prélèvement CNSS | 11.225 | 0.219 | 6.295 | 1.536 | 0 |
| CTM | 1.734 | — | 0.000 | — | 0 |
| MINTROUTE | 1.100 | — | 0.600 | — | 0 |


---

## e) Itérations retenues par pli (modèle optimisé)


### Maille `15min`

| pli | lignes_entrainement | produits_entrainement | n_variables | iterations_retenues | arret_anticipe |
|---|---|---|---|---|---|
| 1 | 324 438 | 13 | 47 | 323 | 1 |
| 2 | 393 936 | 13 | 47 | 271 | 1 |
| 3 | 463 385 | 13 | 47 | 1 064 | 1 |
| 4 | 532 674 | 13 | 47 | 782 | 1 |

### Maille `heure`

| pli | lignes_entrainement | produits_entrainement | n_variables | iterations_retenues | arret_anticipe |
|---|---|---|---|---|---|
| 1 | 32 520 | 5 | 43 | 237 | 1 |
| 2 | 39 240 | 5 | 43 | 303 | 1 |
| 3 | 45 960 | 5 | 43 | 297 | 1 |
| 4 | 52 680 | 5 | 43 | 267 | 1 |

### Maille `jour`

| pli | lignes_entrainement | produits_entrainement | n_variables | iterations_retenues | arret_anticipe |
|---|---|---|---|---|---|
| 1 | 9 717 | 40 | 34 | 161 | 1 |
| 2 | 11 957 | 40 | 34 | 188 | 1 |
| 3 | 14 164 | 40 | 34 | 261 | 1 |
| 4 | 16 348 | 40 | 34 | 165 | 1 |

---

## f) Agrégations et biais

D-026 interdit de publier un chiffre unique, mais **impose de publier les deux
agrégations** : non pondérée, où chaque produit compte pour un — c'est la
performance méthodologique —, et pondérée par le volume, qui dit ce que
l'entreprise encaisse réellement. Le biais signé figure ici parce qu'un modèle
qui sous-estime systématiquement est inutilisable pour du dimensionnement, quel
que soit son MAE.

Périmètre : produits à leur maille d'affectation **et** actifs en validation.
Source : les trois runs MLflow `etape=7`.

### Maille `15min` — 13 produits actifs

| agrégation | MAE | RMSE | biais | MASE | déviance Poisson |
|---|---:|---:|---:|---:|---:|
| non pondérée | 2,5444 | 6,1509 | −0,1759 | 0,8631 | 2,1151 |
| pondérée volume | 5,7371 | 14,9631 | −0,5519 | 0,6966 | 3,9483 |

### Maille `heure` — 5 produits actifs

| agrégation | MAE | RMSE | biais | MASE | déviance Poisson |
|---|---:|---:|---:|---:|---:|
| non pondérée | 0,6519 | 1,0549 | −0,0328 | 1,3021 | 1,0493 |
| pondérée volume | 0,7352 | 1,1713 | −0,0456 | 1,5282 | 1,1320 |

### Maille `jour` — 23 produits actifs

| agrégation | MAE | RMSE | biais | MASE | déviance Poisson |
|---|---:|---:|---:|---:|---:|
| non pondérée | 247,35 | 938,72 | **−118,65** | 3,6257 | 522,20 |
| pondérée volume | **3 900,97** | 14 988,31 | **−2 007,32** | 0,5575 | 8 174,03 |

> ### Lecture de la maille `jour` : l'agrégat ne mesure qu'un produit
>
> Le MAE pondéré volume vaut **3 900,97**, quand `Virement reçu` seul fait
> **3 911,56** : l'écart est de 0,3 %. Le biais pondéré, **−2 007**, reproduit le
> profil que 6c avait décomposé. **L'agrégat pondéré de cette maille ne mesure
> pas le modèle : il mesure le produit qui porte 24,4 % du volume total et que le
> modèle ne prédit pas.**
>
> La session 6c l'avait établi et en avait tiré son remède n°1 — un traitement
> dédié au batch. Il n'est pas appliqué ici.

### Un décompte à corriger

MLflow enregistre **23 produits actifs** à la maille `jour` ; le tableau de la
section b) en affiche **24**. Le produit surnuméraire est `CTM`, actif sur aucun
des quatre plis, confronté à une barre de MAE 0,000 et crédité d'un verdict
« égalise ». Le critère `historique_suffisant` établi en 6c — un cycle
hebdomadaire complet dans au moins un pli — n'est appliqué nulle part hors de
`run_ablation.py`. `CTM` et `MINTROUTE` devraient en être écartés.

---

## Conclusion

**1. Les hyperparamètres ne sont pas le levier de ce problème.** Mesuré contre le
témoin, à dispositif rigoureusement égal, leur apport vaut +0,06 % à 15 minutes
et +0,49 % à l'heure — très en deçà de la dispersion inter-plis, et sans commune
mesure avec les 26 % qu'avait rapportés le seul correctif d'arrêt anticipé de 6c.
C'est un résultat négatif, et il est utile : il dit où ne plus chercher, et il
épargne les heures de calcul d'une nouvelle étude.

**2. Le gain réel sur les baselines, à 15 minutes et à l'heure, est acquis — mais
il vient de 6c.** Le passage de 2 produits sur 13 au niveau de leur barre (6b) à
12 sur 13 se produit **avant** cette étape, par le correctif `filtrer_validation`
(D-058) et le resserrement du périmètre (D-059).

**3. Ce gain est directionnellement solide, mais peu de verdicts individuels sont
démontrés.** Rapportés à l'écart-type inter-plis, 3 produits sur 13 à 15 minutes
et 1 sur 5 à l'heure présentent un écart concluant. Les autres verdicts ne sont
pas faux : ils ne sont pas établis sur quatre plis. Le cas le plus net est
`versement propre`, dont le gain publié de 9,6 % coexiste avec un écart-type
inter-plis valant 69 % de son MAE.

**4. La maille `jour` ne mesure pas ce qu'elle paraît mesurer.** Ses défaites ne
s'expliquent pas par une activité « trop lisse » que les méthodes naïves
captureraient mieux, mais par trois situations distinctes que D-026 impose de
séparer :

| situation | exemple | MAE de la baseline | volume réel sur 4 plis |
|---|---|---:|---:|
| série quasi vide, le zéro gagne par construction | `Transfert Wafacash` | 0,009 | 2 |
| produit éteint (D-030) | `Paiement Télecom` | 0,058 | 13, puis 0 |
| batch non traité | `Virement reçu` | 3 931,7 | 880 696 |

Aucune n'est un verdict de modélisation, et aucune ne justifie de conclure que
l'apprentissage automatique serait sans objet à cette maille : 6c a montré qu'en
retirant `Virement reçu`, le modèle journalier est **essentiellement non biaisé**.

**Ce que cela commande pour la suite** : traiter le batch, séparer les blocs de
restitution au jour, puis mesurer l'apport des familles de variables. Pas
relancer une étude d'hyperparamètres.

---

## Réserves de méthode

Trois limites, à connaître avant de citer ces chiffres :

1. **Les hyperparamètres sont sélectionnés et évalués sur les mêmes quatre
   plis**, et l'arrêt anticipé les consomme une troisième fois. Les chiffres en
   ressortent optimistes. L'ampleur de ce biais est empiriquement bornée par la
   section a bis : l'optimisation n'ayant rien apporté, elle n'a pas pu apporter
   beaucoup d'optimisme non plus. Les chiffres publiés viendront du backtesting
   de l'étape 10 (D-029).
2. **Aucun artefact structuré n'a été persisté** à cette exécution — ni
   `resultats_modele_7.parquet`, ni les 150 essais Optuna (l'étude n'avait pas de
   `storage=`). Le test de significativité apparié, plus puissant que celui
   employé ici, reste donc hors d'atteinte sans réexécution.
3. **La métrique optimisée n'est pas celle du verdict** : Optuna minimise le MASE
   à 15 minutes et à l'heure, la déviance de Poisson au jour, alors que les
   verdicts portent sur le MAE. D-046 a déjà montré que MAE et RMSE ne couronnent
   pas la même baseline sur 18 produits ; le même risque de désaccord existe ici
   et n'est pas mesuré.
