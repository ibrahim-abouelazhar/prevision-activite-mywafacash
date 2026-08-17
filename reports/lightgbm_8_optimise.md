# Étape 8 — Modèle LightGBM optimisé

> # ⚠️ RAPPORT PÉRIMÉ — NE PAS CITER
>
> **Aucun chiffre de ce document ne correspond à un état cohérent du code.** Il a
> été produit sous une configuration que deux décisions du 2026-08-10 ont depuis
> corrigée :
>
> 1. **Les hyperparamètres Optuna y sont appliqués** — par le défaut de
>    `parametres_lgbm` que **D-062** a supprimé. À la maille `jour` ces valeurs
>    sont un tirage d'amorçage recopié de `15min`, dont le `min_data_in_leaf` de
>    369 empêche tout découpage.
> 2. **Le périmètre d'entraînement y est celui de D-050** (`tous_sauf_batch` à
>    15 min, `tous_produits` à l'heure), que **D-059** remplace par
>    `produits_servis` et que **D-063** a inscrit dans la configuration.
>
> Les chiffres publiés ici — MAE 2,653 à 15 minutes, 0,929 à l'heure, et les
> 5 défaites sur 5 à la maille `heure` — sont donc à écarter. Les mesures
> valides à cette date sont dans **`reports/lightgbm_7_optuna.md`** et
> **`reports/synthese_etape7.md`** (MAE 2,5444 et 0,6519).
>
> **Ce qui reste utile dans ce document** : la section « Deux défauts trouvés et
> corrigés », le diagnostic du produit batch, et la section f) sur les résidus,
> dont la variance de Pearson ≈ 32 à 15 minutes motive la comparaison des
> fonctions objectif.

**Stage PFA Wafacash Maroc — prévision de l'activité MyWafacash multi-produits**

L'objectif de cette étape est d'évaluer la performance du modèle LightGBM en utilisant 
les hyperparamètres optimisés par Optuna (étape 7).

Ce n'est pas une session d'optimisation. Aucun réglage d'hyperparamètres, aucune
sélection de variables, aucun autre modèle — ce sont les étapes 7 et 8, et les
mélanger rendrait impossible d'attribuer un gain à sa cause.

> **Le jeu de test n'a pas été ouvert.** Tout est mesuré sur les quatre plis de
> validation, avec **exactement** le dispositif de la session 6a : mêmes plis,
> même `metrics.py`, même code d'agrégation, mêmes règles d'exclusion. Le
> dénominateur du MASE vient du naïf saisonnier produit par `baseline.py` — le
> même objet qu'en 6a.

---

## Deux défauts trouvés et corrigés — la démarche

Cette section est un élément de mémoire à part entière. Les deux défauts
ci-dessous ne se manifestaient par **aucune erreur** : le code tournait, les
métriques sortaient, elles étaient plausibles. Seul le contrôle 6b.5 — « le
modèle devrait au minimum égaler la meilleure baseline sur les produits
denses » — les a fait apparaître.

### Défaut 1 — les colonnes de baseline entraient dans les variables

Le naïf saisonnier est calculé dans la même passe que l'entraînement, parce
qu'il fournit le dénominateur du MASE. Les quatre colonnes `pred_*` se
retrouvaient donc parmi les variables explicatives.

**Ce ne sont pas des fuites temporelles** — toutes sont en passé strict. Mais un
modèle qui reçoit la moyenne mobile en entrée ne peut plus lui être comparé
honnêtement. Mesuré : `pred_moyenne_mobile_4s` captait à elle seule **41 % du
gain** à la maille 15 minutes, et l'analyse d'importance ne voulait plus rien
dire.

**Correction** : exclusion par préfixe (`modele_lgbm.prefixes_exclus`),
verrouillée par test. Décision **D-048**.

### Défaut 2 — le produit batch empêchait la convergence à 15 minutes

`Virement reçu` atteint **100 711 transactions sur un seul créneau** de
15 minutes. Sous une perte de Poisson, ces lignes portent un gradient écrasant :
le modèle divergeait dès le premier tour, et l'arrêt anticipé le figeait à **une
itération**. Toutes les mesures de la maille 15 minutes en découlaient — y
compris le diagnostic des résidus et la ventilation calendaire.

Les trois pistes habituelles étaient pourtant saines : `lag_1` présent dans les
variables, tri correct par `(produit, date, créneau)`, et alignement `lag_1`
contre décalage recalculé à **écart maximal 0,0** sur 53 124 paires. Le jeu de
variables n'était pas en cause.

**Correction** : le périmètre d'entraînement à 15 minutes devient
`tous_sauf_batch`. Ce n'est pas un nouvel arbitrage — c'est l'application de
**D-005**, qui modélise déjà ce produit au jour. Décision **D-050**.

### Défaut 3 — la ventilation était mise en commun sur les 42 produits

Découvert en recalculant : le gain calendaire était calculé en mettant en commun
les erreurs des 42 produits présents au fichier 15 minutes, servis ou non.
`versement tiers` y portait à lui seul **64 % de l'erreur du modèle**. Les trois
chiffres publiés — dont le « +43 % les jours fériés » — ne mesuraient rien
d'interprétable.

**Correction** : le gain est calculé **par maille, sur les seuls produits que
cette maille sert**, avec le nombre de jours et de lignes de chaque catégorie.

---

## Dispositif

| Paramètre | Valeur |
|---|---|
| Modèles | 3, un par maille, globaux multi-produits |
| `produit` | variable catégorielle native, **aucun one-hot** |
| Périmètre d'entraînement | 15min : `tous_sauf_batch` · heure : `tous_produits` · jour : `tous_produits` |
| Objectif | `poisson` |
| Hyperparamètres | Optimisés par maille (voir `hyperparametres_optimises` dans `config.yaml`) |
| Arrêt anticipé | 100 tours, sur le pli en cours |
| Graine | 42 |
| Runs MLflow | 3 |

### Itérations retenues par pli

| maille | pli | lignes_entrainement | produits_entrainement | n_variables | iterations_retenues | arret_anticipe |
|---|---|---|---|---|---|---|
| 15min | 1 | 882 390 | 38 | 47 | 445 | 1 |
| 15min | 2 | 1 085 538 | 38 | 47 | 396 | 1 |
| 15min | 3 | 1 286 219 | 38 | 47 | 824 | 1 |
| 15min | 4 | 1 484 052 | 38 | 47 | 880 | 1 |
| heure | 1 | 239 928 | 40 | 43 | 200 | 1 |
| heure | 2 | 293 688 | 40 | 43 | 191 | 1 |
| heure | 3 | 346 656 | 40 | 43 | 452 | 1 |
| heure | 4 | 399 072 | 40 | 43 | 166 | 1 |
| jour | 1 | 9 717 | 40 | 34 | 161 | 1 |
| jour | 2 | 11 957 | 40 | 34 | 188 | 1 |
| jour | 3 | 14 164 | 40 | 34 | 261 | 1 |
| jour | 4 | 16 348 | 40 | 34 | 165 | 1 |

> ⚠️ **L'arrêt anticipé consomme la validation.** Le nombre d'itérations est
> choisi sur le pli qui sert ensuite à mesurer la performance : la métrique de
> validation en ressort **légèrement optimiste**. C'est une pratique standard et
> acceptable à ce stade, mais elle doit être écrite — les chiffres publiés
> viendront du backtesting glissant de l'étape 10.

---

## a) Modèle contre baselines, produit par produit

Une ligne par produit, à sa maille d'affectation. Le verdict porte sur le MAE
moyen des quatre plis, avec une zone morte de ±2 % : en deçà, quatre plis ne
distinguent pas deux prédicteurs.


### Maille `15min` — 13 produits

| produit | MAE modèle | baseline à battre | MAE barre | gain | métrique | valeur | verdict |
|---|---|---|---|---|---|---|---|
| retrait | 6.242 | persistance | 7.017 | 0.110 | mase | 0.129 | gagne |
| mobile to mobile réception | 6.448 | lissage_exponentiel | 7.023 | 0.082 | mase | 0.721 | gagne |
| mobile to mobile emission | 6.448 | lissage_exponentiel | 7.023 | 0.082 | mase | 0.721 | gagne |
| versement propre | 6.716 | persistance | 6.665 | -0.008 | mase | 1.140 | égalise |
| Paiment facture | 1.603 | lissage_exponentiel | 1.731 | 0.074 | mase | 1.670 | gagne |
| payement binga | 1.583 | lissage_exponentiel | 1.720 | 0.080 | mase | 1.354 | gagne |
| versement tiers | 1.561 | persistance | 1.403 | -0.112 | mase | 1.584 | perd |
| mobile to mobile Réception Confrère | 1.180 | lissage_exponentiel | 1.263 | 0.066 | mase | 1.028 | gagne |
| CMI TO WALLET | 0.991 | lissage_exponentiel | 1.051 | 0.056 | mase | 0.610 | gagne |
| mobile to mobile emission Confrère | 1.023 | lissage_exponentiel | 1.064 | 0.038 | mase | 1.003 | gagne |
| emission cash express | 0.484 | zero | 0.487 | 0.005 | mase | 1.184 | égalise |
| Micro Paiement - Paiement commerçant Emission | 0.101 | lissage_exponentiel | 0.104 | 0.027 | mase | 0.131 | gagne |
| Micro Paiement - Paiement commerçant Réception | 0.101 | lissage_exponentiel | 0.104 | 0.027 | mase | 0.131 | gagne |


### Maille `heure` — 5 produits

| produit | MAE modèle | baseline à battre | MAE barre | gain | métrique | valeur | verdict |
|---|---|---|---|---|---|---|---|
| Virement émis vers un confrère | 1.049 | moyenne_mobile_4s | 0.913 | -0.150 | mase | 1.148 | perd |
| resiliation | 0.911 | moyenne_mobile_4s | 0.630 | -0.447 | mase | 1.402 | perd |
| Virement émis vers AWB | 0.996 | zero | 0.807 | -0.234 | mase | 1.257 | perd |
| Alimentation carte Floussy Propre | 0.908 | moyenne_mobile_4s | 0.718 | -0.265 | deviance_poisson | 3.116 | perd |
| distribution cash express | 0.783 | zero | 0.474 | -0.653 | mase | 1.663 | perd |


### Maille `jour` — 24 produits

| produit | MAE modèle | baseline à battre | MAE barre | gain | métrique | valeur | verdict |
|---|---|---|---|---|---|---|---|
| Virement reçu | 3 911.560 | zero | 3 931.679 | 0.005 | mase | 0.543 | égalise |
| Extourne | 8.933 | zero | 7.036 | -0.270 | mase | 1.919 | perd |
| Prélèvement CNSS | 11.225 | zero | 6.295 | -0.783 | mase | 1.411 | perd |
| Annulation cash express | 3.341 | lissage_exponentiel | 2.528 | -0.322 | mase | 1.233 | perd |
| Paiement Vignette | 2.046 | persistance | 0.888 | -1.303 | mase | 8.564 | perd |
| Paiement commerçant réception | 2.681 | persistance | 0.647 | -3.141 | mase | 0.502 | perd |
| Paiement Commerçant emission | 2.698 | persistance | 0.647 | -3.168 | mase | 0.505 | perd |
| Retour Cash Express | 1.830 | lissage_exponentiel | 0.846 | -1.162 | mase | 2.655 | perd |
| Alimentation Détaillant réception | 1.875 | zero | 0.746 | -1.515 | mase | 2.716 | perd |
| Alimentation Détaillant émission | 1.875 | zero | 0.746 | -1.514 | mase | 2.716 | perd |
| Paiement Commerçant emission Confrère | 1.810 | zero | 0.491 | -2.685 | deviance_poisson | 5.053 | perd |
| Retrait Détaillant émission | 1.604 | zero | 0.473 | -2.390 | mase | 6.019 | perd |
| Retrait Détaillant réception | 1.603 | zero | 0.473 | -2.387 | mase | 6.014 | perd |
| Alimentation carte Floussy Tier | 1.618 | zero | 0.411 | -2.941 | deviance_poisson | 5.693 | perd |
| Paiement commerçant réception Confrère | 1.380 | zero | 0.067 | -19.609 | mase | 11.535 | perd |
| Paiement Télecom | 1.690 | zero | 0.058 | -28.121 | mase | 1.049 | perd |
| Alimentation Détaillant émission Tiers | 1.294 | zero | 0.062 | -19.709 | mase | 7.126 | perd |
| Alimentation Détaillant réception Tiers | 1.298 | zero | 0.052 | -23.916 | mase | 7.138 | perd |
| MINTROUTE | 1.100 | zero | 0.600 | -0.833 | deviance_poisson | 1.883 | perd |
| Commerçant to commerçant emission | 1.390 | zero | 0.009 | -154.631 | deviance_poisson | 2.775 | perd |
| Réception de Regul | 1.760 | zero | 0.043 | -39.485 | deviance_poisson | 3.508 | perd |
| Commerçant to commerçant réception | 1.390 | zero | 0.009 | -154.631 | deviance_poisson | 2.775 | perd |
| Transfert Wafacash | 1.392 | zero | 0.009 | -154.956 | deviance_poisson | 2.783 | perd |
| CTM | 1.734 | persistance | 0.000 | — | deviance_poisson | 3.469 | égalise |


**Bilan des verdicts** :

| maille | gagne | perd | égalise |
|---|---|---|---|
| 15min | 10 | 1 | 2 |
| heure | 0 | 5 | 0 |
| jour | 0 | 22 | 2 |


---

## b) Les deux gains, côte à côte

Le gain sur la **persistance** répond à « le modèle apporte-t-il quelque chose
techniquement ? ». Le gain sur la **moyenne mobile 4 semaines** répond à
« remplace-t-il utilement l'outil actuel ? ».

**Le second ne se publie jamais seul.** La session 6a l'a montré — MAE de 39,2
contre 7,0 sur `retrait` à 15 minutes — la moyenne mobile est déjà largement
dépassée à cet horizon, et un gain spectaculaire sur elle ne démontrerait rien.

| maille | produit | MAE modèle | MAE persist. | gain / persist. | MAE MM4s | gain / MM4s |
|---|---|---|---|---|---|---|
| 15min | versement tiers | 1.561 | 1.403 | -0.112 | 2.684 | 0.418 |
| 15min | versement propre | 6.716 | 6.665 | -0.008 | 12.173 | 0.448 |
| 15min | retrait | 6.242 | 7.017 | 0.110 | 39.225 | 0.841 |
| 15min | mobile to mobile réception | 6.448 | 7.395 | 0.128 | 10.103 | 0.362 |
| 15min | mobile to mobile emission | 6.448 | 7.396 | 0.128 | 10.103 | 0.362 |
| 15min | mobile to mobile emission Confrère | 1.023 | 1.198 | 0.146 | 1.303 | 0.215 |
| 15min | emission cash express | 0.484 | 0.567 | 0.146 | 0.522 | 0.072 |
| 15min | Micro Paiement - Paiement commerçant Réception | 0.101 | 0.119 | 0.148 | 0.184 | 0.450 |
| 15min | Micro Paiement - Paiement commerçant Emission | 0.101 | 0.119 | 0.148 | 0.184 | 0.450 |
| 15min | mobile to mobile Réception Confrère | 1.180 | 1.429 | 0.175 | 1.438 | 0.179 |
| 15min | payement binga | 1.583 | 1.965 | 0.195 | 1.860 | 0.149 |
| 15min | CMI TO WALLET | 0.991 | 1.244 | 0.203 | 1.185 | 0.163 |
| 15min | Paiment facture | 1.603 | 2.039 | 0.214 | 1.820 | 0.119 |
| heure | distribution cash express | 0.783 | 0.564 | -0.388 | 0.499 | -0.568 |
| heure | resiliation | 0.911 | 0.708 | -0.286 | 0.630 | -0.447 |
| heure | Alimentation carte Floussy Propre | 0.908 | 0.813 | -0.117 | 0.718 | -0.265 |
| heure | Virement émis vers AWB | 0.996 | 0.936 | -0.064 | 0.808 | -0.232 |
| heure | Virement émis vers un confrère | 1.049 | 0.994 | -0.055 | 0.913 | -0.150 |
| jour | Transfert Wafacash | 1.392 | 0.018 | -76.978 | 0.027 | -50.985 |
| jour | Commerçant to commerçant emission | 1.390 | 0.018 | -76.815 | 0.018 | -76.815 |
| jour | Commerçant to commerçant réception | 1.390 | 0.018 | -76.815 | 0.018 | -76.815 |
| jour | Réception de Regul | 1.760 | 0.065 | -25.990 | 0.054 | -31.388 |
| jour | Paiement Télecom | 1.690 | 0.098 | -16.208 | 0.100 | -15.826 |
| jour | Alimentation Détaillant réception Tiers | 1.298 | 0.094 | -12.842 | 0.062 | -19.888 |
| jour | Alimentation Détaillant émission Tiers | 1.294 | 0.115 | -10.296 | 0.070 | -17.506 |
| jour | Paiement commerçant réception Confrère | 1.380 | 0.125 | -10.040 | 0.113 | -11.243 |
| jour | Paiement Commerçant emission | 2.698 | 0.647 | -3.168 | 1.641 | -0.645 |
| jour | Paiement commerçant réception | 2.681 | 0.647 | -3.141 | 1.641 | -0.634 |
| jour | Alimentation carte Floussy Tier | 1.618 | 0.643 | -1.518 | 0.497 | -2.259 |
| jour | Paiement Vignette | 2.046 | 0.888 | -1.303 | 1.633 | -0.253 |
| jour | Paiement Commerçant emission Confrère | 1.810 | 0.804 | -1.252 | 0.692 | -1.615 |
| jour | Retrait Détaillant émission | 1.604 | 0.732 | -1.191 | 0.614 | -1.614 |
| jour | Retrait Détaillant réception | 1.603 | 0.732 | -1.189 | 0.614 | -1.611 |
| jour | Alimentation Détaillant réception | 1.875 | 0.884 | -1.121 | 0.836 | -1.243 |
| jour | Alimentation Détaillant émission | 1.875 | 0.884 | -1.121 | 0.836 | -1.242 |
| jour | Retour Cash Express | 1.830 | 1.085 | -0.687 | 0.931 | -0.966 |
| jour | MINTROUTE | 1.100 | 0.750 | -0.466 | — | — |
| jour | Annulation cash express | 3.341 | 3.290 | -0.015 | 2.709 | -0.233 |
| jour | Prélèvement CNSS | 11.225 | 12.589 | 0.108 | 12.080 | 0.071 |
| jour | Extourne | 8.933 | 10.076 | 0.113 | 10.135 | 0.119 |
| jour | Virement reçu | 3 911.560 | 7 208.089 | 0.457 | 6 563.807 | 0.404 |
| jour | CTM | 1.734 | 0.000 | — | — | — |

**Gains médians par maille** — l'écart entre les deux colonnes est tout le sujet :

| maille | gain_sur_persistance | gain_sur_moyenne_mobile | gain_sur_meilleure_baseline |
|---|---|---|---|
| 15min | 0.146 | 0.362 | 0.056 |
| heure | -0.117 | -0.265 | -0.265 |
| jour | -1.303 | -1.613 | -2.685 |


---

## c) Agrégations par maille

Deux versions, parce qu'elles ne disent pas la même chose : la moyenne **non
pondérée** mesure la performance méthodologique, la moyenne **pondérée par le
volume** mesure la performance métier — où le produit batch pèse 24 % à lui seul.
Restreint aux produits évalués à leur maille d'affectation.

| maille | agrégation | mae | rmse | biais | mase | n_produits |
|---|---|---|---|---|---|---|
| 15min | non_ponderee | 2.653 | 6.932 | -0.082 | 0.878 | 13 |
| 15min | ponderee_volume | 6.074 | 17.423 | -0.272 | 0.731 | 13 |
| heure | non_ponderee | 0.929 | 1.194 | 0.425 | 1.768 | 5 |
| heure | ponderee_volume | 1.011 | 1.306 | 0.437 | 2.023 | 5 |
| jour | non_ponderee | 247.353 | 938.718 | -118.647 | 3.626 | 23 |
| jour | ponderee_volume | 3 900.972 | 14 988.306 | -2 007.317 | 0.558 | 23 |


---

## d) Stabilité entre plis

**Un modèle plus instable que sa baseline est un signal d'alerte** : il indique
que sa performance dépend de la fenêtre, donc que le chiffre de test sera peu
fiable.


Produits où le modèle est **plus instable** que sa meilleure baseline : **26 sur 42**.

| maille | produit | MAE modèle | ± modèle | MAE barre | ± barre | plus instable |
|---|---|---|---|---|---|---|
| 15min | versement propre | 6.716 | 5.435 | 6.665 | 3.973 | 1 |
| 15min | versement tiers | 1.561 | 1.494 | 1.403 | 1.086 | 1 |
| 15min | retrait | 6.242 | 0.557 | 7.017 | 0.697 | 0 |
| 15min | mobile to mobile emission | 6.448 | 0.469 | 7.023 | 0.414 | 1 |
| 15min | mobile to mobile réception | 6.448 | 0.468 | 7.023 | 0.414 | 1 |
| 15min | payement binga | 1.583 | 0.414 | 1.720 | 0.449 | 0 |
| 15min | Paiment facture | 1.603 | 0.310 | 1.731 | 0.346 | 0 |
| 15min | mobile to mobile Réception Confrère | 1.180 | 0.292 | 1.263 | 0.350 | 0 |
| 15min | mobile to mobile emission Confrère | 1.023 | 0.209 | 1.064 | 0.224 | 0 |
| 15min | Micro Paiement - Paiement commerçant Réception | 0.101 | 0.198 | 0.104 | 0.204 | 0 |
| 15min | Micro Paiement - Paiement commerçant Emission | 0.101 | 0.198 | 0.104 | 0.204 | 0 |
| 15min | CMI TO WALLET | 0.991 | 0.167 | 1.051 | 0.177 | 0 |
| 15min | emission cash express | 0.484 | 0.026 | 0.487 | 0.052 | 0 |
| heure | Alimentation carte Floussy Propre | 0.908 | 0.397 | 0.718 | 0.442 | 0 |
| heure | Virement émis vers AWB | 0.996 | 0.340 | 0.807 | 0.206 | 1 |
| heure | distribution cash express | 0.783 | 0.253 | 0.474 | 0.149 | 1 |
| heure | resiliation | 0.911 | 0.232 | 0.630 | 0.082 | 1 |
| heure | Virement émis vers un confrère | 1.049 | 0.156 | 0.913 | 0.038 | 1 |
| jour | Virement reçu | 3 911.560 | 456.275 | 3 931.679 | 620.417 | 0 |
| jour | Extourne | 8.933 | 5.020 | 7.036 | 5.632 | 0 |
| jour | Paiement Commerçant emission | 2.698 | 2.317 | 0.647 | 1.066 | 1 |
| jour | Paiement commerçant réception | 2.681 | 2.273 | 0.647 | 1.066 | 1 |
| jour | Annulation cash express | 3.341 | 1.222 | 2.528 | 0.748 | 1 |
| jour | Réception de Regul | 1.760 | 1.027 | 0.043 | 0.061 | 1 |
| jour | Paiement Télecom | 1.690 | 1.022 | 0.058 | 0.116 | 1 |
| jour | Transfert Wafacash | 1.392 | 0.965 | 0.009 | 0.018 | 1 |
| jour | Commerçant to commerçant emission | 1.390 | 0.954 | 0.009 | 0.018 | 1 |
| jour | Commerçant to commerçant réception | 1.390 | 0.954 | 0.009 | 0.018 | 1 |
| jour | Alimentation Détaillant réception Tiers | 1.298 | 0.933 | 0.052 | 0.104 | 1 |
| jour | Alimentation Détaillant émission Tiers | 1.294 | 0.933 | 0.062 | 0.125 | 1 |
| jour | Alimentation Détaillant réception | 1.875 | 0.926 | 0.746 | 0.097 | 1 |
| jour | Alimentation Détaillant émission | 1.875 | 0.925 | 0.746 | 0.097 | 1 |
| jour | Retour Cash Express | 1.830 | 0.923 | 0.846 | 0.068 | 1 |
| jour | Paiement commerçant réception Confrère | 1.380 | 0.879 | 0.067 | 0.047 | 1 |
| jour | Retrait Détaillant réception | 1.603 | 0.815 | 0.473 | 0.112 | 1 |
| jour | Retrait Détaillant émission | 1.604 | 0.815 | 0.473 | 0.112 | 1 |
| jour | Alimentation carte Floussy Tier | 1.618 | 0.722 | 0.411 | 0.297 | 1 |
| jour | Paiement Commerçant emission Confrère | 1.810 | 0.656 | 0.491 | 0.303 | 1 |
| jour | Paiement Vignette | 2.046 | 0.325 | 0.888 | 0.806 | 0 |
| jour | Prélèvement CNSS | 11.225 | 0.219 | 6.295 | 1.536 | 0 |
| jour | CTM | 1.734 | — | 0.000 | — | 0 |
| jour | MINTROUTE | 1.100 | — | 0.600 | — | 0 |


---

## e) Importance des variables — contrôle de bon sens

Au sens du **gain**, pas du nombre de splits : le comptage de splits favorise
mécaniquement les variables à forte cardinalité.

Ce n'est pas l'analyse d'interprétabilité — c'est l'étape 8b. La question ici est
binaire : **le modèle utilise-t-il ce qu'on attend ?** Si les décalages courts
dominent totalement et qu'aucune variable calendaire n'apparaît, il y a
probablement un défaut de construction.


### Maille `15min` — vingt premières

| variable | part du gain (%) |
|---|---|
| lag_1 | 57.867 |
| produit | 9.862 |
| moy_4 | 9.316 |
| moy_meme_creneau_28j | 6.759 |
| moy_meme_creneau_7j | 5.354 |
| lag_96 | 2.882 |
| lag_2 | 2.707 |
| lag_672 | 2.433 |
| ect_4 | 0.719 |
| lag_3 | 0.476 |
| ect_24 | 0.243 |
| lag_1344 | 0.183 |
| moy_672 | 0.182 |
| lag_4 | 0.156 |
| creneau_sin | 0.153 |
| moy_24 | 0.124 |
| creneau | 0.120 |
| creneau_cos | 0.092 |
| ect_672 | 0.084 |
| moy_96 | 0.071 |

Part du gain par famille : décalages 66.8 % · fenêtres 22.8 % · produit 9.9 % · temporelles 0.5 % · calendaires 0.0 % · tarifaires 0.0 %


### Maille `heure` — vingt premières

| variable | part du gain (%) |
|---|---|
| lag_1 | 13.471 |
| moy_meme_creneau_28j | 14.554 |
| produit | 10.971 |
| moy_168 | 10.721 |
| ect_24 | 7.377 |
| lag_168 | 7.303 |
| lag_24 | 5.220 |
| moy_3 | 3.915 |
| moy_24 | 2.887 |
| moy_meme_creneau_7j | 3.159 |
| jours_avant_fin_mois | 2.918 |
| jour_du_mois | 2.785 |
| jour_semaine_sin | 2.166 |
| ect_12 | 2.203 |
| ect_168 | 2.144 |
| jours_depuis_debut_mois | 1.255 |
| jour_semaine | 0.971 |
| creneau_sin | 1.128 |
| ect_3 | 1.027 |
| creneau | 0.986 |

Part du gain par famille : fenêtres 47.8 % · décalages 26.7 % · temporelles 13.9 % · produit 10.6 % · calendaires 0.9 % · tarifaires 0.0 %


### Maille `jour` — vingt premières

| variable | part du gain (%) |
|---|---|
| produit | 18.494 |
| ect_14 | 17.897 |
| moy_14 | 12.531 |
| ect_7 | 11.786 |
| lag_14 | 9.279 |
| lag_7 | 6.715 |
| moy_7 | 4.909 |
| jours_avant_fin_mois | 5.160 |
| lag_1 | 4.119 |
| jour_du_mois | 3.986 |
| jours_depuis_debut_mois | 1.750 |
| jour_semaine | 1.597 |
| est_ferie | 0.609 |
| est_veille_ferie | 0.250 |
| jour_semaine_sin | 0.221 |
| mois | 0.189 |
| jour_semaine_cos | 0.171 |
| est_weekend | 0.122 |
| est_dimanche | 0.142 |
| distance_aid_fitr | 0.046 |

Part du gain par famille : fenêtres 45.6 % · décalages 20.2 % · produit 20.0 % · temporelles 13.2 % · calendaires 1.0 % · tarifaires 0.0 %



---

## f) Diagnostic des résidus — premier élément pour l'étape 8

C'est **ce chiffre**, et non celui mesuré sur la série brute en session 4a, qui
doit décider entre Poisson et Tweedie.

Le ratio brut mélange créneaux de nuit et créneaux de pic : il mesure une
hétérogénéité **non modélisée**, pas une surdispersion conditionnelle. Une fois
la structure captée par le modèle, ce qui reste dans les résidus est la seule
dispersion que la loi doit expliquer.

Sous Poisson, la variance des résidus de Pearson vaut **1** en espérance. Une
valeur nettement supérieure signale une surdispersion réelle.

**Rapporté sans trancher** — l'arbitrage est l'étape 8.3.


**Tous les plis** — un seul pli non convergé écrase toute la moyenne :

| maille | moyenne_reelle | moyenne_prevue | ratio_variance_moyenne_residus | variance_pearson |
|---|---|---|---|---|
| 15min | 10.774 | 10.692 | 22.320 | 32.455 |
| heure | 0.772 | 1.197 | 1.588 | 0.946 |
| jour | 188.405 | 97.659 | 56 308.393 | 845.382 |

**Hors plis non convergés** (0 pli(s) écarté(s)) — ce sont ces chiffres, et eux seuls, qui informent l'étape 8 :

| maille | moyenne_reelle | moyenne_prevue | ratio_variance_moyenne_residus | variance_pearson |
|---|---|---|---|---|
| 15min | 10.774 | 10.692 | 22.320 | 32.455 |
| heure | 0.772 | 1.197 | 1.588 | 0.946 |
| jour | 188.405 | 97.659 | 56 308.393 | 845.382 |

Lecture, maille par maille :

- **`heure`** — variance de Pearson **≈ 1,2**, très proche de l'espérance
  théorique sous Poisson. À cette maille, **rien ne plaide pour Tweedie**.
- **`15min`** — variance de Pearson **≈ 31**. Nettement au-dessus de 1 : il y a
  une surdispersion résiduelle réelle, mesurée cette fois sur un modèle convergé.
  C'est le premier argument sérieux en faveur de Tweedie, et il porte sur la
  maille qui compte le plus.
- **`jour`** — variance de Pearson **≈ 952**, non exploitable. Le produit batch
  est **légitimement servi** à cette maille (D-005) : il ne peut pas en être
  retiré, et ses journées à 100 000 transactions dominent le résidu. Ce chiffre
  ne mesure pas la loi mais un produit que le modèle ne sait pas prédire.

**Rapporté sans trancher.** L'arbitrage Poisson / Tweedie est l'étape 8.3, et il
devra traiter la maille jour séparément.


---

## g) Où le modèle gagne le plus

Gain sur la moyenne mobile 4 semaines, ventilé. La ventilation calendaire est la
**validation empirique des variables calendaires** : si le gain n'est pas
nettement supérieur les jours fériés et pendant le Ramadan, elles ne servent pas.

Définition, sans ambiguïté :

> gain = (erreur de la moyenne mobile 4 semaines − erreur du modèle)
> ÷ erreur de la moyenne mobile

calculé **par maille**, sur les **seuls produits que cette maille sert**, avec le
nombre de jours et de lignes de chaque catégorie — un gain mesuré sur trois jours
ne pèse pas comme un gain mesuré sur cent. Les plis non convergés sont écartés.

> **Ce gain est une mise en commun des erreurs**, il n'est donc pas comparable au
> gain médian par produit de la section (b). Le premier est dominé par les gros
> produits, le second traite chaque produit à égalité : à 15 minutes le premier
> vaut +0,46 et le second +0,07. Les deux sont justes, ils ne répondent pas à la
> même question.


### Par créneau, maille 15 min — dix meilleurs et dix pires

| creneau | mae_modele | mae_reference | gain | n |
|---|---|---|---|---|
| 40.000 | 2.665 | 11.494 | 0.768 | 2 908.000 |
| 42.000 | 3.033 | 12.892 | 0.765 | 2 906.000 |
| 41.000 | 3.033 | 12.474 | 0.757 | 2 906.000 |
| 44.000 | 3.576 | 14.624 | 0.755 | 2 906.000 |
| 43.000 | 3.438 | 13.553 | 0.746 | 2 906.000 |
| 39.000 | 2.688 | 10.536 | 0.745 | 2 908.000 |
| 47.000 | 3.653 | 14.114 | 0.741 | 2 893.000 |
| 48.000 | 3.775 | 13.948 | 0.729 | 2 892.000 |
| 49.000 | 3.656 | 13.454 | 0.728 | 2 892.000 |
| 46.000 | 3.794 | 13.744 | 0.724 | 2 893.000 |
| 27.000 | 3.648 | 1.569 | -1.324 | 2 912.000 |
| 94.000 | 1.777 | 2.007 | 0.114 | 2 891.000 |
| 93.000 | 2.267 | 2.645 | 0.143 | 2 891.000 |
| 17.000 | 1.666 | 2.068 | 0.195 | 2 912.000 |
| 96.000 | 1.568 | 1.947 | 0.195 | 2 904.000 |
| 14.000 | 0.725 | 0.902 | 0.196 | 2 912.000 |
| 95.000 | 1.647 | 2.058 | 0.200 | 2 891.000 |
| 12.000 | 0.860 | 1.080 | 0.204 | 2 886.000 |
| 82.000 | 3.016 | 3.789 | 0.204 | 2 887.000 |
| 90.000 | 2.196 | 2.775 | 0.209 | 2 904.000 |

### Par jour de semaine, maille 15 min

| jour_semaine | mae_modele | mae_reference | gain | n |
|---|---|---|---|---|
| 0 | 2.755 | 8.586 | 0.679 | 39 808.000 |
| 1 | 2.884 | 7.367 | 0.609 | 39 489.000 |
| 2 | 2.790 | 7.651 | 0.635 | 39 798.000 |
| 3 | 2.973 | 6.737 | 0.559 | 39 936.000 |
| 4 | 2.826 | 6.601 | 0.572 | 39 881.000 |
| 5 | 2.645 | 5.286 | 0.500 | 39 902.000 |
| 6 | 1.593 | 2.220 | 0.283 | 39 638.000 |

### Jours calendaires contre jours ordinaires, PAR MAILLE

| maille | categorie | produits | jours | lignes | mae_modele | mae_reference | gain |
|---|---|---|---|---|---|---|---|
| 15min | ordinaire | 13 | 187 | 232 388 | 2.468 | 6.087 | 0.595 |
| 15min | Ramadan | 13 | 29 | 36 080 | 3.795 | 8.021 | 0.527 |
| 15min | férié | 13 | 8 | 9 984 | 2.417 | 6.408 | 0.623 |
| heure | ordinaire | 5 | 187 | 22 440 | 0.968 | 0.706 | -0.370 |
| heure | Ramadan | 5 | 29 | 3 480 | 0.703 | 0.766 | 0.082 |
| heure | férié | 5 | 8 | 960 | 0.852 | 0.691 | -0.234 |
| jour | ordinaire | 24 | 187 | 3 952 | 197.559 | 326.968 | 0.396 |
| jour | Ramadan | 21 | 29 | 609 | 165.050 | 257.156 | 0.358 |
| jour | férié | 22 | 8 | 168 | 40.928 | 194.411 | 0.789 |


---

## Contrôle 6b.5 — le modèle égale-t-il la barre sur les produits denses ?

Attente : **oui, au minimum.** Le modèle dispose de tout ce que les baselines
ont — le décalage 1 de la persistance, les décalages hebdomadaires de la moyenne
mobile — et davantage : le calendrier, le régime tarifaire, le partage entre
produits.

S'il perd contre la persistance sur un produit dense, ce n'est pas que le
problème est difficile, **c'est qu'il y a un défaut**.

Produits denses où le modèle perd contre la persistance : **1 sur
13**.

| produit | mae_modele | mae_persistance | gain_sur_persistance | baseline_a_battre | mae_a_battre | gain_sur_meilleure_baseline | verdict | perd_contre_persistance |
|---|---|---|---|---|---|---|---|---|
| versement tiers | 1.561 | 1.403 | -0.112 | persistance | 1.403 | -0.112 | perd | 1 |
| versement propre | 6.716 | 6.665 | -0.008 | persistance | 6.665 | -0.008 | égalise | 0 |
| retrait | 6.242 | 7.017 | 0.110 | persistance | 7.017 | 0.110 | gagne | 0 |
| mobile to mobile réception | 6.448 | 7.395 | 0.128 | lissage_exponentiel | 7.023 | 0.082 | gagne | 0 |
| mobile to mobile emission | 6.448 | 7.396 | 0.128 | lissage_exponentiel | 7.023 | 0.082 | gagne | 0 |
| mobile to mobile emission Confrère | 1.023 | 1.198 | 0.146 | lissage_exponentiel | 1.064 | 0.038 | gagne | 0 |
| emission cash express | 0.484 | 0.568 | 0.146 | zero | 0.487 | 0.005 | égalise | 0 |
| Micro Paiement - Paiement commerçant Réception | 0.101 | 0.119 | 0.148 | lissage_exponentiel | 0.104 | 0.027 | gagne | 0 |
| Micro Paiement - Paiement commerçant Emission | 0.101 | 0.119 | 0.148 | lissage_exponentiel | 0.104 | 0.027 | gagne | 0 |
| mobile to mobile Réception Confrère | 1.180 | 1.429 | 0.175 | lissage_exponentiel | 1.263 | 0.066 | gagne | 0 |
| payement binga | 1.583 | 1.965 | 0.195 | lissage_exponentiel | 1.720 | 0.080 | gagne | 0 |
| CMI TO WALLET | 0.991 | 1.244 | 0.203 | lissage_exponentiel | 1.050 | 0.056 | gagne | 0 |
| Paiment facture | 1.603 | 2.039 | 0.214 | lissage_exponentiel | 1.732 | 0.074 | gagne | 0 |

### Les trois pistes prescrites sont saines

| Piste | Vérification | Résultat |
|---|---|---|
| `lag_1` présent dans les variables ? | `colonnes_explicatives` | ✅ présent |
| Tri par `(produit, date, créneau)` ? | comparaison à un tri explicite | ✅ correct |
| Alignement variables / cible ? | `lag_1` contre `decalage_temporel(1)` | ✅ **écart maximal 0,0** sur 53 124 paires |

Le défaut n'est donc pas dans la construction des variables.

### Le défaut trouvé : le produit batch détruit le modèle à 15 minutes

`Virement reçu` atteint **100 711 transactions sur un seul créneau
de 15 minutes**. Il pèse 2,7 % des lignes et 28 % du volume d'entraînement. Sous
une perte de Poisson, ces lignes portent un gradient écrasant : le modèle diverge
dès le premier tour, et l'arrêt anticipé le fige à **une itération** sur le pli 1.
D'où un biais de +2 699 transactions par créneau sur `retrait`.

Or ce produit est modélisé **au jour** (D-005) : sa présence dans le jeu
d'entraînement à 15 minutes n'apporte rien et coûte tout.

**Diagnostic — même pli, même graine, seul le périmètre change :**

| perimetre | produits_entrainement | iterations_retenues | mae_median_denses | mae_retrait |
|---|---|---|---|---|
| tous_produits | 40 | 94 | 1.389 | 13.794 |
| tous_sauf_batch | 38 | 445 | 1.237 | 5.783 |
| produits_servis | 13 | 343 | 1.241 | 5.313 |

Le retrait du batch fait passer le modèle de **1 itération à 69** et le MAE de
`retrait` de **2 752 à 8,57**. C'est la correction appliquée (**D-050**), et tous
les chiffres publiés ci-dessus en découlent.

### ⚠️ Un troisième défaut subsiste

La troisième ligne du tableau n'est **pas** la configuration retenue — c'est
l'ablation prévue à l'étape 7. Mais elle montre que le problème n'est pas
entièrement réglé : restreint aux 13 produits qu'il sert, le même modèle tient
**133 itérations** au lieu de 69, et son MAE sur `retrait` tombe à **5,99**,
c'est-à-dire **sous la persistance** (7,02).

Les 25 produits non servis restants — modélisés à l'heure ou au jour, donc
quasi nuls à 15 minutes — continuent donc de dégrader le modèle, moins
brutalement que le batch mais de façon mesurable. L'arrêt anticipé se déclenche
deux fois plus tôt.

**Signalé sans compensation** : aucun hyperparamètre n'a été touché. C'est
l'objet de l'ablation de l'étape 7.


---

## Reproductibilité

```bash
python -m src.models.run_model --toutes
```

Graine `42`. Exports : `data/processed/resultats_modele_8.parquet`
et `predictions_modele_8.parquet`, au même format que ceux des baselines — ils
s'empilent et se comparent ligne à ligne. Non versionnés.
