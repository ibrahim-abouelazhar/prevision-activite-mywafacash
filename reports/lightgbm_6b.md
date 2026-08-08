# Étape 6b — Premier modèle LightGBM, hyperparamètres figés

**Stage PFA Wafacash Maroc — prévision de l'activité MyWafacash multi-produits**

Une seule question : **où en est-on par rapport à la barre mesurée en 6a ?**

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
| `learning_rate` / `num_leaves` | 0.05 / 63 |
| `min_data_in_leaf` | **200** — élevé, délibérément |
| Arrêt anticipé | 100 tours, sur le pli en cours |
| Graine | 42 |
| Runs MLflow | 3 |

### Itérations retenues par pli

| maille | pli | lignes_entrainement | produits_entrainement | n_variables | iterations_retenues | arret_anticipe |
|---|---|---|---|---|---|---|
| 15min | 1 | 882 390 | 38 | 47 | 69 | 1 |
| 15min | 2 | 1 085 538 | 38 | 47 | 59 | 1 |
| 15min | 3 | 1 286 219 | 38 | 47 | 54 | 1 |
| 15min | 4 | 1 484 052 | 38 | 47 | 83 | 1 |
| heure | 1 | 239 928 | 40 | 43 | 215 | 1 |
| heure | 2 | 293 688 | 40 | 43 | 235 | 1 |
| heure | 3 | 346 656 | 40 | 43 | 318 | 1 |
| heure | 4 | 399 072 | 40 | 43 | 128 | 1 |
| jour | 1 | 9 717 | 40 | 34 | 130 | 1 |
| jour | 2 | 11 957 | 40 | 34 | 260 | 1 |
| jour | 3 | 14 164 | 40 | 34 | 318 | 1 |
| jour | 4 | 16 348 | 40 | 34 | 352 | 1 |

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
| retrait | 9.816 | persistance | 7.017 | -0.399 | mase | 0.202 | perd |
| mobile to mobile réception | 8.257 | lissage_exponentiel | 7.023 | -0.176 | mase | 0.925 | perd |
| mobile to mobile emission | 8.257 | lissage_exponentiel | 7.023 | -0.176 | mase | 0.925 | perd |
| versement propre | 7.285 | persistance | 6.665 | -0.093 | mase | 1.241 | perd |
| Paiment facture | 1.685 | lissage_exponentiel | 1.731 | 0.027 | mase | 1.757 | gagne |
| payement binga | 1.702 | lissage_exponentiel | 1.720 | 0.010 | mase | 1.460 | égalise |
| versement tiers | 1.819 | persistance | 1.403 | -0.297 | mase | 1.840 | perd |
| mobile to mobile Réception Confrère | 1.339 | lissage_exponentiel | 1.263 | -0.060 | mase | 1.160 | perd |
| CMI TO WALLET | 1.145 | lissage_exponentiel | 1.051 | -0.090 | mase | 0.704 | perd |
| mobile to mobile emission Confrère | 1.246 | lissage_exponentiel | 1.064 | -0.172 | mase | 1.228 | perd |
| emission cash express | 0.816 | zero | 0.487 | -0.676 | mase | 1.991 | perd |
| Micro Paiement - Paiement commerçant Emission | 0.701 | lissage_exponentiel | 0.104 | -5.734 | mase | 1.036 | perd |
| Micro Paiement - Paiement commerçant Réception | 0.701 | lissage_exponentiel | 0.104 | -5.734 | mase | 1.036 | perd |


### Maille `heure` — 5 produits

| produit | MAE modèle | baseline à battre | MAE barre | gain | métrique | valeur | verdict |
|---|---|---|---|---|---|---|---|
| Virement émis vers un confrère | 0.924 | moyenne_mobile_4s | 0.913 | -0.013 | mase | 1.010 | égalise |
| resiliation | 0.731 | moyenne_mobile_4s | 0.630 | -0.160 | mase | 1.120 | perd |
| Virement émis vers AWB | 0.852 | zero | 0.807 | -0.057 | mase | 1.076 | perd |
| Alimentation carte Floussy Propre | 0.751 | moyenne_mobile_4s | 0.718 | -0.047 | deviance_poisson | 2.822 | perd |
| distribution cash express | 0.600 | zero | 0.474 | -0.267 | mase | 1.273 | perd |


### Maille `jour` — 24 produits

| produit | MAE modèle | baseline à battre | MAE barre | gain | métrique | valeur | verdict |
|---|---|---|---|---|---|---|---|
| Virement reçu | 3 901.502 | zero | 3 931.679 | 0.008 | mase | 0.542 | égalise |
| Extourne | 12.305 | zero | 7.036 | -0.749 | mase | 2.915 | perd |
| Prélèvement CNSS | 14.115 | zero | 6.295 | -1.242 | mase | 1.912 | perd |
| Annulation cash express | 5.834 | lissage_exponentiel | 2.528 | -1.308 | mase | 2.232 | perd |
| Paiement Vignette | 5.147 | persistance | 0.888 | -4.793 | mase | 26.320 | perd |
| Paiement commerçant réception | 5.399 | persistance | 0.647 | -7.341 | mase | 0.933 | perd |
| Paiement Commerçant emission | 5.408 | persistance | 0.647 | -7.355 | mase | 0.934 | perd |
| Retour Cash Express | 4.860 | lissage_exponentiel | 0.846 | -4.743 | mase | 7.828 | perd |
| Alimentation Détaillant réception | 4.880 | zero | 0.746 | -5.546 | mase | 7.711 | perd |
| Alimentation Détaillant émission | 4.878 | zero | 0.746 | -5.543 | mase | 7.708 | perd |
| Paiement Commerçant emission Confrère | 4.857 | zero | 0.491 | -8.890 | deviance_poisson | 10.746 | perd |
| Retrait Détaillant émission | 4.694 | zero | 0.473 | -8.918 | mase | 22.310 | perd |
| Retrait Détaillant réception | 4.692 | zero | 0.473 | -8.914 | mase | 22.303 | perd |
| Alimentation carte Floussy Tier | 4.734 | zero | 0.411 | -10.525 | deviance_poisson | 11.140 | perd |
| Paiement commerçant réception Confrère | 4.491 | zero | 0.067 | -66.066 | mase | 36.353 | perd |
| Paiement Télecom | 4.653 | zero | 0.058 | -79.167 | mase | 2.435 | perd |
| Alimentation Détaillant émission Tiers | 4.511 | zero | 0.062 | -71.172 | mase | 39.206 | perd |
| Alimentation Détaillant réception Tiers | 4.502 | zero | 0.052 | -85.439 | mase | 39.194 | perd |
| MINTROUTE | 0.730 | zero | 0.600 | -0.216 | deviance_poisson | 1.594 | perd |
| Commerçant to commerçant emission | 4.448 | zero | 0.009 | -497.217 | deviance_poisson | 8.848 | perd |
| Réception de Regul | 8.604 | zero | 0.043 | -196.882 | deviance_poisson | 17.190 | perd |
| Commerçant to commerçant réception | 4.448 | zero | 0.009 | -497.220 | deviance_poisson | 8.848 | perd |
| Transfert Wafacash | 4.456 | zero | 0.009 | -498.060 | deviance_poisson | 8.908 | perd |
| CTM | 0.488 | persistance | 0.000 | — | deviance_poisson | 0.976 | égalise |


**Bilan des verdicts** :

| maille | gagne | perd | égalise |
|---|---|---|---|
| 15min | 1 | 11 | 1 |
| heure | 0 | 4 | 1 |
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
| 15min | Micro Paiement - Paiement commerçant Emission | 0.701 | 0.119 | -4.895 | 0.184 | -2.810 |
| 15min | Micro Paiement - Paiement commerçant Réception | 0.701 | 0.119 | -4.895 | 0.184 | -2.810 |
| 15min | emission cash express | 0.816 | 0.567 | -0.437 | 0.522 | -0.563 |
| 15min | retrait | 9.816 | 7.017 | -0.399 | 39.225 | 0.750 |
| 15min | versement tiers | 1.819 | 1.403 | -0.297 | 2.684 | 0.322 |
| 15min | mobile to mobile réception | 8.257 | 7.395 | -0.117 | 10.103 | 0.183 |
| 15min | mobile to mobile emission | 8.257 | 7.396 | -0.117 | 10.103 | 0.183 |
| 15min | versement propre | 7.285 | 6.665 | -0.093 | 12.173 | 0.402 |
| 15min | mobile to mobile emission Confrère | 1.246 | 1.198 | -0.040 | 1.303 | 0.043 |
| 15min | mobile to mobile Réception Confrère | 1.339 | 1.429 | 0.063 | 1.438 | 0.069 |
| 15min | CMI TO WALLET | 1.145 | 1.244 | 0.080 | 1.185 | 0.034 |
| 15min | payement binga | 1.702 | 1.965 | 0.134 | 1.860 | 0.085 |
| 15min | Paiment facture | 1.685 | 2.039 | 0.174 | 1.820 | 0.074 |
| heure | distribution cash express | 0.600 | 0.564 | -0.064 | 0.499 | -0.202 |
| heure | resiliation | 0.731 | 0.708 | -0.031 | 0.630 | -0.160 |
| heure | Virement émis vers un confrère | 0.924 | 0.994 | 0.071 | 0.913 | -0.013 |
| heure | Alimentation carte Floussy Propre | 0.751 | 0.813 | 0.076 | 0.718 | -0.047 |
| heure | Virement émis vers AWB | 0.852 | 0.936 | 0.090 | 0.808 | -0.054 |
| jour | Transfert Wafacash | 4.456 | 0.018 | -248.530 | 0.027 | -165.353 |
| jour | Commerçant to commerçant réception | 4.448 | 0.018 | -248.110 | 0.018 | -248.110 |
| jour | Commerçant to commerçant emission | 4.448 | 0.018 | -248.109 | 0.018 | -248.109 |
| jour | Réception de Regul | 8.604 | 0.065 | -130.922 | 0.054 | -157.306 |
| jour | Alimentation Détaillant réception Tiers | 4.502 | 0.094 | -47.022 | 0.062 | -71.464 |
| jour | Paiement Télecom | 4.653 | 0.098 | -46.372 | 0.100 | -45.319 |
| jour | Alimentation Détaillant émission Tiers | 4.511 | 0.115 | -38.367 | 0.070 | -63.494 |
| jour | Paiement commerçant réception Confrère | 4.491 | 0.125 | -34.928 | 0.113 | -38.841 |
| jour | Paiement Commerçant emission | 5.408 | 0.647 | -7.355 | 1.641 | -2.297 |
| jour | Paiement commerçant réception | 5.399 | 0.647 | -7.341 | 1.641 | -2.291 |
| jour | Alimentation carte Floussy Tier | 4.734 | 0.643 | -6.363 | 0.497 | -8.531 |
| jour | Retrait Détaillant émission | 4.694 | 0.732 | -5.411 | 0.614 | -6.646 |
| jour | Retrait Détaillant réception | 4.692 | 0.732 | -5.408 | 0.614 | -6.643 |
| jour | Paiement Commerçant emission Confrère | 4.857 | 0.804 | -5.044 | 0.692 | -6.019 |
| jour | Paiement Vignette | 5.147 | 0.888 | -4.793 | 1.633 | -2.152 |
| jour | Alimentation Détaillant réception | 4.880 | 0.884 | -4.521 | 0.836 | -4.838 |
| jour | Alimentation Détaillant émission | 4.878 | 0.884 | -4.518 | 0.836 | -4.835 |
| jour | Retour Cash Express | 4.860 | 1.085 | -3.480 | 0.931 | -4.221 |
| jour | Annulation cash express | 5.834 | 3.290 | -0.773 | 2.709 | -1.154 |
| jour | Extourne | 12.305 | 10.076 | -0.221 | 10.135 | -0.214 |
| jour | Prélèvement CNSS | 14.115 | 12.589 | -0.121 | 12.080 | -0.168 |
| jour | MINTROUTE | 0.730 | 0.750 | 0.027 | — | — |
| jour | Virement reçu | 3 901.502 | 7 208.089 | 0.459 | 6 563.807 | 0.406 |
| jour | CTM | 0.488 | 0.000 | — | — | — |

**Gains médians par maille** — l'écart entre les deux colonnes est tout le sujet :

| maille | gain_sur_persistance | gain_sur_moyenne_mobile | gain_sur_meilleure_baseline |
|---|---|---|---|
| 15min | -0.117 | 0.074 | -0.176 |
| heure | 0.071 | -0.054 | -0.057 |
| jour | -5.411 | -6.331 | -8.890 |


---

## c) Agrégations par maille

Deux versions, parce qu'elles ne disent pas la même chose : la moyenne **non
pondérée** mesure la performance méthodologique, la moyenne **pondérée par le
volume** mesure la performance métier — où le produit batch pèse 24 % à lui seul.
Restreint aux produits évalués à leur maille d'affectation.

| maille | agrégation | mae | rmse | biais | mase | n_produits |
|---|---|---|---|---|---|---|
| 15min | non_ponderee | 3.444 | 8.027 | -1.320 | 1.193 | 13 |
| 15min | ponderee_volume | 7.971 | 20.705 | -4.532 | 0.869 | 13 |
| heure | non_ponderee | 0.772 | 1.108 | 0.166 | 1.528 | 5 |
| heure | ponderee_volume | 0.870 | 1.231 | 0.201 | 1.797 | 5 |
| jour | non_ponderee | 249.777 | 954.014 | -123.113 | 9.294 | 23 |
| jour | ponderee_volume | 3 870.378 | 15 193.762 | -2 154.275 | 0.565 | 23 |


---

## d) Stabilité entre plis

**Un modèle plus instable que sa baseline est un signal d'alerte** : il indique
que sa performance dépend de la fenêtre, donc que le chiffre de test sera peu
fiable.


Produits où le modèle est **plus instable** que sa meilleure baseline : **32 sur 42**.

| maille | produit | MAE modèle | ± modèle | MAE barre | ± barre | plus instable |
|---|---|---|---|---|---|---|
| 15min | versement propre | 7.285 | 4.069 | 6.665 | 3.973 | 1 |
| 15min | retrait | 9.816 | 1.543 | 7.017 | 0.697 | 1 |
| 15min | versement tiers | 1.819 | 1.411 | 1.403 | 1.086 | 1 |
| 15min | mobile to mobile réception | 8.257 | 0.637 | 7.023 | 0.414 | 1 |
| 15min | mobile to mobile emission | 8.257 | 0.637 | 7.023 | 0.414 | 1 |
| 15min | payement binga | 1.702 | 0.439 | 1.720 | 0.449 | 0 |
| 15min | Paiment facture | 1.685 | 0.315 | 1.731 | 0.346 | 0 |
| 15min | mobile to mobile Réception Confrère | 1.339 | 0.242 | 1.263 | 0.350 | 0 |
| 15min | Micro Paiement - Paiement commerçant Emission | 0.701 | 0.190 | 0.104 | 0.204 | 0 |
| 15min | Micro Paiement - Paiement commerçant Réception | 0.701 | 0.190 | 0.104 | 0.204 | 0 |
| 15min | mobile to mobile emission Confrère | 1.246 | 0.175 | 1.064 | 0.224 | 0 |
| 15min | CMI TO WALLET | 1.145 | 0.129 | 1.051 | 0.177 | 0 |
| 15min | emission cash express | 0.816 | 0.095 | 0.487 | 0.052 | 1 |
| heure | Alimentation carte Floussy Propre | 0.751 | 0.460 | 0.718 | 0.442 | 1 |
| heure | Virement émis vers AWB | 0.852 | 0.336 | 0.807 | 0.206 | 1 |
| heure | distribution cash express | 0.600 | 0.259 | 0.474 | 0.149 | 1 |
| heure | resiliation | 0.731 | 0.195 | 0.630 | 0.082 | 1 |
| heure | Virement émis vers un confrère | 0.924 | 0.110 | 0.913 | 0.038 | 1 |
| jour | Virement reçu | 3 901.502 | 299.712 | 3 931.679 | 620.417 | 0 |
| jour | Réception de Regul | 8.604 | 11.042 | 0.043 | 0.061 | 1 |
| jour | Extourne | 12.305 | 11.007 | 7.036 | 5.632 | 1 |
| jour | Paiement Commerçant emission | 5.408 | 9.021 | 0.647 | 1.066 | 1 |
| jour | Paiement commerçant réception | 5.399 | 9.014 | 0.647 | 1.066 | 1 |
| jour | Transfert Wafacash | 4.456 | 7.982 | 0.009 | 0.018 | 1 |
| jour | Commerçant to commerçant emission | 4.448 | 7.964 | 0.009 | 0.018 | 1 |
| jour | Commerçant to commerçant réception | 4.448 | 7.964 | 0.009 | 0.018 | 1 |
| jour | Paiement Télecom | 4.653 | 7.956 | 0.058 | 0.116 | 1 |
| jour | Alimentation Détaillant réception Tiers | 4.502 | 7.944 | 0.052 | 0.104 | 1 |
| jour | Paiement commerçant réception Confrère | 4.491 | 7.941 | 0.067 | 0.047 | 1 |
| jour | Alimentation Détaillant émission Tiers | 4.511 | 7.938 | 0.062 | 0.125 | 1 |
| jour | Alimentation Détaillant émission | 4.878 | 7.763 | 0.746 | 0.097 | 1 |
| jour | Alimentation Détaillant réception | 4.880 | 7.761 | 0.746 | 0.097 | 1 |
| jour | Alimentation carte Floussy Tier | 4.734 | 7.733 | 0.411 | 0.297 | 1 |
| jour | Retrait Détaillant réception | 4.692 | 7.726 | 0.473 | 0.112 | 1 |
| jour | Retrait Détaillant émission | 4.694 | 7.724 | 0.473 | 0.112 | 1 |
| jour | Paiement Commerçant emission Confrère | 4.857 | 7.715 | 0.491 | 0.303 | 1 |
| jour | Retour Cash Express | 4.860 | 7.704 | 0.846 | 0.068 | 1 |
| jour | Paiement Vignette | 5.147 | 7.540 | 0.888 | 0.806 | 1 |
| jour | Prélèvement CNSS | 14.115 | 7.235 | 6.295 | 1.536 | 1 |
| jour | Annulation cash express | 5.834 | 6.941 | 2.528 | 0.748 | 1 |
| jour | CTM | 0.488 | — | 0.000 | — | 0 |
| jour | MINTROUTE | 0.730 | — | 0.600 | — | 0 |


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
| lag_1 | 57.937 |
| moy_4 | 20.490 |
| moy_meme_creneau_7j | 12.679 |
| moy_meme_creneau_28j | 4.269 |
| lag_96 | 1.696 |
| lag_2 | 1.945 |
| ect_4 | 0.224 |
| creneau_sin | 0.134 |
| lag_672 | 0.131 |
| creneau_cos | 0.107 |
| lag_1344 | 0.067 |
| moy_24 | 0.046 |
| creneau | 0.048 |
| lag_3 | 0.036 |
| produit | 0.032 |
| ect_96 | 0.027 |
| moy_96 | 0.029 |
| jour_semaine | 0.018 |
| ect_24 | 0.015 |
| lag_4 | 0.013 |

Part du gain par famille : décalages 61.0 % · fenêtres 38.6 % · temporelles 0.3 % · calendaires 0.0 % · produit 0.0 % · tarifaires 0.0 %


### Maille `heure` — vingt premières

| variable | part du gain (%) |
|---|---|
| moy_meme_creneau_28j | 20.766 |
| lag_168 | 18.237 |
| lag_1 | 12.284 |
| moy_168 | 10.384 |
| moy_3 | 5.217 |
| creneau | 3.463 |
| ect_12 | 2.885 |
| moy_meme_creneau_7j | 3.143 |
| jour_du_mois | 2.975 |
| jours_avant_fin_mois | 3.082 |
| ect_168 | 2.875 |
| moy_24 | 2.642 |
| produit | 2.200 |
| creneau_sin | 1.690 |
| lag_24 | 1.546 |
| ect_24 | 1.274 |
| creneau_cos | 0.886 |
| jour_semaine | 0.783 |
| moy_12 | 0.762 |
| est_veille_ferie | 0.582 |

Part du gain par famille : fenêtres 48.8 % · décalages 33.0 % · temporelles 14.4 % · produit 2.2 % · calendaires 1.7 % · tarifaires 0.0 %


### Maille `jour` — vingt premières

| variable | part du gain (%) |
|---|---|
| produit | 14.832 |
| lag_14 | 15.666 |
| ect_7 | 15.456 |
| moy_14 | 11.839 |
| ect_14 | 11.815 |
| moy_7 | 6.617 |
| lag_7 | 6.273 |
| jours_avant_fin_mois | 5.544 |
| lag_1 | 4.321 |
| jour_du_mois | 3.726 |
| jours_depuis_debut_mois | 1.556 |
| jour_semaine | 0.807 |
| est_ferie | 0.511 |
| est_veille_ferie | 0.268 |
| mois | 0.241 |
| jour_semaine_cos | 0.205 |
| jour_semaine_sin | 0.124 |
| distance_aid_fitr | 0.069 |
| est_lendemain_ferie | 0.049 |
| est_weekend | 0.051 |

Part du gain par famille : fenêtres 44.0 % · décalages 26.1 % · produit 16.7 % · temporelles 12.2 % · calendaires 0.9 % · tarifaires 0.0 %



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
| 15min | 10.774 | 9.469 | 20.499 | 30.873 |
| heure | 0.772 | 0.938 | 1.571 | 1.188 |
| jour | 188.405 | 94.565 | 58 003.513 | 951.959 |

**Hors plis non convergés** (0 pli(s) écarté(s)) — ce sont ces chiffres, et eux seuls, qui informent l'étape 8 :

| maille | moyenne_reelle | moyenne_prevue | ratio_variance_moyenne_residus | variance_pearson |
|---|---|---|---|---|
| 15min | 10.774 | 9.469 | 20.499 | 30.873 |
| heure | 0.772 | 0.938 | 1.571 | 1.188 |
| jour | 188.405 | 94.565 | 58 003.513 | 951.959 |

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
| 41.000 | 4.423 | 12.474 | 0.645 | 2 906.000 |
| 40.000 | 4.088 | 11.494 | 0.644 | 2 908.000 |
| 42.000 | 4.618 | 12.892 | 0.642 | 2 906.000 |
| 44.000 | 5.272 | 14.624 | 0.639 | 2 906.000 |
| 39.000 | 3.816 | 10.536 | 0.638 | 2 908.000 |
| 43.000 | 5.021 | 13.553 | 0.630 | 2 906.000 |
| 46.000 | 5.154 | 13.744 | 0.625 | 2 893.000 |
| 47.000 | 5.349 | 14.114 | 0.621 | 2 893.000 |
| 48.000 | 5.287 | 13.948 | 0.621 | 2 892.000 |
| 45.000 | 5.436 | 14.009 | 0.612 | 2 906.000 |
| 27.000 | 2.483 | 1.569 | -0.582 | 2 912.000 |
| 16.000 | 1.056 | 0.829 | -0.275 | 2 912.000 |
| 14.000 | 1.132 | 0.902 | -0.255 | 2 912.000 |
| 15.000 | 1.070 | 0.855 | -0.251 | 2 912.000 |
| 13.000 | 1.122 | 0.969 | -0.157 | 2 912.000 |
| 12.000 | 1.210 | 1.080 | -0.121 | 2 886.000 |
| 11.000 | 1.306 | 1.202 | -0.086 | 2 886.000 |
| 10.000 | 1.288 | 1.205 | -0.068 | 2 886.000 |
| 94.000 | 2.119 | 2.007 | -0.056 | 2 891.000 |
| 1.000 | 2.400 | 2.320 | -0.035 | 2 912.000 |

### Par jour de semaine, maille 15 min

| jour_semaine | mae_modele | mae_reference | gain | n |
|---|---|---|---|---|
| 0 | 4.006 | 8.586 | 0.533 | 39 808.000 |
| 1 | 3.662 | 7.367 | 0.503 | 39 489.000 |
| 2 | 3.646 | 7.651 | 0.523 | 39 798.000 |
| 3 | 3.635 | 6.737 | 0.460 | 39 936.000 |
| 4 | 3.561 | 6.601 | 0.461 | 39 881.000 |
| 5 | 3.465 | 5.286 | 0.344 | 39 902.000 |
| 6 | 2.004 | 2.220 | 0.098 | 39 638.000 |

### Jours calendaires contre jours ordinaires, PAR MAILLE

| maille | categorie | produits | jours | lignes | mae_modele | mae_reference | gain |
|---|---|---|---|---|---|---|---|
| 15min | ordinaire | 13 | 187 | 232 388 | 3.304 | 6.087 | 0.457 |
| 15min | Ramadan | 13 | 29 | 36 080 | 4.382 | 8.021 | 0.454 |
| 15min | férié | 13 | 8 | 9 984 | 2.805 | 6.408 | 0.562 |
| heure | ordinaire | 5 | 187 | 22 440 | 0.788 | 0.706 | -0.116 |
| heure | Ramadan | 5 | 29 | 3 480 | 0.701 | 0.766 | 0.085 |
| heure | férié | 5 | 8 | 960 | 0.644 | 0.691 | 0.068 |
| jour | ordinaire | 24 | 187 | 3 952 | 199.611 | 326.968 | 0.390 |
| jour | Ramadan | 21 | 29 | 609 | 169.826 | 257.156 | 0.340 |
| jour | férié | 22 | 8 | 168 | 47.315 | 194.411 | 0.757 |


---

## Contrôle 6b.5 — le modèle égale-t-il la barre sur les produits denses ?

Attente : **oui, au minimum.** Le modèle dispose de tout ce que les baselines
ont — le décalage 1 de la persistance, les décalages hebdomadaires de la moyenne
mobile — et davantage : le calendrier, le régime tarifaire, le partage entre
produits.

S'il perd contre la persistance sur un produit dense, ce n'est pas que le
problème est difficile, **c'est qu'il y a un défaut**.

Produits denses où le modèle perd contre la persistance : **9 sur
13**.

| produit | mae_modele | mae_persistance | gain_sur_persistance | baseline_a_battre | mae_a_battre | gain_sur_meilleure_baseline | verdict | perd_contre_persistance |
|---|---|---|---|---|---|---|---|---|
| Micro Paiement - Paiement commerçant Emission | 0.701 | 0.119 | -4.896 | lissage_exponentiel | 0.104 | -5.734 | perd | 1 |
| Micro Paiement - Paiement commerçant Réception | 0.701 | 0.119 | -4.895 | lissage_exponentiel | 0.104 | -5.734 | perd | 1 |
| emission cash express | 0.816 | 0.568 | -0.437 | zero | 0.487 | -0.676 | perd | 1 |
| retrait | 9.816 | 7.017 | -0.399 | persistance | 7.017 | -0.399 | perd | 1 |
| versement tiers | 1.819 | 1.403 | -0.297 | persistance | 1.403 | -0.297 | perd | 1 |
| mobile to mobile réception | 8.257 | 7.395 | -0.117 | lissage_exponentiel | 7.023 | -0.176 | perd | 1 |
| mobile to mobile emission | 8.257 | 7.396 | -0.117 | lissage_exponentiel | 7.023 | -0.176 | perd | 1 |
| versement propre | 7.285 | 6.665 | -0.093 | persistance | 6.665 | -0.093 | perd | 1 |
| mobile to mobile emission Confrère | 1.246 | 1.198 | -0.040 | lissage_exponentiel | 1.064 | -0.172 | perd | 1 |
| mobile to mobile Réception Confrère | 1.339 | 1.429 | 0.063 | lissage_exponentiel | 1.263 | -0.060 | perd | 0 |
| CMI TO WALLET | 1.145 | 1.244 | 0.080 | lissage_exponentiel | 1.050 | -0.090 | perd | 0 |
| payement binga | 1.702 | 1.965 | 0.134 | lissage_exponentiel | 1.720 | 0.010 | égalise | 0 |
| Paiment facture | 1.685 | 2.039 | 0.174 | lissage_exponentiel | 1.732 | 0.027 | gagne | 0 |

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
| tous_produits | 40 | 1 | 3.424 | 2 752.322 |
| tous_sauf_batch | 38 | 69 | 1.331 | 8.571 |
| produits_servis | 13 | 133 | 1.316 | 5.988 |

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

Graine `42`. Exports : `data/processed/resultats_modele_6b.parquet`
et `predictions_modele_6b.parquet`, au même format que ceux des baselines — ils
s'empilent et se comparent ligne à ligne. Non versionnés.
