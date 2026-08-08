# Étape 6c — Ablation de périmètre et diagnostics

**Stage PFA Wafacash Maroc — prévision de l'activité MyWafacash multi-produits**

Aucun réglage d'hyperparamètre, aucune modification de variables, aucun nouveau
modèle. **On mesure et on diagnostique.** Les hyperparamètres restent figés aux
valeurs de 6b, la graine aussi.

> **Le jeu de test n'a pas été ouvert.** Tout est mesuré sur les quatre plis de
> validation, avec le dispositif de 6a : mêmes plis, même `metrics.py`, même
> dénominateur du MASE issu de `baseline.py`.

Runs MLflow : 6, étiquetés par maille **et** par variante de périmètre.

| pli | debut_entrainement | fin_entrainement | jours_entrainement | debut_validation | fin_validation | jours_validation |
|---|---|---|---|---|---|---|
| 1 | 2025-01-01 | 2025-10-05 | 278 | 2025-10-06 | 2025-11-30 | 56 |
| 2 | 2025-01-01 | 2025-11-30 | 334 | 2025-12-01 | 2026-01-25 | 56 |
| 3 | 2025-01-01 | 2026-01-25 | 390 | 2026-01-26 | 2026-03-22 | 56 |
| 4 | 2025-01-01 | 2026-03-22 | 446 | 2026-03-23 | 2026-05-17 | 56 |

---

# Partie 1 — Ablation de périmètre

Seul le périmètre d'entraînement change d'une variante à l'autre. Tout le reste —
hyperparamètres, graine, plis, variables, module de métriques — est
rigoureusement identique.

## Tableau de décision

Le critère n'est pas la moyenne des MAE, qu'un seul gros produit suffirait à
piloter : c'est le **nombre de produits servis qui égalent ou dépassent leur
meilleure baseline**.

| maille | perimetre | produits_entrainement | iterations_min | iterations_max | produits_servis | gagne_ou_egalise | mae_non_pondere | mae_pondere_volume | mase_non_pondere | gain_median_persistance | gain_median_moyenne_mobile |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 15min | produits_servis | 13 | 92 | 133 | 13 | 5 | 2.988 | 6.469 | 1.183 | -0.006 | 0.062 |
| 15min | tous_produits | 40 | 1 | 517 | 13 | 0 | 203.606 | 611.309 | 24.277 | -3.459 | -1.441 |
| 15min | tous_sauf_batch | 38 | 54 | 83 | 13 | 2 | 3.444 | 7.971 | 1.193 | -0.117 | 0.074 |
| heure | produits_servis | 5 | 117 | 168 | 5 | 5 | 0.659 | 0.743 | 1.317 | 0.182 | 0.060 |
| heure | tous_produits | 40 | 128 | 318 | 5 | 1 | 0.772 | 0.870 | 1.528 | 0.071 | -0.054 |
| heure | tous_sauf_batch | 38 | 75 | 132 | 5 | 0 | 1.387 | 1.458 | 2.555 | -0.658 | -0.879 |


## Le principe « les denses enseignent la forme » — confirmé ou infirmé ?

La consigne d'entraîner sur tous les produits reposait sur cette idée. Elle **ne
peut pas valoir à 15 minutes**, où le modèle ne sert que des produits déjà
denses : les produits creux qu'il traîne n'ont rien à lui apprendre. Elle devrait
valoir à l'heure, où le modèle sert des produits intermédiaires qui bénéficient
réellement de la forme apprise sur les denses.

Attente : `tous_produits` **gagne à l'heure et perd à 15 minutes**.


- **`15min`** — meilleure variante : `produits_servis` (5/13 produits au niveau de leur baseline, MAE non pondéré 2.988). `tous_produits` en obtient 0 pour un MAE de 203.606.

- **`heure`** — meilleure variante : `produits_servis` (5/5 produits au niveau de leur baseline, MAE non pondéré 0.659). `tous_produits` en obtient 1 pour un MAE de 0.772.


## ⚠️ Un quatrième défaut, qui confond les résultats ci-dessus

Le tableau de décision comporte une anomalie qui n'a aucun sens : à la maille
heure, `tous_sauf_batch` est **uniformément pire** que `tous_produits` sur les
cinq produits servis. Retirer deux produits de l'entraînement ne peut pas
dégrader le modèle sur cinq autres.

**Cause trouvée** : `entrainer` filtre le jeu d'**entraînement** selon le
périmètre, mais laisse au jeu de **validation** — celui qui pilote l'arrêt
anticipé — tous les produits. Le modèle est donc jugé, pour décider quand
s'arrêter, sur des produits qu'il n'a jamais appris. Sa perte de validation
plafonne tôt et l'arrêt se déclenche prématurément.

Diagnostic — même pli, même graine, même périmètre d'entraînement ; seul le
périmètre du jeu d'arrêt anticipé change :

| maille | perimetre | validation_filtree | iterations_moyennes | mae_produits_servis |
|---|---|---|---|---|
| 15min | tous_produits | 0 | 314.500 | 203.625 |
| 15min | tous_produits | 1 | 314.500 | 203.625 |
| 15min | tous_sauf_batch | 0 | 66.250 | 3.426 |
| 15min | tous_sauf_batch | 1 | 1 120.750 | 2.543 |
| 15min | produits_servis | 0 | 110.750 | 2.975 |
| 15min | produits_servis | 1 | 949.000 | 2.546 |
| heure | tous_produits | 0 | 224.000 | 0.772 |
| heure | tous_produits | 1 | 224.000 | 0.772 |
| heure | tous_sauf_batch | 0 | 103.000 | 1.387 |
| heure | tous_sauf_batch | 1 | 701.500 | 0.657 |
| heure | produits_servis | 0 | 143.000 | 0.659 |
| heure | produits_servis | 1 | 202.500 | 0.655 |

**L'effet est massif, aux deux mailles.** À 15 minutes, `tous_sauf_batch` passe
de 66 à **1 121 itérations** et son MAE de 3,43 à **2,54** ; à l'heure, de 103 à
701 itérations et de 1,387 à **0,657**. C'est une amélioration de **26 %** du MAE
obtenue **sans toucher un seul hyperparamètre**.

`tous_produits` n'est pas affecté : aucun produit n'y étant retiré, les deux
périmètres coïncident. Ses chiffres restent valides — et il reste battu partout.

### Ce que cela change à la lecture

Une fois l'arrêt anticipé rendu équitable, `tous_sauf_batch` et
`produits_servis` deviennent **indiscernables** :

| Maille | `tous_sauf_batch` | `produits_servis` | Écart |
|---|---:|---:|---:|
| `15min` | **2,5433** | 2,5462 | 0,1 % |
| `heure` | **0,6572** | 0,6548 | 0,4 % |

Autrement dit : **les 25 produits creux ne sont ni utiles ni nuisibles.** Tout le
tort venait du batch et de ce quatrième défaut. Le classement apparent de
`produits_servis` dans le tableau de décision était donc lui aussi, en partie, un
artefact.

> Le paramètre `filtrer_validation` a été ajouté à `entrainer`, **désactivé par
> défaut** pour que les chiffres de 6b restent reproductibles. Il n'est pas
> appliqué : c'est un arbitrage à valider.

## Détail par produit servi — les deux gains côte à côte

Le gain sur la **persistance** dit si le modèle apporte quelque chose
techniquement ; celui sur la **moyenne mobile 4 semaines** dit s'il remplace
utilement l'outil actuel. Le second ne se lit jamais seul.


### Maille `15min`

| périmètre | produit | MAE | ± écart-type | métrique | gain / persist. | gain / MM4s | verdict |
|---|---|---|---|---|---|---|---|
| produits_servis | CMI TO WALLET | 1.204 | 0.103 | 0.740 | 0.033 | -0.016 | perd |
| tous_produits | CMI TO WALLET | 1.300 | 0.741 | 0.798 | -0.045 | -0.098 | perd |
| tous_sauf_batch | CMI TO WALLET | 1.145 | 0.129 | 0.704 | 0.080 | 0.034 | perd |
| produits_servis | Micro Paiement - Paiement commerçant Emission | 0.714 | 0.145 | 1.065 | -5.003 | -2.879 | perd |
| tous_produits | Micro Paiement - Paiement commerçant Emission | 0.874 | 1.737 | 1.131 | -6.350 | -3.750 | perd |
| tous_sauf_batch | Micro Paiement - Paiement commerçant Emission | 0.701 | 0.190 | 1.036 | -4.896 | -2.810 | perd |
| produits_servis | Micro Paiement - Paiement commerçant Réception | 0.714 | 0.145 | 1.065 | -5.004 | -2.880 | perd |
| tous_produits | Micro Paiement - Paiement commerçant Réception | 0.874 | 1.737 | 1.131 | -6.350 | -3.750 | perd |
| tous_sauf_batch | Micro Paiement - Paiement commerçant Réception | 0.701 | 0.190 | 1.036 | -4.895 | -2.810 | perd |
| produits_servis | Paiment facture | 1.706 | 0.308 | 1.778 | 0.163 | 0.062 | égalise |
| tous_produits | Paiment facture | 1.903 | 0.401 | 2.075 | 0.067 | -0.046 | perd |
| tous_sauf_batch | Paiment facture | 1.685 | 0.315 | 1.757 | 0.174 | 0.074 | gagne |
| produits_servis | emission cash express | 0.837 | 0.147 | 2.034 | -0.475 | -0.603 | perd |
| tous_produits | emission cash express | 1.223 | 1.467 | 3.213 | -1.156 | -1.343 | perd |
| tous_sauf_batch | emission cash express | 0.816 | 0.095 | 1.991 | -0.437 | -0.563 | perd |
| produits_servis | mobile to mobile Réception Confrère | 1.381 | 0.221 | 1.193 | 0.034 | 0.039 | perd |
| tous_produits | mobile to mobile Réception Confrère | 1.568 | 1.009 | 1.418 | -0.097 | -0.091 | perd |
| tous_sauf_batch | mobile to mobile Réception Confrère | 1.339 | 0.242 | 1.160 | 0.063 | 0.069 | perd |
| produits_servis | mobile to mobile emission | 6.628 | 0.451 | 0.741 | 0.104 | 0.344 | gagne |
| tous_produits | mobile to mobile emission | 896.796 | 1 773.655 | 106.916 | -120.262 | -87.765 | perd |
| tous_sauf_batch | mobile to mobile emission | 8.257 | 0.637 | 0.925 | -0.117 | 0.183 | perd |
| produits_servis | mobile to mobile emission Confrère | 1.269 | 0.242 | 1.247 | -0.059 | 0.026 | perd |
| tous_produits | mobile to mobile emission Confrère | 1.648 | 1.046 | 1.681 | -0.376 | -0.266 | perd |
| tous_sauf_batch | mobile to mobile emission Confrère | 1.246 | 0.174 | 1.228 | -0.040 | 0.043 | perd |
| produits_servis | mobile to mobile réception | 6.628 | 0.451 | 0.741 | 0.104 | 0.344 | gagne |
| tous_produits | mobile to mobile réception | 896.796 | 1 773.656 | 106.916 | -120.265 | -87.763 | perd |
| tous_sauf_batch | mobile to mobile réception | 8.257 | 0.637 | 0.925 | -0.117 | 0.183 | perd |
| produits_servis | payement binga | 1.714 | 0.422 | 1.470 | 0.128 | 0.079 | égalise |
| tous_produits | payement binga | 2.038 | 0.549 | 1.807 | -0.037 | -0.096 | perd |
| tous_sauf_batch | payement binga | 1.702 | 0.439 | 1.460 | 0.134 | 0.085 | égalise |
| produits_servis | retrait | 7.060 | 1.008 | 0.145 | -0.006 | 0.820 | égalise |
| tous_produits | retrait | 695.341 | 1 371.321 | 14.125 | -98.100 | -16.727 | perd |
| tous_sauf_batch | retrait | 9.816 | 1.543 | 0.202 | -0.399 | 0.750 | perd |
| produits_servis | versement propre | 7.040 | 5.303 | 1.192 | -0.056 | 0.422 | perd |
| tous_produits | versement propre | 29.720 | 40.299 | 5.127 | -3.459 | -1.441 | perd |
| tous_sauf_batch | versement propre | 7.285 | 4.069 | 1.241 | -0.093 | 0.402 | perd |
| produits_servis | versement tiers | 1.954 | 1.615 | 1.967 | -0.393 | 0.272 | perd |
| tous_produits | versement tiers | 116.798 | 228.195 | 69.263 | -82.231 | -42.508 | perd |
| tous_sauf_batch | versement tiers | 1.819 | 1.411 | 1.841 | -0.297 | 0.322 | perd |

### Maille `heure`

| périmètre | produit | MAE | ± écart-type | métrique | gain / persist. | gain / MM4s | verdict |
|---|---|---|---|---|---|---|---|
| produits_servis | Alimentation carte Floussy Propre | 0.674 | 0.383 | 2.607 | 0.171 | 0.060 | gagne |
| tous_produits | Alimentation carte Floussy Propre | 0.751 | 0.460 | 2.822 | 0.076 | -0.047 | perd |
| tous_sauf_batch | Alimentation carte Floussy Propre | 1.349 | 0.646 | 4.326 | -0.658 | -0.879 | perd |
| produits_servis | Virement émis vers AWB | 0.760 | 0.194 | 0.960 | 0.188 | 0.060 | gagne |
| tous_produits | Virement émis vers AWB | 0.852 | 0.336 | 1.076 | 0.089 | -0.054 | perd |
| tous_sauf_batch | Virement émis vers AWB | 1.429 | 0.601 | 1.805 | -0.526 | -0.768 | perd |
| produits_servis | Virement émis vers un confrère | 0.813 | 0.048 | 0.892 | 0.182 | 0.109 | gagne |
| tous_produits | Virement émis vers un confrère | 0.924 | 0.110 | 1.010 | 0.071 | -0.013 | égalise |
| tous_sauf_batch | Virement émis vers un confrère | 1.455 | 0.490 | 1.587 | -0.464 | -0.595 | perd |
| produits_servis | distribution cash express | 0.474 | 0.097 | 1.009 | 0.159 | 0.050 | égalise |
| tous_produits | distribution cash express | 0.600 | 0.259 | 1.273 | -0.064 | -0.202 | perd |
| tous_sauf_batch | distribution cash express | 1.299 | 0.623 | 2.763 | -1.303 | -1.601 | perd |
| produits_servis | resiliation | 0.573 | 0.043 | 0.883 | 0.191 | 0.090 | gagne |
| tous_produits | resiliation | 0.731 | 0.195 | 1.120 | -0.032 | -0.160 | perd |
| tous_sauf_batch | resiliation | 1.403 | 0.549 | 2.155 | -0.980 | -1.228 | perd |

## Itérations retenues par pli


Un arrêt anticipé plus tardif signale un signal plus riche à apprendre : c'est un indicateur indirect de la qualité du périmètre.

| maille | perimetre | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| 15min | produits_servis | 133.000 | 92.000 | 104.000 | 114.000 |
| 15min | tous_produits | 1.000 | 394.000 | 346.000 | 517.000 |
| 15min | tous_sauf_batch | 69.000 | 59.000 | 54.000 | 83.000 |
| heure | produits_servis | 168.000 | 144.000 | 143.000 | 117.000 |
| heure | tous_produits | 215.000 | 235.000 | 318.000 | 128.000 |
| heure | tous_sauf_batch | 123.000 | 75.000 | 132.000 | 82.000 |


---

# Partie 2 — Le biais du modèle journalier

Le biais passe de +2,4 au pli 1 à −104, −129 et −123 aux plis 2 à 4. Un modèle
qui sous-estime systématiquement est inutilisable pour un objectif de
dimensionnement, quel que soit son MAE.

**Hypothèse testée : le modèle ne peut pas extrapoler.** Un modèle à base
d'arbres ne prédit jamais au-delà de la plage de valeurs vue à l'entraînement —
sa prédiction est une moyenne de feuilles, donc bornée par les valeurs observées.
Si le volume croît au fil de la période, un modèle entraîné sur les données
anciennes sous-estimera mécaniquement les périodes récentes, et d'autant plus que
la validation s'éloigne. Le profil observé en est la signature exacte.

## a) Décomposition du biais par produit et par pli

| produit | pli | mae | biais | volume_reel | n_evalues |
|---|---|---|---|---|---|
| Alimentation Détaillant réception | 1 | 16.510 | 16.510 | 42.000 | 56 |
| Alimentation Détaillant réception | 2 | 1.410 | 0.890 | 49.000 | 56 |
| Alimentation Détaillant réception | 3 | 0.820 | 0.240 | 36.000 | 56 |
| Alimentation Détaillant réception | 4 | 0.780 | -0.060 | 40.000 | 56 |
| Alimentation Détaillant réception Tiers | 1 | 16.410 | 16.410 | 0.000 | 56 |
| Alimentation Détaillant réception Tiers | 2 | 0.910 | 0.910 | 0.000 | 56 |
| Alimentation Détaillant réception Tiers | 3 | 0.330 | 0.330 | 0.000 | 56 |
| Alimentation Détaillant réception Tiers | 4 | 0.350 | 0.030 | 5.000 | 24 |
| Alimentation Détaillant émission | 1 | 16.510 | 16.510 | 42.000 | 56 |
| Alimentation Détaillant émission | 2 | 1.400 | 0.890 | 49.000 | 56 |
| Alimentation Détaillant émission | 3 | 0.810 | 0.220 | 36.000 | 56 |
| Alimentation Détaillant émission | 4 | 0.780 | -0.060 | 40.000 | 56 |
| Alimentation Détaillant émission Tiers | 1 | 16.410 | 16.410 | 0.000 | 56 |
| Alimentation Détaillant émission Tiers | 2 | 0.910 | 0.910 | 0.000 | 56 |
| Alimentation Détaillant émission Tiers | 3 | 0.330 | 0.330 | 0.000 | 56 |
| Alimentation Détaillant émission Tiers | 4 | 0.390 | 0.000 | 6.000 | 24 |
| Alimentation carte Floussy Tier | 1 | 16.330 | 16.330 | 7.000 | 56 |
| Alimentation carte Floussy Tier | 2 | 0.930 | 0.800 | 14.000 | 56 |
| Alimentation carte Floussy Tier | 3 | 0.930 | -0.010 | 45.000 | 56 |
| Alimentation carte Floussy Tier | 4 | 0.740 | 0.130 | 26.000 | 56 |
| Annulation cash express | 1 | 16.210 | 16.210 | 371.000 | 56 |
| Annulation cash express | 2 | 3.160 | 1.070 | 272.000 | 56 |
| Annulation cash express | 3 | 1.700 | 0.410 | 130.000 | 56 |
| Annulation cash express | 4 | 2.270 | 0.390 | 172.000 | 56 |
| CTM | 4 | 0.490 | 0.490 | 0.000 | 5 |
| Commerçant to commerçant emission | 1 | 16.380 | 16.380 | 2.000 | 56 |
| Commerçant to commerçant emission | 2 | 0.920 | 0.920 | 0.000 | 56 |
| Commerçant to commerçant emission | 3 | 0.330 | 0.330 | 0.000 | 56 |
| Commerçant to commerçant emission | 4 | 0.160 | 0.160 | 0.000 | 56 |
| Commerçant to commerçant réception | 1 | 16.380 | 16.380 | 2.000 | 56 |
| Commerçant to commerçant réception | 2 | 0.920 | 0.920 | 0.000 | 56 |
| Commerçant to commerçant réception | 3 | 0.330 | 0.330 | 0.000 | 56 |
| Commerçant to commerçant réception | 4 | 0.160 | 0.160 | 0.000 | 56 |
| Extourne | 1 | 27.390 | 13.400 | 498.000 | 56 |
| Extourne | 2 | 3.130 | 2.300 | 65.000 | 56 |
| Extourne | 3 | 13.490 | -4.130 | 784.000 | 56 |
| Extourne | 4 | 5.210 | 2.300 | 229.000 | 56 |
| MINTROUTE | 4 | 0.730 | -0.260 | 3.000 | 5 |
| Paiement Commerçant emission | 1 | 18.910 | 18.910 | 209.000 | 56 |
| Paiement Commerçant emission | 2 | 1.740 | 1.640 | 10.000 | 56 |
| Paiement Commerçant emission | 3 | 0.670 | 0.650 | 1.000 | 56 |
| Paiement Commerçant emission | 4 | 0.320 | 0.320 | 0.000 | 56 |
| Paiement Commerçant emission Confrère | 1 | 16.420 | 16.420 | 7.000 | 56 |
| Paiement Commerçant emission Confrère | 2 | 1.180 | 0.750 | 31.000 | 56 |
| Paiement Commerçant emission Confrère | 3 | 1.130 | -0.090 | 48.000 | 56 |
| Paiement Commerçant emission Confrère | 4 | 0.690 | 0.140 | 24.000 | 56 |
| Paiement Télecom | 1 | 16.570 | 16.570 | 13.000 | 56 |
| Paiement Télecom | 2 | 1.270 | 1.270 | 0.000 | 56 |
| Paiement Télecom | 3 | 0.510 | 0.510 | 0.000 | 56 |
| Paiement Télecom | 4 | 0.270 | 0.270 | 0.000 | 56 |
| Paiement Vignette | 1 | 16.410 | 16.410 | 0.000 | 56 |
| Paiement Vignette | 2 | 1.800 | -0.430 | 138.000 | 56 |
| Paiement Vignette | 3 | 1.910 | 0.100 | 105.000 | 56 |
| Paiement Vignette | 4 | 0.460 | 0.070 | 13.000 | 56 |
| Paiement commerçant réception | 1 | 18.890 | 18.890 | 209.000 | 56 |
| Paiement commerçant réception | 2 | 1.730 | 1.630 | 10.000 | 56 |
| Paiement commerçant réception | 3 | 0.660 | 0.640 | 1.000 | 56 |
| Paiement commerçant réception | 4 | 0.310 | 0.310 | 0.000 | 56 |
| Paiement commerçant réception Confrère | 1 | 16.390 | 16.390 | 4.000 | 56 |
| Paiement commerçant réception Confrère | 2 | 0.920 | 0.920 | 0.000 | 56 |
| Paiement commerçant réception Confrère | 3 | 0.390 | 0.260 | 6.000 | 56 |
| Paiement commerçant réception Confrère | 4 | 0.260 | 0.140 | 5.000 | 56 |
| Prélèvement CNSS | 1 | 24.760 | 14.120 | 332.000 | 56 |
| Prélèvement CNSS | 2 | 11.200 | -2.100 | 388.000 | 56 |
| Prélèvement CNSS | 3 | 11.870 | -3.330 | 446.000 | 56 |
| Prélèvement CNSS | 4 | 8.630 | 0.210 | 244.000 | 56 |
| Retour Cash Express | 1 | 16.410 | 16.410 | 47.000 | 56 |
| Retour Cash Express | 2 | 1.210 | 0.850 | 49.000 | 56 |
| Retour Cash Express | 3 | 0.890 | 0.170 | 47.000 | 56 |
| Retour Cash Express | 4 | 0.930 | -0.040 | 54.000 | 56 |
| Retrait Détaillant réception | 1 | 16.280 | 16.280 | 19.000 | 56 |
| Retrait Détaillant réception | 2 | 1.090 | 0.810 | 34.000 | 56 |
| Retrait Détaillant réception | 3 | 0.690 | 0.210 | 25.000 | 56 |
| Retrait Détaillant réception | 4 | 0.700 | -0.010 | 28.000 | 56 |
| Retrait Détaillant émission | 1 | 16.280 | 16.280 | 19.000 | 56 |
| Retrait Détaillant émission | 2 | 1.100 | 0.810 | 34.000 | 56 |
| Retrait Détaillant émission | 3 | 0.690 | 0.210 | 25.000 | 56 |
| Retrait Détaillant émission | 4 | 0.710 | -0.000 | 28.000 | 56 |
| Réception de Regul | 1 | 16.410 | 16.410 | 0.000 | 56 |
| Réception de Regul | 2 | 0.800 | 0.760 | 2.000 | 23 |
| Transfert Wafacash | 1 | 16.420 | 16.420 | 0.000 | 56 |
| Transfert Wafacash | 2 | 0.910 | 0.890 | 2.000 | 56 |
| Transfert Wafacash | 3 | 0.330 | 0.330 | 0.000 | 56 |
| Transfert Wafacash | 4 | 0.170 | 0.170 | 0.000 | 56 |
| Virement reçu | 1 | 4 138.990 | -291.240 | 172 721.000 | 56 |
| Virement reçu | 2 | 3 940.210 | -2 311.360 | 231 495.000 | 56 |
| Virement reçu | 3 | 3 468.920 | -2 712.980 | 221 085.000 | 56 |
| Virement reçu | 4 | 4 057.890 | -2 835.700 | 255 395.000 | 56 |

## b) Test d'extrapolation — le plus décisif

Pour chaque produit servi et chaque pli : le **maximum de la cible dans
l'entraînement**, comparé aux valeurs de validation. Les lignes qui le dépassent
sont **structurellement hors d'atteinte** du modèle.

| produit | pli | max_entrainement | max_validation | lignes_validation | lignes_hors_atteinte | part_hors_atteinte_pct | volume_hors_atteinte_pct |
|---|---|---|---|---|---|---|---|
| Alimentation Détaillant réception | 1 | 17.000 | 8.000 | 56 | 0 | 0.000 | 0.000 |
| Alimentation Détaillant réception Tiers | 1 | 2.000 | 0.000 | 56 | 0 | 0.000 | 0.000 |
| Alimentation Détaillant émission | 1 | 17.000 | 8.000 | 56 | 0 | 0.000 | 0.000 |
| Alimentation Détaillant émission Tiers | 1 | 2.000 | 0.000 | 56 | 0 | 0.000 | 0.000 |
| Alimentation carte Floussy Tier | 1 | 3.000 | 1.000 | 56 | 0 | 0.000 | 0.000 |
| Annulation cash express | 1 | 15.000 | 20.000 | 56 | 3 | 5.360 | 14.820 |
| Commerçant to commerçant emission | 1 | 0.000 | 1.000 | 56 | 2 | 3.570 | 100.000 |
| Commerçant to commerçant réception | 1 | 0.000 | 1.000 | 56 | 2 | 3.570 | 100.000 |
| Extourne | 1 | 219.000 | 410.000 | 56 | 1 | 1.790 | 82.330 |
| Paiement Commerçant emission | 1 | 37.000 | 29.000 | 56 | 0 | 0.000 | 0.000 |
| Paiement Commerçant emission Confrère | 1 | 2.000 | 5.000 | 56 | 1 | 1.790 | 71.430 |
| Paiement Télecom | 1 | 16.000 | 1.000 | 56 | 0 | 0.000 | 0.000 |
| Paiement Vignette | 1 | 9.000 | 0.000 | 56 | 0 | 0.000 | 0.000 |
| Paiement commerçant réception | 1 | 37.000 | 29.000 | 56 | 0 | 0.000 | 0.000 |
| Paiement commerçant réception Confrère | 1 | 2.000 | 1.000 | 56 | 0 | 0.000 | 0.000 |
| Prélèvement CNSS | 1 | 118.000 | 198.000 | 56 | 2 | 3.570 | 100.000 |
| Retour Cash Express | 1 | 3.000 | 5.000 | 56 | 3 | 5.360 | 27.660 |
| Retrait Détaillant réception | 1 | 3.000 | 2.000 | 56 | 0 | 0.000 | 0.000 |
| Retrait Détaillant émission | 1 | 3.000 | 2.000 | 56 | 0 | 0.000 | 0.000 |
| Réception de Regul | 1 | 1.000 | 0.000 | 56 | 0 | 0.000 | 0.000 |
| Transfert Wafacash | 1 | 1.000 | 0.000 | 56 | 0 | 0.000 | 0.000 |
| Virement reçu | 1 | 100 712.000 | 95 806.000 | 56 | 0 | 0.000 | 0.000 |
| Alimentation Détaillant réception | 2 | 17.000 | 5.000 | 56 | 0 | 0.000 | 0.000 |
| Alimentation Détaillant réception Tiers | 2 | 2.000 | 0.000 | 56 | 0 | 0.000 | 0.000 |
| Alimentation Détaillant émission | 2 | 17.000 | 5.000 | 56 | 0 | 0.000 | 0.000 |
| Alimentation Détaillant émission Tiers | 2 | 2.000 | 0.000 | 56 | 0 | 0.000 | 0.000 |
| Alimentation carte Floussy Tier | 2 | 3.000 | 2.000 | 56 | 0 | 0.000 | 0.000 |
| Annulation cash express | 2 | 20.000 | 15.000 | 56 | 0 | 0.000 | 0.000 |
| Commerçant to commerçant emission | 2 | 1.000 | 0.000 | 56 | 0 | 0.000 | 0.000 |
| Commerçant to commerçant réception | 2 | 1.000 | 0.000 | 56 | 0 | 0.000 | 0.000 |
| Extourne | 2 | 410.000 | 15.000 | 56 | 0 | 0.000 | 0.000 |
| Paiement Commerçant emission | 2 | 37.000 | 4.000 | 56 | 0 | 0.000 | 0.000 |
| Paiement Commerçant emission Confrère | 2 | 5.000 | 6.000 | 56 | 1 | 1.790 | 19.350 |
| Paiement Télecom | 2 | 16.000 | 0.000 | 56 | 0 | 0.000 | 0.000 |
| Paiement Vignette | 2 | 9.000 | 18.000 | 56 | 3 | 5.360 | 36.960 |
| Paiement commerçant réception | 2 | 37.000 | 4.000 | 56 | 0 | 0.000 | 0.000 |
| Paiement commerçant réception Confrère | 2 | 2.000 | 0.000 | 56 | 0 | 0.000 | 0.000 |
| Prélèvement CNSS | 2 | 198.000 | 210.000 | 56 | 1 | 1.790 | 54.120 |
| Retour Cash Express | 2 | 5.000 | 4.000 | 56 | 0 | 0.000 | 0.000 |
| Retrait Détaillant réception | 2 | 3.000 | 6.000 | 56 | 2 | 3.570 | 29.410 |
| Retrait Détaillant émission | 2 | 3.000 | 6.000 | 56 | 2 | 3.570 | 29.410 |
| Réception de Regul | 2 | 1.000 | 1.000 | 23 | 0 | 0.000 | 0.000 |
| Transfert Wafacash | 2 | 1.000 | 1.000 | 56 | 0 | 0.000 | 0.000 |
| Virement reçu | 2 | 100 712.000 | 98 263.000 | 56 | 0 | 0.000 | 0.000 |
| Alimentation Détaillant réception | 3 | 17.000 | 3.000 | 56 | 0 | 0.000 | 0.000 |
| Alimentation Détaillant réception Tiers | 3 | 2.000 | 0.000 | 56 | 0 | 0.000 | 0.000 |
| Alimentation Détaillant émission | 3 | 17.000 | 3.000 | 56 | 0 | 0.000 | 0.000 |
| Alimentation Détaillant émission Tiers | 3 | 2.000 | 0.000 | 56 | 0 | 0.000 | 0.000 |
| Alimentation carte Floussy Tier | 3 | 3.000 | 4.000 | 56 | 1 | 1.790 | 8.890 |
| Annulation cash express | 3 | 20.000 | 8.000 | 56 | 0 | 0.000 | 0.000 |
| Commerçant to commerçant emission | 3 | 1.000 | 0.000 | 56 | 0 | 0.000 | 0.000 |
| Commerçant to commerçant réception | 3 | 1.000 | 0.000 | 56 | 0 | 0.000 | 0.000 |
| Extourne | 3 | 410.000 | 153.000 | 56 | 0 | 0.000 | 0.000 |
| Paiement Commerçant emission | 3 | 37.000 | 1.000 | 56 | 0 | 0.000 | 0.000 |
| Paiement Commerçant emission Confrère | 3 | 6.000 | 13.000 | 56 | 1 | 1.790 | 27.080 |
| Paiement Télecom | 3 | 16.000 | 0.000 | 56 | 0 | 0.000 | 0.000 |
| Paiement Vignette | 3 | 18.000 | 26.000 | 56 | 1 | 1.790 | 24.760 |
| Paiement commerçant réception | 3 | 37.000 | 1.000 | 56 | 0 | 0.000 | 0.000 |
| Paiement commerçant réception Confrère | 3 | 2.000 | 1.000 | 56 | 0 | 0.000 | 0.000 |
| Prélèvement CNSS | 3 | 210.000 | 224.000 | 56 | 2 | 3.570 | 100.000 |
| Retour Cash Express | 3 | 5.000 | 4.000 | 56 | 0 | 0.000 | 0.000 |
| Retrait Détaillant réception | 3 | 6.000 | 6.000 | 56 | 0 | 0.000 | 0.000 |
| Retrait Détaillant émission | 3 | 6.000 | 6.000 | 56 | 0 | 0.000 | 0.000 |
| Transfert Wafacash | 3 | 1.000 | 0.000 | 56 | 0 | 0.000 | 0.000 |
| Virement reçu | 3 | 100 712.000 | 97 899.000 | 56 | 0 | 0.000 | 0.000 |
| Alimentation Détaillant réception | 4 | 17.000 | 4.000 | 56 | 0 | 0.000 | 0.000 |
| Alimentation Détaillant réception Tiers | 4 | 2.000 | 1.000 | 24 | 0 | 0.000 | 0.000 |
| Alimentation Détaillant émission | 4 | 17.000 | 4.000 | 56 | 0 | 0.000 | 0.000 |
| Alimentation Détaillant émission Tiers | 4 | 2.000 | 1.000 | 24 | 0 | 0.000 | 0.000 |
| Alimentation carte Floussy Tier | 4 | 4.000 | 3.000 | 56 | 0 | 0.000 | 0.000 |
| Annulation cash express | 4 | 20.000 | 14.000 | 56 | 0 | 0.000 | 0.000 |
| Commerçant to commerçant emission | 4 | 1.000 | 0.000 | 56 | 0 | 0.000 | 0.000 |
| Commerçant to commerçant réception | 4 | 1.000 | 0.000 | 56 | 0 | 0.000 | 0.000 |
| Extourne | 4 | 410.000 | 24.000 | 56 | 0 | 0.000 | 0.000 |
| Paiement Commerçant emission | 4 | 37.000 | 0.000 | 56 | 0 | 0.000 | 0.000 |
| Paiement Commerçant emission Confrère | 4 | 13.000 | 4.000 | 56 | 0 | 0.000 | 0.000 |
| Paiement Télecom | 4 | 16.000 | 0.000 | 56 | 0 | 0.000 | 0.000 |
| Paiement Vignette | 4 | 26.000 | 4.000 | 56 | 0 | 0.000 | 0.000 |
| Paiement commerçant réception | 4 | 37.000 | 0.000 | 56 | 0 | 0.000 | 0.000 |
| Paiement commerçant réception Confrère | 4 | 2.000 | 1.000 | 56 | 0 | 0.000 | 0.000 |
| Prélèvement CNSS | 4 | 224.000 | 244.000 | 56 | 1 | 1.790 | 100.000 |
| Retour Cash Express | 4 | 5.000 | 4.000 | 56 | 0 | 0.000 | 0.000 |
| Retrait Détaillant réception | 4 | 6.000 | 7.000 | 56 | 1 | 1.790 | 25.000 |
| Retrait Détaillant émission | 4 | 6.000 | 7.000 | 56 | 1 | 1.790 | 25.000 |
| Transfert Wafacash | 4 | 1.000 | 0.000 | 56 | 0 | 0.000 | 0.000 |
| Virement reçu | 4 | 100 712.000 | 108 155.000 | 56 | 1 | 1.790 | 42.350 |

**20 couples (produit, pli) sur 86** comportent des
lignes hors d'atteinte, mais la part moyenne **décroît** du pli 1 au pli 4
(1,14 % → 0,34 %) alors que le biais, lui, **croît** en valeur absolue
(−291 → −2 836).

> ### ❌ L'hypothèse d'extrapolation est réfutée
>
> La signature ne correspond pas. Si le modèle butait sur son plafond
> d'apprentissage, la part de lignes hors d'atteinte devrait augmenter avec
> l'éloignement de la validation. Elle diminue.

## c) Tendance du volume journalier

Régression robuste de Theil-Sen — qui résiste aux pics — et rapport entre la
moyenne des trois derniers mois et celle des trois premiers.

| produit | pente_theil_sen_par_jour | pente_pct_par_mois | moyenne_3_premiers_mois | moyenne_3_derniers_mois | rapport_fin_sur_debut |
|---|---|---|---|---|---|
| Paiement Commerçant emission Confrère | -0.000 | -0.000 | 0.044 | 0.578 | 13.000 |
| Extourne | -0.000 | -0.000 | 2.856 | 11.078 | 3.879 |
| Retrait Détaillant émission | -0.000 | -0.000 | 0.122 | 0.422 | 3.455 |
| Retrait Détaillant réception | -0.000 | -0.000 | 0.122 | 0.422 | 3.455 |
| Retour Cash Express | -0.000 | -0.000 | 0.278 | 0.878 | 3.160 |
| Prélèvement CNSS | -0.000 | -0.000 | 2.722 | 7.667 | 2.816 |
| Alimentation Détaillant réception | -0.000 | -0.000 | 0.267 | 0.733 | 2.750 |
| Alimentation Détaillant émission | -0.000 | -0.000 | 0.267 | 0.733 | 2.750 |
| Alimentation Détaillant émission Tiers | -0.000 | -0.000 | 0.056 | 0.067 | 1.200 |
| Virement reçu | -0.000 | -0.000 | 3 751.678 | 4 101.167 | 1.093 |
| Annulation cash express | 0.003 | 3.071 | 2.467 | 2.689 | 1.090 |
| Alimentation Détaillant réception Tiers | -0.000 | -0.000 | 0.056 | 0.056 | 1.000 |
| Réception de Regul | -0.000 | -0.000 | 0.022 | 0.022 | 1.000 |
| Paiement commerçant réception Confrère | -0.000 | -0.000 | 0.122 | 0.089 | 0.727 |
| Paiement Vignette | -0.000 | -0.000 | 0.500 | 0.189 | 0.378 |
| Paiement commerçant réception | -0.023 | -7.534 | 9.233 | 0.000 | 0.000 |
| Paiement Télecom | -0.005 | -2.624 | 5.744 | 0.000 | 0.000 |
| Paiement Commerçant emission | -0.023 | -7.534 | 9.233 | 0.000 | 0.000 |
| Transfert Wafacash | -0.000 | -0.000 | 0.022 | 0.000 | 0.000 |
| Alimentation carte Floussy Tier | -0.000 | — | 0.000 | 0.567 | — |
| Commerçant to commerçant emission | -0.000 | — | 0.000 | 0.000 | — |
| Commerçant to commerçant réception | -0.000 | — | 0.000 | 0.000 | — |

## d) Inventaire des variables relatives

Une variable **sans échelle** — un ratio du type `lag_1` divisé par une moyenne
glissante — reste valable quand le niveau monte, là où un seuil absolu devient
obsolète. C'est le remède naturel au problème d'extrapolation.

- **Ratios explicites trouvés** : **aucun**
- **Variables partageant l'échelle de la cible** (6) :
`ect_14`, `ect_7`, `lag_1`, `lag_14`, `lag_7`, `moy_7`
- **Variables bornées ou sans échelle** (26) :
`derniere_semaine_ramadan`, `distance_aid_adha`, `distance_aid_fitr`, `est_aid_adha`, `est_aid_fitr`, `est_dimanche`, `est_ferie`, `est_lendemain_ferie`, `est_ramadan`, `est_veille_ferie`, `est_veille_pont`, `est_weekend`, `ferie_effet_fort`, `ferie_effet_modere`, `ferie_effet_nul`, `jour_de_ramadan`, `jour_du_mois`, `jour_semaine`, `jour_semaine_cos`, `jour_semaine_sin`, `jours_avant_fin_mois`, `jours_depuis_bascule`, `jours_depuis_debut_mois`, `mois`, `moy_14`, `part_de_ramadan`

Les variables bornées sont toutes **calendaires ou temporelles** : elles ne
portent aucune information de niveau. **Aucune variable relative de niveau n'a
été construite à l'étape 5** — tous les décalages et toutes les fenêtres
glissantes sont en valeur absolue.

## ✅ La vraie cause : un seul produit

Le biais annoncé en 6b — **−104 à −129** — était une **moyenne sur les
22 produits servis**. Décomposé, il est porté par `Virement reçu` et par lui
seul :

| Pli | Biais total | Biais **sans** `Virement reçu` | Biais de `Virement reçu` |
|---|---:|---:|---:|
| 1 | +52,8 | +344,1 | −291,2 |
| 2 | −2 294,0 | +17,4 | −2 311,4 |
| 3 | −2 715,3 | −2,3 | −2 713,0 |
| 4 | −2 830,8 | +4,9 | −2 835,7 |

**Sans le batch, le modèle journalier est essentiellement non biaisé.** Il ne
sous-estime pas systématiquement : il ne sait pas prédire un seul produit, et
la moyenne le fait passer pour un défaut général.

Ce produit est celui dont la session 6a avait montré que **sept jours sur 224
portent 78,8 % du volume**, tous en début ou fin de mois. Un modèle global sous
perte de Poisson ne peut faire mieux, sur une telle série, que prédire un niveau
proche de la médiane — d'où un biais négatif énorme les jours de pic. Son MAE de
3 901 pour un volume journalier moyen de 3 800 dit la même chose autrement : le
modèle ne le prédit quasiment pas.

## Remèdes, par ordre de pertinence

1. **Un traitement dédié au batch** — c'est le remède qui vise la cause. Le
   volume mensuel de `Virement reçu` est un phénomène de règlement, pas une
   demande client répartie : il relève d'un modèle propre, ou d'une règle
   calendaire (jour ouvré de début/fin de mois), pas d'un modèle global partagé
   avec 21 autres produits.
2. **Des variables de position dans le mois pour ce produit** — `jour_du_mois` et
   `jours_avant_fin_mois` existent déjà à l'étape 5, mais le modèle global ne
   peut pas leur donner un poids spécifique à un seul produit sans profondeur
   d'arbre suffisante. À tester avec la capacité, à l'étape 8.
3. **La pondération** — elle réduirait l'influence du batch sur la perte, donc
   sur les autres produits. Mais elle ne l'aiderait pas lui, et le problème est
   qu'il est mal prédit, pas qu'il gêne les autres : au jour, les 21 autres
   produits sont déjà non biaisés.
4. **Les variables relatives** (ratios) — utiles en soi contre l'obsolescence des
   seuils absolus, mais **hors sujet ici** : l'hypothèse d'extrapolation qui les
   motivait est réfutée. À garder pour l'étape 5 bis si le besoin réapparaît.



---

# Partie 3 — L'indicateur `historique_suffisant`

**Les plis ne sont pas décalés.** Compromettre tout le dispositif de validation
pour deux séries sans historique serait un très mauvais échange. Ces produits
sont traités comme les produits éteints : par un **constat calculé**, pas un
arbitrage produit par produit.

## Le critère

> Un produit a un historique suffisant si, dans **au moins un pli
> d'entraînement**, il compte au moins **un cycle hebdomadaire complet** de
> lignes utilisables — cible connue.

Le cycle hebdomadaire n'est pas choisi au hasard : c'est la période saisonnière
de référence du projet (`metriques.periode_saisonniere`), celle qui sert de
dénominateur au MASE et de base à la moyenne mobile 4 semaines. En deçà,
**aucune des cinq références d'évaluation n'est définie non plus** — le produit
n'est pas seulement difficile à modéliser, il est hors du dispositif.

Seuils : `15min` = 672 periodes, `heure` = 168 periodes, `jour` = 7 periodes.

## Produits sans historique suffisant, à la maille qui les sert

| produit | maille | minimum_requis | lignes_max_sur_les_plis | plis_suffisants |
|---|---|---|---|---|
| CTM | jour | 7 | 0 | 0 |
| MINTROUTE | jour | 7 | 0 | 0 |

> ⚠️ **Ces produits ne sont pas perdus.** `historique_suffisant = False` qualifie
> une situation de **validation**, pas une exclusion définitive. Le modèle final,
> réentraîné sur les 503 jours de développement, disposera d'environ trois
> semaines d'historique pour eux : ils seront évaluables au test, faiblement.
> Ils restent dans le panel et dans le rapport, dans leur bloc dédié, avec la
> raison chiffrée.

## Le critère appliqué aux 46 produits, aux trois mailles

Y compris les mailles qui ne servent pas le produit — pour vérifier que le
critère n'en attrape pas d'autres que les deux attendus.

| maille | produits | sans_historique |
|---|---|---|
| 15min | 42 | 2 |
| heure | 44 | 4 |
| jour | 42 | 2 |

---

## Reproductibilité

```bash
python -m src.models.run_ablation
```

Exports : `data/processed/ablation_6c_*.csv`. Non versionnés.
