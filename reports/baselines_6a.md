# Étape 6a — Le socle d'évaluation : la barre à franchir

**Stage PFA Wafacash Maroc — prévision de l'activité MyWafacash multi-produits**

Aucun modèle n'est entraîné ici. Cette session construit le découpage, les
métriques et les cinq baselines, et mesure **la barre que l'étape 6b devra
franchir**.

> **Le jeu de test n'a pas été ouvert.** Tout ce qui suit est mesuré sur les
> quatre plis de validation de la période de développement, derrière le garde-fou
> de `charger_test()`.

## Protocole

| Paramètre | Valeur |
|---|---|
| Test scellé | 2026-05-18 → 2026-07-27 (jamais ouvert) |
| Plis de validation | 4 × 56 jours |
| Stratégie | `fenetre_extensible` |
| Métrique principale | `mase`, bascule sur `deviance_poisson` |
| Référence métier | `moyenne_mobile_4s` |
| Occurrence masquée | `moyenne_sur_disponibles` |
| Runs MLflow | 15 |

### Les quatre plis

Les bornes sont des **dates**, donc identiques aux trois mailles — seule la
traduction en lignes change.

| pli | debut_entrainement | fin_entrainement | jours_entrainement | debut_validation | fin_validation | jours_validation |
|---|---|---|---|---|---|---|
| 1 | 2025-01-15 | 2025-10-05 | 264 | 2025-10-06 | 2025-11-30 | 56 |
| 2 | 2025-01-15 | 2025-11-30 | 320 | 2025-12-01 | 2026-01-25 | 56 |
| 3 | 2025-01-15 | 2026-01-25 | 376 | 2026-01-26 | 2026-03-22 | 56 |
| 4 | 2025-01-15 | 2026-03-22 | 432 | 2026-03-23 | 2026-05-17 | 56 |

Les **fenêtres de validation sont rigoureusement identiques aux trois mailles** :
elles sont ancrées sur la fin de la période de développement. Seule la date de
début d'entraînement varie — chaque maille démarre à sa première date
disponible, la montée en charge des décalages ne coûtant pas le même nombre de
jours à 15 minutes (14 j) et à l'heure (7 j). Le tableau ci-dessus est celui de
la maille `15min`.

Aucun intervalle n'est ménagé entre entraînement et validation : l'horizon étant
t+1, la période qui précède celle qu'on prédit est légitimement connue.

> **Alignement des décalages.** Le jeu de variables n'est pas une grille
> complète : la troncature de montée en charge de l'étape 5 retire toute ligne
> dont le décalage le plus long tombe sur un créneau masqué, ce qui perce
> **5 418 trous** à la maille 15 minutes. Toutes les baselines saisonnières sont
> donc alignées **par horodatage** et non par position. Un `shift(672)` sur un
> index troué glisse silencieusement — avant correction, il rendait le naïf
> saisonnier moins bon que le prédicteur zéro sur `mobile to mobile`, un
> artefact et non un résultat.

---

## a) Tableau détaillé — par produit, à sa propre maille

Une ligne par (produit, baseline), moyennée sur les quatre plis. **Seuls les
produits évalués à leur maille d'affectation figurent ici** ; les trois mailles
complètes sont dans `data/processed/baselines_6a_detail.csv`.

`part masquée` est la part de créneaux exclus du calcul d'erreur — jamais
comptés comme des zéros.


### Maille `15min` — 13 produits

| produit | baseline | MAE | RMSE | métrique | valeur | biais | part masquée % |
|---|---|---|---|---|---|---|---|
| retrait | lissage_exponentiel | 7.147 | 21.864 | mase | 0.147 | -0.000 | 0.205 |
| retrait | moyenne_mobile_4s | 39.225 | 95.681 | mase | 0.808 | 0.218 | 0.205 |
| retrait | naif_saisonnier | 49.610 | 133.357 | mase | 1.022 | 2.602 | 0.205 |
| retrait | persistance | 7.017 | 21.512 | mase | 0.145 | 0.003 | 0.205 |
| retrait | zero | 40.362 | 113.061 | mase | 0.831 | -40.362 | 0.205 |
| mobile to mobile réception | lissage_exponentiel | 7.023 | 11.770 | mase | 0.785 | -0.000 | 1.446 |
| mobile to mobile réception | moyenne_mobile_4s | 10.103 | 16.500 | mase | 1.127 | -0.552 | 1.446 |
| mobile to mobile réception | naif_saisonnier | 11.163 | 18.324 | mase | 1.247 | -0.076 | 1.446 |
| mobile to mobile réception | persistance | 7.395 | 12.167 | mase | 0.827 | 0.025 | 1.446 |
| mobile to mobile réception | zero | 30.994 | 42.850 | mase | 3.470 | -30.994 | 1.446 |
| mobile to mobile emission | lissage_exponentiel | 7.023 | 11.770 | mase | 0.785 | -0.000 | 1.446 |
| mobile to mobile emission | moyenne_mobile_4s | 10.103 | 16.500 | mase | 1.127 | -0.552 | 1.446 |
| mobile to mobile emission | naif_saisonnier | 11.162 | 18.323 | mase | 1.247 | -0.076 | 1.446 |
| mobile to mobile emission | persistance | 7.396 | 12.167 | mase | 0.827 | 0.025 | 1.446 |
| mobile to mobile emission | zero | 30.994 | 42.850 | mase | 3.470 | -30.994 | 1.446 |
| versement propre | lissage_exponentiel | 6.685 | 24.266 | mase | 1.127 | -0.000 | 0.135 |
| versement propre | moyenne_mobile_4s | 12.173 | 35.732 | mase | 1.991 | -0.027 | 0.135 |
| versement propre | naif_saisonnier | 12.184 | 44.492 | mase | 2.045 | 0.026 | 0.135 |
| versement propre | persistance | 6.665 | 25.193 | mase | 1.127 | 0.007 | 0.135 |
| versement propre | zero | 23.334 | 47.415 | mase | 3.934 | -23.334 | 0.135 |
| Paiment facture | lissage_exponentiel | 1.731 | 2.332 | mase | 1.802 | -0.001 | 0.135 |
| Paiment facture | moyenne_mobile_4s | 1.820 | 2.518 | mase | 1.888 | -0.204 | 0.135 |
| Paiment facture | naif_saisonnier | 2.211 | 3.105 | mase | 2.296 | -0.071 | 0.135 |
| Paiment facture | persistance | 2.039 | 2.854 | mase | 2.125 | 0.000 | 0.135 |
| Paiment facture | zero | 3.550 | 4.693 | mase | 3.617 | -3.550 | 0.135 |
| payement binga | lissage_exponentiel | 1.720 | 2.497 | mase | 1.473 | -0.001 | 0.135 |
| payement binga | moyenne_mobile_4s | 1.860 | 2.801 | mase | 1.581 | -0.273 | 0.135 |
| payement binga | naif_saisonnier | 2.224 | 3.381 | mase | 1.891 | -0.097 | 0.135 |
| payement binga | persistance | 1.965 | 2.923 | mase | 1.683 | 0.001 | 0.135 |
| payement binga | zero | 3.310 | 4.878 | mase | 2.778 | -3.310 | 0.135 |
| versement tiers | lissage_exponentiel | 1.404 | 6.194 | mase | 1.418 | -0.000 | 0.135 |
| versement tiers | moyenne_mobile_4s | 2.684 | 10.000 | mase | 2.569 | 0.030 | 0.135 |
| versement tiers | naif_saisonnier | 2.599 | 12.539 | mase | 2.599 | 0.015 | 0.135 |
| versement tiers | persistance | 1.403 | 6.474 | mase | 1.410 | 0.000 | 0.135 |
| versement tiers | zero | 2.427 | 8.354 | mase | 2.480 | -2.427 | 0.135 |
| mobile to mobile Réception Confrère | lissage_exponentiel | 1.263 | 1.945 | mase | 1.104 | -0.000 | 0.135 |
| mobile to mobile Réception Confrère | moyenne_mobile_4s | 1.438 | 2.254 | mase | 1.257 | 0.106 | 0.135 |
| mobile to mobile Réception Confrère | naif_saisonnier | 1.659 | 2.719 | mase | 1.447 | 0.047 | 0.135 |
| mobile to mobile Réception Confrère | persistance | 1.429 | 2.329 | mase | 1.244 | -0.000 | 0.135 |
| mobile to mobile Réception Confrère | zero | 2.115 | 3.400 | mase | 1.851 | -2.115 | 0.135 |
| CMI TO WALLET | lissage_exponentiel | 1.051 | 1.447 | mase | 0.647 | 0.000 | 0.135 |
| CMI TO WALLET | moyenne_mobile_4s | 1.185 | 1.643 | mase | 0.728 | 0.078 | 0.135 |
| CMI TO WALLET | naif_saisonnier | 1.389 | 2.023 | mase | 0.854 | 0.058 | 0.135 |
| CMI TO WALLET | persistance | 1.244 | 1.838 | mase | 0.766 | 0.000 | 0.135 |
| CMI TO WALLET | zero | 1.600 | 2.380 | mase | 0.984 | -1.600 | 0.135 |
| mobile to mobile emission Confrère | lissage_exponentiel | 1.064 | 1.752 | mase | 1.042 | -0.000 | 0.135 |
| mobile to mobile emission Confrère | moyenne_mobile_4s | 1.303 | 2.164 | mase | 1.280 | -0.085 | 0.135 |
| mobile to mobile emission Confrère | naif_saisonnier | 1.537 | 2.677 | mase | 1.508 | -0.039 | 0.135 |
| mobile to mobile emission Confrère | persistance | 1.198 | 2.046 | mase | 1.174 | -0.000 | 0.135 |
| mobile to mobile emission Confrère | zero | 1.568 | 2.847 | mase | 1.530 | -1.568 | 0.135 |
| emission cash express | lissage_exponentiel | 0.523 | 0.801 | mase | 1.280 | -0.000 | 0.135 |
| emission cash express | moyenne_mobile_4s | 0.522 | 0.844 | mase | 1.275 | -0.016 | 0.135 |
| emission cash express | naif_saisonnier | 0.587 | 1.056 | mase | 1.435 | -0.003 | 0.135 |
| emission cash express | persistance | 0.567 | 1.029 | mase | 1.388 | -0.000 | 0.135 |
| emission cash express | zero | 0.487 | 1.007 | mase | 1.189 | -0.487 | 0.135 |
| Micro Paiement - Paiement commerçant Emission | lissage_exponentiel | 0.104 | 0.251 | mase | 0.135 | 0.000 | 0.135 |
| Micro Paiement - Paiement commerçant Emission | moyenne_mobile_4s | 0.184 | 0.343 | mase | 0.238 | 0.087 | 0.135 |
| Micro Paiement - Paiement commerçant Emission | naif_saisonnier | 0.154 | 0.373 | mase | 0.199 | 0.037 | 0.135 |
| Micro Paiement - Paiement commerçant Emission | persistance | 0.119 | 0.309 | mase | 0.154 | 0.000 | 0.135 |
| Micro Paiement - Paiement commerçant Emission | zero | 0.137 | 0.369 | mase | 0.177 | -0.137 | 0.135 |
| Micro Paiement - Paiement commerçant Réception | lissage_exponentiel | 0.104 | 0.251 | mase | 0.135 | 0.000 | 0.135 |
| Micro Paiement - Paiement commerçant Réception | moyenne_mobile_4s | 0.184 | 0.343 | mase | 0.238 | 0.087 | 0.135 |
| Micro Paiement - Paiement commerçant Réception | naif_saisonnier | 0.154 | 0.373 | mase | 0.199 | 0.037 | 0.135 |
| Micro Paiement - Paiement commerçant Réception | persistance | 0.119 | 0.309 | mase | 0.154 | 0.000 | 0.135 |
| Micro Paiement - Paiement commerçant Réception | zero | 0.137 | 0.369 | mase | 0.177 | -0.137 | 0.135 |


### Maille `heure` — 5 produits

| produit | baseline | MAE | RMSE | métrique | valeur | biais | part masquée % |
|---|---|---|---|---|---|---|---|
| Virement émis vers un confrère | lissage_exponentiel | 0.913 | 1.270 | mase | 1.002 | 0.000 | 0.000 |
| Virement émis vers un confrère | moyenne_mobile_4s | 0.913 | 1.314 | mase | 1.000 | 0.003 | 0.000 |
| Virement émis vers un confrère | naif_saisonnier | 1.091 | 1.685 | mase | 1.196 | 0.018 | 0.000 |
| Virement émis vers un confrère | persistance | 0.994 | 1.538 | mase | 1.092 | 0.000 | 0.000 |
| Virement émis vers un confrère | zero | 0.944 | 1.629 | mase | 1.037 | -0.944 | 0.000 |
| resiliation | lissage_exponentiel | 0.720 | 1.355 | mase | 1.111 | 0.000 | 0.000 |
| resiliation | moyenne_mobile_4s | 0.630 | 1.278 | mase | 0.971 | -0.005 | 0.000 |
| resiliation | naif_saisonnier | 0.743 | 1.590 | mase | 1.146 | -0.004 | 0.000 |
| resiliation | persistance | 0.708 | 1.485 | mase | 1.093 | 0.000 | 0.000 |
| resiliation | zero | 0.832 | 1.794 | mase | 1.286 | -0.832 | 0.000 |
| Virement émis vers AWB | lissage_exponentiel | 0.877 | 1.266 | mase | 1.107 | 0.000 | 0.000 |
| Virement émis vers AWB | moyenne_mobile_4s | 0.808 | 1.249 | mase | 1.021 | -0.008 | 0.000 |
| Virement émis vers AWB | naif_saisonnier | 0.929 | 1.557 | mase | 1.174 | 0.006 | 0.000 |
| Virement émis vers AWB | persistance | 0.936 | 1.565 | mase | 1.182 | -0.000 | 0.000 |
| Virement émis vers AWB | zero | 0.807 | 1.484 | mase | 1.019 | -0.807 | 0.000 |
| Alimentation carte Floussy Propre | lissage_exponentiel | 0.847 | 1.170 | deviance_poisson | 3.264 | -0.006 | 0.000 |
| Alimentation carte Floussy Propre | moyenne_mobile_4s | 0.718 | 1.144 | deviance_poisson | 4.568 | -0.145 | 0.000 |
| Alimentation carte Floussy Propre | naif_saisonnier | 0.840 | 1.427 | deviance_poisson | 7.244 | -0.055 | 0.000 |
| Alimentation carte Floussy Propre | persistance | 0.813 | 1.389 | deviance_poisson | 6.906 | -0.001 | 0.000 |
| Alimentation carte Floussy Propre | zero | 0.804 | 1.433 | deviance_poisson | 9.238 | -0.804 | 0.000 |
| distribution cash express | lissage_exponentiel | 0.563 | 0.952 | mase | 1.199 | -0.000 | 0.000 |
| distribution cash express | moyenne_mobile_4s | 0.499 | 0.922 | mase | 1.062 | -0.035 | 0.000 |
| distribution cash express | naif_saisonnier | 0.569 | 1.142 | mase | 1.210 | -0.018 | 0.000 |
| distribution cash express | persistance | 0.564 | 1.144 | mase | 1.200 | 0.000 | 0.000 |
| distribution cash express | zero | 0.474 | 1.062 | mase | 1.007 | -0.474 | 0.000 |


### Maille `jour` — 24 produits

| produit | baseline | MAE | RMSE | métrique | valeur | biais | part masquée % |
|---|---|---|---|---|---|---|---|
| Virement reçu | lissage_exponentiel | 6 479.541 | 17 392.912 | mase | 0.900 | 205.267 | 0.000 |
| Virement reçu | moyenne_mobile_4s | 6 563.807 | 18 343.582 | mase | 0.911 | 195.070 | 0.000 |
| Virement reçu | naif_saisonnier | 7 504.223 | 25 404.437 | mase | 1.042 | 460.616 | 0.000 |
| Virement reçu | persistance | 7 208.089 | 24 497.506 | mase | 1.001 | 0.000 | 0.000 |
| Virement reçu | zero | 3 931.679 | 17 445.588 | mase | 0.546 | -3 931.679 | 0.000 |
| Extourne | lissage_exponentiel | 9.017 | 23.990 | mase | 1.953 | -0.206 | 0.000 |
| Extourne | moyenne_mobile_4s | 10.135 | 29.415 | mase | 2.155 | -0.039 | 0.000 |
| Extourne | naif_saisonnier | 10.473 | 31.725 | mase | 2.311 | -0.045 | 0.000 |
| Extourne | persistance | 10.076 | 31.579 | mase | 2.259 | -0.004 | 0.000 |
| Extourne | zero | 7.036 | 24.337 | mase | 1.502 | -7.036 | 0.000 |
| Prélèvement CNSS | lissage_exponentiel | 12.282 | 35.935 | mase | 1.531 | -0.080 | 0.000 |
| Prélèvement CNSS | moyenne_mobile_4s | 12.080 | 38.556 | mase | 1.504 | -0.009 | 0.000 |
| Prélèvement CNSS | naif_saisonnier | 12.589 | 50.378 | mase | 1.572 | 0.000 | 0.000 |
| Prélèvement CNSS | persistance | 12.589 | 50.494 | mase | 1.596 | 0.000 | 0.000 |
| Prélèvement CNSS | zero | 6.295 | 35.705 | mase | 0.798 | -6.295 | 0.000 |
| Annulation cash express | lissage_exponentiel | 2.528 | 3.272 | mase | 0.930 | 0.069 | 0.000 |
| Annulation cash express | moyenne_mobile_4s | 2.709 | 3.562 | mase | 0.994 | 0.017 | 0.000 |
| Annulation cash express | naif_saisonnier | 3.183 | 4.238 | mase | 1.169 | 0.112 | 0.000 |
| Annulation cash express | persistance | 3.290 | 4.258 | mase | 1.212 | 0.031 | 0.000 |
| Annulation cash express | zero | 4.219 | 5.313 | mase | 1.564 | -4.219 | 0.000 |
| Paiement Vignette | lissage_exponentiel | 0.895 | 1.913 | mase | 3.748 | -0.009 | 0.000 |
| Paiement Vignette | moyenne_mobile_4s | 1.633 | 2.744 | mase | 6.163 | -0.028 | 0.000 |
| Paiement Vignette | naif_saisonnier | 1.210 | 2.571 | mase | 4.685 | -0.022 | 0.000 |
| Paiement Vignette | persistance | 0.888 | 2.153 | mase | 3.735 | -0.004 | 0.000 |
| Paiement Vignette | zero | 1.143 | 2.738 | mase | 5.326 | -1.143 | 0.000 |
| Paiement Commerçant emission | lissage_exponentiel | 1.180 | 1.689 | mase | 0.201 | 0.742 | 0.000 |
| Paiement Commerçant emission | moyenne_mobile_4s | 1.641 | 2.440 | mase | 0.280 | 1.348 | 0.000 |
| Paiement Commerçant emission | naif_saisonnier | 1.098 | 2.134 | mase | 0.188 | 0.580 | 0.000 |
| Paiement Commerçant emission | persistance | 0.647 | 1.340 | mase | 0.111 | 0.013 | 0.000 |
| Paiement Commerçant emission | zero | 0.982 | 2.164 | mase | 0.167 | -0.982 | 0.000 |
| Paiement commerçant réception | lissage_exponentiel | 1.180 | 1.689 | mase | 0.201 | 0.742 | 0.000 |
| Paiement commerçant réception | moyenne_mobile_4s | 1.641 | 2.440 | mase | 0.280 | 1.348 | 0.000 |
| Paiement commerçant réception | naif_saisonnier | 1.098 | 2.134 | mase | 0.188 | 0.580 | 0.000 |
| Paiement commerçant réception | persistance | 0.647 | 1.340 | mase | 0.111 | 0.013 | 0.000 |
| Paiement commerçant réception | zero | 0.982 | 2.164 | mase | 0.167 | -0.982 | 0.000 |
| Retour Cash Express | lissage_exponentiel | 0.846 | 1.073 | mase | 1.185 | -0.025 | 0.000 |
| Retour Cash Express | moyenne_mobile_4s | 0.931 | 1.176 | mase | 1.305 | -0.016 | 0.000 |
| Retour Cash Express | naif_saisonnier | 1.112 | 1.537 | mase | 1.561 | 0.004 | 0.000 |
| Retour Cash Express | persistance | 1.085 | 1.510 | mase | 1.523 | 0.004 | 0.000 |
| Retour Cash Express | zero | 0.879 | 1.372 | mase | 1.219 | -0.879 | 0.000 |
| Alimentation Détaillant réception | lissage_exponentiel | 0.873 | 1.212 | mase | 1.228 | -0.059 | 0.000 |
| Alimentation Détaillant réception | moyenne_mobile_4s | 0.836 | 1.296 | mase | 1.174 | -0.068 | 0.000 |
| Alimentation Détaillant réception | naif_saisonnier | 1.000 | 1.619 | mase | 1.414 | -0.027 | 0.000 |
| Alimentation Détaillant réception | persistance | 0.884 | 1.478 | mase | 1.245 | -0.018 | 0.000 |
| Alimentation Détaillant réception | zero | 0.746 | 1.413 | mase | 1.045 | -0.746 | 0.000 |
| Alimentation Détaillant émission | lissage_exponentiel | 0.873 | 1.212 | mase | 1.228 | -0.059 | 0.000 |
| Alimentation Détaillant émission | moyenne_mobile_4s | 0.836 | 1.296 | mase | 1.174 | -0.068 | 0.000 |
| Alimentation Détaillant émission | naif_saisonnier | 1.000 | 1.619 | mase | 1.414 | -0.027 | 0.000 |
| Alimentation Détaillant émission | persistance | 0.884 | 1.478 | mase | 1.245 | -0.018 | 0.000 |
| Alimentation Détaillant émission | zero | 0.746 | 1.413 | mase | 1.045 | -0.746 | 0.000 |
| Paiement Commerçant emission Confrère | lissage_exponentiel | 0.714 | 1.287 | deviance_poisson | 3.841 | 0.007 | 0.000 |
| Paiement Commerçant emission Confrère | moyenne_mobile_4s | 0.692 | 1.307 | deviance_poisson | 5.132 | -0.022 | 0.000 |
| Paiement Commerçant emission Confrère | naif_saisonnier | 0.790 | 1.681 | deviance_poisson | 6.710 | -0.013 | 0.000 |
| Paiement Commerçant emission Confrère | persistance | 0.804 | 1.640 | deviance_poisson | 7.344 | 0.000 | 0.000 |
| Paiement Commerçant emission Confrère | zero | 0.491 | 1.280 | deviance_poisson | 8.527 | -0.491 | 0.000 |
| Retrait Détaillant réception | lissage_exponentiel | 0.618 | 0.976 | mase | 2.082 | -0.054 | 0.000 |
| Retrait Détaillant réception | moyenne_mobile_4s | 0.614 | 1.038 | mase | 2.064 | -0.065 | 0.000 |
| Retrait Détaillant réception | naif_saisonnier | 0.750 | 1.385 | mase | 2.513 | -0.009 | 0.000 |
| Retrait Détaillant réception | persistance | 0.732 | 1.342 | mase | 2.458 | 0.000 | 0.000 |
| Retrait Détaillant réception | zero | 0.473 | 1.075 | mase | 1.616 | -0.473 | 0.000 |
| Retrait Détaillant émission | lissage_exponentiel | 0.618 | 0.976 | mase | 2.082 | -0.054 | 0.000 |
| Retrait Détaillant émission | moyenne_mobile_4s | 0.614 | 1.038 | mase | 2.064 | -0.065 | 0.000 |
| Retrait Détaillant émission | naif_saisonnier | 0.750 | 1.385 | mase | 2.513 | -0.009 | 0.000 |
| Retrait Détaillant émission | persistance | 0.732 | 1.342 | mase | 2.458 | 0.000 | 0.000 |
| Retrait Détaillant émission | zero | 0.473 | 1.075 | mase | 1.616 | -0.473 | 0.000 |
| Alimentation carte Floussy Tier | lissage_exponentiel | 0.517 | 0.681 | deviance_poisson | 2.842 | -0.038 | 0.000 |
| Alimentation carte Floussy Tier | moyenne_mobile_4s | 0.497 | 0.723 | deviance_poisson | 3.823 | -0.032 | 0.000 |
| Alimentation carte Floussy Tier | naif_saisonnier | 0.545 | 0.885 | deviance_poisson | 5.387 | -0.009 | 0.000 |
| Alimentation carte Floussy Tier | persistance | 0.643 | 0.962 | deviance_poisson | 6.516 | 0.000 | 0.000 |
| Alimentation carte Floussy Tier | zero | 0.411 | 0.783 | deviance_poisson | 5.900 | -0.411 | 0.000 |
| Paiement commerçant réception Confrère | lissage_exponentiel | 0.125 | 0.223 | mase | 1.091 | -0.000 | 0.000 |
| Paiement commerçant réception Confrère | moyenne_mobile_4s | 0.113 | 0.242 | mase | 0.991 | 0.001 | 0.000 |
| Paiement commerçant réception Confrère | naif_saisonnier | 0.112 | 0.300 | mase | 0.979 | 0.004 | 0.000 |
| Paiement commerçant réception Confrère | persistance | 0.125 | 0.303 | mase | 1.111 | 0.000 | 0.000 |
| Paiement commerçant réception Confrère | zero | 0.067 | 0.223 | mase | 0.593 | -0.067 | 0.000 |
| Paiement Télecom | lissage_exponentiel | 0.098 | 0.132 | mase | 0.050 | 0.001 | 0.000 |
| Paiement Télecom | moyenne_mobile_4s | 0.100 | 0.152 | mase | 0.052 | 0.013 | 0.000 |
| Paiement Télecom | naif_saisonnier | 0.098 | 0.197 | mase | 0.051 | 0.000 | 0.000 |
| Paiement Télecom | persistance | 0.098 | 0.157 | mase | 0.050 | 0.000 | 0.000 |
| Paiement Télecom | zero | 0.058 | 0.120 | mase | 0.029 | -0.058 | 0.000 |
| Alimentation Détaillant émission Tiers | lissage_exponentiel | 0.084 | 0.122 | mase | 0.458 | -0.031 | 0.000 |
| Alimentation Détaillant émission Tiers | moyenne_mobile_4s | 0.070 | 0.132 | mase | 1.315 | -0.034 | 0.000 |
| Alimentation Détaillant émission Tiers | naif_saisonnier | 0.073 | 0.135 | mase | 1.706 | -0.010 | 0.000 |
| Alimentation Détaillant émission Tiers | persistance | 0.115 | 0.169 | mase | 2.570 | -0.010 | 0.000 |
| Alimentation Détaillant émission Tiers | zero | 0.062 | 0.125 | mase | 2.465 | -0.062 | 0.000 |
| Alimentation Détaillant réception Tiers | lissage_exponentiel | 0.069 | 0.112 | mase | 0.431 | -0.028 | 0.000 |
| Alimentation Détaillant réception Tiers | moyenne_mobile_4s | 0.062 | 0.126 | mase | 1.306 | -0.032 | 0.000 |
| Alimentation Détaillant réception Tiers | naif_saisonnier | 0.073 | 0.135 | mase | 1.706 | -0.010 | 0.000 |
| Alimentation Détaillant réception Tiers | persistance | 0.094 | 0.153 | mase | 2.138 | -0.010 | 0.000 |
| Alimentation Détaillant réception Tiers | zero | 0.052 | 0.114 | mase | 2.055 | -0.052 | 0.000 |
| MINTROUTE | lissage_exponentiel | — | — | deviance_poisson | — | — | 0.000 |
| MINTROUTE | moyenne_mobile_4s | — | — | deviance_poisson | — | — | 0.000 |
| MINTROUTE | naif_saisonnier | — | — | deviance_poisson | — | — | 0.000 |
| MINTROUTE | persistance | 0.750 | 1.118 | deviance_poisson | 1.193 | 0.250 | 0.000 |
| MINTROUTE | zero | 0.600 | 1.000 | deviance_poisson | 24.222 | -0.600 | 0.000 |
| Commerçant to commerçant emission | lissage_exponentiel | 0.018 | 0.053 | deviance_poisson | 0.215 | -0.000 | 0.000 |
| Commerçant to commerçant emission | moyenne_mobile_4s | 0.018 | 0.068 | deviance_poisson | 0.370 | 0.000 | 0.000 |
| Commerçant to commerçant emission | naif_saisonnier | 0.018 | 0.067 | deviance_poisson | 0.370 | 0.000 | 0.000 |
| Commerçant to commerçant emission | persistance | 0.018 | 0.067 | deviance_poisson | 0.370 | 0.000 | 0.000 |
| Commerçant to commerçant emission | zero | 0.009 | 0.047 | deviance_poisson | 0.352 | -0.009 | 0.000 |
| Commerçant to commerçant réception | lissage_exponentiel | 0.018 | 0.053 | deviance_poisson | 0.215 | -0.000 | 0.000 |
| Commerçant to commerçant réception | moyenne_mobile_4s | 0.018 | 0.068 | deviance_poisson | 0.370 | 0.000 | 0.000 |
| Commerçant to commerçant réception | naif_saisonnier | 0.018 | 0.067 | deviance_poisson | 0.370 | 0.000 | 0.000 |
| Commerçant to commerçant réception | persistance | 0.018 | 0.067 | deviance_poisson | 0.370 | 0.000 | 0.000 |
| Commerçant to commerçant réception | zero | 0.009 | 0.047 | deviance_poisson | 0.352 | -0.009 | 0.000 |
| Réception de Regul | lissage_exponentiel | 0.054 | 0.146 | deviance_poisson | 0.577 | -0.032 | 0.000 |
| Réception de Regul | moyenne_mobile_4s | 0.054 | 0.152 | deviance_poisson | 1.737 | -0.033 | 0.000 |
| Réception de Regul | naif_saisonnier | 0.065 | 0.181 | deviance_poisson | 1.759 | -0.022 | 0.000 |
| Réception de Regul | persistance | 0.065 | 0.181 | deviance_poisson | 1.759 | -0.022 | 0.000 |
| Réception de Regul | zero | 0.043 | 0.147 | deviance_poisson | 1.715 | -0.043 | 0.000 |
| Transfert Wafacash | lissage_exponentiel | 0.025 | 0.058 | deviance_poisson | 0.096 | 0.008 | 0.000 |
| Transfert Wafacash | moyenne_mobile_4s | 0.027 | 0.076 | deviance_poisson | 0.388 | 0.009 | 0.000 |
| Transfert Wafacash | naif_saisonnier | 0.027 | 0.114 | deviance_poisson | 0.388 | 0.009 | 0.000 |
| Transfert Wafacash | persistance | 0.018 | 0.067 | deviance_poisson | 0.370 | 0.000 | 0.000 |
| Transfert Wafacash | zero | 0.009 | 0.047 | deviance_poisson | 0.352 | -0.009 | 0.000 |
| CTM | lissage_exponentiel | — | — | deviance_poisson | — | — | 0.000 |
| CTM | moyenne_mobile_4s | — | — | deviance_poisson | — | — | 0.000 |
| CTM | naif_saisonnier | — | — | deviance_poisson | — | — | 0.000 |
| CTM | persistance | 0.000 | 0.000 | deviance_poisson | 0.000 | 0.000 | 0.000 |
| CTM | zero | 0.000 | 0.000 | deviance_poisson | 0.000 | 0.000 | 0.000 |


---

## b) Stabilité sur les quatre plis

L'écart-type inter-plis est une information qu'un découpage unique ne fournit
**jamais**. Un produit dont la performance varie fortement d'un pli à l'autre
sera difficile à modéliser, et son chiffre moyen ne veut pas dire grand-chose.

Les vingt couples les plus instables, mesurés sur la référence métier
(coefficient de variation du MAE = écart-type ÷ moyenne) :

| maille | produit | MAE moyen | écart-type | coef. variation | volume |
|---|---|---|---|---|---|
| 15min | Micro Paiement - Paiement commerçant Emission | 0.184 | 0.359 | 1.950 | 2 921.000 |
| 15min | Micro Paiement - Paiement commerçant Réception | 0.184 | 0.359 | 1.950 | 2 921.000 |
| jour | Alimentation Détaillant émission Tiers | 0.070 | 0.134 | 1.916 | 6.000 |
| jour | Alimentation Détaillant réception Tiers | 0.062 | 0.118 | 1.905 | 5.000 |
| jour | Paiement Commerçant emission | 1.641 | 2.969 | 1.810 | 220.000 |
| jour | Paiement commerçant réception | 1.641 | 2.969 | 1.810 | 220.000 |
| jour | Paiement Télecom | 0.100 | 0.164 | 1.638 | 13.000 |
| jour | Réception de Regul | 0.054 | 0.077 | 1.414 | 2.000 |
| jour | Commerçant to commerçant emission | 0.018 | 0.023 | 1.307 | 2.000 |
| jour | Commerçant to commerçant réception | 0.018 | 0.023 | 1.307 | 2.000 |
| jour | Transfert Wafacash | 0.027 | 0.034 | 1.277 | 2.000 |
| jour | Paiement Vignette | 1.633 | 1.895 | 1.161 | 256.000 |
| 15min | versement tiers | 2.684 | 2.436 | 0.908 | 52 005.000 |
| 15min | versement propre | 12.173 | 8.696 | 0.714 | 500 014.000 |
| jour | Paiement commerçant réception Confrère | 0.113 | 0.074 | 0.653 | 15.000 |
| heure | Alimentation carte Floussy Propre | 0.718 | 0.442 | 0.615 | 4 320.000 |
| jour | Alimentation carte Floussy Tier | 0.497 | 0.304 | 0.612 | 92.000 |
| jour | Paiement Commerçant emission Confrère | 0.692 | 0.367 | 0.531 | 110.000 |
| jour | Extourne | 10.135 | 5.355 | 0.528 | 1 576.000 |
| 15min | payement binga | 1.860 | 0.598 | 0.321 | 70 910.000 |

### Agrégations par maille et par baseline

Deux versions, parce qu'elles ne disent pas la même chose : la moyenne **non
pondérée** mesure la performance méthodologique, la moyenne **pondérée par le
volume** mesure la performance métier — où le produit batch pèse 24 % à lui seul.

| maille | baseline | agrégation | MAE | RMSE | biais | MASE | produits |
|---|---|---|---|---|---|---|---|
| 15min | lissage_exponentiel | non_ponderee | 3.582 | 56.366 | -0.000 | 0.888 | 40 |
| 15min | persistance | non_ponderee | 3.608 | 77.234 | 0.002 | 0.948 | 41 |
| 15min | moyenne_mobile_4s | non_ponderee | 4.609 | 61.686 | 0.027 | 1.106 | 40 |
| 15min | naif_saisonnier | non_ponderee | 5.357 | 85.590 | 0.218 | 1.216 | 40 |
| 15min | zero | non_ponderee | 5.392 | 60.801 | -5.392 | 1.526 | 41 |
| 15min | lissage_exponentiel | ponderee_volume | 23.936 | 429.000 | -0.000 | 0.825 | 40 |
| 15min | persistance | ponderee_volume | 24.082 | 594.957 | 0.009 | 0.852 | 41 |
| 15min | moyenne_mobile_4s | ponderee_volume | 30.247 | 465.318 | 0.024 | 1.216 | 40 |
| 15min | zero | ponderee_volume | 32.273 | 457.641 | -32.273 | 2.238 | 41 |
| 15min | naif_saisonnier | ponderee_volume | 35.454 | 648.556 | 1.302 | 1.368 | 40 |
| heure | persistance | non_ponderee | 15.200 | 158.668 | -0.000 | 1.283 | 44 |
| heure | lissage_exponentiel | non_ponderee | 15.834 | 121.091 | 0.001 | 1.305 | 40 |
| heure | moyenne_mobile_4s | non_ponderee | 17.322 | 131.093 | 0.106 | 1.312 | 41 |
| heure | naif_saisonnier | non_ponderee | 19.824 | 179.296 | 0.799 | 1.437 | 41 |
| heure | zero | non_ponderee | 21.017 | 133.369 | -21.017 | 2.093 | 44 |
| heure | persistance | ponderee_volume | 105.371 | 1 226.029 | -0.002 | 1.201 | 44 |
| heure | lissage_exponentiel | ponderee_volume | 106.244 | 901.225 | 0.010 | 1.239 | 40 |
| heure | moyenne_mobile_4s | ponderee_volume | 116.945 | 977.442 | 0.156 | 1.359 | 41 |
| heure | zero | ponderee_volume | 128.458 | 995.056 | -128.458 | 2.837 | 44 |
| heure | naif_saisonnier | ponderee_volume | 135.118 | 1 337.335 | 4.786 | 1.477 | 41 |
| jour | lissage_exponentiel | non_ponderee | 337.934 | 763.836 | 4.971 | 1.627 | 40 |
| jour | moyenne_mobile_4s | non_ponderee | 371.047 | 804.097 | 2.578 | 1.715 | 40 |
| jour | persistance | non_ponderee | 380.672 | 1 008.292 | -0.145 | 1.876 | 41 |
| jour | naif_saisonnier | non_ponderee | 426.722 | 1 082.933 | 19.333 | 1.814 | 40 |
| jour | zero | non_ponderee | 515.539 | 1 015.344 | -515.539 | 3.841 | 41 |
| jour | lissage_exponentiel | ponderee_volume | 2 355.121 | 5 515.816 | 23.100 | 1.445 | 40 |
| jour | moyenne_mobile_4s | ponderee_volume | 2 593.965 | 5 795.538 | 3.737 | 1.435 | 40 |
| jour | persistance | ponderee_volume | 2 663.897 | 7 375.852 | -0.713 | 1.728 | 41 |
| jour | naif_saisonnier | ponderee_volume | 3 014.782 | 7 886.468 | 114.869 | 1.511 | 40 |
| jour | zero | ponderee_volume | 3 082.991 | 6 861.892 | -3 082.991 | 4.794 | 41 |


---

## c) La barre à franchir — livrable principal

Pour chaque produit, **à sa maille d'affectation**, la baseline la plus difficile
à battre et son MAE. C'est le chiffre que le modèle de l'étape 6b devra passer.

`gain à produire` est le gain relatif que le modèle doit dégager sur la référence
métier **rien que pour égaler la meilleure baseline**. Un gain à produire élevé
signifie qu'une baseline technique bat déjà nettement la moyenne mobile.


### Maille `15min`

| produit | baseline à battre | MAE à battre | ± écart-type | métrique | valeur | MAE réf. métier | gain à produire | sur RMSE | désaccord |
|---|---|---|---|---|---|---|---|---|---|
| retrait | persistance | 7.017 | 0.697 | mase | 0.145 | 39.225 | 0.821 | persistance | 0 |
| mobile to mobile réception | lissage_exponentiel | 7.023 | 0.414 | mase | 0.785 | 10.103 | 0.305 | lissage_exponentiel | 0 |
| mobile to mobile emission | lissage_exponentiel | 7.023 | 0.414 | mase | 0.785 | 10.103 | 0.305 | lissage_exponentiel | 0 |
| versement propre | persistance | 6.665 | 3.973 | mase | 1.127 | 12.173 | 0.452 | lissage_exponentiel | 1 |
| Paiment facture | lissage_exponentiel | 1.731 | 0.346 | mase | 1.802 | 1.820 | 0.049 | lissage_exponentiel | 0 |
| payement binga | lissage_exponentiel | 1.720 | 0.449 | mase | 1.473 | 1.860 | 0.075 | lissage_exponentiel | 0 |
| versement tiers | persistance | 1.403 | 1.086 | mase | 1.410 | 2.684 | 0.477 | lissage_exponentiel | 1 |
| mobile to mobile Réception Confrère | lissage_exponentiel | 1.263 | 0.350 | mase | 1.104 | 1.438 | 0.121 | lissage_exponentiel | 0 |
| CMI TO WALLET | lissage_exponentiel | 1.051 | 0.177 | mase | 0.647 | 1.185 | 0.113 | lissage_exponentiel | 0 |
| mobile to mobile emission Confrère | lissage_exponentiel | 1.064 | 0.224 | mase | 1.042 | 1.303 | 0.183 | lissage_exponentiel | 0 |
| emission cash express | zero | 0.487 | 0.052 | mase | 1.189 | 0.522 | 0.068 | lissage_exponentiel | 1 |
| Micro Paiement - Paiement commerçant Emission | lissage_exponentiel | 0.104 | 0.204 | mase | 0.135 | 0.184 | 0.434 | lissage_exponentiel | 0 |
| Micro Paiement - Paiement commerçant Réception | lissage_exponentiel | 0.104 | 0.204 | mase | 0.135 | 0.184 | 0.434 | lissage_exponentiel | 0 |


### Maille `heure`

| produit | baseline à battre | MAE à battre | ± écart-type | métrique | valeur | MAE réf. métier | gain à produire | sur RMSE | désaccord |
|---|---|---|---|---|---|---|---|---|---|
| Virement émis vers un confrère | moyenne_mobile_4s | 0.913 | 0.038 | mase | 1.000 | 0.913 | 0.000 | lissage_exponentiel | 1 |
| resiliation | moyenne_mobile_4s | 0.630 | 0.082 | mase | 0.971 | 0.630 | 0.000 | moyenne_mobile_4s | 0 |
| Virement émis vers AWB | zero | 0.807 | 0.206 | mase | 1.019 | 0.808 | 0.002 | moyenne_mobile_4s | 1 |
| Alimentation carte Floussy Propre | moyenne_mobile_4s | 0.718 | 0.442 | deviance_poisson | 4.568 | 0.718 | 0.000 | moyenne_mobile_4s | 0 |
| distribution cash express | zero | 0.474 | 0.149 | mase | 1.007 | 0.499 | 0.051 | moyenne_mobile_4s | 1 |


### Maille `jour`

| produit | baseline à battre | MAE à battre | ± écart-type | métrique | valeur | MAE réf. métier | gain à produire | sur RMSE | désaccord |
|---|---|---|---|---|---|---|---|---|---|
| Virement reçu | zero | 3 931.679 | 620.417 | mase | 0.546 | 6 563.807 | 0.401 | lissage_exponentiel | 1 |
| Extourne | zero | 7.036 | 5.632 | mase | 1.502 | 10.135 | 0.306 | lissage_exponentiel | 1 |
| Prélèvement CNSS | zero | 6.295 | 1.536 | mase | 0.798 | 12.080 | 0.479 | zero | 0 |
| Annulation cash express | lissage_exponentiel | 2.528 | 0.748 | mase | 0.930 | 2.709 | 0.067 | lissage_exponentiel | 0 |
| Paiement Vignette | persistance | 0.888 | 0.806 | mase | 3.735 | 1.633 | 0.456 | lissage_exponentiel | 1 |
| Paiement commerçant réception | persistance | 0.647 | 1.066 | mase | 0.111 | 1.641 | 0.605 | persistance | 0 |
| Paiement Commerçant emission | persistance | 0.647 | 1.066 | mase | 0.111 | 1.641 | 0.605 | persistance | 0 |
| Retour Cash Express | lissage_exponentiel | 0.846 | 0.068 | mase | 1.185 | 0.931 | 0.091 | lissage_exponentiel | 0 |
| Alimentation Détaillant réception | zero | 0.746 | 0.097 | mase | 1.045 | 0.836 | 0.108 | lissage_exponentiel | 1 |
| Alimentation Détaillant émission | zero | 0.746 | 0.097 | mase | 1.045 | 0.836 | 0.108 | lissage_exponentiel | 1 |
| Paiement Commerçant emission Confrère | zero | 0.491 | 0.303 | deviance_poisson | 8.527 | 0.692 | 0.290 | zero | 0 |
| Retrait Détaillant émission | zero | 0.473 | 0.112 | mase | 1.616 | 0.614 | 0.229 | lissage_exponentiel | 1 |
| Retrait Détaillant réception | zero | 0.473 | 0.112 | mase | 1.616 | 0.614 | 0.229 | lissage_exponentiel | 1 |
| Alimentation carte Floussy Tier | zero | 0.411 | 0.297 | deviance_poisson | 5.900 | 0.497 | 0.173 | lissage_exponentiel | 1 |
| Paiement commerçant réception Confrère | zero | 0.067 | 0.047 | mase | 0.593 | 0.113 | 0.406 | lissage_exponentiel | 1 |
| Paiement Télecom | zero | 0.058 | 0.116 | mase | 0.029 | 0.100 | 0.422 | zero | 0 |
| Alimentation Détaillant émission Tiers | zero | 0.062 | 0.125 | mase | 2.465 | 0.070 | 0.106 | lissage_exponentiel | 1 |
| Alimentation Détaillant réception Tiers | zero | 0.052 | 0.104 | mase | 2.055 | 0.062 | 0.162 | lissage_exponentiel | 1 |
| MINTROUTE | zero | 0.600 | — | deviance_poisson | 24.222 | — | — | zero | 0 |
| Commerçant to commerçant emission | zero | 0.009 | 0.018 | deviance_poisson | 0.352 | 0.018 | 0.500 | zero | 0 |
| Réception de Regul | zero | 0.043 | 0.061 | deviance_poisson | 1.715 | 0.054 | 0.200 | lissage_exponentiel | 1 |
| Commerçant to commerçant réception | zero | 0.009 | 0.018 | deviance_poisson | 0.352 | 0.018 | 0.500 | zero | 0 |
| Transfert Wafacash | zero | 0.009 | 0.018 | deviance_poisson | 0.352 | 0.027 | 0.667 | zero | 0 |
| CTM | persistance | 0.000 | — | deviance_poisson | 0.000 | — | — | persistance | 0 |


**Combien de fois chaque baseline est la plus dure à battre** (produits à leur maille) :

| baseline_a_battre | produits |
|---|---|
| zero | 21 |
| lissage_exponentiel | 11 |
| persistance | 7 |
| moyenne_mobile_4s | 3 |


### ⚠️ Quand le choix de métrique décide du résultat

Sur **18 produits sur 42**, le MAE et le RMSE ne
désignent pas la même baseline la plus dure à battre.

Ce n'est pas une incohérence, c'est le diagnostic annoncé en 5.4 de la note de
cadrage : **le MAE est minimisé par la médiane conditionnelle**, nulle dès que
l'intensité passe sous environ 0,7. Sur une série creuse ou très volatile, il
couronne donc le prédicteur zéro alors que la série porte du signal. Le RMSE et
la déviance de Poisson visent la moyenne conditionnelle et ne présentent pas ce
défaut.

**Conséquence directe pour l'étape 6b** : sur ces produits, annoncer « le modèle
bat la meilleure baseline » n'a de sens qu'en nommant la métrique.

| maille | produit | gagnant MAE | MAE | gagnant RMSE | RMSE | volume |
|---|---|---|---|---|---|---|
| jour | Virement reçu | zero | 3 931.679 | lissage_exponentiel | 17 392.912 | 880 696.000 |
| 15min | versement propre | persistance | 6.665 | lissage_exponentiel | 24.266 | 499 717.000 |
| 15min | versement tiers | persistance | 1.403 | lissage_exponentiel | 6.194 | 51 993.000 |
| 15min | emission cash express | zero | 0.487 | lissage_exponentiel | 0.801 | 10 427.000 |
| heure | Virement émis vers un confrère | moyenne_mobile_4s | 0.913 | lissage_exponentiel | 1.270 | 5 076.000 |
| heure | Virement émis vers AWB | zero | 0.807 | moyenne_mobile_4s | 1.249 | 4 337.000 |
| heure | distribution cash express | zero | 0.474 | moyenne_mobile_4s | 0.922 | 2 546.000 |
| jour | Extourne | zero | 7.036 | lissage_exponentiel | 23.990 | 1 576.000 |
| jour | Paiement Vignette | persistance | 0.888 | lissage_exponentiel | 1.913 | 256.000 |
| jour | Alimentation Détaillant réception | zero | 0.746 | lissage_exponentiel | 1.212 | 167.000 |
| jour | Alimentation Détaillant émission | zero | 0.746 | lissage_exponentiel | 1.212 | 167.000 |
| jour | Retrait Détaillant réception | zero | 0.473 | lissage_exponentiel | 0.976 | 106.000 |
| jour | Retrait Détaillant émission | zero | 0.473 | lissage_exponentiel | 0.976 | 106.000 |
| jour | Alimentation carte Floussy Tier | zero | 0.411 | lissage_exponentiel | 0.681 | 92.000 |
| jour | Paiement commerçant réception Confrère | zero | 0.067 | lissage_exponentiel | 0.223 | 15.000 |
| jour | Alimentation Détaillant émission Tiers | zero | 0.062 | lissage_exponentiel | 0.122 | 6.000 |
| jour | Alimentation Détaillant réception Tiers | zero | 0.052 | lissage_exponentiel | 0.112 | 5.000 |
| jour | Réception de Regul | zero | 0.043 | lissage_exponentiel | 0.146 | 2.000 |


---

## d) Produits sans activité en validation

Une série entièrement nulle est prédite parfaitement par le prédicteur zéro et
fausserait toute moyenne. Ces produits sont **signalés par pli**, jamais effacés :
ils restent dans le tableau détaillé et sortent des seules agrégations.

| produit | maille du produit | nb (maille × pli) | plis |
|---|---|---|---|
| Alimentation Détaillant réception Tiers | jour | 9 | 1, 2, 3 |
| Alimentation Détaillant émission Tiers | jour | 9 | 1, 2, 3 |
| CTM | jour | 2 | 4 |
| Commerçant to commerçant emission | jour | 9 | 2, 3, 4 |
| Commerçant to commerçant réception | jour | 9 | 2, 3, 4 |
| Paiement Commerçant emission | jour | 3 | 4 |
| Paiement Télecom | jour | 9 | 2, 3, 4 |
| Paiement Vignette | jour | 3 | 1 |
| Paiement commerçant réception | jour | 3 | 4 |
| Paiement commerçant réception Confrère | jour | 3 | 2 |
| Réception de Regul | jour | 3 | 1 |
| Transfert Wafacash | jour | 9 | 1, 3, 4 |


---

## e) Diagnostics — ventilations et lissage

### Erreur de la référence métier par jour de semaine

| maille | jour (0=lundi) | MAE | biais | volume |
|---|---|---|---|---|
| 15min | 0 | 8.767 | -0.197 | 959 636.000 |
| 15min | 1 | 5.215 | 0.772 | 600 815.000 |
| 15min | 2 | 4.638 | 0.024 | 618 129.000 |
| 15min | 3 | 3.956 | -0.459 | 608 506.000 |
| 15min | 4 | 2.668 | 0.118 | 479 937.000 |
| 15min | 5 | 1.798 | -0.056 | 438 923.000 |
| 15min | 6 | 0.763 | -0.038 | 188 415.000 |
| heure | 0 | 33.989 | -0.862 | 962 630.000 |
| heure | 1 | 20.487 | 3.060 | 619 198.000 |
| heure | 2 | 17.607 | 0.158 | 622 346.000 |
| heure | 3 | 14.713 | -1.833 | 608 508.000 |
| heure | 4 | 9.862 | 0.535 | 482 093.000 |
| heure | 5 | 6.306 | -0.229 | 440 533.000 |
| heure | 6 | 2.416 | -0.181 | 190 992.000 |
| jour | 0 | 781.658 | -20.680 | 962 630.000 |
| jour | 1 | 448.585 | 73.432 | 619 198.000 |
| jour | 2 | 369.954 | 3.795 | 622 345.000 |
| jour | 3 | 312.552 | -44.055 | 608 506.000 |
| jour | 4 | 182.435 | 12.851 | 482 093.000 |
| jour | 5 | 113.643 | -5.499 | 440 533.000 |
| jour | 6 | 33.506 | -4.354 | 190 992.000 |

### Créneaux où la référence métier échoue le plus


Les dix créneaux au MAE le plus élevé — un bon score global peut masquer un échec sur le pic, précisément ce que le métier regarde.

| maille | créneau | MAE | biais | volume |
|---|---|---|---|---|
| heure | 6 | 84.977 | -0.491 | 461 273.000 |
| 15min | 25 | 82.971 | -0.533 | 441 287.000 |
| heure | 4 | 50.179 | 11.575 | 260 940.000 |
| 15min | 17 | 47.859 | 11.073 | 232 061.000 |
| heure | 11 | 40.413 | -0.133 | 332 747.000 |
| 15min | 45 | 27.321 | -0.010 | 155 095.000 |
| heure | 5 | 20.692 | -6.205 | 129 367.000 |
| 15min | 21 | 19.197 | -6.188 | 113 808.000 |
| heure | 10 | 17.697 | 0.057 | 202 010.000 |
| heure | 12 | 16.051 | -0.208 | 242 176.000 |

### Paramètres de lissage exponentiel retenus


Ajustés sur la **seule fenêtre d'entraînement de chaque pli**, par minimisation du RMSE. Distribution des alphas retenus :

| maille | alpha | produits×plis |
|---|---|---|
| 15min | 0.050 | 76 |
| 15min | 0.100 | 26 |
| 15min | 0.200 | 16 |
| 15min | 0.300 | 22 |
| 15min | 0.500 | 5 |
| 15min | 0.700 | 11 |
| 15min | 0.900 | 4 |
| heure | 0.050 | 83 |
| heure | 0.200 | 1 |
| heure | 0.300 | 14 |
| heure | 0.500 | 15 |
| heure | 0.700 | 29 |
| heure | 0.900 | 18 |
| jour | 0.050 | 74 |
| jour | 0.100 | 25 |
| jour | 0.200 | 31 |
| jour | 0.300 | 16 |
| jour | 0.500 | 9 |
| jour | 0.700 | 1 |
| jour | 0.900 | 4 |


---

## Reproductibilité

```bash
python -m src.models.run_baselines --toutes
```

Exports : `data/processed/baselines_6a_detail.csv` (les trois mailles, tous les
plis), `baselines_6a_stabilite.csv`, `baselines_6a_barre.csv`. Non versionnés.

Graine `42`. 2410 évaluations
(produit × maille × baseline × pli).
