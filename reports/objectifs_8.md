# Étape 8.5 — Poisson contre Tweedie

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

> **Journalisé en D-064.** La règle de méthode — toute comparaison de fonctions
> objectif impose `metric: l1` comme critère d'arrêt commun, afin d'isoler
> l'effet de la fonction objectif — est actée dans `docs/decisions.md`. Les
> résultats et la justification chiffrée restent ici : c'est la section (b)
> ci-dessous qui montre l'inversion de conclusion entre les deux protocoles,
> jusqu'à 62 itérations contre 949 pour `tweedie` p = 1,7.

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


---

# Maille `15min` — arrêt `l1`

## a) Toutes métriques, par objectif

| objectif | mae | mase | rmsse | biais | rmse | deviance_poisson | iterations_moyennes | duree_s |
|---|---|---|---|---|---|---|---|---|
| poisson | 2.576 | 0.877 | 1.962 | -0.072 | 6.277 | 2.115 | 819.500 | 135.300 |
| tweedie_1.1 | 2.532 | 0.860 | 1.863 | -0.219 | 6.121 | 2.127 | 692.200 | 120.200 |
| tweedie_1.3 | 2.499 | 0.849 | 1.825 | -0.217 | 6.050 | 2.147 | 720.200 | 152.600 |
| tweedie_1.5 | 2.501 | 0.843 | 1.821 | -0.244 | 6.098 | 2.214 | 1 308.000 | 189.800 |
| tweedie_1.7 | 2.545 | 0.841 | 1.817 | -0.237 | 6.283 | 2.388 | 1 609.800 | 231.100 |

## b) Comparaison à Poisson — test apparié

`delta` négatif = Tweedie fait **mieux** que Poisson.

| objectif | mae | delta_mae | delta_mae_pct | ecart_type_apparie | signal_sur_bruit | concluant | n_plis_ameliores |
|---|---|---|---|---|---|---|---|
| poisson | 2.576 | 0.000 | 0.000 | — | — | 0 | 0 |
| tweedie_1.1 | 2.532 | -0.045 | -1.730 | 0.101 | 0.440 | 0 | 2 |
| tweedie_1.3 | 2.499 | -0.077 | -3.010 | 0.135 | 0.570 | 0 | 3 |
| tweedie_1.5 | 2.501 | -0.076 | -2.940 | 0.131 | 0.580 | 0 | 3 |
| tweedie_1.7 | 2.545 | -0.032 | -1.240 | 0.082 | 0.390 | 0 | 3 |

## c) MAE pli par pli

| maille | protocole_arret | objectif | pli_1 | pli_2 | pli_3 | pli_4 | moyenne | ecart_type |
|---|---|---|---|---|---|---|---|---|
| 15min | l1 | poisson | 2.316 | 2.334 | 3.305 | 2.351 | 2.576 | 0.486 |
| 15min | l1 | tweedie_1.1 | 2.339 | 2.339 | 3.110 | 2.340 | 2.532 | 0.386 |
| 15min | l1 | tweedie_1.3 | 2.330 | 2.315 | 3.027 | 2.324 | 2.499 | 0.352 |
| 15min | l1 | tweedie_1.5 | 2.328 | 2.317 | 3.035 | 2.323 | 2.501 | 0.356 |
| 15min | l1 | tweedie_1.7 | 2.354 | 2.326 | 3.156 | 2.342 | 2.545 | 0.408 |

## d) Par produit

Zone morte de ±2 %.

| maille | protocole_arret | objectif | ameliore | degrade | egalise |
|---|---|---|---|---|---|
| 15min | l1 | tweedie_1.1 | 4 | 0 | 9 |
| 15min | l1 | tweedie_1.3 | 4 | 0 | 9 |
| 15min | l1 | tweedie_1.5 | 5 | 0 | 8 |
| 15min | l1 | tweedie_1.7 | 5 | 1 | 7 |

**MAE par produit et par objectif**

| produit | poisson | tweedie_1.1 | tweedie_1.3 | tweedie_1.5 | tweedie_1.7 |
|---|---|---|---|---|---|
| versement propre | 6.455 | 5.930 | 5.776 | 5.762 | 5.838 |
| mobile to mobile emission | 6.301 | 6.340 | 6.301 | 6.293 | 6.316 |
| mobile to mobile réception | 6.301 | 6.338 | 6.302 | 6.292 | 6.317 |
| retrait | 5.735 | 5.740 | 5.643 | 5.769 | 6.249 |
| Paiment facture | 1.609 | 1.612 | 1.600 | 1.599 | 1.604 |
| versement tiers | 1.607 | 1.474 | 1.412 | 1.389 | 1.359 |
| payement binga | 1.584 | 1.590 | 1.580 | 1.571 | 1.576 |
| mobile to mobile Réception Confrère | 1.184 | 1.182 | 1.179 | 1.172 | 1.171 |
| mobile to mobile emission Confrère | 1.027 | 1.025 | 1.020 | 1.010 | 1.006 |
| CMI TO WALLET | 0.995 | 0.992 | 0.989 | 0.984 | 0.984 |
| emission cash express | 0.487 | 0.486 | 0.482 | 0.473 | 0.468 |
| Micro Paiement - Paiement commerçant Réception | 0.105 | 0.103 | 0.102 | 0.098 | 0.096 |
| Micro Paiement - Paiement commerçant Emission | 0.105 | 0.103 | 0.102 | 0.099 | 0.097 |

---

# Maille `15min` — arrêt `natif`

## a) Toutes métriques, par objectif

| objectif | mae | mase | rmsse | biais | rmse | deviance_poisson | iterations_moyennes | duree_s |
|---|---|---|---|---|---|---|---|---|
| poisson | 2.560 | 0.869 | 1.924 | -0.119 | 6.213 | 2.097 | 949.000 | 180.600 |
| tweedie_1.1 | 2.561 | 0.869 | 1.905 | -0.111 | 6.180 | 2.122 | 423.200 | 87.200 |
| tweedie_1.3 | 2.524 | 0.856 | 1.835 | -0.143 | 6.101 | 2.134 | 372.000 | 59.300 |
| tweedie_1.5 | 2.604 | 0.869 | 1.853 | -0.174 | 6.350 | 2.226 | 138.800 | 32.900 |
| tweedie_1.7 | 3.601 | 0.916 | 1.955 | -2.000 | 9.956 | 3.365 | 61.800 | 24.800 |

## b) Comparaison à Poisson — test apparié

`delta` négatif = Tweedie fait **mieux** que Poisson.

| objectif | mae | delta_mae | delta_mae_pct | ecart_type_apparie | signal_sur_bruit | concluant | n_plis_ameliores |
|---|---|---|---|---|---|---|---|
| poisson | 2.560 | 0.000 | 0.000 | — | — | 0 | 0 |
| tweedie_1.1 | 2.561 | 0.001 | 0.050 | 0.015 | 0.080 | 0 | 2 |
| tweedie_1.3 | 2.524 | -0.036 | -1.400 | 0.077 | 0.460 | 0 | 2 |
| tweedie_1.5 | 2.604 | 0.044 | 1.730 | 0.041 | 1.070 | 1 | 1 |
| tweedie_1.7 | 3.601 | 1.041 | 40.680 | 0.112 | 9.310 | 1 | 0 |

## c) MAE pli par pli

| maille | protocole_arret | objectif | pli_1 | pli_2 | pli_3 | pli_4 | moyenne | ecart_type |
|---|---|---|---|---|---|---|---|---|
| 15min | natif | poisson | 2.318 | 2.334 | 3.234 | 2.353 | 2.560 | 0.450 |
| 15min | natif | tweedie_1.1 | 2.339 | 2.339 | 3.225 | 2.340 | 2.561 | 0.443 |
| 15min | natif | tweedie_1.3 | 2.335 | 2.344 | 3.084 | 2.333 | 2.524 | 0.374 |
| 15min | natif | tweedie_1.5 | 2.402 | 2.379 | 3.221 | 2.414 | 2.604 | 0.411 |
| 15min | natif | tweedie_1.7 | 3.350 | 3.321 | 4.434 | 3.299 | 3.601 | 0.556 |

## d) Par produit

Zone morte de ±2 %.

| maille | protocole_arret | objectif | ameliore | degrade | egalise |
|---|---|---|---|---|---|
| 15min | natif | tweedie_1.1 | 1 | 0 | 12 |
| 15min | natif | tweedie_1.3 | 4 | 0 | 9 |
| 15min | natif | tweedie_1.5 | 3 | 1 | 9 |
| 15min | natif | tweedie_1.7 | 1 | 8 | 4 |

**MAE par produit et par objectif**

| produit | poisson | tweedie_1.1 | tweedie_1.3 | tweedie_1.5 | tweedie_1.7 |
|---|---|---|---|---|---|
| mobile to mobile emission | 6.319 | 6.321 | 6.307 | 6.389 | 7.758 |
| mobile to mobile réception | 6.319 | 6.318 | 6.309 | 6.388 | 7.758 |
| versement propre | 6.269 | 6.301 | 5.872 | 6.040 | 6.860 |
| retrait | 5.740 | 5.720 | 5.784 | 6.389 | 15.828 |
| Paiment facture | 1.609 | 1.607 | 1.608 | 1.621 | 1.638 |
| payement binga | 1.585 | 1.583 | 1.586 | 1.595 | 1.618 |
| versement tiers | 1.535 | 1.549 | 1.454 | 1.511 | 1.349 |
| mobile to mobile Réception Confrère | 1.184 | 1.184 | 1.186 | 1.197 | 1.207 |
| mobile to mobile emission Confrère | 1.027 | 1.025 | 1.025 | 1.031 | 1.051 |
| CMI TO WALLET | 0.994 | 0.992 | 0.993 | 1.001 | 1.030 |
| emission cash express | 0.487 | 0.486 | 0.485 | 0.488 | 0.508 |
| Micro Paiement - Paiement commerçant Emission | 0.105 | 0.103 | 0.102 | 0.101 | 0.104 |
| Micro Paiement - Paiement commerçant Réception | 0.105 | 0.103 | 0.102 | 0.101 | 0.105 |

---

# Maille `heure` — arrêt `l1`

## a) Toutes métriques, par objectif

| objectif | mae | mase | rmsse | biais | rmse | deviance_poisson | iterations_moyennes | duree_s |
|---|---|---|---|---|---|---|---|---|
| poisson | 0.651 | 1.304 | 2.121 | -0.033 | 1.058 | 1.054 | 343.800 | 12.500 |
| tweedie_1.1 | 0.649 | 1.300 | 2.138 | -0.047 | 1.065 | 1.073 | 287.000 | 11.200 |
| tweedie_1.3 | 0.640 | 1.286 | 2.137 | -0.069 | 1.067 | 1.097 | 391.200 | 13.600 |
| tweedie_1.5 | 0.632 | 1.271 | 2.146 | -0.096 | 1.071 | 1.147 | 506.500 | 16.500 |
| tweedie_1.7 | 0.625 | 1.254 | 2.143 | -0.108 | 1.073 | 1.254 | 671.200 | 22.000 |

## b) Comparaison à Poisson — test apparié

`delta` négatif = Tweedie fait **mieux** que Poisson.

| objectif | mae | delta_mae | delta_mae_pct | ecart_type_apparie | signal_sur_bruit | concluant | n_plis_ameliores |
|---|---|---|---|---|---|---|---|
| poisson | 0.651 | 0.000 | 0.000 | — | — | 0 | 0 |
| tweedie_1.1 | 0.649 | -0.003 | -0.410 | 0.001 | 3.240 | 1 | 4 |
| tweedie_1.3 | 0.640 | -0.011 | -1.700 | 0.001 | 13.860 | 1 | 4 |
| tweedie_1.5 | 0.632 | -0.019 | -2.940 | 0.003 | 7.720 | 1 | 4 |
| tweedie_1.7 | 0.625 | -0.027 | -4.150 | 0.003 | 8.990 | 1 | 4 |

## c) MAE pli par pli

| maille | protocole_arret | objectif | pli_1 | pli_2 | pli_3 | pli_4 | moyenne | ecart_type |
|---|---|---|---|---|---|---|---|---|
| heure | l1 | poisson | 0.543 | 0.585 | 0.667 | 0.810 | 0.651 | 0.118 |
| heure | l1 | tweedie_1.1 | 0.540 | 0.583 | 0.665 | 0.806 | 0.649 | 0.117 |
| heure | l1 | tweedie_1.3 | 0.531 | 0.575 | 0.656 | 0.799 | 0.640 | 0.118 |
| heure | l1 | tweedie_1.5 | 0.522 | 0.567 | 0.646 | 0.794 | 0.632 | 0.120 |
| heure | l1 | tweedie_1.7 | 0.513 | 0.560 | 0.638 | 0.787 | 0.625 | 0.120 |

## d) Par produit

Zone morte de ±2 %.

| maille | protocole_arret | objectif | ameliore | egalise | degrade |
|---|---|---|---|---|---|
| heure | l1 | tweedie_1.1 | 0 | 5 | 0 |
| heure | l1 | tweedie_1.3 | 2 | 3 | 0 |
| heure | l1 | tweedie_1.5 | 4 | 1 | 0 |
| heure | l1 | tweedie_1.7 | 5 | 0 | 0 |

**MAE par produit et par objectif**

| produit | poisson | tweedie_1.1 | tweedie_1.3 | tweedie_1.5 | tweedie_1.7 |
|---|---|---|---|---|---|
| Virement émis vers un confrère | 0.809 | 0.806 | 0.804 | 0.798 | 0.790 |
| Virement émis vers AWB | 0.754 | 0.754 | 0.744 | 0.734 | 0.728 |
| Alimentation carte Floussy Propre | 0.671 | 0.667 | 0.654 | 0.646 | 0.632 |
| resiliation | 0.559 | 0.557 | 0.549 | 0.542 | 0.537 |
| distribution cash express | 0.464 | 0.459 | 0.452 | 0.441 | 0.435 |

---

# Maille `heure` — arrêt `natif`

## a) Toutes métriques, par objectif

| objectif | mae | mase | rmsse | biais | rmse | deviance_poisson | iterations_moyennes | duree_s |
|---|---|---|---|---|---|---|---|---|
| poisson | 0.655 | 1.310 | 2.113 | -0.019 | 1.055 | 1.048 | 202.500 | 9.800 |
| tweedie_1.1 | 0.654 | 1.308 | 2.112 | -0.022 | 1.055 | 1.050 | 97.800 | 7.400 |
| tweedie_1.3 | 0.651 | 1.302 | 2.117 | -0.040 | 1.057 | 1.052 | 78.800 | 6.900 |
| tweedie_1.5 | 0.649 | 1.298 | 2.128 | -0.065 | 1.062 | 1.061 | 62.500 | 6.300 |
| tweedie_1.7 | 0.655 | 1.313 | 2.191 | -0.136 | 1.091 | 1.099 | 41.500 | 5.400 |

## b) Comparaison à Poisson — test apparié

`delta` négatif = Tweedie fait **mieux** que Poisson.

| objectif | mae | delta_mae | delta_mae_pct | ecart_type_apparie | signal_sur_bruit | concluant | n_plis_ameliores |
|---|---|---|---|---|---|---|---|
| poisson | 0.655 | 0.000 | 0.000 | — | — | 0 | 0 |
| tweedie_1.1 | 0.654 | -0.001 | -0.140 | 0.002 | 0.580 | 0 | 3 |
| tweedie_1.3 | 0.651 | -0.004 | -0.590 | 0.003 | 1.200 | 1 | 3 |
| tweedie_1.5 | 0.649 | -0.006 | -0.860 | 0.003 | 1.960 | 1 | 4 |
| tweedie_1.7 | 0.655 | 0.000 | 0.060 | 0.003 | 0.130 | 0 | 1 |

## c) MAE pli par pli

| maille | protocole_arret | objectif | pli_1 | pli_2 | pli_3 | pli_4 | moyenne | ecart_type |
|---|---|---|---|---|---|---|---|---|
| heure | natif | poisson | 0.547 | 0.586 | 0.669 | 0.817 | 0.655 | 0.119 |
| heure | natif | tweedie_1.1 | 0.546 | 0.586 | 0.666 | 0.818 | 0.654 | 0.120 |
| heure | natif | tweedie_1.3 | 0.548 | 0.580 | 0.664 | 0.812 | 0.651 | 0.118 |
| heure | natif | tweedie_1.5 | 0.544 | 0.582 | 0.664 | 0.807 | 0.649 | 0.117 |
| heure | natif | tweedie_1.7 | 0.549 | 0.588 | 0.671 | 0.813 | 0.655 | 0.117 |

## d) Par produit

Zone morte de ±2 %.

| maille | protocole_arret | objectif | ameliore | degrade | egalise |
|---|---|---|---|---|---|
| heure | natif | tweedie_1.1 | 0 | 0 | 5 |
| heure | natif | tweedie_1.3 | 0 | 0 | 5 |
| heure | natif | tweedie_1.5 | 0 | 0 | 5 |
| heure | natif | tweedie_1.7 | 1 | 1 | 3 |

**MAE par produit et par objectif**

| produit | poisson | tweedie_1.1 | tweedie_1.3 | tweedie_1.5 | tweedie_1.7 |
|---|---|---|---|---|---|
| Virement émis vers un confrère | 0.811 | 0.809 | 0.811 | 0.814 | 0.820 |
| Virement émis vers AWB | 0.758 | 0.757 | 0.751 | 0.748 | 0.741 |
| Alimentation carte Floussy Propre | 0.674 | 0.673 | 0.669 | 0.664 | 0.675 |
| resiliation | 0.562 | 0.561 | 0.559 | 0.558 | 0.579 |
| distribution cash express | 0.469 | 0.469 | 0.465 | 0.463 | 0.462 |


---

## Reproductibilité

```bash
python -m src.models.run_objectifs --maille 15min --maille heure
```

Graine `42`. Exports : `data/processed/objectifs_*.csv`.
