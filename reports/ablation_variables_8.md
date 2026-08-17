# Étape 8.4 — Ablation des familles de variables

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


---

# Maille `15min`

## Familles inventoriées

| famille | n_variables | variables |
|---|---|---|
| calendaires | 15 | derniere_semaine_ramadan, distance_aid_adha, distance_aid_fitr, est_aid_adha, est_aid_fitr, est_ferie, est_lendemain_ferie, est_ramadan … |
| cycliques | 4 | creneau_cos, creneau_sin, jour_semaine_cos, jour_semaine_sin |
| decalages | 7 | lag_1, lag_1344, lag_2, lag_3, lag_4, lag_672, lag_96 |
| fenetres | 10 | ect_24, ect_4, ect_672, ect_96, moy_24, moy_4, moy_672, moy_96 … |
| produit | 1 | produit |
| tarifaires | 2 | jours_depuis_bascule, regime_tarifaire |
| temporelles | 8 | creneau, est_dimanche, est_weekend, jour_du_mois, jour_semaine, jours_avant_fin_mois, jours_depuis_debut_mois, mois |

**Jeu complet** : 47 variables, MAE non pondéré = **2.5598**.


## a) Coût du retrait, par famille

Trié du plus coûteux au moins coûteux. `coût > 0` = famille utile.

| famille retirée | n retirées | n restantes | MAE complet | MAE sans | coût | coût (%) | ± apparié | signal/bruit | concluant | plis dégradés | durée (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sans_decalages | 7 | 40 | 2.560 | 2.819 | 0.259 | 10.120 | 0.309 | 0.840 | 0 | 4 | 102.600 |
| sans_fenetres | 10 | 37 | 2.560 | 2.576 | 0.016 | 0.630 | 0.025 | 0.630 | 0 | 2 | 68.400 |
| sans_produit | 1 | 46 | 2.560 | 2.574 | 0.014 | 0.560 | 0.045 | 0.320 | 0 | 2 | 132.100 |
| sans_temporelles | 8 | 39 | 2.560 | 2.574 | 0.014 | 0.530 | 0.032 | 0.430 | 0 | 3 | 132.900 |
| sans_tarifaires | 2 | 45 | 2.560 | 2.568 | 0.008 | 0.310 | 0.020 | 0.390 | 0 | 2 | 111.900 |
| sans_calendaires | 15 | 32 | 2.560 | 2.564 | 0.004 | 0.170 | 0.029 | 0.150 | 0 | 2 | 9 581.200 |
| sans_cycliques | 4 | 43 | 2.560 | 2.542 | -0.017 | -0.680 | 0.054 | 0.320 | 0 | 1 | 147.600 |

**Familles dont l'apport est concluant** (signal/bruit ≥ 1) : **0 sur 7** — aucune.


## b) MAE par pli, variante par variante

La stabilité se lit ici : une famille dont le retrait dégrade trois plis sur quatre et en améliore un n'a pas le même statut qu'une famille qui dégrade partout.

| maille | variante | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| 15min | complet | 2.318 | 2.334 | 3.234 | 2.353 |
| 15min | sans_calendaires | 2.352 | 2.322 | 3.207 | 2.377 |
| 15min | sans_cycliques | 2.346 | 2.333 | 3.138 | 2.353 |
| 15min | sans_decalages | 2.473 | 2.429 | 3.954 | 2.421 |
| 15min | sans_fenetres | 2.366 | 2.359 | 3.228 | 2.350 |
| 15min | sans_produit | 2.397 | 2.323 | 3.212 | 2.364 |
| 15min | sans_tarifaires | 2.336 | 2.322 | 3.265 | 2.349 |
| 15min | sans_temporelles | 2.364 | 2.358 | 3.204 | 2.368 |

## c) Bilan par produit

Une famille peut améliorer la moyenne en dégradant la majorité des produits. Zone morte de ±2 %, celle de `run_model.confronter`.

| maille | famille_retiree | famille nuisible | famille utile | sans effet |
|---|---|---|---|---|
| 15min | sans_calendaires | 1 | 0 | 12 |
| 15min | sans_cycliques | 2 | 0 | 11 |
| 15min | sans_decalages | 0 | 5 | 8 |
| 15min | sans_fenetres | 1 | 4 | 8 |
| 15min | sans_produit | 1 | 1 | 11 |
| 15min | sans_tarifaires | 0 | 1 | 12 |
| 15min | sans_temporelles | 1 | 1 | 11 |

## d) Détail par produit et par famille


Produits dont le MAE bouge de plus de 2 % — 18 lignes sur 91.

| famille retirée | produit | MAE complet | MAE sans | coût | coût (%) |
|---|---|---|---|---|---|
| sans_decalages | versement propre | 6.269 | 7.838 | 1.569 | 25.030 |
| sans_decalages | retrait | 5.740 | 6.612 | 0.871 | 15.180 |
| sans_decalages | versement tiers | 1.535 | 1.950 | 0.414 | 27.000 |
| sans_temporelles | retrait | 5.740 | 6.044 | 0.303 | 5.280 |
| sans_decalages | mobile to mobile réception | 6.319 | 6.561 | 0.243 | 3.840 |
| sans_decalages | mobile to mobile emission | 6.319 | 6.561 | 0.242 | 3.830 |
| sans_fenetres | retrait | 5.740 | 5.939 | 0.198 | 3.450 |
| sans_tarifaires | versement tiers | 1.535 | 1.625 | 0.090 | 5.840 |
| sans_fenetres | Micro Paiement - Paiement commerçant Réception | 0.105 | 0.174 | 0.069 | 65.140 |
| sans_fenetres | Micro Paiement - Paiement commerçant Emission | 0.105 | 0.173 | 0.068 | 64.760 |
| sans_produit | versement tiers | 1.535 | 1.595 | 0.060 | 3.890 |
| sans_fenetres | CMI TO WALLET | 0.994 | 1.038 | 0.045 | 4.490 |
| sans_cycliques | versement tiers | 1.535 | 1.491 | -0.044 | -2.880 |
| sans_temporelles | versement tiers | 1.535 | 1.491 | -0.044 | -2.890 |
| sans_produit | versement propre | 6.269 | 6.137 | -0.132 | -2.100 |
| sans_calendaires | versement propre | 6.269 | 6.085 | -0.183 | -2.930 |
| sans_fenetres | versement propre | 6.269 | 5.992 | -0.277 | -4.420 |
| sans_cycliques | versement propre | 6.269 | 5.990 | -0.279 | -4.460 |

---

# Maille `heure`

## Familles inventoriées

| famille | n_variables | variables |
|---|---|---|
| calendaires | 15 | derniere_semaine_ramadan, distance_aid_adha, distance_aid_fitr, est_aid_adha, est_aid_fitr, est_ferie, est_lendemain_ferie, est_ramadan … |
| cycliques | 4 | creneau_cos, creneau_sin, jour_semaine_cos, jour_semaine_sin |
| decalages | 3 | lag_1, lag_168, lag_24 |
| fenetres | 10 | ect_12, ect_168, ect_24, ect_3, moy_12, moy_168, moy_24, moy_3 … |
| produit | 1 | produit |
| tarifaires | 2 | jours_depuis_bascule, regime_tarifaire |
| temporelles | 8 | creneau, est_dimanche, est_weekend, jour_du_mois, jour_semaine, jours_avant_fin_mois, jours_depuis_debut_mois, mois |

**Jeu complet** : 43 variables, MAE non pondéré = **0.6548**.


## a) Coût du retrait, par famille

Trié du plus coûteux au moins coûteux. `coût > 0` = famille utile.

| famille retirée | n retirées | n restantes | MAE complet | MAE sans | coût | coût (%) | ± apparié | signal/bruit | concluant | plis dégradés | durée (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sans_fenetres | 10 | 33 | 0.655 | 0.691 | 0.036 | 5.560 | 0.029 | 1.240 | 1 | 4 | 5.900 |
| sans_produit | 1 | 42 | 0.655 | 0.661 | 0.006 | 0.960 | 0.003 | 1.930 | 1 | 4 | 9.200 |
| sans_temporelles | 8 | 35 | 0.655 | 0.657 | 0.002 | 0.330 | 0.003 | 0.780 | 0 | 4 | 9.900 |
| sans_decalages | 3 | 40 | 0.655 | 0.656 | 0.001 | 0.190 | 0.002 | 0.750 | 0 | 3 | 9.200 |
| sans_calendaires | 15 | 28 | 0.655 | 0.656 | 0.001 | 0.130 | 0.005 | 0.170 | 0 | 2 | 9.600 |
| sans_cycliques | 4 | 39 | 0.655 | 0.656 | 0.001 | 0.120 | 0.002 | 0.360 | 0 | 2 | 9.300 |
| sans_tarifaires | 2 | 41 | 0.655 | 0.655 | 0.000 | 0.000 | 0.000 | — | 0 | 0 | 10.000 |

**Familles dont l'apport est concluant** (signal/bruit ≥ 1) : **2 sur 7** — sans_fenetres, sans_produit.


## b) MAE par pli, variante par variante

La stabilité se lit ici : une famille dont le retrait dégrade trois plis sur quatre et en améliore un n'a pas le même statut qu'une famille qui dégrade partout.

| maille | variante | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| heure | complet | 0.547 | 0.586 | 0.669 | 0.817 |
| heure | sans_calendaires | 0.546 | 0.587 | 0.677 | 0.814 |
| heure | sans_cycliques | 0.546 | 0.585 | 0.671 | 0.820 |
| heure | sans_decalages | 0.547 | 0.586 | 0.670 | 0.821 |
| heure | sans_fenetres | 0.552 | 0.610 | 0.712 | 0.891 |
| heure | sans_produit | 0.552 | 0.589 | 0.675 | 0.828 |
| heure | sans_tarifaires | 0.547 | 0.586 | 0.669 | 0.817 |
| heure | sans_temporelles | 0.549 | 0.586 | 0.669 | 0.823 |

## c) Bilan par produit

Une famille peut améliorer la moyenne en dégradant la majorité des produits. Zone morte de ±2 %, celle de `run_model.confronter`.

| maille | famille_retiree | famille utile | sans effet | famille nuisible |
|---|---|---|---|---|
| heure | sans_calendaires | 0 | 5 | 0 |
| heure | sans_cycliques | 0 | 5 | 0 |
| heure | sans_decalages | 0 | 5 | 0 |
| heure | sans_fenetres | 4 | 1 | 0 |
| heure | sans_produit | 2 | 3 | 0 |
| heure | sans_tarifaires | 0 | 5 | 0 |
| heure | sans_temporelles | 0 | 5 | 0 |

## d) Détail par produit et par famille


Produits dont le MAE bouge de plus de 2 % — 6 lignes sur 35.

| famille retirée | produit | MAE complet | MAE sans | coût | coût (%) |
|---|---|---|---|---|---|
| sans_fenetres | Alimentation carte Floussy Propre | 0.674 | 0.738 | 0.064 | 9.530 |
| sans_fenetres | resiliation | 0.562 | 0.623 | 0.060 | 10.710 |
| sans_fenetres | distribution cash express | 0.469 | 0.497 | 0.028 | 6.020 |
| sans_fenetres | Virement émis vers AWB | 0.758 | 0.776 | 0.018 | 2.420 |
| sans_produit | resiliation | 0.562 | 0.574 | 0.011 | 2.040 |
| sans_produit | distribution cash express | 0.469 | 0.480 | 0.011 | 2.430 |


---

## Reproductibilité

```bash
python -m src.models.run_ablation_variables --maille 15min --maille heure
```

Graine `42`. Exports : `data/processed/ablation_variables_*.csv`.
