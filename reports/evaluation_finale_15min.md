# Étape 12 — Évaluation finale du modèle 15 minutes sur le test scellé

**Stage PFA Wafacash Maroc — prévision de l'activité MyWafacash multi-produits**

> **Le test a été ouvert ici pour la première et unique fois.** Le modèle évalué
> est l'artefact **gelé** de l'étape 11 : il n'a pas été réentraîné, et son
> empreinte SHA-256 est identique avant et après l'évaluation.

**Ce rapport est une mesure, pas une sélection.** Aucun de ses chiffres ne doit
servir à choisir un modèle, un hyperparamètre ou une variable : ce serait
retransformer le test en jeu de validation, et le chiffre publié redeviendrait
optimiste sans qu'aucune métrique ne le signale.

---

## 1. Configuration du modèle évalué

| Élément | Valeur |
|---|---|
| Artefact | `models\final_15min.txt` |
| Empreinte SHA-256 | `0f464c8e45fc419b3cd621bff5ecdfee…` |
| Maille | `15min` |
| Périmètre | `produits_servis` (D-059/D-063) |
| Type | LightGBM global multi-produits |
| `objective` | `poisson` |
| `metric` | `l1` (protocole D-064) |
| `num_iterations` | **1100**, fixe |
| Arbres construits | **1100** |
| Arrêt anticipé | False |
| Validation terminale | False |
| `learning_rate` | 0.05 |
| `num_leaves` | 63 |
| `min_data_in_leaf` | 200 |
| `feature_fraction` | 0.8 |
| `bagging_fraction` | 0.8 |
| `bagging_freq` | 1 |
| `lambda_l2` | 1.0 |
| Graine | 42 |

## 2. Période d'entraînement

**2025-01-15 → 2026-05-17** — 486 jours,
601,944 lignes.

Le début au 2025-01-15 et non au 2025-01-01 vient de la profondeur du
décalage le plus long (`lag_1344`, 14 jours) : les premières journées n'ont pas
de variables décalées complètes et ne figurent pas dans le jeu de variables de
l'étape 5.

## 3. Période du test

**2026-05-18T00:00:00 → 2026-07-27T00:00:00** —
71 jours.

| Contrôle | Résultat |
|---|---|
| `min(date test)` ≥ 2026-05-18 | ✅ 2026-05-18T00:00:00 |
| `max(date test)` ≤ 2026-07-27 | ✅ 2026-07-27T00:00:00 |
| `max(date dév.)` < `min(date test)` | ✅ écart 24.0 h |

## 4. Volumétrie

| Élément | Valeur |
|---|---|
| Lignes de test | **88,431** |
| Jours de test | 71 |
| Produits | **13** |
| Variables | **47** |

Produits évalués : `CMI TO WALLET`, `Micro Paiement - Paiement commerçant Emission`, `Micro Paiement - Paiement commerçant Réception`, `Paiment facture`, `emission cash express`, `mobile to mobile Réception Confrère`, `mobile to mobile emission`, `mobile to mobile emission Confrère`, `mobile to mobile réception`, `payement binga`, `retrait`, `versement propre`, `versement tiers`.

---

## 7. Métriques globales

Convention d'agrégation : **moyenne non pondérée sur les produits actifs**,
identique à celle du backtesting (étape 10). Chaque produit compte pour un ;
c'est la seule agrégation qui rende le chiffre du test comparable à celui du
développement.

| modele | mae | rmse | mase | rmsse | biais | deviance_poisson |
|---|---|---|---|---|---|---|
| LightGBM final | 2.086 | 3.667 | 0.611 | 0.937 | -0.084 | 1.248 |

> **Le SMAPE n'est pas calculé.** Il n'appartient pas au protocole du projet,
> qui l'a explicitement écarté : indéfini quand prévu et réel sont tous deux
> nuls (20 % des points à 15 minutes) et saturé à 200 % dès que l'un des deux
> l'est. L'ajouter pour la seule évaluation finale reviendrait à inventer une
> métrique après avoir vu les résultats.

### Les deux agrégations

Les deux sont publiées parce qu'elles ne disent pas la même chose, et qu'une
seule serait toujours l'argument le plus flatteur : `non_ponderee` mesure la
performance **méthodologique** (la méthode marche-t-elle sur des séries
variées ?), `ponderee_volume` la performance **métier** (les gros produits
pèsent ce qu'ils pèsent).

| agregation | mae | rmse | mase | rmsse | biais | deviance_poisson |
|---|---|---|---|---|---|---|
| non_ponderee | 2.086 | 3.667 | 0.611 | 0.937 | -0.084 | 1.248 |
| ponderee_volume | 4.533 | 8.549 | 0.495 | 0.795 | -0.225 | 1.969 |

### Dénominateurs du MASE et du RMSSE

Le dénominateur est le **MAE du naïf saisonnier calculé sur la période
d'entraînement**, produit par produit — jamais sur la période évaluée. C'est la
règle du projet (`metrics.denominateur_mase`), et c'est ce qui rend le MASE du
test directement comparable à celui du backtesting : les deux divisent par le
même nombre. Le calculer sur le test changerait de dénominateur et rendrait la
comparaison des deux chiffres trompeuse.

Période saisonnière à 15 minutes : **672 créneaux** (une semaine). Les
dénominateurs produit par produit figurent dans le tableau de la section 8,
colonne `denominateur_mase`, avec leur statut.

---

## 8. Métriques par produit

Verdict de **lecture** : `performant` si MASE < 1 — le modèle fait mieux
que le naïf saisonnier sur ce produit. C'est une convention de présentation
destinée à empêcher qu'un mauvais produit disparaisse derrière la moyenne ; elle
n'écarte aucun produit et ne sélectionne rien.

| produit | n_evalues | moyenne_reelle | mae | mase | rmsse | biais | biais_relatif_pct | rmse | deviance_poisson | denominateur_mase | statut_denominateur | metrique_principale | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Micro Paiement - Paiement commerçant Réception | 6 806 | 0.002 | 0.003 | 0.006 | 0.087 | 0.000 | 0.930 | 0.042 | 0.018 | 0.481 | exploitable | mase | performant |
| Micro Paiement - Paiement commerçant Emission | 6 806 | 0.002 | 0.003 | 0.006 | 0.087 | 0.000 | 1.780 | 0.042 | 0.018 | 0.481 | exploitable | mase | performant |
| retrait | 6 806 | 32.112 | 4.462 | 0.090 | 0.245 | -0.379 | -1.180 | 12.127 | 1.643 | 49.414 | exploitable | mase | performant |
| versement propre | 6 806 | 16.470 | 2.980 | 0.352 | 0.657 | -0.200 | -1.220 | 5.567 | 1.319 | 8.472 | exploitable | mase | performant |
| versement tiers | 6 806 | 0.942 | 0.587 | 0.353 | 0.616 | -0.001 | -0.150 | 1.024 | 0.710 | 1.665 | exploitable | mase | performant |
| mobile to mobile réception | 6 738 | 29.069 | 5.844 | 0.604 | 0.947 | -0.192 | -0.660 | 9.167 | 2.509 | 9.678 | exploitable | mase | performant |
| mobile to mobile emission | 6 738 | 29.069 | 5.844 | 0.604 | 0.947 | -0.196 | -0.680 | 9.168 | 2.510 | 9.677 | exploitable | mase | performant |
| CMI TO WALLET | 6 806 | 1.458 | 0.944 | 0.619 | 0.824 | -0.006 | -0.440 | 1.257 | 1.133 | 1.525 | exploitable | mase | performant |
| mobile to mobile Réception Confrère | 6 806 | 2.062 | 1.084 | 0.833 | 1.202 | 0.013 | 0.620 | 1.564 | 1.115 | 1.301 | exploitable | mase | performant |
| mobile to mobile emission Confrère | 6 806 | 1.468 | 1.046 | 0.864 | 1.365 | 0.065 | 4.390 | 1.651 | 1.399 | 1.210 | exploitable | mase | performant |
| emission cash express | 6 806 | 0.471 | 0.481 | 1.026 | 1.641 | -0.002 | -0.460 | 0.769 | 0.861 | 0.469 | exploitable | mase | faible |
| payement binga | 6 806 | 4.639 | 1.909 | 1.218 | 1.704 | -0.054 | -1.180 | 2.671 | 1.491 | 1.567 | exploitable | mase | faible |
| Paiment facture | 6 806 | 4.745 | 1.933 | 1.369 | 1.855 | -0.141 | -2.960 | 2.620 | 1.505 | 1.412 | exploitable | mase | faible |

**Lecture : 10 produit(s) performant(s) (MASE < 1),
3 faible(s) sur 13.**

---

## 9. Comparaison aux baselines du projet

Les cinq références sont celles **déjà définies** par le projet
(`config.baselines.liste`), évaluées sur exactement le même test, les mêmes
lignes et les mêmes dénominateurs. Aucune baseline n'a été créée pour cette
étape.

`gain_*_pct` positif = le LightGBM **réduit** l'erreur par rapport à la baseline.

| modele | mae | rmse | mase | rmsse | biais | deviance_poisson | gain_mae_pct | gain_rmse_pct | gain_mase_pct | gain_rmsse_pct |
|---|---|---|---|---|---|---|---|---|---|---|
| zero | 9.424 | 16.258 | 1.558 | 2.360 | -9.424 | 442.975 | 77.860 | 77.450 | 60.780 | 60.310 |
| persistance | 2.553 | 4.494 | 0.747 | 1.200 | -0.004 | 7.317 | 18.290 | 18.410 | 18.240 | 21.920 |
| naif_saisonnier | 6.044 | 12.241 | 0.958 | 1.586 | 0.184 | 23.608 | 65.490 | 70.050 | 36.190 | 40.920 |
| moyenne_mobile_4s | 5.268 | 9.923 | 0.815 | 1.303 | 0.707 | 7.059 | 60.400 | 63.050 | 25.030 | 28.090 |
| lightgbm_final | 2.086 | 3.667 | 0.611 | 0.937 | -0.084 | 1.248 | 0.000 | 0.000 | 0.000 | 0.000 |

La baseline qui **décide** est `moyenne_mobile_4s` : c'est l'outil affiché
aujourd'hui par le pilotage interne. Un modèle qui ne la bat pas n'a aucune
justification opérationnelle, quelles que soient ses autres métriques.

### Produit par produit, contre `moyenne_mobile_4s`

Un modèle peut améliorer la moyenne en dégradant la majorité des produits : la
règle de décision du projet impose de le voir (D-026).

| produit | mae_modele | mase_modele | mae_baseline | mase_baseline | delta_mae | gain_mae_pct | modele_gagne |
|---|---|---|---|---|---|---|---|
| retrait | 4.462 | 0.090 | 36.214 | 0.733 | -31.752 | 87.680 | 1 |
| versement propre | 2.980 | 0.352 | 4.668 | 0.551 | -1.688 | 36.160 | 1 |
| mobile to mobile réception | 5.844 | 0.604 | 9.056 | 0.936 | -3.212 | 35.470 | 1 |
| mobile to mobile emission | 5.844 | 0.604 | 9.056 | 0.936 | -3.212 | 35.460 | 1 |
| mobile to mobile emission Confrère | 1.046 | 0.864 | 1.353 | 1.118 | -0.307 | 22.700 | 1 |
| mobile to mobile Réception Confrère | 1.084 | 0.833 | 1.333 | 1.024 | -0.249 | 18.670 | 1 |
| payement binga | 1.909 | 1.218 | 2.283 | 1.457 | -0.374 | 16.380 | 1 |
| Paiment facture | 1.933 | 1.369 | 2.243 | 1.588 | -0.310 | 13.820 | 1 |
| versement tiers | 0.587 | 0.353 | 0.669 | 0.402 | -0.082 | 12.260 | 1 |
| CMI TO WALLET | 0.944 | 0.619 | 1.061 | 0.696 | -0.117 | 11.020 | 1 |
| emission cash express | 0.481 | 1.026 | 0.538 | 1.148 | -0.057 | 10.580 | 1 |
| Micro Paiement - Paiement commerçant Réception | 0.003 | 0.006 | 0.002 | 0.004 | 0.001 | -53.530 | 0 |
| Micro Paiement - Paiement commerçant Emission | 0.003 | 0.006 | 0.002 | 0.004 | 0.001 | -54.170 | 0 |

**11 produit(s) sur 13 où le modèle bat la baseline métier.**


---

## 10. Comparaison au backtesting (étape 10)

C'est la question de la **généralisation** : la performance observée pendant le
développement se retrouve-t-elle hors échantillon ?

Les deux colonnes sont comparables parce qu'elles partagent la convention
d'agrégation (moyenne non pondérée sur les produits actifs) et la règle du
dénominateur du MASE (calculé sur l'entraînement). Elles ne sont pas pour autant
identiques par construction : le backtesting moyenne **11 fenêtres de 28 jours**
à l'intérieur du développement, le test est une **période unique de 71 jours**
qui suit l'entraînement. Un écart n'est donc pas mécaniquement un défaut de
généralisation — il peut refléter la difficulté propre de la période de test.

`ecart` positif = le test est **plus élevé** que le backtesting (donc pire, sauf
pour le biais dont seul le signe et l'amplitude comptent).

| metrique | backtesting_10 | test_final | ecart | ecart_pct |
|---|---|---|---|---|
| mae | 2.403 | 2.086 | -0.317 | -13.190 |
| mase | 0.856 | 0.611 | -0.245 | -28.610 |
| rmsse | 1.569 | 0.937 | -0.632 | -40.300 |
| biais | -0.105 | -0.084 | 0.021 | -19.720 |
| rmse | 5.230 | 3.667 | -1.563 | -29.890 |
| deviance_poisson | 1.988 | 1.248 | -0.740 | -37.200 |

---

## 11. Analyse du biais

Le biais était déjà la réserve principale de la comparaison Poisson/Tweedie
(étape 8.5 : Tweedie améliorait le MAE de 3 % en dégradant le biais de 80 %).
**Cette section est uniquement diagnostique** — aucun recalage n'est appliqué.
Corriger un biais après avoir vu le test reviendrait à ajuster le modèle sur le
test.

| Indicateur | Valeur |
|---|---|
| Biais moyen (non pondéré) | **-0.0843** |
| Biais médian | -0.0063 |
| Biais pondéré par le volume | -0.2253 |
| Biais relatif moyen | -0.09 % |
| Produits sous-estimés | **9 / 13** (69.2 %) |
| Produits surestimés | **4 / 13** (30.8 %) |
| Biais relatif > 10.0 % | 0 produit(s) |
| Amplitude du biais relatif | -2.96 % → 4.39 % |

Le biais relatif rapporte le biais absolu à la moyenne réelle du produit : un
biais de −0,5 transaction est négligeable sur un produit à 50 par créneau et
rédhibitoire sur un produit à 0,8.

| produit | moyenne_reelle | biais | biais_relatif_pct | sens |
|---|---|---|---|---|
| retrait | 32.112 | -0.379 | -1.180 | sous-estime |
| versement propre | 16.470 | -0.200 | -1.220 | sous-estime |
| mobile to mobile emission | 29.069 | -0.196 | -0.680 | sous-estime |
| mobile to mobile réception | 29.069 | -0.192 | -0.660 | sous-estime |
| Paiment facture | 4.745 | -0.141 | -2.960 | sous-estime |
| payement binga | 4.639 | -0.054 | -1.180 | sous-estime |
| CMI TO WALLET | 1.458 | -0.006 | -0.440 | sous-estime |
| emission cash express | 0.471 | -0.002 | -0.460 | sous-estime |
| versement tiers | 0.942 | -0.001 | -0.150 | sous-estime |
| Micro Paiement - Paiement commerçant Réception | 0.002 | 0.000 | 0.930 | surestime |
| Micro Paiement - Paiement commerçant Emission | 0.002 | 0.000 | 1.780 | surestime |
| mobile to mobile Réception Confrère | 2.062 | 0.013 | 0.620 | surestime |
| mobile to mobile emission Confrère | 1.468 | 0.065 | 4.390 | surestime |

---

## 12. Analyse temporelle

Découpage par **semaine calendaire** : une dizaine de points sur
71 jours — assez pour voir une dérive, assez peu pour rester
lisible. Le dénominateur du MASE reste celui du développement, identique pour
toutes les périodes : le faire varier d'une semaine à l'autre rendrait les MASE
hebdomadaires incomparables entre eux.

`gain_mae_pct` compare le modèle à `moyenne_mobile_4s` **sur la même semaine**.

| periode | n_jours | n_lignes | mae | rmse | mase | rmsse | biais | deviance_poisson | mae_moyenne_mobile_4s | gain_mae_pct |
|---|---|---|---|---|---|---|---|---|---|---|
| 2026-05-18 | 7 | 8 648 | 2.885 | 5.002 | 0.767 | 1.152 | -0.551 | 1.568 | 8.617 | 66.520 |
| 2026-05-25 | 7 | 8 736 | 2.185 | 3.662 | 0.670 | 1.000 | 0.175 | 1.383 | 9.201 | 76.260 |
| 2026-06-01 | 7 | 8 736 | 2.645 | 4.501 | 0.720 | 1.087 | 0.158 | 1.760 | 4.930 | 46.360 |
| 2026-06-08 | 7 | 8 736 | 1.888 | 2.942 | 0.578 | 0.865 | -0.106 | 1.061 | 4.065 | 53.560 |
| 2026-06-15 | 7 | 8 712 | 1.968 | 3.070 | 0.636 | 0.967 | -0.185 | 1.213 | 4.901 | 59.850 |
| 2026-06-22 | 7 | 8 736 | 2.159 | 3.251 | 0.697 | 1.023 | -0.158 | 1.272 | 4.171 | 48.230 |
| 2026-06-29 | 7 | 8 736 | 3.456 | 6.567 | 0.831 | 1.297 | -0.295 | 2.272 | 10.314 | 66.490 |
| 2026-07-06 | 7 | 8 736 | 2.710 | 4.610 | 0.746 | 1.123 | 0.038 | 1.487 | 4.941 | 45.160 |
| 2026-07-13 | 7 | 8 671 | 1.832 | 2.746 | 0.594 | 0.875 | 0.023 | 1.041 | 3.915 | 53.210 |
| 2026-07-20 | 7 | 8 736 | 1.663 | 2.477 | 0.553 | 0.835 | -0.002 | 0.979 | 4.298 | 61.300 |
| 2026-07-27 | 1 | 1 248 | 2.000 | 2.970 | 0.720 | 1.034 | -0.404 | 1.088 | 4.778 | 58.140 |

**11 semaine(s) gagnée(s) sur 11**,
gain compris entre 45.16 % et 76.26 %.

---

## 13. Limites

1. **Une seule période de test.** 71 jours, non répétables : le chiffre publié
   porte l'aléa propre de cette fenêtre. Le backtesting, avec ses 11 fenêtres,
   reste la meilleure estimation de la performance *moyenne* ; le test dit ce
   qui s'est passé sur *cette* période.
2. **Le test couvre l'Aïd al-Adha (27-28 mai) et Aouel Moharram (17 juin).** Ces
   événements sont représentés dans l'entraînement, mais une seule fois chacun
   par an : leur effet est appris sur peu d'observations.
3. **Le dénominateur du MASE vient du développement.** C'est la règle du projet
   et la condition de la comparabilité, mais elle implique que le MASE du test
   mesure la performance *relative à la difficulté du développement*, pas à
   celle du test.
4. **Les créneaux masqués sont exclus**, jamais comptés comme des zéros. La part
   exclue figure dans le tableau par produit (`n_cible_masquee`) : un masque
   large embellirait mécaniquement les scores en retirant du dénominateur les
   périodes difficiles.
5. **Aucune ré-optimisation n'est permise à partir de ces résultats.** Ils sont
   une mesure finale. Les utiliser pour sélectionner quoi que ce soit
   transformerait le test en jeu de validation.

---

## 14. Reproductibilité

```bash
python -m src.models.evaluate_final --je-confirme-evaluation-finale
```

Ce module **n'entraîne rien** : aucun appel à `lgb.train`, à
`lightgbm_model.entrainer` ni à `run_final.entrainer_final`. Le booster est relu
depuis le disque et sert uniquement à prédire. L'empreinte SHA-256 du fichier est
prise avant et après l'évaluation et comparée :
**True**.

Exports : `data/processed/evaluation_finale_*.csv`.
