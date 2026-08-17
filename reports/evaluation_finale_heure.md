# Évaluation finale — Modèle C

**Stage PFA Wafacash Maroc — prévision de l'activité MyWafacash multi-produits**

> **Le test a été ouvert ici pour la première et unique fois pour le modèle C.**
> Le modèle évalué est l'artefact **gelé** de l'étape 13 : il n'a pas été
> réentraîné, et son empreinte SHA-256 est identique avant et après l'évaluation.

**Ce rapport est une mesure, pas une sélection.** Aucun de ses chiffres ne doit
servir à choisir un modèle, un hyperparamètre ou une variable : ce serait
retransformer le test en jeu de validation, et le chiffre publié redeviendrait
optimiste sans qu'aucune métrique ne le signale.

---

## 1. Objectif

Mesurer, une fois et définitivement, la performance hors échantillon du modèle C
sur la période scellée **2026-05-18 → 2026-07-27**, et la confronter à la
baseline métier du projet ainsi qu'aux résultats de backtesting obtenus pendant
le développement.

Cette étape ne cherche ni à améliorer le modèle, ni à choisir entre plusieurs
configurations. Le modèle C est gelé ; le chiffre obtenu ici est son résultat
officiel, quel qu'il soit.

## 2. Modèle évalué

**C — modèle final horaire**, LightGBM global multi-produits sous perte de
Poisson, servant les 5 produits dont la maille de service est l'heure.

| Élément | Valeur |
|---|---|
| Artefact | `models/final_heure.txt` |
| Métadonnées | `models/final_heure_metadonnees.json` |
| Entraîné le | 2026-08-15T18:06:58+00:00 |
| Maille | `heure` |
| Périmètre | `produits_servis` (D-059) |

## 3. Configuration gelée

| Élément | Valeur |
|---|---|
| `objective` | `poisson` |
| `metric` | `l1` (D-064) |
| `num_iterations` | **300**, fixe |
| Arbres réellement présents | **300** |
| Arrêt anticipé | False |
| Validation terminale | False |
| Variables | **43** |
| Produits | **5** |
| `learning_rate` | 0.05 |
| `num_leaves` | 63 |
| `min_data_in_leaf` | 200 |
| `feature_fraction` | 0.8 |
| `bagging_fraction` | 0.8 |
| `bagging_freq` | 1 |
| `lambda_l2` | 1.0 |
| Graine | 42 |
| Période d'entraînement | **2025-01-08 → 2026-05-17** (495 jours, 59,400 lignes) |

Le nombre d'itérations n'a pas été choisi sur le test : il vient du backtesting
horaire préparatoire sur les 4 plis officiels, sous la règle pré-enregistrée du
modèle A (regret moyen minimal sur `mae_projet`). Regret moyen 0,176 %, regret
max 0,615 %.

## 4. Vérification SHA-256 pré-test

Le condensat a été calculé **avant** toute lecture du test, et comparé à celui
publié dans les métadonnées au moment du gel.

```
PRE-TEST CHECK
----------------
SHA          : OK   a509187c18af12e3be8241670dd83558b6f40fb5381bbc0889be685f1a396716
Features     : OK   43 / 43
Ordre        : OK   contrat run_final_heure.FEATURES_ATTENDUES_HEURE
Arbres       : OK   300 / 300
Objective    : OK   poisson
Dates        : OK   début du test = 2026-05-18
Métadonnées  : OK   fiche et booster décrivent le même modèle
```

Le contrôle de l'ordre des variables n'est pas un excès de zèle : les modèles A
et C partagent 30 noms de variables sur leurs 30 premières positions **mais pas
leur ordre** — `creneau` est en 2ᵉ position à l'heure et en 4ᵉ à 15 minutes.
LightGBM stocke ses variables par position ; un jeu servi dans le mauvais ordre
prédirait faux sans lever la moindre erreur.

## 5. Périmètre du test

**2026-05-18T00:00:00 → 2026-07-27T00:00:00** — 71 jours,
**8,520 lignes**, **5 produits**.

| Contrôle | Résultat |
|---|---|
| `min(date test)` ≥ 2026-05-18 | ✅ 2026-05-18T00:00:00 |
| `max(date test)` ≤ 2026-07-27 | ✅ 2026-07-27T00:00:00 |
| `max(date dév.)` < `min(date test)` | ✅ écart 24.0 h |
| Produits hors maille horaire | ✅ aucun |
| Produits batch | ✅ aucun |

Produits évalués : `Alimentation carte Floussy Propre`, `Virement émis vers AWB`, `Virement émis vers un confrère`, `distribution cash express`, `resiliation`.

## 6. Ouverture du test

> **Le test final est ouvert à partir de cette étape uniquement.**

L'ouverture passe par le mécanisme officiel du projet,
`data_preparation.charger_test`, qui exige une confirmation explicite
(`je_confirme_evaluation_finale=True`) et journalise le motif de chaque appel.
Aucun second mécanisme de chargement n'a été créé pour cette étape.

Le modèle C n'avait jamais vu ce test : `run_final_heure` n'appelle jamais
`charger_test`, et son garde-fou `verifier_hors_test` a été franchi à chaque
étape de l'entraînement. Les métadonnées du gel portent
`test_scelle.test_ouvert = false`.

## 7. Méthodologie

**Les variables du test sont construites par le pipeline qui a servi à
l'entraînement**, sans aucune modification : `charger_variables` lit le même
Parquet horaire, `colonnes_explicatives` rend les mêmes 43 colonnes,
et `run_final_heure.verifier_features_heure` — le contrôle de l'étape 13,
appelé et non recopié — vérifie noms **et** ordre. Aucune variable n'a été
ajoutée : ni `ratio_*`, ni `delta_*`, ni interaction Ramadan × créneau.

**Contrôle d'horizon.** Les 3 variables retardées du test ont été
reconstruites depuis le passé de la cible et confrontées aux colonnes présentes :
aucun écart. `lag_k(t)` porte bien `y(t−k)`, jamais `y(t+1)`. C'est une
vérification de cohérence de l'évaluation, pas une modification du feature
engineering.

**Métriques.** Toutes viennent de `src.evaluation.metrics`, inchangé — mêmes
définitions que les baselines (6a), l'ablation (6c) et le backtesting horaire.
Le dénominateur du MASE et du RMSSE est le MAE du naïf saisonnier calculé **sur
la période d'entraînement**, produit par produit : c'est ce qui rend le MASE du
test comparable à celui du backtesting.

**Le sMAPE n'est pas calculé.** Il n'appartient pas au protocole du projet, qui
l'a explicitement écarté (indéfini quand prévu et réel sont tous deux nuls,
saturé à 200 % dès que l'un des deux l'est). L'ajouter pour la seule évaluation
finale reviendrait à inventer une métrique après avoir vu le test.

## 8. Métriques globales

Convention d'agrégation officielle : **`mae_projet`, moyenne non pondérée sur
les produits actifs** (D-026). Chaque produit compte pour un. C'est la seule
agrégation qui rende le chiffre du test comparable à celui du backtesting, et
c'est celle qui a servi à toutes les décisions du projet.

| modele | mae | rmse | mase | rmsse | biais | deviance_poisson |
|---|---|---|---|---|---|---|
| modèle C | 0.694 | 1.051 | 1.212 | 1.824 | 0.020 | 1.040 |

### Les deux agrégations

Les deux sont publiées parce qu'elles ne disent pas la même chose, et qu'une
seule serait toujours l'argument le plus flatteur : `non_ponderee` mesure la
performance **méthodologique** (la méthode marche-t-elle sur des séries
variées ?), `ponderee_volume` la performance **métier** (les gros produits pèsent
ce qu'ils pèsent).

**La métrique officielle du protocole reste `non_ponderee`.** La version pondérée
est donnée pour information ; elle ne se substitue pas au critère.

| agregation | mae | rmse | mase | rmsse | biais | deviance_poisson |
|---|---|---|---|---|---|---|
| non_ponderee | 0.694 | 1.051 | 1.212 | 1.824 | 0.020 | 1.040 |
| ponderee_volume | 0.825 | 1.224 | 1.636 | 2.406 | 0.033 | 1.179 |

## 9. Résultats par produit

Verdict de **lecture** : `performant` si MASE < 1 — le modèle fait mieux
que le naïf saisonnier sur ce produit. C'est une convention de présentation
destinée à empêcher qu'un mauvais produit disparaisse derrière la moyenne ; elle
n'écarte aucun produit et ne sélectionne rien. **Aucun produit n'est masqué.**

| produit | n_evalues | moyenne_reelle | mae | mase | rmsse | biais | biais_relatif_pct | rmse | deviance_poisson | denominateur_mase | statut_denominateur | metrique_principale | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Virement émis vers un confrère | 1 704 | 0.626 | 0.608 | 0.629 | 0.860 | 0.027 | 4.310 | 0.831 | 1.005 | 0.966 | exploitable | mase | performant |
| resiliation | 1 704 | 0.651 | 0.482 | 0.709 | 1.381 | 0.000 | 0.040 | 0.938 | 0.655 | 0.679 | exploitable | mase | performant |
| Virement émis vers AWB | 1 704 | 0.738 | 0.628 | 0.734 | 1.098 | 0.003 | 0.370 | 0.940 | 0.984 | 0.856 | exploitable | mase | performant |
| distribution cash express | 1 704 | 0.548 | 0.535 | 1.043 | 1.581 | -0.001 | -0.200 | 0.811 | 0.958 | 0.513 | exploitable | mase | faible |
| Alimentation carte Floussy Propre | 1 704 | 1.701 | 1.216 | 2.943 | 4.200 | 0.071 | 4.200 | 1.735 | 1.600 | 0.413 | exploitable | mase | faible |

**Lecture : 3 produit(s) performant(s) (MASE < 1),
2 faible(s) sur 5.**

### Distribution des erreurs par produit

Le MAE est une moyenne : il ne dit pas si l'erreur vient d'un écart constant ou
de quelques créneaux très manqués. Les quantiles le disent.

| produit | n | erreur_q01 | erreur_q05 | erreur_q25 | erreur_q50 | erreur_q75 | erreur_q95 | erreur_q99 | erreur_abs_moyenne | erreur_abs_q95 | erreur_abs_max |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Alimentation carte Floussy Propre | 1 704 | -5.829 | -3.146 | -0.588 | 0.218 | 1.099 | 2.437 | 3.369 | 1.216 | 3.483 | 10.036 |
| Virement émis vers AWB | 1 704 | -3.494 | -1.679 | -0.302 | 0.108 | 0.510 | 1.205 | 1.598 | 0.628 | 1.724 | 9.293 |
| Virement émis vers un confrère | 1 704 | -2.701 | -1.563 | -0.344 | 0.135 | 0.527 | 1.124 | 1.556 | 0.608 | 1.716 | 3.950 |
| distribution cash express | 1 704 | -2.944 | -1.607 | -0.081 | 0.100 | 0.339 | 1.169 | 1.408 | 0.535 | 1.656 | 6.418 |
| resiliation | 1 704 | -3.293 | -1.845 | 0.005 | 0.009 | 0.173 | 1.433 | 2.109 | 0.482 | 2.095 | 7.368 |
| TOUS | 8 520 | -3.871 | -1.878 | -0.229 | 0.096 | 0.511 | 1.469 | 2.509 | 0.694 | 2.292 | 10.036 |

## 10. Comparaison avec la baseline

Les baselines sont celles **déjà définies** par le projet
(`config.baselines.liste`), évaluées sur exactement le même test, les mêmes
lignes et les mêmes dénominateurs. **Aucune baseline n'a été créée ni recalibrée
sur le test** : leurs prévisions sont calculées en passe strict par
`baseline.calculer_baselines`.

`gain_*_pct` positif = le modèle C **réduit** l'erreur par rapport à la baseline.

| modele | mae | rmse | mase | rmsse | biais | deviance_poisson | gain_mae_pct | gain_rmse_pct | gain_mase_pct | gain_rmsse_pct |
|---|---|---|---|---|---|---|---|---|---|---|
| zero | 0.853 | 1.515 | 1.531 | 2.656 | -0.853 | 35.181 | 18.630 | 30.640 | 20.840 | 31.330 |
| persistance | 0.865 | 1.432 | 1.525 | 2.477 | 0.001 | 11.254 | 19.770 | 26.590 | 20.510 | 26.360 |
| naif_saisonnier | 0.918 | 1.510 | 1.607 | 2.608 | 0.019 | 11.981 | 24.450 | 30.390 | 24.580 | 30.050 |
| moyenne_mobile_4s | 0.783 | 1.200 | 1.360 | 2.070 | 0.049 | 2.673 | 11.410 | 12.410 | 10.920 | 11.900 |
| modele_C | 0.694 | 1.051 | 1.212 | 1.824 | 0.020 | 1.040 | 0.000 | 0.000 | 0.000 | 0.000 |

La baseline qui **décide** est `moyenne_mobile_4s` : c'est l'outil affiché
aujourd'hui par le pilotage interne, et c'est la référence qui a servi à
l'ablation 6c horaire. Un modèle qui ne la bat pas n'a aucune justification
opérationnelle, quelles que soient ses autres métriques.

### Produit par produit, contre `moyenne_mobile_4s`

Un modèle peut améliorer la moyenne en dégradant la majorité des produits : la
règle de décision du projet impose de le voir (D-026).

| produit | mae_modele | mase_modele | rmse_modele | biais_modele | mae_baseline | mase_baseline | rmse_baseline | biais_baseline | gain_mae_pct | gain_mase_pct | gain_rmse_pct | delta_mae | delta_biais | modele_gagne |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| resiliation | 0.482 | 0.709 | 0.938 | 0.000 | 0.567 | 0.835 | 1.114 | 0.034 | 15.070 | 15.070 | 15.790 | -0.085 | -0.033 | 1 |
| Virement émis vers AWB | 0.628 | 0.734 | 0.940 | 0.003 | 0.720 | 0.841 | 1.087 | 0.037 | 12.740 | 12.740 | 13.570 | -0.092 | -0.034 | 1 |
| Virement émis vers un confrère | 0.608 | 0.629 | 0.831 | 0.027 | 0.692 | 0.716 | 0.951 | 0.068 | 12.100 | 12.100 | 12.640 | -0.084 | -0.041 | 1 |
| distribution cash express | 0.535 | 1.043 | 0.811 | -0.001 | 0.592 | 1.154 | 0.923 | 0.048 | 9.660 | 9.660 | 12.170 | -0.057 | -0.047 | 1 |
| Alimentation carte Floussy Propre | 1.216 | 2.943 | 1.735 | 0.071 | 1.345 | 3.255 | 1.924 | 0.060 | 9.570 | 9.570 | 9.810 | -0.129 | 0.012 | 1 |

**5 produit(s) sur 5 où le modèle C bat la baseline métier.**


## 11. Analyse des erreurs

Cette section est **diagnostique uniquement**. Aucun recalage n'est appliqué :
corriger après avoir vu le test reviendrait à ajuster le modèle sur le test.

### A. Biais global et par produit

Le biais était déjà le critère qui a tranché la sélection finale des modèles, et
la réserve principale de la comparaison Poisson/Tweedie. Il est mesuré ici, et
seulement mesuré.


| Indicateur | Valeur |
|---|---|
| Biais moyen (non pondéré) | **0.0201** |
| Biais médian | 0.0027 |
| Biais pondéré par le volume | 0.0328 |
| Biais relatif moyen | 1.74 % |
| Produits sous-estimés | **1 / 5** (20.0 %) |
| Produits surestimés | **4 / 5** (80.0 %) |
| Biais relatif > 10.0 % | 0 produit(s) |
| Amplitude du biais relatif | -0.2 % → 4.31 % |

Le biais relatif rapporte le biais absolu à la moyenne réelle du produit : un
biais de −0,5 transaction est négligeable sur un produit à 50 par créneau et
rédhibitoire sur un produit à 0,8.

| produit | moyenne_reelle | biais | biais_relatif_pct | sens |
|---|---|---|---|---|
| distribution cash express | 0.548 | -0.001 | -0.200 | sous-estime |
| resiliation | 0.651 | 0.000 | 0.040 | surestime |
| Virement émis vers AWB | 0.738 | 0.003 | 0.370 | surestime |
| Virement émis vers un confrère | 0.626 | 0.027 | 4.310 | surestime |
| Alimentation carte Floussy Propre | 1.701 | 0.071 | 4.200 | surestime |

### B. Performance sur `y = 0` et sur `y > 0`

Les deux régimes ne posent pas la même question : sur `y = 0` l'erreur est la
prévision elle-même (une fausse alerte), sur `y > 0` elle mesure la capacité à
restituer le volume. La perte de Poisson équilibre les deux ; la ventilation dit
où le compromis s'est placé.

| produit | regime | n | part_pct | reel_moyen | prevu_moyen | mae | biais |
|---|---|---|---|---|---|---|---|
| Alimentation carte Floussy Propre | y = 0 | 623 | 36.560 | 0.000 | 0.979 | 0.979 | 0.979 |
| Alimentation carte Floussy Propre | y > 0 | 1 081 | 63.440 | 2.681 | 2.229 | 1.352 | -0.452 |
| TOUS | y = 0 | 4 901 | 57.520 | 0.000 | 0.461 | 0.461 | 0.461 |
| TOUS | y > 0 | 3 619 | 42.480 | 2.007 | 1.431 | 1.010 | -0.576 |
| Virement émis vers AWB | y = 0 | 972 | 57.040 | 0.000 | 0.459 | 0.459 | 0.459 |
| Virement émis vers AWB | y > 0 | 732 | 42.960 | 1.719 | 1.116 | 0.854 | -0.603 |
| Virement émis vers un confrère | y = 0 | 995 | 58.390 | 0.000 | 0.509 | 0.509 | 0.509 |
| Virement émis vers un confrère | y > 0 | 709 | 41.610 | 1.504 | 0.855 | 0.748 | -0.649 |
| distribution cash express | y = 0 | 1 114 | 65.380 | 0.000 | 0.373 | 0.373 | 0.373 |
| distribution cash express | y > 0 | 590 | 34.620 | 1.583 | 0.875 | 0.840 | -0.708 |
| resiliation | y = 0 | 1 197 | 70.250 | 0.000 | 0.233 | 0.233 | 0.233 |
| resiliation | y > 0 | 507 | 29.750 | 2.187 | 1.638 | 1.069 | -0.549 |

## 12. Analyse temporelle

### A. Par semaine

Le dénominateur du MASE reste celui du développement, identique pour toutes les
périodes : le faire varier d'une semaine à l'autre rendrait les MASE
hebdomadaires incomparables entre eux.

| periode | n_jours | n_lignes | mae | rmse | mase | rmsse | biais | deviance_poisson | mae_moyenne_mobile_4s | gain_mae_pct |
|---|---|---|---|---|---|---|---|---|---|---|
| 2026-05-18 | 7 | 840 | 0.778 | 1.158 | 1.371 | 2.048 | -0.086 | 1.090 | 0.849 | 8.320 |
| 2026-05-25 | 7 | 840 | 0.634 | 0.923 | 1.143 | 1.675 | 0.070 | 1.031 | 0.890 | 28.740 |
| 2026-06-01 | 7 | 840 | 0.759 | 1.107 | 1.317 | 1.926 | 0.066 | 1.125 | 0.814 | 6.720 |
| 2026-06-08 | 7 | 840 | 0.640 | 0.938 | 1.130 | 1.639 | 0.091 | 0.920 | 0.729 | 12.170 |
| 2026-06-15 | 7 | 840 | 0.641 | 0.989 | 1.121 | 1.695 | 0.054 | 1.024 | 0.747 | 14.140 |
| 2026-06-22 | 7 | 840 | 0.639 | 0.968 | 1.096 | 1.645 | -0.028 | 1.011 | 0.705 | 9.330 |
| 2026-06-29 | 7 | 840 | 0.756 | 1.122 | 1.275 | 1.893 | 0.021 | 1.108 | 0.804 | 5.910 |
| 2026-07-06 | 7 | 840 | 0.736 | 1.123 | 1.292 | 1.966 | -0.085 | 1.028 | 0.825 | 10.870 |
| 2026-07-13 | 7 | 840 | 0.674 | 1.038 | 1.185 | 1.774 | 0.082 | 1.019 | 0.710 | 5.120 |
| 2026-07-20 | 7 | 840 | 0.676 | 1.026 | 1.183 | 1.794 | 0.024 | 1.049 | 0.767 | 11.850 |
| 2026-07-27 | 1 | 120 | 0.729 | 1.095 | 1.247 | 1.907 | -0.030 | 1.043 | 0.733 | 0.560 |

**11 semaine(s) gagnée(s) sur 11**,
gain compris entre 0.56 % et 28.74 %.

### B. Par heure de la journée

| heure | n | reel_moyen | prevu_moyen | mae | biais |
|---|---|---|---|---|---|
| 0 | 8 520 | 0.853 | 0.873 | 0.694 | 0.020 |

### C. Par jour de la semaine

`jour_semaine` : 0 = lundi, 6 = dimanche.

| jour_semaine | n | reel_moyen | prevu_moyen | mae | biais |
|---|---|---|---|---|---|
| 0 | 1 320 | 1.031 | 1.049 | 0.789 | 0.018 |
| 1 | 1 200 | 1.019 | 1.030 | 0.753 | 0.011 |
| 2 | 1 200 | 0.886 | 0.913 | 0.728 | 0.027 |
| 3 | 1 200 | 0.961 | 0.942 | 0.742 | -0.019 |
| 4 | 1 200 | 0.851 | 0.952 | 0.714 | 0.101 |
| 5 | 1 200 | 0.769 | 0.792 | 0.644 | 0.023 |
| 6 | 1 200 | 0.434 | 0.414 | 0.477 | -0.020 |

### D. Périodes particulières

**Aucun régime nouveau n'est inventé**, et rien n'est exclu : la ventilation se
lit sur les variables calendaires déjà présentes dans le jeu — celles-là mêmes
que le modèle a apprises.

L'événement de mars 2026 est **hors de la période de test**
(2026-05-18 → 2026-07-27). Conformément à la décision déjà prise, il reste dans
l'historique d'entraînement, sans feature `mars_2026` et sans exclusion
artificielle. La ligne « postérieur à mars 2026 » couvre donc l'intégralité du
test : elle est donnée pour lever l'ambiguïté, pas pour isoler un régime.

| periode | n | n_jours | reel_moyen | mae | biais | presente_dans_le_test |
|---|---|---|---|---|---|---|
| ensemble du test | 8 520 | 71 | 0.853 | 0.694 | 0.020 | 1 |
| Ramadan | 0 | 0 | — | — | — | 0 |
| Aid al-Adha (est_aid_adha) | 240 | 2 | 0.375 | 0.514 | 0.111 | 1 |
| jours feries | 360 | 3 | 0.433 | 0.529 | 0.083 | 1 |
| week-end | 2 400 | 20 | 0.602 | 0.561 | 0.002 | 1 |
| jours ouvres | 6 120 | 51 | 0.951 | 0.746 | 0.027 | 1 |
| posterieur a mars 2026 | 8 520 | 71 | 0.853 | 0.694 | 0.020 | 1 |

## 13. Comparaison backtest / test

C'est la question de la **généralisation** : la performance observée pendant le
développement se retrouve-t-elle hors échantillon ?

Les deux chiffres partagent la convention d'agrégation (`mae_projet`, moyenne non
pondérée par produit) et la règle du dénominateur du MASE. Ils ne sont pas pour
autant identiques par construction : le backtesting moyenne **4 plis de 56 jours**
à l'intérieur du développement, le test est une **période unique de 71 jours** qui
suit l'entraînement. Un écart n'est donc pas mécaniquement un défaut de
généralisation — il peut refléter la difficulté propre de la période de test.

### A. Métriques globales

Référence : backtesting horaire préparatoire à 300 itérations
(`reports/audit_modele_A_preparation_C.md` §C3). **Ce chiffre n'est pas
recalculé** : relancer le backtesting est exclu de cette étape.

`ecart` positif = le test est **plus élevé** que le backtesting (donc pire, sauf
pour le biais dont seuls le signe et l'amplitude comptent).

| metrique | backtest_300_iterations | test_final | ecart | ecart_pct |
|---|---|---|---|---|
| mae | 0.653 | 0.694 | 0.041 | 6.220 |
| biais | -0.024 | 0.020 | 0.044 | -183.230 |

### B. Par produit

Référence par produit : ablation 6c, maille `heure`, périmètre
`produits_servis` — le dispositif qui a établi que les 5 produits gagnent leur
baseline à cette maille. Les valeurs sont **lues depuis l'artefact**
`data/processed/ablation_6c_comparaison.csv`, jamais retranscrites à la main.

| produit | mae_test | mase_test | biais_test | mae_backtest | mae_backtest_baseline | ecart_mae | ecart_pct | lecture |
|---|---|---|---|---|---|---|---|---|
| Virement émis vers un confrère | 0.608 | 0.629 | 0.027 | 0.813 | 0.913 | -0.205 | -25.230 | meilleur qu'au backtest |
| Virement émis vers AWB | 0.628 | 0.734 | 0.003 | 0.760 | 0.808 | -0.132 | -17.310 | meilleur qu'au backtest |
| resiliation | 0.482 | 0.709 | 0.000 | 0.573 | 0.630 | -0.091 | -15.890 | meilleur qu'au backtest |
| distribution cash express | 0.535 | 1.043 | -0.001 | 0.474 | 0.499 | 0.061 | 12.840 | fragile |
| Alimentation carte Floussy Propre | 1.216 | 2.943 | 0.071 | 0.674 | 0.718 | 0.542 | 80.320 | fragile |

## 14. Analyse de généralisation

Lecture de l'écart test/backtest par produit :

* **meilleur qu'au backtest** — le test est plus favorable que le développement ;
* **stable** — dégradation ≤ 10 % ;
* **fragile** — dégradation > 10 %, produit sensible au changement de régime.

**2 produit(s) classé(s) fragile(s).**

Cette analyse est **descriptive**. Elle nomme les produits sensibles ; elle ne
déclenche aucune correction, et elle n'est pas une nouvelle optimisation.

## 15. Points forts

* Le modèle bat la baseline métier `moyenne_mobile_4s` sur
  **5 produit(s) sur 5**, avec un gain global de
  **11.41 %** sur `mae_projet`.
* **3 produit(s) sur 5** ont un MASE inférieur à 1 : ils font
  mieux que le naïf saisonnier.
* La performance tient sur la durée : **11 semaine(s) gagnée(s) sur
  11**, ce qui écarte l'hypothèse d'un résultat global porté par
  quelques journées favorables.
* Le produit le plus solide est `Virement émis vers un confrère`.

## 16. Points faibles

* Le produit le plus fragile est `Alimentation carte Floussy Propre`.
* 2 produit(s) ont un MASE ≥ 1.
* Le biais reste orienté : 1 produit(s) sous-estimés sur
  5, biais relatif moyen 1.74 %. C'est le
  comportement attendu d'une perte de Poisson à 300 itérations, où le ratio de
  volume se dégradait déjà de façon monotone avec le nombre d'arbres.

## 17. Limites

1. **Une seule période de test.** 71 jours, non répétables : le chiffre publié
   porte l'aléa propre de cette fenêtre. Le backtesting, avec ses 4 plis, reste
   la meilleure estimation de la performance *moyenne* ; le test dit ce qui s'est
   passé sur *cette* période.
2. **Le dénominateur du MASE vient du développement.** C'est la règle du projet et
   la condition de la comparabilité, mais elle implique que le MASE du test mesure
   la performance *relative à la difficulté du développement*, pas à celle du test.
3. **Les créneaux masqués sont exclus**, jamais comptés comme des zéros. Un masque
   large embellirait mécaniquement les scores en retirant du dénominateur les
   périodes difficiles ; la part exclue figure dans le tableau par produit.
4. **La référence de backtesting par produit vient de l'ablation 6c**, dont le
   protocole (4 plis, arrêt anticipé actif) n'est pas exactement celui du modèle
   final (300 itérations fixes, aucune validation). L'écart par produit est donc
   indicatif ; l'écart global, lui, est mesuré à configuration identique.
5. **Aucune ré-optimisation n'est permise à partir de ces résultats.** Ils sont une
   mesure finale. Les utiliser pour sélectionner quoi que ce soit transformerait
   le test en jeu de validation.

## 18. Conclusion


Le modèle C **bat sa baseline** sur la métrique officielle du projet.

1. **Le modèle C bat-il sa baseline ?** Oui — gain de **11.41 %**
   sur `mae_projet` face à `moyenne_mobile_4s`.
2. **Sur combien de produits ?** **5 sur 5**
   (majorité des produits).
3. **MAE globale selon la métrique officielle** (`mae_projet`, moyenne non
   pondérée) : **0.6938** transactions par créneau horaire.
4. **Stabilité :** 11 semaine(s) gagnée(s) sur 11, gain
   hebdomadaire compris entre 0.56 % et 28.74 %.
5. **Produits les plus performants :** `Virement émis vers un confrère` en tête du classement
   par MASE.
6. **Produits les plus fragiles :** `Alimentation carte Floussy Propre` ; 2 produit(s)
   classé(s) fragile(s) à la comparaison backtest/test.
7. **Écart backtest / test :** 6.22 % sur le MAE global.
8. **Acceptabilité :** le modèle remplit la condition opérationnelle du projet — battre la baseline affichée par le pilotage interne — sur la métrique et la convention d’agrégation fixées avant l’ouverture du test.

**Aucune modification du modèle n'est proposée à partir de ces résultats.** Le
test est consommé : le chiffre ci-dessus est le résultat officiel du modèle C.
Toute amélioration éventuelle devra faire l'objet d'une **nouvelle version** du
modèle et d'un **nouveau protocole de validation**, avec un jeu de test qui n'a
pas été ouvert.

## 19. SHA-256 post-évaluation

| Moment | Empreinte |
|---|---|
| Avant l'ouverture du test | `a509187c18af12e3be8241670dd83558b6f40fb5381bbc0889be685f1a396716` |
| Après l'évaluation | `a509187c18af12e3be8241670dd83558b6f40fb5381bbc0889be685f1a396716` |
| Identiques | **True** |

Le fichier `models/final_heure.txt` n'a pas été modifié pendant cette étape.
C'est une preuve matérielle, et non une promesse : une réécriture, même
fonctionnellement identique, changerait l'en-tête interne de LightGBM et donc
l'empreinte.

---

## Reproductibilité

```bash
python -m src.models.evaluate_final_heure --je-confirme-evaluation-finale
```

Ce module **n'entraîne rien** : aucun appel à `lgb.train`, à
`lightgbm_model.entrainer` ni à `run_final_heure.entrainer_final`. Le booster est
relu depuis le disque et sert uniquement à prédire.

Artefacts produits :

* `data/processed/evaluation_finale_heure_predictions.parquet` — prévisions ligne à ligne ;
* `data/processed/evaluation_finale_heure_*.csv` — tableaux du rapport ;
* `reports/figures/evaluation_finale_heure_*.png` — figures.
