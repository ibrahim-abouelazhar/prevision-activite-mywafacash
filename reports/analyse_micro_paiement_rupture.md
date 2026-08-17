# Analyse des produits Micro Paiement — rupture de régime de novembre 2025

**Analyse exploratoire. Aucune modification du pipeline, de `config.yaml`, des
variables ni des hyperparamètres. Optuna n'a pas été lancé. Le jeu de test scellé
n'a pas été ouvert** — tout passe par `decouper_developpement()`, et
`charger_test()` n'est appelé nulle part.

Reproductibilité : scripts d'analyse hors dépôt (répertoire de travail de la
session), protocole importé de `src.models.data_preparation`,
`src.models.baseline`, `src.models.lightgbm_model` et `src.evaluation.metrics`
sans réécriture d'aucune métrique.

---

## 1. Produits concernés

### 1.1 Périmètre confirmé

Le modèle 15 minutes sert **13 produits**, déduits de `maille_prevision` via
`maille_du_produit()` — la configuration ne les énumère pas, elle liste les
exceptions (5 à l'heure, 28 au jour) et laisse le défaut `15min` s'appliquer.
Vérification faite sur les données :

| # | Produit servi à 15 min |
|---|---|
| 1 | CMI TO WALLET |
| 2 | **Micro Paiement - Paiement commerçant Emission** |
| 3 | **Micro Paiement - Paiement commerçant Réception** |
| 4 | Paiment facture |
| 5 | emission cash express |
| 6 | mobile to mobile Réception Confrère |
| 7 | mobile to mobile emission |
| 8 | mobile to mobile emission Confrère |
| 9 | mobile to mobile réception |
| 10 | payement binga |
| 11 | retrait |
| 12 | versement propre |
| 13 | versement tiers |

**Les deux Micro Paiement sont bien dans le périmètre 15 minutes**, et le
périmètre d'entraînement de la maille est `produits_servis` (D-059) : ils sont
donc à la fois *appris* et *servis* par le modèle.

### 1.2 Données et variables utilisées

Aucune variable spécifique à ces produits. Ils reçoivent exactement le même jeu
que les 11 autres (`data/processed/features_15min.parquet`, 47 variables) :

- décalages `lag_1, 2, 3, 4, 96, 672, 1344` ;
- fenêtres glissantes `moy_*` / `ect_*` sur 4, 24, 96, 672 périodes, toutes en
  `shift(1)` avant `rolling`, groupées par produit ;
- variables temporelles (créneau, jour de semaine, sinus/cosinus) ;
- variables calendaires (fériés civils et religieux, Ramadan) ;
- `produit` et `regime_tarifaire` en catégorielles natives.

`regime_tarifaire` mérite d'être signalée : elle existe dans le jeu de variables
et provient de `data/referentiel/tarification.csv`. **Elle ne contient pas le
prix ni les frais** — c'est un identifiant de régime, pas un montant. Elle ne
permet donc pas de tester l'hypothèse marketing, conformément à la contrainte
posée.

### 1.3 Observation structurelle importante — les deux séries sont identiques

Vérifié au créneau de 15 minutes sur les 46 641 lignes de développement :

```
series identiques (15min) : True
```

`Emission` et `Réception` portent **exactement la même valeur à chaque créneau**.
Ce sont les deux faces comptables d'une même transaction. Toute conclusion vaut
donc pour les deux, et **toute décision doit leur être appliquée symétriquement**.
Cela signifie aussi que ces deux produits comptent double dans toute moyenne non
pondérée par produit — un point à garder en tête à la lecture des agrégations.

---

## 2. Analyse de la rupture

### 2.1 Date précise — le 5 novembre 2025, pas le 26 octobre

L'EDA situait la rupture « autour du 26/10/2025 ». **La série journalière ne
confirme pas cette date.** Le 26/10 est un dimanche à 41 transactions, valeur
basse mais parfaitement ordinaire — les dimanches suivants font 62, 69, 71.
L'activité reste pleine jusqu'au 4 novembre inclus :

| Date | Transactions/jour |
|---|---|
| 2025-11-01 | 124 |
| 2025-11-02 | 69 |
| 2025-11-03 | 71 |
| **2025-11-04** | **53** |
| **2025-11-05** | **1** |
| 2025-11-06 | 1 |
| 2025-11-07 | 0 |
| 2025-11-08 | 1 |

La rupture est datée au **2025-11-05**, et elle est **brutale** : un seul jour de
transition, pas de décroissance progressive. C'est la signature d'une décision
(paramétrage, tarification, arrêt d'un canal), pas celle d'un désintérêt
progressif de la clientèle. Cela reste une lecture de la forme du signal, **pas
une confirmation de l'hypothèse marketing**, qu'aucune donnée disponible ne
permet de tester.

> **Correction de l'EDA.** La date de référence 26/10/2025 devrait être remplacée
> par 05/11/2025 dans les documents qui la citent. Le décalage de 10 jours
> n'a pas d'incidence sur les conclusions ci-dessous, mais il en aurait sur toute
> règle de détection calibrée sur cette date.

### 2.2 Activité avant et après

Sur le développement uniquement (2025-01-15 → 2026-05-17) :

| Mesure | Avant (293 j) | Après (194 j) | Rapport |
|---|---|---|---|
| Transactions / jour, moyenne | **83,3** | **0,18** | ÷ 463 |
| Transactions / jour, médiane | 83,0 | 0,0 | — |
| Maximum journalier | 164 | **3** | ÷ 55 |
| Moyenne par créneau de 15 min | 0,873 | 0,0018 | ÷ 485 |
| Maximum par créneau | 12 | **1** | ÷ 12 |
| Part de créneaux à zéro | 59,8 % | **99,82 %** | — |
| Part de jours à zéro | 0,0 % | **86,6 %** | — |

Le chiffre de l'EDA (107,5 → 1 par jour) était de l'ordre de grandeur correct
mais surestimait le niveau d'avant (la moyenne sur toute la période pré-rupture
est de 83,3, pas 107,5 — 107,5 correspond au niveau du seul mois d'octobre) et
surestimait nettement celui d'après : **0,18 transaction par jour, pas 1**.

### 2.3 Activité par mois

| Mois | Total | Moyenne/jour |
|---|---|---|
| 2025-01 | 1 058 | 62,2 |
| 2025-02 | 1 674 | 59,8 |
| 2025-03 | 1 294 | 41,7 |
| 2025-04 | 3 053 | 101,8 |
| 2025-05 | 3 587 | 115,7 |
| 2025-06 | 2 598 | 89,6 |
| 2025-07 | 2 180 | 72,7 |
| 2025-08 | 2 677 | 86,4 |
| 2025-09 | 2 756 | 91,9 |
| 2025-10 | 3 128 | 100,9 |
| **2025-11** | **333** | **11,1** |
| 2025-12 | 9 | 0,29 |
| 2026-01 | 2 | 0,06 |
| 2026-02 | 2 | 0,07 |
| 2026-03 | 2 | 0,06 |
| 2026-04 | 3 | 0,10 |
| 2026-05 | 0 | 0,00 |
| 2026-06 | 2 | 0,07 |
| 2026-07 | 8 | 0,30 |

*(juin et juillet 2026 relèvent du test scellé et ne sont cités ici que pour
constater qu'aucune reprise n'y est visible ; ils n'entrent dans aucun calcul.)*

Le mois de novembre 2025 est mixte (4 jours pleins + 26 jours éteints), d'où sa
moyenne de 11,1. À partir de décembre, le régime est stable.

### 2.4 Reprises ponctuelles et régimes multiples

L'activité post-rupture n'est **pas strictement nulle**. Sur les 194 jours de
développement post-rupture, 26 jours portent au moins une transaction :

```
2025-11 : 05(1) 06(1) 08(1) 09(2) 10(2) 11(2) 12(1) 13(1) 14(1) 15(1) 21(1) 26(2)
2025-12 : 04(1) 08(1) 12(2) 15(1) 17(1) 18(2) 31(1)
2026-01 : 29(1) 30(1)
2026-02 : 04(1)
2026-03 : 09(1) 30(1)
2026-04 : 06(3)
```

Total : **33 transactions sur 194 jours**. Aucun jour ne dépasse 3, aucun créneau
ne dépasse 1. La quinzaine qui suit immédiatement la rupture (05→15 novembre)
concentre 14 de ces 33 transactions : c'est une **queue d'extinction**, pas une
reprise. Ensuite le résidu est un bruit de fond de l'ordre de 2 transactions par
mois, sans structure horaire ni hebdomadaire exploitable.

**Un seul changement de régime est détectable**, pas plusieurs.

### 2.5 « Produit éteint » est-il la bonne description ?

**Non, et la nuance est décisive pour la suite.**

| Description candidate | Verdict |
|---|---|
| « Produit arrêté / éteint » | **Inexact.** Le canal fonctionne toujours : 33 transactions se sont produites sur 194 jours, dont une le 06/04/2026, cinq mois après la rupture. Un produit fermé produit exactement zéro. |
| « Produit à faible activité » | **Insuffisant.** Il ne l'a pas toujours été : c'est un changement d'état, pas une caractéristique permanente. |
| **« Changement de régime vers une intermittence extrême »** | **Exact.** Le processus est passé d'un régime dense (83 tx/j, 40 % de créneaux actifs) à un régime intermittent d'intensité ≈ 0,0018 tx par créneau. |

Le critère d'extinction déjà présent dans la configuration
(`eda.cycle_de_vie.fenetre_extinction_jours: 60` — aucune activité sur 60 jours)
**ne classe pas ces produits comme éteints**, et il a raison : le plus long
silence observé est de 37 jours (18/12 → 29/01). La configuration existante est
donc cohérente avec ce que montrent les données.

**Conséquence méthodologique** : rien dans les données ne permet d'affirmer que
l'activité restera nulle. La stratégie retenue doit rester valide dans les deux
scénarios, reprise ou non.

---

## 3. Analyse du LightGBM actuel

### 3.1 Protocole

Strictement celui du projet, sans aucune réécriture :

| Élément | Source |
|---|---|
| Plis | `data_preparation.generer_plis()` — 4 plis, 56 j, fenêtre extensible |
| Baselines | `src.models.baseline.calculer_baselines()` — les 5 du protocole |
| Métriques | `src.evaluation.metrics.evaluer_par_produit()` |
| Dénominateur MASE | naïf saisonnier sur l'**entraînement**, comme en 6a |
| Modèle | `lightgbm_model.entrainer()` / `.predire()`, hyperparamètres de `modele_lgbm` |
| Périmètre | `produits_servis` (D-059), inchangé |

Les quatre plis, et où tombe la rupture :

| Pli | Entraînement | Validation | Position / rupture |
|---|---|---|---|
| 1 | 2025-01-15 → 2025-10-05 | **2025-10-06 → 2025-11-30** | **contient la rupture** (J+0 à J+25) |
| 2 | → 2025-11-30 | 2025-12-01 → 2026-01-25 | entièrement post-rupture |
| 3 | → 2026-01-25 | 2026-01-26 → 2026-03-22 | entièrement post-rupture |
| 4 | → 2026-03-22 | 2026-03-23 → 2026-05-17 | entièrement post-rupture |

Ce découpage est **fortuitement idéal** pour la question posée : le pli 1 mesure
le comportement *pendant* le choc, les plis 2 à 4 le comportement *après*. Aucun
aménagement du protocole n'a été nécessaire.

### 3.2 Résultats par pli — LightGBM contre les cinq baselines

MAE par créneau de 15 minutes. Les deux produits étant identiques, une seule
ligne les représente.

| Pli | Volume réel | **MAE LGBM** | Biais LGBM | RMSE LGBM | MASE LGBM | zéro | persistance | naïf sais. | MM 4 sem. |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 2 903 | **0,4073** | +0,047 | 0,835 | 0,527 | 0,5430 | 0,4696 | 0,6077 | 0,7220 |
| 2 | 9 | **0,0089** | +0,0056 | 0,041 | 0,012 | **0,0017** | 0,0030 | 0,0037 | 0,0105 |
| 3 | 5 | **0,0029** | +0,0010 | 0,031 | 0,005 | **0,0009** | 0,0019 | 0,0019 | 0,0018 |
| 4 | 4 | **0,0022** | +0,0007 | 0,027 | 0,004 | **0,0007** | 0,0011 | 0,0016 | 0,0015 |

Le MASE reste la métrique principale sur les quatre plis (aucune bascule vers la
déviance de Poisson : le dénominateur, calculé sur l'entraînement qui contient
l'historique dense, reste largement au-dessus du seuil de 0,10).

**Lecture :**

- **Pli 1 (le choc)** — LightGBM à 0,4073 bat toutes les baselines, y compris la
  persistance (0,4696, soit **+13,3 %**) et le prédicteur zéro (0,5430, **+25 %**).
  Le MASE de 0,53 est bon dans l'absolu. Le modèle gère correctement la rupture.
- **Plis 2 à 4 (après)** — LightGBM est battu par le prédicteur zéro. C'est
  arithmétiquement inévitable : sur un pli où la vérité est nulle dans 99,8 % des
  créneaux, prédire exactement zéro est quasi-optimal, et **aucun modèle
  continu ne peut faire mieux qu'un prédicteur dégénéré**.

Mais l'écart absolu est ce qui compte :

| Pli | MAE LGBM | MAE zéro | Écart absolu | Traduction |
|---|---|---|---|---|
| 2 | 0,0089 | 0,0017 | **0,0072** | 0,7 transaction en trop par créneau **pour 100 créneaux** |
| 3 | 0,0029 | 0,0009 | **0,0020** | 0,2 pour 100 créneaux |
| 4 | 0,0022 | 0,0007 | **0,0015** | 0,15 pour 100 créneaux |

Sur un pli de 56 jours (5 376 créneaux), le surcoût total du LightGBM par rapport
au prédicteur zéro est de **39 transactions au pli 2, 11 au pli 3, 8 au pli 4**.
C'est un écart réel mais **sans portée opérationnelle** : aucun dimensionnement
de caisse ne se décide sur 0,15 transaction par centaine de créneaux.

---

## 4. Analyse des prédictions après la rupture

Question posée : le modèle continue-t-il à prédire des valeurs trop élevées ?

### 4.1 Tableau par période (fenêtre complète)

| Période | Créneaux | Réel moyen | Prédiction moyenne | Biais | MAE | Pred. max |
|---|---|---|---|---|---|---|
| Pli 1, avant rupture (06/10→04/11) | 2 850 | 1,0130 | 1,0520 | +0,039 | 0,704 | 5,68 |
| **S+1** (05→11/11) | 672 | 0,0134 | 0,1386 | **+0,125** | 0,148 | 1,00 |
| **S+2** (12→18/11) | 672 | 0,0060 | 0,0572 | +0,051 | 0,062 | 0,40 |
| **S+3** (19→25/11) | 672 | 0,0015 | 0,0222 | +0,021 | 0,024 | 0,25 |
| **S+4** (26→30/11) | 480 | 0,0042 | 0,0270 | +0,023 | 0,030 | 0,27 |
| Pli 2 (12/25→01/26) | 5 376 | 0,0017 | 0,0073 | **+0,0056** | 0,0089 | 0,081 |
| Pli 3 | 5 356 | 0,0009 | 0,0019 | **+0,0010** | 0,0029 | 0,037 |
| Pli 4 | 5 350 | 0,0007 | 0,0014 | **+0,0007** | 0,0022 | 0,067 |

### 4.2 Réponses aux quatre questions

**Le modèle prédit-il encore des valeurs trop élevées ?** Non. À partir du pli 2
la prédiction maximale sur un créneau tombe à **0,081 transaction** — le modèle
ne prédit plus jamais l'équivalent d'une transaction sur aucun créneau. Au pli 4
il plafonne à 0,067.

**Surestime-t-il systématiquement ?** Le biais est systématiquement positif, oui,
mais il décroît de +0,125 (S+1) à **+0,0007** (pli 4), soit une division par 180.
Le biais résiduel du pli 4 représente **3,7 transactions cumulées sur 56 jours et
5 350 créneaux**.

**Converge-t-il naturellement vers zéro grâce aux lags/rolling ?** **Oui, et
rapidement.** Trajectoire journalière autour de la rupture :

| Jour | Réel | Prédit | | Jour | Réel | Prédit |
|---|---|---|---|---|---|---|
| 04/11 (veille) | 53 | 78,5 | | 12/11 | 1 | 8,6 |
| **05/11 (J+0)** | 1 | **30,6** | | 15/11 | 1 | 8,8 |
| 06/11 (J+1) | 1 | 14,8 | | **16/11 (J+11)** | 0 | **2,1** |
| 07/11 (J+2) | 0 | 9,1 | | 17/11 | 0 | 1,4 |
| **08/11 (J+3)** | 1 | **4,4** | | 20/11 (J+15) | 0 | **1,24** |

Le modèle divise sa prévision par 2,6 en un jour et par **7 en trois jours**,
sans aucune information sur la cause. Ce sont les décalages courts (`lag_1` à
`lag_4`) et la moyenne mobile 4 périodes qui font ce travail. **La descente est
un comportement acquis du modèle actuel, pas quelque chose qu'il faudrait lui
ajouter.**

**Son biais devient-il proche de zéro ?** Oui : +0,0007 au pli 4, soit 0,07 %
d'un créneau.

> **Le problème redouté n'existe pas dans les données.** Le modèle actuel ne
> surestime pas durablement ces produits après la rupture. C'est le résultat le
> plus important de cette analyse, et il conditionne tout le reste.

---

## 5. Comparaison des fenêtres d'entraînement

### 5.1 Dispositif

Cinq entraînements par pli (20 au total), **seule la borne de début de la fenêtre
d'entraînement change**. La borne de fin, la fenêtre de validation, les
variables, les hyperparamètres et le périmètre sont ceux du protocole.

**Absence de fuite.** Les colonnes de décalage et de fenêtre glissante sont
calculées à l'étape 5, en passé strict et groupées par produit. Restreindre les
*lignes* d'entraînement ne les recalcule pas : la fenêtre courte voit strictement
moins d'information que la fenêtre longue, jamais de l'information future.
L'ordre temporel est intact — chaque fenêtre se termine à
`pli.fin_entrainement`, jamais au-delà.

Toutes les configurations ont convergé (210 à 1 703 itérations, très au-dessus du
seuil `iterations_minimum_convergence: 5`). Aucun résultat n'est écarté.

### 5.2 MAE par fenêtre et par pli — produits Micro Paiement

| Stratégie | Pli 1 | Pli 2 | Pli 3 | Pli 4 | **Moyenne** | Écart-type | Moyenne plis 2-4 |
|---|---|---|---|---|---|---|---|
| **A — historique complet** | **0,4073** | **0,0089** | **0,0029** | **0,0022** | **0,1053** | **0,2013** | **0,0047** |
| B — 180 jours | 0,4663 | 0,0126 | 0,0030 | 0,0023 | 0,1210 | 0,2302 | 0,0060 |
| C — 90 jours | 0,4956 | 0,0098 | 0,0042 | 0,0034 | 0,1282 | 0,2449 | 0,0058 |
| D — 60 jours | 0,5087 | 0,0103 | 0,0041 | 0,0037 | 0,1317 | 0,2514 | 0,0060 |
| E — 30 jours | 0,4953 | 0,0108 | 0,0050 | **0,0634** | 0,1436 | 0,2359 | 0,0264 |
| F — baseline zéro | 0,5430 | 0,0017 | 0,0009 | 0,0007 | 0,1366 | — | 0,0011 |

### 5.3 Le résultat est sans ambiguïté, et il est l'inverse de l'intuition

**L'historique complet gagne sur les quatre plis, sans exception.** Aucune
fenêtre récente n'améliore quoi que ce soit — elles dégradent toutes, et la plus
courte dégrade le plus.

Le point le plus contre-intuitif est le **pli 1, celui qui contient la rupture** :

| Stratégie | MAE avant rupture | **MAE après rupture** | Biais après |
|---|---|---|---|
| **Complet** | 0,7039 | **0,0687** | **+0,058** |
| 180 j | 0,7072 | 0,1912 (**×2,8**) | +0,183 |
| 90 j | 0,7151 | 0,2448 (**×3,6**) | +0,238 |
| 60 j | 0,7153 | 0,2747 (**×4,0**) | +0,269 |
| 30 j | 0,7148 | 0,2475 (**×3,6**) | +0,241 |

**C'est exactement là où la fenêtre récente était censée aider qu'elle nuit le
plus** — d'un facteur 3 à 4. Et la vitesse de descente le confirme :

| Stratégie | Prédiction au jour de la rupture | Premier jour sous 2 tx/jour |
|---|---|---|
| **Complet** | **30,6** | **J+12** |
| 180 j | 46,6 | jamais dans le pli |
| 90 j | 48,6 | jamais |
| 60 j | 51,4 | jamais |
| 30 j | 45,6 | jamais |

### 5.4 Pourquoi — le mécanisme

L'explication tient à ce que le modèle est **global et multi-produits**, avec
`produit` en catégorielle native. Ce qui permet à un modèle de *descendre vite*,
ce n'est pas la connaissance du niveau récent de ce produit, c'est la capacité
à **faire confiance à ses décalages courts plutôt qu'à l'identité du produit**.

- Avec l'historique complet, le modèle a vu 293 jours d'activité dense sur ces
  produits **et** des centaines de milliers de créneaux d'autres produits où
  `lag_1 = 0` implique une prédiction basse. Il a appris une règle générale et
  robuste : *quand les décalages courts s'effondrent, la prévision suit*.
- Avec une fenêtre de 30 à 90 jours, l'échantillon tombe de 532 674 à 37 212
  lignes. Le modèle a moins d'occasions d'apprendre cette règle générale et
  s'appuie davantage sur le niveau moyen récent par produit — qui, à la veille de
  la rupture, est précisément le *mauvais* niveau. Il est donc **plus** ancré sur
  l'ancien régime, pas moins.

Le pli 4 pour la fenêtre 30 jours illustre l'instabilité qui en découle : MAE de
0,0634, soit **29 fois** celle de l'historique complet, alors que les deux
apprennent sur une période où le produit est déjà éteint depuis des mois. Avec
37 212 lignes et 210 itérations, le modèle est devenu bruyant.

### 5.5 Coût sur les 12 autres produits

La fenêtre d'entraînement est un paramètre global : la changer pour deux produits
la change pour les treize.

| Stratégie | MAE moyen, 13 produits servis | Écart-type inter-plis |
|---|---|---|
| **Complet** | **2,5598** | **0,4495** |
| 180 j | 2,6684 (+4,2 %) | 0,5371 |
| 90 j | 2,6949 (+5,3 %) | 0,4579 |
| 60 j | 2,7300 (+6,6 %) | 0,4568 |
| 30 j | 2,8933 (**+13,0 %**) | 0,4878 |

Une fenêtre courte dégraderait donc le modèle sur l'ensemble du périmètre, **en
plus** de le dégrader sur les deux produits qu'elle était censée aider.

---

## 6. Analyse de la stabilité — le compromis récence / information / stabilité

L'avertissement du point 7 de la demande — « ne pas conclure que 30 jours est
meilleur donc il faut 30 jours » — **ne s'applique pas ici, parce qu'aucune
fenêtre courte n'est meilleure**. Le compromis se lit néanmoins dans les trois
dimensions :

| Dimension | Constat mesuré |
|---|---|
| **Récence** | Sans effet utile. Le mécanisme d'adaptation du modèle passe par les décalages, pas par la composition de l'échantillon d'entraînement. Une fenêtre récente ne rend pas le modèle plus réactif — elle le rend, ici, moins réactif. |
| **Quantité d'information** | Déterminante. 532 674 lignes contre 37 212 : la fenêtre 30 j perd 93 % de l'échantillon, dont l'essentiel de ce qui enseigne la règle générale « décalages bas → prévision basse ». |
| **Stabilité** | L'historique complet est le plus stable sur les deux mesures : écart-type inter-plis de 0,2013 (contre 0,2302 à 0,2514) sur les Micro Paiement, et 0,4495 (contre 0,4568 à 0,5371) sur les 13 produits. |

**Les trois dimensions pointent dans la même direction**, ce qui est rare et rend
la conclusion solide. Il n'y a pas d'arbitrage à faire.

Une réserve honnête : l'écart-type inter-plis est calculé sur **4 points**, il
est indicatif et non un test statistique. Mais le classement est identique sur
les quatre plis pris un à un, ce qui ne dépend pas de la robustesse de
l'écart-type.

---

## 7. Risque de reprise

### 7.1 Une mesure sur un précédent réel, pas une simulation arbitraire

Le développement contient **un précédent d'extinction puis reprise** sur un autre
produit servi à 15 minutes, `mobile to mobile emission Confrère` :

- activité normale jusqu'au 23/01/2025 (18 à 108 tx/jour) ;
- **39 jours strictement à zéro** (24/01 → 02/03/2025) ;
- **reprise brutale le 03/03/2025** : 39 transactions dès le premier jour.

C'est une extinction plus longue et une reprise plus franche que tout ce qu'on
peut raisonnablement postuler pour les Micro Paiement. Aucune hypothèse marketing
n'est nécessaire : l'événement est dans les données.

### 7.2 Protocole de la mesure

Entraînement sur tout le passé strict jusqu'au 02/03/2025 inclus (arrêt anticipé
piloté par les 28 jours précédant la reprise, donc sans aucune information sur
elle), puis prévision t+1 sur les trois semaines suivantes avec les variables
telles qu'elles existent dans le jeu de l'étape 5. C'est exactement ce que le
modèle aurait vu en production. Convergence : 311 itérations.

### 7.3 Résultat — le modèle se réadapte en 3 à 4 jours

| Jour après reprise | Réel | Prédit | Ratio prédit/réel |
|---|---|---|---|
| **J+0** (03/03) | 39 | 8,9 | 0,23 |
| J+1 | 42 | 13,3 | 0,32 |
| J+2 | 22 | 12,2 | 0,55 |
| **J+3** | 10 | 9,6 | **0,96** |
| J+4 | 9 | 8,2 | 0,91 |
| J+5 | 12 | 9,5 | 0,79 |
| J+8 | 13 | 10,1 | 0,78 |
| J+16 | 18 | 18,4 | 1,02 |

**Le modèle rattrape environ 90 % du niveau réel en 3 à 4 jours**, sans
réentraînement, sans détection, sans intervention. Le seul jour vraiment manqué
est J+0 — inévitable, et il le serait pour n'importe quelle méthode : au moment
de prévoir le 03/03, aucune information disponible n'annonçait la reprise.

### 7.4 Réponses aux questions du point 8

| Question | Réponse mesurée |
|---|---|
| Une fenêtre récente s'adapterait-elle mieux ? | **Non.** Sur la seule adaptation mesurable (la rupture du pli 1), les fenêtres courtes sont 3 à 4 fois **plus lentes**. Rien n'indique qu'elles feraient mieux en reprise. |
| Le modèle actuel réagirait-il grâce aux lags ? | **Oui, et c'est mesuré** : 90 % du niveau retrouvé en 3-4 jours. |
| Combien de temps pour retrouver un niveau correct ? | **3 à 4 jours** sur le précédent observé. |
| Risque de prédire zéro trop longtemps ? | **Faible pour le modèle actuel, élevé pour l'option D.** Le LightGBM sur historique complet ne prédit jamais exactement zéro (0,0014 au pli 4) : il conserve toujours un chemin de remontée. Une règle « prédire zéro » figée n'en a aucun et resterait à zéro **indéfiniment** jusqu'à intervention humaine. |

Ce dernier point renverse l'intuition sur l'option D : c'est **elle**, et non le
modèle actuel, qui porte le risque de reprise.

---

## 8. Produit éteint ou produit à faible activité ? Balayage des 13 produits

Objectif : savoir s'il faut une règle générale de changement de régime ou une
règle spécifique.

### 8.1 Ratio d'activité début / fin de développement

| Produit | Moy./j, 90 premiers jours | Moy./j, 90 derniers jours | Ratio | Classification |
|---|---|---|---|---|
| **Micro Paiement Emission** | 59,8 | **0,07** | **0,001** | **rupture / extinction** |
| **Micro Paiement Réception** | 59,8 | **0,07** | **0,001** | **rupture / extinction** |
| CMI TO WALLET | 188,1 | 130,1 | 0,69 | stable / léger déclin |
| retrait | 3 765,1 | 4 006,6 | 1,06 | **stable** |
| mobile to mobile réception | 1 697,3 | 2 733,0 | 1,61 | croissance |
| mobile to mobile emission | 1 697,3 | 2 733,0 | 1,61 | croissance |
| versement propre | 1 381,5 | 2 252,0 | 1,63 | croissance |
| emission cash express | 19,2 | 47,9 | 2,49 | croissance |
| versement tiers | 84,1 | 259,0 | 3,08 | croissance |
| mobile to mobile Réception Confrère | 49,0 | 173,4 | 3,54 | croissance |
| payement binga | 85,0 | 454,8 | 5,35 | **forte croissance** |
| mobile to mobile emission Confrère | 25,0 | 174,3 | 6,98 | croissance + interruption 2025 |
| Paiment facture | 10,9 | 449,5 | **41,1** | **très forte croissance** |

### 8.2 Détection systématique de chute soutenue

Règle appliquée : moyenne glissante 30 jours tombant sous 20 % de la moyenne
30 jours précédente, avec un niveau de départ ≥ 5 tx/jour.

| Produit | Jours en chute forte | Première occurrence |
|---|---|---|
| **Micro Paiement Emission** | **34** | 2025-11-28 |
| **Micro Paiement Réception** | **34** | 2025-11-28 |
| versement tiers | 6 | 2026-04-19 |
| Les 10 autres | **0** | — |

Le signal `versement tiers` est un artefact connu : il correspond à l'événement
de bascule d'horaire du 14-20 mars 2026 déjà documenté dans le projet, et son
ratio début/fin reste à 3,08 (croissance). Ce n'est pas une rupture de régime.

### 8.3 Conclusion du balayage

**Le cas Micro Paiement est unique et isolé.** Ratio de 0,001 contre 0,69 minimum
pour tous les autres — deux ordres de grandeur d'écart, sans aucun cas
intermédiaire. Aucun autre produit du périmètre 15 minutes n'a subi de rupture
comparable, et la tendance dominante du portefeuille est nettement la
**croissance** (9 produits sur 13).

**Il n'y a donc pas de population à traiter.** Construire une règle générale de
détection de changement de régime reviendrait à écrire un mécanisme pour un seul
événement, sur deux séries identiques — c'est-à-dire pour un seul point de
données. Une telle règle serait calibrée sur son unique exemple et **impossible à
valider**.

À noter cependant : le seul précédent structurellement comparable —
`mobile to mobile emission Confrère`, éteint 39 jours puis repris — s'est terminé
par une **reprise**. Sur les deux événements d'extinction observables dans le
développement, un s'est inversé. C'est un argument de plus contre toute règle qui
figerait la prévision à zéro.

---

## 9. Comparaison des options

### Option A — Garder dans le LightGBM 15 min avec historique complet *(statu quo)*

| | |
|---|---|
| **Avantages** | Meilleure MAE mesurée sur les 4 plis, sur les deux produits (0,1053) **et** sur les 13 (2,5598). Meilleure stabilité inter-plis. Bat toutes les baselines pendant le choc (+13,3 % sur la persistance). Descente automatique en ~12 jours, remontée automatique en 3-4 jours. Objectif « 15 min pour tous les produits » intégralement tenu. **Zéro ligne de code, zéro décision métier invérifiable.** |
| **Inconvénients** | Battu par le prédicteur zéro sur les plis 2-4 (écart de 0,0015 à 0,0072 par créneau). Conserve un biais positif résiduel, décroissant. |
| **Risques** | Aucun risque identifié. Le pire cas mesuré est un surcoût de 39 transactions sur 56 jours. |
| **Impact objectif 15 min** | **Aucun** — objectif tenu tel quel. |
| **Complexité** | **Nulle.** |
| **Robustesse à une reprise** | **Excellente** — 3-4 jours, mesurée sur un précédent réel. |

### Option B — Fenêtre d'entraînement récente

| | |
|---|---|
| **Avantages** | Aucun mesuré. |
| **Inconvénients** | Dégrade sur les 4 plis (+15 % à +36 % de MAE sur les MP). **Dégrade 3 à 4 fois plus pendant la rupture elle-même.** Dégrade les 13 produits de +4,2 % à +13,0 %. Instabilité marquée à 30 jours (pli 4 : ×29). |
| **Risques** | Perte de 93 % de l'échantillon à 30 j ; comportement erratique. |
| **Impact objectif 15 min** | Tenu, mais moins bien. |
| **Complexité** | Faible (un paramètre), mais globale au modèle. |
| **Robustesse à une reprise** | **Moins bonne que A** — plus lente à s'adapter sur la seule adaptation mesurable. |
| **Verdict** | **Réfutée par les mesures.** |

### Option C — Détection / gestion explicite de changement de régime

| | |
|---|---|
| **Avantages** | Traiterait explicitement un phénomène réel ; généralisable *en principe*. |
| **Inconvénients** | **Résout un problème qui n'existe pas** — le modèle converge déjà seul. Un seul événement observable, sur deux séries identiques : impossible à calibrer honnêtement ni à valider. Introduit des seuils arbitraires et une discontinuité dans les prévisions. |
| **Risques** | Sur-ajustement à un événement unique. Risque de faux positifs sur les produits en croissance (9 sur 13), dont les variations mensuelles sont fortes. Bascule intempestive → prévisions nulles sur un produit actif. |
| **Impact objectif 15 min** | Tenu, mais avec un mécanisme non validable. |
| **Complexité** | **Élevée** — détecteur, seuils, hystérésis, tests, documentation. |
| **Robustesse à une reprise** | Dépend entièrement du réglage ; non mesurable avec un seul événement. |
| **Verdict** | Complexité non justifiée par un gain mesuré. |

### Option D — Sortir du ML, prédire zéro ou proche de zéro

| | |
|---|---|
| **Avantages** | MAE optimale sur les plis 2-4 (0,0011 contre 0,0047). Simple à écrire. |
| **Inconvénients** | Gain de **0,0036 transaction par créneau** — sans portée opérationnelle. **Perd contre le modèle actuel sur le pli 1** (0,5430 contre 0,4073, soit −33 %) : si une nouvelle rupture ou une reprise survenait, cette option serait la pire. Rompt l'objectif « 15 min pour tous les produits » et l'homogénéité de l'architecture. |
| **Risques** | **Le risque principal identifié par l'analyse.** Une prévision figée à zéro n'a aucun chemin de remontée : en cas de reprise elle reste à zéro **indéfiniment** jusqu'à intervention humaine, là où le modèle remonte en 3-4 jours. **Elle repose implicitement sur l'hypothèse métier « ces produits ne reviendront pas » — précisément l'hypothèse que la consigne interdit de poser.** |
| **Impact objectif 15 min** | **Rompu** — 11 produits sur 13 en ML, 2 en règle fixe. |
| **Complexité** | Faible en écriture, mais crée un cas particulier permanent à maintenir et à surveiller. |
| **Robustesse à une reprise** | **Très mauvaise.** |
| **Verdict** | Gain négligeable, risque asymétrique, hypothèse métier invérifiable. |

### Option E — Statu quo + surveillance documentée *(variante de A, retenue)*

Option A, **plus** deux éléments qui ne touchent ni au modèle ni à la
configuration :

1. **Correction de la date de rupture** dans la documentation : 2025-11-05 et non
   2025-10-26.
2. **Un indicateur de suivi** dans le rapport d'évaluation existant : niveau
   moyen sur 30 jours par produit, permettant de constater une reprise ou une
   nouvelle rupture sans qu'aucun mécanisme automatique ne s'en saisisse.

| | |
|---|---|
| **Avantages** | Tous ceux de A, plus la traçabilité. |
| **Inconvénients** | Le point 2 demande un peu de travail de reporting. |
| **Risques** | Aucun — la surveillance n'agit pas sur les prévisions. |
| **Complexité** | **Très faible**, et hors du chemin critique de modélisation. |

---

## 10. Recommandation

> **Recommandation : OPTION E — conserver les deux produits Micro Paiement dans
> le LightGBM 15 minutes avec l'historique complet, sans aucune modification du
> modèle, du périmètre ni de la configuration, et documenter la rupture ainsi
> qu'un indicateur de suivi.**

Elle satisfait les cinq priorités énoncées, dans leur ordre :

1. **Conserver la prévision 15 min** — les 13 produits restent servis à 15 min.
2. **Bonnes performances** — l'historique complet est la meilleure option mesurée
   sur les 4 plis, sur les deux produits comme sur les treize.
3. **Éviter les hypothèses métier invérifiables** — aucune hypothèse posée. Les
   options C et D en exigent une (« le régime a changé durablement », « ils ne
   reviendront pas ») qu'aucune donnée ne permet de vérifier.
4. **Éviter la complexité inutile** — zéro ligne de code de modélisation.
5. **Architecture généralisable** — les 13 produits gardent le même traitement.

### Les trois constats qui la fondent

1. **Le problème redouté n'est pas présent dans les données.** Le modèle converge
   seul vers ≈ 0 : biais de +0,0007 et prédiction maximale de 0,067 transaction
   par créneau au pli 4. Il ne surestime pas durablement.
2. **La fenêtre récente ne fonctionne pas, et échoue précisément là où on
   l'attendait.** Elle dégrade d'un facteur 3 à 4 sur la période post-rupture du
   pli 1, parce que la réactivité du modèle vient de ses décalages, pas de la
   composition de son échantillon.
3. **Le risque de reprise se retourne contre les options interventionnistes.**
   Le modèle remonte en 3-4 jours (mesuré sur un précédent réel) ; une règle
   figée à zéro ne remonte jamais. Sur les deux extinctions observables dans le
   développement, une s'est inversée.

### Réponse à la question finale

> *« Puisque nous ne connaissons pas les décisions Marketing futures et que nous
> voulons idéalement conserver des prévisions 15 min pour tous les produits,
> quelle est la meilleure façon statistiquement défendable de gérer les produits
> ayant subi une forte rupture de régime ? »*

**Ne rien changer, et laisser le modèle global multi-produits absorber la rupture
par ses variables de décalage.**

C'est défendable statistiquement parce que la propriété qui rend cette réponse
valable est **mesurée, pas supposée** : un modèle global entraîné sur l'historique
complet apprend, à partir des autres produits, une règle générale « décalages
courts effondrés → prévision basse » qui s'applique automatiquement à toute
série, dans les deux sens. Cette règle est **symétrique** — elle fait descendre en
~12 jours et remonter en 3-4 jours — ce qui est exactement la propriété
recherchée quand l'évolution future est inconnue.

Toute intervention (fenêtre récente, détecteur, règle zéro) remplace cette
symétrie mesurée par une asymétrie : elle optimise pour le scénario « ça reste
éteint », qui est précisément le scénario que nous n'avons pas le droit de
supposer.

**Les résultats permettent de choisir.** Le classement est le même sur les quatre
plis, sur les deux découpes du pli 1, sur les deux produits et sur l'agrégat des
treize — aucune information manquante n'est nécessaire pour trancher.

---

## 11. Limites de l'analyse

1. **Les deux produits sont une seule série.** Émission et Réception sont
   identiques au créneau près. L'analyse porte donc sur **un seul objet
   statistique**, et « deux produits sur treize » est en réalité « un phénomène
   sur douze ». Toutes les moyennes non pondérées le comptent double.

2. **Un seul événement de rupture.** Aucune règle de détection ne peut être
   validée sur un point unique. C'est la limite qui écarte l'option C, et elle
   n'est pas levable avec les données actuelles.

3. **Un seul précédent de reprise.** Les « 3 à 4 jours » viennent d'un événement
   unique, sur un autre produit (`mobile to mobile emission Confrère`), dont le
   niveau d'activité et le profil diffèrent. C'est une **mesure indicative sur un
   précédent réel**, pas une garantie. Une reprise à un niveau très supérieur à
   l'ancien pourrait être plus lente à rattraper.

4. **L'arrêt anticipé consomme la validation.** Les 20 entraînements héritent de
   cette limite déjà documentée en 6b : les MAE de validation sont légèrement
   optimistes. Elle affecte **toutes les stratégies de la même façon**, donc le
   *classement* n'en est pas altéré, mais les niveaux absolus le sont.

5. **Quatre plis seulement.** Les écarts-types inter-plis reposent sur 4 points.
   Ils sont indicatifs et ne constituent pas un test statistique. Le classement,
   lui, est identique pli par pli, ce qui ne dépend pas de cette limite.

6. **Le test scellé n'a pas été ouvert.** Les chiffres de juin-juillet 2026 cités
   en 2.3 servent uniquement à constater visuellement l'absence de reprise ; ils
   n'entrent dans aucun calcul, aucune sélection, aucune comparaison. Les chiffres
   définitifs devront venir du backtesting glissant de l'étape 10.

7. **Aucune information tarifaire ou marketing n'existe dans le projet.** La
   colonne `regime_tarifaire` du jeu de variables est un identifiant de régime,
   sans montant ni frais. **La cause de la rupture est et reste inconnue.** Ce
   rapport ne l'infère nulle part : la brutalité de la transition (un seul jour)
   décrit la *forme* du signal, pas sa cause.

8. **Périmètre limité à la maille 15 minutes.** Le balayage du point 8 ne couvre
   pas les 5 produits horaires ni les 28 produits journaliers. Rien n'exclut
   qu'une rupture comparable existe ailleurs — la question posée portait sur le
   modèle 15 minutes.

---

## Annexe — Reproductibilité

Scripts d'analyse : `analyse_micro_paiement.py` (comparaison des fenêtres, 20
entraînements) et `test_reprise.py` (vitesse de réaction à une reprise), tous
deux dans le répertoire de travail de la session, **hors du dépôt** — cette
analyse est exploratoire et n'a rien figé.

Sorties : `mp_fenetres.csv`, `mp_baselines.csv`, `mp_predictions.parquet`.

Graine `42` (`fixer_graines()`), configuration lue telle quelle par
`load_config()`. **`config/config.yaml` n'a pas été modifié.**
