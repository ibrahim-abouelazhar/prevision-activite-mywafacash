# Analyse ciblée — « Paiement Commerçant emission » et le modèle 15 minutes

**Analyse exploratoire. Aucune modification du pipeline, de `config.yaml`, des
variables, du périmètre officiel ni des hyperparamètres. Optuna n'a pas été lancé.
Le jeu de test scellé n'a pas été ouvert** — tout passe par
`decouper_developpement()`, et `charger_test()` n'est appelé nulle part.

Le périmètre d'entraînement des expériences est imposé sur une **copie en mémoire**
de la configuration (`copy.deepcopy`), jamais sur le fichier. Protocole, plis,
baselines et métriques importés de `src.models.data_preparation`,
`src.models.baseline`, `src.models.lightgbm_model` et `src.evaluation.metrics`
sans réécriture d'aucune métrique.

---

## 1. Situation actuelle

### 1.1 Le produit est hors du modèle 15 minutes, et voici par quel mécanisme

`maille_prevision.par_produit` déclare `"Paiement Commerçant emission": "jour"`
([config.yaml:355](config/config.yaml#L355)). Le modèle 15 minutes sert les
**13 produits** qui n'ont pas d'exception déclarée — la liste n'est pas énumérée,
elle se déduit du défaut `15min` via `maille_du_produit()`.

Le filtrage effectif est fait par `filtrer_perimetre_entrainement()` :
`modele_lgbm.perimetre_entrainement["15min"]` vaut `produits_servis` (D-059), donc
seuls les produits dont la maille déclarée est `15min` entrent dans
l'entraînement **et** dans l'arrêt anticipé.

Point important pour la suite : **les lignes du produit existent déjà dans
`data/processed/features_15min.parquet`** (42 produits y sont présents), avec les
47 variables calculées. Le passer de 13 à 14 produits ne demande donc **aucun
recalcul de variables** — uniquement un changement de périmètre. C'est ce qui rend
l'expérience A/B propre : la seule différence est l'ensemble des lignes
d'entraînement.

### 1.2 Ce que reçoit le produit

Aucune variable spécifique. Le même jeu que les 13 autres : décalages
`lag_1,2,3,4,96,672,1344` ; fenêtres glissantes `moy_*`/`ect_*` sur 4, 24, 96, 672
périodes, toutes en `shift(1)` avant `rolling` et groupées par produit ; variables
temporelles et calendaires ; `produit` et `regime_tarifaire` en catégorielles
natives. Comme relevé dans l'analyse Micro Paiement, `regime_tarifaire` est un
**identifiant de régime, sans montant ni frais** : elle ne permet pas de tester
l'hypothèse marketing.

Plis, split et métriques : ceux du projet, inchangés (4 plis de 56 jours, fenêtre
extensible, MASE principal, `moyenne_mobile_4s` comme barre métier).

---

## 2. Analyse de la rupture

### 2.1 Les deux dates proposées sont fausses toutes les deux — la rupture est le 2025-10-20

C'est le premier résultat de l'analyse, et il n'était pas attendu. La consigne
demandait d'arbitrer entre le 08/10/2025 (EDA) et le 16/11/2025 (diagnostic MM30).
**La série journalière ne confirme ni l'une ni l'autre.**

| Date | Jour | Transactions | Moyenne glissante 30 j |
|---|---|---|---|
| 2025-10-15 | mer | 16 | 16,07 |
| 2025-10-16 | jeu | 13 | 15,77 |
| 2025-10-17 | ven | 15 | 15,40 |
| 2025-10-18 | sam | 24 | 15,67 |
| 2025-10-19 | dim | 9 | 15,70 |
| **2025-10-20** | **lun** | **0** | **14,87** |
| 2025-10-21 | mar | 0 | 14,67 |
| … | | **0 pendant 21 jours** | |
| 2025-11-09 | dim | 0 | 3,87 |
| 2025-11-10 | lun | 1 | 3,37 |

L'activité est **pleine et régulière jusqu'au 19 octobre inclus** (9 à 24
transactions/jour, aucune décroissance), puis **strictement nulle pendant 21 jours
consécutifs** à partir du 20 octobre. C'est la troisième plus longue plage de zéros
du développement, et la première de la série.

**La rupture est datée au 2025-10-20, et elle est brutale** : un seul jour de
transition, sans décroissance préalable.

### 2.2 Pourquoi les deux méthodes donnent des dates différentes — et pourquoi aucune n'est bonne

Les deux dates sont des **artefacts de méthode**, et ils sont de natures
différentes :

| Date | Méthode | Ce qu'elle mesure réellement | Erreur |
|---|---|---|---|
| **08/10/2025** | EDA | Rien de particulier : le 08/10 fait 16 transactions, valeur ordinaire (médiane de la période : 12). Les 11 jours suivants sont tous actifs. | La date **précède** la rupture de 12 jours. Vraisemblablement un point de détection sur une statistique bruitée, pas la rupture. |
| **16-17/11/2025** | Moyenne glissante 30 j, seuil 5 % du max | La date où la moyenne **glissante** finit de vider sa fenêtre. | La date est **en retard de 28 jours**, ce qui est exactement le délai attendu : une fenêtre de 30 jours met ~30 jours à refléter un changement instantané. |

Le décalage du 16/11 est donc **mécanique et prévisible** : une moyenne glissante
de 30 jours est un filtre passe-bas ; elle ne peut pas dater un saut, elle le
retarde d'environ la longueur de sa fenêtre. Le seuil « 5 % du maximum » aggrave
le retard car il attend que la fenêtre soit presque entièrement vidée.

> **Conséquence pratique.** Toute règle de détection calibrée sur le 08/10 ou le
> 16/11 se tromperait de 12 à 28 jours. La date à retenir dans la documentation est
> **2025-10-20**.

Un écart de volume mérite aussi d'être signalé : le diagnostic cité annonce 3 928
transactions et 310 jours actifs, l'analyse du panel en donne **3 758 et 295**.
L'écart vient du périmètre (le panel s'ouvre au 2025-01-15, et 212 créneaux sont à
`NA` par masquage d'anomalies). Il ne change aucune conclusion.

### 2.3 Activité avant / après (développement seul, coupure 2025-10-20)

| Mesure | Avant (277 j) | Après (210 j) | Rapport |
|---|---|---|---|
| Transactions / jour, moyenne | **13,43** | **0,114** | ÷ 118 |
| Transactions / jour, médiane | 12,0 | 0,0 | — |
| Maximum journalier | 37 | **7** | ÷ 5,3 |
| Moyenne par créneau de 15 min | 0,1413 | 0,0012 | ÷ 118 |
| Maximum par créneau | 5 | **2** | ÷ 2,5 |
| Part de créneaux à zéro | 88,07 % | **99,89 %** | — |
| Part de jours à zéro | 1,8 % | **94,8 %** | — |

Comparaison des trois hypothèses de date, qui montre laquelle sépare le mieux les
deux régimes :

| Coupure | Moyenne avant | Moyenne après | Ratio | Jours à zéro après |
|---|---|---|---|---|
| 08/10/2025 | 13,35 | 0,928 | 0,0695 | 89,6 % |
| **20/10/2025** | **13,43** | **0,114** | **0,0085** | **94,8 %** |
| 16/11/2025 | 12,26 | 0,098 | 0,0080 | 95,6 % |

Le 20/10 sépare presque aussi nettement que le 16/11 tout en **conservant 27 jours
d'activité supplémentaires du bon côté** : le 16/11 classe à tort en « avant » 27
jours qui sont déjà éteints, ce qui abaisse artificiellement la moyenne d'avant
(12,26 contre 13,43).

### 2.4 Activité mensuelle

| Mois | Total | Moyenne/jour | Jours actifs |
|---|---|---|---|
| 2025-01 | 132 | 7,76 | 17/17 |
| 2025-02 | 220 | 7,86 | 28/28 |
| 2025-03 | 213 | 6,87 | 28/31 |
| 2025-04 | 560 | 18,67 | 30/30 |
| 2025-05 | 603 | 19,45 | 31/31 |
| 2025-06 | 433 | 14,93 | 28/30 |
| 2025-07 | 360 | 12,00 | 30/30 |
| 2025-08 | 456 | 14,71 | 31/31 |
| 2025-09 | 463 | 15,43 | 30/30 |
| **2025-10** | **280** | **9,03** | **19/31** |
| **2025-11** | **13** | **0,43** | **4/30** |
| 2025-12 | 9 | 0,29 | 5/31 |
| 2026-01 | 1 | 0,03 | 1/31 |
| 2026-02 | 1 | 0,04 | 1/28 |
| 2026-03 → 05 | 0 | 0,00 | 0/92 |
| *2026-06* | *6* | *0,20* | *5/30* [TEST] |
| *2026-07* | *8* | *0,30* | *7/27* [TEST] |

*(juin-juillet 2026 relèvent du test scellé ; cités uniquement pour constater
qu'aucune reprise n'y est visible, ils n'entrent dans aucun calcul.)*

Octobre 2025 est mixte (19 jours pleins + 12 jours éteints), d'où sa moyenne
intermédiaire de 9,03.

### 2.5 Profil intra-journalier — le produit n'est **pas** du batch

Vérification faite parce que sa maille déclarée (`jour`) pouvait laisser penser à
un produit journalisé par lot. **Ce n'est pas le cas :**

| Indicateur | Valeur (avant rupture) | Seuil batch | Seuil continu | Verdict |
|---|---|---|---|---|
| Créneaux actifs / jour (médiane) | **11,0** | ≤ 3 | ≥ 10 | **continu** |
| Part du volume sur le pic du jour | **0,143** | ≥ 0,80 | ≤ 0,40 | **continu** |
| Régularité du créneau de pic | 0,047 | ≥ 0,50 | — | **continu** |
| Volume journalier médian | 12,5 | (garde-fou : 5) | — | classable |

Le profil horaire est celui d'une activité commerçante ordinaire : creux nocturne,
montée en matinée, **pic à 18h (11,7 % du volume)**, 84,1 % du volume entre 08h et
20h — une concentration diurne comparable à `Micro Paiement` (84,0 %) et
`emission cash express` (82,7 %), tous deux servis à 15 minutes.

À titre de contraste, les deux produits batch déclarés (`Virement reçu`,
`Prélèvement CNSS`) ont **1 créneau actif par jour et 100 % du volume sur le pic**.

> Le produit est donc à la maille `jour` **pour sa faible densité, pas pour son
> régime de journalisation**. C'est une distinction importante : elle signifie
> qu'il n'y a pas d'objection de principe à le modéliser à une maille fine.

### 2.6 Quelle est la nature de l'événement ?

| Description candidate | Verdict |
|---|---|
| Extinction nette | **Presque, mais pas exactement.** 24 transactions se produisent encore sur les 210 jours post-rupture du développement, dont une le 07/02/2026. Le test scellé montre 14 transactions supplémentaires en juin-juillet 2026. Un produit fermé produit exactement zéro. |
| **Changement de régime vers une intermittence extrême** | **Exact.** Passage d'un régime de 13,4 tx/jour (11 créneaux actifs/jour) à un régime résiduel de 0,114 tx/jour. |
| Activité intermittente (dès l'origine) | **Non.** Avant la rupture, 98,2 % des jours sont actifs. |
| Plusieurs ruptures | **Non.** Une seule (voir 2.7). |
| Reprise | **Non** — voir section 7. |

Le critère d'extinction de la configuration
(`eda.cycle_de_vie.fenetre_extinction_jours: 60`) **ne classe pas ce produit comme
éteint** : le plus long silence du développement est de 99 jours (08/02 → 17/05/2026)
— ce qui, cette fois, **dépasse** le seuil de 60 jours. Contrairement aux Micro
Paiement, ce produit *serait* classé éteint par le critère existant si l'on se
plaçait au 17/05/2026. Mais les 14 transactions de juin-juillet 2026 (test scellé)
montrent que le canal fonctionne toujours.

### 2.7 Une seule rupture, et un creux saisonnier à ne pas confondre

Un creux existe en mars 2025 (moyenne glissante 7 j descendant à 3,43 contre un
niveau médian de 14,0), suivi d'une remontée complète en avril (18,67 tx/jour, le
plus haut niveau de la série). **Ce n'est pas une rupture de régime** : il coïncide
avec le Ramadan 2025 et se retrouve sur d'autres produits. C'est une variation
saisonnière, et le modèle dispose des variables calendaires pour la traiter.

**Un seul changement de régime est détectable.**

---

## 3. Prévisibilité AVANT la rupture — le résultat central

C'est le point décisif de l'analyse, et celui qui distingue ce produit des Micro
Paiement.

### 3.1 Protocole

Trois plis **entièrement antérieurs** à la rupture, construits selon les mêmes
règles que `generer_plis()` (fenêtres de 56 jours contiguës, fenêtre extensible),
bornés au 2025-10-19 :

| Pli | Entraînement | Validation | Volume réel |
|---|---|---|---|
| 1 | 2025-01-15 → 2025-05-04 (110 j) | 2025-05-05 → 2025-06-29 | 937 |
| 2 | 2025-01-15 → 2025-06-29 (166 j) | 2025-06-30 → 2025-08-24 | 711 |
| 3 | 2025-01-15 → 2025-08-24 (222 j) | 2025-08-25 → 2025-10-19 | 864 |

Modèle entraîné sur les 14 produits, hyperparamètres, variables et métriques du
projet, cinq baselines du protocole (alphas du lissage ajustés sur l'entraînement
du pli 1). Convergence : 733 à 1 032 itérations, très au-dessus du seuil
`iterations_minimum_convergence: 5`.

**Ce dispositif n'est pas favorable au modèle** : il lui donne au contraire les
seules périodes où le produit avait du volume à prédire.

### 3.2 Résultat — le LightGBM ne bat aucune baseline

MASE (métrique principale du projet), dénominateur exploitable sur les 3 plis
(0,174 à 0,210, au-dessus du seuil de 0,10) :

| Méthode | Pli 1 | Pli 2 | Pli 3 | **Moyenne** |
|---|---|---|---|---|
| **zéro** | 1,0253 | 0,6490 | 0,7746 | **0,8163** |
| moyenne mobile 4 sem. *(barre métier)* | 1,4873 | 1,0043 | 1,1001 | 1,1972 |
| persistance | 1,4751 | 1,0043 | 1,1433 | 1,2075 |
| lissage exponentiel | 1,5051 | 1,0190 | 1,1609 | 1,2284 |
| **LightGBM** | **1,5025** | **0,9944** | **1,1950** | **1,2306** |
| naïf saisonnier | 1,5838 | 1,0250 | 1,2011 | 1,2700 |

MAE par créneau de 15 minutes :

| Méthode | Pli 1 | Pli 2 | Pli 3 | **Moyenne** |
|---|---|---|---|---|
| **zéro** | 0,1784 | 0,1356 | 0,1628 | **0,1589** |
| moyenne mobile 4 sem. | 0,2587 | 0,2098 | 0,2313 | 0,2333 |
| persistance | 0,2566 | 0,2098 | 0,2403 | 0,2356 |
| lissage exponentiel | 0,2618 | 0,2129 | 0,2440 | 0,2396 |
| **LightGBM** | **0,2614** | **0,2077** | **0,2512** | **0,2401** |
| naïf saisonnier | 0,2755 | 0,2141 | 0,2525 | 0,2474 |

**Le LightGBM est avant-dernier sur les deux métriques, sur la période où le
produit était pleinement actif.** Il est battu de 51 % par le prédicteur zéro et
de 2,8 % par la barre métier du projet. Son MASE moyen de 1,23 signifie qu'il fait
**23 % pire que le naïf saisonnier de référence**.

Ce n'est pas un artefact de zéros (point 9 de la demande) : sur ces trois plis le
produit porte 2 512 transactions réelles et 98 % de jours actifs. **La question
« était-il prévisible quand il était actif ? » reçoit une réponse mesurée, et
c'est non.**

### 3.3 Mise en perspective — les 13 produits servis sur les mêmes plis

Sur exactement le même dispositif, le LightGBM **bat toutes les baselines** pour
le périmètre servi :

| Méthode | Pli 1 | Pli 2 | Pli 3 | **Moyenne** |
|---|---|---|---|---|
| **LightGBM** | **1,0238** | **0,8343** | **0,9803** | **0,9461** |
| lissage exponentiel | 1,1217 | 0,9306 | 1,1213 | 1,0579 |
| persistance | 1,1984 | 1,0198 | 1,2082 | 1,1421 |
| moyenne mobile 4 sem. | 1,2696 | 0,9965 | 1,1913 | 1,1525 |
| naïf saisonnier | 1,4988 | 1,1646 | 1,4433 | 1,3689 |
| zéro | 1,8153 | 1,5887 | 2,1270 | 1,8436 |

Le protocole fonctionne donc bien ; c'est **ce produit** qui n'est pas prévisible
à 15 minutes. Classement par produit (MASE LightGBM, plis pré-rupture) :

| Produit | MASE | Volume |
|---|---|---|
| retrait | 0,113 | 625 315 |
| mobile to mobile réception / émission | 0,581 | 330 921 |
| versement propre | 0,603 | 266 520 |
| CMI TO WALLET | 0,728 | 34 844 |
| versement tiers | 0,817 | 18 134 |
| payement binga | 0,860 | 16 751 |
| Micro Paiement (×2) | 0,893 | 15 194 |
| emission cash express | 1,107 | 4 606 |
| **Paiement Commerçant emission** | **1,231** | **2 512** |
| mobile to mobile Réception Confrère | 1,346 | 25 604 |
| mobile to mobile emission Confrère | 1,414 | 19 422 |
| Paiment facture | 2,365 | 19 646 |

Le produit serait le **11ᵉ sur 14**. Trois produits déjà servis font pire, ce qui
appelle une remarque d'honnêteté : le périmètre actuel n'est pas homogène en
qualité, et « MASE > 1 » n'est pas à lui seul un critère d'exclusion appliqué
aujourd'hui.

### 3.4 Pourquoi — le mécanisme, mesuré

Deux causes indépendantes, toutes deux mesurées :

**(a) L'intensité par créneau est trop faible.** Le produit est le moins dense des
14, à un facteur ~2 du plus creux des produits servis :

| Produit | Intensité (tx/créneau) | % créneaux non nuls |
|---|---|---|
| **Paiement Commerçant emission** | **0,1413** | **11,93 %** |
| emission cash express | 0,2561 | 19,67 % |
| Paiment facture | 0,7948 | 37,07 % |
| Micro Paiement (×2) | 0,8622 | 39,99 % |
| … | | |
| retrait | 39,0075 | 51,90 % |

Le MAE est minimisé par la **médiane conditionnelle**, qui est nulle dès que
l'intensité passe sous ln(2) ≈ 0,693. À λ = 0,1413, la médiane conditionnelle est
nulle **partout** : sous perte L1, la prévision optimale du produit est zéro sur
les 96 créneaux. Aucun modèle continu ne peut battre le prédicteur zéro dans ces
conditions, et l'écart observé (−51 %) est exactement ce que la théorie prévoit.
La distribution observée le confirme : P(Y=0) = 88,07 % contre 86,82 % attendus
sous Poisson(0,1413).

**(b) Il n'y a presque pas de structure intra-journalière reproductible.** Test
en passe strict : un profil (créneau × jour de semaine) ajusté sur les 200
premiers jours, évalué sur les suivants.

| Produit | R² du profil | Gain MAE vs zéro |
|---|---|---|
| versement propre | 0,865 | +74,6 % |
| mobile to mobile émission / réception | 0,732 | +68,3 % |
| versement tiers | 0,557 | +41,7 % |
| Micro Paiement (×2) | 0,469 | +32,7 % |
| retrait | 0,359 | +17,7 % |
| CMI TO WALLET | 0,340 | +43,3 % |
| payement binga | 0,284 | +26,5 % |
| mobile to mobile emission Confrère | 0,218 | +13,9 % |
| **Paiement Commerçant emission** | **0,119** | **−38,1 %** |
| emission cash express | 0,105 | −15,2 % |
| mobile to mobile Réception Confrère | −0,181 | +18,5 % |
| Paiment facture | −0,550 | +12,6 % |

Le produit a un **R² de 0,119 et un gain négatif** : connaître le créneau et le
jour de la semaine dégrade la prévision par rapport à prédire zéro. Le signal
horaire visible dans le profil agrégé (section 2.5) **ne se reproduit pas d'une
semaine à l'autre au niveau du créneau** — il n'émerge qu'en moyenne sur 277 jours.

C'est la différence de fond avec les Micro Paiement (R² 0,469, gain +32,7 %) : ces
derniers avaient une structure fine réelle, ce produit n'en a pas.

---

## 4. Performance du LightGBM 13 produits actuel

Sur les 4 plis officiels, le modèle actuel (qui n'a **jamais vu** ce produit à
l'entraînement) prédit tout de même ses lignes, par transfert depuis les autres
produits :

| Pli | Volume réel | MAE | Biais | MASE | RMSSE |
|---|---|---|---|---|---|
| 1 | 208 | 0,0744 | +0,0167 | 0,3425 | 0,9376 |
| 2 | 10 | 0,0117 | +0,0081 | 0,0608 | 0,2257 |
| 3 | 1 | 0,0036 | +0,0033 | 0,0222 | 0,0869 |
| 4 | 0 | 0,0029 | +0,0029 | 0,0206 | 0,0225 |

Ces MASE très bas sont un **piège de lecture, exactement celui que le point 9 de
la demande signale** : les plis 2 à 4 ne contiennent quasiment aucune transaction
(11 au total sur 16 082 créneaux). Un MASE de 0,02 y mesure la capacité à prédire
zéro, pas la capacité à prévoir le produit. Seul le pli 1 porte du volume, et
encore : sa fenêtre de validation commence le 06/10, soit **14 jours d'activité
suivis de 42 jours d'extinction**. C'est pourquoi la section 3 était nécessaire.

---

## 5. Expérience LightGBM 13 produits vs 14 produits

### 5.1 Dispositif

Deux entraînements par pli (8 au total). **Seule différence : l'ensemble des
produits d'entraînement.** Identiques : plis, variables, hyperparamètres,
preprocessing, métriques, arrêt anticipé, périmètre de validation, graine.
Convergence : 451 à 1 803 itérations, toutes bien au-dessus du seuil.

| Config | Produits | Lignes d'entraînement (pli 4) |
|---|---|---|
| **A** | 13 (périmètre actuel) | 532 674 |
| **B** | 14 (+ le produit) | 573 758 |

### 5.2 Impact sur les 13 produits existants — négligeable

MAE moyen non pondéré :

| Pli | A (13) | B (14) | Variation |
|---|---|---|---|
| 1 | 2,31765 | 2,33201 | **+0,62 %** |
| 2 | 2,33440 | 2,33389 | −0,02 % |
| 3 | 3,23379 | 3,23323 | −0,02 % |
| 4 | 2,35349 | 2,34873 | −0,20 % |
| **Moyenne** | **2,55984** | **2,56196** | **+0,083 %** |
| Écart-type inter-plis | 0,44954 | 0,44757 | −0,4 % |

MAE pondéré par le volume : 5,77413 → 5,77841 (**+0,074 %**).

Par produit (MAE moyen sur 4 plis) :

| Produit | A (13) | B (14) | Variation | Volume |
|---|---|---|---|---|
| Micro Paiement - Réception | 0,10533 | 0,10391 | **−1,35 %** | 2 921 |
| Micro Paiement - Emission | 0,10532 | 0,10395 | −1,29 % | 2 921 |
| retrait | 5,74027 | 5,69758 | −0,74 % | 863 669 |
| Paiment facture | 1,60925 | 1,60486 | −0,27 % | 76 056 |
| emission cash express | 0,48701 | 0,48580 | −0,25 % | 10 427 |
| payement binga | 1,58501 | 1,58136 | −0,23 % | 70 910 |
| CMI TO WALLET | 0,99377 | 0,99187 | −0,19 % | 34 278 |
| mobile to mobile emission Confrère | 1,02666 | 1,02565 | −0,10 % | 33 605 |
| mobile to mobile Réception Confrère | 1,18384 | 1,18289 | −0,08 % | 45 314 |
| mobile to mobile réception | 6,31872 | 6,33987 | +0,33 % | 648 717 |
| mobile to mobile emission | 6,31873 | 6,34086 | +0,35 % | 648 715 |
| versement propre | 6,26889 | 6,29477 | +0,41 % | 500 014 |
| **versement tiers** | 1,53506 | 1,55216 | **+1,11 %** | 52 005 |

**9 produits sur 13 s'améliorent, 4 se dégradent.** L'amplitude maximale est de
±1,35 %, à comparer à la dispersion inter-plis de 0,45 (soit ~17 % du niveau). Le
signe de la variation globale (+0,083 %) n'est **pas distinguable du bruit** :
il est porté par un seul pli sur quatre, et les trois autres sont négatifs.

MASE moyen des 13 produits : −0,03 %, −0,42 %, +0,76 %, −0,32 % selon le pli.
Même conclusion.

> **Réponse aux questions du point 4 :** le MAE des 13 produits ne change pas de
> façon significative (+0,083 %, dans le bruit) ; 4 produits se dégradent de moins
> de 1,2 % et 9 s'améliorent ; le modèle ne tire aucun bénéfice notable de
> l'information supplémentaire ; **le produit ne perturbe pas le modèle global.**

### 5.3 Performance du produit lui-même : B est meilleur que A

| Pli | Volume | MAE (A) | MAE (B) | MASE (A) | MASE (B) | Biais (A) | Biais (B) |
|---|---|---|---|---|---|---|---|
| 1 | 208 | 0,0744 | **0,0707** | 0,3425 | **0,3253** | +0,0167 | **+0,0133** |
| 2 | 10 | 0,0117 | **0,0060** | 0,0608 | **0,0311** | +0,0081 | **+0,0024** |
| 3 | 1 | 0,0036 | **0,0026** | 0,0222 | **0,0156** | +0,0033 | **+0,0022** |
| 4 | 0 | 0,0029 | **0,0009** | 0,0206 | **0,0061** | +0,0029 | **+0,0009** |

L'ajout améliore le produit sur les 4 plis. **Mais la section 3 a établi que cette
amélioration porte essentiellement sur la capacité à prédire zéro** : sur la
période active, le modèle reste derrière toutes les baselines. Les deux résultats
ne se contredisent pas — ils mesurent des choses différentes.

---

## 6. Adaptation post-rupture

### 6.1 Ventilation par phase (config B, 14 produits)

| Phase | Créneaux | Réel moyen | Préd. moyenne | MAE | Biais | Réel max | Préd. max | MAE de « zéro » |
|---|---|---|---|---|---|---|---|---|
| **1. Active** (06→19/10) | 1 320 | 0,1477 | 0,1567 | **0,2236** | +0,0090 | 4 | 1,106 | **0,1477** |
| 2. S+1 (20→26/10) | 672 | 0,0000 | 0,0243 | 0,0243 | +0,0243 | 0 | 0,186 | 0,0000 |
| 2. S+2 (27/10→02/11) | 666 | 0,0000 | 0,0117 | 0,0117 | +0,0117 | 0 | 0,033 | 0,0000 |
| 2. S+3 (03→09/11) | 672 | 0,0000 | 0,0125 | 0,0125 | +0,0125 | 0 | 0,032 | 0,0000 |
| 2. S+4 (10→16/11) | 672 | 0,0089 | 0,0258 | 0,0334 | +0,0169 | 1 | 0,187 | 0,0089 |
| 2. S+5-6 (17→30/11) | 1 344 | 0,0052 | 0,0165 | 0,0207 | +0,0112 | 2 | 0,303 | 0,0052 |
| **3. Inactive** pli 2 | 5 376 | 0,0019 | 0,0042 | 0,0060 | +0,0024 | 1 | 0,117 | 0,0019 |
| **3. Inactive** pli 3 | 5 356 | 0,0002 | 0,0024 | 0,0026 | +0,0022 | 1 | 0,064 | 0,0002 |
| **3. Inactive** pli 4 | 5 350 | 0,0000 | 0,0009 | 0,0009 | +0,0009 | 0 | 0,007 | 0,0000 |

**Ce que mesure chaque phase** (point 9) :
- **Phase 1** — la seule qui mesure une vraie capacité de prévision. Le modèle y
  perd contre zéro (0,2236 contre 0,1477).
- **Phase 2** — la vitesse d'adaptation au choc.
- **Phase 3** — la capacité à ne pas surestimer un produit éteint. Un MAE de
  0,0009 y est **excellent mais ne démontre rien** sur la prévision : la baseline
  zéro y fait 0,0000.

### 6.2 Vitesse d'adaptation — excellente

Trajectoire journalière (somme des 96 créneaux) :

| Jour | Réel | Prédit | | Jour | Réel | Prédit |
|---|---|---|---|---|---|---|
| 18/10 (sam) | 24 | 19,08 | | 24/10 (J+4) | 0 | 1,82 |
| 19/10 (dim) | 9 | 8,62 | | 27/10 (J+7) | 0 | **0,93** |
| **20/10 (J+0)** | **0** | **5,90** | | 03/11 (J+14) | 0 | 1,17 |
| 21/10 (J+1) | 0 | **2,07** | | 10/11 (J+21) | 1 | 2,20 |
| 22/10 (J+2) | 0 | 1,92 | | 20/11 (J+31) | 7 | 3,83 |

| Seuil (prévision journalière) | Atteint |
|---|---|
| < 5 transactions | **J+1** |
| < 2 transactions | **J+2** |
| < 1 transaction | **J+7** |

**Le modèle divise sa prévision par 3 en un jour et par 10 en sept jours**, sans
aucune information sur la cause. Comme pour les Micro Paiement, ce sont les
décalages courts et la moyenne mobile 4 périodes qui font ce travail. La
prédiction maximale par créneau tombe à 0,117 dès le pli 2 et à 0,007 au pli 4 :
**le modèle ne surestime pas durablement.**

Réponses aux questions du point 5 : le modèle ne continue **pas** à surestimer ;
il s'adapte en 1 à 7 jours ; les lags récents suffisent ; les rolling features ne
ralentissent pas l'adaptation de façon visible ; les prédictions deviennent
proches de zéro (0,0009 au pli 4) ; le biais devient négligeable (+0,0009).

> **Le problème redouté — un modèle qui surestimerait durablement un produit
> éteint — n'existe pas dans les données.** C'est le même constat que sur les
> Micro Paiement. Mais ici il ne suffit pas à justifier l'intégration, parce que
> la performance en régime actif est mauvaise.

---

## 7. Analyse de reprise

### 7.1 Aucune reprise sur ce produit

Recherche systématique sur le développement (moyenne glissante 7 jours, niveau de
référence = médiane pré-rupture de 14,0 tx/jour) :

- **Aucun jour post-rupture** où la moyenne glissante 7 j dépasse 50 % du niveau
  antérieur, hors les 3 premiers jours qui ne sont que l'inertie de la fenêtre
  (elle contient encore des jours pré-rupture).
- Maximum post-rupture de la moyenne glissante 7 j : **0,86 tx/jour** (hors
  inertie), contre 14,0 avant.
- Le seul creux-puis-remontée de la série est celui de mars 2025 (Ramadan), qui
  n'est pas un changement de régime.

**Il n'existe aucune reprise pour ce produit.** Le comportement du modèle en cas
de reprise n'est donc **pas mesurable sur ses propres données**.

### 7.2 Analyse secondaire — précédent sur un autre produit

Comme l'établit l'analyse Micro Paiement (section 7), le développement contient un
précédent réel d'extinction puis reprise sur `mobile to mobile emission Confrère` :
39 jours à zéro (24/01 → 02/03/2025), puis reprise brutale le 03/03. Le LightGBM
sur historique complet y **rattrape ~90 % du niveau réel en 3 à 4 jours**, sans
réentraînement.

**Ce n'est pas le même produit** : niveau d'activité, profil et densité diffèrent
(`mobile to mobile emission Confrère` a une intensité de 0,89 tx/créneau contre
0,14 ici). C'est une indication sur le comportement du mécanisme, pas une mesure
transférable. Elle suggère néanmoins qu'une règle figée à zéro serait plus risquée
qu'un modèle en cas de reprise — et cet argument reste valable ici.

---

## 8. Robustesse au changement de régime (fenêtres d'entraînement)

Vingt entraînements (5 fenêtres × 4 plis), modèle 14 produits, seule la borne de
début de l'entraînement change. **Absence de fuite** : les décalages et fenêtres
glissantes sont calculés à l'étape 5 en passé strict ; restreindre les lignes
d'entraînement ne les recalcule pas. Convergence : 247 à 1 803 itérations.

### 8.1 MAE du produit

| Fenêtre | Pli 1 | Pli 2 | Pli 3 | Pli 4 | **Moyenne** |
|---|---|---|---|---|---|
| **complet** | **0,07069** | **0,00601** | 0,00255 | **0,00086** | **0,02003** |
| 180 j | 0,09785 | 0,00783 | 0,00219 | 0,00129 | 0,02729 |
| 90 j | 0,09680 | 0,01022 | **0,00199** | 0,00154 | 0,02764 |
| 60 j | 0,10257 | 0,00670 | 0,00216 | 0,00154 | 0,02824 |
| 30 j | 0,10230 | 0,01051 | 0,00210 | 0,02315 | 0,03452 |

### 8.2 MAE moyen des 13 produits existants

| Fenêtre | Pli 1 | Pli 2 | Pli 3 | Pli 4 | **Moyenne** | Écart-type |
|---|---|---|---|---|---|---|
| **complet** | **2,33201** | **2,33389** | **3,23323** | **2,34873** | **2,56196** | 0,44757 |
| 180 j | 2,35512 | 2,38112 | 3,44914 | 2,43804 | 2,65586 (+3,7 %) | 0,52999 |
| 90 j | 2,48105 | 2,37052 | 3,35436 | 2,52248 | 2,68210 (+4,7 %) | 0,45274 |
| 60 j | 2,46468 | 2,39232 | 3,36933 | 2,64777 | 2,71853 (+6,1 %) | 0,44699 |
| 30 j | 2,51282 | 2,43803 | 3,41466 | 3,27368 | 2,90980 (**+13,6 %**) | 0,50578 |

### 8.3 Le pli 1 découpé — la fenêtre courte nuit là où on l'attendait

| Fenêtre | MAE avant rupture | **MAE après rupture** | Biais après |
|---|---|---|---|
| **complet** | 0,22359 | **0,02056** | **+0,01465** |
| 180 j | 0,22850 | 0,05501 (**×2,7**) | +0,04911 |
| 90 j | 0,22702 | 0,05411 (×2,6) | +0,04804 |
| 60 j | 0,23003 | 0,06078 (×3,0) | +0,05483 |
| 30 j | 0,23731 | 0,05804 (×2,8) | +0,05202 |

**Le comportement est identique à celui des Micro Paiement, et il était demandé de
le vérifier plutôt que de le supposer** : l'historique complet gagne sur les deux
périmètres, et les fenêtres courtes dégradent d'un facteur 2,6 à 3,0 **précisément
sur la période post-rupture** qu'elles étaient censées mieux traiter. Le mécanisme
est le même : la réactivité vient des décalages, pas de la composition de
l'échantillon ; une fenêtre courte prive le modèle des centaines de milliers de
créneaux qui lui enseignent la règle générale « décalages effondrés → prévision
basse ».

> **L'option C (fenêtre récente) est réfutée par les mesures**, sur ce produit
> comme sur les 13 autres.

---

## 9. Une observation qui change le cadre : la maille horaire

Le produit étant candidat à un changement de maille, les trois mailles ont été
mesurées **sur les mêmes plis pré-rupture** (période active), même protocole,
mêmes baselines.

### 9.1 MASE moyen sur la période active

| Méthode | 15 min | **heure** | jour |
|---|---|---|---|
| **LightGBM** | 1,2306 | **1,0050** | 1,6817 |
| moyenne mobile 4 sem. *(barre métier)* | 1,1972 | 1,0582 | **0,9670** |
| persistance | 1,2075 | 1,1996 | 1,3424 |
| lissage exponentiel | 1,2284 | 1,1556 | 1,1197 |
| naïf saisonnier | 1,2700 | 1,2450 | 1,2029 |
| zéro | **0,8163** | 1,1665 | 2,8139 |

| Maille | LightGBM | Meilleure baseline | Gain vs meilleure | Gain vs barre métier |
|---|---|---|---|---|
| 15 min | 1,2306 | 0,8163 (zéro) | **−50,8 %** | −2,8 % |
| **heure** | **1,0050** | 1,0582 (MM 4 sem.) | **+5,0 %** | **+5,0 %** |
| jour | 1,6817 | 0,9670 (MM 4 sem.) | **−73,9 %** | −73,9 % |

**La maille horaire est la seule où le LightGBM bat toutes les baselines,** y
compris la barre métier du projet. À l'heure, l'intensité passe de 0,14 à 0,56
tx/période : encore sous le seuil ln(2) mais assez pour que la structure horaire
devienne exploitable.

### 9.2 Le statu quo (maille jour) est la pire option mesurée

Sur les 4 plis officiels, à la maille jour avec le périmètre officiel
(`tous_produits`) :

| Pli | Volume | MAE | Biais | **MASE** |
|---|---|---|---|---|
| 1 | 209 | 18,909 | **+18,909** | **3,2077** |
| 2 | 10 | 1,737 | +1,637 | 0,3126 |
| 3 | 1 | 0,672 | +0,650 | 0,1411 |
| 4 | 0 | 0,315 | +0,315 | 0,0760 |

Au pli 1, le modèle jour prédit **~19 transactions/jour de trop** — MASE de 3,21,
soit trois fois pire que le naïf saisonnier, et il est battu par toutes les
baselines y compris le prédicteur zéro (0,633). Sur la période active pré-rupture,
son MASE moyen est de 1,68 contre 0,97 pour la moyenne mobile.

Il faut souligner ce que cela implique : **le produit est aujourd'hui mal servi à
sa maille actuelle**, et cela n'avait pas été identifié. Le modèle jour l'ancre sur
son niveau ancien et s'adapte beaucoup plus lentement que le modèle 15 min (biais
de +18,9/jour au pli 1 contre +0,0090 par créneau, soit +0,86/jour, pour le modèle
15 min sur la même période).

### 9.3 Impact d'un passage à l'heure sur les 5 produits horaires

Même dispositif A/B, 4 plis officiels, maille heure :

| Pli | H5 (5 produits) | H6 (6 produits) | Variation |
|---|---|---|---|
| 1 | 0,54682 | 0,54226 | −0,83 % |
| 2 | 0,58635 | 0,58346 | −0,49 % |
| 3 | 0,66910 | 0,66589 | −0,48 % |
| 4 | 0,81700 | 0,81607 | −0,11 % |
| **Moyenne** | **0,65482** | **0,65192** | **−0,443 %** |

**Les 5 produits horaires s'améliorent tous**, sans exception :

| Produit | H5 | H6 | Variation |
|---|---|---|---|
| distribution cash express | 0,46865 | 0,46535 | −0,71 % |
| Virement émis vers AWB | 0,75797 | 0,75327 | −0,62 % |
| Alimentation carte Floussy Propre | 0,67397 | 0,67074 | −0,48 % |
| resiliation | 0,56248 | 0,56071 | −0,31 % |
| Virement émis vers un confrère | 0,81102 | 0,80952 | −0,18 % |

---

## 10. Comparaison des stratégies

### Option A — Maintenir hors du modèle 15 min *(statu quo, maille jour)*

| | |
|---|---|
| **Performance** | **Mauvaise.** MASE 1,68 sur la période active, contre 0,97 pour la moyenne mobile ; MASE 3,21 au pli 1 officiel avec un biais de +18,9 tx/jour. Battu par toutes les baselines à sa maille. |
| **Stabilité** | Médiocre : le modèle jour reste ancré sur l'ancien régime longtemps après la rupture. |
| **Complexité** | Nulle (rien à faire). |
| **Risque** | Le produit reste mal prévu, et cela n'est aujourd'hui pas documenté. |
| **Post-rupture** | Mauvais — adaptation lente. |
| **Reprise** | Non mesurable ; le modèle jour serait le plus lent. |
| **Impact 13 produits** | Aucun. |
| **Objectif « 15 min pour tous »** | **Non tenu.** |

### Option B — Intégrer au modèle 15 min avec historique complet

| | |
|---|---|
| **Performance** | **Insuffisante là où elle compte.** Sur la période active : MASE 1,231, battu par les 5 baselines, −50,8 % contre le prédicteur zéro, −2,8 % contre la barre métier. Les bons chiffres des plis 2-4 mesurent la prédiction de zéros, pas la prévision. |
| **Stabilité** | Bonne (écart-type inter-plis inchangé). |
| **Complexité** | **Très faible** : une ligne dans `maille_prevision`, aucune variable à recalculer. |
| **Risque** | Publier une prévision 15 min dont on a mesuré qu'elle est moins bonne que « zéro » et que la barre métier. |
| **Post-rupture** | **Excellent** : < 2 tx/jour dès J+2, biais +0,0009 au pli 4, préd. max 0,007. |
| **Reprise** | Bonne par transfert (indication, pas mesure sur ce produit). |
| **Impact 13 produits** | **Négligeable : +0,083 %**, dans le bruit ; 9 s'améliorent, 4 se dégradent de < 1,2 %. |
| **Objectif « 15 min pour tous »** | **Tenu.** |

### Option C — Intégrer au 15 min avec fenêtre récente

| | |
|---|---|
| **Performance** | **Réfutée par les mesures.** Dégrade le produit sur la moyenne des 4 plis (0,0200 → 0,0273 à 0,0345) et les 13 produits de +3,7 % à +13,6 %. |
| **Stabilité** | Dégradée (30 j : pli 4 à 0,02315, soit ×27 contre l'historique complet). |
| **Post-rupture** | **Pire, d'un facteur 2,6 à 3,0** — précisément là où la fenêtre courte était censée aider. |
| **Verdict** | **Écartée.** |

### Option D — Stratégie spécifique : servir le produit à la maille **heure**

| | |
|---|---|
| **Performance** | **La seule positive mesurée.** MASE 1,005 sur la période active, **+5,0 % contre la meilleure baseline et contre la barre métier** — le seul dispositif où le modèle apporte quelque chose sur ce produit. |
| **Stabilité** | Bonne ; gain présent sur les 3 plis pré-rupture. |
| **Complexité** | **Très faible** : `"Paiement Commerçant emission": "heure"` dans `maille_prevision`. Le produit est déjà présent dans `features_horaire.parquet` ; aucun code, aucune variable, aucun mécanisme nouveau. |
| **Risque** | Faible. Le seul coût est de ne pas servir ce produit à 15 min. |
| **Post-rupture** | Bon : MAE 0,0040 et biais +0,0040 au pli 4, préd. max faible. |
| **Reprise** | Même mécanisme que B (décalages), à une maille plus dense donc mieux estimée. |
| **Impact 5 produits horaires** | **Positif : −0,443 %**, et **les 5 s'améliorent**. |
| **Objectif « 15 min pour tous »** | **Non tenu pour ce produit** — mais tenu pour les 13 autres, et le produit passe de `jour` à `heure`, soit un rapprochement de l'objectif. |

### Option E — Règle « produit éteint → zéro »

Non retenue et non testée en profondeur, pour la raison établie par l'analyse
Micro Paiement et qui vaut ici : elle repose sur l'hypothèse métier « le produit ne
reviendra pas », que la consigne interdit de poser et qu'aucune donnée ne permet de
vérifier. Elle n'a **aucun chemin de remontée**, là où le modèle en conserve un.
Les 14 transactions de juin-juillet 2026 (test scellé, non utilisées dans les
calculs) rappellent que le canal fonctionne toujours.

---

## 11. Recommandation

> ### **OPTION D — servir « Paiement Commerçant emission » à la maille HEURE, et non à 15 minutes.**

C'est la seule option pour laquelle le LightGBM **bat la barre métier du projet**
sur la période où le produit était réellement actif (+5,0 %), et elle **améliore
les 5 produits horaires existants** (−0,443 %, 5 sur 5).

Application des priorités de décision, dans l'ordre donné :

1. **Qualité réelle des prévisions** — critère décisif ici. Sur la période active :
   heure +5,0 % contre la meilleure baseline ; 15 min −50,8 % ; jour −73,9 %. Un
   seul dispositif produit une prévision utile.
2. **Conservation de l'objectif 15 min** — c'est le seul critère qui plaide pour
   l'option B, et il est explicitement subordonné au premier. La consigne dit :
   *« 15 minutes pour TOUS les produits lorsque cela est statistiquement
   raisonnable »*. **La mesure établit que ce n'est pas raisonnable ici** :
   λ = 0,141 tx/créneau place la médiane conditionnelle à zéro partout, et le
   profil (créneau × jour) a un R² de 0,119 avec un gain négatif contre zéro.
   Servir ce produit à 15 min reviendrait à publier une prévision dont on a mesuré
   qu'elle est moins bonne que « toujours zéro ».
3. **Absence de dégradation des 13 produits** — respectée : ils ne sont pas
   touchés. (L'option B les laisserait aussi intacts, +0,083 %.)
4. **Robustesse aux changements de régime** — l'historique complet gagne partout,
   ce qui est acquis à l'heure comme à 15 min ; les fenêtres courtes sont réfutées.
5. **Simplicité** — une ligne de configuration, aucun code, aucune variable,
   aucun mécanisme de détection.
6. **Coût de calcul** — la maille horaire est 4 fois moins coûteuse que 15 min.

### Réponses aux questions du point 12

1. **Le produit était-il prévisible à 15 min quand il était actif ?**
   **Non.** MASE 1,231 sur 3 plis pré-rupture avec 2 512 transactions réelles ;
   battu par les 5 baselines, dont le prédicteur zéro de 51 %. Cause mesurée :
   intensité de 0,141 tx/créneau (médiane conditionnelle nulle) et structure
   intra-journalière non reproductible (R² 0,119, gain −38,1 % vs zéro).

2. **Le LightGBM global gère-t-il sa rupture ?**
   **Oui, très bien.** Prévision journalière < 2 dès J+2, < 1 dès J+7 ; biais
   +0,0009 et prédiction maximale de 0,007 par créneau au pli 4. Le problème
   redouté de surestimation durable n'existe pas.

3. **Le LightGBM 14 produits est-il meilleur ou pire que le 13 produits ?**
   **Indistinguable.** +0,083 % de MAE sur les 13 produits — un seul pli sur quatre
   est positif, les trois autres négatifs, et l'amplitude est très inférieure à la
   dispersion inter-plis. Sur le produit lui-même, B est meilleur que A sur les
   4 plis, mais essentiellement sur sa capacité à prédire zéro.

4. **L'ajout dégrade-t-il les 13 produits existants ?**
   **Non.** 9 s'améliorent, 4 se dégradent de moins de 1,2 % (max : versement
   tiers, +1,11 %). Ce n'est pas un argument contre l'option B.

5. **Une fenêtre récente apporte-t-elle quelque chose ?**
   **Non, elle dégrade tout.** Le produit (+36 % à 30 j), les 13 produits (+3,7 %
   à +13,6 %), et surtout la période post-rupture (facteur 2,6 à 3,0), c'est-à-dire
   exactement là où elle était attendue.

6. **Existe-t-il une preuve de reprise ?**
   **Non, pas pour ce produit.** Aucun jour post-rupture ne dépasse 50 % du niveau
   antérieur. Le précédent `mobile to mobile emission Confrère` (reprise en 3-4
   jours) est une indication secondaire sur un produit différent, pas une mesure
   transférable.

7. **Quelle option ?** **D** (maille heure).

### Ce qui ferait changer cette recommandation

L'option B (15 min) redeviendrait défendable si l'encadrant juge que
**l'homogénéité d'architecture prime sur la qualité mesurée** — c'est un arbitrage
métier légitime, mais il inverse l'ordre de priorités donné. Dans ce cas, B est
sans danger pour les 13 produits (+0,083 %) et il faudrait publier explicitement
que la prévision de ce produit est moins bonne que le prédicteur zéro sur sa
période active.

**Ce qui n'est en revanche pas défendable, c'est le statu quo (option A).** La
maille jour actuelle donne un MASE de 3,21 au pli 1 avec un biais de +18,9
transactions/jour. Quelle que soit la décision entre B et D, le produit doit
changer de maille.

---

## 12. Limites

1. **Un seul événement de rupture, et aucune reprise sur ce produit.** Le
   comportement du modèle en cas de reprise n'est pas mesurable ici. Le précédent
   cité concerne un produit 6 fois plus dense.

2. **Trois plis pré-rupture seulement**, et ils ont un entraînement plus court que
   les plis officiels (110 à 222 jours contre 264 à 432). Le modèle y est donc
   légèrement désavantagé dans l'absolu — mais **toutes les méthodes le sont de la
   même façon**, et le classement (qui fonde la conclusion) n'en dépend pas. Le
   gain horaire de +5,0 % est présent sur les 3 plis.

3. **L'arrêt anticipé consomme la validation**, limite déjà documentée en 6b : les
   MAE de validation sont légèrement optimistes. Elle affecte toutes les
   configurations identiquement.

4. **Le test scellé n'a pas été ouvert.** Les 14 transactions de juin-juillet 2026
   sont citées deux fois pour constater l'absence de reprise et le fait que le
   canal fonctionne toujours ; elles n'entrent dans aucun calcul, aucune sélection.
   Les chiffres définitifs devront venir du backtesting glissant de l'étape 10.

5. **La cause de la rupture reste inconnue.** `regime_tarifaire` est un
   identifiant, sans montant ni frais. La brutalité de la transition (un jour,
   sans décroissance) décrit la **forme** du signal, pas sa cause. Aucune
   hypothèse marketing n'est posée nulle part dans ce rapport.

6. **`Paiement commerçant réception` n'a pas été analysé.** Ses indicateurs sont
   quasi identiques (11 créneaux actifs/jour, part de pic 0,143, 84,2 % diurne,
   77 créneaux non nuls) : les deux séries sont vraisemblablement les deux faces
   d'une même transaction, comme les Micro Paiement. **Si l'option D est retenue,
   la même décision doit lui être appliquée**, après vérification explicite de
   l'identité des deux séries — non faite ici.

7. **L'option D n'a pas été évaluée sur les 4 plis officiels pour la période
   active**, par construction : les plis officiels commencent après la rupture. La
   comparaison des mailles repose sur les 3 plis pré-rupture.

8. **Le seuil de 5 % du maximum sur moyenne glissante 30 j** utilisé par le
   diagnostic cité est structurellement en retard d'environ une fenêtre. Si cette
   méthode sert ailleurs dans le projet, ses dates sont à revoir.

---

## Annexe — Reproductibilité

Scripts d'analyse, **hors du dépôt** (répertoire temporaire de la session) — cette
analyse est exploratoire et n'a rien figé :

| Script | Objet |
|---|---|
| `a1_rupture.py`, `a2_rupture_detail.py` | datation de la rupture, comparaison des 3 hypothèses |
| `a3_regime.py`, `a4b_profil.py` | régime de journalisation, profil intra-journalier |
| `b1_ab.py`, `b2_ab_analyse.py` | expérience A/B 13 vs 14 produits (8 entraînements) |
| `c1_previsibilite.py` | plis pré-rupture, LightGBM vs 5 baselines |
| `c2_pourquoi.py` | intensité, médiane conditionnelle, R² du profil |
| `c3_mailles.py`, `f1_option_heure.py` | comparaison des 3 mailles, option D (8 entraînements) |
| `d1_postrupture.py` | ventilation par phase, trajectoire journalière |
| `e1_reprise.py` | recherche de reprise, 20 entraînements par fenêtre |

Sorties : `ab_detail.csv`, `ab_predictions.parquet`, `pre_rupture_detail.csv`,
`mailles_pre_rupture.csv`, `fenetres_detail.csv`, `option_heure.csv`,
`option_jour.csv`, `intensites.csv`, `structure_r2.csv`.

Graine `42` (`fixer_graines()`), configuration lue par `load_config()`.
**`config/config.yaml` n'a pas été modifié** — les périmètres expérimentaux sont
imposés sur des copies en mémoire.
