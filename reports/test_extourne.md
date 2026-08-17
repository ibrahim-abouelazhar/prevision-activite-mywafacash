# EXTOURNE — Phase TESTER

**Aucune modification du code officiel.** `config.yaml`, modèle officiel, features
officielles, plis et test scellé sont intacts. `charger_test()` **n'a pas été
appelé**. Toutes les variantes sont dans des scripts temporaires isolés, qui
appellent les fonctions du projet en **lecture seule** (`entrainer`, `predire`,
`generer_plis`, `decouper_developpement`, `preparer_categorielles`).

---

## 1. Objectif

> Quelle stratégie permet de produire la meilleure prévision d'Extourne,
> idéalement à 15 minutes, sans dégrader artificiellement les résultats ?

**Réponse obtenue : aucune.** Sur les quatre plis officiels, **aucune méthode
testée — y compris le LightGBM 15 min du projet — ne bat le prédicteur zéro en
MAE.** Le détail qui suit explique pourquoi, et pourquoi ce n'est pas seulement un
artefact du MAE.

---

## 2. Protocole expérimental

**Données.** Jeux de variables officiels (`features_15min/horaire/jour.parquet`),
restreints au développement par `decouper_developpement()`. À 15 min, Extourne
compte **46 641 lignes sur 487 jours, volume 2 206** — et non 48 192/2 539 comme
dans le panel brut : la montée en charge des décalages (`lag_1344` = 14 jours)
retire les premiers jours. C'est le périmètre que voit réellement le modèle, donc
le périmètre d'évaluation.

**Plis.** Les 4 plis officiels de `generer_plis()`, non redéfinis :

| Pli | Validation | Volume Extourne val. |
|---:|---|---:|
| 1 | 2025-10-06 → 11-30 | 498 |
| 2 | 2025-12-01 → 2026-01-25 | 65 |
| 3 | 2026-01-26 → 03-22 | 784 |
| 4 | 2026-03-23 → 05-17 | 229 |

**Passé strict.** Chaque baseline dépendante du pli (règle machine, calendaire,
hybride, journées extrêmes) est ajustée **uniquement sur le train du pli**. Les
baselines de série (persistance, naïf saisonnier, moyenne mobile 4 semaines) sont
calculées en décalage strict sur la série ordonnée. Aucune information future n'est
utilisée.

**Périmètre identique.** Toutes les méthodes sont évaluées sur exactement les mêmes
lignes de validation.

**Métriques.** MAE, RMSE, biais signé, volume réel/prédit, ratio, erreur relative,
plus les ventilations : MAE sur jours actifs, sur créneaux réellement non nuls, sur
créneaux à zéro, et lectures avec/sans journées extrêmes.

---

## 3. Expérience 1 — Baselines

Construction de chaque baseline :

| Baseline | Construction | Information utilisée |
|---|---|---|
| **zéro** | prédit 0 partout | aucune |
| **persistance** | valeur du créneau précédent | t−1 |
| **naïf saisonnier** | même créneau la semaine précédente | t−672 |
| **moyenne mobile 4s** | moyenne des 4 mêmes créneaux hebdomadaires précédents | t−672…t−2688 |
| **règle machine** | slot le plus fréquemment actif dans les **90 derniers jours du train** ; valeur = médiane de ce slot sur le train | train du pli |
| **calendaire slot × jour de semaine** | moyenne du train par (slot, jour de semaine) | train du pli |

### Résultats par pli (MAE)

| Méthode | Pli 1 | Pli 2 | Pli 3 | Pli 4 | **Moyenne** |
|---|---:|---:|---:|---:|---:|
| **zéro** | 0,0932 | 0,0121 | 0,1464 | 0,0428 | **0,0736** |
| règle machine | 0,0950 | 0,0192 | 0,1486 | 0,0503 | 0,0783 |
| calendaire slot×dow | 0,1113 | 0,0438 | 0,1730 | 0,0874 | 0,1039 |
| persistance | 0,1059 | 0,0242 | 0,2257 | 0,0856 | 0,1103 |
| naïf saisonnier | 0,1849 | 0,0246 | 0,2698 | 0,0828 | 0,1405 |
| moyenne mobile 4s | 0,1674 | 0,0432 | 0,2357 | 0,1217 | 0,1420 |

**Le prédicteur zéro gagne sur les 4 plis.** La règle machine — la stratégie
directement issue de l'analyse — arrive deuxième, à 6 % derrière, et ne bat zéro
sur aucun pli.

**Note importante sur l'horaire appris.** La règle machine apprend le slot dominant
sur le train. Résultat, testé avec **cinq fenêtres d'apprentissage différentes**
(train complet, 180 j, 90 j, 56 j, 28 j) :

| Pli | Slot appris | Slot réellement dominant en validation | Correct ? |
|---:|---|---|:---:|
| 1 | 25 (06:00) | 25 (06:00) | oui |
| 2 | 25 (06:00) | 25 (06:00) | oui |
| 3 | 25 (06:00) | 25 (06:00) | oui |
| **4** | **25 (06:00)** | **33 (08:00)** | **non** |

**Les cinq fenêtres donnent le même résultat, y compris la fenêtre de 28 jours.**
La bascule 06:00 → 08:00 n'est pas rattrapable par un raccourcissement de
l'historique : au moment où le pli 4 commence, le slot 06:00 est encore majoritaire
dans le train. Le changement de régime est **structurellement non anticipable** avec
ce découpage.

---

## 4. Expérience 2 — Prévisibilité de l'occurrence journalière

Cible binaire : actif = 1 si volume du jour > 0.

### Résultats par pli

| Méthode | Pli | Acc. | Précision | Rappel | F1 | Bal. acc. | TP/TN/FP/FN |
|---|---:|---:|---:|---:|---:|---:|---|
| **même jour j−7** | 1 | 0,607 | 0,697 | 0,657 | 0,677 | 0,591 | 23/11/10/12 |
| | 2 | 0,643 | 0,500 | 0,650 | 0,565 | 0,644 | 13/23/13/7 |
| | 3 | 0,768 | 0,862 | 0,735 | 0,794 | 0,777 | 25/18/4/9 |
| | 4 | 0,625 | 0,677 | 0,697 | 0,687 | 0,609 | 23/12/11/10 |
| **persistance** | 1 | 0,536 | 0,629 | 0,629 | 0,629 | 0,505 | 22/8/13/13 |
| | 2 | 0,571 | 0,400 | 0,400 | 0,400 | 0,533 | 8/24/12/12 |
| | 3 | 0,768 | 0,818 | 0,794 | 0,806 | 0,761 | 27/16/6/7 |
| | 4 | 0,643 | 0,697 | 0,697 | 0,697 | 0,631 | 23/13/10/10 |
| **règle jour de semaine** | 1-4 | 0,375-0,679 | 0,50-0,75 | 0,11-0,65 | 0,19-0,62 | 0,46-0,67 | — |
| **taux de base** | 1-4 | 0,375-0,643 | 0 | 0 | 0 | 0,500 | — |

### Moyennes

| Méthode | Accuracy | Précision | Rappel | F1 | **Bal. accuracy** |
|---|---:|---:|---:|---:|---:|
| **même jour j−7** | 0,661 | 0,684 | 0,685 | **0,681** | **0,655** |
| persistance | 0,630 | 0,636 | 0,630 | 0,633 | 0,608 |
| règle jour de semaine | 0,562 | 0,625 | 0,452 | 0,499 | 0,592 |
| taux de base | 0,506 | 0 | 0 | 0 | 0,500 |

**C'est le seul résultat positif de toute la session.** La structure détectée à
l'analyse (ACF indicatrice +0,276 au lag 7) **se confirme hors échantillon** : la
règle « même jour la semaine dernière » atteint une balanced accuracy de **0,655**
contre 0,500 pour le taux de base, et elle est **positive sur les 4 plis**
(0,591 / 0,644 / 0,777 / 0,609).

Ce n'est pas un score élevé — 0,655 signifie qu'on se trompe environ une fois sur
trois — mais c'est une information réelle et reproductible.

**Avertissement, comme demandé :** cette prévision d'occurrence n'est **pas** une
prévision de volume. Savoir qu'un jour sera actif ne dit rien du nombre de
transactions, et l'expérience 7 le démontre chiffres à l'appui.

---

## 5. Expérience 3 — Composante machine

Performance **restreinte aux slots 25 et 33** (les 112 créneaux machine de chaque
fenêtre de validation) :

| Pli | Méthode | MAE | Volume réel | Volume prédit | Ratio |
|---:|---|---:|---:|---:|---:|
| 1 | zéro | **0,357** | 40 | 0 | 0,00 |
| 1 | règle machine | 0,446 | 40 | 56 | 1,40 |
| 1 | moyenne mobile 4s | 0,404 | 40 | 18,25 | 0,46 |
| 2 | zéro | **0,250** | 28 | 0 | 0,00 |
| 2 | règle machine | 0,589 | 28 | 56 | 2,00 |
| 3 | zéro | **1,027** | 115 | 0 | 0,00 |
| 3 | règle machine | 1,134 | 115 | 56 | 0,49 |
| 4 | zéro | **1,768** | 198 | 0 | 0,00 |
| 4 | règle machine | 2,125 | 198 | 56 | 0,28 |

**Même sur son propre terrain, la règle machine perd contre zéro sur les 4 plis.**

La raison est celle établie à l'analyse : le créneau machine est un rendez-vous
très régulier où il ne se passe presque rien (médiane = 1 transaction, CV = 5,10,
autocorrélation des volumes = −0,014). Prédire « 1 » à chaque occurrence coûte plus
cher en MAE que prédire 0, parce que le slot est inactif la majorité des jours.

**Conclusion de l'expérience 3 : la composante machine n'apporte pas
d'information prédictive exploitable.** Elle est réelle et statistiquement
incontestable — mais sa régularité porte sur *l'heure*, pas sur *l'occurrence* ni
sur *le volume*.

---

## 6. Expérience 4 — LightGBM 15 min

Modèle officiel, features officielles, périmètre `produits_servis` de la
configuration, arrêt anticipé.

| Pli | Itérations | MAE | RMSE | Biais | Vol. réel | Vol. prédit | Ratio | MAE jours actifs | MAE créneaux actifs |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 451 | 0,1257 | 2,7126 | −0,0200 | 498 | 391,1 | 0,785 | 0,1916 | 8,407 |
| 2 | 471 | 0,0333 | 0,2630 | +0,0094 | 65 | 115,7 | 1,781 | 0,0692 | 2,570 |
| 3 | 1703 | 0,2375 | 2,3691 | −0,0163 | 784 | 697,0 | 0,889 | 0,3842 | 4,360 |
| 4 | 1171 | 0,0945 | 0,7269 | +0,0110 | 229 | 287,9 | 1,257 | 0,1536 | 4,753 |
| **Moy.** | | **0,1228** | **1,5179** | **−0,0039** | | | **1,178** | 0,1997 | **5,023** |

Le modèle converge normalement (451 à 1 703 itérations, bien au-dessus du seuil
`iterations_minimum_convergence: 5`). Aucune fuite détectée : les variables sont
celles du jeu officiel, toutes en passe strict par construction (`shift(1)` avant
`rolling`), et `colonnes_exclues` retire la date et les marqueurs.

**MAE 0,1228 contre 0,0736 pour zéro : le modèle est 67 % moins bon.** Il perd sur
les 4 plis.

### Mais le MAE ne suffit pas — regardons ce que le modèle fait de bien

| Critère | LGBM 15 min | zéro | Verdict |
|---|---:|---:|---|
| MAE | 0,1228 | **0,0736** | zéro |
| **RMSE** | **1,5179** | 1,5975 | **LGBM** |
| **Biais** | **−0,0039** | −0,0736 | **LGBM** |
| **Ratio volume** | **1,178** | 0,000 | **LGBM** |
| **MAE créneaux non nuls** | **5,023** | 5,525 | **LGBM** |

**Le LightGBM n'est pas un mauvais modèle : c'est un modèle qui fait un autre
compromis.** Il est le seul à restituer le volume (ratio 1,18 contre 0,00), le seul
quasi non biaisé (−0,004 contre −0,074), le meilleur en RMSE, et le meilleur sur
les créneaux réellement actifs (5,023, le meilleur de toutes les méthodes testées).

C'est exactement l'avertissement du protocole : **le MAE de zéro est
artificiellement bon** parce que 98,9 % des créneaux sont nuls. Zéro obtient le
meilleur MAE en ne prédisant jamais rien, avec un biais de −100 % sur le volume.

### Le problème réel : le placement intra-journalier

| Pli | Corrélation profil réel/prédit | Slot réel dominant | Slot prédit dominant | Volume prédit tombant sur un slot réellement actif |
|---:|---:|---|---|---:|
| 1 | 0,628 | 70 (17:15) | 71 (17:30) | 53,2 % |
| 2 | 0,205 | 25 (06:00) | 69 (17:00) | 22,8 % |
| 3 | 0,235 | 67 (16:30) | 68 (16:45) | 78,6 % |
| **4** | **0,071** | **33 (08:00)** | **34 (08:15)** | **19,8 %** |

Détail du pli 4, slots 32 à 36 :

| Slot | Heure | Réel | Prédit |
|---:|---|---:|---:|
| 32 | 07:45 | 0 | 1,0 |
| **33** | **08:00** | **181** | **7,1** |
| **34** | **08:15** | **0** | **55,6** |
| 35 | 08:30 | 0 | 9,3 |
| 36 | 08:45 | 0 | 8,7 |

**Le modèle place son volume à 08:15 alors que toute la réalité est à 08:00.** Un
créneau d'écart — 15 minutes — et la prédiction est intégralement fausse. Il a
appris « il se passe quelque chose le matin » sans retrouver le créneau exact, parce
que dans son historique le rendez-vous était à 06:00.

La corrélation des profils chute de 0,628 (pli 1) à **0,071** (pli 4) : le modèle
se dégrade précisément sur le pli le plus récent, celui qui ressemble le plus au
test.

---

## 7. Expérience 5 — LightGBM 1 heure

| Pli | MAE | RMSE | Biais | Ratio volume |
|---:|---:|---:|---:|---:|
| 1 | 0,4395 | 10,194 | −0,2824 | 0,238 |
| 2 | 0,1021 | 0,508 | +0,0185 | 1,383 |
| 3 | 0,7463 | 5,495 | −0,2884 | 0,506 |
| 4 | 0,2518 | 1,272 | −0,0399 | 0,766 |
| **Moy.** | **0,3850** | **4,367** | **−0,1481** | **0,723** |

⚠️ Les MAE de mailles différentes **ne sont pas comparables directement** (une ligne
horaire agrège 4 créneaux, l'erreur y est mécaniquement plus grande). La comparaison
qui a du sens porte sur le **biais** et le **ratio de volume**, invariants d'échelle.

**La maille horaire dégrade tout** : biais de −0,148 (contre −0,004 à 15 min), ratio
de volume 0,723 (contre 1,178), et une sous-estimation systématique sur 3 plis sur 4.
L'agrégation horaire n'apporte donc **rien** — ce que l'analyse avait anticipé
(les créneaux voisins de 06:00 et 08:00 étant vides, l'agrégation ne récupère aucune
information) mais qui se vérifie ici en pire : elle fait perdre.

**Réagrégation/désagrégation :** sans intérêt à explorer, puisque la source horaire
est déjà moins bonne que la source 15 min.

---

## 8. Expérience 6 — LightGBM jour

| Pli | MAE | RMSE | Biais | Vol. réel | Vol. prédit | Ratio |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 27,39 | 57,51 | +13,40 | 498 | 1 248,2 | **2,507** |
| 2 | 3,13 | 3,70 | +2,30 | 65 | 194,0 | **2,984** |
| 3 | 13,49 | 29,55 | −4,13 | 784 | 552,8 | 0,705 |
| 4 | 5,21 | 7,43 | +2,30 | 229 | 357,7 | **1,562** |
| **Moy.** | **12,30** | **24,55** | **+3,467** | | | **1,939** |

**Résultat le plus mauvais du lot.** Le modèle journalier surestime le volume d'un
facteur **1,9 en moyenne**, avec un biais positif de +3,47 transactions par jour —
sur un produit dont la médiane journalière est de 0. Au pli 1 il prédit 1 248
transactions pour 498 réelles.

L'explication est le périmètre d'entraînement : à la maille jour,
`perimetre_entrainement` vaut `tous_produits` (D-005). Le modèle apprend sur les 46
produits, dont les denses, et transfère à Extourne un niveau qui n'a rien à voir
avec le sien.

**Sur la restitution 15 min :** la question ne se pose pas. Une prévision
journalière fausse d'un facteur 2 ne peut pas être désagrégée utilement, et
l'analyse a montré qu'aucun profil intra-journalier stable n'existe pour la porter
(l'heure dominante change à chaque pli).

---

## 9. Expérience 7 — Stratégie hybride

Architecture testée : détecteur d'occurrence (règle j−7, meilleur de l'expérience 2)
× volume médian d'un jour actif appris sur le train × profil intra-journalier appris
sur le train.

**Aucune information future n'est utilisée** : la décision d'occurrence repose sur
j−7, le volume médian et le profil viennent du train du pli.

| Pli | Vol. médian train | MAE | RMSE | Biais | Ratio volume |
|---:|---:|---:|---:|---:|---:|
| 1 | 3,0 | 0,0995 | 3,3074 | −0,0809 | 0,132 |
| 2 | 3,0 | 0,0204 | 0,2562 | −0,0024 | 0,800 |
| 3 | 3,0 | 0,1520 | 2,1366 | −0,1356 | 0,074 |
| 4 | 4,0 | 0,0540 | 0,6799 | −0,0302 | 0,294 |
| **Moy.** | | **0,0815** | **1,5950** | **−0,0623** | **0,325** |

L'hybride est la **troisième meilleure méthode en MAE** (0,0815), derrière zéro
(0,0736) et la règle machine (0,0783). Il ne bat zéro sur aucun pli.

### Le test décisif : la borne supérieure avec occurrence parfaite

J'ai testé une variante **oracle** — occurrence connue à l'avance (non utilisable en
production, uniquement comme borne supérieure) :

| Méthode | MAE | Ratio volume |
|---|---:|---:|
| hybride j−7 | 0,0815 | 0,325 |
| **hybride avec occurrence PARFAITE** | **0,0803** | **0,392** |
| zéro | **0,0736** | 0,000 |

**Même avec une prévision d'occurrence parfaite, l'hybride ne bat pas zéro.**

C'est le résultat le plus important de la session. Il démontre que **le goulot
d'étranglement n'est pas la détection de l'occurrence** — elle est déjà à 0,655 de
balanced accuracy, et la perfection n'apporterait que 1,5 % de MAE. Le goulot est le
**volume** : savoir qu'un jour est actif ne permet pas de savoir combien de
transactions il portera, ni à quel créneau.

L'expérience 2 avait trouvé la seule structure exploitable du produit. L'expérience
7 démontre que cette structure **ne suffit pas** à produire une prévision utile.

---

## 10. Expérience 8 — Sensibilité au changement de régime

Fenêtre récente reproductible : 120 derniers jours du train de chaque pli.

| Méthode | Pli 1 | Pli 2 | Pli 3 | **Pli 4** | Moyenne |
|---|---:|---:|---:|---:|---:|
| LGBM 15 min (historique complet) | 0,1257 | 0,0333 | 0,2375 | 0,0945 | **0,1228** |
| LGBM 15 min (fenêtre 120 j) | 0,1500 | 0,0428 | 0,2291 | **0,0840** | 0,1265 |

Ratio de volume :

| Méthode | Pli 1 | Pli 2 | Pli 3 | **Pli 4** |
|---|---:|---:|---:|---:|
| historique complet | 0,785 | 1,781 | 0,889 | 1,257 |
| **fenêtre 120 j** | 0,708 | 2,573 | 0,859 | **1,003** |

**Sur le pli 4 — le régime post-bascule — la fenêtre récente est meilleure** : MAE
0,0840 contre 0,0945 (−11 %), ratio de volume **1,003** (contre 1,257) et biais
+0,0001 (contre +0,0110). C'est le calage de volume le plus parfait de toute la
session.

**Mais en moyenne elle est légèrement pire** (0,1265 contre 0,1228), et elle dégrade
nettement les plis 1 et 2. Elle ne corrige pas non plus le défaut central : au pli 4
elle prédit toujours **slot 34 (08:15)** au lieu du slot 33, avec seulement 7,1 de
volume sur le bon créneau contre 61 sur le mauvais.

**Conclusion : la fenêtre récente aide au calage du volume, pas au placement
horaire.** Le gain est réel mais marginal, et il ne résout pas le problème.

---

## 11. Analyse des journées extrêmes

Seuil identifié **sur le train uniquement** (q95 des jours actifs du train), sans
aucune fuite :

| Pli | Seuil q95 (train) | Journées extrêmes en validation | Volume porté |
|---:|---:|---:|---|
| 1 | 17,2 | **1** | 410 / 498 = **82,3 %** |
| 2 | 15,3 | 0 | — |
| 3 | 14,7 | **13** | 668 / 784 = **85,2 %** |
| 4 | 52,5 | 0 | — |

### Lecture A (globale) vs Lecture B (hors extrêmes) vs Lecture C (extrêmes seuls)

MAE :

| Méthode | Lecture | Pli 1 | Pli 2 | Pli 3 | Pli 4 |
|---|---|---:|---:|---:|---:|
| **zéro** | A global | 0,0932 | 0,0121 | 0,1464 | 0,0428 |
| | B hors extrêmes | **0,0168** | 0,0121 | **0,0282** | 0,0428 |
| | C extrêmes seuls | 4,2708 | — | 0,5353 | — |
| **LGBM 15 min** | A global | 0,1257 | 0,0333 | 0,2375 | 0,0945 |
| | B hors extrêmes | 0,0560 | 0,0333 | 0,0720 | 0,0945 |
| | **C extrêmes seuls** | **3,9405** | — | **0,7821** | — |

**Réponse à la question posée** — le modèle est-il incapable de prédire les
événements rares, ou mauvais partout ?

**Il est mauvais partout, mais moins mauvais que zéro sur les événements rares.**
Sur le pli 1, restreint à la seule journée extrême (2025-11-07, 410 transactions),
le LGBM obtient un MAE de **3,94 contre 4,27 pour zéro** — il est le seul à capter
une partie de l'événement (ratio de volume 0,442 contre 0,000). Sur le pli 3, en
revanche, zéro l'emporte (0,535 contre 0,782).

Hors journées extrêmes, l'écart se creuse en faveur de zéro (0,0168 contre 0,0560
au pli 1) : **le modèle paye cher ses prédictions non nulles sur les 98,9 % de
créneaux vides**, et ne les rentabilise que sur une journée exceptionnelle.

Les journées extrêmes ne sont pas supprimées de l'évaluation — elles font partie du
problème métier, et le tableau ci-dessus montre qu'elles portent 82 à 85 % du volume
des plis où elles apparaissent.

---

## 12. Comparaison par fold — tableaux obligatoires

### MAE par méthode et par pli (15 min)

| Méthode | Fold 1 | Fold 2 | Fold 3 | Fold 4 | **Moyenne** |
|---|---:|---:|---:|---:|---:|
| **zéro** | **0,0932** | **0,0121** | **0,1464** | **0,0428** | **0,0736** |
| règle machine | 0,0950 | 0,0192 | 0,1486 | 0,0503 | 0,0783 |
| hybride j−7 | 0,0995 | 0,0204 | 0,1520 | 0,0540 | 0,0815 |
| calendaire slot×dow | 0,1113 | 0,0438 | 0,1730 | 0,0874 | 0,1039 |
| persistance | 0,1059 | 0,0242 | 0,2257 | 0,0856 | 0,1103 |
| LGBM 15 min | 0,1257 | 0,0333 | 0,2375 | 0,0945 | 0,1228 |
| LGBM 15 min fenêtre 120 j | 0,1500 | 0,0428 | 0,2291 | **0,0840** | 0,1265 |
| naïf saisonnier | 0,1849 | 0,0246 | 0,2698 | 0,0828 | 0,1405 |
| moyenne mobile 4s | 0,1674 | 0,0432 | 0,2357 | 0,1217 | 0,1420 |

**Le classement est identique sur les 4 plis** pour les trois premières méthodes.
C'est une stabilité remarquable — et un mauvais signe : elle indique que le
classement est déterminé par la structure du problème (98,9 % de zéros) et non par
la qualité des méthodes.

### Biais par pli

| Méthode | Biais P1 | Biais P2 | Biais P3 | Biais P4 |
|---|---:|---:|---:|---:|
| persistance | 0,0000 | 0,0000 | 0,0000 | 0,0000 |
| naïf saisonnier | +0,0015 | +0,0026 | −0,0099 | +0,0037 |
| **LGBM 15 min** | **−0,0200** | **+0,0094** | **−0,0163** | **+0,0110** |
| LGBM fenêtre 120 j | −0,0272 | +0,0190 | −0,0206 | **+0,0001** |
| moyenne mobile 4s | −0,0168 | +0,0222 | −0,0507 | +0,0439 |
| calendaire slot×dow | −0,0678 | +0,0248 | −0,1131 | +0,0049 |
| hybride j−7 | −0,0809 | −0,0024 | −0,1356 | −0,0302 |
| règle machine | −0,0827 | −0,0017 | −0,1359 | −0,0323 |
| **zéro** | **−0,0932** | **−0,0121** | **−0,1464** | **−0,0428** |

**Le prédicteur zéro a le biais le plus négatif sur les 4 plis** — par construction :
il ne prédit jamais rien. Le LGBM est la méthode non triviale la mieux calibrée.

### Ratio volume prédit / réel par pli

| Méthode | P1 | P2 | P3 | P4 |
|---|---:|---:|---:|---:|
| **zéro** | **0,000** | **0,000** | **0,000** | **0,000** |
| règle machine | 0,112 | 0,862 | 0,071 | 0,245 |
| hybride j−7 | 0,132 | 0,800 | 0,074 | 0,294 |
| calendaire slot×dow | 0,272 | 3,051 | 0,228 | 1,115 |
| **LGBM 15 min** | 0,785 | 1,781 | **0,889** | 1,257 |
| **LGBM fenêtre 120 j** | 0,708 | 2,573 | 0,859 | **1,003** |
| naïf saisonnier | **1,016** | 1,215 | 0,932 | 1,087 |
| persistance | 1,000 | 1,000 | 1,000 | 1,000 |
| moyenne mobile 4s | 0,820 | 2,838 | 0,656 | 2,019 |

### Focus sur le Fold 4 — le régime post-bascule

Le pli 4 est le plus proche du test et le seul où le slot 08:00 domine.

| Méthode | MAE | RMSE | Biais | Ratio vol. | MAE créneaux actifs |
|---|---:|---:|---:|---:|---:|
| zéro | **0,0428** | 0,6818 | −0,0428 | 0,000 | 4,872 |
| règle machine | 0,0503 | 0,6848 | −0,0323 | 0,245 | 4,702 |
| hybride j−7 | 0,0540 | **0,6799** | −0,0302 | 0,294 | 4,791 |
| **LGBM fenêtre 120 j** | 0,0840 | 0,7319 | **+0,0001** | **1,003** | 4,772 |
| LGBM 15 min | 0,0945 | 0,7269 | +0,0110 | 1,257 | **4,753** |

Sur ce pli, la fenêtre récente offre le meilleur calage de volume jamais observé
(ratio 1,003, biais +0,0001) — mais avec un MAE 96 % plus mauvais que zéro, et un
placement horaire faux (08:15 au lieu de 08:00).

**Aucune méthode ne fonctionne sur le fold 4.** Celles qui ont un bon MAE ne
prédisent rien ; celle qui restitue le volume le place au mauvais créneau.

---

## 13. Comparaison globale et analyse des compromis

Le protocole demande de ne pas déclarer un gagnant sur le seul MAE. Application des
8 critères :

| Critère | Meilleur | Valeur |
|---|---|---|
| 1. MAE | **zéro** | 0,0736 |
| 2. RMSE | **LGBM 15 min** | 1,5179 |
| 3. Biais | **LGBM 15 min** | −0,0039 |
| 4. Volume prédit/réel | **LGBM 15 min** | 1,178 |
| 5. Robustesse entre plis | zéro (classement stable) | — |
| 6. MAE jours actifs | **zéro** | 0,1241 |
| 7. MAE créneaux actifs | **LGBM 15 min** | 5,023 |
| 8. Événements extrêmes | **LGBM 15 min** (pli 1) | 3,94 vs 4,27 |

**Score : 4 critères pour LGBM, 3 pour zéro.** Aucune méthode ne domine.

Ce partage est exactement le compromis annoncé par le protocole : **une amélioration
de MAE accompagnée d'un fort biais négatif n'est pas une victoire.** Zéro gagne le
MAE au prix d'un biais de −100 % sur le volume. Le LGBM restitue le volume au prix
d'un MAE 67 % plus élevé.

**Il n'y a pas de gagnant parce que les deux méthodes échouent différemment sur un
problème qui n'admet pas de bonne solution.** Zéro n'est pas une prévision. Le LGBM
est une prévision mal placée dans le temps — au pli 4, 80 % de son volume tombe sur
des créneaux vides.

---

## 14. Analyse spécifique de la sortie 15 min

> Peut-on produire une prévision 15 min d'Extourne réellement meilleure que les
> baselines et suffisamment fiable ?

**Réponse : C — NON.**

Les preuves, dans l'ordre de gravité :

1. **Aucune méthode ne bat le prédicteur zéro en MAE**, sur aucun des 4 plis. Le
   LGBM 15 min est 67 % plus mauvais en moyenne.

2. **Le placement intra-journalier échoue**, et c'est rédhibitoire pour une sortie
   15 min. Au pli 4, le modèle prédit 08:15 quand la réalité est à 08:00 :
   **19,8 %** seulement du volume prédit tombe sur un créneau réellement actif. La
   corrélation des profils s'effondre à **0,071**.

3. **Le changement de régime n'est pas anticipable.** Cinq fenêtres
   d'apprentissage différentes (jusqu'à 28 jours) apprennent toutes 06:00 et se
   trompent toutes au pli 4.

4. **Même une occurrence parfaite ne suffit pas.** L'oracle plafonne à 0,0803 de
   MAE, toujours au-dessus de zéro (0,0736). Le volume est intrinsèquement
   imprévisible — ce que l'analyse annonçait (autocorrélation −0,014).

5. **Les mailles alternatives sont pires.** L'heure dégrade le biais (−0,148) et le
   volume (0,723) ; le jour surestime d'un facteur 1,94.

Une sortie 15 min pour Extourne produirait donc soit des zéros (pas une prévision),
soit du volume placé au mauvais créneau (pire qu'aucune prévision, car un
consommateur y croirait).

---

## 15. Synthèse des résultats

| Expérience | Résultat | Conclusion |
|---|---|---|
| **1. Baselines** | zéro gagne sur 4/4 plis (MAE 0,0736) | Barre très basse mais infranchie |
| **2. Occurrence** | j−7 : bal. acc. **0,655**, positif sur 4/4 | **Seul résultat positif** — la structure ACF +0,276 se confirme |
| **3. Composante machine** | Perd contre zéro sur 4/4, même sur ses propres slots | Le batch est réel mais non exploitable |
| **4. LGBM 15 min** | MAE 0,1228 (+67 % vs zéro) ; meilleur RMSE, biais, volume | Autre compromis, pas une amélioration |
| **5. LGBM heure** | Biais −0,148, ratio 0,723 | Dégrade tout — à écarter |
| **6. LGBM jour** | Ratio 1,94, biais +3,47 | Pire méthode testée |
| **7. Hybride** | 0,0815 ; **oracle = 0,0803, toujours > zéro** | Le goulot est le volume, pas l'occurrence |
| **8. Fenêtre récente** | Meilleure au pli 4 (ratio 1,003) mais pire en moyenne | Aide au calage, pas au placement |

---

## 16. Décision finale

Parmi les six options proposées :

**6. AUCUNE PRÉVISION FIABLE POUR EXTOURNE À 15 MINUTES.**

Cette décision repose sur des résultats mesurés, pas sur l'hypothèse initiale :

- aucune des 9 méthodes testées ne bat le prédicteur zéro en MAE sur aucun pli ;
- la seule structure exploitable (occurrence, bal. acc. 0,655) ne suffit pas, même
  poussée à la perfection ;
- le placement intra-journalier — condition d'existence d'une sortie 15 min —
  échoue sur le pli le plus récent (19,8 % de volume bien placé) ;
- le changement de régime 06:00 → 08:00 n'est anticipable par aucune fenêtre.

### Ce que je recommande néanmoins de retenir

**Ne pas servir zéro en le présentant comme une prévision.** Zéro gagne le MAE
uniquement parce que 98,9 % des créneaux sont vides ; son biais de volume est de
−100 %. C'est le piège que le protocole demandait explicitement d'éviter.

**Si une valeur doit être servie**, la moins mauvaise option mesurée est le **LGBM
15 min entraîné sur fenêtre récente**, à condition d'être explicitement marquée
comme non fiable : c'est la seule méthode dont le volume est correctement calé sur
le régime récent (ratio 1,003, biais +0,0001 au pli 4). Mais son placement horaire
est faux, et cela doit être documenté auprès du consommateur.

**Cette décision est provisoire au sens du protocole du projet** : elle porte sur
les données de développement et pourra être revue si le régime post-bascule se
stabilise et fournit un historique suffisant.

---

## 17. Limites

1. **Le pli 4 ne contient que 6 semaines de régime post-bascule.** La bascule
   commence le 2026-02-28 et le développement s'arrête le 2026-05-17. Conclure que
   le nouveau régime est imprévisible est prématuré : il n'a simplement pas encore
   assez d'historique pour être appris.

2. **Le périmètre d'entraînement n'a pas été modifié.** À 15 min et à l'heure, la
   configuration impose `produits_servis` — Extourne n'y est pas servi (il est en
   maille `jour`), donc **le modèle 15 min ne l'a jamais vu à l'entraînement**. Il
   prédit Extourne par transfert depuis les 13 produits denses. Tester un modèle
   entraîné spécifiquement sur Extourne modifierait la configuration, ce que la
   consigne interdit. **C'est la limite la plus sérieuse de cette session** : le
   verdict porte sur « le modèle officiel appliqué à Extourne », pas sur « tout
   modèle possible ».

3. **Les MAE entre mailles ne sont pas comparables.** Les comparaisons 15 min /
   heure / jour reposent sur le biais et le ratio de volume, invariants d'échelle ;
   les MAE sont donnés à titre indicatif au sein de chaque maille.

4. **Deux plis n'ont aucune journée extrême** (2 et 4), la lecture B y est donc
   identique à la lecture A. La comparaison extrêmes/hors-extrêmes ne repose que
   sur les plis 1 et 3, et le pli 1 sur **une seule** journée.

5. **Aucun réglage d'hyperparamètres n'a été fait** (Optuna interdit, à raison). Les
   paramètres sont ceux de `modele_lgbm`, calibrés pour les produits denses. Un
   réglage dédié pourrait améliorer les chiffres — sans corriger le problème de
   placement horaire, qui est un problème de données et non de modèle.

---

## 18. Recommandations

**Immédiat — statuer avec l'encadrant.** Le résultat est solide et documenté :
Extourne n'est pas prévisible à 15 minutes avec le protocole actuel. La décision de
gestion (zéro marqué, aucune prévision, ou LGBM fenêtre récente marqué non fiable)
relève de l'arbitrage métier.

**Expérience complémentaire recommandée — lever la limite n° 2.** Tester un modèle
entraîné avec Extourne **dans** le périmètre 15 min. Cela suppose une modification
de `perimetre_entrainement` — donc une décision explicite de l'encadrant, hors du
cadre de cette session. C'est la seule question ouverte qui pourrait changer le
verdict, et elle mérite d'être posée avant de clore le dossier.

**À surveiller.** Le régime 08:00 : s'il se stabilise, un réexamen dans quelques
mois disposera d'un historique exploitable. Le critère de réouverture proposé :
**4 plis actifs sous un horaire dominant stable**.

**À remonter à l'équipe** (rappel de l'analyse, renforcé par ces tests) :
- la bascule d'horaire 06:00 → 08:00 est-elle définitive ? Un troisième horaire
  est-il prévu ? Une réponse changerait la stratégie ;
- les journées extrêmes (2025-11-07 : 410 tx ; les 13 journées du pli 3) portent 82
  à 85 % du volume et ne correspondent à aucun incident déclaré.

---

## Annexe — Reproductibilité

Scripts temporaires hors du dépôt, dans le répertoire de travail de session :
`ext_lib.py` (chargement et métriques), `exp123.py` (baselines, occurrence,
machine), `exp456.py` (LGBM 15 min / heure / jour + fenêtre récente), `exp79.py`
(hybride, journées extrêmes, placement, comparaison finale).

Fonctions officielles appelées **en lecture seule** : `load_config`,
`decouper_developpement`, `generer_plis`, `preparer_categorielles`, `entrainer`,
`predire`. Aucun fichier du projet n'a été écrit ou modifié.
**`charger_test()` n'a pas été appelé.**

Rappel de méthode : dans les jeux de variables comme dans le panel, `date` est une
date **sans heure** ; l'heure vit dans `slot` (1-96) à 15 min et dans `heure` (0-23)
à la maille horaire. Tout calcul temporel reconstruit l'horodatage réel.
