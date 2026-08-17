# Analyse — Retour Cash Express

Session **COMPRENDRE → ANALYSER** uniquement. Aucun modèle entraîné, aucune
décision finale, aucun fichier officiel modifié, `charger_test()` jamais appelé.

Périmètre des chiffres : **jeu de développement seul** (`date < 2026-05-18`),
soit 2025-01-01 → 2026-05-17, **502 jours × 96 créneaux = 48 192 créneaux**.
Aucun créneau de ce produit n'est marqué `donnee_suspecte` (0 NaN) : les 207 NaN
mentionnés plus loin concernent le fichier de variables, pas le panel du produit.

---

## 1. Objectif

Déterminer le type statistique de « Retour Cash Express » et répondre à trois
questions avant tout entraînement :

1. existe-t-il une structure prédictive exploitable ?
2. quelle maille est pertinente (15 min / 1 h / jour) ?
3. quelle expérience TESTER minimale lancer ensuite ?

Le but explicite est d'**éviter de lancer LightGBM sur un produit qui n'a pas
assez de structure ou qui serait mal évalué**.

---

## 2. Diagnostic général

| Indicateur | Valeur |
|---|---:|
| Volume total (dév.) | **294** |
| Première transaction | 2025-01-13 02:00 |
| Dernière transaction | 2026-05-10 11:15 |
| Jours observés | 502 |
| Jours actifs | 199 |
| Part de jours actifs | **39,6 %** |
| Créneaux 15 min actifs | **284** |
| Densité 15 min | **0,589 %** |
| % de zéros 15 min | **99,41 %** |
| Moyenne 15 min | 0,0061 |
| Médiane 15 min | 0 |
| Maximum 15 min | **4** |
| Quantiles 15 min (50/75/90/95/99/99,9 %) | 0 / 0 / 0 / 0 / 0 / **1** |
| Variance 15 min | 0,0066 |
| Variance / moyenne 15 min | **1,08** |
| Moyenne conditionnelle (y > 0) | **1,035** |
| Médiane conditionnelle (y > 0) | **1** |
| Moyenne / jour | 0,586 |
| Médiane / jour | **0** |
| Maximum / jour | **5** |
| Variance / jour | 0,762 |
| Créneaux suspects (NaN) | 0 |

**Lecture.** Le fait dominant est le volume absolu : **294 transactions en
502 jours**, soit une transaction tous les 1,7 jour. C'est, de très loin, le
produit le plus rare analysé jusqu'ici — environ **5 fois moins volumineux
qu'Annulation cash express** (1 542 transactions, densité 2,98 %).

La moyenne conditionnelle est de **1,035** : quand un créneau 15 min est actif,
il contient presque toujours exactement **1** transaction. Sur 48 192 créneaux,
le maximum absolu est **4**. La cible à 15 min est donc, à 99,4 %, un zéro, et
pour l'essentiel du reste, un **1**. Il n'y a pratiquement pas d'amplitude à
prévoir : il n'y a qu'un *timing* à prévoir.

Comparaison de cadrage :

| | Retour Cash Express | Annulation cash express | 13 produits denses |
|---|---:|---:|---|
| Volume dév. | **294** | 1 542 | > 100 000 |
| Densité 15 min | **0,59 %** | 2,98 % | > 50 % |
| Jours actifs | **39,6 %** | 81,5 % | ~100 % |
| Max 15 min | **4** | 6 | centaines |

**Comportement observé** : série **intermittente**, à **croissance progressive
persistante**, sans batch, sans campagne, sans dormance prolongée.

---

## 3. Intermittence

| Indicateur | Valeur |
|---|---:|
| ADI (jour) | **2,52** |
| ADI (15 min) | **169,7** |
| CV² conditionnel (15 min) | **0,052** |
| CV² conditionnel (jour) | **0,277** |
| Transactions par jour actif | **1,477** |
| Transactions par créneau actif | **1,035** |
| Séquences de zéros (jour) — nombre | 110 |
| Séquences de zéros (jour) — moyenne | **2,75 jours** |
| Séquences de zéros (jour) — maximum | **27 jours** |
| Séquences de zéros (jour) — 10 plus longues | 27, 13, 12, 12, 9, 8, 7, 7, 7, 7 |
| Séquences de zéros (15 min) — moyenne | 169,9 créneaux (≈ 42 h) |
| Séquences de zéros (15 min) — maximum | 2 646 créneaux (≈ 27,6 j) |

**Classification Syntetos–Boylan (au jour).** ADI = 2,52 (> 1,32) et
CV² = 0,277 (< 0,49) → quadrant **« intermittent »**, et non « lumpy ».
C'est un résultat important : l'intermittence de ce produit vient **presque
exclusivement du timing**, pas de l'amplitude. Le CV² conditionnel de 0,28 au
jour (0,05 à 15 min) signale une taille d'événement quasi constante.

**Nature des zéros.** Les zéros ne sont ni structurels ni calendaires :

- ils ne sont **pas structurels** : 85 créneaux sur 96 ont été actifs au moins
  une fois ; seuls **11 créneaux** ne l'ont jamais été, et ce sont des créneaux
  nocturnes dont l'inactivité relève du faible volume, pas d'une fermeture ;
- ils ne sont **pas calendaires** : le week-end reste actif (34,0 % de jours
  actifs contre 41,9 % en ouvré) — il y a modulation, pas fermeture ;
- ils ne relèvent **pas d'une dormance** : le plus long silence est de **27 jours**
  (un seul), la médiane des écarts entre jours actifs est de **2 jours** ;
- ils sont **compatibles avec un tirage aléatoire** : voir §11, la loi
  journalière est presque exactement un Poisson à l'intérieur de chaque régime.

Écarts entre jours actifs consécutifs (198 écarts) : moyenne 2,43 j, médiane 2 j,
p90 = 4 j, maximum 28 j. Distribution : 1 j → 90 fois, 2 j → 49, 3 j → 27,
4 j → 13, 5 j → 7, ≥ 7 j → 12. La décroissance est régulière, typiquement
géométrique — signature d'un processus **sans mémoire**.

Par régime : écart moyen **3,65 j avant septembre 2025**, **1,87 j après**
(maximum 8 j après). L'intermittence se réduit avec la croissance, ce qui est la
conséquence mécanique d'un taux qui monte, pas d'un changement de nature.

---

## 4. Évolution du niveau

### Par mois

| Mois | Volume | Moy./jour | Jours actifs | % actifs |
|---|---:|---:|---:|---:|
| 2025-01 | 5 | 0,161 | 5 | 16,1 % |
| 2025-02 | 11 | 0,393 | 9 | 32,1 % |
| 2025-03 | 12 | 0,387 | 9 | 29,0 % |
| 2025-04 | 2 | 0,067 | 2 | **6,7 %** |
| 2025-05 | 9 | 0,290 | 9 | 29,0 % |
| 2025-06 | 11 | 0,367 | 9 | 30,0 % |
| 2025-07 | 14 | 0,452 | 12 | 38,7 % |
| 2025-08 | 11 | 0,355 | 9 | 29,0 % |
| 2025-09 | 21 | 0,700 | 16 | 53,3 % |
| 2025-10 | 24 | 0,774 | 13 | 41,9 % |
| 2025-11 | 24 | 0,800 | 13 | 43,3 % |
| 2025-12 | 20 | 0,645 | 13 | 41,9 % |
| 2026-01 | **34** | **1,097** | 21 | **67,7 %** |
| 2026-02 | 25 | 0,893 | 13 | 46,4 % |
| 2026-03 | 26 | 0,839 | 20 | 64,5 % |
| 2026-04 | 31 | 1,033 | 19 | 63,3 % |
| 2026-05 (17 j) | 14 | 0,824 | 7 | 41,2 % |

### Moitiés

| | Période | Volume | Moy./jour | % jours actifs |
|---|---|---:|---:|---:|
| 1ʳᵉ moitié | 2025-01-01 → 2025-09-08 | 80 | 0,319 | 26,7 % |
| 2ᵉ moitié | 2025-09-09 → 2026-05-17 | **214** | **0,853** | **52,6 %** |

Le niveau a été **multiplié par 2,67** entre les deux moitiés, et la part de
jours actifs par **1,97**.

### Fenêtres glissantes 56 jours (= durée d'un pli)

| Fin de fenêtre | Moy./jour |
|---|---:|
| 2025-02-25 | 0,214 |
| 2025-05-20 | 0,214 |
| 2025-08-12 | 0,464 |
| 2025-10-07 | 0,554 |
| 2025-12-02 | 0,768 |
| 2026-01-27 | 0,857 |
| 2026-02-24 | **1,036** |
| 2026-04-21 | 0,893 |

La montée est **monotone jusqu'en février 2026, puis se stabilise** autour de
0,85–1,0. Elle ne redescend jamais au niveau de 2025.

### Nature du changement

Le balayage de rupture sur la moyenne journalière donne les cinq meilleurs
candidats **tous groupés entre le 2025-08-30 et le 2025-10-05**, avec des écarts
quasi identiques (Δ = 0,533 à 0,540) :

| Date candidate | Avant | Après | Δ |
|---|---:|---:|---:|
| **2025-08-31** | 0,306 | 0,846 | **+0,540** |
| 2025-09-01 | 0,309 | 0,846 | +0,537 |
| 2025-08-30 | 0,307 | 0,843 | +0,536 |
| 2025-09-09 | 0,319 | 0,853 | +0,534 |
| 2025-10-05 | 0,347 | 0,880 | +0,533 |

Le fait que cinq dates étalées sur cinq semaines donnent le même écart est
lui-même l'information : ce n'est **pas une rupture nette datable au jour près**,
comme l'était le batch de mars 2026 sur « versement propre ». C'est un
**changement progressif** étalé sur l'été-automne 2025. La régression du niveau
mensuel sur le temps confirme : pente **+0,053 transaction/jour par mois**,
**R² = 0,77**, ce qui est une tendance forte et régulière.

**Conclusion §4.** Il s'agit d'une **croissance progressive persistante** (le
niveau a environ triplé en 17 mois), et non d'une rupture ponctuelle ni d'une
dormance suivie de reprise. Le mois de **2025-04** (2 transactions, 6,7 % de
jours actifs) est un creux isolé qui ne se reproduit pas et ne constitue pas une
dormance : le produit était actif le mois précédent et le mois suivant.

---

## 5. Analyse 15 min

| Indicateur | Valeur |
|---|---:|
| Créneaux | 48 192 |
| Créneaux actifs | **284** |
| Densité | **0,589 %** |
| Créneaux (sur 96) jamais actifs | 11 |
| Part du créneau dominant (slot 1) | **3,74 %** |
| Concentration top 3 | 8,84 % |
| Concentration top 5 | 13,6 % |
| Concentration top 10 | **24,8 %** |
| Créneaux actifs par jour actif | **1,43** |
| Part des jours actifs à un seul créneau | **66,8 %** |
| Heure moyenne des transactions | 12,07 h |
| Écart-type horaire des transactions | **6,92 h** |

**Profil intra-journalier — 15 premiers créneaux :**

| Slot | Heure | Volume | Jours actifs | Part |
|---:|---|---:|---:|---:|
| 1 | 00:00 | 11 | 11 | 3,74 % |
| 61 | 15:00 | 8 | 7 | 2,72 % |
| 65 | 16:00 | 7 | 6 | 2,38 % |
| 5 | 01:00 | 7 | 4 | 2,38 % |
| 51 | 12:30 | 7 | 7 | 2,38 % |
| 49 | 12:00 | 7 | 7 | 2,38 % |
| 46 | 11:15 | 7 | 5 | 2,38 % |
| 69 | 17:00 | 7 | 7 | 2,38 % |
| 60 | 14:45 | 6 | 6 | 2,04 % |
| 52 | 12:45 | 6 | 6 | 2,04 % |

**Lecture.** Le créneau le plus chargé de tout l'historique porte **11
transactions** et **3,74 %** du volume. Il faut **10 créneaux pour atteindre
25 %** du volume. L'écart-type horaire de **6,92 h** signifie que les
transactions sont dispersées sur pratiquement toute la journée. Il n'y a **aucun
créneau privilégié** : le profil est quasi plat, ce qui est exactement ce
qu'on attend d'un processus dont l'heure est aléatoire.

**Stabilité du profil (moitié 1 vs moitié 2)** :

| Indicateur | Valeur |
|---|---:|
| Corrélation des profils 15 min | **0,193** |
| Jaccard des créneaux actifs | **0,565** |
| Créneaux actifs — moitié 1 | 53 |
| Créneaux actifs — moitié 2 | 80 |

La corrélation de **0,193** est très faible. Mais attention à l'interprétation :
avec 80 créneaux actifs portant en moyenne 1 à 2 transactions chacun, un profil
15 min est presque entièrement du **bruit d'échantillonnage**. Une corrélation
faible ici ne démontre pas une instabilité de comportement — elle démontre
qu'**il n'y a pas assez de données pour qu'un profil 15 min existe**. C'est une
distinction essentielle, et elle joue contre l'usage de cette maille.

**Réponse à la question §4.** Non. On ne peut pas prévoir les prochaines
15 minutes. Sur une fenêtre de validation de 56 jours (5 376 créneaux), on
observe environ **48 créneaux actifs**, chacun valant 1. Un modèle qui prédirait
parfaitement le taux moyen produirait 0,006 partout ; un modèle qui prédirait
« 1 » quelque part se tromperait presque toujours de créneau. **La maille 15 min
est inévaluable** pour ce produit.

---

## 6. Analyse 1 heure

| Indicateur | 15 min | **1 h** |
|---|---:|---:|
| Périodes | 48 192 | **12 048** |
| Périodes actives | 284 | **279** |
| Densité | 0,589 % | **2,32 %** |
| % de zéros | 99,41 % | **97,68 %** |
| Moyenne | 0,0061 | 0,0244 |
| Moyenne conditionnelle | 1,035 | **1,054** |
| Maximum | 4 | **4** |
| Concentration top 1 | 3,74 % | 8,50 % |
| Concentration top 3 | 8,84 % | 23,5 % |
| Corrélation profil (h1 vs h2) | 0,193 | **0,539** |

**Profil horaire (volume total) :**

| h | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| vol | **25** | 20 | 10 | 4 | 3 | 3 | 7 | 6 | 9 | 11 | 11 | 16 |

| h | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 | 20 | 21 | 22 | 23 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| vol | **22** | 13 | 14 | **22** | 17 | 17 | 9 | 13 | 13 | 14 | 6 | 9 |

**Lecture.** L'agrégation horaire fait passer le nombre de périodes actives de
284 à 279 — autrement dit, **presque chaque heure active ne contient qu'un seul
créneau 15 min actif** (284 créneaux répartis sur 279 heures). C'est la
confirmation directe que les transactions sont **isolées** : elles ne se
regroupent pas.

Le profil horaire est plus lisible qu'à 15 min (corrélation h1/h2 de 0,539
contre 0,193) et montre une forme plausible : creux nocturne 03 h–07 h (3 à 7
transactions par heure sur 17 mois), plateau diurne 09 h–21 h. Le pic à 00 h
(25 transactions) mérite d'être noté mais reste modeste en absolu.

**Réponse à la question §5.** Non, pas suffisamment. L'agrégation horaire
**améliore** la lisibilité du profil mais **ne rend pas le produit évaluable** :
la densité reste de 2,3 %, le maximum reste 4, et surtout le dénominateur MASE
horaire (0,029 à 0,044) reste **très en dessous du seuil officiel de 0,1**
(§14). L'heure est une maille de *description*, pas d'*évaluation*, pour ce
produit.

---

## 7. Analyse jour

| Indicateur | Valeur |
|---|---:|
| Jours | **502** |
| Jours actifs | **199** |
| Densité | **39,6 %** |
| Moyenne | 0,586 |
| Médiane | **0** |
| Variance | 0,762 |
| Variance / moyenne | **1,30** |
| Maximum | **5** |
| Moyenne conditionnelle | 1,477 |
| Quantiles (50/75/90/95/99 %) | 0 / 1 / 2 / 2 / 4 |

**Effet jour de semaine :**

| Jour | n | Moyenne | Volume | % actifs |
|---|---:|---:|---:|---:|
| Lundi | 71 | 0,662 | 47 | 42,3 % |
| Mardi | 71 | 0,535 | 38 | 35,2 % |
| Mercredi | 72 | 0,653 | 47 | 44,4 % |
| Jeudi | 72 | 0,514 | 37 | 38,9 % |
| **Vendredi** | 72 | **0,778** | **56** | **48,6 %** |
| Samedi | 72 | 0,556 | 40 | 37,5 % |
| **Dimanche** | 72 | **0,403** | **29** | **30,6 %** |

Test du χ² sur le volume par jour de semaine : **χ² = 10,96, p = 0,089** sur
l'ensemble du développement, et **χ² = 9,95, p = 0,127** sur le seul régime
récent (après septembre 2025). **Aucun des deux n'est significatif au seuil de
5 %.** L'écart vendredi/dimanche (56 contre 29) paraît net en relatif mais
repose sur **27 transactions de différence** cumulées sur 17 mois.

**Ouvré / week-end :** 0,628 contre 0,479 par jour (41,9 % contre 34,0 % de
jours actifs). Effet de même ordre, de même faiblesse statistique.

**Stabilité de l'effet jour de semaine (moitié 1 vs moitié 2, moyennes) :**

| Jour | L | Ma | Me | J | V | S | D |
|---|---:|---:|---:|---:|---:|---:|---:|
| moitié 1 | 0,361 | 0,314 | 0,361 | **0,417** | 0,444 | 0,194 | 0,139 |
| moitié 2 | **0,971** | 0,750 | 0,944 | 0,611 | **1,111** | 0,917 | 0,667 |

Le classement change entre les deux moitiés (jeudi était 3ᵉ en moitié 1, 6ᵉ en
moitié 2 ; samedi passe de 6ᵉ à 4ᵉ). Seuls **vendredi (le plus haut)** et
**dimanche (le plus bas)** conservent leur rang. Le reste du profil hebdomadaire
n'est **pas reproductible**.

**Jour du mois / début / fin de mois :**

| | Moyenne | % actifs | n |
|---|---:|---:|---:|
| Début de mois (j ≤ 5) | **0,753** | 41,2 % | 85 |
| Reste | 0,552 | 39,3 % | 417 |
| Fin de mois (j ≥ 25) | 0,614 | 40,6 % | 101 |
| Reste | 0,579 | 39,4 % | 401 |

L'effet début de mois (+36 % en relatif) est le plus marqué des effets
calendaires, mais il repose sur 85 jours et 64 transactions. Le profil par jour
du mois est irrégulier (j=8 → 0,235 ; j=25 → 1,000 ; j=24 → 0,250) sans forme
interprétable — ce sont des fluctuations de comptage.

**Réponse à la question §6.** La maille jour est la seule **évaluable** des
trois, mais la structure y est **faible** : un niveau qui monte, une modulation
hebdomadaire non significative, et rien d'autre. Ce qui est prédictible, c'est
le **taux**, pas le jour.

---

## 8. Autocorrélations

### À 15 min

| Lag | Corrélation | n paires | Paires (0,0) | % (0,0) | **Paires informatives** |
|---|---:|---:|---:|---:|---:|
| lag_1 | +0,0038 | 48 191 | 47 626 | 98,8 % | **565** |
| lag_2 | +0,0038 | 48 190 | 47 625 | 98,8 % | 565 |
| lag_4 | +0,0069 | 48 188 | 47 624 | 98,8 % | 564 |
| lag_96 | +0,0101 | 48 096 | 47 533 | 98,8 % | 563 |
| lag_672 | **−0,0026** | 47 520 | 46 953 | 98,8 % | 567 |

### À 1 heure

| Lag | Corrélation | n paires | % (0,0) | Paires informatives |
|---|---:|---:|---:|---:|
| lag_1 | +0,0118 | 12 047 | 95,5 % | 547 |
| lag_4 | +0,0026 | 12 044 | 95,4 % | 551 |
| lag_24 | +0,0211 | 12 024 | 95,5 % | 544 |
| lag_168 | **−0,0071** | 11 880 | 95,3 % | 553 |

### Au jour

| Lag | Corrélation | n paires | % (0,0) | Paires informatives |
|---|---:|---:|---:|---:|
| lag_1 | +0,0930 | 501 | 38,5 % | 308 |
| lag_7 | **+0,0300** | 495 | 36,2 % | 316 |
| lag_14 | +0,0833 | 488 | 38,7 % | 299 |
| lag_28 | **+0,1172** | 474 | 37,1 % | 298 |
| lag_365 | −0,0713 | 137 | 30,7 % | 95 |

### Décomposition du signal journalier

Le lag_28 (+0,117) et le lag_1 (+0,093) sont les seules valeurs non
négligeables. Il faut vérifier si elles survivent au retrait de la tendance —
car une série qui **triple de niveau** produit mécaniquement de
l'autocorrélation positive à **tous** les lags.

**Après retrait du jour de semaine seul** (résidu y − moyenne du dow) :

| Lag | 1 | 7 | 14 | 28 |
|---|---:|---:|---:|---:|
| corr | +0,1022 | **+0,0131** | +0,0669 | +0,1036 |

**Après retrait du niveau local** (résidu y − moyenne glissante 28 j passée) :

| Lag | 1 | 7 | 14 | 28 |
|---|---:|---:|---:|---:|
| corr | **+0,0148** | **−0,0767** | −0,0178 | +0,0065 |

**Après retrait du jour de semaine ET du niveau local :**

| Lag | 1 | 7 | 14 | 28 |
|---|---:|---:|---:|---:|
| corr | +0,0186 | **−0,0961** | −0,0465 | −0,0122 |

**Ce tableau est le résultat central de l'analyse.** Retirer le jour de semaine
ne change rien (le lag_28 reste à +0,104). Retirer le **niveau local** fait
tomber le lag_1 de +0,093 à **+0,015** et le lag_28 de +0,117 à **+0,007**.

Autrement dit : **toute l'autocorrélation journalière observée est un artefact
de la tendance de croissance**. Il ne reste, une fois le niveau retiré, **aucune
mémoire de la série sur elle-même**. Le lag_7 devient même légèrement négatif
(−0,077 à −0,096), ce qui est le signe attendu d'un léger sur-ajustement de la
moyenne mobile, pas d'un signal hebdomadaire inversé.

**Contrôle complémentaire** — ACF sur la seule suite des jours actifs (zéros
retirés, série compressée à 199 points) : lag_1 = +0,062, lag_7 = −0,031. Les
**tailles d'événements successifs ne sont pas corrélées** non plus.

**Conclusion §8.** Aucun lag n'est prédictif à aucune maille. Les lags 15 min et
horaires sont indiscernables de zéro et reposent sur ~560 paires informatives
noyées dans 98,8 % de paires (0,0). Les lags journaliers sont entièrement
explicables par la tendance. **Le seul signal exploitable dans l'histoire de
cette série est son niveau courant.**

---

## 9. Structure calendaire

| Structure | Amplitude | n obs. | Significativité | Stabilité | Reproductible ? |
|---|---|---:|---|---|---|
| Jour de semaine | V 0,778 / D 0,403 (×1,93) | 502 j | **χ² = 10,96, p = 0,089** — non significatif | classement instable entre moitiés | **Non** |
| Jour de semaine (régime récent) | — | 259 j | **χ² = 9,95, p = 0,127** — non significatif | — | **Non** |
| Ouvré / week-end | 0,628 / 0,479 (×1,31) | 358 / 144 | faible | cohérent en signe | **Marginal** |
| Heure | creux 03–07 h, plateau 09–21 h | 12 048 h | forme plausible | corr. h1/h2 = 0,539 | **Descriptif seulement** |
| Jour du mois | j=25 → 1,00 ; j=8 → 0,235 | 16–17 j/valeur | bruit de comptage | aucune forme | **Non** |
| Début de mois (j ≤ 5) | 0,753 / 0,552 (×1,36) | 85 / 417 | à surveiller | non testé hors éch. | **Incertain** |
| Fin de mois (j ≥ 25) | 0,614 / 0,579 (×1,06) | 101 / 401 | négligeable | — | **Non** |
| Mois | voir §4 — c'est la tendance | 17 mois | R² = 0,77 sur le temps | — | **Tendance, pas saison** |

**Distinction demandée — significativité vs capacité prédictive.** Aucun effet
calendaire n'atteint même la **significativité statistique** (le meilleur,
p = 0,089, échoue au seuil de 5 %). La question de la capacité prédictive hors
échantillon ne se pose donc même pas : on ne peut pas espérer généraliser un
effet qu'on n'arrive pas à distinguer du bruit dans l'échantillon
d'apprentissage lui-même. C'est confirmé empiriquement au §14 : la baseline
« moyenne par jour de semaine » **ne bat pas** la simple moyenne récente.

---

## 10. Batch

**Verdict : Retour Cash Express n'est PAS un batch.** La démonstration est
directe et ne repose pas sur le faible volume.

| Critère de batch | Attendu si batch | Observé | Verdict |
|---|---|---|---|
| Créneau fixe | 1 créneau porte l'essentiel | **top 1 = 3,74 %**, top 10 = 24,8 % | **Non** |
| Heure fixe | écart-type horaire faible | **σ = 6,92 h** | **Non** |
| Régularité du créneau dominant | le même slot revient | slot 1 apparaît sur **11 jours actifs / 199 (5,5 %)** | **Non** |
| Jour fixe | concentration sur un dow | 7 dow tous actifs, χ² non significatif | **Non** |
| Périodicité hebdomadaire | ACF lag_7 forte | **lag_7 = +0,030**, −0,096 après détendance | **Non** |
| Périodicité mensuelle | pic à date fixe | aucune forme par jour du mois | **Non** |
| Concentration du volume | volume groupé | **1,43 créneau actif par jour actif** | **Non** |
| Taille d'événement | lots réguliers | **1,035 transaction par créneau actif** | **Non** |

Le critère le plus parlant est le dernier : un batch produit **plusieurs
transactions simultanément**. Ici, un créneau actif contient **1,035**
transaction, et **66,8 % des jours actifs ne comportent qu'un seul créneau
actif**. Ce produit ne fait jamais de lot.

**Comparaison avec les batchs connus du projet :**

| | Retour Cash Express | Virement reçu | Extourne |
|---|---|---|---|
| Concentration créneau dominant | **3,74 %** | très élevée | élevée |
| Écart-type horaire | **6,92 h** | ~0 (heure fixe) | faible |
| Transactions par créneau actif | **1,035** | ≫ 1 (lot) | > 1 |
| Périodicité identifiable | aucune | ouvré + paie mensuelle | oui |

L'écart est qualitatif, pas graduel. **Retour Cash Express est l'opposé d'un
batch** : c'est un flux de transactions unitaires arrivant à des heures
dispersées. La mise en garde de la consigne (« un produit avec peu de
transactions n'est pas automatiquement un batch ») s'applique pleinement, et la
répétabilité du créneau exigée pour conclure au batch est **absente**.

---

## 11. Saison / campagne

**Aucune saisonnalité réelle, aucune campagne.**

- **Hebdomadaire** : lag_7 = +0,030 brut, **−0,096 après détendance** ; χ² du
  jour de semaine non significatif (p = 0,089). Absente.
- **Mensuelle** : lag_28 = +0,117 brut, **+0,007 après retrait du niveau local**.
  L'apparence de cycle mensuel est **entièrement** un effet de tendance.
- **Annuelle** : lag_365 = **−0,0713** sur **137 paires**, dont 42 sont des
  paires (0,0) → seulement **95 paires informatives**. Le signe est négatif et
  l'effectif dérisoire. Comme le demande la consigne, on a compté les paires
  réellement informatives : il n'y a **pas de matière** pour un signal annuel,
  et le développement ne couvre de toute façon que 1,4 an.
- **Campagne** : une campagne produirait une bouffée localisée suivie d'un
  retour au niveau antérieur. Ici, la montée est **monotone et persistante** :
  le niveau ne redescend jamais (fenêtres 56 j : 0,21 → 0,55 → 0,86 → 1,04 →
  0,89). C'est une **croissance de fond**, pas un événement.
- **Ramadan / Aïd** : non testé isolément — avec 294 transactions au total, un
  sous-groupe Ramadan contiendrait quelques dizaines d'événements, insuffisant
  pour conclure quoi que ce soit. Signalé comme non concluant plutôt que testé
  et sur-interprété.

---

## 12. Changements de régime

**Un seul changement, progressif.**

| | Régime 1 | Régime 2 |
|---|---|---|
| Période | 2025-01-01 → 2025-08-31 | 2025-09-01 → 2026-05-17 |
| n jours | 243 | 259 |
| Niveau moyen | **0,309 / jour** | **0,846 / jour** |
| % jours actifs | **26,3 %** | **52,1 %** |
| Variance | 0,313 | 1,046 |
| Variance / moyenne | **1,016** | **1,237** |
| Écart moyen entre jours actifs | 3,65 j | 1,87 j |
| Écart max entre jours actifs | 28 j | **8 j** |

**Ajustement à une loi de Poisson :**

*Régime 1 (λ = 0,309) :*

| y | 0 | 1 | 2 | 3 |
|---|---:|---:|---:|---:|
| observé | 179 | 54 | 9 | 1 |
| attendu Poisson | 178,5 | 55,1 | 8,5 | 0,9 |

*Régime 2 (λ = 0,846) :*

| y | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|---:|
| observé | 124 | 76 | 42 | 10 | 6 | 1 |
| attendu Poisson | 111,2 | 94,0 | 39,7 | 11,2 | 2,4 | 0,4 |

**L'ajustement du régime 1 est presque parfait** (var/moy = 1,016). Le régime 2
est légèrement surdispersé (var/moy = 1,237) avec un petit excès de zéros et de
valeurs hautes — ce qui est attendu si le taux continue de dériver *à
l'intérieur* du régime, comme le montrent les fenêtres glissantes.

**C'est le résultat le plus lourd de conséquences de cette analyse.** Une série
de comptage qui suit une loi de Poisson à taux lentement variable **n'a, par
construction, aucune structure à apprendre au-delà de son taux**. Toute la
variabilité résiduelle est du bruit de tirage irréductible. Aucun modèle, si
sophistiqué soit-il, ne peut prévoir quel jour précis la prochaine transaction
tombera.

**Persistance.** Le changement est persistant : le niveau ne revient jamais au
régime 1 sur les 8,5 mois qui suivent. **Il n'y a pas de dormance suivie de
reprise** — le plus long silence (27 jours, en avril 2025) est isolé, et le
produit était actif avant et après. Le contraste avec « Confrère émission »
(293 jours de dormance puis relance) est net : ici, il n'y a jamais eu d'arrêt.

---

## 13. Analyse des folds

Plis officiels issus de `generer_plis()` (4 plis, 56 jours, fenêtre extensible).
**Aucun pli modifié.**

| Pli | Train | Validation | Vol. train | Vol. val | J. actifs train | J. actifs val | Dens. 15 min train | Dens. 15 min val | Moy./j train | Moy./j val | Événements 15 min val | Max val |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2025-01-01 → 2025-10-05 | 2025-10-06 → 2025-11-30 | 97 | 47 | 81 / 278 | **25 / 56** | 0,360 % | 0,800 % | 0,349 | 0,839 | **43** | 5 |
| 2 | 2025-01-01 → 2025-11-30 | 2025-12-01 → 2026-01-25 | 144 | 49 | 106 / 334 | **30 / 56** | 0,434 % | 0,893 % | 0,431 | 0,875 | **48** | 4 |
| 3 | 2025-01-01 → 2026-01-25 | 2026-01-26 → 2026-03-22 | 193 | 47 | 136 / 390 | **31 / 56** | 0,499 % | 0,856 % | 0,495 | 0,839 | **46** | 4 |
| 4 | 2025-01-01 → 2026-03-22 | 2026-03-23 → 2026-05-17 | 240 | 54 | 167 / 446 | **32 / 56** | 0,544 % | 0,949 % | 0,538 | 0,964 | **51** | 4 |

**Constat majeur : les quatre plis souffrent du même biais systématique.**

Dans **chacun** des quatre plis, le niveau moyen de la validation est
**supérieur** à celui du train :

| Pli | Moy./j train | Moy./j val | Rapport val/train |
|---|---:|---:|---:|
| 1 | 0,349 | 0,839 | **×2,41** |
| 2 | 0,431 | 0,875 | **×2,03** |
| 3 | 0,495 | 0,839 | **×1,70** |
| 4 | 0,538 | 0,964 | **×1,79** |

C'est la conséquence directe de la combinaison **croissance monotone** +
**fenêtre extensible** : le train, qui remonte toujours au 2025-01-01, est
définitivement lesté par les niveaux bas du début de 2025, tandis que la
validation porte toujours sur la période la plus récente, donc la plus haute.

**Conséquences opérationnelles :**

1. **Tout modèle calibré sur la moyenne du train sous-estimera structurellement
   la validation**, dans les quatre plis. Le biais est visible au §14 : la
   baseline « moyenne globale du train » a un ratio de volume de 0,42 à 0,59.
2. **Les plis ne représentent pas le même problème.** Le pli 1 valide un régime
   (0,84/j) que son train ne contient presque pas (0,35/j) : il **exige une
   extrapolation**. Les plis 3 et 4 sont mieux lotis (rapport 1,70–1,79) parce
   que leur train inclut déjà une partie du régime 2.
3. **Aucun pli n'est vide** : 25 à 32 jours actifs, 43 à 51 événements 15 min en
   validation. À la maille jour, les quatre plis sont donc **techniquement
   évaluables**, mais sur un très petit nombre d'événements.
4. **Aucun pli ne traverse une rupture nette** — puisqu'il n'y a pas de rupture
   nette mais une pente continue. En revanche, **les quatre traversent la
   tendance**, ce qui est plus insidieux : le problème n'est pas localisé sur un
   pli qu'on pourrait écarter, il est réparti sur tous.

**Réponse à la question §12.** **Non, les quatre plis ne représentent pas le
même problème de prévision.** Ils partagent la même pathologie (train plus bas
que validation) mais à des degrés différents (×2,41 à ×1,70). Moyenner
aveuglément leurs métriques mélangerait quatre exercices d'extrapolation
d'ampleur inégale. Les plis **3 et 4** sont les plus représentatifs de ce que
sera le test, et devront servir de juges principaux.

---

## 14. Évaluabilité

### Dénominateurs MASE officiels (naïf saisonnier sur le train)

Périodes saisonnières officielles : 672 (15 min), 168 (heure), 7 (jour).
Seuil officiel d'instabilité : **0,1**.

| Pli | 15 min | 1 h | Jour |
|---|---:|---:|---:|
| 1 | **0,00742** | **0,02906** | 0,57196 |
| 2 | **0,00902** | **0,03555** | 0,68807 |
| 3 | **0,01039** | **0,04112** | 0,75196 |
| 4 | **0,01120** | **0,04404** | 0,77904 |

| Maille | Statut |
|---|---|
| 15 min | **INSTABLE** — dénominateur 9 à 13 fois sous le seuil |
| 1 h | **INSTABLE** — dénominateur 2,3 à 3,4 fois sous le seuil |
| **Jour** | **STABLE** — 0,57 à 0,78, largement au-dessus de 0,1 |

**La maille jour est la seule où le MASE est utilisable.** Aux deux autres, le
dénominateur est si petit que le MASE amplifie le moindre écart : la métrique
officielle bascule alors sur la **déviance de Poisson** (`condition_fallback`).

### Baselines indicatives à la maille jour

*(Constantes arithmétiques calculées sur le train de chaque pli. Aucun modèle
d'apprentissage entraîné.)*

| Pli | Baseline | MAE | MASE | Déviance Poisson | Biais | Ratio volume |
|---|---|---:|---:|---:|---:|---:|
| **1** | zéro | **0,8393** | **1,467** | 34,42 | −0,839 | 0,000 |
| | moyenne globale train | 0,8767 | 1,533 | 2,102 | −0,490 | 0,416 |
| | moyenne 56 j récents | 0,8890 | 1,554 | 1,853 | −0,375 | 0,553 |
| | moyenne 28 j récents | 0,9043 | 1,581 | **1,688** | −0,232 | 0,723 |
| | naïf saisonnier 7 j | 0,8750 | 1,530 | 30,27 | −0,696 | 0,170 |
| | moyenne par dow | 0,8634 | 1,510 | 2,147 | −0,490 | 0,416 |
| **2** | zéro | 0,8750 | 1,272 | 35,59 | −0,875 | 0,000 |
| | moyenne globale train | 0,8442 | 1,227 | 1,662 | −0,444 | 0,493 |
| | moyenne 56 j récents | 0,8151 | 1,185 | 1,312 | −0,036 | 0,959 |
| | moyenne 28 j récents | **0,8138** | **1,183** | **1,311** | −0,018 | 0,980 |
| | naïf saisonnier 7 j | 1,1250 | 1,635 | 25,49 | −0,161 | 0,816 |
| | moyenne par dow | 0,8646 | 1,256 | 1,778 | −0,444 | 0,493 |
| **3** | zéro | 0,8393 | 1,116 | 33,99 | −0,839 | 0,000 |
| | moyenne globale train | 0,7863 | 1,046 | 1,371 | −0,344 | 0,590 |
| | moyenne 56 j récents | **0,7455** | **0,992** | **1,175** | +0,036 | 1,043 |
| | moyenne 28 j récents | 0,8138 | 1,082 | 1,262 | +0,304 | 1,362 |
| | naïf saisonnier 7 j | 0,9464 | 1,259 | 20,97 | −0,268 | 0,681 |
| | moyenne par dow | 0,7771 | 1,034 | 1,330 | −0,344 | 0,590 |
| **4** | zéro | 0,9643 | 1,238 | 39,25 | −0,964 | 0,000 |
| | moyenne globale train | 0,8874 | 1,139 | 1,556 | −0,426 | 0,558 |
| | moyenne 56 j récents | **0,8444** | **1,084** | **1,301** | −0,125 | 0,870 |
| | moyenne 28 j récents | 0,8571 | 1,100 | 1,340 | −0,214 | 0,778 |
| | naïf saisonnier 7 j | 1,1071 | 1,421 | 8,075 | +0,179 | 1,185 |
| | moyenne par dow | 0,8786 | 1,128 | 1,525 | −0,426 | 0,558 |

**Enseignements décisifs :**

1. **Le MASE est trompeur ici, comme la consigne le redoutait — mais dans les
   deux sens.** Le prédicteur **zéro** obtient un MAE de 0,84 au pli 1, meilleur
   que toutes les autres baselines de ce pli. Il « gagne » en MAE simplement
   parce que 60 % des jours valent 0. Or sa **déviance de Poisson est de 34,4**
   (contre 1,7 à 2,1 pour les estimateurs de taux) et son **ratio de volume est
   0,000** : il ne prévoit **aucune** des 47 à 54 transactions de la fenêtre.
   **Une baseline qui rate 100 % du volume ne doit jamais être déclarée
   gagnante.** Le MAE seul le ferait ; la déviance de Poisson et le ratio de
   volume le démasquent immédiatement.

2. **La déviance de Poisson est la métrique appropriée** pour ce produit. Elle
   sépare proprement les prédicteurs de taux (1,2–2,1) des prédicteurs
   dégénérés (zéro : 34–39 ; naïf saisonnier : 8–30). Le naïf saisonnier 7 j est
   mauvais pour la même raison que le zéro : il propage des zéros individuels.

3. **La meilleure baseline est une moyenne récente** (28 ou 56 jours), sur les
   quatre plis, en déviance comme en ratio de volume. Elle bat la moyenne
   globale du train précisément parce qu'elle suit la tendance.

4. **Le jour de semaine n'apporte rien.** « Moyenne par dow » ≈ « moyenne
   globale » partout (MASE 1,510 vs 1,533 ; 1,256 vs 1,227 ; 1,034 vs 1,046 ;
   1,128 vs 1,139). L'écart est dans le bruit et change de signe selon le pli.
   C'est la confirmation hors échantillon de l'analyse du §9.

5. **Aucune baseline n'atteint MASE < 1**, sauf la moyenne 56 j au pli 3
   (0,992). Le plancher de prévisibilité est atteint aux alentours de MASE ≈ 1,
   ce qui signifie qu'**on ne fait pas mieux que le naïf saisonnier** — le bruit
   de Poisson domine.

### À 15 min

| Pli | Dén. MASE | zéro — MAE | zéro — MASE | taux constant — MAE | taux constant — MASE | taux — dév. Poisson |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 0,00742 | 0,00874 | 1,179 | 0,01232 | 1,661 | 0,0906 |
| 2 | 0,00902 | 0,00911 | 1,011 | 0,01353 | 1,500 | 0,0898 |
| 3 | 0,01039 | 0,00874 | **0,842** | 0,01381 | 1,329 | 0,0855 |
| 4 | 0,01120 | 0,01004 | **0,897** | 0,01554 | 1,388 | 0,0968 |

**Illustration parfaite du piège annoncé.** Aux plis 3 et 4, le prédicteur
**zéro obtient un MASE inférieur à 1** (0,842 et 0,897) — il « bat le naïf
saisonnier » selon la métrique principale du projet, tout en ne prévoyant
strictement rien. Sa déviance de Poisson est même **indéfinie** (μ = 0 avec
y > 0 observé). Toute évaluation à 15 min sur ce produit produirait des chiffres
flatteurs et vides de sens. **Signalé explicitement, comme demandé.**

### Synthèse d'évaluabilité

| Maille | Observations | Événements (val., par pli) | Densité | Plis actifs | Dénominateur MASE | Statut |
|---|---:|---:|---:|---:|---:|---|
| 15 min | 48 192 | 43–51 | 0,589 % | 4/4 | 0,007–0,011 | **Inévaluable** (MASE instable et trompeur) |
| 1 h | 12 048 | ~43–51 | 2,32 % | 4/4 | 0,029–0,044 | **Inévaluable** (MASE instable) |
| **Jour** | **502** | **25–32 jours actifs** | **39,6 %** | **4/4** | **0,57–0,78** | **Évaluable**, mais faible effectif |

---

## 15. Leakage

Audit des variables temporelles officielles (`features_15min.parquet` et
`features_jour.parquet`), restreint au produit et au développement.

### Lags — reconstruction exacte

Vérification faite sur l'**axe temporel complet du panel** (et non sur l'axe
tronqué du fichier de variables, qui démarre au 2025-01-27 après amorçage : une
comparaison par `shift` sur l'axe tronqué produit de faux écarts).

| Variable | Vérifications | Écarts |
|---|---:|---:|
| lag_1 | 45 282 | **0** |
| lag_2 | 45 282 | **0** |
| lag_3 | 45 282 | **0** |
| lag_4 | 45 282 | **0** |
| lag_96 | 45 283 | **0** |
| lag_672 | 45 282 | **0** |
| lag_1344 | 45 489 | **0** |
| lag_1 (jour) | 475 | **0** |
| lag_7 (jour) | 469 | **0** |
| lag_14 (jour) | 462 | **0** |

**Reconstruction exacte à 100 %.** Aucun lag ne contient d'information future.

### Fenêtres glissantes — test directionnel

Le code officiel (`src/features/lag_rolling_features.py`) applique `shift(1)`
**avant** `rolling`, avec `min_periods = max(2, fenêtre // 4)`. Une
reconstruction à l'identique se heurte aux effets de bord (fenêtres calculées
sur le panel entier, amorçage, `Float32`), qui laissent un résidu d'écarts
numériques sans portée. Le test décisif est donc **directionnel** : une variable
qui contiendrait `y(t)` serait corrélée à `y(t)`.

| Variable | corr(feature, **y(t)**) | corr(feature, y(t−1)) |
|---|---:|---:|
| moy_4 | **+0,0059** | **+0,5016** |
| moy_24 | +0,0087 | +0,2075 |
| moy_96 | +0,0137 | +0,1095 |
| moy_672 | +0,0209 | +0,0492 |
| moy_meme_creneau_7j | +0,0084 | +0,0025 |
| moy_meme_creneau_28j | +0,0156 | +0,0104 |
| ect_4 | +0,0062 | +0,5003 |
| ect_672 | +0,0213 | +0,0471 |

**Verdict : aucune fuite.** Toutes les fenêtres sont quasi orthogonales à
`y(t)` (0,006 à 0,021) alors qu'elles sont fortement corrélées à `y(t−1)`
(jusqu'à **0,50** pour `moy_4`). C'est exactement la signature attendue d'une
fenêtre strictement passée. Si `moy_4` incluait `y(t)`, sa corrélation avec
`y(t)` serait de l'ordre de 0,5, pas de 0,006.

### Fenêtres glissantes — contrôle indépendant par reconstruction

Second test, mené séparément : chaque variable officielle est comparée à **deux**
reconstructions explicites — l'une **incluant** l'instant `t`, l'autre
l'**excluant**.

| Variable | corr. avec variante **incluant t** | corr. avec variante **excluant t** |
|---|---:|---:|
| moy_4 | 0,7538 | **0,9996** |
| moy_24 | 0,9598 | **0,9994** |
| moy_96 | 0,9907 | **0,9999** |
| moy_672 | 0,9989 | **0,9997** |
| moy_meme_creneau_7j | 0,8616 | **0,9996** |
| moy_meme_creneau_28j | 0,9670 | **0,9991** |

La variante **excluant `t` l'emporte sur les six variables**, à 0,9991–0,9999.
L'écart est d'autant plus net que la fenêtre est **courte** (`moy_4` : 0,754
contre 0,9996 ; `moy_meme_creneau_7j` : 0,862 contre 0,9996) — ce qui est
précisément le régime où l'inclusion de `y(t)` serait visible, puisqu'elle y
pèserait 1/4 de la fenêtre au lieu de 1/672. Sur les fenêtres longues les deux
variantes convergent mécaniquement, et le test y perd son pouvoir discriminant :
c'est donc `moy_4` qui porte la preuve, et elle est sans appel.

Les deux méthodes — test directionnel et reconstruction — **concordent** :
les fenêtres glissantes officielles sont strictement passées.

Ce résultat est cohérent avec l'audit global du projet (aucune fuite, lags et
rolling exacts sur 2,56 M lignes).

**Réserve signalée** : le défaut latent connu de l'encodage cyclique (origine
mobile) n'est pas actif en développement ; il ne concerne que la production.
Sans objet ici.

---

## 16. Comparaison des mailles

| Critère | 15 min | 1 h | Jour |
|---|---:|---:|---:|
| **Densité** | 0,589 % | 2,32 % | **39,6 %** |
| **% zéros** | 99,41 % | 97,68 % | **60,4 %** |
| **Événements** | 284 créneaux actifs | 279 heures actives | **199 jours actifs** |
| **Structure temporelle** | aucune (ACF ≈ 0) | aucune (ACF ≈ 0) | aucune après détendance |
| **Profil intra-période** | plat (top 1 = 3,7 %) | forme plausible (creux 03–07 h) | — |
| **Autocorrélation** | +0,004 à +0,010 | +0,003 à +0,021 | +0,007 (lag_28 détendu) |
| **Structure calendaire** | — | heure : descriptif | dow non significatif (p = 0,089) |
| **Stabilité** | corr. profil 0,193 | corr. profil 0,539 | tendance monotone, R² = 0,77 |
| **Folds évaluables** | 0/4 utiles | 0/4 utiles | **4/4 techniquement, 2/4 représentatifs** |
| **MASE** | 0,007–0,011 → **instable, trompeur** | 0,029–0,044 → **instable** | **0,57–0,78 → stable** |
| **Potentiel prédictif** | **nul** | **nul** | **faible mais réel (niveau seul)** |

**Classement :**

| Maille | Classe |
|---|---|
| 15 min | **Inévaluable** |
| 1 h | **Faible** (descriptif seulement, non évaluable) |
| **Jour** | **Possible** |

Aucune maille n'est **prometteuse**. La maille jour est **possible**, et
uniquement pour prévoir un **taux**.

---

## 17. Classification

**Catégorie principale : C — Intermittent.**

Preuves : ADI = 2,52 et CV² = 0,277 au jour (quadrant intermittent de
Syntetos–Boylan) ; 60,4 % de jours à zéro ; 99,41 % de créneaux 15 min à zéro ;
1,477 transaction par jour actif ; écart médian de 2 jours entre jours actifs.

**Catégorie secondaire 1 : B — Dense mais en évolution**, au sens de
*« en évolution »* uniquement (le produit n'est évidemment pas dense).

Preuves : niveau ×2,67 entre les deux moitiés ; pente mensuelle +0,053/mois avec
R² = 0,77 ; fenêtres 56 j de 0,21 à 1,04 ; part de jours actifs de 26,3 % à
52,1 %. La croissance est le fait le plus saillant après l'intermittence.

**Catégorie secondaire 2 : E — Changement de régime**, sous réserve importante.

Preuves : régime 1 (λ = 0,309, 26,3 % actifs) vs régime 2 (λ = 0,846, 52,1 %
actifs), transition située entre fin août et début octobre 2025. **Réserve** :
la transition est **progressive et non datable au jour près** (cinq dates
candidates sur cinq semaines donnent le même écart), ce qui la distingue des
vraies ruptures rencontrées ailleurs dans le projet. C'est un régime qui dérive,
pas un régime qui bascule.

**Catégories écartées, avec preuve :**

| Catégorie | Écartée parce que |
|---|---|
| A — Dense et stable | densité 0,589 % à 15 min, 39,6 % au jour ; ni dense ni stable |
| D — Naissant | actif dès le **2025-01-13**, soit le 13ᵉ jour de l'historique ; aucune phase d'amorçage |
| **F — Batch** | top 1 = 3,74 %, σ horaire = 6,92 h, **1,035 transaction par créneau actif** (§10) |
| G — Saisonnier / campagne | lag_7 = −0,096 après détendance ; lag_365 sur 95 paires informatives ; montée monotone sans retour |
| **H — Trop rare / inévaluable** | **écartée à la maille jour seulement** — 199 jours actifs et un dénominateur MASE de 0,57–0,78 rendent le jour évaluable. **Retenue en revanche à 15 min et à 1 h** |
| I — Autre | sans objet |

**Formulation synthétique.** Retour Cash Express est un **processus de Poisson à
taux lentement croissant** : intermittent par nature, sans mémoire, sans
saisonnalité, sans batch, dont la seule quantité prédictible est le **taux
courant**.

---

## 18. Plan TESTER

*(Proposition. Aucun test lancé dans cette session.)*

### 1. Maille prioritaire

**Jour, exclusivement.** C'est la seule maille dont le dénominateur MASE est
stable (0,57–0,78 contre un seuil de 0,1). Les mailles 15 min et 1 h sont
écartées d'emblée : à 15 min, le prédicteur zéro obtient MASE < 1 sur deux plis
tout en ratant 100 % du volume — toute conclusion y serait un artefact.

### 2. Baselines (obligatoires, et suffisantes pour trancher)

| Baseline | Rôle |
|---|---|
| **zéro** | témoin de dégénérescence — **à conserver explicitement** pour montrer qu'il gagne en MAE et perd en déviance |
| **moyenne 28 j récents** | candidat principal (meilleure déviance aux plis 1 et 2) |
| **moyenne 56 j récents** | candidat principal (meilleure déviance aux plis 3 et 4) |
| moyenne globale du train | témoin de l'effet « fenêtre extensible » |
| moyenne par jour de semaine | **test de l'hypothèse dow** — attendu : aucun gain |
| naïf saisonnier 7 j | baseline de référence du MASE ; attendu : mauvais |

### 3. Méthode statistique

**Un lisseur de taux, et rien de plus.** Concrètement : **lissage exponentiel
simple (SES) sur la série journalière**, ou de façon équivalente une **régression
de Poisson à intercept + tendance**. L'objectif est d'estimer λ(t), pas de
modéliser une forme.

Justification : la loi est Poisson à l'intérieur de chaque régime (var/moy =
1,016 et 1,237) et l'ACF détendue est nulle. Il n'y a mathématiquement rien
d'autre à estimer que le niveau.

### 4. Croston / SBA

**Non justifié — à ne pas lancer.** Croston et SBA sont conçus pour les séries
où l'**intervalle** et la **taille** varient tous deux et méritent d'être
modélisés séparément. Ici, la taille est quasi constante (CV² conditionnel de
**0,277** au jour, **0,052** à 15 min ; 1,477 transaction par jour actif). Le
composant « taille » de Croston n'aurait rien à estimer, et la méthode se
réduirait à un lissage exponentiel du taux — c'est-à-dire exactement la
méthode du §3, en plus compliqué et avec le biais connu de Croston en prime.

Le lancer serait justifiable **uniquement** si l'on constatait une amplitude
variable, ce qui n'est pas le cas. Conformément à la consigne, on ne le propose
donc pas.

### 5. LightGBM

**Non justifié — à ne pas lancer.** C'est la conclusion opérationnelle centrale
de cette analyse, et elle répond directement à l'objectif énoncé (« éviter de
lancer LightGBM sur un produit qui n'a pas suffisamment de structure »).

Motifs cumulés :

1. **Aucun signal à apprendre.** Après retrait du niveau local, toutes les ACF
   tombent à zéro (lag_1 : +0,015 ; lag_7 : −0,077 ; lag_28 : +0,007). Un modèle
   à base d'arbres apprend des interactions entre variables ; il n'y a ici
   aucune variable informative en dehors du niveau.
2. **Aucune structure calendaire significative.** Le meilleur effet (dow)
   échoue au seuil de 5 % (p = 0,089), et sa baseline dédiée n'apporte aucun
   gain hors échantillon.
3. **Effectif dérisoire.** 294 événements au total, 25 à 32 jours actifs par
   fenêtre de validation. Avec ~50 variables officielles disponibles pour ~200
   jours actifs, le sur-ajustement est quasi certain.
4. **Le bruit de Poisson domine.** Aucune baseline n'atteint MASE < 1 de façon
   robuste. Le plancher de prévisibilité est déjà atteint par une moyenne
   mobile ; l'écart restant est du bruit de tirage irréductible.
5. **Les plis pénalisent l'apprentissage.** Le train est systématiquement 1,7 à
   2,4 fois plus bas que la validation ; un modèle appris sur le train
   sous-estimera par construction.

**Condition de réouverture.** LightGBM ne devrait être reconsidéré que si le
test des baselines révélait qu'un estimateur de taux ne suffit pas, c'est-à-dire
si un résidu structuré apparaissait — ce que rien dans l'analyse ne laisse
présager.

### 6. Features pertinentes

Pour la méthode statistique retenue, **aucune feature du jeu officiel n'est
requise**. Si l'on souhaite néanmoins un modèle paramétrique minimal, se limiter
strictement à :

- un **intercept** ;
- une **tendance temporelle** (ou, mieux, un lissage exponentiel qui l'absorbe).

À exclure explicitement : `lag_*` (ACF détendue nulle), `moy_meme_creneau_*`
(corr. 0,002–0,010 avec y(t−1)), variables de Ramadan/Aïd (effectif
insuffisant), variables de créneau (maille écartée).

### 7. Folds juges

**Plis 3 et 4 comme juges principaux**, plis 1 et 2 en information.

Motif : les plis 1 et 2 valident un régime que leur train ne contient
quasiment pas (rapport val/train de ×2,41 et ×2,03) — ils mesurent surtout une
capacité d'extrapolation du niveau, pas une qualité de prévision. Les plis 3 et
4 (×1,70 et ×1,79) sont les plus proches des conditions du test.

**Ne pas moyenner les quatre plis sans afficher le détail par pli**, conformément
à la mise en garde de la consigne.

### 8. Métriques

| Rang | Métrique | Rôle |
|---|---|---|
| **1** | **Déviance de Poisson** | **métrique de décision** — la seule qui démasque le prédicteur zéro (34–39 contre 1,2–2,1) |
| 2 | **Ratio de volume** | garde-fou de couverture — doit rester dans [0,8 ; 1,2] |
| 3 | **Biais** | contrôle du biais systématique induit par les plis |
| 4 | MAE / MASE | **rapportés mais non décisionnels**, avec avertissement explicite |
| 5 | Couverture des événements | nombre de jours actifs dont le volume est capté |

**Point de méthode à acter** : sur ce produit, la métrique principale du projet
(MASE) doit céder la place à la **déviance de Poisson**, ce que la configuration
prévoit déjà (`condition_fallback: denominateur_mase nul ou instable`). À 15 min
et 1 h la condition est objectivement remplie ; au jour, le MASE est stable mais
reste trompeur en présence de 60 % de zéros.

### 9. Seuil de réussite

Le protocole est déclaré **concluant** si :

- la meilleure baseline de taux obtient une **déviance de Poisson < 1,4** sur les
  plis 3 et 4 (référence actuelle : 1,175 et 1,301) ;
- et son **ratio de volume ∈ [0,8 ; 1,2]** sur ces mêmes plis ;
- et l'écart de déviance entre « moyenne 28 j » et « moyenne 56 j » est
  inférieur à 10 % — auquel cas le choix entre les deux est indifférent et
  l'on retient la plus simple.

Il est déclaré **non concluant** — et le produit basculé en catégorie H
(inévaluable) même au jour — si aucune baseline n'obtient un ratio de volume
acceptable sur les plis 3 et 4.

### 10. Critères d'arrêt

**Arrêter immédiatement, sans passer à l'étape suivante, si :**

1. la baseline « moyenne par jour de semaine » n'améliore pas la déviance de
   plus de 5 % face à la moyenne récente **→ l'hypothèse calendaire est close**
   (résultat attendu au vu du §14) ;
2. l'écart de déviance entre la meilleure et la deuxième meilleure baseline de
   taux est inférieur à 5 % **→ le plancher de bruit est atteint, tout modèle
   supplémentaire est du sur-ajustement** ;
3. un modèle quelconque produit un ratio de volume hors de [0,5 ; 1,5]
   **→ défaut de calibration, à corriger avant toute comparaison** ;
4. la déviance varie de plus d'un facteur 2 entre les plis 3 et 4
   **→ instabilité, l'évaluation elle-même n'est pas fiable**.

**Ne jamais** conclure sur la seule base d'un MAE ou d'un MASE sur ce produit.

---

## 19. Conclusion

### Tableau final

| Critère | Résultat | Interprétation |
|---|---|---|
| **Volume total** | **294** en 502 jours | Produit le plus rare analysé — 5× moins qu'Annulation cash express |
| **Jours actifs** | 199 / 502 (**39,6 %**) | Majorité de jours à zéro, mais loin d'un produit éteint |
| **Densité 15 min** | **0,589 %** | 284 créneaux actifs sur 48 192 — maille vide |
| **Intermittence** | ADI 2,52 / CV² 0,277 | **Intermittent** (Syntetos–Boylan), pas lumpy : le timing varie, pas l'amplitude |
| **Croissance/décroissance** | **Croissance ×2,67**, pente +0,053/mois, R² = 0,77 | Tendance monotone persistante — le fait dominant après l'intermittence |
| **Rupture** | Aucune rupture nette | Transition **progressive** entre fin août et début octobre 2025 ; 5 dates candidates équivalentes |
| **Dormance/reprise** | **Aucune** | Plus long silence = 27 j (isolé, avril 2025) ; actif avant et après |
| **Profil 15 min** | Plat — top 1 = **3,74 %**, top 10 = 24,8 % | Aucun créneau privilégié ; corr. h1/h2 = 0,193 (bruit) |
| **Profil 1 h** | Creux 03–07 h, plateau 09–21 h ; corr. h1/h2 = 0,539 | Forme plausible mais **descriptive**, non exploitable |
| **Profil jour** | V 0,778 / D 0,403 ; **χ² p = 0,089** | Non significatif ; classement instable entre moitiés |
| **Lag_1** | +0,0038 (15 min) / **+0,093 → +0,015** (jour, détendu) | **Non informatif** — l'apparence vient de la tendance |
| **Lag_7** | +0,030 brut → **−0,096** détendu | **Non informatif** ; aucune saisonnalité hebdomadaire |
| **Lag_96** | +0,0101, sur 563 paires informatives / 48 096 | **Non informatif** — noyé dans 98,8 % de paires (0,0) |
| **Lag_672** | **−0,0026** | **Non informatif** — signe négatif, indiscernable de zéro |
| **Structure calendaire** | Aucun effet significatif (meilleur p = 0,089) | Confirmé hors échantillon : la baseline dow n'apporte aucun gain |
| **Batch** | **NON** — 1,035 transaction/créneau actif, σ horaire 6,92 h | Opposé d'un batch : transactions **unitaires** et **dispersées** |
| **Saison/campagne** | **Aucune** | lag_365 sur 95 paires informatives ; montée monotone sans retour |
| **Stabilité** | Loi **Poisson** : var/moy = 1,016 (rég. 1), 1,237 (rég. 2) | Processus **sans mémoire** — variabilité résiduelle irréductible |
| **Folds évaluables** | 4/4 techniquement, **2/4 représentatifs** | Les 4 plis ont val > train (×1,70 à ×2,41) — extrapolation imposée |
| **Maille 15 min** | **Inévaluable** | Dén. MASE 0,007–0,011 ≪ 0,1 ; le prédicteur zéro obtient MASE < 1 |
| **Maille 1 h** | **Faible** | Dén. MASE 0,029–0,044 < 0,1 ; descriptive seulement |
| **Maille jour** | **Possible** | Dén. MASE 0,57–0,78 ; seule maille évaluable |
| **Classification** | **C (intermittent)** + B (en évolution) + E (changement de régime, progressif) | Processus de Poisson à taux lentement croissant |

### Réponses explicites

**1. Quel est le comportement statistique de Retour Cash Express ?**
Un **processus de Poisson à taux lentement croissant**. L'ajustement à la loi de
Poisson est presque parfait sur le premier régime (var/moy = 1,016) et bon sur
le second (1,237). La série est intermittente par le timing, pas par
l'amplitude : un créneau actif contient 1,035 transaction.

**2. Est-il suffisamment dense à 15 min ?**
**Non, catégoriquement.** 0,589 % de densité, 284 créneaux actifs sur 48 192,
maximum absolu de 4. Une fenêtre de validation de 5 376 créneaux ne contient
que ~48 événements valant 1.

**3. Existe-t-il une structure exploitable à 15 min ?**
**Non.** Toutes les ACF sont entre −0,003 et +0,010, sur ~565 paires
informatives noyées dans 98,8 % de paires (0,0). Le profil intra-journalier est
plat (top 1 = 3,74 %) et instable (corr. h1/h2 = 0,193).

**4. L'agrégation à 1 h apporte-t-elle quelque chose ?**
**Marginalement, et seulement en description.** Le profil horaire devient
lisible (corr. h1/h2 passe de 0,193 à 0,539) et révèle un creux nocturne
crédible. Mais le nombre de périodes actives ne passe que de 284 à 279 — les
transactions ne se regroupent pas — et le dénominateur MASE reste 2 à 3 fois
sous le seuil. **Aucun gain d'évaluabilité.**

**5. Le jour est-il plus pertinent ?**
**Oui, et c'est la seule maille défendable.** Densité 39,6 %, dénominateur MASE
0,57–0,78 (seul au-dessus du seuil de 0,1), 199 jours actifs. C'est la seule
maille où une métrique a du sens.

**6. Quels lags sont réellement informatifs ?**
**Aucun.** C'est la conclusion la mieux étayée du rapport. Les seuls lags
d'apparence non nulle (lag_1 = +0,093 ; lag_28 = +0,117 au jour) **s'effondrent
à +0,015 et +0,007** après retrait du niveau local. Ils ne mesuraient que la
tendance de croissance. Le lag_7 devient négatif (−0,096).

**7. Les lags sont-ils stables ?**
La question est sans objet puisqu'aucun lag n'est informatif. Le seul élément
stable de la série est sa **tendance** (R² = 0,77 du niveau mensuel sur le
temps), et elle se capte par une moyenne récente, pas par un lag.

**8. Existe-t-il une saisonnalité réelle ?**
**Non**, à aucune échelle. Hebdomadaire : lag_7 = −0,096 détendu, χ² non
significatif. Mensuelle : lag_28 = +0,007 détendu. Annuelle : lag_365 = −0,071
sur **95 paires informatives** seulement, sur un historique de 1,4 an.

**9. Existe-t-il une rupture, croissance, dormance ou reprise ?**
**Croissance : oui, nettement** (×2,67, pente +0,053/mois, persistante).
**Rupture nette : non** — la transition est progressive, cinq dates candidates
sur cinq semaines donnant le même écart. **Dormance et reprise : non** — le plus
long silence est de 27 jours, isolé, encadré par des périodes actives. Le
produit n'a **jamais** cessé d'émettre.

**10. Est-ce un vrai batch ?**
**Non, sans ambiguïté.** Huit critères de batch sont testés et **tous** échouent
(§10). Le plus décisif : **1,035 transaction par créneau actif** et **66,8 % des
jours actifs à un seul créneau**. Un batch groupe ; ce produit n'a jamais groupé.
L'écart-type horaire de 6,92 h achève la démonstration. Le faible volume n'a pas
été confondu avec un comportement de batch.

**11. Les quatre folds sont-ils comparables ?**
**Non.** Les quatre partagent la même pathologie — validation systématiquement
plus haute que train — mais à des degrés très inégaux : ×2,41 (pli 1), ×2,03
(pli 2), ×1,70 (pli 3), ×1,79 (pli 4). Les plis 1 et 2 exigent une extrapolation
que leur train ne permet pas d'apprendre. Moyenner les quatre mélangerait des
exercices différents.

**12. Quelle maille est la plus prometteuse ?**
**Le jour** — par élimination plus que par mérite. Aucune maille n'est
« prometteuse » ; le jour est « possible », les deux autres sont
inévaluables ou faibles.

**13. Quelle classification correspond au produit ?**
**Principale : C — Intermittent.** Secondaires : **B** (en évolution, croissance
×2,67) et **E** (changement de régime, avec la réserve qu'il est progressif et
non datable). **F (batch) est explicitement écartée** avec preuve, ainsi que D
(naissant : actif dès le 13ᵉ jour), G (saisonnier) et A. **H (inévaluable) est
retenue pour les mailles 15 min et 1 h, écartée pour le jour.**

**14. Quelle expérience minimale faut-il lancer en TESTER ?**
**Une comparaison de baselines de taux à la maille jour, jugée à la déviance de
Poisson et au ratio de volume, sur les plis 3 et 4.** Six baselines : zéro
(témoin), moyenne 28 j, moyenne 56 j, moyenne globale du train, moyenne par jour
de semaine (test de l'hypothèse calendaire), naïf saisonnier 7 j (référence
MASE). Éventuellement un lissage exponentiel simple. Rien de plus.

**15. Quelles expériences faut-il explicitement éviter ?**

| À éviter | Motif |
|---|---|
| **LightGBM** | Aucun signal après détendance ; 294 événements pour ~50 variables ; sur-ajustement certain |
| **XGBoost, CatBoost, DeepAR, tout modèle ML** | Même motif, aggravé par le coût |
| **Optuna** | Optimiser les hyperparamètres d'un modèle injustifié ; risque de sur-ajustement des plis |
| **Croston / SBA** | CV² conditionnel de 0,277 : la taille des événements ne varie quasiment pas, le composant « taille » n'a rien à estimer |
| **Toute évaluation à 15 min** | Le prédicteur zéro y obtient MASE < 1 sur 2 plis en ratant 100 % du volume |
| **Toute évaluation à 1 h** | Dénominateur MASE 2 à 3 fois sous le seuil officiel |
| **Features Ramadan / Aïd isolées** | Effectif insuffisant ; produirait un faux signal |
| **Conclure sur MAE ou MASE seuls** | Métriques trompeuses en présence de 60 % de zéros (démontré au §14) |
| **Moyenner les 4 plis sans détail** | Ils ne représentent pas le même problème (§13) |

---

    COMPRENDRE → ANALYSER terminé
    → protocole TESTER proposé

---

## Contrôles finaux

| Contrôle | État |
|---|---|
| Aucun fichier officiel modifié | ✅ — seul `reports/analyse_retour_cash_express.md` a été créé |
| `config/config.yaml` inchangé | ✅ — lu uniquement, via `load_config()` |
| Features inchangées | ✅ — `features_*.parquet` lus en lecture seule (audit §15) |
| Folds inchangés | ✅ — `generer_plis()` appelé tel quel, aucun paramètre surchargé |
| Données inchangées | ✅ — `panel_15min.parquet` lu en lecture seule |
| `charger_test()` jamais appelé | ✅ — filtrage par `date < 2026-05-18` uniquement |
| Test scellé jamais utilisé | ✅ — aucune donnée postérieure au 2026-05-17 lue |
| Aucun modèle entraîné | ✅ — seules des constantes arithmétiques (moyennes) ont été calculées sur les trains |
| Aucun Optuna | ✅ |
| Aucun XGBoost | ✅ |
| Aucun LightGBM | ✅ |
| Aucun Croston / SBA | ✅ — et explicitement non recommandé (§17.4) |
| Scripts temporaires hors dépôt | ✅ — dans le répertoire scratchpad de session, jamais dans `src/` ni `notebooks/` |
