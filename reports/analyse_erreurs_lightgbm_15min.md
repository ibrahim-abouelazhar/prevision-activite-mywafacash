# Analyse d'erreurs — LightGBM Poisson 15 minutes

**Stage PFA Wafacash Maroc — prévision de l'activité MyWafacash multi-produits**

**Phase 100 % diagnostique.** Aucun modèle n'a été modifié, aucune variable
créée ou retirée, aucun hyperparamètre touché, aucun Optuna lancé, aucune
configuration éditée. La seule exécution a été un *replay à l'identique* des
11 fenêtres du modèle de référence, dont le seul but était de **persister les
prévisions ligne à ligne** que les campagnes précédentes calculaient puis
jetaient.

> **Le jeu de test n'a pas été ouvert.** Tout est mesuré sur le développement
> (jusqu'au **2026-05-17 inclus**). Le garde-fou
> `export_predictions_lgbm._verifier_export_hors_test` refuse d'écrire le
> moindre fichier si une ligne atteint le 2026-05-18, et
> `analyse_erreurs_lgbm.charger` le revérifie à la lecture. Journal
> d'exécution : `max(date) = 2026-05-17 < 2026-05-18`.

---

## 1. Ce qui existait, et ce qui manquait

Le projet ne conservait **aucune** prévision ligne à ligne du LightGBM Poisson
de référence. Les fichiers `*_detail.csv` sont déjà agrégés par produit et par
fenêtre : ils permettent §5, §6 et §14, mais rendent structurellement
impossibles l'analyse par créneau, par niveau d'activité, par pic et le
palmarès des grosses erreurs — c'est-à-dire l'essentiel de la question posée.

| Artefact préexistant | Granularité | Ce qu'il permettait |
|---|---|---|
| `data/reference/lightgbm_poisson_15min_par_produit.csv` | 13 produits | MAE/biais par produit |
| `data/reference/lightgbm_poisson_15min_par_fenetre.csv` | 11 fenêtres | MAE/biais par fenêtre |
| `data/processed/comparaison_modeles_detail.csv` | produit × fenêtre | les deux croisés |
| `models/final_15min.txt` | booster | importances |

Le replay a donc produit `data/processed/predictions_lightgbm_poisson_15min.parquet`
(**1 160 550 lignes**, dont 1 157 564 évaluables ; 2 986 cibles masquées par le
filtre d'anomalies, 0 prévision indéfinie). Après restriction aux 13 produits à
leur maille, **381 688 lignes** sont analysées.

### 1.1 Fidélité du replay — et une divergence préexistante du projet

Le replay reproduit `comparaison_modeles_detail.csv` **exactement** : écart nul
sur les **141** couples produit × fenêtre, et même nombre de lignes évaluées
(376 312). Le replay est donc fidèle au bit près.

En revanche, il a mis au jour un fait qui ne vient pas de cette analyse :
**le projet publie deux MAE différents pour le même modèle**, et
`comparaison_modeles_15min_global.csv` les liste tous les deux —

* **2,402734** — campagne étape 10 (`reports/biais_analysis.csv`) ;
* **2,421752** — campagne étape 12 (`comparaison_modeles_detail.csv`).

Soit **0,79 % d'écart**, pour un modèle décrit comme identique. Le présent
travail reproduit la seconde valeur à l'identique. Ce n'est pas un défaut du
replay, mais un point à trancher avant toute publication d'un chiffre de
référence dans le mémoire — **la valeur « 2,40 » citée comme référence du projet
n'est pas celle que produit la dernière campagne**.

### 1.2 Deux MAE qui ne se comparent pas

Il faut distinguer, sous peine de contresens :

* **MAE de référence = 2,4218** — moyenne des MAE par produit × fenêtre, *non
  pondérée* (chaque produit compte pour un). C'est la métrique de décision du
  projet.
* **MAE par ligne = 2,3784** — moyenne sur les créneaux. C'est la métrique
  d'analyse : elle dit où tombent réellement les transactions mal prévues.

Les découpages ci-dessous utilisent la seconde. Les deux ne doivent jamais être
comparés l'un à l'autre.

---

## 2. Vue globale (§4)

| Indicateur | Valeur |
|---|---|
| MAE par ligne | **2,3784** |
| RMSE par ligne | 10,9296 |
| Biais moyen (prévu − réel) | **−0,0986** |
| Médiane de l'erreur absolue | **0,6598** |
| q75 / q90 / q95 | 1,960 / 5,379 / 9,698 |
| q99 / q99,9 | **25,265** / 85,640 |
| Erreur absolue maximale | **1 445,11** |
| Volume réel total | 3 885 421 |
| Volume prévu total | 3 847 774 |

**La distribution est extrêmement asymétrique.** La médiane (0,66) vaut moins
du tiers de la moyenne (2,38) : sur la moitié des créneaux le modèle se trompe
de moins d'une transaction. Toute l'erreur est dans la queue.

Concentration mesurée :

| Fraction des lignes | Part de l'erreur absolue totale |
|---|---|
| top 0,1 % | **8,3 %** |
| top 1 % | **23,5 %** |
| top 5 % | **48,2 %** |

**Le biais global (−0,099) est négligeable** — 0,97 % du volume total. Le modèle
n'est pas déréglé en niveau. Le problème est la *dispersion*, pas le centrage.
Sur la répartition des signes : 67,6 % de sur-prévisions contre 32,4 % de
sous-prévisions, mais les sous-prévisions sont bien plus amples — c'est ainsi
qu'un biais quasi nul coexiste avec deux tiers de sur-prévisions.

---

## 3. Par produit (§5, §13, §16)

| Produit | volume total | vol. moyen | MAE | biais | méd. | q90 | q95 | grosses err. | **% du MAE total** | err. rel. |
|---|---|---|---|---|---|---|---|---|---|---|
| retrait | 1 184 307 | 40,27 | 5,783 | −0,506 | 0,631 | 14,62 | 25,76 | 1 510 | **18,7 %** | 14,4 % |
| mobile to mobile réception | 823 337 | 28,46 | 5,866 | −0,499 | 3,456 | 13,55 | 18,79 | 733 | **18,7 %** | 20,6 % |
| mobile to mobile emission | 823 335 | 28,46 | 5,866 | −0,504 | 3,455 | 13,55 | 18,78 | 731 | **18,7 %** | 20,6 % |
| versement propre | 635 739 | 21,59 | 5,303 | +0,165 | 1,450 | 11,66 | 17,54 | 774 | **17,2 %** | 24,6 % |
| Paiment facture | 89 167 | 3,03 | 1,446 | −0,036 | 0,985 | 3,29 | 4,28 | 0 | 4,7 % | 47,8 % |
| payement binga | 80 119 | 2,72 | 1,379 | −0,036 | 0,875 | 3,16 | 4,35 | 2 | 4,5 % | 50,7 % |
| versement tiers | 60 871 | 2,07 | 1,262 | +0,048 | 0,366 | 2,32 | 3,34 | 60 | 4,1 % | 61,0 % |
| m2m Réception Confrère | 62 904 | 2,14 | 1,191 | +0,011 | 0,743 | 2,72 | 3,69 | 6 | 3,9 % | 55,8 % |
| CMI TO WALLET | 52 507 | 1,78 | 1,047 | +0,022 | 0,747 | 2,34 | 2,97 | 0 | 3,4 % | 58,7 % |
| m2m emission Confrère | 39 993 | 1,36 | 0,923 | +0,005 | 0,544 | 2,20 | 3,11 | 1 | 3,0 % | 68,0 % |
| emission cash express | 12 930 | 0,44 | 0,466 | −0,000 | 0,285 | 1,09 | 1,49 | 0 | 1,5 % | 106,2 % |
| Micro Paiement Emission | 10 106 | 0,34 | 0,255 | +0,017 | 0,009 | 0,84 | 1,41 | 0 | 0,8 % | 74,2 % |
| Micro Paiement Réception | 10 106 | 0,34 | 0,255 | +0,017 | 0,008 | 0,84 | 1,41 | 0 | 0,8 % | 74,2 % |

**Réponses aux questions posées :**

* **Quatre produits font 73,3 % du MAE** : retrait, m2m réception, m2m emission,
  versement propre. Les neuf autres réunis pèsent 26,7 %.
* **Oui, les produits les plus volumineux sont les plus difficiles** — mais en
  erreur *absolue* seulement. En erreur *relative* le classement s'inverse
  franchement : les gros produits sont à 14-25 %, les petits à 48-106 %. Le
  modèle est *proportionnellement* bien meilleur sur les gros volumes.
* **Pires biais** : retrait (−0,506), m2m emission (−0,504), m2m réception
  (−0,499) — tous trois en sous-prévision, et ce sont trois des quatre gros
  produits. Le seul gros produit en sur-prévision est versement propre (+0,165).
* **Erreurs les plus instables** : versement propre, dont le RMSE (30,24) vaut
  5,7 fois le MAE — signature d'une queue très lourde. À comparer aux m2m
  (RMSE/MAE ≈ 1,7). La section 7 en donne la cause.

> **Note de qualité de données.** `mobile to mobile emission` et
> `mobile to mobile réception` présentent des volumes quasi identiques
> (823 335 contre 823 337, soit 2 transactions d'écart sur 823 000) et des
> métriques identiques à la troisième décimale. De même, les deux
> `Micro Paiement` ont exactement le même volume (10 106). Ces produits sont
> vraisemblablement les deux faces d'une même écriture. Ce n'est pas un défaut du
> modèle, mais cela signifie que **le « 18,7 % + 18,7 % » des deux m2m est en
> réalité un seul phénomène compté deux fois** : trois phénomènes distincts, et
> non quatre, portent 73 % de l'erreur. À confirmer avec l'encadrant métier.

---

## 4. Par fenêtre (§6)

| Fenêtre | vol. moyen | MAE | biais | RMSE | q95 | grosses err. | % du total |
|---|---|---|---|---|---|---|---|
| 1 | 7,76 | **1,747** | −0,068 | 5,58 | 7,36 | 160 | 6,7 % |
| 2 | 8,13 | 1,931 | −0,184 | 5,35 | 8,07 | 209 | 7,4 % |
| 3 | 9,92 | 2,226 | −0,236 | 6,35 | 9,13 | 310 | 8,5 % |
| 4 | 8,84 | 2,106 | −0,243 | 4,75 | 9,24 | 200 | 8,0 % |
| 5 | 12,04 | 2,469 | −0,067 | 8,35 | 10,92 | 401 | 9,5 % |
| 6 | 11,08 | 2,349 | +0,082 | 6,66 | 10,52 | 433 | 9,0 % |
| 7 | 9,26 | 2,260 | −0,175 | 7,41 | 9,81 | 388 | 8,6 % |
| 8 | 11,98 | 2,878 | +0,080 | 8,73 | 12,40 | 601 | 11,0 % |
| **9** | 10,43 | **3,541** | −0,069 | **29,44** | 9,98 | 428 | **13,5 %** |
| 10 | 11,10 | 2,353 | −0,260 | 6,37 | 10,02 | 351 | 8,9 % |
| 11 | 11,44 | 2,306 | +0,050 | 6,22 | 9,72 | 336 | 8,9 % |

Première moitié (1-5) : MAE 2,096, RMSE 6,21. Seconde moitié (6-11) : MAE 2,614,
RMSE 13,68.

La dégradation apparente (+24,7 %) s'explique **en grande partie par le volume**
(9,34 → 10,88, soit +16,5 %) : le MAE croît mécaniquement avec le niveau
d'activité. Il n'y a pas de dérive monotone du modèle dans le temps — les
fenêtres 10 et 11, les plus récentes, reviennent à 2,35 et 2,31.

**La fenêtre 9 est une anomalie isolée** : MAE 3,54 mais surtout RMSE 29,44,
soit 4,7 fois celui de ses voisines. Son q95 (9,98) est pourtant *normal* — la
dégradation ne vient donc pas d'une détérioration générale, mais d'une poignée
de points extrêmes. **32,6 % de l'erreur de la fenêtre 9 provient des 7 jours du
14 au 20 mars 2026.** Voir section 7.

---

## 5. Par créneau et par heure (§7) — analyse prioritaire

Le fichier complet au quart d'heure est `data/processed/erreurs_par_creneau.csv`
(96 créneaux). Agrégé par heure :

| Heure | vol. moyen | MAE | biais | RMSE | % du total | err. rel. |
|---|---|---|---|---|---|---|
| 00 | 4,43 | 1,477 | −0,082 | 3,18 | 2,6 % | 33,3 % |
| 03 | 1,36 | 0,714 | +0,030 | 1,57 | 1,3 % | 52,5 % |
| **06** | 2,28 | **1,952** | +0,078 | **34,53** | 3,4 % | **85,8 %** |
| 07 | 1,33 | 0,640 | +0,102 | 2,39 | 1,1 % | 48,2 % |
| 09 | 8,95 | 2,396 | −0,005 | 8,86 | 4,2 % | 26,8 % |
| 11 | 18,71 | 3,293 | −0,283 | 13,62 | 5,8 % | 17,6 % |
| 12 | 19,80 | 3,497 | −0,150 | 12,04 | 6,1 % | 17,7 % |
| 15 | 20,08 | 3,884 | −0,233 | 9,47 | 6,8 % | 19,3 % |
| 16 | 21,35 | 4,107 | −0,067 | 10,16 | 7,2 % | 19,2 % |
| **17** | 21,12 | **4,334** | −0,259 | 10,34 | **7,5 %** | 20,5 % |
| 18 | 20,32 | 4,063 | −0,238 | 13,17 | 7,0 % | 20,0 % |
| 19 | 16,41 | 3,923 | −0,175 | 11,30 | 6,8 % | 23,9 % |
| 21 | 6,44 | 2,018 | −0,313 | 4,83 | 3,5 % | 31,3 % |

**Ce que cela dit :**

* La plage **9h-19h concentre 68,3 % de l'erreur sur 45,8 % des lignes**. C'est
  d'abord un effet de volume : l'erreur *relative* y est la plus **basse** de la
  journée (17-24 % contre 33-86 % la nuit). Le modèle est proportionnellement
  meilleur aux heures chargées.
* Le pic d'erreur absolue est à **17h** (MAE 4,33), qui est aussi le pic
  d'activité. Rien d'anormal : l'erreur suit le volume.
* **L'heure 6 est la véritable anomalie.** Avec un volume moyen de 2,28 — parmi
  les plus faibles de la journée — elle affiche un **RMSE de 34,53, le plus
  élevé des 24 heures**, trois fois celui de 17h qui brasse dix fois plus de
  volume. Son erreur relative de 85,8 % est aussi la pire. Une heure creuse qui
  produit le pire RMSE de la journée ne s'explique pas par le volume : c'est un
  événement rare et massif. Voir section 7.
* Le biais est légèrement négatif sur toute la plage active (−0,15 à −0,31) et
  légèrement positif la nuit. Sous-prévision douce quand ça travaille,
  sur-prévision douce quand c'est calme — cohérent avec le retard de phase
  démontré en section 8.

---

## 6. Par jour de la semaine (§8) et par niveau d'activité (§9)

**Par jour** — aucun jour ne se distingue :

| Jour | vol. moyen | MAE | biais | % du total |
|---|---|---|---|---|
| lundi | 12,30 | 2,541 | −0,176 | 15,3 % |
| mardi | 11,24 | 2,577 | +0,017 | 15,3 % |
| mercredi | 11,32 | 2,531 | −0,131 | 15,2 % |
| jeudi | 11,24 | 2,551 | −0,185 | 15,4 % |
| vendredi | 10,61 | 2,561 | −0,074 | 15,5 % |
| samedi | 10,34 | 2,418 | −0,102 | 14,5 % |
| dimanche | 4,16 | 1,466 | −0,037 | 8,8 % |

Les six jours ouvrés sont dans un mouchoir de poche (2,42 à 2,58). Le dimanche
est plus facile, proportionnellement à son volume (4,16 contre ~11). **Le jour
de la semaine n'est pas un levier** : cette dimension est déjà bien capturée.

**Par niveau d'activité** — seuils issus des quantiles du réel strictement
positif (0 exclu du calcul, car il représente 43 % des lignes et écraserait
toutes les classes) : q25 = 2, q50 = 4, q75 = 17, q95 = 74.

| Niveau | n | vol. moyen | MAE | biais | RMSE | **% du total** | err. rel. |
|---|---|---|---|---|---|---|---|
| zéro | 164 499 | 0,00 | 0,495 | **+0,495** | 5,61 | 9,0 % | — |
| très faible | 81 451 | 1,39 | 0,947 | +0,325 | 1,97 | 8,5 % | 68,1 % |
| faible | 36 168 | 3,41 | 1,405 | −0,220 | 2,34 | 5,6 % | 41,2 % |
| moyen | 46 001 | 8,61 | 3,247 | −0,443 | 5,29 | 16,5 % | 37,7 % |
| élevé | 42 949 | 38,59 | 7,093 | −0,143 | 10,11 | **33,6 %** | 18,4 % |
| **très élevé** | 10 620 | 150,19 | **23,013** | **−10,456** | **56,76** | **26,9 %** | 15,3 % |

**C'est le tableau le plus instructif du diagnostic.**

* **Les 2,8 % de lignes « très élevé » portent 26,9 % de l'erreur.** Avec
  « élevé », **60,5 % de l'erreur tient dans 14 % des lignes.**
* **Le biais est monotone et change de signe** : franchement positif à zéro
  (+0,495 — le modèle prédit de l'activité là où il n'y en a pas), puis de plus
  en plus négatif quand le volume monte, jusqu'à **−10,46 sur les très gros
  volumes**. Sur les pics, le modèle sous-estime de **7 %** du niveau réel.
  C'est un **comportement systématique de régression vers la moyenne**, pas du
  bruit.
* Réponse directe à la question posée : **le modèle n'est pas mauvais sur les
  faibles volumes** — ils ne pèsent que 23 % de l'erreur malgré 74 % des lignes.
  **Il est mauvais sur les pics.**

---

## 7. Les grosses erreurs (§10) — un événement de traitement par lot

Le palmarès complet est dans `data/processed/top_erreurs.csv`. Les motifs communs
sautent aux yeux :

* **Les 50 pires erreurs sont toutes en mars 2026.**
* **28 des 50 sont à l'heure 6.**
* Trois produits seulement : versement propre (27), versement tiers (14),
  retrait (9).
* Sens partagé : 26 sur-prévisions, 24 sous-prévisions — **sur les mêmes jours
  et aux mêmes heures**.

En remontant à la source, le créneau **06:15 de `versement propre`** :

| Mois | réel moyen à 06:15 | réel max | prévu moyen |
|---|---|---|---|
| 2025-07 → 2025-12 | 0,0 – 0,1 | 0 – 1 | 0,0 – 0,1 |
| 2026-01 | 19,3 | 115 | 20,6 |
| 2026-02 | 72,8 | 147 | 79,3 |
| **2026-03** | **283,0** | **1 446** | **10,6** |
| 2026-04 | 0,4 | 3 | 1,4 |
| 2026-05 | 0,0 | 0 | 0,0 |

Le détail jour par jour est sans équivoque :

| Jour de mars | 06:00 | 06:15 | 06:30 | 06:45 |
|---|---|---|---|---|
| 1 | 85 | 70 | 87 | 78 |
| 4 | 75 | 83 | 72 | 80 |
| 5-13 | 0 | 0-1 | 0-1 | 0 |
| **14** | 0 | **1 446** | **478** | 0 |
| **15** | 0 | **1 429** | **246** | 0 |
| 16 | 0 | 94 | 0 | 0 |
| **17** | 0 | **1 438** | **781** | 0 |
| **18** | 0 | **1 390** | **552** | 0 |
| **19** | 0 | **1 439** | **791** | 0 |
| **20** | 0 | **1 380** | **721** | 0 |
| 21-22 | 0 | 0-3 | 0 | 0 |

**Diagnostic : ce n'est pas de la demande client.** Un volume de 1 400
transactions dans un unique quart d'heure à 6h15 du matin, sept jours
consécutifs, précédé et suivi de zéros stricts, est la signature d'un
**traitement par lot** — au même titre que les produits « Virement reçu » et
« Prélèvement CNSS » que le projet a déjà écartés pour ce motif (D-005/D-050).

**Impact chiffré, et il est spectaculaire :**

| Périmètre | % des lignes | % de l'erreur totale | facteur de concentration |
|---|---|---|---|
| 14-20 mars, toutes heures | 2,29 % | 4,4 % | 1,9× |
| **14-20 mars, heure 6 seule** | **0,095 %** | **2,4 %** | **25×** |

**364 lignes sur 381 688 — moins d'un millième — produisent 2,4 % de toute
l'erreur.** Ces mêmes lignes expliquent le RMSE aberrant de l'heure 6 (34,53) et
un tiers de celui de la fenêtre 9.

Le comportement du modèle mérite d'être noté avec précision : à 6h en mars, il
prévoit **92,4 en moyenne pour 103,4 réels** — il a donc *appris* qu'un
événement s'y produit. Mais son MAE y atteint 127,8, soit **plus que le niveau
lui-même**. Le détail par quart d'heure montre pourquoi :

| Créneau | réel moyen | prévu moyen | MAE | biais |
|---|---|---|---|---|
| 06:00 | 5,2 | 8,9 | 3,8 | +3,7 |
| **06:15** | **283,0** | 10,6 | **282,5** | **−272,4** |
| 06:30 | 120,3 | 203,8 | 84,0 | +83,5 |
| **06:45** | 5,1 | **146,0** | **141,1** | **+140,9** |

**Le modèle n'ignore pas l'événement : il le place au mauvais quart d'heure.**
Il rate le pic réel de 06:15, puis le prévoit à 06:30 et 06:45 alors qu'il est
déjà terminé — et paie l'erreur **deux fois**, en sous-prévision puis en
sur-prévision. C'est la conséquence directe de sa dépendance à `lag_1`
(section 8) : à 06:15 le retard vaut 0, donc il ne prédit rien ; à 06:30 le
retard vaut 1 446, donc il extrapole un pic qui n'existe plus.

---

## 8. Pics, sens de l'erreur et retard de phase (§11, §12) — la cause structurelle

**Les pics** (réel ≥ 3× la moyenne du produit, plancher 5) :

| Population | n | part | réel moyen | prévu moyen | MAE | biais | **% de l'erreur** |
|---|---|---|---|---|---|---|---|
| pics | 20 608 | 5,4 % | 74,42 | 67,31 | 12,85 | **−7,10** | **29,2 %** |
| hors pics | 361 080 | 94,6 % | 6,51 | 6,82 | 1,78 | +0,30 | 70,8 % |

**5,4 % des lignes portent 29,2 % de l'erreur**, avec une sous-prévision moyenne
de 7,10 transactions (−9,5 % du niveau réel).

**Le modèle sait-il anticiper les pics ? Partiellement — mais avec un temps de
retard.** La démonstration, hors événement de lot pour ne pas confondre les deux
phénomènes :

```
corrélation(prévu, lag_1) = 0,988
corrélation(prévu, réel)  = 0,970
```

**Le modèle prédit le passé immédiat mieux qu'il ne prédit la cible.** Sur les
pics, `lag_1` vaut en moyenne 65,9 et la prévision 67,3, pour un réel de 74,4 :
la prévision colle au retard, pas à la cible.

Le test directionnel confirme :

| Phase | n | biais | MAE |
|---|---|---|---|
| **montée** (réel > lag_1) | 106 612 | **−3,347** | 4,004 |
| **descente** (réel < lag_1) | 107 911 | **+2,671** | 3,483 |

**Sous-prévision systématique en montée, sur-prévision systématique en
descente.** C'est la signature exacte d'un **retard de phase**. Ces deux phases
cumulent **88,4 % de l'erreur totale** (47,0 % + 41,4 %).

**Les importances confirment la cause** (moyenne sur les 11 fenêtres) :

| Rang | Variable | gain | **% du gain** |
|---|---|---|---|
| 1 | **lag_1** | 65 282 766 | **66,30 %** |
| 2 | **moy_4** | 25 858 648 | **26,26 %** |
| 3 | moy_meme_creneau_28j | 2 406 139 | 2,44 % |
| 4 | moy_meme_creneau_7j | 2 346 782 | 2,38 % |
| 5 | lag_2 | 405 287 | 0,41 % |
| 6 | creneau_sin | 227 434 | 0,23 % |
| 7-20 | *(14 variables)* | — | < 0,2 % chacune |

**`lag_1` et `moy_4` réunis font 92,6 % du gain.** Les deux variables
saisonnières (28j, 7j) apportent 4,8 %. Les 43 autres variables se partagent
2,6 %.

Le modèle est donc, pour l'essentiel, un **extrapolateur de très court terme** :
il propage les 15 dernières minutes. Cela marche remarquablement bien en régime
stable — d'où l'excellente médiane de 0,66 — et échoue par construction à chaque
*changement de régime*, puisqu'un extrapolateur ne peut pas anticiper une
rupture qu'il n'a pas encore vue.

L'erreur absolue croît d'ailleurs de façon monotone avec le niveau des retards
(Spearman `moy_4` : **0,793**), le décile haut de `moy_96` portant une erreur
**244 fois** supérieure à son décile bas.

> **Un résultat contre-intuitif, et important pour la suite.** J'ai testé ce que
> donnerait la correction du biais directionnel : retirer le biais moyen de
> chaque phase **dégraderait** le MAE (montée : 4,004 → 4,167, soit −4,1 % ;
> descente : 3,483 → 3,509). Autrement dit, **le problème n'est pas le biais
> moyen mais la dispersion conditionnelle**. Toute piste du type « appliquer un
> facteur de correction » ou « recalibrer le biais » est donc **écartée par les
> données** — elle rendrait le modèle strictement moins bon. C'est précisément
> le genre de fausse piste que cette phase diagnostique devait éliminer avant
> qu'on y investisse du temps.

---

## 9. Synthèse des motifs (§17)

Chaque motif ci-dessous est appuyé par une mesure, jamais par une intuition.

1. **L'erreur est concentrée dans une queue étroite** — 5 % des lignes font
   48,2 % de l'erreur ; la médiane est à 0,66 alors que la moyenne est à 2,38.
2. **Trois phénomènes métier portent 73 % de l'erreur** — retrait, mobile to
   mobile (compté deux fois), versement propre.
3. **L'erreur est proportionnelle au volume** — en relatif, le modèle est
   *meilleur* sur les gros produits (14-25 %) que sur les petits (48-106 %), et
   meilleur aux heures chargées (17-24 %) que la nuit (33-86 %).
4. **Le modèle sous-estime les pics de façon systématique** — biais −10,46 au
   niveau « très élevé », −7,10 sur les pics ; 60,5 % de l'erreur dans 14 % des
   lignes les plus actives.
5. **Il est en retard d'un pas de temps** — `corr(prévu, lag_1) = 0,988` contre
   `corr(prévu, réel) = 0,970` ; −3,35 en montée, +2,67 en descente, sur 88,4 %
   de l'erreur.
6. **Il dépend de deux variables à 92,6 %** — `lag_1` (66,3 %) et `moy_4`
   (26,3 %) ; les 43 autres pèsent 2,6 %.
7. **Un événement de traitement par lot pollue les métriques** — 364 lignes
   (0,095 %) produisent 2,4 % de l'erreur, expliquent le RMSE de l'heure 6 et un
   tiers de celui de la fenêtre 9.
8. **Le jour de la semaine et la dérive temporelle ne sont pas des problèmes** —
   les six jours ouvrés tiennent en 0,16 point ; la hausse apparente entre
   moitiés du backtesting s'explique par le volume.
9. **Il n'y a pas de biais global** — −0,099, soit 0,97 % du volume. Le biais est
   *conditionnel* (positif à zéro, négatif sur les pics), pas global.

---

## 10. Leviers priorisés (§18)

Classés par impact × confiance ÷ coût.

### 1. Traiter l'événement de lot du 14-20 mars comme une anomalie, pas comme de la demande

* **Preuve** : 06:15 à 1 400 transactions sept jours d'affilée, zéros stricts
  avant et après ; 0,095 % des lignes → 2,4 % de l'erreur (facteur 25) ; RMSE de
  l'heure 6 le pire des 24 heures avec le volume le plus faible ; un tiers de
  l'erreur de la fenêtre 9.
* **Impact potentiel** : 2 à 4 % du MAE, et surtout un RMSE et une fenêtre 9
  redevenus lisibles.
* **Confiance** : **très élevée** — le motif est sans ambiguïté et le projet a
  déjà écarté deux produits pour ce même motif (D-005/D-050).
* **Coût** : faible (règle de masquage), mais **décision métier requise**.
* **Levier** : étendre le masque d'anomalies existant, ou traiter ce créneau
  comme les produits batch. **Ne pas décider seul** : à valider avec l'encadrant.

### 2. Donner au modèle une information de *régime* qu'il n'a pas

* **Preuve** : `lag_1` + `moy_4` = 92,6 % du gain ; `corr(prévu, lag_1)` >
  `corr(prévu, réel)` ; biais −3,35 en montée contre +2,67 en descente sur
  88,4 % de l'erreur.
* **Impact potentiel** : le plus élevé des cinq — il vise la cause structurelle.
* **Confiance** : élevée sur le diagnostic, **moyenne sur le remède** (un
  extrapolateur court terme est difficile à corriger sans lui donner une vraie
  information nouvelle).
* **Coût** : moyen.
* **Levier** : voir piste A en section 11.

### 3. Traiter spécifiquement la sous-estimation des pics

* **Preuve** : biais −10,46 au niveau « très élevé » (2,8 % des lignes, 26,9 %
  de l'erreur) ; −7,10 sur les pics (5,4 % des lignes, 29,2 %).
* **Impact potentiel** : élevé — 60,5 % de l'erreur est dans 14 % des lignes.
* **Confiance** : élevée sur le constat ; **le remède naïf est déjà réfuté** —
  la correction du biais dégrade le MAE de 4,1 % (section 8).
* **Coût** : moyen à élevé.
* **Levier** : voir piste B.

### 4. Clarifier le doublon mobile to mobile emission / réception

* **Preuve** : volumes à 2 transactions d'écart sur 823 000, métriques
  identiques à la 3ᵉ décimale ; idem pour les deux Micro Paiement.
* **Impact potentiel** : nul sur le MAE, **élevé sur la validité du diagnostic**
  — on croit voir quatre problèmes là où il y en a trois.
* **Confiance** : élevée sur le constat, **nulle sur la cause** (question
  métier).
* **Coût** : très faible (une question).
* **Levier** : demander à l'encadrant s'il s'agit des deux faces d'une même
  écriture.

### 5. Trancher la divergence 2,4027 / 2,4218

* **Preuve** : `comparaison_modeles_15min_global.csv` publie les deux valeurs
  pour le même modèle (0,79 % d'écart) ; le replay reproduit exactement la
  seconde.
* **Impact potentiel** : nul sur la performance, **critique sur la rigueur du
  mémoire** — 0,79 % dépasse plusieurs écarts sur lesquels des décisions ont été
  prises (les hyperparamètres ont été écartés pour +0,06 %).
* **Confiance** : élevée.
* **Coût** : faible.
* **Levier** : identifier la campagne faisant foi et n'en publier qu'une.

---

## 11. Pistes d'amélioration (§19) — trois, pas cinquante

**Aucune n'est implémentée ici.** Cette phase est diagnostique.

### Piste A — variable de *dynamique récente* (pente courte)

1. **Problème visé** : le retard de phase. Le modèle connaît le *niveau*
   (`lag_1`) mais pas la *direction*.
2. **Observation** : biais −3,35 en montée / +2,67 en descente ;
   `corr(prévu, lag_1) = 0,988` > `corr(prévu, réel) = 0,970`.
3. **Pourquoi ça pourrait marcher** : les 47 variables actuelles fournissent des
   niveaux (`lag_*`) et des moyennes (`moy_*`), mais **aucune dérivée**. Un
   arbre peut reconstruire `lag_1 − lag_2` par différence de seuils, mais très
   difficilement — d'où le report massif sur `lag_1`. Fournir la pente
   explicitement lui donne une information qu'il n'a pas.
4. **Test sans fuite** : uniquement des données ≤ t−1, en passe strict, comme les
   `lag_*` existants ; mêmes 11 fenêtres, même graine, test scellé ; validation
   par `verifier_disponibilite_variables`.

### Piste B — variable de *position dans le profil du jour*

1. **Problème visé** : la sous-estimation des pics (biais −10,46 au niveau très
   élevé).
2. **Observation** : le modèle rate les pics *et* leur timing (l'épisode de 6h
   montre un décalage d'un à deux quarts d'heure) ; les variables saisonnières
   existantes (`moy_meme_creneau_7j/28j`) ne pèsent que 4,8 % du gain alors
   qu'elles portent l'information de forme.
3. **Pourquoi ça pourrait marcher** : le modèle sait *combien* il y avait il y a
   15 minutes, mais pas *où l'on en est* dans la montée de la journée. Un ratio
   au profil habituel du créneau distingue « 50 transactions en montée » de
   « 50 transactions en descente » — deux situations que `lag_1` seul confond,
   et qui appellent des prévisions opposées.
4. **Test sans fuite** : profil calculé **sur l'entraînement uniquement**,
   recalculé à chaque fenêtre (jamais sur le jeu complet — ce serait une fuite
   classique) ; mêmes 11 fenêtres ; test scellé.

### Piste C — masquer l'événement de lot (préalable méthodologique)

1. **Problème visé** : 364 lignes qui faussent MAE, RMSE, l'heure 6 et la
   fenêtre 9.
2. **Observation** : section 7.
3. **Pourquoi ça pourrait marcher** : ce n'est pas une amélioration du modèle
   mais un **assainissement de la mesure**. Tant que ces points sont dedans, le
   bruit qu'ils injectent dans le RMSE peut masquer le gain réel des pistes A et
   B — on risquerait de rejeter une bonne piste sur un chiffre pollué.
4. **Test sans fuite** : règle définie sur le développement uniquement,
   documentée au journal des décisions, appliquée identiquement à tous les
   modèles comparés.

---

## 12. Conclusion (§22)

**1. Où LightGBM fait-il le plus d'erreurs ?** Dans une queue très étroite :
5 % des lignes portent 48,2 % de l'erreur, 0,1 % en portent 8,3 %. Sur la moitié
des créneaux, il se trompe de moins d'une transaction.

**2. Quels produits ?** Quatre font 73,3 % — retrait (18,7 %), mobile to mobile
réception (18,7 %), mobile to mobile emission (18,7 %), versement propre
(17,2 %). Mais les deux m2m sont vraisemblablement le même phénomène compté deux
fois : **trois phénomènes réels**, à confirmer.

**3. Quels créneaux ?** 9h-19h concentre 68,3 % de l'erreur, avec un maximum à
17h — mais c'est un effet de volume : l'erreur *relative* y est la plus basse.
Le seul créneau réellement anormal est **6h**, dont le RMSE (34,53) est le pire
des 24 heures pour l'un des volumes les plus faibles.

**4. Le problème vient-il des pics ?** **Oui.** 5,4 % de lignes en pic portent
29,2 % de l'erreur ; les 14 % de lignes les plus actives en portent 60,5 %. Les
faibles volumes, malgré 74 % des lignes, ne pèsent que 23 %.

**5. Y a-t-il un biais systématique ?** Pas globalement (−0,099, soit 0,97 % du
volume). Mais un **biais conditionnel très net** : +0,495 sur les créneaux à
zéro, −10,456 sur les très gros volumes. Régression vers la moyenne
caractérisée. **Attention** : corriger ce biais dégraderait le MAE de 4,1 % — le
problème est la dispersion, pas le centrage.

**6. Mauvais sur certains régimes temporels ?** Pas selon le jour (six jours
ouvrés en 0,16 point) ni de dérive dans le temps (fenêtres 10-11 revenues à la
normale). Mais **oui selon le régime d'activité** : le modèle est en retard d'un
pas de temps, sous-prévoyant en montée (−3,35) et sur-prévoyant en descente
(+2,67), sur 88,4 % de l'erreur.

**7. Les pistes les plus prometteuses ?** A (dynamique récente), B (position
dans le profil du jour), C (masquer l'événement de lot).

**8. Quelle piste tester en premier ?**

> ### Le prochain test à réaliser devrait être : **ajouter une variable de dynamique récente (pente courte, type `lag_1 − lag_2` et/ou `lag_1 − moy_4`), après avoir statué avec l'encadrant sur l'événement de lot du 14-20 mars.**

**Pourquoi celle-là :**

* **Elle vise la cause, pas les symptômes.** Toutes les analyses convergent vers
  un seul mécanisme : le modèle extrapole le passé immédiat
  (`lag_1` + `moy_4` = 92,6 % du gain) et se retrouve en retard de phase
  (`corr(prévu, lag_1)` > `corr(prévu, réel)`). La sous-estimation des pics, le
  biais conditionnel et le décalage de l'épisode de 6h sont **trois
  manifestations de ce même retard**.
* **Elle porte sur la majorité de l'erreur** — les phases de montée et de
  descente cumulent 88,4 % du total.
* **C'est l'information manquante la plus évidente.** Les 47 variables donnent
  des niveaux et des moyennes, jamais une dérivée. Le modèle doit reconstruire
  la direction par différences de seuils successifs, ce qu'un arbre fait mal —
  ce qui explique qu'il se rabatte sur `lag_1`.
* **Elle est peu coûteuse et sans risque de fuite** : une différence de deux
  variables déjà présentes et déjà validées en passe strict.
* **Elle se teste proprement** : mêmes 11 fenêtres, même graine, test scellé, et
  la règle de décision du projet (zone morte 2 %, D-026) s'applique telle
  quelle.

**Pourquoi pas les autres d'abord.** La piste B est plus lourde (profil à
recalculer par fenêtre, risque de fuite si mal fait) et devrait être testée
*après* A, dont elle est en partie complémentaire. La piste C n'améliore pas le
modèle — mais elle doit être **tranchée avant** de mesurer A, sans quoi le bruit
des 364 lignes de lot peut masquer un gain réel dans le RMSE.

**Un préalable, cependant** : la divergence 2,4027 / 2,4218 doit être tranchée
avant de mesurer quoi que ce soit. On ne peut pas juger un gain de 1 à 3 % contre
une référence incertaine à 0,79 %.

---

## 13. Livrables

**Données** — `data/processed/` :
`predictions_lightgbm_poisson_15min.parquet` (1 160 550 lignes, prévisions ligne
à ligne, base de tout ce rapport) · `analyse_erreurs_lightgbm_15min.csv` ·
`erreurs_par_produit.csv` · `erreurs_par_creneau.csv` (96 créneaux) ·
`erreurs_par_fenetre.csv` · `erreurs_par_heure.csv` · `erreurs_par_jour.csv` ·
`erreurs_par_niveau.csv` · `erreurs_produit_x_heure.csv` · `top_erreurs.csv` ·
`erreurs_pics.csv` · `erreurs_contexte_pics.csv` ·
`erreurs_selon_variables.csv` · `erreurs_importances.csv` ·
`analyse_erreurs_lgbm_synthese.json` · `importances_lightgbm_poisson_15min.csv`

**Figures** — `reports/figures/analyse_erreurs_lgbm/` (12 figures, chacune
répondant à une question explicite) :

| Figure | Question |
|---|---|
| `01_distribution_erreurs.png` | Le modèle est-il centré ? |
| `02_distribution_erreurs_absolues.png` | L'erreur vient-elle d'une queue étroite ? |
| `03_contribution_produits.png` | Quels produits portent l'erreur ? |
| `04_mae_par_creneau.png` | Quels créneaux, et est-ce un effet de volume ? |
| `05_mae_par_jour.png` | Dégradation certains jours ? |
| `06_mae_par_fenetre.png` | Dérive au fil du backtesting ? |
| `07_biais_par_produit.png` | Quels produits systématiquement biaisés ? |
| `08_biais_par_creneau.png` | Le biais se concentre-t-il à certaines heures ? |
| `09_reel_vs_prevu_majeurs.png` | La forme de la journée est-elle reproduite ? |
| `10_top_erreurs.png` | Les pires erreurs ont-elles heure et sens communs ? |
| `11_erreur_par_niveau.png` | Faibles volumes ou pics ? |
| `12_importances.png` | Sur quelles variables le modèle s'appuie-t-il ? |

**Code** (diagnostique, aucun impact sur le modèle) :
`src/models/export_predictions_lgbm.py` · `src/models/analyse_erreurs_lgbm.py` ·
`src/models/rapport_erreurs_lgbm.py` · `src/models/run_analyse_erreurs.py`

---

## 14. Garanties de conformité (§23)

| Interdiction | Respect |
|---|---|
| Ne pas modifier `config.yaml` | Aucune modification |
| Ne pas modifier / ajouter / supprimer de variables | Les 47 variables sont lues, jamais touchées |
| Ne pas modifier les hyperparamètres | Aucun |
| Ne pas lancer Optuna | Non lancé |
| Ne pas changer l'objectif Poisson | Inchangé |
| Ne pas entraîner un nouveau modèle | Aucun modèle nouveau : replay du modèle existant, à config gelée, pour persister ses prévisions |
| Ne pas ouvrir le test final | `max(date) = 2026-05-17 < 2026-05-18`, vérifié à trois niveaux |
| Ne pas réécrire les tests existants | Aucun test modifié |
| Ne pas créer de variable | Aucune |

**Sur le replay** : il consiste à ré-exécuter `lgbm.entrainer` / `lgbm.predire`
sur les mêmes fenêtres avec la même configuration, uniquement pour récupérer des
prévisions que le projet ne conservait pas. Sa fidélité est démontrée par un
écart **nul** sur les 141 couples produit × fenêtre du fichier de référence.
Aucune sélection, aucun réglage et aucune décision de modélisation n'en découle.
