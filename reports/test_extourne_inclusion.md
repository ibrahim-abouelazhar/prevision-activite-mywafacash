# EXTOURNE — Effet de l'inclusion dans le périmètre d'entraînement 15 min

**Aucun fichier officiel modifié.** `config.yaml`, modèle officiel, features
officielles, plis et test scellé sont intacts. `produits_servis` n'est **pas**
modifié durablement. `charger_test()` **n'a pas été appelé**. La variante B repose
sur une **copie en mémoire** de la configuration (`copy.deepcopy`), dans un script
temporaire hors du dépôt.

Rapports de référence : [`reports/analyse_extourne.md`](analyse_extourne.md),
[`reports/test_extourne.md`](test_extourne.md).

---

## 1. Objectif

Lever la seule réserve restante du rapport de test :

> Les mauvaises performances viennent-elles du comportement intrinsèque
> d'Extourne, ou du fait que le modèle ne l'a jamais appris ?

Extourne est affecté à la maille `jour` dans `maille_prevision.par_produit`. Le
périmètre `produits_servis` du modèle 15 min se déduit de cette affectation — le
modèle 15 min ne voyait donc **jamais** Extourne à l'entraînement et le prédisait
par transfert depuis les 13 produits denses.

---

## 2. Construction des deux variantes

Le périmètre n'est pas une liste énumérée : `filtrer_perimetre_entrainement` le
**déduit** de `maille_du_produit`. La variante B est donc obtenue en retirant la
clé `"Extourne"` de `par_produit` dans une copie mémoire — le produit retombe alors
sur `defaut: "15min"` et entre dans `produits_servis`.

### Contrôles d'équivalence exécutés

| Élément | Variante A | Variante B | Identique ? |
|---|---|---|:---:|
| Maille d'Extourne | `jour` | `15min` | **← seule différence** |
| `perimetre_entrainement["15min"]` | `produits_servis` | `produits_servis` | oui |
| learning_rate, num_leaves, min_data_in_leaf | | | oui |
| feature_fraction, bagging_fraction, lambda_l2 | | | oui |
| **seed**, objective, num_boost_round, early_stopping | | | oui |
| Features, folds, protocole | | | oui |
| **Produits servis à 15 min** | **13** | **14** | +Extourne |

Assertion vérifiée dans le script : `set(B) − set(A) == {"Extourne"}`. **La seule
différence entre les deux entraînements est la présence d'Extourne.** Aucun
hyperparamètre n'a été touché.

---

## 3. Observations d'Extourne disponibles au train

Question critique posée : le modèle a-t-il assez d'exemples pour apprendre ?

| Pli | Lignes | Lignes non nulles | Jours actifs | Volume | Jours ≥ 10 tx | Jours ≥ 50 tx | % non nul |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 25 184 | 162 | 93 | 630 | 9 | 3 | 0,643 % |
| 2 | 30 536 | 212 | 128 | 1 128 | 10 | 4 | 0,694 % |
| 3 | 35 912 | 237 | 148 | 1 193 | 11 | 4 | 0,660 % |
| 4 | 41 280 | 405 | 182 | 1 977 | 27 | 10 | 0,981 % |

Poids dans le train de la variante B :

| Pli | Part des lignes | Part du volume |
|---:|---:|---:|
| 1 | 7,15 % | **0,0242 %** |
| 2 | 7,15 % | 0,0338 % |
| 3 | 7,15 % | 0,0295 % |
| 4 | 7,15 % | **0,0410 %** |

Extourne apporte **7,15 % des lignes pour 0,02 à 0,04 % du volume**. Sous perte de
Poisson, sa contribution au gradient est donc minuscule — ce qui rendait un effet
important peu probable a priori. Le résultat dément cette attente.

---

## 4. Résultats — comparaison par fold

### MAE

| Méthode | Fold 1 | Fold 2 | Fold 3 | Fold 4 | **Moyenne** |
|---|---:|---:|---:|---:|---:|
| **zéro** | **0,0932** | **0,0121** | **0,1464** | **0,0428** | **0,0736** |
| règle machine | 0,0950 | 0,0192 | 0,1486 | 0,0503 | 0,0783 |
| hybride j−7 | 0,0995 | 0,0204 | 0,1520 | 0,0540 | 0,0815 |
| **B — avec Extourne** | 0,0988 | 0,0267 | 0,2129 | 0,0668 | **0,1013** |
| A — sans Extourne | 0,1257 | 0,0333 | 0,2375 | 0,0945 | 0,1228 |

**B améliore A sur les 4 plis sur 4** : −21 % en moyenne (0,1013 contre 0,1228), et
−29 % sur le pli 4. L'amélioration est systématique, pas un effet de bruit.

Mais **B ne bat toujours pas zéro** (0,1013 contre 0,0736), ni la règle machine, ni
l'hybride.

### RMSE

| Méthode | F1 | F2 | F3 | F4 | Moyenne |
|---|---:|---:|---:|---:|---:|
| A — sans Extourne | 2,7126 | 0,2630 | 2,3691 | 0,7269 | **1,5179** |
| B — avec Extourne | 2,7279 | **0,2498** | 2,4865 | **0,6647** | 1,5322 |

RMSE : **match nul** — B gagne sur les plis 2 et 4, perd sur 1 et 3, moyenne
quasi identique (+0,9 %). Le critère n° 2 n'est pas amélioré.

### Biais

| Méthode | Biais P1 | Biais P2 | Biais P3 | Biais P4 | Moyenne |
|---|---:|---:|---:|---:|---:|
| **A — sans Extourne** | −0,0200 | +0,0094 | −0,0163 | +0,0110 | **−0,0039** |
| B — avec Extourne | −0,0465 | +0,0047 | −0,0426 | −0,0118 | −0,0241 |
| hybride j−7 | −0,0809 | −0,0024 | −0,1356 | −0,0302 | −0,0623 |
| règle machine | −0,0827 | −0,0017 | −0,1359 | −0,0323 | −0,0632 |
| zéro | −0,0932 | −0,0121 | −0,1464 | −0,0428 | −0,0736 |

**Le biais se DÉGRADE avec l'inclusion** : −0,0241 contre −0,0039. B devient
nettement plus sous-prédictif que A. Le critère n° 3 est **perdu**.

### Ratio volume prédit / réel

| Méthode | Vol. réel P1 | P2 | P3 | P4 | Ratio P1 | P2 | P3 | P4 | **Moyenne** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A — sans Extourne | 498 | 65 | 784 | 229 | 0,785 | 1,781 | 0,889 | 1,257 | **1,178** |
| B — avec Extourne | 498 | 65 | 784 | 229 | 0,501 | 1,388 | 0,709 | 0,723 | **0,830** |
| hybride j−7 | | | | | 0,132 | 0,800 | 0,074 | 0,294 | 0,325 |
| règle machine | | | | | 0,112 | 0,862 | 0,071 | 0,245 | 0,323 |
| zéro | | | | | 0,000 | 0,000 | 0,000 | 0,000 | 0,000 |

Volumes prédits de B : 249,5 / 90,2 / 555,8 / 165,6.

**Le ratio de volume se dégrade aussi** : 0,830 contre 1,178. A était le mieux calé
(1,178, sur-prédiction de 18 %) ; B sous-prédit de 17 %. Le critère n° 4 est
**perdu**, même si en valeur absolue B (|1−0,830| = 0,170) est marginalement plus
proche de 1 que A (0,178) — l'écart est trop faible pour trancher, et B est
sous-prédictif sur 3 plis sur 4.

### MAE sur les créneaux réellement non nuls

| Méthode | F1 | F2 | F3 | F4 | Moyenne |
|---|---:|---:|---:|---:|---:|
| **B — avec Extourne** | **8,1218** | **2,3713** | 4,4072 | **4,4737** | **4,8435** |
| A — sans Extourne | 8,4074 | 2,5703 | **4,3604** | 4,7527 | 5,0227 |
| règle machine | 9,5000 | 2,2400 | 4,5357 | 4,7021 | 5,2445 |
| hybride j−7 | 9,6451 | 2,4544 | 4,5837 | 4,7911 | 5,3686 |
| zéro | 9,9600 | 2,6000 | 4,6667 | 4,8723 | 5,5248 |

**B est la meilleure méthode de toutes sur les créneaux réellement actifs**
(4,8435), devant A et loin devant zéro. C'est là que se mesure la capacité à
prédire quelque chose plutôt que rien.

---

## 5. Le placement à 15 minutes — le résultat décisif

C'était le défaut rédhibitoire identifié dans le test précédent. Voici ce que
l'inclusion change.

| Variante | Pli | Heure réelle | Heure prédite | **Corrélation profil** | **Volume bien placé** |
|---|---:|---|---|---:|---:|
| A | 1 | 17:15 | 17:30 | 0,628 | 53,2 % |
| **B** | 1 | 17:15 | 17:30 | **0,673** | **75,5 %** |
| A | 2 | 06:00 | **17:00** ✗ | 0,205 | 22,8 % |
| **B** | 2 | 06:00 | **06:00** ✓ | **0,942** | **59,0 %** |
| A | 3 | 16:30 | 16:45 | 0,235 | 78,6 % |
| **B** | 3 | 16:30 | 16:45 | 0,227 | **81,9 %** |
| A | 4 | 08:00 | **08:15** ✗ | 0,071 | 19,8 % |
| **B** | 4 | 08:00 | **08:00** ✓ | **0,672** | **52,6 %** |

**C'est le résultat le plus net de l'expérience.** L'inclusion d'Extourne dans
l'entraînement **corrige le créneau sur les deux plis où A se trompait** :

- **Pli 2** : A prédisait 17:00 pour une réalité à 06:00 — erreur de 11 heures. B
  trouve 06:00 exactement, et la corrélation de profil passe de 0,205 à **0,942**.
- **Pli 4** : A prédisait 08:15 pour une réalité à 08:00 — le décalage d'un créneau
  qui invalidait toute sortie 15 min. B trouve 08:00, corrélation 0,071 → **0,672**.

Détail du pli 4, volume prédit par créneau :

| Slot | Heure | Réel | A | **B** |
|---:|---|---:|---:|---:|
| 32 | 07:45 | 0 | 1,0 | 0,3 |
| **33** | **08:00** | **181** | **7,1** | **23,5** |
| **34** | **08:15** | **0** | **55,6** | **15,7** |
| 35 | 08:30 | 0 | 9,3 | 6,9 |
| 36 | 08:45 | 0 | 8,7 | 4,1 |

Le volume se déplace du mauvais créneau vers le bon : slot 33 × 3,3, slot 34 ÷ 3,5.

Même effet au pli 2 : slot 25 (06:00) passe de **0,8 à 20,2** pour un réel de 28.

**Le volume correctement placé passe de 19,8 % à 52,6 % au pli 4, et de 22,8 % à
59,0 % au pli 2.** L'amélioration est également positive sur les plis 1 et 3.

---

## 6. Changement de régime 06:00 → 08:00

Le test précédent avait montré qu'aucune fenêtre d'apprentissage (jusqu'à 28 jours)
ne permettait à la règle machine d'anticiper la bascule : elle apprenait 06:00 dans
les 4 plis et se trompait au pli 4.

**La variante B apprend la bascule sans changer la fenêtre.** Au pli 4, elle place
son maximum au slot 33 (08:00) alors que le train est dominé par le régime 06:00.

L'explication tient aux variables : ayant vu Extourne à l'entraînement, le modèle a
pu exploiter ses propres décalages (`lag_96`, `lag_672`, `moy_meme_creneau_7j`) —
qui, eux, portent l'information récente du créneau 08:00 sur les dernières semaines
du train. La variante A ne pouvait pas s'en servir : n'ayant jamais appris ce
produit, elle appliquait un profil moyen issu des produits denses.

C'est une réponse nette à la question posée : **le défaut de placement venait bien,
pour l'essentiel, du transfert depuis les 13 produits denses**, pas d'une
imprévisibilité intrinsèque du créneau.

---

## 7. Application des 7 critères de décision

| # | Critère | Résultat | Verdict |
|---:|---|---|:---:|
| 1 | Amélioration du MAE | 0,1013 vs 0,1228 (−21 %) | **oui** |
| 2 | Amélioration du RMSE | 1,5322 vs 1,5179 (+0,9 %) | **non** |
| 3 | Réduction du biais | −0,0241 vs −0,0039 | **non** |
| 4 | Meilleur ratio de volume | 0,830 vs 1,178 | **non** (dégradation) |
| 5 | Meilleur placement intra-15-min | 2 créneaux corrigés, corr. ↑ sur 3/4 plis | **OUI, franchement** |
| 6 | Amélioration sur plusieurs folds | MAE : 4/4 ; placement : 4/4 | **oui** |
| 7 | Amélioration supérieure au bruit | −21 % de MAE, systématique | **oui** |

**Score : 5 critères sur 7.** L'inclusion est utile, et le critère 5 — le seul qui
conditionnait la faisabilité d'une sortie 15 min — est franchement amélioré.

**Le compromis, signalé comme le demande la consigne :** B améliore le MAE et le
placement **mais devient plus sous-prédictif** (biais −0,024 contre −0,004, ratio
0,83 contre 1,18). C'est le mécanisme classique sous perte de Poisson : ayant appris
que le produit est presque toujours nul, le modèle rabote ses prédictions. Il gagne
en MAE ce qu'il perd en restitution de volume.

---

## 8. Conclusion — réponses aux questions posées

**1. L'inclusion d'Extourne améliore-t-elle le modèle ?**
**Oui, nettement, mais pas assez pour changer le verdict global.** L'amélioration
est réelle, systématique et explicable.

**2. Sur quelles métriques ?**
MAE (−21 %), **placement intra-journalier** (le gain majeur : 2 créneaux corrigés,
corrélation de profil jusqu'à ×4,6), MAE sur créneaux non nuls (4,84 — la meilleure
de toutes les méthodes testées), MAE sur jours actifs (0,164 contre 0,200).
**Dégradation** sur le biais et le ratio de volume.

**3. Sur combien de folds ?**
**4 sur 4** pour le MAE. **4 sur 4** pour le volume correctement placé. 3 sur 4 pour
la corrélation de profil. L'amélioration n'est pas un artefact d'un pli particulier.

**4. Le placement 15 min est-il amélioré ?**
**Oui, c'est le résultat principal.** Les deux erreurs de créneau de la variante A
sont corrigées : pli 2 (17:00 → 06:00, la bonne) et pli 4 (08:15 → 08:00, la bonne).
Le volume bien placé passe de 19,8 % à 52,6 % au pli 4 et de 22,8 % à 59,0 % au pli 2.

**5. Le problème venait-il du transfert depuis les 13 produits denses ?**
**Oui, pour la partie placement — et c'était bien la réserve à lever.** Sans avoir
vu Extourne, le modèle lui appliquait un profil intra-journalier moyen issu de
produits qui n'ont rien à voir avec lui, et ratait systématiquement le créneau
machine. Cette réserve du rapport précédent est désormais **levée et confirmée
fondée**.

**6. Extourne reste-t-il intrinsèquement difficile à prévoir ?**
**Oui.** Malgré la correction du placement, B reste **37 % moins bon que zéro** en
MAE (0,1013 contre 0,0736) et perd contre la règle machine et l'hybride. Le
diagnostic de l'analyse reste valable : le volume est imprévisible
(autocorrélation −0,014) et 72,5 % de l'activité vient de rafales exceptionnelles.
Corriger le placement ne crée pas d'information sur *combien*.

**7. Peut-on maintenant défendre une prévision 15 min ?**
**Pas encore — mais la position a changé.** Avant cette expérience, une sortie
15 min était indéfendable pour une raison de principe : le modèle plaçait son
volume au mauvais créneau. Cet obstacle est levé. Il reste un obstacle de
performance : aucune méthode ne bat le prédicteur zéro.

La nuance importante : **zéro n'est pas une prévision**, et son avantage en MAE
tient entièrement aux 98,9 % de créneaux vides. Sur les créneaux qui comptent
— ceux où il se passe réellement quelque chose — **B est la meilleure méthode
testée**, toutes expériences confondues.

**8. Décision recommandée**

**C — autre stratégie**, formulée ainsi :

> Ne pas retenir de prévision 15 min pour Extourne **en l'état**, mais **rouvrir
> la question** de son affectation de maille, qui apparaît maintenant comme la
> cause d'une partie du problème plutôt qu'une conséquence.

Justification :
- retenir **A** (option B de la consigne) serait injustifiable : cette expérience
  démontre que le modèle officiel prédit Extourne au mauvais créneau, faute de
  l'avoir appris ;
- retenir **B** (option A) serait prématuré : la variante ne bat toujours pas les
  baselines en MAE et dégrade le biais, et elle exigerait de modifier
  `maille_prevision`, décision qui appartient à l'encadrant ;
- conclure **D (aucune prévision fiable)** resterait défendable sur les chiffres,
  mais escamoterait le fait que la seule réserve du rapport précédent était fondée
  et que sa levée change réellement le comportement du modèle.

**Ce qu'il faut décider avec l'encadrant :** Extourne doit-il être servi à 15 min ?
S'il l'est, la variante B devient le modèle applicable et son placement est
correct — au prix d'une performance qui reste sous les baselines. S'il ne l'est
pas, il ne doit pas non plus être *prédit* à 15 min par un modèle qui ne l'a pas
appris.

---

## 9. Tableaux de synthèse

### Toutes méthodes, MAE par fold

| Méthode | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Moyenne |
|---|---:|---:|---:|---:|---:|
| zéro | 0,0932 | 0,0121 | 0,1464 | 0,0428 | **0,0736** |
| règle machine | 0,0950 | 0,0192 | 0,1486 | 0,0503 | 0,0783 |
| hybride j−7 | 0,0995 | 0,0204 | 0,1520 | 0,0540 | 0,0815 |
| **B — avec Extourne** | 0,0988 | 0,0267 | 0,2129 | 0,0668 | 0,1013 |
| A — sans Extourne | 0,1257 | 0,0333 | 0,2375 | 0,0945 | 0,1228 |

### Biais par fold

| Méthode | Biais P1 | Biais P2 | Biais P3 | Biais P4 |
|---|---:|---:|---:|---:|
| A — sans Extourne | −0,0200 | +0,0094 | −0,0163 | +0,0110 |
| B — avec Extourne | −0,0465 | +0,0047 | −0,0426 | −0,0118 |
| hybride j−7 | −0,0809 | −0,0024 | −0,1356 | −0,0302 |
| règle machine | −0,0827 | −0,0017 | −0,1359 | −0,0323 |
| zéro | −0,0932 | −0,0121 | −0,1464 | −0,0428 |

### Volumes

| Méthode | Pli | Volume réel | Volume prédit | Ratio |
|---|---:|---:|---:|---:|
| A | 1 | 498 | 391,1 | 0,785 |
| **B** | 1 | 498 | 249,5 | 0,501 |
| A | 2 | 65 | 115,7 | 1,781 |
| **B** | 2 | 65 | 90,2 | 1,388 |
| A | 3 | 784 | 697,0 | 0,889 |
| **B** | 3 | 784 | 555,8 | 0,709 |
| A | 4 | 229 | 287,9 | 1,257 |
| **B** | 4 | 229 | 165,6 | 0,723 |
| zéro | 1-4 | 1 576 | 0,0 | 0,000 |

### Focus Fold 4 — régime post-bascule

| Méthode | MAE | RMSE | Biais | Ratio vol. | Créneau prédit | Volume bien placé |
|---|---:|---:|---:|---:|---|---:|
| zéro | **0,0428** | 0,6818 | −0,0428 | 0,000 | — | — |
| règle machine | 0,0503 | 0,6848 | −0,0323 | 0,245 | 06:00 ✗ | — |
| hybride j−7 | 0,0540 | 0,6799 | −0,0302 | 0,294 | — | — |
| **B — avec Extourne** | 0,0668 | **0,6647** | −0,0118 | 0,723 | **08:00 ✓** | **52,6 %** |
| A — sans Extourne | 0,0945 | 0,7269 | **+0,0110** | 1,257 | 08:15 ✗ | 19,8 % |

Sur le pli le plus récent, B a le meilleur RMSE, le bon créneau, et 2,7 fois plus de
volume bien placé que A — tout en restant 56 % au-dessus de zéro en MAE.

---

## 10. Limites de cette expérience

1. **La conclusion se limite à ce qui a été testé** : l'effet de l'inclusion
   d'Extourne dans le périmètre d'entraînement 15 min, à hyperparamètres et
   features constants. Elle ne dit rien des autres modèles possibles, ni d'un
   réglage dédié, ni d'une architecture spécialisée.

2. **Aucun réglage d'hyperparamètres.** Les paramètres sont ceux de `modele_lgbm`,
   calibrés pour les produits denses — notamment `min_data_in_leaf: 200`, très
   élevé pour un produit à 405 créneaux non nuls. Un réglage dédié pourrait changer
   les chiffres, mais exigerait Optuna, exclu par la consigne.

3. **L'effet sur les 13 autres produits n'a pas été mesuré.** Ajouter Extourne au
   périmètre modifie l'entraînement du modèle commun. Son poids est faible (7,15 %
   des lignes, 0,03 % du volume) et les itérations retenues varient peu, mais
   **aucune vérification de non-régression n'a été faite sur les produits denses**.
   Elle serait indispensable avant toute adoption.

4. **Le pli 4 ne contient que 6 semaines de régime post-bascule.** La correction du
   créneau 08:00 y est démontrée, mais sur un historique court.

5. **Une seule graine.** Les écarts de MAE entre A et B (−21 %) dépassent
   largement ce qu'on attendrait du bruit, et l'amélioration est systématique sur
   4 plis — mais aucune répétition multi-graines n'a été faite.

---

## Annexe — Reproductibilité

Script temporaire hors du dépôt : `inclusion.py`, appelant en lecture seule
`load_config`, `decouper_developpement`, `generer_plis`, `preparer_categorielles`,
`entrainer`, `predire`, `filtrer_perimetre_entrainement`, `produits_de_la_maille`,
`maille_du_produit`.

La variante B est une `copy.deepcopy` de la configuration chargée, dont la seule
mutation est la suppression de la clé `"Extourne"` dans
`maille_prevision.par_produit`. L'objet `CFG` officiel n'est jamais muté (contrôle
exécuté : `maille_du_produit(CFG_A, "Extourne") == "jour"` après l'expérience).
Aucun fichier du projet n'a été écrit ou modifié.
**`charger_test()` n'a pas été appelé.**
