# Test — « Paiement Vignette » : phase TESTER → DÉCIDER

**Phase TESTER uniquement, suivie d'une décision.** Aucun fichier officiel modifié :
`config.yaml`, features, plis, modèles et code du projet sont inchangés. `charger_test()`
n'est appelé nulle part ; le jeu de test scellé n'a jamais été ouvert. Tout passe par
`decouper_developpement()`. Les scripts d'expérience sont temporaires et hors du dépôt.

Fait suite à [analyse_paiement_vignette.md](reports/analyse_paiement_vignette.md)
(phase COMPRENDRE → ANALYSER).

---

## 1. Objectif

Déterminer expérimentalement s'il existe une stratégie **suffisamment utile** pour servir
Paiement Vignette, et à quelle maille — ou établir honnêtement qu'il n'y en a pas.

Le juge principal est le **pli 2**, seul pli qui teste réellement la question opérationnelle :
*prévoir une campagne à partir d'un historique qui n'en contient qu'une autre.*

---

## 2. Protocole

### 2.1 Pré-enregistrement

Les définitions de B0/B1/B2, la règle de sélection et le déclencheur du LGBM ont été
**écrits et figés avant toute évaluation**, dans un fichier de pré-enregistrement séparé.
Aucune règle n'a été modifiée après avoir vu un score de validation. C'est le garde-fou
principal contre la sur-sélection, indispensable ici puisqu'un seul pli est informatif.

**Règle de sélection (fixée a priori)** — une méthode est retenue si, **sur le pli 2** :

- **(a)** elle bat B0 sur le MAE journalier, **et**
- **(b)** son erreur relative sur le volume total de campagne est **< 50 %**.

Le critère (b) est le garde-fou explicitement demandé : il empêche qu'une méthode gagne en
prédisant presque toujours zéro. Une méthode qui satisfait (a) sans (b) obtient un bon MAE
en s'abstenant, ce qui n'a aucune valeur opérationnelle.

**Déclencheur LGBM jour (fixé a priori)** : le LGBM n'est lancé **que si** au moins une de
B1/B2 satisfait (a) **et** (b). Sinon, il n'a pas de justification expérimentale.

### 2.2 Données vérifiées avant expérience

| Vérification | Résultat |
|---|---|
| Source | `features_15min.parquet` → `decouper_developpement()` |
| Bornes du développement | 2025-01-15 → 2026-05-17 |
| `date_debut_test` | 2026-05-18 — **jamais touchée** (assertion dans le code) |
| Lignes 15 min du produit | 46 641 |
| Volume total | **305** (identique à la maille jour — contrôle de cohérence passé) |
| Grille journalière | 488 jours, réindexée sans trou |
| Jours actifs | 72 |

Les `NaN` de `nb_transactions` (dtype `Int64`) sont traités en 0, comme en phase ANALYSER.

### 2.3 Plis officiels (issus de `generer_plis`, non modifiés)

| Pli | Train | Vol. train | Validation | Vol. val | Jours actifs val | Statut |
|---|---|---|---|---|---|---|
| 1 | 2025-01-15 → 2025-10-05 | 49 | 2025-10-06 → 2025-11-30 | **0** | 0 | exclu (vide) |
| **2** | 2025-01-15 → 2025-11-30 | **49** | 2025-12-01 → 2026-01-25 | **138** | 28 | **JUGE PRINCIPAL** |
| 3 | 2025-01-15 → 2026-01-25 | 187 | 2026-01-26 → 2026-03-22 | 105 | 14 | continuation, à part |
| 4 | 2025-01-15 → 2026-03-22 | 292 | 2026-03-23 → 2026-05-17 | 13 | 10 | exclu (quasi vide) |

Le pli 2 demande de prévoir **138 transactions à partir d'un train qui en contient 49**.

---

## 3. Définition exacte de B0 / B1 / B2

### B0 — ZERO
`pred(t) = 0` pour tout t. Sert de **contrôle du piège métrique**, pas de solution.

### B1 — PROFIL HISTORIQUE
Construit **uniquement sur le train du pli**.

1. **Clé de profil = (mois, jour_du_mois).** Choix motivé par la structure identifiée en
   phase ANALYSER : échéance de type fin de mois, et non structure hebdomadaire.
2. `profil(m, d)` = **moyenne des y du train** sur les jours portant cette clé.
3. **Traitement des jours sans observation** : un jour du train sans activité compte
   comme **0**, pas comme manquant — c'est une observation d'absence, et l'ignorer
   gonflerait artificiellement le profil.
4. **Clé absente du train** (date jamais observée) → `profil = 0`.
5. `pred(t) = profil(mois(t), jour_du_mois(t))`.

**Aucun paramètre libre, aucun lissage, aucun seuil.** Aucune information de la fenêtre de
validation n'entre dans la construction.

### B2 — PROFIL RECALÉ
`pred(t) = B1(t) × facteur`, le facteur étant estimé **uniquement sur le passé disponible
à la date t**.

- `facteur = Σ(réel sur les k premiers jours de campagne observés) / Σ(B1 sur ces mêmes jours)`
- Les jours utilisés sont **strictement antérieurs à t** — prévision à horizon glissant.
- **k = 3** et **k = 7**, définis a priori (les deux horizons demandés).
- Si le dénominateur vaut 0 → `facteur = 1` (non identifiable).
- Facteur borné à [0,1 ; 20] pour éviter une division instable. Borne fixée a priori.
- Avant que k jours soient disponibles → `facteur = 1`.

### R-JANVIER (contrôle, non éligible à la sélection)
Profil B1 restreint aux jours de janvier, 0 ailleurs. Sert à répondre à la question 5 de
l'étape 4.

---

## 4. Résultats — PLI 2 (juge principal)

Train 2025-01-15 → 2025-11-30 (49 transactions) · Validation 2025-12-01 → 2026-01-25
(138 transactions, 28 jours actifs)

| Méthode | MAE | RMSE | Biais | Vol. réel | Vol. prédit | Ratio vol. | Err. abs. vol. | **Err. rel. vol.** | Pic réel | Pic prédit | Écart pic |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **B0 (zéro)** | 2,464 | 4,803 | −2,464 | 138 | **0** | 0,000 | 138 | **100,0 %** | 2026-01-20 | — | — |
| **B1 (profil)** | **2,054** | 4,121 | −2,054 | 138 | **23** | **0,167** | 115 | **83,3 %** | 2026-01-20 | 2026-01-15 | **5 j** |
| **B2-3 (k=3)** | 2,054 | 4,121 | −2,054 | 138 | 23 | 0,167 | 115 | 83,3 % | 2026-01-20 | 2026-01-15 | 5 j |
| **B2-7 (k=7)** | 2,054 | 4,121 | −2,054 | 138 | 23 | 0,167 | 115 | 83,3 % | 2026-01-20 | 2026-01-15 | 5 j |
| R-janvier | 2,054 | 4,121 | −2,054 | 138 | 23 | 0,167 | 115 | 83,3 % | 2026-01-20 | 2026-01-15 | 5 j |

### 4.1 Application de la règle de sélection pré-enregistrée

| Méthode | (a) MAE < 2,464 | (b) err. rel. vol. < 50 % | Qualifiée |
|---|---|---|---|
| B1 | ✅ 2,054 | ❌ **83,3 %** | **NON** |
| B2-3 | ✅ 2,054 | ❌ 83,3 % | **NON** |
| B2-7 | ✅ 2,054 | ❌ 83,3 % | **NON** |

> **AUCUNE MÉTHODE QUALIFIÉE.**
> **Déclencheur LGBM jour : NON — pas de justification expérimentale.**

Conformément au protocole (étape 5 de la consigne), **le LGBM jour n'a pas été lancé.**

### 4.2 Lecture — le gain de MAE est un artefact d'abstention

B1 améliore le MAE de 16,7 % par rapport à B0 (2,054 vs 2,464). **Ce gain n'a aucune valeur
opérationnelle**, et le critère (b) le démontre : B1 prédit **23 transactions sur 138
réelles**, soit **16,7 % du volume**. Le biais est de −2,054 par jour, presque aussi négatif
que celui de B0 (−2,464).

Autrement dit : **B1 bat B0 en étant un peu moins nul que B0.** Elle ne prévoit pas la
campagne, elle en esquisse 1/6ᵉ. C'est précisément le scénario contre lequel le critère (b)
a été pré-enregistré.

### 4.3 Le résultat le plus important : B1 ne voit pas décembre

La série de validation détaillée est sans ambiguïté :

| Date | Réel | B1 | | Date | Réel | B1 |
|---|---|---|---|---|---|---|
| 2025-12-17 | 1 | **0** | | 2026-01-13 | 5 | **0** |
| 2025-12-18 | 2 | **0** | | 2026-01-14 | 5 | **0** |
| 2025-12-19 | 1 | **0** | | 2026-01-15 | 6 | 4 |
| 2025-12-22 | 1 | **0** | | 2026-01-16 | 7 | 2 |
| 2025-12-24 | 1 | **0** | | 2026-01-17 | 6 | 3 |
| 2025-12-29 | 2 | **0** | | 2026-01-18 | 2 | 1 |
| 2025-12-30 | 2 | **0** | | 2026-01-19 | 5 | 1 |
| 2025-12-31 | 2 | **0** | | **2026-01-20** | **18** | **0** |
| 2026-01-01 | 2 | **0** | | 2026-01-21 | 17 | 3 |
| 2026-01-05 | 6 | **0** | | 2026-01-22 | 9 | 4 |
| 2026-01-07 | 2 | **0** | | 2026-01-23 | 16 | 3 |
| 2026-01-09 | 2 | **0** | | 2026-01-24 | 4 | 1 |
| 2026-01-10 | 3 | **0** | | 2026-01-25 | 2 | 1 |
| 2026-01-11 | 3 | **0** | | | | |
| 2026-01-12 | 6 | **0** | | | | |

**B1 prédit 0 sur toute la période du 1ᵉʳ décembre au 14 janvier.** Cause directe : le train
du pli 2 ne contient que C1, active **du 15 janvier au 3 février 2025**. Aucune activité de
décembre ni de début janvier n'existe dans le train, donc aucune clé (12, j) ni (1, 1..14)
n'a de valeur positive.

Or la campagne C2 **démarre le 17 décembre**. Le modèle rate donc **46 transactions
(33,3 % du volume de validation) avant même que son profil ne devienne non nul**.

Ce n'est pas un défaut de réglage de B1. C'est la conséquence directe du fait que les deux
campagnes n'ont pas les mêmes dates de début — décalage de 29 jours établi en phase
ANALYSER. **Une règle calendaire apprise sur C1 est structurellement incapable d'anticiper
C2.**

### 4.4 Le pic est manqué

Le pic réel (2026-01-20, 18 transactions) reçoit une prédiction de **0**. B1 place son pic
le 2026-01-15, soit **5 jours d'écart**. Les trois plus grosses erreurs (18, 14, 13) sont
concentrées sur les 20, 21 et 23 janvier — le cœur de la campagne.

---

## 5. Résultats — PLI 3 (présenté séparément)

> **Pli 3 = continuation de campagne, pas véritable test d'une nouvelle campagne.**
> Son train (jusqu'au 2026-01-25) contient déjà le début de la campagne C2 qu'il valide.
> Ces chiffres ne sont **pas** moyennés avec ceux du pli 2 et **ne fondent pas la décision**.

Train 2025-01-15 → 2026-01-25 (187 transactions) · Validation 2026-01-26 → 2026-03-22
(105 transactions, 14 jours actifs)

| Méthode | MAE | RMSE | Biais | Vol. prédit / 105 | Ratio vol. | Err. rel. vol. | Écart pic |
|---|---|---|---|---|---|---|---|
| B0 (zéro) | 1,875 | 5,482 | −1,875 | 0 | 0,000 | 100,0 % | — |
| **B1 (profil)** | **1,518** | 4,219 | −1,482 | 22 | 0,210 | 79,0 % | **0 j** |
| **B2-3 (k=3)** | **4,768** | **17,022** | **+3,339** | **292** | **2,781** | **178,1 %** | 0 j |
| B2-7 (k=7) | 1,645 | 4,287 | −1,355 | 29,1 | 0,277 | 72,3 % | 0 j |
| R-janvier | 1,518 | 4,219 | −1,518 | 20 | 0,190 | 81,0 % | 0 j |

Deux enseignements, malgré le statut secondaire de ce pli :

**Le pic est trouvé (écart 0 j)** — mais uniquement parce que le train contient déjà
janvier 2026, donc la clé (1, 31) avec sa valeur réelle. C'est de la **restitution**, pas de
la prévision. Cela illustre exactement pourquoi le pli 3 ne peut pas juger.

**B2-3 explose** : MAE ×2,5 par rapport à B0, RMSE de 17,0, volume surestimé de 178 %. Le
recalage sur 3 jours a capté un facteur de niveau aberrant et l'a propagé. C'est une
démonstration nette de l'**instabilité du recalage court** sur un produit à événements
unitaires — et une raison supplémentaire de ne pas le retenir.

---

## 6. Comparaison des méthodes

| | Pli 2 (juge) | Pli 3 (indicatif) | Verdict |
|---|---|---|---|
| **B0** | MAE 2,464 · 0 % du volume | MAE 1,875 · 0 % | Référence. Ne prévoit rien. |
| **B1** | MAE 2,054 · **16,7 % du volume** | MAE 1,518 · 21 % | Bat B0 sur le MAE **par abstention**. Échoue au critère (b). |
| **B2-3** | ≡ B1 (recalage impossible) | **MAE 4,768, +178 % de volume** | Instable. À écarter. |
| **B2-7** | ≡ B1 (recalage impossible) | MAE 1,645 · 27,7 % | Inopérant au pli 2, marginal au pli 3. |
| **R-janvier** | ≡ B1 | MAE 1,518 · 19 % | Aucun apport. |

**Aucune méthode ne domine, et aucune n'atteint le seuil d'utilité pré-enregistré.**

---

## 7. Analyse des erreurs de volume

C'est le cœur du diagnostic, et il est plus sévère que le MAE ne le laisse paraître.

| Méthode | Volume réel | Volume prédit | Manque |
|---|---|---|---|
| B0 | 138 | 0 | **−138 (−100 %)** |
| B1 / B2-3 / B2-7 | 138 | 23 | **−115 (−83,3 %)** |

**Réponse à Q1 de l'étape 4 — B1 sous-estime-t-elle massivement C2 ?**
**Oui, d'un facteur 6,0.** Le volume réel (138) est six fois le volume prédit (23). La
cause est identifiée et quantifiée : le train ne contient que C1 (49 transactions au total,
dont 44 en campagne), alors que la fenêtre validée en porte 138. Le profil ne peut pas
inventer un niveau qu'il n'a jamais observé.

**Réponse à Q2 — B2 corrige-t-elle ce problème sans information future ?**
**Non. Et l'échec est structurel, pas accidentel.** Vérification menée explicitement :

| k | Fenêtre de recalage | Σ B1 (dénominateur) | Σ réel | Facteur applicable |
|---|---|---|---|---|
| 3 | 2025-12-01 → 12-03 | **0,0** | 0,0 | non identifiable → 1 |
| 7 | 2025-12-01 → 12-07 | **0,0** | 0,0 | non identifiable → 1 |

Le dénominateur du recalage est **nul**, car B1 prédit 0 sur tout décembre (§4.3). Le
facteur retombe donc à 1 par la règle pré-enregistrée, et **B2 devient identique à B1**.
Ce n'est pas un défaut d'implémentation : c'est vérifié.

Contre-test complémentaire (diagnostic, non pré-enregistré) : même en recalant sur les
**7 premiers jours réellement actifs** (2025-12-17 → 2025-12-30, 10 transactions réelles),
la somme de B1 sur ces jours reste **0,0**. Aucun recalage n'est possible tant que la
campagne n'a pas atteint le 15 janvier, date à laquelle **33,3 % du volume est déjà passé**.

**Réponse à Q3 — le recalage améliore-t-il simultanément MAE, biais et volume ?**
**Non.** Au pli 2 il n'a aucun effet (identique à B1). Au pli 3, B2-3 dégrade
**simultanément** les trois : MAE 1,518 → 4,768, biais −1,482 → **+3,339**, volume ×2,78.
B2-7 améliore marginalement le volume (79 % → 72 % d'erreur) en dégradant le MAE
(1,518 → 1,645). **Aucun réglage n'améliore les trois ensemble.**

---

## 8. Analyse du pic et de la campagne

| | Pli 2 | Pli 3 |
|---|---|---|
| Pic réel | 2026-01-20 (18) | 2026-01-31 (26) |
| Pic prédit B1 | 2026-01-15 (4) | 2026-01-31 |
| Écart | **5 jours** | 0 jour |
| Statut | prévision réelle | **restitution** (clé dans le train) |

**Couverture temporelle de la campagne au pli 2** : B1 prédit une valeur positive sur
**10 jours sur 56**, alors que 28 jours sont réellement actifs. Elle couvre donc **36 % des
jours de campagne**, et rate intégralement la phase de démarrage (17 décembre → 14 janvier).

**Réponse à Q4 — les performances dépendent-elles de un ou deux jours ?**
Les **2 pires jours portent 27,8 %** de l'erreur absolue totale de B1 (contre 25,4 % pour
B0). Les 3 plus grosses erreurs (18, 14, 13 le 20, 21 et 23 janvier) concentrent une part
majeure du problème. Avec 28 jours actifs, **la performance est effectivement gouvernée par
une poignée de jours** — donc non robuste : un déplacement de deux jours du pic changerait
substantiellement tous les chiffres.

**Réponse à Q5 — une règle « janvier » serait-elle meilleure ou pire ?**
**Strictement identique au pli 2** (MAE 2,054, volume 23, mêmes prédictions). La raison est
instructive : le train du pli 2 **ne contient de toute façon d'activité qu'en janvier**, donc
restreindre le profil à janvier ne retire rien. Au pli 3, R-janvier est très légèrement pire
que B1 sur le volume (19 % vs 21 % de couverture). **La règle « janvier » n'apporte rien —
et elle hérite du même défaut fatal : elle ne peut pas prévoir décembre.**

---

## 9. Contrôle anti-fuite

**Réponse à Q6 — les méthodes mémorisent-elles simplement le calendrier ?**
**Oui, et c'est mesuré.** Sur le pli 2 :

| Contrôle | Valeur |
|---|---|
| Clés (mois, jour) présentes dans le train | 320 |
| dont avec y > 0 | **20** |
| Jours de validation dont la clé existe dans le train | 11 / 56 |
| Jours de validation dont la clé a y > 0 dans le train | **10 / 56** |

**Chaque valeur non nulle du profil repose sur exactement UNE observation** — l'historique
ne contient qu'une seule occurrence de chaque couple (mois, jour). B1 n'estime donc pas une
moyenne : elle **recopie la valeur de 2025**. Le « profil moyen » est un abus de langage ;
c'est une table de correspondance à un seul exemplaire.

C'est la confirmation expérimentale du risque de mémorisation documenté en phase ANALYSER
(§13 du rapport précédent) : les variables `mois`, `jour_du_mois`, `jours_avant_fin_mois`
sont licites — connues à l'avance, donc non fuitées — mais avec une seule campagne dans le
train, elles fonctionnent comme des **identifiants**, pas comme des motifs généralisables.
**Un LGBM jour aurait exactement le même problème, avec plus de capacité pour le masquer.**
C'est une raison de fond, en plus du déclencheur non satisfait, de ne pas le lancer.

**Contrôles de non-fuite effectués :**

| Contrôle | Résultat |
|---|---|
| `charger_test()` appelé | **jamais** |
| Assertion `dev.date.max() < date_debut_test` | **passée** (max 2026-05-17 < 2026-05-18) |
| Profils construits sur le train uniquement | ✅ vérifié par construction |
| Recalage B2 utilisant des dates < t uniquement | ✅ (`val_idx[:i]`, strictement antérieur) |
| Cohérence des volumes 15 min / jour | ✅ 305 = 305 |
| Paramètre ajusté après lecture des résultats | **aucun** (pré-enregistrement) |

---

## 10. Décision finale

> ## **E — Produit non prévisible de manière suffisamment fiable**
> ### assortie de **F — besoin d'information métier avant toute nouvelle tentative**

**Fondée principalement sur le pli 2**, conformément au protocole.

**Justification quantitative :**

1. **Aucune méthode ne satisfait la règle de sélection pré-enregistrée.** B1, B2-3 et B2-7
   passent le critère (a) mais échouent toutes le critère (b) avec une erreur de volume de
   **83,3 %**, très au-delà du seuil de 50 %.
2. **Le gain de MAE est un artefact d'abstention.** B1 prédit **23 transactions sur 138**
   (16,7 % du volume). Elle bat B0 en étant marginalement moins nulle que lui — exactement
   le scénario que le critère (b) devait écarter.
3. **La règle calendaire est structurellement inapte.** B1 prédit 0 du 1ᵉʳ décembre au
   14 janvier et rate 33,3 % du volume avant même de s'activer, parce que C1 et C2 ne
   commencent pas au même moment (décalage de 29 jours).
4. **Le recalage ne peut pas fonctionner.** Le dénominateur est nul en décembre :
   B2 ≡ B1 au pli 2, et au pli 3 le recalage court dégrade MAE, biais et volume simultanément.
5. **Le LGBM jour n'a pas de justification expérimentale.** Le déclencheur pré-enregistré
   n'est pas satisfait ; et le contrôle §9 montre que chaque valeur calendaire repose sur
   une observation unique — un LGBM mémoriserait, avec plus de capacité pour le dissimuler.

**Conclusion, formulée sans détour :**

> **Paiement Vignette ne dispose pas actuellement de suffisamment d'information historique
> pour produire une prévision fiable.**

Aucune solution n'est forcée. Le produit doit rester **hors du modèle 15 min** (cohérent
avec sa maille `jour` déjà déclarée dans `decision_produits.csv`), et **aucune baseline
calendaire n'est recommandée pour le servir en l'état**.

**Ce que ce test a établi, et qui a de la valeur :** l'obstacle n'est ni l'algorithme, ni la
maille, ni les variables. C'est que **la seule campagne disponible pour apprendre ne
ressemble pas à celle qu'il faut prévoir** — ni en dates (29 jours d'écart), ni en niveau
(facteur 6). Aucun modèle ne franchit cet écart avec un échantillon de taille 1.

---

## 11. Limites

1. **Un seul pli informatif.** La décision repose sur le pli 2, soit 56 jours et
   138 transactions. Elle est cohérente et étayée, mais ne s'appuie pas sur une réplication.
2. **Résultat gouverné par peu de jours** : les 2 pires jours portent 27,8 % de l'erreur.
3. **C1 possiblement tronquée.** Le développement commence le 2025-01-15, qui est aussi la
   première transaction du produit. Si l'historique est tronqué, C1 est incomplète et le
   facteur 6 est surestimé — mais cela ne change pas la décision, car un train tronqué reste
   inutilisable en l'état.
4. **B1 par (mois, jour_du_mois)** est un choix de conception. Un profil par position
   relative à une échéance serait probablement meilleur — mais l'échéance n'est pas
   disponible (§12). Ce choix a été fixé a priori et non optimisé.
5. **Le pli 3 n'est pas une validation.** Ses bons chiffres sur le pic sont de la
   restitution, et sont présentés uniquement à titre indicatif.
6. **Aucune borne d'incertitude** n'est fournie : avec une seule campagne d'apprentissage,
   elle ne serait pas estimable.

---

## 12. Information métier manquante

Réponse à l'étape 8 — l'information changerait-elle la décision ?

| Information | Changerait la décision ? | Pourquoi |
|---|---|---|
| **1. Date limite officielle de paiement de la vignette** | **OUI — la plus importante** | Voir ci-dessous |
| 2. Dates officielles de début/fin de campagne | **Oui, partiellement** | Résoudrait le décalage de 29 jours qui fait échouer B1 en décembre, et permettrait de savoir *quand* recaler. Ne résout pas le niveau. |
| 3. Historique avant janvier 2025 | **Oui, à terme** | Seul levier attaquant la cause racine (n = 1). Trois campagnes de plus rendraient le niveau estimable. Mais ne peut pas être obtenu par analyse. |
| 4. Confirmation du statut du 2025-01-15 | **Non, mais qualifie le diagnostic** | Question fermée, immédiatement posable. Détermine si C1 est comparable à C2, donc si le facteur 6 est réel ou un artefact de troncature. |

### L'information la plus importante, et pourquoi

**La date limite officielle de paiement de la vignette (historique et à venir).**

Ce test a identifié le mécanisme précis de l'échec, et cette information l'attaque
directement. B1 échoue parce qu'elle repère la campagne par sa **position calendaire
absolue** (mois, jour du mois) — position qui a bougé de 29 jours entre C1 et C2. Une date
limite officielle permettrait de repérer la campagne par sa **position relative à
l'échéance** : la variable deviendrait `jours_avant_echeance`.

C'est un changement de nature, pas de degré :

- Avec `(mois, jour_du_mois)`, l'information « la campagne accélère en fin de course » est
  **inapprenable** dès que les dates bougent — c'est ce que montre §4.3.
- Avec `jours_avant_echeance`, C1 et C2 deviennent **alignables** et donc **agrégeables**.
  Deux campagnes désalignées ne fournissent presque rien ; deux campagnes alignées sur une
  échéance commune fournissent un profil moyen exploitable, et le contrôle §9 (chaque clé
  vue une seule fois) s'améliorerait mécaniquement.

**En second rang, et complémentaire** : l'historique antérieur à 2025. C'est le seul levier
qui traite la cause racine — un échantillon de taille 1. Mais il ne peut être obtenu que
s'il existe ; la date limite officielle, elle, est une donnée publique.

**À poser immédiatement, car c'est une question fermée** : le 2025-01-15 marque-t-il le
lancement du produit chez MyWafacash, ou une troncature de l'historique disponible ?

---

## 13. Recommandation pour la suite

1. **Ne pas intégrer Paiement Vignette au modèle 15 min.** Confirmé expérimentalement :
   MASE d'un prédicteur nul = **0,542 au pli 2** et **0,653 au pli 3** (calculé à titre
   documentaire, étape 6). Un modèle 15 min afficherait un MASE < 1 sans prévoir quoi que
   ce soit. **Ce chiffre n'est pas une performance : c'est la mesure d'un piège métrique.**
2. **Ne pas lancer de LGBM jour** en l'état. Le déclencheur pré-enregistré n'est pas
   satisfait, et le contrôle anti-mémorisation (§9) montre que le résultat serait
   ininterprétable.
3. **Ne pas déployer B1 comme baseline calendaire.** Elle capterait 16,7 % du volume tout
   en affichant un MAE meilleur que zéro — combinaison trompeuse pour un utilisateur métier.
4. **Poser les deux questions du §12** : la date limite officielle de la vignette (levier
   principal), et le statut du 2025-01-15 (question fermée, immédiate).
5. **Rouvrir le dossier après la campagne de janvier 2027**, ou dès obtention d'un
   historique antérieur. Une **troisième** campagne ferait passer le problème de « une
   transition observée » à « deux » — c'est le premier moment où une variabilité
   inter-campagne devient estimable.
6. **Si la date limite officielle est obtenue**, le test minimal à relancer est précis et
   peu coûteux : reconstruire B1 sur la clé `jours_avant_echeance` au lieu de
   `(mois, jour_du_mois)`, et réappliquer **exactement la même règle de sélection
   pré-enregistrée** sur le pli 2. C'est une expérience unique, à un seul degré de liberté,
   directement comparable aux chiffres de ce rapport.

---

## 14. Vérifications finales

| Vérification demandée | Statut |
|---|---|
| Aucun fichier officiel modifié | ✅ scripts en répertoire temporaire hors dépôt |
| `config.yaml` inchangé | ✅ empreinte MD5 identique avant/après (`111d7fe4…`) |
| `charger_test()` jamais appelé | ✅ absent de tout script d'expérience |
| Jeu de test jamais utilisé | ✅ assertion `dev.date.max() (2026-05-17) < date_debut_test (2026-05-18)` |
| Features officielles non modifiées | ✅ lecture seule de `features_15min.parquet` |
| Plis officiels non modifiés | ✅ `generer_plis(config, …)` utilisé tel quel |
| Modèle existant non modifié | ✅ aucun entraînement lancé |
| Aucune information de validation utilisée pour prédire | ✅ profils sur train seul ; recalage B2 sur dates strictement < t |
| Aucun paramètre ajusté après lecture des résultats | ✅ règles pré-enregistrées avant exécution |

Les fichiers marqués `M` dans `git status` (`config.yaml`, `src/models/lightgbm_model.py`, …)
étaient déjà modifiés **avant le début de cette session** et n'ont pas été touchés ici —
vérifié par empreinte MD5 avant et après les expériences.

---

**Décision : E (produit non prévisible de manière suffisamment fiable) + F (information
métier requise).** Aucune solution forcée. Le blocage est un problème d'échantillon, pas de
modélisation, et il est levable — par la date limite officielle de la vignette, ou par une
campagne supplémentaire.
