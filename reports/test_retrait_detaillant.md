# TESTER — « Retrait Détaillant » (émission + réception)

**Phase TESTER. Aucun modèle d'apprentissage n'a été entraîné.**

Ni LightGBM, ni XGBoost, ni Optuna, ni Croston/SBA. Aucune expérience à 15 min ni à
l'heure. `config.yaml`, les variables, les plis et le modèle officiels sont inchangés.
`charger_test()` n'est jamais appelé : tout s'arrête au **2026-05-17**. Le travail a été
mené par deux scripts temporaires hors du dépôt (scratchpad de session), qui n'écrivent
que ce rapport.

Analyse préalable : [reports/analyse_retrait_detaillant.md](reports/analyse_retrait_detaillant.md).

---

## 1. Objectif

Déterminer si le faible signal **ouvré / week-end** identifié en phase ANALYSER apporte
une valeur prédictive réelle **hors échantillon**, à la maille jour.

La question n'est pas de trouver le meilleur modèle. Elle est :

> **Peut-on démontrer que *Retrait Détaillant* possède assez de structure prédictive au
> niveau jour pour justifier son maintien dans le périmètre de prévision ?**

---

## 2. Rappel du diagnostic ANALYSER

| Élément | Valeur |
|---|---|
| Identité émission / réception | **Identiques bit à bit** — 55 008 créneaux, 0 différence, écart max 0. Re-vérifié au début de ce test. |
| Série traitée | **Une seule** : `Retrait Détaillant`, 134 transactions en développement |
| Jours actifs | 85 / 502 (16,93 %) |
| Maille jour | Moyenne 0,267 ; médiane 0 ; max 7 ; 417 jours à zéro |
| Seul signal retenu | **Ouvré 20,4 % vs week-end 8,3 %** de jours actifs (Fisher p = 0,0009) |
| Lags | Aucun informatif ; `lag_1` et `lag_28` sont des artefacts de la rupture |
| Batch | Non — produit sparse |
| Classification | **H (trop rare / inévaluable)**, secondaire **E (changement de régime)** |

**Rupture de régime : 2025-11-01** (volume/jour ×5,1, densité ×4,6).

---

## 3. Protocole exact

| Paramètre | Valeur |
|---|---|
| Maille | **Jour uniquement** |
| Période | Développement, 2025-01-01 → **2026-05-17** |
| Plis | `generer_plis()`, **non modifiés** |
| **Plis juges** | **3 et 4** — jugés **séparément**, jamais moyennés avec 1 et 2 |
| Plis 1 et 2 | Calculés **à titre documentaire seulement** : ils traversent la rupture |
| Méthodes | B0, B1, B2 — aucune autre |
| Métriques | MAE, MASE (secondaire), déviance de Poisson, biais, ratio de volume, couverture |

### Contrôle de la rupture (§ 7 de la consigne)

| Pli | Entraînement | Validation | Position vs rupture 2025-11-01 | Statut |
|---:|---|---|---|---|
| 1 | 2025-01-01 → 2025-10-05 | 2025-10-06 → 2025-11-30 | **Train entièrement en ancien régime, validation à cheval** | Documentaire |
| 2 | 2025-01-01 → 2025-11-30 | 2025-12-01 → 2026-01-25 | Train dilué (1 mois de nouveau régime sur 11) | Documentaire |
| 3 | 2025-01-01 → 2026-01-25 | 2026-01-26 → 2026-03-22 | Validation entièrement en nouveau régime | **JUGE** |
| 4 | 2025-01-01 → 2026-03-22 | 2026-03-23 → 2026-05-17 | Validation entièrement en nouveau régime | **JUGE** |

Les deux régimes ne sont mélangés dans aucune interprétation ci-dessous.

---

## 4. Définition des trois baselines

| Code | Définition | Paramètres estimés sur |
|---|---|---|
| **B0 — Zéro** | `ŷ = 0` | aucun |
| **B1 — Moyenne train** | `ŷ = moyenne(y_train)`, constante | train du pli |
| **B2 — Ouvré/WE** | `ŷ = moyenne(y_train \| ouvré)` si le jour de validation est ouvré, sinon `moyenne(y_train \| week-end)` | train du pli |

Convention : « ouvré » = lundi–vendredi (`dayofweek < 5`), déduit de la date seule.

### Paramètres effectivement estimés

| Pli | µ(train) | **µ(ouvré)** | **µ(week-end)** | Écart | Ratio | n ouvré / n WE (train) |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 0,1007 | 0,1263 | 0,0375 | +0,0888 | 3,37 | 198 / 80 |
| 2 | 0,1407 | 0,1807 | 0,0417 | +0,1390 | 4,34 | 238 / 96 |
| **3** | 0,2077 | **0,2626** | **0,0714** | +0,1912 | 3,68 | 278 / 112 |
| **4** | 0,2377 | **0,3019** | **0,0781** | +0,2238 | 3,86 | 318 / 128 |

La montée de µ(train) de 0,10 à 0,24 entre les plis 1 et 4 est la signature de la
rupture : chaque pli ajoute du nouveau régime à un train à fenêtre extensible.

---

## 5. Vérification anti-leakage

Trois contrôles, exécutés et vérifiés par `assert` :

| Contrôle | Pli 1 | Pli 2 | **Pli 3** | **Pli 4** |
|---|---|---|---|---|
| Intersection des dates train ∩ validation | **0** | **0** | **0** | **0** |
| `max(date train) < min(date validation)` | ✅ | ✅ | ✅ | ✅ |
| Taille train / validation | 278 / 56 | 334 / 56 | 390 / 56 | 446 / 56 |

**Estimation de B1 et B2.** Les moyennes sont calculées par `tr.loc[...]` où `tr` est le
sous-ensemble strictement antérieur à la validation. Aucune ligne de validation n'entre
dans le calcul. Les effectifs du tableau du § 4 (278 + 112 = 390 = taille du train du
pli 3) le confirment arithmétiquement : ils excluent exactement les 56 jours de validation.

**Point de vigilance signalé en ANALYSER § 15 et respecté ici :** le profil ouvré/week-end
est **ré-estimé pli par pli**. Un profil estimé une fois sur tout le développement aurait
été une fuite, puisqu'avec 85 jours actifs seulement il aurait été largement déterminé
par les jours de validation eux-mêmes.

**Le test scellé n'est jamais touché** : `charger_test()` n'est pas importé, et le
filtrage `date <= 2026-05-17` est appliqué au chargement.

---

## 6. Résultats — pli 3 (JUGE)

Validation 2026-01-26 → 2026-03-22 · 56 jours · **17 jours actifs** · volume réel **25**

| Méthode | MAE | MASE | Déviance Poisson | Ratio volume | Biais | Couverture événements |
|---|---:|---:|---:|---:|---:|---:|
| **B0 Zero** | **0,4464** | **1,2665** | 20,22 *(artefact, § 12)* | **0,000** | −0,4464 | **0 / 17 = 0,0 %** |
| B1 Moyenne train | 0,5280 | 1,4980 | **1,4770** | 0,465 | −0,2387 | **0 / 17 = 0,0 %** |
| B2 Ouvré/WE | 0,5086 | 1,4430 | **1,3611** | 0,466 | −0,2385 | **0 / 17 = 0,0 %** |

Volume prédit : B0 = 0 ; B1 = 11,63 ; B2 = 11,65 (contre 25 réels).

## 7. Résultats — pli 4 (JUGE)

Validation 2026-03-23 → 2026-05-17 · 56 jours · **15 jours actifs** · volume réel **28**

| Méthode | MAE | MASE | Déviance Poisson | Ratio volume | Biais | Couverture événements |
|---|---:|---:|---:|---:|---:|---:|
| **B0 Zero** | **0,5000** | **1,2836** | 22,90 *(artefact, § 12)* | **0,000** | −0,5000 | **0 / 15 = 0,0 %** |
| B1 Moyenne train | 0,6103 | 1,5669 | **1,7826** | 0,475 | −0,2623 | **0 / 15 = 0,0 %** |
| B2 Ouvré/WE | 0,6082 | 1,5614 | **1,8337** | 0,476 | −0,2620 | **0 / 15 = 0,0 %** |

Volume prédit : B0 = 0 ; B1 = 13,31 ; B2 = 13,33 (contre 28 réels).

> **Renversement.** Au pli 3, B2 bat B1 en déviance (1,361 < 1,477). Au pli 4, **B2 perd
> contre B1** (1,834 > 1,783). Le classement des deux méthodes informatives s'inverse
> d'un pli juge à l'autre.

### Plis 1 et 2 — documentaires uniquement

Rappel : ils traversent la rupture et **n'entrent pas dans le verdict**.

| Méthode | Pli | MAE | MASE | Déviance | Ratio volume | Biais | Couverture |
|---|---:|---:|---:|---:|---:|---:|---:|
| B0 Zero | 1 | 0,3393 | 1,7027 | 15,19 *(artefact)* | 0,000 | −0,3393 | 0 / 14 |
| B1 | 1 | 0,3896 | 1,9554 | 1,3280 | 0,297 | −0,2386 | 0 / 14 |
| B2 | 1 | 0,3802 | 1,9082 | 1,2184 | 0,297 | −0,2384 | 0 / 14 |
| B0 Zero | 2 | 0,6071 | 2,5131 | 27,64 *(artefact)* | 0,000 | −0,6071 | 0 / 20 |
| B1 | 2 | 0,6473 | 2,6795 | 2,3461 | 0,232 | −0,4664 | 0 / 20 |
| B2 | 2 | 0,6339 | 2,6240 | 2,2527 | 0,232 | −0,4662 | 0 / 20 |

Leur ratio de volume (0,23–0,30) est encore plus dégradé que celui des plis juges, ce qui
est cohérent : leur train sous-estime le niveau du nouveau régime. Ils confirment le
diagnostic de rupture sans être utilisables comme juges.

---

## 8. Tableau comparatif global — plis 3 + 4 uniquement

| Méthode | MAE | MASE | Déviance Poisson | Volume réel | Volume prédit | Ratio volume | Biais | Couverture événements |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **B0 Zero** | **0,4732** | **1,2751** | 21,56 *(artefact)* | 53 | **0** | **0,000** | −0,4732 | **0 / 32 = 0,0 %** |
| B1 Moyenne train | 0,5692 | 1,5325 | 1,6298 | 53 | 24,94 | 0,471 | −0,2505 | **0 / 32 = 0,0 %** |
| B2 Ouvré/WE | 0,5584 | 1,5022 | **1,5974** | 53 | 24,97 | 0,471 | −0,2503 | **0 / 32 = 0,0 %** |

**Cette agrégation ne contient que les plis 3 et 4.** Les plis 1 et 2 n'y sont pas
incorporés. Elle est donnée pour complétude, mais le § 9 montre qu'elle masque le
renversement de classement entre les deux plis — c'est précisément pourquoi le protocole
impose de juger pli par pli **avant** toute moyenne.

---

## 9. Analyse B0 vs B1 vs B2

### Condition A/B — battre B0 en déviance de Poisson : **non mesurable**

La déviance de Poisson requiert `µ > 0`. B0 prédit exactement 0, ce qui rend
`y·log(y/µ)` infini dès qu'un jour actif existe. Toute implémentation doit donc borner
`µ` par un `ε`, et **la valeur obtenue est alors entièrement pilotée par ce `ε` arbitraire** :

| ε | Déviance B0 (pli 3) | Déviance B1 | Déviance B2 | Déviance B0 (pli 4) |
|---|---:|---:|---:|---:|
| 10⁻² | 3,79 | 1,4770 | 1,3611 | 4,50 |
| 10⁻⁴ | 7,88 | 1,4770 | 1,3611 | 9,08 |
| 10⁻⁶ | 11,99 | 1,4770 | 1,3611 | 13,69 |
| 10⁻¹⁰ | 20,22 | 1,4770 | 1,3611 | 22,90 |
| 10⁻¹⁵ | 30,50 | 1,4770 | 1,3611 | 34,41 |

B1 et B2 sont **strictement insensibles** à `ε` ; B0 **diverge**. En choisissant
`ε = 10⁻¹⁵` on rend B0 arbitrairement mauvais ; en choisissant `ε` assez grand on le rend
compétitif. La déviance de B0 n'est pas une mesure de sa qualité, c'est une mesure de ma
constante de garde.

> **Les conditions A et B, telles que formulées, ne peuvent pas départager les méthodes.**
> Le fait que B1 et B2 « battent » B0 en déviance (1,48 et 1,36 contre 20,22) est un
> artefact numérique et **ne doit pas être présenté comme un succès**. Je le signale
> plutôt que de l'utiliser : le rapporter comme une victoire aurait produit une
> conclusion fausse en faveur de la modélisation.

Le seul face-à-face en déviance qui ait un sens est **B2 contre B1**, tous deux à `µ > 0`
et tous deux insensibles à `ε` — c'est l'objet du § 10.

### Condition C — ratio de volume dans [0,7 ; 1,3] : **ÉCHEC pour les trois méthodes**

| Méthode | Ratio pli 3 | Ratio pli 4 | Dans [0,7 ; 1,3] ? |
|---|---:|---:|---|
| B0 | 0,000 | 0,000 | ❌ (rate 100 % du volume) |
| B1 | 0,465 | 0,475 | ❌ |
| B2 | **0,466** | **0,476** | ❌ |

B1 et B2 ne restituent que **47 % du volume réel** sur les deux plis juges. C'est un échec
franc, loin de la borne de 0,70, et **reproductible sur les deux plis** — donc pas un
accident d'échantillonnage.

La cause est structurelle : le train à fenêtre extensible contient encore 10 mois
d'ancien régime (niveau 0,10/jour) contre 3 à 5 mois de nouveau (niveau 0,52/jour). Toute
moyenne calculée sur ce train est tirée vers le bas et sous-estime durablement la
validation, qui est intégralement en nouveau régime. **La rupture du 2025-11-01
empoisonne même les plis juges** — non pas en changeant leur régime de validation, qui
est homogène, mais en contaminant leur entraînement.

### Condition D — biais proche de zéro : **échec partiel**

| Méthode | Biais pli 3 | Biais pli 4 |
|---|---:|---:|
| B0 | −0,4464 | −0,5000 |
| B1 | −0,2387 | −0,2623 |
| B2 | −0,2385 | −0,2620 |

B1 et B2 divisent le biais de B0 par environ deux, mais restent **systématiquement
négatifs** : ils sous-prévoient d'environ 0,25 transaction par jour, soit ~53 % du niveau
réel. Le biais est cohérent avec le ratio de volume et pointe la même cause.

### Bilan des conditions

| Condition | B1 | B2 |
|---|---|---|
| A — bat B0 en déviance (pli 3) | ⚠️ non mesurable (artefact `ε`) | ⚠️ non mesurable |
| B — bat B0 en déviance (pli 4) | ⚠️ non mesurable | ⚠️ non mesurable |
| **C — ratio volume ∈ [0,7 ; 1,3]** | ❌ **0,465 / 0,475** | ❌ **0,466 / 0,476** |
| **D — biais proche de 0** | ❌ −0,24 / −0,26 | ❌ −0,24 / −0,26 |
| **E — effet ouvré/WE de même sens** | — | ✅ (mais sans gain, § 10) |

**Aucune méthode informative ne satisfait les conditions.** La condition C échoue seule
et sans ambiguïté, sur les deux plis juges.

---

## 10. Analyse spécifique du signal ouvré / week-end

### Condition E — sens de l'effet : ✅ respectée

| Pli | TRAIN µ(ouvré) vs µ(WE) | Sens | VALIDATION ȳ(ouvré) vs ȳ(WE) | Sens |
|---:|---|---|---|---|
| 3 | 0,2626 vs 0,0714 | ouvré > WE ✅ | 0,575 vs 0,125 | ouvré > WE ✅ |
| 4 | 0,3019 vs 0,0781 | ouvré > WE ✅ | 0,550 vs 0,375 | ouvré > WE ✅ |

Le signal **existe** et va dans le même sens partout — train comme validation, pli 3
comme pli 4. La phase ANALYSER n'a pas halluciné cet effet.

Mais son **amplitude en validation s'effondre** entre les deux plis : le rapport
ouvré/week-end vaut 4,6 au pli 3 (0,575 / 0,125) et seulement **1,5 au pli 4**
(0,550 / 0,375). Le week-end du pli 4 est presque aussi actif que ses jours ouvrés.

### B2 apporte-t-il quelque chose face à B1 ?

C'est la question décisive, et le seul face-à-face en déviance qui soit interprétable
(les deux méthodes prédisent `µ > 0`, aucune ne dépend de `ε`). Bootstrap 10 000 tirages :

| Pli | Déviance B1 | Déviance B2 | **Écart B2 − B1** | IC 95 % de l'écart | P(B2 < B1) | Gagnant |
|---:|---:|---:|---:|---|---:|---|
| **3** | 1,4770 | **1,3611** | **−0,1159** | [−0,272 ; **+0,034**] | 0,934 | **B2** |
| **4** | **1,7826** | 1,8337 | **+0,0511** | [−0,204 ; +0,365] | 0,377 | **B1** |

> **Le signal est instable, au sens exact défini par le protocole.** B2 gagne au pli 3 et
> **perd au pli 4**. Le protocole prévoit ce cas : *« Si B2 gagne sur un pli mais perd sur
> l'autre, considère le signal comme instable. »*

Les deux intervalles de confiance **contiennent zéro**. Aucun des deux écarts n'est
distinguable du bruit d'échantillonnage sur 56 jours dont 15 à 17 actifs. Le gain apparent
du pli 3 (−0,116) et la perte du pli 4 (+0,051) sont du même ordre de grandeur et de
signes opposés : c'est la définition d'un effet nul mesuré deux fois.

**Diagnostic.** L'effet ouvré/week-end est statistiquement réel *en moyenne sur
l'historique* (Fisher p = 0,0009, § 10 d'ANALYSER) mais il est **trop faible pour
améliorer une prévision hors échantillon**. C'est exactement la distinction annoncée par
le rapport d'analyse : *« la significativité statistique de l'effet ouvré est acquise ;
sa capacité prédictive hors échantillon ne l'est pas. »* Ce test la tranche : **elle ne
l'est pas.**

---

## 11. Analyse volume / biais / couverture

### Couverture des événements — le résultat le plus net

| Méthode | Pli 3 | Pli 4 | Total plis 3+4 |
|---|---:|---:|---:|
| B0 | 0 / 17 | 0 / 15 | **0 / 32 = 0,0 %** |
| B1 | 0 / 17 | 0 / 15 | **0 / 32 = 0,0 %** |
| B2 | 0 / 17 | 0 / 15 | **0 / 32 = 0,0 %** |

**Les trois méthodes ont une couverture de zéro.** Aucune ne prédit jamais plus de 0,5
transaction un seul jour, donc aucune ne « voit » un seul des 32 jours actifs.

La raison est arithmétique et définitive :

| Pli | Prédiction jour ouvré | Arrondi | Prédiction week-end | Arrondi |
|---:|---:|---:|---:|---:|
| 3 | 0,2626 | **0** | 0,0714 | **0** |
| 4 | 0,3019 | **0** | 0,0781 | **0** |

> **B2 est un prédicteur zéro déguisé.** Sa prédiction la plus haute, 0,30 transaction un
> jour ouvré, s'arrondit à 0. Opérationnellement, B2 et B0 émettent **la même prévision
> pour les 112 jours de validation des deux plis juges** : « aucune transaction ». Leurs
> déviances diffèrent de 20 points, mais cette différence n'a aucune traduction dans une
> décision. Le signal ouvré/week-end fait passer une prédiction de 0,07 à 0,30 — deux
> nombres qui sont le même nombre une fois qu'il faut agir.

### Volume et biais

| Méthode | Volume réel (3+4) | Volume prédit | Ratio | Manque |
|---|---:|---:|---:|---:|
| B0 | 53 | **0** | 0,000 | **−53 (100 %)** |
| B1 | 53 | 24,94 | 0,471 | −28,06 (53 %) |
| B2 | 53 | 24,97 | 0,471 | −28,03 (53 %) |

B1 et B2 sont indiscernables sur le volume (24,94 contre 24,97 — un écart de 0,03
transaction sur 112 jours). Le découpage ouvré/week-end **redistribue** le volume prédit
entre les jours sans en changer le total, ce qui est attendu : les deux moyennes
conditionnelles se recombinent en la moyenne globale.

Aucune des trois ne restitue le volume. C'est l'échec de la condition C, et il est
partagé.

---

## 12. Interprétation de la MASE

**La MASE désigne B0 comme gagnant sur les deux plis juges** :

| Pli | MASE B0 | MASE B1 | MASE B2 | Gagnant MASE |
|---:|---:|---:|---:|---|
| 3 | **1,2665** | 1,4980 | 1,4430 | **B0** |
| 4 | **1,2836** | 1,5669 | 1,5614 | **B0** |

Idem pour la MAE (0,4464 vs 0,5086 au pli 3 ; 0,5000 vs 0,6082 au pli 4).

**Ce verdict doit être rejeté**, et la consigne demandait explicitement de ne pas le
présenter comme une bonne prévision. B0, sur les plis 3 et 4 :

| Contrôle | Valeur |
|---|---|
| Événements réels | **32** |
| Volume réel | **53** |
| Volume prédit | **0** |
| Événements couverts | **0 / 32 = 0 %** |
| Ratio de volume | **0,000** |
| Biais | **−0,4732** (soit −100 % du niveau) |

> **B0 rate 100 % des événements et 100 % du volume, et obtient pourtant la meilleure
> MAE et la meilleure MASE.** C'est la confirmation empirique de l'avertissement porté au
> § 14 d'ANALYSER : sur une série où 83 % des jours sont à zéro, la MAE récompense
> mécaniquement la prédiction constante nulle, et la MASE en hérite puisqu'elle n'est
> qu'une MAE renormalisée. **Ni la MAE ni la MASE ne sont utilisables pour trancher sur
> ce produit.**

**La MASE n'est donc utilisée nulle part dans la décision du § 13.** Elle est rapportée
à titre documentaire, comme le protocole l'exige, et sa lecture correcte est :
« B0 gagne en MASE » ne signifie pas « B0 est une bonne prévision », mais
« **la métrique est inadaptée à ce produit** ».

Symétriquement, la déviance de Poisson — qui aurait dû corriger ce défaut — est
inutilisable **contre B0** pour la raison inverse (§ 9 : dépendance à `ε`). Le résultat
est qu'**aucune métrique du protocole ne permet de comparer B0 aux méthodes
informatives**. Les seules comparaisons valides sont B2 contre B1 (§ 10), et les critères
absolus que sont le ratio de volume, le biais et la couverture (§ 11) — tous trois en
échec.

---

## 13. Décision

### Récapitulatif des conditions du protocole

| Condition | Verdict |
|---|---|
| A — B1/B2 battent B0 en déviance, pli 3 | ⚠️ **Non mesurable** — la déviance de B0 dépend entièrement de `ε` |
| B — idem pli 4 | ⚠️ **Non mesurable** |
| **C — ratio de volume ∈ [0,7 ; 1,3] sur les deux plis** | ❌ **ÉCHEC** — 0,466 et 0,476 pour B2 ; 0,465 et 0,475 pour B1 |
| **D — biais proche de zéro** | ❌ **ÉCHEC** — −0,24 et −0,26, systématiquement négatifs |
| E — effet ouvré/WE de même sens sur les deux plis | ✅ Respectée, mais sans gain prédictif |
| **Stabilité B2 (protocole § 5)** | ❌ **INSTABLE** — B2 bat B1 au pli 3, perd au pli 4 |

### Décision

> # 2. « Aucune valeur ajoutée démontrée → ne pas modéliser »

Cette décision ne repose **pas** sur une seule métrique. Elle est portée par quatre
constats indépendants et concordants :

1. **Le ratio de volume échoue franchement et de façon reproductible** (0,47 sur les deux
   plis juges, contre une borne à 0,70). Critère absolu, indépendant de toute comparaison
   entre méthodes.
2. **La couverture des événements est nulle pour les trois méthodes** (0 / 32). B2 prédit
   au maximum 0,30 transaction par jour, ce qui s'arrondit à zéro : il est
   opérationnellement identique à B0 sur les 112 jours de validation.
3. **Le signal ouvré/week-end est instable entre les plis juges** : B2 bat B1 au pli 3
   (−0,116 de déviance) et perd au pli 4 (+0,051), les deux intervalles de confiance à
   95 % contenant zéro. C'est le cas d'instabilité explicitement prévu par le protocole.
4. **Le biais reste à −0,25**, soit une sous-prévision de plus de la moitié du niveau
   réel, sur les deux plis.

Le seul résultat positif — la condition E, le sens de l'effet — est confirmé mais sans
portée : un effet peut être réel, significatif, orienté correctement, et **rester sans
valeur prédictive** parce que son amplitude est inférieure au seuil de décision. C'est
exactement la situation ici.

**Conformément au § 8 du protocole, l'analyse s'arrête.** Aucun LightGBM, XGBoost,
Optuna, Croston ou SBA n'a été lancé « pour voir ». Le test avait précisément pour but de
savoir si un modèle était justifié : **il ne l'est pas.** Un modèle ML disposant des
mêmes 446 jours d'entraînement et des mêmes variables calendaires ne peut pas faire mieux
que B2 sur le seul signal existant, et convergerait vers le prédicteur zéro tout en
consommant du budget d'expérimentation.

---

## 14. Limites

Ces limites sont énoncées pour l'honnêteté du résultat ; **aucune ne renverse la
décision**, car les échecs mesurés (ratio de volume, couverture) sont trop amples pour
être imputables à ces réserves.

1. **Effectifs très faibles.** 17 et 15 jours actifs en validation, 25 et 28 transactions.
   L'intervalle de Poisson sur le volume seul est d'environ ±40 %. Une différence modeste
   entre méthodes serait indétectable — mais l'écart observé au ratio de volume (0,47 vs
   0,70) est bien plus grand que cette incertitude.
2. **La déviance ne peut pas comparer à B0.** Documenté au § 9. Conséquence : les
   conditions A et B du protocole sont inapplicables telles qu'écrites. J'ai substitué
   les critères absolus (ratio, biais, couverture) et le face-à-face B2/B1, qui sont
   valides — mais ce n'est pas exactement le protocole prévu, et je le signale plutôt que
   de faire passer un artefact numérique pour une victoire.
3. **Deux plis juges seulement**, comme prévu par ANALYSER. Deux points ne permettent pas
   de distinguer « instable » de « bruité ». Le résultat serait le même dans les deux
   lectures : dans aucune, B2 ne démontre un gain.
4. **Le train reste contaminé par l'ancien régime**, même aux plis juges (10 mois
   d'ancien contre 3 à 5 de nouveau, du fait de la fenêtre extensible). C'est la cause
   directe du ratio de volume à 0,47. Un train à fenêtre glissante restreint au nouveau
   régime corrigerait probablement le niveau — mais cela reviendrait à modifier la
   stratégie de plis officielle, ce que le protocole interdit, et ne créerait de toute
   façon aucune structure intra-période (§ 10 : le signal ouvré/WE reste sans gain).
5. **Les jours fériés marocains ne sont pas traités** : « ouvré » est ici purement
   `dayofweek < 5`. Avec 32 événements en validation, un raffinement du calendrier ne
   peut pas déplacer un ratio de volume de 0,47 à 0,70.
6. **Horizon t+1 non testé en récursif.** Sans objet : aucune des trois baselines n'utilise
   de valeur passée de la série.

---

## 15. Recommandation finale

**Ne pas modéliser *Retrait Détaillant*. Classer le produit en groupe H / G — produits
inévaluables — et le retirer du périmètre de modélisation.**

Justification synthétique : 134 transactions en 502 jours, un seul signal calendaire réel
mais d'amplitude inférieure au seuil de décision (0,30 transaction/jour s'arrondissant à
zéro), instable entre les deux plis juges, et un ratio de volume bloqué à 0,47 sur les
deux plis.

### Traitement recommandé

| Volet | Recommandation |
|---|---|
| **Modélisation** | **Aucune.** Ni ML, ni statistique, ni intermittente. |
| **Prévision de repli** | Constante par type de jour, estimée sur les 6 derniers mois (nouveau régime) : ~0,52/jour ouvré, ~0,20/jour de week-end. **Non pas parce qu'elle est bonne**, mais parce qu'elle est sans coût et non biaisée par l'ancien régime. |
| **Comptage** | Le produit compte **une seule fois** dans le volume du panel (184 transactions historiques, pas 368). Vérifier que les deux libellés ne sont pas additionnés dans les agrégats. |
| **Rapport final** | Mentionner explicitement que le produit **n'est pas prévisible à l'échelle disponible**, et que ce constat est le résultat d'un test, pas d'un renoncement. |
| **Surveillance** | Le produit a déjà changé de régime une fois (×5 au 2025-11-01). Si son volume atteignait un ordre de grandeur supérieur (> 5 transactions/jour), la question mériterait d'être rouverte. En l'état, il est à 0,52/jour. |

### Ce qu'il ne faut pas faire

- Lancer LightGBM/XGBoost « pour vérifier » : le test vient précisément d'établir qu'il
  n'y a rien à apprendre. Ce serait le quatrième produit consécutif où le canal modèle
  est saturé.
- Conclure de la bonne MASE de B0 que « le produit est bien prévu » : B0 rate 100 % des
  événements.
- Rouvrir le dossier sur la seule base de la condition E (le signal existe) : il existe
  et il est sans valeur prédictive — ce sont deux choses différentes, et c'est le
  résultat central de ce test.

---

## Contrôles finaux

| Contrôle | État |
|---|---|
| Aucun fichier officiel modifié | ✅ — seul `reports/test_retrait_detaillant.md` est créé |
| `config.yaml` inchangé | ✅ — lu par `load_config()`, jamais écrit |
| Features inchangées | ✅ — `src/features/` non touché ; aucune variable construite |
| Folds inchangés | ✅ — `generer_plis(config, s)` appelé tel quel, sans argument `strategie` |
| `charger_test()` jamais appelé | ✅ — jamais importé |
| Test jamais utilisé | ✅ — filtrage `date <= 2026-05-17`, vérifié par `assert` |
| Aucun LightGBM/XGBoost entraîné | ✅ — non importés |
| Aucun Optuna lancé | ✅ — non importé |
| Aucun Croston/SBA | ✅ — non implémenté |
| Aucune expérience 15 min ou 1 h | ✅ — agrégation au jour dès le chargement |
| Plis 1 et 2 hors verdict | ✅ — rapportés séparément, jamais moyennés avec 3 et 4 |
| Anti-leakage vérifié | ✅ — intersection de dates nulle et `max(train) < min(val)`, par `assert` |
| Scripts temporaires hors dépôt | ✅ — scratchpad de session |

---

    TESTER terminé
    → Décision : aucune valeur ajoutée démontrée, ne pas modéliser
