# TESTER — Annulation cash express

Phase **TESTER**, maille **JOUR** uniquement. Aucun fichier officiel modifié,
`charger_test()` jamais appelé, aucun Optuna, aucun entraînement à 15 min ni à
l'heure. Toutes les expériences ont été exécutées depuis un script temporaire situé
hors du projet.

Rapport ANALYSER de référence : [analyse_annulation_cash_express.md](analyse_annulation_cash_express.md).

Ce rapport sépare explicitement **résultat mesuré**, **interprétation** et
**décision**. Les sections 6 à 11 ne contiennent que des mesures ; les interprétations
sont signalées comme telles ; la décision est prise en section 13, après que les neuf
variantes pré-enregistrées ont toutes été exécutées.

---

## 1. Objectif

Question expérimentale unique :

> Peut-on battre de manière reproductible la moyenne mobile 7 jours avec une méthode
> statistique ou ML minimale ?

Il ne s'agit pas de chercher le meilleur modèle possible, mais de déterminer si la
complexité supplémentaire apporte une information réelle par rapport au niveau local.

---

## 2. Protocole pré-enregistré

Fixé **avant** exécution, non modifié en cours de route :

- maille : **jour**, exclusivement ;
- validation : les **4 plis officiels** de `generer_plis()`, dates inchangées ;
- référence : **V2 = moyenne mobile 7 jours** ;
- variantes : **V0 à V8**, toutes exécutées avant toute décision ;
- métrique principale : **MAE** ; secondaires : MASE (convention officielle),
  déviance de Poisson, biais signé, ratio de volume, RMSE (jamais décisif) ;
- critère de réussite : **gain MAE ≥ 5 % vs V2, sur ≥ 3 plis / 4, ET obligatoirement
  sur les plis 3 ET 4**, sans dégradation catastrophique du volume ;
- aucun élargissement de l'expérience en cas de résultat décevant.

Le critère a été appliqué tel quel. Aucune variante n'a été ajoutée, aucun
hyperparamètre n'a été ajusté après avoir vu un résultat.

---

## 3. Données et folds

**Résultat mesuré.** Série journalière, développement uniquement
(`echantillon == "train"`), 2025-01-15 → 2026-05-17.

Un point de qualité de données a été détecté par une assertion du protocole et doit
être documenté : **la grille journalière n'est pas contiguë — la date 2025-07-06 est
absente du jeu de variables** (487 dates observées pour 488 jours calendaires).

C'est exactement le piège signalé dans la docstring de `denominateur_mase` : un
`shift(1)` positionnel sur une grille trouée aurait désigné la mauvaise date pour
`lag_1`, `moy_7`, `moy_28` et le naïf saisonnier, faussant silencieusement toutes les
métriques publiées. La série a donc été **réindexée sur la grille calendaire
complète**, et la cible du 2025-07-06 laissée à `NaN` — jamais à 0 : un jour absent du
jeu de variables est un jour **inconnu**, pas un jour sans activité. Cette ligne est
exclue des métriques par le même principe que `_aligner` du module officiel, et retirée
des historiques de Croston, SBA et SES.

Par ailleurs, 15 jours contiennent au moins un créneau 15 min masqué (`donnee_suspecte`)
dont l'agrégation journalière ignore la contribution.

Plis officiels, **non modifiés** (stratégie `fenetre_extensible`) :

| Pli | Entraînement | Validation | n train | n val | Volume train | Volume val | Moy/j val | Dénominateur MASE | Statut |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| 1 | 2025-01-15 → 2025-10-05 | 2025-10-06 → 2025-11-30 | 264 | 56 | 603 | **369** | **6,59** | 2,490 | exploitable |
| 2 | 2025-01-15 → 2025-11-30 | 2025-12-01 → 2026-01-25 | 320 | 56 | 972 | 272 | 4,86 | 2,724 | exploitable |
| 3 | 2025-01-15 → 2026-01-25 | 2026-01-26 → 2026-03-22 | 376 | 56 | 1 244 | **126** | **2,25** | 2,886 | exploitable |
| 4 | 2025-01-15 → 2026-03-22 | 2026-03-23 → 2026-05-17 | 432 | 56 | 1 370 | 172 | 3,07 | 2,752 | exploitable |

Le dénominateur du MASE est calculé selon la convention officielle : **MAE du naïf
saisonnier de période 7 sur le train du pli** (`metriques.periode_saisonniere.jour = 7`).
Il est **exploitable dans les quatre plis** (2,49 à 2,89, tous très au-dessus du seuil
d'instabilité de 0,10) — aucune bascule vers la déviance de Poisson n'est requise. Le
MASE est donc la métrique officielle valide ici, et la déviance est rapportée en
complément.

---

## 4. Méthodes testées

| Code | Méthode | Nature de la prévision |
|---|---|---|
| V0 | Zéro | constante 0 |
| V1 | Moyenne du train | constante `mean(y_train)` |
| **V2** | **MM7 — référence** | `y.shift(1).rolling(7, min_periods=7).mean()` |
| V3 | MM28 | `y.shift(1).rolling(28, min_periods=28).mean()` |
| V4 | lag_1 | `y(t−1)` |
| V5 | Croston | constante, ajustée sur le train seul |
| V6 | SBA | idem, facteur `(1 − α/2)` |
| V7 | SES | lissage exponentiel simple, niveau seul |
| V8 | LightGBM témoin | 4 features, objectif Poisson |

**V5 — Croston.** Implémentation classique de Croston (1972), écrite pour cette
expérience (aucune dépendance externe, pour maîtriser exactement l'initialisation).
Initialisation : `z₀` = première valeur non nulle du train, `x₀` = rang de cette
valeur. Mise à jour de la taille `z` et de l'intervalle `x` **uniquement lors d'une
période non nulle**, avec `α = 0,1` fixe. Prévision par période = `z / x`, constante
sur toute la fenêtre de validation. Les zéros incrémentent le compteur d'intervalle
sans déclencher de mise à jour. Le jour inconnu (2025-07-06) est retiré de
l'historique. **Ajusté sur le train du pli uniquement** ; aucune observation de
validation n'intervient.

**V6 — SBA.** Identique à V5, prévision multipliée par `(1 − α/2) = 0,95`
(Syntetos-Boylan, 2005), qui corrige le biais positif connu de Croston.

**V7 — SES.** Lissage exponentiel simple, niveau seul, sans tendance ni saisonnalité.
Initialisation : niveau = moyenne des 7 premières observations du train. **`α = 0,1`
fixe, aucune optimisation** — la consigne interdit une recherche massive, et un `α`
ajusté sur le train aurait ajouté un degré de liberté pour un gain nul attendu. La
prévision est le niveau final du train, constant sur la validation.

**V8 — LightGBM témoin.** Features : `lag_1`, `moy_7`, `moy_28`, `est_dimanche`.
Objectif `poisson`. Paramètres **fixes et déclarés d'avance**, jamais ajustés :

```
n_estimators=100, learning_rate=0.05, max_depth=3, num_leaves=7,
min_child_samples=30, reg_lambda=10.0, reg_alpha=1.0,
subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=20260814
```

Profondeur 3, 7 feuilles, forte régularisation L1/L2, 30 observations minimum par
feuille. Entraîné sur le train du pli après retrait des lignes à features incomplètes
(montée en charge de `moy_28`). **Aucun Optuna, aucune recherche d'hyperparamètres.**

---

## 5. Anti-leakage

Trois garde-fous, tous exécutés comme **assertions bloquantes** dans le script :

**(a) Vérification par recalcul indépendant.** Pour chaque date *t*, `lag_1`, `moy_7`
et `moy_28` ont été recalculées à partir de la seule tranche `y[:t]` — strictement
antérieure à *t* — puis comparées valeur par valeur aux colonnes produites par
`shift(1).rolling(...)`. L'assertion exige l'égalité des valeurs **et** des positions
de `NaN`. Elle passe :

```
[OK] anti-leakage : lag_1 / moy_7 / moy_28 identiques au recalcul sur passe strict
```

C'est la vérification demandée : aucune valeur de validation ne sert à créer une
feature de validation. Comme les features sont construites exclusivement par
`shift(1)`, leur valeur en un point de validation n'utilise que des observations
antérieures — ce qui est mathématiquement identique à un recalcul par pli, et
l'assertion le démontre plutôt que de le supposer.

**(b) Non-chevauchement.** `assert tr.date.max() < va.date.min()` dans chaque pli.

**(c) Ajustement sur le train seul.** V1, V5, V6, V7 et V8 ne reçoivent que `train`
pour se calibrer ; V2, V3 et V4 sont des transformations causales pures. Aucune
fonction ne lit `val["y"]`.

Le dénominateur du MASE est calculé sur le **train** du pli, jamais sur la période
évaluée, conformément à la règle 1 du module officiel.

---

## 6. Résultats par pli — MAE

**Résultat mesuré.**

| Méthode | Pli 1 | Pli 2 | **Pli 3** | **Pli 4** |
|---|---:|---:|---:|---:|
| V0 zéro | 6,589 | 4,857 | 2,250 | 3,071 |
| V1 moyenne train | 4,554 | 2,857 | 1,824 | 2,219 |
| **V2 MM7 (référence)** | **3,281** | **3,018** | **1,475** | **2,327** |
| V3 MM28 | 3,107 | 3,131 | 1,614 | 2,156 |
| V4 lag_1 | 4,393 | 3,714 | 2,054 | 2,786 |
| V5 Croston | 3,610 | 3,624 | 1,715 | 2,094 |
| V6 SBA | 3,705 | 3,477 | 1,636 | 2,075 |
| V7 SES | 3,580 | 3,625 | 1,679 | 2,120 |
| V8 LightGBM témoin | 3,851 | 3,051 | 1,592 | 2,188 |

Gains relatifs vs V2 — `(MAE_V2 − MAE_méthode) / MAE_V2`, positif = amélioration :

| Méthode | Pli 1 | Pli 2 | **Pli 3** | **Pli 4** |
|---|---:|---:|---:|---:|
| V0 zéro | −100,9 % | −61,0 % | −52,6 % | −32,0 % |
| V1 moyenne train | −38,8 % | +5,3 % | −23,7 % | +4,6 % |
| V3 MM28 | +5,3 % | −3,7 % | **−9,4 %** | +7,4 % |
| V4 lag_1 | −33,9 % | −23,1 % | −39,3 % | −19,7 % |
| V5 Croston | −10,0 % | −20,1 % | **−16,3 %** | +10,0 % |
| V6 SBA | −12,9 % | −15,2 % | **−11,0 %** | +10,8 % |
| V7 SES | −9,1 % | −20,1 % | **−13,9 %** | +8,9 % |
| V8 LightGBM témoin | −17,4 % | −1,1 % | **−8,0 %** | +6,0 % |

**Le fait le plus important du tableau : la colonne « Pli 3 » ne contient aucune
valeur positive.** Toutes les méthodes, sans exception, perdent contre MM7 sur le
pli 3. Le critère de décision exige un gain ≥ 5 % **sur les plis 3 et 4** ; il est
donc violé par construction pour les neuf variantes, avant même de compter les plis.

Second fait notable : le pli 4 est gagné par cinq méthodes (V3, V5, V6, V7, V8), dont
trois avec un gain ≥ 5 %. Mais aucune ne transforme ce gain isolé en gain reproductible.

---

## 7. Comparaison globale

**Résultat mesuré.** Agrégation des quatre plis — présentée *après* les résultats par
pli, conformément au protocole, et jamais utilisée seule pour décider :

| Méthode | MAE moyen | MAE médian | Écart-type | Gain moyen vs MM7 | # plis améliorés | # plis avec gain ≥ 5 % | Pli 3 | Pli 4 |
|---|---:|---:|---:|---:|---:|---:|:---:|:---:|
| **V3 MM28** | **2,502** | 2,631 | **0,746** | **+0,9 %** | 2 / 4 | 2 / 4 | ✗ | ✓ |
| **V2 MM7 (réf.)** | **2,525** | 2,672 | 0,808 | — | — | — | — | — |
| V8 LightGBM | 2,670 | 2,620 | 0,989 | −5,8 % | 1 / 4 | 1 / 4 | ✗ | ✓ |
| V6 SBA | 2,723 | 2,776 | 1,022 | −7,9 % | 1 / 4 | 1 / 4 | ✗ | ✓ |
| V7 SES | 2,751 | 2,850 | 1,000 | −9,0 % | 1 / 4 | 1 / 4 | ✗ | ✓ |
| V5 Croston | 2,761 | 2,852 | 1,001 | −9,3 % | 1 / 4 | 1 / 4 | ✗ | ✓ |
| V1 moyenne train | 2,864 | 2,538 | 1,205 | −13,4 % | 2 / 4 | 1 / 4 | ✗ | ✗ |
| V4 lag_1 | 3,237 | 3,250 | 1,028 | −28,2 % | 0 / 4 | 0 / 4 | ✗ | ✗ |
| V0 zéro | 4,192 | 3,964 | 1,934 | −66,0 % | 0 / 4 | 0 / 4 | ✗ | ✗ |

**Interprétation.** V3 (MM28) est la seule méthode dont le MAE moyen est inférieur à
celui de MM7, mais l'écart est de **0,9 %** — cinq fois moins que le seuil de 5 % — et
il provient d'un gain au pli 4 (+7,4 %) et au pli 1 (+5,3 %) compensé par des pertes
aux plis 2 et 3. C'est précisément la situation que le protocole interdit de traiter
comme une victoire.

Le classement confirme deux résultats d'ANALYSER :

- **V4 (lag_1) est très largement battu par V2** (−28,2 %), malgré ρ = +0,37. La
  prédiction d'ANALYSER est confirmée expérimentalement et amplifiée : sur les folds,
  l'écart est plus grand encore que sur le développement complet (MAE 2,605 vs 2,162).
- **V0 est catastrophique** (−66 %), ce qui distingue nettement ce produit des
  produits sparse où prédire zéro est compétitif. La série journalière porte une
  information de niveau réelle.

---

## 8. MAE / MASE / déviance / biais / volume

**Résultat mesuré.** Moyennes sur les quatre plis :

| Méthode | MAE | MASE | Déviance Poisson | Biais | Ratio volume |
|---|---:|---:|---:|---:|---:|
| V0 zéro | 4,192 | 1,581 | 180,40 | −4,192 | **0,000** |
| V1 moyenne train | 2,864 | 1,079 | 4,012 | −1,233 | 0,871 |
| **V2 MM7 (référence)** | **2,525** | **0,946** | **2,473** | **+0,080** | **1,015** |
| V3 MM28 | 2,502 | 0,935 | 2,485 | +0,030 | 1,025 |
| V4 lag_1 | 3,237 | 1,213 | 9,949 | +0,031 | 1,006 |
| V5 Croston | 2,761 | 1,034 | 2,941 | −0,017 | 1,071 |
| V6 SBA | 2,723 | 1,021 | 2,954 | −0,226 | 1,017 |
| V7 SES | 2,751 | 1,030 | 2,897 | +0,034 | 1,082 |
| V8 LightGBM témoin | 2,670 | 1,003 | 2,936 | **−0,559** | 0,916 |

MASE par pli (dénominateur = naïf saisonnier 7 j sur le train du pli) :

| Méthode | Pli 1 | Pli 2 | Pli 3 | Pli 4 |
|---|---:|---:|---:|---:|
| **V2 MM7** | 1,317 | 1,108 | **0,511** | 0,846 |
| V3 MM28 | 1,248 | 1,150 | 0,559 | 0,783 |
| V8 LightGBM | 1,546 | 1,120 | 0,552 | 0,795 |
| V6 SBA | 1,488 | 1,277 | 0,567 | 0,754 |
| V4 lag_1 | 1,764 | 1,364 | 0,712 | 1,012 |
| V0 zéro | 2,646 | 1,783 | 0,780 | 1,116 |

Ratio de volume par pli (`Σpred / Σréel`) :

| Méthode | Pli 1 | Pli 2 | Pli 3 | Pli 4 |
|---|---:|---:|---:|---:|
| **V2 MM7** | **1,002** | **1,046** | **0,934** | **1,076** |
| V3 MM28 | 0,856 | 1,220 | 1,091 | 0,932 |
| V5 Croston | **0,614** | **1,415** | **1,389** | 0,865 |
| V6 SBA | **0,583** | 1,344 | 1,320 | 0,822 |
| V7 SES | **0,626** | **1,415** | 1,362 | 0,925 |
| V8 LightGBM | **0,546** | 1,189 | 0,938 | 0,993 |
| V1 moyenne train | **0,348** | 0,627 | 1,474 | 1,035 |

**Interprétation — le compromis MAE/volume.** Ce tableau est décisif et va dans le
sens de la référence, pas contre elle.

**V2 est la seule méthode dont le ratio de volume reste dans [0,93 ; 1,08] sur les
quatre plis.** Toutes les méthodes à prévision constante (V1, V5, V6, V7) s'effondrent
au pli 1 — ratio 0,35 à 0,63, c'est-à-dire qu'elles prédisent 37 % à 65 % de trop peu
sur la période la plus chargée de l'historique — puis surestiment de 32 % à 42 % au
pli 3. C'est le comportement attendu d'une constante ajustée sur un train dont le
niveau moyen diffère de celui de la validation : elles ne suivent pas la bosse.

Le point d'attention exigé par la consigne — « une méthode qui améliore artificiellement
le MAE en sous-prédisant fortement doit être signalée » — s'applique à **V8** : son
biais moyen de **−0,559** est de loin le plus négatif des méthodes non triviales (sept
fois celui de V2), et son ratio de volume au pli 1 est de **0,546**. Son MAE moyen de
2,670, meilleur que Croston/SBA/SES, est obtenu en partie par sous-prédiction
systématique. **Signalé conformément au protocole** — et sans effet sur la décision,
puisque V8 échoue déjà au critère principal.

La déviance de Poisson classe les méthodes dans le même ordre que le MAE et confirme
V2/V3 en tête (2,47 et 2,49). Elle sanctionne très lourdement V0 (180,4) et V4 (9,9) :
`lag_1` produit des prévisions nulles les jours suivant un jour à zéro, ce qui est
maximalement pénalisé sous une perte Poisson.

---

## 9. Analyse Croston / SBA

**Résultat mesuré.** Croston : MAE moyen 2,761 (−9,3 % vs V2), gain ≥ 5 % sur le seul
pli 4. SBA : 2,723 (−7,9 %), même profil. SBA est systématiquement un peu meilleur que
Croston (3 plis sur 4), ce qui est cohérent avec la correction de biais qu'il apporte.

**Interprétation.** Croston et SBA perdent, et le rapport ANALYSER avait anticipé
exactement pourquoi. Ces méthodes sont conçues pour un problème que ce produit n'a
pas : elles décomposent la demande en **taille** et **intervalle entre demandes**,
pour traiter le cas où les zéros sont longs et informatifs. Or à la maille jour,
Annulation cash express a **ADI = 1,21** — 81,5 % des jours sont actifs et la plus
longue séquence de zéros de tout l'historique est de 5 jours. Il n'y a quasiment pas
d'intervalle à modéliser : Croston estime un paramètre `x ≈ 1,2` qui ne fait
pratiquement rien, et se réduit à une moyenne exponentielle des tailles.

Surtout, Croston et SBA produisent une **prévision plate** : une fois ajustés sur le
train, ils prédisent la même valeur pour les 56 jours de validation. Ils sont donc
structurellement incapables de suivre la dérive de niveau, qui est *le seul signal du
produit*. Leur effondrement au pli 1 (ratio de volume 0,61 et 0,58) le montre
directement : entraînés sur un train dont la moyenne est ~2,3/jour, ils prédisent
~2,3/jour sur une validation à 6,59/jour.

**Le problème de ce produit n'est pas l'intermittence au jour, c'est l'évolution lente
du niveau.** Croston et SBA traitent le premier problème et ignorent le second ; MM7,
qui ne fait que suivre le niveau sur 7 jours glissants, traite le second et n'a pas
besoin de traiter le premier. C'est la raison de l'écart.

---

## 10. Analyse LightGBM

**Résultat mesuré.** V8 : MAE moyen **2,670** contre 2,525 pour V2, soit **−5,8 %**.
Gain ≥ 5 % sur **1 pli / 4** (pli 4, +6,0 %). **Pli 3 perdu** (−8,0 %). Biais moyen
−0,559, ratio de volume 0,546 au pli 1. MASE moyen 1,003, contre 0,946 pour V2.

**Interprétation.** Un modèle appris minimal, disposant de `lag_1`, `moy_7`, `moy_28`
et `est_dimanche` — c'est-à-dire de la référence elle-même comme feature — **ne bat pas
la moyenne mobile 7 jours**. Il ne parvient même pas à l'égaler, alors qu'il pourrait
en principe la reproduire en apprenant l'identité sur `moy_7`.

Deux mécanismes l'expliquent, tous deux prévisibles depuis ANALYSER :

1. **Il n'y a pas de quoi apprendre.** ANALYSER mesurait un plafond de R² = 0,18 pour
   le niveau local. Un modèle à arbres qui découpe 264 à 432 lignes d'entraînement ne
   peut pas extraire un signal qui n'existe pas ; il ajuste du bruit de Poisson.
2. **Les arbres extrapolent mal.** L'entraînement du pli 1 se fait sur un régime à
   ~2,3/jour, la validation est à 6,59/jour. Un arbre ne peut pas prédire au-delà de
   la plage de valeurs vues en entraînement — d'où le ratio de volume de 0,546. MM7,
   qui est une moyenne glissante et non un modèle appris, suit cette montée sans
   difficulté.

**Conformément au protocole, aucune suite n'est donnée.** Aucune feature n'a été
ajoutée, ni `lag_7`, ni `lag_14`, ni `lag_28` ; la profondeur n'a pas été augmentée ;
Optuna n'a pas été lancé ; le modèle n'a pas été changé. Le résultat s'interprète comme
prévu :

> la complexité ML n'apporte pas suffisamment d'information par rapport au niveau
> local simple.

---

## 11. Robustesse

**Test post-hoc, sans effet sur le critère principal.** Il sert uniquement à comprendre
le résultat.

**(a) Le résultat dépend-il de quelques jours extrêmes ?** MAE recalculé après retrait
des jours au-dessus du quantile 99 % du développement (seuil = 15 transactions ;
15 jours concernés au total, dont 8 en validation) :

| Méthode | Pli 1 | Pli 2 | Pli 3 | Pli 4 |
|---|---:|---:|---:|---:|
| **V2 MM7** | **2,887** | 3,018 | **1,475** | 2,327 |
| V3 MM28 | 2,613 | 3,131 | 1,614 | 2,156 |
| V5 Croston | 3,005 | 3,624 | 1,715 | 2,094 |
| V6 SBA | 3,094 | 3,477 | 1,636 | 2,075 |
| V8 LightGBM | 3,252 | 3,051 | 1,592 | 2,188 |

Seul le pli 1 change (les jours extrêmes y sont concentrés). Le classement est
**inchangé** : V2 reste devant sur les plis 2 et 3, V3 reste devant sur les plis 1 et 4.
Retirer les extrêmes réduit l'écart V2/V3 au pli 1 sans inverser quoi que ce soit.

**(b) Le gain vient-il d'un seul jour ?** Part du jour le plus mal prédit dans le MAE
total du pli :

| Méthode | Pli 1 | Pli 2 | Pli 3 | Pli 4 |
|---|---:|---:|---:|---:|
| V2 MM7 | 6,3 % | 5,8 % | 6,2 % | 9,0 % |
| V3 MM28 | 7,4 % | 5,4 % | 7,0 % | 8,9 % |
| V8 LightGBM | 7,5 % | 5,5 % | 6,7 % | 9,1 % |

Aucun jour ne porte plus de 9,1 % de l'erreur d'un pli. **Aucun résultat n'est dû à un
jour exceptionnel** — l'erreur est diffuse, ce qui est la signature attendue d'un bruit
de Poisson plutôt que d'événements isolés mal prédits.

**(c) Le résultat est-il un artefact de la bosse ?** Les plis 1 et 2 sont dans la
bosse (moyennes de validation 6,59 et 4,86), les plis 3 et 4 en régime bas (2,25 et
3,07). MM7 gagne aux plis 2 et 3, perd aux plis 1 et 4 — **sa supériorité ne suit pas
le découpage bosse / hors-bosse**. Symétriquement, les méthodes constantes (V1, V5,
V6, V7) perdent lourdement au pli 1 précisément *parce que* c'est le pli de la bosse.
La conclusion « MM7 est difficile à battre » n'est donc pas un artefact du régime : elle
tient dans les deux.

---

## 12. Critère de décision

Application stricte, méthode par méthode :

| Méthode | Gain ≥ 5 % sur ≥ 3 plis ? | Pli 3 gagné ? | Pli 4 gagné ? | Volume acceptable ? | **Verdict** |
|---|:---:|:---:|:---:|:---:|:---|
| V0 zéro | non (0/4) | non | non | **non** (ratio 0) | échec |
| V1 moyenne train | non (1/4) | non | non | non (0,35 au pli 1) | échec |
| V3 MM28 | non (2/4) | **non** | oui | oui | **échec** |
| V4 lag_1 | non (0/4) | non | non | oui | échec |
| V5 Croston | non (1/4) | **non** | oui | non (0,61 au pli 1) | échec |
| V6 SBA | non (1/4) | **non** | oui | non (0,58 au pli 1) | échec |
| V7 SES | non (1/4) | **non** | oui | non (0,63 au pli 1) | échec |
| V8 LightGBM | non (1/4) | **non** | oui | non (biais −0,56) | échec |

**Aucune méthode ne satisfait le critère.** Le point de blocage est identique pour
toutes : **le pli 3 n'est gagné par aucune variante**, et le critère l'exige
explicitement. La condition « ≥ 3 plis sur 4 » n'est atteinte par aucune non plus — le
maximum observé est 2 plis (V3).

Le cas V3 mérite d'être explicité pour éviter toute ambiguïté : c'est la seule méthode
dont le **MAE moyen** bat la référence (2,502 contre 2,525). Le protocole interdit
formellement de conclure sur cette base — « ne jamais sélectionner une méthode
uniquement sur la moyenne des 4 plis ». Son gain moyen est de **+0,9 %**, très en
dessous du seuil de 5 %, et il perd le pli 3 de 9,4 %. **V3 n'est pas retenue.**

---

## 13. Décision finale

**CAS 2 — aucune méthode complexe ne démontre une valeur ajoutée.**

Ni les méthodes statistiques dédiées à l'intermittence (Croston, SBA), ni le lissage
exponentiel, ni un modèle appris minimal (LightGBM Poisson à 4 features) ne battent la
moyenne mobile 7 jours selon le critère pré-enregistré. Aucune ne gagne le pli 3 ;
aucune n'atteint 3 plis sur 4 ; la meilleure d'entre elles en moyenne (MM28) apporte
+0,9 %, soit cinq fois moins que le seuil.

**La moyenne mobile 7 jours est retenue comme prévision de référence du produit à la
maille jour.**

Cette décision n'est pas un pis-aller par manque de méthodes testées : les neuf
variantes du protocole ont toutes été exécutées, et le résultat est cohérent avec la
prédiction d'ANALYSER (« le seul contenu prédictif réel est le niveau local »). MM7 est
précisément l'estimateur le plus simple de ce niveau local.

---

## 14. Limites

1. **56 observations par pli.** Avec un var/moy journalier de 3,4, un écart de MAE de
   quelques pourcents entre deux méthodes n'est pas distinguable du bruit
   d'échantillonnage. C'est une raison de plus de ne pas retenir le +0,9 % de MM28 —
   mais aussi une limite à l'affirmation inverse : cette expérience ne démontre pas que
   MM28 est *pire* que MM7, seulement qu'elle n'est pas *meilleure* selon le critère.
2. **`α = 0,1` fixe pour Croston, SBA et SES.** Ce choix suit la consigne
   (« ne pas faire d'optimisation massive »). Un `α` différent modifierait les valeurs.
   Il est toutefois peu probable qu'il change la conclusion : le handicap de ces
   méthodes est structurel — leur prévision est **plate** sur 56 jours — et aucun `α`
   ne leur permettrait de suivre une dérive de niveau.
3. **Une seule configuration LightGBM.** Volontaire et conforme au protocole. La
   conclusion porte donc sur « un LightGBM minimal raisonnable », pas sur « tout
   LightGBM possible ». C'était l'objet de l'expérience : le témoin sert à établir que
   la piste ML n'est pas prometteuse, pas à l'épuiser.
4. **Le 2025-07-06 est absent du jeu de variables.** Traité comme inconnu et exclu.
   L'impact sur les métriques est négligeable (1 jour sur 487, hors fenêtres de
   validation), mais **l'anomalie elle-même mérite d'être remontée** : elle concerne
   potentiellement tous les produits et toutes les mailles, et un `shift` positionnel
   sur cette grille trouée fausserait silencieusement des lags dans d'autres analyses.
5. **Évaluation sur le développement uniquement.** Le test scellé n'a pas été touché.
   Les chiffres publiés ici ne préjugent pas de la performance finale.

---

## 15. Recommandation

**1. Retenir la moyenne mobile 7 jours** (`y.shift(1).rolling(7).mean()`) comme
prévision de référence d'Annulation cash express à la maille jour. MAE moyen 2,525,
MASE moyen **0,946** — inférieur à 1, donc meilleur que le naïf saisonnier, ce qui
constitue le résultat positif de cette session. Elle est en outre la seule méthode dont
le ratio de volume reste dans [0,93 ; 1,08] sur les quatre plis, propriété importante
pour un usage de dimensionnement.

**2. Ne pas poursuivre l'effort de modélisation sur ce produit.** Sont explicitement
écartés, sur la base des résultats mesurés : ajouter des features au LightGBM,
`lag_7`/`lag_14`/`lag_28`, augmenter la profondeur, lancer Optuna, changer de modèle,
la maille 15 min et la maille horaire.

**3. Point d'attention à arbitrer par l'encadrant.** MASE < 1 signifie « meilleur que
le naïf saisonnier », pas « suffisamment fiable pour un usage opérationnel ». Avec un
MAE de 2,5 pour une moyenne journalière de 3,2, l'erreur relative reste de l'ordre de
78 %. Si les critères opérationnels du projet exigent une fiabilité supérieure, la
conclusion doit être l'**exclusion du produit du périmètre de prévision**, et non
l'adoption de MM7. Cet arbitrage n'appartient pas à cette session : il dépend d'un
seuil métier qui n'est pas défini dans `config.yaml`.

**4. Remonter l'anomalie de grille** (date 2025-07-06 absente du jeu de variables
15 min) — voir limite 4.

---

## Vérifications de conformité

- **`config/config.yaml` inchangé** — lu uniquement, via `load_config()`.
- **Folds inchangés** — obtenus par `generer_plis(cfg, serie)`, dates non redéfinies :
  pli 1 2025-10-06 → 11-30, pli 2 12-01 → 2026-01-25, pli 3 01-26 → 03-22, pli 4
  03-23 → 05-17.
- **`charger_test()` jamais appelé** — filtrage sur `echantillon == "train"`, protégé
  par assertion.
- **Test scellé jamais utilisé.**
- **Aucun Optuna.**
- **Aucun entraînement à 15 min, aucun à l'heure** — un seul entraînement de modèle a
  eu lieu dans toute la session : LightGBM V8, à la maille jour, quatre fois (un par
  pli).
- **Aucun fichier officiel modifié** — le seul fichier créé est
  `reports/test_annulation_cash_express.md` ; le script d'expérience est resté dans le
  répertoire temporaire de session, hors du projet.
- **Aucune variante ajoutée après coup** — les neuf variantes V0 à V8 ont toutes été
  exécutées avant toute décision, et le critère a été appliqué tel que pré-enregistré.
