# Phase TESTER — « Alimentation carte Floussy Propre »

Suite de `reports/analyse_floussy_propre.md` (phase ANALYSER).
Méthodologie : COMPRENDRE → ANALYSER → **TESTER** → DÉCIDER.

Périmètre : maille 15 min, développement uniquement. Test scellé jamais ouvert
(`charger_test()` non appelée). Aucun fichier officiel modifié, aucun Optuna.

---

## 1. Objectif

Deux hypothèses issues de la phase ANALYSER :

- **H1** — l'historique ancien de FLOUSSY dégrade la prévision du régime actuel ;
- **H2** — le problème vient de l'échelle **absolue** des features de niveau, qui
  empêche LightGBM de généraliser à une nouvelle échelle.

**Résultat principal : les deux hypothèses sont réfutées par l'expérience.** Et
le diagnostic qui les fondait — « LightGBM sous-prédit parce que le régime de
validation dépasse l'échelle d'entraînement » — est lui aussi contredit par la
mesure. Le détail de la réfutation, et sa cause, occupent l'essentiel de ce
rapport.

---

## 2. Baseline de référence (étape 0)

Reproduction du modèle officiel : mêmes plis, même périmètre
(`produits_servis`), mêmes hyperparamètres `modele_lgbm`, même arrêt anticipé,
mêmes modules (`data_preparation`, `lightgbm_model`, `baseline`).

| Pli | Période validation | MAE | RMSE | Biais moyen | Biais relatif | Réel | Prédit | Ratio vol. | Créneaux | Positifs | Itér. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 2025-10-06 → 11-30 | 0,1115 | 0,2303 | +0,0261 | **+55,4 %** | 252 | 391,5 | 1,554 | 5 346 | 234 | 451 |
| 2 | 2025-12-01 → 2026-01-25 | 0,1907 | 0,3699 | −0,0005 | −0,5 % | 598 | 595,0 | 0,995 | 5 376 | 499 | 471 |
| 3 | 2026-01-26 → 03-22 | 0,2966 | 0,5101 | −0,0104 | −5,2 % | 1 071 | 1 015,4 | 0,948 | 5 356 | 838 | 1 703 |
| 4 | 2026-03-23 → 05-17 | 0,5090 | 0,7972 | −0,0112 | **−2,5 %** | 2 377 | 2 317,3 | 0,975 | 5 350 | 1 549 | 1 171 |

### Ce chiffre contredit la prédiction de la phase ANALYSER

Le rapport ANALYSER annonçait un biais négatif **fort et mécanique** sur les
quatre plis, au motif qu'un modèle à base d'arbres ne peut pas extrapoler et que
la validation est 6,7 à 8,7 fois au-dessus de son entraînement.

La mesure dit autre chose : **−2,5 % de biais au pli 4**, −5,2 % au pli 3, −0,5 %
au pli 2, et une **sur-prévision de +55 %** au pli 1. Il n'y a pas d'effondrement
de la prévision de volume.

L'explication est dans l'architecture du modèle, et elle est vérifiable :

```
Pli 4, FLOUSSY :  moy_672 max en entraînement = 0,3006
                  moy_672 max en validation   = 0,5655
                  → 85 % des lignes de validation sont AU-DESSUS
                    du maximum d'entraînement du produit
```

Mais le modèle n'est pas mono-produit. Sur le même pli :

```
Lignes d'entraînement, TOUS produits confondus, dont moy_672 tombe dans la
plage atteinte par FLOUSSY en validation [0,222 ; 0,565]  →  103 505 lignes
(moy_672 max, tous produits : 223,57)
```

**Les 12 autres produits servis à 15 minutes occupent déjà la plage de niveau
que FLOUSSY atteint en validation.** Les seuils des arbres y sont donc calibrés,
et FLOUSSY hérite d'une correspondance utilisable via ses features de niveau.
L'argument « les arbres n'extrapolent pas » est correct en soi, mais il ne
s'applique pas à un modèle global : ici, FLOUSSY n'a pas besoin d'extrapoler, il
lui suffit d'atterrir dans une région de l'espace des variables que d'autres
produits ont déjà peuplée.

C'est la découverte centrale de cette phase, et elle invalide le raisonnement qui
motivait H1 et H2.

---

## 3. Protocole expérimental

Banc d'essai en fichiers temporaires (`_harness_floussy.py`, `_exp_*.py`, non
versionnés), important les modules **officiels** sans les modifier. Toute
variante agit sur une copie profonde de la configuration
(`copy.deepcopy(config)`) ou sur une copie du jeu en mémoire.

Garde-fous programmés, vérifiés à chaque pli de chaque variante :

- `assert travail['date'].max() < date_debut_test` — aucune ligne du test scellé ;
- `assert entr['date'].max() < valid['date'].min()` — antériorité stricte de
  l'entraînement sur la validation ;
- la troncature ne touche **jamais** la fin de la fenêtre d'entraînement : elle
  coupe le début, relativement à `fin_entrainement` du pli courant.

Métriques calculées sur les seules lignes FLOUSSY à cible connue (les créneaux
masqués `pd.NA` sont exclus, jamais assimilés à des zéros).

Conformément au diagnostic ANALYSER, **le MASE agrégé n'est pas utilisé** et les
résultats sont rapportés pli par pli, le pli 4 faisant office de juge principal.

---

## 4. Expérience 1A — troncature globale

Même fenêtre appliquée à **tous** les produits du modèle.

| Variante | MAE p1 | MAE p2 | MAE p3 | **MAE p4** | Gain p4 | Ratio vol. p4 | Biais rel. p4 |
|---|---|---|---|---|---|---|---|
| Baseline | 0,1115 | 0,1907 | 0,2966 | **0,5090** | — | 0,975 | −2,5 % |
| 360 j | 0,1115 | 0,1907 | 0,2985 | **0,5086** | −0,08 % | 0,977 | −2,3 % |
| 180 j | 0,1139 | 0,1891 | 0,2903 | **0,5024** | −1,29 % | **0,902** | **−9,8 %** |
| 90 j | 0,1226 | 0,1746 | 0,2866 | **0,5061** | −0,57 % | **0,901** | **−9,9 %** |

Lecture :

- **360 j est un quasi-témoin** : aux plis 1 et 2 l'entraînement ne fait que 263
  et 319 jours, la coupe ne retire donc rien. Résultat identique, comme attendu.
- **180 j et 90 j améliorent le MAE de 0,6 à 1,3 % au pli 4, mais dégradent le
  biais de −2,5 % à −10 %.** Le gain n'est pas monotone en fonction de la
  longueur (180 j fait mieux que 90 j), ce qui est déjà un signe de bruit.
- Aux plis 1 et 2, la troncature **dégrade** franchement (+2,1 % et +9,9 % de MAE
  au pli 1).

C'est le cas de figure que le critère de décision qualifie de signal incomplet.
Il est ici pire qu'incomplet : le gain de MAE s'accompagne d'une **aggravation**
de la sous-prévision. Sur une série à 73 % de zéros, prédire plus bas réduit
mécaniquement l'erreur absolue — le MAE est minimisé par la médiane
conditionnelle, qui vaut 0 sur ce produit. Le gain est obtenu pour la mauvaise
raison.

---

## 5. Expérience 1B — troncature FLOUSSY seul (obligatoire)

Historique complet pour les 12 autres produits ; fenêtre tronquée pour FLOUSSY
seul. C'est l'expérience qui sépare « moins de données anciennes pour FLOUSSY »
de « moins de données pour tout le modèle ».

| Variante | MAE p1 | MAE p2 | MAE p3 | MAE p4 | Ratio vol. p4 | Biais rel. p4 |
|---|---|---|---|---|---|---|
| Baseline | 0,1115 | 0,1907 | 0,2966 | 0,5090 | 0,9749 | −2,51 % |
| FLOUSSY 360 j | 0,1115 | 0,1907 | 0,2966 | 0,5090 | 0,9749 | −2,51 % |
| FLOUSSY 180 j | 0,1115 | 0,1907 | 0,2966 | 0,5090 | 0,9749 | −2,51 % |
| FLOUSSY 90 j | 0,1115 | 0,1907 | 0,2966 | 0,5090 | 0,9749 | −2,51 % |

**Résultat : identité exacte, au dernier chiffre, sur les quatre plis et les
trois fenêtres.**

Ce n'est pas un bug du banc d'essai. La troncature a été vérifiée
indépendamment :

| Pli | Fenêtre | Lignes FLOUSSY | Jours FLOUSSY | Lignes autres produits |
|---|---|---|---|---|
| 4 | complet | 41 280 | 431 | 1 519 875 |
| 4 | 180 j | **17 248** | 180 | 1 519 875 (inchangé) |
| 4 | 90 j | **8 632** | 90 | 1 519 875 (inchangé) |

Au pli 4, la variante 90 j retire **32 648 lignes FLOUSSY sur 41 280** — soit 79 %
de l'historique du produit — sans déplacer le MAE d'un dix-millième.

### Interprétation

Les lignes anciennes de FLOUSSY **n'ont aucune influence sur le modèle**, ni
favorable ni défavorable. Trois raisons cumulatives :

1. elles pèsent 1,6 % à 2,7 % des lignes d'entraînement du pli (41 280 sur
   1 561 155 au pli 4) ;
2. elles sont à 99,4 % nulles (régimes A et B, cf. ANALYSER §5) ;
3. avec `min_data_in_leaf: 200`, elles ne peuvent créer aucune feuille propre :
   elles sont absorbées dans des feuilles dominées par d'autres produits.

**H1 est réfutée.** Et pour une raison plus instructive que si elle avait été
simplement fausse : l'hypothèse supposait que ces données *tiraient le modèle
vers le bas*. En réalité elles ne font rien. L'effet observé en 1A ne venait donc
pas de FLOUSSY, mais de la troncature appliquée aux **autres** produits — et cet
effet-là est défavorable au biais.

Sans l'expérience 1B, le résultat de 1A aurait été lu comme « couper l'historique
de FLOUSSY aide un peu », ce qui est faux dans les deux termes.

---

## 6. Features relatives (H2)

### 6.1 Formules employées

Toutes en passe strict. `moy_672` est vérifiée `shift(1).rolling(672).mean()`
(audit ANALYSER §13 : corrélation 0,99993 avec la reconstruction indépendante).

```
den(t)  = moy_672(t)  si moy_672(t) > 1e-3,  sinon NaN
r_X(t)  = X(t) / den(t)     pour X ∈ {lag_1, lag_2, lag_4, moy_4, moy_24, moy_96}
niveau_recent(t) = moy_672(t)
```

Convention `moy_672 = 0` → **NaN** et non 0 : LightGBM gère nativement le
manquant, alors qu'un 0 serait une valeur numérique fausse (un ratio indéfini
n'est pas un ratio nul). Aucune statistique de validation n'entre dans le calcul.

- **2A** : les six ratios sont **ajoutés** aux features absolues.
- **2B** : les six ratios **remplacent** leurs versions absolues (`moy_672` reste,
  comme unique porteuse d'échelle), via `colonnes_exclues` sur la copie de config.

### 6.2 Variante 2C — offset Poisson (implémentation exacte)

Le pipeline le permet proprement : LightGBM 4.7 accepte `init_score`, et sous
perte de Poisson à lien log il modélise

```
log(mu_i) = init_score_i + F(x_i)
```

Poser `init_score_i = log(moy_672_i)` est donc un **offset au sens strict**, pas
une approximation. Le modèle prédit un multiplicateur du niveau récent.

Ce script n'appelle pas `lgbm.entrainer()` (qui ne transmet pas `init_score`),
mais reprend exactement ses conventions : mêmes colonnes explicatives, mêmes
catégorielles, mêmes hyperparamètres, même arrêt anticipé, même filtrage de
périmètre et de cible non nulle. Prédiction reconstituée par
`exp(raw_score + offset)`.

Plancher pour `moy_672 ≤ 0` : plus petite valeur strictement positive observée à
l'**entraînement** du pli (jamais la validation).

### 6.3 Résultats

| Variante | MAE p1 | MAE p2 | MAE p3 | **MAE p4** | Gain p4 | Ratio vol. p4 | Biais rel. p4 |
|---|---|---|---|---|---|---|---|
| Baseline | 0,1115 | 0,1907 | 0,2966 | **0,5090** | — | 0,975 | −2,5 % |
| 2A ratios ajoutés | 0,1174 | 0,1946 | 0,2972 | **0,5092** | +0,05 % | 0,970 | −3,0 % |
| 2B ratios remplacent | 0,1209 | 0,1969 | 0,3021 | **0,5106** | +0,32 % | 0,976 | −2,4 % |
| 2C offset Poisson | **0,0748** | **0,1761** | **0,2934** | **0,5010** | **−1,56 %** | **0,932** | **−6,8 %** |

- **2A n'apporte rien** au pli 4 (+0,05 %) et dégrade les plis 1-2. Six colonnes
  de bruit répondant à un problème qui ne se pose pas.
- **2B dégrade les quatre plis.** C'est le test le plus direct de H2, et il est
  négatif.
- **2C obtient le meilleur MAE des quatre plis**, spectaculairement au pli 1
  (−32,9 %) — mais en **échangeant du MAE contre de la sous-prévision** : le biais
  relatif du pli 4 passe de −2,5 % à −6,8 %, et le pli 1 sous-prédit d'un tiers
  (ratio 0,673) là où la baseline sur-prédisait.

**H2 est réfutée dans ses variantes 2A et 2B.** 2C améliore réellement le MAE,
mais son mécanisme est explicite : ancrer la prévision sur `log(moy_672)` produit
des prévisions plus basses et plus lisses, ce qui minimise l'erreur absolue sur
une série majoritairement nulle tout en manquant les pics qui portent le volume.
Il optimise la métrique au détriment de l'objectif métier.

---

## 7. Comparaison des stratégies — pli 4, trié par MAE

| Variante | MAE | Gain % | RMSE | Biais rel. | Ratio vol. | Prédit | max prédit | Itér. |
|---|---|---|---|---|---|---|---|---|
| 2C offset Poisson | **0,5010** | −1,56 | 0,7964 | −6,8 % | 0,932 | 2 214,8 | 1,81 | 1 421 |
| 1A global 180 j | 0,5024 | −1,29 | 0,8012 | −9,8 % | 0,902 | 2 143,8 | 2,31 | 1 013 |
| 1A global 90 j | 0,5061 | −0,57 | 0,8037 | −9,9 % | 0,901 | 2 140,7 | 2,59 | 465 |
| 3 180 j global + ratios | 0,5072 | −0,36 | 0,8008 | −8,3 % | 0,917 | 2 179,4 | 2,22 | 785 |
| 1A global 360 j | 0,5086 | −0,08 | 0,7968 | −2,3 % | 0,977 | 2 321,3 | 2,58 | 1 253 |
| **Baseline** | **0,5090** | **0,00** | **0,7972** | **−2,5 %** | **0,975** | 2 317,3 | 2,90 | 1 171 |
| 1B FLOUSSY 360/180/90 j | 0,5090 | 0,00 | 0,7972 | −2,5 % | 0,975 | 2 317,3 | 2,90 | 1 171 |
| 2A ratios ajoutés | 0,5092 | +0,05 | 0,7970 | −3,0 % | 0,970 | 2 305,3 | 2,54 | 1 249 |
| 3 (combinaisons FLOUSSY) | 0,5092 | +0,05 | 0,7970 | −3,0 % | 0,970 | 2 305,3 | 2,54 | 1 249 |
| 2B ratios remplacent | 0,5106 | +0,32 | 0,7998 | −2,4 % | 0,976 | 2 319,9 | 4,73 | 2 131 |

**Toutes les variantes tiennent dans une fourchette de MAE de 1,9 %** (0,5010 à
0,5106). Et la corrélation est frappante : **les variantes qui gagnent en MAE sont
exactement celles qui perdent en ratio de volume.** Les deux meilleures en MAE
(2C : 0,932 ; 180 j : 0,902) sont les deux pires en biais.

Réponse à la question de l'étape 3 : **D — aucune solution n'est réellement
satisfaisante**, au sens du critère de décision qui exige simultanément un
meilleur MAE, un biais réduit et un volume rapproché. Aucune variante ne réunit
les trois.

---

## 8. Robustesse multi-seeds

5 graines (42, 7, 123, 2024, 99) × 3 variantes × 4 plis = 60 entraînements.

**MAE moyen ± écart-type inter-graines :**

| Variante | Pli 1 | Pli 2 | Pli 3 | **Pli 4** |
|---|---|---|---|---|
| Baseline | 0,10996 ± 0,00223 | 0,19050 ± 0,00079 | 0,29863 ± 0,00061 | **0,50889 ± 0,00050** |
| 1B FLOUSSY 180 j | 0,10996 ± 0,00223 | 0,19050 ± 0,00079 | 0,29863 ± 0,00061 | **0,50889 ± 0,00050** |
| 2A ratios ajoutés | 0,11918 ± 0,00086 | 0,19228 ± 0,00069 | 0,29903 ± 0,00109 | **0,50854 ± 0,00048** |

**Pli 4, dispersion inter-graines :**

| Variante | MAE moy. | σ MAE | Ratio vol. moy. | σ ratio | Biais rel. moy. | σ biais |
|---|---|---|---|---|---|---|
| Baseline | 0,50889 | 0,00050 | 0,97646 | 0,00285 | −2,354 % | 0,285 pt |
| 1B FLOUSSY 180 j | 0,50889 | 0,00050 | 0,97646 | 0,00285 | −2,354 % | 0,285 pt |
| 2A ratios ajoutés | 0,50854 | 0,00048 | 0,96786 | 0,00504 | −3,214 % | 0,504 pt |

### Ce que cela impose comme lecture

L'écart-type inter-graines du MAE au pli 4 vaut **0,0005**, soit **0,10 %** du
niveau. Le seuil de significativité pratique (2σ) est donc d'environ **0,2 %**.

Conséquences directes sur la lecture du §7 :

- **2C (−1,56 %) et 1A 180 j (−1,29 %) dépassent le bruit** : ces gains de MAE
  sont réels, pas des artefacts de graine.
- **2A (+0,05 %), 2B (+0,32 %) et 1A 360 j (−0,08 %) sont dans ou au ras du
  bruit** : aucun ne peut être présenté comme une différence certaine.
- **1B reste une identité exacte sur les 5 graines** — la variance inter-graines
  de 1B est rigoureusement celle de la baseline (mêmes valeurs à 5 décimales sur
  les 4 plis), ce qui confirme que la troncature FLOUSSY seul ne perturbe même pas
  le tirage aléatoire du modèle. C'est la démonstration la plus forte que ces
  lignes n'entrent dans aucun découpage.

Les gains réels (2C, 180 j) restent donc établis — mais ce sont précisément ceux
qui dégradent le biais.

---

## 9. Baselines (étape 4)

Toutes en passe strict, sur les mêmes plis. Formule de la baseline à facteur de
croissance, entièrement passée à l'instant t :

```
base(t)   = moyenne des 4 occurrences hebdomadaires précédentes du même créneau
          = mean( y[t−672], y[t−1344], y[t−2016], y[t−2688] )
récent(t) = mean( y[t−1344 … t−1] )        (14 jours précédents)
ancien(t) = mean( y[t−2688 … t−1345] )     (14 jours d'avant)
g(t)      = clip( récent(t) / ancien(t), 0,5, 3,0 )
pred(t)   = base(t) × g(t)
```

Le clip borne le facteur : sans lui, un dénominateur proche de zéro au sortir de
la dormance produirait des facteurs de plusieurs centaines.

**MAE par pli :**

| Baseline | p1 | p2 | p3 | **p4** | Ratio vol. p4 |
|---|---|---|---|---|---|
| **LightGBM (référence)** | 0,1115 | 0,1907 | 0,2966 | **0,5090** | 0,975 |
| moyenne même créneau 28 j | 0,0807 | 0,1751 | 0,2996 | **0,5219** | 0,870 |
| moyenne mobile 4 sem. (barre métier) | 0,0793 | 0,1728 | 0,2914 | **0,5347** | 0,838 |
| moyenne même créneau 7 j | 0,0857 | 0,1898 | 0,3041 | **0,5384** | 0,968 |
| mm4s × facteur de croissance | 0,0889 | 0,2000 | 0,3168 | **0,5651** | 0,987 |
| créneau 7 j × facteur de croissance | 0,0987 | 0,2338 | 0,3419 | **0,5766** | 1,157 |
| naïf saisonnier 672 | 0,0857 | 0,1899 | 0,3043 | **0,5933** | 0,937 |
| moyenne mobile 96 | 0,0897 | 0,1981 | 0,3282 | **0,6235** | 0,998 |

### Lecture — à signaler explicitement

**Sur le pli 4, LightGBM bat toutes les baselines** — mais de **2,4 %** seulement
face à la moyenne du même créneau sur 28 jours (0,5090 contre 0,5219), et de
4,8 % face à la barre métier officielle (`moyenne_mobile_4s`, 0,5347).

**Sur les plis 1, 2 et 3, plusieurs baselines battent LightGBM** :
au pli 1, `moyenne_mobile_4s` fait 0,0793 contre 0,1115 pour le modèle, soit
**29 % de mieux** ; au pli 2, 0,1728 contre 0,1907 (−9,4 %) ; au pli 3, 0,2914
contre 0,2966 (−1,8 %). Le modèle ne prend l'avantage que sur le pli le plus
récent et le plus dense.

Ce résultat mérite d'être porté tel quel à l'encadrant : sur FLOUSSY, l'apport de
LightGBM par rapport à une moyenne mobile est **faible et récent**. Il est réel au
pli 4 (2,4 % > seuil de bruit de 0,2 %), mais il ne ressemble pas à l'apport qu'on
attend d'un modèle appris sur 47 variables.

Les baselines à facteur de croissance corrigent bien le **volume** (0,987 et
1,157) mais dégradent le MAE (0,5651 et 0,5766). Elles confirment le compromis
observé partout dans cette phase : sur cette série, suivre le niveau et minimiser
l'erreur absolue sont deux objectifs antagonistes.

---

## 10. Analyse de l'extrapolation — pli 4

```
Pli 4 : train 2025-01-15 → 2026-03-22 | valid 2026-03-23 → 2026-05-17

FLOUSSY entraînement : n=41 280  moy=0,0510  max=5  densité=0,0420
FLOUSSY validation   : n= 5 361  moy=0,4443  max=9  densité=0,2889
                       rapport des niveaux valid/train : ×8,70
```

Le rapport diminue si l'on raccourcit la fenêtre, sans jamais disparaître :

| Fenêtre d'entraînement FLOUSSY | Moyenne | Max | Densité | Rapport valid/train |
|---|---|---|---|---|
| complet (431 j) | 0,0510 | 5 | 0,0420 | ×8,70 |
| 360 j | 0,0591 | 5 | 0,0486 | ×7,51 |
| 180 j | 0,1130 | 5 | 0,0924 | ×3,93 |
| 90 j | 0,1758 | 5 | 0,1386 | ×2,53 |

**Distribution des prédictions sur le pli 4 :**

| Variante | max réel | max prédit | q99 prédit | moy réelle | moy prédite | % préd > 1 | % réel > 1 | % préd > 2 | % réel > 2 |
|---|---|---|---|---|---|---|---|---|---|
| Baseline | 9 | 2,90 | 1,449 | 0,4443 | 0,4331 | 8,15 | 10,17 | 0,094 | 3,215 |
| 1B FLOUSSY 180 j | 9 | 2,90 | 1,449 | 0,4443 | 0,4331 | 8,15 | 10,17 | 0,094 | 3,215 |
| 1A global 180 j | 9 | 2,31 | 1,359 | 0,4443 | 0,4007 | 7,33 | 10,17 | 0,075 | 3,215 |
| 2A ratios | 9 | 2,54 | 1,415 | 0,4443 | 0,4309 | 7,87 | 10,17 | 0,037 | 3,215 |

### Conclusion de l'analyse d'extrapolation

L'hypothèse « LightGBM sous-prédit parce que le régime de validation dépasse
l'échelle observée en entraînement » est **partiellement vraie mais mal située** :

- **Vraie sur les valeurs extrêmes.** Le maximum prédit plafonne à 2,90 contre 9
  observé, et le modèle ne produit quasiment aucune prévision au-dessus de 2
  (0,094 % des créneaux) là où 3,215 % du réel les dépasse. La compression du haut
  de la distribution est bien réelle.
- **Fausse sur le niveau moyen.** La moyenne prédite (0,4331) reproduit la moyenne
  réelle (0,4443) à 2,5 % près, malgré un rapport valid/train de ×8,70. Le modèle
  suit le niveau.

Le modèle ne rate donc pas *l'échelle*, il rate la *queue de distribution*. Ce
n'est pas un défaut d'extrapolation du niveau — que le caractère multi-produits
compense — mais un lissage des pics, comportement attendu d'une perte de Poisson
sur données bruitées. Aucune des variantes testées ne le corrige : elles réduisent
toutes le maximum prédit (2,31 à 2,90) au lieu de l'augmenter.

---

## 11. Résultats détaillés par pli

Fichiers produits (temporaires, non versionnés) :
`_exp_floussy_consolide.csv`, `_exp_floussy_baselines.csv`,
`_exp_floussy_seeds.csv`, `_exp_floussy_extrapolation.csv`.

**Gain de MAE en % vs baseline (négatif = mieux) — seuil de bruit 2σ ≈ 0,2 % :**

| Variante | Pli 1 | Pli 2 | Pli 3 | Pli 4 |
|---|---|---|---|---|
| 1A global 360 j | 0,00 | 0,00 | +0,64 | −0,08 |
| 1A global 180 j | +2,11 | −0,83 | −2,12 | **−1,29** |
| 1A global 90 j | +9,90 | −8,44 | −3,36 | −0,57 |
| 1B FLOUSSY 360 j | 0,00 | 0,00 | 0,00 | 0,00 |
| 1B FLOUSSY 180 j | 0,00 | 0,00 | 0,00 | 0,00 |
| 1B FLOUSSY 90 j | 0,00 | 0,00 | 0,00 | 0,00 |
| 2A ratios ajoutés | +5,25 | +2,05 | +0,21 | +0,05 |
| 2B ratios remplacent | +8,38 | +3,22 | +1,87 | +0,32 |
| 2C offset Poisson | **−32,91** | **−7,68** | −1,09 | **−1,56** |
| 3 180 j global + ratios | +2,24 | +0,15 | −1,66 | −0,36 |
| 3 180/90 j FLOUSSY + ratios | +5,25 | +2,05 | +0,21 | +0,05 |

**Ratio volume prédit/réel :**

| Variante | Pli 1 | Pli 2 | Pli 3 | Pli 4 |
|---|---|---|---|---|
| Baseline / 1B (toutes fenêtres) | 1,554 | 0,995 | 0,948 | 0,975 |
| 1A global 360 j | 1,554 | 0,995 | 0,962 | 0,977 |
| 1A global 180 j | 1,610 | 0,965 | 0,864 | 0,902 |
| 1A global 90 j | 1,817 | 0,798 | 0,822 | 0,901 |
| 2A ratios ajoutés | 1,692 | 1,038 | 0,945 | 0,970 |
| 2B ratios remplacent | 1,780 | 1,077 | 0,987 | 0,976 |
| 2C offset Poisson | 0,673 | 0,837 | 0,927 | 0,932 |

---

## 12. Discussion

### Pourquoi le diagnostic ANALYSER a manqué sa cible

Le rapport ANALYSER décrivait FLOUSSY correctement : croissance réelle (×9,5),
historique non représentatif en niveau, features effectivement absolues, folds
non comparables. **Toutes ces observations sont confirmées.**

L'erreur est dans l'inférence : le rapport raisonnait comme si FLOUSSY était
modélisé **seul**. Sous cette hypothèse, la chaîne « croissance → validation
hors plage d'entraînement → arbres incapables d'extrapoler → biais négatif fort »
est correcte. Mais `perimetre_entrainement["15min"] = "produits_servis"` place
FLOUSSY dans un modèle global à 13 produits, où d'autres séries occupent déjà la
plage de niveau visée. Le maillon « hors plage d'entraînement » est faux au
niveau du **modèle**, alors même qu'il est vrai au niveau du **produit**.

C'est la leçon méthodologique de cette phase : sur un modèle global, un
diagnostic univarié peut être entièrement juste sur la série et néanmoins sans
portée sur la prévision. Le rapport ANALYSER avait d'ailleurs entrevu ce point
(§12, « FLOUSSY bénéficie de la forme apprise sur les 12 autres produits ») mais
l'avait traité comme une nuance, non comme le facteur dominant qu'il est.

### Le compromis MAE / volume est structurel

Sur les 13 variantes et 8 baselines testées, la relation est systématique : ce
qui améliore le MAE dégrade le ratio de volume. Ce n'est pas une coïncidence
mais une propriété de la série — 73 % de zéros au pli 4, médiane conditionnelle à
1 — où le MAE est minimisé par une prévision basse tandis que le volume exige de
placer correctement des pics rares.

Tant que le MAE reste la métrique d'arbitrage, **toute optimisation poussera vers
la sous-prévision**. C'est une limite du protocole d'évaluation appliqué à ce
produit, pas une limite des variantes testées.

### Ce qui n'a pas été testé et pourrait l'être

L'étape 5 (maille 15 min vs heure) n'a pas été refaite : les résultats
précédents (écart de 1,78 %) combinés au seuil de bruit mesuré ici (0,2 % inter-
graines, mais dispersion inter-plis bien supérieure) et à la structure
intra-horaire plate (ANALYSER §9, χ² p = 0,298) suffisent à conclure que la maille
n'est pas le levier. Le refaire aurait consommé du temps sans changer la décision.

---

## 13. Recommandation

### Réponses aux questions posées

**1. Quelle stratégie donne les meilleurs résultats sur le régime récent ?**
Sur le seul MAE du pli 4, **2C (offset Poisson)** : 0,5010, soit −1,56 %, au-dessus
du seuil de bruit. Mais elle dégrade le biais de −2,5 % à −6,8 %. Sur le critère
complet (MAE + biais + volume), **aucune variante ne bat la baseline**.

**2. La réduction de l'historique améliore-t-elle réellement FLOUSSY ?**
**Non.** Troncature FLOUSSY seul : identité exacte sur 3 fenêtres × 4 plis × 5
graines. Troncature globale : gain de MAE de 1,3 % au prix d'un biais qui passe de
−2,5 % à −9,8 %, et cet effet vient des autres produits, pas de FLOUSSY.

**3. Les features relatives corrigent-elles le problème d'extrapolation ?**
**Non — et il n'y a pas de problème d'extrapolation du niveau à corriger.** 2A est
dans le bruit (+0,05 %), 2B dégrade (+0,32 %). 2C améliore le MAE mais en
sous-prédisant davantage. Le vrai défaut est la compression de la queue de
distribution (max prédit 2,90 contre 9 réel), qu'aucune variante n'améliore.

**4. Faut-il utiliser complet / 360 / 180 / 90 j / features relatives /
combinaison ?**
**Historique complet, sans features relatives** — c'est-à-dire la configuration
actuelle. Aucune alternative ne satisfait le critère de décision, et la troncature
propre à FLOUSSY est démontrée sans effet d'aucune sorte.

**5. Le modèle bat-il les baselines simples ?**
**Au pli 4 seulement, et de peu** : 0,5090 contre 0,5219 pour la moyenne du même
créneau sur 28 jours (2,4 %) et 0,5347 pour la barre métier (4,8 %). **Aux plis 1,
2 et 3, il est battu** — au pli 1, `moyenne_mobile_4s` fait 29 % de mieux. À
signaler explicitement à l'encadrant.

**6. Le modèle est-il suffisamment bon pour conserver FLOUSSY à 15 min ?**
Sur les éléments disponibles, **oui, mais l'argument est faible**. La maille n'est
pas le facteur limitant (structure intra-horaire plate et stable, écart 15 min vs
heure de 1,78 %), le modèle bat les baselines sur le régime récent, et le biais de
volume au pli 4 est de −2,5 %, ce qui est exploitable. Ce qui est fragile n'est pas
la maille mais **l'ampleur de l'apport du modèle**.

**7. Si aucune stratégie n'est satisfaisante, quelle alternative tester ensuite ?**
Voir ci-dessous.

### Recommandation formelle

> **A — LGBM 15 min actuel**, conservé sans modification.

Justification par les résultats : les deux hypothèses testées sont réfutées
(H1 : effet nul démontré sur 60 entraînements ; H2 : dans le bruit ou dégradant) ;
la seule variante qui améliore réellement le MAE (2C, −1,56 %) échoue sur le biais
et le volume, qui sont les deux autres branches du critère de décision ; et la
configuration actuelle est celle qui **prédit le volume le plus juste** au pli 4
(ratio 0,975, meilleur que toutes les variantes sauf 1A 360 j à 0,977, lui-même
dans le bruit sur le MAE).

Ne rien changer est ici un résultat expérimental, pas un défaut d'ambition : trois
familles de leviers ont été testées et mesurées, et aucune ne justifie une
modification.

### Réserves à porter à la décision

1. **L'apport du modèle sur FLOUSSY est faible** (2,4 % sur la meilleure baseline
   au pli 4, et négatif sur les plis 1-3). Si l'encadrant attend un gain net,
   FLOUSSY ne le fournit pas.
2. **Le MAE est une métrique d'arbitrage inadaptée à ce produit.** Toutes les
   optimisations qu'il récompense vont vers la sous-prévision. Une métrique
   d'arbitrage explicitement pondérée sur le volume changerait le classement.
3. **Le régime continue d'évoluer** (densité +69,7 % sur les 60 derniers jours du
   développement, ANALYSER §6). Les conclusions valent pour le régime observé
   jusqu'au 2026-05-17 ; elles devront être revérifiées sur le test scellé lors de
   l'évaluation finale.

### Expériences suivantes suggérées (non exécutées)

- **Métrique d'arbitrage alternative** : rejouer le classement du §7 sous une perte
  pondérée par le volume ou sous la déviance de Poisson, pour vérifier si 2C reste
  en tête ou si la baseline le redevient. C'est la piste la plus prometteuse, car
  elle attaque la cause identifiée du compromis.
- **Traitement de la queue de distribution** : le seul défaut réel et non corrigé
  est le plafonnement des prévisions à 2,90 contre 9 observé. Une variante
  Tweedie, ou un objectif quantile élevé, mérite un test.
- **Ne pas refaire** : fenêtres d'historique (réfuté), ratios (réfuté), maille
  (non déterminant).

---

**Aucune décision définitive n'est prise sur FLOUSSY. Aucun fichier officiel du
projet n'a été modifié : ni `config.yaml`, ni le modèle, ni les features, ni les
hyperparamètres, ni les plis. Le test scellé n'a pas été ouvert.**
