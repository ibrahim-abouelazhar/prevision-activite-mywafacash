# Ablation ciblée — variables de dynamique récente (LightGBM Poisson 15 min)

**Stage PFA Wafacash Maroc — prévision de l'activité MyWafacash multi-produits**

**Une seule question :** donner explicitement au LightGBM Poisson l'information
de *dynamique récente* améliore-t-il ses performances à 15 minutes ?

> **Réponse : non.** Aucune des trois variantes n'apporte de gain exploitable.
> Le meilleur résultat (B2) gagne **0,068 %** de MAE — trente fois sous le seuil
> de signal modeste du projet — perd 6 fenêtres sur 11, et dégrade deux produits
> hors zone morte. L'hypothèse du retard de phase est **infirmée comme levier**,
> tout en restant vraie comme description.

---

## 1. Objectif et hypothèse

L'analyse d'erreurs (`reports/analyse_erreurs_lightgbm_15min.md`) avait établi
que le modèle est un extrapolateur de très court terme — `lag_1` et `moy_4`
concentrent 92,6 % du gain — et qu'il réagit avec un pas de retard :

```
corr(prévu, lag_1) = 0,988   >   corr(prévu, réel) = 0,970
biais en montée   = −3,347
biais en descente = +2,671
```

**Hypothèse testée :** « Le modèle manque d'une information explicite sur la
dynamique récente et réagit avec retard aux changements de régime. » Les
47 variables fournissent des *niveaux* et des *moyennes*, jamais une *dérivée* ;
l'hypothèse était qu'un arbre reconstruit mal une différence par seuils
successifs, et qu'il fallait la lui donner.

---

## 2. Divergence de baseline — résolue, et plus profonde qu'annoncé

Le projet publiait deux MAE pour « le » LightGBM Poisson 15 min : **2,402734**
(étape 10) et **2,421752** (étape 12). La divergence est résolue **sans nouvelle
expérience**, par lecture du code et des artefacts.

### Ce qui a été éliminé par la mesure

| Hypothèse | Vérification | Verdict |
|---|---|---|
| Données différentes | `n_evalues` et `volume_reel` identiques sur les **141** couples produit × fenêtre | écartée |
| Fenêtres différentes | 11 fenêtres, `n_total` identique par fenêtre | écartée |
| Périmètre d'évaluation | 13 produits actifs à leur maille des deux côtés | écartée |
| Agrégation | même `_actifs`, même moyenne non pondérée | écartée |

### Les deux causes réelles

**Cause 1 — le périmètre d'entraînement.** Changé par la décision D-059, visible
dans `git diff config/config.yaml` :

```diff
   perimetre_entrainement:
-    "15min": "tous_sauf_batch"     # étape 10
+    "15min": "produits_servis"     # étape 12
```

| Périmètre | Lignes d'entraînement | Produits |
|---|---|---|
| `tous_sauf_batch` (étape 10) | **1 685 157** | 40 |
| `produits_servis` (étape 12) | **605 514** | 13 |

Un facteur **2,8**. Le périmètre d'*évaluation* est resté identique (13 produits),
ce qui rend les deux tableaux d'apparence comparable alors que les modèles ne le
sont pas.

**Cause 2 — la métrique d'arrêt anticipé.** L'étape 10 force `metric="l1"` dans
[`config_variante`](../src/models/run_backtest_amelioration_15min.py) (ligne 131).
`modele_lgbm` ne déclare **aucune** clé `metric` : l'étape 12 utilise donc la
métrique par défaut de l'objectif, la déviance de Poisson. Les deux campagnes
s'arrêtaient sur des critères différents.

> *Note de méthode.* Cette seconde cause avait été manquée dans mon premier
> diagnostic : la clé `metric: "l1"` visible dans `config.yaml` appartient à la
> section `modele_final`, non à `modele_lgbm`. Elle a été trouvée en écrivant le
> test `test_metrique_arret_inchangee`, qui a échoué sur un `KeyError`.

### Baseline retenue

**2,421752 (étape 12)** — la seule cohérente avec `config.yaml` dans son état
actuel, que le protocole interdit de modifier.

Elle n'a toutefois **pas servi de point de comparaison** : B0 a été rejoué dans
le protocole exact des variantes, et c'est à lui que B1/B2/B3 sont comparés. La
valeur historique n'est qu'un contrôle de fidélité — **exactement retombé** :

```
B0 rejoué = 2.421752   |   étape 12 = 2.421752   |   écart = 0.00e+00
```

> **Conséquence pour le mémoire, hors périmètre de cette expérience.** La valeur
> 2,4027 n'est comparable ni à l'étape 11 ni à l'étape 12. Les modèles
> Tweedie 1.1 / 1.5 / 1.7 et XGBoost Poisson de l'étape 11 sont dans le même cas
> et doivent être revérifiés avant publication — d'autant que les
> hyperparamètres ont été écartés pour un écart de +0,06 %, soit treize fois
> plus petit que la divergence de baseline elle-même.

---

## 3. Protocole

**Identique entre les quatre variantes** — jeu chargé une seule fois et partagé :
mêmes 11 fenêtres (28 j, pas 28 j, historique initial 180 j), périmètre
`produits_servis` (13 produits), graine 42, `objective: poisson`, plafond
`num_boost_round: 3000`, arrêt anticipé sur la fenêtre de validation réelle,
`filtrer_validation=True`, même module `metrics`, même dénominateur de MASE.

**Seule différence — les colonnes explicatives :**

| Variante | Variables | Ajout |
|---|---|---|
| B0 | **47** | — (référence) |
| B1 | **48** | `delta_lag = lag_1 − lag_2` |
| B2 | **48** | `delta_mean = lag_1 − moy_4` |
| B3 | **49** | les deux |

Aucune variable existante retirée ni modifiée. Les ajouts sont injectés dans une
**copie en mémoire** : ni `features_15min.parquet` ni le pipeline de variables ne
sont touchés.

**Différence assumée et mesurée.** L'arrêt anticipé converge à un nombre
d'itérations différent selon la variante — c'est le dispositif de référence du
projet (D-058), conservé tel quel. Les variantes ne diffèrent donc pas seulement
par leurs variables, mais aussi par un budget d'itérations qui en est la
conséquence :

| Variante | Itérations retenues sur les 11 fenêtres |
|---|---|
| B0 | 1308, 885, 686, 411, 705, 889, 416, **2111**, 182, 1135, 1599 |
| B1 | 1082, 875, 717, 362, 946, 884, 412, **798**, 149, 1131, 1749 |
| B2 | 1188, 931, 1209, 356, 840, 659, 398, **1411**, 151, 1083, 1570 |
| B3 | 1112, 940, 739, 379, 1146, 886, 343, **1173**, 147, 1277, 1924 |

L'écart le plus frappant est la fenêtre 8 : B0 s'arrête à 2111 itérations, B1 à
798. Ce point est repris en section 8.

---

## 4. Vérification anti-fuite

Les deux variables sont des différences de colonnes déjà validées en passe
stricte. Trois contrôles indépendants, exécutés **avant** tout apprentissage :

**1. Conformité à la définition** — `delta_lag` et `delta_mean` valent
exactement leur formule annoncée, à la précision machine.

**2. Troncature** (exigence du §5) — l'historique est tronqué au 2025-12-25 et
les variables reconstruites : les **1 232 356** valeurs antérieures sont
strictement identiques. Une construction regardant le futur aurait changé le
passé.

**3. Reconstruction en passe stricte** — les sources `lag_1`, `lag_2`, `moy_4`
sont recalculées depuis `nb_transactions` selon la définition du pipeline
(`groupby(produit)` puis `shift`, `shift(1)` **avant** `rolling`) et comparées
aux colonnes fournies.

| Variable | Lignes comparées | Divergences | Part |
|---|---|---|---|
| `lag_1` | 1 755 866 | 208 | 0,0118 % |
| `lag_2` | 1 755 824 | 421 | 0,0240 % |
| `moy_4` | 1 756 515 | 960 | 0,0547 % |

Ces divergences **ne sont pas des fuites** : elles correspondent aux ruptures de
grille (sauts de slot de 5 à 15) créées par le filtre d'anomalies, appliqué
*après* la construction des variables. Aux points de rupture, la ligne
précédente du jeu filtré n'est plus l'instant précédent. Le seuil de tolérance
est fixé à 1 % ; une vraie fuite touche la quasi-totalité des lignes, pas 0,01 %.

**Contrôle du contrôle.** Un garde-fou qu'on n'a jamais vu échouer ne prouve
rien. Trois fuites sont injectées volontairement dans la suite de tests, et
chacune **doit** faire échouer la vérification :

| Fuite injectée | Détectée par |
|---|---|
| `shift(-1)` — décalage inversé | corrélation au futur + reconstruction |
| variable = cible recopiée | reconstruction en passe stricte |
| moyenne globale de l'historique | troncature |

> La première version de ce garde-fou **ne détectait aucune de ces trois
> fuites** : elle comparait des colonnes déjà calculées, identiques par
> construction après filtrage. C'est le test-piège qui l'a révélé, et le
> contrôle a été réécrit en conséquence.

**Test scellé** — `charger_test` n'est jamais appelé (vérifié par analyse de
l'arbre syntaxique, pas par recherche textuelle) ; `_verifier_hors_test`
s'applique au développement, au jeu de travail, puis à l'entraînement et à la
validation de chaque fenêtre de chaque variante ; contrôle final sur les
prévisions écrites :

```
max(date) = 2026-05-17 < 2026-05-18   ✓ test scellé
```

**25 tests** de garde-fous passent (`tests/test_ablation_dynamique.py`).

---

## 5. Résultats globaux

| Variante | Var. | MAE | MASE | RMSSE | RMSE | Biais | Gain MAE | Fen. G/P | Prod. A/D/É | p (signe) | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **B0** | 47 | **2,42175** | 0,86298 | 1,59532 | 5,29880 | −0,10165 | — | — | — | — | référence |
| B1 | 48 | 2,42749 | 0,86912 | 1,59312 | 5,31817 | −0,09559 | **−0,237 %** | 4 / 7 | 0 / 2 / 11 | 0,549 | dégradé |
| **B2** | 48 | **2,42010** | 0,86618 | 1,58427 | 5,28005 | −0,10784 | **+0,068 %** | 5 / 6 | 1 / 2 / 10 | 1,000 | gain modeste |
| B3 | 49 | 2,42211 | 0,86858 | 1,60057 | 5,32330 | −0,09801 | −0,015 % | 5 / 6 | 1 / 2 / 10 | 1,000 | dégradé |

**Lecture, critère par critère (§11) :**

1. **MAE global** — B2 est la seule variante positive, à **+0,068 %**. Le seuil
   de « signal modeste » du projet est de 2 % : nous en sommes **trente fois**
   en dessous. B1 et B3 dégradent.
2. **MASE** — les trois variantes **dégradent** (0,866 à 0,869 contre 0,863).
   Aucune ne fait mieux que B0.
3. **RMSSE** — B1 et B2 améliorent très légèrement (1,593 / 1,584 contre 1,595),
   B3 dégrade (1,601).
4. **Biais** — B1 et B3 le réduisent marginalement (−0,096, −0,098 contre
   −0,102) ; B2, la seule à gagner en MAE, l'**aggrave** (−0,108).
5. **Stabilité** — écart-type inter-fenêtres : B0 0,4951, B1 0,5020, B2 0,4925,
   B3 0,4977. Indiscernables.
6. **Produits** — voir §7 : les trois dégradent deux produits, B2 et B3 en
   améliorent un.
7. **Pics** et **8. montée/descente** — voir §6, où l'hypothèse est réfutée
   directement.

**Aucune variante ne satisfait les critères d'intérêt du §11.** B2, la seule à
gagner en MAE, dégrade le MASE et aggrave le biais. Le test de signe donne
p = 1,000 pour B2 et B3 : le partage des fenêtres est celui du hasard pur.

---

## 6. Pics et phases — l'hypothèse est réfutée frontalement

C'est la section décisive : les variables visaient explicitement le retard de
phase.

| Régime | n | Variante | Réel moyen | Prévu moyen | MAE | Biais | Δ MAE % |
|---|---|---|---|---|---|---|---|
| **montée** | 128 898 | B0 | 26,16 | 13,35 | 13,3644 | **−12,8098** | — |
| | | B1 | | 13,35 | 13,3637 | −12,8089 | −0,005 % |
| | | B2 | | 13,36 | 13,3593 | −12,8013 | −0,038 % |
| | | B3 | | 13,36 | 13,3537 | −12,7934 | **−0,081 %** |
| **descente** | 130 277 | B0 | 12,59 | 15,51 | 3,6114 | **+2,9204** | — |
| | | B1 | | 15,54 | 3,6439 | +2,9518 | +0,899 % |
| | | B2 | | 15,48 | 3,6063 | +2,8944 | −0,142 % |
| | | B3 | | 15,57 | 3,6816 | +2,9763 | **+1,944 %** |
| **stable** | 898 389 | B0 | 0,18 | 0,26 | 0,1217 | +0,0752 | — |
| | | B1 | | 0,27 | 0,1315 | +0,0854 | **+8,07 %** |
| | | B2 | | 0,27 | 0,1327 | +0,0863 | **+9,02 %** |
| | | B3 | | 0,27 | 0,1338 | +0,0875 | **+9,95 %** |
| **pic** | 20 998 | B0 | 132,89 | 66,12 | 72,4138 | **−66,7703** | — |
| | | B1 | | 66,06 | 72,4171 | −66,8318 | +0,005 % |
| | | B2 | | 65,94 | 72,3570 | −66,9469 | −0,078 % |
| | | B3 | | 66,00 | 72,3630 | −66,8851 | −0,070 % |
| **hors pic** | 1 136 566 | B0 | 2,10 | 2,27 | 0,6880 | +0,1750 | — |
| | | B1 | | 2,29 | 0,6993 | +0,1879 | +1,648 % |
| | | B2 | | 2,28 | 0,6965 | +0,1850 | +1,243 % |
| | | B3 | | 2,29 | 0,7053 | +0,1951 | +2,520 % |

**Trois constats, tous contraires à l'hypothèse :**

**1. Le retard de phase n'est pas corrigé.** En montée, le biais passe de
−12,8098 (B0) à −12,7934 (B3) : une réduction de **0,13 %** d'un biais de 12,8
transactions. En descente, B3 l'**aggrave** (+2,9204 → +2,9763). Les variables
de dérivée ne déplacent pas le retard.

**2. Sur les pics, la sous-estimation empire.** B0 sous-estime de 66,77 ; les
trois variantes sous-estiment **davantage** (−66,83, −66,95, −66,89). Le MAE
bouge de moins de 0,08 %. Les pics restent le point noir, intacts.

**3. Le régime stable est nettement dégradé** — c'est le résultat le plus net de
toute l'expérience : **+8 % à +10 % de MAE** sur les 898 389 créneaux stables,
soit 78 % des lignes. Les nouvelles variables valent zéro ou presque en régime
stable ; le modèle y trouve du bruit et sur-réagit. Le prévu moyen passe de
0,2575 à 0,2698 pour un réel de 0,1823 : la sur-prévision s'accentue là où il ne
se passe rien.

**Mécanisme.** Les variables donnent bien une information de direction, mais le
modèle l'applique surtout là où elle ne sert pas (régime stable, 78 % des
lignes) et n'en tire rien là où elle devrait servir (pics, 1,8 % des lignes).
Le gain global quasi nul est la somme d'une petite amélioration sur les pics et
d'une dégradation franche sur le stable.

---

## 7. Résultats par fenêtre et par produit

**Par fenêtre** (MAE, et écart à B0) :

| Fenêtre | B0 | B1 | B2 | B3 | B1−B0 | B2−B0 | B3−B0 |
|---|---|---|---|---|---|---|---|
| 1 | 1,7473 | 1,7547 | 1,7555 | 1,7595 | +0,0074 | +0,0082 | +0,0122 |
| 2 | 1,9313 | 1,9350 | 1,9405 | 1,9292 | +0,0037 | +0,0092 | −0,0021 |
| 3 | 2,2255 | 2,2231 | 2,2251 | 2,2322 | −0,0024 | −0,0004 | +0,0067 |
| 4 | 2,1057 | 2,1159 | 2,1149 | 2,1143 | +0,0102 | +0,0092 | +0,0086 |
| 5 | 2,4692 | 2,4787 | 2,4674 | 2,4887 | +0,0095 | −0,0018 | +0,0195 |
| 6 | 2,3486 | 2,3383 | 2,3446 | 2,3468 | −0,0103 | −0,0040 | −0,0018 |
| 7 | 2,2993 | 2,2892 | 2,2813 | 2,2706 | −0,0101 | −0,0180 | **−0,0287** |
| 8 | 2,8991 | 2,9208 | 2,8530 | 2,8524 | +0,0217 | **−0,0461** | **−0,0467** |
| 9 | 3,5467 | 3,5757 | 3,5614 | 3,5828 | +0,0290 | +0,0147 | **+0,0361** |
| 10 | 2,3778 | 2,3857 | 2,3837 | 2,3801 | +0,0079 | +0,0059 | +0,0023 |
| 11 | 2,7373 | 2,7320 | 2,7435 | 2,7347 | −0,0053 | +0,0062 | −0,0026 |

Aucune structure : les gains et les pertes alternent sans logique temporelle. Les
seuls écarts notables sont les fenêtres 8 (−0,046 pour B2 et B3) et 9 (+0,036
pour B3) — c'est-à-dire précisément les deux fenêtres que l'analyse d'erreurs
avait identifiées comme atypiques, et qui se compensent.

**Par produit** — verdicts hors zone morte de ±2 % :

| Variante | Produit | MAE | MAE B0 | Écart | Verdict | Volume |
|---|---|---|---|---|---|---|
| B1 | Micro Paiement Emission | 0,295 | 0,281 | **+4,91 %** | dégradé | 10 106 |
| B1 | Micro Paiement Réception | 0,295 | 0,281 | **+4,98 %** | dégradé | 10 106 |
| B2 | **versement propre** | 5,189 | 5,301 | **−2,12 %** | **amélioré** | **635 739** |
| B2 | Micro Paiement Emission | 0,293 | 0,281 | +4,35 % | dégradé | 10 106 |
| B2 | Micro Paiement Réception | 0,293 | 0,281 | +4,38 % | dégradé | 10 106 |
| B3 | **versement propre** | 5,192 | 5,301 | **−2,05 %** | **amélioré** | 635 739 |
| B3 | Micro Paiement Emission | 0,296 | 0,281 | +5,30 % | dégradé | 10 106 |
| B3 | Micro Paiement Réception | 0,296 | 0,281 | +5,32 % | dégradé | 10 106 |

**Le seul résultat encourageant de l'expérience** : B2 et B3 améliorent
`versement propre` de ~2 %, et c'est le 4ᵉ produit du projet en volume
(635 739 transactions, 17,2 % du MAE selon l'analyse d'erreurs). C'est aussi le
produit dont le RMSE valait 5,7 fois le MAE — le plus instable, celui qui porte
l'événement de lot de mars.

Les dégradations touchent les deux Micro Paiement, produits marginaux
(10 106 transactions, 0,8 % du MAE chacun) — et qui sont, rappelons-le, deux
lignes de volume strictement identique, donc vraisemblablement le même phénomène
compté deux fois.

---

## 8. Importances des nouvelles variables

Moyennes sur les 11 fenêtres :

| Variante | Variable | Gain % | Splits | Comparaison |
|---|---|---|---|---|
| B1 | `lag_1` | 73,70 % | 2 721 | — |
| | `moy_4` | 17,14 % | 2 224 | — |
| | `lag_2` | 2,20 % | 1 626 | — |
| | **`delta_lag`** | **0,16 %** | **2 770** | **plus de splits que `lag_2`, 14× moins de gain** |
| B2 | `lag_1` | 73,55 % | 2 614 | — |
| | `moy_4` | 17,23 % | 2 330 | — |
| | **`delta_mean`** | **0,19 %** | **3 153** | **le plus de splits du modèle** |
| B3 | `lag_1` | **82,48 %** | 2 507 | +8,8 points contre B0 |
| | `moy_4` | 10,82 % | 2 296 | −15,4 points contre B0 |
| | **`delta_mean`** | **0,10 %** | 2 765 | — |
| | **`delta_lag`** | **0,09 %** | 2 658 | — |

**C'est le résultat le plus instructif de l'expérience, et il faut le lire
correctement.**

Les nouvelles variables sont **massivement utilisées** — `delta_mean` reçoit
3 153 splits dans B2, davantage que **toute autre variable du modèle**, `lag_1`
compris. Le modèle les consulte en permanence. Mais leur **gain** est de 0,19 %.

Autrement dit : **les arbres découpent constamment sur ces variables sans que
cela réduise la perte.** C'est la signature d'une information *redondante* — le
modèle pouvait déjà reconstruire la dérivée à partir de `lag_1`, `lag_2` et
`moy_4`, qu'il possédait tous. La lui donner pré-calculée lui épargne quelques
découpages, sans lui apprendre quoi que ce soit de neuf.

Un détail confirme la redondance : dans B3, `lag_1` monte à 82,5 % du gain
(+8,8 points) tandis que `moy_4` chute à 10,8 % (−15,4 points). L'importance se
redistribue entre variables corrélées sans que la performance bouge — un
symptôme classique de colinéarité, pas d'apport d'information.

> **Conformément au §9, cette section ne fonde aucune décision.** Une importance
> élevée ne prouve pas qu'une variable améliore le modèle — l'expérience en donne
> ici la démonstration la plus nette possible : la variable la plus découpée du
> modèle apporte 0,19 % du gain et zéro performance. Le verdict repose sur le
> backtesting.

---

## 9. Événement de lot du 14-20 mars

Conformément au §10, l'événement **n'a pas été masqué** : le protocole de
référence est conservé à l'identique. Il est seulement mesuré à part.

| Périmètre | Variante | n | MAE | Biais | RMSE | Δ MAE % |
|---|---|---|---|---|---|---|
| **événement 14-20 mars** | B0 | 26 208 | 1,8980 | +0,1294 | 30,2485 | — |
| | B1 | 26 208 | 1,9493 | +0,1710 | 29,9686 | **+2,70 %** |
| | B2 | 26 208 | 1,9191 | +0,1429 | 29,5474 | +1,11 % |
| | B3 | 26 208 | 2,0076 | +0,2113 | 30,7394 | **+5,77 %** |
| **hors événement** | B0 | 1 131 356 | 1,9912 | −1,0664 | 294,7888 | — |
| | B1 | 1 131 356 | 2,0014 | −1,0556 | 294,7907 | +0,52 % |
| | B2 | 1 131 356 | 1,9982 | −1,0600 | 294,7848 | +0,35 % |
| | B3 | 1 131 356 | 2,0051 | −1,0503 | 294,7977 | +0,70 % |

**Les trois variantes aggravent l'événement**, B3 de 5,8 %. Cohérent avec le
mécanisme identifié : un modèle plus sensible à la dynamique récente sur-réagit
davantage au déversement massif de 06:15, puis à sa disparition.

Seule lueur : le RMSE sur l'événement baisse pour B1 et B2 (30,25 → 29,55), donc
les erreurs extrêmes sont légèrement atténuées même si l'erreur moyenne monte.

---

## 10. Interprétation

**L'hypothèse était correcte comme *description*, fausse comme *levier*.**

Le retard de phase est bien réel — l'analyse d'erreurs l'a établi sur 88,4 % de
l'erreur, et B0 le confirme ici (biais −12,81 en montée, +2,92 en descente).
Mais il ne vient **pas** d'une information manquante.

Trois éléments convergent :

1. **L'information était déjà disponible.** `lag_1`, `lag_2` et `moy_4` sont
   toutes les trois dans les 47 variables. La différence est reconstructible, et
   les arbres la reconstruisaient déjà — d'où un gain nul quand on la fournit.
2. **Le modèle utilise les nouvelles variables sans en profiter** (3 153 splits
   pour 0,19 % de gain). Ce n'est pas un problème d'accès à l'information.
3. **Le retard n'est pas corrigé** (biais en montée : −12,8098 → −12,7934, soit
   0,13 %). Si l'information avait manqué, la fournir aurait déplacé ce chiffre.

**Le retard de phase est donc structurel, pas informationnel.** Il découle de
l'objectif Poisson et de la structure en arbres : un modèle entraîné à minimiser
la déviance sur une cible très asymétrique converge vers la moyenne
conditionnelle, et la moyenne conditionnelle d'un pic est toujours inférieure au
pic. Le modèle *sait* qu'une montée est en cours ; il choisit rationnellement de
ne pas la suivre, parce que sur-prévoir un pic qui n'arrive pas coûte plus cher
que de le sous-prévoir.

Cela recoupe le résultat contre-intuitif déjà obtenu au diagnostic : corriger le
biais directionnel **dégradait** le MAE de 4,1 %. Le modèle est déjà à son
optimum pour la perte qu'on lui demande de minimiser. Le problème n'est pas ce
qu'il sait, c'est ce qu'on lui demande d'optimiser.

---

## 11. Limites

1. **Une seule graine.** Toutes les variantes utilisent 42. Les écarts observés
   (0,07 % à 0,24 %) sont du même ordre que ce qu'une variation de graine
   produirait probablement. Aucune des conclusions ne repose sur un écart de
   cette taille — mais aucun gain de cette taille ne pourrait non plus être
   affirmé sans répétition.
2. **Budgets d'itérations non appariés.** L'arrêt anticipé donne à chaque
   variante son propre budget (fenêtre 8 : 2111 pour B0, 798 pour B1). C'est le
   protocole de référence du projet, mais cela signifie qu'une partie des écarts
   observés vient du budget et non des variables. Un contrôle à budget fixé
   permettrait de trancher — il n'a pas été mené ici, le protocole retenu étant
   celui de la référence.
3. **Deux formes de dérivée seulement.** `lag_1 − lag_2` et `lag_1 − moy_4`
   n'épuisent pas la notion : pente sur 4 créneaux, accélération, dérivée
   relative n'ont pas été testées. Le résultat suggère fortement que la famille
   entière est redondante, sans le prouver formellement.
4. **Le doublon m2m subsiste.** `mobile to mobile emission` et `réception` ont
   des volumes à 2 transactions d'écart sur 823 000 ; les deux Micro Paiement
   sont dans le même cas. Les décomptes « produits dégradés » comptent donc
   possiblement deux fois le même phénomène. Signalé, non corrigé : c'est une
   décision métier.
5. **Le test reste scellé** — donc aucune de ces mesures ne dit ce que vaudrait
   le modèle en production.

---

## 12. Verdict

> ### Aucune des trois variantes n'est retenue.

| Critère (§11) | B1 | B2 | B3 |
|---|---|---|---|
| Améliore le MAE | ✗ (−0,24 %) | ~ (+0,07 %) | ✗ (−0,01 %) |
| Ne dégrade pas MASE/RMSSE | ✗ MASE | ✗ MASE | ✗ les deux |
| N'aggrave pas le biais | ✓ | ✗ | ✓ |
| Gagne sur plusieurs fenêtres | ✗ (4/11) | ~ (5/11) | ~ (5/11) |
| Ne dégrade pas les produits principaux | ✓ | ✓ (+1) | ✓ (+1) |
| Améliore les pics / réduit le retard | ✗ | ✗ | ✗ |

**B2 est la moins mauvaise** — seule à gagner en MAE (+0,068 %), seule à
améliorer un produit majeur (`versement propre`, −2,12 %), meilleur RMSSE. Mais
+0,068 % est **trente fois** sous le seuil de signal modeste du projet, son test
de signe donne p = 1,000, elle dégrade le MASE et aggrave le biais. **Le projet
a écarté les hyperparamètres Optuna pour +0,06 % (D-061) : retenir B2 pour
+0,068 % serait incohérent avec sa propre règle de décision.**

**Recommandation : ne pas intégrer `delta_lag` ni `delta_mean` aux 47 variables.**

### Ce que l'expérience a réellement établi

Elle n'a pas produit de gain, mais elle a **fermé proprement une piste** et
réorienté le diagnostic — ce qui était sa fonction :

1. **Le retard de phase n'est pas un problème d'information.** Le modèle possède
   déjà les données nécessaires et les utilise massivement (3 153 splits) sans
   en tirer de performance. Toute la famille « variables de dérivée » est
   probablement close.
2. **Le régime stable est plus fragile qu'on ne le pensait.** Les trois variantes
   le dégradent de 8 à 10 % — c'est le signal le plus fort de l'expérience, sur
   78 % des lignes. Un modèle plus réactif y perd nettement.
3. **`versement propre` réagit aux variables de dynamique** (−2,1 %), seul des
   13 produits. Le produit le plus instable du portefeuille, celui qui porte
   l'événement de lot.
4. **La divergence de baseline est résolue**, avec deux causes documentées, et
   la question de la comparabilité des étapes 10, 11 et 12 est posée.

### Ce qu'il faudrait tester ensuite

Le diagnostic pointe désormais vers la **fonction de perte**, pas vers les
variables. Le modèle sous-estime les pics parce que la déviance de Poisson l'y
pousse, et il est déjà optimal pour cette perte. Deux directions, par ordre de
priorité :

1. **Trancher l'événement de lot du 14-20 mars avec l'encadrant** (piste C du
   diagnostic). 364 lignes produisent 2,4 % de l'erreur totale. C'est le seul
   levier à effet mesurable identifié à ce jour, et il ne coûte qu'une décision.
2. **Interroger l'objectif plutôt que les variables.** Tweedie 1,3 gagnait 1,5 %
   de MAE à l'étape 10 mais avait été écarté sur le biais ; cette expérience
   montre que le biais conditionnel ne se corrige pas par les variables. La
   question mérite d'être rouverte — mais avec des baselines comparables, ce qui
   suppose de régler d'abord le point de la section 2.

**Ce qu'il ne faut pas faire** : ajouter d'autres variables de dynamique
(accélération, pente longue, dérivée relative). L'expérience montre que le canal
est saturé.

---

## 13. Livrables

**Données** — `data/processed/` : `ablation_dynamique_global.csv` ·
`ablation_dynamique_par_fenetre.csv` · `ablation_dynamique_par_produit.csv` ·
`ablation_dynamique_detail.csv` · `ablation_dynamique_entrainements.csv` ·
`ablation_dynamique_regimes.csv` · `ablation_dynamique_importances.csv` ·
`ablation_dynamique_evenement_mars.csv` ·
`predictions_ablation_dynamique.parquet` (4 630 256 lignes)

**Code** — `src/models/run_ablation_dynamique.py` ·
`tests/test_ablation_dynamique.py` (25 tests) · journal
`reports/_ablation_dynamique.log`

---

## 14. Conformité au protocole (§14)

| Interdiction | Respect |
|---|---|
| Ne pas modifier `config/config.yaml` | Aucune modification (vérifié par test) |
| Ne pas modifier les hyperparamètres | Identiques aux 4 variantes (vérifié par `verifier_isolation`) |
| Ne pas changer l'objectif Poisson | `objective: poisson` pour les 4 |
| Ne pas ouvrir le test final | `max(date) = 2026-05-17 < 2026-05-18` |
| Ne pas modifier le modèle final | `models/final_15min.txt` non touché |
| Ne pas lancer Optuna / DeepAR / XGBoost / CatBoost / HistGB | Aucun appelé |
| Ne pas tester d'autre famille de variables | Seules `delta_lag` et `delta_mean` |
| Ne supprimer aucune variable existante | Vérifié par test |
| Ne pas masquer l'événement de mars | Conservé, mesuré à part |
| Ne pas réécrire les tests existants | Aucun test existant modifié |

**Fidélité du replay de B0** : `2.421752` contre `2.421752` (étape 12), écart nul.
