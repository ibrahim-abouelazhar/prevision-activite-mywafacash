# Ablation ciblée — variables de niveau relatif (ratios), trois mailles

**Stage PFA Wafacash Maroc — prévision de l'activité MyWafacash multi-produits**

**Une seule question :** donner explicitement au LightGBM Poisson la *position
du niveau courant relativement à son niveau historique* — sous forme de
**ratios**, sans dimension — l'aide-t-il à absorber les changements d'échelle ?

> **Réponse : non.** Le verdict est **C — aucun apport** à 15 minutes et à
> l'heure, et **D — dégradation** au jour.
>
> À 15 minutes, B gagne **+0,335 %** de MAE — sous la barre de signal modeste du
> projet (2 %) — mais **aucun des 13 produits** ne sort de la zone morte de ±2 %,
> **aucun** n'a d'écart stable au sens du protocole, et le gain moyen
> (0,0081 MAE) reste inférieur à la dispersion inter-plis (0,0208). À l'heure,
> B **perd** 0,059 %. Au jour, B **perd 3,35 %** et dégrade **23 produits sur 23**.
>
> Le résultat le plus instructif n'est pas le chiffre global mais la
> **redistribution d'importance** : les quatre ratios ne captent que **0,32 %**
> du gain total, pendant que `moy_4` chute de **26,26 % à 14,36 %**. Les ratios
> ne fournissent pas d'information nouvelle — ils **redécoupent** celle que les
> moyennes portaient déjà.

---

## 1. Hypothèse testée

L'EDA a établi une forte **non-stationnarité du niveau** : certains produits
croissent fortement, d'autres changent brutalement de régime, d'autres encore
changent d'échelle de plusieurs fois leur niveau historique.

L'hypothèse posée était :

> « Les features actuelles décrivent correctement le niveau absolu et les
> dépendances temporelles, mais elles ne donnent pas explicitement au modèle la
> position du niveau actuel relativement à son niveau historique/récent. »

Le raisonnement mécanique qui la soutient est solide : un arbre segmente sur des
**seuils absolus**. Quand un produit double d'échelle, tous les seuils appris
deviennent faux, alors qu'un **ratio reste sur la même échelle** avant et après.

### Ce que cette expérience n'est pas

Ce n'est **pas** une reprise de l'ablation `delta_*`
(`reports/ablation_dynamique_15min.md`), qui testait une hypothèse **différente**
— le retard de phase — au moyen de **différences** :

| | Ablation `delta_*` | Ablation `ratio_*` (ici) |
|---|---|---|
| Hypothèse | retard de phase, absence de dérivée | position relative du niveau |
| Construction | `lag_1 − lag_2`, `lag_1 − moy_4` | `lag_1 / moy_96`, `moy_4 / moy_96`, … |
| Dimension | **dimensionnée** (échelle du produit) | **sans dimension** |
| Invariance d'échelle | non | **oui** |

C'est précisément l'invariance d'échelle que l'hypothèse réclame, et que les
différences n'ont pas. La distinction est **vérifiée par test**
(`test_les_ratios_sont_sans_dimension`) : multiplier toute la série d'un produit
par 10 laisse ses ratios inchangés.

---

## 2. Features ajoutées

Un groupe volontairement **petit**, construit uniquement à partir de colonnes
**déjà présentes** dans `features_*.parquet` et déjà en passé strict. Aucune
nouvelle fenêtre n'est introduite : toutes viennent de
`features.rolling_windows` et `features.lags_slots` (verrouillé par
`test_les_sources_existent_dans_le_jeu_de_variables`).

| Maille | Ratios | Variables A → B |
|---|---|---|
| **15 min** | `lag_1/moy_96` · `moy_4/moy_96` · `moy_96/moy_672` · `lag_1/moy_672` | 47 → **51** |
| **heure** | `lag_1/moy_24` · `moy_3/moy_24` · `moy_24/moy_168` · `lag_1/moy_168` | 43 → **47** |
| **jour** | `lag_1/moy_7` · `moy_7/moy_14` · `lag_1/moy_14` | 34 → **37** |

La logique est la même aux trois mailles : **court terme sur moyen terme**, puis
**moyen terme sur long terme**.

### Règle de division par zéro

**Aucune substitution silencieuse.** La règle est unique, explicite, et vérifiée
par sept tests :

```
dénominateur nul, négatif, manquant ou non fini  →  ratio = NA
numérateur manquant ou non fini                  →  ratio = NA
sinon                                            →  numérateur / dénominateur
```

Aucun epsilon, aucune borne, aucune sentinelle. Un dénominateur nul signifie
« aucune activité sur la fenêtre » : le rapport n'a alors pas de valeur, et lui
en attribuer une — 0, 1, ou une borne — serait **inventer une information**.
LightGBM traite nativement le `NA` comme une modalité d'absence.

Le masque est calculé **avant** la division : aucune opération invalide n'est
jamais exécutée. Conséquences garanties et testées :

* **aucun `inf`** ne sort de la construction (`test_aucun_infini_produit`) ;
* **aucun NA fabriqué et aucun NA oublié** — l'ensemble des manquants coïncide
  *exactement* avec celui que la règle impose (`test_verifier_division_par_zero_passe`) ;
* **`0/0` donne un NA de règle**, pas un NaN de calcul (`test_zero_sur_zero_donne_na`) ;
* une substitution injectée est **détectée** (`test_une_sentinelle_injectee_est_detectee`).

### Couverture réelle des ratios

Une variable manquante sur l'essentiel des lignes ne peut pas aider, quelle que
soit sa pertinence théorique. Part de lignes où le ratio est **défini**, moyenne
sur les produits :

| Maille | Ratio court/moyen | Ratio moyen/long |
|---|---|---|
| 15 min | 54,1 % | 71,9 % |
| heure | 52,4 % | 71,8 % |
| jour | 71,8 % | 77,9 % |

Sur les produits les plus creux la couverture tombe à **0,5 %**. C'est une
**limite structurelle** de la famille, pas un défaut d'implémentation : là où le
dénominateur est nul, le niveau relatif *n'est pas défini*.

---

## 3. Preuve d'absence de fuite

Quatre contrôles, tous exécutés **avant** le moindre apprentissage — une fuite
découverte après coup invaliderait l'expérience entière.

### (a) Troncature

Les variables sont reconstruites sur un historique **tronqué** à T ; les valeurs
antérieures à T doivent être identiques à celles obtenues sur l'historique
complet. Une moyenne globale, une normalisation par une statistique de
l'échantillon entier ou un `shift` négatif changeraient les valeurs passées.
**Passé aux trois mailles** (coupure au 2025-12-25 à 15 min, 20 contrôles).

### (b) Reconstruction en passé strict, sur la bonne grille

Les sources sont recalculées depuis `nb_transactions` et doivent coïncider avec
les colonnes fournies. **Ce contrôle a demandé deux corrections méthodologiques**,
toutes deux documentées dans le code, car une première version signalait des
fuites inexistantes :

1. **Grille de reconstruction.** Le pipeline construit les variables sur la
   grille **complète**, avant le découpage du développement et le filtrage des
   produits. Reconstruire sur le jeu *filtré* compare deux choses différentes :
   à la maille jour (5 218 lignes et 4 produits retirés) la divergence atteignait
   **1,87 %**, alors que la reconstruction sur la grille du pipeline concorde à
   **100,000 %**.
2. **Zone de chauffe et ruptures de grille.** `min_periods` autorise une moyenne
   dès les 2 à k/4 premières observations, sur un historique qui commence *avant*
   la première ligne du panel ; et le filtre d'anomalies retire des créneaux
   entiers, si bien qu'aux abords d'un trou la « ligne précédente » n'est plus la
   période précédente réelle.

Les deux exclusions sont **structurelles** (rang dans l'historique, continuité de
l'index temporel), **jamais un pourcentage d'erreur toléré**. La tolérance tombe
donc à **zéro** sur la grille du pipeline — strictement plus sévère qu'un seuil,
qui laisserait passer une vraie fuite de faible ampleur.

> **Vérification du diagnostic.** À 15 minutes, les 229 lignes divergentes sont
> **toutes** sur un saut de créneau > 1 (aucune sur une ligne contiguë) ; à la
> maille jour, les 154 divergences de `moy_7` sont **toutes** de rang 2 à 6.
> Une fuite réelle frapperait à tous les rangs et sur les lignes contiguës :
> l'exclusion ne peut pas en masquer une. C'est le même ordre de grandeur —
> 229 lignes sur 2 020 182, soit 0,011 % — que celui déjà documenté par
> l'ablation `delta_*`.

### (c) Corrélation avec la cible future

Une variable en passé strict ne peut pas être nettement plus corrélée au futur
qu'au présent. **Passé** pour les ratios et leurs sources.

### (d) Le test central du protocole

`test_modifier_y_t_ne_change_pas_la_feature_de_t` fait le contrôle **de bout en
bout** aux trois mailles : on modifie `y[t]`, on **reconstruit** toutes les
sources par le pipeline, puis les ratios, et on exige que les lignes **jusqu'à t
incluses** soient inchangées. Seules les lignes postérieures ont le droit de
bouger.

S'y ajoutent les contrôles de composants exigés au §4 du protocole : `lag_1`
utilise bien `t−1` ; `moy_k(t)` vaut exactement la moyenne de
`y[t−k]…y[t−1]` — vérifié à la main, avec une **preuve négative** (la dernière
valeur est rendue énorme : si elle entrait dans sa propre fenêtre, la moyenne
exploserait).

### Contrôle des contrôles

Un garde-fou qu'on n'a jamais vu échouer ne prouve rien. Quatre fuites réelles
sont **injectées** et doivent être attrapées, aux trois mailles : décalage
négatif, recopie de la cible, moyenne globale, et — le plus important — **fuite
injectée en présence de trous de grille**, qui vérifie que l'exclusion des
ruptures n'est pas devenue une porte de sortie. Toutes sont détectées.

---

## 4. Protocole

Strictement celui du projet, **inchangé**. Vérifié par `verifier_isolation`, qui
compare les dictionnaires réellement transmis à LightGBM.

| Élément | Valeur | Garantie |
|---|---|---|
| Plis | 11 fenêtres à origine glissante, 28 j de validation, pas de 28 j, 180 j d'historique minimum | `test_folds_inchanges` (identité avec `run_backtest_objectifs`) |
| Modèle | LightGBM, `objective: poisson` | `test_objectif_poisson_inchange` |
| Hyperparamètres | ceux de `modele_lgbm`, **identiques A/B** | `verifier_isolation` |
| Graine | 42 | `test_seed_inchangee` |
| Périmètre | `produits_servis` (15 min, heure), `tous_produits` (jour) | `test_perimetre_entrainement_inchange` |
| Métrique principale | MASE, MAE ; RMSE, biais, déviance de Poisson, RMSSE en secondaire | `test_metriques_exigees_par_le_protocole` |
| Agrégation | moyenne **non pondérée** sur les produits actifs à leur maille (D-026) | — |
| Zone morte | ±2 % (D-026) | `test_zone_morte_deux_pourcent` |
| Test scellé | jamais ouvert | analyse de l'AST : ni appel ni import de `charger_test` |
| Optuna | jamais lancé | analyse de l'AST : aucun import d'`optuna` |

**Fidélité du replay de A.** À 15 minutes, A rejoué donne **2,421752**, soit la
valeur de l'étape 12 **au chiffre près**. Le dispositif reproduit donc exactement
le protocole de référence.

**Ce qui diffère nécessairement, et qui est écrit.** L'arrêt anticipé converge à
un nombre d'itérations différent entre A et B (à 15 min : `[1308, 885, 686, …]`
contre `[1298, 596, 893, …]`). C'est inhérent au dispositif de référence (D-058)
et conservé tel quel, mais il faut le lire pour ce qu'il est : B ne diffère pas
de A par les seules variables, il en diffère aussi par un **budget d'itérations
qui est lui-même une conséquence des variables**. Les itérations retenues sont
reportées par configuration et par fenêtre.

---

## 5. Résultats A vs B, par maille

Moyenne non pondérée sur les produits actifs à leur maille, 11 fenêtres.

| Maille | Config | Variables | MAE | MASE | RMSE | Biais | Gain MAE | Plis gagnés |
|---|---|---|---|---|---|---|---|---|
| **15 min** | A | 47 | 2,421752 | 0,862984 | 5,298796 | −0,1017 | — | — |
| | **B** | 51 | **2,413636** | **0,860206** | **5,287959** | **−0,0815** | **+0,335 %** | **7 / 11** |
| **heure** | A | 43 | 0,590699 | 1,222884 | 0,944468 | −0,0163 | — | — |
| | **B** | 47 | 0,591045 | 1,222547 | 0,945209 | −0,0178 | **−0,059 %** | 6 / 11 |
| **jour** | A | 34 | 274,6408 | 7,1046 | 1031,013 | −145,72 | — | — |
| | **B** | 37 | 283,8394 | 10,4279 | 1056,856 | −152,58 | **−3,349 %** | 3 / 11 |

**Lecture.** À 15 minutes le gain existe mais est **trente fois inférieur au
seuil de signal modeste** ; l'écart-type des différences appariées entre plis
(0,0208) **dépasse le gain moyen** (0,0081). À l'heure le signe s'inverse. Au
jour la dégradation est franche et touche aussi le MASE (7,10 → 10,43) et le
biais, déjà très négatif, qui s'aggrave.

---

## 6. Résultats par produit

**Zone morte de ±2 % (D-026).** Un écart est dit **stable** quand son signe est
constant sur au moins 75 % des plis **et** que sa moyenne dépasse son propre
écart-type inter-plis.

| Maille | Produits | Améliorés (> +2 %) | Dégradés (< −2 %) | Égalisés | Écarts **stables** |
|---|---|---|---|---|---|
| 15 min | 13 | **0** | **0** | 13 | **0** |
| heure | 5 | 0 | 0 | 5 | 1 |
| jour | 23 | **0** | **23** | 0 | 0 |

### 15 minutes — les 13 produits servis

| Produit | MAE A | MAE B | Gain % | δ moyen | σ inter-plis | Plis gagnés | Stable |
|---|---|---|---|---|---|---|---|
| retrait | 5,7812 | 5,8106 | −0,51 | +0,0294 | 0,1007 | 4/11 | non |
| mobile to mobile réception | 5,8669 | 5,8473 | +0,33 | −0,0195 | 0,0528 | 8/11 | non |
| mobile to mobile emission | 5,8668 | 5,8473 | +0,33 | −0,0196 | 0,0531 | 8/11 | non |
| versement propre | 5,3009 | 5,2233 | **+1,46** | −0,0776 | 0,1459 | 6/11 | non |
| Paiment facture | 1,4462 | 1,4411 | +0,36 | −0,0052 | 0,0062 | 7/11 | non |
| payement binga | 1,3791 | 1,3749 | +0,31 | −0,0043 | 0,0080 | 8/11 | non |
| mobile to mobile Réception Confrère | 1,1922 | 1,1902 | +0,17 | −0,0020 | 0,0047 | 7/11 | non |
| versement tiers | 1,2610 | 1,2635 | −0,20 | +0,0025 | 0,0692 | 6/11 | non |
| CMI TO WALLET | 1,0475 | 1,0467 | +0,08 | −0,0009 | 0,0046 | 8/11 | non |
| mobile to mobile emission Confrère | 0,9233 | 0,9215 | +0,19 | −0,0018 | 0,0046 | 6/11 | non |
| emission cash express | 0,4663 | 0,4652 | +0,22 | −0,0010 | 0,0048 | 6/11 | non |
| Micro Paiement — Commerçant Emission | 0,2811 | 0,2788 | +0,82 | −0,0023 | 0,0095 | 5/10 | non |
| Micro Paiement — Commerçant Réception | 0,2809 | 0,2787 | +0,79 | −0,0022 | 0,0096 | 5/10 | non |

Le meilleur résultat — `versement propre`, **+1,46 %** — reste dans la zone
morte, et son écart-type inter-plis (0,146) est **deux fois** son écart moyen
(0,078). **Pour chacun des 13 produits, σ dépasse |δ|** : aucun écart ne se
distingue du bruit de pli.

### Jour — dégradation générale

Les 12 plus gros produits sont **tous** dégradés, de −2,7 % à **−62,7 %** :
`Virement reçu` −2,75 %, `Prélèvement CNSS` −9,58 %, `Extourne` −23,42 %,
`Alimentation Détaillant émission/réception` **−62,6 %**. Aucun écart n'est
stable au sens du protocole — les écarts-types inter-plis sont énormes — mais le
**signe** est unanime : 23 produits sur 23 perdent.

---

## 7. Résultats par pli

C'est le tableau qui empêche de conclure sur une moyenne.

### 15 minutes — 7 plis gagnés sur 11

| Pli | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Gain % | −0,40 | −0,18 | +0,59 | +0,70 | −0,95 | +0,58 | +0,56 | +0,20 | **+1,68** | −0,19 | +0,27 |

Le gain oscille entre **−0,95 %** et **+1,68 %** : l'amplitude inter-plis est
**cinq fois** le gain moyen (+0,335 %). Test de signe : **p = 0,549** — le
partage 7/4 est indiscernable d'un tirage à pile ou face.

### Jour — 3 plis gagnés sur 11

| Pli | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Gain % | +0,71 | −6,81 | +3,71 | **+27,01** | −3,06 | −9,40 | **−20,54** | −1,68 | −13,09 | −5,46 | −0,46 |

L'amplitude va de **+27,0 %** à **−20,5 %**. Un pli isolé (le 4ᵉ) porte à lui
seul tout le gain positif ; il masquerait la dégradation dans une moyenne
imprudente. C'est exactement ce que la comparaison par pli exigée au §7 sert à
révéler.

### Heure — 6 plis gagnés sur 11, p = 1,000

Amplitude de −0,53 % à +0,53 %, autour d'un écart moyen de 0,002 MAE. Bruit pur.

---

## 8. Analyse par type de produit

C'est ici que l'hypothèse se juge : les ratios aident-ils **là où le niveau
change** ? Les produits sont classés sur le seul développement (tendance entre
premier et dernier tiers, plus grand saut mensuel, part de périodes nulles).

### 15 minutes

| Classe | Produits | MAE A | MAE B | Gain % | δ moyen | σ | Couples améliorés |
|---|---|---|---|---|---|---|---|
| **croissance** | 5 | 3,9212 | 3,8966 | **+0,63** | −0,0246 | 0,0759 | 67,3 % |
| intermittent | 3 | 0,3468 | 0,3449 | +0,52 | −0,0018 | 0,0079 | 51,6 % |
| décroissance | 1 | 1,0475 | 1,0467 | +0,08 | −0,0009 | 0,0046 | 72,7 % |
| **rupture** | 4 | 2,3529 | 2,3592 | **−0,26** | +0,0062 | 0,0606 | 52,3 % |

**Le résultat le plus intéressant de l'expérience, et il est en demi-teinte.**
La direction prédite par l'hypothèse apparaît bien : les **produits en croissance
sont la classe qui gagne le plus** (+0,63 %, deux fois le gain global), avec
67 % des couples améliorés. C'est cohérent avec le mécanisme invoqué — quand le
niveau dérive lentement, un ratio reste sur une échelle stable là où les seuils
absolus décrochent.

Mais **les produits à rupture de régime — le cas que l'hypothèse visait en
premier — sont la seule classe qui se dégrade** (−0,26 %, 52 % de couples
améliorés, soit le pur hasard). L'explication est mécanique : lors d'une rupture,
le dénominateur (`moy_96`, `moy_672`) met une à quatre semaines à intégrer le
nouveau niveau. Pendant toute cette fenêtre le ratio est **transitoirement
énorme puis transitoirement faux** — il ne signale pas le nouveau régime, il
signale la distance à un passé devenu obsolète.

Même en croissance, le gain (+0,63 %) reste **inférieur à l'écart-type des
différences** (0,076 contre 0,025 d'écart moyen). Le signal est réel dans sa
direction, indétectable dans son amplitude.

### Jour — la dégradation frappe les intermittents

| Classe | Produits | MAE A | MAE B | Gain % |
|---|---|---|---|---|
| rupture | 6 | 733,47 | 755,03 | −2,94 |
| **intermittent** | 16 | 4,78 | 6,72 | **−40,69** |

Les produits intermittents s'effondrent (**−40,7 %**). C'est cohérent avec la
couverture : sur les séries les plus creuses le dénominateur est nul l'essentiel
du temps, le ratio est `NA` sur jusqu'à 99,5 % des lignes, et les rares valeurs
définies sont des quotients de très petits entiers — donc extrêmement
volatils. Le modèle y trouve des seuils qui ne généralisent pas.

---

## 9. Importance des features

**Une feature importante n'est pas une preuve qu'elle améliore le modèle.** Ce
tableau sert à comprendre, pas à trancher. Importances moyennes sur les 11 plis,
maille 15 minutes.

| Rang | Variable | Gain % (B) | Gain % (A) | Écart |
|---|---|---|---|---|
| 1 | `lag_1` | 78,36 | 66,30 | **+12,06** |
| 2 | `moy_4` | 14,36 | 26,26 | **−11,90** |
| 3 | `moy_meme_creneau_7j` | 2,56 | 2,38 | +0,17 |
| 4 | `moy_meme_creneau_28j` | 2,07 | 2,44 | −0,37 |
| **12** | **`ratio_moy4_moy96`** | **0,121** | — | — |
| **16** | **`ratio_moy96_moy672`** | **0,086** | — | — |
| **20** | **`ratio_lag1_moy672`** | **0,060** | — | — |
| **22** | **`ratio_lag1_moy96`** | **0,056** | — | — |

**Les quatre ratios totalisent 0,32 % du gain**, aux rangs 12, 16, 20 et 22 sur
51 variables. Ils sont utilisés — leurs `split` sont élevés, entre 1 597 et
2 340, comparables aux variables de tête — mais chaque coupure rapporte très peu.

**Remplacent-ils une information déjà portée ?** Oui, et c'est la réponse à la
question du §9 du protocole. La redistribution est nette et va **presque
exactement à somme nulle** : `moy_4` perd 11,90 points, `lag_1` en gagne 12,06.
Les autres variables de moyenne cèdent aussi du terrain (`moy_meme_creneau_28j`
−0,37, `ect_4` −0,08, `moy_24` −0,05, `moy_96` −0,03).

Autrement dit : en présence des ratios, l'arbre **cesse de reconstruire le
rapport court/moyen terme à partir de `moy_4`** et s'appuie davantage sur
`lag_1` plus le ratio explicite. Le découpage change, l'information disponible
non — et la performance non plus. **Le canal est saturé**, exactement comme
l'avait conclu l'ablation `delta_*` pour la dynamique.

---

## 10. Comparaison avec les expériences précédentes

| Levier | Expérience | Gain MAE 15 min | Gain MAE heure |
|---|---|---|---|
| Hyperparamètres | Optuna (étape 7) | +0,06 % | +0,49 % |
| Features — dynamique | `delta_*` (meilleure variante B2) | +0,068 % | non testé |
| **Features — niveau relatif** | **`ratio_*` (ici)** | **+0,335 %** | **−0,059 %** |

**Le levier « feature engineering » n'apporte pas davantage que le levier
« hyperparamètres ».** Les ratios font à 15 minutes environ cinq fois le gain
d'Optuna — ce qui reste **six fois sous le seuil de signal modeste**, et sous la
dispersion inter-plis dans les deux cas. Les trois expériences convergent vers la
même lecture : à protocole et données constants, **il ne reste pas de marge
significative** ni dans le réglage, ni dans ces deux familles de variables.

Ce constat a une valeur propre pour le mémoire : il délimite ce que le modèle
actuel peut atteindre, et déplace la question vers les données et l'objectif
plutôt que vers l'enrichissement du jeu de variables.

---

## 11. Limites

1. **Le budget d'itérations n'est pas isolé.** L'arrêt anticipé donne à B un
   nombre d'itérations différent de A. C'est le protocole de référence (D-058) et
   il a été conservé, mais A et B ne diffèrent donc pas *uniquement* par les
   variables.
2. **Couverture faible sur les produits creux.** Jusqu'à 99,5 % de `NA` sur les
   séries les plus intermittentes : la famille y est structurellement muette, et
   sa dégradation au jour en découle largement.
3. **Le dénominateur est en retard sur les ruptures.** Une moyenne sur 96 ou
   672 périodes met une à quatre semaines à intégrer un nouveau régime. C'est la
   limite intrinsèque de ratios bâtis sur des fenêtres longues — et elle touche
   précisément le cas visé.
4. **Quatre ratios seulement.** Le protocole imposait un groupe petit. D'autres
   normalisations (par un quantile, par la médiane du même créneau, ratios
   bornés en log) n'ont pas été testées et ne sont pas couvertes par ce verdict.
5. **Les classes de produits sont des seuils, pas une vérité.** La ventilation
   du §8 est un instrument de lecture ; les seuils (20 % de tendance, facteur 2
   de saut, 60 % de nuls) sont déclarés dans le code et testés, mais restent
   conventionnels.
6. **Pas de test statistique de puissance.** Le test de signe sur 11 plis a une
   sensibilité faible ; il sert à écarter les faux positifs, non à démontrer une
   absence d'effet.

---

## 12. Verdict final

Selon la grille de décision du protocole (§10), appliquée maille par maille :

| Maille | Gain | Plis gagnés | Produits améliorés / dégradés | Gain > bruit inter-plis | **Verdict** |
|---|---|---|---|---|---|
| **15 min** | +0,335 % | 7/11 (p = 0,549) | 0 / 0 | **non** (0,0081 < 0,0208) | **C — aucun apport** |
| **heure** | −0,059 % | 6/11 (p = 1,000) | 0 / 0 | non | **C — aucun apport** |
| **jour** | −3,349 % | 3/11 | 0 / **23** | — | **D — dégradation** |

**Verdict d'ensemble : C — aucun apport, avec dégradation nette à la maille jour.**

L'hypothèse n'est pas absurde et elle laisse même une trace mesurable dans la
direction prédite — les produits en croissance sont la classe qui gagne le plus
à 15 minutes. Mais l'effet est **partout inférieur à la variabilité inter-plis**,
il **s'inverse sur les produits à rupture de régime** qu'il visait en premier, et
il **détruit** la performance sur les produits intermittents à la maille jour.

L'hypothèse est donc **infirmée comme levier**, tout en restant **juste comme
description** : le modèle ne dispose effectivement pas de la position relative du
niveau — l'analyse d'importance montre qu'il la reconstruit à partir de `moy_4`,
et la lui donner explicitement ne fait que déplacer le découpage.

### Recommandation

**Supprimer les ratios.** Ne pas les intégrer au pipeline principal. Quatre
variables supplémentaires pour +0,335 % à une seule maille, non significatif,
nul à l'heure et franchement négatif au jour, ne justifient ni le coût de calcul
ni la complexité ajoutée. Le pipeline principal **n'a pas été modifié** :
l'expérience est isolée dans son module, et cette recommandation ne demande
aucune action.

**Ce qu'il ne faut pas faire ensuite** : tester une troisième famille de
variables dérivées des mêmes lags et moyennes (ratios bornés, log-ratios,
z-scores glissants). Trois expériences indépendantes — Optuna, `delta_*`,
`ratio_*` — concluent maintenant que **le canal est saturé**. Les pistes qui
restent portent sur les **données** et l'**objectif** : l'événement de lot du
14-20 mars (à trancher avec l'encadrant), et la question Tweedie rouverte avec
des baselines comparables.

---

## 13. Livrables

**Données** — `data/processed/` : `ablation_features_ratios.parquet` (table
appariée produit × pli × maille, 358 lignes, fichier de référence) ·
`ablation_ratios_global.csv` · `ablation_ratios_par_fenetre.csv` ·
`ablation_ratios_par_produit.csv` · `ablation_ratios_par_classe.csv` ·
`ablation_ratios_profils_produits.csv` · `ablation_ratios_couverture.csv` ·
`ablation_ratios_importances.csv` · `ablation_ratios_entrainements.csv` ·
`ablation_ratios_detail.csv`

**Code** — `src/models/run_ablation_ratios.py` ·
`tests/test_ablation_ratios.py` (115 tests) · journaux
`reports/_ablation_ratios.log`, `reports/_ablation_ratios_15min.log`

**MLflow** — 6 runs dans `wafacash_prevision_multi_produits`, un par
(maille × configuration), tagués `experience=ablation_features_ratios`,
`hypothese=niveau_relatif`, `configuration=A|B`, `role=baseline|variante`,
`maille`, et `ratios` (liste des variables ajoutées, vide pour A). Les deux
jambes de chaque maille se retrouvent donc sans ambiguïté.

**Tests** — `pytest tests/` : **1006 passés, 1 ignoré** (aucune régression sur
le reste du projet) ; `tests/test_ablation_ratios.py` : **115 passés**.

---

## 14. Conformité au protocole

| Interdiction | Respect |
|---|---|
| Ne pas modifier les hyperparamètres | Identiques A/B (vérifié par `verifier_isolation`) |
| Ne pas relancer Optuna | Aucun import d'`optuna` (vérifié par l'AST) |
| Ne pas changer le modèle | LightGBM, `objective: poisson` |
| Ne pas changer les folds | Constantes importées de `run_backtest_objectifs` (vérifié par test) |
| Ne pas changer la métrique | MASE principale, MAE/RMSE/biais/déviance secondaires |
| Ne pas changer la cible | `nb_transactions` |
| Ne pas changer le périmètre produits | `produits_servis` / `tous_produits` selon la maille (vérifié par test) |
| Ne pas modifier le split | `date_debut_test: 2026-05-18` inchangée |
| Ne pas ajouter d'autres features | Seuls les ratios énumérés au §2 (verrouillés par test) |
| Ne pas modifier les features existantes | Vérifié bit à bit par `test_aucune_valeur_existante_modifiee` |
| Ne pas ouvrir le jeu de test | `max(fin_validation) = 2026-05-17 < 2026-05-18` |
| Ne pas modifier le pipeline principal | `config.yaml`, `src/features/` et `features_*.parquet` non touchés |

**Fidélité du replay de A (15 min)** : `2.421752` contre `2.421752` (étape 12),
**écart nul**.
