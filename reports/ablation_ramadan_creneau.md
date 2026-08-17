# Ablation ciblée — interaction Ramadan × créneau, mailles 15 min et heure

**Stage PFA Wafacash Maroc — prévision de l'activité MyWafacash multi-produits**

**Une seule question :** le Ramadan ne déplace pas seulement le *niveau*
d'activité, il déforme la *forme* du profil intra-journalier. Rendre cette
interaction **explicite** apporte-t-il à LightGBM une information qu'il doit
aujourd'hui reconstruire indirectement ?

> **Réponse : verdict B — signal intéressant mais non concluant**, aux deux
> mailles.
>
> C'est la **première** des quatre expériences de la série (Optuna, `delta_*`,
> `ratio_*`, celle-ci) dont le gain se place **exactement là où l'hypothèse le
> prédisait**. À 15 minutes, B gagne **+1,95 % pendant le Ramadan** contre
> **+0,43 % hors Ramadan** — un rapport de **4,5**. À l'heure, l'effet hors
> Ramadan est **nul au millième près** (−0,018 %) pendant que le Ramadan gagne
> **+0,93 %**. Les deux plis contenant du Ramadan sont les **deux meilleurs
> plis sur onze** à 15 minutes.
>
> Cette cohérence est un fait réel et nouveau. Elle ne suffit pourtant pas à
> conclure, pour trois raisons qui tiennent toutes dans les données :
> **seuls 2 des 11 plis contiennent du Ramadan en validation** ; le gain moyen
> (0,0154 MAE) reste **inférieur à la dispersion inter-plis** (0,0277) ; et le
> gain **n'est pas concentré sur les créneaux qui se déforment le plus**
> (corrélation 0,16 ; 46 créneaux gagnés sur 96).
>
> **Recommandation : ne pas intégrer en l'état, et ne pas jeter non plus.**
> C'est la seule piste de la série qui mérite une reprise, mais elle exige des
> données que le projet n'a pas encore — un troisième Ramadan.

---

## 1. Hypothèse testée

L'EDA (`reports/synthese_eda.md`, §4.4 « Ramadan : une interaction, pas un
indicateur ») a identifié **deux effets distincts** du Ramadan, et noté qu'un
indicateur binaire ne capte ni l'un ni l'autre :

* **niveau** — l'activité tombe à 0,66–0,77 les quatre premières semaines puis
  **remonte à 1,23** avant l'Aïd. Cet effet est déjà représenté par
  `jour_de_ramadan`, `part_de_ramadan` et `derniere_semaine_ramadan` ;
* **forme** — `versement tiers` déplace **40 % de son volume** entre les deux
  périodes, la corrélation des profils tombant à **0,10**. L'EDA conclut
  textuellement : « Il faut une **interaction Ramadan × créneau**. »

**Cette interaction n'a jamais été implémentée.** Le jeu de variables porte le
Ramadan et porte le créneau, mais rien n'y dit que *le créneau 30 pendant le
Ramadan n'est pas le créneau 30 ordinaire*. L'expérience teste donc une
recommandation explicite de l'EDA restée en suspens.

L'audit récent a mesuré un ratio de profil Ramadan variant de **0,09 à 3,82**
selon le créneau ; recalculé ici sur les seules lignes de validation, il s'étend
de **0,286 à 18,59**.

### Ce que cette expérience n'est pas

Ce n'est ni l'ablation `delta_*` (retard de phase, différences dimensionnées),
ni l'ablation `ratio_*` (niveau relatif, quotients sans dimension). Ces deux-là
dérivaient **toutes** leurs variables des lags et des moyennes — le canal que
leurs conclusions ont déclaré **saturé**.

| | `delta_*` | `ratio_*` | **Ramadan × créneau (ici)** |
|---|---|---|---|
| Source | lags et moyennes | lags et moyennes | **calendrier seul** |
| Lit la cible ? | oui (indirectement) | oui (indirectement) | **non, jamais** |
| Canal | dynamique | niveau relatif | **forme calendaire** |

La variable testée ici **n'appartient pas au canal saturé**. C'est ce qui
justifie de poser la question une troisième fois, et c'est aussi pourquoi son
résultat n'était pas prévisible d'avance.

---

## 2. Définition exacte de Ramadan × créneau

```
creneau_ramadan = creneau                si est_ramadan == 0
                  creneau + PERIODE      si est_ramadan != 0
```

où `PERIODE` vaut **96** à 15 minutes et **24** à l'heure, importé de
`temporal_features.PERIODE_INTRA_JOURNALIERE` et **jamais redéfini** dans le
module d'expérience (verrouillé par `test_la_periode_vient_du_module_temporel`).

Mesuré sur le panel réel de 2 020 182 lignes :

| Régime | Plage | Modalités |
|---|---|---|
| hors Ramadan | **1 → 96** | 96 |
| Ramadan | **97 → 192** | 96 |

Les deux plages sont **disjointes**, le type est `int16`, et **aucune valeur
n'est manquante**. Une seule colonne est ajoutée : 47 → **48** variables à
15 min, 43 → **44** à l'heure.

---

## 3. Pourquoi cette définition a été choisie

Le protocole (§4) interdit d'inventer une représentation et impose d'en tester
**une seule**. Le choix est dicté par le code existant, pas par une préférence.

**`creneau` est une variable ORDINALE, pas catégorielle.**
`modele_lgbm.colonnes_categorielles` ne déclare que `produit` et
`regime_tarifaire` ; `temporal_features` documente explicitement que l'encodage
cyclique « n'apporte presque rien aux arbres, qui découpent très bien une
variable ordinale ».

Conséquence directe : **`est_ramadan * creneau` est arbitraire.** Il ferait du
créneau 96 une valeur « 96 fois plus Ramadan » que le créneau 1, alors que ces
deux créneaux sont voisins dans le temps. C'est exactement la multiplication sans
justification que le protocole écarte.

### Alternatives évaluées et écartées

| Représentation | Pourquoi écartée |
|---|---|
| `est_ramadan * creneau` | multiplication d'un ordinal — arbitraire (ci-dessus) |
| One-hot 96 × 2 | +192 colonnes pour un modèle à arbres ; explose la dimension sans rien apporter, contraire à la doctrine du projet |
| Interaction sur `creneau_sin`/`creneau_cos` | modifierait la lecture de l'encodage cyclique corrigé, que le §7 interdit de toucher |
| Catégorielle native à 192 modalités | `creneau` n'est pas catégoriel dans ce pipeline ; en faire une exception romprait la convention |
| **Créneau conditionnel signé (retenu)** | **une seule colonne, ordinale comme `creneau`, plages disjointes** |

Trois propriétés recommandent la définition retenue :

1. **Elle exprime exactement l'hypothèse.** Deux seuils suffisent à un arbre pour
   isoler n'importe quel rectangle (régime, plage de créneaux) — c'est la
   définition de « position dans le cycle journalier *conditionnellement* au
   Ramadan » ;
2. **Elle ne détruit rien.** `creneau` et `est_ramadan` restent présents et
   inchangés ; la variable s'ajoute, elle ne remplace pas ;
3. **Elle est purement calendaire**, donc connue à l'avance.

---

## 4. Preuves d'absence de fuite

L'interaction ne lit **aucune** colonne dérivée de la cible. La preuve est plus
directe que pour les ablations précédentes, et elle est faite dans les deux
sens — empiriquement et statiquement.

### (a) Destruction totale de la cible

`nb_transactions`, tous les `lag_*`, `moy_*`, `ect_*` et `pred_*` sont remplacés
par du bruit aléatoire. L'interaction ne doit pas bouger **d'un bit**. Passé aux
deux mailles.

### (b) Modifier y(t) et y(t+1)

Exigé au §8, vérifié séparément :

* `test_modifier_y_t_ne_change_pas_l_interaction` — la cible courante est
  transformée (`× 3 + 17`) : aucune valeur ne change ;
* `test_modifier_y_t_plus_1_ne_change_pas_l_interaction` — la cible est décalée
  d'un cran, chaque ligne voit donc une valeur **future** différente : aucune
  valeur ne change.

### (c) Troncature

Reconstruite sur un historique tronqué à T, les valeurs antérieures à T sont
identiques à celles de l'historique complet. Une origine mobile, une
normalisation globale ou un `shift` négatif échoueraient ici.

### (d) Disponibilité à l'avance — X(t) → y(t+1)

L'interaction ne dépend que de `date` et `creneau`, tous deux **connus à
l'avance** : le calendrier de Ramadan est publié d'avance, et le créneau de t+1
est déterminé par l'horloge. La valeur de t+1 se calcule sans lire aucune
observation postérieure à t.

### (e) Preuve statique par l'AST

`test_l_interaction_ne_lit_que_deux_colonnes_calendaires` analyse l'arbre
syntaxique de `construire_interaction` et exige qu'aucun nom de colonne de cible
n'y apparaisse. Cette preuve resterait valable même si un jeu de test cessait de
couvrir un cas.

### (f) Corrélation futur / présent

L'interaction n'est pas plus corrélée à la cible future qu'à la courante.

### Contrôle des contrôles

Un garde-fou qu'on n'a jamais vu échouer ne prouve rien. **Six violations réelles
sont injectées** et doivent toutes être attrapées : définition faussée par une
multiplication, plages chevauchantes, dépendance au lot, dépendance au produit,
fuite par la cible, insensibilité au Ramadan. **Toutes sont détectées.**

---

## 5. Tests de déterminisme et indépendance au batch

### Déterminisme (§9)

* **même (Ramadan, créneau) → même valeur**, sans exception : aucun couple ne
  porte deux représentations ;
* **changer seulement le Ramadan change la valeur** — l'écart vaut exactement
  `PERIODE` ;
* **changer seulement le créneau change la valeur** — les 96 (resp. 24) créneaux
  restent distincts **dans chacun des deux régimes** ;
* un `est_ramadan` non binaire ou manquant est traité explicitement : `NA` vaut
  « hors Ramadan », jamais une valeur inventée.

### Indépendance au lot (§11)

C'est la propriété qui avait **manqué à l'encodage cyclique initial**, dont
l'origine était lue dans le lot (`valeurs.min()`) : sur un panel complet le
défaut était invisible, mais scorer un seul créneau donnait à 18 h 00 l'encodage
de minuit. **Le défaut ne se manifestait qu'au service.**

Six lots sont comparés au panel complet, valeur par valeur :

| Lot | Résultat |
|---|---|
| sous-ensemble aléatoire (5 000 lignes) | identique |
| matin seul | identique |
| après-midi seul | identique |
| un seul créneau | identique |
| **une seule ligne** | identique |
| un seul produit | identique |

S'y ajoutent deux cas propres à cette expérience : un lot **sans aucun Ramadan**
et un lot **entièrement en Ramadan** — le piège exact d'une origine mobile — et
l'invariance à l'ordre des lignes. Tous identiques.

Le test `test_une_dependance_au_lot_est_detectee` **réintroduit délibérément le
bug de l'encodage cyclique** (origine lue par `creneau.min()`) et vérifie que le
garde-fou le voit.

### Isolation par produit (§10)

* pour chaque (date, créneau), **tous les produits portent la même valeur** ;
* retirer ou ajouter un produit au lot **ne change rien** aux autres ;
* multiplier le volume d'un produit par 1 000 **ne change rien** — l'interaction
  ne lit aucun volume.

---

## 6. Configuration A — baseline

Variables actuelles exactement telles qu'elles existent après la correction de
l'encodage cyclique. **47 variables** à 15 min, **43** à l'heure.

### Fidélité du replay — la validation du dispositif

| Source | MAE A (15 min) | MAE A (heure) |
|---|---|---|
| Étape 12 (référence) | 2,421752 | 0,590699 |
| Ablation `ratio_*` (replay) | 2,421752 | 0,590699 |
| **Ablation Ramadan × créneau (ici)** | **2,421752** | **0,590699** |

**Écart nul aux deux mailles**, sur trois exécutions indépendantes. Les
itérations retenues coïncident également (`[1308, 885, 686, …]`). Le dispositif
reproduit donc *exactement* le protocole de référence — c'est ce qui autorise à
attribuer l'écart A/B à la seule variable ajoutée.

---

## 7. Configuration B — Ramadan × créneau

Même pipeline, **une seule** variable nouvelle : `creneau_ramadan`. 48 variables
à 15 min, 44 à l'heure.

`verifier_isolation` compare, pour A et pour B, les dictionnaires **réellement
transmis à LightGBM** et l'ensemble des colonnes. Il exige en outre que **toutes
les variables existantes soient inchangées valeur par valeur** — ce contrôle a
révélé un défaut réel pendant la mise au point : comparer avec `np.array_equal`
sur des tableaux d'objets signale chaque `NA` légitime comme une modification.
La comparaison passe désormais par `Series.equals`, qui traite deux `NA` de même
position comme égaux.

| Élément | Valeur | Garantie |
|---|---|---|
| Plis | 11 fenêtres à origine glissante, 28 j de validation, pas 28 j, 180 j minimum | constantes importées de `run_backtest_objectifs` (test d'identité) |
| Modèle | LightGBM, `objective: poisson` | test |
| Hyperparamètres | ceux de `modele_lgbm`, **identiques A/B** | `verifier_isolation` |
| Graine | 42 | test |
| Périmètre | `produits_servis` aux deux mailles | — |
| Métriques | MAE, MASE, RMSE, biais, RMSSE, déviance de Poisson | test |
| Agrégation | moyenne **non pondérée** sur les produits actifs (D-026) | — |
| Zone morte | ±2 % (D-026) | test |
| Test scellé | jamais ouvert | AST + `max(fin_validation) = 2026-05-17 < 2026-05-18` |
| Optuna | jamais lancé | AST : aucun import |

---

## 8. Résultats globaux

Moyenne non pondérée sur les produits actifs à leur maille, 11 fenêtres.

| Maille | Config | Var. | MAE | MASE | RMSE | Biais | Gain MAE | Plis gagnés |
|---|---|---|---|---|---|---|---|---|
| **15 min** | A | 47 | 2,421752 | 0,862984 | 5,298796 | −0,1017 | — | — |
| | **B** | 48 | **2,406327** | **0,861774** | **5,252058** | −0,1311 | **+0,637 %** | **8 / 11** |
| **heure** | A | 43 | 0,590699 | 1,222884 | 0,944468 | −0,0163 | — | — |
| | **B** | 44 | **0,590198** | **1,220821** | 0,944640 | −0,0167 | **+0,085 %** | 7 / 11 |

**Lecture — et la mise en garde qui l'accompagne.** À 15 minutes, +0,637 % est
le **meilleur résultat global de la série** (deux fois `ratio_*`, dix fois
Optuna). MAE, MASE et RMSE s'améliorent **ensemble**, ce qui écarte l'artefact
d'une métrique isolée. Mais :

* le gain absolu (**0,0154** MAE) reste **inférieur à la dispersion inter-plis**
  (**0,0277**) ;
* le test de signe donne **p = 0,227** — le partage 8/4 n'est pas distinguable
  d'un tirage à pile ou face ;
* le **biais signé se dégrade** à 15 min (−0,1017 → −0,1311) : B sous-estime
  davantage.

**Cette moyenne est structurellement diluée** (§11) et ne doit pas être lue comme
le verdict.

---

## 9. Résultats par pli

La colonne `jours_ramadan_validation` est **indispensable** à la lecture : sur un
pli sans Ramadan, l'interaction est **constante en validation** et l'écart mesuré
n'est que du bruit d'arrêt anticipé.

### 15 minutes

| Pli | Jours Ramadan | MAE A | MAE B | Gain MAE % | Gain MASE % |
|---|---|---|---|---|---|
| 1 | 0 | 1,7473 | 1,7527 | −0,31 | +0,08 |
| 2 | 0 | 1,9313 | 1,9249 | +0,33 | +0,16 |
| 3 | 0 | 2,2255 | 2,2224 | +0,14 | +0,07 |
| 4 | 0 | 2,1057 | 2,1116 | −0,28 | −0,13 |
| 5 | 0 | 2,4692 | 2,4748 | −0,23 | +0,01 |
| 6 | 0 | 2,3486 | 2,3475 | +0,05 | −0,09 |
| 7 | 0 | 2,2993 | 2,2885 | +0,47 | +0,30 |
| **8** | **4** | 2,8991 | 2,8132 | **+2,97** | **+1,48** |
| **9** | **25** | 3,5467 | 3,5015 | **+1,28** | **−0,57** |
| 10 | 0 | 2,3778 | 2,3645 | +0,56 | +0,06 |
| 11 | 0 | 2,7373 | 2,7158 | +0,79 | +0,35 |

Moyenne +0,52 %, médiane +0,33 %, écart-type **0,94 %**, min −0,31 %, max
+2,97 %. **8 plis gagnés, 3 perdus.**

**Le fait marquant :** les deux plis contenant du Ramadan sont les **deux
meilleurs des onze** (rangs 1 et 2). Sur les 9 plis muets, les gains oscillent
entre −0,31 % et +0,79 % autour d'une moyenne de +0,17 % — le bruit attendu.

**Le fait gênant :** au pli 9, celui qui porte 25 jours de Ramadan, le **MASE se
dégrade (−0,57 %)** alors que le MAE gagne +1,28 %. Les deux métriques divergent
précisément sur le pli le plus informatif. Le MASE normalise par le naïf
saisonnier de chaque produit : la divergence indique que le gain de MAE se
concentre sur des produits à fort dénominateur, et non uniformément.

### Heure

| Pli | Jours Ramadan | Gain MAE % | Gain MASE % |
|---|---|---|---|
| 1–8, 11 | 0 | de −0,52 à +0,29 | de −0,47 à +0,42 |
| **9** | **25** | **+0,81** | **+0,50** |
| **10** | **4** | **+0,13** | **+0,32** |

Les deux plis testables sont **tous deux positifs**, sur MAE **et** MASE — la
divergence observée à 15 min ne se reproduit pas ici. 7 plis gagnés sur 11,
p = 0,549.

---

## 10. Résultats par produit

**Zone morte de ±2 % (D-026).** Un écart est **stable** si son signe est constant
sur ≥ 75 % des plis **et** que sa moyenne dépasse son propre écart-type.

### 15 minutes — 13 produits servis

| Produit | Volume | MAE A | MAE B | Gain MAE % | Gain MASE % | σ | Plis gagnés | Stable |
|---|---|---|---|---|---|---|---|---|
| retrait | 1 184 307 | 5,7812 | 5,7332 | +0,83 | +0,85 | 0,061 | 9/11 | non |
| mobile to mobile réception | 823 337 | 5,8669 | 5,8744 | −0,13 | −0,15 | 0,056 | 5/11 | non |
| mobile to mobile emission | 823 335 | 5,8668 | 5,8738 | −0,12 | −0,14 | 0,055 | 5/11 | non |
| **versement propre** | 635 739 | 5,3009 | **5,1409** | **+3,02** | **+2,96** | 0,321 | 9/11 | non |
| Paiment facture | 89 167 | 1,4462 | 1,4444 | +0,12 | +0,11 | 0,006 | 7/11 | non |
| payement binga | 80 119 | 1,3791 | 1,3784 | +0,05 | +0,04 | 0,003 | 8/11 | non |
| m2m Réception Confrère | 62 904 | 1,1922 | 1,1917 | +0,04 | +0,09 | 0,005 | 8/11 | non |
| **versement tiers** | 60 871 | 1,2610 | 1,2438 | **+1,36** | +1,16 | 0,056 | 8/11 | non |
| CMI TO WALLET | 52 507 | 1,0475 | 1,0484 | −0,08 | −0,08 | 0,005 | 4/11 | non |
| m2m emission Confrère | 39 993 | 0,9233 | 0,9245 | −0,13 | −0,12 | 0,006 | 5/11 | non |
| emission cash express | 12 930 | 0,4663 | 0,4695 | −0,70 | −0,64 | 0,010 | 2/11 | non |
| **Micro Paiement Commerçant Émission** | 10 106 | 0,2811 | 0,2868 | **−2,04** | **−2,69** | 0,019 | 4/10 | non |
| **Micro Paiement Commerçant Réception** | 10 106 | 0,2809 | 0,2869 | **−2,13** | **−2,79** | 0,019 | 3/10 | non |

**1 produit amélioré hors zone morte, 2 dégradés, 10 égalisés. Aucun écart
stable.**

Deux lectures s'imposent, et elles tirent en sens contraire :

* **En faveur.** `versement propre` gagne **+3,02 %** (MASE +2,96 %, cohérent),
  et `versement tiers` **+1,36 %** — or `versement tiers` est **précisément le
  produit que l'EDA cite** comme déplaçant 40 % de son volume pendant le
  Ramadan, corrélation de profil 0,10. La théorie désignait ce produit à
  l'avance, et c'est l'un des deux qui gagnent le plus. Ce n'est pas rien ;
* **Contre.** Les deux Micro Paiement Commerçant sortent de la zone morte **du
  mauvais côté** (−2,04 % et −2,13 %, MASE jusqu'à −2,79 %), et les deux
  `mobile to mobile` — 823 k transactions chacun — se dégradent légèrement.
  **Aucun écart n'est stable** : pour chaque produit, σ dépasse |δ|.

### Heure — 5 produits servis

Aucun produit ne sort de la zone morte, dans aucun sens. Le meilleur est
`Virement émis vers un confrère` (+0,31 %), le pire `Virement émis vers AWB`
(−0,13 %).

---

## 11. Résultats Ramadan vs hors Ramadan

**C'est le tableau qui répond à la question posée** — et le protocole (§18) le
plaçait en analyse secondaire. Ici, il devient la lecture principale, parce que
la moyenne globale est structurellement diluée.

### La limite structurelle, chiffrée avant tout apprentissage

| Maille | Plis testables | Détail |
|---|---|---|
| 15 min | **2 / 11** | pli 8 (4 jours), pli 9 (25 jours) |
| heure | **2 / 11** | pli 9 (25 jours), pli 10 (4 jours) |

Sur les **9 autres plis**, `est_ramadan` vaut 0 partout en validation :
l'interaction y est **constante** et ne peut agir qu'en perturbant la
construction des arbres côté entraînement. La moyenne 11 plis **régresse donc
vers zéro par construction**, quelle que soit la vérité.

### La ventilation

Calculée sur les **prédictions déjà produites**, sans toucher au protocole ni au
découpage. MAE au niveau **ligne** (et non moyenne des MAE par produit) : les
deux régimes n'ont pas le même nombre de lignes par produit, une moyenne de
moyennes ne serait pas comparable entre eux.

| Maille | Régime | Lignes | MAE A | MAE B | Gain MAE | RMSE A | RMSE B |
|---|---|---|---|---|---|---|---|
| **15 min** | hors Ramadan | 345 672 | 2,2644 | 2,2546 | **+0,43 %** | 7,334 | 7,232 |
| | **Ramadan** | 36 016 | 3,4725 | **3,4047** | **+1,95 %** | 27,382 | 26,999 |
| **heure** | hors Ramadan | 33 480 | 0,58096 | 0,58106 | **−0,02 %** | 0,9895 | 0,9898 |
| | **Ramadan** | 3 480 | 0,68441 | **0,67806** | **+0,93 %** | 1,1110 | 1,1087 |

**C'est le résultat central de l'expérience.**

* À **15 minutes**, le gain pendant le Ramadan (**+1,95 %**) est **4,5 fois**
  celui hors Ramadan (+0,43 %) ;
* À **l'heure**, l'effet hors Ramadan est **nul au millième près** (−0,018 %)
  pendant que le Ramadan gagne **+0,93 %**. C'est le cas le plus propre : la
  variable n'agit **que** là où elle porte de l'information.

**Pourquoi cela compte.** Le protocole (§18) prévenait qu'« une amélioration
uniquement hors Ramadan serait peu cohérente avec l'hypothèse », et qu'« une
amélioration principalement pendant Ramadan serait un signal beaucoup plus
intéressant ». C'est le second cas qui se produit, aux deux mailles. Le critère
de cohérence est **satisfait** — et il ne l'avait été par aucune des trois
expériences précédentes.

**Ce que cela ne prouve pas.** Ces 36 016 lignes de Ramadan proviennent
essentiellement de **deux plis**, eux-mêmes tirés de **deux occurrences** de
Ramadan (2025 et 2026). L'EDA note déjà que « l'effet 2025 est bien plus marqué
que 2026 — avec deux occurrences seulement, impossible de savoir laquelle est
représentative ». La cohérence directionnelle est réelle ; sa **généralisation à
un Ramadan futur ne l'est pas**.

Le **biais** se dégrade nettement en Ramadan à 15 min (−0,051 → −0,383) : B
gagne en erreur absolue mais sous-estime davantage.

---

## 12. Résultats par créneau pendant Ramadan

Ce tableau sert à **comprendre le mécanisme**, jamais à sélectionner a posteriori
les créneaux favorables.

Si l'interaction fonctionne pour la raison invoquée, le gain doit se concentrer
**là où le profil se déforme le plus**. Le `ratio_profil` reporté est le rapport
du volume moyen en Ramadan au volume moyen hors Ramadan, au même créneau.

### Les 6 créneaux les plus améliorés (15 min)

| Créneau | Heure | Ratio profil | MAE A | MAE B | Gain % |
|---|---|---|---|---|---|
| 69 | 17 h | 0,55 | 5,114 | 4,003 | **+21,7** |
| 71 | 17 h 30 | 0,35 | 2,850 | 2,234 | **+21,6** |
| 35 | 8 h 30 | 0,94 | 2,125 | 1,675 | **+21,2** |
| 26 | 6 h 15 | **10,67** | 11,848 | 9,516 | **+19,7** |
| 70 | 17 h 15 | 0,46 | 3,353 | 2,875 | +14,3 |
| 36 | 8 h 45 | 0,58 | 2,307 | 2,005 | +13,1 |

### Les 6 créneaux les plus dégradés

| Créneau | Heure | Ratio profil | MAE A | MAE B | Gain % |
|---|---|---|---|---|---|
| 76 | 18 h 45 | 0,38 | 2,813 | 3,241 | **−15,2** |
| 78 | 19 h 15 | 0,62 | 2,623 | 2,938 | **−12,0** |
| 42 | 10 h 15 | 1,07 | 3,868 | 4,323 | −11,8 |
| 80 | 19 h 45 | 0,92 | 3,871 | 4,147 | −7,1 |
| 41 | 10 h | 0,97 | 3,799 | 4,038 | −6,3 |
| 44 | 10 h 45 | 1,30 | 6,601 | 7,000 | −6,0 |

**C'est ici que l'explication mécanique se fissure.**

* **46 créneaux gagnés sur 96** — un tirage à pile ou face ;
* la corrélation entre la **déformation du profil** (|log ratio|) et le **gain**
  n'est que **0,16**. Si l'interaction agissait par le mécanisme invoqué, cette
  corrélation devrait être franchement positive ;
* les gains et les pertes sont **voisins dans le temps** : +21,7 % à 17 h 00
  mais −15,2 % à 18 h 45, +21,2 % à 8 h 30 mais −11,8 % à 10 h 15. Une
  information réelle sur la forme du profil ne devrait pas s'inverser d'un
  créneau à l'autre.

Le créneau 26 (6 h 15, ratio **10,67** — le sehour) est bien fortement amélioré,
ce qui est cohérent. Mais le créneau 24 (5 h, ratio 3,73) est **dégradé** de
4,7 %. **Le motif ressemble davantage à une redistribution locale de capacité du
modèle qu'à l'apprentissage d'une forme.**

---

## 13. Importance de la feature

**Une feature importante n'est pas une preuve qu'elle améliore le modèle.** Ce
tableau sert à comprendre, pas à trancher.

| Rang | Variable | Gain % (B) | Gain % (A) | Écart |
|---|---|---|---|---|
| 1 | `lag_1` | 73,74 | 66,30 | **+7,44** |
| 2 | `moy_4` | 17,11 | 26,26 | **−9,15** |
| 3 | `moy_meme_creneau_7j` | 2,60 | 2,38 | +0,22 |
| 4 | `moy_meme_creneau_28j` | 2,27 | 2,44 | −0,17 |
| 5 | `lag_2` | 2,15 | 0,41 | **+1,74** |
| 6 | `creneau_sin` | 0,167 | 0,231 | −0,064 |
| 7 | `creneau` | 0,161 | 0,174 | −0,013 |
| **15** | **`creneau_ramadan`** | **0,113** | — | — |
| 24 | `jour_de_ramadan` | 0,019 | 0,029 | −0,010 |
| 33 | `est_ramadan` | 0,00033 | 0,00279 | −0,0025 |

L'interaction se place au **rang 15 sur 48**, avec **0,113 %** du gain total.
C'est **davantage que chacune des quatre variables Ramadan existantes réunies**
(0,042 % en A), et davantage que `creneau_cos` — mais cela reste marginal.

**Le point le plus instructif :** dans le modèle de référence, les quatre
variables Ramadan totalisent **0,042 %** du gain, et `est_ramadan` seul
**0,0028 %**. Le modèle **n'utilisait pratiquement pas le Ramadan** — il est
écrasé par `lag_1` (66 %) et `moy_4` (26 %). L'interaction multiplie par ~2,7 la
part de gain attribuée au bloc Ramadan, tout en la laissant deux ordres de
grandeur sous les lags.

---

## 14. Analyse de redondance

**L'interaction est-elle redondante avec `ramadan`, `creneau`, les lags et les
rolling ?**

### Redondance de construction

Par construction, `creneau_ramadan` est une fonction **déterministe** du couple
(`creneau`, `est_ramadan`) : l'information qu'elle porte est **entièrement
contenue** dans deux colonnes déjà présentes. Prise séparément :

| Source | η² (variance expliquée) |
|---|---|
| `creneau` | **0,451** |
| `est_ramadan` | **0,549** |

Aucune des deux ne l'explique seule ; **ensemble, elles l'expliquent
totalement**. C'est la définition même d'une interaction : rien de nouveau au
sens de l'information, tout de nouveau au sens de la **représentation**.

### Redondance d'usage — ce que LightGBM déplace

La redistribution d'importance est **nette et ne va pas à somme nulle** :

* `moy_4` perd **9,15 points** ;
* `lag_1` gagne **7,44 points**, `lag_2` gagne **1,74 point** ;
* `creneau`, `creneau_sin` et `creneau_cos` perdent **ensemble 0,13 point** ;
* les quatre variables Ramadan perdent **ensemble 0,019 point** — soit près de la
  **moitié** de leur poids initial.

L'interaction **prend donc la place** des variables Ramadan existantes, qui
étaient déjà quasi inutilisées. Mais l'essentiel du mouvement se produit
**ailleurs** : entre `moy_4` et les lags courts, exactement comme dans
l'expérience `ratio_*`.

**La question du protocole était : « ajoute-t-elle une information prédictive
exploitable ? »** La réponse est **oui, marginalement, et seulement en Ramadan**
— mais le mécanisme observé ressemble davantage à un **redécoupage** qu'à un
apport, ce qui est cohérent avec le fait que l'information était déjà présente
sous forme séparée.

---

## 15. Comparaison avec delta_* / ratios / Optuna

| Levier | Expérience | Gain MAE 15 min | Gain MAE heure | Gain en régime ciblé |
|---|---|---|---|---|
| Hyperparamètres | Optuna (étape 7) | +0,06 % | +0,49 % | — |
| Features — dynamique | `delta_*` (variante B2) | +0,068 % | non testé | non |
| Features — niveau relatif | `ratio_*` | +0,335 % | −0,059 % | **non** (rupture : −0,26 %) |
| **Features — forme calendaire** | **Ramadan × créneau (ici)** | **+0,637 %** | **+0,085 %** | **oui (+1,95 % / +0,93 %)** |

**Cette expérience est la meilleure de la série sur les deux critères qui
comptent**, et c'est un résultat à porter au mémoire :

1. **Le gain global est le plus élevé** — deux fois `ratio_*`, dix fois Optuna ;
2. **C'est la seule dont le gain se place là où la théorie le prédisait.**
   `ratio_*` avait produit le motif inverse : les produits à rupture de régime,
   qu'elle visait en premier, étaient la **seule classe dégradée**. Ici, le
   régime visé est celui qui gagne le plus, aux deux mailles.

**Ce que cela change à la lecture d'ensemble.** Les trois expériences
précédentes concluaient que « le canal est saturé ». Cette conclusion doit être
**précisée, non pas annulée** : le canal **dérivé des lags et des moyennes** est
saturé — trois expériences le confirment. Le canal **calendaire** ne l'est pas
tout à fait ; il donne un signal cohérent, mais trop faible et trop mal
échantillonné pour être exploité en l'état.

---

## 16. Limites méthodologiques

1. **Deux plis testables sur onze.** C'est *la* limite. Le gain en Ramadan repose
   sur 36 016 lignes issues de deux fenêtres, elles-mêmes tirées de **deux
   occurrences** de Ramadan. Aucun test statistique sur n = 2 plis n'a de
   puissance.
2. **Deux Ramadans seulement dans l'historique**, et l'EDA note que 2025 et 2026
   diffèrent nettement (effet de niveau 0,66–0,77 contre 0,77–0,95). Le modèle
   peut apprendre la forme d'un Ramadan **particulier** plutôt que celle du
   Ramadan.
3. **Le gain est sous le bruit inter-plis** aux deux mailles (0,0154 < 0,0277 à
   15 min ; 0,0005 < 0,0022 à l'heure). Test de signe : p = 0,227 et p = 0,549.
4. **Le mécanisme n'est pas confirmé par l'analyse par créneau.** Corrélation
   déformation/gain de **0,16**, 46 créneaux gagnés sur 96, gains et pertes
   voisins dans le temps. Si l'interaction apprenait la forme, ce motif serait
   plus net.
5. **MAE et MASE divergent au pli 9**, le plus informatif (+1,28 % contre
   −0,57 %). Deux métriques de référence en désaccord sur le pli décisif
   interdisent une lecture confiante.
6. **Deux produits dégradés hors zone morte** (Micro Paiement Commerçant,
   −2,0 % et −2,1 %), et **aucun écart stable** au sens du protocole.
7. **Le budget d'itérations n'est pas isolé** (D-058). B retient en moyenne 999
   itérations contre 939 pour A à 15 min (B > A sur 5 plis sur 11). A et B ne
   diffèrent donc pas *uniquement* par la variable.
8. **Le biais signé se dégrade** en régime Ramadan à 15 min (−0,051 → −0,383).
9. **Une seule définition testée**, comme le protocole l'imposait. Une
   interaction restreinte aux seuls produits à forte déformation, ou croisée avec
   `jour_de_ramadan` plutôt qu'avec l'indicateur binaire, n'est pas couverte par
   ce verdict.

---

## 17. Verdict A/B/C/D

| Critère | 15 min | heure |
|---|---|---|
| Gain global MAE | +0,637 % | +0,085 % |
| **Gain en Ramadan** | **+1,95 %** | **+0,93 %** |
| Gain hors Ramadan | +0,43 % | −0,02 % |
| Cohérent avec l'hypothèse | **oui** | **oui** |
| Plis gagnés | 8/11 (p = 0,227) | 7/11 (p = 0,549) |
| Plis **testables** | **2/11** | **2/11** |
| Produits améliorés / dégradés | 1 / 2 | 0 / 0 |
| Écarts stables | **0** | **0** |
| Gain > bruit inter-plis | **non** | **non** |
| **Verdict** | **B** | **B** |

### **Verdict d'ensemble : B — signal intéressant mais non concluant**

Le gain existe, il est le plus élevé de la série, et il se place **exactement là
où l'hypothèse le prédisait** — c'est la première fois dans ce projet. Mais il
est **trop faible et trop mal échantillonné** pour être déclaré robuste : sous la
dispersion inter-plis, mesuré sur deux plis, sans aucun écart stable par produit,
avec deux produits dégradés hors zone morte et un mécanisme que l'analyse par
créneau ne confirme pas.

Le protocole (§22) interdit explicitement de conclure à l'utilité parce que
l'effet est visible dans l'EDA, parce que l'importance est élevée, ou parce qu'un
seul pli ou un seul produit s'améliore. **Aucune de ces raisons n'est retenue
ici.** Ce qui distingue cette expérience, c'est la **cohérence directionnelle sur
deux mailles indépendantes** — un argument réel, mais qui n'est pas une preuve de
robustesse.

---

## 18. Recommandation

**Ne pas intégrer `creneau_ramadan` au pipeline principal en l'état.** Le
pipeline **n'a pas été modifié** : `config.yaml`, `src/features/` et
`features_*.parquet` sont intacts, l'expérience est isolée dans son module.
Conformément au §26, aucune intégration n'est faite et la décision vous revient.

**Mais ne pas la classer sans suite non plus** — et c'est ce qui distingue cette
recommandation de celle des ablations `delta_*` et `ratio_*`, où je recommandais
la suppression pure et simple.

### Ce que je recommande concrètement

1. **Conserver le module et le rapport** comme résultat de mémoire. Le contraste
   avec `ratio_*` a une valeur propre : trois expériences dans le canal
   « dérivés des lags » ne trouvent rien, la première dans le canal calendaire
   trouve un signal cohérent. Cela **oriente** le travail futur.
2. **Ne pas retester d'autres variantes de cette interaction maintenant.** Avec
   deux Ramadans dans l'historique et deux plis testables, aucune variante ne
   sera distinguable du bruit. Multiplier les définitions sur le même échantillon
   reviendrait à **chercher la variante qui gagne par hasard** — exactement ce
   que le §19 interdit pour les créneaux.
3. **Rouvrir la question quand un troisième Ramadan sera disponible** (mars
   2027). C'est la seule condition qui permettrait de trancher : trois
   occurrences autorisent une validation croisée où l'effet appris sur deux
   Ramadans est testé sur un troisième jamais vu.
4. **À présenter à l'encadrant** avec les deux autres décisions en attente. La
   question « intègre-t-on une feature qui gagne 1,95 % sur le régime visé mais
   n'est mesurable que sur 3 % des lignes ? » est un arbitrage métier autant que
   statistique : si la prévision pendant le Ramadan a une importance
   opérationnelle propre — pics de trésorerie, dimensionnement des agences —
   +1,95 % sur ce régime peut valoir plus que son poids dans une moyenne
   annuelle.

### Ce qu'il ne faut pas faire

Conclure que « l'interaction marche » sur la foi du +1,95 %. C'est un gain réel
sur un échantillon de deux plis, sous le bruit inter-plis, dont le mécanisme
supposé n'est pas confirmé par l'analyse par créneau. Le protocole appelle cela
un **signal**, et un signal n'est pas un résultat.

---

## 19. Livrables

**Données** — `data/processed/` : `ablation_ramadan_creneau.parquet` (table
appariée produit × pli × maille, fichier de référence) ·
`ablation_ramadan_creneau_global.csv` · `_par_fenetre.csv` · `_par_produit.csv` ·
`_par_regime.csv` · `_par_creneau.csv` · `_couverture.csv` · `_redondance.csv` ·
`_importances.csv` · `_entrainements.csv` · `_detail.csv`

**Code** — `src/models/run_ablation_ramadan_creneau.py` ·
`tests/test_ablation_ramadan_creneau.py` (108 tests) · journaux
`reports/_ablation_ramadan_creneau.log` / `.err`

**MLflow** — 4 runs dans `wafacash_prevision_multi_produits`, un par
(maille × configuration), tagués `experience=ablation_ramadan_creneau`,
`variant=baseline|ramadan_creneau`, `maille=15min|heure`, `seed=42`,
`configuration=A|B`. Aucun run historique modifié.

**Tests** — `pytest tests/` : **1177 passés, 1 ignoré** (contre 1069 avant
l'expérience ; +108 nouveaux, **aucune régression**).

---

## 20. Conformité au protocole

| Interdiction | Respect |
|---|---|
| Ne pas tester Tweedie / XGBoost / autre modèle | LightGBM `objective: poisson` seul (AST) |
| Ne pas lancer Optuna | aucun import d'`optuna` (AST) |
| Ne pas optimiser les hyperparamètres | identiques A/B (`verifier_isolation`) |
| Ne pas ajouter d'autres features | une seule colonne, verrouillée par test |
| Ne pas ajouter d'autres interactions | une seule définition (§2) |
| Ne pas modifier lags / rolling / calendaires | aucune écriture dans `src/features/` |
| Ne pas modifier l'encodage cyclique corrigé | `_cyclique` et `ORIGINE_CRENEAU` jamais cités (test) |
| Ne pas modifier les folds | constantes importées de `run_backtest_objectifs` (test d'identité) |
| Ne pas modifier la cible / le split | `nb_transactions`, `date_debut_test: 2026-05-18` inchangés |
| Ne pas ouvrir le jeu de test | `max(fin_validation) = 2026-05-17 < 2026-05-18` |
| Ne pas modifier le pipeline principal | `config.yaml`, `src/features/`, `features_*.parquet` intacts |
| Maille jour non testée | `creneau` n'existe pas au jour — justifié au §5, refus explicite testé |
