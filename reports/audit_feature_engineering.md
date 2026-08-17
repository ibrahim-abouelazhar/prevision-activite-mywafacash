# Audit du feature engineering existant

**Stage PFA Wafacash Maroc — prévision de l'activité MyWafacash multi-produits**

**Question unique :** les variables actuellement utilisées sont-elles correctes,
disponibles au moment de la prédiction, et cohérentes avec les signaux de l'EDA ?

> **Réponse : oui, le feature engineering est techniquement correct.** Aucune
> fuite temporelle n'a été trouvée. Les **13 décalages** et les **14 fenêtres
> glissantes** sont exacts à **100,0000 %** sur les **2 555 978 lignes** des trois
> mailles, y compris autour des 734 discontinuités de grille. L'isolation entre
> produits est parfaite. L'horizon t+1 est respecté.
>
> Un seul **défaut réel** est identifié, et il est **latent** : l'encodage
> cyclique `sin`/`cos` prend pour origine le *minimum présent dans le lot* au lieu
> de l'origine du cycle. Invisible sur le jeu construit aujourd'hui, il devient
> actif en production dès qu'on score un lot partiel — un seul créneau à
> l'horizon t+1 reçoit `creneau_sin = 0` au lieu de `−1`.
>
> Deux points mineurs complètent le tableau : une redondance **exacte**
> (`jours_depuis_debut_mois = jour_du_mois − 1`, r = 1,0000) et l'absence
> d'interaction explicite **Ramadan × créneau** que l'EDA réclamait — le tree
> peut la reconstruire, mais elle n'est pas fournie.

**Aucune variable n'a été créée, modifiée ou supprimée.** Aucun modèle n'a été
entraîné. Le pipeline n'a pas été touché.

---

## 1. Contrat de prédiction

L'écrire explicitement est le préalable de tout le reste : sans lui, « fuite » et
« disponible » n'ont pas de définition.

```
À l'instant t, pour prédire y(t+1) :

  DISPONIBLE   y(t), y(t−1), … y(t−k)      — observations passées, t incluse
  DISPONIBLE   le calendrier de t+1        — connu des mois à l'avance
  DISPONIBLE   le régime tarifaire de t+1  — décision commerciale antérieure
  INTERDIT     y(t+1)                      — c'est la cible
```

**Convention effective du projet.** Les variables portées par la ligne t
décrivent le passé **strictement antérieur à t** (`lag_1(t) = y(t−1)`), et la
cible de la ligne t est `y(t)`. Le modèle apprend donc `X(t) → y(t)` où `X(t)`
ne contient que de l'information antérieure à t. C'est **équivalent** au contrat
`X(t) → y(t+1)` décalé d'un cran, et c'est la convention correcte : au moment de
prédire, on connaît tout jusqu'à l'instant précédent.

**Conséquence, vérifiée au §13 :** modifier `y(t)` ne doit modifier **aucune**
variable de la ligne t, et modifier `y(t+1)` non plus.

Une variable de calendrier portant sur t+1 n'est **pas** une fuite : « demain est
l'Aïd » est connu à l'avance. Une variable portant `y(t+1)` en est une. La
distinction structure tout le §12.

---

## 2. Inventaire complet des variables

**47 variables** parviennent au modèle à 15 minutes (43 à l'heure, 34 au jour).
Le décompte est celui de `lightgbm_model.colonnes_explicatives`, qui écarte la
cible, les clés et les marqueurs.

### Écartées avant le modèle — et pourquoi c'est correct

| Colonne | Motif | Vérifié |
|---|---|---|
| `nb_transactions` | la cible | 🟢 |
| `date` | horodatage ordinal : le modèle ajusterait une tendance non extrapolable | 🟢 |
| `slot`, `heure` | doublons exacts de `creneau` à leur maille | 🟢 |
| **`actif_en_test`** | **calculé sur le jeu de test** — sa présence serait une fuite | 🟢 exclue |
| `echantillon` | marqueur du découpage | 🟢 |
| `donnee_suspecte`, `dans_perimetre` | décrivent la ligne, pas le phénomène | 🟢 |
| `pred_*` | baselines (dénominateur du MASE) — pas des variables | 🟢 |

> `actif_en_test` mérite l'attention : il est construit à partir des volumes
> **du test**. Sa présence dans le jeu de variables serait une fuite directe. Il
> est bien dans `colonnes_exclues` — vérifié par programme.

### Les 47 variables, par famille (maille 15 min)

| Famille | Variables | Utilise y ? | Passé strict | Dispo. à t | NA | Verdict |
|---|---|---|---|---|---|---|
| **Décalages** (7) | `lag_1,2,3,4,96,672,1344` | oui | ✔ | 🟢 | 0,00–0,46 % | 🟢 |
| **Moyennes** (4) | `moy_4,24,96,672` | oui | ✔ `shift(1)` avant `rolling` | 🟢 | 0,00–0,42 % | 🟢 |
| **Écarts-types** (4) | `ect_4,24,96,672` | oui | ✔ | 🟢 | 0,00–0,42 % | 🟢 |
| **Même créneau** (2) | `moy_meme_creneau_7j,28j` | oui | ✔ | 🟢 | 0,00–0,002 % | 🟢 |
| **Cycliques** (6) | `creneau(_sin,_cos)`, `jour_semaine(_sin,_cos)` | non | s.o. | 🟢 | 0 % | 🟠 origine mobile |
| **Position mois** (4) | `jour_du_mois`, `jours_depuis_debut_mois`, `jours_avant_fin_mois`, `mois` | non | s.o. | 🟢 | 0 % | 🟡 redondance exacte |
| **Jour/weekend** (2) | `est_weekend`, `est_dimanche` | non | s.o. | 🟢 | 0 % | 🟢 |
| **Ramadan** (4) | `est_ramadan`, `jour_de_ramadan`, `part_de_ramadan`, `derniere_semaine_ramadan` | non | s.o. | 🟢 | 90,0 % (hors Ramadan) | 🟢 |
| **Aïds** (4) | `est_aid_fitr/adha`, `distance_aid_fitr/adha` | non | s.o. | 🟢 | 94,8 % (hors fenêtre ±7 j) | 🟢 |
| **Fériés** (7) | `ferie_effet_fort/modere/nul`, `est_ferie`, `est_veille_ferie`, `est_lendemain_ferie`, `est_veille_pont` | non | s.o. | 🟢 | 0 % | 🟢 |
| **Tarifaire** (2) | `regime_tarifaire`, `jours_depuis_bascule` | non | s.o. | 🟢 | 0 % / 86,8 % | 🟢 |
| **Produit** (1) | `produit` (catégorielle native) | non | s.o. | 🟢 | 0 % | 🟢 |

---

## 3. Audit des décalages — le point critique

### La question posée

`lag_96` signifie-t-il « 96 créneaux de 15 minutes plus tôt » (24 h) ou
simplement « 96 lignes plus haut » ? La distinction n'est pas théorique : le jeu
15 minutes contient **734 discontinuités de grille**.

### Ce qui a été mesuré

| Maille | Lignes | Discontinuités | Part |
|---|---|---|---|
| **15 min** | 2 020 182 | **734** | 0,036 % |
| heure | 514 656 | **0** | 0 % |
| jour | 21 140 | **0** | 0 % |

**Origine des 734 trous — établie par exécution pas à pas du pipeline :**

```
masque anomalies      2 530 368 lignes   →  0 discontinuité (met à NA, ne retire rien)
troncature cycle vie  2 088 384 lignes   →  0 discontinuité (retire des BORDS)
montée en charge      2 020 182 lignes   →  734 discontinuités   ← ICI
```

`_retirer_montee_en_charge` retire les lignes dont **`lag_1344` est NA**. Or
`lag_1344` est NA lorsqu'un créneau masqué tombe 1344 créneaux plus tôt. Les
10 683 créneaux masqués perforent donc la grille **14 jours plus tard**. La
distance temporelle réelle à ces 734 points va de 5 à 103 créneaux (médiane 7).

### Le verdict, et pourquoi il est rassurant

**L'ordre du pipeline neutralise entièrement le problème.** `build_features`
construit les décalages à l'**étape 6**, sur la grille **complète**, et ne retire
les lignes qu'à l'**étape 7**. Les valeurs stockées sont donc calculées avant que
le moindre trou n'existe.

Vérification exhaustive, chaque `lag_k(t)` comparé à la valeur du panel masqué au
créneau `t − k` **repéré par un index temporel absolu** (jour × 96 + slot), et non
par position :

| Maille | Décalage | Conformité temporelle | Écarts |
|---|---|---|---|
| 15 min | `lag_1` `lag_2` `lag_3` `lag_4` | **100,0000 %** | 0 / 2 020 182 |
| 15 min | `lag_96` (24 h) | **100,0000 %** | 0 / 2 020 182 |
| 15 min | `lag_672` (7 j) | **100,0000 %** | 0 / 2 020 182 |
| 15 min | `lag_1344` (14 j) | **100,0000 %** | 0 / 2 020 182 |
| heure | `lag_1` `lag_24` `lag_168` | **100,0000 %** | 0 / 514 656 |
| jour | `lag_1` `lag_7` `lag_14` | **100,0000 %** | 0 / 21 140 |

> **🟢 `lag_96` désigne bien 24 heures et `lag_672` bien 7 jours**, sur la
> totalité des lignes, y compris celles qui bordent un trou.

**Fragilité à connaître (🟡).** La propriété tient à l'**ordre** des étapes, pas à
une construction intrinsèquement temporelle : les `shift` sont positionnels.
Inverser les étapes 6 et 7 — ou filtrer en amont — casserait la sémantique **sans
lever la moindre erreur**. C'est exactement ce que verrouille
`test_ordre_du_pipeline_preserve_la_semantique_temporelle`, avec son pendant
`test_trou_de_grille_decale_le_lag_positionnel` qui démontre le piège.

---

## 4. Audit des fenêtres glissantes

`shift(1)` est appliqué **avant** `rolling` (`lag_rolling_features.py:88`), et le
regroupement par produit précède les deux.

Vérification exhaustive contre une reconstruction **temporelle** stricte
(fenêtre `[t−k, t−1]` sur l'index absolu, `min_periods` identique) :

| Maille | Variables | Conformité | Écarts |
|---|---|---|---|
| 15 min | `moy_4` `moy_24` `moy_96` `moy_672` | **100,0000 %** | 0 / 2 020 182 |
| 15 min | `ect_4` `ect_24` `ect_96` `ect_672` | **100,0000 %** | 0 / 2 020 182 |
| heure | `moy_3` `moy_12` `moy_24` `moy_168` | **100,0000 %** | 0 / 514 656 |
| jour | `moy_7` `moy_14` | **100,0000 %** | 0 / 21 140 |
| 15 min | `moy_meme_creneau_7j` | **100,0000 %** | 0 / 2 020 182 |
| 15 min | `moy_meme_creneau_28j` | 99,9458 % | **1 094** |

**Les 1 094 écarts sont expliqués et bénins.** Ils sont tous au **rang de jour
0 à 13** dans l'historique du produit — strictement à l'intérieur de la zone de
chauffe `min_periods = 14`. Au-delà du rang 13, la concordance est exacte. C'est
un effet de bord de début de série, pas une fuite : ces lignes sont d'ailleurs
retirées par la montée en charge.

**Test synthétique exigé (§4 du protocole).** `y(t)` remplacé par 10⁹ : aucune
variable de la ligne t ne bouge (`lag_*`, `moy_*`, `ect_*`). Seules les lignes
postérieures changent, ce qui est le comportement attendu. 🟢

**Zone de chauffe (🟡).** `min_periods = max(2, k//4)` : `moy_96` est définie dès
24 observations, `moy_672` dès 168. Ces premières valeurs reposent sur moins
d'observations que leur nom ne le suggère. Ce n'est pas une erreur — c'est un
arbitrage entre couverture et robustesse — mais il faut le savoir pour lire les
premières périodes d'un produit récent.

---

## 5. Audit des variables calendaires

| Variable | Définition | Connue à l'avance | Verdict |
|---|---|---|---|
| `est_ferie`, `est_veille_ferie`, `est_lendemain_ferie`, `est_veille_pont` | référentiel marocain, fériés chômés | oui | 🟢 |
| `ferie_effet_fort/modere/nul` | classes d'intensité **mesurées** en 4.7, pas a priori | oui | 🟢 |
| `est_aid_fitr/adha`, `distance_aid_fitr/adha` | distance signée à l'ancre, fenêtre ±7 j | oui | 🟢 |
| `est_ramadan` + 3 variables de position | référentiel, rang du jour | oui | 🟢 |
| `regime_tarifaire`, `jours_depuis_bascule` | référentiel tarifaire daté | oui | 🟢 |

**Architecture pertinente.** Sur 573 jours chaque fête n'apparaît que **deux
fois** : seize variables individuelles seraient seize occasions de surapprendre.
Le choix — variables individuelles pour Ramadan et les deux Aïds, classes
d'intensité *mesurées* pour le reste — est une réponse correcte à ce problème
d'effectifs, et les classes viennent des ratios de 4.7, non d'une typologie a
priori.

**Point vérifié spécifiquement — `date.max()` dans le régime tarifaire.**
`ajouter_regime_tarifaire` borne un régime ouvert par `resultat["date"].max()`,
c'est-à-dire le maximum **du jeu en cours de construction**. Cela ressemble à une
dépendance au futur. Ce n'en est pas une : les 5 régimes sans `date_fin` sont
tous le régime **le plus récent** de leur produit, et la borne ne fait que
prolonger le régime courant. Vérifié par troncature : `regime_tarifaire` et
`jours_depuis_bascule` sont **identiques** avant et après troncature de
l'historique. 🟢

**`jours_depuis_bascule` est bien construit.** La bascule tarifaire est une
**rampe, pas une marche** — Micro Paiement passe de 3 156 (2025-10) à 333
(2025-11) puis 9 (2025-12). Un indicateur binaire ne capterait pas cette
décroissance ; le compteur de jours si. 🟢

**Fuseau horaire.** Le pipeline travaille en heure **locale civile**, la même que
celle des horodatages source. Les 4 journées de bascule sont déclarées et leurs
créneaux 9–12 masqués (`config.yaml`). Aucune des 734 discontinuités ne tombe un
jour de bascule : le traitement est cohérent. 🟢

---

## 6. Audit Ramadan et événements mobiles

L'EDA (§4.4 de `synthese_eda.md`) identifie **deux effets distincts** :

| Effet EDA | Mesure EDA | Variable existante | Couvert |
|---|---|---|---|
| **Niveau** — 0,66–0,77 les 4 premières semaines, **1,23** avant l'Aïd | rang du jour requis | `jour_de_ramadan`, `part_de_ramadan`, `derniere_semaine_ramadan` | 🟢 **oui** |
| **Forme** — `versement tiers` déplace 40 % de son volume, corrélation des profils à 0,10 | **interaction Ramadan × créneau** requise | *aucune variable d'interaction* | 🟠 **implicite** |

**Mesure indépendante conduite pour cet audit.** Ratio du profil
Ramadan / hors-Ramadan, par créneau, à 15 minutes :

```
minimum  0,090  (créneau 21)      maximum  3,816  (créneau 26)
```

Le profil **change de forme**, pas seulement de niveau — l'EDA est confirmée.

**Statut : 🟠 information potentiellement non représentée explicitement.**
Nuance importante et honnête : LightGBM **peut** reconstruire l'interaction — un
arbre qui coupe sur `est_ramadan` puis sur `creneau` réalise exactement une
interaction, et les deux variables sont présentes. L'information n'est donc pas
*absente* ; elle n'est pas *fournie sous forme explicite*. Le coût est un budget
de profondeur, pas une impossibilité.

Conformément à la consigne, **aucune variable d'interaction n'a été créée.**

**Écarté à raison.** La position au ftour a été testée en 4c et écartée : le
coucher du soleil ne dérive que de **21 minutes** sur un mois, soit 1 à 2 créneaux
de 15 minutes. À cette granularité, aligner sur le ftour équivaut à aligner sur
l'heure murale. Décision correcte et documentée. 🟢

---

## 7. Audit de la saisonnalité intra-journalière

Le modèle dispose-t-il de quoi distinguer 08:00, 12:00 et 18:00 ?

| Heure | Slot | `creneau` | Moyenne réelle | `moy_meme_creneau_7j` |
|---|---|---|---|---|
| 08:00 | 33 | 33 | 0,429 | **0,426** |
| 12:00 | 49 | 49 | 6,336 | **6,331** |
| 18:00 | 73 | 73 | 6,643 | **6,656** |

**🟢 Oui, largement.** `moy_meme_creneau_7j` suit le niveau réel du créneau à
moins de 0,5 % près. Quatre canaux distincts portent l'information :

- `creneau` — ordinale à 96 modalités : un arbre isole n'importe quel intervalle ;
- `moy_meme_creneau_7j` / `28j` — le **niveau propre** du créneau ;
- `lag_96` — le même créneau la veille ;
- `lag_672` — le même créneau, même jour de la semaine.

---

## 8. Audit de la saisonnalité hebdomadaire

| Signal | Variable | Vérification | Verdict |
|---|---|---|---|
| Cycle 7 jours à 15 min | `lag_672` | = 7 j exactement, 100 % | 🟢 |
| Cycle 7 jours à l'heure | `lag_168` | = 7 j exactement, 100 % | 🟢 |
| Cycle 7 jours au jour | `lag_7` | = 7 j exactement, 100 % | 🟢 |
| Effet jour de semaine | `jour_semaine` (0–6) | ordinale complète | 🟢 |
| Dimanche à part (ratio 0,55 en 4.7) | `est_dimanche` | conforme | 🟢 |
| Samedi ouvré au Maroc | `est_weekend` construit **pour comparaison** | `jour_semaine` porte davantage | 🟢 |

`moy_meme_creneau_28j` couvre 4 cycles hebdomadaires complets. Aucune paire de
la famille temporelle ne dépasse |r| > 0,90 (hors la redondance exacte du §14).

**Distinction demandée au §8 du protocole.** Une variable sans gain dans LightGBM
n'est pas pour autant mal construite. Le cas de `est_weekend` (r = 0,789 avec
`jour_semaine`) relève de **(B) correcte mais redondante**, pas de (A) incorrecte
— et le code le documente explicitement.

---

## 9. Audit de la non-stationnarité

**Question :** qu'est-ce que LightGBM peut observer à t pour distinguer un
changement de niveau récent d'un régime historique ?

| Échelle | Variables disponibles |
|---|---|
| Très court terme | `lag_1…lag_4`, `moy_4`, `ect_4` |
| Journalier | `lag_96`, `moy_96`, `ect_96`, `moy_meme_creneau_7j` |
| Hebdomadaire | `lag_672`, `moy_672`, `ect_672`, `moy_meme_creneau_28j` |
| Bi-hebdomadaire | `lag_1344` |
| Rupture **connue** | `regime_tarifaire`, `jours_depuis_bascule` |

**Le niveau courant et le niveau historique sont tous deux présents.** Ce qui
n'est pas fourni explicitement, c'est leur **rapport** — mais cette question a été
tranchée expérimentalement : l'ablation des ratios de niveau relatif
(`reports/ablation_features_ratios.md`) conclut **C — aucun apport** à 15 min et à
l'heure, **D — dégradation** au jour. L'analyse d'importance y montre que
l'information est déjà portée : ajouter les ratios fait chuter `moy_4` de 26,26 %
à 14,36 % de gain sans améliorer la prévision.

**🟢 L'information nécessaire est présente.** La non-stationnarité reste difficile
à prévoir, mais ce n'est pas un défaut de représentation — c'est une propriété du
phénomène. Les ruptures *anticipables* (tarifaires) sont, elles, explicitement
fournies.

---

## 10. Audit des produits — contrôle critique

Modèle **global multi-produits** : une contamination A → B serait silencieuse et
invaliderait tout.

**Contrôle par contraste maximal** (produit A constant à 1000, produit B constant
à 0, A traité avant B) :

| Variable de B | Valeur maximale | Contamination |
|---|---|---|
| `lag_1` `lag_2` `lag_96` `lag_672` | 0,000 | **aucune** |
| `moy_4` `moy_96` `moy_672` | 0,000 | **aucune** |
| `moy_meme_creneau_7j` | 0,000 | **aucune** |

**Sur le jeu réel :** 0 valeur de `lag_1` étrangère à l'historique de son propre
produit, sur les 42 produits.

**Mécanismes de protection, tous vérifiés :**

- `groupby("produit")` précède **tout** `shift` — 🟢 ;
- `verifier_tri` **refuse** un panel mal trié (`ValueError`), car un `shift` sur
  panel désordonné décale des valeurs sans rapport **sans lever d'erreur** — 🟢 ;
- la première ligne de chaque produit porte un `lag_1` manquant — 🟢 ;
- `produit` est une **catégorielle native** : pas de one-hot, pas d'ordre implicite
  entre libellés — 🟢 ;
- `moy_meme_creneau_*` regroupe par `(produit, créneau)` — 🟢.

---

## 11. Audit des frontières

| Frontière | Comportement | Verdict |
|---|---|---|
| Changement de produit | `groupby` : NA, aucune valeur voisine | 🟢 |
| Début de série | NA puis retrait par montée en charge | 🟢 |
| Fin de série | troncature du cycle de vie | 🟢 |
| Début de pli / validation | les variables sont **antérieures** au découpage ; un pli ne les recalcule pas | 🟢 |
| Trou de grille | valeurs calculées avant le trou : sémantique préservée | 🟢 (voir §3) |
| Anomalie masquée | NA de cible propagé dans les dérivées | 🟢 |
| Produit exempté de troncature | régimes tarifaires : bornes ouvertes, documenté | 🟢 |

---

## 12. Audit des anomalies et des masques

**Ordre vérifié : masque → cycle de vie → décalages.** C'est le bon ordre, et il
est documenté comme impératif (5.6). Masqué *après*, un incident aurait déjà
propagé de **faux zéros** dans toutes les variables dérivées ; masqué *avant*, il
propage des **valeurs inconnues**, ce qui est correct.

| Contrôle | Constat |
|---|---|
| Créneaux masqués (15 min) | 10 683 mis à `NA` |
| Le masque retire-t-il des lignes ? | **non** — il met à `NA`, la grille reste complète |
| Un événement futur peut-il influencer le masque ? | **non** — la liste est déclarative dans `config.yaml`, datée, revue à la main |
| Une période masquée influence-t-elle une rolling ultérieure ? | oui, comme `NA` — c'est le comportement voulu |
| Les trous changent-ils la définition d'un lag ? | **non** — voir §3, les lags sont calculés avant |

**Effet de bord signalé (🟡).** Le masque de 10 683 créneaux provoque le retrait
de 68 202 lignes à la montée en charge, dont les 734 discontinuités — parce que
`lag_1344` hérite d'un `NA` situé 14 jours plus tôt. C'est un **coût
disproportionné** : un créneau masqué en retire un autre deux semaines plus tard.
Le critère de montée en charge porte sur le décalage le plus long, ce qui est
défendable, mais l'effet mérite d'être connu.

**Aucune fuite indirecte** : le masque est déclaratif et antérieur, il ne dépend
d'aucune observation postérieure.

---

## 13. Audit des valeurs manquantes

| Variable | Taux NA | Signification | Verdict |
|---|---|---|---|
| `lag_1` | 0,457 % | historique indisponible | 🟢 |
| `lag_1344` | 0,000 % | critère de la montée en charge | 🟢 |
| `moy_4`, `ect_4` | 0,420 % | zone de chauffe | 🟢 |
| `moy_672`, `ect_672` | 0,000 % | — | 🟢 |
| `moy_meme_creneau_28j` | 0,002 % | zone de chauffe | 🟢 |
| `distance_aid_fitr` | 94,80 % | **hors fenêtre ±7 j — voulu** | 🟢 |
| `jour_de_ramadan` | 89,99 % | **hors Ramadan — voulu** | 🟢 |
| `jours_depuis_bascule` | 86,77 % | **produit sans régime tarifaire — voulu** | 🟢 |

**Les trois natures de manquant sont distinguées et jamais confondues :**

1. **information indisponible** → `NA` conservé, LightGBM le gère nativement ;
2. **absence réelle d'activité** → `0`, jamais `NA` ;
3. **valeur inconnue (anomalie)** → `NA` de cible, la **ligne sort** de
   l'entraînement.

Le contrat zéro/NaN (D-007) est respecté de bout en bout : la cible reste en
`Int32` nullable jusqu'au Parquet, précisément pour que `0` et `pd.NA` ne se
confondent jamais. Les taux élevés sont **structurels et voulus** — une distance
à l'Aïd n'existe pas hors de sa fenêtre, et la remplir par 0 signifierait « jour
de la fête », soit exactement le contraire.

---

## 14. Audit de la disponibilité en production

| Catégorie | Variables | Justification |
|---|---|---|
| 🟢 **DISPONIBLE** | les 7 lags, 4 moyennes, 4 écarts-types, 2 même-créneau | ne dépendent que de `y(t−k)`, observé |
| 🟢 **DISPONIBLE** | les 4 positions dans le mois, `jour_semaine`, `est_weekend`, `est_dimanche`, `creneau` | pures fonctions de l'horodatage |
| 🟢 **DISPONIBLE** | 4 Ramadan, 4 Aïd, 7 fériés | calendrier connu des mois à l'avance |
| 🟢 **DISPONIBLE** | `produit` | clé de la série |
| 🟡 **SOUS CONDITION** | `regime_tarifaire`, `jours_depuis_bascule` | dépendent d'un **référentiel externe** (`tarification.csv`) qui doit être tenu à jour. Une bascule non déclarée à temps produirait un régime faux — sans erreur |
| 🟠 **SOUS CONDITION** | `creneau_sin/cos`, `jour_semaine_sin/cos` | **corrects seulement si le lot scoré contient l'origine du cycle** — voir §16 |
| 🔴 **NON DISPONIBLE** | *aucune* | — |

**Aucune variable n'est indisponible à l'instant de la prédiction.**

---

## 15. Audit de l'horizon t+1

Deux tests symétriques, sur données synthétiques déterministes :

| Test | Résultat |
|---|---|
| `y(t)` remplacé par 10⁹ → variables de t | **aucune ne bouge** 🟢 |
| `y(t+1)` remplacé par 10⁹ → variables de t | **aucune ne bouge** 🟢 |
| Corrélation au futur vs au présent | aucune variable mieux corrélée au futur 🟢 |

**🟢 Le contrat `X(t) → y(t+1)` est respecté.** Aucune variable n'utilise
`X(t+1)` d'une manière interdite : les calendaires de t+1 sont légitimes, la
cible de t+1 n'est jamais touchée.

---

## 16. Le défaut identifié — encodage cyclique à origine mobile 🟠

> **✅ CORRIGÉ le 2026-08-14.** Ce constat est conservé tel quel pour la trace de
> l'audit. La correction, sa preuve d'équivalence bit à bit sur les données
> existantes et ses 35 tests dédiés sont documentés dans
> `reports/correction_encodage_cyclique.md`.

### Le code

```python
def _cyclique(valeurs, periode, prefixe):
    angle = 2 * np.pi * (valeurs - valeurs.min()) / periode
```

`valeurs.min()` est le minimum **présent dans les données transmises**, et non
l'origine du cycle.

### Démonstration

| Jours présents dans le lot | `jour_semaine = 2` reçoit |
|---|---|
| 0 … 6 (semaine complète) | `sin = +0,9749` |
| 2 … 6 | `sin = 0,0000` |

La même journée reçoit deux encodages différents selon la composition du lot.

### Pourquoi il est invisible aujourd'hui

Sur le jeu construit en batch, les 96 créneaux et les 7 jours de semaine sont
tous présents : `min` coïncide avec la vraie origine. Vérifié aux trois mailles —
les couples (`jour_semaine`, `sin`) sont au nombre de 7, cohérents.

**Les fichiers `features_*.parquet` actuels sont donc corrects, et aucun résultat
publié n'est invalidé.**

### Pourquoi il devient réel en production

| Scénario de scoring | `creneau_sin/cos` faux | `jour_semaine_sin` faux |
|---|---|---|
| **1 seul créneau** (contrat t+1) | **1 / 1** | **1 / 1** |
| 1 journée entière | 0 / 96 | **96 / 96** |
| 1 semaine complète | 0 / 672 | 0 / 672 |

Scorer le créneau 73 (18 h 00) seul donne `creneau_sin = 0,0000` au lieu de
`−1,0000` : le modèle reçoit l'encodage de **minuit** pour une ligne de 18 heures.

### Gravité — bornée

Les quatre variables sin/cos pèsent **0,44 %** du gain total à 15 minutes
(`creneau_sin` 0,231 %, `creneau_cos` 0,184 %, `jour_semaine_sin` 0,021 %,
`jour_semaine_cos` 0,004 %), contre 0,232 % pour les entières correspondantes.
L'effet d'un encodage faux serait donc **mesurable mais faible**, et les variables
entières (`creneau`, `jour_semaine`) restent, elles, toujours correctes.

**Classement 🟠 IMPORTANT** — et non 🔴 : ce n'est pas une fuite, cela n'invalide
aucun résultat publié, mais c'est un défaut de correction qui **se manifesterait
en production** sans lever aucune erreur.

Conformément à la consigne, **le code n'a pas été modifié**. Un test verrouille
le constat (`test_encodage_cyclique_depend_du_lot_score`) et signalera le jour où
le défaut sera corrigé.

---

## 17. Audit de redondance

| Groupe | Relation | Nature |
|---|---|---|
| `jour_du_mois` / `jours_depuis_debut_mois` | **identité exacte**, écart constant de 1, r = **1,0000** | 🟡 redondance **totale** — information strictement nulle |
| `creneau` / `creneau_sin` / `creneau_cos` | même information, deux encodages | 🟢 utile (arbres vs modèles linéaires), assumé dans le code |
| `jour_semaine` / `est_weekend` / `est_dimanche` | r = 0,789 | 🟢 utile — seuils prêts à l'emploi |
| `lag_1` … `lag_4` / `moy_4` | corrélées, non redondantes | 🟢 |
| `lag_96` / `moy_meme_creneau_7j` | une valeur vs une moyenne | 🟢 |
| Aucune paire lag/rolling | **|r| > 0,90 : aucune** | 🟢 |

**La redondance n'est pas un défaut pour LightGBM** — les arbres y sont
insensibles, au coût près d'un partage d'importance qui complique la lecture.
Seul `jours_depuis_debut_mois` est *exactement* dérivable d'une autre variable
(0,004 % de gain, contre 0,023 % pour `jour_du_mois`).

---

## 18. Matrice EDA → features

| Signal découvert dans l'EDA | Feature existante ? | Correctement construite ? | Couvert ? |
|---|---|---|---|
| Saisonnalité journalière | `creneau`, `lag_96`, `moy_meme_creneau_7j/28j` | ✔ 100 % (§3, §4) | 🟢 **oui** |
| Saisonnalité hebdomadaire | `lag_672`/`lag_168`/`lag_7`, `jour_semaine` | ✔ 100 % (§3) | 🟢 **oui** |
| Dimanche à part (ratio 0,55) | `est_dimanche`, `jour_semaine` | ✔ | 🟢 **oui** |
| Ramadan — **niveau** (0,66→1,23) | `jour_de_ramadan`, `part_de_ramadan`, `derniere_semaine_ramadan` | ✔ | 🟢 **oui** |
| Ramadan — **forme** (profil 0,09→3,82) | `est_ramadan` + `creneau`, **sans interaction explicite** | ✔ mais implicite | 🟠 **partiel** |
| Effets Aïd | `est_aid_*`, `distance_aid_*` (±7 j) | ✔ | 🟢 **oui** |
| Veille de pont (+13 %) | `est_veille_pont` | ✔ | 🟢 **oui** |
| Fériés hétérogènes (1,02–1,14) | 3 classes **mesurées** en 4.7 | ✔ | 🟢 **oui** |
| Croissance / décroissance produit | `moy_*` courtes vs longues, `lag_1344` | ✔ | 🟢 **oui** |
| Ruptures **tarifaires** | `regime_tarifaire`, `jours_depuis_bascule` (rampe) | ✔ | 🟢 **oui** |
| Ruptures **non annoncées** | aucune variable dédiée | — | 🟡 non anticipable par nature |
| Intermittence | `ect_*`, `moy_*`, `produit` | ✔ | 🟢 **oui** |
| Bascule horaire | journées déclarées, créneaux masqués | ✔ | 🟢 **oui** |
| Position au ftour | **écartée** en 4c, mesure à l'appui (21 min de dérive) | s.o. | 🟢 décision fondée |

---

## 19. Problèmes trouvés — classification

### 🔴 CRITIQUE
**Aucun.** Aucune fuite temporelle, aucune contamination inter-produits, aucune
variable dépendante du futur, aucune violation de l'horizon t+1.

### 🟠 IMPORTANT
1. **Encodage cyclique à origine mobile** (§16). Latent en batch, actif en
   production sur lot partiel. Borné à 0,44 % du gain.
2. **Interaction Ramadan × créneau non explicite** (§6). L'EDA la réclame, le
   profil varie d'un facteur 0,09 à 3,82 selon le créneau. Reconstructible par
   l'arbre, mais non fournie.

### 🟡 À SURVEILLER
3. **Sémantique temporelle des lags garantie par l'ordre du pipeline** (§3), non
   par construction. Inverser deux étapes casserait tout en silence. Désormais
   verrouillé par test.
4. **Coût disproportionné de la montée en charge** (§12) : 10 683 créneaux masqués
   entraînent 68 202 lignes retirées et 734 trous, `lag_1344` propageant le NA
   14 jours plus tard.
5. **Zone de chauffe `min_periods`** (§4) : `moy_672` définie dès 168 observations.
6. **Redondance exacte** `jours_depuis_debut_mois = jour_du_mois − 1` (§17).
7. **Dépendance au référentiel tarifaire externe** (§14) : une bascule non
   déclarée produirait un régime faux sans erreur.

### 🟢 CORRECT
Les 13 décalages, les 14 fenêtres glissantes, les 2 même-créneau, l'isolation des
produits, le contrat zéro/NaN, l'ordre masque → décalages, l'exclusion
d'`actif_en_test`, les variables calendaires, le régime tarifaire.

### ⚪ NON DÉTERMINÉ
8. **Effet réel du défaut cyclique sur la prévision** : le mesurer exigerait un
   entraînement, exclu par le protocole de cet audit.
9. **Gain d'une interaction Ramadan explicite** : idem — et une seule occurrence
   de Ramadan par an limite structurellement ce qui est estimable.

---

## 20. Tests ajoutés

`tests/test_audit_features.py` — **28 tests**, aucun artificiel : chacun vérifie
une propriété réelle du pipeline.

| Classe | Tests | Vérifie |
|---|---|---|
| `TestSemantiqueDesLags` | 9 | `lag_k(t) = y(t−k)` ; `lag_96` = 24 h ; `lag_672` = 7 j ; **le piège du trou de grille** et sa neutralisation par l'ordre du pipeline |
| `TestFenetresGlissantes` | 6 | exclusion de t ; `y(t)` = 10⁹ ne change rien ; `min_periods` |
| `TestIsolationDesProduits` | 3 | A (1000) ne contamine pas B (0) ; frontière NA ; tri non conforme refusé |
| `TestHorizonTPlusUn` | 2 | `y(t+1)` ne change aucune variable de t ; pas de corrélation anormale au futur |
| `TestVariablesTemporelles` | 5 | cercle unité ; continuité 96↔1 ; invariance des entières ; **défaut cyclique verrouillé** ; redondance exacte |
| `TestMailleJour` | 2 | pas de même-créneau au jour ; `colonnes_produites` dit la vérité |

**Résultat** : `pytest tests/` → **1034 passés, 1 ignoré**. Aucune régression.

---

## 21. Verdict final

**A. Le feature engineering actuel est-il techniquement correct ?**
🟢 **Oui.** Un seul défaut de correction (encodage cyclique), latent et borné à
0,44 % du gain. Tout le reste est exact.

**B. Existe-t-il une fuite temporelle ?**
🟢 **Non.** Vérifié par quatre voies indépendantes : reconstruction temporelle
exhaustive sur 2 555 978 lignes, test `y(t)` = 10⁹, test `y(t+1)` = 10⁹, et
corrélation futur/présent. Aucune variable ne voit sa propre cible ni le futur.

**C. Les features respectent-elles réellement t+1 ?**
🟢 **Oui.** Aucune variable de t ne bouge quand `y(t)` ou `y(t+1)` change.

**D. Les lags et rolling représentent-ils réellement les périodes annoncées ?**
🟢 **Oui, à 100,0000 %.** `lag_96` = 24 h, `lag_672` = 7 j, `lag_1344` = 14 j,
sur la totalité des lignes des trois mailles, **y compris aux 734 discontinuités**
— parce que les variables sont calculées sur la grille complète avant tout
retrait. Seule réserve : 1 094 valeurs de `moy_meme_creneau_28j` en zone de
chauffe (rangs 0–13), bénignes et expliquées.

**E. Les features sont-elles cohérentes avec les signaux de l'EDA ?**
🟢 **Oui, 13 signaux sur 14 pleinement couverts.**

**F. Informations découvertes dans l'EDA mais absentes des features ?**
🟠 **Une seule :** l'**interaction Ramadan × créneau**. Le niveau est couvert, la
déformation du profil ne l'est qu'implicitement. Signalée, **non ajoutée**.

**G. Features présentes mais conceptuellement incorrectes ?**
🟠 **Une seule :** l'encodage cyclique à origine mobile — incorrect *par
construction*, correct *sur le jeu actuel* par coïncidence de composition.
🟡 Une redondance exacte sans valeur ajoutée (`jours_depuis_debut_mois`).

**H. Problèmes par gravité :**
🔴 **0 critique** · 🟠 **2 importants** · 🟡 **5 à surveiller** · ⚪ **2 non
déterminés**

**I. Le feature engineering est-il assez fiable pour continuer la modélisation ?**
🟢 **Oui, sans réserve.** Aucun des problèmes n'affecte les résultats déjà
publiés : le défaut cyclique est inactif en batch, l'interaction Ramadan est
reconstructible, et les redondances sont sans effet sur des arbres. Les
expériences menées (Optuna, `delta_*`, ratios) reposent sur des variables
**correctes** — leurs conclusions négatives mesurent bien le phénomène et non un
artefact de construction.

Ce point mérite d'être souligné : il **renforce** la conclusion de saturation du
canal « features ». Si les variables avaient été mal construites, l'absence de
gain aurait pu s'expliquer par un défaut ; ce n'est pas le cas.

**J. Incertitudes ouvertes :**
1. L'effet du défaut cyclique en production **n'est pas mesuré** (exigerait un
   entraînement, hors protocole).
2. Le gain d'une interaction Ramadan explicite **n'est pas mesuré** — et deux
   occurrences de Ramadan limitent ce qui est estimable.
3. Le comportement du pipeline sur un **lot de scoring partiel** n'est testé que
   pour les variables temporelles ; la chaîne de service complète n'existe pas
   encore.
4. La tenue à jour du **référentiel tarifaire** est une dépendance
   organisationnelle, pas technique.

---

## 22. Ce que cet audit n'a pas fait

Conformément au protocole : **aucun modèle entraîné**, aucune variable créée,
modifiée ou supprimée, aucun fichier du pipeline touché, le jeu de test jamais
ouvert, aucune optimisation lancée.

**Fichiers créés** : `reports/audit_feature_engineering.md`,
`tests/test_audit_features.py`.
**Fichiers modifiés** : aucun.
