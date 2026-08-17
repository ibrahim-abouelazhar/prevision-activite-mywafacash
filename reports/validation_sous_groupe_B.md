# Validation du sous-groupe B de la Classe 1

Étude **VALIDER** uniquement. Aucun modèle ML entraîné, aucun Optuna, aucune
recherche de features, aucune fenêtre de moyenne mobile explorée en dehors de
celle décidée par le projet. `charger_test()` n'a jamais été appelé, et le module
livré ne peut pas l'appeler (contrôle par arbre syntaxique,
`tests/test_subgroup_B.py`).

Périmètre des chiffres : **jeu de développement seul**, 2025-01-15 → 2026-05-17.
Le test 2026-05-18 → 2026-07-27 reste scellé.

Livrables : `src/models/validate_subgroup_B.py`, `tests/test_subgroup_B.py`,
`notebooks/12_validation_sous_groupe_B.ipynb`.

---

## 1. Objet et question posée

Le sous-groupe B rassemble les deux produits pour lesquels le tableau consolidé
retient une règle/statistique plutôt qu'un modèle ML :

| Produit | Classe | Traitement décidé |
|---|---|---|
| Virement reçu | 2 | Jour — règle paie mensuelle |
| Annulation cash express | 2 | Jour — moyenne mobile 7 jours |

La question n'est pas « peut-on faire mieux ? » mais :

> Ces deux règles sont-elles suffisamment définies, suffisamment fiables et
> suffisamment robustes pour être **gelées avant le test** ?

Un verdict « non concluant » est un résultat acceptable ; une validation
artificielle ne l'est pas.

> **Note de cadrage.** Une note de session antérieure décrivait le sous-groupe B
> comme deux produits identiques bit à bit et éteints depuis le 2025-10-20. Cette
> description ne correspond pas au périmètre étudié ici. Les deux séries de ce
> rapport sont **distinctes** (corrélation journalière 0,073), **toutes deux
> actives jusqu'au 2026-05-17**, et leurs volumes diffèrent d'un facteur 1 200.
> Le périmètre retenu est celui du tableau consolidé rappelé ci-dessus.
> Vérification : corrélation journalière **0,073** sur 487 jours communs, séries
> non identiques.

---

## 2. Étape 1 — Audit des deux séries

Grille journalière **réindexée sur le calendrier complet** avant tout décalage :
c'est la précaution documentée dans `reports/test_annulation_cash_express.md`
(un `shift` positionnel sur une grille trouée désigne la mauvaise date et fausse
silencieusement toutes les métriques). Sur l'extraction courante, les deux séries
sont contiguës — 487 et 488 jours sans trou — mais la réindexation est conservée
comme garde-fou.

| Produit | Fréquence | N | Moyenne | Médiane | % zéro | Max | Volume total |
|---|---|---:|---:|---:|---:|---:|---:|
| Virement reçu | jour | 487 | 3 945,3 | 222 | 32,7 % | 108 155 | 1 921 364 |
| Annulation cash express | jour | 488 | 3,20 | 2 | 18,4 % | 20 | 1 560 |

### 2.1 Virement reçu — deux processus superposés

| Indicateur | Valeur |
|---|---:|
| Période | 2025-01-16 → 2026-05-17 |
| Jours actifs | 328 / 487 |
| Variance | 299 469 171 |
| q90 / q99 | 1 734,6 / 98 323,1 |

Le rapport variance/moyenne dépasse **75 000** : la série n'est pas un processus
de comptage ordinaire. Le profil hebdomadaire explique pourquoi les 32,7 % de
zéros ne sont pas de l'intermittence :

| Jour | lun | mar | mer | jeu | ven | sam | dim |
|---|---:|---:|---:|---:|---:|---:|---:|
| Moyenne | 9 468 | 3 544 | 5 282 | 4 518 | 4 897 | **0** | **0** |
| Médiane | 711 | 222 | 942 | 554 | 634 | 0 | 0 |

**Le week-end est structurellement nul (140 jours sur 140).** Les zéros *sont* le
week-end ; en semaine le produit est actif tous les jours. L'écart entre médiane
(222) et moyenne (3 945) situe le reste : un flux ouvré de fond de quelques
centaines de transactions, plus **17 méga-batchs de ~95 000** sur 17 mois. Ces 17
journées portent **1,68 M sur 1,92 M de volume, soit 87 %**.

C'est le fait structurant : prévoir ce produit, c'est presque entièrement prévoir
**quand** tombent 17 journées.

### 2.2 Annulation cash express — bruit de comptage de faible intensité

| Indicateur | Valeur |
|---|---:|
| Période | 2025-01-15 → 2026-05-17 |
| Jours actifs | 398 / 488 |
| Variance | 10,92 |
| Variance / moyenne | **3,42** |
| q90 / q99 | 8 / 15 |

Le profil hebdomadaire est **plat** — moyennes de 2,56 (dimanche) à 3,60 (jeudi),
sans jour nul. Aucune saisonnalité hebdomadaire exploitable.

L'autocorrélation journalière est faible et sans structure :

| lag | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 14 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ACF | 0,361 | 0,318 | 0,311 | 0,212 | 0,305 | 0,262 | **0,281** | 0,154 |

Le lag 7 (0,281) **ne se détache pas** de ses voisins — pas de pic hebdomadaire.
La décroissance lente et régulière de 0,36 vers 0,15 est la signature d'un
**niveau local dérivant lentement**, sans cycle. C'est exactement le régime où
une moyenne mobile courte est l'estimateur naturel : il n'y a rien d'autre à
capter qu'un niveau.

La dérive du niveau est réelle et non négligeable :

| Trimestre | 2025-T1 | T2 | T3 | T4 | 2026-T1 | T2 |
|---|---:|---:|---:|---:|---:|---:|
| Moyenne/jour | 2,47 | 1,57 | 2,77 | **6,17** | 2,81 | 3,26 |

Le pic du T4 2025 (6,17, soit ×3,9 par rapport au T2) est un changement de régime
transitoire — il détermine la difficulté du pli 1 et du pli 2.

---

## 3. Étape 2-3 — Formalisation des règles

### 3.1 Annulation cash express — MM7

Pour la prévision de la date `t` :

$$\hat{y}(t) = \frac{1}{7}\sum_{i=1}^{7} y(t-i)$$

Implémentation : `serie.shift(1).rolling(7, min_periods=7).mean()`. Le `shift(1)`
**précède** le `rolling` : la fenêtre s'arrête à `t-1`.

- **Fenêtre strictement passée** : oui, vérifié par perturbation et par troncature.
- **Valeurs manquantes** : `min_periods=7` rend la prévision indéfinie tant que
  les 7 jours ne sont pas tous connus, au démarrage comme après un trou. Une
  moyenne sur 2 jours porterait le même nom sans avoir la même variance ;
  `_aligner` exclut proprement les points indéfinis plutôt que de noter la règle
  sur une prévision dégradée.
- **Inconnu ≠ zéro** : testé explicitement (`test_mm7_ne_confond_jamais_inconnu_et_zero`).

### 3.2 Virement reçu — règle paie mensuelle

$$\hat{y}(t) = \begin{cases}
\mathrm{med}\{v_1, v_2, v_3\} & \text{si } t \text{ est un jour de paie} \\
\frac{1}{7}\sum_{i=1}^{7} y^{\ast}(t-i) & \text{sinon}
\end{cases}$$

où $v_1,v_2,v_3$ sont les volumes des **3 derniers jours de paie antérieurs à
$t$** (médiane, non moyenne : un événement aberrant déplacerait la moyenne de
tous les mois suivants), et $y^{\ast}$ est la série **privée de ses jours de
paie**. Sans cette exclusion, un batch de 95 000 resterait sept jours dans la
fenêtre courante et gonflerait tous les jours ouvrés suivants — testé
(`test_le_niveau_courant_ignore_les_jours_de_paie`).

**Détection du jour de paie**, dérivée du seul calendrier :

1. repérer le **dernier jour ouvré du mois** (ni week-end, ni férié chômé) ;
2. si ce jour est un **vendredi**, l'événement bascule au **lundi ouvré suivant** ;
   sinon il tombe ce jour même.

La date ne consomme **aucune observation de la cible** : elle est annonçable à
l'avance, ce qui est la condition d'usage en production.

**Dépendance externe** : le référentiel des fériés chômés,
`data/calendar/feries_civils.csv` et `feries_religieux.csv`. Il existe, il est
chargé par `src.calendar.calendrier_maroc`, et il couvre la période. Les entrées
de type `periode` (Ramadan) sont écartées : ce sont des effets comportementaux,
pas des fermetures.

---

## 4. Étape 9 — Analyse spécifique « paie » : la règle est-elle vraie ?

C'est le point le plus important du rapport, et il ne confirme **pas** entièrement
la documentation existante.

### 4.1 Détection des événements

En prenant comme événement réel toute journée à plus de 50 000 transactions
(17 journées, le seuil est sans ambiguïté : le q99 vaut 98 323 et le reste de la
série plafonne à ~20 000) :

| | Nombre |
|---|---:|
| Événements réels | 17 |
| Dates désignées par la règle | 16 |
| **Vrais positifs** | **13** |
| Faux positifs | 3 (2025-02-03, 2025-03-03, 2025-09-01) |
| Faux négatifs | 4 (2025-01-31, 2025-02-28, 2025-08-29, 2025-09-04) |

**13/17, et non 16/16.** Le rapport `reports/test_batch_produits.md` annonçait
« 16 mois sur 16 » — cette lecture confondait *l'existence* d'un événement par
mois de paie (qui est vraie) avec *la prédictibilité de sa date* (qui l'est
moins).

### 4.2 D'où viennent les erreurs : le report du vendredi n'est pas déterministe

Les 3 faux positifs et 3 des 4 faux négatifs sont **le même phénomène**. Sur les
9 fins de mois tombant un vendredi :

| Mois de paie | Dernier ouvré | Date de l'événement | Délai | Reporté ? |
|---|---|---|---:|---|
| 2025-01 | 31/01 (ven) | 2025-01-31 | 0 | **non** |
| 2025-02 | 28/02 (ven) | 2025-02-28 | 0 | **non** |
| 2025-03 | 28/03 (ven) | 2025-04-02 | 5 | oui |
| 2025-05 | 30/05 (ven) | 2025-06-02 | 3 | oui |
| 2025-08 | 29/08 (ven) | 2025-08-29 | 0 | **non** |
| 2025-10 | 31/10 (ven) | 2025-11-03 | 3 | oui |
| 2025-11 | 28/11 (ven) | 2025-12-01 | 3 | oui |
| 2026-01 | 30/01 (ven) | 2026-02-02 | 3 | oui |
| 2026-02 | 27/02 (ven) | 2026-03-02 | 3 | oui |

**6 reports sur 9, pas 5 sur 5.** La documentation existante ne comptait que les
reports observés, sans compter les vendredis payés le jour même — un biais de
sélection.

Deux observations tempèrent ce constat :

1. **Les 3 exceptions sont toutes anciennes** : janvier, février et août 2025.
   Les **6 derniers vendredis consécutifs ont tous été reportés**, sans exception
   depuis octobre 2025. Le comportement s'est stabilisé, ou bien la règle a
   changé en cours de période.
2. **Le report reste très largement le bon pari.** Comparaison directe des deux
   variantes sur les 4 plis :

| Variante | MAE pli 1 | pli 2 | pli 3 | pli 4 | **MAE moyen** |
|---|---:|---:|---:|---:|---:|
| **Avec report du vendredi** | 1 531 | 675 | 473 | 1 225 | **976** |
| Sans report (dernier ouvré strict) | 7 927 | 5 860 | 7 619 | 4 704 | **6 527** |

Appliquer le report divise la MAE par **6,7**. La règle documentée est donc la
bonne décision malgré son imperfection — mais elle est **probabiliste (6/9), pas
déterministe**, et c'est ainsi qu'elle doit être présentée.

### 4.3 Réponse à la question posée

> « Peut-on appliquer cette règle avec les données actuellement disponibles ? »

**Oui.** La date se calcule à partir du seul calendrier civil et religieux, déjà
présent au projet. Aucune information externe n'est requise pour *appliquer* la
règle.

**Mais** une information métier permettrait de lever l'ambiguïté résiduelle : la
convention exacte de l'émetteur des virements de paie sur les fins de mois
tombant un vendredi. C'est une **dépendance métier pour la fiabilité**, pas pour
l'applicabilité — la distinction est importante et est reprise au verdict.

---

## 5. Étapes 4-6 — Baselines et backtesting

Protocole : les **4 plis officiels** de `generer_plis()`, dates inchangées,
stratégie `fenetre_extensible`. Dénominateur du MASE = MAE du naïf saisonnier de
période 7 **sur l'entraînement du pli** (convention officielle). Alpha du lissage
exponentiel réajusté sur l'entraînement de chaque pli. Baselines : les 5 du
projet, aucune ajoutée.

### 5.1 Virement reçu

| Pli | MAE règle | RMSE | MASE | Biais | MAE mm4s | **Gain** | Gagne ? |
|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 1 530,9 | 2 472,6 | 0,212 | +69,9 | 5 753,8 | **+73,4 %** | ✅ |
| 2 | 675,4 | 951,6 | 0,095 | −56,2 | 6 715,1 | **+89,9 %** | ✅ |
| 3 | 472,7 | 673,4 | 0,066 | +26,0 | 5 937,6 | **+92,0 %** | ✅ |
| 4 | 1 225,0 | 2 094,2 | 0,169 | −203,8 | 7 848,8 | **+84,4 %** | ✅ |

Gain moyen **+84,9 %**, médiane +87,2 %, écart-type 8,4 pp, **4 plis gagnés sur 4**.

Contre **toutes** les baselines, sur la moyenne des 4 plis :

| Méthode | MAE moyen |
|---|---:|
| **Règle paie** | **976,0** |
| zéro | 3 931,7 |
| lissage exponentiel | 6 479,5 |
| naïf saisonnier | 7 504,2 |
| moyenne mobile 4s | 6 563,8 |
| persistance | 7 208,1 |

La meilleure baseline est le **prédicteur zéro** (3 932) — signe que la série est
si concentrée que ne rien prévoir bat toutes les méthodes de niveau. La règle le
bat de **75,2 %**, sur 4 plis sur 4.

### 5.2 Annulation cash express

| Pli | MAE MM7 | RMSE | MASE | Biais | MAE mm4s | Gain | Gagne ? |
|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 3,332 | 4,231 | 1,315 | +0,010 | 3,228 | −3,2 % | ❌ |
| 2 | 3,018 | 3,718 | 1,089 | +0,222 | 3,442 | +12,3 % | ✅ |
| 3 | 1,577 | 2,041 | 0,539 | −0,148 | 1,893 | +16,7 % | ✅ |
| 4 | 2,327 | 3,191 | 0,830 | +0,235 | 2,272 | −2,4 % | ❌ |

Gain moyen **+5,9 %**, médiane +5,0 %, écart-type **10,2 pp**, **2 plis sur 4**.

Moyenne des 4 plis, toutes méthodes :

| Méthode | MAE | RMSE | MASE | Biais |
|---|---:|---:|---:|---:|
| lissage exponentiel | **2,528** | **3,272** | **0,930** | +0,069 |
| **MM7** | **2,563** | 3,295 | 0,943 | +0,080 |
| moyenne mobile 4s | 2,709 | 3,562 | 0,994 | **+0,017** |
| naïf saisonnier | 3,183 | 4,238 | 1,169 | +0,112 |
| persistance | 3,290 | 4,258 | 1,212 | +0,031 |
| zéro | 4,219 | 5,313 | 1,564 | −4,219 |

MM7 est **deuxième sur six**, à **1,4 % du lissage exponentiel** — un écart sans
signification pratique sur une série dont la moyenne est 3,2 transactions/jour :
1,4 % de 2,56 vaut **0,035 transaction par jour**. Les deux méthodes sont, en
pratique, équivalentes.

MM7 bat nettement les trois baselines structurelles (naïf saisonnier +19 %,
persistance +22 %, zéro +39 %), ce qui confirme le diagnostic de la §2.2 : il y a
un niveau local à estimer, et il n'y a que cela.

**Le MASE dépasse 1 sur 2 plis** (1,315 et 1,089) : sur les plis 1 et 2, MM7 fait
moins bien que le naïf saisonnier calculé sur l'entraînement. C'est le coût du
changement de régime du T4 2025 — aucune méthode de niveau ne suit une
multiplication par 3,9 de l'intensité. La moyenne mobile 4 semaines subit
exactement le même sort (MASE 1,274 et 1,243).

---

## 6. Étape 7 — Robustesse

### 6.1 Virement reçu

**Stabilité inter-plis** : gains de 73,4 % à 92,0 %, écart-type 8,4 pp. Le gain
est du même ordre de grandeur sur les 4 plis, et son minimum (73,4 %) reste très
au-dessus de tout seuil de décision. Aucun pli n'est perdu.

**Segmentation sur la validation réunie (plis 1-4, 224 jours)** :

| Segment | n | MAE | Biais | Volume réel | **Ratio de volume** |
|---|---:|---:|---:|---:|---:|
| Jours de paie | 7 | 2 381,7 | −2 216,3 | 694 046 | **0,978** |
| Hors paie | 217 | 930,7 | +29,1 | 186 650 | 1,034 |

Les deux segments sont sains. Le **ratio de volume de 0,978 sur les jours de
paie** est le chiffre décisif : la règle restitue 97,8 % du volume des méga-batchs.
À comparer aux 13–29 % des modèles à perte Poisson (`reports/test_batch_produits.md`)
et aux 0,70 de la version antérieure de la règle. Le biais hors paie (+29 sur une
moyenne de ~860) est négligeable.

**Sensibilité aux mois particuliers** : les 3 vendredis mal classés (janvier,
février, août 2025) tombent tous **avant le début du pli 1** (2025-10-06). Les
plis de validation ne contiennent donc **aucun** cas d'exception au report — les
gains de 73–92 % sont mesurés sur une période où la règle du vendredi a été
respectée 6 fois sur 6. **C'est la principale réserve de cette étude** : la
performance mesurée ne reflète pas le risque d'exception, qui est réel (3 cas
historiques) mais absent de la fenêtre d'évaluation.

Ordre de grandeur du risque : une exception non anticipée coûte deux erreurs de
~95 000 (un faux positif et un faux négatif) sur un pli de 56 jours, soit
**~3 400 de MAE** ajoutés — la règle passerait de ~976 à ~4 400, resterait
meilleure que le prédicteur zéro (3 932) mais de peu.

### 6.2 Annulation cash express

**Stabilité inter-plis** : écart-type du gain de 10,2 pp pour un gain moyen de
5,9 pp. **La dispersion vaut 1,7 fois le gain** — le signe même du résultat
change d'un pli à l'autre. C'est le critère qui empêche de conclure à une
supériorité sur la moyenne mobile 4 semaines.

**Comportement sur les pics** (seuil = q95 de l'entraînement du pli 1, soit 9,6) :

| Segment | n | MAE | Biais |
|---|---:|---:|---:|
| Pics (> 9,6) | 41 | 4,98 | **−4,82** |
| Régime normal | 183 | 2,02 | +1,18 |

Le biais de −4,82 sur les pics est **structurel et attendu** : une moyenne mobile
est un estimateur de niveau, elle ne peut pas anticiper un dépassement. Elle
sous-estime les pics de presque toute leur amplitude. Ce n'est pas un défaut
d'implémentation mais la limite de la classe de méthode — et cela vaut
identiquement pour toutes les baselines de niveau.

Le biais global reste faible (+0,080 en moyenne, soit 2,5 % de la moyenne de la
série), les sur- et sous-estimations se compensant entre régime normal et pics.

---

## 7. Étape 8 — Test d'extrapolation

### Virement reçu

| Pli | max(train) | max(validation) | n hors domaine | % obs. | **% volume** |
|---:|---:|---:|---:|---:|---:|
| 1 | 100 712 | 95 806 | 0 | 0,00 | 0,00 |
| 2 | 100 712 | 98 263 | 0 | 0,00 | 0,00 |
| 3 | 100 712 | 97 899 | 0 | 0,00 | 0,00 |
| 4 | 100 712 | **108 155** | 1 | 1,79 | **42,35 %** |

Le pli 4 contient une journée au-dessus de tout l'historique (108 155 contre
100 712), et **cette seule journée porte 42 % du volume du pli**. La règle
prévoit 97 899 (médiane des 3 derniers) contre 108 155 réalisés : un déficit de
10 256, soit 9,5 %. C'est précisément ce qui explique que le pli 4 soit le
deuxième moins bon (MAE 1 225, biais −203,8).

L'événement est absorbé sans dégradation majeure parce que la règle prévoit le
**bon ordre de grandeur** au **bon jour**. Un modèle qui aurait manqué la date
aurait encaissé l'erreur complète de 108 155.

### Annulation cash express

| Pli | max(train) | max(validation) | n hors domaine | % obs. | % volume |
|---:|---:|---:|---:|---:|---:|
| 1 | 15 | **20** | 3 | 5,36 | 14,82 |
| 2 | 20 | 15 | 0 | 0,00 | 0,00 |
| 3 | 20 | 8 | 0 | 0,00 | 0,00 |
| 4 | 20 | 14 | 0 | 0,00 | 0,00 |

Seul le pli 1 sort du domaine (3 journées, 14,8 % du volume) — c'est le pic du
T4 2025 et cela explique que le pli 1 soit le seul où MM7 est nettement battue.
Une fois ce maximum de 20 intégré à l'historique, plus aucun dépassement.

---

## 8. Étape 10 — Analyse spécifique MM7

Conformément à la consigne, **aucune fenêtre alternative (MM3, MM5, MM14, MM28…)
n'a été testée** : ce serait une recherche d'hyperparamètre, pas une validation.
MM7 est comparée aux seules baselines officielles.

Trois éléments justifient MM7 sur le plan du mécanisme :

1. **L'ACF ne présente aucun pic hebdomadaire** (lag 7 = 0,281, indistinct de ses
   voisins) et décroît régulièrement de 0,36 à 0,15. Il y a un niveau local, et
   rien d'autre. Une moyenne mobile est l'estimateur naturel de ce régime.
2. **Le profil hebdomadaire est plat** (2,56 à 3,60 selon le jour) : une méthode
   qui compare des instants comparables — le naïf saisonnier, la moyenne mobile
   4 semaines — ne dispose d'aucun signal supplémentaire à exploiter. C'est
   confirmé : le naïf saisonnier est battu de 19 %.
3. **La fenêtre de 7 jours est cohérente avec la dérive observée** : le niveau
   bouge d'un facteur 3,9 en un trimestre, ce qui exige une fenêtre courte ; mais
   l'intensité de 3,2/jour exige de moyenner assez de jours pour que le bruit de
   Poisson ne domine pas. 7 jours est un compromis défendable, et il a de plus
   l'avantage d'être un cycle calendaire entier — donc insensible au jour de
   semaine, ce qui est exactement souhaitable sur un profil plat.

**MM7 est donc cohérente avec le comportement de la série et correctement
définie.** Ce qu'elle n'établit pas, c'est une supériorité sur les baselines de
niveau : le lissage exponentiel fait 1,4 % de mieux et la moyenne mobile 4
semaines 5,9 % de moins, les trois méthodes se tenant dans un mouchoir de poche.

**Piste future, non intégrée** : le lissage exponentiel obtient un MAE moyen
légèrement inférieur (2,528 vs 2,563) et gagne 3 plis sur 4 contre MM7. L'écart
(0,035 transaction/jour) est sans portée opérationnelle et ne justifie pas de
modifier la décision du projet. Documenté ici comme observation, **pas comme
recommandation de changement**.

---

## 9. Étape 11 — Contrôles anti-fuite

Deux contrôles complémentaires, appliqués aux deux règles
(`verifier_contrat_temporel`) :

- **perturbation** — multiplier par 1 000 la valeur d'une date `t` et vérifier
  qu'aucune prévision de date ≤ `t` ne bouge. Attrape une fenêtre centrée ou un
  `shift` oublié ;
- **troncature** — recalculer la règle sur la série coupée à `t` et vérifier que
  la prévision de `t` est inchangée. Attrape une statistique ajustée sur la série
  entière (moyenne globale, paramètre optimisé a posteriori), que la perturbation
  ponctuelle laisserait passer.

| Règle | Essais | Violations perturbation | Violations troncature |
|---|---:|---:|---:|
| Règle paie | 25 | **0** | **0** |
| MM7 | 25 | **0** | **0** |

Contrôles complémentaires, tous passés (18 tests, `tests/test_subgroup_B.py`) :

- déterminisme des deux règles sur appels répétés ;
- isolation par produit (les séries sont extraites indépendamment) ;
- une date absente devient `NaN`, jamais `0` ;
- le jour de paie ne se prédit jamais lui-même (le premier événement reste `NaN`) ;
- le niveau courant exclut bien les jours de paie ;
- **le module ne peut pas appeler `charger_test()`** — vérifié par analyse de
  l'arbre syntaxique, et non par recherche de chaîne (la docstring mentionne la
  fonction pour expliquer pourquoi elle n'est pas utilisée).

Le dénominateur du MASE est calculé sur l'entraînement de chaque pli, jamais sur
la fenêtre évaluée. L'alpha du lissage exponentiel est réajusté sur chaque
entraînement.

**Aucune fuite détectée.**

---

## 10. Étape 12 — Décision par produit

### Virement reçu

**Hypothèse.** La série est un flux ouvré de fond plus un méga-batch de paie
mensuel dont la date est déterminée par le calendrier ; s'engager sur un jour
unique bat toute méthode qui dilue la masse.

**Preuve.** 17 événements sur 17 mois, portant 87 % du volume. La règle
calendaire en désigne correctement **13 sur 17**. Le report du vendredi est vérifié
**6 fois sur 9**, et **6 fois sur les 6 dernières**. Appliquer le report divise la
MAE par 6,7 (976 contre 6 527).

**Performance.** MAE moyenne **976** sur les 4 plis, MASE de 0,066 à 0,212 — très
au-dessous de 1 partout. Ratio de volume sur les jours de paie : **0,978**.

**Baseline.** Bat la moyenne mobile 4 semaines de **+84,9 %** et la meilleure
baseline (le prédicteur zéro, 3 932) de **+75,2 %**, sur **4 plis sur 4**.

**Robustesse.** Gains de 73 % à 92 %, écart-type 8,4 pp. Les deux segments (paie
et hors paie) sont sains. Réserve : les 3 exceptions historiques au report du
vendredi sont toutes antérieures aux plis de validation, donc la performance
mesurée ne reflète pas ce risque. Une exception non anticipée ajouterait ~3 400
de MAE, laissant la règle au niveau du prédicteur zéro sans passer dessous.

**Dépendance métier.** *Pour appliquer la règle* : aucune — le référentiel
calendaire du projet suffit. *Pour lever l'ambiguïté résiduelle* : la convention
exacte de l'émetteur sur les fins de mois tombant un vendredi (6 reports sur 9).

**Verdict : A — règle validée**, avec la réserve documentée sur le vendredi. Les
six critères de la section 15 sont satisfaits : contrat temporel respecté,
définition sans ambiguïté algorithmique, supériorité robuste (4/4 plis, marge
d'un ordre de grandeur), aucune information indisponible, stabilité inter-plis,
mécanisme cohérent avec l'analyse métier.

---

### Annulation cash express

**Hypothèse.** La série est un comptage de faible intensité dont le seul signal
exploitable est un niveau local dérivant lentement ; une moyenne mobile courte
suffit.

**Preuve.** ACF sans pic hebdomadaire (lag 7 = 0,281, indistinct), profil
hebdomadaire plat (2,56 à 3,60), niveau variant d'un facteur 3,9 en un trimestre.
L'hypothèse « niveau local, rien d'autre » est confirmée.

**Performance.** MAE moyenne **2,563**, MASE de 0,539 à 1,315 — **supérieur à 1
sur 2 plis sur 4**.

**Baseline.** Contre la moyenne mobile 4 semaines : gain moyen +5,9 %, mais **2
plis gagnés sur 4** et un écart-type de gain (10,2 pp) supérieur au gain lui-même.
Contre la meilleure baseline (lissage exponentiel) : **−1,1 %**, 1 pli gagné sur 4.
MM7 bat en revanche nettement le naïf saisonnier (+19 %), la persistance (+22 %)
et le zéro (+39 %).

**Robustesse.** Insuffisante pour départager MM7 des autres méthodes de niveau :
le signe du gain change selon le pli. Sous-estimation structurelle des pics
(biais −4,82), inhérente à la classe de méthode et partagée par toutes les
baselines de niveau. Biais global faible (+0,080).

**Dépendance métier.** Aucune. La règle ne consomme que l'historique du produit.

**Verdict : B — prometteuse mais non concluante.**

Le critère 3 de la section 15 (« bat ou égale **de manière robuste** la baseline
pertinente ») n'est pas satisfait au sens strict : MM7 ne bat pas la moyenne
mobile 4 semaines de façon robuste, et elle est très légèrement derrière le
lissage exponentiel.

Il faut cependant lire ce verdict correctement : **MM7 « égale » les meilleures
baselines** — les trois méthodes de niveau sont à moins de 6 % les unes des
autres, soit moins de 0,2 transaction par jour. Ce qui n'est pas démontré, c'est
la *supériorité* de MM7, pas son *adéquation*. Les cinq autres critères sont
satisfaits.

**Conséquence pratique.** MM7 est **utilisable et gelable** : elle est bien
définie, sans fuite, sans dépendance externe, cohérente avec la structure de la
série, et aucune méthode disponible ne fait significativement mieux. Ce qui est
non concluant, c'est l'affirmation « MM7 est la meilleure », pas l'affirmation
« MM7 convient ». Aucun élément ne justifie de changer la décision du projet.

---

## 11. Limites de l'étude

1. **Les plis de validation ne contiennent aucune exception au report du
   vendredi.** Les 3 cas historiques sont antérieurs au 2025-10-06. Le gain de
   84,9 % est donc mesuré dans des conditions favorables à la règle.
2. **7 jours de paie seulement dans la validation réunie**, sur 224 jours. Les
   métriques du segment « paie » reposent sur un très petit échantillon.
3. **2 plis sur 4 seulement sont vraiment discriminants pour MM7** : les plis 1
   et 2 sont dominés par le changement de régime du T4 2025, où aucune méthode de
   niveau ne peut réussir.
4. **Aucune p-value n'est rapportée**, conformément à la consigne : avec 4 plis,
   un test de significativité n'apporterait qu'une fausse précision.
5. Le seuil de 50 000 séparant les méga-batchs du flux courant est choisi par
   inspection. Il est sans ambiguïté sur cette série (q99 = 98 323, reste ≤ 20 000)
   mais reste une convention.

## 12. Pistes futures — documentées, non intégrées

- Le **lissage exponentiel** fait marginalement mieux que MM7 sur Annulation cash
  express (2,528 vs 2,563 ; 3 plis sur 4). Écart sans portée opérationnelle.
- La règle paie pourrait **pondérer le report du vendredi** au lieu de s'y
  engager (par exemple répartir 80/20 entre lundi et vendredi). Cela réduirait le
  coût d'une exception, mais au prix de la propriété d'engagement qui fait
  précisément la valeur de la règle.
- Le **volume engagé** pourrait tenir compte de la tendance (les 3 derniers
  événements donnent 97 899 contre 108 155 réalisés au pli 4). Une médiane
  pondérée ou une régression sur 3 points serait une piste — non testée ici,
  puisque ce serait modifier la règle décidée.

---

## 13. Tableau de synthèse

| Produit | Stratégie | Baseline de référence | Gain | Robustesse | Dépendance métier | Verdict |
|---|---|---|---:|---|---|---|
| Virement reçu | Règle paie mensuelle (jour) | moyenne mobile 4s | **+84,9 %** (4/4 plis) | Élevée (σ 8,4 pp) ; réserve sur les exceptions du vendredi | Aucune pour appliquer ; convention du vendredi pour fiabiliser | **A — validée** |
| Annulation cash express | MM7 (jour) | moyenne mobile 4s | +5,9 % (2/4 plis) | Faible (σ 10,2 pp > gain) | Aucune | **B — prometteuse, non concluante** |

---

# VERDICT GLOBAL DU SOUS-GROUPE B

**B est validé comme sous-groupe non-ML, avec deux niveaux de confiance
distincts.** Les deux produits sont confirmés dans la Classe 2 : aucun des deux
ne justifie un modèle ML, et pour les deux la démonstration attendue est faite —
« une règle simple est suffisamment fiable pour ne pas utiliser un modèle ML ».

**Pour quels produits, et avec quelle règle exacte ?**

- **Virement reçu — validé (A).** Règle : jour de paie = dernier jour ouvré du
  mois, reporté au lundi ouvré suivant si ce jour est un vendredi ; volume
  prévu = médiane des 3 derniers événements ; les autres jours = moyenne des 7
  derniers jours hors paie. Prêt à être gelé.
- **Annulation cash express — retenu, non démontré supérieur (B).** Règle :
  moyenne des 7 jours précédents, fenêtre strictement passée, indéfinie tant que
  les 7 jours ne sont pas connus. Gelable, car aucune alternative disponible ne
  fait significativement mieux.

**Pourquoi ?** Pour Virement reçu, parce que 87 % du volume tient en 17 journées
dont la date est calendairement prévisible : s'engager sur un jour bat de 75 %
la meilleure baseline, sur les 4 plis, et restitue 97,8 % du volume des batchs —
là où les modèles à perte Poisson n'en restituent que 13 à 29 %. Pour Annulation
cash express, parce que la série ne contient qu'un niveau local de très faible
intensité (3,2/jour) : il n'y a aucune structure qu'un modèle ML pourrait
apprendre, et MM7 se situe à moins de 1,4 % de la meilleure méthode disponible.

**Quelles limites ?** La performance de la règle paie est mesurée sur une fenêtre
qui ne contient aucune exception au report du vendredi, alors que 3 exceptions
existent dans l'historique — le risque réel est donc sous-estimé par les chiffres
publiés. Pour MM7, la dispersion inter-plis dépasse le gain : sa supériorité sur
les autres méthodes de niveau n'est pas établie, seulement son équivalence.

**Quelles informations métier manquent ?** Une seule, et elle ne bloque pas le
gel : **la convention de l'émetteur des virements de paie lorsque le dernier jour
ouvré du mois tombe un vendredi.** Les données montrent 6 reports sur 9, dont les
6 derniers consécutifs — la règle est le bon pari, mais une confirmation métier
transformerait une régularité empirique en règle certaine. Question à poser à
l'encadrant.

**Aucune décision du projet n'a été modifiée.** La correction apportée à la
documentation existante porte sur un chiffre (le report du vendredi est vérifié
6/9 et non 5/5 ; la détection des événements est de 13/17 et non 16/16), pas sur
la stratégie, qui reste celle du tableau consolidé et qui est confirmée par les
mesures.
