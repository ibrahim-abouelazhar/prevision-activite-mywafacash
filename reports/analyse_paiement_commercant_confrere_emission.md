# Analyse du produit « Paiement Commerçant emission Confrère »

**Phase : COMPRENDRE → ANALYSER** (méthodologie COMPRENDRE → ANALYSER → TESTER → DÉCIDER).

Périmètre : développement uniquement (`date < 2026-05-18`), 502 jours, 48 192 créneaux
de 15 min. `charger_test()` n'a pas été appelé, le test scellé reste fermé. Aucun modèle
entraîné, aucun Optuna, aucune modification de `config.yaml`, des features, des plis, du
modèle officiel ni des données. Les seuls scripts écrits sont temporaires et hors du code
officiel. **Aucune décision finale n'est prise ici.**

---

## 1. Objectif

Établir le comportement statistique de « Paiement Commerçant emission Confrère », le
comparer quantitativement à son homologue « Paiement commerçant réception Confrère », et
déterminer à quelle maille — si une maille convient — une prévision est raisonnable.

**Résumé en une phrase :** ce produit n'est ni un produit rare homogène ni un jumeau de
son homologue réception ; c'est un produit à **deux régimes séparés par 293 jours de
silence total** (24 janvier → 12 novembre 2025), dont le régime actuel ne contient que
**110 transactions sur 186 jours**, et dont le profil intra-journalier est **instable même
à l'intérieur du régime récent** (corrélation des profils horaires entre les deux moitiés
de ce régime : **0,090**). Le problème n'est donc pas seulement la rareté — c'est que la
seule structure fiable est un niveau, pas une forme.

---

## 2. Diagnostic général

Source : `data/processed/panel_15min.parquet`. **0 créneau masqué** (`donnee_suspecte`) :
tous les zéros sont des zéros observés, pas des trous de collecte. `dans_perimetre = False`
sur la totalité des lignes.

| Indicateur | Valeur |
|---|---:|
| Première transaction | **2025-01-04** |
| Dernière transaction | **2026-05-15** |
| Volume total | **142 transactions** |
| Nombre de jours observés | 502 |
| Jours actifs | **68 / 502** |
| Part des jours actifs | **13,55 %** |
| Nombre de créneaux | 48 192 |
| Créneaux actifs | **101** |
| Densité 15 min | **0,2096 %** |
| Moyenne | 0,002947 |
| Médiane | 0 |
| Maximum (créneau) | **7** |
| q90 / q95 / q99 / q99,9 | 0 / 0 / 0 / 1 |
| Variance | 0,006798 |
| Variance / moyenne | **2,307** |
| % de zéros | **99,790 %** |
| Maximum journalier | **13** |
| E[y \| y > 0] | 1,406 |
| Médiane conditionnelle (y > 0) | 1 |
| Transactions / jour actif | 2,088 |

Deux observations immédiates :

1. **101 créneaux actifs pour 142 transactions.** La médiane conditionnelle vaut 1 : la
   majorité des créneaux actifs contient une seule transaction. Mais contrairement à
   FLOUSSY TIER (variance/moyenne = 1,017, Poisson pur), le ratio vaut ici **2,307** —
   il y a de la **surdispersion réelle**, produite par une poignée de créneaux à 5, 6 et 7.
2. **La moyenne est un artefact.** Un créneau sur 477 est non nul. Toute métrique de
   niveau calculée sur l'ensemble du développement mélange deux régimes incomparables
   (§ 5), ce qui rend la ligne « moyenne » du tableau ci-dessus statistiquement peu
   interprétable telle quelle.

---

## 3. Comparaison émission Confrère / réception Confrère

C'est la question posée en préalable : ces deux produits doivent-ils être regroupés comme
l'ont été « Paiement Commerçant emission » et « Paiement commerçant réception » ?

### 3.1 Contrôle de méthode

D'abord, vérification que le regroupement précédent était bien fondé sur une identité
exacte, et pas sur une simple corrélation élevée :

| Contrôle sur les produits **non**-Confrère | Résultat |
|---|---:|
| Identité exacte créneau par créneau | **Vraie** |
| Nombre de créneaux différents sur 48 192 | **0** |
| Corrélation | **1,000000** |

Les deux produits non-Confrère sont des **copies bit à bit**. Le regroupement était donc
une déduplication, pas une hypothèse de modélisation. C'est le test que l'on doit
reproduire ici — et non une corrélation.

### 3.2 Tableau comparatif demandé

| Critère | Emission Confrère | Réception Confrère |
|---|---:|---:|
| Volume | **142** | **35** |
| Jours actifs | 68 (13,55 %) | 32 (6,38 %) |
| Créneaux actifs | 101 | 34 |
| Densité 15 min | 0,2096 % | 0,0706 % |
| Première transaction | 2025-01-04 | 2025-01-16 |
| Dernière transaction | 2026-05-15 | 2026-05-12 |
| Corrélation (15 min) | \-\- | **0,0172** |
| Créneaux communs | \-\- | **1** |
| Différences | \-\- | **134 créneaux sur 135 actifs** |
| Maximum créneau | 7 | 2 |
| Variance / moyenne | 2,307 | 1,056 |
| E[y \| y > 0] | 1,406 | 1,029 |

### 3.3 Comparaison créneau par créneau

| Mesure | Valeur |
|---|---:|
| Identité exacte | **Non** |
| Créneaux différents | **134** |
| Émission > 0 et réception = 0 | **100** |
| Réception > 0 et émission = 0 | **33** |
| Les deux > 0 simultanément | **1** |
| Jaccard sur les créneaux actifs | **0,0075** |
| Jours actifs communs | **6** |
| Jours propres à l'émission | **62** |
| Jours propres à la réception | **26** |
| Jaccard sur les jours actifs | **0,0638** |
| Ratio de volume émission / réception | 4,06 |
| Corrélation 15 min / heure / jour | 0,0172 / 0,0120 / 0,0142 |
| Meilleur décalage (corrélation croisée, ±8 créneaux) | **lag 0**, r = 0,0172 |

### 3.4 Le chevauchement observé est-il seulement du hasard ?

L'unique créneau commun est le **2026-02-19 à 11:15** (émission = 2, réception = 1).
Sous une hypothèse d'indépendance entre les deux produits :

- créneaux communs **attendus** : 101 × 34 / 48 192 = **0,071** ; **observé : 1** ;
  P(au moins un commun | indépendance) = **0,069** ;
- jours actifs communs **attendus** : 68 × 32 / 502 = **4,34** ; **observé : 6**.

Autrement dit, le seul chevauchement de créneau est un événement dont la probabilité sous
indépendance pure est de 7 % — inhabituel mais nullement significatif — et le nombre de
jours communs est **conforme au hasard** (6 observés contre 4,3 attendus). Il n'y a
**aucune trace de relation miroir**, ni synchrone, ni décalée : la corrélation croisée est
plate à −0,001 pour tous les décalages de ±8 créneaux et ne remonte à 0,017 qu'au lag 0,
valeur elle-même portée par l'unique créneau commun.

### 3.5 Preuve indépendante par la dormance

L'argument le plus fort est structurel, pas corrélatoire. L'émission Confrère est
**totalement muette du 24 janvier au 12 novembre 2025**. Pendant ces 293 jours, la
réception Confrère a enregistré **21 transactions sur 15 jours actifs** (13 février,
4 mars, 25-28 mars, 14 avril, 27 août, 2 octobre, 30 octobre…). Deux produits dont l'un
s'arrête neuf mois pendant que l'autre continue de tourner ne sont pas les deux faces
d'une même écriture.

### 3.6 Conclusion de l'étape 2

**Les deux produits Confrère doivent rester séparés.** Ce n'est pas une décision par
défaut faute de preuve de regroupement : c'est une conclusion positive appuyée sur quatre
mesures indépendantes — non-identité (134/135 créneaux diffèrent, contre 0/48 192 pour les
non-Confrère), Jaccard de créneaux à 0,0075, chevauchement conforme au hasard, et
dormance désynchronisée de 293 jours. Le regroupement appliqué aux produits non-Confrère
reposait sur une identité exacte qui **n'existe pas ici**.

---

## 4. Intermittence

| Maille | % zéros | Positifs | ADI | CV² | Classe Syntetos-Boylan | Run de zéros médian | Run max | E[y \| y>0] |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| **15 min** | 99,790 % | 101 | **476,3** | 0,643 | **lumpy** | 132 | **28 220** | 1,406 |
| **Heure** | 99,275 % | 91 | **137,8** | 1,211 | **lumpy** | 39 | 7 348 | 1,560 |
| **Jour** | 86,454 % | 68 | **7,40** | 1,037 | **lumpy** | 3 | **293** | 2,088 |

- Transactions par créneau actif : **1,406**
- Transactions par jour actif : **2,088**
- Médiane conditionnelle à y > 0 : **1** aux trois mailles

Le produit est **très intermittent et lumpy** aux trois mailles (ADI ≫ 1,32 et CV² ≫ 0,49
à l'heure et au jour). Le run de zéros maximal — **28 220 créneaux consécutifs**, soit
293 jours — n'est pas du bruit d'intermittence : c'est une **dormance**, traitée en § 5-6.

> **Y a-t-il assez d'événements pour apprendre une relation temporelle ?**
> Non à la maille 15 min : 101 événements pour 48 192 créneaux, dont 83 seulement dans le
> régime actuel. Marginalement au jour : 68 jours actifs, dont 55 dans le régime actuel.
> Et surtout, ces événements ne se répètent pas à des positions stables (§ 8), ce qui est
> le vrai obstacle — davantage encore que leur nombre.

---

## 5. Évolution temporelle

### Mensuel

| Mois | Jours | Volume | Vol./jour | Jours actifs | Part jours actifs |
|---|---:|---:|---:|---:|---:|
| 2025-01 | 31 | **32** | 1,032 | 13 | 41,9 % |
| 2025-02 | 28 | **0** | 0,000 | 0 | 0 % |
| 2025-03 | 31 | **0** | 0,000 | 0 | 0 % |
| 2025-04 | 30 | **0** | 0,000 | 0 | 0 % |
| 2025-05 | 31 | **0** | 0,000 | 0 | 0 % |
| 2025-06 | 30 | **0** | 0,000 | 0 | 0 % |
| 2025-07 | 31 | **0** | 0,000 | 0 | 0 % |
| 2025-08 | 31 | **0** | 0,000 | 0 | 0 % |
| 2025-09 | 30 | **0** | 0,000 | 0 | 0 % |
| 2025-10 | 31 | **0** | 0,000 | 0 | 0 % |
| 2025-11 | 30 | 7 | 0,233 | 3 | 10,0 % |
| 2025-12 | 31 | 26 | 0,839 | 12 | 38,7 % |
| 2026-01 | 31 | 8 | 0,258 | 8 | 25,8 % |
| 2026-02 | 28 | 31 | 1,107 | 10 | 35,7 % |
| 2026-03 | 31 | 20 | 0,645 | 11 | 35,5 % |
| 2026-04 | 30 | 13 | 0,433 | 8 | 26,7 % |
| 2026-05 (17 j) | 17 | 5 | 0,294 | 3 | 17,6 % |

### Le silence de 293 jours : produit éteint, ou artefact de collecte ?

La consigne du projet est de ne pas conclure « silence long = produit éteint ». Trois
vérifications ont été faites, et elles convergent :

1. **Ce n'est pas un trou de données.** Sur la fenêtre 2025-01-24 → 2025-11-12, la
   plateforme a enregistré **4 274 741 transactions tous produits confondus** et
   **aucun jour à zéro global**. Le produit a `donnee_suspecte = 0` partout : aucune
   période de `anomalies.periodes_suspectes` ne le touche.
2. **Ce n'est pas un arrêt de famille.** La réception Confrère, produit voisin, a tourné
   pendant toute la fenêtre (21 transactions, 15 jours actifs).
3. **Six autres produits sont muets sur cette même fenêtre**, mais ce sont des produits à
   volume total dérisoire (CASH IN EMISSION : 7, CTM : 9, MINTROUTE : 7, Micro Paiement
   Commerçant to commerçant : 0). L'émission Confrère est le seul produit muet sur la
   fenêtre à peser **142 transactions**.

**Conclusion : le silence est réel et propre au produit.** Et — c'est le point décisif —
**il y a bien eu reprise.** Le produit n'est pas éteint : il a redémarré le
**13 novembre 2025** et fonctionne encore le 15 mai 2026, deux jours avant la fin du
développement. La règle « silence > X jours = produit mort » aurait ici conduit à la
mauvaise conclusion, exactement comme le projet l'avait anticipé.

### Trimestriel

| Trimestre | Volume | Jours | Jours actifs | Variance journalière |
|---|---:|---:|---:|---:|
| 2025 Q1 | 32 | 90 | 13 | 1,760 |
| 2025 Q2 | **0** | 91 | 0 | 0,000 |
| 2025 Q3 | **0** | 92 | 0 | 0,000 |
| 2025 Q4 | 33 | 92 | 15 | 1,068 |
| 2026 Q1 | 59 | 90 | 29 | 2,813 |
| 2026 Q2 (47 j) | 18 | 47 | 11 | 0,676 |

---

## 6. Ruptures

### 6.1 Les deux ruptures de dormance

Elles ne se datent pas par un test statistique : elles se lisent directement, car le
volume tombe à zéro exactement et y reste.

| Rupture | Date | Nature | Durable ? |
|---|---|---|---|
| **R1** | **2025-01-24** | arrêt total (activité → 0) | oui, 293 jours |
| **R2** | **2025-11-13** | reprise (0 → activité) | oui, 186 jours et toujours en cours |

Ces dates sont exactes, pas approximatives : elles encadrent un run de zéros de longueur
293 jours. Aucune moyenne glissante n'a été employée pour les dater — un lissage aurait
introduit un retard mécanique de la moitié de sa fenêtre.

### 6.2 Recherche de rupture de niveau (hors dormance)

Balayage exhaustif de tous les points de coupure de la série journalière, statistique de
type t à variance mise en commun (aucun lissage) :

| Rang | Date candidate | Statistique | Moy. avant | Moy. après | Jours actifs avant / après |
|---|---|---:|---:|---:|---:|
| 1 | 2025-12-16 | **5,434** | 0,118 | 0,660 | 18 / 50 |
| 2 | 2025-12-15 | 5,395 | 0,118 | 0,656 | 18 / 50 |
| 3 | 2025-12-12 | 5,380 | 0,116 | 0,650 | 17 / 51 |
| 4 | 2025-12-14 | 5,357 | 0,118 | 0,652 | 18 / 50 |
| 5 | 2025-12-11 | 5,342 | 0,116 | 0,646 | 17 / 51 |

**Ce résultat est un piège à ne pas lire naïvement.** Le maximum de mi-décembre n'est pas
une troisième rupture : c'est la signature du plateau de zéros de la dormance, qui tire la
moyenne « avant » vers le bas quel que soit le point de coupure placé après la reprise. Le
test détecte le contraste dormance/activité, pas un changement de niveau au sein du régime
actif.

### 6.3 Comparaison des trois régimes

| Régime | Période | Jours | Volume | Vol./jour | Jours actifs | Densité 15 min | E[y\|y>0] | Max jour |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **A** (initial) | 2025-01-01 → 2025-01-23 | 23 | 32 | **1,391** | 13 (56,5 %) | 0,815 % | 1,778 | 9 |
| **Dormance** | 2025-01-24 → 2025-11-12 | 293 | **0** | 0,000 | 0 (0 %) | 0,000 % | — | 0 |
| **B** (actuel) | 2025-11-13 → 2026-05-17 | 186 | 110 | **0,591** | 55 (29,6 %) | 0,465 % | 1,325 | 13 |

Le régime B est **2,4 fois moins intense** que le régime A en volume par jour et présente
**deux fois moins de jours actifs en proportion**. La reprise n'est donc pas un retour à
l'état antérieur : c'est un **régime nouveau et plus faible**.

**Au sein du régime B, aucune tendance.** Pente OLS du volume/jour par mois :
**−0,025** ; corrélation de rang de Spearman : **−0,107**. Le produit ne croît pas et ne
décroît pas — il oscille entre 0,26 et 1,11 transaction/jour sans direction.

**Surdispersion confirmée sur B** : moyenne journalière 0,591, variance 1,994, ratio
**3,372** ; statistique de dispersion 627,2 pour 185 ddl, p < 10⁻⁶. Le processus n'est pas
un Poisson homogène — mais la surdispersion vient de quelques journées groupées, pas d'une
structure reproductible.

---

## 7. Structure 15 min

Répartition des 142 transactions sur les 96 créneaux :

| Mesure | Valeur |
|---|---:|
| Créneaux (slots) utilisés sur 96 | **41** |
| Part du créneau dominant (16:15) | **5,63 %** |
| Part du top 3 | **15,49 %** |
| Part du top 5 | **23,24 %** |
| Part du top 10 | **39,44 %** |
| Entropie | 3,443 nats (max = 4,564) |
| **Entropie normalisée** | **0,754** |
| Herfindahl | 0,0332 |

Les créneaux dominants sont 16:15 (8 tx), 15:45 (7), 00:15 (7), 17:30 (6), 13:00 (6),
15:00 (5), 18:00 (5), 00:30 (5).

**Aucune concentration exploitable.** Une entropie normalisée de 0,754 sur 41 créneaux
utilisés signifie que le volume est **étalé**, pas concentré : le créneau le plus chargé
de tout le développement porte 8 transactions, soit 5,6 % du total. Il n'existe pas de
« créneau du produit ».

### Stabilité du profil — le résultat le plus défavorable de l'analyse

| Comparaison | Corrélation des profils | Volumes |
|---|---:|---|
| 1ʳᵉ moitié vs 2ᵉ moitié du développement (15 min) | **0,131** | 68 / 74 |
| Régime A vs régime B (horaire) | **0,175** | 32 / 110 |
| **Intérieur du régime B : B1 vs B2 (horaire)** | **0,090** | 58 / 52 |
| **Intérieur du régime B : B1 vs B2 (15 min)** | **0,047** | 58 / 52 |
| Slots actifs B1 / B2 / communs | 30 / 33 / **16** | |

C'est le point critique. On pourrait croire que la faible corrélation A vs B s'explique
par la dormance — un produit relancé avec de nouveaux usages. Mais **à l'intérieur même du
régime B**, en coupant simplement en deux moitiés de trois mois, la corrélation des profils
horaires tombe à **0,090** et celle des profils 15 min à **0,047**. Seuls 16 slots sur les
~30 actifs de chaque moitié sont communs.

**Il n'y a donc pas de profil intra-journalier à apprendre.** La forme observée sur les
trois premiers mois du régime actuel ne prédit pas celle des trois suivants. Ce n'est pas
un problème de bruit d'échantillonnage que davantage de données résoudraient : c'est
l'absence de structure horaire stable.

> **Une prévision directe à 15 minutes est-elle statistiquement raisonnable ?**
> **Non.** 83 événements positifs dans le régime actuel, étalés sur 41 créneaux, avec un
> profil dont l'autocorrélation entre deux moitiés consécutives est de 0,047.

---

## 8. Structure horaire

| Heure | Volume | Créneaux actifs | Part |
|---|---:|---:|---:|
| 17h | 18 | 12 | 12,68 % |
| 15h | 15 | 12 | 10,56 % |
| 00h | 14 | 4 | 9,86 % |
| 13h | 12 | 9 | 8,45 % |
| 16h | 11 | 4 | 7,75 % |
| 12h | 10 | 10 | 7,04 % |
| 9h | 10 | 7 | 7,04 % |
| 19h | 8 | 6 | 5,63 % |
| 20h | 8 | 8 | 5,63 % |
| … | … | … | … |

| Mesure | 15 min | Heure |
|---|---:|---:|
| Observations | 48 192 | 12 550 |
| Positifs | **101** | **91** |
| Densité | 0,2096 % | **0,7251 %** |
| Créneaux/heures utilisés | 41 / 96 | **21 / 24** |
| Part du dominant | 5,63 % | 12,68 % |
| Part du top 3 | 15,49 % | 33,10 % |

> **Passer de 15 min à 1 h crée-t-il de l'information, ou déplace-t-il les zéros ?**
> **Il déplace les zéros.** L'agrégation divise le nombre d'observations par 4 mais ne
> fait perdre que **10 positifs** (101 → 91) : les événements étaient déjà isolés, ils
> n'avaient presque rien à fusionner. La densité passe de 0,21 % à 0,73 %, ce qui **paraît**
> un gain de 3,5×, mais le nombre d'événements réellement informatifs **diminue de 9,9 %**.
> On a quatre fois moins de lignes pour à peu près le même nombre d'événements : c'est une
> perte nette de résolution sans contrepartie. **21 heures sur 24 sont utilisées** — le
> produit n'a pas d'heure d'ouverture, il tombe à peu près n'importe quand, y compris à
> 00h, 01h, 04h.

---

## 9. Structure journalière

| Jour | Volume | Jours | Jours actifs | Vol./jour | Part actifs |
|---|---:|---:|---:|---:|---:|
| lundi | 7 | 71 | 5 | 0,099 | **7,04 %** |
| mardi | 21 | 71 | 11 | 0,296 | 15,49 % |
| mercredi | 29 | 72 | 11 | 0,403 | 15,28 % |
| jeudi | 23 | 72 | 13 | 0,319 | 18,06 % |
| **vendredi** | **32** | 72 | 14 | **0,444** | **19,44 %** |
| samedi | 19 | 72 | 8 | 0,264 | 11,11 % |
| dimanche | 11 | 72 | 6 | 0,153 | 8,33 % |

| Mesure | Valeur |
|---|---:|
| Densité jour | **13,55 %** |
| Volume / jour actif | 2,088 |
| Maximum journalier | 13 |
| Jours ouvrés : volume / part actifs | 112 / **15,08 %** |
| Week-end : volume / part actifs | 30 / **9,72 %** |

**Sur le régime B seul** (le seul pertinent) :

| Mesure | Valeur |
|---|---:|
| Densité jour | **29,57 %** (55 jours actifs / 186) |
| Jours ouvrés : part actifs | **34,8 %** (46/132) |
| Week-end : part actifs | **16,7 %** (9/54) |
| χ² d'indépendance activité × (ouvré/WE) | **χ² = 5,241, p = 0,0221** |

C'est **le seul signal calendaire qui résiste à un test** : l'activité est significativement
plus fréquente en jour ouvré qu'en week-end (p = 0,022). Le signal est réel mais modeste,
et il repose sur 55 jours actifs — à interpréter avec prudence.

**Concentration du volume au jour (régime B) :** 11 jours actifs sur 55 portent 50 % du
volume ; 33 en portent 80 %. Les cinq plus gros jours sont le 2026-02-04 (13), 2025-12-26
(6), 2026-02-25 (6), 2025-11-13 (5), 2025-12-25 (4).

> **La maille jour est-elle plus raisonnable ?**
> Elle est **la moins déraisonnable**, et pas seulement parce qu'elle réduit les zéros. Le
> critère retenu ici est différent : c'est la seule maille où existe une structure qui
> **passe un test statistique** (l'effet ouvré/week-end, p = 0,022) alors que les mailles
> 15 min et heure n'offrent qu'un profil dont la corrélation d'une moitié de régime à
> l'autre est de 0,047-0,090. La maille jour a une structure faible ; les mailles fines
> n'en ont aucune.

---

## 10. Lags et autocorrélation

### Maille 15 min

| Lag | Corrélation | Paires informatives (les deux > 0) | Corrélation sans l'événement dominant |
|---|---:|---:|---:|
| lag_1 | 0,2155 | **11** | **0,1367** |
| lag_2 | 0,0628 | 6 | 0,0280 |
| lag_4 (1 h) | 0,0018 | **1** | −0,0013 |
| lag_8 | 0,0018 | 1 | −0,0013 |
| lag_96 (1 j) | 0,0109 | **2** | 0,0049 |
| lag_672 (1 sem.) | −0,0012 | **0** | −0,0013 |

### Maille jour

| Lag | Corrélation | Paires informatives | Sans l'événement dominant |
|---|---:|---:|---:|
| lag_1 | 0,2408 | 24 | **0,1379** |
| lag_2 | 0,1431 | 24 | 0,1239 |
| lag_7 | 0,0987 | 24 | 0,0795 |
| lag_14 | 0,0786 | 17 | 0,0597 |
| lag_28 | 0,0187 | 16 | 0,0049 |
| lag_30 | 0,0511 | 15 | 0,0363 |

### Maille heure

| Lag | Corrélation | Paires informatives | Sans l'événement dominant |
|---|---:|---:|---:|
| lag_1 | 0,0274 | 5 | 0,0178 |
| lag_24 | **0,1339** | **4** | **0,0061** |
| lag_168 | 0,0030 | 3 | 0,0010 |

**Lecture — c'est ici que se joue le principal avertissement méthodologique.** Le
`lag_672` (une semaine à 15 min) compte **zéro paire informative** : sur 47 520 paires,
il n'existe **pas un seul cas** où le même créneau soit actif deux semaines de suite. Sa
corrélation de −0,0012 est un artefact numérique, pas une mesure.

Le `lag_24` horaire (r = 0,134) illustre le piège annoncé : il repose sur **4 paires** et
s'effondre à **0,006** dès qu'on retire l'unique événement le plus contributif. **Une seule
observation portait 95 % de cette corrélation.**

Le seul lag qui survive au retrait de son événement dominant est **lag_1 au jour**
(0,241 → 0,138, sur 24 paires informatives). Il traduit un fait réel et déjà vu au § 9 :
l'activité se produit par petites grappes de jours consécutifs. C'est une persistance de
courte portée, pas une saisonnalité.

**Aucune structure hebdomadaire** : lag_7 au jour = 0,099 (0,080 hors événement dominant),
lag_168 à l'heure = 0,003, lag_672 à 15 min = non mesurable.

---

## 11. Structure calendaire

| Dimension | Signal | Statut |
|---|---|---|
| **Heure** | 21 heures sur 24 utilisées, top-3 = 33 % | **Aucune structure exploitable** |
| **Jour de semaine** | vendredi 19,4 % de jours actifs vs lundi 7,0 % | Ordonnancement faible, non testé isolément |
| **Ouvré / week-end** | 34,8 % vs 16,7 % en régime B | **χ² = 5,24, p = 0,022 — seul signal significatif** |
| **Jour du mois** | volume réparti sur 30 des 31 jours | **Aucune structure** |
| **Début de mois (j1-5)** | volume 24, 9,41 % de jours actifs | **En dessous** de la moyenne (13,5 %) |
| **Fin de mois (j≥25)** | volume 34, 15,84 % de jours actifs | Légèrement au-dessus, non significatif |

Aucune règle métier n'est inventée ici. Le seul effet mesuré et testé est ouvré/week-end.
L'effet « jour de semaine » plus fin (le pic du vendredi) repose sur **14 jours actifs** sur
502 : il est **signalé comme fragile** et ne doit pas être traité comme acquis. L'effet fin
de mois est dans le bruit.

---

## 12. Batch / événements

Classification parmi les hypothèses proposées :

| Hypothèse | Verdict | Preuve |
|---|---|---|
| A. Demande continue | **Non** | 99,79 % de zéros, dormance de 293 jours |
| **B. Produit intermittent** | **Oui, principalement** | ADI = 7,4 au jour, lumpy aux 3 mailles |
| C. Batch | **Non** | voir ci-dessous |
| D. Traitement administratif | **Non** | pas de date fixe, pas d'heure fixe |
| E. Événements rares | Partiellement | 4 journées groupées atypiques |

**Le produit n'est pas un batch, et cela se démontre :**

- **Pas d'heure fixe** : 41 créneaux distincts utilisés, dominant à 5,6 % du volume,
  21 heures sur 24 actives. Un batch se reconnaît à une heure quasi unique — ce n'est
  pas le cas.
- **Pas de date fixe** : le volume se répartit sur 30 jours du mois différents.
- **Pas de régularité** : les écarts entre jours actifs ont une **moyenne de 7,40 jours,
  une médiane de 2 jours et un écart-type de 35,4** — coefficient de variation **4,78**.
  Un processus régulier a un CV proche de 0 ; 4,78 est le contraire d'une horloge.
- **Peu de rafales** : seuls **24 jours sur 68** ont plus d'un créneau actif, et
  **7 seulement sur ces 24** concentrent leurs créneaux dans un intervalle d'une heure.

**Le seul événement à allure de rafale** est le **2026-02-04 entre 00:15 et 00:45** :
6 + 5 + 2 = **13 transactions en trois créneaux consécutifs**, soit **9,2 % du volume total
du produit en 45 minutes**, à une heure où le produit est autrement quasi inactif. C'est
un événement **isolé et unique** sur 502 jours — comme l'événement de mars 2026 déjà
documenté ailleurs dans le projet, il ne fonde aucune règle reproductible et devra être
traité comme un point atypique, non comme un motif.

Verdict : **B (produit intermittent) avec quelques événements isolés de type E**, mais
**pas C ni D**.

---

## 13. Analyse des 4 plis officiels

Plis obtenus par `generer_plis()` (stratégie `fenetre_extensible`, 4 plis de 56 jours) —
aucune modification.

| Fold | Validation | Tx train | Tx validation | Jours actifs train | Jours actifs val | Créneaux actifs val | Densité train | Densité val |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **1** | 2025-10-06 → 2025-11-30 | 32 | **7** | 13 | **3** | 7 | 0,0674 % | 0,1302 % |
| **2** | 2025-12-01 → 2026-01-25 | 39 | 31 | 16 | 17 | 24 | 0,0780 % | 0,4464 % |
| **3** | 2026-01-26 → 2026-03-22 | 70 | **48** | 33 | 21 | 33 | 0,1309 % | 0,6138 % |
| **4** | 2026-03-23 → 2026-05-17 | 118 | 24 | 54 | 14 | 19 | 0,1915 % | 0,3534 % |

### Le train utile, une fois la dormance retirée

Le tableau ci-dessus surestime largement l'information d'entraînement disponible, car il
compte des journées de dormance qui n'apprennent rien. En ne retenant que le régime B :

| Fold | Jours d'entraînement **en régime B** | Tx train utiles | Créneaux actifs train utiles |
|---|---:|---:|---:|
| **1** | **0** | **0** | **0** |
| **2** | 18 | **7** | 7 |
| **3** | 74 | 38 | 31 |
| **4** | 130 | 86 | 64 |

> **Ce produit est-il évaluable avec les 4 plis ?**
> **Non, pas avec les quatre.**

- **Pli 1 : structurellement inévaluable.** Sa fenêtre de validation (6 oct. → 30 nov.)
  chevauche la reprise du 13 novembre. Son entraînement ne contient **aucun jour du régime
  actuel** — il n'est composé que du régime A (janvier 2025) et de 260 jours de zéros. Un
  modèle entraîné là ne peut apprendre qu'une seule chose : prédire zéro. Il serait
  d'ailleurs « excellent » sur 53 des 56 jours de validation, ce qui est précisément le
  piège dénoncé au § 14.
- **Pli 2 : à peine évaluable.** 7 transactions d'entraînement utiles pour 31 en validation :
  le modèle serait évalué sur **4,4 fois plus d'événements qu'il n'en a vus**.
- **Plis 3 et 4 : les seuls défendables**, et encore, avec 38 et 86 transactions
  d'entraînement utiles.

**Ne pas simplement supprimer le pli 1.** L'implication statistique est double :
(1) l'écart-type d'une métrique moyennée sur 4 plis dont un est dégénéré n'est pas
interprétable — la moyenne mélangerait un pli qui mesure « le modèle sait-il prédire zéro »
avec des plis qui mesurent autre chose ; (2) le supprimer ramène l'évaluation à **2 ou 3
plis**, ce qui **réduit mécaniquement la puissance** de toute comparaison et interdit
toute conclusion sur la stabilité temporelle. Le produit ne peut donc pas être jugé au
même standard de preuve que les produits denses, et cela doit être écrit explicitement
dans toute conclusion le concernant.

---

## 14. Évaluabilité

### Événements contre paramètres

| Maille | Observations | Positifs (dev) | Positifs (régime B) | Paramètres d'un modèle minimal |
|---|---:|---:|---:|---:|
| 15 min | 48 192 | 101 | **83** | heure (24) + jsem (7) + lags ≈ **> 30** |
| Heure | 12 550 | 91 | **74** | idem ≈ **> 30** |
| Jour | 502 | 68 | **55** | jsem (7) + lags ≈ **> 10** |

À 15 min, le régime exploitable offre **83 événements** pour un espace de features qui en
demanderait plusieurs centaines : **3,08 événements par créneau horaire**. Un LightGBM,
même bridé, dispose de bien plus de degrés de liberté que la série n'a d'événements
indépendants. Et ces événements ne sont pas indépendants : ils arrivent par grappes
(lag_1 jour = 0,138 hors événement dominant), ce qui réduit encore le nombre effectif
d'observations.

### L'avertissement sur le MAE

À 15 min sur le régime B, le prédicteur constant zéro obtient **MAE = 0,0062**. C'est un
chiffre remarquable qui ne signifie **rien** : il mesure la rareté, pas la prévisibilité.
Le prédicteur « moyenne » fait deux fois pire (MAE = 0,0123) — non parce qu'il est mauvais,
mais parce que sur une série à 99,5 % de zéros, toute prédiction non nulle est pénalisée
partout. Aucun résultat MAE à 15 min sur ce produit ne devra être lu comme une preuve de
prévisibilité.

Signal complémentaire : à la maille heure, **49,6 % de la variance totale du régime B est
portée par le seul créneau maximal**. Une métrique quadratique y serait entièrement pilotée
par un événement unique.

> **Avons-nous assez d'événements indépendants pour apprendre une prévision ?**
> **À 15 min et à l'heure : non.** 83 et 74 événements groupés, sans profil stable
> (corrélation intra-régime 0,047 et 0,090), c'est en dessous de tout seuil raisonnable.
> **Au jour : à la limite.** 55 jours actifs, un effet ouvré/week-end significatif, une
> persistance lag_1 réelle. C'est peu, mais c'est mesurable.

---

## 15. Comparaison aux catégories déjà traitées

| Catégorie traitée | Ce produit y appartient-il ? | Écart mesuré |
|---|---|---|
| Produits denses → LGBM 15 min | **Non** | densité 0,21 % contre plusieurs dizaines de % |
| Produits horaires → 15 min direct/réagrégation | **Non** | l'agrégation horaire **perd** 10 positifs |
| **Paiement Commerçant emission/réception → 1h + réagrégation** | **Non** | ce sont des copies exactes à fort volume ; ici 142 tx et aucune identité |
| FLOUSSY (croissance / changement de niveau) | **Non** | pente −0,025, Spearman −0,107 : aucune tendance |
| **FLOUSSY TIER (trop rare)** | **Proche, mais distinct** | voir ci-dessous |
| Paiement Vignette (campagne saisonnière) | **Non** | la dormance n'est pas saisonnière : arrêt janvier, reprise novembre, pas de cycle |
| Extourne (événements / batch atypiques) | **Non** | CV des écarts = 4,78, pas d'heure fixe |
| Groupe G (inévaluable) | **Partiellement, à 15 min** | mais le pli 4 reste mesurable au jour |

### Le cas le plus proche : FLOUSSY TIER — et pourquoi ce n'est pas le même

| Critère | Ce produit | FLOUSSY TIER |
|---|---:|---:|
| Volume | 142 | 103 |
| Jours actifs | 68 | 73 |
| Créneaux actifs | 101 | 102 |
| Densité 15 min | 0,2096 % | 0,212 % |
| Maximum créneau | **7** | **2** |
| Maximum journalier | **13** | **4** |
| **Variance / moyenne** | **2,307** | **1,017** |
| Structure temporelle | **deux régimes + dormance 293 j** | montée progressive |
| Tendance | **aucune** (Spearman −0,107) | **croissance nette** (×10 en 2026) |

Les deux produits ont presque exactement la même taille et la même densité, mais
**leurs pathologies sont opposées** :

- FLOUSSY TIER est un **Poisson homogène** (ratio 1,017) **en croissance** : rien à
  modéliser dans la forme, mais un niveau qui bouge et qu'on pourrait suivre.
- Celui-ci est **surdispersé** (ratio 2,307) et **sans tendance** : un niveau plat, mais
  une variance produite par des grappes non reproductibles, et une dormance qui coupe
  l'historique en deux.

**Conclusion : ce produit ne relève d'aucune catégorie existante.** Il définit un cas
nouveau, qu'on peut nommer **« produit dormant relancé »** : un produit dont l'historique
utile ne commence pas au début du développement mais à la date de reprise, et dont la
question centrale n'est ni la densité ni la tendance mais **la quantité d'historique
postérieur à la relance** — ici 186 jours, dont un seul pli de validation propre.

---

## 16. Classification

| Catégorie | Retenue ? |
|---|---|
| A. Dense et stable | Non — densité 0,21 % |
| B. Dense mais en évolution | Non |
| **C. Intermittent** | **composante principale** |
| D. Naissant | Non — actif dès le 4ᵉ jour du développement |
| **E. Changement de régime** | **composante déterminante** |
| F. Batch | Non — CV des écarts = 4,78, 41 créneaux, pas d'heure fixe |
| G. Saisonnier / campagne | Non — arrêt janvier / reprise novembre, aucun cycle |
| H. Trop rare / inévaluable | **vrai à 15 min et à l'heure**, pas au jour |
| I. Autre | — |

### Classification retenue : **E (changement de régime) + C (intermittent)**

**Catégorie principale : E — changement de régime**, avec intermittence sévère (C) et
inévaluabilité (H) **restreinte aux mailles fines**.

Justification quantitative de l'ordre des composantes : l'intermittence (C) est réelle mais
**partagée** avec une dizaine de produits déjà traités ; ce qui **caractérise** celui-ci et
détermine ce qu'on peut en faire, c'est la **dormance de 293 jours suivie d'une reprise
durable de 186 jours à un niveau 2,4 fois plus faible** — un fait qui invalide 63 % du
développement comme donnée d'entraînement et rend un pli sur quatre structurellement
inévaluable. E prime donc sur C.

H n'est pas retenue comme classification globale car, contrairement au groupe G, il reste
**55 jours actifs et un signal calendaire testé** (p = 0,022) à la maille jour : le produit
mérite un test minimal avant tout verdict d'inévaluabilité.

---

## 17. Plan de TESTER (proposition — non exécuté)

### 1. Quelle maille tester en premier ?

**La maille jour, exclusivement.** Ce n'est pas un choix par élimination des zéros mais par
le seul critère qui distingue les trois mailles : c'est la seule où une structure passe un
test statistique (ouvré/week-end, p = 0,022) alors que 15 min et heure n'offrent qu'un
profil à corrélation intra-régime de 0,047-0,090.

**Ne pas tester la maille 15 min.** Argument mesuré : 83 événements, profil non
reproductible, et un prédicteur zéro à MAE 0,0062 qui rendrait tout résultat ininterprétable.

**Ne pas tester la maille horaire non plus** : l'agrégation fait perdre 10 positifs
(−9,9 %) pour diviser les observations par 4. Elle est dominée par la maille jour sur tous
les critères.

### 2. Quelles baselines ?

Trois, toutes triviales, calculées **sur le régime B uniquement** :

1. **`zero`** — la barre à battre, et le juge de l'utilité du produit.
2. **`moyenne_regime_B`** — constante à 0,591 tx/jour.
3. **`moyenne_ouvre_we`** — deux constantes (0,70 en ouvré, 0,31 en week-end), qui
   **encode exactement le seul signal significatif trouvé**. C'est la baseline centrale :
   si rien ne la bat, il n'y a rien de plus à apprendre que ce que cette analyse a déjà
   mesuré.

### 3. Faut-il tester LightGBM ?

**Non dans un premier temps.** 55 jours actifs pour un modèle à plusieurs centaines de
degrés de liberté : le sur-apprentissage est acquis d'avance et le résultat ne serait pas
interprétable. **Condition de réouverture** : uniquement si `moyenne_ouvre_we` bat `zero`
sur les plis 3 et 4, et alors seulement avec profondeur ≤ 3 et `min_data_in_leaf` élevé.

### 4. Faut-il tester un modèle statistique ?

**Oui — c'est le seul modèle à tester.** Un **Croston / SBA**, conçu exactement pour les
séries lumpy (ADI = 7,40, CV² = 1,04 au jour → quadrant lumpy de Syntetos-Boylan), estimé
sur le régime B. Il a l'avantage décisif de n'avoir que deux paramètres, compatible avec
55 événements.

### 5. Faut-il tester une règle calendaire ?

**Oui**, c'est la baseline 3 ci-dessus. Elle est le porte-drapeau de la seule hypothèse que
les données soutiennent.

### 6. Combien de variantes maximum ?

**Quatre au total** : 3 baselines + Croston/SBA. Avec 55 événements, chaque variante
supplémentaire achète du risque de sélection sans acheter d'information. Toute cinquième
variante devra être justifiée par un résultat, pas par une intuition.

### 7. Quels plis comme juge ?

**Plis 3 et 4 comme juges.** Pli 2 rapporté à titre indicatif, **non compté dans la
décision** (7 transactions d'entraînement utiles). **Pli 1 exclu du jugement** et le motif
écrit explicitement : entraînement sans aucun jour du régime actuel.

**Conséquence à assumer et à publier** : la décision reposera sur **2 plis**, donc aucune
mesure de stabilité temporelle ne sera possible. C'est une limite du produit, pas du
protocole.

### 8. Quelles métriques ?

- **MAE** au jour, sur le régime B — reportée systématiquement **à côté du MAE de `zero`**,
  jamais seule ;
- **MASE** avec `zero` comme référence, pour rendre le gain lisible ;
- **volume total prédit / volume observé** par pli, qui détecte le biais qu'un MAE optimisé
  sur série creuse tend à créer ;
- **taux de détection des jours actifs** (rappel sur les 55 jours actifs) — la question
  métier réelle est « y aura-t-il de l'activité ? », pas « combien exactement » ;
- **explicitement exclu : le RMSE**, car 41,5 % de la variance journalière du régime B est
  portée par une seule journée (2026-02-04).

### 9. Quel résultat ferait retenir le produit ?

`moyenne_ouvre_we` ou Croston/SBA battent `zero` **sur les plis 3 et 4 simultanément**, avec
un gain de MAE > 5 % **et** un ratio volume prédit/observé dans [0,8 ; 1,2]. La double
condition est indispensable : sur une série à 86 % de zéros, un gain sur un seul pli est
à portée du hasard.

### 10. Quel résultat ferait l'exclure ?

`zero` reste la meilleure prédiction sur les plis 3 et 4. Dans ce cas le produit rejoint
les produits non prévisibles — **avec une nuance à documenter** : il ne serait pas exclu
pour cause d'extinction (il est actif au 15 mai 2026) mais pour **historique post-relance
insuffisant**. Ce diagnostic est révisable : six mois d'observation supplémentaires
doubleraient le régime B et pourraient rouvrir la question. C'est une différence
importante avec le groupe G.

---

## Tableau final

| Critère | Résultat | Interprétation |
|---|---|---|
| **Volume total** | 142 tx (110 en régime B) | Très faible ; 63 % du développement est de la dormance |
| **Jours actifs** | 68 / 502 (13,5 %) ; 55 / 186 en régime B | Densité journalière triple une fois la dormance retirée |
| **Densité 15 min** | 0,2096 % (0,4648 % en régime B) | 1 créneau sur 477 ; insuffisant |
| **% zéros** | 99,79 % | Extrême aux trois mailles |
| **Transactions/créneau actif** | 1,406 | Événements quasi unitaires, quelques créneaux à 5-7 |
| **Intermittence** | ADI 476 (15 min) / 7,40 (jour), CV² 1,04, **lumpy** | Très intermittent aux trois mailles |
| **Croissance** | **Aucune** (pente −0,025, Spearman −0,107) | Niveau plat dans le régime actuel |
| **Rupture** | **2** : arrêt 2025-01-24, reprise **2025-11-13** | Dormance de 293 j ; reprise à un niveau 2,4× plus faible |
| **Profil 15 min** | 41 slots, entropie normalisée 0,754, **corr. intra-régime 0,047** | **Aucun profil stable** — obstacle principal |
| **Profil horaire** | 21 h / 24 utilisées, corr. intra-régime 0,090 | Aucune heure d'ouverture ; agrégation perd 10 positifs |
| **Profil journalier** | Vendredi 19,4 % vs lundi 7,0 % de jours actifs | Ordonnancement plausible, fondé sur peu d'observations |
| **Structure calendaire** | **Ouvré 34,8 % vs WE 16,7 %, χ² p = 0,022** | **Seul signal statistiquement significatif du produit** |
| **Lags** | lag_1 jour = 0,138 hors événement dominant ; **lag_672 : 0 paire** | Persistance courte réelle ; aucune saisonnalité |
| **Batch** | **Non** — CV des écarts 4,78, 41 créneaux, pas de date fixe | 1 événement isolé (2026-02-04, 13 tx en 45 min) |
| **Plis évaluables** | **2 sur 4** (3 et 4) | Pli 1 sans entraînement en régime actuel ; pli 2 à 7 tx utiles |
| **Maille 15 min** | **Probablement insuffisante** | 83 positifs, profil à corr. 0,047 |
| **Maille 1 h** | **Probablement insuffisante** | −9,9 % de positifs pour −75 % d'observations |
| **Maille jour** | **Possible mais faible** | 55 jours actifs, un signal calendaire testé |
| **Catégorie finale** | **E — changement de régime**, + C (intermittent) ; H aux mailles fines | Cas nouveau : « produit dormant relancé » |

---

## Conclusion

**1. Quel est le comportement statistique du produit ?**
Un produit très intermittent et surdispersé (variance/moyenne = 2,307) organisé en **deux
régimes disjoints** : un régime initial de 23 jours (32 tx, 1,39 tx/jour), une **dormance
complète de 293 jours**, puis un régime actuel de 186 jours (110 tx, 0,591 tx/jour) sans
tendance. La reprise du 13 novembre 2025 s'établit à un niveau **2,4 fois plus faible**
que le régime initial.

**2. Est-il réellement différent de son homologue réception ?**
**Oui, sans ambiguïté.** 134 créneaux diffèrent sur 135 actifs, contre **0 sur 48 192**
pour les produits non-Confrère qui, eux, étaient des copies exactes. Jaccard des créneaux
actifs : 0,0075. L'unique créneau commun a une probabilité de 6,9 % sous indépendance pure,
et les 6 jours communs sont conformes aux 4,3 attendus par hasard. Preuve la plus forte :
la réception a fonctionné pendant les 293 jours de dormance de l'émission. **Ils ne
doivent pas être regroupés.**

**3. Est-il suffisamment dense pour une prévision 15 min ?**
**Non.** 83 événements positifs dans le régime exploitable, répartis sur 41 créneaux, avec
un profil dont la corrélation entre deux moitiés consécutives du même régime est de
**0,047**. Ce n'est pas la rareté seule qui bloque, c'est l'absence de forme reproductible.

**4. Une agrégation à 1 h apporte-t-elle de l'information ?**
**Non, elle en retire.** Les positifs passent de 101 à 91 (**−9,9 %**) tandis que les
observations sont divisées par 4. Les événements étaient déjà isolés : il n'y avait rien à
fusionner. L'agrégation horaire déplace les zéros sans créer d'information.

**5. Une prévision journalière est-elle envisageable ?**
**C'est la seule piste défendable, et elle reste faible.** 55 jours actifs sur 186 en régime
B (29,6 %), un effet ouvré/week-end significatif (p = 0,022), une persistance lag_1
survivante (0,138). Cela justifie **un test**, pas une attente de succès.

**6. Existe-t-il une structure batch ou calendaire ?**
**Pas de batch** : coefficient de variation des écarts entre jours actifs de **4,78**,
41 créneaux distincts, aucune date ni heure fixe, 7 jours seulement sur 68 concentrant
leurs créneaux en moins d'une heure. **Une structure calendaire minimale** : ouvré vs
week-end, seul effet du produit qui passe un test statistique.

**7. Les 4 plis permettent-ils une évaluation fiable ?**
**Non — deux plis sur quatre seulement.** Le pli 1 est structurellement inévaluable : son
entraînement ne contient **aucun jour du régime actuel** et un modèle y apprendrait
uniquement à prédire zéro. Le pli 2 dispose de 7 transactions d'entraînement utiles pour
31 en validation. Seuls les plis 3 et 4 peuvent juger, ce qui interdit toute conclusion sur
la stabilité temporelle et doit être publié comme limite.

**8. Quel est le principal problème statistique ?**
**Ce n'est pas la rareté — c'est l'instabilité du profil combinée à la brièveté de
l'historique post-relance.** Un produit rare mais stable resterait modélisable ; ici, à
l'intérieur même du régime actuel, la corrélation des profils horaires entre deux moitiés
consécutives est de **0,090** et celle des profils 15 min de **0,047**. Aucun volume de
données supplémentaire sur le passé ne corrigerait cela, puisque 63 % de ce passé est de
la dormance. La contrainte est donc **186 jours d'historique utile**, dont un seul pli de
validation propre.

**9. Quelle maille faut-il tester en premier ?**
**La maille jour**, sur le **régime B uniquement** (à partir du 2025-11-13), avec les plis
3 et 4 comme juges.

**10. Quel est le test minimal à lancer ensuite ?**
Comparer **`zero`**, **`moyenne_regime_B`** et **`moyenne_ouvre_we`** à la maille jour sur
les plis 3 et 4, en MAE et MASE, avec le ratio volume prédit/observé. Trois baselines,
aucun modèle appris. Si `moyenne_ouvre_we` ne bat pas `zero`, le produit est non
prévisible en l'état et il est inutile d'aller plus loin. Si elle le bat, ajouter
**Croston/SBA** comme unique quatrième variante.

---

    COMPRENDRE → ANALYSER terminé
    → proposition du protocole TESTER
