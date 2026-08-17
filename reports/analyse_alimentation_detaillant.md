# Analyse ciblée — « Alimentation Détaillant émission » / « Alimentation Détaillant réception »

**Phase COMPRENDRE → ANALYSER uniquement. Aucune décision finale n'est prise ici.**

Aucun modèle n'a été entraîné (ni LightGBM, ni XGBoost), Optuna n'a pas été lancé,
`config.yaml` n'a pas été touché, les variables, les plis et le modèle officiels sont
inchangés. `charger_test()` n'est appelé nulle part : tout passe par
`decouper_developpement()`, et l'analyse s'arrête au **2026-05-17**, dernier jour de
développement. Le travail a été mené par un script temporaire hors du code officiel
(répertoire scratchpad de session), qui n'écrit que ce rapport.

**Libellés exacts dans le panel :** `Alimentation Détaillant émission` et
`Alimentation Détaillant réception`.

> **Attention aux homonymes.** Le panel contient aussi
> `Alimentation Détaillant émission Tiers` et `Alimentation Détaillant réception Tiers`
> (17 et 16 transactions), qui sont des **produits distincts** et ne font **pas** partie
> de cette analyse. Ils ont d'ailleurs été traités ailleurs, dans le groupe G.

Convention rappelée : dans le panel, `slot` est indexé **1 à 96**, l'heure vaut donc
`(slot − 1) // 4`.

---

## 1. Vérification de l'identité émission / réception

Appariement strict sur `(date, slot)`, sans tolérance.

| Mesure | Historique complet | Développement seul |
|---|---|---|
| Lignes appariées | 55 008 (`both`), 0 `left_only`, 0 `right_only` | 48 192 |
| Créneaux comparés | **55 008** | **48 192** |
| **Valeurs identiques** | **55 008 — 100,0000 %** | **48 192 — 100,0000 %** |
| **Valeurs différentes** | **0** | **0** |
| **Différence maximale** | **0** | **0** |
| Différence absolue moyenne | 0,000000 | 0,000000 |
| **Corrélation de Pearson** | **1,0000000000** | **1,0000000000** |
| Volume total | 387 / 387 — **écart +0** | 261 / 261 — **écart +0** |
| **émission > 0 et réception = 0** | **0** | **0** |
| **réception > 0 et émission = 0** | **0** | **0** |
| Les deux > 0 | 351 | 233 |
| Les deux = 0 | 54 657 | 47 959 |
| `dans_perimetre` identique | oui | oui |
| `donnee_suspecte` identique | oui | oui |

Aucun créneau masqué pour anomalie ne concerne ce produit (0 masquage), la question de
la coïncidence des `NA` est donc sans objet ici.

> **Les deux séries sont des copies exactes l'une de l'autre, au créneau de 15 minutes,
> sur la totalité de l'historique — pas « presque identiques » : identiques.** Il n'existe
> aucun créneau où l'une bouge sans l'autre, et même les indicateurs de qualité
> coïncident.

Ce sont les deux faces comptables d'une même opération, exactement comme les deux
*Micro Paiement* et les deux *Paiement Commerçant*. Ce résultat confirme le triage
préalable ([reports/triage_produits_restants.md](reports/triage_produits_restants.md),
§ identité, corrélation 1,0000).

**Identifiant statistique unique retenu pour la suite : `Alimentation Détaillant`.**
Toute la suite de ce rapport porte sur cette série unique, et **la décision statistique
qui en découlera s'appliquera identiquement aux deux libellés**. Il serait non seulement
inutile mais trompeur de les évaluer séparément : deux mesures sur la même série ne
constituent pas deux observations, et tout écart de performance qu'on mesurerait entre
elles serait du bruit d'ajustement pur.

---

## 2. Diagnostic général (développement, 2025-01-01 → 2026-05-17)

| Indicateur | Valeur |
|---|---|
| **Volume total** | **261 transactions** |
| Première transaction | 2025-01-03 |
| Dernière transaction | **2026-05-17** (dernier jour du développement) |
| Jours observés | 502 |
| **Jours actifs** | **130** |
| **Part des jours actifs** | **25,9 %** |
| Créneaux 15 min observés | 48 192 |
| **Créneaux 15 min actifs** | **233** |
| **Densité 15 min** | **0,483 %** |
| **% de zéros (15 min)** | **99,52 %** |
| Moyenne (15 min) | 0,00542 |
| Médiane | 0 |
| Maximum | **5** |
| Quantiles (0,50 / 0,90 / 0,99 / 0,999) | 0 / 0 / **0** / 1 |
| Variance | 0,00692 |
| **Variance / moyenne** | **1,28** |
| Moyenne conditionnelle `y > 0` | **1,12** |
| Médiane conditionnelle `y > 0` | **1** |

Distribution des valeurs non nulles : **1 → 211 fois, 2 → 18, 3 → 3, 5 → 1**.
Autrement dit, **90,6 % des créneaux actifs valent exactement 1**.

Ces chiffres reproduisent exactement ceux du triage préalable (261 / 130 / 0,483 % /
99,52 % / 1,28), ce qui confirme au passage que la série lue est bien la bonne.

**Lecture.** Le produit n'est ni dense, ni batch, ni dormant, ni saisonnier. Il est
**très rare mais continûment présent** : 261 événements étalés sur 17 mois, jamais plus
de 5 dans un créneau, presque toujours 1. Le ratio variance/moyenne de 1,28 est proche
de 1 : à 15 min, la série ressemble à un **processus de Poisson de très faible intensité**,
c'est-à-dire à des arrivées quasi aléatoires — ce qui est le pire cas possible pour la
prévision, puisqu'un Poisson homogène n'a par construction rien à prédire au-delà de sa
moyenne.

---

## 3. Intermittence

| Indicateur | 15 min | Jour |
|---|---:|---:|
| **ADI** (intervalle moyen entre événements) | **206,7 créneaux** (≈ 2,2 jours) | **3,87 jours** |
| **CV²** des tailles non nulles | **0,146** | **0,856** |
| Classification Syntetos-Boylan | **intermittente** | **lumpy** |
| Transactions par jour actif | — | **2,01** |
| Créneaux actifs par jour actif | — | **1,79** |
| Transactions par créneau actif | **1,12** | — |

Séquences de zéros à la maille jour : 73 séquences, longueur médiane 3 jours,
moyenne 5,1, **maximum 45 jours**. Les dix plus longues : 45, 26, 19, 18, 14, 13, 12,
11, 11, 10.

### Les zéros ne sont pas aléatoires — mais ils ne sont pas non plus très structurés

**Par heure** (densité 15 min) — l'activité est franchement diurne :

| Heure | 00-08 | 09 | 10 | 11 | 12 | 13 | 14 | **15** | 16 | 17 | 18-23 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Densité | ≈ 0,000-0,001 | 0,007 | 0,010 | 0,010 | 0,013 | 0,008 | 0,014 | **0,016** | 0,011 | 0,003 | 0,002-0,006 |

Les heures 01h-05h et 07h sont **strictement vides** sur 502 jours. Kruskal-Wallis sur
l'effet heure : **H = 214,2, p ≈ 6 × 10⁻³³**.

**Par jour de semaine** — l'effet le plus net de toute l'analyse :

| Jour | Lun | Mar | Mer | Jeu | Ven | **Sam** | **Dim** |
|---|---|---|---|---|---|---|---|
| Densité 15 min | 0,0057 | 0,0073 | 0,0074 | 0,0059 | 0,0048 | **0,0010** | **0,0017** |
| Part de jours actifs | 32,4 % | 31,0 % | 41,7 % | 34,7 % | 26,4 % | **6,9 %** | **8,3 %** |

**Par mois** — la densité passe de 0,0003 (janvier 2025) à 0,0123 (mai 2026), sans
palier net : c'est une montée graduelle, analysée au §4.

> **Conclusion d'intermittence.** Les zéros ne sont *pas* purement aléatoires : ils sont
> massivement liés à l'heure (nuit vide) et au jour de semaine (week-end quasi vide).
> Mais — et c'est le point décisif — **une fois qu'on est en journée ouvrée diurne, la
> densité plafonne à 1,6 %**. La structure calendaire explique *quand il est impossible
> qu'il se passe quelque chose*, pas *quand il va se passer quelque chose*. Le reste
> des zéros est bien dû à la faible intensité, pas à un mécanisme prédictible.

---

## 4. Évolution temporelle

### Par mois

| Mois | Volume | Jours actifs | Vol./jour | | Mois | Volume | Jours actifs | Vol./jour |
|---|---:|---:|---:|---|---|---:|---:|---:|
| 2025-01 | 3 | 1 | 0,10 | | 2025-10 | 11 | 3 | 0,35 |
| 2025-02 | 13 | 4 | 0,46 | | **2025-11** | **32** | **13** | **1,07** |
| 2025-03 | 10 | 6 | 0,32 | | 2025-12 | 30 | 14 | 0,97 |
| 2025-04 | 5 | 4 | 0,17 | | 2026-01 | 24 | 14 | 0,77 |
| 2025-05 | 8 | 4 | 0,26 | | 2026-02 | 13 | 10 | 0,46 |
| 2025-06 | 3 | 3 | 0,10 | | 2026-03 | 21 | 14 | 0,68 |
| 2025-07 | 21 | 10 | 0,68 | | 2026-04 | 16 | 9 | 0,53 |
| 2025-08 | 26 | 7 | 0,84 | | 2026-05 (17 j) | 21 | 11 | **1,24** |
| 2025-09 | 4 | 3 | 0,13 | | | | | |

### Tendance

| Indicateur | Valeur |
|---|---|
| Pente OLS du volume journalier | **+0,00135 tx/jour** (≈ +0,5 tx/jour sur un an) |
| Moyenne 1ʳᵉ moitié → 2ᵉ moitié | **0,359 → 0,681** (**× 1,90**) |
| Part de jours actifs 1ʳᵉ → 2ᵉ moitié | **15,9 % → 35,9 %** (**× 2,25**) |
| Spearman volume ↔ temps | **+0,270** |

Par trimestre, la progression est régulière et **porte davantage sur la fréquence que
sur l'intensité** :

| Trimestre | 2025Q1 | 2025Q2 | 2025Q3 | 2025Q4 | 2026Q1 | 2026Q2 (47 j) |
|---|---:|---:|---:|---:|---:|---:|
| Volume | 26 | 16 | 51 | 73 | 58 | 37 |
| Jours actifs | 11 | 11 | 20 | 30 | **38** | 20 |
| Part de jours actifs | 12,2 % | 12,1 % | 21,7 % | 32,6 % | **42,2 %** | **42,6 %** |
| Densité 15 min | 0,0024 | 0,0016 | 0,0044 | 0,0076 | 0,0065 | 0,0080 |

### Rupture, dormance, campagne ?

- **Pas de rupture de niveau.** Aucun saut franc : la série monte progressivement de
  0,1 à ~0,8-1,2 tx/jour sur 17 mois. Ce n'est pas un changement de régime au sens des
  produits déjà traités dans le projet (pas de date charnière identifiable).
- **Pas de dormance ni d'extinction.** Le plus long silence est de **45 jours**
  (2025-01-04 → 2025-02-17), au tout début de l'historique, et il est **suivi d'une
  reprise**. Aucun silence n'atteint le seuil de 60 jours de
  `cycle_de_vie.fenetre_extinction_jours`, et **la règle « silence > 60 jours = éteint »
  ne s'applique donc pas** — la vérification demandée a été faite explicitement : tous
  les silences sont suivis d'une reprise.
- **Le produit est actif jusqu'au dernier jour du développement** (2026-05-17,
  4 transactions) : **0 jour depuis la dernière activité**.
- **Pas de campagne.** Aucune concentration sur une fenêtre isolée ; les creux de juin
  et septembre 2025 (3 et 4 tx) sont encadrés par des mois pleins, ce sont des
  fluctuations d'échantillonnage sur des effectifs à un chiffre.

> **Le produit est en croissance lente et continue, à effectifs minuscules.** Le rythme
> des 180 derniers jours est de **0,76 tx/jour**, soit une projection d'environ
> **280 transactions par an**.

---

## 5. Maille 15 minutes

| Indicateur | Valeur |
|---|---|
| Densité | **0,483 %** |
| % de zéros | **99,52 %** |
| Créneaux distincts jamais nuls | **60 sur 96** |
| Créneau le plus chargé | slot 61 (**15h00**) et slot 64 (15h45), **14 tx chacun** |
| **Part du volume du créneau n°1** | **5,4 %** |
| Part du top 5 / top 10 / top 20 | **23,8 % / 38,7 % / 61,3 %** |
| Créneaux nécessaires pour 50 % du volume | **15** |

Profil intra-journalier : activité concentrée entre 09h et 17h, pic autour de
**14h30-16h00**, nuit strictement vide.

### Stabilité du profil 15 min — **c'est ici que ça casse**

| Comparaison | Corrélation des profils |
|---|---:|
| 1ʳᵉ moitié (90 tx) vs 2ᵉ moitié (171 tx), coupure 2025-09-09 | **0,637** |
| 2025Q1 vs 2025Q2 | 0,383 |
| 2025Q1 vs 2025Q4 | 0,242 |
| 2025Q2 vs 2025Q4 | **0,124** |
| 2025Q4 vs 2026Q2 | **0,154** |
| 2026Q1 vs 2026Q2 | 0,334 |
| **Médiane des 15 paires de trimestres** | **≈ 0,33** |

Créneaux non nuls : 37 en 1ʳᵉ moitié, 59 en 2ᵉ, **36 en commun** — c'est-à-dire que
la 2ᵉ moitié active 23 créneaux que la 1ʳᵉ n'a jamais vus.

> **Réponse à la question centrale : non.** Il n'existe pas de structure
> intra-journalière stable à 15 min. Le profil « observé » est une bande diurne de
> 09h-17h, mais **à l'intérieur de cette bande, la répartition créneau par créneau
> change complètement d'une période à l'autre** (corrélations de 0,12 à 0,64). C'est
> attendu : avec 261 transactions réparties sur 96 créneaux, chaque créneau contient en
> moyenne **2,7 transactions sur 17 mois**. Le « profil 15 min » n'est pas un signal,
> c'est le bruit d'échantillonnage de quelques dizaines d'événements.

---

## 6. Maille 1 heure

Série horaire construite temporairement (12 048 périodes).

| Indicateur | Valeur |
|---|---|
| Densité | **1,65 %** |
| % de zéros | **98,35 %** |
| Moyenne | 0,0217 |
| Maximum | 10 |
| Heure de pic | **15h — 40 tx, 15,3 % du volume** |
| Part top 3 heures (15h, 14h, 16h) | **37,2 %** |
| Part diurne 08h-20h | **88,1 %** |
| **Stabilité du profil (1ʳᵉ vs 2ᵉ moitié)** | **0,731** |

Profil horaire complet (volume) : 00h→2, 01h-05h→0, 06h→2, 07h→0, 08h→1, 09h→17,
10h→20, 11h→25, 12h→25, 13h→16, 14h→31, **15h→40**, 16h→26, 17h→7, 18h→10, 19h→12,
20h→11, 21h→5, 22h→3, 23h→8.

### L'agrégation horaire fait-elle apparaître une structure prédictive ?

**Partiellement, et pas assez.** Deux constats à opposer :

- **Oui**, la stabilité du profil s'améliore nettement : **0,637 → 0,731**. Regrouper
  4 créneaux réduit le bruit d'échantillonnage, et la forme diurne devient plus lisible.
- **Mais** la densité reste à **1,65 %** et les zéros à **98,35 %**. Comme le prévient
  l'énoncé, la baisse des zéros ne suffit pas : ce qu'on gagne ici est **la même
  information qu'à 15 min** (une bande diurne), simplement mieux estimée. Aucune
  structure *nouvelle* n'apparaît — l'autocorrélation horaire (§8) reste plate.

> La maille horaire est un compromis qui n'apporte pas de saut qualitatif : elle hérite
> de la rareté de la maille 15 min sans atteindre l'évaluabilité de la maille jour (§13).

---

## 7. Maille jour

| Indicateur | Valeur |
|---|---|
| Nombre de jours | 502 |
| **Jours actifs** | **130 (25,9 %)** |
| Moyenne | **0,520** |
| Médiane | **0** |
| Variance | 1,663 |
| **Variance / moyenne** | **3,20** (surdispersion nette) |
| Maximum | **17** |
| Quantiles (0,75 / 0,90 / 0,95 / 0,99) | 1 / 2 / 3 / 5,0 |
| Moyenne conditionnelle (jours actifs) | **2,01** |

Distribution : 0 → 372 jours, 1 → 69, 2 → 30, 3 → 17, 4 → 8, 5 → 1, 6 → 2, 7 → 1,
8 → 1, **17 → 1**.

**Jours extrêmes :** 2025-08-19 (mardi) **17 tx** — soit **6,5 % du volume total en une
seule journée**, et plus du double du deuxième jour le plus chargé (2025-10-20, 8 tx).
Viennent ensuite 2025-02-18 (7), 2025-07-04 (6), 2025-11-20 (6). **Ce point unique du
19 août 2025 est un cas isolé qui doit être surveillé dans toute mesure** : à lui seul
il pèse autant que 17 journées actives moyennes.

### Effets calendaires

**Jour de semaine :**

| Jour | Lun | Mar | Mer | Jeu | Ven | **Sam** | **Dim** |
|---|---:|---:|---:|---:|---:|---:|---:|
| n | 71 | 71 | 72 | 72 | 72 | 72 | 72 |
| Volume | 42 | 62 | 54 | 42 | 41 | **7** | **13** |
| Moyenne | 0,59 | 0,87 | 0,75 | 0,58 | 0,57 | **0,097** | **0,181** |
| Médiane | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Part de jours actifs | 32,4 % | 31,0 % | **41,7 %** | 34,7 % | 26,4 % | **6,9 %** | **8,3 %** |

**Ouvré vs week-end :**

| | n | Volume | Moyenne | Part de jours actifs |
|---|---:|---:|---:|---:|
| **Ouvré** | 358 | **241 (92,3 %)** | **0,673** | **33,2 %** |
| **Week-end** | 144 | **20 (7,7 %)** | **0,139** | **7,6 %** |

**Rapport ouvré / week-end : × 4,8 en moyenne, × 4,4 en fréquence d'activité.**

**Jour du mois :**

| Période | 1-5 | 6-10 | 11-20 | 21-25 | 26-31 |
|---|---:|---:|---:|---:|---:|
| Moyenne | 0,482 | 0,577 | **0,725** | **0,288** | 0,318 |
| Part de jours actifs | 27,1 % | 30,6 % | 27,0 % | 22,5 % | 21,2 % |

Il y a un creux apparent en fin de mois (21-31), mais **la part de jours actifs bouge
beaucoup moins que la moyenne** (21-27 % contre 27-31 %) : l'écart de moyenne est
surtout porté par quelques gros jours situés en milieu de mois — dont le 19 août. **Cet
effet n'est pas robuste.**

**Mois calendaire :** moyennes de 0,10 (juin) à 1,07 (novembre). Mais avec un seul
passage sur la plupart des mois, cet « effet mois » est **entièrement confondu avec la
tendance de croissance** du §4 et ne peut pas en être séparé.

> **Réponse.** La maille jour possède **une** structure stable et solide : l'opposition
> ouvré / week-end. Elle ne possède **pas** de structure de niveau : la médiane est 0,
> la surdispersion est forte, et le reste des effets calendaires n'est pas robuste.

---

## 8. Autocorrélations

### À 15 minutes

| Lag | r | n |
|---|---:|---:|
| lag_1 | **+0,209** | 48 191 |
| lag_2 | +0,128 | 48 190 |
| lag_4 (1 h) | +0,053 | 48 188 |
| **lag_96 (1 jour)** | **+0,017** | 48 096 |
| lag_192 (2 jours) | +0,005 | 48 000 |
| **lag_672 (1 semaine)** | **+0,008** | 47 520 |

### À 1 heure

| Lag | r | n |
|---|---:|---:|
| lag_1 | +0,220 | 12 047 |
| lag_4 | +0,019 | 12 044 |
| lag_24 (1 jour) | +0,046 | 12 024 |
| lag_168 (1 semaine) | +0,043 | 11 880 |

### Au jour

| Lag | r | n |
|---|---:|---:|
| lag_1 | **+0,121** | 501 |
| lag_2 | +0,025 | 500 |
| **lag_7** | **+0,075** | 495 |
| lag_14 | +0,031 | 488 |
| lag_28 | +0,039 | 474 |

### Interprétation — les corrélations apparentes sont-elles réelles ?

**Le lag_1 à 15 min (+0,209) est un artefact de regroupement, pas un signal.** Il
traduit uniquement le fait que quand un détaillant s'alimente, ses 2 transactions
tombent dans deux créneaux voisins (1,79 créneaux actifs par jour actif). Il ne dit
rien sur *quand* le prochain jour actif arrivera. Même remarque pour le lag_1 horaire.

**Le lag_96 et le lag_672 sont nuls** (+0,017 et +0,008). Il n'y a **aucune mémoire
journalière ni hebdomadaire exploitable à 15 min** — ce qui condamne les deux variables
de décalage les plus importantes du modèle officiel pour ce produit.

**Contrôles de robustesse au jour** (demandés explicitement) :

| Variante | lag_1 | lag_7 | lag_14 | lag_28 |
|---|---:|---:|---:|---:|
| Série brute | +0,121 | +0,075 | +0,031 | +0,039 |
| **Après retrait du niveau local** (résidu d'une moyenne 28 j décalée) | **+0,107** | **+0,051** | −0,009 | −0,011 |
| Après neutralisation des 5 plus gros jours | +0,273 | +0,113 | +0,064 | +0,179 |
| **Sur l'indicatrice actif / inactif** | **+0,245** | **+0,174** | **+0,147** | **+0,134** |

Trois enseignements :

1. **Le lag_1 survit au retrait du niveau local** (+0,121 → +0,107) : il n'est donc pas
   produit par la tendance. C'est un vrai — mais très faible — effet de persistance.
2. **Le lag_7 s'effondre après retrait du niveau local** (+0,075 → +0,051) et n'est de
   toute façon jamais fort. La saisonnalité hebdomadaire n'agit **pas** comme une
   mémoire à 7 jours : elle agit comme un **effet calendaire ouvré/week-end** (§7),
   ce que confirme le fait que le lag_7 est bien plus élevé sur l'indicatrice binaire
   (+0,174) que sur les volumes (+0,075).
3. **Les corrélations sont plus fortes sur l'occurrence que sur l'intensité.** Le signal,
   tel qu'il existe, porte sur *« y aura-t-il quelque chose ? »*, pas sur *« combien ? »*.

**Stabilité train / validation** (1ʳᵉ vs 2ᵉ moitié, maille jour) :

| Lag | 1ʳᵉ moitié | 2ᵉ moitié |
|---|---:|---:|
| **lag_1** | **+0,014** | **+0,235** |
| lag_7 | +0,039 | +0,088 |
| lag_14 | +0,036 | **−0,014** |
| lag_28 | **−0,033** | +0,098 |

> **Aucun lag n'est stable.** Le lag_1, le seul candidat sérieux, est **inexistant sur
> la première moitié de l'historique** (+0,014) et n'apparaît que sur la seconde
> (+0,235). Les lag_14 et lag_28 changent carrément de signe. Une relation qui n'existe
> que sur la moitié récente d'un historique de 261 événements n'est pas une relation
> établie : c'est une observation qu'on ne peut ni confirmer ni infirmer avec ce volume.

---

## 9. Structure calendaire — amplitude, stabilité, significativité

| Structure | Amplitude | n | Test | Verdict |
|---|---|---|---|---|
| **Ouvré vs week-end** | **× 4,8** en moyenne, × 4,4 en fréquence | 358 / 144 jours | Mann-Whitney **U = 32 354, p = 5,7 × 10⁻⁹** | **Réelle, forte, robuste** |
| **Jour de semaine (7 modalités)** | 0,097 → 0,873 | 71-72 par jour | Kruskal-Wallis **H = 38,1, p = 1,1 × 10⁻⁶** | **Réelle, mais entièrement portée par l'axe ouvré/week-end** |
| Activité ↔ jour de semaine | 6,9 % → 41,7 % | 502 | χ² = **39,8, p = 4,9 × 10⁻⁷** | Réelle |
| **Heure** | nuit ≈ 0, pic 15h | 12 048 | Kruskal-Wallis **H = 214,2, p ≈ 6 × 10⁻³³** | **Réelle** (bande diurne), mais grossière |
| Jour du mois | 0,29 → 0,73 | 80-167 | — | **Non robuste** : porté par quelques gros jours, la fréquence d'activité bouge peu |
| Mois calendaire | 0,10 → 1,07 | 30-62 | — | **Confondu avec la tendance** ; non séparable |

### Significatif ≠ utile pour prédire

C'est la distinction demandée, et elle est déterminante ici.

Les effets ouvré/week-end et heure sont **statistiquement incontestables** (p de l'ordre
de 10⁻⁹ et 10⁻³³). Mais leur **contenu prédictif** est le suivant : sur un jour ouvré,
l'espérance passe de 0,52 à 0,67 transaction ; sur un samedi, elle tombe à 0,10.

Dans les deux cas, **la prévision ponctuelle optimale au sens de la MAE reste 0** —
puisque la médiane est nulle même les jours ouvrés (part de jours actifs 33,2 %). La
structure calendaire est parfaitement réelle et **ne change aucune décision** à la maille
15 min ou heure. Elle n'a de valeur que si l'on prédit une **intensité** (espérance
Poisson) et non un compte, ce qui suppose une métrique adaptée (§13).

---

## 10. Recherche de batch

| Indicateur | Alim. Détaillant | Seuil « batch » du projet | Seuil « continu » |
|---|---:|---|---|
| Créneaux actifs par jour actif (médiane) | **1,0** | ≤ 3 | ≥ 10 |
| Créneaux actifs par jour actif (moyenne) | **1,79** | — | — |
| Part du volume sur le créneau de pic (médiane) | **1,00** | ≥ 0,80 | ≤ 0,40 |
| **Régularité du créneau de pic** | **0,062** | **≥ 0,50** | — |
| Créneau de pic dominant | slot 60 (14h45), **8 jours sur 130** | — | — |
| Nombre de créneaux de pic distincts | **50** | — | — |

Top 5 des créneaux de pic : slot 60 → 8 jours, slot 64 → 7, slot 50 → 6, slot 48 → 6,
slot 41 → 5. Autrement dit, **les 130 jours actifs se répartissent sur 50 créneaux de
pic différents, et le plus fréquent ne concentre que 6,2 % d'entre eux**.

> **Ce n'est pas un batch.** Deux des trois critères sont formellement remplis
> (1 créneau par jour actif, 100 % du volume sur le pic) — **mais uniquement parce que
> les jours actifs ne contiennent presque jamais plus d'une transaction.** Quand il n'y
> a qu'un seul événement, il est trivialement « concentré à 100 % sur un créneau ».
>
> Le critère qui départage est la **régularité du créneau de pic : 0,062, soit huit fois
> sous le seuil de 0,50.** Un vrai batch tombe toujours à la même heure — c'est sa
> définition. Ici l'heure change à chaque fois. Comparé aux batchs déjà identifiés dans
> le projet (versement propre à 06h00, batch de paie de « Virement reçu » à date
> déterministe), ce produit n'a **ni créneau fixe, ni heure fixe, ni jour fixe, ni
> périodicité hebdomadaire ou mensuelle**.
>
> C'est exactement le piège signalé dans l'énoncé : une concentration apparente qui
> n'est qu'un artefact de la rareté.

---

## 11. Stabilité temporelle

| Indicateur | 1ʳᵉ moitié (251 j) | 2ᵉ moitié (251 j) | Rapport |
|---|---:|---:|---:|
| Volume | 90 | **171** | **× 1,90** |
| Densité 15 min | 0,299 % | **0,668 %** | **× 2,24** |
| Jours actifs | 40 | **90** | **× 2,25** |
| Part de jours actifs | 15,9 % | **35,9 %** | × 2,25 |
| Moyenne journalière | 0,359 | 0,681 | × 1,90 |

Par trimestre, la part de jours actifs suit 12,2 % → 12,1 % → 21,7 % → 32,6 % →
**42,2 %** → **42,6 %**.

| Relation | Début d'historique | Période récente | Tient-elle ? |
|---|---|---|---|
| Niveau | 0,36 tx/j | 0,68 tx/j | **Non — × 1,9** |
| Densité | 0,30 % | 0,67 % | **Non — × 2,2** |
| Profil 15 min | 37 créneaux actifs | 59 créneaux actifs | **Non — r = 0,64** |
| Profil horaire | — | — | **Partiellement — r = 0,73** |
| Effet ouvré/week-end | présent | présent | **Oui** |
| lag_1 (jour) | **+0,014** | **+0,235** | **Non** |
| lag_14, lag_28 | signe négatif | signe positif | **Non** |

> **Réponse à la question centrale : très peu.** La seule relation qui traverse
> l'historique intacte est **ouvré vs week-end**. Le niveau, la densité, le profil fin
> et toutes les autocorrélations ont changé — et ils ont changé dans le sens d'une
> **croissance**, ce qui est plutôt une bonne nouvelle commercialement, mais qui rend
> les fenêtres d'entraînement anciennes peu représentatives de la période récente.

---

## 12. Analyse des folds officiels

Plis obtenus par `generer_plis(config, dev_panel)` — **non modifiés** : stratégie
`fenetre_extensible`, 4 plis de 56 jours.

| Pli | Entraînement | Validation | Vol. train | Vol. **valid** | Jours actifs train | **Jours actifs valid** | Densité 15 min train | **Densité valid** | Max/jour valid |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **1** | 2025-01-01 → 2025-10-05 | 2025-10-06 → 2025-11-30 | 94 | **42** | 43 | **15** | 0,281 % | 0,725 % | 8 |
| **2** | 2025-01-01 → 2025-11-30 | 2025-12-01 → 2026-01-25 | 136 | **49** | 58 | **25** | 0,356 % | 0,837 % | 5 |
| **3** | 2025-01-01 → 2026-01-25 | 2026-01-26 → 2026-03-22 | 185 | **36** | 83 | **24** | 0,425 % | 0,651 % | 3 |
| **4** | 2025-01-01 → 2026-03-22 | 2026-03-23 → 2026-05-17 | 221 | **40** | 107 | **23** | 0,453 % | 0,725 % | 4 |

### Les 4 plis ne sont pas équivalents

- **Les 4 plis sont non vides** — c'est un point important, et c'est ce qui distingue
  ce produit du groupe G (les produits inévaluables y avaient des plis à zéro).
  **4 plis actifs sur 4 : le critère n°1 de réintégration du projet est rempli.**
- **Mais le volume de validation est dérisoire : 36 à 49 transactions par pli**,
  réparties sur **13 440 créneaux de 15 min**. À cette maille, chaque pli mesure une
  performance sur ~40 événements.
- **Le pli 1 est le plus fragile** : 15 jours actifs seulement en validation, et son
  entraînement (94 tx, densité 0,281 %) provient de la période de faible régime, alors
  que sa validation est déjà dans le régime haut (0,725 %). C'est un **décalage de
  niveau train → validation d'un facteur 2,6**.
- **Le pli 3 a le plus petit volume de validation (36) et un maximum journalier de 3** :
  c'est le pli le plus « plat », donc celui où toutes les méthodes se ressembleront le plus.
- **Aucun pli ne contient de changement de régime brutal**, mais **tous** subissent la
  croissance graduelle : la fenêtre extensible fait remonter chaque entraînement jusqu'à
  2025-01-01, période où le produit tournait à 0,1 tx/jour. **Chaque pli entraîne donc
  sur un niveau structurellement inférieur à celui qu'il doit prédire** — ce qui produit
  un biais de sous-prévision systématique et attendu.

**Plis réellement évaluables : les 4, à la maille jour uniquement (§13). Aucun à la
maille 15 min.**

---

## 13. Évaluabilité

### Le prédicteur zéro bat la moyenne aux trois mailles

| Maille | n | Moyenne | % zéros | **MAE du prédicteur zéro** | MAE du prédicteur « moyenne » | Zéro gagne ? |
|---|---:|---:|---:|---:|---:|---|
| **15 min** | 48 192 | 0,0054 | 99,52 % | **0,00542** | 0,01078 | **oui (× 2,0)** |
| **Heure** | 12 048 | 0,0217 | 98,35 % | **0,02166** | 0,04261 | **oui (× 2,0)** |
| **Jour** | 502 | 0,520 | 74,10 % | **0,5199** | 0,7706 | **oui (× 1,5)** |

Par pli, en validation à la maille jour, le constat est identique sur les 4 plis
(MAE zéro 0,64-0,88 contre 0,73-1,10 pour la moyenne).

> **La MAE est ici formellement trompeuse, et c'est le point le plus important de
> l'évaluabilité.** Prédire systématiquement 0 donne une MAE de **0,0054** à 15 min —
> un chiffre qui paraîtrait excellent dans n'importe quel tableau récapitulatif. Ce
> modèle prédit pourtant **zéro transaction sur 261**, avec un biais de −100 %. Toute
> comparaison de modèles fondée sur la MAE à 15 min pour ce produit **récompensera
> mécaniquement le modèle le plus muet**. Cela vaut aussi, quoique moins violemment, à
> la maille jour.

### Le dénominateur du MASE — critère décisif

Calculé avec la fonction officielle `denominateur_mase()`, seuil
`metriques.seuil_denominateur_instable: 0.10`, naïf saisonnier aligné temporellement
(672 / 168 / 7 périodes selon `metriques.periode_saisonniere`) :

| Maille | Global | Pli 1 | Pli 2 | Pli 3 | Pli 4 | **Statut** |
|---|---:|---:|---:|---:|---:|---|
| **15 min** | 0,01056 | 0,00700 | 0,00847 | 0,00979 | 0,01023 | **instable** (≈ 10 × sous le seuil) |
| **Heure** | 0,03973 | 0,03082 | 0,03287 | 0,03807 | 0,03882 | **instable** (≈ 3 × sous le seuil) |
| **Jour** | **0,7758** | **0,5956** | **0,6860** | **0,7630** | **0,7636** | **exploitable sur les 4 plis** |

> **C'est le résultat central de cette analyse.** Aux mailles 15 min et heure, la
> métrique principale du projet est **déclarée instable par la configuration
> elle-même** : le produit n'y est pas mesurable, quel que soit le modèle. À la maille
> **jour**, le dénominateur est **exploitable et confortablement au-dessus du seuil sur
> les quatre plis** — le MASE y est utilisable, et une MASE < 1 y aurait un sens.

### Les quatre critères de réintégration du projet

Grille de [reports/decision_g_produits_inevaluables.md](reports/decision_g_produits_inevaluables.md) §14 :

| # | Critère | Seuil | Alim. Détaillant | Verdict |
|---|---|---|---|---|
| 1 | Plis actifs | **4 / 4** | **4 / 4** | ✅ **rempli** |
| 2 | Jours actifs | **≥ 90** | **130** | ✅ **rempli** |
| 3 | Dénominateur MASE ≥ 0,10 **à la maille servie** | 0,10 | **jour : 0,78 ✅** / heure : 0,040 ❌ / 15 min : 0,011 ❌ | ✅ **au jour seulement** |
| 4 | ≥ 1 tx/mois sur 12 mois consécutifs | 12 mois | **17 mois actifs sur 17 consécutifs** | ✅ **rempli** |

> **Les quatre critères sont remplis — à condition que la maille servie soit le jour.**
> Ce produit n'appartient donc **pas** au groupe H/G des inévaluables : il se distingue
> nettement des produits de ce groupe (qui plafonnaient à 32 jours actifs et n'avaient
> pas 4 plis actifs). Mais il n'est évaluable qu'au jour.

### Métriques à retenir / à écarter

- **À écarter comme métrique de décision : la MAE** (récompense le prédicteur nul).
- **À retenir : le MASE au jour** (dénominateur exploitable, 4 plis), la **déviance de
  Poisson** (elle pénalise le prédicteur nul, qui y est infiniment mauvais, et c'est
  précisément le repli prévu par `bascule_vers_fallback()`), le **biais** et le
  **volume total prédit vs réalisé**.
- **À retenir également : le taux de jours actifs**, puisque le signal porte sur
  l'occurrence plus que sur l'intensité (§8).

---

## 14. Risque de fuite (leakage)

Vérification conceptuelle et technique des variables candidates, sans rien exécuter du
pipeline officiel :

| Variable | Construction | Risque |
|---|---|---|
| `lag_1`, `lag_4`, `lag_96`, `lag_672` | `groupby("produit").shift(k)` — [src/features/lag_rolling_features.py:73](src/features/lag_rolling_features.py#L73) | **Aucun** : décalage strictement positif, passé seul |
| `rolling_mean_*` | **`shift(1)` appliqué AVANT `rolling`** — [src/features/lag_rolling_features.py:88](src/features/lag_rolling_features.py#L88) et [:130](src/features/lag_rolling_features.py#L130) | **Aucun** : la période courante n'entre jamais dans sa propre moyenne |
| Variables calendaires (heure, jour de semaine, ouvré, mois) | déduites de `date` et `slot` | **Aucun** : lectures de l'horodatage, pas des valeurs |
| Encodage cyclique | `_cyclique()` — [src/features/temporal_features.py:70](src/features/temporal_features.py#L70) | **Aucun ici.** Le défaut d'origine mobile déjà documenté ne s'active qu'en production, pas en développement |

L'audit général du feature engineering du projet a déjà établi l'absence de fuite et
l'exactitude à 100 % des lags et rolling sur 2,56 M de lignes — rien dans ce produit ne
le remet en cause.

**Point d'attention propre à ce produit, qui n'est pas une fuite mais en a l'effet :**
les deux libellés étant des copies exactes, un modèle multi-produits voit **deux fois la
même série**. Les variables explicatives des deux produits sont identiques à la
catégorielle `produit` près. Cela ne fuite pas le futur, mais **double artificiellement
le poids de ce produit** dans l'apprentissage et dans toute moyenne inter-produits, et
rend structurellement impossible toute différence légitime de prédiction entre les deux.

---

## 15. Comparaison des mailles

| Critère | **15 min** | **1 h** | **Jour** |
|---|---|---|---|
| **Densité** | 0,483 % | 1,65 % | **25,9 %** |
| **% zéros** | 99,52 % | 98,35 % | **74,1 %** |
| **Structure temporelle** | Croissance × 2,2 (déstabilisante) | idem | Croissance × 1,9 |
| **Structure intra-période** | Bande diurne, mais profil instable (r = 0,64 ; trimestres 0,12-0,48) | Bande diurne, profil r = 0,73 | Sans objet |
| **Autocorrélation** | lag_1 +0,21 (artefact de regroupement) ; **lag_96 +0,017, lag_672 +0,008 → nuls** | lag_1 +0,22 ; lag_24 +0,046 ; lag_168 +0,043 | lag_1 +0,12 (survit au niveau local) ; lag_7 +0,075 ; **aucun stable** |
| **Structure calendaire** | Heure (p ≈ 10⁻³³) mais sans effet décisionnel | idem | **Ouvré/WE × 4,8 (p ≈ 10⁻⁹)** |
| **Stabilité** | **Mauvaise** | Moyenne | **Partielle** (seul ouvré/WE tient) |
| **Données disponibles** | 233 créneaux actifs / 48 192 | 199 périodes actives / 12 048 | **130 jours actifs / 502** |
| **Dénominateur MASE** | **0,011 — instable** | **0,040 — instable** | **0,78 — exploitable** |
| **Folds évaluables** | **0 / 4** | **0 / 4** | **4 / 4** |
| **Potentiel prédictif** | **faible → inévaluable** | **faible** | **possible** |

**Classement des mailles :**

| Maille | Classe |
|---|---|
| **15 min** | **inévaluable** (MASE instable, 0 pli évaluable, profil non stable) |
| **1 heure** | **faible** (MASE instable ; n'apporte aucune structure nouvelle) |
| **Jour** | **possible** (seule maille mesurable ; structure limitée à ouvré/WE + niveau) |

---

## 16. Classification

| | Catégorie | Justification |
|---|---|---|
| **Principale** | **C. Intermittent** | ADI 3,87 j et CV² 0,856 au jour → **lumpy** au sens de Syntetos-Boylan ; 74,1 % de jours nuls, 99,52 % de créneaux nuls ; 90,6 % des créneaux actifs valent exactement 1 ; les zéros dominent la série à toutes les mailles |
| **Secondaire 1** | **B/D. En croissance** | × 1,9 en volume et × 2,25 en jours actifs entre les deux moitiés ; progression trimestrielle monotone 12 % → 43 % de jours actifs. Ce n'est **pas** D. *Naissant* au sens strict (le produit existe dès 2025-01-03), mais son régime récent est bien plus dense que son régime initial |
| **Secondaire 2** | **H. Trop rare — à la maille 15 min uniquement** | 261 transactions sur 48 192 créneaux ; dénominateur MASE 10 × sous le seuil ; 0 pli évaluable à cette maille. Le produit n'est **pas** globalement inévaluable (il remplit les 4 critères de réintégration au jour), mais il l'est à la maille officielle du projet |

**Catégories explicitement écartées :**

- **A. Dense et stable** — exclu : 99,52 % de zéros.
- **E. Changement de régime** — exclu : la croissance est graduelle sur 17 mois, sans
  date charnière ni saut de niveau.
- **F. Batch** — **exclu formellement** : régularité du créneau de pic 0,062 contre un
  seuil de 0,50 ; 50 créneaux de pic distincts sur 130 jours actifs (§10).
- **G. Saisonnier / campagne** — exclu : aucune concentration sur fenêtre isolée ;
  l'« effet mois » est confondu avec la tendance.
- **Dormant / éteint** — **exclu** : silence maximal 45 jours < seuil de 60, toujours
  suivi d'une reprise, et le produit est actif **le dernier jour du développement**.

---

## 17. Plan TESTER proposé (**non exécuté**)

Protocole minimal, conçu pour trancher au moindre coût. Il ne comporte
**délibérément pas de LightGBM 15 min**.

### 1. Maille prioritaire — **le jour**

Seule maille où le dénominateur du MASE est exploitable sur les 4 plis (0,60-0,78) et
où la structure ouvré/week-end est mesurable. **La maille 15 min est écartée du
protocole de test** : y mesurer quoi que ce soit est impossible avec un dénominateur
MASE de 0,011. La maille horaire n'est pas testée non plus (§6, §13) — elle n'apporte
aucune structure que le jour ne capte mieux.

### 2. Baselines nécessaires (par ordre de sévérité)

| # | Baseline | Rôle |
|---|---|---|
| B0 | **Prédicteur zéro** | **Obligatoire.** Piège à MAE : tout modèle qui ne le bat pas sur *déviance de Poisson et biais* est disqualifié |
| B1 | **Moyenne globale** constante | Plancher d'intensité |
| B2 | **Moyenne mobile 4 semaines** (`baseline_de_reference` du projet) | Barre métier officielle |
| B3 | **Moyenne par type de jour** (ouvré / week-end), estimée sur le train | **Candidat sérieux** : encode la seule structure stable de la série |
| B4 | Naïf saisonnier lag_7 | Contrôle du lag_7 |

### 3. Modèle statistique éventuel

**Une seule règle simple, à tester en priorité :** une **intensité Poisson constante par
type de jour**, estimée sur une fenêtre récente (par exemple 90 jours) — soit exactement
B3 avec fenêtre glissante. C'est le modèle le plus complexe que 261 observations
justifient.

**Croston / SBA : à ne tester qu'en second, et sans a priori favorable.** L'énoncé met en
garde à juste titre : la série est intermittente, mais Croston prédit un taux de demande
constant et est **structurellement incapable d'exprimer l'effet ouvré/week-end**, qui est
le seul signal établi ici. Il servira de point de comparaison, pas de favori.

### 4. LightGBM éventuel

**Un seul essai, à la maille jour, et seulement si B3 bat B2** — c'est-à-dire seulement
s'il est d'abord démontré qu'il y a quelque chose à apprendre. Objectif **Poisson**,
`min_data_in_leaf` élevé (≥ 50) vu les 446 jours d'entraînement maximum, aucun réglage
Optuna.

**Ce qu'il ne faut pas faire, et pourquoi :** un LightGBM 15 min sur ce produit
apprendrait 233 événements positifs sur 48 192 lignes, avec des lags journaliers et
hebdomadaires dont l'autocorrélation est nulle (+0,017 et +0,008) — **la structure 15 min
requise par l'énoncé n'a pas été démontrée, elle a été réfutée** (§5, §8).

### 5. Variables réellement justifiées

**Retenues :** `est_weekend` / `jour_ouvre` (le seul effet stable et fort) ; un niveau
récent (moyenne mobile 28 j décalée) pour absorber la croissance ; `lag_1` au jour
(seul lag survivant au retrait du niveau local, à titre exploratoire).

**Écartées :** `lag_96` et `lag_672` (autocorrélation nulle) ; les profils intra-journaliers
fins (instables, r = 0,12-0,64 entre trimestres) ; `jour_du_mois` (non robuste) ;
`mois` (confondu avec la tendance) ; l'encodage cyclique de l'heure (sans objet à la
maille jour).

### 6. Folds juges

Les **4 plis officiels** de `generer_plis()`, inchangés. **Le pli 1 sera commenté à part** :
son entraînement est en régime bas et sa validation en régime haut (× 2,6), il pénalise
mécaniquement toutes les méthodes. Le résultat retenu devra être **cohérent sur les
plis 2, 3 et 4**, et non porté par un seul.

### 7. Métriques

**Décision : MASE au jour** (dénominateur exploitable, 0,60-0,78) **+ déviance de
Poisson + biais + volume total prédit vs réalisé.**
**La MAE sera reportée mais ne décidera de rien** (§13). Le 2025-08-19 (17 tx) sera
systématiquement isolé dans le détail des erreurs.

### 8. Seuil de réussite

Un modèle n'est retenu que si **les trois conditions** sont réunies :

1. **MASE < 1** sur la moyenne des plis 2-4 **et** MASE < 1 sur au moins 3 plis sur 4 ;
2. **déviance de Poisson strictement meilleure que B0 (prédicteur zéro) et que B2** ;
3. **|biais| < 25 %** du volume réalisé sur chaque pli — le gain ne doit pas venir d'une
   prévision quasi nulle.

### 9. Condition d'exclusion

Le produit est proposé au **traitement par règle simple** (ou à l'exclusion du périmètre
ML) si l'une de ces conditions est vérifiée :

- **aucune** méthode n'atteint MASE < 1 sur la moyenne des plis 2-4 ;
- la meilleure méthode ne bat pas **B3** (moyenne par type de jour) de façon cohérente —
  auquel cas **B3 est la réponse**, et un modèle appris serait une décoration ;
- le gain apparent disparaît en retirant le 2025-08-19.

**Dans tous les cas de figure, le résultat sera appliqué à l'identique aux deux
libellés**, et l'un des deux devra être **dédoublonné** avant tout entraînement
multi-produits, pour ne pas compter cette série deux fois.

---

## Tableau final

| Critère | Résultat | Interprétation |
|---|---|---|
| **Identité émission/réception** | **55 008 / 55 008 créneaux identiques, diff. max 0, r = 1,0000000000** | **Doublons exacts.** Une seule série statistique, décision commune |
| **Volume total** | **261 tx** (dév.), 387 (historique complet) | Extrêmement faible |
| **Jours actifs** | **130 / 502 (25,9 %)** | ≥ 90 : critère n°2 du projet rempli |
| **Densité 15 min** | **0,483 %** (99,52 % de zéros) | Quasi vide |
| **Intermittence** | ADI 3,87 j, CV² 0,856 → **lumpy** ; 90,6 % des créneaux actifs = 1 tx | Intermittent, faible intensité |
| **Croissance** | **× 1,9 en volume, × 2,25 en jours actifs** (moitiés) ; 12 % → 43 % de jours actifs (trimestres) | Croissance lente, continue, monotone |
| **Rupture** | **Aucune** ; silence max 45 j < seuil 60 j, toujours suivi de reprise ; actif le 2026-05-17 | Ni rupture, ni dormance, ni extinction |
| **Profil 15 min** | 60/96 créneaux non nuls, top 1 = 5,4 %, **stabilité r = 0,637** (trimestres 0,12-0,48) | **Instable** — bruit d'échantillonnage |
| **Profil 1 h** | Pic 15h (15,3 %), diurne 88,1 %, **stabilité r = 0,731** | Plus lisible, mais rien de neuf |
| **Profil jour** | Médiane 0, moyenne 0,52, var/moy 3,20, max 17 | Surdispersé, dominé par les zéros |
| **Lag_1** | 15 min +0,209 (artefact) ; **jour +0,121**, +0,107 après retrait du niveau local | Seul lag réel — **mais +0,014 vs +0,235 entre moitiés : instable** |
| **Lag_7** | **+0,075** (jour) ; +0,051 après niveau local ; **+0,174 sur l'indicatrice d'activité** | Effet calendaire ouvré/WE, pas une mémoire à 7 jours |
| **Lag_96** | **+0,017** | **Nul** — aucune mémoire journalière à 15 min |
| **Lag_672** | **+0,008** | **Nul** — aucune mémoire hebdomadaire à 15 min |
| **Structure calendaire** | **Ouvré/WE × 4,8 (p = 5,7 × 10⁻⁹)** ; heure (p ≈ 6 × 10⁻³³) ; jour du mois non robuste ; mois confondu avec la tendance | Réelle et significative, **mais ne change pas la prévision ponctuelle** |
| **Batch** | **Non.** Régularité du créneau de pic **0,062** contre seuil 0,50 ; **50 créneaux de pic distincts** sur 130 jours actifs | La concentration apparente est un artefact de la rareté |
| **Stabilité** | Seul **ouvré/WE** traverse l'historique ; niveau, densité, profil et tous les lags ont changé | Faible |
| **Folds évaluables** | **4/4 non vides**, mais **36-49 tx en validation** ; **0/4 évaluables à 15 min et à l'heure, 4/4 au jour** | Le pli 1 est décalé (train régime bas → valid régime haut, × 2,6) |
| **Maille 15 min** | **Inévaluable** — dén. MASE **0,011** (10 × sous le seuil) | À écarter |
| **Maille 1 h** | **Faible** — dén. MASE **0,040** (3 × sous le seuil) | Aucun apport propre |
| **Maille jour** | **Possible** — dén. MASE **0,776** (0,60-0,78 sur les 4 plis) | **Seule maille mesurable** |
| **Classification** | **C. Intermittent** (principale) + **B/D. En croissance** (secondaire) + **H. inévaluable à 15 min** | **Pas F (batch), pas E (rupture), pas éteint** |

---

## Conclusion

**1. Les deux produits sont-ils réellement des doublons ?**
**Oui, sans nuance.** 55 008 créneaux comparés sur tout l'historique, **0 différent**,
différence maximale 0, corrélation 1,0000000000, écart de volume +0, aucun créneau où
l'un est positif et l'autre nul. Les indicateurs de qualité coïncident également. Une
seule série statistique — `Alimentation Détaillant` — et **une décision commune aux deux
libellés**. L'un des deux devra être dédoublonné avant tout entraînement multi-produits.

**2. Quel est le comportement statistique de la série ?**
Une série **intermittente (lumpy) de très faible intensité, en croissance lente et
continue**. 261 transactions sur 502 jours, 130 jours actifs, 2,0 tx par jour actif,
90,6 % des créneaux actifs valant exactement 1. Ni batch, ni dormante, ni saisonnière,
ni en rupture.

**3. Est-elle suffisamment dense pour une prévision 15 min ?**
**Non, catégoriquement.** 0,483 % de densité, 99,52 % de zéros, un profil intra-journalier
instable (r = 0,64 entre moitiés, 0,12-0,48 entre trimestres), des autocorrélations
journalière et hebdomadaire **nulles** (+0,017 et +0,008), et surtout un **dénominateur
de MASE de 0,011 — dix fois sous le seuil d'instabilité de la configuration**. À cette
maille le produit n'est pas seulement difficile à prédire : **il est impossible à
mesurer.**

**4. Une maille horaire apporte-t-elle quelque chose ?**
**Marginalement, et pas assez.** Elle stabilise le profil (0,637 → 0,731) et divise les
zéros par… rien du tout de décisif (99,52 % → 98,35 %). Elle **ne fait apparaître aucune
structure absente à 15 min** — c'est la même bande diurne, mieux estimée. Son
dénominateur MASE (0,040) reste **instable**. Conformément à l'avertissement de l'énoncé,
la baisse des zéros ne suffit pas : la maille horaire est rejetée.

**5. Le jour possède-t-il une structure prédictive ?**
**Une seule, mais elle est solide : l'opposition ouvré / week-end** (× 4,8 en moyenne,
× 4,4 en fréquence, p = 5,7 × 10⁻⁹). C'est la seule relation qui traverse tout
l'historique intacte. En revanche la maille jour **n'a pas de structure de niveau** :
médiane 0, variance/moyenne 3,20, 74 % de jours nuls. On peut y prédire *quand il ne se
passera rien*, pas *combien il se passera*.

**6. Quel(s) lag(s) semblent réellement informatifs ?**
**Un seul candidat : `lag_1` à la maille jour** (+0,121, et +0,107 après retrait du
niveau local — il n'est donc pas produit par la tendance). Le `lag_7` (+0,075) n'est pas
une mémoire hebdomadaire : c'est l'effet ouvré/week-end vu de biais, ce que confirme sa
valeur bien plus élevée sur l'indicatrice d'activité (+0,174) que sur les volumes. Les
`lag_96` et `lag_672` sont **nuls**. Le `lag_1` à 15 min (+0,209) est un **artefact** :
il traduit seulement que les 2 transactions d'un jour actif tombent dans des créneaux
voisins.

**7. Ces lags sont-ils stables dans le temps ?**
**Non — aucun.** Le `lag_1` au jour vaut **+0,014 sur la première moitié** de
l'historique et **+0,235 sur la seconde** ; les `lag_14` et `lag_28` changent de signe.
Une relation absente de la moitié de l'historique et présente sur l'autre, sur 261
événements, n'est pas établie.

**8. Y a-t-il une rupture ou une croissance ?**
**Croissance, pas rupture.** × 1,9 en volume et × 2,25 en jours actifs entre les deux
moitiés, avec une progression trimestrielle monotone (12 % → 43 % de jours actifs) et
aucune date charnière. Le plus long silence (45 jours) est sous le seuil de 60 jours et
**suivi d'une reprise** — la vérification exigée par l'énoncé a été faite, et **la règle
d'extinction ne s'applique pas** : le produit est actif le dernier jour du développement.

**9. Les folds permettent-ils une évaluation fiable ?**
**Au jour, oui — c'est le fait notable de ce produit** : **4 plis actifs sur 4**, avec un
dénominateur MASE exploitable sur chacun (0,60 / 0,69 / 0,76 / 0,76). C'est ce qui le
sépare du groupe G des inévaluables. **À 15 min et à l'heure, aucun pli n'est évaluable.**
Deux réserves persistent au jour : les volumes de validation sont minuscules (36-49 tx),
et le **pli 1 est structurellement défavorable** (train en régime bas, validation en
régime haut, × 2,6).

**10. Quelle est la catégorie principale ?**
**C. Intermittent**, avec **B/D. En croissance** en catégorie secondaire, et **H.
inévaluable restreint à la maille 15 min**. Le produit **remplit les quatre critères de
réintégration du projet** (4/4 plis, 130 ≥ 90 jours actifs, MASE exploitable au jour,
17 mois consécutifs actifs) — **à condition que la maille servie soit le jour.**

**11. Quelle est la maille la plus prometteuse ?**
**Le jour**, sans concurrence : c'est la seule des trois où la métrique principale du
projet est exploitable. 15 min : **inévaluable**. Heure : **faible**.

**12. Quelle expérience minimale faut-il faire ensuite ?**
Comparer, **à la maille jour et sur les 4 plis officiels**, une **moyenne par type de
jour (ouvré / week-end) sur fenêtre récente** contre le **prédicteur zéro**, la
**moyenne mobile 4 semaines** et le **naïf lag_7** — jugés sur **MASE + déviance de
Poisson + biais**, jamais sur la MAE seule. Si cette règle simple ne bat pas la barre
métier, aucun modèle appris ne se justifiera.

**13. Quels modèles ou expériences faut-il explicitement NE PAS faire ?**

- **Pas de LightGBM à 15 min** : la structure 15 min n'a pas été démontrée, elle a été
  réfutée (profil instable, lag_96 et lag_672 nuls), et le résultat serait **non
  mesurable** (dénominateur MASE 10 × sous le seuil).
- **Pas de LightGBM ni de XGBoost à l'heure**, pour la même raison de mesurabilité.
- **Pas d'Optuna** : régler des hyperparamètres sur 36-49 événements de validation, c'est
  s'ajuster au bruit.
- **Pas de Croston par réflexe** : la série est sparse, mais Croston ne sait pas exprimer
  l'effet ouvré/week-end, le seul signal établi. Il ne peut être qu'un point de
  comparaison tardif.
- **Pas de comparaison fondée sur la MAE** : le prédicteur zéro y bat la moyenne aux
  trois mailles (× 2,0 / × 2,0 / × 1,5) tout en prédisant 0 sur 261 transactions.
- **Pas d'évaluation séparée des deux libellés** : ce sont la même série ; tout écart
  mesuré entre eux serait du bruit.
- **Pas de LightGBM du tout** tant que la règle simple (moyenne par type de jour) n'a pas
  démontré qu'il y avait quelque chose à apprendre.

---

**COMPRENDRE → ANALYSER terminé**
**→ protocole TESTER proposé**

---

### Contrôles finaux

| Contrôle | État |
|---|---|
| Aucun fichier officiel modifié | ✅ seul `reports/analyse_alimentation_detaillant.md` a été créé |
| `config.yaml` inchangé | ✅ lu uniquement, via `load_config()` |
| Folds inchangés | ✅ `generer_plis()` appelé sans modification ni surcharge |
| `charger_test()` jamais appelé | ✅ tout passe par `decouper_developpement()` |
| Test scellé jamais utilisé | ✅ analyse arrêtée au 2026-05-17 |
| Aucun modèle entraîné | ✅ ni LightGBM, ni XGBoost, ni aucun autre |
| Aucun Optuna | ✅ |
| Variables officielles inchangées | ✅ inspection statique seule (§14) |
| Scripts d'analyse hors du code officiel | ✅ répertoire scratchpad temporaire de session |
