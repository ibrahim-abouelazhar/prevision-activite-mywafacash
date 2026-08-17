# Analyse ciblée — « Retrait Détaillant émission » / « Retrait Détaillant réception »

**Phase COMPRENDRE → ANALYSER uniquement. Aucune décision finale n'est prise ici.**

Aucun modèle n'a été entraîné (ni LightGBM, ni XGBoost), Optuna n'a pas été lancé,
`config.yaml` n'a pas été touché, les variables, les plis et le modèle officiels sont
inchangés. `charger_test()` n'est appelé nulle part : toute l'analyse s'arrête au
**2026-05-17**, dernier jour de développement. Le travail a été mené par trois scripts
temporaires hors du code officiel (répertoire scratchpad de session), qui n'écrivent que
ce rapport.

**Libellés exacts dans le panel :** `Retrait Détaillant émission` et
`Retrait Détaillant réception`.

> **Attention à l'homonyme.** Le panel contient aussi un produit `retrait`
> (2 172 623 transactions), qui est un **produit distinct** — le retrait client, l'un des
> gros volumes du panel — et ne fait **pas** partie de cette analyse. Ne pas confondre :
> les deux séries traitées ici totalisent 184 transactions sur tout l'historique.

Convention rappelée : dans le panel, `slot` est indexé **1 à 96**, l'heure vaut donc
`(slot − 1) // 4`.

---

## 1. Objectif

Déterminer le comportement statistique du produit *Retrait Détaillant*, à quelle maille
(15 min, 1 h, jour) il possède éventuellement une structure prévisible, et si les quatre
plis officiels permettent une évaluation honnête. Aucune maille ni méthode n'est
définitivement retenue ici.

---

## 2. Vérification de l'identité émission / réception

Appariement strict sur `(date, slot)`, sans tolérance.

| Mesure | Historique complet | Développement seul |
|---|---|---|
| Lignes appariées | 55 008 (`both`), 0 `left_only`, 0 `right_only` | 48 192 |
| Créneaux comparés | **55 008** | **48 192** |
| **Valeurs identiques** | **55 008 — 100,000000 %** | **48 192 — 100,000000 %** |
| **Valeurs différentes** | **0** | **0** |
| **Différence maximale** | **0** | **0** |
| Différence absolue moyenne | 0,000000 | 0,000000 |
| **Corrélation de Pearson** | **1,0000000000** | **1,0000000000** |
| Volume total | 184 / 184 — **écart +0** | 134 / 134 — **écart +0** |
| **émission > 0 et réception = 0** | **0** | **0** |
| **réception > 0 et émission = 0** | **0** | **0** |
| Les deux > 0 | 171 | 124 |
| Les deux > 0 mais de volumes différents | **0** | **0** |
| Les deux = 0 | 54 837 | 48 068 |
| Valeurs `NA` (créneau masqué) | 0 / 0 | 0 / 0 |
| `dans_perimetre` identique | oui | oui |
| `donnee_suspecte` identique | oui | oui |

La vérification n'a **pas** été présumée à partir des autres produits : elle a été
refaite intégralement, créneau par créneau, sur les 55 008 créneaux de l'historique. Le
résultat est celui d'une identité bit à bit, et non d'une simple corrélation élevée —
distinction importante, car c'est précisément la nuance qui avait fait tomber
l'hypothèse « jumeaux » sur les deux *Confrère*
([reports/analyse_paiement_commercant_confrere_emission.md](reports/analyse_paiement_commercant_confrere_emission.md)).
Il n'existe ici aucun créneau où l'une des deux séries bouge sans l'autre, et même les
indicateurs de qualité coïncident.

> **Les deux séries sont des copies exactes l'une de l'autre, au créneau de 15 minutes,
> sur la totalité de l'historique.** Ce sont les deux faces comptables d'une même
> opération, comme les deux *Alimentation Détaillant*, les deux *Micro Paiement* et les
> deux *Paiement Commerçant*.

**Identifiant statistique unique retenu pour la suite : `Retrait Détaillant`.**
Toute la suite de ce rapport porte sur cette série unique. Conséquence directe : le
produit ne compte qu'**une seule fois** dans le volume du panel, pas deux — les 184
transactions affichées en double sont 184 transactions réelles, pas 368.

---

## 3. Diagnostic général

Sur le développement (2025-01-01 → 2026-05-17, 502 jours, 48 192 créneaux de 15 min).

| Mesure | Valeur |
|---|---:|
| Volume total | **134 transactions** |
| Première transaction | 2025-02-17 11:00 |
| Dernière transaction | 2026-05-12 22:30 |
| Jours observés | 502 |
| Jours actifs | **85** |
| % de jours actifs | **16,93 %** |
| Créneaux 15 min actifs | **124** |
| Densité 15 min | **0,2573 %** |
| % de zéros (15 min) | **99,7427 %** |
| Moyenne | 0,002781 |
| Médiane | 0 |
| Maximum | **2** |
| Quantile 99 % | 0 |
| Quantile 99,9 % | 1 |
| Quantile 99,99 % | 2 |
| Variance | 0,003188 |
| Variance / moyenne | 1,1465 |
| Moyenne conditionnelle `y > 0` | **1,0806** |
| Médiane conditionnelle `y > 0` | **1** |

Distribution complète des créneaux non nuls : **114 créneaux à 1, 10 créneaux à 2**.
Il n'existe aucun créneau à 3 ou plus sur 502 jours.

**Lecture.** Le produit ne connaît pas d'événement de taille : l'unité d'observation
est la transaction isolée. Le rapport variance/moyenne de 1,15 est celui d'un processus
de Poisson quasi pur — c'est-à-dire du **bruit de comptage sans surdispersion**, la
signature d'arrivées indépendantes, pas d'un mécanisme structuré. Un ratio proche de 1
est ici une information négative : il indique qu'il n'y a rien à modéliser au-delà d'un
taux moyen.

Le produit est **intermittent et de très faible intensité**, avec un **changement de
régime** documenté au § 6. Il n'est ni dense, ni lumpy (les tailles ne varient pas :
elles valent 1, parfois 2), ni batch (§ 11), ni dormant au sens strict (aucun silence de
plus de 52 jours).

---

## 4. Intermittence

| Mesure | 15 min | Jour |
|---|---:|---:|
| Observations | 48 192 | 502 |
| Événements (périodes non nulles) | 124 | 85 |
| **ADI** (intervalle moyen entre événements) | **350,81** créneaux | **5,35** jours |
| **CV²** (des valeurs non nulles) | **0,0640** | **0,5209** |
| Longueur moyenne des séquences de zéros | 400,6 créneaux | 7,0 jours |
| Longueur maximale des séquences de zéros | **4 960 créneaux (51,7 jours)** | **51 jours** |
| Transactions par jour actif | 1,576 | — |
| Transactions par créneau actif | 1,081 | — |

Dans la classification de Syntetos–Boylan (seuils usuels ADI = 1,32 ; CV² = 0,49), la
série est très largement **« intermittente »** à 15 min (ADI = 351 ≫ 1,32, CV² = 0,064
< 0,49) et **« erratique/lumpy » de justesse** au jour (CV² = 0,52, à peine au-dessus du
seuil — porté par une poignée de journées à 6-7 transactions).

Cette classification n'est **pas** un simple effet de la finesse de la maille, et c'est
le point que la consigne demandait de vérifier : à la maille **jour**, où la densité
remonte à 16,93 %, l'intermittence reste massive (ADI = 5,35 jours, 51 jours de silence
consécutifs maximum). L'intermittence est donc une **propriété du produit**, pas un
artefact du découpage en créneaux de 15 minutes.

**Nature des zéros.** Ils ne sont pas aléatoires au sens strict, mais leur structure est
faible et de deux ordres seulement :

- **Concentration horaire réelle** : les 134 transactions occupent 15 heures distinctes
  sur 24, avec un écart-type de 4,0 heures autour d'une moyenne de 14 h 20. Les heures
  creuses (1 h–8 h) sont vides, ce qui reflète simplement les horaires d'agence.
- **Concentration sur les jours ouvrés** : 118 transactions sur 358 jours ouvrés contre
  16 sur 144 jours de week-end (§ 10).
- **Effet de régime** : le silence maximal de 51 jours appartient entièrement à
  l'ancien régime (avant novembre 2025) et ne se reproduit pas ensuite (§ 6).

Les zéros ne sont **pas** liés à un calendrier fin (jour du mois, début/fin de mois : § 10),
ni à une dormance au sens du produit *Confrère émission* — il n'y a pas ici d'arrêt
prolongé suivi d'une relance.

---

## 5. Évolution du niveau — croissance ou changement de régime

### Volume mensuel

| Mois | Volume | Jours actifs | Mois | Volume | Jours actifs |
|---|---:|---:|---|---:|---:|
| 2025-01 | 0 | 0 | 2025-10 | 3 | 2 |
| 2025-02 | 6 | 4 | **2025-11** | **16** | **12** |
| 2025-03 | 3 | 3 | 2025-12 | 20 | 11 |
| 2025-04 | 2 | 2 | 2026-01 | 16 | 11 |
| 2025-05 | 6 | 4 | 2026-02 | 16 | 10 |
| 2025-06 | **0** | 0 | 2026-03 | 10 | 8 |
| 2025-07 | 6 | 3 | 2026-04 | 6 | 4 |
| 2025-08 | 5 | 3 | 2026-05 (17 j) | 19 | 8 |
| 2025-09 | **0** | 0 | | | |

### Trimestres

| Trimestre | Volume | Jours actifs | Densité 15 min |
|---|---:|---:|---:|
| 2025Q1 | 9 | 7 / 90 | 0,1042 % |
| 2025Q2 | 8 | 6 / 91 | 0,0916 % |
| 2025Q3 | 11 | 6 / 92 | 0,1245 % |
| **2025Q4** | **39** | **25 / 92** | **0,4076 %** |
| 2026Q1 | 42 | 29 / 90 | 0,4398 % |
| 2026Q2 (partiel) | 25 | 12 / 47 | 0,4876 % |

### Première moitié / deuxième moitié

| | Période | Volume | Créneaux actifs |
|---|---|---:|---:|
| 1re moitié | 2025-01-01 → 2025-09-08 | **28** | 28 |
| 2e moitié | 2025-09-09 → 2026-05-17 | **106** | 96 |

### Avant / après la rupture

| | Jours | Volume | Jours actifs | Densité 15 min | Volume / jour |
|---|---:|---:|---:|---:|---:|
| Avant 2025-11-01 | 304 | 31 | 21 (6,9 %) | 0,1062 % | 0,102 |
| **Depuis 2025-11-01** | 198 | **103** | **64 (32,3 %)** | **0,4893 %** | **0,520 |

**Lecture.** Il y a une **rupture de niveau nette au 1er novembre 2025** : le volume par
jour est multiplié par **5,1**, la proportion de jours actifs par **4,7**. Ce n'est pas
une croissance progressive — les trois premiers trimestres sont plats autour de 0,10 %
de densité, puis les trois derniers sont plats autour de 0,44 %. La transition est
franche et se lit sur une frontière de mois.

Deux mois complets sans aucune transaction existent (**juin 2025** et **septembre
2025**), ainsi qu'un silence maximal de **51 jours**. Conformément à la consigne, une
reprise ultérieure a été explicitement recherchée : **elle existe dans les deux cas**,
et le produit ne s'éteint jamais. Le critère « silence > 60 jours = produit éteint » ne
s'applique donc pas — d'ailleurs le silence maximal reste sous ce seuil. Ces silences
appartiennent tous à l'**ancien** régime : depuis novembre 2025, le produit ne connaît
plus de trou de plus de quelques jours.

Il ne s'agit pas non plus d'une campagne : le nouveau régime dure depuis 6,5 mois et ne
retombe pas. La baisse d'avril 2026 (6 transactions) est suivie d'un rebond en mai
(19 transactions sur 17 jours seulement, soit le mois le plus dense de l'historique) —
c'est du bruit d'échantillonnage sur de très petits nombres, pas un déclin.

**Conclusion : changement de régime en novembre 2025, sans retour, sur un produit qui
reste malgré tout d'intensité très faible.** Même après multiplication par 5, le produit
plafonne à 0,52 transaction par jour.

---

## 6. Analyse à la maille 15 min

| Mesure | Valeur |
|---|---:|
| Densité | **0,2573 %** |
| % de zéros | 99,7427 % |
| Créneaux actifs | 124 sur 48 192 |
| Slots distincts touchés | **50 sur 96** |
| Part du volume dans le slot n° 1 | **6,0 %** |
| Part du volume dans le top 3 | **15,7 %** |
| Part du volume dans le top 5 | **23,1 %** |

Les cinq créneaux les plus chargés de tout l'historique :

| Slot | Heure | Volume total | Nombre de jours concernés |
|---:|---|---:|---:|
| 65 | 16 h 00 | 8 | 7 |
| 59 | 14 h 30 | 7 | 7 |
| 50 | 12 h 15 | 6 | 5 |
| 64 | 15 h 45 | 5 | 4 |
| 60 | 14 h 45 | 5 | 4 |

**Profil intra-journalier.** Le volume se répartit sur 15 heures distinctes, avec un
maximum diffus l'après-midi (16 h : 19 transactions, 14 h : 16, 15 h : 15, 12 h : 14).
Aucun créneau ne dépasse **8 transactions cumulées sur 502 jours**, soit une chance sur
63 d'être actif un jour donné. Le créneau dominant n'apparaît que sur **7 jours actifs
sur 85 (8,2 %)**.

**Stabilité du profil.** Comparaison ancien / nouveau régime :

| Mesure | Valeur |
|---|---:|
| Corrélation des profils horaires (avant / depuis 2025-11-01) | 0,690 |
| Slots actifs avant / depuis | 20 / 47 |
| Intersection | 17 |
| **Jaccard des slots actifs** | **0,340** |
| Jaccard (1re moitié / 2e moitié) | 0,320 |
| Corrélation profils horaires (moitiés) | 0,682 |

> **Réponse à la question centrale de l'étape 5 : non.** Il n'existe pas de structure
> intra-journalière stable justifiant une prévision à 15 minutes. La corrélation de 0,69
> entre profils horaires est calculée sur 31 puis 103 transactions — elle n'est pas
> distinguable de ce qu'on obtiendrait en tirant au hasard dans les heures d'ouverture,
> et le Jaccard de 0,34 sur les créneaux confirme que **deux tiers des créneaux actifs
> d'une période ne le sont pas dans l'autre**. Le créneau change à chaque fois.

La concentration observée n'est d'ailleurs pas forte : le premier créneau ne pèse que
6 % du volume, contre plus de 90 % pour un vrai batch. Comme demandé, la concentration
n'a donc été retenue comme preuve de batch dans aucun sens ici (§ 11).

---

## 7. Analyse à la maille 1 heure

| Mesure | Valeur |
|---|---:|
| Observations | 12 048 |
| Périodes actives | **117** |
| Densité | **0,9711 %** |
| % de zéros | 99,0289 % |
| Moyenne | 0,01112 |
| Maximum | **4** |
| Moyenne conditionnelle | 1,145 |

Profil horaire (heures non vides) : 16 h → 19 ; 14 h → 16 ; 15 h → 15 ; 12 h → 14 ;
10 h → 10 ; 18 h → 9 ; 11 h et 9 h et 17 h → 8 ; 13 h et 21 h → 7 ; 22 h → 4 ;
0 h et 20 h → 3.

**Comparaison 15 min → 1 h.** L'agrégation fait passer la densité de 0,26 % à 0,97 %
(×3,8) et divise le nombre de zéros par presque 4. C'est arithmétiquement inévitable et
ne prouve rien — exactement le piège signalé par la consigne. Ce qu'il faut regarder,
c'est si une **structure** apparaît, et la réponse est non :

- le maximum passe de 2 à 4, donc aucune concentration ne se révèle ;
- la moyenne conditionnelle reste de 1,15 : agréger quatre créneaux ne fait presque
  jamais tomber deux transactions dans la même heure (117 heures actives pour 124
  créneaux actifs — seulement **7 fusions** sur tout l'historique) ;
- l'autocorrélation `lag_1` horaire monte à +0,119, mais sur **16 paires** seulement
  (§ 8), et ces 7 fusions en sont mécaniquement la cause.

> **Réponse à la question de l'étape 6 : non.** L'agrégation horaire ne fait apparaître
> aucune structure prédictive absente à 15 min. Elle ne fait que déplacer le même nuage
> de 124 événements isolés dans 12 048 cases au lieu de 48 192.

---

## 8. Analyse à la maille jour

| Mesure | Valeur |
|---|---:|
| Jours | 502 |
| Jours actifs | **85 (16,93 %)** |
| Moyenne | 0,2669 |
| Médiane | 0 |
| Variance | 0,5673 |
| Maximum | **7** |
| Moyenne conditionnelle (jour actif) | 1,576 |

Distribution des volumes journaliers : **417 jours à 0**, 57 à 1, 18 à 2, 6 à 3,
1 à 4, 2 à 6, 1 à 7.

C'est la seule maille où la série devient lisible à l'œil : 85 points non nuls, une
majorité à 1, et quatre journées « fortes » (4, 6, 6, 7) dont la plus haute est le
2026-05-04. Mais un jour actif ne porte en moyenne que 1,58 transaction, et 67 % des
jours actifs n'en portent qu'une seule.

> **Réponse à la question de l'étape 7 : partiellement, et faiblement.** La maille jour
> présente la seule structure reproductible du produit — l'effet ouvré / week-end (§ 10)
> — mais son pouvoir explicatif se limite à faire passer une probabilité d'activité de
> 8 % à 20 %. Aucune structure de niveau n'est prévisible : conditionnellement à
> l'activité, la valeur est 1 dans deux cas sur trois.

---

## 9. Autocorrélations

### Maille 15 min (n = 48 192, 124 événements)

| Lag | r | n | Paires où `y(t) > 0` **et** `y(t−L) > 0` |
|---|---:|---:|---:|
| lag_1 | +0,0301 | 48 191 | **5** |
| lag_4 | +0,0171 | 48 188 | **3** |
| lag_96 | +0,0041 | 48 096 | **1** |
| lag_672 | −0,0024 | 47 520 | **0** |

### Maille 1 heure (n = 12 048, 117 événements)

| Lag | r | n | Paires co-actives |
|---|---:|---:|---:|
| lag_1 | +0,1189 | 12 047 | **16** |
| lag_4 | +0,0319 | 12 044 | **5** |
| lag_24 | +0,0145 | 12 024 | **4** |
| lag_168 | +0,0146 | 11 880 | **2** |

### Maille jour (n = 502, 85 événements)

| Lag | r | n | Paires co-actives |
|---|---:|---:|---:|
| lag_1 | +0,1097 | 501 | 26 |
| lag_7 | +0,0151 | 495 | 21 |
| lag_14 | +0,0770 | 488 | 24 |
| lag_28 | **+0,1434** | 474 | 25 |

**La colonne « paires co-actives » est la colonne décisive.** Une corrélation calculée
sur 48 191 lignes dont **une seule** possède les deux termes non nuls (`lag_96`) n'est
pas une mesure de dépendance temporelle : c'est une mesure de la co-occurrence des
zéros, qui vaut mécaniquement ≈ 0 dès que la série est creuse. Les valeurs de `lag_96` et
`lag_672` à 15 min sont donc **indéfinies en pratique** et ne doivent pas être lues comme
« faibles mais positives » — il n'y a littéralement pas de données pour les estimer.

**Stabilité temporelle des lags (maille jour), par régime :**

| Lag | Avant 2025-11-01 (n = 304) | Depuis 2025-11-01 (n = 198) | Global |
|---|---:|---:|---:|
| lag_1 | **+0,190** | **+0,001** | +0,110 |
| lag_7 | −0,043 | −0,066 | +0,015 |
| lag_14 | +0,000 | +0,001 | +0,077 |
| lag_28 | −0,044 | **+0,117** | **+0,143** |

C'est le résultat le plus important de cette section, et il illustre exactement le faux
signal contre lequel la consigne mettait en garde :

- **`lag_28` (+0,143 en global) est un artefact de la rupture de niveau.** Il vaut −0,04
  dans l'ancien régime et +0,12 dans le nouveau. Aucun de ces deux chiffres ne ressemble
  au global : la corrélation globale ne mesure pas une périodicité mensuelle, elle
  mesure le fait que les valeurs élevées sont toutes après novembre 2025 et les valeurs
  nulles toutes avant. Retirer le niveau local détruit le signal.
- **`lag_1` (+0,110 en global) est un artefact de l'ancien régime.** Il vaut +0,190 avant
  et **+0,001 après** — c'est-à-dire qu'il a totalement disparu précisément dans la
  période qui ressemble à la production. Les 26 paires co-actives ne suffisent de toute
  façon pas à le distinguer de zéro.
- **`lag_7` est nul, voire négatif, dans les deux régimes.** Il n'existe aucune
  périodicité hebdomadaire de niveau. La question posée par la consigne (« si `lag_7`
  semble important, reste-t-il important après retrait du jour de semaine ? ») est sans
  objet : `lag_7` n'est important à aucun stade.

> **Aucun lag n'est informatif à aucune maille.** Les deux seules valeurs qui dépassent
> 0,10 en global (`lag_1` et `lag_28` au jour) sont l'une et l'autre détruites par le
> découpage en régimes, ce qui est la définition même d'un faux signal dû à la rupture.

---

## 10. Structure calendaire

### Jour de semaine (maille jour)

| Jour | Volume | Jours | Jours actifs | Taux d'activité |
|---|---:|---:|---:|---:|
| Lundi | 33 | 71 | 18 | 25,4 % |
| Mardi | 22 | 71 | 16 | 22,5 % |
| Mercredi | 27 | 72 | 18 | 25,0 % |
| Jeudi | 18 | 72 | 11 | 15,3 % |
| Vendredi | 18 | 72 | 10 | 13,9 % |
| Samedi | 7 | 72 | 7 | 9,7 % |
| Dimanche | 9 | 72 | 5 | 6,9 % |

Test du χ² sur les jours actifs : **χ² = 14,02, p = 0,029**.

### Ouvré / week-end

| | Volume | Jours | Jours actifs | Taux d'activité |
|---|---:|---:|---:|---:|
| Ouvré | **118** | 358 | 73 | **20,4 %** |
| Week-end | **16** | 144 | 12 | **8,3 %** |

Test exact de Fisher : **p = 0,00092**.

### Jour du mois, début et fin de mois

| | Volume | Jours | Jours actifs | Taux d'activité |
|---|---:|---:|---:|---:|
| Début de mois (jours 1-5) | 35 | 85 | 17 | 20,0 % |
| Reste | 99 | 417 | 68 | 16,3 % |
| Fin de mois (jours ≥ 26) | 16 | 85 | 10 | 11,8 % |
| Reste | 118 | 417 | 75 | 18,0 % |

La répartition sur les 31 jours du mois est plate et sans pic reproductible (le maximum,
10 jours actifs, tombe sur le 18 du mois — sans interprétation possible).

**Lecture.** Une seule structure calendaire survit à l'examen : l'opposition
**ouvré / week-end**, avec une amplitude réelle (×2,5 sur le taux d'activité), un
effectif suffisant (358 contre 144 jours) et une significativité solide (p = 0,0009).
Elle est cohérente avec un produit d'agence.

Le χ² par jour de semaine (p = 0,029) est en revanche à manier avec prudence : il est
presque entièrement porté par le contraste ouvré/week-end déjà mesuré, et le gradient
résiduel à l'intérieur des jours ouvrés (lundi 25,4 % → vendredi 13,9 %) repose sur 10 à
18 jours actifs par modalité. Rien ne garantit sa reproductibilité.

Conformément à la consigne, il faut distinguer les deux plans : **la significativité
statistique de l'effet ouvré est acquise ; sa capacité prédictive hors échantillon ne
l'est pas.** Prédire « ouvré → 0,33 transaction, week-end → 0,11 » reste, dans les deux
cas, une prédiction arrondie à zéro pour toute décision opérationnelle.

---

## 11. Recherche de batch

| Critère de batch | Observation | Verdict |
|---|---|---|
| Heure fixe | 15 heures distinctes touchées, écart-type 4,0 h | **Non** |
| Créneau fixe | 50 slots distincts sur 96 | **Non** |
| Créneau dominant régulier | Slot 65 présent sur 7 jours actifs / 85 (**8,2 %**) | **Non** |
| Jour fixe | Aucun ; répartition plate sur le jour du mois | **Non** |
| Périodicité hebdomadaire | `lag_7` ≈ 0 dans les deux régimes | **Non** |
| Périodicité mensuelle | `lag_28` détruit par le découpage en régimes | **Non** |
| Concentration extrême | Top 1 = 6,0 % du volume ; top 5 = 23,1 % | **Non** |
| Répétition du phénomène | 59 des 85 jours actifs ne touchent **qu'un seul créneau**, jamais le même | **Non** |

Comparaison avec les batchs déjà identifiés dans le projet :

| | *Virement reçu* | *Extourne* | **Retrait Détaillant** |
|---|---|---|---|
| Créneau dominant | fixe et répété | fixe et répété | **change à chaque fois** |
| Part du top 1 | très élevée | très élevée | **6 %** |
| Déclencheur identifiable | paie mensuelle / jour ouvré | opération comptable | **aucun** |
| Taille des événements | groupée | groupée | **1, parfois 2** |

> **Ce n'est pas un batch.** C'est précisément le cas contre lequel la consigne mettait
> en garde : un produit qui fait peu de transactions par jour n'est pas pour autant un
> batch. Un batch se reconnaît à la **répétition d'un créneau**, pas à la rareté. Ici, 59
> jours actifs sur 85 ne contiennent qu'une seule transaction, et cette transaction
> tombe à un endroit différent chaque fois. C'est un produit **sparse**, pas un produit
> groupé.

---

## 12. Stabilité temporelle

| Mesure | Avant 2025-11-01 | Depuis 2025-11-01 | Stable ? |
|---|---:|---:|---|
| Volume / jour | 0,102 | **0,520** | **Non — ×5,1** |
| % jours actifs | 6,9 % | **32,3 %** | **Non — ×4,7** |
| Densité 15 min | 0,1062 % | **0,4893 %** | **Non — ×4,6** |
| Slots actifs distincts | 20 | 47 | Non |
| Corrélation des profils horaires | 0,690 | | Faible |
| Jaccard des slots actifs | 0,340 | | **Non** |
| `lag_1` (jour) | +0,190 | +0,001 | **Non — signal disparu** |
| `lag_28` (jour) | −0,044 | +0,117 | **Non — signe inversé** |
| Effet ouvré / week-end | présent | présent | **Oui** (seule constante) |

> **Réponse à la question de l'étape 11 : non, sauf pour l'effet ouvré.** Le niveau, la
> densité, la localisation intra-journalière et les autocorrélations changent tous entre
> l'ancien et le nouveau régime. La seule relation observée dans l'ancien historique qui
> existe encore dans la période récente est l'opposition ouvré / week-end.
>
> **Quand et comment.** La bascule est datée du **1er novembre 2025** et prend la forme
> d'un changement d'intensité (×5) sans changement de nature : les transactions restent
> unitaires, dispersées et sans créneau privilégié. Le produit n'est pas devenu un autre
> produit — il est devenu cinq fois plus fréquent, ce qui, partant de 0,10 transaction
> par jour, le laisse à 0,52.

---

## 13. Analyse des 4 plis officiels

Plis obtenus par `generer_plis()`, **sans aucune modification**.

| Pli | Entraînement | Vol. train | Jours actifs train | Créneaux actifs train | Densité train | Validation | Vol. val | Jours actifs val | Créneaux actifs val | Densité val |
|---:|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| 1 | 2025-01-01 → 2025-10-05 | **28** | 19 | 28 | 0,105 % | 2025-10-06 → 2025-11-30 | **19** | 14 | 18 | 0,335 % |
| 2 | 2025-01-01 → 2025-11-30 | **47** | 33 | 46 | 0,144 % | 2025-12-01 → 2026-01-25 | **34** | 20 | 31 | 0,577 % |
| 3 | 2025-01-01 → 2026-01-25 | **81** | 53 | 77 | 0,206 % | 2026-01-26 → 2026-03-22 | **25** | 17 | 22 | 0,409 % |
| 4 | 2025-01-01 → 2026-03-22 | **106** | 70 | 99 | 0,231 % | 2026-03-23 → 2026-05-17 | **28** | 15 | 25 | 0,465 % |

**Diagnostic pli par pli.**

- **Pli 1 — non évaluable.** L'entraînement ne contient que **28 transactions** réparties
  sur 19 jours, toutes issues de l'ancien régime (densité 0,105 %). La validation
  chevauche la rupture de novembre (densité 0,335 %, soit ×3,2). C'est une
  **extrapolation** : le modèle apprend un régime et est jugé sur un autre.
- **Pli 2 — non évaluable, et le pire des quatre.** L'entraînement s'arrête exactement
  au 30 novembre 2025 : il contient donc **un seul mois** du nouveau régime sur onze mois
  d'historique, et le niveau appris est dilué à 0,144 %. La validation est la fenêtre la
  plus dense de tout l'historique (0,577 %, ×4,0). Extrapolation maximale.
- **Pli 3 — partiellement évaluable.** L'entraînement contient trois mois de nouveau
  régime, la validation est en régime homogène. Mais 25 transactions en validation.
- **Pli 4 — le seul homogène.** Entraînement et validation sont tous deux
  majoritairement en nouveau régime, sans rupture entre les deux. Mais l'entraînement ne
  contient toujours que **106 transactions**, et la validation **28**.

> **Réponse à la question de l'étape 12 : non, les quatre plis ne représentent pas le
> même problème de prévision.** Les plis 1 et 2 mesurent la capacité à extrapoler à
> travers une rupture de niveau ; les plis 3 et 4 mesurent la capacité à prévoir à
> l'intérieur du nouveau régime. Moyenner les quatre reviendrait à mélanger deux
> questions différentes — l'erreur explicitement interdite par la consigne.
>
> **Au mieux, seuls les plis 3 et 4 sont interprétables**, et encore : avec 25 et 28
> événements en validation, l'intervalle de confiance de Poisson sur le volume seul est
> d'environ ±10 transactions (±40 %). C'est la même situation que celle rencontrée sur
> *Confrère émission*, où seuls les plis 3 et 4 avaient été jugés évaluables.

---

## 14. Évaluabilité par maille

**MASE officielle** (dénominateur = MAE de la naïve saisonnière calculée sur
l'entraînement du pli : saison 96 à 15 min, 24 à l'heure, 7 au jour).

| Maille | Pli | n val | Événements val | Volume val | Dénominateur naïf | **MASE(prédicteur zéro)** | MASE(naïve saisonnière) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **15 min** | 1 | 5 376 | 18 | 19 | 0,002106 | **1,678** | 3,180 |
| | 2 | 5 376 | 31 | 34 | 0,002878 | **2,198** | 4,395 |
| | 3 | 5 376 | 22 | 25 | 0,004284 | **1,085** | 2,171 |
| | 4 | 5 376 | 25 | 28 | 0,004916 | **1,060** | 2,119 |
| **1 heure** | 1 | 1 344 | 18 | 19 | 0,008123 | **1,740** | 3,114 |
| | 2 | 1 344 | 31 | 34 | 0,011011 | **2,298** | 4,595 |
| | 3 | 1 344 | 20 | 25 | 0,016710 | **1,113** | 2,137 |
| | 4 | 1 344 | 23 | 28 | 0,019101 | **1,091** | 2,181 |
| **Jour** | 1 | 56 | 14 | 19 | 0,199262 | **1,703** | 2,240 |
| | 2 | 56 | 20 | 34 | 0,241590 | **2,513** | 4,139 |
| | 3 | 56 | 17 | 25 | 0,352480 | **1,267** | 1,824 |
| | 4 | 56 | 15 | 28 | 0,389522 | **1,284** | 2,338 |

**Le piège du prédicteur zéro, mesuré.** À 15 min, prédire zéro partout donne une MAE de
**0,0035 à 0,0063** — un chiffre spectaculairement bas qui, lu seul, ferait passer le
modèle pour excellent. C'est exactement l'artefact que la consigne demandait de
contrôler. Les métriques complémentaires le démasquent :

| Pli (15 min) | Volume réel val | MAE(zéro) | **Biais(zéro)** | **Ratio de volume(zéro)** | Couverture des événements |
|---:|---:|---:|---:|---:|---:|
| 1 | 19 | 0,003534 | −0,003534 | **0,00** | **0 / 18** |
| 2 | 34 | 0,006324 | −0,006324 | **0,00** | **0 / 31** |
| 3 | 25 | 0,004650 | −0,004650 | **0,00** | **0 / 25** |
| 4 | 28 | 0,005208 | −0,005208 | **0,00** | **0 / 28** |

Le prédicteur zéro rate **100 % des événements** et **100 % du volume** — il est
inutilisable — mais sa MASE (1,06 à 2,20) est **meilleure que celle de la naïve
saisonnière** (2,12 à 4,60) à toutes les mailles et sur tous les plis. Autrement dit :

> **Sur ce produit, la MASE récompense le modèle qui ne prédit jamais rien.** Un modèle
> qui obtiendrait MASE < 1 devrait battre le prédicteur zéro, ce qui exigerait de placer
> les créneaux actifs presque juste — or il n'existe (§ 6, § 9) aucun signal permettant
> de les localiser. La métrique n'est pas seulement bruitée ici : elle est **orientée à
> l'envers**, et aucune décision ne devrait s'appuyer dessus pour ce produit.

Le fait que MASE(zéro) < 1 aux plis 3 et 4 (1,06 et 1,09 à 15 min, mais 1,085 et 1,060)
signale par ailleurs que la naïve saisonnière du train est du même ordre de grandeur que
le signal lui-même — c'est-à-dire que **le dénominateur mesure du bruit**.

---

## 15. Risque de fuite (leakage)

Audit des variables candidates sur cette série, avec la même méthode que
[reports/audit_feature_engineering.md](reports/audit_feature_engineering.md).

| Variable | Contrôle | Résultat |
|---|---|---|
| `lag_1` | `feature(t) == y(t−1)` sur toute la série, `NA` sur le premier créneau | **Exact** |
| `lag_4` | idem à 4 pas | **Exact** |
| `lag_96` | idem à 96 pas | **Exact** |
| `lag_672` | idem à 672 pas | **Exact** |
| `rolling_mean_96` | `shift(1)` **puis** `rolling(96)` : n'utilise que `t−1 … t−96` | **Exact** |
| Profils calendaires | déduits de `date` et `slot` seuls | **Sans fuite par construction** |

Aucune fuite détectée. Ce résultat est conforme à l'audit global déjà mené sur les
2,56 M lignes du panel, et il est ici sans enjeu réel : le problème de ce produit n'est
pas la qualité des variables, c'est **l'absence de signal à extraire**.

Une réserve doit néanmoins être notée, héritée de l'audit global : le **défaut latent de
l'encodage cyclique** (origine mobile) reste actif en production. Il ne se manifeste pas
dans cette analyse, qui n'entraîne aucun modèle.

Un second point mérite attention si un modèle devait un jour être entraîné sur ce
produit : un profil calendaire estimé **sur l'ensemble du développement** (par exemple
un taux d'activité par créneau) constituerait une fuite, puisqu'il utiliserait
l'ensemble de la fenêtre de validation pour construire la variable. Avec 124 événements
seulement, un tel profil serait presque entièrement déterminé par les créneaux de
validation eux-mêmes. **Tout profil doit être ré-estimé pli par pli sur le seul
entraînement.**

---

## 16. Comparaison des mailles

| Critère | 15 min | 1 h | Jour |
|---|---:|---:|---:|
| Densité | 0,257 % | 0,971 % | 16,93 % |
| % zéros | 99,743 % | 99,029 % | 83,07 % |
| Structure temporelle | aucune | aucune | très faible |
| Profil intra-période | 50 slots / 96, top 1 = 6 % | 15 h / 24, diffus | — |
| Autocorrélation | nulle (1 à 5 paires) | nulle (2 à 16 paires) | faux signaux (`lag_1`, `lag_28`) |
| Structure calendaire | heures d'ouverture | heures d'ouverture | **ouvré / week-end (p = 0,0009)** |
| Stabilité | Jaccard 0,34 | corrélation 0,69 | rupture de niveau ×5 |
| Volume disponible | 124 créneaux actifs | 117 heures actives | 85 jours actifs |
| Plis évaluables | 0 | 0 | **2 (plis 3 et 4), au mieux** |
| MASE(zéro), plis 3-4 | 1,085 / 1,060 | 1,113 / 1,091 | 1,267 / 1,284 |
| **Potentiel prédictif** | **inévaluable** | **inévaluable** | **faible** |

| Maille | Verdict |
|---|---|
| **15 min** | **inévaluable** — 124 événements dans 48 192 cases, aucun lag estimable, MASE orientée à l'envers |
| **1 heure** | **inévaluable** — n'apporte rien que l'arithmétique de l'agrégation |
| **Jour** | **faible** — seule maille où une structure (ouvré/week-end) est mesurable, mais 2 plis exploitables et un maximum à 7 |

---

## 17. Classification

**Catégorie principale : H — Trop rare / inévaluable.**

Preuves : 134 transactions en 502 jours ; densité 15 min de 0,26 % ; maximum de 2 par
créneau ; 0 pli évaluable à 15 min et à l'heure ; MASE(prédicteur zéro) meilleure que
toute baseline informative sur les quatre plis et les trois mailles.

**Catégorie secondaire : E — Changement de régime.**

Preuves : rupture datée du 1er novembre 2025, volume par jour ×5,1, densité ×4,6,
`lag_1` (jour) passant de +0,190 à +0,001 et `lag_28` de −0,044 à +0,117 de part et
d'autre de la bascule. Cette catégorie est secondaire parce que la rupture **aggrave**
l'inévaluabilité (elle invalide les plis 1 et 2) sans changer la nature du produit.

**Catégorie tertiaire : C — Intermittent.** ADI = 351 à 15 min, ADI = 5,35 au jour,
51 jours de silence maximal. Mentionnée pour être exacte, mais elle est moins
discriminante que H : le problème n'est pas que le produit soit intermittent, c'est
qu'il soit **trop peu volumineux pour qu'on puisse mesurer quoi que ce soit**.

**Catégories explicitement écartées :**

- **F — Batch** : écartée au § 11 (créneau dominant présent sur 8,2 % des jours actifs).
- **D — Naissant** : écartée, le produit existe dès février 2025 et son changement est
  une hausse d'intensité, pas un démarrage.
- **G — Saisonnier / campagne** : écartée, le nouveau régime dure 6,5 mois sans
  retombée.
- **A / B — Dense** : sans objet.

Ce classement rejoint celui du groupe G déjà constitué
([reports/decision_g_produits_inevaluables.md](reports/decision_g_produits_inevaluables.md)).

---

## 18. Plan TESTER proposé

**Aucun test n'a été lancé.** Ce qui suit est le protocole minimal proposé, à valider.

Le principe directeur est que **l'analyse ne justifie pas d'investissement de
modélisation sur ce produit**. Le seul test qui se justifie est un test de
**confirmation d'inévaluabilité**, dont l'issue attendue est l'inclusion dans le
groupe H/G. Il doit être peu coûteux et conclusif.

### 1. Maille prioritaire

**Le jour, et uniquement le jour.** C'est la seule maille où un signal a été mesuré
(effet ouvré, p = 0,0009) et la seule où le nombre d'événements par pli (14 à 20) permet
une comparaison même grossière. Les mailles 15 min et 1 h sont écartées du protocole :
elles n'offrent aucune quantité mesurable.

### 2. Baselines

Trois baselines, toutes déterministes et sans entraînement :

| Baseline | Définition | Rôle |
|---|---|---|
| **B0 — zéro** | `ŷ = 0` | Référence basse obligatoire ; c'est elle qu'il faut battre |
| **B1 — moyenne du train** | `ŷ = moyenne(train)`, constante | Teste si le niveau seul suffit |
| **B2 — moyenne ouvré/week-end** | `ŷ = moyenne(train | ouvré)` ou `moyenne(train | week-end)` | Teste la **seule** structure identifiée (§ 10) |

B2 est la seule hypothèse réellement issue de l'analyse. Ses deux paramètres doivent être
estimés **sur le train du pli uniquement** (§ 15).

### 3. Modèle statistique

**Aucun.** En particulier **pas de Croston ni de SBA**, malgré l'ADI élevé : Croston
estime un intervalle inter-arrivées et une taille de demande, or la taille vaut ici 1
dans 92 % des cas (CV² = 0,064) et l'intervalle n'est pas stationnaire — il change d'un
facteur 5 en novembre 2025. Croston appliqué à travers cette rupture produirait un taux
lissé sans signification. Il n'est proposé que si la revue décide d'ignorer le § 12, ce
qui n'est pas recommandé.

### 4. LightGBM

**Non.** Aucune justification : les lags sont nuls ou faux (§ 9), le profil
intra-journalier est instable (Jaccard 0,34), et 106 transactions d'entraînement au pli
le plus riche ne permettent pas d'ajuster un modèle à arbres sans le surajuster
intégralement. Un LightGBM entraîné ici convergerait vers le prédicteur zéro tout en
consommant du budget d'expérimentation — c'est le troisième produit consécutif où le
canal « modèle » est saturé.

### 5. XGBoost et Optuna

**Non**, pour les mêmes raisons, et sans réexamen : il n'y a pas d'hyperparamètre capable
de créer un signal absent des données.

### 6. Plis juges

**Plis 3 et 4 uniquement.** Les plis 1 et 2 sont exclus du jugement car leur
entraînement est en ancien régime et leur validation en nouveau (§ 13) : ils mesurent
une extrapolation, pas une prévision. Ils peuvent être calculés **à titre indicatif** et
rapportés séparément, mais **jamais moyennés** avec les plis 3 et 4.

### 7. Métriques

La MASE seule est disqualifiée (§ 14). Le protocole doit rapporter **conjointement** :

| Métrique | Seuil de lecture |
|---|---|
| MASE (maille jour) | Rapportée, mais jamais seule |
| **Déviance de Poisson** | Métrique principale ; cohérente avec un comptage de moyenne 0,27 |
| **Ratio de volume** (`Σŷ / Σy`) | Doit être dans [0,7 ; 1,3] pour qu'un modèle soit seulement recevable |
| **Biais** | Doit être proche de 0 |
| **Couverture des événements** | Part des jours actifs où `ŷ > 0,5` |

### 8. Seuil de réussite

Le produit est déclaré **évaluable** si et seulement si, **sur les plis 3 et 4 séparément**,
la meilleure baseline informative (B1 ou B2) :

1. bat **B0 (le prédicteur zéro)** en déviance de Poisson, **et**
2. affiche un ratio de volume dans [0,7 ; 1,3], **et**
3. reproduit le sens de l'effet ouvré/week-end sur **les deux plis**.

**Ces trois conditions doivent être remplies simultanément sur les deux plis.** Toute
autre issue conclut à l'inévaluabilité. Compte tenu du § 14, l'issue attendue est
l'échec de la condition 1.

### 9. Conditions d'exclusion

Le produit est classé définitivement en **groupe H (inévaluable)** et retiré du périmètre
de modélisation si l'une de ces conditions est constatée :

- B2 ne bat pas B0 sur au moins un des plis 3 et 4 ;
- les plis 3 et 4 se contredisent (l'un valide, l'autre non) ;
- l'écart entre B2 et B0 en déviance est inférieur à la variabilité de Poisson attendue
  sur 25-28 événements (soit environ ±20 %) — c'est-à-dire un écart non distinguable du
  bruit.

Dans ce cas, le traitement recommandé serait celui déjà retenu pour le groupe G :
**agrégation ou exclusion**, avec une prévision de repli constante par type de jour, et
mention explicite dans le rapport final que le produit n'est pas prévisible à l'échelle
disponible.

### Coût

Trois baselines déterministes × 2 plis × 1 maille : quelques secondes de calcul, aucun
entraînement. C'est le protocole le moins coûteux possible, ce qui est adapté à un
produit dont l'enjeu opérationnel est de **0,52 transaction par jour**.

---

## Tableau final

| Critère | Résultat | Interprétation |
|---|---|---|
| Identité émission/réception | **Identiques à 100 % sur 55 008 créneaux**, r = 1,0000000000, écart max 0 | Une seule série réelle : `Retrait Détaillant`. Deux faces comptables d'une même opération |
| Volume total | **134** (développement) / 184 (historique) | Extrêmement faible ; l'un des plus petits produits du panel |
| Jours actifs | **85 / 502 (16,93 %)** | Le produit est inactif cinq jours sur six |
| Densité 15 min | **0,2573 %** | 124 créneaux actifs sur 48 192 |
| Intermittence | ADI = 351 (15 min), 5,35 (jour) ; CV² = 0,064 (15 min) | Intermittente à toutes les mailles — propriété du produit, pas de la maille |
| Croissance | **Non — rupture de niveau** ×5,1 au 2025-11-01 | Pas une croissance progressive : deux paliers plats séparés par une bascule |
| Rupture | **Oui, 2025-11-01**, densité 0,106 % → 0,489 % | Invalide les plis 1 et 2 et fabrique de faux lags |
| Profil 15 min | 50 slots / 96 ; top 1 = **6,0 %** du volume ; Jaccard inter-période **0,34** | Aucun créneau privilégié ; le créneau change à chaque fois |
| Profil 1 h | 15 heures / 24 ; max = 4 ; 7 fusions seulement | L'agrégation ne révèle aucune structure nouvelle |
| Profil jour | 85 jours actifs ; 67 % à une seule transaction ; max 7 | Seule maille lisible, mais niveau non prévisible |
| Lag_1 | 15 min : +0,030 (**5 paires**) ; jour : +0,110 global mais **+0,190 → +0,001** | Faux signal : détruit par le découpage en régimes |
| Lag_7 | +0,015 (jour), négatif dans les deux régimes | Aucune périodicité hebdomadaire de niveau |
| Lag_96 | +0,004 — **1 seule paire co-active** | Non estimable ; ne mesure que la co-occurrence des zéros |
| Lag_672 | −0,002 — **0 paire co-active** | Strictement indéfini |
| Structure calendaire | **Ouvré 20,4 % vs week-end 8,3 %** (Fisher p = 0,0009) | Seule structure réelle et stable ; amplitude ×2,5 |
| Batch | **Non** — créneau dominant sur 8,2 % des jours actifs, top 1 = 6 % | Produit **sparse**, pas groupé. À distinguer de *Virement reçu* et *Extourne* |
| Stabilité | **Non**, sauf l'effet ouvré | Niveau, densité, profil et lags changent tous au 2025-11-01 |
| Folds évaluables | **0 / 4** à 15 min et 1 h ; **2 / 4 au mieux** (plis 3-4) au jour | Les plis 1 et 2 sont des extrapolations à travers la rupture |
| Maille 15 min | **Inévaluable** | 124 événements, aucun lag estimable, MASE inversée |
| Maille 1 h | **Inévaluable** | N'apporte que l'arithmétique de l'agrégation |
| Maille jour | **Faible** | Une structure mesurable, deux plis, 28 transactions max en validation |
| Classification | **H (trop rare / inévaluable)**, secondaire **E (changement de régime)**, tertiaire **C (intermittent)** | Batch, naissant, saisonnier et dense écartés sur preuves |

---

## Conclusion

**1. Émission et Réception sont-elles réellement identiques ?**
Oui, strictement. 55 008 créneaux comparés, 0 différence, différence maximale 0,
corrélation 1,0000000000, volumes égaux à l'unité près, indicateurs de qualité
identiques. Ce n'est pas une forte corrélation mais une identité bit à bit. La
vérification a été refaite intégralement et n'a pas été déduite des autres produits.
**Une seule série est retenue : `Retrait Détaillant`, 134 transactions en développement.**

**2. Quel est le comportement statistique du produit ?**
Un processus de comptage d'intensité très faible (0,27 transaction/jour), quasi
poissonien (variance/moyenne = 1,15), à événements unitaires (114 créneaux à 1, 10 à 2,
jamais plus), intermittent à toutes les mailles, et affecté d'un changement de régime au
1er novembre 2025 qui multiplie son intensité par 5 sans changer sa nature.

**3. Est-il suffisamment dense à 15 min ?**
Non. 0,2573 % de densité, 99,74 % de zéros, 124 créneaux actifs sur 48 192.

**4. Existe-t-il une structure exploitable à 15 min ?**
Non. Les transactions touchent 50 slots sur 96, le créneau dominant ne pèse que 6 % du
volume et n'apparaît que sur 8,2 % des jours actifs, et le Jaccard des créneaux actifs
entre deux périodes est de 0,34 — deux tiers des créneaux ne se répètent pas.

**5. L'heure apporte-t-elle quelque chose ?**
Non. La densité monte de 0,26 % à 0,97 %, mais c'est l'effet arithmétique de
l'agrégation : seules **7 fusions** de transactions ont lieu sur tout l'historique, la
moyenne conditionnelle reste à 1,15 et le maximum à 4. Aucune structure nouvelle
n'apparaît.

**6. Le jour apporte-t-il une structure prédictive ?**
Une seule, faible mais réelle : l'opposition ouvré / week-end (20,4 % contre 8,3 % de
jours actifs, Fisher p = 0,0009). C'est le seul résultat de toute l'analyse qui soit à
la fois significatif et stable entre les deux régimes. Sa portée reste limitée : il fait
passer une probabilité d'activité de 8 % à 20 %, sur un produit dont la valeur attendue
arrondit à zéro dans tous les cas.

**7. Quels lags sont réellement informatifs ?**
**Aucun**, à aucune maille. Les seules valeurs dépassant 0,10 sont `lag_1` (+0,110) et
`lag_28` (+0,143) au jour, et toutes deux sont des artefacts (question 8). À 15 min,
`lag_96` repose sur **1 paire co-active** et `lag_672` sur **0** — ils ne sont pas
faibles, ils sont **non estimables**.

**8. Les lags sont-ils stables ?**
Non, et c'est démontré. `lag_1` (jour) vaut +0,190 avant novembre 2025 et **+0,001**
après — le signal a disparu précisément dans la période qui ressemble à la production.
`lag_28` vaut −0,044 avant et +0,117 après : sa valeur globale de +0,143 ne mesure pas
une périodicité mensuelle, elle mesure la rupture de niveau. Ce sont les faux signaux
exacts contre lesquels la méthodologie met en garde.

**9. Existe-t-il une rupture, une croissance ou une dormance ?**
Une **rupture**, datée du 2025-11-01 (volume/jour ×5,1, densité ×4,6). Pas de croissance
progressive : deux paliers plats. Pas de dormance au sens de *Confrère émission* : le
silence maximal est de 51 jours, il appartient à l'ancien régime, et une reprise a été
explicitement recherchée et trouvée dans chacun des deux mois vides (juin et septembre
2025). Le produit ne s'éteint jamais.

**10. Est-ce réellement un batch ou seulement un produit sparse ?**
**Un produit sparse, pas un batch.** Aucun des huit critères de batch n'est rempli : pas
d'heure fixe (écart-type 4,0 h sur 15 heures distinctes), pas de créneau fixe (50 slots),
pas de jour fixe, pas de périodicité, et une concentration faible (top 1 = 6 %). 59 des
85 jours actifs ne contiennent qu'une seule transaction, jamais au même endroit. La
rareté ne fait pas le batch.

**11. Les 4 folds permettent-ils une évaluation fiable ?**
Non. Les plis 1 et 2 entraînent sur l'ancien régime et valident sur le nouveau : ce sont
des extrapolations à travers la rupture, pas des prévisions. Les plis 3 et 4 sont
homogènes mais reposent sur 25 et 28 transactions de validation, soit un intervalle de
Poisson d'environ ±40 % sur le volume seul. **Les quatre plis ne posent pas le même
problème et ne doivent pas être moyennés.** Au mieux deux plis sur quatre sont
interprétables.

**12. Quelle maille est la plus prometteuse ?**
Le **jour**, par élimination et non par mérite. C'est la seule maille portant une
structure mesurable et le seul niveau où deux plis restent interprétables. Les mailles
15 min et 1 h sont inévaluables.

**13. Quelle catégorie correspond au produit ?**
**H — trop rare / inévaluable** en catégorie principale, **E — changement de régime** en
secondaire, **C — intermittent** en tertiaire. F (batch), D (naissant), G (campagne) et
A/B (dense) sont écartées sur preuves.

**14. Quelle expérience minimale faut-il faire ensuite ?**
Un test de confirmation d'inévaluabilité, à la maille jour, sur les plis 3 et 4
uniquement : trois baselines déterministes (zéro, moyenne du train, moyenne
ouvré/week-end), jugées en déviance de Poisson, ratio de volume, biais et couverture des
événements — jamais en MASE seule. Quelques secondes de calcul, aucun entraînement.

**15. Quelles expériences faut-il explicitement éviter ?**
LightGBM et XGBoost (106 transactions d'entraînement au mieux, lags nuls, surajustement
garanti) ; Optuna (aucun hyperparamètre ne crée un signal absent) ; Croston et SBA (la
taille de demande est constante à 1 et l'intervalle n'est pas stationnaire à travers la
rupture) ; toute modélisation à 15 min ou à l'heure ; **et surtout toute conclusion
fondée sur la MASE seule** — elle est ici orientée à l'envers, puisque le prédicteur
zéro, qui rate 100 % des événements et 100 % du volume, obtient une MASE meilleure que
la naïve saisonnière sur les quatre plis et les trois mailles.

---

    COMPRENDRE → ANALYSER terminé
    → protocole TESTER proposé

---

## Contrôles finaux

| Contrôle | État |
|---|---|
| Aucun fichier officiel modifié | ✅ — seul `reports/analyse_retrait_detaillant.md` est créé |
| `config.yaml` inchangé | ✅ — lu par `load_config()`, jamais écrit |
| Plis inchangés | ✅ — `generer_plis()` appelé tel quel, sans argument `strategie` |
| Données inchangées | ✅ — `panel_15min.parquet` ouvert en lecture seule |
| `charger_test()` jamais appelé | ✅ — jamais importé ; filtrage explicite `date <= 2026-05-17` |
| Test scellé jamais utilisé | ✅ — toutes les statistiques s'arrêtent au 2026-05-17 |
| Aucun modèle entraîné | ✅ — ni LightGBM, ni XGBoost, ni aucun estimateur ajusté |
| Aucun Optuna | ✅ — non importé |
| Variables officielles inchangées | ✅ — `src/features/` non touché |
| Scripts d'analyse | ✅ — trois scripts temporaires en scratchpad de session, hors du dépôt |
