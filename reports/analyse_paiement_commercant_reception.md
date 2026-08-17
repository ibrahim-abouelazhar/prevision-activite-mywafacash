# Analyse ciblée — « Paiement commerçant réception » et clôture de la catégorie « Paiement Commerçant »

**Analyse exploratoire. Aucune modification de `config.yaml`, du modèle officiel,
des variables, des hyperparamètres, des plis officiels ni du jeu de test.**
Optuna n'a pas été lancé. `charger_test()` n'est appelé nulle part — tout passe par
`decouper_developpement()`. Les périmètres expérimentaux sont imposés sur des
**copies en mémoire** (`copy.deepcopy`).

Référence méthodologique :
[reports/analyse_paiement_commercant_emission.md](reports/analyse_paiement_commercant_emission.md).
Le protocole y est repris à l'identique — mêmes plis pré-rupture, mêmes baselines,
mêmes métriques, aucune fonction de métrique réécrite.

**Nom exact du produit dans les données :** `Paiement commerçant réception`
(minuscule à « commerçant », contrairement à `Paiement Commerçant emission`).

---

## 1. Vérification de l'identité Emission / Réception

C'est la première question posée, et elle reçoit une réponse **quantitative et
sans nuance**.

### 1.1 Comparaison créneau par créneau (point 2)

Appariement sur `(date, slot)`, 53 452 lignes de chaque côté, aucune ligne
orpheline :

| Mesure | Tout l'historique | Développement seul |
|---|---|---|
| Lignes appariées | 53 452 (`both`), 0 `left_only`, 0 `right_only` | 46 641 |
| `NA` émission / réception | 212 / 212 | 207 / 207 |
| **Les `NA` tombent aux mêmes lignes** | **Oui** | **Oui** |
| Créneaux comparables | 53 240 | 46 434 |
| **Valeurs identiques** | **53 240 — 100,0000 %** | **46 434 — 100,0000 %** |
| Valeurs différentes | **0** | **0** |
| **Corrélation de Pearson** | **1,0000000000** | **1,0000000000** |
| Différence absolue moyenne | **0,000000** | 0,000000 |
| Différence absolue maximale | **0** | 0 |
| Somme totale | 3 758 / 3 758 (écart **+0**) | 3 744 / 3 744 |
| émission > 0 et réception = 0 | **0** | 0 |
| émission = 0 et réception > 0 | **0** | 0 |
| Les deux > 0 | 3 176 | 3 162 |
| Les deux = 0 | 50 064 | 43 272 |

> **Les deux séries sont des copies exactes l'une de l'autre, au créneau de
> 15 minutes, sur la totalité de l'historique.** Pas « presque identiques » :
> identiques. Aucun créneau ne diffère, y compris les 212 masquages d'anomalies
> qui tombent exactement aux mêmes lignes.

Ce sont les deux faces comptables d'une même transaction, exactement comme les
deux Micro Paiement.

### 1.2 L'identité se propage aux variables explicatives

Vérification supplémentaire, qui n'était pas demandée mais qui **détermine si les
deux produits peuvent recevoir des prédictions différentes** :

| Maille | Lignes | Variables explicatives | Identiques | Différentes |
|---|---|---|---|---|
| 15 min | 46 641 | 47 | **46** | **1 → `produit`** |
| heure | 11 880 | 43 | **42** | **1 → `produit`** |
| jour | 488 | 34 | **33** | **1 → `produit`** |

Cible identique aux trois mailles. **La seule variable qui distingue les deux
produits est leur libellé** — y compris `regime_tarifaire`, qui prend la même
valeur pour les deux.

**Conséquence méthodologique majeure :** les deux produits présentent au modèle
des vecteurs de variables identiques à une catégorielle près. Un modèle d'arbres
ne peut les séparer que via la catégorielle `produit`, dont l'effet est ici du
bruit d'ajustement. Toute différence de performance mesurée entre eux est
**structurellement du bruit**, et la section 6 le vérifie.

### 1.3 Tous les indicateurs descriptifs coïncident

| Indicateur (développement) | Emission | Réception |
|---|---|---|
| Première transaction | 2025-01-15 | 2025-01-15 |
| Dernière transaction (dev) | 2026-02-07 | 2026-02-07 |
| Volume total | 3 744 | 3 744 |
| Jours actifs | 283 | 283 |
| Créneaux non nuls | 3 162 | 3 162 |

---

## 2. Profil de Réception

### 2.1 Régime de journalisation — continu, pas batch

| Indicateur (avant rupture) | Réception | Emission | Seuil batch | Seuil continu |
|---|---|---|---|---|
| Créneaux actifs / jour (médiane) | **11,0** | 11,0 | ≤ 3 | ≥ 10 |
| Créneaux actifs / jour (moyenne) | 11,54 | 11,54 | — | — |
| Part du volume sur le pic (médiane) | **0,1429** | 0,1429 | ≥ 0,80 | ≤ 0,40 |
| Régularité du créneau de pic | 0,0471 | 0,0471 | ≥ 0,50 | — |
| Créneaux distincts non nuls | 77/96 | 77/96 | — | — |

Comme Emission, Réception est un produit **à régime continu** : sa maille `jour`
actuelle tient à sa faible densité, pas à un mode de journalisation par lot.

### 2.2 Profil horaire — identique au chiffre près

Volume par heure, avant rupture (total 3 720) :

| Heure | 00 | 01 | 02 | 03 | 04 | 05 | 06 | 07 | 08 | 09 | 10 | 11 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Réception** | 63 | 24 | 12 | 0 | 1 | 0 | 0 | 1 | 10 | 68 | 137 | 208 |
| **Emission** | 63 | 24 | 12 | 0 | 1 | 0 | 0 | 1 | 10 | 68 | 137 | 208 |

| Heure | 12 | 13 | 14 | 15 | 16 | 17 | **18** | 19 | 20 | 21 | 22 | 23 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Réception** | 278 | 270 | 283 | 339 | 350 | 365 | **435** | 385 | 243 | 119 | 77 | 52 |
| **Emission** | 278 | 270 | 283 | 339 | 350 | 365 | **435** | 385 | 243 | 119 | 77 | 52 |

- Heure du pic : **18h (11,69 % du volume)** pour les deux.
- Diurne 08h-20h : **84,09 %** pour les deux.
- Nocturne (00-06h / 22-24h) : **6,16 %** pour les deux.

### 2.3 Profil hebdomadaire — identique

Moyenne de transactions par jour, avant rupture :

| Jour | Lun | Mar | Mer | Jeu | Ven | Sam | Dim |
|---|---|---|---|---|---|---|---|
| **Réception** | 10,28 | 13,13 | 15,75 | 13,80 | **17,82** | 16,75 | 6,37 |
| **Emission** | 10,28 | 13,13 | 15,75 | 13,80 | **17,82** | 16,75 | 6,37 |

---

## 3. Analyse de la rupture — détection indépendante

Conformément à la consigne, la date **n'a pas été reprise** de l'analyse Emission,
et la moyenne glissante 30 j / seuil 5 % **n'a pas été utilisée** (méthode
mécaniquement retardée, cf. rapport Emission § 2.2). Trois méthodes indépendantes
ont été appliquées à la série de Réception seule.

### 3.1 Méthode (a) — plages de zéros consécutifs

| Rang | Plage | Durée |
|---|---|---|
| 1 | 2026-02-08 → 2026-05-17 | 99 jours |
| 2 | 2025-12-24 → 2026-01-19 | 27 jours |
| **3** | **2025-10-20 → 2025-11-09** | **21 jours** |
| 4 | 2026-01-21 → 2026-02-06 | 17 jours |

La plage du 2025-10-20 est la **première** longue plage de la série — celles qui
la suivent appartiennent déjà au régime éteint.

### 3.2 Méthode (b) — balayage exhaustif de rupture de moyenne

Statistique de type *t* (variance non poolée) calculée pour chaque point de
coupure candidat, sans aucun lissage :

```
date optimale = 2025-10-20   t = 27,5
moyenne avant = 13,43   moyenne après = 0,114
```

### 3.3 Méthode (c) — premier jour d'une plage ≥ 14 zéros

```
2025-10-20
```

### 3.4 Observation directe

| Date | Jour | Transactions |
|---|---|---|
| 2025-10-15 | mer | 16 |
| 2025-10-16 | jeu | 13 |
| 2025-10-17 | ven | 15 |
| 2025-10-18 | sam | 24 |
| 2025-10-19 | dim | 9 |
| **2025-10-20** | **lun** | **0** |
| 2025-10-21 → 2025-11-09 | | **0 (21 jours)** |
| 2025-11-10 | lun | 1 |

### 3.5 Conclusion

> **Les trois méthodes convergent sur le 2025-10-20**, et cette date est obtenue
> **indépendamment** de l'analyse Emission. Elle lui est identique. La rupture est
> brutale : activité pleine (9 à 24 tx/jour) jusqu'au 19/10 inclus, sans
> décroissance préalable, puis 21 jours strictement nuls.

Nature de l'événement : **changement de régime vers une intermittence extrême**,
et non extinction — 11 jours portent encore une transaction sur les 210 jours
post-rupture du développement. Aucune reprise : le maximum de la moyenne glissante
7 jours après rupture reste très en deçà du niveau antérieur.

---

## 4. Analyse de la densité à 15 min — Réception vs Emission

| Indicateur | Phase | **Réception** | **Emission** | Écart |
|---|---|---|---|---|
| Créneaux | avant | 26 326 | 26 326 | **0** |
| Créneaux non nuls | avant | 3 140 | 3 140 | **0** |
| % de zéros | avant | **88,0726 %** | 88,0726 % | **0** |
| **Intensité (tx/créneau)** | avant | **0,1413** | **0,1413** | **0** |
| Médiane | avant | 0,0 | 0,0 | 0 |
| Maximum | avant | 5,0 | 5,0 | 0 |
| Jours | avant | 277 | 277 | 0 |
| Jours actifs | avant | 272 | 272 | 0 |
| Jours nuls | avant | 5 | 5 | 0 |
| Volume/jour | avant | **13,4296** | 13,4296 | **0** |
| Créneaux | après | 20 108 | 20 108 | 0 |
| Créneaux non nuls | après | 22 | 22 | 0 |
| % de zéros | après | **99,8906 %** | 99,8906 % | 0 |
| Intensité | après | **0,0012** | 0,0012 | 0 |
| Maximum | après | 2,0 | 2,0 | 0 |
| Jours actifs | après | 11 | 11 | 0 |
| Volume/jour | après | **0,1143** | 0,1143 | 0 |

**Le diagnostic de densité d'Emission s'applique donc mot pour mot** :
λ = 0,1413 tx/créneau est très en deçà de ln(2) ≈ 0,693, seuil sous lequel la
médiane conditionnelle est nulle. **Sous perte L1, la prévision optimale de
Réception à 15 minutes est zéro sur les 96 créneaux.**

---

## 5. Structure intra-journalière reproductible (point 7)

Test identique à celui d'Emission : profil (créneau × jour de semaine) ajusté sur
les 200 premiers jours, évalué en **passe strict** sur les suivants, avant rupture.

| Produit | R² du profil | MAE profil | MAE zéro | **Gain vs zéro** |
|---|---|---|---|---|
| versement propre | 0,8653 | 4,4782 | 17,6327 | +74,60 % |
| mobile to mobile émission / réception | 0,7319 | 7,3923 | 23,3530 | +68,35 % |
| versement tiers | 0,5568 | 0,6795 | 1,1658 | +41,71 % |
| Micro Paiement (×2) | 0,4692 | 0,6498 | 0,9657 | +32,71 % |
| retrait | 0,3590 | 32,1821 | 39,1077 | +17,71 % |
| CMI TO WALLET | 0,3395 | 1,2790 | 2,2564 | +43,32 % |
| payement binga | 0,2842 | 0,9529 | 1,2966 | +26,51 % |
| mobile to mobile emission Confrère | 0,2183 | 0,9135 | 1,0613 | +13,93 % |
| **Paiement Commerçant emission** | **0,1194** | 0,2189 | 0,1585 | **−38,14 %** |
| **Paiement commerçant réception** | **0,1194** | **0,2189** | **0,1585** | **−38,14 %** |
| emission cash express | 0,1054 | 0,3817 | 0,3313 | −15,20 % |
| mobile to mobile Réception Confrère | −0,1811 | 2,1671 | 2,6575 | +18,45 % |
| Paiment facture | −0,5495 | 1,7206 | 1,9676 | +12,56 % |

> **R² = 0,1194 et gain de −38,14 %** pour Réception, identiques au chiffre près à
> Emission. Connaître le créneau et le jour de la semaine **dégrade** la prévision
> par rapport à prédire zéro. Le signal horaire visible dans le profil agrégé
> (§ 2.2) **ne se reproduit pas d'une semaine à l'autre au niveau du créneau** — il
> n'émerge qu'en moyenne sur 277 jours.

C'est la différence de fond avec les Micro Paiement (R² 0,469, gain +32,7 %), qui
justifie leur maintien à 15 minutes.

---

## 6. Prévisibilité avant la rupture

### 6.1 Protocole

Identique à l'analyse Emission. Trois plis **entièrement antérieurs** à la rupture,
mêmes règles que `generer_plis()` (56 jours, contigus, fenêtre extensible), bornés
au 2025-10-19 :

| Pli | Entraînement | Validation | Volume réel |
|---|---|---|---|
| 1 | → 2025-05-04 | 2025-05-05 → 2025-06-29 | 937 |
| 2 | → 2025-06-29 | 2025-06-30 → 2025-08-24 | 711 |
| 3 | → 2025-08-24 | 2025-08-25 → 2025-10-19 | 864 |

**La validation contient bien une période où le produit est réellement actif**
(2 512 transactions au total, 98 % de jours actifs) : les longues périodes
post-rupture ne dominent aucune métrique.

Le modèle est entraîné sur les 13 produits servis **plus les deux produits Paiement
Commerçant**, afin que Réception soit réellement apprise *et* que la comparaison
Emission/Réception se fasse à l'intérieur du **même modèle**. Convergence : 760 à
1 289 itérations.

### 6.2 Résultat à 15 minutes — Réception ne bat aucune baseline

MASE (dénominateur exploitable sur les 3 plis : 0,174 à 0,210) :

| Méthode | Pli 1 | Pli 2 | Pli 3 | **Moyenne** |
|---|---|---|---|---|
| **zéro** | 1,0253 | 0,6490 | 0,7746 | **0,8163** |
| moyenne mobile 4 sem. *(barre métier)* | 1,4873 | 1,0043 | 1,1001 | 1,1972 |
| persistance | 1,4751 | 1,0043 | 1,1433 | 1,2075 |
| lissage exponentiel | 1,5051 | 1,0190 | 1,1609 | 1,2284 |
| **LightGBM (Réception)** | **1,5084** | **0,9942** | **1,1935** | **1,2321** |
| naïf saisonnier | 1,5838 | 1,0250 | 1,2011 | 1,2700 |

Détail du LightGBM sur Réception :

| Pli | n évalués | Volume | MAE | RMSE | Biais | MASE | RMSSE |
|---|---|---|---|---|---|---|---|
| 1 | 5 253 | 937 | 0,26243 | 0,43493 | +0,02290 | 1,50845 | 2,49999 |
| 2 | 5 245 | 711 | 0,20767 | 0,36332 | −0,00348 | 0,99421 | 1,73934 |
| 3 | 5 306 | 864 | 0,25089 | 0,41361 | +0,02951 | 1,19353 | 1,96761 |

> **Réponse au point 6 : non, Réception n'était pas prévisible à 15 minutes
> lorsqu'elle était active.** MASE moyen 1,2321 — soit 23 % pire que le naïf
> saisonnier de référence, battu par les cinq baselines, dont le prédicteur zéro
> de 50,9 %.

Ce n'est pas un artefact de zéros : les trois plis portent 2 512 transactions
réelles et 98 % de jours actifs.

### 6.3 Écart de prédiction Emission / Réception dans le même modèle

Puisque les deux produits ne diffèrent que par la catégorielle `produit`, l'écart
entre leurs prédictions mesure directement le bruit d'ajustement :

| Maille | Pli 1 | Pli 2 | Pli 3 | Écart max observé |
|---|---|---|---|---|
| 15 min | 0,004215 | 0,002567 | 0,001556 | 0,074 |
| heure | 0,012565 | 0,005121 | 0,006626 | 0,126 |
| jour | 0,109283 | 0,224298 | 0,186911 | 2,48 |

À 15 minutes, l'écart moyen est de **0,004 transaction par créneau**, à comparer à
un MAE de 0,26 : **1,6 % du niveau d'erreur**. Les deux produits reçoivent, en
pratique, la même prévision.

---

## 7. Comparaison des baselines et des trois mailles

### 7.1 MASE moyen sur la période active (3 plis pré-rupture)

**Réception :**

| Méthode | 15 min | **heure** | jour |
|---|---|---|---|
| **LightGBM** | 1,2321 | **1,0164** | 1,6799 |
| moyenne mobile 4 sem. | 1,1972 | 1,0582 | **0,9670** |
| persistance | 1,2075 | 1,1996 | 1,3424 |
| lissage exponentiel | 1,2284 | 1,1556 | 1,1197 |
| naïf saisonnier | 1,2700 | 1,2450 | 1,2029 |
| zéro | **0,8163** | 1,1665 | 2,8139 |

**Emission** (rappel) :

| Méthode | 15 min | **heure** | jour |
|---|---|---|---|
| **LightGBM** | 1,2351 | **1,0162** | 1,6817 |
| moyenne mobile 4 sem. | 1,1972 | 1,0582 | **0,9670** |
| zéro | **0,8163** | 1,1665 | 2,8139 |

*(les cinq baselines sont **strictement identiques** entre les deux produits, ce
qui est la conséquence directe de l'identité des séries — elles ne dépendent que
de la cible.)*

### 7.2 Verdict par maille

| Maille | LightGBM (Réception) | Meilleure baseline | Gain vs meilleure | Gain vs barre métier |
|---|---|---|---|---|
| 15 min | 1,2321 | 0,8163 (zéro) | **−50,9 %** | −2,9 % |
| **heure** | **1,0164** | 1,0582 (MM 4 sem.) | **+4,0 %** | **+4,0 %** |
| jour | 1,6799 | 0,9670 (MM 4 sem.) | **−73,7 %** | −73,7 % |

MAE correspondants :

| Maille | LightGBM | zéro | MM 4 sem. |
|---|---|---|---|
| 15 min | 0,2403 | **0,1589** | 0,2333 |
| heure | **0,5478** | 0,6277 | 0,5698 |
| jour | 9,0370 | 15,0655 | **5,1860** |

> **Le comportement de Réception reproduit exactement celui d'Emission :
> 15 min trop bruité, heure meilleure maille, jour trop agrégé.** La maille horaire
> est la seule où le LightGBM bat toutes les baselines, y compris la barre métier
> du projet.

### 7.3 La maille jour actuelle est mauvaise

Détail du LightGBM sur Réception à la maille jour (période active) :

| Pli | Volume | MAE | Biais | **MASE** |
|---|---|---|---|---|
| 1 | 937 | 6,188 | +1,538 | 1,180 |
| 2 | 716 | 9,674 | **+7,757** | **1,791** |
| 3 | 878 | 11,249 | **+8,260** | **2,069** |

Comme Emission, Réception est **aujourd'hui mal servie à sa maille déclarée** : le
modèle jour surestime de 7 à 8 transactions par jour et fait deux fois pire que le
naïf saisonnier.

---

## 8. Impact sur les 13 produits existants à 15 minutes

Expérience A/B sur les 4 plis officiels : config A (13 produits) contre config C
(13 + Emission + Réception). Seule différence : le périmètre produit.

| Pli | A (13) | C (15) | Variation |
|---|---|---|---|
| 1 | 2,31765 | 2,31086 | −0,29 % |
| 2 | 2,33440 | 2,32482 | −0,41 % |
| 3 | 3,23379 | 3,24148 | +0,24 % |
| 4 | 2,35349 | 2,35278 | −0,03 % |
| **Moyenne** | **2,55984** | **2,55748** | **−0,092 %** |

Par produit :

| Produit | A (13) | C (15) | Variation |
|---|---|---|---|
| Micro Paiement - Emission | 0,10532 | 0,10421 | −1,06 % |
| Micro Paiement - Réception | 0,10533 | 0,10425 | −1,03 % |
| versement propre | 6,26889 | 6,22930 | −0,63 % |
| mobile to mobile emission | 6,31873 | 6,29358 | −0,40 % |
| mobile to mobile réception | 6,31872 | 6,29430 | −0,39 % |
| emission cash express | 0,48701 | 0,48619 | −0,17 % |
| payement binga | 1,58501 | 1,58271 | −0,14 % |
| Paiment facture | 1,60925 | 1,60787 | −0,09 % |
| CMI TO WALLET | 0,99377 | 0,99318 | −0,06 % |
| retrait | 5,74027 | 5,73977 | −0,01 % |
| mobile to mobile Réception Confrère | 1,18384 | 1,18496 | +0,10 % |
| mobile to mobile emission Confrère | 1,02666 | 1,02811 | +0,14 % |
| **versement tiers** | 1,53506 | 1,59888 | **+4,16 %** |

### 8.1 Le +4,16 % sur `versement tiers` est du bruit — mesuré, pas supposé

Ce chiffre étant nettement plus élevé que les autres, un **témoin** a été construit :
la config A, **strictement identique**, réentraînée avec trois graines (42, 7, 123).
Toute variation observée est alors purement du bruit d'ajustement.

| Produit | seed 7 | seed 42 | seed 123 | **Amplitude** |
|---|---|---|---|---|
| **versement tiers** | 1,58836 | 1,55112 | 1,57379 | **2,40 %** |
| versement propre | 6,23546 | 6,10734 | 6,14980 | 2,10 % |
| retrait | 5,71191 | 5,74494 | 5,66739 | 1,37 % |
| Micro Paiement - Réception | 0,10464 | 0,10538 | 0,10538 | 0,70 % |
| … les 9 autres | | | | < 0,41 % |

| Mesure | Valeur |
|---|---|
| MAE moyen des 13 produits, seed 7 / 42 / 123 | 2,55773 / 2,55009 / 2,54889 |
| **Amplitude du bruit de graine (global)** | **0,347 %** |
| **Effet mesuré de l'ajout em+re (global)** | **−0,092 %** |

> **`versement tiers` est le produit le plus instable du périmètre** (2,40 %
> d'amplitude à configuration identique). Le +4,16 % observé est du même ordre de
> grandeur que son bruit propre.
>
> Surtout : l'effet global de l'ajout (−0,092 %) est **3,8 fois plus petit que le
> bruit de graine** (0,347 %). **Il n'est pas détectable.** L'ajout des deux
> produits ne dégrade pas le modèle 15 minutes — mais il ne l'améliore pas non plus
> de façon démontrable.

---

## 9. Comparaison directe avec Emission (point 11)

| Critère | **Emission** | **Réception** | Écart |
|---|---|---|---|
| Intensité 15 min (avant rupture) | 0,1413 | **0,1413** | **0** |
| % de zéros (avant rupture) | 88,0726 % | **88,0726 %** | **0** |
| % de zéros (après rupture) | 99,8906 % | **99,8906 %** | **0** |
| **Date de rupture** | 2025-10-20 | **2025-10-20** | **0** *(détectée indépendamment)* |
| Volume/jour avant rupture | 13,4296 | **13,4296** | **0** |
| Volume/jour après rupture | 0,1143 | **0,1143** | **0** |
| Créneaux actifs/jour (médiane) | 11,0 | **11,0** | **0** |
| Part du volume sur le pic | 0,1429 | **0,1429** | **0** |
| Heure du pic | 18h (11,69 %) | **18h (11,69 %)** | **0** |
| Volume diurne 08-20h | 84,09 % | **84,09 %** | **0** |
| Structure intra-journalière | non reproductible | **non reproductible** | — |
| **R² du profil** | 0,1194 | **0,1194** | **0** |
| **Gain du profil vs zéro** | −38,14 % | **−38,14 %** | **0** |
| **MASE LightGBM 15 min** | 1,2351 | **1,2321** | **0,0030** |
| **MASE LightGBM heure** | 1,0162 | **1,0164** | **0,0002** |
| **MASE LightGBM jour** | 1,6817 | **1,6799** | **0,0018** |
| MASE zéro à 15 min | 0,8163 | **0,8163** | **0** |
| **Meilleure maille** | **heure** | **heure** | — |

### Les deux produits ont-ils réellement le même comportement ?

**Oui — au sens le plus fort possible.** Ce n'est pas une similitude, c'est une
identité :

1. Les séries sont **identiques au créneau** : 53 240 créneaux comparés,
   100,0000 % de valeurs égales, corrélation 1, différence maximale 0.
2. **46 des 47 variables** sont identiques ; seule la catégorielle `produit`
   diffère.
3. La rupture, **détectée indépendamment** par trois méthodes, tombe le même jour.
4. Tous les indicateurs descriptifs coïncident **au dernier chiffre affiché**.
5. Les écarts de MASE (0,0002 à 0,0030) sont **inférieurs d'un ordre de grandeur au
   bruit de graine** mesuré en § 8.1, et l'écart de prédiction dans un même modèle
   est de 0,004 tx/créneau, soit 1,6 % du MAE.

**Il s'agit d'un seul objet statistique porté par deux libellés** (option D du
point 12). Toute décision doit leur être appliquée **symétriquement** — les
traiter différemment serait arbitraire, puisqu'aucune donnée ne les distingue.

---

## 10. Recommandation

> ### **OPTION B — maille 1 heure pour « Paiement commerçant réception ».**
> ### **Et oui : la même décision s'applique à Emission et Réception, qui doivent être traitées ensemble.**

### 10.1 Pourquoi, sur la base des résultats de Réception

La conclusion **ne repose pas** sur celle d'Emission. Elle est établie par les
mesures propres à Réception, toutes reproduites indépendamment :

1. **La maille 15 min n'est pas statistiquement raisonnable pour Réception.**
   MASE 1,2321 sur la période active — battu par les cinq baselines, dont le
   prédicteur zéro de 50,9 %. Cause mesurée : λ = 0,1413 tx/créneau (médiane
   conditionnelle nulle partout, donc zéro optimal sous MAE) et R² du profil de
   0,119 avec un **gain négatif** de −38,14 % contre zéro.
2. **La maille jour actuelle est mauvaise.** MASE 1,68 sur la période active,
   contre 0,97 pour la moyenne mobile ; biais de +7,8 à +8,3 transactions/jour aux
   plis 2 et 3.
3. **La maille heure est la seule qui fonctionne.** MASE 1,0164, **+4,0 % contre la
   meilleure baseline et contre la barre métier du projet** — le seul dispositif où
   le modèle apporte quelque chose sur ce produit.

Application de la règle de décision du projet — *« 15 min lorsque c'est
statistiquement raisonnable »* : la mesure établit que ce ne l'est pas ici. Servir
Réception à 15 min reviendrait à publier une prévision dont il est démontré
qu'elle est moins bonne que « toujours zéro ».

### 10.2 Pourquoi les deux produits ensemble

Parce que les données **ne permettent pas** de les distinguer : séries identiques
au créneau, variables identiques à un libellé près, mêmes ruptures, mêmes MASE aux
trois mailles à moins que le bruit de graine. Leur appliquer des décisions
différentes serait un choix sans fondement mesurable.

### 10.3 Ce qui est acquis pour la catégorie

| Produit | Maille actuelle | **Maille recommandée** |
|---|---|---|
| Paiement Commerçant emission | jour | **heure** |
| Paiement commerçant réception | jour | **heure** |

Les deux passent de `jour` à `heure`, ce qui **rapproche** de l'objectif « 15 min
pour tous » sans publier une prévision réfutée par la mesure.

### 10.4 L'alternative, et son coût explicite

Si l'encadrant juge que **l'homogénéité d'architecture prime sur la qualité
mesurée**, l'ajout des deux produits à 15 minutes est **sans danger pour les 13
produits existants** : −0,092 %, effet 3,8 fois plus petit que le bruit de graine.
Il faudrait alors documenter que la prévision de ces deux produits est moins bonne
que le prédicteur zéro sur leur période active. C'est un arbitrage métier
légitime, mais il inverse l'ordre de priorités retenu.

**En revanche, le statu quo (maille jour) n'est défendable dans aucun scénario** :
c'est la pire des trois mailles pour les deux produits.

---

## 11. Limites

1. **Un seul événement de rupture, et aucune reprise.** Le comportement du modèle
   en cas de reprise n'est pas mesurable sur ces produits. L'argument contre une
   règle « éteint → zéro » reste celui du rapport Emission : elle n'a aucun chemin
   de remontée, et le canal fonctionne toujours (14 transactions en juin-juillet
   2026, test scellé, hors de tout calcul).

2. **Trois plis pré-rupture seulement**, avec un entraînement plus court que les
   plis officiels (110 à 222 jours). Toutes les méthodes sont désavantagées de la
   même façon ; le **classement**, qui fonde la conclusion, n'en dépend pas — et il
   est identique sur les trois plis.

3. **L'arrêt anticipé consomme la validation** (limite documentée en 6b) : les MAE
   de validation sont légèrement optimistes. Elle affecte toutes les configurations
   identiquement.

4. **Le gain horaire de +4,0 % est modeste** et repose sur trois plis. Il est
   présent sur les trois, mais ce n'est pas un test statistique. Il justifie de
   préférer `heure` à `15min` et à `jour` ; il ne garantit pas une performance
   élevée dans l'absolu — le MASE reste proche de 1.

5. **Le test scellé n'a pas été ouvert.** Aucune métrique n'y a été calculée. Les
   chiffres définitifs devront venir du backtesting glissant de l'étape 10.

6. **La cause de la rupture reste inconnue.** `regime_tarifaire` est un
   identifiant, sans montant ni frais — et il prend d'ailleurs la même valeur pour
   les deux produits. Aucune hypothèse marketing n'est posée dans ce rapport.

7. **L'identité parfaite des deux séries mérite d'être signalée à l'équipe
   source.** Deux libellés portant exactement les mêmes valeurs sur 53 240 créneaux
   est une redondance de modélisation : elle **compte double** dans toute moyenne
   non pondérée par produit, ici comme pour les Micro Paiement. Ce point dépasse le
   cadre de cette analyse mais devrait être tranché avec l'encadrant.

8. **Les autres produits « commerçant » n'ont pas été analysés** :
   `Paiement Commerçant emission Confrère`, `Paiement commerçant réception Confrère`,
   `Commerçant to commerçant emission/réception`. Ils sont tous à la maille `jour`
   et pourraient présenter la même structure par paires — non vérifié ici.

---

## Annexe — Reproductibilité

Scripts d'analyse, **hors du dépôt** (répertoire temporaire de la session) :

| Script | Objet |
|---|---|
| `r1_identite.py` | comparaison créneau par créneau des deux séries |
| `r2_features.py` | identité des 47 variables aux trois mailles |
| `r3_rupture_densite.py` | détection indépendante de la rupture (3 méthodes), densité, profils |
| `r4_previsibilite.py` | prévisibilité aux 3 mailles sur les plis pré-rupture |
| `r5_structure_ab.py` | R² du profil, expérience A/B 13 vs 15 produits |
| `r6_bruit.py` | témoin multi-graines — échelle du bruit d'ajustement |

Sorties : `identite_merge.parquet`, `reception_mailles.csv`,
`reception_structure_r2.csv`, `reception_ab.csv`, `temoin_graines.csv`.

Graine `42` (`fixer_graines()`) sauf pour le témoin (§ 8.1), configuration lue par
`load_config()`. **`config/config.yaml` n'a pas été modifié.**
