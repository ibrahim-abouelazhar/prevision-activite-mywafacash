# Analyse du produit « Alimentation carte Floussy Tier »

**Phase : COMPRENDRE → ANALYSER** (méthodologie COMPRENDRE → ANALYSER → TESTER → DÉCIDER).

Périmètre : développement uniquement (`date < 2026-05-18`), 502 jours,
48 192 créneaux de 15 min. `charger_test()` n'a pas été appelé, le test scellé
reste fermé. Aucun modèle entraîné, aucun Optuna, aucune modification de
`config.yaml`, des features, des folds, du modèle officiel ni des données. Les
seuls scripts écrits sont temporaires, hors du code officiel. **Aucune décision
finale n'est prise ici.**

---

## 1. Objectif

Déterminer le comportement statistique de FLOUSSY TIER, le comparer
quantitativement à FLOUSSY PROPRE (analysé dans
[`analyse_floussy_propre.md`](analyse_floussy_propre.md)), et établir si une
prévision à 15 min — ou à toute autre maille — est raisonnable.

**Résumé en une phrase :** FLOUSSY TIER n'a rien de commun avec FLOUSSY PROPRE
au-delà du nom — c'est un produit **44 fois plus petit en volume, 33 fois moins
dense**, totalisant **103 transactions en 502 jours**, dont la structure
intra-journalière repose sur 102 événements isolés et dont aucun des quatre plis
ne dépasse 45 transactions de validation. La question « 15 min ou heure ? » ne se
pose pas ; la question qui se pose est celle de l'évaluabilité.

---

## 2. Données

- Source : `data/processed/panel_15min.parquet`, produit
  `"Alimentation carte Floussy Tier"`.
- 48 192 créneaux, **0 valeur masquée** — aucune période de
  `anomalies.periodes_suspectes` ne touche ce produit. Tous les zéros sont des
  zéros observés, pas des trous.
- `dans_perimetre = False` sur la totalité des lignes.
- Le produit est déjà affecté à la maille **`jour`** dans
  `config.yaml → maille_prevision.par_produit` (ligne 368). Il figure au
  rapport de triage [`triage_produits_restants.md`](triage_produits_restants.md)
  et a déjà été mesuré aux étapes 6a/6b : à la maille jour, **LightGBM perd
  contre la baseline `zero`** (MAE 4,734 contre 0,411). Cette analyse ne
  redécouvre pas ce fait, elle en établit la cause statistique.

---

## 3. Diagnostic général

| Indicateur | FLOUSSY TIER |
|---|---|
| Première transaction | 2025-01-05 |
| Dernière transaction | 2026-05-16 |
| Volume total | **103 transactions** |
| Volume moyen / jour | 0,205 |
| Nombre total de jours | 502 |
| Jours actifs | **73 / 502 (14,5 %)** |
| Nombre total de créneaux | 48 192 |
| Créneaux actifs | **102** |
| Densité 15 min | **0,212 %** |
| Moyenne | 0,002137 |
| Médiane | 0 |
| Maximum (créneau) | **2** |
| q90 / q95 / q99 / q99,9 | 0 / 0 / 0 / 1 |
| Variance | 0,002174 |
| Variance / moyenne | **1,017** |
| % de zéros | **99,788 %** |
| Maximum journalier | **4** |

Distribution des 502 volumes journaliers : 429 jours à 0, 52 jours à 1, 13 jours
à 2, 7 jours à 3, **1 seul jour à 4**.

Deux lectures immédiates :

1. **102 créneaux actifs pour 103 transactions.** La quasi-totalité des créneaux
   actifs contiennent exactement une transaction (E[y|y>0] = 1,010, médiane
   conditionnelle 1, écart-type conditionnel 0,099). Il n'existe qu'**un seul
   créneau à 2** dans tout le développement.
2. **Variance/moyenne = 1,017.** La série est *exactement* Poisson au sens de la
   dispersion. Ce n'est pas une bonne nouvelle : c'est la signature d'un processus
   de comptage sans structure — un Poisson homogène de très faible intensité
   produit exactement ce ratio. Il n'y a **pas de surdispersion à modéliser**,
   parce qu'il n'y a presque rien à modéliser.

Rang du produit : **14ᵉ plus petit sur 46** en volume de développement.

---

## 4. Évolution temporelle

### Mensuel

| Mois | Jours | Volume | Vol./jour | Densité 15 min | Créneaux actifs/jour | Jours actifs | Part jours actifs |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2025-01 | 31 | 1 | 0,032 | 0,00034 | 0,03 | 1 | 3,2 % |
| 2025-02 | 28 | **0** | 0,000 | 0,000 | 0,00 | 0 | 0 % |
| 2025-03 | 31 | **0** | 0,000 | 0,000 | 0,00 | 0 | 0 % |
| 2025-04 | 30 | **0** | 0,000 | 0,000 | 0,00 | 0 | 0 % |
| 2025-05 | 31 | 3 | 0,097 | 0,00101 | 0,10 | 3 | 9,7 % |
| 2025-06 | 30 | **0** | 0,000 | 0,000 | 0,00 | 0 | 0 % |
| 2025-07 | 31 | 4 | 0,129 | 0,00134 | 0,13 | 2 | 6,5 % |
| 2025-08 | 31 | 1 | 0,032 | 0,00034 | 0,03 | 1 | 3,2 % |
| 2025-09 | 30 | 2 | 0,067 | 0,00069 | 0,07 | 2 | 6,7 % |
| 2025-10 | 31 | **0** | 0,000 | 0,000 | 0,00 | 0 | 0 % |
| 2025-11 | 30 | 7 | 0,233 | 0,00243 | 0,23 | 7 | 23,3 % |
| 2025-12 | 31 | 5 | 0,161 | 0,00168 | 0,16 | 4 | 12,9 % |
| 2026-01 | 31 | 15 | 0,484 | 0,00504 | 0,48 | 12 | 38,7 % |
| 2026-02 | 28 | 22 | 0,786 | 0,00819 | 0,79 | 13 | 46,4 % |
| 2026-03 | 31 | 22 | 0,710 | 0,00739 | 0,68 | 12 | 38,7 % |
| **2026-04** | 30 | **12** | **0,400** | 0,00417 | 0,40 | 10 | 33,3 % |
| **2026-05** (17 j) | 17 | **9** | **0,529** | 0,00552 | 0,53 | 6 | 35,3 % |

### Début / milieu / fin

| Période | Volume | Vol./jour | Jours actifs | Part jours actifs |
|---|---:|---:|---:|---:|
| 2025 (365 j) | 23 | 0,063 | 20 | 5,5 % |
| 2026 jan-mai (137 j) | 80 | 0,584 | 53 | 38,7 % |
| Avant 2026-01-08 (372 j) | 23 | 0,062 | 20 | 5,4 % |
| Après 2026-01-08 (130 j) | 80 | 0,615 | 53 | 40,8 % |

### Y a-t-il croissance ?

Le ratio niveau récent / niveau initial est de **×9,9** (0,062 → 0,615 tx/jour),
et le triage rapportait ×21 en comparant les tiers d'historique. Mais la consigne
demande explicitement de ne pas conclure à la croissance sur ce seul motif, et
c'est exactement le cas où il faut résister :

- **La croissance n'est pas persistante.** Le maximum mensuel est atteint en
  février-mars 2026 (22 transactions), puis le produit **redescend** : 12 en
  avril, 9 en mai (17 jours, soit 15,9 en projection). Les 30 derniers jours de
  développement totalisent **14 transactions sur 10 jours actifs**. La série
  monte de janvier à mars puis retombe de moitié.
- **Les niveaux comparés sont dérisoires.** Passer de 0,06 à 0,62 tx/jour, c'est
  passer d'un événement tous les 16 jours à un événement tous les 1,6 jour. Sur
  des comptages aussi faibles, un facteur 10 sur la moyenne est parfaitement
  compatible avec du bruit de Poisson à l'échelle mensuelle : 12 transactions en
  avril contre 22 en mars, sous un Poisson d'intensité constante à 17, n'est pas
  significatif.
- **L'historique 2025 est un semis d'événements isolés**, pas une phase pilote
  structurée : 23 transactions réparties sur 20 jours actifs en 365 jours, avec
  **quatre mois entiers à zéro** (février, mars, avril, octobre 2025) et un trou
  de **126 jours consécutifs** sans aucune transaction.

**Conclusion §4 : il y a une hausse de niveau début 2026, mais elle n'est ni
persistante ni d'une amplitude interprétable.** Ce n'est pas la croissance
exponentielle continue de FLOUSSY PROPRE (×1,5/mois pendant 8 mois sans
ralentissement) ; c'est un produit résiduel qui a émis un peu plus pendant
trois mois et qui redescend.

---

## 5. Intermittence

| Mesure | Valeur |
|---|---|
| % de zéros (15 min) | 99,788 % |
| Jours actifs | 73 / 502 (14,5 %) |
| Créneaux actifs | 102 / 48 192 |
| Intervalle médian entre jours actifs | **3 jours** |
| Intervalle moyen entre jours actifs | 6,9 jours |
| Intervalle q90 / max entre jours actifs | 13,6 / **127 jours** |
| Séquences de zéros (créneaux) : médiane / q90 / max | 174 / 745 / **12 167 créneaux** (≈ 127 jours) |
| Séquences de jours nuls : 10 plus longues | 126, 40, 33, 29, 23, 22, 15, 13, 9, 7 |
| E[y \| y>0] | **1,010** |
| Médiane conditionnelle | 1 |
| Écart-type conditionnel | 0,099 |
| q95 / q99 conditionnels | 1 / 1 |

Conformément à la consigne, le seul % de zéros ne suffit pas. Les mesures qui
tranchent réellement sont :

1. **La longueur des séquences de zéros**, pas leur proportion : un trou maximal
   de 12 167 créneaux consécutifs (127 jours civils) signifie qu'un modèle
   entraîné avant ce trou n'a strictement aucune information sur la reprise.
2. **La distribution conditionnelle est dégénérée** : y|y>0 vaut 1 dans 101 cas
   sur 102. Il n'y a **aucune quantité à prévoir** — seulement une occurrence.
   Toute la modélisation se réduit à P(y > 0), et rien d'autre.
3. **L'intervalle médian de 3 jours entre jours actifs** — sur la période récente
   seulement — masque une variabilité extrême (max 127 jours).

**Classement d'intermittence : très intermittent, à la frontière du rare.** Le
critère usuel de Syntetos-Boylan sur l'intervalle moyen entre demandes (ADI = 6,9
au jour, largement au-dessus du seuil 1,32) et le coefficient de variation
conditionnel (CV² ≈ 0,0096, très en dessous de 0,49) classe la série en
**« intermittente »** au sens strict : demandes rares, tailles quasi constantes.
À la maille 15 min, l'ADI vaut 472 créneaux — la série est **rare**, pas
seulement intermittente.

---

## 6. Structure intra-journalière

Toutes les statistiques de cette section reposent sur **102 événements**. Toute
lecture de « profil » doit être pondérée par cette taille d'échantillon.

### Slot 15 min

- **56 slots distincts** actifs sur 96. Le slot le plus chargé (slot 55, 13h30)
  totalise **5 transactions**, soit 5,5 % du volume.
- Part du volume dans les 5 slots les plus chargés : **20,4 %** ; dans les 10 plus
  chargés : 37,9 %. Il faut **36 slots pour couvrir 80 %** du volume.
- Sous un tirage uniforme de 102 événements sur 96 slots, on attendrait ≈ 1,06
  par slot et un maximum d'environ 4-5 par pur effet du hasard. **Le maximum
  observé (5) est exactement la valeur attendue sous l'hypothèse nulle
  d'uniformité.** Il n'y a aucun créneau dominant.

### Position dans l'heure

| Position | FLOUSSY TIER | FLOUSSY PROPRE |
|---|---:|---:|
| HH:00 | 28,16 % | 25,66 % |
| HH:15 | 27,18 % | 25,28 % |
| HH:30 | 20,39 % | 24,53 % |
| HH:45 | 24,27 % | 24,53 % |

χ² d'uniformité intra-horaire (FLOUSSY TIER) : **χ² = 1,50, p = 0,681**.
Indiscernable de l'uniformité, comme pour tous les autres produits du projet.

### Heure

χ² d'uniformité sur 24 heures : **χ² = 49,6, p = 0,00103** — formellement
significatif. Profil : creux marqué la nuit (0 transaction à 03h et 08h, 1 à 05h
et 06h), pic diffus de 12h à 22h (7 à 10 transactions par heure).

**Mais ce résultat doit être lu avec prudence.** Il ne dit qu'une chose, déjà
connue de tous les produits : *l'activité est diurne*. Il ne dit pas qu'un profil
horaire est estimable. Il faut **12 heures pour couvrir 80 %** du volume, et
22 heures sur 24 sont actives — le profil est plat sur toute la plage diurne.
Les comptages par heure (max 10) sont de l'ordre du bruit de Poisson.

### Stabilité du profil dans le temps

Corrélation entre le profil horaire ancien (avant 2025-12-01, **18 transactions**)
et récent (à partir de 2025-12-01, 85 transactions) : **r = 0,389**.

Pour comparaison, FLOUSSY PROPRE affiche 0,97-0,998 entre toutes ses fenêtres.
Cette corrélation de 0,39 **ne mesure pas une instabilité du profil** : elle
mesure l'impossibilité d'estimer un profil sur 18 transactions. C'est une
non-mesure.

> **Réponse à la question de l'étape 5 : non.** Il n'existe pas de structure
> intra-journalière suffisamment stable pour justifier une prévision à 15 min.
> Le profil intra-horaire est plat (p = 0,68), le profil horaire n'est qu'un
> effet jour/nuit générique estimé sur 102 points, et il n'est pas mesurable de
> façon stable dans le temps.

---

## 7. Structure calendaire

### Jour de semaine

| Jour | Volume | Vol./jour | Nb jours |
|---|---:|---:|---:|
| Lundi | 21 | 0,296 | 71 |
| Mardi | 16 | 0,225 | 71 |
| Mercredi | 18 | 0,250 | 72 |
| Jeudi | 17 | 0,236 | 72 |
| Vendredi | 11 | 0,153 | 72 |
| Samedi | 11 | 0,153 | 72 |
| Dimanche | 9 | 0,125 | 72 |

χ² d'homogénéité hebdomadaire : **χ² = 8,20, p = 0,223** — **non significatif**.

Jours ouvrés 0,232 tx/jour contre week-end 0,139 tx/jour, soit un ratio de 1,67
dans le sens attendu (plus d'activité en semaine), mais **non significatif** sur
ce volume : la différence porte sur 20 transactions.

### Jour du mois

| Fenêtre | Vol./jour |
|---|---:|
| Jours 1-5 | 0,188 |
| Jours 6-25 | 0,211 |
| Jours 26-31 | 0,200 |

**Aucun effet de début ou de fin de mois.** Écarts de l'ordre de 10 %, soit
quelques transactions.

Conformément à la consigne, **aucun calendrier métier n'a été inventé** : je ne
teste que les régularités civiles disponibles dans le panel. Aucun effet
Ramadan / jour férié n'est testable ici — le volume par jour férié serait de
l'ordre de 0 à 1 transaction.

> **Conclusion §7 : aucune structure calendaire exploitable.** Le seul effet
> orienté (ouvré > week-end, ×1,67) n'atteint pas la significativité et
> représente 20 transactions d'écart sur 502 jours.

---

## 8. Lags et autocorrélation

### Maille 15 min — corrélation brute avec la cible

| Feature | Global (502 j) | Régime récent (≥ 2026-01-08) |
|---|---:|---:|
| lag_1 | 0,0366 | 0,0305 |
| lag_2 | −0,0022 | −0,0063 |
| lag_3 | 0,0075 | 0,0059 |
| lag_4 | 0,0172 | 0,0182 |
| lag_96 | 0,0075 | 0,0059 |
| lag_672 | 0,0076 | 0,0063 |
| lag_1344 | 0,0179 | 0,0068 |
| moy_4 | 0,0287 | 0,0237 |
| moy_24 | 0,0385 | 0,0292 |
| moy_96 | 0,0355 | 0,0143 |
| moy_672 | 0,0460 | 0,0053 |
| moy_meme_creneau_7j | 0,0196 | 0,0160 |
| moy_meme_creneau_28j | 0,0344 | 0,0241 |

ACF brute 15 min : lag_1 = 0,036, lag_2 = −0,002, lag_4 = 0,017, lag_96 = 0,007,
lag_672 = 0,007.

**Toutes les corrélations sont inférieures à 0,05.** Le seuil retenu par le
projet à la sous-étape 4.5 pour retenir un lag est |ACF résidu| ≥ 0,10 ou
|ACF brute| ≥ 0,30 : **aucun lag de FLOUSSY TIER n'en approche.**

Le calcul décisif est le **comptage des paires informatives** — le nombre de
lignes où la cible et le lag sont simultanément non nuls :

| Lag | Nombre de paires (y > 0 ET lag > 0) |
|---|---:|
| lag_1 | **4** |
| lag_4 | **2** |
| lag_96 | **1** |
| lag_672 | **1** |

Sur 48 192 lignes, `lag_672` (la saisonnalité hebdomadaire, feature centrale du
modèle 15 min) n'est simultanément non nul avec la cible que **dans une seule
ligne**. Une corrélation de 0,0076 calculée dans ces conditions n'est pas une
faible information : c'est **l'absence d'information**. Aucun retrait de profil
calendaire n'est nécessaire pour le démontrer — il n'y a rien à décomposer.

> **Réponse : non.** Les lags utilisés actuellement à la maille 15 min n'ont
> aucune information prédictive potentielle sur ce produit. Contrairement à
> FLOUSSY PROPRE (où lag_1 atteint 0,218 et moy_meme_creneau_28j 0,318 en régime
> récent), il n'y a ici aucun signal, ni brut ni résiduel, à aucun régime.

### Mailles agrégées

| Maille | lag_1 | lag_2 | lag_3 | lag_7 | lag_14 | lag_28 |
|---|---:|---:|---:|---:|---:|---:|
| Jour | 0,160 | 0,198 | 0,166 | **0,250** | **0,302** | 0,071 |
| Semaine | **0,648** | 0,641 | — | — | 0,521 (lag 4) | — |

C'est le **seul endroit du diagnostic où une dépendance temporelle apparaît**.
Deux mises en garde, obligatoires ici :

1. **Corrélation ≠ causalité, et surtout ≠ pouvoir prédictif.** L'ACF journalière
   à 0,25-0,30 aux retards 7 et 14 est mesurée sur une série dont 85,5 % des
   valeurs sont nulles ; elle est fortement influencée par la concentration
   commune des jours actifs sur janvier-mars 2026.
2. **L'ACF hebdomadaire de 0,65 est essentiellement une tendance, pas une
   mémoire.** Sur 72 semaines dont 37 nulles et un niveau qui monte puis
   redescend, une autocorrélation forte au retard 1 est le reflet mécanique du
   fait que les semaines actives sont regroupées dans le temps. Elle ne fournit
   pas de règle de prévision utilisable au-delà de « le niveau récent est le
   meilleur prédicteur du niveau prochain » — ce qui est exactement ce qu'une
   moyenne mobile fait déjà.

---

## 9. Croissance : décomposition E[Y] = P(Y>0) × E[Y|Y>0]

| Segment | Jours | Volume | P(y>0) | E[y\|y>0] | E[y] | Jours actifs |
|---|---:|---:|---:|---:|---:|---:|
| Avant 2026-01-08 | 372 | 23 | 0,000644 | **1,000** | 0,000644 | 20 (5,4 %) |
| Après 2026-01-08 | 130 | 80 | 0,006330 | **1,013** | 0,006410 | 53 (40,8 %) |

Facteur d'évolution : **×9,95 sur E[y]**, décomposé en :

- **×9,83 sur l'occurrence** P(y>0) ;
- **×1,013 sur la quantité conditionnelle** E[y|y>0].

En parts logarithmiques : **99,4 % de la hausse vient de l'occurrence, 0,6 % de
la quantité conditionnelle.**

> **Réponse à l'étape 8 : A, exclusivement.** La hausse vient intégralement de
> l'augmentation du nombre de créneaux actifs. La quantité conditionnelle est
> **rigoureusement figée à 1** — elle passe de 1,000 à 1,013 uniquement parce
> qu'un seul créneau à 2 est apparu sur toute la période récente.

**Conséquence de modélisation, et c'est le point le plus important de ce
rapport :** puisque E[y|y>0] ≡ 1, la variable à prévoir **est** l'indicatrice
d'occurrence. Un modèle de comptage (Poisson, Tweedie, Negative Binomial), un
modèle hurdle et un modèle de classification binaire modélisent ici **exactement
la même quantité**. Toute la sophistication du côté « quantité » d'un modèle
hurdle est sans objet. La seule question est : **peut-on prévoir P(y > 0) ?** —
et les §6, §7 et §8 répondent que ni l'heure, ni le jour de semaine, ni les lags
ne le permettent à la maille 15 min.

Enfin, rappel du §4 : cette « croissance » n'est pas persistante (12 puis 9
transactions en avril-mai contre 22 en février-mars). Le facteur ×9,95 mesure un
contraste entre un historique quasi vide et trois mois un peu moins vides, pas
une tendance établie.

---

## 10. Ruptures et changements de régime

### Méthode

Même méthode que pour FLOUSSY PROPRE, pour que la comparaison soit valide :
**segmentation binaire récursive par minimisation de la SCR**, sur la série
journalière en `log1p`, segment minimal 28 jours, seuil de gain relatif 5 %.

Le choix de `log1p` stabilise la variance d'un comptage ; le segment minimal de
28 jours garantit quatre cycles hebdomadaires complets et empêche de confondre
saisonnalité et changement de niveau ; le seuil en gain **relatif** évite le
biais des seuils absolus qui repèrent systématiquement les ruptures là où le
niveau est le plus élevé.

Conformément à la consigne, **aucune moyenne glissante 30 jours n'a été utilisée
pour dater la rupture.** Une moyenne glissante centrée sur 30 jours introduirait
un retard mécanique d'environ 15 jours (et de 30 jours si elle est arriérée),
ce qui sur une série où le régime « récent » ne dure que 130 jours représenterait
jusqu'à 23 % de la période — inacceptable.

### Résultats

| Série | Date candidate unique | Réduction de variance |
|---|---|---:|
| Volume journalier (log1p) | **2026-01-08** | 19,9 % |
| Densité 15 min journalière | **2026-01-08** | 18,5 % |

**Une seule date est détectée**, sur les deux séries, et la récursion ne produit
aucune rupture secondaire. C'est un contraste net avec FLOUSSY PROPRE, où sept
dates étaient détectées sur le volume et cinq sur la densité (signature d'une
croissance continue approximée par un escalier).

### Comparaison avant / après 2026-01-08

| Dimension | Avant (372 j) | Après (130 j) | Facteur |
|---|---:|---:|---:|
| Volume total | 23 | 80 | ×3,5 |
| Vol./jour | 0,062 | 0,615 | ×9,95 |
| Densité 15 min | 0,000644 | 0,006330 | ×9,83 |
| Part de jours actifs | 5,4 % | 40,8 % | ×7,6 |
| E[y \| y>0] | 1,000 | 1,013 | ×1,01 |

### Interprétation — le changement est-il durable ?

**Non démontrable, et probablement en cours de reflux.** Trois raisons :

1. Le gain de variance de la rupture (19,9 %) est **faible** — celle de FLOUSSY
   PROPRE atteignait 69,4 % au point le plus net. Une réduction de 20 % sur une
   série à 85,5 % de zéros n'établit pas un changement structurel.
2. Le « régime post-rupture » n'est pas stable : 15, 22, 22, 12, 9 (17 j)
   transactions de janvier à mai. Le sommet est en février-mars, pas à la fin.
3. Les **30 derniers jours** ne totalisent que **14 transactions sur 10 jours
   actifs** — soit 0,47 tx/jour, en dessous de la moyenne du régime récent
   (0,615). Sur les 90 derniers jours : 51 transactions, 33 jours actifs sur 90.

> **Conclusion §10 : il existe une date candidate unique (2026-01-08), d'amplitude
> modeste et de durabilité non établie.** Ce n'est ni la sortie de dormance nette
> de FLOUSSY PROPRE (septembre 2025, gain 33 %+ et jamais démentie), ni un
> changement de régime au sens fort. Sur une série de 103 transactions, tout
> algorithme de segmentation trouvera un point de coupure ; il faut se garder de
> lui donner un statut qu'il n'a pas.

---

## 11. Analyse des 4 folds

Plis officiels obtenus par `generer_plis(config, features_15min)` —
`fenetre_extensible`, 4 plis de 56 jours. **Les plis n'ont pas été redéfinis.**

| Fold | Train | Val | Volume train | Volume val | Jours actifs train | Jours actifs val | Densité train | Densité val |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 1 | 2025-01-19 → 2025-10-05 | 2025-10-06 → 11-30 | **10** | **7** | 8 / 260 | **7 / 56** | 0,00040 | 0,00130 |
| 2 | 2025-01-19 → 2025-11-30 | 2025-12-01 → 2026-01-25 | **17** | **14** | 15 / 316 | **11 / 56** | 0,00056 | 0,00260 |
| 3 | 2025-01-19 → 2026-01-25 | 2026-01-26 → 03-22 | **31** | **45** | 26 / 372 | **27 / 56** | 0,00087 | 0,00818 |
| 4 | 2025-01-19 → 2026-03-22 | 2026-03-23 → 05-17 | **76** | **26** | 53 / 428 | **19 / 56** | 0,00183 | 0,00484 |

Compléments :

| Fold | Moyenne train | Moyenne val | Créneaux actifs val | Dénominateur MASE (naïf 672) | Régime dominant |
|---|---:|---:|---:|---:|---|
| 1 | 0,00040 | 0,00130 | 7 | **0,00242** | pré-rupture (semis) |
| 2 | 0,00056 | 0,00260 | 14 | **0,00484** | pré-rupture / transition |
| 3 | 0,00087 | 0,00837 | 44 | **0,01563** | post-rupture, pic |
| 4 | 0,00185 | 0,00484 | 26 | **0,01060** | post-rupture, reflux |

### FLOUSSY TIER est-il réellement évaluable avec les 4 folds ?

**Non.** Quatre raisons cumulatives, chacune suffisante :

1. **Chaque pli de validation contient entre 7 et 45 transactions.** Le pli 1
   valide sur **7 transactions réparties sur 5 376 créneaux**. Aucune métrique
   calculée sur 7 événements n'a d'intervalle de confiance utilisable : l'écart
   type de Poisson sur 7 est de ±2,6, soit ±38 %. Deux modèles ne peuvent pas
   être départagés dans ce bruit.

2. **Le MASE est mécaniquement inutilisable sur les quatre plis.** Le seuil
   d'instabilité déclaré dans `config.yaml` est **0,10** ; les dénominateurs
   observés valent 0,0024 / 0,0048 / 0,0156 / 0,0106 — soit **6 à 41 fois sous le
   seuil**. Pour mémoire, FLOUSSY PROPRE ne franchissait ce seuil que sur le
   pli 1 (0,0859). Ici, **aucun pli ne produit un MASE interprétable.**

3. **Le MAE est trompeur par construction.** Avec 99,79 % de zéros, la baseline
   `zero` atteint un MAE de 0,0021 à la maille 15 min et **est optimale au sens
   du MAE** : la médiane conditionnelle est nulle partout. Tout modèle qui prédit
   quoi que ce soit de non nul **dégrade** le MAE. C'est déjà ce qui a été
   observé à l'étape 6b à la maille jour, où LightGBM affiche MAE 4,734 contre
   0,411 pour `zero` — un ratio de 11,5.

4. **Les plis mesurent des régimes différents et non ordonnés.** Le volume de
   validation fait 7 → 14 → 45 → 26. Contrairement à FLOUSSY PROPRE où la
   progression était monotone (253 → 598 → 1 073 → 2 396), ici **le pli 4 — celui
   qui ressemble le plus au futur — est en retrait par rapport au pli 3.** Il
   n'existe donc même pas de « pli juge » privilégié : le pli le plus récent est
   dans une phase de reflux dont on ignore si elle se poursuit.

**Signalement explicite demandé par la consigne :** les plis 1 et 2 (7 et 14
transactions de validation) sont **quasi vides et doivent être écartés de toute
évaluation**. Les plis 3 et 4 sont posés sur un régime différent de leur propre
entraînement, avec 45 et 26 transactions — soit encore trop peu.

---

## 12. Comparaison FLOUSSY PROPRE / FLOUSSY TIER

| Caractéristique | FLOUSSY (Propre) | FLOUSSY TIER | Même comportement ? |
|---|---|---|---|
| **Volume total** | 4 541 | **103** | **Non** — ×44 |
| **Densité 15 min** | 6,92 % | **0,212 %** | **Non** — ×33 |
| **Zéros** | 93,08 % | **99,788 %** | **Non** — 4,4 fois moins de créneaux actifs relativement |
| **Jours actifs** | 326 / 502 (64,9 %) | **73 / 502 (14,5 %)** | **Non** |
| **Croissance** | Exponentielle continue, ×1,5/mois sur 8 mois, non stabilisée | Hausse ×9,9 début 2026 **puis reflux** (22 → 12 → 9) | **Non** |
| **Intermittence** | Dense en régime récent (73,4 % de zéros) | **Très intermittente / rare** (ADI 15 min = 472) | **Non** |
| **E[y \| y>0]** | 1,36 (jusqu'à 1,48 en récent), max 9 | **1,010**, max **2** | **Non** — distribution dégénérée |
| **Profil 15 min** | Plat, stable (χ² p = 0,298) | Plat (χ² p = 0,681), **56 slots actifs sur 96, max 5 tx** | Plat dans les deux cas, mais **non estimable** ici |
| **Profil horaire** | Stable, corr. 0,97-0,998 entre fenêtres | χ² p = 0,001 mais **corr. ancien/récent = 0,389** | **Non** — non estimable |
| **Saisonnalité hebdo.** | Stable, corr. 0,97-0,99 | **χ² p = 0,223, non significative** | **Non** |
| **Lag_1** | 0,218 (régime récent) | **0,031** — 4 paires informatives | **Non** |
| **Lag_96** | 0,127 | **0,006** — 1 paire informative | **Non** |
| **Lag_672** | 0,143 | **0,006** — 1 paire informative | **Non** |
| **Rupture** | Sortie de dormance sept. 2025, nette (gain 33-69 %), + croissance continue | **Une seule date** (2026-01-08), gain 19,9 %, **durabilité non établie** | **Non** |
| **Var / moyenne** | 1,70 (surdispersion stable) | **1,017 (Poisson pur)** | **Non** |
| **Folds** | 4 plis exploitables, progression monotone 253→2 396, MASE instable sur le pli 1 seul | **7 / 14 / 45 / 26 transactions**, non monotone, **MASE instable sur les 4 plis** | **Non** |
| **Maille officielle actuelle** | 15 min (conservé dans LGBM 15 min) | **jour** (config.yaml, hors périmètre) | **Non** |

**Verdict de l'étape 10 : les deux produits ne sont statistiquement similaires
sur aucune des dimensions mesurées.** La proximité des noms est trompeuse.
FLOUSSY PROPRE est un produit dense en croissance dont le problème est
l'extrapolation d'un niveau ; FLOUSSY TIER est un produit rare dont le problème
est l'absence de données.

Le seul point commun est la **platitude du profil intra-horaire** — mais c'est
une propriété partagée par les 46 produits du panel, pas une signature de
parenté.

**Il ne faut donc pas appliquer à FLOUSSY TIER le traitement de FLOUSSY PROPRE.**
En particulier, l'inclure dans le LGBM 15 min actuel n'est justifié par aucune
des mesures ci-dessus.

---

## 13. Analyse des mailles candidates

| Maille | Nb observations | Densité | % zéros | Moyenne | Max |
|---|---:|---:|---:|---:|---:|
| 15 min | 48 192 | **0,212 %** | 99,788 % | 0,00214 | 2 |
| Heure | 12 048 | **0,830 %** | 99,170 % | 0,00855 | 2 |
| Jour | 502 | **14,54 %** | 85,458 % | 0,205 | 4 |
| Semaine | 72 | **48,61 %** | 51,4 % | 1,431 | 10 |
| Mois | 17 | — | — | 6,06 | 22 |

### 15 min

- Densité 0,212 %, soit **1 créneau actif sur 472**.
- 102 événements pour 48 192 observations et un jeu de features à 7 lags +
  4 moyennes glissantes.
- Lags sans information (§8 : 1 à 4 paires informatives).
- Profil intra-journalier non estimable (§6).

> **Une prévision directe à 15 min n'est pas raisonnable.** Ce n'est pas une
> question de performance attendue : il n'y a pas assez d'événements pour
> estimer, ni pour évaluer. Le MAE optimal est atteint par la prédiction
> constante zéro.

### 1 heure

L'agrégation horaire **quadruple la densité** (0,21 % → 0,83 %) — c'est
exactement le facteur 4 arithmétique, sans le moindre gain de structure : le
maximum horaire reste **2**, identique au maximum à 15 min, ce qui signifie qu'il
n'y a **presque jamais deux transactions dans la même heure**. Les événements
sont dispersés, pas groupés.

Conformément à la mise en garde de la consigne : **une agrégation ne crée pas
d'information.** Ici elle n'en révèle même pas — le passage à l'heure ne change
strictement rien au diagnostic. 99,17 % de zéros restent 99,17 % de zéros.

> **La maille horaire n'apporte rien.** Elle ne doit pas être retenue.

### Jour

C'est la seule maille où la série cesse d'être vide :

- **14,5 % de jours actifs**, 85,5 % de zéros ;
- moyenne 0,205, maximum 4, variance/moyenne 1,57 ;
- **502 observations** — suffisamment pour ajuster un modèle très simple, pas un
  LightGBM à 63 feuilles ;
- **c'est la seule maille où une autocorrélation apparaît** : 0,250 au retard 7,
  0,302 au retard 14 (§8).

Mais les limites restent sévères :
- 85,5 % de zéros signifie que la baseline `zero` reste optimale au sens du MAE
  (mesuré : 0,411 contre 4,734 pour LightGBM à l'étape 6b) ;
- l'ACF journalière est calculée sur une série dont les jours actifs sont
  concentrés sur janvier-mars 2026 ; une part est de la tendance, pas de la
  mémoire ;
- les 4 plis restent à 7 / 14 / 45 / 26 transactions de validation.

> **La maille jour est la moins mauvaise, et c'est déjà celle assignée par
> `config.yaml`.** Elle ne rend pas le produit prévisible pour autant. Le volume
> journalier est « plus stable » uniquement au sens où il est presque toujours
> zéro.

### Semaine / mois (hors périmètre de la question, mentionné pour complétude)

À la semaine, la densité atteint 48,6 % et l'ACF au retard 1 vaut 0,648 — c'est
la première maille où la série ressemble à une série temporelle. Mais 72
observations, dont 37 nulles, et un horizon hebdomadaire n'ont **aucun rapport
avec l'objectif métier** (prévision d'activité infra-journalière). À mentionner
à l'encadrant seulement si l'usage métier tolère un agrégat de pilotage.

---

## 14. Risques statistiques

| Risque | Présent ? | Détail |
|---|---|---|
| **MAE trompeuse** | **Critique** | Avec 99,79 % de zéros, `zero` est optimale au sens du MAE. Un MAE de 0,0021 « excellent » ne signifie que « le modèle prédit zéro ». Déjà constaté : LGBM 4,734 vs zero 0,411 à la maille jour (6b). |
| **Prédiction zéro** | **Certain** | Sous perte Poisson ou MAE, tout modèle convergera vers ≈ 0 partout. C'est la solution optimale du problème posé, pas un défaut du modèle. |
| **Manque de données** | **Critique** | 103 transactions, 102 créneaux actifs. C'est le risque dominant, dont tous les autres découlent. |
| **Folds non représentatifs** | **Critique** | 7 / 14 / 45 / 26 transactions de validation ; progression non monotone ; MASE instable sur **les 4 plis** (dénominateurs 6 à 41× sous le seuil 0,10). |
| **Instabilité** | **Critique** | Un seul jour à 4 transactions dans tout le développement. Le retrait d'une seule journée déplace les statistiques mensuelles. |
| **Mauvaise utilisation des lags** | **Élevé** | lag_672 n'a **qu'une seule paire informative** sur 48 192 lignes. L'inclure ne fait qu'ajouter du bruit et des occasions de sur-ajustement. |
| **Changement de régime** | **Modéré** | Une date candidate (2026-01-08), gain 19,9 %, non confirmée par la suite de la série (reflux avril-mai). |
| **Croissance** | **Modéré** | ×9,9 apparent mais non persistant. Risque symétrique : extrapoler une croissance qui a déjà cessé serait aussi faux que l'ignorer. |
| **Surdispersion** | **Absent** | Var/moyenne = 1,017. Aucune surdispersion. Tweedie et Negative Binomial n'ont **aucun paramètre à ajuster** ici — ils dégénéreraient vers Poisson. |
| **Fuite temporelle** | **Faible mais à surveiller** | Les features officielles sont en passé strict (audit §13 de `analyse_floussy_propre.md`, corr. 0,9995+). Le vrai risque ici est **la fuite d'analyste** : dater la rupture au 2026-01-08 en ayant regardé toute la série, puis l'utiliser comme feature ou comme borne de fenêtre. À proscrire. |
| **Sur-ajustement** | **Critique** | `num_leaves = 63` et `min_data_in_leaf = 200` face à 102 événements positifs : un seul arbre suffit à mémoriser toutes les occurrences. |
| **Sur-interprétation du χ² horaire** | **Élevé** | p = 0,001 est formellement significatif mais ne code que l'effet jour/nuit générique sur 102 points ; il ne justifie pas un profil horaire estimable. |

---

## 15. Classification finale

> ## **G — Produit trop rare / inévaluable**
> *(avec une composante D « naissant » et E « changement de régime », toutes deux
> rejetées à l'examen quantitatif)*

### Justification quantitative

| Critère de classement | Mesure | Verdict |
|---|---|---|
| Volume total | **103 transactions / 502 jours** | Sous tout seuil d'évaluabilité |
| Densité 15 min | **0,212 %** (1 créneau sur 472) | Inévaluable à 15 min |
| Créneaux actifs | **102** pour 48 192 observations | Inévaluable |
| Volume par pli de validation | **7 / 14 / 45 / 26** | Aucun pli exploitable |
| Dénominateur MASE | 0,0024 / 0,0048 / 0,0156 / 0,0106 | **4 plis sous le seuil 0,10** |
| E[y \| y>0] | **1,010**, max 2 | Aucune quantité à prévoir |
| Corrélation max des lags 15 min | **0,046** | Aucun signal |
| Structure calendaire | χ² hebdo p = 0,223 | Non significative |
| Baseline optimale | `zero` (MAE 0,411 vs LGBM 4,734, maille jour) | Le modèle perd déjà |

### Pourquoi pas D (naissant) ?

La première transaction date du **2025-01-05**, soit le 5ᵉ jour de l'historique.
Le produit n'est pas apparu récemment : il existe depuis le bord gauche des
données et émet à très bas bruit depuis 502 jours. **502 jours d'existence et
103 transactions ne définissent pas un produit naissant — ils définissent un
produit rare.** Conformément à la consigne, je ne le qualifie donc pas de
« naissant et prévisible » : il n'est ni l'un ni l'autre.

### Pourquoi pas E (changement de régime) ?

Une date candidate existe (2026-01-08), mais son gain de variance est faible
(19,9 %), le régime post-rupture n'est pas stable (22 → 12 → 9 transactions
mensuelles) et les 30 derniers jours sont en dessous de la moyenne du régime.
Un changement de régime se traite en coupant l'historique ; couper ici laisserait
**80 transactions** — ce qui ne change pas la conclusion.

### Pourquoi pas C (intermittent) au sens modélisable ?

FLOUSSY TIER *est* intermittent au sens strict (ADI = 6,9 au jour, CV² = 0,0096 —
classe « intermittente » de Syntetos-Boylan). Mais la catégorie C sous-entend
qu'un modèle intermittent est applicable. Croston et ses variantes ont besoin
d'estimer **deux** quantités : la taille de demande et l'intervalle. Ici la taille
est constante à 1 (rien à estimer) et l'intervalle varie de 1 à 127 jours sur
73 observations. **C est une description correcte, G est la conclusion
opérationnelle.**

---

## 16. Modèles candidats

Conformément à la consigne, **je ne propose que les modèles réellement justifiés
par les observations** — et j'écarte explicitement les autres.

### Retenus

**1. Baseline `zero`** *(déjà mesurée : MAE 0,411 à la maille jour)*
- *Problème résolu* : établir la barre que tout modèle doit battre.
- *Pertinence* : avec 85,5 % de zéros au jour et 99,79 % à 15 min, `zero` est
  l'optimum du MAE. C'est la référence honnête.
- *Données* : aucune.
- *Test minimal* : déjà fait (6a). À reprendre comme référence unique.

**2. Moyenne mobile longue à la maille jour (taux d'occurrence)**
- *Problème résolu* : fournir une estimation non nulle du **taux** d'événements
  (≈ 0,5 tx/jour), utile pour le dimensionnement même si elle est battue au MAE.
- *Pertinence* : puisque E[y|y>0] ≡ 1, prévoir le taux revient à prévoir le
  volume. Une moyenne mobile 28 ou 56 jours suit le niveau sans supposer de
  structure inexistante. Les baselines 6a montrent déjà `moyenne_mobile_4s` à
  MAE 0,497 et `lissage_exponentiel` à 0,517 — battues par `zero`, mais elles
  sont les seules à produire un chiffre exploitable.
- *Données* : série journalière seule.
- *Test minimal* : comparer sur les plis 3 et 4 le **MAE**, le **biais total**
  `(Σŷ − Σy)/Σy` et la **déviance de Poisson** — cette dernière étant la seule
  des trois qui ne récompense pas la prédiction nulle systématique.

**3. Modèle Poisson à intensité constante par fenêtre (référence statistique)**
- *Problème résolu* : donner un intervalle de prévision honnête plutôt qu'un
  point.
- *Pertinence* : Var/moyenne = 1,017 — la série **est** un Poisson homogène par
  morceaux, à un excellent degré d'approximation. C'est le modèle le plus simple
  compatible avec les données, et il est probablement le modèle correct.
- *Données* : volume journalier sur une fenêtre récente.
- *Test minimal* : ajuster λ sur l'entraînement de chaque pli, vérifier la
  **couverture** de l'intervalle de Poisson à 80 % et 95 % sur la validation.
  Si la couverture est correcte, cela **démontre qu'il n'y a rien de plus à
  modéliser** — le résultat le plus utile que cette phase puisse produire.

### Écartés, avec justification

| Modèle | Pourquoi écarté |
|---|---|
| **LGBM 15 min** | 102 événements, aucun lag informatif (max corr. 0,046, 1 à 4 paires informatives), `num_leaves = 63` face à 102 positifs. Sur-ajustement garanti, prédiction ≈ 0 partout. |
| **LGBM 1 h** | L'agrégation ne crée pas d'information ; max horaire = 2 = max 15 min. Aucun changement de diagnostic. |
| **LGBM jour** | **Déjà testé (6b) : MAE 4,734 contre 0,411 pour `zero`.** Le modèle perd d'un facteur 11,5. Inutile de refaire. |
| **Croston / SBA / TSB** | Conçus pour estimer *taille* × *intervalle*. La taille est constante à 1 : la moitié du modèle est vide. Ce qui reste est une moyenne mobile exponentielle sur les intervalles — donc le modèle 2, en plus compliqué. TSB serait le moins mauvais (il met à jour la probabilité même sans demande), mais n'apporterait rien de plus qu'une moyenne mobile sur 73 jours actifs. |
| **Hurdle / two-stage** | Le second étage modélise E[y \| y>0] = **1,010 avec un écart-type de 0,099**. Il n'a rien à apprendre. Un hurdle dégénère exactement en son premier étage. |
| **Tweedie** | Le paramètre `variance_power` s'interpole entre Poisson (1,0) et gamma (2,0) pour capter la surdispersion. Var/moyenne = 1,017 ⇒ l'optimum est à 1,0, c'est-à-dire **Poisson**. Le paramètre n'a rien à calibrer. |
| **Negative Binomial** | Même argument : le paramètre de dispersion tendrait vers l'infini (limite Poisson). Ajouter un paramètre non identifiable sur 103 observations positives. |
| **Modèle saisonnier** | χ² hebdomadaire p = 0,223, effets début/fin de mois de l'ordre de 10 % sur quelques transactions, profil horaire non stable dans le temps (corr. 0,389). Il n'y a pas de saisonnalité à modéliser. |
| **Classification binaire P(y>0)** | Techniquement équivalente au modèle Poisson (§9) mais avec 102 positifs sur 48 192, la classe positive est à 0,21 % — sous tout seuil d'apprentissage raisonnable, et sans features informatives pour la séparer. |

---

## 17. Plan de TESTER

Protocole **minimal, volontairement réduit**. La logique : sur un produit à 103
transactions, multiplier les variantes multiplie les occasions de trouver un
gagnant par hasard. Trois variantes au maximum.

**1. Quelles baselines tester ?**
`zero` (référence), `moyenne_mobile_4s` et `lissage_exponentiel` — les trois déjà
disponibles dans le protocole officiel, sans en ajouter. À la maille **jour**.

**2. Quelle maille tester en premier ?**
**Jour**, et seulement jour. C'est la maille assignée par `config.yaml` et la
seule où la série n'est pas vide.

**3. Faut-il tester LGBM 15 min ?**
**Non.** Densité 0,212 %, aucun lag informatif, 102 événements. Le résultat est
prévisible sans l'exécuter et ne fournirait aucune information. Ne pas l'inclure
dans le LGBM 15 min actuel.

**4. Faut-il tester une autre maille ?**
**Non.** L'heure n'apporte rien (§13). La semaine sort de l'objectif métier ;
elle ne peut être envisagée que si l'encadrant valide explicitement un agrégat de
pilotage, ce qui est une décision métier, pas statistique.

**5. Faut-il tester un modèle statistique spécialisé ?**
**Un seul : le Poisson à intensité constante par fenêtre**, et non pour gagner,
mais pour **tester l'hypothèse nulle « il n'y a rien à modéliser »**. C'est le
test décisif de cette phase.

**6. Combien de variantes maximum ?**
**Trois** :
- V1 — `zero` (référence) ;
- V2 — moyenne mobile 28 jours du taux journalier ;
- V3 — Poisson à λ constant estimé sur les 90 derniers jours d'entraînement, avec
  intervalles de prévision.

**7. Quels critères permettront de décider ?**

| Critère | Seuil | Rôle |
|---|---|---|
| **Déviance de Poisson** sur les plis 3 et 4 | juge principal | seule métrique qui ne récompense pas la prédiction nulle systématique |
| **Biais total** `(Σŷ − Σy)/Σy` par pli | \|biais\| < 30 % | mesure si le volume est correctement dimensionné |
| **Couverture de l'intervalle Poisson à 80 %** (V3) | 70-90 % observé | si la couverture est correcte, la série est un Poisson homogène et **aucun modèle ne fera mieux** |
| **MAE** | rapporté, **jamais décisif** | il désignera `zero` ; à publier pour la transparence, pas pour trancher |
| **MASE** | **exclu** | dénominateurs 6 à 41× sous le seuil 0,10 sur les 4 plis |
| **Plis 1 et 2** | **exclus** | 7 et 14 transactions de validation |

**Règles anti-fuite communes :** découpage officiel `generer_plis()` conservé
tel quel ; test scellé (`date >= 2026-05-18`) fermé ; **la date de rupture
2026-01-08 ne doit pas être utilisée comme feature ni comme borne de fenêtre
d'entraînement** — elle a été identifiée en observant toute la série de
développement, l'utiliser serait une fuite d'analyste ; aucune statistique
calculée sur la validation ne remonte dans les features.

**8. Critère d'arrêt et sortie du champ statistique.**
Si V3 montre une couverture correcte de l'intervalle de Poisson — ce que
Var/moyenne = 1,017 rend très probable — alors la conclusion est que **FLOUSSY
TIER est un processus de Poisson de faible intensité sans structure exploitable**.
La question à porter à l'encadrant cesse alors d'être « quel modèle ? » pour
devenir « quelle gestion non-ML ? », par cohérence avec le traitement des 13
produits du groupe G
([`decision_g_produits_inevaluables.md`](decision_g_produits_inevaluables.md)).

---

## Tableau final

| Critère | Résultat FLOUSSY TIER | Interprétation |
|---|---|---|
| **Densité 15 min** | 0,212 % (102 / 48 192) | 1 créneau actif sur 472 — inévaluable à cette maille |
| **% zéros** | 99,788 % | Prédiction nulle optimale au sens du MAE |
| **Jours actifs** | 73 / 502 (14,5 %) | Le produit est inactif 6 jours sur 7 |
| **Volume total** | 103 transactions | 14ᵉ plus petit produit sur 46 ; 44× moins que FLOUSSY PROPRE |
| **Croissance** | ×9,9 apparent (0,062 → 0,615 tx/j), **puis reflux** (22 → 12 → 9 tx/mois) | Hausse non persistante ; compatible avec du bruit de Poisson |
| **Intermittence** | ADI = 472 créneaux (6,9 jours) ; CV² conditionnel = 0,0096 | **Très intermittent / rare** ; taille de demande constante à 1 |
| **Structure intra-journalière** | 56 slots actifs sur 96, max 5 tx ; χ² intra-heure p = 0,681 ; corr. profil ancien/récent = **0,389** | Plate et **non estimable** — pas de justification pour 15 min |
| **Structure calendaire** | χ² hebdo p = 0,223 ; ouvré/week-end ×1,67 (n.s.) ; aucun effet début/fin de mois | **Aucune structure exploitable** |
| **Lag_1** | 0,031 — **4 paires informatives** | Aucun signal |
| **Lag_96** | 0,006 — **1 paire informative** | Aucun signal |
| **Lag_672** | 0,006 — **1 paire informative** | Aucun signal |
| **Rupture** | Une date : **2026-01-08**, gain 19,9 % | Amplitude modeste, **durabilité non établie** (reflux avril-mai) |
| **Folds actifs** | 4 / 4, mais **7 / 14 / 45 / 26** transactions de validation | Plis 1 et 2 quasi vides ; MASE instable sur **les 4** |
| **15 min candidate** | **Non** | 102 événements, lags nuls, profil non estimable |
| **1 h candidate** | **Non** | Densité ×4 arithmétique, max horaire = max 15 min = 2 : aucune information créée |
| **Jour candidate** | **Oui, par défaut** — c'est déjà la maille de `config.yaml` | Seule maille non vide (14,5 % actifs) et seule ACF non nulle (0,25-0,30 aux retards 7-14), mais LGBM y perd déjà contre `zero` (4,734 vs 0,411) |

---

## Conclusion

**1. Quel est le comportement statistique de FLOUSSY TIER ?**
Un **processus de comptage rare, quasi Poisson homogène** (Var/moyenne = 1,017),
d'intensité très faible et lentement variable : 103 transactions en 502 jours,
102 créneaux actifs, une transaction par créneau actif dans 101 cas sur 102. Ni
saisonnalité hebdomadaire significative, ni profil horaire estimable, ni
autocorrélation à 15 min.

**2. Est-il réellement comparable à FLOUSSY PROPRE ?**
**Non, sur aucune des 15 dimensions mesurées** (§12). Volume ×44, densité ×33,
E[y|y>0] 1,01 contre 1,36, lag_1 0,031 contre 0,218, folds à 7-45 transactions
contre 253-2 396. La proximité des noms n'a aucune contrepartie statistique. Le
traitement de FLOUSSY PROPRE ne doit pas lui être appliqué.

**3. Est-il suffisamment dense pour envisager 15 min ?**
**Non, très largement.** 0,212 % de densité, un créneau actif sur 472.

**4. Est-il en croissance ou en changement de régime ?**
Ni l'un ni l'autre de façon établie. Une hausse ×9,9 apparaît autour du
2026-01-08 (rupture unique, gain 19,9 %), **portée à 99,4 % par l'occurrence**,
mais elle n'est pas persistante : le volume mensuel retombe de 22 (février-mars)
à 12 (avril) et 9 (mai, 17 jours). Les 30 derniers jours sont sous la moyenne du
régime récent.

**5. Est-il suffisamment évalué avec les 4 folds ?**
**Non.** Les plis de validation contiennent 7, 14, 45 et 26 transactions, la
progression n'est pas monotone (le pli 4 est en retrait sur le pli 3), et le
dénominateur du MASE est 6 à 41 fois sous le seuil d'instabilité de 0,10 déclaré
dans `config.yaml` **sur les quatre plis**. Les plis 1 et 2 doivent être écartés.

**6. Quelle est la principale difficulté statistique ?**
**Le manque de données, dont tout le reste découle.** 103 transactions ne
permettent ni d'estimer un profil, ni d'identifier une rupture avec confiance, ni
de départager deux modèles. Difficulté immédiatement suivante : **le MAE est
trompeur** — la prédiction constante zéro y est optimale, et l'a déjà démontré
(LGBM 4,734 contre `zero` 0,411 à la maille jour).

**7. Quelle maille semble la plus prometteuse ?**
**Le jour**, qui est déjà la maille assignée dans `config.yaml`. C'est la seule
où la série n'est pas vide (14,5 % de jours actifs) et la seule où une
autocorrélation apparaît (0,25 au retard 7, 0,30 au retard 14). L'heure
n'apporte rien : agréger ne crée pas d'information.

**8. Quels modèles faut-il tester ensuite ?**
Trois seulement : `zero`, une moyenne mobile 28 jours du taux journalier, et un
**Poisson à intensité constante avec intervalles de prévision**. Tous les autres
sont écartés avec justification (§16) — en particulier hurdle et Tweedie, dont
les paramètres n'ont rien à estimer puisque E[y|y>0] ≡ 1 et Var/moyenne = 1,02.

**9. Quel est le protocole minimal de TESTER ?**
Maille jour, plis 3 et 4 uniquement, trois variantes maximum, juge principal =
**déviance de Poisson** et **couverture de l'intervalle de prévision**, MAE
publié mais non décisif, **MASE exclu**. Objectif du test : non pas trouver le
meilleur modèle, mais **établir si l'hypothèse « Poisson homogène sans structure »
est rejetable**. Si elle ne l'est pas, la question sort du champ statistique et
rejoint celle des 13 produits du groupe G.

---

**Aucune décision finale n'est prise. Aucun modèle n'a été entraîné. Aucun
fichier officiel du projet n'a été modifié. Le test scellé n'a pas été ouvert.**
