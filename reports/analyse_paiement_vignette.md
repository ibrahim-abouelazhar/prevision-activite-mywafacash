# Analyse ciblée — « Paiement Vignette »

**Phase COMPRENDRE → ANALYSER uniquement.** Aucun modèle n'a été entraîné. Aucune
modification de `config.yaml`, des variables officielles, des plis, du modèle ni des
données. `charger_test()` n'est appelé nulle part : tout passe par
`decouper_developpement()`. Les scripts d'analyse sont temporaires et hors du dépôt
(répertoire de travail de session).

Sources : `data/processed/features_15min.parquet` via `charger_variables(config, "15min")`,
plis via `generer_plis()` (`src/models/data_preparation.py`), périmètre de développement
via `decouper_developpement()`.

---

## 1. Objectif

Le triage préliminaire signalait pour Paiement Vignette une ACF journalière ≈ +0,68, une
concentration en janvier ≈ 86 %, deux campagnes historiques et un pli 1 vide — profil
compatible avec une **campagne annuelle de vignette** (taxe automobile marocaine, payable
en début d'année).

La question n'est pas de constater cette concentration, mais de déterminer si elle
constitue un **signal annuel apprenable** ou une **répétition insuffisante**. Le présent
document répond aux 15 étapes demandées, classe le produit et propose un protocole de
test — sans décision finale.

---

## 2. Données

| Élément | Valeur |
|---|---|
| Périmètre | développement uniquement, 2025-01-01 → 2026-05-17 |
| Jours observés | 487 |
| Lignes 15 min | 46 641 |
| Première transaction | 2025-01-15, créneau 48 (11:45) |
| Dernière transaction | 2026-05-17 |
| Volume total (dev) | **305 transactions** |

**Avertissement de lecture** : le produit pèse 305 transactions sur ~7,3 M dans le
développement, soit **0,004 %** du volume. Toutes les statistiques qui suivent portent sur
des effectifs à deux ou trois chiffres. Aucune d'entre elles n'a la précision qu'un tableau
laisse spontanément supposer.

**Note technique** : 207 lignes ont `nb_transactions` manquant (dtype `Int64`), sur la plage
2025-02-23 → 2026-03-31. Elles sont traitées comme 0 dans cette analyse. Elles ne portent
aucun volume observé et ne changent aucune conclusion, mais le point est signalé car il
casse silencieusement les agrégats `numpy` (une somme renvoie `NaN`) — c'est un piège de
manipulation, pas un problème de données.

---

## 3. Diagnostic général (étape 1)

| Critère | Valeur |
|---|---|
| Volume total | 305 |
| Jours observés | 487 |
| Jours actifs | **72** |
| Part des jours actifs | **14,78 %** |
| Créneaux 15 min | 46 641 |
| Créneaux actifs | **255** |
| Densité 15 min | **0,547 %** |
| Moyenne (15 min) | 0,00654 |
| Médiane | 0 |
| q90 / q99 / q99,9 | 0 / 0 / 1 |
| Maximum sur un créneau | **4** |
| Variance | 0,00907 |
| Variance / moyenne | **1,387** |
| % de zéros | **99,45 %** |
| Moyenne conditionnelle (y > 0) | 1,196 |
| Médiane conditionnelle | 1 |

Distribution des créneaux positifs : **1 → 214 créneaux ; 2 → 33 ; 3 → 7 ; 4 → 1**.

Lecture : à la maille 15 min, ce produit n'a pas de « niveau » à prévoir. Il a des
**événements unitaires**. 84 % des créneaux actifs valent exactement 1. Le maximum absolu
sur 487 jours est 4. Le ratio variance/moyenne de 1,39 est très proche de 1 — signature
d'un **processus de Poisson quasi pur**, c'est-à-dire d'un tirage aléatoire dont seule
l'intensité peut être modélisée, jamais la réalisation.

Concentration temporelle :

| Période | Volume | Part du total |
|---|---|---|
| Janvier 2025 | 43 | 14,10 % |
| Janvier 2026 | 217 | **71,15 %** |
| Tous janviers | 260 | **85,25 %** |
| Décembre + janvier + février | 286 | **93,77 %** |

Les 86 % annoncés par le triage sont confirmés (85,25 %). Mais le tableau montre déjà le
problème central : cette concentration n'est pas symétrique entre les deux années. Janvier
2026 pèse à lui seul 71 % du total, janvier 2025 seulement 14 %.

---

## 4. Historique des campagnes (étape 2)

Les frontières ne sont pas décrétées « janvier » ; elles sont lues sur la série. La règle
appliquée : une campagne est une plage où les jours actifs s'enchaînent avec des écarts
≤ 5 jours, terminée par un écart ≥ 10 jours.

**Campagne C1** — l'activité démarre le 2025-01-15 (première transaction du produit dans
tout l'historique), s'enchaîne quotidiennement jusqu'au 2025-01-31, puis un dernier jour
isolé le 2025-02-03, suivi de 23 jours de silence.

**Campagne C2** — l'activité redémarre le 2025-12-17, se poursuit avec des trous courts
jusqu'au 2026-02-06, puis retombe à des jours isolés (10 jours de silence ensuite).

| Campagne | Début | Fin | Jours actifs | Volume | Moyenne/jour actif | Médiane/jour actif |
|---|---|---|---|---|---|---|
| **C1** | 2025-01-15 | 2025-02-03 | 15 | **44** | 2,93 | 3,0 |
| **C2** | 2025-12-17 | 2026-02-06 | 38 | **238** | 6,26 | 4,5 |

Détail complémentaire :

| Campagne | Fenêtre (j) | Max journalier | Créneaux actifs | Densité 15 min | Part du total |
|---|---|---|---|---|---|
| C1 | 20 | 9 | 41 | 2,14 % | 14,4 % |
| C2 | 52 | 26 | 194 | 3,89 % | 78,0 % |

**Hors campagne** : 23 transactions (7,5 %) réparties sur **19 jours actifs isolés**
(2025-02-26, 2025-04-18, 2025-07-03, 2025-07-30, 2025-09-27, puis toute la traîne de
2026-02 à 2026-05). Ces jours portent presque tous exactement 1 transaction. Ils
constituent un **bruit de fond permanent**, pas une campagne.

Point important sur C1 : la première transaction du produit dans tout l'historique est le
**2025-01-15**. Le développement commence le 2025-01-01. Il n'y a donc **aucune donnée
avant le 15 janvier 2025** — ce qui signifie que **C1 est potentiellement tronquée à
gauche**. Si la campagne 2025 avait démarré début janvier comme celle de 2026 (active dès
le 2025-12-17), son début nous est invisible. Nous ne pouvons pas savoir si C1 est une
campagne faible ou une campagne normale dont nous ne voyons que la fin.

---

## 5. Nombre de campagnes réellement observables (étape 3)

| Statut | Nombre | Détail |
|---|---|---|
| Périodes d'activité soutenue identifiées | **2** | C1, C2 |
| Campagnes **complètes** (début et fin observés) | **1** | C2 seule |
| Campagnes **partielles / tronquées** | **1** | C1, tronquée à gauche par le début du dev |
| Campagnes exploitables pour **apprendre** | **1** | C1 seule précède C2 dans le temps |
| Campagnes exploitables pour **valider hors échantillon** | **1** | C2 seule |

C'est le résultat déterminant de l'analyse, et il est plus sévère que ce que suggérait le
triage.

**Nous n'avons pas « deux campagnes ». Nous avons une campagne tronquée pour apprendre et
une campagne complète pour valider.** Soit, en termes d'apprentissage supervisé d'un cycle
annuel : **une seule transition observée** (C1 → C2), c'est-à-dire **zéro degré de liberté**.

Ce que cela implique statistiquement, énoncé sans détour :

- Avec deux points, on peut toujours tracer une droite. Le ratio C2/C1 = 5,41 est
  parfaitement « ajusté » par construction et n'a **aucune valeur prédictive** : il ne
  distingue pas une croissance de 441 %, un rattrapage après troncature de C1, un effet
  d'adoption d'un produit lancé en 2025, ou du bruit d'échantillonnage sur 44 observations.
- Il est **impossible de séparer l'effet annuel de la tendance**. Une campagne annuelle
  suppose un motif qui se répète ; une seule répétition observée ne permet pas de
  distinguer « motif répété » de « produit en croissance qui a démarré en janvier ».
- Aucune estimation de la **variabilité inter-campagnes** n'est possible. On ne peut pas
  calculer l'écart-type d'une population de taille 2, et encore moins en tirer un
  intervalle de prévision pour la campagne 3.

Conclusion de l'étape : **l'expression « saisonnalité annuelle confirmée » est ici
injustifiable.** Ce qui est établi, c'est une **concentration hivernale observée deux fois**.
C'est une hypothèse métier plausible, pas un fait statistique démontré.

---

## 6. Comparaison entre campagnes (étape 4)

| Mesure | C1 | C2 | Ratio C2/C1 |
|---|---|---|---|
| Volume | 44 | 238 | **5,41** |
| Jours actifs | 15 | 38 | **2,53** |
| Durée de la fenêtre | 20 j | 52 j | 2,60 |
| Volume / jour actif | 2,93 | 6,26 | 2,14 |
| Max journalier | 9 | 26 | 2,89 |
| Densité 15 min | 2,14 % | 3,89 % | 1,82 |
| Date de début observée | 15 janv. | **17 déc.** | décalage de **29 jours** |
| Date de fin observée | 3 févr. | 6 févr. | décalage de 3 jours |

**Dates de début : non stables.** C2 démarre le 17 décembre, C1 est visible à partir du
15 janvier. Même en admettant que C1 soit tronquée, C2 démontre que la campagne peut
commencer **en décembre**, donc que l'assimilation « campagne = janvier » est déjà fausse
sur l'unique campagne complète que nous possédons. Une règle « janvier » manquerait les
12 transactions de décembre 2025.

**Dates de fin : compatibles.** Début février dans les deux cas (3 puis 6 février). C'est
le seul élément de stabilité solide entre les deux campagnes.

**Volume : non stable.** Multiplication par 5,4. Avec un seul ratio observé, il est
impossible de dire si la campagne 3 vaudrait 238, 1 288, ou 100.

**Profil journalier.** En alignant les deux janviers sur le jour du mois :

| Jour de janv. | 2025 | 2026 | | Jour | 2025 | 2026 |
|---|---|---|---|---|---|---|
| 15 | 4 | 6 | | 24 | 1 | 4 |
| 16 | 2 | 7 | | 25 | 1 | 2 |
| 17 | 3 | 6 | | 26 | 0 | 12 |
| 18 | 1 | 2 | | 27 | 0 | 12 |
| 19 | 1 | 5 | | 28 | 2 | 5 |
| 20 | 0 | 18 | | 29 | 4 | 18 |
| 21 | 3 | 17 | | 30 | 5 | 18 |
| 22 | 4 | 9 | | 31 | **9** | **26** |
| 23 | 3 | 16 | | | | |

- Corrélation de Pearson des profils journaliers de janvier : **r = 0,718**
- Corrélation de Spearman : **r_s = 0,584**

Ce qui est **réellement similaire** : la **montée en charge vers la fin du mois**. Les deux
années culminent le **31 janvier** (9 et 26), et les deux montrent une accélération sur la
dernière semaine. C'est le trait le plus reproductible du produit, et il est cohérent avec
une **échéance de fin janvier** — hypothèse métier plausible pour une vignette, mais non
vérifiable dans les données seules.

Ce qui n'est **pas** similaire : le niveau (facteur 5), la largeur de la campagne, et la
présence même d'activité en décembre.

**Réponse à la question de l'étape 4** : la structure se répète suffisamment pour
soutenir une **forme** (montée vers fin janvier, extinction début février), mais **pas
suffisamment pour extrapoler un niveau**. Or à 15 minutes, c'est le niveau qui est
demandé, pas la forme.

---

## 7. Saisonnalité annuelle (étape 5)

Test sérieux de l'hypothèse, avec la limite explicitée.

**ACF journalière brute** :

| Lag | ACF |
|---|---|
| 1 j | +0,684 |
| 2 j | +0,608 |
| 7 j | +0,480 |
| 14 j | +0,228 |
| 28 j | +0,017 |
| 91 j | −0,057 |
| 182 j | −0,042 |
| 364 j | +0,679 |
| **365 j** | **+0,801** |

L'ACF à 365 jours de +0,80 semble spectaculaire. **Elle ne l'est pas.** Décomposition :

- Elle est calculée sur **123 paires seulement** (2026-01-15 → 2026-05-17) : c'est tout ce
  que permet un historique de 487 jours quand on décale de 365.
- Sur ces 123 paires : **86 sont des paires (0, 0)** — deux jours vides, mars-avril 2025
  face à mars-avril 2026. **15 sont des paires (>0, >0)**. 22 sont discordantes.
- Autrement dit, **70 % de la corrélation est portée par l'accord sur le vide**. L'ACF ne
  mesure pas « la campagne se répète », elle mesure « le produit est inactif au printemps
  les deux années » — ce qui est vrai mais sans valeur prédictive.

**Test décisif** : on recalcule la même ACF à lag 365 en retirant janvier et février.

> **ACF lag 365 hors jan/fév (78 paires) : −0,0379.**

Le signal annuel **disparaît entièrement**. Il n'y a pas de structure annuelle diffuse ; il
y a **un pic hivernal, vu deux fois**, et rien d'autre.

**Le +0,68 du triage ne devait pas être interprété comme une saisonnalité annuelle.** À
lag 1 l'ACF vaut +0,684 (persistance à court terme dans les campagnes), et la valeur
annuelle est un artefact d'accord sur les zéros. Les deux chiffres coïncident par hasard.

**Limite statistique fondamentale.** Estimer une composante annuelle exige des cycles
annuels répétés. Avec 487 jours, nous disposons de **1,33 cycle**. Toute ACF à lag 365 est
alors calculée sur une fenêtre de chevauchement non représentative et n'a aucune
interprétation valide. C'est un cas d'école de sur-lecture d'un coefficient.

---

## 8. Structure calendaire (étape 6)

**Par mois** (volume, jours actifs / jours du mois) :

| | jan | fév | mar | avr | mai | jun | jul | aoû | sep | oct | nov | déc |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **2025** | 43 (14/17) | 2 (2/28) | 0 | 1 (1/30) | 0 | 0 | 2 (2/30) | 0 | 1 (1/30) | 0 | 0 | 12 (8/31) |
| **2026** | **217 (26/31)** | 12 (7/28) | 3 (2/31) | 5 (5/30) | 7 (4/17) | — | — | — | — | — | — | — |

Structure de mois nette : janvier domine, décembre et février l'encadrent, le reste de
l'année est un bruit de fond de 0 à 2 transactions par mois.

**Par jour de semaine** — aucune structure hebdomadaire exploitable. Les jours actifs se
répartissent sur les sept jours ; l'ACF à lag 7 (+0,48) est un effet de **contiguïté des
campagnes** (pendant une campagne, tous les jours sont actifs), non un effet jour de semaine.

**Ouvré vs week-end** : le produit est actif les deux. Pendant C2, les samedis et dimanches
portent du volume (2026-01-17 : 6 ; 2026-01-24 : 4 ; 2026-01-31 : 26 — un samedi). Le pic
absolu de tout l'historique tombe un **samedi**. Ce n'est donc pas un produit de guichet
ouvré : c'est cohérent avec un paiement en ligne / self-service.

**Par jour du mois** : le volume se concentre sur la **fin de mois** (29, 30, 31 en tête),
et cette concentration existe dans les deux campagnes. C'est la structure calendaire la plus
robuste identifiée.

**Classification demandée (A/B/C/D)** : le produit relève de **C — campagne avec dates
métier**, avec une composante D. Précisément :

- ce n'est **pas** A (saisonnalité annuelle statistique) : non démontrable sur 1,33 cycle ;
- ce n'est **pas** B (règle de calendrier pure) : les dates de début varient de 29 jours
  entre les deux campagnes ;
- c'est **C** : les données sont compatibles avec une échéance administrative de fin
  janvier, mais **l'échéance elle-même n'est pas dans les données**.

**Observation statistique signalée sans explication métier** : le pic du 31 janvier dans
les deux années et l'accélération de la dernière semaine de janvier suggèrent fortement une
**date limite réglementaire**. Cette interprétation n'est pas dérivable des données ; elle
doit être **confirmée par l'encadrant ou par le métier** avant d'être utilisée. Elle est
ici consignée comme hypothèse, pas comme fait.

---

## 9. Structure intra-journalière (étape 7)

C'est l'étape qui tranche l'objectif initial du projet.

**Créneaux 15 min** — 64 slots sur 96 ont été touchés au moins une fois sur 487 jours.

| Slot | Heure | Volume | Part du total |
|---|---|---|---|
| 49 | 12:00 | 13 | 4,26 % |
| 69 | 17:00 | 10 | 3,28 % |
| 46 | 11:15 | 10 | 3,28 % |
| 50 | 12:15 | 10 | 3,28 % |
| 61 | 15:00 | 9 | 2,95 % |
| 51 | 12:30 | 9 | 2,95 % |
| 54 | 13:15 | 9 | 2,95 % |

**Part du top 5 slots : 17,0 % seulement.** Il n'y a **aucun créneau dominant**. Le slot le
plus chargé de tout l'historique porte 13 transactions cumulées sur 487 jours, soit une
transaction toutes les 37 occurrences de ce créneau.

**Profil horaire global** : 02h:4, 08h:8, 09h:14, 10h:28, 11h:31, 12h:39, 13h:19, 14h:23,
15h:21, 16h:19, 17h:28, 18h:12, 19h:20, 20h:11, 21h:15, 22h:8, 23h:1.

C'est une **large plage diurne 08h–22h**, avec un léger renflement à midi. Le produit ne
présente aucune signature de batch (contrairement à « Virement reçu » ou « Prélèvement
CNSS ») : les transactions arrivent à des heures d'humain, réparties sur toute la journée.

**Stabilité du profil entre campagnes** :

| Mesure | Valeur | Lecture |
|---|---|---|
| Corrélation profils **horaires** C1 vs C2 (en parts) | **r = 0,605** | modérée |
| Distance L1 des profils horaires | 0,589 | écart réel |
| Slots actifs C1 / C2 / communs | 31 / 62 / **29** | recouvrement partiel |
| Corrélation profils **slot 15 min** C1 vs C2 | **r = 0,313** | **faible** |
| Distance L1 des profils slot | **1,095** | proche de la disjonction (max 2) |

La dégradation de r = 0,605 (heure) à r = 0,313 (15 min) est le résultat clé de cette
étape. **En passant de l'heure au quart d'heure, le profil intra-journalier cesse d'être
reproductible.**

**Occupation d'un jour actif** : un jour actif touche en moyenne **3,54 créneaux sur 96**
(médiane 2, max 18), soit **3,7 % de la journée**. Et sur les 64 slots jamais vus actifs,
**13 n'ont été vus qu'un seul jour** de tout l'historique.

**Réponse à la question de l'étape 7** : **non.** Même en supposant le jour de campagne
parfaitement connu, la répartition intra-journalière n'est pas prévisible. Prévoir le
créneau reviendrait à prévoir **lequel des 96 quarts d'heure** recevra une transaction
unitaire, dans un processus dont le ratio variance/moyenne vaut 1,39 — c'est-à-dire du
Poisson. Ce n'est pas une limite de modèle : c'est une propriété du processus.

---

## 10. Intermittence (étape 8)

| Critère | Valeur |
|---|---|
| % de zéros (15 min) | **99,45 %** |
| Jours actifs | 72 / 487 (**14,78 %**) |
| Créneaux actifs | 255 / 46 641 (**0,547 %**) |
| Plages de zéros (jours) | 30 plages ; max **80 jours** ; médiane 4 ; moyenne 13,8 |
| ADI (intervalle moyen entre jours actifs) | **6,76** |
| CV² des volumes journaliers positifs | **1,497** |
| Volume moyen \| jour actif | 4,24 |
| Médiane \| jour actif | 2,0 |
| Max journalier | 26 |
| Moyenne \| créneau actif | 1,196 |
| Distribution des positifs | 1 → 214 ; 2 → 33 ; 3 → 7 ; 4 → 1 |

**Classification Syntetos-Boylan** (seuils usuels ADI = 1,32 ; CV² = 0,49) : ADI = 6,76 et
CV² = 1,50 placent le produit en **« lumpy »** — la catégorie la plus difficile, celle pour
laquelle la littérature considère qu'aucune méthode ne domine et que la prévision point est
peu utile.

**Distinction demandée, explicitement.** Le produit est-il *intermittent* ou *saisonnier
avec activité nulle hors campagne* ? La réponse est : **les deux, et c'est le problème**.

- Hors campagne, il est **saisonnier-nul avec bruit de fond** : 19 jours actifs isolés
  portant 23 transactions. Ce n'est pas un vide propre.
- **Pendant** la campagne, il **reste intermittent**. C'est le point contre-intuitif. Même
  au cœur de C2, la densité 15 min n'est que de **3,89 %** — 96,1 % de créneaux vides. Un
  jour de campagne touche 3,5 créneaux sur 96.

Un produit « saisonnier mais dense pendant la campagne » serait exploitable à 15 min sur la
fenêtre de campagne. **Ce n'est pas le cas ici.** Il n'existe aucune sous-période, si
étroite soit-elle, où Paiement Vignette soit dense à la maille 15 min.

---

## 11. Lags et autocorrélation (étape 9)

**Maille 15 min** :

| Lag | Sens | ACF |
|---|---|---|
| 1 | 15 min | +0,135 |
| 2 | 30 min | +0,132 |
| 3 | 45 min | +0,092 |
| 4 | 1 h | +0,102 |
| 96 | 1 jour | +0,119 |
| 672 | 1 semaine | +0,050 |
| 1 344 | 2 semaines | +0,038 |
| 2 688 | 4 semaines | +0,006 |

**Aucun lag 15 min ne dépasse +0,14.** Les variables `lag_1` … `lag_1344` du jeu officiel,
qui portent l'essentiel du pouvoir prédictif sur les produits denses, sont **quasi muettes**
ici. Et le peu qu'elles captent (lag_1 ≈ lag_2 ≈ +0,13) n'est pas de la structure : c'est
le simple fait que les créneaux actifs se regroupent dans les journées de campagne.

**Maille jour** : lag 1 = +0,684 ; lag 7 = +0,480 ; lag 28 = +0,017 ; lag 365 = +0,801.

**Comparaison brute vs après retrait du calendrier**, comme demandé :

| Mesure | Brute | Après retrait de jan/fév |
|---|---|---|
| ACF jour lag 365 | **+0,801** | **−0,038** |

C'est la ligne la plus importante du document. **Tout le signal annuel apparent est la
période de campagne.** Retirée, il ne reste rien — pas même une saisonnalité résiduelle
faible.

**Observations indépendantes réellement disponibles** : pour apprendre un effet annuel, ce
ne sont pas les 46 641 lignes 15 min qui comptent, ni les 487 jours. Ce sont les
**campagnes** : **n = 2**, dont une tronquée. Le rapport entre la taille apparente de
l'échantillon (46 641) et sa taille effective pour la question posée (≈ 1) est de l'ordre
de 46 000 pour 1. C'est ce facteur qui rend toute métrique de validation trompeuse ici.

---

## 12. Analyse des 4 plis officiels (étape 10)

Plis générés par `generer_plis(config, df)` — stratégie `fenetre_extensible`, 4 plis de
56 jours, développement 2025-01-01 → 2026-05-17.

| Pli | Train | Validation | Camp. train | Camp. val | Vol. train | Vol. val | J. actifs val | Créneaux actifs val | Densité val |
|---|---|---|---|---|---|---|---|---|---|
| **1** | 2025-01-15 → 2025-10-05 | 2025-10-06 → 2025-11-30 | 1 (tronquée) | **0** | 49 | **0** | **0** | **0** | **0,000 %** |
| **2** | 2025-01-15 → 2025-11-30 | 2025-12-01 → 2026-01-25 | 1 (tronquée) | 1 | 49 | **138** | 28 | 116 | 2,158 % |
| **3** | 2025-01-15 → 2026-01-25 | 2026-01-26 → 2026-03-22 | 2 | 1 (coupée) | 187 | **105** | 14 | 83 | 1,546 % |
| **4** | 2025-01-15 → 2026-03-22 | 2026-03-23 → 2026-05-17 | 2 | **0** | 292 | **13** | 10 | 10 | 0,187 % |

**Pli 1 — strictement vide.** Volume de validation = 0, jours actifs = 0, créneaux
actifs = 0. Conséquence à énoncer précisément : **toute métrique relative y est indéfinie**.
Le MASE a un numérateur nul pour un prédicteur zéro et un dénominateur naïf également nul
sur la fenêtre. Un modèle qui prédit constamment 0 obtient une erreur absolue nulle et
**gagne le pli sans avoir rien appris**. Ce pli ne contribue **aucune information** et doit
être **exclu de toute moyenne** — sinon il tire mécaniquement le score moyen vers le bas et
donne l'illusion d'une performance.

**Pli 4 — quasi vide.** 13 transactions sur 56 jours, densité 0,187 %. Il valide sur la
traîne post-campagne, où prédire zéro est presque optimal. Il ne teste pas la campagne.

**Pli 2 — le seul pli réellement informatif.** Il valide sur la montée de C2
(2025-12-01 → 2026-01-25, 138 transactions). **Mais son train ne contient que C1, elle-même
tronquée, soit 49 transactions.** Le modèle doit donc prévoir une campagne de 138
transactions en n'ayant jamais vu qu'une campagne partielle de 49. C'est exactement la
situation d'extrapolation hors domaine.

**Pli 3 — partiellement informatif, mais avantagé.** Il valide sur la fin de C2
(2026-01-26 → 2026-03-22, 105 transactions), et son train **contient déjà le début de la
même campagne C2** (jusqu'au 2026-01-25). Le modèle y bénéficie donc du niveau courant de
la campagne en cours via les lags et moyennes glissantes — ce n'est **pas** un test de
prévision de campagne, c'est un test de continuation. Le pli 3 surestimera la capacité du
modèle à anticiper une campagne.

**Réponse à la question demandée — un pli demande-t-il de prévoir une campagne jamais vue ?**
**Oui, le pli 2**, et c'est le seul qui pose vraiment la question. Il y répond avec un
train de 49 transactions.

**Bilan des plis** : sur 4 plis officiels, **1 est vide, 1 est quasi vide, 1 est un test de
continuation, 1 seul est un vrai test de campagne — avec un train insuffisant.** Le
protocole d'évaluation standard du projet **ne peut pas arbitrer** entre modèles sur ce
produit.

---

## 13. Risques de fuite (étape 11)

Aucune modification effectuée. Documentation seule.

**Variables calendaires présentes** dans le jeu officiel : `mois` (1-12), `jour_du_mois`
(1-31), `jours_depuis_debut_mois`, `jours_avant_fin_mois`, `jour_semaine`(+sin/cos),
`est_weekend`, `est_dimanche`, `heure`, `creneau`(+sin/cos), les variables Ramadan/Aïd, les
fériés, `regime_tarifaire`, `jours_depuis_bascule`.

**Vérification demandée** : il **n'existe pas** de variable `semaine_de_annee` ni
`jour_de_annee` dans `features_15min.parquet`. Les seules colonnes contenant « semaine »
sont `jour_semaine*` et `derniere_semaine_ramadan`. **C'est une bonne nouvelle** : la
variable qui aurait le plus directement encodé la position annuelle est absente.

**Risques identifiés, par ordre de gravité :**

1. **`mois` — risque réel, mais ce n'est pas une fuite au sens strict.** `mois = 1` est
   connu à l'avance pour toute date future ; l'utiliser est légitime. Le problème est
   différent et plus grave : **avec un seul janvier dans le train du pli 2, `mois = 1`
   n'est pas un motif appris, c'est un identifiant d'une observation unique.** Un arbre qui
   splitte sur `mois = 1` mémorise C1. La généralisation est indémontrable, pas fuitée.

2. **`jour_du_mois` combiné à `mois` — mémorisation fine.** Le couple (mois=1,
   jour_du_mois=31) identifie **un seul jour** dans le train du pli 2. Un modèle à capacité
   suffisante peut apprendre le pic du 31 janvier à partir d'une observation. C'est du
   sur-apprentissage indiscernable d'un apprentissage réussi sur ces plis.

3. **`jours_avant_fin_mois` — même mécanisme, plus insidieux.** Cette variable encode
   directement la structure « échéance de fin de mois » identifiée en §8. Elle est
   légitimement calculable pour le futur, donc pas fuitée, mais sur 2 campagnes elle
   fournit un raccourci qui n'est validé par aucun échantillon indépendant.

4. **Lags et fenêtres glissantes — pas de fuite constatée.** Le jeu applique `shift(1)`
   avant `rolling`, groupé par produit (vérifié dans les valeurs : `moy_96` et `moy_672`
   sont non nuls dès le premier jour actif, cohérent avec un historique décalé). **Aucune
   variable construite à partir du futur n'a été identifiée.**

5. **Risque de fuite inter-plis via la fenêtre extensible — pli 3.** Signalé en §12 : le
   train du pli 3 contient le début de la campagne validée. Ce n'est pas une fuite du code,
   c'est une propriété du protocole, mais l'effet sur ce produit précis est important et
   doit être retenu à l'interprétation.

**Conclusion de l'étape** : **aucune fuite technique détectée.** Le risque dominant n'est
pas la fuite mais la **mémorisation** — des variables parfaitement licites deviennent des
identifiants uniques quand l'événement n'a été observé qu'une fois. Aucune correction de
code ne résout cela ; seule une évaluation lucide le peut.

---

## 14. Analyse des mailles (étape 12)

| Maille | Cases | % non nulles | Moyenne | Max | Var/moyenne |
|---|---|---|---|---|---|
| **15 min** | 46 641 | **0,55 %** | 0,0065 | 4 | 1,39 |
| **Heure** | 11 669 | **1,82 %** | 0,026 | 7 | 1,94 |
| **Jour** | 487 | **14,78 %** | 0,626 | 26 | 9,88 |
| **Semaine** | 70 | **38,6 %** | 4,36 | 91 | 48,2 |

**15 min — non candidate.** Densité 0,55 %. Le profil intra-journalier n'est pas stable
entre campagnes (r = 0,313). Le maximum est 4. La question de l'étape 12 — « le jour étant
prévisible, la répartition intra-journalière est-elle assez stable ? » — reçoit une réponse
négative mesurée, pas supposée.

**1 heure — non candidate.** L'agrégation ×4 ne fait passer la densité que de 0,55 % à
1,82 %. Le profil horaire est plus stable (r = 0,605) mais reste modéré, et 98,2 % de cases
vides laisse le problème inchangé en nature. **L'agrégation ne sauve pas ce produit** parce
que le vide n'est pas du bruit à moyenner : c'est une absence réelle d'événements.

**Jour — la seule maille où le produit existe statistiquement.** 14,78 % de jours actifs,
max 26, une vraie dynamique de campagne. C'est à cette maille que la structure identifiée
(montée vers fin janvier, extinction en février) est visible et éventuellement modélisable.
Noter que le ratio variance/moyenne y monte à 9,88 : la maille jour est celle où il y a
enfin quelque chose à prévoir, donc aussi celle où c'est difficile.

**Semaine — à considérer.** 38,6 % de cases non nulles. Si l'objectif métier tolère un
horizon hebdomadaire, c'est la maille où le produit devient réellement dense. Elle n'était
pas dans la liste demandée mais mérite d'être signalée.

**Distinction demandée — prévision du jour vs prévision intra-journalière.** Elle est ici
tranchée nettement, et dans un seul sens : la difficulté n'est **pas** répartie entre les
deux. La prévision du **jour** de campagne est difficile mais a un support statistique
(72 jours actifs, une structure calendaire). La prévision **intra-journalière** n'a
essentiellement aucun support : 255 événements unitaires dispersés sur 64 créneaux, dont
13 vus une seule fois. Même un oracle donnant le volume journalier exact ne permettrait pas
de le répartir sur les créneaux autrement qu'au hasard.

**Note critique sur l'évaluation à 15 min.** Sur le développement :

- MAE d'un prédicteur **constamment nul** à 15 min : **0,00654**
- Dénominateur MASE naïf saisonnier (|y_t − y_{t−96}| moyen) : **0,01149**
- Donc **MASE ≈ 0,57 pour un modèle qui ne prédit jamais rien.**

Un modèle nul obtient un MASE nettement inférieur à 1 et paraîtrait « meilleur que la
baseline ». **Toute comparaison à 15 min sur ce produit est structurellement piégée.** Ce
point conditionne le protocole de test (§17, point 10).

---

## 15. Règles calendaires candidates (étape 13)

Analysées uniquement sur ce que les données autorisent. **Aucune date future n'est inventée.**

**R1 — « janvier »**. Prédire une intensité de campagne sur janvier, zéro ailleurs.
Couvrirait 85,25 % du volume. **Défaut mesuré** : rate les 12 transactions de décembre 2025
et les 12 de février 2026, soit toute la structure d'entrée et de sortie de C2. La règle
est fausse sur son unique campagne complète.

**R2 — « 15 décembre → 10 février »**. Couvrirait 93,77 % du volume (déc+jan+fév) et les
deux campagnes observées. **Défaut** : les bornes sont **ajustées sur les données mêmes**
qui serviraient à l'évaluer. Avec deux campagnes, ce calage n'est pas validable — c'est du
sur-ajustement de fenêtre.

**R3 — « fenêtre de campagne avec montée vers fin janvier »**. Profil en rampe culminant le
31 janvier. C'est la structure la plus reproductible (r = 0,718 sur le profil de janvier,
pic le 31 les deux années). **Défaut** : le niveau de la rampe est inconnu — le facteur 5,41
entre C1 et C2 n'est pas extrapolable.

**R4 — règle fondée sur la date limite officielle de la vignette.** **Cette règle nécessite
une information métier non disponible dans les données**, et c'est la conclusion à retenir
de cette étape. La structure observée (pic le 31 janvier, extinction début février) est
fortement compatible avec une échéance administrative. Si cette date est connue et stable,
elle transforme le problème : le produit passe de « campagne à dates aléatoires » à
« compte à rebours vers une échéance connue », ce qui rendrait une variable
`jours_avant_echeance` bien plus informative que `mois`. **Cette information doit être
demandée. Elle n'est pas déductible.**

**Verdict des règles** : R1 est réfutée par les données. R2 est non validable. R3 capture
la forme mais pas le niveau. **R4 est la seule voie réellement prometteuse et elle est
bloquée sur une donnée métier externe.**

---

## 16. Modèles candidats (étape 14)

Aucun n'est entraîné ici. Pour chacun : signal exploité, adéquation, faiblesse, test minimal.

**M1 — Prédicteur zéro (baseline de contrôle, pas candidat)**
1. Aucun signal. 2. Sert de **détecteur de piège métrique**, pas de solution. 3. Il ne
prévoit rien et obtient pourtant MASE ≈ 0,57 à 15 min. 4. À calculer **en premier**, sur
tous les plis : tout modèle qui ne le bat pas nettement est à rejeter, et son score
documente le biais du protocole.

**M2 — Baseline calendaire « moyenne du même jour de janvier »**
1. Profil journalier de janvier, seule structure reproductible (r = 0,718). 2. Directement
alignée sur ce que l'analyse a identifié. 3. Ne dispose que de C1 pour estimer le niveau de
C2 — sous-estimera d'un facteur ~5. 4. Évaluer à la maille **jour** sur les plis 2 et 3.

**M3 — Baseline calendaire à niveau recalé**
1. Forme de C1 + niveau ajusté sur le début de campagne observé. 2. Contourne l'obstacle
principal (niveau non extrapolable) en l'estimant en ligne plutôt qu'a priori. 3. Suppose
qu'on a déjà vu le début de la campagne — inutilisable pour anticiper avant décembre.
4. Maille jour, pli 2, mesurer l'erreur en fonction du nombre de jours de campagne observés.

**M4 — Modèle de comptage à la maille jour (Poisson / Tweedie / hurdle)**
1. Intensité journalière conditionnée au calendrier. 2. Le var/moyenne journalier de 9,88 et
la forte proportion de zéros correspondent au domaine du hurdle ; le Poisson simple est
sous-dispersé pour la maille jour. 3. **N'a que 2 campagnes pour estimer l'effet annuel** —
le problème n'est pas la vraisemblance choisie. 4. Maille jour, plis 2-3 uniquement,
comparaison à M2/M3.

**M5 — LGBM 15 min (le modèle officiel, périmètre élargi)**
1. Lags et calendrier. 2. **Non adapté** : tous les lags 15 min sont < +0,14, et la cible
vaut 0 dans 99,45 % des cas. 3. Convergera vers la prédiction constante ≈ 0 et obtiendra un
MASE flatteur sans contenu. 4. **Test minimal : ne pas le lancer.** L'analyse le réfute
avant l'expérience ; le lancer produirait un chiffre trompeur, pas une information.

**M6 — LGBM jour**
1. Calendrier + lags journaliers (lag 1 = +0,684). 2. La maille jour est la seule où le
produit existe. 3. **Risque majeur de mémorisation** via (`mois`, `jour_du_mois`) sur une
seule campagne d'entraînement au pli 2 ; et le pli 3 le flattera par continuation.
4. Uniquement **après** M2/M3, et **seulement s'il les bat au pli 2** — le pli où
l'extrapolation est réellement testée.

**M7 — Modèle saisonnier annuel (ETS/SARIMA à période annuelle)**
1. Composante annuelle. 2. **Inapplicable** : ces méthodes exigent au minimum 2-3 cycles
complets ; nous en avons 1,33. 3. Non identifiable — les paramètres saisonniers seraient
estimés sur une seule répétition. 4. **Aucun test.** À écarter sur argument statistique.

**M8 — Méthodes intermittentes (Croston, SBA, TSB)**
1. Intervalle inter-événements + taille d'événement, séparément. 2. Le produit est
formellement « lumpy » (ADI 6,76 ; CV² 1,50), leur domaine nominal. 3. Croston et ses
variantes sont conçues pour une demande intermittente **stationnaire**, sans saisonnalité —
elles lisseraient la campagne au lieu de la prévoir. 4. À la maille **jour** ou semaine,
comme **borne inférieure de référence**, pas comme solution.

**Recommandation de priorité : M1 (contrôle) → M2 → M3, à la maille jour. M6 seulement en
cas de succès de M2/M3. M5 et M7 à écarter.**

---

## 17. Classification finale

> **Catégorie G — Produit saisonnier / campagne**
> avec **réserve majeure de catégorie H (trop rare / inévaluable) à la maille 15 minutes**.

Justification quantitative :

**Pourquoi G** : 93,77 % du volume sur décembre-janvier-février ; deux périodes d'activité
soutenue nettement délimitées (44 et 238 transactions) séparées par 10 mois de bruit de
fond ; profil de janvier corrélé entre années (r = 0,718) avec pic le 31 janvier les deux
fois ; extinction début février les deux fois (3 et 6 février).

**Pourquoi la réserve H à 15 min** : densité 0,547 % ; 99,45 % de zéros ; max 4 sur un
créneau ; var/moyenne = 1,39 (Poisson quasi pur) ; profil slot entre campagnes r = 0,313 ;
3,54 créneaux occupés par jour actif sur 96 ; tous les lags 15 min < +0,14 ; **1 pli sur 4
strictement vide et 1 quasi vide** ; un prédicteur nul obtient MASE ≈ 0,57.

**Pourquoi ni C ni F** : ce n'est pas un simple produit intermittent (C) car l'intermittence
est structurée par une saison identifiable, et non un batch (F) car les transactions se
répartissent sur toute la plage 08h–22h avec un pic à midi — signature humaine, pas
d'horodatage machine. Le contraste avec « Virement reçu » (0,72 % de créneaux non nuls mais
concentration batch) et « Prélèvement CNSS » est net.

**Note de cohérence avec le diagnostic existant** : `decision_produits.csv` classe
Paiement Vignette en `non_previsible` / maille `jour` / `regime: indetermine`
(15,5 % de jours actifs). **La présente analyse confirme la maille jour et précise le
régime : `indetermine` doit se lire `saisonnier_campagne`.** Aucune modification n'est
effectuée ici — c'est une observation à porter à la décision.

---

## 18. Question fondamentale (étape 15) — peut-on apprendre cette campagne ?

> **Avons-nous assez de campagnes historiques indépendantes pour apprendre une saisonnalité
> annuelle ?**
>
> **Non. Et ce n'est pas une question d'algorithme.**

Nous disposons de **1,33 cycle annuel**, de **2 périodes de campagne** dont **1 seule
complète**, et donc de **1 seule transition observée**. Pour estimer un effet annuel avec un
intervalle de confiance, il faut au minimum 3 à 5 cycles ; pour le valider hors échantillon,
il en faut un de plus.

Ce que cela signifie concrètement : aucun modèle — LightGBM, SARIMA, Prophet, réseau de
neurones — ne peut extraire d'une seule répétition l'information nécessaire pour prévoir la
suivante. Le facteur 5,41 entre C1 et C2 est indécidable : croissance du produit,
troncature de C1, ou variabilité naturelle, les trois explications sont également
compatibles avec les données. **Aucune quantité de calcul ne lève cette ambiguïté.** Ce
n'est pas un problème de modélisation, c'est un problème d'échantillon.

**Informations supplémentaires qui changeraient la situation, par ordre d'utilité décroissante :**

1. **La date limite officielle de paiement de la vignette** (passée et à venir). C'est
   l'information la plus précieuse. Elle transformerait `mois`/`jour_du_mois` — variables
   qui mémorisent — en `jours_avant_echeance`, variable qui généralise. Elle est
   indispensable pour prévoir une campagne future dont la date bouge.
2. **L'historique antérieur à 2025** (campagnes 2023, 2024). Trois campagnes de plus
   feraient passer le problème de « indécidable » à « estimable ». C'est le seul levier qui
   attaque la cause racine.
3. **Le calendrier métier des campagnes** : dates officielles d'ouverture et de clôture, et
   toute prolongation exceptionnelle (une prolongation expliquerait la traîne de février).
4. **La confirmation du lancement du produit.** La première transaction est le 2025-01-15.
   S'agit-il du début du produit chez MyWafacash, ou d'une troncature de l'historique ?
   Cette question détermine si C1 est comparable à C2 — et donc si le ratio 5,41 signifie
   quoi que ce soit.
5. Le nombre de véhicules éligibles ou tout volumétrie externe de référence, comme
   régresseur de niveau.

**Le point 4 est une question fermée qui peut être posée immédiatement et qui change
l'interprétation de toute l'analyse.**

---

## 19. Tableau final

| Critère | Résultat | Interprétation |
|---|---|---|
| **Nombre de campagnes** | **2** (C1, C2) | Insuffisant pour estimer un cycle annuel |
| **Campagnes complètes** | **1** (C2 seule) | C1 tronquée à gauche par le début du dev (1ʳᵉ transaction 2025-01-15) |
| **Volume total** | **305** transactions | 0,004 % du volume du développement |
| **% volume en janvier** | **85,25 %** (déc+jan+fév : 93,77 %) | Concentration confirmée, mais janvier seul rate déc. et fév. |
| **Jours actifs** | **72 / 487 (14,78 %)** | Produit majoritairement inactif |
| **Densité 15 min** | **0,547 %** (255 / 46 641) | Trop faible pour une cible 15 min |
| **% zéros** | **99,45 %** | 84 % des créneaux actifs valent exactement 1 |
| **Profil intra-journalier** | 08h–22h, pic à midi, top 5 slots = **17 %** | Aucun créneau dominant ; 3,54 créneaux/jour actif |
| **Stabilité entre campagnes** | heure r = 0,605 ; **slot r = 0,313** ; L1 = 1,095 | Stable en forme à l'heure, **instable au quart d'heure** |
| **ACF annuelle** | brute **+0,801** ; hors jan/fév **−0,038** | **Artefact** : 86 des 123 paires sont (0,0) |
| **Structure calendaire** | **C** — campagne à dates métier | Début décalé de 29 j entre C1 et C2 ; fin stable (3 et 6 fév.) ; pic le 31 janvier les 2 ans |
| **Folds évaluables** | **1 sur 4** (pli 2) | Pli 1 **vide** ; pli 4 quasi vide (13) ; pli 3 = continuation, non extrapolation |
| **15 min candidate** | **NON** | Poisson quasi pur (var/moy 1,39), profil slot non reproductible, MASE nul ≈ 0,57 |
| **1 h candidate** | **NON** | Densité 1,82 % seulement ; l'agrégation ×4 ne change pas la nature du problème |
| **Jour candidate** | **OUI, seule maille viable** | 14,78 % de jours actifs, max 26, dynamique de campagne visible |
| **Règle calendaire candidate** | **OUI, mais bloquée** | R1 réfutée ; R2 sur-ajustée ; R3 capture la forme sans le niveau ; **R4 exige la date limite officielle** |

---

## 20. Plan de TESTER (phase suivante)

Protocole minimal, à valider avant exécution.

**1. Quelles baselines tester ?**
Trois, à la maille jour : **B0 = prédicteur zéro** (contrôle obligatoire), **B1 = moyenne du
même jour de janvier** (M2), **B2 = profil de campagne recalé sur le niveau courant** (M3).
Y ajouter la baseline métier du projet (`moyenne_mobile_4s`) pour comparabilité.

**2. Faut-il commencer par une règle calendaire ?**
**Oui.** C'est la seule approche dont le signal exploité (profil de janvier, r = 0,718) a
été positivement identifié. Un ML n'a rien de plus à exploiter ici, et beaucoup plus à
mémoriser.

**3. Quelle maille tester en premier ?**
**Le jour.** Sans discussion : c'est la seule maille où le produit a une existence
statistique.

**4. Faut-il tester 15 min ?**
**Non.** L'analyse le réfute en amont : profil slot r = 0,313, densité 0,547 %, lags
< +0,14, var/moyenne 1,39. Un test produirait un MASE < 1 sans contenu prédictif — un
résultat trompeur, pas une information. Si l'encadrant souhaite néanmoins une trace,
la lancer **uniquement** en regard de B0, pour **documenter le piège métrique**, et jamais
comme comparaison entre modèles.

**5. Faut-il tester jour ?** **Oui.** C'est le cœur du protocole.

**6. Faut-il tester un modèle saisonnier ?**
**Non** pour les modèles à composante annuelle explicite (SARIMA/ETS annuel) : non
identifiables sur 1,33 cycle. **Oui** pour un modèle de *campagne* au sens de B2, qui
n'estime pas de période mais recale un profil.

**7. Faut-il tester un modèle ML ?**
**Seulement en second temps**, et sous condition : LGBM jour (M6) uniquement si B1/B2
donnent un résultat exploitable, et **seulement jugé sur le pli 2**.

**8. Combien de variantes maximum ?**
**Quatre** : B0, B1, B2, et un seul ML jour. Au-delà, avec 1 pli informatif, on sélectionne
du bruit — le risque de sur-sélection dépasse le gain attendu.

**9. Quelle métrique utiliser pour décider ?**
**Pas le MASE moyen sur les 4 plis.** Le protocole recommandé :
- métrique principale : **MAE à la maille jour, sur le pli 2 uniquement** (le seul test
  d'extrapolation réel), rapportée à B0 ;
- métriques de campagne, plus interprétables que l'erreur point : **erreur sur le volume
  total de campagne**, **erreur sur la date de début**, **erreur sur la date du pic** ;
- le pli 3 rapporté **séparément** et étiqueté « continuation, non extrapolation » ;
- **plis 1 et 4 exclus de toute moyenne**, avec mention explicite du motif.

**10. Comment éviter qu'un prédicteur zéro gagne artificiellement ?**
C'est le risque central, et il est chiffré : **MASE ≈ 0,57 pour un modèle nul à 15 min**.
Quatre garde-fous :
- **B0 est calculé et publié systématiquement** ; tout score se lit relativement à lui, et
  un modèle qui ne le bat pas est déclaré sans valeur, quel que soit son MASE absolu ;
- **restreindre l'évaluation à la fenêtre de campagne** (par exemple 1ᵉʳ décembre –
  15 février) en plus de l'évaluation pleine période, pour que les 10 mois de vide ne
  diluent pas l'erreur ;
- **exclure les plis 1 et 4**, où prédire zéro est optimal ou quasi optimal ;
- **ajouter des métriques de campagne** (volume total, date de pic) qu'un prédicteur nul
  échoue par construction, alors qu'il réussit sur le MAE.

---

## 21. Conclusion

**1. Paiement Vignette est-il réellement saisonnier ?**
Il est **saisonnier au sens métier** — 93,77 % du volume sur décembre-février, deux
campagnes hivernales délimitées. Il **n'est pas saisonnier au sens statistique** : sur
1,33 cycle, la saisonnalité annuelle n'est pas estimable. L'ACF de +0,80 à lag 365 tombe à
**−0,04** dès qu'on retire janvier-février : ce coefficient ne mesurait que l'accord sur les
zéros du printemps.

**2. Combien de campagnes indépendantes ?**
**Deux périodes, une seule complète, une seule transition observée.** Pour l'apprentissage
d'un cycle annuel, l'effectif effectif est de **1**.

**3. Ces campagnes sont-elles suffisamment similaires ?**
**En forme, oui ; en niveau, non.** Le profil de janvier corrèle à r = 0,718, les deux
années culminent le 31 janvier et s'éteignent début février. Mais le volume est multiplié
par **5,41**, le début décale de **29 jours**, et le profil au quart d'heure ne corrèle
qu'à **r = 0,313**.

**4. Peut-on raisonnablement apprendre la campagne suivante ?**
**Sa forme, peut-être. Son niveau, non.** Et sans le niveau, une prévision de campagne
n'a guère d'usage opérationnel. L'obstacle n'est pas l'algorithme mais l'échantillon.

**5. Le signal est-il exploitable à 15 min ?**
**Non.** Densité 0,547 %, 84 % des créneaux actifs à 1, maximum 4, var/moyenne 1,39
(Poisson quasi pur), profil slot non reproductible, tous les lags < +0,14. Même un oracle
donnant le volume journalier exact ne saurait le répartir sur les 96 créneaux autrement
qu'au hasard.

**6. Le jour ou l'heure seraient-ils plus raisonnables ?**
**Le jour, oui ; l'heure, non.** L'heure ne monte qu'à 1,82 % de cases non nulles — le
problème reste entier. Le jour atteint 14,78 % et fait apparaître une dynamique de
campagne. La semaine (38,6 %) mérite d'être considérée si l'horizon métier le permet.

**7. Une règle calendaire peut-elle battre un ML ?**
**Très probablement, oui** — et pour une raison de fond : la règle encode une hypothèse
externe (l'échéance de fin janvier) que le ML devrait, lui, apprendre à partir d'une seule
occurrence. Avec un train de 49 transactions au pli 2, le ML mémorisera au lieu
d'apprendre. La règle est plus honnête et plus robuste.

**8. Quel est le principal problème statistique ?**
**Le nombre d'observations indépendantes de l'événement à prévoir est de 1.** Tout le reste
en découle : le pli 1 vide, l'ACF trompeuse, le ratio 5,41 indécidable, le risque de
mémorisation par `mois`. Ce n'est pas un problème d'algorithme, de features, ni
d'hyperparamètres — trois leviers sur lesquels aucun effort ne sera rentable ici.

**9. Quelle expérience minimale lancer ensuite ?**
**B0 (zéro) + B1 (profil de janvier) + B2 (profil recalé), à la maille jour, jugées sur le
pli 2, avec métriques de campagne** (volume total, date de début, date de pic) en plus du
MAE. Coût faible, résultat interprétable. Un ML seulement après, et seulement si B1/B2
donnent quelque chose.

**10. Quelle information métier serait la plus utile ?**
**La date limite officielle de paiement de la vignette**, historique et à venir. Elle
convertit `mois`/`jour_du_mois` — qui mémorisent — en `jours_avant_echeance`, qui
généralise. Immédiatement après : **l'historique antérieur à 2025**, seul levier qui
attaque la cause racine. Et une question fermée à poser sans délai : **la première
transaction du 2025-01-15 marque-t-elle le lancement du produit, ou une troncature de
l'historique ?** La réponse détermine si C1 et C2 sont comparables, et donc si le ratio
5,41 a un sens.

---

**Aucune décision finale prise. Aucun entraînement lancé. Aucune modification du projet
officiel.** La phase COMPRENDRE → ANALYSER est close ; TESTER → DÉCIDER reste à ouvrir.
