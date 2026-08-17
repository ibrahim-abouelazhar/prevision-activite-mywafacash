# Analyse du produit EXTOURNE

**Phase : COMPRENDRE → ANALYSER.** Aucun modèle entraîné (ni LightGBM, ni XGBoost,
ni Optuna), aucune modification de `config.yaml`, des features officielles, du
modèle officiel ni des plis. `charger_test()` **n'a pas été appelé**. Toutes les
mesures portent sur le développement seul (2025-01-01 → 2026-05-17, 502 jours).

**Aucune décision n'est prise dans ce rapport.**

---

## 1. Objectif

Le triage a identifié Extourne comme le seul produit à signature potentiellement
batch : concentration au créneau 06:00, régularité du pic à 39,6 % contre 3,7-6,2 %
pour tous les autres produits. Il s'agissait d'un signal, pas d'une démonstration.

Ce rapport doit **démontrer ou réfuter** l'hypothèse :

> Extourne = produit batch prévisible.

La réponse est nuancée et tient en une phrase : **le batch existe, il est même
plus net que ne le suggérait le triage — mais il ne porte que 27,5 % du volume,
et il vient de changer d'heure.**

---

## 2. Données et série EXTOURNE

Contrôle préalable : **48 192 observations, 0 valeur masquée**. Aucun zéro
d'Extourne ne provient d'un incident déclaré dans `anomalies.periodes_suspectes` —
tous les zéros sont observés.

| Mesure | Valeur |
|---|---|
| Première transaction | 2025-01-01 00:00 |
| Dernière transaction | 2026-05-17 06:00 |
| Volume total | **2 539** |
| Nombre de jours | 502 |
| Jours actifs | **225 (44,82 %)** |
| Créneaux actifs | **545 (1,1309 %)** |
| Volume moyen / créneau | 0,052685 |
| Médiane / créneau | 0 |
| Maximum / créneau | **219** |
| Variance / créneau | 2,8753 |
| **Ratio variance/moyenne** | **54,57** |

### Distribution du volume journalier

| | Tous jours (n=502) | Jours actifs (n=225) | Créneaux actifs (n=545) |
|---|---:|---:|---:|
| moyenne | 5,06 | 11,28 | 4,66 |
| médiane | **0** | **3** | **2** |
| q75 | 2 | 6 | 4 |
| q90 | 7 | 19 | 7 |
| q95 | 16,95 | 51 | 10 |
| q99 | 92,94 | 149,4 | 44,36 |
| max | 410 | 410 | 219 |
| écart-type | 24,75 | 36,05 | 15,27 |
| **CV** | 4,89 | **3,19** | 3,28 |
| **var/moy** | — | **115,1** | — |

La lecture est immédiate : **la médiane d'un jour actif est de 3 transactions, le
maximum de 410.** Un ratio variance/moyenne de 115 sur les jours actifs — contre
~1 pour une loi de Poisson — signifie que la série n'est pas « du bruit de Poisson
autour d'un niveau ». Elle est composite : un fond régulier de très petites
valeurs, plus quelques journées sans commune mesure.

---

## 3. Vérification de l'hypothèse batch

Les seuils de régime du projet (`config.yaml → eda.regimes`) appliqués à Extourne :

| Critère | Seuil batch | Seuil continu | Extourne | Verdict |
|---|---|---|---|---|
| Part du volume dans le pic | ≥ 0,80 | ≤ 0,40 | **0,824 en moyenne**, médiane **1,00** | **batch** |
| Créneaux actifs / jour (médiane) | ≤ 3 | ≥ 10 | **1,0** | **batch** |
| Régularité du pic | ≥ 0,50 | — | 0,396 | sous le seuil |
| Volume journalier médian | ≥ 5 pour classer | — | **3** | **garde-fou déclenché** |

Deux critères sur trois désignent un batch. Mais le **garde-fou** de la
configuration s'applique : `volume_journalier_min_pour_classer: 5`, et Extourne
est à 3.

Ce garde-fou existe précisément pour ce cas, et sa note explicative dans
`config.yaml` le dit : *« sous ce volume journalier médian, un produit a
mécaniquement tout son volume sur un créneau unique. C'est de la rareté, pas du
batch. »* Sur 225 jours actifs, **la médiane de la part du pic vaut exactement
1,00** — c'est-à-dire que sur plus de la moitié des jours actifs, tout le volume
du jour tient dans un seul créneau. Mais c'est trivial : la médiane du volume
journalier est de 3 transactions. Un jour à 1 transaction a mécaniquement 100 %
de son volume dans « son pic ».

**Le critère de concentration est donc non informatif ici.** Le régime de
journalisation ne peut pas être établi par la part du pic. Il faut regarder
l'heure.

---

## 4. Concentration intra-journalière

Répartition du volume par créneau (top 12 sur 96) :

| Slot | Heure | Jours actifs | Fréq. | Volume | Part vol. | Moy. si > 0 | Méd. si > 0 | Nb pics | Part pics |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **25** | **06:00** | **113** | **22,51 %** | **454** | **17,88 %** | 4,02 | **1,0** | **89** | **39,6 %** |
| **33** | **08:00** | **38** | 7,57 % | **245** | **9,65 %** | 6,45 | **5,0** | 29 | 12,9 % |
| 70 | 17:15 | 7 | 1,39 % | 226 | 8,90 % | 32,29 | 2,0 | 3 | 1,3 % |
| 67 | 16:30 | 19 | 3,78 % | 144 | 5,67 % | 7,58 | 2,0 | 11 | 4,9 % |
| 69 | 17:00 | 7 | 1,39 % | 144 | 5,67 % | 20,57 | 3,0 | 3 | 1,3 % |
| 57 | 14:00 | 7 | 1,39 % | 96 | 3,78 % | 13,71 | 2,0 | 3 | 1,3 % |
| 65 | 16:00 | 19 | 3,78 % | 89 | 3,51 % | 4,68 | 1,0 | 7 | 3,1 % |
| 63 | 15:30 | 17 | 3,39 % | 66 | 2,60 % | 3,88 | 2,0 | 9 | 4,0 % |
| 64 | 15:45 | 18 | 3,59 % | 65 | 2,56 % | 3,61 | 1,0 | 7 | 3,1 % |
| 68 | 16:45 | 12 | 2,39 % | 62 | 2,44 % | 5,17 | 1,0 | 5 | 2,2 % |

Deux créneaux se détachent nettement par leur **fréquence** (113 et 38 jours) : les
slots 25 et 33. Les autres créneaux à fort volume (17:15, 17:00, 14:00) ne sont
actifs que 7 jours chacun — leur volume vient d'une ou deux journées
exceptionnelles, pas d'une récurrence.

**La fréquence et le volume racontent deux histoires différentes**, et c'est la clé
de tout le dossier.

---

## 5. Analyse du créneau 06:00 — le signal est-il réel ?

La question posée est la bonne : 39,6 % de régularité pourrait n'être qu'un
artefact du faible nombre d'événements. Le voisinage tranche la question de façon
spectaculaire.

| Slot | Heure | Jours actifs | Volume | Part du volume |
|---:|---|---:|---:|---:|
| 21 | 05:00 | **0** | 0 | 0,00 % |
| 22 | 05:15 | 1 | 1 | 0,04 % |
| 23 | 05:30 | **0** | 0 | 0,00 % |
| 24 | 05:45 | 1 | 6 | 0,24 % |
| **25** | **06:00** | **113** | **454** | **17,88 %** |
| 26 | 06:15 | 1 | 4 | 0,16 % |
| 27 | 06:30 | **0** | 0 | 0,00 % |
| 28 | 06:45 | **0** | 0 | 0,00 % |
| 29 | 07:00 | **0** | 0 | 0,00 % |
| 32 | 07:45 | **0** | 0 | 0,00 % |
| **33** | **08:00** | **38** | **245** | **9,65 %** |

**Le signal 06:00 est parfaitement net.** 113 jours actifs au slot 25, et
**0, 1, 0, 1, 0, 0, 0** dans les créneaux immédiatement voisins. Ce n'est pas un
pic étalé sur une plage matinale : c'est un créneau unique, isolé au milieu d'un
désert.

Test contre l'hypothèse d'uniformité : sous répartition uniforme des 545 créneaux
actifs sur 96 slots, on attendrait 5,7 créneaux actifs par slot. On en observe
**113 — un facteur 19,9**. En volume, on attendrait 26,4 par slot ; on observe 454
— **facteur 17,2**.

**Conclusion : le signal 06:00 n'est pas dû au hasard.** Aucune concentration
fortuite ne produit 113 occurrences dans un créneau et zéro dans les six créneaux
qui l'encadrent. Le triage avait raison de le signaler, et le signal est en réalité
plus net que ne le suggérait sa mesure de « régularité du pic » à 39,6 % — cette
mesure sous-estimait le phénomène parce qu'elle ne comptait que les jours où 06:00
était le *maximum* du jour, et non les jours où il était simplement actif.

**Mais le volume raconte l'inverse.** Distribution des valeurs au slot 25 :

| Valeur | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 10 | 13 | **219** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Occurrences | **58** | 29 | 10 | 7 | 1 | 2 | 3 | 1 | 1 | **1** |

**51,3 % des batchs de 06:00 valent exactement 1 transaction**, 77 % valent 1 ou 2.
Médiane = 1, moyenne = 4,02, écart-type = 20,49, **CV = 5,10** — et cette moyenne
est entièrement tirée par une seule valeur, le 219 du 2025-06-17.

C'est un résultat central : **le créneau 06:00 est un rendez-vous très régulier où
il ne se passe presque rien.** Il porte 17,9 % du volume, mais l'essentiel de ce
volume vient d'un événement unique.

---

## 6. Régularité temporelle

Intervalles entre occurrences (en jours) :

| Série | n | Médiane | Min | Max | Moyenne | CV | % à 1 jour | % ≤ 3 j |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Slot 25 (06:00) | 113 | **2** | 1 | 26 | 4,1 | **1,13** | 30,4 % | 66,1 % |
| Slot 33 (08:00) | 38 | **1** | 1 | 423 | 13,5 | 5,13 | **73,0 %** | 91,9 % |
| Tous jours actifs | 225 | 1 | 1 | 22 | 2,2 | 1,12 | 56,7 % | 83,5 % |
| Jours actifs hors 25/33 | 145 | 2 | 1 | 41 | 3,4 | 1,41 | 41,7 % | 70,8 % |

Le CV de 1,13 sur les intervalles du slot 25 indique une récurrence **irrégulière**
— pour un batch strictement quotidien, on attendrait un CV proche de 0 et 100 %
d'intervalles à 1 jour. Ici, 30 % seulement. Le batch de 06:00 tourne
« souvent, mais pas tous les jours », sans périodicité fixe : ni quotidienne, ni
hebdomadaire (voir §7), ni mensuelle.

**Périodicité : aucune n'est identifiable.** Les intervalles observés vont de 1 à
26 jours avec un mode à 1 et une décroissance régulière — un profil compatible avec
un déclenchement conditionnel (le traitement tourne quand il y a quelque chose à
traiter) plutôt qu'avec un ordonnancement calendaire fixe.

---

## 7. Analyse du calendrier

### Jour de semaine

| Jour | n | % actifs | % avec créneau machine | Volume | Vol. moyen |
|---|---:|---:|---:|---:|---:|
| Lundi | 71 | 60,6 % | 25,4 % | 259 | 3,65 |
| Mardi | 71 | 60,6 % | **38,0 %** | **676** | **9,52** |
| Mercredi | 72 | 58,3 % | 33,3 % | 243 | 3,38 |
| Jeudi | 72 | 40,3 % | 27,8 % | 437 | 6,07 |
| Vendredi | 72 | 45,8 % | 26,4 % | 606 | 8,42 |
| Samedi | 72 | 36,1 % | 31,9 % | 273 | 3,79 |
| **Dimanche** | 72 | **12,5 %** | **9,7 %** | **45** | **0,62** |

**Un seul effet calendaire est net : le dimanche.** 12,5 % de jours actifs contre
36-61 % les autres jours, et 0,62 transaction en moyenne contre 3,4-9,5. C'est un
effet réel et exploitable.

Pour le reste, les écarts de volume (mardi 676, vendredi 606, mercredi 243) ne
résistent pas à l'examen : ils sont portés par les journées extrêmes du §10, pas
par une tendance de fond. Le mardi doit ses 676 au seul 2025-06-17 (219) ; le
vendredi ses 606 au seul 2025-11-07 (410).

### Jour du mois

Aucune relation observable. Les jours 7, 12, 14 et 17 affichent 41-47 % de créneaux
machine contre 6-25 % pour les jours 27-29, mais ces écarts reposent sur 16-17
observations par jour du mois et sont dominés par les journées extrêmes (le 7
concentre 455 transactions, dont 410 du seul 2025-11-07).

**Aucun effet de début ou de fin de mois :** 1ᵉʳ du mois 35,3 % de jours actifs,
dernier du mois 43,8 %, contre 44,8 % en moyenne globale. Le 1ᵉʳ est même **moins**
actif que la moyenne. Rien ne suggère une clôture mensuelle.

### Jours fériés

| Type | n | % actifs | Vol. moyen | Hors férié |
|---|---:|---:|---:|---|
| Civils | 14 | 35,7 % | 7,50 | 45,1 % actifs / 4,99 |
| Religieux | 7 | **14,3 %** | 2,00 | 45,3 % actifs / 5,10 |

Les fériés religieux réduisent nettement l'activité (14,3 % contre 45,3 %), mais
sur **7 observations** — l'ordre de grandeur est cohérent avec l'effet dimanche,
sans que l'effectif permette de conclure séparément.

**Verdict de la phase 5 : le seul effet calendaire solidement établi est le
dimanche.** Aucune relation avec le jour du mois, le début ou la fin de mois, ni
le premier ou dernier jour ouvré.

---

## 8. Prévisibilité de la date

Mesure descriptive (pas un modèle) : sachant l'état de la veille, quelle est la
fréquence d'activité du jour ?

**Activité du produit (taux de base : 44,8 %)**

| État hier | P(actif aujourd'hui) |
|---|---:|
| inactif | 35,0 % |
| actif | **56,7 %** |

**Créneau 06:00 (taux de base : 22,5 %)**

| Slot 25 hier | P(slot 25 actif aujourd'hui) |
|---|---:|
| inactif | 20,3 % |
| actif | **30,4 %** |

Il existe une persistance, mais elle est **faible**. Connaître l'état de la veille
fait passer la probabilité d'activité de 44,8 % à 56,7 % (ou 35,0 %) : c'est une
information réelle, très loin d'une règle déterministe.

Autocorrélations de l'indicatrice d'activité journalière :

| | lag 1 | lag 2 | lag 3 | lag 7 | lag 14 | lag 28 |
|---|---:|---:|---:|---:|---:|---:|
| Indicatrice actif | +0,217 | +0,199 | +0,165 | **+0,276** | +0,146 | +0,184 |
| Indicatrice slot 25 | +0,100 | +0,111 | +0,157 | +0,109 | +0,093 | +0,165 |
| **Volume** (série complète) | +0,048 | +0,048 | +0,086 | +0,048 | +0,062 | −0,006 |

Résultat important : **l'indicatrice d'activité est bien plus autocorrélée que le
volume** (+0,28 au lag 7 contre +0,05). La question « y aura-t-il de l'activité
demain ? » a une réponse partiellement prévisible ; la question « combien ? » n'en a
pas.

**Réponse : la date est partiellement prévisible** — effet dimanche, persistance
modérée, léger cycle hebdomadaire — **mais aucune règle calendaire déterministe
n'existe.**

---

## 9. Prévisibilité du volume

Analysée séparément de la date, comme demandé.

| Série | n | Moy. | Méd. | Écart-type | **CV** | Min | Max | Autocorr. lag 1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Batch 06:00 | 113 | 4,02 | **1** | 20,49 | **5,10** | 1 | 219 | **−0,014** |
| Batch 08:00 | 38 | 6,45 | 5 | 5,53 | **0,86** | 1 | 24 | +0,139 |
| Volume journalier (jours actifs) | 225 | 11,28 | 3 | 36,05 | 3,19 | 1 | 410 | +0,048 |

**Le volume du batch de 06:00 n'est pas prévisible.** L'autocorrélation de la suite
des volumes vaut **−0,014** : le volume d'un batch n'apporte aucune information sur
le suivant. Une prédiction constante à la médiane (1) donnerait un MAE de 3,018 ;
à la moyenne (4,02), un MAE de 4,316 — la médiane fait mieux, ce qui est la
signature d'une distribution à queue lourde où la moyenne est un mauvais résumé.

Le batch de 08:00 est différent : CV de 0,86 contre 5,10, médiane 5, seulement
10,5 % de valeurs à 1. Sa distribution est nettement plus régulière — mais il ne
compte que 38 observations, presque toutes concentrées sur mars-avril 2026 (§10).

**Réponse : non, le volume n'est pas prévisible**, ni par persistance, ni par
niveau moyen. C'est la dissociation demandée à la phase 6 : date partiellement
prévisible, volume non.

---

## 10. Évolution temporelle — deux découvertes majeures

### (a) Le batch a changé d'heure : 06:00 → 08:00

Ce n'est pas dans le triage, et cela change la lecture du dossier.

| Mois | Slot 25 (06:00) | Slot 33 (08:00) |
|---|---:|---:|
| 2025-01 | 0 | 1 |
| 2025-02 → 2026-01 | 4 à 14 j/mois | **0** |
| 2026-02 | 10 | 1 |
| **2026-03** | **15** | **15** |
| **2026-04** | **4** | **19** |
| **2026-05** (17 j) | **1** | **2** |

Chronologie fine de la bascule :

- **jusqu'au 2026-02-27** : slot 25 seul, slot 33 inexistant (1 occurrence isolée
  le 2025-01-01) ;
- **2026-02-28** : première co-occurrence (06:00 = 3, 08:00 = 4) ;
- **mars 2026** : les deux tournent en parallèle, 15 jours chacun ;
- **à partir du 2026-04-03** : le slot 25 s'éteint presque complètement (4
  occurrences en avril, 1 en mai), le slot 33 devient dominant (19 occurrences en
  avril) ;
- **du 2026-04-05 au 2026-04-21** : 15 occurrences consécutives à 08:00, **aucune**
  à 06:00.

Sur les 78 derniers jours de développement, le slot 33 est actif 46,2 % du temps
contre 25,6 % pour le slot 25 — **le rapport s'est inversé**.

**Signal compatible avec** un déplacement d'horaire de traitement programmé, avec
une phase de recouvrement d'environ cinq semaines. Le rapprochement avec
l'événement de mars 2026 déjà documenté sur « versement propre » (déplacement
d'horaire vers 06:00) est **tentant mais non vérifié ici** — je ne l'affirme pas.

Conséquence directe : **toute règle apprise sur « le batch est à 06:00 » est déjà
périmée à la fin du développement.** C'est un changement de régime avéré, pas une
hypothèse.

### (b) Le volume ne vient pas du batch

| Composante | Volume | Part |
|---|---:|---:|
| Slot 25 (06:00) | 454 | 17,9 % |
| Slot 33 (08:00) | 245 | 9,7 % |
| **Total « machine »** | **699** | **27,5 %** |
| **Hors machine** | **1 840** | **72,5 %** |

**Les créneaux batch portent 27,5 % du volume. Les 72,5 % restants sont ailleurs**,
sur 145 jours actifs et 394 créneaux, avec un ratio variance/moyenne de **131**.

Et cette composante hors-machine est elle-même dominée par quelques journées :

| Date | Jour | Volume | Créneaux | Profil |
|---|---|---:|---:|---|
| 2025-11-07 | Ven | **409** | 6 | 16:45×36, **17:00×131**, **17:15×194**, 17:30×47 |
| 2026-02-17 | Mar | 153 | 6 | 16:00×41, **16:30×107** |
| 2025-01-04 | Sam | 138 | 20 | étalé 13:45 → 19:00 |
| 2026-02-26 | Jeu | 116 | 9 | **14:00×82**, 14:15×25 |
| 2025-01-01 | Mer | 92 | 34 | étalé sur toute la journée |
| 2026-03-12 | Jeu | 73 | 18 | étalé 01:45 → 16:30 |

**Les 5 plus gros jours portent 49,3 % du volume hors-machine ; les 10 plus gros,
67,1 %.**

Ces journées ne sont **pas** des batchs : elles n'ont ni heure fixe (17:15, 16:30,
14:00, étalé), ni jour de semaine commun, ni jour du mois commun. Le 2025-11-07
concentre 372 transactions entre 16:45 et 17:30 — une rafale d'une heure, jamais
reproduite ailleurs.

**Vérification menée :** ces journées ne coïncident avec **aucune** anomalie
déclarée dans `config.yaml → anomalies.periodes_suspectes`, et le volume global de
la plateforme ces jours-là ne montre pas de motif cohérent (ratios 0,57 à 2,39 par
rapport à la médiane). Elles ne s'expliquent donc ni par un incident connu, ni par
un pic d'activité générale.

### Évolution mensuelle complète

| Mois | Volume | Créneaux | Jours actifs | Slot 25 | Slot 33 | Hors machine |
|---|---:|---:|---:|---:|---:|---:|
| 2025-01 | **546** | 151 | 20 | 0 | 1 | **545** |
| 2025-02 | 23 | 6 | 6 | 6 | 0 | 17 |
| 2025-03 | 19 | 7 | 6 | 18 | 0 | 1 |
| 2025-04 | 5 | 5 | 5 | 4 | 0 | 1 |
| 2025-05 | 26 | 18 | 13 | 11 | 0 | 15 |
| 2025-06 | **237** | 12 | 9 | **223** | 0 | 14 |
| 2025-07 | 26 | 15 | 13 | 17 | 0 | 9 |
| 2025-08 | 27 | 20 | 17 | 15 | 0 | 12 |
| 2025-09 | 44 | 17 | 11 | 15 | 0 | 29 |
| 2025-10 | 65 | 30 | 21 | 29 | 0 | 36 |
| 2025-11 | **443** | 24 | 17 | 19 | 0 | **424** |
| 2025-12 | 55 | 19 | 14 | 24 | 0 | 31 |
| 2026-01 | 10 | 6 | 6 | 4 | 0 | 6 |
| 2026-02 | **515** | 80 | 15 | 15 | 4 | **496** |
| 2026-03 | 281 | 98 | 25 | 40 | 60 | 181 |
| 2026-04 | 185 | 33 | 23 | 13 | **150** | 22 |
| 2026-05 (17 j) | 32 | 4 | 4 | 1 | 30 | 1 |

Quatre mois (2025-01, 2025-06, 2025-11, 2026-02) portent **1 741 des 2 539
transactions, soit 68,6 %**. Il n'y a ni croissance, ni décroissance, ni tendance :
il y a un fond bas de 5 à 65 transactions par mois, ponctué de mois exceptionnels
sans périodicité (janvier, juin, novembre, février — aucun motif).

---

## 11. Analyse des 4 folds

| Pli | Validation | Évén. train | Évén. val. | Vol. train | Vol. val. | Slot 25 val. | Slot 33 val. | Heure dominante val. |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| 1 | 2025-10-06 → 11-30 | 103 | 35 | 963 | **498** | 23 | **0** | **17:15** |
| 2 | 2025-12-01 → 2026-01-25 | 138 | 20 | 1 461 | **65** | 9 | **0** | **06:00** |
| 3 | 2026-01-26 → 03-22 | 158 | 34 | 1 526 | **784** | 22 | **15** | **16:30** |
| 4 | 2026-03-23 → 05-17 | 192 | 33 | 2 310 | **229** | 8 | **22** | **08:00** |

Événements machine par fenêtre de validation :

| Pli | Événements machine | Volume machine | Slot 25 | Slot 33 |
|---:|---:|---:|---:|---:|
| 1 | 23 | 40 | 23 | 0 |
| 2 | 9 | 28 | 9 | 0 |
| 3 | 37 | 115 | 22 | 15 |
| 4 | 30 | 198 | 8 | **22** |

**C'est le tableau le plus important du rapport.** Trois constats :

1. **L'heure dominante change à chaque pli** : 17:15, 06:00, 16:30, 08:00. Aucun
   pli ne ressemble au suivant. Un modèle qui apprendrait « le pic est à 06:00 »
   sur le pli 2 serait démenti par les plis 1, 3 et 4.

2. **Le volume de validation varie d'un facteur 12** (65 au pli 2, 784 au pli 3),
   pour un nombre d'événements comparable (20 à 35). La différence tient
   entièrement aux journées extrêmes : le pli 1 contient le 2025-11-07 (410), le
   pli 3 contient le 2026-02-17 et le 2026-02-26.

3. **La bascule d'horaire traverse les plis 3 et 4.** Le pli 4 — celui qui
   ressemble le plus au test — est le seul où le slot 33 domine. Un modèle validé
   sur les plis 1-2 et appliqué au pli 4 travaillerait sur un régime qu'il n'a
   jamais vu.

Le nombre d'événements par pli (20 à 35 jours actifs) est suffisant pour mesurer,
mais **la comparabilité entre plis n'est pas assurée** : ils ne décrivent pas le
même phénomène.

---

## 12. Comparaison conceptuelle 15 min / 1 h / jour

### 15 minutes

| Élément | Constat |
|---|---|
| Concentration intra-journalière | Très forte : 2 slots portent 27,5 % du volume |
| Stabilité du créneau | **Rompue** : bascule 06:00 → 08:00 en mars-avril 2026 |
| Répétition | 113 + 38 occurrences — suffisant en nombre |
| Observations | 545 créneaux actifs sur 48 192 (1,13 %) |
| ACF 15 min | lag 1 = +0,259, lag 4/96/672 ≈ 0 |

**Peut-on prédire le prochain créneau de 15 min ?** Pour la *date* du batch,
partiellement : le créneau est identifiable (06:00, puis 08:00). Pour le *volume*,
non : médiane 1, CV 5,10, autocorrélation −0,014. Et le régime a changé.

La maille 15 min est la **seule** qui rende visible le phénomène batch — l'agréger
détruirait l'information la plus caractéristique du produit (un créneau isolé au
milieu de créneaux vides). Mais 72,5 % du volume échappe à cette structure.

### 1 heure

L'agrégation horaire fusionne 06:00 avec 06:15-06:45 (qui sont vides) et 08:00 avec
08:15-08:45 (idem). **Aucune perte d'information** : les créneaux voisins sont à
zéro. Elle ne rend pas non plus la bascule 06h→08h plus facile — elle la conserve
à l'identique, puisque 06:00 et 08:00 tombent dans des heures différentes.

Gain : aucun. Perte : aucune. **La maille horaire n'apporte rien ici** — cas rare
où elle est strictement équivalente à 15 min pour la composante batch.

### Jour

| Élément | Constat |
|---|---|
| Régularité des jours actifs | 44,8 %, effet dimanche net (12,5 %), persistance +0,22 |
| Régularité du volume | **CV = 3,19**, médiane 3, max 410 |
| ACF volume au jour | lag 1 = +0,048, lag 7 = +0,048 — **nulle** |
| ACF indicatrice au jour | lag 1 = +0,217, lag 7 = **+0,276** |

**La maille jour est la seule où une structure est mesurable** — mais uniquement
sur l'**occurrence**, pas sur le volume. C'est une dissociation nette : prédire
« y aura-t-il de l'activité demain ? » est partiellement possible ; prédire
« combien » ne l'est pas à aucune maille.

**Maille candidate : jour**, avec la réserve majeure que la cible naturelle y est
binaire (activité / pas d'activité) et non un volume. Cette candidature est à
tester, pas à décider.

---

## 13. Classification finale du comportement

Parmi les catégories proposées :

- **A. Batch très régulier et prévisible** → réfutée. L'heure a changé, les
  intervalles ont un CV de 1,13, le volume un CV de 5,10.
- **B. Batch régulier mais volume difficile à prévoir** → partiellement vraie,
  mais insuffisante : elle ne rend pas compte des 72,5 % de volume hors batch.
- **C. Batch dont le jour est difficile à prévoir** → partiellement vraie.
- **E. Produit trop rare pour conclure** → réfutée. 2 539 transactions, 225 jours
  actifs, 4 plis actifs : le produit est évaluable.

**Classification retenue : F — AUTRE. Produit à deux composantes disjointes,
soumis à un changement de régime horaire.**

| Composante | Volume | Part | Nature | Prévisibilité |
|---|---:|---:|---|---|
| **Batch technique** | 699 | 27,5 % | Créneau isolé (06:00 puis 08:00), 151 occurrences, médiane 1 tx | Date : partielle. Volume : nulle. **Heure : instable** |
| **Rafales exceptionnelles** | 1 840 | 72,5 % | 145 jours, 5 jours = 49 % du volume, heures variables | **Nulle** sur les deux dimensions |

Aucune des catégories A-E ne décrit ce produit, parce qu'elles supposent toutes une
composante unique. **La caractéristique déterminante d'Extourne est qu'il est la
superposition de deux phénomènes sans rapport l'un avec l'autre** : un traitement
automatique fréquent et minuscule, et des rafales rares et massives.

---

## 14. Hypothèses retenues / réfutées

| Hypothèse | Verdict | Preuve |
|---|---|---|
| Le créneau 06:00 est un vrai signal, pas du hasard | **RETENUE** | 113 occurrences vs 0-1 dans les 6 créneaux voisins ; facteur 19,9 sur l'uniformité |
| Extourne est un produit batch | **RETENUE — partiellement** | Le batch existe mais ne porte que **27,5 %** du volume |
| Le batch est quotidien | **RÉFUTÉE** | 30,4 % d'intervalles à 1 jour, médiane 2 j, max 26 j, CV 1,13 |
| Le batch est hebdomadaire ou mensuel | **RÉFUTÉE** | Aucun effet jour du mois ; ACF slot 25 au lag 7 = +0,109 |
| Le créneau 06:00 est stable | **RÉFUTÉE** | Bascule vers 08:00 en mars-avril 2026 ; rapport inversé sur les 78 derniers jours |
| La date du batch est prévisible | **PARTIELLEMENT** | Effet dimanche net ; persistance +0,22 ; ACF indicatrice lag 7 = +0,276 |
| Le volume du batch est prévisible | **RÉFUTÉE** | CV 5,10 ; autocorrélation **−0,014** ; 51 % des batchs valent 1 |
| Le volume total est prévisible | **RÉFUTÉE** | ACF au jour ≈ +0,05 à tous les lags ; 5 jours = 49 % du volume hors machine |
| Une règle calendaire suffirait | **RÉFUTÉE** en l'état | Le seul effet solide est le dimanche ; aucun effet début/fin de mois ; l'heure de la règle a changé |
| Les journées extrêmes s'expliquent par un incident déclaré | **RÉFUTÉE** | Aucune coïncidence avec `anomalies.periodes_suspectes` ; volume plateforme incohérent (ratios 0,57 à 2,39) |
| Le produit est trop rare pour être évalué | **RÉFUTÉE** | 2 539 tx, 225 jours actifs, 20-35 événements par pli |

---

## 15. Expériences recommandées pour TESTER

Le résultat central — deux composantes disjointes, dont l'une a changé de régime —
conditionne le protocole. **Tester un modèle unique sur la série brute mélangerait
les deux phénomènes et donnerait un résultat ininterprétable.**

### Baselines conceptuelles pertinentes (à exécuter en phase TESTER)

| Baseline | Pertinence | Motif |
|---|---|---|
| **Zéro** | **indispensable** | Médiane journalière = 0, médiane du batch = 1. C'est le concurrent sérieux, pas un homme de paille |
| **Médiane des derniers batchs** | **élevée** | Médiane = 1 bat la moyenne (MAE 3,018 vs 4,316) |
| Moyenne mobile 4 semaines | élevée | Barre métier du projet (`metriques.baseline_de_reference`) |
| Règle horaire « créneau machine actif → 1 tx » | **élevée** | Teste directement l'hypothèse batch |
| Même jour de semaine | moyenne | Seul l'effet dimanche est établi |
| Persistance | moyenne | ACF lag 1 du volume = +0,048 — devrait échouer, ce qui est informatif |
| Même jour du mois | **faible** | Aucun effet mesuré — à écarter |
| Dernier batch (valeur brute) | **faible** | Autocorrélation −0,014 — devrait échouer |

### Expériences minimales proposées

**Expérience 1 — Le batch est-il séparable ? (prioritaire)**
Comparer, sur la seule composante machine (slots 25 et 33) : prédiction constante
à la médiane (1) contre règle horaire contre LGBM. Objectif : établir si un modèle
apporte quoi que ce soit sur une série dont l'autocorrélation des volumes est
−0,014. **Attente : non.** Cette expérience vise à documenter une limite, pas à
trouver un gagnant.

**Expérience 2 — L'occurrence est-elle prévisible ? (la vraie question)**
À la maille jour, cible **binaire** (jour actif / inactif), avec les variables
calendaires du projet. Comparer contre le taux de base (44,8 %) et contre la règle
« actif sauf dimanche ». C'est la seule dimension où la structure mesurée est
substantielle (ACF indicatrice +0,28 au lag 7). **Attention :** cela change la
nature de la cible et sort du cadre régression du projet — à valider avec
l'encadrant avant exécution.

**Expérience 3 — Comparaison des mailles sur le volume**
LGBM jour vs LGBM 15 min vs baselines, sur le volume, avec **ventilation
obligatoire par pli** et exclusion explicite ou marquage des journées extrêmes. Le
résultat global sera dominé par 5 journées ; sans ventilation, il ne voudra rien
dire.

**Expérience 4 — Sensibilité au changement de régime**
Comparer une fenêtre d'entraînement complète contre une fenêtre récente
(post-2026-03-01), en évaluant sur le pli 4 seulement. Objectif : mesurer le coût
de la bascule 06h→08h. Méthode déjà rodée sur FLOUSSY, mais **sans présumer** que
la fenêtre récente gagnera.

### Ordre recommandé

**2 → 1 → 4 → 3.** L'expérience 2 porte la seule structure réelle ; l'expérience 1
est rapide et clôt la question du batch ; l'expérience 4 conditionne le protocole
d'entraînement ; l'expérience 3 n'a de sens qu'une fois les trois autres faites.

---

## 16. Risques et limites

1. **Le volume repose sur une poignée de journées.** 5 jours portent 49 % du
   volume hors-machine, 10 jours en portent 67 %. Toute métrique agrégée sur ce
   produit mesure surtout la capacité à prédire — ou à ne pas prédire — ces
   journées. Un MAE global sur Extourne serait un artefact.

2. **La bascule 06h→08h est établie mais non expliquée.** Les données montrent le
   changement ; elles ne disent ni pourquoi, ni s'il est définitif, ni si un
   troisième horaire suivra. Le développement s'arrête six semaines après le début
   de la bascule — c'est court pour affirmer un nouveau régime stable.

3. **Le risque de surinterprétation du signal 06:00 est réel.** Il est
   statistiquement incontestable (facteur 19,9), mais il porte 17,9 % du volume
   dont l'essentiel vient d'**un seul jour** (219 le 2025-06-17). Sans ce jour, le
   slot 25 porte 235 transactions sur 112 occurrences, soit une moyenne de 2,1.
   Conclure « batch important » depuis « batch très régulier » serait une faute.

4. **Les plis ne sont pas comparables entre eux.** Heure dominante différente à
   chaque pli, volume variant d'un facteur 12. Une moyenne sur les 4 plis
   agrégerait des situations hétérogènes ; la ventilation par pli est impérative.

5. **La cause métier n'est pas connue.** Les signaux observés sont *compatibles
   avec* un traitement automatique programmé (créneau isolé, précision à 15 min,
   valeur médiane de 1, absence les dimanches) et *compatibles avec* un changement
   d'ordonnancement en mars 2026. **Rien dans les données ne le démontre**, et
   aucune documentation du dépôt ne l'établit. À confirmer auprès de l'équipe.

6. **Le garde-fou de classification s'applique.** Le volume journalier médian (3)
   est sous `volume_journalier_min_pour_classer: 5`. Selon les propres règles du
   projet, le régime de journalisation d'Extourne n'est **pas formellement
   classifiable**. Ce rapport contourne la limite en s'appuyant sur la fréquence
   des créneaux plutôt que sur la concentration — argument défendable, mais qui
   sort du cadre défini.

---

## Tableau final

| Critère | Résultat | Interprétation |
|---|---|---|
| **Jours actifs** | 225 / 502 (44,8 %) | Suffisant pour évaluer ; effet dimanche net (12,5 % vs 36-61 %) |
| **Créneaux actifs** | 545 / 48 192 (1,13 %) | Très sparse à 15 min, mais 20-35 événements par pli |
| **Part volume créneau principal** | Moyenne 0,824 · **médiane 1,00** | Non informatif : la médiane journalière est de 3 tx, la concentration est mécanique |
| **Heure dominante** | **06:00 jusqu'à 2026-02, puis 08:00** | Signal réel (facteur 19,9 vs uniformité) mais **instable** |
| **Régularité de l'heure** | 113 occ. à 06:00, **0-1 dans les 6 créneaux voisins** ; bascule vers 08:00 | Précision de traitement automatique, mais l'horaire a changé |
| **Régularité du jour** | Intervalle médian 2 j, CV 1,13, 30,4 % à 1 j | Récurrence irrégulière — ni quotidienne, ni hebdomadaire, ni mensuelle |
| **Régularité du volume** | Batch : **CV 5,10**, médiane 1, autocorr. **−0,014** | **Volume non prévisible** ; 51 % des batchs valent 1 tx |
| **Périodicité** | **Aucune identifiable** | Compatible avec un déclenchement conditionnel, pas calendaire |
| **Événements par fold** | 20 / 35 / 34 / 33 jours actifs ; machine : 23 / 9 / 37 / 30 | Effectifs suffisants, mais **heure dominante différente à chaque pli** |
| **Croissance / régime** | Pas de tendance ; **changement de régime horaire mars-avril 2026** | 4 mois portent 68,6 % du volume, sans motif |
| **15 min candidate** | **Oui, pour le batch uniquement** | Seule maille rendant visible le créneau isolé ; mais 72,5 % du volume y échappe |
| **1 h candidate** | **Neutre** | Strictement équivalente à 15 min (créneaux voisins vides) — ni gain ni perte |
| **Jour candidate** | **Oui, sur l'occurrence** | Seule structure mesurable (ACF indicatrice +0,28 au lag 7) ; volume non prévisible (ACF +0,05) |

---

## Conclusion

**1. EXTOURNE est-il réellement batch ?**
**Oui, mais partiellement — et ce n'est pas l'essentiel du produit.** Un batch
technique existe, avec une signature indiscutable : un créneau isolé actif 113
jours, entouré de créneaux à zéro. Mais il ne porte que **27,5 %** du volume. Les
72,5 % restants sont des rafales exceptionnelles sans heure ni date reproductibles.
Le produit est la **superposition de deux phénomènes disjoints**, pas un batch.

**2. Le signal 06:00 est-il suffisamment robuste ?**
**Statistiquement oui, opérationnellement non.** 113 occurrences contre 0-1 dans
les six créneaux voisins, facteur 19,9 sur l'hypothèse d'uniformité : le signal est
incontestable. Mais **il a basculé vers 08:00 en mars-avril 2026**, et sur les 78
derniers jours de développement le slot 08:00 domine (46,2 % contre 25,6 %). Une
règle « batch à 06:00 » serait déjà fausse aujourd'hui.

**3. La date du batch est-elle prévisible ?**
**Partiellement.** Effet dimanche net (12,5 % de jours actifs contre 44,8 %),
persistance modérée (44,8 % → 56,7 % sachant la veille), cycle hebdomadaire faible
mais réel sur l'indicatrice (ACF lag 7 = +0,276). Aucune règle déterministe : les
intervalles ont un CV de 1,13 et vont de 1 à 26 jours.

**4. Le volume du batch est-il prévisible ?**
**Non.** Autocorrélation de la suite des volumes = **−0,014**. CV = 5,10. 51,3 %
des batchs valent exactement 1 transaction, et la moyenne (4,02) est entièrement
tirée par un événement unique (219 le 2025-06-17). C'est la dissociation la plus
nette du dossier : **la date porte de l'information, le volume n'en porte aucune.**

**5. Meilleure maille candidate ?**
**Jour**, mais avec un déplacement de la cible : c'est l'**occurrence** qui est
prévisible (ACF +0,28), pas le volume (ACF +0,05). La maille 15 min reste la seule
où le batch est visible, et l'heure y est strictement équivalente. Aucune maille ne
rend le volume prévisible.

**6. Quelle stratégie tester ensuite ?**
Dans l'ordre : **(2)** prévisibilité de l'occurrence à la maille jour — la seule
structure réelle ; **(1)** séparabilité du batch, pour clore la question ;
**(4)** sensibilité au changement de régime horaire ; **(3)** comparaison des
mailles sur le volume, avec ventilation obligatoire par pli. Les baselines
indispensables sont **zéro** et **médiane des derniers batchs** — sur ce produit,
ce sont des concurrents sérieux, pas des formalités.

**7. Risques de surinterprétation ?**
Quatre, par ordre de gravité :
- conclure « batch important » depuis « batch très régulier » — il est régulier et
  minuscule (médiane 1 tx) ;
- figer une règle sur 06:00 alors que l'horaire a changé il y a six semaines ;
- publier un MAE global qui ne mesurerait que la gestion de 5 journées extrêmes ;
- moyenner les 4 plis alors qu'ils décrivent des régimes horaires différents.

---

### Ce qu'il faut retenir avant la phase TESTER

Le triage avait vu un batch. L'analyse confirme le batch **et** révèle deux choses
qu'il ne pouvait pas voir : ce batch ne porte qu'un quart du volume, et il a changé
d'heure pendant la période d'étude. Ces deux faits, pris ensemble, disqualifient
l'approche « une règle calendaire suffira » autant que l'approche « un modèle unique
sur la série brute ».

### À remonter à l'encadrant

1. **Bascule d'horaire du traitement Extourne**, 06:00 → 08:00, phase de
   recouvrement du 2026-02-28 au 2026-04-22 : changement d'ordonnancement ? Est-il
   définitif ?
2. **Les journées extrêmes** (2025-11-07 : 372 tx entre 16:45 et 17:30 ;
   2026-02-17 : 148 tx entre 16:00 et 16:30) ne correspondent à aucun incident
   déclaré. Régularisation massive ? Reprise après incident non journalisé ?
3. **Le garde-fou `volume_journalier_min_pour_classer: 5`** empêche formellement de
   classer le régime d'Extourne. Ce rapport s'appuie sur la fréquence des créneaux
   pour contourner la limite — l'approche mérite validation.

---

## Annexe — Reproductibilité

Source : `data/processed/panel_15min.parquet`, restreint au développement par
`decouper_developpement()`. Plis obtenus par `generer_plis()` sans redéfinition.
Seuils lus dans `config.yaml` (`eda.regimes`, `metriques`, `decoupage.validation`).
Calendriers lus dans `data/calendar/feries_civils.csv` et `feries_religieux.csv`.
**`charger_test()` n'a pas été appelé.**

Rappel de méthode : dans le panel, `date` est une date **sans heure** et l'heure
vit dans `slot` (1-96). Tous les calculs temporels de ce rapport reconstruisent
l'horodatage `date + (slot−1)×15 min`.
