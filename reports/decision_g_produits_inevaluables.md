# Groupe G — Décision d'évaluabilité

**Phase : COMPRENDRE → DÉCIDER DE L'ÉVALUABILITÉ.** Aucun modèle entraîné, aucun
LightGBM/XGBoost/Optuna, aucune modification de `config.yaml`, des features, des
données ou du modèle officiel. `charger_test()` **n'a pas été appelé**. Les seuls
scripts écrits sont temporaires, hors du code officiel.

Rapport de référence : [`reports/triage_produits_restants.md`](triage_produits_restants.md).

---

## 1. Objectif

Une seule question, pour chacun des 13 produits du groupe G :

> Peut-on raisonnablement construire **et évaluer** une prévision ML avec les
> données disponibles ?

Et si non :

> Quelle gestion provisoire, non-ML, proposer sans prétendre qu'il s'agit d'une
> prévision statistique ?

Le but n'est pas de sauver ces produits. Conclure que les données ne permettent
pas de prévoir est une conclusion valide.

---

## 2. Produits concernés

Les 13 produits existent tous dans le panel **et** dans
`config.yaml → maille_prevision.par_produit`, tous affectés à la maille `jour`.
Aucun n'est un nom fantôme.

| # | Produit | Présent au panel | Présent en config | Maille config |
|---|---|:---:|:---:|---|
| 1 | Paiement commerçant réception Confrère | oui | oui | jour |
| 2 | Alimentation Détaillant émission Tiers | oui | oui | jour |
| 3 | Alimentation Détaillant réception Tiers | oui | oui | jour |
| 4 | Transfert Wafacash | oui | oui | jour |
| 5 | CTM | oui | oui | jour |
| 6 | CASH IN EMISSION | oui | oui | jour |
| 7 | MINTROUTE | oui | oui | jour |
| 8 | CASH IN RECEPTION | oui | oui | jour |
| 9 | Réception de Regul | oui | oui | jour |
| 10 | Commerçant to commerçant emission | oui | oui | jour |
| 11 | Commerçant to commerçant réception | oui | oui | jour |
| 12 | Micro Paiement - C2C Réc | oui | oui | jour |
| 13 | Micro Paiement - C2C Emission | oui | oui | jour |

---

## 3. Vérification des données

Développement : **502 jours**, 48 192 créneaux par produit. Plis repris tels quels
de `generer_plis()` — **non redéfinis** : pli 1 = 2025-10-06 → 11-30, pli 2 =
12-01 → 2026-01-25, pli 3 = 01-26 → 03-22, pli 4 = 03-23 → 05-17.

Contrôle préalable : pour les 13 produits, **48 192 observations et 0 valeur
masquée**. Aucun zéro du groupe G ne provient d'un incident déclaré dans
`anomalies.periodes_suspectes` — les zéros sont des zéros observés, pas des trous.

| Produit | Volume | Première | Dernière | Jours actifs | Créneaux actifs | % zéros | tx/jour actif |
|---|---:|---|---|---:|---:|---:|---:|
| Paiement commerçant réception Confrère | 35 | 2025-01-16 00:30 | 2026-05-12 02:45 | 32 | 34 | 99,929 % | 1,09 |
| Alim. Détaillant émission Tiers | 17 | 2025-05-07 11:45 | 2026-04-15 01:30 | 15 | 16 | 99,967 % | 1,13 |
| Alim. Détaillant réception Tiers | 16 | 2025-05-07 11:45 | 2026-04-15 01:30 | 14 | 15 | 99,969 % | 1,14 |
| Transfert Wafacash | 14 | 2025-01-04 17:15 | 2025-12-16 12:15 | 14 | 14 | 99,971 % | 1,00 |
| CTM | 9 | 2026-04-29 16:30 | 2026-05-12 22:45 | 5 | 9 | 99,981 % | 1,80 |
| CASH IN EMISSION | 7 | 2026-04-02 16:00 | 2026-04-13 10:00 | 3 | 5 | 99,990 % | 2,33 |
| MINTROUTE | 7 | 2026-04-29 16:30 | 2026-05-14 16:45 | 4 | 6 | 99,988 % | 1,75 |
| CASH IN RECEPTION | 6 | 2026-04-02 16:00 | 2026-04-13 10:00 | 2 | 4 | 99,992 % | 3,00 |
| Réception de Regul | 6 | 2025-04-04 05:00 | 2025-12-23 04:00 | 5 | 5 | 99,990 % | 1,20 |
| Commerçant to commerçant emission | 3 | 2025-04-22 15:45 | 2025-11-20 18:15 | 3 | 3 | 99,994 % | 1,00 |
| Commerçant to commerçant réception | 3 | 2025-04-22 15:45 | 2025-11-20 18:15 | 3 | 3 | 99,994 % | 1,00 |
| Micro Paiement - C2C Réc | **0** | — | — | 0 | 0 | 100 % | — |
| Micro Paiement - C2C Emission | **0** | — | — | 0 | 0 | 100 % | — |

**Total : 123 transactions sur 114 créneaux**, soit 0,0016 % du volume de
développement (7 805 238 transactions). Les chiffres du triage sont confirmés à
l'unité près.

Le lot est si petit qu'il tient dans une page. Toutes les transactions du groupe G
sont listées en **annexe A** — c'est le meilleur argument du dossier : on peut
lire l'intégralité des données en une minute.

### Le piège du prédicteur zéro, chiffré

`config.yaml → metriques` fixe le MASE comme métrique principale, avec repli sur
la déviance de Poisson quand le dénominateur est instable
(`seuil_denominateur_instable: 0.10`). Dénominateur du MASE = MAE du naïf
saisonnier (période 672 à 15 min) :

| Produit | MAE(prédicteur = 0) | Dénominateur MASE | Statut |
|---|---:|---:|---|
| Paiement commerçant réception Confrère | 0,000726 | 0,001452 | **instable** (÷69 sous le seuil) |
| Transfert Wafacash | 0,000291 | 0,000568 | **instable** |
| CTM | 0,000187 | 0,000316 | **instable** |
| MINTROUTE | 0,000145 | 0,000231 | **instable** |
| CASH IN RECEPTION | 0,000125 | 0,000253 | **instable** |
| Commerçant to commerçant emission / réception | 0,000062 | 0,000126 | **instable** |
| Micro Paiement - C2C ×2 | 0,000000 | 0,000000 | **indéfini** |

**Les 13 produits sont sous le seuil d'instabilité, du facteur 69 au facteur ∞.**
Un prédicteur constant à zéro obtient un MAE de 0,000125 sur CASH IN RECEPTION —
un chiffre qui paraît excellent et ne mesure rien. Le repli sur la déviance de
Poisson ne sauve pas la situation : sur une série nulle dans trois plis sur quatre,
il compare une prédiction à du vide.

Ce n'est pas un problème de choix de métrique. **Aucune métrique du protocole
n'est définissable sur ces séries.**

---

## 4. Analyse produit par produit

**Paiement commerçant réception Confrère** — 35 tx, 32 jours actifs, 3 plis.
Le moins mauvais du lot. Étendue de 482 jours, densité de 6,6 % à l'intérieur de
son étendue, activité jusqu'au 2026-05-12 (silence final de 5 j). Mais 1,09 tx par
jour actif : chaque jour actif est un événement isolé. Pli 2 vide.

**Alim. Détaillant émission Tiers / réception Tiers** — 17 et 16 tx, 1 pli (le 4ᵉ).
Deux fenêtres d'activité disjointes : mai–septembre 2025 (11 tx), puis rien
pendant 6 mois, puis mars–avril 2026 (5-6 tx). Silence final de 32 j. Une paire
quasi-miroir (voir §7).

**Transfert Wafacash** — 14 tx, 14 jours actifs, 1 pli. Exactement 1 tx par jour
actif, étalées sur 347 jours (densité 4,0 %). Dernière transaction en
développement : 2025-12-16, soit 152 j de silence.

**CTM** — 9 tx, 5 jours actifs, 1 pli. Apparu le 2026-04-29, soit **483 jours après
le début** de l'historique. 8 des 9 transactions en mai 2026.

**CASH IN EMISSION / RECEPTION** — 7 et 6 tx, 3 et 2 jours actifs, 1 pli.
Apparus le 2026-04-02. Toute l'activité tient sur **3 jours** (2, 7 et 13 avril
2026), dont 5 tx sur le seul 2026-04-02 entre 16h00 et 17h00.

**MINTROUTE** — 7 tx, 4 jours actifs, 1 pli. Apparu le 2026-04-29, même jour que CTM.

**Réception de Regul** — 6 tx, 5 jours actifs, 1 pli. Remarquable : **les 5
créneaux tombent entre 04h00 et 05h00** (04:00, 04:45, 05:00 ×3). Signature de
traitement nocturne programmé — mais 5 occurrences en 264 jours ne permettent
d'établir aucune règle.

**Commerçant to commerçant emission / réception** — 3 tx chacun, 1 pli. Trois
transactions en 213 jours : 2025-04-22, 2025-11-12, 2025-11-20.

**Micro Paiement - C2C Réc / Emission** — **0 transaction** en développement. Voir §5.

---

## 5. Cas des produits « vides » — correction importante

Le triage concluait que ces deux produits étaient « totalement vides ». La
vérification demandée à l'étape 4 oblige à **corriger cette conclusion**.

`data/processed/diagnostic_produits.csv`, produit à l'étape 4 sur la **période
complète** (55 008 créneaux = 573 jours), indique pour les deux produits :

| Produit | nb_lignes_total | Première transaction | Dernière transaction |
|---|---:|---|---|
| Micro Paiement - C2C Réc | **1** | 2026-06-19 | 2026-06-19 |
| Micro Paiement - C2C Emission | **1** | 2026-06-19 | 2026-06-19 |

> **Note de méthode.** Cette information provient d'un artefact **déjà existant**
> du projet, produit à l'étape 4 avant le scellement du test. Je l'ai lu, je n'ai
> pas ouvert le test : `charger_test()` n'a pas été appelé et la cible n'a été
> lue sur aucune date ≥ 2026-05-18. Ce que j'en retiens est un **fait
> d'existence** (le produit a été observé une fois), pas une valeur utilisable
> pour évaluer quoi que ce soit.

Conclusion révisée : ces produits ne sont **pas** vides dans l'absolu. Ils sont
**vides sur toute la période de développement**, et ont connu une transaction
unique après. La distinction compte pour l'encadrant : ce ne sont pas des lignes
de catalogue mortes, ce sont des produits réellement configurés en production dont
l'activité est quasi nulle.

Ce que les données permettent d'affirmer :

- 0 transaction sur 502 jours de développement, 1 sur les 573 jours connus ;
- présents au catalogue et dans la configuration ;
- `dans_perimetre = False` dans le diagnostic officiel.

Ce que les données **ne permettent pas** d'affirmer : qu'ils sont inactifs en
production. Une transaction unique prouve que le circuit fonctionne. Rien dans le
dépôt ne dit s'ils sont en cours de déploiement, en test, ou résiduels — cette
information ne peut venir que de l'équipe métier.

**Conclusion :** aucune prévision statistique ne peut être entraînée ni évaluée
sur ces deux produits. Zéro observation en développement, c'est zéro cible, zéro
gradient, zéro métrique.

---

## 6. Analyse des folds

Critère central de la décision, conformément à l'étape 2.

| Produit | V1 | V2 | V3 | V4 | J1 | J2 | J3 | J4 | Plis actifs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| Paiement commerçant réception Confrère | 4 | **0** | 6 | 5 | 4 | 0 | 6 | 5 | **3** |
| Alim. Détaillant émission Tiers | 0 | 0 | 0 | 6 | 0 | 0 | 0 | 6 | **1** |
| Alim. Détaillant réception Tiers | 0 | 0 | 0 | 5 | 0 | 0 | 0 | 5 | **1** |
| Transfert Wafacash | 0 | 2 | 0 | 0 | 0 | 2 | 0 | 0 | **1** |
| CTM | 0 | 0 | 0 | 9 | 0 | 0 | 0 | 5 | **1** |
| CASH IN EMISSION | 0 | 0 | 0 | 7 | 0 | 0 | 0 | 3 | **1** |
| MINTROUTE | 0 | 0 | 0 | 7 | 0 | 0 | 0 | 4 | **1** |
| CASH IN RECEPTION | 0 | 0 | 0 | 6 | 0 | 0 | 0 | 2 | **1** |
| Réception de Regul | 0 | 2 | 0 | 0 | 0 | 2 | 0 | 0 | **1** |
| Commerçant to commerçant emission | 2 | 0 | 0 | 0 | 2 | 0 | 0 | 0 | **1** |
| Commerçant to commerçant réception | 2 | 0 | 0 | 0 | 2 | 0 | 0 | 0 | **1** |
| Micro Paiement - C2C Réc | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | **0** |
| Micro Paiement - C2C Emission | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | **0** |

**Le volume maximal observé dans un pli, tous produits du groupe G confondus, est
de 9 transactions** (CTM, pli 4). Dans la majorité des cas, un pli « actif »
contient 2 à 7 transactions.

Un protocole à quatre plis suppose quatre mesures comparables dont on examine la
moyenne **et la dispersion**. Ici :

- 10 produits n'ont qu'un pli non vide : trois des quatre mesures porteraient sur
  une série identiquement nulle, où toute prédiction non nulle est pénalisée et
  la prédiction nulle est parfaite. La moyenne des quatre plis serait dominée par
  trois plis sans contenu ;
- la mesure du pli restant reposerait sur 2 à 9 événements. Le déplacement d'une
  seule transaction d'un jour changerait le résultat du tout au tout ;
- aucune notion de stabilité inter-plis n'est définissable.

**Le nombre de plis actifs n'est pas ici un seuil arbitraire : c'est la condition
d'existence du protocole d'évaluation du projet.**

---

## 7. Cas des doublons — correction du triage

Vérification créneau par créneau sur les 48 192 créneaux, horodatage reconstruit
(`date + (slot−1)×15 min`) :

| Paire | Mêmes horodatages | Créneaux différents | Volumes |
|---|:---:|---:|---|
| **Commerçant to commerçant emission / réception** | oui | **0** | 3 / 3 |
| **Micro Paiement - C2C Emission / Réc** | oui | **0** | 0 / 0 |
| Alim. Détaillant émission / réception Tiers | oui | **1** | 17 / 16 |
| CASH IN EMISSION / RECEPTION | oui | **1** | 7 / 6 |

**Identité confirmée pour Commerçant to commerçant emission / réception** :
identiques sur les 48 192 créneaux, mêmes horodatages, mêmes valeurs, même
volume. Les trois transactions coïncident exactement (2025-04-22 15:45,
2025-11-12 18:30, 2025-11-20 18:15).

**Correction du triage.** Le rapport précédent classait Alim. Détaillant Tiers et
CASH IN comme « non-miroirs » sur la base de la corrélation (0,973 et 0,961). La
comparaison créneau par créneau montre autre chose : ces paires diffèrent par
**exactement une transaction chacune** —

- Alim. Détaillant : le 2026-03-23 04:15, émission = 1 et réception = 0 ;
- CASH IN : le 2026-04-07 22:30, émission = 1 et réception = 0.

Les 15 (resp. 4) autres créneaux actifs sont rigoureusement identiques. Ce ne sont
donc pas deux séries distinctes mais **des miroirs avec une transaction
orpheline** — vraisemblablement une émission sans réception appariée. La
corrélation était le mauvais outil pour trancher : sur des séries à 15 points non
nuls, elle ne distingue pas « deux séries différentes » de « une série et un
écart d'un point ».

Cette correction ne change pas la décision (les deux paires restent inévaluables)
mais elle change ce qu'il faut remonter à l'encadrant.

**Décision :** pour les quatre paires, **une seule analyse statistique suffit**.
Aucun produit n'est retiré du catalogue — ce n'est pas la décision de cette
session.

**À remonter à l'équipe/encadrant :** la double journalisation émission/réception
est systématique sur ces produits, et les transactions orphelines des paires
Alim. Détaillant Tiers et CASH IN méritent une vérification métier (rupture
d'appariement ? saisie manquante ?).

---

## 8. Analyse des produits naissants

| Produit | Première tx | Retard | Tx totales | Jours actifs | Plis actifs | Tendance |
|---|---|---:|---:|---:|:---:|---|
| CTM | 2026-04-29 | 483 j | 9 | 5 | 1 | 1 tx en avril, 8 en mai |
| MINTROUTE | 2026-04-29 | 483 j | 7 | 4 | 1 | 1 tx en avril, 6 en mai |
| CASH IN EMISSION | 2026-04-02 | 456 j | 7 | 3 | 1 | tout sur 3 jours d'avril |
| CASH IN RECEPTION | 2026-04-02 | 456 j | 6 | 2 | 1 | tout sur 2 jours d'avril |

L'apparition récente est **factuellement établie** : rien pendant 456 à 483 jours,
puis activité. CTM et MINTROUTE apparaissent le **même jour**, le 2026-04-29, à
la **même heure** (16h30) — probablement une mise en service commune, information
à confirmer par l'équipe.

Mais l'étape 7 met en garde à raison : apparition récente ≠ produit naissant
prévisible. Pour ces quatre produits :

- 6 à 9 transactions **au total**, sur 2 à 5 jours actifs ;
- aucune ne dispose de deux points de mesure indépendants dans le temps ;
- la « tendance » de CTM (1 tx en avril → 8 en mai) repose sur deux mois dont le
  premier est incomplet (produit apparu le 29 avril, soit 2 jours d'exposition).
  Extrapoler une croissance là-dessus serait une faute ;
- CASH IN ×2 n'a **aucune** activité après le 2026-04-13 en développement, soit
  34 jours de silence dès la naissance.

Il n'y a pas deux régimes à comparer, comme dans le cas FLOUSSY : il y a un régime
nul et une poignée d'observations. **Ces produits sont naissants et
inévaluables — les deux à la fois, sans contradiction.**

---

## 9. Produits à silence récent — ne pas conclure à l'extinction

Le triage signalait un long silence final pour quatre produits. L'étape 6 demande
de vérifier sans conclure hâtivement. La vérification apporte un résultat que je
n'attendais pas.

### Ce que montre le développement

| Produit | Dernière tx (dév.) | Silence final (dév.) | Volume historique |
|---|---|---:|---:|
| Commerçant to commerçant emission / réception | 2025-11-20 | **178 j** | 3 |
| Transfert Wafacash | 2025-12-16 | **152 j** | 14 |
| Réception de Regul | 2025-12-23 | **145 j** | 6 |

Le seuil du projet (`cycle_de_vie.fenetre_extinction_jours: 60`) est largement
franchi. La lecture naturelle serait « produits éteints ».

### Ce que montre le diagnostic de l'étape 4 (période complète, 573 j)

| Produit | Volume dév. | Volume total | Écart | Dernière tx connue |
|---|---:|---:|---:|---|
| **Commerçant to commerçant emission** | 3 | **66** | **+63** | **2026-07-27** |
| **Commerçant to commerçant réception** | 3 | **66** | **+63** | **2026-07-27** |
| **MINTROUTE** | 7 | **84** | **+77** | **2026-07-26** |
| **CTM** | 9 | **22** | +13 | 2026-06-09 |
| **Transfert Wafacash** | 14 | **26** | +12 | **2026-07-13** |
| Paiement commerçant réception Confrère | 35 | 41 | +6 | 2026-07-27 |
| Réception de Regul | 6 | 6 | 0 | 2025-12-23 |
| Alim. Détaillant Tiers ×2 | 17 / 16 | 17 / 16 | 0 | 2026-04-15 |
| CASH IN ×2 | 7 / 6 | 7 / 6 | 0 | 2026-04-13 |

**La mise en garde de l'étape 6 est pleinement validée, et de la façon la plus
nette possible.** *Commerçant to commerçant* présentait 178 jours de silence en
développement — le candidat le plus évident à l'extinction de tout le lot. Il a en
réalité produit **63 transactions supplémentaires** ensuite, soit 22 fois son
volume de développement, avec une activité jusqu'au dernier jour connu. Ce n'était
pas une extinction : c'était de la rareté qui ressemblait à une extinction.

Même correction pour MINTROUTE (×12) et Transfert Wafacash (×1,9).

**Conclusion pour les quatre produits visés par l'étape 6 :** silence récent
observé en développement, mais **historique insuffisant pour distinguer extinction
réelle et rareté** — et, dans trois cas sur quatre, l'information disponible
montre que ce n'était **pas** une extinction. Seule *Réception de Regul* n'a
aucune activité connue après le 2025-12-23.

Cette découverte a une portée qui dépasse le groupe G : **la règle « silence > 60 j
→ éteint » de la configuration est dangereuse sur les produits rares.** Sur des
séries à 3-14 transactions, un silence de 6 mois est un événement banal. Le point
mérite d'être remonté.

---

## 10. Agrégation jour / semaine / mois — sauve-t-elle des produits ?

L'étape 9 demande de vérifier sans chercher artificiellement une maille qui
produise des métriques.

| Produit | Jours actifs /502 | Semaines actives /72 | Mois actifs /17 | Événements/mois | tx/semaine active |
|---|---|---|---|---:|---:|
| Paiement commerçant réception Confrère | 32 | 22 | 13 | **2,06** | 1,59 |
| Alim. Détaillant émission Tiers | 15 | 10 | 6 | **1,00** | 1,70 |
| Alim. Détaillant réception Tiers | 14 | 10 | 6 | 0,94 | 1,60 |
| Transfert Wafacash | 14 | 12 | 8 | 0,82 | 1,17 |
| CTM | 5 | 3 | 2 | 0,53 | 3,00 |
| CASH IN EMISSION | 3 | 3 | 1 | 0,41 | 2,33 |
| MINTROUTE | 4 | 3 | 2 | 0,41 | 2,33 |
| CASH IN RECEPTION | 2 | 2 | 1 | 0,35 | 3,00 |
| Réception de Regul | 5 | 5 | 3 | 0,35 | 1,20 |
| Commerçant to commerçant emission / réception | 3 | 3 | 2 | 0,18 | 1,00 |
| Micro Paiement - C2C ×2 | 0 | 0 | 0 | 0,00 | — |

**Réponse : non, aucune agrégation ne sauve aucun produit.**

C'est exactement le phénomène que l'étape 9 demandait de documenter. Le meilleur
produit du lot atteint **2,06 événements par mois** ; le suivant, 1,00. À la
maille mensuelle, la série la plus fournie compte 13 points non nuls sur 17 mois,
avec des valeurs entre 1 et 6.

L'agrégation ne crée pas d'information, elle la déplace. Passer de 15 min au mois
fait passer le taux de zéros de 99,93 % à 24 % — un chiffre en apparence
respectable — mais le nombre d'**événements** reste 35. Une série mensuelle de 17
points dont 13 non nuls, construite sur 35 transactions, n'a ni de quoi
s'entraîner, ni de quoi se valider, ni de quoi se tester. Et les quatre plis de
56 jours contiennent chacun moins de deux points mensuels : le protocole
d'évaluation du projet n'existe plus à cette maille.

Ce qu'il faut retenir : **la sparsité de ces produits n'est pas un problème de
résolution temporelle, c'est un problème de nombre d'événements.** Aucun choix de
maille ne le corrige.

---

## 11. Modèle global multi-produits — est-ce une solution ?

Question légitime : le projet entraîne déjà des modèles multi-produits, et un
modèle global peut apprendre la *forme* (profil intra-journalier, effet jour de
semaine, calendrier) sur les produits denses et la transférer aux creux. C'est
d'ailleurs le raisonnement qui a justifié `tous_produits` à la maille jour (D-005).

### Ce que pèserait le groupe G dans un tel modèle

- **28,3 % des lignes** d'entraînement (626 496 sur 2 216 832) ;
- **0,0016 % du volume** (123 transactions sur 7 805 238) ;
- de **0 à 34 créneaux non nuls** par produit pour apprendre sa spécificité.

Un modèle global verrait donc près d'un tiers de ses lignes porter deux
millièmes de pour cent du signal. Ce déséquilibre n'est pas fatal en soi — c'est
le principe même du transfert — mais il faut examiner ce qui serait réellement
transféré.

### Les produits sont-ils statistiquement compatibles ?

Non, et c'est mesurable. Comparaison du profil horaire du groupe G contre celui
des 13 produits denses :

| | 00h | 04h | 08h | 12h | 16h | 20h |
|---|---:|---:|---:|---:|---:|---:|
| Groupe G (%) | **12,2** | 3,3 | **0,0** | 8,1 | **14,6** | 1,6 |
| Denses (%) | 1,6 | 0,5 | 1,3 | 8,3 | 9,0 | 3,5 |

**Corrélation des deux profils horaires : 0,371.** Le groupe G place 12,2 % de son
volume à minuit (contre 1,6 % pour les denses) et **0 % à 08h** (contre 1,3 %).
Le profil hebdomadaire diverge aussi : le groupe G fait 30,1 % de son volume le
jeudi et 1,6 % le samedi, contre 15,6 % et 14,5 % pour les denses.

La cause est identifiable produit par produit : *Paiement commerçant réception
Confrère* concentre ses transactions entre 00h30 et 05h00, *Réception de Regul*
entre 04h00 et 05h00. Ce sont des **traitements nocturnes**, pas de la demande
client. Le profil des produits denses — qui décrit l'affluence en agence — ne leur
apprendrait rien de juste. Il leur apprendrait quelque chose de **faux**.

Ces pourcentages reposent toutefois sur 123 transactions : ils décrivent ce qu'on
observe, ils ne prouvent pas un profil stable. C'est précisément le fond du
problème — on ne peut ni affirmer la compatibilité, ni la réfuter avec certitude.

### Le transfert peut-il fournir le niveau ?

Non. Un modèle global peut transférer la **forme**, jamais le **niveau** : le
niveau d'un produit s'apprend sur ses propres observations. Avec 3 à 34 créneaux
non nuls, il n'y a pas de quoi estimer une intensité. Le modèle produirait, en
pratique, une valeur proche de zéro pour tous ces produits — ce qui revient au
prédicteur zéro, sans en avoir l'honnêteté.

Et la co-occurrence ne fournit pas de secours : sur les 502 jours, **76 jours
seulement** ont au moins un produit G actif, **24** en ont au moins deux, et
**aucun jour n'en a trois ou plus**. Les produits du groupe G ne s'éclairent pas
mutuellement.

### Conclusion

**Un modèle global ne résout pas le problème du groupe G.** Il ne le résout pas
parce que le problème n'est pas l'absence de forme à transférer, mais l'absence
d'observations pour estimer un niveau et — surtout — **l'absence d'observations
pour évaluer le résultat**. Même un modèle global parfait laisserait la question
initiale entière : sur quoi mesure-t-on qu'il a raison ?

À noter : l'inclusion du groupe G dans l'entraînement global à la maille jour
relève de la décision D-005 et n'est **pas** remise en cause ici. Ce qui est
tranché, c'est qu'on ne peut pas **publier ni évaluer** une prévision par produit
pour ces 13 séries.

---

## 12. Décision d'évaluabilité

Classification demandée à l'étape 2, plis actifs comme critère central.

| Classe | Définition opérationnelle | Produits |
|---|---|---|
| **A. ÉVALUABLE** | 4 plis actifs, métriques définissables, dénominateur MASE stable | **aucun** |
| **B. ÉVALUABLE AVEC RÉSERVES** | ≥ 3 plis actifs et volume permettant une mesure, même fragile | **aucun** |
| **C. INÉVALUABLE AVEC LE PROTOCOLE ACTUEL** | < 4 plis actifs **ou** dénominateur MASE instable | **11 produits** |
| **D. AUCUNE DONNÉE** | 0 observation en développement | **2 produits** |

**Classe D (2) :** Micro Paiement - C2C Réc, Micro Paiement - C2C Emission.

**Classe C (11) :** les onze autres.

*Paiement commerçant réception Confrère* a été examiné à part, comme candidat
possible à la classe B : c'est le seul produit à 3 plis actifs et le seul dont le
dénominateur MASE (0,001452) n'est pas le plus dégénéré du lot. Il est néanmoins
classé C, pour trois raisons cumulées et non pour un seuil : le pli 2 est vide,
donc la moyenne inter-plis est déjà biaisée ; son dénominateur MASE reste **69 fois
sous le seuil d'instabilité** de la configuration ; et ses 35 transactions
réparties sur 32 jours actifs signifient qu'aucun jour n'apporte plus d'un
événement, donc aucune structure n'est estimable. La classe B resterait vide même
en assouplissant le critère de plis.

---

## 13. Gestion opérationnelle proposée

### La distinction demandée à l'étape 11

| | Aucune prévision | Zéro provisoire |
|---|---|---|
| **Ce que le système fait** | ne retourne pas de valeur ; retourne un statut « non couvert » | retourne la valeur 0 |
| **Ce que cela affirme** | « je ne sais pas » | « j'estime 0, faute d'information » |
| **Statut de la valeur** | il n'y en a pas | valeur opérationnelle, **pas une prédiction ML** |
| **Effet sur les métriques** | exclu des agrégats publiés | doit être **marqué** et exclu des moyennes de performance |
| **Risque** | le consommateur doit gérer l'absence | le 0 peut être confondu avec une prévision validée |

La différence n'est pas cosmétique. Un 0 non marqué entrera dans les moyennes de
MAE du projet et les fera artificiellement briller — c'est le piège identifié dès
le triage. Toute valeur 0 servie doit porter un indicateur explicite.

### Recommandation par produit

| Produit | Stratégie | Justification |
|---|---|---|
| Paiement commerçant réception Confrère | **6. À surveiller** + 4. zéro provisoire marqué | Le plus proche du seuil ; activité continue jusqu'à la fin du développement ; 3 plis actifs |
| Transfert Wafacash | **6. À surveiller** + 4. zéro provisoire marqué | Activité confirmée après le développement (×1,9) ; le silence n'était pas une extinction |
| CTM | **6. À surveiller** + 4. zéro provisoire marqué | Naissant, activité confirmée après le développement (×2,4) |
| MINTROUTE | **6. À surveiller** + 4. zéro provisoire marqué | Naissant, forte accélération connue (×12) — le plus prometteur du lot |
| Commerçant to commerçant emission | **6. À surveiller** + 4. zéro provisoire marqué | ×22 après le développement ; à traiter comme série unique avec sa réception |
| Commerçant to commerçant réception | **doublon exact** — même traitement | Une seule analyse statistique |
| Alim. Détaillant émission Tiers | **4. Zéro provisoire marqué** | Aucune activité connue depuis le 2026-04-15 ; 1 pli |
| Alim. Détaillant réception Tiers | **doublon à 1 tx près** — même traitement | Une seule analyse statistique |
| CASH IN EMISSION | **4. Zéro provisoire marqué** | Aucune activité connue depuis le 2026-04-13 ; toute l'activité sur 3 jours |
| CASH IN RECEPTION | **doublon à 1 tx près** — même traitement | Une seule analyse statistique |
| Réception de Regul | **4. Zéro provisoire marqué** + **3. règle métier à instruire** | Les 5 transactions entre 04h00 et 05h00 suggèrent un traitement programmé ; à confirmer auprès de l'équipe avant toute règle |
| Micro Paiement - C2C Réc | **5. Aucune prévision** | 0 observation en développement : rien à entraîner, rien à évaluer |
| Micro Paiement - C2C Emission | **5. Aucune prévision** | idem |

Aucun produit ne relève des stratégies **1 (prévision ML)** ni **2 (prévision
statistique simple)** : même une moyenne mobile ou un lissage exponentiel exige
des observations récurrentes, et un SES ajusté sur 3 transactions n'est pas une
méthode statistique, c'est une décoration.

---

## 14. Critères de réintégration proposés

**Ce sont des critères opérationnels proposés, pas des vérités scientifiques.**
Ils sont dérivés du protocole existant du projet, et c'est leur seule
justification : ils garantissent que le protocole d'évaluation *fonctionne*, sans
prétendre qu'un produit qui les franchit sera *prévisible*.

Un produit peut être proposé pour réévaluation ML quand **les quatre conditions**
sont réunies :

| # | Critère | Valeur proposée | Pourquoi cette valeur |
|---|---|---|---|
| 1 | **Plis actifs** | **4 sur 4** | Condition d'existence du protocole (`validation.n_plis: 4`). En dessous, la moyenne inter-plis mélange des mesures et du vide. Critère central et non négociable. |
| 2 | **Jours actifs** | **≥ 90** | Reprend `eda.previsibilite.jours_actifs_min: 90`, déjà utilisé par le projet. Aucun produit du groupe G n'en compte plus de 32 aujourd'hui. |
| 3 | **Dénominateur du MASE** | **≥ 0,10** à la maille servie | Reprend `metriques.seuil_denominateur_instable`. En dessous, la métrique principale du projet est déclarée instable — donc le produit n'est pas mesurable, quel que soit le modèle. |
| 4 | **Répétition temporelle** | **≥ 1 transaction par mois sur 12 mois consécutifs** | Distingue une activité récurrente d'une rafale. CTM ferait 8 tx en un mois sans satisfaire ce critère — et c'est voulu. |

Le critère 4 est le seul qui ne provienne pas directement de la configuration ; il
répond au phénomène observé au §10 (des produits à 0,2–2 événements par mois) et
au §9 (des silences de 6 mois qui ne sont pas des extinctions).

**Rythme actuel et horizon réaliste.** En projetant le rythme des 180 derniers
jours de développement :

| Produit | tx/jour (180 derniers j) | Projection sur 1 an |
|---|---:|---:|
| Paiement commerçant réception Confrère | 0,0611 | ~22 tx |
| CTM | 0,0500 | ~18 tx |
| MINTROUTE | 0,0389 | ~14 tx |
| CASH IN EMISSION | 0,0389 | ~14 tx |
| Alim. Détaillant Tiers ×2 | 0,0333 / 0,0278 | ~12 / ~10 tx |
| Transfert Wafacash | 0,0111 | ~4 tx |
| Commerçant to commerçant ×2 | 0,0056 | ~2 tx |

Aucun produit n'atteindrait 90 jours actifs en un an au rythme observé. **Ces
projections sont fragiles** — elles reposent sur des effectifs à un chiffre, et
MINTROUTE a démenti la sienne d'un facteur 12 dans les faits. Elles ne servent
qu'à fixer un ordre de grandeur : la réintégration se compte en années, pas en
mois, sauf changement de régime.

**Mécanisme proposé :** réévaluer les critères 1 à 4 à chaque rafraîchissement du
panel, produire une ligne de statut par produit, et ne rouvrir le dossier ML que
lorsque les quatre sont franchis. Sans mécanisme automatique, ces 13 produits
resteront indéfiniment dans l'angle mort.

---

## 15. Limites

Ce rapport doit être lu avec ces réserves, qui sont substantielles.

1. **123 transactions.** Toutes les statistiques de ce rapport reposent sur des
   effectifs à un ou deux chiffres. Les pourcentages (profils horaires,
   corrélations, densités) sont des descriptions de ce qui a été observé, **pas
   des estimations de paramètres**. Ils ne supportent aucun test d'hypothèse.

2. **L'absence de preuve n'est pas la preuve de l'absence.** Conclure « inévaluable
   avec le protocole actuel » n'est pas conclure « ce produit est imprévisible ».
   C'est conclure qu'avec 502 jours d'historique et quatre plis de 56 jours, rien
   ne peut être ni appris ni vérifié. Un historique plus long pourrait changer la
   réponse — le §9 en donne trois exemples concrets.

3. **Le silence n'est pas l'extinction, et ce rapport l'a lui-même vérifié à ses
   dépens.** Trois produits classés « silence prolongé » sur le développement ont
   en réalité poursuivi leur activité. C'est la limite la plus importante à
   retenir : sur des séries rares, l'inférence de cycle de vie est très peu fiable.

4. **La période post-développement n'a pas été analysée.** Le §9 s'appuie sur des
   compteurs agrégés d'un artefact existant (volume total, dates extrêmes), pas
   sur les valeurs elles-mêmes. Ces chiffres établissent une **existence**, pas une
   trajectoire, et n'ont servi qu'à réfuter des conclusions d'extinction — jamais
   à construire ou évaluer une prévision.

5. **Information métier absente.** Rien dans le dépôt n'explique pourquoi CTM et
   MINTROUTE apparaissent le même jour à la même heure, pourquoi *Réception de
   Regul* ne tourne qu'entre 04h et 05h, ni pourquoi l'émission et la réception
   sont doublement journalisées. Ces questions relèvent de l'équipe, et leurs
   réponses pourraient modifier plusieurs conclusions.

6. **Le seuil de 90 jours actifs est hérité, pas démontré.** Il vient de la
   configuration du projet et n'a pas été validé empiriquement pour ce cas d'usage.

---

## 16. Tableau final — décision par produit

| Produit | Transactions | Jours actifs | Folds actifs | Situation | Évaluable ML ? | Maille possible | Gestion proposée | Réintégration |
|---|---:|---:|:---:|---|:---:|---|---|---|
| Paiement commerçant réception Confrère | 35 | 32 | 3 | Rare, actif jusqu'à la fin du dév. | **Non** (C) | aucune | Zéro provisoire marqué + surveillance | Critères 1-4 ; ~22 tx/an projetées |
| Alim. Détaillant émission Tiers | 17 | 15 | 1 | Rare, 2 fenêtres disjointes | **Non** (C) | aucune | Zéro provisoire marqué | Critères 1-4 |
| Alim. Détaillant réception Tiers | 16 | 14 | 1 | Miroir à 1 tx près | **Non** (C) | aucune | Idem — série unique | Avec son émission |
| Transfert Wafacash | 14 | 14 | 1 | Rare ; silence dév. démenti (×1,9) | **Non** (C) | aucune | Zéro provisoire marqué + surveillance | Critères 1-4 |
| CTM | 9 | 5 | 1 | Naissant (2026-04-29) | **Non** (C) | aucune | Zéro provisoire marqué + surveillance | Critères 1-4, dont 12 mois consécutifs |
| CASH IN EMISSION | 7 | 3 | 1 | Naissant, activité sur 3 jours | **Non** (C) | aucune | Zéro provisoire marqué | Critères 1-4 |
| MINTROUTE | 7 | 4 | 1 | Naissant ; ×12 après le dév. | **Non** (C) | aucune | Zéro provisoire marqué + surveillance **prioritaire** | Critères 1-4 ; le plus proche |
| CASH IN RECEPTION | 6 | 2 | 1 | Miroir à 1 tx près | **Non** (C) | aucune | Idem — série unique | Avec son émission |
| Réception de Regul | 6 | 5 | 1 | Rare ; créneaux 04h-05h | **Non** (C) | aucune | Zéro provisoire + règle métier à instruire | Critères 1-4 |
| Commerçant to commerçant emission | 3 | 3 | 1 | Rare ; ×22 après le dév. | **Non** (C) | aucune | Zéro provisoire marqué + surveillance | Critères 1-4 |
| Commerçant to commerçant réception | 3 | 3 | 1 | **Doublon exact** | **Non** (C) | aucune | Idem — série unique | Avec son émission |
| Micro Paiement - C2C Réc | **0** | 0 | **0** | Aucune donnée en dév. | **Non** (D) | aucune | **Aucune prévision** | Après première activité récurrente |
| Micro Paiement - C2C Emission | **0** | 0 | **0** | Aucune donnée en dév. | **Non** (D) | aucune | **Aucune prévision** | Après première activité récurrente |

## 17. Tableau final — par situation

| Situation | Produits | Justification | Traitement |
|---|---|---|---|
| **Aucune donnée en développement** | Micro Paiement - C2C Réc, Micro Paiement - C2C Emission | 0 transaction sur 502 j et 48 192 créneaux ; 0 pli actif ; aucune cible, aucune métrique définie | **Aucune prévision** — le système ne prétend produire aucune valeur |
| **Naissants non modélisables** | CTM, MINTROUTE, CASH IN EMISSION, CASH IN RECEPTION | Apparus 456 à 483 j après le début ; 6 à 9 tx ; 2 à 5 jours actifs ; 1 pli actif | Zéro provisoire marqué + **surveillance** ; MINTROUTE prioritaire (×12) |
| **Rares avec activité récente confirmée** | Paiement commerçant réception Confrère, Transfert Wafacash, Commerçant to commerçant emission (≡ réception) | 3 à 35 tx ; ≤ 3 plis ; activité poursuivie après le développement | Zéro provisoire marqué + **surveillance** |
| **Rares sans activité récente connue** | Alim. Détaillant émission Tiers (≡ réception), Réception de Regul | 6 à 17 tx ; 1 pli ; rien après avril 2026 (resp. déc. 2025) — **sans conclure à l'extinction** | Zéro provisoire marqué ; Réception de Regul : règle métier à instruire |
| **Doublons** | C2C emission/réception (identique) ; Alim. Dét. Tiers ×2 et CASH IN ×2 (1 tx d'écart) | Vérifié créneau par créneau sur 48 192 créneaux | **Une seule analyse statistique** ; aucun retrait du catalogue ; à remonter à l'encadrant |

---

## 18. Recommandation finale — réponses aux 10 questions

**1. Quels produits sont définitivement inévaluables avec les données actuelles ?**
Les **13**, sans exception. 11 en classe C (protocole inapplicable), 2 en classe D
(aucune donnée). Aucun produit ne relève des classes A ou B. Le mot « définitivement »
mérite toutefois d'être nuancé : inévaluable **avec les données actuelles et le
protocole actuel**, ce qui n'est pas une propriété permanente du produit.

**2. Quels produits sont simplement en attente d'accumulation de données ?**
Cinq, dont l'activité est confirmée après le développement : **MINTROUTE** (×12,
le plus prometteur), **Commerçant to commerçant** (×22, série unique), **CTM**
(×2,4), **Transfert Wafacash** (×1,9), **Paiement commerçant réception Confrère**
(activité jusqu'au dernier jour connu). Ce sont eux qu'il faut surveiller.

**3. Quels produits sont réellement vides ?**
**Aucun, au sens strict** — et c'est une correction du triage. Les deux Micro
Paiement - C2C sont vides sur **toute la période de développement** (0 tx / 502 j),
mais le diagnostic de l'étape 4 leur attribue 1 transaction le 2026-06-19. Ils ne
sont pas des lignes de catalogue mortes ; ils sont sans données exploitables.

**4. Quels produits présentent un silence récent sans qu'on puisse conclure à
l'extinction ?**
Les quatre visés par l'étape 6 — et la vérification va plus loin que la prudence
demandée. *Commerçant to commerçant* (178 j de silence, le candidat le plus
évident) a produit **63 transactions supplémentaires** ensuite ; *Transfert
Wafacash* et *MINTROUTE* de même. **Ce n'étaient pas des extinctions.** Seule
*Réception de Regul* n'a aucune activité connue après le 2025-12-23, et même là,
6 transactions historiques ne permettent pas de conclure.

**5. Les doublons doivent-ils être considérés comme une seule série statistique ?**
**Oui.** *Commerçant to commerçant emission/réception* : identiques sur les 48 192
créneaux. *Alim. Détaillant Tiers* et *CASH IN* : identiques **à une transaction
près** (correction du triage, qui les jugeait distincts sur la corrélation). Une
seule analyse suffit dans les quatre cas. Aucun produit n'est retiré du catalogue.

**6. Une agrégation jour/semaine/mois sauve-t-elle certains produits ?**
**Non, aucun.** Le meilleur produit atteint 2,06 événements par mois, le suivant
1,00. L'agrégation déplace les zéros sans créer d'événements : 35 transactions
restent 35 transactions à toutes les mailles. Et à la maille mensuelle, les plis
de 56 jours contiennent moins de deux points — le protocole disparaît.

**7. Un modèle global résoudrait-il le problème ?**
**Non.** Il ne fournirait pas le niveau (3 à 34 créneaux non nuls par produit), et
le profil des produits denses est **incompatible** avec celui du groupe G
(corrélation horaire 0,371 ; 12,2 % du volume à minuit contre 1,6 %). Plusieurs
produits du groupe G sont des traitements nocturnes, pas de la demande client :
le transfert leur apprendrait quelque chose de faux. Et surtout, un modèle global
parfait laisserait entière la question de l'évaluation.

**8. Quelle gestion opérationnelle pour chacun ?**
Deux produits en **« aucune prévision »** (Micro Paiement - C2C), onze en **« zéro
provisoire explicitement marqué »**, dont cinq assortis d'une **surveillance** et
un (*Réception de Regul*) d'une **règle métier à instruire**. Le marquage est
impératif : un 0 non signalé entrera dans les moyennes de MAE publiées et les
embellira artificiellement.

**9. Quels critères permettraient une réintégration ?**
Quatre critères cumulatifs, **proposés comme critères opérationnels** : 4 plis
actifs sur 4 (condition d'existence du protocole), ≥ 90 jours actifs
(`eda.previsibilite`), dénominateur MASE ≥ 0,10 (`metriques`), et ≥ 1 transaction
par mois sur 12 mois consécutifs (répétition, pour écarter les rafales). Les trois
premiers viennent de la configuration du projet ; le quatrième répond aux
phénomènes observés ici.

**10. Produire artificiellement des prévisions 15 min serait-il statistiquement
défendable ?**
**Non, sans réserve.** À 15 min, ces produits présentent 99,93 % à 100 % de zéros
et un dénominateur MASE de 69 à ∞ fois sous le seuil d'instabilité de la
configuration. Une sortie 15 min serait, pour tous, un zéro constant décoré du
nom de prévision. Elle produirait des MAE excellentes — 0,000125 pour CASH IN
RECEPTION — qui ne mesureraient rien, et qui, agrégées aux autres produits,
**amélioreraient artificiellement les chiffres publiés du projet**. Ce serait un
mensonge par construction, et c'est exactement le piège que le triage avait
identifié.

L'objectif du projet reste de prévoir à 15 minutes **lorsque c'est statistiquement
raisonnable**. Pour ces 13 produits, ce n'est pas le cas — et l'homogénéité du
système ne justifie pas de fabriquer une prévision qui n'en est pas une.

### Recommandation

**Sortir les 13 produits du périmètre d'évaluation ML publié**, sans les retirer du
catalogue ni de l'entraînement global à la maille jour (décision D-005 inchangée).
Servir un **0 explicitement marqué** pour 11 d'entre eux, **aucune valeur** pour les
2 sans données. Mettre en place le mécanisme de réintégration du §14 et surveiller
en priorité **MINTROUTE** et **Commerçant to commerçant**, dont l'activité connue
après le développement est multipliée par 12 et 22.

### Trois points à remonter à l'encadrant

1. **La règle « silence > 60 j → éteint » de `config.yaml` est risquée sur les
   produits rares.** Trois produits l'auraient déclenchée à tort. Sur des séries à
   3-14 transactions, un silence de six mois est banal.
2. **La double journalisation émission/réception** est systématique sur quatre
   paires, avec des transactions orphelines sur deux d'entre elles (Alim.
   Détaillant Tiers le 2026-03-23, CASH IN le 2026-04-07) : rupture d'appariement
   à vérifier.
3. **CTM et MINTROUTE apparaissent le même jour à la même heure** (2026-04-29,
   16h30) — vraisemblablement une mise en service commune, à confirmer.

---

## Annexe A — Les 123 transactions du groupe G

Intégralité des données du lot. Format `date heure×quantité`.

**Paiement commerçant réception Confrère** (35 tx / 34 créneaux)
2025-01-16 00:30 · 2025-01-17 01:15×2 · 2025-01-28 00:30 · 2025-02-13 00:45 ·
2025-02-19 00:45 · 2025-02-23 04:30 · 2025-03-04 00:45 · 2025-03-25 01:00 ·
2025-03-26 00:45 · 2025-03-27 00:30 · 2025-03-27 05:00 · 2025-03-28 21:00 ·
2025-04-14 16:45 · 2025-04-17 00:30 · 2025-05-14 00:30 · 2025-05-16 06:30 ·
2025-08-27 00:30 · 2025-10-02 01:30 · 2025-10-02 01:45 · 2025-10-15 01:30 ·
2025-10-29 00:45 · 2025-10-30 00:45 · 2025-11-05 00:30 · 2026-01-29 03:30 ·
2026-02-12 14:15 · 2026-02-15 02:30 · 2026-02-19 11:00 · 2026-03-20 01:30 ·
2026-03-22 03:30 · 2026-03-27 17:30 · 2026-04-16 06:00 · 2026-04-22 02:00 ·
2026-04-30 02:15 · 2026-05-12 02:45
*(26 des 34 créneaux entre 00h00 et 06h30 — traitement nocturne)*

**Alimentation Détaillant émission Tiers** (17 tx / 16 créneaux)
2025-05-07 11:45 · 2025-05-07 13:30 · 2025-05-08 15:15 · 2025-05-09 09:45 ·
2025-06-12 10:00 · 2025-06-26 12:30 · 2025-07-16 14:30 · 2025-07-17 12:15 ·
2025-07-29 12:15 · 2025-09-09 09:45×2 · **2026-03-23 04:15** · 2026-03-25 20:00 ·
2026-03-30 22:45 · 2026-04-03 02:15 · 2026-04-06 00:00 · 2026-04-15 01:30

**Alimentation Détaillant réception Tiers** (16 tx / 15 créneaux)
Identique à l'émission, **sauf le 2026-03-23 04:15 absent**.

**Transfert Wafacash** (14 tx / 14 créneaux)
2025-01-04 17:15 · 2025-01-14 14:45 · 2025-01-16 17:15 · 2025-02-02 16:15 ·
2025-03-06 11:45 · 2025-05-31 13:45 · 2025-06-04 09:00 · 2025-06-17 18:45 ·
2025-07-28 14:00 · 2025-09-05 12:30 · 2025-09-29 18:45 · 2025-09-30 17:45 ·
2025-12-08 12:15 · 2025-12-16 12:15

**CTM** (9 tx / 9 créneaux)
2026-04-29 16:30 · 2026-05-05 16:15 · 2026-05-08 11:30 · 2026-05-08 11:45 ·
2026-05-08 15:30 · 2026-05-08 16:15 · 2026-05-11 12:30 · 2026-05-11 15:45 ·
2026-05-12 22:45

**CASH IN EMISSION** (7 tx / 5 créneaux)
2026-04-02 16:00 · 2026-04-02 16:30×3 · 2026-04-02 17:00 · **2026-04-07 22:30** ·
2026-04-13 10:00

**MINTROUTE** (7 tx / 6 créneaux)
2026-04-29 16:30 · 2026-05-05 16:15×2 · 2026-05-05 16:30 · 2026-05-13 15:45 ·
2026-05-14 10:45 · 2026-05-14 16:45

**CASH IN RECEPTION** (6 tx / 4 créneaux)
2026-04-02 16:00 · 2026-04-02 16:30×3 · 2026-04-02 17:00 · 2026-04-13 10:00
*(identique à l'émission sauf le 2026-04-07 22:30)*

**Réception de Regul** (6 tx / 5 créneaux)
2025-04-04 05:00×2 · 2025-06-13 05:00 · 2025-06-25 05:00 · 2025-12-08 04:45 ·
2025-12-23 04:00
*(les 5 créneaux entre 04h00 et 05h00)*

**Commerçant to commerçant emission** (3 tx / 3 créneaux)
2025-04-22 15:45 · 2025-11-12 18:30 · 2025-11-20 18:15

**Commerçant to commerçant réception** (3 tx / 3 créneaux)
**Strictement identique** à l'émission.

**Micro Paiement - C2C Réc / Emission** — aucune transaction en développement.

---

## Annexe B — Reproductibilité

Source : `data/processed/panel_15min.parquet`, restreint au développement par
`src.models.data_preparation.decouper_developpement()`. Plis obtenus par
`generer_plis()` sans redéfinition. Seuils lus dans `config.yaml`
(`metriques.seuil_denominateur_instable`, `metriques.periode_saisonniere`,
`eda.previsibilite`, `eda.cycle_de_vie`, `decoupage.validation`).

Le §9 et le §5 utilisent en complément `data/processed/diagnostic_produits.csv`,
artefact **préexistant** de l'étape 4 couvrant la période complète (55 008
créneaux). Seuls des compteurs agrégés en ont été lus (volume total, nombre de
créneaux non nuls, dates extrêmes). **`charger_test()` n'a pas été appelé** et
aucune valeur de la cible n'a été lue sur une date ≥ 2026-05-18.

Rappel de méthode (déjà signalé au triage) : dans le panel, `date` est une date
**sans heure** et l'heure vit dans `slot` (1-96). Tout calcul temporel de ce
rapport reconstruit l'horodatage `date + (slot−1)×15 min`.
