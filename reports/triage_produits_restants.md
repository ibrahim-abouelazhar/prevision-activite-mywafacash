# Triage des produits restants

**Phase : COMPRENDRE → TRIAGE.** Aucun modèle entraîné, aucun Optuna, aucune
modification de `config.yaml`, aucun appel à `charger_test()`. Toutes les mesures
portent sur le **développement seul** (2025-01-01 → 2026-05-17, 502 jours),
obtenu par `decouper_developpement()`.

---

## 1. Objectif

Répondre à une question, et une seule :

> Quels produits restants ont assez de données et de structure pour mériter une
> vraie analyse ML, et lesquels présentent le **même** problème statistique et
> peuvent donc être traités ensemble ?

Le but n'est pas de choisir un modèle, ni d'arrêter une maille. Les mailles
proposées ici sont des **candidates à tester**, pas des décisions.

---

## 2. Liste exacte des produits analysés

Le catalogue a été vérifié dans le code, pas supposé. Le panel
(`data/processed/panel_15min.parquet`) contient **46 produits**. Le périmètre des
« restants » se déduit mécaniquement :

- **13 produits denses** = ceux qui n'ont *aucune* entrée dans
  `config.yaml → maille_prevision.par_produit` (ils tombent sur le défaut `15min`) :
  CMI TO WALLET, Micro Paiement - Paiement commerçant Emission, Micro Paiement -
  Paiement commerçant Réception, Paiment facture, emission cash express, mobile to
  mobile Réception Confrère, mobile to mobile emission, mobile to mobile emission
  Confrère, mobile to mobile réception, payement binga, retrait, versement propre,
  versement tiers.
- **10 produits déjà décidés** (décisions 4 à 10 de la consigne) : Paiement
  Commerçant emission, Paiement commerçant réception, Virement émis vers un
  confrère, Virement émis vers AWB, distribution cash express, resiliation,
  Alimentation carte Floussy Propre, Virement reçu, Prélèvement CNSS, Paiement Télecom.

Reste **23 produits**, exactement la liste de contrôle fournie. Le catalogue
confirme la liste attendue — aucun produit surprise, aucun manquant.

---

## 3. Tableau de diagnostic complet

Développement : 502 jours × 96 créneaux = **48 192 créneaux** par produit.

| Produit | Volume | Moy/j | Méd/j | Max/j | Moy 15m | Max 15m | Jours actifs | % jours | Créneaux actifs | % créneaux | % zéros | Cr/jour actif | Part pic | Var/moy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Extourne | 2 539 | 5,06 | 0 | 410 | 0,053 | 219 | 225 | 44,8 % | 545 | 1,131 % | 98,87 % | 2,42 | 0,824 | 54,57 |
| Annulation cash express | 1 620 | 3,23 | 2 | 20 | 0,034 | 6 | 410 | 81,7 % | 1 439 | 2,986 % | 97,01 % | 3,51 | 0,509 | 1,24 |
| Paiement Vignette | 325 | 0,65 | 0 | 26 | 0,007 | 4 | 82 | 16,3 % | 274 | 0,569 % | 99,43 % | 3,34 | 0,626 | 1,37 |
| Retour Cash Express | 294 | 0,59 | 0 | 5 | 0,006 | 4 | 199 | 39,6 % | 284 | 0,589 % | 99,41 % | 1,43 | 0,825 | 1,08 |
| Alimentation Détaillant émission | 261 | 0,52 | 0 | 17 | 0,005 | 5 | 130 | 25,9 % | 233 | 0,483 % | 99,52 % | 1,79 | 0,761 | 1,28 |
| Alimentation Détaillant réception | 261 | 0,52 | 0 | 17 | 0,005 | 5 | 130 | 25,9 % | 233 | 0,483 % | 99,52 % | 1,79 | 0,761 | 1,28 |
| Paiement Commerçant emission Confrère | 142 | 0,28 | 0 | 13 | 0,003 | 7 | 68 | 13,5 % | 101 | 0,210 % | 99,79 % | 1,49 | 0,840 | 2,31 |
| Retrait Détaillant réception | 134 | 0,27 | 0 | 7 | 0,003 | 2 | 85 | 16,9 % | 124 | 0,257 % | 99,74 % | 1,46 | 0,833 | 1,15 |
| Retrait Détaillant émission | 134 | 0,27 | 0 | 7 | 0,003 | 2 | 85 | 16,9 % | 124 | 0,257 % | 99,74 % | 1,46 | 0,833 | 1,15 |
| Alimentation carte Floussy Tier | 103 | 0,21 | 0 | 4 | 0,002 | 2 | 73 | 14,5 % | 102 | 0,212 % | 99,79 % | 1,40 | 0,840 | 1,02 |
| Paiement commerçant réception Confrère | 35 | 0,07 | 0 | 2 | 0,001 | 2 | 32 | 6,4 % | 34 | 0,071 % | 99,93 % | 1,06 | 0,969 | 1,06 |
| Alimentation Détaillant émission Tiers | 17 | 0,034 | 0 | 2 | 0,0004 | 2 | 15 | 3,0 % | 16 | 0,033 % | 99,97 % | 1,07 | 0,967 | 1,12 |
| Alimentation Détaillant réception Tiers | 16 | 0,032 | 0 | 2 | 0,0003 | 2 | 14 | 2,8 % | 15 | 0,031 % | 99,97 % | 1,07 | 0,964 | 1,12 |
| Transfert Wafacash | 14 | 0,028 | 0 | 1 | 0,0003 | 1 | 14 | 2,8 % | 14 | 0,029 % | 99,97 % | 1,00 | 1,000 | 1,00 |
| CTM | 9 | 0,018 | 0 | 4 | 0,0002 | 1 | 5 | 1,0 % | 9 | 0,019 % | 99,98 % | 1,80 | 0,750 | 1,00 |
| CASH IN EMISSION | 7 | 0,014 | 0 | 5 | 0,0001 | 3 | 3 | 0,6 % | 5 | 0,010 % | 99,99 % | 1,67 | 0,867 | 1,86 |
| MINTROUTE | 7 | 0,014 | 0 | 3 | 0,0001 | 2 | 4 | 0,8 % | 6 | 0,012 % | 99,99 % | 1,50 | 0,792 | 1,29 |
| CASH IN RECEPTION | 6 | 0,012 | 0 | 5 | 0,0001 | 3 | 2 | 0,4 % | 4 | 0,008 % | 99,99 % | 2,00 | 0,800 | 2,00 |
| Réception de Regul | 6 | 0,012 | 0 | 2 | 0,0001 | 2 | 5 | 1,0 % | 5 | 0,010 % | 99,99 % | 1,00 | 1,000 | 1,33 |
| Commerçant to commerçant emission | 3 | 0,006 | 0 | 1 | 0,00006 | 1 | 3 | 0,6 % | 3 | 0,006 % | 99,99 % | 1,00 | 1,000 | 1,00 |
| Commerçant to commerçant réception | 3 | 0,006 | 0 | 1 | 0,00006 | 1 | 3 | 0,6 % | 3 | 0,006 % | 99,99 % | 1,00 | 1,000 | 1,00 |
| Micro Paiement - C2C Réc | **0** | 0 | 0 | 0 | 0 | 0 | **0** | 0 % | **0** | 0 % | 100 % | — | — | — |
| Micro Paiement - C2C Emission | **0** | 0 | 0 | 0 | 0 | 0 | **0** | 0 % | **0** | 0 % | 100 % | — | — | — |

Le ratio max/médiane est **infini pour 21 produits sur 23** : la médiane
journalière est nulle. Ce n'est pas un artefact — c'est le diagnostic central de
cette session.

---

## 4. Analyse de l'activité

Trois observations qui dominent tout le reste.

**(a) Le volume est dérisoire.** Les 23 produits restants totalisent **6 380
transactions sur 502 jours**, soit 12,7 par jour, tous produits confondus. À titre
de repère, un seul produit dense en fait davantage en une heure. Deux produits
(Extourne, Annulation cash express) portent **65 %** de ce total ; les 21 autres
se partagent 2 221 transactions.

**(b) Deux produits sont vides.** *Micro Paiement - Commerçant to commerçant Réc*
et *Micro Paiement - Commerçant to commerçant Emission* ont **zéro transaction**
sur les 502 jours de développement. Ils figurent au catalogue et dans
`maille_prevision.par_produit`, mais n'ont aucune observation. Il n'y a rien à
modéliser, rien à évaluer, et aucune métrique n'est définissable.

**(c) Six produits sont des doublons stricts.** Vérifié au créneau de 15 minutes,
pas au nom :

| Paire | Identiques au créneau ? | Corrélation |
|---|---|---:|
| Alimentation Détaillant émission / réception | **oui, exactement** | 1,0000 |
| Retrait Détaillant émission / réception | **oui, exactement** | 1,0000 |
| Commerçant to commerçant emission / réception | **oui, exactement** | 1,0000 |
| Alimentation Détaillant émission / réception Tiers | non (17 vs 16) | 0,9733 |
| CASH IN EMISSION / RECEPTION | non (7 vs 6) | 0,9608 |
| Paiement Commerçant emission / réception Confrère | **non** (142 vs 35) | **0,0172** |

Les trois premières paires sont la **même série dupliquée** : chaque transaction
est journalisée deux fois, en émission et en réception. Les traiter séparément,
c'est faire deux fois la même analyse et compter deux fois le même résultat. En
revanche la paire *Paiement Commerçant … Confrère* n'est **pas** un miroir
(corrélation 0,017, volumes 142 vs 35) : malgré des noms symétriques, ce sont deux
séries distinctes. C'est exactement le piège que l'étape 6 de la consigne
interdit — regrouper sur le nom.

---

## 5. Analyse de la sparsité

Densité de créneaux non nuls aux trois mailles :

| Produit | % créneaux 15 min | % heures | % jours | Moy/jour |
|---|---:|---:|---:|---:|
| Annulation cash express | 2,99 % | 10,35 % | **81,7 %** | 3,23 |
| Extourne | 1,13 % | 3,51 % | 44,8 % | 5,06 |
| Retour Cash Express | 0,59 % | 2,32 % | 39,6 % | 0,59 |
| Paiement Vignette | 0,57 % | 1,92 % | 16,3 % | 0,65 |
| Alimentation Détaillant émission / réception | 0,48 % | 1,65 % | 25,9 % | 0,52 |
| Retrait Détaillant émission / réception | 0,26 % | 0,97 % | 16,9 % | 0,27 |
| Alimentation carte Floussy Tier | 0,21 % | 0,83 % | 14,5 % | 0,21 |
| Paiement Commerçant emission Confrère | 0,21 % | 0,76 % | 13,5 % | 0,28 |
| Paiement commerçant réception Confrère | 0,07 % | 0,27 % | 6,4 % | 0,07 |
| Alim. Détaillant émission / réception Tiers | 0,03 % | 0,13 % | 3,0 % | 0,03 |
| Transfert Wafacash | 0,03 % | 0,12 % | 2,8 % | 0,03 |
| CTM, CASH IN ×2, MINTROUTE, Récep. de Regul, C2C ×2 | < 0,02 % | < 0,07 % | ≤ 1,0 % | ≤ 0,018 |
| Micro Paiement - C2C ×2 | 0 % | 0 % | 0 % | 0 |

Le seuil de prévisibilité du projet (`config.yaml → eda.previsibilite`) demande
**20 %** de créneaux non nuls à 15 min et à l'heure, et **50 %** de jours actifs.
**Aucun** des 23 produits n'atteint le seuil 15 min. **Aucun** n'atteint le seuil
horaire. **Un seul** — Annulation cash express, 81,7 % — atteint le seuil
journalier. Le critère `jours_actifs_min: 90` n'est franchi que par cinq produits
(Annulation 410, Extourne 225, Retour Cash Express 199, Alim. Détaillant 130 ×2).

Ce tableau **valide globalement** l'affectation provisoire à la maille jour : c'est
la seule maille où quelque chose est observable. Mais il la valide de façon très
inégale — pour la majorité des produits, même le jour est trop creux.

---

## 6. Analyse des folds

Plis de validation (générés par `generer_plis()`, non redéfinis) :
pli 1 = 2025-10-06 → 11-30, pli 2 = 12-01 → 2026-01-25, pli 3 = 01-26 → 03-22,
pli 4 = 03-23 → 05-17.

Volume par pli, puis jours actifs par pli :

| Produit | V1 | V2 | V3 | V4 | J1 | J2 | J3 | J4 | Folds actifs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| Extourne | 498 | 65 | 784 | 229 | 35 | 20 | 34 | 33 | 4 |
| Annulation cash express | 371 | 272 | 130 | 172 | 55 | 54 | 47 | 49 | 4 |
| Paiement Vignette | **0** | 138 | 105 | 13 | 0 | 28 | 14 | 10 | **3** |
| Retour Cash Express | 47 | 49 | 47 | 54 | 25 | 30 | 31 | 32 | 4 |
| Alim. Détaillant émission / réception | 42 | 49 | 36 | 40 | 15 | 25 | 24 | 23 | 4 |
| Paiement Commerçant emission Confrère | 7 | 31 | 48 | 24 | 3 | 17 | 21 | 14 | 4 |
| Retrait Détaillant émission / réception | 19 | 34 | 25 | 28 | 14 | 20 | 17 | 15 | 4 |
| Alimentation carte Floussy Tier | 7 | 14 | 45 | 26 | 7 | 11 | 27 | 19 | 4 |
| Paiement commerçant réception Confrère | 4 | **0** | 6 | 5 | 4 | 0 | 6 | 5 | **3** |
| Alim. Détaillant émission Tiers | 0 | 0 | 0 | 6 | 0 | 0 | 0 | 6 | **1** |
| Alim. Détaillant réception Tiers | 0 | 0 | 0 | 5 | 0 | 0 | 0 | 5 | **1** |
| Transfert Wafacash | 0 | 2 | 0 | 0 | 0 | 2 | 0 | 0 | **1** |
| Réception de Regul | 0 | 2 | 0 | 0 | 0 | 2 | 0 | 0 | **1** |
| Commerçant to commerçant émission / réception | 2 | 0 | 0 | 0 | 2 | 0 | 0 | 0 | **1** |
| CTM | 0 | 0 | 0 | 9 | 0 | 0 | 0 | 5 | **1** |
| MINTROUTE | 0 | 0 | 0 | 7 | 0 | 0 | 0 | 4 | **1** |
| CASH IN EMISSION | 0 | 0 | 0 | 7 | 0 | 0 | 0 | 3 | **1** |
| CASH IN RECEPTION | 0 | 0 | 0 | 6 | 0 | 0 | 0 | 2 | **1** |
| Micro Paiement - C2C ×2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | **0** |

**C'est le résultat le plus décisif de la session.** Dix produits n'ont d'activité
que dans **un seul pli sur quatre**, et deux n'en ont dans aucun. Le protocole de
validation du projet repose sur quatre plis : un produit présent dans un seul pli
n'est pas évaluable — il n'y a rien à moyenner, rien à comparer, et trois plis sur
quatre produiraient un MASE au dénominateur nul (le repli `deviance_poisson` de
`config.yaml → metriques` s'appliquerait, mais sur une série intégralement nulle
il ne mesure rien non plus).

Seuls **neuf produits** (Extourne, Annulation, Retour Cash Express, Alim.
Détaillant ×2, Retrait Détaillant ×2, Floussy Tier, Paiement Commerçant emission
Confrère) sont présents dans les quatre plis. Après déduplication des paires
miroir, cela fait **sept séries distinctes**.

---

## 7. Détection des produits batch

Un produit à peu de créneaux actifs n'est pas automatiquement un batch : la
consigne demande de vérifier la **régularité** de l'événement. Mesure de la
régularité du créneau de pic (part des jours actifs dont le pic tombe sur le même
slot) :

| Produit | Slot de pic dominant | Régularité | Top 3 slots |
|---|---|---:|---:|
| **Extourne** | **25 (06h00)** | **39,6 %** | **57,3 %** |
| Annulation cash express | 66 (16h15) | 3,7 % | 9,5 % |
| Paiement Vignette | 41 (10h00) | 6,1 % | 15,9 % |
| Retour Cash Express | 1 (00h00) | 5,5 % | 11,6 % |
| Alimentation Détaillant émission | 60 (14h45) | 6,2 % | 16,2 % |
| Alimentation carte Floussy Tier | 55 (13h30) | 5,5 % | 16,4 % |
| Paiement Commerçant emission Confrère | 81 (20h00) | 4,4 % | 13,2 % |
| Retrait Détaillant émission | 59 (14h30) | 5,9 % | 17,6 % |

**Un seul candidat batch : Extourne.** Le seuil du projet
(`eda.regimes.regularite_pic_batch: 0.50`) n'est pas franchi (39,6 %), mais aucun
autre produit n'en approche : tous les autres sont entre 3,7 % et 6,2 %, c'est-à-dire
au niveau du hasard. Le détail confirme la nature mixte d'Extourne :

- le slot 25 (06h00) est actif **113 jours sur 502**, soit **50,2 % des jours actifs**,
  et porte 17,9 % du volume ;
- il est présent **tous les mois** de 2025-02 à 2026-05 (3 à 15 jours par mois) :
  c'est un traitement programmé récurrent, pas un accident ;
- **hors slot 25**, il reste 2 085 transactions sur 164 jours actifs — donc une
  composante non-batch substantielle coexiste avec le batch.

Extourne est aussi le produit le plus concentré du lot : **top 10 créneaux = 35,7 %**
du volume, ratio variance/moyenne = **54,6** (contre ~1 pour tous les autres,
c'est-à-dire une Poisson pure). Ses dix plus gros jours portent 55,8 % du volume,
et ces jours ne suivent **aucun motif calendaire** (7 nov. ven., 17 juin mar.,
17 fév. mar., 4 janv. sam., 26 fév. jeu. …) — ni jour du mois, ni jour de semaine.
C'est un produit à double régime : un batch quotidien à 06h00 superposé à des
événements exceptionnels imprévisibles.

Pour tous les autres produits, la faible densité est de la **rareté**, pas du
batch. Le garde-fou `volume_journalier_min_pour_classer: 5` de la configuration
le dit déjà : sous ce volume, un produit a mécaniquement tout son volume sur un
créneau unique et le mode de journalisation n'est pas observable. 21 produits sur
23 sont sous ce seuil.

---

## 8. Détection des produits naissants

Mesure : retard de la première transaction, et comparaison des trois tiers de
l'historique (T1/T2/T3 = 167/167/168 jours).

**Naissances franches** (rien pendant plus de 450 jours, puis apparition) :

| Produit | Première activité | Retard | Activité T1 | T2 | T3 |
|---|---|---:|---:|---:|---:|
| CTM | 2026-04-29 | 483 j | 0 | 0 | 9 |
| MINTROUTE | 2026-04-29 | 483 j | 0 | 0 | 7 |
| CASH IN EMISSION | 2026-04-02 | 456 j | 0 | 0 | 7 |
| CASH IN RECEPTION | 2026-04-02 | 456 j | 0 | 0 | 6 |

Ces quatre produits sont **réellement naissants** — mais avec 6 à 9 transactions
au total, sur 2 à 5 jours actifs, dans un seul pli. La naissance est certaine ; il
n'y a rien à en tirer statistiquement. Ils ne relèvent pas d'une « analyse de
changement de régime » comme FLOUSSY : il n'y a pas deux régimes à comparer, il y
a un régime nul et une poignée d'observations.

**Croissances progressives** (produits présents depuis le début dont l'activité
monte) :

| Produit | T1 | T2 | T3 | Facteur T3/T1 |
|---|---:|---:|---:|---:|
| Alimentation carte Floussy Tier | 4 | 14 | 85 | **× 21** |
| Alimentation Détaillant émission / réception | 41 | 95 | 125 | × 3,0 |
| Retrait Détaillant émission / réception | 17 | 30 | 87 | × 5,1 |
| Retour Cash Express | 46 | 98 | 150 | × 3,3 |
| Paiement Commerçant emission Confrère | 32 | 7 | 103 | irrégulier |

*Alimentation carte Floussy Tier* est le cas le plus net : quasi nul jusqu'en
2025-10, puis 15/22/22/12/9 par mois de 2026-01 à 2026-05. Son ACF journalière
montre d'ailleurs la seule structure hebdomadaire du lot (lag 7 = +0,253, lag 14 =
+0,316). C'est un candidat **naissant** au sens de FLOUSSY, à réserver pour une
analyse dédiée — sans conclure d'avance à une fenêtre récente.

Les trois autres sont en **croissance régulière**, pas en naissance : ils existent
depuis janvier 2025 et leur volume double ou triple. *Paiement Commerçant emission
Confrère* est différent : 32 transactions en janvier 2025, **zéro de février à
octobre**, puis reprise. C'est une interruption suivie d'une reprise, pas une
croissance — comportement à part.

---

## 9. Détection des produits éteints

Silence en fin de développement (référence : 2026-05-17 ; seuil du projet
`cycle_de_vie.fenetre_extinction_jours: 60`) :

| Produit | Première | Dernière | Silence final |
|---|---|---|---:|
| Commerçant to commerçant emission | 2025-04-22 | 2025-11-20 | **178 j** |
| Commerçant to commerçant réception | 2025-04-22 | 2025-11-20 | **178 j** |
| Transfert Wafacash | 2025-01-04 | 2025-12-16 | **152 j** |
| Réception de Regul | 2025-04-04 | 2025-12-23 | **145 j** |
| Alim. Détaillant émission Tiers | 2025-05-07 | 2026-04-15 | 32 j |
| Alim. Détaillant réception Tiers | 2025-05-07 | 2026-04-15 | 32 j |
| CASH IN EMISSION / RECEPTION | 2026-04-02 | 2026-04-13 | 34 j |

**Quatre produits dépassent le seuil de 60 jours** (deux après déduplication de la
paire C2C : trois séries distinctes). Aucune reprise n'est observée sur la période
de développement pour aucun des quatre — c'est signalé comme le demande l'étape 8,
et non converti en règle « éteint → 0 ».

Mais la mise en garde de l'étape 8 doit être retournée ici : ces produits n'ont
jamais eu d'**activité historique significative**. Transfert Wafacash = 14
transactions, Réception de Regul = 6, C2C = 3. Une extinction ne se distingue pas
statistiquement d'une série de tirages rares qui, par hasard, n'a rien produit
depuis cinq mois. **On ne peut pas conclure à l'extinction**, on peut seulement
constater qu'il n'y a rien à modéliser dans les deux cas.

Les paires *Tiers* et *CASH IN* sont sous le seuil de 60 jours : elles ne sont pas
déclarées éteintes.

---

## 10. Produits très rares — données insuffisantes pour une évaluation ML fiable

Catégorie explicite demandée par l'étape 7. Critères cumulés : volume total < 40,
**et** moins de 4 plis actifs.

| Produit | Transactions | Jours actifs | Plis actifs |
|---|---:|---:|:---:|
| Paiement commerçant réception Confrère | 35 | 32 | 3 |
| Alimentation Détaillant émission Tiers | 17 | 15 | 1 |
| Alimentation Détaillant réception Tiers | 16 | 14 | 1 |
| Transfert Wafacash | 14 | 14 | 1 |
| CTM | 9 | 5 | 1 |
| CASH IN EMISSION | 7 | 3 | 1 |
| MINTROUTE | 7 | 4 | 1 |
| CASH IN RECEPTION | 6 | 2 | 1 |
| Réception de Regul | 6 | 5 | 1 |
| Commerçant to commerçant emission | 3 | 3 | 1 |
| Commerçant to commerçant réception | 3 | 3 | 1 |
| Micro Paiement - C2C Réc | **0** | 0 | 0 |
| Micro Paiement - C2C Emission | **0** | 0 | 0 |

**Treize produits** — soit 57 % des restants — pour **123 transactions cumulées**.

Le piège signalé dans la consigne s'applique intégralement ici. Sur *CASH IN
RECEPTION*, un prédicteur constant à zéro obtient un MAE de 0,000125 par créneau,
soit une performance apparemment excellente. Elle ne mesure rien : le dénominateur
du MASE est nul (le seuil `seuil_denominateur_instable: 0.10` de la configuration
est franchi de plusieurs ordres de grandeur), et le repli sur la déviance de
Poisson ne sauve rien puisque la série est vide dans trois plis sur quatre.
**Aucune métrique du projet n'est définissable sur ces produits.** Ce n'est pas
une question de choix de modèle — c'est une absence d'observable.

---

## 11. Analyse de la structure temporelle

⚠️ **Point de méthode.** Dans le panel, `date` est une date **sans heure** et
l'heure vit dans `slot` (1-96). Toute analyse temporelle doit reconstruire
l'horodatage `date + (slot-1)×15 min` avant de trier. Les chiffres ci-dessous sont
calculés sur l'axe reconstruit.

### Structure 15 min

| Produit | lag 1 | lag 4 | lag 96 | lag 672 |
|---|---:|---:|---:|---:|
| Extourne | +0,259 | +0,007 | +0,006 | +0,004 |
| Paiement Commerçant emission Confrère | +0,215 | +0,002 | +0,011 | −0,001 |
| Alimentation Détaillant émission | +0,209 | +0,053 | +0,017 | +0,008 |
| Paiement Vignette | +0,085 | +0,094 | +0,101 | +0,049 |
| Annulation cash express | +0,076 | +0,049 | +0,032 | +0,028 |
| Alimentation carte Floussy Tier | +0,036 | +0,017 | +0,007 | +0,008 |
| Retrait Détaillant émission | +0,030 | +0,017 | +0,004 | −0,002 |
| Retour Cash Express | +0,004 | +0,007 | +0,007 | −0,006 |

Le lag 96 (jour) et le lag 672 (semaine) — les deux décalages qui portent la
saisonnalité dans le jeu de variables 15 min du projet — sont **nuls partout**
(|ρ| ≤ 0,10). Le lag 1 non nul d'Extourne et d'Alimentation Détaillant traduit
seulement le regroupement de quelques transactions dans des créneaux adjacents,
pas une dynamique. **Il n'y a aucune structure exploitable à 15 minutes.**

### Structure horaire

| Produit | lag 1 | lag 24 | lag 168 |
|---|---:|---:|---:|
| Paiement Vignette | +0,272 | **+0,302** | +0,171 |
| Annulation cash express | +0,216 | +0,105 | +0,104 |
| Alimentation Détaillant émission | +0,220 | +0,046 | +0,043 |
| Retrait Détaillant émission | +0,119 | +0,015 | +0,015 |
| Extourne | +0,089 | +0,007 | +0,007 |
| Alimentation carte Floussy Tier | +0,057 | +0,001 | +0,011 |
| Retour Cash Express | +0,012 | +0,021 | −0,007 |
| Paiement Commerçant emission Confrère | +0,017 | +0,011 | +0,005 |

Le passage à l'heure ne fait pas apparaître de structure : seule *Paiement
Vignette* montre un lag 24 notable, et il s'explique par autre chose (§ ci-dessous).
La densité horaire reste sous 11 % partout. **La maille horaire n'ouvre rien.**

Le profil horaire existe néanmoins et n'est pas plat — l'activité se concentre sur
les heures ouvrées (73 % à 85 % du volume entre 08h et 18h pour Extourne, Vignette,
Alim. et Retrait Détaillant), avec un pic vers 14h-17h. C'est une information
réelle, mais elle décrit **quand** une transaction tombe si elle tombe, pas
**combien** il y en aura.

### Structure journalière

| Produit | lag 1 | lag 7 | lag 14 | lag 28 |
|---|---:|---:|---:|---:|
| **Paiement Vignette** | **+0,680** | **+0,477** | +0,231 | +0,021 |
| Annulation cash express | +0,353 | +0,289 | +0,141 | +0,226 |
| Paiement Commerçant emission Confrère | +0,241 | +0,099 | +0,079 | +0,019 |
| **Alimentation carte Floussy Tier** | +0,160 | **+0,253** | **+0,316** | +0,077 |
| Alimentation Détaillant émission | +0,121 | +0,075 | +0,031 | +0,039 |
| Retrait Détaillant émission | +0,110 | +0,015 | +0,077 | +0,143 |
| Retour Cash Express | +0,093 | +0,030 | +0,083 | +0,117 |
| Extourne | +0,048 | +0,048 | +0,062 | −0,006 |

**C'est à la maille jour, et seulement là, qu'une structure apparaît** — et
uniquement pour trois produits : Paiement Vignette (forte, mais voir ci-dessous),
Annulation cash express (modérée, avec une saisonnalité hebdomadaire réelle à
lag 7 et lag 28), Floussy Tier (hebdomadaire et bi-hebdomadaire).

Extourne est remarquable par son absence de structure **à toutes les mailles** :
lag 1 = +0,048, lag 7 = +0,048 au jour. Le produit qui a le plus de volume est
celui qui a le moins de mémoire — cohérent avec un batch technique plus des chocs.

**Le cas Paiement Vignette est un piège de saisonnalité annuelle.** Son ACF
journalière (lag 1 = +0,68) est de loin la plus forte du lot. L'explication n'est
pas une dynamique quotidienne :

| Mois | 25-01 | 25-02→11 | 25-12 | 26-01 | 26-02 | 26-03 | 26-04 | 26-05 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Volume | 63 | 6 (cumul 10 mois) | 12 | **217** | 12 | 3 | 5 | 7 |

**86,2 % du volume tombe en janvier** — c'est la campagne annuelle de la vignette
automobile marocaine. La forte autocorrélation mesure la persistance d'un unique
bloc de quatre semaines, pas une structure reproductible. Avec **deux occurrences
seulement** (janvier 2025 et janvier 2026), il n'y a pas de quoi apprendre une
saisonnalité annuelle, et le pli 1 est vide. C'est un produit **calendaire**, pas
un produit à série temporelle.

---

## 12. Groupes proposés

Les groupes sortent des mesures, pas des exemples de la consigne — ils n'y
correspondent d'ailleurs qu'en partie. Les paires miroir sont fusionnées : une
paire identique au créneau près = **une seule analyse**.

### Groupe A — Batch technique + chocs exceptionnels (1 produit)

**Extourne** — 2 539 transactions (40 % du lot), 4 plis actifs.

Seul produit du lot avec un régime de journalisation identifiable : batch à 06h00
sur 50 % des jours actifs, présent tous les mois. Aucune structure temporelle à
aucune maille (ACF ≈ 0 partout), variance/moyenne = 54,6 contre ~1 partout
ailleurs, 55,8 % du volume sur 10 jours sans motif calendaire. Deux composantes
distinctes qui ne se modélisent pas ensemble.

### Groupe B — Quotidien faible avec structure hebdomadaire (1 produit)

**Annulation cash express** — 1 620 transactions, 81,7 % de jours actifs, 4 plis.

Le seul produit du lot qui franchit un seuil de prévisibilité du projet (jours
actifs). Structure journalière réelle et cohérente : lag 1 = +0,35, lag 7 = +0,29,
lag 28 = +0,23. Var/moy = 1,24, proche d'une Poisson. Profil hebdomadaire plat
(11,9 % à 15,9 %) — pas d'effet week-end. C'est le seul produit du lot qui
ressemble à une série temporelle ordinaire, simplement de faible intensité.

### Groupe C — Intermittents en croissance, structure faible (3 séries, 5 produits)

- **Retour Cash Express** (294 tx, 39,6 % jours actifs, 4 plis)
- **Alimentation Détaillant émission ≡ réception** (261 tx, 25,9 %, 4 plis) — miroir exact
- **Retrait Détaillant émission ≡ réception** (134 tx, 16,9 %, 4 plis) — miroir exact

Problème commun : présents dans les 4 plis, volume croissant (× 3 à × 5 entre T1 et
T3), mais structure temporelle quasi nulle à toutes les mailles (meilleur lag
journalier ≈ +0,12) et 1,4 à 1,8 créneau actif par jour actif. Var/moy ≈ 1,1-1,3 :
bruit de Poisson quasi pur. Même diagnostic, même dilemme — assez d'observations
pour évaluer, pas assez de signal pour espérer battre une constante.

### Groupe D — Naissant à trajectoire nette (1 produit)

**Alimentation carte Floussy Tier** — 103 tx, 4 plis actifs.

Séparé du groupe C malgré un volume comparable, pour deux raisons mesurées : une
croissance bien plus violente (× 21 entre T1 et T3, quasi nul avant 2025-10) et la
seule signature hebdomadaire nette du lot (lag 7 = +0,25, lag 14 = +0,32). Sa
répartition par pli le confirme (7 / 14 / 45 / 26). C'est le cas FLOUSSY, en plus
petit : le problème est le choix de la fenêtre d'historique, pas le choix du modèle.

### Groupe E — Calendaire annuel (1 produit)

**Paiement Vignette** — 325 tx, 3 plis actifs (pli 1 vide).

86,2 % du volume en janvier, deux campagnes observées. Le problème n'est ni la
sparsité ni le modèle : c'est qu'un événement annuel observé deux fois ne
s'apprend pas par validation croisée sur quatre plis de 56 jours. Produit seul
dans son groupe — aucun autre ne présente cette concentration.

### Groupe F — Intermittent à éclipses (1 produit)

**Paiement Commerçant emission Confrère** — 142 tx, 4 plis actifs.

32 transactions en janvier 2025, **zéro de février à octobre 2025** (9 mois), puis
reprise durable. Ni croissance (groupe C), ni naissance (groupe D), ni extinction :
une interruption longue suivie d'une reprise. Son pseudo-miroir *Paiement
commerçant réception Confrère* n'est **pas** dans ce groupe — corrélation 0,017,
volume 35, 3 plis : il part au groupe G. Le nom trompe, les données non.

### Groupe G — Données insuffisantes pour une évaluation ML fiable (13 produits)

Paiement commerçant réception Confrère (35), Alim. Détaillant émission Tiers (17),
Alim. Détaillant réception Tiers (16), Transfert Wafacash (14), CTM (9), CASH IN
EMISSION (7), MINTROUTE (7), CASH IN RECEPTION (6), Réception de Regul (6),
Commerçant to commerçant emission (3), Commerçant to commerçant réception (3),
Micro Paiement - C2C Réc (**0**), Micro Paiement - C2C Emission (**0**).

Problème commun : 0 à 35 transactions, 1 pli actif au plus (3 pour un seul
d'entre eux), aucune métrique du projet définissable. Sous-catégories descriptives
pour mémoire — naissants (CTM, MINTROUTE, CASH IN ×2), sans activité récente
(C2C ×2, Transfert Wafacash, Réception de Regul), vides (Micro Paiement - C2C ×2) —
mais elles n'appellent **pas** de traitements différents : dans tous les cas le
constat est l'absence d'observable.

---

## 13. Maille candidate — par produit

Réponse explicite à l'étape 14 : la maille jour provisoire est-elle justifiée ?

| Produit | Maille candidate | Pourquoi |
|---|---|---|
| Extourne | **aucune actuellement justifiable** | ACF nulle à 15 min, heure et jour. Le batch 06h00 relève d'une règle calendaire, les chocs sont imprévisibles. La maille n'est pas le sujet. |
| Annulation cash express | **jour** (confirmée) | 81,7 % de jours actifs, lag 1 = +0,35 / lag 7 = +0,29 au jour, contre ~0 à 15 min et à l'heure. Seul produit où le jour est un vrai choix, pas un défaut. |
| Retour Cash Express | **jour** (provisoire justifiée) | 0,59 % de créneaux 15 min contre 39,6 % de jours actifs. Le jour est la seule maille observable, même si le signal y reste faible. |
| Alim. Détaillant émission ≡ réception | **jour** (provisoire justifiée) | idem : 0,48 % / 1,65 % / 25,9 %. Croissance nette, structure faible. |
| Retrait Détaillant émission ≡ réception | **jour** (provisoire justifiée) | idem : 0,26 % / 0,97 % / 16,9 %. |
| Alimentation carte Floussy Tier | **jour** (à confirmer après analyse de fenêtre) | seule structure hebdomadaire du lot, visible **uniquement** au jour. La maille dépend de la fenêtre retenue. |
| Paiement Vignette | **jour, voire semaine/mois** | 16,3 % de jours actifs mais 86 % en janvier. Une maille plus grossière que le jour est à envisager pour un produit dont l'unité naturelle est la campagne. |
| Paiement Commerçant emission Confrère | **jour** (provisoire justifiée) | 13,5 % de jours actifs, ACF journalière +0,24. À évaluer sur la période post-reprise. |
| Les 13 produits du groupe G | **aucune maille actuellement justifiable** | pas de maille en cause : 0 à 35 transactions et ≤ 1 pli actif. Aucun raffinement de maille ne crée de l'observable. |

**Bilan de l'étape 14 :** l'affectation provisoire à la maille jour est
**justifiée pour 8 produits sur 23** (6 séries distinctes), **non pertinente pour
Extourne** (le problème est le régime, pas la maille) et **sans objet pour les 13
produits du groupe G**. Aucun produit ne justifie de remonter à 15 min ou à l'heure.

---

## 14. Tableau de synthèse par produit

| Produit | Volume | Jours actifs | % actifs | Densité 15m | Folds actifs | Type | Groupe | Maille candidate | Prochaine étape |
|---|---:|---:|---:|---:|:---:|---|:---:|---|---|
| Extourne | 2 539 | 225 | 44,8 % | 1,131 % | 4 | D + J | A | aucune justifiable | analyser calendrier batch 06h00 |
| Annulation cash express | 1 620 | 410 | 81,7 % | 2,986 % | 4 | B + G/H | B | jour | tester jour vs baselines |
| Paiement Vignette | 325 | 82 | 16,3 % | 0,569 % | 3 | D + C | E | jour / campagne | analyser calendrier annuel |
| Retour Cash Express | 294 | 199 | 39,6 % | 0,589 % | 4 | B + H | C | jour | tester jour vs baselines |
| Alimentation Détaillant émission | 261 | 130 | 25,9 % | 0,483 % | 4 | B + H | C | jour | tester jour (série fusionnée) |
| Alimentation Détaillant réception | 261 | 130 | 25,9 % | 0,483 % | 4 | miroir exact | C | jour | — (doublon) |
| Paiement Commerçant emission Confrère | 142 | 68 | 13,5 % | 0,210 % | 4 | B + J | F | jour | analyser l'éclipse fév.–oct. 2025 |
| Retrait Détaillant réception | 134 | 85 | 16,9 % | 0,257 % | 4 | B + H | C | jour | tester jour (série fusionnée) |
| Retrait Détaillant émission | 134 | 85 | 16,9 % | 0,257 % | 4 | miroir exact | C | jour | — (doublon) |
| Alimentation carte Floussy Tier | 103 | 73 | 14,5 % | 0,212 % | 4 | E + H | D | jour | analyser changement de régime |
| Paiement commerçant réception Confrère | 35 | 32 | 6,4 % | 0,071 % | 3 | C | G | aucune | statuer sur l'évaluabilité |
| Alim. Détaillant émission Tiers | 17 | 15 | 3,0 % | 0,033 % | 1 | C | G | aucune | statuer sur l'évaluabilité |
| Alim. Détaillant réception Tiers | 16 | 14 | 2,8 % | 0,031 % | 1 | C | G | aucune | statuer sur l'évaluabilité |
| Transfert Wafacash | 14 | 14 | 2,8 % | 0,029 % | 1 | C + F? | G | aucune | statuer sur l'évaluabilité |
| CTM | 9 | 5 | 1,0 % | 0,019 % | 1 | C + E | G | aucune | statuer sur l'évaluabilité |
| CASH IN EMISSION | 7 | 3 | 0,6 % | 0,010 % | 1 | C + E | G | aucune | statuer sur l'évaluabilité |
| MINTROUTE | 7 | 4 | 0,8 % | 0,012 % | 1 | C + E | G | aucune | statuer sur l'évaluabilité |
| CASH IN RECEPTION | 6 | 2 | 0,4 % | 0,008 % | 1 | C + E | G | aucune | statuer sur l'évaluabilité |
| Réception de Regul | 6 | 5 | 1,0 % | 0,010 % | 1 | C + F? | G | aucune | statuer sur l'évaluabilité |
| Commerçant to commerçant emission | 3 | 3 | 0,6 % | 0,006 % | 1 | C + F? | G | aucune | statuer sur l'évaluabilité |
| Commerçant to commerçant réception | 3 | 3 | 0,6 % | 0,006 % | 1 | miroir exact | G | aucune | — (doublon) |
| Micro Paiement - C2C Réc | **0** | 0 | 0 % | 0 % | **0** | vide | G | aucune | constat d'absence de données |
| Micro Paiement - C2C Emission | **0** | 0 | 0 % | 0 % | **0** | vide | G | aucune | constat d'absence de données |

Codes de type : A actif · B intermittent · C très sparse · D batch · E naissant ·
F éteint · G stable · H en croissance · I en décroissance · J autre.
« F? » = silence > 60 j mais volume historique trop faible pour conclure à une extinction.

---

## 15. Tableau de synthèse par groupe

| Groupe | Produits | Problème commun | Maille candidate | Analyse à faire |
|---|---|---|---|---|
| **A** | Extourne | Batch technique 06h00 (39,6 % de régularité) superposé à des chocs sans motif calendaire ; ACF nulle à toutes les mailles ; var/moy = 55 | aucune justifiable en l'état | Séparer les deux composantes : caractériser le batch 06h00 comme règle calendaire, mesurer ce qui reste hors slot 25 |
| **B** | Annulation cash express | Faible intensité mais quotidien et régulier ; seule vraie structure journalière du lot | **jour** | Tester la maille jour contre les 5 baselines du protocole |
| **C** | Retour Cash Express · Alim. Détaillant (≡) · Retrait Détaillant (≡) | Intermittents, 4 plis actifs, en croissance × 3 à × 5, mais structure ≈ 0 à toutes les mailles et var/moy ≈ 1 (Poisson pure) | **jour** | Vérifier d'abord qu'un modèle peut battre `moyenne_mobile_4s` ; sinon acter qu'aucun ML n'est justifié |
| **D** | Alimentation carte Floussy Tier | Croissance × 21, activité quasi nulle avant 2025-10, seule signature hebdomadaire nette du lot | **jour**, fenêtre à déterminer | Analyser le changement de régime (méthode FLOUSSY, sans présumer de la fenêtre récente) |
| **E** | Paiement Vignette | Campagne annuelle : 86 % du volume en janvier, 2 occurrences observées, pli 1 vide | **jour ou campagne** | Analyser le calendrier annuel ; statuer sur l'évaluabilité avec 2 occurrences |
| **F** | Paiement Commerçant emission Confrère | Éclipse de 9 mois (fév.–oct. 2025) suivie d'une reprise durable | **jour** | Caractériser l'éclipse : incident, arrêt commercial ou artefact ? Décider de la période d'entraînement |
| **G** | 13 produits (dont 2 vides et 1 paire miroir) | 0 à 35 transactions ; ≤ 1 pli actif pour 10 d'entre eux ; aucune métrique du projet définissable | aucune | Établir formellement l'impossibilité d'évaluation et proposer une règle de gestion non-ML |

---

## 16. Produits nécessitant une analyse individuelle

Cinq produits ne se regroupent avec aucun autre, chacun pour une raison mesurée
(l'étape 13 autorise explicitement 1 produit = 1 groupe) :

1. **Extourne** — seul produit à régime batch identifiable, et seul à var/moy ≫ 1.
2. **Annulation cash express** — seul à franchir un seuil de prévisibilité du projet.
3. **Alimentation carte Floussy Tier** — seule croissance × 21 et seule structure hebdomadaire.
4. **Paiement Vignette** — seule concentration calendaire annuelle.
5. **Paiement Commerçant emission Confrère** — seule éclipse longue suivie de reprise.

À signaler également, hors typologie : **les trois paires miroir strictement
identiques** (Alim. Détaillant, Retrait Détaillant, C2C) devraient être traitées
comme une série unique. Le point mérite d'être porté à l'encadrant : il s'agit
probablement d'une double journalisation de la même transaction, ce qui a des
conséquences au-delà de cette session (comptage du volume total, effectifs annoncés).

---

## 17. Conclusion

| # | Question | Réponse |
|---|---|---|
| 1 | Combien restent réellement évaluables avec un protocole ML ? | **9 produits, soit 7 séries distinctes** après fusion des miroirs (Extourne, Annulation, Retour Cash Express, Alim. Détaillant ≡, Retrait Détaillant ≡, Floussy Tier, Paiement Commerçant emission Confrère). « Évaluable » = présent dans les 4 plis, pas « prévisible ». |
| 2 | Combien sont trop rares pour une évaluation fiable ? | **13** (57 % du lot), dont **2 totalement vides** et 10 présents dans un seul pli. |
| 3 | Combien semblent batch ? | **1** — Extourne, seul à dépasser le hasard sur la régularité du pic (39,6 % contre 3,7-6,2 % ailleurs). |
| 4 | Combien semblent naissants ? | **5** : 4 naissances franches mais vides (CTM, MINTROUTE, CASH IN ×2, retard > 450 j) et **1 exploitable**, Floussy Tier (× 21). Trois autres sont en croissance régulière, pas naissants. |
| 5 | Combien semblent éteints ? | **4 produits / 3 séries** au-delà du seuil de 60 j (C2C ×2 : 178 j, Transfert Wafacash : 152 j, Réception de Regul : 145 j) — **sans reprise observée**, mais avec un historique (3 à 14 tx) trop faible pour distinguer extinction et rareté. |
| 6 | Combien testables à 15 min ? | **0.** Aucun produit n'approche le seuil de 20 % de créneaux non nuls ; le maximum est 2,99 %. Les lags 96 et 672 sont nuls partout. |
| 7 | Combien à 1 h ? | **0.** Le passage à l'heure n'ouvre aucune structure (densité ≤ 10,4 %, lag 24 ≤ 0,30 et seulement par artefact calendaire). |
| 8 | Combien à la maille jour ? | **8 produits / 6 séries** — dont **1 seul** où le jour est un vrai choix (Annulation cash express) et 5 où il est le moins mauvais faute d'alternative. |
| 9 | Quels produits nécessitent une analyse spécifique ? | Extourne, Annulation cash express, Floussy Tier, Paiement Vignette, Paiement Commerçant emission Confrère (§16). |
| 10 | Quels groupes traiter ensemble ? | **C** (3 séries, même diagnostic : intermittent + croissant + sans structure) et **G** (13 produits, même constat d'inévaluabilité). Les groupes A, B, D, E, F sont mono-produit par nécessité. |

**Le résultat structurant de cette session :** sur 23 produits restants, 13 n'ont
pas assez de données pour qu'une évaluation ML signifie quoi que ce soit, 3 sont
des doublons stricts d'autres produits, et **aucun** ne justifie de remonter au-delà
de la maille jour. Le travail utile porte sur **7 séries distinctes**, dont 5
demandent chacune une analyse sur mesure. L'affectation provisoire à la maille
jour est confirmée là où elle a un sens, et révélée sans objet là où le problème
n'est pas la maille mais l'absence d'observations.

---

## 18. Feuille de route par ordre de priorité

**Priorité 1 — Groupe G : purger le périmètre (rapide, débloque tout le reste).**
Statuer formellement sur les 13 produits inévaluables. Il ne s'agit pas de les
supprimer — décision réservée à l'encadrant — mais d'établir qu'aucune métrique du
projet n'y est définissable et de proposer une règle de gestion non-ML. Sans cela,
ces 13 produits continueront de polluer chaque moyenne publiée. **À traiter en
premier parce que c'est le moins coûteux et que cela réduit le lot de 57 %.**

**Priorité 2 — Groupes B et C : la seule vraie question ML du lot.**
Quatre séries présentes dans les 4 plis (Annulation cash express, Retour Cash
Express, Alim. Détaillant ≡, Retrait Détaillant ≡). Question unique et commune :
un modèle bat-il `moyenne_mobile_4s` à la maille jour ? Si la réponse est non — ce
que la structure mesurée rend probable pour le groupe C — la conclusion est claire
et se prend une fois pour les trois séries. **À traiter ensemble, c'est le
principal gain de mutualisation de ce triage.**

**Priorité 3 — Groupe A : Extourne.**
Le plus gros volume du lot et le plus atypique. Séparer le batch 06h00 (règle
calendaire) de ce qui reste, et mesurer ce qui subsiste hors slot 25 (2 085 tx,
164 jours actifs). Analyse à faire avant toute tentative de modélisation.

**Priorité 4 — Groupe D : Alimentation carte Floussy Tier.**
Méthode déjà rodée sur FLOUSSY Propre, donc peu coûteuse à rejouer. Analyser le
changement de régime sans présumer de la fenêtre récente.

**Priorité 5 — Groupes E et F : Paiement Vignette et Paiement Commerçant emission
Confrère.**
Deux analyses calendaires indépendantes, sans dépendance sur le reste. À traiter en
dernier : leur volume est faible et leur résolution n'engage aucune décision
transverse.

---

## Annexe — Reproductibilité

Toutes les mesures proviennent de `data/processed/panel_15min.parquet` restreint au
développement par `src.models.data_preparation.decouper_developpement()`, avec les
plis de `generer_plis()`. Aucun paramètre du projet n'a été redéfini localement.
`charger_test()` n'a **pas** été appelé.

Deux pièges rencontrés, à retenir pour les analyses suivantes :

1. Dans le panel, `date` est une date **sans heure** ; l'heure est dans `slot`
   (1-96). Une ACF calculée après un simple `sort_values("date")` mélange les
   créneaux et donne des résultats faux. Reconstruire
   `date + (slot-1)×15 min` avant tout tri ou `resample`.
2. Ne jamais nommer un script d'analyse `struct.py` : la collision avec le module
   `struct` de la bibliothèque standard casse l'import de `pandas`.
