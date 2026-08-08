# Fiche technique de qualite — fichier source MyWafacash

Genere par `python -m src.data.qualite_source` (plan de travail 1.3).
Document DESCRIPTIF : rien n'est corrige ni supprime ici.

## 1. Identification du fichier

| Propriete | Valeur |
|---|---|
| Chemin | `data/raw/MyWafacash.csv` |
| Taille | 801.3 Mo |
| Separateur | `;` |
| Encodage | `utf-8-sig` |
| Format de date constate | `%Y-%m-%d %H:%M:%S` |
| Taille de bloc (chunksize) | 500 000 |

En-tete reel du fichier :

```
MN_ref_op;MN_date_op;MN_id_carte;Libelle_service_B3G;MN_montant_source_M
```

Premieres lignes de donnees :

```
WFCMAR202607273593440681;2026-07-27 23:59:34;WF23073154539269042;mobile to mobile emission;30.0
WFCMAR202607273593444254;2026-07-27 23:59:34;WF26204115139824427;mobile to mobile réception  ;30.0
WFCMAR202607273591418858;2026-07-27 23:59:14;WF26132141535959826;mobile to mobile emission;50.0
```

## 2. Volumetrie

| Mesure | Valeur |
|---|---|
| Lignes annoncees (CDC 4.1) | 8 884 029 |
| Lignes reellement lues | 8 884 029 |
| Ecart | +0 |

## 3. Bornes de dates

| Mesure | Valeur |
|---|---|
| Periode annoncee | 2025-01-01 -> 2026-07-27 |
| Horodatage minimum reel | 2025-01-01 00:01:00 |
| Horodatage maximum reel | 2026-07-27 23:59:34 |
| Lignes hors periode annoncee | 0 |
| Jours calendaires distincts avec au moins une transaction | 573 |
| Jours attendus sur la periode | 573 |

### 3.1 Jours calendaires sans aucune transaction (tous produits confondus)

**0 jour(s)** sur les 573 de la periode.

## 4. Valeurs manquantes par colonne

| Colonne | Manquants | Taux |
|---|---|---|
| `MN_ref_op` | 0 | 0.0000 % |
| `MN_date_op` | 0 | 0.0000 % |
| `MN_id_carte` | 0 | 0.0000 % |
| `Libelle_service_B3G` | 0 | 0.0000 % |
| `MN_montant_source_M` | 0 | 0.0000 % |

## 5. Doublons de reference d'operation

> Les doublons sont **comptes, jamais supprimes**. La regle metier arretee
> avec l'encadrant est « 1 ligne = 1 transaction » : les jambes emission et
> reception d'un meme transfert partagent legitimement la meme reference
> et constituent deux produits distincts (CDC 4.1).

| Mesure | Valeur |
|---|---|
| Valeurs distinctes de `MN_ref_op` | 8 883 629 |
| References apparaissant plus d'une fois | 400 |
| Lignes concernees par un doublon | 800 |
| Part des lignes concernees | 0.01 % |

## 6. Inventaire exhaustif des libelles de service

**46 libelles bruts distincts** (annonce au CDC : 46).

Libelles **bruts**, tels qu'ils figurent dans le fichier : les espaces de
bord sont rendus visibles par des delimiteurs `«` `»`.

| # | Libelle brut | Lignes | Part |
|---|---|---|---|
| 1 | «retrait» | 2 172 623 | 24.4554 % |
| 2 | «Virement reçu» | 2 163 265 | 24.3500 % |
| 3 | «mobile to mobile réception  » | 1 388 636 | 15.6307 % |
| 4 | «mobile to mobile emission» | 1 388 634 | 15.6307 % |
| 5 | «versement propre » | 1 038 369 | 11.6880 % |
| 6 | «payement binga» | 128 231 | 1.4434 % |
| 7 | «Paiment facture» | 126 935 | 1.4288 % |
| 8 | «CMI TO WALLET» | 101 145 | 1.1385 % |
| 9 | «mobile to mobile Réception Confrère» | 87 975 | 0.9903 % |
| 10 | «versement tiers» | 86 527 | 0.9740 % |
| 11 | «mobile to mobile emission Confrère» | 65 900 | 0.7418 % |
| 12 | «Micro Paiement - Paiement commerçant Emission» | 25 366 | 0.2855 % |
| 13 | «Micro Paiement - Paiement commerçant Réception» | 25 366 | 0.2855 % |
| 14 | «emission cash express» | 20 195 | 0.2273 % |
| 15 | «Virement émis vers AWB» | 11 694 | 0.1316 % |
| 16 | «Virement émis vers un confrère» | 11 225 | 0.1264 % |
| 17 | «resiliation» | 9 992 | 0.1125 % |
| 18 | «Alimentation carte Floussy Propre» | 7 439 | 0.0837 % |
| 19 | «distribution cash express » | 5 966 | 0.0672 % |
| 20 | «Paiement commerçant réception» | 3 928 | 0.0442 % |
| 21 | «Paiement Commerçant emission» | 3 928 | 0.0442 % |
| 22 | «Extourne » | 3 083 | 0.0347 % |
| 23 | «Prélèvement CNSS» | 2 369 | 0.0267 % |
| 24 | «Annulation cash express» | 1 789 | 0.0201 % |
| 25 | «Paiement Télecom» | 913 | 0.0103 % |
| 26 | «Alimentation Détaillant réception» | 387 | 0.0044 % |
| 27 | «Alimentation Détaillant émission» | 387 | 0.0044 % |
| 28 | «Retour Cash Express» | 339 | 0.0038 % |
| 29 | «Paiement Vignette» | 333 | 0.0037 % |
| 30 | «Paiement Commerçant emission Confrère» | 216 | 0.0024 % |
| 31 | «Retrait Détaillant réception» | 184 | 0.0021 % |
| 32 | «Retrait Détaillant émission» | 184 | 0.0021 % |
| 33 | «Alimentation carte Floussy Tier» | 147 | 0.0017 % |
| 34 | «MINTROUTE» | 84 | 0.0009 % |
| 35 | «Commerçant to commerçant réception» | 66 | 0.0007 % |
| 36 | «Commerçant to commerçant emission» | 66 | 0.0007 % |
| 37 | «Paiement commerçant réception Confrère» | 41 | 0.0005 % |
| 38 | «Transfert Wafacash» | 26 | 0.0003 % |
| 39 | «CTM» | 22 | 0.0002 % |
| 40 | «Alimentation Détaillant émission Tiers» | 17 | 0.0002 % |
| 41 | «Alimentation Détaillant réception Tiers» | 16 | 0.0002 % |
| 42 | «CASH IN EMISSION» | 7 | 0.0001 % |
| 43 | «CASH IN RECEPTION» | 6 | 0.0001 % |
| 44 | «Réception de Regul» | 6 | 0.0001 % |
| 45 | «Micro Paiement - Commerçant to commerçant Réc» | 1 | 0.0000 % |
| 46 | «Micro Paiement - Commerçant to commerçant Emission» | 1 | 0.0000 % |

### 6.1 Libelles ambigus (risque n 1 du CDC section 10)

Libelles qui ne different que par des espaces de bord, la casse, les
accents ou des espaces internes multiples. Sans nettoyage, chacun de ces
groupes creerait de **faux produits distincts**.

Aucun groupe ambigu detecte.

### 6.2 Libelles porteurs d'espaces de bord

Libelles dont la version brute differe de sa version `.strip()`, meme
lorsqu'aucune collision n'en resulte aujourd'hui. Le nettoyage reste
indispensable : une seule ligne future ecrite sans espace suffirait a
scinder le produit en deux.

| Libelle brut | Apres strip() | Lignes |
|---|---|---|
| «mobile to mobile réception  » | «mobile to mobile réception» | 1 388 636 |
| «versement propre » | «versement propre» | 1 038 369 |
| «distribution cash express » | «distribution cash express» | 5 966 |
| «Extourne » | «Extourne» | 3 083 |

## 7. Distribution horaire globale

Toutes transactions et tous produits confondus, sur l'integralite de la
periode. Le comptage detaille (date, heure) est exporte dans
`reports/comptage_date_heure.csv` ; il sert de matiere premiere a
l'analyse du changement d'heure marocain (`reports/changement_heure.md`).

| Heure | Transactions | Part | Histogramme |
|---|---|---|---|
| 00h | 114 327 | 1.29 % | #### |
| 01h | 85 047 | 0.96 % | ### |
| 02h | 51 950 | 0.58 % | ## |
| 03h | 30 476 | 0.34 % | # |
| 04h | 1 168 625 | 13.15 % | ######################################## |
| 05h | 235 624 | 2.65 % | ######## |
| 06h | 684 847 | 7.71 % | ####################### |
| 07h | 27 948 | 0.31 % | # |
| 08h | 86 432 | 0.97 % | ### |
| 09h | 318 778 | 3.59 % | ########### |
| 10h | 466 328 | 5.25 % | ################ |
| 11h | 629 359 | 7.08 % | ###################### |
| 12h | 547 713 | 6.17 % | ################### |
| 13h | 543 334 | 6.12 % | ################### |
| 14h | 500 307 | 5.63 % | ################# |
| 15h | 576 608 | 6.49 % | #################### |
| 16h | 594 855 | 6.70 % | #################### |
| 17h | 580 239 | 6.53 % | #################### |
| 18h | 547 899 | 6.17 % | ################### |
| 19h | 431 380 | 4.86 % | ############### |
| 20h | 244 857 | 2.76 % | ######## |
| 21h | 163 990 | 1.85 % | ###### |
| 22h | 137 053 | 1.54 % | ##### |
| 23h | 116 053 | 1.31 % | #### |

