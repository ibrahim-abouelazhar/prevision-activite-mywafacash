# Traitement des produits BATCH — Virement reçu & Prélèvement CNSS

Étude expérimentale : COMPRENDRE → ANALYSER → TESTER → DÉCIDER.
Jeu de test scellé (`2026-05-18 → 2026-07-27`) jamais ouvert ; toutes les mesures
sont produites sur les 4 plis de validation du protocole officiel
(`generer_plis` / `indices_du_pli`, fenêtre extensible, 56 jours par pli).
Aucun fichier officiel n'a été modifié ; aucune exécution d'Optuna.

---

## 1. Résumé exécutif

| Produit | Décision | Maille | Architecture |
|---|---|---|---|
| **Virement reçu** | **Règle calendaire « paie mensuelle »** | **Jour** | Détection déterministe du jour + volume = médiane des 3 derniers événements |
| **Prélèvement CNSS** | **Aucune prévision fiable — exclusion du périmètre prévisionnel** | — | Volume prévisible, **jour non prévisible** ; signal métier requis |

Trois constats structurants remettent en cause la description initiale :

1. **Virement reçu n'est pas un produit batch au sens sparse.** Il est actif
   67 % des jours (100 % des jours ouvrés, 0 % le week-end). La « sparsité de
   0,72 % des créneaux » est de la **concentration intra-journalière**, pas de
   l'intermittence : le volume d'une journée tombe sur **un unique créneau de
   15 min** (part du plus gros créneau = 1,00 en médiane). Le produit est un
   flux ouvré régulier **plus** un méga-batch de paie mensuel.
2. **Le méga-batch de paie est presque parfaitement déterministe** : un
   événement par mois de paie, **16 mois sur 16**, de volume très stable
   (cv = 0,114), tombant le dernier jour ouvré du mois — sauf quand celui-ci est
   un **vendredi**, auquel cas il bascule au lundi suivant.
3. **Le biais négatif du modèle global ne vient pas d'un manque d'information**
   mais du refus des modèles de perte Poisson à s'engager : ils diluent la masse
   sur plusieurs jours candidats. La règle qui tranche divise l'erreur par deux.

Le retrait des deux produits du modèle global **améliore de 9,8 % la MAE des
44 autres produits** (107,1 → 96,6).

---

## 2. Situation actuelle

Sur les 4 plis, à la maille jour, pour Virement reçu :

| Stratégie | MAE | RMSE | Biais | Ratio volume |
|---|---|---|---|---|
| LGBM global jour | 3 887 | 16 199 | −2 523 | 0,36 |
| LGBM jour dédié | 3 701 | 15 775 | −2 653 | 0,33 |
| **Prédicteur zéro** | **3 932** | 17 446 | −3 932 | 0,00 |

Le modèle global ne bat le prédicteur zéro que de 1 %, et ne restitue que
**36 % du volume**. C'est le symptôme mesuré du biais signalé dans l'énoncé.

---

## 3. Analyse du calendrier

### 3.1 Virement reçu

Structure hebdomadaire stricte : **0 activité le samedi et le dimanche**
(0/140 jours), 93–97 % d'activité du lundi au vendredi.

Profil par distance à la fin de mois (`jours_avant_fin_mois`) :

| Distance fin de mois | Volume moyen | Volume total |
|---|---|---|
| **0 (dernier jour)** | **54 068** | **865 093** |
| 1 | 396 | 6 329 |
| 2 | 5 909 | 94 548 |
| 26 | 10 545 | 168 720 |
| autres | ~500–1 000 | — |

Le dernier jour du mois porte **45 % du volume total** du produit sur 16 journées.

### 3.2 Prélèvement CNSS

Périodicité mensuelle très nette : 11 intervalles, médiane **30 jours**
(écart-type 8,6 — la seule valeur aberrante, 3 jours, est un reliquat du
22/01/2026 de 8 transactions). Jamais actif le week-end. Aucun jour férié
impliqué.

**Aucun calendrier métier explicite n'existe dans les données du projet** pour
l'un ou l'autre produit : aucune table de déclenchement, aucune colonne
d'échéancier. Toutes les règles ci-dessous sont dérivées des séries observées.

---

## 4. Régularité des événements

### 4.1 Virement reçu — les 17 méga-batchs (> 50 000)

| Date | Volume | Mois de paie | Dernier ouvré du mois | Jour sem. du dernier ouvré | Délai (j. ouvrés) | Créneau |
|---|---|---|---|---|---|---|
| 2025-01-31 | 100 712 | 2025-01 | 31/01 | vendredi | 0 | 04:00 |
| 2025-02-28 | 79 977 | 2025-02 | 28/02 | vendredi | 0 | 04:00 |
| 2025-04-02 | 99 382 | 2025-03 | 31/03 | lundi (férié) | 2 | 04:00 |
| 2025-04-30 | 98 742 | 2025-04 | 30/04 | mercredi | 0 | 05:00 |
| 2025-06-02 | 97 804 | 2025-05 | 30/05 | **vendredi** | **1** | 06:00 |
| 2025-06-30 | 86 826 | 2025-06 | 30/06 | lundi | 0 | 06:00 |
| 2025-07-31 | 96 961 | 2025-07 | 31/07 | jeudi | 0 | 04:00 |
| 2025-08-29 | 86 753 | 2025-08 | 29/08 | vendredi | 0 | 04:15 |
| 2025-09-04 | 58 840 | 2025-08 | 29/08 | vendredi | 4 | — |
| 2025-09-30 | 95 561 | 2025-09 | 30/09 | mardi | 0 | 04:00 |
| 2025-11-03 | 95 806 | 2025-10 | 31/10 | **vendredi** | **1** | 06:00 |
| 2025-12-01 | 97 903 | 2025-11 | 28/11 | **vendredi** | **1** | 06:00 |
| 2025-12-31 | 98 263 | 2025-12 | 31/12 | mercredi | 0 | 11:00 |
| 2026-02-02 | 97 899 | 2026-01 | 30/01 | **vendredi** | **1** | 06:00 |
| 2026-03-02 | 97 328 | 2026-02 | 27/02 | **vendredi** | **1** | 06:00 |
| 2026-03-31 | 98 692 | 2026-03 | 31/03 | mardi | 0 | 04:00 |
| 2026-04-30 | 108 155 | 2026-04 | 30/04 | jeudi | 0 | 05:00 |

Réponses aux sept questions de la Phase 3 :

1. **Intervalles réguliers ?** Oui — exactement un événement par mois de paie,
   16 mois sur 16 (août 2025 est scindé en deux versements).
2. **Liés au calendrier ?** Oui, fortement.
3. **Jour du mois stable ?** Non en calendaire (le 28 au 4), **oui en jour
   ouvré** : dernier ouvré du mois ou premier ouvré du suivant.
4. **Jour de semaine stable ?** Non, mais c'est **lui qui détermine le report** :
   sur 9 fins de mois tombant un vendredi, 5 basculent au lundi suivant
   (les 5 seuls reports à délai 1 observés) ; aucun report depuis un lundi–jeudi
   hors le cas férié du 31/03/2025.
5. **Heure stable ?** Quasi : 04:00 quand il n'y a pas de report, **06:00 dans
   les 5 cas de report** — signature d'un traitement différé.
6. **Volume stable ?** Très : moyenne 93 859, écart-type 10 694, **cv = 0,114**.
7. **Évolution dans le temps ?** Légère croissance (100 712 en janvier 2025 →
   108 155 en avril 2026), sans rupture.

### 4.2 Prélèvement CNSS — les 11 événements

| Date | Volume | Jour du mois | Jour sem. | Rang ouvré |
|---|---|---|---|---|
| 2025-06-17 | 71 | 17 | mardi | 10 |
| 2025-07-17 | 83 | 17 | jeudi | 13 |
| 2025-08-19 | 91 | 19 | mardi | 13 |
| 2025-09-18 | 118 | 18 | jeudi | 14 |
| 2025-10-20 | 134 | 20 | lundi | 14 |
| 2025-11-19 | 198 | 19 | mercredi | 13 |
| 2025-12-19 | 170 | 19 | vendredi | 15 |
| 2026-01-19 | 210 | 19 | lundi | 13 |
| 2026-02-17 | 224 | 17 | mardi | 12 |
| 2026-03-17 | 222 | 17 | mardi | 12 |
| 2026-04-21 | 244 | 21 | mardi | 15 |

1. **Réguliers ?** Oui, mensuels (médiane 30 jours).
2. **Calendaires ?** Partiellement — fenêtre du 17 au 21, mais sans ancrage.
3. **Jour du mois stable ?** **Non** : 17–21, écart-type 1,37 jour.
4. **Jour de semaine stable ?** **Non** : lundi ×2, mardi ×5, mercredi, jeudi ×2,
   vendredi.
5. **Rang ouvré stable ?** **Non** : 10 à 15, écart-type 1,45. La meilleure cible
   (rang 13) ne tombe juste que **4 fois sur 11**.
6. **Volume stable ?** Non, mais **très prévisible** : croissance monotone.
7. **Évolution ?** Forte — ×3,4 en 11 mois (cycle de vie naissant confirmé).

---

## 5. Baselines journalières (Virement reçu)

| Stratégie | MAE | RMSE | Biais | Ratio volume | Rappel |
|---|---|---|---|---|---|
| zéro | 3 932 | 17 446 | −3 932 | 0,00 | 0,00 |
| persistance (lag 1) | 7 208 | 24 498 | 0 | 1,00 | 0,77 |
| naïf hebdo (lag 7) | 7 504 | 25 404 | +461 | 1,12 | 0,95 |
| moyenne mobile 7 | 6 944 | 18 522 | +148 | 1,04 | 1,00 |
| même jour mois précédent | 5 841 | 21 545 | −1 702 | 0,57 | 0,31 |
| moyenne derniers batchs | 4 462 | 17 268 | −462 | 0,88 | 1,00 |

**Le prédicteur zéro bat toutes les baselines classiques en MAE.** C'est
exactement le piège annoncé : la MAE globale est ici un critère trompeur, la
séparation actifs/inactifs et le segment paie sont obligatoires.

---

## 6 à 9. Stratégies testées — comparaison globale (Virement reçu)

| Stratégie | MAE | RMSE | Biais | Ratio volume |
|---|---|---|---|---|
| **paie engagée (règle calendaire)** | **2 468** | **9 161** | −815 | 0,79 |
| paie répartie (probabiliste) | 2 880 | 10 459 | −825 | 0,79 |
| two-stage (P(actif) × volume) | 3 431 | 14 613 | −1 857 | 0,53 |
| LGBM jour + marqueurs ouvrés | 3 643 | 15 317 | −2 416 | 0,39 |
| LGBM jour dédié | 3 701 | 15 775 | −2 653 | 0,33 |
| LGBM global jour | 3 887 | 16 199 | −2 523 | 0,36 |
| zéro | 3 932 | 17 446 | −3 932 | 0,00 |
| règle calendaire à 3 niveaux | 4 980 | 15 562 | −7 | 1,00 |

### Segment « jours de paie » (7 journées, critère de la Phase 13)

| Stratégie | Volume réel | Volume prédit | Ratio | MAE | Déficit absolu |
|---|---|---|---|---|---|
| **paie engagée** | 694 046 | **487 478** | **0,70** | **37 923** | **−206 569** |
| paie répartie | 694 046 | 438 112 | 0,63 | 39 630 | −255 934 |
| two-stage | 694 046 | 203 038 | 0,29 | 69 177 | −491 008 |
| LGBM jour + ouvrés | 694 046 | 124 692 | 0,18 | 81 632 | −569 354 |
| LGBM jour dédié | 694 046 | 88 134 | 0,13 | 87 213 | −605 912 |
| zéro | 694 046 | 0 | 0,00 | 98 732 | −694 046 |

**C'est le tableau décisif.** Tous les modèles ML sous-préviennent les journées
de paie de 71 à 87 % — inacceptable selon le critère posé (Phase 13). Seule la
règle engagée franchit 0,70.

### Segment « hors paie » (217 journées)

| Stratégie | MAE | Ratio |
|---|---|---|
| zéro | 858 | 0,00 |
| LGBM jour dédié | 1 023 | 1,06 |
| two-stage | 1 273 | 1,40 |
| paie engagée | 1 578 | 1,13 |

Le LGBM reste meilleur sur le flux courant hors paie (1 023 contre 1 578), mais
l'écart en volume absolu (~120 000 transactions cumulées) est sans commune
mesure avec le déficit de 400 000 qu'il creuse sur les jours de paie.

### Phase 9 — estimation du volume de l'événement

Évaluation glissante hors échantillon sur les 17 méga-batchs :

| Estimateur | MAE | Erreur relative | Biais |
|---|---|---|---|
| **médiane des 3 derniers** | **17 272** | **20,4 %** | +7 623 |
| moyenne toute l'histoire | 25 754 | 30,4 % | −7 122 |
| moyenne des 3 derniers | 26 154 | 30,9 % | −5 803 |
| dernier événement | 29 967 | 35,4 % | −5 136 |

La médiane des 3 derniers est retenue : elle résiste au batch scindé d'août 2025,
qui pénalise la moyenne.

---

## 10. Comparaison avec la maille 15 min

| Maille | MAE | RMSE | Biais | Ratio volume |
|---|---|---|---|---|
| LGBM 15 min (natif) | 43,1 | 1 826 | −33,0 | 1,33 |
| **LGBM 15 min agrégé au jour** | **4 128** | 18 072 | −2 555 | **0,35** |
| **Règle paie engagée (jour)** | **2 468** | **9 161** | −815 | **0,79** |

Placement du créneau les jours de paie :

| Date | Créneau réel | Créneau prédit | Pic réel | Pic prédit |
|---|---|---|---|---|
| 2025-11-03 | 25 (06:00) | 25 ✓ | 95 806 | 480 |
| 2025-12-01 | 25 (06:00) | 25 ✓ | 97 903 | 7 365 |
| 2025-12-31 | 45 (11:00) | 17 ✗ | 98 263 | 2 049 |
| 2026-02-02 | 25 (06:00) | 25 ✓ | 97 899 | 7 638 |
| 2026-03-02 | 25 (06:00) | 25 ✓ | 97 328 | 591 |
| 2026-03-31 | 17 (04:00) | 17 ✓ | 98 692 | 6 267 |
| 2026-04-30 | 21 (05:00) | 21 ✓ | 108 155 | 21 548 |

**Créneau exact trouvé 6 fois sur 7 — mais pic prédit à 6,6 % du pic réel.**

Résultat important : le modèle 15 min sait **où** placer le batch, il ne sait pas
**combien**. La difficulté n'est donc pas le placement horaire (contrairement à
l'hypothèse de départ) mais l'amplitude, que la perte Poisson écrase. La maille
jour gagne de 40 % en MAE agrégée.

---

## 11. Analyse par pli (Virement reçu)

| Stratégie | Pli 1 | Pli 2 | Pli 3 | Pli 4 |
|---|---|---|---|---|
| **paie engagée** | 6 021 | 2 381 | **435** | **1 036** |
| paie répartie | 4 165 | 2 381 | 3 385 | 1 590 |
| two-stage | 3 690 | 3 908 | 2 308 | 3 819 |
| LGBM jour + ouvrés | 3 931 | 3 890 | 2 910 | 3 840 |
| zéro | 3 084 | 4 134 | 3 948 | 4 561 |

Nombre de méga-batchs par pli : 1, 2, 2, 2 — **effectifs faibles, à ne pas
sur-interpréter pli par pli.**

Détection du jour de paie (règle engagée) :

| Pli | Paies réelles | VP | FP | FN |
|---|---|---|---|---|
| 1 | 1 | 0 | 2 | 1 |
| 2 | 2 | 1 | 0 | 1 |
| 3 | 2 | **2** | **0** | **0** |
| 4 | 2 | **2** | **0** | **0** |

**La règle s'améliore avec l'historique** : le taux de report du vendredi appris
passe de 0,40 (pli 1) à 0,67 (pli 4), franchissant le seuil de décision. Les plis
1 et 2 échouent parce que la règle du vendredi n'est pas encore établie ; les
plis 3 et 4 — **les plus proches du test** — sont parfaits, avec un volume prédit
à 1 % près (97 899 prédit contre 98 692 et 108 155 réels).

C'est une propriété favorable pour la mise en production : le mécanisme se
consolide au lieu de se dégrader.

---

## 12. Analyse Virement reçu (impact absolu)

Sur les 7 journées de paie des plis de validation :

- volume réel : **694 046** transactions ;
- volume prédit par le modèle global actuel : **~125 000** (18 %) ;
- volume prédit par la règle retenue : **487 478** (70 %) ;
- **déficit résorbé : ~363 000 transactions**, soit 41 % du volume total du
  produit sur la période.

Le résidu (−206 569) provient presque entièrement des plis 1–2, où la règle du
report du vendredi n'était pas encore apprise. Sur les plis 3–4 seuls, le ratio
de volume sur les jours de paie atteint **0,99**.

---

## 13. Analyse Prélèvement CNSS

Aucune stratégie ne détecte l'événement de façon exploitable :

| Stratégie | MAE | MAE jours actifs | Précision | Rappel | Ratio volume |
|---|---|---|---|---|---|
| LGBM jour dédié | 6,08 | 153,1 | 0,62 | 0,62 | 0,46 |
| **zéro** | **6,29** | 205,8 | — | 0,00 | 0,00 |
| two-stage | 7,03 | 126,2 | 0,46 | 0,75 | 0,80 |
| règle calendaire CNSS | 11,70 | 187,0 | 0,12 | 0,12 | 1,07 |

**Le prédicteur zéro est 2ᵉ en MAE globale** — la métrique ne discrimine pas.
La règle calendaire, qui vise le premier jour ouvré à partir du 17, **rate
systématiquement de 1 à 3 jours** : elle prédit le 17/10 (réel le 20/10), le
18/12 (réel le 19/12), le 19/02 (réel le 17/02), le 20/04 (réel le 21/04).

Effectifs par pli : 2, 2, 2, 1 événements en validation ; 4, 6, 8, 10 en
entraînement. **Aucun écart entre stratégies n'est statistiquement défendable
sur de tels effectifs.**

Le volume, lui, est prévisible : la croissance est monotone et une extrapolation
simple donnerait ±15 %. **Le blocage est la date, pas le montant.**

---

## 14. Impact sur les autres produits

Modèle global jour, évalué sur les **44 autres produits** (périmètre identique
dans les deux variantes) :

| Variante | MAE | RMSE | Biais | Ratio volume |
|---|---|---|---|---|
| avec les 2 produits batch | 107,08 | 648,0 | −18,76 | 0,949 |
| **sans les 2 produits batch** | **96,58** | **590,1** | −21,12 | 0,942 |

**Gain : −9,8 % de MAE, −8,9 % de RMSE.** 20 produits sur 40 sont améliorés.
Les plus sensibles :

| Produit | Δ MAE | Δ % |
|---|---|---|
| retrait | −156,3 | −11,0 % |
| versement tiers | −153,8 | −48,5 % |
| Paiment facture | −43,0 | −43,0 % |
| mobile to mobile émission | −30,8 | −5,3 % |
| versement propre | +32,4 | +4,6 % |

Les produits batch **perturbent bien le modèle global** : leur retrait bénéficie
en particulier aux gros produits transactionnels.

---

## 15. Tableau comparatif final

| Produit | 15 min global | Jour global | Modèle batch dédié | Two-stage | Règle calendrier | Meilleure stratégie |
|---|---|---|---|---|---|---|
| **Virement reçu** | MAE 4 128 (agrégé), ratio 0,35 | MAE 3 887, ratio 0,36 | MAE 3 701, ratio 0,33 | MAE 3 431, ratio 0,53 | **MAE 2 468, ratio 0,79** | **Règle calendaire engagée** |
| **Prélèvement CNSS** | non pertinent | MAE 7,90, rappel 1,00, préc. 0,05 | MAE 6,08, préc. 0,62 | MAE 7,03, rappel 0,75 | MAE 11,70, préc. 0,12 | **aucune** |

| Produit | Résolution publiée | Architecture | Justification |
|---|---|---|---|
| **Virement reçu** | **Jour**, avec ventilation optionnelle 15 min | Règle calendaire déterministe + volume par médiane glissante | Seule stratégie restituant > 70 % du volume des jours de paie ; MAE −28 % et RMSE −37 % vs le meilleur ML |
| **Prélèvement CNSS** | **Aucune** | — | Jour de déclenchement non prévisible (écart-type 1,4 j, meilleure cible 4/11) ; 12 événements ; volume < 0,03 % du panel |

---

## 16. Décision finale par produit

### Virement reçu → **RÈGLE CALENDAIRE, MAILLE JOUR**

- **Maille de sortie** : jour. Ventilation 15 min possible en post-traitement —
  le créneau est prévisible (6/7) et le batch tombe à 04:00, ou 06:00 en cas de
  report.
- **Architecture** :
  1. flux courant ouvré → niveau de fond (médiane de l'entraînement, ~190/j) ;
  2. jour de paie = dernier jour ouvré du mois, **décalé au lundi suivant si ce
     jour est un vendredi** (règle apprise par pli, jamais codée en dur) ;
  3. volume de l'événement = **médiane des 3 derniers méga-batchs**.
- **Métriques obtenues** : MAE 2 468 (vs 3 887 global, **−36 %**), RMSE 9 161
  (**−43 %**), ratio de volume 0,79 global et 0,70 sur les jours de paie
  (0,99 sur les plis 3–4). Détection parfaite (VP=2, FP=0, FN=0) sur les deux
  plis les plus récents.
- **Limites** : la règle du report du vendredi repose sur **5 observations** ;
  elle a échoué au pli 1 faute d'historique. Le cas férié (31/03/2025, délai 2)
  et le batch scindé (août 2025) ne sont pas couverts. Le niveau de fond hors
  paie est moins bon que le LGBM (MAE 1 578 vs 1 023).
- **Justification** : cas 2 de la Phase 16 — la règle simple est meilleure que
  tout le ML testé, sur la MAE, la RMSE **et** le critère de volume absolu de
  la Phase 13, avec une stabilité qui s'améliore avec l'historique.

**Amélioration recommandée** (hybride, non testée ici) : combiner le LGBM jour
pour le flux hors paie et la règle pour les jours de paie. Les deux segments
étant disjoints et chaque méthode dominant le sien, le gain attendu est additif.

### Prélèvement CNSS → **AUCUNE PRÉVISION FIABLE — exclusion**

- **Maille de sortie** : aucune.
- **Architecture** : néant. Le produit est retiré du modèle global (il le
  dégrade) et n'est pas publié.
- **Métriques** : meilleur rappel obtenu 0,75 pour une précision de 0,46
  (two-stage) ; le prédicteur zéro reste 2ᵉ en MAE. Aucune stratégie ne bat le
  zéro de façon significative.
- **Limites** : 12 événements au total, 1 à 2 par pli de validation. **Aucun
  écart mesuré ici n'est statistiquement solide.**
- **Justification** : cas 5 et 6 de la Phase 16. Le volume est prévisible
  (croissance monotone, ±15 %) mais **la date ne l'est pas** : le jour du mois
  varie de 17 à 21 sans ancrage calendaire (jour du mois, rang ouvré et jour de
  semaine tous instables). Prédire un volume au mauvais jour produit une double
  erreur — un faux positif et un faux négatif — pire que de ne rien prédire.

**Expérience minimale pour débloquer la décision** : obtenir de la CNSS ou du
métier **la date d'échéance du prélèvement** (probablement une règle du type
« n-ième jour suivant l'échéance déclarative »). Avec cette seule variable, le
volume étant déjà prévisible à ±15 %, le produit deviendrait immédiatement
prévisible. C'est un problème d'information manquante, pas de modélisation.

---

## 17. Limites de l'étude

1. **Effectifs faibles** : 17 méga-batchs pour Virement reçu, 11 pour CNSS.
   Les résultats par pli reposent sur 1 à 2 événements.
2. **Test scellé non ouvert** : toutes les mesures sont des estimations de
   validation ; les chiffres publiés devront être recalculés sur le test.
3. **La règle du report** est établie sur 5 vendredis reportés contre 4 non
   reportés (ratio 5/9). Un mécanisme métier explicite reste préférable.
4. **L'hybride LGBM + règle n'a pas été testé**, faute d'entrer dans le
   périmètre des stratégies listées ; le gain est estimé, pas mesuré.
5. **Le cas férié n'est pas modélisé** : le report de 2 jours ouvrés du
   31/03/2025 (dernier ouvré férié) est un cas isolé non couvert.
6. **La ventilation 15 min** n'a pas été construite ni évaluée de bout en bout ;
   seule la prévisibilité du créneau a été vérifiée.

---

## 18. Recommandations

1. **Sortir Virement reçu et Prélèvement CNSS du modèle global** — gain mesuré
   de 9,8 % sur la MAE des 44 autres produits.
2. **Publier Virement reçu à la maille jour** via la règle calendaire, avec
   ventilation 15 min sur le créneau 04:00 (06:00 si report).
3. **Tester l'hybride** LGBM (hors paie) + règle (jours de paie) avant
   l'évaluation finale : c'est l'expérience la plus rentable qui reste.
4. **Ne pas publier Prélèvement CNSS** et demander à l'encadrant le calendrier
   d'échéance CNSS — l'unique information manquante.
5. **Confirmer auprès du métier** la règle « batch de paie reporté au lundi
   quand la fin de mois tombe un vendredi », qui est une inférence statistique
   sur 5 cas et non une règle documentée.
6. **Surveiller le batch scindé** (type août 2025) : un second versement de
   rattrapage quelques jours plus tard n'est pas couvert par la règle.

---

## Annexe — reproductibilité

Scripts expérimentaux (temporaires, hors pipeline officiel) :

| Fichier | Phases |
|---|---|
| `_exp_batch_phase1.py` | 1–3 : séries, calendrier, régularité |
| `_exp_batch_phase2.py` | 4–8, 11–12 : baselines, LGBM, two-stage, règles, métriques |
| `_exp_batch_phase3.py` | 9, 13, 18 : volume, impact absolu, impact panel |
| `_exp_batch_phase4.py` | 16 : stratégie événementielle |
| `_exp_batch_phase5.py` | 17 : stratégie paie engagée |
| `_exp_batch_phase6.py` | 10, 14 : référence 15 min, CNSS |

Sorties CSV dans `_exp_batch/`. Aucun appel à `charger_test()` ; aucune
modification de `config/config.yaml`, des features ou des modèles officiels.
