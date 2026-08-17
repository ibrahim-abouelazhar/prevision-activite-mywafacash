# Synthèse finale — Architecture et résultats MyWafacash

> **Étape de consolidation.** Aucun modèle n'a été entraîné, aucune optimisation
> relancée, aucun hyperparamètre touché, aucun jeu de test rouvert. Ce document
> assemble des résultats **déjà acquis** et déjà publiés ; toutes les valeurs
> proviennent des artefacts d'évaluation finale du dépôt.
>
> **Date de consolidation** : 2026-08-17
> **Période du test final** : `2026-05-18 → 2026-07-27` — **71 jours**
> **Produits consolidés** : **46 / 46**, chacun exactement une fois

---

## 1. Résumé exécutif

Le projet couvre **46 produits**. Ils ne sont pas tous prévisibles, et c'est le
résultat central : **21 produits ont un traitement mesuré sur le test final**,
les **25 autres ont une décision documentée de non-modélisation**, prise sur le
développement seul.

| Traitement final | Produits | Évalué sur le test final |
|---|---:|:---:|
| **LightGBM Poisson 15 min** (modèle A) | 13 | oui |
| **LightGBM Poisson horaire** (modèle C) | 5 | oui |
| **Règles statistiques Classe 2** (jour) | 3 | oui |
| **Règle `zero_marque`** (Classe 1, sous-groupe B) | 2 | non — série éteinte |
| **Hors périmètre, étudiés individuellement** | 10 | non |
| **Hors périmètre, groupe G (inévaluables)** | 13 | non |
| **Total** | **46** | **21** |

**Les trois blocs évalués battent tous la baseline métier `moyenne_mobile_4s`**
— l'outil affiché aujourd'hui par le pilotage interne :

| Bloc | Métrique officielle | Résultat test | Gain vs `moyenne_mobile_4s` | Produits gagnants |
|---|---|---:|---:|---|
| Modèle A — 15 min | MASE global | **0,6111** | **+25,03 %** (MASE) · +60,40 % (MAE) | **11 / 13** |
| Modèle C — heure | MASE global | **1,2118** | **+10,92 %** (MASE) · +11,41 % (MAE) | **5 / 5** |
| Classe 2 — jour | MASE par produit | 0,520 · 0,735 · 0,742 | +16,40 % · +15,97 % · +3,82 % | **3 / 3** |

**Deux modèles ML au total**, tous deux LightGBM avec objectif `poisson`. Le
critère qui les a sélectionnés n'est pas le MAE mais le **biais** — Tweedie 1.3
gagnait 1,53 % de MAE en dégradant le biais de 80 %.

**Trois réserves à ne pas perdre de vue**, développées en §14 :

1. Le modèle C reste **au-dessus de MASE 1** (1,2118) : il bat la baseline
   métier mais **pas le naïf saisonnier** en agrégat.
2. Sur `Virement reçu`, la règle de paie a **échoué sur le seul cas de report
   testé** ; son gain chute de +84,94 % (développement) à +15,97 % (test).
3. Une **seule période de test de 71 jours**, non répétable : elle dit ce qui
   s'est passé, pas la performance moyenne.

---

## 2. Architecture finale

```
                              46 PRODUITS
                                   |
        +--------------------------+--------------------------+
        |                          |                          |
   CLASSE 1 (20)              CLASSE 2 (3)              CLASSE 3 (23)
   ML adapté                  Règles statistiques       Hors périmètre
        |                          |                          |
   +----+----+----+           maille JOUR              +------+------+
   |         |    |                |                   |             |
  A (13)   C (5) B (2)      Virement reçu          Étudiés (10)  Groupe G (13)
  15 min   heure  jour      → règle paie           individuellement  inévaluables
   |         |     |        Annulation CE
 MODÈLE 1  MODÈLE 2  règle  → MM7
 LightGBM  LightGBM  zero_  Retour CE
 poisson   poisson   marque → MM56 glissante
 1100      300
 arbres    arbres

              NOMBRE TOTAL DE MODÈLES ML : 2
```

### Modèle A — LightGBM 15 minutes

| Élément | Valeur |
|---|---|
| Artefact | `models/final_15min.txt` |
| Maille | 15 min (apprentissage **et** service) |
| Objectif | `poisson` |
| Arbres | 1100, arrêt anticipé désactivé |
| Graine | 42 |
| Variables | 47, ordre figé |
| Entraînement | 2025-01-15 → 2026-05-17 (601 944 lignes) |
| Périmètre | `produits_servis` (D-059) — 13 produits |
| Décision | D-065 |

### Modèle C — LightGBM horaire

| Élément | Valeur |
|---|---|
| Artefact | `models/final_heure.txt` |
| Maille | 1 h en apprentissage ; service 1 h, restitution 15 min par clé uniforme ÷4 |
| Objectif | `poisson` |
| Arbres | 300, arrêt anticipé désactivé |
| Graine | 42 |
| Variables | 43, ordre figé |
| Entraînement | 2025-01-08 → 2026-05-17 (59 400 lignes, 495 jours) |
| Périmètre | `produits_servis` (D-059) — 5 produits |
| Décision | D-067 |

Les deux modèles ont passé l'**audit de gel final** (82 contrôles, 0 anomalie) et
le SHA-256 de `final_heure.txt` est **identique avant et après** l'évaluation —
preuve matérielle que le modèle n'a pas bougé pendant l'ouverture du test.

### Classe 2 — trois règles gelées, maille jour

| Produit | Règle | Définition |
|---|---|---|
| Virement reçu | règle paie mensuelle | jour de paie → médiane des 3 derniers volumes de paie ; sinon moyenne 7 j de la série privée de ses jours de paie. Jour de paie = dernier jour ouvré du mois, **reporté au lundi ouvré suivant si c'est un vendredi** |
| Annulation cash express | MM7 | moyenne mobile 7 jours, `shift(1)` avant `rolling` |
| Retour Cash Express | MM56 **glissante** | moyenne mobile 56 jours, convention glissante (tranchée à l'harmonisation) |

Audit de gel Classe 2 : **47 contrôles, 0 anomalie**, GO daté avant l'ouverture
unique du test.

---

## 3. Tableau maître des 46 produits

Légende des classes : **1-A** = Classe 1 / LGBM 15 min · **1-C** = Classe 1 /
LGBM horaire · **1-B** = Classe 1 / règle `zero_marque` · **2** = Classe 2 /
règles statistiques · **3** = Classe 3 étudiés · **3-G** = Classe 3 groupe G.

`N/A` signifie **non défini ou non mesuré**, jamais « zéro ». Aucun résultat de
validation n'est présenté ici comme résultat de test.

| # | Produit | Cl. | Maille | Modèle / stratégie | Baseline | MASE test | MAE test | Biais | Gain | Verdict |
|---:|---|---|---|---|---|---:|---:|---:|---:|---|
| 1 | CMI TO WALLET | 1-A | 15 min | LightGBM A | moyenne_mobile_4s | 0,6190 | 0,9439 | −0,0063 | +11,02 % | performant |
| 2 | Micro Paiement - Paiement commerçant Emission | 1-A | 15 min | LightGBM A | moyenne_mobile_4s | 0,0061 | 0,0029 | +0,0000 | −54,17 % | performant (voir §11) |
| 3 | Micro Paiement - Paiement commerçant Réception | 1-A | 15 min | LightGBM A | moyenne_mobile_4s | 0,0061 | 0,0029 | +0,0000 | −53,53 % | performant (voir §11) |
| 4 | Paiment facture | 1-A | 15 min | LightGBM A | moyenne_mobile_4s | 1,3685 | 1,9326 | −0,1406 | +13,82 % | faible |
| 5 | emission cash express | 1-A | 15 min | LightGBM A | moyenne_mobile_4s | 1,0261 | 0,4811 | −0,0021 | +10,58 % | faible |
| 6 | mobile to mobile Réception Confrère | 1-A | 15 min | LightGBM A | moyenne_mobile_4s | 0,8333 | 1,0844 | +0,0128 | +18,67 % | performant |
| 7 | mobile to mobile emission | 1-A | 15 min | LightGBM A | moyenne_mobile_4s | 0,6039 | 5,8444 | −0,1964 | +35,46 % | performant |
| 8 | mobile to mobile emission Confrère | 1-A | 15 min | LightGBM A | moyenne_mobile_4s | 0,8643 | 1,0455 | +0,0645 | +22,70 % | performant |
| 9 | mobile to mobile réception | 1-A | 15 min | LightGBM A | moyenne_mobile_4s | 0,6039 | 5,8441 | −0,1920 | +35,47 % | performant |
| 10 | payement binga | 1-A | 15 min | LightGBM A | moyenne_mobile_4s | 1,2184 | 1,9090 | −0,0545 | +16,38 % | faible |
| 11 | retrait | 1-A | 15 min | LightGBM A | moyenne_mobile_4s | 0,0903 | 4,4619 | −0,3794 | +87,68 % | performant |
| 12 | versement propre | 1-A | 15 min | LightGBM A | moyenne_mobile_4s | 0,3517 | 2,9800 | −0,2003 | +36,16 % | performant |
| 13 | versement tiers | 1-A | 15 min | LightGBM A | moyenne_mobile_4s | 0,3526 | 0,5870 | −0,0014 | +12,26 % | performant |
| 14 | Alimentation carte Floussy Propre | 1-C | heure | LightGBM C | moyenne_mobile_4s | 2,9433 | 1,2158 | +0,0714 | +9,57 % | faible |
| 15 | Virement émis vers AWB | 1-C | heure | LightGBM C | moyenne_mobile_4s | 0,7342 | 0,6285 | +0,0027 | +12,74 % | performant |
| 16 | Virement émis vers un confrère | 1-C | heure | LightGBM C | moyenne_mobile_4s | 0,6295 | 0,6082 | +0,0270 | +12,10 % | performant |
| 17 | distribution cash express | 1-C | heure | LightGBM C | moyenne_mobile_4s | 1,0427 | 0,5350 | −0,0011 | +9,66 % | faible |
| 18 | resiliation | 1-C | heure | LightGBM C | moyenne_mobile_4s | 0,7094 | 0,4817 | +0,0003 | +15,07 % | performant |
| 19 | Paiement Commerçant emission | 1-B | jour | `zero_marque` | N/A | N/A | N/A | N/A | N/A | C — aucun apport ; ML non justifié |
| 20 | Paiement commerçant réception | 1-B | jour | `zero_marque` (même série) | N/A | N/A | N/A | N/A | N/A | C — aucun apport ; ML non justifié |
| 21 | Annulation cash express | 2 | jour | MM7 | moyenne_mobile_4s | 0,5201 | 1,4748 | −0,0342 | +16,40 % | 🟢 confirmé au test |
| 22 | Retour Cash Express | 2 | jour | MM56 glissante | moyenne_mobile_4s | 0,7420 | 0,6265 | +0,0672 | +3,82 % | 🟢 confirmé au test |
| 23 | Virement reçu | 2 | jour | règle paie mensuelle | moyenne_mobile_4s | 0,7346 | 5 398,3011 | +1 667,65 | +15,97 % | 🟠 dégradé — conserver sous réserve |
| 24 | Alimentation Détaillant émission | 3 | jour | aucune méthode retenue | N/A | N/A | N/A | N/A | N/A | règle simple insuffisante |
| 25 | Alimentation Détaillant réception | 3 | jour | idem émission (série identique) | N/A | N/A | N/A | N/A | N/A | règle simple insuffisante |
| 26 | Alimentation carte Floussy Tier | 3 | jour | statistique de dimensionnement | N/A | N/A | N/A | N/A | N/A | cas D — aucune stratégie fiable |
| 27 | Extourne | 3 | jour déclarée | aucune prévision fiable | N/A | N/A | N/A | N/A | N/A | non prévisible à 15 min |
| 28 | Paiement Commerçant emission Confrère | 3 | jour | service à zéro + réexamen | N/A | N/A | N/A | N/A | N/A | historique post-relance insuffisant |
| 29 | Paiement Télecom | 3 | jour | aucune — arbitrage métier (D-030) | N/A | N/A | N/A | N/A | N/A | non tranché |
| 30 | Paiement Vignette | 3 | jour | aucune — information métier requise | N/A | N/A | N/A | N/A | N/A | E + F |
| 31 | Prélèvement CNSS | 3 | aucune | aucune — date d'échéance manquante | N/A | N/A | N/A | N/A | N/A | exclusion |
| 32 | Retrait Détaillant émission | 3 | jour | aucune — ne pas modéliser | N/A | N/A | N/A | N/A | N/A | aucune valeur ajoutée démontrée |
| 33 | Retrait Détaillant réception | 3 | jour | idem émission (identique bit à bit) | N/A | N/A | N/A | N/A | N/A | aucune valeur ajoutée démontrée |
| 34 | Alimentation Détaillant émission Tiers | 3-G | jour déclarée | gestion non-ML | N/A | N/A | N/A | N/A | N/A | inévaluable |
| 35 | Alimentation Détaillant réception Tiers | 3-G | jour déclarée | gestion non-ML | N/A | N/A | N/A | N/A | N/A | inévaluable |
| 36 | CASH IN EMISSION | 3-G | jour déclarée | gestion non-ML | N/A | N/A | N/A | N/A | N/A | inévaluable |
| 37 | CASH IN RECEPTION | 3-G | jour déclarée | gestion non-ML | N/A | N/A | N/A | N/A | N/A | inévaluable |
| 38 | CTM | 3-G | jour déclarée | gestion non-ML | N/A | N/A | N/A | N/A | N/A | inévaluable |
| 39 | Commerçant to commerçant emission | 3-G | jour déclarée | gestion non-ML | N/A | N/A | N/A | N/A | N/A | inévaluable |
| 40 | Commerçant to commerçant réception | 3-G | jour déclarée | gestion non-ML | N/A | N/A | N/A | N/A | N/A | inévaluable |
| 41 | MINTROUTE | 3-G | jour déclarée | gestion non-ML | N/A | N/A | N/A | N/A | N/A | inévaluable |
| 42 | Micro Paiement - Commerçant to commerçant Emission | 3-G | jour déclarée | gestion non-ML | N/A | N/A | N/A | N/A | N/A | inévaluable — 0 tx en développement |
| 43 | Micro Paiement - Commerçant to commerçant Réc | 3-G | jour déclarée | gestion non-ML | N/A | N/A | N/A | N/A | N/A | inévaluable — 0 tx en développement |
| 44 | Paiement commerçant réception Confrère | 3-G | jour déclarée | gestion non-ML | N/A | N/A | N/A | N/A | N/A | inévaluable |
| 45 | Réception de Regul | 3-G | jour déclarée | gestion non-ML | N/A | N/A | N/A | N/A | N/A | inévaluable |
| 46 | Transfert Wafacash | 3-G | jour déclarée | gestion non-ML | N/A | N/A | N/A | N/A | N/A | inévaluable |

> Le tableau complet, avec les colonnes de commentaire et les sources
> ligne par ligne, est exporté en
> [`data/processed/synthese_finale_46_produits.csv`](../data/processed/synthese_finale_46_produits.csv).

![Répartition des 46 produits](figures/final/04_repartition_classes.png)

---

## 4. Classe 1 — Modèles ML

### 4.A Sous-groupe A — LightGBM Poisson, maille 15 minutes (13 produits)

Métrique principale : **MASE**. Baseline de décision : `moyenne_mobile_4s`.
Verdict de lecture : `performant` si MASE < 1.

| Produit | MASE | MAE | Biais | Biais relatif | Gain vs baseline | Verdict |
|---|---:|---:|---:|---:|---:|---|
| retrait | **0,0903** | 4,4619 | −0,3794 | −1,18 % | **+87,68 %** | performant |
| versement propre | 0,3517 | 2,9800 | −0,2003 | −1,22 % | +36,16 % | performant |
| versement tiers | 0,3526 | 0,5870 | −0,0014 | −0,15 % | +12,26 % | performant |
| mobile to mobile réception | 0,6039 | 5,8441 | −0,1920 | −0,66 % | +35,47 % | performant |
| mobile to mobile emission | 0,6039 | 5,8444 | −0,1964 | −0,68 % | +35,46 % | performant |
| CMI TO WALLET | 0,6190 | 0,9439 | −0,0063 | −0,44 % | +11,02 % | performant |
| mobile to mobile Réception Confrère | 0,8333 | 1,0844 | +0,0128 | +0,62 % | +18,67 % | performant |
| mobile to mobile emission Confrère | 0,8643 | 1,0455 | +0,0645 | **+4,39 %** | +22,70 % | performant |
| emission cash express | 1,0261 | 0,4811 | −0,0021 | −0,46 % | +10,58 % | faible |
| payement binga | 1,2184 | 1,9090 | −0,0545 | −1,18 % | +16,38 % | faible |
| Paiment facture | 1,3685 | 1,9326 | −0,1406 | −2,96 % | +13,82 % | faible |
| Micro Paiement - Pmt commerçant Réception | 0,0061 | 0,0029 | +0,0000 | +0,93 % | **−53,53 %** | performant¹ |
| Micro Paiement - Pmt commerçant Emission | 0,0061 | 0,0029 | +0,0000 | +1,78 % | **−54,17 %** | performant¹ |

**Global (moyenne non pondérée sur les produits actifs)** : MASE **0,6111** ·
MAE **2,0861** · RMSE 3,6668 · RMSSE 0,9368 · biais **−0,0843** · déviance de
Poisson 1,2485.

¹ Les deux Micro Paiement portent un **MASE de 0,0061 et un gain négatif
simultanément**. Ce n'est pas une contradiction : leur moyenne réelle est de
0,0015 transaction par créneau. Sur une telle série, toute méthode qui prédit
presque zéro obtient des métriques flatteuses, et l'écart de 53 % entre deux MAE
de l'ordre de 0,003 n'a aucune portée opérationnelle. **Ces deux produits ne
doivent pas être lus comme un succès ni comme un échec du modèle** ; ils sont de
plus des libellés **identiques**, ce qui les fait compter double dans toute
moyenne non pondérée.

**10 produits sur 13 ont un MASE < 1. 11 produits sur 13 battent la baseline
métier.**

### 4.C Sous-groupe C — LightGBM Poisson, maille horaire (5 produits)

| Produit | MASE | MAE | Biais | Biais relatif | Gain vs baseline | Verdict |
|---|---:|---:|---:|---:|---:|---|
| Virement émis vers un confrère | **0,6295** | 0,6082 | +0,0270 | +4,31 % | +12,10 % | performant |
| resiliation | 0,7094 | 0,4817 | +0,0003 | +0,04 % | **+15,07 %** | performant |
| Virement émis vers AWB | 0,7342 | 0,6285 | +0,0027 | +0,37 % | +12,74 % | performant |
| distribution cash express | 1,0427 | 0,5350 | −0,0011 | −0,20 % | +9,66 % | faible |
| Alimentation carte Floussy Propre | **2,9433** | 1,2158 | +0,0714 | +4,20 % | +9,57 % | faible |

**Global** : MASE **1,2118** · MAE **0,6938** · RMSE 1,0509 · RMSSE 1,8240 ·
biais **+0,0201** · déviance de Poisson 1,0405.

**5 produits sur 5 battent la baseline métier**, avec **11 semaines gagnées sur
11** — la performance ne repose pas sur quelques journées favorables. Mais
**seuls 3 produits sur 5 ont un MASE < 1**, et l'agrégat dépasse 1 : voir §14.

### 4.B Sous-groupe B — règle `zero_marque` (2 produits)

| Élément | Valeur |
|---|---|
| Produits | `Paiement Commerçant emission`, `Paiement commerçant réception` |
| Nature | **une seule série** — corrélation 1,0000000000, 0 différence sur 488 jours |
| État | **éteinte le 2025-10-20** ; dernière transaction le 2026-02-07 ; 99 jours finaux à zéro |
| Stratégie gelée | prévision **0** + mention obligatoire « produit inactif depuis le 2025-10-20 » |
| Garde-fou | volume mensuel ≥ 10 tx ⇒ règle suspendue et ré-instruction |
| Test | **non ouvert** — aucune métrique |
| Verdict | **C — aucun apport ; ML non justifié.** GO pour gel |

**Il n'y a pas de performance à geler, et c'est le résultat de l'étude.** Les 4
plis débutent à la rupture ou après, et le pli 4 a un volume réel **nul** : le
protocole ne peut pas évaluer un modèle ici. La **sortie de Classe 1 est
proposée mais non appliquée** — c'est une décision de périmètre réservée à
l'encadrant.

---

## 5. Classe 2 — Modèles statistiques / règles

Trois produits, maille **jour**, test ouvert **une seule fois** après un audit de
gel à 47 contrôles.

| Produit | Stratégie | Justification documentée | MASE test | MAE test | Biais test | Gain vs `moyenne_mobile_4s` | Jours gagnés | Verdict |
|---|---|---|---:|---:|---:|---:|---:|---|
| **Annulation cash express** | MM7 | signal au seul pas jour (81,9 % de jours actifs) ; aucune structure intra-journalière | **0,5201** | 1,4748 | −0,0342 | **+16,40 %** | 42/71 | 🟢 confirmé |
| **Retour Cash Express** | MM56 glissante | processus de Poisson à taux croissant ; l'ACF journalière est un artefact de tendance | 0,7420 | 0,6265 | +0,0672 | +3,82 % | 35/71 | 🟢 confirmé |
| **Virement reçu** | règle paie mensuelle | flux ouvré régulier **+** méga-batch de paie déterministe (16 mois sur 16, cv = 0,114) | 0,7346 | 5 398,3011 | **+1 667,65** | +15,97 % | 29/71 | 🟠 dégradé |

**Les trois stratégies ont un MASE < 1** : elles battent le naïf saisonnier de
leur produit.

### Développement vs test — les écarts sont assumés, pas masqués

| Produit | Gain dev | Gain test | Écart |
|---|---:|---:|---:|
| Virement reçu | +84,94 % (4/4 plis) | +15,97 % | **−69,0 pp** |
| Annulation CE | +5,86 % (2/4 plis) | +16,40 % | +10,5 pp |
| Retour CE | +8,98 % (4/4 plis) | +3,82 % | −5,2 pp |

**Virement reçu — la contradiction la plus importante du projet.** Le verdict A
de développement décrivait la performance de la règle **quand elle trouve la
bonne date**, pas sa probabilité de la trouver : toutes les exceptions connues
étaient hors plis de validation. Le test a fourni le cas défavorable, et **la
convention du vendredi a échoué sur le seul cas testé**. Le biais de +1 667,65
transactions par jour en est la trace directe : la règle place un méga-batch au
mauvais jour, ce qui produit un faux positif **et** un faux négatif. La règle
reste la meilleure des six méthodes évaluées, mais **la convention de date doit
être confirmée par l'émetteur avant tout déploiement**.

**Annulation CE — le verdict de développement reste B.** Le bon résultat de test
ne le réécrit pas : MM7 reste battue par le lissage exponentiel sur le test
**exactement comme en développement**. Le test confirme les deux moitiés du
verdict B — la règle est *adéquate*, elle n'est pas *optimale*.

**Retour CE — gain divisé par deux, erreur absolue améliorée.** La MAE passe de
0,846 à 0,627 pendant que le gain relatif tombe de +8,98 % à +3,82 %. Ce n'est
pas une contradiction : le gain relatif mesure un **écart entre méthodes**, pas
une qualité de prévision.

---

## 6. Classe 3 — Hors périmètre

23 produits. Aucune justification métier n'est créée ici : toutes sont reprises
des rapports de décision.

### 6.1 Produits étudiés individuellement (10)

| Produit | Raison documentée de l'exclusion | Statut | Perspective documentée |
|---|---|---|---|
| **Extourne** | aucune des 9 méthodes testées ne bat le prédicteur zéro en MAE, sur aucun pli ; le placement intra-journalier échoue au pli le plus récent (19,8 % de volume bien placé) | hors périmètre 15 min | **Oui** — décision explicitement **provisoire** ; l'inclusion au périmètre d'entraînement corrige le placement sur 4/4 plis ; à revoir si le régime post-bascule du 2026-02-28 se stabilise |
| **Paiement Vignette** | erreur de volume de 83,3 % (seuil 50 %) ; une seule campagne pour apprendre, et elle ne ressemble pas à celle à prévoir (29 j d'écart, facteur 6) | hors périmètre | **Oui** — cas F : information métier requise (calendrier des campagnes) |
| **Prélèvement CNSS** | le volume est prévisible (±15 %) mais **la date ne l'est pas** : jour du mois de 17 à 21 sans ancrage calendaire ; 12 événements au total | exclu, **non publié** | **Oui, précise** — obtenir la date d'échéance ; « avec cette seule variable, le produit deviendrait immédiatement prévisible » |
| **Alimentation Détaillant émission** | B3 échoue à 4 des 6 conditions pré-enregistrées (MASE 1,1182 ; ratio de volume 0,588 ; biais jusqu'à −55 %) | hors périmètre | option documentée : B3 comme **estimateur d'intensité** seulement, avec réserve de sous-estimation de 30–40 % |
| **Alimentation Détaillant réception** | copie stricte de l'émission (r = 1,0000000000) | hors périmètre | idem émission |
| **Retrait Détaillant émission** | ratio de volume 0,47 sur les deux plis juges (borne 0,70) ; couverture d'événements **0/32** ; biais −0,25 ; signal ouvré/WE instable | hors périmètre (groupe H/G) | aucune |
| **Retrait Détaillant réception** | identique bit à bit à l'émission | hors périmètre | aucune |
| **Alimentation carte Floussy Tier** | aucune structure prédictive démontrée ; la moyenne mobile **perd** contre zéro (IC 95 % [−0,235 ; −0,003]) | hors périmètre, rattaché au groupe G | **Oui** — sortie honnête sous forme de **taux moyen + loi de Poisson** (CRPS −20 %, déviance ÷15), jamais de prévision journalière datée |
| **Paiement Commerçant emission Confrère** | aucune baseline ne bat ZERO sur aucun pli ; l'oracle lui-même perd de 16 à 49 % ; niveau non stationnaire, biais changeant de signe | **exclusion temporaire**, service à zéro | **Oui** — réexamen programmé ; le produit **n'est pas éteint** (dernière tx le 2026-05-15) |
| **Paiement Télecom** | **cas non tranché** — plus aucune transaction depuis le 2025-11-29, volume de test nul | en attente d'arbitrage métier (**D-030**) | **Oui** — question ouverte : retrait de service, ou retour des frais suivi d'une demande nulle ? |

### 6.2 Groupe G — 13 produits inévaluables

**Diagnostic commun** : 123 transactions au total sur 502 jours, soit **0,0016 %
du volume de développement**. Le dénominateur du MASE est sous le seuil
d'instabilité du projet **pour les 13 produits**, d'un facteur 69 à l'infini, et
le repli sur la déviance de Poisson ne sauve rien sur une série nulle dans trois
plis sur quatre.

> **Aucune métrique du protocole n'est définissable sur ces séries.** Ce n'est
> pas un problème de choix de métrique ni d'algorithme.

| Produit | Volume dév. | Jours actifs | Plis actifs | Note |
|---|---:|---:|:---:|---|
| Paiement commerçant réception Confrère | 35 | 32 | 3 | le moins mauvais du lot |
| Alimentation Détaillant émission Tiers | 17 | 15 | 1 | miroir du suivant à 1 tx près |
| Alimentation Détaillant réception Tiers | 16 | 14 | 1 | — |
| Transfert Wafacash | 14 | 14 | 1 | actif jusqu'au 2026-07-13 |
| CTM | 9 | 5 | 1 | naissant (2026-04-29) |
| CASH IN EMISSION | 7 | 3 | 1 | naissant (2026-04-02) |
| MINTROUTE | 7 | 4 | 1 | naissant ; 84 tx sur la période complète |
| CASH IN RECEPTION | 6 | 2 | 1 | miroir de l'émission à 1 tx près |
| Réception de Regul | 6 | 5 | 1 | **seul** produit sans activité connue après le 2025-12-23 |
| Commerçant to commerçant emission | 3 | 3 | 1 | 66 tx sur la période complète |
| Commerçant to commerçant réception | 3 | 3 | 1 | identique à l'émission |
| Micro Paiement - C2C Emission | **0** | 0 | **0** | 1 tx sur 573 j connus |
| Micro Paiement - C2C Réc | **0** | 0 | **0** | 1 tx sur 573 j connus |

**Un enseignement de portée générale y a été trouvé** : la règle
« silence > 60 j ⇒ éteint » de `config.yaml` est **dangereuse sur les produits
rares**. *Commerçant to commerçant* présentait 178 jours de silence en
développement — le candidat le plus évident à l'extinction — et a produit
ensuite **63 transactions supplémentaires**, soit 22 fois son volume de
développement. Même correction pour MINTROUTE (×12) et Transfert Wafacash (×1,9).
C'était de la rareté qui ressemblait à une extinction.

---

## 7. Résultats du test final

### 7.1 Convention de lecture

Les trois évaluations partagent la période (`2026-05-18 → 2026-07-27`, 71 jours)
et la règle du dénominateur du MASE (calculé sur le **développement**). Elles ne
partagent **pas** la maille ni la convention d'agrégation, et **ne doivent pas
être moyennées entre elles** — aucune moyenne inter-blocs n'est définie dans le
projet.

### 7.2 Métriques globales publiées

| Bloc | Produits | MAE | RMSE | MASE | RMSSE | Biais | Déviance Poisson |
|---|---:|---:|---:|---:|---:|---:|---:|
| Modèle A — 15 min | 13 | 2,0861 | 3,6668 | **0,6111** | 0,9368 | −0,0843 | 1,2485 |
| Modèle C — heure | 5 | 0,6938 | 1,0509 | **1,2118** | 1,8240 | +0,0201 | 1,0405 |
| Classe 2 — jour | 3 | *non agrégé* | *non agrégé* | *non agrégé* | *non agrégé* | *non agrégé* | *non agrégé* |

**La Classe 2 n'a pas d'agrégat, et c'est délibéré** : les volumes de test vont
de **45** (Retour CE) à **234 221** (Virement reçu), un facteur 5 200. Une MAE de
5 398 et une MAE de 0,63 ne se comparent pas.

### 7.3 Généralisation — backtest vs test

| Métrique | Backtesting (11 fenêtres) | Test final | Écart |
|---|---:|---:|---:|
| MAE | 2,403 | 2,086 | −13,19 % |
| MASE | 0,856 | 0,611 | −28,61 % |
| RMSSE | 1,569 | 0,937 | −40,30 % |
| Biais | −0,105 | −0,084 | −19,72 % |
| Déviance de Poisson | 1,988 | 1,248 | −37,20 % |

Le test est **meilleur** que le backtesting sur toutes les métriques du modèle A.
Ce n'est pas une preuve de sur-performance : le backtesting moyenne 11 fenêtres
de 28 jours **à l'intérieur** du développement, le test est une période unique de
71 jours qui **suit** l'entraînement. L'écart peut simplement refléter une
période de test moins difficile. Pour le modèle C, l'écart backtest/test est de
**6,22 %** sur le MAE global.

---

## 8. Comparaison aux baselines

`gain_*_pct` positif = le modèle **réduit** l'erreur. Aucune baseline n'a été
créée ni recalibrée sur le test.

### Modèle A — 15 min

| Baseline | MAE | MASE | Biais | Gain MAE | Gain MASE |
|---|---:|---:|---:|---:|---:|
| zero | 9,424 | 1,558 | −9,424 | +77,86 % | +60,78 % |
| naif_saisonnier | 6,044 | 0,958 | +0,184 | +65,49 % | +36,19 % |
| **moyenne_mobile_4s** (métier) | **5,268** | **0,815** | +0,707 | **+60,40 %** | **+25,03 %** |
| persistance | 2,553 | 0,747 | −0,004 | +18,29 % | +18,24 % |
| **LightGBM final** | **2,086** | **0,611** | **−0,084** | — | — |

### Modèle C — heure

| Baseline | MAE | MASE | Biais | Gain MAE | Gain MASE |
|---|---:|---:|---:|---:|---:|
| naif_saisonnier | 0,918 | 1,607 | +0,019 | +24,45 % | +24,58 % |
| persistance | 0,865 | 1,525 | +0,001 | +19,77 % | +20,51 % |
| zero | 0,853 | 1,531 | −0,853 | +18,63 % | +20,84 % |
| **moyenne_mobile_4s** (métier) | **0,783** | **1,360** | +0,049 | **+11,41 %** | **+10,92 %** |
| **Modèle C** | **0,694** | **1,212** | **+0,020** | — | — |

![Modèle vs baselines](figures/final/03_modele_vs_baselines.png)

**Le classement des baselines diffère entre les deux mailles**, et c'est
instructif : à 15 min, `persistance` est la plus forte des baselines (MASE
0,747) ; à l'heure, c'est `moyenne_mobile_4s` (1,360). Le modèle A doit donc
franchir une barre bien plus haute que ne le suggère son gain de +60,40 % contre
la baseline métier — **contre la meilleure baseline, son gain réel est de
+18,29 %**. Ce point est développé en §13.

![Gain par produit](figures/final/01_gain_vs_baseline.png)

---

## 9. Analyse par maille

### 9.1 Maille 15 minutes

| Élément | Valeur |
|---|---|
| Produits | **13** (Classe 1 / A) |
| Modèle | LightGBM `poisson`, 1100 arbres |
| Performance globale | MASE **0,6111** · MAE 2,0861 · biais −0,0843 |
| Comparaison baseline métier | **+25,03 %** en MASE ; **11 produits sur 13** gagnants |
| Meilleurs produits | `retrait` (MASE 0,090, +87,68 %), `versement propre` (0,352), `versement tiers` (0,353) |
| Produits difficiles | `Paiment facture` (MASE 1,369), `payement binga` (1,218), `emission cash express` (1,026) |
| Limites principales | les 2 Micro Paiement sont des libellés identiques comptés double et portent un gain négatif sans portée opérationnelle ; la moyenne est non pondérée, donc un produit à 500 tx pèse autant qu'un produit à 100 000 |

**C'est la maille où le projet apporte la valeur la plus nette.** 10 produits sur
13 ont un MASE < 1 et le biais global est de −0,08 transaction par créneau, soit
−0,09 % en relatif.

### 9.2 Maille heure

| Élément | Valeur |
|---|---|
| Produits | **5** (Classe 1 / C) |
| Modèle | LightGBM `poisson`, 300 arbres |
| Performance globale | MASE **1,2118** · MAE 0,6938 · biais +0,0201 |
| Comparaison baseline métier | **+11,41 %** en MAE ; **5 produits sur 5** gagnants, 11 semaines gagnées sur 11 |
| Meilleurs produits | `Virement émis vers un confrère` (MASE 0,630), `resiliation` (0,709, +15,07 %) |
| Produits difficiles | `Alimentation carte Floussy Propre` (MASE **2,943**), `distribution cash express` (1,043) |
| Limites principales | l'agrégat **dépasse MASE 1** ; `Floussy Propre` viole la stationnarité (densité ×4 entre plis 1 et 4) et tire l'agrégat à lui seul ; `distribution cash express` était déjà signalé comme le membre le plus fragile (marge de +1,0 % en validation) |

**Résultat en demi-teinte, à énoncer précisément** : le modèle C remplit la
condition opérationnelle du projet — battre l'outil affiché — sur **5 produits
sur 5**. Mais avec un MASE global de 1,2118, il **ne bat pas le naïf saisonnier
en agrégat**. Les deux affirmations sont vraies et ne se contredisent pas : elles
mesurent des choses différentes.

### 9.3 Maille jour

La maille jour est **hétérogène par construction** et ne se résume pas par une
moyenne. Elle contient trois populations disjointes :

**(a) Trois produits servis par des règles statistiques (Classe 2).** Les trois
ont un MASE < 1 et battent la baseline métier. C'est le seul sous-ensemble de la
maille jour qui produise une prévision servie.

**(b) Deux produits sous règle `zero_marque` (Classe 1 / B).** Une série unique
et éteinte. Aucune métrique, par construction et non par omission.

**(c) 23 produits hors périmètre (Classe 3).** Pour eux, la conclusion des études
individuelles est convergente : **le prédicteur zéro est imbattable en MAE**, non
parce que les modèles sont mauvais mais parce que 74 % à 100 % des jours sont
nuls. Une méthode qui « gagne » ici gagne en s'abstenant — c'est précisément le
piège que les protocoles pré-enregistrés du projet ont écarté par un critère de
ratio de volume.

> **Ne pas conclure « le modèle journalier est mauvais ».** Aucun modèle
> journalier n'a été retenu pour la Classe 3 : la décision documentée est de
> **ne pas modéliser**, et elle repose sur des critères absolus (ratio de
> volume, couverture d'événements) indépendants de toute comparaison entre
> méthodes.

![Performance par maille](figures/final/05_performance_par_maille.png)

---

## 10. Produits les plus performants

Critère : gain robuste **et** MASE < 1 **et** biais relatif maîtrisé — jamais le
MAE seul.

| Rang | Produit | Maille | MASE | Gain | Biais relatif | Pourquoi il est convaincant |
|---:|---|---|---:|---:|---:|---|
| 1 | **retrait** | 15 min | 0,0903 | **+87,68 %** | −1,18 % | le produit le plus volumineux du périmètre (32,1 tx/créneau) ; gain massif et biais faible |
| 2 | **versement propre** | 15 min | 0,3517 | +36,16 % | −1,22 % | volume élevé (16,5 tx/créneau), MASE très bas, biais contenu |
| 3 | **mobile to mobile réception / émission** | 15 min | 0,6039 | +35,47 % / +35,46 % | −0,66 % / −0,68 % | 29,1 tx/créneau ; le gain tient sur deux séries indépendantes |
| 4 | **versement tiers** | 15 min | 0,3526 | +12,26 % | **−0,15 %** | le biais relatif le plus faible de tout le périmètre |
| 5 | **resiliation** | heure | 0,7094 | **+15,07 %** | **+0,04 %** | meilleur gain du modèle C et biais quasi nul |
| 6 | **Virement émis vers un confrère** | heure | **0,6295** | +12,10 % | +4,31 % | le MASE le plus bas du modèle C |
| 7 | **Annulation cash express** | jour | **0,5201** | **+16,40 %** | — (biais −0,034) | 42/71 jours gagnés ; le meilleur résultat de la Classe 2 |

Les quatre premiers portent **l'essentiel du volume de MyWafacash**, ce qui rend
le résultat métier réel et non un artefact de moyenne non pondérée.

![MASE par produit](figures/final/02_mase_par_produit.png)

---

## 11. Produits difficiles

### 11.1 Résultats moyens ou incertains

| Produit | Maille | MASE | Gain | Pourquoi c'est incertain |
|---|---|---:|---:|---|
| **Paiment facture** | 15 min | 1,3685 | +13,82 % | bat la baseline métier mais **pas le naïf saisonnier** ; c'est aussi le **biais relatif le plus négatif** du modèle A (−2,96 %) |
| **payement binga** | 15 min | 1,2184 | +16,38 % | même profil : gain réel, MASE > 1 |
| **emission cash express** | 15 min | 1,0261 | +10,58 % | tout juste au-dessus de 1 |
| **distribution cash express** | heure | 1,0427 | +9,66 % | déjà signalé comme le **membre le plus fragile** du groupe C (marge de +1,0 % en validation) |
| **mobile to mobile emission Confrère** | 15 min | 0,8643 | +22,70 % | MASE < 1 et bon gain, mais le **biais relatif le plus élevé** du modèle A (+4,39 %) |
| **Retour Cash Express** | jour | 0,7420 | **+3,82 %** | gain le plus faible de la Classe 2 ; **45 transactions sur 71 jours** — le bruit de tirage domine l'interprétation |
| **Virement reçu** | jour | 0,7346 | +15,97 % | MASE correct, mais **biais de +1 667,65** et échec de la convention de date sur le seul cas testé |
| **Micro Paiement × 2** | 15 min | 0,0061 | **−53,5 % / −54,2 %** | métriques ininterprétables sur une moyenne de 0,0015 tx/créneau ; libellés identiques comptés double |

### 11.2 Produits difficiles / non prévisibles

**Le plus fragile des produits servis** :

| Produit | Maille | MASE | Diagnostic |
|---|---|---:|---|
| **Alimentation carte Floussy Propre** | heure | **2,9433** | bat la baseline métier de +9,57 %, mais **triple le naïf saisonnier**. Cause identifiée et documentée : le produit **viole la stationnarité** — densité ×4 entre le pli 1 et le pli 4. À lui seul, il fait passer l'agrégat du modèle C au-dessus de 1 |

**Les 23 produits de Classe 3** sont, par décision documentée, non prévisibles
avec les données disponibles. Les causes ne sont pas interchangeables :

| Cause | Produits | Nature du blocage |
|---|---|---|
| **Information métier manquante** | Prélèvement CNSS, Paiement Vignette, Paiement Télecom | le blocage **n'est pas statistique** ; pour CNSS, une seule variable (la date d'échéance) suffirait |
| **Volume trop faible pour toute métrique** | les 13 du groupe G | 123 tx au total ; aucune métrique du protocole n'est définissable |
| **Structure réelle mais d'amplitude insuffisante** | Alimentation Détaillant ×2, Retrait Détaillant ×2 | le signal ouvré/week-end est **confirmé hors échantillon**, et reste sans valeur prédictive |
| **Changement de régime récent** | Extourne, Paiement Cmt emission Confrère | historique post-bascule ou post-relance trop court ; décisions explicitement **provisoires** |
| **Absence de structure démontrable** | Alimentation carte Floussy Tier | processus de Poisson sans mémoire |
| **Extinction** | Paiement Commerçant emission/réception (Classe 1 / B) | série unique éteinte le 2025-10-20 |

---

## 12. Analyse des erreurs et biais

Le biais est **le critère qui a tranché la sélection finale des modèles** — pas
le MAE. LightGBM Poisson domine tous les modèles testés sur ce critère sans
exception, alors que Tweedie 1.3 le battait de 1,53 % sur le MAE.

### Modèle A — 15 min

| Indicateur | Valeur |
|---|---|
| Biais moyen (non pondéré) | **−0,0843** |
| Biais médian | −0,0063 |
| Biais **pondéré par le volume** | **−0,2253** |
| Biais relatif moyen | −0,09 % |
| Produits sous-estimés | **9 / 13** |
| Produits surestimés | 4 / 13 |
| Amplitude du biais relatif | −2,96 % → +4,39 % |
| Produits à biais relatif > 10 % | **0** |

**Le biais est orienté à la sous-estimation, et l'écart entre le biais non
pondéré (−0,084) et le biais pondéré par le volume (−0,225) le confirme** : ce
sont les gros produits qui sont sous-estimés. C'est le comportement attendu
d'une perte de Poisson, et il est **connu, mesuré et documenté** — aucun recalage
n'a été appliqué, car corriger après avoir vu le test reviendrait à ajuster le
modèle sur le test.

### Modèle C — heure

Biais global **+0,0201**, orientation inverse (légère surestimation), biais
relatif moyen +1,74 %, 1 produit sous-estimé sur 5. `resiliation` atteint un
biais de +0,0003 (+0,04 %).

### Classe 2

| Produit | Biais test | Lecture |
|---|---:|---|
| Annulation CE | −0,0342 | quasi nul — la règle est bien calibrée |
| Retour CE | +0,0672 | faible au regard d'un volume de 45 tx |
| **Virement reçu** | **+1 667,65** | **trace directe de l'échec de date** : un méga-batch placé au mauvais jour produit un faux positif et un faux négatif |

---

## 13. Analyse métier

> **Le projet améliore-t-il réellement la prévision de l'activité MyWafacash par
> rapport à l'approche existante ?**

**Oui, sur le périmètre servi, et il faut dire précisément lequel.**

### 13.1 Amélioration technique

Mesurée contre la meilleure baseline disponible, pas contre la plus faible :

| Maille | Gain contre la baseline **métier** (`moyenne_mobile_4s`) | Gain contre la **meilleure** baseline |
|---|---:|---:|
| 15 min | +60,40 % (MAE) | **+18,29 %** — contre `persistance`, MAE 2,553 |
| heure | +11,41 % (MAE) | **+11,41 %** — `moyenne_mobile_4s` est aussi la meilleure |

**C'est une nuance importante, et elle joue en défaveur du chiffre le plus
flatteur.** Le gain de +60,40 % à 15 min est réel mais mesuré contre un outil que
`persistance` bat déjà largement ; **le gain défendable est de +18,29 %**. À la
maille heure, en revanche, la baseline métier est aussi la meilleure baseline :
les +11,41 % sont directement défendables.

### 13.2 Amélioration par rapport à l'outil actuel

La moyenne mobile 4 semaines est **l'outil affiché aujourd'hui par le pilotage
interne**. Face à elle :

- **11 produits sur 13** à 15 min ;
- **5 produits sur 5** à l'heure, avec 11 semaines gagnées sur 11 ;
- **3 produits sur 3** en Classe 2.

**19 des 21 produits évalués battent l'outil en place.** Les deux exceptions sont
les Micro Paiement, dont les métriques n'ont pas de portée opérationnelle (§4.A).

Un point métier supplémentaire mérite d'être cité : la baseline métier a un
**biais de +0,707** à 15 min (surestimation systématique) contre **−0,084** pour
le modèle. En pilotage de flux, un biais divisé par 8 vaut souvent davantage
qu'un gain de MAE.

### 13.3 Où l'amélioration est claire

Sur les **produits à fort volume**, c'est-à-dire là où la prévision a une
conséquence opérationnelle : `retrait`, `versement propre`, `mobile to mobile`
émission et réception. Ces quatre séries portent l'essentiel du volume et
affichent des MASE de 0,09 à 0,60 avec un biais relatif inférieur à 1,3 %.

À la maille heure, `resiliation` et les deux `Virement émis` sont également des
résultats propres (MASE 0,63–0,73, biais quasi nul).

### 13.4 Où l'amélioration est limitée

- **`Paiment facture`, `payement binga`, `emission cash express`, `distribution
  cash express`** : ils battent l'outil actuel mais **pas le naïf saisonnier**.
  Le gain est réel et modeste.
- **`Retour Cash Express`** : +3,82 % sur 45 transactions — statistiquement
  fragile, à ne pas présenter comme un succès.
- **`Alimentation carte Floussy Propre`** : gain de +9,57 % avec un MASE de
  2,94. Le modèle est meilleur que l'outil actuel **sur un produit que personne
  ne prévoit bien**.
- **`Virement reçu`** : +15,97 %, mais l'échec de date découvert au test rend le
  déploiement conditionnel à une confirmation métier.

### 13.5 Où le forecasting reste difficile

Les **23 produits de Classe 3** et les 2 produits éteints de Classe 1 / B. Pour
la majorité, ce n'est pas un problème de modélisation : c'est un problème de
**volume** (123 tx pour 13 produits) ou d'**information manquante** (CNSS,
Vignette, Télecom).

> **Le projet n'a pas transformé une victoire contre une baseline faible en
> succès métier.** Trois garde-fous l'ont empêché : les protocoles
> pré-enregistrés avec critère de ratio de volume, le refus explicite de servir
> zéro en le présentant comme une prévision, et la règle de décision D-026 qui
> impose de regarder le résultat **produit par produit** et non en moyenne.

---

## 14. Limites

1. **Une seule période de test, 71 jours, non répétable.** Le backtesting reste
   la meilleure estimation de la performance *moyenne* ; le test dit ce qui
   s'est passé sur *cette* période.
2. **Le modèle C ne bat pas le naïf saisonnier en agrégat** (MASE 1,2118), et
   `Alimentation carte Floussy Propre` (MASE 2,943) porte cet écart à lui seul.
3. **La règle `Virement reçu` a échoué sur son seul cas de report testé**, d'où
   un écart de −69,0 pp entre développement et test. La convention de date doit
   être **confirmée par l'émetteur** avant déploiement.
4. **La moyenne est non pondérée** : un produit à 500 transactions pèse autant
   qu'un produit à 100 000. Les deux Micro Paiement, libellés **identiques**,
   comptent double.
5. **Le dénominateur du MASE vient du développement.** Le MASE de test mesure la
   performance relative à la difficulté **du développement**, pas à celle du test.
6. **Les créneaux masqués sont exclus**, jamais comptés comme des zéros.
7. **A et C ne sont pas comparables entre eux** : protocoles différents
   (11 fenêtres vs 4 plis), mailles différentes, périmètres différents.
8. **Aucun écart n'est statistiquement significatif** : les seuils du projet
   (< 1 %, 1–3 %, > 3 %) sont des règles pratiques, pas des tests. Le plancher
   d'interprétabilité mesuré est de **+0,79 %** entre deux exécutions du *même*
   modèle fixe.
9. **La sortie de Classe 1 du sous-groupe B reste une proposition non
   appliquée** — décision de périmètre réservée à l'encadrant.
10. **Le biais du modèle A est orienté à la sous-estimation des gros produits**
    (biais pondéré −0,2253 contre −0,0843 non pondéré). Diagnostiqué, non corrigé.
11. **Les résultats du test sont consommés.** Ils ne peuvent servir à
    sélectionner quoi que ce soit sans transformer le test en jeu de validation.

---

## 15. Conclusion

### Ce qui fonctionne

- **Le modèle A à 15 minutes**, sur les produits à fort volume : MASE 0,6111,
  10 produits sur 13 sous MASE 1, biais relatif de −0,09 %, et **+18,29 %**
  contre la meilleure baseline. C'est le cœur de la valeur du projet.
- **Le modèle C à l'heure**, en condition opérationnelle : **5 produits sur 5**
  battent l'outil en place, sur **11 semaines sur 11**.
- **Les règles statistiques de Classe 2** : les trois ont un MASE < 1 et battent
  la baseline métier. `Annulation cash express` (MASE 0,520, +16,40 %) est le
  meilleur résultat non-ML du projet.
- **La méthode elle-même** : protocoles pré-enregistrés, audits de gel
  (82 contrôles pour la Classe 1, 47 pour la Classe 2, 0 anomalie), SHA-256
  vérifiés avant et après l'ouverture du test, décisions tracées.

### Ce qui fonctionne partiellement

- **`Paiment facture`, `payement binga`, `emission cash express`, `distribution
  cash express`** : ils battent l'outil actuel sans battre le naïf saisonnier.
- **`Virement reçu`** : la meilleure des six méthodes testées, mais dégradée au
  test et conditionnée à une confirmation métier.
- **`Retour Cash Express`** : confirmé, mais sur 45 transactions.
- **Le modèle C en agrégat** : gagnant contre la baseline métier, perdant contre
  le naïf saisonnier.

### Ce qui reste difficile

- **`Alimentation carte Floussy Propre`** : MASE 2,943, non-stationnarité
  documentée (densité ×4 entre plis).
- **Les produits à changement de régime récent** : Extourne, Paiement Commerçant
  emission Confrère — décisions explicitement provisoires.
- **Les produits à volume dérisoire** : 13 produits, 123 transactions, aucune
  métrique définissable.

### Ce qui a été volontairement exclu

- **23 produits de Classe 3**, chacun sur un critère absolu documenté, jamais
  par commodité.
- **`Prélèvement CNSS`** : exclu **et non publié**, faute de date prévisible.
- **Neuf familles de modèles** : Tweedie (biais dégradé de 80 %), XGBoost
  (+5,97 % MAE), CatBoost (+4,45 %), HistGradientBoosting (+10,73 %), Optuna
  (gain deux ordres de grandeur sous la dispersion inter-plis), Croston/SBA,
  ARIMA/SARIMA/Prophet, Random Forest, DeepAR/RNN.
- **Le recalage du biais après lecture du test** — refusé par principe.

### 16. Perspectives

Chaque perspective ci-dessous est **justifiée par un problème effectivement
observé** dans les résultats finaux. Aucune ne consiste à essayer un modèle
supplémentaire pour la seule raison qu'il existe.

**1. Obtenir la date d'échéance du Prélèvement CNSS.** *Justification* : le
volume est déjà prévisible à ±15 % ; seul le jour ne l'est pas. C'est le
meilleur rapport valeur/effort du dossier, et c'est un problème d'information,
pas de modélisation.

**2. Faire confirmer par l'émetteur la convention de date de `Virement reçu`.**
*Justification* : la règle du report du vendredi a échoué sur le seul cas testé,
avec un biais de +1 667,65. Elle est établie sur 6 vendredis reportés contre 3
non reportés — un mécanisme métier explicite lèverait directement la principale
réserve de la Classe 2. *(Note de source : `test_batch_produits.md` §17 annonçait
un ratio de 5/9 ; la validation ultérieure `validation_sous_groupe_B.md` corrige
ce chiffre à **6/9** et signale explicitement l'écart. Le chiffre retenu ici est
celui de la validation, plus récente et explicitement correctrice.)*

**3. Traiter la non-stationnarité de `Alimentation carte Floussy Propre`.**
*Justification* : c'est le seul produit servi dont le MASE dépasse 2, et la
cause est identifiée (densité ×4 entre plis 1 et 4). C'est un problème de
**fenêtre d'entraînement**, pas d'algorithme.

**4. Corriger la règle d'extinction `silence > 60 j` de `config.yaml`.**
*Justification* : elle a produit trois faux positifs mesurés — *Commerçant to
commerçant* (×22 de volume après le « silence »), MINTROUTE (×12), Transfert
Wafacash (×1,9). Sur des séries rares, un silence de six mois est banal.

**5. Trancher le statut de `Paiement Télecom` (D-030).** *Justification* : c'est
la seule décision de périmètre encore ouverte, et elle bloque le traitement du
produit depuis l'étape 5.

**6. Arbitrer la sortie de Classe 1 du sous-groupe B.** *Justification* :
l'argument est documenté et le gel est acquis ; il ne manque que la décision de
périmètre, qui appartient à l'encadrant.

**7. Réexaminer Extourne et `Paiement Commerçant emission Confrère` quand
l'historique le permettra.** *Justification* : leurs décisions sont explicitement
provisoires. Pour Extourne, l'inclusion au périmètre d'entraînement 15 min a déjà
démontré une correction du placement intra-journalier sur **4 plis sur 4** — la
piste est mesurée, pas spéculative.

**8. Pondérer les métriques inter-produits par le volume, ou au minimum
dédoublonner les libellés identiques.** *Justification* : les deux Micro Paiement
comptent double dans toutes les moyennes non pondérées, avec des métriques sans
portée opérationnelle.

**Ce qu'il ne faut pas faire** : relancer une recherche de modèle. Quinze
branches expérimentales sur seize sont fermées sur le protocole officiel, avec
artefacts traçables, et le canal « features » comme le canal « loi » ont tous
deux été mesurés comme saturés. Toute amélioration devra faire l'objet d'une
**nouvelle version** du modèle et d'un **nouveau jeu de test non ouvert**.

---

## Sources

| Bloc | Rapport | Artefacts |
|---|---|---|
| Architecture finale | `reports/selection_modeles_finaux.md` | `models/final_15min_metadonnees.json`, `models/final_heure_metadonnees.json` |
| Test final 15 min | `reports/evaluation_finale_15min.md` | `data/processed/evaluation_finale_{global,par_produit,baselines}.csv` |
| Test final heure | `reports/evaluation_finale_heure.md` | `data/processed/evaluation_finale_heure_*.csv/parquet` |
| Test final Classe 2 | `reports/evaluation_finale_classe2.md` | `data/processed/evaluation_finale_classe2_*.csv` |
| Audits de gel | `reports/audit_final_freeze.md`, `reports/audit_final_classe2.md` | — |
| Sous-groupe B / Classe 1 | `reports/decision_sous_groupe_B_classe1.md` | — |
| Classe 3 — groupe G | `reports/decision_g_produits_inevaluables.md`, `reports/triage_produits_restants.md` | — |
| Classe 3 — études individuelles | `reports/test_{extourne,paiement_vignette,floussy_tier,retrait_detaillant,alimentation_detaillant,paiement_commercant_confrere_emission,batch_produits}.md` | — |
| Catalogue des 46 produits | — | `data/processed/decision_produits.csv` |
| Tableau consolidé | ce document | `data/processed/synthese_finale_46_produits.csv` |

**Reproductibilité** : `src/evaluation/synthese_finale.py` (tableau maître,
contrôle d'exhaustivité), `src/evaluation/figures_synthese_finale.py` (figures),
`notebooks/09_synthese_finale.ipynb` (restitution). Aucun de ces modules
n'entraîne de modèle ni n'ouvre le jeu de test.
