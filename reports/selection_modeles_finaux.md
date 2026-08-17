# Sélection finale des modèles ML

**Stage PFA Wafacash Maroc — prévision de l'activité MyWafacash multi-produits**

> Synthèse du notebook [`notebooks/selection_modeles_finaux.ipynb`](../notebooks/selection_modeles_finaux.ipynb).
>
> **Le jeu de test n'a pas été ouvert.** `charger_test()` n'est appelé nulle part.
> Un garde-fou exécuté dans le notebook vérifie que la dernière date de validation
> utilisée (2026-05-17) précède strictement la frontière du test (2026-05-18), et
> interrompt l'analyse sinon.
>
> **Aucun entraînement n'a été lancé pour cette étape.** C'est une décision
> argumentée, pas une omission : la section 2 montre que quinze branches
> expérimentales sur seize étaient déjà fermées, sur le protocole officiel, avec
> artefacts traçables. `config/config.yaml`, les plis officiels, les données et le
> code officiel sont inchangés.

---

## 0. Résumé exécutif

**LightGBM Poisson est retenu pour les deux modèles ML du projet.** Aucune des
alternatives évaluées n'apporte de gain robuste, et toutes dégradent le biais.

| Groupe | Produits | Maille | Modèle retenu | Objectif | Décision |
|---|---:|---|---|---|---|
| **A** | 13 | 15 min | **LightGBM** | **poisson** | RETENU |
| **C** | 5 | 1 h | **LightGBM** | **poisson** | RETENU |
| **B** | 2 | — | *aucun (règle non-ML)* | — | sortie de Classe 1 **proposée** |

**Nombre total de modèles ML finaux : 2.**

Le critère qui tranche n'est pas le MAE — sur lequel Tweedie 1.3 gagne de 1,53 % —
mais le **biais**, où LightGBM Poisson domine **tous** les modèles testés sans
exception.

---

## 1. Pourquoi cette étape n'a relancé aucun entraînement

La consigne posait sept questions. L'audit du dépôt montre que six d'entre elles
avaient déjà reçu une réponse expérimentale sur le protocole officiel.

Relancer ces expériences aurait consommé des heures de calcul pour reproduire des
résultats déjà acquis — et aurait contredit le critère d'arrêt §15 de la consigne
elle-même. Le travail de cette étape a donc été de **consolider, vérifier la
comparabilité, et trancher**.

### Tableau d'audit

| Famille | Groupe | Maille | Déjà testé ? | Résultat | Statut |
|---|---|---|---|---|---|
| LightGBM Poisson | A (13) | 15 min | oui — 11 fenêtres | MAE 2,4027 · biais −0,1047 | **RÉFÉRENCE** |
| LightGBM Tweedie 1.1 | A | 15 min | oui — 11 fenêtres | −0,71 % MAE · biais −0,1625 | fermé |
| LightGBM Tweedie 1.3 | A | 15 min | oui — 11 fenêtres | −1,53 % MAE · **biais +80 %** | fermé |
| LightGBM Tweedie 1.5 | A | 15 min | oui — 11 fenêtres | −1,16 % MAE · biais −0,1876 | fermé |
| LightGBM Tweedie 1.7 | A | 15 min | oui — 11 fenêtres | −0,03 % MAE · biais −0,2134 | fermé |
| XGBoost Poisson | A | 15 min | oui — 11 fenêtres | **+5,97 % MAE · 0/11** | fermé |
| CatBoost Poisson | A | 15 min | oui — 11 fenêtres | +4,45 % MAE · 1/11 | fermé |
| HistGradientBoosting | A | 15 min | oui — 11 fenêtres | +10,73 % MAE · 1/11 | fermé |
| Optuna (HPO) | A + C | les 2 | oui — étape 7 | +0,06 % / +0,49 % | fermé (D-061) |
| 5 baselines | tous | les 3 | oui — étape 6a | barre par produit | socle |
| LightGBM Poisson | C (5) | heure | oui — 4 plis | **5/5** · +6,1 % médian | **RÉFÉRENCE** |
| LightGBM 15 min | C (5) | 15 min | oui — 4 plis | **0/5** · −46,4 % | tranché |
| Tweedie | C (5) | heure | non — justifié | Pearson 1,188 ≈ 1 | sans objet |
| Désagrégation ÷4 | C (5) | h→15 min | oui — anti-fuite | profil n'apporte rien | fermé |
| Fusion B + C | B + C | heure | oui | ratio volume 8,4 × 10⁹ | rejeté |
| DeepAR | A (13) | 15 min | code présent, 0 résultat | — | **ouvert** → fermé §7 |

---

## 2. Protocole

| Élément | Groupe A | Groupe C |
|---|---|---|
| Données | `features_15min.parquet` | `features_heure.parquet` |
| Périmètre entraînement | `produits_servis` (13) | `produits_servis` (5) |
| Protocole | 11 fenêtres glissantes de 28 j | 4 plis officiels de 56 j |
| Horizon | t+1 | t+1 |
| Graine | 42 | 42 |
| Arrêt anticipé | `metric: l1` (D-064) | `metric: l1` |
| Hyperparamètres | `modele_lgbm` figés | `modele_lgbm` figés |

### Deux points de méthode qui conditionnent toute la lecture

**D-064 — l'arrêt anticipé commun.** Toute comparaison d'objectifs impose
`metric: l1`. Sous l'arrêt natif, la déviance de Tweedie plafonne tôt — 62
itérations contre 1 610 sous `l1` pour p = 1,7 — et **le verdict s'inversait entre
les deux protocoles**. La règle d'arrêt mesurait alors la règle d'arrêt, pas la loi.

**Le bruit d'exécution — le plancher d'interprétabilité.** LightGBM Poisson a été
mesuré deux fois sur le même protocole, avec les mêmes itérations retenues :
MAE 2,4027 (étape 10) et 2,4218 (étape 12), soit **+0,79 %**. C'est l'échelle de
bruit du dispositif. **Tout gain inférieur n'est pas interprétable**, et chaque
challenger est comparé à la référence de sa propre campagne.

### Les métriques — jamais le MAE seul

| Métrique | Piège si lue seule |
|---|---|
| MAE | favorise l'abstention sur séries creuses |
| MASE | **< 1 atteignable en prédisant zéro** |
| Biais = `mean(prév − réel)` | se lit par sa **distance à zéro** ; négatif = sous-prévision |
| Ratio de volume | détecte les dérives que le MAE masque |

Deux pièges concrets, tous deux rencontrés dans ce projet :

1. **L'abstention.** À 15 min, 82 à 93 % des créneaux du groupe C sont vides : le
   prédicteur zéro obtient un excellent MAE et une valeur métier nulle.
2. **Le ratio de volume.** L'option « fusionner B et C » affichait un MAE de
   **0,006** — apparemment excellent — pour un ratio de volume de **8,4 × 10⁹**.
   Le MAE était minuscule parce que la cible était nulle.

---

## 3. Groupe A — 13 produits, 15 min

### Résultats globaux (11 fenêtres identiques)

| Modèle | MAE | MASE | RMSE | Biais | Δ MAE % | Signal/bruit |
|---|---:|---:|---:|---:|---:|---:|
| **LightGBM Poisson** | 2,4027 | 0,8560 | 5,2296 | **−0,1047** | référence | — |
| LightGBM Tweedie 1.3 | **2,3660** | 0,8442 | **5,1918** | −0,1889 | −1,53 | 0,59 |
| LightGBM Tweedie 1.5 | 2,3748 | 0,8396 | 5,2512 | −0,1876 | −1,16 | 0,65 |
| LightGBM Tweedie 1.1 | 2,3856 | 0,8511 | 5,2107 | −0,1625 | −0,71 | 0,38 |
| LightGBM Tweedie 1.7 | 2,4021 | **0,8363** | 5,3840 | −0,2134 | −0,03 | 0,01 |
| CatBoost Poisson | 2,5294 | 0,9115 | 5,5507 | −0,1179 | +4,45 | 0,72 |
| XGBoost Poisson | 2,5461 | 0,8762 | 5,8231 | −0,1492 | +5,97 | 1,44 |
| HistGradientBoosting | 2,6816 | 0,8609 | 6,6251 | −0,1985 | +10,73 | 0,98 |

### Le biais — le critère décisif

| Modèle | Biais | Distance à zéro |
|---|---:|---:|
| **LightGBM Poisson** | **−0,1047** | **0,1047** |
| CatBoost Poisson | −0,1179 | 0,1179 |
| XGBoost Poisson | −0,1492 | 0,1492 |
| LightGBM Tweedie 1.1 | −0,1625 | 0,1625 |
| LightGBM Tweedie 1.5 | −0,1876 | 0,1876 |
| LightGBM Tweedie 1.3 | −0,1889 | **0,1889 (+80,5 %)** |
| HistGradientBoosting | −0,1985 | 0,1985 |
| LightGBM Tweedie 1.7 | −0,2134 | 0,2134 |

> **LightGBM Poisson détient le meilleur biais de tous les modèles testés.** Tous les
> challengers, sans exception, s'éloignent de zéro — et toujours dans le sens de la
> **sous-prévision**. Pour un objectif de dimensionnement de guichets, sous-prévoir
> davantage se traduit directement en attente client aux heures de pointe.

### Stabilité

| Modèle | Fenêtres gagnées | Signal/bruit |
|---|---|---:|
| LightGBM Tweedie 1.3 | 9 / 11 | 0,59 |
| LightGBM Tweedie 1.5 | 9 / 11 | 0,65 |
| CatBoost Poisson | 1 / 11 | 0,72 |
| HistGradientBoosting | 1 / 11 | 0,98 |
| XGBoost Poisson | **0 / 11** | 1,44 |

Le niveau du MAE est **dominé par la fenêtre, pas par le modèle** : toutes les
courbes montent et descendent ensemble, les fenêtres 8 à 10 étant nettement plus
difficiles pour tous. Le boxplot par modèle montre que **la dispersion
inter-fenêtres d'un seul modèle dépasse l'écart entre modèles**.

### Décision Groupe A

> **LightGBM Poisson conservé.** Aucun challenger n'atteint le seuil de 3 % qui
> rendrait un gain potentiellement significatif ; aucun n'a un signal/bruit > 1 ;
> aucun n'améliore le biais.

---

## 4. Groupe C — 5 produits, maille horaire

> La question 15 min vs 1 h n'est **pas rejouée**. Elle est rappelée parce qu'elle
> conditionne la lecture des métriques.

| Produit | Maille | MAE modèle | Meilleure baseline | Gain |
|---|---|---:|---|---:|
| Virement émis vers un confrère | **heure** | 0,8110 | moyenne_mobile_4s | **+11,1 %** |
| resiliation | **heure** | 0,5625 | moyenne_mobile_4s | **+10,7 %** |
| Alimentation carte Floussy Propre | **heure** | 0,6740 | moyenne_mobile_4s | **+6,1 %** |
| Virement émis vers AWB | **heure** | 0,7580 | zero | **+6,0 %** |
| distribution cash express | **heure** | 0,4687 | zero | **+1,0 %** ⚠️ |

| Maille | Bat la meilleure baseline | Gain médian |
|---|---|---:|
| **heure** | **5 / 5** | **+6,1 %** |
| 15 min | **0 / 5** | −46,4 % |

Ratio de volume : 0,88 à 1,03. Biais : −0,068 à +0,020. Arrêt anticipé sain
(171 à 229 itérations sur les 4 plis).

### Pourquoi Tweedie n'est pas lancé sur le groupe C

C'est un choix argumenté, pas une omission :

| Élément | Mesure | Lecture |
|---|---|---|
| Variance de Pearson à l'heure | **1,188** | 1,000 attendu sous Poisson — quasi conforme |
| Var/moy des 5 produits | **1,31 à 1,70** | le régime le plus proche de Poisson du catalogue |
| Contraste : Pearson à 15 min | ≈ 31 | c'est **là** que la question se posait, et elle est tranchée |

Le rapport 6b conclut textuellement : « À cette maille, **rien ne plaide pour
Tweedie**. » Un point important sur cette surdispersion à 15 min : elle **n'est pas
structurelle**. La valeur de ≈ 31 est portée par **une seule fenêtre sur onze** —
celle de l'événement de mars 2026 — et la médiane des fenêtres est de l'ordre de 2.

### Décision Groupe C

> **LightGBM Poisson horaire conservé, inchangé.** Restitution 15 min possible par
> **clé uniforme (÷4)** — méthode démontrée : les 5 produits sont statistiquement
> uniformes intra-heure (χ², p = 0,065 à 0,768), et le profil appris n'apporte rien
> (−0,53 % à +0,48 %, sans signe stable).

### Réserves nommées

- **`distribution cash express`** : marge de +1,0 % seulement contre le prédicteur
  zéro. Le membre le plus fragile ; sa décision tient, mais n'est pas démontrée au
  sens statistique.
- **`Alimentation carte Floussy Propre`** : densité horaire ×4 du pli 1 au pli 4.
  Ses quatre plis ne mesurent pas la même série. Son verdict de maille reste
  cohérent pli par pli.

---

## 5. Groupe B — 2 produits

L'analyse conduit à une conclusion qui **sort du cadre d'une sélection de modèle**.

### Fait n°1 — les deux produits sont une seule série

| Mesure | Valeur |
|---|---|
| Créneaux comparables | 53 240 |
| **Valeurs identiques** | **53 240 — 100,0000 %** |
| Valeurs différentes | **0** |
| Corrélation de Pearson | **1,0000000000** |
| Les `NA` tombent aux mêmes lignes | oui |

Ce ne sont pas deux séries corrélées : ce sont **deux faces comptables d'une même
transaction**. Il n'y a **qu'une série** à modéliser, pas deux.

### Fait n°2 — cette série est éteinte

Rupture datée au **2025-10-20** (ni le 08/10 de l'EDA, ni le 16/11 du diagnostic
MM30 — les deux hypothèses initiales étaient fausses). Transition brutale, sans
décroissance.

| Période | Transactions/jour |
|---|---:|
| 3 premiers mois du développement | 9,2 |
| 3 derniers mois du développement | **0,0** |

**Les 4 plis officiels commencent tous après la rupture** (pli 1 : 2025-10-06).
Le groupe B n'est donc **pas évaluable** sur le protocole officiel.

### Fait n°3 — la preuve expérimentale

L'option « fusionner B et C » a été réellement testée :

| Pli | MAE | Ratio de volume |
|---:|---:|---:|
| 1 | 0,195 | 1,25 |
| 2 | 0,027 | 2,74 |
| 3 | 0,008 | 10,01 |
| 4 | **0,006** | **8,4 × 10⁹** |

Le MAE **diminue** pli après pli et paraît excellent ; le ratio de volume **diverge
de neuf ordres de grandeur**. Le MAE est minuscule parce que la cible est nulle.

### Conclusion et proposition

> **Aucun modèle ML n'est adapté à une série éteinte.** Ce n'est pas une limite des
> modèles testés, c'est une propriété de la donnée.
>
> **Proposition : sortir le groupe B de la Classe 1**, avec une règle de gestion
> non-ML :
>
> 1. **Prévision = 0** pour les deux libellés, avec mention explicite « produit
>    inactif depuis le 2025-10-20 » — et non « prévision nulle », qui serait lue
>    comme un résultat de modèle.
> 2. **Surveillance de reprise** : suivi mensuel du volume ; si une reprise durable
>    est constatée, le produit est ré-instruit avec le protocole du groupe C.
> 3. **Signaler la redondance à l'équipe source** : deux libellés portant exactement
>    les mêmes valeurs comptent double dans toute moyenne non pondérée par produit.
>
> **Cette proposition n'est pas appliquée.** Le reclassement d'un produit hors de la
> Classe 1 est une décision de périmètre, qui relève de l'encadrant. Aucune ligne de
> `config.yaml` n'a été modifiée.

---

## 6. Les quatre leviers d'amélioration — tous épuisés

C'est ce faisceau, plus que chaque expérience prise isolément, qui rend la
conclusion robuste.

| Levier | Expérience | Résultat | Statut |
|---|---|---|---|
| **Hyperparamètres** | Optuna, étape 7 | +0,06 % (15 min) / +0,49 % (h) | **épuisé** (D-061) |
| **Variables** | ablations 8.4, ratios, dynamique | aucun apport (C/C/D) | **saturé** — 3 expériences indépendantes |
| **Loi (objectif)** | balayage complet de p, 11 fenêtres | écrasement vers zéro | **fermé** — verdict B |
| **Implémentation** | XGBoost, CatBoost, HistGB | +4,45 % à +10,73 % | **fermé** — le booster n'est pas un levier |
| **Calendrier** | Ramadan × créneau | **+1,95 % en régime Ramadan** | **seul levier ouvert** |

> **Le fait le plus instructif du projet.** Quatre leviers sur cinq sont fermés, et
> le seul qui ait produit un gain se situe **là où la théorie le prédisait** :
> l'interaction Ramadan × créneau. Les gains restants sont **calendaires, pas
> algorithmiques** — changer de famille de modèles ne peut pas les atteindre.

---

## 7. Réponses aux questions posées

### Pourquoi LightGBM ?

Parce que les trois alternatives de boosting mesurées sur le protocole officiel
dégradent toutes le MAE — XGBoost +5,97 %, CatBoost +4,45 %, HistGB +10,73 % — et
perdent 10 ou 11 fenêtres sur 11. **L'implémentation du booster n'est pas un
levier.** LightGBM apporte en outre les catégorielles natives (`produit` sans
one-hot), l'objectif Poisson, et une importance de variables exploitable.

### Pourquoi Poisson ?

Parce qu'il détient **le meilleur biais de tous les modèles testés** (−0,1047) et
qu'il produit des comptages positifs calibrés en volume. À la maille horaire, la
variance de Pearson vaut 1,188 — pratiquement l'espérance théorique sous Poisson.

### Pourquoi pas Tweedie ?

Trois raisons convergentes :

1. Le gain de −1,53 % (p = 1,3, le meilleur) a un **signal/bruit de 0,59 < 1** :
   l'écart moyen est plus petit que sa propre dispersion inter-fenêtres, et vaut à
   peine le double du bruit d'exécution (+0,79 %).
2. Ce gain se paie par une **aggravation du biais de +80 %**, sur **10 produits sur
   13**, dans le sens de la sous-prévision.
3. Le balayage complet de `p` montre un biais dégradé pour **tout** `p` : ce n'est
   pas un mauvais réglage, c'est la loi qui écrase les prévisions vers zéro.

### Pourquoi pas XGBoost ?

Testé sur les 11 mêmes fenêtres avec l'objectif `count:poisson` et les mêmes
variables : **+5,97 % de MAE, +11,35 % de RMSE, 0 fenêtre gagnée sur 11**, et un
biais dégradé (−0,1492). C'est le seul modèle dont le signal/bruit dépasse 1 (1,44)
— et c'est dans le sens de la dégradation.

### Quels modèles statistiques ont été considérés ?

Cinq baselines, dans leur rôle correct de **barre à franchir** :
`zero`, `persistance`, `moyenne_mobile_4s` (barre métier de référence),
`naif_saisonnier`, `lissage_exponentiel` (SES).

**Croston / SBA a été explicitement écarté, et non par réflexe.** Croston décompose
une demande intermittente en **intervalle** entre événements et **taille** des
événements ; il apporte quelque chose quand la taille est variable et informative.
Ce n'est pas notre problème : sur nos séries la taille d'un événement est **quasi
constante** (1 à 2 transactions par créneau non nul), et le seul paramètre
réellement variable est le **taux d'occurrence** — précisément ce qu'une régression
de Poisson modélise directement, avec une meilleure calibration du volume. Croston
ne produit en outre ni comptage entier calibré, ni ratio de volume interprétable, et
ne peut exploiter ni le panel multi-produits ni les variables calendaires qui
portent le signal.

### Quels modèles ont été fermés sans test, et pourquoi ?

| Modèle | Justification |
|---|---|
| **Tweedie sur groupe C** | Pearson 1,188 ≈ 1 ; var/moy 1,31–1,70. Aucune surdispersion à justifier le test, sur la maille où l'argument est le plus faible |
| **Croston / SBA** | Taille d'événement quasi constante : le problème est le taux, que Poisson traite mieux (voir ci-dessus) |
| **ARIMA / SARIMA** | Résidus gaussiens inadaptés à 82–93 % de zéros ; univarié, donc incapable d'exploiter le panel et le calendaire |
| **Prophet** | Conçu pour des séries journalières lisses ; à 15 min sur des comptages sparses, produit des prévisions négatives |
| **Random Forest** | Pas d'objectif Poisson natif ; les 4 boosters ont déjà échoué |
| **DeepAR / RNN** | Voir ci-dessous |
| **Un modèle par produit** | Option D instruite et rejetée : produits homogènes, `produit` en catégorielle les différencie déjà, coût ×5 pour bénéfice nul |

**DeepAR — la seule branche que l'audit a trouvée ouverte** (code présent, aucun
résultat produit). Elle est fermée **par argument, et ce statut est affiché comme
tel** :

1. Le préalable empirique manque : quatre implémentations de boosting ont été
   évaluées, les trois challengers dégradent de +4,45 % à +10,73 %.
2. Le diagnostic pointe ailleurs : le seul gain mesuré du projet est **calendaire**.
   Un modèle séquentiel profond ne répond à aucune hypothèse formulée sur ces séries.
3. Le compromis coût/interprétabilité est défavorable : le projet exige un ratio de
   volume, un biais lisible et une importance de variables exploitable.

Si un travail ultérieur produit les artefacts DeepAR sur les 11 mêmes fenêtres, le
notebook `comparaison_modeles_15min.ipynb` les intègre sans réécriture (format
documenté dans son §8). **Aucune valeur n'est inventée.**

### Quel modèle final pour chaque groupe ? Combien au total ?

**Deux modèles ML.** Modèle 1 : LGBM 15 min Poisson, 13 produits du groupe A.
Modèle 2 : LGBM horaire Poisson, 5 produits du groupe C. Le groupe B n'en ajoute
aucun.

---

## 8. Architecture finale

```
                          CLASSE 1 — ML ADAPTÉ
                            (18 produits ML)
                                   |
              +--------------------+--------------------+
              |                                         |
              v                                         v
     MODÈLE 1 : LGBM 15 min                    MODÈLE 2 : LGBM horaire
     objectif poisson                          objectif poisson
     périmètre = produits_servis               périmètre = produits_servis
     13 produits                               5 produits
              |                                         |
              v                                         v
        Sous-groupe A                            Sous-groupe C
        maille service 15 min                    maille service 1 h
                                                 (15 min = clé uniforme ÷4)
        retrait                                  Virement émis vers un confrère
        versement propre                         Virement émis vers AWB
        versement tiers                          resiliation
        mobile to mobile ém./réc.                distribution cash express
        mobile to mobile ém./réc. Confrère       Alimentation carte Floussy Propre
        CMI TO WALLET
        Paiment facture                    - - - - - - - - - - - - - - - -
        payement binga                     Sous-groupe B (2 produits)
        emission cash express              série unique + éteinte 2025-10-20
        Micro Paiement - Pmt com. ém./réc. → règle non-ML, sortie proposée
                                           → décision encadrant

     NOMBRE TOTAL DE MODÈLES ML : 2
```

### Modèle 1

- **Groupe** : A (sous-groupe dense)
- **Produits** : 13 — retrait, versement propre, versement tiers, mobile to mobile
  émission/réception, mobile to mobile émission/réception Confrère, CMI TO WALLET,
  Paiment facture, payement binga, emission cash express, Micro Paiement -
  Paiement commerçant émission/réception
- **Maille** : 15 min (apprentissage et service)
- **Objectif** : `poisson`
- **Périmètre d'entraînement** : `produits_servis` (D-059)
- **Features** : les 47 variables validées — décalages `lag_1,2,3,4,96,672,1344`,
  fenêtres glissantes `moy_*`/`ect_*` (4, 24, 96, 672), variables temporelles et
  calendaires, `produit` et `regime_tarifaire` en catégorielles natives
- **Justification** : meilleur biais de tous les modèles testés (−0,1047) ;
  MASE 0,856 ; aucun des 7 challengers n'atteint le seuil de significativité

### Modèle 2

- **Groupe** : C (sous-groupe intermédiaire)
- **Produits** : 5 — Virement émis vers un confrère, Virement émis vers AWB,
  resiliation, distribution cash express, Alimentation carte Floussy Propre
- **Maille** : 1 h en apprentissage ; service 1 h, restitution 15 min possible par
  clé uniforme ÷4
- **Objectif** : `poisson`
- **Périmètre d'entraînement** : `produits_servis` (D-059)
- **Features** : les 43 variables du jeu horaire. Ventilation par famille mesurée en
  6b : fenêtres 48,8 % · décalages 33,0 % · temporelles 14,4 % · `produit` 2,2 % ·
  calendaires 1,7 %
- **Justification** : 5/5 produits battent leur meilleure baseline (+6,1 % médian) ;
  Pearson 1,188 ≈ 1 rend Tweedie sans objet ; ratio de volume 0,88–1,03

### Tableau final

| Groupe | Produits | Maille | Modèle | Objectif | Baseline de référence | Gain | Décision |
|---|---|---|---|---|---|---|---|
| A | 13 denses | 15 min | LightGBM | poisson | moyenne_mobile_4s | MASE 0,856 · biais −0,105 | **RETENU** |
| C | 5 intermédiaires | 1 h | LightGBM | poisson | moyenne_mobile_4s | 5/5 · +6,1 % médian | **RETENU** |
| B | 2 (1 série réelle) | — | règle non-ML | — | — | série éteinte | **SORTIE proposée** |

### Modèles rejetés

| Modèle | Groupe | Résultat | Pourquoi rejeté |
|---|---|---|---|
| LightGBM Tweedie (p = 1,1/1,3/1,5/1,7) | A | −1,53 % MAE au mieux | Gain sous le bruit (S/B 0,59) et biais dégradé de +80 % sur 10/13 produits |
| XGBoost Poisson | A | +5,97 % MAE, 0/11 | Dégrade MAE, MASE, RMSE et biais simultanément |
| CatBoost Poisson | A | +4,45 % MAE, 1/11 | Dégrade toutes les métriques ; coût de calcul supérieur |
| HistGradientBoosting | A | +10,73 % MAE, 1/11 | La plus forte dégradation mesurée |
| Optuna (HPO) | A + C | +0,06 % / +0,49 % | Deux ordres de grandeur sous la dispersion inter-plis (D-061) |
| Tweedie sur groupe C | C | non lancé | Pearson 1,188 ≈ 1 : aucune surdispersion |
| Croston / SBA | A + C | non lancé | Taille quasi constante : le problème est le taux |
| ARIMA / SARIMA / Prophet | A + C | non lancé | Résidus gaussiens inadaptés à 82–93 % de zéros |
| Random Forest | A | non lancé | Pas d'objectif Poisson natif |
| DeepAR / RNN | A | non lancé | Aucune hypothèse ne le motive ; coût et opacité |
| Modèle par produit | C | instruit, rejeté | Produits homogènes ; coût ×5 pour bénéfice nul |
| Fusion B + C | B + C | testé | Ratio de volume 8,4 × 10⁹ au pli 4 |

---

## 9. Limites

| # | Limite | Portée |
|---|---|---|
| 1 | **Aucun écart n'est statistiquement significatif** | Les seuils (< 1 %, 1–3 %, > 3 %) sont des règles pratiques, pas des tests. C'est d'ailleurs l'argument central pour garder le modèle le plus simple |
| 2 | **Couverture inégale des artefacts** | Tweedie 1.1/1.5/1.7 et XGBoost n'ont qu'un résultat global : pas de détail par fenêtre ni par produit |
| 3 | **Deux campagnes, deux références** | +0,79 % entre deux exécutions du *même* modèle fixe le plancher d'interprétabilité |
| 4 | **Protocoles différents entre A et C** | 11 fenêtres vs 4 plis : les deux groupes ne sont pas comparables entre eux |
| 5 | **L'arrêt anticipé consomme la validation** | Les MAE de validation sont légèrement optimistes ; affecte toutes les configurations identiquement |
| 6 | **Moyenne non pondérée** | Un produit de 500 transactions pèse autant qu'un produit de 100 000 ; les Micro Paiement, identiques, comptent double |
| 7 | **Le groupe C n'a jamais été évalué sur le test scellé** | Contrairement au groupe A. Sa performance de test est inconnue |
| 8 | **`Floussy Propre` viole la stationnarité** | Densité ×4 entre pli 1 et pli 4 |
| 9 | **`distribution cash express` : marge de +1,0 %** | Le membre le plus fragile du groupe C |
| 10 | **DeepAR fermé sans mesure** | Argument, pas expérience. Statut affiché comme tel |
| 11 | **Les performances de validation NE SONT PAS les performances finales** | Le test scellé sera ouvert à la toute dernière étape |

---

## 10. Ce qui reste à faire avant le test final

| Ordre | Action | Criticité |
|---:|---|---|
| 1 | **Arbitrage encadrant sur le groupe B** — valider la sortie de Classe 1 et la règle non-ML, ou demander un traitement différent | **BLOQUANT** |
| 2 | **Signaler les doublons comptables** — Paiement Commerçant ém./réc. et les Micro Paiement sont identiques bit à bit : ils comptent double dans toute moyenne | important |
| 3 | **Décider de la restitution 15 min du groupe C** — la clé uniforme ÷4 est démontrée, mais son service relève du besoin métier | métier |
| 4 | **Trancher les décisions en attente** — changement d'heure, calendrier à corriger, batch « Virement reçu » | important |
| 5 | **Verrouiller l'architecture** — aucune modification de modèle après l'ouverture du test | **BLOQUANT** |
| 6 | **Réentraîner sur tout le développement** — 2025-01-01 → 2026-05-17, avec les itérations retenues | technique |
| 7 | **Ouvrir le test scellé — UNE SEULE FOIS** — 2026-05-18 → 2026-07-27. Aucune sélection, aucun réglage ne doit suivre | **FINAL** |

---

## 11. Conclusion

> **LightGBM Poisson reste le meilleur compromis, et aucun autre modèle n'apporte
> une amélioration suffisamment robuste pour justifier sa complexité.**

Ce n'est pas un résultat par défaut. Il repose sur :

- **8 configurations** comparées sur 11 fenêtres identiques (groupe A) ;
- **16 entraînements** sur 4 plis officiels (groupe C) ;
- **4 leviers d'amélioration** systématiquement explorés et épuisés ;
- **12 familles de modèles** fermées, dont 6 par mesure et 6 par argument
  statistique explicite.

Le critère qui tranche n'est pas le MAE — sur lequel Tweedie 1.3 gagne — mais le
**biais**, où LightGBM Poisson domine tous les modèles testés sans exception. Pour
un objectif de dimensionnement de guichets, une prévision légèrement moins précise
mais bien calibrée vaut mieux qu'une prévision plus précise qui sous-estime
systématiquement l'affluence.

**Nombre total de modèles ML finaux : 2.**

> **Rappel final.** Aucune des performances citées dans ce rapport n'est une
> performance de test. Le jeu scellé (2026-05-18 → 2026-07-27) n'a pas été ouvert et
> ne le sera qu'après verrouillage de l'architecture et des modèles.

---

## Annexe — Reproductibilité

| Élément | Valeur |
|---|---|
| Notebook | `notebooks/selection_modeles_finaux.ipynb` (56 cellules, exécuté sans erreur) |
| Générateur | `notebooks/build_selection_modeles.py` |
| Figures | `reports/figures/selection_*.png` (7 figures) |
| Graine | 42 |
| `config/config.yaml` | **non modifié** |
| Plis officiels | **non modifiés** |
| `charger_test()` | **jamais appelé** |
| Garde-fou exécuté | dernière date de validation 2026-05-17 < 2026-05-18 ✓ |

Sources des chiffres, toutes traçables par la colonne `source` des artefacts :

- `data/processed/comparaison_modeles_15min_global.csv` (10 lignes)
- `data/processed/comparaison_modeles_15min_fenetres.csv` (55 lignes)
- `data/processed/comparaison_modeles_15min_produits.csv` (65 lignes)
- `_exp_sgC/verdict_maille.csv`, `_exp_sgC/par_pli.csv`
- `reports/comparaison_globale_modeles_15min.md`
- `reports/comparaison_objectifs_poisson_tweedie.md`
- `reports/modelisation_sous_groupe_C.md`
- `reports/analyse_paiement_commercant_emission.md`
- `reports/analyse_paiement_commercant_reception.md`
