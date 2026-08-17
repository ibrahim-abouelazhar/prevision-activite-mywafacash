# TESTER — « Alimentation carte Floussy Tier »

**Phase : TESTER** (méthodologie COMPRENDRE → ANALYSER → TESTER → DÉCIDER).
Rapport amont : [`analyse_floussy_tier.md`](analyse_floussy_tier.md).

Maille testée : **jour uniquement**. Trois stratégies, aucune autre.
Aucun fichier officiel modifié, aucun Optuna, `charger_test()` jamais appelé,
test scellé (`date >= 2026-05-18`) resté fermé.

---

## 1. Objectif

Une seule question :

> FLOUSSY TIER possède-t-il une structure prédictive réellement exploitable, ou
> son comportement est-il entièrement décrit par un processus de Poisson sans
> mémoire ?

Il ne s'agit pas de trouver un gagnant. Une conclusion négative est un résultat
valide et sera assumée telle quelle.

---

## 2. Protocole

### Données

- Série journalière du produit, reconstruite depuis `data/processed/panel_15min.parquet`
  par somme des 96 créneaux — **développement uniquement** (`date < 2026-05-18`).
- 502 jours, **2025-01-01 → 2026-05-17**, volume total **103 transactions**.
- Contrôle : `donnee_suspecte.sum() == 0` — aucun créneau masqué sur ce produit,
  tous les zéros sont observés.
- Grille journalière vérifiée **contiguë et sans trou** (`assert` sur
  `pd.date_range`). C'est ce qui autorise ici un `shift` positionnel, interdit à
  15 min (cf. l'avertissement de `src/models/baseline.py::decalage_temporel`).

### Plis

Obtenus par `generer_plis(config, df)` — **strictement inchangés**, stratégie
`fenetre_extensible` de `config.yaml`.

| Pli | Train | Val | Jours train | Vol. train | Vol. val | Jours actifs val |
|---|---|---|---:|---:|---:|---:|
| 1 | 2025-01-19 → 2025-10-05 | 2025-10-06 → 11-30 | 260 | 10 | **7** | 7 |
| 2 | 2025-01-19 → 2025-11-30 | 2025-12-01 → 2026-01-25 | 334 | 18 | **14** | 11 |
| 3 | 2025-01-19 → 2026-01-25 | 2026-01-26 → 03-22 | 390 | 32 | **45** | 27 |
| 4 | 2025-01-19 → 2026-03-22 | 2026-03-23 → 05-17 | 446 | 77 | **26** | 19 |

**Plis 3 et 4 = décision. Plis 1 et 2 = contrôle**, rapportés mais exclus de
toute conclusion (7 et 14 transactions de validation).

### Métriques

MAE, RMSE, biais moyen, **biais signé** `(Σŷ−Σy)/Σy`, **ratio de volume** `Σŷ/Σy`,
**déviance de Poisson** (implémentation officielle
`src/evaluation/metrics.py::deviance_poisson`), couverture des intervalles 80 %
et 95 % pour V3, et jours `y>0` correctement anticipés.

**MASE exclu de la décision**, conformément à la consigne. Statut officiel
calculé pour documentation via `denominateur_mase()` :

| Pli | Dénominateur MASE (train) | Statut officiel |
|---|---:|---|
| 1 | 0,0331 | **instable** |
| 2 | 0,0826 | **instable** |
| 3 | 0,1175 | exploitable |
| 4 | 0,2255 | exploitable |

*Correction utile par rapport à l'analyse amont* : celle-ci rapportait des
dénominateurs calculés sur la **validation** à la maille 15 min (0,0024–0,0156,
4 plis instables). Calculé selon la convention officielle — MAE du naïf
saisonnier **sur l'entraînement**, à la maille **jour** — le dénominateur est
exploitable sur les plis 3 et 4. Cela ne change pas la décision d'exclure le
MASE (les plis 1 et 2 restent instables, et le MASE resterait dominé par la
prédiction nulle), mais la raison est plus étroite qu'annoncé : ce n'est pas
« instable sur les 4 plis », c'est **instable sur les 2 plis déjà écartés**.

---

## 3. Description des trois méthodes

### V1 — `zero`
`ŷ_t = 0` sur chaque jour de validation. Convention officielle
(`baseline.prediction_zero`). Référence de vacuité.

### V2 — moyenne mobile 28 jours

La consigne demande de réutiliser la logique officielle plutôt que d'inventer
une définition. **Or les deux ne coïncident pas**, et le signaler est
nécessaire :

- **V2a — `moyenne_mobile_4s`, convention OFFICIELLE.** À la maille jour,
  `periode_saisonniere = 7` et `cycles_moyenne_mobile = 4`, donc la baseline
  officielle est la moyenne de **J-7, J-14, J-21, J-28** — quatre occurrences du
  **même jour de semaine**. Fonction officielle `prediction_moyenne_mobile()`
  appelée telle quelle.
- **V2b — moyenne mobile 28 jours PLATE.** Lecture littérale de la consigne :
  `shift(1).rolling(28).mean()`, moyenne des 28 jours calendaires précédents.

Les deux sont rapportées. V2a couvre 28 jours civils mais n'utilise que 4 points ;
V2b en utilise 28. Aucune donnée de validation n'entre dans l'une ni l'autre
(`shift(1)` strict, ou décalages ≥ 7 jours).

### V3 — Poisson à intensité constante
λ estimé **uniquement sur le train**, sur ses **90 derniers jours**, comme le
recommandait l'analyse. `ŷ_t = λ` pour chaque jour de validation. Intervalles de
prédiction Poisson équi-queues à 80 % et 95 % via `scipy.stats.poisson.ppf`.

- La fenêtre de 90 jours est réalisable sans difficulté (le train le plus court
  fait 260 jours). Elle **n'a pas été modifiée** pour améliorer les résultats.
- Variante de contrôle **V3ctl** (λ sur le train complet) rapportée pour montrer
  l'effet du choix de fenêtre, **et non retenue pour décider**.

---

## 4. Résultats par pli

### Prévisions ponctuelles

| Pli | Méthode | Vol. réel | Vol. prévu | MAE | RMSE | Biais signé | Ratio vol. | Déviance | Jours y>0 anticipés |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | V1 zero | 7 | 0,00 | **0,1250** | 0,3536 | −1,000 | 0,00 | 4,931 | 0 / 7 |
| 1 | V2a mm4s | 7 | 3,50 | 0,1339 | 0,3062 | −0,500 | 0,50 | 2,244 | 2 / 7 |
| 1 | V2b mm28j | 7 | 4,46 | 0,1779 | 0,3311 | −0,362 | 0,64 | 1,129 | 0 / 7 |
| 1 | V3 Poisson 90j | 7 | 4,36 | 0,1833 | 0,3341 | −0,378 | 0,62 | **0,544** | 0 / 7 |
| **2** | V1 zero | 14 | 0,00 | **0,2500** | 0,5976 | −1,000 | 0,00 | 10,010 | 0 / 11 |
| 2 | V2a mm4s | 14 | 11,25 | 0,3705 | 0,5815 | −0,196 | 0,80 | 3,432 | 2 / 11 |
| 2 | V2b mm28j | 14 | 11,00 | 0,3750 | 0,5494 | −0,214 | 0,79 | **0,879** | 0 / 11 |
| 2 | V3 Poisson 90j | 14 | 5,60 | 0,3107 | 0,5632 | −0,600 | 0,40 | 1,000 | 0 / 11 |
| **3** | V1 zero | 45 | 0,00 | **0,8036** | 1,3161 | −1,000 | 0,00 | 32,732 | 0 / 27 |
| 3 | V2a mm4s | 45 | 37,50 | 0,8125 | 1,1180 | −0,167 | 0,83 | 7,617 | 18 / 27 |
| 3 | V2b mm28j | 45 | 39,79 | 0,8597 | 1,0790 | **−0,116** | **0,88** | **1,507** | 23 / 27 |
| 3 | V3 Poisson 90j | 45 | 13,07 | 0,8119 | 1,1881 | −0,710 | 0,29 | 2,233 | 0 / 27 |
| **4** | V1 zero | 26 | 0,00 | **0,4643** | 0,8660 | −1,000 | 0,00 | 18,680 | 0 / 19 |
| 4 | V2a mm4s | 26 | 32,50 | 0,6696 | 0,8864 | +0,250 | 1,25 | 4,720 | 12 / 19 |
| 4 | V2b mm28j | 26 | 30,46 | 0,6473 | **0,7595** | +0,172 | 1,17 | 1,159 | 8 / 19 |
| 4 | V3 Poisson 90j | 26 | 34,22 | 0,6607 | 0,7457 | +0,316 | 1,32 | **1,116** | 19 / 19 |

*Note sur la colonne « jours y>0 anticipés » : critère « prévision ≥ 0,5 »,
c'est-à-dire ce que le modèle prédirait après arrondi à l'entier. V3 au pli 4 a
λ = 0,611 ≥ 0,5, donc il « anticipe » les 56 jours — dont les 19 actifs. Le
chiffre 19/19 est un artefact du seuil, pas une performance : le modèle prédit la
même valeur partout et ne discrimine rien. Cette colonne est donc informative,
jamais décisive.*

### Couverture des intervalles Poisson

| Pli | λ (90 j) | IC 80 % | Couverture obs. | Masse théorique | IC 95 % | Couverture obs. | Masse théorique |
|---|---:|---|---:|---:|---|---:|---:|
| 1 | 0,0778 | [0 ; 0] | 87,5 % | 92,5 % | [0 ; 1] | 100,0 % | 99,7 % |
| 2 | 0,1000 | [0 ; 0] | 80,4 % | 90,5 % | [0 ; 1] | 94,6 % | 99,5 % |
| **3** | 0,2333 | [0 ; 1] | **80,4 %** | 97,7 % | [0 ; 1] | **80,4 %** | 97,7 % |
| **4** | 0,6111 | [0 ; 2] | **98,2 %** | 97,6 % | [0 ; 2] | **98,2 %** | 97,6 % |

---

## 5. Tableau comparatif global

### Plis 3 + 4 — base de décision

| Méthode | n | Vol. réel | Vol. prévu | MAE | RMSE | Biais signé | Ratio vol. | Déviance |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **V1 zero** | 112 | 71 | 0,00 | **0,6339** | 1,1140 | −1,000 | 0,00 | 25,706 |
| V2a mm4s officielle | 112 | 71 | 70,00 | 0,7411 | 1,0089 | −0,014 | 0,986 | 6,168 |
| V2b mm28j plate | 112 | 71 | 70,25 | 0,7535 | **0,9330** | **−0,011** | **0,989** | **1,333** |
| V3 Poisson 90j | 112 | 71 | 47,29 | 0,7363 | 0,9919 | −0,334 | 0,666 | 1,674 |
| *V3ctl train complet* | 112 | 71 | 14,26 | 0,6631 | 1,0551 | −0,799 | 0,201 | 2,511 |

### Plis 1 + 2 — contrôle, exclus de la décision

| Méthode | Vol. réel | Vol. prévu | MAE | RMSE | Biais signé | Déviance |
|---|---:|---:|---:|---:|---:|---:|
| V1 zero | 21 | 0,00 | **0,1875** | 0,4910 | −1,000 | 7,470 |
| V2a mm4s | 21 | 14,75 | 0,2522 | 0,4647 | −0,298 | 2,838 |
| V2b mm28j | 21 | 15,46 | 0,2765 | 0,4536 | −0,264 | 1,004 |
| V3 Poisson 90j | 21 | 9,96 | 0,2470 | 0,4630 | −0,526 | **0,772** |

Le classement est **identique** sur les plis de contrôle et de décision : zéro
gagne au MAE partout, V2b/V3 gagnent à la déviance partout. C'est un point de
robustesse, non une validation des plis 1-2.

---

## 6. Analyse MAE / RMSE / biais / volume

**Le MAE désigne `zero` sur les quatre plis, sans exception.** C'était prévu par
l'analyse : avec 85,5 % de jours nuls, la médiane conditionnelle est nulle et
`zero` est l'optimum du MAE. Ce résultat ne mesure rien d'autre que la rareté du
produit. Il est publié pour transparence, il n'est pas un critère.

**Le RMSE inverse le classement.** V2b (0,933) et V3 (0,992) battent `zero`
(1,114) sur les plis 3+4. Le RMSE vise la moyenne conditionnelle, pas la médiane ;
il récompense donc les méthodes qui produisent un niveau non nul. L'écart reste
modeste (−16 % pour V2b).

**Le biais et le volume départagent nettement.**

| Méthode | Ratio de volume (plis 3+4) | Lecture |
|---|---:|---|
| V1 zero | **0,00** | Prévoit 0 transaction sur 71 réelles. Inutilisable pour tout dimensionnement. |
| V2a mm4s | 0,986 | Volume correct |
| V2b mm28j | **0,989** | Volume correct |
| V3 Poisson 90j | 0,666 | Sous-estime d'un tiers |

C'est le seul angle sous lequel `zero` est disqualifié : un ratio de volume de
0,00 signifie qu'aucune ressource ne serait dimensionnée. Mais il faut immédiatement
tempérer : **le volume total agrégé est un résultat de compensation, pas de
prévision.** V2b affiche 0,989 sur les plis 3+4 parce que −11,6 % au pli 3 et
+17,2 % au pli 4 se compensent presque exactement. Pli par pli, l'erreur de
volume reste de 12 à 25 %.

**V3 sous-estime le volume de 33 %** parce que λ est estimé sur les 90 derniers
jours du train et que le niveau bouge : au pli 3, λ = 0,233 contre 0,804 réalisé
en validation (ratio 3,44) ; au pli 4, λ = 0,611 contre 0,464 (ratio 0,76). La
fenêtre de 90 jours est en retard sur un produit dont le niveau monte puis
redescend. **Cette fenêtre n'a pas été modifiée** pour corriger ce défaut : la
variante de contrôle V3ctl (train complet) est bien pire encore (ratio 0,20).

---

## 7. Analyse de la déviance de Poisson

C'est le juge principal, et l'écart est considérable.

| Méthode | Déviance plis 3+4 | Rapport à `zero` |
|---|---:|---:|
| V1 zero | **25,706** | — |
| V2a mm4s | 6,168 | ÷ 4,2 |
| V3 Poisson 90j | 1,674 | **÷ 15,4** |
| V2b mm28j | **1,333** | **÷ 19,3** |

Test de robustesse par bootstrap (10 000 rééchantillonnages des différences
jour à jour, plis 3+4) sur le gain de déviance de V3 face à V1 :

> gain moyen **24,03**, IC 95 % **[17,71 ; 31,02]** — strictement positif.

La déviance de `zero` est en réalité une **valeur de pénalité**, pas une mesure :
elle est portée par le plancher numérique `PLANCHER_DEVIANCE = 1e-9` appliqué
avant `log(prevu)`. Un modèle qui prédit 0 là où une transaction survient reçoit
une pénalité arbitrairement grande. Le rapport ÷19 ne doit donc **pas** être lu
comme « V2b est 19 fois meilleur » ; il doit être lu comme : **`zero` est
disqualifié en tant que modèle probabiliste**, ce qui est vrai et important, mais
qui était déjà acquis (P(y>0) = 0 est un énoncé faux, pas une prévision).

Entre les méthodes réellement candidates, l'écart est plus sobre : 1,333 (V2b)
contre 1,674 (V3), soit 20 % — sur 112 jours et 71 transactions.

---

## 8. Couverture des intervalles 80 % / 95 %

C'est ici que se joue la question de la calibration, et le résultat est
**nuancé, pas positif**.

**Constat structurel : à ces intensités, les intervalles de Poisson sont
inévitablement dégénérés.** Avec λ = 0,61, l'intervalle discret à 80 % le plus
serré est [0 ; 2], qui porte une masse théorique de **97,6 %**, pas 80 %. Il est
impossible de construire un intervalle à 80 % exact sur un comptage aussi faible :
le support est trop grossier. Les couvertures 80 % et 95 % sont **identiques**
sur les plis 3 et 4 pour cette raison — le même intervalle sert aux deux niveaux.

| Pli | Nominal 80 % | Observé | Théorique | Nominal 95 % | Observé | Théorique |
|---|---|---:|---:|---|---:|---:|
| 3 | [0 ; 1] | **80,4 %** | 97,7 % | [0 ; 1] | **80,4 %** | 97,7 % |
| 4 | [0 ; 2] | **98,2 %** | 97,6 % | [0 ; 2] | **98,2 %** | 97,6 % |

Lecture correcte : il faut comparer l'observé au **théorique**, pas au nominal.

- **Pli 4 : 98,2 % observé contre 97,6 % théorique — calibration excellente.**
- **Pli 3 : 80,4 % observé contre 97,7 % théorique — sous-couverture nette de
  17 points.** L'intervalle rate 11 jours sur 56. Ce n'est pas du bruit.

Pour dépasser la limite des intervalles discrets, j'ai calculé des mesures de
calibration continues :

| Pli | λ | Moy. obs. | CRPS Poisson | CRPS `zero` | Log-score | KS sur PIT randomisé | P(y=0) obs. / Poisson | P(y≥2) obs. / Poisson |
|---|---:|---:|---:|---:|---:|---:|---|---|
| 3 | 0,233 | 0,804 | **0,637** | 0,804 | 1,681 | **p = 0,0001** | 51,8 % / 79,2 % | **19,6 % / 2,3 %** |
| 4 | 0,611 | 0,464 | **0,352** | 0,464 | 0,934 | p = 0,147 | 66,1 % / 54,3 % | 10,7 % / 12,6 % |

Et le test de dispersion sur la validation ((n−1)s²/ȳ ~ χ²) :

| Pli | Var/moy observé | p (dispersion) | Adéquation Poisson |
|---|---:|---:|---|
| 3 | 1,377 | **0,034** | **rejetée à 5 %** |
| 4 | 1,172 | 0,179 | non rejetée |

> **Conclusion §8 : le Poisson à λ constant est bien calibré au pli 4 et
> clairement mal calibré au pli 3.** Au pli 3, le test de Kolmogorov-Smirnov sur
> le PIT randomisé rejette massivement (p = 0,0001) et la probabilité de deux
> transactions ou plus est sous-estimée d'un facteur 8 (19,6 % observé contre
> 2,3 % prédit).
>
> **Mais la cause est identifiée, et ce n'est pas la loi de Poisson : c'est λ.**
> Au pli 3, λ = 0,233 alors que le réalisé vaut 0,804 — un facteur 3,4. Le
> rejet mesure l'erreur de niveau, pas l'inadéquation de la famille. Le pli 4,
> où λ est proche du réalisé (0,611 contre 0,464), passe tous les tests.
> Autrement dit : **la forme est correcte, l'intensité n'est pas prévisible.**

---

## 9. Interprétation statistique

### Question 1 — La moyenne mobile 28 j apporte-t-elle une information réelle par rapport à `zero` ?

**Non.**

Test des signes et bootstrap sur les différences d'erreur absolue jour à jour,
plis 3+4 (112 jours), gain positif = la méthode bat `zero` :

| Méthode | Gain moyen MAE | Jours où elle bat `zero` | Jours où elle perd | IC 95 % bootstrap | p (gain > 0) |
|---|---:|---:|---:|---|---:|
| V2a mm4s | **−0,1071** | 36 | 56 | [−0,241 ; +0,025] | 0,948 |
| V2b mm28j | **−0,1196** | 46 | 66 | [−0,235 ; −0,003] | 0,977 |

Les deux moyennes mobiles **perdent** contre `zero` en erreur absolue, et pour
V2b l'IC 95 % du gain exclut zéro **du mauvais côté** : la dégradation est
statistiquement établie. V2b perd sur 66 jours contre 46 gagnés.

La moyenne mobile apporte **une information de niveau** (ratio de volume 0,989
contre 0,00) mais **aucune information de timing** : elle ne sait pas quel jour
sera actif. C'est exactement ce que l'analyse prévoyait — pas de saisonnalité
hebdomadaire (χ² p = 0,223), pas de structure calendaire.

Signal complémentaire : **V2b (28 points) bat V2a (4 points) en déviance
d'un facteur 4,6** (1,333 contre 6,168). Si un profil hebdomadaire existait,
V2a — qui utilise le même jour de semaine — devrait gagner. Elle perd nettement.
**C'est une confirmation indépendante de l'absence de structure hebdomadaire.**
V2b, qui moyenne sans distinguer les jours, est simplement un estimateur de
niveau plus stable — donc un estimateur de λ, pas un modèle de calendrier.

### Question 2 — Le modèle Poisson constant est-il compatible avec les observations ?

**Partiellement : la famille l'est, le λ constant ne l'est pas.**

| Critère | Pli 3 | Pli 4 | Verdict |
|---|---|---|---|
| Couverture vs théorique | 80,4 % vs 97,7 % | 98,2 % vs 97,6 % | **échec / succès** |
| Test de dispersion | p = 0,034 | p = 0,179 | **rejeté / non rejeté** |
| KS sur PIT | p = 0,0001 | p = 0,147 | **rejeté / non rejeté** |
| Déviance | 2,233 | 1,116 | correcte aux deux |
| Biais signé | −0,710 | +0,316 | **erreur de niveau des deux côtés** |
| Ratio de volume | 0,29 | 1,32 | **erreur de niveau des deux côtés** |

Le diagnostic est cohérent d'un bout à l'autre : les échecs du pli 3 et les
succès du pli 4 s'expliquent **entièrement** par l'écart entre λ estimé et λ
réalisé (×3,44 au pli 3, ×0,76 au pli 4). La dispersion résiduelle observée
(1,38 et 1,17) est proche de 1 dans les deux cas — **la surdispersion apparente
est un mélange d'intensités, pas une propriété de la loi.**

Traduction : **FLOUSSY TIER est bien un Poisson, mais son intensité varie de
façon non prévisible sur l'horizon de 56 jours.** Aucune fenêtre d'estimation ne
corrige cela — le train complet est pire (ratio de volume 0,20), et choisir une
autre fenêtre parce qu'elle donnerait de meilleurs chiffres serait exactement la
faute que la consigne interdit.

### Question 3 — Y a-t-il une structure temporelle exploitable ?

**Non.** Quatre observations convergentes :

1. **Aucune méthode ne bat `zero` en MAE sur aucun des 4 plis.** Le classement du
   MAE est identique et sans exception.
2. **La moyenne mobile perd de façon statistiquement établie** (IC 95 % du gain
   entièrement négatif pour V2b).
3. **La baseline « même jour de semaine » (V2a) est battue d'un facteur 4,6 en
   déviance par la moyenne plate (V2b)** — le calendrier hebdomadaire n'apporte
   rien, il dégrade.
4. **Le sens du biais s'inverse entre le pli 3 (−71 % pour V3) et le pli 4
   (+32 %)** sans qu'aucune méthode ne l'anticipe. Un modèle qui se trompe dans
   les deux sens sur deux plis consécutifs n'a pas capté de tendance.

Ce qui est mesurable ici est un **niveau moyen lentement variable**, et rien
d'autre. Aucune méthode ne prédit *quel jour* une transaction survient.

Conformément à l'avertissement de la consigne : le fait que V2b affiche la
meilleure déviance sur les plis 3 et 4 **ne suffit pas** à conclure. Cette
déviance mesure la qualité de l'estimation de λ, pas une capacité prédictive ;
et V2b perd simultanément au MAE de façon significative.

### Question 4 — Le Poisson représente-t-il mieux l'incertitude que les prédictions ponctuelles ?

**Oui, et c'est le seul résultat positif de cette phase.**

| Comparaison | Chiffre |
|---|---|
| CRPS V3 vs prédiction dégénérée en 0, pli 3 | 0,637 contre 0,804 (**−21 %**) |
| CRPS V3 vs prédiction dégénérée en 0, pli 4 | 0,352 contre 0,464 (**−24 %**) |
| Déviance V3 vs V1, plis 3+4 | 1,674 contre 25,706, gain bootstrap IC 95 % **[17,71 ; 31,02]** |

Le CRPS est une règle de notation strictement propre : il ne peut pas être
manipulé par une prévision malhonnête. V3 le réduit de plus de 20 % sur les deux
plis de décision. **Une distribution prédictive est donc mesurablement plus
honnête qu'un point** — que ce point soit 0 (V1) ou une moyenne mobile (V2).

Deux réserves qui empêchent d'en faire une recommandation forte :

- **Elle est bien calibrée sur un pli sur deux** (§8).
- **Elle ne prédit rien de spécifique.** Dire « demain, P(0 transaction) = 54 %,
  P(1) = 33 %, P(≥2) = 13 % » est vrai et utile pour un dimensionnement, mais
  c'est une description de la loi marginale du produit, pas une prévision
  conditionnée à l'information disponible.

### Question 5 — Une méthode justifie-t-elle une prévision opérationnelle ?

Distinction demandée par la consigne :

| Catégorie | Gagnant | Justifie une prévision opérationnelle ? |
|---|---|---|
| **Meilleur MAE** | V1 `zero` | **Non** — prévoit 0 transaction sur 71 réelles |
| **Meilleur volume** | V2b (ratio 0,989) | **Non** — compensation entre −12 % et +17 % ; perd au MAE de façon significative |
| **Meilleur modèle probabiliste** | V3 Poisson | **Partiellement** — CRPS −20 %, mais mal calibré au pli 3 |
| **Prévision réellement utile** | **aucune** | **Non** |

**Aucune méthode ne produit une prévision journalière utile.** Le meilleur
résultat atteignable est une **estimation du taux moyen** (≈ 0,5 transaction par
jour) accompagnée d'une distribution. Ce n'est pas une prévision : c'est une
statistique descriptive actualisée.

---

## 10. Limites liées au faible nombre d'événements

1. **71 transactions sur les deux plis de décision.** Un intervalle de Poisson à
   95 % sur 71 événements est [55 ; 89], soit ±23 %. Deux méthodes dont les
   volumes prévus diffèrent de moins de 23 % ne sont pas départageables : c'est
   le cas de V2a (70,00) et V2b (70,25).
2. **Un seul jour à 4 transactions dans tout le développement.** Le retirer
   modifie sensiblement les statistiques du pli concerné.
3. **Le pli 3 porte 45 transactions, le pli 4 en porte 26.** Les conclusions par
   pli reposent sur des effectifs où l'écart-type de Poisson vaut ±6,7 et ±5,1.
4. **Les intervalles de prédiction sont structurellement dégénérés** (§8) :
   à λ < 1 il n'existe aucun intervalle discret de masse 80 %. Toute couverture
   « 80 % » rapportée doit être comparée à sa masse théorique.
5. **Deux plis ne permettent pas de tester la stabilité temporelle.** Le
   renversement du biais entre les plis 3 et 4 est observé, non expliqué, et non
   reproductible sur d'autres plis sans ouvrir le test scellé.
6. **Le bootstrap suppose l'indépendance des jours.** Sur cette série l'ACF
   journalière n'est pas nulle (0,25 au retard 7, 0,30 au retard 14 selon
   l'analyse) ; les IC bootstrap rapportés sont donc **légèrement optimistes**.
   Cela affaiblit un résultat positif, pas un résultat négatif — et tous les
   résultats de robustesse ici sont négatifs ou massifs.

---

## 11. Comparaison avec les baselines existantes

Résultats officiels déjà publiés pour ce produit, maille jour
([`baselines_6a.md`](baselines_6a.md), [`lightgbm_6b.md`](lightgbm_6b.md)) :

| Source | Méthode | MAE | Déviance |
|---|---|---:|---:|
| 6a officiel | `zero` | **0,411** | 5,900 |
| 6a officiel | `moyenne_mobile_4s` | 0,497 | 3,823 |
| 6a officiel | `lissage_exponentiel` | 0,517 | 2,842 |
| 6a officiel | `naif_saisonnier` | 0,545 | 5,387 |
| 6a officiel | `persistance` | 0,643 | 6,516 |
| 6b officiel | **LightGBM jour** | **4,734** | 11,140 |
| **Ce test (4 plis)** | V1 zero | **0,411** | 16,588 |
| **Ce test (4 plis)** | V2a mm4s | 0,497 | 4,503 |
| **Ce test (4 plis)** | V2b mm28j | 0,515 | 1,168 |
| **Ce test (4 plis)** | V3 Poisson 90j | 0,492 | 1,223 |

**Contrôle de cohérence réussi : mes MAE sur 4 plis reproduisent exactement les
chiffres officiels** — `zero` 0,411 et `moyenne_mobile_4s` 0,497 à la troisième
décimale. Le protocole est donc bien aligné sur celui du projet.

Les déviances diffèrent (16,588 contre 5,900 pour `zero`) parce que l'agrégation
officielle pondère différemment les plis ; l'ordre relatif est préservé.

Apport de ce test par rapport à l'existant :
- **V2b (moyenne mobile 28 j plate) et V3 (Poisson) améliorent nettement la
  déviance** par rapport à toutes les baselines officielles (1,168 et 1,223
  contre 2,842 pour la meilleure officielle, `lissage_exponentiel`).
- **Aucune ne s'approche du MAE de `zero`.**
- **LightGBM jour reste très largement disqualifié** (MAE 4,734, soit 11,5× la
  baseline `zero` ; déviance 11,140, soit 9,5× celle de V2b). Ce test le confirme
  sans le relancer.

---

## 12. Décision finale pour FLOUSSY TIER

Application des règles de décision fournies :

| Cas | Condition | Vérifiée ? |
|---|---|---|
| **A** | Poisson à couverture raisonnable **et** aucune amélioration robuste | **Partiellement** — calibration correcte au pli 4, rejetée au pli 3 ; aucune amélioration robuste, confirmé |
| **B** | Moyenne mobile à gain robuste sur les plis 3 et 4 | **Non** — elle *perd* contre `zero`, IC 95 % [−0,235 ; −0,003] |
| **C** | Poisson mieux calibré sans meilleure prévision ponctuelle | **Oui pour la partie probabiliste** (CRPS −20 %, déviance ÷15), mais calibration établie sur 1 pli sur 2 |
| **D** | Aucune stratégie fiable | **Oui** |

> ## Décision : **CAS D, avec la nuance du CAS C**
>
> **FLOUSSY TIER ne possède pas de structure prédictive démontrée. Il est classé
> produit trop rare / inévaluable, et ne doit pas être inclus dans le modèle
> LGBM 15 min.**
>
> Nuance à ne pas perdre : le **cadre probabiliste de Poisson est le seul qui
> produise une sortie honnête** (CRPS −20 %, déviance ÷15 face à `zero`). L'échec
> ne porte pas sur la loi, il porte sur la **prévisibilité de son intensité**.

Cette décision ne dépend d'aucun arbitrage fin : les quatre méthodes échouent sur
des critères différents et pour des raisons indépendantes.

---

## 13. Recommandation d'architecture / maille

| Question | Recommandation | Motif |
|---|---|---|
| Maille | **Jour** — inchangée par rapport à `config.yaml` | Seule maille non vide ; aucune raison de la modifier |
| Inclusion au LGBM 15 min | **Non** | Densité 0,212 %, aucun lag informatif |
| LightGBM jour | **Retirer / ne pas utiliser** | MAE 4,734 contre 0,411 pour `zero` (6b) |
| Sortie opérationnelle | **Taux moyen + distribution de Poisson**, pas une prévision journalière | Seule sortie mesurablement honnête |
| Rattachement | **Groupe G**, avec les 13 produits inévaluables | Même diagnostic, même traitement — cohérence de traitement |

**Forme concrète suggérée pour l'usage métier** (à valider par l'encadrant) :

> λ̂ = moyenne des 90 derniers jours observés, réactualisée quotidiennement.
> Restitution : « environ 0,5 transaction/jour ; sur 7 jours, entre 0 et 6 avec
> 95 % de confiance ». **Jamais de prévision journalière datée.**

Ce n'est pas un modèle de prévision et ne doit pas être présenté comme tel. C'est
une **statistique de dimensionnement**, au même titre que la gestion proposée
pour le groupe G dans
[`decision_g_produits_inevaluables.md`](decision_g_produits_inevaluables.md).

---

## 14. Ce qu'il faut documenter pour l'encadrant

1. **Le MAE ne peut pas arbitrer sur ce produit.** `zero` est mathématiquement
   optimal au sens du MAE dès que P(y>0) < 0,5, ce qui est le cas 85,5 % du
   temps. Publier « MAE = 0,411, excellent » serait trompeur : cela signifie
   « le modèle prédit qu'il ne se passe jamais rien ».
2. **Écart entre la convention officielle `moyenne_mobile_4s` et une moyenne
   mobile 28 jours.** Au jour, la baseline officielle moyenne 4 points (J-7 à
   J-28, même jour de semaine) ; la version plate en moyenne 28. Elles diffèrent
   d'un facteur 4,6 en déviance. **Le fait que la version plate gagne est un
   résultat en soi** : il montre qu'il n'y a pas de profil hebdomadaire.
3. **Correction sur le statut du MASE.** L'analyse annonçait 4 plis instables ;
   selon la convention officielle (dénominateur sur le **train**, maille
   **jour**), seuls les plis 1 et 2 le sont (0,033 et 0,083 contre un seuil de
   0,10). Les plis 3 et 4 sont formellement exploitables (0,118 et 0,226). Le
   MASE reste exclu de la décision, mais pour une raison plus étroite qu'annoncé.
4. **Les intervalles de prédiction sont structurellement dégénérés à λ < 1.** Une
   couverture « 80 % » n'existe pas sur un comptage aussi faible : le plus petit
   intervalle discret porte déjà 97 %. Toute couverture doit être comparée à sa
   masse théorique, jamais au nominal.
5. **Le renversement du biais entre les plis 3 (−71 %) et 4 (+32 %)** est le fait
   le plus parlant à présenter : le produit monte puis redescend, et aucune
   méthode ne l'anticipe.
6. **Deux questions restent ouvertes et relèvent du métier, pas de la
   statistique** : (a) quel est le besoin réel de prévision sur un produit à
   0,5 transaction/jour ? (b) l'activité de janvier-mars 2026 correspond-elle à
   un événement identifiable (campagne, pilote, migration) ? Si oui, l'information
   métier vaudrait plus que tout modèle.

---

## Tableau final

| Méthode | Maille | Résultat | Fiabilité | Décision |
|---|---|---|---|---|
| **V1 — `zero`** | Jour | **Meilleur MAE sur les 4 plis** (0,634 sur plis 3+4) ; ratio de volume **0,00** ; déviance 25,71 | **Élevée** comme mesure, **nulle** comme prévision | **Conserver comme barre de référence uniquement.** Ne jamais présenter comme une prévision. |
| **V2a — `moyenne_mobile_4s` (officielle)** | Jour | MAE 0,741 (perd contre zero) ; volume 0,986 ; déviance 6,17 | **Faible** — battue par la version plate d'un facteur 4,6 en déviance | **Rejetée.** Le profil hebdomadaire qu'elle suppose n'existe pas. |
| **V2b — moyenne mobile 28 j plate** | Jour | MAE 0,754 (**perd contre zero, IC 95 % [−0,235 ; −0,003]**) ; volume **0,989** ; **meilleure déviance 1,333** | **Faible** — bon volume par compensation (−12 % / +17 %) ; dégradation du MAE statistiquement établie | **Rejetée comme prévision.** Utilisable seulement comme estimateur de niveau. |
| **V3 — Poisson λ constant (90 j)** | Jour | MAE 0,736 ; volume 0,666 ; déviance 1,674 ; **CRPS −20 % / −24 %** ; calibration **OK au pli 4, rejetée au pli 3** (KS p = 0,0001) | **Moyenne** — famille correcte, intensité non prévisible | **Retenue comme cadre de description**, pas comme modèle de prévision. |
| **LightGBM jour** *(déjà mesuré, non relancé)* | Jour | MAE 4,734 contre 0,411 | **Nulle** | **Écartée.** Confirmée par ce test. |
| **LGBM 15 min** *(non testé, écarté en amont)* | 15 min | — | — | **Ne pas inclure FLOUSSY TIER.** |

---

## Conclusion

### Décision recommandée

> **FLOUSSY TIER est classé produit trop rare / inévaluable (CAS D).**
> Il ne doit pas être inclus dans le modèle LGBM 15 min, et LightGBM jour doit
> être écarté pour ce produit.
>
> La seule sortie défendable est une **estimation du taux moyen assortie d'une
> distribution de Poisson** (λ̂ sur 90 jours glissants), présentée explicitement
> comme une **statistique de dimensionnement et non comme une prévision**.
> Rattachement recommandé au **groupe G**.

### Justification quantitative

| Fait | Mesure |
|---|---|
| Aucune méthode ne bat `zero` en MAE | 4 plis sur 4, sans exception |
| La moyenne mobile perd de façon établie | Gain MAE −0,120, IC 95 % bootstrap **[−0,235 ; −0,003]**, perd 66 jours sur 112 |
| Pas de profil hebdomadaire | V2a (même jour de semaine) battue ×4,6 en déviance par V2b (plate) |
| Intensité non prévisible | λ90 / réalisé = **×3,44** (pli 3) puis **×0,76** (pli 4) |
| Calibration Poisson rejetée sur 1 pli sur 2 | KS sur PIT : p = 0,0001 (pli 3), p = 0,147 (pli 4) ; dispersion p = 0,034 / 0,179 |
| Biais de volume qui s'inverse | −71 % (pli 3), +32 % (pli 4) pour V3 ; −12 % / +17 % pour V2b |
| Seul résultat positif | CRPS de V3 : **−21 %** (pli 3) et **−24 %** (pli 4) contre la prédiction dégénérée |
| Effectifs | **71 transactions** sur les deux plis de décision ; IC de Poisson ±23 % |

### Ce qui reste incertain

1. **La calibration du Poisson n'est établie que sur un pli** (pli 4). Le pli 3
   la rejette. Deux plis ne permettent pas de trancher lequel est représentatif.
2. **La cause du pic janvier-mars 2026 est inconnue.** S'il correspond à un
   événement métier identifiable, cette information changerait le diagnostic plus
   qu'aucun modèle.
3. **La fenêtre de 90 jours pour λ n'est pas optimisée** — délibérément, la
   consigne l'interdisait. Une fenêtre plus courte réagirait plus vite ; elle
   serait aussi plus bruitée. Non tranché, et non tranchable sur 4 plis.
4. **Le comportement futur du niveau** (le reflux d'avril-mai se poursuit-il ?)
   ne peut pas être établi sans ouvrir le test scellé.
5. **Les IC bootstrap supposent l'indépendance des jours**, ce que l'ACF
   journalière contredit légèrement. Ils sont donc un peu optimistes — ce qui
   n'affaiblit aucune des conclusions négatives.

### Ce qui ne doit PAS être fait

- **Ne pas** inclure FLOUSSY TIER dans le LGBM 15 min.
- **Ne pas** relancer LightGBM ou XGBoost sur ce produit : déjà mesuré, MAE 4,734
  contre 0,411.
- **Ne pas** publier le MAE de `zero` (0,411) comme une performance.
- **Ne pas** retenir V2b sur son seul ratio de volume de 0,989 : c'est une
  compensation entre deux erreurs de signes opposés, et elle perd au MAE de façon
  significative.
- **Ne pas** ajuster la fenêtre de λ (90 jours) pour améliorer les chiffres — ce
  serait un choix guidé par le résultat.
- **Ne pas** utiliser la date de rupture 2026-01-08 comme feature ou comme borne
  de fenêtre : elle a été identifiée en observant tout le développement.
- **Ne pas** présenter la distribution de Poisson comme une « prévision
  journalière » : elle décrit la loi marginale, pas une prédiction conditionnelle.
- **Ne pas** multiplier les variantes pour trouver un gagnant. Cinq
  configurations ont été évaluées (V1, V2a, V2b, V3, V3ctl), toutes prévues ou
  justifiées par le protocole ; V3ctl est un contrôle explicite, pas un candidat.

### Confirmations de conformité

- ✅ **Aucun fichier officiel du projet n'a été modifié.** `config.yaml`, `src/`,
  les features, les folds et les données sont inchangés. Le seul fichier écrit
  est le présent rapport, dans `reports/`.
- ✅ **`charger_test()` n'a jamais été appelé.** Aucun import de cette fonction
  n'apparaît dans le script d'expérience.
- ✅ **Le test scellé reste fermé.** Toutes les données proviennent de
  `date < 2026-05-18`, filtrées explicitement à la lecture du panel.
- ✅ **Aucun Optuna, aucun LightGBM, aucun XGBoost n'a été lancé.**
- ✅ **Le protocole de validation officiel est inchangé** : plis obtenus par
  `generer_plis(config, df)`, stratégie `fenetre_extensible`, dates non modifiées.
- ✅ **Les fonctions officielles ont été réutilisées** :
  `prediction_moyenne_mobile`, `deviance_poisson`, `mae`, `rmse`, `biais`,
  `denominateur_mase`, `periode_saisonniere`, `generer_plis`.
- ✅ **Contrôle de cohérence** : les MAE reproduisent exactement les chiffres
  officiels de l'étape 6a (`zero` 0,411 ; `moyenne_mobile_4s` 0,497).
- ✅ **Le script d'expérience est temporaire**, hors du code officiel
  (répertoire scratchpad de session).

**Aucune modification du modèle officiel ne sera faite tant que cette décision
n'aura pas été validée explicitement.**
