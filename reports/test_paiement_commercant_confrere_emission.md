# TESTER — « Paiement Commerçant emission Confrère »

**Phase : TESTER → DÉCIDER** (méthodologie COMPRENDRE → ANALYSER → TESTER → DÉCIDER).

Analyse préalable : [`analyse_paiement_commercant_confrere_emission.md`](analyse_paiement_commercant_confrere_emission.md).

Périmètre : développement uniquement (`date < 2026-05-18`). Le test scellé n'a jamais été
ouvert, `charger_test()` n'a été ni importé ni appelé. Aucun fichier officiel modifié.
Aucun Optuna. Aucun LightGBM. Les plis officiels sont utilisés tels quels, sans
redéfinition de dates.

---

## 1. Vérification préalable du protocole

Contrôle demandé avant toute expérience : le protocole respecte-t-il les conclusions de
l'analyse ?

| Conclusion de l'analyse | Traduction dans le protocole | Conforme |
|---|---|---|
| Régime B seul pertinent (à partir du 2025-11-13) | Toutes les statistiques de prédiction estimées sur le train **restreint au régime B** | ✅ |
| Aucun profil 15 min ni horaire stable | Maille **jour** exclusivement | ✅ |
| Seul signal : ouvré / week-end | Encodé par V2, baseline centrale | ✅ |
| Pas de batch, pas de tendance | Aucune baseline de tendance ni de calendrier fin | ✅ |
| Pli 1 inévaluable | Exclu de la décision, calculé et rapporté | ✅ |
| Pli 2 informatif seulement | Rapporté, non juge | ✅ |
| Plis 3 et 4 juges | Critères de décision appliqués sur eux seuls | ✅ |
| RMSE trompeur (une journée porte 41,5 % de la variance) | **RMSE exclu** des critères | ✅ |
| Ne pas regrouper avec réception Confrère | Aucune donnée de la réception utilisée | ✅ |

**Point de méthode ajouté au protocole.** Le protocole demande le MAE comme métrique
principale. Avant d'interpréter le moindre résultat, il faut établir une propriété de cette
métrique sur cette série — sans quoi les chiffres de l'expérience 1 seraient mal lus
(§ 4.1). Ce contrôle ne modifie ni les baselines, ni les plis, ni les critères de décision :
il conditionne seulement leur lecture.

---

## 2. Données et reproductibilité

### Série utilisée

- Source : `data/processed/panel_15min.parquet`, produit `Paiement Commerçant emission Confrère`.
- Filtre développement : `date < 2026-05-18` (`config["decoupage"]["date_debut_test"]`).
- Agrégation : `groupby("date")["nb_transactions"].sum()` → **502 jours, 142 transactions**.
- Contrôle exécuté : `panel["donnee_suspecte"].sum() == 0` (assertion dans le script) —
  aucun créneau masqué, donc aucune exclusion de type `pd.NA`.
- Régime B (`date >= 2025-11-13`) : **186 jours, 110 transactions, 55 jours actifs**.

Ces chiffres reproduisent exactement ceux de l'analyse.

### Plis officiels (`generer_plis()`, non modifiés)

| Pli | Entraînement | Validation | Jours train régime B | Tx train régime B | Jours actifs train B |
|---|---|---|---:|---:|---:|
| 1 | 2025-01-01 → 2025-10-05 | 2025-10-06 → 2025-11-30 | **0** | **0** | **0** |
| 2 | 2025-01-01 → 2025-11-30 | 2025-12-01 → 2026-01-25 | 18 | 7 | 3 |
| 3 | 2025-01-01 → 2026-01-25 | 2026-01-26 → 2026-03-22 | 74 | 38 | 20 |
| 4 | 2025-01-01 → 2026-03-22 | 2026-03-23 → 2026-05-17 | 130 | 86 | 41 |

### Métriques

Le module officiel `src/evaluation/metrics.py` est **importé et utilisé tel quel**
(`evaluer`, `denominateur_mase`) — les métriques ne sont pas réimplémentées.

**MASE.** Convention officielle respectée : dénominateur = MAE du naïf saisonnier
(période 7 jours à la maille jour, `metriques.periode_saisonniere.jour`) calculé **sur
l'entraînement du pli**, jamais sur la fenêtre évaluée ; alignement **par horodatage**
(`reindex` sur `index - 7 jours`), jamais par `shift` positionnel, conformément à
l'avertissement de `decalage_temporel`. Seuil d'instabilité 0,1
(`metriques.seuil_denominateur_instable`).

Statut obtenu : **`exploitable` sur les quatre plis** (dénominateurs 0,162 / 0,174 /
0,274 / 0,401). Le MASE est donc calculable et rapporté. **Mais il n'est pas retenu comme
critère principal** : il est ici une simple homothétie du MAE (même prédiction, même
dénominateur par pli), il n'apporte aucune information que le MAE ne donne pas, et ses
valeurs — de 1,07 à 4,13 pour le seul prédicteur ZERO — reflètent surtout la faiblesse du
naïf saisonnier sur une série lumpy. Signalé comme demandé par le protocole.

### Absence de fuite

Garantie par construction dans `test_exp1.py` : la fonction `predictions(train, index_val)`
ne reçoit que la série d'entraînement et l'**index** (les dates) de validation. Les
**valeurs** de validation ne sont accessibles qu'après la construction des prédictions, au
moment du calcul des métriques. Un oracle est calculé au § 4.4, mais il est explicitement
étiqueté comme fuite délibérée et sert uniquement de borne supérieure — il n'entre dans
aucun critère de décision.

### Scripts temporaires

Tous hors dépôt, dans le scratchpad de session
`…\84e9218a-b579-4d70-b491-42a252fd479f\scratchpad\` :

| Script | Rôle |
|---|---|
| `test_exp1.py` | Expérience 1 — baselines V0/V1/V2, métriques officielles, 4 plis |
| `test_exp1b.py` | Contrôles de robustesse — optimum du MAE, déviance, stationnarité, oracle |
| `test_exp1c.py` | Contrôle final — cadrage détection, tests de Fisher hors échantillon |
| `analyse_confrere.py`, `gap.py`, `complement.py` | Scripts de la phase ANALYSER (déjà existants) |
| `exp1_resultats.csv`, `exp1_details.json` | Sorties de l'expérience 1 |

---

## 3. Expérience 1 — baselines jour

Les trois baselines, estimées **sur le train du pli restreint au régime B** :

- **V0 — ZERO** : prédiction 0 chaque jour.
- **V1 — MOYENNE_RÉGIME_B** : constante = moyenne du train régime B.
- **V2 — MOYENNE_OUVRÉ_WEEK-END** : deux constantes, moyenne des jours ouvrés du train et
  moyenne des week-ends du train.

### Estimateurs obtenus (train régime B uniquement)

| Pli | Jours train B | Moyenne globale | Moyenne ouvré | Moyenne WE |
|---|---:|---:|---:|---:|
| 1 | **0** | — | — | — |
| 2 | 18 (12 ouvrés / 6 WE) | 0,3889 | 0,5833 | **0,0000** |
| 3 | 74 (52 / 22) | 0,5135 | 0,6154 | 0,2727 |
| 4 | 130 (92 / 38) | 0,6615 | 0,8152 | 0,2895 |

**Pli 1 : V1 et V2 sont indéfinies.** Le train ne contient aucun jour du régime B ; la
moyenne d'un ensemble vide n'existe pas. Le module officiel classe ces prédictions en
`prevision_indefinie` et les exclut du calcul, exactement comme prévu par `_aligner`. Ce
n'est pas un échec d'exécution : c'est la traduction numérique du fait que le pli 1 est
structurellement inévaluable. Le protocole l'avait anticipé ; l'exécution le confirme.

### Résultats complets

| Pli | Méthode | MAE | Gain vs ZERO | MASE | Déviance Poisson | Vol. prédit | Vol. réel | Ratio | Biais signé | Détection |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | ZERO | 0,1250 | — | 0,770 | 5,218 | 0,00 | 7 | 0,000 | −1,000 | 0/3 |
| 1 | V1 | *indéf.* | — | — | — | — | 7 | — | — | 0/3 |
| 1 | V2 | *indéf.* | — | — | — | — | 7 | — | — | 0/3 |
| **2** | ZERO | **0,5536** | — | 3,176 | 22,734 | 0,00 | 31 | 0,000 | −1,000 | 0/17 |
| **2** | V1 | 0,7063 | **−27,60 %** | 4,052 | 1,614 | 21,78 | 31 | 0,703 | −0,298 | 0/17 |
| **2** | V2 | 0,7202 | **−30,11 %** | 4,132 | 5,546 | 23,33 | 31 | 0,753 | −0,247 | 12/17 |
| **3** | ZERO | **0,8571** | — | 3,127 | 35,980 | 0,00 | 48 | 0,000 | −1,000 | 0/21 |
| **3** | V1 | 0,9855 | **−14,98 %** | 3,595 | 2,624 | 28,76 | 48 | 0,599 | −0,401 | 21/21 |
| **3** | V2 | 0,9376 | **−9,38 %** | 3,420 | 2,467 | 28,98 | 48 | 0,604 | −0,396 | 19/21 |
| **4** | ZERO | **0,4286** | — | 1,069 | 17,500 | 0,00 | 24 | 0,000 | −1,000 | 0/14 |
| **4** | V1 | 0,7593 | **−77,18 %** | 1,894 | 1,414 | 37,05 | 24 | 1,544 | +0,544 | 14/14 |
| **4** | V2 | 0,7235 | **−68,82 %** | 1,805 | 1,806 → 1,464 | 37,24 | 24 | 1,552 | +0,552 | 12/14 |

*Taux de détection : un jour est compté détecté si la prédiction ≥ 0,5 et le jour est
réellement actif. ZERO ne détecte jamais rien par construction.*

### Application des critères de décision (plis juges 3 et 4)

| Critère | V1 — moyenne régime B | V2 — moyenne ouvré/WE |
|---|---|---|
| **A.** bat ZERO sur les plis 3 **et** 4 | ❌ **Non** (−14,98 % et −77,18 %) | ❌ **Non** (−9,38 % et −68,82 %) |
| **B.** gain MAE > 5 % | ❌ Non | ❌ Non |
| **C.** ratio volume dans [0,8 ; 1,2] | ❌ Non (0,599 et 1,544) | ❌ Non (0,604 et 1,552) |
| **D.** pas de biais systématique | ❌ Non — biais **−40 %** au pli 3, **+54 %** au pli 4 | ❌ Non — **−40 %** puis **+55 %** |
| **E.** cohérence entre plis | ❌ Non — le biais **change de signe** | ❌ Non — idem |

**Aucune méthode ne satisfait le moindre critère.** Le critère A échouant, le protocole
prévoit explicitement que **l'expérience 2 (Croston/SBA) n'est pas déclenchée**. Elle n'a
donc pas été exécutée — voir § 5 pour la justification détaillée.

---

## 4. Contrôles de robustesse

Un verdict fondé sur une seule comparaison de MAE serait fragile. Quatre contrôles ont été
menés pour vérifier que la conclusion tient — et l'un d'eux change la manière de lire le
tableau ci-dessus.

### 4.1 Le MAE est structurellement gagné d'avance par ZERO

Le MAE est minimisé par la **médiane** conditionnelle, pas par la moyenne. Or :

| Pli | Part de jours à zéro en validation | Médiane | Moyenne | Constante optimale au sens du MAE (balayage 0→2 par pas de 0,01) |
|---|---:|---:|---:|---:|
| 2 | 69,6 % | 0 | 0,554 | **c\* = 0,00** |
| 3 | 62,5 % | 0 | 0,857 | **c\* = 0,00** |
| 4 | 75,0 % | 0 | 0,429 | **c\* = 0,00** |

**Tant que plus de la moitié des jours sont à zéro, la constante optimale au sens du MAE
est exactement 0.** Toute prédiction constante strictement positive perd, quelle que soit
sa valeur, et indépendamment de toute qualité prédictive.

C'est un point de méthode important pour lire l'expérience 1 : **le fait que V1 et V2
perdent contre ZERO en MAE n'est pas, en soi, une preuve d'absence de signal.** C'est en
grande partie une propriété de la métrique sur une série à 62-75 % de zéros. La conclusion
ne peut donc pas reposer sur ce seul tableau — d'où les trois contrôles suivants.

### 4.2 La déviance de Poisson raconte l'inverse — et ne tranche pas non plus

La déviance de Poisson, métrique officielle de secours du projet, sait au contraire
récompenser une intensité bien calibrée :

| Pli | ZERO | V1 | V2 |
|---|---:|---:|---:|
| 2 | **22,734** | 1,614 | 5,546 |
| 3 | **35,980** | 2,624 | **2,467** |
| 4 | **17,500** | **1,414** | 1,464 |

ZERO est **catastrophique** en déviance (le plancher numérique 1e-9 fait exploser le
logarithme). La comparaison ZERO / constante dépend donc entièrement de la métrique
choisie, et aucune des deux ne peut à elle seule fonder un verdict.

La comparaison **utile** est V1 contre V2 — même famille, même échelle : elle isole
exactement l'apport du calendrier. **V2 ne bat V1 que sur le pli 3, et perd sur les plis 2
et 4.** L'information « ouvré / week-end » n'apporte donc **aucun gain stable**, y compris
sous la métrique qui lui est la plus favorable.

### 4.3 Le niveau n'est pas stationnaire d'une fenêtre à l'autre

| Pli | Moyenne train régime B | Moyenne validation | Rapport val/train |
|---|---:|---:|---:|
| 2 | 0,3889 | 0,5536 | **×1,423** |
| 3 | 0,5135 | 0,8571 | **×1,669** |
| 4 | 0,6615 | 0,4286 | **×0,648** |

Le niveau saute d'un facteur **0,65 à 1,67** entre train et validation. C'est la cause
directe des ratios de volume hors cible et du **changement de signe du biais** entre les
plis 3 (−40 %) et 4 (+55 %) : aucune constante estimée sur le passé ne peut viser juste sur
la fenêtre suivante. C'est la mesure la plus directe de l'absence de stationnarité du
niveau, et elle condamne toute méthode fondée sur une moyenne — y compris Croston/SBA
(§ 5).

### 4.4 Test de l'oracle : le plafond de la méthode est négatif

Contrôle décisif. On calcule les constantes ouvré/week-end **sur la validation elle-même** —
une fuite délibérée, inutilisable en production, qui donne la **borne supérieure absolue**
de ce que la règle calendaire pourrait rapporter si elle était estimée parfaitement :

| Pli | MAE oracle calendaire | MAE ZERO | Gain |
|---|---:|---:|---:|
| 2 | 0,7723 | 0,5536 | **−39,5 %** |
| 3 | 0,9946 | 0,8571 | **−16,0 %** |
| 4 | 0,6375 | 0,4286 | **−48,8 %** |

**Même en connaissant la réponse, la règle calendaire perd contre ZERO sur les trois
plis.** Cela établit que l'échec de V2 n'est **pas** un problème d'estimation qu'un
meilleur modèle ou davantage de données corrigerait : c'est le plafond de la famille de
méthodes qui est négatif au sens du MAE. Aucun raffinement — Croston, LightGBM,
régularisation — ne peut franchir une borne supérieure négative.

### 4.5 Cadrage détection : la question opérationnelle réelle

Le MAE ne peut pas répondre à « y aura-t-il de l'activité demain ? ». La règle
calendaire est donc évaluée comme un **classifieur** (règle fixe, sans paramètre estimé :
prédire actif si jour ouvré), hors échantillon :

| Pli | TP | FP | FN | TN | Précision | Rappel | F1 | Taux de base | **Lift** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 12 | 28 | 5 | 11 | 0,300 | 0,706 | 0,421 | 0,304 | **0,988** |
| **3** | 19 | 21 | 2 | 14 | 0,475 | 0,905 | 0,623 | 0,375 | **1,267** |
| **4** | 12 | 28 | 2 | 14 | 0,300 | 0,857 | 0,444 | 0,250 | **1,200** |

Le *lift* (précision / taux de base) vaut **1,27 et 1,20** sur les plis juges : la règle
fait marginalement mieux que deviner au hasard en respectant la fréquence de base — mais au
prix de **21 et 28 faux positifs** pour 19 et 12 vrais positifs. Une règle qui se trompe
plus souvent qu'elle n'a raison n'est pas opérationnellement utilisable.

**Test d'indépendance hors échantillon, pli par pli** (Fisher exact) :

| Pli | Table | Odds ratio | p | Verdict |
|---|---|---:|---:|---|
| 2 | [[12, 28], [5, 11]] | 0,943 | **1,0000** | non significatif |
| **3** | [[19, 21], [2, 14]] | 6,333 | **0,0166** | **significatif** |
| **4** | [[12, 28], [2, 14]] | 3,000 | **0,3054** | non significatif |

C'est le résultat le plus important de ce contrôle. Le signal ouvré/week-end mesuré
in-sample sur le régime B complet (χ² p = 0,0221, rapporté par l'analyse) **ne se reproduit
hors échantillon que sur un pli sur trois**. Sur le pli 4 — le plus récent, celui qui
ressemble le plus au test — il n'est pas significatif (p = 0,31).

**Stabilité du signal** (fenêtres glissantes de 56 jours dans le régime B) :

| Fenêtre | Ouvré actifs | WE actifs | Écart |
|---|---:|---:|---:|
| 2025-11-13 → 2026-01-07 | 32,5 % | 18,8 % | +13,8 pts |
| 2025-12-11 → 2026-02-04 | 37,5 % | 37,5 % | **+0,0 pt** |
| 2026-01-08 → 2026-03-04 | 35,0 % | 18,8 % | +16,2 pts |
| 2026-02-05 → 2026-04-01 | 45,0 % | 6,2 % | **+38,8 pts** |
| 2026-03-05 → 2026-04-29 | 37,5 % | 18,8 % | +18,8 pts |

L'écart oscille entre **0,0 et 38,8 points** selon la fenêtre. Le signal calendaire existe
en moyenne sur le régime B, mais il est **trop instable pour être exploité** : sur une
fenêtre de deux mois, il disparaît complètement.

---

## 5. Expérience 2 — Croston/SBA : non déclenchée

Le protocole conditionne explicitement l'expérience 2 : *« Ne lancer cette expérience QUE
si les résultats des baselines montrent qu'il existe un signal potentiel »*. Le critère A
échoue sur les deux plis juges pour les deux baselines. **L'expérience 2 n'a donc pas été
exécutée.**

Ce n'est pas seulement l'application mécanique d'une règle — trois résultats la rendraient
ininterprétable :

1. **Croston/SBA produit une prédiction constante et strictement positive** entre deux
   événements (intensité = taille moyenne de demande / intervalle moyen). Le § 4.1 établit
   que la constante optimale au sens du MAE est exactement 0 sur les trois plis : Croston
   perdrait contre ZERO **par construction**, sans que ce résultat n'apprenne rien.
2. **Le test de l'oracle (§ 4.4) borne supérieurement toute la famille.** Croston estime au
   mieux une moyenne d'intensité ; l'oracle calendaire, qui connaît déjà les moyennes
   exactes de la validation, perd de 16 à 49 %. Croston ne peut pas faire mieux qu'une
   borne qu'il ne peut pas atteindre.
3. **Croston suppose une intensité localement stationnaire.** Le § 4.3 mesure des sauts de
   niveau de ×0,65 à ×1,67 entre train et validation. L'hypothèse centrale de la méthode
   est violée sur les données mêmes où elle serait estimée.

Lancer Croston/SBA aurait produit un quatrième MAE perdant contre ZERO, sans rien ajouter
au diagnostic. Conformément au protocole, aucun autre modèle statistique n'a été testé, et
**LightGBM n'a pas été lancé** : sa condition de déclenchement (une baseline simple battant
ZERO de manière convaincante sur les deux plis juges) n'est pas remplie.

---

## 6. Tableaux finaux

### MAE par méthode et par pli

| Méthode | Pli 2 MAE | Pli 3 MAE | Pli 4 MAE |
|---------|------------|------------|------------|
| **Zero** | **0,5536** | **0,8571** | **0,4286** |
| Moyenne régime B (V1) | 0,7063 | 0,9855 | 0,7593 |
| Moyenne ouvré/WE (V2) | 0,7202 | 0,9376 | 0,7235 |
| Croston/SBA (V3) | *non exécuté* | *non exécuté* | *non exécuté* |

*Pli 1 : ZERO = 0,1250 ; V1 et V2 indéfinies (aucun jour du régime B dans le train).
Exclu de la décision.*

### Synthèse décisionnelle (plis juges 3 et 4)

| Méthode | Gain vs zero | Ratio volume | Biais | Verdict |
|---------|--------------|--------------|-------|---------|
| **Zero** | référence | 0,000 | −100 % (par construction) | **Meilleur MAE sur les 4 plis** ; ne détecte rien |
| **Moyenne régime B (V1)** | **−14,98 % / −77,18 %** | 0,599 / 1,544 | −40 % / **+54 %** | **Rejetée** — échoue A, B, C, D, E |
| **Moyenne ouvré/WE (V2)** | **−9,38 % / −68,82 %** | 0,604 / 1,552 | −40 % / **+55 %** | **Rejetée** — échoue A, B, C, D, E ; signal non reproductible hors échantillon (Fisher p = 0,017 au pli 3, **p = 0,305 au pli 4**) |
| **Croston/SBA (V3)** | — | — | — | **Non déclenchée** — condition du protocole non remplie ; bornée par l'oracle (§ 4.4) |
| *Oracle calendaire (fuite, borne sup.)* | *−16,0 % / −48,8 %* | *1,000* | *0 %* | *Plafond négatif : perd même en connaissant la réponse* |

---

## DÉCISION

> **Produit non prévisible de manière suffisamment fiable, avec historique post-relance
> insuffisant.**
>
> **Stratégie retenue : exclusion temporaire du périmètre de prévision**, avec service par
> défaut à zéro et réexamen programmé.

**Le produit n'est pas éteint.** Il est actif dans le régime B — 110 transactions sur
186 jours, dernière transaction le 2026-05-15, deux jours avant la fin du développement.
L'exclusion porte sur la **prévisibilité**, pas sur l'existence du produit.

### Justification quantitative

1. **Aucune baseline ne bat ZERO**, sur aucun pli : gains de −9,4 % à −77,2 % sur les plis
   juges. Le critère A échoue, et avec lui B, C, D et E.
2. **Le plafond de la méthode calendaire est négatif.** L'oracle, qui connaît les moyennes
   exactes de la validation, perd encore de 16,0 % (pli 3) à 48,8 % (pli 4) contre ZERO.
   Le problème n'est pas l'estimation — c'est la méthode.
3. **Le seul signal identifié par l'analyse ne se reproduit pas hors échantillon.**
   Ouvré/week-end : Fisher p = 0,0166 au pli 3 mais **p = 0,3054 au pli 4** et p = 1,0000 au
   pli 2. Sur fenêtres glissantes, l'écart ouvré/WE oscille de **0,0 à 38,8 points**.
4. **Le niveau n'est pas stationnaire** : rapport validation/train de ×0,65 à ×1,67, d'où
   un biais qui **change de signe** entre les plis 3 (−40 %) et 4 (+55 %). Aucune méthode
   fondée sur une moyenne — constante, calendaire ou Croston — ne peut être calibrée.
5. **Base de décision étroite, et assumée comme telle** : 2 plis juges, 55 jours actifs,
   186 jours d'historique utile. Cette étroitesse est une raison supplémentaire de ne pas
   déployer une prévision, pas une raison d'en essayer davantage.

### Ce qui n'a pas été fait, et pourquoi

- **Croston/SBA** : condition de déclenchement du protocole non remplie, et trois raisons
  de fond le rendant ininterprétable (§ 5).
- **LightGBM** : sa condition — une baseline simple battant ZERO de façon convaincante sur
  les deux plis juges — n'est pas remplie. Avec 55 jours actifs, un plafond de méthode
  négatif et un niveau non stationnaire, le forcer produirait un sur-apprentissage
  garanti. Le protocole l'interdit ; les données le déconseillent indépendamment.

### Réponses aux questions posées

**1. Une prévision journalière apporte-t-elle quelque chose par rapport à toujours prédire
zéro ?**
**Non.** Aucune des deux baselines ne bat ZERO sur aucun pli. Nuance méthodologique
importante : ce résultat est en partie une propriété du MAE (§ 4.1), qui est minimisé par
zéro dès que plus de la moitié des jours sont à zéro — c'est le cas sur les trois plis
(62,5 % à 75,0 %). Mais le test de l'oracle (§ 4.4) montre que même le meilleur usage
possible de la structure disponible reste perdant : la conclusion ne repose pas sur le seul
artefact métrique.

**2. L'information « ouvré / week-end » est-elle réellement utile hors échantillon ?**
**Non.** Elle est significative in-sample sur le régime B complet (χ² p = 0,0221), mais
hors échantillon elle n'est significative que sur **un pli sur trois** (p = 0,0166 au pli 3 ;
p = 0,3054 au pli 4 ; p = 1,0000 au pli 2). Sous la déviance de Poisson, V2 ne bat V1 que
sur le pli 3. En classification, le lift est de 1,27 et 1,20 sur les plis juges, avec 21 et
28 faux positifs. Le signal existe en moyenne, mais il n'est pas assez stable pour être
exploité.

**3. Croston/SBA apporte-t-il quelque chose si testé ?**
**Non testé, conformément au protocole** — et trois arguments quantitatifs indiquent qu'il
ne peut rien apporter : il produit une constante positive que le MAE pénalise par
construction, il est borné par un oracle déjà perdant, et son hypothèse de stationnarité
locale est démentie par des sauts de niveau de ×0,65 à ×1,67.

**4. Le produit est-il suffisamment prévisible pour justifier une prévision
opérationnelle ?**
**Non.** Ni en volume (aucune méthode calibrable, biais changeant de signe), ni en détection
(1,2 à 1,3× le hasard, avec plus de faux positifs que de vrais positifs).

**5. Quelle stratégie faut-il retenir ?**
**Exclusion temporaire**, avec service par défaut à zéro. Ni prévision journalière, ni
modèle statistique, ni LightGBM. Le mot **temporaire** est essentiel : la cause identifiée
est la brièveté de l'historique post-relance (186 jours), une cause qui se corrige avec le
temps — contrairement aux produits du groupe G.

**6. Quelle est la justification quantitative de la décision ?**
Les cinq points chiffrés ci-dessus. Le plus décisif est le test de l'oracle : une borne
supérieure négative (−16,0 % et −48,8 %) démontre qu'aucun raffinement de modélisation ne
peut réussir là où la connaissance parfaite des paramètres échoue déjà.

**7. Quelle information supplémentaire permettrait de rouvrir le dossier ?**

| Condition de réouverture | Seuil | État actuel |
|---|---|---|
| **Historique post-relance** | ≥ 12 mois de régime B, soit ~novembre 2026 | 186 jours (6 mois) |
| **Plis juges disponibles** | ≥ 3 plis entièrement dans le régime B | 2 plis partiellement |
| **Stabilité du signal calendaire** | écart ouvré/WE significatif sur ≥ 3 fenêtres glissantes consécutives | 1 fenêtre sur 5 à 0,0 pt |
| **Stationnarité du niveau** | rapport validation/train dans [0,8 ; 1,25] sur 2 plis consécutifs | ×0,65 à ×1,67 |
| **Volume** | ≥ 300 transactions en régime B | 110 |

Le réexamen naturel se situe **après le 2026-11-13** (un an de régime B). À cette date, le
régime B aura doublé et pourra fournir au moins trois plis propres. Une information métier
extérieure — la raison de l'arrêt de janvier 2025 et de la reprise de novembre 2025 — serait
également décisive : elle indiquerait si le régime B est appelé à se stabiliser, à croître,
ou à s'interrompre de nouveau.

### Point à porter à l'encadrant

La cause de la dormance de 293 jours (2025-01-24 → 2025-11-12) et de la reprise du
2025-11-13 est inconnue côté données. C'est la seule information qui pourrait modifier la
lecture : si la reprise correspond à un redémarrage commercial durable, le produit
mériterait un suivi rapproché en vue d'une réintégration ; si elle est incidentelle, le
statut d'exclusion se confirmera de lui-même.

---

## 7. Contrôles finaux

| Contrôle | Résultat |
|---|---|
| Aucun fichier officiel modifié | ✅ `git status` inchangé sur `src/`, `config/`, `notebooks/` — seul ajout : ce rapport et celui d'analyse dans `reports/` |
| `config/config.yaml` inchangé | ✅ Lu uniquement via `load_config()` ; sa modification apparaissant au `git status` **est antérieure à cette session** |
| `charger_test()` jamais appelé | ✅ Ni importé ni appelé dans aucun script ; seuls `generer_plis`, `denominateur_mase`, `evaluer` sont importés |
| Test scellé jamais ouvert | ✅ Filtre `date < 2026-05-18` appliqué au chargement, avant toute opération |
| Aucun résultat de validation utilisé pour construire une prédiction | ✅ `predictions(train, index_val)` ne reçoit que l'index des dates de validation ; l'oracle du § 4.4 est une fuite **délibérée et étiquetée**, exclue des critères de décision |
| Plis officiels non modifiés | ✅ `generer_plis(config)` appelé sans argument de stratégie ; aucune date redéfinie |
| Optuna non lancé | ✅ |
| LightGBM / XGBoost non lancés | ✅ Condition de déclenchement non remplie |
| Créneaux masqués | ✅ Assertion `donnee_suspecte.sum() == 0` vérifiée à l'exécution |
| Scripts temporaires | ✅ Tous dans le scratchpad de session, hors dépôt (§ 2) |

---

    TESTER terminé → DÉCISION prise
    Produit non prévisible de manière suffisamment fiable,
    historique post-relance insuffisant — exclusion temporaire,
    réexamen après le 2026-11-13.
