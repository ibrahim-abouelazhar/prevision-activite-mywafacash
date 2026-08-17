# TESTER — « Alimentation Détaillant » à la maille JOUR

**Suite de [reports/analyse_alimentation_detaillant.md](reports/analyse_alimentation_detaillant.md)
(phase COMPRENDRE → ANALYSER).** Ce rapport exécute la phase TESTER, à la maille jour
uniquement, conformément aux conclusions de l'analyse.

**Aucun modèle ML n'a été entraîné.** Ni LightGBM, ni XGBoost, ni Optuna, à aucune
maille. `config.yaml`, le code officiel, les folds et les données sont inchangés.
`charger_test()` n'est appelé nulle part ; tout passe par `decouper_developpement()`, et
l'analyse s'arrête au **2026-05-17**. Le travail a été mené par des scripts temporaires
isolés (scratchpad de session) qui n'écrivent que ce rapport.

---

## 1. Objectif

Déterminer si « Alimentation Détaillant » peut être servi par une **méthode simple à la
maille jour**, et s'il existe une valeur ajoutée suffisante pour justifier ensuite un
modèle ML.

L'analyse préalable avait établi trois points qui cadrent ce test :

- les deux libellés sont des **copies strictement identiques** (55 008/55 008 créneaux, r = 1,0000000000) ;
- le **dénominateur du MASE est instable à 15 min (0,011) et à l'heure (0,040)**, mais
  **exploitable au jour (0,60–0,78)** — d'où la maille unique testée ici ;
- le seul signal temporel jugé robuste est **ouvré / week-end** (× 4,8, p = 5,7 × 10⁻⁹
  *in-sample*), qu'il s'agit maintenant de valider **hors échantillon**.

**Vérification technique préalable — identité à la maille jour.** L'agrégation au jour
des deux libellés donne 502 jours, **différence maximale 0,0**, volume 261/261, séries
strictement égales (`.equals()` → `True`). L'identité se propage donc bien à la maille
testée. **Une seule série est évaluée ; la décision vaut identiquement pour les deux.**

---

## 2. Protocole pré-enregistré

Le protocole a été **écrit et figé avant tout calcul de résultat** (fichier
`PROTOCOLE_PREENREGISTRE.md` du scratchpad de session). Aucune méthode n'a été ajoutée,
retirée ni modifiée après avoir vu les chiffres, et aucune fenêtre n'a été optimisée.

### Règle de décision, fixée à l'avance

Une méthode n'est retenue que si **les six conditions** sont réunies :

1. MASE < 1 en moyenne sur les 4 plis ;
2. MASE < 1 sur au moins 3 plis sur 4 ;
3. déviance de Poisson meilleure que la baseline de référence B2 ;
4. volume prédit raisonnablement proche du volume réel ;
5. absence de biais catastrophique sur un pli ;
6. le résultat ne dépend ni du seul pli 1, ni du jour extrême 2025-08-19.

**Si aucune méthode ne satisfait ces conditions, aucune méthode n'est forcée.**

### Déclencheur LightGBM, fixé à l'avance

LightGBM n'est lancé **que si** B3 démontre d'abord une valeur ajoutée claire et
cohérente hors échantillon face à B2. Sinon, l'étude s'arrête et conclut.

---

## 3. Méthodes testées

| Code | Méthode | Statut |
|---|---|---|
| **B0** | Prédicteur zéro | Baseline de contrôle (conservée même si mauvaise en déviance) |
| **B1** | Moyenne globale du train | Plancher d'intensité |
| **B2** | Moyenne mobile 4 semaines | **Barre métier officielle** (`baseline_de_reference`) |
| **B2b** | Moyenne mobile 4 semaines, variante strictement causale | Contrôle d'équité (voir §4.3) |
| **B3** | Moyenne par type de jour (ouvré / week-end) | **Candidat principal** |
| **B4** | Naïf saisonnier lag_7 | Contrôle du lag_7 |
| **B4b** | Naïf lag_7, variante strictement causale | Contrôle d'équité |
| **B5** | Poisson par type de jour | Variante statistique |

**Croston / SBA n'ont pas été testés.** Décision assumée et motivée : le protocole les
autorisait uniquement « si cela apporte réellement une comparaison pertinente ». Or
Croston prédit un **taux de demande constant** et est structurellement incapable
d'exprimer l'opposition ouvré/week-end — le seul signal candidat. Il aurait donc été
dominé *par construction* par B3, qui encode exactement cette structure et que B3 teste
déjà dans sa version la plus favorable. Le résultat obtenu (§8) rend d'ailleurs la
question sans objet : puisque même B3 échoue, une méthode structurellement plus pauvre
ne peut pas réussir.

---

## 4. Définition exacte de chaque méthode

Toutes les statistiques (λ, moyennes) sont estimées **uniquement sur le train du pli
considéré**. Aucune n'utilise la fenêtre de validation.

### 4.1 Définitions

- **B0** — `pred = 0.0` sur toute la validation.
- **B1** — `pred = mean(y_train)`, constante.
- **B2** — définition officielle reprise de
  [src/models/baseline.py:279](src/models/baseline.py#L279) : moyenne des décalages
  **7, 14, 21, 28 jours**, alignés **par horodatage** (jointure sur la date, jamais un
  `shift` positionnel — cf. l'avertissement de
  [src/models/baseline.py:69](src/models/baseline.py#L69)), NaN ignorés (`skipna`),
  prévision indéfinie seulement si les quatre occurrences manquent. `cycles_moyenne_mobile: 4`
  et `periode_saisonniere.jour: 7` ont été relus dans la config et vérifiés.
- **B3** — `λ_ouvré = mean(y_train[lundi–vendredi])`, `λ_we = mean(y_train[samedi–dimanche])`.
  Prédiction selon le type du jour à prévoir. **Tout le train, aucune fenêtre optimisée.**
- **B4** — `pred(t) = y(t−7)`, aligné par horodatage.
- **B5** — l'estimateur du maximum de vraisemblance de λ d'une loi de Poisson **est la
  moyenne empirique**. B5 est donc **numériquement identique à B3**, ce qui a été
  vérifié explicitement (`np.allclose` → `True` sur les 4 plis). B5 est reporté par
  transparence, mais **ne constitue pas une méthode distincte** : le compter comme un
  candidat supplémentaire serait un artifice.

### 4.2 Dénominateur du MASE

Calculé avec la fonction officielle `denominateur_mase()`
([src/evaluation/metrics.py:135](src/evaluation/metrics.py#L135)), **sur le train de
chaque pli**, à partir du naïf saisonnier lag_7 aligné par horodatage, seuil
`seuil_denominateur_instable: 0.10`. Toutes les métriques passent par la fonction
officielle `evaluer()`. **Aucune métrique n'a été réécrite.**

| Pli | Dénominateur | n | Statut |
|---|---:|---:|---|
| 1 | **0,590406** | 271 | **exploitable** |
| 2 | **0,685015** | 327 | **exploitable** |
| 3 | **0,757180** | 383 | **exploitable** |
| 4 | **0,763098** | 439 | **exploitable** |

Les quatre dénominateurs sont au-dessus du seuil : **le MASE est légitime au jour sur les
4 plis**, ce qui confirme l'analyse préalable et rend ce test interprétable.

### 4.3 Convention de disponibilité — point méthodologique important

B2 et B4 reposent sur des décalages de la série réelle. Sur une fenêtre de validation de
56 jours, **à partir du 8ᵉ jour ces décalages tombent à l'intérieur de la validation
elle-même** : ils consomment donc des valeurs réelles de la période évaluée.

**C'est la convention officielle du projet** — prévision à horizon un pas, ré-ancrée sur
le réel à chaque pas, **non récursive**. Elle est légitime (chaque prédiction n'utilise
que du passé par rapport à sa propre date) mais elle **avantage mécaniquement B2 et B4**
face à B1 et B3, qui n'ont accès qu'au train.

Pour ne pas fausser la comparaison, **les deux variantes sont rapportées** :

- **(a) convention officielle** — B2, B4 : décalages sur la série complète ;
- **(b) variante strictement causale** — B2b, B4b : seuls les décalages tombant **dans le
  train** sont utilisés ; à défaut, repli sur la moyenne par type de jour du train.
  **Aucune valeur de validation n'entre dans la prévision.**

B0, B1, B3 et B5 sont identiques dans les deux variantes. La décision se lit en priorité
sur la variante (b), qui met toutes les méthodes sur un pied d'égalité.

---

## 5. Folds utilisés

`generer_plis(config, dev)` — **strictement inchangés** : stratégie `fenetre_extensible`,
4 plis de 56 jours.

| Pli | Entraînement | Validation | Jours actifs (valid.) | Volume réel (valid.) | λ_ouvré (train) | λ_we (train) |
|---|---|---|---:|---:|---:|---:|
| **1** | 2025-01-01 → 2025-10-05 | 2025-10-06 → 2025-11-30 | 15 / 56 | 42 | 0,4646 | 0,0250 |
| **2** | 2025-01-01 → 2025-11-30 | 2025-12-01 → 2026-01-25 | 25 / 56 | 49 | 0,5588 | 0,0312 |
| **3** | 2025-01-01 → 2026-01-25 | 2026-01-26 → 2026-03-22 | 24 / 56 | 36 | 0,6439 | 0,0536 |
| **4** | 2025-01-01 → 2026-03-22 | 2026-03-23 → 2026-05-17 | 23 / 56 | 40 | 0,6509 | 0,1094 |

**Le rapport λ_ouvré / λ_we est de 18,6 à 6,0 selon le pli** — l'effet ouvré/week-end est
donc bien présent dans les données d'entraînement de chaque pli. La question est de
savoir s'il se traduit en gain hors échantillon.

---

## 6. Métriques

Rapportées pour chaque pli et chaque méthode : **MASE** (dénominateur officiel du train),
**déviance de Poisson**, **biais signé**, **biais relatif**, **volume prédit**, **volume
réel**, **ratio de volume**, et **MAE à titre informatif seulement**.

**La MAE ne décide de rien.** L'analyse préalable a montré qu'à ce niveau de rareté elle
récompense le prédicteur muet, ce que les résultats ci-dessous confirment de façon
spectaculaire (§10).

---

## 7. Résultats détaillés par pli

### Pli 1 — 2025-10-06 → 2025-11-30 (à commenter séparément)

| Méthode | MASE | Dév. Poisson | Biais | Vol. prévu | Vol. réel | Ratio | MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| **B0 zéro** | **1,2703** | 31,4607 | −0,7500 | 0,0 | 42 | 0,000 | **0,7500** |
| B1 moyenne globale | 1,5362 | 2,6786 | −0,4119 | 18,9 | 42 | 0,451 | 0,9070 |
| B2 mm4s (officiel) | 1,5047 | 9,7778 | −0,2812 | 26,3 | 42 | 0,625 | 0,8884 |
| B2b mm4s (causal) | 1,3547 | 3,4076 | −0,4644 | 16,0 | 42 | 0,381 | 0,7998 |
| **B3 type de jour** | **1,4495** | **2,3080** | −0,4110 | 19,0 | 42 | 0,452 | 0,8558 |
| B4 lag_7 (officiel) | 1,9357 | 20,5966 | 0,0000 | 42,0 | 42 | **1,000** | 1,1429 |
| B4b lag_7 (causal) | 1,4685 | 2,3304 | −0,3998 | 19,6 | 42 | 0,467 | 0,8670 |

**Commentaire séparé, comme prévu.** Le pli 1 est le plus défavorable de tous : **toutes
les méthodes ont un MASE > 1,27**, et **aucune ne bat B0 en MASE**. La cause est celle
identifiée dans l'analyse : le train (janvier→octobre 2025, λ_ouvré = 0,46) est en régime
bas tandis que la validation est déjà en régime haut (42 tx sur 56 jours). **Toutes les
méthodes sous-prévoient massivement** (ratio de volume 0,38 à 0,63), ce qui était attendu
et n'est pas imputable aux méthodes. Seul B4 atteint un ratio de 1,000 — mais par
compensation d'erreurs, avec le pire MASE du tableau (1,94).

### Pli 2 — 2025-12-01 → 2026-01-25

| Méthode | MASE | Dév. Poisson | Biais | Vol. prévu | Vol. réel | Ratio | MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| B0 zéro | 1,2773 | 35,9979 | −0,8750 | 0,0 | 49 | 0,000 | 0,8750 |
| B1 moyenne globale | 1,3410 | 2,1189 | −0,4678 | 22,8 | 49 | 0,465 | 0,9186 |
| B2 mm4s (officiel) | 1,3360 | 3,7012 | 0,0580 | 52,3 | 49 | **1,066** | 0,9152 |
| B2b mm4s (causal) | 1,2035 | 3,1426 | −0,1948 | 38,1 | 49 | 0,777 | 0,8244 |
| **B3 type de jour** | **1,1722** | **1,8757** | −0,4669 | 22,9 | 49 | 0,466 | 0,8030 |
| B4 lag_7 (officiel) | 1,7205 | 18,8504 | −0,0714 | 45,0 | 49 | 0,918 | 1,1786 |
| **B4b lag_7 (causal)** | **1,1299** | **1,8185** | −0,4644 | 23,0 | 49 | 0,469 | 0,7740 |

Aucune méthode sous 1. B3 est la meilleure des méthodes « intensité », mais son MASE
reste à 1,17.

### Pli 3 — 2026-01-26 → 2026-03-22

| Méthode | MASE | Dév. Poisson | Biais | Vol. prévu | Vol. réel | Ratio | MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| **B0 zéro** | **0,8490** | 25,9900 | −0,6429 | 0,0 | 36 | 0,000 | **0,6429** |
| B1 moyenne globale | 0,9385 | 1,2534 | −0,1685 | 26,6 | 36 | 0,738 | 0,7106 |
| B2 mm4s (officiel) | 0,9905 | 4,8261 | 0,0714 | 40,0 | 36 | 1,111 | 0,7500 |
| B2b mm4s (causal) | 1,0161 | 3,0118 | 0,0427 | 38,4 | 36 | 1,066 | 0,7693 |
| **B3 type de jour** | **0,9148** | 1,5727 | −0,1676 | 26,6 | 36 | 0,739 | 0,6927 |
| B4 lag_7 (officiel) | 1,0613 | 9,5401 | 0,1250 | 43,0 | 36 | 1,194 | 0,8036 |
| B4b lag_7 (causal) | 0,9511 | 1,5758 | −0,1020 | 30,3 | 36 | 0,841 | 0,7201 |

Premier pli où des MASE passent sous 1 — **mais c'est B0 (le prédicteur zéro) qui a le
meilleur MASE de tous (0,8490)**. B3 (0,9148) ne bat pas B0.

### Pli 4 — 2026-03-23 → 2026-05-17 (période la plus récente)

| Méthode | MASE | Dév. Poisson | Biais | Vol. prévu | Vol. réel | Ratio | MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| **B0 zéro** | **0,9360** | 29,1607 | −0,7143 | 0,0 | 40 | 0,000 | **0,7143** |
| B1 moyenne globale | 1,0520 | 1,5502 | −0,2188 | 27,7 | 40 | 0,694 | 0,8028 |
| B2 mm4s (officiel) | 1,0355 | 5,8562 | −0,1205 | 33,3 | 40 | 0,831 | 0,7902 |
| B2b mm4s (causal) | 1,0952 | 8,8193 | −0,1983 | 28,9 | 40 | 0,722 | 0,8358 |
| **B3 type de jour** | **0,9363** | **1,5440** | −0,2181 | 27,8 | 40 | 0,695 | 0,7145 |
| B4 lag_7 (officiel) | 1,1466 | 19,5863 | −0,1607 | 31,0 | 40 | 0,775 | 0,8750 |
| B4b lag_7 (causal) | 0,9464 | 3,5943 | −0,2801 | 24,3 | 40 | 0,608 | 0,7222 |

**B3 (0,9363) et B0 (0,9360) sont à égalité à trois décimales près.** Sur la période la
plus récente — celle qui ressemble le plus au test — la moyenne par type de jour fait
*exactement* aussi bien que prédire zéro partout.

---

## 8. Tableau comparatif final

### Moyennes sur les 4 plis

| Méthode | MASE moyen | MASE médian | Plis MASE < 1 | Dév. Poisson | Ratio volume | MAE |
|---|---:|---:|---:|---:|---:|---:|
| **B0 zéro** | **1,0832** | 1,1032 | **2 / 4** | 30,6523 | 0,000 | **0,7455** |
| **B3 type de jour** | **1,1182** | **1,0542** | **2 / 4** | **1,8251** | 0,588 | 0,7665 |
| B5 Poisson type de jour | 1,1182 | 1,0542 | 2 / 4 | 1,8251 | 0,588 | 0,7665 |
| B4b lag_7 (causal) | 1,1240 | 1,0405 | 2 / 4 | 2,3297 | 0,596 | 0,7708 |
| B2b mm4s (causal) | 1,1674 | 1,1494 | **0 / 4** | 4,5953 | 0,737 | 0,8073 |
| **B2 mm4s (officiel — barre métier)** | **1,2167** | 1,1857 | **1 / 4** | 6,0403 | **0,908** | 0,8359 |
| B1 moyenne globale | 1,2169 | 1,1965 | 1 / 4 | 1,9003 | 0,587 | 0,8348 |
| B4 lag_7 (officiel) | 1,4660 | 1,4336 | 0 / 4 | 17,1434 | 0,972 | 1,0000 |

### Plis 2-4 seulement (période récente, hors pli 1 décalé)

| Méthode | MASE moyen | Plis MASE < 1 | Dév. Poisson | Ratio volume |
|---|---:|---:|---:|---:|
| **B3 / B5 type de jour** | **1,0078** | 2 / 3 | **1,6641** | 0,633 |
| B4b lag_7 (causal) | 1,0091 | 2 / 3 | 2,3295 | 0,640 |
| **B0 zéro** | **1,0208** | 2 / 3 | 30,3829 | 0,000 |
| B2b mm4s (causal) | 1,1049 | 0 / 3 | 4,9912 | 0,855 |
| B1 moyenne globale | 1,1105 | 1 / 3 | 1,6408 | 0,632 |
| B2 mm4s (officiel) | 1,1207 | 1 / 3 | 4,7945 | 1,003 |
| B4 lag_7 (officiel) | 1,3095 | 0 / 3 | 15,9923 | 0,963 |

### Confrontation à la règle de décision pré-enregistrée

Appliquée à **B3**, le meilleur candidat :

| # | Condition | Exigence | Résultat B3 | Verdict |
|---|---|---|---|---|
| 1 | MASE < 1 en moyenne sur 4 plis | < 1 | **1,1182** | ❌ **échoue** |
| 2 | MASE < 1 sur ≥ 3 plis | 3 / 4 | **2 / 4** (plis 3 et 4) | ❌ **échoue** |
| 3 | Déviance de Poisson meilleure que B2 | oui | **1,825 vs 6,040** | ✅ réussit |
| 4 | Volume prédit proche du réel | proche | **ratio 0,588** (−41 %) | ❌ **échoue** |
| 5 | Pas de biais catastrophique sur un pli | oui | biais relatif −55 % (pli 1), −53 % (pli 2) | ❌ **échoue** |
| 6 | Ne dépend ni du pli 1 ni du 2025-08-19 | oui | robuste (§11) | ✅ réussit |

> **B3 échoue à 4 des 6 conditions. Aucune autre méthode ne fait mieux.** La règle de
> décision, fixée avant de voir les résultats, conduit à ne retenir **aucune méthode**.

---

## 9. Test spécifique du signal ouvré / week-end

**Question posée :** « Est-ce que connaître uniquement si demain est ouvré ou week-end
améliore réellement la prévision hors échantillon ? »

### B3 contre B2 (barre métier), pli par pli

| Pli | MASE B3 | MASE B2 | Écart MASE | Dév. B3 | Dév. B2 | B3 gagne en MASE ? |
|---|---:|---:|---:|---:|---:|---|
| 1 | 1,4495 | 1,5047 | **−0,055** | 2,308 | 9,778 | ✅ |
| 2 | 1,1722 | 1,3360 | **−0,164** | 1,876 | 3,701 | ✅ |
| 3 | 0,9148 | 0,9905 | **−0,076** | 1,573 | 4,826 | ✅ |
| 4 | 0,9363 | 1,0355 | **−0,099** | 1,544 | 5,856 | ✅ |

**Face à B2, la réponse est oui, et de façon parfaitement cohérente : B3 bat la barre
métier sur les 4 plis sur 4**, en MASE comme en déviance de Poisson (où l'écart est
considérable : 1,83 contre 6,04 en moyenne). Le classement est stable, ce n'est pas un
accident de pli. **Le signal ouvré/week-end est donc réel hors échantillon**, et pas
seulement significatif *in-sample*.

### Mais B3 contre B0 (prédicteur zéro) — le test qui compte vraiment

| Pli | MASE B3 | MASE B0 | B3 gagne ? |
|---|---:|---:|---|
| 1 | 1,4495 | **1,2703** | ❌ non |
| 2 | 1,1722 | **1,2773** | ✅ oui |
| 3 | 0,9148 | **0,8490** | ❌ non |
| 4 | 0,9363 | **0,9360** | ❌ égalité (écart 0,0003) |
| **Moyenne** | **1,1182** | **1,0832** | ❌ **non** |

> **Voici le résultat décisif de ce test.** Connaître le type de jour améliore
> nettement la prévision **par rapport à la barre métier** — mais **ne suffit pas à
> battre le fait de prédire zéro partout**. B3 ne l'emporte que sur 1 pli sur 4, et sur
> le pli le plus récent les deux sont à égalité au millième.
>
> L'interprétation est claire et cohérente avec l'analyse préalable : le signal
> ouvré/week-end dit **quand il ne se passera rien** (λ_we ≈ 0,03–0,11), ce qui est réel
> et utile. Mais les jours ouvrés eux-mêmes n'ont qu'une intensité de 0,46 à 0,65 —
> **soit une médiane toujours nulle**. Savoir qu'un jour est ouvré ne permet donc pas de
> prédire *combien*, seulement de savoir que ce sera « probablement encore zéro, mais un
> peu moins sûrement ». Ce n'est pas assez pour produire une prévision utile.

---

## 10. Analyse du biais et du volume

### Le compromis biais / déviance est irréconciliable

| Méthode | Ratio volume moyen | Dév. Poisson moyenne | Lecture |
|---|---:|---:|---|
| **B0 zéro** | **0,000** | **30,65** | Volume prédit nul : **−100 % de biais**, déviance catastrophique |
| B3 type de jour | 0,588 | **1,83** | Sous-prévoit de 41 %, mais la meilleure déviance |
| B1 moyenne globale | 0,587 | 1,90 | idem |
| B2 mm4s (officiel) | **0,908** | 6,04 | **Meilleur volume**, mais MASE et déviance médiocres |
| B4 lag_7 (officiel) | 0,972 | 17,14 | Excellent volume, pire MASE |

**Ce tableau contient tout le problème du produit.** Les méthodes se répartissent sur
deux régimes qu'aucune ne réconcilie :

- **B0** obtient le meilleur MASE moyen (1,0832) **en prédisant zéro transaction sur les
  167 réalisées en validation**. Sa déviance de Poisson (30,65) le disqualifie
  formellement, et c'est précisément le rôle de contrôle qu'on lui a assigné : il prouve
  que **le MASE lui-même, à ce niveau de rareté, récompense encore le silence**.
- **B3** obtient la meilleure déviance (1,83) et un biais « seulement » de −41 %, mais un
  MASE supérieur à B0.
- **B2 et B4** obtiennent les meilleurs volumes (0,91 et 0,97), mais **par compensation
  d'erreurs** : ils prédisent des valeurs élevées les mauvais jours et ratent les bons,
  d'où des MASE de 1,22 et 1,47.

**Aucune méthode n'est simultanément non biaisée et précise.** Le biais de B3 est
systématiquement négatif sur les 4 plis (−55 %, −53 %, −26 %, −31 %), conséquence directe
de la croissance du produit documentée dans l'analyse (× 1,9 entre les deux moitiés) : la
fenêtre extensible fait toujours remonter le train jusqu'à janvier 2025, période à
0,1 tx/jour, donc **toute moyenne calculée sur le train est structurellement inférieure
au niveau à prédire**.

### Comportement sur les jours actifs et les jours nuls

| Méthode | MAE jours actifs | MAE jours nuls |
|---|---:|---:|
| **B0 zéro** | **2,0000** | **0,0000** |
| B3 type de jour | 1,4815 | 0,3720 |
| B2b mm4s (causal) | 1,4450 | 0,4783 |
| B2 mm4s (officiel) | **1,3688** | 0,5782 |

Lecture directe : **B0 est parfait sur les jours nuls (74 % des jours) et catastrophique
sur les jours actifs.** B3 échange 0,52 point d'erreur sur les jours actifs contre
0,37 point de dégradation sur les jours nuls — et comme les jours nuls sont trois fois
plus nombreux, **l'échange est globalement perdant**. C'est mécaniquement pourquoi B3 ne
bat pas B0 en MASE, malgré une déviance seize fois meilleure.

---

## 11. Analyse du jour extrême 2025-08-19

**Position du jour dans les plis — vérifiée explicitement :**

| Pli | 2025-08-19 est dans… |
|---|---|
| 1 | **le TRAIN** |
| 2 | **le TRAIN** |
| 3 | **le TRAIN** |
| 4 | **le TRAIN** |

Le jour extrême (17 transactions, 6,5 % du volume total) **n'appartient à la validation
d'aucun pli** : il est dans le train des quatre, la fenêtre extensible démarrant toujours
au 2025-01-01. Il ne peut donc pas gonfler artificiellement un résultat de validation.
En revanche il **influence les λ estimés**, et c'est à ce titre que la sensibilité a été
mesurée.

**Méthode de la sensibilité :** on retire le 2025-08-19 **du train** et on recalcule λ,
puis on réévalue sur la validation **inchangée**. Aucune information future n'entre dans
le train — on ne fait qu'*enlever* une observation passée.

| Pli | λ_ouvré avec | λ_ouvré sans | MASE avec | MASE sans | Écart | Ratio vol. avec | sans |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0,4646 | 0,3807 | 1,4495 | **1,4191** | −0,030 | 0,452 | 0,372 |
| 2 | 0,5588 | 0,4759 | 1,1722 | **1,1867** | +0,015 | 0,466 | 0,410 |
| 3 | 0,6439 | 0,5848 | 0,9148 | **0,9092** | −0,006 | 0,739 | 0,674 |
| 4 | 0,6509 | 0,5994 | 0,9363 | **0,9387** | +0,002 | 0,695 | 0,643 |

> **La conclusion est robuste au jour extrême.** Les écarts de MASE sont de ±0,03 au
> maximum, et de signes opposés selon les plis — c'est du bruit, pas un effet. **Retirer
> le 2025-08-19 ne fait basculer aucun verdict** : B3 reste au-dessus de 1 sur les plis 1
> et 2, en dessous sur les plis 3 et 4, et son MASE moyen reste supérieur à celui de B0.
>
> Effet secondaire notable : retirer ce jour **aggrave la sous-prévision** (ratio de
> volume 0,452 → 0,372 au pli 1), puisqu'il abaisse encore λ_ouvré. Le condition n°6 de
> la règle pré-enregistrée est donc satisfaite — mais elle l'est pour une méthode qui
> échoue par ailleurs.

**Dépendance au pli 1 :** vérifiée également. Retirer entièrement le pli 1 (plis 2-4)
laisse B3 à **1,0078 de MASE moyen, toujours > 1**, et toujours devant B0 de seulement
0,013. Le verdict ne dépend donc **pas** du pli 1 non plus.

---

## 12. Décision finale

> **Aucune méthode n'est retenue.**
>
> **Conclusion : règle simple insuffisante — produit non suffisamment prévisible à la
> maille jour.**

La règle de décision pré-enregistrée n'est satisfaite par aucune des méthodes testées.
Le meilleur candidat, **B3 (moyenne par type de jour)**, échoue à 4 des 6 conditions :
MASE moyen de 1,1182 (> 1), MASE < 1 sur 2 plis seulement (< 3), ratio de volume de 0,588
et biais relatif atteignant −55 % sur un pli.

**Le résultat n'est pas un échec du protocole, c'est un résultat.** Il faut noter ce qui
a *réussi* :

- **Le signal ouvré/week-end est confirmé hors échantillon** : B3 bat la barre métier B2
  sur **4 plis sur 4**, en MASE et en déviance de Poisson (1,83 contre 6,04). La
  conclusion de l'analyse préalable était juste.
- **Le MASE est bien exploitable au jour** (dénominateurs 0,59–0,76 sur les 4 plis),
  contrairement aux mailles 15 min et heure.

Mais ces deux succès ne suffisent pas, parce que **la barre à franchir n'est pas B2, c'est
B0**. Avec 74 % de jours nuls et une intensité de 0,46–0,65 transaction les jours ouvrés,
la prévision ponctuelle optimale reste zéro presque partout. B3 capture une structure
**réelle mais d'amplitude trop faible** pour changer une décision opérationnelle.

---

## 13. Recommandation opérationnelle

**Ne pas servir ce produit par un modèle prédictif.** Deux options, par ordre de
préférence :

1. **Recommandée — servir « Alimentation Détaillant » par la règle B3 comme simple
   estimateur d'intensité, sans prétention de prévision ponctuelle**, si un chiffre doit
   absolument être affiché. Elle a la meilleure déviance de Poisson (1,83), bat la barre
   métier sur 4 plis sur 4, et son sens est explicable en une phrase : *« environ
   0,6 transaction par jour ouvré, environ 0,1 le week-end »*. Il faut alors assumer
   explicitement qu'elle **sous-estime le volume d'environ 30 à 40 %** du fait de la
   croissance du produit, et l'accompagner de cette réserve.
2. **Alternative — exclure le produit du périmètre servi** et le traiter comme un volume
   résiduel agrégé avec d'autres produits rares.

**Dans les deux cas, ce produit doit être exclu des moyennes de performance
inter-produits**, ou au minimum signalé : sa MAE de 0,71 (obtenue par B0 en ne prédisant
rien) embellirait artificiellement tout tableau récapitulatif.

**Point d'attention pour l'industrialisation, indépendant du modèle :** les deux libellés
étant des copies exactes, **l'un des deux doit être dédoublonné** avant tout entraînement
multi-produits, faute de quoi cette série pèse double dans l'apprentissage et dans toute
moyenne inter-produits.

**Suivi proposé :** le produit est en croissance nette (× 1,9 en volume, × 2,25 en jours
actifs, λ_ouvré passant de 0,46 à 0,65 entre les plis 1 et 4). **Il mérite d'être
réévalué** lorsqu'il aura franchi durablement le seuil d'une transaction par jour ouvré —
seuil à partir duquel la médiane conditionnelle cesserait d'être nulle et où une
prévision ponctuelle commencerait à avoir un sens.

---

## 14. Décision concernant un éventuel LightGBM

> **LightGBM n'est pas lancé, et il n'est pas proposé.**

Le déclencheur fixé avant l'exécution — « B3 démontre d'abord une valeur ajoutée
suffisamment claire hors échantillon » — **n'est pas rempli** :

- B3 ne bat pas B0 en MASE (1,1182 contre 1,0832) ;
- B3 ne descend sous 1 que sur 2 plis sur 4 ;
- sur le pli le plus récent, B3 et B0 sont à égalité au millième (0,9363 / 0,9360).

Conformément au protocole, **l'étude s'arrête ici**. Lancer un LightGBM serait
injustifiable : il apprendrait sur **446 jours maximum, dont 74 % de zéros**, pour
capturer une structure qu'une règle à **deux paramètres** (λ_ouvré, λ_we) capture déjà
mieux que la barre métier — et qui ne suffit pourtant pas à battre le prédicteur nul.
Un modèle à plusieurs centaines d'arbres n'ajouterait aucune information que ces deux
nombres ne contiennent pas ; il ajouterait de la variance et une illusion de
sophistication.

**Condition de réouverture.** Un LightGBM à la maille jour (objectif Poisson,
`min_data_in_leaf ≥ 50`, features limitées à `est_weekend` + niveau récent, sans Optuna)
ne redeviendra proposable que si, lors d'une réévaluation ultérieure, **une règle simple
atteint d'abord MASE < 1 sur au moins 3 plis sur 4 tout en battant B0**. Tant que le
prédicteur nul reste imbattable, aucun modèle appris n'est justifié.

---

## 15. Contrôles de conformité

| Contrôle | État |
|---|---|
| `config.yaml` inchangé | ✅ lu seul, via `load_config()` |
| Code officiel inchangé | ✅ `baseline.py`, `metrics.py`, `data_preparation.py` lus et **appelés**, jamais modifiés |
| Folds officiels inchangés | ✅ `generer_plis(config, dev)` sans surcharge ni modification |
| Données inchangées | ✅ panel lu en lecture seule |
| `charger_test()` jamais appelé | ✅ tout passe par `decouper_developpement()` |
| Aucun accès au test | ✅ analyse arrêtée au **2026-05-17** |
| Aucun Optuna | ✅ |
| Aucun entraînement complexe | ✅ **aucun LightGBM, XGBoost ou autre** — déclencheur non rempli |
| Aucun tuning | ✅ aucune fenêtre optimisée, aucune méthode ajoutée après résultats |
| Métriques officielles | ✅ `evaluer()` et `denominateur_mase()` utilisés tels quels, **aucune métrique réécrite** |
| Protocole pré-enregistré | ✅ figé avant tout calcul |
| Scripts hors du code officiel | ✅ scratchpad temporaire de session |
| Fichiers créés | ✅ **uniquement** `reports/test_alimentation_detaillant.md` |

---

## Conclusion

**A. Peut-on prévoir ce produit à la maille jour ?**
**Non, pas de façon utile.** La maille jour est bien la seule **mesurable** (dénominateurs
MASE 0,59–0,76, exploitables sur les 4 plis) — mais mesurable ne veut pas dire
prévisible. **Aucune des sept méthodes testées n'atteint MASE < 1 en moyenne**, et la
meilleure performance MASE de toute l'étude (1,0832) est obtenue par **le prédicteur
zéro**, qui ne prédit strictement rien. Avec 74 % de jours nuls et 0,46–0,65 transaction
par jour ouvré, la prévision ponctuelle optimale reste zéro presque partout.

**B. Quelle méthode faut-il retenir, s'il y en a une ?**
**Aucune au sens de la règle de décision pré-enregistrée.** B3 (moyenne par type de jour)
échoue à 4 des 6 conditions. Si un chiffre doit néanmoins être affiché, **B3 est la seule
défendable** : meilleure déviance de Poisson (1,83 contre 6,04 pour la barre métier),
supérieure à B2 sur **4 plis sur 4**, et interprétable en une phrase. Mais elle doit être
présentée comme un **estimateur d'intensité**, pas comme une prévision, et accompagnée de
sa sous-estimation assumée de 30 à 40 %. **B5 (Poisson par type de jour) est
numériquement identique à B3** — l'estimateur du maximum de vraisemblance de λ étant la
moyenne empirique — et ne constitue donc pas une option supplémentaire.

**C. Faut-il conserver une règle simple ou exclure le produit du ML ?**
**Exclure du ML, sans hésitation, et conserver au plus la règle simple B3.** Le signal
ouvré/week-end est réel et confirmé hors échantillon, mais il tient tout entier dans
**deux nombres**. Aucun modèle appris ne peut extraire davantage de 261 transactions dont
la structure se résume à « les jours ouvrés un peu, le week-end presque jamais ».
Le produit reste **en croissance** et mérite une réévaluation lorsqu'il dépassera
durablement une transaction par jour ouvré.

**D. Quelle maille doit être utilisée en production ?**
**La maille jour**, si le produit est servi. Les mailles 15 min et heure sont **exclues** :
leurs dénominateurs MASE (0,011 et 0,040) sont respectivement 10 et 3 fois sous le seuil
d'instabilité de la configuration — **le produit n'y est pas mesurable**, quel que soit le
modèle employé. Servir ce produit à 15 minutes reviendrait à publier un chiffre dont on
ne peut pas évaluer la qualité.

**E. Les deux libellés émission/réception reçoivent-ils exactement la même décision ?**
**Oui, identiquement, et ce n'est pas un choix de commodité mais une nécessité
arithmétique.** L'identité a été revérifiée à la maille jour testée : 502 jours,
**différence maximale 0,0**, volumes 261/261, séries strictement égales. Les évaluer
séparément produirait deux fois exactement les mêmes nombres. **Toute décision prise ici —
non-prévisibilité, exclusion du ML, maille jour, règle B3 en repli — s'applique à
l'identique à « Alimentation Détaillant émission » et à « Alimentation Détaillant
réception »**, et l'un des deux doit être dédoublonné avant tout entraînement
multi-produits.

---

**TESTER terminé → aucune méthode retenue, LightGBM non déclenché.**
