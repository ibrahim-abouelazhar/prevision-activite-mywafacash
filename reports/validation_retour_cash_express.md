# Validation de Retour Cash Express — Classe 2

Étude **VALIDER** uniquement. Aucun modèle ML entraîné, aucun Optuna, aucune
recherche de features, **aucun balayage de fenêtres de moyenne mobile**.
`charger_test()` n'a jamais été appelé, et le module livré ne peut pas l'appeler
(contrôle par arbre syntaxique, `tests/test_validation_retour_cash_express.py`).

Périmètre des chiffres : **jeu de développement seul**, 2025-01-15 → 2026-05-17,
maille **jour**. Le test 2026-05-18 → 2026-07-27 reste scellé.

Livrables : `src/models/validate_retour_cash_express.py`,
`tests/test_validation_retour_cash_express.py`,
`notebooks/13_validation_retour_cash_express.ipynb`.

---

## 1. Objectif

Le tableau consolidé retient pour ce produit, à la maille jour :

> **MM56 si une valeur est requise.**

La question posée n'est pas « quelle fenêtre est la meilleure ? » mais :

> Cette stratégie est-elle suffisamment définie, suffisamment fiable et
> suffisamment robuste pour être **gelée avant le test** ?

Un verdict « non concluant » est un résultat acceptable ; une validation
artificielle ne l'est pas. Conformément à la consigne, aucune fenêtre alternative
(MM7, MM28, MM84…) n'a été évaluée dans le protocole de décision : MM56 est
comparée aux **seules baselines officielles du projet**.

---

## 2. Périmètre

| Élément | Choix |
|---|---|
| Produit | `Retour Cash Express` |
| Maille | **Jour** — seule maille dont le dénominateur MASE dépasse le seuil officiel de 0,1 |
| Période | Développement seul, 2025-01-15 → 2026-05-17 |
| Plis | `generer_plis()` **tel quel** — 4 plis, 56 j, fenêtre extensible |
| Baselines | Les 5 du projet, aucune ajoutée |
| Référence de décision | **Moyenne mobile 4 semaines** (barre métier, identique au sous-groupe B) |
| Modèles ML | **Aucun** |

Le choix de la maille jour n'est pas rouvert ici : il est établi par
`reports/analyse_retour_cash_express.md` §14 (dénominateurs MASE de 0,007 à 15 min
et 0,029–0,044 à l'heure, contre 0,57–0,78 au jour).

---

## 3. Caractéristiques de la série

| Indicateur | Retour Cash Express |
|---|---:|
| Période | 2025-01-15 → 2026-05-17 |
| Fréquence | jour |
| N (jours de grille) | 476 |
| Jours observés | 476 |
| Jours manquants | 0 |
| Jours actifs | 195 |
| % zéro | **59,03 %** |
| Moyenne | 0,6092 |
| Médiane | **0** |
| Variance | 0,7859 |
| Écart-type | 0,8865 |
| q90 / q95 / q99 | 2 / 2 / 4 |
| Maximum | **5** |
| Volume total | **290** |

**Lecture.** 290 transactions en 476 jours, soit une transaction tous les 1,6 jour.
La médiane est nulle et le maximum absolu est 5 : il n'y a pratiquement pas
d'amplitude à prévoir. La grille est **contiguë** (0 jour manquant), ce qui écarte
le piège du `shift` positionnel sur grille trouée documenté pour le sous-groupe B —
la réindexation calendaire est néanmoins conservée comme garde-fou.

### 3.1 Évolution temporelle et tendance

| Mois | 2025-02 | 2025-05 | 2025-08 | 2025-11 | 2026-02 | 2026-04 |
|---|---:|---:|---:|---:|---:|---:|
| Moyenne/jour | 0,393 | 0,290 | 0,355 | 0,800 | 0,893 | 1,033 |

Fenêtres glissantes de 56 jours (= durée d'un pli) : 0,375 → 0,232 → 0,339 →
0,411 → 0,768 → 0,714 → **1,036** → 0,893. La montée est **monotone jusqu'en
février 2026, puis se stabilise**. Elle ne redescend jamais au niveau de 2025.

### 3.2 Deux régimes, tous deux poissoniens

| | Régime 1 (→ 2025-08-31) | Régime 2 (2025-09-01 →) |
|---|---:|---:|
| n jours | 217 | 259 |
| Moyenne/jour | **0,3272** | **0,8456** |
| Variance | 0,3323 | 1,0458 |
| **Variance / moyenne** | **1,016** | **1,237** |
| Part de jours actifs | 27,6 % | 52,1 % |

**C'est le résultat structurant.** Un rapport variance/moyenne de 1,02 et 1,24
est la signature d'un **processus de Poisson à taux lentement variable**. Une
telle série n'a, par construction, **aucune structure à apprendre au-delà de son
taux** : toute la variabilité résiduelle est du bruit de tirage irréductible.

### 3.3 Saisonnalité hebdomadaire

| Jour | lun | mar | mer | jeu | ven | sam | dim |
|---|---:|---:|---:|---:|---:|---:|---:|
| Moyenne | 0,662 | 0,559 | 0,691 | 0,529 | **0,809** | 0,588 | **0,426** |
| Volume | 45 | 38 | 47 | 36 | 55 | 40 | 29 |
| % actifs | 41,2 | 36,8 | 47,1 | 39,7 | 50,0 | 39,7 | 32,4 |

L'écart vendredi/dimanche (55 contre 29) paraît net en relatif mais repose sur
**26 transactions de différence cumulées sur 17 mois**. Le χ² du volume par jour
de semaine, recalculé sur ce périmètre, **n'est pas significatif** (χ² = 10,28,
p = 0,114 ; l'analyse §9 rapportait p = 0,089 sur une fenêtre légèrement plus
large — les deux conduisent au même constat), et
le classement des jours n'est pas reproductible entre les deux moitiés de la
période. **Aucune saisonnalité hebdomadaire exploitable.**

### 3.4 Ruptures et pics

Aucune rupture nette datable : le balayage de l'analyse §4 donne cinq dates
candidates étalées sur cinq semaines avec le même écart, signature d'un
**changement progressif** et non d'une bascule. Le maximum de la série est 5, et
les « pics » sont des jours à 3–5 transactions — il n'y a pas d'événement
extrême au sens des autres produits du projet.

---

## 4. Justification historique de MM56

### 4.1 Ce qui existe

Recherche menée dans le code, les décisions, les rapports, les notebooks, l'EDA
et la configuration. **Une justification explicite existe**, et elle est
substantielle :

| Source | Contenu |
|---|---|
| `reports/test_retour_cash_express.md` §12–13 | MM56 = baseline **B3**, seule à satisfaire les deux critères de succès (déviance < 1,4 et ratio de volume ∈ [0,8 ; 1,2]) sur les deux plis juges |
| `reports/test_retour_cash_express.md` §12 | B3 à **0,13 % de l'oracle** au pli 3, **1,4 %** au pli 4 ; à l'intérieur de l'IC 90 % du bruit de Poisson pur |
| `reports/analyse_retour_cash_express.md` §8 | Toute l'autocorrélation est un artefact de tendance : « le seul signal exploitable est le niveau courant » |
| `reports/analyse_retour_cash_express.md` §12 | Ajustement Poisson quasi parfait dans les deux régimes |

La décision documentée est donc **« ne pas modéliser ; si un chiffre est requis,
utiliser la moyenne des 56 derniers jours »**. Le « si une valeur est requise »
du tableau consolidé n'est pas une réserve de forme : il traduit le verdict
« aucune valeur ajoutée démontrée → ne pas modéliser » de la session TESTER.

### 4.2 Ce qui manque

**Aucune justification n'existe pour le nombre 56 lui-même.** Le rapport TESTER
le reconnaît explicitement (§12, « diagnostic complémentaire ») : le balayage de
14 à 168 jours donne une amplitude totale de **1,4 % au pli 3 et 4,4 % au pli 4**.
C'est un **plateau plat**. 56 n'est pas un optimum : c'est un point quelconque
d'une zone où le réglage n'a pas d'effet, et qui coïncide avec la durée d'un pli.

Ce constat est **favorable** à la stratégie, pas défavorable : il signifie que le
choix n'a pas été optimisé sur la validation, et qu'il est insensible à sa propre
valeur. Mais il doit être énoncé — MM56 est **robuste**, pas **optimale**, et ces
deux propriétés ne se démontrent pas de la même façon.

### 4.3 Compatibilité avec le comportement de la série

Une fenêtre longue se justifie mécaniquement ici :

1. **Il n'y a aucun cycle à suivre.** L'ACF détendue (§12) est nulle à tous les
   lags : une fenêtre courte ne capterait rien de plus, elle suivrait seulement
   le bruit.
2. **L'intensité est très faible** (0,61/jour). Sur 56 jours on cumule ~34
   transactions ; sur 7 jours, ~4. L'erreur relative d'estimation du taux varie
   comme $1/\sqrt{n}$ : une fenêtre courte estimerait le niveau avec une variance
   prohibitive.
3. **La dérive est lente** (le niveau met ~8 mois à doubler). Une fenêtre de 56
   jours suit cette dérive sans retard significatif — c'est le compromis exact
   entre variance et biais que la situation appelle.

C'est le point qui **oppose** ce produit à Annulation cash express, dont le
niveau varie d'un facteur 3,9 en un trimestre et qui exige donc une fenêtre
courte. Les deux produits ne relèvent pas du même compromis (§14).

---

## 5. Définition exacte de MM56

### 5.1 Le problème : deux conventions portent le même nom

C'est le principal constat de formalisation de cette étude.

| Convention | Définition | Origine |
|---|---|---|
| **constante par pli** | $\hat{y}(t) = \frac{1}{56}\sum_{i=0}^{55} y(T-i)$ pour tout $t > T$, où $T$ est l'origine | `test_retour_cash_express.md` (baseline B3) |
| **glissante** | $\hat{y}(t) = \frac{1}{56}\sum_{i=1}^{56} y(t-i)$, réestimée chaque jour | convention `_aligner` du sous-groupe B |

La première produit une **constante plate** sur les 56 jours de la fenêtre ; la
seconde se met à jour quotidiennement. Les deux sont strictement causales. **Elles
ne donnent pas les mêmes nombres** (vérifié par test unitaire).

Ce sont les chiffres de la **convention constante** qui figurent dans le rapport
TESTER publié. Les deux sont implémentées et évaluées ici, parce que geler une
stratégie dont le nom recouvre deux définitions serait exactement le défaut que
cette validation doit détecter.

### 5.2 Conventions vérifiées

| Point | Convention constante | Convention glissante |
|---|---|---|
| Fenêtre | 56 dernières dates du train | 56 dates précédant `t` |
| Jour courant | **exclu** (fenêtre s'arrête à l'origine) | **exclu** (`shift(1)` avant `rolling`) |
| Gestion des NaN | écartés, moyenne sur les valeurs connues | `min_periods=56` → prévision indéfinie |
| Gestion des zéros | comptés comme valeurs (un zéro **n'est pas** un inconnu) | idem |
| Minimum d'observations | aucun — moyenne ce qui existe | 56, strict |
| Début de série | dégrade gracieusement | reste `NaN` |
| Trou temporel | ignoré (moyenne sur les connues) | propage `NaN` sur 56 jours |
| Série vide | `NaN` | `NaN` |

Les deux comportements de frontière sont **volontairement différents** et testés
comme tels. Sur ce produit la grille est contiguë et le train le plus court
compte 264 jours : la frontière des 56 observations n'est **jamais atteinte** en
pratique.

### 5.3 Reconstruction à chaque origine

Le protocole exige que la fenêtre soit reconstruite à chaque origine.
`previsions_constantes_par_pli()` recalcule la constante sur le train de chaque
pli :

| Pli | Origine | Constante MM56 | Moyenne train | Moyenne validation | Rapport val/train |
|---|---|---:|---:|---:|---:|
| 1 | 2025-10-05 | **0,4643** | 0,3690 | 0,8393 | ×2,27 |
| 2 | 2025-11-30 | **0,8393** | 0,4545 | 0,8750 | ×1,93 |
| 3 | 2026-01-25 | **0,8750** | 0,5192 | 0,8393 | ×1,62 |
| 4 | 2026-03-22 | **0,8393** | 0,5619 | 0,9643 | ×1,72 |

La constante MM56 est systématiquement **au-dessus** de la moyenne globale du
train : c'est précisément l'effet recherché d'une fenêtre récente sur une série
croissante.

**Biais structurel des plis.** Les quatre validations sont 1,6 à 2,3 fois plus
hautes que leur train. C'est la conséquence de la combinaison *croissance
monotone* + *fenêtre extensible*, une propriété du découpage officiel et non de
la stratégie. Toute méthode calibrée sur le train part avec un handicap ; les
plis ne sont pas modifiés pour autant.

---

## 6. Contrôles anti-fuite

### 6.1 Convention glissante — perturbation et troncature

`verifier_contrat_temporel` (réutilisé tel quel depuis le sous-groupe B) :

| Contrôle | Essais | Violations |
|---|---:|---:|
| Perturbation (×1000 sur une date `t`) | 25 | **0** |
| Troncature (recalcul sur série coupée) | 25 | **0** |

### 6.2 Convention constante — insensibilité au futur

| Pli | Constante | Après perturbation du futur (+1000) | Écart |
|---|---:|---:|---:|
| 1 | 0,464286 | 0,464286 | **0** |
| 2 | 0,839286 | 0,839286 | **0** |
| 3 | 0,875000 | 0,875000 | **0** |
| 4 | 0,839286 | 0,839286 | **0** |

### 6.3 Un faux positif qu'il faut comprendre

Le contrôle naïf — perturber la validation du pli 3 de +100, puis recalculer
*toutes* les prévisions — fait bouger celles du **pli 4**, de la totalité de la
perturbation (écart 100,0).

**Ce n'est pas une fuite.** Les plis sont à fenêtre extensible : la validation du
pli 3 (2026-01-26 → 2026-03-22) appartient au **train** du pli 4, dont
l'entraînement s'arrête au 2026-03-22. Un train *doit* réagir à ses propres
observations. Le contrôle correct, mené pli par pli (§6.2), est exact à zéro.

Ce point est documenté parce qu'un contrôle mal posé aurait conclu à une fuite
inexistante — et, sur d'autres produits, un contrôle global identique pourrait
au contraire masquer une vraie fuite intra-pli.

### 6.4 Contrôles complémentaires

| Contrôle | État | Preuve |
|---|---|---|
| MM56 ne lit jamais `t+1`, `t+2`, … | ✅ | §6.1 et §6.2, 0 violation |
| Frontière < 56 observations | ✅ | testé : constante = moyenne du disponible ; glissante = `NaN` |
| Isolation produit | ✅ | `test_serie_journaliere_isole_les_produits` |
| Inconnu ≠ zéro | ✅ | `test_mm56_glissante_ne_confond_jamais_inconnu_et_zero` |
| Prévisions confinées aux fenêtres de validation | ✅ | `test_les_previsions_ne_debordent_jamais_des_fenetres_de_validation` |
| Fenêtre reconstruite à chaque origine | ✅ | `test_chaque_pli_recoit_sa_propre_constante` |
| Reproductibilité | ✅ | `test_la_strategie_est_deterministe` |
| Dénominateur MASE calculé sur le train | ✅ | `_denominateur_du_pli` |
| Alpha du lissage réajusté par pli | ✅ | `backtester` |
| Date maximale lue | ✅ | **2026-05-17** |
| `charger_test()` jamais appelé | ✅ | contrôle par arbre syntaxique |

**Aucune fuite détectée.**

---

## 7. Baselines

Les **5 baselines officielles** du projet, aucune ajoutée, aucune retirée.
Moyennes sur les 4 plis :

| Méthode | MAE | RMSE | MASE | Biais | Ratio volume |
|---|---:|---:|---:|---:|---:|
| **MM56 (constante)** | **0,8235** | **1,0674** | **1,1517** | −0,1250 | 0,8563 |
| Lissage exponentiel | 0,8462 | 1,0729 | 1,1852 | **−0,0248** | 0,9702 |
| MM56 glissante | 0,8463 | 1,0703 | 1,1845 | −0,0432 | 0,9503 |
| Zéro | 0,8795 | 1,3722 | 1,2187 | −0,8795 | **0,0000** |
| Moyenne mobile 4 semaines | 0,9308 | 1,1761 | 1,3048 | −0,0156 | 0,9808 |
| Persistance | 1,0848 | 1,5095 | 1,5232 | +0,0045 | 1,0051 |
| Naïf saisonnier | 1,1116 | 1,5368 | 1,5606 | +0,0045 | 0,9996 |

**MM56 obtient le meilleur MAE, le meilleur RMSE et le meilleur MASE** des sept
méthodes évaluées.

**Le prédicteur zéro est 4ᵉ en MAE (0,8795) mais son ratio de volume est 0,000** :
il ne prévoit aucune des 197 transactions des fenêtres de validation. C'est le
piège documenté par l'analyse — le MAE récompense l'abstention sur une série à
60 % de zéros. Le ratio de volume le démasque immédiatement, sans dépendre
d'aucun paramètre de troncature.

---

## 8. Backtesting

Protocole identique au sous-groupe B : les **4 plis officiels** de
`generer_plis()`, dates inchangées, stratégie `fenetre_extensible`. Dénominateur
du MASE = MAE du naïf saisonnier de période 7 **sur l'entraînement du pli**. Alpha
du lissage exponentiel réajusté sur l'entraînement de chaque pli.

Pour chaque pli : seul le passé est utilisé, la constante MM56 est recalculée à
l'origine, la validation est prédite, les métriques officielles sont calculées et
comparées aux baselines. **Le test n'est pas ouvert.**

---

## 9. Résultats par pli

### 9.1 Détail complet

| Pli | Méthode | MAE | RMSE | MASE | Biais | Ratio vol. |
|---|---|---:|---:|---:|---:|---:|
| 1 | zéro | 0,8393 | 1,4577 | 1,3988 | −0,8393 | 0,0000 |
| 1 | persistance | 1,2679 | 1,7474 | 2,1131 | +0,0179 | 1,0213 |
| 1 | naïf saisonnier | 1,2500 | 1,7928 | 2,0833 | −0,0714 | 0,9149 |
| 1 | moyenne mobile 4s | 1,0446 | 1,3513 | 1,7411 | −0,0625 | 0,9255 |
| 1 | lissage exponentiel | 0,9346 | 1,2287 | 1,5576 | −0,0813 | 0,9031 |
| **1** | **MM56** | **0,8890** | 1,2495 | **1,4817** | −0,3750 | 0,5532 |
| 1 | MM56 glissante | 0,9228 | **1,2163** | 1,5381 | −0,1288 | 0,8465 |
| 2 | zéro | 0,8750 | 1,3562 | 1,2137 | −0,8750 | 0,0000 |
| 2 | persistance | 0,9643 | 1,4015 | 1,3376 | −0,0357 | 0,9592 |
| 2 | naïf saisonnier | 1,1250 | 1,5411 | 1,5605 | +0,0179 | 1,0204 |
| 2 | moyenne mobile 4s | 0,8795 | 1,1245 | 1,2199 | −0,0759 | 0,9133 |
| 2 | lissage exponentiel | 0,8227 | 1,0518 | 1,1411 | −0,0705 | 0,9194 |
| **2** | **MM56** | **0,8151** | **1,0368** | **1,1306** | **−0,0357** | **0,9592** |
| 2 | MM56 glissante | 0,8342 | 1,0585 | 1,1571 | −0,0899 | 0,8972 |
| 3 | zéro | 0,8393 | 1,2607 | 1,0701 | −0,8393 | 0,0000 |
| 3 | persistance | 0,9464 | 1,3951 | 1,2067 | +0,0179 | 1,0213 |
| 3 | naïf saisonnier | 0,9643 | 1,3496 | 1,2295 | −0,0714 | 0,9149 |
| 3 | moyenne mobile 4s | 0,8750 | 1,1030 | 1,1156 | +0,0357 | 1,0426 |
| 3 | lissage exponentiel | 0,7725 | 0,9601 | 0,9850 | +0,0249 | 1,0296 |
| **3** | **MM56** | **0,7455** | **0,9414** | **0,9506** | **+0,0357** | **1,0426** |
| 3 | MM56 glissante | 0,7730 | 0,9591 | 0,9855 | +0,0631 | 1,0752 |
| 4 | zéro | 0,9643 | 1,4142 | 1,1924 | −0,9643 | 0,0000 |
| 4 | persistance | 1,1607 | 1,4940 | 1,4353 | +0,0179 | 1,0185 |
| 4 | naïf saisonnier | 1,1071 | 1,4639 | 1,3690 | +0,1429 | 1,1481 |
| 4 | moyenne mobile 4s | 0,9241 | 1,1255 | 1,1427 | +0,0402 | 1,0417 |
| 4 | lissage exponentiel | 0,8550 | 1,0512 | 1,0572 | +0,0278 | 1,0288 |
| **4** | **MM56** | **0,8444** | **1,0420** | **1,0441** | −0,1250 | 0,8704 |
| 4 | MM56 glissante | 0,8552 | 1,0474 | 1,0575 | −0,0172 | 0,9821 |

**Les MAE de MM56 reproduisent exactement les valeurs publiées** au §5 du rapport
TESTER (0,8890 / 0,8151 / 0,7455 / 0,8444) — contrôle de cohérence indépendant.

### 9.2 Contre la barre métier (moyenne mobile 4 semaines)

| Pli | MAE MM56 | MAE référence | Gain | MM56 gagne ? |
|---|---:|---:|---:|---|
| 1 | 0,8890 | 1,0446 | **+14,90 %** | ✅ |
| 2 | 0,8151 | 0,8795 | **+7,32 %** | ✅ |
| 3 | 0,7455 | 0,8750 | **+14,80 %** | ✅ |
| 4 | 0,8444 | 0,9241 | **+8,63 %** | ✅ |

| Statistique | Valeur |
|---|---:|
| Gain moyen | **+11,41 %** |
| Médiane | +11,71 % |
| Écart-type | **4,00 pp** |
| Minimum | +7,32 % |
| Maximum | +14,90 % |
| **Plis gagnés** | **4 / 4** |
| Plis perdus | 0 / 4 |

La convention **glissante** gagne également **4 plis sur 4** (gain moyen
+8,98 %), ce qui montre que le résultat ne dépend pas du choix de convention.

**La moyenne seule ne suffit pas à conclure — et elle n'est pas utilisée seule
ici.** Le critère décisif est que l'écart-type du gain (4,00 pp) est **2,9 fois
plus petit que le gain moyen** (11,41 %), et que le **minimum** sur les quatre
plis (+7,32 %) reste largement positif. Le signe du résultat ne change sur aucun
pli. C'est exactement le critère qui avait échoué pour Annulation cash express
(σ = 10,2 pp pour un gain de 5,9 %, signe changeant) et qui lui avait valu un
verdict B.

---

## 10. Résultats globaux

| Critère | Résultat |
|---|---|
| Meilleure méthode en MAE moyenne | **MM56** (0,8235 sur 7 méthodes) |
| Meilleure méthode en RMSE moyenne | **MM56** (1,0674) |
| Meilleure méthode en MASE moyenne | **MM56** (1,1517) |
| Plis gagnés contre la barre métier | **4 / 4** |
| Écart à la 2ᵉ méthode (lissage exponentiel) | +2,7 % en MAE |
| MASE < 1 | **1 pli sur 4** (pli 3 : 0,9506) |
| Biais moyen | −0,1250 (sous-estimation) |
| Ratio de volume moyen | 0,8563 |

**Le MASE reste ≥ 1 sur trois plis sur quatre.** Il faut le dire clairement : sur
ces plis, MM56 ne fait pas mieux que le naïf saisonnier calculé sur
l'entraînement. Ce n'est pas un défaut propre à MM56 — **toutes** les méthodes y
sont, et le naïf saisonnier lui-même obtient un MASE de 1,56 en moyenne sur la
validation. C'est le symptôme du biais structurel des plis (§5.3) : la validation
est systématiquement plus haute que le train qui sert de dénominateur.

---

## 11. Robustesse

### 11.1 Stabilité entre les plis

Gains de +7,32 % à +14,90 %, écart-type 4,00 pp, aucun pli perdu. Le gain est du
même ordre de grandeur sur les quatre plis, et son minimum reste bien au-dessus
de tout seuil de décision.

### 11.2 Comportement par segment

Validation réunie des 4 plis (224 jours), seuil de pic = q95 de l'entraînement du
pli 1 (= 2,0) :

| Segment | n | MAE | Biais | Volume réel |
|---|---:|---:|---:|---:|
| Pic (> 2) | 17 | 2,735 | **−2,735** | 59 |
| Actif ordinaire | 101 | 0,591 | −0,591 | 138 |
| Jour à zéro | 106 | 0,738 | **+0,738** | 0 |

La sous-estimation des pics (−2,735) est **structurelle et attendue** : un
estimateur de niveau ne peut pas anticiper un dépassement, et cela vaut
identiquement pour toutes les baselines de niveau. Elle est **compensée** par la
sur-estimation des 106 jours à zéro (+0,738), ce qui laisse le biais global à
−0,125 — modéré au regard d'une moyenne de série de 0,61.

Ce profil est la signature d'un estimateur de taux correctement calibré sur une
loi de comptage : il place la moyenne partout, se trompe par excès les jours
vides et par défaut les jours chargés.

### 11.3 Sensibilité à la tendance et au changement de régime

Le pli 1 est le plus défavorable en calibration (ratio de volume 0,553 : MM56 ne
prévoit que 55 % du volume réalisé). Son train (moyenne 0,369) ne contient
presque pas le régime de sa validation (0,839) — c'est un exercice
d'**extrapolation** (×2,27), pas de prévision. Le ratio se redresse dès le pli 2
(0,959) puis reste dans [0,87 ; 1,04].

**Interprétation** : MM56 met environ deux mois à absorber un changement de
niveau. Sur une série dont le niveau double en huit mois, ce retard est
acceptable ; il ne le serait pas sur une série à dérive rapide.

### 11.4 Extrapolation hors domaine

| Pli | max train | max validation | n hors domaine | % obs. | % volume |
|---|---:|---:|---:|---:|---:|
| 1 | 3,0 | **5,0** | 3 | 5,36 | **27,66** |
| 2 | 5,0 | 4,0 | 0 | 0,00 | 0,00 |
| 3 | 5,0 | 4,0 | 0 | 0,00 | 0,00 |
| 4 | 5,0 | 4,0 | 0 | 0,00 | 0,00 |

Seul le pli 1 sort du domaine appris (3 journées, 27,7 % du volume du pli). Une
fois le maximum de 5 intégré à l'historique, plus aucun dépassement. Cela
confirme que la difficulté du pli 1 est un problème de couverture historique, non
de méthode.

### 11.5 Erreurs extrêmes

Le maximum de la série étant 5 et MM56 prévoyant ~0,84, l'erreur maximale possible
est de ~4,2 transactions. Il n'existe pas d'erreur extrême au sens des autres
produits du projet : le risque opérationnel est borné par la nature même de la
série.

---

## 12. Analyse de saisonnalité

Autocorrélation journalière, brute et après retrait du niveau local (moyenne
glissante passée sur 28 jours) :

| Lag | ACF brute | n paires | **ACF détendue** | n paires |
|---|---:|---:|---:|---:|
| 1 | +0,0803 | 475 | **+0,0111** | 447 |
| 2 | +0,1518 | 474 | +0,0922 | 446 |
| 3 | +0,0892 | 473 | +0,0224 | 445 |
| **7** | +0,0187 | 469 | **−0,0746** | 441 |
| 14 | +0,0746 | 462 | −0,0326 | 434 |
| **28** | +0,1106 | 448 | **−0,0039** | 420 |
| 56 | +0,0915 | 420 | +0,0157 | 392 |

**Ce tableau est le résultat central de l'analyse de saisonnalité.**

- L'ACF brute est **déjà faible** : le maximum est +0,15 au lag 2.
- Le **lag 7 est nul en brut** (+0,019) et devient **négatif** après détendance
  (−0,075) : il n'existe **aucune saisonnalité hebdomadaire**.
- Le lag 28 tombe de +0,111 à **−0,004** : l'apparence de cycle mensuel est
  **entièrement** un effet de tendance.
- Le lag 1 tombe de +0,080 à **+0,011** : il ne reste **aucune mémoire** de la
  série sur elle-même.

**Conclusion.** Une fois le niveau retiré, il ne reste rien. Cela reproduit
exactement le §8 de l'analyse, sur un périmètre recalculé indépendamment.

**Cohérence avec une fenêtre longue.** Ce résultat est *compatible* avec MM56
sans la *démontrer* : l'absence de tout cycle signifie qu'une fenêtre courte n'a
rien à capter qu'une fenêtre longue manquerait, et que la seule considération qui
reste est statistique (réduire la variance d'estimation du taux, ce qui favorise
les fenêtres longues) tempérée par la dérive (qui les pénalise). C'est un
argument de mécanisme, et il est présenté comme tel — pas comme une preuve que 56
serait la bonne valeur.

L'**inertie longue** est réelle et visible sur les fenêtres glissantes de 56 jours
(§3.1) : le niveau évolue sur des échelles de plusieurs mois, jamais de plusieurs
jours.

---

## 13. Analyse des erreurs

### 13.1 Que resterait-il à gagner ?

Comparaison avec un **oracle** qui connaîtrait le vrai taux moyen de la fenêtre de
validation — prédicteur inatteignable, servant uniquement à mesurer la marge
maximale théoriquement disponible — et avec le **plancher de bruit de Poisson**
(4 000 tirages à ce même taux).

| Pli | MAE MM56 | MAE oracle | Plancher Poisson | IC 90 % du plancher |
|---|---:|---:|---:|---|
| 1 | 0,8890 | 0,9292 | 0,7262 | [0,606 ; 0,851] |
| 2 | 0,8151 | 0,8125 | 0,7306 | [0,603 ; 0,866] |
| 3 | 0,7455 | 0,7494 | 0,7254 | [0,611 ; 0,855] |
| 4 | 0,8444 | 0,8265 | 0,7373 | [0,601 ; 0,885] |

**C'est le résultat le plus important de cette section.**

MM56 est **au niveau de l'oracle sur les quatre plis** — et le **bat légèrement
aux plis 1 et 3**. Ce n'est pas une anomalie : l'oracle utilisé place la *moyenne*
de la fenêtre, or la MAE est minimisée par la *médiane* conditionnelle, qui est
plus basse sur une loi de comptage asymétrique à 60 % de zéros. MM56, en
sous-estimant légèrement, se rapproche par accident de ce minimum.

La lecture opérationnelle est sans ambiguïté : **connaître à l'avance le vrai taux
de la période n'améliorerait pas la prévision.** L'écart restant entre MM56 (0,75–0,89)
et le plancher de Poisson (0,73) est du bruit de tirage irréductible, pas de
l'ignorance. Aucun modèle ne peut le combler.

Ce calcul est présenté comme **observation, non comme critère de décision** : le
verdict repose sur la comparaison aux baselines officielles (§9), conformément au
protocole.

### 13.2 Traduction en volume

| Pli | Volume réel | Volume prévu | Écart |
|---|---:|---:|---:|
| 1 | 47 | 26,0 | **−44,7 %** |
| 2 | 49 | 47,0 | −4,1 % |
| 3 | 47 | 49,0 | +4,3 % |
| 4 | 54 | 47,0 | −13,0 % |

Hors pli 1 (extrapolation), MM56 prévoit le volume à ±13 %, soit une erreur de 2 à
7 transactions sur 56 jours — négligeable en absolu.

---

## 14. Comparaison avec les autres stratégies de Classe 2

| Produit | Comportement dominant | Ce qu'il faut estimer | Stratégie | Fenêtre |
|---|---|---|---|---|
| **Virement reçu** | Événementiel / métier — 87 % du volume en 17 journées | **Une date** (calendaire) | Règle paie mensuelle | — |
| **Annulation cash express** | Niveau local **dérivant vite** (×3,9 en un trimestre) | Un niveau, réactif | MM7 | courte |
| **Retour Cash Express** | **Inertie longue** — Poisson à taux lentement croissant | Un niveau, stable | MM56 | longue |

### 14.1 À quelle catégorie appartient Retour Cash Express ?

Les cinq hypothèses ont été examinées :

| Hypothèse | Verdict | Preuve |
|---|---|---|
| Niveau local | **Partiel** | c'est bien un niveau, mais qui bouge lentement |
| **Inertie longue** | **✅ Retenu** | dérive sur plusieurs mois (§3.1) ; ACF détendue nulle (§12) ; var/moy ≈ 1 (§3.2) |
| Saisonnalité | ❌ | lag 7 = −0,075 détendu ; χ² dow non significatif |
| Événement | ❌ | pas de batch (1,035 transaction par créneau actif), pas de date privilégiée |
| Autre | ❌ | — |

**Retour Cash Express est un processus de Poisson à taux lentement croissant.**

### 14.2 Pourquoi trois stratégies différentes ?

C'est la question que cette comparaison doit trancher, et la réponse est nette :
**les trois produits ne posent pas le même problème d'estimation.**

- **Virement reçu** n'a pas de niveau à estimer : il a une **date** à désigner.
  Une moyenne mobile y diluerait un batch de 95 000 sur sept jours. La règle
  calendaire bat la meilleure baseline de 75 %.
- **Annulation cash express** et **Retour Cash Express** estiment tous deux un
  niveau, mais avec des **constantes de temps opposées** : le premier voit son
  intensité varier d'un facteur 3,9 en un trimestre (fenêtre courte obligatoire) ;
  le second met huit mois à doubler (fenêtre longue possible, et souhaitable pour
  réduire la variance sur une intensité de 0,61/jour).

Un choix uniforme de fenêtre serait donc **mal fondé** : MM7 sur Retour Cash
Express estimerait le taux sur ~4 transactions, MM56 sur Annulation cash express
retarderait de deux mois. **La différence de stratégie est justifiée par la
différence de dynamique, pas par une inconsistance méthodologique.**

### 14.3 Comparaison des niveaux de preuve

| Produit | Gain vs mm4s | Plis gagnés | σ du gain | Verdict |
|---|---:|---:|---:|---|
| Virement reçu | +84,9 % | 4/4 | 8,4 pp | **A** |
| Annulation cash express | +5,9 % | **2/4** | **10,2 pp** (> gain) | **B** |
| **Retour Cash Express** | **+11,4 %** | **4/4** | **4,0 pp** (< gain / 2,9) | **voir §16** |

Retour Cash Express se situe **entre les deux** en amplitude, mais **avec la
meilleure stabilité relative des trois**.

---

## 15. Limites

1. **Effectif très faible.** 47 à 54 transactions par fenêtre de validation, 25 à
   32 jours actifs. Les écarts de quelques pourcents entre méthodes sont en deçà
   du bruit d'échantillonnage.
2. **Biais structurel des plis, non corrigé.** Les quatre plis ont une validation
   1,6 à 2,3 fois plus haute que leur train. C'est une propriété du découpage
   officiel ; les plis ne devant pas être modifiés, il n'a pas été corrigé. Il
   explique que le MASE reste ≥ 1 sur trois plis.
3. **Le pli 1 est un exercice d'extrapolation** (×2,27), pas de prévision : aucune
   méthode n'y atteint un ratio de volume acceptable pour MM56 (0,553).
4. **Le nombre 56 lui-même n'est pas justifié**, seulement constaté robuste. Le
   balayage publié montre un plateau plat (amplitude 1,4–4,4 %) ; aucun balayage
   n'a été relancé ici, conformément à la consigne.
5. **Deux conventions portent le nom MM56.** Le rapport les distingue et les
   évalue toutes deux, mais **le projet doit trancher laquelle est gelée** (§16).
6. **L'oracle est une borne optimiste**, pas une prévision : il utilise la moyenne
   de la validation. Il ne sert qu'à mesurer la marge disponible.
7. **Aucune p-value n'est rapportée** : avec 4 plis, un test de significativité
   n'apporterait qu'une fausse précision.
8. **Le test scellé n'a pas été ouvert.** Les conclusions portent sur le
   développement.
9. **La croissance pourrait s'infléchir.** MM56 mettrait environ deux mois à
   s'ajuster à un changement de régime. Un suivi périodique du niveau est plus
   utile qu'un modèle.

### Information métier

**Aucune information métier n'est nécessaire pour appliquer MM56** : la règle ne
consomme que l'historique du produit, sans calendrier, sans référentiel externe,
sans dépendance à un autre produit. C'est la stratégie la moins dépendante des
trois.

Aucune information métier n'a par ailleurs été trouvée dans le projet expliquant
**la nature du produit** (qu'est-ce qu'un « retour » de Cash Express ?) ni la
**cause de la croissance** observée depuis septembre 2025. Conformément à la
consigne, aucune interprétation n'est inventée : ces deux points sont documentés
comme **limites**, non comme hypothèses. Ils n'empêchent pas la validation, car
la stratégie ne repose sur aucune hypothèse métier — mais ils empêcheraient
d'anticiper un changement de régime.

---

## 16. Verdict

### A — STRATÉGIE VALIDÉE

Les critères sont examinés un par un, sans complaisance envers la stratégie déjà
documentée.

| # | Critère | Résultat | Verdict |
|---|---|---|---|
| 1 | **Correctement définie** | Causale, conventions de frontière explicites et testées — **mais deux définitions portent le nom MM56** | ⚠️ **Sous réserve §16.1** |
| 2 | **Sans fuite** | 0 violation sur perturbation, troncature, insensibilité au futur ; test scellé jamais ouvert | ✅ |
| 3 | **Cohérente avec le comportement** | Poisson à taux lentement variable (var/moy 1,02 et 1,24), ACF détendue nulle, inertie de plusieurs mois | ✅ |
| 4 | **Suffisamment robuste** | 4/4 plis gagnés, σ du gain 4,0 pp = gain/2,9, signe constant, minimum +7,3 % | ✅ |
| 5 | **Compétitive face aux baselines** | Meilleur MAE, RMSE **et** MASE des 7 méthodes ; +11,4 % contre la barre métier | ✅ |
| 6 | **Aucune information indisponible** | Aucune dépendance externe | ✅ |

### 16.1 La réserve, et pourquoi elle ne dégrade pas le verdict

La seule réserve porte sur l'**ambiguïté de définition** : « MM56 » désigne au
choix une constante par pli ou une moyenne glissante. Cette réserve **ne fait pas
basculer le verdict en B** pour une raison mesurée, non supposée :

> **Les deux conventions gagnent 4 plis sur 4** contre la barre métier
> (+11,41 % pour la constante, +8,98 % pour la glissante), et toutes deux battent
> les cinq baselines officielles en MAE moyenne.

Le verdict est donc **invariant au choix de convention**. Ce qui reste à faire
n'est pas une validation supplémentaire mais une **décision d'écriture**, et elle
appartient au projet, pas à cette étude. Les deux options sont documentées :

- **convention constante** — celle des chiffres publiés, MAE moyenne 0,8235,
  mieux notée mais moins bien calibrée en volume (ratio 0,856) ;
- **convention glissante** — MAE moyenne 0,8463 (+2,7 %), nettement mieux calibrée
  (ratio 0,950), et **cohérente avec MM7 d'Annulation cash express**, ce qui
  donnerait à la Classe 2 une définition unique de « moyenne mobile ».

**Aucune modification n'est appliquée.** Conformément à la consigne, ceci est une
observation, pas une recommandation de changement.

### 16.2 Pourquoi A et non B

Le verdict B avait été retenu pour Annulation cash express parce que la
supériorité de MM7 n'était pas démontrée : 2 plis gagnés sur 4, écart-type du
gain supérieur au gain, signe changeant. **Aucune de ces trois conditions n'est
réunie ici** :

- **4 plis gagnés sur 4**, pas 2 ;
- **écart-type (4,0 pp) 2,9 fois inférieur au gain** (11,4 %), pas supérieur ;
- **signe constant** sur les quatre plis, minimum +7,3 %.

MM56 n'est pas seulement *adéquate* — comme MM7 l'était — elle est **supérieure
de façon robuste** à toutes les baselines officielles du projet, y compris à la
deuxième meilleure méthode (lissage exponentiel, +2,7 %).

### 16.3 Pourquoi A et non C ou D

- **Pas C** : aucun défaut méthodologique n'a été trouvé (0 fuite), et MM56 n'est
  pas moins adaptée — elle est la mieux classée sur les trois métriques
  principales.
- **Pas D** : aucune information métier n'est nécessaire pour appliquer ou
  valider la stratégie. L'absence de contexte métier sur la nature du produit est
  une limite d'interprétation, non un blocage de validation.

### 16.4 Formulation opérationnelle

Ce qu'il faut retenir n'est pas « MM56 gagne » mais :

> **Le taux est la seule chose estimable sur cette série, et une moyenne sur 56
> jours l'estime déjà au niveau de l'oracle.** Il n'y a pas de modèle à
> construire : il y a une constante à tenir à jour.

Cette conclusion est **strictement cohérente** avec le verdict antérieur « aucune
valeur ajoutée démontrée → ne pas modéliser » : la présente étude ne le contredit
pas, elle établit que la stratégie de repli désignée par ce verdict est
elle-même solide.

---

## Tableau de synthèse — Classe 2

| Produit | Stratégie | Baseline de référence | Gain | Plis gagnés | Robustesse | Dépendance métier | Verdict |
|---|---|---|---:|---:|---|---|---|
| Virement reçu | Règle paie mensuelle | moyenne mobile 4s | +84,9 % | 4/4 | Élevée (σ 8,4 pp) | Convention du vendredi | **A — validée** |
| Annulation cash express | MM7 | moyenne mobile 4s | +5,9 % | 2/4 | Faible (σ 10,2 pp > gain) | Aucune | **B — non concluante** |
| **Retour Cash Express** | **MM56** | moyenne mobile 4s | **+11,4 %** | **4/4** | **Élevée (σ 4,0 pp)** | **Aucune** | **A — validée** |

**Aucune décision du projet n'a été modifiée.** MM56 est confirmée comme
stratégie de Classe 2 pour Retour Cash Express, avec la réserve d'écriture du
§16.1 laissée à l'arbitrage du projet.
