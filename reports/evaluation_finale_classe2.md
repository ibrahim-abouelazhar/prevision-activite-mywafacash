# Classe 2 — Évaluation finale sur le test scellé

**Date d'exécution :** 2026-08-16
**Période de test :** `2026-05-18 → 2026-07-27` — **71 jours**, 3 produits, 213 prévisions
**Ouverture du test :** **unique**, motif journalisé
`"EVALUATION FINALE CLASSE 2 - ouverture unique apres gel"`

Étape **terminale** de la Classe 2. Aucun modèle entraîné, aucun Optuna, aucune
variable créée, aucune fenêtre rebalayée, aucun pli modifié, aucun recalibrage.

---

## 1. Audit de gel

Réalisé **avant** toute lecture du test — `reports/audit_final_classe2.md`,
module `src/models/audit_final_classe2.py`.

| Indicateur | Valeur |
|---|---:|
| Contrôles | **47** |
| Anomalies | **0** |
| Verdict | ✅ **GO** |

Domaines couverts : stratégies (6), définitions (8), causalité (3), protocole (6),
données et étanchéité (8), cohérence des chiffres (5), intégrité (11).

Points saillants vérifiés avant ouverture :

- `MM56_CONVENTION_GELEE is mm56_glissante` — la convention gelée est bien la
  **glissante** ;
- MM56(k=7) est **bit à bit identique** à MM7 (recalcul) ;
- `shift(1)` précède `rolling`, `min_periods` = fenêtre, pour les deux moyennes ;
- injection de futur **+10⁶** : **0** prévision antérieure modifiée, sur les
  3 règles ;
- date maximale du développement = **2026-05-17**, 0 ligne au-delà ;
- les modules de stratégie n'appellent pas `charger_test` (contrôle sur l'**AST**) ;
- aucun artefact d'évaluation préexistant.

---

## 2. Ouverture du test

| Élément | Valeur |
|---|---|
| Fonction | `data_preparation.charger_test()` |
| Confirmation | `je_confirme_evaluation_finale=True` |
| Motif journalisé | `EVALUATION FINALE CLASSE 2 - ouverture unique apres gel` |
| Lignes lues | 2 662 |
| Période lue | 2026-05-18 → 2026-07-27 |
| Nombre d'ouvertures | **1** |

Le garde-fou du projet reste actif et vérifié par test : `charger_test` lève
`PermissionError` sans confirmation explicite **et** sans motif.

### Pourquoi l'historique de développement est utilisé

MM56 exige 56 jours d'historique pour prédire le 2026-05-18. Cet historique est
du **développement, déjà vu** : l'utiliser n'est pas une fuite mais la condition
normale d'une prévision en production. Les règles tournent sur la série continue
développement + test ; **seules les dates du test sont notées**. La causalité
(`shift(1)` avant `rolling`) garantit que la prévision de `t` ne dépend que de
`y(< t)` — revérifié après coup en perturbant juillet 2026 : aucune prévision de
juin ne bouge.

---

## 3. Intégrité des stratégies

Aucune stratégie n'est définie dans le module d'évaluation : les trois règles
sont **importées** telles qu'elles ont été gelées.

| Produit | Fonction gelée | Source |
|---|---|---|
| Virement reçu | `regle_paie_mensuelle` | `validate_subgroup_B.py` |
| Annulation CE | `regle_moyenne_mobile` (k=7) | `validate_subgroup_B.py` |
| Retour CE | `MM56_CONVENTION_GELEE` | `validate_retour_cash_express.py` |

**Vérification par recalcul indépendant** : les prévisions publiées de Retour CE
sont reproduites exactement par `R.mm56_glissante` appliquée à la série.

---

## 4. Virement reçu — règle paie mensuelle

**Verdict développement : 🟢 A** (+84,94 %, 4/4 plis).

### 4.1 Métriques du test

| Méthode | MAE | RMSE | MASE | RMSSE | Biais |
|---|---:|---:|---:|---:|---:|
| **règle paie** | **5 398,30** | 17 571,76 | **0,7346** | 2,3911 | **+1 667,65** |
| lissage exponentiel | 5 909,09 | 15 480,14 | 0,8041 | 2,1064 | +450,57 |
| moyenne mobile 4 s *(baseline métier)* | 6 424,48 | 17 670,49 | 0,8742 | 2,4045 | +468,54 |
| naïf saisonnier | 6 125,44 | 21 932,19 | 0,8335 | 2,9844 | −8,85 |
| persistance | 6 167,79 | 21 825,04 | 0,8393 | 2,9698 | −0,35 |
| zéro | 3 298,89 | 15 555,21 | 0,4489 | 2,1167 | −3 298,89 |

**Gain vs baseline métier : +15,97 %.** Jours gagnés : **29 / 71**.
Volume réel du test : 234 221.

> **Note de lecture sur la baseline « zéro ».** Elle affiche la plus faible MAE
> (3 299) tout en ratant **100 % du volume** (biais = −3 299/jour). C'est le
> piège classique des séries événementielles, déjà documenté sur Retour Cash
> Express : la MAE seule récompense l'abstention. Le **biais** est ici la
> métrique qui départage, et il disqualifie le prédicteur zéro pour tout usage
> opérationnel. Aucune baseline n'a été ajoutée ni retirée après coup.

### 4.2 Jours de paie du test

Le test était la **première mise à l'épreuve réelle** de la convention du
vendredi (vérifiée seulement 6 fois sur 9 en développement, avec **aucune
exception dans un pli de validation**).

| Date prédite | Jour | Dernier ouvré du mois | Report appliqué | Réel | Prévu | Erreur abs. |
|---|---|---|---|---:|---:|---:|
| 2026-06-01 | lundi | 2026-06-30 | **oui** *(report du 2026-05-29, vendredi)* | **1 535** | 98 692 | **97 157** |
| 2026-06-30 | mardi | 2026-06-30 | non | 80 343 | 98 692 | 18 349 |

**Pics réellement observés dans le test :**

| Mois | Date du pic | Volume |
|---|---|---:|
| mai 2026 | **2026-05-20** | 100 972 |
| juin 2026 | 2026-06-30 | 80 343 |
| juillet 2026 | **2026-07-02** | 22 187 |

### 4.3 Problème découvert au test — **non corrigé**

Deux mécanismes distincts se combinent.

**1. Le report du vendredi n'a pas eu lieu.** La règle attend l'événement de fin
mai le **lundi 2026-06-01** (report du vendredi 2026-05-29). L'événement a en
réalité eu lieu le **mercredi 2026-05-20**. La règle engage 98 692 transactions
sur une journée qui n'en porte que 1 535 : **plus grosse erreur unique du test**.

**2. L'événement de mai s'est déplacé au 20.** Ce n'est ni un dernier jour ouvré,
ni un lundi de report — **aucune règle calendaire gelée ne pouvait l'anticiper**.
La règle prédit 305 là où 100 972 sont observés.

> ### ⚠️ Conformément au protocole (§19 de la commande), ce constat est
> **documenté comme problème découvert au test**. La règle n'est **pas**
> modifiée, aucune fenêtre n'est retestée, et **aucune réévaluation n'est
> conduite**. Toute correction relèverait d'une étape ultérieure, avec un
> nouveau jeu de test.

### 4.4 Développement → test

| Élément | Développement | Test | Écart |
|---|---:|---:|---|
| MAE | 976,0 | 5 398,3 | ×5,5 |
| MASE | 0,135 | 0,735 | +0,600 |
| Gain vs MM4s | +84,94 % | **+15,97 %** | **−69,0 pp** |
| Plis / jours gagnés | 4/4 | 29/71 | — |
| Biais | ≈ 0 | +1 668 | sur-prévision |

**La dégradation est réelle, et son mécanisme est identifié.** Le gain de
développement mesurait la performance de la règle **quand elle trouve la bonne
date** — les 3 exceptions au report étaient toutes antérieures au 2025-10-06,
donc hors plis de validation. Le verdict A ne disait rien de la *probabilité* de
trouver la date ; le test a fourni le cas défavorable.

**La règle reste néanmoins la meilleure des six méthodes en MAE et MASE** hors
prédicteur zéro : même en se trompant de date, engager le volume sur un jour
unique coûte moins qu'étaler une masse que personne ne place correctement.

### 4.5 Évolution temporelle

Deux semaines concentrent l'essentiel de l'erreur :

| Semaine | Gain | Cause |
|---|---:|---|
| 2026-05-18 | **−20,2 %** | événement du 20 mai non anticipé (sous-prévision) |
| 2026-06-01 | **−267,7 %** | volume engagé le 1ᵉʳ juin non matérialisé (sur-prévision) |
| 8 autres semaines | jusqu'à **+89,8 %** | estimation du niveau hors paie — correcte |

**Toute la performance du produit se joue sur 2 à 3 journées.**

### 4.6 Limites

Sur un horizon de 71 jours, le produit ne contient que **2 à 3 événements de
paie**. Le résultat entier repose sur ces journées ; la variance
d'échantillonnage est la limite dominante.

---

## 5. Annulation Cash Express — MM7

> ### 🟡 Verdict développement : **B** — prometteuse, non concluante.
> Le test **ne réécrit pas ce verdict historique**. Développement et test sont
> deux étapes distinctes.

### 5.1 Métriques du test

| Méthode | MAE | RMSE | MASE | RMSSE | Biais |
|---|---:|---:|---:|---:|---:|
| lissage exponentiel | **1,3814** | 1,7426 | **0,4871** | 0,6145 | +0,0163 |
| **MM7** | **1,4748** | 1,7983 | **0,5201** | 0,6342 | **−0,0342** |
| persistance | 1,7606 | 2,2921 | 0,6208 | 0,8083 | −0,0423 |
| moyenne mobile 4 s *(baseline métier)* | 1,7641 | 2,2220 | 0,6221 | 0,7836 | +0,3627 |
| naïf saisonnier | 2,0000 | 2,4838 | 0,7053 | 0,8759 | +0,0563 |
| zéro | 2,3803 | 2,9431 | 0,8394 | 1,0379 | −2,3803 |

**Gain vs baseline métier : +16,40 %.** Jours gagnés : **42 / 71**.
Volume réel du test : 169 transactions.

### 5.2 Stabilité et changement de régime

| Élément | Développement | Test |
|---|---:|---:|
| MAE | 2,563 | **1,475** |
| MASE | 0,943 | **0,520** |
| Gain vs MM4s | +5,86 % | **+16,40 %** |
| Plis / jours gagnés | **2/4** | 42/71 |
| Biais | — | **−0,034** |

**Le changement de régime joue cette fois dans le sens favorable.** Le
développement était dominé par la dérive du T4 2025 (**×3,9** en un trimestre),
où aucune méthode de niveau ne pouvait réussir — c'est ce qui expliquait les
2/4 plis. Le test montre une série **stabilisée** autour de 2,4/jour : le régime
dans lequel une moyenne mobile est censée fonctionner.

Le gain triple, le biais est **quasi nul** (−0,034 sur une moyenne de 2,4/jour),
et 8 semaines sur 11 sont gagnées. **La stratégie reste adéquate.**

### 5.3 Ce que le test **ne** dit **pas**

MM7 reste **battue par le lissage exponentiel** sur le test (MAE 1,381 vs 1,475 ;
MASE 0,487 vs 0,520) — **exactement la même hiérarchie qu'en développement**, où
l'écart était de −1,1 %.

Le test **confirme donc les deux moitiés du verdict B** : MM7 est *adéquate*, et
sa *supériorité* n'est toujours pas démontrée. Conformément au gel, **aucune
autre fenêtre ni autre méthode n'a été essayée** après cette observation.

### 5.4 Limites

Le régime du test est **plus facile** que celui du développement. Un bon résultat
sur une série stabilisée ne prouve pas la robustesse à un nouveau changement de
régime — précisément la situation où MM7 avait échoué. 169 transactions sur
71 jours restent un effectif faible.

---

## 6. Retour Cash Express — MM56 glissante

**Verdict développement : 🟢 A** — **+8,98 %** (convention gelée), 4/4 plis.

> La convention utilisée est **exclusivement la glissante**
> (`serie.shift(1).rolling(56, min_periods=56).mean()`). La convention constante
> n'a **pas** été utilisée. Le chiffre de développement de référence est
> **+8,98 %**, non les +11,41 % de la convention écartée.

### 6.1 Métriques du test

| Méthode | MAE | RMSE | MASE | RMSSE | Biais |
|---|---:|---:|---:|---:|---:|
| lissage exponentiel | 0,6142 | 0,6915 | 0,7274 | 0,8190 | +0,0138 |
| **MM56 glissante** | **0,6265** | 0,7066 | **0,7420** | 0,8368 | **+0,0672** |
| zéro | 0,6338 | 0,9269 | 0,7506 | 1,0978 | −0,6338 |
| moyenne mobile 4 s *(baseline métier)* | 0,6514 | 0,8000 | 0,7715 | 0,9474 | −0,0106 |
| persistance | 0,7183 | 0,9714 | 0,8507 | 1,1505 | −0,0141 |
| naïf saisonnier | 0,7183 | 1,0000 | 0,8507 | 1,1843 | −0,0986 |

**Gain vs baseline métier : +3,82 %.** Jours gagnés : **35 / 71**.
Volume réel du test : **45 transactions**.

### 6.2 Développement → test

| Élément | Développement (convention gelée) | Test |
|---|---:|---:|
| MAE | 0,8463 | **0,6265** |
| MASE | 1,1845 | **0,7420** |
| Gain vs MM4s | **+8,98 %** | **+3,82 %** |
| Plis / jours gagnés | 4/4 | 35/71 |
| Biais | — | +0,067 |

**Le niveau absolu des erreurs s'améliore, mais le gain relatif se réduit.** Ce
n'est pas une contradiction : sur le test, **toutes** les méthodes de niveau se
resserrent — la baseline MM4s passe elle aussi de ~0,93 à 0,651. Quand la série
se calme, l'écart entre deux estimateurs de niveau se réduit mécaniquement.

### 6.3 Cohérence avec le diagnostic

Le diagnostic de développement était : **processus de Poisson à taux lentement
croissant**, ACF détendue nulle à tous les lags, MM56 **au niveau de l'oracle**.

Le test le confirme :

- **35 jours gagnés sur 71** — très proche du partage à parité attendu de deux
  estimateurs quasi équivalents évalués sur du bruit pur ;
- **gains et pertes hebdomadaires alternent sans structure** (6 semaines
  positives, 5 négatives, faibles amplitudes) ;
- la stratégie ne « bat » pas la baseline jour après jour : elle est **légèrement
  mieux centrée en moyenne**.

**Le biais léger (+0,067/jour)** est cohérent avec l'inertie assumée d'une fenêtre
de 56 jours sur une série dont le niveau a cessé de croître : la moyenne longue
reste un peu au-dessus du niveau courant. C'est le **coût connu et accepté** de
la robustesse, documenté **avant** l'ouverture du test.

### 6.4 Limites

**45 transactions sur 71 jours** — le bruit de tirage domine toute
interprétation. Le nombre **56 reste non optimal** (plateau plat de 14 à
168 jours en développement) ; le test ne tranche pas davantage cette question et
**aucun balayage n'a été relancé**.

---

## 7. Comparaison finale des trois produits

| Produit | Stratégie | MAE | RMSE | MASE | RMSSE | Biais | Gain baseline | Jours gagnés | Verdict test |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Virement reçu | règle paie | 5 398,30 | 17 571,76 | 0,7346 | 2,3911 | +1 667,65 | **+15,97 %** | 29/71 | 🟠 dégradé |
| Annulation CE | MM7 | 1,4748 | 1,7983 | **0,5201** | 0,6342 | −0,0342 | **+16,40 %** | 42/71 | 🟢 confirmé |
| Retour CE | MM56 glissante | 0,6265 | 0,7066 | 0,7420 | 0,8368 | +0,0672 | +3,82 % | 35/71 | 🟢 confirmé |

> ### ⚠️ Les MAE absolues ne sont **pas** comparables entre produits
>
> Les volumes du test vont de **45** (Retour CE) à **234 221** (Virement reçu) —
> un facteur **5 200**. Une MAE de 5 398 et une MAE de 0,63 ne se comparent pas.
>
> Les grandeurs comparables sont le **MASE**, le **gain relatif** et la
> **proportion de jours gagnés**.

**Les trois stratégies ont un MASE < 1**, donc battent le naïf saisonnier de leur
produit — y compris Virement reçu malgré son décalage d'événement.

---

## 8. Développement vs test

| Produit | MAE dev | MAE test | MASE dev | MASE test | Gain dev | Gain test | Écart de gain |
|---|---:|---:|---:|---:|---:|---:|---:|
| Virement reçu | 976,0 | 5 398,30 | 0,135 | 0,735 | +84,94 % | +15,97 % | **−69,0 pp** |
| Annulation CE | 2,563 | 1,4748 | 0,943 | 0,520 | +5,86 % | +16,40 % | **+10,5 pp** |
| Retour CE | 0,8463 | 0,6265 | 1,185 | 0,742 | +8,98 % | +3,82 % | **−5,2 pp** |

### Ne pas lire les pourcentages seuls

Les trois produits illustrent **trois relations différentes** entre gain et
niveau d'erreur :

| Produit | Gain | Niveau d'erreur | Lecture correcte |
|---|---|---|---|
| Virement reçu | s'effondre | **se dégrade** | dégradation **réelle** — la règle a manqué ses dates |
| Annulation CE | triple | **s'améliore** | amélioration **réelle** — régime stabilisé |
| Retour CE | se réduit | **s'améliore** | **ni l'un ni l'autre** — le problème est devenu plus facile pour toutes les méthodes |

Le cas de **Retour CE** montre pourquoi le gain relatif seul induit en erreur :
un gain qui baisse pendant que l'erreur absolue baisse aussi ne signale pas une
dégradation de la stratégie, mais un **changement de difficulté du problème**.

**Le biais est la grandeur la plus révélatrice** : quasi nul pour Annulation CE
(−0,034) et Retour CE (+0,067), mais **+1 668/jour pour Virement reçu** — la
signature directe du volume engagé sur une journée qui ne l'a pas reçu.

---

## 9. Analyse des erreurs

### Périodes difficiles

| Produit | Semaines perdues | Nature |
|---|---:|---|
| Virement reçu | **2 / 11** | mais elles portent presque toute l'erreur (−20,2 % et −267,7 %) |
| Annulation CE | 3 / 11 | faibles, sans structure |
| Retour CE | 5 / 11 | alternance sans structure — bruit de Poisson |

### Changements de régime

- **Annulation CE** — changement de régime **entre** développement et test : la
  dérive ×3,9 du T4 2025 a cessé, la série s'est stabilisée. Favorable à MM7.
- **Retour CE** — la croissance observée depuis septembre 2025 s'est aplatie sur
  le test, ce qui explique le biais positif résiduel de MM56.
- **Virement reçu** — pas un changement de régime de niveau, mais un
  **déplacement de la date de l'événement** (20 mai au lieu du dernier jour
  ouvré / lundi de report).

### Sur- et sous-prévisions

| Produit | Biais | Nature |
|---|---:|---|
| Virement reçu | **+1 668** | sur-prévision concentrée sur **une seule journée** (2026-06-01), et sous-prévision massive le 2026-05-20 |
| Annulation CE | −0,034 | **centré** — aucun biais systématique |
| Retour CE | +0,067 | légère sur-prévision, inertie assumée de MM56 |

> Cette analyse **sert à expliquer les résultats, pas à les optimiser**. Aucune
> correction n'en est dérivée.

---

## 10. Limites

### Limites du dispositif

1. **Horizon court** — 71 jours ; **2 à 3 événements de paie seulement** pour
   Virement reçu. Le résultat de ce produit tient sur 2 ou 3 journées.
2. **Une seule période** — mai à juillet 2026. Aucune saisonnalité annuelle n'est
   testée ; le Ramadan n'y figure pas.
3. **Volumes faibles** — 169 transactions (Annulation CE) et **45** (Retour CE)
   sur 71 jours. Une poignée de tirages déplace les métriques.
4. **Aucun test de significativité** n'est praticable, et aucun n'est rapporté :
   il ne produirait qu'une fausse précision.
5. **Une seule ouverture** — par construction, aucun intervalle de confiance
   empirique ne peut être construit sur des ouvertures répétées.

### Limites statistiques par produit

| Produit | Limite |
|---|---|
| Virement reçu | La règle a manqué ses dates sur le seul cas réellement testé. L'échantillon d'événements est de 2. |
| Annulation CE | Régime du test **plus facile** que celui du développement ; ne prouve pas la robustesse à un nouveau changement de régime. |
| Retour CE | 45 transactions — bruit de Poisson dominant ; 56 toujours non démontré optimal. |

### Limites métier — inchangées depuis le gel

- **Virement reçu** — la convention exacte de l'émetteur quand le dernier jour
  ouvré tombe un vendredi reste **non documentée**. Le test suggère fortement
  qu'elle **n'est pas** celle qui avait été inférée. **Question à l'encadrant.**
- **Retour Cash Express** — nature métier du produit et cause de sa croissance
  **toujours inconnues**. Aucune interprétation n'est inventée.

---

## 11. Verdict final Classe 2

Le verdict distingue **trois choses différentes** — les confondre serait
précisément l'erreur que le protocole cherche à éviter.

| Produit | Stratégie | **Développement** | **Test** | **Décision opérationnelle** |
|---|---|---|---|---|
| **Virement reçu** | règle paie | 🟢 **A** *(+84,94 %, 4/4)* | 🟠 **Dégradé** *(+15,97 %, MASE 0,735)* | **Conserver, sous réserve** — meilleure des six méthodes, mais la convention de date doit être **confirmée par l'émetteur** avant déploiement |
| **Annulation CE** | MM7 | 🟡 **B** *(+5,86 %, 2/4)* | 🟢 **Confirmé** *(+16,40 %, MASE 0,520)* | **Conserver** — adéquate, biais nul ; le verdict de développement **reste B** |
| **Retour CE** | MM56 glissante | 🟢 **A** *(+8,98 %, 4/4)* | 🟢 **Confirmé** *(+3,82 %, MASE 0,742)* | **Conserver** — erreur absolue améliorée, gain réduit par le resserrement général |

### Contradictions — assumées, non masquées

**1. Virement reçu : A en développement, dégradé au test.**
La contradiction est **réelle** et n'est pas atténuée. Son explication est
identifiée : le verdict A décrivait la performance de la règle **quand elle
trouve la bonne date**, non sa probabilité de la trouver — toutes les exceptions
connues étaient hors plis de validation. Le test a fourni le cas défavorable.

**2. Annulation CE : B en développement, bon résultat au test.**
Le verdict de développement **reste B**. Le test ne le réécrit pas — et ne
suffirait pas à le faire : MM7 reste battue par le lissage exponentiel sur le
test, **exactement comme en développement**. Le test confirme les deux moitiés
du verdict B.

**3. Retour CE : gain divisé par plus de 2, erreur absolue améliorée.**
Ce n'est pas une contradiction mais une leçon de lecture : le gain relatif mesure
un **écart entre méthodes**, pas une qualité de prévision.

### Portée des conclusions

Ces résultats mesurent le comportement de trois stratégies gelées sur **71 jours**.
Ils **ne prouvent aucune généralisation universelle** : sur des séries de 45 à
169 transactions, et sur 2 à 3 événements de paie, la variance
d'échantillonnage reste la limite dominante de l'interprétation.

---

## 12. Ce qui n'a **pas** été fait après l'ouverture du test

| Action | État |
|---|---|
| Stratégie modifiée | ❌ **NON** |
| Réentraînement | ❌ **NON** |
| Autre fenêtre testée | ❌ **NON** |
| Autre baseline ajoutée | ❌ **NON** |
| Feature créée | ❌ **NON** |
| Optuna lancé | ❌ **NON** |
| Recalibrage sur le test | ❌ **NON** |
| Choix de stratégie révisé après résultats | ❌ **NON** |
| Test rouvert | ❌ **NON** — ouverture unique |

Le problème découvert sur la convention de date de Virement reçu (§4.3) est
**documenté comme problème découvert au test**. Il n'a **pas** été corrigé, et
aucune réévaluation n'a été conduite.

---

## 13. Artefacts produits

| Artefact | Chemin |
|---|---|
| Module d'audit | `src/models/audit_final_classe2.py` |
| Module d'évaluation | `src/models/evaluate_final_classe2.py` |
| Rapport d'audit | `reports/audit_final_classe2.md` |
| Rapport final | `reports/evaluation_finale_classe2.md` *(ce document)* |
| Notebook final | `notebooks/16_evaluation_finale_classe2.ipynb` |
| Constructeur du notebook | `notebooks/build_16_evaluation_finale_classe2.py` |
| Prédictions | `data/processed/evaluation_finale_classe2_predictions.csv` — **213 lignes** |
| Métriques | `data/processed/evaluation_finale_classe2_metriques.csv` — 18 lignes |
| Synthèse | `data/processed/evaluation_finale_classe2_synthese.csv` — 3 lignes |
| Tests avant ouverture | `tests/test_audit_final_classe2.py` |
| Tests après évaluation | `tests/test_evaluation_finale_classe2.py` |

---

## 14. Traçabilité — SHA-256

Relevés **avant** l'ouverture du test, recalculés **après** l'évaluation.

| Fichier | SHA-256 (avant = après) |
|---|---|
| `src/models/validate_subgroup_B.py` | `cd531a6be0e20440692d7b9355dc0b7178f075c223b2d43c6febfb5e6dc2fdb5` |
| `src/models/validate_retour_cash_express.py` | `ba9a13933f72b60b037f13583762d8c1a137a4cfb40beaaf90ee293892591d17` |
| `src/models/baseline.py` | `cefb22b3a7ea7731869bed4b3b645d4db3235cb2f9baa914015641588c68e427` |
| `src/evaluation/metrics.py` | `b4dc9b2d4dce93abd766dcbc6766c23a003c7381d9124f3b5c09d62ffba66152` |
| `src/models/data_preparation.py` | `5a6b164d5ca2fa94267e3552d5785713801b533db660b67e9abcdf1d30705325` |
| `reports/harmonisation_classe2.md` | `509d6c3d5e14254a459108adf3b4e199247579f68ee105e3ea298db223c5f187` |
| `reports/validation_sous_groupe_B.md` | `dcd5ccdea1ac4a36d9ebbf7a7cbce4f3c6c451cb25867af2bb67345aec8f7da5` |
| `reports/validation_retour_cash_express.md` | `31bb88c649b9b6ab6c3dd6245abc9c347c6e4962cc535c10ba1a2df5cf8e081d` |
| `notebooks/15_synthese_classe2.ipynb` | `ae5276d2214318aad9395841c80ba3a0c9a3ddb8850bc83e7289fb0fbf4e97dd` |
| `tests/test_harmonisation_classe2.py` | `3283fef225868cbf3b460f44b0b2a82018171c11f31918413be6dca346c93159` |

✅ **Aucun fichier de stratégie n'a changé pendant l'évaluation** (vérifié par
assertion dans le notebook et par `test_les_fichiers_de_strategie_sont_intacts_apres_evaluation`).

### Journal d'exécution

| Élément | Valeur |
|---|---|
| Date / heure | 2026-08-16 |
| Période de test | 2026-05-18 → 2026-07-27 |
| Règles utilisées | `regle_paie_mensuelle`, `regle_moyenne_mobile` (k=7), `MM56_CONVENTION_GELEE` (glissante, k=56) |
| Lignes évaluées | **213** (3 produits × 71 jours) |
| Ouvertures du test | **1** |
| Branche Git | `experimentation` |
| HEAD | `6a8e22f` |

---

## 15. État Git

Branche `experimentation`, HEAD `6a8e22f`. Fichiers **créés** par cette étape :

- `src/models/audit_final_classe2.py`
- `src/models/evaluate_final_classe2.py`
- `reports/audit_final_classe2.md`
- `reports/evaluation_finale_classe2.md`
- `notebooks/16_evaluation_finale_classe2.ipynb`
- `notebooks/build_16_evaluation_finale_classe2.py`
- `tests/test_audit_final_classe2.py`
- `tests/test_evaluation_finale_classe2.py`
- `data/processed/evaluation_finale_classe2_{predictions,metriques,synthese}.csv`

**Aucun fichier de stratégie modifié.** Le pipeline ML principal, les modèles A
et C, les données historiques, les plis officiels et le protocole d'évaluation
sont inchangés.

---

## 16. Tests

| Suite | Portée | Résultat |
|---|---|---|
| `tests/test_audit_final_classe2.py` | état **avant** ouverture | **30 passed** |
| `tests/test_evaluation_finale_classe2.py` | état **après** évaluation | **32 passed** |
| **Total** | | **62 passed, 0 failed** |

### Séparation avant / après — et pourquoi rien n'est falsifié

Les contrôles de type « aucun résultat de test préexistant » (**DATA-05**) sont
des contrôles d'**ANTÉRIORITÉ** : ils constatent que le test n'a pas encore été
ouvert, et **basculent naturellement** une fois l'évaluation réalisée.

Ils **n'ont pas été falsifiés** pour faire croire que le test est encore fermé.
À la place :

1. ils sont déclarés de gravité `anteriorite` — **informatifs, non bloquants** ;
2. l'audit expose son état temporel explicitement via `rapport.test_deja_ouvert`,
   qui vaut désormais **`True`** ;
3. le verdict **GO** qui a autorisé l'ouverture est celui, **daté**, de
   `reports/audit_final_classe2.md` — il porte sur l'intégrité des stratégies,
   qui reste vérifiée après coup ;
4. un test dédié
   (`test_l_audit_declare_honnetement_que_le_test_est_ouvert`) **exige** que
   l'audit déclare le test ouvert.

---

# CLASSE 2 — ÉVALUATION FINALE TERMINÉE

**Test** : ouvert **une seule fois**, `2026-05-18 → 2026-07-27`, 71 jours,
3 produits, 213 prévisions.

| Produit | Stratégie | MASE test | Gain test | Statut |
|---|---|---:|---:|---|
| Virement reçu | règle paie | 0,735 | +15,97 % | 🟠 dégradé — problème de date découvert au test |
| Annulation CE | MM7 | 0,520 | +16,40 % | 🟢 confirmé — verdict développement **reste B** |
| Retour CE | MM56 glissante | 0,742 | +3,82 % | 🟢 confirmé |

**Stratégies modifiées après ouverture : NON. Réentraînement : NON.
Optimisation après test : NON.**

**Intégrité des artefacts : ✅ OK** — 10/10 fichiers identiques avant et après.
