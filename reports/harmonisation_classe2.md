# Harmonisation et gel de la Classe 2

Étape de **synthèse et de gel**. Aucun modèle ML entraîné, aucun Optuna, aucune
nouvelle variable, **aucun balayage de fenêtres**, aucun pli modifié.
`charger_test()` n'a jamais été appelé.

Périmètre : jeu de développement seul, 2025-01-15 → 2026-05-17, maille **jour**.
Le test 2026-05-18 → 2026-07-27 reste **scellé**.

Livrables : `notebooks/15_synthese_classe2.ipynb`,
`tests/test_harmonisation_classe2.py`, ce rapport.

---

## 1. Objectif

Deux objectifs distincts :

**A. Harmoniser et geler** les trois stratégies de Classe 2 avant l'unique
ouverture du test final — ce qui suppose de trancher le seul point resté ouvert :
la **convention MM56**.

**B. Produire une synthèse présentable** retraçant l'ensemble du travail sur ces
trois produits, du diagnostic à la stratégie finale.

Le but n'est **pas** d'obtenir les meilleurs chiffres possibles, mais une Classe 2
scientifiquement défendable, cohérente, causale, reproductible et interprétable.

---

## 2. Périmètre

| Produit | Stratégie | Verdict | Étude source |
|---|---|---|---|
| Virement reçu | Règle paie mensuelle | 🟢 A | `validation_sous_groupe_B.md` |
| Annulation cash express | MM7 | 🟡 B | `validation_sous_groupe_B.md` |
| Retour Cash Express | MM56 | 🟢 A | `validation_retour_cash_express.md` |

**Ne relèvent pas de cette étape** : le sous-groupe B de la Classe 1 (notion
distincte malgré le recouvrement de périmètre), le modèle A, le modèle C, le
pipeline ML principal.

---

## 3. État des études existantes

Les trois études individuelles sont **terminées** et ne sont pas rouvertes.
Aucune conclusion n'est réécrite ; les chiffres sont repris des rapports
existants et **revérifiés par recalcul** dans le notebook de synthèse.

| Étude | Statut | Verdict |
|---|---|---|
| ANALYSER + TESTER Retour Cash Express | terminée | ne pas modéliser ; MM56 si valeur requise |
| Validation sous-groupe B (Virement reçu, Annulation CE) | terminée | A et B |
| Validation Retour Cash Express | terminée | A |

**Contrôle de cohérence.** Le backtest unifié du notebook reproduit exactement les
chiffres publiés : +84,94 % / 4 plis pour Virement reçu, +5,86 % / 2 plis pour
Annulation CE, et les MAE 0,8890 / 0,8151 / 0,7455 / 0,8444 du rapport TESTER pour
la convention constante de MM56 (vérifié par test automatique).

---

## 4. Virement reçu

**Stratégie gelée :** règle paie mensuelle. **Verdict : A — validée.**

$$\hat{y}(t) = \begin{cases}
\mathrm{med}\{v_1, v_2, v_3\} & \text{si } t \text{ est un jour de paie} \\
\frac{1}{7}\sum_{i=1}^{7} y^{\ast}(t-i) & \text{sinon}
\end{cases}$$

où $v_1,v_2,v_3$ sont les volumes des 3 derniers jours de paie antérieurs à $t$
(médiane, non moyenne), et $y^{\ast}$ la série privée de ses jours de paie.

**Jour de paie** = dernier jour ouvré du mois, **reporté au lundi ouvré suivant**
si ce jour est un vendredi.

| Élément | Valeur |
|---|---:|
| MAE moyenne (4 plis) | **976,0** |
| MASE moyenne | 0,135 |
| Gain vs moyenne mobile 4 s | **+84,94 %** |
| Plis gagnés | **4 / 4** |
| σ du gain | 8,35 pp |
| Ratio de volume sur jours de paie | 0,978 |

**Particularité.** 87 % du volume tient en 17 journées : prévoir ce produit, c'est
prévoir **quand** elles tombent. La règle *s'engage* sur un jour unique là où un
modèle à perte Poisson dilue la masse (13–29 % de restitution contre 97,8 %).

**Convention du vendredi — chiffres corrigés, à ne pas réécrire.** La détection
des événements est de **13/17** (et non 16/16) ; le report du vendredi est vérifié
**6 fois sur 9** (et non 5/5). La documentation antérieure confondait l'existence
d'un événement mensuel avec la prédictibilité de sa date, et ne comptait que les
reports observés (biais de sélection). Les 3 exceptions sont toutes antérieures au
2025-10-06, donc **hors des plis de validation** — le gain de 84,9 % est mesuré
dans des conditions favorables à la règle. La règle reste le bon pari : l'appliquer
divise la MAE par 6,7.

---

## 5. Annulation Cash Express

**Stratégie gelée :** MM7. **Verdict : B — prometteuse mais non concluante.**

$$\hat{y}(t) = \frac{1}{7}\sum_{i=1}^{7} y(t-i)$$

| Élément | Valeur |
|---|---:|
| MAE moyenne (4 plis) | **2,563** |
| MASE moyenne | 0,943 |
| Gain vs moyenne mobile 4 s | **+5,86 %** |
| Plis gagnés | **2 / 4** |
| σ du gain | **10,16 pp** |

### 5.1 Pourquoi MM7 reste plausible

- L'**ACF ne présente aucun pic hebdomadaire** (lag 7 = 0,281, indistinct de ses
  voisins) et décroît régulièrement : il y a un niveau local, et rien d'autre.
- Le **profil hebdomadaire est plat** (2,56 à 3,60) : aucune méthode comparant des
  instants comparables ne dispose d'un signal supplémentaire.
- La fenêtre de 7 jours est **cohérente avec la dérive observée** (×3,9 en un
  trimestre) et constitue un cycle calendaire entier, donc insensible au jour de
  semaine.
- MM7 bat nettement les baselines structurelles : naïf saisonnier +19 %,
  persistance +22 %, zéro +39 %.

### 5.2 Pourquoi ce n'est pas suffisamment démontré

- **2 plis gagnés sur 4** — le signe du résultat change d'un pli à l'autre.
- **L'écart-type du gain (10,16 pp) dépasse le gain lui-même (5,86 %)** : la
  dispersion vaut 1,7 fois le gain.
- Contre la meilleure baseline (lissage exponentiel), MM7 est à **−1,1 %**.

### 5.3 Pourquoi elle est néanmoins gelée

**Ce qui n'est pas démontré, c'est la *supériorité* de MM7 — pas son
*adéquation*.** Les trois méthodes de niveau se tiennent à moins de 6 %, soit
**moins de 0,2 transaction par jour** sur une série de moyenne 3,2/jour. MM7 est
bien définie, sans fuite, sans dépendance externe, cohérente avec la structure de
la série, et **aucune méthode disponible ne fait significativement mieux**.

Un verdict B est une **conclusion méthodologique valide**, pas un échec : il
énonce exactement ce que 4 plis permettent d'affirmer. Aucune tentative n'a été
faite pour le transformer en A.

### 5.4 Limites qui empêchent de conclure

Les plis 1 et 2 sont dominés par le changement de régime du T4 2025 (×3,9), où
aucune méthode de niveau ne peut réussir : seuls 2 plis sur 4 sont réellement
discriminants. Avec 4 plis, aucun test de significativité n'est praticable.

---

## 6. Retour Cash Express

**Stratégie gelée :** MM56, **convention glissante** (§13).
**Verdict : A — validée.**

| Élément | Convention glissante (gelée) | Convention constante |
|---|---:|---:|
| MAE moyenne (4 plis) | **0,8463** | 0,8235 |
| MASE moyenne | 1,1845 | 1,1517 |
| Gain vs moyenne mobile 4 s | **+8,98 %** | +11,41 % |
| Plis gagnés | **4 / 4** | 4 / 4 |
| σ du gain | **3,23 pp** | 4,00 pp |

**Diagnostic.** Processus de **Poisson à taux lentement croissant** (variance/moyenne
1,02 et 1,24 dans les deux régimes). L'ACF **détendue** s'effondre à zéro à tous
les lags — le lag 7 passe de +0,019 à −0,075, le lag 28 de +0,111 à −0,004 : toute
l'autocorrélation était un artefact de tendance. Il ne reste **qu'un niveau** à
estimer.

**Analyse des erreurs.** MM56 est **au niveau de l'oracle** sur les quatre plis :
connaître à l'avance le vrai taux de la période n'améliorerait pas la prévision.
L'écart restant au plancher de Poisson est du bruit de tirage irréductible.

**Limite honnête.** Le nombre **56 n'est pas un optimum démontré** : le balayage
publié montre un plateau plat (amplitude 1,4–4,4 % de 14 à 168 jours). MM56 est
**robuste**, pas **optimale**. Aucun balayage n'a été relancé ici.

---

## 7. Comparaison des trois produits

| Produit | Stratégie | Pourquoi ? | MAE | MASE | Gain vs MM4s | σ gain | Plis | Verdict |
|---|---|---|---:|---:|---:|---:|---:|---|
| Virement reçu | règle paie | événement calendaire | 976,0 | 0,135 | **+84,9 %** | 8,35 pp | 4/4 | 🟢 A |
| Annulation CE | MM7 | niveau réactif | 2,563 | 0,943 | +5,9 % | **10,16 pp** | **2/4** | 🟡 B |
| Retour CE | MM56 | inertie longue | 0,846 | 1,185 | +9,0 % | **3,23 pp** | 4/4 | 🟢 A |

> ### ⚠️ Les MAE ne sont pas comparables entre produits
>
> Les volumes totaux vont de 290 à 1 921 364 — un facteur **6 600**. Une MAE de
> 976 (Virement reçu) et une MAE de 0,85 (Retour CE) ne se comparent pas.
>
> La comparaison porte exclusivement sur : **amélioration relative**,
> **stabilité** (σ du gain, plis gagnés), **adéquation à la dynamique**,
> **robustesse** et **absence de fuite**.

**Lecture des verdicts.** Ce n'est pas le gain seul qui décide, mais sa
combinaison avec la stabilité :

- Virement reçu — gain massif **et** 4/4 → A ;
- Retour CE — gain modéré **mais** 4/4 avec σ faible (3,23 pp) → A ;
- Annulation CE — gain faible **et** 2/4 avec σ (10,16 pp) supérieur au gain → B.

### Pourquoi trois stratégies différentes ?

| Produit | Problème réel | À estimer | Constante de temps |
|---|---|---|---|
| Virement reçu | événementiel / calendaire | une **date** | mensuelle |
| Annulation CE | niveau rapidement variable | niveau **réactif** | ~1 semaine |
| Retour CE | niveau faible, évolution lente | niveau **stable** | ~2 mois |

Un choix uniforme serait **mal fondé** : MM7 sur Retour CE estimerait le taux sur
~4 transactions ; MM56 sur Annulation CE retarderait de deux mois.

> **Il n'existe pas de raison méthodologique d'imposer une stratégie unique aux
> trois produits. La stratégie est choisie en fonction de la structure temporelle
> observée, et validée par backtesting selon un protocole identique.**

---

## 8. Cohérence méthodologique

Ce qui est **commun** aux trois produits — et fonde la comparabilité des verdicts :

| Élément | Valeur commune |
|---|---|
| Maille | jour |
| Plis | les 4 plis officiels `generer_plis()`, non modifiés |
| Stratégie de découpage | `fenetre_extensible` |
| Baselines | les 5 officielles, aucune ajoutée |
| Baseline de décision | **moyenne mobile 4 semaines** (barre métier) |
| Dénominateur MASE | naïf saisonnier période 7, **sur le train du pli** |
| Alpha du lissage | réajusté sur le train de chaque pli |
| Contrôles anti-fuite | perturbation + troncature, sur les trois règles |
| Module de backtest | `validate_subgroup_B.backtester_produit` pour les trois |

Le notebook de synthèse recalcule les trois produits par **le même appel de
fonction**, ce qui rend une divergence de protocole structurellement impossible.

---

## 9. Définition exacte des stratégies

| Produit | Formule | Implémentation |
|---|---|---|
| Virement reçu | médiane des 3 derniers événements de paie ; sinon moyenne 7 j hors paie | `regle_paie_mensuelle` |
| Annulation CE | $\frac{1}{7}\sum_{i=1}^{7} y(t-i)$ | `serie.shift(1).rolling(7, min_periods=7).mean()` |
| Retour CE | $\frac{1}{56}\sum_{i=1}^{56} y(t-i)$ | `serie.shift(1).rolling(56, min_periods=56).mean()` |

**Conventions communes** : le `shift(1)` précède toujours le `rolling` ;
`min_periods` = taille de fenêtre, donc prévision **indéfinie** tant que la
fenêtre n'est pas complète ; un jour inconnu reste `NaN` et **n'est jamais
confondu avec un zéro** ; les séries sont réindexées sur la grille calendaire
complète avant tout décalage.

---

## 10. Causalité

Deux contrôles complémentaires appliqués aux trois règles, plus un troisième
propre aux plis extensibles.

| Règle | Essais | Violations perturbation | Violations troncature |
|---|---:|---:|---:|
| Règle paie | 25 | **0** | **0** |
| MM7 | 25 | **0** | **0** |
| MM56 (glissante) | 25 | **0** | **0** |

**Injection de futur massive** (+10⁶ sur toute la seconde moitié de la série) :
aucune prévision antérieure ne bouge, pour les deux moyennes mobiles.

**Insensibilité au futur, pli par pli** (convention constante) : écart **0** sur
les 4 plis.

> **Faux positif documenté.** Le contrôle naïf — perturber la validation du pli 3
> puis recalculer *toutes* les prévisions — fait bouger celles du **pli 4**, de
> toute la perturbation. Ce n'est **pas** une fuite : les plis étant à fenêtre
> extensible, la validation du pli 3 appartient au **train** du pli 4, qui doit
> légitimement y réagir. Le contrôle correct se mène pli par pli. Ce piège est
> susceptible de se reproduire sur tout produit évalué en fenêtre extensible.

---

## 11. Statut du test final

# 🔒 TEST FINAL — 2026-05-18 → 2026-07-27 — **SCELLÉ**

| Contrôle | Attendu | Obtenu | État |
|---|---|---|---|
| Date maximale lue | < 2026-05-18 | **2026-05-17** | ✅ |
| `validate_subgroup_B` appelle `charger_test()` | absent | absent | ✅ |
| `validate_retour_cash_express` appelle `charger_test()` | absent | absent | ✅ |
| Fin du dernier pli de validation | < 2026-05-18 | 2026-05-17 | ✅ |
| Dates évaluées ≥ 2026-05-18 | 0 | **0** | ✅ |
| Métriques de test calculées | aucune | aucune | ✅ |

Les contrôles sur `charger_test` portent sur l'**arbre syntaxique**, pas sur une
recherche de chaîne : les docstrings *mentionnent* la fonction pour expliquer
pourquoi elle n'est pas utilisée.

---

## 12. Limites

### Communes

1. **Seulement 4 plis** — aucune p-value n'est rapportée : avec 4 points, un test
   de significativité n'apporterait qu'une fausse précision.
2. **Fenêtres de validation courtes** (56 jours), volumes faibles pour deux des
   trois produits.
3. **Biais structurel du découpage** — fenêtre extensible + série croissante rend
   les validations systématiquement plus hautes que les trains.
4. **Aucune stratégie ne peut anticiper un pic** : ce sont des estimateurs de
   niveau ou d'événement, jamais d'amplitude exceptionnelle.

### Par produit

| Produit | Limite statistique | Limite métier / dépendance | Robustesse | Évolution future |
|---|---|---|---|---|
| Virement reçu | 7 jours de paie dans la validation ; 3 exceptions au report hors plis | **Convention du vendredi (6/9)** — question à l'encadrant | Élevée (σ 8,35 pp, 4/4) | Un changement de convention de l'émetteur invaliderait la règle |
| Annulation CE | σ > gain, 2/4 plis ; plis 1-2 dominés par un changement de régime | Aucune | **Faible** — signe non stable | Lissage exponentiel à réexaminer (piste future) |
| Retour CE | 56 non optimal (plateau plat) ; effectif très faible (290 transactions) | Nature du produit et cause de la croissance **non documentées** | Élevée (σ 3,23 pp, 4/4) | ~2 mois pour absorber un changement de régime |

### Information métier manquante

- **Virement reçu** — convention exacte de l'émetteur quand le dernier jour ouvré
  tombe un vendredi. **Ne bloque pas le gel** : la règle s'applique sans elle.
  Transformerait une régularité empirique (6/9) en règle certaine.
- **Retour Cash Express** — nature métier du produit et cause de la croissance
  depuis septembre 2025 inconnues. Aucune interprétation n'est inventée.

### Pistes futures — documentées, **non implémentées**

1. Lissage exponentiel sur Annulation CE (+1,4 % vs MM7 ; 0,035 transaction/jour,
   sans portée opérationnelle).
2. Pondérer le report du vendredi au lieu de s'y engager — au prix de la propriété
   d'engagement qui fait la valeur de la règle.
3. Tenir compte de la tendance dans le volume engagé de Virement reçu.

---

## 13. Décision : convention MM56

L'étude de Retour Cash Express avait identifié **deux conventions** portant le nom
MM56, toutes deux causales, toutes deux gagnantes 4/4, mais donnant des nombres
différents. Le point devait être tranché avant l'évaluation finale.

### Les quatre critères demandés

**1. Convention générale des moyennes mobiles du projet → glissante.**
Tout le code du projet construit les moyennes mobiles en fenêtre glissante, en
passé strict, `shift` puis `rolling` :

| Source | Forme |
|---|---|
| `src/models/baseline.py` (`prediction_moyenne_mobile`) | moyenne des occurrences décalées, recalculée à chaque instant |
| `src/features/lag_rolling_features.py` | `shift(1)` puis `rolling(fenetre)` |
| `src/eda/autocorrelation.py` | avertit explicitement que `rolling` sans `shift` inclut l'instant courant |
| `src/models/validate_subgroup_B.py` (MM7) | `shift(1).rolling(7).mean()` |

Aucune baseline du projet n'est une constante figée à l'origine.

**2. Convention des résultats historiques publiés → constante.**
C'est le seul critère qui pointe vers la convention constante : les chiffres du
rapport TESTER (déviance 1,175 / 1,301, MAE 0,8890 / 0,8151 / 0,7455 / 0,8444) ont
été produits avec elle. **Ce critère est préservé sans être décisif** : la
convention constante reste implémentée, et un test automatique
(`test_mm56_reproduit_les_mae_publiees_du_rapport_tester`) vérifie qu'elle
continue de reproduire exactement ces MAE.

**3. Cohérence avec le pipeline opérationnel final → glissante.**
Critère décisif. Le test final couvre **71 jours** (2026-05-18 → 2026-07-27),
alors que les plis de développement font **56 jours**. Une constante figée à
l'origine devrait donc tenir **1,27 fois plus longtemps** que la durée sur
laquelle elle a été validée, sur une série dont le niveau dérive — extrapolation
non couverte par les mesures. La convention glissante se met à jour chaque jour et
reste définie sur tout l'horizon, quelle que soit sa longueur.

**4. Cohérence interne à la Classe 2 → glissante.**
La convention glissante est **bit à bit identique** à la MM7 d'Annulation cash
express (vérifié par test : `test_la_convention_gelee_est_identique_a_celle_de_mm7`).
La classe possède alors **une seule notion de moyenne mobile**, à la fenêtre près.

### Décision

> **Convention retenue : la GLISSANTE.**
>
> $$\hat{y}(t) = \frac{1}{56}\sum_{i=1}^{56} y(t-i)$$
>
> `serie.shift(1).rolling(56, min_periods=56).mean()`

Trois critères sur quatre convergent, dont le critère opérationnel qui est
dirimant. Le quatrième (résultats historiques) est préservé par la conservation de
la convention constante et son verrouillage par test.

**Coût assumé et déclaré.** Le gain contre la baseline métier passe de **+11,41 %**
à **+8,98 %**, et le σ du gain s'améliore de 4,00 à 3,23 pp. Les deux conventions
gagnent **4/4** et le **verdict A est inchangé**. La cohérence méthodologique et
l'applicabilité au test priment sur 2,4 points de gain mesurés sur 4 plis.

**Mise en œuvre.** La décision est exposée par un alias unique,
`R.MM56_CONVENTION_GELEE`, verrouillé par
`test_la_convention_mm56_gelee_est_la_glissante`. Un changement de convention
serait un changement de ligne visible, non un choix implicite au point d'appel.

**Aucune stratégie n'a été modifiée** : MM7 et la règle paie sont inchangées, et
les deux implémentations de MM56 restent disponibles.

---

## 14. Décisions finales gelées

| Produit | Décision finale | Statut |
|---|---|---|
| **Virement reçu** | Règle paie mensuelle | 🟢 **A** |
| **Annulation Cash Express** | MM7 | 🟡 **B** |
| **Retour Cash Express** | MM56, **convention glissante** | 🟢 **A** |

> **Ces décisions sont gelées pour l'évaluation finale.**
> **Aucune nouvelle optimisation ne sera effectuée avant l'ouverture du test.**

Verrouillage : `tests/test_harmonisation_classe2.py` (33 tests) fixe le périmètre,
les stratégies, les verdicts, les métriques publiées, la convention MM56, la
causalité et l'étanchéité du test.

---

## 15. GO / NO-GO

### ✅ **GO** — la Classe 2 est prête pour l'ouverture du test final

| Critère de GO | État | Preuve |
|---|---|---|
| Les trois stratégies sont définies sans ambiguïté | ✅ | §9 ; l'ambiguïté MM56 est levée §13 |
| Toutes sont strictement causales | ✅ | §10 — 0 violation sur 3 règles, 2 contrôles |
| Le protocole est identique pour les trois | ✅ | §8 — même fonction de backtest |
| Les verdicts sont fondés sur des mesures reproduites | ✅ | §3 — recalcul conforme aux rapports |
| Le test n'a jamais été ouvert | ✅ | §11 — 6 contrôles, date max 2026-05-17 |
| Les décisions sont verrouillées par des tests | ✅ | §14 — 33 tests |
| Les limites sont documentées sans atténuation | ✅ | §12 |
| Aucune recherche n'a été rouverte | ✅ | aucun ML, Optuna, feature ou balayage |

**Réserves n'empêchant pas le GO** — elles doivent accompagner la lecture des
résultats du test, non retarder son ouverture :

1. **Annulation CE reste en verdict B.** Sa performance sur le test doit être lue
   comme celle d'une stratégie *adéquate*, non *démontrée supérieure*. Un résultat
   médiocre y serait moins informatif qu'ailleurs.
2. **La convention du vendredi (Virement reçu) est probabiliste (6/9).** Si le
   test contient une fin de mois un vendredi, il constitue un test **réel** de
   cette convention — ce que les plis de développement ne contenaient pas.
3. **Le gain de Retour CE est mesuré à +8,98 %** sous la convention gelée, et non
   les +11,41 % du rapport de validation.

### Ce qui ne doit plus bouger

Pipeline ML principal, modèles A et C finaux, données historiques, plis officiels,
protocole d'évaluation, test final — **aucun n'a été modifié** par cette étape.

### Fichiers créés et modifiés

**Créés** : `notebooks/15_synthese_classe2.ipynb`,
`notebooks/build_15_synthese_classe2.py`, `tests/test_harmonisation_classe2.py`,
`reports/harmonisation_classe2.md`.

**Modifié** : `src/models/validate_retour_cash_express.py` — ajout de l'alias
`MM56_CONVENTION_GELEE` et de la documentation de la décision. **Aucune fonction
existante n'a changé de comportement** ; les deux conventions restent disponibles.
