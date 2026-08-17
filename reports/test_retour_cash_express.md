# TESTER — Retour Cash Express

Session **TESTER** uniquement. Aucun modèle ML entraîné, aucun fichier officiel
modifié, `charger_test()` jamais appelé, aucun pli modifié.

Périmètre : **jeu de développement seul** (`date < 2026-05-18`), maille **JOUR**,
2025-01-01 → 2026-05-17 (502 jours). Protocole pré-enregistré à partir de
[analyse_retour_cash_express.md](analyse_retour_cash_express.md) §18.

---

## 1. Objectif

Déterminer si une **prévision simple du taux à la maille jour** apporte une
valeur ajoutée suffisamment robuste pour justifier le traitement opérationnel de
« Retour Cash Express ».

La question n'est pas « quelle méthode gagne » mais « une méthode
quelconque apporte-t-elle quelque chose ». Le rapport ANALYSER conclut que la
série est un processus de Poisson à taux lentement croissant, sans mémoire ni
saisonnalité : le test doit donc vérifier s'il reste, une fois le taux estimé,
une quelconque valeur à ajouter.

---

## 2. Protocole

| Élément | Choix | Motif |
|---|---|---|
| Maille | **Jour** | Seule maille dont le dénominateur MASE dépasse le seuil officiel de 0,1 |
| Plis | `generer_plis()` **tel quel** | 4 plis, 56 j, fenêtre extensible — aucun paramètre surchargé |
| Juges principaux | **Plis 3 et 4** | Rapport val/train de ×1,70 et ×1,79, les plus proches du test |
| Information secondaire | Plis 1 et 2 | Rapport ×2,41 et ×2,03 — exercices d'extrapolation |
| Métrique de décision | **Déviance de Poisson** | Seule métrique qui démasque les prédicteurs dégénérés |
| Garde-fous | Ratio de volume, biais, couverture | Contrôle de calibration |
| Métriques secondaires | MAE, MASE | Rapportées, **non décisionnelles** (trompeuses ici) |
| Modèles ML | **Aucun** | Interdits par le protocole et non justifiés par l'analyse |

---

## 3. Définition exacte des méthodes

Toutes les statistiques sont calculées **uniquement sur le train du pli
concerné**. Aucune observation de validation n'entre dans le calcul d'une
prévision. On note `jt` la série journalière du train et `n` la longueur de la
fenêtre de validation.

| Code | Méthode | Définition exacte |
|---|---|---|
| **B0** | Zéro | `pred = 0` pour les `n` jours |
| **B1** | Moyenne globale train | `pred = mean(jt)`, constante |
| **B2** | Moyenne 28 j récents | `pred = mean(jt[-28:])`, constante |
| **B3** | Moyenne 56 j récents | `pred = mean(jt[-56:])`, constante |
| **B4** | Moyenne par jour de semaine | `pred(t) = mean(jt[jt.dayofweek == t.dayofweek])` ; repli sur `mean(jt)` si un dow est absent du train |
| **B5** | Naïf saisonnier 7 j | `pred(h) = jt[-7+h]` pour `h = 1..7` ; puis **récursif** `pred(h) = pred(h−7)` pour `h > 7` |
| **SES** | Lissage exponentiel simple | Niveau initialisé à `jt[0]`, récurrence `L ← α·y + (1−α)·L` parcourue **sur le train seul** ; prévision **plate** `pred = L` sur tout l'horizon |

### Note sur B5 (naïf saisonnier), point de causalité

L'implémentation naïve `y(t−7)` deviendrait non causale au-delà du 7ᵉ jour de la
fenêtre, puisque `y(t−7)` appartiendrait alors à la validation. La version
retenue est **récursive** : au-delà de h = 7, elle réutilise sa propre prévision
antérieure. Les 7 premières valeurs proviennent exclusivement du train — vérifié
explicitement au §4 (dates 2026-01-19 → 2026-01-25 pour le pli 3, toutes
antérieures à la fin du train).

### Note sur le paramètre α du SES

Conformément à la consigne (« pas d'Optuna, pas de recherche extensive »),
**α = 0,10 est pré-déclaré** comme configuration standard pour une série de
comptage bruitée, et c'est la **seule valeur retenue au tableau final**.

Quatre valeurs (0,05 / 0,10 / 0,20 / 0,30) ont été calculées à titre de
**diagnostic de sensibilité** et sont rapportées au §11 en tant que telles.
Elles ne servent pas à sélectionner un gagnant : retenir a posteriori le meilleur
α reviendrait à une optimisation déguisée sur la validation. Ce point est
important car, comme le montre le §11, l'écart entre les quatre α est inférieur
à l'écart entre méthodes — les rapporter comme des candidats distincts aurait
mécaniquement produit un « gagnant » artificiel.

### Note sur la déviance de Poisson et le paramètre ε

Déviance moyenne : `D = 2 · mean[ y·log(y/μ) − (y − μ) ]`, avec la convention
`y·log(y/μ) = 0` quand `y = 0`, et `μ` borné inférieurement par ε.

**Pour B0, μ = 0 avec des `y > 0` observés : la déviance théorique est
INFINIE.** La valeur affichée n'existe que par la troncature à ε et n'a
**aucune signification comparative**. Voir §8 pour la démonstration chiffrée de
cette dépendance. ε = 1e-9 par défaut.

---

## 4. Contrôle anti-leakage

Quatre contrôles, dont un test actif.

### 4.1 Test d'insensibilité à la validation (contrôle actif)

Principe : on **perturbe massivement** la validation (+100 sur chaque jour du
pli 3) puis on recalcule toutes les prévisions. Une méthode qui consommerait la
moindre information de validation verrait ses prévisions bouger.

| Méthode | Écart max des prévisions après perturbation |
|---|---:|
| B0 — zéro | **0** |
| B1 — moyenne globale | **0** |
| B2 — mm28 | **0** |
| B3 — mm56 | **0** |
| B4 — moyenne dow | **0** |
| B5 — naïf 7 j | **0** |

**Écart nul pour les six méthodes.** Aucune prévision ne dépend d'une
observation de validation. C'est une preuve constructive, pas une inspection
visuelle du code.

### 4.2 Origine des 7 premiers pas de B5

| Contrôle | Valeur |
|---|---|
| Dates utilisées (pli 3) | 2026-01-19 → 2026-01-25 |
| Valeurs | 0, 0, 1, 0, 0, 1, 2 |
| Toutes antérieures à la fin du train | **Oui** (fin de train = 2026-01-25) |

### 4.3 Bornes temporelles effectivement lues

| Contrôle | Valeur |
|---|---|
| Date maximale lue | **2026-05-17** |
| Borne du test scellé (config) | 2026-05-18 |
| Aucune donnée au-delà de la borne | **Vrai** |

### 4.4 Statistiques du train

Les moyennes B1–B3, les λ par jour de semaine de B4 et le niveau SES sont tous
calculés sur `jt`, obtenu par filtrage `date ∈ [debut_entrainement,
fin_entrainement]` issu directement de l'objet `Pli`. Aucun recalcul, aucun
réajustement en cours de fenêtre.

---

## 5. Résultats pli par pli

Rappel du descriptif des plis (issu de `generer_plis()`, non modifié) :

| Pli | Train | Validation | Vol. train | Vol. val | Moy./j train | Moy./j val | J. actifs train | J. actifs val | Rapport val/train | Dén. MASE |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2025-01-01 → 2025-10-05 | 2025-10-06 → 2025-11-30 | 97 | 47 | 0,3489 | 0,8393 | 81 | 25 | **×2,41** | 0,5720 |
| 2 | 2025-01-01 → 2025-11-30 | 2025-12-01 → 2026-01-25 | 144 | 49 | 0,4311 | 0,8750 | 106 | 30 | **×2,03** | 0,6881 |
| **3** | 2025-01-01 → 2026-01-25 | 2026-01-26 → 2026-03-22 | 193 | 47 | 0,4949 | 0,8393 | 136 | 31 | **×1,70** | 0,7520 |
| **4** | 2025-01-01 → 2026-03-22 | 2026-03-23 → 2026-05-17 | 240 | 54 | 0,5381 | 0,9643 | 167 | 32 | **×1,79** | 0,7790 |

Les chiffres reproduisent exactement le §13 du rapport ANALYSER.

### Pli 1 *(information secondaire — extrapolation ×2,41)*

| Méthode | MAE | MASE | **Déviance** | Biais | Ratio vol. | Couverture |
|---|---:|---:|---:|---:|---:|---:|
| B0 — zéro | **0,8393** | **1,467** | 34,42 *(ε)* | −0,839 | **0,000** | **0 %** |
| B1 — moyenne globale | 0,8767 | 1,533 | 2,102 | −0,490 | 0,416 | 100 % |
| B2 — mm28 | 0,9043 | 1,581 | **1,688** | −0,232 | 0,723 | 100 % |
| B3 — mm56 | 0,8890 | 1,554 | 1,853 | −0,375 | 0,553 | 100 % |
| B4 — dow | 0,8634 | 1,510 | 2,147 | −0,490 | 0,416 | 100 % |
| B5 — naïf 7 j | 0,8750 | 1,530 | 30,27 *(ε)* | −0,696 | 0,170 | 12,0 % |

Pli le plus défavorable : aucun ratio de volume acceptable. Le train (0,349/j) ne
contient pas le régime de la validation (0,839/j).

### Pli 2 *(information secondaire — extrapolation ×2,03)*

| Méthode | MAE | MASE | **Déviance** | Biais | Ratio vol. | Couverture |
|---|---:|---:|---:|---:|---:|---:|
| B0 — zéro | 0,8750 | 1,272 | 35,59 *(ε)* | −0,875 | **0,000** | **0 %** |
| B1 — moyenne globale | 0,8442 | 1,227 | 1,662 | −0,444 | 0,493 | 100 % |
| B2 — mm28 | **0,8138** | **1,183** | **1,311** | **−0,018** | **0,980** | 100 % |
| B3 — mm56 | 0,8151 | 1,185 | 1,312 | −0,036 | 0,959 | 100 % |
| B4 — dow | 0,8646 | 1,257 | 1,778 | −0,444 | 0,493 | 100 % |
| B5 — naïf 7 j | 1,1250 | 1,635 | 25,49 *(ε)* | −0,161 | 0,816 | 33,3 % |

B2 et B3 sont **indiscernables** (1,311 vs 1,312, soit 0,1 % d'écart).

### Pli 3 — **juge principal**

| Méthode | MAE | MASE | **Déviance** | Biais | Ratio vol. | Couverture |
|---|---:|---:|---:|---:|---:|---:|
| B0 — zéro | 0,8393 | 1,116 | 33,99 *(ε)* | −0,839 | **0,000** | **0 %** |
| B1 — moyenne globale | 0,7863 | 1,046 | 1,371 | −0,344 | 0,590 | 100 % |
| B2 — mm28 | 0,8138 | 1,082 | 1,262 | +0,304 | 1,362 | 100 % |
| **B3 — mm56** | **0,7455** | **0,991** | **1,175** | **+0,036** | **1,043** | 100 % |
| B4 — dow | 0,7771 | 1,033 | 1,330 | −0,344 | 0,590 | 100 % |
| B5 — naïf 7 j | 0,9464 | 1,259 | 20,97 *(ε)* | −0,268 | 0,681 | 41,9 % |

**B3 est la seule méthode à réunir déviance < 1,4 et ratio ∈ [0,8 ; 1,2].**
C'est aussi le seul MASE < 1 de tout le test (0,991).

### Pli 4 — **juge principal**

| Méthode | MAE | MASE | **Déviance** | Biais | Ratio vol. | Couverture |
|---|---:|---:|---:|---:|---:|---:|
| B0 — zéro | 0,9643 | 1,238 | 39,25 *(ε)* | −0,964 | **0,000** | **0 %** |
| B1 — moyenne globale | 0,8874 | 1,139 | 1,556 | −0,426 | 0,558 | 100 % |
| B2 — mm28 | 0,8571 | 1,100 | 1,340 | −0,214 | 0,778 | 100 % |
| **B3 — mm56** | **0,8444** | **1,084** | **1,301** | **−0,125** | **0,870** | 100 % |
| B4 — dow | 0,8786 | 1,128 | 1,525 | −0,426 | 0,558 | 100 % |
| B5 — naïf 7 j | 1,1071 | 1,421 | 8,075 *(ε)* | +0,179 | 1,185 | 84,4 % |

B3 confirme : meilleure déviance, meilleur MAE, meilleur ratio de volume.

---

## 6. Tableau comparatif final

*(SES = α = 0,10, valeur pré-déclarée — voir §3 et §11.)*

| Méthode | Dév. moyenne | **Dév. pli 3** | **Dév. pli 4** | Ratio vol. moyen | Biais moyen | Couverture | MAE moyen | MASE moyen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **B0 — Zéro** | 35,813 *(ε)* | 33,986 *(ε)* | 39,251 *(ε)* | **0,000** | −0,879 | **0 %** | 0,8795 | 1,273 |
| **B1 — Moyenne globale** | 1,673 | 1,371 | 1,556 | 0,514 | −0,426 | 100 % | 0,8486 | 1,236 |
| **B2 — MM28** | **1,400** | 1,262 | 1,340 | **0,961** | **−0,040** | 100 % | 0,8473 | 1,237 |
| **B3 — MM56** | 1,410 | **1,175** | **1,301** | 0,856 | −0,125 | 100 % | 0,8235 | 1,204 |
| **B4 — Moyenne DOW** | 1,695 | 1,330 | 1,525 | 0,514 | −0,426 | 100 % | 0,8459 | 1,232 |
| **B5 — Naïf 7 j** | 21,200 *(ε)* | 20,968 *(ε)* | 8,075 *(ε)* | 0,713 | −0,237 | **42,9 %** | 1,0134 | 1,461 |
| **SES (α = 0,10)** | 1,435 | 1,178 | 1,289 | 0,820 | −0,155 | 100 % | 0,8232 | 1,203 |

*(ε)* = valeur dépendante de la troncature ε, **non comparable** — voir §8.

**Lecture.** La moyenne sur 4 plis (colonne 2) est donnée pour complétude mais
n'est pas décisionnelle : elle mélange deux exercices d'extrapolation (plis 1–2)
avec deux exercices représentatifs (plis 3–4). Sur cette moyenne B2 devance B3
de 0,7 % ; sur les juges principaux B3 devance B2 de 7,4 % et 2,9 %. C'est
exactement la raison pour laquelle le protocole impose les plis 3 et 4 comme
juges.

---

## 7. Résultats spécifiques plis 3 et 4

| Méthode | Dév. pli 3 | Dév. pli 4 | Ratio pli 3 | Ratio pli 4 | Critère 1 (dév. < 1,4) | Critère 2 (ratio ∈ [0,8;1,2]) |
|---|---:|---:|---:|---:|---|---|
| B1 — moyenne globale | 1,371 | 1,556 | 0,590 | 0,558 | ❌ (pli 4) | ❌ |
| B2 — mm28 | 1,262 | 1,340 | **1,362** | **0,778** | ✅ | ❌ *(les deux plis)* |
| **B3 — mm56** | **1,175** | **1,301** | **1,043** | **0,870** | ✅ | ✅ |
| B4 — dow | 1,330 | 1,525 | 0,590 | 0,558 | ❌ (pli 4) | ❌ |
| SES (α = 0,10) | 1,178 | 1,289 | 1,075 | 0,929 | ✅ | ✅ |

**B3 est la seule baseline à satisfaire les deux critères.** B2, pourtant
meilleure en moyenne 4 plis, échoue sur le ratio de volume aux deux juges — et
de façon instructive : elle **sur-prévoit de 36 %** au pli 3 puis **sous-prévoit
de 22 %** au pli 4. Une fenêtre de 28 jours est trop courte pour ce produit :
elle suit le bruit au lieu du taux.

### Stabilité entre plis 3 et 4 (critère d'arrêt n° 4)

| Méthode | Dév. pli 3 | Dév. pli 4 | Facteur | Verdict |
|---|---:|---:|---:|---|
| B2 — mm28 | 1,262 | 1,340 | **1,062** | Stable |
| B3 — mm56 | 1,175 | 1,301 | **1,108** | Stable |

Le facteur maximal est de 1,11, très en deçà du seuil d'alerte de 2. **Aucune
instabilité** : l'évaluation elle-même est fiable.

---

## 8. Analyse MAE / MASE vs déviance

C'est le point où les métriques se contredisent, et il faut le regarder de près.

### 8.1 Le prédicteur zéro : premier en MAE, dernier en réalité

Au **pli 1**, B0 obtient le **meilleur MAE de tout le tableau** (0,8393) et le
meilleur MASE (1,467). Une lecture par la métrique principale du projet le
déclarerait vainqueur. Or :

- son **ratio de volume est 0,000** : il ne prévoit **aucune** des 47
  transactions de la fenêtre ;
- sa **couverture est 0 %** : il rate les 25 jours actifs ;
- sa déviance affichée est de 34,4, contre 1,7–2,1 pour les estimateurs de taux.

Le MAE le favorise pour une raison purement arithmétique : 60 % des jours valent
0, et prévoir 0 y donne une erreur nulle. **Le MAE récompense ici l'abstention.**

### 8.2 Pourquoi la déviance de B0 ne doit pas servir à le classer

La déviance de B0 est **théoriquement infinie** (μ = 0 avec y > 0 observé). La
valeur affichée dépend entièrement de ε, comme le montre ce balayage :

| Pli | B0 à ε = 1e-6 | B0 à ε = 1e-9 | B0 à ε = 1e-12 | **B3 à ε = 1e-6** | **B3 à ε = 1e-9** | **B3 à ε = 1e-12** |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 22,8 | 34,4 | 46,0 | **1,9** | **1,9** | **1,9** |
| 2 | 23,5 | 35,6 | 47,7 | **1,3** | **1,3** | **1,3** |
| 3 | 22,4 | 34,0 | 45,6 | **1,2** | **1,2** | **1,2** |
| 4 | 25,9 | 39,3 | 52,6 | **1,3** | **1,3** | **1,3** |

La déviance de B0 **double quasiment** entre ε = 1e-6 et ε = 1e-12 ; celle de B3
est **rigoureusement invariante**. On peut donc affirmer que B0 est disqualifié —
mais **pas sur la base de ce nombre**. Le motif de disqualification est
**structurel** : ratio de volume nul et couverture nulle. Ces deux métriques ne
dépendent d'aucun ε.

**B5 (naïf 7 j) est affecté par la même pathologie**, à un degré variable : il
prédit 0 sur 22, 20, 18 et 5 jours réellement actifs selon le pli, d'où une
déviance également ε-dépendante (5,9 → 10,3 au pli 4). Sa couverture de 42,9 %
en moyenne est la métrique honnête à retenir.

### 8.3 MASE : stable ici, mais peu discriminant

Contrairement aux mailles 15 min et 1 h, le MASE est **techniquement valide** au
jour (dénominateur 0,57–0,78, au-dessus du seuil de 0,1). Il classe d'ailleurs
correctement B3 en tête sur les plis 3 et 4. Mais il reste peu discriminant :
l'écart entre la meilleure méthode (1,204) et la moyenne globale (1,236) est de
2,6 %, quand la déviance sépare les mêmes méthodes de 15 %.

**Un seul MASE passe sous 1** : B3 au pli 3 (0,991). Toutes les autres valeurs
sont ≥ 1, c'est-à-dire **au niveau ou en dessous du naïf saisonnier**.

---

## 9. Analyse du ratio de volume

Le ratio de volume est la métrique la plus parlante opérationnellement : elle dit
si l'on prévoit la bonne quantité de travail.

| Méthode | Pli 1 | Pli 2 | **Pli 3** | **Pli 4** | Verdict |
|---|---:|---:|---:|---:|---|
| B0 — zéro | 0,000 | 0,000 | 0,000 | 0,000 | **Dégénéré** |
| B1 — moyenne globale | 0,416 | 0,493 | 0,590 | 0,558 | **Hors [0,5;1,5] au pli 1** |
| B2 — mm28 | 0,723 | 0,980 | **1,362** | **0,778** | Instable |
| **B3 — mm56** | 0,553 | 0,959 | **1,043** | **0,870** | **Acceptable aux juges** |
| B4 — dow | 0,416 | 0,493 | 0,590 | 0,558 | **Hors [0,5;1,5] au pli 1** |
| B5 — naïf 7 j | 0,170 | 0,816 | 0,681 | 1,185 | Instable |

**Alerte de calibration (critère d'arrêt n° 3).** Trois méthodes sortent de
[0,5 ; 1,5] : B0 (0,000 partout), B1 et B4 au pli 1 (0,416), B5 au pli 1 (0,170).
Le cas de B1/B4 est le symptôme direct du biais des plis documenté au §13 de
l'analyse : une moyenne calculée sur tout le train est structurellement trop
basse quand la série croît.

**Traduction en volume réel pour B3 :**

| Pli | Volume réel | Volume prévu | Écart | Écart % |
|---|---:|---:|---:|---:|
| 1 | 47 | 26,0 | −21,0 | **−44,7 %** |
| 2 | 49 | 47,0 | −2,0 | −4,1 % |
| **3** | 47 | 49,0 | +2,0 | **+4,3 %** |
| **4** | 54 | 47,0 | −7,0 | **−13,0 %** |

Sur les juges principaux, B3 prévoit le volume à ±13 % — soit une erreur de 2 à
7 transactions sur 56 jours. C'est correct en relatif, et négligeable en absolu.

---

## 10. Analyse du biais

| Méthode | Pli 1 | Pli 2 | Pli 3 | Pli 4 | Moyenne |
|---|---:|---:|---:|---:|---:|
| B0 — zéro | −0,839 | −0,875 | −0,839 | −0,964 | **−0,879** |
| B1 — moyenne globale | −0,490 | −0,444 | −0,344 | −0,426 | −0,426 |
| B2 — mm28 | −0,232 | −0,018 | **+0,304** | −0,214 | **−0,040** |
| B3 — mm56 | −0,375 | −0,036 | +0,036 | −0,125 | −0,125 |
| B4 — dow | −0,490 | −0,444 | −0,344 | −0,426 | −0,426 |
| B5 — naïf 7 j | −0,696 | −0,161 | −0,268 | +0,179 | −0,237 |

**Le biais est négatif pour presque toutes les méthodes et tous les plis.** Ce
n'est pas un défaut des méthodes mais la **signature du biais structurel des
plis** : la validation est systématiquement 1,7 à 2,4 fois plus haute que le
train, donc toute statistique du train sous-estime.

Deux observations :

1. **B1 et B4 ont exactement le même biais** (−0,426 en moyenne, identique pli
   par pli). C'est mathématiquement nécessaire : la moyenne des λ par jour de
   semaine, pondérée par le nombre de jours de chaque dow, égale la moyenne
   globale. B4 ne fait que redistribuer un total identique.
2. **B3 a le biais le mieux maîtrisé aux juges** (+0,036 et −0,125), parce qu'une
   fenêtre de 56 jours suit la tendance sans sur-réagir.

---

## 11. Résultat SES

**Configuration retenue et documentée : α = 0,10**, pré-déclarée, prévision plate
sur l'horizon (propriété standard du SES).

| Pli | Niveau ajusté | MAE | MASE | Déviance | Biais | Ratio vol. | Écart de déviance vs B3 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0,4369 | 0,8861 | 1,549 | 1,900 | −0,402 | 0,521 | **−2,55 %** (pire) |
| 2 | 0,6611 | 0,8278 | 1,203 | 1,374 | −0,214 | 0,756 | **−4,67 %** (pire) |
| **3** | 0,9026 | 0,7426 | 0,988 | **1,178** | +0,063 | 1,075 | **−0,26 %** (pire) |
| **4** | 0,8959 | 0,8363 | 1,073 | **1,289** | −0,068 | 0,929 | **+0,97 %** (meilleur) |

**Verdict SES : aucun gain.** Sur les juges principaux, SES est 0,26 % *moins*
bon que B3 au pli 3 et 0,97 % meilleur au pli 4. Ces écarts sont **cinq fois
inférieurs au seuil de 5 %** qui définit le plancher de bruit. Conformément à la
consigne (« SES ne doit pas être présenté comme gagnant simplement parce qu'il
est plus complexe »), **SES n'apporte rien** et n'est pas retenu.

### Diagnostic de sensibilité à α (non décisionnel)

| α | Dév. pli 3 | Dév. pli 4 |
|---|---:|---:|
| 0,05 | 1,181 | 1,298 |
| **0,10** *(retenu)* | 1,178 | 1,289 |
| 0,20 | 1,174 | 1,285 |
| 0,30 | 1,189 | 1,291 |

L'amplitude totale est de **1,3 %** au pli 3 et **1,0 %** au pli 4. Le paramètre
α n'a pratiquement aucun effet — confirmation supplémentaire que le niveau est
la seule chose estimée, et qu'elle l'est déjà correctement par une simple
moyenne.

---

## 12. Critères de décision

### Critères de succès (protocole §18.9)

| # | Critère | Résultat | Verdict |
|---|---|---|---|
| 1 | Meilleure baseline de taux : déviance < 1,4 sur plis 3 **et** 4 | **B3 : 1,175 et 1,301** | ✅ **Rempli** |
| 2 | Son ratio de volume ∈ [0,8 ; 1,2] sur plis 3 **et** 4 | **B3 : 1,043 et 0,870** | ✅ **Rempli** |
| 3 | Écart mm28 / mm56 < 10 % → retenir la plus simple | 9,7 % / 0,1 % / 7,4 % / 2,9 % — **tous < 10 %** | ✅ **Rempli** |

Les trois critères de succès sont **formellement remplis par B3**.

### Critères d'arrêt (protocole §18.10)

| # | Critère | Résultat | Déclenché ? |
|---|---|---|---|
| 1 | B4 (dow) n'améliore pas de > 5 % la meilleure moyenne récente | **B4 est 13,2 % pire (pli 3) et 17,2 % pire (pli 4)** | ✅ **DÉCLENCHÉ** → hypothèse calendaire close |
| 2 | Écart 1ʳᵉ / 2ᵉ baseline de taux < 5 % → plancher de bruit | Pli 3 : 7,4 % ; **pli 4 : 2,9 %** | ✅ **DÉCLENCHÉ au pli 4** → ne pas chercher plus complexe |
| 3 | Ratio de volume hors [0,5 ; 1,5] → problème de calibration | **B0 (0,000 partout), B1/B4 (0,416 au pli 1), B5 (0,170 au pli 1)** | ✅ **DÉCLENCHÉ** → signalé au §9 |
| 4 | Déviance varie de plus d'un facteur 2 entre plis 3 et 4 | Facteur **1,06** (B2) et **1,11** (B3) | ❌ Non — évaluation stable |

**Trois critères d'arrêt sur quatre sont déclenchés.** Le protocole impose donc
de s'arrêter là : hypothèse calendaire fermée, plancher de bruit atteint, aucun
modèle plus complexe à tester.

### Le test décisif : B3 face au plancher de bruit théorique

Le protocole ne le demandait pas explicitement, mais la question « y a-t-il une
valeur ajoutée » exige de savoir **ce qu'un prédicteur parfait obtiendrait**.
Deux références ont été calculées.

**(a) Oracle** — un prédicteur qui connaîtrait le vrai λ de la fenêtre de
validation (inatteignable, puisqu'il faudrait voir la validation) :

| Pli | λ oracle | Déviance oracle | Déviance B3 | Écart B3 vs oracle |
|---|---:|---:|---:|---:|
| 1 | 0,8393 | 1,609 | 1,853 | +15,2 % |
| 2 | 0,8750 | 1,311 | 1,312 | **+0,1 %** |
| **3** | 0,8393 | **1,173** | **1,175** | **+0,13 %** |
| **4** | 0,9643 | **1,284** | **1,301** | **+1,4 %** |

**(b) Plancher de Poisson simulé** — déviance d'un prédicteur *parfait* appliqué
à des données réellement tirées d'une loi de Poisson au λ oracle (4 000 tirages) :

| Pli | λ | Déviance moyenne | Intervalle 90 % |
|---|---:|---:|---|
| 1 | 0,839 | 1,125 | [0,906 ; 1,370] |
| 2 | 0,875 | 1,131 | [0,896 ; 1,385] |
| **3** | 0,839 | **1,126** | **[0,906 ; 1,371]** |
| **4** | 0,964 | **1,140** | **[0,900 ; 1,397]** |

**Ces deux tableaux sont le résultat le plus important du test.**

Sur les plis 3 et 4, B3 obtient 1,175 et 1,301, contre un **oracle à 1,173 et
1,284** — soit un écart de **0,13 % et 1,4 %**. Autrement dit : **connaître à
l'avance le vrai taux de la période n'améliorerait la prévision que de 1 % au
maximum.** Et les valeurs de B3 tombent toutes deux **à l'intérieur de
l'intervalle 90 % du bruit de Poisson pur**.

Il n'y a **rien à gagner au-delà de l'estimation du taux**. La marge résiduelle
entre B3 et la perfection informationnelle est inférieure au bruit
d'échantillonnage — un modèle qui « améliorerait » ce chiffre ajusterait du
bruit, par construction.

### Diagnostic complémentaire : plateau de la fenêtre

Balayage de la longueur de fenêtre de la moyenne récente (diagnostic, non une
optimisation) :

| Pli | 14 j | 28 j | 42 j | 56 j | 84 j | 112 j | 168 j |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2,079 | **1,688** | 1,742 | 1,853 | 1,817 | 1,868 | 1,952 |
| 2 | 1,449 | 1,311 | **1,311** | 1,312 | 1,327 | 1,380 | 1,437 |
| **3** | 1,177 | 1,262 | 1,178 | 1,175 | 1,174 | **1,173** | 1,190 |
| **4** | 1,285 | 1,340 | 1,296 | 1,301 | **1,284** | 1,296 | 1,298 |

Sur les juges, l'amplitude totale entre 14 j et 168 j est de **1,4 %** (pli 3) et
**4,4 %** (pli 4). **Il n'existe aucun réglage privilégié** : c'est un plateau
plat, signature d'un problème où seul le niveau compte et où sa valeur exacte
importe peu. Le choix de 56 jours est donc robuste, non un point optimisé.

---

## 13. Décision finale

### AUCUNE VALEUR AJOUTÉE DÉMONTRÉE → NE PAS MODÉLISER

Cette conclusion demande une justification précise, car les trois critères de
succès du protocole sont formellement remplis. Il faut distinguer deux
questions :

> **Q1 — Peut-on produire une prévision correctement calibrée ?**
> **Oui.** B3 (moyenne des 56 derniers jours) satisfait les trois critères :
> déviance 1,175 et 1,301 (< 1,4), ratio de volume 1,043 et 0,870 (∈ [0,8 ; 1,2]),
> stabilité entre plis (facteur 1,11).

> **Q2 — Une *modélisation* apporte-t-elle une valeur ajoutée ?**
> **Non.** Et c'est la question posée par l'objectif de la session.

Les preuves de la réponse à Q2 :

1. **B3 est à 0,13 % de l'oracle au pli 3, à 1,4 % au pli 4.** Un prédicteur qui
   connaîtrait le vrai taux futur ne ferait pratiquement pas mieux. La marge
   d'amélioration accessible à *n'importe quelle* méthode est de l'ordre de 1 %.
2. **B3 se situe dans l'intervalle 90 % du bruit de Poisson pur.** L'erreur
   résiduelle n'est pas de l'ignorance, c'est de l'aléa irréductible.
3. **Trois critères d'arrêt sur quatre sont déclenchés**, dont le plancher de
   bruit (écart 2,9 % entre 1ʳᵉ et 2ᵉ méthode au pli 4).
4. **SES, seule méthode paramétrique testée, n'apporte rien** (−0,26 % et
   +0,97 %), et son paramètre α est sans effet (amplitude 1 %).
5. **L'hypothèse calendaire est fermée** : B4 est 13 à 17 % *pire* que B3, avec
   un biais rigoureusement identique à B1 — il ne fait que redistribuer un total.
6. **La longueur de fenêtre est un plateau plat** (amplitude 1,4 % et 4,4 %) :
   il n'y a pas de réglage à trouver.

**Formulation opérationnelle.** Ce qu'il faut retenir n'est pas « B3 gagne » mais
« **le taux est la seule chose estimable, et une moyenne mobile de 56 jours
l'estime déjà à 1 % de l'optimum théorique** ». Il n'y a pas de modèle à
construire : il y a une constante à tenir à jour.

### Méthode retenue si un chiffre doit être produit

**B3 — moyenne des 56 derniers jours du train.**

| Justification | Valeur |
|---|---|
| Seule baseline satisfaisant les critères 1 et 2 aux deux juges | déviance 1,175 / 1,301 ; ratio 1,043 / 0,870 |
| Écart à l'oracle | **0,13 % (pli 3), 1,4 % (pli 4)** |
| Robustesse du réglage | plateau plat, amplitude 1,4–4,4 % de 14 j à 168 j |
| Complexité | une moyenne arithmétique — aucun ajustement, aucun paramètre |
| Critère 3 du protocole (< 10 % d'écart avec mm28 → prendre la plus simple) | rempli ; à complexité égale, mm56 est préférée car mieux calibrée en volume |

Ce choix n'est **pas une décision de modélisation** : c'est le constat que la
statistique la plus élémentaire suffit, et qu'il faut s'y arrêter.

---

## 14. Limites

1. **Effectif très faible.** 47 à 54 transactions par fenêtre de validation, 25 à
   32 jours actifs. Tous les écarts de quelques pourcents entre méthodes sont en
   deçà du bruit d'échantillonnage — c'est précisément ce que quantifient les
   intervalles simulés du §12.
2. **Biais structurel des plis, non corrigé.** Les quatre plis ont une validation
   1,7 à 2,4 fois plus haute que leur train. Toute méthode calibrée sur le train
   part avec un handicap. Ce biais est une propriété du découpage officiel
   (croissance + fenêtre extensible), pas des méthodes testées ; il n'a pas été
   corrigé puisque les plis ne doivent pas être modifiés.
3. **Le pli 1 n'est pas exploitable** pour juger d'une calibration : aucune
   méthode n'y atteint un ratio de volume acceptable. Il est conservé en
   information, conformément au protocole.
4. **L'oracle est une borne optimiste**, pas une prévision : il utilise la
   moyenne de la validation. Il sert uniquement à mesurer la marge maximale
   théoriquement disponible, et cette marge est ~1 %.
5. **Le test scellé n'a pas été ouvert.** Les conclusions portent sur le
   développement ; la validation finale reste à faire le moment venu.
6. **La croissance pourrait s'infléchir.** Toutes les méthodes de taux supposent
   une continuité du niveau récent. Si le produit changeait de régime, la
   moyenne 56 j mettrait environ deux mois à s'ajuster. Un suivi périodique du
   niveau est plus utile qu'un modèle.
7. **α du SES non optimisé, délibérément.** Le diagnostic montre que l'optimum
   se situerait vers α = 0,20 aux deux juges, pour un gain de ~0,3 % — sans
   portée, et l'optimiser sur la validation aurait été méthodologiquement fautif.

---

## 15. Contrôles de conformité

| Contrôle | État | Preuve |
|---|---|---|
| Analyse ANALYSER lue intégralement | ✅ | `reports/analyse_retour_cash_express.md`, 1 228 lignes |
| Aucun fichier officiel modifié | ✅ | `find -newermt` sur `src/`, `config/`, `data/`, `notebooks/`, `tests/` → vide |
| `config/config.yaml` inchangé | ✅ | Lu via `load_config()` uniquement |
| `src/` inchangé | ✅ | Aucune écriture |
| `notebooks/` inchangé | ✅ | Aucune écriture |
| `tests/` inchangé | ✅ | Aucune écriture |
| Données inchangées | ✅ | `panel_15min.parquet` lu en lecture seule |
| Folds officiels non modifiés | ✅ | `generer_plis(cfg, d)` appelé tel quel, aucun paramètre surchargé |
| `charger_test()` jamais appelé | ✅ | Filtrage par `date < 2026-05-18` uniquement |
| Aucune donnée après 2026-05-17 | ✅ | Date maximale lue = **2026-05-17** (contrôle §4.3) |
| Anti-leakage vérifié activement | ✅ | Perturbation +100 de la validation → **écart 0** sur les 6 méthodes (§4.1) |
| Validation jamais utilisée pour le train | ✅ | Même contrôle, plus §4.2 et §4.4 |
| Aucun modèle ML | ✅ | Uniquement moyennes arithmétiques et une récurrence SES |
| Aucun LightGBM | ✅ | — |
| Aucun XGBoost | ✅ | — |
| Aucun CatBoost | ✅ | — |
| Aucun DeepAR | ✅ | — |
| Aucun Optuna | ✅ | α pré-déclaré, aucune recherche d'hyperparamètre |
| Aucun Croston / SBA | ✅ | Non lancé — non justifié (CV² conditionnel 0,277) |
| Scripts temporaires hors dépôt | ✅ | Répertoire scratchpad de session |
| Livrable unique | ✅ | `reports/test_retour_cash_express.md` |

---

## Conclusion

### AUCUNE VALEUR AJOUTÉE DÉMONTRÉE → NE PAS MODÉLISER

« Retour Cash Express » se comporte exactement comme l'analyse le prédisait : un
processus de Poisson à taux lentement croissant. Le test le confirme
quantitativement et de façon indépendante.

Une prévision **calibrée** est possible — la moyenne des 56 derniers jours
satisfait les trois critères de succès du protocole sur les deux plis juges. Mais
une **modélisation** n'a aucune valeur ajoutée : cette moyenne se situe déjà à
**0,13 % (pli 3) et 1,4 % (pli 4) d'un oracle** qui connaîtrait le vrai taux
futur, et **à l'intérieur de l'intervalle 90 % du bruit de Poisson pur**.

L'écart entre la meilleure méthode et la deuxième est de 2,9 % au pli 4 ; entre
les longueurs de fenêtre de 14 à 168 jours, de 1,4 % au pli 3. Ces amplitudes
sont du bruit. Trois critères d'arrêt sur quatre sont déclenchés.

Si un chiffre doit être produit opérationnellement, c'est **la moyenne des 56
derniers jours** — une constante à rafraîchir, pas un modèle à entraîner. Le
suivi du niveau importe davantage que toute sophistication méthodologique.

    TESTER terminé
    → AUCUNE VALEUR AJOUTÉE DÉMONTRÉE → NE PAS MODÉLISER
    → LightGBM et tout modèle ML restent explicitement non justifiés
