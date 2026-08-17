# Comparaison globale des modèles à 15 minutes

> Synthèse du notebook [`notebooks/comparaison_modeles_15min.ipynb`](../notebooks/comparaison_modeles_15min.ipynb).
> **Analyse uniquement** : aucun entraînement, aucun backtest relancé, test final non ouvert.

## 1. Périmètre

Huit modèles/configurations déjà testés à la maille 15 minutes, plus un emplacement
réservé pour DeepAR. Tous les chiffres proviennent d'artefacts présents dans le
dépôt et sont traçables par leur colonne `source`.

**Protocole de référence** : 13 produits denses, maille 15 min, horizon t+1,
11 fenêtres glissantes de 28 jours de validation, entraînement en fenêtre
extensible (minimum 180 jours), graine 42.

**Le test final reste scellé.** Toutes les validations s'arrêtent au 2026-05-17,
soit la veille de `decoupage.date_debut_test = 2026-05-18`. Le notebook applique un
contrôle automatique qui interrompt l'analyse si un artefact franchit cette
frontière, et les fichiers `evaluation_finale_*` (qui portent sur le test) ne sont
volontairement pas chargés.

## 2. Résultats globaux

Métriques agrégées par moyenne **non pondérée** sur les cellules (fenêtre × produit)
des produits actifs et servis à leur maille — la règle `metriques_globales()` de
`src/models/run_backtest_objectifs.py:537`.

| Modèle | Campagne | MAE | MASE | RMSSE | RMSE | Biais | Comparabilité |
|---|---|---|---|---|---|---|---|
| LightGBM Poisson | étape 10 | 2,4027 | 0,8560 | 1,5689 | 5,2296 | −0,1047 | référence |
| LightGBM Poisson | étape 12 | 2,4218 | 0,8630 | 1,5953 | 5,2988 | −0,1017 | référence |
| LightGBM Tweedie 1.1 | étape 11 | 2,3856 | 0,8511 | 1,5628 | 5,2107 | −0,1625 | avec réserve |
| **LightGBM Tweedie 1.3** | étape 10 | **2,3660** | 0,8442 | **1,5543** | **5,1918** | −0,1889 | directement |
| LightGBM Tweedie 1.5 | étape 11 | 2,3748 | 0,8396 | 1,5632 | 5,2512 | −0,1876 | avec réserve |
| LightGBM Tweedie 1.7 | étape 11 | 2,4021 | **0,8363** | 1,5722 | 5,3840 | −0,2134 | avec réserve |
| XGBoost Poisson | étape 11 | 2,5461 | 0,8762 | 1,6152 | 5,8231 | −0,1492 | avec réserve |
| CatBoost Poisson | étape 12 | 2,5294 | 0,9115 | 1,6670 | 5,5507 | −0,1179 | directement |
| HistGradientBoosting Poisson | étape 12 | 2,6816 | 0,8609 | 1,5967 | 6,6251 | −0,1985 | directement |
| DeepAR | — | — | — | — | — | — | **En attente** |

### Écarts vs LightGBM Poisson

Convention : **négatif = amélioration** de l'erreur, positif = dégradation.

| Modèle | Δ MAE % | Δ MASE % | Δ RMSSE % | Δ RMSE % | Lecture du gain |
|---|---|---|---|---|---|
| LightGBM Tweedie 1.1 | −0,71 | −0,58 | −0,39 | −0,36 | gain négligeable |
| **LightGBM Tweedie 1.3** | **−1,53** | −1,38 | −0,93 | −0,72 | intéressant mais modeste |
| LightGBM Tweedie 1.5 | −1,16 | −1,92 | −0,36 | +0,41 | intéressant mais modeste |
| LightGBM Tweedie 1.7 | −0,03 | −2,30 | +0,21 | +2,95 | gain négligeable |
| XGBoost Poisson | +5,97 | +2,36 | +2,95 | +11,35 | dégradation |
| CatBoost Poisson | +4,45 | +5,62 | +4,49 | +4,75 | dégradation |
| HistGradientBoosting Poisson | +10,73 | −0,24 | +0,09 | +25,03 | dégradation |

Aucun modèle n'atteint le seuil de 3 % qui rendrait un gain potentiellement
significatif. Le rapport signal/bruit reste **inférieur à 1** pour tous les
challengers (0,59 pour Tweedie 1.3) : l'écart moyen est plus petit que sa propre
dispersion inter-fenêtres.

## 3. Le biais — le critère décisif

Définition du projet : **`biais = mean(prévision − réalité)`**, donc
**négatif = sous-prévision**. Le biais se lit par sa **distance à zéro**, pas par sa
valeur signée.

| Modèle | Biais | Distance à zéro | Évolution vs Poisson |
|---|---|---|---|
| **LightGBM Poisson** | **−0,1047** | **0,1047** | référence |
| CatBoost Poisson | −0,1179 | 0,1179 | s'éloigne |
| XGBoost Poisson | −0,1492 | 0,1492 | s'éloigne |
| LightGBM Tweedie 1.1 | −0,1625 | 0,1625 | s'éloigne |
| LightGBM Tweedie 1.5 | −0,1876 | 0,1876 | s'éloigne |
| LightGBM Tweedie 1.3 | −0,1889 | 0,1889 | **s'éloigne (+80,5 %)** |
| HistGradientBoosting Poisson | −0,1985 | 0,1985 | s'éloigne |
| LightGBM Tweedie 1.7 | −0,2134 | 0,2134 | s'éloigne |

**LightGBM Poisson détient le meilleur biais de tous les modèles testés.** Tous les
challengers, sans exception, s'éloignent de zéro — et toujours dans le sens de la
sous-prévision.

### Le cas Tweedie 1.3 — confirmé par les données

Le comportement signalé dans le projet est vérifié : la sous-prévision passe de
−0,1047 à −0,1889, soit une distance à zéro qui **augmente d'environ 80 %**, et
**10 produits sur 13** voient leur biais s'éloigner de zéro. Le gain de 1,53 % sur le
MAE se paie donc par une aggravation substantielle du biais, dans le sens défavorable
au dimensionnement de guichets.

## 4. Stabilité par fenêtre

| Modèle | Fenêtres gagnées | Signal/bruit |
|---|---|---|
| LightGBM Tweedie 1.3 | 9 / 11 | 0,59 |
| LightGBM Tweedie 1.5 | 9 / 11 | 0,65 |
| LightGBM Tweedie 1.1 | 7 / 11 | 0,38 |
| LightGBM Tweedie 1.7 | 5 / 11 | 0,01 |
| CatBoost Poisson | 1 / 11 | 0,72 |
| HistGradientBoosting Poisson | 1 / 11 | 0,98 |
| XGBoost Poisson | 0 / 11 | 1,44 |

Le niveau du MAE est dominé par la **fenêtre**, pas par le modèle : toutes les
courbes montent et descendent ensemble, les fenêtres 8 à 10 étant nettement plus
difficiles pour tous. Tweedie 1.3 gagne souvent mais peu, et perd franchement sur une
fenêtre : son gain moyen n'est pas un décalage uniforme.

## 5. Divergence documentée : LightGBM Poisson mesuré deux fois

LightGBM Poisson apparaît avec **deux MAE** : 2,4027 (étapes 10/11) et 2,4218
(étape 12), soit **+0,79 %**. Ce n'est pas une erreur, et aucun des deux n'est choisi
silencieusement.

- Le modèle est identique : mêmes itérations retenues sur les 11 fenêtres (1308, 885,
  686, 411, 705, 889, 416, 2111, 182, 1135, 1599), mêmes variables, même périmètre.
- L'écart se concentre sur **deux fenêtres** : la 8 (−0,096) et surtout la **9**
  (+0,294) ; les neuf autres sont à 0,003 près.
- La fenêtre 9 ne retient que **182 itérations** — le pli le moins convergé, donc le
  plus sensible au non-déterminisme d'exécution de LightGBM.
- +0,79 % représente **0,04 écart-type** de la dispersion inter-fenêtres.

**Conséquence retenue** : chaque challenger est comparé à la référence **de sa propre
campagne**, jamais à celle d'une autre exécution.

Les étapes 10 et 11 partagent la même exécution pour Poisson et Tweedie 1.3 (valeurs
identiques jusqu'à la dernière décimale) : ces modèles ne sont comptés qu'une fois.

## 6. Verdict

| Question | Réponse |
|---|---|
| Meilleur MAE | LightGBM Tweedie 1.3 (2,3660) |
| Meilleur MASE | LightGBM Tweedie 1.7 (0,8363) |
| Meilleur RMSSE | LightGBM Tweedie 1.3 (1,5543) |
| Meilleur RMSE | LightGBM Tweedie 1.3 (5,1918) |
| **Biais le plus proche de zéro** | **LightGBM Poisson (−0,1047)** |
| Le plus stable | LightGBM Tweedie 1.3 (9/11 fenêtres) |
| Dégrade le moins de produits | Tweedie 1.1 / 1.3 / 1.5 (0 produit) |

### Modèle recommandé à 15 minutes : **LightGBM Poisson**

1. **Le gain de Tweedie 1.3 est réel mais modeste et non significatif** : −1,53 % de
   MAE, avec un rapport signal/bruit de 0,59 (< 1). L'écart moyen est plus petit que
   sa dispersion inter-fenêtres.
2. **Ce gain se paie sur le biais, dans le mauvais sens** : la sous-prévision
   s'aggrave d'environ 80 %. Pour un objectif de dimensionnement, sous-prévoir
   davantage se traduit en attente client aux heures de pointe.
3. **Poisson détient le meilleur biais de tous les modèles testés** — le seul critère
   où un modèle domine nettement.
4. **Les autres implémentations sont écartées sans ambiguïté** : XGBoost (+5,97 %),
   CatBoost (+4,45 %), HistGB (+10,73 %) dégradent le MAE, perdent 10 ou 11 fenêtres
   sur 11, et dégradent aussi le biais. L'implémentation du booster n'est pas un
   levier.
5. **Les gains restants sont sous le bruit d'exécution** : la divergence documentée
   (+0,79 % entre deux exécutions du *même* modèle) vaut la moitié du gain de
   Tweedie 1.3.

**Réserve explicite.** Tweedie 1.3 reste le candidat le plus sérieux. Si le besoin
métier rendait la sous-prévision acceptable — ou si elle était corrigée par un
recalage a posteriori — sa réévaluation serait légitime. En l'état, elle ne l'est pas.

## 7. Limites

1. **Couverture inégale des artefacts.** Tweedie 1.1 / 1.5 / 1.7 et XGBoost n'ont
   qu'un résultat **global** : l'étape 11 n'a pas exporté de détail par fenêtre ni par
   produit. Ils sont absents des analyses de stabilité et par produit.
2. **Deux campagnes, deux références** (voir section 5).
3. **Moyenne non pondérée** : un produit de 500 transactions pèse autant qu'un
   produit de 100 000, d'où la lecture séparée des produits à fort volume.
4. **Panel légèrement déséquilibré** : un produit n'est actif qu'à 10 des 11 fenêtres.
5. **Aucun test statistique formel** : les seuils (< 1 %, 1–3 %, > 3 %) sont des
   règles pratiques, pas des tests. Aucun modèle ne peut être déclaré
   significativement meilleur.
6. **Le test final n'est pas ouvert** : les conclusions portent sur la validation par
   backtesting uniquement.

## 8. Perspectives — DeepAR

DeepAR n'a pas encore de résultats : aucune valeur n'est inventée, sa ligne figure en
« En attente ». Pour l'intégrer **sans réécrire une cellule** du notebook, déposer :

| Fichier attendu | Colonnes |
|---|---|
| `data/processed/deepar_15min_synthese.csv` | `mae`, `mase`, `rmsse`, `rmse`, `biais` |
| `data/processed/deepar_15min_par_fenetre.csv` | `fenetre`, + métriques |
| `data/processed/deepar_15min_par_produit.csv` | `produit`, + métriques |

Conditions de validité : mêmes 11 fenêtres, mêmes dates, mêmes 13 produits, même
filtre `actif_en_validation & a_sa_maille`, test final non ouvert. Un export
**cellulaire** (fenêtre × produit) serait préférable : il alimenterait
automatiquement toutes les sections.

## 9. Fichiers produits

- `notebooks/comparaison_modeles_15min.ipynb` — notebook d'analyse (exécuté)
- `data/processed/comparaison_modeles_15min_global.csv` — 10 lignes
- `data/processed/comparaison_modeles_15min_fenetres.csv` — 55 lignes
- `data/processed/comparaison_modeles_15min_produits.csv` — 65 lignes
