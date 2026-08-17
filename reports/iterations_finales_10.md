# Étape 10 — Choix de `num_iterations` pour le modèle final 15 min

**Stage PFA Wafacash Maroc — prévision de l'activité MyWafacash multi-produits**

Le modèle final s'entraîne sur **tout** le développement (2025-01-01 →
2026-05-17), donc **sans fenêtre de validation**. L'arrêt anticipé n'a plus rien
sur quoi s'arrêter : `num_iterations` doit être fixé à l'avance.

Les 11 fenêtres du backtesting donnent des `best_iteration` allant de
**411 à 1828**
— un facteur 4.4.
Leur moyenne (887) serait un choix par
défaut, pas un choix raisonné.

> **Le jeu de test n'a pas été ouvert.** Tout est mesuré sur le développement.
> Choisir `num_iterations` sur le test le rendrait inutilisable comme évaluation
> indépendante.

## Ce qui a été exécuté — et pourquoi ce n'est pas une nouvelle expérience

Les artefacts du backtesting n'avaient conservé que le MAE final de chaque
fenêtre ; la courbe itération par itération était perdue. Les **11 mêmes
ajustements Poisson** ont donc été réexécutés — même configuration, même graine,
mêmes fenêtres, même périmètre, `metric: l1` (D-064) — pour lire la prévision à
chaque nombre d'itérations candidat.

Aucune variante, aucun hyperparamètre modifié, aucune recherche, aucun Optuna.
Un seul ajustement par fenêtre : `predict(num_iteration=n)` tronque l'ensemble
d'arbres déjà construit, ce qui donne exactement le modèle qu'on aurait obtenu
en s'arrêtant à *n*.

### Deux MAE, à ne pas confondre

- **`mae_projet`** — moyenne **non pondérée par produit** (D-026), restreinte aux
  produits servis et actifs. **C'est la métrique de décision**, celle de tous les
  rapports, et c'est sur elle que le choix se fait.
- **`mae_lgbm`** — la métrique `l1` que LightGBM calcule sur les lignes brutes.
  C'est elle qui pilote l'arrêt anticipé, mais un produit dense y pèse 46 fois
  plus qu'un produit creux.

Les deux sont publiées : l'écart entre elles explique pourquoi le
`best_iteration` de LightGBM n'est pas toujours l'optimum du projet.

---

## a) Par fenêtre — optimum et zone plate

`iterations_optimales_projet` est l'optimum de `mae_projet` ; il diffère du
`best_iteration` de LightGBM, qui optimise `l1`.

La **zone plate** est la plage d'itérations dont le MAE ne dépasse pas l'optimum
de la fenêtre de plus de 0.5 %. Ce seuil est délibérément lâche au
regard de la dispersion inter-fenêtres (17,6 % du MAE, étape 8.4) : en deçà,
l'écart n'a aucune portée pratique.

| fenetre | debut_validation | fin_validation | jours_entrainement | best_iteration | arbres_construits | mae_projet_au_best | iterations_optimales_projet | mae_projet_optimal | mae_optimal | seuil_tolerance | iterations_min_acceptable | iterations_max_acceptable | largeur_zone_plate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 2025-07-14 | 2025-08-10 | 180 | 1 253 | 3 000 | 1.747 | 1 400 | 1.747 | 1.747 | 1.756 | 800 | 3 000 | 2 200 |
| 2 | 2025-08-11 | 2025-09-07 | 208 | 617 | 3 000 | 1.928 | 617 | 1.928 | 1.928 | 1.938 | 300 | 1 400 | 1 100 |
| 3 | 2025-09-08 | 2025-10-05 | 236 | 700 | 3 000 | 2.225 | 700 | 2.225 | 2.225 | 2.236 | 400 | 1 500 | 1 100 |
| 4 | 2025-10-06 | 2025-11-02 | 264 | 411 | 3 000 | 2.106 | 411 | 2.106 | 2.106 | 2.116 | 300 | 600 | 300 |
| 5 | 2025-11-03 | 2025-11-30 | 292 | 619 | 3 000 | 2.467 | 619 | 2.467 | 2.467 | 2.479 | 400 | 1 100 | 700 |
| 6 | 2025-12-01 | 2025-12-28 | 320 | 437 | 3 000 | 2.352 | 800 | 2.350 | 2.349 | 2.361 | 300 | 1 300 | 1 000 |
| 7 | 2025-12-29 | 2026-01-25 | 348 | 473 | 3 000 | 2.296 | 473 | 2.296 | 2.296 | 2.308 | 300 | 1 100 | 800 |
| 8 | 2026-01-26 | 2026-02-22 | 376 | 1 064 | 3 000 | 2.995 | 3 000 | 2.884 | 2.884 | 2.899 | 3 000 | 3 000 | 0 |
| 9 | 2026-02-23 | 2026-03-22 | 404 | 1 828 | 3 000 | 3.253 | 3 000 | 3.244 | 3.244 | 3.260 | 1 800 | 3 000 | 1 200 |
| 10 | 2026-03-23 | 2026-04-19 | 432 | 1 116 | 3 000 | 2.377 | 1 500 | 2.377 | 2.377 | 2.389 | 700 | 2 500 | 1 800 |
| 11 | 2026-04-20 | 2026-05-17 | 460 | 1 237 | 3 000 | 2.735 | 1 237 | 2.735 | 2.735 | 2.749 | 900 | 3 000 | 2 100 |

### Intersection des zones plates

- Borne basse la plus contraignante : **3000** (fenêtre(s) [8])
- Borne haute la plus contraignante : **600** (fenêtre(s) [4])
- Une valeur unique convient-elle à **toutes** les fenêtres ? **NON**


## b) Regret par valeur candidate

Pour chaque candidat *n*, le **regret** d'une fenêtre est l'écart relatif entre
son MAE à *n* et le meilleur MAE qu'elle pouvait atteindre. Deux lectures :

- `regret_moyen_pct` — le coût attendu ; une moyenne se laisse tirer par une
  fenêtre atypique.
- `regret_max_pct` — le coût dans le **pire** cas. Minimiser ce maximum
  (critère minimax) prémunit contre la fenêtre la plus défavorable, plutôt que
  d'optimiser un cas moyen qui ne se produira peut-être jamais. Pour un modèle
  destiné à des périodes inconnues, c'est le critère pertinent.

`fenetres_dans_la_tolerance` compte les fenêtres pour lesquelles *n* est à moins
de 0.5 % de leur optimum.

| iterations | regret_moyen_pct | regret_median_pct | regret_max_pct | mae_projet_moyen | fenetres_dans_la_tolerance | n_fenetres |
|---|---|---|---|---|---|---|
| 200 | 4.335 | 2.620 | 13.353 | 2.510 | 0 | 11 |
| 300 | 2.274 | 0.906 | 9.098 | 2.458 | 4 | 11 |
| 400 | 1.664 | 0.382 | 8.081 | 2.443 | 6 | 11 |
| 500 | 1.304 | 0.201 | 6.948 | 2.433 | 6 | 11 |
| 600 | 1.137 | 0.438 | 6.010 | 2.429 | 6 | 11 |
| 700 | 1.038 | 0.451 | 5.581 | 2.425 | 6 | 11 |
| 800 | 0.957 | 0.315 | 5.146 | 2.423 | 7 | 11 |
| 900 | 0.882 | 0.304 | 4.689 | 2.421 | 8 | 11 |
| 1 000 | 0.827 | 0.243 | 3.916 | 2.418 | 8 | 11 |
| 1 100 | 0.804 | 0.314 | 3.934 | 2.417 | 8 | 11 |
| 1 200 | 0.818 | 0.371 | 3.787 | 2.417 | 6 | 11 |
| 1 300 | 0.835 | 0.463 | 3.705 | 2.418 | 6 | 11 |
| 1 400 | 0.814 | 0.559 | 3.149 | 2.417 | 5 | 11 |
| 1 500 | 0.834 | 0.570 | 2.658 | 2.417 | 4 | 11 |
| 1 600 | 0.894 | 0.640 | 2.819 | 2.418 | 3 | 11 |
| 1 800 | 0.900 | 0.718 | 3.031 | 2.417 | 4 | 11 |
| 2 000 | 0.946 | 0.811 | 3.503 | 2.418 | 4 | 11 |
| 2 500 | 1.234 | 1.067 | 4.532 | 2.424 | 4 | 11 |
| 3 000 | 1.421 | 1.269 | 5.301 | 2.428 | 4 | 11 |

### Lecture

| Critère | Valeur retenue | Regret moyen | Regret max |
|---|---|---|---|
| Minimise le regret **maximal** (minimax) | **1500** | 0.834 % | 2.658 % |
| Minimise le regret **moyen** | 1100 | 0.804 % | 3.934 % |
| Moyenne des `best_iteration` | 887 | *(voir tableau)* | |
| Médiane des `best_iteration` | 700 | *(voir tableau)* | |

---

## Reproductibilité

```bash
python -m src.models.analyse_iterations
```

Graine `42`. Exports : `data/processed/iterations_*.csv`.

**Aucune décision n'est appliquée.** `config.yaml` n'est pas modifié, le modèle
final n'est pas entraîné, le test n'est pas ouvert.
