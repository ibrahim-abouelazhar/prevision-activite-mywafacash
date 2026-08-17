# Étape 10 — Backtesting glissant : Poisson contre Tweedie 1,3 à 15 minutes

**Stage PFA Wafacash Maroc — prévision de l'activité MyWafacash multi-produits**

**Question unique** : Tweedie *p* = 1,3 est-il assez robuste pour remplacer
Poisson à la maille 15 minutes ?

L'étape 8.5 avait mesuré un gain de 3,01 % du MAE en faveur de Tweedie 1,3, mais
**non concluant** : rapport signal/bruit apparié de 0,57, et un gain porté
presque entièrement par le pli 3 sur quatre. Quatre plis ne suffisaient pas. Ce
backtesting multiplie les fenêtres d'évaluation pour savoir si le gain survit à
la répétition.

> **Le jeu de test n'a pas été ouvert.** Tout est mesuré sur les 503 jours de
> développement (2025-01-01 → 2026-05-17). Le test 2026-05-18 → 2026-07-27 reste
> scellé : ce module n'appelle jamais `charger_test`, et un garde-fou explicite
> (`_verifier_hors_test`) refuse toute ligne qui atteindrait cette période.

---

## Géométrie — et pourquoi 11 fenêtres et non 14

| Paramètre | Valeur |
|---|---|
| Maille | `15min`, produits servis (`produits_servis`, D-059/D-063) |
| Validation | **28 jours** par fenêtre |
| Pas | **28 jours** — fenêtres contiguës, **sans chevauchement** |
| Historique minimum | **180 jours** avant la première fenêtre |
| Origine d'entraînement | extensible (comme les quatre plis de 8.5) |
| Fenêtres obtenues | **11** |

Les trois contraintes visées — 28 jours de validation, pas de fenêtres de
14 jours, environ 14 fenêtres — **ne sont pas simultanément satisfiables** sur
502 jours de développement :

| Configuration | Fenêtres |
|---|---|
| pas 28 j, historique 180 j | 11 |
| pas 28 j, historique 210 j | 10 |
| pas 28 j, historique 252 j | 8 |
| pas 35 j, historique 180 j | 9 |

Atteindre 14 fenêtres imposerait soit un pas inférieur à 28 jours — donc du
chevauchement, explicitement écarté — soit un historique initial d'environ
110 jours, moins de deux cycles saisonniers, ce qui rendrait les premières
fenêtres peu fiables. Les deux contraintes explicites ont été tenues ; le nombre
de fenêtres s'en déduit, et le manque est écrit plutôt que masqué.

**Ce choix sert la question posée.** Onze fenêtres disjointes n'évaluent aucune
ligne deux fois, là où quatorze fenêtres au pas de 14 jours auraient partagé la
moitié de chaque fenêtre avec sa voisine — gonflant le nombre d'observations
sans ajouter d'information.

## Dépendance entre fenêtres — ce qu'il ne faut pas conclure

Les fenêtres de validation sont **disjointes** : aucune ligne évaluée n'est
partagée. Elles ne sont pas indépendantes pour autant.

1. **Historique d'entraînement commun.** L'origine étant extensible, la
   fenêtre 11 s'entraîne sur un jeu qui contient intégralement celui de la
   fenêtre 1. Deux modèles voisins partagent l'essentiel de leur apprentissage :
   leurs erreurs sont corrélées.
2. **Continuité du phénomène.** Deux fenêtres consécutives couvrent des périodes
   voisines, soumises aux mêmes régimes tarifaires et aux mêmes saisonnalités.

**Conséquence à retenir : l'écart-type apparié calculé sur 11 fenêtres
sous-estime l'incertitude réelle, et le rapport signal/bruit qui en découle est
optimiste.** Il est publié parce qu'il reste la meilleure mesure disponible, mais
il ne doit pas être lu comme un test sur 11 observations indépendantes. C'est
pourquoi le rapport publie aussi le **compte de fenêtres gagnées**, un **test de
signe** et une **analyse de stabilité temporelle**, qui résistent mieux à un gain
porté par une seule période.

## Ce qui change, et rien d'autre

| Élément | Valeur |
|---|---|
| Jeu de variables | inchangé, cycliques comprises |
| Hyperparamètres | figés `modele_lgbm` (D-061, D-062) |
| Graine | 42 |
| Périmètre | `produits_servis` (D-059, D-063) |
| Fenêtres | identiques aux deux variantes |
| Arrêt anticipé | `metric: l1`, `early_stopping_rounds` identiques (**D-064**) |
| Métriques | `metrics.py`, inchangé |

Seuls changent `objective` et `tweedie_variance_power`. L'isolation est vérifiée
par programme sur les dictionnaires **réellement transmis à LightGBM** : toute
divergence sur un autre paramètre interrompt l'exécution.

### Pourquoi `metric: l1` — décision D-064

Sous l'arrêt natif de LightGBM, la métrique d'arrêt dépend de l'objectif : la
déviance de Tweedie plafonne tôt et coupe l'apprentissage à quelques dizaines
d'itérations, fabriquant une dégradation apparente qui mesure **la règle d'arrêt
et non la loi**. À l'étape 8.5, Tweedie 1,7 tournait 62 itérations sous l'arrêt
natif contre 1 610 sous `l1`, et son verdict s'inversait entre les deux
protocoles. Les chiffres justificatifs sont dans `reports/objectifs_8.md`.

---

## a) Résultat global

| objectif | mae | mase | rmsse | biais | rmse | deviance_poisson | iterations_moyennes | duree_s |
|---|---|---|---|---|---|---|---|---|
| poisson | 2.403 | 0.856 | 1.569 | -0.105 | 5.230 | 1.988 | 886.800 | 451.200 |
| tweedie_1.3 | 2.366 | 0.844 | 1.554 | -0.189 | 5.192 | 2.003 | 766.200 | 360.600 |

### Écarts relatifs à Poisson

`delta` négatif = Tweedie fait **mieux** que Poisson.

| objectif | delta_mae_pct | delta_mase_pct | delta_rmsse_pct | delta_biais_pct | delta_rmse_pct | delta_deviance_poisson_pct |
|---|---|---|---|---|---|---|
| tweedie_1.3 | -1.530 | -1.380 | -0.930 | 80.450 | -0.720 | 0.720 |

### Comparaison appariée

| objectif | mae | delta_mae | delta_mae_pct | ecart_type_apparie | signal_sur_bruit | concluant | n_fenetres_gagnees | n_fenetres_perdues | p_test_de_signe |
|---|---|---|---|---|---|---|---|---|---|
| poisson | 2.403 | 0.000 | 0.000 | — | — | 0 | 0 | 0 | — |
| tweedie_1.3 | 2.366 | -0.037 | -1.530 | 0.062 | 0.590 | 0 | 9 | 2 | 0.065 |

> Rappel : `ecart_type_apparie` et `signal_sur_bruit` supposent des fenêtres indépendantes, ce qu'elles ne sont pas (historique d'entraînement commun). Ces deux colonnes sont **optimistes**.


## b) Fenêtre par fenêtre

| fenetre | objectif | debut_validation | fin_validation | jours_entrainement | mae | mase | rmsse | biais | rmse | deviance_poisson | n_produits |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | poisson | 2025-07-14 | 2025-08-10 | 180 | 1.747 | 0.790 | 1.206 | -0.064 | 3.362 | 1.175 | 13 |
| 1 | tweedie_1.3 | 2025-07-14 | 2025-08-10 | 180 | 1.734 | 0.783 | 1.211 | -0.140 | 3.389 | 1.196 | 13 |
| 2 | poisson | 2025-08-11 | 2025-09-07 | 208 | 1.928 | 0.868 | 1.359 | -0.168 | 3.588 | 1.283 | 13 |
| 2 | tweedie_1.3 | 2025-08-11 | 2025-09-07 | 208 | 1.913 | 0.861 | 1.359 | -0.179 | 3.564 | 1.282 | 13 |
| 3 | poisson | 2025-09-08 | 2025-10-05 | 236 | 2.225 | 0.988 | 1.610 | -0.239 | 4.252 | 1.462 | 13 |
| 3 | tweedie_1.3 | 2025-09-08 | 2025-10-05 | 236 | 2.196 | 0.983 | 1.610 | -0.283 | 4.159 | 1.454 | 13 |
| 4 | poisson | 2025-10-06 | 2025-11-02 | 264 | 2.106 | 0.968 | 1.539 | -0.243 | 3.542 | 1.378 | 13 |
| 4 | tweedie_1.3 | 2025-10-06 | 2025-11-02 | 264 | 2.116 | 0.965 | 1.540 | -0.252 | 3.576 | 1.387 | 13 |
| 5 | poisson | 2025-11-03 | 2025-11-30 | 292 | 2.467 | 0.807 | 1.292 | -0.050 | 4.976 | 1.383 | 13 |
| 5 | tweedie_1.3 | 2025-11-03 | 2025-11-30 | 292 | 2.471 | 0.803 | 1.296 | -0.080 | 5.150 | 1.409 | 13 |
| 6 | poisson | 2025-12-01 | 2025-12-28 | 320 | 2.352 | 0.752 | 1.185 | 0.119 | 4.344 | 1.333 | 13 |
| 6 | tweedie_1.3 | 2025-12-01 | 2025-12-28 | 320 | 2.332 | 0.745 | 1.178 | 0.126 | 4.358 | 1.320 | 13 |
| 7 | poisson | 2025-12-29 | 2026-01-25 | 348 | 2.296 | 0.770 | 1.367 | -0.183 | 4.770 | 1.570 | 13 |
| 7 | tweedie_1.3 | 2025-12-29 | 2026-01-25 | 348 | 2.288 | 0.765 | 1.369 | -0.236 | 4.790 | 1.608 | 13 |
| 8 | poisson | 2026-01-26 | 2026-02-22 | 376 | 2.995 | 0.951 | 1.646 | 0.308 | 5.921 | 2.067 | 13 |
| 8 | tweedie_1.3 | 2026-01-26 | 2026-02-22 | 376 | 2.778 | 0.902 | 1.573 | -0.155 | 5.543 | 2.049 | 13 |
| 9 | poisson | 2026-02-23 | 2026-03-22 | 404 | 3.253 | 1.016 | 3.686 | -0.415 | 13.439 | 7.091 | 13 |
| 9 | tweedie_1.3 | 2026-02-23 | 2026-03-22 | 404 | 3.216 | 0.987 | 3.608 | -0.558 | 13.437 | 7.203 | 13 |
| 10 | poisson | 2026-03-23 | 2026-04-19 | 432 | 2.377 | 0.701 | 1.073 | -0.260 | 4.303 | 1.454 | 13 |
| 10 | tweedie_1.3 | 2026-03-23 | 2026-04-19 | 432 | 2.331 | 0.694 | 1.064 | -0.265 | 4.165 | 1.458 | 13 |
| 11 | poisson | 2026-04-20 | 2026-05-17 | 460 | 2.735 | 0.794 | 1.247 | 0.071 | 4.991 | 1.617 | 11 |
| 11 | tweedie_1.3 | 2026-04-20 | 2026-05-17 | 460 | 2.704 | 0.789 | 1.242 | -0.030 | 4.939 | 1.598 | 11 |

## c) Stabilité temporelle du gain

La question n'est pas seulement « Tweedie gagne-t-il en moyenne ? » mais « gagne-t-il **régulièrement** ? ». Un gain concentré sur une période est un accident de conjoncture ; un gain réparti est une propriété de la loi.

| fenetre | mae_poisson | mae_tweedie | debut_validation | delta | delta_pct | tweedie_gagne | delta_pct_mobile_3 |
|---|---|---|---|---|---|---|---|
| 1 | 1.747 | 1.734 | 2025-07-14 | -0.013 | -0.760 | 1 | -0.760 |
| 2 | 1.928 | 1.913 | 2025-08-11 | -0.016 | -0.810 | 1 | -0.780 |
| 3 | 2.225 | 2.196 | 2025-09-08 | -0.029 | -1.330 | 1 | -0.970 |
| 4 | 2.106 | 2.116 | 2025-10-06 | 0.010 | 0.490 | 0 | -0.550 |
| 5 | 2.467 | 2.471 | 2025-11-03 | 0.004 | 0.170 | 0 | -0.220 |
| 6 | 2.352 | 2.332 | 2025-12-01 | -0.020 | -0.830 | 1 | -0.060 |
| 7 | 2.296 | 2.288 | 2025-12-29 | -0.008 | -0.350 | 1 | -0.340 |
| 8 | 2.995 | 2.778 | 2026-01-26 | -0.217 | -7.250 | 1 | -2.810 |
| 9 | 3.253 | 3.216 | 2026-02-23 | -0.037 | -1.140 | 1 | -2.910 |
| 10 | 2.377 | 2.331 | 2026-03-23 | -0.046 | -1.930 | 1 | -3.440 |
| 11 | 2.735 | 2.704 | 2026-04-20 | -0.031 | -1.150 | 1 | -1.410 |

**Indicateurs de stabilité**

| n_fenetres | n_gagnees | n_perdues | delta_pct_moyen | delta_pct_median | delta_pct_ecart_type | delta_pct_min | delta_pct_max | part_du_gain_fenetre_max | delta_pct_premiere_moitie | delta_pct_seconde_moitie |
|---|---|---|---|---|---|---|---|---|---|---|
| 11 | 9 | 2 | -1.350 | -0.830 | 2.070 | -7.250 | 0.490 | 0.520 | -0.450 | -2.110 |

Lecture des deux indicateurs décisifs :

- **`part_du_gain_fenetre_max` = 0.52** — fraction du gain
  total portée par la seule meilleure fenêtre. Proche de 1, le résultat tient à
  une période et ne se généralise pas. C'était le défaut de l'étape 8.5, où le
  pli 3 portait presque tout l'écart.
- **`delta_pct_premiere_moitie` = -0.45** contre
  **`delta_pct_seconde_moitie` = -2.11** — les fenêtres
  récentes ressemblent le plus au test. Un gain qui s'y effondre est un mauvais
  présage, même si la moyenne globale reste favorable.


## d) Par produit

Zone morte de ±2 %. **3 amélioré(s), 10 égalisé(s), 0 dégradé(s).**

| maille | produit | mae_poisson | mae_tweedie | delta_mae | delta_pct | fenetres_gagnees | fenetres_evaluees | verdict |
|---|---|---|---|---|---|---|---|---|
| 15min | mobile to mobile réception | 5.851 | 5.821 | -0.031 | -0.520 | 8 | 11 | egalise |
| 15min | mobile to mobile emission | 5.851 | 5.821 | -0.030 | -0.510 | 8 | 11 | egalise |
| 15min | retrait | 5.679 | 5.626 | -0.053 | -0.940 | 6 | 11 | egalise |
| 15min | versement propre | 5.264 | 5.008 | -0.257 | -4.880 | 5 | 11 | ameliore |
| 15min | Paiment facture | 1.447 | 1.440 | -0.007 | -0.510 | 11 | 11 | egalise |
| 15min | payement binga | 1.379 | 1.369 | -0.010 | -0.730 | 10 | 11 | egalise |
| 15min | versement tiers | 1.217 | 1.163 | -0.054 | -4.460 | 11 | 11 | ameliore |
| 15min | mobile to mobile Réception Confrère | 1.191 | 1.187 | -0.003 | -0.280 | 8 | 11 | egalise |
| 15min | CMI TO WALLET | 1.046 | 1.041 | -0.005 | -0.450 | 9 | 11 | egalise |
| 15min | mobile to mobile emission Confrère | 0.921 | 0.916 | -0.005 | -0.580 | 10 | 11 | egalise |
| 15min | emission cash express | 0.461 | 0.456 | -0.004 | -0.990 | 11 | 11 | egalise |
| 15min | Micro Paiement - Paiement commerçant Emission | 0.270 | 0.264 | -0.006 | -2.100 | 10 | 10 | ameliore |
| 15min | Micro Paiement - Paiement commerçant Réception | 0.270 | 0.265 | -0.005 | -1.950 | 10 | 10 | egalise |

## e) Garde-fous de fuite temporelle

Vérifiés **pour chaque fenêtre et chaque variante**, avant tout apprentissage. Une violation interrompt l'exécution.

1. `max(date entraînement) < min(date validation)` — sur les données réellement passées au modèle, pas sur les bornes théoriques.
2. Aucune ligne n'atteint la période de test.
3. Aucune colonne exclue (cible, horodatage, `pred_*`) n'entre dans la matrice explicative.

| fenetre | max_date_entrainement | min_date_validation | ecart_heures | anteriorite_verifiee |
|---|---|---|---|---|
| 1 | 2025-07-13T00:00:00 | 2025-07-14T00:00:00 | 24.000 | 1 |
| 2 | 2025-08-10T00:00:00 | 2025-08-11T00:00:00 | 24.000 | 1 |
| 3 | 2025-09-07T00:00:00 | 2025-09-08T00:00:00 | 24.000 | 1 |
| 4 | 2025-10-05T00:00:00 | 2025-10-06T00:00:00 | 24.000 | 1 |
| 5 | 2025-11-02T00:00:00 | 2025-11-03T00:00:00 | 24.000 | 1 |
| 6 | 2025-11-30T00:00:00 | 2025-12-01T00:00:00 | 24.000 | 1 |
| 7 | 2025-12-28T00:00:00 | 2025-12-29T00:00:00 | 24.000 | 1 |
| 8 | 2026-01-25T00:00:00 | 2026-01-26T00:00:00 | 24.000 | 1 |
| 9 | 2026-02-22T00:00:00 | 2026-02-23T00:00:00 | 24.000 | 1 |
| 10 | 2026-03-22T00:00:00 | 2026-03-23T00:00:00 | 24.000 | 1 |
| 11 | 2026-04-19T00:00:00 | 2026-04-20T00:00:00 | 24.000 | 1 |

**Disponibilité des variables au moment de prédire**

| nature | variables |
|---|---|
| calendaire | 22 |
| non_classee | 18 |
| passe_strict | 7 |

18 variable(s) non classée(s) par le contrôle nominal. Ce n'est pas une fuite démontrée — le contrôle est nominal, et le contrat de non-fuite des variables est verrouillé par `tests/test_features.py` — mais ces variables ne sont pas non plus *prouvées* sûres ici, et sont listées pour inspection :

- `derniere_semaine_ramadan`
- `distance_aid_adha`
- `distance_aid_fitr`
- `ect_24`
- `ect_4`
- `ect_672`
- `ect_96`
- `jours_avant_fin_mois`
- `jours_depuis_bascule`
- `jours_depuis_debut_mois`
- `mois`
- `moy_24`
- `moy_4`
- `moy_672`
- `moy_96`
- `moy_meme_creneau_28j`
- `moy_meme_creneau_7j`
- `part_de_ramadan`

## f) Isolation des deux variantes

Paramètres **réellement transmis à LightGBM**. Seules `objective` et `tweedie_variance_power` ont le droit de diverger.

| parametre | poisson | tweedie_1.3 | identique | divergence_autorisee |
|---|---|---|---|---|
| bagging_fraction | 0.800 | 0.800 | 1 | 0 |
| bagging_freq | 1 | 1 | 1 | 0 |
| feature_fraction | 0.800 | 0.800 | 1 | 0 |
| lambda_l2 | 1.000 | 1.000 | 1 | 0 |
| learning_rate | 0.050 | 0.050 | 1 | 0 |
| metric | l1 | l1 | 1 | 0 |
| min_data_in_leaf | 200 | 200 | 1 | 0 |
| num_leaves | 63 | 63 | 1 | 0 |
| objective | poisson | tweedie | 0 | 1 |
| seed | 42 | 42 | 1 | 0 |
| tweedie_variance_power | <absent> | 1.300 | 0 | 1 |
| verbosity | -1 | -1 | 1 | 0 |

## g) Géométrie détaillée des fenêtres

| fenetre | debut_entrainement | fin_entrainement | jours_entrainement | debut_validation | fin_validation | jours_validation |
|---|---|---|---|---|---|---|
| 1 | 2025-01-15 | 2025-07-13 | 180 | 2025-07-14 | 2025-08-10 | 28 |
| 2 | 2025-01-15 | 2025-08-10 | 208 | 2025-08-11 | 2025-09-07 | 28 |
| 3 | 2025-01-15 | 2025-09-07 | 236 | 2025-09-08 | 2025-10-05 | 28 |
| 4 | 2025-01-15 | 2025-10-05 | 264 | 2025-10-06 | 2025-11-02 | 28 |
| 5 | 2025-01-15 | 2025-11-02 | 292 | 2025-11-03 | 2025-11-30 | 28 |
| 6 | 2025-01-15 | 2025-11-30 | 320 | 2025-12-01 | 2025-12-28 | 28 |
| 7 | 2025-01-15 | 2025-12-28 | 348 | 2025-12-29 | 2026-01-25 | 28 |
| 8 | 2025-01-15 | 2026-01-25 | 376 | 2026-01-26 | 2026-02-22 | 28 |
| 9 | 2025-01-15 | 2026-02-22 | 404 | 2026-02-23 | 2026-03-22 | 28 |
| 10 | 2025-01-15 | 2026-03-22 | 432 | 2026-03-23 | 2026-04-19 | 28 |
| 11 | 2025-01-15 | 2026-04-19 | 460 | 2026-04-20 | 2026-05-17 | 28 |

Chevauchement entre fenêtres de validation : **non**.


---

## Reproductibilité

```bash
python -m src.models.run_backtest_objectifs
```

Graine `42`. Exports : `data/processed/backtest_*.csv`.

**Aucune décision n'est appliquée par ce module.** `config.yaml` n'est pas
modifié : l'objectif de production reste `poisson` tant qu'une décision
journalisée n'en dispose pas autrement.
