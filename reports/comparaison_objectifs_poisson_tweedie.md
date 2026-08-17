# Fonction objectif — Poisson contre Tweedie à 15 minutes

**Stage PFA Wafacash Maroc — prévision de l'activité MyWafacash multi-produits**

> **Le jeu de test n'a pas été ouvert.** Tout est mesuré sur les fenêtres de
> backtesting du développement. Le garde-fou `_verifier_hors_test` est appliqué
> à chaque fenêtre et chaque variante, avant tout apprentissage.

### 1. Question scientifique

L'objectif Poisson actuellement utilisé par LightGBM est-il adapté à la maille
15 minutes, ou un objectif Tweedie permet-il une amélioration **robuste** ?

Aucune autre variation n'est testée : ni modèle, ni variable, ni architecture,
ni hyperparamètre. Seuls changent `objective` et `tweedie_variance_power`.

### 2. Diagnostic de dispersion existant

| Maille | Variance de Pearson des résidus | Lecture |
|---|---|---|
| 15 min | ≈ 31 | surdispersion résiduelle importante |
| heure | ≈ 1,2 | conforme à Poisson |
| jour | ≈ 952 | **non interprétable** |

Sous Poisson, la variance de Pearson vaut 1 en espérance. À 15 minutes, l'écart
est massif : c'est la raison mécanique qui justifie de tester Tweedie.

La valeur journalière est écartée de l'arbitrage : elle est dominée par le
produit batch `Virement reçu`, dont l'horodatage ne reflète pas une demande
client. Conclure Poisson contre Tweedie sur cette maille reviendrait à mesurer
ce seul produit.

**Ce diagnostic motive l'expérience, il ne la tranche pas.** Une surdispersion
résiduelle est une propriété des résidus ; elle ne garantit pas qu'un autre
objectif prédira mieux hors échantillon.

> **Ce chiffre est révisé par la présente expérience.** La section 11 montre que
> la valeur à 15 minutes est portée par **une seule fenêtre sur onze** — celle de
> l'événement de mars 2026 — et que la médiane des fenêtres est de l'ordre de
> **2**. La surdispersion résiduelle est un **événement**, pas une propriété
> structurelle. C'est la clé de lecture de tout ce qui suit.


### 3. Ancien test Tweedie — rappel

Deux expériences antérieures existent, et aucune n'est ignorée ici.

**Étape 8.5** (`reports/objectifs_8.md`, `src/models/run_objectifs.py`) — balayage
p = 1,1 / 1,3 / 1,5 / 1,7 sur **4 plis**, aux mailles 15 min et heure, sous deux
protocoles d'arrêt (`l1` et natif). Résultat sous `l1` à 15 min : Tweedie 1,3
gagnait 3,01 % de MAE, mais avec un signal/bruit apparié de **0,57** et un gain
porté presque entièrement par le pli 3. **Verdict : non concluant.**

Cette étape a produit une décision de méthode durable, **D-064** : toute
comparaison d'objectifs impose `metric: l1` comme critère d'arrêt commun. Sous
l'arrêt natif, la déviance de Tweedie plafonne tôt — 62 itérations contre 1 610
sous `l1` pour p = 1,7 — et le verdict s'inversait entre les deux protocoles. La
règle d'arrêt mesurait alors la règle d'arrêt, pas la loi.

**Étape 10** (`reports/backtest_objectifs_10.md`) — backtesting glissant à
**11 fenêtres** disjointes, mais **pour p = 1,3 seulement**. Résultat :
−1,53 % de MAE, signal/bruit 0,59, 9 fenêtres gagnées sur 11, test de signe
p = 0,065 — mais **+80,45 % de biais relatif**, et 52 % du gain porté par la
seule fenêtre 8. Poisson a été conservé.

Les chiffres cités dans la demande initiale (−1,53 %, +80 % de biais,
signal/bruit 0,59) sont ceux de l'**étape 10**, pas de l'étape 8.5.

### 4. Comparabilité avec le pipeline actuel

| Élément | Étape 8.5 | Étape 10 | Pipeline actuel | Comparable ? |
|---|---|---|---|---|
| Données | `features_15min.parquet` | idem | idem | **oui** |
| Périmètre produit | `produits_servis` (D-059/D-063) | idem | idem | **oui** |
| Maille | 15 min et heure | 15 min | 15 min | **oui** |
| Découpage | plis de `config.yaml` | fenêtres glissantes | — | protocoles distincts |
| Nombre de fenêtres | 4 plis | 11 fenêtres | — | **non** — c'est la différence utile |
| Variables | inchangées, cycliques comprises | idem | idem | **oui** |
| Encodage cyclique | `valeurs.min()` | `valeurs.min()` | origine déclarée | **oui — bit à bit** |
| Graine | 42 | 42 | 42 | **oui** |
| Hyperparamètres | `modele_lgbm` figés | idem | inchangés dans le diff | **oui** |
| Arrêt anticipé | `l1` et natif | `l1` (D-064) | `l1` | **oui** (protocole `l1`) |
| Métriques | `metrics.py` | idem | idem | **oui** |
| Valeurs de p | 1,1 · 1,3 · 1,5 · 1,7 | **1,3 seulement** | — | **non — trou comblé ici** |

**Deux vérifications de comparabilité méritent d'être explicitées.**

*L'encodage cyclique.* L'audit a corrigé un défaut latent : l'origine du cycle
était `valeurs.min()`, une statistique du lot. La correction déclare l'origine
(`ORIGINE_CRENEAU`, `ORIGINE_JOUR_SEMAINE`). Sur un lot complet — le cas de tout
entraînement — `min()` tombait déjà sur ces mêmes valeurs, et
`reports/correction_encodage_cyclique.md` établit la reproduction **au bit près**
sur 2 555 978 lignes. Le défaut n'était réel qu'au service, en scorant un créneau
isolé. **Les résultats de 8.5 et 10 restent donc valides.**

*Les hyperparamètres.* Le diff de `config.yaml` ne touche aucune valeur de
`modele_lgbm` : il ajoute une section `modele_final` séparée et des commentaires.
Les paramètres réellement transmis à LightGBM aujourd'hui — `learning_rate` 0,05,
`num_leaves` 63, `min_data_in_leaf` 200, `feature_fraction` 0,8,
`bagging_fraction` 0,8, `lambda_l2` 1,0, graine 42 — sont **identiques** à la
table d'isolation publiée à l'étape 10. La modification de `lightgbm_model.py`
cesse de transmettre des clés que LightGBM ignorait déjà.

**Conclusion de comparabilité.** Les deux expériences sont méthodologiquement
valides sous le pipeline actuel et ne sont pas rejouées à l'identique. Le trou
réel est ailleurs que là où la demande le supposait : **le balayage de p n'a
jamais été conduit sous le protocole robuste à 11 fenêtres.** L'étape 8.5 balaye
p sur 4 plis — le protocole dont l'insuffisance a justifié l'étape 10 ; l'étape 10
corrige le protocole mais fige p = 1,3. Ce module comble exactement cette
intersection manquante.

### 5. Protocole du replay

Le module **importe** la géométrie des fenêtres, les garde-fous de fuite, la
boucle d'évaluation et les agrégats de l'étape 10 plutôt que de les réécrire :
une réimplémentation aurait créé un second dispositif, et toute divergence
involontaire se serait fait passer pour un effet de la loi.

| Élément | Valeur |
|---|---|
| Maille | `15min`, `produits_servis` |
| Fenêtres | 11, validation 28 j, pas 28 j, sans chevauchement |
| Historique minimum | 180 jours |
| Origine d'entraînement | extensible |
| Arrêt anticipé | `metric: l1` imposé à toutes les variantes (D-064) |
| Graine | 42 |
| Valeurs de p | 1,1 · 1,3 · 1,5 · 1,7 · **1,9** |

`p = 1,9` étend la grille de l'étape 8.5. Il approche le régime Gamma
(Var = μ²), **sans masse en zéro**, et on l'attend mauvais sur des comptages
majoritairement nuls. C'est précisément son intérêt : une grille qui ne contient
que des valeurs plausibles ne peut pas montrer où la loi cesse de convenir.

Les cinq valeurs sont **fixées avant l'examen des résultats** et toutes publiées,
y compris celles qui perdent.


### 6. Résultats Poisson

| objectif | mae | mase | rmsse | biais | rmse | deviance_poisson | iterations_moyennes | duree_s |
|---|---|---|---|---|---|---|---|---|
| poisson | 2.403 | 0.856 | 1.569 | -0.105 | 5.230 | 1.988 | 886.800 | 827.000 |

### 7. Résultats Tweedie par `variance_power`

Toutes les valeurs de p sont publiées, gagnantes comme perdantes.

| objectif | mae | mase | rmsse | biais | rmse | deviance_poisson | iterations_moyennes | duree_s |
|---|---|---|---|---|---|---|---|---|
| poisson | 2.403 | 0.856 | 1.569 | -0.105 | 5.230 | 1.988 | 886.800 | 827.000 |
| tweedie_1.1 | 2.386 | 0.851 | 1.563 | -0.163 | 5.211 | 1.987 | 615.600 | 293.800 |
| tweedie_1.3 | 2.366 | 0.844 | 1.554 | -0.189 | 5.192 | 2.003 | 766.200 | 385.900 |
| tweedie_1.5 | 2.375 | 0.840 | 1.563 | -0.188 | 5.251 | 2.057 | 1 343.500 | 542.400 |
| tweedie_1.7 | 2.402 | 0.836 | 1.572 | -0.213 | 5.384 | 2.233 | 2 139.800 | 1 039.000 |
| tweedie_1.9 | 2.604 | 0.861 | 1.599 | -0.353 | 6.127 | 2.238 | 989.000 | 651.700 |

**Comparaison appariée à Poisson** — `delta` négatif = Tweedie fait mieux.

| objectif | mae | delta_mae | delta_mae_pct | biais_absolu | delta_biais_pct | ecart_type_apparie | signal_sur_bruit | concluant | n_fenetres_gagnees | n_fenetres_perdues | p_test_de_signe |
|---|---|---|---|---|---|---|---|---|---|---|---|
| poisson | 2.403 | 0.000 | 0.000 | 0.105 | 0.000 | — | — | 0 | 0 | 0 | — |
| tweedie_1.1 | 2.386 | -0.017 | -0.710 | 0.163 | 55.190 | 0.045 | 0.380 | 0 | 7 | 4 | 0.549 |
| tweedie_1.3 | 2.366 | -0.037 | -1.530 | 0.189 | 80.450 | 0.062 | 0.590 | 0 | 9 | 2 | 0.065 |
| tweedie_1.5 | 2.375 | -0.028 | -1.160 | 0.188 | 79.210 | 0.042 | 0.650 | 0 | 9 | 2 | 0.065 |
| tweedie_1.7 | 2.402 | -0.001 | -0.030 | 0.213 | 103.870 | 0.041 | 0.010 | 0 | 5 | 6 | 1.000 |
| tweedie_1.9 | 2.604 | 0.201 | 8.380 | 0.353 | 236.850 | 0.108 | 1.860 | 1 | 0 | 11 | 0.001 |

> Rappel de l'étape 10 : `ecart_type_apparie` et `signal_sur_bruit` supposent des
> fenêtres indépendantes, ce qu'elles ne sont pas — l'origine d'entraînement
> étant extensible, deux fenêtres voisines partagent l'essentiel de leur
> apprentissage. **Ces deux colonnes sont optimistes.**


### 8. Résultats par fold

**MAE, MASE, RMSE et biais de chaque objectif, fenêtre par fenêtre**

| fenetre | objectif | mae | mase | rmsse | biais | rmse | deviance_poisson |
|---|---|---|---|---|---|---|---|
| 1 | poisson | 1.747 | 0.790 | 1.206 | -0.064 | 3.362 | 1.175 |
| 1 | tweedie_1.1 | 1.739 | 0.788 | 1.206 | -0.103 | 3.403 | 1.183 |
| 1 | tweedie_1.3 | 1.734 | 0.783 | 1.211 | -0.140 | 3.389 | 1.196 |
| 1 | tweedie_1.5 | 1.735 | 0.772 | 1.219 | -0.192 | 3.416 | 1.243 |
| 1 | tweedie_1.7 | 1.770 | 0.765 | 1.224 | -0.135 | 3.540 | 1.331 |
| 1 | tweedie_1.9 | 1.881 | 0.778 | 1.234 | -0.054 | 3.753 | 1.435 |
| 2 | poisson | 1.928 | 0.868 | 1.359 | -0.168 | 3.588 | 1.283 |
| 2 | tweedie_1.1 | 1.919 | 0.867 | 1.359 | -0.154 | 3.557 | 1.283 |
| 2 | tweedie_1.3 | 1.913 | 0.861 | 1.359 | -0.179 | 3.564 | 1.282 |
| 2 | tweedie_1.5 | 1.903 | 0.848 | 1.365 | -0.188 | 3.559 | 1.307 |
| 2 | tweedie_1.7 | 1.921 | 0.846 | 1.375 | -0.199 | 3.610 | 1.378 |
| 2 | tweedie_1.9 | 2.006 | 0.868 | 1.395 | -0.145 | 3.842 | 1.434 |
| 3 | poisson | 2.225 | 0.988 | 1.610 | -0.239 | 4.252 | 1.462 |
| 3 | tweedie_1.1 | 2.198 | 0.987 | 1.608 | -0.216 | 4.157 | 1.452 |
| 3 | tweedie_1.3 | 2.196 | 0.983 | 1.610 | -0.283 | 4.159 | 1.454 |
| 3 | tweedie_1.5 | 2.196 | 0.976 | 1.618 | -0.310 | 4.171 | 1.484 |
| 3 | tweedie_1.7 | 2.196 | 0.967 | 1.628 | -0.341 | 4.216 | 1.578 |
| 3 | tweedie_1.9 | 2.471 | 1.013 | 1.668 | -0.454 | 4.983 | 1.690 |
| 4 | poisson | 2.106 | 0.968 | 1.539 | -0.243 | 3.542 | 1.378 |
| 4 | tweedie_1.1 | 2.118 | 0.967 | 1.541 | -0.322 | 3.584 | 1.389 |
| 4 | tweedie_1.3 | 2.116 | 0.965 | 1.540 | -0.252 | 3.576 | 1.387 |
| 4 | tweedie_1.5 | 2.108 | 0.956 | 1.536 | -0.218 | 3.570 | 1.401 |
| 4 | tweedie_1.7 | 2.110 | 0.954 | 1.542 | -0.202 | 3.589 | 1.441 |
| 4 | tweedie_1.9 | 2.135 | 0.956 | 1.557 | -0.085 | 3.645 | 1.591 |
| 5 | poisson | 2.467 | 0.807 | 1.292 | -0.050 | 4.976 | 1.383 |
| 5 | tweedie_1.1 | 2.480 | 0.807 | 1.295 | -0.046 | 5.040 | 1.393 |
| 5 | tweedie_1.3 | 2.471 | 0.803 | 1.296 | -0.080 | 5.150 | 1.409 |
| 5 | tweedie_1.5 | 2.487 | 0.798 | 1.307 | -0.100 | 5.235 | 1.431 |
| 5 | tweedie_1.7 | 2.555 | 0.791 | 1.320 | -0.209 | 5.618 | 1.516 |
| 5 | tweedie_1.9 | 2.833 | 0.821 | 1.363 | -0.538 | 6.956 | 1.792 |
| 6 | poisson | 2.352 | 0.752 | 1.185 | 0.119 | 4.344 | 1.333 |
| 6 | tweedie_1.1 | 2.349 | 0.749 | 1.183 | 0.134 | 4.376 | 1.331 |
| 6 | tweedie_1.3 | 2.332 | 0.745 | 1.178 | 0.126 | 4.358 | 1.320 |
| 6 | tweedie_1.5 | 2.337 | 0.743 | 1.180 | 0.146 | 4.380 | 1.326 |
| 6 | tweedie_1.7 | 2.324 | 0.734 | 1.178 | 0.090 | 4.335 | 1.355 |
| 6 | tweedie_1.9 | 2.603 | 0.768 | 1.234 | -0.253 | 5.438 | 1.539 |
| 7 | poisson | 2.296 | 0.770 | 1.367 | -0.183 | 4.770 | 1.570 |
| 7 | tweedie_1.1 | 2.306 | 0.772 | 1.380 | -0.229 | 4.819 | 1.594 |
| 7 | tweedie_1.3 | 2.288 | 0.765 | 1.369 | -0.236 | 4.790 | 1.608 |
| 7 | tweedie_1.5 | 2.280 | 0.766 | 1.406 | -0.286 | 4.821 | 1.755 |
| 7 | tweedie_1.7 | 2.299 | 0.763 | 1.397 | -0.247 | 4.841 | 2.001 |
| 7 | tweedie_1.9 | 2.537 | 0.773 | 1.377 | -0.504 | 5.839 | 1.844 |
| 8 | poisson | 2.995 | 0.951 | 1.646 | 0.308 | 5.921 | 2.067 |
| 8 | tweedie_1.1 | 2.848 | 0.916 | 1.588 | -0.138 | 5.663 | 2.047 |
| 8 | tweedie_1.3 | 2.778 | 0.902 | 1.573 | -0.155 | 5.543 | 2.049 |
| 8 | tweedie_1.5 | 2.851 | 0.912 | 1.584 | 0.022 | 5.757 | 2.141 |
| 8 | tweedie_1.7 | 2.920 | 0.917 | 1.595 | -0.112 | 6.139 | 2.291 |
| 8 | tweedie_1.9 | 3.131 | 0.935 | 1.630 | -0.677 | 7.646 | 2.552 |
| 9 | poisson | 3.253 | 1.016 | 3.686 | -0.415 | 13.439 | 7.091 |
| 9 | tweedie_1.1 | 3.255 | 1.004 | 3.646 | -0.490 | 13.506 | 7.073 |
| 9 | tweedie_1.3 | 3.216 | 0.987 | 3.608 | -0.558 | 13.437 | 7.203 |
| 9 | tweedie_1.5 | 3.211 | 0.975 | 3.620 | -0.618 | 13.632 | 7.383 |
| 9 | tweedie_1.7 | 3.272 | 0.978 | 3.664 | -0.697 | 13.977 | 8.401 |
| 9 | tweedie_1.9 | 3.619 | 1.028 | 3.700 | -0.686 | 14.888 | 7.267 |
| 10 | poisson | 2.377 | 0.701 | 1.073 | -0.260 | 4.303 | 1.454 |
| 10 | tweedie_1.1 | 2.357 | 0.703 | 1.095 | -0.214 | 4.239 | 1.455 |
| 10 | tweedie_1.3 | 2.331 | 0.694 | 1.064 | -0.265 | 4.165 | 1.458 |
| 10 | tweedie_1.5 | 2.345 | 0.692 | 1.065 | -0.261 | 4.199 | 1.481 |
| 10 | tweedie_1.7 | 2.359 | 0.689 | 1.069 | -0.244 | 4.239 | 1.537 |
| 10 | tweedie_1.9 | 2.577 | 0.720 | 1.105 | -0.331 | 4.800 | 1.641 |
| 11 | poisson | 2.735 | 0.794 | 1.247 | 0.071 | 4.991 | 1.617 |
| 11 | tweedie_1.1 | 2.724 | 0.792 | 1.242 | 0.019 | 4.929 | 1.595 |
| 11 | tweedie_1.3 | 2.704 | 0.789 | 1.242 | -0.030 | 4.939 | 1.598 |
| 11 | tweedie_1.5 | 2.725 | 0.789 | 1.247 | -0.035 | 4.981 | 1.606 |
| 11 | tweedie_1.7 | 2.752 | 0.789 | 1.253 | -0.025 | 5.071 | 1.639 |
| 11 | tweedie_1.9 | 2.896 | 0.803 | 1.280 | -0.115 | 5.518 | 1.756 |

**Dispersion inter-fenêtres** — le gain doit être lu contre elle.

| objectif | metrique | moyenne | mediane | ecart_type | minimum | maximum |
|---|---|---|---|---|---|---|
| poisson | mae | 2.407 | 2.352 | 0.445 | 1.747 | 3.253 |
| poisson | mase | 0.855 | 0.807 | 0.108 | 0.701 | 1.016 |
| poisson | rmse | 5.226 | 4.344 | 2.825 | 3.362 | 13.439 |
| poisson | biais | -0.102 | -0.168 | 0.206 | -0.415 | 0.308 |
| tweedie_1.1 | mae | 2.390 | 2.349 | 0.429 | 1.739 | 3.255 |
| tweedie_1.1 | mase | 0.850 | 0.807 | 0.104 | 0.703 | 1.004 |
| tweedie_1.1 | rmse | 5.207 | 4.376 | 2.840 | 3.403 | 13.506 |
| tweedie_1.1 | biais | -0.160 | -0.154 | 0.168 | -0.490 | 0.134 |
| tweedie_1.3 | mae | 2.371 | 2.331 | 0.415 | 1.734 | 3.216 |
| tweedie_1.3 | mase | 0.843 | 0.803 | 0.102 | 0.694 | 0.987 |
| tweedie_1.3 | rmse | 5.188 | 4.358 | 2.822 | 3.389 | 13.437 |
| tweedie_1.3 | biais | -0.187 | -0.179 | 0.172 | -0.558 | 0.126 |
| tweedie_1.5 | mae | 2.380 | 2.337 | 0.425 | 1.735 | 3.211 |
| tweedie_1.5 | mase | 0.839 | 0.798 | 0.101 | 0.692 | 0.976 |
| tweedie_1.5 | rmse | 5.247 | 4.380 | 2.878 | 3.416 | 13.632 |
| tweedie_1.5 | biais | -0.185 | -0.192 | 0.201 | -0.618 | 0.146 |
| tweedie_1.7 | mae | 2.407 | 2.324 | 0.441 | 1.770 | 3.272 |
| tweedie_1.7 | mase | 0.836 | 0.791 | 0.102 | 0.689 | 0.978 |
| tweedie_1.7 | rmse | 5.380 | 4.335 | 2.973 | 3.540 | 13.977 |
| tweedie_1.7 | biais | -0.211 | -0.202 | 0.199 | -0.697 | 0.090 |
| tweedie_1.9 | mae | 2.608 | 2.577 | 0.507 | 1.881 | 3.619 |
| tweedie_1.9 | mase | 0.860 | 0.821 | 0.107 | 0.720 | 1.028 |
| tweedie_1.9 | rmse | 6.119 | 5.438 | 3.174 | 3.645 | 14.888 |
| tweedie_1.9 | biais | -0.349 | -0.331 | 0.235 | -0.686 | -0.054 |

**Concentration du gain**

| objectif | n_fenetres | n_gagnees | n_perdues | delta_pct_moyen | delta_pct_median | delta_pct_ecart_type | delta_pct_min | delta_pct_max | part_du_gain_fenetre_max | delta_pct_premiere_moitie | delta_pct_seconde_moitie |
|---|---|---|---|---|---|---|---|---|---|---|---|
| tweedie_1.1 | 11 | 7 | 4 | -0.619 | -0.400 | 1.529 | -4.900 | 0.560 | 0.653 | -0.204 | -0.965 |
| tweedie_1.3 | 11 | 9 | 2 | -1.354 | -0.830 | 2.070 | -7.250 | 0.490 | 0.520 | -0.448 | -2.108 |
| tweedie_1.5 | 11 | 9 | 2 | -1.055 | -0.710 | 1.423 | -4.830 | 0.810 | 0.442 | -0.486 | -1.528 |
| tweedie_1.7 | 11 | 5 | 6 | 0.021 | 0.100 | 1.591 | -2.530 | 3.560 | 0.480 | 0.678 | -0.527 |
| tweedie_1.9 | 11 | 0 | 11 | 8.203 | 8.410 | 3.957 | 1.370 | 14.860 | — | 7.794 | 8.543 |

`part_du_gain_fenetre_max` est l'indicateur décisif : proche de 1, le gain tient
à une seule période et ne se généralise pas.


### 9. Résultats par produit

Zone morte de ±2 %.

| objectif | ameliore | egalise | degrade |
|---|---|---|---|
| tweedie_1.1 | 2 | 11 | 0 |
| tweedie_1.3 | 3 | 10 | 0 |
| tweedie_1.5 | 5 | 8 | 0 |
| tweedie_1.7 | 6 | 6 | 1 |
| tweedie_1.9 | 3 | 7 | 3 |

**MAE par produit et par objectif**

| produit | poisson | tweedie_1.1 | tweedie_1.3 | tweedie_1.5 | tweedie_1.7 | tweedie_1.9 |
|---|---|---|---|---|---|---|
| mobile to mobile réception | 5.851 | 5.866 | 5.821 | 5.840 | 5.858 | 6.064 |
| mobile to mobile emission | 5.851 | 5.866 | 5.821 | 5.841 | 5.857 | 6.067 |
| retrait | 5.679 | 5.631 | 5.626 | 5.730 | 6.032 | 7.791 |
| versement propre | 5.264 | 5.101 | 5.008 | 5.029 | 5.079 | 5.302 |
| Paiment facture | 1.447 | 1.446 | 1.440 | 1.433 | 1.436 | 1.460 |
| payement binga | 1.379 | 1.375 | 1.369 | 1.366 | 1.364 | 1.392 |
| versement tiers | 1.217 | 1.192 | 1.163 | 1.163 | 1.154 | 1.194 |
| mobile to mobile Réception Confrère | 1.191 | 1.188 | 1.187 | 1.178 | 1.174 | 1.208 |
| CMI TO WALLET | 1.046 | 1.044 | 1.041 | 1.037 | 1.035 | 1.058 |
| mobile to mobile emission Confrère | 0.921 | 0.920 | 0.916 | 0.905 | 0.898 | 0.920 |
| emission cash express | 0.461 | 0.460 | 0.456 | 0.447 | 0.435 | 0.451 |
| Micro Paiement - Paiement commerçant Emission | 0.270 | 0.269 | 0.264 | 0.260 | 0.257 | 0.260 |
| Micro Paiement - Paiement commerçant Réception | 0.270 | 0.269 | 0.265 | 0.260 | 0.258 | 0.260 |

**Biais par produit et par objectif**

| produit | poisson | tweedie_1.1 | tweedie_1.3 | tweedie_1.5 | tweedie_1.7 | tweedie_1.9 |
|---|---|---|---|---|---|---|
| CMI TO WALLET | 0.018 | 0.018 | 0.008 | -0.004 | -0.011 | 0.024 |
| Micro Paiement - Paiement commerçant Emission | 0.007 | 0.005 | -0.010 | -0.037 | -0.052 | -0.016 |
| Micro Paiement - Paiement commerçant Réception | 0.007 | 0.005 | -0.009 | -0.037 | -0.052 | -0.016 |
| Paiment facture | -0.026 | -0.046 | -0.058 | -0.086 | -0.063 | 0.019 |
| emission cash express | -0.010 | -0.009 | -0.018 | -0.035 | -0.056 | -0.023 |
| mobile to mobile Réception Confrère | 0.015 | -0.004 | -0.008 | -0.022 | -0.030 | 0.028 |
| mobile to mobile emission | -0.483 | -0.567 | -0.565 | -0.527 | -0.441 | -0.675 |
| mobile to mobile emission Confrère | 0.005 | -0.001 | -0.009 | -0.035 | -0.054 | -0.033 |
| mobile to mobile réception | -0.479 | -0.564 | -0.565 | -0.525 | -0.440 | -0.678 |
| payement binga | -0.013 | -0.039 | -0.043 | -0.057 | -0.067 | -0.043 |
| retrait | -0.485 | -0.476 | -0.479 | -0.426 | -0.632 | -1.796 |
| versement propre | 0.091 | -0.286 | -0.560 | -0.489 | -0.630 | -1.058 |
| versement tiers | 0.011 | -0.116 | -0.106 | -0.133 | -0.217 | -0.255 |

### 10. Résultats sur zéros / valeurs positives

Analyse **descriptive** : elle éclaire où un objectif gagne, elle ne participe pas au verdict.

| objectif | groupe | n_lignes | mae | rmse | biais | moyenne_reelle | moyenne_prevue |
|---|---|---|---|---|---|---|---|
| poisson | y = 0 | 164 499.000 | 0.463 | 3.836 | 0.463 | 0.000 | 0.463 |
| poisson | y > 0 | 218 551.000 | 3.796 | 13.510 | -0.529 | 17.890 | 17.408 |
| tweedie_1.1 | y = 0 | 164 499.000 | 0.453 | 3.774 | 0.453 | 0.000 | 0.453 |
| tweedie_1.1 | y > 0 | 218 551.000 | 3.774 | 13.453 | -0.621 | 17.890 | 17.321 |
| tweedie_1.3 | y = 0 | 164 499.000 | 0.429 | 3.190 | 0.429 | 0.000 | 0.429 |
| tweedie_1.3 | y > 0 | 218 551.000 | 3.758 | 13.562 | -0.649 | 17.890 | 17.281 |
| tweedie_1.5 | y = 0 | 164 499.000 | 0.408 | 3.285 | 0.408 | 0.000 | 0.408 |
| tweedie_1.5 | y > 0 | 218 551.000 | 3.789 | 13.742 | -0.632 | 17.890 | 17.287 |
| tweedie_1.7 | y = 0 | 164 499.000 | 0.388 | 3.339 | 0.388 | 0.000 | 0.388 |
| tweedie_1.7 | y > 0 | 218 551.000 | 3.852 | 14.215 | -0.662 | 17.890 | 17.251 |
| tweedie_1.9 | y = 0 | 164 499.000 | 0.421 | 2.689 | 0.421 | 0.000 | 0.421 |
| tweedie_1.9 | y > 0 | 218 551.000 | 4.176 | 16.618 | -0.928 | 17.890 | 16.944 |

### 11. Résultats par niveau d'activité

Seuils figés avant l'examen des résultats, définis sur la cible observée : faible (y<1), moyenne (1<=y<5), forte (y>=5).

| objectif | niveau | n_lignes | mae | rmse | biais |
|---|---|---|---|---|---|
| poisson | faible (y<1) | 164 499.000 | 0.463 | 3.836 | 0.463 |
| poisson | moyenne (1<=y<5) | 117 619.000 | 1.088 | 1.957 | 0.155 |
| poisson | forte (y>=5) | 99 570.000 | 6.995 | 19.839 | -1.338 |
| tweedie_1.1 | faible (y<1) | 164 499.000 | 0.453 | 3.774 | 0.453 |
| tweedie_1.1 | moyenne (1<=y<5) | 117 619.000 | 1.083 | 2.019 | 0.140 |
| tweedie_1.1 | forte (y>=5) | 99 570.000 | 6.953 | 19.748 | -1.520 |
| tweedie_1.3 | faible (y<1) | 164 499.000 | 0.429 | 3.190 | 0.429 |
| tweedie_1.3 | moyenne (1<=y<5) | 117 619.000 | 1.083 | 2.002 | 0.123 |
| tweedie_1.3 | forte (y>=5) | 99 570.000 | 6.918 | 19.911 | -1.562 |
| tweedie_1.5 | faible (y<1) | 164 499.000 | 0.408 | 3.285 | 0.408 |
| tweedie_1.5 | moyenne (1<=y<5) | 117 619.000 | 1.088 | 2.026 | 0.098 |
| tweedie_1.5 | forte (y>=5) | 99 570.000 | 6.979 | 20.176 | -1.494 |
| tweedie_1.7 | faible (y<1) | 164 499.000 | 0.388 | 3.339 | 0.388 |
| tweedie_1.7 | moyenne (1<=y<5) | 117 619.000 | 1.097 | 1.987 | 0.087 |
| tweedie_1.7 | forte (y>=5) | 99 570.000 | 7.106 | 20.883 | -1.547 |
| tweedie_1.9 | faible (y<1) | 164 499.000 | 0.421 | 2.689 | 0.421 |
| tweedie_1.9 | moyenne (1<=y<5) | 117 619.000 | 1.102 | 2.011 | 0.164 |
| tweedie_1.9 | forte (y>=5) | 99 570.000 | 7.808 | 24.446 | -2.217 |

**Ce que montrent ces deux tableaux — le mécanisme du gain**

C'est l'observation la plus instructive de l'expérience. Le gain de Tweedie est
concentré sur les créneaux **vides**, et il croît régulièrement avec *p* :
`y = 0` passe de 0,463 (Poisson) à 0,388 (p = 1,7). Sur `y > 0`, le MAE ne
s'améliore quasiment pas puis **se dégrade** — 3,796 pour Poisson, 3,758 au mieux
(p = 1,3), déjà 3,852 à p = 1,7 et 4,176 à p = 1,9.

La lecture par niveau d'activité dit la même chose : le biais sur les créneaux
faibles reste positif et diminue avec *p*, pendant que le biais sur les créneaux
forts devient **de plus en plus négatif** (−1,338 → −1,547).

**Tweedie n'absorbe pas la surdispersion : il écrase les prévisions vers zéro.**
Le MAE y gagne parce que les créneaux vides sont majoritaires (164 499 lignes
contre 218 551), mais la prévision moyenne sur les créneaux actifs s'éloigne du
réel (17,408 → 17,251 pour une moyenne réelle de 17,890). C'est exactement ce que
mesure la dégradation du biais, et c'est le contraire de ce qu'on attend d'une
loi mieux spécifiée. **Le gain de MAE et la dégradation du biais ne sont pas deux
effets indépendants : ce sont deux lectures du même comportement.**

Pour un service qui dimensionne des effectifs, sous-estimer les créneaux chargés
pour mieux prédire des créneaux vides est un mauvais échange.


**Variance de Pearson des résidus, relue après coup**

La loi a-t-elle absorbé la surdispersion qu'on lui reprochait de ne pas modéliser ? Le calcul est celui de `lgbm.diagnostic_residus`, celui-là même qui a produit la valeur de référence.

| objectif | n | moyenne_reelle | moyenne_prevue | variance_residus | ratio_variance_moyenne_residus | variance_pearson | surdispersion_pearson | variance_pearson_mediane_fenetres | variance_pearson_min_fenetre | variance_pearson_max_fenetre |
|---|---|---|---|---|---|---|---|---|---|---|
| poisson | 381 688.000 | 10.180 | 10.078 | 110.187 | 10.824 | 68.838 | 68.841 | 1.858 | 1.360 | 734.280 |
| tweedie_1.1 | 381 688.000 | 10.180 | 10.021 | 109.104 | 10.718 | 67.854 | 67.859 | 1.888 | 1.430 | 720.007 |
| tweedie_1.3 | 381 688.000 | 10.180 | 9.995 | 109.010 | 10.709 | 95.089 | 95.101 | 2.133 | 1.516 | 1 004.415 |
| tweedie_1.5 | 381 688.000 | 10.180 | 9.996 | 112.077 | 11.010 | 248.131 | 248.208 | 67.511 | 5.976 | 1 455.440 |
| tweedie_1.7 | 381 688.000 | 10.180 | 9.970 | 119.745 | 11.763 | 149 924 492 588.178 | 149 925 490 330.108 | 11 735 477.952 | 225 567.936 | 1 625 365 710 371.475 |
| tweedie_1.9 | 381 688.000 | 10.180 | 9.833 | 160.134 | 15.731 | 842 925 334 426 801 274 948 525 394 680 657 240 505 513 410 560.000 | 842 929 751 273 272 367 117 539 902 374 563 204 152 288 083 968.000 | 1 538 982 840 858 743 040.000 | 341 076 486.238 | 9 310 818 339 018 186 955 320 036 675 977 308 704 754 886 508 544.000 |

> **Attention à la lecture.** La variance de Pearson divise par `mu` : elle
> explose mécaniquement dès qu'un objectif prédit des valeurs arbitrairement
> proches de zéro. Pour `p >= 1.7`, les valeurs obtenues ne mesurent plus une
> surdispersion exploitable — elles confirment l'écrasement vers zéro décrit
> ci-dessus. **Aucune valeur de p ne ramène ce diagnostic vers 1.**

#### La surdispersion résiduelle n'est pas structurelle — c'est un événement

L'écart entre la valeur **globale** et la **médiane des fenêtres**, dans le
tableau ci-dessus, est le résultat le plus important de cette section. Le détail
pour Poisson :

| fenetre | variance_pearson |
|---|---|
| 1 | 1.360 |
| 2 | 1.470 |
| 3 | 1.860 |
| 4 | 1.860 |
| 5 | 1.520 |
| 6 | 1.390 |
| 7 | 6.450 |
| 8 | 2.990 |
| 9 | 734.280 |
| 10 | 2.000 |
| 11 | 1.520 |

Dix fenêtres sur onze donnent une variance de Pearson entre **1,4 et 6,5**. La
onzième — la **fenêtre 9**, 2026-02-23 → 2026-03-22 — donne **734**. C'est elle,
et elle seule, qui produit la valeur globale de 68,8.

Dans cette fenêtre, la dispersion est portée par deux produits :
`versement propre` (7 480) et `versement tiers` (1 993), tous les autres restant
entre 0,2 et 4,6. Cette période est celle de l'**événement de mars 2026** déjà
documenté par le projet : un déplacement d'horaire de traitement, unique sur
502 jours, qui n'est pas une demande client.

**Conséquence sur la prémisse de l'expérience.** Le chiffre de référence qui
justifiait de tester Tweedie — « variance de Pearson ≈ 31 à 15 minutes, donc
surdispersion résiduelle massive » — décrit un **événement ponctuel agrégé dans
une moyenne**, non une propriété permanente des résidus. Hors fenêtre 9, la
variance de Pearson de Poisson vaut **2,24** : élevée par rapport à 1, mais d'un
tout autre ordre que 31, et sans commune mesure avec ce qui justifierait de
changer de loi.

Cela n'invalide pas la démarche — la question méritait d'être posée, et le
diagnostic était le bon point de départ. Mais cela explique **pourquoi Tweedie
n'apporte rien de robuste** : on lui demandait de corriger une surdispersion qui,
pour l'essentiel, n'est pas là. Une loi à queue plus lourde ne peut pas modéliser
un changement d'horaire de traitement ; seul le calendrier le peut.

C'est aussi la lecture qui réconcilie les deux observations de ce rapport : le
gain de Tweedie se concentre sur les fenêtres de choc (fenêtre 8) parce qu'il
n'agit que là où le modèle est pris en défaut par un événement — et il y agit par
prudence globale, pas par meilleure spécification.


### 12. Analyse du biais


Le biais est traité ici comme un **critère de décision à part entière**, et non
comme une note de contexte. L'étape 10 avait mesuré −1,53 % de MAE pour +80 % de
biais relatif : une loi qui gagne au MAE en décalant systématiquement ses
prévisions n'est pas une meilleure loi pour un service qui dimensionne des
effectifs sur ces prévisions.

`delta_biais_pct` est calculé **en valeur absolue** : un biais qui passe de −0,10
à −0,19 s'aggrave, même si le nombre signé diminue.

| objectif | biais | biais_absolu | delta_biais_pct | delta_mae_pct |
|---|---|---|---|---|
| poisson | -0.105 | 0.105 | 0.000 | 0.000 |
| tweedie_1.1 | -0.163 | 0.163 | 55.190 | -0.710 |
| tweedie_1.3 | -0.189 | 0.189 | 80.450 | -1.530 |
| tweedie_1.5 | -0.188 | 0.188 | 79.210 | -1.160 |
| tweedie_1.7 | -0.213 | 0.213 | 103.870 | -0.030 |
| tweedie_1.9 | -0.353 | 0.353 | 236.850 | 8.380 |

### 13. Stabilité selon `variance_power`


C'est le cœur du verdict. Un gain qui n'apparaît que pour une seule valeur de p
est un accident d'échantillonnage ; un gain qui varie régulièrement avec p est
la signature d'un effet réel de la loi.

| p | objectif | mae | delta_mae_pct | biais | delta_biais_pct | signal_sur_bruit | n_fenetres_gagnees | n_fenetres_perdues |
|---|---|---|---|---|---|---|---|---|
| 1.100 | tweedie_1.1 | 2.386 | -0.710 | -0.163 | 55.190 | 0.380 | 7 | 4 |
| 1.300 | tweedie_1.3 | 2.366 | -1.530 | -0.189 | 80.450 | 0.590 | 9 | 2 |
| 1.500 | tweedie_1.5 | 2.375 | -1.160 | -0.188 | 79.210 | 0.650 | 9 | 2 |
| 1.700 | tweedie_1.7 | 2.402 | -0.030 | -0.213 | 103.870 | 0.010 | 5 | 6 |
| 1.900 | tweedie_1.9 | 2.604 | 8.380 | -0.353 | 236.850 | 1.860 | 0 | 11 |

**Lecture.** Le balayage se comporte comme une courbe, pas comme un accident :
le gain monte de p = 1,1 (−0,71 %) à un optimum plat autour de p = 1,3 / 1,5
(−1,53 % et −1,16 %), s'annule à p = 1,7 (−0,03 %) puis s'effondre franchement à
p = 1,9 (+8,38 %). C'est **le seul critère du protocole que Tweedie satisfait
réellement** : l'effet est régulier en *p*, ce qui exclut le pur hasard
d'échantillonnage, et l'optimum n'est pas au bord de la grille.

`p = 1,9` remplit exactement le rôle attendu : proche du régime Gamma, sans masse
en zéro, il perd sur **11 fenêtres sur 11**. La grille montre donc bien où la loi
cesse de convenir — ce qu'une grille de valeurs uniquement plausibles n'aurait
pas pu établir.

Mais cette régularité ne suffit pas. Le même balayage montre que le biais absolu
se dégrade **de façon tout aussi monotone** (+55 %, +80 %, +79 %, +104 %, +237 %),
et sans exception : **aucune valeur de p n'améliore le MAE sans dégrader le
biais**. Il n'existe donc pas, dans cette famille, de réglage qui offre le gain
sans la contrepartie.


### 14. Robustesse inter-plis

| fenetre | objectif | mae_poisson | mae_tweedie | delta | delta_pct | tweedie_gagne |
|---|---|---|---|---|---|---|
| 1 | tweedie_1.1 | 1.747 | 1.739 | -0.008 | -0.460 | 1 |
| 2 | tweedie_1.1 | 1.928 | 1.920 | -0.009 | -0.450 | 1 |
| 3 | tweedie_1.1 | 2.225 | 2.198 | -0.027 | -1.220 | 1 |
| 4 | tweedie_1.1 | 2.106 | 2.117 | 0.012 | 0.560 | 0 |
| 5 | tweedie_1.1 | 2.467 | 2.480 | 0.014 | 0.550 | 0 |
| 6 | tweedie_1.1 | 2.352 | 2.349 | -0.003 | -0.130 | 1 |
| 7 | tweedie_1.1 | 2.296 | 2.306 | 0.010 | 0.420 | 0 |
| 8 | tweedie_1.1 | 2.995 | 2.848 | -0.147 | -4.900 | 1 |
| 9 | tweedie_1.1 | 3.253 | 3.255 | 0.002 | 0.060 | 0 |
| 10 | tweedie_1.1 | 2.377 | 2.357 | -0.020 | -0.840 | 1 |
| 11 | tweedie_1.1 | 2.735 | 2.724 | -0.011 | -0.400 | 1 |
| 1 | tweedie_1.3 | 1.747 | 1.734 | -0.013 | -0.760 | 1 |
| 2 | tweedie_1.3 | 1.928 | 1.913 | -0.016 | -0.810 | 1 |
| 3 | tweedie_1.3 | 2.225 | 2.196 | -0.029 | -1.330 | 1 |
| 4 | tweedie_1.3 | 2.106 | 2.116 | 0.010 | 0.490 | 0 |
| 5 | tweedie_1.3 | 2.467 | 2.471 | 0.004 | 0.170 | 0 |
| 6 | tweedie_1.3 | 2.352 | 2.332 | -0.020 | -0.830 | 1 |
| 7 | tweedie_1.3 | 2.296 | 2.288 | -0.008 | -0.350 | 1 |
| 8 | tweedie_1.3 | 2.995 | 2.778 | -0.217 | -7.250 | 1 |
| 9 | tweedie_1.3 | 3.253 | 3.216 | -0.037 | -1.140 | 1 |
| 10 | tweedie_1.3 | 2.377 | 2.331 | -0.046 | -1.930 | 1 |
| 11 | tweedie_1.3 | 2.735 | 2.703 | -0.031 | -1.150 | 1 |
| 1 | tweedie_1.5 | 1.747 | 1.735 | -0.012 | -0.710 | 1 |
| 2 | tweedie_1.5 | 1.928 | 1.903 | -0.026 | -1.330 | 1 |
| 3 | tweedie_1.5 | 2.225 | 2.196 | -0.029 | -1.310 | 1 |
| 4 | tweedie_1.5 | 2.106 | 2.108 | 0.002 | 0.110 | 0 |
| 5 | tweedie_1.5 | 2.467 | 2.487 | 0.020 | 0.810 | 0 |
| 6 | tweedie_1.5 | 2.352 | 2.337 | -0.015 | -0.650 | 1 |
| 7 | tweedie_1.5 | 2.296 | 2.280 | -0.016 | -0.700 | 1 |
| 8 | tweedie_1.5 | 2.995 | 2.851 | -0.144 | -4.830 | 1 |
| 9 | tweedie_1.5 | 3.253 | 3.211 | -0.042 | -1.290 | 1 |
| 10 | tweedie_1.5 | 2.377 | 2.345 | -0.032 | -1.330 | 1 |
| 11 | tweedie_1.5 | 2.735 | 2.725 | -0.010 | -0.370 | 1 |
| 1 | tweedie_1.7 | 1.747 | 1.770 | 0.023 | 1.290 | 0 |
| 2 | tweedie_1.7 | 1.928 | 1.921 | -0.007 | -0.390 | 1 |
| 3 | tweedie_1.7 | 2.225 | 2.196 | -0.029 | -1.280 | 1 |
| 4 | tweedie_1.7 | 2.106 | 2.110 | 0.004 | 0.210 | 0 |
| 5 | tweedie_1.7 | 2.467 | 2.555 | 0.088 | 3.560 | 0 |
| 6 | tweedie_1.7 | 2.352 | 2.324 | -0.028 | -1.170 | 1 |
| 7 | tweedie_1.7 | 2.296 | 2.299 | 0.002 | 0.100 | 0 |
| 8 | tweedie_1.7 | 2.995 | 2.919 | -0.076 | -2.530 | 1 |
| 9 | tweedie_1.7 | 3.253 | 3.273 | 0.020 | 0.610 | 0 |
| 10 | tweedie_1.7 | 2.377 | 2.359 | -0.019 | -0.780 | 1 |
| 11 | tweedie_1.7 | 2.735 | 2.752 | 0.017 | 0.610 | 0 |
| 1 | tweedie_1.9 | 1.747 | 1.882 | 0.134 | 7.680 | 0 |
| 2 | tweedie_1.9 | 1.928 | 2.006 | 0.077 | 4.010 | 0 |
| 3 | tweedie_1.9 | 2.225 | 2.471 | 0.246 | 11.050 | 0 |
| 4 | tweedie_1.9 | 2.106 | 2.135 | 0.029 | 1.370 | 0 |
| 5 | tweedie_1.9 | 2.467 | 2.833 | 0.367 | 14.860 | 0 |
| 6 | tweedie_1.9 | 2.352 | 2.603 | 0.251 | 10.670 | 0 |
| 7 | tweedie_1.9 | 2.296 | 2.537 | 0.241 | 10.490 | 0 |
| 8 | tweedie_1.9 | 2.995 | 3.131 | 0.136 | 4.540 | 0 |
| 9 | tweedie_1.9 | 3.253 | 3.619 | 0.367 | 11.270 | 0 |
| 10 | tweedie_1.9 | 2.377 | 2.577 | 0.200 | 8.410 | 0 |
| 11 | tweedie_1.9 | 2.735 | 2.896 | 0.161 | 5.880 | 0 |

**La fenêtre 8 porte le gain, pour toutes les valeurs de p.**

Le tableau ci-dessus se lit d'abord en colonne : quel que soit *p*, l'écart le
plus favorable à Tweedie tombe sur la **fenêtre 8** (2026-01-26 → 2026-02-22),
avec −4,90 % à −7,25 % là où les autres fenêtres restent presque toutes sous 2 %.
C'est aussi la seule fenêtre où Poisson affiche un biais **positif** (+0,308).

Cette fenêtre contient le **début du Ramadan 2026** (~16 février). Le gain de
Tweedie s'y explique par le même mécanisme que partout ailleurs : face à une
rupture de régime que le modèle n'anticipe pas, une loi qui tire les prévisions
vers le bas se trompe moins en valeur absolue. **Ce n'est pas une meilleure
modélisation du Ramadan, c'est une prudence systématique qui se trouve payante
lors d'un choc.**

L'étape 10 avait fait le même constat sur p = 1,3 seul (52 % du gain porté par
cette fenêtre). Le balayage montre que ce n'est pas une particularité de p = 1,3 :
c'est la structure du gain de Tweedie sur ce jeu.


Le test de signe ne suppose ni normalité ni égalité des variances, mais il reste
sensible à la dépendance entre fenêtres. Avec 11 fenêtres non indépendantes, une
p-valeur ne doit pas être surinterprétée.


### 15. Comparaison avec le précédent test Tweedie

| source | objectif | delta_mae_pct | signal_sur_bruit | n_gagnees | n_evaluees |
|---|---|---|---|---|---|
| ce replay (11 fenetres) | tweedie_1.1 | -0.710 | 0.380 | 7 | 11 |
| etape 8.5 (4 plis, arret l1) | tweedie_1.1 | -1.730 | 0.440 | 2 | 4 |
| ce replay (11 fenetres) | tweedie_1.3 | -1.530 | 0.590 | 9 | 11 |
| etape 10 (11 fenetres) | tweedie_1.3 | -1.530 | 0.590 | 9 | 11 |
| etape 8.5 (4 plis, arret l1) | tweedie_1.3 | -3.010 | 0.570 | 3 | 4 |
| ce replay (11 fenetres) | tweedie_1.5 | -1.160 | 0.650 | 9 | 11 |
| etape 8.5 (4 plis, arret l1) | tweedie_1.5 | -2.940 | 0.580 | 3 | 4 |
| ce replay (11 fenetres) | tweedie_1.7 | -0.030 | 0.010 | 5 | 11 |
| etape 8.5 (4 plis, arret l1) | tweedie_1.7 | -1.240 | 0.390 | 3 | 4 |
| ce replay (11 fenetres) | tweedie_1.9 | 8.380 | 1.860 | 0 | 11 |

### 16. Limites

1. **Les fenêtres ne sont pas indépendantes.** L'origine d'entraînement étant
   extensible, la fenêtre 11 s'entraîne sur un jeu contenant intégralement celui
   de la fenêtre 1. L'écart-type apparié sous-estime l'incertitude réelle, et le
   signal/bruit qui en découle est optimiste.
2. **Onze fenêtres restent peu.** Aucune p-valeur calculée sur cet effectif ne
   constitue une preuve statistique.
3. **La maille jour est exclue de l'arbitrage.** Sa variance de Pearson de 952
   est dominée par le produit batch `Virement reçu` ; un verdict qui s'y
   appuierait mesurerait ce seul produit.
4. **La maille heure n'est pas rejouée ici.** Elle a été traitée à l'étape 8.5,
   sur 4 plis, avec un résultat cohérent avec son diagnostic (variance de
   Pearson ≈ 1,2, gains inférieurs à ceux de 15 min). La rejouer sur 11 fenêtres
   doublerait le coût pour la maille où la théorie prédit le moins d'effet.
5. **Le test reste scellé.** Aucune de ces conclusions n'est une mesure de
   performance finale.


### 17. Verdict — **B**

- 4/5 valeurs de p ameliorent le MAE moyen.
- 1/5 valeurs de p atteignent un signal/bruit >= 1.
- 4/4 des p gagnants au MAE degradent le biais absolu de plus de 20 %.
- Concentration maximale du gain sur une fenetre : 0.65.
- Gain visible mais assorti d'au moins une reserve (biais, coherence selon p, ou concentration).

**Tweedie prometteur mais non concluant.** Une amélioration est visible, mais elle s'accompagne d'au moins une réserve — biais, instabilité selon p, ou concentration sur peu de fenêtres. Poisson est conservé faute de preuve suffisante, pas faute de signal.


### 18. Recommandation

**Conserver Poisson.** La question posée — « l'objectif Poisson est-il adapté à
la maille 15 minutes ? » — reçoit une réponse plus précise qu'un simple non-lieu :

1. **La prémisse était en partie fausse.** La surdispersion résiduelle à
   15 minutes n'est pas structurelle : hors la fenêtre de l'événement de mars
   2026, la variance de Pearson vaut ≈ 2,2 et non ≈ 31. On demandait à Tweedie
   de corriger un défaut qui, pour l'essentiel, n'existe pas — et aucune valeur
   de *p* ne ramène ce diagnostic vers 1.
2. **Le gain de MAE et la dégradation du biais sont le même phénomène**, pas un
   arbitrage réglable. Il n'existe aucun *p* qui donne l'un sans l'autre.
3. **Le gain se concentre là où le modèle subit un choc** (fenêtre 8, début du
   Ramadan). C'est une prudence opportune, pas une meilleure spécification.

**Ce qui suit logiquement — et qui n'est pas fait ici.** La révision du
diagnostic déplace la question. Ce qui reste inexpliqué à 15 minutes n'est pas
une surdispersion diffuse que corrigerait une autre loi, mais **une poignée
d'événements calendaires** — mars 2026, l'entrée en Ramadan — sur deux produits
de versement. C'est un problème de **représentation du calendrier et des régimes
de traitement**, pas de fonction objectif. Le levier de la loi peut être
considéré comme épuisé ; celui du calendrier ne l'est pas, et l'ablation
Ramadan × créneau l'avait déjà signalé. À arbitrer avec l'encadrant.

Aucune décision n'est appliquée par ce module. `config.yaml` n'est pas modifié :
l'objectif de production reste `poisson` tant qu'une décision journalisée n'en
dispose pas autrement.

---

## Reproductibilité

```bash
python -m src.models.run_objective_comparison
```

Graine `42`. Exports : `data/processed/objectif_cmp_*.csv`.
