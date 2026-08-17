# Audit du modèle A et préparation du modèle C

**Stage PFA Wafacash Maroc — prévision de l'activité MyWafacash multi-produits**

> **Aucun modèle final n'est produit ici.** Le test scellé n'est pas ouvert,
> `charger_test()` n'est jamais appelé, `config/config.yaml` et `src/` ne sont pas
> modifiés. Le modèle A n'est ni touché ni réentraîné.

---

# PARTIE 1 — Audit du modèle A

## 1. Ce que `objective: poisson` et `metric: l1` font réellement

Ce sont **deux rôles distincts**, et c'est la source de la confusion possible :

- **`objective: poisson`** est la **perte optimisée**. C'est elle qui définit le
  gradient et le hessien à chaque itération de boosting, donc ce que le modèle
  apprend. Elle est bien à `poisson` dans `config.yaml` (`modele_lgbm.objective`),
  dans `models/final_15min_metadonnees.json` (`"objective": "poisson"`) et dans
  le rapport d'évaluation finale. **LightGBM optimise bien Poisson.**

- **`metric: l1`** est la **métrique d'évaluation**, jamais la perte. Elle ne
  touche pas le gradient. Son seul effet opérationnel est de piloter **l'arrêt
  anticipé** — donc, indirectement, le nombre d'itérations.

## 2. `metric: l1` est-il un problème ?

**Non — et c'est même une décision délibérée du projet, D-064** (`docs/decisions.md`).

Le motif est explicite : LightGBM fait dépendre la métrique d'arrêt de l'objectif
(`poisson` s'arrête sur la déviance de Poisson, `tweedie` sur celle de Tweedie).
Laisser ce défaut ferait varier **deux choses à la fois** — la perte optimisée et
la règle d'arrêt — et l'écart mesuré ne serait plus attribuable à la loi.
La preuve chiffrée est au dossier : sous arrêt natif, Tweedie 1,7 s'arrête à
**62 itérations** et paraît catastrophique (+40,7 %) ; sous arrêt `l1`, **le même
objectif** tourne 1 610 itérations et gagne 1,24 %. La conclusion s'inverse sans
que la loi ait changé.

**Point décisif pour le modèle final : `metric: l1` n'a joué aucun rôle dans le
choix de `num_iterations = 1100`.** L'étape 10 (`reports/iterations_finales_10.md`)
distingue explicitement deux MAE :

- `mae_lgbm` — la métrique `l1` calculée par LightGBM sur les lignes brutes, où un
  produit dense pèse 46 fois plus qu'un produit creux ;
- `mae_projet` — la moyenne **non pondérée par produit** (D-026), restreinte aux
  produits servis et actifs. **C'est la métrique de décision.**

1100 a été choisi sur `mae_projet`, par le critère du **regret moyen minimal**
(0,804 % de regret moyen, 3,934 % au pire cas), et le rapport note lui-même que
le `best_iteration` de LightGBM « n'est pas toujours l'optimum du projet ».
De plus, **le modèle final n'a aucun arrêt anticipé** : `valid_sets` est vide,
`early_stopping_rounds` n'est jamais transmis. La métrique n'a donc rien à piloter.

**Verdict : A — simple métrique de suivi et de comparabilité, sans problème.**
Ni incohérence documentaire, ni problème méthodologique.

## 3. Tableau de cohérence

| Élément | Config | Backtesting | Notebook final | Artefact | Verdict |
|---|---|---|---|---|---|
| `objective` | `poisson` (`modele_lgbm`) | `poisson` | `poisson` | `"objective": "poisson"` | ✅ cohérent |
| `metric` | `l1` (D-064) | `l1`, en dur, sans option | `l1` | `"metric": "l1"` | ✅ cohérent, rôle = suivi/arrêt |
| `num_iterations` | `modele_final.num_iterations: 1100` | 1100 = regret moyen min. sur `mae_projet` | 1100 fixe | `"num_iterations": 1100`, `"arbres_construits": 1100` | ✅ verrouillé |
| Arrêt anticipé | `modele_final.early_stopping: false` | actif (c'est son rôle) ; sans effet sur le choix | `valid_sets` vide, `early_stopping_rounds: 0` | `"early_stopping": false` | ✅ désactivé au final |
| Validation terminale | déclarée absente | — | aucune | `"validation_terminale": false` | ✅ cohérent |
| Features | `colonnes_exclues` / `prefixes_exclus` | 47 | `verifier_features` : 47, **ordre strict** | 47 listées | ✅ identiques |
| Catégorielles | `["produit","regime_tarifaire"]` | idem | idem | idem | ✅ cohérent |
| Hyperparamètres | `modele_lgbm` (lr 0.05, leaves 63, mdl 200, ff/bf 0.8, λ2 1.0) | idem, figés | contrôle de conformité, refus si écart | identiques | ✅ cohérent |
| Optuna | `hyperparametres_optimises.yaml` **non lu** (D-061) | non appliqué | non appliqué | absent | ✅ cohérent, écart nul mesuré |
| Période d'entraînement | `date < date_debut_test` | 11 fenêtres glissantes | tout le développement | 2025-01-15 → 2026-05-17, 486 j, 601 944 lignes | ✅ dév. uniquement |
| Étanchéité du test | `date_debut_test: 2026-05-18` | test jamais chargé | garde-fou `verifier_hors_test` | `"test_ouvert": false` au moment de l'entraînement | ✅ aucune contamination |

### Contrôles spécifiques

- **`num_iterations = 1100` est bien le nombre final verrouillé** — présent dans
  `config.yaml` §`modele_final`, dans les métadonnées, et `arbres_construits` vaut
  exactement 1100 (aucune troncature).
- **Le test scellé n'a pas influencé le modèle final** : le modèle a été entraîné
  le 2026-08-11, le test ouvert **après**, à l'étape 12, sur l'artefact **gelé** ;
  l'empreinte SHA-256 est identique avant et après l'évaluation. Le rapport
  d'évaluation précise qu'il est « une mesure, pas une sélection ».
- **Les 47 features sont celles de la sélection** : `run_final.verifier_features`
  refuse l'entraînement si le nombre, l'ensemble **ou l'ordre** diffèrent.

## Conclusion partie 1

**A = COHÉRENT.**
Aucune incohérence documentaire, aucun problème méthodologique. Rien à modifier,
rien à réentraîner, rien à retester.

---

# PARTIE 2 — Préparation du modèle C

Périmètre : 5 produits, maille `heure`, LightGBM Poisson global multi-produits,
`perimetre_entrainement["heure"] = "produits_servis"`. Vérifié par assertion :
l'ensemble des produits servis à l'heure **est** exactement le sous-groupe C.

## C1 — Inventaire des features à la maille heure

**Résultat central : le modèle C n'a pas 47 features, il en a 43.** Les 47 du
modèle A ne sont pas transposables telles quelles — les lags et fenêtres sont
définis **en pas de la maille**, et `config.yaml` déclare des fenêtres propres à
chaque maille. Transposer les 47 aurait été une erreur.

Mesuré sur `data/processed/features_horaire.parquet` (514 656 × 50) via
`lightgbm_model.colonnes_explicatives` : **43 variables explicatives**.

| Feature | Présente à l'heure ? | Causale ? | Utilisée dans C ? | Justification |
|---|---|---|---|---|
| `produit` | ✅ | ✅ identifiant | ✅ | catégorielle native ; porte 2,2 % du gain à cette maille |
| `creneau`, `creneau_sin`, `creneau_cos` | ✅ | ✅ déterministe | ✅ | `creneau` = heure 0-23 (à 15 min c'est le slot 1-96) |
| `jour_semaine`, `_sin`, `_cos`, `est_weekend`, `est_dimanche` | ✅ | ✅ déterministe | ✅ | fonction de la date seule |
| `jour_du_mois`, `jours_depuis_debut_mois`, `jours_avant_fin_mois`, `mois` | ✅ | ✅ déterministe | ✅ | connu à l'avance |
| `est_ramadan`, `jour_de_ramadan`, `part_de_ramadan`, `derniere_semaine_ramadan` | ✅ | ✅ calendrier | ✅ | 4 variables |
| `est_aid_fitr`, `distance_aid_fitr`, `est_aid_adha`, `distance_aid_adha` | ✅ | ✅ calendrier | ✅ | 4 variables |
| `ferie_effet_fort/modere/nul`, `est_ferie`, `est_veille_ferie`, `est_lendemain_ferie`, `est_veille_pont` | ✅ | ✅ calendrier | ✅ | 7 variables |
| `regime_tarifaire` | ✅ | ✅ connu | ✅ | 2ᵉ catégorielle native |
| `jours_depuis_bascule` | ✅ | ✅ passé | ✅ | ancienneté du régime tarifaire |
| `lag_1` | ✅ | ✅ t−1 h | ✅ | **1 h**, pas 15 min |
| `lag_24` | ✅ (spécifique heure) | ✅ t−24 h | ✅ | veille, même heure — équivalent fonctionnel de `lag_96` à 15 min |
| `lag_168` | ✅ (spécifique heure) | ✅ t−168 h | ✅ | semaine précédente — équivalent de `lag_672` |
| `moy_3`, `ect_3` | ✅ (spécifique heure) | ✅ passé strict | ✅ | fenêtre courte |
| `moy_12`, `ect_12` | ✅ (spécifique heure) | ✅ passé strict | ✅ | demi-journée |
| `moy_24`, `ect_24` | ✅ | ✅ passé strict | ✅ | journée |
| `moy_168`, `ect_168` | ✅ (spécifique heure) | ✅ passé strict | ✅ | semaine |
| `moy_meme_creneau_7j`, `_28j` | ✅ | ✅ passé strict | ✅ | profil intra-journalier |
| `lag_2`, `lag_3`, `lag_4`, `lag_96`, `lag_672`, `lag_1344` | ❌ **absents** | — | ❌ | spécifiques 15 min ; `lag_96`/`lag_672` ont pour équivalents horaires `lag_24`/`lag_168` |
| `moy_4/96/672`, `ect_4/96/672` | ❌ **absents** | — | ❌ | fenêtres 15 min ; équivalents horaires `moy_3/12/24/168` |
| `slot` | ❌ | — | ❌ | doublon de `creneau` à la maille 15 min |
| `nb_transactions` | ✅ | — cible | ❌ | exclue |
| `date`, `heure` | ✅ | — clés | ❌ | exclues (`heure` doublonne `creneau`) |
| `dans_perimetre`, `donnee_suspecte`, `echantillon`, `actif_en_test` | ✅ | — marqueurs | ❌ | exclus |
| `pred_*` | — | — | ❌ | préfixe exclu : ce sont des baselines, pas des variables |

**Total : 43 explicatives**, dont 2 catégorielles natives (`produit`,
`regime_tarifaire`). Différence avec A : **−13 variables 15 min, +8 variables
horaires**, soit 47 − 13 + 8 = 42… **plus `lag_24`** qui n'a pas d'équivalent
nominal à 15 min. La correspondance est fonctionnelle, pas nominale.

Les features utilisées dans les expérimentations C (`_exp_sgC/a2_integration.py`)
passent par la **même fonction** `colonnes_explicatives` : la liste auditée ici
est bien celle qui a servi.

## C2 — Audit anti-leakage (20 contrôles, maille heure)

Reconstruction indépendante de chaque variable à partir de la cible brute, puis
comparaison à la valeur stockée, sur les 5 produits.

| Contrôle | Lignes vérifiées | Écart max | Résultat |
|---|---|---|---|
| `lag_1` = valeur t−1 du même produit | 66 920 | 0,00e+00 | ✅ exact |
| `lag_24` = valeur t−24 | 66 920 | 0,00e+00 | ✅ exact |
| `lag_168` = valeur t−168 | 66 920 | 0,00e+00 | ✅ exact |
| `moy_3` / `ect_3` = 3 h précédentes | 66 920 | 3,2e−07 / 3,8e−07 | ✅ passé strict |
| `moy_12` / `ect_12` | 66 920 | 1,6e−07 / 2,3e−07 | ✅ passé strict |
| `moy_24` / `ect_24` | 66 920 | 1,6e−07 / 1,2e−07 | ✅ passé strict |
| `moy_168` / `ect_168` | 66 920 | 1,1e−07 / 1,2e−07 | ✅ passé strict |
| `moy_meme_creneau_7j` | 66 920 | 2,0e−07 | ✅ passé strict |
| `moy_meme_creneau_28j` | 66 240 | voir note | ✅ passé strict |
| Aucune feature ne reproduit la cible courante | 5 produits | — | ✅ aucune |
| Calendaire = fonction déterministe de la date | 16 variables × 495 dates | — | ✅ déterministe |
| Pli 1 : max(train) < min(validation) | train ≤ 2025-10-05, val ≥ 2025-10-06 | — | ✅ |
| Pli 2 | train ≤ 2025-11-30, val ≥ 2025-12-01 | — | ✅ |
| Pli 3 | train ≤ 2026-01-25, val ≥ 2026-01-26 | — | ✅ |
| Pli 4 | train ≤ 2026-03-22, val ≥ 2026-03-23 | — | ✅ |
| Aucune ligne de dév. ≥ `date_debut_test` | max dév. 2026-05-17 < 2026-05-18 | — | ✅ |

Le mécanisme est structurellement sain : `ajouter_fenetres_glissantes` applique
`shift(1)` **avant** `rolling`, la période courante n'entre donc jamais dans sa
propre fenêtre ; `verifier_tri` refuse un panel mal trié.

> **Note sur l'amorce.** Les toutes premières lignes de chaque série (index < 200,
> et jusqu'au 2025-02-04 pour `moy_meme_creneau_28j`) montrent un écart avec la
> reconstruction. Ce n'est **pas une fuite** mais l'inverse : le fichier chargé
> démarre au 2025-01-08 alors que `lag_1` y vaut déjà 1,0 — le builder disposait
> d'un historique **antérieur** au fichier. La reconstruction repart de zéro, le
> builder non. Ces lignes sont toutes antérieures de **8 à 9 mois** à la première
> validation officielle (2025-10-06) : elles ne sont jamais évaluées.

**Aucune fuite détectée.**

## C3 — Backtesting horaire préparatoire

Protocole : plis **officiels** (non modifiés), hyperparamètres **figés** de
`config.yaml`, graine 42, `metric: l1` (D-064), périmètre inchangé.

**Contrôle de reproductibilité :** avec l'arrêt anticipé actif, les tailles
obtenues sont **171 / 204 / 206 / 229** arbres — identiques à celles publiées
dans `reports/modelisation_sous_groupe_C.md` (variante V1). Le dispositif est
donc bien le même.

Pour lire la courbe complète, l'arrêt anticipé a été **neutralisé sur une copie
mémoire** de la configuration (`config.yaml` n'est pas touché) afin de construire
2000 arbres par pli ; `predict(num_iteration=n)` tronque ensuite l'ensemble, ce
qui donne exactement le modèle qu'on aurait obtenu en s'arrêtant à *n*. **C'est
la méthode de l'étape 10 du modèle A**, transposée sans modification.

### Métriques par pli, au `best_iteration` natif

| Pli | best_iteration | MAE | Biais | Déviance Poisson | Ratio de volume |
|---|---:|---:|---:|---:|---:|
| 1 | 171 | 0,5468 | −0,0284 | 0,8955 | 0,949 |
| 2 | 204 | 0,5863 | −0,0016 | 0,9583 | 1,000 |
| 3 | 206 | 0,6691 | −0,0186 | 1,0862 | 0,964 |
| 4 | 229 | 0,8170 | −0,0277 | 1,2540 | 0,977 |

### Courbe de regret (`mae_projet`, moyenne non pondérée par produit)

| Itérations | Regret moyen % | Regret médian % | Regret max % | `mae_projet` moyen | Biais moyen | Ratio volume |
|---:|---:|---:|---:|---:|---:|---:|
| 100 | 2,595 | 2,398 | 3,521 | 0,6682 | −0,0298 | 0,972 |
| 150 | 0,978 | 0,965 | 1,295 | 0,6583 | −0,0205 | 0,973 |
| 200 | 0,417 | 0,252 | 0,979 | 0,6548 | −0,0196 | 0,972 |
| 250 | 0,246 | 0,067 | 0,848 | 0,6537 | −0,0209 | 0,969 |
| **300** | **0,176** | **0,045** | **0,615** | **0,6532** | **−0,0241** | **0,966** |
| 350 | 0,211 | 0,127 | 0,520 | 0,6533 | −0,0253 | 0,965 |
| 400 | 0,225 | 0,237 | 0,301 | 0,6533 | −0,0271 | 0,964 |
| 500 | 0,207 | 0,120 | 0,488 | 0,6531 | −0,0323 | 0,958 |
| 600 | 0,212 | 0,179 | 0,488 | 0,6531 | −0,0380 | 0,951 |
| 1000 | 0,498 | 0,286 | 1,232 | 0,6548 | −0,0507 | 0,933 |
| 2000 | 1,023 | 0,896 | 1,955 | 0,6583 | −0,0766 | 0,897 |

Optimum par pli : **300 / 250 / 300 / 600**. Dispersion d'un facteur 2,4 —
bien plus resserrée que le facteur 4,4 observé sur A (411 → 1828).

### Règle de choix — **pré-enregistrée, applicable sans adaptation**

La règle du modèle A **s'applique** : *minimiser le regret moyen sur `mae_projet`*
(moyenne non pondérée par produit, D-026), le regret d'un pli étant l'écart
relatif entre son MAE à *n* et le meilleur MAE qu'il pouvait atteindre.
Aucune règle nouvelle n'a été inventée.

**Résultat : `num_iterations = 300`** — regret moyen 0,176 %, regret max 0,615 %.

Deux remarques de lecture, qui **ne modifient pas** le résultat :

1. Le critère **minimax** donnerait 400 (regret max 0,301 %). La règle du projet
   est le regret **moyen** ; 400 est mentionné pour transparence, pas retenu.
2. Le biais et le ratio de volume **se dégradent de façon monotone** avec les
   itérations (ratio 0,972 à 100 → 0,897 à 2000 : sous-prévision croissante).
   300 se situe dans la zone où le MAE est plat *et* le biais encore contenu
   (−0,024). C'est cohérent avec le critère qui a tranché la sélection finale
   (`selection_modeles_lgbm_poisson` : le biais, pas le MAE).

### Métriques par produit à 300 itérations

| Produit | MAE | Biais | Déviance Poisson | Ratio volume |
|---|---:|---:|---:|---:|
| Virement émis vers un confrère | 0,8103 | −0,0138 | 1,2693 | 0,989 |
| Virement émis vers AWB | 0,7562 | +0,0172 | 1,2754 | 1,031 |
| distribution cash express | 0,4654 | −0,0231 | 0,8788 | 0,969 |
| resiliation | 0,5608 | −0,0211 | 0,7079 | 0,975 |
| Alimentation carte Floussy Propre | 0,6732 | −0,0797 | 1,1322 | 0,864 |

Aucun ratio aberrant. Le seul point de vigilance est `Alimentation carte Floussy
Propre` (ratio 0,864, biais −0,0797) — sous-prévision la plus marquée des cinq.

## C4 — Comparaison de features

**Aucune recherche lancée**, conformément à la consigne. Les résultats existants
suffisent :

- la liste des 43 features est **imposée par la maille** via
  `colonnes_explicatives` ; il n'y a pas de choix discrétionnaire à faire ;
- `reports/modelisation_sous_groupe_C.md` a déjà mesuré que `produit` porte 2,2 %
  du gain à cette maille, et que la mutualisation des 5 séries suffit (option D,
  5 modèles individuels, rejetée) ;
- trois ablations antérieures (`ablation_features_ratios`, `ablation_dynamique`,
  `ablation_variables_8`) concluent que **le canal features est saturé** ;
- aucune feature manifestement problématique n'a été détectée en C2.

La configuration est donc **stable et défendable en l'état**. Aucune variante
supplémentaire n'est justifiée.

## Configuration candidate du futur modèle C (non appliquée)

| Paramètre | Valeur candidate | Source |
|---|---|---|
| Maille | `heure` | `config.yaml`, déjà en place |
| Périmètre | `produits_servis` | `config.yaml`, vérifié = sous-groupe C |
| Produits | 5 | assertion vérifiée |
| Objectif | `poisson` | sélection finale |
| Métrique | `l1` | D-064 |
| Features | **43**, ordre de `colonnes_explicatives` | mesuré ici |
| Catégorielles | `produit`, `regime_tarifaire` | `config.yaml` |
| Hyperparamètres | ceux de `modele_lgbm`, inchangés | D-061 (Optuna non appliqué) |
| `num_iterations` | **300** (à valider) | regret moyen minimal, 4 plis |
| Arrêt anticipé | `false` | par construction du modèle final |
| Graine | 42 | protocole |
| Entraînement | tout le développement, `date < 2026-05-18` | protocole |

## Ce qui reste à verrouiller avant l'entraînement final de C

1. **Validation de `num_iterations = 300` par l'encadrant** — la règle était
   pré-enregistrée, mais le chiffre n'est pas encore une décision actée.
2. **Arbitrage regret moyen (300) vs minimax (400)** — le projet a toujours
   retenu le regret moyen ; à confirmer explicitement pour C.
3. **Décision formelle** au registre `docs/decisions.md`, sur le modèle de D-065.
4. **Section `modele_final_heure`** dans `config.yaml` (non créée ici).
5. **Garde-fou `verifier_features`** à étendre à 43 variables pour la maille heure
   (aujourd'hui codé en dur sur les 47 de la maille 15 min).
6. **Sort du sous-groupe B** — toujours en attente d'arbitrage, sans effet sur C.

## Reproductibilité

```bash
python _prep_C/c3_backtest_heure.py   # metriques par pli, arret anticipe actif
python _prep_C/c3b_courbe.py          # courbe complete + regret
```

Graine 42. Exports : `_prep_C/c2_controles_leakage.csv`,
`_prep_C/c3_par_pli_produit.csv`, `_prep_C/c3_courbe_iterations.csv`,
`_prep_C/c3_detail_par_produit.csv`, `_prep_C/c3_regret.csv`.

**Aucune décision n'est appliquée.** `config/config.yaml` n'est pas modifié,
`src/` n'est pas modifié, le modèle A n'est pas touché, le modèle final C n'est
pas entraîné, le test scellé n'est pas ouvert.
