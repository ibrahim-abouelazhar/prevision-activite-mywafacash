# Audit de gel final

> **Étape de conformité uniquement.** Aucun modèle n'a été entraîné, aucune
> feature modifiée, aucun hyperparamètre touché, aucune ligne du test scellé
> chargée, aucune métrique de test calculée. L'audit ne corrige rien : il
> constate.

**Date** : 2026-08-15
**Périmètre** : modèles finaux A (15 min, déjà évalué) et C (heure, test non ouvert)
**Outil** : `src/models/audit_final_freeze.py` — 82 contrôles, 0 anomalie
**Tests** : `tests/test_final_freeze_audit.py` — 23 passés

---

## 1. Objectif

Répondre à une seule question :

> Les modèles et leur configuration sont-ils suffisamment figés et traçables
> pour autoriser l'ouverture du test final du modèle C ?

Le verdict est binaire : **GO** ou **NO-GO**. Aucune décision de modélisation
n'est prise ici, et l'ouverture du test n'a pas lieu dans cette étape.

---

## 2. État du modèle A

Modèle **déjà entraîné, gelé et évalué** sur le test scellé. Il n'a été ni
réentraîné, ni réévalué, ni modifié. Il est audité pour une seule raison :
constater qu'il n'a pas bougé depuis son évaluation.

| Élément | Valeur constatée |
|---|---|
| Artefact | `models/final_15min.txt` (7 846 736 octets, 2026-08-11 10:44) |
| Métadonnées | `models/final_15min_metadonnees.json` |
| Maille | `15min` |
| Produits | 13 |
| Features | 47, ordre figé |
| `objective` | `poisson` (confirmé dans le booster) |
| Arbres | **1100** (relus dans l'artefact) |
| Arrêt anticipé | `false` |
| Graine | 42 |
| Entraînement | 2025-01-15 → 2026-05-17 (601 944 lignes) |
| Décision | D-065 |
| Rapport d'évaluation | `reports/evaluation_finale_15min.md` |

## 3. État du modèle C

Modèle **gelé, test non ouvert**. C'est l'objet de l'audit.

| Élément | Valeur constatée |
|---|---|
| Artefact | `models/final_heure.txt` (2 099 312 octets, 2026-08-15 19:06) |
| Métadonnées | `models/final_heure_metadonnees.json` |
| Maille | `heure` |
| Produits | 5 (déduits de `maille_prevision`, non écrits en dur) |
| Features | 43, ordre figé |
| `objective` | `poisson` (confirmé dans le booster) |
| `num_iterations` | 300 |
| Arbres | **300** (relus dans l'artefact) |
| Arrêt anticipé | `false` |
| Validation terminale | `false` |
| Graine | 42 |
| Entraînement | 2025-01-08 → 2026-05-17 (59 400 lignes, 495 jours) |
| `test_ouvert` | `false` |
| Décision | D-067 |
| Rapport d'entraînement | `reports/entrainement_final_heure.md` |

Les 5 produits : `Alimentation carte Floussy Propre`, `Virement émis vers AWB`,
`Virement émis vers un confrère`, `distribution cash express`, `resiliation`.
Ils **coïncident exactement** avec ceux que `maille_prevision.par_produit` sert
à l'heure — vérifié, et non supposé.

---

## 4. Vérification SHA-256

| Modèle | Fichier | SHA-256 actuel | SHA-256 enregistré | Identique ? |
|---|---|---|---|---|
| A | `models/final_15min.txt` | `0f464c8e45fc419b3cd621bff5ecdfeea2906590418929d03e9cc1f7262bced6` | `0f464c8e45fc419b3cd621bff5ecdfee…` (tronqué, `reports/evaluation_finale_15min.md` §1) | ✅ oui (sur le préfixe publié) |
| C | `models/final_heure.txt` | `a509187c18af12e3be8241670dd83558b6f40fb5381bbc0889be685f1a396716` | `a509187c18af12e3be8241670dd83558b6f40fb5381bbc0889be685f1a396716` (métadonnées, champ `artefact.sha256`) | ✅ oui (64/64 caractères) |

**Modèle C** : le condensat est enregistré *en entier* dans ses métadonnées et
correspond au bit près. C'est la preuve de gel la plus forte du dossier.

**Modèle A** : ses métadonnées ne portent **pas** de champ `artefact.sha256` —
ce bloc n'a été introduit qu'avec le pipeline de C. Le condensat existe malgré
tout, publié tronqué à 32 caractères dans son rapport d'évaluation, et les 32
caractères publiés correspondent. La vérification est donc **partielle mais
concordante** : elle porte sur 128 bits, ce qui reste hors de portée d'une
collision accidentelle.

> **Observation, non bloquante** : l'asymétrie de traçabilité entre A et C est
> réelle et mérite d'être connue de l'encadrant. Elle n'affecte pas la décision
> d'ouvrir le test de C, et A n'est pas rejugé ici. Aucune correction n'a été
> appliquée.

---

## 5. Vérification des features

| Modèle | Nb features | Ordre enregistré | Ordre pipeline | Identique |
|---|---:|---|---|---|
| A | 47 | métadonnées | booster relu + `FEATURES_ATTENDUES` de `run_final.py` | ✅ oui |
| C | 43 | métadonnées | booster relu + `FEATURES_ATTENDUES_HEURE` de `run_final_heure.py` | ✅ oui |

Contrôles effectués :

- effectif **exactement 43** pour C et **47** pour A — confirmé par trois sources
  indépendantes : métadonnées, `booster.num_feature()`, constante du module ;
- **ordre** : `booster.feature_name()` comparé position par position à
  `metadonnees["features"]` → identique pour les deux modèles ;
- aucun doublon (43 noms uniques sur 43, 47 sur 47) ;
- aucune feature supplémentaire, aucune feature disparue.

L'ordre n'est pas un détail de forme. Les deux modèles partagent 30 noms sur
leurs 30 premières positions mais **pas** leur ordre : `creneau` est en 2ᵉ
position à l'heure et en 4ᵉ à 15 minutes. LightGBM stocke ses variables par
position ; un jeu horaire servi dans l'ordre 15 minutes prédirait faux **sans
lever la moindre erreur**. Ce contrôle est donc le plus silencieusement critique
de l'audit, et il passe.

---

## 6. Vérification des hyperparamètres

| Paramètre | Configuration (`modele_lgbm`) | Métadonnées A | Métadonnées C | Cohérent ? |
|---|---|---|---|---|
| `objective` | `poisson` | `poisson` | `poisson` | ✅ |
| `metric` | `l1` (D-064) | `l1` | `l1` | ✅ |
| `learning_rate` | 0.05 | 0.05 | 0.05 | ✅ |
| `num_leaves` | 63 | 63 | 63 | ✅ |
| `min_data_in_leaf` | 200 | 200 | 200 | ✅ |
| `feature_fraction` | 0.8 | 0.8 | 0.8 | ✅ |
| `bagging_fraction` | 0.8 | 0.8 | 0.8 | ✅ |
| `bagging_freq` | 1 | 1 | 1 | ✅ |
| `lambda_l2` | 1.0 | 1.0 | 1.0 | ✅ |
| `seed` | 42 | 42 | 42 | ✅ |
| `verbosity` | −1 | −1 | −1 | ✅ |

`max_depth`, `reg_alpha` / `lambda_l1` et `colsample_bytree` **ne sont pas
utilisés** : le projet emploie l'API native LightGBM (`feature_fraction`,
`lambda_l2`), sans alias scikit-learn. Aucun paramètre absent n'a été inventé
pour compléter le tableau.

### Confirmation explicite demandée pour C

| Exigence | Constaté | Source |
|---|---|---|
| `objective = poisson` | ✅ | métadonnées + `booster.dump_model()["objective"]` |
| `num_iterations = 300` | ✅ | `config.yaml`, module, métadonnées |
| early stopping = OFF | ✅ | `early_stopping: false` + **aucun** résidu `early_stopping_round(s)` / `n_iter_no_change` dans les paramètres |
| `seed = 42` | ✅ | `modele_lgbm.seed`, métadonnées, `reproductibilite.seed` |

### Cohérence déclarative (D-067)

`config.yaml` §`modele_final_heure` et les constantes de `run_final_heure.py`
disent la même chose sur les 7 clés confrontées (`maille`, `num_iterations`,
`early_stopping`, `objective`, `metric`, `n_produits_attendus`,
`n_features_attendues`). Le module refuse de s'exécuter si elles divergent —
`verifier_coherence_declarative` lève, il ne réconcilie pas.

`config/hyperparametres_optimises.yaml` **n'est pas lu** par le pipeline final
(D-061 : les valeurs Optuna ont été retenues au dossier mais non appliquées,
+0,49 % à l'heure, sous la dispersion inter-plis).

---

## 7. Vérification du nombre d'arbres

Contrôle **indépendant des métadonnées** : l'artefact LightGBM a été rouvert et
interrogé directement.

| Modèle | `booster.num_trees()` | Métadonnées `arbres_construits` | `num_iterations` attendu | Cohérent ? |
|---|---:|---:|---:|---|
| A | **1100** | 1100 | 1100 | ✅ |
| C | **300** | 300 | 300 | ✅ |

Aucune troncature, aucun arrêt anticipé résiduel. Pour C, le pipeline pose déjà
un garde-fou à l'entraînement (`RuntimeError` si `num_trees() != iterations`) ;
l'audit le reconstate a posteriori sur le fichier livré.

---

## 8. Vérification des dates

| Contrôle | Constaté | Verdict |
|---|---|---|
| C — `date_min` | 2025-01-08 | ✅ conforme |
| C — `date_max` | 2026-05-17 | ✅ conforme |
| C — nb jours / lignes | 495 j / 59 400 lignes | ✅ conforme |
| `decoupage.date_debut_test` (`config.yaml`) | 2026-05-18 | ✅ conforme |
| **`max(train) < min(test)`** | 2026-05-17 < 2026-05-18 | ✅ **strict**, écart 1 jour |
| A — `date_max` | 2026-05-17 < 2026-05-18 | ✅ strict |
| Frontière déclarée dans les métadonnées == `config.yaml` | 2026-05-18 des deux côtés (A et C) | ✅ |

**Méthode** : la vérification porte sur les **dates déclarées** dans les
métadonnées et sur la frontière lue dans `config.yaml`. `charger_test()` n'a pas
été appelé, aucun fichier de test n'a été ouvert, aucune observation de test
n'a été lue, et aucune statistique n'a été calculée sur le test.

---

## 9. Vérification de l'absence d'accès au test

Contrôle **statique** sur `src/models/run_final_heure.py`, par analyse du code
hors commentaires et docstrings.

| Motif recherché | Présent dans le code ? |
|---|---|
| `charger_test(` | ❌ absent |
| `je_confirme_evaluation_finale` | ❌ absent |
| `echantillon == 'test'` / `"test"` | ❌ absent |

Le pipeline mentionne `charger_test` **uniquement dans sa documentation**, pour
affirmer qu'il ne l'appelle pas — la distinction entre la chaîne citée et
l'appel réel est faite par analyse syntaxique, pas par recherche de texte.

Défenses en profondeur constatées dans le chemin d'entraînement de C :

1. `decouper_developpement` filtre sur `date < date_debut_test` ;
2. `verifier_hors_test` est appelé **quatre fois** — sur la fixture, le jeu de
   développement, la préparation et l'entraînement — et lève `PermissionError`
   dès qu'une ligne atteint la frontière ;
3. le contrôle porte sur le **maximum des dates réellement présentes**, pas sur
   les bornes théoriques du découpage : une erreur de filtrage ne serait pas
   masquée par les dates déclarées ;
4. `charger_test` exige de toute façon `je_confirme_evaluation_finale=True` et
   journalise chaque appel avec son motif.

La métadonnée `"test_ouvert": false` est présente et cohérente, mais elle n'a
**pas** été traitée comme une preuve à elle seule — elle est corroborée par le
contrôle statique ci-dessus et par l'absence de tout rapport d'évaluation de C
(§13).

---

## 10. Vérification des métadonnées

Chaque champ confronté à l'artefact réel ou à la configuration :

| Champ | A | C | Verdict |
|---|---|---|---|
| Nom / modèle | (implicite) | `"modele": "C"` | ✅ |
| Maille | `15min` | `heure` | ✅ |
| Produits | 13 | **5** | ✅ |
| Liste produits == `maille_prevision` | — | identique | ✅ |
| Nb features | 47 | **43** | ✅ |
| Liste features == booster | identique | identique | ✅ |
| `objective` | `poisson` | **`poisson`** | ✅ |
| Hyperparamètres | conformes | conformes | ✅ |
| Graine | 42 | **42** | ✅ |
| Arbres | 1100 | **300** | ✅ |
| Dates | 2025-01-15 → 2026-05-17 | **2025-01-08 → 2026-05-17** | ✅ |
| SHA-256 | tronqué en rapport | complet en métadonnées | ⚠️ voir §4 |
| Statut test | `false` | **`false`** | ✅ |
| Catégorielles | `produit`, `regime_tarifaire` | `produit`, `regime_tarifaire` | ✅ |

Aucune incohérence entre ce que les métadonnées déclarent et ce que l'artefact
contient.

---

## 11. Vérification Git

### Modifications pertinentes

**Aucune modification non expliquée touchant le modèle final C.**

| Fichier | Nature | Statut |
|---|---|---|
| `config/config.yaml` | ajout de la section `modele_final_heure` (D-067) | ✅ attendu — c'est la configuration qui a produit C |
| `docs/decisions.md` | ajout de D-059 → D-067 | ✅ attendu — journal des décisions de l'étape |
| `src/config_loader.py` | ajout de `parametres_modele_final_heure`, `maille_du_produit` | ✅ attendu — lecture de la nouvelle section |
| `src/models/lightgbm_model.py` | `perimetre_de_la_maille`, colonnes explicatives par maille | ✅ attendu — support de la maille heure |
| `models/final_heure.txt` + métadonnées | **non suivis** (nouveaux) | ✅ attendu — artefacts de C |
| `src/models/run_final_heure.py` | **non suivi** (nouveau) | ✅ attendu — pipeline de C |

Ces modifications sont **en amont** du gel : elles ont produit l'artefact, elles
ne l'ont pas altéré après coup. La chronologie des horodatages le confirme
(§13).

`src/models/run_final.py` (pipeline de A) et `models/final_15min.txt`
**ne sont pas modifiés** — le modèle A déjà évalué est intact.

### Modifications antérieures / hors périmètre

Sans effet sur les modèles finaux, conservées telles quelles :

- `notebooks/04a`, `04b`, `04c` — notebooks d'EDA des étapes 4.x ;
- `src/features/temporal_features.py`, `src/models/xgboost_model.py` —
  travaux d'étapes antérieures ;
- `tests/conftest.py`, `tests/test_ablation.py`, `tests/test_modele.py` —
  évolutions de la base de tests ;
- répertoires de travail non suivis : `_exp_batch*/`, `_exp_sgC/`, `_prep_C/`,
  `lightning_logs/`, `reports/_*.log` — journaux et scripts d'expérimentation ;
- notebooks et scripts `build_*.py` des étapes d'expérimentation.

**Rien n'a été nettoyé, supprimé ou committé** par cet audit.

---

## 12. Vérification des décisions

| Décision | Objet | Statut |
|---|---|---|
| **D-067** | Configuration du modèle final horaire (modèle C) | ✅ présente, **arrêtée**, datée 2026-08-15 |
| D-065 | Configuration du modèle final 15 minutes (modèle A) | ✅ présente |
| D-064 | Métrique d'arrêt commune `l1` | ✅ présente |
| D-061 | Hyperparamètres Optuna retenus mais **non appliqués** | ✅ présente |
| D-059 | Périmètre `produits_servis` aux deux mailles | ✅ présente |
| D-026 | `mae_projet`, moyenne non pondérée par produit | ✅ référencée par D-067 |

D-067 documente explicitement : la maille heure, `objective: poisson`, les
**300 itérations** et la règle qui les a produites, l'absence d'arrêt anticipé
et de validation terminale, les **43 features** *noms et ordre figés*, les
catégorielles natives, la graine 42, et les 5 produits.

Le choix de **300** est justifié par la règle **pré-enregistrée du modèle A** —
regret moyen minimal sur `mae_projet`, mesuré sur les 4 plis officiels non
modifiés (regret moyen 0,176 %, regret max 0,615 %). Aucune règle nouvelle n'a
été inventée pour C, et le chiffre n'a pas été ajusté après observation d'un
résultat de test. Aucune décision historique n'a été modifiée par cet audit.

---

## 13. Chronologie du gel

Horodatages constatés sur le système de fichiers :

| Étape | Artefact | Horodatage |
|---|---|---|
| 1. Configuration | `config/config.yaml` | 2026-08-15 18:57 |
| 2. Code du pipeline | `src/models/run_final_heure.py` | 2026-08-15 19:00 |
| 3. Décision | `docs/decisions.md` (D-067) | 2026-08-15 19:04 |
| 4. **Entraînement + gel** | `models/final_heure.txt` (+ métadonnées, SHA-256) | 2026-08-15 19:06 |
| 5. **Audit de gel** | ce rapport | 2026-08-15 |
| 6. Ouverture du test | — | **non effectuée** |
| 7. Évaluation | — | **non effectuée** |

La chronologie observée est donc :

```
backtesting → choix modèle → choix hyperparamètres → entraînement final C
→ gel (SHA-256) → audit de gel → [ouverture test] → [évaluation]
```

et **non** le schéma proscrit `entraînement → test → modification → nouveau test`.

Preuves que le test n'a jamais été ouvert pour C :

- **aucun** fichier `reports/evaluation_finale_heure*.md` n'existe, alors que
  l'équivalent pour A (`evaluation_finale_15min.md`) existe bien — le projet
  produit systématiquement ce rapport à l'évaluation ;
- le SHA-256 a été calculé **au moment de l'écriture** de l'artefact, avant
  toute évaluation, et il est inchangé ;
- `test_ouvert: false` dans les métadonnées ;
- aucun appel d'ouverture du test dans le pipeline (§9).

Le modèle C a donc été **gelé avant** toute exposition au test, et aucune
sélection post-test n'est possible.

---

## 14. Anomalies éventuelles

**Aucune anomalie bloquante.**

Une observation non bloquante, signalée sans correction :

> **O-1 — Traçabilité SHA-256 asymétrique entre A et C.**
> Les métadonnées du modèle A ne contiennent pas de champ `artefact.sha256` ;
> son condensat n'existe que **tronqué à 32 caractères** dans
> `reports/evaluation_finale_15min.md`. Le préfixe publié correspond au fichier
> actuel, la vérification est donc concordante sur 128 bits.
> **Pourquoi ce n'est pas bloquant** : le modèle A est déjà évalué et hors du
> périmètre de cette décision ; la question posée porte sur l'ouverture du test
> de **C**, dont le condensat est enregistré en entier et vérifié au bit près.
> **Aucune correction n'a été appliquée** — compléter rétroactivement les
> métadonnées de A reviendrait à écrire aujourd'hui un condensat dans un fichier
> censé dater de son gel, ce qui affaiblirait la preuve au lieu de la renforcer.
> Décision laissée à l'encadrant.

---

## 15. Verdict GO / NO-GO

Conditions requises et leur état :

| Condition | État |
|---|---|
| Hashes cohérents | ✅ C exact (64/64) ; A concordant sur le préfixe publié |
| Features cohérentes (43 / 47, noms **et** ordre) | ✅ |
| Hyperparamètres cohérents | ✅ |
| Nombre d'arbres cohérent (300 / 1100, relu dans l'artefact) | ✅ |
| Dates cohérentes, `max(train) < min(test)` | ✅ |
| Test jamais ouvert | ✅ |
| Artefacts présents | ✅ |
| Métadonnées cohérentes | ✅ |
| Aucune modification pertinente non expliquée | ✅ |
| Aucune feature écartée réintroduite | ✅ |
| Décisions documentées (D-067 arrêtée) | ✅ |
| Gel antérieur à toute exposition au test | ✅ |

**Contrôle automatisé** : `python -m src.models.audit_final_freeze` →
**82 contrôles, 0 anomalie**.
**Tests** : `tests/test_final_freeze_audit.py` → **23 passés**, dont 6 tests
d'injection d'anomalie qui vérifient que l'audit bascule bien en NO-GO
(condensat faux, arbres faux, ordre permuté, date dans le test, `test_ouvert`
à `true`, hyperparamètre modifié).
**Suite complète** : `pytest tests/` → **1290 passés, 2 ignorés**, aucune
régression.

---

# VERDICT

### GO

> **GO — le modèle C est prêt pour l'évaluation finale.**

Le test scellé **n'est pas ouvert par cet audit**. L'évaluation du modèle C sur
la période 2026-05-18 → 2026-07-27 fera l'objet d'une **étape séparée**, afin
que l'audit de gel reste indépendant de l'évaluation.

Contrôle de non-régression à effectuer **après** l'évaluation : le SHA-256 de
`models/final_heure.txt` devra toujours valoir

```
a509187c18af12e3be8241670dd83558b6f40fb5381bbc0889be685f1a396716
```

Aucune métrique de test ne figure dans ce rapport.
