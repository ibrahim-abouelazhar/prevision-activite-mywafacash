# Correction de l'encodage cyclique — suppression de la dépendance au lot

**Stage PFA Wafacash Maroc — prévision de l'activité MyWafacash multi-produits**

**Objet :** l'audit du feature engineering
(`reports/audit_feature_engineering.md`, §16) avait identifié un défaut latent :
`_cyclique` prenait pour origine du cycle `valeurs.min()`, c'est-à-dire le
**minimum présent dans le lot**. La représentation d'un instant dépendait donc
des autres lignes calculées à côté de lui.

> **Résultat : corrigé.** L'origine de chaque cycle est désormais **déclarée**.
> L'encodage est une fonction pure de la valeur temporelle et de la période.
>
> **Aucune valeur ne change sur les données existantes** : les colonnes
> `creneau_sin`, `creneau_cos`, `jour_semaine_sin`, `jour_semaine_cos` des trois
> fichiers `features_*.parquet` sont reproduites **au bit près** (2 555 978
> lignes). Les modèles entraînés et tous les résultats publiés restent valides.
>
> **35 tests ajoutés**, 1 test d'audit inversé. Suite complète : **1069 passés,
> 1 ignoré** contre 1034 avant — aucune régression.

**Aucun modèle n'a été entraîné. Le jeu de test n'a pas été ouvert.**

---

## 1. Problème initial

```python
def _cyclique(valeurs, periode, prefixe):
    angle = 2 * np.pi * (valeurs - valeurs.min()) / periode   # ← valeurs.min()
```

`valeurs.min()` est une **statistique du lot**. L'origine de l'angle — la valeur
qui reçoit `sin = 0, cos = 1` — était donc déterminée par le contenu des données
transmises, et non par le domaine.

## 2. Pourquoi l'ancienne implémentation dépendait du lot

| Jours présents dans le lot | `min()` | `jour_semaine = 2` reçoit |
|---|---|---|
| 0 … 6 (semaine complète) | 0 | `sin = +0,974928` |
| 2 … 6 | 2 | `sin = 0,000000` |

La même journée recevait deux représentations différentes.

**Pourquoi le défaut était invisible.** À l'entraînement, le panel est construit
en un seul lot complet : les 96 créneaux et les 7 jours de semaine sont tous
présents, `min()` tombe donc sur la vraie origine. Le défaut ne se manifestait
**jamais** en batch.

**Pourquoi il devenait réel au service.** Le contrat de prédiction est
`X(t) → y(t+1)` : on score **un créneau à la fois**. Mesure conduite lors de
l'audit :

| Scénario de scoring | `creneau_sin/cos` faux | `jour_semaine_sin` faux |
|---|---|---|
| **1 seul créneau** (contrat t+1) | **1 / 1** | **1 / 1** |
| 1 journée entière | 0 / 96 | **96 / 96** |
| 1 semaine complète | 0 / 672 | 0 / 672 |

Scorer 18 h 00 seul donnait `creneau_sin = 0` — **l'encodage de minuit** — pour
une ligne de 18 heures. Le modèle recevait une entrée incompatible avec celle vue
à l'entraînement, **sans lever la moindre erreur**.

## 3. Features concernées

Quatre colonnes, produites par les deux seuls appels à `_cyclique` :

| Variable | Cycle | Mailles concernées |
|---|---|---|
| `creneau_sin`, `creneau_cos` | intra-journalier | 15 min, heure |
| `jour_semaine_sin`, `jour_semaine_cos` | hebdomadaire | 15 min, heure, jour |

Poids mesuré à l'audit : **0,44 %** du gain total à 15 minutes. Les variables
ordinales correspondantes (`creneau`, `jour_semaine`) n'étaient, elles, **jamais**
affectées — elles ne passent pas par `_cyclique`.

## 4. Convention cyclique retenue — constatée, non inventée

Le protocole (§3, §8) interdit d'inventer les périodes et les origines. Elles ont
donc été **établies par inspection** de la configuration et des données déjà
construites.

| Cycle | Variable | Domaine | Origine | Période | Source de la convention |
|---|---|---|---|---|---|
| Intra-journalier 15 min | `creneau` | 1 … 96 | **1** | **96** | `config.grille.convention_slot: "1-96"` et `slots_par_jour: 96` |
| Intra-journalier heure | `creneau` | 0 … 23 | **0** | **24** | `heure` est un numéro d'heure ; constaté `min = 0` |
| Hebdomadaire | `jour_semaine` | 0 … 6 | **0** | **7** | `dt.dayofweek`, lundi = 0 |

**Vérification sur les données réelles** — la convention stockée dans
`features_jour.parquet` :

```
jour_semaine=0 → sin=+0,000000     (2π·0/7 = +0,000000)   ✔
jour_semaine=1 → sin=+0,781832     (2π·1/7 = +0,781831)   ✔
jour_semaine=6 → sin=−0,781832     (2π·6/7 = −0,781831)   ✔
```

Conforme à `angle = 2π·(v − 0)/7`. Idem pour `creneau` avec origine 1 à 15 min et
0 à l'heure.

### Une ambiguïté rencontrée, et comment elle a été tranchée

`src/models/run_final.py:844-847` utilise une convention **différente** :

```python
df["creneau_sin"] = np.sin(2 * np.pi * df["creneau"] / 96)   # sans décalage
```

Les deux conventions diffèrent d'une rotation de 2π/96 = 3,75° : le créneau 1 y
reçoit `sin = +0,065403` au lieu de `0`.

**Tranchée par la preuve, pas par préférence.** Ce bloc appartient à un
**générateur de données synthétiques** (il remplit les colonnes voisines avec
`rng.integers`), non au pipeline de production. La convention qui fait foi est
celle des `features_*.parquet` — c'est elle que les modèles entraînés ont vue.
`_cyclique` la conserve donc à l'identique.

> **Point signalé, non corrigé.** Cette divergence dans `run_final.py` sort du
> périmètre de cette tâche (§22 : ne pas modifier le modèle). Elle n'affecte que
> des données de test synthétiques. Elle mérite d'être tranchée séparément.

## 5. Correction effectuée

Un seul fichier de code modifié : `src/features/temporal_features.py`
(**+68 / −7**).

```python
ORIGINE_CRENEAU = {"15min": 1, "heure": 0}
ORIGINE_JOUR_SEMAINE = 0

def _cyclique(valeurs, periode, prefixe, origine):        # ← origine explicite
    angle = 2 * np.pi * (valeurs.astype("float64") - origine) / periode
```

L'origine devient un **paramètre obligatoire** fourni par l'appelant. Aucune
valeur par défaut : un appel qui l'oublierait échouerait immédiatement plutôt que
de retomber silencieusement sur un comportement implicite.

**Vérification structurelle du corps de la fonction :**

```
.min()      présent : False        .std()      présent : False
.max()      présent : False        .median()   présent : False
.mean()     présent : False        quantile    présent : False
```

## 6. Preuve d'indépendance au lot

**La démonstration demandée, pour 18 h 00 (créneau 73) :**

| Contexte de calcul | `creneau_sin` | `creneau_cos` |
|---|---|---|
| Batch complet (7 j × 96 créneaux) | **−1,00000000** | −0,00000000 |
| Batch partiel (après-midi seul) | **−1,00000000** | −0,00000000 |
| **Ligne unique de scoring** | **−1,00000000** | −0,00000000 |
| Valeur théorique `sin(2π·72/96)` | **−1,00000000** | — |

Les trois sont **exactement égales** (comparaison `==` sur float32, pas une
tolérance). Avant correction, la ligne unique donnait `+0,00000000`.

C'est cette égalité que le test `test_scoring_une_seule_ligne_egale_le_train`
vérifie, et il assortit l'égalité d'un contrôle de valeur absolue
(`≈ sin(2π·72/96)`) : sans lui, un encodage constamment nul passerait le test
d'égalité tout en étant faux.

## 7-12. Batterie de tests

`tests/test_encodage_cyclique.py` — **35 tests**.

| § protocole | Classe | Tests | Ce qui est démontré |
|---|---|---|---|
| 5, 7, 18 | `TestIndependanceDuLot` | 12 | complet = partiel pour 00:00, 06:00, 12:00, 18:00, 23:45 ; lots disjoints matin/soir ; ordre mélangé ; **5 sous-ensembles aléatoires** à tolérance **strictement nulle** (`rtol=0, atol=0`) ; cycle hebdomadaire |
| 6, 16 | `TestTrainContreScoring` | 3 | ligne unique = train ; journée entière = train ; maille heure |
| 8, 9 | `TestProprietesMathematiques` | 6 | cercle unité ; bornes [−1, 1] ; continuité 23:45↔00:00 ; origine → angle 0 ; périodicité sur 2 jours et 2 semaines |
| 14, 17 | `TestDependanceUniquementTemporelle` | 4 | changer `y` ou le produit ne change rien ; **isolation par produit** ; contrôle du contrôle : l'encodage suit bien le temps |
| 15 | `TestReproductibilite` | 1 | deux exécutions identiques (`assert_frame_equal`) |
| 10 | `TestNonRegressionValeurs` | 3 | équivalence à l'ancienne convention sur lot complet ; colonnes inchangées ; **autres features inchangées** |
| 19 | `TestCodeSansStatistiqueDuLot` | 3 | absence de `min/max/mean/std` ; origine paramétrée ; origines conformes au domaine |

**Sur le contrôle d'isolation produit (§14)** : un dataset {A, B} et un dataset
{A seul} donnent des encodages identiques pour toutes les lignes de A — vérifié
par égalité exacte.

**Sur le test des autres features (§10)** : comparaison exhaustive du nombre de
lignes, de l'index, de l'ordre, des noms, des **types** et des valeurs de toutes
les colonnes non cycliques.

## 13. Preuve de non-régression sur les données réelles

Le contrôle décisif : la fonction corrigée reproduit-elle les fichiers déjà
construits ?

| Maille | Lignes | `creneau_sin` | `creneau_cos` | `jour_semaine_sin` | `jour_semaine_cos` |
|---|---|---|---|---|---|
| 15 min | 2 020 182 | **bit à bit** | **bit à bit** | **bit à bit** | **bit à bit** |
| heure | 514 656 | **bit à bit** | **bit à bit** | **bit à bit** | **bit à bit** |
| jour | 21 140 | — | — | **bit à bit** | **bit à bit** |

**2 555 978 lignes, aucune différence.** Ce n'est pas une coïncidence : sur un
lot complet, `min()` tombait exactement sur les origines maintenant déclarées.

**Conséquence directe : aucun résultat publié n'est invalidé.** Les
`features_*.parquet` n'ont pas besoin d'être reconstruits, `models/final_15min.txt`
reste cohérent avec ses entrées, et les conclusions des expériences (Optuna,
`delta_*`, ratios) sont intactes.

## 14. Tests de non-régression du pipeline (§11-13)

Les tests existants qui couvrent lags, rolling, anti-fuite, frontières de grille
et isolation produit ont été **rejoués sans modification** :

| Suite | Couvre | Résultat |
|---|---|---|
| `test_features.py` | pipeline de variables complet | ✔ |
| `test_audit_features.py` | `lag_1…lag_1344`, rolling, `moy_meme_creneau_*`, trous de grille, isolation produit, horizon t+1, `y(t)`/`y(t+1)` inchangés | ✔ |
| `test_ablation_ratios.py` | anti-fuite aux 3 mailles | ✔ |
| `test_ablation_dynamique.py` | anti-fuite `delta_*` | ✔ |
| Suite complète | 1069 tests | ✔ |

## 15. Le test d'audit inversé — et pourquoi

Un seul test existant a été modifié :
`test_audit_features.py::TestVariablesTemporelles`.

L'ancien test, `test_encodage_cyclique_depend_du_lot_score`, **verrouillait le
constat du défaut** : il affirmait `creneau_sin == 0.0` pour le créneau 73 scoré
seul. Sa docstring annonçait explicitement la marche à suivre :

> « Ce test VERROUILLE le constat. Il échouera le jour où `_cyclique` prendra une
> origine fixe — et ce sera la preuve que le défaut est corrigé, moment où il
> faudra l'inverser en test de non-régression. »

C'est exactement ce qui s'est produit : il a échoué avec `assert -1.0 == 0.0`.
**Cet échec est la preuve de la correction.** Il a été inversé en
`test_encodage_cyclique_ne_depend_plus_du_lot_score`, qui vérifie désormais que
l'encodage du service égale celui de l'entraînement.

Conformément au §21, le test n'a été ni supprimé ni affaibli : il encodait une
convention devenue incorrecte, et l'analyse est documentée dans sa docstring.

Un ajustement mineur d'un test que je venais d'écrire :
`test_changer_le_timestamp_change_l_encodage` affirmait `nunique() > 50` alors que
le sinus, symétrique, donne exactement **50** valeurs distinctes pour 96 créneaux.
L'assertion a été remplacée par une propriété **plus forte** — le couple
(`sin`, `cos`) est injectif : 96 couples distincts pour 96 créneaux.

## 16. Fichiers modifiés

| Fichier | Nature | Δ |
|---|---|---|
| `src/features/temporal_features.py` | **code corrigé** | +68 / −7 |
| `tests/test_encodage_cyclique.py` | **créé** — 35 tests | +447 |
| `tests/test_audit_features.py` | 1 test inversé (documenté §15) | ~30 lignes |
| `reports/correction_encodage_cyclique.md` | créé — ce rapport | — |
| `reports/audit_feature_engineering.md` | encart « corrigé » au §16 | +5 |

**Non modifiés** : `config/config.yaml`, les features non cycliques, le modèle,
la configuration du modèle, le protocole d'évaluation, les données, les folds,
le split.

> Les autres fichiers que `git diff --stat` fait apparaître
> (`config_loader.py`, `lightgbm_model.py`, `xgboost_model.py`, `conftest.py`,
> `test_ablation.py`, `test_modele.py`) étaient **déjà modifiés avant cette
> session** — ils ne font pas partie de cette correction.

## 17. Nombre de tests avant / après

| | Avant | Après | Δ |
|---|---|---|---|
| Tests passés | 1034 | **1069** | **+35** |
| Ignorés | 1 | 1 | 0 |
| **Échoués** | **0** | **0** | **0** |
| Durée | 8 min 59 s | 8 min 09 s | — |

## 18. Verdict

| Critère (§24) | Statut |
|---|---|
| Encodage déterministe | ✅ |
| Indépendant du contenu du lot | ✅ |
| Fonctionne sur batch complet | ✅ |
| Fonctionne sur sous-ensemble | ✅ |
| Fonctionne sur une seule ligne | ✅ |
| Identique train ↔ scoring pour un même timestamp | ✅ |
| Respecte la période cyclique du projet | ✅ (96 / 24 / 7, constatées) |
| Respecte les bornes mathématiques | ✅ |
| Respecte la périodicité | ✅ |
| Autres features inchangées | ✅ (bit à bit) |
| Lags inchangés | ✅ |
| Rolling inchangées | ✅ |
| Aucune fuite introduite | ✅ |
| Aucune contamination inter-produit | ✅ |
| Tests existants passent | ✅ 1069 / 1069 |
| Jeu de test jamais ouvert | ✅ |
| Aucun modèle entraîné | ✅ |

**Les 17 critères sont satisfaits. La correction est valide.**

Elle supprime un défaut qui aurait produit, en production, des prévisions fondées
sur un encodage horaire faux — sans qu'aucune erreur ne soit levée — tout en
laissant les données et les résultats existants strictement inchangés.

### Point restant ouvert

La convention divergente de `src/models/run_final.py:844-847`
(`2π·creneau/96` sans décalage, générateur synthétique) n'a **pas** été touchée :
elle sort du périmètre de cette tâche. À trancher séparément.
