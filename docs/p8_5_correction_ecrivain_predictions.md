# P8-5-CORRECTION — Correction du dernier maillon SQL et validation bout-en-bout

**Date d'exécution** : 2026-08-23
**Périmètre** : correction d'**un seul défaut de syntaxe T-SQL** dans
`src/data/ecrivain_predictions.py`, puis revalidation complète sur SQL Server local réel.
**Verdict** : **16 / 16 critères P8-5 validés.** La chaîne
`ResultatPrevision → EcrivainPredictions → SQL Server → monitoring_predictions`
fonctionne réellement.
**Aucun composant scientifique n'a été modifié** (modèles, features, inférence, routage,
anomalies, calendrier, artefacts) — vérifié par SHA-256 avant / après.

---

## 1. Cause du défaut

L'anomalie A-1 du rapport P8-5. La branche `WHEN MATCHED` du `MERGE` comparait deux
*prédicats* avec `<>` :

```sql
(cible.prediction IS NULL) <> (source.prediction IS NULL)
(cible.message    IS NULL) <> (source.message    IS NULL)
```

T-SQL **n'a pas de booléen de première classe**. `x IS NULL` y est un *prédicat*,
utilisable dans un `WHERE`, un `CASE` ou un `WHEN`, mais ce n'est **pas une expression
comparable** par un opérateur relationnel. La construction est légale en PostgreSQL et en
Python ; SQL Server la refuse **à la préparation**, donc avant toute exécution :

```
pyodbc.ProgrammingError: ('42000', "[Microsoft][ODBC Driver 18 for SQL Server]
[SQL Server]Incorrect syntax near '<'. (102);
Statement(s) could not be prepared. (8180)")
```

Portée : la requête étant rejetée au *parse*, **toute** écriture dans
`monitoring_predictions` échouait, quel que soit le contenu de la ligne. Le dernier
maillon était totalement inopérant.

Reproduction isolée sur l'instance locale (SQL Server 2025, 17.0.1000.7) :

```
ECHEC : SELECT 1 WHERE (1 IS NULL) <> (2 IS NULL)
        -> Incorrect syntax near '<'. (102)
OK    : SELECT 1 WHERE CASE WHEN 1 IS NULL THEN 1 ELSE 0 END
                    <> CASE WHEN 2 IS NULL THEN 1 ELSE 0 END
```

### Le défaut est-il le seul ?

Vérifié, et **c'est ce qui autorisait la correction minimale**. Le `MERGE` entier a été
soumis au parseur de SQL Server via `SET PARSEONLY ON`, les `?` remplacés par des
littéraux typés (le driver ODBC refuse `PARSEONLY` en présence de marqueurs, et
`sp_describe_undeclared_parameters` n'accepte pas `?` dans le `VALUES` d'un `USING`) :

| Version du `MERGE` | Parse SQL Server |
|---|---|
| avant correction | ❌ `Incorrect syntax near '<'` |
| après correction des **deux** expressions | ✅ **PARSE OK (statement entier)** |

Le statement complet devenant valide dès que ces deux expressions sont corrigées,
**aucune autre expression du `MERGE` n'est syntaxiquement invalide**. Rien d'autre n'a
été touché.

## 2. Correction exacte

Un seul fichier, `src/data/ecrivain_predictions.py`, attribut de classe
`EcrivainPredictions.MERGE` :

```diff
     WHEN MATCHED AND (
-             (cible.prediction IS NULL) <> (source.prediction IS NULL)
+             CASE WHEN cible.prediction  IS NULL THEN 1 ELSE 0 END
+          <> CASE WHEN source.prediction IS NULL THEN 1 ELSE 0 END
           OR cible.prediction <> source.prediction
           OR cible.statut     <> source.statut
-          OR (cible.message IS NULL) <> (source.message IS NULL)
+          OR CASE WHEN cible.message  IS NULL THEN 1 ELSE 0 END
+          <> CASE WHEN source.message IS NULL THEN 1 ELSE 0 END
           OR cible.message    <> source.message
          ) THEN
```

Le commentaire qui précède l'attribut a été mis à jour pour décrire la forme retenue et
la raison de l'interdiction, afin que la forme parenthésée ne soit pas réintroduite par
inadvertance.

**Rien d'autre n'a changé** : ni la clé métier, ni la branche `INSERT`, ni le `SET` de la
branche `UPDATE`, ni les statuts, ni le traitement des `NULL` côté Python, ni les
contraintes SQL, ni la convention d'horodatage.

## 3. Pourquoi la correction est équivalente

`CASE WHEN x IS NULL THEN 1 ELSE 0 END` projette la nullité sur `{0, 1}`. Le `<>` entre
ces deux entiers est vrai **exactement** quand l'une des deux valeurs est `NULL` et pas
l'autre — c'est la sémantique visée par la forme d'origine, et la raison d'être de ces
deux lignes : sans elles, `NULL <> NULL` vaut `UNKNOWN`, la clause serait fausse, et un
passage `ok → refus` (ou l'inverse) ne déclencherait aucun `UPDATE`.

L'équivalence n'est pas seulement argumentée, elle est **mesurée sur SQL Server** : la
condition complète a été évaluée sur une table de vérité de dix cas, la valeur attendue
étant « la sortie du moteur a-t-elle changé ? ».

| Cas | Attendu | Obtenu |
|---|---|---|
| identique, `ok` avec valeur | 0 | ✅ 0 |
| identique, refus (`NULL` des deux côtés) | 0 | ✅ 0 |
| valeur changée (1.0 → 2.0) | 1 | ✅ 1 |
| `ok` → refus | 1 | ✅ 1 |
| refus → `ok` | 1 | ✅ 1 |
| message changé | 1 | ✅ 1 |
| message `NULL` → valeur | 1 | ✅ 1 |
| message valeur → `NULL` | 1 | ✅ 1 |
| **`0.0` → `NULL`** | 1 | ✅ 1 |
| **`0.0` identique** | 0 | ✅ 0 |

**10 / 10 conformes.** Les deux derniers cas sont ceux qui comptent : ils établissent que
la correction ne confond pas la prévision nulle avec l'absence de prévision.

L'ordre de priorité est préservé : en T-SQL `<>` lie plus fort que `OR` ; la clause reste
une disjonction de six comparaisons, comme avant.

## 4. Test SQL Server réel

Aucun résultat de cette section ne provient de la base double.

| Paramètre | Valeur |
|---|---|
| Moteur | Microsoft SQL Server 2025 (RTM) 17.0.1000.7 (X64) |
| Serveur | `localhost\SQLEXPRESS` |
| Base | `MyWafacash_Dev` |
| Accès | `pyodbc` via `database/connexion.py`, ODBC Driver 18, Windows intégrée |
| Table cible | `dbo.monitoring_predictions` (existante, vérifiée par `OBJECT_ID`) |

**Isolation des données de diagnostic** : les tests unitaires d'écriture (§5 à §8) ont
utilisé la `date_plage` **2026-05-02**, distincte de la fenêtre de simulation
(2026-05-01), et **ont été supprimés après vérification** (`DELETE ... WHERE
date_plage = '2026-05-02'` → 4 lignes, contrôle final à 0 ligne restante).
`raw_transactions` n'a jamais été lue autrement qu'en `SELECT` : **8 884 029 lignes,
jamais vidée**.

## 5. Test d'insertion

Lot de 5 `ResultatPrevision` couvrant tous les cas exigés :

| Produit | maille | prediction | statut |
|---|---|---|---|
| `versement propre` | 15min | `10.5` | `ok` |
| `retrait` | 15min | **`0.0`** | `ok` |
| `versement tiers` | 15min | **`None`** | `donnees_invalides` + message |
| `Virement reçu` | heure | `3.25` | `ok` |
| `Alimentation Détaillant réception` | **`jour`** | `None` | hors maille cadencée |

```
recues=5 inserees=4 maj=0 inchangees=0 hors_maille=1
```

**4 lignes écrites, pas 5** : le résultat de maille `jour` n'a produit aucune ligne et a
été **compté** (`ignorees_hors_maille=1`), conformément au contrat — une règle de
Classe 2 n'est pas une prévision ML.

Relecture directe en SQL des 4 lignes : toutes les colonnes sont conformes
(`produit_id` 44 / 45 / 46 / 33 issus du référentiel, `niveau_agregation`, `date_plage`,
`plage_horaire_id` = 42 en 15 min et 11 à l'heure, `heure_debut` / `heure_fin` bornant
exactement le créneau, `prediction`, `statut`, `message`, `date_creation` =
`date_derniere_maj` à l'insertion).

**Invariant statut ↔ valeur, vérifié par requête SQL :**

```sql
statut='ok'  AND prediction IS NULL      -> 0 ligne
statut<>'ok' AND prediction IS NOT NULL  -> 0 ligne
```

## 6. Test NULL ≠ 0

Le test le plus important du lot, vérifié **en SQL** et non côté Python :

| Contrôle SQL | Résultat |
|---|---|
| `prediction IS NULL` | 1 ligne (le refus) |
| `prediction = 0` | 1 ligne (`retrait`) |
| `prediction = 0 AND prediction IS NULL` | **0** — le zéro n'est pas confondu avec `NULL` |
| `prediction <> prediction` (NaN) `OR message = ''` | **0** — ni NaN, ni chaîne vide |

La valeur `0.0` est stockée et relue comme `0.0` ; le refus est stocké comme un vrai
`NULL` SQL. La relecture par `EcrivainPredictions.lire()` conserve la distinction côté
Python : les types rendus sont `['float', 'float', 'NoneType', 'float']` — le `None` n'a
pas été promu en `NaN` par pandas.

La distinction est en outre garantie structurellement par `CK_predictions_valeur_si_ok`.

## 7. Test d'idempotence réelle

Le **même lot** réécrit une seconde fois :

```
inserees=0   mises_a_jour=0   inchangees=4
```

| Contrôle | Résultat |
|---|---|
| Insertions | ✅ 0 |
| Mises à jour | ✅ 0 |
| Doublons sur la clé métier | ✅ 0 |
| État identique (11 colonnes comparées ligne à ligne) | ✅ **True** |
| `date_creation` inchangée | ✅ |
| `date_derniere_maj` inchangée | ✅ |

Un rejeu à l'identique n'est donc **pas** compté comme une modification inutile :
l'idempotence est vraie pour la valeur **et** pour les métadonnées.

## 8. Test de mise à jour légitime

Même clé métier, `versement propre` passant de `10.5` à `99.125` :

```
inserees=0   mises_a_jour=1   inchangees=3
valeurs modifiees : [(10.5, 99.125)]
```

| Contrôle | Résultat |
|---|---|
| Une seule ligne mise à jour, les 3 autres intactes | ✅ |
| `date_creation` **préservée** sur toutes les lignes | ✅ True |
| `date_derniere_maj` avancée **sur la ligne modifiée** | ✅ True |
| `date_derniere_maj` intacte **sur les lignes inchangées** | ✅ True |

**Rejeu de la nouvelle valeur** :

```
inserees=0   mises_a_jour=0   inchangees=4
etat identique au bit pres : True
```

La démonstration demandée est complète : *nouvelle valeur → UPDATE*, *même valeur
rejouée → aucune modification*.

## 9. Test avec le pipeline complet

`scripts/verifier_p8_5.py` relancé **avec persistance activée**, sur SQL Server réel — et
non `EcrivainPredictions` appelé isolément. La chaîne exécutée est intégrale :

```
raw_transactions → SourceSimulee → Batch → monitoring_activite_produits
   → watermark → Ordonnanceur → préparation → features → LightGBM
   → ResultatPrevision → EcrivainPredictions → monitoring_predictions
```

| Paramètre | Valeur |
|---|---|
| Fenêtre simulée | 2026-05-01 08:00 → 10:00 |
| Pas | 2 minutes |
| **Cycles de batch** | **60** |
| Salves déclenchées | 12 (9 × 15 min, 3 × heure) |
| **Lignes écrites dans `monitoring_predictions`** | **132** |

Sur **chacune** des 12 salves, `ecrites` égale `resultats` (13 en 15 min, 5 à l'heure) et
`ignorees_hors_maille = 0` : plus aucune écriture ne se perd. C'est la **première
exécution en arbre** du dernier maillon — P8-5 n'y était parvenu qu'avec une sous-classe
jetable hors arbre.

État final de la table sur la fenêtre :

| Contrôle SQL | Résultat |
|---|---|
| Lignes totales | 132 |
| Par maille | 117 × `15min`, 15 × `heure` |
| Par statut | 27 `ok` (0 NULL), 105 `donnees_invalides` (**105 NULL**) |
| Violations de l'invariant statut ↔ valeur | **0** |
| Doublons sur la clé métier | **0** |

Le taux de refus reste celui documenté en O-4 (produits creux ou dormants, tolérance zéro
de P6-C) : comportement voulu, pas une régression.

## 10. Revalidation des 15 critères précédents

`scripts/controles_p8_5.py` relancé intégralement : **31 / 31 contrôles OK, 0 échec.**

Parité SQL ↔ recomptage pandas indépendant depuis `raw_transactions` : 200 créneaux
15 min et 9 créneaux heure comparés, **0 écart** ; forme des lignes conforme sur les deux
mailles ; watermark monotone, figé sans nouvelle donnée, jamais en recul ; idempotence du
batch (210 → 210 lignes, 0 insertion au rejeu, `date_derniere_maj` non touchée) ;
périmètre 13 / 5 / 3 / 25 ; aucun modèle chargé pour un produit hors périmètre ; 0 ligne
en fuite à `heure_debut >= watermark`.

## 11. Référence P5-G — inchangée

Reproduite dans les **conditions exactes du rapport P8-5** (cible 10:15, watermark
10:15), par le chemin SQL complet :

```
produit          : versement propre
instant          : 2026-05-01 10:15
watermark 15min  : 2026-05-01 10:15:00
statut           : ok
prédiction       : 10.705375321004464
référence P5-G   : 10.705375321004464
écart            : 0.0
EGALITE STRICTE AU BIT PRES : True
```

> **Piège de lecture, signalé pour l'encadrant.** Interrogé sur l'état laissé par la
> simulation (watermark 10:00), le moteur rend `4.419609454767195` pour ce produit. Ce
> n'est **pas** une dérive de la référence : c'est un **autre créneau** (cible 10:00 et
> non 10:15). La référence P5-G est attachée à un instant précis ; la comparer à un autre
> instant n'a pas de sens. Vérification faite à l'instant correct, l'égalité est stricte.

## 12. Tests

| Suite | Résultat |
|---|---|
| `tests/test_ecrivain_predictions_p8_4.py` (P8-4) | ✅ **33 passed** |
| Suites d'inférence + P8 (e2e_p6, fraîcheur_p6c, contrat, batch_p8_2, chaîne_p8_2, adaptateur_p8_1b, écrivain_p8_4) | ✅ **188 passed** |
| Tests de la référence scellée (`-k scellee`) | ✅ **2 passed**, 1 ignoré |
| Contrôles P8-5 (`scripts/controles_p8_5.py`) | ✅ **31 / 31** |
| Pipeline complet (`scripts/verifier_p8_5.py`) | ✅ exit 0, 60 cycles, 132 lignes écrites |
| Référence scellée P5-G | ✅ écart 0.0 |
| **Suite complète `tests/`** | **2169 passés, 2 échecs, 2 ignorés** (22 min 22 s) |

Les 33 tests P8-4 passent **sans modification**, sur la base double : la correction ne
change que la *syntaxe* émise, pas la sémantique que le double rejoue — ce qui est la
contrepartie exacte du fait que le double n'a pas pu détecter le défaut (voir L-1).

### Les deux échecs historiques, hors périmètre

La suite complète rend **2169 passés, 2 échecs, 2 ignorés**. Les deux échecs sont
**exactement les deux échecs préexistants** déjà relevés dans `docs/audit_p7.md`
(« 1997 passés, 2 échecs, 2 ignorés » — le nombre de tests passés a augmenté depuis, les
deux mêmes identifiants échouent), tous deux imputables à
`src/models/evaluate_final_classe2.py:142` :

```
FAILED tests/test_evaluate_final.py::TestOuvertureDuTest::test_seul_module_de_modelisation_a_ouvrir_le_test
FAILED tests/test_modele.py::TestTestScelle::test_aucun_module_de_modelisation_n_ouvre_le_test
AssertionError: Ces modules ouvrent le jeu de test :
    {'src/models/evaluate_final_classe2.py': ['ligne 142']}
```

Ce sont des contrôles **statiques** (analyse AST des appels à `charger_test`), sans aucun
lien avec la couche d'écriture SQL : ils échouaient avant la correction et échouent à
l'identique après. **Non corrigés**, conformément à la consigne §12. Aucune régression
nouvelle.

## 13. Fichiers modifiés

| Fichier | Nature |
|---|---|
| `src/data/ecrivain_predictions.py` | **seul fichier de code modifié** — 2 expressions du `MERGE` + commentaire explicatif |
| `docs/p8_5_correction_ecrivain_predictions.md` | ce rapport (nouveau) |

Contrôle SHA-256 avant / après sur 39 fichiers (`models/`, `src/features/`,
`src/inference/`, `src/data/`, `config/routage_produits.yaml`,
`data/referentiel/*.csv`) : **une seule différence**, celle de
`src/data/ecrivain_predictions.py`.

```
9afe3c46...61974fb  src/data/ecrivain_predictions.py   (avant)
efb919b5...5282d19  src/data/ecrivain_predictions.py   (après)
```

## 14. Éléments volontairement non modifiés

- `src/inference/`, `predictor.py`, préparation de l'historique, features, modèles
  (`models/final_15min.txt`, `final_heure.txt` et leurs métadonnées), artefacts, routage
  (`config/routage_produits.yaml`), anomalies, calendrier, règles métier,
  `monitoring_activite_produits`, structure des tables SQL — **hash identiques**.
- **Aucun réentraînement.** Les artefacts sont lus, jamais réécrits.
- **O-2, timeout SQL** : non ajouté, conformément à la consigne §13. À traiter avant
  production.
- **O-3, `database/connection.py`** (fichier vide) : non supprimé, conformément à la
  consigne §14. Tâche d'hygiène avant production.
- Les échecs de test historiques de `evaluate_final_classe2.py:142`.

## 15. Limites restantes

**L-1 — La base double ne détecte pas la syntaxe T-SQL invalide.** C'est la cause
profonde du défaut, et elle **n'est pas corrigée**. `BasePredictionsMemoire` ne parse
jamais le SQL : elle reconnaît la requête à son préfixe (`MERGE` / `SELECT`) puis rejoue
sa sémantique en Python. Une erreur de *syntaxe* lui est structurellement invisible —
c'est pourquoi les 33 tests P8-4 passaient alors que la production était totalement
inopérante. La même classe de défaut peut donc se reproduire à la prochaine évolution du
SQL. Aucune solution n'est inventée ici ; une amélioration future pourrait consister à
**ajouter une validation contre un SQL Server réel dans la stratégie de test** (par
exemple un test marqué, exécuté quand une instance est disponible, qui soumet le `MERGE`
au parseur du serveur). Décision à arbitrer par l'encadrant.

**L-2 — Timeout de connexion absent** (O-2). En production, une instance injoignable
ferait attendre le batch indéfiniment.

**L-3 — `database/connection.py`** vide, risque d'import erroné silencieux (O-3).

**L-4 — La simulation suppose une latence nulle.** `MN_date_op` est l'heure d'opération,
pas l'heure d'arrivée en base ; le cas des retardataires n'est pas reproduit (limite déjà
énoncée en P8-5 §5).

**L-5 — Taux de refus élevé** sur la fenêtre testée (105 / 132), dû à des produits creux
ou dormants (O-4). Comportement voulu, mais à expliciter au dashboard (P9).

---

## 16. Critères de fin

| Critère | État |
|---|---|
| `MERGE` accepté par SQL Server réel | ✅ PARSE OK + exécution réelle |
| Insertion réelle réussie | ✅ 4 lignes, puis 132 par le pipeline |
| `prediction` numérique correctement écrite | ✅ 10.5 / 3.25 / 99.125 |
| `prediction` NULL correctement écrite | ✅ vrai `NULL` SQL |
| `0` distingué de `NULL` | ✅ vérifié en SQL, ni NaN ni 0 substitué |
| `message` correctement écrit | ✅ conservé, jamais chaîne vide |
| Idempotence réelle vérifiée | ✅ 0 / 0 / 4, état identique |
| UPDATE légitime vérifié | ✅ 1 maj, `date_creation` préservée |
| Rejeu après UPDATE idempotent | ✅ 0 / 0 / 4 |
| Pipeline complet exécuté | ✅ 60 cycles, 12 salves |
| `monitoring_predictions` réellement alimentée | ✅ **132 lignes** |
| 15 critères P8-5 précédents toujours verts | ✅ 31 / 31 contrôles |
| Référence P5-G = 10.705375321004464 | ✅ **écart 0.0**, égalité stricte |
| Aucun modèle modifié | ✅ SHA-256 identiques |
| Aucun artefact modifié | ✅ SHA-256 identiques |
| Aucun réentraînement | ✅ |
| Aucun changement des features | ✅ SHA-256 identiques |
| Aucun changement du routage | ✅ SHA-256 identique |

### Les 16 critères P8-5

| # | Critère | État |
|---|---|---|
| 1 | Transactions simulées progressivement | ✅ |
| 2 | Batch exécuté plusieurs fois | ✅ 60 cycles |
| 3 | `monitoring_activite_produits` correcte | ✅ 0 écart |
| 4 | Watermark | ✅ |
| 5 | Batch ≠ prédiction | ✅ 60 cycles → 12 salves |
| 6 | Prédictions 15 min | ✅ 9 salves × 13 |
| 7 | Prédictions heure | ✅ 3 salves × 5 |
| 8 | **`monitoring_predictions` alimentée** | ✅ **CORRIGÉ — 132 lignes** |
| 9 | Idempotence | ✅ batch **et** prédictions, en base |
| 10 | Retard | ✅ `donnees_invalides`, NULL, 0 appel LightGBM |
| 11 | Hors périmètre | ✅ 13 / 5 / 3 / 25 |
| 12 | Réel ↔ prévision | ✅ 0 fuite |
| 13 | Aucune feature en SQL | ✅ |
| 14 | Aucun réentraînement | ✅ |
| 15 | Référence P5-G | ✅ écart 0.0 |
| 16 | SQL Server réel | ✅ |

**16 / 16 critères P8-5 validés.**
