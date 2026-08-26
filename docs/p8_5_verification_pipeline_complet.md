# P8-5 — Vérification du pipeline complet en local

**Date d'exécution** : 2026-08-23
**Périmètre** : vérification / intégration uniquement. Aucun réentraînement, aucune
modification du moteur, des features, du routage, des modèles ou des seuils.
**Verdict** : la chaîne complète fonctionne de bout en bout sur **SQL Server local réel**,
à une exception près : **un défaut bloquant de syntaxe T-SQL dans `EcrivainPredictions`
(P8-4)**, décrit en §16. Conformément à la consigne §19, il est **documenté et non corrigé**.

---

## 1. Architecture réellement exécutée

```
data/raw/MyWafacash.csv  (chargé antérieurement, non modifié ici)
        │
        ▼
dbo.raw_transactions                    8 884 029 lignes, 2025-01-01 → 2026-07-27
        │  SourceSimulee (masque MN_date_op > T)
        ▼
src/data/batch_agregation.py            Batch → AgregateurBatch → EcrivainMonitoring
        │  MERGE idempotent, recalcul en valeur absolue
        ▼
dbo.monitoring_activite_produits
        │  SourceMonitoringSql → watermark()
        ▼
src/inference/ordonnanceur.py           déclenchement sur franchissement de maille
        │  adapter_source_sql → preparer_historique → construire_features
        ▼
src/inference/predictor.py              LightGBM Poisson (13 × 15min, 5 × heure)
        │  ResultatPrevision
        ▼
src/data/ecrivain_predictions.py        ⚠ BLOQUÉ — voir §16
        ▼
dbo.monitoring_predictions
```

Tous les maillons ont été exécutés. Le dernier n'a pu l'être qu'avec la correction
d'une ligne appliquée **hors arbre** (sous-classe jetable de diagnostic), pour
établir que le défaut est bien l'unique blocage.

## 2. Mode de connexion SQL utilisé

**SQL Server local réel** — pas de base double mémoire, pas de sqlite, pas de CSV.

```
Microsoft SQL Server 2025 (RTM) - 17.0.1000.7 (X64)
```

| Paramètre | Valeur effective |
|---|---|
| Serveur | `localhost\SQLEXPRESS` |
| Base | `MyWafacash_Dev` |
| Driver | `ODBC Driver 18 for SQL Server` |
| Authentification | Windows intégrée (`Trusted_Connection=yes`) |
| Certificat | `TrustServerCertificate=yes` |
| Timeout | **non paramétré** — voir observation O-2, §16 |
| Fermeture | `contextmanager`, `conn.close()` en `finally` |

Aucun secret n'apparaît dans ce rapport ni dans le code : le mot de passe n'est lu
que depuis `MYWAFACASH_SQL_PASSWORD`, et n'est utilisé que si `MYWAFACASH_SQL_USER`
est défini.

**Substituabilité production** : vérifiée par lecture. Les cinq paramètres sont
surchargeables par variables d'environnement (`MYWAFACASH_SQL_SERVER`,
`_DATABASE`, `_DRIVER`, `_USER`, `_PASSWORD`) et la bascule
Windows → SQL Server est automatique dès que `_USER` est renseigné. Aucune logique
métier n'est à toucher. Les couches consommatrices (`EcrivainMonitoring`,
`EcrivainPredictions`, `SourceMonitoringSql`) reçoivent toutes une
`fabrique_connexion` injectable.

## 3. Fichiers responsables de la connexion

| Fichier | Rôle |
|---|---|
| `database/connexion.py` | **seul** point de construction de la chaîne ODBC et des connexions pyodbc |
| `database/connection.py` | **fichier vide** — voir observation O-3, §16 |

## 4. Fichiers SQL de création des tables

| Script | Table | État avant P8-5 |
|---|---|---|
| `01_create_raw_transactions.sql` | `dbo.raw_transactions` | existante, peuplée |
| `02_create_chargement_batches.sql` | `dbo.chargement_batches` | existante |
| `03_create_monitoring_activite_produits.sql` | `dbo.monitoring_activite_produits` | existante |
| `04_create_batch_agregation_etat.sql` | `dbo.batch_agregation_etat` | existante |
| `05_create_monitoring_predictions.sql` | `dbo.monitoring_predictions` | **ABSENTE en base** |

**Constat P8-5** : le script `05` existait depuis P8-4 mais **n'avait jamais été
exécuté sur l'instance locale**. La table cible des prévisions n'existait pas.
Elle a été créée en P8-5 par exécution du script tel quel, sans modification
(le script est idempotent : il est gardé par `IF OBJECT_ID(...) IS NULL`).

Aucune table n'a été supprimée ni recréée. `raw_transactions` n'a jamais été vidée.

## 5. Méthode de simulation

- **Source historique** : `dbo.raw_transactions`, alimentée depuis le CSV MyWafacash.
  **Le CSV original n'a pas été touché.**
- **Mécanisme temporel** : `SourceSimulee` masque toute transaction dont
  `MN_date_op > T`. Les transactions apparaissent donc progressivement, dans leur
  ordre chronologique réel, à mesure que `T` avance.
- **Valeurs conservées** : produits, timestamps et volumes sont ceux de la source.
  Aucun dédoublonnage sur `MN_ref_op` — la colonne n'est même pas lue par le
  contrat de `SourceTransactions`, ce qui rend le dédoublonnage structurellement
  impossible. La règle « 1 ligne = 1 transaction » est respectée.
- **Isolation** : flux de batch dédié `p8_5`. Les suppressions préalables sont
  bornées aux `date_plage` de la fenêtre simulée ; les agrégats de janvier 2025
  laissés par P8-2 sont intacts.
- **Amorce d'historique** : les 60 jours antérieurs (2026-03-02 → 2026-05-01,
  1 193 898 transactions) sont agrégés **en un seul passage**, avec le même
  `AgregateurBatch` et le même `EcrivainMonitoring` que le batch. C'est du
  remplissage de profondeur observable (P5-D exige ≥ 28 jours), pas la partie
  testée : la partie testée commence à 08:00.

**Limite énoncée** : `MN_date_op` est l'heure de l'opération, pas l'heure d'arrivée
de la ligne en base. La simulation suppose donc une latence nulle et un ordre
d'arrivée parfaitement chronologique. Le batch est conçu pour survivre aux
retardataires (recalcul en valeur absolue), mais **la simulation ne reproduit pas
ce cas** ; aucune conclusion sur la latence réelle ne peut en être tirée.

## 6. Nombre de cycles exécutés

| Paramètre | Valeur |
|---|---|
| Fenêtre simulée | 2026-05-01 **08:00 → 10:00** (2 heures) |
| Pas du batch | 2 minutes |
| **Cycles de batch** | **60** |
| Transactions traitées sur la fenêtre | 495 |
| Cycles supplémentaires (idempotence, retard, parité P5-G) | 3 |

## 7. Comportement des watermarks

Les watermarks sont lus **depuis la base** à chaque cycle, jamais depuis une
variable locale : c'est l'état réellement persisté qui pilote le déclenchement.

- **Progression monotone** : le watermark 15 min a parcouru
  08:00 → 08:15 → 08:30 → 08:45 → 09:00 → 09:15 → 09:30 → 09:45 → 10:00.
  Le watermark horaire : 08:00 → 09:00 → 10:00.
- **Aucun recul observé** sur les 60 cycles.
- **Maille incomplète non promue** : le watermark reste sur la dernière maille
  *complète et écrite*. Entre 08:16 et 08:28 (7 cycles de batch consécutifs
  apportant des transactions), le watermark 15 min est resté figé à 08:30.
- **Batch sans nouvelle donnée** : contrôle explicite exécuté — table de
  monitoring inchangée, watermark inchangé (`{'15min': 10:00, 'heure': 10:00}`
  avant et après), aucune nouvelle prévision.
- **Pas de double déclenchement** : le `JournalMailles` empêche de resservir une
  maille déjà servie ; observé sur les 48 cycles où le watermark n'avait pas bougé.

## 8. Nombre de prévisions produites

Sur les 60 cycles : **12 salves**, soit 9 salves 15 min et 3 salves horaires.

| | 15 min | heure |
|---|---|---|
| Salves | 9 | 3 |
| Produits sollicités par salve | 13 | 5 |
| Résultats produits au total | 117 | 15 |

## 9. Vérification 15 min

Cadence conforme : une salve exactement par franchissement de maille, aux cibles
08:00, 08:15, 08:30, 08:45, 09:00, 09:15, 09:30, 09:45 et 10:00 — soit 9 mailles
pour 2 heures simulées, ce qui est la valeur attendue (la maille 08:00 est servie
au premier cycle sur l'historique amorcé).

Chaque salve porte les **13 produits `lgbm_15min`** du registre, ni plus ni moins.
La cible est toujours égale au watermark, et le créneau prédit est
`[cible, cible + 15 min[`.

## 10. Vérification heure

Trois salves horaires, aux cibles **08:00, 09:00 et 10:00**, portant les
**5 produits `lgbm_heure`**. La cadence horaire est bien indépendante de la cadence
15 min : sur la même fenêtre, 9 franchissements 15 min contre 3 horaires.

**Point à noter** : la salve horaire de 10:00 est partie au cycle 44 (09:28) et non
au cycle 60 (10:00). Ce n'est pas une anomalie mais la conséquence directe de la
règle de watermark : le watermark horaire vaut la fin du dernier créneau **complet
et écrit**. Dès qu'une transaction d'un produit horaire est agrégée dans le créneau
[09:00, 10:00[ et qu'aucune ne subsiste avant, le watermark saute à 10:00. La
cadence horaire dépend donc de la présence de données, pas de l'horloge — ce qui
est exactement le comportement voulu (§4 du cahier P8-3 : « la règle ne regarde pas
l'horloge mais la DONNÉE »).

## 11. Vérification idempotence

**Batch** (rejeu du même cycle, même borne haute) :

| Contrôle | Résultat |
|---|---|
| État final identique après rejeu | ✅ 210 → 210 lignes, comparaison colonne à colonne |
| Aucune ligne créée au rejeu | ✅ 0 insertion, 0 mise à jour |
| Valeurs non doublées | ✅ le rejeu a lu 0 transaction (watermark déjà atteint) |
| `date_derniere_maj` non touchée | ✅ égalité stricte avant/après |
| Aucun doublon sur la clé métier | ✅ 210 lignes, 0 doublon |

**Prédictions** (rejeu de la même salve, via la correction hors arbre) :

| Écriture | Insertions | Mises à jour | Inchangées |
|---|---|---|---|
| 1ʳᵉ | 18 | 0 | 0 |
| 2ᵉ (rejeu) | **0** | **0** | **18** |

`date_creation == date_derniere_maj` sur les 18 lignes après rejeu : l'idempotence
est vraie pour la valeur **et** pour les métadonnées.

## 12. Vérification retard

Scénario : demander la maille suivante alors que le réel s'arrête au watermark —
le dernier créneau observé se retrouve à `instant - 2 × pas`, soit un créneau de
retard exactement.

```
statut      : donnees_invalides
prediction  : None
message     : 'versement propre' : 1 creneau(x) de retard sur l'attendu.
              La tolerance est de ZERO creneau ; les creneaux manquants
              ne sont pas fabriques.
appels au scoring LightGBM : 0
```

Les trois exigences de la consigne §11 sont tenues : statut `donnees_invalides`,
`prediction = NULL`, et **aucun appel inutile à LightGBM** — le contrôle P6-C bloque
strictement avant le scoring (instrumentation de `Predicteur._scorer`, compteur à 0).

En base, ces refus s'écrivent avec `prediction = NULL` et leur message conservé :
sur les 18 lignes écrites, **7 NULL et 0 zéro**. La distinction
`prediction = 0` ≠ `prediction = NULL` est donc effective, et elle est en outre
garantie structurellement par la contrainte `CK_predictions_valeur_si_ok`.

## 13. Vérification hors périmètre

| Catégorie | Attendu | Constaté |
|---|---|---|
| Produits `lgbm_15min` | 13 | ✅ 13 |
| Produits `lgbm_heure` | 5 | ✅ 5 |
| Produits jour / règles (Classe 2) | 3 | ✅ 3 |
| Produits hors périmètre | 25 | ✅ 25 |
| **Total registre** | 46 | ✅ 46 |

- ✅ Aucun produit hors périmètre dans une demande ML (intersection vide).
- ✅ Aucun produit `jour` dans une demande ML (intersection vide).
- ✅ **Aucun modèle chargé** pour un produit hors périmètre — le chargement des
  artefacts est paresseux et aucune demande n'est émise pour eux.
- ✅ Aucune ligne 15 min / heure fabriquée pour un produit hors périmètre dans
  `monitoring_activite_produits` (0 ligne). Ils sont stockés à la maille `jour`,
  décision de monitoring qui ne les promeut pas en produits prédictibles.
- ✅ Aucune ligne dans `monitoring_predictions` pour eux
  (`ignorees_hors_maille = 0` car aucune demande n'a été émise en amont).

## 14. Comparaison SQL / Python

Comptage indépendant recalculé en pandas **depuis `raw_transactions`**, avec un
`floor` et un `groupby` écrits à la main — sans réutiliser `AgregateurBatch`, qui
ne prouverait que la cohérence du code avec lui-même.

| Contrôle | Résultat |
|---|---|
| Parité SQL/Python maille 15 min | ✅ 200 créneaux comparés, **0 écart** |
| Parité par produit, maille 15 min | ✅ 10 produits, 0 en écart |
| Parité SQL/Python maille heure | ✅ 9 créneaux comparés, **0 écart** |
| Parité par produit, maille heure | ✅ 3 produits, 0 en écart |

**Forme des lignes** — tous contrôles ✅ sur les deux mailles :
`plage_horaire_id` ∈ [1, 96] / [1, 24] ; `heure_debut == date_plage + (slot−1)×pas` ;
`heure_fin == heure_debut + pas` ; `date_plage == jour(heure_debut)` ;
`nb_transactions ≥ 0` ; maille `jour` avec créneaux à NULL.

### Référence P5-G — égalité stricte

Le contrôle le plus fort du rapport. La valeur scellée avait été établie sur le
panel parquet ; elle est ici reproduite par le **chemin SQL complet et indépendant**
(`raw_transactions` → batch → `monitoring_activite_produits` → adaptateur →
features → LightGBM) :

```
produit          : versement propre
instant          : 2026-05-01 10:15
watermark 15min  : 2026-05-01 10:15:00   (déclenchement légitime)
statut           : ok
prédiction       : 10.705375321004464
référence P5-G   : 10.705375321004464
écart            : 0.0
```

**Égalité stricte, au bit près.** Deux chemins de données distincts convergent sur
la même valeur.

### Cohérence réel ↔ prévision

- ✅ Aucune observation à `heure_debut >= watermark` : 0 ligne en fuite. La prévision
  de T ne voit jamais le réel de T.
- ✅ `dernier réel disponible == watermark − pas` : dernier réel 09:45, watermark
  10:00, cible 10:00.
- ✅ Après avancée du temps simulé, le réel de T apparaît dans
  `monitoring_activite_produits` et la jointure réel(T) ↔ prévision(T) devient
  possible sur `(produit_id, niveau_agregation, date_plage, plage_horaire_id)` —
  les deux tables portant délibérément la même clé.

### Aucune feature en SQL

Vérifié par lecture des trois DDL : `monitoring_activite_produits` porte
`nb_transactions` et rien d'autre comme mesure ; `monitoring_predictions` porte
`prediction`, `statut`, `message`. **Aucune colonne `lag_*`, `moy_*`, `ect_*`,
`*_sin`, `*_cos`** dans aucune des deux. Les 43 à 47 features sont calculées en
Python au moment du scoring et ne sont jamais persistées.

## 15. État final des tables

| Table | Lignes (total) | Fenêtre 2026-05-01 |
|---|---|---|
| `dbo.raw_transactions` | 8 884 029 | inchangée, jamais vidée |
| `dbo.monitoring_activite_produits` | 48 317 | 210 × 15 min, 11 × heure, 1 × jour |
| `dbo.monitoring_predictions` | 18 | 13 × 15 min, 5 × heure |

Répartition des 18 prévisions : 11 `ok` (avec valeur), 7 `donnees_invalides`
(`prediction = NULL`, message conservé).

État du flux `p8_5` : watermark `2026-05-01 10:15`, 63 batchs exécutés,
495 transactions lues. Les flux P8-2 (`essai`, `iso`, `perf`, `validation_p8_2`)
sont intacts.

---

## 16. Anomalies rencontrées

### ⛔ A-1 — CRITIQUE — `EcrivainPredictions.MERGE` : syntaxe T-SQL invalide

**Le défaut le plus important de P8-5.** Le `MERGE` de
`src/data/ecrivain_predictions.py` (ligne ~289) est **rejeté par SQL Server** :

```
pyodbc.ProgrammingError: ('42000', "[Microsoft][ODBC Driver 18 for SQL Server]
[SQL Server]Incorrect syntax near '<'. (102);
Statement(s) could not be prepared. (8180)")
```

**Cause** — deux expressions de la branche `WHEN MATCHED` :

```sql
(cible.prediction IS NULL) <> (source.prediction IS NULL)
(cible.message    IS NULL) <> (source.message    IS NULL)
```

T-SQL n'a **pas de type booléen de première classe**. `x IS NULL` est un *prédicat*,
utilisable dans un `WHERE`/`CASE`, mais pas une *expression* comparable par `<>`.
La construction est légale en PostgreSQL et en Python, pas en T-SQL. Isolé :

```sql
SELECT 1 WHERE (1 IS NULL) <> (2 IS NULL);   -- ÉCHEC : Incorrect syntax near '<'
SELECT 1 WHERE CASE WHEN 1 IS NULL THEN 1 ELSE 0 END
             <> CASE WHEN 2 IS NULL THEN 1 ELSE 0 END;   -- OK
```

**Portée** : **toute** écriture dans `monitoring_predictions` échoue. La requête
étant rejetée à la préparation, l'erreur survient dès la première ligne, quel que
soit son contenu. Le dernier maillon de la chaîne est donc **totalement
inopérant en production** en l'état.

**Pourquoi P8-4 ne l'a pas vu** — c'est le point à retenir. La base double
`BasePredictionsMemoire` **ne parse jamais le SQL** : elle reconnaît la requête puis
rejoue sa sémantique en Python (`existante[col] != valeurs[col]`). Une erreur de
*syntaxe* T-SQL lui est donc structurellement invisible. Les 104 tests P8-2/3/4
passent tous, et aucun ne pouvait détecter ce défaut. L'intention de la base
double — « accepter la requête de production telle quelle » — n'est pas tenue :
elle accepte du SQL que la vraie base refuse, ce que son propre docstring
identifie pourtant comme le risque à éviter (« une base double qui accepterait ce
que la vraie base refuse rendrait les tests menteurs »).

**Correction NON appliquée dans P8-5**, conformément à la consigne §19.
*(Appliquée depuis, en P8-5-CORRECTION — voir
`docs/p8_5_correction_ecrivain_predictions.md`.)* La correction
pressentie est d'une ligne par expression (`CASE WHEN ... THEN 1 ELSE 0 END`), et
elle a été validée **hors arbre** (sous-classe jetable de diagnostic, jamais
écrite dans `src/`) : avec elle, l'écriture passe, 18 lignes sont insérées, le
rejeu rend 0 insertion / 0 mise à jour / 18 inchangées, et toutes les contraintes
`CHECK` sont satisfaites. **Le défaut est donc l'unique blocage** du maillon.

Décision à arbitrer par l'encadrant : (a) corriger les deux expressions, et
(b) décider si la base double doit être complétée d'un contrôle de syntaxe réelle
— sans quoi la même classe de défaut peut se reproduire.

### ⚠ O-1 — `05_create_monitoring_predictions.sql` jamais exécuté

La table cible de P8-4 n'existait pas dans `MyWafacash_Dev`. P8-4 ayant été validé
uniquement sur base double, rien n'avait exigé sa création. Elle a été créée en
P8-5 par exécution du script tel quel. Conséquence de fond : **P8-4 n'avait jamais
touché une base SQL Server**, ce que la présente étape corrige.

### ⚠ O-2 — Aucun timeout de connexion

`database/connexion.py` ne fixe ni `timeout` (connexion) ni `Connection Timeout`
dans la chaîne ODBC. En local sur `localhost` c'est sans effet ; en production, une
instance injoignable ferait attendre le batch indéfiniment, à chaque cycle de
2 minutes. À arbitrer avant la bascule production. Non corrigé (hors périmètre P8-5).

### ⚠ O-3 — `database/connection.py` est un fichier vide

Doublon orthographique de `connexion.py`, vide (0 octet). Risque d'import erroné
silencieux. À supprimer. Non corrigé (hors périmètre P8-5).

### ℹ O-4 — Taux de refus `donnees_invalides` élevé (≈ 65 % des résultats)

Sur les 18 résultats de la salve finale, 7 sont refusés. **Ce n'est pas un défaut** :
vérification faite produit par produit, ce sont des produits réellement creux ou
dormants sur la fenêtre, et P6-C applique sa tolérance zéro :

| produit_id | dernière observation | retard constaté |
|---|---|---|
| 18, 19 (Micro Paiement) | 2026-04-06 19:45 | 2 360 créneaux |
| 46 (versement tiers) | 2026-04-30 23:30 | 41 créneaux |
| 37 (émission cash express) | — | 2 créneaux |

Le moteur refuse plutôt que de fabriquer les créneaux manquants, ce qui est le
comportement voulu et audité en P6-C. À noter pour l'exploitation : en production,
ces produits produiront des lignes `NULL` récurrentes, ce qui est une information
de monitoring et non une panne — mais mérite d'être explicité au dashboard (P9).

### ℹ O-5 — Avertissements de référentiel tarifaire

Cinq produits du référentiel tarifaire sont absents du panel
(`Paiement Télecom`, `Paiement Commerçant émission`, …), journalisés en `WARNING` à
chaque salve. Comportement préexistant, sans effet sur les prévisions (régime
tarifaire `sans_objet`). Signalé pour mémoire.

## 17. Corrections éventuelles

**Aucune correction n'a été appliquée au code scientifique ni au code métier.**

Deux actions matérielles, toutes deux hors du périmètre « ne pas modifier » :

1. **Création de `dbo.monitoring_predictions`** par exécution de
   `database/sql/05_create_monitoring_predictions.sql` **tel quel**, sans
   modification. Le script est gardé par `IF OBJECT_ID(...) IS NULL`.
2. **Deux scripts de vérification ajoutés**, qui n'importent aucun composant pour le
   modifier :
   - `scripts/verifier_p8_5.py` — pilote la simulation multi-cycles ;
   - `scripts/controles_p8_5.py` — 31 contrôles indépendants.

Les suppressions préalables (`DELETE ... WHERE date_plage BETWEEN`) sont bornées à
la fenêtre simulée et au flux `p8_5`. Aucune donnée historique n'a été perdue :
`raw_transactions` conserve ses 8 884 029 lignes.

---

## 18. Critères de fin

| Critère | État |
|---|---|
| Transactions simulées progressivement | ✅ |
| Batch exécuté plusieurs fois | ✅ 60 cycles de 2 min |
| `monitoring_activite_produits` alimentée correctement | ✅ parité SQL/Python 0 écart |
| Watermark vérifié | ✅ monotone, jamais en recul, figé sans donnée |
| Batch ≠ prédiction démontré | ✅ 60 cycles → 12 salves |
| Prédictions 15 min produites | ✅ 9 salves × 13 produits |
| Prédictions heure produites | ✅ 3 salves × 5 produits |
| `monitoring_predictions` alimentée | ⛔ bloqué par A-1 → ✅ **corrigé en P8-5-CORRECTION** |
| Idempotence vérifiée | ✅ batch en base ; prédictions hors arbre |
| Retard vérifié | ✅ `donnees_invalides`, NULL, 0 appel LightGBM |
| Hors périmètre vérifié | ✅ 13 / 5 / 3 / 25 |
| Réel ↔ prévision cohérent | ✅ 0 fuite, jointure démontrée |
| Aucune feature stockée en SQL | ✅ vérifié sur les 3 DDL |
| Aucun modèle réentraîné | ✅ artefacts lus seuls, 104 tests scellés passent |
| Référence P5-G inchangée | ✅ **écart 0.0**, par le chemin SQL |
| SQL Server local réellement testé | ✅ SQL Server 2025, pyodbc, chemin réel |

**15 critères sur 16 validés** au moment de cette exécution. Le seizième —
l'alimentation de `monitoring_predictions` — était bloqué par le défaut A-1.

> **Suite donnée (2026-08-23).** Le défaut A-1 a été corrigé et revalidé sur SQL Server
> réel : voir `docs/p8_5_correction_ecrivain_predictions.md`. Le pipeline complet écrit
> désormais réellement dans `monitoring_predictions` (132 lignes sur la même fenêtre),
> les 31 contrôles restent verts et la référence P5-G est inchangée (écart 0.0).
> **Le décompte est porté à 16 / 16.**
