# Source des transactions — `dbo.raw_transactions`

Première brique du pipeline de production :

```
data/raw/MyWafacash.csv  ->  dbo.raw_transactions  (base locale MyWafacash_Dev)
```

Cette table simule la **future table de transactions de production**. Elle est
conçue pour être remplacée, à terme, par la vraie source SQL Server sans que le
reste du pipeline change : seuls les paramètres de connexion bougeront.

> **Aucun modèle, feature ou artefact ML n'est concerné par cette étape.**
> `src/inference/`, `src/features/`, `models/` et `models_saved/` sont
> strictement inchangés. Aucune feature n'est calculée en SQL.

---

## 1. Structure réelle de `MyWafacash.csv`

Profilage exhaustif (lecture intégrale du fichier, pas d'échantillon) :

| Propriété | Valeur |
|---|---|
| Taille | 801 282 340 octets (~801 Mo) |
| Lignes de données | **8 884 029** (+ 1 ligne d'en-tête) |
| Colonnes | **5** |
| Séparateur | `;` |
| Encodage | UTF-8 **avec BOM** (`utf-8-sig`) |
| Valeurs manquantes | **0**, sur les 5 colonnes |

### Colonnes

| # | Nom | Contenu observé | Cardinalité / bornes |
|---|---|---|---|
| 1 | `MN_ref_op` | Référence d'**opération**, texte | longueur **24** pour 100 % des lignes ; 8 883 629 valeurs distinctes |
| 2 | `MN_date_op` | Horodatage `YYYY-MM-DD HH:MM:SS` | 100 % conformes au format ; aucune fraction de seconde |
| 3 | `MN_id_carte` | Identifiant du support/porteur | longueur **19** pour 100 % des lignes |
| 4 | `Libelle_service_B3G` | **Libellé produit** | **46** valeurs distinctes |
| 5 | `MN_montant_source_M` | Montant | `[-7.00 ; 351 800.00]`, somme `4 321 488 829.44` |

Extrait :

```
MN_ref_op;MN_date_op;MN_id_carte;Libelle_service_B3G;MN_montant_source_M
WFCMAR202607273593440681;2026-07-27 23:59:34;WF23073154539269042;mobile to mobile emission;30.0
WFCMAR202607273593444254;2026-07-27 23:59:34;WF26204115139824427;mobile to mobile réception  ;30.0
```

### Bornes temporelles

```
2025-01-01 00:01:00   ->   2026-07-27 23:59:34
```

Le fichier est trié par date **décroissante** (la ligne 1 est la plus récente).

### Colonne produit

`Libelle_service_B3G`, **46 modalités**. **Il n'existe aucun `produit_id` dans
le CSV** — voir §3.

Quatre libellés portent un **espace final** (ou double espace) significatif pour
la comparaison littérale :

```
'mobile to mobile réception  '   (deux espaces)
'versement propre '
'distribution cash express '
'Extourne '
```

### Colonnes identifiantes — constat central

`MN_ref_op` **n'est pas une clé de ligne** :

- 8 883 629 valeurs distinctes pour 8 884 029 lignes ;
- **400 références portent exactement 2 lignes** ;
- **0 doublon de ligne complète** (5-uplet).

Inspection de ces 400 collisions : ce sont soit les **deux jambes** d'une même
opération (émission/réception), soit une opération et son **Extourne**
ultérieure.

```
WFCMAR009901049290758781 | 2026-04-06 00:14:18 | Alimentation Détaillant émission Tiers  | 50.0
WFCMAR009901049290758781 | 2026-04-06 00:14:18 | Alimentation Détaillant réception Tiers | 50.0

WFCMAR202604082400141020 | 2026-04-08 12:40:01 | mobile to mobile réception | 2000.0
WFCMAR202604082400141020 | 2026-04-10 22:04:53 | Extourne                   | 4168.0
```

`MN_ref_op` désigne donc l'**opération**, pas la ligne. La seule clé logique
disponible est le **5-uplet complet**, qui lui est unique sur tout le fichier.

### Les 46 produits

| Produit | Lignes |
|---|---|
| retrait | 2 172 623 |
| Virement reçu | 2 163 265 |
| mobile to mobile réception␣␣ | 1 388 636 |
| mobile to mobile emission | 1 388 634 |
| versement propre␣ | 1 038 369 |
| payement binga | 128 231 |
| Paiment facture | 126 935 |
| CMI TO WALLET | 101 145 |
| mobile to mobile Réception Confrère | 87 975 |
| versement tiers | 86 527 |
| mobile to mobile emission Confrère | 65 900 |
| Micro Paiement - Paiement commerçant Emission | 25 366 |
| Micro Paiement - Paiement commerçant Réception | 25 366 |
| emission cash express | 20 195 |
| Virement émis vers AWB | 11 694 |
| Virement émis vers un confrère | 11 225 |
| resiliation | 9 992 |
| Alimentation carte Floussy Propre | 7 439 |
| distribution cash express␣ | 5 966 |
| Paiement commerçant réception | 3 928 |
| Paiement Commerçant emission | 3 928 |
| Extourne␣ | 3 083 |
| Prélèvement CNSS | 2 369 |
| Annulation cash express | 1 789 |
| Paiement Télecom | 913 |
| Alimentation Détaillant réception | 387 |
| Alimentation Détaillant émission | 387 |
| Retour Cash Express | 339 |
| Paiement Vignette | 333 |
| Paiement Commerçant emission Confrère | 216 |
| Retrait Détaillant réception | 184 |
| Retrait Détaillant émission | 184 |
| Alimentation carte Floussy Tier | 147 |
| MINTROUTE | 84 |
| Commerçant to commerçant réception | 66 |
| Commerçant to commerçant emission | 66 |
| Paiement commerçant réception Confrère | 41 |
| Transfert Wafacash | 26 |
| CTM | 22 |
| Alimentation Détaillant émission Tiers | 17 |
| Alimentation Détaillant réception Tiers | 16 |
| CASH IN EMISSION | 7 |
| CASH IN RECEPTION | 6 |
| Réception de Regul | 6 |
| Micro Paiement - Commerçant to commerçant Réc | 1 |
| Micro Paiement - Commerçant to commerçant Emission | 1 |

(`␣` marque un espace final présent dans la donnée.)

---

## 2. Confrontation à l'existant

| Élément inspecté | Constat | Décision |
|---|---|---|
| `config/config.yaml` | déclare `fichier_source`, `separateur: ";"`, `encoding: "utf-8-sig"`, et le mapping `date: MN_date_op` / `produit: Libelle_service_B3G` | **cohérent** — conventions reprises telles quelles |
| `src/data/aggregation.py` | normalise les libellés par `.str.strip()`, à l'**agrégation** | **conservé en aval** — la source reste brute (voir §4) |
| `src/inference/contrat_donnees.py` | contrat `produit` / `slot_start` / `nbre_transaction` | **hors périmètre** — il consomme la table *agrégée*, pas `raw_transactions` |
| `src/data/adaptateur_sql.py` | traduit `monitoring_activite_produits` vers le contrat | **hors périmètre**, non modifié |
| `database/connection.py` | **fichier vide** | remplacé par `database/connexion.py` |
| `scripts/load_csv_to_sql.py` | chargeur `executemany`, avec un `ROWS_ALREADY_LOADED = 10_000` **codé en dur** | **non réutilisé** — voir ci-dessous |
| `scripts/test_sql_connection.py` | test de connexion ad hoc | remplacé par la config par variables d'environnement |
| base `MyWafacash_Dev` | **existait déjà**, avec `raw_transactions` (8 884 029 lignes) | **données correctes, structure inadaptée** — voir ci-dessous |

### Pourquoi l'ancien chargeur n'est pas réutilisé

`scripts/load_csv_to_sql.py` n'est **pas idempotent** : il ne fait qu'un
`INSERT`, et gère le rejeu en sautant un nombre de lignes *codé en dur*
(`ROWS_ALREADY_LOADED = 10_000`). Toute réexécution duplique la table. Il ne
crée ni la base, ni la table, et ne valide rien. Il est incompatible avec
l'objectif « simulation de lots idempotents » de l'étape 7.

### Sort de l'ancienne table

L'ancienne `dbo.raw_transactions` contenait des données **fidèles** (comptages,
46 produits, bornes et somme des montants vérifiés identiques au CSV), mais une
structure inadaptée :

- **aucune clé, aucun index** (tas pur) → rechargement = duplication ;
- **aucun suivi de lot** → impossible de simuler l'arrivée progressive ;
- types surdimensionnés (`nvarchar(200)` pour un champ de longueur 24) ;
- collation **`French_CI_AS`** sur le libellé produit → un `GROUP BY` y
  confondrait deux produits ne différant que par la casse ou les accents.

Elle a été **renommée `dbo.raw_transactions_ancienne_v0`** (et non supprimée),
puis la nouvelle table a été créée et rechargée depuis le CSV.

---

## 3. Décision sur `produit_id` — **non ajouté**

`produit_id` **n'est pas** dans `raw_transactions`. Justification :

1. **Le CSV n'en contient aucun.** La seule désignation produit est le libellé
   texte. La règle « `raw_transactions` = même structure logique que le CSV »
   l'exclut donc.
2. **Aucun mapping n'est deviné.** `data/referentiel/produits.csv` reste le
   référentiel projet (`produit_id -> produit`). Il a été confronté à la source :
   **46 ↔ 46, bijection exacte, le seul écart étant l'espace final** (le
   référentiel stocke les libellés déjà `strip()`és). Aucun produit orphelin de
   part et d'autre.
3. **La jointure appartient à l'étape suivante.** C'est lors de la construction
   de `monitoring_activite_produits` que le libellé sera résolu en `produit_id`,
   là où le `strip()` est déjà la convention établie.

Introduire `produit_id` ici figerait une correspondance dans la source elle-même
et ferait diverger la table locale de la future table réelle.

---

## 4. Structure SQL retenue

Fichier : [database/sql/01_create_raw_transactions.sql](../database/sql/01_create_raw_transactions.sql)

```sql
CREATE TABLE dbo.raw_transactions
(
    MN_ref_op            char(24)       COLLATE Latin1_General_BIN2 NOT NULL,
    MN_date_op           datetime2(0)   NOT NULL,
    MN_id_carte          char(19)       COLLATE Latin1_General_BIN2 NOT NULL,
    Libelle_service_B3G  nvarchar(60)   COLLATE Latin1_General_BIN2 NOT NULL,
    MN_montant_source_M  decimal(12, 2) NOT NULL,

    _row_id              bigint         IDENTITY(1,1) NOT NULL,
    _hash_ligne          binary(32)     NOT NULL,
    _batch_id            varchar(64)    NOT NULL,
    _chargee_le          datetime2(3)   NOT NULL DEFAULT (SYSUTCDATETIME()),

    CONSTRAINT PK_raw_transactions      PRIMARY KEY NONCLUSTERED (_row_id),
    CONSTRAINT UQ_raw_transactions_hash UNIQUE      NONCLUSTERED (_hash_ligne)
);

CREATE CLUSTERED    INDEX IX_raw_transactions_date_op      ON dbo.raw_transactions (MN_date_op);
CREATE NONCLUSTERED INDEX IX_raw_transactions_produit_date ON dbo.raw_transactions (Libelle_service_B3G, MN_date_op);
CREATE NONCLUSTERED INDEX IX_raw_transactions_batch        ON dbo.raw_transactions (_batch_id);
```

### Justification de chaque type

| Colonne | Type | Pourquoi |
|---|---|---|
| `MN_ref_op` | `char(24)` | longueur **constante 24** sur 100 % des lignes ; `char` évite les 2 octets de préfixe de `varchar`. Jeu strictement ASCII → pas de `nvarchar` |
| `MN_date_op` | `datetime2(0)` | format à la **seconde pleine**, aucune fraction observée. `datetime2(0)` (6 octets) plutôt que `datetime` (précision 3,33 ms, plage 1753+) ou `datetime2(7)` (inutilement large). **Naïf, sans fuseau** — le CSV n'en porte aucun |
| `MN_id_carte` | `char(19)` | longueur **constante 19**, ASCII |
| `Libelle_service_B3G` | `nvarchar(60)` | contient des **accents** (`Prélèvement`, `Confrère`) → `nvarchar` obligatoire. Max observé 50 caractères, 60 laisse une marge sans troncature silencieuse |
| `MN_montant_source_M` | `decimal(12,2)` | valeurs monétaires : `decimal` et **jamais `float`** (arrondi non exact). 2 décimales suffisent (max observé 2) ; 12 chiffres couvrent largement le max `351 800.00` et la somme |

### Nullabilité

**Toutes les colonnes du CSV sont `NOT NULL`** : le profilage a mesuré **0 valeur
manquante** sur les 5 colonnes, sur les 8 884 029 lignes. Déclarer `NULL` aurait
laissé passer silencieusement une future source dégradée.

### Collation binaire

`Latin1_General_BIN2` sur `MN_ref_op`, `MN_id_carte` et surtout
`Libelle_service_B3G`. La collation par défaut de la base (`French_CI_AS`) est
insensible à la casse et aux accents : un `GROUP BY Libelle_service_B3G`
**fusionnerait** deux libellés distincts. Le libellé étant la clé métier du
produit, le comptage SQL doit être identique au comptage `pandas` — la collation
binaire le garantit. *(Vérification : les 46 produits sont bien 46 sous les deux
collations aujourd'hui ; le risque est **latent**, la collation binaire le ferme.)*

### Clé primaire — pourquoi une clé technique

Le CSV **ne fournit aucun identifiant de ligne** (`MN_ref_op` est une référence
d'*opération*, non unique). Plutôt que d'**inventer** un identifiant métier, la
table porte :

- `_row_id` : `IDENTITY`, clé de surrogation **purement technique** ;
- `_hash_ligne` : **SHA-256 du 5-uplet CSV brut**, sous contrainte `UNIQUE`.
  C'est cette contrainte — et non la discipline du script — qui **porte
  l'idempotence**.

L'empreinte est calculée **en Python sur les valeurs texte d'origine**, donc
indépendante de la collation et du typage SQL.

### Ce qui n'a **pas** été ajouté

Aucune feature, aucune colonne dérivée (pas de `date`, `heure`, `slot`,
`jour_semaine`…), aucun `produit_id`, aucune correction de données. Les libellés
gardent leurs **espaces finaux**, les montants leur **signe négatif**.

Les 4 colonnes techniques sont **préfixées `_`** — convention qui les distingue
sans ambiguïté des colonnes de la source réelle. Un test verrouille cette règle.

---

## 5. Base locale

- Instance : `localhost\SQLEXPRESS` (déjà en service)
- Base : **`MyWafacash_Dev`** (préexistante, réutilisée)
- Tables : `dbo.raw_transactions`, `dbo.chargement_batches` (journal des lots)

La connexion est centralisée dans
[database/connexion.py](../database/connexion.py) et **surchargeable par
variables d'environnement**, pour que la bascule vers la base réelle ne demande
aucune modification de code :

```
MYWAFACASH_SQL_SERVER      (défaut : localhost\SQLEXPRESS)
MYWAFACASH_SQL_DATABASE    (défaut : MyWafacash_Dev)
MYWAFACASH_SQL_DRIVER      (défaut : ODBC Driver 18 for SQL Server)
MYWAFACASH_SQL_USER        (si absent : authentification Windows)
MYWAFACASH_SQL_PASSWORD
```

---

## 6. Méthode de chargement

Script : [scripts/charger_raw_transactions.py](../scripts/charger_raw_transactions.py)

Un `executemany` ligne à ligne sur 8,88 M lignes prend des heures. La méthode
retenue est adaptée au volume :

1. la tranche de CSV demandée est réécrite en fichier temporaire UTF-8 sans BOM,
   avec une **6ᵉ colonne : le SHA-256 des 5 champs**, calculé en Python.
   Séparateurs `U+001F` / `U+001E` — caractères de contrôle qui **ne peuvent pas
   apparaître dans les données**, donc aucun conflit avec `;` ou un guillemet ;
2. `BULK INSERT` charge ce fichier dans une table de **staging** ;
3. un unique `INSERT … WHERE NOT EXISTS` déverse le staging vers la cible :
   - `ROW_NUMBER() … PARTITION BY _hash_hex` dédoublonne **à l'intérieur** du lot,
   - `NOT EXISTS` écarte ce qui est **déjà en base**.

   Les deux sont nécessaires : sans le premier, un lot auto-dupliqué violerait la
   contrainte d'unicité ;
4. le lot est journalisé dans `dbo.chargement_batches` (lignes lues, insérées,
   fenêtre temporelle couverte) ;
5. le staging et le fichier temporaire sont supprimés dans un `finally`.

Un garde-fou vérifie que le nombre de lignes arrivées en staging **égale** le
nombre de lignes préparées, et l'en-tête du CSV est comparé aux 5 noms attendus
(échec immédiat si la source change de forme).

---

## 7. Simulation de l'arrivée progressive

Le chargement est **découpable en lots** par `--debut` / `--lignes`, chaque lot
portant un `--batch-id` :

```bash
python -m scripts.charger_raw_transactions --batch-id lot1 --lignes 1000000
python -m scripts.charger_raw_transactions --batch-id lot2 --debut 1000000 --lignes 500000
python -m scripts.charger_raw_transactions --batch-id lot3 --debut 1500000 --lignes 500000
```

**L'idempotence est garantie par le contenu**, pas par la position :

- rejouer un lot identique insère **0 ligne** ;
- un lot **chevauchant** n'insère que sa partie nouvelle ;
- aucun `TRUNCATE`, aucune recréation de la table.

Vérifié en conditions réelles (§8).

> L'agrégation `monitoring_activite_produits` n'est **pas** abordée à cette
> étape, conformément à la consigne.

---

## 8. Validations réalisées

Tests : [tests/test_raw_transactions_sql.py](../tests/test_raw_transactions_sql.py)
— reproductibles, et **ignorés proprement** (skip) si SQL Server est absent.

Les valeurs de référence sont **recalculées depuis le CSV** à chaque exécution,
jamais codées en dur : un test comparant la base à des constantes figées ne
détecterait pas un rechargement partiel.

| # | Contrôle | Test |
|---|---|---|
| 1 | 5 colonnes du CSV présentes, typées, `NOT NULL` | `test_structure_colonnes_csv_preservees` |
| 1b | aucune colonne métier ajoutée, pas de `produit_id` | `test_structure_aucune_colonne_metier_ajoutee` |
| 1c | collation binaire sur le libellé | `test_collation_binaire_sur_le_libelle` |
| 2 | nombre de lignes CSV = SQL | `test_nombre_de_lignes_identique_au_csv` |
| 3 | 46 produits distincts | `test_46_produits_presents` |
| 3b | comptage **par produit** identique au CSV | `test_comptage_par_produit_identique_au_csv` |
| 3c | espaces finaux **non** nettoyés | `test_espaces_finaux_des_libelles_conserves` |
| 3d | bijection avec le référentiel après `strip()` | `test_correspondance_avec_le_referentiel_produits` |
| 4 | bornes temporelles identiques | `test_bornes_temporelles_identiques_au_csv` |
| 5 | horodatages non corrompus (0 fraction, 0 hors plage) | `test_horodatages_non_corrompus` |
| 5b | répartition **horaire** identique (détecte un décalage de fuseau) | `test_repartition_horaire_identique_au_csv` |
| 6 | somme / min / max des montants identiques | `test_agregats_montants_identiques_au_csv` |
| 6b | montants négatifs conservés | `test_montants_negatifs_conserves` |
| 7 | 0 doublon de 5-uplet | `test_aucun_doublon_de_ligne_complete` |
| 7b | `MN_ref_op` non unique = 400, constat verrouillé | `test_mn_ref_op_non_unique_est_attendu` |
| 7c | contrainte d'unicité présente | `test_contrainte_unicite_du_hash_presente` |
| 7d | hash **recalculable** depuis les colonnes | `test_hash_recalculable_depuis_les_colonnes` |
| 8 | réinjection du même lot → 0 ligne | `test_rejeu_du_meme_lot_n_ajoute_rien` |
| 9 | lot chevauchant → 0 doublon | `test_lot_chevauchant_n_insere_que_le_nouveau` |
| 10 | journal des lots cohérent avec la table | `test_journal_des_lots_coherent` |

Exécution :

```bash
venv\Scripts\python.exe -m pytest tests/test_raw_transactions_sql.py -v
```

---

## 9. Reproduire l'installation

```bash
# 1. prérequis : SQL Server Express + ODBC Driver 18 + pyodbc
venv\Scripts\pip.exe install pyodbc

# 2. chargement complet (crée la base, les tables, puis charge)
venv\Scripts\python.exe -m scripts.charger_raw_transactions --batch-id historique_complet

# 3. validation
venv\Scripts\python.exe -m pytest tests/test_raw_transactions_sql.py -v
```

Ou, pour simuler une alimentation par lots, voir §7.

---

## 10. À confirmer avec l'encadrant

Ces points dépendent de la **vraie base SQL Server** et ne sont **pas déductibles
du CSV**. Ils n'ont pas été tranchés.

1. **`MN_ref_op` est-il unique dans la table réelle ?** Dans le CSV, non
   (400 collisions). Si la table réelle porte une clé primaire (un `id`
   d'opération, ou `MN_ref_op` + un discriminant de jambe), il faudra
   l'adopter à la place de `_hash_ligne`. **À CONFIRMER.**

2. **Fuseau horaire de `MN_date_op`.** Le CSV ne porte aucune information de
   fuseau ; la colonne est stockée **naïve**. Si la source réelle est en UTC
   alors que le métier raisonne en heure du Maroc, une conversion sera
   nécessaire — et elle décalerait tous les créneaux. **À CONFIRMER.**

3. **Précision réelle de l'horodatage.** Aucune fraction de seconde dans le CSV,
   d'où `datetime2(0)`. Si la source réelle porte des millisecondes, il faudra
   `datetime2(3)`. **À CONFIRMER.**

4. **Longueurs de `MN_ref_op` (24) et `MN_id_carte` (19).** Constantes dans le
   CSV, d'où `char`. Si la table réelle autorise des longueurs variables,
   repasser en `varchar`. **À CONFIRMER.**

5. **Signification des montants négatifs** (min `-7.00`). Conservés tels quels,
   sans correction. **À CONFIRMER.**

6. **Le CSV est-il un extrait complet ou filtré ?** Le fichier est trié par date
   décroissante et s'arrête au 2026-07-27. Si des colonnes existent dans la
   table réelle sans figurer dans l'extrait (statut, agence, canal…), la
   structure devra être étendue. **À CONFIRMER.**

7. **Libellés à espace final** (`'versement propre '`, `'Extourne '`…) :
   artefact d'export ou valeur réelle en base ? Ils sont conservés bruts, le
   `strip()` restant à l'agrégation. **À CONFIRMER.**

---

## 11. Fichiers créés / modifiés

**Créés**

| Fichier | Rôle |
|---|---|
| `database/sql/01_create_raw_transactions.sql` | DDL de la table source |
| `database/sql/02_create_chargement_batches.sql` | DDL du journal des lots |
| `database/connexion.py` | connexion centralisée, surchargeable par environnement |
| `scripts/charger_raw_transactions.py` | chargement idempotent par lots |
| `tests/test_raw_transactions_sql.py` | suite de validation |
| `docs/source_transactions.md` | le présent document |

**Modifiés** — aucun fichier existant du pipeline.

**En base** : `dbo.raw_transactions` recréée ; l'ancienne version conservée sous
`dbo.raw_transactions_ancienne_v0` (à supprimer une fois la nouvelle validée).

**Non réutilisés** (laissés en place, remplacés) : `scripts/load_csv_to_sql.py`,
`scripts/test_sql_connection.py`, `database/connection.py` (vide).

---

## 12. Périmètre ML — non touché

Confirmation explicite. **Aucune** modification de :

- `src/inference/predictor.py`, `features_inference.py`, ni aucun autre module
  de `src/inference/` ;
- `src/features/`, `src/models/` ;
- `models/`, `models_saved/`, `mlruns/` — aucun artefact, aucun réentraînement ;
- `config/config.yaml`, `config/hyperparametres_optimises.yaml`,
  `config/routage_produits.yaml` ;
- `data/raw/MyWafacash.csv`, laissé **strictement intact** ;
- `data/referentiel/produits.csv`, **lu** en vérification, jamais écrit.

Aucune feature n'est calculée en SQL. `monitoring_activite_produits` n'est pas
créée. Aucun dashboard n'est créé.
