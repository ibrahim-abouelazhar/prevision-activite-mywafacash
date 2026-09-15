# Manuel de mise en service — MyWafacash

> **Guide rapide.** Pour les procédures détaillées, les explications techniques
> et le dépannage approfondi, voir **`INSTALLATION_ET_EXPLOITATION.md`**.

---

## 1. Objectif

Le système prévoit le **nombre de transactions par produit**, à partir des
transactions déjà présentes en base. Il agrège l'activité en continu, produit
des prévisions, et les restitue dans un dashboard.

Ce manuel répond à une seule question : *j'ai reçu le projet, que dois-je
fournir, installer, lancer et vérifier pour le mettre en service ?*

---

## 2. Vue d'ensemble

```
        Source des transactions            (table SQL)
                   |
        Agrégation historique (backfill)   scripts/agreger_historique.py
                   |
        Contrôle de couverture             requêtes SQL en lecture seule
                   |
        Worker temps réel                  scripts/worker_temps_reel.py
                   |                       (agrège + prédit, 1 cycle / 2 min)
                   |
        API Flask                          127.0.0.1:5000
                   |
        Dashboard Flask                    127.0.0.1:8050


   À PART, une fois par jour :
        Prévision quotidienne              deploy\prevoir_jour.bat
        3 produits, maille jour, tâche planifiée Windows

   À PART, périodiquement :
        Profils produits                   scripts/alimenter_profils.py
```

---

## 3. AVANT DE COMMENCER — informations à fournir

| Élément | Valeur à fournir |
|---|---|
| Serveur SQL | `<SERVEUR_SQL>` — instance qui héberge la base |
| Base SQL | `<BASE_SQL>` — base dédiée, **créée au préalable** |
| Scénario de source | **A** : charger `MyWafacash.csv` dans `dbo.raw_transactions` · **B** : pointer une table métier existante |
| Table source (scénario B) | `<BASE>.<SCHEMA>.<TABLE_SOURCE>` |
| Flux de production | `<FLUX_PRODUCTION>` — identifiant libre, **jamais `demo_p8_6a`** |
| Authentification | Windows intégrée (recommandé) ou compte SQL `<COMPTE_SQL>` / `<MOT_DE_PASSE>` |
| Compte de service | `<DOMAINE>\<COMPTE_DE_SERVICE>` — exécute la tâche planifiée |
| Chemins | `<CHEMIN_PROJET>`, `<CHEMIN_VENV>`, `<CHEMIN_LOGS>` |
| Dates du backfill | `--debut` / `--fin` — voir §10 |

> ### ⚠️ Sans configuration, le système démarre quand même — c'est le danger
>
> En l'absence de variables, le code retombe sur des valeurs de
> **développement** : serveur `localhost\SQLEXPRESS`, base `MyWafacash_Dev`,
> flux `demo_p8_6a`, architecture `historique`. **Aucune erreur n'est levée** :
> le dashboard affiche simplement des chiffres qui ne sont pas ceux de la
> production.

---

## 4. Prérequis

- **Python 3.12** (venv de référence : 3.12.7) — une version antérieure échoue à l'installation des dépendances
- **SQL Server**, avec une base dédiée déjà créée
- **ODBC Driver 18 for SQL Server** sur le serveur applicatif
- **SSMS ou `sqlcmd`** — quatre scripts SQL s'exécutent à la main (§7)
- **`curl`** — fourni par Windows 10+, sert aux vérifications de l'API
- **Windows** pour la prévision quotidienne (wrapper `.bat` + Planificateur)
- Droits : `CREATE TABLE` / `ALTER TABLE` à l'installation ; `INSERT` +
  `ADMINISTER BULK OPERATIONS` pour le chargement CSV (scénario A) ; lecture et
  écriture sur les tables de monitoring en exploitation

---

## 5. Configuration

Copier `deploy\.env.exemple` en `deploy\.env`, puis renseigner. **`deploy\.env`
ne doit jamais être versionné.**

Les variables doivent aussi être posées **dans l'environnement de chaque
processus** (worker, API) : le fichier `.env` ne sert qu'à la prévision
quotidienne.

| Variable | À renseigner |
|---|---|
| `MYWAFACASH_SQL_SERVER` | **Oui** — `<SERVEUR_SQL>` |
| `MYWAFACASH_SQL_DATABASE` | **Oui** — `<BASE_SQL>` |
| `MYWAFACASH_SQL_USER` / `_PASSWORD` | Non — laisser absentes pour l'authentification Windows |
| `MYWAFACASH_SQL_DRIVER` | Non — défaut `ODBC Driver 18 for SQL Server` |
| `MYWAFACASH_SQL_TABLE_SOURCE` | Scénario B uniquement — `<BASE>.<SCHEMA>.<TABLE_SOURCE>` |
| `MYWAFACASH_BATCH_FLUX` | **Oui** — `<FLUX_PRODUCTION>` |
| `MYWAFACASH_BATCH_ARCHITECTURE` | **Oui** — `temps_reel` |
| `MYWAFACASH_REFERENTIEL_SOURCE` | Non — défaut `auto` |
| `MYWAFACASH_PYTHON` | Seulement si le venv n'est pas dans `<CHEMIN_PROJET>\venv` |
| `MYWAFACASH_LOG_DIR` | Non — défaut `<CHEMIN_PROJET>\logs` |
| `MYWAFACASH_API_URL` / `_TIMEOUT` | Dashboard uniquement — défauts `http://127.0.0.1:5000` et `30` |

> ⚠️ Les valeurs `localhost\SQLEXPRESS`, `MyWafacash_Dev` et `demo_p8_6a` sont
> des valeurs de **développement / démonstration** et ne doivent pas être
> utilisées comme configuration de production.

**Deux variables méritent une attention particulière :**

- **`MYWAFACASH_BATCH_FLUX`** — son défaut est le flux de démonstration.
  `deploy\prevoir_jour.bat` refuse de démarrer sans elle, et refuse
  `demo_p8_6a` même fournie explicitement.
- **`MYWAFACASH_BATCH_ARCHITECTURE`** — son défaut est `historique`. Elle doit
  valoir `temps_reel`, sinon les composants lisent la mauvaise table d'état.
  **Le worker refuse de démarrer** si elle est absente ; **l'API, elle, ne
  refuse pas** et affiche silencieusement une couverture erronée.

---

## 6. Préparer l'environnement Python

Depuis `<CHEMIN_PROJET>` :

```bat
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
pip check
```

**Contrôle attendu après l'installation Python**

```bat
python -c "import pandas, numpy, lightgbm, pyodbc, flask, yaml; print('OK')"
```

Doit afficher `OK`. `pip check` ne doit signaler aucun conflit.

---

## 7. Installation SQL

### Obligatoire — à exécuter à la main, dans cet ordre

```bat
sqlcmd -S <SERVEUR_SQL> -d <BASE_SQL> -E -b -i database\sql\03_create_monitoring_activite_produits.sql
sqlcmd -S <SERVEUR_SQL> -d <BASE_SQL> -E -b -i database\sql\05_create_monitoring_predictions.sql
sqlcmd -S <SERVEUR_SQL> -d <BASE_SQL> -E -b -i database\sql\08_create_batch_temps_reel_etat.sql
```

### Facultatif

```bat
rem Non lue en architecture temps_reel ; à créer seulement pour garder
rem la possibilité de basculer vers l'architecture 'historique'.
sqlcmd -S <SERVEUR_SQL> -d <BASE_SQL> -E -b -i database\sql\04_create_batch_agregation_etat.sql
```

`dbo.batch_agregation_etat` est la table d'état de l'architecture **historique**.
Ce n'est pas une table périmée : elle reste la porte de sortie vers cette
architecture, et la **démonstration du §16 l'utilise**. Elle n'est simplement ni
lue ni alimentée tant que `MYWAFACASH_BATCH_ARCHITECTURE=temps_reel`, où c'est
`dbo.batch_temps_reel_etat` — alimentée par le worker — qui porte la couverture.

### Automatique — posées par des scripts Python

```bat
rem 05b — MIGRATION, exige que 05 soit déjà appliqué. Sur une base vierge elle
rem ne fait rien : 05 crée déjà la structure de la maille « jour ». Elle n'agit
rem que sur une base antérieure au support de cette maille.
python -m scripts.migrer_predictions_jour

rem 06
python -m scripts.creer_table_profils
```

- `01` et `02` sont créées automatiquement par le chargeur CSV (**scénario A uniquement**, §8)
- `07` est créée automatiquement par l'initialisation du référentiel (§9)

Toutes les DDL sont **rejouables sans effet** : un second passage n'efface rien.

### Contrôle attendu après l'installation SQL

```sql
SELECT name, create_date
FROM   sys.tables
WHERE  name IN ('raw_transactions', 'chargement_batches',
                'monitoring_activite_produits', 'batch_agregation_etat',
                'monitoring_predictions', 'monitoring_profils_produits',
                'ref_produits', 'batch_temps_reel_etat')
ORDER BY name;
```

Doivent être présentes **dans tous les cas** : `monitoring_activite_produits`,
`monitoring_predictions`, `monitoring_profils_produits`, `ref_produits`,
`batch_temps_reel_etat`.
En plus, **scénario A seulement** : `raw_transactions`, `chargement_batches`.
Facultative : `batch_agregation_etat`.

> Pour les détails et les dépendances entre objets, voir
> `INSTALLATION_ET_EXPLOITATION.md` §6.

---

## 8. Préparer la source de transactions

### Scénario A — charger `MyWafacash.csv`

> ### ⚠️ `data/raw/MyWafacash.csv` n'est PAS fourni dans le livrable
>
> Le fichier de données de production (~765 Mo) est exclu de la livraison. Il
> **doit être fourni par l'entreprise** si le scénario A est retenu ; sans lui,
> la commande ci-dessous s'arrête sur `CSV introuvable : ...\MyWafacash.csv`.
>
> **Si le fichier de données de production n'est pas fourni, le scénario B doit
> être utilisé**, avec une table métier existante configurée par
> `MYWAFACASH_SQL_TABLE_SOURCE`.
>
> Ne pas confondre avec `data/raw/demo_production_finale.csv`, qui *est* livré :
> il ne sert qu'à la démonstration du §16, jamais à une mise en service réelle.

```bat
python scripts\charger_raw_transactions.py --batch-id <IDENTIFIANT_DU_LOT>
```

Le fichier lu est `data\raw\MyWafacash.csv` par défaut ; `--csv <CHEMIN>` permet
d'en désigner un autre. Idempotent : rejouer un lot déjà chargé n'ajoute aucune
ligne. Crée aussi les tables `01` et `02`.

### Scénario B — table métier existante

> **C'est le scénario cible de la livraison.** Il branche le système sur la
> table de transactions déjà exploitée par l'entreprise : aucune donnée n'est
> recopiée, aucune table `raw_transactions` ni `chargement_batches` n'est créée,
> et il ne dépend d'aucun fichier absent du livrable.

```bat
set MYWAFACASH_SQL_TABLE_SOURCE=<BASE>.<SCHEMA>.<TABLE_SOURCE>
```

À vérifier avant de basculer :

| Point | Exigence |
|---|---|
| Colonne `MN_date_op` | **Obligatoire**, type `datetime` |
| Colonne `Libelle_service_B3G` | **Obligatoire**, chaîne |
| Colonne `_row_id` | **Facultative** — ni le backfill ni le worker n'en ont besoin |
| Noms de colonnes différents | Créer une **vue** qui les renomme, et pointer la vue |
| Forme du nom | `table`, `schema.table` ou `base.schema.table`, alphanumérique, sans crochets ni guillemets |
| Index | Sur `MN_date_op` — fortement recommandé |
| Latence d'alimentation | Si elle dépasse 30 min, relever `--fenetre-minutes` du worker |

`MN_ref_op`, `MN_id_carte` et `MN_montant_source_M` ne sont jamais lus.

### Contrôle attendu après la préparation de la source

```sql
SELECT COUNT(*)        AS lignes,
       MIN(MN_date_op) AS premiere,
       MAX(MN_date_op) AS derniere
FROM   dbo.raw_transactions;   -- ou <BASE>.<SCHEMA>.<TABLE_SOURCE> en scénario B
```

Remplacer le nom de table par celui réellement configuré. `premiere` et
`derniere` donnent directement les bornes à utiliser pour le backfill (§10).

En scénario A, le chargeur affiche en outre « lues / insérées / doublons
ignorés » et le total de la table.

---

## 9. Initialiser le référentiel

```bat
python -m scripts.initialiser_ref_produits --verifier-seulement
python -m scripts.initialiser_ref_produits
```

**Résultat attendu :** `dbo.ref_produits` contient **46 lignes**.

```sql
SELECT COUNT(*) AS n_produits FROM dbo.ref_produits;   -- doit valoir 46
```

> **Règle sur les libellés.** Le rapprochement source ↔ référentiel se fait
> après suppression des espaces de début et de fin. **Espaces de bord tolérés ;
> accents, casse et espaces intérieurs doivent correspondre au caractère près.**
> Un libellé inconnu fait échouer l'agrégation — c'est ce que le dry-run du §10.1
> sert à détecter.

---

## 10. Construire l'historique

### 10.1 Dry-run — toujours en premier

```bat
python -m scripts.agreger_historique --debut <AAAA-MM-JJ> --fin <AAAA-MM-JJ> ^
    --tranche-jours 7 --dry-run
```

Le dry-run lit et agrège réellement, mais **n'écrit rien**. C'est le seul moyen
de détecter un libellé produit inconnu avant d'engager quoi que ce soit.
Commencer par une semaine, puis élargir.

### 10.2 Backfill réel

```bat
python -m scripts.agreger_historique --debut <AAAA-MM-JJ> --fin <AAAA-MM-JJ> ^
    --tranche-jours 7
```

Le backfill **ne lit ni n'écrit aucun watermark** : il peut tourner sans
perturber un worker déjà en service. Compter environ **46 ms par ligne
d'agrégat** — le backfill d'un an peut durer plusieurs heures.

**Profondeur minimale : 93 jours.** La prévision quotidienne exige jusqu'à
93 jours connus (§14). En deçà, elle sortira en erreur chaque jour sans jamais
rien écrire.

### 10.3 Contrôle de couverture

```sql
SELECT niveau_agregation,
       COUNT(DISTINCT CAST(date_plage AS date)) AS jours_agreges,
       MIN(CAST(date_plage AS date))            AS premier_jour,
       MAX(CAST(date_plage AS date))            AS dernier_jour,
       DATEDIFF(day, MIN(CAST(date_plage AS date)),
                     MAX(CAST(date_plage AS date))) + 1 AS amplitude_jours
FROM   dbo.monitoring_activite_produits
GROUP BY niveau_agregation
ORDER BY niveau_agregation;
```

**`jours_agreges` doit être égal à `amplitude_jours`.** Tout écart signale des
journées jamais agrégées. La requête qui les localise une à une est dans
`INSTALLATION_ET_EXPLOITATION.md` §10.2.

### 10.4 Condition avant le Worker

Ces quatre points doivent être vrais **avant** de démarrer le worker :

- [ ] `jours_agreges` = `amplitude_jours`
- [ ] Aucune journée manquante
- [ ] Les produits 7, 28 et 33 couvrent leurs seuils (7 / 56 / 93 jours)
- [ ] `dbo.batch_temps_reel_etat` ne contient pas déjà `<FLUX_PRODUCTION>`

---

## 11. Démarrer le Worker

> ### ⚠️ NE JAMAIS DÉMARRER LE WORKER AVANT QUE LE BACKFILL SOIT TERMINÉ ET LA COUVERTURE CONTRÔLÉE
>
> Le premier cycle réussi fait **sauter la couverture par-dessus tout ce qui
> n'a jamais été lu** : les créneaux manquants sont alors présentés comme
> « mesurés à zéro », sans aucune erreur. **Après tout arrêt de plus de
> 30 minutes, relancer un backfill sur la période non couverte avant de
> redémarrer.** Détail : `INSTALLATION_ET_EXPLOITATION.md` §11.

```bat
set MYWAFACASH_BATCH_ARCHITECTURE=temps_reel
set MYWAFACASH_BATCH_FLUX=<FLUX_PRODUCTION>
set MYWAFACASH_SQL_SERVER=<SERVEUR_SQL>
set MYWAFACASH_SQL_DATABASE=<BASE_SQL>

python scripts\worker_temps_reel.py --flux <FLUX_PRODUCTION>
```

- `--flux` est **obligatoire** et doit être identique à `MYWAFACASH_BATCH_FLUX`
- `MYWAFACASH_BATCH_ARCHITECTURE=temps_reel` est **obligatoire** : sans elle le worker refuse de démarrer
- **Cadence : un cycle toutes les 2 minutes**, sur une grille fixe ; chaque cycle relit les 30 dernières minutes
- Arrêt propre par **Ctrl+C**. Mise en service possible par NSSM ou le Planificateur, en mode « redémarrer en cas d'échec »

**Contrôle immédiatement après démarrage :**

```sql
SELECT flux, derniere_borne_fin, derniere_execution, statut, message,
       cycles_executes, transactions_traitees
FROM   dbo.batch_temps_reel_etat
ORDER BY flux;
```

Attendu : `statut = 'ok'`, `message` à `NULL`, `derniere_borne_fin` proche de
l'heure courante, `cycles_executes` qui progresse.

> Un worker tué ne peut pas écrire son échec : c'est le couple
> **`(statut, derniere_execution)`** qui fait foi, pas `statut` seul.

---

## 12. Démarrer l'API

```bat
set MYWAFACASH_BATCH_ARCHITECTURE=temps_reel
set MYWAFACASH_BATCH_FLUX=<FLUX_PRODUCTION>
set MYWAFACASH_SQL_SERVER=<SERVEUR_SQL>
set MYWAFACASH_SQL_DATABASE=<BASE_SQL>

python -m src.api.app
```

Écoute sur **`http://127.0.0.1:5000`**, en lecture seule.

> ⚠️ **L'adresse `127.0.0.1` et le port `5000` sont codés en dur** dans
> `src/api/app.py`. Aucune variable ne les rend configurables : les changer
> demande une modification de code ou un reverse-proxy en amont.

**Vérification — le contrôle le plus rentable de toute l'installation :**

```bat
curl http://127.0.0.1:5000/api/sante
curl "http://127.0.0.1:5000/api/etat-batch"
```

`/api/etat-batch` doit renvoyer :

```json
{ "flux": "<FLUX_PRODUCTION>", "watermark": "...", "architecture": "temps_reel" }
```

| Clé | Attendu | Si ce n'est pas le cas |
|---|---|---|
| `flux` | `<FLUX_PRODUCTION>` | `demo_p8_6a` ⇒ la variable n'est pas posée **dans ce processus** |
| `architecture` | `temps_reel` | l'API lit la mauvaise table d'état |
| `watermark` | progresse d'un appel à l'autre | `null` ⇒ aucune période ne peut être affirmée traitée |

L'API imprime aussi au démarrage le serveur, la base et les tables interrogées :
les lire confirme qu'on interroge la bonne base.

---

## 13. Démarrer le Dashboard

```bat
python -m dashboard.app
```

Écoute sur **`http://127.0.0.1:8050`**. **L'API doit tourner avant.**

> ⚠️ **Le port `8050` est lui aussi codé en dur** dans `dashboard/app.py`.

Le dashboard n'ouvre **aucune connexion SQL** : son seul chemin vers la donnée
est HTTP, vers l'API. Il ne porte donc aucune variable `MYWAFACASH_SQL_*` ni
`MYWAFACASH_BATCH_*`.

**Vérification :** ouvrir `http://127.0.0.1:8050` dans un navigateur ; la page
doit se charger et afficher des données.

---

## 14. Prévision quotidienne

Tâche **distincte** du worker : 3 produits, maille jour, une exécution par jour.

### Configuration

```bat
copy deploy\.env.exemple deploy\.env
rem puis renseigner au minimum MYWAFACASH_BATCH_FLUX,
rem MYWAFACASH_SQL_SERVER et MYWAFACASH_SQL_DATABASE
```

`MYWAFACASH_BATCH_ARCHITECTURE=temps_reel` est posée par le wrapper si elle est
absente ; toute autre valeur le fait refuser.

### Vérifier les seuils avant la première activation

```bat
rem Lecture seule — affiche la colonne « connus » de chaque produit
python scripts\prevoir_jour.py --flux <FLUX_PRODUCTION>
```

| Produit | Stratégie | Seuil |
|---|---|---|
| 7 — Annulation cash express | `mm7` | **≥ 7 jours connus** |
| 28 — Retour Cash Express | `mm56` | **≥ 56 jours connus** |
| 33 — Virement reçu | `regle_paie` | **≥ 93 jours connus** (93, pas 90) |

Si un seul produit est en dessous, **rien n'est écrit pour aucun des trois**.

### Exécution réelle, puis tâche planifiée

```bat
deploy\prevoir_jour.bat
echo Code retour : %ERRORLEVEL%
```

Éditer ensuite `deploy\MyWafacash-PrevisionJour.xml` — trois valeurs à
substituer : `<UserId>`, `<Command>`, `<WorkingDirectory>` — puis :

```bat
schtasks /Create /XML deploy\MyWafacash-PrevisionJour.xml /TN "MyWafacash - Prevision Jour"
schtasks /Query  /TN "MyWafacash - Prevision Jour" /V /FO LIST
schtasks /Run    /TN "MyWafacash - Prevision Jour"
```

**Heure retenue : 06:30, tous les jours.** Une relance manuelle est sans danger
(écriture idempotente).

### Codes retour

| Code | Signification | Action |
|---|---|---|
| `0` | Prévisions produites et persistées | — |
| `1` | **Refus métier** — historique insuffisant. Rien n'a été écrit. Ce n'est pas une panne. | Compléter le backfill |
| `2` | **Erreur de configuration** — flux, architecture, connexion. Rien n'a été lu ni écrit. | Corriger `deploy\.env` |

---

## 15. Profils produits

> **Ce n'est pas un prérequis de mise en service.** Le worker, l'API, le
> dashboard et la prévision quotidienne fonctionnent tous sans profils. Seule la
> **table** doit exister ; tant qu'elle est vide, la courbe de profil du
> dashboard est simplement absente, sans erreur.

```bat
rem Création de la table (déjà faite au §7)
python -m scripts.creer_table_profils

rem Simulation, puis alimentation réelle
python -m scripts.alimenter_profils --fin <AAAA-MM-JJ> --simulation
python -m scripts.alimenter_profils --fin <AAAA-MM-JJ>
```

`--fin` est obligatoire et **ne doit jamais dépasser le dernier jour clôturé**.
Profondeur par défaut : 52 occurrences. À rafraîchir périodiquement.

**Contrôle attendu après l'alimentation**

```sql
SELECT COUNT(*) FROM dbo.monitoring_profils_produits;
```

Le compte doit être non nul et augmenter après une première alimentation. Tant
qu'il vaut zéro, **le système reste pleinement opérationnel** : seule la courbe
de profil du dashboard est absente.

---

## 16. Démonstration (optionnel)

Le dépôt contient un **jeu de données de démonstration** qui permet de rejouer
la chaîne complète — injection, agrégation, watermark, prédictions, API,
dashboard — **sans disposer du fichier de production** `data/raw/MyWafacash.csv`
(765 Mo), qui n'est pas livré.

| Élément | Valeur |
|---|---|
| Fichier | `data/raw/demo_production_finale.csv` (0,96 Mo) |
| Contenu | 10 616 transactions |
| Période couverte | **journée du 2026-07-28**, de 00:00 à 23:59 |

### Prérequis

1. La base configurée doit s'appeler exactement **`MyWafacash_Dev`**. Le scénario
   refuse toute autre base (`BASES_AUTORISEES`, `src\demo\scenario.py`) et
   confirme côté serveur, par `DB_NAME()`, que la connexion ouverte pointe bien
   là où la configuration le prétend.
2. Les tables nécessaires doivent exister **dans cette base `MyWafacash_Dev`**.
   La démonstration est **indépendante de la base de production** : si celle-ci
   porte un autre nom — et c'est le cas normal —, les scripts sont à rejouer une
   seconde fois en visant `MyWafacash_Dev`. La base doit exister au préalable,
   comme celle de production (§3) ; le scénario ne crée aucune table.

   La démonstration rejoue le chemin **historique** (injection CSV → batch →
   watermark), pas le chemin du worker temps réel. Les tables qu'elle utilise ne
   sont donc pas exactement celles du §7 :

   ```bat
   rem À exécuter en plus, uniquement pour la démonstration
   sqlcmd -S <SERVEUR_SQL> -d MyWafacash_Dev -E -b -i database\sql\01_create_raw_transactions.sql
   sqlcmd -S <SERVEUR_SQL> -d MyWafacash_Dev -E -b -i database\sql\03_create_monitoring_activite_produits.sql
   sqlcmd -S <SERVEUR_SQL> -d MyWafacash_Dev -E -b -i database\sql\04_create_batch_agregation_etat.sql
   sqlcmd -S <SERVEUR_SQL> -d MyWafacash_Dev -E -b -i database\sql\05_create_monitoring_predictions.sql
   ```

   Puis le référentiel produits, dans cette même base :

   ```bat
   set MYWAFACASH_SQL_DATABASE=MyWafacash_Dev
   python -m scripts.initialiser_ref_produits
   ```

   `01` porte `dbo.raw_transactions`, où le CSV de démonstration est injecté ;
   `04` porte l'état du scénario. `08_create_batch_temps_reel_etat.sql` n'est
   **pas** utilisé par la démonstration. Les données de la démonstration ne
   touchent jamais la base de production.

```bat
set MYWAFACASH_SQL_SERVER=<SERVEUR_SQL>
set MYWAFACASH_SQL_DATABASE=MyWafacash_Dev
```

> **La démonstration ne se lance jamais sur la base de production.** C'est la
> même raison qui fait refuser le flux de démonstration à
> `deploy\prevoir_jour.bat` (§14, code retour 2).

### Lancer la démonstration

Le script est piloté par **sous-commandes**, et l'option `--csv` n'existe que
sur `start` : c'est là, et seulement là, que le jeu de données se désigne.

```bat
rem 1. Initialiser le scenario sur une tranche de la journee du 2026-07-28
python -m scripts.demo_scenario start --date "2026-07-28 08:00" --fin "2026-07-28 12:00" --pas 15 --csv data\raw\demo_production_finale.csv

rem 2. Derouler les pas (ici 4 pas de 15 minutes)
python -m scripts.demo_scenario run --pas-max 4

rem 3. Consulter l'etat courant, croise avec la base
python -m scripts.demo_scenario status
```

Le temps est **simulé** : aucune attente réelle, et l'horloge de la machine
n'intervient jamais dans la progression du scénario.

### Reprendre, suspendre, remettre à zéro

| Commande | Effet |
|---|---|
| `python -m scripts.demo_scenario step` | Avance d'un seul pas |
| `python -m scripts.demo_scenario pause` | Suspend le scénario |
| `python -m scripts.demo_scenario resume` | Reprend au dernier état sauvé |
| `python -m scripts.demo_scenario reset` | Affiche le plan de remise à zéro, **sans rien effacer** |
| `python -m scripts.demo_scenario reset --oui-effacer` | Exécute le plan affiché |

L'avancement est conservé dans `demo_state.json`, créé à la racine du projet.
Ce fichier est **local et non versionné** : c'est lui qui permet de reprendre le
scénario après un arrêt du processus.

### Deux points à connaître

- **Sans `--csv`, le script vise `data\raw\MyWafacash.csv`**, absent du livrable.
  L'option est donc obligatoire ici.
- Au premier lancement, un index du CSV est construit puis mis en cache à côté de
  lui (`demo_production_finale.csv.index_demo.json`). Cette reconstruction est
  **automatique** et quasi instantanée sur un fichier de cette taille : le cache
  n'a pas à être fourni.

---

## 17. Checklist finale

### Avant

- [ ] Informations entreprise fournies (§3)
- [ ] Configuration renseignée dans `deploy\.env` **et** dans l'environnement des processus
- [ ] Scénario de source choisi (A ou B) et source validée
- [ ] Base SQL créée, driver ODBC 18 installé, venv opérationnel (`pip check`)

### Installation

- [ ] DDL `03`, `05`, `08` exécutées à la main
- [ ] `migrer_predictions_jour` (05b, migration — sans effet sur une base vierge)
      et `creer_table_profils` (06) exécutés
- [ ] Source préparée : CSV chargé (A) **ou** `MYWAFACASH_SQL_TABLE_SOURCE` posée (B)
- [ ] Référentiel initialisé — `dbo.ref_produits` contient 46 lignes
- [ ] Dry-run validé, aucun libellé inconnu
- [ ] Backfill effectué, profondeur ≥ 93 jours
- [ ] Couverture vérifiée : `jours_agreges` = `amplitude_jours`

### Démarrage

- [ ] Worker démarré avec `--flux <FLUX_PRODUCTION>`
- [ ] `MYWAFACASH_BATCH_ARCHITECTURE=temps_reel` posée dans **chaque** processus
- [ ] API démarrée
- [ ] Dashboard démarré

### Vérification

- [ ] `/api/sante` répond
- [ ] `/api/etat-batch` : `flux` correct, `architecture = temps_reel`, `watermark` qui progresse
- [ ] Dashboard accessible et affichant des données
- [ ] Worker : `statut = 'ok'`, `cycles_executes` qui augmente
- [ ] Prévision quotidienne testée à la main (code 0), tâche planifiée importée

---

## 18. ⚠️ Points importants à connaître

Un seul point n'est signalé nulle part ailleurs dans ce manuel — il appelle une
action de l'entreprise :

| Point | Ce qu'il faut savoir |
|---|---|
| **Calendrier religieux expiré** | `data/calendar/feries_religieux.csv` s'arrête au **2026-08-26**. Au-delà, les variables calendaires (Ramadan, Aïds, fériés) valent **zéro en silence** — un simple avertissement dans les journaux, pas un refus. **Les dates des années suivantes sont à fournir par l'entreprise.** |

Les autres avertissements sont signalés là où ils s'appliquent. À relire avant
la mise en service :

- **Valeurs de développement appliquées en silence** (`localhost\SQLEXPRESS`, `MyWafacash_Dev`, `demo_p8_6a`) → **§3** et **§5**
- **Backfill obligatoire avant le worker, irréversible** → **§11**
- **`MYWAFACASH_BATCH_ARCHITECTURE` à poser dans chaque processus** → **§5**, **§11**, **§12**
- **Ports 5000 / 8050 codés en dur** → **§12** et **§13**
- **Prévision quotidienne tout-ou-rien** → **§14**

---

## 19. En cas de problème

| Symptôme | Première vérification | Référence détaillée |
|---|---|---|
| Worker arrêté | `derniere_execution` figée depuis > 5 min dans `batch_temps_reel_etat` — le `statut` peut rester à `'ok'` | §16.9 |
| Mauvaise architecture | Le worker refuse (`ConfigurationInvalide`) ⇒ poser `MYWAFACASH_BATCH_ARCHITECTURE=temps_reel`. Côté API, lire la clé `architecture` de `/api/etat-batch`. | §16.2 |
| Couverture insuffisante | Créneaux à zéro marqués « traités » ⇒ rejouer le contrôle du §10.3, puis backfill **worker arrêté** | §16.8 |
| API indisponible | `curl http://127.0.0.1:5000/api/sante` ; si l'API est tombée, la redémarrer — le worker et les prévisions, eux, continuent | §12 |
| Dashboard indisponible | Vérifier d'abord que l'API répond. Un dashboard arrêté n'affecte ni l'agrégation ni les prévisions : aucune donnée n'est perdue. | §13 |
| Source vide | Worker `statut = 'ok'` mais `transactions_traitees` ne progresse pas ⇒ vérifier la table pointée par `MYWAFACASH_SQL_TABLE_SOURCE` | §16.3, §16.4 |
| Prévision quotidienne refusée | Lire le code retour : `1` = historique insuffisant (§14), `2` = configuration. Le journal du jour est dans `<CHEMIN_LOGS>`. | §16.7 |
| Libellé produit inconnu | Comparer au référentiel après suppression des espaces de bord ; ne jamais rattacher d'office | §16.5 |
| Prévisions incohérentes après le 2026-08-26 | Référentiel calendaire expiré — chercher `Couverture calendaire` dans les journaux | §16.6 |

---

## 20. Documentation détaillée

Ce document est le **guide rapide de mise en service**.

Pour les procédures détaillées, les explications techniques, le dépannage
approfondi et les contrats précis, consulter :

**`INSTALLATION_ET_EXPLOITATION.md`**

| Besoin | Section du manuel détaillé |
|---|---|
| Variables d'environnement, une par une | §3 |
| Contrat exact de la table source | §4 |
| Dépendances entre scripts SQL | §6 |
| Chargement du CSV par tranches | §7 |
| Backfill : bornes, tranches, watermark | §9 |
| Requêtes de couverture complètes | §10 |
| Worker : options, cadence, reprise | §11 |
| Dépannage complet, 9 rubriques | §16 |

Ces deux manuels sont **autonomes** : tout ce qui est nécessaire à la mise en
service et à l'exploitation y figure. Les notes de conception et les journaux de
validation rédigés pendant le développement sont des documents de travail
internes et ne font pas partie du livrable.
