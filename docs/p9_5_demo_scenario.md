# P9-5 — Infrastructure de démonstration reprenable

Étape d'INFRASTRUCTURE, pas de démonstration. Elle construit le mécanisme
START / STEP / RUN / PAUSE / RESUME / STATUS / RESET ; la démonstration finale
de plusieurs heures n'est pas lancée ici.

## 1. Le constat de l'audit

`scripts/demo_pipeline.py` (P8-6A) exécutait déjà la chaîne complète :

```
MyWafacash.csv → raw_transactions → batch → monitoring_activite_produits
               → watermark → ordonnanceur → monitoring_predictions
```

Il lui manquait UNE chose : `executer_demo()` est une boucle `for`
mono-processus. Tuer le processus perdait trois éléments, et trois seulement :

| Perdu à l'arrêt | Où il vivait |
|---|---|
| curseur d'injection `_instant_courant` | RAM (`InjecteurCsv`) |
| journal des mailles servies | RAM (`JournalMailles`) |
| temps simulé courant | RAM (variable de boucle) |

Le watermark du batch, lui, était **déjà durable** dans
`dbo.batch_agregation_etat`. L'état à persister était donc petit — et
partiellement redondant avec SQL, ce qui permet de le *vérifier* plutôt que de
lui faire confiance.

## 2. Ce qui a été ajouté

| Fichier | Rôle |
|---|---|
| `src/demo/etat.py` | `EtatScenario` : sérialisation atomique du point de reprise |
| `src/demo/scenario.py` | `ScenarioDemo` : les six commandes, garde-fous SQL |
| `scripts/demo_scenario.py` | CLI à sous-commandes |
| `tests/test_demo_scenario.py` | 31 tests |

**Aucun composant existant n'a été modifié à ce stade.** `demo_pipeline.py`,
`injecteur_csv.py`, `batch_agregation.py`, `ordonnanceur.py`,
`ecrivain_predictions.py` et le dashboard étaient inchangés.

> **Depuis :** la démonstration finale a révélé dans `injecteur_csv.py` un
> défaut d'indexation **antérieur à P9-5** (A-1, §10). Une seule ligne y a été
> corrigée. `batch_agregation.py`, `ordonnanceur.py`, `ecrivain_predictions.py`,
> le dashboard, les modèles et les règles restent inchangés.

## 3. L'état persistant

`demo_state.json`, à la racine. Il ne contient aucune donnée volumineuse : ni
transactions, ni agrégats, ni prévisions — uniquement une position.

### Ce fichier n'est pas la source de vérité

Le watermark qu'il porte est une **copie** de celui de SQL, conservée dans un
seul but : être rapprochée de SQL au RESUME. En cas de divergence, le scénario
**refuse de reprendre** plutôt que de choisir entre deux vérités. Un JSON peut
être édité à la main ou survivre à un reset de base ; s'y fier seul reviendrait
à reprendre sur un état imaginaire.

### Ordre d'écriture : SQL d'abord, fichier ensuite

`step()` commit en SQL **avant** d'écrire le fichier. Si le processus meurt
entre les deux, l'état relu est en **retard** d'un pas : le RESUME rejoue un pas
déjà fait, ce qui est inoffensif (§5).

L'ordre inverse serait fautif : un fichier en **avance** ferait sauter un pas,
et un pas sauté est un trou définitif que rien ne rattrape.

L'écriture est atomique (temporaire + `fsync` + `os.replace`).

## 4. Le CSV inverse

`MyWafacash.csv` est trié par date **décroissante** (2026-07-27 → 2025-01-01,
vérifié sur 8 884 029 lignes, 0 violation). **Avancer dans le fichier, c'est
reculer dans le temps.**

`InjecteurCsv` ne lit donc jamais « en avançant » : il se positionne
par index d'offsets sur la borne haute, lit vers le passé jusqu'à franchir la
borne basse, puis **inverse** le résultat. L'ordre décroissant est **vérifié à
la construction de l'index** : un fichier trié autrement est refusé, plutôt que
de produire une injection silencieusement fausse.

La reprise ne persiste **aucune position en octets** — elle rouvre l'injecteur
au temps simulé relu. Un offset serait invalidé par tout changement du fichier ;
un instant, non.

## 5. Les trois idempotences — aucune n'a été réécrite

| Table | Mécanisme | Origine |
|---|---|---|
| `raw_transactions` | empreinte SHA-256 + `UQ_raw_transactions_hash` | P8-0 |
| `monitoring_activite_produits` | recalcul en **valeur absolue** | P8-2 |
| `monitoring_predictions` | `MERGE` sur `(niveau, instant_cible)` | P8-4/P8-5 |

Un RESUME qui rejoue un pas est donc sans effet **par construction**.

Le journal des mailles est **reconstruit depuis `monitoring_predictions`** au
démarrage, plutôt que persisté : la table porte déjà la même clé, et le
docstring de `JournalMailles` annonçait cette substitution.

## 6. Causalité

Deux barrières indépendantes, conservées de P8-6A :

1. `InjecteurCsv` n'insère que `MN_date_op <= T` — le futur reste dans le fichier ;
2. `SourceSimulee` borne en plus la **lecture** au temps simulé.

Si l'une cédait, l'autre tiendrait. Le temps simulé est piloté par le scénario,
**jamais** par l'horloge de la machine, et un recul est refusé.

## 7. Sécurité du RESET

Le plan est affiché **avant toute écriture** (dry-run par défaut) : serveur,
base, tables, bornes exactes, comptages.

```
python -m scripts.demo_scenario reset                # plan seul
python -m scripts.demo_scenario reset --oui-effacer  # exécution
```

Quatre `DELETE` bornés. **Aucun `DROP`, aucun `TRUNCATE`.**

- `raw_transactions` : borne **double** — `_batch_id` du scénario **et**
  `]debut, fin]`. La borne basse est stricte, donc l'amorçage (antérieur ou égal
  à `debut`) est hors de portée ;
- `monitoring_*` : bornées sur `date_plage` dans la fenêtre du scénario.

Trois garde-fous de base : nom configuré dans `BASES_AUTORISEES`, confirmation
par `DB_NAME()` côté serveur, et égalité avec la base du `start`.

> **Réserve.** `monitoring_activite_produits` et `monitoring_predictions` ne
> portent pas de `_batch_id` : la fenêtre est leur seule borne disponible. Un
> RESET y efface donc aussi ce que P8-4/P8-5/P9 auraient produit sur les mêmes
> dates. C'est pourquoi le RESET n'a **pas** été exécuté à l'issue de P9-5.

## 8. Test réel minimal

Fenêtre `]2026-05-01 08:00, 09:00]`, pas de 15 min. Chaque commande est un
**processus séparé**.

| Commande | Temps simulé | Watermark | 15min | heure |
|---|---|---|---|---|
| `start` | 08:00 | 08:00 | — | — |
| `step` | 08:15 | 08:15 | 7 servis / 6 refus | 1 / 4 |
| `step` | 08:30 | 08:30 | 7 / 6 | 1 / 4 |
| `pause` | 08:30 | 08:30 | statut `PAUSED` | |
| *(arrêt du processus)* | | | | |
| `resume` | 08:30 | 08:30 **concorde** | | |
| `step` | 08:45 | 08:45 | 7 / 6 | 1 / 4 |
| `step` | 09:00 | 09:00 | 7 / 6 | `FINISHED` |

Amorçage constaté : 1 739 842 transactions, 91 jours couverts.

### Contrôles de non-duplication (avant → après `resume` + `step`)

| Contrôle | Avant | Après |
|---|---|---|
| prédictions au 2026-05-01 | 137 | **137** |
| raw `]08:00, 08:30]` | 27 | **27** |
| clés prédictions dupliquées | — | **0** |
| empreintes raw dupliquées | — | **0** |
| clés monitoring dupliquées | — | **0** |

`Transactions ajoutees : 0 / dont deja presentes : 16` à chaque pas est le
résultat **attendu** : cette fenêtre avait déjà été chargée par P8-0, et
l'empreinte SHA-256 a rejeté la réinsertion. L'idempotence s'est exercée, elle
n'a pas échoué.

L'API existante lit ces données sans modification : `lire_watermark_batch('demo_scenario')`
renvoie bien `2026-05-01 08:45` pendant la démonstration.

## 8bis. Lancement de la démonstration — le flux à déclarer  (O-2)

`src/api/service_activite.flux_batch()` résout le flux interrogé par **toute**
la chaîne de lecture (API `/api/etat-batch`, `/api/activite`, densification
P9-3c, `historique_jour`) :

```python
os.environ.get("MYWAFACASH_BATCH_FLUX", FLUX_BATCH_DEFAUT)   # défaut : demo_p8_6a
```

Le défaut `demo_p8_6a` est celui de P8-6A. Le scénario reprenable écrit, lui,
sous le flux **`demo_scenario`** (`SCENARIO_DEFAUT`). Sans déclaration
explicite, l'API lit donc le watermark de l'**autre** démonstration : elle
n'affiche pas d'erreur, elle affiche un état périmé — c'est le constat O-2.

**Aucune modification de code n'est nécessaire** : la variable est lue à chaque
appel, jamais figée à l'import. Il suffit de la déclarer **dans le processus
API** avant de le démarrer. Le dashboard n'a rien à déclarer : il est un pur
client HTTP de l'API (`MYWAFACASH_API_URL`) et ne résout aucun flux lui-même.

```powershell
# 1. Le scénario (processus de pilotage) — écrit sous `demo_scenario`
python -m scripts.demo_scenario start --date "2026-05-04 09:00" `
                                      --fin "2026-05-04 12:00" --pas 15

# 2. L'API — DOIT déclarer le flux lu, sinon elle lit `demo_p8_6a`
$env:MYWAFACASH_BATCH_FLUX = "demo_scenario"
python -m src.api.app

# 3. Le dashboard — rien à déclarer, il suit l'API
python -m dashboard.app
```

Contrôle en une commande, à faire **avant** la soutenance :

```powershell
curl http://127.0.0.1:5000/api/etat-batch
# attendu : {"flux": "demo_scenario", "watermark": "..."}
```

Si `flux` vaut `demo_p8_6a`, la variable n'a pas été déclarée **dans le
processus qui a démarré l'API** — la déclarer après coup dans un autre terminal
n'a aucun effet sur un serveur déjà lancé.

> Les watermarks des deux flux ne se mélangent jamais : `lire_watermark_batch`
> filtre sur `WHERE flux = ?`. Se tromper de flux fait lire un état *périmé*,
> jamais un état *mixte*.

## 9. Tests

`31 tests` dans `tests/test_demo_scenario.py`, `48` avec la suite P8-6A —
**tous passent**. Les tests utilisent une base double SQLite et des CSV de
laboratoire, jamais `MyWafacash.csv` ni SQL Server ; ceux qui exigent une vraie
base sont sautés si elle est absente.

Le test central est `test_reprise_du_curseur_ne_reinjecte_rien` : il vérifie que
le compteur `doublons` reste **nul** après reprise. Ce compteur distingue une
reprise *correcte* (rien n'est relu) d'une reprise seulement *rattrapée* par
l'idempotence (tout est relu, mais rejeté).

## 10. Correction A-1 — les 4 transactions perdues aux frontières de STEP

Constatée lors de la démonstration finale sur `]2026-05-04 09:00, 12:00]` :
9 195 transactions injectées au lieu de 9 199. Quatre lignes manquaient, toutes
en `HH:MM:00` et toutes sur une frontière de pas :

| Perdue | `MN_ref_op` |
|---|---|
| 2026-05-04 09:30:00 | `WFC108104052609300012001` |
| 2026-05-04 10:45:00 | `WFC585304052610461920001` |
| 2026-05-04 11:15:00 | `WFC203604052611161878001` |
| 2026-05-04 11:45:00 | `WFC654504052611461863001` |

### Cause

`IndexCsv.construire` retenait, pour chaque minute, le **dernier** offset
rencontré :

```python
offsets[_cle_minute(date_op)] = position   # écrasement à chaque ligne
```

Le CSV étant **décroissant**, la dernière ligne d'une minute est la **plus
ancienne** de cette minute. L'offset indexé pointait donc sur elle, et un
`seek()` à cette position **saute** toutes les autres lignes de la même minute
— qui la précèdent dans le fichier alors qu'elles sont tout aussi `<= instant`.

Le défaut ne se manifestait que sur une minute **partagée** : minute portant
plusieurs lignes **et** servant de frontière entre deux pas. Une minute à ligne
unique était indexée correctement, d'où la rareté du symptôme.

Ni doublon, ni problème SQL, ni violation de causalité : les lignes n'étaient
simplement **jamais lues**. La granularité minute de l'index n'était pas non
plus en cause — c'est le **choix de l'offset au sein de la minute** qui l'était.

### Correction

Une ligne, dans `src/data/injecteur_csv.py` :

```python
offsets.setdefault(_cle_minute(date_op), position)   # PREMIER offset retenu
```

Le premier offset d'une minute est, dans un fichier décroissant, sa ligne la
plus **récente** : lire à partir de là couvre la minute **entière**. Les lignes
de cette minute postérieures à l'instant demandé restent écartées par le test
de causalité de `_lignes_entre`, inchangé.

Aucun offset en octets n'est persisté, les bornes `]bas, haut]` sont conservées,
et le contrat métier des fenêtres n'est pas touché.

### Invalidation du cache d'index

`MyWafacash.csv.index_demo.json` (19 Mo) était déjà sur disque, écrit avec
l'ancienne sémantique. Le cache n'était validé que par comparaison de dates de
modification — or le **CSV n'a pas changé** : le cache périmé aurait été relu
tel quel et aurait réintroduit le défaut sur un code pourtant corrigé. Un champ
`VERSION_INDEX` (1 → 2) force sa reconstruction.

### Vérification sur données réelles (lecture seule, aucune écriture SQL)

Fenêtre `]2026-05-04 09:00, 12:00]`, 12 pas de 15 min, comparée ligne à ligne
à un balayage séquentiel complet du CSV :

| | Avant | Après |
|---|---|---|
| attendues (balayage complet) | 9 199 | 9 199 |
| récupérées par les STEP | **9 195** | **9 199** |
| perdues | **4** | **0** |
| doublons | 0 | **0** |
| causalité | OK | **OK** |

### Tests

`tests/test_injecteur_frontieres.py`, 15 tests : borne haute, borne basse
exclue, minute-frontière partagée, plusieurs lignes à la même seconde, minute
dense hors frontière, les 4 horodatages de P9-5, partition complète, invariance
au découpage (15 min ≡ 1 h ≡ pas unique), causalité, ordre chronologique,
reprise PAUSE/RESUME, et les deux contrats du cache d'index.

**8 de ces 15 tests échouent sur le code d'avant correction** — vérifié en
rétablissant temporairement l'ancienne ligne. Ils discriminent donc réellement
le défaut au lieu de le constater après coup.
