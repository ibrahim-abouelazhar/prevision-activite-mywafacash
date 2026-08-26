# P8-2 — Alimentation progressive du pipeline : simulateur et batch d'agrégation

> **Périmètre.** Cette étape construit la couche **amont** du moteur : elle transforme
> des transactions unitaires en agrégats par produit et par période. Elle ne touche
> ni aux modèles, ni aux features scientifiques, ni au registre de routage. Aucun
> modèle n'a été réentraîné et aucun artefact ML n'a été modifié.

---

## 1. Architecture

```
┌──────────────────────────────┐
│ dbo.raw_transactions         │   8 884 029 lignes, INTACTE
│ historique complet           │   (jamais vidée, jamais dédoublonnée)
└───────────────┬──────────────┘
                │
                │  SourceTransactions          ← l'interface, et le SEUL point
                │  ├── SourceSimulee  (local)     où vit l'hypothèse de simulation
                │  ├── SourceSql      (prod)
                │  └── SourceMemoire  (tests)
                ▼
┌──────────────────────────────┐
│ Lot : transactions           │
│ disponibles à l'instant T    │
└───────────────┬──────────────┘
                │
                │  AgregateurBatch             ← logique métier UNIQUE,
                ▼                                 partagée local / production
┌──────────────────────────────┐
│ agrégats (produit, période)  │
└───────────────┬──────────────┘
                │  EcrivainMonitoring (SQL) │ EcrivainMemoire (tests)
                ▼
┌──────────────────────────────┐
│ dbo.monitoring_activite_     │
│ produits                     │
└───────────────┬──────────────┘
                │  adaptateur SQL (P8-1B, inchangé)
                ▼
      preparer_historique → features → Predicteur → prédiction
```

**Le point structurant** : il n'existe qu'**une seule** implémentation de
l'agrégation. Passer du simulateur à la production consiste à changer l'objet
passé au constructeur du batch — pas une ligne de logique métier.

### Fichiers créés

| Fichier | Rôle |
|---|---|
| `database/sql/03_create_monitoring_activite_produits.sql` | Table cible |
| `database/sql/04_create_batch_agregation_etat.sql` | État du batch (watermark) |
| `src/data/source_transactions.py` | Interface de source + 3 implémentations |
| `src/data/batch_agregation.py` | **Logique métier** : agrégation, recalcul, UPSERT |
| `src/data/monitoring_memoire.py` | Écrivain en mémoire (tests, parité) |
| `src/data/lecture_monitoring.py` | Service de lecture (moteur + futur dashboard) |
| `scripts/simuler_pipeline.py` | CLI du simulateur |
| `scripts/valider_p8_2.py` | Validation contre la vraie base |
| `tests/test_batch_agregation_p8_2.py` | 25 tests de la logique |
| `tests/test_chaine_complete_p8_2.py` | 8 tests de bout en bout |

Aucun fichier existant du moteur n'a été modifié.

---

## 2. Rôle du simulateur

Le simulateur avance une **horloge fictive** et, à chaque pas, déclare disponibles
les transactions telles que `MN_date_op <= temps_simulé`.

```bash
# test rapide : deux heures
python -m scripts.simuler_pipeline --debut "2025-01-01 00:00" \
    --fin "2025-01-01 02:00" --pas-minutes 2 --flux essai --reinitialiser

# plusieurs jours
python -m scripts.simuler_pipeline --debut "2025-01-01" \
    --fin "2025-01-04" --pas-minutes 2 --flux simulation --reinitialiser

# vérification du chemin SQL réel (une requête par pas), fenêtre courte
python -m scripts.simuler_pipeline --debut "2025-01-01 00:00" \
    --fin "2025-01-01 00:30" --en-base --flux essai_sql
```

### L'approximation, énoncée clairement

`MN_date_op` est l'heure à laquelle **l'opération a eu lieu**, pas l'heure à
laquelle la ligne est devenue **lisible** en base. La source ne porte aucun
horodatage d'arrivée : le simulateur confond donc les deux, faute de mieux.

Conséquence : la simulation suppose une **latence nulle** et un ordre d'arrivée
**parfaitement chronologique**. La vraie base n'aura ni l'un ni l'autre. Le batch
est conçu pour survivre à une transaction en retard (§4), mais **la simulation ne
reproduit pas ce cas** — aucune conclusion sur la latence réelle ne peut en être
tirée.

Le simulateur ne supprime, ne modifie et ne vide **jamais** `raw_transactions` :
il la lit. L'option `--reinitialiser` n'efface que la table cible et le watermark,
tous deux intégralement reconstructibles depuis la source.

---

## 3. Rôle du batch

Compter, et rien d'autre :

```
nb_transactions = COUNT(*)  par (produit_id, date_plage, plage_horaire_id, niveau_agregation)
```

- le **montant n'entre pas** dans le calcul ; il n'est même pas lu par la source,
  ce qui rend structurellement impossible un filtrage sur son signe. Un montant
  négatif ne retire aucune ligne ;
- `MN_ref_op` n'est **jamais lu** non plus : dédoublonner dessus est donc
  impossible par construction. Deux transactions partageant une référence sont
  deux transactions et sont comptées deux fois ;
- **aucune feature ML** n'est calculée ici. Lags, moyennes glissantes et encodages
  restent en aval, dans le moteur, inchangés.

---

## 4. Stratégie d'idempotence

### Le mécanisme retenu : watermark `_row_id` + recalcul en valeur absolue

Les deux pistes demandées ont été étudiées :

| Piste | Verdict |
|---|---|
| **A. Watermark temporel** seul | Retenu **comme borne de découpage des lots**, parce qu'il correspond à la maille des agrégats. Insuffisant seul : une ligne arrivant en retard sous le watermark serait perdue définitivement. |
| **B. Identifiant technique `_row_id`** | Retenu **comme garde-fou de rattrapage**. `_row_id` est `IDENTITY`, donc strictement croissant à l'insertion, unique, et — c'est décisif — **il n'est pas `MN_ref_op`** : deux transactions identiques ont deux `_row_id`. |

Les deux sont donc conservés, dans `dbo.batch_agregation_etat`, avec des rôles
distincts et documentés. Le compteur naïf (« j'ai traité N lignes, je reprends à
N+1 ») est explicitement rejeté : il suppose un ordre de lecture stable que ni le
CSV ni SQL ne garantissent.

### Ce qui porte réellement l'idempotence

Le réflexe `nb_transactions = nb_transactions + delta` est **faux** : rejouer un
lot doublerait le comptage, et rien ne permet de savoir a posteriori si un lot a
déjà contribué.

La règle retenue est donc : **quand un lot touche une période, le batch recalcule
cette période entière depuis la source et l'écrit en valeur absolue.**

Rejouer le même lot recalcule le même `COUNT` et réécrit la même valeur : l'état
final est identique. C'est cette propriété — et non un journal de lots — qui porte
l'idempotence. Elle a un coût (relire les périodes touchées) et un bénéfice
majeur : elle survit à une transaction arrivée en retard dans une fenêtre déjà
traitée, cas que la production connaîtra.

### La borne de causalité (`horizon`)

Le recalcul est **borné par l'instant courant du batch**. Sans cette borne, le
créneau 00:00–00:15 vu à 00:02 vaudrait son total final au lieu de son état à
00:02 : le comptage serait juste en fin de journée mais faux à chaque instant
intermédiaire — c'est-à-dire précisément ce que le dashboard affiche. Cette borne
est ce qui produit l'accumulation progressive attendue :

```
00:02 → 1     00:06 → 2     00:12 → 3      (une seule ligne, valeur croissante)
```

### Garde anti-écrasement

Le batch **refuse** une borne antérieure à son watermark (`BatchInvalide`). Un
rejeu délibéré passe par un effacement explicite du watermark
(`reinitialiser_etat_seul`), qui laisse les agrégats en place — c'est la situation
qui met réellement l'idempotence à l'épreuve.

---

## 5. Mapping produit

Source de vérité : `data/referentiel/produits.csv` (46 produits, `produit_id` 1..46),
**jamais** un ordre alphabétique déduit côté SQL.

**Rapprochement des libellés.** `raw_transactions` conserve les espaces finaux
d'origine ; le référentiel et le registre portent le libellé nettoyé. Le
rapprochement se fait par `.strip()`, exactement comme le fait déjà
`src/data/aggregation.py`. Ce nettoyage a été **vérifié bijectif** sur les
46 libellés réels de la base :

```
libellés à espace final : 'Extourne ', 'distribution cash express ',
                          'mobile to mobile réception  ', 'versement propre '
collisions après strip  : 0
libellés non couverts   : 0 (dans les deux sens)
```

**Contrôles qui refusent** (chacun lève `BatchInvalide`, sans rien inventer) :
produit source inconnu · `produit_id` absent · `produit_id` dupliqué · deux
libellés portant le même `produit_id` · référentiel incohérent avec le registre.

---

## 6. Conventions 15 min / heure / jour

`plage_horaire_id` est **1-indexé** (convention P8-1B §3, reprise à l'identique —
la valeur 1 désigne le premier créneau, 00:00) :

| Maille | `plage_horaire_id` | `slot_start` |
|---|---|---|
| `15min` | 1..96 | `date_plage + (id − 1) × 15 min` |
| `heure` | 1..24 | `date_plage + (id − 1) × 1 h` |
| `jour` | `NULL` | `date_plage` (le jour entier) |

Pour la maille `jour` : `plage_horaire_id`, `heure_debut` et `heure_fin` sont
`NULL`, et il y a **une seule ligne par produit et par date**. Une journée n'est
jamais éclatée en 96 créneaux — la contrainte `CK_monitoring_forme_maille` l'interdit
structurellement, au niveau de la base et pas seulement du code Python.

`heure_debut` / `heure_fin` sont **redondantes** avec la clé : le batch les écrit
et l'adaptateur s'en sert comme **contrôle**, jamais comme source. En cas de
désaccord, il refuse.

La maille de chaque produit vient du **registre de routage**, jamais d'une
heuristique. Répartition constatée :

| Origine (registre) | Maille | Produits |
|---|---|---|
| `lgbm_15min` | `15min` | 13 |
| `lgbm_heure` | `heure` | 5 |
| `mm7` / `mm56` / `regle_paie` (Classe 2) | `jour` | 3 |
| `hors_perimetre` | `jour` | 25 |
| | | **46** |

---

## 7. Traitement des produits hors périmètre

Les 25 produits hors périmètre sont stockés **à la maille jour**. C'est une
décision de **stockage pour le monitoring** : la table reste exploitable pour un
suivi global de l'activité.

**Cela ne les rend pas prévisibles.** Le moteur continue de répondre :

```
statut     = hors_perimetre
prediction = None          (et surtout pas 0.0, qui serait une prévision consommable)
```

Le test `test_D_produit_hors_perimetre_ne_recoit_aucune_prevision` vérifie ce
refus, et `test_D_bis_activite_observee_malgre_le_hors_perimetre` vérifie que le
produit a bien, **en même temps**, une activité observée dans la table — sans quoi
le premier test passerait aussi pour un produit simplement absent.

Aucun créneau 15 min ou heure n'est jamais fabriqué pour un produit jour.

---

## 8. `date_creation` / `date_derniere_maj`

| Colonne | Convention |
|---|---|
| `date_creation` | Posée à l'`INSERT`, **jamais réécrite**. Date la naissance de la ligne d'agrégation. |
| `date_derniere_maj` | Posée à l'`INSERT`, puis réécrite à chaque `UPDATE` qui change **effectivement** `nb_transactions`. |

Le `MERGE` porte la garde `WHEN MATCHED AND cible.nb_transactions <> source.nb_transactions` :
réécrire la même valeur ne touche pas la métadonnée. Vérifié directement — 50 lignes
réécrites à l'identique donnent `{inserees: 0, mises_a_jour: 0, inchangees: 50}`.

**Ni l'une ni l'autre n'est une feature ML**, et elles ne remplacent pas le contrôle
de fraîcheur P6, qui raisonne sur `slot_start`.

### Une nuance importante, constatée à la validation

Un rejeu **en un seul batch** ne touche rien du tout (mesure et métadonnées
identiques au bit près). Un rejeu **pas à pas**, en revanche, réécrit
`date_derniere_maj` sur 836 des 1 247 lignes — **sans aucun effet sur la mesure**.

Ce n'est pas un défaut : rejouer minute par minute refait les mêmes écritures
intermédiaires (le créneau repasse par 1, puis 2, puis 3), et chacune est un vrai
changement de valeur *au moment où elle a lieu*. Exiger que la colonne ne bouge pas
reviendrait à exiger que la base mente sur la date de sa dernière écriture. La
propriété qui compte — et qui est vérifiée — est que **l'état final de la mesure
est identique**. Le contrôle B de la validation a été corrigé en ce sens.

---

## 9. Performances

### Indexation — ce qui a été créé, et ce qui ne l'a pas été

**Aucun index n'a été ajouté sur `raw_transactions`.** L'inspection montre que les
besoins du batch sont déjà couverts :

| Index existant | Couvre |
|---|---|
| `IX_raw_transactions_date_op` (**clusterisé**, `MN_date_op`) | Le filtre de fenêtre du batch — lu par parcours d'intervalle, sans scan |
| `PK_raw_transactions` (`_row_id`) | Le watermark technique et la requête de rattrapage |

Créer un index de plus sur une table de 8,88 M lignes / 2,9 Go sans besoin
démontré aurait coûté de l'espace et ralenti les chargements, sans rien accélérer.

Sur la table **cible**, deux index ont été créés :

- `UX_monitoring_agregat` (unique, clusterisé) sur la clé métier — il **porte
  l'UPSERT** et garantit l'unicité de l'agrégat. `plage_horaire_id` y est nullable :
  SQL Server traite les `NULL` comme égaux entre eux dans un index unique, ce qui
  est exactement le comportement voulu (une seule ligne par produit et par jour) ;
- `IX_monitoring_niveau_date` — pour la lecture du moteur et du dashboard.

### Ce que le simulateur ne fait pas

Il ne rejoue **pas** 720 requêtes SQL indépendantes. La fenêtre simulée est lue
**une seule fois**, puis rejouée en mémoire :

| Mesure | Valeur |
|---|---|
| Chargement de 3 jours (69 476 transactions) | **0,2 s**, 1 requête SQL |
| Simulation 3 jours, pas de 2 min (2 160 pas) | **85,6 s** |
| Simulation 2 h, pas de 2 min (60 pas), chemin SQL réel | 2,3 s |

Le mode `--en-base` rétablit « une requête par pas » pour vérifier le chemin de
production, sur une fenêtre courte. Le mode rapide (`--fin` sur quelques heures)
permet de tester avant une simulation de plusieurs jours.

Le batch ne recharge **jamais** `MyWafacash.csv` : il lit `dbo.raw_transactions`.
Le CSV reste la seule source historique de référence, pour reconstruction.

---

## 10. Tests

`tests/test_batch_agregation_p8_2.py` — **25 tests**, couvrant les 20 points exigés :

| # | Test | Objet |
|---|---|---|
| 1 | `test_01_mapping_des_46_produits` | 46 ids, répartition 13/5/28 |
| 2 | `test_02_produit_inconnu_refuse` + `02b` | Refus ; espaces finaux rapprochés |
| 3 | `test_03_slot_15min` | 00:00→1, 00:15→2, 23:45→96 |
| 4 | `test_04_slot_heure` | 1..24, bornes cohérentes |
| 5 | `test_05_maille_jour_une_seule_ligne` | 8 transactions → 1 ligne |
| 6 | `test_06_hors_perimetre_stocke_au_jour` + `06b` | Jour, sans promotion en ML |
| 7 | `test_07_montant_negatif_compte_quand_meme` | −7,00 compté |
| 8 | `test_08_meme_ref_op_compte_deux_fois` | Aucun dédoublonnage |
| 9 | `test_09` / `09b` / `09c` | Rejeu immédiat, retraitement complet, rejeu pas à pas |
| 10 | `test_10_batch_incremental...` | 1 → 2 → 3 sur **une** ligne |
| 11 | `test_11_batch_rejoue_ne_double_pas` | A, puis B, puis B rejoué |
| 12-13 | `test_12` / `test_13` | Changement de créneau, de jour |
| 14 | `test_14_parite_pandas` | 2 000 transactions, comptage indépendant |
| 15 | `test_15_aucun_double_comptage_en_simulation` | Total = nombre de transactions |
| 16-17 | `test_16` / `test_17` | `date_creation` figée, `date_derniere_maj` fidèle |
| 18-19 | `test_18` / `18b` / `test_19` | Quelques heures, horloge qui ne recule pas, 3 jours |
| 20 | `test_20_sortie_consommable_par_adaptateur_sql` | Compatibilité P8-1B |

`tests/test_chaine_complete_p8_2.py` — **8 tests** de bout en bout jusqu'au
prédicteur, couvrant les catégories A/B/C/D.

Tout s'exécute **en mémoire**, sans instance SQL Server : les propriétés testées
sont celles de la logique, qui est la même en local et en production.

---

## 11. Résultats

### Validation contre la vraie base

```bash
python -m scripts.valider_p8_2 --debut "2025-01-01" --fin "2025-01-03"
```

| Contrôle | Résultat |
|---|---|
| **A. Parité pandas / SQL** | **OK** — 1 247 périodes des deux côtés, 0 non appariée, **0 écart de valeur** |
| **B. Rejeu** | **OK** — mêmes lignes, même mesure, même `date_creation` |
| **C. Incrémental** | **OK** — 1 247 → 1 937 lignes après extension d'un jour, parité maintenue (1 937/1 937) |
| **D. Conservation** | **OK** — 41 109 transactions brutes, 41 109 agrégées, **écart 0** |

Détail par maille (fenêtre de 2 jours) :

| Maille | Lignes | Transactions | Produits |
|---|---|---|---|
| `15min` | 1 150 | 39 718 | 13 |
| `heure` | 84 | 165 | 5 |
| `jour` | 13 | 1 226 | 7 |

La parité est établie contre un comptage pandas **écrit indépendamment**, calculé
directement depuis `raw_transactions` sans réutiliser la logique du batch.

### Chaîne complète

Les quatre catégories atteignent le moteur correctement :

| Catégorie | Produit testé | Résultat |
|---|---|---|
| A — ML 15 min | `versement propre` | `statut=ok`, prédiction ≥ 0, branche `modele_15min` |
| B — ML heure | `resiliation` | `statut=ok`, prédiction ≥ 0 |
| C — Classe 2 jour | `Retour Cash Express` | `statut=ok`, branche `regle_mm56` |
| D — Hors périmètre | `Extourne` | `statut=hors_perimetre`, `prediction=None` |

### Tests

```
tests/test_batch_agregation_p8_2.py ....  25 passed
tests/test_chaine_complete_p8_2.py  ....   8 passed
suite adjacente (inference/adaptateur/routage/data/p8)  682 passed, 1 skipped
```

### Intégrité

- `dbo.raw_transactions` : **8 884 029 lignes**, inchangée ;
- `models/` et `models_saved/` : **aucune modification** (`git status` vide) ;
- aucun modèle réentraîné, aucune feature scientifique touchée, registre de
  routage inchangé.

### Deux points relevés en cours de route

1. **Borne de causalité manquante** dans le recalcul (corrigée) : sans elle, un
   créneau vu à 00:02 affichait son total final au lieu de son état à 00:02. C'est
   le défaut qui aurait le plus faussé un dashboard temps réel.
2. **Contrôle B trop strict** (corrigé) : il exigeait l'immuabilité de
   `date_derniere_maj`, propriété qui ne vaut que pour un rejeu en un seul batch,
   pas pour un rejeu pas à pas. Voir §8.

---

## 12. Limites

1. **L'approximation de disponibilité.** `MN_date_op ≠ heure d'arrivée en base`.
   La simulation suppose une latence nulle et un ordre chronologique parfait ; la
   production n'aura ni l'un ni l'autre. Le batch tolère le cas (recalcul en valeur
   absolue), mais **il n'est pas testé en conditions réelles** — la simulation ne
   sait pas le produire.
2. **`lire_retardataires` n'est pas exercé en simulation.** Le chemin de code
   existe et est appelé, mais retourne toujours un jeu vide en local, puisque les
   lignes sont chargées une fois pour toutes avant la simulation. Sa validation
   réelle appartient à la production.
3. **Volumétrie.** La validation a porté sur 2 à 3 jours (41 k à 69 k transactions),
   pas sur les 8,88 M lignes. Le coût du recalcul croît avec le nombre de périodes
   touchées par lot, pas avec la taille de la table, mais cela reste à confirmer à
   grande échelle.
4. **Une transaction par seconde pleine.** `datetime2(0)` : deux transactions de la
   même seconde sont indiscernables temporellement. Sans effet sur le comptage
   (elles sont bien comptées deux fois via `_row_id`), mais l'ordre entre elles
   n'est pas défini.
5. **`pay_id`, `region_id`, `ville_id`, `secteur_id`, `montant_total`** existent
   dans la table et restent à `NULL`. Elles ne sont pas alimentées par des valeurs
   artificielles : le moteur est entraîné sur un panel national tous canaux
   confondus, et inventer une valeur fabriquerait de la donnée.
6. **Le dashboard n'est pas construit.** Seule la fonction d'accès
   (`activite_observee`) l'est, comme demandé.

---

## 13. Ce qui sera remplacé en production

| Composant local | Devient | Note |
|---|---|---|
| `SourceSimulee` | *supprimée* | L'hypothèse `MN_date_op <= T` disparaît avec elle |
| `SourceSql` | conservée, éventuellement paramétrée pour lire un **vrai horodatage d'arrivée** s'il existe | |
| `scripts/simuler_pipeline.py` | ordonnanceur réel (Agent SQL, cron, planificateur) | |
| `dbo.batch_agregation_etat` | état porté par l'ordonnanceur de production | Table technique, aucune brique métier n'en dépend |
| `dbo.chargement_batches` | *disparaît* | Journal du chargement CSV, sans objet en production |
| `EcrivainMemoire` | *reste en tests uniquement* | |

**Ce qui ne change pas** : `AgregateurBatch`, `EcrivainMonitoring`, `Batch`,
`lecture_monitoring`, le référentiel produit, les conventions de maille, la
stratégie d'idempotence — c'est-à-dire toute la logique métier.

Le moteur d'inférence, lui, n'a **jamais** su que la simulation existait : le test
`test_moteur_ignore_la_simulation` vérifie qu'aucune notion de simulation ou de
watermark n'est exposée par le prédicteur.

---

*Fin de P8-2. Le dashboard complet, P9 et toute optimisation ML restent hors de
cette étape.*
