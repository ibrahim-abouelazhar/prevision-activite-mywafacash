# P8-6 — `monitoring_profils_produits` : le profil historique du dashboard

> État : **terminé**. Table créée, profils calculés et écrits dans SQL Server réel,
> 44 tests P8-6 verts, 208 tests de non-régression verts, référence P5-G inchangée.
>
> Le dashboard n'est **pas** construit à cette étape, et P9 n'est pas entamée.

---

## 1. Rôle de la table

Elle répond à une seule question, et le dashboard la posera pour tracer sa courbe
de référence :

> « Pour ce produit, ce jour de semaine et cette plage horaire,
>   à quoi ressemble d'ordinaire l'activité ? »

Ce n'est **ni une feature ML, ni une prévision** :

- aucune de ses colonnes n'entre dans LightGBM, et
  [profils_produits.py](../src/data/profils_produits.py) n'importe ni `src.features`,
  ni `src.inference`, ni aucun modèle ;
- la prévision vit dans `monitoring_predictions`, écrite par P8-4, et n'est jamais
  lue ici ;
- le profil est un **résumé statistique du passé observé**, rien de plus.

## 2. Relation avec le dashboard

```
monitoring_activite_produits ──┬──────────────────────────► RÉEL
                               │
                               └─► calculateur Python ─► monitoring_profils_produits ─► PROFIL

monitoring_predictions ────────────────────────────────► PRÉVISION

                    RÉEL + PRÉVISION + PROFIL ─► DASHBOARD (lecture seule)
```

**Le réel et la prévision sont datés ; le profil ne l'est pas.** Il est indexé par
jour de *semaine*, pas par jour calendaire — c'est précisément ce qui en fait une
référence réutilisable d'une semaine sur l'autre. La jointure du dashboard porte
donc sur `jour_semaine` et `type_jour`, jamais sur `date_plage`.

Toute la statistique est faite **en amont, en Python**. Le frontend ne recalcule
rien : voir [exemples_dashboard_profils.sql](../database/sql/exemples_dashboard_profils.sql).

## 3. Structure

[06_create_monitoring_profils_produits.sql](../database/sql/06_create_monitoring_profils_produits.sql) —
21 colonnes, la structure de l'encadrant conservée intégralement.

| Colonne | Type | Rôle |
|---|---|---|
| `profil_id` | `bigint IDENTITY` | Identifiant **technique** seulement |
| `niveau_agregation` | `varchar(10)` | `15min` / `heure` / `jour` |
| `produit_id` | `smallint` | 1..46, référentiel projet |
| `jour_semaine` | `tinyint` | **0 = lundi … 6 = dimanche** |
| `plage_horaire_id` | `smallint` | 1..96, 1..24, ou NULL |
| `type_jour` | `varchar(16)` | `NORMAL` / `FERIE` |
| `pay_id`, `region_id`, `ville_id`, `secteur_id` | `int` | **Toujours NULL** — hors périmètre |
| `nb_transactions_moyen` | `float` | Moyenne |
| `nb_transactions_median` | `float` | Médiane |
| `ecart_type` | `float` | Écart-type d'échantillon, **NULL si 1 seule observation** |
| `nb_transactions_min` / `_max` | `int` | Bornes observées |
| `nb_jours_analyse` | `int` | Nombre d'observations réelles |
| `seuil_jaune`, `seuil_orange`, `seuil_rouge` | `float` | **Toujours NULL** — hors périmètre |
| `date_creation`, `date_derniere_maj` | `datetime2(3)` | Métadonnées |

8 contraintes `CHECK` portent les invariants au plus près de la donnée, pas
seulement dans le code Python : `CK_profils_niveau`, `CK_profils_type_jour`,
`CK_profils_jour_semaine`, `CK_profils_forme_maille`,
`CK_profils_valeurs_positives`, `CK_profils_bornes`, `CK_profils_nb_jours`,
`CK_profils_ecart_type_defini`.

## 4. Clé métier

```
(niveau_agregation, produit_id, jour_semaine, plage_horaire_id, type_jour)
```

Portée par l'index `UX_profils_cle` **UNIQUE CLUSTERED**. `profil_id` n'est
**pas** la clé métier : un recalcul complet pourrait renuméroter les profils sans
que le sens de la table change.

`plage_horaire_id` est nullable, et SQL Server traite tous les NULL d'un index
unique comme **égaux entre eux** — exactement le comportement voulu : une seule
ligne par produit / jour de semaine / type de jour à la maille `jour`. Même
raisonnement qu'en P8-2.

## 5. Calculs

Un `groupby` sur la clé métier, six agrégats :

| Colonne | Calcul |
|---|---|
| `nb_transactions_moyen` | `mean` |
| `nb_transactions_median` | `median` |
| `ecart_type` | `std` — **ddof = 1** (échantillon), défaut pandas |
| `nb_transactions_min` / `_max` | `min` / `max` |
| `nb_jours_analyse` | `size` |

### La règle centrale : le zéro et l'absence

> Un zéro **présent** dans `monitoring_activite_produits` est un vrai zéro et
> **compte** dans la statistique. Un créneau **absent** est un inconnu et n'est
> **pas fabriqué**.

Aucun `reindex`, aucun `fillna(0)`, aucune grille 96 × 7. Les confondre écraserait
toutes les moyennes vers le bas, d'autant plus fort que le produit est
intermittent. C'est visible dans les données réelles : `nb_jours_analyse` varie de
1 à 8 selon le créneau, au lieu d'être uniformément à 8.

### Deux pièges fermés

1. **`groupby(dropna=True)`** — pandas exclut silencieusement les groupes à clé NA.
   Sans substitut entier, **tous les profils journaliers auraient disparu** sans un
   mot d'erreur. Test C.
2. **`NULL = NULL` est INCONNU en SQL** — sans la clause explicite
   `OR (… IS NULL AND … IS NULL)` dans le `MERGE`, chaque profil journalier serait
   réinséré à chaque rejeu et violerait l'index unique. Test T2.

Une valeur négative **lève** (un comptage ne peut pas être négatif) ; un NA est
écarté du calcul et signalé, jamais converti en zéro.

## 6. Fenêtre historique

Configurable, valeur unique déclarée à **un seul endroit** :
`FENETRE_SEMAINES_DEFAUT = 8` dans [profils_produits.py](../src/data/profils_produits.py).
Le script la reprend par défaut et ne la redit pas.

Bornes **incluses** : 8 semaines = **56 jours**, pas 57.

**Période exacte du calcul livré : `2026-03-07 → 2026-05-01` (8 semaines).**

`--fin` est obligatoire dans le script : la fenêtre qui a produit un profil doit
être explicite et traçable, jamais déduite silencieusement de l'horloge.

## 7. Produits 15 min

13 produits `lgbm_15min`, `plage_horaire_id` ∈ 1..96 → **8 085 profils**.

## 8. Produits heure

5 produits `lgbm_heure`, `plage_horaire_id` ∈ 1..24 → **770 profils**.
Leurs données ne sont jamais traitées comme des créneaux 15 min : la maille du
registre fait foi, et une ligne dont la maille en source ne correspond pas à la
maille de service du produit est écartée et comptée dans le rapport.

## 9. Produits jour

3 produits de Classe 2 (`regle_paie`, `mm7`, `mm56`), `plage_horaire_id = NULL`
→ **22 profils**. Jamais éclatés en 96 créneaux — la contrainte
`CK_profils_forme_maille` le rend structurellement impossible.

**Ce qui est calculé** : exactement les six mêmes agrégats, sur le volume
journalier. C'est l'application mécanique de la même formule.

**Ce qui reste hors périmètre** : aucune règle `regle_paie` / `mm7` / `mm56` n'est
rejouée ici. Ce sont des *prévisions*, elles vivent dans P8-3, et les mêler au
profil confondrait deux natures d'information.

## 10. Hors périmètre

Les 25 produits `statut: hors_perimetre` ne reçoivent **aucune ligne**. Leur
activité reste stockée dans `monitoring_activite_produits` à la maille `jour`
(convention de stockage P8-2), mais leur fabriquer un profil destiné au
forecasting leur donnerait une référence qu'ils n'ont pas. **L'absence est le
résultat.**

Le périmètre n'est pas décidé ici : il est **lu** dans
`config/routage_produits.yaml`. Contrôle : 13 + 5 + 3 = 21 profilés, 25 exclus, 46 au total.

## 11. `type_jour`

> ⚠️ **`type_jour` n'existait nulle part dans le projet avant P8-6.** Recherche
> exhaustive : 0 occurrence dans le code, les YAML, les CSV, les DDL et les docs.
> C'est une colonne **imposée par la structure de l'encadrant sans définition
> fournie**.

Aucune nouvelle classification n'a été inventée. `type_jour` est **dérivé de la
définition existante** :

```
FERIE   ⟺ la date porte un événement `type == 'ferie_chome'` du référentiel
          data/calendar/*.csv
NORMAL  ⟺ tout le reste
```

C'est **strictement** la définition de `est_ferie` dans
[calendar_features.py](../src/features/calendar_features.py) (`_table_generiques`),
avec le même dépliage par `jours_du_referentiel`. Le test `J2` vérifie l'égalité
des deux ensembles sur 18 mois : **il n'existe pas deux notions de férié dans le
projet.**

### Deux catégories volontairement NON introduites

| Catégorie | Pourquoi elle n'est pas là |
|---|---|
| `WEEKEND` | L'information est déjà portée **sans perte** par `jour_semaine`, autre colonne de la clé métier. L'ajouter croiserait deux fois la même information et fragmenterait les effectifs. |
| `RAMADAN` | Le projet traite le Ramadan comme une **période orthogonale** (`est_ramadan`, `jour_de_ramadan`), pas comme un type de jour. Le promouvoir ici créerait une seconde classification calendaire. |

**Ces deux non-choix sont des décisions en attente d'arbitrage** (voir §18).

## 12. Seuils

`seuil_jaune`, `seuil_orange`, `seuil_rouge` : **les colonnes existent, elles
restent NULL.** Aucune formule n'est inventée, aucune alerte n'est fabriquée.

La politique d'alerte métier n'a pas été arbitrée, et une formule inventée ici
produirait de fausses alertes portant l'autorité de la base. Contrôle en production :
0 ligne sur 8 877 porte un seuil.

## 13. `date_creation`

Posée à l'`INSERT`, **jamais réécrite**. Elle n'apparaît que dans la branche
`INSERT` du `MERGE`. Convention identique à P8-2 et P8-4.

## 14. `date_derniere_maj`

Posée à l'`INSERT`, puis réécrite **uniquement** quand une statistique change
effectivement. Un recalcul à l'identique ne la touche pas — sinon l'idempotence
serait vraie pour les valeurs et fausse pour les métadonnées, et un simple rejeu
se verrait dans la base.

**SQL Server ne met pas cette colonne à jour tout seul** : c'est le `MERGE` qui la
pose explicitement, via `SYSUTCDATETIME()`.

La détection de changement compare la nullité de `ecart_type` par
`CASE WHEN … IS NULL THEN 1 ELSE 0 END` et **non** par
`(cible.x IS NULL) <> (source.x IS NULL)` : en T-SQL, `x IS NULL` est un
**prédicat**, pas une expression comparable par `<>`. La forme parenthésée, légale
en PostgreSQL, est refusée par SQL Server dès la préparation (erreur 102) et
bloquait *toute* écriture en P8-5. Ce piège est fermé ici par construction.

## 15. Local / production

Le seul point de variation est `fabrique_connexion` :

```python
EcrivainProfils()                              # SQL Server via database/connexion.py
EcrivainProfils(fabrique_connexion=autre)      # base double, ou production
```

`database/connexion.py` résout serveur, base et identifiants depuis les variables
d'environnement (`MYWAFACASH_SQL_SERVER`, …). **Une seule implémentation métier**,
locale et production confondues.

## 16. Idempotence

`MERGE … WITH (HOLDLOCK) … OUTPUT $action`, en une passe, sur la clé métier.

**Vérifié sur SQL Server réel** : deuxième exécution du script → `0 insertion,
0 mise à jour, 8 877 inchangées`. Zéro doublon de clé métier en base.

## 17. Tests

[tests/test_profils_produits_p8_6.py](../tests/test_profils_produits_p8_6.py) —
**44 tests, tous verts**, couvrant les critères A à X du plan.

| | Critère | Test |
|---|---|---|
| A | Profils 15 min | `test_a`, `test_a2` |
| B | Profils heure | `test_b` |
| C | Produits jour | `test_c` (piège `dropna`), `test_c2` |
| D | Aucun profil hors périmètre | `test_d`, `test_d2` (registre réel), `test_d3` |
| E | `produit_id` conservé | `test_e` |
| F | Plage 1..96 | `test_f`, `test_f2` |
| G | Plage 1..24 | `test_g`, `test_g2` |
| H | NULL à la maille jour | `test_h`, `test_h2` |
| I | `jour_semaine` correct | `test_i` |
| J | `type_jour` cohérent | `test_j`, `test_j2` (**égalité avec `est_ferie`**), `test_j3` |
| K–P | Moyenne, médiane, écart-type, min, max, nb jours | `test_k` … `test_p3` |
| Q | Zéro réel conservé | `test_q` |
| R | Aucun zéro fabriqué | `test_r`, `test_r2`, `test_r3` |
| S | Absence de doublon | `test_s` |
| T | Rejeu idempotent | `test_t`, `test_t2`, `test_t3` |
| U | `date_creation` | `test_u` |
| V | `date_derniere_maj` | `test_v` |
| W | Seuils NULL | `test_w`, `test_w2`, `test_w3/4/5` (contraintes SQL) |
| X | **Parité Python → SQL Server réel** | `test_x` |

Le double [tests/double_profils.py](../tests/double_profils.py) rejoue les CHECK
de la DDL, avec leurs noms : un double permissif rendrait les tests menteurs.
Il ne dispense **pas** du test sur base réelle — c'est exactement ce qu'une base
double avait manqué en P8-5, où un `MERGE` invalide passait en mémoire et échouait
en base. Le test X ferme ce trou, et se déclare `skip` si SQL Server est
injoignable, **jamais `pass`**.

## 18. Limites et décisions restantes

### Décisions en attente d'arbitrage par l'encadrant

1. **`type_jour` : périmètre des catégories.** Deux valeurs aujourd'hui
   (`NORMAL`, `FERIE`), dérivées de la seule définition existante. Faut-il
   distinguer aussi le Ramadan, la veille de fête, ou le week-end ? Chacune
   fragmenterait les effectifs et exigerait une décision métier (§11).
2. **Profil des produits jour.** Six agrégats sur le volume journalier, sans
   rejouer les règles de Classe 2. Le dashboard veut-il autre chose pour ces
   3 produits (§9) ?
3. **Seuils jaune / orange / rouge.** Entièrement à définir : sur quelle base
   (écart-type, quantile, règle métier), et avec quelle politique d'alerte (§12).
4. **Fenêtre de 8 semaines.** Valeur du dashboard de référence, reprise par
   défaut. À confirmer, et à décider si le dashboard doit pouvoir *choisir* sa
   profondeur — ce qui supposerait de stocker plusieurs fenêtres, donc d'étendre
   la clé métier.

### Limites assumées

- **Le profil ignore la tendance.** Il moyenne 8 semaines sans pondération : un
  produit en croissance verra son profil en retard sur son niveau courant. C'est
  le comportement attendu d'une référence historique, pas un défaut, mais il ne
  faut pas le lire comme une prévision.
- **Effectifs faibles sur les fériés.** 1 451 profils `FERIE`, dont beaucoup à
  `nb_jours_analyse = 1` : sur 8 semaines, un férié donné n'apparaît au plus
  qu'une fois. `ecart_type` y est NULL à juste titre, et `nb_jours_analyse` est
  la colonne qui permet au dashboard de juger de la fiabilité.
- **1 955 profils sur 8 877 reposent sur une observation unique.** Ils sont
  valides mais fragiles ; c'est la conséquence directe du refus de fabriquer des
  zéros.
- **Pas de contrôle de couverture calendaire.** Contrairement à l'inférence (P6),
  le calculateur ne refuse pas une date au-delà de la couverture du référentiel :
  un jour non couvert serait simplement classé `NORMAL`. Sur la fenêtre livrée
  (2026-03-07 → 2026-05-01), la couverture est assurée.
- **Une seule fenêtre stockée à la fois.** Un recalcul sur une autre profondeur
  écrase les profils existants plutôt que de coexister (voir décision 4).

## 18 bis. Correctif de vérification (test X destructeur)

Le test de parité `test_x_parite_python_sql_server` écrit dans la **vraie** base,
puis nettoie ses lignes par `DELETE ... WHERE produit_id IN (...)`. Il utilisait
les identifiants `(7, 8, 9)`. Or **7 est un produit réel du périmètre**, servi à
la maille `jour` : chaque exécution de la suite supprimait donc ses 9 profils
légitimes de `MyWafacash_Dev`. Le symptôme observé était une table à 8 868 lignes
et 2 produits `jour` au lieu de 8 877 et 3 — sans qu'aucun test n'échoue, le
nettoyage étant parfaitement silencieux.

Correctif : le test utilise désormais les identifiants réservés `(907, 908, 909)`,
hors du référentiel projet (qui s'arrête à 46), avec un périmètre explicite. Aucun
identifiant réel ne peut plus être atteint par le `DELETE`.

Contrôle : `8 877` profils avant la suite, `8 877` après, `0` ligne résiduelle
`produit_id > 46`. Le calcul métier lui-même n'est pas modifié.

## 19. Non-régression

| Objet | Avant | Après |
|---|---|---|
| `raw_transactions` | 8 884 029 | **8 884 029** |
| `monitoring_activite_produits` | 48 317 | **48 317** |
| `monitoring_predictions` | 132 | **132** |
| `chargement_batches` | 3 | **3** |
| `batch_agregation_etat` | 5 | **5** |
| `monitoring_profils_produits` | — | **8 877** (nouvelle) |

- Référence P5-G **`10.705375321004464`** : inchangée
  (`test_inference_p7_1_features_fermees.py`, 13/13).
- 208 tests de non-régression pipeline verts (P8-1B, P8-2, P8-3, P8-4, P6-C,
  routage, chaîne complète).
- Aucune modification de `src/inference/`, `predictor.py`, `src/features/`, des
  modèles, des artefacts, du routage, de l'ordonnanceur ni du batch.
- Aucun réentraînement.
