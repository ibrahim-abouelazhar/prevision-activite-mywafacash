# P10 — Agrégation historique (backfill)

`scripts/agreger_historique.py`

## 1. Pourquoi cet outil existe

`dbo.monitoring_activite_produits` ne contenait, au moment de l'audit,
**66 dates distinctes** sur une amplitude de 489 jours :

| Bloc | Dates | Origine |
|---|---|---|
| 2025-01-01 → 2025-01-03 | 3 | validation P8-2 |
| **2025-01-04 → 2026-03-01** | **0 / 423 jours** | jamais agrégé |
| 2026-03-02 → 2026-05-04 | 63 (2026-04-29 manquant) | amorce P8-5 + démo |

`dbo.raw_transactions`, elle, couvre 2025-01-01 → 2026-07-27 (8,88 M lignes).
Le passé **existe** ; il n'a simplement jamais été agrégé.

Ce trou n'est pas seulement une lacune d'affichage. Le calcul des profils
(P9-13) déduit un zéro pour toute période **absente de la table mais couverte
par le watermark**. Comme le watermark est à 2026-05-04, chacun des 423 jours
manquants serait déclaré « couvert, aucune transaction » : demander un profil
sur 52 occurrences fabriquerait ~301 jours à zéro et diviserait les moyennes
par ~5. **Le backfill est donc le préalable à toute extension de la fenêtre de
profil.**

## 2. Agrégation normale ≠ agrégation historique

| | Batch incrémental (P8-2) | Backfill historique (P10) |
|---|---|---|
| Point d'entrée | `Batch.executer(borne_haute)` | `scripts/agreger_historique.py` |
| Fenêtre | `]watermark, borne_haute]` | `[--debut, --fin]`, explicite |
| Watermark | lu **et avancé** | **ni lu, ni écrit** |
| `batch_agregation_etat` | mis à jour | jamais ouverte |
| Retardataires | rattrapés via `_row_id` | hors sujet (le passé est stable) |
| Découpage | pas de N minutes | tranches de N **jours** |
| Refus | `borne_haute` < watermark | aucun : le passé est le sujet |

**Le calcul, lui, est le même.** Le script n'implémente aucune agrégation : il
appelle `AgregateurBatch.agreger()` puis `EcrivainMonitoring.ecrire()` — les
classes validées en P8-2 (25 tests) — via `SourceSql` pour la lecture. Il n'y a
toujours qu'une seule définition du comptage dans le projet.

Ce qu'il contourne est l'**orchestration**, pas le métier : `Batch.executer`
refuserait une borne antérieure au watermark (garde-fou volontaire), coûterait
des centaines de milliers de cycles, et déplacerait la borne que le dashboard,
l'ordonnanceur et les profils lisent pour distinguer un vrai zéro d'une
ignorance.

## 3. Commandes

### Dry-run (à faire en premier, toujours)

```bash
python -m scripts.agreger_historique \
    --debut 2025-05-06 --fin 2025-05-12 --tranche-jours 7 --dry-run
```

Le dry-run **lit et agrège réellement**, puis n'écrit rien. C'est délibéré :
c'est la seule façon de détecter, avant d'engager quoi que ce soit, un libellé
produit absent de `config/routage_produits.yaml` — sur lequel `AgregateurBatch`
lève `BatchInvalide`. Un an d'historique peut contenir un produit que les
9 semaines actuelles n'ont jamais montré.

En dry-run, `EcrivainMonitoring` n'est **pas construit** : l'absence d'écriture
n'est pas une précaution conditionnelle, c'est l'absence de l'objet capable
d'écrire.

### Backfill réel

```bash
python -m scripts.agreger_historique \
    --debut 2025-05-06 --fin 2026-05-04 --tranche-jours 7
```

> **Ce backfill complet n'a pas été exécuté.** Seul un dry-run d'une semaine
> (2025-05-06 → 2025-05-12) a été lancé à ce jour : 89 185 transactions lues,
> 5 097 lignes d'agrégat, 0,4 s, aucun libellé inconnu. La tranche pilote en
> écriture reste à faire.

## 4. Rôle de `--tranche-jours`

Deux fonctions distinctes.

**Borner la mémoire.** La fenêtre 2025-05-06 → 2026-05-04 représente
**5 915 098 transactions** ; on ne les charge pas d'un bloc. Une tranche de
7 jours en charge ~90 000.

**Ne jamais couper une période.** Le batch écrit une ligne par période (15 min,
heure, jour) et l'écrit **en valeur absolue**. Si une frontière de tranche
tombait au milieu d'une période, chaque moitié serait comptée seule, puis la
seconde **écraserait** la première au lieu de s'y ajouter — un sous-comptage
totalement silencieux.

Les trois mailles sont toutes contenues dans une journée. Les frontières sont
donc alignées sur **minuit**, quelle que soit la valeur de `--tranche-jours` :

```
tranche k   : ]minuit(j_k) - ε , minuit(j_k + N) - ε]
tranche k+1 : ]minuit(j_k + N) - ε , ...]
```

La borne haute d'une tranche **est** la borne basse de la suivante ; comme la
première est incluse et la seconde exclue (convention de `SourceTransactions`,
reprise telle quelle), l'union est une partition : ni trou, ni recouvrement.
`ε` vaut 1 µs — même principe que le recul d'1 s de
`AgregateurBatch.recalculer`, en plus serré.

Corollaire vérifié par test : `--tranche-jours 1`, `3`, `7` ou `14` produisent
un **état final identique**. Le découpage est un détail d'exécution, pas une
variable du résultat.

## 5. Garanties

### Le watermark n'est pas modifié

Le script n'importe ni `Batch`, ni `TABLE_ETAT`. Il n'appelle ni `lire_etat`,
ni `ecrire_etat` — les deux seuls accès au watermark dans tout le projet. Ses
imports projet sont clos à trois modules : `database.connexion`,
`src.data.batch_agregation`, `src.data.source_transactions`. Vérifié par AST,
pas par relecture (`test_06b`, `test_06c`), et par comportement : un flux témoin
posé avant le backfill est retrouvé intact après (`test_06`).

### Aucun `DELETE`

Le script **ne contient aucune instruction SQL**. C'est plus fort que « il ne
supprime rien aujourd'hui » : il ne peut pas. Tout le SQL vient de
`EcrivainMonitoring`, dont la seule instruction est un `MERGE`. Vérifié par
`test_07b`, qui scanne les littéraux de chaîne hors docstrings.

`monitoring_predictions` n'est jamais ouverte : ni `EcrivainPredictions`, ni
`Predicteur`, ni `Ordonnanceur` n'entrent dans le processus (`test_07`).

### Rejouable et interruptible

Le `MERGE` écrit en valeur absolue, sur la clé unique `UX_monitoring_agregat`.
Retraiter une tranche déjà traitée réécrit les mêmes comptages, ne crée aucun
doublon, et ne touche même pas `date_derniere_maj` quand la valeur ne change
pas — deuxième passage : **0 insertion, 0 mise à jour, tout inchangé**
(`test_08`).

Une interruption à la tranche 12 se reprend en relançant **la même commande**.
Une tranche en échec arrête le traitement plutôt que de laisser un historique
troué dont rien ne dirait où.

### Invariants contrôlés à chaque tranche

1. **Conservation** — la somme des comptages égale le nombre de transactions
   lues. Un écart signalerait une ligne perdue ou dupliquée par le découpage.
2. **Confinement** — aucune `date_plage` ne sort des journées de la tranche.
   Une période d'un jour voisin prouverait qu'une frontière a coupé une période.

Les deux lèvent `BatchInvalide` et arrêtent le script.

## 6. Contrôle de couverture après le backfill

Le backfill ne se conclut pas sur « le script a terminé sans erreur » : la
table est **sparse**, donc un jour sans aucune ligne est indiscernable d'un jour
jamais traité. C'est exactement ce silence qui a laissé passer le trou de
423 jours et le 2026-04-29 manquant.

À exécuter après le backfill, en lecture seule :

```sql
-- 1. Profondeur réelle : dates DISTINCTES, pas amplitude
SELECT MIN(date_plage), MAX(date_plage), COUNT(DISTINCT date_plage)
FROM   dbo.monitoring_activite_produits;

-- 2. Les jours manquants de la fenêtre visée
WITH jours AS (
    SELECT CAST('2025-05-06' AS date) AS j
    UNION ALL SELECT DATEADD(day, 1, j) FROM jours WHERE j < '2026-05-04'
)
SELECT j FROM jours
WHERE NOT EXISTS (SELECT 1 FROM dbo.monitoring_activite_produits m
                  WHERE m.date_plage = jours.j)
OPTION (MAXRECURSION 400);
```

Attendu : `COUNT(DISTINCT date_plage) = 364` sur 2025-05-06 → 2026-05-04, et une
seconde requête **vide**.

Puis, et seulement alors, la décision `NB_OCCURRENCES_DEFAUT : 8 → 52` de
`src/data/profils_produits.py` peut être prise sur des données réelles.

## 7. Tests

`tests/test_agreger_historique_p10.py` — **29 tests**, tous en mémoire
(`SourceMemoire` + `EcrivainMemoire` de P8-2). Aucune instance SQL Server
requise, les 8,88 M transactions réelles ne sont jamais lues.

| # | Objet |
|---|---|
| 1 | Validation des arguments (plage vide, tranche ≤ 0, date mal formée, défauts) |
| 2 | Découpage : tranches pleines, dernière tranche courte, couverture exacte d'un an |
| 3 | Frontières : bornes chaînées, minuit pile compté une fois, conservation, garde-fou de confinement |
| 4 | Le moteur existant est bien celui qui est appelé ; les trois mailles sortent |
| 5 | Dry-run : rien n'est écrit, même avec un écrivain fourni |
| 6-7 | Watermark intact, imports clos, aucun SQL, aucune prédiction |
| 8 | Rejeu sans doublon ; découpages 1/3/7/14 → état final identique |
| 9 | Produit inconnu détecté, y compris en dry-run |
| 10 | Bout en bout sur 3 jours ; tranche vide non fatale |

## 8. Points ouverts avant le pilote en écriture

- **Durée d'écriture non mesurée.** `EcrivainMonitoring.ecrire` exécute le
  `MERGE` **ligne par ligne**. À 5 097 lignes par semaine, un an représente
  ~265 000 aller-retours ODBC. La lecture est négligeable (0,4 s/semaine
  mesurés) ; l'écriture est l'inconnue. Le pilote d'une semaine doit servir à
  la mesurer avant d'extrapoler.
- **Effet sur les prédictions.** Rien n'est écrit dans `monitoring_predictions`,
  mais les features ML lisent `monitoring_activite_produits` (120 jours relus
  par `SourceMonitoringSql`). Ajouter de l'historique change ce que le moteur
  voit — dans le bon sens, puisqu'il lit aujourd'hui un trou — mais une
  prédiction rejouée après backfill ne sera plus comparable bit à bit à une
  prédiction d'avant.
- **Dry-run étendu.** Le dry-run n'a couvert qu'une semaine. Un dry-run sur la
  fenêtre complète reste le moyen le moins coûteux de garantir qu'aucun libellé
  inconnu ne dort dans les 5,9 M transactions.
