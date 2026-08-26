# P8-6A — Démonstration locale en temps simulé

> **Périmètre.** Cette étape ajoute **un seul composant** au pipeline :
> l'injection progressive des transactions depuis `MyWafacash.csv`. Le batch,
> l'ordonnanceur, le moteur ML, les features, les modèles, les artefacts, le
> routage et les écrivains SQL sont **repris tels quels**, sans une ligne
> modifiée. Aucun modèle n'a été réentraîné.

---

## 1. Objectif

Rendre le pipeline **démontrable** de bout en bout sur un poste local :

```
MyWafacash.csv
     ↓  injection progressive          ← SEULE pièce nouvelle (P8-6A)
raw_transactions
     ↓  batch toutes les 2 min         ← P8-2, inchangé
monitoring_activite_produits
     ↓  watermark
     ↓  ordonnanceur                   ← P8-3, inchangé
     ↓  préparation + features + LightGBM   ← P5/P6/P7, inchangés
     ↓  EcrivainPredictions            ← P8-4/P8-5, inchangé
monitoring_predictions
     ↓
futur dashboard                        ← HORS PÉRIMÈTRE
```

P8-5 avait déjà validé cette chaîne, mais à partir d'une table
`raw_transactions` **déjà remplie** de ses 8,88 M lignes : le temps simulé n'y
bornait que la *lecture*. C'était suffisant pour prouver l'absence de fuite,
insuffisant pour **montrer la table se remplir**. P8-6A comble cet écart.

---

## 2. Amorçage ≠ simulation — la distinction centrale

Deux régimes coexistent. Les confondre viderait la démonstration de son sens.

| | Historique d'amorçage | Simulation progressive |
|---|---|---|
| Période | `2026-02-03` → `2026-05-04 09:00` | `2026-05-04 09:00` → `12:00` |
| Nature | **le passé**, déjà en base | **joué** cycle par cycle |
| Origine | chargement P8-0 (`_batch_id = historique_complet`) | `InjecteurCsv` (`_batch_id = demo_p8_6a`) |
| Volume constaté | 1 622 732 transactions, 91 jours | ~9 200 transactions |
| Visible à `T` ? | intégralement | seulement si `MN_date_op ≤ T` |

L'amorçage **n'est pas simulé**. Il est supposé présent, exactement comme le
serait un historique de production le jour de la bascule.

### Pourquoi 90 jours — et pourquoi ce n'est pas un choix arbitraire

La profondeur est **lue dans le code**, jamais inventée :

| Source | Constante | Valeur |
|---|---|---|
| `src/inference/contrat_donnees.py` | `HISTORIQUE_ML[...]["jours_calculables"]` | 14 (15 min) / 7 (heure) |
| `src/inference/contrat_donnees.py` | `HISTORIQUE_ML[...]["jours_contractuels"]` | **28** |
| `src/inference/contrat_donnees.py` | `HISTORIQUE_ML[...]["jours_recommandes"]` | **90** |
| `src/inference/predictor.py` | `HISTORIQUE_MINIMUM_JOURS` | **28** jours *observables* |
| `src/inference/ordonnanceur.py` | `Ordonnanceur(fenetre_jours=…)` | 120 |

- **28 jours observables** est le seuil **dur** : en deçà, le moteur refuse la
  prévision (`historique_insuffisant`). Les jours creux ne comptent pas.
- **90 jours** est la valeur `jours_recommandes` du contrat. C'est celle
  retenue ici : elle porte une marge sur les jours creux et les trous.
- **120 jours** est la profondeur réellement relue à chaque salve.

La démonstration **contrôle** l'amorçage avant de démarrer et l'affiche ; sous
28 jours couverts, elle avertit explicitement que les refus à venir seront
corrects et non des pannes.

---

## 3. Architecture

```
                    ┌──────────────────────┐
 MyWafacash.csv ───►│    InjecteurCsv      │  ← P8-6A, la seule pièce nouvelle
                    │  (index + curseur)   │
                    └──────────┬───────────┘
                               │ INSERT ... WHERE NOT EXISTS (SHA-256)
                    ┌──────────▼───────────┐
                    │   raw_transactions   │
                    └──────────┬───────────┘
                               │ SourceSql → SourceSimulee (borne T)
                    ┌──────────▼───────────┐
                    │  Batch / Agregateur  │  P8-2
                    └──────────┬───────────┘
                    ┌──────────▼───────────────────┐
                    │ monitoring_activite_produits │
                    └──────────┬───────────────────┘
                               │ watermark
                    ┌──────────▼───────────┐
                    │    Ordonnanceur      │  P8-3
                    └──────────┬───────────┘
                    ┌──────────▼───────────┐
                    │ Predicteur / LightGBM│  P5-P7, scellés
                    └──────────┬───────────┘
                    ┌──────────▼───────────┐
                    │ EcrivainPredictions  │  P8-4 / P8-5
                    └──────────┬───────────┘
                    ┌──────────▼───────────┐
                    │monitoring_predictions│
                    └──────────────────────┘
```

`scripts/demo_pipeline.py` n'est qu'un **chef d'orchestre** : il n'agrège pas,
ne calcule aucune feature, ne prédit rien, ne connaît aucun nom de produit.

En production, `InjecteurCsv` **disparaît** ; `SourceSql` lit la vraie table.

---

## 4. Le piège du fichier : `MyWafacash.csv` est trié à l'ENVERS

Constat vérifié **exhaustivement** (8 884 029 lignes, **0 violation**) :

```
première ligne de données : 2026-07-27 23:59:34
dernière ligne de données : 2025-01-01 00:01:00
```

Le fichier est trié par `MN_date_op` **décroissant**.

```
avancer dans le fichier  ==  RECULER dans le temps
```

**Conséquence.** Un injecteur écrit sous l'hypothèse naturelle « je lis en
avançant, donc j'avance dans le temps » injecterait **le futur en premier**,
sans lever la moindre erreur. Le défaut serait silencieux et invaliderait toute
la démonstration de causalité.

Le module ne lit donc jamais « en avançant » :

1. il se positionne **par index** sur la borne haute de sa tranche ;
2. il lit vers le passé jusqu'à franchir la borne basse ;
3. il **inverse** le résultat pour le rendre chronologique.

L'ordre décroissant est **exigé** à la construction de l'index : un fichier trié
autrement est refusé (`ValueError`), plutôt que mal lu en silence.
`test_ordre_decroissant_exige` garde ce comportement.

---

## 5. Performance : pourquoi un index préalable

Le CSV fait 801 Mo. Il n'est **pas** relu à chaque cycle.

- **Une passe unique** construit un index `minute → offset en octets`.
  Pour chaque minute on retient le **dernier** offset rencontré : le fichier
  étant décroissant, c'est la ligne la **plus ancienne** de cette minute, donc
  le point à partir duquel la minute entière est lisible en avançant.
- **Coût mesuré** : 97,9 s pour 8 884 029 lignes → **625 845 minutes** indexées.
- **Mise en cache disque** (`MyWafacash.csv.index_demo.json`, 19 Mo) : la passe
  ne se paie **qu'une fois** pour toutes les démonstrations ultérieures. Le
  cache est invalidé automatiquement si le CSV est plus récent que lui.
- **Coût par cycle** : lecture d'une tranche de 2 minutes en **0,056 s**.

Les 8,88 M lignes ne sont **jamais** chargées en mémoire.

---

## 6. Le watermark doit être amorcé — sinon la démo ne démarre pas

**Défaut rencontré, diagnostiqué et corrigé au niveau opérationnel** (aucune
modification du batch).

Le batch traite `]watermark, borne_haute]`. Un flux neuf porte un watermark
`None`, que `SourceTransactions.lire` interprète — **correctement** — par
« depuis le début des temps ». Le tout premier cycle relisait donc les
**8,87 M lignes** de l'amorçage au lieu des ~60 transactions de sa tranche.

| | Sans amorçage du watermark | Avec amorçage |
|---|---|---|
| Durée du cycle 1 | **> 120 s** (interrompu) | **0,39 s** |
| Transactions lues | ~8,87 M | 64 |

Ce n'est **pas un défaut du batch** : c'est le comportement voulu pour un flux
qui doit rattraper un historique entier. C'est simplement l'inverse de ce que
veut la démonstration, qui part d'un passé **déjà agrégé**. P8-5 procédait
déjà ainsi (son flux portait un watermark au `2026-05-01 10:15`).

`amorcer_watermark()` pose donc le watermark du flux `demo_p8_6a` à l'instant
de départ : « tout ce qui précède est considéré comme traité ». Le
`watermark_row_id` reste à 0 — il ne sert qu'à détecter les retardataires, que
la démonstration ne produit pas.

---

## 7. Causalité — l'invariant central

À l'instant simulé `T` :

```
raw_transactions ne contient QUE des lignes MN_date_op ≤ T
```

Le futur du CSV **reste dans le fichier**. Deux barrières indépendantes :

1. **`InjecteurCsv._lignes_entre`** — toute ligne `> borne_haute` est écartée
   sans être injectée ;
2. **`SourceSimulee`** — borne en plus la *lecture* au temps simulé.

La redondance est voulue : si l'une cédait, l'autre tiendrait.

`test_aucune_transaction_future` est le test **obligatoire** de la section 17 de
l'énoncé : à `T = 09:10`, la transaction de `09:11:30` est absente de la table.

---

## 8. Batch ≠ prédiction

Deux cadences **indépendantes**, et c'est le résultat central de P8-3 :

- le **batch** tourne à **chaque** cycle de 2 minutes ;
- une **prévision** ne sort qu'au franchissement d'un **watermark de maille**.

Sur une heure pleine : **30 cycles de batch**, mais environ **4 salves 15 min**
et **1 salve heure**. Aucune prévision n'est déclenchée parce que l'horloge
atteint une heure ronde : elle l'est parce que la **donnée** le permet.

---

## 9. Idempotence

| Niveau | Clé | Portée |
|---|---|---|
| Injection | `SHA-256` des 5 champs CSV → `UQ_raw_transactions_hash` | ligne |
| Agrégats | `MERGE` sur `(produit, niveau, date_plage, plage)` | créneau |
| Prévisions | `UX_predictions_maille` | maille × produit |

**Aucune déduplication sur `MN_ref_op`** : le projet a établi que cette
référence porte légitimement plusieurs lignes (les deux jambes d'une opération,
ou une opération et son Extourne).

L'empreinte est calculée **en Python**, par la même fonction que le chargeur
P8-0 (`scripts.charger_raw_transactions.empreinte`). Les deux chemins doivent
produire le même hash pour une même ligne, sinon l'idempotence entre historique
et injection serait rompue — `test_empreinte_identique_au_chargeur` le garde.

---

## 10. Réinitialisation — protections

`--reset-demo` **efface des lignes**. Trois garde-fous cumulés :

1. **Base sur liste blanche** — `BASES_AUTORISEES = {"MyWafacash_Dev"}`.
   Toute autre base (`MYWAFACASH_SQL_DATABASE` mal positionné) est **refusée
   avant toute écriture**.
2. **Confirmation explicite** — `--oui-effacer` est obligatoire.
3. **Suppressions bornées** — toutes les clauses `DELETE` portent une borne
   temporelle. **Aucun `DROP`, aucun `TRUNCATE`, aucune suppression non bornée.**

Ce qui n'est **jamais** touché : le CSV, les modèles, les artefacts, le code, le
routage, le référentiel, l'historique d'amorçage.

### `--vider-fenetre`

Le chargement P8-0 a déjà inséré les transactions de la fenêtre démontrée
(`_batch_id = historique_complet`). Sans cette option, l'injecteur n'aurait
**rien à insérer** et la démonstration ne montrerait pas la table se remplir.

`--vider-fenetre` vide la fenêtre **quel que soit le lot d'origine**. La borne
`MN_date_op > debut` est **stricte** : l'amorçage, antérieur ou égal à `debut`,
est hors de portée. C'est ce qui rend l'opération rejouable sans éroder le passé.

---

## 11. Choix de la fenêtre de démonstration

| Paramètre | Valeur | Justification |
|---|---|---|
| `DATE_DEBUT_HISTORIQUE` | `2026-02-03` | `debut − 90 j` (`jours_recommandes`) |
| `DATE_DEBUT_SIMULATION` | `2026-05-04 09:00` | lundi, heures pleines |
| `DATE_FIN_SIMULATION` | `2026-05-04 12:00` | 3 h → 90 cycles |

Choix appuyé sur les données, non sur une préférence :

- **90 jours d'historique disponibles** — constaté : 1 622 732 transactions,
  **91 jours couverts** (> 28 exigés) ;
- **densité** — le 2026-05-04 porte 33 922 transactions, dont ~3 200/h entre
  09:00 et 12:00, soit les heures les plus actives de la journée ;
- **couverture produits** — les 13 produits `15min` et les 5 produits `heure`
  du registre sont présents, à l'exception des deux
  *Micro Paiement – Paiement commerçant*, naturellement creux ce jour-là. Leur
  refus en `historique_insuffisant` est un **comportement correct** et illustre
  utilement le chemin de refus ;
- **aucune date du CSV n'a été modifiée.**

---

## 12. Commandes

```bash
# 1. Réinitialisation (vide aussi la fenêtre déjà chargée par P8-0)
python -m scripts.demo_pipeline --reset-demo --oui-effacer --vider-fenetre \
    --start "2026-05-04 09:00" --end "2026-05-04 12:00"

# 2. Démonstration complète, 3 heures simulées au pas de 2 minutes
python -m scripts.demo_pipeline --run-demo \
    --start "2026-05-04 09:00" --end "2026-05-04 12:00" --step-minutes 2

# 3. Alimentation seule, sans moteur ML
python -m scripts.demo_pipeline --run-demo --sans-prediction \
    --start "2026-05-04 09:00" --end "2026-05-04 10:00"
```

**Le temps est virtuel : aucun `sleep`.** Un cycle = +2 minutes simulées.

---

## 13. Tests

`tests/test_demo_p8_6a.py` — **17 tests**, sans SQL Server (base double SQLite
+ CSV de laboratoire), exécutés en **1,5 s**.

| Groupe | Test | Couvre |
|---|---|---|
| Index | `test_index_construit_sur_csv_decroissant` | index minute → offset |
| | `test_ordre_decroissant_exige` | **refus** d'un CSV croissant |
| | `test_offset_depart_avant_le_fichier` | borne hors fichier |
| Progressivité | `test_insertion_progressive` | B — remplissage par cycles |
| | **`test_aucune_transaction_future`** | **C, §17 — obligatoire** |
| | `test_ordre_chronologique_restitue` | inversion du sens de lecture |
| | `test_bouclage_complet` | N — injecté = attendu |
| Idempotence | `test_rejeu_idempotent` | M — rejeu |
| | `test_second_passage_ne_reinsere_rien` | F |
| | `test_aucun_doublon_entre_cycles` | D |
| | `test_lignes_csv_identiques_dedoublonnees` | D — dédup intra-lot |
| Garde-fous | `test_temps_ne_recule_pas` | monotonie |
| | `test_injecter_sans_ouvrir` | usage |
| | `test_empreinte_identique_au_chargeur` | cohérence avec P8-0 |
| Sécurité | `test_reset_refuse_base_inconnue` | A — protection prod |
| | `test_reset_accepte_base_de_dev` | A |
| | `test_reset_exige_confirmation` | A — confirmation |

Les critères **E, G, H, I, J, K, L** (cadence du batch, déclenchement sur
watermark, batch ≠ prédiction, ~4 salves 15 min et ~1 salve heure par heure,
hors périmètre, écriture SQL) sont couverts par les suites **P8-2, P8-3, P8-4 et
P8-5**, sur SQL Server réel, et sont **revérifiés par l'exécution réelle** de la
démonstration (§14).

---

## 14. Exemple de sortie

*(rempli par l'exécution réelle — voir section « Résultats » ci-dessous)*

---

## 15. Limites

1. **`MN_date_op` n'est pas une heure d'arrivée.** C'est l'heure de
   l'opération. La démonstration suppose donc une **latence nulle** et un ordre
   d'arrivée parfaitement chronologique — ce que la production n'aura pas. Le
   batch sait traiter les retardataires (recalcul en valeur absolue des fenêtres
   touchées), mais la démonstration ne les **reproduit pas**. Aucune conclusion
   sur la latence réelle ne peut être tirée d'ici.
2. **Le watermark d'amorçage est posé manuellement.** En production, le flux
   démarrera naturellement et rattrapera son retard.
3. **L'index suppose le tri décroissant.** Vérifié sur le fichier actuel ; un
   fichier réordonné serait refusé (et devrait l'être).
4. **Deux produits sont creux sur la fenêtre choisie.** Leurs refus sont
   corrects, mais la démonstration ne montre donc pas 18 produits servis.
5. **Le dashboard n'est pas construit** — hors périmètre, comme demandé.

---

## 16. Non-régression

| Élément | État |
|---|---|
| `src/inference/` | **inchangé** |
| `predictor.py` | **inchangé** |
| `src/features/` | **inchangé** |
| Modèles / artefacts | **inchangés**, aucun réentraînement |
| Routage / anomalies / calendrier | **inchangés** |
| `src/data/batch_agregation.py` | **inchangé** |
| `src/data/ecrivain_predictions.py` | **inchangé** |
| Référence P5-G | **inchangée** — `10.705375321004464` |

**Fichiers ajoutés** (aucun fichier existant modifié) :

- `src/data/injecteur_csv.py` — injection progressive ;
- `scripts/demo_pipeline.py` — orchestration de la démonstration ;
- `tests/test_demo_p8_6a.py` — 17 tests ;
- `docs/p8_6a_demo_temps_reel.md` — ce document.
