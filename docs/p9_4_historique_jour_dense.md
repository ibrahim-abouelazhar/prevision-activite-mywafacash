# P9-4 — Historique journalier dense et previsions JOUR

## 1. Le probleme

`monitoring_activite_produits` est **sparse** : le batch n'ecrit une ligne que la
ou il a compte au moins une transaction. Une journee sans transaction n'y laisse
aucune trace.

Les trois regles gelees de Classe 2 consomment une serie journaliere construite
par `validate_subgroup_B.serie_journaliere`, qui reindexe sur la grille
calendaire et laisse `NaN` sur les dates absentes. Cette convention est juste en
validation — ou toute date absente etait effectivement inconnue — mais en
production elle confond deux situations :

| situation | verite metier |
|---|---|
| journee cloturee, aucune transaction | le volume vaut **0** |
| journee non cloturee | le volume est **inconnu** |

`RegleClasse2.prevoir_date` compte les jours **connus** (`notna()`), pas
l'etendue de la grille. Les zeros perdus faisaient donc echouer les trois
regles en `historique_insuffisant` alors que la donnee etait la : *Retour Cash
Express* n'avait que **39 jours ecrits** sur 63 jours cloturees, et n'atteignait
jamais les 56 jours exiges par `mm56`.

## 2. La solution

Un module unique, `src/inference/historique_jour.py`, reconstitue la densite
**en amont** du predicteur. Ni les regles, ni le predicteur, ni la table SQL
source ne sont modifies.

### Les trois etats d'une journee

```
ligne reelle presente                -> valeur reelle, conservee telle quelle
aucune ligne + journee cloturee      -> 0.0   (l'absence est une MESURE)
aucune ligne + journee non cloturee  -> NaN   (l'absence est une IGNORANCE)
```

Aucun `fillna(0)` n'apparait dans le code executable : un `fillna` ne sait pas
distinguer les deux absences, et c'est precisement la distinction a tenir.

### Borne gauche — premiere observation reelle

La grille commence a la **premiere ligne reelle du produit**, jamais avant. Un
produit lance le 2026-03-02 n'a pas realise zero transaction en 2025 : il
n'existait pas. Reculer la borne fabriquerait des faux zeros qui feraient passer
une regle pour servable alors que son historique est trop court.

### Borne droite — le watermark batch, jamais l'horloge

La cloture est decidee par `batch_agregation_etat.watermark_date_op` via
`src.api.service_activite.est_traitee`, **reutilisee telle quelle** :

```
journee j cloturee  <=>  minuit(j) + 1 jour <= watermark
```

Le flux interroge est celui de `flux_batch()` (surchargeable par
`MYWAFACASH_BATCH_FLUX`) — meme mecanisme qu'en P9-3b. On ne retient pas le
watermark le plus recent parmi les flux : ce serait laisser un flux d'essai
piloter la production. `datetime.now()` n'est consulte a aucun moment.

### La sentinelle `AUTO`

`None` est une **reponse legitime** de `watermark_batch` (« rien n'est affirme
traite »). Le parametre `watermark` vaut donc `AUTO` par defaut, et non `None` :
sans cette distinction, un appelant passant `None` explicitement pour verifier
qu'aucun zero n'est fabrique retombait silencieusement sur la base reelle. Ce
defaut a ete revele par le test `test_f_bis`.

## 3. Constat sur la base reelle

Watermark du flux `demo_p8_6a` : **2026-05-04 09:10** -> dernier jour cloture
**2026-05-03**, jour prevu **2026-05-04**.

| produit | id | regle | 1re observation | grille | reels | zeros | NaN | connus | besoin |
|---|---|---|---|---|---|---|---|---|---|
| Annulation cash express | 7 | `mm7` | 2025-01-01 | 488 | 56 | 432 | 0 | 488 | 7 |
| Retour Cash Express | 28 | `mm56` | 2026-03-02 | 63 | 39 | 24 | 0 | 63 | 56 |
| Virement recu | 33 | `regle_paie` | 2025-01-02 | 487 | 44 | 443 | 0 | 487 | 93 |

**Produit 28** : 63 jours connus pour 56 exiges — marge de **7 jours**. Le seuil
est franchi sans qu'aucun jour n'ait ete fabrique avant sa premiere observation.

## 4. Resultats

| produit | strategie | statut | prediction |
|---|---|---|---|
| Annulation cash express | `mm7` | `ok` | 1.8571428571428572 |
| Retour Cash Express | `mm56` | `ok` | 1.0 |
| Virement recu | `regle_paie` | `ok` | 1616.6666666666667 |

Controle independant de `mm7` : les 7 derniers jours connus sont
`[3, 2, 1, 7, 0, 0, 0]`, de moyenne `1.8571428571428572` — identique au bit pres
a la sortie du moteur. Aucune formule n'est recopiee : les regles sont appelees
telles quelles.

## 5. Absence de fuite

- date maximale de l'historique = **2026-05-03** = dernier jour cloture ;
- **0** ligne posterieure a cette date ;
- le jour prevu (2026-05-04) est **absent** de l'historique soumis ;
- la causalite reste garantie deux fois en aval : `prevoir_date` tronque a
  `date - 1 jour`, et les regles gelees sont en passe strict.

## 6. Persistance

`dbo.monitoring_predictions`, base `MyWafacash_Dev` sur `pc\SQLEXPRESS` :

| | avant | apres |
|---|---|---|
| total | 155 | 158 |
| 15min | 130 | 130 |
| heure | 25 | 25 |
| jour | 0 | 3 |

Les trois lignes `jour` portent `plage_horaire_id`, `heure_debut` et `heure_fin`
a `NULL` — aucun faux creneau 1..96. Trois rejeux successifs laissent le total a
158 : le MERGE corrige en P8-5 est idempotent. Le `CHECKSUM_AGG` des lignes
15min/heure est inchange (`1465268192`).

## 7. Fichiers

- **cree** `src/inference/historique_jour.py`
- **cree** `scripts/prevoir_jour.py`
- **cree** `tests/test_historique_jour_p9_4.py` (17 tests, proprietes A..J)
- **cree** `docs/p9_4_historique_jour_dense.md`

Aucun modele reentraine, aucun artefact modifie, aucune modification de
`regles.py`, `predictor.py`, `source_activite.py`, `ordonnanceur.py`,
`service_activite.py`, `batch_agregation.py` ni du dashboard.
