# P9-3b — Le watermark du batch expose a l'API

Etape PREPARATOIRE a la densification. Elle ne densifie rien : elle rend
disponible a l'API la borne temporelle reellement traitee par le batch, qui est
l'information manquante sans laquelle la densification serait fausse.

`monitoring_activite_produits` reste SPARSE. Aucun zero n'est ecrit en base.

## 1. Le probleme

L'API decidait de tout avec `datetime.now()` (`service_activite.disponibilite`).
L'horloge repond a « cette periode est-elle passee ? ». Elle ne repond pas a
« la donnee est-elle arrivee ? ». Or une periode close depuis une heure reste
vide si le batch a une heure de retard, et l'API ne pouvait pas distinguer :

| cas | table SPARSE | interpretation correcte |
|---|---|---|
| periode traitee, aucune transaction | aucune ligne | `reel = 0` — l'absence est une **mesure** |
| periode non traitee | aucune ligne | `reel = null` — l'absence est une **ignorance** |

Les deux se presentent identiquement. Il faut une seconde information.

## 2. Les trois candidats audites

| candidat | ce que c'est | verdict |
|---|---|---|
| `batch_agregation_etat.watermark_date_op` | jusqu'ou le batch a traite le TEMPS | **retenu** |
| `source_activite.watermark(lignes, niveau)` | `MAX(heure_debut) + pas` des lignes **ecrites** | rejete |
| `source_activite.ancre(niveau)` | `MAX(date_plage)`, donc un JOUR | rejete |

`source_activite.watermark` se deduit des lignes ecrites. Une periode sans
transaction n'ecrit aucune ligne, donc ne la fait pas avancer : elle confond
exactement les deux cas a distinguer. `ancre` a la meme faiblesse et n'a en plus
aucune resolution intra-journaliere.

`watermark_date_op` est la seule qui convienne, et pour une raison precise : le
batch l'avance **meme quand le lot est vide** (`batch_agregation.Batch.executer`,
branche `transactions.empty`). C'est ce qui fait d'elle une preuve de traitement
et non une trace d'activite.

Les deux fonctions rejetees restent justes pour leur usage (cadencer
l'ordonnanceur sur la donnee observee) et n'ont pas ete touchees.

## 3. Le piege : le critere est `heure_fin`, pas la presence de la ligne

Le watermark est un **instant**, pas une maille. Il tombe donc au milieu d'une
periode. L'etat reel du flux `demo_p8_6a` le montre :

    watermark = 2026-05-04 09:10
    creneau 15min ecrit : [09:00, 09:15[   -> PARTIEL
    creneau heure ecrit : [09:00, 10:00[   -> PARTIEL

Ces deux lignes existent en base tout en etant incompletes. Une periode n'est
integralement traitee que si :

    heure_fin <= watermark

A la maille `jour`, la periode est `[date_plage 00:00, lendemain 00:00[` — meme
reconstruction que `disponibilite`, factorisee dans `bornes_periode` pour que
les deux notions ne puissent pas diverger.

## 4. Exemple, watermark = 08:30

| creneau 15min | `heure_fin` | traite |
|---|---|---|
| 08:00 – 08:15 | 08:15 | oui |
| 08:15 – 08:30 | 08:30 | oui (borne incluse) |
| 08:30 – 08:45 | 08:45 | non |
| 08:45 – 09:00 | 09:00 | non |

Maille heure : `[07:00, 08:00[` traite ; `[08:00, 09:00[` non traite bien
qu'ecrit. Maille jour : la veille est traitee, le jour courant non.

## 5. Modifications

| fichier | modification |
|---|---|
| `src/api/lecture_dashboard.py` | aucune — `lire_watermark_batch` et `SQL_WATERMARK_BATCH` preexistaient, non branches |
| `src/api/service_activite.py` | `flux_batch`, `watermark_batch`, `bornes_periode`, `est_traitee` ; champ `contexte.batch` et `traite_par_batch` par creneau |
| `src/api/app.py` | route `GET /api/etat-batch` |
| `tests/double_lecture_api.py` | la base double sert `batch_agregation_etat` |
| `tests/test_api_p9_2.py` | `test_requetes_bornees_cote_sql` : la table d'etat est bornee sur `flux`, pas sur `niveau_agregation` |

Aucune DDL. Aucune ecriture. `predictor.py`, `src/features/`, les modeles, les
artefacts et les regles mm7 / mm56 / regle_paie ne sont pas touches.

Le flux interroge est `MYWAFACASH_BATCH_FLUX` (defaut `demo_p8_6a`), meme
convention que les surcharges `MYWAFACASH_SQL_*`.

## 6. Contrat expose

    GET /api/etat-batch
    {"flux": "demo_p8_6a", "watermark": "2026-05-04T09:10:00"}

`/api/activite` porte en plus, sans rien retirer :

    contexte.batch            {"flux": ..., "watermark": ...}
    series[].traite_par_batch  booleen

`genere_a` (horloge) et `batch.watermark` (donnee) sont deux champs distincts,
jamais l'un a la place de l'autre. `disponibilite_reel` conserve exactement son
sens et son comportement d'avant.

`watermark: null` (flux inconnu, ou `watermark_date_op = NULL`) rend
`traite_par_batch = false` partout : sans borne connue, rien n'est affirme
traite, et l'horloge ne sert jamais de valeur de remplacement.

## 7. Ce qui reste a faire

La densification elle-meme, non commencee : generer les 96 / 24 / N creneaux
absents et n'y poser `reel = 0` que la ou `traite_par_batch` est vrai. La donnee
necessaire est desormais disponible ; la decision de l'utiliser appartient a
l'etape suivante.
