# P9-3c — Densification du réel à la lecture

## 1. Problème

`monitoring_activite_produits` est **sparse** : le batch n'écrit une ligne que
là où il a compté au moins une transaction. Une période creuse n'y laisse
aucune trace.

Jusqu'ici, `/api/activite` renvoyait exactement les lignes écrites. Le
dashboard recevait donc une série à trous, sans pouvoir distinguer :

- un créneau **calculé et vide** (0 transaction) ;
- un créneau **pas encore calculé** (batch en retard).

P9-3b a rendu disponible la seule information qui tranche —
`batch_agregation_etat.watermark_date_op` — sans encore l'utiliser pour
densifier. C'est l'objet de P9-3c.

## 2. Règle implémentée

Pour chaque créneau de la grille attendue :

| Situation | `reel` |
|---|---|
| ligne SQL présente | sa **valeur exacte**, un vrai `0` compris |
| absente, `heure_fin <= watermark` | `0` — absence **mesurée** |
| absente, `heure_fin > watermark` | `null` — absence **ignorée** |
| période **future** (horloge) | `null`, quel que soit le watermark |

Ce n'est **pas** un `fillna(0)` : le zéro dépend du watermark, pas du trou. Le
même créneau absent vaut `0` ou `null` selon l'avancement du batch, sans que la
donnée stockée change.

Les deux notions restent séparées et jamais fusionnées :

- `disponibilite_reel` (`close`/`en_cours`/`futur`) parle de l'**horloge** ;
- `traite_par_batch` parle de la **donnée arrivée**.

## 3. Grille par maille

| Maille | Points | `plage_horaire_id` |
|---|---|---|
| `15min` | 96 | 1..96 |
| `heure` | 24 | 1..24 |
| `jour` | 1 | `NULL` |

La cardinalité et le pas ne sont **pas redits** dans l'API : `grille_slots()` et
`bornes_slot()` importent `SLOTS_PAR_NIVEAU` et `PAS_PAR_NIVEAU` de
`src.data.batch_agregation`, le module qui **écrit**. Les recopier ferait
diverger la grille lue de la grille écrite au premier changement de maille.

Les bornes d'un créneau fabriqué suivent la formule inverse exacte de
`batch_agregation._plage_horaire_id` :

    debut = date_plage + (plage_horaire_id - 1) * pas

Les bornes des lignes **stockées** priment toujours : elles sont la vérité
écrite, et ne sont jamais recalculées.

## 4. Prévisions

La densification concerne **uniquement le réel**. Aucune prévision n'est
fabriquée : un créneau sans ligne dans `monitoring_predictions` garde
`prediction = null`, `statut = null`, `message = null`.

C'est ce qui permet au futur d'afficher `reel = null` + `prediction = valeur`
sans inventer de réel.

## 5. Périmètre

Transformation de **présentation**, dans la seule couche API. Un seul fichier
source modifié : `src/api/service_activite.py`.

Inchangés : `monitoring_activite_produits` (toujours sparse), le batch,
`predictor.py`, les features, les modèles, les artefacts, le routage, les
règles mm7/mm56/regle_paie, `monitoring_predictions`,
`monitoring_profils_produits`, le dashboard.

**Aucune écriture SQL.** La couche de lecture reste strictement `SELECT`.

## 6. Conséquence sur les tests antérieurs

Plusieurs tests P9-2/P9-3b adressaient `series[0]`. Cet index passait parce que
la fixture ne portait qu'une ligne, pas parce que la position avait un sens :
ils s'adressent désormais au slot qu'ils fabriquent, via un helper `creneau()`.

Un test change de **prémisse** : `test_aucun_resultat_rend_200_avec_serie_vide`
attendait `series == []` pour une journée vide. Il devient
`test_aucun_resultat_rend_200_avec_une_journee_vide` et vérifie 96 créneaux dont
aucun ne porte de valeur — sans état de batch, aucun `0` n'est fabriqué.
