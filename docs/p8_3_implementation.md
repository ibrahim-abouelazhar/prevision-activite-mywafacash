# P8-3 — Orchestrateur monitoring → moteur de prédiction

**Statut : implémenté et testé.** 14 tests P8-3 verts, 169 tests des étapes
antérieures inchangés et verts. Aucun modèle réentraîné, aucun artefact réécrit,
aucune feature scientifique touchée.

---

## 1. Ce que P8-3 ajoute

Le pipeline avait un amont (P8-2 : transactions → batch →
`monitoring_activite_produits`) et un aval (P5/P6/P7 : contrat → features →
`Predicteur`). Entre les deux, une question restait sans propriétaire :

> « Une nouvelle maille est-elle **maintenant** prédictible ?
> Si oui, pour quels produits et quel instant cible ? »

C'est la seule responsabilité de l'ordonnanceur. Il ne prévoit rien lui-même, ne
calcule aucune feature, ne connaît aucun nom de produit et ne persiste rien.

## 2. Architecture finale

```
monitoring_activite_produits
          │
   SourceActivite            src/inference/source_activite.py
   (SourceMonitoringSql | SourceMemoire)
          │
     watermark()             fin du dernier créneau complet et écrit
          │
   Ordonnanceur              src/inference/ordonnanceur.py
     ├─ registre de routage  → quels produits
     ├─ JournalMailles       → idempotence
     └─ adapter_source_sql   → contrat ML existant (P8-1B)
          │
     Predicteur.predire_lot(demandes)     instance RÉUTILISÉE
          │
   preparer_historique → construire_features → LightGBM
          │
     ResultatPrevision       (la persistance est le sujet de P8-4)
```

Le passage **simulation locale → vraie base SQL** se fait en changeant le seul
objet injecté (`SourceMemoire` → `SourceMonitoringSql`). La logique métier de
l'ordonnanceur ne bouge pas d'une ligne : c'est ce que démontre le test de parité.

## 3. Règle de déclenchement

La règle ne regarde **pas l'horloge système** mais l'état de la **donnée** :

```
watermark = fin du dernier créneau complet et écrit
une prévision pour T est déclenchée lorsque   watermark == T
```

| maille | dernier créneau observé | watermark | instant cible | fenêtre prévue |
|---|---|---|---|---|
| `15min` | `[07:45, 08:00[` | `08:00` | `08:00` | `[08:00, 08:15[` |
| `heure` | `[07:00, 08:00[` | `08:00` | `08:00` | `[08:00, 09:00[` |

Ce n'est pas un choix esthétique : c'est la **seule** valeur compatible avec les
garde-fous déjà en place.

- `preparer_historique` (P5-D, durci en P6-C) exige
  `dernier_creneau_observe == instant_prevu - pas`, à tolérance **zéro** ;
- l'anti-fuite refuse toute observation à `>= instant_prevu`.

Prédire `T` avec un watermark à `T - pas` serait refusé pour **retard** ;
prédire `T - pas` serait refusé pour **fuite**. Il ne reste qu'un instant
légitime, et le watermark le nomme. L'approche naïve
`if maintenant.minute % 15 == 0` est donc incorrecte : un batch en retard ferait
prédire un créneau dont les transactions ne sont pas encore agrégées.

## 4. Gestion du watermark

Calculée dans `source_activite.watermark(source_lue, niveau)`, hors de
l'ordonnanceur, parce qu'elle ne dépend que de la donnée lue et doit donner le
même résultat quelle que soit l'implémentation de source.

- `watermark = max(heure_debut) + pas` pour la maille demandée ;
- retourne `None` si aucune ligne n'est observée — il n'y a alors rien à
  déclencher, et **aucune valeur par défaut n'est fabriquée** ;
- `heure_debut` manquante sur une maille cadencée lève : une source malformée est
  refusée, jamais devinée.

## 5. Idempotence

Portée par `JournalMailles`, un **objet injectable et inspectable**, pas une
variable globale : l'idempotence ne dépend ni de l'ordre des tests ni de l'état
du processus, et reste auditable en exploitation.

- clé = `(niveau, instant_cible)` — `08:00` en `15min` et `08:00` en `heure` sont
  deux mailles distinctes qui ne se confondent pas ;
- une maille est marquée servie **dès qu'elle a été tentée**, y compris si tous
  les produits ont été refusés : rejouer à l'identique produirait exactement les
  mêmes refus. La donnée qui débloquerait ces refus fera avancer le watermark,
  donc changera l'instant cible, donc rouvrira le déclenchement ;
- P8-4 substituera la table `monitoring_predictions` à cette mémoire de
  processus. Elle portera **la même clé** : le contrat est déjà celui-là pour que
  la substitution ne change rien à l'ordonnanceur.

## 6. Rapport d'exploitation

`RapportOrdonnancement` répond aux cinq questions exigées :

| question | où |
|---|---|
| quelles mailles ont été déclenchées | `Declenchement.declenche`, `.niveau` |
| quels instants ont été servis | `.watermark`, `.instant_cible`, `.fin_creneau_prevu` |
| quels résultats ont été obtenus | `.servis` |
| quels produits ont été refusés | `.refuses` |
| pourquoi | `.motif` (maille) et `ResultatPrevision.message` (produit) |

Un `Declenchement` est produit **même quand rien n'est déclenché** : « le batch
tourne mais aucune prévision ne sort » est une information d'exploitation, pas un
silence à diagnostiquer à la main. `refus_par_motif()` dénombre les refus par
statut.

## 7. Gestion des produits

Le périmètre est **entièrement dérivé du registre** `config/routage_produits.yaml`.
Aucun libellé n'apparaît dans l'ordonnanceur ; ajouter, retirer ou reclasser un
produit se fait dans le YAML et nulle part ailleurs.

`produits_de(niveau)` cumule trois filtres : la **stratégie** de la maille
(`lgbm_15min` / `lgbm_heure`), le **statut** `actif`, et la **maille** déclarée.

| routage | n | traitement en P8-3 |
|---|---|---|
| `lgbm_15min` | 13 | demandes construites, maille `15min` |
| `lgbm_heure` | 5 | demandes construites, maille `heure` |
| règles `jour` (Classe 2) | 3 | **aucune** demande ML — chemin des règles gelées préservé |
| `hors_perimetre` | 25 | **aucune** demande, **aucun** modèle chargé |

Le chargement des artefacts LightGBM étant paresseux, un produit sans demande ne
peut déclencher aucune lecture de modèle — vérifié par le test 7 bis, qui
constate `modeles_charges() == {}` sur un ordonnanceur sans donnée.

## 8. Entrée du prédicteur

La chaîne existante est réutilisée sans raccourci :

```
SourceActivite.lire()  →  adapter_source_sql() (P8-1B)  →  contrat ML
   →  Predicteur  →  preparer_historique  →  construire_features  →  LightGBM
```

- **aucun nouveau contrat de données** créé ;
- **aucune feature** calculée dans l'ordonnanceur ;
- **aucun lag ni rolling** calculé en SQL ;
- `predire_lot(demandes)` appelé **sans** le paramètre `features`, chemin fermé
  depuis P7-1 ;
- l'instance de `Predicteur` est **réutilisée** d'une salve à l'autre : seules les
  tables agrégées sont reposées et les grilles préparées de la maille concernée
  invalidées (l'historique a changé). Les artefacts chargés sont préservés —
  vérifié par identité d'objet au test 11 bis.

**Anti-leakage, double barrière** : l'ordonnanceur filtre `heure_debut <
instant_cible` avant de passer la table, et le moteur refait le contrôle via
`_verifier_anti_fuite`. Le doublon est voulu : il coûte une comparaison, son
absence coûterait une fuite muette.

## 9. Tests

`tests/test_ordonnanceur_p8_3.py` — **14 tests, tous verts.** Fixture de
**60 jours** aux deux mailles, bien au-delà des 28 jours observables exigés par
P5-D : les tests traversent réellement jusqu'à LightGBM.

| # | test | ce qu'il établit |
|---|---|---|
| 1 | non-déclenchement | 5 passages de batch sans nouvelle donnée → 0 prédiction |
| 2 | déclenchement | un créneau complet de plus → exactement une salve |
| 3 | idempotence | 1ᵉʳ appel → prédictions, 2ᵉ → aucune |
| 3 bis | journal injectable | un journal neuf redéclenche : la mémoire est bien dans l'objet |
| 4 | maille 15 min | watermark 10:00 → cible 10:00 → `[10:00, 10:15[` |
| 5 | maille heure | watermark 10:00 → cible 10:00 → `[10:00, 11:00[` |
| 6 | cadences indépendantes | sur une heure : **4** déclenchements 15 min, **1** heure |
| 7 | hors périmètre | aucun des 25 produits, ni des 3 `jour`, dans les résultats |
| 7 bis | aucun modèle chargé | `modeles_charges() == {}` sans produit à servir |
| 8 | fraîcheur / profondeur | 18 refus `historique_insuffisant`, `prediction is None`, message présent |
| 9 | anti-leakage | rien à `slot_start >= instant_cible` n'atteint le moteur |
| 10 | parité des sources | `SourceMemoire` et `SourceMonitoringSql` → résultats identiques |
| 11 | prédiction réelle | 13 + 5 produits servis, valeurs finies ≥ 0 |
| 11 bis | prédicteur réutilisé | artefacts identiques (identité) entre deux salves |

## 10. Résultats

**Chaîne complète, jusqu'à des valeurs réelles** (fixture 60 jours) :

```
15min : wm=2025-05-01 10:00  cible=10:00  → [10:00, 10:15[   servis 13/13
heure : wm=2025-05-01 10:00  cible=10:00  → [10:00, 11:00[   servis  5/5
refus : {}          2ᵉ appel : 0 résultat
```

Les deux mailles partagent le watermark `10:00` et produisent pourtant des
fenêtres différentes — la cadence n'est pas déduite de l'instant mais de la maille.

**Batch ≠ prédiction** (batch toutes les 5 min pendant une heure) :

```
             pas batch |   15min |   heure | prévisions
   2025-05-01 09:05:00 |   SALVE |   SALVE |         18
   2025-05-01 09:10:00 |       . |       . |
   2025-05-01 09:15:00 |       . |       . |
   2025-05-01 09:20:00 |   SALVE |       . |         13
   2025-05-01 09:25:00 |       . |       . |
   2025-05-01 09:30:00 |       . |       . |
   2025-05-01 09:35:00 |   SALVE |       . |         13
   2025-05-01 09:40:00 |       . |       . |
   2025-05-01 09:45:00 |       . |       . |
   2025-05-01 09:50:00 |   SALVE |       . |         13
   2025-05-01 09:55:00 |       . |       . |
   2025-05-01 10:00:00 |       . |       . |
   → 12 pas de batch, 5 salves seulement (4 × 15min + 1 × heure)
```

L'écart entre 12 et 5 **est** le résultat de P8-3.

## 11. Fichiers

**Créés**
- `src/inference/source_activite.py` — protocole `SourceActivite`,
  `SourceMonitoringSql`, `SourceMemoire`, `watermark()`
- `src/inference/ordonnanceur.py` — `Ordonnanceur`, `JournalMailles`,
  `Declenchement`, `RapportOrdonnancement`
- `tests/test_ordonnanceur_p8_3.py` — 14 tests
- `docs/p8_3_implementation.md` — ce rapport

**Modifié**
- `scripts/simuler_pipeline.py` — drapeau **optionnel** `--ordonnancer`. Sans lui,
  le simulateur garde son comportement d'origine, inchangé et vérifié.

**Non modifiés** — `predictor.py`, `preparation.py`, `types.py`,
`features_inference.py`, `historique.py`, `regles.py`, `modeles.py`,
`adaptateur_sql.py`, `lecture_monitoring.py`, `src/features/`,
`config/routage_produits.yaml`, `models/*` (artefacts gelés).

## 12. Absence de modification des modèles et des features

Aucun réentraînement, aucun changement de modèle, de feature scientifique ou de
routage. Aucun `fillna` artificiel, aucun `clip`, aucun calcul de feature en SQL,
aucun produit codé en dur, aucun contournement des garde-fous P5/P6/P7. Les
169 tests des étapes antérieures — dont les suites de fraîcheur P6-C, de fermeture
P7-1 et de chaîne complète P8-2 — passent inchangés.

## 13. Rappel dashboard (pour mémoire, non développé ici)

| table | rôle |
|---|---|
| `monitoring_activite_produits` | réalité **observée** |
| `monitoring_predictions` | prévisions ML — **P8-4**, non créée ici |
| `monitoring_profils_produits` | référence historique / statistiques / seuils |

L'ordonnanceur retourne uniquement des `ResultatPrevision`. La persistance est
hors périmètre de P8-3.
