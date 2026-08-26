# Contrat de données du dashboard

Mini-étape d'architecture. **Aucun code d'interface, aucune API, aucune
modification du moteur ML, des features, des modèles ou des tables.**
Ce document est une étude de données : il décrit ce que le dashboard devra
lire, où, avec quel grain, et comment le relier.

Référence de non-régression du pipeline, inchangée : `10.705375321004464` (P5-G).

Sources auditées (lues, non modifiées) :

| Source | Rôle dans l'audit |
|---|---|
| `database/sql/01_create_raw_transactions.sql` | DDL du brut |
| `database/sql/03_create_monitoring_activite_produits.sql` | DDL du réel |
| `database/sql/05_create_monitoring_predictions.sql` | DDL de la prévision |
| `database/sql/06_create_monitoring_profils_produits.sql` | DDL du profil |
| `database/sql/exemples_dashboard_profils.sql` | jointure 3 tables déjà écrite |
| `src/data/batch_agregation.py` | producteur du réel |
| `src/data/ecrivain_predictions.py` | producteur de la prévision |
| `src/data/profils_produits.py` | producteur du profil |
| `src/data/referentiel_produits.py` | mapping `produit_id` vers libellé |
| `src/inference/types.py` | ensemble fermé des statuts |
| `config/routage_produits.yaml` | maille et statut par produit |
| `data/referentiel/produits.csv` | 46 produits, `produit_id` 1..46 |

---

## 1. Objectif du dashboard

Superposer, pour un produit et une journée, trois séries **déjà calculées** :

- le **RÉEL** observé (comptage de transactions) ;
- la **PRÉVISION** produite par le moteur pour la même maille ;
- le **PROFIL HISTORIQUE** (à quoi ressemble habituellement ce créneau).

Le dashboard est un **lecteur**. Toute la statistique a été faite en amont,
en Python. Il n'ajoute aucune logique métier.

## 2. Architecture des données

```
MyWafacash.csv -> raw_transactions -> batch (2 min) -> monitoring_activite_produits
                                                              |
                                                          watermark
                                                              v
                                                        ordonnanceur
                                                              v
                                                    features -> LightGBM
                                                              v
                                                    monitoring_predictions

monitoring_activite_produits --(recalcul périodique)--> monitoring_profils_produits
```

Chaîne cible de restitution, **et pas l'inverse** :

```
SQL Server -> API -> Dashboard
```

## 3. Tables utilisées

### 3.1 `dbo.raw_transactions` — NON UTILISÉE par le dashboard

Rôle : table source, calque logique des 5 colonnes de `MyWafacash.csv`
(`MN_ref_op`, `MN_id_carte`, `Libelle_service_B3G`, `MN_montant_source_M`,
`MN_date_op`), plus des métadonnées techniques préfixées `_`
(`_row_id`, `_hash_ligne`, `_chargee_le`, batch).

Grain : 1 ligne = 1 transaction.

**Elle ne contient pas `produit_id`** (décision de `docs/source_transactions.md`)
et n'est pas indexée pour de l'agrégation d'affichage. Le dashboard ne doit
**jamais** l'interroger : agréger à la volée dupliquerait la logique du batch et
serait une seconde définition du réel. Elle sert au diagnostic d'ingestion.

### 3.2 `dbo.monitoring_activite_produits` — le RÉEL

### 3.3 `dbo.monitoring_predictions` — la PRÉVISION

### 3.4 `dbo.monitoring_profils_produits` — le PROFIL

### 3.5 `data/referentiel/produits.csv` — les LIBELLÉS

Détail de chacune aux sections 4 à 7.

## 4. Grain de chaque table

C'est le point critique anti-doublons. Chaque grain est **porté par un index
UNIQUE en base**, pas seulement par une convention Python.

| Table | Grain (1 ligne = ...) | Index unique |
|---|---|---|
| `monitoring_activite_produits` | 1 niveau x 1 produit x 1 date x 1 créneau | `UX_monitoring_agregat (niveau_agregation, produit_id, date_plage, plage_horaire_id)` |
| `monitoring_predictions` | 1 niveau x 1 produit x 1 date x 1 créneau | `UX_predictions_maille (niveau_agregation, produit_id, date_plage, plage_horaire_id)` |
| `monitoring_profils_produits` | 1 niveau x 1 produit x 1 jour_semaine x 1 créneau x 1 type_jour | `UX_profils_cle` |
| `raw_transactions` | 1 transaction | `PK (_row_id)`, `UQ (_hash_ligne)` |

Trois conséquences directes :

1. Réel et prévision ont **exactement la même clé, dans le même ordre de
   colonnes**. La jointure est un balayage aligné, jamais un rapprochement
   approximatif.
2. Le profil **n'a pas de `date_plage`**. Le joindre sur la date est une
   erreur : il faut passer par `jour_semaine` + `type_jour`.
3. `plage_horaire_id` est `NULL` à la maille `jour`. SQL Server traite les
   `NULL` comme égaux dans un index unique — ce qui donne bien **une seule
   ligne par produit et par jour**. C'est voulu.

## 5. Colonnes utilisées

### 5.1 `monitoring_activite_produits` (réel)

| Colonne | Type | Usage dashboard |
|---|---|---|
| `date_plage` | `date` | jour mesuré, toujours à minuit |
| `plage_horaire_id` | `smallint NULL` | rang **1-indexé** du créneau ; `NULL` si `jour` |
| `heure_debut` | `datetime2(0) NULL` | borne basse affichée |
| `heure_fin` | `datetime2(0) NULL` | borne haute affichée |
| `niveau_agregation` | `varchar(10)` | `15min` / `heure` / `jour` |
| `produit_id` | `smallint` | 1..46, clé vers le référentiel |
| `nb_transactions` | `int` | **la valeur RÉELLE**. `0` est un vrai zéro |
| `date_creation` | `datetime2(3)` | traçabilité |
| `date_derniere_maj` | `datetime2(3)` | fraîcheur |

### 5.2 `monitoring_predictions` (prévision)

| Colonne | Type | Usage dashboard |
|---|---|---|
| `date_plage`, `niveau_agregation`, `produit_id` | — | clé temporelle, calque du réel ; toujours `NOT NULL` |
| `plage_horaire_id`, `heure_debut`, `heure_fin` | `NULL` autorisé | calque du réel : renseignées à `15min`/`heure`, **`NULL` à la maille `jour`** |
| `prediction` | `float NULL` | **la valeur PRÉVUE**, recopiée du moteur sans clip ni arrondi |
| `statut` | `varchar(32)` | ensemble fermé, voir §13 |
| `message` | `nvarchar(1000) NULL` | motif du refus, obligatoire si statut différent de `ok` |
| `date_creation` / `date_derniere_maj` | `datetime2(3)` | §15, §16 |
| `prediction_id` | `bigint IDENTITY` | technique — **pas** la clé métier |

Invariant garanti par `CK_predictions_valeur_si_ok` :
`prediction IS NOT NULL` **si et seulement si** `statut = 'ok'`.
Donc **`NULL` n'est pas zéro** : `0.0` est une prévision d'activité nulle,
`NULL` est l'absence de prévision. Le dashboard doit afficher un **trou**,
jamais un zéro.

### 5.3 `monitoring_profils_produits` (profil)

| Colonne | Type | Usage dashboard |
|---|---|---|
| `niveau_agregation`, `produit_id`, `jour_semaine`, `plage_horaire_id`, `type_jour` | — | clé métier |
| `nb_transactions_moyen` | `float` | bande centrale |
| `nb_transactions_median` | `float` | bande centrale robuste |
| `ecart_type` | `float NULL` | `NULL` si `nb_jours_analyse = 1` (indéfini, **pas** zéro) |
| `nb_transactions_min` / `_max` | `int` | enveloppe |
| `nb_jours_analyse` | `int` | fiabilité du profil : à afficher, un profil à 1 jour n'a pas le même poids qu'à 56 |
| `date_creation` / `date_derniere_maj` | `datetime2(3)` | fraîcheur du recalcul |

Conventions verrouillées par CHECK : `jour_semaine` entre 0 et 6 avec
**0 = lundi** (convention `pandas.dt.dayofweek` du projet, pas celle de
`DATEPART(weekday)`) ; `type_jour` dans `{NORMAL, FERIE}`, dérivé du seul
référentiel calendaire (`ferie_chome`).

Le week-end **n'est pas** un `type_jour` : il est déjà porté sans perte par
`jour_semaine`. Le Ramadan non plus : c'est une période orthogonale.

## 6. Colonnes inutilisées

**Volontairement `NULL`, présentes pour rester fidèle au schéma de
l'encadrant.** Le moteur est entraîné sur un panel national tous canaux
confondus ; leur donner une valeur fabriquerait une dimension d'analyse qui
n'existe pas.

| Table | Colonnes | Statut |
|---|---|---|
| `monitoring_activite_produits` | `pay_id`, `region_id`, `ville_id`, `secteur_id`, `montant_total` | toujours `NULL` |
| `monitoring_profils_produits` | `pay_id`, `region_id`, `ville_id`, `secteur_id` | toujours `NULL` |
| `monitoring_profils_produits` | `seuil_jaune`, `seuil_orange`, `seuil_rouge` | **HORS PÉRIMÈTRE ACTUEL** |

Les trois seuils **restent dans la table** — ne pas les supprimer. Aucune
formule jaune/orange/rouge n'est décidée à cette étape : ce serait arbitrer une
politique d'alerte métier qui ne l'a pas été. Le dashboard ne doit **ni les
lire ni les calculer**. Aucun code couleur d'alerte dans cette version.

`montant_total` est `NULL` : le batch compte les transactions
(`COUNT(*)`), le montant n'entre dans aucun calcul. **Tout affichage de
montant est SOURCE MANQUANTE.**

## 7. Relations / jointures

Le schéma proposé dans la demande est **à corriger** : les trois tables ne
forment pas une chaîne, mais une **étoile centrée sur le réel**, et la
troisième jointure n'a pas la même clé que la première.

```
                    data/referentiel/produits.csv
                       (produit_id -> libellé)
                                 |
                                 | produit_id
                                 v
    +------------------------------------------------------+
    |        monitoring_activite_produits   (RÉEL)         |
    |  niveau + produit_id + date_plage + plage_horaire_id |
    +-------+--------------------------------------+-------+
            |                                      |
  MÊME CLÉ (4 colonnes)         jour_semaine (dérivé) + type_jour,
            |                        SANS date_plage
            v                                      v
 +------------------------+        +------------------------------+
 | monitoring_predictions |        | monitoring_profils_produits  |
 |      (PRÉVISION)       |        |     (PROFIL HISTORIQUE)      |
 +------------------------+        +------------------------------+
```

Correction essentielle : **le profil ne se joint pas à la prévision**, et
**pas sur la date**. Il n'a pas de `date_plage` — il résume un jour de semaine.

La jointure canonique existe déjà dans le dépôt :
`database/sql/exemples_dashboard_profils.sql`, requête 2. Elle utilise des
`LEFT JOIN` **à partir du réel** : un créneau sans prévision ou sans profil
doit apparaître comme un trou, ni disparaître de la courbe ni être comblé
par un zéro.

Deux pièges que cet exemple documente et qu'il faut reprendre :

- `DATEPART(weekday)` dépend de `@@DATEFIRST` et compte à partir du dimanche.
  Il ne donne **pas** la convention du projet. Utiliser la forme indépendante
  du serveur :
  `CAST((DATEDIFF(day, '1900-01-01', date_plage) % 7) AS tinyint)`
  (1900-01-01 est un lundi, donc 0 = lundi).
- Cet exemple fixe `prof.type_jour = 'NORMAL'` **en dur**. C'est acceptable
  pour une démonstration, mais **le dashboard ne doit pas le recopier** : un
  jour férié perdrait silencieusement son profil (ou afficherait le mauvais).
  `type_jour` doit être **calculé pour la date consultée** et passé dans la
  jointure. Voir §19, point M-3.

## 8. Produits 15 min

13 produits (Classe 1, sous-groupe A), `strategie_code: lgbm_15min`,
`niveau_agregation = '15min'`, `plage_horaire_id` de **1 à 96**.

Réel, prévision et profil existent tous les trois à cette maille. C'est le
seul cas pleinement superposable. `CK_monitoring_forme_maille` interdit
structurellement un slot hors 1..96.

## 9. Produits heure

5 produits (Classe 1, sous-groupe C), `strategie_code: lgbm_heure`,
`niveau_agregation = 'heure'`, `plage_horaire_id` de **1 à 24**.

Le réel est agrégé en 24 créneaux, la prévision est produite à l'heure.
La restitution 15 min par clé uniforme divisée par 4 est une décision **du
moteur** (commentaire de routage), pas du dashboard : si elle n'est pas écrite
en base, le dashboard affiche l'heure telle quelle. **Il ne divise rien
lui-même.**

Conséquence d'affichage : `plage_horaire_id = 9` ne veut pas dire la même
chose selon la maille. **Le dashboard ne doit jamais afficher un
`plage_horaire_id` nu** — toujours `heure_debut`/`heure_fin`, qui sont
stockés et non ambigus.

## 10. Produits jour

Deux populations distinctes portent `niveau_agregation = 'jour'` :

- **Classe 2 — 3 produits actifs** : `Annulation cash express` (mm7),
  `Retour Cash Express` (mm56), `Virement reçu` (regle_paie). Règles
  statistiques gelées, sans modèle ML.
- **Classe 3 — 25 produits hors périmètre** (voir §11).

Pour la maille `jour` : `plage_horaire_id`, `heure_debut` et `heure_fin` sont
`NULL`. C'est imposé par `CK_monitoring_forme_maille` côté réel **et par
`CK_predictions_forme_maille` côté prévision** : les deux tables portent
désormais la même forme au jour.

**Pas de faux créneaux 1..96.** Le dashboard affiche un point par jour.

### Grain de la maille `jour`

Une ligne `jour` représente **un produit + une date**, et rien d'autre :

    produit_id        = identifiant du produit
    date_plage        = date concernée (à minuit)
    niveau_agregation = 'jour'
    plage_horaire_id  = NULL
    heure_debut       = NULL
    heure_fin         = NULL
    prediction        = valeur calculée (NULL si refus)
    statut / message  = sortie du moteur

L'unicité est portée par `UX_predictions_maille`
(`niveau_agregation, produit_id, date_plage, plage_horaire_id`). SQL Server
traite tous les `NULL` comme **égaux** dans un index UNIQUE : le grain effectif
au jour est donc bien **une seule ligne par produit et par date**, sans
doublon logique possible avec les mailles `15min` et `heure` — le niveau est
la première colonne de la clé.

**État : résolu (P9-1).** `monitoring_predictions` accepte désormais
`niveau_agregation = 'jour'`, et `resultats_en_lignes()` persiste les
résultats des trois règles gelées. Le réel, le profil **et la prévision**
existent au jour ; le dashboard peut les superposer. Aucune logique
scientifique des règles `mm7` / `mm56` / `regle_paie` n'a été modifiée —
seule la persistance de leur résultat a été ouverte.

## 11. Produits hors périmètre

25 produits, `classe: 3`, `statut: hors_perimetre`, `strategie_code: aucune`,
`maille: null`. Inclut les 2 produits `Paiement Commerçant` reclassés depuis
la Classe 1 sous-groupe B (série éteinte le 2025-10-20) — explicitement
**« NE PAS router vers zero_marque »**.

Traitement :

- **Réel** : présent, stocké en **une ligne par jour**
  (`niveau_agregation = 'jour'`, décision de `batch_agregation.py`). Ne pas
  fabriquer de créneau 15 min ou heure pour eux.
- **Prévision** : **aucune, jamais.** Le moteur répond
  `statut='hors_perimetre'`, `prediction=None`, et l'écrivain n'écrit pas la
  ligne (maille `None`).
- **Profil** : non calculé — `perimetre_profils()` n'admet que les mailles
  profilables issues du registre.

Le dashboard doit les **identifier explicitement** comme hors périmètre
(libellé/badge), et surtout **ne pas les afficher comme une prévision
manquante ou en échec** : leur absence de prévision est le comportement
attendu, pas une anomalie. Ne pas les transformer artificiellement.

**Le dashboard ne doit pas lire `config/routage_produits.yaml`** (fichier
Python-side, clé = libellé). Le statut doit venir de l'API. Voir §19, M-2.

## 12. Réel

**Source unique : `monitoring_activite_produits.nb_transactions`.**
`COUNT(*)` des transactions de la période, écrit par le batch (2 min).
Jamais recalculé depuis `raw_transactions`.

Reconstruction de la période affichée :

```
date_plage + plage_horaire_id  --(déjà matérialisé)-->  heure_debut / heure_fin
```

`heure_debut`/`heure_fin` sont **redondants** avec
`(date_plage, plage_horaire_id, niveau_agregation)`. L'adaptateur s'en sert
comme **contrôle** et refuse la ligne en cas de désaccord. Pour le dashboard,
ils sont la **source d'affichage** : les lire, ne pas les recalculer.
À la maille `jour`, ils sont `NULL`, donc la période affichée est `date_plage`.

### Règle de disponibilité — ne jamais afficher le futur comme du réel

Le batch écrit un agrégat dès qu'il a des transactions pour la période, y
compris pour une période **en cours**. Une ligne existante ne signifie donc
pas une période **terminée**.

À l'instant de consultation `now` :

- `heure_fin <= now` : période close, réel **définitif** ;
- `heure_debut <= now < heure_fin` : période **en cours**, réel **partiel** —
  affichable mais devant être marqué comme tel, jamais comparé à la prévision
  comme si c'était un résultat final ;
- `heure_debut > now` : **rien**. Aucune valeur réelle, même si une ligne
  existait.

Exemple imposé : simulation à 10:02, donc le créneau 10:00-10:15 est *en cours*
(partiel), et aucune transaction postérieure à 10:02 ne doit compter comme
réel disponible. Le filtre porte sur `heure_fin`/`heure_debut`, **pas** sur
`date_creation`.

## 13. Prévision

**Source unique : `monitoring_predictions.prediction`.**

Joindre au réel sur la clé **exacte, 4 colonnes** :

```sql
prev.niveau_agregation = reel.niveau_agregation
AND prev.produit_id       = reel.produit_id
AND prev.date_plage       = reel.date_plage
AND prev.plage_horaire_id = reel.plage_horaire_id
```

Aucune jointure approximative — pas de rapprochement par timestamp, pas de
tolérance, pas de `BETWEEN` sur `heure_debut`. La clé d'idempotence
(`UX_predictions_maille`) est le calque exact de `UX_monitoring_agregat` :
c'est précisément pour que cette jointure soit exacte.

**Idempotence** : le MERGE ne réécrit une ligne que si `prediction`, `statut`
ou `message` change effectivement. Un rejeu à l'identique ne touche pas
`date_derniere_maj`.

**Statuts** (ensemble fermé, `src/inference/types.py`) :

| Statut | `prediction` | Lecture dashboard |
|---|---|---|
| `ok` | valeur | prévision affichable |
| `hors_perimetre` | `NULL` | pas d'attente de prévision |
| `produit_inconnu` | `NULL` | anomalie de référentiel |
| `historique_insuffisant` | `NULL` | amorçage incomplet |
| `donnees_invalides` | `NULL` | grille/identité non conforme |
| `features_invalides` | `NULL` | vecteur non conforme au modèle |
| `erreur_prediction` | `NULL` | incident technique |

Les 6 statuts de refus portent un `message` **non vide** (garanti par
`CK_predictions_message_si_refus`) : c'est ce message qu'il faut afficher,
et non un « erreur » générique. Il conserve notamment les avertissements de
calendrier non couvert.

Horizon validé : **t+1 uniquement**, à la maille du produit. Ne pas afficher
d'horizon plus lointain — il n'a jamais été évalué.

## 14. Profil historique

**Source unique : `monitoring_profils_produits`.** Calculé par
`src/data/profils_produits.py` **à partir de**
`monitoring_activite_produits`, sur une fenêtre glissante en semaines
(`semaines * 7 - 1` jours en arrière, borne haute **incluse** : 8 semaines
donnent 56 jours).

Jointure — **différente** de celle de la prévision :

```sql
prof.niveau_agregation = reel.niveau_agregation
AND prof.produit_id       = reel.produit_id
AND prof.plage_horaire_id = reel.plage_horaire_id
AND prof.jour_semaine     = <jour_semaine dérivé de la date consultée, 0=lundi>
AND prof.type_jour        = <type_jour de la date consultée>   -- PAS 'NORMAL' en dur
```

Précision qui conditionne la lecture : les statistiques sont calculées sur
les observations **réellement présentes**. Aucun créneau absent n'est comblé
par un zéro — un zéro présent est un vrai zéro, un créneau absent est un
**inconnu**, et les confondre écraserait la moyenne vers le bas. Un profil
absent doit donc rester un trou.

## 15. `date_creation`

Instant d'**insertion** de la ligne. Posée à l'INSERT, **jamais réécrite**.

Dans `monitoring_predictions`, elle est l'instant d'**enregistrement**, pas
l'instant prédit :
`date_creation = 08:01:37` avec `heure_debut = 08:00:00` signifie que la
prévision du créneau 08:00-08:15 a été écrite à 08:01:37.

Usage : traçabilité, latence de production, diagnostic.
**Jamais une feature ML. Jamais un filtre de disponibilité du réel** (§12).

## 16. `date_derniere_maj`

Instant de dernière **modification effective** de la ligne. Réécrite par le
MERGE **uniquement** si une valeur change :

- `monitoring_activite_produits` : si `nb_transactions` change ;
- `monitoring_predictions` : si `prediction`, `statut` ou `message` change ;
- `monitoring_profils_produits` : si une statistique change.

SQL Server ne la met pas à jour tout seul — c'est le MERGE Python qui la pose.
Un rejeu à l'identique **ne la touche pas** (sinon l'idempotence serait vraie
pour la valeur et fausse pour les métadonnées).

Usage : **fraîcheur** (« dernière mise à jour » du dashboard), diagnostic.
Corollaire : une `date_derniere_maj` ancienne ne veut pas dire « bloqué » —
elle peut vouloir dire « stable ». La distinguer d'un vrai retard demande de
la croiser avec le watermark du pipeline. Non résolu ici, voir §19 (M-4).

## 17. Référentiel produits

**Source unique : `data/referentiel/produits.csv`** (séparateur `;`,
46 lignes de données, colonnes `produit_id;produit`), chargé par
`src/data/referentiel_produits.py`.

- `produit_id` de 1 à 46, unique, validé (`valider_referentiel`) ;
- l'ordre vient d'un **tri lexicographique** des 46 libellés du registre —
  jamais d'un `ROW_NUMBER` SQL ni d'une correspondance statistique ;
- les libellés sont conservés **tels quels**, y compris fautes historiques,
  casse et espaces (`'versement propre '`). Ils ne sont ni renommés, ni
  réaccentués, ni corrigés.

**Le dashboard affiche les libellés exacts du référentiel.** Ne pas recréer
un autre mapping, ne pas embellir les libellés — sinon deux produits distincts
peuvent se confondre visuellement.

`verifier_coherence_registre()` garantit qu'aucun `produit_id` remonté de SQL
ne peut manquer de libellé routable.

## 18. Mapping vers les éléments du dashboard

| Information dashboard | Table source | Colonne | Grain | Transformation |
|---|---|---|---|---|
| Produit (libellé) | `produits.csv` | `produit` | produit | jointure `produit_id` ; affiché **tel quel** |
| Produit ID | réel / prévision / profil | `produit_id` | produit | aucune |
| Date | `monitoring_activite_produits` | `date_plage` | jour | aucune |
| Créneau | `monitoring_activite_produits` | `plage_horaire_id` | créneau | **ne pas afficher nu** — sens dépendant de la maille |
| Heure début | `monitoring_activite_produits` | `heure_debut` | créneau | lue, non recalculée ; `NULL` si maille `jour` |
| Heure fin | `monitoring_activite_produits` | `heure_fin` | créneau | idem |
| Maille | toutes | `niveau_agregation` | — | `15min` / `heure` / `jour` |
| **Réel** | `monitoring_activite_produits` | `nb_transactions` | produit x date x créneau | filtre de disponibilité §12 |
| **Prévision** | `monitoring_predictions` | `prediction` | produit x date x créneau | `NULL` donne un trou, **jamais 0** |
| Statut de prévision | `monitoring_predictions` | `statut` (+ `message`) | idem | ensemble fermé §13 |
| **Profil historique** | `monitoring_profils_produits` | `nb_transactions_moyen`, `_median`, `ecart_type`, `_min`, `_max` | produit x jour_semaine x créneau x type_jour | jointure sans `date_plage` |
| Fiabilité du profil | `monitoring_profils_produits` | `nb_jours_analyse` | idem | à afficher |
| Type de jour | `monitoring_profils_produits` | `type_jour` | — | **doit être dérivé de la date consultée** (M-3) |
| Jour de semaine | dérivé | — | jour | `(DATEDIFF(day,'1900-01-01',date_plage) % 7)`, 0 = lundi |
| Date dernière mise à jour | les 3 tables | `date_derniere_maj` | ligne | `MAX()` sur la sélection |
| Statut de périmètre | — | — | produit | **SOURCE MANQUANTE** (M-2) |
| Écart réel moins prévision | dérivé | — | créneau | calcul d'affichage, uniquement si les deux existent |
| Seuils d'alerte / couleurs | `monitoring_profils_produits` | `seuil_*` | — | **HORS PÉRIMÈTRE** — colonnes `NULL`, ne pas implémenter |
| Montant | — | `montant_total` | — | **SOURCE MANQUANTE** (colonne `NULL` par décision) |
| Découpage géo / canal | — | `region_id`, `ville_id`, `secteur_id`, `pay_id` | — | **SOURCE MANQUANTE** (colonnes `NULL` par décision) |

### Dashboard de l'encadrant

La capture évoquée provient d'une conversation antérieure et **n'est pas
disponible dans le contexte de cette session** ; le dépôt n'en contient pas de
copie. Le mapping ci-dessus a donc été construit à partir des sources
réellement auditées, et non de la capture.

Conformément à la consigne « ne pas inventer de donnée pour reproduire
visuellement la capture », **aucun élément visuel n'a été déduit**. Les
familles d'information que notre système ne peut pas alimenter sont déjà
identifiées comme SOURCE MANQUANTE dans le tableau (montant, géographie,
canal, seuils/couleurs). Une relecture de la capture est nécessaire pour
clore ce point — voir §19, A-1.

## 19. Informations manquantes

| # | Manque | Nature | Impact |
|---|---|---|---|
| ~~**M-1**~~ | ~~Prévisions de Classe 2 (maille `jour`) absentes de la base~~ | **RÉSOLU (P9-1)** | `CK_predictions_niveau` accepte `jour`, `CK_predictions_forme_maille` impose la forme sans créneau, et `resultats_en_lignes()` persiste les résultats de `mm7`/`mm56`/`regle_paie`. Les 3 produits ont désormais réel, profil **et** prévision : le dashboard peut les superposer. Voir §10. |
| **M-2** | Statut de périmètre / classe / stratégie non exposés en SQL | structurel | `routage_produits.yaml` est indexé par **libellé**, côté Python. Le dashboard ne peut pas distinguer « hors périmètre (normal) » d'« échec de prévision » sans cette information. À exposer par l'API. |
| **M-3** | `type_jour` non disponible côté lecture pour une date donnée | logique | Il n'existe que comme colonne du profil. L'exemple SQL le fixe à `NORMAL` en dur : un jour férié perdrait son profil. Le calendrier (`ferie_chome`) est côté Python. À résoudre par l'API, **sans** dupliquer la définition. |
| **M-4** | Pas de watermark / fraîcheur pipeline exposé | diagnostic | `date_derniere_maj` ne distingue pas « stable » de « bloqué ». Un indicateur « pipeline à jour au ... » demande le watermark de l'ordonnanceur. |
| **M-5** | Montant, géographie, canal | par décision | `montant_total`, `pay_id`, `region_id`, `ville_id`, `secteur_id` sont **toujours `NULL`**. Non reproductibles. Ce n'est pas un défaut : les remplir fabriquerait de la donnée. |
| **M-6** | Seuils d'alerte | hors périmètre assumé | `seuil_jaune/orange/rouge` restent `NULL`. Aucun code couleur d'alerte dans cette version. |
| **A-1** | Capture du dashboard de l'encadrant non disponible en session | ambiguïté | Le mapping élément-visuel vers colonne ne peut pas être clos exhaustivement. **Seule ambiguïté potentiellement bloquante.** |

## 20. Proposition de contrat API futur

**Proposition documentée, non figée** — les noms de champs doivent être
arbitrés avant implémentation (§16 de la demande : ne pas figer sans vérifier
les conventions).

Convention proposée : **reprendre exactement les noms des colonnes SQL**
lorsqu'un champ est une copie directe (`produit_id`, `date_plage`,
`plage_horaire_id`, `niveau_agregation`, `nb_transactions`, `prediction`,
`statut`, `date_derniere_maj`). Renommer introduirait un troisième
vocabulaire entre SQL et l'écran.

### Endpoint pressenti

`GET /activite?produit_id=&date=&niveau=`

```jsonc
{
  "produit": {
    "produit_id": 10,
    "libelle": "retrait",            // data/referentiel/produits.csv, tel quel
    "niveau_agregation": "15min",
    "statut_perimetre": "actif",     // M-2 : à exposer, sinon indistinguable
    "strategie_code": "lgbm_15min"   // M-2
  },
  "contexte": {
    "date_plage": "2026-04-27",
    "jour_semaine": 0,               // 0 = lundi
    "type_jour": "NORMAL",           // M-3 : dérivé de la date, pas figé
    "genere_a": "2026-04-27T10:02:00",
    "fraicheur": {
      "reel_derniere_maj": "2026-04-27T10:01:12",
      "prediction_derniere_maj": "2026-04-27T10:01:37"
    }
  },
  "series": [
    {
      "plage_horaire_id": 41,
      "heure_debut": "2026-04-27T10:00:00",
      "heure_fin":   "2026-04-27T10:15:00",
      "disponibilite_reel": "en_cours",   // close | en_cours | futur  (§12)
      "reel": 37,                          // null si non disponible
      "prediction": 41.8,                  // null si statut != 'ok'
      "statut": "ok",
      "message": null,
      "profil": {                          // null si aucun profil
        "nb_transactions_moyen": 39.4,
        "nb_transactions_median": 38.0,
        "ecart_type": 6.2,                 // null si nb_jours_analyse = 1
        "nb_transactions_min": 21,
        "nb_transactions_max": 58,
        "nb_jours_analyse": 8
      }
    }
  ]
}
```

Règles de sérialisation, non négociables :

1. **`null` reste `null`.** Jamais de `fillna(0)`. Un `0` est une valeur
   mesurée ou prévue, `null` est une absence.
2. `disponibilite_reel` est calculé par l'API à partir de
   `heure_debut`/`heure_fin` et de l'instant courant (§12). Le dashboard ne
   filtre pas le temps lui-même.
3. `prediction` est renvoyée **telle quelle** — pas de clip, pas de
   `max(0, .)`, pas d'arrondi. L'arrondi est une décision d'**affichage**.
4. À la maille `jour`, `plage_horaire_id`/`heure_debut`/`heure_fin` sont
   `null` et `series` contient **un seul élément**.
5. Aucun champ `seuil_*`, aucune couleur d'alerte (§6).

## 21. Ce que le dashboard ne doit jamais faire

- calculer des features ML ;
- entraîner un modèle ;
- appeler LightGBM directement ;
- recalculer une prédiction ;
- recalculer une moyenne, médiane ou écart-type de profil ;
- réagréger `raw_transactions` ;
- écrire ou modifier une table (lecture **seule**) ;
- reconstruire l'historique ;
- appliquer une nouvelle logique métier (seuils, règles, correctifs) ;
- combler un `NULL` par `0`.

## 22. Réponses au critère de fin

| # | Question | Réponse |
|---|---|---|
| 1 | Où vient le RÉEL ? | `monitoring_activite_produits.nb_transactions`, écrit par le batch 2 min. |
| 2 | Où vient la PRÉVISION ? | `monitoring_predictions.prediction`, écrite par l'ordonnanceur ; Classe 2 incluse depuis P9-1, à la maille `jour`. |
| 3 | Où vient le PROFIL ? | `monitoring_profils_produits`, recalculé depuis le réel sur fenêtre glissante. |
| 4 | Comment sont-ils joints ? | Réel/prévision : 4 colonnes identiques. Réel/profil : `niveau + produit_id + plage_horaire_id + jour_semaine + type_jour`, **sans `date_plage`**. `LEFT JOIN` depuis le réel. |
| 5 | Quel est le grain ? | §4 — porté par index UNIQUE ; le profil a une clé à 5 colonnes, pas 4. |
| 6 | 15 min / heure / jour ? | §8, §9, §10 — 1..96 / 1..24 / `NULL`. Aucune conversion côté dashboard. |
| 7 | Hors périmètre ? | §11 — réel au jour, jamais de prévision ni de profil ; à identifier explicitement, sans les marquer en échec. |
| 8 | Rôle de `date_creation` ? | §15 — instant d'insertion, jamais réécrit ; traçabilité. Pas un filtre du réel. |
| 9 | Rôle de `date_derniere_maj` ? | §16 — dernière modification **effective** ; fraîcheur. |
| 10 | Que manque-t-il ? | §19 — M-2 à M-6, plus l'ambiguïté A-1. M-1 est résolu (P9-1). |
