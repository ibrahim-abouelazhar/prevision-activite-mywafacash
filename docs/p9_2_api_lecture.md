# API Flask de restitution — étape P9-2

Première couche entre SQL Server et le futur dashboard :

```
SQL Server  ->  API Flask  ->  Dashboard (étape suivante, NON commencée)
```

L'API est un **lecteur**. Elle ne produit aucune prévision, ne calcule aucune
statistique, ne touche à aucune logique ML. Toute la science a été faite en
amont par le pipeline ; l'API assemble et transmet.

Contrat de données de référence : [`docs/dashboard_data_contract.md`](dashboard_data_contract.md).
Référence de non-régression du pipeline, inchangée : `10.705375321004464` (P5-G).

---

## 1. Lancer l'API localement

```bash
python -m src.api.app
```

Le démarrage affiche la cible SQL **avant** toute lecture :

```
serveur   : localhost\SQLEXPRESS
base      : MyWafacash_Dev
tables    : dbo.monitoring_activite_produits, dbo.monitoring_predictions,
            dbo.monitoring_profils_produits
acces     : authentification Windows — LECTURE SEULE
```

Variante Flask :

```powershell
$env:FLASK_APP = "src.api.app"
flask run
```

L'API écoute sur `http://127.0.0.1:5000`.

## 2. Configurer SQL Server

L'API n'a **pas** de configuration propre. Elle passe par
`database/connexion.py`, seule porte SQL du projet, dont les paramètres sont
surchargeables par variables d'environnement — c'est le seul levier pour passer
de `local` à `production`, sans modification de code :

| Variable | Défaut |
|---|---|
| `MYWAFACASH_SQL_SERVER` | `localhost\SQLEXPRESS` |
| `MYWAFACASH_SQL_DATABASE` | `MyWafacash_Dev` |
| `MYWAFACASH_SQL_DRIVER` | `ODBC Driver 18 for SQL Server` |
| `MYWAFACASH_SQL_USER` | absent → authentification Windows intégrée |
| `MYWAFACASH_SQL_PASSWORD` | — |

## 3. Lecture seule, au sens strict

Toutes les requêtes vivent dans `src/api/lecture_dashboard.py` et sont des
`SELECT`. L'API n'émet jamais `INSERT`, `UPDATE`, `DELETE` ni `MERGE` dans les
tables du pipeline. Les connexions sont ouvertes sans `autocommit` et refermées
sans `commit`.

Trois contrôles automatiques le vérifient plutôt que de le promettre :

- le SQL **émis** ne contient aucun verbe d'écriture (`test_20`) ;
- le **source** du module de lecture non plus, y compris pour une requête
  jamais exécutée par les tests (`test_20b`) ;
- les compteurs des trois tables sont **inchangés** après une série d'appels
  sur la vraie base (`test_integration_aucune_ecriture_dans_la_base`).

## 4. Endpoints

### `GET /api/activite`

Réel, prévision et profil d'un produit pour une journée.

| Paramètre | Obligatoire | Forme | Rôle |
|---|---|---|---|
| `produit_id` | oui | entier 1..46 | identifiant du référentiel projet |
| `date` | oui | `AAAA-MM-JJ` | journée consultée |
| `niveau` | non | `15min` / `heure` / `jour` | **validé** s'il est fourni ; sinon déduit du registre de routage |

```
GET /api/activite?produit_id=10&date=2026-05-01
```

Si `niveau` contredit la maille du produit au registre, la requête est refusée
(`400 niveau_incoherent`) — jamais servie à une autre maille.

### `GET /api/produits`

Les 46 produits avec leur périmètre, leur stratégie et leur maille de
restitution. Permet au dashboard de peupler son sélecteur **sans lire
`config/routage_produits.yaml`** — c'est ce qui ferme le manque M-2 du contrat.

### `GET /api/sante`

Vivacité de l'API et cible SQL configurée. N'ouvre aucune connexion.

## 5. Structure JSON

```jsonc
{
  "produit": {
    "produit_id": 10,
    "libelle": "CMI TO WALLET",       // référentiel, TEL QUEL (fautes comprises)
    "niveau_agregation": "15min",
    "statut_perimetre": "actif",      // actif | hors_perimetre
    "strategie_code": "lgbm_15min"
  },
  "contexte": {
    "date_plage": "2026-05-01",
    "jour_semaine": 4,                // 0 = LUNDI ... 6 = dimanche
    "type_jour": "FERIE",             // dérivé de la date, jamais figé
    "genere_a": "2026-08-24T17:34:31",
    "fraicheur": {
      "reel_derniere_maj": "2026-08-23T18:54:34",
      "prediction_derniere_maj": "2026-08-23T18:51:07",
      "profil_derniere_maj": "2026-08-23T20:57:34"
    }
  },
  "series": [
    {
      "plage_horaire_id": 37,         // null à la maille `jour`
      "heure_debut": "2026-05-01T09:00:00",   // null à la maille `jour`
      "heure_fin":   "2026-05-01T09:15:00",   // null à la maille `jour`
      "disponibilite_reel": "close",  // close | en_cours | futur
      "reel": 1,                      // null si futur ou absent — JAMAIS 0 par défaut
      "prediction": 1.0250468700244084,  // null si statut != "ok"
      "statut": "ok",                 // null si aucune ligne de prévision
      "message": null,                // motif du refus, conservé tel quel
      "profil": {                     // null si aucun profil
        "nb_transactions_moyen": 1.0,
        "nb_transactions_median": 1.0,
        "ecart_type": null,           // null si nb_jours_analyse = 1 (INDÉFINI)
        "nb_transactions_min": 1,
        "nb_transactions_max": 1,
        "nb_jours_analyse": 1
      }
    }
  ]
}
```

### Règles de sérialisation, non négociables

1. **`null` reste `null`.** Aucun `fillna(0)` nulle part. Un `0` est une valeur
   mesurée ou prévue ; `null` est une absence. Le dashboard affiche un **trou**,
   jamais un zéro.
2. **`prediction` est recopiée telle quelle** — pas de clip, pas de `max(0, .)`,
   pas d'arrondi. L'arrondi est une décision d'**affichage**.
3. **Un créneau futur n'a pas de réel**, même si une ligne existe en base. Une
   période en cours conserve son réel **partiel**, marqué `en_cours` : il ne
   doit pas être comparé à la prévision comme un résultat final.
4. **Le `plage_horaire_id` ne doit jamais être affiché nu** : `9` ne désigne pas
   la même période selon la maille. Utiliser `heure_debut` / `heure_fin`, qui
   sont stockés et non ambigus — et que l'API ne recalcule pas.

### Ce que l'API ne renvoie pas, et pourquoi

`montant_total`, `pay_id`, `region_id`, `ville_id`, `secteur_id` et les trois
`seuil_*` sont **toujours `NULL` en base par décision** (contrat §6). Les
exposer laisserait croire à une dimension d'analyse qui n'existe pas. Aucun
code couleur d'alerte n'est calculé : la politique métier n'a pas été arbitrée.

## 6. Codes HTTP

| Code | `erreur.code` | Cas |
|---|---|---|
| 200 | — | succès, **y compris `series: []`** (journée sans donnée) |
| 400 | `parametre_manquant` | `produit_id` absent |
| 400 | `produit_id_invalide` | `produit_id` non entier |
| 400 | `date_invalide` | date absente ou hors format `AAAA-MM-JJ` |
| 400 | `niveau_incoherent` | `niveau` contredisant le registre, ou inconnu |
| 404 | `produit_inexistant` | `produit_id` hors référentiel (1..46) |
| 404 | `route_inconnue` | chemin inconnu |
| 503 | `erreur_sql` | base injoignable ou requête en échec |

Une erreur SQL n'est **jamais** masquée par une réponse vide : le dashboard doit
pouvoir distinguer « journée sans donnée » de « base injoignable ».

## 7. Les trois mailles

| Maille | Produits | `plage_horaire_id` | Réel | Prévision | Profil |
|---|---|---|---|---|---|
| `15min` | 13 (Classe 1-A) | 1..96 | oui | oui | oui |
| `heure` | 5 (Classe 1-C) | 1..24 | oui | oui | oui |
| `jour` | 3 (Classe 2 : `mm7`, `mm56`, `regle_paie`) | `null` | oui | oui (depuis P9-1) | oui |
| `jour` | 25 hors périmètre (Classe 3) | `null` | **oui** | **jamais** | **jamais** |

À la maille `heure`, rien n'est divisé par 4 et aucun créneau 15 min n'est
fabriqué. À la maille `jour`, `plage_horaire_id`, `heure_debut` et `heure_fin`
sont `null` : la date **est** la période.

**Hors périmètre ≠ erreur de prévision.** Les 25 produits de Classe 3 ont une
activité réelle à montrer ; leur absence de prévision est le comportement
attendu. Le dashboard les distingue par `statut_perimetre: "hors_perimetre"`,
et non en devinant à partir d'une prédiction manquante.

## 8. Architecture

```
src/api/
    lecture_dashboard.py   3 SELECT bornés, une par table — seule porte SQL
    service_activite.py    résolution produit/date, disponibilité, assemblage
    app.py                 routes Flask, codes HTTP, sérialisation
```

Aucune définition métier n'est créée : les quatre notions dont l'API a besoin
sont **importées** de leur source unique.

| Notion | Source |
|---|---|
| libellé produit | `src/data/referentiel_produits.py` (`produits.csv`) |
| périmètre / stratégie | `src/models/routage.py` (`routage_produits.yaml`) |
| `type_jour` | `src/data/profils_produits.type_jour_des_dates` (calendrier `ferie_chome`) |
| `jour_semaine` | `pandas.dt.dayofweek`, 0 = lundi |

Deux points où une deuxième définition aurait été un défaut réel :

- **`type_jour`** est calculé pour la date consultée, jamais figé à `NORMAL`.
  L'exemple SQL du dépôt le fixe en dur ; le recopier ferait perdre
  silencieusement son profil à un jour férié. Un test vérifie que l'API et le
  producteur des profils donnent la **même** réponse sur les mêmes dates.
- **`jour_semaine`** n'utilise pas `DATEPART(weekday)`, qui dépend de
  `@@DATEFIRST` et compte à partir du dimanche.

### Trois lectures plutôt qu'une jointure

Le contrat impose de partir du réel et d'aller vers les deux autres en
`LEFT JOIN`. C'est fait en **trois requêtes bornées**, assemblées par clé exacte
en Python, et non en une jointure à trois tables — pour une raison de
correction : la clé du profil (`jour_semaine` + `type_jour`, **sans date**)
n'est pas celle de la prévision (les 4 colonnes du réel). Les mélanger dans un
seul `LEFT JOIN` multiplierait les lignes dès que le profil porte plusieurs
`type_jour`.

Chaque requête est bornée côté SQL sur `(niveau_agregation, produit_id, date)` :
aucune table n'est rapatriée en entier pour être filtrée ensuite en Python.

## 9. Tests

```bash
python -m pytest tests/test_api_p9_2.py -q
```

Deux dispositifs complémentaires :

- **base double** (`tests/double_lecture_api.py`) pour la sémantique — elle
  fabrique les cas que `MyWafacash_Dev` ne contient pas : prévisions
  journalières, statuts de refus, créneaux futurs et en cours ;
- **intégration SQL réelle** (marqueurs `sql_reel`) pour prouver que le T-SQL
  émis est valide — ce qu'un double ne peut pas prouver, puisqu'il ne parse pas
  le SQL. C'est précisément le trou qu'une base double avait laissé passer en
  P8-5. Ces tests sont **ignorés** si la base est injoignable, jamais
  silencieusement verts.

## 10. Limites connues

- **Watermark du pipeline** (M-4) : l'API expose `date_derniere_maj` par source,
  et **n'interprète pas** une valeur ancienne comme une erreur — elle peut
  vouloir dire « stable ». Distinguer « stable » de « bloqué » demande le
  watermark de l'ordonnanceur ; ce n'était pas à inventer dans cette étape.
- **Horizon** : les prévisions stockées sont à `t+1` à la maille du produit, seul
  horizon validé. L'API transmet ce qui est en base et n'en projette aucun autre.
- **Base de développement** : `MyWafacash_Dev` ne contient encore aucune
  prévision de maille `jour`, et 22 des 25 produits hors périmètre y ont du réel.
  Le chemin de lecture des trois règles gelées est donc couvert par le double,
  pas par l'intégration.
