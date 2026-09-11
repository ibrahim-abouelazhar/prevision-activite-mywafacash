# Production — prévision quotidienne à la maille JOUR (Classe 2)

Mise en service et exploitation de la tâche planifiée **`MyWafacash - Prevision Jour`**, qui produit chaque matin les prévisions journalières des trois produits de Classe 2.

Ce document ne couvre que cette tâche. Le worker temps réel, l'API et le dashboard ont leur propre cycle de vie et ne sont pas touchés par ce qui suit.

---

## 1. Ce que fait la tâche

| | |
|---|---|
| **Périmètre** | 3 produits : `7` Annulation cash express (`mm7`), `28` Retour Cash Express (`mm56`), `33` Virement reçu (`regle_paie`) |
| **Maille** | la journée entière — `niveau_agregation = 'jour'`, créneau `NULL` |
| **Jour prévu** | le **lendemain de la dernière journée clôturée par le batch**, déduit du watermark et jamais de l'horloge. Lancée le matin du jour J, elle prévoit donc J. |
| **Écriture** | `dbo.monitoring_predictions`, par `MERGE` idempotent |
| **Modèle** | aucun. Trois **règles déterministes gelées** ; aucun artefact LightGBM n'est chargé sur ce chemin. |

Cette cadence est **distincte** de celle des prévisions intrajournalières : l'ordonnanceur refuse la maille `jour` par conception, et la Classe 2 ne se déclenche pas sur un watermark intra-journalier mais sur une **clôture de journée**.

## 2. Prérequis

1. Le dépôt déployé sur le serveur, avec son venv (`venv\Scripts\python.exe`) et `pip install -r requirements.txt` passé.
2. Le **worker temps réel en service** : c'est lui qui fait avancer le watermark. Sans watermark, aucune journée n'est clôturée et la tâche refuse de prévoir — comportement voulu.
3. Un accès SQL en lecture **et écriture** sur `dbo.monitoring_predictions`, en lecture sur `dbo.monitoring_activite_produits` et `dbo.batch_temps_reel_etat`.
4. Le **flux de production** créé et alimenté.
5. **R6 vérifié** (§8) — à faire avant d'activer la tâche.

## 3. Variables nécessaires

Elles se posent dans **`deploy\.env`**, copié depuis `deploy\.env.exemple` puis renseigné sur le serveur.

> **`deploy\.env` n'est pas versionné** : la règle `.env` du `.gitignore` le couvre (un motif sans barre oblique s'applique à tous les niveaux). Aucune valeur d'entreprise, aucun mot de passe ne doit entrer dans le dépôt — c'est pourquoi le wrapper ne contient aucune valeur en dur et n'applique **aucun flux par défaut**.

| Variable | Obligatoire | Rôle |
|---|---|---|
| `MYWAFACASH_BATCH_FLUX` | **oui** | flux dont le watermark tranche la clôture des journées. `demo_p8_6a` est **refusé**. |
| `MYWAFACASH_BATCH_ARCHITECTURE` | posée par le wrapper à `temps_reel` | décide de la table d'état lue. Une autre valeur fait **refuser** le wrapper plutôt que de lire la mauvaise table. |
| `MYWAFACASH_SQL_SERVER` / `_DATABASE` | oui | cible SQL. À défaut : `localhost\SQLEXPRESS` / `MyWafacash_Dev` — jamais ce qu'on veut en production. |
| `MYWAFACASH_SQL_USER` / `_PASSWORD` | non | à laisser vides pour une **authentification Windows intégrée** : aucun secret ne transite alors par un fichier. Voie recommandée. |
| `MYWAFACASH_PYTHON` | non | interpréteur, si le venv n'est pas dans `<racine>\venv`. |
| `MYWAFACASH_LOG_DIR` | non | dossier des journaux. Défaut : `<racine>\logs`. |
| `MYWAFACASH_ENV_FILE` | non | désigne un autre fichier de configuration (recette, pré-production). |

L'environnement déjà posé dans le processus **prime** sur le fichier : celui-ci ne remplit que les trous, ce qui permet un rejeu manuel sans éditer la configuration.

## 4. Installation de la tâche

```bat
copy deploy\.env.exemple deploy\.env
notepad deploy\.env
```

Éditer ensuite `deploy\MyWafacash-PrevisionJour.xml` et y remplacer les trois valeurs marquées :

- `<Command>` → chemin réel de `deploy\prevoir_jour.bat` ;
- `<WorkingDirectory>` → racine du dépôt sur le serveur ;
- `<UserId>` → compte de service (`DOMAINE\compte_de_service` est un gabarit, pas un compte).

Vérifier **d'abord à la main**, sans planificateur :

```bat
deploy\prevoir_jour.bat
echo Code retour : %ERRORLEVEL%
```

Puis importer :

```bat
schtasks /Create /XML deploy\MyWafacash-PrevisionJour.xml /TN "MyWafacash - Prevision Jour"
schtasks /Query  /TN "MyWafacash - Prevision Jour" /V /FO LIST
schtasks /Run    /TN "MyWafacash - Prevision Jour"
```

> Le fichier XML est en **UTF-8** et sa déclaration le dit. Les exports du Planificateur sont en UTF-16 : si vous réexportez la tâche depuis la console, l'encodage changera — c'est normal, ne pas « corriger » la déclaration à la main, sous peine d'un échec d'import sans rapport apparent avec la tâche.

## 5. Heure d'exécution

**06:30, tous les jours.** La prévision porte sur la journée entière : elle n'a pas besoin d'exister avant l'ouverture de l'activité. À 06:30, le watermark a franchi minuit depuis longtemps, donc la veille est clôturée et la cible est bien le jour courant.

Lancée trop tôt (avant que le worker n'ait dépassé minuit), la tâche ne produit pas de fausse valeur : elle refuse, faute de journée clôturée.

## 6. Codes de retour

Le wrapper rend **tel quel** le code du script ; il apparaît dans la colonne « Dernier résultat d'exécution » du Planificateur.

| Code | Signification | Y a-t-il eu écriture ? | Action |
|---|---|---|---|
| **0** | prévisions produites et persistées | oui | aucune |
| **1** | **refus métier** — au moins un produit n'est pas `ok` (typiquement `mm56` / produit 28, historique insuffisant) | **non, aucune** | lire le journal ; voir §8. **Ne pas ajouter `--forcer`.** |
| **2** | erreur de **configuration** — flux absent ou de démonstration, architecture incohérente, interpréteur introuvable, connexion impossible | non | corriger `deploy\.env`, voir §9 |
| autre | erreur **inattendue** — exception non rattrapée, SQL injoignable | indéterminée | lire la trace complète dans le journal |

Le refus est **en bloc** : si un seul produit n'est pas `ok`, rien n'est écrit — y compris les prévisions correctes des deux autres. C'est une décision de conception, pas un défaut.

## 7. Journaux

`<racine>\logs\prevoir_jour_AAAA-MM-JJ.log`, un fichier par jour, en date ISO (le format de `%DATE%` dépend des paramètres régionaux et ne peut pas servir à nommer un fichier de façon portable).

Chaque exécution y écrit le flux, l'architecture, le serveur et la base, le watermark, le jour prévu, la ligne d'historique dense de chaque produit (`grille`, `reels`, `zeros`, `nan`, `connus`), le statut des trois prévisions, puis le code de retour traduit en clair.

Aucune rotation automatique n'est en place : prévoir une purge (par exemple `forfiles /p logs /m prevoir_jour_*.log /d -90 /c "cmd /c del @file"`).

## 8. Vérification de R6 — **avant la première activation**

`mm56` (produit 28) exige **56 jours connus**. En dessous, la tâche sortira en code 1 **chaque jour**, sans jamais rien écrire, y compris pour les produits 7 et 33.

Un « jour connu » n'est pas une ligne de la table : toute journée comprise entre la première observation du produit et le dernier jour clôturé est connue — les journées **à zéro comptent**, densifiées à la lecture. Compter les lignes réelles sous-estime donc lourdement l'historique disponible (mesuré en développement : 209 lignes réelles pour **448 jours connus**).

Contrôle **en lecture seule** à exécuter sur la base de production :

```sql
DECLARE @flux varchar(100) = '<FLUX_PRODUCTION>';

DECLARE @wm datetime = (
    SELECT derniere_borne_fin FROM dbo.batch_temps_reel_etat WHERE flux = @flux
    -- architecture 'historique' :
    -- SELECT watermark_date_op FROM dbo.batch_agregation_etat WHERE flux = @flux
);

-- Journee j clôturee <=> minuit(j) + 1 jour <= watermark
DECLARE @dernier_clos date = DATEADD(day, -1, CAST(@wm AS date));

SELECT  p.produit_id,
        CASE p.produit_id WHEN 7 THEN 'mm7' WHEN 28 THEN 'mm56'
                          WHEN 33 THEN 'regle_paie' END       AS strategie,
        MIN(CAST(p.date_plage AS date))                       AS premiere_observation,
        COUNT(DISTINCT CAST(p.date_plage AS date))            AS lignes_reelles,
        @dernier_clos                                         AS dernier_jour_cloture,
        DATEDIFF(day, MIN(CAST(p.date_plage AS date)), @dernier_clos) + 1 AS jours_connus
FROM    dbo.monitoring_activite_produits AS p
WHERE   p.niveau_agregation = 'jour'
  AND   p.produit_id IN (7, 28, 33)
  AND   CAST(p.date_plage AS date) <= @dernier_clos
GROUP BY p.produit_id
ORDER BY p.produit_id;
```

Seuils contractuels, par produit et par stratégie :

| Produit | Stratégie | Seuil | D'où vient le nombre |
|---|---|---|---|
| 7 | `mm7` | **≥ 7 jours connus** | `validate_subgroup_B.FENETRE_MM = 7`, avec `min_periods=fenetre` : la moyenne reste indéfinie tant que les 7 jours ne sont pas tous connus |
| 28 | `mm56` | **≥ 56 jours connus** | `validate_retour_cash_express.FENETRE_MM = 56`, même convention `min_periods=fenetre` |
| 33 | `regle_paie` | **≥ 93 jours connus** | `_JOURS_PAR_EVENEMENT_PAIE = 31` × `B.N_EVENEMENTS_VOLUME = 3` = **93**. Trois événements de paie, à raison d'un par mois calendaire ; 31 est la borne haute d'un mois, ce qui garantit la couverture des trois événements quel que soit l'enchaînement des mois. |

> **93, pas 90.** Le calcul n'est pas « 3 × 30 jours » : la constante du code vaut 31. Un produit 33 à 91 ou 92 jours connus **ne passe pas** le seuil et ressort en `historique_insuffisant` — donc code 1, et annulation en bloc de l'écriture pour les trois produits. Les valeurs de référence sont `HISTORIQUE_MINIMUM` dans `src/inference/regles.py` ; ce tableau n'en est qu'un rappel.

`lignes_reelles` est informatif et **ne doit pas** servir de critère.

`regle_paie` porte en outre une exigence qui n'est pas une profondeur d'historique : le **référentiel des fériés chômés est obligatoire**. Sans lui, `jours_ouvres` compterait un jour chômé comme ouvré et placerait l'événement de paie à la mauvaise date ; la règle lève plutôt que d'accepter un calendrier vide.

Contrôle équivalent par le chemin réel, sans aucune écriture :

```bat
set MYWAFACASH_BATCH_ARCHITECTURE=temps_reel
python scripts\prevoir_jour.py --flux <FLUX_PRODUCTION>
```

(sans `--ecrire`, sans `--forcer` : le script est en lecture seule par défaut et affiche la colonne `connus` de chaque produit.)

**Si le produit 28 est en dessous de 56**, trois options — et le choix appartient à l'encadrement, pas à l'exploitation :

1. **attendre** l'accumulation d'historique clôturé, tâche désactivée entre-temps ;
2. **amorcer** la base par un backfill historique (`scripts\agreger_historique.py`, qui ne lit ni n'écrit le watermark temps réel et ne peut donc pas perturber le worker) ;
3. **sortir temporairement le produit 28** du périmètre.

`--forcer` n'est pas une quatrième option : il persisterait la ligne du 28 avec son statut et `prediction = NULL`. C'est une trace honnête d'un refus, jamais un déblocage — et il n'a rien à faire dans une exécution automatique. Le wrapper ne le passe jamais.

## 9. Diagnostic d'un échec

| Symptôme dans le journal | Cause | Correction |
|---|---|---|
| `MYWAFACASH_BATCH_FLUX n'est pas definie` | `deploy\.env` absent ou non renseigné | renseigner le flux |
| `flux de DEMONSTRATION 'demo_p8_6a'` | flux de démo hérité ou recopié | mettre le flux de production |
| `MYWAFACASH_BATCH_ARCHITECTURE vaut '...'` | architecture incohérente | `temps_reel`, ou lancer le script à la main |
| `interpreteur introuvable` | venv déplacé | poser `MYWAFACASH_PYTHON` |
| `aucune journee clôturee (watermark ...)` | worker arrêté, ou flux jamais alimenté | redémarrer le worker ; vérifier le flux |
| `historique_insuffisant` sur le produit 28 | R6 | §8 |
| `ECRITURE ANNULEE` | un produit n'est pas `ok` | idem — l'annulation est en bloc |
| exception `pyodbc` | SQL injoignable, droits manquants | vérifier la connexion et les droits du compte de service |

## 10. Après un redémarrage du serveur

Rien à faire. La tâche est enregistrée dans le Planificateur et survit au redémarrage. `StartWhenAvailable` fait partir l'exécution **dès que possible** si l'échéance de 06:30 a été manquée (serveur éteint, en veille).

Un déclencheur « au démarrage » a été volontairement écarté : il produirait une exécution inutile à chaque redémarrage, alors que `StartWhenAvailable` ne rattrape que les échéances réellement manquées.

Le rattrapage ne remonte **pas** plusieurs jours : une tâche restée muette trois jours ne sert, à sa reprise, que le jour courant. Les journées intermédiaires se reprennent à la main (§11) si elles sont jugées nécessaires.

## 11. Relance manuelle

L'écriture se fait par `MERGE` sur la clé `(produit_id, niveau_agregation, date_plage, plage_horaire_id)` : **relancer est sans danger**, deux exécutions le même jour produisent la même ligne, et un rejeu à l'identique ne touche même pas `date_derniere_maj`.

```bat
rem par le planificateur
schtasks /Run /TN "MyWafacash - Prevision Jour"

rem ou directement, journal compris
deploy\prevoir_jour.bat

rem contrôle sans écrire
python scripts\prevoir_jour.py --flux <FLUX_PRODUCTION>

rem reprise d'une journee passee (rare, et a decider)
python scripts\prevoir_jour.py --flux <FLUX_PRODUCTION> --date 2026-07-28 --ecrire
```

Une reprise sur date passée produit une valeur **rétrospective**, calculée sur une grille dense arrêtée au watermark d'aujourd'hui et non à celui du jour visé. Elle ne reconstitue pas ce qui aurait été servi en temps réel. À n'utiliser qu'en connaissance de cause.

---

## Fichiers

| Fichier | Rôle |
|---|---|
| `deploy\prevoir_jour.bat` | wrapper : configuration, garde-fous, journal, code de retour |
| `deploy\.env.exemple` | modèle de configuration, versionné, sans aucune valeur réelle |
| `deploy\.env` | configuration réelle du serveur — **non versionné** |
| `deploy\MyWafacash-PrevisionJour.xml` | définition importable de la tâche |
| `scripts\prevoir_jour.py` | le script ; aucune logique métier n'est ailleurs |
| `tests\test_prevoir_jour_cli.py` | garde-fous du CLI |
| `tests\test_deploy_prevoir_jour.py` | garde-fous du wrapper et de la définition de tâche |
