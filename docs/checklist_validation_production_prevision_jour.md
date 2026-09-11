# Check-list de validation en production — prévision quotidienne (Classe 2)

Procédure à exécuter **sur le serveur de production**, par l'opérateur disposant de l'accès à la base et au Planificateur de tâches.

Ce document est **autonome** : il contient tout ce qui est nécessaire à la validation et à la mise en service. Il n'est pas la documentation technique — celle-ci vit dans `docs/production_prevision_jour.md` et n'a pas à être ouverte pour dérouler cette check-list.

---

## 0. Avant de commencer

### Version du code validée

| | |
|---|---|
| Branche | `production` |
| Commits de la Classe 2 | `03ee576` flux obligatoire · `89e8fe2` planification · `83d7969` dépendances · `c40485c` seuil `regle_paie` à 93 |
| Référence figée | `reference-complete` = `8ceb864` — **ne jamais la modifier** |

### Ce que fait la prévision quotidienne

Trois produits de Classe 2, à la maille **journée entière** :

| `produit_id` | Libellé | Stratégie | Nature |
|---|---|---|---|
| 7 | Annulation cash express | `mm7` | moyenne mobile 7 jours |
| 28 | Retour Cash Express | `mm56` | moyenne mobile 56 jours glissante |
| 33 | Virement reçu | `regle_paie` | médiane des 3 derniers événements de paie |

Aucun modèle d'apprentissage n'est chargé : ce sont **trois règles déterministes gelées**. Le jour prévu est le **lendemain de la dernière journée clôturée par le batch**, déduit du watermark et jamais de l'horloge.

### Règles de sécurité — non négociables

1. **Aucun secret dans Git.** Les valeurs de production vivent dans `deploy\.env`, non versionné (couvert par la règle `.env` du `.gitignore`).
2. **Jamais un flux de démonstration ou de test en production** : ni `demo_p8_6a`, ni `demo_production_finale`, ni `demo_sql_live`, ni `audit_tr`, ni `e2e_prediction`, ni aucun autre flux d'essai.
3. **Ne jamais inventer le nom du flux de production.** S'il n'est pas connu avec certitude, la procédure s'arrête à l'étape A.
4. **Jamais `--forcer`.** Il ne débloque rien : il persiste des lignes de refus avec `prediction = NULL`. Ce n'est pas une solution à un historique trop court.
5. **Les étapes A à G sont strictement en lecture seule.** La première écriture possible est l'étape H.
6. **Ne jamais modifier les données pour faire passer R6** : pas de zéros fabriqués, pas de lignes ajoutées, pas de watermark avancé à la main.
7. **Ne pas modifier le code pendant la validation.** Un défaut constaté se signale ; il ne se corrige pas en séance.

### Progression

Les étapes **C, D, E, F** sont **bloquantes** : en cas d'échec, la procédure s'arrête et le résultat est remonté. On n'enchaîne pas « pour voir ».

```
A → B → C → D → E → F → G   (lecture seule)
                          ↓
                          H   ← première écriture, sous conditions cumulatives
                          ↓
                    I → J → K → L
```

---

## 1. Feuille de relevé — à remplir AVANT de commencer

### Informations obligatoires

| # | Information | Valeur | Contrainte |
|---|---|---|---|
| 1 | Nom exact du **flux de production** | `________________` | **Identique** à celui du Worker (`--flux`) et de l'API. Aucun flux demo/test/audit. |
| 2 | Serveur SQL (instance) | `________________` | |
| 3 | Base de données | `________________` | |
| 4 | Mode d'authentification SQL | `________________` | Windows intégrée **recommandée** : aucun secret dans un fichier |
| 5 | Compte de service de la tâche | `________________` | SELECT sur `monitoring_activite_produits` et `batch_temps_reel_etat` ; **INSERT + UPDATE** sur `monitoring_predictions` |
| 6 | Chemin du dépôt sur le serveur | `________________` | |
| 7 | Chemin du venv (ou `python.exe`) | `________________` | `<racine>\venv\Scripts\python.exe` par défaut |
| 8 | Worker temps réel en service ? | ☐ oui ☐ non | **C'est lui qui fait avancer le watermark.** Sans lui, aucune journée n'est clôturée et rien ne peut être prévu. |

### Informations optionnelles

| # | Information | Valeur | Défaut |
|---|---|---|---|
| 9 | Dossier des journaux | `________________` | `<racine>\logs` |
| 10 | Driver ODBC | `________________` | `ODBC Driver 18 for SQL Server` |
| 11 | Heure d'exécution souhaitée | `________________` | 06:30 |
| 12 | Politique de purge des journaux | `________________` | aucune (à décider) |

> **Si la case 1 ne peut pas être remplie avec certitude, arrêtez ici.** Un flux inventé ou recopié d'une démonstration ferait lire un watermark sans rapport, déclarer clôturée une journée qui ne l'est pas, et servir des prévisions plausibles sur la mauvaise date — **sans aucune erreur visible**. C'est le défaut le plus dangereux de toute la chaîne.

---

## A. Configuration

Vérifier que `deploy\.env` existe sur le serveur et porte au minimum :

```
MYWAFACASH_BATCH_FLUX=<FLUX_PRODUCTION>
MYWAFACASH_BATCH_ARCHITECTURE=temps_reel
MYWAFACASH_SQL_SERVER=<SERVEUR>
MYWAFACASH_SQL_DATABASE=<BASE>
```

Si le fichier n'existe pas : `copy deploy\.env.exemple deploy\.env` puis renseigner.

**Contrôle de cohérence — le point central.** Le même flux doit être utilisé par les **trois** processus :

| Processus | Où le flux est posé |
|---|---|
| Worker temps réel | argument `--flux` de `scripts\worker_temps_reel.py` |
| API de lecture | variable `MYWAFACASH_BATCH_FLUX` de son processus |
| Prévision quotidienne | `MYWAFACASH_BATCH_FLUX` dans `deploy\.env` |

☐ Les trois portent la même valeur
☐ Cette valeur n'est **pas** un flux de démonstration, de test ou d'audit

> **ARRÊT** si les trois divergent : le dashboard afficherait une couverture sans rapport avec les prévisions écrites.

---

## B. Connexion SQL

Lecture seule. Sur la base de production :

```sql
-- B.1 — identité de la connexion et droits effectifs
SELECT  @@SERVERNAME                        AS serveur,
        DB_NAME()                           AS base,
        SUSER_SNAME()                       AS compte,
        IS_ROLEMEMBER('db_datareader')      AS lecteur,
        IS_ROLEMEMBER('db_datawriter')      AS ecrivain;

-- B.2 — les trois tables necessaires existent-elles ?
SELECT  t.name AS table_presente
FROM    sys.tables AS t
WHERE   t.name IN ('monitoring_activite_produits',
                   'monitoring_predictions',
                   'batch_temps_reel_etat')
ORDER BY t.name;
```

☐ `serveur` et `base` correspondent aux lignes 2 et 3 de la feuille de relevé
☐ B.2 renvoie **3 lignes**
☐ Le compte a bien la lecture, et l'écriture sur `monitoring_predictions`

> **ARRÊT** si une table manque ou si le compte n'a pas les droits : rien de ce qui suit ne peut fonctionner.

---

## C. Architecture — étape bloquante

L'architecture décide de **la table d'état lue** : `batch_temps_reel_etat` en `temps_reel`, `batch_agregation_etat` en `historique`. Une valeur erronée fait chercher le watermark dans une table que le worker n'alimente pas.

```bat
cd <racine>
venv\Scripts\python.exe -c "from src.api.service_activite import architecture_batch; print(architecture_batch())"
```

Attendu : `temps_reel`

☐ La sortie est exactement `temps_reel`

> **ARRÊT IMMÉDIAT** si la sortie est `historique`, vide, ou si la commande lève `ArchitectureInvalide`. Ne pas continuer, ne pas « essayer quand même ».

---

## D. Flux — étape bloquante

```sql
-- D.1 — le flux de production existe-t-il vraiment ?
SELECT  flux, derniere_borne_fin, derniere_execution, statut, cycles_executes
FROM    dbo.batch_temps_reel_etat
WHERE   flux = '<FLUX_PRODUCTION>';

-- D.2 — quels flux existent sur cette base ? (controle de coherence)
SELECT  flux, derniere_borne_fin, derniere_execution, statut
FROM    dbo.batch_temps_reel_etat
ORDER BY flux;
```

☐ D.1 renvoie **exactement 1 ligne**
☐ `statut` n'est pas en erreur
☐ `derniere_execution` est récente (le worker tourne)
☐ Aucun flux de démonstration n'a été retenu par erreur

> **ARRÊT** si D.1 ne renvoie rien : le flux n'existe pas dans cette base. **Ne pas se rabattre sur un autre flux de la liste D.2** — vérifier d'abord la valeur avec l'équipe, et le fait que le worker écrit bien sur ce flux.

---

## E. Watermark — étape bloquante

```sql
DECLARE @flux varchar(100) = '<FLUX_PRODUCTION>';

DECLARE @wm datetime = (
    SELECT derniere_borne_fin
    FROM   dbo.batch_temps_reel_etat
    WHERE  flux = @flux
);

SELECT  @flux                                   AS flux,
        @wm                                     AS derniere_borne_fin,
        -- Journee j cloturee <=> minuit(j) + 1 jour <= watermark.
        -- Le dernier jour clos est donc la veille du jour du watermark.
        DATEADD(day, -1, CAST(@wm AS date))     AS dernier_jour_cloture,
        CAST(@wm AS date)                        AS date_cible_prevue,
        DATEDIFF(minute, @wm, SYSDATETIME())     AS retard_minutes;
```

Relever :

- `derniere_borne_fin` : `________________`
- `dernier_jour_cloture` : `________________`
- **`date_cible_prevue`** (le jour qui sera prévu) : `________________`

☐ `derniere_borne_fin` n'est pas `NULL`
☐ `retard_minutes` est faible (quelques minutes) — le worker suit
☐ `date_cible_prevue` correspond bien au jour courant

> **ARRÊT** si `derniere_borne_fin` est `NULL` : aucune journée n'est clôturée, rien ne peut être prévu. Vérifier que le worker temps réel tourne.
>
> Un retard important (heures, jours) n'est pas une erreur mais **décale la date cible vers le passé** : la prévision porterait sur un jour déjà écoulé. Le comprendre avant de continuer.

---

## F. Validation R6 — étape bloquante

### Ce qu'est un « jour connu »

**Ce n'est pas une ligne de la table.** À la lecture, l'historique est *densifié* :

| Situation | Valeur retenue |
|---|---|
| Ligne présente en base | valeur réelle, conservée telle quelle |
| Aucune ligne + journée **clôturée** | **`0` — l'absence est une MESURE** |
| Aucune ligne + journée **non clôturée** | `NaN` — l'absence est une IGNORANCE |

La grille commence à la **première observation réelle** du produit (jamais avant : un produit lancé en mars n'a pas réalisé zéro transaction en janvier, il n'existait pas) et s'arrête au **dernier jour clôturé**.

D'où la formule qui décide de R6 :

> **jours connus = (dernier jour clôturé − première observation) + 1**

Et une conséquence importante : puisque toute journée de cet intervalle est connue, et que le calcul est tronqué causalement à la veille du jour prévu, **aucun trou ne peut subsister dans la fenêtre utile**. Si le seuil contractuel passe, la fenêtre glissante `shift(1).rolling(56, min_periods=56)` est calculable.

> ⚠️ **Ne jamais utiliser le nombre de lignes SQL comme critère.** Mesure faite en développement : **209 lignes réelles pour 448 jours connus**. Compter les lignes sous-estime lourdement l'historique et ferait conclure à tort à un échec.

### Requête de contrôle (lecture seule)

```sql
DECLARE @flux varchar(100) = '<FLUX_PRODUCTION>';

DECLARE @wm datetime = (
    SELECT derniere_borne_fin
    FROM   dbo.batch_temps_reel_etat
    WHERE  flux = @flux
);

DECLARE @dernier_clos date = DATEADD(day, -1, CAST(@wm AS date));

SELECT  p.produit_id,
        CASE p.produit_id WHEN 7  THEN 'mm7'
                          WHEN 28 THEN 'mm56'
                          WHEN 33 THEN 'regle_paie' END        AS strategie,
        MIN(CAST(p.date_plage AS date))                        AS premiere_observation,
        MAX(CAST(p.date_plage AS date))                        AS derniere_ligne_reelle,
        COUNT(DISTINCT CAST(p.date_plage AS date))             AS lignes_reelles,
        @dernier_clos                                          AS dernier_jour_cloture,
        -- LE CHIFFRE QUI DECIDE : les journees a zero comptent comme connues.
        DATEDIFF(day, MIN(CAST(p.date_plage AS date)), @dernier_clos) + 1 AS jours_connus,
        CASE p.produit_id WHEN 7 THEN 7 WHEN 28 THEN 56 WHEN 33 THEN 93 END AS seuil,
        CASE WHEN DATEDIFF(day, MIN(CAST(p.date_plage AS date)), @dernier_clos) + 1
                  >= CASE p.produit_id WHEN 7 THEN 7 WHEN 28 THEN 56 WHEN 33 THEN 93 END
             THEN 'PASS' ELSE 'FAIL' END                       AS R6
FROM    dbo.monitoring_activite_produits AS p
WHERE   p.niveau_agregation = 'jour'
  AND   p.produit_id IN (7, 28, 33)
  AND   CAST(p.date_plage AS date) <= @dernier_clos
GROUP BY p.produit_id
ORDER BY p.produit_id;
```

> Si un produit **n'apparaît pas** dans le résultat, c'est qu'il n'a **aucune observation** à la maille jour : R6 est en échec pour lui, et c'est un cas distinct d'un historique trop court.

### Seuils contractuels — définitifs

| Produit | Stratégie | Seuil | D'où vient le nombre |
|---|---|---|---|
| 7 | `mm7` | **≥ 7 jours connus** | `validate_subgroup_B.FENETRE_MM = 7`, avec `min_periods=fenetre` |
| 28 | `mm56` | **≥ 56 jours connus** | `validate_retour_cash_express.FENETRE_MM = 56`, même convention |
| 33 | `regle_paie` | **≥ 93 jours connus** | `_JOURS_PAR_EVENEMENT_PAIE = 31` × `B.N_EVENEMENTS_VOLUME = 3` = **93** |

> **93, et jamais 90.** Le calcul n'est pas « 3 × 30 jours » : la constante du code vaut **31**, borne haute d'un mois calendaire, ce qui garantit la couverture de trois événements de paie quel que soit l'enchaînement des mois. Un produit 33 à 91 ou 92 jours connus **ne passe pas** et ressort en `historique_insuffisant`. Référence : `HISTORIQUE_MINIMUM` dans `src/inference/regles.py`.

`regle_paie` porte en outre une exigence qui n'est pas une profondeur d'historique : le **référentiel des fériés chômés est obligatoire**. Sans lui, un jour chômé serait compté comme ouvré et l'événement de paie placé à la mauvaise date ; la règle lève plutôt que d'accepter un calendrier vide.

### Tableau à remplir

| Produit | Stratégie | Première observation | Dernier jour clôturé | Jours connus | Seuil | R6 |
|---|---|---|---|---|---|---|
| 7 | `mm7` | | | | **7** | ☐ PASS ☐ FAIL |
| 28 | `mm56` | | | | **56** | ☐ PASS ☐ FAIL |
| 33 | `regle_paie` | | | | **93** | ☐ PASS ☐ FAIL |

### Si un produit échoue

**Ne rien modifier.** Ni les données, ni le code, ni le watermark. Ne pas fabriquer de zéros, ne pas ajouter de lignes.

Conséquence concrète à documenter dans le compte rendu : le produit ressort en `historique_insuffisant`, donc **la prévision sort en code 1 et n'écrit rien du tout** — l'annulation est **en bloc**, y compris pour les deux produits qui passaient. La tâche planifiée sortirait ainsi en code 1 chaque matin.

Trois options, et **le choix appartient à l'encadrement, pas à l'exploitation** :

1. **attendre** l'accumulation d'historique clôturé, tâche laissée désactivée ;
2. **amorcer** la base par un backfill historique (`scripts\agreger_historique.py`, qui ne lit ni n'écrit le watermark temps réel et ne peut donc pas perturber le worker) ;
3. **retirer temporairement** le produit en échec du périmètre.

`--forcer` n'est pas une quatrième option.

> **ARRÊT** si un produit est en FAIL : remonter le tableau et attendre l'arbitrage. Ne pas passer à H.

---

## G. Prévision SANS écriture

`scripts\prevoir_jour.py` est **en lecture seule par défaut** : sans `--ecrire`, il calcule, affiche et ne persiste rien. C'est la validation de bout en bout de la chaîne réelle, sans aucun risque.

> ⛔ **NE PAS lancer `deploy\prevoir_jour.bat` à cette étape.** Le wrapper passe **toujours** `--ecrire` : il écrirait en base. Le wrapper est réservé à l'étape H.

```bat
cd <racine>
set MYWAFACASH_BATCH_ARCHITECTURE=temps_reel
venv\Scripts\python.exe scripts\prevoir_jour.py --flux <FLUX_PRODUCTION>
echo Code retour : %ERRORLEVEL%
```

Sans `--ecrire`, sans `--forcer`.

**Lecture de la sortie.** L'en-tête rappelle `flux`, `architecture`, `watermark` et `jour prevu`. Le bloc « historique dense » donne, par produit : `grille`, `reels`, `zeros`, `nan` et surtout **`connus`** — à comparer au tableau F. Le bloc « previsions » donne la stratégie, la maille, le **statut** et la valeur.

| Code retour | Signification |
|---|---|
| **0** | les trois produits sont `ok` — R6 confirmé par le chemin réel |
| **1** | au moins un produit n'est pas `ok` (typiquement `historique_insuffisant`) |
| **2** | erreur de configuration (flux, architecture, connexion) |

☐ `flux` affiché = flux de production
☐ `architecture` affichée = `temps_reel`
☐ `jour prevu` = `date_cible_prevue` relevée en E
☐ `connus` cohérent avec le tableau F
☐ Les trois statuts sont `ok`
☐ **Code retour = 0**

> **ARRÊT** si le code retour n'est pas 0. Un code 1 confirme un échec R6 (retour à F) ; un code 2 renvoie à l'étape A ou M.

---

## H. Première vraie exécution — première écriture

### Conditions cumulatives

Cochez les six. **Une seule case vide interdit de continuer.**

☐ A — configuration validée, flux identique aux trois processus
☐ B — connexion et droits confirmés
☐ C — architecture = `temps_reel`
☐ D — flux de production identifié et existant
☐ E — watermark cohérent, date cible relevée
☐ F et G — R6 PASS pour les trois produits, code retour G = 0

### Exécution

La première exécution réelle passe par le **wrapper**, pas par le script : c'est exactement le chemin qu'empruntera le Planificateur — configuration → garde-fous → Python → prévision → écriture → journal → code retour. Le valider ici, c'est valider la tâche avant de l'installer.

```bat
cd <racine>
deploy\prevoir_jour.bat
echo Code retour : %ERRORLEVEL%
```

Aucun argument n'est nécessaire : le wrapper lit `deploy\.env`. **Ne jamais lui ajouter `--forcer`.**

### À relever

- Code retour : `______`
- Journal produit : `logs\prevoir_jour_________.log`
- Lignes écrites (dernière ligne du journal) : `______`

| Code | Signification | Écriture ? |
|---|---|---|
| **0** | prévisions produites et persistées | oui |
| **1** | refus métier — un produit n'est pas `ok` | **non, aucune** |
| **2** | erreur de configuration | non |
| autre | erreur inattendue | indéterminée |

☐ Code retour = **0**
☐ Le journal mentionne `ecriture : 3 ligne(s) persistee(s)`

---

## I. Vérification SQL des prédictions

Lecture seule, en substituant la date cible relevée en E.

```sql
-- I.1 — les trois lignes attendues
SELECT  produit_id, niveau_agregation, date_plage, plage_horaire_id,
        prediction, statut, message, date_creation, date_derniere_maj
FROM    dbo.monitoring_predictions
WHERE   niveau_agregation = 'jour'
  AND   date_plage = '<DATE_CIBLE>'
ORDER BY produit_id;

-- I.2 — aucun doublon sur la cle metier UX_predictions_maille
SELECT  niveau_agregation, produit_id, date_plage, plage_horaire_id, COUNT(*) AS n
FROM    dbo.monitoring_predictions
WHERE   niveau_agregation = 'jour'
  AND   date_plage = '<DATE_CIBLE>'
GROUP BY niveau_agregation, produit_id, date_plage, plage_horaire_id
HAVING  COUNT(*) > 1;
```

☐ I.1 renvoie **exactement 3 lignes** — produits 7, 28, 33
☐ `date_plage` = date cible, à minuit
☐ `plage_horaire_id`, `heure_debut`, `heure_fin` sont **`NULL`** (la journée entière n'a pas de créneau)
☐ `statut` = `ok` pour les trois
☐ `prediction` est renseignée et **non négative** (une ligne de refus aurait `prediction = NULL` — et `NULL` n'est pas zéro)
☐ I.2 renvoie **0 ligne** — aucun doublon

---

## J. Idempotence

La prévision doit être rejouable sans dommage : c'est ce qui rend une relance après incident sans danger.

**1. Relever l'état actuel** (I.1 ci-dessus) : noter `date_creation` et `date_derniere_maj` des trois lignes.

**2. Relancer à l'identique :**

```bat
cd <racine>
deploy\prevoir_jour.bat
echo Code retour : %ERRORLEVEL%
```

**3. Comparer :**

```sql
SELECT  produit_id, prediction, statut, date_creation, date_derniere_maj
FROM    dbo.monitoring_predictions
WHERE   niveau_agregation = 'jour'
  AND   date_plage = '<DATE_CIBLE>'
ORDER BY produit_id;
```

Attendu — l'écriture se fait par `MERGE ... WITH (HOLDLOCK)` sur la clé `(niveau_agregation, produit_id, date_plage, plage_horaire_id)` :

☐ Toujours **3 lignes**, pas 6
☐ `date_creation` **inchangée** — elle est posée à l'INSERT et jamais réécrite
☐ `date_derniere_maj` **inchangée** — elle n'est réécrite que si la sortie du moteur change réellement ; un rejeu à l'identique ne la touche pas
☐ `prediction` et `statut` identiques
☐ I.2 (contrôle de doublon) renvoie toujours **0 ligne**
☐ Code retour = 0

> Si `date_creation` a changé, la ligne a été recréée et non mise à jour : le `MERGE` ne joue pas son rôle. **Signaler sans corriger.**

---

## K. Planificateur Windows

### Contrôles préalables du XML

Ouvrir `deploy\MyWafacash-PrevisionJour.xml` et vérifier :

☐ `<CalendarTrigger><StartBoundary>` se termine par **`T06:30:00`**
☐ `<ScheduleByDay><DaysInterval>` = **`1`** (quotidien)
☐ `<StartWhenAvailable>` = **`true`** (rattrapage d'une échéance manquée)
☐ `<MultipleInstancesPolicy>` = **`IgnoreNew`** (pas de chevauchement)
☐ `<RestartOnFailure>` : `PT15M`, `Count` 3
☐ `<ExecutionTimeLimit>` = `PT30M`
☐ `<LogonType>` = `S4U` (sans session ouverte, sans mot de passe stocké)

### Trois valeurs à substituer avant import

Ce sont des gabarits, **pas des valeurs réelles** :

| Balise | Gabarit à remplacer par |
|---|---|
| `<Command>` | chemin réel de `deploy\prevoir_jour.bat` |
| `<WorkingDirectory>` | racine du dépôt sur le serveur |
| `<UserId>` | `<DOMAINE\compte>` — le compte de service (ligne 5 de la feuille de relevé) |

☐ Le chemin du dépôt est correct
☐ Le chemin du venv est correct (ou `MYWAFACASH_PYTHON` posé dans `deploy\.env`)
☐ Le dossier des journaux est correct (ou `MYWAFACASH_LOG_DIR` posé)
☐ `deploy\.env` est renseigné et **non versionné**

> **Encodage** : le fichier est en UTF-8 et sa déclaration le dit. Si vous réexportez la tâche depuis la console, elle repassera en UTF-16 — c'est normal, ne pas « corriger » la déclaration à la main sous peine d'un échec d'import sans rapport apparent.

### Installation

**À ne faire qu'après validation de A à J.**

```bat
rem Import
schtasks /Create /XML deploy\MyWafacash-PrevisionJour.xml /TN "MyWafacash - Prevision Jour"

rem Controle de ce qui a ete enregistre
schtasks /Query /TN "MyWafacash - Prevision Jour" /V /FO LIST

rem Declenchement manuel de controle
schtasks /Run /TN "MyWafacash - Prevision Jour"

rem Dernier resultat d'execution (doit valoir 0)
schtasks /Query /TN "MyWafacash - Prevision Jour" /FO LIST /V | findstr /I "Résultat Result"
```

☐ Tâche créée
☐ `schtasks /Query` montre bien 06:30, quotidien, compte de service
☐ Déclenchement manuel : dernier résultat = **0**
☐ Un journal a été produit pour cette exécution

---

## L. Logs

Emplacement : `<racine>\logs\prevoir_jour_AAAA-MM-JJ.log` — un fichier par jour, nommé en date ISO.

Le journal doit permettre de lire, sans ouvrir autre chose :

☐ Date et heure de démarrage
☐ Racine, interpréteur, fichier de configuration utilisé
☐ **`flux`** et **`architecture`**
☐ Serveur et base
☐ Watermark et **jour prévu**
☐ Ligne d'historique dense par produit, dont **`connus`**
☐ Statut des trois prévisions
☐ Nombre de lignes persistées
☐ **`RESULTAT n`** avec le code traduit en clair
☐ Heure de fin

> Aucune rotation automatique n'est en place. Prévoir une purge, par exemple :
> `forfiles /p logs /m prevoir_jour_*.log /d -90 /c "cmd /c del @file"`

---

## M. Diagnostic

| Symptôme | Cause probable | Vérification | Action |
|---|---|---|---|
| `ERREUR [2] MYWAFACASH_BATCH_FLUX n'est pas definie` | `deploy\.env` absent ou non renseigné | étape A | renseigner le flux de production dans `deploy\.env` |
| `ERREUR [2] ... flux de DEMONSTRATION 'demo_p8_6a'` | flux de démo hérité ou recopié | étape A, requête D.2 | mettre le vrai flux — **ne jamais autoriser la démo en production** |
| `ERREUR [2] MYWAFACASH_BATCH_ARCHITECTURE vaut '...'` | architecture incohérente | étape C | poser `temps_reel`, ou lancer le script à la main si l'intention est autre |
| `ERREUR [2] interpreteur introuvable` | venv déplacé ou absent | ligne 7 du relevé | poser `MYWAFACASH_PYTHON` dans `deploy\.env` |
| `aucune journee clôturee (watermark ...)` | worker arrêté, ou flux jamais alimenté | requêtes D.1 et E | redémarrer le worker ; vérifier qu'il écrit sur ce flux |
| `historique_insuffisant` sur un produit | **R6 non satisfait** | étape F | remonter le tableau F — **ne pas utiliser `--forcer`**, ne pas fabriquer de données |
| `ECRITURE ANNULEE` | un produit n'est pas `ok` | journal, bloc « previsions » | l'annulation est **en bloc** ; traiter le produit en échec |
| **Code retour 1** | refus **métier** — aucune écriture | journal | non technique : R6, ou un produit sans historique |
| **Code retour 2** | erreur de **configuration** — rien lu, rien écrit | journal, ligne `ERREUR [2]` | corriger `deploy\.env` puis relancer |
| **Code retour autre** | exception non rattrapée, SQL injoignable | trace complète dans le journal | vérifier connexion, droits, disponibilité SQL |
| Exception `pyodbc` | SQL injoignable ou droits manquants | requête B.1 | vérifier connexion et droits du compte de service |
| **Doublon** dans `monitoring_predictions` | `MERGE` inopérant | requête I.2 | **anomalie** — signaler sans corriger les données |
| **Journal absent** | dossier non créé, ou droits d'écriture manquants | `MYWAFACASH_LOG_DIR` | vérifier les droits du compte de service sur `<racine>\logs` |
| Tâche non lancée à 06:30 | tâche désactivée, compte sans droit d'ouverture de session en tant que tâche | `schtasks /Query /V` | vérifier `Enabled`, le compte et le dernier résultat |
| Tâche « en cours » indéfiniment | SQL ne répond pas | `ExecutionTimeLimit` à `PT30M` | la tâche est arrêtée d'office au bout de 30 min ; diagnostiquer SQL |

---

## Annexe 1 — Requêtes SQL, toutes en lecture seule

Aucune requête de ce document n'écrit. **Aucun INSERT, UPDATE, DELETE ni MERGE ne doit être exécuté manuellement** à aucune étape.

| Réf. | Objet | Étape |
|---|---|---|
| B.1 | serveur, base, compte, droits | B |
| B.2 | existence des trois tables | B |
| D.1 | le flux de production existe-t-il ? | D |
| D.2 | liste de tous les flux (cohérence) | D |
| E | watermark, dernier jour clôturé, date cible, retard | E |
| F | couverture historique et verdict R6 par produit | F |
| I.1 | les trois lignes de prédiction écrites | I, J |
| I.2 | absence de doublon sur la clé métier | I, J |

---

## Annexe 2 — Fiche de résultat à retourner

```
VALIDATION PRODUCTION — PREVISION QUOTIDIENNE (Classe 2)

Date de validation      : ......................
Opérateur               : ......................
Serveur / base          : ...................... / ......................
Flux de production      : ......................
Commit validé           : c40485c

A. Configuration        : ☐ OK  ☐ KO   ....................................
B. Connexion SQL        : ☐ OK  ☐ KO   ....................................
C. Architecture         : ☐ temps_reel  ☐ AUTRE (ARRET)
D. Flux                 : ☐ OK  ☐ KO   ....................................
E. Watermark            : ......................
   Dernier jour clos    : ......................
   Date cible           : ......................

F. R6
   Produit  7 / mm7        connus = ......  seuil  7  ☐ PASS ☐ FAIL
   Produit 28 / mm56       connus = ......  seuil 56  ☐ PASS ☐ FAIL
   Produit 33 / regle_paie connus = ......  seuil 93  ☐ PASS ☐ FAIL

G. Lecture seule        : code retour = ......   statuts : ..................
H. Exécution réelle     : code retour = ......   lignes écrites = ......
   Journal              : logs\prevoir_jour_..........log
I. Vérification SQL     : 3 lignes ☐   doublons 0 ☐   statuts ok ☐
J. Idempotence          : 3 lignes ☐   date_creation inchangée ☐
                          date_derniere_maj inchangée ☐
K. Tâche planifiée      : ☐ importée  ☐ non importée
   Dernier résultat     : ......
L. Journaux             : ☐ conformes

VERDICT : ☐ MISE EN SERVICE VALIDEE
          ☐ VALIDEE SOUS RESERVE : ..................................
          ☐ REFUSEE — motif : ....................................

Observations :
................................................................
................................................................
```

---

## Annexe 3 — Rollback et désactivation

La prévision quotidienne est **isolée** du reste de la chaîne : elle ne modifie ni `batch_temps_reel_etat`, ni le watermark, ni le Worker temps réel, ni les prédictions intrajournalières (disjointes par `niveau_agregation` et `plage_horaire_id`). La désactiver n'a donc **aucun effet** sur le temps réel.

**Suspendre sans désinstaller** — la voie recommandée :

```bat
schtasks /Change /TN "MyWafacash - Prevision Jour" /DISABLE
rem Reactivation
schtasks /Change /TN "MyWafacash - Prevision Jour" /ENABLE
```

**Désinstaller la tâche :**

```bat
schtasks /Delete /TN "MyWafacash - Prevision Jour" /F
```

**Revenir au code antérieur** (si un défaut de version est en cause) :

```bat
git log --oneline -6
rem reference-complete = 8ceb864, FIGEE : ne jamais la modifier
```

**Les lignes déjà écrites.** Elles restent en base : ce sont des prévisions datées, pas un état de traitement. Leur suppression éventuelle est une **décision d'encadrement**, jamais un geste d'exploitation — et elle ne doit pas être faite pendant une validation. Une réexécution les écrase proprement par `MERGE` sans créer de doublon.

**En cas de doute pendant la validation** : suspendre la tâche (`/DISABLE`), remonter la fiche de l'annexe 2, ne rien modifier d'autre.
