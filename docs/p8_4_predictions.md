# P8-4 — Persistance des previsions ML dans `monitoring_predictions`

## 0. Ce que ferme cette etape

P8-3 s'arretait en memoire : l'ordonnanceur rendait des `ResultatPrevision` et un
rapport, sans rien ecrire. P8-4 ferme la chaine jusqu'a SQL.

```
raw_transactions
      v
   batch (P8-2)
      v
monitoring_activite_produits          <-- REEL
      v
  Ordonnanceur (P8-3)
      v
   Predicteur (P5/P6/P7, GELE)
      v
ResultatPrevision
      v
  EcrivainPredictions (P8-4)
      v
monitoring_predictions                <-- PREVISION ML
      v
   Dashboard (hors perimetre)
```

Trois tables, trois roles, jamais melanges :

| Table | Contenu | Etape |
|---|---|---|
| `monitoring_activite_produits` | REEL observe | P8-2 |
| `monitoring_predictions` | PREVISION ML | **P8-4** |
| `monitoring_profils_produits` | PROFIL historique / reference | hors perimetre |

Aucun seuil, aucun profil historique, aucun element de dashboard n'a ete produit
ici.

## 1. Schema final

Fichier : `database/sql/05_create_monitoring_predictions.sql`

| Colonne | Type SQL | Null | Role |
|---|---|---|---|
| `prediction_id` | `bigint IDENTITY` | non | Identifiant **technique**. N'est PAS la cle metier. |
| `date_plage` | `date` | non | Jour de la maille predite, a minuit. |
| `plage_horaire_id` | `smallint` | non | Rang 1-indexe du creneau dans la journee. Convention dictee par `niveau_agregation`. |
| `heure_debut` | `datetime2(0)` | non | Debut exact de la periode predite. |
| `heure_fin` | `datetime2(0)` | non | Fin exacte de la periode predite. |
| `niveau_agregation` | `varchar(10)` | non | `'15min'` ou `'heure'`. Rien d'autre. |
| `produit_id` | `smallint` | non | ID projet (1..46), issu du referentiel. |
| `prediction` | `float` | **oui** | Valeur du moteur, recopiee. `NULL` si refus. |
| `statut` | `varchar(32)` | non | Statut exact de `ResultatPrevision`. |
| `message` | `nvarchar(1000)` | oui | Message du moteur. Obligatoire des qu'il y a refus. |
| `date_creation` | `datetime2(3)` | non | Instant d'ENREGISTREMENT. Jamais reecrit. |
| `date_derniere_maj` | `datetime2(3)` | non | Derniere modification effective de la ligne. |

### Colonnes volontairement absentes

- `pay_id`, `region_id`, `ville_id`, `secteur_id`, `montant_total` : inutiles au ML.
- **Aucune feature** : `lag_1`, `lag_96`, `lag_672`, `rolling_mean96`, `ect_4`, …
  restent calculees en Python au moment du scoring et ne sont jamais persistees.
  Verifie par `test_K_aucune_feature_dans_la_table` (sur la lecture) et
  `test_K_bis_ddl_ne_declare_aucune_feature` (sur le DDL lui-meme).

### Choix de typage a signaler

`prediction` est un `float` (double IEEE-754) et non un `decimal`. Le moteur
produit un double ; un `decimal(18,4)` arrondirait silencieusement la sortie et
falsifierait la comparaison au reel. C'est ce que verrouille le test F.

### Conventions temporelles

Determinees par `niveau_agregation`, **jamais devinees** :

| Maille | Plage | Exemple |
|---|---|---|
| `15min` | 1..96 | slot 33 -> `[08:00, 08:15[` ; slot 1 -> `[00:00, 00:15[` ; slot 96 -> `[23:45, 00:00[` |
| `heure` | 1..24 | slot 9 -> `[08:00, 09:00[` ; slot 1 -> `[00:00, 01:00[` ; slot 24 -> `[23:00, 00:00[` |

La contrainte `CK_predictions_forme_maille` rend structurellement impossible
d'ecrire un slot 1..96 pour la maille `heure`.

La formule est l'inverse exact de `adaptateur_sql._construire_slot_start` et
identique a `batch_agregation._plage_horaire_id`. Cette identite est verifiee
directement par `test_B_bis_slot_coherent_avec_l_adaptateur`, qui fait un
aller-retour sur les 96 creneaux d'une journee : sans elle, la jointure
reel <-> prevision serait decalee d'un creneau sans qu'aucun test de l'ecrivain
seul ne s'en apercoive.

## 2. Invariants portes par SQL, pas seulement par Python

Trois contraintes `CHECK` redisent en base ce que `ResultatPrevision` garantit
en Python. La duplication est volontaire : une ecriture directe en base ne doit
pas pouvoir fabriquer ce que le contrat interdit.

- `CK_predictions_niveau` — `'jour'` et `'hors_perimetre'` sont refuses.
  `hors_perimetre` est un **statut**, pas une maille.
- `CK_predictions_valeur_si_ok` — valeur **si et seulement si** `statut = 'ok'`.
  Une ligne `ok` sans valeur, ou un refus a 0, sont impossibles.
- `CK_predictions_message_si_refus` — un refus muet est refuse.

## 3. Cle d'idempotence

```
(produit_id, niveau_agregation, date_plage, plage_horaire_id)
```

Portee par l'index `UX_predictions_maille` (UNIQUE CLUSTERED), donc **par SQL**
et pas seulement par le code Python.

```
versement propre | 15min | 2026-08-23 | 33   -> une seule ligne possible
retrait          | 15min | 2026-08-23 | 33   -> autre prediction
versement propre | heure | 2026-08-23 | 9    -> autre prediction
```

### Lien avec le `JournalMailles` de P8-3

P8-3 empeche l'ordonnanceur de servir deux fois la meme maille avec la cle
`(niveau, instant_cible)`. P8-4 n'introduit **pas** une seconde logique : la cle
SQL est la **projection produit par produit** de la meme cle.

```
Ordonnanceur           (niveau, instant_cible)
       v
       v   un instant cible + une maille  =>  date_plage + plage_horaire_id
       v   le lot decline les produits    =>  produit_id
       v
monitoring_predictions (produit_id, niveau_agregation, date_plage, plage_horaire_id)
```

Les deux mecanismes sont demontres non contradictoires par
`test_L_bis_rejouer_la_salve_ne_duplique_rien` : la salve est reecrite trois
fois sans creer une ligne, et l'ordonnanceur ne la redeclenche pas.

## 4. Correspondance avec `monitoring_activite_produits`

La structure temporelle est le **calque** de celle du reel, et l'ordre des
colonnes de `UX_predictions_maille` est celui de `UX_monitoring_agregat`. Le
dashboard joint donc sur quatre colonnes, sans reconstruire aucune periode :

```sql
SELECT r.produit_id, r.date_plage, r.plage_horaire_id,
       r.nb_transactions AS reel,
       p.prediction      AS prevision,
       p.statut
FROM       dbo.monitoring_activite_produits AS r
FULL JOIN  dbo.monitoring_predictions       AS p
       ON  p.produit_id        = r.produit_id
       AND p.niveau_agregation = r.niveau_agregation
       AND p.date_plage        = r.date_plage
       AND p.plage_horaire_id  = r.plage_horaire_id;
```

Rendu attendu :

```
08:00   Reel  148   Prevision  153.7
```

`test_L_ter_jointure_reel_prevision` verifie la jointure sur donnees reelles du
pipeline. Il constate au passage un point de lecture important : **la maille
predite est a t+1, donc son reel n'existe pas encore**. La jointure sur le
creneau precedent, elle, retrouve 100 % des lignes. C'est la preuve que la
prevision porte bien sur le futur observable, et non sur du deja-observe.

## 5. Gestion des statuts

### Ecrits, avec `prediction = NULL`

Tout resultat d'une maille cadencee (`15min` / `heure`), quel que soit son
statut :

```
prediction = NULL
statut     = donnees_invalides | historique_insuffisant | features_invalides |
             erreur_prediction | produit_inconnu
message    = <message du moteur, conserve tel quel>
```

Un refus n'est **jamais** supprime silencieusement : savoir qu'une prevision
etait attendue et n'a pas pu etre produite est une information d'exploitation.
La supprimer rendrait le trou indiscernable d'une maille jamais declenchee.

### Non ecrits, et comptes

Un resultat **sans maille cadencee** ne produit aucune ligne :

- les 25 produits hors perimetre (`maille = None`, statut `hors_perimetre`) ;
- les 3 regles gelees de Classe 2 (`maille = 'jour'`).

Les transformer en previsions ML 15min ou heure fabriquerait de la donnee. Le
rejet est **compte et trace** dans `RapportEcriture.ignorees_hors_maille` et
`produits_ignores` : sans ce compteur, « aucune ligne pour ce produit » serait
indiscernable d'un oubli.

### `NULL` n'est pas zero

`prediction = 0.0` est une prevision d'activite nulle, statut `ok`, consommable
telle quelle. `prediction = NULL` est l'ABSENCE de prevision. La distinction est
le coeur du contrat P5-A ; elle est preservee de bout en bout et testee dans les
deux sens (`test_E_ter`, `test_E_quater`).

## 6. Ce que l'ecrivain ne fait pas

`src/data/ecrivain_predictions.py` a une responsabilite unique : traduire
`ResultatPrevision` en ligne SQL. Il ne recalcule aucune feature, ne recalcule
aucune prevision, ne charge aucun modele, ne decide d'aucun routage, et ne
modifie ni statut ni message.

Il n'applique **ni `clip`, ni `max(0, ...)`, ni `fillna(0)`**. Le moteur reste
seul responsable de la validite de sa sortie. `test_F_ter` verifie explicitement
qu'une valeur negative serait ecrite telle quelle : la masquer ici cacherait un
defaut du moteur au lieu de le reveler. La couche de persistance n'est pas un
garde-fou scientifique.

## 7. Ordre des operations

```
Ordonnanceur -> predire_lot() -> list[ResultatPrevision] -> EcrivainPredictions -> SQL
```

La fonction `persister_rapport(rapport_ordonnancement, ecrivain)` recoit le
rapport **deja produit** par l'ordonnanceur : structurellement, le moteur a donc
fini avant toute ecriture. Le trait d'union est place dans l'ecrivain et non
dans l'ordonnanceur, qui par definition ne persiste rien.

## 8. Local et production

La fabrique de connexion est **injectee**, et c'est le seul point de variation :

```python
# Production — SQL Server / pyodbc
EcrivainPredictions()                     # prend database.connexion.connexion

# Local / tests
base = BasePredictionsMemoire()
EcrivainPredictions(fabrique_connexion=base.fabrique_connexion())
```

Le SQL emis est du T-SQL `MERGE ... WITH (HOLDLOCK) ... OUTPUT $action`, celui
de la cible reelle. **Il n'existe aucune branche « mode CSV » ni aucun second
chemin d'execution.**

### Pourquoi une base double et pas sqlite

sqlite ne parse pas le T-SQL de production. Reecrire la requete en dialecte
portable aurait cree exactement ce que P8-4 interdit : un code local different
du code de production. `src/data/base_predictions_double.py` prend l'autre
route — il accepte la requete de production **telle quelle** et rejoue sa
semantique en memoire, avec la meme cle metier, les memes contraintes `CHECK` et
les memes conventions d'horodatage. Ce n'est pas un moteur SQL : toute requete
autre que le `MERGE` et le `SELECT` de l'ecrivain leve, plutot que de renvoyer
un resultat plausible mais faux.

## 9. Horodatages

| | `date_creation` | `date_derniere_maj` |
|---|---|---|
| INSERT | posee | posee |
| UPDATE reel | **inchangee** | reecrite |
| Rejeu a l'identique | inchangee | **inchangee** |

`date_creation` est le moment d'**enregistrement**, pas l'instant predit :

```
date_creation = 08:01:37
heure_debut   = 08:00:00
heure_fin     = 08:15:00
```

se lit : la prevision de 08:00–08:15 a ete enregistree a 08:01:37.

Un rejeu qui reecrit la meme sortie ne touche pas `date_derniere_maj` : sans
cette precaution, l'idempotence serait vraie pour la valeur et fausse pour les
metadonnees, et un rejeu se verrait dans la base. La branche `WHEN MATCHED` du
`MERGE` compare `prediction`, `statut` et `message`, avec des tests `IS NULL`
explicites pour que `NULL = NULL` compte comme « inchange » — sinon tout refus
serait reecrit a chaque passage du batch.

## 10. Tests et resultats

`tests/test_ecrivain_predictions_p8_4.py` — **33 tests, 33 verts**.

| Exigence | Tests | Objet |
|---|---|---|
| A. INSERT nominal | `test_A` | `ok` + valeur finie -> une ligne |
| B. Structure temporelle | `test_B`, `test_B_bis` | slot 33 -> 08:00–08:15 ; aller-retour avec l'adaptateur sur 96 creneaux |
| C. Produits | `test_C`, `test_C_bis` | deux produits -> deux lignes ; la maille fait partie de la cle |
| D. Idempotence | `test_D`, `test_D_bis`, `test_D_ter` | 5 ecritures -> 1 ligne ; cle conforme ; unicite portee par la base |
| E. Statut non-OK | `test_E`, `test_E_bis`, `test_E_bis_2`, `test_E_ter`, `test_E_quater` | `NULL` + message conserve ; lot mixte ; 0.0 ≠ absence |
| F. Valeur exacte | `test_F`, `test_F_bis`, `test_F_ter` | egalite au `repr` pres ; aucune transformation ; negatif non corrige |
| G. `date_creation` | `test_G` | instant d'insertion, pas `heure_debut` |
| H. `date_derniere_maj` | `test_H`, `test_H_bis` | avance a l'UPDATE, jamais au rejeu |
| I. 15min / heure | `test_I`, `test_I_bis` | slot 9 ≠ 33 ; bornes 1/96 et 1/24 |
| J. Hors perimetre | `test_J`, `test_J_bis`, `test_J_ter` | aucune ligne ; `jour` non transforme ; `hors_perimetre` interdit comme maille |
| K. Features | `test_K`, `test_K_bis` | aucune feature en lecture ni dans le DDL |
| L. Bout en bout | `test_L`, `test_L_bis`, `test_L_ter` | chaine complete aux deux mailles ; idempotence croisee P8-3/P8-4 ; jointure dashboard |

Le test L traverse reellement la chaine sur une fixture de 60 jours (au-dela des
28 jours observables exiges par P5-D), aux deux mailles simultanement, sans
raccourci : historique -> features -> LightGBM -> `ResultatPrevision` -> SQL.

### Deux defauts trouves et corrigés pendant l'implementation

Ils meritent d'etre signales parce qu'ils etaient tous deux **silencieux** :

1. **Promotion de dtype `None` -> `NaN`.** Un lot melangeant des `ok` et des
   refus faisait promouvoir la colonne `prediction` en `float64` par pandas, et
   le `None` d'un refus y devenait `NaN`. `NaN` n'est pas `None` : il aurait ete
   ecrit comme une **valeur sur une ligne de refus**, violant l'invariant
   central du contrat. Le piege se presentait dans les **deux sens** (ecriture
   et lecture) et un `astype(object)` apres coup ne repare rien — le `None` est
   deja perdu. Les colonnes sont donc construites colonne par colonne en dtype
   `object`, avec une seconde barriere `pd.isna` a la construction des
   parametres. C'est la contrainte `CK_predictions_valeur_si_ok`, rejouee par la
   base double, qui a fait surface le defaut : sans elle il serait passe.
   Regression pinnee par `test_E_bis_2`.

2. **`OUTPUT $action` sur une ligne inchangee.** La base double rendait une
   ligne `[None]` la ou un `MERGE` reel n'emet **aucune** ligne quand aucune
   branche ne se declenche. Un rejeu a l'identique etait alors compte comme une
   mise a jour. Le defaut etait dans le double, pas dans l'ecrivain — mais il
   aurait rendu le test D menteur dans l'autre sens.

## 11. Non-regression

Suite complete `pytest tests/ -m "not lent"` executee apres P8-4.

- **Aucun artefact modifie** : aucun fichier de `models/` n'est touche par P8-4.
- **Aucune feature scientifique changee** : `src/features/` et
  `src/inference/predictor.py` ne sont pas modifies.
- **Aucun modele reentraine.**
- **Moteur ML intact** : les fichiers geles listes en preambule de P8-4 sont
  inchanges. Les seuls fichiers crees sont
  `database/sql/05_create_monitoring_predictions.sql`,
  `src/data/ecrivain_predictions.py`, `src/data/base_predictions_double.py` et
  le fichier de tests.
- **Reference P5-G** : `versement propre` @ `2026-05-01 10:15` ->
  `10.705375321004464`, a egalite stricte. Elle est verifiee par
  `tests/test_inference_fraicheur_p6c.py` et
  `tests/test_inference_p7_1_features_fermees.py`, qui font partie de la suite
  executee. La meme constante sert de valeur temoin au test F de P8-4 : elle a
  15 chiffres significatifs, donc tout arrondi de stockage se verrait.

## 12. Points laisses ouverts

- **`monitoring_predictions` n'est pas creee automatiquement.** Le DDL est
  fourni mais son execution suit la meme procedure manuelle que les tables
  01–04, sur laquelle P8-4 ne se prononce pas.
- **Pas de purge / retention.** Aucune consigne n'a ete donnee sur la duree de
  conservation des previsions. La table croit indefiniment ; le point est
  documente plutot qu'arbitre.
- **`produit_inconnu` reste theorique.** Ce statut existe dans l'ensemble ferme
  mais l'ordonnanceur construit ses demandes depuis le registre : il ne peut pas
  le produire aujourd'hui. La ligne serait ecrite avec `prediction = NULL` si le
  cas survenait.

## 13. Perimetre — ce qui n'a pas ete fait

Conformement a la consigne d'arret :

- pas de dashboard ;
- pas de `monitoring_profils_produits` ;
- pas de seuils jaune/orange/rouge ;
- pas de profils historiques ;
- pas de P8-5.
