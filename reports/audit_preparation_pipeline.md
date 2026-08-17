# Audit de préparation au pipeline de production

**Date de l'audit :** 2026-08-17
**Périmètre :** vérification de la disponibilité et de l'exploitabilité des artefacts
nécessaires à l'implémentation du pipeline
`BASE DE DONNÉES → PIPELINE FORECASTING → MODÈLES/RÈGLES → PRÉVISIONS → DASHBOARD`.

**Nature de l'audit :** lecture, chargement et tests techniques non destructifs
uniquement. Aucun entraînement, aucun réentraînement, aucune modification de modèle,
d'hyperparamètre, de feature, de configuration ou de rapport. Le test scellé
(≥ 2026-05-18) n'a pas été ouvert : tous les tests de prédiction de cet audit ont été
faits sur des lignes strictement antérieures au 2026-05-18.

---

## 1. Verdict global

> ## 🟠 GO AVEC RÉSERVES

Les deux artefacts modèles sont **présents, lisibles, chargeables, cohérents avec
leurs métadonnées et capables de produire une prédiction**. Le feature engineering
est reproductible et **sûr temporellement**. Le catalogue des 46 produits est
complet et exact.

Le pipeline **peut commencer**. Aucun élément critique n'est absent au point
d'interdire le démarrage. Deux réserves doivent toutefois être verrouillées **avant
la mise en service réelle** (et non avant le début du développement) :

1. **Le référentiel calendaire expire à court terme** — Ramadan n'est défini que
   jusqu'au 2026-03-19, les fériés religieux jusqu'au 2026-08-26 (soit 9 jours après
   la date de cet audit). Toute prévision au-delà de ces bornes produira des
   variables calendaires **fausses mais silencieuses**. C'est la réserve la plus
   sérieuse de cet audit.
2. **Le routage produit n'existe sous forme exploitable que partiellement** — le
   catalogue complet existe et est exact, mais la colonne de stratégie est en prose
   libre, non en codes machine, et aucun comportement n'est défini pour un produit
   inconnu.

Ces deux points sont des éléments **à créer**, pas des erreurs à corriger : rien de
ce qui existe n'est faux.

---

## 2. Artefacts modèles

### Vérification physique

| Contrôle | `models/final_15min.txt` | `models/final_heure.txt` |
|---|---|---|
| Fichier présent | ✅ | ✅ |
| Fichier non vide | ✅ 7 846 736 o | ✅ 2 099 312 o |
| Fichier lisible | ✅ | ✅ |
| Chargeable par LightGBM (4.7.0) | ✅ `lgb.Booster(model_file=…)` | ✅ |
| Nombre d'arbres | ✅ 1100 = métadonnées 1100 | ✅ 300 = métadonnées 300 |
| Nombre de features | ✅ 47 = métadonnées 47 | ✅ 43 = métadonnées 43 |
| Noms des features accessibles | ✅ `booster.feature_name()` | ✅ |
| Ordre des features récupérable | ✅ identique à `metadonnees["features"]` | ✅ identique |
| Objectif embarqué | ✅ `poisson` | ✅ `poisson` |
| Prédiction de test réussie | ✅ 200 lignes hors test | ✅ 200 lignes hors test |

`booster.feature_name() == metadonnees["features"]` est vrai **dans l'ordre** pour
les deux modèles. L'ordre des colonnes au service est donc entièrement déterminé par
un fichier JSON versionné — il n'a pas à être redécouvert.

### Intégrité du gel

Le condensat SHA-256 du modèle horaire est enregistré dans ses métadonnées avec la
consigne « doit être identique après l'évaluation finale ». **Il l'est :**

```
attendu (métadonnées, avant ouverture du test) : a509187c18af12e3be8241670dd83558b6f40fb5381bbc0889be685f1a396716
recalculé (2026-08-17)                          : a509187c18af12e3…
```

Le scellé du modèle C a donc tenu à travers l'évaluation finale. C'est une preuve
directe que le modèle livré est bien celui qui a été évalué.

**Observation (non bloquante) :** les métadonnées du modèle 15 min ne comportent
**pas** de bloc `artefact` avec SHA-256, contrairement à celles du modèle horaire.
Son condensat actuel est `0f464c8e45fc419b…`, mais il n'existe aucune valeur de
référence antérieure à l'ouverture du test à laquelle le comparer. L'intégrité du
modèle A ne peut donc pas être **prouvée** par condensat, seulement constatée. Ceci
recoupe l'observation O-1 de `reports/audit_final_freeze.md` sur la traçabilité de A.

### Réponse à la question des formats

**Les fichiers `.txt` sont suffisants comme artefacts modèles. Aucune conversion
(`.pkl`, `.joblib`, `.keras`) n'est nécessaire ni recommandée.** Le format texte natif
LightGBM (`save_model`) est autoportant : il embarque la structure des arbres, les
noms de features, l'objectif, **et la table de correspondance des catégories**
(`pandas_categorical`). Il présente sur le pickle trois avantages décisifs en
production : il est lisible par un humain, il est diffable, et il ne dépend pas de la
version de Python ni du pickle protocol. Un `.pkl` réintroduirait une fragilité que
le `.txt` n'a pas. **Aucune nécessité technique de conversion n'a été identifiée.**

---

## 3. Métadonnées disponibles

Deux fichiers JSON existent et sont **directement exploitables par du code** (ce ne
sont pas des rapports Markdown) :

- `models/final_15min_metadonnees.json` (3 099 o)
- `models/final_heure_metadonnees.json` (3 359 o)

| Information demandée | 15 min | Heure |
|---|---|---|
| Nom du modèle | 🟠 implicite (nom de fichier) | ✅ `"modele": "C"` |
| Maille | ✅ `"15min"` | ✅ `"heure"` |
| Objectif | ✅ `poisson` + `metric: l1` | ✅ `poisson` + `metric: l1` |
| Liste des features | ✅ 47 | ✅ 43 |
| Ordre des features | ✅ (ordre du tableau JSON) | ✅ |
| Features catégorielles | ✅ `produit`, `regime_tarifaire` | ✅ idem |
| Produits servis | ✅ 13 nommés | ✅ 5 nommés |
| Paramètres de service | ✅ hyperparamètres complets | ✅ |
| Période d'entraînement | ✅ 2025-01-15 → 2026-05-17 (486 j) | ✅ 2025-01-08 → 2026-05-17 (495 j) |
| Version | 🟠 pas de champ `version` ; `date_entrainement` en tient lieu | 🟠 idem |
| Seed | ✅ 42 | ✅ 42 |
| Chemin de l'artefact | 🔴 absent | ✅ `artefact.chemin` + SHA-256 |
| Garde-fou test scellé | ✅ `test_ouvert: false` | ✅ `TEST SCELLE NON OUVERT` |

**Conclusion :** les métadonnées sont **riches et suffisantes pour le service**. Elles
couvrent tout ce dont le pipeline a besoin pour charger un modèle et construire la
matrice d'entrée dans le bon ordre. Les seules absences (`version` explicite, bloc
`artefact` côté 15 min) sont des manques de traçabilité, pas de fonctionnalité.

**Asymétrie à noter :** les deux fichiers n'ont pas le même schéma. Le modèle horaire
a `modele` et `artefact`, le 15 min ne les a pas. Un pipeline qui lit les deux
fichiers avec le même code doit traiter ces clés comme optionnelles, sous peine de
`KeyError` sur le modèle A.

---

## 4. Features et reproductibilité

### Source des features

Les 47 (resp. 43) features se répartissent en quatre familles, toutes construites par
`src/features/` à partir du panel agrégé, sous le pilotage de `config/config.yaml` :

| Famille | Module | Nb (15 min) | Nb (heure) |
|---|---|---|---|
| Temporelles cycliques / position dans le mois | `temporal_features.py` | 13 | 13 |
| Calendaires (Ramadan, Aïds, fériés) | `calendar_features.py` | 16 | 16 |
| Régime tarifaire | `calendar_features.py` | 2 | 2 |
| Décalages et fenêtres glissantes | `lag_rolling_features.py` | 16 | 12 |

### Classement par reproductibilité

**🟢 Reproductible en production — sans aucune dépendance externe (13 features)**

`creneau`, `creneau_sin`, `creneau_cos`, `jour_semaine`, `jour_semaine_sin`,
`jour_semaine_cos`, `est_weekend`, `est_dimanche`, `jour_du_mois`,
`jours_depuis_debut_mois`, `jours_avant_fin_mois`, `mois`

Ce sont des **fonctions pures de l'horodatage**. Elles ne dépendent ni des données ni
d'un référentiel. Elles sont calculables pour n'importe quelle date future.

Point de vigilance déjà traité : l'encodage cyclique utilise des origines **déclarées**
(`ORIGINE_CRENEAU = {"15min": 1, "heure": 0}`, `ORIGINE_JOUR_SEMAINE = 0`) et non
`valeurs.min()`. C'est essentiel au service : avec l'ancienne implémentation, scorer un
seul créneau donnait à 18 h 00 l'encodage de minuit. Le correctif est en place et
verrouillé par `tests/test_encodage_cyclique.py`. **Le service ligne à ligne est donc
sûr** — c'est précisément le mode d'usage du pipeline.

**🟢 Reproductible — dépend de l'historique de la cible, disponible en base (16 / 12 features)**

15 min : `lag_1`, `lag_2`, `lag_3`, `lag_4`, `lag_96`, `lag_672`, `lag_1344`,
`moy_4`, `ect_4`, `moy_24`, `ect_24`, `moy_96`, `ect_96`, `moy_672`, `ect_672`,
`moy_meme_creneau_7j`, `moy_meme_creneau_28j`

Heure : `lag_1`, `lag_24`, `lag_168`, `moy_3`, `ect_3`, `moy_12`, `ect_12`,
`moy_24`, `ect_24`, `moy_168`, `ect_168`, `moy_meme_creneau_7j`, `moy_meme_creneau_28j`

Calculables dès lors que la base fournit la profondeur d'historique de la §9.

**🟠 Reproductible mais nécessite un référentiel externe à maintenir (16 features)**

`est_ramadan`, `jour_de_ramadan`, `part_de_ramadan`, `derniere_semaine_ramadan`,
`est_aid_fitr`, `distance_aid_fitr`, `est_aid_adha`, `distance_aid_adha`,
`ferie_effet_fort`, `ferie_effet_modere`, `ferie_effet_nul`, `est_ferie`,
`est_veille_ferie`, `est_lendemain_ferie`, `est_veille_pont`

Dépendent de `data/calendar/feries_civils.csv` et `feries_religieux.csv`.
**C'est ici que se situe la réserve principale — voir §10.**

**🟠 Reproductible mais nécessite un référentiel métier (2 features)**

`regime_tarifaire`, `jours_depuis_bascule` — dépendent de
`data/referentiel/tarification.csv`.

Ce fichier est en meilleure posture que le calendrier : les régimes en cours ont un
`date_fin` **vide**, donc ouvert. Le régime courant se prolonge indéfiniment et reste
correct sans maintenance. Une intervention n'est nécessaire **que si l'entreprise
change à nouveau sa tarification** — événement métier qui sera connu à l'avance.
Les 3 valeurs admises (`frais_normaux`, `frais_nuls`, `sans_objet`) sont stables et
les 41 produits hors référentiel reçoivent `sans_objet`, ce qui est le comportement
correct par défaut.

**🔴 Impossible à reproduire : aucune.**

Aucune feature des deux modèles n'est irreproductible en production.

### Test de reproductibilité effectif

Le chemin complet a été exercé sur des données **hors test** :

```
données historiques → features (47/43 colonnes, ordre des métadonnées)
                    → Booster.predict() → prévisions
```

| Modèle | Lignes | Résultat |
|---|---|---|
| 15 min | 200 (dates < 2026-05-18) | ✅ min 0,004 — max 3,112 — moyenne 0,61 |
| Heure | 200 (dates < 2026-05-18) | ✅ min 0,019 — max 4,703 — moyenne 1,66 |

Prévisions strictement positives, d'ordre de grandeur plausible pour des comptages à
ces mailles. Aucune valeur aberrante, aucun `NaN`.

### Vérification du risque d'encodage catégoriel

Un modèle LightGBM entraîné sur des colonnes `category` peut, en principe, produire
des prédictions silencieusement fausses si le service ne présente pas les catégories
dans le même ordre qu'à l'entraînement. Ce risque a été **testé explicitement** car
il est silencieux par nature.

Le parquet complet porte **42 catégories** de produit, alors que le modèle A n'a été
entraîné que sur **13**. Deux constructions de la matrice ont été comparées sur un
échantillon **stratifié couvrant les 13 produits** (400 lignes chacun, hors test) :

- **A** — catégories reconstruites explicitement depuis `metadonnees["produits"]` (13) ;
- **B** — catégories héritées du parquet, non filtrées (42).

```
écart maximum : 0.0
écart moyen   : 0.0
divergence relative : 0,00 %
```

**Les prédictions sont bit à bit identiques.** LightGBM résout les catégories par la
table de chaînes `pandas_categorical` embarquée dans le `.txt`, et non par les codes
positionnels du `DataFrame`. Le pipeline **ne peut pas** corrompre silencieusement les
prédictions en fournissant un jeu de catégories différent. C'est le principal risque
de service sur ce type de modèle, et il est **écarté par construction du format**.

Les noms de produits ont par ailleurs été vérifiés comme **strictement identiques**
entre métadonnées et catalogue (13/13 pour A, 5/5 pour C), accents compris. La
jointure de routage sur le nom de produit est donc fiable.

---

## 5. Sécurité temporelle / absence de fuite

**Confirmation : la logique de feature engineering actuelle respecte les trois règles
demandées — pas de futur, pas de cible courante, pas de donnée du créneau à prédire.**

### Décalages

`ajouter_decalages` applique `groupby("produit").shift(d)` pour tout `d ≥ 1`. L'horizon
étant t+1, `y[t]` est connu au moment de prévoir `y[t+1]` : tout décalage `≥ 1` est
légitime. Aucun décalage négatif n'est configuré (`lags_slots` ne contient que des
entiers positifs). **🟢 Sûr.**

### Fenêtres glissantes

`ajouter_fenetres_glissantes` applique `shift(1)` **avant** `rolling` :

```python
decale = resultat.groupby("produit", observed=True)[colonne].shift(1)
par_produit = decale.groupby(resultat["produit"], observed=True)
… par_produit.rolling(fenetre, …).mean()
```

La période courante n'entre jamais dans sa propre fenêtre. **🟢 Sûr.**

### Fenêtres « même créneau »

`ajouter_fenetres_meme_creneau` regroupe par `(produit, creneau)` puis applique
`shift(1)` avant `rolling`. Le créneau à prédire n'entre pas dans sa propre moyenne.
**🟢 Sûr.**

### Garde-fous structurels

Trois protections méritent d'être signalées comme des atouts pour la production :

1. **`groupby("produit")` systématique avant tout `shift`** — sans lui, les dernières
   périodes du produit A fuiraient dans les premières du produit B. Erreur silencieuse
   classique sur ce type de panel, ici évitée partout.
2. **`verifier_tri()` est appelée en tête de chacune des trois fonctions** et lève une
   `ValueError` si le panel n'est pas trié par `(produit, _horodatage)`. Le tri est
   **vérifié, jamais supposé** — un `shift` sur panel mal trié décale des valeurs sans
   rapport et ne lève aucune erreur.
3. **Ordre des opérations dans `construire()`** — le masque des périodes suspectes
   (étape 2) et la troncature de cycle de vie (étape 3) sont appliqués **avant** les
   décalages (étape 6), pour ne pas calculer de variables sur des périodes où le
   produit n'existait pas.

### Réserve : les fenêtres se contentent d'un historique partiel

Un point de vigilance pour la production, **qui n'est pas une fuite** mais une
dégradation silencieuse.

Les fenêtres glissantes utilisent `min_periods=max(2, fenetre // 4)` (et
`max(2, fenetre // 2)` pour les « même créneau »). Conséquence : `moy_672` **renvoie
une valeur dès 168 observations** au lieu de 672. Elle ne vaut `NaN` que si moins de
2 points sont disponibles.

Vérification sur les données réelles : sur les 1 400 premières lignes d'un produit,
**zéro `NaN`** parmi `lag_1`, `lag_96`, `lag_672`, `lag_1344`, `moy_4`, `moy_672`,
`ect_672`, `moy_meme_creneau_7j`, `moy_meme_creneau_28j`.

À l'entraînement ce n'est pas un problème : `_retirer_montee_en_charge` supprime les
lignes dont le décalage le plus long est indéfini (**les lignes se suppriment, elles ne
se comblent jamais par zéro**). Le parquet livré ne commence donc pas au premier point
de la série.

**En production, ce filet n'existe pas.** Si la base fournit un historique trop court,
les features seront **calculées quand même**, sur une fenêtre partielle, sans `NaN` et
sans erreur — et le modèle produira une prévision d'apparence normale mais dégradée.

Nuance supplémentaire : le critère de `_retirer_montee_en_charge` porte sur le
**décalage** le plus long (`lag_1344`, soit 1 344 créneaux), alors que
`moy_meme_creneau_28j` requiert 2 688 créneaux. Même dans le jeu d'entraînement, cette
feature peut donc être calculée sur une fenêtre incomplète pour les lignes les plus
précoces.

**Conséquence pour le pipeline :** la profondeur d'historique de la §9 doit être
**imposée et contrôlée explicitement en amont**. Elle ne se signalera pas d'elle-même.

Conformément à la consigne, **aucune fonction n'a été modifiée.**

---

## 6. Routage des 46 produits

### Existe-t-il un catalogue exploitable ?

**Oui, partiellement.** Deux fichiers ont été trouvés ; un seul reflète l'architecture
finale.

#### ✅ `data/processed/synthese_finale_46_produits.csv` — le bon candidat

46 lignes, 46 produits uniques, 18 colonnes dont `produit`, `classe`, `statut`,
`maille`, `strategie`, `objectif`, `verdict`, `source`.

Le contenu correspond **exactement** à l'architecture cible :

| Classe | Sous-groupe | Attendu | Constaté | ✓ |
|---|---|---:|---:|:-:|
| Classe 1 | A — LightGBM 15 min | 13 | 13 | ✅ |
| Classe 1 | C — LightGBM horaire | 5 | 5 | ✅ |
| Classe 1 | B — règle `zero_marque` | 2 | 2 | ✅ |
| Classe 2 | règle paie / MM7 / MM56 | 3 | 3 | ✅ |
| Classe 3 | hors périmètre (dont groupe G) | 23 | 23 | ✅ |
| **Total** | | **46** | **46** | ✅ |

Les 13 produits de A et les 5 de C sont **nominativement identiques** à
`metadonnees["produits"]` des modèles correspondants. Le routage par nom de produit
est donc jointable de façon fiable.

#### ⚠️ `data/processed/decision_produits.csv` — ne pas utiliser pour le routage

46 lignes également, avec des colonnes `maille_prevision` et `regime_previsibilite`
qui **ressemblent** à du routage. C'est un **piège** : ce fichier est un diagnostic
issu d'une étape d'EDA antérieure, et il **contredit l'architecture finale** :

| Produit | `decision_produits.csv` | Architecture finale |
|---|---|---|
| Paiement Commerçant emission | `previsible_journalier` | **`zero_marque`** (Classe 1/B) |
| Paiement commerçant réception | `previsible_journalier` | **`zero_marque`** (Classe 1/B) |
| Retour Cash Express | `non_previsible` | **MM56 glissante** (Classe 2) |
| Annulation cash express | `previsible_journalier` | **MM7** (Classe 2) |
| Virement reçu | `batch_a_exclure` | **règle paie** (Classe 2) |

Un pipeline qui routerait sur ce fichier appliquerait de mauvaises stratégies à
au moins 5 produits. **À signaler explicitement à l'équipe d'intégration.**

### Pourquoi ce n'est pas encore suffisant

Le catalogue est **complet et exact**, mais il n'est pas **directement consommable**
par du code, pour trois raisons :

1. **La colonne `strategie` est de la prose libre**, destinée à un lecteur humain :

   > `LightGBM (modèle A, 1100 arbres, graine 42)`
   > `zero_marque (prévision 0 + mention « produit inactif depuis le 2025-10-20 »)`
   > `heure (restitution 15 min possible par clé uniforme ÷4)`
   > `Aucune prévision fiable ; si une valeur est exigée : LGBM 15 min sur fenêtre récente, explicitement marqué non fiable`

   Router là-dessus obligerait à faire du *parsing* de phrases françaises accentuées —
   exactement le genre de fragilité qu'un pipeline doit éviter. Il manque des colonnes
   à **valeurs contrôlées** du type `strategie_code ∈ {lgbm_15min, lgbm_heure,
   zero_marque, regle_paie, mm7, mm56, aucune}` et `artefact_modele`.

2. **La colonne `maille` mélange la maille et un commentaire** :
   `heure (restitution 15 min possible par clé uniforme ÷4)`, `jour (déclarée) — 15 min
   non atteignable`. La maille de service n'est pas isolable sans nettoyage.

3. **Le fichier est un livrable de reporting**, produit par
   `src/evaluation/synthese_finale.py` où les Classes 2 et 3 sont **codées en dur dans
   le code Python** (`classe=…`, `strategie=…` littéraux, lignes 50-240). C'est
   précisément la situation que vous souhaitez éviter : la vérité de l'architecture
   vit dans un module de rapport, pas dans une configuration.

**`config/config.yaml` ne contient aucune section de routage** — recherche de
`zero_marque`, `classe_1`, `routage`, `catalogue`, `MM7`, `MM56`, `regle_paie` :
**zéro occurrence** dans les 35 341 octets du fichier.

### Verdict §6

🟠 **L'information existe, est complète et est exacte, mais sa forme actuelle n'est pas
un registre de routage.** L'élément à créer est un fichier de correspondance
`produit → (classe, stratégie codée, maille, artefact)` en valeurs contrôlées. C'est un
travail de **transcription**, pas de décision : toutes les décisions sont déjà prises
et tracées. Aucune décision d'architecture n'a été prise dans cet audit.

---

## 7. Règles Classe 2

Les trois règles sont **implémentées, importables et testables**. Elles ne vivent pas
seulement dans des rapports Markdown : ce sont des fonctions Python exécutables.

```
src/models/validate_subgroup_B.py          → jours_de_paie, regle_paie_mensuelle,
                                              regle_moyenne_mobile, FENETRE_MM = 7,
                                              N_EVENEMENTS_VOLUME = 3
src/models/validate_retour_cash_express.py → mm56_glissante, mm56_constante_du_pli,
                                              FENETRE_MM = 56, MM56_CONVENTION_GELEE
```

Les deux modules ont été **importés avec succès** pendant l'audit.

### Virement reçu — règle paie mensuelle

| Élément requis | Disponible ? | Détail |
|---|:-:|---|
| Définition du jour de paie | ✅ | `jours_de_paie()` — dérivée du **seul calendrier** |
| Convention du dernier jour ouvré | ✅ | dernier jour ouvré du **mois calendaire complet** |
| Convention de report | ✅ | si vendredi → lundi ouvré suivant (`dayofweek == 4`, `+3 j`, puis saut des fériés/week-ends) |
| Données nécessaires | ✅ | série journalière + ensemble des fériés chômés |
| Historique nécessaire | ✅ | 56 j (niveau courant) et 3 derniers événements de paie |
| Médiane des derniers volumes | ✅ | `rolling(3).median()` sur les événements passés |
| Traitement des jours ordinaires | ✅ | moyenne 56 j de la série **privée de ses jours de paie** |

Deux qualités importantes pour la production :

- la règle est **entièrement déterminée par le calendrier** et ne consomme aucune
  observation de la cible pour dater l'événement : elle est donc calculable à
  n'importe quelle date future, ce qui la distingue d'une détection de pic *a
  posteriori* ;
- le passé est strict : `serie.shift(1)` est appliqué **avant** l'extraction des
  événements, et l'exclusion des jours de paie du niveau courant évite qu'un batch de
  ~94 000 reste 7 jours dans la fenêtre et gonfle toutes les prévisions suivantes.

**🟠 Réserve métier confirmée — la convention du vendredi.** Conformément à la
consigne, **elle n'a pas été modifiée**. L'audit signale simplement son statut réel,
et relève une **incohérence de documentation** à faire trancher :

- le *docstring* de `jours_de_paie()` (lignes 147-149) affirme :
  > « Le report du vendredi repose sur **5 cas observés sur 5**. »
- `reports/evaluation_finale_classe2.md:111` indique :
  > « vendredi (vérifiée seulement **6 fois sur 9** en développement) »
- et le test final a montré que **le report n'a pas eu lieu** : la règle attendait
  l'événement le lundi 2026-06-01 (report du vendredi 2026-05-29), il a eu lieu
  ailleurs — d'où l'écart de −69 pp sur le seul cas testé.

Le code est donc **plus affirmatif que les preuves**. La règle reste en place et
documentée, mais cette convention est une **dépendance métier à confirmer par
l'encadrant**, et le commentaire du code devrait être aligné sur 6/9. C'est une
réserve de fiabilité, non un blocage : elle n'affecte qu'un jour par mois sur un seul
produit.

### Annulation cash express — MM7

| Élément | Vérifié |
|---|---|
| Fenêtre | ✅ `FENETRE_MM = 7` |
| `shift(1)` avant `rolling` | ✅ vérifié par `audit_final_classe2.py` sur le source |
| `min_periods` | ✅ `= fenetre` (exige la fenêtre complète) |
| Historique nécessaire | ✅ **8 jours** (7 + 1 pour le `shift`) |

### Retour Cash Express — MM56 glissante

| Élément | Vérifié |
|---|---|
| Fenêtre | ✅ `FENETRE_MM = 56` |
| Convention gelée | ✅ `MM56_CONVENTION_GELEE is mm56_glissante` — pointe bien sur la **glissante** |
| `shift(1)` avant `rolling` | ✅ vérifié sur le source |
| `min_periods` | ✅ `= fenetre` |
| Historique nécessaire | ✅ **57 jours** (56 + 1) |

Deux garanties d'audit déjà en place et utiles à conserver en production :

- `mm56_constante_du_pli` (l'autre convention homonyme) est **conservée mais explicitement
  non retenue** comme convention gelée. Le piège des « deux conventions portant le nom
  MM56 » est désarmé par l'assertion d'alias.
- `MM7` et `MM56` partagent la **même forme de définition**, et l'égalité fonctionnelle
  est vérifiée : `regle_moyenne_mobile(serie, 7)` est **bit à bit identique** à
  `mm56_glissante(serie, 7)`. Les deux règles sont donc un seul mécanisme paramétré —
  ce qui simplifie l'implémentation du pipeline : une seule fonction de moyenne mobile
  à porter, avec `k ∈ {7, 56}`.

### Réserve de packaging

🟠 Les trois règles sont dans des modules nommés `validate_*`, dont la vocation est la
**validation d'étude**, pas le service. Elles sont importables telles quelles, mais un
pipeline de production les importerait depuis des scripts d'expérimentation. Aucun
module de service (`predire`, `inference`, `serve`) n'existe : `src/api/main.py` est un
**squelette de 13 lignes entièrement commenté**, sans aucun code exécutable.

Ceci n'interdit pas de démarrer — le code de référence existe et est correct — mais le
portage vers un module de service est un travail à prévoir explicitement.

---

## 8. Produits hors périmètre

### Classe 1 / B — `zero_marque` (2 produits)

`Paiement Commerçant emission` et `Paiement commerçant réception` (série identique).
Stratégie documentée : **prévision 0 accompagnée de la mention « produit inactif
depuis le 2025-10-20 »**.

Le point important est que la prévision zéro doit être **marquée**, pas nue. Le
catalogue porte bien cette exigence dans sa colonne `strategie`, mais en prose. Le
pipeline doit exposer un **indicateur de statut** à côté de la valeur, sinon le
dashboard affichera un 0 indiscernable d'un vrai zéro d'activité. C'est tout le sens du
suffixe `_marque`.

### Classe 3 — 23 produits

Les stratégies sont hétérogènes et **toutes documentées**, mais aucune n'est du ML :

- `Aucune — ne pas modéliser` ;
- `Statistique de dimensionnement (taux moyen + loi de Poisson), jamais de prévision journalière datée` ;
- `Service par défaut à zéro, avec réexamen` ;
- `Aucune — information métier manquante (date d'échéance)` (Prélèvement CNSS, maille `aucune`) ;
- `Gestion non-ML : statistique de dimensionnement, aucune prévision datée` (groupe G, 13 produits) ;
- `Aucune prévision fiable ; si une valeur est exigée : LGBM 15 min sur fenêtre récente, explicitement marqué non fiable` (Extourne).

Deux cas demandent une attention particulière du pipeline :

- **Extourne** — une valeur *peut* être produite, mais uniquement si elle est
  **explicitement marquée non fiable**. Le pipeline doit donc porter un drapeau de
  fiabilité, sinon cette exception documentée devient un mensonge silencieux.
- **Prélèvement CNSS** — maille `aucune`. Le pipeline doit accepter qu'un produit du
  catalogue n'ait **aucune sortie**, sans considérer cela comme une erreur.

### 🔴 Produit inconnu — aucun comportement défini

**C'est le point le plus important de cette section, et il rejoint exactement la
crainte formulée dans la demande.**

Aucun mécanisme n'a été trouvé pour traiter un produit **absent du catalogue** :

- pas de branche `else` de routage (le routage n'existe pas encore) ;
- pas de valeur par défaut documentée ;
- pas de journalisation d'alerte prévue.

Or les deux modèles ML ont un comportement **dangereusement silencieux** face à un
produit inconnu. LightGBM traite une catégorie non vue à l'entraînement comme une
valeur manquante et **produit tout de même une prédiction numérique plausible**, sans
avertissement, sans exception. Un nouveau produit apparaissant dans la base
entreprise recevrait donc une prévision d'apparence normale, en réalité dépourvue de
tout fondement.

Le risque est identique et symétrique côté Classe 3 : un produit inconnu routé
par défaut vers « aucune prévision » donnerait un zéro non marqué — le scénario
`produit inconnu → prédiction zéro sans avertissement` explicitement redouté.

**Le comportement attendu doit être défini avant la mise en service :** un produit
absent du catalogue doit déclencher un **rejet explicite ou une alerte**, jamais une
prévision. C'est un élément à créer, listé en §12.

---

## 9. Historique minimal nécessaire

Calculé à partir des features **réellement utilisées** par chaque modèle, et non
approximé. Sources : `config/config.yaml` (`features.lags_slots`,
`features.rolling_windows`), `FENETRES_MEME_CRENEAU = [7, 28]`, et les listes
`features` des métadonnées.

### Détail du calcul

| Modèle | Décalage max | Fenêtre glissante max (+1 pour le `shift`) | « Même créneau » 28 j | **Contrainte retenue** |
|---|---:|---:|---:|---:|
| LGBM 15 min | `lag_1344` → 1 344 | `moy_672`/`ect_672` → 673 | 28 × 96 = **2 688** | **2 688 créneaux** |
| LGBM heure | `lag_168` → 168 | `moy_168`/`ect_168` → 169 | 28 × 24 = **672** | **672 créneaux** |

Dans les deux cas, **la contrainte dominante n'est pas le décalage le plus long mais
`moy_meme_creneau_28j`** : elle exige 28 jours **pour chaque créneau**, donc 28 jours
pleins de grille. C'est un résultat qui mérite d'être souligné, car l'intuition
porterait sur `lag_1344`, qui ne couvre que 14 jours.

### Tableau de synthèse

| Modèle | Maille | Historique minimal requis | Pourquoi |
|---|---|---:|---|
| LGBM 15 min | 15 min | **2 688 créneaux = 28 jours pleins**, par produit | `moy_meme_creneau_28j` (28 j × 96 créneaux) domine `lag_1344` (14 j) et `moy_672` (7 j) |
| LGBM heure | heure | **672 créneaux = 28 jours pleins**, par produit | `moy_meme_creneau_28j` (28 j × 24 créneaux) domine `lag_168` (7 j) et `moy_168` (7 j) |
| Classe 2 — Virement reçu | jour | **56 jours** + les **3 derniers jours de paie** (≈ 3 mois calendaires) | moyenne 56 j hors paie + médiane des 3 derniers événements |
| Classe 2 — Annulation cash express | jour | **8 jours** (7 + 1) | MM7 avec `min_periods = 7` et `shift(1)` |
| Classe 2 — Retour Cash Express | jour | **57 jours** (56 + 1) | MM56 glissante avec `min_periods = 56` et `shift(1)` |

### Recommandation de chargement

**Une profondeur unique de 90 jours par produit** couvre tous les cas avec marge :

- les 28 jours des deux modèles ML, avec réserve pour les jours manquants ;
- les 57 jours de MM56 ;
- les ~3 mois nécessaires pour capturer 3 jours de paie de Virement reçu (contrainte
  la plus longue, car un jour de paie survient une fois par mois).

**Avertissement de dimensionnement.** Les 28 jours sont un **plancher strict, à
imposer et contrôler en amont**, pour la raison exposée en §5 : avec
`min_periods = fenetre // 4`, un historique insuffisant ne produit **aucun `NaN` et
aucune erreur** — seulement une prévision dégradée d'apparence normale. Le contrôle de
profondeur doit être une **vérification explicite du pipeline**, jamais une supposition.

Deux précisions opérationnelles :

- la profondeur doit être garantie **par produit**, pas globalement : le
  `groupby("produit")` isole les séries, donc un produit peu couvert reste dégradé même
  si la base est globalement profonde ;
- la grille doit être **complète** (créneaux vides à 0 explicites, non absents) : les
  décalages sont positionnels, donc des lignes manquantes décaleraient `lag_96` de la
  mauvaise quantité. À noter que les journées de bascule horaire sont connues comme
  problématiques sur ce point (4 créneaux inexistants au printemps, 4 créneaux doublés
  en hiver — cf. `config.eda`) : le pipeline devra reproduire le traitement retenu.

---

## 10. Configuration

### Le fichier principal

`config/config.yaml` — 35 341 octets, 16 sections de premier niveau :

```
donnees, perimetre, grille, anomalies, chemins, eda, maille_prevision,
features, modelisation, decoupage, baselines, modele_lgbm, modele_final,
modele_final_heure, metriques, mlflow, modele_deepar
```

Un second fichier existe : `config/hyperparametres_optimises.yaml` (1 125 o).

### Ce qui est correctement externalisé 🟢

| Paramètre | Emplacement |
|---|---|
| Décalages par maille | `features.lags_slots` |
| Fenêtres glissantes par maille | `features.rolling_windows` |
| Chemins du calendrier | `chemins.feries_civils`, `chemins.feries_religieux` |
| Chemin de la tarification | `chemins.tarification` |
| Chemins des jeux de features | `chemins.features["15min"|"heure"|"jour"]` |
| Date de séparation train/test | `modelisation.split_train_test_date` |
| Périodes suspectes (masque) | `anomalies.periodes_suspectes` |
| Journées de bascule horaire | `eda` |
| Hyperparamètres des modèles finaux | `modele_final` (D-065), `modele_final_heure` (D-067) |
| Convention de grille | `grille.convention_slot` |

C'est une base saine : les paramètres qui gouvernent la construction des features sont
tous en configuration, et `_controle_bloquant()` valide leur présence au démarrage.

### Ce qui manque pour le service 🟠

| Paramètre nécessaire au pipeline | Statut |
|---|---|
| **Chemins des modèles** (`models/final_*.txt`) | 🔴 absents de `config.yaml`. Présent seulement dans les métadonnées de C (`artefact.chemin`), absent pour A. |
| **Routage produit → stratégie** | 🔴 aucune section (0 occurrence de `zero_marque`, `MM7`, `MM56`, `regle_paie`, `routage`, `catalogue`) |
| **Paramètres des règles Classe 2** | 🟠 en dur dans le code : `FENETRE_MM = 7`, `FENETRE_MM = 56`, `N_EVENEMENTS_VOLUME = 3` |
| **Profondeur d'historique de service** | 🔴 nulle part ; déduite dans cet audit, jamais déclarée |
| **Horizon de prévision** | 🔴 non déclaré |
| **Comportement sur produit inconnu** | 🔴 non défini |
| **Seuils / drapeaux de fiabilité** (Extourne, `zero_marque`) | 🟠 en prose dans le catalogue |

Les constantes des règles Classe 2 en dur sont un cas nuancé : les valeurs 7, 56 et 3
sont des **conventions gelées**, délibérément figées après validation. Les avoir en
constantes nommées dans le code est défendable — c'est même une protection contre une
modification accidentelle par configuration. Le point d'attention n'est pas leur
emplacement mais le fait qu'elles vivent dans des modules `validate_*`.

### 🟠 Réserve majeure — l'horizon du référentiel calendaire

**C'est la réserve la plus sérieuse de tout cet audit, et elle est temporelle : elle
se dégrade toute seule avec le temps.**

Couverture constatée de `data/calendar/` :

| Fichier | Nb lignes | Dernière date couverte |
|---|---:|---|
| `feries_civils.csv` | 20 | **2026-11-18** (Fête de l'Indépendance) |
| `feries_religieux.csv` | 10 | **2026-08-26** (Aïd al-Mawlid) |
| dont **Ramadan** | 2 périodes | **2026-03-19** (dernière période définie) |

Nous sommes le **2026-08-17**. Il reste donc :

- **9 jours** de couverture des fériés religieux ;
- **3 mois** de couverture des fériés civils ;
- **Ramadan 2027 (≈ février 2027) n'est pas défini du tout.**

Le mode de défaillance est le plus dangereux qui soit : **silencieux**. Les features
calendaires ne lèveront aucune erreur au-delà de ces bornes. `est_ramadan` vaudra
simplement 0, `est_ferie` vaudra 0, `distance_aid_fitr` sera calculée par rapport à un
Aïd inexistant. Le modèle produira des prévisions d'apparence normale en ignorant
purement et simplement le Ramadan — alors que le Ramadan est un effet **majeur et
documenté** sur ces séries (l'ablation Ramadan × créneau a mesuré +1,95 % en période de
Ramadan, seul levier de features non saturé du projet).

Deux facteurs aggravants relevés dans les fichiers eux-mêmes :

1. Les dates au-delà de la période des données portent la mention
   `holidays.Morocco@0.102 (hors periode des donnees)`, et Aïd al-Mawlid est
   `decale de +1j (hors periode, non verifiable)`. Ce sont des estimations non
   vérifiées.
2. Le module `src/calendar/calendrier_maroc.py` indique explicitement que
   « le référentiel n'est pas définitif : il doit être validé par l'encadrant à partir
   d'une source officielle ».

**Le calendrier religieux marocain dépend d'observations lunaires et ne peut pas être
extrapolé par calcul.** Il exige une source officielle. C'est une dépendance externe
irréductible, à traiter comme un **processus de maintenance annuel**, pas comme un
fichier livré une fois.

À noter : `charger_feries` lève une `FileNotFoundError` explicite si le fichier est
absent — mais **rien ne lève d'erreur si le fichier est présent mais périmé**. C'est
exactement le trou à combler : un contrôle de couverture calendaire sur l'horizon
demandé.

---

## 11. Points bloquants

**Aucun point ne bloque le démarrage du développement du pipeline.**

Les deux artefacts modèles sont présents, chargeables et fonctionnels ; le feature
engineering existe, est reproductible et est sûr temporellement ; le catalogue des 46
produits est complet et exact ; les trois règles Classe 2 sont implémentées et
importables. Le chemin
`données → features → modèle → prévision` a été **exercé de bout en bout avec succès**
sur des données hors test.

**Deux points bloquent en revanche la mise en service réelle** (pas le développement) :

### B-1 🔴 Couverture du référentiel calendaire

Les fériés religieux s'arrêtent au **2026-08-26** (9 jours), Ramadan au **2026-03-19**.
Toute prévision au-delà utilisera des variables calendaires fausses, **sans aucune
alerte**. Le Ramadan étant un effet majeur documenté sur ces séries, l'impact n'est pas
marginal.
*Nature : dépendance externe. Exige une source officielle validée par l'encadrant —
le calendrier lunaire ne s'extrapole pas.*

### B-2 🔴 Comportement sur produit inconnu

Non défini. Un produit absent du catalogue recevrait soit une prédiction LightGBM
plausible mais infondée (catégorie non vue traitée comme manquante, sans exception),
soit un zéro non marqué. C'est précisément le scénario dangereux identifié dans la
demande.
*Nature : décision de conception à prendre, puis à implémenter.*

---

## 12. Points non bloquants

| # | Point | Gravité |
|---|---|---|
| NB-1 | Le routage existe mais en prose libre, non en codes machine | 🟠 moyenne |
| NB-2 | `decision_produits.csv` est un piège : il contredit l'architecture finale sur ≥ 5 produits | 🟠 moyenne — à signaler à l'intégration |
| NB-3 | Les règles Classe 2 vivent dans des modules `validate_*` (vocation d'étude, non de service) | 🟠 moyenne |
| NB-4 | Aucun module d'inférence : `src/api/main.py` est un squelette de 13 lignes entièrement commenté | 🟠 moyenne |
| NB-5 | Réserve métier sur la convention du vendredi (règle paie) — **non modifiée**, à confirmer | 🟠 moyenne |
| NB-6 | Le *docstring* de `jours_de_paie()` affirme « 5 cas sur 5 » alors que les rapports disent 6/9 | 🟠 documentation à aligner |
| NB-7 | Les métadonnées de `final_15min` n'ont pas de bloc `artefact`/SHA-256 (contrairement à C) | 🟢 faible — traçabilité |
| NB-8 | Schémas de métadonnées asymétriques entre A et C (`modele`, `artefact` absents de A) | 🟢 faible — traiter ces clés comme optionnelles |
| NB-9 | Pas de champ `version` explicite dans les métadonnées (`date_entrainement` en tient lieu) | 🟢 faible |
| NB-10 | Les chemins des modèles ne sont pas dans `config.yaml` | 🟢 faible |
| NB-11 | `min_periods` permissif : un historique court dégrade sans `NaN` ni erreur | 🟠 moyenne — impose un contrôle explicite de profondeur |
| NB-12 | `_retirer_montee_en_charge` ne contrôle que `lag_1344`, alors que `moy_meme_creneau_28j` exige 2 688 créneaux | 🟢 faible |
| NB-13 | La colonne `_horodatage` est un intermédiaire de construction non persisté dans le parquet | 🟢 faible — à reconstruire au service |
| NB-14 | Prévisions `zero_marque` et Extourne exigent un drapeau de fiabilité, non une valeur nue | 🟠 moyenne |

---

## 13. Éléments à créer avant le pipeline

Par ordre de priorité. **Aucun n'a été créé pendant cet audit**, conformément à la
consigne de non-modification.

### Priorité 1 — avant la mise en service

1. **Référentiel calendaire étendu** (⟵ B-1)
   Fériés civils et religieux marocains couvrant l'horizon de service, **Ramadan 2027
   inclus**, depuis une source officielle validée par l'encadrant. Schéma existant à
   conserver : `nom;date_debut;date_fin;type;source`.
   À compléter par un **contrôle de couverture** : le pipeline doit refuser de prévoir
   au-delà de la dernière date couverte, plutôt que de produire des variables fausses.

2. **Politique « produit inconnu »** (⟵ B-2)
   Décision explicite — rejet, alerte, ou mise en quarantaine — puis implémentation.
   Exigence : **jamais de prévision silencieuse** pour un produit hors catalogue.

### Priorité 2 — structurants pour le pipeline

3. **Registre de routage machine** (⟵ NB-1, NB-2)
   Un fichier unique (`config/routage_produits.yaml` ou `.csv`) portant, pour chacun
   des 46 produits, des **valeurs contrôlées** :
   `produit`, `classe`, `sous_groupe`, `strategie_code`, `maille_service`,
   `artefact_modele`, `fiabilite`, `actif`.
   Avec `strategie_code ∈ {lgbm_15min, lgbm_heure, zero_marque, regle_paie, mm7,
   mm56, aucune, dimensionnement}`.
   **Source à utiliser : `data/processed/synthese_finale_46_produits.csv`** (complet et
   exact). **Ne pas utiliser `decision_produits.csv`.** C'est une transcription, pas une
   décision : toutes les décisions sont déjà prises et tracées.

4. **Module de service Classe 2**
   Portage de `regle_paie_mensuelle`, `regle_moyenne_mobile` (MM7) et `mm56_glissante`
   depuis les modules `validate_*` vers un module d'inférence. MM7 et MM56 étant
   **bit à bit identiques à paramètre près**, une seule fonction de moyenne mobile
   suffit, avec `k ∈ {7, 56}`.

5. **Module d'inférence**
   Chargement des `.txt` + métadonnées, construction de la matrice dans l'ordre de
   `metadonnees["features"]`, reconstruction des catégories, prédiction, routage.
   `src/api/main.py` est à écrire (squelette commenté aujourd'hui).

### Priorité 3 — robustesse et traçabilité

6. **Contrôle de profondeur d'historique** (⟵ NB-11)
   Vérification explicite de **28 jours pleins par produit** (2 688 créneaux à 15 min,
   672 à l'heure) avant tout calcul de features. Indispensable puisque l'insuffisance
   ne se signale pas d'elle-même.

7. **Déclaration en configuration** (⟵ NB-10)
   Chemins des modèles, horizon de prévision, profondeur d'historique de service.

8. **Drapeau de fiabilité dans la sortie** (⟵ NB-14)
   Pour distinguer une prévision ML d'un `zero_marque` (« produit inactif depuis le
   2025-10-20 ») et d'une valeur Extourne « explicitement marquée non fiable ».

9. **Alignement documentaire** (⟵ NB-5, NB-6)
   Corriger le *docstring* de `jours_de_paie()` (5/5 → 6/9) et consigner la réserve du
   vendredi comme dépendance métier à confirmer. **Sans toucher à la convention
   elle-même.**

10. **SHA-256 de référence pour `final_15min.txt`** (⟵ NB-7)
    Le condensat actuel est `0f464c8e45fc419b…`. Il ne pourra pas certifier l'état
    pré-test (aucune valeur de référence antérieure n'existe), mais il scellera
    l'artefact pour la suite.

---

## 14. Conclusion GO / NO-GO

> ## 🟠 GO AVEC RÉSERVES

**Le développement du pipeline peut commencer immédiatement.**

Le socle est solide, et sur les points qui comptent le plus il est meilleur que ce
qu'un audit de ce type rencontre habituellement :

- les deux modèles se chargent, sont **cohérents avec leurs métadonnées jusqu'à
  l'ordre des features**, et prédisent correctement ;
- le **SHA-256 du modèle horaire correspond exactement** à la valeur scellée avant
  l'ouverture du test final : l'artefact livré est prouvablement celui qui a été évalué ;
- le feature engineering est **sûr temporellement** — `shift(1)` avant `rolling`,
  `groupby("produit")` avant tout `shift`, tri vérifié et non supposé ;
- le défaut d'encodage cyclique qui aurait cassé le service ligne à ligne (origine lue
  dans le lot) est **déjà corrigé** avec des origines déclarées et verrouillé par test ;
- le risque de corruption silencieuse par encodage catégoriel a été **testé et
  écarté** : prédictions bit à bit identiques avec 13 ou 42 catégories, car LightGBM
  résout par la table de chaînes embarquée dans le `.txt` ;
- le catalogue des 46 produits est **complet et exact**, et les noms de produits
  concordent exactement avec les métadonnées des modèles ;
- les trois règles Classe 2 sont **implémentées, importables, et auditées** (y compris
  l'alias `MM56_CONVENTION_GELEE`, qui désarme le piège des deux conventions homonymes).

**Ce n'est pas un GO franc pour deux raisons, dont une est urgente.**

La première est **B-1, le référentiel calendaire**, et c'est la réserve à retenir de cet
audit. Les fériés religieux expirent le **2026-08-26, dans 9 jours**, et Ramadan 2027
n'est pas défini. Le mode de défaillance est silencieux : aucune erreur, aucun `NaN`,
simplement un modèle qui ignore le Ramadan — l'un des effets les plus forts et les
mieux documentés de ces séries. Cette réserve **se dégrade d'elle-même avec le temps**
et dépend d'une source officielle externe, donc d'un délai qui n'est pas sous votre
contrôle. Elle est à lancer maintenant, en parallèle du développement.

La seconde est **B-2, le produit inconnu** : un nouveau produit dans la base
entreprise recevrait aujourd'hui une prévision plausible et infondée, ou un zéro
non marqué. C'est exactement le scénario que vous cherchiez à éviter, et il demande
une décision de conception avant la mise en service.

Le reste est du **travail d'intégration normal, sans incertitude résiduelle** : le
routage doit être transcrit en codes machine (l'information existe et est exacte), les
règles Classe 2 doivent migrer des modules `validate_*` vers un module de service, et
le module d'inférence doit être écrit. Aucune de ces tâches ne requiert de nouvelle
décision de modélisation, et aucune ne remet en cause un résultat acquis.

Un piège mérite d'être transmis explicitement à l'équipe d'intégration :
**`data/processed/decision_produits.csv` ne doit pas servir au routage.** Ses colonnes
`maille_prevision` et `regime_previsibilite` en ont toutes les apparences, mais c'est
un diagnostic d'EDA antérieur qui contredit l'architecture finale sur au moins cinq
produits. La seule source de vérité est
`data/processed/synthese_finale_46_produits.csv`.

Enfin, une réserve de fiabilité déjà connue est confirmée sans être touchée : la
**convention du vendredi** de la règle paie repose sur 6 cas sur 9, et non sur 5 sur 5
comme l'affirme le *docstring* du code. Le test final a montré que le report n'avait
pas eu lieu. La convention reste en place, la documentation est à aligner, et la
confirmation métier appartient à l'encadrant.

**Aucune modification n'a été apportée au dépôt pendant cet audit**, hormis la création
de ce rapport. Aucun modèle, hyperparamètre, feature, configuration, décision
d'architecture ni rapport existant n'a été touché. Le test scellé n'a pas été ouvert :
tous les tests de prédiction ont porté sur des lignes strictement antérieures au
2026-05-18.

---

## 15. Tableau de synthèse

| Élément | Présent ? | Testé ? | Suffisant ? | Action |
|---|---|---|---|---|
| Modèle 15 min | ✅ 7,8 Mo | ✅ chargé, 1100 arbres, 47 features, prédiction OK | ✅ | Aucune — le `.txt` suffit |
| Modèle heure | ✅ 2,1 Mo | ✅ chargé, 300 arbres, 43 features, prédiction OK, **SHA-256 conforme au gel** | ✅ | Aucune — le `.txt` suffit |
| Métadonnées 15 min | ✅ JSON | ✅ cohérentes avec le modèle (features, ordre, arbres) | 🟠 | Ajouter bloc `artefact` + SHA-256 |
| Métadonnées heure | ✅ JSON | ✅ cohérentes + condensat vérifié | ✅ | Aucune |
| Features 15 min | ✅ 47 | ✅ reconstruites → prédiction OK hors test | ✅ | Aucune |
| Features heure | ✅ 43 | ✅ reconstruites → prédiction OK hors test | ✅ | Aucune |
| Calendrier | ✅ 2 CSV | ✅ chargés ; **couverture expirant le 2026-08-26** | 🔴 | **B-1 — étendre depuis source officielle, Ramadan 2027 inclus** |
| Catalogue produits | ✅ 46/46 exact | ✅ noms concordants avec les modèles (13/13, 5/5) | 🟠 | Transcrire en codes machine ; ignorer `decision_produits.csv` |
| Règles Classe 2 | ✅ 3 implémentées | ✅ modules importés ; `shift(1)`, fenêtres et alias vérifiés | 🟠 | Porter vers un module de service ; réserve vendredi à confirmer |
| Configuration | ✅ `config.yaml` | ✅ 16 sections ; features/chemins/lags externalisés | 🟠 | Ajouter chemins modèles, horizon, profondeur |
| Historique nécessaire | 🟠 déduit ici | ✅ calculé sur les features réelles | 🟠 | Déclarer 28 j pleins + **contrôler** (pas de `NaN` si insuffisant) |
| Routage produit | 🟠 en prose | ✅ complétude et exactitude vérifiées (46/46) | 🟠 | Créer le registre en valeurs contrôlées |
| Gestion produit inconnu | 🔴 absente | ✅ risque confirmé : LightGBM prédit sans erreur | 🔴 | **B-2 — définir rejet/alerte explicite** |
| Sortie prévision | 🔴 absente | — | 🔴 | Écrire le module d'inférence (`src/api/main.py` = squelette de 13 lignes) |

---

*Audit réalisé le 2026-08-17 en lecture seule. Environnement : LightGBM 4.7.0,
Python 3.12. Aucun entraînement, aucune modification d'artefact. Test scellé
(≥ 2026-05-18) non ouvert.*
