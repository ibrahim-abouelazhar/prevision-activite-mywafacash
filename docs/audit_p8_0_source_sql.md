# AUDIT P8-0 — CONTRAT D'ALIMENTATION SQL DU MOTEUR DE PREDICTION

**Statut : AUDIT SEUL.** Aucun fichier de code, de configuration, de modele ou
d'artefact n'a ete cree ni modifie. Aucun connecteur n'a ete ecrit. Aucun
reentrainement n'a ete lance. Ce document est le seul livrable.

**Date :** 2026-08-21 — **Branche :** `pipeline-integration`

---

## 1. Objectif

Determiner comment la future table SQL Server

```
dbo.monitoring_activite_produits
```

pourra alimenter le pipeline de prediction existant, sans modifier ni les
features, ni les modeles geles, ni les politiques etablies aux etapes P5 a P7.

L'alimentation ML V1 retenue par l'encadrant porte sur 8 colonnes :
`date_plage`, `plage_horaire_id`, `heure_debut`, `heure_fin`,
`niveau_agregation`, `produit_id`, `nb_transactions`, `date_creation`.
Sont ecartees : `pay_id`, `region_id`, `ville_id`, `secteur_id`,
`montant_total`.

> **Constat prealable, verifie par recherche exhaustive sur `src/`, `tests/`,
> `config/`, `docs/`, `scripts/`, `database/`, `data/referentiel/` :** les
> chaines `monitoring_activite_produits`, `monitoring_profils_produits`,
> `produit_id`, `niveau_agregation` et `plage_horaire_id` **n'apparaissent
> nulle part dans le depot**. Le schema SQL fourni est donc entierement neuf
> vis-a-vis du code. Tout ce qui suit est une mise en correspondance, pas la
> description d'un existant.

---

## 2. Format actuel du pipeline

### 2.1 Le chemin reel, de la source au modele

Reconstitue depuis le code (et coherent avec `docs/contrat_donnees_ml.md` §1) :

```
data/raw/MyWafacash.csv                       transactions UNITAIRES, sep=";", utf-8-sig
  └─ src/data/load_data.lire_blocs()          generateur de blocs (801 Mo, 8 884 029 lignes)
  └─ src/data/aggregation.agreger_bloc()      GROUP BY (produit, date, slot)
  └─ src/data/aggregation.completer_grille()  GRILLE CARTESIENNE COMPLETE, zeros explicites
  └─ …ajouter_dans_perimetre()                colonne informative, ne filtre rien
  └─ …appliquer_masque_anomalies()            zeros -> pd.NA sur periodes suspectes
     ⇒ data/processed/panel_15min.parquet     46 produits x 573 j x 96 = 2 530 368 lignes
  └─ src/data/reaggregation.reagreger()       15min -> heure / jour (somme, NA propage)
  └─ src/features/build_features.construire() 8 etapes (masque, cycle de vie, tri,
                                              temporel, calendaire, lags/rolling, montee en charge)
     ⇒ data/processed/features_15min.parquet / features_horaire.parquet
  └─ src/models/run_final.py / run_final_heure.py
     ⇒ models/final_15min.txt (47 features, 13 produits)
       models/final_heure.txt (43 features, 5 produits)
```

Ce chemin est celui de **l'entrainement**. Il part d'un CSV de transactions
unitaires. **La future table SQL n'entre pas ici** : elle est deja agregee.

### 2.2 Le chemin d'inference — celui que le SQL doit alimenter

```
table agregee (contrat P5-A)
  └─ src/inference/contrat_donnees.controler_table_agregee()   CONTROLE, ne repare rien
  └─ src/inference/historique.py                                P5-B : grille complete
  └─ src/inference/preparation.preparer_historique()            P5-D : masque anomalies,
                                                                fraicheur, profondeur
  └─ src/inference/features_inference.construire_features()     P5-C : 47 / 43 features
  └─ src/inference/predictor.Predicteur.predire()               routage + LightGBM
```

### 2.3 Fonctions exactes, par role demande

| Role demande | Fichier | Fonction |
|---|---|---|
| Format du CSV source | [config/config.yaml](../config/config.yaml) `donnees.colonnes` | — |
| Fonction de chargement | [src/data/load_data.py](../src/data/load_data.py) | `lire_blocs()`, `chemin_source()`, `compter_lignes_brutes_par_produit()` |
| Fonction d'agregation | [src/data/aggregation.py](../src/data/aggregation.py) | `agreger_bloc()`, `agreger_source()`, `calculer_slot()`, `completer_grille()` |
| Fonction de reagregation | [src/data/reaggregation.py](../src/data/reaggregation.py) | `reagreger()`, `horodatage()`, `charger_ou_reagreger()` |
| Format du panel 15 min | `data/processed/panel_15min.parquet` | cle `["produit", "date", "slot"]` (`aggregation.CLE_PANEL`) |
| Format attendu par `historique.py` | [src/inference/historique.py](../src/inference/historique.py) | contrat P5-A : `produit`, `slot_start`, `nbre_transaction` |
| Format attendu par `preparation.py` | [src/inference/preparation.py](../src/inference/preparation.py) | `preparer_historique(table, maille, instant_prevu, …)` |
| Format attendu par `features_inference.py` | [src/inference/features_inference.py](../src/inference/features_inference.py) | grille preparee + `_horodatage`, `construire_features()` |
| Format utilise par `predictor.py` | [src/inference/predictor.py](../src/inference/predictor.py) | `tables_agregees: dict[maille, DataFrame]` injecte au constructeur |

### 2.4 Les deux formats a ne pas confondre

| | Panel d'entrainement | Table agregee d'inference (contrat P5-A) |
|---|---|---|
| Colonnes | `produit`, `date`, `slot` (ou `heure`), `nb_transactions` | `produit`, `slot_start`, `nbre_transaction` |
| Cle temporelle | `(date, slot)`, slot en convention **1-96** | `slot_start` datetime **naif** |
| Nom de la cible | `nb_transactions` | `nbre_transaction` (sans « s ») |
| Defini dans | `src/data/aggregation.CLE_PANEL` | `src/inference/contrat_donnees.COLONNE_*` |

La traduction entre les deux est faite **une seule fois**, dans
`src/inference/historique.py` (`COLONNE_CIBLE_PANEL = "nb_transactions"`).
L'adaptateur SQL ne doit pas la refaire.

---

## 3. Comparaison SQL ↔ format ML

Les correspondances ci-dessous sont **verifiees dans le code**, pas supposees.
Aucune colonne SQL ne porte aujourd'hui un nom present dans le depot.

| Colonne SQL | Equivalent actuel | Necessaire ? | Transformation | Utilisation |
|---|---|---|---|---|
| `date_plage` (`date`) | `date` du panel (`aggregation.CLE_PANEL`) ; `slot_start.dt.normalize()` du contrat | **oui** | `pd.to_datetime(date_plage)`, **naif** | composante jour de `slot_start` ; jointure des referentiels calendaires (granularite journaliere) |
| `plage_horaire_id` (`int`, 1-96) | `slot` du panel, convention `1-96` (`config.grille.convention_slot`) | **oui** | `slot_start = date_plage + (plage_horaire_id - 1) x 15 min` | composante intra-journaliere de `slot_start` ; devient `creneau` pour `moy_meme_creneau_28j` |
| `heure_debut` (`datetime`) | **aucun equivalent** — le pipeline ne stocke pas de datetime de debut distinct de `slot_start` | **non** (redondant) | aucune | **controle de coherence uniquement** (§4). A ne pas utiliser comme source de `slot_start` : la source de verite est le couple `(date_plage, plage_horaire_id)` |
| `heure_fin` (`datetime`) | **aucun equivalent** — jamais materialise ; le contrat definit le creneau comme `[slot_start, slot_start + pas[` | **non** | aucune | controle de coherence uniquement (§8) |
| `niveau_agregation` (`varchar(20)`) | `maille` du projet : `"15min"`, `"heure"`, `"jour"` (`reaggregation`, `contrat_donnees.PAS_PAR_MAILLE`) | **oui** (filtre) | mapping de vocabulaire a etablir avec l'entreprise ; **le mapping n'existe pas dans le depot** | filtrer une seule maille par requete ; l'adaptateur produit une table PAR maille, comme `tables_agregees: dict[maille, DataFrame]` |
| `produit_id` (`int`) | **aucun equivalent** — le pipeline est **entierement pilote par le LIBELLE** (`str`) | **oui** | jointure vers un libelle via un referentiel **inexistant dans le depot** (§5) | cle de routage (`src/models/routage.py`), niveau de la categorielle `produit` figee dans l'artefact |
| `nb_transactions` (`int`) | `nb_transactions` du panel / `nbre_transaction` du contrat | **oui** | `Int32` **nullable** ; renommage en `nbre_transaction` a l'entree du contrat | la cible, seule variable observee dont derivent lags, rolling, meme-creneau |
| `date_creation` (`datetime`) | **aucun equivalent** — le pipeline n'a **aucune notion de date d'insertion** | **non** pour le ML | aucune | metadonnee d'observabilite (§9). **Jamais une feature.** |
| `pay_id`, `region_id`, `ville_id`, `secteur_id` | aucun — le panel est agrege **nationalement**, sans dimension geographique | non | — | exclues de la V1. Attention : si la table les porte en lignes, un `GROUP BY` national est requis (§7) |
| `montant_total` (`decimal`) | `montant_total`, colonne **optionnelle** du panel (`agreger_bloc`), **non utilisee** par les 47/43 features | non | — | exclue de la V1. Aucun modele gele ne la lit |

**Verdict :** le triplet informatif requis — `produit` (libelle), `slot_start`,
`nbre_transaction` — est **reconstructible** depuis
`produit_id` + `date_plage` + `plage_horaire_id` + `nb_transactions`,
**a la condition unique** que le mapping `produit_id → libelle` soit fourni.
C'est le seul verrou d'information.

---

## 4. Construction de `slot_start`

### 4.1 Comment le pipeline represente `slot_start`

Defini dans `src/inference/contrat_donnees.py` :

```python
COLONNE_INSTANT = "slot_start"
PAS_PAR_MAILLE   = {"15min": Timedelta(minutes=15), "heure": Timedelta(hours=1)}
CRENEAUX_PAR_JOUR = {"15min": 96, "heure": 24}
```

Contraintes **verifiees a l'execution** par `_controler_colonnes` et
`_controler_grille` :

1. type `datetime64[ns]` ;
2. **naif** — un `slot_start` timezone-aware est une **anomalie bloquante**
   (« l'entrainement utilise des horodatages naifs en heure locale ») ;
3. aucun `NaT` ;
4. aligne sur le pas : `(slot_start - slot_start.normalize()) % pas == 0` ;
5. unicite de la cle `(produit, slot_start)` ;
6. grille **complete** entre le min et le max de chaque produit.

Semantique : `slot_start` est le **debut** du creneau, intervalle
`[slot_start, slot_start + pas[`.

### 4.2 La convention de slot est confirmee

`src/data/aggregation.calculer_slot()` :

```python
duree_creneau = 1440 // slots_par_jour        # 15
minutes = horodatage.dt.hour * 60 + horodatage.dt.minute
return (minutes // duree_creneau + 1)         # convention 1-96
```

et `config/config.yaml` :

```yaml
grille:
  slots_par_jour: 96
  convention_slot: "1-96"   # 00:00:00 -> slot 1 ; 23:59:59 -> slot 96
```

La convention annoncee par l'encadrant — `slot 1 = 00:00`, `slot 2 = 00:15`,
…, `slot 96 = 23:45` — **coincide exactement** avec la convention du projet.
Aucune nouvelle convention n'est introduite.

### 4.3 Reconstruction

```
slot_start = date_plage + (plage_horaire_id - 1) x 15 minutes        # maille 15min
slot_start = date_plage + (plage_horaire_id - 1) x 1 heure           # maille heure, si l'id y est 1-24
```

La reconstruction est **exacte et sans perte** : la relation
`slot ↔ heure/minute` est bijective sur `[1, 96]`.

Sens inverse, deja documente et implemente en P5-B :

```python
date  = slot_start.dt.normalize()
slot  = (slot_start.dt.hour * 60 + slot_start.dt.minute) // 15 + 1
heure = slot_start.dt.hour
```

**Reserve sur la maille horaire :** le schema declare `plage_horaire_id int (1 à 96)`
sans preciser si cette borne vaut aussi pour les lignes `niveau_agregation = 'heure'`.
Le depot ne permet pas de le savoir. A verifier a l'ouverture de l'acces (§15).

### 4.4 `heure_debut` comme controle de coherence

`heure_debut` est **redondante** avec `(date_plage, plage_horaire_id)`. Elle
n'est donc pas une source, mais un **temoin** : deux representations
independantes du meme instant permettent de detecter une erreur d'alimentation
que ni l'une ni l'autre ne revelerait seule.

Controle recommande :

```
heure_debut == date_plage + (plage_horaire_id - 1) x pas
```

### 4.5 Comportement recommande en cas de desaccord

**Recommandation : REFUS de la ligne, et refus du lot.** Justification tiree
des conventions deja etablies dans le projet :

1. `contrat_donnees.py` refuse et **ne repare pas** — « il ne COMPLETE pas la
   grille et ne trie pas : il constate et refuse. Reparer silencieusement une
   entree malformee masquerait le defaut de la source, qui est justement
   l'information utile. »
2. Un desaccord `heure_debut` / `plage_horaire_id` signifie qu'**une des deux
   colonnes ment**. Choisir l'une revient a parier sur laquelle, sans preuve.
3. Une ligne placee au mauvais creneau ne leve **aucune** exception en aval :
   elle deplace une valeur dans la grille, faussant `lag_1`, `moy_4` et
   `moy_meme_creneau_28j` en silence. C'est exactement le mode de defaillance
   que le contrat P5-A existe pour rendre bruyant.

Comportement propose (a implementer plus tard, **pas maintenant**) : lever une
`DonneesInvalides` en nommant les lignes en desaccord, sans arbitrage
automatique. La correction appartient a la source.

*Aucune modification de code n'a ete faite.*

---

## 5. `produit_id`

### 5.1 Le pipeline utilise le LIBELLE, pas un identifiant

Verifie en trois points independants :

| Preuve | Fichier | Contenu |
|---|---|---|
| Cle du panel | `src/data/aggregation.py` | `CLE_PANEL = ["produit", "date", "slot"]`, `produit` issu de `nettoyer_libelles()` sur une colonne texte |
| Registre de routage | `config/routage_produits.yaml` | entrees indexees par libelle : `produit: "CMI TO WALLET"`, `"Micro Paiement - Paiement commerçant Emission"`, `"Paiment facture"`, `"emission cash express"`, … (46 produits) |
| Niveaux categoriels geles | `models/final_15min.txt` / `final_heure.txt` (section `pandas_categorical`) | libelles textuels, `sorted()`, 13 et 5 niveaux |

`src/models/routage.py` : `charger_registre()` renvoie un
`dict[str, EntreeRoutage]` **indexe par libelle** ; `router(produit: str)`
prend un `str`.

**Reponse : le pipeline utilise le nom de produit, et lui seul.
`produit_id` n'existe nulle part dans le depot.**

De plus, les libelles portent des **accents, des espaces et des fautes de
frappe historiques** (`"Paiment facture"`, `"Micro Paiement - Paiement
commerçant Réception"`). Le mapping devra les restituer **au caractere pres** :
`nettoyer_libelles()` ne neutralise que les espaces de bord, rien d'autre. Un
libelle approchant produirait un `ProduitInconnu`, ou pire, un niveau
categoriel inconnu.

### 5.2 Le referentiel `produit_id → libelle` n'existe pas

Recherche exhaustive : `data/referentiel/` contient `README.md`,
`anomalies.csv`, `classes_evenements.csv`, `tarification.csv` — **aucun
referentiel produit**. Aucun fichier du depot ne porte de colonne `produit_id`.

> **Ce mapping devra imperativement etre fourni par la base ou par
> l'entreprise. Il n'est pas inventable, et aucune heuristique (ordre
> alphabetique, ordre d'apparition, `ROW_NUMBER`) n'est acceptable :** un
> mauvais mapping n'echoue pas, il predit le mauvais produit avec des chiffres
> plausibles. C'est le risque le plus grave de toute l'integration (§16, R-6).

### 5.3 Comportement attendu par cas

Coherent avec le routage existant (`src/models/routage.py`,
`config/routage_produits.yaml`), **inchange** :

| Cas | Comportement attendu | Ou c'est deja implemente |
|---|---|---|
| `produit_id` absent du mapping | **REFUS explicite** de la ligne, alerte. Ne jamais imputer un libelle | a implementer dans l'adaptateur ; symetrique de `ProduitInconnu` |
| Libelle resolu mais **absent du registre** | `ProduitInconnu` levee par `router()` | `src/models/routage.py:172-182` |
| Produit **connu mais hors perimetre** (`statut: hors_perimetre`, Classe 3) | aucune prevision ; `ResultatPrevision` non servi, **jamais route vers zero** (commentaire explicite du YAML) | `EntreeRoutage.est_servi()`, `predictor._servir()` |
| Produit **actif ML** (`lgbm_15min` / `lgbm_heure`) | prevision LightGBM apres preparation + features | `EntreeRoutage.est_ml()` |
| Produit **actif par regle** (`regle_paie`, `mm7`, `mm56`) | Classe 2, maille `jour`, `src/inference/regles.py` — **n'utilise pas le contrat P5-A** | `contrat_donnees.py` : « la maille `jour` n'y figure pas » |

**Point d'attention V1 :** un `produit_id` present en base mais routable en
Classe 2 alimente une **serie journaliere**, pas la table agregee 15 min/heure.
L'adaptateur devra donc servir **deux formes distinctes** selon la classe.

---

## 6. `niveau_agregation`

### 6.1 Valeurs reellement utilisees dans le projet

Trois mailles, nommees identiquement dans tout le depot :

| Maille projet | Definie dans | Servie par |
|---|---|---|
| `"15min"` | `PAS_PAR_MAILLE`, `CRENEAUX_PAR_JOUR`, `reaggregation`, `routage_produits.yaml` | `models/final_15min.txt` — 13 produits, 47 features, 96 creneaux/j |
| `"heure"` | idem | `models/final_heure.txt` — 5 produits, 43 features, 24 creneaux/j |
| `"jour"` | `reaggregation`, `regles.py` | regles Classe 2 (`regle_paie`, `mm7`, `mm56`) — **hors contrat P5-A** |

`contrat_donnees.PAS_PAR_MAILLE` et `CRENEAUX_PAR_JOUR` ne couvrent que
`15min` et `heure` ; `politique_pour_maille("jour")` **leve une exception**
par construction.

### 6.2 Alimentation directe ou reagregation ?

> **Le depot ne permet PAS de savoir quelles valeurs de `niveau_agregation`
> sont reellement presentes dans `dbo.monitoring_activite_produits`, ni quel
> vocabulaire elles emploient.** Le schema ne donne que le type `varchar(20)`.

Deux scenarios, tous deux gerables sans modifier le pipeline :

**Scenario A — la table porte les trois mailles.** L'adaptateur filtre
`WHERE niveau_agregation = <maille>` et sert chaque maille separement.
Aucune reagregation.
*Risque a controler :* les totaux `heure` de la base doivent coincider avec la
somme des 4 creneaux de 15 min. `src/data/reaggregation.reagreger()` **propage
le NA** (« une heure dont un quart d'heure est inconnu n'est pas une heure dont
on connait le total »). Si le SQL somme en ignorant le manquant, ses totaux
horaires seront **faussement bas** et incompatibles avec l'entrainement.

**Scenario B — la table ne porte que le 15 min.** L'adaptateur charge le
15 min et laisse `src/data/reaggregation.reagreger(panel, "heure", config)`
produire la maille horaire — c'est **exactement le chemin d'entrainement**,
donc le plus sur. La maille `jour` s'obtient de meme.

**Recommandation : privilegier le scenario B meme si A est disponible**, au
moins en V1, parce qu'il reutilise la fonction d'entrainement et elimine
d'emblee tout ecart de convention d'agregation. A verifier a l'ouverture de
l'acces.

### 6.3 Mapping de vocabulaire

Le vocabulaire SQL (`'15min'` ? `'15MIN'` ? `'QUART_HEURE'` ? `'HEURE'` ?
`'JOUR'` ? `'J'` ?) est **inconnu du depot**. Un mapping explicite sera
necessaire. Une valeur non mappee doit provoquer un **refus**, jamais un
repli silencieux sur une maille par defaut.

---

## 7. `nb_transactions`

### 7.1 Type attendu

| Etape | Type | Preuve |
|---|---|---|
| Contrat P5-A | entier ou flottant, `>= 0`, nullable | `contrat_donnees._controler_colonnes` : refus si non numerique, refus si valeur negative |
| Grille completee | **`Int32` nullable** | `aggregation.completer_grille()` ; `reagreger()` : « `nb_transactions` toujours en `Int32` » |
| Matrice LightGBM | `float32`, `pd.NA → np.nan` | `lightgbm_model._matrice` |

`int` SQL → `Int32` pandas nullable : conversion directe et sans perte.
**Ne jamais utiliser `int64` non nullable** — cela rendrait `pd.NA`
inexprimable et detruirait le contrat zero/NaN.

### 7.2 La regle zero / NA — rappelee, non modifiee

C'est la regle la plus structurante du projet
(`docs/contrat_donnees_ml.md` §3, `src/inference/historique.py` en-tete) :

| Cas | Valeur | Traitement |
|---|---|---|
| **A** — creneau reellement sans transaction | `0` | la grille le **CREE** (`completer_grille` + `fillna(0)`) |
| **B** — valeur inconnue (incident, retard de la source) | `pd.NA` | la grille le **PRESERVE** : entre en NA, ressort en NA |
| **C** — avant la premiere observation du produit | rien | la grille **ne descend pas** sous la premiere observation du produit |

> **vrai zero = 0 ; inconnu / retard / anomalie = NA ; creneau absent de la
> source = traite par la preparation de grille selon les regles P5-B.**

### 7.3 Absence de ligne ≠ `nb_transactions = 0`

C'est le point le plus dangereux de l'alimentation SQL. Une table agregee
issue d'un `GROUP BY` **ne contient que les creneaux actifs**. Mesure citee
dans `docs/contrat_donnees_ml.md` §5, sur `retrait`, le produit le plus dense :
un `GROUP BY` ne rend que **28 541 lignes sur 55 008 — 48 % de creneaux
perdus**.

Consequence, sans aucune exception levee :

| Feature | Sens voulu | Sens obtenu sur grille trouee |
|---|---|---|
| `lag_1` | creneau precedent (15 min) | dernier creneau **actif**, parfois des heures plus tot |
| `lag_96` | hier, meme heure | 96 creneaux **actifs** en arriere — plusieurs jours |
| `lag_1344` | il y a 14 jours | derive totale |
| `moy_4`, `moy_672` | fenetre de duree fixe | fenetre de duree **variable** |
| `moy_meme_creneau_28j` | 28 dernieres occurrences du creneau | fausse si le creneau manque certains jours |

**Rien, DANS UNE LIGNE, ne distingue le cas A du cas B.** La seule defense est
temporelle : le retard se voit **au bord**, pas au milieu. C'est pourquoi
`historique.py` borne le remplissage a zero au dernier creneau observe et
jamais au-dela (`_tronquer_au_dernier_observe`).

### 7.4 Compatibilite avec la grille P5-B

Le mecanisme est **deja en place et n'est pas a reecrire** :
`src/inference/historique.py` appelle `src.data.aggregation.completer_grille()`
— **la fonction d'entrainement elle-meme** — en adaptant seulement les bornes
par produit et la traduction `slot_start ↔ (date, slot)`.

**L'adaptateur SQL n'a donc PAS a completer la grille.** Il doit livrer la
table agregee creuse du contrat P5-A ; P5-B la complete. Toute completion
prematuree dans le SQL risquerait de contredire la regle C (bornes par produit)
et de fabriquer des zeros la ou le produit n'existait pas encore.

Un point reste a **verifier a l'ouverture de l'acces** : la table SQL
distingue-t-elle un vrai zero (ligne presente, `nb_transactions = 0`) d'une
absence ? Si elle materialise les zeros, tant mieux — le controle de grille de
`contrat_donnees` passera directement. Sinon, P5-B fait le travail. Dans les
deux cas, **aucune regle n'est modifiee**.

Cas `NULL` en SQL : doit devenir `pd.NA`, jamais `0`. Un `ISNULL(x, 0)` cote
SQL serait une **faute de contrat**.

---

## 8. `heure_fin`

`heure_fin` n'a **aucun equivalent** dans le pipeline. Le contrat definit le
creneau par son seul debut, l'intervalle etant `[slot_start, slot_start + pas[`
avec `pas` donne par `PAS_PAR_MAILLE`. La borne de fin est donc **entierement
derivable** et n'apporte aucune information nouvelle.

> **`heure_fin` ne doit PAS devenir une feature ML.** Elle serait, au mieux,
> une constante par maille ; au pire un duplicata deterministe de `slot_start`,
> deja encode par les variables temporelles.

Usages legitimes, tous en **controle de coherence** :

| Usage | Controle | Interpretation d'un echec |
|---|---|---|
| Coherence du creneau | `heure_fin - heure_debut == pas` | ligne d'une autre maille que celle demandee, ou `niveau_agregation` errone |
| Verification du creneau | `heure_fin == date_plage + plage_horaire_id x pas` | numerotation de creneau incoherente (voir §4.5) |
| Donnees incompletes | `heure_fin` posterieure a `date_creation`, ou `heure_fin` dans le futur par rapport a `t` | creneau non encore clos : la ligne est **partielle**, pas un vrai total. Cas serieux : un total partiel est un faux zero-partiel, exactement la confusion que le contrat interdit |
| Ligne anormale | `heure_fin <= heure_debut`, `heure_fin` NULL, chevauchement entre lignes d'un meme produit | ligne corrompue |

Le troisieme usage — **detecter un creneau non encore clos** — est le seul qui
apporte quelque chose que `slot_start` seul ne donne pas, et le seul qui
justifie de transporter `heure_fin` jusqu'a l'adaptateur.

Recommandation : controle **en amont, dans l'adaptateur** ; `heure_fin` est
**abandonnee** avant de passer le contrat P5-A, qui n'accepte que trois
colonnes.

---

## 9. `date_creation`

### 9.1 Ce qu'on ne peut pas conclure

> **`date_creation` n'a aucun equivalent dans le depot.** Le pipeline n'a
> aucune notion de date d'insertion, de date de chargement, ni d'ETL. Le
> panel d'entrainement ne porte que du temps **metier**.

Sans information metier, on **ne peut pas** conclure que `date_creation`
represente la date d'arrivee reelle des donnees. Hypotheses toutes plausibles
et mutuellement exclusives :

1. instant d'insertion de la ligne par le batch d'agregation ;
2. `DEFAULT GETDATE()` reevalue a chaque `UPDATE`, donc date de **derniere
   modification** et non de creation ;
3. date de creation d'un lot entier, identique pour des milliers de lignes ;
4. valeur retroactive posee lors d'un rechargement d'historique — auquel cas
   elle ne dit rien de la fraicheur reelle.

Les cas 2 et 4 **invalideraient** tout raisonnement de fraicheur fonde dessus.
La distinction ne se tranche pas depuis le depot.

### 9.2 Existe-t-il une convention comparable dans le projet ?

Recherche menee : **non, pas de date technique**. Mais deux conventions
**analogues** existent, et donnent le cadre de lecture :

| Convention | Ou | Ce qu'elle etablit |
|---|---|---|
| **Fraicheur P6** | `preparation._controler_fraicheur`, branche dans `predictor.py` | mesure l'ecart entre `t - pas` et `max(slot_start)`, en creneaux. Tolerance **zero** : retard ⇒ refus, fuite ⇒ refus |
| **Statut d'anomalie** | `data/referentiel/anomalies.csv`, `anomalies.POLITIQUES_ANOMALIES_PAR_MAILLE` | `confirme` / `provisoire` : une metadonnee **de qualite** qui pilote un masquage, sans jamais devenir une feature |

`date_creation` releverait de la **seconde famille** : une metadonnee de
qualite de source, comme le statut d'anomalie.

### 9.3 Ce qu'on pourrait controler avec

Sous reserve de confirmation metier (§15) :

| Controle | Formulation | Detecte |
|---|---|---|
| Latence de la source | `date_creation - heure_fin` | delai reel du batch d'agregation, mesurable et surveillable |
| Ligne future | `date_creation` posterieure a l'instant courant | horloge serveur decalee, ou timezone differente de celle de `date_plage` |
| Ligne anti-datee | `date_creation < heure_debut` | ligne creee avant que le creneau existe — incoherence grave |
| Rechargement / correction | `date_creation` tres posterieure a `heure_fin` sur des lignes anciennes | **retro-correction** de la source : l'historique a change sous nos pieds depuis une prevision precedente |
| Homogeneite du lot | dispersion de `date_creation` sur un meme `date_plage` | lot partiel : une partie de la journee inseree, l'autre non |

Le quatrieme est le plus interessant en production : il permettrait de detecter
qu'une prevision passee reposait sur un historique depuis corrige, ce qu'aucun
controle actuel ne voit.

### 9.4 Peut-elle completer la fraicheur P6 ?

**Elle peut la completer, elle ne peut pas la remplacer — et rien ne change
maintenant.**

La fraicheur P6 mesure le **temps metier** : le dernier creneau observe
precede-t-il `t` d'exactement un pas ? Elle repond a « l'historique est-il
complet jusqu'a `t - pas` ? ». `date_creation` mesurerait le **temps
technique** : « quand cette ligne est-elle arrivee ? ». Les deux sont
orthogonaux :

- une ligne **fraiche metier** mais inseree il y a 3 secondes peut etre un lot
  encore en cours d'ecriture — P6 la voit conforme, `date_creation` alerterait ;
- une ligne **ancienne** reinserée aujourd'hui signale une retro-correction —
  P6 ne la voit pas du tout.

`date_creation` serait donc un controle **supplementaire**, en **avertissement**
et non en refus, place dans l'adaptateur — c'est-a-dire **en amont** du contrat
P5-A, hors du chemin du Predicteur.

> **La politique P6 de fraicheur n'est pas modifiee par cet audit.** Elle reste
> a tolerance zero creneau, refus en retard comme en fuite, telle que corrigee
> en P6-C.

### 9.5 Feature ?

**Non. Jamais.** Trois raisons :

1. aucun modele gele ne la connait — `final_15min.txt` (47) et
   `final_heure.txt` (43) ont leurs listes de features **figees** ;
2. elle n'existe pas a l'entrainement : le panel vient d'un CSV, pas d'une
   table SQL. Aucune valeur historique n'existe ;
3. elle est **anticausale par nature** : une date d'insertion correle avec le
   moment de la prevision, pas avec l'activite. Ce serait une fuite technique
   deguisee.

**Statut : metadonnee d'observabilite, dans l'adaptateur, jamais dans le
vecteur de features.**

---

## 10. Historique a charger

### 10.1 Contraintes en vigueur — rappel, non modifiees

| Contrainte | Valeur | Ou |
|---|---|---|
| Horizon | **1 uniquement** | `types.DemandePrevision.__post_init__` refuse `horizon != HORIZON_SUPPORTE` |
| Historique contractuel | **28 jours** (les deux mailles) | `HISTORIQUE_ML[maille]["jours_contractuels"]` |
| Historique calculable | 14 j (15min), 7 j (heure) | `jours_calculables` — en deca, au moins une feature est NaN par construction |
| Chargement recommande | **90 jours** | `jours_recommandes` |
| Fraicheur | **tolerance zero creneau** | `preparation._controler_fraicheur`, branche P6-C |
| Anomalies | politique **par maille** : `15min` masque `{confirme, provisoire}` ; `heure` ne masque **rien** | `anomalies.POLITIQUES_ANOMALIES_PAR_MAILLE` |
| Changements d'heure | geres par le referentiel d'anomalies, horodatages **naifs**, grille rigide a 96 creneaux | `data/referentiel/anomalies.csv`, `contrat_donnees_ml.md` §10 |

La contrainte dominante n'est **pas** le lag le plus long (1344 creneaux =
14 j), mais **`moy_meme_creneau_28j`**, soit **28,01 jours** a 15 min et
**28,04 jours** a l'heure.

### 10.2 Ce que l'adaptateur doit recuperer pour une prevision a l'instant `t`

```sql
-- forme conceptuelle, NON implementee
SELECT date_plage, plage_horaire_id, produit_id, nb_transactions
FROM   dbo.monitoring_activite_produits
WHERE  niveau_agregation = <maille>
  AND  produit_id IN (<produits de la maille>)
  AND  date_plage >= CAST(<t> AS date) - 90
  AND  heure_debut <  <t>                 -- borne stricte : anti-fuite
```

Les deux points non negociables :

1. **Borne haute STRICTE.** L'historique doit s'arreter **strictement avant
   `t`**. Inclure le creneau `t` ferait de `lag_1` la cible elle-meme. La
   fraicheur P6 refuse d'ailleurs toute donnee au-dela de `t - pas`
   (ecart negatif ⇒ **fuite** ⇒ refus).
2. **Filtrage par maille**, une table par maille, conformement a
   `tables_agregees: dict[maille, DataFrame]`.

### 10.3 Verdict : 28, 90, ou autre ?

> **Recommandation : charger 90 jours ; exiger 28 jours ; c'est deja la
> politique en place, aucune modification proposee.**

Justification :

| Option | Verdict | Motif |
|---|---|---|
| **28 jours exactement** | **insuffisant** | (a) le seuil contractuel est un **minimum a verifier**, pas une quantite a charger ; (b) `moy_meme_creneau_28j` a `min_periods=14` serait calculee sur une fenetre **exactement** pleine, sans marge : le moindre creneau masque par les anomalies la rend partielle ; (c) **aucune marge de retard** : un retard d'un jour de la source ferait passer un produit sous le seuil et refuserait la prevision |
| **90 jours** | **retenu** | couvre les 28 j de besoin strict, la marge des `min_periods`, absorbe un retard de plusieurs jours de la source, et absorbe le masquage d'anomalies `15min` (`{confirme, provisoire}`) qui **retire des observations sans retirer de lignes** |
| **fenetre differente** | non justifiee | aucun element du depot ne motive un autre chiffre. Une fenetre plus large augmenterait le cout SQL sans gain : au-dela de 28 j + marge, aucune feature ne lit plus loin (lag max = 14 j) |

**Nuance importante et deja documentee** (`preparation.py`, P5-D) : la
profondeur **observable** n'est pas la profondeur **chargee**. Le masquage
d'anomalies transforme des valeurs en `NA` sans supprimer de lignes ;
`_profondeur_observable()` compte les creneaux **renseignes**. Charger 90 jours
bruts ne garantit donc pas 28 jours observables — `exiger_historique_servable()`
le verifie, et c'est lui qui tranche.

Cas particulier **Classe 2** (maille `jour`) : les besoins sont par strategie,
declares dans `regles.py` (`regle_paie`, `mm7` ⇒ `FENETRE_MM = 7`, `mm56`).
`mm56` a besoin de 56 jours. **90 jours couvrent aussi la Classe 2**, ce qui
plaide pour une fenetre de chargement unique.

---

## 11. Perimetre des features

### 11.1 Les features sont calculees a la prediction — verifie

**Confirme.** `src/inference/features_inference.py:445` :
`_appliquer_feature_engineering()` appelle a chaque prevision :

```python
df = lag_rolling_features.ajouter_decalages(df, decalages)
df = lag_rolling_features.ajouter_fenetres_glissantes(df, fenetres)
df = lag_rolling_features.ajouter_fenetres_meme_creneau(df, …)
```

— **les fonctions d'entrainement elles-memes**, pas des reimplementations.

> **Aucune feature n'est ni ne doit etre stockee dans
> `monitoring_activite_produits`.** La table ne doit porter que la mesure
> brute `nb_transactions`. Stocker une feature pre-calculee cote SQL
> reintroduirait un second chemin de calcul, donc une divergence possible avec
> l'entrainement — exactement ce que la reutilisation des fonctions d'origine
> elimine.

### 11.2 Flux confirme

```
historique SQL (nb_transactions brut)
  └─ adaptateur SQL            → contrat P5-A : produit, slot_start, nbre_transaction
  └─ preparer_historique()     → P5-B/P5-D : grille complete, masque, fraicheur, profondeur
  └─ construire_features()     → P5-C : 47 (15min) / 43 (heure) features
  └─ Predicteur.predire()      → routage + alignement categoriel sur l'artefact
  └─ LightGBM                  → models/final_15min.txt / final_heure.txt
```

Verrouillage confirme : depuis la correction **P7-1**, le parametre `features=`
de `predire()` est un **chemin ferme** (`_refuser_features_fournies`). Fournir
un vecteur pre-calcule contournerait masque d'anomalies, fraicheur, profondeur
et anti-fuite. La seule voie est l'injection d'un historique.

### 11.3 Features exigeant une profondeur importante

Depuis `config/config.yaml` (`features.lags_slots`, `features.rolling_windows`) :

**Maille `15min`** (pas = 15 min) :

| Famille | Valeurs | Profondeur maximale |
|---|---|---|
| Decalages `lag_*` | 1, 2, 3, 4, 96, 672, **1344** | 1344 creneaux = **14 jours** |
| Fenetres `moy_*` / `ect_*` | 4, 24, 96, **672** (+1 pour le `shift(1)`) | 673 creneaux ≈ **7,01 jours** |
| Meme creneau | `moy_meme_creneau_28j` | **28 jours + 1 creneau** ⇒ **contrainte dominante, 28,01 j** |

**Maille `heure`** (pas = 1 h) :

| Famille | Valeurs | Profondeur maximale |
|---|---|---|
| Decalages | 1, 24, **168** | 168 h = **7 jours** |
| Fenetres | 3, 12, 24, **168** (+1) | 169 h ≈ **7,04 jours** |
| Meme creneau | `moy_meme_creneau_28j` | **28,04 jours** ⇒ **dominante** |

**Maille `jour`** (Classe 2, hors contrat P5-A) : lags 1, 7, 14 ; fenetres 7,
14 ; et `mm56` exige **56 jours**.

Toutes ces features sont calculees par `groupby(produit).shift(k)` — qui compte
des **lignes**, pas du temps. C'est ce qui rend la grille complete non
negociable (§7.3).

---

## 12. `monitoring_profils_produits`

### 12.1 Constat

> **Recherche exhaustive sur `src/`, `tests/`, `config/`, `docs/`, `scripts/`,
> `database/`, `data/referentiel/` : la chaine `monitoring_profils_produits`
> n'apparait NULLE PART dans le depot.**

### 12.2 Verdict

| Hypothese | Verdict | Justification |
|---|---|---|
| **A. Necessaire au Predictor** | **NON** | Le Predicteur consomme exclusivement `tables_agregees` (contrat P5-A : `produit`, `slot_start`, `nbre_transaction`) et les referentiels **sur fichiers**. `docs/contrat_donnees_ml.md` conclut : « Aucune colonne supplementaire n'est a demander a la base. » |
| **B. Utile au monitoring** | **plausible, non demontre** | Le nom le suggere fortement, mais rien dans le depot ne l'atteste. Aucun module de monitoring ne la reference |
| **C. Utilisee par certaines regles** | **NON** | Les regles de Classe 2 (`src/inference/regles.py`) consomment une **serie journaliere** derivee du meme historique, plus `config/routage_produits.yaml`. Aucune table externe |
| **D. Inutilisee actuellement** | **OUI — verdict retenu** | Zero occurrence dans le code, les tests, la configuration et la documentation |

### 12.3 Recommandation

**Ne pas l'integrer au pipeline ML.** Aucune preuve ne le justifie.

Une reserve : **si** cette table contenait le mapping `produit_id → libelle`
recherche au §5.2, elle deviendrait pertinente — non comme source de donnees
ML, mais comme **referentiel**. Cela ne peut se verifier qu'a l'ouverture de
l'acces. En attendant, ce n'est qu'une hypothese explicitement etiquetee comme
telle, et elle ne fonde aucune decision.

---

## 13. Architecture cible

### 13.1 Schema

```
┌──────────────────────────────────────────────────────────────┐
│ SQL Server                                                   │
│   dbo.monitoring_activite_produits                           │
│   (+ referentiel produit_id → libelle, source a confirmer)   │
└───────────────────────────┬──────────────────────────────────┘
                            │  SQL, pyodbc / SQLAlchemy
┌───────────────────────────▼──────────────────────────────────┐
│ ADAPTATEUR SQL                        (a construire en P8-1) │
│  • se connecte, filtre maille + produits + fenetre 90 j      │
│  • borne haute STRICTE : heure_debut < t                     │
│  • resout produit_id → libelle exact (referentiel)           │
│  • reconstruit slot_start = date_plage + (id - 1) x pas      │
│  • CONTROLE de coherence : heure_debut, heure_fin,           │
│    date_creation (avertissements) ; refus si desaccord       │
│  • NULL → pd.NA (jamais 0) ; nb_transactions → Int32         │
│  • ABANDONNE heure_fin, date_creation, geo, montant          │
└───────────────────────────┬──────────────────────────────────┘
                            │  contrat P5-A : produit, slot_start, nbre_transaction
┌───────────────────────────▼──────────────────────────────────┐
│ HISTORIQUE STANDARDISE   src/inference/contrat_donnees.py    │
│  controle structurel : types, unicite, grille, profondeur    │
│  constate et REFUSE — ne repare jamais                       │
└───────────────────────────┬──────────────────────────────────┘
┌───────────────────────────▼──────────────────────────────────┐
│ preparer_historique()   src/inference/preparation.py (P5-B/D)│
│  grille complete via aggregation.completer_grille()          │
│  masque d'anomalies PAR MAILLE, fraicheur, profondeur        │
└───────────────────────────┬──────────────────────────────────┘
┌───────────────────────────▼──────────────────────────────────┐
│ construire_features()   src/inference/features_inference.py  │
│  temporel + calendaire + lags/rolling/meme-creneau           │
│  47 (15min) / 43 (heure), alignees sur l'artefact            │
└───────────────────────────┬──────────────────────────────────┘
┌───────────────────────────▼──────────────────────────────────┐
│ Predicteur              src/inference/predictor.py           │
│  routage, categorielles gelees, invariant valeur ⇔ statut ok │
└───────────────────────────┬──────────────────────────────────┘
┌───────────────────────────▼──────────────────────────────────┐
│ LightGBM  models/final_15min.txt | models/final_heure.txt     │
└──────────────────────────────────────────────────────────────┘
```

### 13.2 Responsabilites, couche par couche

| Couche | Responsabilite | Interdits |
|---|---|---|
| **SQL Server** | stocker la mesure brute agregee | ne calcule **aucune** feature ; ne complete pas la grille ; ne fait **jamais** `ISNULL(x, 0)` |
| **Adaptateur SQL** | connexion, requete, mapping `produit_id`, reconstruction de `slot_start`, controles de coherence, typage | ne calcule aucune feature ; ne masque aucune anomalie ; ne decide pas de servir ou non |
| **Contrat P5-A** | controle structurel | ne repare rien |
| **Preparation (P5-B/D)** | grille complete, masque, mesures de fraicheur et de profondeur | ne calcule aucune feature ; **ne decide pas** de servir (c'est P5-E) |
| **Features (P5-C)** | 47/43 features via les fonctions d'entrainement | ne lit aucune source |
| **Predicteur** | routage, decision de servir, appel modele | **ne connait pas SQL Server** |
| **LightGBM** | scoring | — |

### 13.3 Le point d'architecture central

> **Le Predicteur ne doit pas connaitre SQL Server — et le code actuel garantit
> deja cette propriete.**

Preuve, `src/inference/predictor.py:582-589` :

```
"aucune table agregee injectee pour la maille {maille!r}. […]
 Le predicteur ne lit AUCUNE source de donnees lui-meme."
```

L'historique est **injecte** au constructeur (`tables_agregees=`,
`historique=`, `referentiel_calendaire=`, `anomalies=`). L'inversion de
dependance est **deja faite**. Brancher SQL Server consiste donc a ajouter une
couche **en amont** qui produit ces objets — **sans toucher au Predicteur**.

C'est la meilleure nouvelle de cet audit : l'architecture cible n'exige aucune
modification du moteur.

---

## 14. Ce qui est deja pret

A **reutiliser tel quel**, sans reecriture :

| Brique | Fichier | Ce qu'elle apporte |
|---|---|---|
| Contrat structurel | `src/inference/contrat_donnees.py` | controle types / unicite / grille / profondeur / fraicheur ; `HISTORIQUE_ML`, `PAS_PAR_MAILLE`, `CRENEAUX_PAR_JOUR` |
| Preparation d'historique | `src/inference/historique.py` | traduction `slot_start ↔ (date, slot)`, bornes **par produit**, troncature au dernier observe ; reutilise `completer_grille()` |
| Preparation P5-D | `src/inference/preparation.py` | masque par maille, fraicheur, profondeur observable, `exiger_historique_servable()` |
| Features d'inference | `src/inference/features_inference.py` | 47/43 features via les fonctions d'entrainement ; controle de couverture calendaire ; verification des NaN |
| Predicteur | `src/inference/predictor.py` | routage, memorisation par `(maille, instant)`, chemin `features=` **ferme** (P7-1) |
| Types du contrat | `src/inference/types.py` | `DemandePrevision` (horizon 1), `ResultatPrevision` (invariant valeur ⇔ statut) |
| Regles Classe 2 | `src/inference/regles.py` | `regle_paie`, `mm7`, `mm56`, besoins d'historique par strategie |
| Routage | `src/models/routage.py` + `config/routage_produits.yaml` | 46 produits, `ProduitInconnu`, validation du registre |
| Modeles geles | `models/final_15min.txt`, `models/final_heure.txt` (+ metadonnees JSON) | 13 et 5 produits ; categorielles figees |
| Referentiels | `data/referentiel/anomalies.csv`, `classes_evenements.csv`, `tarification.csv` ; `data/calendar/*.csv` | anomalies, classes d'evenements, regime tarifaire, calendrier |
| Reagregation | `src/data/reaggregation.py` | 15min → heure / jour, **NA propage** |
| Agregation | `src/data/aggregation.py` | `completer_grille()`, `calculer_slot()`, masque d'anomalies |

**Aucune de ces briques n'est a recreer.** L'integration SQL est un travail
d'adaptateur, pas de refonte.

Reserve sur l'existant : `database/connection.py` **existe mais est vide
(0 octet)**. `scripts/test_sql_connection.py` et `scripts/load_csv_to_sql.py`
visent une base **locale de developpement** (`localhost\SQLEXPRESS`,
`MyWafacash_Dev`, table `raw_transactions` de transactions **unitaires**) —
c'est un chargement du CSV brut, **sans rapport** avec
`monitoring_activite_produits`. Ils ne sont pas reutilisables tels quels, mais
documentent la chaine de connexion ODBC employee sur ce poste
(`ODBC Driver 18 for SQL Server`, `Trusted_Connection`).

---

## 15. Prerequis pour l'acces SQL

Informations manquantes, **listees comme prerequis et non demandees maintenant** :

| # | Prerequis | Criticite | Pourquoi |
|---|---|---|---|
| P-1 | **Mapping `produit_id → libelle exact`** | **BLOQUANT** | Sans lui, aucun routage, aucun encodage categoriel. Les libelles doivent etre restitues au caractere pres (accents, `"Paiment facture"`). Ne peut etre ni devine ni infere (§5.2) |
| P-2 | Acces SQL Server (droits de lecture) | **BLOQUANT** | — |
| P-3 | Serveur / instance | bloquant | — |
| P-4 | Nom de la base | bloquant | — |
| P-5 | Nom qualifie de la table | bloquant | `dbo.monitoring_activite_produits` annonce, a confirmer |
| P-6 | Mode d'authentification | bloquant | `Trusted_Connection` (local) vs SQL auth vs Entra ID ; pilote ODBC disponible |
| P-7 | **Valeurs reelles de `niveau_agregation`** | **haute** | vocabulaire inconnu du depot ; determine scenario A ou B (§6.2) |
| P-8 | Convention de date/heure : timezone, heure locale ou UTC, gestion des bascules | **haute** | l'entrainement est en **local naif** ; un stockage UTC exigerait une conversion, et le contrat **refuse** tout tz-aware |
| P-9 | **Signification exacte de `date_creation`** | moyenne | 4 hypotheses incompatibles (§9.1) ; conditionne tout controle fonde dessus |
| P-10 | Frequence de mise a jour de la table | **haute** | la fraicheur est a **tolerance zero creneau** : si le batch ne garantit pas la fraicheur au creneau pres, la question « refuser ou completer a zero ? » redevient ouverte (deja au point 3 de `contrat_donnees_ml.md` §14) |
| P-11 | La table materialise-t-elle les creneaux a zero ? | **haute** | determine si le controle de grille passe directement (§7.4) |
| P-12 | Semantique des colonnes geographiques | moyenne | si `pay_id`/`region_id`/… decoupent les lignes, un `GROUP BY` national est **obligatoire** pour retrouver le panel d'entrainement (§3) |
| P-13 | `plage_horaire_id` a la maille `heure` : 1-24 ou 1-96 ? | moyenne | §4.3 |
| P-14 | Schema et role de `monitoring_profils_produits` | faible | pourrait porter P-1 (§12.3) |
| P-15 | Historique disponible en base (date la plus ancienne) | moyenne | 90 j sont recommandes ; `mm56` en exige 56 |

Reste en outre ouvert, **anterieur a P8 et non traite ici** : le point **B-1**
de `contrat_donnees_ml.md` — le referentiel religieux s'arrete au
**2026-08-26**, soit **5 jours** a la date de cet audit. Une date non couverte
devient **silencieusement** « jour ordinaire ». Ce point precede l'integration
SQL et n'est pas resolu par elle.

---

## 16. Risques

| # | Risque | Gravite | Detectable ? | Commentaire |
|---|---|---|---|---|
| R-1 | **Timezone** — table en UTC ou tz-aware alors que l'entrainement est en local naif | **haute** | **oui** | `_controler_colonnes` refuse tout `slot_start` tz-aware. Un decalage constant d'une heure serait en revanche **silencieux** si les horodatages restent naifs : tous les profils intra-journaliers seraient decales |
| R-2 | **Changement d'heure** — la source produit 92 ou 100 creneaux un jour de bascule | **haute** | oui | la grille du projet est **rigide a 96 creneaux** ; les creneaux 9-12 des 4 bascules sont mis a `NA` par le referentiel d'anomalies. Une source qui livre 92 ou 100 lignes brise le controle de cardinalite |
| R-3 | **Creneaux manquants** — `GROUP BY` sans zeros materialises | **haute** | **oui** | `_controler_grille` refuse. Mais si la grille est completee trop tot ou trop tard, la derive est silencieuse. Mesure : 48 % de creneaux perdus sur `retrait` |
| R-4 | **Doublons** sur `(produit_id, date_plage, plage_horaire_id)` | **haute** | **oui** | `_controler_unicite` refuse : « un doublon fausse les decalages sans lever d'erreur ». Risque reel si `niveau_agregation` ou une dimension geo n'est pas filtree |
| R-5 | **Retard d'insertion** | **haute** | **oui** | fraicheur P6, tolerance **zero** ⇒ refus. Risque operationnel : **refus frequents** si le batch n'est pas synchrone avec le rythme de prevision (P-10) |
| R-6 | **Mauvais mapping `produit_id`** | **CRITIQUE** | **NON** | Le pire risque de l'integration. Un mapping errone **n'echoue pas** : il predit le produit B avec l'historique du produit A, en chiffres plausibles. Aucun controle du depot ne le detecte. Seule defense : un mapping **fourni**, jamais infere (P-1) |
| R-7 | **Produit inconnu** | moyenne | **oui** | `ProduitInconnu` levee par `router()`. Comportement deja defini |
| R-8 | **Incoherence `heure_debut` / `plage_horaire_id`** | **haute** | oui, si le controle est ecrit | deplace une valeur dans la grille sans lever d'exception en aval (§4.5) |
| R-9 | **Historique insuffisant** | moyenne | **oui** | `_controler_profondeur` + `exiger_historique_servable()`. Attention : la profondeur **observable** n'est pas la profondeur **chargee** (§10.3) |
| R-10 | **Donnees futures** (au-dela de `t - pas`) | **haute** | **oui** | fraicheur, ecart negatif ⇒ **fuite** ⇒ refus. Deja branche (P6-C) |
| R-11 | **`niveau_agregation` incorrect** — melange de mailles dans un meme lot | **haute** | **oui** | provoquerait des doublons (R-4) ou des creneaux desalignes, tous deux refuses. Mais un lot **entierement** de la mauvaise maille passerait le controle d'alignement et serait score par le mauvais modele |
| R-12 | **Totaux horaires SQL incompatibles** — somme SQL ignorant le manquant | moyenne | **NON** | `reagreger()` propage le `NA` ; un `SUM()` SQL l'ignore et produit un total **faussement bas**. Argument fort pour le scenario B (§6.2) |
| R-13 | **Retro-correction de la source** — historique modifie apres une prevision | moyenne | **NON** aujourd'hui | `date_creation` pourrait le detecter (§9.3), sous reserve de P-9 |
| R-14 | **`NULL` interprete comme zero** cote SQL | **haute** | **NON** | Un `ISNULL(x, 0)` detruirait le contrat zero/NaN sans laisser de trace |
| R-15 | **Creneau non clos** — ligne partielle sur le creneau courant | moyenne | oui, via `heure_fin` (§8) | un total partiel ressemble a une baisse d'activite |

**Aucun de ces risques n'a ete corrige.** Ils sont identifies, pas traites.

---

## 17. Prochaine etape recommandee

**P8-1 — Specification de l'adaptateur SQL, sur donnees simulees.**

Tant que P-1 (mapping `produit_id`) et P-2 (acces) manquent, une connexion
reelle est impossible. Mais le travail n'est pas bloque :

1. **Faire remonter les prerequis** du §15 a l'encadrant, en signalant P-1 comme
   bloquant absolu et R-6 comme risque critique **silencieux**.
2. **Specifier** le contrat de l'adaptateur — signature, controles, erreurs —
   sans l'implementer : quelle exception pour un `produit_id` inconnu, pour un
   desaccord `heure_debut`, pour une maille non mappee.
3. **Construire une fixture** reproduisant le schema SQL (les 8 colonnes
   retenues), qui permette de valider l'adaptateur **sans base**, exactement
   comme les tests d'inference existants injectent des tables agregees.
4. **Trancher le point 3 de `contrat_donnees_ml.md` §14** — refus strict ou
   completion a zero — une fois P-10 connu. C'est une decision **metier**, pas
   technique.
5. **Traiter B-1 en priorite** : le referentiel religieux expire le
   **2026-08-26**. Ce point est independant de SQL et arrive dans 5 jours.

Ordre suggere : (1) et (5) d'abord — ils dependent de tiers ; (2) et (3) en
parallele ; (4) a l'obtention des reponses.

---

## Declaration de non-modification

Cet audit n'a produit **aucune** modification :

- aucun fichier de code cree ou modifie ;
- aucun connecteur SQL ecrit ; `database/connection.py` laisse vide, tel quel ;
- `predictor.py`, les features, les modeles et les referentiels intacts ;
- aucun reentrainement lance ; aucun artefact touche ;
- politique de fraicheur P6 **inchangee** ; politique d'anomalies par maille
  **inchangee** ; regles zero/NA **inchangees** ; routage **inchange**.

Seul fichier cree : **le present document**.
