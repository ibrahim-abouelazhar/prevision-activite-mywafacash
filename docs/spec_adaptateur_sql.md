# SPECIFICATION P8-1A — ADAPTATEUR SQL

**Statut : SPECIFICATION SEULE.** Aucun fichier de code, de configuration, de
modele ou d'artefact n'a ete cree ni modifie. Aucun connecteur n'a ete ecrit.
Aucune connexion a SQL Server n'a ete tentee. Ce document est le seul livrable.

**Date :** 2026-08-21 — **Branche :** `pipeline-integration`
**Amont :** [docs/audit_p8_0_source_sql.md](audit_p8_0_source_sql.md) (P8-0),
[docs/contrat_donnees_ml.md](contrat_donnees_ml.md),
[docs/contrat_inference.md](contrat_inference.md)

**Independance :** cette specification ne suppose aucun acces a la base. Tout
ce qui ne peut etre etabli depuis le depot est marque **NON DETERMINE** et
renvoye a un prerequis (§Q) ou a une decision metier (§R).

**Nouveaute par rapport a P8-0 :** la colonne `date_derniere_maj` n'existait pas
dans le schema audite en P8-0. Elle est traitee ici (§J).

---

## A. Objectif de l'adaptateur

### A.1 Enonce

Rendre disponible, pour un instant de prevision `t` et une maille donnee, la
**table agregee du contrat P5-A** — trois colonnes, `produit`, `slot_start`,
`nbre_transaction` — construite depuis `dbo.monitoring_activite_produits`,
**sans qu'aucune couche du moteur d'inference n'ait a connaitre SQL Server**.

### A.2 La propriete d'architecture a preserver

Elle est **deja acquise** et ne doit pas etre perdue. `src/inference/predictor.py`
recoit son historique par injection au constructeur
(`tables_agregees: dict[str, pd.DataFrame]`, ligne 178) et refuse explicitement
de lire quoi que ce soit lui-meme :

> « aucune table agregee injectee pour la maille {maille!r}. […] Le predicteur
> ne lit AUCUNE source de donnees lui-meme. » (`predictor.py:582-589`)

L'inversion de dependance est faite. Brancher SQL Server consiste a **ajouter
une couche en amont** qui fabrique cet objet. **Aucune modification du moteur
n'est requise, ni autorisee, par cette specification.**

### A.3 Ce que l'adaptateur n'est pas

L'adaptateur n'est **ni** un moteur de features, **ni** un reparateur de
donnees, **ni** un decideur de service.

| Il ne fait PAS | Qui le fait | Preuve |
|---|---|---|
| calculer `lag_1`, `lag_96`, `lag_672`, `lag_1344`, `moy_*`, `ect_*`, `moy_meme_creneau_28j` | P5-C `features_inference.py` | `_appliquer_feature_engineering()` appelle les fonctions d'entrainement |
| calculer les variables calendaires et cycliques | P5-C | idem |
| **completer la grille** (creer les creneaux a zero) | P5-B `historique.py` via `aggregation.completer_grille()` | §G.3 |
| appliquer le masque d'anomalies | P5-D `preparation.py` | politique **par maille** |
| decider de servir ou de refuser une prevision | P5-E / `exiger_historique_servable()` | « Ce module ne DECIDE pas de servir ou non » (`historique.py`) |
| reparer, imputer, arrondir, renommer approximativement | **personne** | §L.1 |

### A.4 Le principe directeur, herite du contrat P5-A

> « il ne COMPLETE pas la grille et ne trie pas : il constate et refuse.
> Reparer silencieusement une entree malformee masquerait le defaut de la
> source, qui est justement l'information utile. »
> — `src/inference/contrat_donnees.py`, en-tete

L'adaptateur applique **la meme doctrine, un cran plus en amont** : il refuse
bruyamment plutot que de livrer une table plausible mais fausse.

---

## B. Architecture

### B.1 Position de l'adaptateur

```
┌──────────────────────────────────────────────────────────────┐
│ SQL Server   dbo.monitoring_activite_produits                │
│              + referentiel produit_id -> libelle  (P-1)      │
└───────────────────────────┬──────────────────────────────────┘
                            │  lecture seule
┌───────────────────────────▼──────────────────────────────────┐
│ ADAPTATEUR SQL                              (a construire)   │
│  1. requete : maille + produits + fenetre + borne stricte    │
│  2. resolution produit_id -> libelle EXACT (referentiel)     │
│  3. reconstruction slot_start = date_plage + (id-1) x pas    │
│  4. CONTROLES (§L) : coherence, doublons, futur, types       │
│  5. typage : nb_transactions -> Int32 nullable, NULL -> pd.NA│
│  6. PROJECTION : abandon de toute colonne hors contrat       │
└───────────────────────────┬──────────────────────────────────┘
                            │ contrat P5-A : produit, slot_start, nbre_transaction
┌───────────────────────────▼──────────────────────────────────┐
│ controler_table_agregee()      src/inference/contrat_donnees │
│ preparer_historique()          src/inference/preparation     │
│ construire_features()          src/inference/features_infer. │
│ Predicteur.predire()           src/inference/predictor       │
│ LightGBM  models/final_15min.txt | final_heure.txt           │
└──────────────────────────────────────────────────────────────┘
```

### B.2 Frontiere stricte

La **seule** chose qui franchit la frontiere adaptateur -> moteur est un
`DataFrame` a trois colonnes (§K). Tout le reste — `produit_id`,
`niveau_agregation`, `heure_debut`, `heure_fin`, `date_creation`,
`date_derniere_maj`, dimensions geographiques, `montant_total` — **meurt dans
l'adaptateur**.

### B.3 Les deux formes de sortie selon la classe de produit

Consequence du registre de routage (`config/routage_produits.yaml`, verifie :
46 produits — 13 `lgbm_15min`, 5 `lgbm_heure`, 3 regles `jour`, 25
`hors_perimetre`) :

| Classe | Maille | Consomme le contrat P5-A ? | Destination |
|---|---|---|---|
| Classe 1 ML `15min` (13 produits) | `15min` | **oui** | `tables_agregees={"15min": df}` |
| Classe 1 ML `heure` (5 produits) | `heure` | **oui** | `tables_agregees={"heure": df}` |
| Classe 2 regles (3 produits) | `jour` | **non** — `PAS_PAR_MAILLE` ne contient pas `jour` | serie journaliere, `regles.py` |
| Classe 3 hors perimetre (25) | — | **non** | aucune prevision, jamais route vers zero |

**La maille `jour` est hors du perimetre de cette specification** : le contrat
P5-A l'exclut par construction (`controler_table_agregee` leve `ValueError` sur
`maille="jour"`). Son alimentation devra faire l'objet d'une specification
distincte, dont la fenetre de chargement (56 j pour `mm56`) est neanmoins
couverte par les 90 jours retenus (§H).

---

## C. Contrat d'entree SQL

### C.1 Colonnes retenues

Legende — **Calcul** : la valeur entre dans la construction de la sortie ML.
**Controle** : la valeur sert a un controle de qualite et rien d'autre.
**Sortie** : la colonne franchit-elle la frontiere §B.2 ?

| Colonne | Type SQL | Null. schema | Exigence adaptateur | Type cible pandas | Calcul | Controle | Sortie |
|---|---|---|---|---|---|---|---|
| `date_plage` | `date` | NOT NULL | **obligatoire**, NULL ⇒ refus | `datetime64[ns]` naif, normalise | **oui** | oui | **non** (absorbee dans `slot_start`) |
| `plage_horaire_id` | `int` | NOT NULL | **obligatoire**, NULL ⇒ refus ; domaine §E.4 | `int16` | **oui** | oui | **non** (absorbee) |
| `heure_debut` | `datetime` | NULL | **tolere NULL** ⇒ controles §I sautes, avertissement | `datetime64[ns]` naif | **non** | oui | **non** |
| `heure_fin` | `datetime` | NULL | **tolere NULL** ⇒ controles §I sautes, avertissement | `datetime64[ns]` naif | **non** | oui | **non** |
| `niveau_agregation` | `varchar(20)` | NOT NULL | **obligatoire** ; valeur non mappee ⇒ **refus du lot** (§F) | `str` | **oui** (filtre) | oui | **non** |
| `produit_id` | `int` | NOT NULL | **obligatoire** ; absent du mapping ⇒ **refus** (§D) | `int` | **oui** (jointure) | oui | **non** (remplacee par `produit`) |
| `nb_transactions` | `int` | NOT NULL | **valeur obligatoire, NULL tolere** ⇒ `pd.NA` (§G) | `Int32` nullable | **oui** | oui | **oui** ⇒ `nbre_transaction` |
| `date_creation` | `datetime` | NULL | **tolere NULL** ⇒ controles §J sautes | `datetime64[ns]` naif | **non** | oui | **non** |
| `date_derniere_maj` | `datetime` | NULL | **tolere NULL** ⇒ controles §J sautes | `datetime64[ns]` naif | **non** | oui | **non** |

**Note sur `nb_transactions`.** Le schema la declare `NOT NULL`. L'adaptateur
**ne doit pas s'appuyer sur cette garantie** : si la contrainte evolue, ou si
une jointure introduit un NULL, la regle §G.2 (NULL ⇒ `pd.NA`, jamais 0) doit
s'appliquer sans code supplementaire. Une colonne `NOT NULL` ne coute rien a
traiter comme nullable ; l'inverse est un defaut silencieux.

### C.2 Colonnes ecartees

| Colonne | Type SQL | Traitement | Justification |
|---|---|---|---|
| `pay_id` | `int` NULL | **non selectionnee** dans le `SELECT` | le panel d'entrainement est agrege **nationalement**, sans dimension geographique. **Mais** : elle conditionne la cardinalite des lignes ⇒ §M |
| `region_id` | `int` NULL | idem | idem |
| `ville_id` | `int` NULL | idem | idem |
| `secteur_id` | `int` NULL | idem | idem |
| `montant_total` | `decimal(18,2)` NULL | **non selectionnee** | colonne optionnelle du panel (`agreger_bloc`), **lue par aucune** des 47/43 features des modeles geles |

**Precision importante :** « non selectionnee » signifie absente du `SELECT`
final. Cela **ne dispense pas** du controle de cardinalite du §M : ces quatre
colonnes peuvent decouper les lignes sans jamais apparaitre dans le resultat,
et c'est precisement ce qui rend le risque silencieux.

### C.3 Colonne absente du schema et non demandee

Aucune colonne supplementaire n'est a demander a la base.
`docs/contrat_donnees_ml.md` conclut deja : « Aucune colonne supplementaire
n'est a demander a la base. » En particulier **aucune feature pre-calculee ne
doit etre ajoutee cote SQL** (§O.3).

---

## D. Mapping `produit_id` -> produit

### D.1 Constat : le mapping n'existe pas dans le depot

Recherche exhaustive (P8-0 §5.2, re-verifiee) sur `src/`, `tests/`, `config/`,
`docs/`, `scripts/`, `database/`, `data/referentiel/` : **aucun fichier ne porte
de colonne `produit_id`**. `data/referentiel/` contient `README.md`,
`anomalies.csv`, `classes_evenements.csv`, `tarification.csv` — aucun
referentiel produit.

> ## PREREQUIS BLOQUANT P-1
>
> **Le mapping `produit_id -> libelle exact` doit etre FOURNI par la base ou
> par l'entreprise. Il n'existe pas dans le depot, et il n'est pas inventable.**
>
> Tant qu'il manque, l'adaptateur **ne peut pas etre implemente**, et aucune
> prevision ne peut etre servie depuis SQL Server.

### D.2 Le pipeline est pilote par le LIBELLE, pas par un identifiant

Verifie en quatre points independants :

| Preuve | Fichier | Contenu |
|---|---|---|
| Cle du panel | `src/data/aggregation.py` | `CLE_PANEL = ["produit", "date", "slot"]`, `produit` = texte |
| Registre de routage | `config/routage_produits.yaml` | 46 entrees **indexees par libelle** |
| Niveaux categoriels **geles** | `models/final_15min.txt`, `final_heure.txt` (section `pandas_categorical`) | 13 et 5 libelles textuels, `sorted()` |
| Signature de routage | `src/models/routage.py:172` | `router(produit: str)` |

### D.3 Le libelle doit etre restitue au caractere pres

Les libelles portent accents, espaces internes et **fautes de frappe
historiques**. Extraits verifies du registre :

```
"Paiment facture"                                  (et non "Paiement facture")
"Micro Paiement - Paiement commerçant Emission"
"Micro Paiement - Paiement commerçant Réception"
"mobile to mobile Réception Confrère"
"Virement émis vers un confrère"
"emission cash express"                            (minuscules)
"CMI TO WALLET"                                    (majuscules)
```

`nettoyer_libelles()` ne neutralise que les espaces de bord — **rien d'autre**.
Un libelle approchant produit soit un `ProduitInconnu`, soit — pire — un niveau
categoriel inconnu du modele gele.

**Regle :** le mapping doit restituer la chaine **exacte**, y compris la casse,
les accents et les fautes. Aucune normalisation, aucun `strip()` etendu, aucun
rapprochement approximatif (`fuzzy`, distance d'edition, `LIKE`) n'est autorise.

### D.4 Interdits absolus de reconstruction

**NE JAMAIS inferer le mapping.** Sont explicitement interdits :

- supposer que `produit_id = 1` correspond au premier produit d'une liste ;
- supposer que l'ordre SQL correspond a l'ordre du registre ;
- supposer que l'ordre alphabetique des libelles correspond aux identifiants ;
- reconstruire par `ROW_NUMBER()` ;
- reconstruire par ordre d'apparition dans les donnees ;
- reconstruire par appariement statistique (volumes, profils, correlations).

### D.5 Pourquoi un mauvais mapping est le risque le plus grave du projet

**Un mapping errone n'echoue pas. Il reussit — sur le mauvais produit.**

Chaine de consequences, verifiee contre le code :

1. l'adaptateur livre une table **structurellement parfaite** : trois colonnes,
   types corrects, grille complete, fraicheur nominale ;
2. `controler_table_agregee()` la declare **conforme** — il controle la
   **forme**, jamais la correspondance entre un libelle et la realite qu'il
   designe ;
3. `preparer_historique()` complete et masque **sans rien voir** ;
4. `construire_features()` calcule 47 features **parfaitement coherentes** —
   sur l'historique du produit A ;
5. `router("versement propre")` trouve l'entree, statut `actif`, maille `15min` ;
6. le niveau categoriel `"versement propre"` **existe** dans l'artefact gele :
   aucun desalignement ;
7. LightGBM rend une valeur **plausible** — bon ordre de grandeur, bon profil
   horaire, bonne saisonnalite.

**Aucun controle du depot ne detecte cette situation.** Le resultat est une
prevision credible, livree, exploitee — et attribuee au mauvais produit. Le
mode de defaillance est *silencieux, permanent, et non detectable a posteriori
sans retour au referentiel*.

C'est la raison pour laquelle P-1 est classe **bloquant absolu** et non
« a obtenir plus tard ».

### D.6 Cas de resolution et comportements attendus

| Cas | Comportement | Portee | Deja implemente ? |
|---|---|---|---|
| `produit_id` **absent du mapping** | **REFUS explicite**, exception nommant l'identifiant | **lot** (§L.4) | non — a implementer dans l'adaptateur |
| `produit_id` present, mais **plusieurs libelles** pour un meme id | **REFUS du lot** — mapping ambigu, non arbitrable | lot | non |
| **plusieurs `produit_id`** pour un meme libelle | **NON DETERMINE** — decision D-1 (§R) | — | non |
| Libelle resolu mais **absent du registre** de routage | `ProduitInconnu` | ligne/produit | **oui**, `routage.py:172-182` |
| Produit **connu mais hors perimetre** (25 produits) | aucune prevision ; **jamais route vers zero** | produit | **oui**, `EntreeRoutage.est_servi()` |
| Produit **actif ML** | prevision LightGBM | produit | **oui** |
| Produit **actif par regle** (Classe 2) | serie journaliere, hors contrat P5-A | produit | **oui**, `regles.py` |

### D.7 `monitoring_profils_produits` pourrait-elle porter P-1 ?

Voir §N. **Hypothese non verifiable depuis le depot**, explicitement etiquetee
comme telle, et ne fondant aucune decision.

---

## E. Construction de `slot_start`

### E.1 La convention du projet est confirmee

`src/data/aggregation.calculer_slot()` :

```python
duree_creneau = 1440 // slots_par_jour        # = 15
minutes = horodatage.dt.hour * 60 + horodatage.dt.minute
return (minutes // duree_creneau + 1)          # convention 1-96
```

`config/config.yaml` :

```yaml
grille:
  slots_par_jour: 96      # creneaux de 15 minutes
  convention_slot: "1-96" # 00:00:00 -> slot 1 ; 23:59:59 -> slot 96
```

**CERTAIN.** La convention annoncee par l'encadrant — slot 1 = 00:00,
slot 2 = 00:15, …, slot 96 = 23:45 — **coincide exactement** avec celle du
projet. Aucune nouvelle convention n'est introduite.

### E.2 Semantique de `slot_start`

`slot_start` est le **debut** du creneau ; l'intervalle est
`[slot_start, slot_start + pas[`, avec `pas` donne par
`contrat_donnees.PAS_PAR_MAILLE` = `{"15min": 15 min, "heure": 1 h}`.

Contraintes verifiees a l'execution par `_controler_colonnes` et
`_controler_grille` :

1. type `datetime64[ns]` ;
2. **naif** — un `slot_start` timezone-aware est une **anomalie bloquante** ;
3. aucun `NaT` ;
4. aligne : `(slot_start - slot_start.normalize()) % pas == 0` ;
5. cle `(produit, slot_start)` unique ;
6. grille complete entre min et max **par produit**.

### E.3 Maille `15min` — CERTAIN

```
slot_start = date_plage + (plage_horaire_id - 1) x 15 minutes
```

Reconstruction **exacte et sans perte** : la relation `slot <-> (heure, minute)`
est bijective sur `[1, 96]`.

Sens inverse, deja implemente en P5-B (`historique.py:228`) et **a ne pas
reimplementer** :

```python
date = slot_start.dt.normalize()
slot = (minutes // pas_minutes + 1).astype("int16")
```

### E.4 Maille `heure` — **NON DETERMINE**

Le schema declare `plage_horaire_id int` sans preciser le domaine des lignes
`niveau_agregation = heure`. **Deux conventions sont possibles et le depot ne
permet pas de trancher :**

| Hypothese | Formule | Domaine |
|---|---|---|
| **H1** — l'id est renumerote 1-24 | `slot_start = date_plage + (plage_horaire_id - 1) x 1 h` | `[1, 24]` |
| **H2** — l'id reste en 1-96, seuls les multiples utiles apparaissent | `slot_start = date_plage + (plage_horaire_id - 1) x 15 min`, valide seulement si `(plage_horaire_id - 1) % 4 == 0` | `{1, 5, 9, …, 93}` |

> **NON DETERMINE — prerequis P-13.** Ce qu'il faut obtenir :
> `SELECT DISTINCT plage_horaire_id FROM dbo.monitoring_activite_produits WHERE niveau_agregation = <valeur horaire>`
> assorti de son `MIN`/`MAX`/`COUNT`.

**Comportement exige en attendant :** l'adaptateur doit **refuser** de servir
la maille `heure` tant que la convention n'est pas declaree **explicitement**
en configuration. Aucune detection automatique (« si le max vaut 24 alors
H1 ») : sur un lot ou seules les heures ouvrables apparaissent, un `MAX` de 20
serait compatible avec les deux hypotheses, et le choix serait faux la moitie
du temps.

**Ce qui est CERTAIN pour la maille `heure`, quelle que soit l'hypothese :**
`pas = 1 h`, 24 creneaux/jour, `slot_start` a la minute et la seconde nulles,
et `heure = slot_start.dt.hour` (`historique.py:230`).

### E.5 Source de verite : `(date_plage, plage_horaire_id)`

**`heure_debut` ne doit PAS servir de source pour `slot_start`.** Motif : la
source de verite du couple `(date, slot)` est celle qui correspond a la cle du
panel d'entrainement (`CLE_PANEL`). `heure_debut` est un **temoin redondant**,
utilise pour detecter une incoherence, jamais pour la resoudre (§I).

### E.6 Controles de coherence temporelle

| # | Controle | Formulation | Detecte |
|---|---|---|---|
| E-a | Domaine de l'id | `1 <= plage_horaire_id <= CRENEAUX_PAR_JOUR[maille]` (sous reserve E.4) | numerotation etrangere, ligne d'une autre maille |
| E-b | Accord `heure_debut` | `heure_debut == date_plage + (plage_horaire_id - 1) x pas` | **une des deux colonnes ment** |
| E-c | Ordre | `heure_fin > heure_debut` | ligne corrompue |
| E-d | Duree | `heure_fin - heure_debut == pas` | ligne d'une autre maille, ou `niveau_agregation` errone |
| E-e | Accord `heure_fin` | `heure_fin == date_plage + plage_horaire_id x pas` | numerotation incoherente |
| E-f | Coherence maille/duree | duree observee compatible avec `niveau_agregation` declare | maille mal etiquetee |
| E-g | Alignement | `(slot_start - normalize) % pas == 0` | desalignement |
| E-h | Non-chevauchement | pas de recouvrement d'intervalles pour un meme produit | doublon deguise |

### E.7 Comportement en cas de contradiction : **REFUS, jamais correction**

**Portee recommandee : refus du LOT**, pas de la seule ligne.

Justification, en trois points tires du code :

1. **Doctrine etablie.** `contrat_donnees.py` « constate et refuse » ;
   « reparer silencieusement […] masquerait le defaut de la source, qui est
   justement l'information utile ».
2. **Aucun arbitrage possible.** Un desaccord `heure_debut` / `plage_horaire_id`
   signifie qu'une des deux colonnes ment. Choisir l'une revient a parier sur
   laquelle, **sans preuve**.
3. **Le lot, et non la ligne.** Une incoherence de convention n'est presque
   jamais isolee : elle revele un defaut d'alimentation qui affecte
   vraisemblablement d'autres lignes, y compris des lignes *coherentes en
   apparence*. Ecarter la seule ligne fautive livrerait une grille **trouee** —
   que P5-B completerait a zero (§G.3), transformant une erreur **detectee** en
   faux zero **silencieux**. **C'est exactement l'inverse de l'effet recherche.**

> **DECISION METIER REQUISE — D-2 (§R).** Le point 3 fixe une politique de
> refus large. Son cout operationnel — une seule ligne incoherente bloque toute
> une maille — doit etre valide par l'encadrant. L'alternative (refus de la
> ligne + refus du **produit** concerne, les autres produits restant servis)
> est defendable et moins brutale. **Cette specification recommande le refus du
> lot par defaut** et signale l'alternative sans la choisir.

---

## F. Gestion de `niveau_agregation`

### F.1 Vocabulaire du projet — CERTAIN

| Maille projet | Definie dans | Servie par |
|---|---|---|
| `"15min"` | `PAS_PAR_MAILLE`, `CRENEAUX_PAR_JOUR`, `reaggregation` | `models/final_15min.txt` — 13 produits, 47 features |
| `"heure"` | idem | `models/final_heure.txt` — 5 produits, 43 features |
| `"jour"` | `reaggregation`, `regles.py` | Classe 2 — **hors contrat P5-A** |

`controler_table_agregee(maille="jour")` **leve `ValueError`** par construction.

### F.2 Vocabulaire SQL — **NON DETERMINE**

> Le depot ne permet pas de savoir quelles valeurs de `niveau_agregation` sont
> reellement presentes dans `dbo.monitoring_activite_produits`. Le schema ne
> donne que `varchar(20)`.

Candidats plausibles et mutuellement incompatibles : `'15min'`, `'15MIN'`,
`'15_MIN'`, `'QUART_HEURE'`, `'QH'`, `'HEURE'`, `'HOUR'`, `'H'`, `'JOUR'`,
`'J'`, `'DAY'`…

**Ce qu'il faut obtenir (prerequis P-7) :**
`SELECT niveau_agregation, COUNT(*) FROM dbo.monitoring_activite_produits GROUP BY niveau_agregation`.

### F.3 Mapping explicite, jamais implicite

Le mapping devra etre une **table de correspondance declaree en configuration**,
de forme conceptuelle :

```
<valeur SQL exacte>  ->  <maille projet>
```

Regles non negociables :

| Regle | Motif |
|---|---|
| **Comparaison exacte**, casse comprise | une comparaison insensible a la casse masquerait deux vocabulaires distincts coexistant en base |
| Valeur SQL **inconnue du mapping** ⇒ **REFUS du lot** | §F.4 |
| **Aucun fallback**, aucune maille par defaut, aucune heuristique | §F.4 |
| Une requete = **une seule maille** | conforme a `tables_agregees: dict[maille, DataFrame]` |
| Le filtre `niveau_agregation` est **obligatoire** dans la requete | son absence melange les mailles ⇒ doublons ou desalignement (§M) |

### F.4 Pourquoi une valeur inconnue doit refuser

Un repli silencieux sur une maille par defaut produirait le meme mode de
defaillance que le mauvais mapping produit (§D.5) : un lot **entierement** a la
mauvaise maille **passe** le controle d'alignement de `_controler_grille` — un
creneau horaire est aligne sur un pas de 15 minutes — et serait score par le
**mauvais modele gele**, avec des features calculees sur un pas errone. Chiffres
plausibles, resultat faux, aucune exception.

### F.5 Alimentation directe ou reagregation ? — recommandation

| Scenario | Description | Risque |
|---|---|---|
| **A** — la base porte les trois mailles | l'adaptateur filtre la maille voulue | les totaux horaires SQL doivent coincider avec la somme des 4 creneaux. `reaggregation.reagreger()` **propage le NA** ; un `SUM()` SQL l'**ignore** et produit un total **faussement bas** (R-12, non detectable) |
| **B** — l'adaptateur ne lit que le `15min` et laisse `reagreger()` produire l'heure | **chemin d'entrainement exact** | aucun ecart de convention possible |

> **Recommandation : privilegier le scenario B en V1, meme si A est disponible.**
> Il reutilise la fonction d'entrainement et elimine d'emblee tout ecart de
> convention d'agregation. **Decision a confirmer (D-3, §R)** apres reponse a
> P-7 et P-11.

---

## G. Gestion de `nb_transactions`

### G.1 Chaine de typage — CERTAIN

```
SQL int  ->  pandas Int32 nullable  ->  contrat nbre_transaction  ->  float32 (LightGBM)
```

| Etape | Type | Preuve |
|---|---|---|
| Contrat P5-A | entier ou flottant, `>= 0`, nullable | `_controler_colonnes` : refus si non numerique, refus si negatif |
| Grille completee | **`Int32` nullable** | `historique.py:452` ; `aggregation.completer_grille()` |
| Matrice LightGBM | `float32`, `pd.NA -> np.nan` | `lightgbm_model._matrice` |

**Type de sortie exige de l'adaptateur : `Int32` (pandas nullable).**

**Interdits :**

- `int64` **non nullable** : ne peut pas porter `pd.NA` — le contrat zero/NaN
  serait detruit a la conversion ;
- `float64` : ferait passer un NA d'entree pour un NaN de calcul, et — **fait
  verifie a l'execution** — `astype("Int32")` sur un float non entier leve un
  `TypeError` brut (`cannot safely cast non-equivalent object to int32`) depuis
  `historique.py:452`, c'est-a-dire une erreur **technique illisible** au lieu
  d'un refus contractuel explicite. L'adaptateur doit donc typer en `Int32`
  **lui-meme**, et refuser proprement en amont.

### G.2 Regle NULL — absolue

| Cas SQL | Valeur pandas | Interdit |
|---|---|---|
| `nb_transactions = 0` (vrai zero observe) | `0` | — |
| `nb_transactions IS NULL` | **`pd.NA`** | `ISNULL(x, 0)` cote SQL ; `COALESCE(x, 0)` ; `fillna(0)` dans l'adaptateur |
| ligne **absente** | **rien** — aucune ligne creee | fabriquer la ligne (§G.3) |

Les trois cas sont **distincts** et ne doivent jamais etre confondus :

| Cas | Sens | Traitement |
|---|---|---|
| **A** — creneau reellement sans transaction | `0` | la grille le **CREE** (P5-B) |
| **B** — valeur inconnue (incident, retard) | `pd.NA` | la grille le **PRESERVE** : entre en NA, ressort en NA |
| **C** — avant la premiere observation du produit | rien | la grille **ne descend pas** sous la premiere observation |

> Un `ISNULL(x, 0)` cote SQL serait une **faute de contrat non detectable**
> (risque R-14) : il transforme un incident en activite nulle mesuree, et
> aucune couche en aval ne peut plus distinguer les deux.

### G.3 L'adaptateur ne complete PAS la grille

**Interdiction stricte.** L'adaptateur livre la table agregee **creuse**, telle
que la source la rend. La completion est la responsabilite de **P5-B**
(`src/inference/historique.py`), qui appelle `aggregation.completer_grille()` —
**la fonction d'entrainement elle-meme**.

Trois raisons, toutes verifiees :

1. **Les bornes sont PAR PRODUIT.** P5-B choisit `_bornes_produit()` produit par
   produit, parce que les produits naissent a des dates differentes. Une
   completion globale dans l'adaptateur **inventerait des zeros sur des periodes
   ou le produit n'existait pas** (cas C).
2. **La troncature au dernier observe.** `_tronquer_au_dernier_observe()` borne
   le remplissage a zero au dernier creneau reellement observe. C'est la
   **seule defense** contre la confusion A/B : « le retard se voit au BORD, pas
   au milieu ». Completer en amont detruirait ce bord.
3. **Bit pour bit.** P5-B revendique reutiliser le remplissage, le controle de
   cardinalite et le typage de l'entrainement « bit pour bit ». Un second chemin
   de completion reintroduirait une divergence possible.

**Consequence attendue et normale :** la table livree par l'adaptateur sera
**creuse** et ne passerait **pas** `_controler_grille` si on l'y soumettait
directement. Ce n'est pas un defaut — mesure citee : sur `retrait`, le produit
le plus dense, un `GROUP BY` ne rend que **28 541 lignes sur 55 008**, soit
**48 % de creneaux perdus**. C'est `preparer_historique()` qui complete **puis**
controle.

> **NON DETERMINE (P-11) :** la table SQL materialise-t-elle les creneaux a
> zero ? Si oui, la table arrive deja dense — tant mieux, rien ne change. Si
> non, P5-B fait le travail. **Dans les deux cas, aucune regle n'est modifiee**
> et l'adaptateur se comporte identiquement.

### G.4 Valeurs negatives

`_controler_colonnes` refuse deja : « `nbre_transaction` contient des valeurs
negatives ».

**Comportement exige de l'adaptateur : REFUS explicite, en amont.** Motifs :

- un comptage de transactions negatif est **impossible par nature** ; il revele
  un defaut d'alimentation (annulations comptees en negatif ? delta au lieu
  d'un cumul ? erreur de signe ?) ;
- **ne jamais** ecreter a zero (`clip(0)`) : ce serait fabriquer un vrai zero a
  partir d'une donnee corrompue — la faute du §G.2 sous une autre forme ;
- **ne jamais** convertir en `pd.NA` : ce serait requalifier une corruption en
  simple inconnue, masquant le defaut de la source.

Portee : **refus du lot**, meme raisonnement qu'au §E.7.

> **DECISION METIER SIGNALEE — D-4 (§R).** Si l'entreprise confirme que les
> annulations sont legitimement comptees en negatif dans cette table, alors la
> semantique de `nb_transactions` differe de celle du panel d'entrainement, et
> **la question depasse l'adaptateur** : elle remettrait en cause la
> comparabilite entre la source d'inference et la source d'entrainement. A ne
> pas trancher techniquement.

---

## H. Fenetre historique

### H.1 Politique en vigueur — rappel, non modifiee

| Contrainte | Valeur | Source |
|---|---|---|
| Horizon | **1 uniquement** | `types.DemandePrevision.__post_init__` |
| Historique **calculable** | 14 j (`15min`), 7 j (`heure`) | `HISTORIQUE_ML[maille]["jours_calculables"]` |
| Historique **contractuel** | **28 jours** (les deux mailles) | `jours_contractuels` |
| Chargement **recommande** | **90 jours** | `jours_recommandes` |
| Fraicheur | **tolerance zero creneau** | `preparation._controler_fraicheur` (P6-C) |

### H.2 Bornes exigees

Pour une prevision de l'instant `t` a la maille `m` (pas `p`) :

| Borne | Valeur | Inclusivite | Motif |
|---|---|---|---|
| **basse** | `normalize(t) - 90 jours` | **inclusive** | on charge des journees entieres ; la borne basse n'a pas besoin d'etre fine, la marge est deja large |
| **haute** | `t` | **STRICTEMENT EXCLUSIVE** | anti-fuite — §H.3 |

Formulation exigee, en termes du contrat :

```
slot_start < instant_prevu          # STRICT, jamais <=
```

Le dernier creneau **autorise et exige** est donc `t - p`.

### H.3 Pourquoi la borne haute doit etre stricte

Deux fautes distinctes seraient commises en incluant `t` :

1. **Fuite de la cible.** `lag_1` deviendrait la valeur meme que l'on cherche a
   predire.
2. **Creneau non clos.** A l'instant `t`, le creneau `[t, t+p[` n'est **pas
   termine**. Sa valeur, si elle existe, est un **total partiel** — donc un
   faux nombre bas, pas une inconnue. C'est precisement la confusion que le
   contrat zero/NA interdit.

Le controle est **deja branche** cote moteur : `_controler_fraicheur` refuse
tout `slot_start > t - p` (« Predire en lisant la cible est une fuite ») et
refuse aussi tout retard (« derniere observation […] creneau(x) de retard »).
**Tolerance zero dans les deux sens.** L'adaptateur ne remplace pas ce
controle : il evite de lui livrer des donnees qu'il devrait refuser.

### H.4 Sur quelle colonne appliquer la borne haute

**Sur `slot_start` reconstruit**, c'est-a-dire sur `(date_plage, plage_horaire_id)`
— la source de verite (§E.5).

`heure_debut` peut servir a **pre-filtrer** cote SQL pour reduire le volume
transfere, mais le filtre **faisant foi** s'applique apres reconstruction, dans
l'adaptateur. Motif : si `heure_debut` est incoherente (§I), un filtre SQL fonde
sur elle laisserait passer ou eliminerait les mauvaises lignes, **avant** que le
controle de coherence ait pu s'exercer.

### H.5 Pourquoi 90 jours alors que 28 suffisent contractuellement

**28 jours est un seuil a VERIFIER, pas une quantite a CHARGER.** Quatre motifs,
cumulatifs :

1. **La contrainte dominante est `moy_meme_creneau_28j`** — 28,01 j a 15 min,
   28,04 j a l'heure — et non le lag le plus long (`lag_1344` = 14 j). Charger
   exactement 28 jours donnerait une fenetre **tout juste** pleine, sans marge.
2. **Le masquage d'anomalies retire des observations sans retirer de lignes.**
   La politique `15min` masque `{confirme, provisoire}` : des valeurs deviennent
   `NA` **a l'interieur** de la fenetre. La profondeur **observable** n'est pas
   la profondeur **chargee** — `_profondeur_observable()` compte les creneaux
   *renseignes*. Charger 90 jours bruts ne garantit donc pas 28 jours
   observables ; c'est `exiger_historique_servable()` qui tranche.
3. **Absorber un retard de la source.** Avec 28 jours pile, un retard d'un seul
   jour ferait passer un produit **sous** le seuil contractuel et refuserait la
   prevision. 90 jours absorbent plusieurs jours de retard.
4. **Fenetre de chargement unique.** 90 jours couvrent aussi la Classe 2, dont
   `mm56` exige **56 jours**. Une seule politique de chargement pour tout le
   systeme.

**Pourquoi pas davantage ?** Au-dela de 28 j + marge, **aucune feature ne lit
plus loin** (lag maximal = 14 j). Une fenetre plus large augmenterait le cout
SQL sans aucun gain de qualite.

### H.6 Ce que l'adaptateur ne fait pas avec la fenetre

Il **ne juge pas** si l'historique obtenu est suffisant. Il charge, controle la
forme, et livre. Le verdict de profondeur appartient a `_controler_profondeur`
(P5-A), `_profondeur_observable` (P5-D) et `exiger_historique_servable()`
(P5-E), qui disposent du contexte d'appel.

Un historique court **n'est pas une erreur de l'adaptateur** : c'est un constat
a transmettre.

---

## I. Controles `heure_debut` / `heure_fin`

### I.1 Statut de ces colonnes

**Ce ne sont PAS des features, et elles ne doivent jamais le devenir.**

- `heure_debut` est **redondante** avec `(date_plage, plage_horaire_id)` ;
- `heure_fin` est **entierement derivable** : le contrat definit le creneau
  comme `[slot_start, slot_start + pas[` ;
- au mieux elles seraient une constante par maille, au pire un duplicata
  deterministe de `slot_start`, deja encode par les variables temporelles ;
- **aucun modele gele ne les connait** (listes de 47 / 43 features figees).

Leur valeur est ailleurs : **deux representations independantes du meme instant
permettent de detecter une erreur d'alimentation que ni l'une ni l'autre ne
revelerait seule.** C'est la seule raison de les transporter jusqu'a
l'adaptateur — et de les abandonner ensuite.

### I.2 Tableau des controles

| # | Controle | Formulation | Detecte | Gravite |
|---|---|---|---|---|
| I-1 | Accord debut | `heure_debut == date_plage + (plage_horaire_id - 1) x pas` | une des deux colonnes ment | **BLOQUANT** (lot) |
| I-2 | Ordre | `heure_fin > heure_debut` | ligne corrompue | **BLOQUANT** (lot) |
| I-3 | Duree | `heure_fin - heure_debut == pas` | maille mal etiquetee, melange de mailles | **BLOQUANT** (lot) |
| I-4 | Accord fin | `heure_fin == date_plage + plage_horaire_id x pas` | numerotation incoherente | **BLOQUANT** (lot) |
| I-5 | Coherence `niveau_agregation` / duree | duree observee == `PAS_PAR_MAILLE[maille_mappee]` | valeur de `niveau_agregation` erronee | **BLOQUANT** (lot) |
| I-6 | **Creneau non clos** | `heure_fin > t` (instant de prevision) | ligne **partielle** : total en cours d'accumulation | **BLOQUANT** — §I.3 |
| I-7 | Non-chevauchement | intervalles disjoints par produit | doublon deguise | **BLOQUANT** (lot) |
| I-8 | `heure_debut` ou `heure_fin` NULL | test de nullite | colonne non alimentee | **AVERTISSEMENT** — §I.4 |
| I-9 | Fuseau | `heure_debut`/`heure_fin` tz-aware | source en UTC ou tz-aware | **BLOQUANT** — §I.5 |

### I.3 Le controle I-6 est le seul qui apporte une information nouvelle

`slot_start` seul ne peut pas dire si un creneau est **clos**. `heure_fin`, si.

Un creneau non clos livre un **total partiel** — un nombre bas, plausible, qui
ressemble a une baisse d'activite et non a une donnee manquante. Ce n'est ni un
vrai zero (cas A) ni une inconnue franche (cas B) : c'est la **troisieme
categorie que le contrat n'a pas de moyen de representer**. D'ou le caractere
bloquant.

En pratique, la borne stricte du §H.2 (`slot_start < t`) elimine deja le cas
nominal. I-6 attrape le cas residuel : un `heure_fin` posterieur a `t` alors que
`slot_start` lui est anterieur — c'est-a-dire une **incoherence de duree** deja
attrapee par I-3, mais dont l'interpretation operationnelle differe et merite un
message distinct.

### I.4 Colonnes NULL : avertissement, pas refus

Le schema declare `heure_debut` et `heure_fin` **nullable**. Un NULL n'est donc
pas une violation de schema.

**Comportement exige :** les controles I-1 a I-7 qui en dependent sont **sautes**
pour cette ligne, et un **avertissement** est emis, compte a l'appui.

Motif : ces colonnes sont des **temoins**, pas des sources. Leur absence degrade
la capacite de detection — elle ne rend pas la donnee fausse. Refuser un lot
parce qu'un temoin est absent reviendrait a exiger davantage de la source pour
le controle que pour le calcul.

> **Reserve a signaler a l'encadrant :** si `heure_debut` est NULL sur une
> **fraction importante** du lot, le controle I-1 — la seule defense contre une
> erreur de numerotation de creneau (risque R-8) — devient inoperant. Un seuil
> d'alerte (par exemple : avertissement fort au-dela de X % de NULL) releve
> d'une **decision operationnelle** et n'est pas fixe ici (D-10).

### I.5 Fuseau horaire

**L'entrainement est en heure locale NAIVE.** `_controler_colonnes` refuse tout
`slot_start` timezone-aware :

> « `slot_start` est timezone-aware ({tz}) alors que l'entrainement utilise des
> horodatages naifs en heure locale »

Les deux bascules horaires annuelles sont neutralisees **par le masque
d'anomalies**, pas par un fuseau (`data/referentiel/anomalies.csv`).

**Regle pour l'adaptateur :** toute valeur temporelle lue doit etre **naive**.

- Si le pilote ODBC rend des valeurs tz-aware ⇒ **refus**, pas de conversion
  automatique.
- Si la base stocke en **UTC** ⇒ une conversion vers l'heure locale serait
  necessaire, et elle constitue une **decision metier** (D-5, §R), pas un choix
  technique de l'adaptateur.

> **Risque silencieux R-1 a signaler :** un decalage **constant** d'une heure
> entre la source et l'entrainement resterait **totalement invisible** si les
> horodatages restent naifs. Aucun controle ne le detecte : tous les profils
> intra-journaliers seraient decales d'un bloc, et les previsions resteraient
> plausibles. **Seule defense : la confirmation explicite du prerequis P-8.**

---

## J. Gestion de `date_creation` / `date_derniere_maj`

### J.1 Statut commun : METADONNEES TECHNIQUES

> **Ces deux colonnes ne sont PAS des features ML, et ne doivent jamais le
> devenir.**

Trois raisons, valables pour l'une comme pour l'autre :

1. **Aucun modele gele ne les connait.** `final_15min.txt` (47 features) et
   `final_heure.txt` (43) ont leurs listes **figees**. Les ajouter exigerait un
   reentrainement — hors perimetre, et non demande.
2. **Elles n'existent pas a l'entrainement.** Le panel provient d'un CSV de
   transactions unitaires, pas d'une table SQL. **Aucune valeur historique
   n'existe**, donc aucun apprentissage n'est possible.
3. **Elles sont anticausales par nature.** Une date d'insertion correle avec le
   moment de la **prevision**, pas avec l'**activite**. Ce serait une fuite
   technique deguisee.

Elles relevent de la meme famille que le **statut d'anomalie**
(`confirme` / `provisoire`) : une metadonnee **de qualite**, qui pilote un
controle sans jamais entrer dans le vecteur.

### J.2 Elles ne remplacent PAS la fraicheur P6

**La politique de fraicheur P6 n'est pas modifiee par cette specification.**

Elle reste **metier**, fondee sur les creneaux reellement observes :

```
slot_start < instant_prevu          tolerance ZERO creneau
```

retard ⇒ refus ; fuite ⇒ refus (`preparation._controler_fraicheur`, branche
dans `predictor.py` depuis P6-C).

Les deux notions sont **orthogonales** :

| Situation | Fraicheur P6 (temps metier) | Metadonnee (temps technique) |
|---|---|---|
| ligne fraiche, inseree il y a 3 s | **conforme** | alerterait : lot peut-etre en cours d'ecriture |
| ligne ancienne reinseree aujourd'hui | **ne voit rien** | detecterait une retro-correction |
| ligne en retard d'un creneau | **refuse** | ne dirait rien |

Une metadonnee technique est donc un controle **supplementaire**, place **en
amont** du contrat P5-A, **hors du chemin du Predicteur**. Jamais un substitut.

### J.3 `date_creation`

| Attribut | Valeur |
|---|---|
| **Role declare** | moment de creation/insertion de la ligne (confirme par l'encadrant) |
| **Type SQL** | `datetime` NULL |
| **Type pandas** | `datetime64[ns]`, **naif** (§I.5) |
| **Nullable** | **oui** ⇒ controles dependants sautes, avertissement |
| **Usage adaptateur** | controle de qualite de source, **avertissement** |
| **Conservation** | dans l'adaptateur uniquement |
| **Sortie ML** | **SUPPRIMEE** avant transmission |
| **Feature** | **JAMAIS** |

### J.4 `date_derniere_maj`

| Attribut | Valeur |
|---|---|
| **Role declare** | moment de la derniere mise a jour de la ligne (confirme par l'encadrant) |
| **Type SQL** | `datetime` NULL (colonne **a ajouter**, absente du schema initial) |
| **Type pandas** | `datetime64[ns]`, **naif** |
| **Nullable** | **oui** ⇒ controles dependants sautes, avertissement |
| **Usage adaptateur** | controle de qualite, detection de retro-correction, **avertissement** |
| **Conservation** | dans l'adaptateur uniquement |
| **Sortie ML** | **SUPPRIMEE** avant transmission |
| **Feature** | **JAMAIS** |

> ### AVERTISSEMENT EXPLICITE — comportement reel non verifie
>
> **NE PAS SUPPOSER que `date_derniere_maj` est automatiquement mise a jour par
> SQL Server.** SQL Server **ne** met **pas** a jour une colonne `datetime`
> automatiquement : cela exige soit un `DEFAULT` (qui ne joue qu'a l'`INSERT`),
> soit un **trigger `AFTER UPDATE`**, soit une ecriture explicite par le batch
> d'alimentation.
>
> **Trois comportements sont possibles et mutuellement incompatibles :**
>
> | Hypothese | Consequence |
> |---|---|
> | mise a jour par trigger a chaque `UPDATE` | la colonne est fiable : tout controle de retro-correction fonctionne |
> | posee a l'`INSERT` puis jamais retouchee | elle **duplique** `date_creation` et ne detecte **rien** |
> | jamais alimentee (toujours NULL) | tous les controles §J.6 sont inoperants |
>
> **Le comportement reel devra etre verifie a l'ouverture de l'acces
> (prerequis P-16).** Tant qu'il n'est pas etabli, **aucun controle bloquant**
> ne doit reposer sur cette colonne.

### J.5 Ce qui n'est pas etabli sur `date_creation`

Meme si l'encadrant a confirme la **semantique voulue**, le depot ne permet pas
de verifier le comportement **effectif**. Hypotheses residuelles (P8-0 §9.1),
qui ne s'excluent pas de la confirmation recue :

- valeur posee **par lot** — identique pour des milliers de lignes, donc sans
  resolution utile ;
- valeur **retroactive** lors d'un rechargement d'historique — auquel cas elle
  ne dit rien de la fraicheur reelle.

**Consequence :** tout controle fonde sur `date_creation` reste en
**avertissement** tant que P-9 n'est pas confirme.

### J.6 Controles possibles

Tous en **AVERTISSEMENT** en V1 (§J.7).

| # | Controle | Formulation | Detecte | Depend de |
|---|---|---|---|---|
| J-1 | Ordre des metadonnees | `date_derniere_maj >= date_creation` | corruption, horloges incoherentes, colonnes inversees | P-16 |
| J-2 | Creation non future | `date_creation <= maintenant` | horloge serveur decalee, **fuseau different** de `date_plage` | P-9 |
| J-3 | Maj non future | `date_derniere_maj <= maintenant` | idem | P-16 |
| J-4 | Ligne anti-datee | `date_creation >= heure_debut` | ligne creee **avant que le creneau existe** — incoherence grave | P-9 |
| J-5 | **Retard d'insertion** | `date_creation - heure_fin` | latence reelle du batch d'agregation, **mesurable et surveillable** | P-9 |
| J-6 | **Retard de mise a jour** | `date_derniere_maj - heure_fin` | latence de correction | P-16 |
| J-7 | **Ligne ancienne recemment modifiee** | `date_derniere_maj` recente **ET** `slot_start` ancien | **RETRO-CORRECTION** — §J.8 | P-16 |
| J-8 | Homogeneite du lot | dispersion de `date_creation` sur un meme `date_plage` | **lot partiel** : une partie de la journee inseree, l'autre non | P-9 |
| J-9 | Lot en cours d'ecriture | `max(date_creation)` tres proche de `maintenant` | lecture pendant l'ecriture du batch | P-9, P-10 |

### J.7 Pourquoi avertissement et non refus

Deux raisons :

1. **Le comportement des colonnes n'est pas etabli** (§J.4, §J.5). Faire
   dependre un refus d'une colonne dont on ignore si elle est alimentee
   produirait soit des refus massifs injustifies, soit un faux sentiment de
   securite.
2. **Ce sont des metadonnees de qualite, pas des donnees.** Une valeur de
   metadonnee incoherente ne rend pas `nb_transactions` faux — elle signale un
   doute. Le contrat P5-A refuse sur la **forme des donnees** ; il n'a pas
   vocation a refuser sur la sante du batch d'alimentation.

**Exception a signaler :** J-4 (`date_creation < heure_debut`) decrit une
situation **logiquement impossible** — une ligne creee avant l'existence du
creneau qu'elle decrit. On peut defendre un refus. **Mais** l'hypothese
« valeur retroactive lors d'un rechargement » (§J.5) la rendrait normale.
**DECISION METIER D-6 (§R).**

### J.8 J-7 est le controle le plus interessant en production

**La retro-correction n'est visible par aucun controle actuel.**

Situation : une prevision a ete servie hier a partir d'un historique donne.
Cette nuit, la source **corrige** des lignes anciennes. Aujourd'hui, le meme
`slot_start` porte une valeur differente.

Consequences :

- la prevision d'hier n'est **plus reproductible** — l'historique a change sous
  nos pieds ;
- tout backtest ou toute analyse d'ecart compare une prevision a une realite
  **qui n'est plus celle sur laquelle elle a ete faite** ;
- **P6 ne voit rien** : la fraicheur metier est parfaite, les creneaux sont tous
  la, aux bonnes places.

`date_derniere_maj` est **le seul moyen** de le detecter — **sous reserve
absolue** que la colonne soit reellement alimentee lors des `UPDATE` (P-16).

> **Recommandation :** en V1, **journaliser** ce constat (nombre de lignes
> modifiees apres coup, amplitude temporelle) sans bloquer. C'est une capacite
> d'observabilite nouvelle, a exploiter une fois sa fiabilite etablie.

### J.9 Suppression avant transmission

Les deux colonnes sont **projetees hors** du DataFrame avant que quoi que ce
soit ne franchisse la frontiere §B.2. Le contrat P5-A n'accepte que trois
colonnes ; toute colonne supplementaire serait, au mieux, ignoree — et au pire,
transportee jusqu'a un endroit ou elle n'a rien a faire.

---

## K. Contrat de sortie ML

### K.1 Forme exacte

L'adaptateur produit un objet directement injectable :

```
tables_agregees = {"15min": <DataFrame>}
tables_agregees = {"heure": <DataFrame>}
```

**Une maille par entree.** Jamais de melange dans un meme DataFrame.

### K.2 Les trois colonnes — et rien d'autre

Noms definis dans `src/inference/contrat_donnees.py` (constantes
`COLONNE_PRODUIT`, `COLONNE_INSTANT`, `COLONNE_CIBLE`) :

| Colonne | Type exige | Contraintes verifiees en aval |
|---|---|---|
| `produit` | **chaine de caracteres** (`object`/`str`) | libelle **exact** du registre ; **jamais `category`** — `completer_grille` trie les produits, et trier un `category` suit l'ordre des **CODES**, pas l'ordre alphabetique (P5-A §11.5). P5-B force `astype(str)` (`historique.py:446`), mais l'adaptateur ne doit pas s'en remettre a cette correction |
| `slot_start` | **`datetime64[ns]`, timezone-NAIVE** | pas de `NaT` ; aligne sur `PAS_PAR_MAILLE[maille]` ; tz-aware ⇒ **refus** |
| `nbre_transaction` | **`Int32` nullable** (pandas) | `>= 0` ou `pd.NA` ; jamais `int64`, jamais `float64` (§G.1) |

**Nom de la cible : `nbre_transaction`, SANS « s » final.** C'est le nom du
**contrat d'inference**. Le panel d'entrainement, lui, utilise
`nb_transactions` **avec** « s ». La traduction est faite **une seule fois**,
dans `src/inference/historique.py` (`COLONNE_CIBLE_PANEL = "nb_transactions"`).

> **L'adaptateur ne doit PAS refaire cette traduction.** Il livre
> `nbre_transaction` ; P5-B renomme.

### K.3 Colonnes explicitement interdites en sortie

**Aucune feature ML ne doit apparaitre.** Ne doivent **jamais** franchir la
frontiere :

`date_creation`, `date_derniere_maj`, `heure_debut`, `heure_fin`, `produit_id`,
`niveau_agregation`, `date_plage`, `plage_horaire_id`, `pay_id`, `region_id`,
`ville_id`, `secteur_id`, `montant_total`, et **toute** variable de type
`lag_*`, `moy_*`, `ect_*`, `moy_meme_creneau_28j`, calendaire ou cyclique.

### K.4 Autres proprietes de sortie

| Propriete | Exigence | Motif |
|---|---|---|
| **Index** | `RangeIndex` a plat (`reset_index(drop=True)`) | P5-B reindexe de toute facon, mais un index porteur de sens serait perdu silencieusement |
| **Tri** | non exige — P5-B trie par `(produit, slot_start)` | trier n'est pas nuisible ; ne pas s'y fier non plus |
| **Table creuse** | **attendu et normal** | §G.3 |
| **Table vide** | **autorisee en sortie**, mais `controler_table_agregee` la refusera (« table agregee vide ») | l'adaptateur constate, il ne decide pas |
| **Doublons** | **interdits** — `(produit, slot_start)` unique | §L.2 |

### K.5 Ce que l'adaptateur retourne en plus du DataFrame

Par symetrie avec `RapportContrat`, `RapportHistorique` et `RapportPreparation`,
l'adaptateur devrait rendre **un couple** : la table **et** un rapport portant
les avertissements (§J), les compteurs (lignes lues, lignes refusees, NULL
rencontres, produits resolus) et les mesures de latence.

**Motif :** le systeme distingue partout ce qui **constate** de ce qui
**decide**. Un rapport permet a la couche appelante de journaliser et d'alerter
sans que l'adaptateur ait a choisir a sa place.

---

## K-bis. Signature conceptuelle de l'adaptateur

> **CETTE FONCTION N'EST PAS CODEE.** Ce qui suit est une definition
> d'interface, pas une implementation.

### K-bis.1 Forme

```
charger_historique(
    instant_prevu,
    maille,
    produits,
    jours = 90,
) -> (table_agregee, rapport_adaptateur)
```

### K-bis.2 Parametres

| Parametre | Type | Valeurs attendues | Responsabilite | Obligatoire |
|---|---|---|---|---|
| `instant_prevu` | `pandas.Timestamp` **naif** | l'instant `t` a prevoir ; doit etre **aligne** sur `PAS_PAR_MAILLE[maille]` | fixe la **borne haute stricte** `slot_start < t` (§H.2) et alimente les controles I-6, J-2, J-3 | **oui** |
| `maille` | `str` | **exactement** `"15min"` ou `"heure"` ; `"jour"` ⇒ `ValueError` (hors contrat P5-A, §B.3) | choisit le pas, le domaine de `plage_horaire_id`, la valeur de `niveau_agregation` a filtrer, et la cle du dict de sortie | **oui** |
| `produits` | `Sequence[str]` de **libelles** | libelles **exacts** du registre ; **jamais des `produit_id`** — l'appelant raisonne en libelles, comme tout le pipeline (§D.2) | l'adaptateur les traduit **en interne** en `produit_id` via le referentiel P-1 pour construire le `WHERE` | **oui** — voir K-bis.3 |
| `jours` | `int` | defaut **90** = `HISTORIQUE_ML[maille]["jours_recommandes"]` ; `> 0` | fixe la borne basse `normalize(t) - jours` (§H.2, §H.5) | non |

### K-bis.3 Pourquoi `produits` est obligatoire et non optionnel

Un defaut « tous les produits » serait dangereux : il ferait dependre le
perimetre servi du **contenu de la base** plutot que du **registre de routage**.
Un produit nouvellement apparu en base serait alors charge, puis refuse
tardivement par `router()` — ou pire, s'il portait par hasard un libelle connu,
servi sans avoir jamais ete valide.

**Le perimetre est une decision du registre, pas de la source.** L'appelant doit
l'expliciter.

### K-bis.4 Valeur de retour

| Element | Type | Contenu |
|---|---|---|
| `table_agregee` | `pandas.DataFrame` | **exactement** les 3 colonnes du §K.2, table **creuse**, index a plat |
| `rapport_adaptateur` | objet de rapport **gele** (`frozen`) | avertissements (§J), compteurs (lignes lues / refusees / NULL / produits resolus), latences mesurees (J-5, J-6) |

**Ce que la fonction ne retourne PAS :** aucun statut « servable / non
servable », aucun verdict de profondeur, aucune feature. Ce sont des decisions
de P5-D / P5-E (§H.6, §O.2).

### K-bis.5 Exceptions

| Exception | Quand | Portee |
|---|---|---|
| `ValueError` | `maille` inconnue ou `"jour"` ; `jours <= 0` ; `instant_prevu` non aligne | appel |
| `TypeError` | `instant_prevu` n'est pas un `pandas.Timestamp` (symetrique de `construire_historique`) | appel |
| `DonneesInvalides` | tout controle **BLOQUANT** du §L.2 : incoherence, doublon, futur, negatif, tz-aware, maille non mappee | lot |
| `ProduitInconnu` | libelle resolu mais absent du registre de routage | produit |
| **NON DETERMINE** | incident **technique** : connexion, pilote, requete, referentiel P-1 introuvable | — voir **D-7** (§R) : aucune exception d'acces aux donnees n'existe aujourd'hui dans `exceptions.py` |

### K-bis.6 Partage des responsabilites, resume

| Appartient a l'adaptateur | Appartient au moteur d'inference |
|---|---|
| connexion, requete, fenetre, borne stricte | completion de la grille (P5-B) |
| resolution `produit_id -> libelle` | masque d'anomalies (P5-D) |
| reconstruction de `slot_start` | calcul des 47/43 features (P5-C) |
| controles de coherence de **source** (§I, §J, §M) | controles **structurels** du contrat (P5-A) |
| typage `Int32`, `NULL -> pd.NA` | traduction `nbre_transaction -> nb_transactions` |
| projection sur 3 colonnes | routage, decision de servir, scoring |

---

## L. Controles qualite — checklist avant sortie

### L.1 Principe

> **L'adaptateur REFUSE les donnees incorrectes. Il ne les repare pas.**

Interdits absolus, sans exception :

| Interdit | Pourquoi |
|---|---|
| corriger silencieusement | masque le defaut de la source, qui est l'information utile |
| inventer des donnees / completer la grille | §G.3 |
| `NULL -> 0` | detruit le contrat zero/NA (§G.2) |
| ecreter les negatifs (`clip(0)`) | fabrique un vrai zero depuis une corruption |
| arrondir silencieusement | un comptage n'a pas de partie fractionnaire ; en trouver une est un signal |
| renommer un produit approximativement | §D.3 |
| choisir une maille par defaut | §F.4 |
| deviner un mapping | §D.4 |

### L.2 Checklist exhaustive

Ordre d'execution recommande : les controles structurels d'abord, afin qu'une
table malformee ne produise pas d'erreurs parasites masquant la cause reelle —
**c'est la logique deja appliquee par `controler_table_agregee`.**

| # | Controle | Formulation | Gravite | Portee |
|---|---|---|---|---|
| **Mapping et produits** | | | | |
| L-01 | Mapping produit **disponible** | referentiel charge et non vide | **BLOQUANT** | execution |
| L-02 | Mapping **non ambigu** | un `produit_id` -> un seul libelle | **BLOQUANT** | execution |
| L-03 | `produit_id` **resolu** | chaque id present dans le mapping | **BLOQUANT** | lot |
| L-04 | Libelle **exact** | chaine identique au registre, caractere pres | **BLOQUANT** | lot |
| L-05 | Produit **connu du registre** | present dans `routage_produits.yaml` | **BLOQUANT** (`ProduitInconnu`) | produit |
| L-06 | Produit **dans le perimetre** | statut `actif` | **exclusion**, pas erreur | produit |
| L-07 | Produit **coherent avec la maille** | `EntreeRoutage.maille == maille demandee` | **BLOQUANT** | produit |
| **Maille** | | | | |
| L-08 | Maille demandee **valide** | `in PAS_PAR_MAILLE` (`15min`/`heure`) | **BLOQUANT** | execution |
| L-09 | `niveau_agregation` **mappe** | valeur SQL presente dans la table de correspondance | **BLOQUANT** | lot |
| L-10 | **Maille unique** dans le lot | une seule valeur distincte apres filtre | **BLOQUANT** | lot |
| L-11 | Convention `heure` **declaree** | H1 ou H2 explicitement configuree (§E.4) | **BLOQUANT** | execution |
| **Types et nullite** | | | | |
| L-12 | `date_plage` non NULL, type date | — | **BLOQUANT** | lot |
| L-13 | `plage_horaire_id` non NULL, entier | — | **BLOQUANT** | lot |
| L-14 | `niveau_agregation` non NULL | — | **BLOQUANT** | lot |
| L-15 | `produit_id` non NULL | — | **BLOQUANT** | lot |
| L-16 | `nb_transactions` **entier ou NULL** | jamais fractionnaire | **BLOQUANT** | lot |
| L-17 | `nb_transactions` NULL **-> `pd.NA`** | jamais 0 | **BLOQUANT** si viole | — |
| L-18 | `nb_transactions` **>= 0** | valeur negative | **BLOQUANT** (§G.4) | lot |
| L-19 | Type de sortie `Int32` | pas `int64`, pas `float64` | **BLOQUANT** | execution |
| **Domaine temporel** | | | | |
| L-20 | `plage_horaire_id` **dans le domaine** | `1..96` ou `1..24` selon §E.4 | **BLOQUANT** | lot |
| L-21 | `slot_start` **aligne** sur le pas | `% pas == 0` | **BLOQUANT** | lot |
| L-22 | `slot_start` **sans `NaT`** | — | **BLOQUANT** | lot |
| L-23 | `slot_start` **timezone-naive** | tz-aware ⇒ refus | **BLOQUANT** | lot |
| L-24 | Toutes valeurs temporelles **naives** | `heure_debut`, `heure_fin`, `date_creation`, `date_derniere_maj` | **BLOQUANT** | lot |
| **Bornes** | | | | |
| L-25 | **Absence de futur** | `slot_start < instant_prevu`, **STRICT** | **BLOQUANT** | lot |
| L-26 | Borne basse respectee | `slot_start >= normalize(t) - 90 j` | avertissement | lot |
| L-27 | Aucun creneau **non clos** | `heure_fin <= instant_prevu` | **BLOQUANT** (§I.3) | lot |
| **Unicite et cardinalite** | | | | |
| L-28 | **Doublons** sur `(produit, slot_start)` | `duplicated().sum() == 0` | **BLOQUANT** | lot |
| L-29 | Doublons sur `(produit_id, date_plage, plage_horaire_id)` **avant** resolution | detecte le decoupage geographique | **BLOQUANT** (§M) | lot |
| L-30 | Coherence du **nombre de creneaux** | volume observe compatible avec la fenetre et `CRENEAUX_PAR_JOUR` | avertissement | lot |
| L-31 | **Non-chevauchement** `[heure_debut, heure_fin[` par produit | — | **BLOQUANT** | lot |
| **Coherence des temoins** | | | | |
| L-32 | I-1 accord `heure_debut` | §I.2 | **BLOQUANT** | lot |
| L-33 | I-2 ordre `heure_fin > heure_debut` | §I.2 | **BLOQUANT** | lot |
| L-34 | I-3 duree == pas | §I.2 | **BLOQUANT** | lot |
| L-35 | I-4 accord `heure_fin` | §I.2 | **BLOQUANT** | lot |
| L-36 | I-8 temoins NULL | §I.4 | **AVERTISSEMENT** | lot |
| **Metadonnees techniques** | | | | |
| L-37 | J-1 `date_derniere_maj >= date_creation` | §J.6 | **AVERTISSEMENT** | lot |
| L-38 | J-2 `date_creation <= maintenant` | §J.6 | **AVERTISSEMENT** | lot |
| L-39 | J-3 `date_derniere_maj <= maintenant` | §J.6 | **AVERTISSEMENT** | lot |
| L-40 | J-4 `date_creation >= heure_debut` | §J.6 | **AVERTISSEMENT** (D-6) | lot |
| L-41 | J-5/J-6 latences | §J.6 | **MESURE** journalisee | lot |
| L-42 | J-7 retro-correction | §J.8 | **AVERTISSEMENT** journalise | lot |
| L-43 | J-8 homogeneite du lot | §J.6 | **AVERTISSEMENT** | lot |
| **Sortie** | | | | |
| L-44 | **Exactement 3 colonnes** | `produit`, `slot_start`, `nbre_transaction` | **BLOQUANT** | sortie |
| L-45 | Aucune feature ML presente | §K.3 | **BLOQUANT** | sortie |
| L-46 | `produit` en `str`, **jamais `category`** | §K.2 | **BLOQUANT** | sortie |
| L-47 | Index `RangeIndex` a plat | §K.4 | correction **autorisee** (`reset_index`) — sans perte d'information | sortie |
| L-48 | Table non vide | avertissement ; `controler_table_agregee` refusera | **AVERTISSEMENT** | sortie |

### L.3 Une seule « correction » autorisee

L-47 (`reset_index`) est la **seule** operation modifiante permise : elle ne
detruit aucune information et retablit une precondition explicite de P5-C
(`verifier_tri`, `groupby().shift()`).

### L.4 Portee des refus — recapitulatif

| Portee | Sens | Exemples |
|---|---|---|
| **execution** | l'adaptateur ne peut pas fonctionner | L-01, L-02, L-08, L-11, L-19 |
| **lot** | la maille entiere est refusee | majorite des controles — motif §E.7 |
| **produit** | un produit est ecarte, les autres servis | L-05, L-07 |
| **exclusion** | filtrage normal, ni erreur ni avertissement | L-06 |

### L.5 Exceptions a utiliser

Reutiliser la hierarchie existante (`src/inference/exceptions.py`), **sans la
modifier** :

| Situation | Exception | Motif |
|---|---|---|
| donnees malformees, incoherentes, futures | `DonneesInvalides` | deja la semantique du contrat P5-A |
| libelle absent du registre | `ProduitInconnu` | deja levee par `router()` |
| historique trop court | `HistoriqueInsuffisant` | **leve par le moteur, pas par l'adaptateur** (§H.6) |
| incident technique (connexion, pilote, requete) | **NON DETERMINE** — decision D-7 (§R) | aucune exception d'acces aux donnees n'existe aujourd'hui ; `ErreurPrediction` vise « l'appel au modele ou a la regle gelee », pas la source |

---

## M. Gestion des dimensions geographiques

### M.1 Le risque

`pay_id`, `region_id`, `ville_id`, `secteur_id` sont exclues du modele (§C.2).
**Mais si la table porte une ligne par combinaison geographique**, alors pour un
meme triplet `(produit_id, date_plage, plage_horaire_id)` il existera
**plusieurs lignes**.

Consequences si rien n'est fait :

1. `_controler_unicite` refuse — « un doublon fausse les decalages sans lever
   d'erreur ». **Bon cas : bruyant.**
2. **Mauvais cas** : si l'adaptateur ne selectionne pas ces colonnes mais
   n'agrege pas, le DataFrame contient des doublons **invisibles a l'oeil**
   (lignes identiques sur les trois colonnes du contrat) — refuses en aval, mais
   avec un message qui ne pointe pas vers la cause geographique.
3. **Pire cas** : si un filtre implicite (par exemple `pay_id = 1`) ne retenait
   qu'une partie du territoire, les volumes seraient **systematiquement plus
   bas** que ceux de l'entrainement. **Aucun controle ne le detecte** — la
   grille serait complete, unique, fraiche, et fausse.

### M.2 Ce que le depot etablit

**CERTAIN :** le panel d'entrainement est agrege **nationalement**. Il n'a
**aucune** dimension geographique (`CLE_PANEL = ["produit", "date", "slot"]`).
Toute prevision doit donc porter sur le **total national**.

### M.3 Ce que le depot n'etablit pas

> **NON DETERMINE (prerequis P-12).** La semantique de `niveau_agregation`
> vis-a-vis des colonnes geographiques est inconnue. Deux lectures :
>
> | Lecture | Consequence |
> |---|---|
> | **G1** — `niveau_agregation` designe la **maille temporelle** (`15min`/`heure`/`jour`), et les colonnes geo decoupent les lignes | il **faut** agreger nationalement |
> | **G2** — `niveau_agregation` designe le **niveau geographique** (`NATIONAL`/`REGION`/`VILLE`…), et la maille temporelle est implicite | il **faut** filtrer sur le niveau national ; agreger serait un **double comptage** |
>
> **La lecture G2 est parfaitement plausible** : le nom « niveau_agregation »
> evoque autant une hierarchie geographique qu'une granularite temporelle. Une
> colonne `varchar(20)` ne permet pas de trancher.

**Ce qui rend ce point critique :** sous G2, agreger reviendrait a **sommer le
national avec ses propres sous-totaux regionaux** — un doublement, voire un
triplement des volumes, parfaitement plausible en apparence.

**Ce qu'il faut obtenir :**

```sql
SELECT niveau_agregation, COUNT(*),
       COUNT(DISTINCT pay_id), COUNT(DISTINCT region_id),
       COUNT(DISTINCT ville_id), COUNT(DISTINCT secteur_id)
FROM dbo.monitoring_activite_produits
GROUP BY niveau_agregation
```

plus, pour un triplet temoin :

```sql
SELECT COUNT(*) FROM dbo.monitoring_activite_produits
WHERE produit_id = <x> AND date_plage = <d> AND plage_horaire_id = <s>
```

### M.4 Comportement exige : **REFUSER**, en V1

| Option | Verdict | Motif |
|---|---|---|
| **Filtrer** (`WHERE region_id IS NULL`, ou `= <national>`) | **rejetee sans preuve** | on ignore quelle valeur designe le national. Un mauvais filtre produit des volumes systematiquement bas, **non detectable** (§M.1 cas 3) |
| **Agreger** (`GROUP BY` sans les colonnes geo) | **rejetee sans preuve** | correcte sous G1, **catastrophique sous G2** (double comptage). De plus, un `SUM()` SQL **ignore les NULL** au lieu de les propager, ce que `reagreger()` fait — un total partiel serait produit sans trace (R-12) |
| **REFUSER** si le triplet n'est pas unique | **RETENUE en V1** | seul comportement **sur** en l'absence de P-12 : bruyant, immediat, et fidele a la doctrine §L.1 |

**Implementation conceptuelle du refus : controle L-29** — unicite de
`(produit_id, date_plage, plage_horaire_id)` **avant** resolution du libelle,
avec un message nommant explicitement l'hypothese geographique comme cause
probable.

> **DECISION METIER REQUISE — D-8 (§R).** Une fois P-12 connu, choisir entre
> filtrage et agregation. **Cette specification ne choisit pas** : les deux
> options sont correctes sous une lecture et fausses sous l'autre, et le cout
> d'une erreur est un facteur multiplicatif silencieux sur tous les volumes.

---

## N. `monitoring_profils_produits`

### N.1 Constat

> **Recherche exhaustive sur `src/`, `tests/`, `config/`, `docs/`, `scripts/`,
> `database/`, `data/referentiel/` : la chaine `monitoring_profils_produits`
> n'apparait NULLE PART dans le depot.** Seule mention : l'audit P8-0 lui-meme.

### N.2 Evaluation

| Hypothese | Verdict | Justification |
|---|---|---|
| **A.** Necessaire au Predicteur | **NON** | le Predicteur consomme exclusivement `tables_agregees` et des referentiels **sur fichiers**. `contrat_donnees_ml.md` : « Aucune colonne supplementaire n'est a demander a la base » |
| **B.** Utile au monitoring | **plausible, non demontre** | le nom le suggere ; rien dans le depot ne l'atteste |
| **C.** Utilisee par des regles | **NON** | les regles de Classe 2 consomment une serie journaliere + `routage_produits.yaml`. Aucune table externe |
| **D.** Inutilisee actuellement | **OUI — retenu** | zero occurrence dans le code, les tests, la config, la doc |
| **E.** Pourrait porter le mapping P-1 | **NON DETERMINE — a verifier** | §N.3 |

### N.3 Peut-elle fournir `produit_id -> libelle` ?

**C'est la seule question qui compte pour P8.** Son nom — « profils produits » —
suggere une table de **description** de produits, donc un candidat naturel au
referentiel manquant.

**Mais c'est une hypothese, et elle ne fonde aucune decision.**

**Ce qu'il faut obtenir (prerequis P-14) :**

```sql
SELECT TOP 50 * FROM dbo.monitoring_profils_produits
```

plus son schema (`INFORMATION_SCHEMA.COLUMNS`).

**Criteres d'acceptation** si elle contient un libelle — tous requis :

| # | Critere | Motif |
|---|---|---|
| N-a | une colonne **texte** de libelle produit | — |
| N-b | relation `produit_id -> libelle` **fonctionnelle** (un id, un libelle) | sinon mapping ambigu (L-02) |
| N-c | les libelles **couvrent** les 46 du registre | sinon mapping partiel |
| N-d | les libelles sont **identiques au caractere pres** — accents, casse, `"Paiment facture"` | §D.3 |
| N-e | pas d'historisation (`date_debut`/`date_fin`, `actif`) non geree | un libelle **versionne** changerait de sens dans le temps |

**Si N-d echoue** — libelles « propres » cote SQL, fautes de frappe corrigees —
alors la table **ne peut pas** servir de mapping direct : il faudrait une table
de correspondance **validee manuellement** entre libelles SQL et libelles du
registre, ce qui **reintroduit exactement le risque R-6** (§D.5) et exige une
validation humaine explicite, produit par produit.

### N.4 Recommandation

**Ne pas l'integrer au pipeline.** L'inspecter comme **candidat au referentiel
P-1**, avec les criteres N-a a N-e, et n'en rien conclure avant.

---

## O. Responsabilites de l'adaptateur

### O.1 Ce qu'il DOIT faire

1. se connecter a la source (lecture seule) ;
2. filtrer : maille (§F), produits du perimetre (§D.6), fenetre 90 j (§H) ;
3. appliquer la **borne haute stricte** `slot_start < t` (§H.3) ;
4. resoudre `produit_id -> libelle exact` via le referentiel **fourni** (§D) ;
5. reconstruire `slot_start` depuis `(date_plage, plage_horaire_id)` (§E) ;
6. **controler** : coherence, types, domaines, unicite, bornes (§L) ;
7. **refuser bruyamment** toute donnee non conforme (§L.1) ;
8. typer : `Int32` nullable, `NULL -> pd.NA` (§G) ;
9. **projeter** sur les 3 colonnes du contrat, abandonner tout le reste (§K) ;
10. **rapporter** avertissements, compteurs et latences (§K.5).

### O.2 Ce qu'il NE DOIT PAS faire

| Interdit | Qui le fait a sa place |
|---|---|
| calculer une feature — `lag_*`, `moy_*`, `ect_*`, `moy_meme_creneau_28j`, calendaire, cyclique | P5-C |
| **completer la grille** | P5-B |
| appliquer le masque d'anomalies | P5-D |
| juger la profondeur d'historique | P5-A / P5-D / P5-E |
| **decider de servir** ou de refuser une prevision | P5-E |
| reparer, imputer, ecreter, arrondir, renommer | **personne** |
| choisir une maille par defaut | — |
| deviner un mapping produit | — |
| convertir un fuseau horaire | decision metier D-5 |

### O.3 Ce que SQL Server ne doit pas faire non plus

| Interdit cote base | Motif |
|---|---|
| stocker une feature pre-calculee | reintroduirait un **second chemin de calcul**, donc une divergence possible avec l'entrainement — exactement ce que la reutilisation des fonctions d'origine elimine |
| `ISNULL(x, 0)` / `COALESCE(x, 0)` | detruit le contrat zero/NA (R-14) |
| completer la grille | §G.3 |
| sommer les mailles en ignorant les NULL | `reagreger()` **propage** le NA ; `SUM()` l'ignore ⇒ total faussement bas (R-12) |

---

## P. Responsabilites du moteur d'inference

**Inchangees. Rappelees pour delimiter la frontiere.**

| Couche | Fichier | Responsabilite | Interdit |
|---|---|---|---|
| Contrat P5-A | `contrat_donnees.py` | controle structurel : colonnes, types, tz, unicite, **grille complete**, profondeur, fraicheur | ne repare **rien** |
| Preparation P5-B | `historique.py` | grille complete via `completer_grille()`, bornes **par produit**, troncature au dernier observe, `Int32`, traduction `nbre_transaction -> nb_transactions` | ne calcule aucune feature ; **ne decide pas** de servir |
| Preparation P5-D | `preparation.py` | masque d'anomalies **par maille**, fraicheur (**tolerance zero**), profondeur **observable** | ne decide pas de servir |
| Features P5-C | `features_inference.py` | 47 (`15min`) / 43 (`heure`) features via les **fonctions d'entrainement** | ne lit **aucune** source |
| Predicteur | `predictor.py` | routage, categorielles gelees, decision de servir, invariant valeur ⇔ statut | **ne connait pas SQL Server** ; chemin `features=` **ferme** depuis P7-1 |
| Modeles | `final_15min.txt`, `final_heure.txt` | scoring | figes |

**Le point d'architecture central :** depuis la correction **P7-1**, le
parametre `features=` de `predire()` est un **chemin ferme**
(`_refuser_features_fournies`). Fournir un vecteur pre-calcule contournerait
masque d'anomalies, fraicheur, profondeur et anti-fuite. **La seule voie
d'alimentation est l'injection d'un historique** — donc precisement ce que
l'adaptateur produit.

---

## Q. Prerequis bloquants

### Q.1 Bloquants absolus — rien ne peut avancer sans eux

| # | Prerequis | Pourquoi bloquant |
|---|---|---|
| **P-1** | **Mapping `produit_id -> libelle exact`** | **Sans lui, aucun routage, aucun encodage categoriel, aucune prevision.** Ne peut etre ni devine ni infere. Un mapping errone **n'echoue pas** : il predit le mauvais produit avec des chiffres plausibles, de facon **non detectable** (§D.5) |
| **P-2** | Acces SQL Server en lecture | — |
| P-3 | Serveur / instance | — |
| P-4 | Nom de la base | — |
| P-5 | Nom qualifie de la table | `dbo.monitoring_activite_produits` annonce, a confirmer |
| P-6 | Mode d'authentification et pilote ODBC | `scripts/` documentent `ODBC Driver 18 for SQL Server` + `Trusted_Connection` sur une base **locale de dev**, sans rapport avec la cible |

### Q.2 Prerequis de haute criticite — l'adaptateur serait faux sans eux

| # | Prerequis | Impact |
|---|---|---|
| **P-7** | **Valeurs reelles de `niveau_agregation`** | vocabulaire inconnu ; conditionne §F et, via G2, §M |
| **P-8** | **Convention de fuseau** : local ou UTC, gestion des bascules | l'entrainement est en **local naif** ; le contrat **refuse** tout tz-aware. Un decalage constant serait **silencieux** (R-1) |
| **P-10** | Frequence de mise a jour de la table | la fraicheur est a **tolerance zero creneau** : si le batch n'est pas synchrone avec le rythme de prevision, les refus seront **frequents** — et la question « refuser ou completer a zero ? » redevient ouverte |
| **P-11** | La table materialise-t-elle les creneaux a zero ? | determine si la table arrive dense ou creuse (§G.3) |
| **P-12** | **Semantique des colonnes geographiques** et lecture G1/G2 | sous G2, agreger produirait un **double comptage** silencieux (§M.3) |

### Q.3 Prerequis de criticite moyenne

| # | Prerequis | Impact |
|---|---|---|
| P-9 | Comportement **effectif** de `date_creation` | conditionne les controles §J.6 |
| **P-16** | **Comportement effectif de `date_derniere_maj`** — trigger, DEFAULT, ou jamais alimentee | **nouveau**. Conditionne J-1, J-3, J-6, J-7 ; sans lui, la detection de retro-correction est illusoire (§J.4) |
| P-13 | `plage_horaire_id` a la maille `heure` : 1-24 ou 1-96 ? | §E.4 — la maille `heure` ne peut pas etre servie sans reponse |
| P-14 | Schema et contenu de `monitoring_profils_produits` | pourrait porter P-1 (§N.3) |
| P-15 | Profondeur d'historique disponible en base | 90 j recommandes ; `mm56` en exige 56 |

### Q.4 Point anterieur a P8, non resolu par l'integration SQL

> **B-1 — le referentiel des fetes religieuses s'arrete au 2026-08-26**, soit
> **5 jours** apres la date de ce document. Une date non couverte devient
> **silencieusement** « jour ordinaire ».
>
> Ce point **precede** l'integration SQL, n'est pas resolu par elle, et arrive
> a echeance avant elle. **A traiter en priorite.**

---

## R. Decisions restant a prendre

| # | Decision | Nature | Depend de | Recommandation de ce document |
|---|---|---|---|---|
| **D-1** | Plusieurs `produit_id` pour un meme libelle : agreger ou refuser ? | metier | P-1 | **aucune** — cas non observe, ne pas legiferer a l'avance |
| **D-2** | Portee du refus sur incoherence : **lot** ou **produit** ? | operationnelle | — | **lot** par defaut (§E.7), en signalant le cout |
| **D-3** | Scenario **A** (lire l'heure en base) ou **B** (reagreger depuis le 15 min) ? | technique + metier | P-7, P-11 | **B en V1** — chemin d'entrainement exact |
| **D-4** | `nb_transactions` negatif est-il legitime (annulations) ? | **metier** | — | **refus** en V1 ; si legitime, la question **depasse l'adaptateur** (§G.4) |
| **D-5** | Si la base stocke en UTC : qui convertit, et selon quelle regle aux bascules ? | **metier** | P-8 | **aucune conversion automatique** ; refus tant que non tranche |
| **D-6** | J-4 (`date_creation < heure_debut`) : refus ou avertissement ? | metier | P-9 | **avertissement** en V1 (§J.7) |
| **D-7** | Quelle exception pour un incident **technique** d'acces ? Etendre la hierarchie de `exceptions.py` ? | technique | — | **NON DETERMINE** — aucune exception d'acces aux donnees n'existe ; a trancher en P8-1B/P8-2 |
| **D-8** | Dimensions geographiques : **filtrer** ou **agreger** ? | **metier** | P-12 | **refuser** en V1 ; ne pas choisir sans preuve (§M.4) |
| **D-9** | Retard de la source : refuser strictement ou completer a zero ? | **metier** | P-10 | **aucune** — c'est le point 3 de `contrat_donnees_ml.md` §14, **anterieur a P8** et toujours ouvert. **Ne pas le trancher ici** |
| **D-10** | Seuil d'alerte sur le taux de NULL des temoins `heure_debut`/`heure_fin` | operationnelle | — | non fixe (§I.4) |

> **Aucune de ces decisions n'est prise par ce document.** Aucune politique
> existante — anomalies, fraicheur, profondeur, calendrier, horizon, routage,
> features — n'est modifiee.

---

## S. Matrice des tests futurs

**Ces tests ne sont PAS ecrits.** Ils sont specifies pour P8-1B, sur **fixture
simulee**, sans aucun acces a la base.

| # | Cas | Entree | Comportement attendu | Raison |
|---|---|---|---|---|
| **A** | Ligne valide | 1 produit, `produit_id` mappe, maille `15min`, `plage_horaire_id` 1-96, `nb_transactions >= 0`, temoins coherents, `slot_start < t` | sortie a **3 colonnes**, `produit` en `str` exact, `slot_start` naif aligne, `nbre_transaction` en `Int32` ; **aucun** avertissement | chemin nominal ; verifie la projection §K |
| **B** | `produit_id` inconnu | id absent du mapping | **refus** du lot, exception nommant l'id | §D.6 — ne jamais imputer un libelle |
| **C** | Mapping absent | referentiel non fourni ou vide | **refus a l'execution** avant toute requete | P-1 bloquant ; echouer **tot** et **fort** |
| **D** | Maille inconnue | `maille="jour"` ou `"5min"` | `ValueError` ; `jour` explicitement hors contrat P5-A | `PAS_PAR_MAILLE` ne contient que `15min`/`heure` |
| **E** | `plage_horaire_id` invalide | `0`, `97`, `-1`, `NULL` | **refus** du lot | L-13, L-20 ; hors domaine ⇒ `slot_start` faux |
| **F** | `heure_debut` incoherent | `heure_debut != date_plage + (id-1) x pas` | **refus** du lot, **sans arbitrage** | §E.7 — une des deux colonnes ment, choisir serait parier |
| **G** | `heure_fin` incoherent | `heure_fin <= heure_debut` ; duree != pas | **refus** du lot | I-2, I-3 ; revele une maille mal etiquetee |
| **H** | `nb_transactions` NULL | une valeur NULL | conservee en **`pd.NA`**, **jamais 0** ; ligne **presente** | §G.2 — le NA doit traverser intact jusqu'au masque |
| **I** | `nb_transactions` negatif | `-3` | **refus** du lot | §G.4 ; **verifier explicitement** qu'il n'y a ni `clip(0)` ni conversion en NA |
| **J** | Doublon | 2 lignes sur `(produit, slot_start)` | **refus** du lot | L-28 ; « un doublon fausse les decalages sans lever d'erreur » |
| **K** | Ligne future | `slot_start >= t`, y compris `slot_start == t` **exactement** | **refus** ; tester **specifiquement l'egalite** | §H.3 — la borne est **stricte** ; `<=` serait une fuite de `lag_1` |
| **L** | Historique trop court | 3 jours seulement | l'adaptateur **livre sans juger** ; c'est `_controler_profondeur` / `exiger_historique_servable()` qui refuse | §H.6 — l'adaptateur constate, il ne decide pas |
| **M** | Timezone incorrect | `slot_start` tz-aware (UTC) | **refus** ; **aucune conversion automatique** | §I.5 ; l'entrainement est en local naif |
| **N** | Mauvais niveau d'agregation | valeur SQL absente du mapping ; puis lot **entierement** a la mauvaise maille | **refus** dans les deux cas ; le second est le test **important** | §F.4 — un lot entierement faux **passe** l'alignement et serait score par le mauvais modele |
| **O** | Plusieurs dimensions geographiques | 3 lignes pour le meme `(produit_id, date_plage, plage_horaire_id)` | **refus** en V1, message nommant l'hypothese geographique | §M.4 ; ne **jamais** agreger ni filtrer sans P-12 |
| **P** | Produit connu **hors perimetre** | un des 25 produits `hors_perimetre` | **exclusion silencieuse** — ni erreur, ni avertissement, **jamais route vers zero** | L-06 ; `EntreeRoutage.est_servi()` |
| **Q** | Produit ML `15min` | un des **13** produits `lgbm_15min` | sortie sous `{"15min": df}`, injectable telle quelle | §B.3 |
| **R** | Produit ML `heure` | un des **5** produits `lgbm_heure` | sortie sous `{"heure": df}` ; **ET** refus si la convention E.4 n'est pas declaree | §E.4 — la maille `heure` est bloquee tant que P-13 manque |
| **S** | `date_creation` incoherente | posterieure a `maintenant` | **avertissement**, table **livree** | §J.7 — metadonnee, pas donnee |
| **T** | `date_derniere_maj` incoherente | NULL sur tout le lot | **avertissement**, controles J sautes, table livree | §J.4 — la colonne peut n'etre jamais alimentee |
| **U** | `date_derniere_maj` < `date_creation` | ordre inverse | **avertissement** (J-1) | §J.6 ; ordre logiquement impossible mais non bloquant en V1 |
| **V** | `date_derniere_maj` future | posterieure a `maintenant` | **avertissement** (J-3) | §J.6 — horloge ou fuseau |
| **W** | **Retro-correction** | `slot_start` ancien (60 j) **+** `date_derniere_maj` d'aujourd'hui | **avertissement journalise** avec compte et amplitude ; table **livree** | §J.8 — **P6 ne voit rien** ; seule capacite de detection nouvelle |

### S.1 Tests supplementaires recommandes

| # | Cas | Comportement attendu | Raison |
|---|---|---|---|
| X-1 | **Aucune feature ML en sortie** | assertion : `set(df.columns) == {"produit","slot_start","nbre_transaction"}` | L-44/L-45 — la garantie centrale du §K |
| X-2 | **Dtype exact** | `nbre_transaction` est `Int32`, **pas** `int64` ni `float64` | §G.1 — un `float64` non entier fait lever un `TypeError` **brut** depuis `historique.py:452` |
| X-3 | **`produit` n'est pas `category`** | assertion de dtype | §K.2 — trier un `category` suit l'ordre des **codes** |
| X-4 | **Bout en bout sur fixture** | sortie -> `preparer_historique()` -> `construire_features()` -> `Predicteur.predire()` **sans modification du moteur** | la seule preuve de compatibilite (§T.2) |
| X-5 | **Table creuse acceptee** | une table a trous **sort** de l'adaptateur sans erreur, puis est completee par P5-B | §G.3 — l'adaptateur ne complete pas |
| X-6 | **Libelle a faute de frappe** | `"Paiment facture"` traverse **intact** | §D.3 — aucune normalisation |
| X-7 | **Rapport d'adaptateur** | avertissements et compteurs presents et exacts | §K.5 |

---

## T. Plan P8-1B — fixture simulee

### T.1 Objectif

Valider l'adaptateur **sans aucun acces a la base**, exactement comme les tests
d'inference existants injectent des tables agregees.

### T.2 Ce que P8-1B produira

1. **Une fixture** reproduisant le schema SQL — les **9** colonnes retenues
   (§C.1), `date_derniere_maj` comprise — sous une forme lisible sans SQL Server
   (DataFrame construit en memoire, ou CSV de test).
2. **Un mapping produit factice, explicitement etiquete comme tel**, servant
   uniquement aux tests. **Il ne doit en aucun cas ressembler a un referentiel
   reel**, ni etre place dans `data/referentiel/`, pour qu'aucune confusion avec
   P-1 ne soit possible.
3. **Les cas de la matrice §S**, sous forme de generateurs de fixtures
   (nominal + une deviation par cas).
4. **La verification de compatibilite X-4** : fixture -> contrat P5-A ->
   `preparer_historique()` -> `construire_features()` -> `Predicteur.predire()`,
   **sans modifier une ligne du moteur**.

### T.3 Ce que P8-1B ne fera pas

- pas de connexion SQL Server ;
- pas d'implementation de l'adaptateur (c'est P8-2) ;
- pas de modification du moteur, des modeles, des artefacts ou des politiques ;
- **pas de mapping produit reel** — il depend de P-1, bloquant.

### T.4 Pourquoi la fixture d'abord

Elle permet de **figer le contrat** — et donc les tests — **avant** que l'acces
n'existe. Quand la base s'ouvrira, la seule inconnue restante sera la
**conformite de la source au contrat**, et non la correction de l'adaptateur.
C'est le meme raisonnement qui a fait de `contrat_donnees.py` un module
**separe** du feature engineering.

### T.5 Ordre recommande

| Rang | Action | Depend de |
|---|---|---|
| 1 | Faire remonter **P-1** (bloquant) et **R-6** (risque critique **silencieux**) a l'encadrant | — |
| 2 | Traiter **B-1** — referentiel religieux expirant le **2026-08-26** | **echeance dans 5 jours** |
| 3 | Poser les questions P-7, P-8, P-11, P-12, P-16 | tiers |
| 4 | **P8-1B** — fixture + matrice de tests | rien : realisable **immediatement** |
| 5 | P8-2 — implementation de l'adaptateur | P-1, P-2 |

Les rangs 1, 2 et 4 sont **parallelisables** ; le rang 4 ne depend d'aucun tiers.

---

## Declaration de non-modification

Cette specification n'a produit **aucune** modification :

- aucun fichier de code cree ou modifie ; aucun connecteur SQL ecrit ;
- `database/connection.py` laisse **vide**, tel quel ;
- aucune connexion a SQL Server tentee ;
- `predictor.py`, les features, les modeles et les referentiels **intacts** ;
- aucun reentrainement lance ; aucun artefact touche ; aucun test cree ;
- politiques **inchangees** : fraicheur P6 (tolerance **zero creneau**,
  `slot_start < instant_prevu`), anomalies par maille, zero/NA, profondeur,
  calendrier, horizon 1, routage, features 47/43.

Seul fichier cree : **le present document**.
