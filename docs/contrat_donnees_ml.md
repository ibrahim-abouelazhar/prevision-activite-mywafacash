# CONTRAT DES DONNEES D'INFERENCE ML (etape P5-A)

Ce document est un **audit + specification**. Il decrit ce que la future table
agregee devra fournir pour que le feature engineering de l'entrainement soit
reproductible **a l'identique** en inference.

Aucune feature n'est calculee ici, aucun `predict` n'est appele, aucun module de
`src/features` n'est modifie.

Code de controle : [src/inference/contrat_donnees.py](../src/inference/contrat_donnees.py)
— tests : [tests/test_inference_contrat_donnees.py](../tests/test_inference_contrat_donnees.py)

---

## 1. Structure d'entree

Le chemin reconstitue depuis le code, de la source au modele :

```
data/raw/MyWafacash.csv                     (transactions unitaires)
  └─ src/data/load_data.lire_blocs          lecture par blocs
  └─ src/data/aggregation.agreger_bloc      GROUP BY (produit, date, slot)
  └─ …completer_grille                      ← GRILLE CARTESIENNE COMPLETE, zeros explicites
  └─ …ajouter_dans_perimetre                colonne informative
  └─ …appliquer_masque_anomalies            zeros -> NA sur periodes suspectes
     ⇒ data/processed/panel_15min.parquet   (46 produits x 573 jours x 96 = 2 530 368 lignes)
  └─ src/data/reaggregation.reagreger       15min -> heure (somme, NA propage)
  └─ src/features/build_features.construire :
       1. charger_ou_reagreger
       2. _appliquer_masque                 AVANT tout decalage
       3. _tronquer_cycle_de_vie
       4. horodatage + tri (produit, _horodatage)
       5. temporal_features.ajouter_variables_temporelles
       6. calendar_features.ajouter_variables_calendaires
       7. lag_rolling_features : decalages, fenetres, meme creneau
       8. _retirer_montee_en_charge
     ⇒ data/processed/features_15min.parquet / features_horaire.parquet
  └─ src/models/run_final.py / run_final_heure.py
       filtrer_perimetre_entrainement → preparer_categorielles → _matrice
     ⇒ models/final_15min.txt (47 features) / models/final_heure.txt (43 features)
```

**Fixtures ecartees.** Les tables synthetiques de `tests/conftest.py` et des
`test_features*.py` ne decrivent pas la production : elles sont volontairement
minuscules et ne portent pas la grille complete. Le chemin ci-dessus est celui
des artefacts reellement livres, verifie contre les metadonnees des deux modeles.

## 2. Colonnes obligatoires

La table agregee cible — `produit`, `slot_start`, `nbre_transaction` — porte des
noms **differents** de ceux du panel d'entrainement. La correspondance est
mecanique et sans perte :

| Table agregee | Type | Signification | Obligatoire | Exemple | Colonne d'entrainement |
|---|---|---|---|---|---|
| `produit` | `str` (`object`/`string`) | Libelle exact du registre de routage | oui | `retrait` | `produit` (puis `category`) |
| `slot_start` | `datetime64[ns]` **naif** | Debut du creneau, `[slot_start, slot_start+pas[` | oui | `2026-08-18 10:15:00` | `date` + `slot` / `heure` |
| `nbre_transaction` | entier `>= 0`, nullable | Nombre de transactions du creneau | oui | `7` | `nb_transactions` (`Int32`) |

Aucune autre colonne n'est requise : les 47 (resp. 43) features se derivent
integralement de ce triplet plus les referentiels de fichiers (§10, §12).

**Derivations a faire en P5-B :**

```
date  = slot_start.dt.normalize()
slot  = (heure*60 + minute) // 15 + 1        # convention 1-96
heure = slot_start.dt.hour                    # maille horaire
```

## 3. Types

| Element | Convention d'entrainement | Verifie par |
|---|---|---|
| Cible | `Int32` nullable — `0` = absence reelle, `pd.NA` = valeur inconnue | `completer_grille` / `appliquer_masque_anomalies` |
| Decalages | `Float32` nullable, convertis en `float32` par `_matrice` ; `pd.NA` → `np.nan`, **jamais 0** | `lightgbm_model._matrice` |
| Categorielles | `category` pandas, niveaux exacts (§12) | `preparer_categorielles` |
| Flottants | `float32` | `_reduire_memoire` |

Le **contrat zero/NaN** est la regle la plus structurante du projet : les deux
valeurs signifient l'inverse l'une de l'autre et ne doivent jamais etre
confondues. Une source qui remonte `NULL` pour un creneau sans transaction
detruit cette distinction.

## 4. Fréquence

| Maille | Pas | Creneaux/jour | Produits servis | Features |
|---|---|---|---|---|
| `15min` | 15 minutes | **96** | 13 | 47 |
| `heure` | 1 heure | **24** | 5 | 43 |
| `jour` | — | 1 | regles Classe 2 | hors de ce contrat |

Convention `slot` : `1-96`, `00:00:00 → 1`, `23:59:59 → 96`
(`config.grille.convention_slot`). Les secondes sont ignorees.

## 5. Grille temporelle — **conclusion ferme**

> **La grille complete est OBLIGATOIRE. Un creneau sans transaction doit
> exister avec `nbre_transaction = 0` ; il ne doit JAMAIS etre absent.**

Sur l'exemple pose : `08:30` **doit** devenir `08:30 → 0`.

**Preuve par le code.** `completer_grille` construit un
`MultiIndex.from_product([produits, dates, slots])` et refuse de continuer si le
compte ne tombe pas juste. `reagreger` refait la meme verification. Mesure sur
le panel livre : les 46 produits x 573 jours ont **tous exactement 96 creneaux**,
sans exception.

**Pourquoi c'est critique.** `groupby(produit).shift(k)` compte des **lignes**,
pas du temps. Si les creneaux vides manquent :

| Feature | Sens voulu | Sens obtenu sur grille trouee |
|---|---|---|
| `lag_1` | creneau precedent (15 min) | dernier creneau **actif**, parfois des heures plus tot |
| `lag_96` | hier, meme heure | 96 creneaux actifs en arriere — plusieurs jours |
| `lag_1344` | il y a 14 jours | derive totale |
| `moy_4`, `moy_672` | fenetre de duree fixe | fenetre de duree variable |
| `moy_meme_creneau_28j` | 28 dernieres occurrences du creneau | fausse si le creneau manque certains jours |

Aucune de ces derives ne leve d'exception. Mesure sur `retrait`, le produit le
plus dense : un `GROUP BY` SQL ne renvoie que **28 541 lignes sur 55 008**
(48 % de creneaux perdus).

**Comment completer.** Produit cartesien
`produits x dates x range(1, 97)` (resp. `range(0, 24)`), `reindex`, puis
`fillna(0)` sur la cible — exactement `completer_grille`. La completion doit se
faire **avant** tout calcul de decalage.

## 6. Historique

Trois profondeurs distinctes, mesurees sur `config/config.yaml` :

**A. Profondeur reellement necessaire au calcul**

| Maille | lag max | rolling max (+1 pour `shift(1)`) | `moy_meme_creneau_28j` | **Contrainte** |
|---|---|---|---|---|
| 15min | 1344 (14 j) | 672+1 (7 j) | 28 j + 1 creneau | **28,01 j** |
| heure | 168 (7 j) | 168+1 (7 j) | 28 j + 1 creneau | **28,04 j** |

La contrainte dominante est `moy_meme_creneau_28j`, **pas** les decalages.

**B. Profondeur minimale avant que quoi que ce soit soit NaN**

Le filtre `_retirer_montee_en_charge` n'utilise que **le decalage le plus long**,
donc 14 j (15min) et 7 j (heure) — ce que confirment les dates de debut des
fichiers de features (2025-01-15 et 2025-01-08, contre 2025-01-01 au panel).

**Consequence a documenter :** avec `min_periods = max(2, 28//2) = 14`,
`moy_meme_creneau_28j` est deja non-NaN a 14 jours. Le modele 15 min a donc ete
entraine sur une version **partiellement chaude** de cette feature au tout debut
de sa periode (32 valeurs NaN sur 2 020 182, soit 0,00 %). L'effet est
negligeable a l'entrainement, mais en inference une profondeur de 14 j
produirait une moyenne sur 14 occurrences au lieu de 28, **sans aucun signal**.

**C. Profondeur recommandee au chargement : 90 jours** — inchangee. Elle couvre
28 j de besoin strict, la marge des `min_periods`, et absorbe un retard de
plusieurs jours de la source.

Valeurs retenues (non modifiees, seulement documentees) :

| Maille | `jours_calculables` | `jours_contractuels` | `jours_recommandes` |
|---|---|---|---|
| 15min | 14 | 28 | 90 |
| heure | 7 | 28 | 90 |

## 7. Date de reference `t`

Le contrat P1 est deja explicite et **n'a pas besoin d'evoluer** :

```
instant  = slot_start du creneau A PREVOIR
horizon  = nombre de creneaux d'avance (1 = creneau suivant)
```

A l'horizon 1, pour une prevision de l'instant `t` :

| | 15 min | heure |
|---|---|---|
| Creneau predit | `t` | `t` |
| Derniere observation autorisee | `t - 15 min` | `t - 1 h` |
| `lag_1` designe | `t - 15 min` | `t - 1 h` |

La regle absolue : **l'historique fourni doit s'arreter strictement avant `t`.**
Inclure le creneau `t` ferait de `lag_1` la cible elle-meme.

Le code d'entrainement est coherent : tout decalage `>= 1` est legitime a
l'horizon t+1, et les fenetres glissantes appliquent `shift(1)` **avant**
`rolling` — la periode courante n'entre jamais dans sa propre fenetre.

**Point non resolu :** l'entrainement n'a jamais couvert `horizon > 1`. A
l'horizon `h`, `lag_1..lag_{h-1}` designeraient des creneaux non encore observes.
Voir §14.

## 8. Fraicheur

Le risque identifie en P4 est confirme : **rien dans le code actuel ne verifie
que l'historique va bien jusqu'a `t - 1 pas`.**

Specification (implementation en P5-B) :

| Grandeur | Definition |
|---|---|
| Derniere observation attendue | `t - pas` (`pas` = 15 min ou 1 h) |
| Derniere observation reelle | `max(slot_start)` du produit dans la table |
| Ecart | `(attendue - reelle) / pas`, en creneaux |

Comportements :

| Ecart | Etat | Comportement specifie |
|---|---|---|
| `< 0` (donnees au-dela de `t-pas`) | **fuite** | REFUS. Lire la cible invaliderait la prevision. |
| `= 0` | nominal | Servir. |
| `> 0` | retard | REFUS **par defaut** (voir ci-dessous). |

**La tolerance n'est pas deduite du pipeline : elle n'y existe pas.** Le
feature engineering suppose une grille sans trou jusqu'au dernier creneau ; un
retard d'un seul creneau decale `lag_1`, `moy_4` et toutes les fenetres courtes.
Techniquement, la seule tolerance sans perte est donc **zero creneau**.

Ce qui reste a decider est **operationnel** : si le batch de X minutes ne garantit
pas la fraicheur au creneau pres, faut-il refuser, ou completer les creneaux
manquants a zero ? Completer serait une **hypothese metier forte** (« pas de
ligne remontee = pas de transaction »), et non un choix technique — elle
transformerait un retard de collecte en absence d'activite, exactement la
confusion que le contrat zero/NaN interdit. Cette decision revient a l'encadrant
(§14).

Le controle est deja implemente et teste dans `_controler_fraicheur`, sans etre
branche au predicteur.

## 9. Calendrier

Les variables calendaires ne dependent **pas** de la table agregee : elles se
derivent de `date` seule, par jointure sur des fichiers de referentiel.

| Fichier | Role | Colonnes produites |
|---|---|---|
| `data/calendar/feries_civils.csv` | feries civils | via `_table_classes`, `_table_generiques` |
| `data/calendar/feries_religieux.csv` | Ramadan, Aids, feries religieux | `est_ramadan`, `jour_de_ramadan`, `part_de_ramadan`, `derniere_semaine_ramadan`, `est_aid_*`, `distance_aid_*` |
| `data/referentiel/classes_evenements.csv` | classes d'intensite mesurees en 4.7 | `ferie_effet_fort` / `_modere` / `_nul` |

Format : CSV `;`, UTF-8, colonnes `nom;date_debut;date_fin;type;source`, dates
`%Y-%m-%d`. Granularite **journaliere** : la jointure se fait sur `date`, puis se
propage a tous les creneaux du jour.

**Dependance critique — signalee, non corrigee.** Le referentiel religieux
s'arrete au **2026-08-26** (le civil au 2026-11-18). En date du **2026-08-18**,
il reste **8 jours** de couverture.

Comportement si un evenement futur manque : `_table_generiques` et
`_table_classes` utilisent `isin(...)` sur des ensembles de dates, et
`_table_ramadan` un `merge(how="left")` suivi de `fillna(0)`. Une date non
couverte recoit donc **silencieusement `est_ferie = 0`, `est_ramadan = 0`,
`ferie_* = 0`** — c'est-a-dire « jour ordinaire ». Aucune exception. Le modele
predirait un Aid comme un mardi quelconque, avec des ratios mesures a 0,20-0,23.

`annees_couvertes()` et `periode_couverte()` existent deja mais ne sont
appelees par aucun garde-fou du chemin d'inference.

## 10. Changement d'heure

Convention **constatee** (a reproduire, non a redefinir) :

1. **Horodatages naifs en heure locale.** Le panel porte `datetime64[ns]` sans
   fuseau, de bout en bout. Aucun `tz_localize`/`tz_convert` nulle part dans le
   chemin de donnees.
2. **La grille reste rigide a 96 creneaux.** Verifie sur les quatre bascules
   declarees (2025-02-23, 2025-04-06, 2026-02-15, 2026-03-22) : chacune porte
   exactement 96 slots, min 1, max 96.
3. **Une journee ne peut donc jamais avoir 92 ou 100 creneaux.**
4. Les creneaux **9 a 12** (02:00-03:00) de ces quatre journees sont mis a
   `pd.NA` par le masque d'anomalies, avec le motif
   « creneau 02h00-03h00 inexistant (printemps) ou vecu deux fois (hiver) ».

En inference, la table agregee doit fournir ces quatre journees **avec leurs 96
creneaux**. Le traitement du creneau 02:00-03:00 les jours de bascule reste a
decider (§14) : a l'entrainement il etait `NA` sur la **cible**, ce qui excluait
la ligne ; en inference il n'y a pas de cible a exclure, seulement des
decalages qui liront ces valeurs.

## 11. Organisation par produit

**Les features supposent une organisation `par produit puis par temps`**, et le
code le verifie :

- `verifier_tri()` (appele par les trois fonctions de `lag_rolling_features`)
  leve si la table n'est pas triee par `(produit, _horodatage)` ;
- `ajouter_decalages` : `groupby("produit", observed=True)[colonne].shift(k)` ;
- `ajouter_fenetres_glissantes` : `groupby(produit).shift(1)` **puis**
  `rolling(...)` regroupe a nouveau par produit ;
- `ajouter_fenetres_meme_creneau` : regroupement par **`(produit, creneau)`**.

Conditions necessaires pour eviter tout melange entre produits :

1. tri `(produit, _horodatage)` **avant** tout `shift` — non suppose, verifie ;
2. `groupby` present sur **chaque** operation decalee ;
3. index remis a plat (`reset_index(drop=True)`) apres tout filtrage ;
4. `observed=True` sur les `groupby` de colonnes `category`, sinon les produits
   absents creent des groupes vides ;
5. `produit` compare en **`str`** pour le tri (`astype(str)`) : trier sur un
   `category` suit l'ordre des **codes**, pas l'ordre alphabetique.

## 12. Categories

Les deux colonnes categorielles sont `produit` et `regime_tarifaire`. Leurs
niveaux sont **figes dans les artefacts** (section `pandas_categorical` du
`.txt`), et verifies identiques aux metadonnees JSON.

### `produit`

| Modele | Niveaux |
|---|---|
| `final_15min.txt` | 13 produits |
| `final_heure.txt` | 5 produits |

L'ordre est exactement `sorted()` de la liste des produits servis — consequence
de `astype("category")` applique **apres** `filtrer_perimetre_entrainement`.
C'est l'ordre qui compte : LightGBM encode par **code de categorie**, pas par
libelle.

**Convention d'inference :**

```python
pd.Categorical(valeurs, categories=modele.modalites_apprises()["produit"])
```

Les niveaux doivent venir de l'**artefact** (`modalites_apprises()`, deja
implemente en P3), jamais d'un `astype("category")` sur les donnees du lot :
scorer un seul produit produirait un unique niveau et donc le code `0`, celui
d'un autre produit.

- **Produit connu** : encode par sa position dans la liste gelee.
- **Produit inconnu** : rejet + alerte (regle existante, inchangee). Le registre
  de routage leve deja `ProduitInconnu` en amont.

### `regime_tarifaire`

| | |
|---|---|
| Ou construit | `calendar_features.ajouter_regime_tarifaire` |
| Source | `data/referentiel/tarification.csv` (`;`, UTF-8) |
| Type | `category` |
| Niveaux (les deux modeles) | `["frais_normaux", "frais_nuls", "sans_objet"]` |

Regle de construction : pour chaque `(produit, date_debut, date_fin)` du
referentiel, les lignes du produit dont la `date` tombe dans l'intervalle
recoivent le regime ; `date_fin` vide = regime **en cours**, borne a
`resultat["date"].max()`. Tout produit absent du referentiel recoit
`sans_objet` et `jours_depuis_bascule = NaN`.

**Point de vigilance (verifie, non bloquant).** `date_fin` vide est bornee a
`resultat["date"].max()`, c'est-a-dire la date maximale **du lot passe a la
fonction**. Le portage reste correct tant que le lot soumis au feature
engineering **contient la ligne a prevoir** — ce qui est le cas : seule sa
CIBLE est inconnue, sa date est presente. Verifie sur un lot en forme
d'inference (historique + ligne a prevoir) : le regime en cours est bien
propage a la ligne de `t`, avec `jours_depuis_bascule` continu.

La condition a respecter en P5-B est donc explicite : **ne jamais appeler
`ajouter_regime_tarifaire` sur l'historique seul**, puis joindre la ligne a
prevoir ensuite. Dans ce decoupage, la borne tomberait a `t - 1 pas` et la
ligne de `t` basculerait a `sans_objet` alors que le regime court toujours.

`jours_depuis_bascule = (date - date_debut).days`, `float32`, croit sans borne :
en inference il prendra des valeurs superieures a toutes celles vues a
l'entrainement. Extrapolation hors domaine pour un modele a arbres, qui
rabattra sur la derniere feuille apprise.

## 13. Points bloquants

| # | Point | Gravite | Nature |
|---|---|---|---|
| B-1 | Referentiel religieux epuise au **2026-08-26** (8 jours) ; une date non couverte devient silencieusement « jour ordinaire » | **haute** | donnees |
| B-2 | `regime_tarifaire` : borne « regime en cours » = max du lot ⇒ correct seulement si la ligne a prevoir est dans le lot (contrainte de decoupage pour P5-B) | moyenne | contrat |
| B-3 | Aucun garde-fou de fraicheur branche ; un retard decale tous les lags sans signal | **haute** | code |
| B-4 | Grille complete supposee partout, jamais verifiee a l'entree ; un `GROUP BY` la brise a 48 % | **haute** | contrat |
| B-5 | `moy_meme_creneau_28j` non-NaN des 14 j (`min_periods=14`) : profondeur courte non signalee | moyenne | code |
| B-6 | `jours_depuis_bascule` extrapole hors domaine d'entrainement | moyenne | modele |
| B-7 | Creneau 02:00-03:00 des 4 jours de bascule : convention d'inference non definie | moyenne | decision |
| B-8 | `horizon > 1` jamais couvert par l'entrainement | moyenne | perimetre |

## 14. Points a decider

1. **Prolonger les referentiels calendaires** (B-1) — bloquant des le 2026-08-26.
   Et : faut-il un garde-fou qui **refuse** de predire une date hors couverture,
   plutot que de la traiter en jour ordinaire ?
2. **`regime_tarifaire` en inference** (B-2) : la borne actuelle est correcte
   sous la contrainte de decoupage ci-dessus. Faut-il neanmoins la rendre
   explicite (`+inf` pour un regime en cours) pour ne pas dependre d'une
   propriete du lot ? Cela modifierait le chemin d'entrainement — a arbitrer.
3. **Tolerance de fraicheur** (B-3) : refus strict a zero creneau de retard, ou
   completion a zero des creneaux manquants ? Completer est une hypothese
   metier, pas un choix technique.
4. **Creneau 02:00-03:00 des jours de bascule** (B-7) : `NA` comme a
   l'entrainement, ou valeur observee ?
5. **Profondeur contractuelle** : confirmer 28 j / 90 j maintenant que la
   contrainte dominante est identifiee comme `moy_meme_creneau_28j` et non les
   decalages.
6. **Horizon** (B-8) : le contrat de production se limite-t-il a `horizon = 1` ?

---

## VERDICT DE COMPATIBILITE

> **Notre future table `produit` / `slot_start` / `nbre_transaction` peut-elle
> fournir assez d'information pour reproduire exactement le feature engineering
> de l'entrainement ?**

# ✅ OUI AVEC TRANSFORMATIONS

Le triplet est **suffisant en information** : les 47 (resp. 43) features s'en
derivent integralement, plus des referentiels sur fichiers. Aucune colonne
supplementaire n'est a demander a la base.

Il n'est pas suffisant **en forme**. Transformations necessaires, dans l'ordre :

| # | Transformation | Motif |
|---|---|---|
| T-1 | **Completer la grille** : produit x date x `range(1,97)` (resp. `0..23`), creneaux absents a `0` | §5 — sans quoi tous les lags derivent |
| T-2 | Deriver `date`, `slot` / `heure` depuis `slot_start` | noms internes du panel |
| T-3 | Garantir `slot_start` **naif** (aucun fuseau) | §10 |
| T-4 | Trier `(produit, _horodatage)`, `reset_index(drop=True)` | §11 |
| T-5 | Typer la cible en `Int32` nullable | §3, contrat zero/NaN |
| T-6 | Renommer `nbre_transaction` → `nb_transactions` | nom attendu par `src/features` |
| T-7 | Joindre les referentiels calendaires + tarification | §9, §12 |
| T-8 | Typer `produit` et `regime_tarifaire` en `category` avec les niveaux **de l'artefact** | §12 |
| T-9 | Ordonner les colonnes selon `modele.features` | LightGBM predit par position |
| T-10 | Charger **90 jours** d'historique, verifier **28 j** disponibles et la fraicheur a `t - 1 pas` | §6, §8 |

Ces transformations sont l'objet de P5-B. Le point bloquant **B-1** doit etre
tranche avant : il ne releve pas du portage mais du referentiel, et il tombe
dans 8 jours.
