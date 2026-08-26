# PREPARATION DE L'HISTORIQUE D'INFERENCE (etape P5-B)

Ce document accompagne le composant qui transforme la table agregee de la
source en grille temporelle exploitable par le feature engineering.

    produit / slot_start / nbre_transaction   (creuse)
                    |
                  P5-B
                    |
    grille complete, triee, sans trou, zeros explicites
                    |
                  P5-C   (features — non implemente)

Code : [src/inference/historique.py](../src/inference/historique.py)
Tests : [tests/test_inference_historique.py](../tests/test_inference_historique.py)
Amont : [docs/contrat_donnees_ml.md](contrat_donnees_ml.md) (P5-A)

Aucune feature n'est calculee, aucun `predict` n'est appele, aucun module de
`src/features`, `src/models` ou `src/data` n'est modifie.

---

## 1. Fonction utilisee pour construire la grille

**`src.data.aggregation.completer_grille` — celle de l'entrainement, reutilisee.**

La question posee en amont etait : *cette fonction peut-elle etre reutilisee
telle quelle ?* La reponse mesuree est **non telle quelle, oui via un adaptateur
mince** — et la logique de grille n'est ecrite qu'une fois, dans le module
d'entrainement.

Trois incompatibilites, toutes aux extremites, aucune dans le coeur :

| # | Incompatibilite | Traitement |
|---|---|---|
| I-1 | Elle attend `date` + `slot` (convention 1-96) ; l'inference apporte `slot_start` | traduction aller/retour (`_decouper_instant` / `_recomposer_instant`), conventions reprises de `calculer_slot` et `reaggregation.horodatage` |
| I-2 | Ses dates par defaut sont `donnees.date_debut/date_fin` — la periode d'entrainement | bornes passees explicitement, calculees par produit |
| I-3 | Elle construit **un** produit cartesien pour **tous** les produits, donc les memes dates pour tous | appel **par produit**, boucle dans `construire_historique` |

Le coeur — `MultiIndex.from_product`, `reindex`, `fillna(0)`, typage `Int32`,
controle de cardinalite — n'est ni copie ni reecrit. C'est la garantie que la
grille d'inference et la grille d'entrainement sont produites par le meme code.

La maille horaire passe par la meme fonction : `heure` lui est presentee comme
un `slot` de convention 1-24 (`heure + 1`), et la translation est defaite en
sortie. C'est la seule gymnastique du module, et elle evite d'ecrire une
deuxieme fonction de grille pour 24 creneaux.

### Un defaut de `completer_grille` en contexte d'inference

`completer_grille` applique `fillna(0)` sur la cible. Elle ne distingue donc pas
une ligne **absente** (a completer a zero) d'une ligne **presente dont la valeur
est declaree inconnue** (`pd.NA`).

A l'entrainement la question ne se pose pas : le masque d'anomalies passe
**apres** elle, jamais avant — c'est l'ordre imperatif documente en tete de
`src/data/aggregation.py`. En inference, la table peut deja porter des `pd.NA`.

Traitement retenu : les creneaux inconnus sont memorises **avant** l'appel et
restaures **apres**. La fonction d'entrainement n'est ni modifiee ni contournee.
Un invariant verifie en fin de construction leve `DonneesInvalides` si le compte
de `pd.NA` a change entre l'entree et la sortie — ce controle a effectivement
attrape le defaut pendant le developpement.

---

## 2. Format d'entree

Celui du contrat P5-A, sans ajout :

| Colonne | Type | Contrainte |
|---|---|---|
| `produit` | `str` | libelle exact du registre de routage |
| `slot_start` | `datetime64[ns]` **naif** | aligne sur le pas de la maille |
| `nbre_transaction` | entier nullable `>= 0` | `0` = absence reelle, `pd.NA` = inconnu |

La table peut etre — et sera normalement — **creuse** : un `GROUP BY` SQL ne
remonte pas les creneaux vides. C'est le cas nominal, pas une anomalie.

Le validateur de P5-A (`controler_table_agregee`) est appele et **jamais
contourne**. Ses anomalies sont en revanche **triees** :

* **bloquantes** : colonnes absentes, type errone, fuseau horaire, doublon sur
  `(produit, slot_start)`, creneau non aligne, table vide ;
* **non bloquantes ici** : grille incomplete, profondeur insuffisante.

Le tri n'est pas une indulgence. Le validateur repond a « cette table est-elle
deja conforme ? » ; ce module repond a « comment la rendre conforme ? ». Exiger
une grille complete en entree le rendrait sans objet : il n'aurait plus rien a
completer. Les memes controles redeviennent **tous** bloquants en sortie —
`verifier_grille_conforme` repasse la grille construite au validateur en mode
strict, fraicheur comprise. C'est la boucle qui ferme l'etape.

---

## 3. Format de sortie

| | 15 min | heure |
|---|---|---|
| Colonnes | `produit`, `slot_start`, `date`, `slot`, `nb_transactions` | `produit`, `slot_start`, `date`, `heure`, `nb_transactions` |
| Creneaux/jour | 96 | 24 |
| Convention | `slot` 1-96 | `heure` 0-23 |

Types : `produit` en `str` (**pas** `category`), `slot_start` et `date` en
`datetime64[ns]` naif, `slot` en `int16`, `heure` en `int8`, `nb_transactions`
en **`Int32` nullable**.

Deux choix meritent d'etre justifies :

* **`nb_transactions` en `Int32` nullable** : c'est le seul type qui porte a la
  fois l'entier et `pd.NA`. Un `float64` ferait passer un inconnu d'entree pour
  un NaN de calcul ; un `int64` ne pourrait pas le porter du tout. C'est le type
  contractuel du panel, conserve a l'identique.
* **`produit` en `str` et non `category`** : les niveaux categoriels doivent
  venir de l'**artefact du modele** (`modalites_apprises()`), jamais des donnees
  du lot. Typer ici en `category` sur un lot mono-produit produirait un unique
  niveau, donc le code `0` — celui d'un autre produit. P5-C applique les niveaux
  geles.

Ordre : trie par `(produit, slot_start)`, index remis a plat
(`reset_index(drop=True)`). Ce sont les preconditions exactes de `verifier_tri`
et de tous les `groupby(...).shift(...)` de `src/features`.

`slot_start` est **conserve** en plus de `(date, slot)` : c'est la cle du
contrat d'inference, et P5-C en aura besoin pour se raccorder a
`DemandePrevision.instant`.

**Determinisme** : verifie par deux tests. Deux appels sur la meme entree
produisent des tables identiques, et melanger l'ordre des lignes d'entree ne
change pas la sortie — un `GROUP BY` SQL ne garantit aucun ordre.

---

## 4. Les trois absences, qui ne doivent jamais etre confondues

C'est la raison d'etre du module.

| Cas | Situation | Traitement | Ou c'est decide |
|---|---|---|---|
| **A** | creneau sans transaction | `0` — la grille le **cree** | `completer_grille` |
| **B** | valeur inconnue / retard de la source | `pd.NA` preserve, ou creneau **non fabrique** | restauration des NA + `_tronquer_au_dernier_observe` |
| **C** | avant le debut reel de l'historique | rien — la grille ne descend pas sous la premiere observation | bornes par produit |

### Le cas B est le plus perfide

Un retard de collecte remonte exactement comme une absence de transaction :
**une ligne qui n'est pas la**. Rien, dans une ligne prise isolement, ne les
distingue.

La seule defense est **temporelle** : le retard se voit au **bord**, pas au
milieu. Un trou interieur est encadre par des observations qui prouvent que la
source a couvert la periode — c'est une absence de transaction, il vaut 0. Un
manque en bord droit n'a aucune garantie de ce genue.

D'ou la regle : **le remplissage a zero est borne au dernier creneau observe, et
jamais au-dela.**

### Asymetrie voulue entre les deux bords

`completer_grille` raisonne en **journees entieres**. Il faut donc defaire son
travail d'un cote et pas de l'autre :

* **bord gauche conserve** : les creneaux du jour de naissance anterieurs a la
  premiere transaction sont de **vrais zeros** — le produit existait ce jour-la,
  il n'a simplement rien enregistre avant ;
* **bord droit tronque** : si la derniere observation tombe a 10:15, les
  creneaux 10:30-23:45 ne sont **pas** fabriques. Les garder ferait pire que
  mentir : `max(slot_start)` remonterait a 23:45 quelle que soit la realite de
  la collecte, et le controle de fraicheur deviendrait **aveugle**.

---

## 5. Bornes temporelles

**Chaque produit a ses propres bornes** : sa premiere et sa derniere
observation. Pas les extremes globaux du lot.

Mesure sur le panel livre, qui justifie ce choix — les 46 produits naissent
entre le **2025-01-01** et le **2026-06-19** :

| Produit | Premiere activite |
|---|---|
| `retrait`, `versement propre`, … | 2025-01-01 |
| `Commercant to commercant emission` | 2025-04-22 |
| `MINTROUTE`, `CTM` | 2026-04-29 |
| `Micro Paiement - Commercant to commercant Emission` | 2026-06-19 |

Aligner tous les produits sur le minimum global fabriquerait **quinze mois de
zeros fictifs** pour `MINTROUTE` — precisement ce que `_tronquer_cycle_de_vie`
retire a l'entrainement. L'entrainement s'en protege **apres** coup ; en
inference on s'en protege **avant**, en ne fabriquant jamais ces lignes.

La deuxieme raison est celle du §4 : etendre un produit en retard jusqu'au
maximum global le remplirait de zeros et rendrait son retard invisible.

Un produit absent du lot n'apparait simplement pas dans le rapport. Ce module ne
connait que ce qu'on lui donne — statuer sur son sort appartient au routage
(`ProduitInconnu`) et a P5-E, pas a la couche de grille.

---

## 6. Historique : quatre profondeurs distinctes

`profondeur_a_charger(instant_prevu, maille, jours=None)` calcule la fenetre a
demander a la source. Elle **ne lit rien** : le branchement a la base appartient
a P5-D.

La borne haute est **`t - un pas`**, jamais `t` : charger le creneau `t` ferait
de `lag_1` la cible elle-meme.

| Grandeur | 15 min | heure | Origine |
|---|---|---|---|
| **demandee** | parametre `jours` | idem | choix de l'appelant |
| **recommandee** (defaut) | 90 j | 90 j | `HISTORIQUE_ML` |
| **contractuelle** | 28 j | 28 j | `moy_meme_creneau_28j` |
| **minimale (calculable)** | 14 j | 7 j | decalage le plus long |
| **reellement disponible** | mesuree | mesuree | `EtatProduit.jours` |

La valeur de 90 jours n'est **pas imposee** : c'est le defaut, et le parametre
est explicite pour que le choix reste celui de l'appelant. La profondeur
disponible est **mesuree et rapportee**, jamais transformee en decision.

Un historique court n'est **pas** un refus : la grille est produite, la mesure
est remontee, et l'arbitrage revient a P5-E qui dispose du contexte d'appel.

---

## 7. Fraicheur

Le controle est **prepare et mesure**, conformement a P5-A §8. Aucun mecanisme
de recuperation automatique n'est cree.

Derniere observation exigee : **`instant_prevu - un pas`**.

| `retard_creneaux` | Etat | Signification |
|---|---|---|
| `< 0` | **fuite** | la table depasse `t - 1 pas` : `lag_1` lirait la cible |
| `= 0` | **nominal** | servir |
| `> 0` | **retard** | tolerance technique : **zero creneau** |
| `None` | non evalue | aucun `instant_prevu` fourni — la fraicheur n'est pas inventee |

Exemple 15 min, prevision a `t = 08:00` : `07:45` est nominal, `07:30` est un
retard d'un creneau.

**Les creneaux en retard ne sont pas completes a zero.** Le combler serait poser
« pas de ligne remontee = pas de transaction » — une hypothese metier forte, pas
un choix technique, et la decision revient a l'encadrant (P5-A §14.3). Le
comportement actuel est donc explicite : **constater et remonter**.

### La distinction demandee pour P5-E

P5-A signalait que le code ne permettait pas de distinguer *historique
insuffisant* de *historique en retard*. **Le composant les distingue desormais**,
par deux grandeurs independantes de `EtatProduit` :

| Situation | Grandeur | Question |
|---|---|---|
| historique **insuffisant** | `jours` + `profondeur_suffisante(maille, niveau)` | l'historique est-il assez **profond** ? |
| historique **en retard** | `retard_creneaux` + `est_a_jour` | l'historique va-t-il assez **loin** ? |

Elles sont orthogonales : un produit peut avoir 90 jours d'historique et etre en
retard de trois creneaux, ou etre parfaitement a jour avec cinq jours
d'anteriorite. Les deux statuts correspondants existent deja dans
`STATUTS_RESULTAT` (`historique_insuffisant`, `donnees_invalides`) ; leur
branchement appartient a P5-E.

---

## 8. Changement d'heure

La convention de P5-A est **reproduite, pas redefinie**. Aucune logique de
fuseau n'est introduite.

* horodatages **naifs**, de bout en bout ;
* grille **rigide** : 96 creneaux (resp. 24), toujours ;
* une journee ne peut jamais avoir 92 ni 100 creneaux.

Verifie sur les quatre bascules declarees (`2025-02-23`, `2025-04-06`,
`2026-02-15`, `2026-03-22`), en fixture **et** sur le panel reel.

Les creneaux 9-12 (02:00-03:00) suivent la regle generale, sans traitement
special : absents en entree ils valent `0`, declares inconnus ils restent
`pd.NA`. Le choix entre les deux est la decision **B-7**, laissee a l'encadrant.

> **Suite en P5-D.** Le masquage effectif de ces creneaux cote inference est
> desormais assure par le referentiel versionne `data/referentiel/anomalies.csv`,
> orchestre par `src/inference/preparation.py`. Aucune date n'y est generee a
> partir d'une regle calendaire. Voir `docs/preparation_inference.md`.

### Constat sur l'artefact livre — a signaler

P5-A §10 documente que ces creneaux sont mis a `pd.NA` par le masque
d'anomalies. **Ce n'est pas ce que porte `panel_15min.parquet` sur disque** : le
fichier contient **zero** valeur inconnue au total, et ces creneaux y valent 0.

Il a ete ecrit le **2025-08-04**, avant que les periodes suspectes ne soient
declarees en configuration, et n'a pas ete regenere depuis. Les tests constatent
donc l'artefact **reel**, pas la specification.

Regenerer le panel sort du perimetre de P5-B, qui interdit explicitement de
reecrire les donnees d'entrainement. **Le point est signale, non corrige.**

---

## 9. Validation sur donnees reelles

Protocole du test de reference, sur un extrait de `panel_15min.parquet`
(**lecture seule**, deux produits, trois mois) :

1. extraire un morceau reel du panel ;
2. le rendre **creux** en retirant les lignes a zero — exactement ce que
   renverrait un `GROUP BY` SQL ;
3. le repasser dans `construire_historique` ;
4. comparer **valeur par valeur** a l'original.

Resultat : **reconstruction exacte**, aux 4 creneaux du bord droit pres.

Cet ecart est structurel et attendu. Le panel se termine a 23:45 pour tous les
produits, parce que l'entrainement connait ses bornes par la configuration. Une
table creuse s'arrete a la derniere transaction **observee** : sur cet extrait,
`retrait` n'emet plus apres le slot 92 du 2026-03-31. Le module refuse de
fabriquer ces 4 creneaux — c'est le comportement voulu du §4, et le test verifie
que **seul** le bord droit est concerne, jamais un creneau interieur.

Meme demonstration a la maille horaire, apres re-agregation par la fonction
d'entrainement (`reagreger`).

**Verification finale, la plus parlante.** Les vraies fonctions de features ont
ete branchees sur la sortie, **sans aucune modification** :

```
table creuse -> P5-B -> ajouter_decalages
                     -> ajouter_fenetres_glissantes
                     -> ajouter_fenetres_meme_creneau
                     -> ajouter_variables_temporelles
```

`verifier_tri` passe, et `lag_96` designe bien **hier a la meme heure** :
sur `retrait`, `lag_96` au 2026-02-01 10:00 vaut 28, soit exactement la valeur
observee au 2026-01-31 10:00. C'est la propriete que toute l'etape existe pour
garantir — sur une grille trouee, ce meme `lag_96` aurait pointe plusieurs jours
en arriere sans lever la moindre exception.

---

## 10. Tests

45 tests dans `tests/test_inference_historique.py`, **tous verts**.

| # | Couverture | Etat |
|---|---|---|
| 1 | grille 15 min complete (96/jour) | OK |
| 2 | grille horaire complete (24/jour) | OK |
| 3 | creneau absent -> 0 (exemple du contrat, valeur par valeur) | OK |
| 4 | absence confirmee != retard source (deux bords) | OK |
| 5 | doublon `(produit, slot_start)` -> refus | OK |
| 6 | timestamp hors frequence / tz-aware -> refus | OK |
| 7 | produit absent, table vide, maille `jour` | OK |
| 8 | plusieurs produits, aucun melange | OK |
| 9 | historique court detecte, non bloquant | OK |
| 10 | fraicheur : nominal / retard / fuite / non evalue | OK |
| 11 | changement d'heure (4 bascules, fixture + reel) | OK |
| 12 | unicite et tri `(produit, slot_start)` | OK |
| 13 | compatibilite panel reel, 15 min **et** horaire | OK |
| 14 | determinisme (2 appels + ordre d'entree melange) | OK |
| — | `pd.NA` preserve, entree non modifiee, validateur non contourne | OK |

Non-regression : **286 tests** verts sur P1, P2, P3, P4, P5-A, P5-B et le
registre de routage. Aucun echec, aucun echec preexistant dans ce perimetre.

---

## 11. Points reportes

### A P5-C

| # | Point |
|---|---|
| C-1 | Typer `produit` en `category` avec les niveaux **geles de l'artefact** (`modalites_apprises()`), jamais depuis les donnees du lot |
| C-2 | Joindre les referentiels calendaires et la tarification |
| C-3 | **Ne jamais appeler `ajouter_regime_tarifaire` sur l'historique seul** : la borne « regime en cours » vaut `max(date)` du lot, donc la ligne de `t` doit etre dans le lot (B-2) |
| C-4 | Ordonner les colonnes selon `modele.features` — LightGBM predit par position |
| C-5 | Renommer / aligner la cible et ajouter la ligne a prevoir a la grille |

### A P5-E

| # | Point |
|---|---|
| E-1 | Politique de refus sur `retard_creneaux > 0` (tolerance technique : zero creneau) |
| E-2 | Politique de refus sur `retard_creneaux < 0` — **fuite**, refus recommande |
| E-3 | Politique sur profondeur insuffisante, avec les trois seuils disponibles |
| E-4 | Branchement des statuts `historique_insuffisant` / `donnees_invalides` |

### A l'encadrant

| # | Point | Gravite |
|---|---|---|
| B-1 | Referentiel religieux epuise au **2026-08-26** — une date non couverte devient silencieusement « jour ordinaire » | **haute** |
| B-7 | Creneau 02:00-03:00 des bascules : `NA` ou valeur observee ? | moyenne |
| — | Tolerance de fraicheur : refus strict, ou completion a zero (hypothese metier) ? | **haute** |
| — | `panel_15min.parquet` anterieur aux periodes suspectes declarees : 0 `NA` sur disque la ou la specification en attend | moyenne |

---

## VERDICT

> **Est-ce que P5-B produit exactement la structure temporelle necessaire pour
> que les fonctions de features existantes puissent etre appelees sans modifier
> leur logique ?**

# ✅ OUI

Demontre, et pas seulement affirme : les quatre fonctions de `src/features`
concernees par la structure temporelle ont ete appelees sur la sortie du
composant, **sans modification**. `verifier_tri` passe, et `lag_96` designe bien
hier a la meme heure sur donnees reelles.

Les transformations restantes du contrat P5-A (T-6 a T-9 : referentiels,
categorielles gelees, ordre des colonnes) ne concernent **pas** la structure
temporelle. Elles relevent de P5-C et n'exigent aucune modification de la
logique existante non plus.

Une reserve, connue et bornee : le **bord droit** d'une table creuse s'arrete a
la derniere transaction observee, la ou le panel d'entrainement va jusqu'a
23:45. Ce n'est pas un defaut a corriger — c'est la condition meme du controle
de fraicheur.
