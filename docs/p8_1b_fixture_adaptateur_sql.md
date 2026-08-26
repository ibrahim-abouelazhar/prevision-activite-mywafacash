# P8-1B — Fixture SQL simulée et adaptateur

**Statut :** terminé. Ne couvre pas P8-2.
**Portée :** couche d'alimentation uniquement. Aucun modèle, aucune feature,
aucune décision scientifique n'est touchée.

---

## 1. Pourquoi l'adaptateur existe

La future table `monitoring_activite_produits` ne parle pas la langue du moteur.

| Elle dit | Le moteur attend |
|---|---|
| `produit_id` (entier) | `produit` (libellé exact du registre) |
| `date_plage` + `plage_horaire_id` + `niveau_agregation` | `slot_start` (horodatage unique) |
| `nb_transactions` | `nbre_transaction` |

Sans couche dédiée, cette traduction se ferait un peu partout dans le code, avec
le risque qu'elle diverge d'un appelant à l'autre. L'adaptateur la fait **une
seule fois**, à l'entrée, et le moteur reste **strictement inchangé**.

```
SQL Server réel (plus tard)   ┐
                              ├─►  adapter_source_sql()  ─►  table normalisée
fixture locale (aujourd'hui)  ┘                                    │
                                                                   ▼
                                                        preparer_historique()
                                                                   │
                                                        construire_features()
                                                                   │
                                                          Predicteur → LightGBM
```

Le renommage `nb_transactions → nbre_transaction` se fait dans l'adaptateur. Le
renommage suivant, vers le nom interne du panel, reste la responsabilité de
`src/inference/historique.py`, qui le faisait déjà (`COLONNE_CIBLE_PANEL`) et
qui n'a pas été modifié.

---

## 2. Structure de la future table SQL

| Colonne | Rôle | Dans le contrat ML ? |
|---|---|---|
| `date_plage` | Jour mesuré, à minuit | ✅ via `slot_start` |
| `plage_horaire_id` | Index du créneau, **1-indexé** | ✅ via `slot_start` |
| `heure_debut` | Début du créneau | ⚙️ contrôle seulement |
| `heure_fin` | Fin du créneau | ⚙️ contrôle seulement |
| `niveau_agregation` | `15min` \| `heure` \| `jour` | ✅ sélection de maille |
| `produit_id` | Entier 1..46 | ✅ via `produit` |
| `nb_transactions` | Comptage | ✅ → `nbre_transaction` |
| `date_creation` | Métadonnée d'alimentation | ⚙️ contrôle non bloquant |
| `date_derniere_maj` | Métadonnée d'alimentation | ⚙️ contrôle non bloquant |
| `pay_id`, `region_id`, `ville_id`, `secteur_id`, `montant_total` | Dimensions / mesure annexes | ❌ **exclues** |

Les cinq dernières sont **délibérément hors contrat** : les deux modèles ont été
entraînés sur un panel national, tous canaux confondus. Les injecter changerait
la définition de la cible. Si elles sont présentes dans la source, l'adaptateur
les ignore sans erreur (test dédié).

`heure_debut` / `heure_fin` sont **redondantes** avec `(date_plage,
plage_horaire_id)`. Cette redondance est traitée comme un **contrôle**, jamais
comme une seconde source : en cas de désaccord l'adaptateur **refuse**, il ne
choisit pas silencieusement l'une des deux versions.

---

## 3. Mapping `produit_id → produit`

Fichier : **`data/referentiel/produits.csv`** (séparateur `;`, UTF-8).
Chargement et contrôles : `src/data/referentiel_produits.py`.

### Statut du mapping

> ⚠️ Ces identifiants sont **définis par le projet**, en accord avec
> l'encadrant, en attendant l'accès à la base réelle. Ils **ne sont pas** un
> mapping découvert dans la vraie base.

Ils sont néanmoins destinés à être **conservés** lors de l'intégration : c'est la
contrepartie de les avoir choisis nous-mêmes.

### Ordre retenu

**Tri lexicographique croissant** des 46 libellés du registre
`config/routage_produits.yaml`, appliqué une fois puis figé dans le CSV.

Ce critère est choisi parce qu'il est **reproductible** et indépendant de l'ordre
d'écriture du YAML : deux relectures du registre rendent le même mapping. Un
ordre « métier » aurait été plus lisible mais non vérifiable automatiquement.

Aucun libellé n'est renommé, réaccentué ni corrigé. Les fautes historiques
(`Paiment facture`, casse irrégulière de `emission cash express`) sont
**conservées telles quelles** : les corriger romprait la jointure avec le
registre et le panel.

### Contrôles garantis

`valider_referentiel` et `verifier_coherence_registre` vérifient, à chaque
chargement :

- exactement **46** produits ;
- `produit_id` **uniques**, sans valeur manquante ;
- `produit_id` **dans 1..46** ;
- libellés **uniques** ;
- correspondance **exacte** avec le registre de routage — ni perte, ni ajout.

Chacun de ces contrôles a un test qui le met en échec volontairement.

---

## 4. Conventions de maille

### 4.1 — 15 minutes (`niveau_agregation = "15min"`)

`plage_horaire_id` ∈ **1..96**, **1-indexé** :

| id | créneau |
|---|---|
| 1 | 00:00 |
| 41 | 10:00 |
| 96 | 23:45 |

```
slot_start = date_plage + (plage_horaire_id - 1) × 15 min
heure_debut = slot_start
heure_fin   = slot_start + 15 min
```

### 4.2 — Horaire (`niveau_agregation = "heure"`)

`plage_horaire_id` ∈ **1..24**, même convention 1-indexée :

```
slot_start = date_plage + (plage_horaire_id - 1) × 1 h
heure_fin  = slot_start + 1 h
```

### 4.3 — Journalier (`niveau_agregation = "jour"`)

`plage_horaire_id`, `heure_debut` et `heure_fin` sont **NULL**. `date_plage`
désigne le jour entier.

**Un agrégat journalier n'est jamais éclaté en 96 créneaux.** L'adaptateur
reconnaît la forme, **valide** qu'elle est bien nulle sur les trois colonnes
(sinon refus), puis **écarte** les lignes en les comptant dans le rapport.

`adapter_source_sql(..., niveau="jour")` lève `DonneesInvalides` : aucun modèle
15 min / heure ne doit être alimenté par un agrégat journalier. Les règles de
Classe 2 (`regle_paie`, `mm7`, `mm56`) ont leur propre chemin d'entrée,
`Predicteur(historique=...)`, qui n'est pas touché ici.

---

## 5. Produits hors périmètre

> `"Hors périmètre"` **n'est pas** une valeur de `niveau_agregation`.

Un produit hors périmètre conserve sa **vraie maille SQL** (par ex. `15min`,
`plage_horaire_id = 41`). Son statut vient **exclusivement du registre de
routage**. Aucune notion SQL `hors_perimetre` n'a été créée, et le registre n'a
pas été modifié.

Conséquence, vérifiée par test : un produit hors périmètre traverse l'adaptateur
normalement — il n'est ni transformé en produit inconnu, ni écrasé en zéro, ni
perdu — puis le `Predicteur` le refuse au routage, avec
`statut = "hors_perimetre"` et `prediction = None`, **sans charger le moindre
artefact LightGBM**.

Une valeur `"hors_perimetre"` trouvée dans `niveau_agregation` est **rejetée**.

---

## 6. `date_creation` et `date_derniere_maj`

Ce sont des **métadonnées d'alimentation de la base**, pas des mesures.

- ❌ ne sont **pas** des features ; elles n'entrent jamais dans LightGBM ;
- ❌ ne **franchissent pas** l'adaptateur (test dédié) ;
- ❌ ne **remplacent pas** le contrôle de fraîcheur P6, qui raisonne sur
  `slot_start` et reste inchangé.

Trois contrôles de cohérence sont effectués, tous **non bloquants**, remontés
dans `RapportAdaptation.avertissements` :

1. valeur manquante ou invalide ;
2. `date_derniere_maj` antérieure à `date_creation` ;
3. `date_creation` antérieure à `date_plage` (ligne créée avant le jour mesuré).

**Ils sont non bloquants par construction.** Les rendre bloquants créerait une
politique de fraîcheur concurrente de celle de P6 — ce que P8-1B interdit
explicitement. Aucune politique métier nouvelle n'a été inventée.

---

## 7. Contrats

### Entrée — `COLONNES_SOURCE`

```
date_plage | plage_horaire_id | heure_debut | heure_fin | niveau_agregation
           | produit_id | nb_transactions | date_creation | date_derniere_maj
```

### Sortie — contrat P5-A, inchangé

```
produit (str) | slot_start (datetime64[ns]) | nbre_transaction (Int32)
```

Les trois noms viennent de `src/inference/contrat_donnees.py`
(`COLONNE_PRODUIT`, `COLONNE_INSTANT`, `COLONNE_CIBLE`) — ils sont **importés**,
jamais réécrits en dur.

Le type **`Int32` nullable** est délibéré : c'est le seul qui porte à la fois les
entiers et `pd.NA`. Un `float64` ferait passer un NA d'entrée pour un NaN de
calcul ; un `int64` ne pourrait pas le porter du tout. C'est le type que
`construire_historique` attend déjà.

La table est **creuse** : c'est le cas nominal, un `GROUP BY` SQL ne remonte pas
les créneaux vides. Le remplissage appartient à `preparer_historique`, qui sait
le faire sans fuite temporelle. **L'adaptateur n'invente aucune ligne.**

---

## 8. Zéro, NA, négatif

| Cas | Traitement | Justification |
|---|---|---|
| `0` | **reste `0`** | un vrai zéro est une activité nulle observée |
| `NA` | **reste `NA`** | absence d'information, ≠ activité nulle |
| négatif | **REJET** | voir ci-dessous |

Aucune conversion `0 → NA` ni `NA → 0` n'a lieu, dans aucun sens. C'est la règle
la plus sensible du contrat P5-A, et elle a trois tests dédiés.

**Valeurs négatives — politique documentée : rejet.** Ce n'est pas une politique
inventée ici mais la lecture stricte du contrat, où la cible est un *comptage*.
Un comptage négatif n'est pas une activité faible, c'est une incohérence de la
source ; l'absorber en zéro ou en NA fabriquerait de la donnée. Le cas est donc
remonté à l'appelant, et **l'arbitrage métier (extourne ? correction de la
source ?) revient à l'encadrant**.

---

## 9. Ce qui est simulé

Fichier : `src/data/fixture_sql.py`. Deux générateurs, **rien n'est écrit sur
disque** — tout est produit en mémoire, précisément pour qu'aucun fichier de
données simulées ne puisse être confondu avec une donnée réelle. Toute table
produite porte l'attribut `origine = "FIXTURE_TEST_P8_1B_NON_PRODUCTION"`.

### `fixture_depuis_panel` — la fixture de parité

Ré-encode un extrait du **panel d'entraînement réel** au format SQL. Les
comptages ne sont **pas** simulés : seule la *présentation* l'est. C'est ce qui
rend le test de parité concluant.

### `fixture_synthetique` — la fixture de forme

Fabriquée de toutes pièces, valeurs Poisson à graine fixe. Contient
volontairement : 90 jours consécutifs, les trois mailles dans la même table, de
vrais zéros écrits explicitement, des trous réels (lignes absentes ≠ zéro), et un
produit hors périmètre portant sa vraie maille SQL.

> Les valeurs de `fixture_synthetique` sont **arbitraires**. Elles ne doivent
> servir à aucune mesure, aucune métrique, aucune conclusion scientifique.

---

## 10. Ce qui reste à confirmer avec la vraie base

| # | Point ouvert | Impact si l'hypothèse est fausse |
|---|---|---|
| 1 | **`plage_horaire_id` est-il 1-indexé ?** Convention fixée par P8-1B §3, non vérifiée en base. | Décalage systématique d'un créneau sur **toutes** les prédictions. Critique. |
| 2 | **Libellés des mailles** : `"15min"`, `"heure"`, `"jour"` exactement ? | Refus au chargement — bruyant, donc sans risque silencieux. |
| 3 | **Numérotation réelle des produits.** Nos IDs 1..46 devront être imposés ou remappés. | Confusion de produits. À verrouiller par le contrôle de cohérence registre. |
| 4 | **Libellés en base** identiques, accents compris, à ceux du registre. | Jointure rompue → `produit_id absent du referentiel`. |
| 5 | **Granularité des lignes** : la table est-elle déjà agrégée au national, ou faut-il sommer sur `region_id` / `ville_id` / `pay_id` ? | Si non agrégée, doublons `(produit, slot_start)` → refus. Un `GROUP BY` sera à ajouter dans le lecteur SQL. |
| 6 | **Valeurs négatives** existent-elles réellement ? Politique = rejet, à confirmer. | Refus de lots entiers. |
| 7 | **Sémantique de `date_creation`** : création de la ligne ou de la transaction ? | Aucun — contrôles non bloquants. |

Le point **5** est le plus probable en pratique et le plus facile à corriger ; le
point **1** est le plus dangereux car un décalage d'un créneau ne lève aucune
erreur.

---

## 11. Remplacer la fixture par SQL Server réel

L'adaptateur est **agnostique de la source** : il consomme un `DataFrame`. Il
suffit d'ajouter un lecteur, sans toucher ni à l'adaptateur ni au moteur.

```python
# src/data/lecteur_sql.py  (à écrire en P8-2, PAS dans P8-1B)
import pandas as pd
from sqlalchemy import create_engine
from src.data.adaptateur_sql import COLONNES_SOURCE

def lire_monitoring(debut, fin, niveau, connexion) -> pd.DataFrame:
    requete = f"""
        SELECT {', '.join(COLONNES_SOURCE)}
        FROM monitoring_activite_produits
        WHERE niveau_agregation = ?
          AND date_plage >= ? AND date_plage < ?
    """
    return pd.read_sql(requete, connexion, params=(niveau, debut, fin))
```

Puis, à l'appel, une seule ligne change :

```python
# aujourd'hui
source = fixture_depuis_panel([...], debut, fin, "15min")
# demain
source = lire_monitoring(debut, fin, "15min", connexion)

# identique dans les deux cas :
table, rapport = adapter_source_sql(source, "15min")
resultat = Predicteur(tables_agregees={"15min": table}).predire(demande)
```

**Profondeur à charger :** 90 jours (`HISTORIQUE_ML[maille]["jours_recommandes"]`).
Le minimum contractuel est 28 jours ; en deçà de 14 jours (15 min) ou 7 jours
(heure), au moins une feature est NaN par construction.

Les tests de `tests/test_adaptateur_sql_p8_1b.py` restent valables tels quels :
ils testent l'adaptateur, pas la fixture. Il suffira d'ajouter un test
d'intégration sur le lecteur.

---

## 12. Non-régression

Vérifié par `git status` / `git diff` :

- ✅ aucun fichier de `src/features/` modifié ;
- ✅ aucun modèle modifié, aucun réentraînement ;
- ✅ aucune modification scientifique ;
- ✅ politique d'anomalies inchangée ;
- ✅ contrôle de fraîcheur P6 inchangé ;
- ✅ **registre de routage `config/routage_produits.yaml` inchangé** ;
- ✅ test final scellé (2026-05-18) non lu — tous les instants utilisés sont
  antérieurs (2026-05-04) ;
- ✅ aucune nouvelle fuite temporelle : l'adaptateur ne calcule aucune feature,
  ne décale rien et n'invente aucune ligne.

Trois fichiers apparaissent modifiés dans `git status`
(`data/referentiel/README.md`, `requirements.txt`,
`src/calendar/calendrier_maroc.py`). Les deux derniers l'étaient **déjà avant**
P8-1B ; seul le README du référentiel a été complété ici, pour documenter
`produits.csv`.

---

## 13. Fichiers

| Fichier | Nature |
|---|---|
| `data/referentiel/produits.csv` | créé — mapping des 46 produits |
| `src/data/referentiel_produits.py` | créé — chargement + contrôles |
| `src/data/adaptateur_sql.py` | créé — adaptateur |
| `src/data/fixture_sql.py` | créé — fixtures simulées |
| `tests/test_adaptateur_sql_p8_1b.py` | créé — 59 tests |
| `docs/p8_1b_fixture_adaptateur_sql.md` | créé — ce document |
| `data/referentiel/README.md` | complété — section `produits.csv` |
