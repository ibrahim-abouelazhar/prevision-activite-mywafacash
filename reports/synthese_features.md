# Synthèse — étape 5, feature engineering

Trois jeux de variables construits par `python -m src.features.build_features --toutes`,
entièrement pilotés par `config/config.yaml`. **403 tests passent, `ruff` propre.**

| Maille | Lignes | Colonnes | Train | Test | Mémoire | Produits |
|---|---:|---:|---:|---:|---:|---:|
| `15min` | 2 020 182 | 55 | 1 764 922 | 255 260 | 309 Mo | **42** / 46 |
| `heure` | 514 656 | 50 | 450 768 | 63 888 | 67 Mo | **44** / 46 |
| `jour` | 21 140 | 40 | 18 478 | 2 662 | 2 Mo | **42** / 46 |

---

## 1. Inventaire des colonnes par famille

### Cible et clés
| Colonne | Définition |
|---|---|
| `nb_transactions` | Cible. `Int32` nullable — `0` = absence réelle, `pd.NA` = inconnu |
| `produit` | Libellé de service, `category` — **aucun encodage one-hot**, LightGBM le gère nativement |
| `date`, `slot` / `heure` | Clés temporelles |
| `donnee_suspecte`, `dans_perimetre` | Marqueurs hérités du panel |

### Temporelles cycliques (5.1) — **les deux formes**
| Colonne | Définition |
|---|---|
| `creneau` + `creneau_sin`/`_cos` | Position dans la journée (période 96 à 15 min, 24 à l'heure ; sans objet au jour) |
| `jour_semaine` + `_sin`/`_cos` | Jour de semaine (période 7) |
| `est_weekend`, `est_dimanche` | Le dimanche est le seul jour réellement à part (ratio 0,55 en 4.7) |
| `jour_du_mois`, `jours_depuis_debut_mois`, `jours_avant_fin_mois`, `mois` | Position dans le mois |

Entier brut **et** sinus/cosinus sont produits : l'encodage cyclique est indispensable aux modèles linéaires et aux réseaux, mais n'apporte presque rien aux arbres. **L'arbitrage revient à l'analyse d'importance de l'étape 8.4.**

### Calendaires (5.4) — architecture hybride
| Colonne | Définition |
|---|---|
| `est_ramadan`, `jour_de_ramadan`, `part_de_ramadan`, `derniere_semaine_ramadan` | L'effet **s'inverse en fin de mois** (0,66–0,77 puis **1,23**) : un binaire moyennerait une baisse de 30 % et une hausse de 23 % |
| `est_aid_fitr`/`_adha`, `distance_aid_fitr`/`_adha` | Distance **signée**, fenêtre ±7 jours |
| `ferie_effet_fort` / `_modere` / `_nul` | Classes d'**intensité mesurée** (`data/referentiel/classes_evenements.csv`) |
| `est_ferie`, `est_veille_ferie`, `est_lendemain_ferie`, `est_veille_pont` | Génériques — seule la veille de pont a un effet net (+13 %) |

**Aucune variable « férié » unique et indifférenciée** : le rapport entre l'Aïd al-Adha (0,243) et le Manifeste de l'Indépendance (1,053) est de **4**. MyWafacash étant une application mobile, un férié n'empêche personne de transacter — l'effet est comportemental, pas de fermeture, et le ratio de 1,03 de la Marche Verte est un résultat valide qui la place en classe `effet_nul`.

**La position relative au ftour n'est pas implémentée** : la session 4c a établi qu'elle n'apporte rien (le coucher du soleil ne dérive que de 21 minutes sur un mois, soit 1 à 2 créneaux).

### Régime tarifaire (5.5, nouveau)
| Colonne | Définition |
|---|---|
| `regime_tarifaire` | `frais_nuls` / `frais_normaux` / `sans_objet`, catégorielle |
| `jours_depuis_bascule` | Jours depuis le dernier changement de régime, `NA` si `sans_objet` |

2 865 lignes concernées au pas jour (1 504 `frais_nuls`, 1 361 `frais_normaux`). La bascule est une **rampe, pas une marche** — d'où la variable continue.

### Décalages et fenêtres (5.2, 5.3)
`lag_{1,2,3,4,96,672,1344}` à 15 min · `lag_{1,24,168}` à l'heure · `lag_{1,7,14}` au jour.
`moy_{f}` et `ect_{f}` sur `rolling_windows`, plus `moy_meme_creneau_{7,28}j` groupé par `(produit, créneau)`.

**Liste strictement issue de `config.yaml`, aucun ajout.**

---

## 2. Valeurs manquantes — les deux natures ne se confondent pas

| Colonne (maille 15 min) | Taux | Nature |
|---|---:|---|
| `distance_aid_fitr` | 94,80 % | **variable** — hors fenêtre ±7 j |
| `distance_aid_adha` | 94,39 % | **variable** |
| `jour_de_ramadan`, `part_de_ramadan` | 89,99 % | **variable** — hors Ramadan |
| `jours_depuis_bascule` | 86,77 % | **variable** — produits `sans_objet` |
| **`nb_transactions`** | **0,457 %** | **CIBLE — masque d'anomalie** |
| `lag_1` … `lag_672` | 0,455–0,457 % | **variable** — propagation du masque |
| `moy_4`, `ect_4` … | 0,129–0,420 % | **variable** |

**Ces taux élevés sont normaux et voulus.** Les variables à fenêtre restreinte ne sont pas remplies : LightGBM gère le manquant nativement, et un remplissage par zéro enseignerait « distance nulle », c'est-à-dire *le jour de la fête*. Elles devront être **filtrées avant les tracés d'interprétabilité de l'étape 8.4**.

Seul `nb_transactions` est un `NA` **de cible** : ces lignes sortiront de l'entraînement. Les `NA` de variable n'excluent aucune ligne.

---

## 3. Lignes retirées

| Maille | Cycle de vie | Montée en charge | Critère | Restant |
|---|---:|---:|---|---:|
| `15min` | 441 984 (17,47 %) | 68 202 (3,27 %) | `lag_1344` | 2 020 182 |
| `heure` | 110 496 (17,47 %) | 7 440 (1,43 %) | `lag_168` | 514 656 |
| `jour` | 4 604 (17,47 %) | 614 (2,82 %) | `lag_14` | 21 140 |

**Ces lignes se suppriment, elles ne se comblent jamais par zéro** : un remplissage enseignerait que la période a démarré à zéro, ce qui est faux — la valeur est inconnue faute d'historique antérieur.

**5 produits sont exemptés de troncature de cycle de vie** — ceux à régime tarifaire. Leur effondrement n'est ni une naissance ni une extinction : le produit reste en service à bas niveau.

### ⚠️ Quatre produits disparaissent entièrement de certaines mailles

| Produit | Fenêtre active | `15min` | `heure` | `jour` |
|---|---|:-:|:-:|:-:|
| CASH IN EMISSION / RECEPTION | 12 jours | ✗ | ✓ | ✗ |
| Micro Paiement - Commerçant to commerçant ×2 | 1 jour | ✗ | ✗ | ✗ |

Leur fenêtre active est **plus courte que le décalage le plus long** : impossible de construire `lag_1344` (14 jours) avec 12 jours d'historique. Ce n'est pas un défaut de code, mais il faut le savoir — **un produit absent d'un jeu d'entraînement ne produira aucune prévision**. C'est un point à trancher (voir §7).

---

## 4. Empreinte mémoire

| Maille | Avant | Après | Gain |
|---|---:|---:|---:|
| `15min` | 448,2 Mo | **341,4 Mo** | −23,8 % |
| `heure` | 102,9 Mo | **75,7 Mo** | −26,5 % |
| `jour` | 3,5 Mo | **2,4 Mo** | −32,0 % |

`float32` au lieu de `float64`, `category` pour les catégorielles. **La cible reste en `Int32`** — c'est le contrat de données, elle n'est pas réduite.

---

## 4bis. Fichiers produits — Parquet et CSV

Chaque maille est écrite dans les deux formats. Les chemins viennent de `chemins.features` dans `config/config.yaml` ; l'export CSV est piloté par `chemins.features_csv` (booléen) et `chemins.features_csv_decimales`, et surchargeable par `--csv` / `--sans-csv`.

| Maille | Parquet | CSV | Rapport |
|---|---:|---:|---:|
| `15min` | `features_15min.parquet` — 18,6 Mo | `features_15min.csv` — **563,4 Mo** | ×30,3 |
| `heure` | `features_horaire.parquet` — 5,5 Mo | `features_horaire.csv` — **128,1 Mo** | ×23,3 |
| `jour` | `features_jour.parquet` — 0,4 Mo | `features_jour.csv` — **4,0 Mo** | ×11,5 |

**Le Parquet fait foi.** Il préserve les types, notamment l'`Int32` nullable de la cible. Relue depuis un CSV, `nb_transactions` revient en `float64` : le `0` (absence réelle) et le `pd.NA` (valeur inconnue) deviennent `0.0` et `NaN`, deux flottants indiscernables d'un manquant technique — **la distinction sur laquelle repose tout le contrat de données du projet est perdue**. Le CSV est une commodité de lecture, jamais une source.

L'arrondi à 4 décimales n'est pas cosmétique : sans lui, un `float32` s'écrit sur 15 chiffres significatifs et le fichier 15 min dépasse le gigaoctet.

Aucun de ces fichiers n'est versionné — `.gitignore` couvre `data/processed/*.parquet` et `data/processed/*.csv`.

---

## 4ter. Notebook de vérification

`notebooks/05_feature_engineering.ipynb`, exécuté de bout en bout (**52 cellules, 0 erreur, 187 s**). Il ne construit rien de nouveau : il rejoue la chaîne de `src/features/` pour rendre visible ce que le script fait silencieusement — propagation des inconnues à la ré-agrégation, ordre masque → décalages, frontières de produit, passé strict des fenêtres, et les **trois contrôles anti-fuite de 5.7** exécutés en direct.

Il démontre aussi, sur un aller-retour contrôlé, la perte de type du CSV décrite ci-dessus.

---

## 5. Découpage entraînement / test

Split au **2026-05-18**, strictement temporel, sans mélange.

| Maille | Train | Test | Bornes |
|---|---:|---:|---|
| `15min` | 1 764 922 | 255 260 | 2025-01-15 → 2026-07-27 |
| `heure` | 450 768 | 63 888 | 2025-01-08 → 2026-07-27 |
| `jour` | 18 478 | 2 662 | 2025-01-15 → 2026-07-27 |

Les bornes de début diffèrent : c'est la montée en charge du décalage le plus long de chaque maille.

**Produits inactifs en test** (`actif_en_test = False`) — marqués, ni exclus silencieusement ni mélangés au chiffre de tête :

- **aux trois mailles** : `Alimentation Détaillant émission/réception Tiers`, `Réception de Regul`, **`Paiement Télecom`** ;
- **à la maille heure seulement** : + `CASH IN EMISSION/RECEPTION` (absents des deux autres mailles).

`Paiement Télecom` est bien présent dans les trois jeux (6 811 lignes de test à 15 min) mais son volume de test est **nul** — cohérent avec sa dernière transaction au 2025-11-29, et avec la décision de ne lui appliquer aucune troncature en attendant l'arbitrage métier.

---

## 6. Vérification `mobile to mobile` (point 5.5) — redondance confirmée

| Mesure | Valeur |
|---|---|
| Corrélation de Pearson, créneau par créneau | **1,000000** |
| Créneaux strictement identiques | **55 007 / 55 008** (99,998 %) |
| Écart absolu maximal | **2** |
| Volumes | 1 388 634 / 1 388 636 |

**Ce sont deux produits redondants.** Ils sont générés par la même transaction : la règle de comptage fait de chaque transfert une ligne d'émission et une ligne de réception.

**Aucune variable croisée n'a été construite entre eux, ni entre aucun autre couple.** Utiliser l'un comme variable explicative de l'autre serait une **fuite pure** — ils sont simultanés, pas décalés. La session 4b n'ayant conclu à l'intérêt d'aucune variable croisée, la sous-étape 5.5 n'en construit aucune.

Conséquence pour l'évaluation : les évaluer séparément compte **deux fois la même performance**. Cinq paires de jambes sont concernées.

---

## 7. Points à trancher

1. **Les 4 produits absents de certaines mailles.** Trois options : accepter qu'ils ne reçoivent pas de prévision ; les basculer vers une maille dont le décalage maximal tient dans leur fenêtre ; ou raccourcir la liste de décalages pour eux. Le premier choix est le plus honnête mais laisse 4 produits sans sortie.

2. **`Paiement Télecom`** — cas non tranché : retrait de service, ou retour des frais suivi d'une demande tombée à zéro ? Aucune troncature ne lui est appliquée en attendant. Sa réponse change son traitement à l'étape 6.

3. **Les 5 dates de bascule tarifaire sont INFÉRÉES**, déduites de l'effondrement observé, jamais fournies. Elles sont documentées comme telles dans `data/referentiel/README.md` et **doivent être confirmées par le métier** — une date fausse décalerait `jours_depuis_bascule` sur tout l'historique du produit.

4. **Les 5 paires de jambes émission/réception.** Un produit ou deux à l'évaluation ?

5. **Seuils des classes d'intensité calendaire** : `effet_fort ≤ 0,50 < effet_modere ≤ 0,85 < effet_nul`. Ils séparent proprement les données observées (5 / 4 / 7 événements), mais restent un choix.

---

## Note pour l'étape 6 — à ne pas implémenter maintenant

Une **cinquième référence** sera ajoutée aux baselines : le **lissage exponentiel simple**, appliqué aux produits à régime tarifaire. Son rôle est **diagnostique** : s'il bat le modèle global sur ces produits, c'est que celui-ci est perturbé par la rupture de régime — un diagnostic que ni le naïf saisonnier ni la moyenne mobile 4 semaines ne révèlent, puisqu'ils encaissent la rupture de la même façon.

Rappel des quatre autres références (note de cadrage §5.2) : prédicteur zéro, **persistance**, naïf saisonnier, moyenne mobile 4 semaines.
