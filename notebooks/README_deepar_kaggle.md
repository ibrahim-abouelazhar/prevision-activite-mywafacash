# DeepAR 15 minutes sur Kaggle — mode d'emploi

Ce document accompagne `notebooks/deepar_15min_kaggle.ipynb`, qui évalue **DeepAR
comme challenger** du LightGBM Poisson à la maille 15 minutes, sur les **mêmes
11 fenêtres de backtesting** et avec les **mêmes métriques** que le projet.

Le notebook est **autonome** : il ne dépend ni du venv local, ni de `src/`, ni de
`config/config.yaml`. Tout ce dont il a besoin est un fichier de données et,
facultativement, deux fichiers de référence.

---

## 1. Uploader les données sur Kaggle

### Fichiers à mettre dans le dataset

| Fichier | Chemin local | Obligatoire |
|---|---|---|
| `features_15min.parquet` | `data/processed/features_15min.parquet` | **oui** |
| `lightgbm_poisson_15min_par_fenetre.csv` | `data/reference/` | recommandé |
| `lightgbm_poisson_15min_par_produit.csv` | `data/reference/` | recommandé |

Les deux fichiers de référence portent les résultats du LightGBM Poisson
**fenêtre par fenêtre** et **produit par produit**. Sans eux, le notebook
fonctionne mais la comparaison se limite à la moyenne globale : ni le compte de
fenêtres gagnées, ni le test de signe, ni le verdict par produit ne sont
calculables. Ils sont légers (quelques kilo-octets) — mettez-les.

> `features_15min.parquet` **contient le test scellé** (il va jusqu'au
> 2026-07-27). C'est sans danger : la première opération du notebook après la
> lecture est la découpe `date < 2026-05-18`, et un garde-fou vérifie ensuite
> chaque objet dérivé. Voir la section 4 ci-dessous.

### Procédure

1. Sur [kaggle.com/datasets](https://www.kaggle.com/datasets) → **New Dataset**.
2. Glissez les trois fichiers.
3. Titre suggéré : `mywafacash-features-15min`. Visibilité **Private**.
4. **Create**.
5. Dans le notebook Kaggle : **Add Input** → votre dataset.

Le notebook **cherche les fichiers par leur nom** sous `/kaggle/input`, à
n'importe quelle profondeur. Le nom du dataset n'a donc pas d'importance. Si vous
renommez un fichier, ajustez `NOM_FICHIER` dans la cellule « Chemins et
paramètres ».

---

## 2. Dépendances

Kaggle fournit déjà `torch`, `lightning`, `pandas`, `numpy`, `pyarrow`.

**Une seule dépendance à installer** — la première cellule de code s'en charge :

```
gluonts[torch]==0.16.0
```

`--no-deps` n'est pas utilisé, mais l'installation est silencieuse (`-q`) et ne
rétrograde pas l'image Kaggle en pratique. Si `pip` échoue faute de réseau,
activez **Internet** dans le panneau de droite (*Settings → Internet → On*).
Kaggle exige un compte téléphone-vérifié pour cela.

### Paramètres de session

| Réglage | Valeur |
|---|---|
| **Accelerator** | **GPU T4 x2** ou **GPU P100** |
| **Internet** | **On** (pour installer GluonTS) |
| **Persistence** | Variables and Files (utile si la session est interrompue) |

Le notebook détecte CUDA automatiquement et retombe sur CPU si aucun GPU n'est
disponible — mais sur CPU la boucle complète n'est pas praticable.

---

## 3. Quelles cellules exécuter

**Exécuter tout, dans l'ordre** (`Run All`). Le notebook est linéaire.

Une seule cellule est destinée à être modifiée : **« 2. Chemins et paramètres »**.
Elle porte `RACINE_DONNEES`, `NOM_FICHIER`, `DOSSIER_SORTIE`. Les valeurs par
défaut conviennent à une session Kaggle standard.

### Essai rapide avant la course complète

Dans la cellule de la section 7 :

```python
FENETRES_A_TRAITER = [1, 2]   # essai : 2 fenêtres
FENETRES_A_TRAITER = None     # protocole complet : les 11
```

Lancez d'abord avec `[1, 2]` pour vérifier que tout passe et **mesurer le temps
réel par fenêtre sur votre GPU**. Passez ensuite à `None`.

Un résultat partiel est **marqué comme tel** dans le rapport et dans
`deepar_15min_verdict.csv` (`protocole_complet = False`) : la moyenne de deux
fenêtres n'est pas comparable au 2,4027 du LightGBM, qui est une moyenne de onze.

### Durée attendue

La partie longue est la **prédiction**, pas l'entraînement : le protocole t+1
strict demande une prévision par créneau de validation, soit
2 688 × 13 = **34 944 prévisions par fenêtre et par configuration**.

Ordre de grandeur sur T4, à titre indicatif : quelques minutes d'entraînement et
10–20 minutes de prédiction par fenêtre et par configuration, soit **2 à 4 h**
pour les deux configurations × 11 fenêtres. Une session Kaggle GPU dure 12 h et
plafonne à 30 h/semaine : cela tient, mais lancez la course complète en une fois.

Si le temps manque, réduisez d'abord `CONFIGURATIONS` à `deepar_nu` seul (la
baseline pure), plutôt que de réduire le nombre de fenêtres — la comparabilité
avec LightGBM tient au nombre de fenêtres, pas au nombre de configurations.

---

## 4. Le test final reste scellé

C'est le point non négociable du protocole. Le notebook comporte **cinq**
garde-fous :

1. **Découpe immédiate** — `date < 2026-05-18` appliquée dès la lecture ; le
   `DataFrame` d'origine est supprimé de la mémoire (`del brut`).
2. **`_verifier_hors_test`** — appelée sur le développement, sur le jeu de travail
   et sur la grille ; lève `PermissionError` dès qu'une date atteint 2026-05-18.
3. **Contrôle de géométrie** — chaque fenêtre est vérifiée : aucune `fin_validation`
   ne peut atteindre le test.
4. **Contrôle par dataset** — les constructeurs d'entraînement et de prédiction
   refusent de produire une série qui franchirait la borne.
5. **Contrôle final** — après la boucle, l'horodatage maximal des prévisions est
   vérifié.

S'y ajoute le **contrôle d'antériorité** : le `target` fourni au prédicteur
s'arrête **strictement avant** le créneau prédit, propriété vérifiée par assertion
sur un échantillon de séries avant tout entraînement.

Le notebook ne peut donc pas, même par erreur de manipulation, entraîner,
normaliser, calibrer ou choisir un modèle sur le test.

---

## 5. Où récupérer les résultats

Onglet **Output** de la session (`/kaggle/working/`) :

| Fichier | Contenu |
|---|---|
| `outputs/deepar_15min_by_window.csv` | résultats par fenêtre |
| `outputs/deepar_15min_by_product.csv` | résultats et biais par produit |
| `outputs/deepar_15min_summary.csv` | moyenne, médiane, écart-type, comparaison LightGBM |
| `outputs/deepar_15min_verdict.csv` | réponses aux trois questions de décision |
| `outputs/deepar_15min_detail.csv` | détail configuration × fenêtre × produit |
| `outputs/deepar_15min_par_produit_compare.csv` | verdict par produit face à LightGBM |
| `outputs/deepar_15min_fenetres.csv` | géométrie des 11 fenêtres |
| `outputs/deepar_15min_predictions.parquet` | prévisions brutes, pour ré-analyse |
| `reports/deepar_15min.md` | le rapport rédigé |

Téléchargez l'archive, puis dans le projet local :

* les CSV → `data/processed/`
* `deepar_15min.md` → `reports/`

---

## 6. Ce que le notebook mesure, et ce qu'il ne mesure pas

**Il mesure** : une baseline DeepAR raisonnable, en deux variantes —
`deepar_nu` (série + identifiant de produit) et `deepar_calendrier`
(+ 21 variables calendaires connues à l'avance) — sur les 11 fenêtres, contre
LightGBM Poisson.

**Il ne mesure pas**, délibérément :

* aucun **Optuna**, aucune recherche d'hyperparamètres — la question posée est
  « faut-il optimiser ? », y répondre en optimisant serait circulaire ;
* aucune **injection des 47 variables LightGBM** (lags, moyennes glissantes)
  dans DeepAR : le modèle construit ses propres décalages en interne, et les lui
  fournir en ferait un hybride tabulaire dont un gain ne serait plus attribuable
  à l'architecture séquentielle. La justification est développée dans la
  section 5 du notebook ;
* aucune **modification de `config.yaml`** ni du modèle LightGBM.

---

## 7. Points nécessitant une action de votre part

1. **Créer le dataset Kaggle** et y déposer les trois fichiers (section 1).
2. **Activer le GPU et Internet** dans les paramètres de session.
3. **Lancer un essai à 2 fenêtres**, mesurer le temps, puis lancer les 11.
4. **Rapatrier les fichiers de sortie** dans le projet local.
5. **Décider de la suite** au vu du verdict — le notebook mesure et conclut sur
   les seuils du projet, mais l'arbitrage reste le vôtre et celui de l'encadrant.

### Reproductibilité — à savoir avant de lire les chiffres

La graine 42 est appliquée à `random`, `numpy`, `torch` et `PYTHONHASHSEED`.
Restent non déterministes :

* les **noyaux cuDNN du LSTM** — aucune implémentation déterministe n'existe pour
  eux ; `torch.use_deterministic_algorithms(True)` ferait *échouer* DeepAR, il
  n'est donc pas activé ;
* l'estimation **Monte-Carlo** de la moyenne prédictive (100 tirages).

Deux exécutions sur le même GPU donnent des MAE proches mais **pas identiques**.
Un écart de l'ordre de 0,5 % entre deux exécutions n'est pas un résultat.

---

## 8. Exécution hors Kaggle

Le notebook tourne aussi en local (lentement, sur CPU). Dans la cellule des
chemins, remplacez :

```python
RACINE_DONNEES = Path("data")          # trouve data/processed/features_15min.parquet
DOSSIER_SORTIE = Path("outputs")
DOSSIER_RAPPORT = Path("reports")
```

et installez `gluonts[torch]` dans le venv. Les fichiers de référence sont
attendus dans `data/reference/`.
