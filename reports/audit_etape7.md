# Audit indépendant de l'étape 7

**Projet MyWafacash — prévision d'activité multi-produits**
Audit réalisé le 2026-08-10, sur l'état du dépôt à cette date (branche
`model-experiments`, dernier commit `6a8e22f`, travail de l'étape 7 non commité).

> **Nature de cette session.** Aucun entraînement relancé, aucune correction
> appliquée, aucune modification de `config.yaml` ni du code. Seule la suite de
> tests a été exécutée (547 passés, 1 ignoré) — vérification en lecture, sur
> fixtures synthétiques. Le jeu de test n'a pas été ouvert.

---

## Verdict

> ### Les résultats sont **valides mais incomplets** — et la conclusion principale de l'étape n'est pas soutenue.

Trois précisions, parce que le verdict global masque des situations très
différentes selon la maille :

1. **Les mesures elles-mêmes sont saines.** Le dispositif est le bon : mêmes
   quatre plis que 6a/6b/6c, même `metrics.py`, mêmes baselines lues depuis
   `resultats_baselines.parquet`, graine fixée, aucune fonction de métrique
   réécrite, jeu de test jamais ouvert. Les deux correctifs de 6c sont bien
   appliqués — `filtrer_validation` est actif (§1.1) et le périmètre a été
   resserré (§1.3). Le chiffre publié se reproduit : le meilleur score Optuna
   annoncé à 15 minutes (0,8631) est exactement le `mase_non_ponderee` du run
   MLflow de réévaluation. **Rien n'est faux.**

2. **Mais l'étape ne démontre pas ce qu'elle prétend démontrer.** Son objet est
   l'apport des hyperparamètres. Cet apport n'a jamais été mesuré : le rapport
   compare les *valeurs* des hyperparamètres entre 6b et 7, puis compare le
   modèle optimisé aux *baselines* — jamais optimisé contre figé. Recalculé
   pendant cet audit, il vaut **+0,06 % à 15 minutes et +0,49 % à l'heure**,
   pour 8 h 06 de calcul sur la seule maille 15 minutes. La section
   « Hyperparamètres gagnants » n'est adossée à aucune mesure de gain (**B-1**).

3. **La maille `jour` est à refaire, et à partir d'avant l'étape 7.** Ses
   verdicts sont calculés sur une population que D-026 interdit d'agréger, et le
   produit batch identifié par 6c n'a reçu aucun traitement (**B-2**). Le bilan
   « 0 gagne / 22 perd » n'est pas un résultat de modélisation.

**Ce qu'on peut garder tel quel** : le constat que les hyperparamètres ne sont
pas le levier à 15 minutes et à l'heure — c'est un résultat négatif utile, à
condition de l'énoncer. **Ce qu'il faut refaire** : la maille `jour` en entier,
et les verdicts par produit aux trois mailles, avec un contrôle de dispersion.

---

## Tableau de synthèse

| # | Constat | Gravité | Fichier | Ligne |
|---|---|---|---|---|
| **B-1** | L'apport d'Optuna, objet de l'étape, n'est jamais mesuré ; recalculé, il vaut +0,06 % (15min) et +0,49 % (heure) | **BLOQUANT** | `reports/lightgbm_7_optuna.md` | 32-78 |
| **B-2** | Verdicts `jour` calculés sur 24 produits dont plusieurs inactifs sur 3 ou 4 plis ; `CTM` n'est actif nulle part. MLflow compte 23 produits pour le même run, le rapport 24 | **BLOQUANT** | `reports/lightgbm_7_optuna.md` | 119-155 |
| **B-3** | Aucun contrôle de significativité inter-plis. Appliqué, il retire 6 des 9 verdicts « gagne » à 15 min et 3 des 4 à l'heure | **BLOQUANT** | `src/models/run_model.py` | 195-200 |
| **I-1** | D-050 contredite par `config.yaml` sans entrée au journal ; le test qui la gardait a été réécrit pour valider l'écart | IMPORTANT | `config/config.yaml` | 490-493 |
| **I-2** | Le défaut de `filtrer_validation` est passé à `True` globalement : `run_model.py` ne reproduit plus les chiffres de 6b | IMPORTANT | `src/models/lightgbm_model.py` | 207 |
| **I-3** | Aucune entrée dans `docs/decisions.md` depuis le 2026-08-07 — ni pour 6c, ni pour l'étape 7 | IMPORTANT | `docs/decisions.md` | — |
| **I-4** | `config.yaml` réécrit par `yaml.dump` : tous les commentaires détruits | IMPORTANT | `src/models/optimize_lgbm.py` | 383-387 |
| **I-5** | Budget d'optimisation effectif dérisoire : 13 essais complets sur 50 (15min), 25 (heure), 9 (jour) | IMPORTANT | `src/models/optimize_lgbm.py` | 204, 216 |
| **I-6** | Les hyperparamètres `jour` sont identiques au dernier chiffre à ceux de `15min` : essai d'amorçage aléatoire, jamais quitté | IMPORTANT | `config/config.yaml` | 530-553 |
| **I-7** | Hyperparamètres sélectionnés **et** évalués sur les mêmes quatre plis, non signalé dans le rapport | IMPORTANT | `src/models/optimize_lgbm.py` | 141-178 |
| **I-8** | Aucun artefact structuré persisté (pas de `resultats_modele_7.parquet`), contrairement à 6a/6b/6c et à D-047 | IMPORTANT | `src/models/optimize_lgbm.py` | 688-695 |
| **I-9** | L'étude Optuna n'est pas persistée (`storage=` absent) : les 150 essais sont perdus | IMPORTANT | `src/models/optimize_lgbm.py` | 206-211 |
| **I-10** | Les 150 essais ne sont pas tracés dans MLflow (3 runs seulement), alors que le plan 8.3 l'exige | IMPORTANT | `src/models/optimize_lgbm.py` | 306-358 |
| **I-11** | Le biais du modèle `jour` n'est ni traité ni rapporté (MLflow : −118,6 non pondéré, −2 007 pondéré volume) | IMPORTANT | `reports/lightgbm_7_optuna.md` | — |
| **I-12** | Aucune agrégation dans le rapport, ni non pondérée ni pondérée volume — elles n'existent que dans MLflow | IMPORTANT | `reports/lightgbm_7_optuna.md` | — |
| **I-13** | La comparaison à 6b est annoncée puis jamais produite | IMPORTANT | `reports/lightgbm_7_optuna.md` | 160-167 |
| **I-14** | La métrique optimisée (MASE) n'est pas celle du verdict (MAE) ; l'écart n'est pas discuté | IMPORTANT | `src/models/optimize_lgbm.py` | 53-57 |
| **I-15** | `historique_suffisant` (6c) n'est appliqué nulle part : `CTM` et `MINTROUTE` ne sont écartés d'aucun agrégat | IMPORTANT | `src/models/run_ablation.py` | 414-470 |
| **I-16** | Le verdict « égalise » masque deux situations opposées : une vraie égalité, et l'égalité avec le prédicteur zéro | IMPORTANT | `reports/lightgbm_7_optuna.md` | 103, 123 |
| **M-1** | Le garde-fou textuel du test scellé ne couvre pas `optimize_lgbm.py` ni `run_ablation.py` | MINEUR | `tests/test_modele.py` | 329-339 |
| **M-2** | Pas de notebook 07 — rupture avec la série 04a → 06c | MINEUR | `notebooks/` | — |
| **M-3** | Tableau « Dispositif » cassé en markdown : ligne vide avant les lignes `Périmètre` | MINEUR | `src/models/optimize_lgbm.py` | 450 |
| **M-4** | `lambda_l2` affiché « 0.000 » pour une valeur retenue de 1e-06 ; `bagging_freq` absent du comparatif | MINEUR | `src/models/optimize_lgbm.py` | 394-412 |
| **M-5** | `parametres_lgbm` transmet à LightGBM trois clés qui n'en sont pas — antérieur à l'étape 7 | MINEUR | `src/models/lightgbm_model.py` | 58-64 |
| **M-6** | Les hyperparamètres optimisés sont écrits dans une section qu'aucun code ne lit | MINEUR | `config/config.yaml` | 529-553 |
| **M-7** | `iterations_minimum_convergence: 5` : garde-fou de convergence très permissif dans `_score_pli` | MINEUR | `src/models/optimize_lgbm.py` | 108 |
| **M-8** | `evaluer_optimise` duplique le protocole de `run_model.evaluer_une_maille` au lieu de l'appeler | MINEUR | `src/models/optimize_lgbm.py` | 242-300 |
| **M-9** | Objet déclaré ≠ objet traité : le plan appelle « Étape 7 — Prophet » et place Optuna en 8.3. Aucun document ne consigne la révision | MINEUR | `docs/plan_de_travail.docx` | §7, §8.3 |

---

# PARTIE 0 — Ce qui a été fait

## Inventaire factuel

Fin de la session 6c : **2026-08-08 15:13** (`notebooks/06c_ablation.ipynb`).
Tout ce qui suit lui est postérieur.

| Fichier | État | Date |
|---|---|---|
| `src/models/lightgbm_model.py` | modifié | 2026-08-08 17:01 |
| `src/models/optimize_lgbm.py` | **créé** | 2026-08-08 17:04 |
| `tests/test_ablation.py` | modifié | 2026-08-08 17:05 |
| `tests/test_modele.py` | modifié | 2026-08-08 17:06 |
| `config/config.yaml` | modifié (réécrit) | 2026-08-09 21:03 |
| `reports/lightgbm_7_optuna.md` | **créé** | 2026-08-09 21:09 |

**Runs MLflow** : 3, étiquetés `etape=7`, un par maille, démarrés le 2026-08-09
vers 21:09. Chacun porte les hyperparamètres retenus (`optuna_*`), les métriques
agrégées sous les deux pondérations, et un artefact `plis_validation.md`. Les
150 essais Optuna ne sont pas tracés.

**Rapports** : un seul, `reports/lightgbm_7_optuna.md`.
**Notebooks** : aucun. La série s'arrête à `06c`.
**Artefacts structurés** : aucun. `data/processed/` contient
`resultats_modele_6b.parquet` et les neuf CSV `ablation_6c_*`, rien pour
l'étape 7.
**Entrées ajoutées à `docs/decisions.md`** : **aucune**. Le fichier date du
2026-08-07 15:40, soit d'avant la session 6c.

## Clés de `config.yaml` modifiées

Deux changements de fond, et une réécriture de forme :

| Clé | Avant | Après |
|---|---|---|
| `modele_lgbm.perimetre_entrainement.15min` | `tous_sauf_batch` | `produits_servis` |
| `modele_lgbm.perimetre_entrainement.heure` | `tous_produits` | `produits_servis` |
| `hyperparametres_optimises` | absente | ajoutée (3 mailles × 7 paramètres) |

La réécriture de forme est le fait de `sauvegarder_hyperparametres`, qui relit le
fichier avec `yaml.safe_load` et le réécrit avec `yaml.dump` : **968 lignes
touchées, tous les commentaires perdus**, y compris l'en-tête qui rappelait que
« toutes les décisions paramétrables sont des DONNÉES ici, pas du code en dur ».

## Objet déclaré contre objet traité

`docs/plan_de_travail.docx` appelle **« Étape 7 — Modélisation Prophet
(comparatif) »** (7.1 entraîner Prophet sur un ou deux produits, 7.2 comparer
aux baselines). L'optimisation Optuna y figure en **8.3** : « Optimiser les
hyperparamètres (Optuna, échantillonneur seedé, **essais tracés dans MLflow**) ».

Ce qui a été traité est 8.3. Prophet n'a pas été abordé — `src/models/prophet_model.py`
existe depuis le 2026-08-03 et n'a pas été touché.

La révision du plan est plausible et le chemin critique du plan lui-même place
Prophet en comparatif ajustable. Mais **aucun document ne la consigne** : ni
`decisions.md`, ni la note de synthèse (qui ne contient aucune feuille de
route). Un relecteur externe ne peut pas savoir si Prophet est abandonné,
reporté, ou oublié.

## Dix lignes : ce que l'étape 7 a effectivement mesuré

L'étape 7 a réglé les hyperparamètres de LightGBM par Optuna, maille par maille,
sur les quatre plis de validation de D-039 — jamais sur le test. Cinquante essais
par maille, `TPESampler(seed=42)`, `MedianPruner(5, 1)`, minimisant le MASE non
pondéré sur les produits servis à 15 minutes et à l'heure, la déviance de Poisson
au jour. Le périmètre d'entraînement était `produits_servis` à 15 minutes et à
l'heure (13 et 5 produits), `tous_produits` au jour (40 produits) ; le correctif
`filtrer_validation` de 6c était actif partout. Les hyperparamètres retenus ont
été réinjectés, le modèle réentraîné sur les quatre plis, et confronté produit
par produit aux cinq baselines de 6a via `run_model.confronter`. Sont mesurés :
MAE moyen et écart-type sur quatre plis par produit, gains relatifs sur la
meilleure baseline, sur la persistance et sur la moyenne mobile 4 semaines, un
verdict à zone morte de ±2 %, la stabilité inter-plis face à la baseline, et le
nombre d'itérations retenu par pli. **Ne sont mesurés nulle part : l'apport des
hyperparamètres eux-mêmes, le biais, et la significativité des écarts.**

---

# PARTIE 1 — Contrôles de prérequis

## 1.1 — `filtrer_validation` : **appliqué**. Aucun blocage de ce côté.

Le correctif de 6c est bien en vigueur, et à trois niveaux :

- le défaut de la fonction est passé à `True` (`src/models/lightgbm_model.py:207`) ;
- l'étude Optuna le passe explicitement (`optimize_lgbm.py:105`) ;
- la réévaluation aussi (`optimize_lgbm.py:265`).

Les itérations retenues le confirment de manière indépendante. Sous
`filtrer_validation=False`, 6c mesurait 66 itérations en moyenne à 15 minutes.
L'étape 7 retient :

| maille | pli 1 | pli 2 | pli 3 | pli 4 | moyenne |
|---|---:|---:|---:|---:|---:|
| `15min` | 323 | 271 | 1 064 | 782 | 610,0 |
| `heure` | 237 | 303 | 297 | 267 | 276,0 |
| `jour` | 161 | 188 | 261 | 165 | 193,8 |

Tous les plis convergent, tous déclenchent l'arrêt anticipé avant le plafond de
3 000 tours. **L'étape 7 n'a pas tourné sur des modèles sous-entraînés.** Le
scénario redouté — un écart réel noyé dans du bruit de sous-apprentissage — ne
s'est pas produit.

Une conséquence à signaler, qui n'est pas dans le rapport (**I-2**) : le défaut
a été changé **globalement**, pas seulement pour l'étape 7. `run_model.py:72`
appelle `lgbm.entrainer(...)` sans argument et hérite donc de `True`.
`reports/lightgbm_6b.md` et `data/processed/resultats_modele_6b.parquet` **ne
sont plus reproductibles depuis le code courant**. C'est précisément ce que 6c
avait voulu éviter en laissant le paramètre à `False` (« pour que les chiffres de
6b restent reproductibles », `ablation_6c.md:116-118`). Le test qui verrouillait
ce défaut a été réécrit dans le même mouvement (`tests/test_ablation.py`) — la
suite reste verte, mais elle ne garde plus rien.

## 1.2 — Le produit batch : **aucun traitement dédié**

`Virement reçu` est toujours dans l'entraînement de la maille `jour` (périmètre
`tous_produits`), sans pondération, sans modèle propre, sans règle calendaire.
Le remède n°1 de 6c n'a pas été mis en œuvre.

Les résultats journaliers sont donc **calculés avec lui**, et son emprise est
totale :

| Indicateur (MLflow, run `lightgbm_7_optuna_jour`) | Valeur |
|---|---:|
| `mae_non_ponderee` | 247,35 |
| `mae_ponderee_volume` | **3 900,97** |
| `biais_non_ponderee` | −118,65 |
| `biais_ponderee_volume` | **−2 007,32** |

Le MAE pondéré volume de la maille (3 901) est le MAE de `Virement reçu` (3 912)
à 0,3 % près : **l'agrégat pondéré de la maille `jour` ne mesure rien d'autre que
ce produit**. Le biais pondéré de −2 007 reproduit le profil que 6c avait
décomposé. Rien n'a bougé.

Le rapport ne mentionne ni le biais, ni cette domination (**I-11**). Il place
`Virement reçu` en tête du tableau `jour` avec le verdict **« égalise »** —
techniquement exact (MAE 3 911,6 contre 3 931,7 pour la barre), mais la barre en
question est le **prédicteur zéro**. Traduit : sur le produit qui porte 24,4 % du
volume total, le modèle optimisé fait aussi bien que prédire zéro. D-025 dit
explicitement que si le prédicteur zéro gagne, « ce n'est pas une bonne nouvelle
mais un diagnostic ». La colonne `verdict` ne fait pas cette distinction et
affiche « égalise » comme pour n'importe quelle égalité (**I-16**).

Le même piège joue à 15 minutes : `emission cash express` obtient « égalise »
contre une barre qui est, elle aussi, le prédicteur zéro — et il est compté parmi
les « 12 produits sur 13 » du point de contrôle §c.

## 1.3 — Périmètre et cohérence de configuration

### Le périmètre ne correspond pas à D-050

| Maille | D-050 (statut *arrêtée*) | `config.yaml` à l'étape 7 |
|---|---|---|
| `15min` | `tous_sauf_batch` | **`produits_servis`** |
| `heure` | `tous_produits` | **`produits_servis`** |
| `jour` | `tous_produits` | `tous_produits` ✓ |

Deux des trois mailles s'écartent d'une décision au statut *arrêtée*, dont le
journal dit qu'elle « n'est pas rediscutée sans nouvelle entrée ». Aucune
nouvelle entrée n'existe (**I-1**, **I-3**).

**Sur le fond, le choix est défendable** — c'est même le bon. 6c a montré qu'à
l'heure `produits_servis` sert 5 produits sur 5 au niveau de leur baseline contre
1 sur 5 pour `tous_produits`, et qu'à 15 minutes `tous_sauf_batch` et
`produits_servis` sont indiscernables (0,1 %). Le reproche ne porte pas sur la
décision, il porte sur le fait qu'elle a été prise **dans un fichier de
configuration** au lieu du journal.

Ce qui aggrave le point : `tests/test_modele.py` contenait un test qui verrouillait
D-050. Il a été réécrit pour affirmer la nouvelle valeur :

```diff
-        """15 min exclut le batch (D-050), le jour le sert (D-005)."""
-        assert lgbm.perimetre_de_la_maille(config, "15min") == "tous_sauf_batch"
+        """Etape 7 : produits_servis pour 15min et heure, tous_produits pour jour."""
+        assert lgbm.perimetre_de_la_maille(config, "15min") == "produits_servis"
+        assert lgbm.perimetre_de_la_maille(config, "heure") == "produits_servis"
```

Un test qui encode une décision ne doit pas être réaligné sur le code sans que la
décision bouge d'abord. C'est le seul mécanisme du dépôt qui aurait signalé
l'écart, et il a été désarmé.

### L'ablation de périmètre n'a **pas** été refaite — c'est correct

L'étape 7 n'a lancé aucune variante de périmètre. La conclusion de 6c
(`tous_sauf_batch` ≈ `produits_servis`) a été prise en compte : le périmètre a
été choisi une fois, puis fixé. **Aucun temps de calcul n'a été gaspillé de ce
côté.**

### `historique_suffisant` : calculé en 6c, appliqué nulle part (**I-15**)

Le critère n'existe que dans `src/models/run_ablation.py:414-470`. Ni
`metrics.py`, ni `run_model.py`, ni `optimize_lgbm.py` ne le connaissent — la
chaîne complète est muette dessus.

Conséquence directe : `CTM` et `MINTROUTE` sont **présents** dans le tableau
`jour` du rapport (lignes 135 et 146), avec des MAE de 1,734 et 1,100, et
comptés dans le bilan des verdicts. Or 6c les avait qualifiés comme n'ayant
aucun cycle hebdomadaire complet dans aucun pli d'entraînement — donc aucune des
cinq références n'est définie pour eux. `CTM` est confronté à une barre de MAE
0,000 et reçoit le verdict « égalise » : c'est une comparaison vide.

---

# PARTIE 2 — Contrôles de méthode

## 2.1 — Comparabilité : conforme sur le dispositif, absente sur la question posée

**Ce qui est vérifié et propre**, en lisant le code et non les commentaires :

| Contrôle | État |
|---|---|
| Mêmes quatre plis (dates, D-039) | ✓ `prep.generer_plis` sur le développement, identique partout |
| Même module de métriques | ✓ `metrics.evaluer_par_produit`, aucun appel réécrit |
| Aucune fonction de métrique réécrite pour l'occasion | ✓ `_score_pli` consomme le module standard |
| Même graine | ✓ `modele_lgbm.seed: 42`, `optuna_seed: 42`, `fixer_graines(config)` |
| Mêmes baselines | ✓ lues depuis `resultats_baselines.parquet` (6a), non recalculées |
| Un seul paramètre change par variante | ✓ `_injecter_hyperparametres` fait un `deepcopy` et ne touche que `modele_lgbm` |
| Jeu de test non ouvert | ✓ vérifié par lecture — aucun appel à `charger_test` dans `optimize_lgbm.py` |

Sur le garde-fou du test scellé, une nuance (**M-1**) : le contrôle textuel de
`tests/test_modele.py:329-339` ne balaie que `run_model.py` et
`lightgbm_model.py`. Ni `optimize_lgbm.py` ni `run_ablation.py` n'y figurent. La
vérification manuelle est négative — **il n'y a pas de fuite** — mais le
garde-fou n'a pas suivi la création du module, et il ne la détecterait pas dans
une session future. Par ailleurs, D-040 promet un journal des ouvertures : c'est
un `logger.warning`, non persisté sur disque. Il n'existe aucun fichier
consultable a posteriori.

**Ce qui manque, et c'est le point décisif.** La comparabilité est parfaite entre
les 50 essais d'une même étude. Elle n'existe pas entre l'étape 7 et son point de
départ : **aucun run à hyperparamètres figés n'a été produit dans le dispositif
de l'étape 7.** Sans lui, aucune des deux questions de l'étape ne peut être
tranchée — ni « les hyperparamètres optimisés valent-ils mieux ? », ni « combien
vaut Optuna ? ». Voir **B-1** ci-dessous.

### B-1 — L'apport d'Optuna, mesuré

6c fournit exactement le témoin manquant : hyperparamètres **figés 6b**,
périmètre `produits_servis`, `filtrer_validation=1`, mêmes plis
(`ablation_6c.md:84-85, 90-91`). La comparaison est donc possible sans relancer
quoi que ce soit.

| Maille | MAE non pondéré, HP **figés** (6c) | MAE non pondéré, HP **optimisés** (7) | Apport d'Optuna |
|---|---:|---:|---:|
| `15min` | 2,546 | **2,5444** | **+0,06 %** |
| `heure` | 0,655 | **0,6519** | **+0,49 %** |

Le chiffre de l'étape 7 est vérifié de deux façons : moyenne des 13 MAE du
tableau §b (2,5445), et `mae_non_ponderee` du run MLflow (2,544384). Ils
coïncident.

**Mise en perspective :**

- coût : **29 161,8 s (8 h 06)** à 15 minutes, 1 678,9 s à l'heure, 489,6 s au
  jour, soit environ 8 h 40 de calcul ;
- l'écart-type inter-plis du MAE va de 0,025 à 4,183 selon le produit à
  15 minutes. Un gain de 0,0016 MAE est inférieur de **deux à trois ordres de
  grandeur** à la dispersion ;
- pour comparaison, le correctif `filtrer_validation` de 6c avait rapporté 26 %,
  sans un seul essai d'hyperparamètre.

**Ce n'est pas un échec de l'étape — c'est son résultat, et il n'est pas écrit.**
Que LightGBM soit insensible au réglage sur ce problème est une information utile
et publiable : elle dit que le levier est ailleurs (variables, traitement du
batch, architecture), et elle épargne de futures heures de calcul. Le rapport ne
l'énonce pas, et sa section a) s'intitule « Hyperparamètres **gagnants** ».

### Pourquoi l'optimisation ne pouvait pas donner grand-chose (**I-5**, **I-6**)

| Maille | Essais | Élagués | **Complets** |
|---|---:|---:|---:|
| `15min` | 50 | 37 | **13** |
| `heure` | 50 | 25 | **25** |
| `jour` | 50 | 41 | **9** |

`TPESampler` ne construit son modèle que sur les essais `COMPLETE`. Avec
`n_startup_trials=10` par défaut, il faut dix essais complets avant que le TPE
prenne le relais du tirage aléatoire. **À la maille `jour`, avec 9 essais
complets, il ne l'a jamais pris** : l'étude s'est réduite à une recherche
aléatoire de 9 points.

La preuve est dans `config.yaml` et elle est nette : les hyperparamètres retenus
au `jour` sont **identiques au dernier chiffre** à ceux de `15min` —
`learning_rate` 0,073481, `num_leaves` 85, `min_data_in_leaf` 369,
`feature_fraction` 0,608234, `bagging_fraction` 0,987964, `lambda_l1` 0,310444,
`lambda_l2` 1e-06. Même graine, même espace de recherche, même rang d'essai dans
la phase d'amorçage aléatoire, donc mêmes valeurs. Deux mailles aux volumes,
tailles et distributions radicalement différentes ne peuvent pas partager un
optimum à six décimales : c'est la signature d'un tirage, pas d'une optimisation.

`MedianPruner(n_startup_trials=5, n_warmup_steps=1)` sur seulement quatre plis
élague dès le deuxième pli. Sur `jour`, il a coupé 82 % des essais.

## 2.2 — Conception : la question ne se pose pas telle quelle

L'étape 7 **n'est pas une ablation de variables**. Il n'y a ni ablation
cumulative, ni ablation par retrait, ni familles de variables — le module
s'interdit explicitement de toucher aux variables (`optimize_lgbm.py:6-8`). Les
questions d'ordre d'ajout et d'attribution du gain entre familles corrélées ne
s'appliquent donc pas.

**Aucune ablation de familles de variables n'a jamais été faite dans ce projet.**
6c portait sur le périmètre d'*entraînement* (quels produits), pas sur les
variables. Les six familles attendues — décalages, fenêtres glissantes,
calendaires, cycliques, identité du produit, régime tarifaire — sont **toutes
présentes dans le jeu** (47 colonnes explicatives à 15 minutes, 43 à l'heure, 34
au jour) et **aucune n'a été évaluée pour son apport marginal**. C'est un manque
réel, mais c'est un manque de l'étape 8.4, pas un défaut de l'étape 7.

## 2.3 — Significativité : le contrôle absent, et son résultat

Le rapport ne compare aucun écart à la dispersion inter-plis. Il applique une
**zone morte fixe de ±2 %** (`run_model.py:195-200`), héritée de 6b. Ce seuil est
relatif au MAE, pas à sa variabilité : il ne mesure rien de statistique.

L'écart-type inter-plis existe pourtant dans le rapport — section d), colonnes
« ± modèle » et « ± barre ». Il n'est utilisé que pour un test d'instabilité
relative, jamais pour qualifier les gains. En croisant les deux sections :

### Maille `15min` — 13 produits

| produit | MAE mod. | MAE barre | écart | ± modèle | écart / ± | verdict publié | tenue |
|---|---:|---:|---:|---:|---:|---|---|
| retrait | 5,728 | 7,017 | +1,289 | 0,590 | **1,85** | gagne | **tient** |
| mobile to mobile réception | 6,372 | 7,023 | +0,651 | 0,460 | **1,42** | gagne | **tient** |
| mobile to mobile emission | 6,373 | 7,023 | +0,650 | 0,460 | **1,41** | gagne | **tient** |
| Paiment facture | 1,607 | 1,731 | +0,124 | 0,313 | 0,36 | gagne | bruit |
| CMI TO WALLET | 0,991 | 1,051 | +0,060 | 0,168 | 0,34 | gagne | bruit |
| payement binga | 1,588 | 1,720 | +0,132 | 0,417 | 0,29 | gagne | bruit |
| mobile to mobile Réception Confrère | 1,182 | 1,263 | +0,081 | 0,298 | 0,23 | gagne | bruit |
| mobile to mobile emission Confrère | 1,025 | 1,064 | +0,039 | 0,210 | 0,17 | gagne | bruit |
| versement propre | 6,023 | 6,665 | +0,642 | **4,183** | 0,15 | gagne | bruit |
| versement tiers | 1,490 | 1,403 | −0,087 | 1,354 | 0,06 | perd | bruit |
| emission cash express | 0,487 | 0,487 | 0,000 | 0,025 | 0,00 | égalise | — |
| Micro Paiement — Réception | 0,106 | 0,104 | −0,002 | 0,202 | 0,01 | égalise | — |
| Micro Paiement — Emission | 0,106 | 0,104 | −0,002 | 0,202 | 0,01 | égalise | — |

**Trois verdicts « gagne » sur neuf résistent.** Six sont des écarts inférieurs à
un écart-type inter-plis.

Le cas le plus net est `versement propre` : un gain publié de **+9,6 %** pour une
dispersion inter-plis de **69 % du MAE** (4,183 pour 6,023). Sur quatre plis, cet
écart ne démontre rien. Le verdict `perd` de `versement tiers` (−6,1 % pour une
dispersion de 91 %) est tout aussi vide — dans l'autre sens.

### Maille `heure` — 5 produits

| produit | MAE mod. | MAE barre | écart | ± modèle | écart / ± | verdict publié | tenue |
|---|---:|---:|---:|---:|---:|---|---|
| Virement émis vers un confrère | 0,808 | 0,913 | +0,105 | 0,050 | **2,10** | gagne | **tient** |
| resiliation | 0,560 | 0,630 | +0,070 | 0,038 | 0,85 | gagne | limite |
| Virement émis vers AWB | 0,756 | 0,807 | +0,051 | 0,192 | 0,25 | gagne | bruit |
| Alimentation carte Floussy Propre | 0,667 | 0,718 | +0,051 | 0,376 | 0,12 | gagne | bruit |
| distribution cash express | 0,468 | 0,474 | +0,006 | 0,094 | 0,04 | égalise | — |

**Un verdict « gagne » sur quatre résiste**, un second est à la limite.

### Maille `jour` — 24 produits

Ici le contrôle passe massivement : **17 des 22 verdicts « perd » dépassent
l'écart-type inter-plis**, souvent d'un facteur 1,3 à 3,2. Le modèle journalier
perd **réellement**, ce n'est pas un artefact de dispersion. Mais voir **B-2** —
l'écart mesuré n'est pas pour autant un résultat de modélisation.

### Ce que le contrôle change à la lecture

| Maille | Écarts sous 1 écart-type | « gagne » non concluants | « perd » non concluants |
|---|---|---|---|
| `15min` | 10 / 13 | 6 / 9 | 1 / 1 |
| `heure` | 4 / 5 | 3 / 4 | 0 / 0 |
| `jour` | 5 / 24 | — | 4 / 22 |

**Réserve sur la méthode de ce contrôle.** Faute d'artefact persisté (**I-8**),
je n'ai pas accès au MAE par pli du modèle : j'ai dû rapporter l'écart à
l'écart-type marginal de chaque prédicteur, lu dans le rapport. C'est un test
**conservateur** — les erreurs du modèle et de sa baseline sont fortement
corrélées d'un pli à l'autre, et un test apparié (écart-type de la *différence*
pli à pli) serait plus puissant et sauverait probablement quelques verdicts.
**Il n'invalide donc pas ces verdicts ; il établit qu'ils ne sont pas démontrés
en l'état.** Le test apparié demande les MAE par pli, qui n'ont pas été
sauvegardés — c'est exactement le coût de **I-8**.

## 2.4 — Restitution des résultats

| Attendu | État |
|---|---|
| Les deux gains côte à côte — persistance **et** moyenne mobile 4 sem. | ✓ **conforme**, colonnes `gain / persist.` et `gain / MM4s` aux trois mailles |
| Résultats par produit, pas seulement en moyenne | ✓ **conforme**, une ligne par produit |
| Les deux agrégations, non pondérée et pondérée volume | ✗ **absentes du rapport** (**I-12**) — elles existent dans MLflow |
| Critère de décision = nombre de produits qui égalent ou dépassent leur baseline | ~ **partiel** — le bilan des verdicts (§b) et le point de contrôle (§c) l'appliquent, mais §c ne couvre que 15 minutes |
| Les trois mailles traitées | ✓ **conforme** |

Le premier point mérite d'être souligné à l'actif de l'étape : la mise en garde
de 6c est respectée, la moyenne mobile n'est jamais publiée seule. À 15 minutes,
le tableau montre bien qu'elle est enfoncée (`retrait` : gain de 85,4 % sur elle,
contre 18,4 % sur la persistance) — le lecteur ne peut pas se tromper.

L'absence des agrégations (**I-12**) est plus gênante qu'il n'y paraît : c'est
précisément la ligne `mae_ponderee_volume` de la maille `jour` (3 901) qui
révèle d'un coup d'œil que l'agrégat n'est que `Virement reçu`. En la laissant
dans MLflow, le rapport se prive de son propre signal d'alarme.

Enfin, la section §c annonce : « Le ratio "produits battant ou égalant la
persistance" est **le critère de progression par rapport à 6b** » — puis ne donne
aucun chiffre de 6b (**I-13**). La progression annoncée n'est pas mesurée.

### B-2 — La population de la maille `jour`

D-026 impose quatre blocs : produits porteurs de signal actifs, produits sans
signal, produits éteints, et l'ensemble « fourni pour transparence, jamais mis en
avant ». **Le rapport ne fait aucun bloc.** Les 24 produits `jour` sont dans un
tableau unique dont on tire un bilan « 0 gagne / 22 perd / 2 égalise ».

Or `rb.stabilite` (`run_baselines.py:260-273`) moyenne le MAE sur **les quatre
plis**, sans filtrer sur `actif_en_validation` — la colonne `plis_actifs` est
calculée puis jamais utilisée par `confronter`. D'après la décomposition de 6c,
plusieurs de ces produits n'ont d'activité que sur un pli :

| produit | volume réel par pli (6c) | plis actifs |
|---|---|---|
| `Transfert Wafacash` | 0, 2, 0, 0 | 1 / 4 |
| `Commerçant to commerçant emission` | 2, 0, 0, 0 | 1 / 4 |
| `Commerçant to commerçant réception` | 2, 0, 0, 0 | 1 / 4 |
| `Réception de Regul` | 0, 2, —, — | 1 / 4 |
| `Alimentation Détaillant réception Tiers` | 0, 0, 0, 5 | 1 / 4 |
| `CTM` | 0 | **0 / 4** |

Le « MAE 1,392 contre 0,009 » de `Transfert Wafacash` compare deux prédicteurs
sur une série qui vaut zéro presque partout. Ce n'est pas une défaite de
modélisation, c'est le constat que le modèle prédit une petite valeur positive là
où la série est vide — ce que D-026 dit expressément de ne pas agréger.

**L'incohérence est attestée par MLflow** : le même run enregistre
`n_produits = 23` (il filtre, lui, sur `actif_en_validation & a_sa_maille`), là
où le rapport en affiche **24**. Le produit surnuméraire est `CTM`, actif sur
aucun pli, confronté à une barre de MAE 0,000, verdict « égalise ». Deux chiffres
contradictoires pour un seul run, et c'est celui du rapport qui alimente le
bilan.

---

# PARTIE 3 — Contrôles de couverture

## L'encodage cyclique : **non traité**

Les deux formes coexistent toujours. À la maille `jour`, l'inventaire de 6c
recense `jour_semaine`, `jour_semaine_sin` et `jour_semaine_cos` côte à côte.
Aucune comparaison n'a été faite à l'étape 7.

**Ce n'est pas un écart au plan** : D-020 (statut *provisoire*) renvoie
explicitement l'arbitrage à « l'analyse d'importance de l'étape 8.4 ». L'étape 7
n'avait pas à le trancher. Mais le rapport ne dit pas qu'il ne le traite pas, ni
pourquoi — un lecteur qui attend cette réponse ne saura pas où elle est partie.

Le point reste ouvert et il a un coût : à 15 minutes, 47 colonnes explicatives
dont plusieurs doublons de représentation. L'argument de D-020 (« un arbre
découpe très bien une variable ordinale ») est solide et la mesure serait rapide.

## La pondération des observations : **non testée**

Aucune trace : `lgb.Dataset` est construit sans argument `weight`
(`lightgbm_model.py:249-261`), et aucune clé de pondération n'existe dans
`config.yaml`.

D-050 l'avait écartée **pour le cas du batch**, avec un motif explicite — elle
corrigerait le symptôme en laissant dans l'entraînement des lignes dont la
structure est un artefact technique — tout en la déclarant « disponible pour les
déséquilibres entre produits légitimes ». 6c l'avait reclassée en remède n°3, en
notant qu'elle n'aiderait pas `Virement reçu` lui-même.

L'usage visé ici est différent des deux : une pondération inverse au volume pour
obtenir une performance plus équitable **entre produits servis**. Sous perte de
Poisson, `retrait` (MAE 5,7) pèse mécaniquement bien plus que
`Micro Paiement` (MAE 0,106) dans le gradient. Cette question-là n'a été ni
posée, ni tranchée, ni consignée.

## Les variables relatives : **absence confirmée, non consignée**

6c a mené l'inventaire (`ablation_6c.md:450-465`) : aucun ratio explicite,
6 variables partageant l'échelle de la cible, 26 bornées ou sans échelle — toutes
calendaires. Le constat est solide.

L'hypothèse d'extrapolation qui les motivait a bien été réfutée par le test de 6c
(la part de lignes hors d'atteinte **décroît** de 1,14 % à 0,34 % du pli 1 au pli
4, quand le biais croît de −291 à −2 836). Elles ne sont donc plus prioritaires,
et c'est justifié.

**Mais aucune entrée de `decisions.md` ne l'enregistre.** L'absence reste un
constat de session, dans un rapport intermédiaire, au lieu d'être un choix
journalisé avec sa preuve. C'est exactement la situation que le journal existe
pour éviter : dans trois mois, rien ne distinguera « écartées après mesure » de
« jamais envisagées ». Même remarque pour la réfutation de l'hypothèse
d'extrapolation elle-même, qui est un résultat négatif de valeur.

---

# PARTIE 4 — Contrôles de conclusion

Le rapport de l'étape 7 **ne formule aucune conclusion rédigée**. Il n'y a ni
section de synthèse, ni verdict, ni recommandation — seulement cinq sections de
tableaux avec des chapeaux descriptifs. Les « conclusions » auditables sont donc
les titres, les chapeaux et les bilans chiffrés.

C'est déjà en soi un manque : une conclusion négative doit être **expliquée**, et
la maille `jour` en produit une massive (0 gagne sur 24) qui n'est ni commentée
ni rapprochée du diagnostic de 6c, lequel en donne pourtant la cause.

| Conclusion implicite | Soutenue ? |
|---|---|
| « **a) Hyperparamètres gagnants** » | **Non.** Rien ne mesure ce qu'ils gagnent. Mesuré ici : +0,06 % et +0,49 %. |
| « 12 produits sur 13 battent ou égalent la persistance » (§c) | **Partiellement.** Direction correcte, mais 6 des 9 gains sont sous l'écart-type inter-plis, et 3 des 12 « battent ou égalent » sont des « égalise » dont un contre le prédicteur zéro. |
| Bilan `jour` : « 0 gagne / 22 perd » | **Non.** Population non conforme à D-026, `CTM` inclus à tort, désaccord avec MLflow (23 vs 24). |
| « Produits plus instables que la baseline : 18 sur 24 » (§d, `jour`) | **Oui**, mais sans portée : sur des séries actives 1 pli sur 4, l'écart-type inter-plis mesure l'intermittence de la série, pas l'instabilité du modèle. |
| Chapeau §d : « un modèle plus instable […] indique que l'optimisation a causé du surapprentissage » | **Non testé.** L'inférence exigerait de comparer l'instabilité **avant et après** optimisation, pas modèle contre baseline. Le témoin manquant de **B-1** manque aussi ici. |

## Le piège signalé par 6c : mis en commun contre par produit

**Il n'est pas reproduit.** Le rapport de l'étape 7 est, sur ce point précis,
plus prudent que celui de 6b : il ne publie aucun chiffre mis en commun, et
raisonne exclusivement produit par produit. La confusion « +45,7 % mis en commun
contre +0,07 médian par produit » relevée en 6c ne peut pas se produire ici.

C'est le revers de **I-12** : en n'affichant aucune agrégation, le rapport
s'immunise contre ce piège — et se prive du signal que l'agrégat pondéré de la
maille `jour` aurait donné.

## Conclusions portant sur la bonne maille et le bon périmètre

**Conforme.** Chaque tableau est titré par sa maille, chaque produit apparaît à
sa maille d'affectation (filtre `maille == maille_du_produit`), et le périmètre
d'entraînement est déclaré par maille dans le tableau « Dispositif ». D-028 (« les
métriques de deux mailles ne se comparent jamais ») est respectée : aucun MAE
n'est comparé d'une maille à l'autre.

---

# Ce qu'il faut faire ensuite

Ordonné par rapport valeur / coût. Les trois premiers points ne demandent **aucun
entraînement**.

| # | Action | Coût | Ce que ça débloque |
|---|---|---|---|
| **1** | **Restaurer les commentaires de `config.yaml`** depuis `git show HEAD:config/config.yaml`, en réappliquant à la main les 3 changements de valeur. Puis retirer `sauvegarder_hyperparametres` ou le faire écrire dans un fichier séparé (`config/hyperparametres_optimises.yaml`). | 30 min | Empêche la prochaine exécution de détruire à nouveau la configuration. **À faire avant toute autre chose** — le fichier d'origine n'existe plus que dans git. |
| **2** | **Journaliser dans `decisions.md`** : D-058 `filtrer_validation` actif par défaut (avec le diagnostic 6c) ; D-059 périmètre `produits_servis` à 15 min et à l'heure, **remplaçant D-050** ; D-060 variables relatives écartées, hypothèse d'extrapolation réfutée ; D-061 hyperparamètres retenus et leur apport mesuré. Reconstituer le test de garde de D-050 sur la nouvelle valeur. | 1 h 30 | Remet le journal en position de source de vérité. Sans ça, tous les points suivants s'appuient sur une configuration que rien ne justifie par écrit. |
| **3** | **Compléter le rapport de l'étape 7** avec : le tableau optimisé/figé de **B-1**, les deux agrégations (déjà dans MLflow), la colonne écart / écart-type inter-plis, et deux paragraphes de conclusion — dont un sur le résultat négatif. | 2 h | Rend l'étape 7 publiable telle quelle, avec sa vraie conclusion. **C'est le meilleur rapport valeur/coût de la liste.** |
| **4** | **Persister les artefacts de l'étape 7** : rejouer la seule phase 3 de `optimize_lgbm.py` (réévaluation aux hyperparamètres déjà connus, pas les 50 essais) en ajoutant l'écriture de `resultats_modele_7.parquet` et `predictions_modele_7.parquet`. | ~45 min de calcul + 1 h de code | Permet le test de significativité **apparié**, plus puissant que celui de §2.3, qui tranchera définitivement les 6 verdicts douteux à 15 minutes. Aligne l'étape sur D-047. |
| **5** | **Appliquer `historique_suffisant` et les blocs de D-026** dans `metrics.py` / `confronter`, et refaire la restitution de la maille `jour` sur cette base. | 3 h + réévaluation | Rend le bilan `jour` lisible. Sort `CTM`, `MINTROUTE` et les produits actifs sur un seul pli des agrégats. Résout **B-2** et l'écart 23/24 avec MLflow. |
| **6** | **Traiter le produit batch** — le remède n°1 de 6c, jamais mis en œuvre. Modèle propre ou règle calendaire (jour ouvré de début/fin de mois) pour `Virement reçu`, et périmètre `tous_sauf_batch` au jour. | 1 à 2 jours | Débloque **toute** la maille `jour` : c'est la condition pour que ses chiffres mesurent autre chose qu'un seul produit. Sans ça, l'étape 8 au jour reproduira le même résultat. |
| **7** | **Étape 8.4 — ablation des familles de variables** (décalages, fenêtres, calendaires, cycliques, produit, tarifaire) **et arbitrage cyclique/ordinal** (D-020). En ablation par retrait, plus lisible ici que la cumulative. | 1 jour + calcul | C'est le levier restant, maintenant que les hyperparamètres sont écartés par **B-1**. Ferme D-020, allège le jeu de variables. |
| **8** | **Pondération inverse au volume**, en variante documentée. | 3 h + calcul | Ferme la dernière question ouverte de la Partie 3. Faible priorité : l'enjeu est l'équité entre produits, pas la performance globale. |
| **9** | Étendre le garde-fou textuel du test scellé à tous les modules de `src/models/`, et persister le journal d'ouverture de D-040 dans un fichier. | 45 min | Referme **M-1** avant que le nombre de modules augmente. |
| **10** | Nettoyer `_CLES_HORS_LGBM` (**M-5**), le tableau markdown cassé (**M-3**), l'affichage de `lambda_l2` (**M-4**), et faire lire `hyperparametres_optimises` par `parametres_lgbm` (**M-6**). | 1 h | Hygiène. `M-6` est le seul qui compte vraiment : en l'état, une réexécution de `run_model.py` repart des valeurs 6b sans le signaler. |

**Sur Prophet (étape 7 au plan, **M-9**)** : à trancher explicitement plutôt qu'à
laisser en suspens. Le plan lui-même le classe en « comparatif ajustable » hors
chemin critique. Mon avis : l'abandonner et l'écrire, plutôt que de le porter
comme une dette. `src/models/prophet_model.py` existe déjà si l'arbitrage
change.

---

# Points que je vous demande de trancher

1. **La maille `jour` : corriger la restitution, ou traiter le batch d'abord ?**
   Les deux sont nécessaires (points 5 et 6). Ma recommandation : **le batch
   d'abord**. Corriger la restitution sans traiter `Virement reçu` produira un
   tableau propre sur un modèle qui ne prédit toujours pas le quart du volume —
   et il faudra tout refaire après. L'ordre inverse coûte une réévaluation de
   plus mais donne un résultat lisible en une passe. *Réserve* : le point 6
   engage 1 à 2 jours ; si le calendrier du stage est tendu, l'ordre 5 → 6 permet
   d'avoir quelque chose de présentable plus tôt.

2. **D-050 : remplacée, ou amendée ?** `produits_servis` à 15 minutes et à
   l'heure est le bon choix au vu de 6c, mais le journal veut une entrée. Deux
   voies : **remplacer** D-050 par une D-059 (elle passe au statut *remplacée*,
   bloc de fin de document), ou **l'amender** en ajoutant une entrée liée qui
   étend son raisonnement. Ma recommandation : **remplacer**, parce que le
   périmètre change aux deux mailles et que le motif de D-050 (le gradient du
   batch) n'est plus le motif retenu (les produits creux n'apportent rien).

3. **Que devient l'étude Optuna ?** Trois options : (a) l'acter comme résultat
   négatif et passer aux variables — ma recommandation, adossée à **B-1** ;
   (b) la relancer proprement, avec `storage=` persisté, un budget d'essais
   complets garanti (pruner plus tolérant, ou `n_trials` porté à 150) et le
   traçage MLflow qu'exige le plan 8.3 — coût estimé 24 h de calcul pour un gain
   attendu que **B-1** situe sous le pour cent ; (c) la relancer **après** le
   traitement du batch et l'ablation de variables, quand le modèle aura changé de
   nature. L'option (c) est défendable si vous tenez à ce que 8.3 figure au
   rapport de stage avec un dispositif irréprochable.

4. **Le test de significativité doit-il devenir un critère de verdict ?**
   Aujourd'hui `confronter` tranche sur une zone morte fixe de ±2 %. Faut-il la
   remplacer par un critère de dispersion (écart apparié > 1 écart-type
   inter-plis), ou la conserver et **publier les deux colonnes** ? Ma
   recommandation : **conserver la zone morte et ajouter la colonne** — le
   verdict à ±2 % reste lisible par un opérationnel, et la colonne de dispersion
   dit au relecteur technique ce qu'il vaut. Changer le critère rétroactivement
   rendrait 6a, 6b et 6c incomparables.

5. **Faut-il rejouer 6b pour restaurer sa reproductibilité (I-2) ?** Le défaut de
   `filtrer_validation` a changé, donc `reports/lightgbm_6b.md` n'est plus
   reproductible depuis le code courant. Deux voies : rejouer 6b avec
   `filtrer_validation=False` explicite pour figer ses chiffres, ou **acter que
   6b est un état historique dépassé** et le mentionner en tête de son rapport.
   Ma recommandation : la seconde, gratuite — 6b n'a jamais eu vocation à être un
   chiffre publié (D-029 : les chiffres publiés viennent de l'étape 10).
