# P7 — Audit de l'inférence opérationnelle

Date : 2026-08-19
Périmètre : audit seul. **Aucune correction n'a été appliquée**, aucun modèle
réentraîné, aucun artefact ni aucune formule de feature modifiés.

---

## 1. Chemin complet de production

| # | Étape | Module / fonction | Entrée | Sortie | Exceptions |
|---|-------|-------------------|--------|--------|------------|
| 0 | Routage | `src/models/routage.router` | libellé produit | `EntreeRoutage` (strategie_code, maille, classe) | `ProduitInconnu` |
| 1 | Source historique | **absente** (injection manuelle `tables_agregees=`) | — | table agrégée | `DonneesInvalides` si non injectée |
| 2 | Grille temporelle | `historique.construire_historique` | table agrégée | grille complète + `RapportHistorique` | `DonneesInvalides` |
| 3 | Masque anomalies | `data.anomalies.appliquer_masque_anomalies` | grille | grille masquée (`pd.NA`) | — |
| 4 | Fraîcheur + profondeur | `preparation.exiger_historique_servable` | `RapportPreparation` | — | `DonneesInvalides`, `HistoriqueInsuffisant` |
| 5 | Anti-fuite | `predictor._verifier_anti_fuite` | grille, instant | — | `DonneesInvalides` |
| 6 | Features | `features_inference.construire_features` | grille masquée | vecteur + `RapportFeatures` | `FeaturesInvalides` |
| 7 | Alignement | `aligner_sur_contrat` / `verifier_nan_features` | vecteur | vecteur ordonné | `FeaturesInvalides` |
| 8 | Scoring | `predictor._scorer` → `Booster.predict` | vecteur | réel > 0 | `ErreurPrediction` |
| 9 | Contrat | `types.ResultatPrevision` | valeur + statut | résultat validé | `ValueError` |

**Ordre vérifié conforme** : masque après complétion (sinon `fillna(0)` écraserait
les `pd.NA`), contrôles après masque, anti-fuite et fraîcheur **avant** tout appel
LightGBM.

**Chemin parallèle** : un seul existe — le paramètre `features=` de `predire()` /
`predire_lot()`, qui court-circuite les étapes 2 à 6. Il conserve les étapes 7 à 9
(alignement, NaN, scoring) mais **perd les garde-fous fraîcheur, profondeur et
anti-fuite**. C'est la source du problème critique n°1 ci-dessous.

## 2. Architecture réellement utilisée

Orchestration pure dans `predictor.py` : aucun nom de produit en dur, aucune
formule de feature, aucune table modèle→fichier. Chargements paresseux et
mémorisés (registre, config, artefacts, grilles par `(maille, instant)`).
Séparation statut / exception respectée.

## 3. État de l'injection historique — **travail restant**

- `database/connection.py` est **vide** (0 octet).
- `scripts/load_csv_to_sql.py` est un chargeur CSV→SQL Server ponctuel
  (`raw_transactions`), pas un adaptateur de lecture d'inférence.
- `src/inference/` n'importe **rien** de `database/` : aucun `pyodbc`, aucun
  `sqlalchemy`, aucun `create_engine`.

Il manque donc, pour passer d'un moteur testable à un moteur alimenté :

1. une fonction de lecture BD → table agrégée `(produit, slot_start, nbre_transaction)` ;
2. l'agrégation aux deux mailles (15 min et heure) ;
3. la série journalière `(produit, date, nb_transactions)` pour la Classe 2 ;
4. le câblage vers `tables_agregees=` / `historique=`.

Conformément à la consigne, **rien n'a été implémenté**.

## 4. État de `predire_lot`

Correct sur la boucle : ordre d'entrée conservé, complétude (aucun filtrage),
`produit_inconnu` converti en statut, indépendance des erreurs entre produits.

**Mais le paramètre `features=` y est structurellement faux** (voir §10, P7-1).

## 5. Contrat des statuts — conforme

L'invariant `prediction != None ⇔ statut == "ok"` est **validé à la construction**
de `ResultatPrevision`, pas laissé à la discipline de l'appelant. Les sept statuts
forment un ensemble fermé ; tout statut non-`ok` exige un message non vide.
Aucune conversion silencieuse d'erreur en zéro : `_scorer` lève sur valeur non
finie ou négative plutôt que d'écrêter. Vérifié sur les 46 produits (test e2e).

## 6. Audit calendrier — conforme, mais borne proche

- Aucune date religieuse en Python ; tout vient de `data/calendar/feries_religieux.csv`.
- Borne prudente = minimum des bornes hautes par origine (civil / religieux) —
  logique correcte, une absence de couverture n'est jamais lue comme couverture infinie.
- Décision A respectée : hors couverture → WARNING + prédiction autorisée.
- Le warning est bien **conservé dans `ResultatPrevision.message`** (via
  `_message_ml`), pas seulement journalisé — donc exploitable par l'appelant.
- Couverture normale → `message = None`, aucun faux warning.

⚠️ **Dernière date religieuse : 2026-08-26** (Aid al-Mawlid). Nous sommes le
2026-08-19 : la couverture expire dans **7 jours**. Ce n'est pas bloquant
(Décision A), mais au-delà toutes les prévisions porteront un warning permanent.
**Le référentiel doit être prolongé pour 2027.**

## 7. Audit anomalies — conforme

`data/referentiel/anomalies.csv` : 58 lignes, 4 `confirme` / 54 `provisoire`,
3 produits distincts. Politique par maille correcte (15 min → `{confirme,
provisoire}` ; heure → aucun masque, cohérent avec ce que `final_heure` a vu à
l'entraînement). Aucune détection automatique, aucune date en dur.

**Point latent mesuré** : le risque de faute de frappe silencieuse est **réel mais
non réalisé** — le croisement produits-anomalies × registre donne **zéro orphelin**
aujourd'hui. Le référentiel est donc sain. Le risque ne concerne que les
*futures* éditions du CSV. → classé **MINEUR**, traitement en P8 acceptable.

## 8. Audit modèles — conforme

Routage 15min → `final_15min`, heure → `final_heure`. Aucun artefact chargé pour
Classe 2/3 (chargement paresseux, vérifié par le test d'étanchéité). Modalités
catégorielles et ordre des features issus de l'artefact. SHA-256 (16 premiers
caractères), inchangés après l'audit :

```
final_15min.txt                0f464c8e45fc419b
final_15min_metadonnees.json   15dbec39655f0d7f
final_heure.txt                a509187c18af12e3
final_heure_metadonnees.json   fcb5ebb2ef8008e6
```

## 9. Tests end-to-end

| Cas | Attendu | Observé |
|-----|---------|---------|
| A. 15min nominal | ok | ✅ `versement propre` → 10.705375321004464 |
| B. heure nominal | ok | ✅ |
| C. Classe 2 | règle gelée | ✅ |
| D. Classe 3 | hors_perimetre | ✅ 25/25, `prediction=None` |
| E. historique retardé | donnees_invalides | ✅ LightGBM non appelé |
| F. < 28 jours | historique_insuffisant | ✅ |
| G. fuite | donnees_invalides | ✅ |
| H. feature invalide | features_invalides | ✅ |
| I. hors couverture | ok + warning | ✅ warning dans `message` |
| J. lot mixte | indépendance | ✅ ordre et complétude |

**Suites d'inférence : 131 tests passés** (e2e_p6, fraicheur_p6c, refus, contrat,
routage), 0 échec.

**Suite complète (étape 13) : 1997 passés, 2 échecs, 2 ignorés** (17 min 24 s).
Les 2 échecs sont **exactement les deux échecs préexistants hors périmètre**,
tous deux imputables à `src/models/evaluate_final_classe2.py:142` :

```
FAILED tests/test_evaluate_final.py::TestOuvertureDuTest::test_seul_module_de_modelisation_a_ouvrir_le_test
FAILED tests/test_modele.py::TestTestScelle::test_aucun_module_de_modelisation_n_ouvre_le_test
```

**Aucune régression nouvelle.** Les exemptions du test scellé n'ont pas été
modifiées.

### Non-régression (étape 10)

`versement propre` / `2026-05-01 10:15` / `horizon=1` →
**10.705375321004464**, écart **0.0** — identique au bit près. Test scellé non modifié.

## 10. Problèmes classés par gravité

### 🔴 P7-1 — CRITIQUE — `predire_lot(features=...)` attribue la prévision d'un produit à un autre

**Problème.** `predire_lot` documente `features` comme « table indexée par
(produit, instant) couvrant les demandes ML du lot ». En réalité la boucle passe
l'objet **entier et inchangé** à chaque `_servir_modele` :

`predictor.py:414` → `self._servir(demande, entree, features)`

Aucun découpage par produit n'est fait. `_aligner_features_fournies`
(`predictor.py:696`) exige alors une seule ligne, d'où deux comportements :

- table à N > 1 lignes → **tous** les produits ML du lot sortent en
  `donnees_invalides` (« 2 lignes, une seule est attendue ») ;
- table à 1 ligne → ce **même** vecteur sert **tous** les produits ML du lot, en
  statut `ok`.

**Reproduction** (vecteur de `versement propre` passé à un lot de 2 produits) :

```
LOT versement propre -> ok 10.705375321004464
LOT retrait          -> ok 10.705375321004464   ← faux
vérité unitaire : retrait -> ok 89.16179896004564
```

**Impact.** `retrait` reçoit la prévision de `versement propre` : erreur de
**−88 %**, servie avec statut `ok`, sans warning, sans message. L'invariant
`prediction != None ⇔ ok` est formellement respecté — c'est précisément ce qui
rend le défaut indétectable en aval. C'est le seul cas trouvé où le système
produit un **nombre faux et crédible**.

Ce chemin contourne en outre fraîcheur, profondeur observable et anti-fuite
(étapes 2 à 5), tous les garde-fous acquis en P5/P6.

**Peut-il se produire en production ?** Pas aujourd'hui : aucun appelant ne
passe `features=` (tous les tests et le batch P6 utilisent `features=None`, seul
chemin sûr). Le risque est **latent** et s'ouvrira au premier appelant qui suivra
la docstring — typiquement le batch vectorisé prévu pour P8.

**Correction minimale proposée** — au choix :

- **(a) fermer le chemin** : supprimer le paramètre `features` de `predire_lot`,
  ou lever `NotImplementedError` s'il est non-`None` ;
- **(b) l'implémenter** : dans la boucle, extraire la ligne du produit courant
  (`features.loc[[(demande.produit, demande.instant)]]`) et refuser si absente ;
- **(c) documenter** l'écart et interdire l'usage.

**Risque scientifique : nul.** Aucune de ces options ne touche features, modèles,
seuils ni artefacts ; le chemin nominal (`features=None`) est inchangé — la
référence scellée 10.705375321004464 est conservée par construction.

**→ Décision requise (a / b / c). Aucune correction appliquée.**

### 🟠 P7-2 — IMPORTANT — Adaptateur BD absent

Le moteur n'est pas alimentable en production (§3). Ce n'est pas un défaut de
conception mais un périmètre non encore réalisé. **Travail restant, à planifier.**

### 🟠 P7-3 — IMPORTANT — Couverture calendaire expire le 2026-08-26

7 jours de marge. Non bloquant (Décision A), mais toute prévision au-delà portera
un warning permanent. **Prolonger le CSV pour 2027** — maintenance par ajout de
lignes, aucun code à modifier.

### 🟡 P7-4 — MINEUR — Anomalies non croisées avec le registre

Risque de typo silencieuse **réel mais non réalisé** (0 orphelin). Un contrôle de
cohérence au chargement suffirait. Traitement P8 acceptable.

### 🟢 P7-5 — ACCEPTABLE — `_servir_regle` renvoie `instant = date visée`

Les branches ML renvoient `instant = demande.instant`, la branche règle renvoie
la date visée (`instant + horizon`). Divergence **intentionnelle et documentée**
(sémantique de la maille jour), mais un consommateur joignant les deux mailles
sur `slot_start` doit en être averti. Aucune action.

### Chemins dangereux — recherche systématique (étape 11)

| Recherche | Résultat |
|-----------|----------|
| `read_parquet` dans `src/inference` | ❌ aucun |
| accès artefacts hors `modeles.py` | ❌ aucun |
| `fillna(0)` sur données inconnues | ❌ aucun (occurrences en commentaire ou complétion documentée) |
| `clip` / `max(0, prediction)` | ❌ aucun — non-écrêtage explicitement assumé |
| arrondi silencieux | ❌ aucun (`round` uniquement sur des retards en créneaux) |
| normalisation silencieuse de produits | ❌ aucun |
| contournement registre / fraîcheur / profondeur | ⚠️ **uniquement via `features=`** (P7-1) |
| appel LightGBM hors garde-fous | ⚠️ **idem** (P7-1) |

## 11. Décisions nécessitant votre accord

1. **P7-1** : option (a), (b) ou (c) ? — *recommandation : **(a)**, la plus sûre ;
   le batch vectorisé de P8 pourra rouvrir le chemin proprement s'il en a besoin.*
2. **P7-3** : prolonger le référentiel calendaire pour 2027 maintenant ou en P8 ?
3. **P7-4** : contrôle de cohérence anomalies × registre en P7 ou P8 ?

## 12. Verdict final

# 🟠 P7 avec points non bloquants

Le chemin nominal (`features=None`) est **sain, verrouillé et non régressé** :
131 tests d'inférence au vert, référence scellée identique au bit près, contrat
des statuts formellement garanti, aucun écrêtage, aucune fabrication de zéro.

Un défaut **critique mais latent** (P7-1) existe sur un chemin secondaire
aujourd'hui inutilisé. Il n'affecte aucune prévision produite à ce jour, mais
doit être fermé **avant** que P8 ne construise le batch vectorisé qui l'emprunterait.

Conformément à l'étape 12, **l'audit s'arrête ici** : aucune correction n'a été
appliquée et P8 n'est pas entamé.
