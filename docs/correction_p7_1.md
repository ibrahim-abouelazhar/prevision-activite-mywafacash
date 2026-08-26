# Correction P7-1 — fermeture du chemin `features=`

**Date** : 2026-08-20
**Périmètre** : défaut P7-1 uniquement (audit `docs/audit_p7.md`, §10)
**Décision retenue** : option **(a)** de l'audit — *fermer le chemin*
**Statut** : appliquée, testée, vérifiée

---

## 1. Problème initial

`Predicteur.predire_lot` documentait son paramètre `features` comme
« table indexée par (produit, instant), couvrant les demandes ML du lot ».

En réalité, la boucle passait l'objet **entier et inchangé** à chaque demande :

```python
resultats.append(self._servir(demande, entree, features))   # features non découpé
```

Aucun découpage par produit n'était effectué. En aval,
`_aligner_features_fournies` exigeait une ligne unique, d'où deux comportements,
tous deux faux :

| Table fournie | Comportement observé |
|---|---|
| N > 1 lignes | **tous** les produits ML du lot sortaient en `donnees_invalides` |
| 1 ligne | ce **même** vecteur servait **tous** les produits ML du lot, en statut `ok` |

Reproduction de l'audit (vecteur de `versement propre` passé à un lot de 2 produits) :

```
LOT versement propre -> ok 10.705375321004464
LOT retrait          -> ok 10.705375321004464   ← faux
vérité unitaire : retrait -> ok 89.16179896004564
```

`retrait` recevait la prévision de `versement propre` : erreur de **−88 %**,
servie en statut `ok`, sans message ni warning.

## 2. Pourquoi `features=` était dangereux

Trois raisons distinctes, cumulatives :

1. **Attribution croisée silencieuse.** C'est le seul cas trouvé dans tout
   l'audit où le système produisait un **nombre faux et crédible**. L'invariant
   `prediction != None ⇔ statut == "ok"` était formellement respecté — c'est
   précisément ce qui rendait le défaut indétectable en aval. Un tableau de bord
   consommant ce résultat n'avait aucun moyen de le distinguer d'une prévision
   correcte.

2. **Contournement de tous les garde-fous P5/P6.** Fournir un vecteur
   dispensait de lire l'historique, donc de le contrôler. Le chemin sautait
   intégralement :
   - la préparation de l'historique (P5-D) ;
   - le masque d'anomalies ;
   - le contrôle de **fraîcheur** (branché en P6-C, bloquant n°1 de l'audit P6) ;
   - la **profondeur observable** (28 jours) ;
   - le contrôle **anti-fuite**.

   Un historique en retard d'une journée, ou long de 5 jours, ou contenant la
   cible elle-même, produisait quand même une valeur en statut `ok`.

3. **Risque latent et croissant.** Aucun appelant ne passait `features=` — le
   risque n'était pas réalisé. Mais la docstring *invitait* à l'usage, et le
   premier appelant à la suivre aurait été le batch vectorisé prévu pour P8.
   Le défaut se serait ouvert exactement au moment où il aurait fait le plus de dégâts.

## 3. Décision : fermeture du chemin

Option **(a)** de l'audit. Le chemin n'est **pas** réimplémenté correctement :
le découper par `(produit, instant)` ne suffirait pas, il faudrait aussi lui
faire traverser les cinq garde-fous ci-dessus — ce qui reviendrait à réécrire
le chemin nominal. Aucun besoin actuel ne le justifie.

Le paramètre est **conservé dans la signature** plutôt que supprimé. Motif :
un appelant existant obtient ainsi un message explicite nommant le défaut,
au lieu d'un `TypeError: unexpected keyword argument` illisible.

**Choix exception plutôt que statut.** Le refus lève `NotImplementedError` :

- un **statut** décrirait un état métier prévu (« ce produit n'est pas servi »),
  alors qu'il s'agit ici d'un appel à une voie fermée — ce n'est pas un état du
  métier mais une erreur de programmation ;
- `NotImplementedError` **n'hérite pas** de `PredictionError`. Elle traverse donc
  le contrat d'erreur du moteur : un appelant enveloppant sa boucle d'un
  `except PredictionError` ne peut pas la convertir en statut. Le refus **ne
  peut pas devenir `ok`**, ce qui est le critère de fin ;
- aucun statut nouveau n'a été inventé, conformément à la consigne.

## 4. Modification exacte effectuée

Un seul fichier de production touché : `src/inference/predictor.py`.

**(a) Ajout du garde-fou unique** — `Predicteur._refuser_features_fournies`,
statique, documentant le motif de la fermeture et la condition de réouverture.
Lève `NotImplementedError` si `features is not None`.

**(b) Branchement dans les deux entrées publiques**, en **première instruction**,
avant toute résolution de routage et avant tout chargement d'artefact :

```python
def predire(self, demande, features=None):
    self._refuser_features_fournies(features, "predire")
    entree = self.strategie_de(demande.produit)
    return self._servir(demande, entree, None)      # None en dur

def predire_lot(self, demandes, features=None):
    self._refuser_features_fournies(features, "predire_lot")
    ...
        resultats.append(self._servir(demande, entree, None))   # None en dur
```

Pour `predire_lot`, le refus précède la boucle : **aucun résultat partiel** n'est
produit.

**(c) Suppression du raccourci interne** — la méthode
`_aligner_features_fournies` a été supprimée, ainsi que la branche `else` de
`_servir_modele` qui l'appelait. Fermer seulement les entrées publiques aurait
laissé le contournement accessible à un appelant interne.

**(d) Garde-fou de défense en profondeur** — `_servir_modele` lève désormais
`ErreurPrediction` s'il reçoit un `features` non-`None`. Les entrées publiques
transmettent `None` en dur, donc cet état est inatteignable aujourd'hui ; le
contrôle existe pour qu'une évolution future qui rebrancherait un vecteur
échoue bruyamment au lieu de rouvrir P7-1 en silence.

**(e) Documentation** — docstrings de `predire`, `predire_lot` et
`_servir_modele` mises à jour : le paramètre est annoté `features : None`,
marqué INTERDIT, avec le motif et la clause `Raises: NotImplementedError`.

**Imports** — `aligner_sur_contrat` et `verifier_nan_features` devenus inutilisés
dans ce module ont été retirés de son import. Les fonctions elles-mêmes sont
**inchangées** dans `src/inference/features_inference.py` et restent exportées
par `src/inference/__init__.py` ; elles servent toujours le chemin nominal via
`construire_features`.

## 5. Comportement avant / après

| Appel | Avant | Après |
|---|---|---|
| `predire(d)` | prévision `ok` | **identique, au bit près** |
| `predire_lot([d1, d2])` | un résultat par demande, chacun le sien | **identique** |
| `predire(d, features=v)` | scoring sur `v`, statut `ok` ou `features_invalides` | `NotImplementedError` |
| `predire_lot([d1,d2], features=v)` (1 ligne) | **2 × la même valeur, statut `ok`** | `NotImplementedError` |
| `predire_lot([d1,d2], features=v)` (N lignes) | 2 × `donnees_invalides` | `NotImplementedError` |
| `_servir_modele(..., features=v)` | scoring hors garde-fous | `ErreurPrediction` |

Le chemin `features=None` n'a subi **aucune modification de logique** : la seule
différence est que `_servir_modele` reçoit désormais `None` littéral au lieu
d'une variable qui valait `None`, et que le `if features is None:` qui l'entourait
a été déplié (le corps de la branche est inchangé ligne pour ligne).

## 6. Tests ajoutés / modifiés

**Ajouté** : `tests/test_inference_p7_1_features_fermees.py` — 13 tests couvrant
les points A à G de la demande.

| Point | Test | Vérifie |
|---|---|---|
| A, G | `test_A_predire_features_none_rend_la_reference_scellee` | égalité **stricte** avec 10.705375321004464 |
| B, G | `test_B_predire_lot_features_none_rend_la_reference_scellee` | idem par lot **multi-produits** ; les deux prévisions sont **distinctes** |
| C | `test_C_predire_avec_features_est_refuse` | `predire(features=…)` lève |
| D | `test_D_predire_lot_avec_features_est_refuse` | `predire_lot(features=…)` lève |
| D | `test_D_bis_le_refus_precede_toute_demande` | aucun résultat partiel (contre-épreuve : produit inconnu en tête de lot) |
| C, D | `test_C_D_le_refus_ne_peut_pas_devenir_un_statut` | `NotImplementedError` n'est pas absorbable par `except PredictionError` |
| E | `test_E_aucun_vecteur_ne_peut_etre_attribue_a_un_autre_produit` | reproduction **littérale** du scénario de l'audit |
| E | `test_E_bis_le_raccourci_interne_a_disparu` | `_aligner_features_fournies` n'existe plus |
| E | `test_E_ter_la_branche_interne_refuse_aussi` | `_servir_modele` refuse un vecteur |
| F | `test_F_fraicheur_et_profondeur_ne_sont_pas_contournables` (×2) | historique en retard / trop court |
| F | `test_F_anti_fuite_n_est_pas_contournable` | grille contenant la cible |
| F | `test_F_masque_anomalies_reste_applique_sur_le_chemin_nominal` | masque actif sur la seule voie restante |

Les tests F ne se contentent pas de constater que l'appel lève — ils vérifient
**en plus** que le même historique fautif ressort en refus motivé sur le chemin
nominal. Sans cette contre-épreuve, ils seraient verts même si le garde-fou
était inactif sur la fixture.

**Modifié** : `tests/test_inference_scoring.py` — les tests 11
(`feature_manquante_refusee`) et 12 (`categorie_inconnue_refusee`) étaient les
**seuls appelants** de `features=` dans le dépôt. Ils vérifiaient qu'un vecteur
amputé ou portant une modalité inconnue ressortait en `features_invalides` —
propriété désormais garantie plus fortement, puisque **aucun** vecteur fourni
n'est accepté, conforme ou non.

Ils ont été fusionnés en `test_11_12_chemin_features_ferme`, qui conserve les
deux vecteurs d'origine et y ajoute un vecteur **conforme**, pour établir que le
refus porte sur le chemin et non sur la qualité du vecteur. Aucune couverture
n'est perdue : la construction et la vérification des vecteurs restent testées
par les tests de `features_inference` sur le chemin nominal.

## 7. Résultats des tests

```
tests/test_inference_p7_1_features_fermees.py     13 passed
suite inférence (-k inference)                   425 passed,   1 skipped
suite complète                    2 failed,     2009 passed,   2 skipped   (12 min 43 s)
```

Les **2 échecs** sont les deux échecs **préexistants** documentés au §12 — ni l'un
ni l'autre ne concerne l'inférence.

**Reproduction directe du scénario de l'audit**, hors pytest :

```
--- NOMINAL (features=None) ---
  versement propre     -> ok 10.705375321004464
  retrait              -> ok 89.16179896004564
  reference stricte OK: True
--- SCENARIO AUDIT (features=vecteur 1 ligne) ---
  REFUS NotImplementedError: predire_lot(features=...) est un chemin FERME ...
```

À comparer au relevé de l'audit, où `retrait` sortait à `10.705375321004464`.
Les deux produits reçoivent désormais chacun leur prévision, et la valeur de
`retrait` (89.16179896004564) est **exactement** la vérité unitaire citée par
l'audit.

## 8. Vérification de la référence nominale

```
versement propre @ 2026-05-01 10:15  ->  10.705375321004464
```

Vérifiée à **l'égalité stricte** (`==`, pas `pytest.approx`) par deux chemins
indépendants : `predire` et `predire_lot`. Le lot est **multi-produits**
(`versement propre` + `retrait`), c'est-à-dire la configuration exacte dans
laquelle l'audit observait l'attribution croisée ; le test asserte que la
prévision de `retrait` **diffère** de celle de `versement propre`.

Aucun instant utilisé n'atteint le split train/test du 2026-05-18 : **le test
final scellé reste fermé.**

## 9. Vérification des artefacts

```
models/final_15min.txt   0f464c8e45fc419b3cd621bff5ecdfeea2906590418929d03e9cc1f7262bced6
                         7 846 736 o — mtime 2026-08-11 10:44:01
models/final_heure.txt   a509187c18af12e3be8241670dd83558b6f40fb5381bbc0889be685f1a396716
                         2 099 312 o — mtime 2026-08-15 19:06:59
```

Les deux artefacts datent des 11 et 15 août, antérieurs à cette correction du
20 août : **byte-identiques, aucun réentraînement**. Cohérent par construction —
aucun script d'entraînement n'a été exécuté et la correction ne touche que la
couche de service.

`git status --porcelain src/features/` → **vide** : aucun fichier de features
modifié. Aucun seuil métier, aucune règle de Classe 2, aucun fichier de routage,
d'anomalies ou de calendrier n'a été touché.

## 10. Aucun appelant réel n'utilise `features=`

Recherche exhaustive sur tout le dépôt (`grep -rn "features="`, tous fichiers) :

| Occurrence | Nature |
|---|---|
| `docs/audit_p7.md:150` | texte de l'audit décrivant le défaut |
| `tests/test_inference_scoring.py:418, 443` | tests 11 et 12 — **traités au §6** |

Aucun autre appel dans le dépôt. En particulier : **aucun appelant de
production**, aucun script, aucun batch. Les occurrences de `features=` restantes
dans `src/models/*` (`cat_features=`, `categorical_features=`) sont des
paramètres de LightGBM/CatBoost/HistGB sans rapport avec ce chemin.

Le batch P6 utilise `features=None`, seul chemin sûr, et reste inchangé.

## 11. P8 peut commencer

Le chemin dangereux est fermé **avant** que P8 ne l'ouvre. C'était l'enjeu :
l'audit notait que le premier appelant à suivre la docstring aurait
typiquement été le batch vectorisé prévu pour P8.

Un futur batch vectorisé devra donc être construit sur le chemin nominal —
qui traverse routage, préparation, masque d'anomalies, fraîcheur, profondeur et
anti-fuite. S'il s'avère qu'une vectorisation réelle des features est nécessaire
pour la performance, elle constituera un **travail à part entière**, à concevoir
avec ses propres garde-fous, et non la réouverture de ce paramètre.

**Aucune décision scientifique ou métier n'a été requise par cette correction**,
conformément à l'analyse de risque de l'audit (« risque scientifique : nul »).

Les autres constats de l'audit P7 restent ouverts et **hors périmètre** de cette
correction :

- **P7-2** — adaptateur BD absent (périmètre non réalisé) ;
- **P7-3** — couverture calendaire expire le **2026-08-26**, soit dans **6 jours**.
  Non bloquant (Décision A) mais toute prévision au-delà portera un warning
  permanent. **Le référentiel doit être prolongé pour 2027** ;
- **P7-4** — anomalies non croisées avec le registre (0 orphelin, traitement P8 accepté) ;
- **P7-5** — divergence documentée de `instant` sur la branche règle (aucune action).

## 12. Régressions préexistantes

La suite complète rapporte **2 failed, 2009 passed, 2 skipped**. Les deux
échecs sont **exactement** les deux échecs préexistants attendus :

```
FAILED tests/test_evaluate_final.py::TestOuvertureDuTest::test_seul_module_de_modelisation_a_ouvrir_le_test
FAILED tests/test_modele.py::TestTestScelle::test_aucun_module_de_modelisation_n_ouvre_le_test

AssertionError: Ces modules ouvrent le jeu de test :
    {'src/models/evaluate_final_classe2.py': ['ligne 142']}
```

Ce sont les deux **gardiens du test scellé**. Ils signalent que
`evaluate_final_classe2.py:142` appelle `prep.charger_test(...,
je_confirme_evaluation_finale=True)` — l'ouverture assumée et journalisée de
l'évaluation finale de la Classe 2. Le constat est **antérieur** à cette
correction et **sans rapport** avec elle : il concerne un module de
modélisation que la correction ne touche pas, et le défaut P7-1 est dans la
couche de service.

Les deux fichiers consommant ce module (`test_evaluation_finale_classe2.py`,
41 tests, et `test_inference_regles.py`, 57 tests) passent intégralement.

**Aucune régression nouvelle.** Le périmètre inférence est à 425 tests verts
(+ 13 nouveaux), et aucun échec ne concerne un fichier touché par cette
correction.
