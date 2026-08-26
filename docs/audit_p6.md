# Audit P6 — Validation End-to-End

**Date** : 2026-08-19
**Périmètre** : système d'inférence complet (`src/inference/`, `src/data/anomalies.py`, `src/models/routage.py`)
**Nature** : audit en conditions réalistes, sur données réelles. Aucun réentraînement, aucune modification d'artefact, aucune modification de feature scientifique.
**Instant de référence des tests automatisés** : 2026-05-04, antérieur au test scellé du 2026-05-18.

> **Verdict en une ligne** : la chaîne fonctionne de bout en bout et sert des prévisions correctes sur les 46 produits, mais **un contrôle de fraîcheur existant n'est pas branché** dans `predictor.py` — un historique périmé est servi en statut `ok`, sans message. Classé 🔴 BLOQUANT. Aucune correction n'a été appliquée.

---

## 1. Architecture réelle

Chemin effectivement parcouru par une prévision ML, reconstruit par lecture du code puis vérifié par exécution.

| # | Étape | Fonction appelée | Entrée | Sortie | Validation effectuée | Erreur possible | Statut retourné |
|---|-------|------------------|--------|--------|----------------------|-----------------|-----------------|
| 1 | Contrat de demande | `DemandePrevision.__post_init__` | produit, instant, horizon | objet gelé | produit non vide, `Timestamp` non NaT, **horizon == 1** | `ValueError`, `TypeError` | exception (pas de statut) |
| 2 | Routage | `router` → `charger_registre` | libellé produit | `EntreeRoutage` | 46 produits, stratégie ∈ ensemble fermé, cohérence classe/statut/modèle | `ProduitInconnu`, `RegistreInvalide` | `produit_inconnu` (en lot) |
| 3 | Dispatch | `Predicteur._servir` | `EntreeRoutage` | branche | table `BRANCHES_PAR_STRATEGIE` exhaustive | `ErreurPrediction` si divergence registre/branches | `hors_perimetre` si Classe 3 |
| 4 | Chargement artefact | `modele_pour` → `charger_modele` | code stratégie | `ModeleCharge` | métadonnées ↔ artefact ↔ registre (nb produits routés vs entraînés) | `ArtefactInvalide` | exception (jamais un statut) |
| 5 | Historique | `grille_preparee` → `preparer_historique` → `construire_historique` | table agrégée P5-A | grille complétée | grille temporelle complète, tri, contrat de colonnes | `DonneesInvalides` | `donnees_invalides` |
| 6 | Masque anomalies | `appliquer_masque_anomalies` | grille + référentiel | grille avec `pd.NA` | invariants : aucune ligne perdue, aucun NA ressuscité | `DonneesInvalides` | `donnees_invalides` |
| 7 | Contrôles fraîcheur/profondeur | `_controler_fraicheur`, `_profondeur_observable` | grille masquée | `RapportPreparation` | **CONSTATE seulement** — ne lève pas | — | ⚠️ **rapport ignoré par le predictor** |
| 8 | Garde anti-fuite (service) | `Predicteur._verifier_anti_fuite` | grille, produit, instant | — | aucun créneau ≥ `t` | `DonneesInvalides` | `donnees_invalides` |
| 9 | Features | `construire_features` | grille, produit, instant, modèle, config | vecteur 1 ligne | maille ↔ modèle, profondeur ≥ 28 j, ligne future à `pd.NA`, cible restée inconnue | `HistoriqueInsuffisant`, `DonneesInvalides` | `historique_insuffisant` |
| 10 | Garde anti-fuite (features) | `_assembler` | grille du produit | historique + ligne future | doublon volontaire du n° 8 | `DonneesInvalides` | `donnees_invalides` |
| 11 | Couverture calendaire | `controler_couverture_calendaire` | instant, référentiel | `(couvert, message)` | **constat, pas refus** (Décision A) | — | `ok` + message d'avertissement |
| 12 | Alignement | `aligner_sur_contrat` | vecteur brut | vecteur ordonné | noms, ordre, dtypes, **modalités issues de l'artefact** | `FeaturesInvalides` | `features_invalides` |
| 13 | Contrôle NaN | `verifier_nan_features` | vecteur aligné | liste NaN légitimes | NaN de conception tolérés, tout autre refusé | `FeaturesInvalides` | `features_invalides` |
| 14 | Scoring | `_scorer` → `Booster.predict` | vecteur | réel | taille 1, fini, **≥ 0** (aucun écrêtage) | `ErreurPrediction` | exception |
| 15 | Résultat | `ResultatPrevision.__post_init__` | valeur + état | objet gelé | **invariant valeur ⇔ `ok`**, message obligatoire si non-`ok` | `ValueError` | — |

**Chemin Classe 2** : étapes 1 → 3, puis `_servir_regle` → `date_visee` (instant à minuit exigé) → `serie_journaliere` → `regle.prevoir_date`. Aucun artefact LightGBM n'est touché. Un NaN de règle devient `historique_insuffisant`, jamais `0.0`.

**Point d'architecture relevé** : `exiger_historique_servable` (`preparation.py:388`) est la fonction qui transforme le constat en verdict. Elle est exportée, testée (9 appels dans `test_inference_preparation.py`) — et **n'est appelée par aucun module de production**. Voir §11, problème P6-01.

---

## 2. Scénarios testés

Tous exécutés sur les données réelles (`data/processed/panel_15min.parquet`, 2 530 368 lignes, 46 produits, 2025-01-01 → 2026-07-27), agrégées au format du contrat P5-A. Aucun résultat fabriqué.

| Cas | Scénario | Résultat |
|-----|----------|----------|
| A | Nominal 15 min | ✅ conforme |
| B | Nominal horaire | ✅ conforme |
| C | Classe 2 (3 règles) | ✅ conforme (1 dépendance d'injection, cf. §3) |
| D | Classe 3 | ✅ conforme |
| E | Produit inconnu | ✅ conforme |
| F | Historique < 28 jours | ✅ conforme |
| G | Historique en retard | 🔴 **NON CONFORME** |
| H | Fuite temporelle | ✅ conforme |
| I | Horizon | ✅ conforme |
| J | Calendrier hors couverture | ✅ conforme (Décision A) |
| K | Anomalies 15 min | ✅ conforme |
| L | Anomalies horaire | ✅ conforme |

---

## 3. Résultats end-to-end

Batch complet des 46 produits du registre, un seul appel `predire_lot`, 25,4 s.
Instants : 15 min → `2026-07-27 10:15` ; heure → `2026-07-27 10:00` ; jour → `2026-07-26`.

**Synthèse** : `ok` = 20 · `hors_perimetre` = 25 · `donnees_invalides` = 1

| produit | maille | horizon | stratégie | statut | prédiction | message |
|---------|--------|---------|-----------|--------|-----------:|---------|
| CMI TO WALLET | 15min | 1 | lgbm_15min | ok | 0,8350 | — |
| Micro Paiement - Paiement commerçant Émission | 15min | 1 | lgbm_15min | ok | 0,0070 | — |
| Micro Paiement - Paiement commerçant Réception | 15min | 1 | lgbm_15min | ok | 0,0070 | — |
| Paiment facture | 15min | 1 | lgbm_15min | ok | 4,3715 | — |
| emission cash express | 15min | 1 | lgbm_15min | ok | 0,7066 | — |
| mobile to mobile Réception Confrère | 15min | 1 | lgbm_15min | ok | 1,1126 | — |
| mobile to mobile emission | 15min | 1 | lgbm_15min | ok | 21,6222 | — |
| mobile to mobile emission Confrère | 15min | 1 | lgbm_15min | ok | 0,9631 | — |
| mobile to mobile réception | 15min | 1 | lgbm_15min | ok | 21,6265 | — |
| payement binga | 15min | 1 | lgbm_15min | ok | 3,3755 | — |
| retrait | 15min | 1 | lgbm_15min | ok | 30,5598 | — |
| versement propre | 15min | 1 | lgbm_15min | ok | 25,9782 | — |
| versement tiers | 15min | 1 | lgbm_15min | ok | 1,6093 | — |
| Alimentation carte Floussy Propre | heure | 1 | lgbm_heure | ok | 1,5188 | — |
| Virement émis vers AWB | heure | 1 | lgbm_heure | ok | 0,9591 | — |
| Virement émis vers un confrère | heure | 1 | lgbm_heure | ok | 0,6763 | — |
| distribution cash express | heure | 1 | lgbm_heure | ok | 0,4199 | — |
| resiliation | heure | 1 | lgbm_heure | ok | 1,2523 | — |
| Annulation cash express | jour | 1 | mm7 | ok | 1,0000 | — |
| Retour Cash Express | jour | 1 | mm56 | ok | 0,6607 | — |
| Virement reçu | jour | 1 | regle_paie | donnees_invalides | — | référentiel des fériés obligatoire |
| *(25 produits Classe 3)* | — | 1 | aucune | hors_perimetre | — | motif de reclassement |

**Contrôles du contrat, tous vérifiés sur ce lot** :

- `prediction` numérique et finie : ✅ 20/20
- `prediction >= 0` : ✅ 20/20 (aucun écrêtage n'est appliqué ; la contrainte vient du lien exponentiel de l'objectif Poisson)
- invariant valeur ⇔ statut `ok` : ✅ 46/46
- message présent pour tout statut non-`ok` : ✅ 26/26
- aucune valeur de remplacement fabriquée : ✅

**Sur `Virement reçu`** : ce n'est pas un défaut du code. `regle_paie` exige le référentiel des fériés chômés (calcul des jours ouvrés) ; il n'était pas injecté dans ce batch. Le refus est explicite et motivé — comportement correct. C'est une **dépendance d'injection à documenter pour le batch de production** (🟡, cf. §11).

---

## 4. Vérification du routage

Distribution du registre : `aucune` 25 · `lgbm_15min` 13 · `lgbm_heure` 5 · `mm7` 1 · `mm56` 1 · `regle_paie` 1 = **46** ✅

| Contrôle | Résultat |
|----------|----------|
| Produit 15 min → `final_15min.txt`, maille `15min` | ✅ 13/13 |
| Produit horaire → `final_heure.txt`, maille `heure` | ✅ 5/5 |
| Un produit 15 min ne charge jamais l'artefact horaire | ✅ |
| Un produit horaire ne charge jamais l'artefact 15 min | ✅ |
| Produit Classe 2 → `modele_du_produit()` = `None`, aucun fichier lu | ✅ 3/3 |
| Produit Classe 3 → aucune valeur, `prediction=None` | ✅ 25/25 |
| Après un batch de Classe 2/3 seule, `modeles_charges()` reste vide | ✅ |
| Aucune liste de produits en dur dans `predictor.py` | ✅ vérifié par lecture : le module ne cite aucun libellé, tout vient du registre et de `MODELES_ATTENDUS` |

**Contrôle de cohérence registre ↔ artefact** : en injectant un produit fictif routé vers `lgbm_15min`, `charger_modele` refuse au chargement — *« le registre route 14 produits vers cette stratégie, les métadonnées en déclarent 13 »*. La dérive registre/artefact est donc détectée **avant** tout scoring. 🟢

---

## 5. Anti-leakage

Contre-épreuve comportementale exigée par §5, exécutée sur `CMI TO WALLET` à `2026-07-27 10:15` avec l'historique réel.

| # | Manipulation | Attendu | Observé | Verdict |
|---|--------------|---------|---------|---------|
| 1 | Prédiction normale | valeur servie | `ok`, **0,834967** | ✅ |
| 2-3 | Grille contenant l'observation à `t` | refus **ou** prédiction inchangée | `donnees_invalides` — *« contient 1 créneau à 10:15 ou au-delà »* | ✅ refus |
| 4-5 | Grille contenant `t+1` | ne peut pas influencer | `donnees_invalides` — *« 2 créneaux »* | ✅ refus |
| 6-7 | Observation à `t-1` modifiée (0 → 999) | la prédiction **peut** changer | `ok`, **561,229734** | ✅ change |

**Démonstration** : `features(t)` est fonction du passé strict. Les deux gardes (couche service `_verifier_anti_fuite` + couche features `_assembler`) sont redondantes **par conception**, et la redondance a servi : elle a intercepté une erreur réelle de troncature commise pendant cet audit (scénario B, première exécution).

Le point 6-7 est indispensable : sans lui, un prédicteur qui ignorerait tout l'historique passerait les points 2-5. L'écart 0,83 → 561 prouve que la chaîne lit réellement le passé immédiat.

---

## 6. Anomalies

Référentiel : 58 entrées (54 `provisoire`, 4 `confirme`).

| Maille | Politique appliquée | Entrées actives | Créneaux masqués | Conforme |
|--------|--------------------|----------------:|-----------------:|----------|
| 15 min | `{confirme, provisoire}` | 58 | **10 683** | ✅ |
| heure | `∅` (aucun masque) | 0 | **0** | ✅ |

- **K** — le masque est posé **avant** le calcul des features : la grille rendue par `preparer_historique` porte déjà 10 683 `pd.NA` sur la cible, et `construire_features` la consomme telle quelle. L'ordre complétion → masque → contrôles est respecté ; masquer avant complétion ferait écraser les `NA` par le `fillna(0)`.
- **L** — aucun masque à la maille horaire, y compris pour les 4 entrées `confirme`. Conforme à la politique gelée : `final_heure` a appris sur ces créneaux.
- Le chiffre de 10 683 correspond au volume masqué à l'entraînement, ce qui confirme l'alignement inférence/entraînement.
- Aucune détection automatique : une valeur n'est masquée que si le référentiel la couvre. ✅

---

## 7. Calendrier

Fin de couverture prudente du référentiel : **2026-08-26** (dernière date connue de *toutes* les origines).

| Date testée | Couvert | Statut | Prédiction | Message |
|-------------|---------|--------|-----------|---------|
| 2026-07-27 | oui | `ok` | 0,8350 | — |
| 2026-09-15 | non | **`ok`** | 0,8613 | `AVERTISSEMENT couverture calendaire : …` |
| 2026-12-31 | non | — | — | avertissement |
| 2027-06-01 / 2028-01-01 | non | — | — | avertissement |

**Décision A vérifiée end-to-end** : hors couverture → WARNING **et prévision quand même**, jamais un refus. L'avertissement est journalisé *et* remonté dans le champ `message` du résultat, donc il survit au journal et atteint la table de prévisions. Le statut reste `ok`, préservant l'invariant valeur ⇔ `ok`.

⚠️ **Observation d'exploitation** : la couverture expire le **2026-08-26, soit 7 jours après cet audit**. Passé cette date, *toutes* les prévisions porteront l'avertissement. Ce n'est pas un défaut de code — c'est une échéance de mise à jour du référentiel. 🟠 (§11, P6-02)

---

## 8. Artefacts

SHA-256 relevés **avant** tout test et **après** l'ensemble des scénarios :

| Fichier | SHA-256 | Avant = Après |
|---------|---------|---------------|
| `models/final_15min.txt` | `0f464c8e45fc419b…62bced6` | ✅ |
| `models/final_heure.txt` | `a509187c18af12e3…f1a396716` | ✅ |
| `models/final_15min_metadonnees.json` | `15dbec39655f0d7f…2a86d4fd83` | ✅ |
| `models/final_heure_metadonnees.json` | `fcb5ebb2ef8008e6…6e91eee857a` | ✅ |
| `config/config.yaml` | `575aa1855f86ca57…31101915` | ✅ |
| `config/routage_produits.yaml` | `82aea52e13472a6a…232ad542f1` | ✅ |
| `data/referentiel/anomalies.csv` | `4272dbab47234fa2…2e92c7c2431599d` | ✅ |

| Contrôle | 15 min | heure |
|----------|--------|-------|
| Fichier réellement chargé | `final_15min.txt` | `final_heure.txt` |
| Maille déclarée | `15min` | `heure` |
| Nombre de features | **47** | **43** |
| Ordre des features | conforme aux métadonnées | conforme |
| Catégories | figées sur l'artefact, jamais sur le lot | idem |
| Modalité inconnue | refusée (`FeaturesInvalides`) | — |
| Colonne manquante | refusée (`FeaturesInvalides`) | — |

**Confirmation : P6 n'a modifié aucun artefact.** Les 47 et 43 features correspondent aux contrats P5 (mémoire projet : modèle C = 43 features).

---

## 9. Performance

Mesures indicatives (poste de développement, tables injectées en mémoire).

| Étape | Durée |
|-------|-------|
| Construction des tables agrégées (2,53 M lignes) | 0,5 s |
| Chargement artefact 15 min | **0,05 s** |
| Préparation historique + features + scoring (1ʳᵉ prédiction) | 14,8 s |
| 2ᵉ prédiction, même instant (caches chauds) | **1,23 s** |
| Autre produit, même instant | 1,18 s |
| Batch complet 46 produits | 25,4 s |

**Cache LightGBM : fonctionnel.** ✅

- `modele_pour()` rend le **même objet** (identité `is` vérifiée) entre deux appels ;
- après un batch complet, `modeles_charges()` ne contient que les stratégies réellement utilisées ;
- deux prédictions identiques rendent exactement la même valeur (déterminisme) ;
- un prédicteur qui ne sert que Classe 2/3 ne lit **aucun** fichier (chargement paresseux vérifié).

Le coût dominant est la **préparation de la grille** (~13,6 s au premier appel), non le scoring. Le cache `_grilles` indexé par `(maille, instant)` l'amortit sur tout le batch — d'où 25,4 s pour 46 produits au lieu de ~46 × 14 s. Conformément à la consigne, **aucune optimisation n'a été tentée**.

---

## 10. Cas limites

| Cas | Comportement attendu | Comportement observé | Problème | Criticité |
|-----|---------------------|---------------------|----------|-----------|
| Historique exactement 28 j | refus (seuil strict) | `historique_insuffisant` (27,44 j mesurés) | non — la mesure part du 1ᵉʳ créneau réel | 🟢 |
| Historique 29 j | servi | `ok`, 0,8350 | non | 🟢 |
| Historique 27 j / 20 j / 5 j | refus | `historique_insuffisant` | non | 🟢 |
| Produit sparse | servi sans valeur aberrante | `ok`, 0,0070 (Micro Paiement) | non | 🟢 |
| Produit proche naissance | — | tous les produits ML démarrent au 2025-01-01 : **cas non testable** sur ces données | non | 🟢 |
| Changement d'heure (21/22/23 mars 2026) | servi, pas de rupture | `ok` : 0,947 / 0,875 / 0,786 | non | 🟢 |
| Période avec anomalie | masquage avant features | 10 683 créneaux `pd.NA` | non | 🟢 |
| Fin de couverture religieuse | WARNING + prévision | conforme Décision A | échéance 2026-08-26 | 🟠 |
| Feature NaN **légitime** | tolérée et tracée | 5 NaN attendus (`jour_de_ramadan`, `part_de_ramadan`, `distance_aid_fitr`, `distance_aid_adha`, `jours_depuis_bascule`) | non | 🟢 |
| Feature NaN **anormale** | refus | `FeaturesInvalides` sur `lag_1` forcé à NaN | non | 🟢 |
| Catégorie inconnue | refus | `FeaturesInvalides` (modalité) **et** `ArtefactInvalide` (registre) | non | 🟢 |
| **Historique en retard** | **refus ou avertissement** | **`ok` silencieux** | **oui** | 🔴 |

---

## 11. Problèmes détectés

### 🔴 P6-01 — BLOQUANT — Le contrôle de fraîcheur n'est pas branché dans `predictor.py`

**Constat.** Un historique arbitrairement périmé produit une prévision de statut `ok`, sans message :

| Retard de l'historique | Statut | Message |
|---|---|---|
| 1 créneau (15 min) | `ok` | aucun |
| 4 créneaux (1 h) | `ok` | aucun |
| 96 créneaux (1 jour) | `ok` | aucun |
| 288 créneaux (3 jours) | `ok` | aucun |

**Impact mesuré** (instant 2026-05-04 10:15, écart vs. historique à jour) :

| Produit | Retard | Prédiction | Écart |
|---|---|---|---|
| `retrait` | — | 731,48 | référence |
| `retrait` | **1 jour** | **23,31** | **−96,8 %** |
| `retrait` | 7 jours | 85,56 | −88,3 % |
| `versement propre` | 1 jour | 16,22 | −36,2 % |

Une prévision fausse de deux ordres de grandeur est servie **avec le même statut `ok` et le même silence** qu'une prévision correcte. Rien, dans le `ResultatPrevision`, ne permet à l'aval de les distinguer.

**Cause racine — la détection fonctionne, seul le branchement manque.** Ce n'est pas un défaut de conception :

1. `preparer_historique` **mesure correctement** le retard : `retard_creneaux = 288` pour un historique à −3 jours ;
2. elle **produit 92 avertissements** explicites dans `RapportPreparation.avertissements` ;
3. `exiger_historique_servable` **refuserait** correctement : `DonneesInvalides: 'CMI TO WALLET' : 288 créneau(x) de retard sur l'attendu` ;
4. mais `Predicteur.grille_preparee` (`predictor.py:551-556`) **jette le rapport** :
   ```python
   grille, _ = preparer_historique(...)   # le rapport est ignoré
   ```
   et `exiger_historique_servable` n'est appelée **par aucun module de production** (uniquement par `test_inference_preparation.py`).

Le contrôle de profondeur, lui, passe — mais parce que `construire_features` en applique un **second, indépendant**, mesuré comme *étendue* (`instant - première observation`), et non comme profondeur *observable* après masquage. C'est pourquoi F réussit et G échoue : la profondeur est couverte par accident, la fraîcheur ne l'est pas du tout.

**Conséquence de second ordre** : la profondeur **observable** (`_profondeur_observable`, qui déduit les `NA` du masque) n'est jamais opposée à une demande. Un produit dont la fenêtre est majoritairement masquée peut donc passer le seuil de 28 jours sur la seule étendue.

**Correction proposée** (⚠️ **non appliquée** — soumise à votre validation) :

Faire remonter le rapport dans `grille_preparee`, puis appeler `exiger_historique_servable` dans `_servir_modele`, à l'intérieur du `try` existant — les exceptions `DonneesInvalides` / `HistoriqueInsuffisant` y sont **déjà** converties en statuts `donnees_invalides` / `historique_insuffisant`. L'ossature d'accueil existe donc ; il ne manque que l'appel.

Deux points appellent **votre décision métier**, car ils ne sont pas techniques :

1. **Tolérance de retard.** La politique actuelle est ZÉRO créneau. En exploitation réelle, un batch lancé à 10:16 pour prévoir 10:15 pourrait trouver l'ingestion du créneau 10:00 incomplète et **tout refuser**. Faut-il une tolérance (ex. 1 créneau), ou le refus strict est-il le comportement voulu ?
2. **Refus ou avertissement ?** Un retard doit-il produire `donnees_invalides` (aucune prévision) ou un `ok` accompagné d'un message, sur le modèle de la Décision A pour le calendrier ? Le premier est plus sûr ; le second préserve la continuité de service. **Ma recommandation : refus strict**, car l'impact mesuré (−96,8 %) rend la valeur inexploitable — mais la disponibilité du tableau de bord est un arbitrage qui vous revient.

Tant que ce point n'est pas tranché, **je n'ai appliqué aucune correction**.

---

### 🟠 P6-02 — IMPORTANT — Couverture calendaire expirant le 2026-08-26

Sept jours après cet audit, toute prévision portera l'avertissement de couverture. Le comportement du code est correct (Décision A) ; c'est le **référentiel** qui doit être prolongé. À traiter avant mise en production, sous peine d'un avertissement permanent qui, à force d'être universel, cessera d'être lu.

---

### 🟡 P6-03 — MINEUR — Dépendances d'injection non documentées pour le batch

`regle_paie` exige `feries=` et les trois règles exigent `historique=`. Leur absence produit un refus explicite et motivé (comportement correct), mais rien ne documente au niveau du batch la liste des injections nécessaires pour servir les 46 produits. À formaliser lors de la construction du batch de production.

---

### 🟢 P6-04 — INFORMATION — Redondance anti-fuite : utile en pratique

Le doublon `_verifier_anti_fuite` / `_assembler` a intercepté une erreur réelle de troncature commise pendant cet audit (grille horaire contenant le créneau cible). La redondance documentée comme volontaire s'est révélée productive. Aucune action.

---

### 🟢 P6-05 — INFORMATION — Cas « produit proche de sa naissance » non testable

Tous les produits ML ont des données dès le 2025-01-01 dans le panel. Le cas ne peut pas être éprouvé sur ces données. Non couvert, faute de matière — signalé pour éviter de croire la propriété vérifiée.

---

## 12. Tests

Un seul fichier ajouté : **`tests/test_inference_e2e_p6.py`** (8 tests), verrouillant les trois propriétés qui ne sont vraies qu'à l'échelle de la chaîne entière et qu'aucun test unitaire existant ne couvre : anti-fuite comportemental, invariants du lot complet, étanchéité du routage. Aucun test existant n'a été modifié ; aucun test scellé n'a été touché ; aucun instant utilisé n'atteint le test scellé du 2026-05-18.

| Mesure | Valeur |
|--------|--------|
| Nouveaux tests | **8** |
| Nouveaux tests passés | **8** |
| Échecs | **0** |
| Suite complète inférence + anomalies | **445 passés, 0 échec** (437 préexistants + 8) |

Aucun échec, donc aucune origine d'échec à analyser.

> Note : les 8 tests P6 **ne couvrent pas** le défaut P6-01 — ce serait figer un comportement que je considère défectueux. Le test de non-régression correspondant devra être écrit **avec** la correction, une fois la politique de fraîcheur tranchée.

---

## 13. Recommandations

**Avant toute production**

1. Trancher la politique de fraîcheur (P6-01) : tolérance et refus-vs-avertissement, puis brancher `exiger_historique_servable`, avec test de non-régression.
2. Opposer la profondeur **observable** (masque déduit) et non la seule étendue.
3. Prolonger le référentiel calendaire au-delà du 2026-08-26 (P6-02).

**Pour le batch de production (P7)**

4. Documenter les injections requises (`feries`, `historique`, `tables_agregees`) et appeler `precharger_modeles()` en tête de batch, pour qu'un artefact défaillant échoue avant la première ligne écrite.
5. Journaliser `RapportPreparation.avertissements` : 92 avertissements pertinents sont aujourd'hui produits puis perdus.
6. Persister le champ `message` dans la table de prévisions — c'est le seul porteur de l'avertissement calendaire.

**Ne pas faire**

7. Ne pas optimiser la préparation de grille tant que le batch réel n'a pas fixé le besoin : le cache `(maille, instant)` suffit au volume actuel.
8. Ne pas ajouter d'écrêtage sur la sortie du modèle : l'absence est un choix P5-G motivé, et la contrainte de positivité est structurelle.

---

## 14. Verdict

**1. Le chemin complet fonctionne-t-il réellement ?**
**Oui.** Les 15 étapes s'enchaînent sur données réelles. 20 produits servis, 25 hors périmètre, 1 refus motivé, sur les 46 du registre. Tous les invariants du contrat tiennent.

**2. Peut-on appeler `predictor.py` sur une donnée réelle et obtenir une prévision fiable techniquement ?**
**Oui, à une condition** : que la fraîcheur de l'historique soit garantie **par l'appelant**. Le prédicteur ne la vérifie pas. Sur un historique à jour, la prévision est techniquement fiable, l'anti-fuite est démontré et l'alignement sur l'artefact est strict. Sur un historique périmé, il rend un nombre faux avec le statut `ok`.

**3. Y a-t-il un problème BLOQUANT ?**
**Oui, un seul : P6-01.** Le contrôle de fraîcheur existe, mesure correctement, refuserait correctement — mais n'est pas appelé. Impact mesuré jusqu'à **−96,8 %**, servi silencieusement en `ok`. Conformément à la consigne, **je me suis arrêté et n'ai appliqué aucune correction**.

**4. Y a-t-il un problème IMPORTANT avant production ?**
**Oui : P6-02**, l'expiration de la couverture calendaire le 2026-08-26, dans 7 jours.

**5. Quelles décisions métier restent nécessaires ?**
- Tolérance de retard d'ingestion : zéro créneau, ou marge opérationnelle ?
- Retard ⇒ refus, ou prévision avec avertissement (modèle Décision A) ?
- Échéance et responsabilité de la prolongation du référentiel calendaire.
- (Rappel, hors P6) `Virement reçu` : la convention du vendredi de `regle_paie` reste contredite par l'évaluation finale de Classe 2.

**6. Peut-on passer à l'étape suivante ?**
**Pas encore.** P6-01 doit être tranché puis corrigé avant P7. Le défaut est **circonscrit et peu coûteux** — un appel à brancher, dans une ossature qui l'accueille déjà, avec la fonction de refus écrite et testée. Tout le reste de la chaîne est validé.

Conformément à la consigne, **P7 n'est pas commencé**.
