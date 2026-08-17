# Audit de gel final — Classe 2

**Date :** 2026-08-16 — **avant** l'ouverture du test.
**Module :** `src/models/audit_final_classe2.py`
**Tests :** `tests/test_audit_final_classe2.py` (30 tests)

Cet audit ne fait que **constater**. Il n'entraîne rien, n'ouvre pas le test, ne
modifie ni ne répare aucun artefact. Une anomalie détectée serait **remontée**,
jamais corrigée automatiquement : un audit de gel qui corrige ce qu'il trouve ne
prouve plus rien sur l'état dans lequel les stratégies ont été gelées.

---

## 1. Verdict

# ✅ **GO**

| Indicateur | Valeur |
|---|---:|
| Contrôles exécutés | **47** |
| Anomalies | **0** |
| Anomalies bloquantes | **0** |
| Tests d'audit | **30 / 30 passés** |

Le test final `2026-05-18 → 2026-07-27` peut être ouvert **une seule fois**, pour
l'évaluation finale.

---

## 2. Périmètre audité

| Produit | Stratégie gelée | Verdict développement | Gain développement | Plis |
|---|---|---|---:|---:|
| Virement reçu | règle paie mensuelle | 🟢 **A** | +84,94 % | 4/4 |
| Annulation Cash Express | MM7 | 🟡 **B** | +5,86 % | 2/4 |
| Retour Cash Express | MM56 **glissante** | 🟢 **A** | **+8,98 %** | 4/4 |

> Le gain de référence de Retour CE est **+8,98 %** — celui de la convention
> gelée. Le **+11,41 %** appartient à la convention constante, **écartée** ; il
> n'est plus publiable comme résultat de la stratégie finale.

---

## 3. Détail des contrôles

### 3.1 Stratégies (6 contrôles — tous OK)

| Check | Contrôle | Constat |
|---|---|---|
| STRAT-01 | Trois produits exactement | ✅ |
| STRAT-02 | Virement reçu → `regle_paie_mensuelle` | ✅ |
| STRAT-03 | Annulation CE → MM7, `FENETRE_MM = 7` | ✅ |
| STRAT-04 | Retour CE → MM56, `FENETRE_MM = 56` | ✅ |
| STRAT-05 | `MM56_CONVENTION_GELEE is mm56_glissante` | ✅ |
| STRAT-06 | Convention constante conservée mais non gelée | ✅ |

### 3.2 Définitions (8 contrôles — tous OK)

| Check | Contrôle | Constat |
|---|---|---|
| DEF-01 | MM7 : `serie.shift(1).rolling(fenetre, min_periods=fenetre).mean()` | ✅ |
| DEF-02 | MM56 glissante : formule identique | ✅ |
| DEF-03 | MM7 et MM56 partagent la même forme de définition | ✅ |
| DEF-04 | MM56(k=7) **bit à bit identique** à MM7 (recalcul sur 120 j) | ✅ |
| DEF-05 | Règle paie : médiane des **3** derniers événements | ✅ |
| DEF-06 | Règle paie : niveau courant calculé **hors** jours de paie | ✅ |
| DEF-07 | Règle paie : date dérivée du **seul calendrier** | ✅ |
| DEF-08 | Règle paie : report du vendredi → lundi ouvré suivant | ✅ |

Le `shift(1)` précède le `rolling` dans les deux moyennes mobiles ;
`min_periods` = taille de fenêtre, donc prévision **indéfinie** tant que la
fenêtre n'est pas complète — un jour inconnu reste `NaN` et n'est jamais
confondu avec un zéro.

### 3.3 Causalité — aucune utilisation du futur (3 contrôles — tous OK)

Injection de futur massive (**+10⁶** sur les 100 derniers jours d'une série
témoin de 200 jours) : **aucune prévision antérieure ne bouge**, pour les trois
règles.

| Règle | Prévisions antérieures modifiées |
|---|---:|
| règle paie | **0** |
| MM7 | **0** |
| MM56 glissante | **0** |

### 3.4 Protocole (6 contrôles — tous OK)

| Check | Contrôle | Valeur constatée |
|---|---|---|
| PROTO-01 | 4 plis officiels | 4 plis de 56 jours |
| PROTO-02 | Aucun pli ne franchit la frontière | dernier pli fin **2026-05-17** |
| PROTO-03 | Baseline de décision | `moyenne_mobile_4s` |
| PROTO-04 | Module de backtest commun | `validate_subgroup_B.backtester_produit` |
| PROTO-05 | Dénominateur MASE | naïf saisonnier période 7, sur le train du pli |
| PROTO-06 | Stratégie de découpage | `fenetre_extensible` |

**Aucune modification des plis.** Ils sont régénérés par `prep.generer_plis()`
depuis `config.yaml`, non recopiés.

### 3.5 Données et étanchéité du test (8 contrôles — tous OK)

| Check | Contrôle | Constat |
|---|---|---|
| DATA-01 | Date maximale du développement | **2026-05-17** |
| DATA-02 | Lignes ≥ 2026-05-18 dans le développement | **0** |
| DATA-03 | `date_debut_test` conforme à `config.yaml` | 2026-05-18 |
| DATA-04 ×2 | Modules de stratégie n'appellent pas `charger_test` | ✅ (AST) |
| DATA-05 ×3 | Aucun résultat de test préexistant | **absents** |

Le contrôle `charger_test` porte sur l'**arbre syntaxique**, pas sur une
recherche de chaîne : les docstrings *mentionnent* la fonction pour expliquer
pourquoi elle n'est pas utilisée. Une recherche textuelle serait un faux positif
garanti.

### 3.6 Cohérence des chiffres publiés (5 contrôles — tous OK)

| Check | Contrôle | Constat |
|---|---|---|
| CHIF-01 | `reports/harmonisation_classe2.md` existe | ✅ |
| CHIF-02 | Gain gelé de Retour CE = **+8,98 %** | ✅ |
| CHIF-03 | +11,41 % déclaré comme convention **écartée** | ✅ |
| CHIF-04 | Verdicts **A / B / A** | ✅ |
| CHIF-05 | GO de l'harmonisation prononcé, test déclaré scellé | ✅ |

### 3.7 Intégrité (11 contrôles — tous OK)

Tous les fichiers suivis sont présents. État Git : branche `experimentation`,
HEAD `6a8e22f`.

---

## 4. Condensats SHA-256 — **avant** ouverture du test

À recomparer après l'évaluation finale. Toute divergence sur un fichier de
stratégie signifierait qu'une règle a été touchée pendant l'évaluation.

| Fichier | SHA-256 |
|---|---|
| `src/models/validate_subgroup_B.py` | `cd531a6be0e20440692d7b9355dc0b7178f075c223b2d43c6febfb5e6dc2fdb5` |
| `src/models/validate_retour_cash_express.py` | `ba9a13933f72b60b037f13583762d8c1a137a4cfb40beaaf90ee293892591d17` |
| `src/models/baseline.py` | `cefb22b3a7ea7731869bed4b3b645d4db3235cb2f9baa914015641588c68e427` |
| `src/evaluation/metrics.py` | `b4dc9b2d4dce93abd766dcbc6766c23a003c7381d9124f3b5c09d62ffba66152` |
| `src/models/data_preparation.py` | `5a6b164d5ca2fa94267e3552d5785713801b533db660b67e9abcdf1d30705325` |
| `reports/harmonisation_classe2.md` | `509d6c3d5e14254a459108adf3b4e199247579f68ee105e3ea298db223c5f187` |
| `reports/validation_sous_groupe_B.md` | `dcd5ccdea1ac4a36d9ebbf7a7cbce4f3c6c451cb25867af2bb67345aec8f7da5` |
| `reports/validation_retour_cash_express.md` | `31bb88c649b9b6ab6c3dd6245abc9c347c6e4962cc535c10ba1a2df5cf8e081d` |
| `notebooks/15_synthese_classe2.ipynb` | `ae5276d2214318aad9395841c80ba3a0c9a3ddb8850bc83e7289fb0fbf4e97dd` |
| `tests/test_harmonisation_classe2.py` | `3283fef225868cbf3b460f44b0b2a82018171c11f31918413be6dca346c93159` |

---

## 5. Critères de GO

| Critère demandé | État | Preuve |
|---|---|---|
| Stratégies intactes | ✅ | §3.1 — 6 contrôles |
| Définitions intactes | ✅ | §3.2 — 8 contrôles, `shift(1)` et `min_periods` vérifiés |
| Protocole intact | ✅ | §3.4 — 6 contrôles |
| Folds intacts | ✅ | PROTO-01/02, régénérés depuis la config |
| Test intact | ✅ | §3.5 — date max 2026-05-17 |
| Aucun accès au test | ✅ | DATA-04 (AST), DATA-05 (aucun artefact) |
| Aucune optimisation depuis le gel | ✅ | aucun ML, Optuna, feature ou balayage |
| Conventions cohérentes | ✅ | STRAT-05, DEF-04, CHIF-02/03 |

---

## 6. Réserves — n'empêchant pas le GO

Reprises de `harmonisation_classe2.md` §15. Elles doivent **accompagner la
lecture** des résultats du test, non retarder son ouverture.

1. **Annulation CE reste en verdict B.** Sa performance au test se lit comme
   celle d'une stratégie *adéquate*, non *démontrée supérieure*. Un bon résultat
   ne réécrit pas rétroactivement le verdict de développement.
2. **La convention du vendredi (Virement reçu) est probabiliste (6/9).** Si le
   test contient une fin de mois un vendredi, il constitue un test **réel** de
   cette convention — ce que les plis de développement ne contenaient pas.
3. **Le nombre 56 n'est pas un optimum démontré** : plateau plat de 14 à
   168 jours. MM56 est robuste, pas optimale. Aucun balayage n'est relancé.

---

## 7. Décision

> ## ✅ **GO — ouverture du test autorisée**
>
> Motif journalisé :
> `"EVALUATION FINALE CLASSE 2 — ouverture unique apres gel"`
>
> Période : **2026-05-18 → 2026-07-27**
>
> Une seule ouverture. Aucune stratégie ne sera modifiée après.
