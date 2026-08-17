# Validation du sous-groupe B — CLASSE 1

**Stage PFA Wafacash Maroc — prévision de l'activité MyWafacash multi-produits**

> Synthèse du notebook [`notebooks/17_etude_sous_groupe_B_classe1.ipynb`](../notebooks/17_etude_sous_groupe_B_classe1.ipynb)
> (62 cellules, exécuté de bout en bout, 0 cellule en erreur).
>
> **Le jeu de test n'a pas été ouvert.** La fonction d'ouverture du test scellé
> n'est importée nulle part dans le module de validation, et un test le vérifie
> sur son source. Un garde-fou exécuté dans le notebook confirme que la dernière
> date utilisée (2026-05-17) précède strictement la frontière du test
> (2026-05-18).
>
> **Aucun modèle ML n'a été entraîné, aucune variable créée, aucun Optuna lancé,
> aucun balayage de paramètre effectué.** `config/config.yaml`, les plis
> officiels, les données et le code des sous-groupes A et C sont inchangés.

---

## ⚠️ 0. Avertissement de nomenclature — à lire avant tout le reste

Le dépôt contient **deux acceptions** de l'expression « sous-groupe B ». C'est la
première chose que cette étude devait trancher, et elle n'est pas tranchée
silencieusement.

| Source | Statut | « Sous-groupe B » y désigne |
|---|---|---|
| `reports/validation_sous_groupe_B.md`, `src/models/validate_subgroup_B.py`, `tests/test_subgroup_B.py` | terminologie **périmée** | `Virement reçu`, `Annulation cash express` |
| **`reports/selection_modeles_finaux.md` §8 — tableau d'architecture** | **courante — SOURCE DE VÉRITÉ** | **`Paiement Commerçant emission`, `Paiement commerçant réception`** |

**Les produits `Virement reçu`, `Annulation cash express` et `Retour Cash Express`
relèvent de la CLASSE 2.** Leurs règles sont gelées
(`reports/harmonisation_classe2.md`) et leur test est **déjà consommé**
(`reports/evaluation_finale_classe2.md`). **Ils ne font pas partie de cette
étude, n'ont pas été réétudiés, et rien de ce qui les concerne n'a été modifié.**

Les modules et rapports portant l'ancienne terminologie **n'ont pas été
renommés ni supprimés** : ils documentent des décisions gelées, et les renommer
casserait la traçabilité de la Classe 2. La désambiguïsation est portée par les
noms des nouveaux artefacts (`*_classe1`) et par les avertissements en tête de
module.

---

## 1. Identification des produits

### 1.1 Méthode

L'identification n'a pas été déduite d'un nom de fichier. Cinq sources ont été
inspectées : le tableau d'architecture des 46 produits, `docs/decisions.md`,
`config/config.yaml`, les rapports d'analyse antérieurs, et le code.

### 1.2 Résolution de la contradiction

Le rapport de sélection fait foi, pour trois raisons convergentes :

1. Il est **postérieur** aux documents employant l'ancienne terminologie et porte
   explicitement le tableau d'architecture consolidé.
2. Sa lecture est **confirmée par deux autres rapports courants** — harmonisation
   et évaluation finale de la Classe 2 — qui traitent les trois produits
   ci-dessus comme la Classe 2. Un produit ne peut pas être simultanément en
   Classe 1 et en Classe 2.
3. Il est **le seul à définir le sous-groupe B par une propriété mesurable** —
   deux libellés portant une série unique, éteinte — et non par une simple liste.

### 1.3 Produits retenus

> ### PRODUITS RETENUS POUR LE SOUS-GROUPE B DE LA CLASSE 1
>
> 1. **`Paiement Commerçant emission`**
> 2. **`Paiement commerçant réception`**

La différence de casse (majuscule à « Commerçant » côté émission, minuscule côté
réception) est une particularité des données sources, pas une coquille.

### 1.4 Tableau d'appartenance

| Produit | Classe | Sous-groupe | Traitement actuel | État |
|---|---|---|---|---|
| `Paiement Commerçant emission` | 1 | **B** | aucun (maille `jour` déclarée) | **objet de cette étude** |
| `Paiement commerçant réception` | 1 | **B** | aucun (maille `jour` déclarée) | **objet de cette étude** |
| 13 produits denses | 1 | A | LightGBM Poisson 15 min | gelé |
| 5 produits intermédiaires | 1 | C | LightGBM Poisson horaire | gelé |
| `Virement reçu` | **2** | — | règle paie mensuelle | gelé, test consommé — **exclu** |
| `Annulation cash express` | **2** | — | MM7 | gelé, test consommé — **exclu** |
| `Retour Cash Express` | **2** | — | MM56 glissante | gelé, test consommé — **exclu** |

Un garde-fou exécutable, `verifier_perimetre()`, **lève une erreur** si un
produit de Classe 2 entre dans ce périmètre. Il est testé par injection de faute
sur les trois produits.

---

## 2. Périmètre

| Élément | Valeur |
|---|---|
| Jeu | `features_jour.parquet`, développement seul |
| Période | 2025-01-15 → 2026-05-17 (488 jours) |
| Maille | `jour` (déclarée dans `config.yaml`) |
| Plis | 4 plis officiels de 56 j, fenêtre extensible — **inchangés** |
| Horizon | t+1 |
| Métriques | MAE, RMSE, biais, MASE, RMSSE, déviance de Poisson — officielles |
| Baselines | les 5 officielles |
| Test scellé | **NON OUVERT** |

---

## 3. Diagnostic

### 3.1 Grille temporelle

Contrôlée **avant** tout décalage : un `shift` positionnel sur une grille trouée
désignerait la mauvaise date et fausserait silencieusement toutes les métriques.

| Contrôle | Résultat |
|---|---|
| Jours de grille | 488 |
| Dates manquantes | **0** |
| Doublons de date | **0** |
| Index monotone et unique | oui |

La grille se trouve être complète. La réindexation calendaire est néanmoins
appliquée : c'est ce qui rend le code correct **par construction** et non par
chance, et c'est la convention des deux modules de validation existants.

### 3.2 Volume et dispersion — et pourquoi les chiffres globaux trompent

| Mesure | Valeur |
|---|---:|
| Transactions totales | 3 763 |
| Moyenne / jour | 7,71 |
| Médiane | 4,5 |
| Variance | 81,22 |
| **Variance / moyenne** | **10,53** |
| Q75 · Q90 · Q99 · max | 14 · 22 · 33 · 37 |
| Part de zéros | **41,8 %** |
| Jours actifs | 284 / 488 |

**Ces deux derniers chiffres sont des artefacts de mélange.** Le var/moyenne de
10,5 ne mesure pas du bruit et le taux de zéros de 41,8 % ne mesure pas de
l'intermittence : tous deux agrègent **deux régimes qui n'ont pas les mêmes
propriétés**.

### 3.3 Le fait central — une extinction brutale

Volume mensuel :

| 2025-01 | 02 | 03 | 04 | 05 | 06 | 07 | 08 | 09 | **10** | **11** | **12** | 2026-01 | 02 | 03 | 04 | 05 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 132 | 220 | 213 | 560 | 603 | 433 | 365 | 461 | 471 | **281** | **13** | **9** | 1 | 1 | **0** | **0** | **0** |

Rupture datée au **2025-10-20** (établie par
`reports/analyse_paiement_commercant_emission.md` : ni le 2025-10-08 de l'EDA ni
le 2025-11-16 du diagnostic MM30 — les deux hypothèses initiales étaient
fausses). La transition est brutale, sans décroissance progressive.

### 3.4 Les deux régimes

| | Régime actif (< 2025-10-20) | Régime éteint (≥ 2025-10-20) |
|---|---:|---:|
| Durée | 278 jours | 210 jours |
| Volume | 3 739 tx | **24 tx** |
| Moyenne / jour | **13,45** | **0,11** |
| Part de zéros | **1,8 %** | **94,8 %** |
| Jours actifs | 273 | **11** |
| ACF(1) · ACF(7) · ACF(14) | 0,39 · **0,49** · **0,51** | 0,04 · 0,21 · — |

Les 11 jours actifs post-rupture totalisent **24 transactions** (valeurs de 1 à
7). Le dernier est le **2026-02-07**, suivi de **99 jours consécutifs à zéro**
jusqu'à la fin du développement.

### 3.5 Temporalité du régime actif

L'ACF n'est calculée que sur le régime actif : la calculer sur la série complète
mesurerait la marche descendante de la rupture, pas une dépendance temporelle.

Le régime actif possède une **structure réelle** — ACF(7) = 0,49, ACF(14) = 0,51,
et un profil hebdomadaire net : creux du dimanche à 6,1 tx/j contre 17,8 le
vendredi. **Cette structure aurait été exploitable par un modèle — si le régime
durait.**

### 3.6 Les deux libellés portent une seule série

| Mesure | Valeur |
|---|---|
| Jours comparables | 488 |
| **Valeurs identiques** | **488 — 100,0000 %** |
| Valeurs différentes | **0** |
| Corrélation de Pearson | **1,0000000000** |
| Écart absolu maximal | **0** |
| Les `NA` tombent aux mêmes dates | oui |

> Ce ne sont pas deux séries corrélées : ce sont **deux faces comptables d'une
> même transaction**. Il n'y a **qu'une série** à modéliser, pas deux.

Ce résultat, mesuré ici à la maille jour, confirme celui du rapport de sélection
mesuré au créneau de 15 minutes (53 240 créneaux, 100,0000 % identiques).

---

## 4. Hypothèses

| # | Hypothèse | Statut |
|---|---|---|
| H1 | Les deux libellés sont une seule série | **confirmée** — 0 différence sur 488 jours |
| H2 | La série est éteinte depuis le 2025-10-20 | **confirmée** — 99 jours finaux à zéro |
| H3 | La structure prédictive n'existe que dans le régime actif | **confirmée** — ACF(7) 0,49 → 0,21 |
| H4 | Les plis officiels ne peuvent pas mesurer le régime actif | **confirmée** — 4/4 plis à la rupture ou après |
| H5 | La cause de l'arrêt est identifiable dans les données | **non testable** — aucune donnée du projet ne la porte |

---

## 5. Question centrale : ML ou statistique ?

> **Existe-t-il suffisamment de structure prédictive pour justifier un modèle
> ML ?**

Deux questions doivent être distinguées.

**Y a-t-il eu de la structure ?** Oui, incontestablement, dans le régime actif :
278 jours d'historique dense à 1,8 % de zéros, ACF(7) = 0,49, saisonnalité
hebdomadaire nette.

**Cette structure est-elle prédictive pour l'avenir servi ?** Non. Elle a cessé
d'exister le 2025-10-20, et le domaine à servir — la période de test, postérieure
au 2026-05-18 — commence **au moins 99 jours après la dernière transaction
observée**.

### Grille d'évaluation

| Critère | Mesure | Verdict |
|---|---|---|
| Quantité de données | 278 j actifs / 488 | défavorable |
| Densité | 1,8 % de zéros (actif) ; **94,8 %** (éteint) | défavorable |
| Saisonnalité | hebdomadaire nette dans l'actif, éteinte avec le régime | défavorable |
| Dépendance temporelle | ACF(7) 0,49 → 0,21 | défavorable |
| Signal inter-produit | corrélation **1,0000** avec le jumeau | **nul** — redondance, pas information |
| Stabilité | rupture brutale, régime non stationnaire | défavorable |
| Dynamique du niveau | 13,45 → 0,11 tx/j (**× 122**) | défavorable |
| Prévisibilité du calendrier | aucune date connue de reprise | défavorable |
| Bruit irréductible | 11 événements isolés post-rupture | défavorable |
| **Évaluabilité protocolaire** | **4/4 plis à la rupture ou après ; pli 4 à volume nul** | **RÉDHIBITOIRE** |

### Le critère rédhibitoire

Le dernier critère **ferme la question**. Les quatre plis officiels commencent
tous à la rupture ou après ; aucun ne mesure le régime où la structure existait.
**Le sous-groupe B n'est pas évaluable sur le protocole officiel du projet** —
non parce que les modèles seraient mauvais, mais parce qu'il n'y a rien à
mesurer.

> **Réponse : non, un modèle ML n'est pas justifié.** Ce n'est pas une limite des
> modèles testés, c'est une propriété de la donnée.

---

## 6. Méthodes candidates

Aucune méthode nouvelle n'est introduite et aucun balayage de paramètre n'est
effectué. Les candidates sont les **cinq baselines officielles** plus la règle
non-ML **déjà proposée** par le rapport de sélection §5.

| Candidate | Définition | Origine |
|---|---|---|
| `zero` | 0 partout | baseline officielle |
| `persistance` | `y[t-1]` | baseline officielle |
| `naif_saisonnier` | `y[t-7]` | baseline officielle |
| `moyenne_mobile_4s` | moyenne de `y[t-28..t-1]` | baseline officielle — **barre métier** |
| `lissage_exponentiel` | SES, α = 0,2 | baseline officielle |
| **`zero_marque`** | **0, avec la mention « produit inactif depuis le 2025-10-20 »** | **règle proposée** |

**`zero_marque` n'est pas un sixième modèle.** Elle est numériquement identique à
`zero` ; elle en diffère par le **statut de la sortie**. Le projet a
explicitement demandé que la mention soit « produit inactif depuis le
2025-10-20 » et **non** « prévision nulle », qui se lirait comme un résultat de
modèle. Un test vérifie leur égalité numérique métrique par métrique — la
distinction est sémantique, et elle est portée par le rapport et les métadonnées
de gel.

Toutes les stratégies sont écrites en **passé strict** : `shift(1)` précède tout
`rolling` / `ewm`.

---

## 7. Protocole

Les plis officiels de `generer_plis()` sont utilisés **sans aucune
modification** :

| Pli | Validation | Volume réel | Jours actifs | Position / rupture |
|---:|---|---:|---:|---|
| 1 | 2025-10-06 → 2025-11-30 | **209** | 18 | débute 14 j **avant** la rupture |
| 2 | 2025-12-01 → 2026-01-25 | 10 | 6 | entièrement après |
| 3 | 2026-01-26 → 2026-03-22 | 1 | 1 | entièrement après |
| 4 | 2026-03-23 → 2026-05-17 | **0** | **0** | entièrement après |

Le dénominateur du MASE est le MAE du naïf saisonnier **sur l'entraînement** de
chaque pli, comme partout ailleurs dans le projet (statut `exploitable` aux 4
plis, dénominateurs 5,89 / 5,56 / 4,76 / 4,14).

---

## 8. Résultats

### 8.1 MAE par pli et stratégie

| Stratégie | Pli 1 | Pli 2 | Pli 3 | Pli 4 |
|---|---:|---:|---:|---:|
| **`zero_marque`** | **3,7321** | **0,1786** | **0,0179** | 0,0000 |
| `persistance` | **2,2321** | 0,3214 | 0,0357 | 0,0000 |
| `lissage_exponentiel` | 3,2419 | 0,3351 | 0,0414 | 0,0000 |
| `naif_saisonnier` | 4,0000 | 0,3393 | 0,0536 | 0,0000 |
| `moyenne_mobile_4s` | 5,5019 | 0,3865 | 0,0491 | 0,0000 |

### 8.2 MASE et biais de `zero_marque`

| Pli | MASE | Biais | Volume réel | Volume prévu |
|---:|---:|---:|---:|---:|
| 1 | 0,6331 | **−3,7321** | 209 | **0** |
| 2 | **0,0321** | −0,1786 | 10 | **0** |
| 3 | **0,0037** | −0,0179 | 1 | **0** |
| 4 | 0,0000 | 0,0000 | **0** | 0 |

### 8.3 La lecture piégeuse, et pourquoi elle est piégeuse

Prise au pied de la lettre, la table dit que `zero_marque` **gagne les plis 2 et
3** avec des MASE de 0,032 et 0,004, très largement sous 1.

**Ce sont exactement les deux pièges que le projet a lui-même documentés**, et
ils se déclenchent ici simultanément :

1. **Le MASE < 1 atteignable en prédisant zéro.** Un MASE de 0,004 ne signale pas
   une excellente prévision : il signale que la cible est quasi nulle.
2. **Le ratio de volume.** `zero_marque` capture **0 % du volume réel** sur tous
   les plis ; son biais est exactement l'opposé du volume moyen.

Et le **pli 4 est dégénéré** : volume réel nul, donc toutes les stratégies y
obtiennent un MAE de 0,0000. Un « gain » y serait un artefact de division.

### 8.4 Bilan honnête par pli

| Pli | Statut | `zero_marque` vs meilleure autre baseline |
|---:|---|---|
| 1 | seul pli à volume interprétable | **PERD −67,2 %** (3,73 vs 2,23, persistance) |
| 2 | cible de 10 tx | gagne +44,4 %, en capturant 0 % du volume |
| 3 | cible de 1 tx | gagne +50,0 %, en capturant 0 % du volume |
| 4 | **dégénéré** (volume nul) | non comptabilisable |

> **1 pli perdu, 2 plis gagnés sur une cible quasi nulle, 1 pli dégénéré.**

### 8.5 Produit 2

Les deux séries étant identiques au jour près, **les 24 lignes de métriques sont
identiques entre les deux produits** — vérifié ligne à ligne, écart absolu
maximal nul sur toutes les colonnes numériques. Toutes les conclusions
s'appliquent à l'identique.

---

## 9. Contrôles anti-fuite

| Contrôle | Portée | Résultat |
|---|---|---|
| **Perturbation du futur** | 2 produits × 4 stratégies à mémoire | **OK** — passé inchangé |
| **Troncature** | 2 produits × 4 stratégies | **OK** — préfixe identique |
| **Insensibilité au futur** (t+1 → t) | ~12 perturbations par série | **OK** — 0 violation |
| **Isolation produit** | perturbation de `retrait` (×3 +77) | **OK** — série inchangée |
| **Frontières** | première date, trous de grille | **OK** — `NaN` attendus, 0 trou |
| **Injection de faute** — stratégie lisant `t+1` | `shift(-1)` | **REJETÉE** (correct) |
| **Injection de faute** — `rolling(28)` sans `shift` | perturbation à `t` | **REJETÉE** (correct) |
| **Reproductibilité** | double exécution du backtest | **identique** |
| **Étanchéité du test** | dernière date 2026-05-17 | **< 2026-05-18** ✓ |

> **AUCUNE FUITE DÉTECTÉE.**

### Une nuance de méthode, conservée parce qu'elle généralise

Le contrôle de perturbation du futur **ne suffit pas** à détecter un `rolling`
sans `shift`. Une fenêtre `[t-27, t]` ignore `t+1` et passerait le test : elle a
effectivement été déclarée conforme lors d'une première rédaction de
l'injection de faute. Il faut perturber **`t` lui-même** — ce que fait la version
retenue, et c'est la définition exacte de la causalité à l'horizon t+1 : la
prévision de `t` ne doit pas dépendre de l'observation de `t`.

---

## 10. Robustesse

| Dimension | Mesure | Robustesse |
|---|---|---|
| Plis réellement informatifs | **1 / 4** | très faible |
| Volume total évalué | 220 tx, dont 209 sur le seul pli 1 | concentré |
| Dispersion inter-plis du MAE | dominée par la cible, pas par la stratégie | non interprétable |
| Plis gagnés (volume non nul) | 2/3, sur cibles de 10 et 1 tx | artefact |
| **Pli le plus proche du test** | **pli 4 — volume réel NUL** | **rédhibitoire** |
| Sensibilité au paramétrage | aucune — `zero_marque` n'a **aucun paramètre** | **maximale** |
| Reproductibilité | exacte — aucune graine, aucun apprentissage | **maximale** |
| Fuite | aucune — 5 contrôles + 2 injections de faute | **maximale** |

### Le paradoxe à nommer

`zero_marque` est **maximalement robuste en tant que procédure** — zéro
paramètre, zéro graine, zéro apprentissage, reproductible au bit près, aucune
fuite possible — et **maximalement fragile en tant que prévision** : elle est
correcte aussi longtemps que le produit reste éteint, et fausse dès le premier
jour d'une reprise.

C'est pourquoi la décision ne peut pas être « stratégie validée » sans réserve,
et pourquoi la surveillance de reprise fait partie **intégrante** de la décision.

---

## 11. Verdict — `Paiement Commerçant emission`

> ### **C — AUCUN APPORT**

**Pourquoi pas A.** Le verdict A exigerait une comparaison favorable aux
baselines. Elle n'est pas établie : sur le seul pli portant un volume
interprétable, `zero_marque` **perd de 67 %** ; sur les plis 2 et 3 elle gagne en
capturant **0 % du volume** ; le pli 4 est dégénéré. Forcer un A reviendrait à
publier un gain fabriqué par une cible nulle.

**Pourquoi pas D.** La stratégie ne dégrade pas clairement la baseline : sur le
régime effectivement à servir, toutes les stratégies convergent vers zéro, et
`zero_marque` y est exactement aussi bonne que les autres — avec l'avantage
d'être la seule à le dire honnêtement.

**Pourquoi pas B.** Le verdict B supposerait qu'un approfondissement puisse
conclure. Aucun protocole supplémentaire ne le pourrait : le signal à mesurer
**n'existe plus dans la période à servir**. Ce n'est pas un manque de puissance
statistique, c'est une **absence d'objet**.

**Stratégie retenue par défaut raisonné** : `zero_marque` — non parce qu'elle
gagne, mais parce qu'elle est la seule sortie honnête pour un produit éteint.

---

## 12. Verdict — `Paiement commerçant réception`

> ### **C — AUCUN APPORT** — identique au produit 1

Les deux libellés portent **la même série** (§3.6) et produisent des métriques
identiques ligne à ligne (§8.5). Leur verdict est nécessairement le même. Les
traiter séparément produirait deux fois le même résultat en le faisant compter
double.

---

## 13. Décision globale

| Produit | Décision | Méthode | Confiance | Test |
|---|---|---|---|---|
| `Paiement Commerçant emission` | **C — aucun apport** | `zero_marque` | élevée sur le diagnostic, conditionnelle sur la prévision | 🔒 |
| `Paiement commerçant réception` | **C — aucun apport** | `zero_marque` | élevée sur le diagnostic, conditionnelle sur la prévision | 🔒 |

### Paramètres gelés

| Élément | Valeur |
|---|---|
| Stratégie | `zero_marque` |
| Valeur prévisionnelle | **0,0 pour toute date** |
| Mention obligatoire | **« produit inactif depuis le 2025-10-20 »** |
| Paramètres à ajuster | **AUCUN** |
| Graine | sans objet — aucun aléatoire |
| Dépendances | **aucune** — ne lit ni l'historique ni un autre produit |
| Garde-fou 1 | `verifier_perimetre()` refuse tout produit de Classe 2 |
| Garde-fou 2 | surveillance mensuelle de reprise (ci-dessous) |

### Garde-fou de reprise — condition du gel

Le gel n'est défendable **qu'assorti** d'une condition de révocation explicite,
puisque la stratégie est correcte de façon conditionnelle :

> **Règle de surveillance.** Suivi mensuel du volume des deux libellés. Si un
> mois civil enregistre un volume **≥ 10 transactions** — l'ordre de grandeur du
> volume mensuel post-rupture le plus élevé observé (13 en novembre 2025) —, la
> règle `zero_marque` est **suspendue** et le produit est ré-instruit avec le
> protocole du sous-groupe C.

Le seuil n'est pas optimisé : il est **lu sur la série observée**, comme le
demande le cadre du projet pour tout paramètre.

### Ce qui reste une proposition, et non une décision

**La sortie de Classe 1 n'est pas appliquée.** Le reclassement d'un produit hors
de la Classe 1 est une décision de périmètre qui relève de l'encadrant. Cette
étude la documente et la motive ; **aucune ligne de `config.yaml` n'a été
modifiée.**

L'argument reste celui du §16 du notebook : les sous-groupes A et C sont définis
par une **maille de service**, le sous-groupe B par une **propriété de régime**.
Ce n'est pas la même nature de critère, et un produit éteint n'est pas un produit
« à maille jour » : c'est un produit sans maille de service utile.

### GO / NO-GO POUR GEL

> ## ✅ **GO POUR GEL**
>
> Verdict **C** pour les deux produits, règle `zero_marque` retenue par défaut
> raisonné, **aucune fuite**, **aucun paramètre à ajuster**, test scellé **non
> ouvert**.
>
> Le GO porte sur le **gel de la décision**, pas sur une performance : il n'y a
> pas de performance à geler, et c'est le résultat de l'étude.

---

## 14. Limites

| # | Limite | Portée |
|---|---|---|
| 1 | **Un seul pli informatif sur quatre** | Aucune conclusion de performance n'est statistiquement soutenable. C'est un constat sur la donnée, pas un défaut de l'étude |
| 2 | **Le pli 1 mesure la transition, pas un régime** | Ses 209 transactions sont à cheval sur la rupture ; sa lecture ne vaut ni pour l'actif ni pour l'éteint |
| 3 | **Aucune p-value n'est produite** | Avec 4 plis dont 1 informatif, tout test serait une mise en forme du bruit. Conforme au §7 de la consigne |
| 4 | **La cause de l'arrêt est inconnue** | Aucune donnée du projet ne dit si l'arrêt est commercial, technique ou comptable. La prévisibilité d'une reprise ne peut donc pas être évaluée |
| 5 | **La stratégie est correcte de façon conditionnelle** | Juste tant que le produit reste éteint, fausse dès le premier jour d'une reprise. La surveillance n'est pas optionnelle |
| 6 | **La redondance des deux libellés dépasse cette étude** | Elle affecte toute moyenne non pondérée par produit, dans tout le projet |
| 7 | **La sortie de Classe 1 reste une proposition** | Décision de périmètre, réservée à l'encadrant |
| 8 | **Les performances de développement ne sont pas des performances de test** | Le test scellé n'a pas été ouvert |

---

## 15. Pistes futures

| Ordre | Piste | Criticité |
|---:|---|---|
| 1 | **Arbitrage encadrant sur la sortie de Classe 1** — valider la règle non-ML et le reclassement, ou demander un traitement différent | **bloquant pour l'architecture** |
| 2 | **Signaler la redondance à l'équipe source** — deux libellés portant exactement les mêmes valeurs comptent double dans toute moyenne non pondérée | important |
| 3 | **Obtenir la cause de l'arrêt** auprès du métier — c'est la seule information qui rendrait une reprise prévisible, et elle n'est pas dans les données | important |
| 4 | **Activer la surveillance mensuelle** dès la mise en service, avec le seuil de 10 transactions / mois | **condition du gel** |
| 5 | **Ré-instruction au protocole C** si et seulement si une reprise durable est constatée | conditionnelle |

---

## Annexe — Reproductibilité

| Élément | Valeur |
|---|---|
| Notebook | `notebooks/17_etude_sous_groupe_B_classe1.ipynb` (62 cellules, 0 erreur) |
| Générateur | `notebooks/build_17_sous_groupe_B_classe1.py` |
| Module | `src/models/validate_subgroup_B_classe1.py` |
| Tests | `tests/test_sous_groupe_B_classe1.py` — **43 tests, 43 passed** |
| Figures | `reports/figures/sgB_c1_evolution.png`, `sgB_c1_diagnostic.png`, `sgB_c1_resultats.png` |
| Graine | sans objet — aucun aléatoire |
| `config/config.yaml` | **non modifié** |
| Plis officiels | **non modifiés** |
| Ouverture du test scellé | **jamais** — fonction non importée, vérifié par test sur le source |
| Garde-fou exécuté | dernière date 2026-05-17 < 2026-05-18 ✓ |

### Sources de l'identification

- `reports/selection_modeles_finaux.md` §5 et §8 — **source de vérité**
- `reports/analyse_paiement_commercant_emission.md` — date de rupture 2025-10-20
- `reports/analyse_paiement_commercant_reception.md` — identité émission/réception
- `reports/modelisation_sous_groupe_C.md` §377 — option de fusion B + C, rejetée
- `config/config.yaml` §`maille_prevision.par_produit` — maille `jour` déclarée
- `reports/harmonisation_classe2.md`, `reports/evaluation_finale_classe2.md` — périmètre de la Classe 2, **exclu**
