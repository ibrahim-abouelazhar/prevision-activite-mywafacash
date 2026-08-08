# Synthèse de l'EDA — MyWafacash

**Stage PFA Wafacash Maroc — prévision de l'activité transactionnelle multi-produits**

Consolidation des trois sessions d'exploration (4a, 4b, 4c) sur
`data/processed/panel_15min.parquet` — 46 produits × 573 jours × 96 créneaux
= 2 530 368 lignes, 8 884 029 transactions.

Ce document est structuré **par décision**, pas par sous-étape. Le détail des
mesures est dans `reports/synthese_4a.md`, `synthese_4b.md` et les trois
notebooks `notebooks/04*.ipynb`.

> **Aucune décision n'est prise ici.** Chaque section propose une valeur, avec le
> chiffre qui la justifie. `config/config.yaml` n'a pas été modifié.

---

## Décision 1 — Trois mailles de prévision, pas une

**Le pas de 15 minutes n'a de sens que pour 13 produits sur 46.**

| Maille | Produits | Volume | Critère |
|---|---:|---:|---|
| `15min` | **13** | **74,9 %** | ≥ 20 % de créneaux non nuls à 15 min |
| `heure` | 5 | 0,5 % | trop creux à 15 min, ≥ 20 % d'heures non nulles |
| `jour` | 28 | 24,6 % | signal au seul pas journalier, ou batch |

Sur l'ensemble de la grille, **17,2 % seulement des créneaux portent au moins une
transaction**. Analyser un produit creux au pas de 15 minutes ne produit que du
bruit — d'où l'horizon t+1 défini **à la maille du produit** et non uniformément.

**Le tableau de décision produit par produit est dans
`data/processed/decision_produits.csv`**, avec le critère chiffré de chaque
affectation.

---

## Décision 2 — Exclure les produits traités par lots

**`Virement reçu` pèse 24,4 % du volume total sur 0,72 % des créneaux.** Tout le
volume d'une journée tombe sur un seul créneau, le même dans 56,8 % des journées,
vers 4 h du matin ; un créneau de 15 minutes a atteint **108 155 transactions**.

Ce n'est pas de l'activité client, c'est un virement de masse nocturne. Sa part
de résidu après décomposition atteint **68,3 %** — le plus haut du panel : il est
quasi imprévisible même au pas journalier. `Prélèvement CNSS` est le même
phénomène en mensuel.

Prévoir ces produits « au créneau de 15 minutes » reviendrait à prévoir l'heure
de lancement d'un script.

---

## Décision 3 — L'objectif Poisson du CDC §5.4 ne tient pas

Le ratio variance/moyenne est **partout très supérieur à 1** : médiane 2,7 sur
les 21 produits porteurs de signal, maximum 261. Poisson suppose un ratio ≈ 1.

**Alternative proposée : Tweedie**, ou binomiale négative.

*Réserve honnête* : ce ratio est **inconditionnel**. Une part de la dispersion
vient de la structure (jour/nuit, semaine/week-end) et non d'un excès de variance
conditionnelle. La mesure décisive se fera sur les résidus à l'étape 8 — mais
l'alternative doit être prévue dès maintenant.

---

## Décision 4 — Variables : ce qui paie, et ce qui n'en vaut pas la peine

### 4.1 La saisonnalité journalière domine tout

Force du cycle journalier de **0,62 à 0,83** sur les produits denses, contre
0,19 à 0,49 pour l'hebdomadaire. La part de résidu va de **13,8 %**
(`mobile to mobile réception`) à 68,3 % (`Virement reçu`) — c'est une borne
indicative de ce qu'un modèle peut espérer expliquer.

### 4.2 Décalages retenus, justifiés par l'ACF

L'ACF est lue **deux fois** : sur la série brute elle reste au-dessus de 0,59 à
tous les décalages (le cycle journalier masque tout) ; c'est sur le résidu
désaisonnalisé que la structure apparaît.

| Maille | Décalage | ACF résidu | % produits signif. |
|---|---:|---:|---:|
| 15min | 1, 2, 3, 4 | 0,58 → 0,34 | 100 % |
| 15min | 96 (veille) | −0,216 | 100 % |
| 15min | 672 (semaine) | −0,170 | 100 % |
| heure | 24, 168 | −0,234 / −0,179 | 100 % |
| jour | 7 | **−0,265** | 100 % |

Le signe négatif aux décalages saisonniers signifie que MSTL les explique déjà —
**pas qu'ils sont inutiles**. Un ensemble d'arbres ne décompose rien : le priver
du décalage 96 le priverait du cycle journalier.

### 4.3 Variables calendaires : une par événement, pas un indicateur unique

**Les fériés n'ont rien de comparable entre eux** — rapport de **4** entre le
plus marqué et le plus neutre :

| Effet | Événements | Ratio |
|---|---|---:|
| massif | Aïd al-Adha J1, Aïd al-Fitr J1, Aïd al-Mawlid | **0,24 – 0,41** |
| modéré | Fête du Trône, Aouel Moharram, Nouvel An, Fête du Travail | 0,57 – 0,78 |
| nul | Manifeste de l'Indépendance, Marche Verte, Yennayer | **0,95 – 1,05** |

Un indicateur binaire « jour férié » mélangerait un facteur 4. **Il faut une
variable par événement, ou trois classes d'intensité.**

Le **dimanche** est le seul jour de semaine réellement à part (0,55) ; les six
autres tiennent entre 1,02 et 1,14. La **veille de pont** est le seul effet de
bord net (+13 %) — les veilles ordinaires et les lendemains sont dans le bruit.

### 4.4 Ramadan : une interaction, pas un indicateur

Deux effets distincts, et un indicateur binaire ne capte ni l'un ni l'autre :

- **niveau** : l'activité tombe à 0,66–0,77 les quatre premières semaines puis
  **remonte à 1,23** avant l'Aïd. Il faut un **rang du jour dans le mois**.
  *Réserve* : l'effet 2025 est bien plus marqué que 2026 (0,77–0,95) — avec deux
  occurrences seulement, impossible de savoir laquelle est représentative ;
- **forme** : `versement tiers` déplace **40 % de son volume** entre les deux
  périodes, corrélation des profils tombant à 0,10. Il faut une **interaction
  Ramadan × créneau**.

### 4.5 Ce qui n'en vaut pas la peine

**La variable « heures avant/après le ftour » est à écarter.** Le test a été
conduit : la dispersion inter-journalière du profil ne diminue pas (gains de
+0,8 % à −2,0 %).

La raison n'est pas que le comportement ignore le ftour — c'est le contraire : le
créneau de perte maximale coïncide avec lui sur presque tous les produits. Mais
**le ftour ne dérive que de 21 minutes sur tout le mois**, soit 1 à 2 créneaux de
15 minutes. À cette granularité, aligner sur le ftour revient presque exactement
à aligner sur l'heure murale. C'est une limite de résolution, pas un résultat
comportemental. Une interaction Ramadan × créneau capte le même effet sans calcul
astronomique dans le pipeline de service.

---

## Décision 5 — Fenêtre d'entraînement : le panel n'est pas stationnaire

Sur 21 produits porteurs de signal : **6 croissent de plus de 3 %/mois, 4
déclinent fortement.** `Paiment facture` a été multiplié par **67** entre son
premier et son dernier mois ; `Paiement Commerçant` a perdu **97 %** de son volume.

**28 ruptures de niveau** détectées sur 13 produits — mais **12 d'entre elles
tombent à moins de 7 jours d'une fête mobile** : ce sont des effets calendaires
récurrents, pas des changements de régime.

Les vraies ruptures sont les effondrements sans explication calendaire :

| Produit | Date | Rapport |
|---|---|---:|
| Paiement Commerçant émission / réception | 2025-10-08 | **×0,00** |
| Micro Paiement - Paiement commerçant ém. / réc. | 2025-10-26 | **×0,01** |
| CMI TO WALLET | 2025-12-23 | ×0,36 |

**Les deux `Micro Paiement` sont classés `previsible_15min` en session 4a alors
qu'ils sont éteints depuis octobre 2025.** Si l'arrêt est confirmé, il ne reste
que 11 produits denses.

**Proposition** : fenêtre glissante **+** variable de tendance, **sans**
normalisation de la cible (elle entrerait en conflit avec l'objectif de comptage).
Une variable de tendance seule ne répond pas aux effondrements ; une fenêtre
seule ne répond pas aux croissances régulières.

---

## Décision 6 — Périodes suspectes : 0,38 % du panel

Détection conduite sur le **résidu** au profil attendu, avec un profil **propre
au Ramadan** — sans quoi l'effondrement quotidien au ftour serait détecté comme
une panne 58 fois de suite.

| Nature | Entrées | Portée |
|---|---:|---|
| Bascules horaires | 4 | 4 créneaux × 4 transitions = **16 créneaux** |
| Journée blanche | 1 | 2025-06-22 : **48 transactions contre 3 770 attendues** |
| Incidents plateforme | 13 | chute simultanée sur la majorité des produits détectables |
| Incidents produit | 42 | un seul libellé, les autres normaux |

**Part masquée : 0,38 % du panel**, aucun produit au-dessus de 1 %. Le contrôle
importe : le CDC §4.3 exclut les créneaux masqués du calcul d'erreur, donc **un
masque trop large embellirait mécaniquement les métriques** en retirant du
dénominateur les périodes difficiles.

**Limite du schéma actuel** : `anomalies.produits_concernes` s'applique à toutes
les périodes à la fois. Les incidents **produit** ne sont donc pas exprimables
sans une extension du schéma (un champ `produits` par entrée). Le bloc complet
est dans le notebook 4c.

---

## Décision 7 — Métrique : le MASE ne tient qu'à deux mailles sur trois

| Maille | Métrique principale | Justification |
|---|---|---|
| **15 min** | **MASE** | dénominateur exploitable sur **13/13** produits |
| **heure** | **MASE** | dénominateur exploitable sur **5/5** |
| **jour** | **Déviance de Poisson** | MASE instable sur **9/28** (dénominateur < 0,10) |

Le dénominateur du MASE est l'erreur de la baseline naïve. Sur les 9 produits
concernés — tous au-dessus de 95 % de zéros — cette erreur tombe sous 0,10 : le
MASE devient un rapport dont le dénominateur est du bruit.

**Le SMAPE est écarté** : indéfini sur **20 % des points à 15 min, 42 % à
l'heure, 83 % au jour**, et saturé entre 110 % et 168 % là où il est défini.

**La déviance de Poisson discrimine le mieux** — elle sépare les deux baselines
par un facteur 3 à 4, là où le MAE ne les sépare que de 9 %. Elle est définie en
zéro et cohérente avec l'objectif de modélisation.

**Secondaires communes** : MAE (interprétable), **biais** (indispensable au
dimensionnement — un modèle qui sous-estime les pics est inutilisable même avec
un bon MAE), RMSSE, déviance de Poisson là où elle n'est pas principale.

### La barre à battre est la moyenne mobile 4 semaines

Elle bat la naïve saisonnière sur **42 produits sur 46**, gain médian de MAE
d'environ 9 %. C'est l'outil déjà affiché par le monitoring interne : **le modèle
ne justifiera son existence qu'en la battant**. Se comparer à la seule naïve
donnerait une impression de performance trompeuse.

*Nuance* : la moyenne mobile lisse et **rate les pics** — son RMSSE est supérieur
à celui de la naïve. Un modèle qui reproduit les pics peut perdre en MAE tout en
étant plus utile au métier. D'où le biais et le RMSSE en complément.

L'évaluation se fait **produit par produit**, jamais en moyenne globale unique.

---

## Décision 8 — Découpage entraînement / test : 2026-05-01

| Candidat | Jours de test | Part | Jours calendaires | Événements couverts |
|---|---:|---:|---:|---|
| **2026-05-01** | **88** | **15,4 %** | **4** | Fête du Travail, **Aïd al-Adha ×2**, Aouel Moharram |
| 2026-05-15 | 74 | 12,9 % | 3 | Aïd al-Adha ×2, Aouel Moharram |
| 2026-06-01 | 57 | 9,9 % | 1 | Aouel Moharram |

**Le critère décisif est la couverture calendaire.** Un test démarrant au 1er juin
ne contient qu'**un seul** jour férié : impossible d'y évaluer les variables
calendaires, qui sont pourtant l'un des apports attendus du modèle. Le 1er mai en
apporte quatre, dont les deux jours de l'**Aïd al-Adha** — l'effet le plus marqué
de tout l'historique (ratio 0,24).

Juillet ne présente pas de régime particulier : **0,93 fois** le niveau des autres
mois, écart trop faible pour disqualifier une période de test qui s'y étend.

**Attention aux produits éteints** : **6 produits n'ont aucune activité sur la
période de test** (`Paiement Télecom`, `CASH IN` ×2, `Alimentation Détaillant
Tiers` ×2, `Réception de Regul`). Un modèle les prédit parfaitement en prédisant
zéro, ce qui **gonfle artificiellement les métriques globales**. Ils doivent être
exclus du calcul des métriques agrégées, ou le biais explicitement signalé.

**Variante recommandée** : un **backtesting walk-forward** sur plusieurs origines
(étape 10.1) est préférable à un découpage unique — il donne plusieurs
occurrences de chaque effet calendaire au lieu d'une seule.

---

## Bloc de configuration consolidé

```yaml
features:
  lags_slots:
    15min: [1, 2, 3, 4, 96, 672, 1344]
    heure: [1, 24, 168]
    jour:  [1, 7, 14]
  rolling_windows:          # shift(1) AVANT rolling — passé strict, par produit
    15min: [4, 24, 96, 672]
    heure: [3, 12, 24, 168]
    jour:  [7, 14]

modelisation:
  split_train_test_date: "2026-05-01"
  objectif: "tweedie"       # Poisson écarté : ratio variance/moyenne médian 2,7

metriques:
  principale_par_maille:
    15min: "mase"
    heure: "mase"
    jour:  "deviance_poisson"
  secondaires: ["mae", "biais", "rmsse", "deviance_poisson"]
  baseline_de_reference: "moyenne_mobile_4s"
  evaluation: "par produit, jamais en moyenne globale unique"

# maille_prevision : voir data/processed/decision_produits.csv (46 lignes)
# anomalies.periodes_suspectes : bloc complet dans notebooks/04c (60 entrées)
```

> ⚠️ **Fuite de données** — l'horizon étant t+1, tous les décalages ≥ 1 sont
> légitimes. En revanche `y.rolling(4).mean()` inclut l'instant courant : la
> variable voit la cible qu'elle sert à prédire. Forme correcte :
> `y.groupby("produit").shift(1).rolling(4).mean()`. À verrouiller par test à
> l'étape 5.7.

---

## Questions ouvertes

### Réponse métier ou IT attendue

1. **Les incidents détectés sont-ils des pannes confirmées ?** La journée du
   2025-06-22 et les 13 plages plateforme doivent être recoupées avec le journal
   d'exploitation. Un masque posé sur un phénomène métier réel détruirait du signal.
2. **`Micro Paiement` et `Paiement Commerçant` (4 produits) sont-ils arrêtés
   depuis octobre 2025 ?** Cela change le périmètre dense de 13 à 11.
3. **`Virement reçu`** — quelle est l'attente métier réelle sur ce produit qui
   pèse un quart du volume mais n'est pas de l'activité client ?
4. **La Marche Verte ne produit aucun creux** (ratio 1,03) alors que c'est un
   férié officiel. Jour effectivement travaillé chez Wafacash ?
5. **`mobile to mobile` concentre l'essentiel des incidents produit** — fragilité
   connue du service, ou artefact lié à son volume (produit le plus détectable) ?
6. **Le schéma `anomalies.periodes_suspectes` doit-il être étendu** pour porter un
   champ `produits` par entrée ?
7. **Le référentiel calendaire doit être validé sur source officielle**
   (plan 1.5) — 5 dates restent incertaines, voir `data/calendar/README.md` §5.

### Arbitrage de ta part

8. **Périmètre final** : les 46 produits, ou les 21 porteurs de signal ?
9. **Objectif de modélisation** : Tweedie, binomiale négative, ou maintien de
   Poisson en attendant la mesure sur résidus ?
10. **Découpage** : date unique au 2026-05-01, ou walk-forward dès maintenant ?
11. **Traitement des 6 produits éteints à l'évaluation** : exclusion ou signalement ?
12. **Granularité des variables calendaires** : une par événement (16 variables)
    ou trois classes d'intensité ?
13. **Les 5 paires de jambes émission/réception corrèlent à 1,0000.** Les évaluer
    séparément compte deux fois la même performance. Un produit ou deux ?

---

## État du projet

**L'EDA est close.** Étapes 1 à 3 et sous-étapes 4.1 à 4.11 couvertes.

- 3 notebooks exécutés de bout en bout, 24 figures
- module `src/eda/` — 11 modules réutilisables
- **306 tests** passants, `ruff` propre
- contrat de données vérifié : `Int32` nullable, `0` ≠ `pd.NA`

**Prochaine étape : 5 — feature engineering**, sur la base des décalages,
variables calendaires et fenêtres proposés ici, après validation.
