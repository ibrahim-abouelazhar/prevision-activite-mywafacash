# Changement d'heure marocain — diagnostic et options

Étape 3.7 du cadrage. Ce document **constate** et **présente des options**.
Il ne tranche pas : le choix de traitement est une décision méthodologique
qui revient à l'encadrant.

Sources : `reports/comptage_date_heure.csv` (comptage brut par date et par
heure, produit par `python -m src.data.qualite_source`) et
`data/processed/panel_15min.parquet` (panel au pas de 15 minutes).

---

## 1. Convention de `MN_date_op` : heure locale murale

**Conclusion : `MN_date_op` est enregistré en heure locale marocaine murale,
pas en fuseau fixe.** Le problème décrit au point 3.7 est donc réel.

La preuve est directe et ne repose sur aucune hypothèse. Sur les **573 journées**
de la période, exactement **deux** présentent une heure pleine entièrement vide
entre 00h et 03h — et ce sont précisément les deux dimanches de retour à GMT+1
prévus par les arrêtés marocains :

| Date | Jour | Heure vide | Créneaux 9 à 12 (02h00–03h00) | Produits actifs ce jour-là |
|---|---|---|---|---|
| 2025-04-06 | dimanche | 02h | 0 / 0 / 0 / 0 | 20 |
| 2026-03-22 | dimanche | 02h | 0 / 0 / 0 / 0 | 22 |

Les quatre créneaux de 15 minutes couvrant 02h00–03h00 sont à **zéro pour les
46 produits simultanément**, alors que les dimanches encadrants affichent des
volumes normaux sur ces mêmes créneaux :

```
   date          s09    s10    s11    s12
   2025-03-30     58     57     55     37
   2025-04-06      0      0      0      0   <-- passage GMT+0 -> GMT+1
   2025-04-13     24      8      2     12

   2026-03-15     43     69     56     36
   2026-03-22      0      0      0      0   <-- passage GMT+0 -> GMT+1
   2026-03-29     40     39     27     43
```

Un stockage en fuseau fixe (UTC ou GMT+1 constant) ne pourrait pas produire ce
trou : toutes les journées auraient 96 créneaux réels. Une panne technique ne
pourrait pas non plus tomber sur exactement l'heure 02h de exactement ces deux
dimanches-là, à un an d'intervalle.

## 2. Les quatre transitions de la période

Le Maroc est à GMT+1 toute l'année et repasse à GMT+0 pendant le Ramadan, soit
deux transitions par an. La période 2025-01-01 → 2026-07-27 en couvre quatre.

| # | Date | Sens | Effet sur la journée | Visible dans les données ? |
|---|---|---|---|---|
| 1 | 2025-02-23 (dim.) | GMT+1 → GMT+0 | 03h00 → 02h00 : **25 h**, heure 02h vécue deux fois | **Non détectable** (ratio 1,06) |
| 2 | 2025-04-06 (dim.) | GMT+0 → GMT+1 | 02h00 → 03h00 : **23 h**, heure 02h inexistante | **Oui, sans ambiguïté** |
| 3 | 2026-02-15 (dim.) | GMT+1 → GMT+0 | 25 h, heure 02h vécue deux fois | **Indices faibles** (ratio 1,61) |
| 4 | 2026-03-22 (dim.) | GMT+0 → GMT+1 | 23 h, heure 02h inexistante | **Oui, sans ambiguïté** |

Croisement avec le calendrier religieux de `data/calendar/feries_religieux.csv` :
chaque passage à GMT+0 tombe le dimanche précédant le début du Ramadan
(Ramadan 2025 : 2 mars ; Ramadan 2026 : 19 février), chaque retour à GMT+1 le
dimanche suivant l'Aïd al-Fitr (31 mars 2025 ; 20 mars 2026). Les quatre dates
sont cohérentes avec les arrêtés marocains publiés.

### Pourquoi les deux transitions d'automne ne se voient pas

Le doublement attendu porte sur l'heure 02h du dimanche, qui est le creux
d'activité de la semaine : 50 à 250 transactions selon la période, contre
~15 000 sur une journée entière. Le rapport signal/bruit y est trop faible pour
qu'un facteur 2 ressorte d'une variation ordinaire.

| Date | Volume 02h | Médiane des 8 dimanches voisins | Ratio |
|---|---|---|---|
| 2025-02-23 | 55 | 52 | 1,06 |
| 2026-02-15 | 249 | 155 | **1,61** |

Le 2026-02-15 est compatible avec un doublement, le 2025-02-23 ne montre rien.
**Cette absence de signal n'est pas une preuve d'absence** : la convention
horaire étant établie au point 1, les deux journées comptent nécessairement
25 heures réelles, que ce soit statistiquement visible ou non.

## 3. Conséquence sur la grille 1–96

La convention `slot = (heure × 60 + minute) // 15 + 1` produit mécaniquement
96 créneaux par jour. Elle **masque** donc le phénomène :

- **2025-04-06 et 2026-03-22** : les créneaux 9 à 12 sont créés par la
  complétion de grille avec `nb_transactions = 0`. Ces zéros sont **faux** —
  ce ne sont pas des créneaux sans activité, ce sont des créneaux qui
  **n'ont pas existé**. Ils entrent aujourd'hui dans les lags et les fenêtres
  glissantes comme de vraies absences d'activité.
- **2025-02-23 et 2026-02-15** : les créneaux 9 à 12 agrègent **deux heures
  physiques** en une. Leur volume est structurellement gonflé (facteur ~2),
  sans qu'aucune colonne ne le signale.

Soit **16 créneaux faussement vides** et **16 créneaux faussement doublés** sur
les 2 530 368 du panel. L'impact volumétrique est négligeable ; l'impact
méthodologique ne l'est pas, puisque ces créneaux alimenteront des lags
(t−24 h, t−7 j) et des moyennes mobiles pour les journées suivantes.

## 4. Options — décision à trancher

### Option A — Rester en heure locale naïve, marquer les 4 journées comme suspectes

Déclarer les créneaux concernés dans `anomalies.periodes_suspectes` : ils
passent à `NaN` (valeur inconnue) et `donnee_suspecte = True`, et sont exclus
du calcul d'erreur à l'évaluation.

```yaml
anomalies:
  periodes_suspectes:
    - ["2025-02-23", 9, 12]   # 02h00-03h00 vecue deux fois (GMT+1 -> GMT+0)
    - ["2025-04-06", 9, 12]   # 02h00-03h00 inexistante     (GMT+0 -> GMT+1)
    - ["2026-02-15", 9, 12]   # 02h00-03h00 vecue deux fois (GMT+1 -> GMT+0)
    - ["2026-03-22", 9, 12]   # 02h00-03h00 inexistante     (GMT+0 -> GMT+1)
```

- **Pour** : aucune modification du code, mécanisme 3.5 déjà en place et testé.
  Le panel reste directement comparable à l'outil de monitoring interne, qui
  raisonne lui aussi en heure murale. Sémantiquement juste : un créneau
  inexistant est bien une valeur inconnue, pas un zéro.
- **Contre** : ne corrige pas le volume doublé, il l'écarte. 16 créneaux de
  moins pour l'apprentissage (négligeable). Les journées de 23 h et 25 h
  restent représentées sur 96 créneaux.

### Option B — Travailler en fuseau fixe en interne, reconvertir à l'affichage

Convertir `MN_date_op` de `Africa/Casablanca` vers UTC (ou GMT+1 constant) dès
la lecture, agréger sur cet axe continu, et ne repasser en heure locale que
pour la restitution (API, tableau de bord).

- **Pour** : axe temporel strictement régulier, sans heure manquante ni
  dupliquée. Les lags à 24 h et 7 jours portent réellement sur 24 h et 7 jours.
- **Contre** : le décalage se déplace sur le profil journalier — pendant le
  Ramadan, une même heure interne correspond à une heure murale différente,
  ce qui brouille précisément la saisonnalité horaire que le modèle doit
  apprendre, et pendant la période la plus atypique de l'année. Impose une
  reconversion cohérente dans l'API et le dashboard, avec un risque d'erreur
  de fuseau à chaque frontière. `pandas.tz_localize` sur une heure ambiguë ou
  inexistante demande un traitement explicite.

### Recommandation

**Option A**, pour trois raisons : le volume concerné est marginal (16 créneaux
faussement vides, 16 faussement doublés sur 2,53 M) ; le mécanisme d'anomalies
est déjà implémenté et testé, donc le coût est nul ; et surtout l'heure murale
est la convention de l'outil de monitoring existant, que ce projet vient
compléter — s'en écarter en interne créerait un écart permanent entre la
prévision et la référence métier à laquelle elle sera comparée.

L'option B ne se justifierait que si l'EDA (étape 4.7) montrait que le profil
horaire du Ramadan est mieux expliqué sur un axe à fuseau fixe — ce qui reste à
vérifier et ne peut pas être décidé à ce stade.

## 5. Autres journées à heures pleines vides — hors périmètre 3.7

Le balayage exhaustif des 573 journées a mis au jour d'autres trous, sans
rapport avec le changement d'heure. Ils relèvent de l'étape 4.9 de l'EDA
(qualification incident technique / phénomène métier) et sont consignés ici pour
mémoire — **aucun n'est traité à ce stade**.

| Période | Constat | Volume du jour vs ~15 000 en temps normal |
|---|---|---|
| 2025-06-21 18h, 21h→23h **puis 2025-06-22 quasi entière puis 2025-06-23 00h→07h** | ~36 h de coupure quasi continue | **2025-06-22 : 48 transactions sur la journée entière** |
| 2025-09-28 17h→23h puis 2025-09-29 00h→08h | ~16 h de coupure | 2 823 puis 8 914 |
| 2026-03-10 01h→09h | 9 h consécutives vides | 9 291 |
| 2025-11-21 05h→07h | 3 h consécutives vides | 18 571 |

La journée du **2025-06-22 est le cas le plus net** : 48 transactions contre
~15 000 attendues, soit 0,3 % du volume normal. La fiche de qualité indique
« 0 jour sans aucune transaction » — c'est exact au sens littéral, mais cette
journée est à toutes fins pratiques une journée blanche.

Les autres heures vides isolées (04h à 07h, une heure à la fois, sur des
journées par ailleurs normales) sont plus probablement du bruit de faible
activité nocturne que des incidents. À trancher à l'étape 4.9.
