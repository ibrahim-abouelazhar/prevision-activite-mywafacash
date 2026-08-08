# Référentiel calendaire marocain — sources et niveaux de confiance

> **Ce référentiel n'est pas définitif.** Le plan de travail 1.5 impose sa
> validation par l'encadrant à partir d'une source officielle (Bulletin officiel,
> circulaires du Ministère de l'Intérieur). Le présent document est une version
> **corrigée et argumentée**, pas une référence faisant autorité. Chaque date
> incertaine est signalée ci-dessous.

## 1. Schéma des deux fichiers

Les deux fichiers partagent exactement le même schéma, séparateur `;`, encodage
UTF-8, **sans ligne de commentaire** (une ligne `#` avant l'en-tête serait prise
pour l'en-tête par un `read_csv` naïf — c'était le cas de la version précédente) :

| Colonne | Description |
|---|---|
| `nom` | Libellé de l'événement |
| `date_debut` | Date ISO `YYYY-MM-DD` |
| `date_fin` | Date ISO `YYYY-MM-DD`. Égale à `date_debut` pour un événement d'un jour |
| `type` | `ferie_chome` \| `periode` \| `evenement` |
| `source` | Référence de la source, par ligne |

Le format intervalle est imposé par le Ramadan, qui est une période et non une
date. Il évite d'avoir deux structures à gérer à l'étape 5.4.

### Valeurs de `type`

- **`ferie_chome`** — jour non travaillé, effet fort et immédiat sur l'activité.
- **`periode`** — période à effet comportemental sans être chômée (Ramadan :
  décalage des horaires, pas d'arrêt de l'activité).
- **`evenement`** — journée particulière non chômée. **Aucune ligne de ce type
  aujourd'hui** (voir §5).

## 2. Méthode de vérification

Trois sources croisées, dans cet ordre de priorité :

1. **`holidays.Morocco` (version 0.102)**, déjà présent dans `requirements.txt`.
   Réserve majeure : les dates islamiques y sont **estimées par calcul
   astronomique**, alors que le Maroc les fixe par **observation lunaire**. Un
   écart d'un jour est fréquent et attendu.
2. **Volumes réels de `data/processed/panel_15min.parquet`** — 18 mois de
   transactions. Pour chaque date candidate, ratio du volume journalier à la
   médiane des 8 mêmes jours de semaine voisins (±4 semaines). Un jour chômé
   produit un creux net. Le produit `Virement reçu` est **exclu** de ce calcul :
   c'est un batch nocturne qui écrase le signal client (voir `reports/synthese_4a.md`).
3. **Cohérence avec les bascules horaires** (`reports/changement_heure.md`) : le
   Maroc revient à GMT+1 le dimanche suivant l'Aïd al-Fitr. Les deux bascules
   observées dans les données (2025-04-06 et 2026-03-22) constituent une
   confirmation **indépendante** des dates d'Aïd al-Fitr.

## 3. Divergences avec `holidays.Morocco` — toutes tranchées par les volumes

`holidays` s'est révélé **systématiquement en avance d'un jour** sur les dates
islamiques 2025 et sur Yennayer les deux années. Dans chaque cas, le creux de
volume tombe sur la date du référentiel, pas sur celle de la bibliothèque.

| Événement | `holidays` | Référentiel retenu | Ratio de volume à la date retenue | Verdict |
|---|---|---|---|---|
| Yennayer 2025 | 13/01 | **14/01** | 0,75 (le 13 : 0,84) | Référentiel |
| Yennayer 2026 | 13/01 | **14/01** | 0,59 (le 13 : 1,08) | Référentiel |
| Aïd al-Fitr 2025 | 30-31/03 | **31/03 – 01/04** | 0,23 et 0,37 (le 30 : **1,67**, pic de veille) | Référentiel |
| Aïd al-Adha 2025 | 06-07/06 | **07/06 – 08/06** | 0,24 et 0,65 (le 06 : **1,86**, pic de veille) | Référentiel |
| Aouel Moharram 2025 | 26/06 | **27/06** | 0,39 (le 26 : 0,95) | Référentiel |
| Aïd al-Mawlid 2025 | 04-05/09 | **05/09** | 0,47 (le 04 : **2,35**, pic de veille) | Référentiel |
| Aïd al-Fitr 2026 | 20-21/03 | **20/03 – 21/03** | 0,54 et 0,39 | Concordance |
| Aïd al-Adha 2026 | 27-28/05 | **27/05 – 28/05** | 0,20 et 0,23 | Concordance |
| Aouel Moharram 2026 | 16/06 | **17/06** | 0,57 (le 16 : 0,85) | Référentiel |

Le motif est net et cohérent : là où `holidays` place le premier jour de fête,
les données montrent un **pic de veille de fête** (achats, retraits), et le creux
tombe le lendemain. C'est la signature attendue d'un décalage d'un jour entre
calcul astronomique et observation lunaire marocaine.

## 4. Corrections apportées à la version précédente

| Correction | Motif |
|---|---|
| **Schéma harmonisé** sur les deux fichiers | Ils avaient deux structures différentes (`jour,mois,nom` contre `annee,evenement,date_debut,date_fin,principal`), séparateur `,` alors que les commentaires annonçaient `;` |
| **Lignes de commentaire supprimées** | Un `#` avant l'en-tête était pris pour l'en-tête par `read_csv` sans `comment="#"` |
| **`31 octobre — Férié national` supprimé** | N'existe pas au calendrier marocain, absent de `holidays`. Le creux observé (0,80) s'explique par un effet de fin de mois, pas par un jour chômé |
| **Fériés civils matérialisés année par année** | La version précédente ne stockait que `(jour, mois)` : aucune date réelle, donc aucune couverture d'année vérifiable |
| **`aid_fitr 2026-03-23` retiré** | Voir §5 |
| **Aïd al-Mawlid 2026 ajouté** | Absent de la version précédente |
| **Colonne `principal` supprimée** | Sémantique non documentée, remplacée par `type` |

## 5. Points incertains — à trancher avec l'encadrant

### 5.1 Le 23 mars 2026 (confiance : **faible**, ligne retirée)

La version précédente déclarait une seconde ligne `aid_fitr` le 2026-03-23 avec
`principal=False`, interprétée comme un congé exceptionnel. **Les données ne la
soutiennent pas** :

| Date | Jour | Ratio |
|---|---|---|
| 2026-03-20 | vendredi | 0,54 ← Aïd |
| 2026-03-21 | samedi | 0,39 ← Aïd |
| 2026-03-23 | lundi | 0,67 |
| 2026-03-24 | mardi | 0,71 |

Le 23 et le 24 mars sont **au même niveau**. Si le 23 avait été chômé et pas le
24, on attendrait un écart net entre les deux. Le creux résiduel s'explique par
la reprise progressive après l'Aïd. **La ligne a été retirée** ; à réintroduire
si une source officielle atteste d'un jour de récupération.

### 5.2 Durée d'Aïd al-Mawlid (confiance : **moyenne**)

Retenu à **1 jour** (2025-09-05). `holidays` en déclare 2 (04-05/09). Le
lendemain de la date retenue, 2025-09-06, est un **samedi** au ratio 1,20 —
aucun creux. Deux lectures possibles : soit le Maroc n'a chômé qu'un jour, soit
le second jour tombait un samedi et son effet est noyé. Non tranchable sur une
seule occurrence dans l'historique.

### 5.3 Marche Verte 2025 (confiance : **moyenne**)

Le 2025-11-06 est un férié officiel confirmé par `holidays`, mais son ratio de
volume est de **1,13** — aucun creux, voire une légère hausse. Conservé comme
`ferie_chome` sur la foi de la source, mais **cet écart mérite une explication**
(peut-être un rattrapage de batch le même jour). À examiner à l'étape 4.7.

### 5.4 Aïd al-Mawlid 2026 (confiance : **faible**)

Le 2026-08-26 est **hors de la période des données** (qui s'arrête au
2026-07-27) : aucune vérification empirique n'est possible. La date est celle de
`holidays` (25-26/08) décalée selon le motif d'écart constaté en 2025. **À
remplacer par la date officielle dès qu'elle est connue.**

### 5.5 Bornes exactes du Ramadan (confiance : **moyenne**)

Les dates de début sont celles du référentiel initial, non vérifiables par les
volumes (le début du Ramadan n'est pas un jour chômé : ratios 0,84 en 2025 et
0,68 en 2026, sans creux net). Elles sont en revanche **cohérentes avec les
dates d'Aïd al-Fitr retenues**, qui sont, elles, solidement établies : le
Ramadan se termine la veille de l'Aïd, ce que les deux lignes respectent.

## 6. Périmètre temporel

Les fichiers couvrent les **années civiles 2025 et 2026 complètes**, et non
seulement la période des données (2025-01-01 → 2026-07-27). Les dates postérieures
au 27 juillet 2026 sont marquées `hors periode des donnees` dans la colonne
`source` : elles ne rencontreront aucune ligne du panel actuel, mais évitent
d'avoir à reprendre le référentiel dès que l'historique s'allongera.

## 7. Ce qui n'est **pas** dans ce référentiel

Les **quatre journées de bascule horaire** (2025-02-23, 2025-04-06, 2026-02-15,
2026-03-22) ne figurent volontairement dans aucun des deux fichiers. Ce ne sont
ni des fériés ni des périodes : ce sont des journées dont la grille de 96 créneaux
est fausse. Elles relèvent du mécanisme `anomalies.periodes_suspectes` de
`config/config.yaml`. Voir `reports/changement_heure.md`, décision en attente.
