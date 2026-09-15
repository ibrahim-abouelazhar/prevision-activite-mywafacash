# Référentiels de données

Fichiers de référence versionnés, au même statut que `data/calendar/` : ce sont
des **données**, pas des constantes dans le code.

## `tarification.csv`

Périodes de gratuité et de facturation des produits qui portent des frais que
l'entreprise supprime périodiquement. Pendant la gratuité les clients consomment
massivement ; au retour des frais l'activité retombe.

| Colonne | Description |
|---|---|
| `produit` | Libellé exact, tel qu'il figure dans le panel |
| `date_debut` | Premier jour du régime, ISO `AAAA-MM-JJ` |
| `date_fin` | Dernier jour du régime. **Vide = régime en cours** |
| `regime_tarifaire` | `frais_nuls` \| `frais_normaux` |

Les **41 autres produits** ne figurent pas dans ce fichier : ils reçoivent
`sans_objet` par défaut. Les lister n'apporterait rien et alourdirait la
maintenance.

### ⚠️ Dates de bascule INFÉRÉES, non fournies

Aucune de ces cinq dates ne provient d'une source interne. Elles sont **déduites
de l'effondrement observé du volume** et doivent être confirmées par le métier.

| Produit | Bascule retenue | Méthode |
|---|---|---|
| Micro Paiement - Paiement commerçant (Émission, Réception) | **2025-10-26** | rupture de médiane journalière détectée en 4b (107,5 → 1,0) |
| Paiement Commerçant (emission, réception) | **2025-11-16** | idem |
| Paiement Télecom | **2025-09-23** | idem |

La méthode par fenêtre glissante de 28 jours donnait des dates plus tardives
(2025-11-30 pour Micro Paiement) : elle retarde structurellement la détection de
plusieurs semaines. La rupture de médiane est plus proche de l'événement réel.

**Ce ne sont ni des naissances ni des extinctions.** Ces produits ne doivent
donc recevoir :

- **aucun masque d'anomalie** — c'est un phénomène métier réel, pas un incident
  technique ;
- **aucune troncature de cycle de vie** — le produit n'est pas mort ; trois des
  cinq émettent encore au 2026-07-23 ;
- **aucun `actif_en_test = False`** — ils sont actifs en test, à bas niveau.

### Cas non tranché : `Paiement Télecom`

Sa dernière transaction date du **2025-11-29**, sans résidu ensuite —
contrairement aux quatre autres qui continuent d'émettre. Deux lectures
possibles, à départager côté métier :

- retrait de service pur et simple ;
- retour des frais suivi d'une demande tombée à zéro.

En attendant, **aucune troncature ne lui est appliquée non plus**, et le point
reste ouvert.

## Variables dérivées (étape 5.5)

| Variable | Type | Définition |
|---|---|---|
| `regime_tarifaire` | catégorielle | `frais_nuls`, `frais_normaux`, `sans_objet` |
| `jours_depuis_bascule` | continue | jours écoulés depuis le dernier changement de régime ; `NA` pour les produits `sans_objet` |

`jours_depuis_bascule` est indispensable : les volumes mensuels de Micro Paiement
(2025-10 : 3 156 → 2025-11 : 333 → 2025-12 : 9) montrent que la bascule est une
**rampe, pas une marche**. Les clients ne réagissent pas tous instantanément, et
un simple indicateur binaire ne capterait pas la décroissance.

## `anomalies.csv`

Periodes historiques dont les observations ne doivent pas etre utilisees
normalement pour construire les features (changements d'heure legaux, incidents
plateforme et produit). Genere depuis `config/config.yaml` ->
`anomalies.periodes_suspectes` : 40 periodes, 58 lignes (une ligne par produit).

Seuls les 4 changements d'heure sont `confirme` et masques par defaut. Les 36
incidents restent `provisoire` : conserves pour tracabilite, **non utilises par
defaut comme verite metier** tant que l'IT ne les a pas confirmes.

Chargement et masquage : `src/data/anomalies.py`, dont l'en-tete porte le detail
du referentiel et de la regle de masquage.

## `classes_evenements.csv`

Classe d'intensité de chaque événement calendaire, **constituée à partir des
ratios mesurés en 4.7** et non d'une typologie a priori. Voir l'en-tête du
fichier pour la méthode et les seuils.

## `produits.csv`

Correspondance `produit_id` -> `produit` pour les **46 produits** du panel.

| Colonne | Description |
|---|---|
| `produit_id` | Entier 1..46, **defini par le projet** (etape P8-1B) |
| `produit` | Libelle exact, tel qu'il figure au registre de routage |

### ⚠️ Identifiants DEFINIS par le projet, non decouverts dans la base

La future table SQL `monitoring_activite_produits` designe les produits par un
entier. En l'absence d'acces a la base reelle, ces identifiants ont ete **choisis
par le projet en accord avec l'encadrant**, et non releves dans une table source.

Ils ne sont donc **pas** un mapping constate. Ils sont neanmoins destines a etre
**conserves** lors de l'integration reelle : c'est la contrepartie de les avoir
definis nous-memes. Toute renumerotation cote base devra etre repercutee ici.

### Ordre retenu

Tri **lexicographique croissant** des 46 libelles du registre
`config/routage_produits.yaml`. Critere choisi parce qu'il est reproductible et
independant de l'ordre d'ecriture du YAML : deux relectures du registre rendent
le meme mapping.

Aucun libelle n'est renomme, reaccentue ni corrige — les fautes historiques
eventuelles (`Paiment facture`, casse irreguliere) sont conservees telles quelles,
sous peine de rompre la jointure avec le registre et le panel.

Chargement et controles : `src/data/referentiel_produits.py`, dont l'en-tete
porte le detail de la source SQL, du repli CSV et des controles appliques.
