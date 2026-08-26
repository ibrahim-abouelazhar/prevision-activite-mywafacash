# Référentiel versionné des anomalies (P5-C2)

## 1. Pourquoi ce référentiel existe

Une divergence a été identifiée entre entraînement et inférence :

```
ENTRAÎNEMENT                          INFÉRENCE (avant P5-C2)
période historiquement non fiable     même période historique
        ↓                                     ↓
nb_transactions = pd.NA               valeur brute / 0 relue de la source
        ↓                                     ↓
les rolling ignorent l'observation    les rolling peuvent l'utiliser
```

Les périodes étaient déclarées dans `config/config.yaml`
(`anomalies.periodes_suspectes`) et appliquées par
`src.data.aggregation.appliquer_masque_anomalies`, sur le seul chemin
d'entraînement. Le chemin d'inférence n'avait aucun accès à cette information.

P5-C2 extrait cette connaissance dans une **source unique versionnée**, sous
forme de **donnée** et non de constantes en dur — même statut que
`data/referentiel/tarification.csv` et `data/calendar/`.

> ⚠️ P5-C2 construit uniquement la brique « référentiel + chargement + masque +
> tests ». **L'intégration dans le predictor n'est pas faite** : ni
> `src/inference/predictor.py` ni `src/inference/features_inference.py` n'ont
> été modifiés. Le chemin d'entraînement continue de lire `config.yaml`.

## 2. Anomalie confirmée vs provisoire

| Statut | Signification | Masqué par défaut |
|---|---|---|
| `confirme` | Vérité métier établie, vérifiable indépendamment | **oui** |
| `provisoire` | Déduit de l'observation, en attente de confirmation IT | **non** |

Les **4 changements d'heure** sont `confirme` : ce sont des bascules légales
marocaines, déterministes et vérifiables au calendrier (voir
`reports/changement_heure.md`).

Les **36 périodes d'incident** de `config.yaml` (15 plateforme + 21 produit),
qui se déploient en **54 lignes** du CSV (15 + 39), sont `provisoire` : chacune
a été *déduite* d'un volume observé nul là où du volume était attendu, et porte
dans son motif la mention « provisoire, en attente confirmation IT ». Aucune
source interne ne les confirme.

> Attention à ne pas confondre les deux décomptes : **36 périodes** dans
> `config.yaml`, **54 lignes** dans le CSV, une ligne valant un couple
> (période, produit). Les deux chiffres sont exacts, à des granularités
> différentes. Aucun n'est à recopier : il se lit par `charger_anomalies()`.

> **Les incidents provisoires restent `provisoire` : leur statut n'est pas une
> vérité métier confirmée.** Ils sont néanmoins MASQUÉS à l'inference 15 min,
> non par choix métier mais par contrainte de cohérence : le modèle gelé
> `final_15min` a été entraîné avec ces périodes masquées. Voir
> `POLITIQUES_ANOMALIES_PAR_MAILLE` dans `src/data/anomalies.py`.

Promouvoir un incident de `provisoire` à `confirme` est une **décision métier**.
Elle se fait en éditant la colonne `statut` du CSV, jamais par du code.

Il n'existe volontairement que ces deux statuts : un troisième introduirait une
zone grise dont personne ne saurait dire si elle doit masquer ou non.

## 3. Structure du fichier

`data/referentiel/anomalies.csv` — une ligne = **une anomalie × un produit**.

| Colonne | Description |
|---|---|
| `type` | `changement_heure` \| `incident_plateforme` \| `incident_produit` |
| `date_debut` | Premier jour concerné, ISO `AAAA-MM-JJ` |
| `slot_debut` | Premier créneau concerné, **borne incluse**, convention 1-96 |
| `date_fin` | Dernier jour concerné |
| `slot_fin` | Dernier créneau concerné, **borne incluse** |
| `produit` | Libellé exact du panel, ou `*` pour toute la plateforme |
| `statut` | `confirme` \| `provisoire` |
| `motif` | Justification et source, repris tel quel de `config.yaml` |

Une entrée `config.yaml` portant N produits devient N lignes ici. Les 40
périodes se déploient ainsi en **58 lignes** :

| Type | Périodes | Lignes | Statut |
|---|---|---|---|
| `changement_heure` | 4 | 4 (`*`) | `confirme` |
| `incident_plateforme` | 15 | 15 (`*`) | `provisoire` |
| `incident_produit` | 21 | 39 | `provisoire` |
| **Total** | **40** | **58** | |

Le CSV a été **généré depuis `config.yaml`**, pas ressaisi : aucune période n'est
inventée ni perdue (vérifié par
`test_referentiel_reproduit_la_config_sans_perte_ni_invention`).

## 4. Fonctionnement du masque

Module : `src/data/anomalies.py`.

```python
from src.data.anomalies import charger_anomalies, appliquer_masque_anomalies

anomalies = charger_anomalies()                       # data/referentiel/anomalies.csv
panel = appliquer_masque_anomalies(panel, anomalies)  # statuts_actifs={"confirme"}
```

`charger_anomalies` valide colonnes obligatoires, format des dates, plage des
slots, `date_fin` ≥ `date_debut`, `slot_fin` ≥ `slot_debut` à l'intérieur d'une
journée, statuts et types connus, produit non vide, doublons stricts. Elle
retourne une table triée de façon déterministe : le même fichier, quel que soit
l'ordre de ses lignes, produit la même sortie.

`appliquer_masque_anomalies` :

- opère par **produit × période temporelle**, `*` désignant tous les produits ;
- met `nb_transactions` à `pd.NA` (**jamais** à zéro : un zéro est une absence
  réelle d'activité, un `NA` est une valeur inconnue) ;
- pose `donnee_suspecte = True` comme trace du masque ;
- **ne supprime aucune ligne** et **ne modifie aucune autre colonne** ;
- expose `statuts_actifs`, par défaut `{"confirme"}`.

Pour appliquer aussi les provisoires, il faut le demander explicitement :

```python
appliquer_masque_anomalies(panel, anomalies, statuts_actifs={"confirme", "provisoire"})
```

## 5. Anomalie historique vs cible future

Le référentiel décrit des **observations passées non fiables**. Il ne dit rien
du futur.

Une ligne dont la cible est déjà `pd.NA` est une **ligne de prévision** : sa
valeur est inconnue pour une tout autre raison (elle n'a pas encore eu lieu).
Le masque la laisse intacte et ne la marque **jamais** `donnee_suspecte`, même
si elle tombe dans une période d'anomalie déclarée — un 2026-02-15 futur reste
une ligne à prédire, pas une anomalie historique.

Aucune ligne future n'est supprimée. Test :
`test_ligne_future_ni_supprimee_ni_marquee`.

## 6. Compatibilité avec l'entraînement

Vérifiée sur les **2 530 368 lignes réelles** de `data/processed/panel_15min.parquet` :

| Mécanisme | Créneaux à `NA` |
|---|---|
| Ancien (`aggregation.appliquer_masque_anomalies` + `config.yaml`, 40 périodes) | 10 683 |
| Nouveau, `statuts_actifs={"confirme", "provisoire"}` | 10 683 |
| `statuts_actifs={"confirme"}` seul | 736 |

Les deux premiers masques sont **identiques observation par observation** (test
`test_equivalence_avec_le_masque_d_entrainement_sur_donnees_reelles`). Aucune
divergence à documenter.

Les 736 créneaux du masque par défaut = 4 dates × 4 créneaux (9→12) × 46
produits : exactement les changements d'heure.

### 6.1 Arbitrage rendu (audit P5) : la politique suit la MAILLE

L'arbitrage annoncé ci-dessus est tranché. La politique d'inference n'est plus
une constante unique : elle est choisie selon la **maille du modèle gelé servi**,
et elle CONSTATE ce que ce modèle a réellement vu à l'entraînement.

| Maille | Entraînement observé | Inference | Où |
|---|---|---|---|
| `15min` | masque `config.yaml`, 10 683 créneaux | `{"confirme", "provisoire"}` | `POLITIQUES_ANOMALIES_PAR_MAILLE` |
| `heure` | **aucun masque** | `frozenset()` | idem |

C'est la ligne « 10 683 = 10 683 » du tableau ci-dessus qui justifie le choix
`{"confirme", "provisoire"}` en 15 min : c'est la seule combinaison de statuts
qui reproduit le masque d'entraînement, observation par observation.

**Pourquoi `heure` ne masque rien.** Ce n'est pas un oubli. Dans
`build_features._appliquer_masque`, la maille horaire ne masque rien et délègue
à la ré-agrégation, censée propager les `pd.NA` depuis le panel 15 min ; or la
ré-agrégation relit `data/processed/panel_15min.parquet`, qui est **persisté
avant masque** (0 valeur inconnue). Aucun `NA` n'avait donc à être propagé, et
`features_horaire.parquet` porte de fait **0 cible masquée**. Le modèle
`final_heure` a appris sur les créneaux d'anomalie, changements d'heure
`confirme` compris.

Masquer à l'inference horaire introduirait donc des `pd.NA`, donc des lags et
rolling, que le modèle gelé n'a jamais rencontrés. **Ne pas « corriger » ce
`frozenset()` vide sans régénérer les features horaires ET réentraîner
`models/final_heure.txt`.** Verrouillé par
`tests/test_anomalies_politique_maille.py`.

### 6.2 Source unique : bascule PRÉPARÉE, non effectuée

Le pipeline d'**entraînement** continue de lire `config/config.yaml`
(`anomalies.periodes_suspectes`) via `src.data.aggregation`. Il n'a **pas** été
basculé sur `anomalies.csv`, décision délibérée : les deux sources décrivent
aujourd'hui le même masque (10 683 créneaux, équivalence prouvée), mais
rebrancher le pipeline imposerait de régénérer les features et de réentraîner
les modèles gelés — hors périmètre.

L'architecture est en place pour la bascule : `anomalies.csv` est déjà la source
unique de tout le chemin d'**inference**. Le jour d'une régénération des
modèles, il restera à faire pointer `build_features` sur `charger_anomalies()`
et à supprimer le bloc `anomalies.periodes_suspectes`.

## 7. Maintenance du référentiel

1. **Ajouter une anomalie** : ajouter une ligne au CSV, avec un `motif` explicite
   citant sa source. Statut `provisoire` par défaut.
2. **Confirmer une anomalie** : passer `statut` à `confirme`, et indiquer dans
   `motif` **qui** l'a confirmée et **quand**. Jamais automatiquement.
3. **Anomalie multi-produits** : une ligne par produit ; `*` uniquement pour un
   incident dont la portée plateforme est démontrée.
4. **Créneaux nocturnes** : ils ne sont volontairement pas masqués, même lorsque
   l'incident se poursuit d'une journée sur l'autre. À 3 h du matin l'activité
   attendue est proche de zéro : un 0 observé y est la valeur correcte, panne ou
   non. Cette convention est héritée de `config.yaml` et doit être conservée.
5. Toute modification est **versionnée dans git** et relue comme du code.

## 8. Points ouverts

- **Double source de vérité temporaire** : `config.yaml` reste la source du
  chemin d'entraînement, le CSV n'alimente encore rien en production. La bascule
  et la suppression du bloc `anomalies.periodes_suspectes` relèvent d'une étape
  ultérieure.
- **Confirmation IT des 36 périodes d'incident** : en attente. Elle ne change
  rien à la politique d'inference, désormais alignée sur l'entraînement par
  maille ; elle ne ferait que promouvoir le statut de `provisoire` à
  `confirme`.
- Le commentaire de `config/config.yaml` annonce « 14 entrées » d'incidents
  plateforme alors qu'il y en a **15** (l'entrée `2025-08-30` est placée après
  l'en-tête de la section produit). Le décompte réel fait foi ; le commentaire
  n'a **pas** été corrigé, aucune modification de `config.yaml` n'entrant dans le
  périmètre de P5-C2.
