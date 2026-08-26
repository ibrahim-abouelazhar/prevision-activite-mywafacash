# PREPARATION DE L'HISTORIQUE D'INFERENCE — INTEGRATION DU REFERENTIEL (etape P5-D)

Ce document decrit l'**orchestration** amont du moteur d'inference : comment on
passe de l'historique brut remonte par la base de donnees a un historique dont
on peut dire, avec preuve, qu'il est servable par le feature engineering.

Il complete `docs/preparation_historique.md` (P5-B, construction de la grille)
et `docs/referentiel_anomalies.md` (P5-C2, le referentiel lui-meme). Il ne les
remplace pas et n'en redefinit aucune regle.

Module : `src/inference/preparation.py`. Tests : `tests/test_inference_preparation.py`.

---

## 1. La chaine complete

```
    source historique (BD)
             |
             v
    [P5-B] construire_historique          grille temporelle complete, par produit
             |                            zeros fabriques, NA preserves,
             |                            rien avant la naissance du produit
             v
    [P5-C2] appliquer_masque_anomalies    observations couvertes par une entree
             |                            ACTIVE du referentiel -> pd.NA
             v
    [P5-D] controle de fraicheur          derniere observation FIABLE == t - 1 pas ?
             |
             v
    [P5-D] controle de profondeur         28 jours OBSERVABLES ?
             |
             v
    [P5-C] construire_features            lags, fenetres, calendrier
```

Point d'entree unique : `preparer_historique(table, maille, instant_prevu)`.
Elle rend `(grille_masquee, RapportPreparation)`.

---

## 2. L'ordre est une propriete de correction

Deux inversions seraient silencieuses, et toutes deux fausses.

**Le masque doit passer APRES la completion.** C'est la meme regle qu'a
l'entrainement, ou `src.data.aggregation.appliquer_masque_anomalies` porte la
consigne « A APPELER APRES `completer_grille`, jamais avant ». La raison est
mecanique : la completion applique `fillna(0)` sur la cible. Masquer d'abord
ferait ecraser par des zeros les `pd.NA` que le masque vient de poser. Le
referentiel serait lu, applique, puis annule — sans la moindre erreur.

**Les controles doivent passer APRES le masque.** Un incident confirme couvrant
les derniers creneaux ne se voit pas sur une grille non masquee : la fraicheur y
parait nominale alors que les valeurs de bord sont declarees non fiables.
Controler avant le masque repondrait a la mauvaise question.

---

## 3. Ce qui declenche un masquage — et ce qui n'en declenche pas

> **Une observation n'est pas consideree comme anormale en fonction de sa
> valeur. Elle est masquee uniquement lorsqu'elle est couverte par une anomalie
> active du referentiel.**

Aucune detection automatique n'existe dans ce module, et il ne doit jamais y en
avoir. Une valeur elevee, faible ou inhabituelle reste **telle quelle** : c'est
du signal, et les modeles ont ete entraines dessus. Le precedent est documente —
l'evenement de mars 2026 s'est revele etre un **batch reel**, et l'exclure du
train degradait le regime normal.

La source de verite est unique et versionnee :
`data/referentiel/anomalies.csv`.

---

## 4. Changements d'heure

> **Les changements d'heure sont geres par les entrees du referentiel ; aucune
> date n'est generee automatiquement.**

Ils sont traites **exactement** comme les autres anomalies : une entree
`type = changement_heure`, `produit = *`, `statut = confirme`. Le module ne
recalcule jamais une date a partir d'une regle calendaire, et n'a aucune
connaissance du droit applicable.

Consequence assumee : **si une annee ne porte aucune entree, aucun creneau n'est
masque pour cette annee.** Le module n'invente rien pour combler ce qu'il
croirait etre un oubli. Ajouter une bascule est une operation sur la **donnee**,
pas sur le code.

Le referentiel livre porte quatre bascules : `2025-02-23`, `2025-04-06`,
`2026-02-15`, `2026-03-22`, chacune sur les slots 9-12 (02:00-03:00).

Deux tests verrouillent ce comportement : l'un masque une bascule declaree,
l'autre couvre le **dernier dimanche de mars 2026** — date ou une regle
europeenne classique placerait une bascule — et exige que **rien** ne soit
masque, faute d'entree.

---

## 5. Confirme et provisoire

| statut | dans le referentiel | masque par defaut |
|---|---|---|
| `confirme` | oui | **oui** |
| `provisoire` | oui, pour tracabilite | **non** |

Le referentiel livre compte **4 confirmes** (tous des changements d'heure) et
**54 provisoires** (15 incidents plateforme, 39 incidents produit). Ces derniers
ont ete **deduits** d'un volume observe nul, jamais confirmes par l'IT : les
appliquer serait masquer 54 periodes sur une hypothese.

La politique est explicite et parametrable, jamais implicite :

```python
# defaut — seuls les confirmes
preparer_historique(table, "15min", t)

# activation EXPLICITE des provisoires : decision metier
preparer_historique(table, "15min", t,
                    statuts_actifs={"confirme", "provisoire"})
```

Le statut d'une entree n'est **jamais** modifie par le code. Promouvoir un
provisoire est une decision metier, prise dans le CSV.

---

## 6. Zeros et NA : trois absences, jamais confondues

| situation | valeur | marque `donnee_suspecte` |
|---|---|---|
| creneau sans transaction connue | `0` | non |
| observation declaree non fiable (referentiel) | `pd.NA` | **oui** |
| donnee retardee / inconnue de la source | `pd.NA` | non |
| avant la naissance du produit | *aucune ligne* | — |

Invariants verifies **a l'execution**, pas seulement testes :

* le masque ne supprime **aucune ligne** (cardinalite comparee avant/apres) ;
* le masque ne fait **jamais disparaitre** un `pd.NA` (le seul mouvement admis
  est `valeur -> NA`) ;
* aucun `NA -> 0` n'est applique apres masquage ;
* seule `nb_transactions` est modifiee — plus la colonne-trace
  `donnee_suspecte`.

La colonne `donnee_suspecte` distingue les deux causes de `NA`. P5-C ne la lit
pas (`_assembler` selectionne ses cinq colonnes), mais elle reste dans la grille
pour l'audit.

---

## 7. Controle de fraicheur

La politique n'est pas redefinie : c'est celle de P5-B, tolerance **zero
creneau**.

| `retard_creneaux` | lecture |
|---|---|
| `< 0` | la table depasse `t - 1 pas` -> **fuite** |
| `= 0` | nominal |
| `> 0` | retard |

Ce que P5-D **ajoute**, c'est la relecture **apres masque**. Un incident
confirme couvrant le bord droit rend `NA` des creneaux qui existaient : la
derniere observation **fiable** recule, alors que `max(slot_start)` n'a pas
bouge. Le rapport le signale explicitement.

En cas de retard, rien n'est fabrique : les creneaux manquants ne sont **pas**
completes a zero, et les creneaux masques ne sont **pas** demasques. Un retard
de collecte n'est pas une absence d'activite, et une valeur declaree non fiable
ne redevient pas fiable parce qu'elle serait commode.

---

## 8. Controle de profondeur — 28 jours **observables**

Ne pas confondre les deux nombres :

* **90 jours** = profondeur **recommandee au chargement** (`jours_recommandes`).
  C'est une marge, pas un seuil de refus.
* **28 jours** = profondeur **contractuelle ML** (`jours_contractuels`). En
  dessous : `HistoriqueInsuffisant`.

Le point delicat, et la raison pour laquelle P5-D ne reutilise pas tel quel le
`jours` de P5-B :

> **La presence de NA due aux anomalies ne compte pas comme des jours
> disponibles.**

`max(date) - min(date)` mesure la **largeur** de la fenetre, pas la matiere
qu'elle contient. Un produit dont l'historique s'etend sur 40 jours mais dont 20
sont masques afficherait 40 et passerait le seuil — alors que
`moy_meme_creneau_28j` serait calculee sur une fenetre a moitie vide. Le masque
de P5-D **cree precisement** cette situation.

`RapportPreparation.profondeur_observable` compte donc les creneaux
**renseignes** (ni NA de masque, ni NA de source), convertis en jours-equivalents
au prorata des creneaux d'une journee pleine. Un zero est renseigne : c'est une
observation, la plus frequente de toutes.

Un test verrouille le cas : etendue > 28 jours, 10 journees masquees,
profondeur observable < 28 -> `HistoriqueInsuffisant`.

---

## 9. Preparer et refuser sont deux responsabilites

`preparer_historique` **constate** et ne leve pas sur un historique court ou en
retard — comme P5-B. Le verdict est rendu par `exiger_historique_servable`.

Ce partage n'est pas cosmetique : un batch veut traverser un produit en defaut
sans s'arreter (il lira le rapport) ; un appel unitaire veut un echec franc (il
appellera la seconde fonction). Figer la politique dans la couche de donnees
retirerait ce choix a l'appelant.

```python
grille, rapport = preparer_historique(table, "15min", t)
for produit in produits:
    try:
        exiger_historique_servable(rapport, produit)
    except (HistoriqueInsuffisant, DonneesInvalides):
        continue          # le batch poursuit
```

---

## 10. Parite entrainement / inference

Test critique du cahier des charges. Un historique reel est passe dans les deux
chemins, pilotes par les **memes** entrees confirmees du referentiel :

* chemin entrainement : `completer_grille` + `appliquer_masque_anomalies` (config) ;
* chemin inference : `preparer_historique` (P5-D).

Resultat sur **5 696 creneaux** compares :

| controle | resultat |
|---|---|
| meme anomalie -> meme observation masquee | **identique** (8 / 8) |
| `NA` aux memes emplacements | **identique** |
| memes valeurs fiables -> inchangees | **identique** |

Aucune divergence. Le test est permanent
(`test_parite_masque_entrainement_vs_inference`), pas un controle ponctuel.

**Une difference de convention, sans effet ici.** Le masque d'entrainement porte
sur trois colonnes (`nb_transactions`, `montant_total`, `montant_moyen`) quand
celui d'inference ne touche que `nb_transactions`. C'est sans consequence : la
grille d'inference ne porte pas les colonnes de montant, et aucune feature du
contrat ne les utilise. Signale, non corrige.

---

## 11. Compatibilite avec les features

Les formules de `src/features` ne sont **pas modifiees**. La sortie de P5-D est
consommee telle quelle.

Verifie sur une grille contenant une journee entierement masquee, pour les six
features exigees — `lag_1`, `lag_96`, `lag_672`, `lag_1344`, `moy_672`,
`moy_meme_creneau_28j` :

* la cible masquee reste `NA` : aucune feature ne l'a comblee ;
* un lag pointant **dans** la journee masquee rend `NA` — `lag_96` (24 h) rend
  le lendemain integralement `NA` ;
* hors zone d'influence, les features restent calculees : le masque n'a pas
  contamine tout l'historique ;
* `lag_96` conserve sa semantique — 96 creneaux en arriere valent exactement
  24 heures, y compris a travers une journee masquee, puisque le masque change
  des **valeurs** et jamais la cardinalite.

C'est le comportement de l'entrainement, ou le masque precede aussi le feature
engineering.

---

## 12. Perimetre

Verifie sur les **46 produits** du registre de routage :

| classe | produits | traite par P5-D |
|---|---|---|
| Classe 1, sous-groupe A — `lgbm_15min` | 13 | oui, maille 15 min |
| Classe 1, sous-groupe C — `lgbm_heure` | 5 | oui, maille heure |
| Classe 2 — regles gelees | 3 | non (maille `jour`) |
| Classe 3 — hors perimetre | 25 | non |

Les 18 produits ML traversent la preparation et sont declares servables.

**Maille horaire.** Le referentiel raisonne en slots de 15 min (convention 1-96)
alors que la grille horaire porte `heure` (0-23). La translation `heure + 1` est
faite le temps de l'appel — la meme gymnastique que `_completer_un_produit` en
P5-B. Un test verifie qu'un slot 10 declare masque bien l'heure 9, et non une
autre : l'erreur inverse serait silencieuse.

---

## 13. Ce que P5-D ne fait pas

Aucun appel a LightGBM, aucune prevision, aucun `predire()` de strategie ML,
aucun batch, aucune table de previsions, aucune API. Aucun modele, aucune
formule de feature et aucun registre de routage n'a ete modifie.

---

## 14. Points restant a decider

* **Promotion des 54 provisoires.** Decision metier, en attente de confirmation
  IT. Le code est pret : `statuts_actifs={"confirme", "provisoire"}`.
* **Decision B-7** (heritee de P5-B) : les creneaux 9-12 des bascules doivent-ils
  valoir `0` ou `pd.NA` a l'entrainement ? P5-D applique `NA` cote inference,
  conformement au referentiel.
* **Panel d'entrainement non regenere.** `panel_15min.parquet` (ecrit le
  2025-08-04) contient **zero** valeur inconnue : les creneaux de bascule y
  valent `0`, alors que la specification dit `NA`. Constat herite de P5-B, hors
  perimetre ici, et **non corrige**.
