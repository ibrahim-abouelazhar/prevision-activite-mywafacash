# Contrat du moteur d'inference (etape P1)

Ce document decrit **l'interface** du futur predicteur, pas son implementation.
A l'etape P1, aucun modele n'est charge et aucune prevision n'est produite.

Code : [src/inference/](../src/inference/) — tests : [tests/test_inference_contrat.py](../tests/test_inference_contrat.py)

## Ou se place le predicteur

```
base de donnees -> table agregee -> features -> [ REGISTRE DE ROUTAGE -> PREDICTEUR ] -> table de previsions -> dashboard
```

Le registre de routage ([config/routage_produits.yaml](../config/routage_produits.yaml),
lu par [src/models/routage.py](../src/models/routage.py)) reste la **seule source de verite**
sur la strategie d'un produit. Le contrat d'inference ne la duplique pas : il
importe `STRATEGIES_AUTORISEES` et `ProduitInconnu` depuis le registre.

## Qu'est-ce qu'une `DemandePrevision` ?

Une **cle**, pas un porteur de donnees : le produit et l'instant du creneau a
prevoir.

| champ | type | role |
|---|---|---|
| `produit` | `str` | libelle exact du registre |
| `instant` | `pd.Timestamp` | debut du creneau (`slot_start`) |
| `horizon` | `int` (defaut 1) | creneaux d'avance, a la maille du produit. **V1 : seule la valeur 1 est acceptee** (voir ci-dessous) |
| `contexte` | `dict \| None` | informations d'execution, reservees a P2+ |

Elle ne contient **ni la strategie ni la maille** : les recopier permettrait de
formuler une demande qui contredit le registre. Le predicteur les resout lui-meme.
Elle ne contient pas non plus les features ML : elles sont construites en amont
par `src.features` et passees separement a `predire()`.

## Qu'est-ce qu'un `ResultatPrevision` ?

Quatre niveaux d'information, volontairement separes :

| niveau | champs |
|---|---|
| identite | `produit`, `instant` |
| routage | `strategie_code`, `maille` |
| resultat | `prediction` |
| etat | `statut`, `message` |

## Quelle difference entre `0` et aucune prevision ?

C'est le point central du contrat.

* `prediction = 0.0` — une **activite prevue nulle**. C'est une valeur
  consommable : le tableau de bord l'affiche, l'evaluation la compare au reel.
* `prediction = None` — **aucune prevision n'a ete produite**. Les 25 produits
  hors perimetre sont dans ce cas.

L'invariant est verifie a la construction, pas laisse a la discipline de
l'appelant :

> `prediction` est renseignee **si et seulement si** `statut == "ok"`.

Construire un `hors_perimetre` avec `prediction = 0.0` leve une `ValueError`.
Construire un `ok` sans valeur aussi. De plus, tout statut different de `ok`
exige un `message` non vide : une absence de prevision n'arrive jamais muette.

## Quels sont les statuts ?

Ensemble ferme (`STATUTS_RESULTAT`) :

| statut | situation | `prediction` |
|---|---|---|
| `ok` | prevision produite | valeur numerique |
| `hors_perimetre` | produit connu, Classe 3 / eteint | `None` |
| `produit_inconnu` | produit absent du registre | `None` |
| `historique_insuffisant` | anteriorite < 28 jours | `None` |
| `donnees_invalides` | grille temporelle / identite non conformes | `None` |
| `features_invalides` | vecteur de features non conforme au modele | `None` |
| `erreur_prediction` | incident technique | `None` |

## Quelles erreurs sont prevues ?

Regle de partage : **un etat metier prevu ressort en statut ; un etat non prevu
du dispositif se leve.** Une erreur technique n'est jamais deguisee en
prevision nulle.

```
PredictionError            (racine du moteur)
   |- HistoriqueInsuffisant
   |- DonneesInvalides
   |- FeaturesInvalides
   `- ErreurPrediction

ProduitInconnu             (reexportee du registre ; herite de KeyError)
```

`ProduitInconnu` n'herite **pas** de `PredictionError`, deliberement : le rejet
d'un produit absent du referentiel amont ne doit pas etre avale par un
`except PredictionError` pose autour d'une boucle de batch. Un appelant qui
veut couvrir les deux ecrit `except (PredictionError, ProduitInconnu)`.

Les cas « historique insuffisant », « donnees invalides » et « features
invalides » sont attendus en exploitation : ils ressortent **en statut** dans
`predire()`, pour que le batch puisse les traverser. Les exceptions existent
pour les appelants unitaires qui veulent un echec franc.

## Interface publique

```python
class Predicteur:
    def __init__(self, entrees: dict[str, EntreeRoutage] | None = None) -> None: ...

    def predire(
        self, demande: DemandePrevision, features: pd.DataFrame | pd.Series | None = None
    ) -> ResultatPrevision: ...

    def predire_lot(
        self, demandes: Iterable[DemandePrevision], features: pd.DataFrame | None = None
    ) -> list[ResultatPrevision]: ...

    def strategie_de(self, produit: str) -> EntreeRoutage: ...


def produits_servis(entrees: dict[str, EntreeRoutage] | None = None) -> Sequence[str]: ...
```

Une **classe** plutot qu'une fonction : les deux modeles LightGBM ne doivent
etre charges qu'une fois pour tout le batch. `predire_lot` renvoie un resultat
par demande, dans l'ordre d'entree, **y compris pour les produits hors
perimetre** — le lot est complet et auditable, il ne filtre rien silencieusement.
Seule difference de contrat entre les deux methodes : un produit inconnu leve
dans `predire()` et ressort en statut `produit_inconnu` dans `predire_lot()`,
parce qu'un batch ne peut pas s'interrompre sur un produit.

## Laisse aux etapes suivantes

| etape | contenu |
|---|---|
| P2 | resolution du routage, dispatch par strategie, `produits_servis` |
| P3 | chargement des deux modeles LightGBM, branche ML |
| P4 | regles gelees de Classe 2 (`regle_paie`, `mm7`, `mm56`) |
| P5 | alimentation en features, seuil reel d'historique par strategie |
| P6 | batch des 46 produits, ecriture de la table de previsions |
| P7 | exposition API / tableau de bord |

---

# P4 — Regles gelees de la Classe 2

Trois produits sont servis sans aucun modele ML, par des regles **deja validees
et gelees** par le projet. `src/inference/regles.py` est une **facade** : elle
delegue a `validate_subgroup_B` et `validate_retour_cash_express`, sans
recopier ni reecrire la moindre formule.

| Produit | Strategie | Fonction gelee | Historique minimum |
|---|---|---|---:|
| Virement recu | `regle_paie` | `B.regle_paie_mensuelle` | 93 j |
| Annulation cash express | `mm7` | `B.regle_moyenne_mobile` | 7 j |
| Retour Cash Express | `mm56` | `R.MM56_CONVENTION_GELEE` (glissante) | 56 j |

## Semantique de la maille `jour`

Le contrat P1 est **inchange**. `instant` et `horizon` se lisent au grain jour
en gardant leur sens d'origine :

    instant   = minuit du jour d'origine de la prevision
    horizon   = nombre de JOURS d'avance (1 = lendemain)
    jour vise = instant + horizon jours

« Je veux la prevision du jour J » se demande donc avec `instant = J - horizon`,
c'est-a-dire `instant = J - 1 jour` puisque V1 est verrouillee a `horizon = 1`.
Un `instant` portant une heure non nulle est **refuse** (`donnees_invalides`)
plutot qu'arrondi : arrondir ferait servir une prevision journaliere sous une
identite intra-journaliere.

## Horizon supporte — V1 : `horizon = 1` uniquement (P5-F)

> **V1 : le predicteur supporte uniquement `horizon = 1`.**

`DemandePrevision` **refuse a la construction** toute autre valeur, avec une
`ValueError` qui nomme explicitement la seule valeur admise. Le champ reste dans
le contrat — il fait partie de la signature du predicteur — mais son domaine est
reduit au singleton `{1}`, expose par la constante `src.inference.types.HORIZON_SUPPORTE`.

| valeur | comportement |
|---|---|
| `1` | acceptee |
| `0`, `2`, `3`, ... | refusee (`ValueError`) |
| valeur negative | refusee (`ValueError`) |
| non entier (`1.0`, `"1"`) | refusee (`TypeError`, contrat P1 inchange) |

**Pourquoi une limite, et pourquoi elle n'est pas contournable.** Ce n'est pas
une limite d'implementation mais une limite de **validation** : modeles LightGBM,
regles gelees de Classe 2 et baselines ont tous ete evalues a t+1 et a rien
d'autre. Servir un autre horizon rendrait un nombre plausible mais jamais mesure.

Le contournement naturel — decomposer `horizon = 2` en deux appels a
`horizon = 1` — est **faux et n'est pas implemente** : la prevision de t+1 n'est
pas une observation, et les lags de t+2 seraient alors nourris de valeurs
inventees. Le message de refus le dit, pour qu'il ne soit pas reimplemente de
bonne foi en aval.

## Couverture du calendrier — deduite du referentiel (P5-F)

La plage calendaire servable n'est **codee nulle part en Python**. Elle est
calculee a partir des dates reellement presentes dans les deux CSV declares en
configuration (`data/calendar/feries_civils.csv`, `feries_religieux.csv`) :

    dates du referentiel  ->  bornes par origine  ->  borne prudente

* `src.calendar.calendrier_maroc.couverture_par_origine` rend `(min, max)` **par
  origine** (`civil`, `religieux`) ;
* `fin_couverture_prudente` rend le **minimum des bornes hautes**.

**Pourquoi le minimum et non le `max` global.** Les deux calendriers ne se
prolongent pas au meme rythme, pour une raison de fond : les fetes civiles sont a
date fixe et s'ecrivent des annees a l'avance, les fetes religieuses sont mobiles
et datees a l'observation. Un `max` pris sur la concatenation serait porte par le
seul calendrier civil et declarerait couverts des jours ou aucune date religieuse
n'est connue — precisement le silence que le controle existe pour empecher.

Couverture au moment de la redaction : **du 2025-01-01 au 2026-08-26**, la borne
haute etant celle du calendrier religieux (le civil va jusqu'au 2026-11-18).
Ces valeurs sont **constatees**, pas configurees : elles bougeront d'elles-memes
quand le CSV sera prolonge.

`src.inference.features_inference.controler_couverture_calendaire` compare le jour
de l'instant demande a ces bornes et rend `(couvert, message)`. Hors couverture,
le constat remonte dans `RapportFeatures` et dans le journal (`logger.warning`).
**Il ne declenche pas de refus** : voir la decision metier en attente ci-dessous.

### Maintenance : ajouter une nouvelle annee

1. ouvrir `data/calendar/feries_religieux.csv` (ou `feries_civils.csv`) ;
2. ajouter une ligne par evenement, schema `nom;date_debut;date_fin;type;source` ;
3. enregistrer.

**Aucune modification de code Python n'est necessaire.** La couverture s'etend
automatiquement au prochain chargement du referentiel.

## Historique minimum — par strategie, jamais global

`HISTORIQUE_MINIMUM_JOURS = 28` du predicteur concerne le pipeline de features
**ML** et ne gouverne aucune regle. Chaque strategie porte son besoin dans
`regles.HISTORIQUE_MINIMUM`, avec deux seuils distincts :

* `jours_calculables` — en deca, la formule rend `NaN` par construction ;
* `jours_contractuels` — profondeur exigee avant de **servir** la valeur.

Les deux coincident pour `mm7` et `mm56` (`min_periods=fenetre`). Ils divergent
pour `regle_paie` : la formule tolere 1 jour (`min_periods=1`), mais servir une
« mediane des 3 derniers evenements de paie » sans 3 evenements connus n'aurait
pas de sens operationnel — d'ou 93 jours (3 x 31).

## Anti-fuite

Double garantie. Les regles gelees sont deja en passe strict (`shift(1)` avant
`rolling`) ; la facade **tronque en plus l'historique a `t - 1`** avant de les
appeler, de sorte que la valeur predite n'est meme pas presente dans la serie
soumise.

## Reference

Le predicteur reproduit les **213 previsions publiees** du test scelle
(`data/processed/evaluation_finale_classe2_predictions.csv`) a la precision
flottante (ecart max 5,7e-14). La production sert donc exactement la strategie
qui a ete evaluee.

## Points reportes a P5

* **Adaptateur BD -> historique journalier.** La facade attend un DataFrame
  `(produit, date, nb_transactions)`, `date` en `datetime64[ns]` a minuit,
  une ligne par (produit, jour). L'historique est **injecte** au constructeur ;
  brancher la source reelle est le sujet de P5.
* **Fraicheur de l'historique.** Rien ne verifie aujourd'hui que l'historique
  injecte va bien jusqu'a `date - 1`. Une donnee en retard produit une
  prevision silencieusement calculee sur une fenetre plus ancienne. A traiter
  en P5, avec la source de donnees.

## Decision metier en attente — convention du vendredi (`regle_paie`)

La convention gelee reporte l'evenement au **lundi ouvre suivant** quand le
dernier jour ouvre du mois est un vendredi. Le test scelle a montre que cette
convention **echoue sur le seul cas reellement teste** (2026-06-01 : 98 692
prevu contre 1 535 observe). Elle est implementee **telle quelle**, sans
correction — la convention exacte de l'emetteur n'est pas documentee.

> **Decision necessaire avant mise en production.** Question a l'encadrant /
> a l'emetteur ; aucune correction ne doit etre inventee cote code.
