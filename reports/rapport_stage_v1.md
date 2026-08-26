# RAPPORT DE STAGE — VERSION 1

> **Statut de ce document.** Version 1 rédigée le 2026-08-17, à partir du dépôt
> `mywafacash_prevision_activite` et de ses rapports d'étape. La modélisation,
> l'évaluation finale et la consolidation des résultats sont terminées ;
> **l'intégration dans l'architecture de l'entreprise (base de données → pipeline
> de prévision → dashboard) est en cours et n'est pas achevée**. Le chapitre 11
> décrit une architecture cible et un état d'avancement, jamais un système livré.
>
> Les mentions `[À COMPLÉTER]` signalent une information absente du dépôt. Elles
> sont récapitulées en fin de document, avec leur criticité.

---

## PAGE DE GARDE

| Élément | Valeur |
|---|---|
| Établissement | [À COMPLÉTER — non documenté dans le dépôt] |
| Filière / niveau | Projet de Fin d'Année (PFA) — data science / ingénierie |
| Titre du projet | Prévision de l'activité transactionnelle multi-produits MyWafacash |
| Organisme d'accueil | Wafacash Maroc |
| Auteur | [À COMPLÉTER — nom de l'étudiant non documenté] |
| Encadrant entreprise | [À COMPLÉTER — désigné dans les documents sous le seul terme « l'encadrant »] |
| Encadrant académique | [À COMPLÉTER] |
| Période de stage | [À COMPLÉTER — le dépôt ne date que les travaux : premières traces le 2026-08-03, dernières le 2026-08-17] |
| Année universitaire | [À COMPLÉTER] |

Le sous-titre porté par les rapports du projet est : *« Stage PFA Wafacash Maroc —
prévision de l'activité transactionnelle multi-produits »*.

---

## REMERCIEMENTS

[À COMPLÉTER — aucun nom de personne n'est documenté dans le dépôt. Le texte
ci-dessous est un canevas générique à personnaliser avant la version finale.]

Je tiens à remercier l'ensemble des personnes qui ont rendu ce travail possible au
sein de Wafacash Maroc. Mes remerciements vont en particulier à mon encadrant
entreprise, dont les arbitrages métier — la règle de comptage « une ligne vaut une
transaction », l'existence des régimes tarifaires promotionnels, la validation du
référentiel calendaire — ont orienté des décisions que les seules données ne
permettaient pas de trancher. Je remercie également mon encadrant académique pour
son suivi méthodologique, ainsi que les équipes techniques qui ont fourni et
documenté l'extraction des données.

---

## RÉSUMÉ

Wafacash exploite MyWafacash, une application mobile de services financiers dont
l'activité se répartit sur **46 libellés de service**. Le pilotage interne affiche
aujourd'hui une prévision d'activité fondée sur une **moyenne mobile à quatre
semaines**. L'objectif du stage était de déterminer s'il est possible de faire
mieux, produit par produit, et à quelle résolution temporelle.

Les données couvrent **8 884 029 transactions unitaires** du **2025-01-01 au
2026-07-27**, soit **573 jours**, dans un fichier de 801 Mo. Agrégées sur une
grille de 96 créneaux de 15 minutes par jour et par produit, elles forment un
panel de 2 530 368 lignes dont **17,2 % seulement portent au moins une
transaction**.

Cette intermittence est le fait central du projet. Elle a conduit à abandonner
l'hypothèse initiale d'un pas unique de 15 minutes pour tous les produits, au
profit d'une **architecture à trois mailles** — 15 minutes, heure, jour — chaque
produit étant modélisé à la résolution où sa série porte effectivement de
l'information. Les 46 produits ont ensuite été répartis en **trois classes** :
20 produits traités par apprentissage automatique (Classe 1), 3 par des règles
statistiques (Classe 2), et 23 déclarés hors périmètre sur critère documenté
(Classe 3).

L'architecture finale ne compte que **deux modèles d'apprentissage** : un
**LightGBM global sous perte de Poisson à la maille 15 minutes** (1 100 arbres,
47 variables, 13 produits) et un **LightGBM global horaire** (300 arbres,
43 variables, 5 produits). Ce choix n'a pas été tranché par l'erreur absolue —
Tweedie 1.3 y gagnait 1,53 % — mais par le **biais**, où LightGBM Poisson domine
tous les modèles testés sans exception.

Le jeu de test, scellé derrière un garde-fou logiciel, couvre
**2026-05-18 → 2026-07-27** (71 jours) et **n'a été ouvert qu'une fois par bloc**,
après un audit de gel. Sur les **21 produits évalués**, **19 battent l'outil en
place**. Le modèle 15 minutes atteint un **MASE global de 0,6111** (+25,03 % de
MASE sur la baseline métier), le modèle horaire un MASE de **1,2118** (+11,41 %
de MAE, 5 produits sur 5 gagnants), et les trois règles de Classe 2 ont toutes un
MASE inférieur à 1.

Ces résultats sont accompagnés de réserves explicites : le modèle horaire ne bat
pas le naïf saisonnier en agrégat, la règle calendaire de `Virement reçu` a échoué
sur le seul cas de report réellement testé, et la période de test est unique et
non répétable — aucun test de significativité statistique n'a été conduit.

L'étape suivante, **en cours**, est l'intégration du dispositif dans
l'architecture de l'entreprise selon la chaîne *base de données → pipeline de
prévision → dashboard*. Un audit de préparation daté du 2026-08-17 conclut à un
**GO avec réserves**, avec deux points bloquants pour la mise en service : la
couverture du référentiel calendaire et la politique de traitement d'un produit
inconnu.

### Mots-clés

Prévision de séries temporelles · Séries de comptage intermittentes · LightGBM ·
Régression de Poisson · Maille temporelle · Architecture multi-produits ·
Validation à origine glissante · MASE

---

## ABSTRACT

Wafacash operates MyWafacash, a mobile financial services application whose
activity is spread across **46 service labels**. Internal monitoring currently
displays an activity forecast based on a **four-week moving average**. The aim of
this internship was to determine whether this baseline can be improved, product by
product, and at which temporal resolution.

The dataset covers **8,884,029 individual transactions** from **2025-01-01 to
2026-07-27** — **573 days**, 801 MB. Aggregated onto a grid of 96 fifteen-minute
slots per day and per product, it forms a panel of 2,530,368 rows of which only
**17.2 % carry at least one transaction**.

This intermittency is the central fact of the project. It led to abandoning the
initial assumption of a uniform 15-minute step in favour of a **three-granularity
architecture** — 15 minutes, hour, day — each product being modelled at the
resolution where its series actually carries information. The 46 products were
then split into **three classes**: 20 handled by machine learning (Class 1), 3 by
statistical rules (Class 2), and 23 declared out of scope on documented criteria
(Class 3).

The final architecture contains only **two machine learning models**: a **global
LightGBM under Poisson loss at the 15-minute granularity** (1,100 trees,
47 features, 13 products) and a **global hourly LightGBM** (300 trees,
43 features, 5 products). This choice was not settled by absolute error — Tweedie
1.3 gained 1.53 % there — but by **bias**, where LightGBM Poisson dominates every
model tested without exception.

The test set, sealed behind a software guard, covers **2026-05-18 → 2026-07-27**
(71 days) and **was opened only once per block**, after a freeze audit. Of the
**21 evaluated products, 19 beat the incumbent tool**. The 15-minute model reaches
a **global MASE of 0.6111** (+25.03 % MASE over the business baseline), the hourly
model a MASE of **1.2118** (+11.41 % MAE, 5 products out of 5 winning), and all
three Class 2 rules achieve a MASE below 1.

These results carry explicit caveats: the hourly model does not beat the seasonal
naive in aggregate, the calendar rule for `Virement reçu` failed on the only
deferral case actually tested, and the test period is unique and non-repeatable —
no statistical significance test was conducted.

The next step, **currently under way**, is integration into the company
architecture along the chain *database → forecasting pipeline → dashboard*. A
readiness audit dated 2026-08-17 concludes with a **GO with reservations**, with
two blocking items before production: calendar reference coverage and the policy
for handling an unknown product.

---

## TABLE DES MATIÈRES

- Chapitre 1 — Contexte et problématique
- Chapitre 2 — Données et compréhension du problème
- Chapitre 3 — Conception de l'approche de prévision
- Chapitre 4 — Ingénierie des variables
- Chapitre 5 — Références d'évaluation et métriques
- Chapitre 6 — Modélisation
- Chapitre 7 — Sélection et architecture finale
- Chapitre 8 — Évaluation finale sur le test scellé
- Chapitre 9 — Analyse des résultats
- Chapitre 10 — Limites
- Chapitre 11 — Intégration et mise en production *(en cours)*
- Chapitre 12 — Perspectives
- Conclusion générale
- Informations à compléter avant version finale
- Annexe — Tableau de traçabilité

---

# CHAPITRE 1 — CONTEXTE ET PROBLÉMATIQUE

## 1.1 Présentation de l'organisme d'accueil

Le stage s'est déroulé au sein de **Wafacash Maroc**. Le dépôt ne contient aucune
présentation institutionnelle de l'entreprise — ni organigramme, ni chiffres
d'activité, ni description des métiers hors du périmètre MyWafacash. Les seuls
éléments disponibles sont fonctionnels et concernent le produit étudié.

[À COMPLÉTER — présentation de Wafacash : historique, positionnement, activités,
rattachement au groupe, effectifs, organisation de l'entité d'accueil. Aucune de
ces informations n'est documentée dans le dépôt.]

Ce que les documents établissent en revanche sans ambiguïté :

- **MyWafacash est une application mobile.** Ce point n'est pas anecdotique : il a
  été utilisé comme argument explicite dans l'analyse des effets calendaires. Un
  jour férié n'empêche personne de transacter depuis son téléphone ; l'effet
  observé est **comportemental et non un effet de fermeture d'agence**, ce qui
  justifie que tous les fériés ne se ressemblent pas.
- Le pilotage de l'activité s'appuie sur un **monitoring interne**, qui affiche
  aujourd'hui une prévision par **moyenne mobile à quatre semaines**.
- Une équipe source produit l'extraction transactionnelle et applique une
  tarification qui varie dans le temps sur certains produits.

## 1.2 Contexte du projet

### L'activité transactionnelle

MyWafacash journalise chaque opération dans un fichier unique dont le schéma est :

```
MN_ref_op ; MN_date_op ; MN_id_carte ; Libelle_service_B3G ; MN_montant_source_M
```

Le champ `Libelle_service_B3G` porte le **produit** : 46 libellés distincts sur la
période. Ces libellés recouvrent des natures très diverses — retraits et
versements en agence partenaire, transferts de compte à compte (« mobile to
mobile »), paiements de factures, virements émis et reçus, alimentations de cartes
prépayées, prélèvements, extournes, opérations de régularisation.

### La règle de comptage

Une décision métier fixée avec l'encadrant structure toute la suite :
**une ligne du fichier vaut une transaction**. Les jambes émission et réception
d'un même transfert comptent donc comme **deux produits distincts**, sans
déduplication.

Cette règle explique un phénomène qui a été mesuré et non supposé : **cinq paires
de libellés corrèlent à 1,000000**, avec 55 007 des 55 008 créneaux strictement
identiques et un écart absolu maximal de 2 sur `mobile to mobile`. Six des
46 produits ne portent donc l'information que de trois services réels. Ce constat a
deux conséquences majeures — l'interdiction absolue d'utiliser une jambe comme
variable explicative de l'autre (ce serait une fuite pure, les deux étant
simultanées et non décalées), et le fait que ces produits **comptent double dans
toute moyenne non pondérée**.

### L'outil actuel : la moyenne mobile 4 semaines

L'existant est une **moyenne mobile à quatre semaines** : la prévision d'un
créneau donné est la moyenne des quatre occurrences hebdomadaires précédentes du
même créneau. C'est l'outil affiché par le pilotage interne, et c'est à ce titre
qu'il a été érigé en **référence de décision** du projet : un modèle qui ne le bat
pas n'a aucune justification opérationnelle, quelles que soient ses autres
métriques.

Sa mesure sur les données réelles est instructive : il **bat le naïf saisonnier
sur 42 produits sur 46**, avec un gain médian de MAE d'environ 9 %. Ce n'est donc
pas une barre facile. Mais il lisse, et **rate les pics** : son RMSSE est
supérieur à celui du naïf saisonnier, et son biais mesuré à 15 minutes sur le test
final est de **+0,707** transaction par créneau — une surestimation systématique.

Une convention de calcul a dû être arrêtée pour rendre la comparaison honnête :
lorsque l'une des quatre occurrences hebdomadaires est inconnue (créneau masqué),
la moyenne porte sur les occurrences **disponibles**. L'alternative — rendre la
prévision indéfinie — aurait retiré ces points du calcul d'erreur et
**avantagé artificiellement la référence métier** sur les périodes suivant un
incident.

## 1.3 Problématique

> **Comment prévoir l'activité future des produits MyWafacash à partir de leur
> seul historique transactionnel, et à quelle résolution temporelle cette
> prévision a-t-elle un sens ?**

La difficulté n'est pas celle d'un problème de prévision classique. Elle tient à
sept caractéristiques mesurées du panel.

**1. L'hétérogénéité de volume est extrême.** Le produit le plus volumineux
(`retrait`) totalise 2 172 623 transactions ; les deux plus faibles
(`Micro Paiement - Commerçant to commerçant`, émission et réception) en totalisent
**une chacun** sur 573 jours. Le rapport est de l'ordre de deux millions. Aucune
architecture unique ne peut traiter les deux extrêmes de la même façon.

**2. L'intermittence domine.** Sur l'ensemble de la grille à 15 minutes,
**17,19 % seulement des créneaux portent au moins une transaction**. Treize
produits dépassent 20 % de créneaux non nuls ; les autres sont creux au point que
prédire zéro partout y produit d'excellentes métriques et une valeur
opérationnelle nulle.

**3. Un produit se comporte comme un traitement par lots.** `Virement reçu` pèse
**24,4 % du volume total sur 0,72 % des créneaux** : tout le volume d'une journée
tombe sur un seul créneau, le même dans 56,8 % des journées, vers 4 h du matin.
Un créneau de 15 minutes y a atteint **108 155 transactions**. Prévoir ce produit
« au créneau » reviendrait à prévoir l'heure de lancement d'un script.

**4. La saisonnalité est forte mais inégalement répartie.** La force du cycle
journalier va de 0,62 à 0,83 sur les produits denses, contre 0,19 à 0,49 pour le
cycle hebdomadaire. La part de résidu — borne indicative de ce qu'un modèle peut
espérer expliquer — va de **13,8 %** (`mobile to mobile réception`) à **68,3 %**
(`Virement reçu`).

**5. Le panel n'est pas stationnaire.** Sur les 21 produits porteurs de signal,
**6 croissent de plus de 3 % par mois et 4 déclinent fortement**. `Paiment
facture` a été multiplié par **67** entre son premier et son dernier mois ;
`Paiement Commerçant` a perdu **97 %** de son volume. **28 ruptures de niveau** ont
été détectées sur 13 produits.

**6. Les événements calendaires ne sont pas interchangeables.** Le rapport entre
l'effet le plus marqué (Aïd al-Adha, ratio 0,243) et le plus neutre (Manifeste de
l'Indépendance, ratio 1,053) est de **4**. Un indicateur binaire « jour férié »
mélangerait ce facteur.

**7. Certaines causes ne sont pas dans les données.** Quatre produits voient leur
niveau piloté par une **variable tarifaire exogène** — l'entreprise supprime
périodiquement leurs frais, ce qui déclenche une forte consommation, puis les
rétablit. Aucune quantité de décalages ne peut expliquer cela : l'information
n'existe pas dans l'historique des transactions.

## 1.4 Objectifs

Les objectifs effectivement poursuivis, tels qu'ils ressortent du journal de
décisions et des rapports d'étape, sont les suivants.

1. **Prévoir le nombre de transactions à l'horizon t+1**, où « +1 » se compte dans
   l'unité de la maille propre à chaque produit. La cible est un **comptage** ; le
   montant est explicitement hors périmètre de cette phase.
2. **Couvrir les 46 produits**, sans exclusion arbitraire. Le périmètre initial
   défini par un seuil de 300 lignes (29 produits sur 46) a été abandonné : ce
   seuil mesure une présence dans les données, pas une capacité à porter du signal.
3. **Battre la baseline métier** (moyenne mobile 4 semaines) sur les produits
   servis. C'est le critère qui décide si le projet a une raison d'être.
4. **Documenter honnêtement les produits non prévisibles**, plutôt que de leur
   servir une valeur sans fondement. Une décision de non-modélisation motivée est
   un résultat, pas un échec.
5. **Garantir l'absence de fuite de données**, temporelle comme méthodologique, par
   des tests automatisés et un jeu de test scellé ouvert une seule fois.
6. **Livrer une architecture intégrable** dans la chaîne *base de données →
   pipeline → dashboard* de l'entreprise.

Trois objectifs qui figuraient dans les documents de départ ont été
**explicitement écartés en cours de projet**, chaque fois sur mesure : le pas
unique de 15 minutes, l'exclusion des produits sous le seuil de 300 lignes, et
l'usage du SMAPE comme métrique.

---

# CHAPITRE 2 — DONNÉES ET COMPRÉHENSION DU PROBLÈME

## 2.1 Présentation des données

La source unique est un fichier plat, jamais versionné en raison de sa taille.

| Propriété | Valeur |
|---|---|
| Chemin | `data/raw/MyWafacash.csv` |
| Taille | **801,3 Mo** |
| Séparateur | `;` |
| Encodage | `utf-8-sig` (BOM en tête) |
| Format de date | `%Y-%m-%d %H:%M:%S` |
| Lignes annoncées | 8 884 029 |
| **Lignes réellement lues** | **8 884 029** — écart nul |
| Période annoncée | 2025-01-01 → 2026-07-27 |
| Horodatage minimum réel | 2025-01-01 00:01:00 |
| Horodatage maximum réel | 2026-07-27 23:59:34 |
| Lignes hors période | **0** |
| Jours calendaires distincts | **573 / 573 attendus** |
| Libellés de service distincts | **46** (annonce du cahier des charges : 46) |

Le volume impose une contrainte technique structurante : le fichier ne tient pas
en mémoire, et **toute lecture se fait obligatoirement par blocs**
(`chunksize = 500 000`, paramétré en configuration).

### Distribution des volumes par produit

L'étendue est le fait dominant. Les cinq premiers produits concentrent
**91,6 %** du volume total :

| Rang | Produit | Transactions | Part |
|---:|---|---:|---:|
| 1 | retrait | 2 172 623 | 24,46 % |
| 2 | Virement reçu | 2 163 265 | 24,35 % |
| 3 | mobile to mobile réception | 1 388 636 | 15,63 % |
| 4 | mobile to mobile emission | 1 388 634 | 15,63 % |
| 5 | versement propre | 1 038 369 | 11,69 % |
| … | … | … | … |
| 42 | CASH IN EMISSION | 7 | 0,0001 % |
| 43 | CASH IN RECEPTION | 6 | 0,0001 % |
| 44 | Réception de Regul | 6 | 0,0001 % |
| 45 | Micro Paiement - C2C Réception | **1** | 0,0000 % |
| 46 | Micro Paiement - C2C Émission | **1** | 0,0000 % |

> **Figure 2.1** — `reports/figures/04a_sparsite.png`
> *Sparsité par produit et par maille.* Elle montre la part de créneaux non nuls
> pour chacun des 46 produits aux trois mailles, et rend visible d'un seul coup
> d'œil le fait qui gouverne toute l'architecture : la densité chute de plus de
> 90 % à moins de 1 % selon le produit, et remonter d'une maille la restaure
> partiellement.

## 2.2 Structure temporelle et grille d'agrégation

Les transactions unitaires sont agrégées sur une grille régulière :
**96 créneaux de 15 minutes par jour**, convention `1-96` (00:00:00 → créneau 1,
23:59:59 → créneau 96), croisée avec les 46 produits et les 573 jours. Le panel
résultant compte **2 530 368 lignes**.

Ce panel à 15 minutes est la **source de vérité** ; les mailles horaire et
journalière en dérivent par simple somme, avec un code unique paramétré par la
maille. La propagation des valeurs inconnues y est stricte — voir §2.3.

La distribution horaire globale révèle immédiatement la structure batch :

| Heure | Transactions | Part |
|---|---:|---:|
| **04h** | **1 168 625** | **13,15 %** |
| 06h | 684 847 | 7,71 % |
| 11h | 629 359 | 7,08 % |
| 16h | 594 855 | 6,70 % |
| 17h | 580 239 | 6,53 % |
| 15h | 576 608 | 6,49 % |
| 03h | 30 476 | 0,34 % |
| 07h | 27 948 | 0,31 % |

Le pic de 4 h du matin — 13,15 % du volume d'une journée à une heure où l'activité
client est structurellement nulle — n'est pas un comportement d'usage. C'est le
passage d'un travail programmé, et c'est la signature du produit `Virement reçu`.

## 2.3 Qualité des données

L'audit de qualité a été conduit en mode strictement descriptif : rien n'y est
corrigé ni supprimé.

### Valeurs manquantes

| Colonne | Manquants | Taux |
|---|---:|---:|
| `MN_ref_op` | 0 | 0,0000 % |
| `MN_date_op` | 0 | 0,0000 % |
| `MN_id_carte` | 0 | 0,0000 % |
| `Libelle_service_B3G` | 0 | 0,0000 % |
| `MN_montant_source_M` | 0 | 0,0000 % |

**Aucune valeur manquante dans le fichier source.** C'est un point favorable qui
mérite d'être noté, car il est rare.

### Doublons de référence

| Mesure | Valeur |
|---|---:|
| Valeurs distinctes de `MN_ref_op` | 8 883 629 |
| Références apparaissant plus d'une fois | 400 |
| Lignes concernées | 800 |
| Part | **0,01 %** |

Les doublons sont **comptés, jamais supprimés** : la règle « une ligne vaut une
transaction » rend légitime que deux jambes d'un même transfert partagent la même
référence.

### Libellés ambigus

Le cahier des charges identifiait le risque de faux produits créés par des
variations de casse, d'accents ou d'espaces. La vérification est concluante :
**aucun groupe ambigu détecté**. En revanche, **quatre libellés portent des
espaces de bord** (`mobile to mobile réception  `, `versement propre `,
`distribution cash express `, `Extourne `). Aucune collision n'en résulte
aujourd'hui, mais le nettoyage reste indispensable : une seule ligne future écrite
sans espace suffirait à scinder un produit en deux demi-historiques.

### Trous temporels

**Aucun jour sans transaction** sur les 573 de la période, tous produits
confondus. Il n'y a donc pas de trou au niveau global. Les trous existent au
niveau produit × créneau, et relèvent de deux natures que le projet a
soigneusement séparées.

### Le contrat de données : `0` n'est pas `NA`

C'est la décision la plus structurante du traitement.

- **`0`** signifie une **absence réelle d'activité** — le créneau existe, aucune
  transaction ne s'y est produite.
- **`pd.NA`** signifie une **valeur inconnue** — le créneau est couvert par une
  anomalie technique déclarée.

La cible est stockée en `Int32` nullable pour que la distinction survive au
stockage. Confondre les deux reviendrait à enseigner au modèle qu'une panne est
une période de calme, erreur que les fenêtres glissantes propageraient ensuite sur
plusieurs jours.

Deux ordres d'opérations en découlent, verrouillés par des tests :

1. **la complétion de la grille précède le masque d'anomalie** — les créneaux à
   masquer sont précisément ceux qui n'existent pas dans les données brutes, une
   panne ne produisant aucune ligne journalisée ;
2. **le masque d'anomalie précède le calcul des décalages** — un incident masqué
   après coup aurait déjà propagé de faux zéros dans toutes les variables dérivées.

Un corollaire s'applique à la ré-agrégation : si une période agrégée contient au
moins un créneau inconnu, **la période agrégée est inconnue**. Sommer en ignorant
le manquant produirait un total faussement bas.

Cette exigence a une conséquence sur les formats : **le Parquet fait foi**, le CSV
n'est qu'une commodité de lecture. Relue depuis un CSV, la cible revient en
`float64` et la distinction `0` / `NA` devient `0.0` / `NaN`, deux flottants
indiscernables — le contrat de données est perdu.

### Anomalies détectées

La détection a été conduite sur le **résidu au profil attendu**, avec un profil
propre au Ramadan — sans quoi l'effondrement quotidien au ftour aurait été détecté
comme une panne 58 fois de suite.

| Nature | Entrées | Portée |
|---|---:|---|
| Bascules horaires | 4 | 4 créneaux × 4 transitions = **16 créneaux** |
| Journée blanche | 1 | 2025-06-22 : **48 transactions contre 3 770 attendues** |
| Incidents plateforme | 13 | chute simultanée sur la majorité des produits détectables |
| Incidents produit | 42 | un seul libellé concerné, les autres normaux |

**Part masquée : 0,38 % du panel** à l'issue de l'EDA, portée à **0,42 %** dans la
configuration finale (40 entrées retenues), aucun produit au-dessus de 1 %. Ce
contrôle importe : les créneaux masqués étant exclus du calcul d'erreur, **un
masque trop large embellirait mécaniquement les métriques** en retirant du
dénominateur les périodes difficiles. La part exclue est donc rapportée
systématiquement.

Un choix mérite d'être expliqué : les **créneaux nocturnes ne sont pas masqués**,
même lorsqu'un incident se poursuit d'une journée sur l'autre. Là où l'activité
attendue est nulle, un zéro observé pendant une panne reste la valeur correcte ; le
masquer convertirait une observation valide en valeur inconnue sans rien protéger.

### Le changement d'heure marocain

Le Maroc est à GMT+1 sauf pendant le Ramadan, où il repasse à GMT+0 — d'où
**quatre transitions** sur la période. La question était de savoir si
`MN_date_op` est de l'heure locale murale ou d'un fuseau fixe.

La preuve est directe et ne repose sur aucune hypothèse. Sur les 573 journées,
exactement **deux** présentent une heure pleine entièrement vide entre 00h et
03h — et ce sont précisément les deux dimanches de retour à GMT+1 :

```
   date          s09    s10    s11    s12
   2025-03-30     58     57     55     37
   2025-04-06      0      0      0      0   <-- passage GMT+0 -> GMT+1
   2025-04-13     24      8      2     12

   2026-03-15     43     69     56     36
   2026-03-22      0      0      0      0   <-- passage GMT+0 -> GMT+1
   2026-03-29     40     39     27     43
```

Les quatre créneaux couvrant 02h00–03h00 sont à zéro **pour les 46 produits
simultanément**, alors que les dimanches encadrants affichent des volumes normaux.
Un stockage en fuseau fixe ne pourrait pas produire ce trou.

**Décision retenue** : l'heure locale murale est conservée telle quelle, aucune
conversion de fuseau n'est appliquée, et seuls les **16 créneaux** concernés
passent en valeur inconnue — **jamais les journées entières**. Masquer quatre
journées complètes détruirait quatre journées de signal calendaire pour
neutraliser seize créneaux, et couperait la série en cinq morceaux : une
autocorrélation au décalage 672 ne peut pas enjamber un trou de 96 points.

### Cycle de vie des produits

Les périodes antérieures à la naissance et postérieures à l'extinction d'un
produit sont **supprimées** des lignes d'entraînement, jamais comblées par zéro :
un zéro placé avant l'existence du produit enseignerait une absence de demande qui
n'a jamais eu lieu.

Cinq produits en sont **exemptés** — ceux à régime tarifaire. Leur effondrement
n'est ni une naissance ni une extinction : le produit reste en service à bas
niveau, et le tronquer détruirait précisément l'information à modéliser.

### Une règle d'extinction qui s'est révélée dangereuse

La configuration porte une règle « silence > 60 jours ⇒ produit éteint ». Les
travaux sur les produits rares ont montré qu'elle produit des **faux positifs
mesurés** : `Commerçant to commerçant` présentait 178 jours de silence en
développement — le candidat le plus évident à l'extinction — et a produit ensuite
**63 transactions supplémentaires**, soit 22 fois son volume de développement.
Même correction pour MINTROUTE (×12) et Transfert Wafacash (×1,9). C'était de la
rareté qui ressemblait à une extinction.

## 2.4 Analyse de la distribution des produits

Le tableau de sparsité, calculé sur 569 jours (les 4 journées de bascule horaire
étant écartées car leur grille de 96 créneaux est fausse), est le document
fondateur de l'architecture. Extrait :

| Produit | Volume | 15 min | heure | jour | Var/moy | Régime |
|---|---:|---:|---:|---:|---:|---|
| retrait | 2 172 277 | 52,0 % | 60,3 % | 99,8 % | 261,1 | continu |
| Virement reçu | 2 163 265 | **0,7 %** | 2,9 % | 67,5 % | **78 174,1** | **batch** |
| mobile to mobile réception | 1 383 175 | **93,0 %** | 97,6 % | 100,0 % | 27,5 | continu |
| versement propre | 1 035 150 | 65,5 % | 77,0 % | 100,0 % | 60,7 | continu |
| Virement émis vers AWB | 11 638 | 17,3 % | **46,9 %** | 100,0 % | 1,3 | continu |
| resiliation | 9 990 | 13,7 % | 30,5 % | 91,6 % | 1,5 | continu |
| Annulation cash express | 1 775 | 2,9 % | 10,1 % | **81,9 %** | 1,2 | indéterminé |
| Retour Cash Express | 337 | 0,6 % | 2,4 % | 41,1 % | 1,1 | indéterminé |
| MINTROUTE | 84 | 0,1 % | 0,5 % | 8,4 % | 1,3 | naissant |
| Micro Paiement - C2C Émission | **1** | 0,0 % | 0,0 % | 0,2 % | 1,0 | naissant |

Deux lectures s'imposent.

**La maille restaure la densité.** `Annulation cash express` passe de 2,9 % de
créneaux non nuls à 15 minutes à **81,9 % de jours actifs**. Le produit n'est pas
sans signal : la résolution était mauvaise.

**Le ratio variance/moyenne est partout supérieur à 1** — médiane 2,7 sur les
21 produits porteurs de signal, maximum 261 hors batch, **78 174** pour
`Virement reçu`. Ce constat semblait condamner l'objectif de Poisson, qui suppose
un ratio proche de 1. Il a fallu plusieurs étapes pour établir que ce ratio est
**inconditionnel** : une part de la dispersion vient de la structure (jour/nuit,
semaine/week-end) et non d'un excès de variance conditionnelle. Le diagnostic
décisif se fait sur les résidus, et il a donné une réponse inverse — voir §6.3.

> **Figure 2.2** — `reports/figures/04a_dendrogramme.png`
> *Classification ascendante hiérarchique des profils intra-journaliers.* Elle
> montre les regroupements naturels de produits par forme de journée type, et a
> servi à instruire l'hypothèse d'un partage de forme entre produits denses et
> creux — hypothèse ultérieurement infirmée par ablation (§6.5).

## 2.5 Analyse exploratoire temporelle

L'exploration a été conduite en trois sessions (4a, 4b, 4c) sur le panel
15 minutes, avec 24 figures et 11 modules réutilisables. Ses résultats sont
organisés ci-dessous par phénomène.

### Décomposition : le cycle journalier domine

La décomposition MSTL (périodes 96 et 672 à 15 min, 24 et 168 à l'heure, 7 au
jour) mesure la **force de Hyndman & Athanasopoulos** pour chaque composante,
bornée dans [0, 1] et comparable entre séries d'échelles différentes.

| Produit | Maille | Tendance | Saison. journ. | Saison. hebdo. | Résidu |
|---|---|---:|---:|---:|---:|
| mobile to mobile réception | 15min | 0,351 | **0,826** | 0,487 | **13,8 %** |
| versement propre | 15min | 0,103 | 0,665 | 0,326 | 27,9 % |
| payement binga | 15min | 0,519 | 0,664 | 0,301 | 22,3 % |
| retrait | 15min | 0,362 | **0,640** | 0,319 | 26,2 % |
| Paiment facture | 15min | **0,613** | 0,621 | 0,194 | 22,4 % |
| resiliation | heure | 0,073 | **0,584** | 0,347 | 33,1 % |
| Virement émis vers un confrère | heure | 0,104 | 0,387 | 0,210 | 49,6 % |
| Paiement Commerçant emission | jour | **0,862** | — | 0,529 | 11,9 % |
| Virement reçu | jour | 0,174 | — | 0,203 | **68,3 %** |

**Le cycle journalier domine tout** : force de 0,62 à 0,83 à la maille
15 minutes, contre 0,19 à 0,49 pour l'hebdomadaire. La part de résidu constitue
une borne indicative de ce qu'un modèle peut espérer expliquer — 13,8 % pour le
meilleur cas, 68,3 % pour `Virement reçu`, qui est donc **quasi imprévisible même
au pas journalier**.

> **Figure 2.3** — `reports/figures/04b_decomposition_retrait.png` et
> `04b_decomposition_mobile_to_mobile_reception.png`
> *Décompositions MSTL de deux produits denses.* Elles séparent visuellement
> tendance, saisonnalité journalière, saisonnalité hebdomadaire et résidu, et
> justifient le choix des décalages retenus au chapitre 4.

### Autocorrélation : lire deux fois

L'ACF a été lue **deux fois**, et c'est méthodologiquement décisif. Sur la série
brute, elle reste au-dessus de 0,59 à tous les décalages, y compris à deux
semaines : c'est le cycle journalier qui se répète, pas une dépendance réelle.
Aucun choix de décalage n'est possible là-dessus.

C'est sur le **résidu désaisonnalisé** que la structure apparaît :

| Décalage (15 min) | ACF brute (méd.) | ACF résidu (méd.) |
|---|---:|---:|
| 1 (t−15 min) | 0,744 | **0,584** |
| 2 | 0,707 | 0,418 |
| 3 | 0,685 | 0,364 |
| 4 (t−1 h) | 0,673 | 0,340 |
| 96 (veille) | 0,631 | **−0,216** |
| 672 (semaine) | 0,629 | **−0,170** |
| 1344 (deux semaines) | 0,591 | −0,165 |

Le signe **négatif** aux décalages saisonniers signifie que MSTL les explique
déjà — **pas qu'ils sont inutiles**. Un ensemble d'arbres ne décompose rien : le
priver du décalage 96 le priverait du cycle journalier.

Un résultat annexe important : la structure court terme s'effondre en changeant de
maille. L'ACF du résidu au décalage 1 vaut **0,584** à 15 minutes, **0,148** à
l'heure et **−0,149** au jour. **Les décalages courts ne sont payants qu'à la
maille fine.**

> **Figure 2.4** — `reports/figures/04b_acf_retrait.png`,
> `04b_acf_versement_propre.png`, `04b_acf_mobile_to_mobile_reception.png`
> *ACF/PACF de trois produits denses, séries brute et résiduelle superposées.*
> Elles rendent visible pourquoi la lecture sur série brute est trompeuse.

### Effets calendaires : quatre fois d'écart entre fériés

| Effet | Événements | Ratio d'activité |
|---|---|---:|
| massif | Aïd al-Adha J1, Aïd al-Fitr J1, Aïd al-Mawlid | **0,24 – 0,41** |
| modéré | Fête du Trône, Aouel Moharram, Nouvel An, Fête du Travail | 0,57 – 0,78 |
| nul | Manifeste de l'Indépendance, Marche Verte, Yennayer | **0,95 – 1,05** |

Un indicateur binaire « jour férié » mélangerait un facteur 4 entre l'Aïd al-Adha
et le Manifeste de l'Indépendance. Le **dimanche** est le seul jour de semaine
réellement à part (ratio 0,55) ; les six autres tiennent entre 1,02 et 1,14. La
**veille de pont** est le seul effet de bord net (+13 %) : les veilles ordinaires
et les lendemains sont dans le bruit.

Une observation ouverte mérite mention : **la Marche Verte ne produit aucun creux**
(ratio 1,03) alors que c'est un jour férié officiel. La question de savoir s'il
s'agit d'un jour effectivement travaillé chez Wafacash reste posée au métier.

> **Figure 2.5** — `reports/figures/04c_effets_calendaires.png`
> *Ratio d'activité par événement calendaire.* Elle est le support direct de la
> décision de construire des classes d'intensité **mesurées** plutôt qu'un
> indicateur unique.

### Ramadan : deux effets distincts

Le Ramadan produit **deux effets**, et un indicateur binaire ne capte ni l'un ni
l'autre.

- **Effet de niveau** : l'activité tombe à 0,66–0,77 les quatre premières semaines
  puis **remonte à 1,23** avant l'Aïd. Un binaire moyennerait une baisse de 30 %
  et une hausse de 23 %. Il faut un **rang du jour dans le mois**.
- **Effet de forme** : `versement tiers` déplace **40 % de son volume** entre les
  deux périodes, la corrélation des profils intra-journaliers tombant à 0,10. Il
  faudrait une **interaction Ramadan × créneau**.

Une réserve honnête est portée au dossier : l'effet 2025 est bien plus marqué que
2026 (0,77–0,95). Avec deux occurrences seulement, il est impossible de savoir
laquelle est représentative.

Une piste a été testée et **écartée sur mesure** : la variable « heures avant /
après le ftour ». Le coucher du soleil ne dérive que de **21 minutes sur tout le
mois**, soit 1 à 2 créneaux de 15 minutes. À cette granularité, aligner sur le
ftour revient presque exactement à aligner sur l'heure murale — information déjà
portée par la variable `creneau`. Ce n'est pas que le comportement ignore le
ftour : c'est le contraire, le créneau de perte maximale coïncide avec lui sur
presque tous les produits. C'est une limite de résolution, pas un résultat
comportemental.

> **Figure 2.6** — `reports/figures/04c_profils_ramadan.png`
> *Profils intra-journaliers en Ramadan et hors Ramadan.* Elle montre le
> déplacement de masse d'activité qui justifie l'interaction Ramadan × créneau, et
> le creux au ftour.

### Régimes tarifaires : une cause hors des données

Quatre produits — les deux `Micro Paiement - Paiement commerçant`, les deux
`Paiement Commerçant`, et `Paiement Télecom` — présentent des effondrements sans
explication calendaire :

| Produit | Date de rupture | Rapport |
|---|---|---:|
| Paiement Commerçant émission / réception | 2025-10-08 (EDA) | **×0,00** |
| Micro Paiement - Paiement commerçant ém. / réc. | 2025-10-26 | **×0,01** |
| CMI TO WALLET | 2025-12-23 | ×0,36 |

L'information obtenue de l'encadrant est décisive : l'entreprise **supprime
périodiquement les frais** de ces produits, ce qui déclenche une forte
consommation ; au retour des frais, l'activité retombe. **Ce qui ressemblait à une
extinction est un cycle commercial.**

Le détail importe : la bascule est une **rampe, pas une marche**. Les volumes
mensuels de Micro Paiement (2025-10 : 3 156 ; 2025-11 : 333 ; 2025-12 : 9)
montrent une propagation étalée côté clients, ce qui justifie une variable
continue plutôt qu'un simple indicateur binaire.

Trois dates de bascule ont été retenues — Micro Paiement 2025-10-26, Paiement
Commerçant 2025-11-16, Paiement Télecom 2025-09-23 — mais elles sont
**inférées de l'effondrement observé, jamais fournies par une source interne**, et
doivent être confirmées par le métier. Une date fausse décalerait la variable
`jours_depuis_bascule` sur tout l'historique du produit, sans jamais lever
d'erreur.

### Renommages : cinq hypothèses, zéro confirmée

Un renommage de libellé non détecté serait grave : un même service scindé en deux
demi-historiques est inexploitable. **Cinq paires candidates** (produit éteint ×
produit naissant) ont été évaluées. **Aucune** ne tombe dans la tolérance de
continuité. Aucune fusion n'a donc été appliquée — fusionner deux produits
réellement différents serait tout aussi grave.

### Corrélations croisées : la piste extourne

`Extourne` annule une opération antérieure : ce n'est pas une demande client mais
une conséquence mécanique d'un volume amont. L'hypothèse de la modéliser comme
fonction de ce volume a été instruite : la corrélation croisée mesurée
**plafonne à 0,368**, ce qui ne suffit pas à établir la relation. La question
reste ouverte côté métier.

> **Figure 2.7** — `reports/figures/04b_croisee_extourne.png`
> *Corrélation croisée entre Extourne et les volumes amont candidats.* Elle
> documente pourquoi la piste n'a pas été retenue.

---

# CHAPITRE 3 — CONCEPTION DE L'APPROCHE DE PRÉVISION

## 3.1 Définition de la cible

La cible est le **nombre de transactions** `nb_transactions` observé pour un
couple (produit, période), à l'**horizon t+1**.

Trois précisions donnent à cette définition sa portée exacte.

**C'est un comptage, pas un montant.** Le champ `MN_montant_source_M` n'est pas
exploité dans cette phase. La décision vient du cahier des charges, et son
intégration ultérieure devra tenir compte d'un changement de convention d'octobre
2025 — la sortie des frais du montant de la jambe émission — qui rend les montants
non comparables de part et d'autre de cette date.

**« +1 » se compte dans l'unité de la maille du produit.** Pour un produit servi à
15 minutes, prévoir t+1 signifie prévoir le créneau suivant ; pour un produit
horaire, l'heure suivante ; pour un produit journalier, le lendemain. L'horizon est
identique en nombre de pas, jamais en durée.

**La cible est stockée en `Int32` nullable.** C'est le contrat de données de §2.3 :
elle n'est pas réduite en flottant, afin que la distinction entre absence réelle
(`0`) et valeur inconnue (`pd.NA`) survive au stockage.

## 3.2 Choix de la maille temporelle

### Ce que prévoyait le point de départ

Le cahier des charges et le plan de travail prévoyaient un **pas unique de
15 minutes pour l'ensemble du périmètre**, à l'horizon t+1. C'est l'hypothèse avec
laquelle le projet a démarré, et il faut le dire clairement : elle n'était pas
absurde. Une maille fine est ce que demande naturellement un dashboard de
pilotage, et rien dans les documents de cadrage ne permettait d'anticiper le degré
d'intermittence réel du panel.

### Ce que la mesure a montré

L'EDA a fourni le chiffre qui a renversé l'hypothèse : **17,19 % seulement des
créneaux de la grille portent au moins une transaction**. À cette maille,
**25 produits sur 46 ne portent pas assez d'information pour qu'un modèle fasse
mieux que prédire zéro**.

Le problème n'est pas seulement que les métriques seraient mauvaises — elles
seraient au contraire excellentes. Un modèle qui prédit zéro partout sur un produit
à 99,4 % de créneaux vides obtient un MAE remarquable et une valeur
opérationnelle strictement nulle. C'est le piège que le projet a passé son temps à
désamorcer.

### La décision, et son alternative écartée

Deux voies s'ouvraient. La première — celle du cahier des charges — consistait à
**réduire le périmètre** : appliquer un seuil de 300 lignes et ne conserver que
29 produits sur 46. La seconde consistait à **adapter la résolution à la densité de
chaque série**.

C'est la seconde qui a été retenue, et l'argument est mesurable : élargir la maille
**conserve les 46 produits là où réduire le périmètre en éliminait 25**. Le produit
le plus faible du périmètre initial totalise 300 transactions sur 573 jours ; à la
maille journalière sa moyenne remonte à 0,52 et il redevient modélisable. Écarter
un produit parce qu'il est creux à 15 minutes revient à **confondre une limite de
la maille avec une limite du produit**.

L'affectation résultante :

| Maille | Produits | Volume couvert | Critère |
|---|---:|---:|---|
| `15min` | **13** | **74,9 %** | ≥ 20 % de créneaux non nuls à 15 min |
| `heure` | 5 | 0,5 % | trop creux à 15 min, ≥ 20 % d'heures non nulles |
| `jour` | 28 | 24,6 % | signal au seul pas journalier, ou régime batch |

Le critère chiffré de chaque affectation est consigné produit par produit dans
`data/processed/decision_produits.csv`.

### La restitution est égale à la maille de modélisation

Une architecture intermédiaire avait été envisagée : modéliser au jour les
produits creux, puis **désagréger** la prévision journalière par le profil
intra-journalier moyen pour la restituer à l'heure. Cette couche a été
**supprimée**, sur trois arguments présentés ici du plus faible au plus fort.

1. *Fiabilité inégale du profil.* Sur un produit à 300 transactions, l'heure de
   pic est estimée sur environ 36 observations (erreur relative ~16 %), mais les
   heures creuses sur une ou deux (erreur ~80 %). Le profil n'est pas du bruit,
   mais il n'est solide que là où il y a du volume — c'est-à-dire précisément là où
   on n'en a pas besoin.
2. *Absence d'usage.* Désagrégée, une prévision journalière de 0,52 transaction
   donne 0,062 à l'heure de pic. Un opérationnel ne peut ni détecter d'anomalie —
   l'écart entre 0 et 0,06 n'est jamais significatif — ni agir. « Ce produit
   devrait voir environ une opération demain » est exploitable ; « 0,062 transaction
   entre 15 h et 16 h » ne l'est pas.
3. *Risque de lecture erronée — l'argument décisif.* Vingt-quatre valeurs affichées
   finiraient par être lues comme vingt-quatre prévisions indépendantes, alors
   qu'il n'y en a qu'une, étalée. Et quiconque calculerait un MAE horaire sur ces
   produits mesurerait la qualité d'une **clé de répartition fixe**, pas celle
   d'une prédiction — avec un excellent score et aucun sens. Le format grossier
   protège de cette confusion.

**Une exception unique** subsiste : le produit batch `Virement reçu`, modélisé au
jour et placé sur le créneau 17 (04h00) par règle déterministe. Ce n'est pas une
désagrégation — le placement est **exact et connu**, non inféré d'un profil.

La réversibilité est préservée : la fonction de désagrégation reste dans le code
pour le batch, et l'étendre aux produits creux, si le métier le demande, ne
coûterait qu'une clé de répartition et un paramètre de configuration.

### Le cas particulier du produit batch

`Virement reçu` a d'abord été **exclu du périmètre**, avec `Prélèvement CNSS`, au
motif que son horodatage ne reflète pas une demande client. Cette décision a été
renversée, et le raisonnement mérite d'être suivi.

Le produit pèse **24,4 % du volume total sur 0,72 % des créneaux**, avec jusqu'à
**108 155 transactions en un seul créneau de 15 minutes**. Son horodatage ne
reflète effectivement pas une demande client mais le passage d'un travail
programmé. Le prédire à 15 minutes reviendrait à prédire une configuration
d'exploitation informatique.

Mais **le volume du lot est du signal métier authentique** : ce sont de vrais
virements, émis par de vrais clients. Seule l'**information temporelle** a été
détruite par le mode de journalisation. L'exclure reviendrait à jeter un quart du
volume.

La solution retenue sépare les deux : **le volume journalier est modélisé, le
placement horaire est déterministe**. Ce produit a d'ailleurs révélé une
pathologie technique majeure — voir §6.5.

> **Figure 3.1** — `reports/figures/04a_indicateurs_batch.png`
> *Signature du régime batch.* Elle montre la concentration extrême du volume de
> `Virement reçu` sur un créneau unique et la régularité de ce créneau d'un jour à
> l'autre, ce qui fonde le placement déterministe.

## 3.3 Hétérogénéité des produits : pourquoi une architecture unique ne convenait pas

Trois faits mesurés interdisent un traitement uniforme.

**L'écart de volume est de six ordres de grandeur.** Entre `retrait`
(2 172 623 transactions) et `Micro Paiement - Commerçant to commerçant Émission`
(1 transaction), aucun jeu d'hyperparamètres, aucune fonction de perte, aucune
famille de modèles ne peut convenir simultanément.

**La métrique elle-même cesse d'être définie sur une partie du panel.** Le
dénominateur du MASE est l'erreur de la baseline naïve calculée sur
l'entraînement. Sur neuf produits journaliers — tous au-dessus de 95 % de zéros —
cette erreur tombe sous 0,10, et sur le plus extrême elle vaut **0,0036** : une
erreur absolue d'une seule transaction y donnerait un MASE de 279. La métrique ne
mesure plus rien.

**Certains produits ne relèvent d'aucun modèle, quel qu'il soit.** Treize produits
totalisent **123 transactions à eux tous sur 502 jours**, soit **0,0016 % du volume
de développement**. Ce n'est pas un problème de choix d'algorithme : aucune
métrique du protocole n'est définissable sur ces séries.

La conséquence est qu'une architecture de projet doit d'abord **trier**, et
seulement ensuite modéliser. C'est l'objet des trois classes.

## 3.4 Architecture multi-produits : les trois classes

```
                              46 PRODUITS
                                   |
        +--------------------------+--------------------------+
        |                          |                          |
   CLASSE 1 (20)              CLASSE 2 (3)              CLASSE 3 (23)
   ML adapté                  Règles statistiques       Hors périmètre
        |                          |                          |
   +----+----+----+           maille JOUR              +------+------+
   |         |    |                |                   |             |
  A (13)   C (5) B (2)      Virement reçu          Étudiés (10)  Groupe G (13)
  15 min   heure  jour      → règle paie           individuellement  inévaluables
   |         |     |        Annulation CE
 MODÈLE 1  MODÈLE 2  règle  → MM7
 LightGBM  LightGBM  zero_  Retour CE
 poisson   poisson   marque → MM56 glissante
 1100      300
 arbres    arbres

              NOMBRE TOTAL DE MODÈLES ML : 2
```

### Classe 1 — apprentissage automatique (20 produits)

Elle se subdivise en trois sous-groupes qui n'ont **pas** le même statut.

- **Sous-groupe A — 13 produits, maille 15 minutes.** Le cœur du projet, et la
  quasi-totalité du volume. Servi par le modèle A.
- **Sous-groupe C — 5 produits, maille horaire.** Servi par le modèle C.
- **Sous-groupe B — 2 produits.** `Paiement Commerçant emission` et
  `Paiement commerçant réception`. L'analyse a établi qu'il ne s'agit **pas de deux
  séries corrélées mais d'une seule série** — 53 240 créneaux comparables,
  **53 240 valeurs identiques**, corrélation 1,0000000000, zéro différence — et que
  cette série est **éteinte depuis le 2025-10-20**. Aucun modèle n'y est adapté ;
  la stratégie est une règle non-ML, `zero_marque`.

### Classe 2 — règles statistiques (3 produits, maille jour)

Trois produits pour lesquels une règle simple et explicable fait aussi bien ou
mieux qu'un modèle, et se justifie mieux :

| Produit | Règle | Fondement |
|---|---|---|
| `Virement reçu` | règle de paie mensuelle | flux ouvré régulier **+** méga-batch de paie déterministe (16 mois sur 16, coefficient de variation 0,114) |
| `Annulation cash express` | moyenne mobile 7 jours | signal au seul pas jour (81,9 % de jours actifs) ; aucune structure intra-journalière |
| `Retour Cash Express` | moyenne mobile 56 jours, convention glissante | processus de Poisson à taux lentement croissant ; l'ACF journalière est un artefact de tendance |

### Classe 3 — hors périmètre (23 produits)

Vingt-trois produits pour lesquels la décision documentée est de **ne pas
modéliser**. Cette décision ne repose jamais sur une comparaison entre méthodes,
mais sur des critères absolus : ratio de volume, couverture d'événements, ou
impossibilité de définir la métrique.

Elle se scinde en deux populations :

- **10 produits étudiés individuellement**, chacun avec un rapport dédié et un
  motif propre ;
- **13 produits du groupe G**, déclarés **inévaluables** pour une raison commune —
  123 transactions au total sur 502 jours.

### Récapitulatif des effectifs

| Classe | Sous-groupe | Produits | Maille | Traitement | Évalué au test |
|---|---|---:|---|---|:---:|
| 1 | A | **13** | 15 min | LightGBM Poisson (modèle A) | oui |
| 1 | C | **5** | heure | LightGBM Poisson (modèle C) | oui |
| 1 | B | **2** | jour | règle `zero_marque` | non — série éteinte |
| 2 | — | **3** | jour | règle paie / MM7 / MM56 | oui |
| 3 | étudiés | **10** | — | non-modélisation documentée | non |
| 3 | groupe G | **13** | — | non-modélisation documentée | non |
| | **Total** | **46** | | | **21** |

> **Figure 3.2** — `reports/figures/final/04_repartition_classes.png`
> *Répartition des 46 produits par classe et sous-groupe.* Elle donne la vue
> d'ensemble de l'architecture et le poids relatif de chaque bloc.

### Un modèle global par maille, pas un modèle par produit

Au sein d'une maille, l'architecture retenue est **un modèle global entraîné sur
plusieurs produits**, le produit étant fourni comme **variable catégorielle
native** — sans encodage one-hot, LightGBM la gérant directement.

Deux alternatives ont été explicitement écartées :

- **Sommer quatre prédictions à 15 minutes pour obtenir une prévision horaire.**
  Sommer quatre prédictions quasi nulles produit une prédiction horaire quasi
  nulle. Changer de maille n'a d'intérêt que si cela **change la cible apprise**.
- **Empiler les panels de plusieurs mailles dans un modèle unique**, la maille
  étant une variable. Cela mélangerait des cibles sans unité ni distribution
  communes, où un décalage de 1 ne désigne pas la même durée.

Une troisième option, **un modèle par produit**, a été instruite et rejetée pour le
sous-groupe C : les produits y sont homogènes, la variable `produit` en
catégorielle les différencie déjà, et le coût est multiplié par cinq pour un
bénéfice nul.

Il faut noter honnêtement qu'un des arguments initiaux en faveur du modèle global
**n'a pas résisté à la mesure**. L'idée était que « les produits denses enseignent
la forme aux produits creux, qui n'ont plus qu'à apprendre leur niveau ».
L'ablation de périmètre a montré que ce partage **ne se vérifie à aucune des deux
mailles ML** — il ne pouvait pas valoir à 15 minutes, où le modèle ne sert que des
produits déjà denses, et il aurait dû valoir à l'heure, où il ne vaut pas non
plus. L'architecture globale reste retenue, mais pour d'autres raisons que celle-là.

## 3.5 Protocole de validation

Le protocole distingue rigoureusement trois périodes, et c'est la garantie
méthodologique centrale du projet.

### Découpage entraînement / test

Le découpage est **strictement temporel, sans mélange**, à la date du
**2026-05-18**.

| Maille | Lignes d'entraînement | Lignes de test | Bornes |
|---|---:|---:|---|
| `15min` | 1 764 922 | 255 260 | 2025-01-15 → 2026-07-27 |
| `heure` | 450 768 | 63 888 | 2025-01-08 → 2026-07-27 |
| `jour` | 18 478 | 2 662 | 2025-01-15 → 2026-07-27 |

Les bornes de début diffèrent d'une maille à l'autre : c'est la montée en charge
du décalage le plus long de chaque maille, qui ne coûte pas le même nombre de jours
à 15 minutes (14 j) et à l'heure (7 j).

Le critère qui a arrêté cette date n'est pas la proportion de données mais la
**couverture calendaire du jeu de test**. Un test démarrant au 1er juin ne
contiendrait qu'**un seul** jour férié : impossible d'y évaluer les variables
calendaires, qui sont pourtant l'un des apports attendus du modèle.

| Candidat | Jours de test | Événements calendaires couverts |
|---|---:|---|
| 2026-05-01 | 88 | Fête du Travail, **Aïd al-Adha ×2**, Aouel Moharram |
| **2026-05-18** *(retenu)* | **71** | **Aïd al-Adha ×2, Aouel Moharram** |
| 2026-06-01 | 57 | Aouel Moharram |

Le 2026-05-18 a été retenu contre le 2026-05-01 initialement proposé par l'EDA.

### Validation à origine glissante

Le découpage simple ne sert qu'au développement. **La validation est strictement
temporelle, jamais aléatoire**, et les chiffres de développement proviennent d'une
validation à origine glissante : **quatre plis de 56 jours**, contigus, ancrés sur
la fin de la période de développement.

| Pli | Début entraînement | Fin entraînement | Jours | Début validation | Fin validation |
|---:|---|---|---:|---|---|
| 1 | 2025-01-15 | 2025-10-05 | 264 | 2025-10-06 | 2025-11-30 |
| 2 | 2025-01-15 | 2025-11-30 | 320 | 2025-12-01 | 2026-01-25 |
| 3 | 2025-01-15 | 2026-01-25 | 376 | 2026-01-26 | 2026-03-22 |
| 4 | 2025-01-15 | 2026-03-22 | 432 | 2026-03-23 | 2026-05-17 |

La stratégie est celle de la **fenêtre extensible** : l'entraînement s'allonge à
chaque pli, ce qui reproduit la production où l'historique s'accumule. Cinquante-six
jours valent huit cycles hebdomadaires complets — assez pour que l'effet jour de
semaine soit représenté huit fois dans chaque pli.

**Aucun intervalle n'est ménagé** entre entraînement et validation : l'horizon
étant t+1, la période qui précède celle qu'on prédit est légitimement connue.

Les fenêtres de validation sont définies par des **dates**, donc rigoureusement
identiques aux trois mailles ; seule la date de début d'entraînement varie.

Le sous-groupe A a par ailleurs bénéficié d'un protocole plus lourd pour les
comparaisons de modèles : **11 fenêtres glissantes de 28 jours**, entraînement en
fenêtre extensible d'au moins 180 jours.

### Le jeu de test est scellé derrière un garde-fou logiciel

C'est la protection la plus importante du dispositif, et elle est **matérielle et
non déclarative**. La fonction `charger_test()` refuse de retourner le jeu de test
sans un argument explicite `je_confirme_evaluation_finale=True` **et** un motif non
vide. Chaque ouverture est journalisée en `WARNING`.

La raison de cette rigueur tient en une phrase : **contrairement à une fuite de
variable, une fuite de test ne laisse aucune trace mesurable**. Régler des
hyperparamètres en observant le test produirait un chiffre publié optimiste sans
qu'aucune métrique ne le signale — l'erreur n'apparaîtrait qu'en production. Le
motif obligatoire permet à un relecteur de vérifier *a posteriori* combien de fois
le test a été ouvert, et pourquoi.

Le test a effectivement été ouvert **trois fois au total** : une fois pour le
modèle A, une fois pour le modèle C, une fois pour la Classe 2 — chaque fois après
un audit de gel, chaque fois avec un motif journalisé, jamais deux fois pour le
même bloc.

### Absence de fuite : ce qui a été vérifié

Trois familles de contrôles automatisés protègent l'intégrité :

1. **Fuite temporelle dans les variables.** Trois tests anti-fuite verrouillent le
   fait que toute fenêtre glissante applique `shift(1)` **avant** `rolling`, et que
   tout décalage est calculé par produit (`groupby` avant `shift`). Une fenêtre
   incluant l'instant présent est la fuite la plus fréquente sur ce type de projet.
2. **Fuite par les colonnes de baseline.** Le naïf saisonnier est calculé dans la
   même passe que l'entraînement, parce qu'il fournit le dénominateur du MASE. Ses
   colonnes se retrouvaient donc parmi les variables explicatives. Ce ne sont pas
   des fuites temporelles — toutes sont en passé strict — mais **un modèle qui
   reçoit la moyenne mobile en entrée ne peut plus lui être comparé honnêtement**.
   Mesuré : `pred_moyenne_mobile_4s` captait à elle seule **41 % du gain** à la
   maille 15 minutes. Toute colonne préfixée `pred_` est désormais exclue.
3. **Fuite de test.** Le module d'entraînement final n'appelle jamais
   `charger_test`, ce qui est vérifié **sur le code source lui-même**, et une
   fonction `verifier_hors_test` refuse toute ligne atteignant la date de début du
   test — appelée à quatre reprises dans la chaîne.

Un audit indépendant du *feature engineering* a par ailleurs conclu à **aucune
fuite**, avec des décalages et fenêtres glissantes **exacts à 100 % sur
2,56 millions de lignes** recalculées.

### Un piège découvert et corrigé : l'alignement des décalages saisonniers

Le jeu de variables **n'est pas une grille complète** : la troncature de montée en
charge retire toute ligne dont le décalage le plus long tombe sur un créneau
masqué, ce qui perce **5 418 trous** à la maille 15 minutes.

Un `shift(672)` sur un index troué ne désigne plus le même créneau sept jours plus
tôt : il glisse, silencieusement. Avant correction, le naïf saisonnier ressortait
**moins bon que le prédicteur zéro** sur `mobile to mobile` (MAE 11,16 contre 10,10
après correction) — un artefact de mesure présenté comme un résultat.

La correction est structurelle : toute baseline saisonnière et le dénominateur du
MASE sont désormais calculés par **jointure sur (produit, horodatage)**, jamais par
décalage positionnel. Le module de métriques ne calcule plus aucun décalage
lui-même et lève une erreur si le naïf saisonnier aligné ne lui est pas fourni.

---

# CHAPITRE 4 — INGÉNIERIE DES VARIABLES

Trois jeux de variables ont été construits, un par maille, **entièrement pilotés
par la configuration** — aucune liste de variables n'est écrite en dur dans le
code.

| Maille | Lignes | Colonnes | Entraînement | Test | Mémoire | Produits |
|---|---:|---:|---:|---:|---:|---:|
| `15min` | 2 020 182 | 55 | 1 764 922 | 255 260 | 309 Mo | **42** / 46 |
| `heure` | 514 656 | 50 | 450 768 | 63 888 | 67 Mo | **44** / 46 |
| `jour` | 21 140 | 40 | 18 478 | 2 662 | 2 Mo | **42** / 46 |

Les modèles finaux en retiennent **47 variables** à 15 minutes et **43** à
l'heure — l'écart avec le nombre de colonnes du jeu vient des clés, marqueurs et
colonnes de service qui ne sont pas explicatives.

## 4.1 Variables temporelles cycliques (13 variables)

| Variable | Définition |
|---|---|
| `creneau` + `creneau_sin` / `creneau_cos` | Position dans la journée (période 96 à 15 min, 24 à l'heure) |
| `jour_semaine` + `_sin` / `_cos` | Jour de la semaine (période 7) |
| `est_weekend`, `est_dimanche` | Indicateurs de fin de semaine |
| `jour_du_mois`, `jours_depuis_debut_mois`, `jours_avant_fin_mois`, `mois` | Position dans le mois |

**Intuition et intérêt.** Le cycle journalier est la composante la plus forte du
panel (force 0,62 à 0,83), et ces variables sont ce qui permet au modèle de le
représenter directement plutôt que de le reconstituer par décalages. Le
**dimanche** reçoit son propre indicateur parce qu'il est le seul jour de semaine
réellement à part (ratio 0,55, contre 1,02 à 1,14 pour les six autres).

**Pourquoi deux formes.** L'encodage cyclique sinus/cosinus est indispensable aux
modèles linéaires et aux réseaux de neurones — le créneau 96 et le créneau 1
doivent être voisins, et la distance mesurée entre eux vaut 0,065 sous encodage
cyclique contre 2,00 entre créneaux opposés. Mais il **n'apporte presque rien aux
arbres**, qui découpent très bien une variable ordinale. Les deux formes ont donc
été produites, l'arbitrage étant renvoyé à l'analyse d'importance. Les deux
modèles finaux embarquent effectivement les deux formes.

**Un défaut latent identifié et corrigé.** L'encodage cyclique utilisait
initialement `valeurs.min()` comme origine. En production, scorer un seul créneau
donnait alors à 18 h 00 l'encodage de minuit — le défaut n'apparaît qu'au **service
ligne à ligne**, jamais à l'entraînement sur un jeu complet. L'origine est
désormais **déclarée** (`ORIGINE_CRENEAU = {"15min": 1, "heure": 0}`,
`ORIGINE_JOUR_SEMAINE = 0`) et le correctif est verrouillé par test dédié.

## 4.2 Variables calendaires (16 variables)

L'architecture est **hybride**, et chaque branche répond à une contrainte
différente.

| Variable | Définition |
|---|---|
| `est_ramadan`, `jour_de_ramadan`, `part_de_ramadan`, `derniere_semaine_ramadan` | Ramadan : présence, rang du jour, avancement relatif, dernière semaine |
| `est_aid_fitr`, `distance_aid_fitr` | Aïd al-Fitr : indicateur + distance **signée**, fenêtre ±7 jours |
| `est_aid_adha`, `distance_aid_adha` | Aïd al-Adha : idem |
| `ferie_effet_fort` / `_modere` / `_nul` | Classes d'**intensité mesurée** |
| `est_ferie`, `est_veille_ferie`, `est_lendemain_ferie`, `est_veille_pont` | Génériques |

**Pourquoi pas une variable par événement.** Sur 573 jours, chaque fête n'apparaît
que **deux fois**. Seize variables individuelles seraient seize occasions de
surapprendre.

**Pourquoi pas un indicateur binaire unique.** Le rapport entre l'Aïd al-Adha
(ratio 0,243) et le Manifeste de l'Indépendance (1,053) est de **4**. Une variable
unique mélangerait ce facteur.

**Pourquoi des classes mesurées et non typologiques.** Trois classes décidées
*a priori* supposeraient que les événements d'une même famille se comportent de la
même façon. Les seuils retenus
(`effet_fort ≤ 0,50 < effet_modere ≤ 0,85 < effet_nul`) séparent les 16 événements
observés en 5 / 4 / 7, sur la base de **ratios d'activité mesurés**. Ils restent
néanmoins un choix, et sont documentés comme tels.

**Pourquoi quatre variables pour le Ramadan.** Parce que son effet **s'inverse en
cours de mois** : l'activité tombe à 0,66–0,77 les quatre premières semaines puis
remonte à 1,23 avant l'Aïd. Un binaire moyennerait une baisse de 30 % et une
hausse de 23 %, c'est-à-dire à peu près rien.

**Pourquoi une distance signée aux Aïds.** Le signe distingue la veille du
lendemain, dont les effets ne sont pas symétriques. La fenêtre ±7 jours borne la
variable là où elle a un sens ; hors de cette fenêtre elle vaut `NA` — jamais zéro,
qui signifierait « le jour même de la fête ».

**Ce qui n'est pas construit.** Aucune variable « heures avant / après le ftour »
(mesure faite, apport nul — §2.5), et **aucune variable « jour férié » unique et
indifférenciée**.

## 4.3 Variables de régime tarifaire (2 variables)

| Variable | Définition |
|---|---|
| `regime_tarifaire` | `frais_nuls` / `frais_normaux` / `sans_objet`, catégorielle |
| `jours_depuis_bascule` | Jours depuis le dernier changement de régime, `NA` si `sans_objet` |

**Intuition.** C'est la seule famille de variables qui introduit une information
**exogène**, non déductible de l'historique transactionnel. Elle répond au constat
de §2.5 : l'effondrement de quatre produits n'est pas une extinction mais le retour
des frais après une promotion.

**Pourquoi une variable continue et pas seulement un indicateur.** Parce que la
bascule est une **rampe, pas une marche** : les volumes mensuels de Micro Paiement
(3 156 → 333 → 9) montrent une propagation étalée côté clients.

2 865 lignes sont concernées au pas jour (1 504 en `frais_nuls`, 1 361 en
`frais_normaux`) ; les 41 produits hors référentiel reçoivent `sans_objet`, ce qui
est le comportement correct par défaut.

## 4.4 Décalages et fenêtres glissantes (16 variables à 15 min, 12 à l'heure)

C'est la famille qui porte le plus de signal — 81,8 % de l'importance à la maille
horaire (fenêtres 48,8 %, décalages 33,0 %).

### Décalages

| Maille | Décalages retenus | Justification |
|---|---|---|
| `15min` | 1, 2, 3, 4, 96, 672, 1344 | structure court terme, veille, semaine, seconde semaine |
| `heure` | 1, 24, 168 | valeur la plus récente, veille, semaine |
| `jour` | 1, 7, 14 | veille, semaine, deux semaines |

**Un décalage se compte en périodes, pas en durée.** Le décalage 96 signifie la
veille au même créneau à 15 minutes, mais **quatre jours en arrière** à l'heure.
D'où une liste par maille, et non une liste unique transposée. Cette distinction
sera reprise au chapitre 7 : les 43 variables du modèle horaire **ne sont pas un
sous-ensemble** des 47 du modèle 15 minutes.

Les valeurs ne viennent pas d'une convention mais de l'**ACF sur résidu
désaisonnalisé** (§2.5), sous un critère explicite : significatif sur au moins 60 %
des produits **et** (|ACF résidu| ≥ 0,10 **ou** |ACF brute| ≥ 0,30).

### Fenêtres glissantes

| Maille | Fenêtres | Statistiques |
|---|---|---|
| `15min` | 4, 24, 96, 672 | `moy_{f}` et `ect_{f}` |
| `heure` | 3, 12, 24, 168 | idem |
| `jour` | 7, 14 | idem |

S'y ajoutent deux fenêtres spécifiques, `moy_meme_creneau_7j` et
`moy_meme_creneau_28j`, groupées par **(produit, créneau)** : elles répondent à
l'intuition qu'un créneau ressemble davantage à lui-même la semaine précédente
qu'au créneau voisin du même jour.

**Intérêt pour la prévision.** Les décalages donnent la valeur ponctuelle, les
moyennes glissantes donnent le **niveau** en le débruitant, et les écarts-types
glissants donnent la **volatilité locale** — utile pour distinguer un creux normal
d'un creux anormal.

## 4.5 Le respect de la causalité temporelle

C'est le point où le projet a investi le plus d'effort de vérification, parce que
c'est celui où une erreur est à la fois facile à commettre et invisible.

### La règle

Toute fenêtre est calculée sur du **passé strict** — décalage avant agrégation — et
tout décalage est calculé **par produit** :

```python
decale = resultat.groupby("produit", observed=True)[colonne].shift(1)
par_produit = decale.groupby(resultat["produit"], observed=True)
… par_produit.rolling(fenetre, …).mean()
```

La forme incorrecte, `y.rolling(4).mean()`, inclut l'instant courant : la variable
voit la cible qu'elle sert à prédire. C'est la fuite la plus fréquente sur ce type
de projet, et elle a été identifiée comme risque dès l'EDA puis verrouillée par
test.

### Les garde-fous structurels

Trois protections ont été mises en place et vérifiées par un audit indépendant :

1. **`groupby("produit")` systématique avant tout `shift`.** Sans lui, les
   dernières périodes du produit A fuiraient dans les premières du produit B.
   Erreur silencieuse classique sur ce type de panel.
2. **`verifier_tri()` est appelée en tête de chacune des trois fonctions** de
   construction, et lève une exception si le panel n'est pas trié par
   (produit, horodatage). Le tri est **vérifié, jamais supposé** — un `shift` sur
   panel mal trié décale des valeurs sans rapport et ne lève aucune erreur.
3. **L'ordre des opérations est contraint** : le masque des périodes suspectes et
   la troncature de cycle de vie sont appliqués **avant** les décalages, pour ne
   pas calculer de variables sur des périodes où le produit n'existait pas.

### Les valeurs manquantes ne sont pas comblées

| Colonne (maille 15 min) | Taux de `NA` | Nature |
|---|---:|---|
| `distance_aid_fitr` | 94,80 % | **variable** — hors fenêtre ±7 j |
| `distance_aid_adha` | 94,39 % | **variable** |
| `jour_de_ramadan`, `part_de_ramadan` | 89,99 % | **variable** — hors Ramadan |
| `jours_depuis_bascule` | 86,77 % | **variable** — produits `sans_objet` |
| **`nb_transactions`** | **0,457 %** | **CIBLE — masque d'anomalie** |
| `lag_1` … `lag_672` | 0,455–0,457 % | **variable** — propagation du masque |

**Ces taux élevés sont normaux et voulus.** LightGBM gère le manquant nativement,
et un remplissage par zéro de `distance_aid_fitr` enseignerait « distance nulle »,
c'est-à-dire **le jour même de la fête**. Seul `nb_transactions` est un `NA` de
cible : ces lignes sortent de l'entraînement. Les `NA` de variable n'excluent
aucune ligne.

### Lignes retirées

| Maille | Cycle de vie | Montée en charge | Critère | Restant |
|---|---:|---:|---|---:|
| `15min` | 441 984 (17,47 %) | 68 202 (3,27 %) | `lag_1344` | 2 020 182 |
| `heure` | 110 496 (17,47 %) | 7 440 (1,43 %) | `lag_168` | 514 656 |
| `jour` | 4 604 (17,47 %) | 614 (2,82 %) | `lag_14` | 21 140 |

Ces lignes **se suppriment, elles ne se comblent jamais par zéro** : un
remplissage enseignerait que la période a démarré à zéro, ce qui est faux — la
valeur est inconnue faute d'historique antérieur.

**Quatre produits disparaissent entièrement de certaines mailles** : leur fenêtre
active est plus courte que le décalage le plus long. `CASH IN EMISSION` et
`CASH IN RECEPTION` (12 jours d'activité) ne peuvent pas porter un `lag_1344`
(14 jours) ; les deux `Micro Paiement - Commerçant to commerçant` (1 jour) ne
figurent dans aucun jeu. Ce n'est pas un défaut de code, mais **un produit absent
d'un jeu d'entraînement ne produira aucune prévision** — point signalé et resté
ouvert.

### Une conséquence de la troncature restée en point ouvert

Le critère de montée en charge retire toute ligne dont le décalage le plus long est
indéfini. Or `lag_1344` est indéfini non seulement pendant les quatorze premiers
jours d'un produit, mais aussi **chaque fois que la période de référence est
masquée**. Conséquence : **5 418 lignes retirées en plein milieu de l'historique**
à la maille 15 minutes, un trou de grille par créneau masqué.

Ce n'est ni une fuite ni une erreur de calcul — les lignes retirées sont bien
celles dont une variable est indéfinie. Mais deux effets en découlent : tout
décalage positionnel calculé en aval est faux (traité par la correction d'alignement
de §3.5), et un incident technique coûte deux lignes d'entraînement au lieu d'une.
Le point est documenté et reste à arbitrer.

## 4.6 Ce qui n'a pas été ajouté, et pourquoi

Le dossier de variables est aussi défini par ses absences, toutes **mesurées et
non subies**.

**Aucune variable croisée entre produits.** L'interdiction est stricte, et en
particulier celle d'utiliser une jambe d'émission comme variable explicative de sa
jambe de réception. Les cinq paires corrèlent à 1,000000 et sont **simultanées, non
décalées** : les croiser serait une fuite pure.

**Aucune variable relative de niveau.** Des ratios du type `lag_1` divisé par une
moyenne glissante avaient été proposés comme remède au biais du modèle journalier,
sur l'hypothèse qu'un modèle à base d'arbres ne peut pas extrapoler au-delà de la
plage vue à l'entraînement. **L'hypothèse a été testée et réfutée.** Si le modèle
butait sur son plafond d'apprentissage, la part de lignes hors d'atteinte devrait
croître à mesure que la validation s'éloigne. Elle **décroît** — de 1,14 % au pli 1
à 0,34 % au pli 4 — quand le biais, lui, croît en valeur absolue de −291 à −2 836.
La signature ne correspond pas. La vraie cause était ailleurs et a été identifiée :
`Virement reçu` seul.

**Aucune variable de tendance, ni fenêtre d'entraînement glissante.** L'EDA les
proposait face à la non-stationnarité du panel. **Ni l'une ni l'autre n'a été
implémentée** : la proposition n'a jamais été arbitrée. Elle n'est ni rejetée ni
appliquée, et reste un point ouvert.

**Aucune interaction Ramadan × créneau.** C'est le cas le plus notable, car
l'ablation ultérieure a mesuré que c'est le **seul levier de variables encore
ouvert** : +1,95 % en régime Ramadan. Elle n'a pas été intégrée aux modèles finaux.

---

# CHAPITRE 5 — RÉFÉRENCES D'ÉVALUATION ET MÉTRIQUES

## 5.1 Le rôle des références

Une référence — ou *baseline* — n'est pas un concurrent qu'on cherche à battre pour
le plaisir. C'est un **instrument de mesure** : elle dit ce qu'un problème donné
concède gratuitement, et donc ce que le modèle apporte réellement.

Sur des séries intermittentes, cette fonction devient critique. Un MASE inférieur à
1 est **atteignable en prédisant zéro** sur un produit à 95 % de créneaux vides.
Sans référence, un tel résultat serait présenté comme un succès.

Le projet a retenu **cinq références**, chacune calculée **à la maille propre de
chaque produit**, chacune répondant à une question différente.

| Référence | Définition | Ce qu'elle teste |
|---|---|---|
| **Prédicteur zéro** | prévoir toujours 0 | **Vacuité.** Si le modèle ne le bat pas, la série ne porte aucun signal exploitable |
| **Persistance** | prévoir la valeur de la période précédente | **La barre la plus difficile à t+1** sur les produits denses : l'autocorrélation immédiate est considérable |
| **Naïf saisonnier** | prévoir la valeur du même créneau à la période saisonnière précédente | **Barre technique** ; sert de dénominateur au MASE |
| **Moyenne mobile 4 semaines** | moyenne des 4 occurrences hebdomadaires précédentes du même créneau | **Barre métier** : c'est l'outil utilisé aujourd'hui |
| **Lissage exponentiel simple** | moyenne pondérée décroissante du passé | **Diagnostic** sur les produits à régime tarifaire |

### Pourquoi la moyenne mobile 4 semaines décide

C'est la seule qui détermine si le projet a une raison d'être. **Un modèle qui ne
la bat pas n'a aucune justification opérationnelle**, quelle que soit la qualité
apparente de ses métriques.

### Pourquoi la persistance a été ajoutée

C'est un ajout délibéré et exigeant. À l'horizon t+1, l'autocorrélation immédiate
est considérable — ACF résidu de 0,584 à 15 minutes — et **battre la moyenne
mobile sans battre la persistance ne démontre rien**. Ce choix s'est révélé lourd
de conséquences : à la maille 15 minutes, la persistance est effectivement la plus
forte des baselines, et c'est elle qui donne la mesure honnête du gain du modèle
(§8.4).

### Pourquoi le lissage exponentiel est diagnostique

C'est un révélateur. S'il bat le modèle global sur les produits à frais, c'est que
l'indicateur de régime tarifaire n'a pas joué son rôle — un diagnostic que ni le
naïf saisonnier ni la moyenne mobile ne révèlent, puisqu'ils encaissent la rupture
de la même façon.

Son paramètre de lissage est ajusté sur la **seule fenêtre d'entraînement de chaque
pli**, par minimisation du **RMSE** et non du MAE. La raison est structurelle : le
MAE est minimisé par la médiane conditionnelle, nulle dès que l'intensité passe
sous environ 0,7. L'ajuster sur des produits creux pousserait le lissage vers zéro
partout — exactement le comportement que le projet cherche à éviter. Ajuster sur
la période évaluée aurait par ailleurs faussé la barre vers le haut.

## 5.2 Les métriques

| Métrique | Définition | Lecture |
|---|---|---|
| **MASE** | MAE du modèle ÷ MAE du naïf saisonnier sur l'entraînement | Sans dimension. < 1 = mieux que le naïf saisonnier |
| **MAE** | moyenne des écarts absolus | En transactions. Le seul chiffre prononçable devant un opérationnel |
| **RMSE** | racine de la moyenne des carrés d'écarts | Pénalise les grosses erreurs — donc les pics manqués |
| **RMSSE** | RMSE ÷ RMSE du naïf saisonnier sur l'entraînement | Version sans dimension du RMSE |
| **Biais signé** | moyenne de (prévision − réel) | Se lit par sa **distance à zéro**. Négatif = sous-prévision |
| **Déviance de Poisson** | déviance du modèle de comptage | Définie en zéro, cohérente avec l'objectif de modélisation |

### Le MASE en principale, avec une bascule conditionnelle

Le **MASE** est la métrique principale, son dénominateur étant **calculé sur la
période d'entraînement** et jamais sur la période évaluée. C'est cette règle qui
rend le MASE du test directement comparable à celui du développement : les deux
divisent par le même nombre.

Sur neuf produits journaliers, ce dénominateur dégénère et la **déviance de
Poisson** prend le relais. Le seuil retenu est **0,10**. Sur le produit le plus
extrême le dénominateur vaut 0,0036 : une erreur absolue d'une seule transaction
donnerait un MASE de 279.

**La condition se teste produit par produit ; elle ne s'approxime jamais par la
maille.** Dix-neuf autres produits journaliers conservent un dénominateur
exploitable : basculer toute la maille reviendrait à changer de métrique pour des
produits qui n'en ont pas besoin, et à rendre leurs chiffres incomparables à ceux
des autres mailles.

| Maille | Métrique principale | Dénominateur exploitable |
|---|---|---|
| 15 min | **MASE** | **13 / 13** produits |
| heure | **MASE** | **5 / 5** |
| jour | **Déviance de Poisson** là où le MASE est instable | 19 / 28 conservent le MASE |

La déviance de Poisson a par ailleurs une qualité mesurée : elle **discrimine le
mieux**, séparant deux baselines par un facteur 3 à 4 là où le MAE ne les sépare
que de 9 %.

### Le biais, métrique secondaire devenue critère décisif

Le biais est indispensable au dimensionnement : **un modèle qui sous-estime les
pics est inutilisable même avec un bon MAE**. C'est à ce titre qu'il figurait dans
le panel de départ, en secondaire.

Il est devenu le **critère qui a tranché la sélection finale des modèles** (§7.1) —
un des résultats méthodologiques les moins attendus du projet.

### Ce qui a été écarté

**Le SMAPE et le MAPE sont écartés.** Le SMAPE figurait au cahier des charges. Il
est indéfini quand prévu et réel sont tous deux nuls, et saturé à 200 % dès que
l'un des deux l'est. Mesuré : **indéfini sur 20 % des points à 15 minutes, 42 % à
l'heure, 83 % au jour**, et saturé entre 110 % et 168 % là où il est défini. Il n'a
pas été calculé lors de l'évaluation finale — l'ajouter à ce stade reviendrait à
inventer une métrique après avoir vu les résultats.

## 5.3 Les règles de restitution

Quatre règles encadrent la présentation des chiffres, et elles ont autant
d'importance que les métriques elles-mêmes.

**Jamais un chiffre unique.** Les résultats sont restitués en quatre blocs, chacun
décliné par maille : produits porteurs de signal actifs en test (**le chiffre de
tête**), produits sans signal avec la raison chiffrée, produits éteints en test
(ligne dédiée, score trivial signalé), et l'ensemble — fourni pour transparence,
jamais mis en avant. Un produit sans activité en test est prédit parfaitement par
n'importe quel modèle et gonflerait les métriques globales ; il est **marqué**, ni
exclu silencieusement, ni mélangé au chiffre de tête.

**Les métriques de deux mailles ne se comparent jamais.** Un MAE horaire est
mécaniquement plus grand qu'un MAE à 15 minutes : les comparer mesurerait la
maille, pas le modèle. **Le seul chiffre transversal légitime est le gain relatif
sur la moyenne mobile 4 semaines**, qui est sans dimension.

**L'évaluation se fait produit par produit, jamais en moyenne globale unique.** Un
modèle peut améliorer la moyenne en dégradant la majorité des produits ; la règle
impose de le voir.

**La part de créneaux masqués est rapportée systématiquement.** Les créneaux
suspects (0,42 % du panel) sont exclus du calcul d'erreur, et publier la part
exclue est ce qui rend le masque contrôlable par un lecteur extérieur.

## 5.4 La barre à franchir, mesurée

Le résultat central de cette étape est le tableau de la baseline **la plus
difficile à battre** pour chaque produit, à sa maille d'affectation. C'est le
chiffre que la modélisation devra passer.

### Maille 15 minutes

| Produit | Baseline à battre | MAE à battre | MAE réf. métier |
|---|---|---:|---:|
| retrait | persistance | **7,017** | 39,225 |
| mobile to mobile réception | lissage exponentiel | 7,023 | 10,103 |
| mobile to mobile emission | lissage exponentiel | 7,023 | 10,103 |
| versement propre | persistance | 6,665 | 12,173 |
| Paiment facture | lissage exponentiel | 1,731 | 1,820 |
| payement binga | lissage exponentiel | 1,720 | 1,860 |
| versement tiers | persistance | 1,403 | 2,684 |
| mobile to mobile Réception Confrère | lissage exponentiel | 1,263 | 1,438 |
| mobile to mobile emission Confrère | lissage exponentiel | 1,064 | 1,303 |
| CMI TO WALLET | lissage exponentiel | 1,051 | 1,185 |
| emission cash express | **zero** | 0,487 | 0,522 |
| Micro Paiement × 2 | lissage exponentiel | 0,104 | 0,184 |

### Maille heure

| Produit | Baseline à battre | MAE à battre | MAE réf. métier |
|---|---|---:|---:|
| Virement émis vers un confrère | **moyenne_mobile_4s** | 0,913 | 0,913 |
| Virement émis vers AWB | zero | 0,807 | 0,808 |
| Alimentation carte Floussy Propre | **moyenne_mobile_4s** | 0,718 | 0,718 |
| resiliation | **moyenne_mobile_4s** | 0,630 | 0,630 |
| distribution cash express | zero | 0,474 | 0,499 |

### Fréquence des baselines gagnantes

| Baseline la plus dure à battre | Produits (sur 42 évalués à leur maille) |
|---|---:|
| zero | **21** |
| lissage exponentiel | 11 |
| persistance | 7 |
| moyenne_mobile_4s | 3 |

**Le prédicteur zéro est la barre la plus dure sur 21 produits sur 42.** Ce chiffre
résume à lui seul la difficulté du problème : sur la moitié du panel, s'abstenir est
la meilleure stratégie au sens du MAE.

Il faut noter que la maille horaire est le seul endroit où la baseline métier est
elle-même la plus difficile à battre — sur 3 de ses 5 produits. C'est ce qui rendra
le gain du modèle C directement défendable, sans la nuance qui s'impose à 15 minutes
(§8.4).

### Un désaccord de métrique qui décide du résultat

Sur **18 produits sur 42**, le MAE et le RMSE ne désignent pas la même baseline la
plus difficile à battre. Dans 14 cas le MAE désigne le prédicteur zéro là où le
RMSE désigne le lissage exponentiel.

Ce n'est pas une incohérence mais un diagnostic : **le MAE est minimisé par la
médiane conditionnelle**, nulle dès que l'intensité passe sous environ 0,7. Sur une
série creuse, il couronne donc le prédicteur zéro **alors que la série porte du
signal**. Le RMSE et la déviance de Poisson visent la moyenne conditionnelle et ne
présentent pas ce défaut.

**Conséquence retenue** : annoncer « le modèle bat la meilleure baseline » n'a de
sens qu'en **nommant la métrique**. Ce point reste formellement ouvert dans le
journal des décisions.

### Stabilité inter-plis

L'écart-type inter-plis est une information qu'un découpage unique ne fournit
**jamais**. Un produit dont la performance varie fortement d'un pli à l'autre sera
difficile à modéliser, et son chiffre moyen ne veut pas dire grand-chose. Les
couples les plus instables, mesurés sur la référence métier par le coefficient de
variation du MAE :

| Maille | Produit | MAE moyen | Écart-type | Coef. de variation | Volume |
|---|---|---:|---:|---:|---:|
| 15min | Micro Paiement × 2 | 0,184 | 0,359 | **1,950** | 2 921 |
| jour | Alimentation Détaillant Tiers × 2 | 0,070 | 0,134 | 1,916 | 6 |
| jour | Paiement Commerçant ém./réc. | 1,641 | 2,969 | 1,810 | 220 |
| jour | Paiement Vignette | 1,633 | 1,895 | 1,161 | 256 |
| 15min | versement tiers | 2,684 | 2,436 | 0,908 | 52 005 |
| 15min | versement propre | 12,173 | 8,696 | 0,714 | 500 014 |
| heure | Alimentation carte Floussy Propre | 0,718 | 0,442 | 0,615 | 4 320 |
| jour | Extourne | 10,135 | 5,355 | 0,528 | 1 576 |

Cette dispersion sera l'argument central de plusieurs décisions ultérieures : un
gain moyen inférieur à la dispersion de sa propre mesure n'est pas interprétable.

> **Figure 5.1** — `reports/figures/06a_baselines_gagnantes.png`
> *Baseline la plus difficile à battre, par produit et par maille.* Elle rend
> visible la domination du prédicteur zéro sur la moitié du panel.

> **Figure 5.2** — `reports/figures/06a_stabilite_plis.png`
> *Dispersion inter-plis du MAE de la référence métier.* Elle justifie pourquoi les
> gains de faible amplitude ont été systématiquement rejetés.

> **Figure 5.3** — `reports/figures/06a_vue_metier_retrait.png` et
> `06a_vue_metier_virement_recu.png`
> *Vue métier : réel et baselines superposés sur une période représentative.* Elles
> montrent concrètement ce que chaque référence produit, et rendent visible le
> lissage des pics par la moyenne mobile.

---

# CHAPITRE 6 — MODÉLISATION

> **Distinction fondamentale.** Ce chapitre décrit les modèles **expérimentés**.
> Deux seulement ont été **retenus** dans la solution finale, et ils sont
> identifiés au chapitre 7. La longueur de la liste des essais ne doit pas laisser
> croire qu'ils sont tous en service.

## 6.1 Vue d'ensemble des expérimentations

| Famille | Groupe | Protocole | Résultat | Statut |
|---|---|---|---|---|
| **LightGBM Poisson** | A (13 produits) | 11 fenêtres de 28 j | MAE 2,4027 · biais **−0,1047** | **RÉFÉRENCE — retenu** |
| **LightGBM Poisson** | C (5 produits) | 4 plis de 56 j | **5/5** produits · +6,1 % médian | **RÉFÉRENCE — retenu** |
| LightGBM Tweedie p=1,1 | A | 11 fenêtres | −0,71 % MAE · biais −0,1625 | fermé |
| LightGBM Tweedie p=1,3 | A | 11 fenêtres | −1,53 % MAE · **biais +80 %** | fermé |
| LightGBM Tweedie p=1,5 | A | 11 fenêtres | −1,16 % MAE · biais −0,1876 | fermé |
| LightGBM Tweedie p=1,7 | A | 11 fenêtres | −0,03 % MAE · biais −0,2134 | fermé |
| XGBoost Poisson | A | 11 fenêtres | **+5,97 % MAE · 0/11 fenêtres** | fermé |
| CatBoost Poisson | A | 11 fenêtres | +4,45 % MAE · 1/11 | fermé |
| HistGradientBoosting | A | 11 fenêtres | **+10,73 % MAE** · 1/11 | fermé |
| Optimisation Optuna | A + C | étape dédiée | +0,06 % / +0,49 % | fermé |
| LightGBM 15 min sur groupe C | C | 4 plis | **0/5** produits · −46,4 % | tranché |
| Fusion des groupes B et C | B + C | 4 plis | ratio de volume 8,4 × 10⁹ | rejeté |
| Croston / SBA | A + C | — | non lancé, argumenté | fermé |
| ARIMA / SARIMA / Prophet | A + C | — | non lancé, argumenté | fermé |
| Random Forest | A | — | non lancé, argumenté | fermé |
| DeepAR / RNN | A | code présent, 0 résultat | fermé par argument | fermé |
| Un modèle par produit | C | instruit | coût ×5, bénéfice nul | rejeté |

Le total : **8 configurations comparées sur 11 fenêtres identiques** pour le
groupe A, **16 entraînements sur 4 plis officiels** pour le groupe C, et
**12 familles de modèles fermées** — dont 6 par mesure et 6 par argument
statistique explicite.

## 6.2 Le choix de la famille : pourquoi le gradient boosting

Trois propriétés du problème ont orienté vers les arbres de gradient boosté.

**La cible est un comptage entier positif, massivement à zéro.** Cela exclut d'emblée
les modèles à résidus gaussiens, et appelle une perte de type Poisson.

**Le panel est multi-produits avec un identifiant catégoriel.** LightGBM gère les
catégorielles nativement, sans encodage one-hot — ce qui, sur 46 modalités, évite
une explosion dimensionnelle et une perte d'interprétabilité.

**Le projet exige une importance de variables exploitable et un ratio de volume
lisible.** C'est une contrainte de restitution autant que de modélisation :
l'encadrant et le métier doivent pouvoir comprendre ce que le modèle utilise.

## 6.3 L'objectif : Poisson contre Tweedie

C'est l'expérimentation la plus longue du projet, et son résultat s'est inversé en
cours de route.

### Le point de départ : Poisson semblait condamné

Le ratio variance/moyenne est **partout très supérieur à 1** — médiane 2,7 sur les
21 produits porteurs de signal, maximum 261. Or Poisson suppose un ratio proche
de 1. L'EDA proposait donc de basculer sur **Tweedie** ou une binomiale négative.

### La réserve qui a sauvé la mesure

Ce ratio est **inconditionnel**. Une part de la dispersion vient de la structure —
jour/nuit, semaine/week-end — et non d'un excès de variance conditionnelle.
Basculer sur Tweedie dès ce stade serait revenu à **décider sur une mesure qui ne
répond pas à la question posée**. La mesure décisive se fait sur les **résidus**.

Poisson a donc été conservé comme objectif de référence, Tweedie devant être
comparé systématiquement, son paramètre de variance se calibrant entre 1,0 et 1,9 —
Poisson en étant le cas limite.

### Un piège de protocole qui inversait la conclusion

La comparaison a d'abord donné un résultat aberrant, et sa cause est
méthodologiquement instructive. **LightGBM fait dépendre la métrique d'arrêt
anticipé de l'objectif** : `poisson` s'arrête sur la déviance de Poisson,
`tweedie` sur celle de Tweedie. Laisser ce défaut fait varier **deux choses à la
fois** — la perte optimisée et la règle d'arrêt.

L'effet n'est pas résiduel, il est déterminant :

| Objectif | Itérations (arrêt natif) | MAE | Itérations (arrêt `l1`) | Δ MAE sous `l1` |
|---|---:|---:|---:|---:|
| `poisson` | 949 | 2,5598 | 820 | référence |
| `tweedie` p=1,3 | 372 | 2,5239 | 720 | −3,01 % |
| `tweedie` p=1,7 | **62** | **3,6011 (+40,7 %)** | **1 610** | **−1,24 %** |

Plus *p* augmente, plus la déviance de Tweedie plafonne tôt et coupe
l'apprentissage — jusqu'à 62 itérations contre 949. **Sous l'arrêt natif, Tweedie
1,7 paraît catastrophique ; sous l'arrêt `l1`, le même objectif tourne
1 610 itérations et gagne 1,24 %.** La conclusion s'inverse sans que la loi ait
changé : le protocole mesurait la règle d'arrêt, pas la fonction objectif.

**Règle de méthode adoptée** : toute comparaison de fonctions objectif impose
`metric: l1` comme critère d'arrêt à toutes les variantes. Ce n'est pas un réglage,
c'est une règle qui s'applique à toute expérience future opposant deux lois.

### Le résultat du balayage complet

Une fois le protocole assaini, le balayage complet de *p* sur 11 fenêtres donne :

| Modèle | MAE | MASE | RMSE | **Biais** | Δ MAE % | Signal/bruit |
|---|---:|---:|---:|---:|---:|---:|
| **LightGBM Poisson** | 2,4027 | 0,8560 | 5,2296 | **−0,1047** | référence | — |
| LightGBM Tweedie 1.3 | **2,3660** | 0,8442 | **5,1918** | −0,1889 | −1,53 | 0,59 |
| LightGBM Tweedie 1.5 | 2,3748 | 0,8396 | 5,2512 | −0,1876 | −1,16 | 0,65 |
| LightGBM Tweedie 1.1 | 2,3856 | 0,8511 | 5,2107 | −0,1625 | −0,71 | 0,38 |
| LightGBM Tweedie 1.7 | 2,4021 | **0,8363** | 5,3840 | −0,2134 | −0,03 | 0,01 |

**Tweedie 1.3 gagne effectivement sur le MAE — de 1,53 %.** Trois raisons
convergentes ont conduit à ne pas le retenir.

1. **Le gain est sous le bruit du dispositif.** Son rapport signal/bruit est de
   **0,59 < 1** : l'écart moyen est plus petit que sa propre dispersion
   inter-fenêtres. Il vaut à peine le double du bruit d'exécution (+0,79 %, §6.6).
2. **Il se paie par une aggravation du biais de +80 %**, sur **10 produits sur 13**,
   dans le sens de la sous-prévision.
3. **Le biais est dégradé pour tout p.** Ce n'est pas un mauvais réglage, c'est la
   loi qui **écrase les prévisions vers zéro**.

### Le diagnostic de surdispersion, revisité

Un résultat annexe mérite d'être signalé, car il contredit l'intuition de départ.
Le diagnostic de surdispersion inconditionnelle — variance de Pearson ≈ 32 à
15 minutes, ≈ 1 à l'heure — prédisait un effet fort à 15 minutes et nul à l'heure.
**C'est l'inverse qui s'est produit** : les seuls écarts concluants sont à l'heure.
Ce qui a décidé n'est pas la surdispersion mais le **rapport signal/bruit du
protocole**.

Mieux : la surdispersion à 15 minutes **n'est pas structurelle**. La valeur de ≈ 31
est portée par **une seule fenêtre sur onze** — celle d'un événement de mars 2026 —
et la médiane des fenêtres est de l'ordre de 2.

À la maille horaire, la variance de Pearson vaut **1,188** pour 1,000 attendu sous
Poisson, et le ratio variance/moyenne des 5 produits va de 1,31 à 1,70 : c'est le
régime le plus proche de Poisson du catalogue. **Tweedie n'y a donc pas été lancé**,
et c'est un choix argumenté, non une omission.

> **Figure 6.1** — `reports/figures/selection_tweedie_arbitrage.png` et
> `selection_tweedie_par_produit.png`
> *Arbitrage MAE contre biais pour la famille Tweedie.* Elles montrent que le gain
> de MAE et la dégradation du biais vont systématiquement de pair.

## 6.4 Les implémentations concurrentes

Trois bibliothèques alternatives ont été évaluées **sur les 11 mêmes fenêtres**,
avec les mêmes variables et un objectif de Poisson :

| Modèle | MAE | Δ MAE % | Δ RMSE % | Biais | Fenêtres gagnées |
|---|---:|---:|---:|---:|---:|
| **LightGBM Poisson** | **2,4027** | référence | référence | **−0,1047** | — |
| CatBoost Poisson | 2,5294 | +4,45 | +4,75 | −0,1179 | 1 / 11 |
| XGBoost Poisson | 2,5461 | +5,97 | +11,35 | −0,1492 | **0 / 11** |
| HistGradientBoosting | 2,6816 | **+10,73** | **+25,03** | −0,1985 | 1 / 11 |

**Les trois dégradent le MAE, le RMSE et le biais simultanément**, et perdent 10 ou
11 fenêtres sur 11. La conclusion est nette : **l'implémentation du booster n'est
pas un levier** sur ce problème.

### Un défaut de dispositif qui aurait produit une conclusion fausse

Le cas CatBoost mérite d'être rapporté, car il a failli produire un résultat erroné
et **silencieux**.

Sous `loss_function="Poisson"`, CatBoost optimise en interne le **prédicteur
linéaire** log(μ), et sa métrique `MAE` intégrée est évaluée sur cette échelle
brute : elle mesure |log(μ) − y|, non |μ − y|. LightGBM, avec `metric: l1`, mesure
bien |μ − y|. **Les deux protocoles portent le même nom et ne mesurent pas la même
chose.**

| Itération | MAE natif CatBoost | Déviance de Poisson | MAE réel des comptages |
|---:|---:|---:|---:|
| 0 | 7,76 | 0,67 | — |
| 45 | **7,24 (minimum)** | −20,24 | — |
| 200 | 7,61 | −21,37 | — |
| 1199 | 7,82 | **−21,47 (minimum)** | **1,85** |

La quantité surveillée par l'arrêt anticipé **augmente pendant que le modèle
s'améliore réellement**. L'arrêt se déclenchait donc à la 46ᵉ itération — là où
LightGBM en retient de 411 à 1 828 — et le CatBoost publié aurait été un modèle
tronqué prédisant une quasi-constante. Il aurait perdu la comparaison **par un
défaut de dispositif et non par ses qualités propres**.

Rien ne le signalait : aucune erreur levée, courbe d'arrêt d'apparence normale.
Le correctif a consisté à écrire une métrique personnalisée exponentiant le
prédicteur avant de calculer l'écart absolu.

**Règle de méthode adoptée** : comparer les itérations retenues entre
implémentations, et considérer **tout écart d'un ordre de grandeur comme un défaut
de dispositif jusqu'à preuve du contraire**.

## 6.5 Deux découvertes de dispositif qui ont dominé les gains de modélisation

Le résultat le plus contre-intuitif du projet est que **les deux plus gros gains
n'ont pas été obtenus en changeant de modèle, mais en corrigeant le protocole
d'entraînement.**

### Le produit batch faisait diverger le modèle 15 minutes

Un diagnostic de périmètre, à pli et graine identiques, a révélé ceci :

| Périmètre d'entraînement | Produits | Itérations retenues | MAE sur `retrait` |
|---|---:|---:|---:|
| `tous_produits` | 40 | **1** | **2 752,3** |
| `tous_sauf_batch` | 38 | 69 | 8,57 |
| `produits_servis` | 13 | 133 | 5,99 |

Un créneau de `Virement reçu` atteint **100 711 transactions**. Sous perte de
Poisson, ces lignes portent un gradient écrasant : le modèle divergeait dès le
premier tour et l'arrêt anticipé le figeait **à une itération**. Un modèle figé à
une itération prédit une constante. Toutes les mesures de la maille 15 minutes en
découlaient.

### L'arrêt anticipé était jugé sur les mauvais produits

Un second défaut, plus subtil, a été découvert ensuite. Le jeu de validation qui
pilote l'arrêt anticipé recevait **tous** les produits, alors que l'entraînement
était filtré par périmètre. Le modèle était donc jugé, pour décider quand
s'arrêter, sur des produits qu'il n'avait jamais appris : sa perte de validation
plafonnait tôt et l'arrêt se déclenchait prématurément.

Le symptôme qui a mis sur la piste n'avait aucun sens : à la maille heure, retirer
deux produits de l'entraînement dégradait le modèle sur cinq autres — ce qui est
impossible.

Effet mesuré du correctif, même pli, même graine, seul le périmètre du jeu d'arrêt
changeant :

| Maille | Périmètre | Itérations (validation non filtrée → filtrée) | MAE |
|---|---|---|---|
| `15min` | `tous_sauf_batch` | 66 → **1 121** | 3,426 → **2,543** |
| `heure` | `tous_sauf_batch` | 103 → **702** | 1,387 → **0,657** |
| `15min` | `produits_servis` | 111 → **949** | 2,975 → **2,546** |

**26 % d'amélioration sans toucher un seul hyperparamètre.** À titre de
comparaison, l'étude d'optimisation d'hyperparamètres en a rapporté **0,06 %**.

C'est l'enseignement le plus transférable du projet : sur un panel hétérogène,
**la définition du périmètre d'entraînement et de la validation d'arrêt pèse deux
ordres de grandeur de plus que le réglage du modèle.**

### Le périmètre finalement retenu

Une fois l'arrêt anticipé rendu équitable, l'ablation de périmètre donne une
lecture nette :

| Maille | `tous_sauf_batch` | `produits_servis` | Écart |
|---|---:|---:|---:|
| `15min` | 2,5433 | 2,5462 | **0,1 %** |
| `heure` | 0,6572 | 0,6548 | **0,4 %** |

À 15 minutes les deux variantes sont **indiscernables** : les 25 produits creux ne
sont ni utiles ni nuisibles. À l'heure l'écart est franc en faveur de
`produits_servis` — 5 produits sur 5 au niveau de leur baseline, contre 1 sur 5
pour `tous_produits`.

**Décision** : le périmètre d'entraînement est `produits_servis` aux mailles
15 minutes et heure. C'est ce qui **infirme** l'hypothèse du partage de forme
évoquée en §3.4.

> **Figure 6.2** — `reports/figures/06c_ablation.png`
> *Résultats de l'ablation de périmètre et de variables.* Elle montre l'écart nul
> entre périmètres à 15 minutes et l'écart franc à l'heure.

## 6.6 L'optimisation d'hyperparamètres : conservée, non appliquée

Une étude Optuna a été conduite sur les deux mailles. Mesurée contre un témoin à
dispositif rigoureusement égal — mêmes plis, même périmètre, même arrêt anticipé,
seuls les hyperparamètres diffèrent — son apport est **nul** :

| Maille | Hyperparamètres figés | Optimisés | Apport | Durée de l'étude |
|---|---:|---:|---:|---:|
| `15min` | 2,546 | 2,5444 | **+0,06 %** | 29 161,8 s |
| `heure` | 0,655 | 0,6519 | **+0,49 %** | 1 678,9 s |

L'écart-type inter-plis du MAE va de 0,03 à 4,18 selon le produit : **le gain est
inférieur de deux à trois ordres de grandeur à la dispersion de la mesure.**

Un second motif porte sur la qualité de l'étude elle-même. L'élagage a supprimé 37,
25 et 41 essais sur 50, laissant 13, 25 et 9 essais complets. L'échantillonneur
n'en modélise que les essais complets et en exige 10 pour quitter son amorçage
aléatoire — **à la maille jour il ne l'a jamais quitté**. La preuve est directe :
les hyperparamètres retenus au jour sont identiques au dernier chiffre à ceux de
15 minutes, même tirage sélectionné deux fois.

**Décision** : les hyperparamètres Optuna sont **conservés dans un fichier annexe
mais ne sont pas appliqués**. Les hyperparamètres effectifs restent ceux, figés, de
la configuration principale.

Un incident mérite d'être rapporté, car il illustre l'écart entre une décision et
son application. Cette décision est **restée lettre morte** un temps : le code
lisait la clé des hyperparamètres optimisés et l'écrasait par-dessus les valeurs
figées. Or les valeurs retenues au jour venaient d'un tirage d'amorçage recopié,
dont un `min_data_in_leaf` de 369 dépasse ce qu'une maille de 9 700 lignes peut
fournir : appliqué par défaut, il rendait **tout découpage impossible** — le modèle
se figeait à une itération et prédisait une constante, **sans lever la moindre
erreur**. Deux tests de bon sens l'ont révélé.

### Le plancher d'interprétabilité

Une mesure incidente a fixé une borne utile à toute la suite. LightGBM Poisson a
été exécuté **deux fois sur le même protocole**, avec les mêmes itérations
retenues : MAE 2,4027 et 2,4218, soit **+0,79 %**.

Le modèle est identique — mêmes variables, même périmètre, mêmes itérations. L'écart
se concentre sur deux fenêtres, dont la moins convergée (182 itérations), la plus
sensible au non-déterminisme d'exécution. Il représente **0,04 écart-type** de la
dispersion inter-fenêtres.

**Conséquence** : tout gain inférieur à +0,79 % n'est pas interprétable, et chaque
challenger est comparé à la référence **de sa propre campagne**.

## 6.7 Les modèles écartés sans expérimentation

Six familles ont été fermées par argument, et chaque argument est explicite.

| Modèle | Justification |
|---|---|
| **Croston / SBA** | Croston décompose une demande intermittente en **intervalle** entre événements et **taille** des événements. Sur nos séries la taille est **quasi constante** (1 à 2 transactions par créneau non nul) ; le seul paramètre variable est le **taux d'occurrence**, précisément ce qu'une régression de Poisson modélise directement, avec une meilleure calibration du volume. Croston ne produit en outre ni comptage entier calibré, ni ratio de volume interprétable, et ne peut exploiter ni le panel multi-produits ni les variables calendaires |
| **ARIMA / SARIMA** | Résidus gaussiens inadaptés à 82–93 % de zéros ; univarié, donc incapable d'exploiter le panel et le calendaire |
| **Prophet** | Conçu pour des séries journalières lisses ; à 15 minutes sur des comptages creux, produit des prévisions négatives |
| **Random Forest** | Pas d'objectif Poisson natif ; les quatre boosters ont déjà échoué |
| **Un modèle par produit** | Instruit et rejeté : produits homogènes, `produit` en catégorielle les différencie déjà, coût ×5 pour bénéfice nul |
| **DeepAR / RNN** | Voir ci-dessous |

**DeepAR est la seule branche que l'audit a trouvée ouverte** — code présent,
aucun résultat produit. Elle a été fermée **par argument, et ce statut est affiché
comme tel** :

1. Le préalable empirique manque : quatre implémentations de boosting ont été
   évaluées, les trois challengers dégradent de +4,45 % à +10,73 %.
2. Le diagnostic pointe ailleurs : le seul gain mesuré du projet est **calendaire**.
   Un modèle séquentiel profond ne répond à aucune hypothèse formulée sur ces
   séries.
3. Le compromis coût/interprétabilité est défavorable : le projet exige un ratio de
   volume, un biais lisible et une importance de variables exploitable.

L'infrastructure d'intégration est néanmoins préservée : si un travail ultérieur
produit les artefacts DeepAR sur les 11 mêmes fenêtres, le notebook de comparaison
les intègre sans réécriture, le format attendu étant documenté. **Aucune valeur
n'est inventée** : sa ligne figure en « en attente ».

## 6.8 Les quatre leviers d'amélioration, et lequel reste ouvert

C'est ce faisceau, plus que chaque expérience prise isolément, qui rend la
conclusion de la modélisation robuste.

| Levier | Expérience conduite | Résultat | Statut |
|---|---|---|---|
| **Hyperparamètres** | Optuna, deux mailles | +0,06 % / +0,49 % | **épuisé** |
| **Variables** | trois ablations indépendantes (importance, ratios, dynamique) | aucun apport | **saturé** |
| **Loi (objectif)** | balayage complet de *p*, 11 fenêtres | écrasement vers zéro | **fermé** |
| **Implémentation** | XGBoost, CatBoost, HistGB | +4,45 % à +10,73 % | **fermé** |
| **Calendrier** | interaction Ramadan × créneau | **+1,95 % en régime Ramadan** | **seul levier ouvert** |

> **Le fait le plus instructif du projet.** Quatre leviers sur cinq sont fermés, et
> le seul qui ait produit un gain se situe **là où la théorie le prédisait** :
> l'interaction Ramadan × créneau, que l'EDA recommandait dès l'origine et qui n'a
> jamais été implémentée. **Les gains restants sont calendaires, pas
> algorithmiques** — changer de famille de modèles ne peut pas les atteindre.

Une nuance importante sur ce gain : toute expérience Ramadan est **diluée par
9 plis muets sur 11**, le Ramadan n'étant présent que dans deux fenêtres. Le
+1,95 % est mesuré en régime Ramadan, pas en moyenne globale.

---

# CHAPITRE 7 — SÉLECTION ET ARCHITECTURE FINALE

## 7.1 La décision de sélection, et le critère qui a tranché

> **LightGBM Poisson est retenu pour les deux modèles ML du projet. Nombre total de
> modèles d'apprentissage : 2.**

Le critère qui tranche **n'est pas le MAE** — sur lequel Tweedie 1.3 gagne de
1,53 % — mais le **biais**, où LightGBM Poisson domine **tous** les modèles testés
sans exception :

| Modèle | Biais | Distance à zéro |
|---|---:|---:|
| **LightGBM Poisson** | **−0,1047** | **0,1047** |
| CatBoost Poisson | −0,1179 | 0,1179 |
| XGBoost Poisson | −0,1492 | 0,1492 |
| LightGBM Tweedie 1.1 | −0,1625 | 0,1625 |
| LightGBM Tweedie 1.5 | −0,1876 | 0,1876 |
| LightGBM Tweedie 1.3 | −0,1889 | **0,1889 (+80,5 %)** |
| HistGradientBoosting | −0,1985 | 0,1985 |
| LightGBM Tweedie 1.7 | −0,2134 | 0,2134 |

**Tous les challengers, sans exception, s'éloignent de zéro — et toujours dans le
sens de la sous-prévision.** L'argument métier est direct : pour un objectif de
dimensionnement, une prévision légèrement moins précise mais bien calibrée vaut
mieux qu'une prévision plus précise qui sous-estime systématiquement l'affluence.
Sous-prévoir davantage se traduit en attente client aux heures de pointe.

Une réserve est portée explicitement au dossier : **Tweedie 1.3 reste le candidat
le plus sérieux**. Si le besoin métier rendait la sous-prévision acceptable — ou si
elle était corrigée par un recalage *a posteriori* — sa réévaluation serait
légitime. En l'état, elle ne l'est pas.

Un point de méthode : **aucun entraînement n'a été relancé pour cette étape de
sélection**, et c'est une décision argumentée, pas une omission. Quinze branches
expérimentales sur seize étaient déjà fermées sur le protocole officiel, avec
artefacts traçables. Le travail a consisté à consolider, vérifier la comparabilité,
et trancher.

## 7.2 Architecture finale

```
                          CLASSE 1 — ML ADAPTÉ
                            (18 produits servis par ML)
                                   |
              +--------------------+--------------------+
              |                                         |
              v                                         v
     MODÈLE A : LGBM 15 min                    MODÈLE C : LGBM horaire
     objectif poisson                          objectif poisson
     1100 arbres, 47 variables                 300 arbres, 43 variables
     13 produits                               5 produits
              |                                         |
              v                                         v
        Sous-groupe A                            Sous-groupe C
        maille de service 15 min                 maille de service 1 h
                                                 (15 min = clé uniforme ÷4)
        retrait                                  Virement émis vers un confrère
        versement propre                         Virement émis vers AWB
        versement tiers                          resiliation
        mobile to mobile ém. / réc.              distribution cash express
        mobile to mobile ém. / réc. Confrère     Alimentation carte Floussy Propre
        CMI TO WALLET
        Paiment facture                    - - - - - - - - - - - - - - - -
        payement binga                     Sous-groupe B (2 produits)
        emission cash express              série unique, éteinte 2025-10-20
        Micro Paiement - Pmt com. ém./réc. → règle zero_marque, non-ML

              NOMBRE TOTAL DE MODÈLES ML : 2
```

## 7.3 Classe 1 — les deux modèles d'apprentissage

### Modèle A — LightGBM 15 minutes

| Élément | Valeur |
|---|---|
| Artefact | `models/final_15min.txt` (7 846 736 octets) |
| Maille | 15 min, en apprentissage **et** en service |
| Objectif | `poisson` |
| `metric` | `l1` |
| `num_iterations` | **1100**, fixe |
| Arrêt anticipé | **aucun** |
| Validation terminale | **aucune** |
| Variables | **47**, noms et ordre figés |
| Catégorielles natives | `produit`, `regime_tarifaire` |
| `learning_rate` | 0,05 |
| `num_leaves` | 63 |
| `min_data_in_leaf` | 200 |
| `feature_fraction` | 0,8 |
| `bagging_fraction` / `bagging_freq` | 0,8 / 1 |
| `lambda_l2` | 1,0 |
| Graine | 42 |
| Entraînement | 2025-01-15 → 2026-05-17 — **486 jours, 601 944 lignes** |
| Périmètre | `produits_servis` — 13 produits |

**Pourquoi 1100 itérations, et pourquoi pas une moyenne.** Le modèle final n'a
**aucune fenêtre de validation** : le nombre d'itérations ne peut pas être découvert
par arrêt anticipé, il doit être fixé à l'avance.

Les meilleures itérations des **11 fenêtres** du backtesting s'étalent de **411 à
1 828** — un facteur 4,4. Leur moyenne (887) aurait été un choix par défaut, pas un
choix raisonné : elle ne dit rien du **coût** d'une erreur, qui n'est pas
symétrique. Rester sous l'optimum d'une fenêtre laisse du signal inexploité ; le
dépasser fait sur-ajuster, et la courbe de MAE remonte plus vite qu'elle n'était
descendue.

Le critère retenu est donc le **regret** : pour chaque valeur candidate, l'écart au
MAE optimal de chaque fenêtre. **1100 minimise le regret moyen** — 0,80 % en
moyenne, 3,93 % au pire cas sur les onze fenêtres.

**Pourquoi aucune validation terminale.** Amputer le développement d'une fenêtre
terminale pour re-choisir un nombre d'itérations **déjà décidé** coûterait des
données d'entraînement sans rien apprendre de neuf. Un second choix, fait sur une
seule fenêtre, serait par ailleurs moins fiable que celui fait sur onze — c'est
précisément la dispersion inter-fenêtres qui rend un choix mono-fenêtre peu
crédible.

### Modèle C — LightGBM horaire

| Élément | Valeur |
|---|---|
| Artefact | `models/final_heure.txt` (2 099 312 octets) |
| SHA-256 | `a509187c18af12e3be8241670dd83558b6f40fb5381bbc0889be685f1a396716` |
| Maille | 1 h en apprentissage ; service 1 h, restitution 15 min par clé uniforme ÷4 |
| Objectif | `poisson` |
| `metric` | `l1` |
| `num_iterations` | **300**, fixe |
| Arrêt anticipé | **aucun** |
| Variables | **43**, noms et ordre figés |
| Catégorielles natives | `produit`, `regime_tarifaire` |
| Hyperparamètres | identiques à ceux du modèle A |
| Graine | 42 |
| Entraînement | 2025-01-08 → 2026-05-17 — **495 jours, 59 400 lignes** |
| Périmètre | `produits_servis` — 5 produits |

**Pourquoi la maille heure.** La question a été tranchée par mesure directe : à
l'heure, **5 produits sur 5** battent leur meilleure baseline (gain médian
+6,1 %) ; à 15 minutes, **0 sur 5** (−46,4 %). La restitution 15 minutes reste
possible par clé uniforme ÷4 — méthode démontrée, les 5 produits étant
statistiquement uniformes intra-heure (test du χ², p de 0,065 à 0,768) et le profil
appris n'apportant rien (−0,53 % à +0,48 %, sans signe stable). C'est une étape de
**service**, pas d'apprentissage.

**Pourquoi 43 variables et non les 47 du modèle A.** **Ce n'est pas un
sous-ensemble.** Les décalages et fenêtres sont définis **en pas de la maille** : à
l'heure, `lag_24` et `lag_168` jouent le rôle que `lag_96` et `lag_672` jouent à
15 minutes. La correspondance est **fonctionnelle, jamais nominale**, et transposer
les 47 aurait été une erreur.

**L'ordre des variables fait partie de la décision.** Il diffère de celui du modèle
A dès la deuxième position — `creneau` y est en 2ᵉ, contre 4ᵉ à 15 minutes.
LightGBM stocke ses variables **par position** : un jeu horaire servi dans l'ordre
15 minutes prédirait faux **sans lever la moindre erreur**. Deux garde-fous
coexistent et sont vérifiés l'un contre l'autre — le jeu de A est refusé par le
contrôle de C, et réciproquement.

**Pourquoi 300 itérations.** La règle appliquée est celle, **pré-enregistrée**, du
modèle A : minimiser le regret moyen. Aucune règle nouvelle n'a été inventée
pour C.

| Itérations | Regret moyen % | Regret max % | MAE projet | Biais |
|---:|---:|---:|---:|---:|
| 200 | 0,417 | 0,979 | 0,6548 | −0,0196 |
| 250 | 0,246 | 0,848 | 0,6537 | −0,0209 |
| **300** | **0,176** | **0,615** | **0,6532** | **−0,0241** |
| 400 | 0,225 | 0,301 | 0,6533 | −0,0271 |
| 600 | 0,212 | 0,488 | 0,6531 | −0,0380 |

Deux remarques de lecture sont portées au dossier sans modifier le résultat : le
critère **minimax** donnerait 400 (regret max 0,301 %), mais le projet retient le
regret **moyen**, comme pour A ; et le biais se dégrade de façon **monotone** avec
les itérations (ratio de volume 0,972 à 100 itérations → 0,897 à 2 000), ce qui
place 300 dans la zone où le MAE est plat *et* le biais encore contenu — cohérent
avec le critère qui a tranché la sélection.

### Une propriété commune : les listes de produits ne sont écrites nulle part

Ni les 13 produits de A ni les 5 de C ne figurent en dur dans le code. Ils se
déduisent de la configuration de maille via une fonction unique, **source unique de
vérité**. Seul l'**effectif** attendu est déclaré, comme contrôle : un produit
déporté sans décision fait tomber le compte et **arrête le pipeline**.

### Sous-groupe B — la règle `zero_marque`

| Élément | Valeur |
|---|---|
| Produits | `Paiement Commerçant emission`, `Paiement commerçant réception` |
| Nature | **une seule série** — 53 240 valeurs comparées, 53 240 identiques, corrélation 1,0000000000 |
| État | **éteinte le 2025-10-20** ; dernière transaction le 2026-02-07 ; 99 jours finaux à zéro |
| Stratégie gelée | prévision **0** + mention obligatoire « produit inactif depuis le 2025-10-20 » |
| Garde-fou | volume mensuel ≥ 10 transactions ⇒ règle suspendue et produit ré-instruit |
| Test | **non ouvert** — aucune métrique |
| Verdict | **aucun apport ; ML non justifié.** GO pour gel |

**Il n'y a pas de performance à geler, et c'est le résultat de l'étude.** Les quatre
plis officiels débutent tous après la rupture, et le pli 4 a un volume réel **nul** :
le protocole ne peut pas évaluer un modèle ici.

Une preuve expérimentale a été produite. L'option « fusionner B et C » a été
réellement testée :

| Pli | MAE | Ratio de volume |
|---:|---:|---:|
| 1 | 0,195 | 1,25 |
| 2 | 0,027 | 2,74 |
| 3 | 0,008 | 10,01 |
| 4 | **0,006** | **8,4 × 10⁹** |

Le MAE **diminue** pli après pli et paraît excellent ; le ratio de volume **diverge
de neuf ordres de grandeur**. Le MAE est minuscule parce que la cible est nulle.
C'est le piège de l'abstention dans sa forme la plus pure.

Le point important pour le service est que **la prévision zéro doit être marquée,
pas nue** : le dashboard afficherait sinon un 0 indiscernable d'un vrai zéro
d'activité. C'est tout le sens du suffixe `_marque`.

> **La sortie de la Classe 1 du sous-groupe B est proposée mais non appliquée.**
> Le reclassement d'un produit hors de la Classe 1 est une **décision de périmètre
> qui relève de l'encadrant**. Aucune ligne de configuration n'a été modifiée.

## 7.4 Classe 2 — trois règles gelées, maille jour

| Produit | Règle | Définition exacte |
|---|---|---|
| **Virement reçu** | règle de paie mensuelle | jour de paie → **médiane des 3 derniers volumes de paie** ; sinon **moyenne 56 jours** de la série **privée de ses jours de paie**. Jour de paie = dernier jour ouvré du mois, **reporté au lundi ouvré suivant si c'est un vendredi** |
| **Annulation cash express** | MM7 | moyenne mobile 7 jours, `shift(1)` **avant** `rolling`, `min_periods` = 7 |
| **Retour Cash Express** | MM56 **glissante** | moyenne mobile 56 jours, convention glissante, `shift(1)` avant `rolling` |

Deux qualités de la règle de paie méritent d'être soulignées pour la production :
elle est **entièrement déterminée par le calendrier** et ne consomme aucune
observation de la cible pour dater l'événement — elle est donc calculable à
n'importe quelle date future, ce qui la distingue d'une détection de pic *a
posteriori* ; et l'exclusion des jours de paie du niveau courant évite qu'un batch
de ~94 000 transactions reste sept jours dans la fenêtre et gonfle toutes les
prévisions suivantes.

**Une simplification utile au pipeline** : MM7 et MM56 partagent la même forme de
définition, et l'égalité fonctionnelle a été vérifiée — la règle de moyenne mobile
à k=7 est **bit à bit identique** à MM56 appliquée avec k=7. Les deux règles sont
donc **un seul mécanisme paramétré**.

Un piège de nomenclature a été désarmé explicitement : **deux conventions portent
le nom MM56**, une glissante et une constante par pli. La convention gelée est la
**glissante**, et une assertion d'alias le vérifie. Le chiffre de développement de
référence est **+8,98 %**, non les +11,41 % de la convention écartée.

## 7.5 Classe 3 — 23 produits hors périmètre

### Les 10 produits étudiés individuellement

| Produit | Raison documentée de l'exclusion |
|---|---|
| **Extourne** | aucune des 9 méthodes testées ne bat le prédicteur zéro en MAE, sur aucun pli ; le placement intra-journalier échoue au pli le plus récent (19,8 % de volume bien placé). Décision explicitement **provisoire** |
| **Paiement Vignette** | erreur de volume de 83,3 % (seuil 50 %) ; une seule campagne pour apprendre, et elle ne ressemble pas à celle à prévoir (29 jours d'écart, facteur 6) |
| **Prélèvement CNSS** | le volume est prévisible (±15 %) mais **la date ne l'est pas** : jour du mois de 17 à 21 sans ancrage calendaire, 12 événements au total. **Exclu et non publié** |
| **Alimentation Détaillant émission** | la meilleure règle échoue à 4 des 6 conditions pré-enregistrées (MASE 1,1182 ; ratio de volume 0,588 ; biais jusqu'à −55 %) |
| **Alimentation Détaillant réception** | copie stricte de l'émission (corrélation 1,0000000000) |
| **Retrait Détaillant émission** | ratio de volume 0,47 sur les deux plis juges (borne 0,70) ; couverture d'événements **0/32** ; biais −0,25 |
| **Retrait Détaillant réception** | identique bit à bit à l'émission |
| **Alimentation carte Floussy Tier** | aucune structure prédictive démontrée ; la moyenne mobile **perd contre zéro** (IC 95 % [−0,235 ; −0,003]) |
| **Paiement Commerçant emission Confrère** | aucune baseline ne bat zéro sur aucun pli ; l'oracle lui-même perd de 16 à 49 % ; niveau non stationnaire. **Exclusion temporaire**, service à zéro. Le produit **n'est pas éteint** (dernière transaction le 2026-05-15) |
| **Paiement Télecom** | **cas non tranché** — plus aucune transaction depuis le 2025-11-29, volume de test nul. En attente d'arbitrage métier |

### Le groupe G — 13 produits inévaluables

**Diagnostic commun** : **123 transactions au total sur 502 jours**, soit
**0,0016 % du volume de développement**. Le dénominateur du MASE est sous le seuil
d'instabilité **pour les 13 produits**, d'un facteur 69 à l'infini, et le repli sur
la déviance de Poisson ne sauve rien sur une série nulle dans trois plis sur quatre.

| Produit | Volume dév. | Jours actifs | Plis actifs |
|---|---:|---:|:---:|
| Paiement commerçant réception Confrère | 35 | 32 | 3 |
| Alimentation Détaillant émission Tiers | 17 | 15 | 1 |
| Alimentation Détaillant réception Tiers | 16 | 14 | 1 |
| Transfert Wafacash | 14 | 14 | 1 |
| CTM | 9 | 5 | 1 |
| CASH IN EMISSION | 7 | 3 | 1 |
| MINTROUTE | 7 | 4 | 1 |
| CASH IN RECEPTION | 6 | 2 | 1 |
| Réception de Regul | 6 | 5 | 1 |
| Commerçant to commerçant emission | 3 | 3 | 1 |
| Commerçant to commerçant réception | 3 | 3 | 1 |
| Micro Paiement - C2C Emission | **0** | 0 | **0** |
| Micro Paiement - C2C Réception | **0** | 0 | **0** |

> **Aucune métrique du protocole n'est définissable sur ces séries.** Ce n'est pas
> un problème de choix de métrique ni d'algorithme.

## 7.6 Le tableau maître des 46 produits

`N/A` signifie **non défini ou non mesuré**, jamais « zéro ». Aucun résultat de
validation ne figure ici comme résultat de test.

| # | Produit | Cl. | Maille | Modèle / stratégie | MASE test | MAE test | Biais | Gain | Verdict |
|---:|---|---|---|---|---:|---:|---:|---:|---|
| 1 | CMI TO WALLET | 1-A | 15 min | LightGBM A | 0,6190 | 0,9439 | −0,0063 | +11,02 % | performant |
| 2 | Micro Paiement - Pmt commerçant Emission | 1-A | 15 min | LightGBM A | 0,0061 | 0,0029 | +0,0000 | −54,17 % | voir §9.4 |
| 3 | Micro Paiement - Pmt commerçant Réception | 1-A | 15 min | LightGBM A | 0,0061 | 0,0029 | +0,0000 | −53,53 % | voir §9.4 |
| 4 | Paiment facture | 1-A | 15 min | LightGBM A | 1,3685 | 1,9326 | −0,1406 | +13,82 % | faible |
| 5 | emission cash express | 1-A | 15 min | LightGBM A | 1,0261 | 0,4811 | −0,0021 | +10,58 % | faible |
| 6 | mobile to mobile Réception Confrère | 1-A | 15 min | LightGBM A | 0,8333 | 1,0844 | +0,0128 | +18,67 % | performant |
| 7 | mobile to mobile emission | 1-A | 15 min | LightGBM A | 0,6039 | 5,8444 | −0,1964 | +35,46 % | performant |
| 8 | mobile to mobile emission Confrère | 1-A | 15 min | LightGBM A | 0,8643 | 1,0455 | +0,0645 | +22,70 % | performant |
| 9 | mobile to mobile réception | 1-A | 15 min | LightGBM A | 0,6039 | 5,8441 | −0,1920 | +35,47 % | performant |
| 10 | payement binga | 1-A | 15 min | LightGBM A | 1,2184 | 1,9090 | −0,0545 | +16,38 % | faible |
| 11 | retrait | 1-A | 15 min | LightGBM A | **0,0903** | 4,4619 | −0,3794 | **+87,68 %** | performant |
| 12 | versement propre | 1-A | 15 min | LightGBM A | 0,3517 | 2,9800 | −0,2003 | +36,16 % | performant |
| 13 | versement tiers | 1-A | 15 min | LightGBM A | 0,3526 | 0,5870 | −0,0014 | +12,26 % | performant |
| 14 | Alimentation carte Floussy Propre | 1-C | heure | LightGBM C | **2,9433** | 1,2158 | +0,0714 | +9,57 % | faible |
| 15 | Virement émis vers AWB | 1-C | heure | LightGBM C | 0,7342 | 0,6285 | +0,0027 | +12,74 % | performant |
| 16 | Virement émis vers un confrère | 1-C | heure | LightGBM C | **0,6295** | 0,6082 | +0,0270 | +12,10 % | performant |
| 17 | distribution cash express | 1-C | heure | LightGBM C | 1,0427 | 0,5350 | −0,0011 | +9,66 % | faible |
| 18 | resiliation | 1-C | heure | LightGBM C | 0,7094 | 0,4817 | +0,0003 | +15,07 % | performant |
| 19 | Paiement Commerçant emission | 1-B | jour | `zero_marque` | N/A | N/A | N/A | N/A | aucun apport ; ML non justifié |
| 20 | Paiement commerçant réception | 1-B | jour | `zero_marque` (même série) | N/A | N/A | N/A | N/A | aucun apport ; ML non justifié |
| 21 | Annulation cash express | 2 | jour | MM7 | **0,5201** | 1,4748 | −0,0342 | **+16,40 %** | confirmé au test |
| 22 | Retour Cash Express | 2 | jour | MM56 glissante | 0,7420 | 0,6265 | +0,0672 | +3,82 % | confirmé au test |
| 23 | Virement reçu | 2 | jour | règle paie mensuelle | 0,7346 | 5 398,3011 | **+1 667,65** | +15,97 % | dégradé — sous réserve |
| 24 | Alimentation Détaillant émission | 3 | jour | aucune méthode retenue | N/A | N/A | N/A | N/A | règle simple insuffisante |
| 25 | Alimentation Détaillant réception | 3 | jour | idem émission (série identique) | N/A | N/A | N/A | N/A | règle simple insuffisante |
| 26 | Alimentation carte Floussy Tier | 3 | jour | statistique de dimensionnement | N/A | N/A | N/A | N/A | aucune stratégie fiable |
| 27 | Extourne | 3 | jour déclarée | aucune prévision fiable | N/A | N/A | N/A | N/A | non prévisible à 15 min |
| 28 | Paiement Commerçant emission Confrère | 3 | jour | service à zéro + réexamen | N/A | N/A | N/A | N/A | historique post-relance insuffisant |
| 29 | Paiement Télecom | 3 | jour | aucune — arbitrage métier | N/A | N/A | N/A | N/A | non tranché |
| 30 | Paiement Vignette | 3 | jour | aucune — information métier requise | N/A | N/A | N/A | N/A | calendrier des campagnes requis |
| 31 | Prélèvement CNSS | 3 | aucune | aucune — date d'échéance manquante | N/A | N/A | N/A | N/A | exclusion, non publié |
| 32 | Retrait Détaillant émission | 3 | jour | aucune — ne pas modéliser | N/A | N/A | N/A | N/A | aucune valeur ajoutée démontrée |
| 33 | Retrait Détaillant réception | 3 | jour | idem émission (identique bit à bit) | N/A | N/A | N/A | N/A | aucune valeur ajoutée démontrée |
| 34–46 | *13 produits du groupe G* | 3-G | jour déclarée | gestion non-ML | N/A | N/A | N/A | N/A | **inévaluables** |

Le détail nominatif des 13 produits du groupe G figure en §7.5. Le tableau complet,
avec colonnes de commentaire et sources ligne par ligne, est exporté en
`data/processed/synthese_finale_46_produits.csv`.

## 7.7 Les audits de gel

Avant toute ouverture du test, deux audits indépendants ont vérifié que
l'architecture était effectivement figée.

| Audit | Portée | Contrôles | Anomalies | Verdict |
|---|---|---:|---:|---|
| Gel Classe 1 | modèles A et C | **82** | **0** | ✅ GO |
| Gel Classe 2 | trois règles | **47** | **0** | ✅ GO |

Les domaines couverts par l'audit de Classe 1 : cohérence des condensats, des
variables (noms **et** ordre), des hyperparamètres, du nombre d'arbres relu dans
l'artefact, des dates, absence d'ouverture du test, présence des artefacts,
cohérence des métadonnées, absence de variable écartée réintroduite.

L'audit comporte **6 tests d'injection d'anomalie** qui vérifient qu'il bascule
bien en NO-GO : condensat faux, nombre d'arbres faux, ordre permuté, date dans le
test, drapeau `test_ouvert` à vrai, hyperparamètre modifié. Un audit qui ne peut
pas échouer ne prouve rien.

**Preuve matérielle du gel** : le SHA-256 de `models/final_heure.txt` est
**identique avant et après** l'évaluation finale
(`a509187c18af12e3be8241670dd83558b6f40fb5381bbc0889be685f1a396716`). Ce n'est pas
une promesse : une réécriture, même fonctionnellement identique, changerait
l'en-tête interne de LightGBM et donc l'empreinte.

Une **observation non bloquante** est portée au dossier : les métadonnées du modèle
A ne comportent **pas** de bloc de condensat de référence antérieur à l'ouverture du
test. Son intégrité peut donc être **constatée mais pas prouvée** par condensat.
C'est une lacune de traçabilité laissée à l'appréciation de l'encadrant.

---

# CHAPITRE 8 — ÉVALUATION FINALE SUR LE TEST SCELLÉ

> **Ce chapitre rapporte une mesure, pas une sélection.** Aucun de ses chiffres n'a
> servi ni ne peut servir à choisir un modèle, un hyperparamètre ou une variable :
> ce serait retransformer le test en jeu de validation, et le chiffre publié
> redeviendrait optimiste sans qu'aucune métrique ne le signale.

## 8.1 Protocole du test final

| Élément | Valeur |
|---|---|
| Période | **2026-05-18 → 2026-07-27** — **71 jours** |
| Ouvertures | **3 au total** — une par bloc (modèle A, modèle C, Classe 2), jamais deux pour le même |
| Mécanisme | `charger_test()` avec confirmation explicite et motif journalisé |
| Modèles | artefacts **gelés**, non réentraînés |
| Baselines | celles **déjà définies** par le projet, aucune créée ni recalibrée sur le test |
| Recalage post-test | **aucun** — refusé par principe |

### Volumétrie évaluée

| Bloc | Lignes de test | Produits | Variables |
|---|---:|---:|---:|
| Modèle A — 15 min | **88 431** | 13 | 47 |
| Modèle C — heure | **8 520** | 5 | 43 |
| Classe 2 — jour | **213** prévisions | 3 | — |

### Contrôles d'étanchéité exécutés

| Contrôle | Résultat |
|---|---|
| `min(date test)` ≥ 2026-05-18 | ✅ 2026-05-18 |
| `max(date test)` ≤ 2026-07-27 | ✅ 2026-07-27 |
| `max(date développement)` < `min(date test)` | ✅ écart 24,0 h |
| Produits hors maille (modèle C) | ✅ aucun |
| Produits batch dans le test ML | ✅ aucun |
| SHA-256 du modèle C avant / après | ✅ **identiques** |

Le contrôle pré-test du modèle C mérite d'être cité intégralement, car il illustre
le niveau de vérification appliqué :

```
PRE-TEST CHECK
----------------
SHA          : OK   a509187c18af12e3be8241670dd83558b6f40fb5381bbc0889be685f1a396716
Features     : OK   43 / 43
Ordre        : OK   contrat run_final_heure.FEATURES_ATTENDUES_HEURE
Arbres       : OK   300 / 300
Objective    : OK   poisson
Dates        : OK   début du test = 2026-05-18
Métadonnées  : OK   fiche et booster décrivent le même modèle
```

### Convention de lecture

Les trois évaluations partagent la période et la règle du dénominateur du MASE
(calculé sur le **développement**). Elles ne partagent **pas** la maille ni la
convention d'agrégation, et **ne doivent pas être moyennées entre elles** — aucune
moyenne inter-blocs n'est définie dans le projet.

## 8.2 Résultat d'ensemble

> **Les trois blocs évalués battent tous la baseline métier.**

| Bloc | Métrique officielle | Résultat test | Gain vs `moyenne_mobile_4s` | Produits gagnants |
|---|---|---:|---:|---|
| **Modèle A — 15 min** | MASE global | **0,6111** | **+25,03 %** (MASE) · +60,40 % (MAE) | **11 / 13** |
| **Modèle C — heure** | MASE global | **1,2118** | **+10,92 %** (MASE) · +11,41 % (MAE) | **5 / 5** |
| **Classe 2 — jour** | MASE par produit | 0,520 · 0,735 · 0,742 | +16,40 % · +15,97 % · +3,82 % | **3 / 3** |

**19 des 21 produits évalués battent l'outil en place.** Les deux exceptions sont
les deux Micro Paiement, dont les métriques n'ont aucune portée opérationnelle
(§9.4).

Toutes ces valeurs sont des **améliorations observées sur la période de test**.
Aucun test statistique de significativité n'a été réalisé, et aucune de ces
différences ne peut être déclarée significative — voir §10.

### Métriques globales publiées

| Bloc | Produits | MAE | RMSE | MASE | RMSSE | Biais | Déviance Poisson |
|---|---:|---:|---:|---:|---:|---:|---:|
| Modèle A — 15 min | 13 | 2,0861 | 3,6668 | **0,6111** | 0,9368 | −0,0843 | 1,2485 |
| Modèle C — heure | 5 | 0,6938 | 1,0509 | **1,2118** | 1,8240 | +0,0201 | 1,0405 |
| Classe 2 — jour | 3 | *non agrégé* | *non agrégé* | *non agrégé* | *non agrégé* | *non agrégé* | *non agrégé* |

**La Classe 2 n'a pas d'agrégat, et c'est délibéré** : les volumes de test vont de
**45** transactions (Retour Cash Express) à **234 221** (Virement reçu), un facteur
**5 200**. Une MAE de 5 398 et une MAE de 0,63 ne se comparent pas.

### Les deux agrégations du modèle A

Les deux sont publiées parce qu'elles ne disent pas la même chose, et qu'une seule
serait toujours l'argument le plus flatteur.

| Agrégation | MAE | RMSE | MASE | RMSSE | Biais | Déviance Poisson |
|---|---:|---:|---:|---:|---:|---:|
| **non pondérée** *(officielle)* | 2,086 | 3,667 | **0,611** | 0,937 | −0,084 | 1,248 |
| pondérée par le volume | 4,533 | 8,549 | 0,495 | 0,795 | **−0,225** | 1,969 |

La non pondérée mesure la performance **méthodologique** — la méthode marche-t-elle
sur des séries variées ? La pondérée mesure la performance **métier** — les gros
produits pèsent ce qu'ils pèsent. L'écart entre les deux biais (−0,084 contre
−0,225) est en soi un diagnostic : ce sont les gros produits qui sont sous-estimés.

## 8.3 Résultats par produit

### Modèle A — maille 15 minutes (13 produits)

Verdict de lecture : `performant` si MASE < 1 — le modèle fait mieux que le naïf
saisonnier sur ce produit. C'est une convention de présentation destinée à empêcher
qu'un mauvais produit disparaisse derrière la moyenne ; elle n'écarte aucun produit
et ne sélectionne rien.

| Produit | Moy. réelle | MASE | MAE | Biais | Biais relatif | Gain vs baseline | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| retrait | 32,112 | **0,0903** | 4,4619 | −0,3794 | −1,18 % | **+87,68 %** | performant |
| versement propre | 16,470 | 0,3517 | 2,9800 | −0,2003 | −1,22 % | +36,16 % | performant |
| versement tiers | 0,942 | 0,3526 | 0,5870 | −0,0014 | **−0,15 %** | +12,26 % | performant |
| mobile to mobile réception | 29,069 | 0,6039 | 5,8441 | −0,1920 | −0,66 % | +35,47 % | performant |
| mobile to mobile emission | 29,069 | 0,6039 | 5,8444 | −0,1964 | −0,68 % | +35,46 % | performant |
| CMI TO WALLET | 1,458 | 0,6190 | 0,9439 | −0,0063 | −0,44 % | +11,02 % | performant |
| mobile to mobile Réception Confrère | 2,062 | 0,8333 | 1,0844 | +0,0128 | +0,62 % | +18,67 % | performant |
| mobile to mobile emission Confrère | 1,468 | 0,8643 | 1,0455 | +0,0645 | **+4,39 %** | +22,70 % | performant |
| emission cash express | 0,471 | 1,0261 | 0,4811 | −0,0021 | −0,46 % | +10,58 % | faible |
| payement binga | 4,639 | 1,2184 | 1,9090 | −0,0545 | −1,18 % | +16,38 % | faible |
| Paiment facture | 4,745 | 1,3685 | 1,9326 | −0,1406 | −2,96 % | +13,82 % | faible |
| Micro Paiement - Pmt com. Réception | **0,002** | 0,0061 | 0,0029 | +0,0000 | +0,93 % | **−53,53 %** | voir §9.4 |
| Micro Paiement - Pmt com. Emission | **0,002** | 0,0061 | 0,0029 | +0,0000 | +1,78 % | **−54,17 %** | voir §9.4 |

**10 produits sur 13 ont un MASE < 1. 11 produits sur 13 battent la baseline
métier.**

> **Figure 8.1** — `reports/figures/final/02_mase_par_produit.png`
> *MASE par produit, avec la ligne de référence à 1.* Elle montre d'un coup d'œil
> quels produits font mieux que le naïf saisonnier et lesquels ne le font pas.

### Modèle C — maille horaire (5 produits)

| Produit | Moy. réelle | MASE | MAE | Biais | Biais relatif | Gain vs baseline | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| Virement émis vers un confrère | 0,626 | **0,6295** | 0,6082 | +0,0270 | +4,31 % | +12,10 % | performant |
| resiliation | 0,651 | 0,7094 | 0,4817 | +0,0003 | **+0,04 %** | **+15,07 %** | performant |
| Virement émis vers AWB | 0,738 | 0,7342 | 0,6285 | +0,0027 | +0,37 % | +12,74 % | performant |
| distribution cash express | 0,548 | 1,0427 | 0,5350 | −0,0011 | −0,20 % | +9,66 % | faible |
| Alimentation carte Floussy Propre | 1,701 | **2,9433** | 1,2158 | +0,0714 | +4,20 % | +9,57 % | faible |

**5 produits sur 5 battent la baseline métier**, avec **11 semaines gagnées sur
11**. Mais **seuls 3 produits sur 5 ont un MASE < 1**, et l'agrégat dépasse 1.

Une ventilation complémentaire éclaire le compromis réalisé par la perte de
Poisson :

| Régime | Lignes | Part | Réel moyen | Prévu moyen | MAE | Biais |
|---|---:|---:|---:|---:|---:|---:|
| `y = 0` | 4 901 | 57,52 % | 0,000 | 0,461 | 0,461 | **+0,461** |
| `y > 0` | 3 619 | 42,48 % | 2,007 | 1,431 | 1,010 | **−0,576** |

Sur les créneaux réellement vides, le modèle prédit en moyenne 0,46 — une fausse
alerte modérée ; sur les créneaux actifs, il restitue 1,43 pour 2,01 observés. La
perte de Poisson équilibre les deux régimes, et le biais global quasi nul (+0,0201)
est le résultat de cette compensation, non d'une absence d'erreur.

### Classe 2 — maille jour (3 produits)

| Produit | Stratégie | MASE | MAE | Biais | Gain vs baseline | Jours gagnés | Verdict |
|---|---|---:|---:|---:|---:|---:|---|
| **Annulation cash express** | MM7 | **0,5201** | 1,4748 | −0,0342 | **+16,40 %** | 42/71 | confirmé |
| **Retour Cash Express** | MM56 glissante | 0,7420 | 0,6265 | +0,0672 | +3,82 % | 35/71 | confirmé |
| **Virement reçu** | règle paie | 0,7346 | 5 398,3011 | **+1 667,65** | +15,97 % | 29/71 | **dégradé** |

**Les trois stratégies ont un MASE < 1** : elles battent le naïf saisonnier de leur
produit — y compris Virement reçu, malgré son décalage d'événement.

## 8.4 Comparaison aux baselines

`gain_*_pct` positif signifie que le modèle **réduit** l'erreur. Aucune baseline
n'a été créée ni recalibrée sur le test.

### Modèle A — 15 minutes

| Baseline | MAE | MASE | Biais | Gain MAE | Gain MASE |
|---|---:|---:|---:|---:|---:|
| zero | 9,424 | 1,558 | −9,424 | +77,86 % | +60,78 % |
| naif_saisonnier | 6,044 | 0,958 | +0,184 | +65,49 % | +36,19 % |
| **moyenne_mobile_4s** *(métier)* | **5,268** | **0,815** | **+0,707** | **+60,40 %** | **+25,03 %** |
| **persistance** *(meilleure)* | **2,553** | **0,747** | −0,004 | **+18,29 %** | +18,24 % |
| **LightGBM final** | **2,086** | **0,611** | **−0,084** | — | — |

### Modèle C — heure

| Baseline | MAE | MASE | Biais | Gain MAE | Gain MASE |
|---|---:|---:|---:|---:|---:|
| naif_saisonnier | 0,918 | 1,607 | +0,019 | +24,45 % | +24,58 % |
| persistance | 0,865 | 1,525 | +0,001 | +19,77 % | +20,51 % |
| zero | 0,853 | 1,531 | −0,853 | +18,63 % | +20,84 % |
| **moyenne_mobile_4s** *(métier et meilleure)* | **0,783** | **1,360** | +0,049 | **+11,41 %** | **+10,92 %** |
| **Modèle C** | **0,694** | **1,212** | **+0,020** | — | — |

### Le classement des baselines diffère entre mailles — et c'est décisif

À 15 minutes, `persistance` est la plus forte des baselines (MASE 0,747) ; à
l'heure, c'est `moyenne_mobile_4s` (MASE 1,360). La conséquence est importante et
joue **en défaveur du chiffre le plus flatteur** :

| Maille | Gain contre la baseline **métier** | Gain contre la **meilleure** baseline |
|---|---:|---:|
| 15 min | +60,40 % (MAE) | **+18,29 %** — contre `persistance` |
| heure | +11,41 % (MAE) | **+11,41 %** — la métier *est* la meilleure |

**Le gain de +60,40 % à 15 minutes est réel mais mesuré contre un outil que la
persistance bat déjà largement. Le gain défendable est de +18,29 %.** À la maille
heure, en revanche, les +11,41 % sont directement défendables.

Un point métier supplémentaire mérite d'être relevé : la baseline métier a un
**biais de +0,707** à 15 minutes (surestimation systématique) contre **−0,084**
pour le modèle. **En pilotage de flux, un biais divisé par 8 vaut souvent
davantage qu'un gain de MAE.**

### Classe 2 — comparaison détaillée par produit

Pour `Virement reçu`, les six méthodes évaluées :

| Méthode | MAE | RMSE | MASE | Biais |
|---|---:|---:|---:|---:|
| **règle paie** | **5 398,30** | 17 571,76 | **0,7346** | **+1 667,65** |
| lissage exponentiel | 5 909,09 | 15 480,14 | 0,8041 | +450,57 |
| naïf saisonnier | 6 125,44 | 21 932,19 | 0,8335 | −8,85 |
| persistance | 6 167,79 | 21 825,04 | 0,8393 | −0,35 |
| moyenne mobile 4 s *(métier)* | 6 424,48 | 17 670,49 | 0,8742 | +468,54 |
| zéro | **3 298,89** | 15 555,21 | 0,4489 | **−3 298,89** |

> **Note de lecture sur la baseline « zéro ».** Elle affiche la plus faible MAE
> (3 299) tout en **ratant 100 % du volume** (biais = −3 299/jour). C'est le piège
> classique des séries événementielles : la MAE seule récompense l'abstention. Le
> **biais** est ici la métrique qui départage, et il disqualifie le prédicteur zéro
> pour tout usage opérationnel.

Pour `Annulation cash express` :

| Méthode | MAE | MASE | Biais |
|---|---:|---:|---:|
| lissage exponentiel | **1,3814** | **0,4871** | +0,0163 |
| **MM7** *(retenue)* | 1,4748 | 0,5201 | **−0,0342** |
| persistance | 1,7606 | 0,6208 | −0,0423 |
| moyenne mobile 4 s *(métier)* | 1,7641 | 0,6221 | +0,3627 |
| naïf saisonnier | 2,0000 | 0,7053 | +0,0563 |
| zéro | 2,3803 | 0,8394 | −2,3803 |

**MM7 reste battue par le lissage exponentiel sur le test**, exactement comme en
développement. Ce point est rapporté et non masqué : il confirme que la règle est
*adéquate* sans que sa *supériorité* soit démontrée.

> **Figure 8.2** — `reports/figures/final/03_modele_vs_baselines.png`
> *Comparaison du modèle à ses cinq baselines, par maille.* Elle rend visible que
> la baseline la plus dure n'est pas la même selon la maille.

> **Figure 8.3** — `reports/figures/final/01_gain_vs_baseline.png`
> *Gain relatif par produit contre la baseline métier.* Elle montre la dispersion
> des gains, de +87,68 % à −54,17 %.

## 8.5 Stabilité temporelle

Un gain global peut être porté par quelques journées favorables. La ventilation
hebdomadaire écarte cette hypothèse pour les deux modèles.

### Modèle A — 15 minutes

| Semaine | MAE | MASE | Biais | MAE baseline | Gain |
|---|---:|---:|---:|---:|---:|
| 2026-05-18 | 2,885 | 0,767 | −0,551 | 8,617 | +66,52 % |
| 2026-05-25 | 2,185 | 0,670 | +0,175 | 9,201 | **+76,26 %** |
| 2026-06-01 | 2,645 | 0,720 | +0,158 | 4,930 | +46,36 % |
| 2026-06-08 | 1,888 | 0,578 | −0,106 | 4,065 | +53,56 % |
| 2026-06-15 | 1,968 | 0,636 | −0,185 | 4,901 | +59,85 % |
| 2026-06-22 | 2,159 | 0,697 | −0,158 | 4,171 | +48,23 % |
| 2026-06-29 | 3,456 | 0,831 | −0,295 | 10,314 | +66,49 % |
| 2026-07-06 | 2,710 | 0,746 | +0,038 | 4,941 | **+45,16 %** |
| 2026-07-13 | 1,832 | 0,594 | +0,023 | 3,915 | +53,21 % |
| 2026-07-20 | 1,663 | 0,553 | −0,002 | 4,298 | +61,30 % |
| 2026-07-27 | 2,000 | 0,720 | −0,404 | 4,778 | +58,14 % |

**11 semaines gagnées sur 11**, gain compris entre **45,16 % et 76,26 %**.

### Modèle C — heure

**11 semaines gagnées sur 11**, gain compris entre **0,56 % et 28,74 %**. La marge
est nettement plus étroite, et une semaine (la dernière, qui ne compte qu'un jour)
n'est gagnée que de 0,56 %.

Une ventilation par jour de semaine et par période calendaire a également été
produite pour le modèle C :

| Période | Lignes | Jours | Réel moyen | MAE | Biais |
|---|---:|---:|---:|---:|---:|
| ensemble du test | 8 520 | 71 | 0,853 | 0,694 | +0,020 |
| Ramadan | **0** | **0** | — | — | — |
| Aïd al-Adha | 240 | 2 | 0,375 | 0,514 | +0,111 |
| jours fériés | 360 | 3 | 0,433 | 0,529 | +0,083 |
| week-end | 2 400 | 20 | 0,602 | 0,561 | +0,002 |
| jours ouvrés | 6 120 | 51 | 0,951 | 0,746 | +0,027 |

**Le Ramadan n'est pas représenté dans la période de test.** C'est une limite
importante : l'effet calendaire le plus marqué du panel, et le seul levier de
variables encore ouvert, n'a pas pu être évalué hors échantillon.

## 8.6 Généralisation : backtesting contre test

C'est la question de savoir si la performance observée pendant le développement se
retrouve hors échantillon.

### Modèle A

| Métrique | Backtesting (11 fenêtres) | Test final | Écart |
|---|---:|---:|---:|
| MAE | 2,403 | 2,086 | **−13,19 %** |
| MASE | 0,856 | 0,611 | **−28,61 %** |
| RMSSE | 1,569 | 0,937 | −40,30 % |
| Biais | −0,105 | −0,084 | −19,72 % |
| RMSE | 5,230 | 3,667 | −29,89 % |
| Déviance de Poisson | 1,988 | 1,248 | −37,20 % |

**Le test est meilleur que le backtesting sur toutes les métriques.** Ce n'est
**pas** une preuve de sur-performance. Le backtesting moyenne 11 fenêtres de
28 jours **à l'intérieur** du développement, le test est une période unique de
71 jours qui **suit** l'entraînement. L'écart peut simplement refléter une période
de test moins difficile.

### Modèle C

L'écart global est de **+6,22 %** sur le MAE (0,653 au backtesting contre 0,694 au
test) — le test est ici légèrement **plus difficile**. Par produit :

| Produit | MAE test | MAE backtest | Écart | Lecture |
|---|---:|---:|---:|---|
| Virement émis vers un confrère | 0,608 | 0,813 | −25,23 % | meilleur qu'au backtest |
| Virement émis vers AWB | 0,628 | 0,760 | −17,31 % | meilleur qu'au backtest |
| resiliation | 0,482 | 0,573 | −15,89 % | meilleur qu'au backtest |
| distribution cash express | 0,535 | 0,474 | **+12,84 %** | **fragile** |
| Alimentation carte Floussy Propre | 1,216 | 0,674 | **+80,32 %** | **fragile** |

**Deux produits classés fragiles** — dégradation supérieure à 10 %. Ce sont
exactement les deux qui avaient été signalés comme réserves nommées avant
l'ouverture du test : `distribution cash express` pour sa marge de +1,0 % en
validation, `Alimentation carte Floussy Propre` pour sa violation de
stationnarité. **Le diagnostic pré-test s'est vérifié.**

## 8.7 Analyse du biais

Le biais est le critère qui a tranché la sélection finale. Cette section est
**uniquement diagnostique** : aucun recalage n'est appliqué, car corriger un biais
après avoir vu le test reviendrait à ajuster le modèle sur le test.

### Modèle A

| Indicateur | Valeur |
|---|---|
| Biais moyen (non pondéré) | **−0,0843** |
| Biais médian | −0,0063 |
| Biais **pondéré par le volume** | **−0,2253** |
| Biais relatif moyen | −0,09 % |
| Produits sous-estimés | **9 / 13** (69,2 %) |
| Produits surestimés | 4 / 13 (30,8 %) |
| Produits à biais relatif > 10 % | **0** |
| Amplitude du biais relatif | −2,96 % → +4,39 % |

**Le biais est orienté à la sous-estimation, et l'écart entre biais non pondéré
(−0,084) et biais pondéré par le volume (−0,225) le confirme : ce sont les gros
produits qui sont sous-estimés.** C'est le comportement attendu d'une perte de
Poisson, et il est connu, mesuré et documenté.

### Modèle C

Biais global **+0,0201**, orientation **inverse** (légère surestimation), biais
relatif moyen +1,74 %, **1 produit sous-estimé sur 5**. `resiliation` atteint un
biais de +0,0003, soit +0,04 %.

### Classe 2

| Produit | Biais test | Lecture |
|---|---:|---|
| Annulation CE | −0,0342 | quasi nul — la règle est bien calibrée |
| Retour CE | +0,0672 | faible au regard d'un volume de 45 transactions |
| **Virement reçu** | **+1 667,65** | **trace directe de l'échec de date** |

## 8.8 Le problème découvert au test : la règle de paie

C'est la contradiction la plus importante du projet, et elle est rapportée sans
atténuation.

**Verdict de développement : A** — +84,94 % de gain, 4 plis sur 4.
**Résultat au test : dégradé** — +15,97 %, soit **−69,0 points de pourcentage**.

### Ce qui s'est passé

Le test était la **première mise à l'épreuve réelle** de la convention du vendredi
(vérifiée seulement 6 fois sur 9 en développement, avec **aucune exception dans un
pli de validation**).

| Date prédite | Jour | Report appliqué | Réel | Prévu | Erreur absolue |
|---|---|---|---:|---:|---:|
| 2026-06-01 | lundi | **oui** *(report du vendredi 2026-05-29)* | **1 535** | 98 692 | **97 157** |
| 2026-06-30 | mardi | non | 80 343 | 98 692 | 18 349 |

Pics réellement observés :

| Mois | Date du pic | Volume |
|---|---|---:|
| mai 2026 | **2026-05-20** | 100 972 |
| juin 2026 | 2026-06-30 | 80 343 |
| juillet 2026 | **2026-07-02** | 22 187 |

Deux mécanismes distincts se combinent. **Le report du vendredi n'a pas eu lieu** :
la règle attendait l'événement de fin mai le lundi 2026-06-01, il a eu lieu le
mercredi 2026-05-20. Elle engage 98 692 transactions sur une journée qui n'en porte
que 1 535 — la plus grosse erreur unique du test. Et **l'événement de mai s'est
déplacé au 20**, qui n'est ni un dernier jour ouvré ni un lundi de report :
**aucune règle calendaire gelée ne pouvait l'anticiper**.

Le biais de +1 667,65 transactions par jour en est la trace directe : la règle place
un méga-batch au mauvais jour, ce qui produit un faux positif **et** un faux négatif.

### Ce qui n'a pas été fait

Conformément au protocole, ce constat est **documenté comme problème découvert au
test**. La règle n'a **pas** été modifiée, aucune fenêtre n'a été retestée, aucune
réévaluation n'a été conduite.

| Action | État |
|---|---|
| Stratégie modifiée | **NON** |
| Réentraînement | **NON** |
| Autre fenêtre testée | **NON** |
| Autre baseline ajoutée | **NON** |
| Recalibrage sur le test | **NON** |
| Test rouvert | **NON** — ouverture unique |

### Ce que le résultat reste

**La règle demeure la meilleure des six méthodes évaluées en MAE et en MASE** hors
prédicteur zéro : même en se trompant de date, engager le volume sur un jour unique
coûte moins qu'étaler une masse que personne ne place correctement. Mais **la
convention de date doit être confirmée par l'émetteur avant tout déploiement**.

## 8.9 Développement contre test : les trois relations de la Classe 2

| Produit | MAE dev | MAE test | Gain dev | Gain test | Écart |
|---|---:|---:|---:|---:|---:|
| Virement reçu | 976,0 | 5 398,30 | +84,94 % | +15,97 % | **−69,0 pp** |
| Annulation CE | 2,563 | 1,4748 | +5,86 % | **+16,40 %** | **+10,5 pp** |
| Retour CE | 0,8463 | 0,6265 | +8,98 % | +3,82 % | **−5,2 pp** |

Les trois illustrent **trois relations différentes** entre gain et niveau d'erreur :

| Produit | Gain | Niveau d'erreur | Lecture correcte |
|---|---|---|---|
| Virement reçu | s'effondre | **se dégrade** | dégradation **réelle** — la règle a manqué ses dates |
| Annulation CE | triple | **s'améliore** | amélioration **réelle** — régime stabilisé |
| Retour CE | se réduit | **s'améliore** | **ni l'un ni l'autre** — le problème est devenu plus facile pour toutes les méthodes |

**Le cas de Retour Cash Express montre pourquoi le gain relatif seul induit en
erreur** : un gain qui baisse pendant que l'erreur absolue baisse aussi ne signale
pas une dégradation de la stratégie, mais un **changement de difficulté du
problème**. Sur le test, la baseline métier passe elle aussi de ~0,93 à 0,651 : quand
la série se calme, l'écart entre deux estimateurs de niveau se réduit mécaniquement.

Pour `Annulation cash express`, le changement de régime joue dans le sens favorable :
le développement était dominé par une dérive de **×3,9 en un trimestre**, où aucune
méthode de niveau ne pouvait réussir. Le test montre une série **stabilisée**. Le
verdict de développement — prometteur mais non concluant — **reste inchangé** : le
test ne le réécrit pas.

## 8.10 Limites du test final

1. **Une seule période, 71 jours, non répétable.** Le chiffre publié porte l'aléa
   propre de cette fenêtre. Le backtesting, avec ses 11 (ou 4) fenêtres, reste la
   meilleure estimation de la performance *moyenne* ; le test dit ce qui s'est passé
   sur *cette* période.
2. **Le Ramadan n'est pas dans le test.** L'effet calendaire le plus marqué du panel
   n'a pas pu être évalué hors échantillon.
3. **Les événements couverts le sont une seule fois.** Le test contient l'Aïd
   al-Adha (27-28 mai) et Aouel Moharram (17 juin) ; ces événements sont représentés
   dans l'entraînement, mais une seule fois chacun par an.
4. **Le dénominateur du MASE vient du développement.** C'est la condition de la
   comparabilité, mais elle implique que le MASE du test mesure la performance
   relative à la difficulté **du développement**, pas à celle du test.
5. **Les créneaux masqués sont exclus**, jamais comptés comme des zéros.
6. **Les modèles A et C ne sont pas comparables entre eux** : protocoles différents
   (11 fenêtres contre 4 plis), mailles différentes, périmètres différents.
7. **Sur la Classe 2, les effectifs sont faibles** : 45 transactions pour Retour CE,
   169 pour Annulation CE, et **2 à 3 événements de paie seulement** pour Virement
   reçu sur 71 jours.
8. **Aucun écart n'est statistiquement significatif.** Aucun test de significativité
   n'a été conduit, et aucun n'est praticable sur une ouverture unique. Les seuils du
   projet (< 1 %, 1–3 %, > 3 %) sont des **règles pratiques, pas des tests**. Le
   plancher d'interprétabilité mesuré est de **+0,79 %** entre deux exécutions du
   *même* modèle fixe.
9. **Les résultats du test sont consommés.** Ils ne peuvent servir à sélectionner
   quoi que ce soit sans transformer le test en jeu de validation.

---

# CHAPITRE 9 — ANALYSE DES RÉSULTATS

## 9.1 Quels produits sont les mieux prévisibles ?

Le critère de classement combine **gain robuste, MASE < 1 et biais relatif
maîtrisé** — jamais le MAE seul.

| Rang | Produit | Maille | MASE | Gain | Biais relatif | Pourquoi il est convaincant |
|---:|---|---|---:|---:|---:|---|
| 1 | **retrait** | 15 min | **0,0903** | **+87,68 %** | −1,18 % | le produit le plus volumineux du périmètre (32,1 tx/créneau) ; gain massif et biais faible |
| 2 | **versement propre** | 15 min | 0,3517 | +36,16 % | −1,22 % | volume élevé (16,5 tx/créneau), MASE très bas, biais contenu |
| 3 | **mobile to mobile** réc. / ém. | 15 min | 0,6039 | +35,47 % / +35,46 % | −0,66 % / −0,68 % | 29,1 tx/créneau ; le gain tient sur deux séries indépendantes |
| 4 | **versement tiers** | 15 min | 0,3526 | +12,26 % | **−0,15 %** | le biais relatif le plus faible de tout le périmètre |
| 5 | **resiliation** | heure | 0,7094 | **+15,07 %** | **+0,04 %** | meilleur gain du modèle C et biais quasi nul |
| 6 | **Virement émis vers un confrère** | heure | **0,6295** | +12,10 % | +4,31 % | le MASE le plus bas du modèle C |
| 7 | **Annulation cash express** | jour | **0,5201** | **+16,40 %** | biais −0,034 | 42/71 jours gagnés ; le meilleur résultat non-ML du projet |

**Les quatre premiers portent l'essentiel du volume de MyWafacash**, ce qui rend le
résultat métier réel et non un artefact de moyenne non pondérée.

### Ce qui rend un produit prévisible ici

Trois propriétés reviennent systématiquement chez les gagnants.

**Un volume suffisant pour que la moyenne conditionnelle soit estimable.** Les
quatre premiers ont des moyennes de 16 à 32 transactions par créneau. À ces
niveaux, la loi de Poisson conditionnelle est bien renseignée et le modèle apprend
un niveau plutôt qu'un événement.

**Une saisonnalité journalière forte.** `mobile to mobile réception` a la force de
cycle journalier la plus élevée du panel (0,826) et la part de résidu la plus faible
(13,8 %). Ce n'est pas un hasard si son MASE est bon.

**Un régime stable.** Aucun des sept produits du classement n'a subi de rupture de
niveau documentée pendant la période d'entraînement.

## 9.2 Quels produits sont difficiles ?

### Les produits servis dont le résultat est moyen ou incertain

| Produit | Maille | MASE | Gain | Pourquoi c'est incertain |
|---|---|---:|---:|---|
| **Paiment facture** | 15 min | 1,3685 | +13,82 % | bat la baseline métier mais **pas le naïf saisonnier** ; c'est aussi le biais relatif le plus négatif du modèle A (−2,96 %) |
| **payement binga** | 15 min | 1,2184 | +16,38 % | même profil : gain réel, MASE > 1 |
| **emission cash express** | 15 min | 1,0261 | +10,58 % | tout juste au-dessus de 1 |
| **distribution cash express** | heure | 1,0427 | +9,66 % | déjà signalé avant le test comme le **membre le plus fragile** du groupe C (marge de +1,0 % en validation) ; confirmé fragile au test (+12,84 % de dégradation) |
| **mobile to mobile emission Confrère** | 15 min | 0,8643 | +22,70 % | MASE < 1 et bon gain, mais le **biais relatif le plus élevé** du modèle A (+4,39 %) |
| **Retour Cash Express** | jour | 0,7420 | **+3,82 %** | gain le plus faible de la Classe 2 ; **45 transactions sur 71 jours** — le bruit de tirage domine |
| **Virement reçu** | jour | 0,7346 | +15,97 % | MASE correct, mais biais de +1 667,65 et échec de la convention de date |

### Le produit servi le plus fragile

| Produit | Maille | MASE | Diagnostic |
|---|---|---:|---|
| **Alimentation carte Floussy Propre** | heure | **2,9433** | bat la baseline métier de +9,57 %, mais **triple le naïf saisonnier**. Cause identifiée et documentée avant le test : le produit **viole la stationnarité** — densité ×4 entre le pli 1 et le pli 4. Ses quatre plis ne mesurent pas la même série |

**À lui seul, ce produit fait passer l'agrégat du modèle C au-dessus de MASE 1.**
C'est une bonne illustration de pourquoi la règle « produit par produit, jamais en
moyenne » a été imposée : sans elle, on conclurait à tort que le modèle C est
médiocre partout.

## 9.3 Où le ML apporte-t-il une réelle valeur ?

**Sur les produits à fort volume, à la maille 15 minutes.** C'est là que la prévision
a une conséquence opérationnelle, et c'est là que le gain est le plus net :
`retrait`, `versement propre`, `mobile to mobile` émission et réception. Ces quatre
séries portent l'essentiel du volume et affichent des MASE de 0,09 à 0,60 avec un
biais relatif inférieur à 1,3 %.

Le chiffre de tête du projet, **MASE 0,6111**, se lit ainsi : le modèle commet en
moyenne 61 % de l'erreur du naïf saisonnier, avec un biais relatif global de
−0,09 %.

**À la maille heure, la valeur est plus modeste mais réelle et défendable.** Les
+11,41 % de gain sont mesurés contre la meilleure baseline disponible, sans la
nuance qui s'impose à 15 minutes. Trois produits sur cinq — `resiliation` et les deux
`Virement émis` — donnent des résultats propres (MASE 0,63 à 0,73, biais quasi nul).

**Où le ML n'apporte rien de démontré.** Sur les 23 produits de Classe 3, et sur les
deux produits éteints du sous-groupe B. Il faut le dire précisément : ce n'est pas
que le ML y échoue, c'est que **rien n'y réussit** — le prédicteur zéro y est
imbattable en MAE, non parce que les modèles sont mauvais mais parce que 74 % à
100 % des jours y sont nuls.

## 9.4 Le cas des deux Micro Paiement : un résultat qui ne veut rien dire

Deux produits portent simultanément un **MASE de 0,0061** — excellent — et un
**gain négatif de −53,5 % / −54,2 %** contre la baseline métier. Ce n'est pas une
contradiction, et l'expliquer est nécessaire pour ne pas induire le lecteur en
erreur.

Leur moyenne réelle est de **0,0015 transaction par créneau** — soit environ une
transaction toutes les 660 heures. Sur une telle série :

- **toute méthode qui prédit presque zéro obtient des métriques flatteuses** : le
  MASE de 0,0061 mesure une prouesse illusoire ;
- **l'écart de 53 % entre deux MAE de l'ordre de 0,003 n'a aucune portée
  opérationnelle** : il correspond à une différence de trois millièmes de
  transaction par créneau.

**Ces deux produits ne doivent être lus ni comme un succès ni comme un échec du
modèle.** Ils sont de plus des **libellés identiques**, ce qui les fait compter
double dans toute moyenne non pondérée.

C'est précisément pourquoi les deux « échecs » du décompte 19/21 ne constituent pas
un résultat négatif du projet.

## 9.5 Où une règle statistique suffit-elle ?

Le résultat de la Classe 2 est en soi une conclusion méthodologique : **sur trois
produits, une règle de quelques lignes bat l'outil métier**, et deux d'entre elles
sont confirmées au test.

Trois conditions se retrouvent dans ces trois cas.

**Le signal existe à la maille jour et pas en dessous.** `Annulation cash express`
passe de 2,9 % de créneaux non nuls à 15 minutes à 81,9 % de jours actifs, sans
aucune structure intra-journalière exploitable. Une règle de niveau à la bonne
maille capte tout ce qu'il y a à capter.

**Le processus est bien caractérisé.** Pour `Retour Cash Express`, le diagnostic de
développement était précis : **processus de Poisson à taux lentement croissant**,
ACF détendue nulle à tous les décalages, MM56 **au niveau de l'oracle** (à 0,13 %).
Le test le confirme — 35 jours gagnés sur 71, très proche du partage à parité
attendu de deux estimateurs quasi équivalents évalués sur du bruit pur, et des
gains hebdomadaires qui alternent sans structure.

**Le mécanisme métier est déterministe et connu.** Pour `Virement reçu`, le batch de
paie est présent **16 mois sur 16** avec un coefficient de variation de 0,114. Une
règle calendaire y est plus défendable qu'un modèle, parce qu'elle est **entièrement
calculable à l'avance** et ne dépend d'aucune détection *a posteriori*.

L'échec partiel de cette dernière règle est instructif : **le mécanisme était bien
identifié, mais sa convention de date ne l'était pas**. La limite n'est pas
statistique, elle est informationnelle.

## 9.6 Pourquoi certains produits sont-ils hors périmètre ?

Les causes ne sont pas interchangeables, et les confondre serait une erreur
d'analyse.

| Cause | Produits | Nature du blocage |
|---|---|---|
| **Information métier manquante** | Prélèvement CNSS, Paiement Vignette, Paiement Télecom | Le blocage **n'est pas statistique**. Pour CNSS, le volume est prévisible à ±15 % et **seul le jour ne l'est pas** : une seule variable — la date d'échéance — suffirait |
| **Volume trop faible pour toute métrique** | les 13 du groupe G | 123 transactions au total ; aucune métrique du protocole n'est définissable |
| **Structure réelle mais d'amplitude insuffisante** | Alimentation Détaillant ×2, Retrait Détaillant ×2 | Le signal ouvré/week-end est **confirmé hors échantillon**, et reste **sans valeur prédictive** : ratio de volume 0,47 à 0,59 contre une borne à 0,70 |
| **Changement de régime récent** | Extourne, Paiement Cmt emission Confrère | Historique post-bascule ou post-relance trop court ; décisions explicitement **provisoires** |
| **Absence de structure démontrable** | Alimentation carte Floussy Tier | Processus de Poisson sans mémoire ; la moyenne mobile **perd contre zéro** |
| **Extinction** | Paiement Commerçant ém./réc. (sous-groupe B) | Série unique éteinte le 2025-10-20 |

**La distinction la plus importante est la première.** Trois produits ne sont pas
prévisibles faute d'**information**, pas faute de méthode. Ce sont ceux dont le
déblocage a le meilleur rapport valeur/effort (§12).

> **Il ne faut pas conclure « le modèle journalier est mauvais ».** Aucun modèle
> journalier n'a été retenu pour la Classe 3 : la décision documentée est de **ne pas
> modéliser**, et elle repose sur des critères absolus — ratio de volume, couverture
> d'événements — indépendants de toute comparaison entre méthodes.

## 9.7 Le projet améliore-t-il réellement la prévision de l'activité ?

> **Oui, sur le périmètre servi, et il faut dire précisément lequel.**

Trois affirmations peuvent être faites sans réserve :

1. **19 des 21 produits évalués battent l'outil en place** sur la période de test.
2. Sur les produits à fort volume — ceux dont la prévision a une conséquence
   opérationnelle — l'amélioration est nette et accompagnée d'un biais faible.
3. **Le biais est divisé par 8** à 15 minutes par rapport à la baseline métier
   (+0,707 contre −0,084). En pilotage de flux, cela vaut souvent davantage qu'un
   gain d'erreur absolue.

Trois nuances doivent les accompagner :

1. **Le gain défendable à 15 minutes est +18,29 %, pas +60,40 %.** Le second est
   mesuré contre un outil que la persistance bat déjà largement.
2. **Quatre produits servis battent l'outil actuel sans battre le naïf saisonnier** :
   `Paiment facture`, `payement binga`, `emission cash express`, `distribution cash
   express`. Le gain y est réel et modeste.
3. **Le modèle C ne bat pas le naïf saisonnier en agrégat** (MASE 1,2118), même s'il
   remplit la condition opérationnelle sur 5 produits sur 5.

> **Le projet n'a pas transformé une victoire contre une baseline faible en succès
> métier.** Trois garde-fous l'ont empêché : les protocoles pré-enregistrés avec
> critère de ratio de volume, le refus explicite de servir zéro en le présentant
> comme une prévision, et la règle imposant de regarder le résultat **produit par
> produit** et non en moyenne.

---

# CHAPITRE 10 — LIMITES

Les limites ci-dessous sont toutes documentées dans les rapports d'étape et
mesurées ; aucune n'est ajoutée par prudence rhétorique.

## 10.1 Limites du dispositif d'évaluation

**1. Une seule période de test, 71 jours, non répétable.** C'est la limite
dominante. Le test dit ce qui s'est passé sur *cette* période, pas la performance
moyenne. Le backtesting reste la meilleure estimation de cette dernière.

**2. Aucun écart n'est statistiquement significatif, et aucun test ne peut l'être.**
Les seuils du projet (< 1 %, 1–3 %, > 3 %) sont des règles pratiques. Sur une
ouverture unique, aucun intervalle de confiance empirique ne peut être construit.
Le **plancher d'interprétabilité mesuré est de +0,79 %** entre deux exécutions du
*même* modèle fixe : tout gain inférieur n'est pas distinguable du bruit
d'exécution.

**3. Le dénominateur du MASE vient du développement.** Le MASE du test mesure la
performance relative à la difficulté **du développement**, pas à celle du test.

**4. Les modèles A et C ne sont pas comparables entre eux** : protocoles différents
(11 fenêtres contre 4 plis), mailles différentes, périmètres différents.

**5. La moyenne inter-produits est non pondérée.** Un produit à 500 transactions
pèse autant qu'un produit à 100 000. Les deux Micro Paiement, **libellés
identiques**, comptent double. Cinq paires de jambes émission/réception sont dans ce
cas, et la question de savoir s'il faut les évaluer une ou deux fois **reste
ouverte**.

**6. Le Ramadan n'est pas représenté dans la période de test.** L'effet calendaire
le plus marqué du panel, et le seul levier de variables encore ouvert, n'a pas pu
être évalué hors échantillon.

**7. Les créneaux masqués sont exclus du calcul d'erreur.** C'est nécessaire, mais
un masque trop large embellirait mécaniquement les scores. La part exclue (0,42 %
du panel) est rapportée pour rendre le masque contrôlable.

**8. L'arrêt anticipé consomme la validation.** Les MAE de validation sont
légèrement optimistes — cet effet touche identiquement toutes les configurations
comparées, mais il existe.

**9. La couverture des artefacts expérimentaux est inégale.** Tweedie 1.1 / 1.5 /
1.7 et XGBoost n'ont qu'un résultat **global** : pas de détail par fenêtre ni par
produit. Ils sont absents des analyses de stabilité.

## 10.2 Limites des données

**10. Le montant est hors périmètre.** La cible est un comptage. Le montant n'a pas
été exploité, et son intégration future sera compliquée par un changement de
convention d'octobre 2025 qui rend les montants non comparables de part et d'autre
de cette date.

**11. Les dates de bascule tarifaire sont inférées, jamais fournies.** Les trois
dates retenues sont déduites de l'effondrement observé. **Une date fausse décalerait
la variable `jours_depuis_bascule` sur tout l'historique du produit, sans jamais
lever d'erreur.**

**12. Cinq dates du référentiel calendaire restent incertaines** et doivent être
validées sur source officielle. Un constat annexe est établi : la bibliothèque
publique utilisée initialement est **systématiquement un jour en avance** sur les
dates islamiques 2025.

**13. Les 40 périodes suspectes ne sont pas des pannes confirmées.** Elles doivent
être recoupées avec le journal d'exploitation. **Un masque posé sur un phénomène
métier réel détruirait du signal** — exactement ce que le contrat de données cherche
à éviter dans l'autre sens.

**14. Le panel n'est pas stationnaire, et cela n'a pas été traité.** Six produits
croissent de plus de 3 % par mois, quatre déclinent fortement, 28 ruptures de niveau
ont été détectées. Une fenêtre d'entraînement glissante et une variable de tendance
avaient été proposées ; **ni l'une ni l'autre n'a été implémentée**, et la
proposition n'a jamais été arbitrée. `Alimentation carte Floussy Propre` est la
conséquence directe et mesurée de cette absence.

**15. Quatre produits ne figurent dans aucun jeu à certaines mailles**, leur fenêtre
active étant plus courte que le décalage le plus long. **Ils ne recevront aucune
prévision**, ce qui contredit partiellement l'objectif de couverture des 46 produits.

**16. Deux occurrences seulement de chaque effet calendaire annuel.** L'effet
Ramadan 2025 est bien plus marqué que celui de 2026 (0,66–0,77 contre 0,77–0,95) :
**avec deux occurrences, il est impossible de savoir laquelle est représentative.**

## 10.3 Limites de modélisation

**17. Le biais du modèle A est orienté à la sous-estimation des gros produits**
(biais pondéré −0,2253 contre −0,0843 non pondéré). Il est **diagnostiqué, non
corrigé** : un recalage après lecture du test a été refusé par principe.

**18. Le modèle C ne bat pas le naïf saisonnier en agrégat** (MASE 1,2118), et un
seul produit porte cet écart.

**19. Le seuil d'instabilité du dénominateur du MASE (0,10) est un choix.** Il sépare
proprement les données observées (37 exploitables / 9 instables), mais reste
arbitraire, au même titre que les seuils des classes calendaires.

**20. Le MAE et le RMSE désignent des baselines différentes sur 18 produits sur 42.**
Le point est diagnostiqué mais **formellement non tranché** : quelle métrique arbitre
le classement des baselines reste une question ouverte.

**21. L'interaction Ramadan × créneau n'a pas été implémentée**, alors qu'elle est le
seul levier de variables mesuré comme encore ouvert (+1,95 % en régime Ramadan) et
qu'elle était recommandée dès l'EDA.

**22. DeepAR a été fermé par argument, non par mesure.** Le statut est affiché comme
tel, et l'infrastructure d'intégration des résultats est préservée.

## 10.4 Décisions métier restées ouvertes

Ces points ne sont pas des limites techniques : ce sont des **arbitrages qui
n'appartiennent pas au stagiaire** et qui restent en attente.

| Point ouvert | Enjeu |
|---|---|
| **Convention de date de `Virement reçu`** | La convention du vendredi a échoué sur le seul cas testé. Elle doit être **confirmée par l'émetteur** avant tout déploiement — c'est la réserve la plus sérieuse de la Classe 2 |
| **Statut de `Paiement Télecom`** | Retrait de service, ou retour des frais suivi d'une demande tombée à zéro ? Décision bloquée depuis plusieurs étapes |
| **Sortie de Classe 1 du sous-groupe B** | L'argument est documenté et le gel acquis ; il ne manque que la décision de périmètre |
| **Confirmation des dates de bascule tarifaire** | Trois dates inférées à valider |
| **Validation du référentiel calendaire** | Cinq dates incertaines ; la Marche Verte ne produit aucun creux alors qu'elle est fériée — jour travaillé chez Wafacash ? |
| **Nature des extournes** | Faut-il les modéliser comme fonction d'un volume amont ? La corrélation croisée plafonne à 0,368 |
| **Journée métier de `Virement reçu`** | Le lot de 4 h contient-il les opérations de la veille ? Si oui, ses variables calendaires doivent référencer J−1 |
| **Évaluation des paires de jambes** | Un produit ou deux ? Les évaluer séparément compte deux fois la même performance |
| **Confirmation des périodes suspectes** | Les 40 incidents détectés sont-ils des pannes confirmées ? |

## 10.5 Une limite de portée générale

**Les résultats du test sont consommés.** Ils ne peuvent servir à sélectionner quoi
que ce soit sans transformer le test en jeu de validation. Toute amélioration
ultérieure — y compris celles proposées au chapitre 12 — devra faire l'objet d'une
**nouvelle version** du modèle et d'un **nouveau jeu de test non ouvert**.

---

# CHAPITRE 11 — INTÉGRATION ET MISE EN PRODUCTION

> ## ⚠️ Cette partie est **en cours d'implémentation**.
>
> Aucun pipeline de production n'est opérationnel à la date de rédaction. Ce
> chapitre décrit une **architecture cible**, les **artefacts effectivement
> disponibles**, et l'**état d'avancement réel** établi par un audit de préparation
> daté du 2026-08-17. Il ne décrit à aucun endroit un système livré.
>
> L'audit conclut à un **GO avec réserves** : le développement du pipeline peut
> commencer, mais deux points bloquent la mise en service réelle.

## 11.1 Architecture cible

La chaîne visée est celle formulée par l'entreprise :

```
   BASE DE DONNÉES
          │
          ▼
   CHARGEMENT — profondeur d'historique contrôlée, par produit
          │
          ▼
   PRÉPARATION / AGRÉGATION — grille complète, contrat 0 / NA
          │
          ▼
   INGÉNIERIE DES VARIABLES — 47 (15 min) ou 43 (heure), dans l'ordre figé
          │
          ▼
   ROUTAGE PRODUIT — catalogue des 46 produits → stratégie
          │
   ┌──────┴───────┬──────────────┬───────────────┐
   ▼              ▼              ▼               ▼
MODÈLE A      MODÈLE C      RÈGLES CL. 2    zero_marque
LGBM 15 min   LGBM heure    paie/MM7/MM56   + hors périmètre
13 produits   5 produits    3 produits      25 produits
   │              │              │               │
   └──────┬───────┴──────────────┴───────────────┘
          ▼
   PRÉVISIONS — valeur + maille + drapeau de fiabilité
          │
          ▼
   DASHBOARD
```

Trois exigences transversales conditionnent cette chaîne et sont issues de l'audit.

**La sortie n'est jamais une valeur nue.** Chaque prévision doit porter sa **maille
de service** et un **drapeau de fiabilité**, faute de quoi le dashboard afficherait
un `zero_marque` indiscernable d'un vrai zéro d'activité, et une valeur `Extourne`
— documentée comme non fiable — comme une prévision ordinaire.

**Un produit hors catalogue ne doit jamais recevoir de prévision silencieuse.**
Voir §11.5, point B-2.

**La profondeur d'historique doit être contrôlée explicitement, jamais supposée.**
Voir §11.3.

## 11.2 Artefacts modèles disponibles

Les deux artefacts sont **présents, lisibles, chargeables, cohérents avec leurs
métadonnées et capables de produire une prédiction** — ce qui a été vérifié
matériellement.

| Contrôle | `models/final_15min.txt` | `models/final_heure.txt` |
|---|---|---|
| Fichier présent et non vide | ✅ 7 846 736 o | ✅ 2 099 312 o |
| Chargeable par LightGBM 4.7.0 | ✅ | ✅ |
| Nombre d'arbres | ✅ 1100 = métadonnées | ✅ 300 = métadonnées |
| Nombre de variables | ✅ 47 = métadonnées | ✅ 43 = métadonnées |
| Ordre des variables récupérable | ✅ identique aux métadonnées | ✅ identique |
| Objectif embarqué | ✅ `poisson` | ✅ `poisson` |
| Prédiction de test réussie | ✅ 200 lignes hors test | ✅ 200 lignes hors test |

Les prévisions produites lors de ce test sont strictement positives et d'ordre de
grandeur plausible : **15 min — min 0,004, max 3,112, moyenne 0,61** ; **heure —
min 0,019, max 4,703, moyenne 1,66**. Aucune valeur aberrante, aucun `NaN`.

### Le format `.txt` est suffisant

**Aucune conversion (`.pkl`, `.joblib`, `.keras`) n'est nécessaire ni
recommandée.** Le format texte natif de LightGBM est autoportant : il embarque la
structure des arbres, les noms de variables, l'objectif **et la table de
correspondance des catégories**. Il présente sur le pickle trois avantages décisifs
en production — il est lisible par un humain, il est *diffable*, et il ne dépend ni
de la version de Python ni du protocole de sérialisation. Un `.pkl` réintroduirait
une fragilité que le `.txt` n'a pas.

### Métadonnées

Deux fichiers JSON **directement exploitables par du code** accompagnent les
modèles, et couvrent tout ce dont le pipeline a besoin : maille, objectif, liste et
**ordre** des variables, variables catégorielles, produits servis, hyperparamètres
complets, période d'entraînement, graine.

Trois lacunes de traçabilité — non de fonctionnalité — sont signalées :

| Lacune | Portée |
|---|---|
| Pas de champ `version` explicite (`date_entrainement` en tient lieu) | faible |
| Les métadonnées du modèle A n'ont **pas de bloc de condensat**, contrairement à C | faible — traçabilité |
| **Schémas asymétriques** entre A et C : les clés `modele` et `artefact` sont absentes de A | faible — un pipeline lisant les deux fichiers avec le même code doit traiter ces clés comme **optionnelles**, sous peine d'erreur sur le modèle A |

### Un risque écarté par construction

Un modèle LightGBM entraîné sur des colonnes catégorielles peut, en principe,
produire des prédictions **silencieusement fausses** si le service ne présente pas
les catégories dans le même ordre qu'à l'entraînement. Ce risque a été **testé
explicitement**, car il est silencieux par nature.

Le jeu de variables complet porte **42 catégories** de produit, alors que le modèle
A n'a été entraîné que sur **13**. Deux constructions de la matrice ont été
comparées sur un échantillon stratifié hors test :

```
écart maximum : 0.0
écart moyen   : 0.0
divergence relative : 0,00 %
```

**Les prédictions sont bit à bit identiques.** LightGBM résout les catégories par la
table de chaînes embarquée dans le `.txt`, non par les codes positionnels du
tableau. Le pipeline **ne peut pas** corrompre silencieusement les prédictions en
fournissant un jeu de catégories différent.

Les noms de produits ont par ailleurs été vérifiés comme **strictement identiques**
entre métadonnées et catalogue (13/13 pour A, 5/5 pour C), accents compris : la
jointure de routage par nom est fiable.

## 11.3 Pipeline envisagé — les étapes et leurs contraintes

### Étape 1 — Chargement depuis la base

La contrainte dimensionnante est la **profondeur d'historique**, calculée à partir
des variables réellement utilisées et non approximée :

| Modèle | Décalage max | Fenêtre glissante max | « Même créneau » 28 j | **Contrainte retenue** |
|---|---:|---:|---:|---:|
| LGBM 15 min | `lag_1344` → 1 344 | `moy_672` → 673 | 28 × 96 = **2 688** | **2 688 créneaux** |
| LGBM heure | `lag_168` → 168 | `moy_168` → 169 | 28 × 24 = **672** | **672 créneaux** |

**La contrainte dominante n'est pas le décalage le plus long mais
`moy_meme_creneau_28j`** : elle exige 28 jours pleins **pour chaque créneau**.
L'intuition porterait sur `lag_1344`, qui ne couvre que 14 jours.

| Bloc | Historique minimal requis |
|---|---|
| LGBM 15 min | **2 688 créneaux = 28 jours pleins**, par produit |
| LGBM heure | **672 créneaux = 28 jours pleins**, par produit |
| Virement reçu (règle paie) | **56 jours** + les 3 derniers jours de paie (≈ 3 mois calendaires) |
| Annulation CE (MM7) | **8 jours** (7 + 1 pour le décalage) |
| Retour CE (MM56) | **57 jours** (56 + 1) |

**Recommandation : une profondeur unique de 90 jours par produit** couvre tous les
cas avec marge.

> ### ⚠️ Avertissement de dimensionnement
>
> Les 28 jours sont un **plancher strict, à imposer et contrôler explicitement en
> amont**. La raison est qu'un historique insuffisant **ne produit aucun `NaN` et
> aucune erreur** : les fenêtres glissantes utilisent un `min_periods` permissif —
> `moy_672` renvoie une valeur dès 168 observations au lieu de 672 — et le modèle
> produira une prévision d'**apparence normale mais dégradée**.
>
> À l'entraînement, un filtre de montée en charge protège de ce cas. **En
> production, ce filet n'existe pas.**

Deux précisions opérationnelles s'y ajoutent : la profondeur doit être garantie
**par produit** et non globalement, et la **grille doit être complète** — créneaux
vides à 0 explicites, non absents — car les décalages sont positionnels et des
lignes manquantes décaleraient `lag_96` de la mauvaise quantité. Les journées de
bascule horaire sont connues comme problématiques sur ce point.

### Étape 2 — Préparation et agrégation

Le code existe et est paramétré par la maille. Le contrat de données (`0` ≠ `NA`,
propagation stricte des inconnues à la ré-agrégation) doit y être maintenu.

### Étape 3 — Ingénierie des variables

**Aucune variable des deux modèles n'est irreproductible en production.** Le
classement par dépendance :

| Classement | Nombre | Dépendance |
|---|---:|---|
| 🟢 **Fonctions pures de l'horodatage** | 13 | aucune — calculables pour n'importe quelle date future |
| 🟢 **Historique de la cible** | 16 (15 min) / 12 (h) | la base, à la profondeur ci-dessus |
| 🟠 **Référentiel calendaire externe** | 15 | `data/calendar/*.csv` — **réserve principale, §11.5** |
| 🟠 **Référentiel métier tarifaire** | 2 | `data/referentiel/tarification.csv` |
| 🔴 **Irreproductible** | **0** | — |

Le référentiel tarifaire est en bonne posture : les régimes en cours ont une date de
fin **vide**, donc ouverte. Le régime courant se prolonge indéfiniment et reste
correct sans maintenance ; une intervention n'est nécessaire **que si l'entreprise
change à nouveau sa tarification** — événement métier connu à l'avance.

Le chemin complet a été **exercé de bout en bout** sur des données hors test :
`données historiques → variables (47/43 colonnes, ordre des métadonnées) →
prédiction → prévisions`.

### Étape 4 — Routage produit

**L'information existe, est complète et exacte, mais sa forme actuelle n'est pas un
registre de routage.**

Le fichier `data/processed/synthese_finale_46_produits.csv` correspond **exactement**
à l'architecture cible :

| Classe | Sous-groupe | Attendu | Constaté |
|---|---|---:|---:|
| Classe 1 | A — LightGBM 15 min | 13 | ✅ 13 |
| Classe 1 | C — LightGBM horaire | 5 | ✅ 5 |
| Classe 1 | B — règle `zero_marque` | 2 | ✅ 2 |
| Classe 2 | règle paie / MM7 / MM56 | 3 | ✅ 3 |
| Classe 3 | hors périmètre (dont groupe G) | 23 | ✅ 23 |
| **Total** | | **46** | ✅ **46** |

Il n'est cependant pas **directement consommable par du code**, pour trois raisons :

1. **La colonne de stratégie est en prose libre**, destinée à un lecteur humain —
   par exemple `zero_marque (prévision 0 + mention « produit inactif depuis le
   2025-10-20 »)`. Router là-dessus obligerait à analyser des phrases françaises
   accentuées, exactement la fragilité qu'un pipeline doit éviter.
2. **La colonne de maille mélange la maille et un commentaire** :
   `heure (restitution 15 min possible par clé uniforme ÷4)`.
3. **Le fichier est un livrable de reporting**, produit par un module où les
   Classes 2 et 3 sont **codées en dur en Python**. La vérité de l'architecture vit
   dans un module de rapport, pas dans une configuration.

> ### 🔴 Piège à signaler à l'équipe d'intégration
>
> Un second fichier, `data/processed/decision_produits.csv`, comporte des colonnes
> qui **ressemblent** à du routage. C'est un diagnostic issu d'une étape d'EDA
> antérieure, et il **contredit l'architecture finale sur au moins 5 produits** :
>
> | Produit | `decision_produits.csv` | Architecture finale |
> |---|---|---|
> | Paiement Commerçant emission | `previsible_journalier` | **`zero_marque`** |
> | Paiement commerçant réception | `previsible_journalier` | **`zero_marque`** |
> | Retour Cash Express | `non_previsible` | **MM56 glissante** |
> | Annulation cash express | `previsible_journalier` | **MM7** |
> | Virement reçu | `batch_a_exclure` | **règle paie** |
>
> **Ne pas utiliser ce fichier pour le routage.**

L'élément à créer est un fichier de correspondance
`produit → (classe, stratégie codée, maille, artefact, fiabilité)` en **valeurs
contrôlées**. C'est un travail de **transcription, pas de décision** : toutes les
décisions sont prises et tracées.

### Étape 5 — Modèles et règles

Les trois règles de Classe 2 sont **implémentées, importables et testables** — ce
sont des fonctions Python exécutables, pas seulement des descriptions dans des
rapports. Elles ont été importées avec succès pendant l'audit.

**Réserve de packaging** : elles vivent dans des modules dont la vocation est la
**validation d'étude**, pas le service. Un pipeline de production les importerait
depuis des scripts d'expérimentation. **Aucun module de service n'existe** :
`src/api/main.py` est un squelette de 13 lignes entièrement commenté, sans code
exécutable. `dashboard/app.py` est dans le même état.

Une simplification utile est acquise : **MM7 et MM56 étant bit à bit identiques à
paramètre près**, une seule fonction de moyenne mobile suffit, avec k ∈ {7, 56}.

### Étape 6 — Restitution

Deux cas de la Classe 3 demandent une attention particulière :

- **Extourne** — une valeur *peut* être produite, mais uniquement si elle est
  **explicitement marquée non fiable**. Sans drapeau, cette exception documentée
  devient un mensonge silencieux.
- **Prélèvement CNSS** — maille `aucune`. Le pipeline doit accepter qu'un produit du
  catalogue **n'ait aucune sortie**, sans considérer cela comme une erreur.

## 11.4 Intégration au dashboard

L'architecture prévue par le cahier des charges est une **API REST (FastAPI)**
exposant les prévisions par produit et par créneau, consommée par un **dashboard
Streamlit** offrant la sélection du produit, la comparaison prévu/réalisé et des
indicateurs de performance. Les modèles sont chargés depuis un volume monté, jamais
copiés dans l'image du conteneur.

**Les deux composants sont à l'état de squelette commenté.** Aucun code exécutable
n'existe.

[À COMPLÉTER — les spécifications fonctionnelles précises du dashboard cible
(maquettes, indicateurs attendus, fréquence de rafraîchissement, utilisateurs,
droits d'accès) ne sont pas documentées dans le dépôt au-delà de cette description
générale.]

Trois exigences d'affichage découlent néanmoins directement des résultats du
projet :

1. **Afficher la maille de service de chaque produit.** Trois mailles coexistent ;
   une prévision journalière ne doit pas être présentée dans le même format qu'une
   prévision à 15 minutes.
2. **Distinguer visuellement une prévision d'une non-prévision.** Un `zero_marque`
   doit porter sa mention « produit inactif depuis le 2025-10-20 » ; un produit de
   Classe 3 ne doit pas afficher de valeur.
3. **Ne pas afficher de moyenne inter-mailles.** Aucune n'est définie dans le
   projet.

## 11.5 État d'avancement

> ## Cette partie est en cours d'implémentation.

### Ce qui est acquis

| Élément | État |
|---|---|
| Artefacts modèles A et C | ✅ présents, chargeables, testés |
| Métadonnées exploitables par code | ✅ complètes pour le service |
| Ingénierie des variables reproductible | ✅ 0 variable irreproductible |
| Sécurité temporelle du *feature engineering* | ✅ auditée, aucune fuite |
| Catalogue des 46 produits | ✅ complet et exact |
| Règles Classe 2 | ✅ implémentées et importables |
| Chemin données → variables → modèle → prévision | ✅ **exercé de bout en bout hors test** |
| Gel des modèles | ✅ SHA-256 du modèle C identique avant/après évaluation |

### Ce qui reste à faire

**Deux points bloquent la mise en service réelle** — pas le développement.

> ### 🔴 B-1 — Couverture du référentiel calendaire
>
> **C'est la réserve la plus sérieuse, et elle se dégrade toute seule avec le
> temps.**
>
> | Fichier | Dernière date couverte |
> |---|---|
> | `feries_civils.csv` | **2026-11-18** |
> | `feries_religieux.csv` | **2026-08-26** |
> | dont **Ramadan** | **2026-03-19** — Ramadan 2027 n'est **pas défini du tout** |
>
> À la date de l'audit (2026-08-17), il reste **9 jours** de couverture des fériés
> religieux et 3 mois des fériés civils.
>
> Le mode de défaillance est **silencieux** : au-delà de ces bornes, aucune erreur
> n'est levée. `est_ramadan` vaudra simplement 0, `est_ferie` vaudra 0, et la
> distance à un Aïd sera calculée par rapport à un événement inexistant. **Le modèle
> produira des prévisions d'apparence normale en ignorant purement et simplement le
> Ramadan** — alors que c'est l'effet calendaire majeur documenté sur ces séries.
>
> Deux facteurs aggravants : les dates au-delà de la période des données sont
> estimées et **non vérifiées**, et le module de calendrier indique lui-même que
> « le référentiel n'est pas définitif : il doit être validé par l'encadrant à
> partir d'une source officielle ».
>
> **Le calendrier religieux marocain dépend d'observations lunaires et ne peut pas
> être extrapolé par calcul.** C'est une dépendance externe irréductible, à traiter
> comme un **processus de maintenance annuel**, pas comme un fichier livré une fois.

> ### 🔴 B-2 — Comportement sur produit inconnu
>
> **Non défini.** Aucun mécanisme n'a été trouvé pour traiter un produit absent du
> catalogue : pas de branche de repli, pas de valeur par défaut documentée, pas de
> journalisation d'alerte prévue.
>
> Or les deux modèles ont un comportement **dangereusement silencieux** face à un
> produit inconnu : LightGBM traite une catégorie non vue à l'entraînement comme une
> valeur manquante et **produit tout de même une prédiction numérique plausible**,
> sans avertissement ni exception. Un nouveau produit apparaissant dans la base
> recevrait donc une prévision d'apparence normale, en réalité dépourvue de tout
> fondement.
>
> Le risque est symétrique côté Classe 3 : un produit inconnu routé par défaut vers
> « aucune prévision » donnerait un **zéro non marqué**.
>
> **Un produit absent du catalogue doit déclencher un rejet explicite ou une alerte,
> jamais une prévision.**

### Éléments à créer, par ordre de priorité

**Priorité 1 — avant la mise en service**

1. **Référentiel calendaire étendu**, Ramadan 2027 inclus, depuis une source
   officielle validée par l'encadrant, **plus un contrôle de couverture** : le
   pipeline doit refuser de prévoir au-delà de la dernière date couverte plutôt que
   de produire des variables fausses.
2. **Politique « produit inconnu »** : décision explicite (rejet, alerte, ou mise en
   quarantaine), puis implémentation.

**Priorité 2 — structurants pour le pipeline**

3. **Registre de routage machine** en valeurs contrôlées, transcrit depuis
   `synthese_finale_46_produits.csv` — **jamais depuis `decision_produits.csv`**.
4. **Module de service Classe 2** : portage des trois règles depuis les modules de
   validation vers un module d'inférence.
5. **Module d'inférence** : chargement des artefacts et métadonnées, construction de
   la matrice dans l'ordre déclaré, prédiction, routage. `src/api/main.py` est à
   écrire.

**Priorité 3 — robustesse et traçabilité**

6. **Contrôle de profondeur d'historique** — 28 jours pleins par produit, vérifiés
   explicitement puisque l'insuffisance ne se signale pas d'elle-même.
7. **Déclaration en configuration** des chemins de modèles, de l'horizon de
   prévision et de la profondeur d'historique de service — aucun des trois n'y
   figure aujourd'hui.
8. **Drapeau de fiabilité dans la sortie**, pour distinguer une prévision ML d'un
   `zero_marque` et d'une valeur explicitement non fiable.
9. **Alignement documentaire** : le commentaire du code de la règle de paie affirme
   « 5 cas observés sur 5 » là où les rapports établissent **6 sur 9** et où le test
   a montré un échec. Le code est **plus affirmatif que les preuves** ; le
   commentaire doit être aligné **sans toucher à la convention elle-même**.
10. **Condensat de référence pour le modèle A**, qui n'en possède pas.

### Points non bloquants recensés

| # | Point | Gravité |
|---|---|---|
| NB-1 | Le routage existe mais en prose libre | moyenne |
| NB-2 | `decision_produits.csv` contredit l'architecture sur ≥ 5 produits | moyenne |
| NB-3 | Les règles Classe 2 vivent dans des modules de validation | moyenne |
| NB-4 | Aucun module d'inférence — API et dashboard sont des squelettes | moyenne |
| NB-5 | Réserve métier sur la convention du vendredi | moyenne |
| NB-11 | `min_periods` permissif : un historique court dégrade sans erreur | moyenne |
| NB-14 | `zero_marque` et Extourne exigent un drapeau de fiabilité | moyenne |
| NB-7 à NB-13 | Traçabilité des métadonnées, colonne d'horodatage non persistée | faible |

### Verdict de l'audit de préparation

> ## 🟠 GO AVEC RÉSERVES
>
> Le pipeline **peut commencer**. Aucun élément critique n'est absent au point
> d'interdire le démarrage : le chemin `données → variables → modèle → prévision` a
> été exercé de bout en bout avec succès sur des données hors test.
>
> Les deux réserves B-1 et B-2 doivent être verrouillées **avant la mise en service
> réelle**. Ce sont des éléments **à créer**, pas des erreurs à corriger : rien de
> ce qui existe n'est faux.

---

# CHAPITRE 12 — PERSPECTIVES

Chaque perspective ci-dessous est **justifiée par un problème effectivement
observé**. Aucune ne consiste à essayer un modèle supplémentaire pour la seule
raison qu'il existe.

## 12.1 Amélioration des données et de l'information métier

**1. Obtenir la date d'échéance du `Prélèvement CNSS`.**
*Justification* : le volume est déjà prévisible à ±15 % ; **seul le jour ne l'est
pas**, oscillant entre le 17 et le 21 du mois sans ancrage calendaire. C'est le
meilleur rapport valeur/effort du dossier, et c'est un problème d'information, pas
de modélisation. Avec cette seule variable, le produit deviendrait immédiatement
prévisible.

**2. Faire confirmer par l'émetteur la convention de date de `Virement reçu`.**
*Justification* : la règle du report du vendredi a **échoué sur le seul cas
réellement testé**, avec un biais de +1 667,65. Elle est établie sur 6 vendredis
reportés contre 3 non reportés. Un mécanisme métier explicite lèverait directement
la principale réserve de la Classe 2.

**3. Obtenir le calendrier des campagnes de `Paiement Vignette`.**
*Justification* : le produit est saisonnier par campagne, et une seule campagne
existe dans l'historique — elle ne ressemble pas à celle à prévoir (29 jours
d'écart, facteur 6).

**4. Trancher le statut de `Paiement Télecom`.**
*Justification* : c'est la seule décision de périmètre encore ouverte de longue date,
et elle bloque le traitement du produit.

**5. Valider le référentiel calendaire sur source officielle**, et l'étendre au-delà
de 2026 — Ramadan 2027 inclus. *Justification* : voir §11.5, réserve B-1. C'est
également une condition de la mise en production.

**6. Confirmer les trois dates de bascule tarifaire**, aujourd'hui inférées.
*Justification* : une date fausse décale une variable sur tout l'historique du
produit **sans jamais lever d'erreur**.

## 12.2 Amélioration du pipeline

**7. Corriger la règle d'extinction « silence > 60 jours ».**
*Justification* : elle a produit **trois faux positifs mesurés** — `Commerçant to
commerçant` (×22 de volume après le « silence »), MINTROUTE (×12), Transfert
Wafacash (×1,9). Sur des séries rares, un silence de six mois est banal. C'était de
la rareté qui ressemblait à une extinction.

**8. Créer le registre de routage en valeurs contrôlées**, et signaler explicitement
que `decision_produits.csv` ne doit pas servir au routage.

**9. Imposer un contrôle explicite de profondeur d'historique**, puisqu'une
insuffisance ne se signale ni par une erreur ni par une valeur manquante.

## 12.3 Monitoring

**10. Surveiller la reprise des produits mis en sommeil.** La règle `zero_marque`
prévoit déjà un garde-fou — volume mensuel ≥ 10 transactions ⇒ règle suspendue et
produit ré-instruit. Il doit être implémenté et non seulement documenté.

**11. Surveiller la dérive de biais sur les gros produits.** Le biais du modèle A est
orienté à la sous-estimation des produits à fort volume (−0,2253 pondéré contre
−0,0843 non pondéré). Ce comportement est connu et non corrigé ; il doit être suivi.

**12. Contrôler la couverture calendaire à chaque exécution**, avec refus de prévoir
au-delà de la dernière date couverte.

## 12.4 Amélioration future des modèles

**13. Implémenter l'interaction Ramadan × créneau.**
*Justification* : c'est le **seul levier de variables mesuré comme encore ouvert**
(+1,95 % en régime Ramadan), il était recommandé dès l'EDA, et il se situe là où la
théorie le prédisait. Il faut cependant noter que toute expérience Ramadan est
**diluée par 9 plis muets sur 11** et que le Ramadan n'était pas dans la période de
test.

**14. Traiter la non-stationnarité d'`Alimentation carte Floussy Propre`.**
*Justification* : c'est le seul produit servi dont le MASE dépasse 2, la cause est
identifiée (densité ×4 entre plis 1 et 4), et c'est un problème de **fenêtre
d'entraînement, pas d'algorithme**. Le sujet recoupe la proposition jamais arbitrée
d'une fenêtre glissante et d'une variable de tendance.

**15. Réexaminer `Extourne` et `Paiement Commerçant emission Confrère`** quand
l'historique le permettra. *Justification* : leurs décisions sont explicitement
provisoires. Pour Extourne, l'inclusion au périmètre d'entraînement 15 minutes a
déjà démontré une correction du placement intra-journalier sur **4 plis sur 4** — la
piste est mesurée, pas spéculative.

**16. Pondérer les métriques inter-produits par le volume**, ou au minimum
dédoublonner les libellés identiques. *Justification* : les deux Micro Paiement
comptent double dans toutes les moyennes non pondérées, avec des métriques sans
portée opérationnelle.

**17. Étudier l'intégration du montant**, aujourd'hui hors périmètre, en tenant
compte du changement de convention d'octobre 2025.

## 12.5 Ce qu'il ne faut pas faire

> **Relancer une recherche de modèle.**
>
> Quinze branches expérimentales sur seize sont fermées sur le protocole officiel,
> avec artefacts traçables. Le canal des hyperparamètres est épuisé (+0,06 %), le
> canal des variables est saturé (trois ablations indépendantes concordantes), le
> canal de la loi est fermé (biais dégradé pour tout *p*), et le canal de
> l'implémentation est fermé (+4,45 % à +10,73 % de dégradation).
>
> **Les gains restants sont calendaires et informationnels, pas algorithmiques.**
> Changer de famille de modèles ne peut pas les atteindre.

Une contrainte de méthode s'applique par ailleurs à toute amélioration : **les
résultats du test sont consommés**. Toute nouvelle version devra faire l'objet d'un
**nouveau jeu de test non ouvert**.

---

# CONCLUSION GÉNÉRALE

## Le problème posé

Wafacash exploite MyWafacash, une application mobile de services financiers dont
l'activité se répartit sur **46 libellés de service**. Le pilotage interne affiche
une prévision fondée sur une **moyenne mobile à quatre semaines**, et la question du
stage était de savoir s'il est possible de faire mieux — produit par produit, et à
quelle résolution temporelle.

La difficulté n'était pas celle d'un problème de prévision classique. Sur les
**8 884 029 transactions** de la période, agrégées sur une grille de 15 minutes,
**17,2 % seulement des créneaux portent au moins une transaction**. Le rapport de
volume entre le produit le plus important et le plus faible est de l'ordre de deux
millions. Un produit concentre **24,4 % du volume total sur 0,72 % des créneaux**.
Et sur la moitié du panel, **le prédicteur zéro est la baseline la plus difficile à
battre** — c'est-à-dire que s'abstenir est la meilleure stratégie au sens de
l'erreur absolue.

Le vrai risque du projet n'était donc pas d'obtenir de mauvaises métriques : c'était
d'en obtenir d'excellentes sans aucune valeur opérationnelle.

## L'approche retenue

Trois choix structurent la réponse apportée.

**Adapter la maille plutôt que réduire le périmètre.** L'hypothèse de départ — un
pas unique de 15 minutes — a été abandonnée après mesure, de même que l'alternative
qui consistait à écarter les produits sous un seuil de volume. Élargir la maille
**conserve les 46 produits là où réduire le périmètre en éliminait 25**. Chaque
produit est modélisé à la résolution où sa série porte effectivement de
l'information : 13 à 15 minutes, 5 à l'heure, 28 au jour.

**Trier avant de modéliser.** Les 46 produits ont été répartis en trois classes :
20 relevant de l'apprentissage automatique, 3 de règles statistiques, et
**23 déclarés hors périmètre sur critère absolu documenté** — ratio de volume,
couverture d'événements, ou impossibilité de définir la métrique. Cette dernière
décision est un résultat du projet, pas un renoncement : sur 13 produits totalisant
**123 transactions en 502 jours**, aucune métrique du protocole n'est définissable.

**Protéger la mesure autant que le modèle.** Le jeu de test a été scellé derrière un
garde-fou logiciel exigeant une confirmation explicite et un motif journalisé, et
n'a été ouvert qu'**une seule fois par bloc**, après des audits de gel de 82 et
47 contrôles sans anomalie. La raison en est simple : contrairement à une fuite de
variable, **une fuite de test ne laisse aucune trace mesurable**.

## Pourquoi une architecture multi-produits

Parce qu'aucune architecture unique ne pouvait convenir, et que la mesure l'a
montré à trois reprises.

Sur les produits denses, une maille fine est le seul endroit où le signal
court terme existe : l'autocorrélation résiduelle au décalage 1 vaut **0,584 à
15 minutes, 0,148 à l'heure, −0,149 au jour**.

Sur les produits intermédiaires, la même mesure s'inverse : à l'heure,
**5 produits sur 5** battent leur meilleure baseline ; à 15 minutes, **0 sur 5**.

Et sur les produits rares, la question ne se pose pas en termes de modèle : la
métrique elle-même cesse d'être définie, le dénominateur du MASE tombant à 0,0036
sur le cas le plus extrême.

L'architecture finale est volontairement sobre : **deux modèles d'apprentissage
seulement**, tous deux LightGBM sous perte de Poisson — un à 15 minutes
(1 100 arbres, 47 variables, 13 produits), un à l'heure (300 arbres, 43 variables,
5 produits) — complétés par trois règles statistiques et une règle de non-service
explicitement marquée.

## Les résultats

Sur la période de test **2026-05-18 → 2026-07-27** (71 jours), **21 produits ont été
évalués et 19 battent l'outil en place**.

| Bloc | Métrique officielle | Résultat | Gain vs outil actuel | Produits gagnants |
|---|---|---:|---:|---|
| Modèle A — 15 min | MASE | **0,6111** | +25,03 % (MASE) · +60,40 % (MAE) | **11 / 13** |
| Modèle C — heure | MASE | **1,2118** | +10,92 % (MASE) · +11,41 % (MAE) | **5 / 5** |
| Classe 2 — jour | MASE par produit | 0,520 · 0,735 · 0,742 | +16,40 % · +15,97 % · +3,82 % | **3 / 3** |

Les deux modèles gagnent **11 semaines sur 11**, ce qui écarte l'hypothèse d'un
résultat porté par quelques journées favorables.

Un résultat de méthode mérite d'être retenu autant que les chiffres : **le critère
qui a sélectionné les modèles n'est pas l'erreur absolue mais le biais**. Tweedie
1.3 gagnait 1,53 % de MAE en dégradant le biais de 80 %, dans le sens de la
sous-prévision. Pour un objectif de dimensionnement, une prévision légèrement moins
précise mais bien calibrée vaut mieux qu'une prévision plus précise qui sous-estime
l'affluence.

Et un enseignement contre-intuitif : **les deux plus gros gains du projet n'ont pas
été obtenus en changeant de modèle, mais en corrigeant le protocole
d'entraînement** — le retrait du produit batch, qui figeait le modèle à une seule
itération, et la correction du périmètre de la validation d'arrêt, qui a rapporté
**26 % d'amélioration sans toucher un seul hyperparamètre**. À titre de comparaison,
l'optimisation d'hyperparamètres en a rapporté 0,06 %.

## La valeur apportée

Elle est réelle, et il faut la formuler précisément.

Sur les **produits à fort volume** — `retrait`, `versement propre`, `mobile to
mobile` émission et réception — le modèle atteint des MASE de 0,09 à 0,60 avec un
biais relatif inférieur à 1,3 %. Ce sont les séries qui portent l'essentiel du
volume, donc celles dont la prévision a une conséquence opérationnelle.

Le **biais est divisé par 8** par rapport à la baseline métier à 15 minutes
(+0,707 contre −0,084). En pilotage de flux, cette calibration vaut souvent
davantage qu'un gain d'erreur absolue.

Enfin, la valeur ne réside pas seulement dans les modèles. **Savoir que 23 produits
ne sont pas prévisibles avec les données disponibles, et savoir précisément
pourquoi**, est un livrable en soi : pour trois d'entre eux, le blocage n'est pas
statistique mais informationnel, et une seule variable métier suffirait à le lever.

## Les limites

Elles sont assumées et documentées, et trois d'entre elles doivent accompagner toute
citation des résultats.

**Le gain défendable à 15 minutes est +18,29 %, pas +60,40 %.** Le second chiffre est
mesuré contre un outil que la baseline de persistance bat déjà largement.

**Une seule période de test de 71 jours, non répétable.** Elle dit ce qui s'est passé
sur cette période, pas la performance moyenne. **Aucun test de significativité
statistique n'a été réalisé** et aucun n'est praticable sur une ouverture unique ; le
plancher d'interprétabilité mesuré est de +0,79 %.

**La règle de `Virement reçu` a échoué sur son seul cas de report réellement testé**,
faisant chuter son gain de +84,94 % en développement à +15,97 % au test. Le mécanisme
est identifié — la convention de date inférée n'est pas la bonne — et la règle reste
la meilleure des six méthodes évaluées, mais **son déploiement est conditionné à une
confirmation de l'émetteur**.

S'y ajoutent le fait que le modèle horaire ne bat pas le naïf saisonnier en agrégat,
que le Ramadan n'était pas représenté dans la période de test, et que plusieurs
arbitrages métier restent ouverts.

## La prochaine étape

**L'intégration dans l'architecture de l'entreprise — base de données → pipeline de
prévision → dashboard — est la seule étape encore à réaliser, et elle est en
cours.**

Un audit de préparation daté du 2026-08-17 conclut à un **GO avec réserves**. Les
deux artefacts modèles sont présents, chargeables et fonctionnels ; l'ingénierie des
variables est reproductible et temporellement sûre — **aucune de ses 47 ou
43 variables n'est irreproductible en production** ; le catalogue des 46 produits
est complet et exact ; les trois règles statistiques sont implémentées et
importables. Le chemin complet `données → variables → modèle → prévision` a été
**exercé de bout en bout avec succès** sur des données hors test.

Deux points bloquent cependant la mise en service réelle, et aucun des deux n'est un
problème de modélisation :

- **la couverture du référentiel calendaire**, qui expire dans les jours qui suivent
  l'audit et dont l'insuffisance produirait des prévisions fausses **sans lever la
  moindre alerte** — le Ramadan étant l'effet calendaire majeur de ces séries ;
- **la politique de traitement d'un produit inconnu**, aujourd'hui non définie, alors
  qu'un produit hors catalogue recevrait une prédiction plausible mais dépourvue de
  tout fondement.

Restent à construire un registre de routage en valeurs contrôlées, un module
d'inférence — l'API et le dashboard sont aujourd'hui des squelettes commentés — et
un contrôle explicite de profondeur d'historique, indispensable puisqu'un historique
insuffisant **ne produit ni erreur ni valeur manquante**, seulement une prévision
dégradée d'apparence normale.

Ces éléments sont **à créer, non à corriger** : rien de ce qui existe n'est faux.

---

# INFORMATIONS À COMPLÉTER AVANT VERSION FINALE

| # | Information manquante | Section concernée | Source nécessaire | Importance |
|---:|---|---|---|---|
| 1 | Nom de l'auteur, établissement, filière, année universitaire | Page de garde | Étudiant | **critique** |
| 2 | Nom de l'encadrant entreprise et de l'encadrant académique | Page de garde, Remerciements | Étudiant | **critique** |
| 3 | Dates exactes de début et de fin du stage | Page de garde | Étudiant / convention | **critique** |
| 4 | Présentation de Wafacash : historique, positionnement, activités, rattachement, effectifs, organisation de l'entité d'accueil | §1.1 | Documentation entreprise | **critique** |
| 5 | Positionnement de MyWafacash dans l'offre Wafacash (part d'activité, cible clientèle, canaux) | §1.2 | Métier | moyenne |
| 6 | Description de l'usage opérationnel réel de la prévision : qui la consulte, à quelle fréquence, pour quelle décision | §1.2, §11.4 | Métier | **critique** — conditionne l'interprétation métier des résultats |
| 7 | Spécifications fonctionnelles du dashboard cible : maquettes, indicateurs, rafraîchissement, utilisateurs, droits | §11.4 | Métier / IT | moyenne |
| 8 | Description technique de la base de données source du pipeline : SGBD, schéma, fréquence d'alimentation, latence | §11.1, §11.3 | IT | **critique** — le chapitre 11 raisonne sur une base abstraite |
| 9 | Convention réelle de l'émetteur pour le jour de paie de `Virement reçu` quand le dernier jour ouvré tombe un vendredi | §8.8, §12.1 | Émetteur / métier | **critique** — conditionne le déploiement de la règle |
| 10 | Date d'échéance du `Prélèvement CNSS` | §12.1 | Métier | moyenne — débloquerait un produit |
| 11 | Calendrier des campagnes de `Paiement Vignette` | §12.1 | Métier | faible |
| 12 | Statut de `Paiement Télecom` : retrait de service ou retour des frais ? | §10.4, §12.1 | Métier | moyenne |
| 13 | Confirmation des trois dates de bascule tarifaire (aujourd'hui inférées) | §2.5, §10.2 | Métier | moyenne |
| 14 | Référentiel calendaire officiel étendu, Ramadan 2027 inclus | §11.5 | Source officielle / encadrant | **critique** — bloque la mise en service |
| 15 | Confirmation que les 40 périodes suspectes sont des pannes réelles | §2.3, §10.4 | Journal d'exploitation IT | moyenne |
| 16 | La Marche Verte est-elle un jour travaillé chez Wafacash ? | §2.5 | Métier | faible |
| 17 | Arbitrage sur la sortie de Classe 1 du sous-groupe B | §7.3, §10.4 | Encadrant | moyenne |
| 18 | Arbitrage sur l'évaluation des cinq paires de jambes : un produit ou deux ? | §10.1 | Encadrant | faible |
| 19 | Politique retenue pour un produit inconnu | §11.5 | Encadrant / IT | **critique** — bloque la mise en service |
| 20 | Environnement technique cible du pipeline : ordonnanceur, conteneurisation effective, supervision | §11 | IT | moyenne |
| 21 | Nature métier de `Retour Cash Express` et cause de sa croissance | §9.5 | Métier | faible |
| 22 | Le lot de 4 h de `Virement reçu` contient-il les opérations de la veille ? | §10.4 | Métier | moyenne |

**Synthèse** : 8 informations critiques, 9 d'importance moyenne, 5 faibles. Les
critiques se répartissent en trois familles — l'administratif du rapport (1 à 3),
le contexte de l'organisme et de l'usage (4, 6, 8), et les deux dépendances qui
bloquent la mise en service (9, 14, 19).

---

# ANNEXE — TABLEAU DE TRAÇABILITÉ

Chaque section du rapport et ses sources dans le dépôt. L'objectif est de pouvoir
vérifier rapidement d'où vient chaque information importante.

| Section du rapport | Source(s) utilisée(s) |
|---|---|
| **Résumé, Abstract** | `reports/synthese_finale_46_produits.md` (chiffres consolidés) |
| **§1.1 Organisme** | Aucune source — signalé `[À COMPLÉTER]` |
| **§1.2 Contexte, règle de comptage** | `docs/decisions.md` (D-006, D-025, D-043) · `reports/qualite_donnees.md` §5-6 · `reports/synthese_features.md` §6 |
| **§1.3 Problématique** | `reports/synthese_4a.md` (sparsité, volumes) · `reports/synthese_4b.md` (décomposition, ruptures) · `reports/synthese_eda.md` (décisions 1 à 5) |
| **§1.4 Objectifs** | `docs/decisions.md` (D-001, D-002, D-009, D-025, D-040) · `docs/README.md` (dispositions du cahier des charges remplacées) |
| **§2.1 Données** | `reports/qualite_donnees.md` §1-3, §6 · `README.md` |
| **§2.2 Structure temporelle** | `reports/qualite_donnees.md` §7 · `config/config.yaml` (`grille`) · `reports/synthese_eda.md` |
| **§2.3 Qualité** | `reports/qualite_donnees.md` §4-6 · `reports/changement_heure.md` · `reports/synthese_eda.md` décision 6 · `docs/decisions.md` (D-007, D-008, D-010, D-011, D-012) · `reports/decision_g_produits_inevaluables.md` (règle d'extinction) |
| **§2.4 Distribution des produits** | `reports/synthese_4a.md` (tableau de sparsité complet) |
| **§2.5 EDA temporelle** | `reports/synthese_4b.md` (décomposition MSTL, ACF, ruptures, corrélation croisée) · `reports/synthese_eda.md` décisions 4, 5 · `docs/decisions.md` (D-013, D-014, D-016, D-021) |
| **§3.1 Cible** | `docs/decisions.md` (D-002, D-007, D-009) |
| **§3.2 Maille** | `docs/decisions.md` (D-001, D-002, D-003, D-005, D-050, D-051, D-052, D-053) · `reports/synthese_eda.md` décisions 1, 2 |
| **§3.3 Hétérogénéité** | `reports/synthese_4a.md` · `docs/decisions.md` (D-024, D-044) · `reports/decision_g_produits_inevaluables.md` |
| **§3.4 Trois classes** | `reports/synthese_finale_46_produits.md` §2-3 · `reports/selection_modeles_finaux.md` §8 · `docs/decisions.md` (D-004, D-059) |
| **§3.5 Protocole de validation** | `docs/decisions.md` (D-023, D-029, D-039, D-040, D-041, D-048) · `reports/baselines_6a.md` (plis) · `reports/synthese_features.md` §5 · `reports/audit_feature_engineering.md` |
| **§4 Ingénierie des variables** | `reports/synthese_features.md` (intégral) · `docs/decisions.md` (D-017, D-018, D-019, D-020, D-045, D-060, D-038) · `models/final_*_metadonnees.json` (listes exactes) · `reports/correction_encodage_cyclique.md` · `reports/ablation_ramadan_creneau.md` |
| **§5 Baselines et métriques** | `reports/baselines_6a.md` (intégral) · `docs/decisions.md` (D-024, D-025, D-026, D-027, D-028, D-042, D-043, D-044, D-046, D-057) · `reports/synthese_eda.md` décision 7 |
| **§6.1 Vue d'ensemble** | `reports/selection_modeles_finaux.md` §1 (tableau d'audit) |
| **§6.3 Poisson vs Tweedie** | `reports/objectifs_8.md` · `reports/comparaison_objectifs_poisson_tweedie.md` · `docs/decisions.md` (D-022, D-055, D-064) · `reports/dispersion.log` / `reports/sensitivity_mars2026.md` (surdispersion) |
| **§6.4 Implémentations** | `reports/comparaison_globale_modeles_15min.md` · `reports/comparaison_modeles_15min.md` · `docs/decisions.md` (D-066) |
| **§6.5 Découvertes de dispositif** | `docs/decisions.md` (D-050 bis, D-058, D-059, D-063) · `reports/ablation_6c.md` · `reports/lightgbm_6b.md` |
| **§6.6 Optuna** | `reports/lightgbm_7_optuna.md` · `reports/synthese_etape7.md` · `reports/audit_etape7.md` · `docs/decisions.md` (D-061, D-062) · `reports/comparaison_globale_modeles_15min.md` §5 (bruit d'exécution) |
| **§6.7 Modèles écartés** | `reports/selection_modeles_finaux.md` §7 |
| **§6.8 Quatre leviers** | `reports/selection_modeles_finaux.md` §6 · `reports/ablation_features_ratios.md` · `reports/ablation_dynamique_15min.md` · `reports/ablation_variables_8.md` · `reports/ablation_ramadan_creneau.md` |
| **§7.1 Sélection** | `reports/selection_modeles_finaux.md` (intégral) |
| **§7.2-7.3 Modèles A et C** | `docs/decisions.md` (D-065, D-067) · `models/final_15min_metadonnees.json` · `models/final_heure_metadonnees.json` · `reports/iterations_finales_10.md` · `reports/audit_modele_A_preparation_C.md` §C3 · `reports/entrainement_final_heure.md` · `reports/modelisation_sous_groupe_C.md` |
| **§7.3 Sous-groupe B** | `reports/decision_sous_groupe_B_classe1.md` · `reports/validation_sous_groupe_B_classe1.md` · `reports/selection_modeles_finaux.md` §5 |
| **§7.4 Classe 2** | `reports/harmonisation_classe2.md` · `reports/validation_sous_groupe_B.md` · `reports/validation_retour_cash_express.md` · `reports/audit_final_classe2.md` |
| **§7.5 Classe 3** | `reports/decision_g_produits_inevaluables.md` · `reports/triage_produits_restants.md` · `reports/test_extourne.md` · `reports/test_paiement_vignette.md` · `reports/test_floussy_tier.md` · `reports/test_retrait_detaillant.md` · `reports/test_alimentation_detaillant.md` · `reports/test_paiement_commercant_confrere_emission.md` · `reports/test_batch_produits.md` |
| **§7.6 Tableau maître** | `reports/synthese_finale_46_produits.md` §3 · `data/processed/synthese_finale_46_produits.csv` |
| **§7.7 Audits de gel** | `reports/audit_final_freeze.md` · `reports/audit_final_classe2.md` |
| **§8.1-8.7 Test final** | `reports/evaluation_finale_15min.md` · `reports/evaluation_finale_heure.md` · `reports/evaluation_finale_classe2.md` · `data/processed/evaluation_finale_*.csv` |
| **§8.8 Problème de la règle de paie** | `reports/evaluation_finale_classe2.md` §4.2-4.5 |
| **§8.9 Dev vs test** | `reports/evaluation_finale_classe2.md` §8 |
| **§9 Analyse des résultats** | `reports/synthese_finale_46_produits.md` §10-13 · `reports/analyse_erreurs_lightgbm_15min.md` · `reports/analyse_retour_cash_express.md` |
| **§10 Limites** | `reports/synthese_finale_46_produits.md` §14 · `reports/selection_modeles_finaux.md` §9 · `reports/evaluation_finale_*.md` (sections Limites) · `docs/decisions.md` (points ouverts D-030 à D-038, D-045, D-046) |
| **§11 Intégration** | `reports/audit_preparation_pipeline.md` (intégral — source unique et principale) · `src/api/main.py` · `dashboard/app.py` (état de squelette constaté) · `models/final_*_metadonnees.json` |
| **§12 Perspectives** | `reports/synthese_finale_46_produits.md` §16 · `reports/audit_preparation_pipeline.md` §13 |
| **Conclusion** | Synthèse des sources ci-dessus |

## Note sur les incohérences relevées entre sources

Trois divergences ont été rencontrées entre documents et sont signalées ici plutôt
que masquées.

**1. Le ratio du report du vendredi.** Un rapport d'étude annonçait un ratio de
**5 sur 9**, la validation ultérieure le corrige à **6 sur 9** en signalant
explicitement l'écart, et le commentaire du code affirme **5 sur 5**. Le chiffre
retenu dans ce rapport est **6/9**, celui de la validation, plus récente et
explicitement correctrice. L'alignement du commentaire du code figure en §11.5.

**2. Le gain de développement de `Retour Cash Express`.** Deux conventions portent le
nom MM56. La convention gelée est la **glissante**, et son gain de développement est
de **+8,98 %** — non les +11,41 % de la convention constante, écartée. Ce rapport
n'utilise que le chiffre de la convention gelée.

**3. Le fichier `decision_produits.csv`.** Il contredit l'architecture finale sur au
moins 5 produits, étant un diagnostic d'EDA antérieur. Ce rapport n'en tire que les
critères d'affectation de maille (§3.2), jamais le routage. Le point est signalé en
§11.3 comme un piège pour l'équipe d'intégration.

Une quatrième divergence, de nature différente, concerne la **part masquée du
panel** : l'EDA rapporte 0,38 %, la configuration finale 0,42 %. L'écart tient au
nombre d'entrées retenues entre les deux étapes (60 candidates, 40 retenues) et
n'est pas une contradiction. Les deux chiffres sont cités avec leur contexte en §2.3.

---

*Fin du rapport — version 1, 2026-08-17.*
