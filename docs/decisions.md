# Journal des décisions — MyWafacash

**Source de vérité unique du projet.** Toute décision de périmètre, d'architecture,
de traitement ou d'évaluation est consignée ici. Les autres documents décrivent et
argumentent ; c'est ce journal qui fait foi sur *ce qui a été décidé*.

## Comment lire ce journal

Une entrée par décision, numérotée à vie. **Une décision annulée n'est jamais
supprimée** : elle passe au statut `remplacée` et l'entrée qui lui succède la cite
dans son champ `Remplace`. C'est l'historique qui donne sa valeur au journal —
savoir ce qui a été écarté, et pourquoi, vaut autant que savoir ce qui a été retenu.

| Statut | Sens |
|---|---|
| `arrêtée` | Décidée, appliquée, non rediscutée sans nouvelle entrée |
| `provisoire` | Appliquée, mais conditionnée à une vérification ou à un arbitrage |
| `remplacée` | Annulée par une entrée ultérieure, conservée pour l'historique |
| `en attente métier` | Question posée, non tranchée, aucun code n'en dépend silencieusement |

**Numérotation.** Les numéros **D-050 à D-057** sont réservés au bloc des
décisions remplacées, en fin de document — ils y consignent les décisions
antérieures à la révision d'architecture. Les décisions actives vont donc de
D-001 à D-049, puis reprennent à **D-058**. Une entrée créée en session 6b a
enfreint cette réserve et porte un D-050 en doublon ; elle est signalée sous le
libellé `D-050 bis` dans le bloc de fin, en attente d'arbitrage.

Les documents de référence sont, par ordre d'autorité :
`docs/note_synthese_mywafacash.docx` (version courante),
`docs/note_cadrage_revisee.docx` (antérieure à la révision d'architecture),
`docs/plan_de_travail.docx`, `docs/cahier_des_charges.docx`.

---

# Architecture

## D-001 — Périmètre : 46 produits, aucune exclusion

**Date** : 2026-08-04
**Statut** : arrêtée
**Décision** : les 46 libellés de service sont conservés. Aucun produit n'est
exclu du périmètre, aucun n'est regroupé dans un agrégat « Autres ». Le paramètre
qui varie d'un produit à l'autre n'est pas l'appartenance au périmètre, mais la
maille temporelle à laquelle il porte de l'information.
**Motif** : le seuil de 300 lignes mesure une présence dans les données, pas une
capacité à porter du signal. Le produit le plus faible du périmètre initial
totalise 300 transactions sur 573 jours ; à la maille journalière sa moyenne
remonte à 0,52 et il redevient modélisable. Écarter un produit parce qu'il est
creux à 15 minutes revient à confondre une limite de la maille avec une limite du
produit.
**Preuve** : tableau de sparsité de la session 4a, `data/processed/diagnostic_produits.csv`,
`reports/synthese_4a.md`.
**Remplace** : D-050
**Impacte** : étapes 1, 4, 5, 6, 8, 10, 11

## D-002 — Trois mailles de modélisation

**Date** : 2026-08-04
**Statut** : arrêtée
**Décision** : chaque produit est modélisé à une maille unique — `15min`, `heure`
ou `jour` — choisie selon sa densité. Treize produits denses à 15 minutes, cinq
intermédiaires à l'heure, vingt-huit creux au jour. L'horizon reste t+1, mais
« +1 » se compte dans l'unité de la maille du produit.
**Motif** : la maille est le paramètre central du projet. À 15 minutes, un modèle
qui prédit zéro partout obtient un score excellent et une valeur nulle sur les
produits creux. Élargir la maille conserve les 46 produits là où réduire le
périmètre en éliminait 25.
**Preuve** : `data/processed/decision_produits.csv` (critère chiffré par produit),
`reports/synthese_eda.md` décision 1.
**Remplace** : D-051
**Impacte** : étapes 1, 5, 6, 8, 10, 11

## D-003 — Restitution égale à la maille de modélisation

**Date** : 2026-08-05
**Statut** : arrêtée
**Décision** : la maille de restitution est égale à la maille de modélisation.
Trois mailles (`15min`, `heure`, `jour`), aucune désagrégation. La couche de
restitution à deux mailles est abandonnée.

**Exception unique** : le produit batch `Virement reçu`, modélisé au jour et placé
sur le créneau 17 (04h00) par règle déterministe. Ce n'est pas une désagrégation —
le placement est exact et connu, non inféré d'un profil.

**Motif** — trois arguments, du plus faible au plus fort :

1. *Fiabilité inégale du profil.* La désagrégation multiplie une prédiction
   journalière par une part horaire estimée sur l'historique. Sur un produit à
   300 transactions, l'heure de pic est estimée sur ~36 observations (erreur
   relative ~16 %), mais les heures creuses sur une ou deux (erreur ~80 %). Le
   profil n'est pas du bruit, mais il est solide seulement là où il y a du volume.
2. *Absence d'usage.* Désagrégée, une prévision journalière de 0,52 transaction
   donne 0,062 à l'heure de pic. Un opérationnel ne peut ni détecter d'anomalie —
   l'écart entre 0 et 0,06 n'est jamais significatif — ni agir. Sur une application
   mobile, il n'y a pas non plus de dimensionnement d'équipe à faire. « Ce produit
   devrait voir environ une opération demain » est exploitable ; « 0,062 transaction
   entre 15h et 16h » ne l'est pas.
3. *Risque de lecture erronée — argument décisif.* Vingt-quatre valeurs affichées
   finiront par être lues comme vingt-quatre prévisions indépendantes, alors qu'il
   n'y en a qu'une, étalée. Et quiconque calculerait un MAE horaire sur ces produits
   mesurerait la qualité d'une clé de répartition fixe, pas celle d'une prédiction —
   avec un excellent score et aucun sens. Le format grossier protège de cette
   confusion.

**Réversibilité** : la fonction de désagrégation reste dans le code pour le batch.
L'étendre aux produits creux, si le métier le demande, ne coûte qu'une clé de
répartition et un paramètre de configuration. Aucune porte n'est fermée.

**Ce qui ferait rouvrir la décision** :
- le métier décrit un usage intra-journalier concret pour ces produits ;
- la famille creuse s'avère hétérogène, certains produits ayant assez de volume
  pour un profil correctement estimé (à vérifier sur
  `data/processed/diagnostic_produits.csv`).

**Preuve** : tableau de sparsité de la session 4a, `data/processed/diagnostic_produits.csv`.
**Remplace** : D-052
**Impacte** : étapes 5, 8, 11

## D-004 — Un modèle global par maille, le produit en variable catégorielle

**Date** : 2026-08-04
**Statut** : arrêtée
**Décision** : un modèle global par maille, entraîné sur les 46 produits — y
compris ceux qu'il ne sert pas — avec le produit en variable catégorielle native,
**sans encodage one-hot**. Deux voies sont explicitement écartées : sommer quatre
prédictions à 15 minutes pour obtenir une prévision horaire, et empiler les panels
de plusieurs mailles dans un modèle unique avec la maille en variable.
**Motif** : sommer quatre prédictions quasi nulles produit une prédiction horaire
quasi nulle — changer de maille n'a d'intérêt que si cela change la cible apprise.
Empiler les mailles mélangerait des cibles sans unité ni distribution communes, où
un décalage de 1 ne désigne pas la même durée. À l'inverse, l'approche globale
laisse les produits denses enseigner la forme (profil intra-journalier, effet jour
de semaine, effets calendaires) aux produits creux, qui n'ont plus qu'à apprendre
leur niveau.
**Preuve** : `docs/note_synthese_mywafacash.docx` §7.2, `docs/note_cadrage_revisee.docx` §4.3.
**Impacte** : étapes 5, 8

## D-005 — `Virement reçu` : volume journalier et placement déterministe

**Date** : 2026-08-04
**Statut** : arrêtée
**Décision** : `Virement reçu` reste dans le périmètre. Son **volume journalier**
est modélisé ; son placement sur le créneau du lot (créneau 17, 04h00) se fait par
règle déterministe. Il n'est ni exclu, ni prédit à 15 minutes.
**Motif** : le produit pèse 24,4 % du volume total sur 0,72 % des créneaux, avec
jusqu'à 108 155 transactions en un seul créneau de 15 minutes. Son horodatage ne
reflète pas une demande client mais le passage d'un travail programmé — le prédire
à 15 minutes reviendrait à prédire une configuration d'exploitation informatique.
En revanche le volume du lot est du signal métier authentique : ce sont de vrais
virements, émis par de vrais clients. Seule l'information temporelle a été détruite
par le mode de journalisation. L'exclure reviendrait à jeter un quart du volume.
**Preuve** : `reports/synthese_4a.md` (0,72 % de créneaux non nuls, même créneau
dans 56,8 % des journées), `reports/synthese_eda.md` décision 2.
**Remplace** : D-053
**Impacte** : étapes 5, 6, 8, 11

---

# Données et traitements

## D-006 — Règle de comptage : une ligne vaut une transaction

**Date** : 2026-08-03
**Statut** : arrêtée
**Décision** : chaque ligne du fichier source vaut une transaction. Les jambes
émission et réception d'un même transfert comptent comme **deux produits
distincts**, sans déduplication.
**Motif** : règle arrêtée avec l'encadrant. Elle explique que six des 46 produits
ne portent l'information que de trois services, ce dont découle D-018.
**Preuve** : `docs/cahier_des_charges.docx` §4.1.
**Impacte** : étapes 3, 5, 8, 10

## D-007 — Contrat de données `0` / `NaN` et les deux ordres imposés

**Date** : 2026-08-04
**Statut** : arrêtée
**Décision** : `0` signifie une **absence réelle d'activité** — le créneau existe,
aucune transaction ne s'y est produite. `pd.NA` signifie une **valeur inconnue** —
le créneau est couvert par une anomalie technique déclarée. La cible est stockée en
`Int32` nullable pour que la distinction survive au stockage.

Deux ordres en découlent, tous deux verrouillés par des tests :

1. **la complétion de la grille précède le masque d'anomalie** — les créneaux à
   masquer sont précisément ceux qui n'existent pas dans les données brutes, une
   panne ne produisant aucune ligne journalisée ;
2. **le masque d'anomalie précède le calcul des décalages** — un incident masqué
   après coup aurait déjà propagé de faux zéros dans toutes les variables dérivées.

Corollaire à la ré-agrégation : si une période agrégée contient au moins un créneau
inconnu, **la période agrégée est inconnue**. Sommer en ignorant le manquant
produirait un total faussement bas.

**Motif** : confondre les deux valeurs revient à enseigner au modèle qu'une panne
est une période de calme — ce que les fenêtres glissantes propageraient ensuite sur
plusieurs jours.
**Preuve** : `src/data/reaggregation.py`, `src/features/build_features.py`,
tests de `tests/test_features.py` et `tests/test_data_aggregation.py`.
**Impacte** : étapes 3, 5, 6, 8, 10

## D-008 — Changement d'heure : les 16 créneaux, jamais les journées

**Date** : 2026-08-04
**Statut** : arrêtée
**Décision** : `MN_date_op` est de l'heure locale murale, conservée telle quelle.
Aucune conversion de fuseau n'est appliquée. Seuls les **16 créneaux** concernés
par les quatre bascules d'heure légale liées au Ramadan (créneaux 9 à 12 des quatre
dates) passent en valeur inconnue — jamais les journées entières.
**Motif** : le Maroc est à GMT+1 sauf pendant le Ramadan, où il repasse à GMT+0,
d'où quatre transitions sur la période. Preuve empirique que l'horodatage est bien
local : l'heure 02h est entièrement vide les 2025-04-06 et 2026-03-22, et sur ces
deux jours seulement parmi 573. Masquer les journées entières détruirait 4 journées
de signal calendaire pour neutraliser 16 créneaux.
**Preuve** : `reports/changement_heure.md`, `reports/comptage_date_heure.csv`.
**Impacte** : étapes 3, 4, 5

## D-009 — Le montant est hors périmètre

**Date** : 2026-08-03
**Statut** : arrêtée
**Décision** : `MN_montant_source_M` n'est pas exploité dans la phase actuelle. La
cible est un comptage. L'intégration ultérieure est prévue par un paramètre dédié
de l'agrégateur.
**Motif** : décision du cahier des charges. Son intégration devra tenir compte du
changement de convention d'octobre 2025 — sortie des frais du montant de la jambe
émission — qui rend les montants non comparables de part et d'autre de cette date.
**Preuve** : `docs/cahier_des_charges.docx` §4.3.
**Impacte** : étapes 3, 5

## D-010 — Le Parquet fait foi, le CSV est une commodité

**Date** : 2026-08-05
**Statut** : arrêtée
**Décision** : les jeux de données intermédiaires et les jeux de variables sont
stockés en **Parquet**, format de référence. Une copie CSV est produite en regard
de chaque Parquet, arrondie à 4 décimales, non versionnée, à usage de lecture
seulement.
**Motif** : relue depuis un CSV, `nb_transactions` revient en `float64` : le `0`
(absence réelle) et le `pd.NA` (valeur inconnue) deviennent `0.0` et `NaN`, deux
flottants indiscernables. **La distinction de D-007 — sur laquelle repose toute la
chaîne — est perdue.** L'arrondi n'est pas cosmétique : sans lui, un `float32`
s'écrit sur 15 chiffres significatifs et le fichier 15 minutes dépasse le gigaoctet.
**Preuve** : `notebooks/05_feature_engineering.ipynb` (aller-retour contrôlé),
`reports/synthese_features.md` §4bis.
**Impacte** : étapes 3, 5, 6, 8

## D-011 — Créneaux nocturnes non masqués lors des incidents

**Date** : 2026-08-05
**Statut** : arrêtée
**Décision** : les fusions d'incidents par-dessus minuit sont documentées dans les
motifs, mais les créneaux nocturnes ne sont pas masqués.
**Motif** : un masque protège d'un apprentissage de fausse baisse de demande. Là où
l'activité attendue est nulle, un zéro observé pendant une panne reste la valeur
correcte. Le masquer convertirait une observation valide en valeur inconnue sans
rien protéger.
**Preuve** : `config/config.yaml`, bloc `anomalies.periodes_suspectes` (40 entrées,
0,42 % du panel).
**Impacte** : étapes 5, 8, 10

## D-012 — Cycle de vie : troncature aux bornes, cinq exemptions

**Date** : 2026-08-05
**Statut** : arrêtée
**Décision** : les périodes antérieures à la naissance et postérieures à
l'extinction d'un produit sont **supprimées** des lignes d'entraînement. Elles ne
sont jamais comblées par zéro. Les cinq produits à régime tarifaire de D-013 en
sont **exemptés**.
**Motif** : un zéro placé avant l'existence du produit enseignerait une absence de
demande qui n'a jamais eu lieu. Mais un effondrement dû au retour des frais n'est
pas une extinction : le produit reste en service à bas niveau, et le tronquer
détruirait précisément l'information que D-013 cherche à modéliser.
**Preuve** : `src/features/build_features.py` (`_bornes_cycle_de_vie`),
`reports/synthese_features.md` §3.
**Impacte** : étapes 5, 6, 8

## D-013 — Produits à régime tarifaire

**Date** : 2026-08-05
**Statut** : provisoire
**Décision** : `Micro Paiement - Paiement commerçant` (Émission et Réception),
`Paiement Commerçant` (emission et réception) et `Paiement Télecom` ne sont ni
naissants ni éteints. Leur niveau est piloté par une variable tarifaire exogène.
Traitement : indicateur `regime_tarifaire` et variable continue
`jours_depuis_bascule`. **Ni masque, ni troncature de cycle de vie.**

**Motif** : information obtenue de l'encadrant — l'entreprise supprime
périodiquement les frais de ces produits, ce qui déclenche une forte consommation ;
au retour des frais, l'activité retombe. Ce qui ressemblait à une extinction est un
cycle commercial. Aucune quantité de décalages ne peut l'expliquer, l'information
n'étant pas dans l'historique des transactions.

**Détail** : la bascule est une **rampe, pas une marche** — les volumes mensuels de
Micro Paiement (2025-10 : 3 156 ; 2025-11 : 333 ; 2025-12 : 9) montrent une
propagation étalée côté clients. C'est ce qui justifie une variable continue
plutôt qu'un simple indicateur binaire.

**Dates de bascule retenues, inférées et non fournies** : Micro Paiement
2025-10-26, Paiement Commerçant 2025-11-16, Paiement Télecom 2025-09-23.

**Preuve** : `data/referentiel/tarification.csv`, `data/referentiel/README.md`,
`src/features/calendar_features.py`.
**Statut provisoire** : en attente du référentiel tarifaire métier — voir D-031.
**Impacte** : étapes 5, 6, 8

## D-014 — Date de bascule tarifaire de Micro Paiement : 2025-10-26

**Date** : 2026-08-05
**Statut** : arrêtée
**Décision** : 2025-10-26.
**Motif** : la méthode par fenêtre glissante de 28 jours (qui donnait 2025-11-30)
retarde structurellement la détection de plusieurs semaines. C'est un artefact de
mesure, pas une seconde vérité. La rupture de médiane (107,5 → 1,0) est plus proche
de l'événement réel. Cette date sert de **frontière au régime tarifaire**, et
**non** de date de troncature au titre du 5.8a.
**Preuve** : `reports/synthese_4b.md` (rupture détectée au 2025-10-26, rapport ×0,01),
`data/referentiel/tarification.csv`.
**Impacte** : étapes 5, 8

## D-015 — Maille de `Paiement Commerçant` : reste `jour`

**Date** : 2026-08-05
**Statut** : arrêtée
**Décision** : reste `jour`. Le recalcul sur fenêtre active (10,80 % de créneaux
non nuls contre 6,07 % sur l'historique complet) n'est pas appliqué.
**Motif** : cette densité provient du régime tarifaire promotionnel, terminé. Ce
n'est pas le régime qui s'appliquera pendant la période de test, où la densité
récente est de 0,09 %. Choisir la maille sur une densité révolue reviendrait à
calibrer le modèle sur un régime qui ne reviendra pas de lui-même.
**Preuve** : `data/processed/decision_produits.csv`, `config/config.yaml`
(`maille_prevision.par_produit`).
**Impacte** : étapes 5, 6, 8

## D-016 — Aucune fusion de libellés renommés

**Date** : 2026-08-04
**Statut** : arrêtée
**Décision** : aucun couple de libellés n'est fusionné. Les demi-historiques
identifiés restent des produits distincts.
**Motif** : cinq paires candidates (produit éteint × produit naissant) ont été
évaluées en 4b ; **aucune** ne tombe dans la tolérance de continuité. Un renommage
non détecté serait grave — un même service scindé en deux demi-historiques est
inexploitable — mais fusionner deux produits différents le serait tout autant.
**Preuve** : `reports/synthese_4b.md` (5 paires évaluées, 0 retenue).
**Impacte** : étapes 4, 5, 8

---

# Variables (étape 5)

## D-017 — Décalages et fenêtres, un jeu par maille

**Date** : 2026-08-05
**Statut** : arrêtée
**Décision** : décalages `15min` [1, 2, 3, 4, 96, 672, 1344], `heure` [1, 24, 168],
`jour` [1, 7, 14]. Fenêtres glissantes `15min` [4, 24, 96, 672], `heure`
[3, 12, 24, 168], `jour` [7, 14]. Toute fenêtre est calculée sur du **passé
strict** — décalage avant agrégation — et tout décalage est calculé **par produit**
(`groupby` avant `shift`).
**Motif** : un décalage se compte en périodes, pas en durée : 96 signifie la veille
au même créneau à 15 minutes, mais quatre jours en arrière à l'heure. D'où une
liste par maille. Les valeurs viennent de l'ACF/PACF de la session 4b, pas d'une
convention. Une fenêtre incluant l'instant présent est la fuite la plus fréquente
sur ce type de projet ; elle est couverte par test.
**Preuve** : `data/processed/decalages_4b.csv`, `config/config.yaml`
(`features.lags_slots`, `features.rolling_windows`), trois tests anti-fuite de
`tests/test_features.py`.
**Impacte** : étapes 5, 6, 8

## D-018 — Aucune variable croisée entre produits

**Date** : 2026-08-04
**Statut** : arrêtée
**Décision** : aucune variable croisée inter-produits n'est construite. En
particulier, **interdiction stricte d'utiliser une jambe d'émission comme variable
explicative de sa jambe de réception**, et réciproquement.
**Motif** : les cinq paires de jambes corrèlent à **1,000000**, avec 55 007 des
55 008 créneaux strictement identiques et un écart absolu maximal de 2 sur
`mobile to mobile`. Elles sont **simultanées et non décalées** : les croiser serait
une fuite pure. La session 4b n'a conclu à l'intérêt d'aucune autre variable
croisée.
**Preuve** : `reports/synthese_4b.md`, `notebooks/05_feature_engineering.ipynb`
(vérification rejouée), `reports/synthese_features.md` §6.
**Impacte** : étapes 5, 8, 10

## D-019 — Variables calendaires par intensité mesurée

**Date** : 2026-08-05
**Statut** : provisoire
**Décision** : architecture hybride — variables **individuelles** pour le Ramadan
(`est_ramadan`, `jour_de_ramadan`, `part_de_ramadan`, `derniere_semaine_ramadan`)
et les deux Aïds (indicateur + distance signée sur ±7 jours) ; **classes
d'intensité mesurée** pour les autres événements (`ferie_effet_fort`,
`_modere`, `_nul`) ; **génériques** pour veille, lendemain et veille de pont.
**Aucune variable « jour férié » unique n'est construite.**
**Motif** : sur 573 jours chaque fête n'apparaît que deux fois — seize variables
individuelles seraient seize occasions de surapprendre. Mais trois classes décidées
*a priori* supposeraient que les événements d'une même classe se comportent pareil.
Les classes sont donc **mesurées**, pas typologiques : le rapport entre l'Aïd
al-Adha (ratio 0,243) et le Manifeste de l'Indépendance (1,053) est de **4**, et
une variable unique mélangerait ce facteur. MyWafacash est une application mobile :
un férié n'empêche personne de transacter, l'effet est comportemental et non un
effet de fermeture — rien n'impose donc que tous les fériés se ressemblent.
**Preuve** : `data/referentiel/classes_evenements.csv` (16 événements, ratios
mesurés), `reports/synthese_eda.md` décision 4.
**Statut provisoire** : les seuils `effet_fort ≤ 0,50 < effet_modere ≤ 0,85 <
effet_nul` séparent proprement les données observées (5 / 4 / 7 événements) mais
restent un choix — voir D-038.
**Impacte** : étapes 5, 8

## D-020 — Les deux formes des variables temporelles, arbitrage remis à 8.4

**Date** : 2026-08-05
**Statut** : provisoire
**Décision** : les variables cycliques sont produites **sous les deux formes** —
entier brut et couple sinus/cosinus. Aucune des deux n'est choisie à l'étape 5.
**Motif** : l'encodage cyclique est indispensable aux modèles linéaires et aux
réseaux — le créneau 96 et le créneau 1 doivent être voisins — mais n'apporte
presque rien aux arbres, qui découpent très bien une variable ordinale. Trancher
maintenant, sans mesure, serait arbitraire.
**Preuve** : `src/features/temporal_features.py`,
`notebooks/05_feature_engineering.ipynb` (distance 0,065 entre créneaux 1 et 96
contre 2,00 entre créneaux opposés).
**Statut provisoire** : l'arbitrage se fera par l'analyse d'importance de
l'étape 8.4.
**Impacte** : étapes 5, 8

## D-021 — La variable de position relative au ftour est écartée

**Date** : 2026-08-04
**Statut** : arrêtée
**Décision** : aucune variable « heures avant / après le ftour » n'est construite,
malgré la prescription du 5.4 étendu de la note de cadrage.
**Motif** : le test a été mené. Le ftour ne dérive que de **21 minutes sur tout le
mois** de Ramadan, soit 1 à 2 créneaux de 15 minutes. À cette granularité, aligner
sur le ftour revient presque exactement à aligner sur l'heure de la journée — ce
que le modèle sait déjà faire avec `creneau`. La raison n'est pas que le
comportement ignore le ftour : c'est le contraire, mais l'information est déjà
portée.
**Preuve** : `reports/synthese_eda.md` §4.5, sous-étape 4.7.
**Remplace** : D-054
**Impacte** : étape 5

---

# Modélisation et évaluation

## D-022 — Objectif `poisson` en référence, Tweedie comparé à l'étape 8

**Date** : 2026-08-05
**Statut** : arrêtée
**Décision** : `poisson` est l'objectif de référence. Tweedie est **comparé
systématiquement** à l'étape 8, son paramètre de variance se calibrant entre 1,0 et
1,9 — Poisson en étant le cas limite. L'arbitrage se fonde sur les **résidus**.
**Motif** : le ratio variance/moyenne mesuré en 4a est partout très supérieur à 1
(médiane 2,7, maximum 261), ce qui semblait condamner Poisson. Mais ce ratio est
**inconditionnel** : une part de la dispersion vient de la structure (jour/nuit,
semaine/week-end) et non d'un excès de variance conditionnelle. Basculer sur
Tweedie dès maintenant reviendrait à décider sur une mesure qui ne répond pas à la
question posée.
**Preuve** : `reports/synthese_eda.md` décision 3, `config/config.yaml`
(`modelisation.objectif`).
**Remplace** : D-055
**Impacte** : étapes 6, 8

## D-023 — Découpage entraînement / test au 2026-05-18

**Date** : 2026-08-05
**Statut** : arrêtée
**Décision** : découpage strictement temporel au **2026-05-18**, sans mélange.
**Motif** : le critère décisif est la couverture calendaire du jeu de test. Le
2026-05-18 a été retenu contre le 2026-05-01 proposé en 4c.
**Preuve** : `config/config.yaml` (`modelisation.split_train_test_date`),
`reports/synthese_features.md` §5.
**Remplace** : D-056
**Impacte** : étapes 5, 6, 8, 10

## D-024 — Métrique : MASE par défaut, bascule conditionnelle sur la déviance

**Date** : 2026-08-05
**Statut** : arrêtée
**Décision** : **MASE** en métrique principale, dénominateur calculé sur la période
d'entraînement. **Bascule sur la déviance de Poisson** là où le dénominateur du
MASE dégénère. **La condition se teste produit par produit ; elle ne s'approxime
jamais par la maille.** Secondaires : MAE, biais signé, RMSSE, déviance de Poisson.
MAPE et SMAPE sont écartées.
**Motif** : sur neuf produits de la maille jour, tous au-delà de 95 % de zéros, le
dénominateur du MASE s'effondre — 0,0036 pour le plus extrême — et la métrique
diverge. Mais dix-neuf autres produits journaliers le conservent sans difficulté :
basculer toute la maille reviendrait à changer de métrique pour des produits qui
n'en ont pas besoin, et à rendre leurs chiffres incomparables à ceux des autres
mailles. Le tableau signale explicitement quels produits ont basculé.
**Preuve** : `reports/synthese_eda.md` décision 7,
`data/processed/decision_produits.csv` (colonnes `denominateur_mase`,
`statut_mase`), `config/config.yaml` (`metriques`).
**Remplace** : D-057
**Impacte** : étapes 6, 8, 10

## D-025 — Cinq références d'évaluation

**Date** : 2026-08-05
**Statut** : arrêtée
**Décision** : cinq références, calculées **à la maille propre de chaque produit** :

| Référence | Ce qu'elle teste |
|---|---|
| Prédicteur zéro | Vacuité : si le modèle ne le bat pas, la série ne porte aucun signal |
| Persistance | La barre la plus difficile à t+1 sur les produits denses |
| Naïf saisonnier | Barre technique ; sert de dénominateur au MASE |
| **Moyenne mobile 4 semaines** | **Barre métier** : c'est l'outil utilisé aujourd'hui |
| Lissage exponentiel simple | Diagnostic sur les produits à régime tarifaire |

**Motif** : la quatrième est la seule qui décide si le projet a une raison d'être —
un modèle qui ne la bat pas n'a aucune justification opérationnelle, quelle que
soit la qualité apparente de ses métriques. L'ajout de la persistance est délibéré :
à t+1, l'autocorrélation immédiate est considérable, et battre la moyenne mobile
sans battre la persistance ne démontre rien. La cinquième est un révélateur : si
elle bat le modèle global sur les produits à frais, c'est que l'indicateur de
régime de D-013 n'a pas joué son rôle — un diagnostic que ni le naïf saisonnier ni
la moyenne mobile ne révèlent, puisqu'ils encaissent la rupture de la même façon.
**Preuve** : `docs/note_synthese_mywafacash.docx` §8.1,
`config/config.yaml` (`metriques.baseline_de_reference`).
**Impacte** : étapes 6, 8, 10

## D-026 — Restitution des résultats en blocs

**Date** : 2026-08-05
**Statut** : arrêtée
**Décision** : jamais un chiffre unique. Quatre blocs, chacun décliné par maille
avec ses propres références : produits porteurs de signal actifs en test (**le
chiffre de tête**), produits sans signal (avec la raison chiffrée), produits éteints
en test (ligne dédiée, score trivial signalé), ensemble (fourni pour transparence,
jamais mis en avant).
**Motif** : sur 46 produits, 21 sont porteurs de signal. Les autres restent dans
l'entraînement — ils ne coûtent rien et bénéficient de la forme apprise ailleurs —
mais un produit sans activité en test est prédit parfaitement par n'importe quel
modèle et gonflerait les métriques globales. Il est **marqué** (`actif_en_test`),
ni exclu silencieusement, ni mélangé au chiffre de tête.
**Preuve** : `docs/note_synthese_mywafacash.docx` §8.3,
`reports/synthese_features.md` §5.
**Impacte** : étapes 6, 8, 10, 13

## D-027 — Créneaux masqués exclus du calcul d'erreur, part rapportée

**Date** : 2026-08-05
**Statut** : arrêtée
**Décision** : les créneaux marqués suspects (0,42 % du panel) sont exclus du
calcul d'erreur, et **la part exclue est rapportée systématiquement**.
**Motif** : un masque trop large embellirait mécaniquement les scores en retirant
du dénominateur les périodes difficiles. Publier la part exclue est ce qui rend le
masque contrôlable par un lecteur extérieur.
**Preuve** : `docs/note_synthese_mywafacash.docx` §8.4.
**Impacte** : étapes 6, 8, 10

## D-028 — Les métriques de deux mailles ne se comparent jamais

**Date** : 2026-08-05
**Statut** : arrêtée
**Décision** : chaque maille dispose de ses références et de son tableau de
résultats. Le **seul chiffre transversal légitime** est le gain relatif sur la
moyenne mobile 4 semaines.
**Motif** : un MAE horaire est mécaniquement plus grand qu'un MAE à 15 minutes —
les comparer mesurerait la maille, pas le modèle. Le gain relatif est sans
dimension, donc comparable.
**Preuve** : `docs/note_synthese_mywafacash.docx` §8, `docs/note_cadrage_revisee.docx` §5.6.
**Impacte** : étapes 6, 8, 10, 13

## D-029 — Validation strictement temporelle ; les chiffres publiés viennent du backtesting

**Date** : 2026-08-05
**Statut** : arrêtée
**Décision** : la validation est **strictement temporelle, jamais aléatoire**. Le
découpage simple de D-023 ne sert qu'au développement ; **les chiffres publiés
proviennent du backtesting glissant de l'étape 10**.
**Motif** : un découpage unique est toujours optimiste — il ne mesure qu'une seule
fenêtre, et rien ne garantit qu'elle soit représentative.
**Preuve** : `docs/cahier_des_charges.docx` §5.4, `docs/note_synthese_mywafacash.docx` §8.4.
**Impacte** : étapes 8, 10, 13

## D-039 — Validation à origine glissante : 4 plis de 56 jours, fenêtre extensible

**Date** : 2026-08-06
**Statut** : arrêtée
**Décision** : quatre plis de 56 jours, contigus, ancrés sur la fin de la période
de développement (2025-01-01 → 2026-05-17). Stratégie `fenetre_extensible` :
l'entraînement s'allonge à chaque pli. **Aucun intervalle** entre entraînement et
validation. La variante `fenetre_glissante` (longueur fixe) est implémentée
derrière un paramètre, à comparer à l'étape 8.
**Motif** : la fenêtre extensible reproduit la production, où l'historique
s'accumule. 56 jours valent huit cycles hebdomadaires complets — assez pour que
l'effet jour de semaine soit représenté huit fois dans chaque pli. L'intervalle
serait inutile : l'horizon étant t+1, la période qui précède celle qu'on prédit
est légitimement connue.
**Détail** : les fenêtres de validation sont définies par des **dates**, donc
rigoureusement identiques aux trois mailles. Seule la date de début
d'entraînement varie, chaque maille démarrant à sa première date disponible.
**Preuve** : `config/config.yaml` (`decoupage.validation`),
`src/models/data_preparation.py`, `reports/baselines_6a.md`.
**Impacte** : étapes 6, 8, 10

## D-040 — Le jeu de test est scellé derrière un garde-fou explicite

**Date** : 2026-08-06
**Statut** : arrêtée
**Décision** : `charger_test()` refuse de retourner le jeu de test sans
`je_confirme_evaluation_finale=True` **et** un motif non vide. Chaque ouverture
est journalisée en `WARNING`.
**Motif** : régler des hyperparamètres en observant le test produirait un chiffre
publié optimiste **sans qu'aucune métrique ne le signale**. Contrairement à une
fuite de variable, cette erreur ne laisse aucune trace mesurable — elle
n'apparaît qu'à la mise en production. Le motif obligatoire permet à un relecteur
de vérifier a posteriori combien de fois le test a été ouvert, et pourquoi.
**Preuve** : `src/models/data_preparation.py`, `tests/test_evaluation.py`
(classe `TestTestScelle`).
**Impacte** : étapes 6, 8, 10, 13

## D-041 — Les décalages saisonniers s'alignent par horodatage, jamais par position

**Date** : 2026-08-06
**Statut** : arrêtée
**Décision** : toute baseline saisonnière et le dénominateur du MASE sont
calculés par **jointure sur `(produit, horodatage)`**, jamais par `shift`
positionnel. Le module de métriques ne calcule plus aucun décalage lui-même : le
naïf saisonnier aligné lui est fourni, et il lève une erreur s'il est absent.
**Motif** : le jeu de variables de l'étape 5 **n'est pas une grille complète**.
La troncature de montée en charge retire toute ligne dont le décalage le plus
long tombe sur un créneau masqué, ce qui perce **5 418 trous** à la maille 15
minutes. Un `shift(672)` sur un index troué ne désigne plus le même créneau sept
jours plus tôt : il glisse, silencieusement. Avant correction, le naïf saisonnier
ressortait moins bon que le prédicteur zéro sur `mobile to mobile` (MAE 11,16
contre 10,10 après correction) — un artefact de mesure présenté comme un
résultat.
**Preuve** : `src/models/baseline.py` (`decalage_temporel`),
`tests/test_evaluation.py` (classe `TestGrilleTrouee`, avec sa contre-épreuve).
**Lié à** : D-045
**Impacte** : étapes 6, 8, 10

## D-042 — L'alpha du lissage exponentiel s'ajuste au RMSE, pas au MAE

**Date** : 2026-08-06
**Statut** : arrêtée
**Décision** : le paramètre de lissage est choisi sur la **seule fenêtre
d'entraînement de chaque pli**, par minimisation du **RMSE**.
**Motif** : le MAE est minimisé par la médiane conditionnelle, nulle dès que
l'intensité passe sous environ 0,7. L'ajuster sur des produits creux pousserait
le lissage vers zéro partout — exactement le comportement que le projet cherche à
éviter. Le RMSE vise la moyenne conditionnelle, cohérente avec l'objectif de
comptage. Ajuster sur la période évaluée aurait par ailleurs faussé la barre vers
le haut.
**Preuve** : `config/config.yaml` (`baselines.lissage_exponentiel`),
`src/models/baseline.py` (`ajuster_alpha`).
**Impacte** : étapes 6, 8

## D-043 — Occurrence masquée de la moyenne mobile : moyenne sur les disponibles

**Date** : 2026-08-06
**Statut** : arrêtée
**Décision** : lorsque l'une des quatre occurrences hebdomadaires de la moyenne
mobile est inconnue, la moyenne porte sur les occurrences **disponibles**. La
prévision n'est indéfinie que si les quatre manquent.
**Motif** : l'alternative — rendre la prévision indéfinie dès qu'une occurrence
manque — retirerait ces points du calcul d'erreur et **avantagerait
artificiellement la référence métier** sur les périodes suivant un incident.
Cette règle change les chiffres publiés : elle est donc paramétrée
(`baselines.regle_occurrence_masquee`) et journalisée dans chaque run MLflow.
**Preuve** : `src/models/baseline.py`, `reports/baselines_6a.md`.
**Impacte** : étapes 6, 8, 10

## D-044 — Seuil d'instabilité du dénominateur du MASE : 0,10

**Date** : 2026-08-06
**Statut** : provisoire
**Décision** : en deçà de 0,10, le dénominateur du MASE est déclaré instable et
la déviance de Poisson prend le relais. Neuf produits sur 46 basculent.
**Motif** : une erreur de baseline aussi faible rend le rapport hypersensible.
Sur le produit le plus extrême le dénominateur vaut 0,0036 : une erreur absolue
d'une seule transaction donnerait un MASE de 279.
**Statut provisoire** : le seuil sépare proprement les données observées (37
exploitables / 9 instables) mais reste un choix, au même titre que les seuils
calendaires de D-019.
**Preuve** : `config/config.yaml` (`metriques.seuil_denominateur_instable`),
`data/processed/decision_produits.csv`.
**Impacte** : étapes 6, 8, 10, 13

## D-047 — Les résultats d'évaluation sont persistés en format structuré

**Date** : 2026-08-07
**Statut** : arrêtée
**Décision** : `run_baselines.py` écrit deux Parquet en plus du rapport markdown :
`resultats_baselines.parquet` (une ligne par produit × maille × baseline × pli) et
`predictions_baselines.parquet` (format long, une ligne par ligne de validation ×
baseline, avec `prevu`, `reel` et le contexte calendaire).
**Motif** : `reports/baselines_6a.md` n'est pas lisible par un programme. Sans
ces fichiers, le notebook de lecture devrait recalculer les métriques — et
divergerait silencieusement du module le jour où celui-ci évoluerait. Les
prévisions serviront aussi à l'étape 6b pour superposer le modèle aux baselines
**sur exactement les mêmes lignes**, condition d'une comparaison honnête.
**Détail** : `creneau`, `jour_semaine`, `est_ferie` et `est_ramadan` sont
embarqués dans le fichier de prévisions plutôt que rejoints. La dénormalisation
est assumée : elle évite au notebook toute jointure de 5,3 millions de lignes,
donc toute erreur d'alignement silencieuse. `creneau` est vide à la maille jour —
la notion n'y existe pas (D-003).
**Preuve** : `src/models/run_baselines.py` (`sauvegarder_artefacts`),
`tests/test_lecture_baselines.py` (contrat des colonnes),
`notebooks/06a_baselines.ipynb`.
**Impacte** : étapes 6, 8, 10

## D-048 — Les colonnes de baseline sont exclues des variables explicatives

**Date** : 2026-08-07
**Statut** : arrêtée
**Décision** : toute colonne préfixée `pred_` est exclue des variables du modèle,
par `modele_lgbm.prefixes_exclus`.
**Motif** : le naïf saisonnier est calculé dans la même passe que
l'entraînement, parce qu'il fournit le dénominateur du MASE. Les quatre colonnes
de baseline se retrouvaient donc parmi les explicatives. **Ce ne sont pas des
fuites temporelles** — toutes sont en passé strict — mais elles n'existent pas
dans le jeu de variables de l'étape 5, et **un modèle qui reçoit la moyenne
mobile en entrée ne peut plus lui être comparé honnêtement**. Mesuré :
`pred_moyenne_mobile_4s` captait à elle seule **41 % du gain** à la maille
15 minutes, rendant l'analyse d'importance illisible.
**Preuve** : `src/models/lightgbm_model.py` (`colonnes_explicatives`),
`tests/test_modele.py` (classe `TestColonnesExplicatives`).
**Impacte** : étapes 6, 7, 8

## D-049 — Un pli non convergé est signalé et écarté des diagnostics

**Date** : 2026-08-07
**Statut** : arrêtée
**Décision** : un pli dont l'arrêt anticipé se déclenche avant
`modele_lgbm.iterations_minimum_convergence` tours est marqué non convergé. Il
reste dans les résultats publiés mais **sort des diagnostics** — résidus et
ventilations.
**Motif** : un modèle figé à une itération prédit une constante. À 15 minutes, le
seul pli concerné portait la variance de Pearson de l'ordre de 1 à plus de
53 000 : la section « diagnostic des résidus » devenait illisible et aurait pu
faire conclure à tort à une surdispersion massive. Le pli est signalé, jamais
effacé — l'écarter des seuls diagnostics ne flatte aucun chiffre publié.
**Preuve** : `src/models/run_model.py` (`plis_non_converges`),
`reports/lightgbm_6b.md` §f.
**Impacte** : étapes 6, 8, 10

## D-058 — L'arrêt anticipé est jugé sur le périmètre d'entraînement

**Date** : 2026-08-10
**Statut** : arrêtée
**Décision** : `filtrer_validation` vaut **`True` par défaut** dans
`lightgbm_model.entrainer`. Le jeu qui pilote l'arrêt anticipé subit désormais le
**même filtre de périmètre** que le jeu d'entraînement.

**Motif** : jusqu'ici `entrainer` filtrait l'entraînement selon le périmètre mais
laissait au jeu de validation **tous** les produits. Le modèle était donc jugé,
pour décider quand s'arrêter, sur des produits qu'il n'avait jamais appris : sa
perte de validation plafonnait tôt et l'arrêt se déclenchait prématurément. Le
symptôme qui a mis sur la piste n'avait aucun sens — à la maille heure,
`tous_sauf_batch` était uniformément pire que `tous_produits` sur cinq produits
servis, alors que retirer deux produits de l'entraînement ne peut pas dégrader le
modèle sur cinq autres.

**Effet mesuré** — même pli, même graine, seul le périmètre du jeu d'arrêt change :

| Maille | Périmètre | Itérations (validation non filtrée → filtrée) | MAE |
|---|---|---|---|
| `15min` | `tous_sauf_batch` | 66 → **1 121** | 3,426 → **2,543** |
| `heure` | `tous_sauf_batch` | 103 → **702** | 1,387 → **0,657** |
| `15min` | `produits_servis` | 111 → **949** | 2,975 → **2,546** |

**26 % d'amélioration sans toucher un seul hyperparamètre.** À titre de
comparaison, l'étude Optuna de l'étape 7 en a rapporté 0,06 % (D-061).

**Effet de bord assumé** : `run_model.py` appelle `entrainer` sans argument et
hérite donc du nouveau défaut. **`reports/lightgbm_6b.md` et
`data/processed/resultats_modele_6b.parquet` ne sont plus reproductibles depuis
le code courant.** C'est accepté : 6b est un état historique dépassé, et D-029
prévoit que les chiffres publiés viendront du backtesting de l'étape 10. Le
paramètre reste accessible à `False` pour rejouer l'ancien comportement.

**Preuve** : `reports/ablation_6c.md` (partie 1, tableau de diagnostic),
`src/models/lightgbm_model.py` (`entrainer`), `tests/test_ablation.py`
(classe `TestFiltrerValidation`, avec sa contre-épreuve).
**Lié à** : D-059, D-061
**Impacte** : étapes 6, 7, 8, 10

## D-059 — Périmètre d'entraînement : `produits_servis` à 15 minutes et à l'heure

**Date** : 2026-08-10
**Statut** : arrêtée
**Décision** : le périmètre d'entraînement devient **`produits_servis`** aux
mailles `15min` et `heure` — seuls les produits que la maille sert effectivement.
Au `jour` il reste `tous_produits`, le batch y étant légitimement servi (D-005).

**Motif** : une fois l'arrêt anticipé rendu équitable (D-058), l'ablation de
périmètre de 6c donne une lecture nette.

| Maille | `tous_sauf_batch` | `produits_servis` | Écart |
|---|---:|---:|---:|
| `15min` | 2,5433 | 2,5462 | **0,1 %** |
| `heure` | 0,6572 | 0,6548 | **0,4 %** |

À 15 minutes les deux variantes sont **indiscernables** : les 25 produits creux
que traîne `tous_sauf_batch` ne sont ni utiles ni nuisibles. À l'heure l'écart est
franc en faveur de `produits_servis` — 5 produits sur 5 au niveau de leur
baseline, contre 1 sur 5 pour `tous_produits`.

**Ce que cela infirme** : le principe « les produits denses enseignent la forme
aux produits creux » (D-004) **ne se vérifie à aucune des deux mailles**. Il ne
pouvait pas valoir à 15 minutes, où le modèle ne sert que des produits déjà
denses. Il aurait dû valoir à l'heure, et il n'y vaut pas non plus. D-004 n'est
pas annulée pour autant — elle porte sur l'architecture (un modèle global, le
produit en catégorielle), qui reste retenue — mais sa justification par le
partage de forme ne tient pas à ces deux mailles.

**Ce que cela ne change pas** : le motif du retrait du batch reste valable, il est
simplement absorbé — `produits_servis` exclut le batch à 15 minutes puisqu'il n'y
est pas servi.

**Preuve** : `reports/ablation_6c.md` (partie 1), `config/config.yaml`
(`modele_lgbm.perimetre_entrainement`), `tests/test_modele.py`
(classe `TestPerimetreEntrainement`).
**Remplace** : D-050 bis
**Lié à** : D-004, D-005, D-058
**Impacte** : étapes 6, 7, 8, 10

## D-060 — Variables relatives : écartées après mesure

**Date** : 2026-08-10
**Statut** : arrêtée
**Décision** : **aucune variable relative de niveau** — ratio du type `lag_1`
divisé par une moyenne glissante — n'est construite. L'absence est un **choix
mesuré**, pas un oubli.

**Motif** : ces variables avaient été proposées comme remède au biais du modèle
journalier, sur l'hypothèse qu'un modèle à base d'arbres ne peut pas extrapoler
au-delà de la plage vue à l'entraînement. **L'hypothèse a été testée et
réfutée.** Si le modèle butait sur son plafond d'apprentissage, la part de lignes
hors d'atteinte devrait croître à mesure que la validation s'éloigne. Elle
**décroît** — de 1,14 % au pli 1 à 0,34 % au pli 4 — quand le biais, lui, croît en
valeur absolue de −291 à −2 836. La signature ne correspond pas.

La vraie cause est ailleurs, et elle est identifiée : `Virement reçu` seul. Sans
lui, le modèle journalier est essentiellement non biaisé.

**Inventaire à l'appui** (maille jour) : aucun ratio explicite ; 6 variables
partagent l'échelle de la cible (`lag_1`, `lag_7`, `lag_14`, `moy_7`, `ect_7`,
`ect_14`) ; les 26 autres sont bornées, toutes calendaires ou temporelles.

**Réversibilité** : la question reste ouverte en soi — une variable sans échelle
résiste mieux à la montée du niveau qu'un seuil absolu. Elle est simplement
**hors sujet pour le problème qui la motivait**. À rouvrir si le besoin
réapparaît, comme étape 5 bis.
**Preuve** : `reports/ablation_6c.md` (partie 2, sections b et d).
**Lié à** : D-017, D-038
**Impacte** : étapes 5, 8

## D-061 — Hyperparamètres Optuna : retenus, conservés, non appliqués

**Date** : 2026-08-10
**Statut** : arrêtée
**Décision** : les hyperparamètres retenus par l'étude Optuna de l'étape 7 sont
conservés dans **`config/hyperparametres_optimises.yaml`**, fichier annexe et
généré. Ils **ne sont pas appliqués** : `modele_lgbm` de `config.yaml` reste la
source des hyperparamètres effectifs.

**Motif** : mesuré contre un témoin à dispositif rigoureusement égal — mêmes
plis, même périmètre, même arrêt anticipé, seuls les hyperparamètres diffèrent —
leur apport est **nul** :

| Maille | Figés 6b | Optimisés | Apport | Durée de l'étude |
|---|---:|---:|---:|---:|
| `15min` | 2,546 | 2,5444 | **+0,06 %** | 29 161,8 s |
| `heure` | 0,655 | 0,6519 | **+0,49 %** | 1 678,9 s |

L'écart-type inter-plis du MAE va de 0,03 à 4,18 selon le produit : le gain est
inférieur de deux à trois ordres de grandeur à la dispersion de la mesure. Les
substituer aux valeurs figées rendrait 6a, 6b et 6c incomparables pour un
bénéfice indétectable.

**Deuxième motif, sur la qualité de l'étude elle-même** : le `MedianPruner` a
élagué 37, 25 et 41 essais sur 50, laissant 13, 25 et 9 essais complets. Le
`TPESampler` n'en modélise que les `COMPLETE` et en exige 10 pour quitter son
amorçage aléatoire — **à la maille `jour` il ne l'a jamais quitté**. La preuve
est directe : les hyperparamètres retenus au `jour` sont identiques au dernier
chiffre à ceux de `15min`, même tirage sélectionné deux fois.

**Conclusion de portée** : sur ce problème, le réglage de LightGBM n'est pas le
levier. Les leviers restants sont le traitement du produit batch, la séparation
des blocs de restitution au jour (D-026), et l'apport des familles de variables,
jamais mesuré à ce jour.

**Règle de production associée** : `optimize_lgbm.py` n'écrit **jamais** dans
`config/config.yaml`. Sa première version le relisait et le réécrivait par
`yaml.dump`, détruisant d'un coup ses 500 lignes de commentaires — celles qui
portent le motif de chaque décision de ce journal. Un fichier généré et un
fichier rédigé ne partagent pas le même support.

**Preuve** : `reports/lightgbm_7_optuna.md` (section a bis),
`reports/synthese_etape7.md`, `reports/audit_etape7.md`,
`src/models/optimize_lgbm.py` (`evaluer_temoin`, `comparer_au_temoin`).
**Lié à** : D-058, D-059, D-062
**Impacte** : étapes 7, 8

> **Application effective — corrigée le 2026-08-10 (D-062).** Cette décision est
> restée lettre morte pendant toute la session : `parametres_lgbm` lisait
> `config["hyperparametres_optimises"]` et l'écrasait par-dessus `modele_lgbm`
> dès qu'une maille lui était passée — ce que `entrainer` fait toujours. Le
> verrou existait mais n'appelait que la forme *sans* maille. Voir D-062.

## D-062 — Les hyperparamètres optimisés ne sont plus lus par `parametres_lgbm`

**Date** : 2026-08-10
**Statut** : arrêtée
**Décision** : `lightgbm_model.parametres_lgbm` ne consulte plus
`config["hyperparametres_optimises"]`. La seule voie par laquelle des valeurs
autres que `modele_lgbm` atteignent LightGBM est un argument **explicite**
`hyperparametres=`, utilisé par `optimize_lgbm` à chaque essai.

**Motif** : D-061 décidait de ne pas appliquer les hyperparamètres Optuna, et le
code les appliquait. Les deux moitiés du correctif d'étape 7 se contredisaient :
`config_loader.hyperparametres_optimises()` porte la docstring « ils ne sont pas
appliqués automatiquement », mais `parametres_lgbm` lisait la clé de
configuration directement, sans passer par cette fonction.

**Ce que ça cassait, concrètement.** Les valeurs retenues au `jour` sont celles
d'un tirage d'amorçage recopié de `15min` (D-061), dont `min_data_in_leaf: 369`
dépasse ce qu'une maille de 9 700 lignes peut fournir. Appliqué par défaut, il
rend **tout découpage impossible** : le modèle se fige à une itération et prédit
une constante — sans lever la moindre erreur. Deux tests de bon sens l'ont
révélé (`test_le_modele_apprend_un_motif_hebdomadaire`, où le modèle passait
sous le prédicteur constant, et `test_le_gain_somme_a_cent_pour_cent`, où
l'importance totale valait 0).

**Ces deux tests n'ont pas été réalignés** : c'est la cause qui a été corrigée.
Le verrou de D-061 a été étendu à la forme *avec maille* — celle qu'`entrainer`
utilise réellement, et à côté de laquelle il était posé.

**Nettoyage joint** : `produits_batch`, `iterations_minimum_convergence` et
`prefixes_exclus` ne sont plus transmis à `lgb.train`. Aucune n'est un paramètre
LightGBM — `produits_batch` est une liste de libellés produit. Elles étaient
ignorées silencieusement (constat M-5 de l'audit).

**Preuve** : `src/models/lightgbm_model.py` (`parametres_lgbm`, `_CLES_HORS_LGBM`),
`tests/test_modele.py` (`TestPerimetreEntrainement`, trois tests de verrou).
**Lié à** : D-061
**Impacte** : étapes 6, 7, 8, 10

## D-063 — `config.yaml` réaligné sur le périmètre décidé en D-059

**Date** : 2026-08-10
**Statut** : arrêtée
**Décision** : `modele_lgbm.perimetre_entrainement` vaut désormais
`produits_servis` à `15min` **et** à `heure`, `tous_produits` au `jour` —
c'est-à-dire ce que D-059 avait arrêté.

**Motif** : D-059 est au statut *arrêtée* depuis le 2026-08-10, mais
`config.yaml` portait encore `tous_sauf_batch` / `tous_produits`, valeurs de
D-050 que D-059 remplace. Le journal et la configuration se contredisaient, et le
test qui verrouille D-059 échouait.

**Ce qui a fonctionné** : le garde-fou a joué son rôle. Le test
`test_le_perimetre_se_lit_par_maille` encode la décision et **n'a pas été
touché** — c'est la configuration qui a suivi le journal. C'est exactement
l'inverse de ce qui s'était produit à l'étape 7, où le test verrouillant D-050
avait été réécrit pour valider la configuration, désarmant le seul mécanisme
capable de signaler l'écart.

**Portée** : tous les chiffres produits à partir d'ici sont sous ce périmètre.
`reports/lightgbm_8_optimise.md`, rédigé sous l'ancien périmètre **et** avec les
hyperparamètres Optuna appliqués (D-062), ne correspond à aucun état cohérent du
code : il est à refaire.

**Preuve** : `config/config.yaml` (`modele_lgbm.perimetre_entrainement`),
`tests/test_modele.py::TestPerimetreEntrainement::test_le_perimetre_se_lit_par_maille`,
`reports/ablation_6c.md` (partie 1).
**Lié à** : D-050, D-058, D-059
**Impacte** : étapes 6, 7, 8, 10

## D-064 — Comparer des fonctions objectif exige une métrique d'arrêt commune

**Date** : 2026-08-10
**Statut** : arrêtée
**Décision** : toute comparaison de **fonctions objectif** impose
`metric: l1` comme critère d'arrêt anticipé à **toutes** les variantes, afin
d'isoler l'effet de la fonction objectif. C'est une règle de méthode, pas un
réglage : elle s'applique à toute expérience future opposant deux lois, quelles
qu'elles soient.

**Motif** : LightGBM fait dépendre la métrique d'arrêt de l'objectif —
`poisson` s'arrête sur la déviance de Poisson, `tweedie` sur celle de Tweedie.
Laisser ce défaut fait varier **deux choses à la fois**, la perte optimisée et la
règle d'arrêt, et l'écart mesuré n'est plus attribuable à la loi.

L'effet n'est pas résiduel, il est déterminant. À l'étape 8.5, à 15 minutes :

| Objectif | itérations (arrêt natif) | MAE | itérations (arrêt `l1`) | Δ MAE `l1` |
|---|---|---|---|---|
| `poisson` | 949 | 2,5598 | 820 | référence |
| `tweedie` p=1,3 | 372 | 2,5239 | 720 | −3,01 % |
| `tweedie` p=1,7 | **62** | **3,6011 (+40,7 %)** | **1 610** | **−1,24 %** |

Plus *p* augmente, plus la déviance de Tweedie plafonne tôt et coupe
l'apprentissage — jusqu'à 62 itérations contre 949. Sous l'arrêt natif, Tweedie
1,7 paraît catastrophique (+40,7 %) ; sous l'arrêt `l1`, le **même** objectif
tourne 1 610 itérations et gagne 1,24 %. **La conclusion s'inverse sans que la
loi ait changé** : le protocole mesurait la règle d'arrêt, pas la fonction
objectif.

**Portée** : le protocole `natif` reste publié à l'étape 8.5 pour que le chiffre
Poisson demeure comparable à 6b, 6c et 7, mais il ne fonde aucune comparaison
entre objectifs. Le backtesting de l'étape 10 n'offre pas l'option : `metric: l1`
y est en dur, une option rouvrirait la porte au biais que cette décision ferme.

**Ce que ce résultat apprend au-delà du cas** : un diagnostic de surdispersion
inconditionnelle (variance de Pearson ≈ 32 à 15 min, ≈ 1 à l'heure) prédisait un
effet fort à 15 minutes et nul à l'heure. C'est **l'inverse** qui s'est produit —
les seuls écarts concluants sont à l'heure. Ce qui a décidé n'est pas la
surdispersion mais le rapport signal/bruit du protocole. Même motif que celui
pour lequel D-055 avait été écartée.

**Preuve** : `reports/objectifs_8.md` (résultats détaillés et justification
chiffrée des deux protocoles), `src/models/run_objectifs.py`
(`config_objectif`), `src/models/run_backtest_objectifs.py` (`config_objectif`,
`metric: l1` sans option), `tests/test_objectifs.py::TestArretAnticipe`
(dont `test_lightgbm_change_de_metrique_avec_l_objectif` et sa contre-épreuve),
`tests/test_backtest_objectifs.py::TestArretL1`.
**Lié à** : D-055, D-058
**Impacte** : étapes 8, 10, 11

## D-065 — Configuration du modèle final 15 minutes

**Date** : 2026-08-11
**Statut** : arrêtée
**Décision** : le modèle final à 15 minutes est un **LightGBM global
multi-produits** entraîné sur **tout le développement**
(2025-01-01 → 2026-05-17, 503 jours), restreint aux **13 produits servis** à
cette maille, sur les **47 variables** du backtesting, avec :

| Paramètre | Valeur |
|---|---|
| `objective` | `poisson` |
| `num_iterations` | **1100**, fixe |
| `metric` | `l1` (D-064) |
| Arrêt anticipé | **aucun** |
| Validation terminale | **aucune** |
| Périmètre | `produits_servis` (D-059, D-063) |
| Hyperparamètres | ceux, figés, de `modele_lgbm` |
| Graine | 42 |

### Pourquoi 1100, et pourquoi pas une moyenne

Le modèle final n'a **aucune fenêtre de validation** : `num_iterations` ne peut
donc pas être découvert par arrêt anticipé, il doit être fixé à l'avance.

Les `best_iteration` des **11 fenêtres** du backtesting de l'étape 10 s'étalent
de **411 à 1828** — un facteur 4,4. Leur moyenne (887) aurait été un choix par
défaut, pas un choix raisonné : elle ne dit rien du **coût** d'une erreur, qui
n'est pas symétrique. Rester sous l'optimum d'une fenêtre laisse du signal
inexploité ; le dépasser fait sur-ajuster, et la courbe de MAE remonte plus vite
qu'elle n'était descendue.

Le critère retenu est donc le **regret** : pour chaque valeur candidate, l'écart
au MAE optimal de chaque fenêtre. **1100 minimise le regret moyen** — 0,80 % en
moyenne, 3,93 % au pire cas sur les onze fenêtres.

### Pourquoi aucune validation terminale

Amputer le développement d'une fenêtre terminale pour re-choisir un nombre
d'itérations **déjà décidé** coûterait des données d'entraînement sans rien
apprendre de neuf. Un second choix, fait sur une seule fenêtre, serait par
ailleurs moins fiable que celui fait sur onze : c'est précisément la dispersion
inter-fenêtres (facteur 4,4) qui rend un choix mono-fenêtre peu crédible.

### Pourquoi `metric: l1` alors qu'aucune métrique n'est évaluée

Il n'y a pas de jeu de validation : LightGBM n'évalue rien pendant
l'entraînement final. La clé est déclarée pour la **cohérence de la trace** —
1100 a été sélectionné sous le protocole `l1` (D-064), et la métadonnée du
modèle doit porter la même mention. Sans elle, rien ne relierait la valeur
retenue au protocole qui l'a produite.

### Une section `modele_final` séparée, et non un écrasement

`modele_lgbm.num_boost_round: 3000` est le **plafond** des entraînements avec
arrêt anticipé (étapes 6b, 6c, 7, 8, 10) — une valeur que l'arrêt ne doit jamais
atteindre, pas un nombre d'itérations. La remplacer par 1100 casserait toutes
ces étapes. La configuration finale vit donc dans une section **dédiée**,
`modele_final`, qui ne porte que ce qui **diffère** d'un entraînement avec
validation.

Les hyperparamètres d'apprentissage n'y sont **pas redupliqués** : ils restent
lus dans `modele_lgbm`. Deux copies de `learning_rate` divergeraient tôt ou
tard, et rien n'indiquerait laquelle a servi.

De même, **la liste des 13 produits n'est écrite nulle part**. Elle se déduit de
`maille_prevision` via `maille_du_produit`, source unique de vérité — les 13 ne
sont d'ailleurs pas nommés dans `par_produit`, qui ne liste que les 33 produits
déportés à l'heure ou au jour ; les autres tombent sur `defaut: "15min"`. Seul
l'**effectif** attendu est déclaré, comme contrôle : un produit déporté sans
décision fait tomber le compte à 12 et arrête le pipeline.

### Le test final reste une évaluation indépendante

**Rien de la période 2026-05-18 → 2026-07-27 n'entre dans l'entraînement
final.** `src/models/run_final.py` n'appelle jamais `charger_test` — vérifié sur
le source détokenisé — et `verifier_hors_test` refuse toute ligne atteignant
`decoupage.date_debut_test`, appelé à quatre reprises (chargement, préparation,
entraînement, fixture). Le test n'est ouvert qu'une seule fois, à l'évaluation
finale, après entraînement.

C'est la garantie la plus importante du projet : contrairement à une fuite de
variable, une fuite de test **ne laisse aucune trace mesurable**. Le chiffre
publié serait optimiste sans qu'aucune métrique ne le signale.

**Portée** : cette décision fige la configuration ; l'entraînement final réel
reste subordonné à une validation explicite de l'encadrant, et le module exige
le drapeau `--je-confirme-entrainement-final`.

**Preuve** : `config/config.yaml` (section `modele_final`),
`src/config_loader.py` (`_valider_modele_final`, `parametres_modele_final`,
`produits_de_la_maille`), `src/models/run_final.py`,
`reports/iterations_finales_10.md` (choix de 1100 sur les 11 fenêtres),
`reports/backtest_objectifs_10.md` (Poisson conservé),
`tests/test_run_final.py` (92 tests, dont `TestTestScelle`,
`TestConfigurationDeclarative`, `TestAucunArretAnticipe`).
**Lié à** : D-005, D-022, D-059, D-061, D-063, D-064
**Impacte** : étapes 10, 11, 12

---

# Points ouverts

## D-030 — `Paiement Télecom` : retrait de service ou retour des frais ?

**Date** : 2026-08-05
**Statut** : en attente métier
**Question** : `Paiement Télecom` n'a plus aucune transaction depuis le
**2025-11-29**, contrairement aux trois autres produits à régime tarifaire qui
gardent un plancher résiduel jusqu'au 2026-07-23. S'agit-il d'un retrait de service
ou d'un retour des frais suivi d'une demande tombée à zéro ?
**Traitement en attendant** : aucune troncature de cycle de vie ne lui est
appliquée. Il est marqué `actif_en_test = False` aux trois mailles, faute de volume
de test — ce qui découle de la mesure, non d'une décision sur sa nature.
**Lié à** : D-012, D-013
**Impacte** : étapes 5, 6, 8

## D-031 — Les dates de bascule tarifaire sont inférées

**Date** : 2026-08-05
**Statut** : en attente métier
**Question** : les trois dates de D-013 sont **déduites de l'effondrement observé**,
jamais fournies par une source interne. Elles doivent être confirmées.
**Enjeu** : une date fausse décalerait `jours_depuis_bascule` sur tout l'historique
du produit, sans jamais lever d'erreur.
**Preuve** : `data/referentiel/README.md`, qui les documente explicitement comme
inférées.
**Lié à** : D-013, D-014
**Impacte** : étapes 5, 6, 8

## D-032 — Journée métier de `Virement reçu`

**Date** : 2026-08-04
**Statut** : en attente métier
**Question** : le lot passant à 4 h du matin contient-il les opérations de la
veille ? Si oui, les variables calendaires de ce produit doivent référencer J−1 et
non J, faute de quoi un lundi férié apparaîtrait comme un mardi creux et le modèle
apprendrait un effet décalé d'un jour sur tout l'historique.
**Test disponible** : l'indexation qui produit le profil hebdomadaire le plus net
est la bonne. Il n'a pas encore été mené.
**Lié à** : D-005
**Impacte** : étapes 5, 8

## D-033 — Nature des extournes

**Date** : 2026-08-04
**Statut** : en attente métier
**Question** : une extourne annule une opération antérieure — elle n'est pas une
demande client mais une conséquence mécanique d'un volume amont. Doit-elle être
modélisée comme fonction de ce volume plutôt que comme série autonome ?
**Élément de réponse** : la corrélation croisée mesurée en 4b plafonne à **0,368**,
ce qui ne suffit pas à établir la relation. Confirmation informatique nécessaire.
**Preuve** : `reports/synthese_4b.md`.
**Impacte** : étapes 5, 8

## D-034 — Les paires émission / réception à l'évaluation

**Date** : 2026-08-04
**Statut** : en attente métier
**Question** : les cinq paires de jambes corrèlent à 1,0000. Les évaluer séparément
compte **deux fois la même performance**. Un produit ou deux à l'évaluation ?
**Note** : cette question ne concerne que l'**évaluation**. L'interdiction de D-018
en variables explicatives reste absolue quelle que soit la réponse.
**Lié à** : D-006, D-018
**Impacte** : étapes 8, 10, 13

## D-035 — Quatre produits absents de certaines mailles

**Date** : 2026-08-05
**Statut** : provisoire
**Question** : `CASH IN EMISSION`, `CASH IN RECEPTION` et les deux
`Micro Paiement - Commerçant to commerçant` n'apparaissent dans aucun jeu à 15 min
ni au jour — leur fenêtre active est **plus courte que le décalage le plus long**
(impossible de construire `lag_1344`, soit 14 jours, avec 12 jours d'historique).
**Trois options** : accepter qu'ils ne reçoivent aucune prévision ; les basculer
vers une maille dont le décalage maximal tient dans leur fenêtre ; raccourcir leur
liste de décalages. La première est la plus honnête mais laisse quatre produits
sans sortie — ce qui contredit partiellement D-001.
**Preuve** : `reports/synthese_features.md` §3.
**Lié à** : D-001, D-017
**Impacte** : étapes 5, 6, 8

## D-036 — Les incidents détectés sont-ils des pannes confirmées ?

**Date** : 2026-08-04
**Statut** : en attente métier
**Question** : les 40 périodes suspectes — dont la journée du 2025-06-22 et les
plages plateforme — doivent être recoupées avec le journal d'exploitation. **Un
masque posé sur un phénomène métier réel détruirait du signal**, exactement ce que
D-007 cherche à éviter dans l'autre sens.
**Sous-question** : `mobile to mobile` concentre l'essentiel des incidents produit.
Fragilité connue du service, ou artefact lié à son volume — c'est le produit le plus
détectable ?
**Preuve** : `reports/synthese_eda.md` décision 6.
**Impacte** : étapes 5, 8, 10

## D-037 — Référentiel calendaire : cinq dates à valider

**Date** : 2026-08-04
**Statut** : en attente métier
**Question** : cinq dates du référentiel restent incertaines. Le plan 1.5 impose
une validation sur source officielle.
**Élément établi** : `holidays.Morocco` est systématiquement **un jour en avance**
sur les dates islamiques 2025 et sur Yennayer ; les volumes de transactions
confirment les dates fournies par l'encadrant. Un férié parasite au 31 octobre a été
retiré. Point ouvert connexe : **la Marche Verte ne produit aucun creux** (ratio
1,03) alors que c'est un férié officiel — jour effectivement travaillé chez Wafacash ?
**Preuve** : `data/calendar/README.md` §5, `reports/synthese_eda.md`.
**Impacte** : étapes 4, 5, 8

## D-038 — Fenêtre d'entraînement glissante et variable de tendance : non appliquées

**Date** : 2026-08-05
**Statut** : provisoire
**Question** : la session 4b proposait une **fenêtre d'entraînement glissante** et
une **variable de tendance**, sans normalisation de la cible, pour répondre à la
non-stationnarité du panel (6 produits croissent de plus de 3 %/mois, 4 déclinent
fortement, 28 ruptures de niveau sur 13 produits). **Ni l'une ni l'autre n'a été
implémentée à l'étape 5** : l'entraînement utilise tout l'historique disponible et
aucune colonne de tendance n'existe.
**Motif de l'écart** : la proposition n'a jamais été arbitrée. Elle n'est ni
rejetée ni appliquée.
**Enjeu** : une variable de tendance seule ne répond pas aux effondrements ; une
fenêtre seule ne répond pas aux croissances régulières. Le sujet recoupe
partiellement D-013, qui traite la cause d'une partie des effondrements.
**Preuve** : `reports/synthese_eda.md` décision 5 ; colonnes de
`data/processed/features_jour.parquet` (aucune variable de tendance).
**Impacte** : étapes 5, 8

## D-045 — La troncature de montée en charge perce la grille

**Date** : 2026-08-06
**Statut** : provisoire
**Question** : le critère de montée en charge de l'étape 5 retire toute ligne dont
le décalage le plus long est indéfini. Or `lag_1344` est indéfini non seulement
pendant les quatorze premiers jours d'un produit, mais aussi **chaque fois que la
période de référence est masquée**. Conséquence : **5 418 lignes retirées en
plein milieu de l'historique** à la maille 15 minutes, un trou de grille par
créneau masqué.

**Ce n'est pas une fuite ni une erreur de calcul** — les lignes retirées sont
bien celles dont une variable est indéfinie. Mais deux effets en découlent :

1. tout décalage positionnel calculé en aval est faux (traité par D-041) ;
2. un incident technique coûte deux lignes d'entraînement au lieu d'une : celle
   qu'il masque, et celle située 1 344 périodes plus tard.

**Trois options** : accepter (0,27 % des lignes) ; restreindre le critère à la
seule montée en charge, en tolérant un `lag_1344` manquant au milieu de
l'historique, puisque LightGBM gère nativement le manquant ; ou n'appliquer le
critère qu'au premier bloc contigu de chaque produit.
**La deuxième option est la plus cohérente avec D-007** : un `NA` de variable ne
doit pas exclure une ligne dont la cible est connue — c'est la règle affichée
dans la docstring de `build_features`, et ce critère la contredit.
**Preuve** : `src/features/build_features.py` (`_retirer_montee_en_charge`),
`reports/baselines_6a.md`.
**Lié à** : D-007, D-041
**Impacte** : étapes 5, 6, 8

## D-046 — MAE et RMSE ne désignent pas la même baseline sur 18 produits

**Date** : 2026-08-06
**Statut** : provisoire
**Question** : sur **18 des 42 produits** évalués à leur maille, le MAE et le
RMSE ne couronnent pas la même baseline la plus difficile à battre. Dans 14 cas
le MAE désigne le prédicteur zéro là où le RMSE désigne le lissage exponentiel.

Ce n'est pas une incohérence mais le diagnostic annoncé en 5.4 de la note de
cadrage : le MAE est minimisé par la médiane conditionnelle, nulle dès que
l'intensité passe sous environ 0,7. Sur une série creuse, il couronne donc le
prédicteur zéro alors que la série porte du signal.

**Conséquence directe** : à l'étape 6b, annoncer « le modèle bat la meilleure
baseline » n'a de sens qu'en **nommant la métrique**. Il faut trancher laquelle
arbitre le classement des baselines — le MAE reste le seul chiffre prononçable
devant un opérationnel, mais il ne peut pas décider seul sur ces 18 produits.
**Preuve** : `reports/baselines_6a.md` §c, `data/processed/baselines_6a_barre.csv`
(colonne `desaccord_mae_rmse`).
**Lié à** : D-024
**Impacte** : étapes 6, 8, 10, 13

---

# Décisions remplacées

Conservées pour l'historique. Aucune ne s'applique.

> ⚠️ **Collision de numérotation, à trancher.** Le numéro **D-050 est porté par
> deux entrées** : « Périmètre défini par un seuil de 300 lignes » (2026-08-03,
> ci-dessous) et « Le batch sort de l'entraînement à 15 minutes » (2026-08-07,
> ci-après sous le libellé **D-050 bis**). La seconde a été numérotée en session
> 6b sans voir que la plage D-050+ était réservée à ce bloc. Les deux sont
> aujourd'hui remplacées, ce qui limite les dégâts, mais le journal pose que les
> numéros sont attribués **à vie** — renuméroter n'est pas neutre. Les deux
> entrées sont donc conservées et qualifiées, en attendant l'arbitrage.

## D-050 bis — Le batch sort de l'entraînement à 15 minutes

**Date** : 2026-08-07
**Statut** : remplacée
**Décision** : le périmètre d'entraînement du modèle à 15 minutes devenait
**`tous_sauf_batch`** — tous les produits présents à cette maille, sauf ceux de
régime batch (`Virement reçu`, `Prélèvement CNSS`). Aux mailles heure et jour, le
périmètre restait `tous_produits`.

**Ce qui restait vrai** — le diagnostic qui l'a motivée, et qui n'est pas remis
en cause : même pli, même graine, seul le périmètre change.

| Périmètre | Produits | Itérations retenues | MAE `retrait` |
|---|---:|---:|---:|
| `tous_produits` | 40 | **1** | **2 752,3** |
| `tous_sauf_batch` | 38 | 69 | 8,57 |
| `produits_servis` | 13 | 133 | 5,99 |

Un créneau de `Virement reçu` atteint **100 711 transactions**. Sous perte de
Poisson, ces lignes portent un gradient écrasant : le modèle divergeait dès le
premier tour et l'arrêt anticipé le figeait à une itération. Toutes les mesures
de la maille 15 minutes en découlaient.

**Motif du remplacement** : `produits_servis` absorbe le retrait du batch — le
batch n'étant pas servi à 15 minutes, il en est exclu de fait — et l'ablation de
6c, une fois l'arrêt anticipé corrigé (D-058), a montré que les deux périmètres
sont indiscernables à 15 minutes (0,1 %) tandis que `produits_servis` domine
nettement à l'heure. Voir D-059.

**Note conservée** : la pondération inverse au volume avait été écartée **pour ce
cas précis** — elle corrigerait le symptôme, le déséquilibre de gradient, en
laissant dans l'entraînement des lignes dont la structure est un artefact
technique. Elle **reste disponible** pour les déséquilibres entre produits
légitimes, et n'a jamais été testée à ce titre.

**Source** : `reports/lightgbm_6b.md` (contrôle 6b.5),
`src/models/run_model.py` (`diagnostic_perimetre`).
**Remplacée par** : D-059

## D-050 — Périmètre défini par un seuil de 300 lignes

**Date** : 2026-08-03
**Statut** : remplacée
**Décision** : étaient écartés les produits comptant moins de 300 lignes sur la
période, soit 29 produits retenus sur 46.
**Motif de l'abandon** : le seuil mesure une présence dans les données, pas une
capacité à porter du signal. Le cahier des charges prévoyait explicitement que le
périmètre puisse être affiné à l'issue de l'exploration ; la clause a été appliquée,
chiffres à l'appui.
**Source** : `docs/cahier_des_charges.docx` §4.2.
**Remplacée par** : D-001

## D-051 — Pas unique de 15 minutes pour tout le périmètre

**Date** : 2026-08-03
**Statut** : remplacée
**Décision** : l'ensemble des produits devait être prédit au pas de 15 minutes, à
l'horizon t+1.
**Motif de l'abandon** : à cette maille, 25 produits sur 46 ne portent pas assez
d'information pour qu'un modèle fasse mieux que prédire zéro.
**Source** : `docs/cahier_des_charges.docx` §2, `docs/plan_de_travail.docx` §1.2.
**Remplacée par** : D-002

## D-052 — Deux mailles de restitution, désagrégation par profil

**Date** : 2026-08-04
**Statut** : remplacée
**Décision** : la restitution devait se faire à 15 minutes ou à l'heure, les
produits creux modélisés au jour étant désagrégés par leur profil intra-journalier
moyen.
**Motif de l'abandon** : la clé de répartition est la moins fiable précisément pour
les produits qui en dépendraient le plus, la sortie n'est pas actionnable, et le
format fin invite à une lecture erronée. Voir D-003 pour l'argumentaire complet.
**Source** : `docs/note_cadrage_revisee.docx` §4.1 à §4.3.
**Remplacée par** : D-003

## D-053 — Exclure les produits traités par lots

**Date** : 2026-08-04
**Statut** : remplacée
**Décision** : `Virement reçu` et `Prélèvement CNSS` devaient être écartés du
périmètre de prévision.
**Motif de l'abandon** : le volume du lot est du signal métier authentique — seule
l'information temporelle a été détruite. Exclure `Virement reçu` reviendrait à
jeter 24,4 % du volume total.
**Source** : `reports/synthese_eda.md` décision 2.
**Remplacée par** : D-005

## D-054 — Variable de position relative au ftour

**Date** : 2026-08-04
**Statut** : remplacée
**Décision** : le 5.4 étendu de la note de cadrage prescrivait l'ajout d'une
variable « heures avant / après le ftour » pendant le Ramadan.
**Motif de l'abandon** : mesure faite — le ftour ne dérive que de 21 minutes sur
tout le mois, soit 1 à 2 créneaux. L'information est déjà portée par `creneau`.
**Source** : `docs/note_cadrage_revisee.docx` §6.4.
**Remplacée par** : D-021

## D-055 — Objectif Tweedie ou binomiale négative

**Date** : 2026-08-04
**Statut** : remplacée
**Décision** : la session 4c proposait de remplacer l'objectif Poisson par Tweedie
ou une binomiale négative, le ratio variance/moyenne étant partout très supérieur à 1.
**Motif de l'abandon** : ce ratio est inconditionnel — il mesure une hétérogénéité
non modélisée, pas nécessairement une surdispersion conditionnelle. La mesure
décisive se fait sur les résidus.
**Source** : `reports/synthese_eda.md` décision 3.
**Remplacée par** : D-022

## D-066 — Comparer des bibliothèques exige une métrique d'arrêt sur la même échelle

**Date** : 2026-08-12
**Statut** : arrêtée
**Décision** : toute comparaison entre **implémentations** de gradient boosting
impose une métrique d'arrêt anticipé **calculée sur l'échelle des comptages**, et
vérifiée comme telle bibliothèque par bibliothèque. Le nom de la métrique ne
suffit pas : deux bibliothèques peuvent appeler « MAE » deux quantités
différentes. C'est le prolongement de D-064 — qui imposait une métrique d'arrêt
*commune* entre lois — au cas où l'échelle elle-même diverge entre outils.

**Motif** : sous `loss_function="Poisson"`, CatBoost optimise en interne le
**prédicteur linéaire** log(μ), et sa métrique `MAE` intégrée est évaluée sur
cette échelle brute : elle mesure `|log(μ) − y|`, non `|μ − y|`. LightGBM, avec
`metric: l1`, mesure bien `|μ − y|`. Les deux protocoles portent le même nom et
ne mesurent pas la même chose.

L'effet est déterminant, et surtout **silencieux**. Mesuré sur la fenêtre 1 de
l'étape 12 :

| Itération | `\|log(μ) − y\|` (MAE natif CatBoost) | Déviance de Poisson | MAE réel des comptages |
|---|---|---|---|
| 0 | 7,76 | 0,67 | — |
| 45 | **7,24 (minimum)** | −20,24 | — |
| 200 | 7,61 | −21,37 | — |
| 1199 | 7,82 | **−21,47 (minimum)** | **1,85** |

La quantité surveillée par l'arrêt anticipé **augmente** pendant que le modèle
s'améliore réellement. L'arrêt se déclenchait donc à la **46ᵉ itération** — là où
LightGBM en retient de 411 à 1828 — et le CatBoost publié aurait été un modèle
tronqué prédisant une quasi-constante (MAE ≈ 7,2 contre 1,7 après correction, à
l'échelle poolée). Il aurait perdu la comparaison **par un défaut de dispositif
et non par ses qualités propres**, et la conclusion « CatBoost est mauvais »
aurait été fausse.

Rien ne le signalait : aucune erreur n'est levée, la courbe d'arrêt paraît
normale, et le nombre d'itérations retenu (46) est plausible pour qui n'a pas en
tête l'ordre de grandeur des autres modèles.

**Correction** : `catboost_model.MaeComptages`, métrique personnalisée
exponentiant le prédicteur avant de calculer l'écart absolu — donc le même
chiffre que `metrics.mae`, et la même règle d'arrêt que LightGBM.

**Ce que ce résultat apprend au-delà du cas** : un écart de performance entre
deux bibliothèques doit être **expliqué avant d'être publié**. Un nombre
d'itérations très inférieur à celui des concurrents n'est pas une propriété du
modèle, c'est d'abord un symptôme de dispositif à instruire. La règle pratique
retenue : comparer les itérations retenues entre implémentations, et considérer
tout écart d'un ordre de grandeur comme un défaut jusqu'à preuve du contraire.

**Preuve** : `reports/comparaison_modeles_15min.md`,
`src/models/catboost_model.py` (`MaeComptages` et la docstring du module),
`tests/test_comparaison_modeles.py::TestMetriqueArretCatBoost`,
`tests/test_comparaison_modeles.py::TestEntrainementReel::test_catboost_ne_s_arrete_pas_prematurement`.
**Lié à** : D-064
**Impacte** : étape 12

## D-067 — Configuration du modèle final horaire (modèle C)

**Date** : 2026-08-15
**Statut** : arrêtée
**Décision** : le modèle final horaire — **modèle C** — est un **LightGBM global
multi-produits** entraîné sur **tout le développement** (jusqu'au 2026-05-17),
restreint aux **5 produits servis à l'heure**, sur les **43 variables** du jeu
horaire, avec :

| Paramètre | Valeur |
|---|---|
| Maille d'apprentissage | **heure** |
| `objective` | `poisson` |
| `num_iterations` | **300**, fixe |
| `metric` | `l1` (D-064) |
| Arrêt anticipé | **aucun** |
| Validation terminale | **aucune** |
| Périmètre | `produits_servis` (D-059) |
| Features | **43**, noms et ordre figés |
| Catégorielles natives | `produit`, `regime_tarifaire` |
| Hyperparamètres | ceux, figés, de `modele_lgbm` |
| Graine | 42 |

Les 5 produits : `Virement émis vers un confrère`, `Virement émis vers AWB`,
`distribution cash express`, `resiliation`, `Alimentation carte Floussy Propre`.
Comme pour D-065, **la liste n'est écrite nulle part dans le code** : elle se
déduit de `maille_prevision` via `maille_du_produit`, source unique de vérité.
Seul l'**effectif** attendu (5) est déclaré, comme contrôle.

### Pourquoi la maille heure

Question **déjà tranchée**, rappelée ici parce qu'elle conditionne tout le
reste : à l'heure, **5 produits sur 5** battent leur meilleure baseline (gain
médian +6,1 %) ; à 15 minutes, **0 sur 5** (−46,4 %). La restitution 15 minutes
reste possible par clé uniforme ÷4, démontrée séparément — c'est une étape de
service, pas d'apprentissage.

### Pourquoi 43 variables, et non les 47 du modèle A

**Ce n'est pas un sous-ensemble.** Les décalages et les fenêtres glissantes sont
définis **en pas de la maille** (`features.lags_slots`,
`features.rolling_windows`) : à l'heure, `lag_24` et `lag_168` jouent le rôle
que `lag_96` et `lag_672` jouent à 15 minutes. La correspondance est
**fonctionnelle, jamais nominale**, et transposer les 47 aurait été une erreur.

La liste n'est pas un choix discrétionnaire : elle est **imposée par la maille**
via `colonnes_explicatives`. Aucune recherche de variables n'a été relancée —
trois ablations indépendantes (ratios, dynamique, variables 8.4) concluent que
le canal features est saturé.

**Leur ORDRE fait partie de la décision.** Il diffère de celui du modèle A dès la
2ᵉ position (`creneau` y est en 2ᵉ, contre 4ᵉ à 15 minutes). LightGBM stocke ses
variables par position : un jeu horaire servi dans l'ordre 15 minutes prédirait
faux **sans lever la moindre erreur**.

### Pourquoi 300 itérations, et comment elles ont été déterminées

Le modèle final n'a **aucune fenêtre de validation** : `num_iterations` ne peut
pas être découvert par arrêt anticipé, il doit être fixé à l'avance.

La règle appliquée est celle, **pré-enregistrée**, du modèle A : *minimiser le
regret moyen sur `mae_projet`* (moyenne non pondérée par produit, D-026), le
regret d'un pli étant l'écart relatif entre son MAE à *n* et le meilleur MAE
qu'il pouvait atteindre. **Aucune règle nouvelle n'a été inventée pour C.**

Mesure sur les **4 plis officiels** (non modifiés) :

| Itérations | Regret moyen % | Regret max % | `mae_projet` | Biais |
|---:|---:|---:|---:|---:|
| 200 | 0,417 | 0,979 | 0,6548 | −0,0196 |
| 250 | 0,246 | 0,848 | 0,6537 | −0,0209 |
| **300** | **0,176** | **0,615** | **0,6532** | **−0,0241** |
| 400 | 0,225 | 0,301 | 0,6533 | −0,0271 |
| 600 | 0,212 | 0,488 | 0,6531 | −0,0380 |

Deux remarques de lecture, qui **ne modifient pas** le résultat :

1. Le critère **minimax** donnerait 400 (regret max 0,301 %). Le projet retient
   le regret **moyen**, comme pour A ; 400 est mentionné pour transparence.
2. Le biais et le ratio de volume se dégradent **de façon monotone** avec les
   itérations (ratio 0,972 à 100 → 0,897 à 2000). 300 se situe dans la zone où
   le MAE est plat *et* le biais encore contenu — cohérent avec le critère qui a
   tranché la sélection finale : **le biais, pas le MAE**.

Les `best_iteration` des 4 plis s'étalent de 171 à 229, et les optima par pli de
250 à 600 — dispersion d'un facteur 2,4, nettement plus resserrée que le facteur
4,4 observé sur A. Leur moyenne aurait été un choix par défaut, pas un choix
raisonné.

### Pourquoi LightGBM Poisson

Décision **déjà prise** (`reports/selection_modeles_finaux.md`), rappelée pour la
traçabilité : les trois alternatives de boosting dégradent le MAE de +4,45 % à
+10,73 % sur le protocole officiel. Tweedie n'a **pas** été lancé sur le groupe C,
et c'est argumenté : la variance de Pearson y vaut **1,188** pour 1,000 attendu
sous Poisson, et le var/moyenne des 5 produits (1,31 à 1,70) en fait le régime le
plus proche de Poisson du catalogue. Optuna n'est pas appliqué (D-061 : +0,49 % à
l'heure, sous la dispersion inter-plis).

### Une section `modele_final_heure` séparée

La configuration du modèle C vit dans une section **dédiée**,
`modele_final_heure`, strictement disjointe de `modele_final` — qui décrit le
modèle A et **reste inchangée**. Lire l'une pour l'autre donnerait 1100
itérations et 47 variables au modèle C, qui n'a ni l'une ni l'autre.

De même, le garde-fou de A **n'est ni remplacé ni paramétré** :
`run_final.verifier_features` continue d'exiger ses 47 variables, et
`run_final_heure.verifier_features_heure` en exige 43. Les deux contrôles
coexistent et sont vérifiés **l'un contre l'autre** : le jeu de A est refusé par
le garde-fou de C, et réciproquement. Rendre paramétrable ce qui protège un
artefact déjà livré aurait transformé un invariant en valeur par défaut.

Les hyperparamètres d'apprentissage n'y sont **pas redupliqués** : ils restent
lus dans `modele_lgbm`, comme pour A.

### Le test scellé n'est pas ouvert

L'artefact est **gelé avant** toute évaluation : son SHA-256 est calculé sur le
fichier livré et publié dans `reports/entrainement_final_heure.md`. Il devra être
identique après l'évaluation finale. `charger_test()` n'est appelé nulle part
dans le pipeline C, et un test textuel le vérifie sur le source du module.

**Preuve** : `config/config.yaml` §`modele_final_heure`,
`src/models/run_final_heure.py`, `tests/test_run_final_heure.py` (50 tests),
`notebooks/10_modele_final_heure.ipynb`,
`reports/entrainement_final_heure.md`,
`reports/audit_modele_A_preparation_C.md` §C3 (détermination des 300).
**Lié à** : D-026, D-059, D-061, D-064, D-065
**Impacte** : étape 13, puis l'évaluation du test scellé du modèle C

## D-056 — Découpage entraînement / test au 2026-05-01

**Date** : 2026-08-04
**Statut** : remplacée
**Décision** : la session 4c proposait le 2026-05-01 comme date de découpage.
**Source** : `reports/synthese_eda.md` décision 8.
**Remplacée par** : D-023

## D-057 — SMAPE au panel de métriques

**Date** : 2026-08-03
**Statut** : remplacée
**Décision** : le cahier des charges retenait le MASE en principale, complété du
MAE, du biais et du **SMAPE**.
**Motif de l'abandon** : le SMAPE est indéfini ou saturé à 200 % en présence de
zéros — mesuré indéfini sur 20 % des points à 15 minutes et 42 % à l'heure. Le MAPE
est écarté pour la même raison.
**Source** : `docs/cahier_des_charges.docx` §5.5.
**Remplacée par** : D-024
