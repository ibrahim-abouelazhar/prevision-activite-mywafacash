# Étape 7 — Synthèse

**Stage PFA Wafacash Maroc — prévision de l'activité MyWafacash multi-produits**

Lecture d'ensemble de l'optimisation des hyperparamètres. Le détail chiffré est
dans `reports/lightgbm_7_optuna.md` ; les décisions qui en découlent sont
journalisées en D-058 à D-061.

> **Le jeu de test n'a pas été ouvert.** Tout est mesuré sur les quatre plis de
> validation de la période de développement. Les chiffres publiés viendront du
> backtesting de l'étape 10 (D-029).

---

## Ce que l'étape a cherché

Régler la mécanique de LightGBM — vitesse d'apprentissage, taille des arbres,
régularisation, sous-échantillonnage — sans toucher aux variables explicatives ni
au dispositif d'évaluation. Cinquante essais Optuna par maille, échantillonneur
seedé, sur les quatre plis de validation.

Une étape de réglage ne peut pas rendre un modèle meilleur sur un plan nouveau :
si le signal n'est pas dans les variables, aucun hyperparamètre ne l'y mettra.
Elle répond à une question étroite et utile : **le modèle est-il bridé par son
réglage ?**

---

## Résultat n°1 — Non, le modèle n'était pas bridé par son réglage

C'est la conclusion principale, et c'est un résultat négatif.

Pour le mesurer, il faut un **témoin** : le même modèle, mêmes plis, même
périmètre, mêmes correctifs, avec les hyperparamètres d'origine. Sans lui, on
compare le modèle optimisé aux baselines — et cet écart-là mélange trois effets à
la fois.

| Maille | MAE — réglages d'usine (6b) | MAE — réglages Optuna | Apport | Coût de l'étude |
|---|---:|---:|---:|---:|
| 15 minutes | 2,546 | **2,5444** | **+0,06 %** | 8 h 06 |
| Heure | 0,655 | **0,6519** | **+0,49 %** | 28 min |

**+0,06 %.** Pour situer : l'écart-type du MAE d'un pli à l'autre va de 0,03 à
4,18 selon le produit. Le gain est inférieur de deux à trois ordres de grandeur à
la variation naturelle de la mesure. Il est indétectable.

Pour comparer à quelque chose qui a fonctionné : le correctif d'arrêt anticipé
identifié en 6c — une ligne de code — avait rapporté **26 %**.

### Un signe qui ne trompe pas

Les hyperparamètres retenus à la maille **jour** sont identiques *au dernier
chiffre* à ceux de la maille **15 minutes** : mêmes 0,073481, 85, 369, 0,608234,
0,987964. Deux mailles dont les volumes, les tailles et les distributions n'ont
rien de commun ne partagent pas un optimum à six décimales.

L'explication est mécanique : le `MedianPruner` a élagué 41 essais sur 50 au
jour, laissant 9 essais complets. Or l'échantillonneur TPE en exige 10 pour
quitter sa phase de tirage aléatoire. **Il ne l'a jamais quittée.** Ce ne sont pas
des hyperparamètres optimisés, c'est un tirage au sort retenu deux fois.

### Ce que ça vaut

C'est une conclusion d'ingénieur, et elle est publiable telle quelle : *sur ce
problème, le réglage de LightGBM n'est pas le levier*. Elle dit où ne plus
chercher, elle oriente l'étape suivante vers les variables et le traitement du
produit batch, et elle épargne les heures de calcul d'une nouvelle étude à qui
reprendra le projet.

---

## Résultat n°2 — Le modèle bat bien ses références à 15 minutes et à l'heure

Ce gain-là est réel. Mais il était **déjà acquis avant cette étape**.

| Étape | Configuration | MAE | Produits au niveau de leur référence |
|---|---|---:|---:|
| 6b | périmètre large, arrêt anticipé non filtré | 3,444 | **2 / 13** |
| 6c | périmètre resserré aux produits servis | 2,988 | **5 / 13** |
| 6c | + correctif d'arrêt anticipé (D-058) | **2,546** | — |
| **7** | + hyperparamètres Optuna | **2,5444** | **12 / 13** |

Le saut se produit entre la deuxième et la troisième ligne. Il vient du correctif
`filtrer_validation` et du resserrement de périmètre, tous deux établis en 6c
(D-058, D-059). L'étape 7 n'y ajoute rien de mesurable.

### Les gains, contre la bonne référence

Le protocole d'évaluation (D-025) compare le modèle à **cinq** références, dont
la plus difficile à battre change d'un produit à l'autre. Publier le gain contre
la persistance seule, quand la référence réelle est le lissage exponentiel,
double optiquement le résultat. Les deux chiffres, côte à côte :

**Maille 15 minutes**

| Produit | MAE modèle | Référence la plus dure | Gain réel | Gain / persistance | Concluant ? |
|---|---:|---|---:|---:|---|
| retrait | 5,728 | persistance | **+18,4 %** | +18,4 % | **oui** (1,85 σ) |
| mobile to mobile émission | 6,373 | lissage exponentiel | **+9,3 %** | +13,8 % | **oui** (1,41 σ) |
| mobile to mobile réception | 6,372 | lissage exponentiel | **+9,3 %** | +13,8 % | **oui** (1,42 σ) |
| versement propre | 6,023 | persistance | +9,6 % | +9,6 % | non (0,15 σ) |
| Paiment facture | 1,607 | lissage exponentiel | +7,2 % | +21,2 % | non (0,36 σ) |
| payement binga | 1,588 | lissage exponentiel | +7,7 % | +19,2 % | non (0,29 σ) |
| CMI TO WALLET | 0,991 | lissage exponentiel | +5,6 % | +20,3 % | non (0,34 σ) |

**Maille heure**

| Produit | MAE modèle | Référence la plus dure | Gain réel | Gain / persistance | Concluant ? |
|---|---:|---|---:|---:|---|
| Virement émis vers un confrère | 0,808 | moyenne mobile 4 sem. | **+11,5 %** | +18,8 % | **oui** (2,10 σ) |
| resiliation | 0,560 | moyenne mobile 4 sem. | +11,0 % | +20,9 % | limite (0,85 σ) |
| Alimentation carte Floussy Propre | 0,667 | moyenne mobile 4 sem. | +7,0 % | +17,9 % | non (0,12 σ) |
| Virement émis vers AWB | 0,756 | **prédicteur zéro** | +6,3 % | +19,2 % | non (0,25 σ) |

Deux lectures à retenir :

1. **La moyenne mobile 4 semaines — la référence métier, l'outil utilisé
   aujourd'hui — est battue partout et largement** : de 6,7 % à 85,4 % selon le
   produit. C'est la justification opérationnelle du projet, et elle est acquise.
   Mais elle ne se lit jamais seule (D-025) : à 15 minutes elle est très en
   retrait de la persistance, et la battre ne démontre pas grand-chose
   techniquement.
2. **`Virement émis vers AWB` mérite un arrêt** : sa référence la plus dure est
   le prédicteur zéro. D-025 est explicite — quand le zéro gagne, « ce n'est pas
   une bonne nouvelle mais un diagnostic » : la série porte peu de signal
   exploitable à cette maille. Le présenter comme une victoire à +19,2 % serait
   une erreur de lecture.

---

## Résultat n°3 — Peu de verdicts individuels sont démontrés

Sur quatre plis, un écart n'existe que rapporté à la variation entre plis.
Appliqué systématiquement, ce contrôle est sévère :

| Maille | Écarts dépassant un écart-type inter-plis |
|---|---|
| 15 minutes | **3 sur 13** |
| Heure | **1 sur 5** |

Le cas le plus net est `versement propre` : un gain de +9,6 %, pour un écart-type
inter-plis de **4,18 sur un MAE de 6,02** — soit 69 %. Ce gain ne se distingue
pas du bruit d'un pli à l'autre.

Ces verdicts ne sont pas **faux** — la direction est bonne, tous les gains sont
positifs. Ils ne sont pas **établis** sur quatre plis. Le test employé est par
ailleurs conservateur ; un test apparié, plus puissant, en sauverait
vraisemblablement quelques-uns, mais il exige des résultats par pli qui n'ont pas
été sauvegardés.

C'est la limite structurelle de quatre plis, et c'est aussi ce que l'étape 10
(backtesting glissant) est faite pour lever.

---

## Résultat n°4 — La maille jour ne mesure pas ce qu'elle paraît mesurer

Le modèle y perd sur 22 produits sur 24. Il serait tentant d'en conclure qu'à
cette maille l'activité est trop lisse pour qu'un modèle apporte quelque chose,
et que l'apprentissage automatique n'a de sens qu'en intra-journalier.

**Les données ne disent pas cela.** Ce tableau agrège trois situations qui n'ont
rien à voir entre elles, et que D-026 impose précisément de séparer :

| Situation | Exemple | MAE de la référence | Volume réel sur 4 plis |
|---|---|---:|---:|
| Série quasi vide | `Transfert Wafacash` | 0,009 | **2 transactions** |
| Produit éteint (D-030) | `Paiement Télecom` | 0,058 | 13, puis plus rien |
| Batch non traité | `Virement reçu` | 3 931,7 | **880 696** |

Un MAE de référence à 0,009 ne décrit pas une série « stable et difficile à
battre ». Il décrit une série **vide** : deux transactions sur 224 jours. Prédire
zéro y est trivialement parfait, et n'importe quel modèle produisant une petite
valeur positive « perd ». Ce n'est pas un résultat de modélisation.

À l'autre extrémité, `Virement reçu` porte 24,4 % du volume total de
l'entreprise, et le modèle ne le prédit pas : MAE 3 912, biais −2 007. C'est un
produit de règlement par lots, dont 78,8 % du volume tombe sur 7 jours sur 224.
L'agrégat pondéré de toute la maille (3 901) reproduit son MAE à 0,3 % près :
**la maille jour, telle qu'elle est restituée, ne mesure qu'un seul produit.**

Et surtout, la session 6c a montré qu'**en retirant `Virement reçu`, le modèle
journalier est essentiellement non biaisé**. La conclusion « le ML ne marche pas
au jour » contredit donc directement la mesure de la session précédente.

Ce qu'il faut en retenir n'est pas une limite théorique de la méthode, mais deux
travaux à faire : traiter le produit batch séparément, et séparer les blocs de
restitution.

---

## Ce que l'étape a changé dans la mécanique

Le tableau ci-dessous est exact, et il éclaire ce qu'Optuna a exploré. Il ne
faut pas y lire de justification *a posteriori* : ces valeurs proviennent de la
phase de tirage aléatoire, et leur effet mesuré est nul (résultat n°1).

| Paramètre LightGBM | Réglage d'usine (6b) | Retenu à 15 min |
|---|---|---|
| `learning_rate` | 0,050 | 0,073 |
| `num_leaves` | 63 | 85 |
| `min_data_in_leaf` | 200 | 369 |
| `feature_fraction` | 0,800 | 0,608 |
| `bagging_fraction` | 0,800 | 0,988 |
| `lambda_l1` | — | 0,310 |
| `lambda_l2` | 1,0 | ~0 |

Ces valeurs sont conservées dans `config/hyperparametres_optimises.yaml` mais
**ne sont pas appliquées** : les substituer aux réglages figés rendrait 6a, 6b et
6c incomparables pour un gain nul (D-061).

---

## Ce qui vient ensuite

Par ordre de valeur attendue :

1. **Traiter le produit batch `Virement reçu`** — modèle propre ou règle
   calendaire de début/fin de mois. C'est la condition pour que la maille jour
   mesure autre chose qu'un seul produit.
2. **Séparer les blocs de restitution au jour** (D-026) et appliquer le critère
   `historique_suffisant` établi en 6c, qui écarte `CTM` et `MINTROUTE`.
3. **Mesurer l'apport des familles de variables** — décalages, fenêtres
   glissantes, calendaires, cycliques, identité du produit, régime tarifaire.
   C'est le levier restant, et il n'a jamais été évalué. L'arbitrage entre
   encodage cyclique et ordinal (D-020) s'y règle en même temps.
4. **Tester la pondération inverse au volume**, pour une performance plus
   équitable entre produits servis.

**Ne pas relancer d'étude d'hyperparamètres** sans que le modèle ait changé de
nature d'ici là.
