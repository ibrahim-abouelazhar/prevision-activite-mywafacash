# Synthèse EDA 4b — structure temporelle

Sous-étapes 4.3, 4.4, 4.5 et 4.8. Source : `notebooks/04b_structure_temporelle.ipynb`
(42 cellules de code, exécuté sans erreur en **1 821 s**) sur
`data/processed/panel_15min.parquet`. Tableaux détaillés :
`data/processed/decomposition_4b.csv` et `data/processed/decalages_4b.csv`.
Figures : `reports/figures/04b_*.png`.

**Périmètre de calcul.** Les **16 créneaux** de bascule horaire (4 créneaux
02h00–03h00 × 4 transitions) sont mis à `pd.NA`, et non les journées entières :
retirer 4 journées couperait la série en cinq morceaux, et une ACF au décalage
672 ne peut pas enjamber un trou de 96 points. Les créneaux visés ont été
**vérifiés empiriquement** — sur les deux journées de retour à GMT+1, leur volume
est rigoureusement nul pour les 46 produits, alors que les créneaux voisins sont
actifs. Comblement par interpolation linéaire avant statsmodels : 16 points sur
55 008 (0,029 %), jamais des zéros.

Chaque produit est analysé **à sa maille de prévision** : 13 à 15 min, 5 à
l'heure, 28 au jour.

---

## 4.3 — Décomposition : part de variance par composante

MSTL avec `periods=(96, 672)` à 15 min, `(24, 168)` à l'heure, `(7,)` au jour.
Mesure retenue : la **force** de Hyndman & Athanasopoulos,
`max(0, 1 − Var(R)/Var(C+R))`, bornée dans [0, 1] et comparable entre séries
d'échelles différentes. Les parts de variance brutes ne somment pas à 100 % (les
composantes ne sont pas orthogonales) — voir `04b_forces.png`.

| Produit | Maille | Tendance | Saison. journ. | Saison. hebdo. | Résidu |
|---|---|---:|---:|---:|---:|
| mobile to mobile réception | 15min | 0,351 | **0,826** | 0,487 | **13,8 %** |
| versement propre | 15min | 0,103 | 0,665 | 0,326 | 27,9 % |
| payement binga | 15min | 0,519 | 0,664 | 0,301 | 22,3 % |
| retrait | 15min | 0,362 | **0,640** | 0,319 | 26,2 % |
| Paiment facture | 15min | **0,613** | 0,621 | 0,194 | 22,4 % |
| resiliation | heure | 0,073 | **0,584** | 0,347 | 33,1 % |
| Virement émis vers AWB | heure | 0,084 | 0,470 | 0,230 | 43,8 % |
| Virement émis vers un confrère | heure | 0,104 | 0,387 | 0,210 | 49,6 % |
| Paiement Commerçant emission | jour | **0,862** | — | 0,529 | 11,9 % |
| Annulation cash express | jour | 0,495 | — | 0,211 | 44,6 % |
| Virement reçu | jour | 0,174 | — | 0,203 | **68,3 %** |

**Trois enseignements pour l'étape 5.**

1. **Le cycle journalier domine tout** : force de 0,62 à 0,83 à la maille 15 min,
   contre 0,19 à 0,49 pour l'hebdomadaire. L'effort doit porter d'abord sur les
   variables de créneau et le décalage 96 ; l'hebdomadaire mérite le décalage 672,
   pas un investissement lourd.
2. **La part de résidu donne une borne indicative de performance** : 13,8 % pour
   `mobile to mobile réception` contre 68,3 % pour `Virement reçu`. Ce dernier —
   le batch nocturne identifié en 4a — reste **quasi imprévisible même au pas
   journalier**. La session 4a l'écartait sur la forme du profil ; 4b le confirme
   sur la variance.
3. **La tendance pèse très inégalement** : 0,10 pour `versement propre` contre
   0,86 pour `Paiement Commerçant emission`. Une variable de tendance unique
   servirait donc très différemment selon le produit.

**La composante annuelle est inaccessible.** 573 jours représentent **une seule**
saison annuelle, MSTL en exige deux : la période 365 est automatiquement écartée
pour les trois produits à maille jour. Ce n'est pas un échec de mesure mais une
limite de l'historique — **aucune conclusion sur une saisonnalité annuelle ne peut
être tirée**, et il ne faut pas en inventer une.

**Coût de calcul.** MSTL a coûté **1 588 s** dans le notebook, soit 251 à 330 s
par produit dense — contre 81 à 95 s pour le même calcul en script autonome. Cet
écart d'un facteur 3 à 4 est reproductible ; il conditionne la faisabilité de
rejouer le notebook et justifie de s'être limité à 5 produits à cette maille.

---

## 4.4 — Stationnarité et dérive

### ADF et KPSS : rapportés, non exploités

**ADF rejette la racine unitaire sur 10 produits sur 11** (p < 0,05), **KPSS
rejette la stationnarité sur 8 sur 11**. Verdicts : 7 ambigus, 3 stationnaires,
1 non stationnaire — les deux tests se contredisent sur la majorité du panel.

C'est le résultat attendu et il n'est pas exploitable : sur une série de comptage
à forte masse de zéros, ADF rejette pour une raison sans rapport avec la
stationnarité (une série bornée par zéro et y retournant sans cesse *ressemble* à
une série stationnaire au sens du test). Le modèle principal étant un ensemble
d'arbres, aucune stationnarité n'est de toute façon requise.

### Dérive de niveau — le résultat qui compte

Régression robuste de Theil-Sen sur le volume journalier (les moindres carrés
basculeraient sur quelques journées de batch). Voir `04b_derive.png`.

Sur 21 produits porteurs de signal : **6 en croissance forte, 4 en croissance
modérée, 5 stables, 2 en déclin modéré, 4 en déclin fort.**

| Produit | Dérive %/mois | Dernier / premier mois | Verdict |
|---|---:|---:|---|
| Alimentation carte Floussy Propre | **+58,8** | 14,9 | croissance forte |
| payement binga | +15,0 | 8,1 | croissance forte |
| Paiment facture | +13,9 | **66,9** | croissance forte |
| mobile to mobile emission Confrère | +7,2 | 2,0 | croissance forte |
| mobile to mobile Réception Confrère | +6,7 | 5,7 | croissance forte |
| emission cash express | +6,4 | 2,6 | croissance forte |
| mobile to mobile réception / emission | +3,4 | 1,6 | croissance modérée |
| versement propre | +1,5 | 1,1 | croissance modérée |
| retrait | −0,3 | 0,9 | stable |
| Virement émis vers AWB | −1,4 | 0,9 | déclin modéré |
| CMI TO WALLET | −2,4 | 0,9 | déclin modéré |
| Micro Paiement - Paiement commerçant ×2 | **−15,5** | **0,004** | déclin fort |
| Paiement Commerçant ×2 | **−27,9** | **0,030** | déclin fort |

**Verdict : le panel n'est pas stationnaire en niveau.** `Paiment facture` a été
multiplié par **67** entre son premier et son dernier mois ; `Paiement Commerçant`
a perdu **97 %** de son volume. Un modèle entraîné uniformément sur les 19 mois
sous-estimera structurellement les premiers et surestimera les seconds.

### Ruptures de niveau

**28 ruptures sur 13 des 21 produits porteurs de signal.** Deux critères
cumulatifs : écart absolu > 4 × bruit local **et** changement relatif ≥ ×1,5.

> Piège évité : le bruit est mesuré autour de la médiane **glissante**. Sur une
> série contenant un saut, la médiane globale tombe entre les deux paliers, le
> MAD global mesure alors la hauteur du saut lui-même et le seuil devient si haut
> que le saut ne peut plus être détecté. La mesure se masquerait elle-même.

**Toutes ces ruptures ne sont pas des changements de régime.** Le croisement avec
le référentiel calendaire montre que **12 des 28 tombent à moins de 7 jours d'une
fête mobile** — huit d'entre elles autour de la sortie du Ramadan 2025 (×2,07 à
×3,70 les 30 mars et 1er avril). Ce sont des **effets calendaires récurrents**,
que le détecteur ne sait pas distinguer d'un changement durable. Leur
qualification relève de la sous-étape 4.7 (session 4c).

Les ruptures à retenir dès maintenant sont les **effondrements sans explication
calendaire** :

| Produit | Date | Avant → après | Rapport |
|---|---|---|---:|
| Paiement Commerçant emission | 2025-10-08 | 16,0 → 0,0 | **×0,00** |
| Paiement commerçant réception | 2025-10-08 | 16,0 → 0,0 | **×0,00** |
| Micro Paiement - Paiement commerçant Réception | 2025-10-26 | 107,5 → 1,0 | **×0,01** |
| Micro Paiement - Paiement commerçant Emission | 2025-10-26 | 107,5 → 1,0 | **×0,01** |
| CMI TO WALLET | 2025-12-23 | 211,0 → 75,5 | ×0,36 |

Les deux `Micro Paiement` sont classés `previsible_15min` en session 4a et
figurent parmi les 13 produits denses. **Ils sont en réalité éteints depuis
octobre 2025** : leur volume mensuel passe de ~3 000 à ~2, et leur dernier mois
ne pèse plus que 0,4 % du premier. La session 4a les déclarait « actifs » parce
qu'ils conservent quelques transactions résiduelles jusqu'en juillet 2026.
**C'est une correction directe de la session 4a.**

### Montée en charge des 12 produits naissants

Pente estimée sur le volume **hebdomadaire** (sur une série journalière à
majorité de zéros, Theil-Sen renvoie mécaniquement zéro), fenêtres de comparaison
de **60 jours** (une fenêtre de 30 jours peut manquer entièrement un produit à
cadence mensuelle et conclure à tort à une extinction).

| Verdict | Produits | Commentaire |
|---|---:|---|
| montée en charge nette | 2 | `Commerçant to commerçant` ém./réc., facteur **×61,8** |
| niveau stable | 4 | `Prélèvement CNSS` (1,17), `MINTROUTE`, `Micro Paiement C2C` ×2 |
| extinction | 6 | volumes finaux nuls ou quasi nuls |

**`Commerçant to commerçant` est le seul cas de montée en charge réelle** : 1, 2
et 2 transactions par mois jusqu'en juin 2026, puis **61 en juillet 2026** — 92 %
de son volume total sur le dernier mois de la fenêtre.

Les 12 produits naissants cumulent **2 661 lignes, soit 0,030 %** du volume du
panel : l'enjeu est méthodologique, pas volumétrique.

### Conclusion — variable de tendance, fenêtre glissante ou normalisation ?

Les trois pistes se justifient différemment et je n'en tranche aucune (étape 5.8) :

- une **variable de tendance** suffirait aux dérives régulières type
  `mobile to mobile` (+3,4 %/mois, monotone) ;
- une **fenêtre d'entraînement glissante** est la seule réponse aux
  effondrements : entraîner `Micro Paiement` sur 19 mois dont 9 à volume nul
  produira une prévision systématiquement trop haute, quelle que soit la variable
  ajoutée ;
- une **normalisation par produit** traiterait l'hétérogénéité d'échelle, mais
  entre en conflit avec l'objectif de comptage (Poisson/Tweedie) du CDC §5.4 :
  normaliser une cible de comptage lui fait perdre sa nature entière.

Ma lecture : **fenêtre glissante + variable de tendance**, sans normalisation de
la cible. À arbitrer.

---

## 4.5 — Décalages candidats

### Pourquoi l'ACF brute ne sert à rien pour choisir

Sur la série brute, l'ACF médiane des 5 produits denses reste **au-dessus de 0,59
à tous les décalages**, y compris à deux semaines : c'est le cycle journalier qui
se répète, pas une dépendance réelle. Aucun choix n'est possible là-dessus. Voir
`04b_acf_retrait.png` et les deux autres.

| Décalage (15 min) | ACF brute (méd.) | ACF résidu (méd.) |
|---|---:|---:|
| 1 (t−15 min) | 0,744 | **0,584** |
| 2 | 0,707 | 0,418 |
| 3 | 0,685 | 0,364 |
| 4 (t−1 h) | 0,673 | 0,340 |
| 96 (veille) | 0,631 | **−0,216** |
| 672 (semaine) | 0,629 | **−0,170** |
| 1344 (2 semaines) | 0,591 | −0,165 |

Sur le résidu, la structure apparaît : décroissance de 0,58 à 0,34 sur la
première heure, puis valeurs **négatives** aux décalages saisonniers. Le signe
négatif est attendu — MSTL a retiré les cycles, et le résidu porte la légère
sur-correction de la composante saisonnière. **Cela signifie que ces décalages
sont bien expliqués par la saisonnalité, pas qu'ils sont inutiles.**

La structure court terme s'effondre en changeant de maille : ACF résidu au
décalage 1 de **0,584** à 15 min, **0,148** à l'heure, **−0,149** au jour. Les
lags courts ne sont payants qu'à la maille fine.

### Proposition — croisement des deux lectures

Un ensemble d'arbres **ne décompose rien** : il ne connaîtra le cycle journalier
que si on lui fournit le décalage correspondant. Écarter le décalage 96 sous
prétexte que MSTL l'explique reviendrait à priver le modèle du cycle journalier.

Critère retenu : significatif sur ≥ 60 % des produits **et** (|ACF résidu| ≥ 0,10
**ou** |ACF brute| ≥ 0,30).

```yaml
features:
  lags_slots:
    15min: [1, 2, 3, 4, 96, 672, 1344]
    heure: [1, 24, 168]
    jour:  [1, 7, 14]
  rolling_windows:
    15min: [4, 24, 96, 672]
    heure: [3, 12, 24, 168]
    jour:  [7, 14]
```

| Maille | Décalage | ACF brute | ACF résidu | % signif. | Motif |
|---|---:|---:|---:|---:|---|
| 15min | 1, 2, 3, 4 | 0,74 → 0,67 | 0,58 → 0,34 | 100 % | structure court terme, la plus forte du panel |
| 15min | 96 | 0,631 | −0,216 | 100 % | cycle journalier |
| 15min | 672 | 0,629 | −0,170 | 100 % | cycle hebdomadaire |
| 15min | 1344 | 0,591 | −0,165 | 100 % | second cycle hebdo., confirme la stabilité du motif |
| heure | 1 | 0,346 | 0,148 | 100 % | valeur la plus récente |
| heure | 24 | 0,307 | **−0,234** | 100 % | cycle journalier |
| heure | 168 | 0,308 | −0,179 | 100 % | cycle hebdomadaire |
| jour | 1 | 0,360 | −0,149 | 67 % | veille |
| jour | 7 | 0,274 | **−0,265** | 100 % | même jour la semaine passée — le plus fort à cette maille |
| jour | 14 | 0,128 | −0,249 | 67 % | deux semaines |

**Écartés** : `heure 2` (ACF brute 0,294 < 0,30 et résidu 0,096 < 0,10),
`heure 3` (0,238 et 0,072), `jour 28` (résidu 0,049, significatif sur 33 % des
produits seulement). La fenêtre `jour 28` disparaît mécaniquement, les fenêtres
étant bornées par le décalage maximal retenu (14).

### ⚠️ Fuite de données — à verrouiller à l'étape 5.7

L'horizon étant t+1, **tous les décalages ≥ 1 sont légitimes** : au moment de
prévoir `y[t+1]`, `y[t]` est connue.

En revanche `y.rolling(4).mean()` **inclut l'instant courant** : la variable voit
la cible qu'elle sert à prédire. C'est la fuite la plus courante sur ce type de
projet et elle ne se manifeste que par des métriques anormalement bonnes. Forme
correcte :

```python
y.groupby("produit").shift(1).rolling(4).mean()   # ou rolling(..., closed="left")
```

Le `groupby` par produit est tout aussi obligatoire : sans lui la fenêtre déborde
d'un produit sur le suivant.

---

## 4.8 — Corrélations inter-produits

### a) Groupes corrélés

Corrélation de **Spearman** (les relations entre comptages intermittents n'ont
aucune raison d'être linéaires, et Pearson serait dictée par quelques journées
extrêmes). 33 produits retenus, volume ≥ 100. Voir `04b_correlations.png`.

**Cinq paires corrèlent à exactement 1,0000** — ce ne sont pas des produits
corrélés, ce sont les **deux jambes d'une même transaction** :

| Paire | Écart de volume |
|---|---:|
| `mobile to mobile` émission / réception | **2** sur 1 383 175 |
| `Micro Paiement - Paiement commerçant` émission / réception | 0 |
| `Paiement Commerçant` émission / réception | 0 |
| `Alimentation Détaillant` émission / réception | 0 |
| `Retrait Détaillant` émission / réception | 0 |

Autres liaisons fortes : `Micro Paiement` ↔ `Paiement Commerçant` (0,872),
`Paiment facture` ↔ `payement binga` (0,862), `versement propre` ↔ `versement
tiers` (0,837), `Alimentation carte Floussy Propre` ↔ `Paiment facture` (0,827)
et ↔ `payement binga` (0,803).

**Deux conséquences distinctes :**

1. **Variables croisées : sans intérêt pour les jambes.** Utiliser une jambe pour
   prédire l'autre en décalage n'apporte rien qu'un lag de la série elle-même
   n'apporte déjà. Pour les paires à 0,80–0,87 en revanche, une variable croisée
   décalée mérite d'être testée à l'étape 5.5.
2. **Évaluation : biais de double comptage.** Évaluer les deux jambes séparément
   revient à compter deux fois la même performance. Cinq paires sont concernées,
   dont la plus grosse du panel. **À trancher à l'étape 4.10.**

### b) Extournes — hypothèse NON confirmée

Corrélation croisée entre `Extourne` et chacun des 33 produits, décalages 0 à 20
jours. Voir `04b_croisee_extourne.png`.

Résultat : **corrélation maximale de 0,368** (`Paiment facture`, décalage 14) et
des courbes **plates** — amplitude de seulement 0,08 à 0,25 sur toute la plage de
décalages, sans pic identifiable.

Une extourne engendrée mécaniquement par un produit amont produirait une
corrélation nettement plus élevée et un maximum franc à une latence donnée. Trois
explications possibles, à départager côté métier : plusieurs produits amont à la
fois, une latence variable qui étale le signal, ou une agrégation journalière
trop grossière si la latence réelle se compte en heures.

La même analyse sur les autres produits `indeterminé` de volume ≥ 300 ne fait
apparaître aucune liaison exploitable.

**On ne peut donc pas conclure qu'`Extourne` doit être modélisé comme une
fonction d'un volume amont.** Le produit reste classé `non_previsible`.

### c) Renommages de libellé — aucun détecté

**5 paires évaluées (6 éteints × 12 naissants, après filtre de volume), 0 dans la
tolérance de ±15 jours.**

La plus proche est `Paiement Télecom` → `MINTROUTE` : **151 jours d'écart** et une
similarité de profil de **0,228** — très loin du ~1 attendu pour un même service.
Toutes les paires évaluées impliquent `Paiement Télecom`, seul produit éteint
dépassant le seuil de volume.

Le résultat négatif est documenté avec les paires les plus proches et leurs
chiffres plutôt qu'un tableau vide, seul moyen de le rendre vérifiable. Réserve :
un renommage avec **recouvrement** (les deux libellés actifs pendant la
transition) échapperait à cette méthode — mais rien dans les données ne le suggère.

---

## Questions ouvertes

1. **`Micro Paiement - Paiement commerçant` (×2) est éteint depuis octobre 2025**
   (−15,5 %/mois, dernier mois à 0,4 % du premier) alors que la session 4a le
   classait `previsible_15min`. Arrêt de service confirmé côté métier ? Si oui,
   il ne reste que 11 produits denses. Même question pour `Paiement Commerçant`
   ×2, arrêté le 8 octobre 2025.
2. **Les 5 paires de jambes émission/réception corrèlent à 1,0000.** Les évaluer
   séparément biaise la moyenne par produit. Un seul produit, ou deux ?
3. **Fenêtre d'entraînement** : glissante, variable de tendance, ou les deux ?
   La normalisation par produit entre en conflit avec l'objectif de comptage.
4. **Saisonnalité annuelle inaccessible** (573 jours). Faut-il construire des
   variables de mois/trimestre malgré tout, au risque qu'elles captent une
   tendance plutôt qu'une saison ?
5. **L'hypothèse des extournes est infirmée au pas journalier.** La retester au
   pas horaire, ou clore la question ?
6. **`Commerçant to commerçant` réalise 92 % de son volume en juillet 2026** et
   **`Alimentation carte Floussy Propre` croît de +59 %/mois.** Lancements de
   service, ou incidents de libellé ?
7. **12 des 28 ruptures sont des effets calendaires** (sortie du Ramadan
   principalement). Leur qualification définitive appartient à la sous-étape 4.7.

**Aucune décision n'est prise ici** : ni périmètre, ni variables, ni fenêtre
d'entraînement. `config/config.yaml` n'a pas été modifié.
