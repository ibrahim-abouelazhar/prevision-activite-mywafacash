# Finalisation de la modélisation — Sous-groupe C (Classe 1)

**Stage PFA Wafacash Maroc — prévision de l'activité MyWafacash multi-produits**

> **L'appartenance à la Classe 1 est déjà décidée.** Cette étape ne refait aucun
> triage : elle détermine l'architecture concrète de modélisation des 5 produits —
> combien de modèles, lesquels, à quelle maille, sur quel périmètre.

> **Le jeu de test n'a pas été ouvert.** `charger_test()` n'est appelé nulle part.
> Tout est mesuré sur les 4 plis officiels de `generer_plis()`, non modifiés.
> `config/config.yaml` n'a pas été modifié.

---

## 0. Résumé exécutif — la réponse en cinq lignes

Les 5 produits du sous-groupe C **sont déjà, dans `config.yaml`, exactement le
périmètre du LGBM horaire** (`maille_prevision.par_produit` → `heure`, et
`perimetre_entrainement["heure"] = "produits_servis"`). La question n'était donc
pas « quel nouveau modèle construire ? » mais « cette affectation, jamais
verrouillée par un test dédié, résiste-t-elle à la mesure ? ».

**Elle y résiste, et de façon nette :**

| Maille | Le modèle bat la meilleure baseline | Gain médian |
|---|---|---|
| **heure** | **5 / 5 produits** | **+6,1 %** |
| 15 min | **0 / 5 produits** | −46,4 % |

**Décision : les 5 produits forment un seul modèle global — le LGBM horaire
existant — sans aucun produit ajouté ni retiré.** Aucun nouveau modèle n'est
créé. Le nombre total de modèles ML de la Classe 1 reste **2**.

---

## 1. Contexte

### Architecture des 46 produits

| Classe | Effectif | Traitement |
|---|---:|---|
| **1 — ML adapté** | 20 | LightGBM |
| **2 — Règle / statistique** | 3 | règle calendaire, moyennes mobiles |
| **3 — Hors périmètre actuel** | 23 | exclusion documentée / zéro marqué |
| **TOTAL** | **46** | |

### La Classe 1 en trois sous-groupes

| Sous-groupe | Effectif | État avant cette étape |
|---|---:|---|
| **A** — LGBM 15 min | 13 | acquis, mesuré sur le test scellé (MASE 0,611) |
| **B** — maille 1 h | 2 | maille d'apprentissage retenue ; restitution 15 min à définir |
| **C** — **objet de cette étape** | **5** | maille de service **non verrouillée** |

Les 5 produits : `Virement émis vers un confrère`, `Virement émis vers AWB`,
`distribution cash express`, `resiliation`, `Alimentation carte Floussy Propre`.

### Ce qui était réellement ouvert

`reports/synthese_analyse_46_produits.ipynb` §12 le formule ainsi :
« **maille de service non verrouillée pour 5 produits de la classe 1** ». La
configuration les déclare à l'heure depuis le diagnostic automatique de
l'étape 4, et l'ablation 6c les a mesurés à cette maille — mais **aucun test
n'avait comparé la maille horaire à la maille 15 min pour ces produits**, ni
vérifié qu'ils forment un groupe homogène.

---

## 2. Les 5 produits

Développement seul (2025-01-01 → 2026-05-17, 502 jours, 48 192 créneaux/produit).

| Produit | Volume | Vol./jour | Densité 15 min | Densité heure | Densité jour | Var/Moy | Maille candidate |
|---|---:|---:|---:|---:|---:|---:|---|
| Virement émis vers AWB | 10 436 | 20,8 | 17,6 % | **47,4 %** | 100,0 % | 1,31 | heure |
| Virement émis vers un confrère | 10 159 | 20,2 | 17,0 % | **46,4 %** | 99,8 % | 1,31 | heure |
| resiliation | 8 883 | 17,7 | 13,8 % | **30,4 %** | 91,2 % | 1,47 | heure |
| distribution cash express | 5 032 | 10,0 | 8,8 % | **26,4 %** | 97,6 % | 1,36 | heure |
| Alimentation carte Floussy Propre | 4 541 | 9,0 | 6,9 % | **18,5 %** | 64,9 % | 1,70 | heure |

**Lecture.** Ces cinq produits occupent une **bande homogène et bien séparée** :

- densité 15 min de 6,9 % à 17,6 % — **tous sous le seuil de 20 %** du projet
  (`eda.previsibilite.part_creneaux_non_nuls_15min`) ;
- densité horaire de 18,5 % à 47,4 % — **au-dessus ou au voisinage du seuil** ;
- **var/moy de 1,31 à 1,70** — resserré, proche d'une Poisson, sans le moindre
  produit surdispersé. À comparer aux 13 denses, qui s'étalent de 1,53 à **269,6**.

C'est le premier argument de mutualisation : les cinq partagent le même régime de
dispersion, ce qui n'est le cas d'aucun autre regroupement du projet.

---

## 3. Résultats antérieurs — ce qui existe déjà et n'a pas été refait

| Produit | Signal identifié | Tests déjà réalisés | Résultat connu | Question restante |
|---|---|---|---|---|
| **Alimentation carte Floussy Propre** | croissance ×9,5 depuis sept. 2025, densité +69,7 % sur 60 j | `analyse_floussy_propre.md`, `test_floussy_propre.md` : **60 entraînements, 5 graines**, troncature d'historique (globale et produit seul), ratios, offset Poisson | **Aucun levier ne gagne.** Troncature FLOUSSY seul = identité exacte. Le vrai défaut est la compression de la queue, non l'extrapolation. Décision : LGBM conservé sans modification | maille de service |
| **Virement émis vers AWB** | densité horaire 47,4 % | ablation 6c (4 plis, 3 périmètres) | `produits_servis` : **gagne** sa baseline (gain/MM4s +0,060) | maille de service |
| **Virement émis vers un confrère** | densité horaire 46,4 % | ablation 6c | `produits_servis` : **gagne** (gain/MM4s +0,109) | maille de service |
| **resiliation** | densité horaire 30,4 % | ablation 6c | `produits_servis` : **gagne** (gain/MM4s +0,090) | maille de service |
| **distribution cash express** | densité horaire 26,4 % | ablation 6c | `produits_servis` : **égalise** (gain/MM4s +0,050) | maille de service |

**Acquis de 6c, non rejoué ici** — l'ablation de périmètre à l'heure donne un
classement franc, et c'est la décision **D-059** :

| périmètre | produits entraînés | produits au niveau de leur baseline | MAE non pondéré |
|---|---:|---:|---:|
| **`produits_servis`** | **5** | **5 / 5** | **0,659** |
| `tous_produits` | 40 | 1 / 5 | 0,772 |
| `tous_sauf_batch` | 38 | 0 / 5 | 1,387 |

> **Conséquence directe pour cette étape :** la question « faut-il élargir le
> périmètre d'entraînement horaire ? » **est déjà tranchée, par la négative.**
> Elle n'est pas rejouée. Ce qui restait ouvert est la maille, et l'ajout
> éventuel du sous-groupe B — deux questions que 6c ne posait pas.

Le diagnostic des résidus de 6b est également repris tel quel : à l'heure, la
**variance de Pearson vaut 1,188** — pratiquement l'espérance théorique sous
Poisson. C'est la raison pour laquelle la section 9 ne lance pas Tweedie.

---

## 4. Compatibilité des produits

### 4.1 — Structure intra-horaire : le test qui décide de la maille

Part du volume par position dans l'heure, heures ouvrées 08h-19h, référence plate
= 25,00 %. Test du χ² d'uniformité.

| Produit | HH:00 | HH:15 | HH:30 | HH:45 | Écart max | p-value | Uniforme ? |
|---|---:|---:|---:|---:|---:|---:|:---:|
| resiliation | 24,62 | 24,02 | 25,61 | 25,76 | 0,98 % | 0,065 | **oui** |
| Virement émis vers AWB | 25,47 | 24,08 | 24,58 | 25,87 | 0,92 % | 0,104 | **oui** |
| Virement émis vers un confrère | 25,01 | 24,59 | 24,65 | 25,75 | 0,75 % | 0,484 | **oui** |
| distribution cash express | 23,95 | 24,74 | 25,11 | 26,20 | 1,20 % | 0,209 | **oui** |
| Alimentation carte Floussy Propre | 25,37 | 24,72 | 24,38 | 25,53 | 0,62 % | 0,768 | **oui** |

**Les cinq produits sont statistiquement indiscernables de l'uniformité intra-horaire.**
C'est le résultat structurant de cette étape, et il vaut pour les cinq sans
exception.

Le contraste avec les 13 denses est total : `retrait` (p < 10⁻⁹),
`mobile to mobile` (p < 10⁻¹⁵⁰), `payement binga`, `CMI TO WALLET`… **12 des 13
produits denses rejettent l'uniformité**, souvent massivement. Les deux produits
du sous-groupe B, eux, sont uniformes (p = 0,862) — exactement comme le
sous-groupe C.

> **Interprétation.** Il n'y a **rien à apprendre sous l'heure** pour ces cinq
> produits : le quart d'heure où tombe une transaction est un tirage uniforme. Un
> modèle à 15 min ne peut donc qu'ajouter du bruit d'estimation sans contrepartie
> — ce que la section 5 confirme par la mesure.

### 4.2 — Profils horaires normalisés

Corrélation de Pearson entre profils horaires (24 points, normalisés à somme 1) :

| | Vir. confrère | Vir. AWB | distrib. CE | resiliation | Floussy |
|---|---:|---:|---:|---:|---:|
| **Virement émis vers un confrère** | 1,000 | 0,915 | 0,896 | 0,779 | 0,953 |
| **Virement émis vers AWB** | 0,915 | 1,000 | 0,928 | 0,815 | 0,929 |
| **distribution cash express** | 0,896 | 0,928 | 1,000 | 0,879 | 0,931 |
| **resiliation** | 0,779 | 0,815 | 0,879 | 1,000 | 0,751 |
| **Alimentation carte Floussy Propre** | 0,953 | 0,929 | 0,931 | 0,751 | 1,000 |

Toutes les corrélations sont **≥ 0,75**, la médiane est de 0,92. `resiliation`
est le membre le plus atypique (0,75-0,88) — voir §4.3.

Contre les autres groupes (médiane du profil du groupe) :

| Produit | corr. vs 13 denses | corr. vs sous-groupe B |
|---|---:|---:|
| distribution cash express | +0,962 | +0,945 |
| Alimentation carte Floussy Propre | +0,961 | +0,938 |
| Virement émis vers AWB | +0,924 | +0,904 |
| Virement émis vers un confrère | +0,912 | +0,904 |
| resiliation | +0,742 | +0,741 |

> ⚠️ **La corrélation de profil ne suffit pas à justifier un modèle global**, et
> ce tableau l'illustre : les 5 produits corrèlent **autant avec les 13 denses**
> qu'entre eux. Si la corrélation décidait, il faudrait tout fusionner — or
> l'ablation 6c montre que fusionner **dégrade** (5/5 → 1/5). La compatibilité
> qui compte ici est celle de la **densité, de la dispersion et de la maille**,
> pas celle de la forme moyenne.

### 4.3 — Profil hebdomadaire (% du volume, 0 = lundi)

| Produit | Lun | Mar | Mer | Jeu | Ven | Sam | Dim |
|---|---:|---:|---:|---:|---:|---:|---:|
| Virement émis vers un confrère | 19,1 | 15,4 | 16,4 | 14,3 | 14,2 | 12,4 | 8,2 |
| Virement émis vers AWB | 16,7 | 15,4 | 15,4 | 14,6 | 15,9 | 13,9 | 8,1 |
| distribution cash express | 18,0 | 15,8 | 17,6 | 15,8 | 15,2 | 13,6 | **3,9** |
| resiliation | 17,5 | 16,6 | 17,8 | 17,8 | 18,8 | 10,9 | **0,6** |
| Alimentation carte Floussy Propre | 14,8 | 14,3 | 14,1 | 16,1 | 14,2 | 16,4 | 10,0 |
| *médiane des 13 denses* | *14,1* | *14,8* | *15,3* | *14,8* | *15,6* | *17,1* | *8,0* |

Deux traits distinguent le sous-groupe C des denses : un **profil décroissant du
lundi au dimanche** (les denses culminent le samedi), et une **fermeture
dominicale marquée** pour `resiliation` (0,6 %) et `distribution cash express`
(3,9 %). Ce sont des produits à logique **de guichet ouvré**, là où les denses
suivent la fréquentation client.

`resiliation` est le produit le plus « ouvré » du lot — d'où sa moindre
corrélation horaire. Ce n'est pas une incompatibilité : c'est la variable
`jour_semaine`, déjà présente dans le jeu, qui porte cette différence, et le
modèle global la capte via `produit` en catégorielle native.

### 4.4 — Évaluabilité par pli

Volume de validation par pli (56 jours chacun) :

| Produit | Pli 1 | Pli 2 | Pli 3 | Pli 4 |
|---|---:|---:|---:|---:|
| Virement émis vers un confrère | 1 428 | 1 275 | 1 251 | 1 122 |
| resiliation | 1 118 | 1 276 | 1 165 | 914 |
| Virement émis vers AWB | 933 | 869 | 1 052 | 1 483 |
| distribution cash express | 495 | 471 | 675 | 905 |
| Alimentation carte Floussy Propre | 253 | 598 | 1 073 | **2 396** |

Densité horaire par pli (%) :

| Produit | Pli 1 | Pli 2 | Pli 3 | Pli 4 |
|---|---:|---:|---:|---:|
| Virement émis vers un confrère | 51,0 | 46,4 | 51,0 | 47,0 |
| Virement émis vers AWB | 41,3 | 38,5 | 43,6 | 47,1 |
| resiliation | 32,8 | 33,0 | 28,6 | 29,4 |
| distribution cash express | 24,6 | 23,2 | 29,5 | 38,2 |
| **Alimentation carte Floussy Propre** | **15,8** | **28,9** | **43,5** | **63,0** |

**Les 5 produits sont actifs dans les 4 plis** — contrairement aux produits de la
Classe 3, dont 10 n'ont d'activité que dans un seul pli. Ils sont donc évaluables
par le protocole officiel.

**Une réserve nommée :** `Alimentation carte Floussy Propre` **quadruple sa
densité du pli 1 au pli 4**. Ses quatre plis ne mesurent pas la même série, comme
`analyse_floussy_propre.md` §11 l'a établi. Ses chiffres moyennés sur 4 plis sont
donc à lire avec prudence — mais son verdict de maille (§5) est **identique aux
quatre autres**, et cohérent pli par pli, ce qui le rend robuste à cette réserve.

---

## 5. Choix de la maille — l'expérience décisive

### 5.1 — Protocole

Deux modèles, plis officiels, hyperparamètres figés de `config.yaml`, graine 42,
arrêt anticipé sur le pli en cours :

- **maille heure** : les 5 produits, périmètre `produits_servis` (configuration actuelle) ;
- **maille 15 min** : les mêmes 5 produits, prédits par le modèle 15 min.

Comparés à leurs **5 baselines officielles**, calculées à chaque maille sur les
mêmes plis (`α` du lissage ajusté sur l'entraînement seul).

> **Point de méthode.** Les MAE de deux mailles **ne sont pas comparables
> directement** : une erreur par créneau de 15 min et une erreur par heure ne
> portent pas sur la même quantité. La comparaison honnête est le **gain relatif
> contre la meilleure baseline de la même maille**, qui est sans dimension.

### 5.2 — Résultat

| Produit | Maille | MAE modèle | Meilleure baseline | MAE baseline | **Gain** |
|---|---|---:|---|---:|---:|
| Virement émis vers un confrère | **heure** | 0,8110 | moyenne_mobile_4s | 0,9126 | **+11,1 %** |
| | 15 min | 0,3447 | **zero** | 0,2355 | −46,4 % |
| Virement émis vers AWB | **heure** | 0,7580 | zero | 0,8067 | **+6,0 %** |
| | 15 min | 0,3115 | **zero** | 0,2017 | −54,4 % |
| resiliation | **heure** | 0,5625 | moyenne_mobile_4s | 0,6296 | **+10,7 %** |
| | 15 min | 0,2611 | **zero** | 0,2083 | −25,3 % |
| Alimentation carte Floussy Propre | **heure** | 0,6740 | moyenne_mobile_4s | 0,7177 | **+6,1 %** |
| | 15 min | 0,2770 | **zero** | 0,2007 | −38,0 % |
| distribution cash express | **heure** | 0,4687 | zero | 0,4736 | **+1,0 %** |
| | 15 min | 0,2008 | **zero** | 0,1185 | −69,5 % |

| Maille | Bat la meilleure baseline | Gain médian |
|---|---|---:|
| **heure** | **5 / 5** | **+6,1 %** |
| 15 min | **0 / 5** | −46,4 % |

### 5.3 — Le piège du zéro, et pourquoi la MAE brute trompe

À 15 minutes, la MAE du modèle (0,20 à 0,34) est **numériquement plus basse**
qu'à l'heure (0,47 à 0,81). Lue seule, elle suggérerait que 15 min est meilleur.
**C'est faux, et c'est exactement l'artefact d'abstention documenté au §8 de la
synthèse générale** : à 15 min la meilleure baseline devient le **prédicteur
zéro** pour les 5 produits, parce que 82 % à 93 % des créneaux sont vides. Le
modèle perd contre lui de 25 % à 69 %.

Autrement dit : **à 15 minutes, ne rien prédire du tout est meilleur que le
modèle.** C'est le critère que ce projet a posé pour écarter `Paiement Vignette`
et `Retrait Détaillant`, et il s'applique ici avec la même force.

À l'heure, le zéro cesse d'être compétitif sur 3 des 5 produits, et le modèle
bat la **barre métier `moyenne_mobile_4s` sur les 5** (+1,2 % à +11,1 %).

> ### Décision de maille : **1 heure en apprentissage, pour les 5 produits.**
> Verdict unanime, obtenu sur le même protocole que celui qui a fixé la maille du
> sous-groupe B. La configuration actuelle est **confirmée par la mesure**, et non
> plus seulement héritée du diagnostic automatique.

### 5.4 — Maille de service et restitution

| Produit | Maille d'apprentissage | Maille de service | Méthode de restitution |
|---|---|---|---|
| Virement émis vers un confrère | **1 h** | 1 h — 15 min envisagée | **clé uniforme (÷4), justifiée** |
| Virement émis vers AWB | **1 h** | 1 h — 15 min envisagée | **clé uniforme (÷4), justifiée** |
| distribution cash express | **1 h** | 1 h — 15 min envisagée | **clé uniforme (÷4), justifiée** |
| resiliation | **1 h** | 1 h — 15 min envisagée | **clé uniforme (÷4), justifiée** |
| Alimentation carte Floussy Propre | **1 h** | 1 h — 15 min envisagée | **clé uniforme (÷4), justifiée** |

**Ce point était « à définir » ; il ne l'est plus.** Test de désagrégation, profil
appris **sur l'entraînement de chaque pli seulement** (anti-fuite), appliqué à un
**oracle horaire** — de sorte que seul le coût de la désagrégation est mesuré :

| Produit | MAE clé uniforme | MAE profil appris | Gain du profil |
|---|---:|---:|---:|
| Alimentation carte Floussy Propre | 0,2090 | 0,2107 | **−0,53 %** |
| Virement émis vers AWB | 0,2317 | 0,2315 | +0,04 % |
| Virement émis vers un confrère | 0,2569 | 0,2578 | **−0,33 %** |
| distribution cash express | 0,1418 | 0,1422 | **−0,28 %** |
| resiliation | 0,1789 | 0,1780 | +0,48 % |

Pli par pli, le gain oscille entre −1,20 % et +1,03 % **sans signe stable**.

> **Conclusion.** Apprendre un profil intra-horaire n'apporte rien et coûte
> parfois — exactement ce que le χ² d'uniformité du §4.1 prédisait. **La clé
> uniforme (÷4) est la méthode de restitution recommandée**, et c'est une
> recommandation *démontrée*, pas une méthode inventée faute de mieux.
>
> **Réserve :** ce test isole le coût de la désagrégation en supposant le total
> horaire connu. Il ne mesure pas la performance de bout en bout (modèle + clé)
> contre les baselines à 15 min ; §5.2 montre d'ailleurs que le modèle y perd
> contre le zéro. La restitution à 15 min est donc **techniquement fondée mais
> métier-dépendante** : elle ne doit être servie que si le besoin opérationnel
> l'exige, et présentée comme une ventilation, non comme une prévision à 15 min.

---

## 6. Construction des groupes de modèles

Quatre options ont été instruites, pas supposées.

### OPTION A — rejoindre le LGBM 15 min

**Testée réellement** : périmètre d'entraînement porté à 18 produits (13 denses +
les 5), contre le témoin à 13. *(La configuration n'a pas été modifiée : le
périmètre a été surchargé sur une copie mémoire.)*

Non-régression sur les 13 denses :

| Indicateur | Valeur |
|---|---:|
| Δ MAE médian | **−0,096 %** |
| Δ MAE moyen | +0,017 % |
| Δ MAE max | +3,77 % (`versement tiers`) |
| Produits dégradés de plus de 1 % | **1 / 13** |

Sur les 5 eux-mêmes, l'entraînement élargi *améliore* leur MAE 15 min
(−7,4 % `distribution cash express`, −7,1 % `resiliation`, −4,8 % `Floussy`).

> ### ❌ **Option A rejetée** — mais **pas** pour cause de régression.
> La non-régression passe. Le motif du rejet est ailleurs et il est dirimant :
> **à 15 minutes, le modèle perd contre le prédicteur zéro sur les 5 produits**
> (§5.2), quel que soit le périmètre d'entraînement. Améliorer une MAE qui reste
> battue par « ne rien prédire » ne rend pas la maille défendable.

### OPTION B — rejoindre le LGBM horaire

C'est la configuration **déjà en place** : `maille_prevision` affecte les 5 à
`heure`, et `perimetre_entrainement["heure"] = "produits_servis"` fait que ces
5 produits **sont** le périmètre d'entraînement du modèle horaire.

> ### ✅ **Option B retenue.** 5/5 contre leur meilleure baseline, +6,1 % de gain
> médian, arrêt anticipé sain (171 à 229 itérations sur les 4 plis), ratio de
> volume de 0,88 à 1,03, biais de −0,068 à +0,020.

### OPTION C — nouveau groupe : sous-groupe C + sous-groupe B

Testée : les 5 + `Paiement Commerçant emission` / `réception` entraînés ensemble
à l'heure.

Effet sur les 5 : **strictement nul** (−0,52 % à +0,14 %, dans le bruit).

Effet sur les 2 produits du sous-groupe B — **c'est le point rédhibitoire** :

| Produit | Pli | MAE | **Ratio de volume** |
|---|---:|---:|---:|
| Paiement Commerçant emission | 1 | 0,195 | 1,25 |
| | 2 | 0,027 | **2,74** |
| | 3 | 0,008 | **10,01** |
| | 4 | 0,006 | **8,4 × 10⁹** |

Le ratio de volume **diverge de neuf ordres de grandeur** au pli 4. La cause est
connue et documentée (`triage_produits_restants.md`, §c de 6c) : ces deux
produits sont en **extinction** — volume réel nul en fin de développement
(9,2/jour sur les 3 premiers mois, **0,0** sur les 3 derniers). Le modèle global,
tiré par les 5 produits actifs, continue de leur prédire un volume ; la MAE reste
minuscule (0,006) parce que la cible est nulle, mais le ratio explose.

> ### ❌ **Option C rejetée.** Elle n'apporte rien aux 5 et produit sur les 2
> autres une prévision dont le ratio de volume est ininterprétable. La MAE seule
> l'aurait déclarée acceptable (0,006 !) — c'est précisément le garde-fou de
> volume du projet qui l'écarte.
>
> **Ce résultat n'est pas une décision sur le sous-groupe B** : il dit seulement
> que **fusionner B et C est une mauvaise idée**, pas ce que B doit devenir. Le
> comportement observé (extinction) confirme en revanche la réserve déjà portée
> au dossier sur ces deux produits.

### OPTION D — 5 modèles individuels

**Non retenue, et jamais sérieusement en jeu.** Aucun élément ne la motive :

- les 5 partagent la maille, la bande de densité (6,9-17,6 % à 15 min), le régime
  de dispersion (var/moy 1,31-1,70) et l'uniformité intra-horaire ;
- le modèle global est déjà **le meilleur des trois périmètres testés en 6c** ;
- le partage via `produit` en catégorielle native laisse au modèle la latitude de
  différencier `resiliation` (le plus atypique) sans le séparer ;
- 5 modèles multiplieraient par 5 le coût d'exploitation pour un bénéfice nul et
  priveraient les produits les plus creux (`Floussy`, `distribution cash express`)
  de la forme apprise sur les plus denses du groupe.

> **Rappel de la consigne, respecté :** « Ne jamais choisir D simplement parce
> qu'un produit est différent. »

### Groupes retenus

| Groupe | Produits | Maille apprentissage | Modèle |
|---|---:|---|---|
| **A** | 13 | 15 min | LGBM 15 min Poisson (existant, inchangé) |
| **B** | 2 | 1 h | LGBM horaire — *statut propre, hors périmètre de cette étape* |
| **C** | **5** | **1 h** | **LGBM horaire existant — les 5 sont son périmètre** |

---

## 7. Test d'intégration et non-régression

**Aucun produit n'est ajouté à un modèle existant** : la décision retenue est la
configuration en place. Il n'y a donc **rien à faire régresser**.

Les tests de non-régression ont néanmoins été exécutés pour les options
*envisagées*, et c'est ce qui rend leur rejet défendable :

| Option | Produits testés | Non-régression | Verdict |
|---|---|---|---|
| **A** (15 min, train 18) | 13 denses | ✅ passe (médiane −0,10 %) | ❌ rejetée sur le **critère baseline** |
| **C** (heure, 5+2) | 2 du sous-groupe B | ❌ **échoue** (ratio de volume 8,4×10⁹) | ❌ rejetée |
| **B** (retenue) | — | sans objet | ✅ retenue |

---

## 8. LightGBM — les tests réellement exécutés

Quatre campagnes d'entraînement, **16 entraînements au total**, tous sur les
4 plis officiels avec les hyperparamètres figés de `config.yaml` et la graine 42 :

| Variante | Maille | Produits entraînés | Itérations (plis 1-4) |
|---|---|---:|---|
| V1 — référence | heure | 5 | 171 / 204 / 206 / 229 |
| V2 — les 5 prédits à 15 min | 15 min | 13 | 451 / 471 / 1703 / 1171 |
| V4 — 5 + sous-groupe B | heure | 7 | 232 / 210 / 254 / 247 |
| Option A — train élargi | 15 min | **18** | 425 / 580 / 1209 / 1380 |

Plus un témoin à 13 produits, et le test de désagrégation (sans ML).

**Aucun réglage d'hyperparamètre n'a été effectué.** Conformément à la consigne,
ni XGBoost, ni DeepAR, ni Optuna n'ont été lancés — l'étape 7 ayant déjà mesuré
que l'apport d'Optuna à l'heure est de **+0,49 %**, deux ordres de grandeur sous
la dispersion inter-plis (D-061).

---

## 9. Poisson vs Tweedie — non lancé, et voici pourquoi

La consigne autorise ce test « seulement si le produit/groupe possède une
structure justifiant cette comparaison ». **Elle n'existe pas ici**, et le projet
l'a déjà mesuré deux fois :

1. **Diagnostic de résidus 6b** — à la maille heure, la variance de Pearson vaut
   **1,188**, contre 1,000 attendu sous Poisson. Le rapport 6b conclut
   textuellement : « À cette maille, **rien ne plaide pour Tweedie**. »
   *(À titre de contraste, c'est 30,9 à 15 minutes — là où la question se posait.)*
2. **Le var/moy des 5 produits** mesuré au §2 s'échelonne de **1,31 à 1,70** — le
   régime le plus proche de Poisson de tout le catalogue.
3. **Balayage complet déjà réalisé** — `comparaison_objectifs_poisson_tweedie.md`
   a balayé `p` sur 11 fenêtres : le gain de MAE de Tweedie est un **écrasement
   vers zéro**, avec un biais dégradé pour **tout** `p`. Verdict B, levier fermé.

> **Décision : Poisson conservé.** Lancer Tweedie ici reviendrait à rejouer une
> expérience déjà tranchée, sur la maille où l'argument est le plus faible.

---

## 10. Résultats finaux

| Produit | Groupe | Maille appr. | Maille service | Modèle | Features principales | Performance (4 plis) | Décision |
|---|---|---|---|---|---|---|---|
| **Virement émis vers un confrère** | C | 1 h | 1 h (15 min ÷4) | LGBM horaire Poisson | `moy_meme_creneau_28j`, `lag_168`, `lag_1`, `moy_168` | MAE 0,811 · **+11,1 %** vs MM4s · ratio vol. 0,99 | **LGBM horaire, inchangé** |
| **Virement émis vers AWB** | C | 1 h | 1 h (15 min ÷4) | LGBM horaire Poisson | idem | MAE 0,758 · **+6,0 %** vs zero · ratio vol. 1,03 | **LGBM horaire, inchangé** |
| **resiliation** | C | 1 h | 1 h (15 min ÷4) | LGBM horaire Poisson | idem + `jour_semaine` | MAE 0,563 · **+10,7 %** vs MM4s · ratio vol. 0,98 | **LGBM horaire, inchangé** |
| **distribution cash express** | C | 1 h | 1 h (15 min ÷4) | LGBM horaire Poisson | idem | MAE 0,469 · **+1,0 %** vs zero · ratio vol. 0,98 | **LGBM horaire, inchangé** ⚠️ marge faible |
| **Alimentation carte Floussy Propre** | C | 1 h | 1 h (15 min ÷4) | LGBM horaire Poisson | idem | MAE 0,674 · **+6,1 %** vs MM4s · ratio vol. 0,88 | **LGBM horaire, inchangé** ⚠️ régime croissant |

**Périmètre d'entraînement, pour les cinq :** `produits_servis` — les 5 produits
du sous-groupe C, et eux seuls (D-059).

**Variables :** les 43 du jeu horaire, inchangées. La ventilation par famille
mesurée en 6b à cette maille : fenêtres 48,8 % · décalages 33,0 % · temporelles
14,4 % · `produit` 2,2 % · calendaires 1,7 %. La part non nulle de `produit`
(2,2 %, contre 0,03 % à 15 min) est la trace mesurable de ce que le modèle global
**différencie** effectivement les 5 produits tout en partageant sa structure.

**Cible et objectif :** `nb_transactions` par (produit, heure) ; objectif
`poisson` ; horizon t+1.

**Adaptations du pipeline :** **aucune.** C'est un résultat, pas une omission.

---

## 11. Architecture finale

```
                             CLASSE 1 — ML ADAPTE
                                (20 produits)
                                      |
                 +--------------------+--------------------+
                 |                                         |
                 v                                         v
          MODELE 1 : LGBM 15 min                    MODELE 2 : LGBM horaire
          objectif poisson                          objectif poisson
          perimetre = produits_servis               perimetre = produits_servis
                 |                                         |
        +--------+--------+                    +-----------+-----------+
        |                 |                    |                       |
        v                 v                    v                       v
   Sous-groupe A     (rien d'autre)      Sous-groupe C           Sous-groupe B
   13 produits                           5 produits              2 produits
   maille service                        maille service          maille service
   15 min                                1 h (15 min = ÷4)       1 h (restit. a definir)
                                                                 [statut propre,
   retrait                               Virement emis            hors perimetre
   versement propre                        vers un confrere       de cette etape]
   versement tiers                       Virement emis
   mobile to mobile em./rec.               vers AWB              Paiement Commercant
   mobile to mobile em./rec. Confrere     resiliation              emission
   CMI TO WALLET                         distribution             Paiement commercant
   Paiment facture                         cash express             reception
   payement binga                        Alimentation carte
   emission cash express                   Floussy Propre
   Micro Paiement - Pmt com. em./rec.
```

> **Nombre de modèles ML nécessaires : 2.** Le sous-groupe C **n'en ajoute
> aucun** — il occupe le modèle horaire qui existait déjà et dont il constituait
> déjà le périmètre d'entraînement.

---

## 12. Limites

| Limite | Portée |
|---|---|
| **`distribution cash express` : marge très faible** | +1,0 % seulement contre le prédicteur zéro. C'est le membre le plus fragile du groupe ; sa décision tient, mais elle n'est pas démontrée au sens statistique |
| **`Alimentation carte Floussy Propre` : régime non stabilisé** | densité horaire ×4 du pli 1 au pli 4 ; ses 4 plis ne mesurent pas la même série. Le verdict de maille est cohérent pli par pli, mais la performance moyennée est dominée par le pli 4. Conclusions valables **jusqu'au 2026-05-17** |
| **Peu d'écarts statistiquement établis** | rappel de la synthèse générale : à l'heure, **1 écart sur 5** dépasse l'écart-type inter-plis. Les gains sont tous positifs et unanimes, mais peu sont *démontrés* individuellement |
| **Restitution 15 min non testée de bout en bout** | la clé uniforme est validée **contre un oracle horaire**. La chaîne complète (modèle horaire + clé) n'a pas été comparée aux baselines 15 min ; §5.2 suggère qu'elle y perdrait contre le zéro |
| **4 plis, arrêt anticipé sur le pli évalué** | la métrique de validation est légèrement optimiste. Les chiffres publiables devraient venir d'un backtesting glissant, comme à l'étape 10 pour la maille 15 min — non refait ici |
| **Le test scellé n'est pas ouvert** | aucune de ces performances n'est une performance de test. Le sous-groupe C **n'a jamais été évalué sur le test scellé**, contrairement au sous-groupe A |
| **Option C : conclusion asymétrique** | le rejet est fondé sur le comportement des 2 produits du sous-groupe B, dont l'extinction est un fait indépendant de cette étude |
| **Hypothèse de stationnarité du protocole** | les plis à origine glissante supposent une série localement stationnaire — hypothèse violée par `Floussy Propre` |

---

## 13. Conclusion

**1. Combien de modèles ML avons-nous finalement ?**
**Deux.** Le LGBM 15 min et le LGBM horaire. Le sous-groupe C n'en crée aucun.

**2. Quels produits appartiennent à chaque modèle ?**
- *Modèle 1 (15 min)* : les 13 produits denses du sous-groupe A.
- *Modèle 2 (heure)* : les **5 produits du sous-groupe C**. Le sous-groupe B
  relève d'une décision distincte, que cette étape n'avait pas mandat de prendre
  — elle établit seulement qu'il ne doit **pas** être fusionné avec C.

**3. Quelle est la maille d'apprentissage ?**
**1 heure** pour les 5, confirmée par la mesure : 5/5 contre leur meilleure
baseline à l'heure, 0/5 à 15 min.

**4. Quelle est la maille de service ?**
**1 heure**, avec restitution 15 min possible **par clé uniforme (÷4)** — méthode
désormais *démontrée* (les 5 produits sont uniformes intra-heure, p = 0,065 à
0,768 ; le profil appris n'apporte rien).

**5. Quel périmètre d'entraînement est utilisé ?**
`produits_servis` : les 5 produits du sous-groupe C, et eux seuls. L'ablation 6c
avait déjà écarté `tous_produits` (1/5) et `tous_sauf_batch` (0/5) ; cette étape
écarte en plus l'ajout du sous-groupe B.

**6. Pourquoi cette architecture est-elle préférable à un modèle par produit ?**
Parce que les 5 produits partagent tout ce qui compte pour le forecasting — la
maille, la bande de densité (6,9-17,6 % à 15 min), le régime de dispersion
(var/moy 1,31-1,70, tous quasi-Poisson) et l'uniformité intra-horaire — et
diffèrent seulement par ce que `produit` en variable catégorielle native suffit à
porter (2,2 % du gain à cette maille). Cinq modèles séparés quintupleraient le
coût d'exploitation, priveraient les deux produits les plus creux de la forme
apprise sur les trois plus denses, et ne corrigeraient aucun défaut mesuré.

> ### En une phrase
> **Le sous-groupe C n'appelle pas un nouveau modèle : il appelle la confirmation
> mesurée d'une affectation qui n'avait jamais été testée — et cette confirmation
> est unanime sur les cinq produits.**

---

## Annexe — Conformité

| Contrôle | État |
|---|---|
| `charger_test()` appelé | **non**, jamais |
| Test scellé ouvert | **non** |
| `generer_plis()` modifié | **non** — plis officiels utilisés tels quels |
| `config/config.yaml` modifié | **non** (Option A a surchargé une **copie mémoire**) |
| Code officiel (`src/`) modifié | **non** |
| Absence de fuite | `assert max(train) < min(validation)` à chaque pli ; profil de restitution appris sur le train seul ; baselines avec `α` ajusté sur le train seul |
| Scripts d'expérience | `_exp_sgC/`, hors dépôt |

### Reproductibilité

```bash
python _exp_sgC/a1_compat.py        # compatibilite structurelle, uniformite intra-horaire
python _exp_sgC/a2_integration.py   # variantes V1 / V2 / V3 / V4
python _exp_sgC/a3_restitution.py   # cout de la desagregation 1h -> 15 min
python _exp_sgC/a4_baselines.py     # barre metier aux deux mailles
python _exp_sgC/a5_optionA.py       # Option A reelle (train 18 vs 13)
```

Graine 42. Exports CSV dans `_exp_sgC/`. Non versionnés.
