# Analyse — Annulation cash express

Session **COMPRENDRE → ANALYSER** uniquement. Aucun entraînement, aucune décision
finale, aucun fichier officiel modifié, `charger_test()` jamais appelé.

Périmètre des chiffres : **jeu de développement seul** (`echantillon == "train"`),
soit 2025-01-15 → 2026-05-17, 487 jours × 96 créneaux = 46 641 créneaux.
Les 207 créneaux marqués `donnee_suspecte` sont des `NaN` : ils sont exclus des
corrélations et des densités, jamais comptés comme des zéros.

> Note de cadrage : le triage annonçait 1 620 transactions, 502 jours et 81,7 % de
> jours actifs sur l'axe reconstruit complet. Sur le développement effectif du
> produit (début au 2025-01-15) on lit **1 542 transactions, 487 jours, 81,5 %**.
> L'écart ne change aucune conclusion ; il est signalé pour la traçabilité.

---

## 1. Objectif

Vérifier si une prévision meilleure que les baselines est réellement possible à
15 min, 1 heure ou 1 jour — sans considérer comme acquise la conclusion du triage
(« maille jour, lag journalier exploitable »).

---

## 2. Diagnostic général

| Indicateur | Valeur |
|---|---:|
| Volume total (dév.) | 1 542 |
| Première transaction | 2025-01-16 |
| Dernière transaction | 2026-05-13 |
| Jours observés | 487 |
| Jours actifs | 397 |
| Part de jours actifs | **81,5 %** |
| Créneaux 15 min actifs | 1 383 |
| Densité 15 min | **2,98 %** |
| % de zéros 15 min | 97,02 % |
| Moyenne 15 min | 0,033 |
| Médiane 15 min | 0 |
| Maximum 15 min | **6** |
| Quantiles 15 min (50/75/90/95/99 %) | 0 / 0 / 0 / 0 / **1** |
| Variance 15 min | 0,040 |
| Variance / moyenne 15 min | **1,21** |
| Moyenne conditionnelle (y > 0) | **1,115** |
| Médiane conditionnelle (y > 0) | **1** |
| Moyenne / jour | 3,17 |
| Médiane / jour | 2 |
| Maximum / jour | 20 |
| Créneaux suspects (NaN) | 207 |

**Lecture.** Le fait dominant est la moyenne conditionnelle : quand un créneau
15 min est actif, il contient **1,11 transaction**. Le maximum absolu sur 46 641
créneaux est 6. La cible à 15 min est donc, à 97 %, un zéro et, pour l'essentiel du
reste, un **1**. Un créneau à 2 ou plus est déjà rare.

Comparaison utile avec les produits déjà étudiés :

| | Annulation cash express | Extourne | 13 produits denses |
|---|---:|---:|---|
| Var/moy 15 min | **1,21** | 54,6 | ≫ 1 |
| Max 15 min | **6** | 219 | centaines |
| Part du créneau de pic | 0,51 | 0,82 | — |
| Régularité du slot de pic | 3,8 % | 39,6 % | — |

Le var/moy de 1,21 est proche de 1, c'est-à-dire de la **loi de Poisson pure**.
C'est le résultat central du diagnostic : contrairement à Extourne (var/moy = 54,6,
signature d'un batch), Annulation cash express ne présente **aucune sur-dispersion**
à 15 min. Une variable de Poisson d'espérance 0,033 est un processus dont la
variance *est* la moyenne : il n'y a rien dans sa variabilité qui ne soit du bruit
d'arrivée.

---

## 3. Intermittence

| Indicateur | 15 min | Jour |
|---|---:|---:|
| ADI (intervalle moyen entre non-zéros) | 29,0 | **1,21** |
| CV² des valeurs non nulles | 0,117 | 0,689 |

Classification de Syntetos-Boylan (seuils usuels ADI = 1,32 ; CV² = 0,49) :

- **à 15 min** : ADI = 29 ≫ 1,32 et CV² = 0,12 < 0,49 → **intermittent** (« erratic »
  exclu, la taille des événements ne varie presque pas — pour cause, elle vaut 1) ;
- **au jour** : ADI = 1,21 < 1,32 → **non intermittent, série quasi continue**.

Autres mesures :

| Indicateur | Valeur |
|---|---:|
| Transactions par jour actif | 3,88 |
| Créneaux actifs par jour actif | **3,48** |
| Transactions par créneau actif | 1,11 |
| Séquences de zéros au jour | 59 |
| Longueur maximale d'une séquence de zéros | **5 jours** |
| Longueur moyenne | 1,53 jour |
| Distribution (1 j / 2 j / 3 j / 4 j / 5 j) | 41 / 9 / 6 / 2 / 1 |

**Les 18,5 % de jours inactifs ne sont pas des trous aléatoires, mais ce n'est pas
non plus une vraie structure exploitable.** Ils sont partiellement structurés par le
jour de la semaine :

| Jour | Lun | Mar | Mer | Jeu | Ven | Sam | **Dim** |
|---|---:|---:|---:|---:|---:|---:|---:|
| Part de jours inactifs | 17,4 % | 11,6 % | 8,6 % | 17,1 % | 15,7 % | 27,1 % | **31,9 %** |

Le dimanche est presque quatre fois plus souvent inactif que le mercredi. Mais
l'amplitude reste modeste : même le dimanche, deux jours sur trois sont actifs. Le
plus long silence de tout l'historique est de **5 jours** — il n'y a ni dormance, ni
extinction, ni reprise après silence. Le produit fonctionne **tous les jours** ; son
intensité est simplement si faible que l'aléa de Poisson produit des zéros.

C'est le point à retenir : les zéros ne signalent pas une fermeture, ils sont
`P(Poisson(3,17) = 0) ≈ 4 %` au jour — sauf que le niveau réel varie de 1,3 à 7,5
selon le mois, et à un niveau de 1,3 la probabilité de zéro monte à 27 %. **Les jours
inactifs sont une conséquence mécanique du niveau bas, pas un phénomène propre.**

---

## 4. Évolution temporelle

Volume et intensité mensuels :

| Mois | Volume | Jours actifs / jours | Moy/j |
|---|---:|---:|---:|
| 2025-01 (partiel) | 43 | 12 / 17 | 2,53 |
| 2025-02 | 84 | 23 / 28 | 3,00 |
| 2025-03 | 61 | 18 / 31 | 1,97 |
| 2025-04 | 55 | 21 / 30 | 1,83 |
| 2025-05 | 44 | 19 / 31 | 1,42 |
| 2025-06 | 44 | 20 / 30 | 1,47 |
| 2025-07 | 116 | 27 / 30 | 3,87 |
| 2025-08 | 40 | 20 / 31 | **1,29** |
| 2025-09 | 87 | 27 / 30 | 2,90 |
| 2025-10 | 173 | 30 / 31 | 5,58 |
| **2025-11** | **225** | **30 / 30** | **7,50** |
| 2025-12 | 168 | 30 / 31 | 5,42 |
| 2026-01 | 121 | 30 / 31 | 3,90 |
| 2026-02 | 60 | 23 / 28 | 2,14 |
| 2026-03 | 68 | 26 / 31 | 2,19 |
| 2026-04 | 89 | 28 / 30 | 2,97 |
| 2026-05 (partiel) | 64 | 13 / 17 | 3,77 |

**Le niveau n'est pas stationnaire, et c'est le fait le plus important de toute
l'analyse.** La trajectoire est une **bosse**, pas une tendance :

- creux de janvier à septembre 2025 (1,3 à 3,0 / jour) ;
- **montée rapide en octobre-novembre 2025 jusqu'à 7,5 / jour — ×5,8 par rapport au
  creux d'août** ;
- redescente régulière de décembre 2025 à février 2026 ;
- retour au régime bas depuis février 2026 (2,1 à 3,8 / jour).

Le test de Kruskal-Wallis sur le mois donne **p = 1,2 × 10⁻¹⁹** : le mois est de très
loin la variable calendaire la plus significative — mais un « effet mois » ici ne
décrit pas une saisonnalité annuelle reproductible, il décrit **une seule bosse
observée une seule fois**. Avec 17 mois d'historique, il est impossible de savoir si
la pointe de novembre 2025 se reproduira en novembre 2026.

Aucune période de silence n'existe : la règle « silence > 60 jours = éteint » ne
s'applique en aucune façon ici (silence maximal = 5 jours). Il n'y a **ni rupture
brutale, ni extinction, ni reprise** — un changement de régime lent et réversible.

---

## 5. Structure 15 min

| Indicateur | Valeur |
|---|---:|
| Densité | 2,98 % |
| % zéros | 97,02 % |
| Slots jamais actifs (sur 96) | 4 |
| Part du volume, top 5 slots | 12,7 % |
| Part du volume, top 10 slots | 24,0 % |
| Part du volume, top 20 slots | 44,4 % |
| Slots nécessaires pour 50 % du volume | **24** |
| Slots nécessaires pour 80 % du volume | **46** |
| Slot le plus chargé (66 = 16h15) | 41 transactions, soit 2,7 % du volume |

Les 15 slots dominants (67, 75, 79, 80, 68, 81, 69, 78, 82, 72, 66, 74, 71, 95, 87)
portent chacun entre 33 et 41 transactions, c'est-à-dire **des volumes strictement
indiscernables les uns des autres**. Il n'existe pas de créneau dominant : il faut
24 slots sur 96 pour atteindre la moitié du volume, et 92 slots sur 96 sont actifs
au moins une fois. C'est une distribution **quasi uniforme sur la journée**, à peine
inclinée vers l'après-midi et la soirée.

Stabilité du profil intra-journalier :

| Comparaison | Corrélation des profils |
|---|---:|
| 1ʳᵉ moitié vs 2ᵉ moitié | 0,700 |
| Q1 vs Q2 | 0,488 |
| Q1 vs Q3 | 0,550 |
| Q1 vs Q4 | **0,369** |
| Q2 vs Q3 | 0,620 |
| Q2 vs Q4 | 0,630 |
| Q3 vs Q4 | 0,681 |

Ces corrélations sont **faibles et décroissantes avec l'écart temporel** (Q1 vs Q4 =
0,37). Mais l'interprétation correcte n'est pas « le profil change » : sur 24 slots
portant chacun ~10 transactions par quart, la corrélation entre deux profils est
principalement du **bruit d'échantillonnage**. Un profil quasi plat estimé sur peu
d'événements ne peut pas être stable — il n'y a pas assez de signal pour qu'il le
soit.

Autocorrélations à 15 min (NaN exclus) :

| Lag | ρ Pearson | ρ Spearman | n |
|---|---:|---:|---:|
| 1 (15 min) | +0,084 | +0,086 | 46 416 |
| 4 (1 h) | +0,062 | +0,062 | 46 364 |
| 96 (1 jour) | +0,033 | +0,028 | 46 149 |
| 672 (1 semaine) | +0,024 | +0,021 | 45 555 |

**Il n'existe aucune structure intra-journalière exploitable à 15 min.** Le lag 1 de
+0,08 traduit seulement le fait que deux transactions d'un même jour tombent parfois
dans deux créneaux voisins. Les lags porteurs de saisonnalité dans le jeu de
variables du projet (96 et 672) sont **nuls**. Prévoir à 15 min reviendrait à prévoir
0 partout, ce que fait déjà la baseline zéro.

---

## 6. Structure horaire

| Indicateur | Valeur |
|---|---:|
| Densité horaire | 10,29 % |
| % zéros | 89,71 % |
| Moyenne | 0,132 |
| Moyenne conditionnelle | 1,284 |
| Maximum | **6** |
| Variance / moyenne | 1,47 |
| ADI | 9,61 |
| CV² | 0,250 |
| Heure de pic | 19 h, **9,2 %** du volume |
| Part du volume 08 h – 18 h | **51,2 %** |

Profil horaire (part du volume) : creux net la nuit (04 h – 08 h : 0,3 à 0,6 % par
heure), plateau très large de 13 h à 23 h (4,4 à 9,2 % par heure). L'heure la plus
chargée porte 9,2 % du volume, contre 4,2 % pour une distribution uniforme : le
rapport pic/uniforme est de **2,2**, très faible.

Point notable en comparaison : les autres produits du lot font 73 à 85 % de leur
volume entre 08 h et 18 h. Annulation cash express n'en fait que **51 %**, avec un
pic tardif à 19 h et une activité nocturne réelle (0 h – 3 h portent 10,6 % du
volume). Le produit n'a pas de profil d'agence — cohérent avec une annulation qui
suit une transaction client à toute heure.

Stabilité du profil horaire :

| Comparaison | Corrélation |
|---|---:|
| 1ʳᵉ moitié vs 2ᵉ moitié | 0,866 |
| Q1 vs Q4 | 0,696 |
| Q2 vs Q4 | 0,871 |
| Q3 vs Q4 | 0,851 |

Autocorrélations horaires :

| Lag | ρ | ρ hors 1 % extrêmes | n |
|---|---:|---:|---:|
| 1 (1 h) | +0,208 | +0,198 | 11 668 |
| 4 (4 h) | +0,082 | +0,081 | 11 665 |
| **24 (1 jour)** | **+0,103** | +0,109 | 11 645 |
| **168 (1 semaine)** | **+0,085** | +0,084 | 11 501 |

**Réponse à la question de l'étape 5 : non, l'agrégation à l'heure ne révèle aucune
structure nouvelle.** Elle fait ce qu'une agrégation fait toujours — elle réduit les
zéros de 97 % à 90 % et lisse le profil (corrélation 0,87 au lieu de 0,70) — mais les
lags de saisonnalité restent à **+0,10 et +0,09**, sous le seuil de tout usage. Le
lag 1 de +0,21 est de nouveau un effet de contiguïté : deux transactions d'un même
épisode tombent dans deux heures voisines.

La densité horaire de 10,3 % reste très en dessous du seuil de prévisibilité du
projet (20 %). **La maille horaire n'ouvre rien.**

---

## 7. Structure journalière

| Indicateur | Valeur |
|---|---:|
| Moyenne | 3,17 |
| Médiane | 2 |
| Variance | 10,76 |
| Variance / moyenne | **3,40** |
| Maximum | 20 |
| Quantiles (10/25/50/75/90/95/99 %) | 0 / 1 / 2 / 4 / 8 / 9,7 / 15 |

Dix jours les plus élevés : 2025-11-20 (20), 2025-11-13 (19), 2025-11-11 (16),
2025-02-14 (15), 2026-01-05 (15), 2026-01-06 (15), 2026-05-06 (14), 2025-12-11 (13),
2026-04-24 (13), 2025-01-18 (12).

**Les jours exceptionnels ne sont pas des événements isolés : ils sont concentrés
dans la bosse d'octobre 2025 à janvier 2026.** Ce ne sont pas des pics à expliquer,
ce sont les jours ordinaires d'une période de niveau élevé. Symétriquement, aucun jour
« exceptionnellement faible » ne se distingue : le minimum est 0, atteint 90 fois,
majoritairement pendant les mois creux.

Le var/moy de 3,40 au jour (contre 1,21 à 15 min) mérite une explication : cette
sur-dispersion apparente ne vient **pas** d'une structure intra-journalière, elle
vient du fait que la moyenne journalière elle-même varie de 1,3 à 7,5 selon le mois.
C'est de la sur-dispersion **entre régimes**, pas dans le processus.

Profil jour de la semaine :

| Jour | Moyenne | Médiane | Écart-type | n | Part de jours actifs |
|---|---:|---:|---:|---:|---:|
| Lundi | 2,96 | 2 | 2,97 | 69 | 82,6 % |
| Mardi | 3,06 | 2 | 3,23 | 69 | 88,4 % |
| Mercredi | 3,51 | 3 | 2,99 | 70 | 91,4 % |
| Jeudi | 3,60 | 2 | 4,03 | 70 | 82,9 % |
| Vendredi | 3,39 | 2 | 3,39 | 70 | 84,3 % |
| Samedi | 3,17 | 2 | 3,31 | 70 | 72,9 % |
| **Dimanche** | **2,46** | **1** | 2,89 | 69 | **68,1 %** |

Amplitude : du dimanche (2,46) au jeudi (3,60), soit un rapport de **1,46**. Les
écarts-types (~3) sont **du même ordre que les moyennes** : le signal jour-de-semaine
est complètement noyé.

Profil jour du mois : les moyennes oscillent entre 1,63 (les 22 et 23) et 6,33 (le 6),
mais chaque jour du mois n'a que **16 à 17 observations**. Début de mois 3,14, milieu
3,28, fin 2,76 — écarts sans portée.

**Réponse à l'étape 6 : la maille jour possède une structure, mais elle est faible et
son principal contenu est le niveau local, pas le calendrier.**

---

## 8. Lags et autocorrélation — examen du signal annoncé par le triage

C'est la section décisive. Le triage annonçait lag 1 = +0,35 et lag 7 = +0,29 au jour
et concluait à une « saisonnalité hebdomadaire réelle ». **Cette conclusion ne
résiste pas à la vérification.**

### 8.1 Corrélations descriptives sur tout l'historique

| Lag | ρ Pearson | ρ Spearman | ρ hors 1 % extrêmes | n |
|---|---:|---:|---:|---:|
| 1 | +0,370 | +0,391 | +0,332 | 486 |
| **7** | **+0,276** | +0,240 | **+0,211** | 480 |
| 14 | +0,160 | +0,186 | +0,120 | 473 |
| 28 | +0,270 | +0,222 | +0,247 | 459 |

Les corrélations survivent au retrait des 1 % de paires extrêmes et sont confirmées
par Spearman : **elles ne sont pas produites par quelques valeurs aberrantes.** Le
triage avait raison sur ce point. Le problème est ailleurs.

### 8.2 Le lag 7 n'est pas de la saisonnalité hebdomadaire

Deux vérifications le montrent.

**(a) Retirer l'effet jour-de-semaine ne change rien.** Après soustraction de la
moyenne par jour de la semaine :

| Lag | ρ brut | ρ après retrait du jour-de-semaine |
|---|---:|---:|
| 1 | +0,370 | +0,370 |
| 7 | +0,276 | **+0,267** |
| 14 | +0,160 | +0,149 |
| 28 | +0,270 | +0,263 |

Le jour de la semaine n'explique que **1,2 %** de la variance journalière. Si le lag 7
était de la saisonnalité hebdomadaire, il s'effondrerait ici. Il ne bouge pas : **le
lag 7 ne mesure pas le jour de la semaine.**

**(b) Retirer le niveau local détruit le lag 7.** Après soustraction d'une moyenne
glissante 28 jours calculée sur le passé strict :

| Lag | ρ brut | ρ après retrait du niveau local 28 j | ρ après retrait du niveau local 56 j |
|---|---:|---:|---:|
| 1 | +0,370 | **+0,216** | +0,271 |
| **7** | **+0,276** | **+0,093** | +0,193 |
| 14 | +0,160 | −0,071 | +0,052 |
| 28 | +0,270 | +0,061 | +0,183 |

**Voilà l'explication.** Le lag 7, le lag 14 et le lag 28 ne sont pas trois
saisonnalités : ce sont trois mesures de la même chose, la **lente dérive du niveau**
décrite au §4. Deux jours distants d'une semaine se ressemblent parce qu'ils sont tous
deux dans le régime haut de novembre ou tous deux dans le régime bas d'août — pas
parce que le mardi ressemble au mardi précédent. Une fois le niveau local retiré, le
lag 7 tombe à **+0,09**, c'est-à-dire à rien.

Seul le **lag 1 survit partiellement** (+0,22), ce qui est cohérent : il porte à la
fois le niveau local et une éventuelle persistance à un jour.

**(c) Instabilité sur fenêtres glissantes.** Sur des fenêtres de 120 jours :

| Fenêtre débutant le | lag 1 | lag 7 |
|---|---:|---:|
| 2025-01-15 | +0,312 | **−0,027** |
| 2025-03-16 | +0,287 | **−0,032** |
| 2025-05-15 | +0,281 | +0,058 |
| 2025-07-15 | +0,443 | +0,277 |
| 2025-09-13 | +0,186 | +0,244 |
| 2025-11-12 | +0,339 | **+0,408** |
| 2026-01-11 | +0,105 | **−0,084** |

Le lag 7 est **nul ou négatif sur toute la première moitié de l'historique**, monte à
+0,41 pendant la bosse d'octobre-janvier, puis **redevient négatif en 2026**. Confirmé
par le découpage en moitiés : lag 7 = +0,009 sur la 1ʳᵉ moitié, +0,301 sur la 2ᵉ.

**Le « lag 7 » existe exclusivement pendant la bosse.** Il n'est pas une propriété du
produit, il est l'empreinte statistique d'un épisode unique.

### 8.3 Le lag 1 bat-il une simple moyenne ?

Erreurs absolues moyennes des baselines candidates, sur le développement (indicatif —
aucun modèle entraîné, ce sont des formules fermées sur le passé strict) :

| Prédicteur | MAE | n |
|---|---:|---:|
| lag 1 (valeur de la veille) | 2,605 | 486 |
| moyenne glissante 28 j | 2,183 | 459 |
| **moyenne glissante 7 j** | **2,162** | 480 |
| moyenne du passé (expanding) | 2,328 | 486 |

**Le lag 1, malgré sa corrélation de +0,37, est le pire prédicteur du lot** — nettement
battu par une simple moyenne 7 jours. C'est le comportement typique d'un processus de
Poisson à intensité lentement variable : la corrélation lag 1 est réelle, mais elle
provient du niveau, et une moyenne l'estime bien mieux qu'une valeur unique bruitée.

La moyenne glissante 28 j sur le passé strict explique **R² = 0,18** de la variance
journalière. C'est tout le signal disponible : **18 % de la variance est du niveau, les
82 % restants sont du bruit de Poisson.**

**Réponse à la question du triage : le lag 7 est une corrélation descriptive sur
l'ensemble de l'historique, pas un signal hors échantillon.** Le seul contenu
prédictif réel est le niveau local, et le lag 1 en est un estimateur médiocre.

---

## 9. Structure calendaire

| Structure | Amplitude | Test | Verdict |
|---|---|---|---|
| Jour de la semaine | dim 2,46 → jeu 3,60 (×1,46) | Kruskal-Wallis **p = 0,177** | **non significatif** |
| Ouvré vs week-end | 3,30 vs 2,82 (×1,17) | Mann-Whitney **p = 0,037** | significatif, amplitude faible |
| Jour du mois | 1,63 → 6,33 | Kruskal-Wallis **p = 0,215** | **non significatif** |
| Début / milieu / fin de mois | 3,14 / 3,28 / 2,76 | — | négligeable |
| Mois | 1,29 → 7,50 | Kruskal-Wallis **p = 1,2 × 10⁻¹⁹** | très significatif — **mais = la bosse** |
| Férié (n = 19) | 2,95 vs 3,18 | — | aucun effet |
| Ramadan (n = 58) | **1,84 vs 3,34** | — | **effet net, une seule occurrence** |
| Heure | pic 19 h à 9,2 % | — | profil réel, très plat |

Trois remarques.

1. **Le jour de la semaine n'est pas significatif** (p = 0,177) malgré 69-70
   observations par modalité. Seule la coupure ouvré/week-end passe de justesse
   (p = 0,037) pour un rapport de 1,17. Ce n'est pas exploitable.
2. **L'effet mois est réel mais trompeur.** Il capte la bosse d'octobre-janvier, pas
   une saisonnalité annuelle. Avec 17 mois, chaque mois calendaire n'est observé
   qu'une ou deux fois — conclure sur une seule période est exactement l'erreur que
   la consigne demande d'éviter.
3. **Le Ramadan divise l'activité par 1,8** (1,84 contre 3,34). C'est la structure
   calendaire de plus grande amplitude trouvée. Mais elle repose sur **un seul
   Ramadan** (58 jours) et se confond partiellement avec le creux de niveau de
   février-mars 2026. Non vérifiable sur l'historique disponible.

Stabilité du profil jour-de-semaine par quart (moyennes) :

| Quart | Lun | Mar | Mer | Jeu | Ven | Sam | Dim |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q1 | 1,71 | 1,59 | 2,17 | 2,33 | 2,89 | **3,18** | 1,29 |
| Q2 | 2,11 | 1,89 | **2,94** | 2,24 | 2,24 | 2,06 | 1,88 |
| Q3 | 5,41 | 5,53 | 5,11 | **7,22** | 6,00 | 5,18 | 5,41 |
| Q4 | 2,65 | 3,29 | **3,82** | 2,47 | 2,29 | 2,39 | 1,33 |

Le jour le plus chargé change à chaque quart (samedi, mercredi, jeudi, mercredi).
**Seul le dimanche est systématiquement le plus faible** — c'est la seule régularité
calendaire du produit, et sa portée est mince.

---

## 10. Batch

| Critère | Annulation cash express | Extourne (batch avéré) |
|---|---:|---:|
| Slot de pic dominant | 66 (16h15) | 25 (06h00) |
| **Régularité du slot de pic** | **3,8 %** | **39,6 %** |
| Régularité top 3 slots | 9,8 % | 57,3 % |
| Créneaux actifs par jour actif | 3,48 | 2,42 |
| Maximum sur un créneau 15 min | **6** | **219** |
| Var/moy 15 min | 1,21 | 54,57 |
| Part du volume du jour le plus fort | 1,3 % | — |
| Part du volume des 1 % de jours les plus forts | 4,5 % | — |
| Gini des volumes journaliers | 0,527 | — |

**Ce n'est pas un batch, et l'écart avec Extourne est sans ambiguïté.** Un batch se
reconnaît à trois signatures, toutes absentes ici :

- **créneau fixe** : la régularité du slot de pic est de 3,8 %, contre 3,8 % attendu
  par pur hasard si le pic tombait uniformément sur ~26 slots utiles. Autrement dit,
  **la régularité observée est exactement celle du hasard** ;
- **concentration extrême** : le jour le plus chargé de l'historique porte 1,3 % du
  volume total et le maximum sur un créneau est 6 ;
- **périodicité** : aucune répétition hebdomadaire ni mensuelle détectée (§8-9).

Annulation cash express est le contraire d'un batch : un flux **diffus, permanent et
de très faible intensité**, réparti sur presque tous les créneaux et presque tous les
jours.

---

## 11. Stabilité temporelle

| Grandeur | 1ʳᵉ moitié | 2ᵉ moitié | Verdict |
|---|---:|---:|---|
| Moyenne journalière | 2,18 | 4,15 | **×1,9 — instable** |
| Corrélation profil 15 min | — | 0,700 | faible |
| Corrélation profil horaire | — | 0,866 | correcte |
| lag 1 jour | +0,299 | +0,311 | **stable** |
| **lag 7 jour** | **+0,009** | **+0,301** | **instable** |
| lag 14 jour | −0,069 | +0,145 | instable |
| lag 28 jour | +0,018 | +0,308 | instable |
| Jour le plus chargé | samedi | jeudi | instable |

**Réponse à l'étape 10 : non.** La seule relation qui existe au début de l'historique
et existe encore à la fin est le **lag 1**, et l'on a montré au §8.3 qu'il est
dominé par une moyenne glissante. Tout le reste — lag 7, lag 14, lag 28, profil
jour-de-semaine, niveau — change entre les deux moitiés.

---

## 12. Analyse des folds

Plis officiels de `generer_plis()`, **non modifiés** (stratégie `fenetre_extensible`) :

| Pli | Entraînement | Validation | Vol. train | Vol. val | J. actifs train | J. actifs val | Dens. 15 min train | Dens. 15 min val | Dens. h val | Moy/j val | Max/j val |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2025-01-15 → 2025-10-05 | 2025-10-06 → 2025-11-30 | 603 | **369** | 192 | 55 / 56 | 2,14 % | **6,10 %** | 19,99 % | **6,59** | 20 |
| 2 | 2025-01-15 → 2025-11-30 | 2025-12-01 → 2026-01-25 | 972 | 272 | 247 | 54 / 56 | 2,83 % | 4,54 % | 15,85 % | 4,86 | 15 |
| 3 | 2025-01-15 → 2026-01-25 | 2026-01-26 → 2026-03-22 | 1 244 | **126** | 301 | 47 / 56 | 3,09 % | **2,28 %** | 8,56 % | **2,25** | 8 |
| 4 | 2025-01-15 → 2026-03-22 | 2026-03-23 → 2026-05-17 | 1 370 | 172 | 348 | 49 / 56 | 2,98 % | 2,93 % | 10,44 % | 3,07 | 14 |

**Réponse à l'étape 11 : non, les quatre plis ne représentent pas des situations
comparables.** Le volume de validation varie de **126 à 369**, soit un facteur **2,9**,
et la moyenne journalière de 2,25 à 6,59. Les plis 1 et 2 tombent en plein dans la
bosse ; les plis 3 et 4 tombent dans le régime bas qui a suivi. Le pli 1 est le seul
où le produit franchit (tout juste) le seuil de densité horaire de 20 %.

Le point le plus grave concerne les autocorrélations :

| Pli | lag 1 **train** | lag 1 **validation** | lag 7 **train** | lag 7 **validation** |
|---:|---:|---:|---:|---:|
| 1 | +0,318 | **+0,120** | +0,008 | **+0,270** |
| 2 | +0,429 | **+0,141** | +0,326 | **+0,102** |
| 3 | +0,402 | **+0,060** | +0,318 | **−0,013** |
| 4 | +0,395 | **+0,131** | +0,316 | **−0,066** |

**Le signal disparaît systématiquement en validation.** Le lag 1 passe de ~0,39 en
entraînement à 0,06–0,14 en validation dans les quatre plis. Le lag 7 passe de ~0,32
à des valeurs qui incluent **deux valeurs négatives** (plis 3 et 4, les plus récents,
donc les plus proches du test). Et dans le seul pli où le lag 7 est élevé en
validation (+0,27, pli 1), il vaut **+0,008 en entraînement** — c'est-à-dire qu'un
modèle entraîné sur ce pli n'aurait eu aucune raison de l'apprendre.

Aucun pli ne présente à la fois un lag 7 en train et un lag 7 en validation. La
consigne était explicite : « si un signal existe dans l'ensemble historique mais
disparaît dans les folds récents, le signal doit être considéré comme instable ».
C'est exactement le cas, et de la manière la plus nette possible.

Profil jour-de-semaine en validation, par pli — même instabilité :

| Pli | Lun | Mar | Mer | Jeu | Ven | Sam | Dim |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 5,00 | 6,38 | 5,38 | **10,12** | 7,25 | 5,00 | 7,00 |
| 2 | 5,75 | 5,00 | 5,12 | 4,50 | 5,38 | 5,12 | 3,12 |
| 3 | 2,25 | 2,88 | **3,12** | 2,25 | 1,88 | 2,25 | 1,12 |
| 4 | 3,25 | 3,75 | **4,75** | 2,75 | 2,62 | 2,75 | 1,62 |

Au pli 1, le dimanche est le 3ᵉ jour le plus chargé ; aux plis 2, 3 et 4, il est le
plus faible. Le jeudi est le sommet au pli 1 et le creux au pli 4.

---

## 13. Évaluabilité

| Maille | Observations en validation par pli | Événements non nuls par pli | Verdict |
|---|---:|---:|---|
| 15 min | 5 376 | 122 à 328 | **inévaluable** |
| 1 heure | 1 344 | 115 à 269 | faible |
| Jour | 56 | 47 à 55 jours actifs | possible mais fragile |

Le piège annoncé par la consigne est exactement le bon : **81,5 % de jours actifs ne
signifient pas 81,5 % d'information.** Le produit est présent dans les quatre plis —
ce qui le distingue effectivement des dix produits mono-pli — mais :

- à **15 min**, un pli de validation contient 5 376 créneaux dont 97 % de zéros, et
  les non-zéros valent presque tous 1. Le MASE se calculerait, mais toute différence
  entre modèles serait dominée par le bruit de Poisson. **Inévaluable au sens utile.**
- à l'**heure**, 1 344 observations dont ~90 % de zéros, maximum 6. Même problème,
  atténué.
- au **jour**, 56 observations par pli. C'est peu, mais c'est un ordre de grandeur où
  une comparaison de baselines a un sens — à condition d'accepter que la moyenne d'un
  pli soit estimée sur 56 points d'un processus de variance ≈ 3× la moyenne.

Le **volume total de 1 542 transactions sur 487 jours** est la contrainte de fond :
c'est 0,017 % du volume du fichier source. Aucune quantité d'ingénierie ne créera de
l'information qui n'existe pas dans 1 542 événements.

---

## 14. Risques de leakage

Audit conceptuel des features candidates (aucune n'a été construite ni modifiée) :

| Feature | Utilise-t-elle strictement le passé ? | Remarque |
|---|---|---|
| `lag_1` (jour) | **Oui** | valeur de t−1, connue au moment de prévoir t |
| `lag_7`, `lag_14`, `lag_28` | **Oui** | idem |
| `moy_7`, `moy_28` glissantes | **Oui, si décalées** | doivent être calculées sur t−1…t−k, jamais inclure t. Dans les vérifications du §8.3 j'ai systématiquement appliqué `.shift(1)` avant `.rolling()` |
| `jour_semaine`, `est_weekend`, `mois`, `jour_du_mois` | **Oui** | déterministes, connues à l'avance |
| `est_ramadan`, `est_ferie` | **Oui** | calendrier connu à l'avance |
| `regime_tarifaire`, `jours_depuis_bascule` | **Oui** | date de bascule connue |

**Trois risques réels, aucun n'étant du leakage au sens strict :**

1. **Leakage par choix de maille.** Le risque principal n'est pas dans les features,
   il est dans le fait que le lag 7 a été *repéré sur l'historique entier*. L'avoir
   observé sur tout le développement et vouloir le tester ensuite, c'est déjà avoir
   utilisé l'information. La parade est appliquée ici : la vérification par pli
   (§12) montre qu'il ne survit pas.
2. **Normalisation globale.** Toute standardisation (moyenne/écart-type) calculée sur
   l'ensemble du développement introduirait le niveau du futur dans le passé. Étant
   donné l'amplitude de la bosse (×5,8), ce serait ici particulièrement dommageable.
   À calculer par pli, sur le train seul.
3. **Grille de reconstruction.** Le piège documenté lors de l'ablation des ratios
   s'applique : reconstruire l'axe temporel complet à partir des dates observées
   suppose de connaître les dates futures. La grille doit être fixée par le
   découpage, pas par les données du produit.

Aucune feature future n'est utilisée. `charger_test()` n'a pas été appelé.

---

## 15. Comparaison des mailles

| Critère | 15 min | 1 heure | Jour |
|---|---:|---:|---:|
| Densité | 2,98 % | 10,29 % | **81,5 %** |
| % zéros | 97,02 % | 89,71 % | 18,5 % |
| Structure intra-période | quasi uniforme (24 slots pour 50 % du volume) | plate (pic 9,2 %, 51 % en 08-18 h) | dim 2,46 → jeu 3,60, **p = 0,177** |
| Autocorrélation | lag 96 = +0,033 ; lag 672 = +0,024 | lag 24 = +0,103 ; lag 168 = +0,085 | lag 1 = +0,370 ; lag 7 = +0,276 (→ +0,09 hors niveau) |
| Stabilité temporelle | corr. profil Q1/Q4 = 0,37 | corr. profil Q1/Q4 = 0,70 | lag 7 : +0,009 puis +0,301 |
| Structure calendaire | aucune | profil horaire réel mais plat | ouvré/week-end p = 0,037 ; mois p ≈ 10⁻¹⁹ (= la bosse) |
| Nb d'événements utiles / pli de validation | 122–328 créneaux non nuls | 115–269 heures non nulles | 47–55 jours actifs |
| Évaluabilité | **inévaluable** | faible | possible mais fragile |
| **Potentiel prédictif** | **faible** | **faible** | **possible** |

Aucune maille n'est « prometteuse ». La maille jour est la seule « possible », et son
potentiel se réduit à un R² de 0,18 obtenu par une moyenne glissante.

---

## 16. Classification

**Catégorie principale : E — changement de régime.**

L'historique se décompose en trois régimes : bas (janv.–sept. 2025, ~2,0/j), haut
(oct. 2025 – janv. 2026, jusqu'à 7,5/j), retour au bas (févr. 2026 – fin, ~2,7/j). Ce
n'est pas une tendance mais une **bosse réversible**, et elle explique à elle seule le
lag 7, le lag 28, l'effet mois, l'instabilité des folds et l'instabilité des profils.

**Catégorie secondaire : C — intermittent**, mais uniquement aux mailles fines : ADI
= 29 à 15 min contre 1,21 au jour. Le produit est **quasi continu au jour et
intermittent à 15 min** — ce sont deux descriptions du même processus vu à deux
résolutions.

Catégories écartées :

- **A / B (dense)** : la densité 15 min est de 2,98 %, très loin du seuil de 20 % ;
- **D (naissant)** : le produit est actif dès le premier jour de l'historique ;
- **F (batch)** : régularité du slot de pic = 3,8 %, c'est-à-dire le hasard (§10) ;
- **G (saisonnier/campagne)** : la bosse n'est observée qu'**une fois** ; rien ne
  permet de dire si elle est saisonnière ou accidentelle. Ce serait la classification
  correcte si un second cycle était observé — il ne l'est pas ;
- **H (trop rare / inévaluable)** : le produit est présent dans les quatre plis et
  évaluable au jour ; il ne relève pas de cette catégorie, contrairement aux dix
  produits mono-pli du triage.

---

## 17. Plan de TESTER (proposition — non exécuté)

L'analyse ne montre **aucune structure à 15 min** et **aucune structure créée par
l'agrégation horaire**. Conformément aux consignes, le protocole ne propose donc ni
LightGBM 15 min, ni maille horaire.

**1. Maille à tester en premier : le jour, et elle seule.** C'est la seule maille où
un signal (le niveau local, R² = 0,18) est mesurable et où le nombre d'observations
par pli (56) permet une comparaison.

**2. Baselines** — les 5 baselines du protocole projet, plus deux témoins imposés par
l'analyse :
- moyenne glissante 7 j (`shift(1).rolling(7).mean()`) — **c'est le concurrent à
  battre**, MAE 2,162 ;
- moyenne glissante 28 j — MAE 2,183 ;
- naïve lag 1 — MAE 2,605, à inclure comme **témoin négatif** ;
- moyenne du passé (expanding) — MAE 2,328 ;
- constante = moyenne du train du pli.

**3. Lags et features justifiés** : `lag_1`, `moy_7`, `moy_28`, `est_dimanche`. Rien
d'autre. Explicitement **non justifiés** par l'analyse : `lag_7`, `lag_14`, `lag_28`
(§8.2 : ils ne mesurent que le niveau, déjà capté par `moy_7`/`moy_28`), le jour de la
semaine en 7 modalités (p = 0,177), le jour du mois (p = 0,215), l'heure et le créneau
(maille non retenue).

**4. LightGBM ?** — **Oui, mais en un seul essai minimal et comme témoin**, pas comme
candidat sérieux : objectif Poisson, 4 features ci-dessus, profondeur ≤ 3, forte
régularisation. Avec 431 lignes d'entraînement au pli 1 et un R² plafond de 0,18, son
rôle est de **démontrer qu'un modèle appris ne bat pas une moyenne glissante**, ce
qui est l'hypothèse de travail. Si un jour l'encadrant demande pourquoi le produit
n'a pas de modèle, ce test sera la réponse.

**5. Modèle statistique ?** — **Oui : Croston / SBA au jour** (ADI = 1,21, CV² = 0,69
→ zone limite du quadrant Syntetos-Boylan) et éventuellement un lissage exponentiel
simple, qui est la formalisation naturelle du « niveau local » identifié comme seul
signal. Coût quasi nul, forte pertinence théorique.

**6. Règle calendaire ?** — **Une seule, minimale** : appliquer un facteur au dimanche
(seule régularité stable sur les 4 plis, §12). À tester comme post-traitement d'une
baseline, pas comme modèle. Ne **pas** tester de règle Ramadan (une seule occurrence)
ni de règle mensuelle (= la bosse).

**7. Juges** — **les 4 plis, avec les plis 3 et 4 comme juges décisifs.** Ce sont les
seuls dont le régime de validation (2,25 et 3,07 / jour) ressemble à celui du test
scellé, et ce sont ceux où lag 1 et lag 7 sont les plus faibles. Un gain qui
n'apparaîtrait qu'aux plis 1 et 2 serait un gain sur la bosse, non reproductible.

**8. Métriques** — MAE et MASE (dénominateur = naïve saisonnière 7 j sur le train du
pli), plus la déviance de Poisson comme repli prévu par `config.yaml`. Reporter
**pli par pli**, jamais la seule moyenne des 4 : c'est la dispersion entre plis qui
porte l'information ici.

**9. Seuil de rétention** — une méthode n'est retenue que si elle bat la moyenne
glissante 7 j de **≥ 5 % de MAE dans au moins 3 plis sur 4, dont les plis 3 et 4**. Le
double critère est indispensable : avec 56 points par pli et var/moy = 3,4, un gain
sur un seul pli n'est pas distinguable du bruit.

**10. Critère d'exclusion** — si aucune méthode ne bat la moyenne glissante 7 j selon
le critère ci-dessus, conclure que **Annulation cash express est prévisible par sa
moyenne locale et rien d'autre**, retenir la moyenne glissante 7 j comme prévision de
référence, et clore le produit. C'est le résultat que l'analyse rend le plus probable.

**Stratégies à ne surtout pas tester** : LightGBM 15 min ; toute maille horaire ;
`lag_7`/`lag_14`/`lag_28` comme features de saisonnalité ; Optuna sur ce produit
(régler des hyperparamètres sur 431 lignes et un R² de 0,18 ne produirait que du
sur-ajustement) ; toute règle mensuelle calquée sur la bosse d'octobre-janvier.

---

## Tableau final

| Critère | Résultat | Interprétation |
|---|---|---|
| Volume total | 1 542 (dév.) | Très faible — 0,017 % du fichier source |
| Jours actifs | 397 / 487 = **81,5 %** | Seul produit du lot au-dessus du seuil journalier de 50 % |
| Densité 15 min | **2,98 %** | 7× sous le seuil de prévisibilité de 20 % |
| % zéros 15 min | 97,02 % | La cible est un zéro presque partout |
| Intermittence | ADI 29,0 à 15 min / **1,21 au jour** ; CV² 0,12 / 0,69 | Intermittent à 15 min, **quasi continu au jour** |
| Croissance | Aucune tendance ; **bosse ×5,8** (août 2025 : 1,29/j → nov. 2025 : 7,50/j → 2026 : ~2,7/j) | Changement de régime réversible, observé **une seule fois** |
| Rupture | Aucune rupture brutale ; silence maximal **5 jours** | Ni dormance, ni extinction, ni reprise |
| Profil 15 min | 24 slots pour 50 % du volume ; corr. Q1/Q4 = **0,37** | Quasi uniforme et instable — **aucune structure** |
| Profil horaire | Pic 19 h = 9,2 % ; 51 % en 08-18 h ; corr. moitiés 0,87 | Profil réel mais très plat ; dit *quand*, pas *combien* |
| Profil journalier | dim 2,46 → jeu 3,60 (×1,46) ; écarts-types ≈ moyennes | Amplitude noyée dans le bruit |
| Lag_1 | +0,370 (global) → **+0,216** hors niveau local → **+0,06 à +0,14 en validation** | Réel mais **battu par une moyenne 7 j** (MAE 2,605 vs 2,162) |
| Lag_7 | +0,276 (global) → **+0,093** hors niveau local → **−0,07 à +0,27 en validation** | **Artefact de la bosse**, pas de la saisonnalité hebdomadaire |
| Structure calendaire | jour-semaine **p = 0,177** ; jour-du-mois **p = 0,215** ; mois p ≈ 10⁻¹⁹ ; ouvré/WE p = 0,037 (×1,17) ; Ramadan ×0,55 (1 occurrence) | Rien d'exploitable ; l'effet « mois » **est** la bosse |
| Batch | Régularité du slot de pic **3,8 %** (= hasard) vs **39,6 %** pour Extourne ; max 15 min = 6 | **Pas un batch** — flux diffus et permanent |
| Stabilité | lag 7 : +0,009 (1ʳᵉ moitié) → +0,301 (2ᵉ) ; jour le plus chargé change à chaque quart | **Instable**, sauf le lag 1 et la faiblesse du dimanche |
| Folds évaluables | **4 / 4** présents, mais volume val. 126 → 369 (**×2,9**) ; lag 1 val. 0,06–0,14 ; lag 7 val. inclut **2 valeurs négatives** | Présents mais **non comparables** ; le signal disparaît en validation |
| Maille 15 min | **inévaluable** | Aucune structure, aucun événement discriminant |
| Maille 1 h | **faible** | L'agrégation réduit les zéros sans créer d'information |
| Maille jour | **possible** | Seule maille testable ; R² = 0,18 par moyenne glissante |
| Classification | **E (changement de régime)**, secondaire **C (intermittent)** | La bosse explique à elle seule tous les « signaux » du triage |

---

## Conclusion

**1. Comportement statistique.** Un **processus de Poisson de très faible intensité à
niveau lentement variable**. À 15 min, var/moy = 1,21 — indiscernable d'un Poisson
pur : la moyenne conditionnelle vaut 1,11 et le maximum sur 46 641 créneaux est 6. La
sur-dispersion apparente au jour (var/moy = 3,40) ne vient pas du processus mais du
fait que son intensité varie de 1,3 à 7,5 selon la période.

**2. Pourquoi 81,5 % de jours actifs sans prévisibilité.** Parce que « jour actif » ne
mesure que la **présence**, jamais la **prévisibilité**. Avec 3,17 transactions par
jour réparties sur 3,48 créneaux distincts, le produit touche presque tous les jours
sans jamais concentrer assez d'événements pour qu'une structure émerge. La densité
tombe à 2,98 % dès qu'on descend à 15 min : les 81,5 % sont un artefact d'agrégation.
Un processus peut être **omniprésent et imprévisible** — c'est exactement ce cas.

**3. Le lag_7 est-il intéressant ?** **Non.** C'est la correction la plus importante
apportée au triage. Trois preuves convergentes : il ne bouge pas quand on retire
l'effet jour-de-semaine (+0,276 → +0,267, le jour de la semaine n'explique que 1,2 %
de la variance) ; il s'effondre quand on retire le niveau local (+0,276 → **+0,093**) ;
il vaut **+0,009 sur la première moitié** de l'historique contre +0,301 sur la seconde.
Le lag 7 mesure la bosse d'octobre-janvier, pas une périodicité hebdomadaire.

**4. Structure à 15 min ?** **Non.** 24 slots sur 96 pour atteindre la moitié du
volume, 92 slots actifs au moins une fois, corrélation Q1/Q4 des profils = 0,37,
lag 96 = +0,033 et lag 672 = +0,024. Le profil est quasi uniforme et son instabilité
apparente est du bruit d'échantillonnage.

**5. Structure à 1 heure ?** **Non plus.** L'agrégation fait ce qu'elle fait toujours :
elle réduit les zéros de 97 % à 90 % et lisse le profil. Mais lag 24 = +0,103 et
lag 168 = +0,085 : **aucune information nouvelle n'est créée**, seulement du bruit
retiré. Densité horaire 10,3 %, moitié du seuil du projet.

**6. La maille jour est-elle la meilleure candidate ?** **Oui, par élimination — et
c'est un choix beaucoup plus faible que ne le suggérait le triage.** Elle est la seule
maille testable, mais son contenu prédictif se réduit à **R² = 0,18 par une moyenne
glissante 28 jours**, et le lag 1, malgré ρ = +0,37, est **battu par une simple
moyenne 7 jours** (MAE 2,605 contre 2,162). Le triage la présentait comme « un vrai
choix, pas un défaut » ; l'analyse montre qu'elle est un vrai choix uniquement au
sens où c'est la seule maille où quelque chose est mesurable.

**7. Les quatre folds permettent-ils une évaluation fiable ?** **Ils permettent une
évaluation, pas une évaluation fiable.** Le produit est présent dans les quatre plis —
avantage réel sur les dix produits mono-pli — mais les volumes de validation vont de
126 à 369 (×2,9) et surtout **le signal disparaît en validation dans les quatre plis** :
lag 1 de ~0,39 en train à 0,06–0,14 en validation, lag 7 négatif aux plis 3 et 4. Il
faut traiter les plis 3 et 4 comme les juges décisifs et exiger la cohérence sur au
moins trois plis.

**8. Principal risque statistique.** **Confondre la bosse d'octobre 2025 – janvier
2026 avec une structure reproductible.** Cette bosse unique produit à elle seule le
lag 7, le lag 14, le lag 28, l'effet mois (p ≈ 10⁻¹⁹) et une part de l'effet Ramadan.
Un modèle entraîné sur l'historique complet apprendra la bosse, la validation aux plis
1 et 2 la confirmera — et le test scellé, qui tombe en régime bas, la démentira. Risque
secondaire : sur-ajuster 431 lignes avec un modèle à arbres.

**9. Expérience minimale à réaliser ensuite.** Comparer, à la **maille jour** et sur
les **4 plis officiels**, la moyenne glissante 7 j contre les autres baselines, contre
Croston/SBA, et contre un LightGBM Poisson minimal à 4 features (`lag_1`, `moy_7`,
`moy_28`, `est_dimanche`). Critère : battre la moyenne 7 j de ≥ 5 % de MAE dans ≥ 3
plis sur 4, **dont les plis 3 et 4**. Coût faible, résultat décisif dans les deux sens.

**10. Ce qu'il ne faut surtout pas tester.** LightGBM à 15 min ; la maille horaire ;
`lag_7`/`lag_14`/`lag_28` traités comme de la saisonnalité ; Optuna sur ce produit ;
toute règle calendaire mensuelle calquée sur la bosse. Ces cinq pistes consommeraient
du temps pour ré-établir ce que cette analyse a déjà établi.

---

    COMPRENDRE → ANALYSER terminé
    → protocole TESTER proposé

**Vérifications de conformité**

- Aucun fichier officiel modifié — seul `reports/analyse_annulation_cash_express.md`
  a été créé ; les scripts d'analyse sont restés dans le répertoire temporaire de
  session, hors du projet.
- `config/config.yaml` inchangé.
- `charger_test()` jamais appelé ; les chiffres proviennent exclusivement de
  `echantillon == "train"`.
- Test scellé jamais utilisé.
- Aucun modèle entraîné — les MAE du §8.3 sont des formules fermées sur le passé
  strict (`shift`/`rolling`), pas des apprentissages.
- Folds officiels obtenus par `generer_plis()` sans modification.
