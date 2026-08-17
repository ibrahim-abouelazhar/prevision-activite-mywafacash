# Analyse du produit « Alimentation carte Floussy Propre »

**Phase : ANALYSER** (méthodologie COMPRENDRE → ANALYSER → TESTER → DÉCIDER)

Périmètre : maille 15 min, développement uniquement (`date < 2026-05-18`).
Le test scellé n'a pas été ouvert. Aucune modification du pipeline officiel,
aucun entraînement, aucune fenêtre choisie.

---

## 1. Résumé exécutif

FLOUSSY n'est pas un produit stationnaire dont la maille poserait problème :
c'est un produit **en croissance exponentielle non terminée**, dont le niveau
moyen a été multiplié par ~9,5 entre septembre 2025 et mai 2026, et dont la
densité 15 min est passée de 0,3 % à 30,4 % sur la même période.

Les quatre plis de validation mesurent quatre produits différents : le volume
journalier de validation passe de 4,5 à 42,4 transactions/jour du pli 1 au
pli 4, et le dernier pli vaut à lui seul 2 377 des 4 298 transactions de
l'ensemble du développement. Le classement des quatre stratégies (Direct 15 min
en tête à MAE 0,2636, soit 1,78 % devant Hour + Uniform) est donc dominé par le
pli 4 et **ne prouve pas que la maille 15 min est le bon choix** — il montre
surtout que le pli 4 est le seul où il y a assez de signal pour que quoi que ce
soit se mesure.

Le diagnostic est **E : combinaison de plusieurs problèmes**, avec une hiérarchie
nette :

1. **croissance continue non stabilisée** (cause dominante) ;
2. **historique très majoritairement non représentatif** — 82 % des 502 jours
   appartiennent à un régime où le produit était quasi inexistant ;
3. **plis de validation non comparables**, conséquence des deux premiers ;
4. la **maille 15 min n'est pas le problème** : la structure intra-horaire est
   plate et stable, donc ni pénalisante ni porteuse d'information.

---

## 2. Historique de FLOUSSY

Sur les 502 jours de développement (2025-01-01 → 2026-05-17), 48 192 créneaux
de 15 min :

| Indicateur | Valeur |
|---|---|
| Première transaction | 2025-01-01 |
| Dernière transaction | 2026-05-17 |
| Volume total | 4 541 transactions |
| Volume moyen/jour | 9,05 |
| Jours actifs | 326 / 502 (64,9 %) |
| Densité 15 min globale | 6,92 % |
| Moyenne / médiane / max | 0,0942 / 0 / 9 |
| % de zéros | 93,08 % |
| q95 / q99 / q99,9 | 1 / 2 / 4 |

Ces chiffres globaux sont **trompeurs par construction** : ils moyennent un
produit inexistant et un produit qui tourne à 46 transactions/jour. Le maximum
observé sur un créneau (9) est atteint uniquement en mars-mai 2026.

### Évolution mensuelle

| Mois | Vol./jour | Densité 15 min | E[y] | E[y \| y>0] | Créneaux actifs/jour |
|---|---|---|---|---|---|
| 2025-01 | 2,77 | 0,024 | 0,029 | 1,19 | 2,3 |
| 2025-02 | 0,71 | 0,007 | 0,007 | 1,11 | 0,6 |
| 2025-03 | 0,32 | 0,003 | 0,003 | 1,00 | 0,3 |
| 2025-04 | **0,00** | 0,000 | 0,000 | — | 0,0 |
| 2025-05 | 0,39 | 0,004 | 0,004 | 1,09 | 0,4 |
| 2025-06 | 0,13 | 0,001 | 0,001 | 1,33 | 0,1 |
| 2025-07 | 0,36 | 0,004 | 0,004 | 1,00 | 0,4 |
| 2025-08 | 0,71 | 0,007 | 0,007 | 1,00 | 0,7 |
| 2025-09 | 1,43 | 0,015 | 0,015 | 1,00 | 1,4 |
| 2025-10 | 3,81 | 0,037 | 0,040 | 1,08 | 3,5 |
| 2025-11 | 4,93 | 0,048 | 0,051 | 1,07 | 4,6 |
| 2025-12 | 7,23 | 0,069 | 0,075 | 1,09 | 6,6 |
| 2026-01 | 14,16 | 0,119 | 0,148 | 1,24 | 11,4 |
| 2026-02 | 16,14 | 0,131 | 0,168 | 1,28 | 12,6 |
| 2026-03 | 26,87 | 0,211 | 0,280 | 1,33 | 20,3 |
| 2026-04 | 44,43 | 0,302 | 0,463 | 1,53 | 29,0 |
| 2026-05 (17 j) | 46,24 | 0,300 | 0,482 | 1,60 | 28,8 |

---

## 3. Début d'activité : FLOUSSY n'est pas « naissant », il est **relancé**

La première transaction date du 2025-01-01, soit le premier jour de l'historique.
Prendre cette date pour la naissance du produit serait une erreur : ce n'est pas
une naissance, c'est le bord gauche des données.

La lecture correcte comporte quatre phases :

- **Pilote / résiduel (janv. → mars 2025)** — 116 transactions en 90 jours,
  2,77/jour en janvier puis extinction progressive. Activité marginale.
- **Dormance (avr. → août 2025)** — 49 transactions en 153 jours (0,32/jour),
  **avril 2025 entièrement à zéro**, 20 % de jours actifs seulement. Le produit
  est de fait à l'arrêt.
- **Réveil (sept. → mi-déc. 2025)** — reprise nette : 89,5 % de jours actifs,
  3,98/jour.
- **Montée en charge (mi-déc. 2025 → mai 2026)** — croissance soutenue jusqu'à
  la fin de l'historique de développement.

Il y a donc bien une **date de naissance opérationnelle**, et ce n'est pas
janvier 2025 : c'est **début septembre 2025**, quand le produit sort de dormance
et ne s'y remet plus. L'activité de janv.-mars 2025 est expérimentale ; celle
d'avril-août 2025 est nulle.

---

## 4. Évolution du niveau

La réponse est **D + E partiellement : croissance par paliers, précédée d'un
cycle pilote → dormance → relance, et non encore stabilisée.**

Ce n'est ni une croissance progressive régulière (A) — il y a un trou de cinq
mois — ni une rupture brutale unique (B). Le profil est :

```
pilote (jan-mar 25)  →  dormance (avr-aou 25)  →  relance (sep 25)  →  accélérations successives
   1,29/j                    0,32/j                  3,98/j              13,2/j → 37,8/j
```

Les moyennes mobiles 30 jours montrent une croissance **multiplicative** :
x1,64, x1,44, x1,87, x1,22, x1,41, x2,13 sur les six derniers mois glissants.
En échelle logarithmique la pente est remarquablement constante : +0,0129/jour
sur 180 jours, +0,0144 sur 90 jours, +0,0127 sur 60 jours — soit **environ
x1,5 par mois, sans ralentissement sur au moins six mois**.

---

## 5. Détection des changements de régime

### Méthode

`ruptures` n'étant pas installé, j'ai utilisé une **segmentation binaire
récursive par minimisation de la somme des carrés résiduels**, appliquée à la
série journalière en `log1p`, avec segment minimal de 28 jours et seuil de gain
relatif de 5 %.

Pourquoi ce choix : (i) la cible est un comptage dont la variance croît avec la
moyenne — la transformation `log1p` stabilise cela et évite que l'algorithme ne
détecte comme « rupture » la simple hausse de variance mécanique ; (ii) le
segment minimal de 28 jours garantit que chaque segment contient quatre cycles
hebdomadaires complets, ce qui empêche de confondre saisonnalité hebdomadaire et
changement de niveau ; (iii) le seuil en gain **relatif** évite le biais des
seuils absolus, qui repèrent systématiquement les ruptures en fin de série là où
le niveau est le plus élevé.

### Résultats

Sur le volume journalier (`log1p`) :

| Date candidate | Réduction de variance locale |
|---|---|
| 2025-02-07 | 41,6 % |
| 2025-09-12 | 33,1 % |
| 2025-10-13 | 14,8 % |
| **2025-11-14** | **69,4 %** |
| 2025-12-30 | 32,4 % |
| 2026-02-28 | 49,3 % |
| 2026-03-30 | 29,5 % |

Sur la densité 15 min journalière : 2025-10-02 (37,5 %), 2025-11-15 (60,0 %),
2025-12-30 (32,8 %), **2026-02-05 (72,1 %)**, 2026-03-26 (49,2 %).

### Interprétation — prudence requise

Ces dates ne doivent **pas** être lues comme sept ruptures structurelles
distinctes. Une croissance exponentielle continue produit mécaniquement des
« ruptures » détectées à intervalles réguliers par tout algorithme cherchant des
sauts de moyenne : l'algorithme approxime une pente par un escalier. Le fait que
les dates soient réparties presque uniformément (nov., déc., févr., mars) est la
signature de cet artefact, pas d'un phénomène métier.

Deux dates seulement ont un statut différent :

- **2025-02-07** : fin de la phase pilote, entrée en dormance. Vraie rupture
  (baisse).
- **début septembre 2025** (détecté au 2025-09-12) : sortie de dormance. **Vraie
  rupture structurelle**, et la seule qui compte pour délimiter l'historique
  utilisable.

Après septembre 2025, il n'y a **pas de changement de régime : il y a un régime
unique de croissance exponentielle**. C'est une distinction importante — un
changement de régime se traite en coupant l'historique ; une croissance continue
ne se traite pas de la même façon (voir §14).

**Segments retenus pour la suite de l'analyse :**

| Segment | Période | Jours | Vol./jour | Densité | E[y] | Var | % zéros | E[y\|y>0] | Jours actifs |
|---|---|---|---|---|---|---|---|---|---|
| A pilote | 2025-01-01 → 03-31 | 90 | 1,29 | 0,0116 | 0,0134 | 0,0179 | 98,8 % | 1,16 | 54,4 % |
| B dormance | 2025-04-01 → 08-31 | 153 | 0,32 | 0,0032 | 0,0033 | 0,0036 | 99,7 % | 1,04 | 20,3 % |
| C réveil | 2025-09-01 → 12-14 | 105 | 3,98 | 0,0384 | 0,0415 | 0,0465 | 96,2 % | 1,08 | 89,5 % |
| D montée | 2025-12-15 → 2026-02-28 | 76 | 13,24 | 0,1116 | 0,1379 | 0,1866 | 88,8 % | 1,24 | 98,7 % |
| E récent | 2026-03-01 → 05-17 | 78 | 37,85 | 0,2656 | 0,3942 | 0,6411 | 73,4 % | 1,48 | 98,7 % |

---

## 6. Évolution de la densité 15 min

Densité glissante sur 28 jours, extraits :

| Date | P(y>0) | | Date | P(y>0) |
|---|---|---|---|---|
| 2025-01-28 | 0,0253 | | 2025-12-30 | 0,0677 |
| 2025-04-22 | 0,0000 | | 2026-01-27 | 0,1205 |
| 2025-08-26 | 0,0082 | | 2026-02-24 | 0,1291 |
| 2025-10-07 | 0,0208 | | 2026-03-24 | 0,1961 |
| 2025-11-04 | 0,0398 | | 2026-04-21 | 0,2809 |
| 2025-12-02 | 0,0484 | | 2026-05-05 | 0,3036 |

**Réponse : la densité augmente encore, et fortement.** Sur les 60 derniers
jours de développement elle passe de 0,1793 à 0,3043, soit **+69,7 %**. Aucun
signe de plafonnement : la courbe est convexe jusqu'au bord droit des données.

C'est le point le plus lourd de conséquences. La densité 15 min conditionne
directement la faisabilité de la maille : à 3 % de créneaux actifs (régime C) la
prévision à 15 min n'a aucun contenu, à 30 % (régime E) elle en a. Le produit a
**traversé** le seuil de faisabilité pendant la période d'observation, ce qui
explique que la densité soit de 4,4 % sur un pli et 29,0 % sur un autre.

---

## 7. Occurrence vs quantité conditionnelle

Décomposition `E[y] = P(y>0) × E[y | y>0]` :

| Segment | P(y>0) | E[y\|y>0] | méd. cond. | écart-type cond. | E[y] |
|---|---|---|---|---|---|
| A pilote | 0,0116 | 1,16 | 1 | 0,47 | 0,0134 |
| B dormance | 0,0032 | 1,04 | 1 | 0,20 | 0,0033 |
| C réveil | 0,0384 | 1,08 | 1 | 0,30 | 0,0415 |
| D montée | 0,1116 | 1,24 | 1 | 0,56 | 0,1379 |
| E récent | 0,2656 | 1,48 | 1 | 0,89 | 0,3942 |

De C à E, le niveau moyen est multiplié par **9,51**, décomposé en
**×6,92 sur l'occurrence** et **×1,37 sur la quantité conditionnelle**.

En parts logarithmiques : **85,9 % de la croissance vient de l'occurrence,
14,1 % de la quantité conditionnelle.**

**Réponse à la question : A très majoritairement (davantage de créneaux actifs),
avec une contribution secondaire mais réelle de B.**

Deux remarques importantes pour la modélisation :

- La **médiane conditionnelle reste à 1 dans tous les régimes**. Un créneau
  actif, c'est presque toujours une transaction. La croissance est essentiellement
  un phénomène de **remplissage de la grille temporelle**, pas d'intensification.
- La quantité conditionnelle n'est pas figée pour autant : 1,08 → 1,48, et
  l'écart-type conditionnel triple (0,30 → 0,89). Le produit commence à produire
  des créneaux à 5-9 transactions qui n'existaient tout simplement pas avant.

Pour un modèle Poisson à une seule équation, c'est plutôt une bonne nouvelle :
la croissance se joue sur le paramètre d'intensité, ce que Poisson modélise
naturellement — à condition que le modèle **puisse extrapoler ce niveau**, ce
qui est justement le problème (voir §12).

---

## 8. Stabilité du régime récent

| Fenêtre | Début | Vol./jour | Densité | E[y] | Var | % zéros | E[y\|y>0] | Var/Moy |
|---|---|---|---|---|---|---|---|---|
| 30 j | 2026-04-18 | 45,90 | 0,3035 | 0,4781 | 0,806 | 69,7 % | 1,576 | 1,686 |
| 60 j | 2026-03-19 | 41,38 | 0,2828 | 0,4311 | 0,715 | 71,7 % | 1,524 | 1,657 |
| 90 j | 2026-02-17 | 34,58 | 0,2461 | 0,3602 | 0,586 | 75,4 % | 1,464 | 1,626 |
| 180 j | 2025-11-19 | 22,96 | 0,1715 | 0,2391 | 0,387 | 82,9 % | 1,395 | 1,617 |
| 360 j | 2025-05-23 | 12,29 | 0,0936 | 0,1280 | 0,215 | 90,6 % | 1,367 | 1,681 |
| 502 j | 2025-01-01 | 9,05 | 0,0692 | 0,0942 | 0,160 | 93,1 % | 1,361 | 1,703 |

**Les quatre fenêtres ne sont pas équivalentes** : 30 j ≠ 60 j ≠ 90 j ≠ 180 j.
Le niveau moyen double entre 180 j et 30 j, la densité aussi. Chaque fenêtre
décrit un produit différent.

Un fait notable : le **ratio variance/moyenne est stable à ~1,65 sur toutes les
fenêtres**. La surdispersion est constante ; ce qui change est uniquement le
niveau. La forme de la distribution est invariante, son échelle ne l'est pas.

### Y a-t-il un début de ralentissement ?

Signal ambigu, à surveiller :

- Volume/jour par semaine sur les 12 dernières semaines : 14,0 → 26,1 → 27,4 →
  23,3 → 28,3 → 39,7 → 42,0 → 48,7 → 39,4 → 51,1 → 48,6 → 44,4.
- Ratios semaine / même semaine 4 semaines avant : ×2,02, ×1,52, ×1,53, ×2,09,
  ×1,39, ×1,29, ×1,16, **×0,91**.
- Pente log-linéaire : +0,0144/j sur 90 jours, +0,0127 sur 60 jours,
  **+0,0008/j sur 30 jours** (soit ×1,02 sur 30 jours — pratiquement plat).

Les cinq dernières semaines oscillent entre 39 et 51 sans tendance nette. C'est
**compatible avec un début de plateau autour de 45-50/jour, mais cinq semaines
ne suffisent pas à le conclure** : le régime précédent a présenté deux paliers
apparents (fin janvier, mi-mars) qui se sont chacun révélés être des pauses avant
reprise. La densité 15 min, elle, continue de monter (+69,7 % sur 60 jours), ce
qui plaide plutôt contre une stabilisation acquise.

**Conclusion : « Impossible de conclure à une stabilisation. »** Le régime récent
est *moins* instable qu'il y a trois mois, mais le produit reste en croissance,
et le plateau des cinq dernières semaines est un candidat à confirmer, pas un
fait établi.

---

## 9. Structure intra-horaire

Part du volume par position dans l'heure :

| Position | C réveil | D montée | E récent |
|---|---|---|---|
| HH:00 | 27,75 % | 25,05 % | 25,41 % |
| HH:15 | 24,16 % | 24,75 % | 25,78 % |
| HH:30 | 26,79 % | 25,55 % | 23,75 % |
| HH:45 | 21,29 % | 24,65 % | 25,07 % |

Référence plate = 25,00 %.

Test du χ² d'uniformité intra-horaire, créneaux 08h-20h :
- régime récent : χ² = 3,7, **p = 0,298**, écart maximal à la moyenne 5,9 % ;
- régime C : χ² = 3,0, **p = 0,395** (mais volume de 267 seulement).

**FLOUSSY se comporte comme les quatre autres produits : la structure
intra-horaire est plate et statistiquement indiscernable de l'uniformité.** Les
écarts du régime C (21,3 % à 27,8 %) sont du bruit d'échantillonnage sur un
faible volume, et se résorbent quand le volume augmente — le régime récent, dix
fois mieux échantillonné, est plus plat que l'ancien, pas moins.

Profils horaire et hebdomadaire (corrélations entre fenêtres) :

- Profil **horaire** : corrélations 0,97-0,998 entre toutes les fenêtres
  (30/90/180/502 j). Forme très stable, pic 15h-19h, creux 03h-07h.
- Profil **hebdomadaire** : corrélations 0,97-0,99 entre 90/180/502 j, mais
  **0,83 seulement entre 30 j et les autres**. Sur les 30 derniers jours le
  samedi passe de 16,3 % à 19,2 % du volume. À surveiller — c'est peut-être le
  seul indice d'un changement de *forme* et non seulement de niveau, mais 30 jours
  d'un produit à 46/jour restent peu pour l'affirmer.

**Conséquence directe : la maille 15 min n'est pas le problème de FLOUSSY.**
Il n'y a rien à apprendre en dessous de l'heure, mais rien n'est perdu non plus —
d'où l'écart minuscule (1,78 %) entre Direct 15 min et Hour + Uniform.

---

## 10. Analyse des lags

Corrélation de Pearson avec la cible, par régime :

| Feature | A pilote | B dormance | C réveil | D montée | E récent |
|---|---|---|---|---|---|
| lag_1 | 0,012 | 0,017 | 0,051 | 0,120 | **0,218** |
| lag_2 | 0,012 | −0,003 | 0,051 | 0,061 | 0,170 |
| lag_3 | 0,032 | −0,003 | 0,038 | 0,061 | 0,165 |
| lag_4 | 0,002 | −0,003 | 0,031 | 0,067 | 0,156 |
| lag_96 | 0,011 | −0,003 | 0,039 | 0,067 | 0,127 |
| lag_672 | 0,052 | −0,003 | 0,032 | 0,040 | 0,143 |
| lag_1344 | 0,007 | −0,003 | 0,020 | 0,059 | 0,130 |
| moy_4 | 0,029 | 0,004 | 0,080 | 0,137 | **0,282** |
| moy_24 | 0,042 | 0,051 | 0,087 | 0,150 | 0,249 |
| moy_96 | 0,057 | 0,049 | 0,083 | 0,108 | 0,103 |
| moy_672 | 0,084 | 0,044 | 0,092 | 0,092 | 0,110 |
| moy_meme_creneau_7j | 0,060 | 0,007 | 0,087 | 0,104 | 0,264 |
| moy_meme_creneau_28j | 0,096 | 0,019 | 0,100 | 0,146 | **0,318** |

ACF brute cohérente avec ces chiffres (retard 1 : 0,050 → 0,120 → 0,217 de C à E).

**Les dépendances temporelles se renforcent nettement avec le régime.** Sur le
régime récent, `moy_meme_creneau_28j` (0,318), `moy_4` (0,282) et
`moy_meme_creneau_7j` (0,264) portent le plus de signal.

Deux mises en garde, conformément à la consigne :

1. **Une part de ces corrélations est un artefact de la croissance elle-même.**
   Dans une série qui monte, toute variable retardée corrèle avec la cible par le
   seul fait qu'elles partagent une tendance. Pour la mesurer, j'ai calculé l'ACF
   des **résidus après retrait du profil créneau × jour de semaine** sur le régime
   récent : retard 1 : +0,122 ; retard 2 : +0,066 ; retard 3 : +0,064 ; retard 4 :
   +0,054 ; retard 96 : +0,025 ; retard 672 : **−0,058**.
   La dépendance résiduelle réelle est donc **beaucoup plus faible que la
   corrélation brute** : ~0,12 au retard 1 et quasi nulle au-delà de quelques
   créneaux. Les retards saisonniers 96 et 672 n'apportent presque rien une fois
   le profil retiré.
2. Corrélation ≠ pouvoir prédictif. Ces chiffres disent que le régime récent est
   *mesurable*, pas qu'un modèle y sera bon.

**Ce qui compte pour la décision** : les lags de FLOUSSY sont informatifs
*uniquement dans le régime récent*. Sur les régimes A et B, ils sont du bruit pur
(corrélations ≈ 0, parfois négatives). Un modèle entraîné sur l'historique
complet apprend la relation lag→cible majoritairement sur des lignes où cette
relation n'existe pas.

---

## 11. Analyse des folds

Découpage officiel : 4 plis, 56 jours de validation chacun, fenêtre extensible,
sur le développement.

| Pli | Entraînement | Validation | Vol. | Vol./j | Densité | Moyenne | Méd. | % zéros | E[y\|y>0] | Régime |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 2025-01-15 → 2025-10-05 (263 j) | 2025-10-06 → 11-30 | 252 | 4,50 | 0,0437 | 0,0471 | 0 | 95,5 % | 1,08 | C réveil |
| 2 | 2025-01-15 → 2025-11-30 (319 j) | 2025-12-01 → 2026-01-25 | 598 | 10,68 | 0,0928 | 0,1112 | 0 | 90,7 % | 1,20 | C→D |
| 3 | 2025-01-15 → 2026-01-25 (375 j) | 2026-01-26 → 03-22 | 1 071 | 19,13 | 0,1561 | 0,2000 | 0 | 84,2 % | 1,28 | D→E |
| 4 | 2025-01-15 → 2026-03-22 (431 j) | 2026-03-23 → 05-17 | 2 377 | 42,45 | 0,2889 | 0,4443 | 0 | 70,9 % | 1,53 | E récent |

Un chiffre supplémentaire, décisif — le **rapport entre le niveau moyen de la
validation et celui de son propre entraînement** :

| Pli | E[y] entraînement | E[y] validation | Ratio val/train |
|---|---|---|---|
| 1 | 0,0070 | 0,0471 | **×6,70** |
| 2 | 0,0141 | 0,1112 | **×7,89** |
| 3 | 0,0287 | 0,2000 | **×6,96** |
| 4 | 0,0510 | 0,4443 | **×8,70** |

Et le **dénominateur du MASE** (naïf saisonnier à 672) par pli :

| Pli | Dénominateur | Seuil d'instabilité (config : 0,10) |
|---|---|---|
| 1 | 0,0859 | **sous le seuil → MASE déclaré instable** |
| 2 | 0,1899 | ok |
| 3 | 0,3048 | ok |
| 4 | 0,5923 | ok |

### Pourquoi les performances des plis ne sont pas interprétables

Quatre raisons, cumulatives :

1. **Les plis ne mesurent pas la même série.** Le niveau moyen de validation est
   multiplié par 9,4 du pli 1 au pli 4, la densité par 6,6. Comparer un MAE de
   0,047 (pli 1) à un MAE de 0,444 (pli 4) n'a pas de sens : ce sont des échelles
   différentes.

2. **Le MAE moyen sur 4 plis est dominé par le pli 4.** Ce pli concentre
   2 377 des 4 298 transactions du développement, soit **55 % du volume total**.
   Le MAE agrégé de 0,2636 est essentiellement le MAE du pli 4, légèrement dilué.
   Que « Direct 15 min soit meilleur sur les 4 plis » compte moins qu'il n'y
   paraît : sur les plis 1 et 2, toutes les stratégies prédisent quasiment zéro
   partout et leurs écarts sont dans le bruit.

3. **Chaque pli demande au modèle une extrapolation hors de son domaine
   d'entraînement.** Le ratio val/train est de ×6,7 à ×8,7 sur les quatre plis.
   Un modèle à base d'arbres **ne peut pas extrapoler** : LightGBM prédit par
   moyennes de feuilles, bornées par les valeurs vues à l'entraînement. Sur
   FLOUSSY, la validation est systématiquement 7 à 9 fois au-dessus. Le modèle
   sous-estime structurellement, sur tous les plis, et un biais négatif fort est
   attendu par construction.

4. **Le MASE du pli 1 est mécaniquement instable** (dénominateur 0,0859 < 0,10,
   le seuil déclaré dans `config.yaml`). C'est l'explication chiffrée de
   l'instabilité du MASE 15 min constatée à l'étape TESTER : ce n'est pas un
   défaut de mesure, c'est le pli 1 qui n'a pas assez d'activité pour que le
   dénominateur existe.

En résumé : **le protocole de validation à origine glissante suppose implicitement
une série localement stationnaire.** FLOUSSY viole cette hypothèse de façon
extrême. Les plis restent utilisables pour comparer *deux méthodes entre elles à
pli fixé*, mais leur moyenne n'est pas un estimateur de la performance future.

---

## 12. Pertinence de l'historique complet

Comparaison ancien régime (A+B, janv.-août 2025) / régime actuel (E, mars-mai 2026) :

| Dimension | Ancien (A+B) | Récent (E) | Verdict |
|---|---|---|---|
| Niveau (E[y]) | 0,0037 | 0,3942 | ×107 — **incomparable** |
| Densité 15 min | 0,006 | 0,266 | ×44 — **incomparable** |
| % zéros | 99,4 % | 73,4 % | rupture nette |
| Jours actifs | 20-54 % | 98,7 % | rupture nette |
| E[y \| y>0] | 1,04-1,16 | 1,48 | différent mais du même ordre |
| Écart-type cond. | 0,20-0,47 | 0,89 | ×2 à ×4 |
| Var/Moy | ~1,3 | ~1,65 | **comparable** |
| Profil horaire | corr. 0,97 avec 502 j | corr. 0,97 | **stable** |
| Profil hebdo. | corr. 0,99 | corr. 0,99 (0,83 à 30 j) | **stable** |
| Structure intra-horaire | plate | plate | **stable** |
| Corrélation des lags | ≈ 0 | 0,13-0,32 | rupture nette |

**Conclusion : C — l'historique ancien est clairement différent du régime
actuel.**

Mais avec une nuance qui oriente toute la suite : **ce qui diffère est le niveau
et la densité ; ce qui reste stable est la forme** (profil horaire, profil
hebdomadaire, structure intra-horaire, surdispersion). L'historique ancien de
FLOUSSY n'est pas *faux* — il est *à la mauvaise échelle*. Il enseigne
correctement « quand » et incorrectement « combien ».

C'est un argument important contre la coupe brutale de l'historique : jeter les
400 premiers jours détruirait aussi l'information de forme, qui est la seule que
ces jours contiennent correctement. On ne peut pas trancher cela par la
description seule — d'où **D en pratique pour le choix de la fenêtre : il faut
l'expérience.**

Rappel : le modèle 15 min est entraîné en `produits_servis`, tous produits de la
maille confondus. FLOUSSY y bénéficie de la forme apprise sur les 12 autres
produits, ce qui atténue le coût d'une coupe d'historique — mais rend aussi les
expériences de fenêtre plus délicates à interpréter (voir §15).

---

## 13. Analyse des features

### Audit de fuite temporelle

Vérification sur les 46 641 lignes FLOUSSY du développement :

| Feature | Contrôle | Résultat |
|---|---|---|
| lag_1..lag_4 | == `y.shift(k)` | 99,98-99,99 % |
| lag_96 | == `y.shift(96)` | 99,44 % |
| lag_672 | == `y.shift(672)` | 96,39 % |
| lag_1344 | == `y.shift(1344)` | 93,17 % |
| moy_4 | == `shift(1).rolling(4).mean()` | corr. 0,99953 |
| moy_24 | idem | corr. 0,99959 |
| moy_96 | idem | corr. 0,99969 |
| moy_672 | idem | corr. 0,99993 |

**Aucune fuite détectée.** Les écarts résiduels s'expliquent entièrement par le
traitement des créneaux masqués (`donnee_suspecte` → NaN) : ma reconstruction
naïve ne reproduit pas la règle de gestion des NaN du pipeline, et l'écart croît
avec l'horizon du retard exactement comme le prédit ce mécanisme (99,99 % au
retard 1, 93 % au retard 1344 — plus la fenêtre est longue, plus elle a de chances
de croiser un créneau masqué).

Contrôle de signature négatif : `corr(moy_4, y) = 0,365` contre 0,656 pour une
moyenne mobile incluant l'instant courant. La feature officielle est bien du côté
« passé strict » — une fuite aurait rapproché ces deux nombres.

### Échelle des features : le point critique

**Toutes les features de niveau sont ABSOLUES. Aucune n'est relative au niveau
récent.**

| Régime | moy(lag_1) | moy(moy_96) | moy(moy_672) | moy(y) |
|---|---|---|---|---|
| C réveil | 0,042 | 0,041 | 0,040 | 0,042 |
| E récent | 0,394 | 0,394 | 0,381 | 0,393 |

La seule feature contenant un ratio est `part_de_ramadan`, qui est calendaire et
sans rapport.

C'est exactement le problème soulevé dans la consigne : `lag_1 = 1` ne signifie
pas la même chose selon que le niveau typique vaut 0,04 ou 0,39. Le modèle reçoit
la valeur brute et doit inférer le niveau de référence à partir des mêmes
variables absolues (`moy_672`, `moy_96`), ce qu'il peut faire par découpage —
mais **uniquement à l'intérieur de la plage de valeurs vue à l'entraînement.**

Conséquences pour FLOUSSY, à signaler sans corriger :

1. **Les seuils appris sont figés dans l'échelle du passé.** Les découpages du
   type `moy_672 ≤ 0,05` ont été appris là où le produit était creux ; au-delà,
   toutes les lignes tombent dans la même feuille terminale et le modèle prédit
   une constante.
2. **Impossibilité structurelle d'extrapoler.** Avec un ratio val/train de ×7 à
   ×9 sur les quatre plis, la prédiction est plafonnée par la feuille la plus
   élevée vue à l'entraînement. Un biais négatif fort est mécanique.
3. **Une feature relative changerait la nature du problème.** Un ratio du type
   `lag_1 / moy_672` ou une modélisation en offset (`log(moy_672)` en offset
   Poisson) rendrait le régime récent *représentable* par les mêmes règles que
   l'ancien. Ce n'est pas une recommandation à appliquer maintenant — c'est une
   hypothèse à tester dans la phase TESTER, et probablement la plus prometteuse.
4. `date` est exclue des features (`colonnes_exclues`), délibérément et à juste
   titre : un horodatage ordinal ferait ajuster une tendance non extrapolable.
   Mais cela signifie que le modèle **n'a aucun moyen de savoir que FLOUSSY
   croît** — il ne peut que le déduire des niveaux récents, dans une échelle
   absolue qu'il ne sait pas dépasser.

**Aucune feature n'a été modifiée.**

---

## 14. Diagnostic final

**1. FLOUSSY est-il réellement un produit naissant / en croissance ?**
En croissance, oui, sans ambiguïté (×9,5 en 8 mois). « Naissant » est le mauvais
mot : le produit existe depuis le début de l'historique, a connu une phase pilote
puis cinq mois de dormance quasi totale, et a été **relancé** en septembre 2025.
C'est un produit relancé en montée en charge.

**2. Période approximative du changement de régime ?**
**Début septembre 2025** (détecté au 2025-09-12) — sortie de dormance, seule
vraie rupture structurelle. Rupture secondaire au 2025-02-07 (entrée en
dormance). Les autres dates détectées (nov. 2025, déc. 2025, févr. 2026, mars
2026) sont des artefacts de segmentation sur une croissance exponentielle
continue.

**3. Le changement est-il progressif ou brutal ?**
**Les deux, selon l'échelle.** La sortie de dormance de septembre 2025 est
franche. Ce qui suit est une croissance **progressive et régulière en échelle
logarithmique** : ×1,5 par mois, pente log constante (+0,0129/j sur 180 jours),
sans saut. En échelle absolue elle paraît accélérante — c'est la même chose vue
autrement.

**4. Le niveau actuel est-il stabilisé ?**
**Non, ou pas encore démontrable.** Les cinq dernières semaines (39-51/jour) sont
compatibles avec un plateau, et la pente log sur 30 jours est plate (+0,0008/j),
mais deux pauses similaires en janvier et en mars ont été suivies de reprises.
Cinq semaines ne suffisent pas.

**5. La densité 15 min continue-t-elle d'augmenter ?**
**Oui, franchement : +69,7 % sur les 60 derniers jours** (0,179 → 0,304). C'est
la variable la moins stabilisée de toutes, et elle contredit partiellement
l'hypothèse de plateau du niveau.

**6. La croissance vient-elle de l'occurrence ou de la quantité ?**
**Principalement de l'occurrence : 85,9 %** (P(y>0) ×6,92) contre **14,1 %** pour
la quantité conditionnelle (E[y|y>0] ×1,37). La médiane conditionnelle reste à 1
dans tous les régimes. C'est un remplissage de la grille temporelle.

**7. Le profil intra-horaire est-il stable ?**
**Oui, et il est plat.** χ² d'uniformité non significatif dans le régime récent
(p = 0,298) comme dans l'ancien (p = 0,395), écart maximal 5,9 %. Les profils
horaire et hebdomadaire sont eux aussi très stables (corrélations 0,97-0,998),
avec une seule réserve : le profil hebdomadaire des 30 derniers jours décroche
(corr. 0,83), le samedi montant de 16,3 % à 19,2 %.

**8. Les lags récents deviennent-ils plus informatifs ?**
**Oui en corrélation brute** (lag_1 : 0,051 → 0,218 de C à E ;
moy_meme_creneau_28j : 0,100 → 0,318), **mais beaucoup moins qu'il n'y paraît.**
Après retrait du profil créneau × jour de semaine, l'ACF résiduelle du régime
récent tombe à +0,122 au retard 1 et à ≈ 0 au-delà de quelques créneaux (retard
672 : −0,058). Une bonne part de la hausse est l'effet mécanique de la tendance
commune.

**9. Pourquoi les folds ne sont-ils pas comparables ?**
Niveau moyen de validation ×9,4 du pli 1 au pli 4 ; le pli 4 concentre 55 % du
volume et domine toute moyenne ; chaque pli exige une extrapolation de ×6,7 à
×8,7 au-dessus de son entraînement, hors de portée d'un modèle à base d'arbres ;
le dénominateur du MASE du pli 1 (0,0859) est sous le seuil d'instabilité déclaré
dans la configuration (0,10).

**10. L'historique complet reste-t-il représentatif ?**
**C — clairement différent** pour le niveau (×107) et la densité (×44).
**Mais représentatif pour la forme** : profils horaire, hebdomadaire,
intra-horaire et surdispersion sont stables sur tout l'historique. L'historique
ancien est à la mauvaise échelle, pas faux.

**11. Le problème principal est-il A / B / C / D / E ?**
**E — combinaison**, hiérarchisée ainsi :
- **D (croissance continue) : cause dominante.** ×1,5/mois sans arrêt sur 8 mois.
- **C (historique trop long) : conséquence directe et sévère.** 82 % des jours
  appartiennent à un régime non représentatif du niveau actuel.
- **B (changement de régime) : réel mais unique et ancien** (sept. 2025) ; après
  cette date il n'y a pas de changement de régime, il y a une croissance.
- **A (maille 15 min) : ce n'est PAS le problème.** Structure intra-horaire plate
  et stable dans tous les régimes ; le choix 15 min vs heure ne coûte ni ne
  rapporte presque rien (1,78 % d'écart), et le classement observé est
  essentiellement décidé par un seul pli.

Un cinquième facteur, non listé dans la question mais central : **les features de
niveau sont toutes absolues**, ce qui rend l'extrapolation structurellement
impossible à un modèle à base d'arbres. C'est le mécanisme par lequel la
croissance se transforme en erreur de prévision.

---

## 15. Expériences recommandées pour la phase TESTER

Cinq expériences, par ordre de priorité décroissante. Aucune n'a été exécutée.

**Règle commune anti-fuite** : conserver le découpage officiel à origine
glissante ; toute troncature d'historique s'applique **uniquement au début de la
fenêtre d'entraînement**, jamais à sa fin ; le test scellé
(`date >= 2026-05-18`) reste fermé ; aucune statistique calculée sur la
validation ne doit remonter dans les features.

**Règle commune de métrique** : le MASE agrégé sur 4 plis est disqualifié pour
FLOUSSY (§11). Utiliser :
- **MAE et biais, rapportés PLI PAR PLI**, jamais moyennés ;
- le **pli 4 comme juge principal** — c'est le seul dont le régime ressemble au
  futur proche — les plis 1 à 3 servant de contrôle de non-régression ;
- le **biais relatif** `(Σŷ − Σy)/Σy` par pli : c'est la mesure directe du défaut
  d'extrapolation attendu, et la plus lisible pour l'encadrant ;
- **exclure le pli 1 du MASE** (dénominateur 0,0859 < seuil 0,10).

---

### Expérience 1 — Fenêtre d'entraînement : complet vs 360 / 180 / 90 j

- **Hypothèse testée** : les données antérieures à la relance de septembre 2025
  dégradent la prévision en tirant les seuils des arbres vers l'échelle ancienne.
- **Pertinence** : c'est l'expérience que la consigne prévoit, et le §12 en fait
  une vraie question ouverte — l'historique ancien est faux en niveau mais juste
  en forme, et la description seule ne peut pas trancher.
- **Protocole** : quatre variantes de longueur d'entraînement, mêmes plis, mêmes
  hyperparamètres, même périmètre `produits_servis`.
- **Point d'attention majeur** : la troncature s'applique à **tout** le jeu
  d'entraînement, donc aussi aux 12 autres produits qui enseignent la forme.
  Prévoir une variante **« troncature FLOUSSY seul »** (historique complet pour
  les autres produits, tronqué pour FLOUSSY) pour séparer l'effet « historique
  FLOUSSY non représentatif » de l'effet « moins de données au total ».
  Sans cette variante, un résultat serait ininterprétable.
- **Interprétation** : si les fenêtres courtes gagnent sur le pli 4 **et**
  réduisent le biais négatif, la coupe d'historique est validée. Si elles ne
  gagnent qu'en MAE sans corriger le biais, le gain vient de la réduction de
  variance et non de la représentativité — conclusion différente.

### Expérience 2 — Features relatives au niveau récent

- **Hypothèse testée** : le défaut d'extrapolation vient de l'échelle absolue des
  features (§13), pas de la quantité d'historique.
- **Pertinence** : c'est le mécanisme causal identifié par l'analyse. Si elle
  réussit, elle rend l'expérience 1 largement inutile — l'historique ancien
  redevient utilisable puisqu'il est ramené à la bonne échelle.
- **Protocole** : deux variantes, en jeu de features **parallèle** (aucune
  modification de `features_15min.parquet`) :
  (a) ratios `lag_1/moy_672`, `moy_4/moy_672`, `moy_24/moy_672` en remplacement
  ou en complément des versions absolues ;
  (b) `log(moy_672 + ε)` en **offset** de l'objectif Poisson — techniquement le
  plus propre, puisque le modèle prédit alors un multiplicateur du niveau récent
  et non un niveau absolu.
- **Anti-fuite** : `moy_672` est déjà en passé strict (audit §13, corr. 0,99993
  avec `shift(1).rolling(672)`) ; tout ratio construit dessus l'est aussi.
  Vérifier explicitement le cas `moy_672 = 0` (fréquent sur les régimes A et B).
- **Interprétation** : une réduction nette du biais négatif sur le pli 4 confirme
  le diagnostic du §13. Une absence d'effet renvoie la cause vers la quantité
  d'historique (expérience 1).

### Expérience 3 — Maille horaire vs 15 min, à régime récent uniquement

- **Hypothèse testée** : le classement Direct 15 min > Hour + Uniform est un
  artefact du pli 4 et de la densité croissante, pas une propriété du produit.
- **Pertinence** : c'est la question initiale, et le §9 suggère fortement que la
  maille est indifférente pour FLOUSSY. Il faut le vérifier plutôt que de
  l'inférer.
- **Protocole** : rejouer les quatre stratégies (Hour+Uniform, Hour+Profile,
  Direct 15 min, Two-stage) en **rapportant chaque pli séparément**, et en
  ajoutant un pli supplémentaire restreint au seul régime E.
- **Interprétation** : si les écarts entre stratégies sont inférieurs à leur
  dispersion inter-plis, conclure que **la maille est indifférente** et trancher
  sur des critères non statistiques (cohérence avec les 4 autres produits, coût,
  simplicité de restitution). C'est le résultat que j'anticipe.

### Expérience 4 — Sensibilité à la définition des plis

- **Hypothèse testée** : le protocole à 4 plis extensibles est inadapté à un
  produit en croissance, et une partie de l'instabilité constatée est un artefact
  du découpage.
- **Protocole** : comparer `fenetre_extensible` (référence) et
  `fenetre_glissante` — cette dernière est déjà prévue en variante dans
  `config/config.yaml` — puis ajouter un découpage à plis plus courts (28 jours)
  sur les 6 derniers mois seulement, pour obtenir plusieurs plis à l'intérieur du
  régime récent au lieu d'un seul.
- **Interprétation** : si les conclusions changent selon le découpage, aucune
  décision sur FLOUSSY ne doit être prise sur le protocole actuel, et il faut
  d'abord fixer un protocole valide pour ce produit.

### Expérience 5 — Barre de référence honnête

- **Hypothèse testée** : le modèle apporte-t-il quoi que ce soit sur FLOUSSY
  par rapport à une baseline qui, elle, suit le niveau ?
- **Pertinence** : sur un produit en croissance, une moyenne mobile courte
  extrapole naturellement mieux qu'un arbre. Il est possible que **le modèle ne
  batte aucune baseline** sur FLOUSSY, ce qui serait le résultat le plus
  important de toute la phase TESTER, et le plus honnête à présenter.
- **Protocole** : ajouter aux baselines officielles une **moyenne mobile courte
  par créneau** (7 jours) et une **baseline avec facteur de croissance** (moyenne
  4 semaines × ratio des 2 dernières semaines sur les 2 précédentes), sur le
  pli 4.
- **Interprétation** : si le modèle ne bat pas ces baselines sur le pli 4, la
  décision sur FLOUSSY sortira du champ « quelle maille » pour entrer dans le
  champ « quel traitement », ce qui est un tout autre débat — à porter à
  l'encadrant.

---

## Conclusion

> **Le problème principal de FLOUSSY est une croissance exponentielle continue et
> non stabilisée (×1,5 par mois depuis septembre 2025, portée à 86 % par
> l'augmentation du nombre de créneaux actifs), qui rend 82 % de son historique
> non représentatif de son niveau actuel et impose au modèle une extrapolation de
> ×7 à ×9 que des features de niveau strictement absolues et un modèle à base
> d'arbres ne peuvent structurellement pas produire — la maille 15 min, elle,
> n'est pas en cause.**

> **La prochaine étape recommandée est de tester conjointement la longueur de la
> fenêtre d'entraînement (complet / 360 / 180 / 90 jours, avec la variante
> « troncature FLOUSSY seul ») et l'introduction de features relatives au niveau
> récent (ratios sur `moy_672`, ou offset Poisson), en évaluant PLI PAR PLI sur le
> MAE et le BIAIS, avec le pli 4 comme juge principal et le MASE agrégé écarté.**

Aucune décision n'est prise sur FLOUSSY à ce stade. Aucun fichier officiel du
projet n'a été modifié.
