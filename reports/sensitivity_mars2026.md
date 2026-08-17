# Étude de sensibilité — événement opérationnel mars 2026

**Stage PFA Wafacash Maroc — prévision de l'activité MyWafacash multi-produits**

Sources : `src/models/run_sensitivity_mars2026.py`,
`tests/test_sensitivity_mars2026.py`,
`data/processed/sensitivity_mars2026_*.csv`.
Pipeline principal : **inchangé**. Test final : **jamais ouvert**.

> **Verdict : B — exclusion prometteuse mais non concluante**, adossé à
> **D — information métier nécessaire**.
>
> L'événement est qualifié sans ambiguïté : un **déplacement d'horaire**, unique
> sur 502 jours, à volume quotidien conservé. Son exclusion du train produit un
> gain réel mais minuscule (**+0,50 %** de MAE sur les seules fenêtres
> concernées, 2 fenêtres gagnées sur 2), **et dégrade le régime normal de
> 1,03 %** — c'est-à-dire l'inverse exact de ce que l'hypothèse de contamination
> prédisait. Le dispositif ne peut pas mesurer ce que l'exclusion coûterait
> pendant l'événement, pour une raison structurelle exposée au §15.

---

## 1. Question scientifique

> L'événement de mars 2026 doit-il être considéré comme une observation normale
> utile à l'apprentissage, ou comme un événement opérationnel exceptionnel qui
> contamine l'apprentissage du régime normal ?

**H0** — mars 2026 fait partie du processus que le modèle doit apprendre.
**H1** — mars 2026 est un événement opérationnel non généralisable qui ne
devrait pas définir le comportement normal du modèle.

La règle posée en entrée est respectée : H1 n'est pas retenue au motif que le
modèle y performe mal. L'analyse ci-dessous montre d'ailleurs que le critère
décisif — la contamination du régime normal — **ne va pas dans le sens de H1**.

---

## 2. Description factuelle de l'événement

Toutes les valeurs proviennent de `data/processed/panel_15min.parquet`, restreint
au développement (`date < 2026-05-18`).

| Propriété | Constat |
|---|---|
| début | **2026-03-14** (samedi) |
| fin | **2026-03-20** (vendredi) |
| durée | 7 jours consécutifs |
| produits concernés | **versement propre**, **versement tiers** (2 sur 46) |
| créneaux concernés | **06:00 et 06:15** (slots 25-26) |
| événement similaire auparavant | **aucun** sur 502 jours |
| événement similaire après | **aucun** jusqu'au 2026-05-17 |
| changement de niveau | **non** — volume quotidien conservé |
| déplacement temporel | **oui** — c'est la totalité de l'événement |
| information métier disponible avant ? | **Non déterminable à partir des données disponibles** |

### 2.1 Le volume ne bouge pas, sa répartition bascule

Volume quotidien moyen, jours ouvrés, avant (2-13 mars) contre pendant :

| Produit | avant | pendant | écart |
|---|---:|---:|---:|
| versement propre | 2 894 | 2 896 | **+0,1 %** |
| versement tiers | 557 | 598 | +7,4 % |

C'est le constat central : **rien n'augmente**. Ce que l'événement change, c'est
l'heure à laquelle le volume est enregistré.

### 2.2 Le profil intra-journalier — « versement propre »

Volume moyen par créneau, dix créneaux les plus déplacés
(`sensitivity_mars2026_profil.csv`) :

| Heure | avant | pendant | après | Δ |
|---|---:|---:|---:|---:|
| **06:00** | 47,8 | **1 230,9** | 0,5 | **+1 183,0** |
| **06:15** | 40,8 | **509,9** | 0,4 | **+469,0** |
| 18:30 | 62,0 | 1,1 | 53,8 | −60,9 |
| 10:45 | 77,7 | 17,6 | 26,1 | −60,1 |
| 19:00 | 59,1 | 2,0 | 47,8 | −57,1 |
| 05:00 | 48,3 | 0,1 | 0,4 | −48,1 |
| 18:45 | 47,6 | 0,4 | 53,8 | −47,2 |
| 19:30 | 48,0 | 1,9 | 35,5 | −46,1 |
| 05:45 | 45,4 | 0,0 | 0,5 | −45,4 |
| 19:45 | 46,7 | 2,3 | 28,4 | −44,4 |

La signature est celle d'un **traitement par lot** : la journée entière se vide
au profit de deux créneaux de 15 minutes à l'ouverture.

### 2.3 Mesure de concentration

Indice de Gini du profil intra-journalier, et part du créneau le plus chargé :

| Période | versement propre | versement tiers |
|---|---|---|
| avant (2-13 mars) | 0,572 — max 4,7 % | 0,658 — max 5,7 % |
| **pendant (14-20 mars)** | **0,829 — max 42,5 %** | **0,943 — max 62,0 %** |
| après (23 mars-20 avril) | 0,568 — max 3,0 % | 0,556 — max 3,4 % |

**Le retour au régime antérieur est complet.** L'après est indiscernable de
l'avant, ce qui exclut une rupture durable de processus.

### 2.4 Caractère unique — la mesure qui tranche

L'indicateur retenu est la **part du volume quotidien tombant entre 06:00 et
06:30**. Il est choisi parce qu'il est *insensible au niveau* : une journée de
Ramadan à fort volume mais à profil normal ne le déclenche pas, alors qu'un seuil
sur le volume la retiendrait à tort.

Sur les 989 couples (produit, jour) hors événement du développement :

```
maximum historique hors événement  =  13,5 %
journées marquées de l'événement   =  54,8 %  à  97,7 %
observations entre 30 % et 50 %    =  AUCUNE
```

La séparation est nette et le seuil n'est pas un réglage : tout seuil entre 30 %
et 50 % retient exactement les six mêmes journées
(`test_seuil_non_critique`).

> **Note d'honnêteté sur la période retenue.** Le 16 mars (6,7 %) et le 16 mars
> pour « versement tiers » (24,8 %) **ne franchissent pas** le seuil. Ils sont
> néanmoins dans la période exclue, parce que l'événement est défini comme une
> période **continue** : retenir les seules journées dont le symptôme est le plus
> fort reviendrait à choisir les lignes d'après le résultat. Le 16 mars est un
> lundi encadré de six journées déplacées ; le traiter comme normal supposerait
> une interruption d'un jour du régime opérationnel, que rien n'appuie.

---

## 3. Distinction avec le changement d'heure légal

**Les deux phénomènes sont distincts, et la donnée le prouve directement.**

Le changement d'heure légal marocain (retour à GMT+1) tombe le **dimanche
2026-03-22**. Il est visible sans ambiguïté dans `reports/changement_heure.md` :
les quatre créneaux de 02h00-03h00 sont à zéro pour les 46 produits ce jour-là.

L'événement opérationnel, lui, **s'arrête le 20 mars** :

| Date | volume 06:00-06:30, versement propre | versement tiers |
|---|---:|---:|
| 2026-03-19 | 2 230 | 659 |
| 2026-03-20 | 2 101 | 712 |
| **2026-03-21** | **3** | **2** |
| 2026-03-22 *(changement d'heure légal)* | 0 | 0 |
| 2026-03-23 | 0 | 0 |

L'activité de 06:00 retombe à zéro le **21 mars**, soit **un jour avant** la
transition légale. Un décalage d'horloge d'une heure ne peut pas non plus
produire un déplacement de 12 heures (19:00 → 06:00), ni concentrer 62 % d'une
journée dans un créneau de 15 minutes. La convention d'heure locale murale du
projet reste traitée par le pipeline ; elle n'est pas en cause ici.

---

## 4. Prévisibilité de l'événement

**CAS C — information impossible à connaître à partir des données disponibles.**

Ce qui a été vérifié :

- `data/calendar/` ne contient que `feries_civils.csv` et
  `feries_religieux.csv` — aucune donnée de calendrier de traitement, de
  campagne, ni de régime opérationnel ;
- `config/config.yaml` et `docs/decisions.md` ne mentionnent aucun événement
  planifié à cette date ;
- aucune variable du jeu (47 features) ne porte d'information exogène sur les
  horaires de traitement.

En **CAS B** — détectable après son début — l'événement l'est trivialement : dès
le 14 mars au matin, `lag_1` porte la valeur déplacée. Mais l'horizon du projet
est **t+1 créneau**, et l'événement démarre sans préavis : le premier créneau de
chaque journée déplacée reste non anticipable.

> **Limitation à signaler à l'encadrant.** Savoir si Wafacash connaissait ce
> déplacement à l'avance est **non déterminable à partir des données
> disponibles**. C'est pourtant la question qui départage le scénario 1 du
> scénario 3 (§16), et donc la recommandation finale.

---

## 5. Caractère unique ou récurrent

**Unique sur la période observable**, avec une réserve de portée.

- Aucun épisode comparable sur les 502 jours de développement.
- Aucun épisode comparable entre le 21 mars et le 17 mai 2026.
- La période d'observation couvre **17 mois**. Un événement de périodicité
  annuelle ou pluriannuelle (migration, clôture exceptionnelle, bascule
  applicative) ne serait **pas observable** sur cette fenêtre.

L'unicité est donc un **constat empirique**, pas une preuve de non-récurrence.
La distinction gouverne le choix entre les scénarios 1 et 2 (§16).

---

## 6. Définition exacte de la période exclue

```
EVENEMENT_DEBUT = 2026-03-14
EVENEMENT_FIN   = 2026-03-20      (bornes incluses)
```

Lignes retirées du **train**, par fenêtre — déterministe, vérifié par test :

| Fenêtre | lignes de train | B retire | C retire |
|---|---:|---:|---:|
| 9 | 1 456 539 | **0** | **0** |
| 10 | 1 561 155 | **26 208** | 1 344 |
| 11 | 1 664 506 | **26 208** | 1 344 |

26 208 lignes = 1,7 % du train de la fenêtre 10. Les journaux d'exécution
confirment que le filtre atteint bien LightGBM : fenêtre 10, 1 561 155 → 1 534 947.

---

## 7. Configuration A — événement inclus

Protocole de référence du projet, sans aucune modification : 11 fenêtres
(28 j, pas 28 j, historique initial 180 j), périmètre `produits_servis`
(13 produits), graine 42, `objective: poisson`, 47 variables, arrêt anticipé sur
la fenêtre de validation réelle.

**Contrôle de fidélité — exactement retombé :**

```
A sur 11 fenêtres = 2.421752   |   référence étape 12 = 2.421752   |   écart = 0
```

Le dispositif reproduit la référence au chiffre près : les écarts mesurés
ci-dessous ne peuvent pas venir d'une dérive de protocole.

## 8. Configuration B — événement exclu du train

Identique à A à une ligne près : `filtrer_entrainement` retire les lignes du
14-20 mars du **seul DataFrame d'entraînement**. Une configuration **C**
supplémentaire limite ce retrait aux deux produits porteurs.

Ce qui est garanti par les tests (22 tests, tous verts) :

- aucune colonne ajoutée — **aucun flag « mars 2026 » n'atteint le modèle** ;
- aucune valeur modifiée : le filtre retire des lignes, il n'en réécrit aucune ;
- le DataFrame source n'est jamais modifié en place ;
- **la validation n'est jamais amputée** ;
- les données brutes ne sont pas touchées ;
- le test final reste scellé (`EVENEMENT_FIN < 2026-05-18`).

---

## 9. Comparaison par fold

| Fold | Mars dans train ? | Mars dans validation ? | A/B/C identiques ? |
|---|---|---|---|
| 1 à 8 | non | non | **oui** |
| **9** | non | **oui** | **oui** |
| **10** | **oui** | non | non |
| **11** | **oui** | non | non |

**Contrôle vérifié, pas supposé** — écart MAE maximal entre configurations sur
les fenêtres 1 à 9 :

```
max |B − A|  =  0.0        max |C − A|  =  0.0
```

Strictement nul. Le filtre ne fuit pas, la graine est fixée, le jeu est partagé.
`verifier_folds_neutres` lève une exception si ce n'est pas le cas ; l'exécution
est passée.

**Conséquence méthodologique majeure :** 9 fenêtres sur 11 sont identiques par
construction. Toute moyenne « sur 11 fenêtres » **divise mécaniquement l'effet
réel par ~5,5**. Le rapport publie donc les deux lectures et raisonne sur la
seconde.

MAE par fenêtre, fenêtres concernées :

| Fenêtre | A | B | écart | C | écart |
|---|---:|---:|---:|---:|---:|
| 9 | 3,546733 | 3,546733 | 0,00 % | 3,546733 | 0,00 % |
| **10** | 2,377795 | 2,363852 | **−0,59 %** | 2,361166 | **−0,70 %** |
| **11** | 2,737256 | 2,725783 | **−0,42 %** | 2,748485 | +0,41 % |

---

## 10. Comparaison hors événement — le test de contamination

**C'est la question décisive, et la réponse est négative.**

Périmètre « normal » (toutes lignes hors 14-20 mars), fenêtres 10-11 seules,
203 186 lignes :

| Configuration | MAE | biais | écart MAE | écart \|biais\| |
|---|---:|---:|---:|---:|
| A | **2,1598** | −1,2300 | — | — |
| B | 2,1821 | −1,2094 | **+1,03 %** | −0,021 |
| C | 2,1867 | −1,2082 | **+1,25 %** | −0,022 |

> **Exclure l'événement DÉGRADE le régime normal de 1,03 %.**

C'est exactement l'inverse de ce que l'hypothèse de contamination prédisait. Le
critère posé au §14 du cahier des charges — « si B dégrade les périodes
normales, conserver l'événement peut être préférable » — est donc **rempli en
faveur de la conservation**.

Le biais absolu s'améliore très légèrement (−0,021), mais l'ampleur est deux
ordres de grandeur sous le biais lui-même (−1,23) : ce n'est pas un contre-argument.

**Ce n'est pas un artefact de moyenne.** Appariées ligne à ligne sur les mêmes
203 186 observations (même produit, même créneau, même fenêtre), les erreurs
absolues de B sont :

```
pire que A   sur 62,5 % des lignes
meilleure    sur 37,5 % des lignes
```

Une dégradation qui touche près de deux tiers des observations individuelles ne
peut pas être attribuée à quelques points aberrants tirant la moyenne.

**Interprétation.** Les 26 208 lignes retirées ne sont pas seulement les créneaux
aberrants de 06:00 : ce sont **tous** les créneaux de 7 journées, dont l'immense
majorité est parfaitement ordinaire. B ampute donc le modèle d'une semaine de
données normales pour neutraliser deux créneaux par jour. C le confirme : en ne
retirant que 1 344 lignes, il dégrade **davantage** le régime normal (+1,25 %),
ce qui montre que le mécanisme en jeu n'est pas la contamination mais la simple
perte d'information.

---

## 11. Comparaison pendant l'événement

**Non mesurable dans ce dispositif — et c'est une limite structurelle, pas un oubli.**

| Configuration | périmètre | n | MAE |
|---|---|---:|---:|
| A | 11 fenêtres — événement | 26 208 | 1,898031 |
| B | 11 fenêtres — événement | 26 208 | 1,898031 |
| C | 11 fenêtres — événement | 26 208 | 1,898031 |

Les trois valeurs sont **identiques**, pour une raison mécanique : l'événement
n'apparaît en validation que dans la **fenêtre 9**, dont le train s'arrête au
22 février 2026 — donc **avant** l'événement. Dans cette fenêtre, A, B et C sont
la même configuration.

> **L'étude ne peut donc pas répondre à « que perd-on sur l'événement
> lui-même ? ».** Aucune fenêtre du protocole n'a simultanément mars dans le
> train et mars en validation. Y répondre exigerait un protocole différent
> (fenêtre glissante plus courte, ou validation intra-période), ce qui sortirait
> du cadre « ne pas modifier les folds ».

À titre de contexte, la performance de référence pendant l'événement
(`predictions_ablation_dynamique.parquet`, fenêtre 9) :

| Produit | n | réel moy. | prévu moy. | MAE | biais |
|---|---:|---:|---:|---:|---:|
| versement propre | 672 | 30,16 | 29,19 | **26,70** | −0,98 |
| versement tiers | 672 | 6,22 | 8,53 | **10,24** | +2,31 |
| Virement reçu | 672 | 4,93 | 4,36 | 9,15 | −0,57 |

Les deux produits porteurs concentrent **49,9 %** de l'erreur absolue de
l'événement sur 39 produits évalués.

---

## 12. Analyse par produit

MAE sur les fenêtres 10-11, triée par volume :

| Produit | volume | A | B | Δ B | C | Δ C |
|---|---:|---:|---:|---:|---:|---:|
| retrait | 238 414 | 5,275 | 5,236 | −0,74 % | 5,299 | +0,47 % |
| mobile to mobile émission | 171 855 | 6,644 | 6,598 | −0,69 % | 6,617 | −0,41 % |
| mobile to mobile réception | 171 855 | 6,647 | 6,598 | −0,73 % | 6,624 | −0,35 % |
| **versement propre** | 109 106 | 3,567 | 3,552 | **−0,41 %** | 3,552 | −0,41 % |
| Paiment facture | 26 190 | 1,959 | 1,965 | +0,30 % | 1,963 | +0,18 % |
| payement binga | 25 815 | 1,944 | 1,947 | +0,16 % | 1,948 | +0,20 % |
| **versement tiers** | 5 219 | 0,652 | 0,638 | **−2,25 %** | 0,638 | −2,17 % |

Deux lectures importantes :

1. **L'effet n'est pas localisé sur les produits concernés.** `retrait` et les
   deux `mobile to mobile` — qui n'ont subi aucun déplacement — gagnent autant
   que `versement propre`. Un gain qui se répartit sur des produits non
   concernés n'est pas l'effet d'une décontamination ciblée ; il ressemble à du
   bruit d'arrêt anticipé.
2. **Seul `versement tiers` sort de la zone morte** de ±2 % (−2,25 %), et c'est
   le plus petit volume du tableau (5 219). Le bilan global reste défavorable :
   **1 produit amélioré contre 2 dégradés**.

Les deux produits `Micro Paiement` affichent des écarts de +3 à +5 % sur un
volume de **4 transactions** ; ils sont statistiquement vides et ignorés.

---

## 13. Analyse du profil intra-journalier

Traitée au §2.2 et §2.3. Conclusion pour le diagnostic — et rien de plus, aucune
donnée n'a été modifiée sur cette base :

**L'événement est un déplacement, pas une hausse.** Volume quotidien conservé
(+0,1 %), concentration multipliée (Gini 0,572 → 0,829), retour complet au régime
antérieur (0,568). Les trois mesures convergent et aucune n'appuie l'hypothèse
d'une variation de la demande client.

---

## 14. Impact sur l'apprentissage du régime normal

Synthèse des trois lectures :

| Lecture | A | B | gain B |
|---|---:|---:|---:|
| MAE, 11 fenêtres *(diluée — non interprétable seule)* | 2,421752 | 2,419571 | +0,090 % |
| MAE, fenêtres concernées (10-11) | 2,542548 | 2,529737 | **+0,504 %** |
| **MAE régime normal, fenêtres 10-11** | **2,1598** | **2,1821** | **−1,03 %** |

La contradiction n'est qu'apparente. Le gain global de +0,50 % et la dégradation
du régime normal de −1,03 % portent sur des agrégations différentes : la première
est une moyenne **non pondérée par produit** (métrique du protocole), la seconde
une moyenne **ligne à ligne**. Le gain global vient donc de quelques produits à
faible volume — au premier rang `versement tiers` —, tandis que la masse des
lignes ordinaires se dégrade.

**Réponse à la question du §14 du cahier des charges :** l'événement **ne
contamine pas** l'apprentissage du régime normal. Le retirer n'améliore pas les
périodes normales — il les dégrade.

---

## 15. Limites

1. **La perte pendant l'événement n'est pas mesurable** (§11). Aucune fenêtre
   n'a mars simultanément au train et en validation. C'est la limite la plus
   sérieuse : elle prive la décision d'un de ses deux plateaux de balance.
2. **Deux fenêtres sur onze**. Le protocole ne fournit que 2 points de mesure ;
   B gagne 2/2, C gagne 1/1 et perd 1/1. On ne peut construire ni médiane, ni
   écart-type inter-folds crédible, ni test de signe sur 2 observations. Le
   critère de robustesse du §15 du cahier des charges — « si l'effet n'est
   visible que sur un fold, signal faible » — est **structurellement
   inatteignable ici** : le dispositif ne permet pas de le satisfaire.
3. **Amplitude sous le seuil de signal du projet.** +0,504 % est un quart du
   seuil de 2 % retenu depuis l'étape 8.5, et du même ordre que la divergence de
   baseline documentée à l'étape 12 (0,79 %).
4. **Effet confondu avec l'arrêt anticipé.** Retirer 26 208 lignes change le
   nombre d'itérations retenues. B et C ne diffèrent donc pas de A par la seule
   composition du train, mais aussi par un budget d'itérations qui en est la
   conséquence — même réserve qu'à l'ablation dynamique (D-058).
5. **Prévisibilité indéterminée** (§4) — la question qui départage les scénarios
   reste ouverte.
6. **Unicité observée sur 17 mois** (§5) — ne prouve pas la non-récurrence.

---

## 16. Scénarios possibles

**SCÉNARIO 1 — imprévisible et non récurrent.** *Compatible avec les données.*
Recommanderait : conserver dans l'historique, aucune feature spécifique,
conserver dans les backtests comme stress test, documenter comme limite de
prévisibilité. L'exclusion facultative du train n'est **pas** soutenue par la
mesure (§10).

**SCÉNARIO 2 — imprévisible mais récurrent.** *Non exclu — 17 mois d'observation
ne peuvent pas trancher.* Appellerait un mécanisme adapté (information exogène
ou modèle de régime), pas une exclusion.

**SCÉNARIO 3 — connu à l'avance.** *Non exclu — voir §4.* L'exclusion serait
alors le mauvais choix : la bonne direction serait une variable métier
(`regime_traitement`, `decalage_traitement`, `type_traitement`) alimentée par le
calendrier d'exploitation. **Cette feature n'est pas créée ici** ; elle est
signalée comme piste, conformément au cahier des charges.

Les données seules ne permettent pas de choisir entre ces trois scénarios. C'est
la raison du verdict adossé **D**.

---

## 17. Verdict

> ### B — EXCLUSION PROMETTEUSE MAIS NON CONCLUANTE
> ### adossé à D — INFORMATION MÉTIER NÉCESSAIRE

Justification, point par point selon la grille imposée au §16 du cahier des charges :

| Critère | Constat |
|---|---|
| 1. Qualification | **Solide** — déplacement d'horaire, volume conservé, mesuré sur trois indicateurs convergents |
| 2. Prévisibilité | **Indéterminée** — CAS C, aucune source disponible |
| 3. Répétabilité | **Unique sur 17 mois**, non-récurrence non prouvée |
| 4. Contamination de l'apprentissage | **Non démontrée** — le régime normal se dégrade de 1,03 % quand on exclut |
| 5. Impact sur les performances normales | **Négatif** (−1,03 %) |
| 6. Impact pendant l'événement | **Non mesurable** (limite structurelle du protocole) |

Le verdict n'est pas **A** parce que le critère central — la protection du régime
normal — n'est pas seulement non atteint, il est **contredit**. Il n'est pas **C**
parce que le gain sur la métrique du protocole est réel, reproductible et
systématique sur les deux fenêtres testables. Il est adossé à **D** parce que les
critères 2 et 3 dépendent d'une information que les données ne contiennent pas.

---

## 18. Recommandation

1. **Ne pas exclure l'événement du pipeline principal en l'état.** Le gain de
   +0,50 % est sous le seuil de signal du projet, repose sur 2 fenêtres, et
   s'accompagne d'une dégradation du régime normal.
2. **Conserver l'événement dans les données brutes et dans les backtests**, comme
   stress test. La fenêtre 9 (MASE 1,13, RMSE 14,3 contre ~4,5 ailleurs) est la
   seule mesure honnête de ce que coûte un événement non anticipable ; la retirer
   embellirait le rapport sans améliorer le modèle.
3. **Poser trois questions à l'encadrant / au métier** — elles conditionnent la
   suite bien plus que toute variante de modélisation :
   - le déplacement du 14-20 mars 2026 était-il **planifié** ? Si oui, avec quel préavis ?
   - est-il **susceptible de se reproduire** (clôture, migration, campagne) ?
   - existe-t-il un **calendrier d'exploitation** exploitable comme variable exogène ?
4. **Si et seulement si la réponse est « planifié »** : ouvrir une expérience
   dédiée sur une variable de régime de traitement — jamais un indicateur
   « mars 2026 », qui ne se généraliserait pas.
5. **Documenter la limite de prévisibilité** dans le mémoire : à horizon t+1 et
   sans information exogène, le premier créneau d'un déplacement d'horaire est
   par nature non anticipable. C'est un résultat en soi, pas un échec du modèle.

---

## Reproductibilité

```bash
python -m src.models.run_sensitivity_mars2026
python -m pytest tests/test_sensitivity_mars2026.py -q     # 22 tests
python -m pytest tests/ -q                                 # aucune régression
```

Sorties : `data/processed/sensitivity_mars2026_{qualification,profil,folds,global,
par_fenetre,par_produit,regimes,detail,entrainements}.csv` et
`predictions_sensitivity_mars2026.parquet`.

**Pipeline principal non modifié. Test final jamais ouvert.**
